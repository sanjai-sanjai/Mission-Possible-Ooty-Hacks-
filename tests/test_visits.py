"""Live camera / video upload / History / Alerts / behaviour-slot plumbing.

The videos here are synthetic test fixtures generated with PyAV (patterned frames, a sine tone): they exercise the
non-AI code paths (probing, frame selection, audio extraction, folders, steps, alerts) and are never presented as
wildlife or as model results. Model-dependent steps are tested in their 'Not available' state here; with trained
models registered, test_visit_with_models runs the real models on a real dataset photo.
"""
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from conftest import ADMIN, RESEARCHER, needs_models


def make_video(path: Path, seconds=4.0, fps=10, audio=True, dark=False, size=(320, 240)):
    import av

    W, H = size
    rng = np.random.default_rng(0)
    with av.open(str(path), "w") as c:
        vs = c.add_stream("mpeg4", rate=fps)
        vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
        a_s = None
        if audio:
            a_s = c.add_stream("aac", rate=44100)
            a_s.layout = "mono"
        n = int(seconds * fps)
        for i in range(n):
            if dark:
                img = np.full((H, W, 3), 4, np.uint8)
            else:  # sharp, changing checkerboard + noise so frames are clear and not near-duplicates
                k = 8 + (i // fps) * 6
                yy, xx = np.mgrid[0:H, 0:W]
                img = ((((xx // k) + (yy // k) + i // fps) % 2) * 200 + 30).astype(np.uint8)
                img = np.stack([img, np.roll(img, i, 1), img[::-1]], -1)
                img = np.clip(img + rng.integers(0, 20, img.shape), 0, 255).astype(np.uint8)
            fr = av.VideoFrame.from_ndarray(img, format="rgb24")
            for p in vs.encode(fr):
                c.mux(p)
        for p in vs.encode():
            c.mux(p)
        if a_s is not None:
            sr, t0 = 44100, 0
            total = int(seconds * sr)
            while t0 < total:
                m = min(1024, total - t0)
                tt = (np.arange(t0, t0 + m) / sr).astype(np.float32)
                x = (0.3 * np.sin(2 * np.pi * 440 * tt)).astype(np.float32)[None, :]
                af = av.AudioFrame.from_ndarray(x, format="fltp", layout="mono")
                af.sample_rate, af.pts, af.time_base = sr, t0, Fraction(1, sr)
                for p in a_s.encode(af):
                    c.mux(p)
                t0 += m
            for p in a_s.encode():
                c.mux(p)
    return path


@pytest.fixture()
def iso(tmp_path, monkeypatch):
    """History and observation folders in a temp dir; models reported unavailable (deterministic plumbing tests)."""
    from echoes import db
    from echoes.services import media, visits

    db.init_db()  # applies the migrations, including 0002 (visits, alerts, settings)
    monkeypatch.setattr(visits, "HISTORY", tmp_path / "history")
    monkeypatch.setattr(visits, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(media, "ready", lambda: {"image": dict(available=False, missing=["vision-species"]),
                                                 "audio": dict(available=False, missing=["audio-species"])})
    return tmp_path


# ------------------------------------------------------------------------------------------------- extraction
def test_probe_and_audio(tmp_path):
    from echoes.services import extract

    v = make_video(tmp_path / "a.mp4")
    pr = extract.probe(v)
    assert pr["has_audio"] and 3.5 < pr["duration_s"] < 4.6 and pr["width"] == 320
    au = extract.extract_audio(v, tmp_path / "out" / "a.wav")
    assert au["has_audio"] and au["sample_rate"] == 32000 and 3.5 < au["duration_s"] < 4.6 and not au["silent"]
    import soundfile as sf

    info = sf.info(au["path"])
    assert info.samplerate == 32000 and info.channels == 1

    nv = make_video(tmp_path / "b.mp4", audio=False)
    assert extract.probe(nv)["has_audio"] is False
    r = extract.extract_audio(nv, tmp_path / "out" / "b.wav")
    assert r["has_audio"] is False and r["reason"] == "No audio found in this video"


def test_frame_selection(tmp_path):
    from echoes.services import extract

    v = make_video(tmp_path / "a.mp4", seconds=6)
    frames = extract.sample_frames(v, 6.0, 0.5, 12)
    assert 8 <= len(frames) <= 12 and all(0 <= t <= 6.1 for t, _ in frames)
    kept, info = extract.select_clear(frames, 3, 60.0, 0.08, 6)
    assert 1 <= len(kept) <= 3 and info["kept"] == len(kept)
    assert [k["time_s"] for k in kept] == sorted(k["time_s"] for k in kept)

    d = make_video(tmp_path / "d.mp4", dark=True, audio=False)
    kept, info = extract.select_clear(extract.sample_frames(d, 4.0, 1.0, 8), 12, 60.0, 0.08, 6)
    assert kept == [] and info["dark"] == info["candidates"] > 0


def test_not_a_video(tmp_path):
    from echoes.services import extract

    p = tmp_path / "x.mp4"
    p.write_bytes(b"this is not a video")
    with pytest.raises(extract.ExtractError):
        extract.probe(p)


# ------------------------------------------------------------------------------------------------- across-frame summary
def _fr(t, decision="AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE", taxon=None, conf=0.3, crops=(), n=None):
    """A hand-built frame entry in the shape _frame_entry writes (algorithm test input, not a model result)."""
    animals = [dict(category="KNOWN_SPECIES" if c else "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE", taxon_id=c, species=f"S{c}" if c else None,
                    common=f"C{c}" if c else None, confidence=0.9 if c else 0.2, detector_label="animal") for c in crops]
    return dict(time_s=float(t), status="completed", decision=decision, taxon_id=taxon, species=f"S{taxon}" if taxon else None,
                common=f"C{taxon}" if taxon else None, confidence=conf, animals=animals,
                animal_count=len(animals) if n is None else n)


def test_video_summary_support_counts_and_messages():
    from echoes.ml.decision import KNOWN
    from echoes.services.visits import ANIMAL_UNCERTAIN, NO_ANIMAL, _video_summary

    # species 1 named on 3 crops in one frame and in 3 frames in all; species 2 named in a single frame only;
    # weak frames in between (animal boxes, no name) must not cancel species 1; the count is a per-frame maximum
    tl = [_fr(0, KNOWN, 1, 0.8, crops=(1, 1, 1)), _fr(1, crops=(None, None), n=5), _fr(2, KNOWN, 1, 0.7, crops=(1,)),
          _fr(3, KNOWN, 2, 0.97, crops=(2,)), _fr(4, KNOWN, 1, 0.6, crops=(None,)), dict(time_s=5.0, status="unclear")]
    s = _video_summary(tl, 2)
    assert s["status"] == "species" and [x["taxon_id"] for x in s["species"]] == [1]
    sp = s["species"][0]
    assert sp["frames"] == 3 and sp["max_visible"] == 3 and sp["max_visible_at_s"] == 0.0 and sp["best_confidence"] == 0.9
    assert [x["taxon_id"] for x in s["review"]] == [2] and "only 1 frame" in s["review"][0]["review_reason"]
    assert s["max_animals_visible"] == 5 and s["max_animals_at_s"] == 1.0  # largest single frame, never a sum (would be 12)
    assert s["frames_analysed"] == 5 and s["frames_with_animals"] == 5

    u = _video_summary([_fr(0, crops=(None, None)), _fr(1, crops=(None,))], 2)
    assert u["status"] == "animal_uncertain" and u["message"] == ANIMAL_UNCERTAIN and u["species"] == []
    e = _video_summary([_fr(0, "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION"), _fr(1)], 2)
    assert e["status"] == "no_animal" and e["message"] == NO_ANIMAL and e["max_animals_visible"] == 0
    one = _video_summary([_fr(0, KNOWN, 7, 0.9, crops=(7,))], 2)  # a one-frame clip: one frame is all there is
    assert one["min_support_frames"] == 1 and [x["taxon_id"] for x in one["species"]] == [7]


def test_video_summary_isolated_boxes_not_counted():
    from echoes.services.visits import NO_ANIMAL, _video_summary

    # 10 frames 1 s apart; single boxes at 2 s and 8 s with no box in the neighbouring frames (false detections)
    tl = [_fr(t, crops=(None,) if t in (2, 8) else ()) for t in range(10)]
    s = _video_summary(tl, 2)
    assert s["status"] == "no_animal" and s["message"] == NO_ANIMAL and s["frames_with_animals"] == 0
    assert len(s["isolated_boxes"]) == 2 and tl[2]["animal_confirmed"] is False and tl[0]["animal_confirmed"] is None
    # the same box in two neighbouring frames is confirmed; a blurred (skipped) frame between them does not break it
    tl = [_fr(0), _fr(1, crops=(None,)), dict(time_s=2.0, status="unclear"), _fr(3, crops=(None,)), _fr(4)]
    s = _video_summary(tl, 2)
    assert s["status"] == "animal_uncertain" and s["frames_with_animals"] == 2 and s["isolated_boxes"] == []


def test_animal_evidence_frames_decide_over_sound():
    from echoes.ml.decision import UNFAMILIAR
    from echoes.services.visits import _animal_evidence, _video_summary

    # an unfamiliar biological sound must not turn empty frames into "Animal detected"; with nothing to see it counts
    heard = dict(status="completed", decision=UNFAMILIAR, biological_windows=7)
    empty = _video_summary([_fr(t) for t in range(5)], 2)
    assert _animal_evidence(dict(video=dict(summary=empty), audio=heard)) is False
    seen = _video_summary([_fr(t, crops=(None,)) for t in range(5)], 2)
    assert _animal_evidence(dict(video=dict(summary=seen), audio=heard)) is True
    assert _animal_evidence(dict(audio=heard)) is True  # audio only
    assert _animal_evidence(dict(audio=dict(heard, biological_windows=0))) is False


# ------------------------------------------------------------------------------------------------- history flow
def test_upload_flow_without_models(iso):
    from echoes.services import visits

    src = make_video(iso / "clip.mp4")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    tmp = iso / "upload.mp4"
    tmp.write_bytes(src.read_bytes())
    v = visits.create_upload(tmp, "clip.mp4")
    assert v["status"] == "uploaded" and v["source"] == "upload" and v["has_audio"] is True
    visits.process_visit(None, v["id"])
    d = visits.get(v["id"])
    st = d["steps"]
    assert st["extracting"]["status"] == "completed"
    assert st["images"]["status"] == "skipped" and "Not available" in st["images"]["message"]
    assert st["audio"]["status"] == "skipped" and "Not available" in st["audio"]["message"]
    assert st["combining"]["status"] == "completed" and st["saved"]["status"] == "completed"
    o = d["result"]["overall"]
    assert o["species"] is None and o["confidence"] is None  # nothing invented
    assert d["folder"].startswith("Unidentified_")
    folder = visits.HISTORY / d["folder"]
    assert (folder / "result.json").exists() and (folder / "audio" / "audio.wav").exists()
    assert len(list((folder / "frames").glob("*.jpg"))) >= 1
    assert hashlib.sha256((folder / "video.mp4").read_bytes()).hexdigest() == digest  # original untouched
    assert d["result"]["behaviour"]["status"] == "not_connected"
    doc = json.loads((folder / "result.json").read_text(encoding="utf8"))
    assert doc["id"] == v["id"]


def test_upload_without_audio_and_dark(iso):
    from echoes.services import visits

    tmp = make_video(iso / "dark.mp4", dark=True, audio=False)
    v = visits.create_upload(tmp, "dark.mp4")
    visits.process_visit(None, v["id"])
    d = visits.get(v["id"])
    assert d["steps"]["audio"]["message"] == "No audio found in this video"
    assert "No clear image found" in d["steps"]["images"]["message"]
    assert d["has_audio"] is False


def test_live_visit_rename_and_retry(iso):
    from echoes.ml.decision import KNOWN, UNFAMILIAR
    from echoes.services import visits

    v = visits.create_live_visit("2026-12-19T13:12:10Z", None, None, None, 0.41, UNFAMILIAR, None)
    assert v["folder"].startswith("Unidentified_") and v["status"] == "recording"
    visits.add_live_detections(v["id"], [dict(t="2026-12-19T13:12:12Z", taxon_id=43448, species="Macaca radiata",
                                              common="Bonnet Macaque", confidence=0.9, decision=KNOWN)], "2026-12-19T13:12:40Z")
    rec = make_video(iso / "rec.webm.mp4")
    out = visits.finish_live_visit(v["id"], rec, ".mp4", None, [])
    assert out["visit_id"] == v["id"]
    visits.process_visit(None, v["id"])
    d = visits.get(v["id"])
    assert d["folder"].startswith("Bonnet-Macaque_") and d["duration_s"] == pytest.approx(30.0)
    assert (visits.HISTORY / d["folder"] / "video.mp4").exists()
    # retry one step: only it, combining and saving run again
    visits.process_visit(None, v["id"], only=["audio", "combining", "saved"])
    assert visits.get(v["id"])["steps"]["extracting"]["status"] == "completed"


def test_recover_marks_interrupted(iso):
    from echoes.ml.decision import KNOWN
    from echoes.services import visits

    v = visits.create_live_visit(None, 43448, "Macaca radiata", "Bonnet Macaque", 0.9, KNOWN, None)
    visits.recover()
    assert visits.get(v["id"])["status"] == "interrupted"


# ------------------------------------------------------------------------------------------------- alerts / settings
def test_alert_once_per_visit(iso):
    from echoes.ml.decision import KNOWN
    from echoes.services import alerts, settings, visits

    settings.update({"dangerous_taxa": [43448]})
    try:
        v = visits.create_live_visit(None, 43448, "Macaca radiata", "Bonnet Macaque", 0.9, KNOWN, None)
        assert v["danger"] is True
        a1, c1 = alerts.raise_alert(v["id"], 43448, "Macaca radiata", "Bonnet Macaque", 0.9, False)
        a2, c2 = alerts.raise_alert(v["id"], 43448, "Macaca radiata", "Bonnet Macaque", 0.95, False)
        assert c1 and not c2 and a1["id"] == a2["id"]
        lst = alerts.listing()
        assert lst["unread"] >= 1 and lst["items"][0]["visit_id"] == v["id"]
        alerts.mark(a1["id"], acknowledged=True)
        assert alerts.listing()["items"][0]["read"] is True
        u = visits.create_live_visit(None, 9999999, "X y", "Other", 0.9, KNOWN, None)
        assert u["danger"] is False
    finally:
        settings.update({"dangerous_taxa": []})


def test_settings_validation(iso):
    from echoes.services import settings

    with pytest.raises(ValueError):
        settings.validate({"absence_timeout_s": -3})
    with pytest.raises(ValueError):
        settings.validate({"no_such_setting": 1})
    assert settings.validate({"absence_timeout_s": 20})["absence_timeout_s"] == 20


# ------------------------------------------------------------------------------------------------- behaviour slot
def slow_ok(inp):
    return dict(status="completed", primaryBehaviour="foraging", confidence=0.7, explanation="test double",
                segments=[dict(startSec=0, endSec=2, behaviour="foraging", confidence=0.7)])


def broken(inp):
    raise RuntimeError("boom")


def test_behaviour_slot(iso, monkeypatch):
    from echoes.services import behaviour, settings

    assert behaviour.analyze_behaviour({})["status"] == "not_connected"
    monkeypatch.setenv("ECHOES_BEHAVIOUR_MODEL", "test_visits:slow_ok")
    assert behaviour.analyze_behaviour({})["status"] == "not_connected"  # configured but not enabled
    settings.update({"behaviour_enabled": True})
    try:
        out = behaviour.analyze_behaviour({"visitId": "x"})
        assert out["status"] == "completed" and out["segments"][0]["behaviour"] == "foraging"
        monkeypatch.setenv("ECHOES_BEHAVIOUR_MODEL", "test_visits:broken")
        assert behaviour.analyze_behaviour({})["status"] == "failed"
    finally:
        settings.update({"behaviour_enabled": False})


# ------------------------------------------------------------------------------------------------- API
def test_api_auth_and_upload(client, iso):
    r = client.put("/api/settings", json={"absence_timeout_s": 20})
    assert r.status_code == 403  # anonymous read-only (viewer) access cannot change settings
    assert client.put("/api/settings", json={"absence_timeout_s": 20}, headers=RESEARCHER).status_code == 200
    assert client.put("/api/settings", json={"behaviour_enabled": True}, headers=RESEARCHER).status_code == 403
    assert client.put("/api/settings", json={"absence_timeout_s": 15}, headers=ADMIN).status_code == 200
    assert client.put("/api/settings", json={"absence_timeout_s": "x"}, headers=RESEARCHER).status_code == 422

    assert client.post("/api/videos", files={"video": ("a.txt", b"hello", "text/plain")}, headers=RESEARCHER).status_code == 415
    assert client.post("/api/videos", files={"video": ("a.mp4", b"not a video", "video/mp4")}, headers=RESEARCHER).status_code == 422
    v = make_video(iso / "api.mp4", audio=False)
    assert client.post("/api/videos", files={"video": ("a.mp4", v.read_bytes(), "video/mp4")}).status_code == 403
    r = client.post("/api/videos", files={"video": ("a.mp4", v.read_bytes(), "video/mp4")}, headers=RESEARCHER)
    assert r.status_code == 201, r.text
    j = r.json()
    assert j["has_audio"] is False and j["status"] == "uploaded"
    vid = j["id"]
    assert client.get(f"/api/visits/{vid}/file/video.mp4").status_code == 403  # raw recording: researcher only
    assert client.get(f"/api/visits/{vid}/file/video.mp4", headers=RESEARCHER).status_code == 200
    tok = client.get(f"/api/visits/{vid}", headers=RESEARCHER).json()["file_token"]
    assert client.get(f"/api/visits/{vid}/file/video.mp4?t={tok}").status_code == 200
    assert client.get(f"/api/visits/{vid}/file/video.mp4?t=1.bad").status_code == 403
    assert client.get(f"/api/visits/{vid}/file/../../etc/passwd", headers=RESEARCHER).status_code == 404
    rng = client.get(f"/api/visits/{vid}/file/video.mp4", headers={**RESEARCHER, "Range": "bytes=0-99"})
    assert rng.status_code == 206 and len(rng.content) == 100  # seeking in the browser player
    assert client.post(f"/api/visits/{vid}/analyse", headers=RESEARCHER).status_code == 202
    assert client.get("/api/behaviour/status").json()["status"] == "not_connected"
    assert client.delete(f"/api/visits/{vid}").status_code == 403
    assert client.delete(f"/api/visits/{vid}", headers={"X-API-Key": "wrong-key-wrong-key-123"}).status_code == 401


def test_api_live_start_raises_alert(client, iso):
    from echoes.ml.decision import KNOWN

    assert client.put("/api/settings", json={"dangerous_taxa": [43448]}, headers=RESEARCHER).status_code == 200
    try:
        r = client.post("/api/visits/live/start", data=dict(taxon_id=43448, species="Macaca radiata", common="Bonnet Macaque",
                                                            confidence=0.88, decision=KNOWN), headers=RESEARCHER)
        assert r.status_code == 201, r.text
        j = r.json()
        assert j["visit"]["danger"] and j["alert"]["visit_id"] == j["visit"]["id"]
        again = client.post(f"/api/visits/{j['visit']['id']}/alert", headers=RESEARCHER).json()
        assert again["created"] is False
        assert client.get("/api/alerts").json()["unread"] >= 1
    finally:
        client.put("/api/settings", json={"dangerous_taxa": []}, headers=RESEARCHER)


# ------------------------------------------------------------------------------------------------- real models
@needs_models
def test_frame_with_models(tmp_path):
    """A real dataset photo through analyzeMedia: the result format the Live Camera uses."""
    from echoes.config import RAW
    from echoes.services import media

    photos = sorted((RAW / "inat" / "photos").glob("*.jpg"))[:1]
    if not photos:
        pytest.skip("no dataset photos in the store")
    r = media.analyze_media("frame", photos[0], tmp_path / "art")
    assert r["status"] == "completed" and r["decision"] in ("KNOWN_SPECIES", "UNFAMILIAR_BIOLOGICAL_PATTERN",
                                                             "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION",
                                                             "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE")
    if r["decision"] != "KNOWN_SPECIES":
        assert r["species"] is None  # never forced into a known species
