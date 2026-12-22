"""Unit tests of input handling, privacy, agents' failure isolation, priority scoring, explanations and the database."""
import time
from pathlib import Path

import numpy as np
import pytest


def tone_wav(path: Path, seconds=6.0, sr=32000, f=3000.0):
    import soundfile as sf

    t = np.arange(int(seconds * sr)) / sr
    sf.write(path, (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32), sr)
    return path


def test_audio_decode_windows_quality(tmp_path):
    from echoes.ml.audio.io import SR, WIN, decode, quality_dict, windows

    x, info = decode(tone_wav(tmp_path / "a.wav", 12.0))
    assert abs(x.size / SR - 12.0) < 0.05
    w, starts = windows(x)
    assert w.shape[1] == WIN and len(w) >= 2
    q = quality_dict(x)
    assert q["clipping_fraction"] == 0


def test_corrupt_audio_is_rejected(tmp_path):
    from echoes.ml.audio.io import AudioDecodeError, decode

    p = tmp_path / "bad.wav"
    p.write_bytes(b"RIFF\x00\x00\x00\x00WAVEgarbage" * 3)
    with pytest.raises(AudioDecodeError):
        decode(p)


def test_image_load_rejects_non_images_and_drops_gps():
    from PIL import Image

    from echoes.ml.vision.quality import ImageDecodeError, degrade, exif_summary, load, phash

    with pytest.raises(ImageDecodeError):
        load(b"definitely not an image")
    im = Image.fromarray((np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8))
    assert "has_gps" not in exif_summary(im)
    assert phash(im) == phash(im.copy())
    for k, lv in (("blur", 3), ("dark", 0.3), ("infrared", 1.0), ("occlusion", 0.3), ("lowres", 0.25), ("noise", 0.1)):
        assert degrade(im, k, lv).size == im.size


def test_privacy_blur_changes_region_only():
    from PIL import Image

    from echoes.ml.render import blur_regions

    a = (np.random.default_rng(1).random((100, 100, 3)) * 255).astype(np.uint8)
    im = Image.fromarray(a)
    out = np.asarray(blur_regions(im, [(10, 10, 50, 50)]))
    assert not np.array_equal(out[10:50, 10:50], a[10:50, 10:50])
    assert np.array_equal(out[60:, 60:], a[60:, 60:])


def test_spectrogram_png(tmp_path):
    from echoes.ml.render import spectrogram_png

    x = np.sin(2 * np.pi * 2000 * np.arange(32000 * 3) / 32000).astype(np.float32)
    r = spectrogram_png(x, 32000, tmp_path / "s.png")
    assert Path(r["path"]).exists() and r["seconds"] == pytest.approx(3.0)


def test_sniff_and_metadata_validation():
    from echoes.agents.data import DataQualityAgent, sniff

    assert sniff(b"\xff\xd8\xff\xe0")[0] == "image"
    assert sniff(b"fLaC\x00\x00")[0] == "audio"
    assert sniff(b"MZ\x90\x00")[0] is None  # executables are not media
    q = DataQualityAgent()
    r = q.check_metadata(lat=0.0, lon=0.0, observed_at="2999-01-01T00:00:00", humidity_pct=150)
    assert "lat" not in r["clean"] and "observed_at" not in r["clean"] and "humidity_pct" not in r["clean"]
    assert len(r["issues"]) == 3
    ok = q.check_metadata(lat=11.4, lon=76.7, observed_at="2026-03-01T06:30:00")
    assert ok["clean"]["month"] == 3 and ok["clean"]["hour"] == pytest.approx(6.5)


def test_check_file_rejects_spoofed_extension(tmp_path):
    from echoes.agents.data import DataQualityAgent

    p = tmp_path / "photo.jpg"
    p.write_bytes(b"#!/bin/sh\necho hi\n")
    r = DataQualityAgent().check_file(p, "image")
    assert not r["ok"]


def test_agent_failure_and_timeout_are_isolated():
    from echoes.agents.base import FAILED, OK, TIMEOUT, Agent

    a = Agent()
    a.timeout_s = 0.5
    assert a.run(lambda: 42).status == OK
    r = a.run(lambda: 1 / 0)
    assert r.status == FAILED and "ZeroDivisionError" in r.error
    assert a.run(lambda: time.sleep(2)).status == TIMEOUT


def test_priority_noise_is_zero_and_artefacts_penalised():
    from echoes.agents.investigation import InvestigationAgent
    from echoes.ml.decision import NOISE, UNFAMILIAR

    inv = InvestigationAgent()
    mod = {"audio": dict(category=UNFAMILIAR, novelty=0.95, p_correct=0.8, biological_activity=0.9)}
    good = inv.observation_priority(UNFAMILIAR, mod, None, None)
    win = dict(biological=True, environment=dict(geophony=0.9, machine=0.0, human=0.0))
    bad = inv.observation_priority(UNFAMILIAR, mod, None, None, audio_out=dict(windows=[win]))
    assert bad["score"] < good["score"]
    assert inv.observation_priority(NOISE, mod, None, None)["score"] == 0.0
    assert "not a discovery probability" in good["method"]


def test_narration_never_claims_new_species():
    from echoes.agents.explain import ExplainabilityAgent
    from echoes.ml.decision import UNFAMILIAR

    m = dict(category=UNFAMILIAR, confidence=0.3, novelty=0.97, thresholds=dict(t_unknown=0.8), reasons=["novel"],
             top=[dict(name="Genus species", common="Thing", probability=0.3)])
    n = ExplainabilityAgent().narrate(UNFAMILIAR, None, {"image": m}, None, None, None,
                                      [dict(name="Genus species", common="Thing", similarity=0.6)], ["audio"])
    text = " ".join(n["lines"] + n["caveats"]).lower()
    assert "never a confirmed new species" in text
    assert "new species discovered" not in text and "discovered a new species" not in text
    assert any("missing evidence" in l.lower() for l in n["lines"])


def test_public_coordinates_generalise_sensitive():
    from echoes.db import public_coords

    assert public_coords(11.4123, 76.7034, False) == (11.4123, 76.7034)
    lat, lon = public_coords(11.4123, 76.7034, True)
    assert (lat, lon) == (11.4, 76.8) or abs(lat - 11.4) < 0.11 and abs(lon - 76.7) < 0.11
    assert public_coords(None, None, True) == (None, None)


def test_database_migration_and_vector_search():
    from echoes import db

    db.init_db()
    with db.session() as s:
        for i, v in enumerate(([1, 0, 0], [0.9, 0.1, 0], [0, 1, 0])):
            s.add(db.Observation(id=f"t-{i}", status="done"))
            s.flush()
            s.add(db.Embedding(observation_id=f"t-{i}", modality="image", space="unit", dim=3, vector=db.to_blob(np.array(v))))
    hits = db.VectorIndex.search("image", "unit", np.array([1.0, 0, 0]), k=2, exclude="t-0")
    assert hits[0][0] == "t-1"


def test_checkpoint_checksum_detects_tampering(tmp_path, monkeypatch):
    from echoes.ml import training

    monkeypatch.setattr(training, "CKPT", tmp_path)
    training.save_checkpoint("unit-model", "v1", {"w": [1, 2, 3]}, {"task": "unit"})
    st, card = training.load_checkpoint("unit-model", "v1")
    assert st["w"] == [1, 2, 3]
    p = tmp_path / "unit-model" / "v1" / "model.pt"
    p.write_bytes(p.read_bytes() + b"tamper")
    with pytest.raises(RuntimeError):
        training.load_checkpoint("unit-model", "v1")


def test_rate_limiter():
    from fastapi import HTTPException

    from echoes.api.security import RateLimiter

    rl = RateLimiter()
    for _ in range(5):
        rl.check("k", 1, 5)
    with pytest.raises(HTTPException) as e:
        rl.check("k", 1, 5)
    assert e.value.status_code == 429


def test_token_view_matches_eager_loading(tmp_path, monkeypatch):
    from echoes.pipelines import embed

    monkeypatch.setattr(embed, "PHOTO_DIR", tmp_path)
    rng = np.random.default_rng(6)
    for c in range(2):
        np.save(tmp_path / f"tokens_{c:05d}.npy", rng.standard_normal((5, 257, 1024)).astype(np.float16))
    addr = [(1, 3), (0, 0), (1, 1), (0, 4)]
    v = embed.TokenView(addr)
    eager = embed.load_tokens(addr)
    assert len(v) == 4 and v.shape == eager.shape
    assert np.array_equal(v[np.array([2, 0])], eager[[2, 0]])
    assert np.array_equal(v[1:3], eager[1:3])
    assert np.array_equal(v[3], eager[3])


def test_display_copy_blurs_people_and_vehicles_per_policy(tmp_path, monkeypatch):
    """The dashboard copy blurs people and vehicles above the cut-offs in configs/privacy.json; recognition inputs and
    everything below the cut-offs are untouched. Detector and photo model are stand-ins (no weights are loaded)."""
    import numpy as np
    from PIL import Image

    from echoes.agents import visual
    from echoes.ml.vision import detector as detmod
    from echoes.ml.vision import model as vmod

    rng = np.random.default_rng(0)
    arr = (rng.random((240, 320, 3)) * 255).astype(np.uint8)  # texture everywhere: blurring lowers local variance
    src = tmp_path / "scene.png"
    Image.fromarray(arr).save(src)
    boxes = dict(person=[0.05, 0.10, 0.25, 0.50], vehicle=[0.60, 0.50, 0.30, 0.30], weak_person=[0.35, 0.10, 0.15, 0.30])

    class FakeDetector:
        name, version = "coco", "stand-in"  # as the COCO finder: no second finder runs

        def detect(self, im):
            return [dict(group="person", label="person", score=0.90, bbox=boxes["person"]),
                    dict(group="vehicle", label="car", score=0.80, bbox=boxes["vehicle"]),
                    dict(group="person", label="person", score=0.55, bbox=boxes["weak_person"])]  # below 0.6

    class FakeVision:
        version, labels, T = "stand-in", ["x"], 1.0

        def tokens(self, crops):
            return np.zeros((len(crops), 4), np.float32)

        def from_tokens(self, tok):
            n = len(tok)
            return dict(logits=np.zeros((n, 1)), emb=np.zeros((n, 4)), frozen=np.zeros((n, 4)), hier=None)

    monkeypatch.setattr(detmod.Detector, "get", classmethod(lambda cls: FakeDetector()))
    monkeypatch.setattr(vmod.VisionModel, "get", classmethod(lambda cls, version=None: FakeVision()))
    monkeypatch.setattr(visual, "image_activity_model", lambda: None)
    pol = visual.privacy_policy()
    out = visual.VisualAgent().analyze(str(src), tmp_path / "art")
    disp = np.asarray(Image.open(out["display"]).convert("L"), dtype=float)
    orig = np.asarray(Image.fromarray(arr).convert("L"), dtype=float)

    def roughness(a, b):  # mean absolute difference between neighbouring pixels inside a box
        x, y, w, h = b
        r = a[int((y + 0.05) * 240):int((y + h - 0.05) * 240), int((x + 0.05) * 320):int((x + w - 0.05) * 320)]
        return np.abs(np.diff(r, axis=1)).mean()

    assert roughness(disp, boxes["person"]) < 0.3 * roughness(orig, boxes["person"])            # blurred
    assert roughness(disp, boxes["weak_person"]) > 0.7 * roughness(orig, boxes["weak_person"])  # below the cut-off: kept
    if pol["blur_vehicles"]:
        assert roughness(disp, boxes["vehicle"]) < 0.3 * roughness(orig, boxes["vehicle"])
        assert out["privacy"]["vehicles_blurred"] == 1
    else:
        assert out["privacy"]["vehicles_blurred"] == 0
    assert out["privacy"]["people_blurred"] == 1 and out["privacy"]["person_min_score"] == pol["person_min_score"]
