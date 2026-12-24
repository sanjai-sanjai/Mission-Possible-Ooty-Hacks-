"""History visits: one folder per live-camera visit or uploaded video, and the video processing flow.

Flow for a saved video (live recording or upload), each step with its own status (waiting / processing / completed /
skipped / failed) and retry:

  extracting -> images | audio | video -> combining -> saved   (+ behaviour slot afterwards, never blocking)

  extracting  frames sampled across the whole video, blurred / dark / near-duplicate frames dropped (non-AI), the
              clearest kept with timestamps; audio track to mono 32 kHz WAV. The original file is never modified.
  images      each kept frame analysed as a photo (analyzeMedia "image")
  audio       the audio track analysed by the acoustic models (analyzeMedia "audio")
  video       there is no video model: frames across the whole video are analysed as photos to build the
              detection timeline (frames already analysed in "images" are reused, not re-run)
  combining   the existing fusion / final decision (analyzeMedia "combine" through the orchestrator); the
              observation also appears in tabs 1-7, and unfamiliar patterns in the Unknown discovery tab
  saved       result.json written into the folder; folder named <Species>_<YYYY-MM-DD_HH-MM-SS>

A failing step never stops the others; nothing is invented when a model returns no value.
"""
from __future__ import annotations

import json
import re
import shutil
import time
import uuid
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import delete as sql_delete
from sqlalchemy import or_, select

from .. import db
from ..config import STORE, UPLOADS
from ..ml.decision import KNOWN, NOISE, UNFAMILIAR
from ..utils.logs import log
from . import clip, extract, media, settings, video_animals
from . import place as places
from .behaviour import NOT_CONNECTED, analyze_behaviour

HISTORY = STORE / "history"
STEPS = ["uploading", "extracting", "images", "audio", "video", "combining", "saved"]
MOST_FRAMES = 80  # frames of one video that are searched for animals when every animal is followed and outlined
ANALYSIS_STEPS = ["extracting", "images", "audio", "video", "combining", "saved"]


# ------------------------------------------------------------------------------------------------------- helpers
def _utc(dt_str: str | None) -> datetime:
    if not dt_str:
        return db.now()
    s = dt_str.strip().replace("Z", "+00:00")
    d = datetime.fromisoformat(s)
    if d.tzinfo is not None:
        d = d.astimezone(timezone.utc).replace(tzinfo=None)
    return d


def _local(d: datetime) -> datetime:
    return d.replace(tzinfo=timezone.utc).astimezone()


def safe_name(s: str | None) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", (s or "").strip()).strip("-")
    return s[:60] or "Unidentified"


def _unique_folder(label: str | None, when_utc: datetime, exclude: str | None = None) -> str:
    base = f"{safe_name(label)}_{_local(when_utc):%Y-%m-%d_%H-%M-%S}"
    name, k = base, 2
    while (HISTORY / name).exists() and name != exclude:
        name, k = f"{base}_{k}", k + 1
    return name


def vdir(v: db.Visit) -> Path:
    return HISTORY / v.folder


def _rel(base: Path, p) -> str | None:
    """Path relative to a visit folder (files are always addressed relative to their folder)."""
    if not p:
        return None
    try:
        return Path(p).resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return None


def _steps(initial: str = "waiting", done: tuple = ()) -> dict:
    return {k: dict(status="completed" if k in done else initial, message=None) for k in STEPS}


def as_dict(v: db.Visit, detail: bool = False) -> dict:
    r = v.result or {}
    shot = (vdir(v) / "screenshot.jpg").exists()
    out = dict(id=v.id, source=v.source, folder=v.folder, status=v.status, taxon_id=v.taxon_id, species=v.species,
               common=v.common, confidence=v.confidence, decision=v.decision, danger=v.danger,
               started_at=v.started_at.isoformat() if v.started_at else None,
               last_seen=v.last_seen.isoformat() if v.last_seen else None, duration_s=v.duration_s, has_audio=v.has_audio,
               original_name=v.original_name, observation_id=v.observation_id, error=v.error,
               screenshot=f"/api/visits/{v.id}/file/screenshot.jpg" if shot else None,
               camera=r.get("camera"), place=r.get("place"), sensitive=_sensitive(v.taxon_id),  # the API shows it through places.view()
               needs_review=bool((r.get("overall") or {}).get("needs_review")),
               behaviour_status=(r.get("behaviour") or {}).get("status", "not_connected"))
    if detail:
        out.update(steps=v.steps or {}, result=r, live=v.live or {}, files=_files(v))
    return out


def _sensitive(taxon_id) -> bool:
    """A threatened species: its place is generalised for callers without exact access."""
    if taxon_id is None:
        return False
    from ..ml.datasets import taxonomy as tx

    return bool(tx.is_sensitive(int(taxon_id)))


def _files(v: db.Visit) -> list[dict]:
    d = vdir(v)
    if not d.exists():
        return []
    return [dict(path=p.relative_to(d).as_posix(), bytes=p.stat().st_size) for p in sorted(d.rglob("*")) if p.is_file()]


def _save(v_id: str, **kw):
    with db.session() as s:
        v = s.get(db.Visit, v_id)
        for k, val in kw.items():
            setattr(v, k, val)


def _write_result_json(v_id: str):
    with db.session() as s:
        v = s.get(db.Visit, v_id)
        d = vdir(v)
        if d.exists():
            doc = dict(as_dict(v, detail=False), steps=v.steps, live=v.live,
                       result={k: x for k, x in (v.result or {}).items() if k != "place"},
                       note="Predictions come from the ECHOES models; fields a model did not return are absent or 'Not available'.")
            doc["place"] = places.view(doc["place"], doc["sensitive"], exact=not doc["sensitive"])  # the folder may be shared
            (d / "result.json").write_text(json.dumps(doc, indent=1, default=str), encoding="utf8")


# ------------------------------------------------------------------------------------------------------- creation
def create_live_visit(started_at: str | None, taxon_id, species, common, confidence, decision, screenshot: bytes | None,
                      user: str | None = None, place: dict | None = None, camera: str | None = None) -> dict:
    """A live visit starts at the first detection: folder + arrival screenshot + where the camera is. The video arrives
    at finish."""
    when = _utc(started_at)
    vid = uuid.uuid4().hex[:16]
    label = (common or species) if decision == KNOWN else None
    folder = _unique_folder(label, when)
    d = HISTORY / folder
    d.mkdir(parents=True, exist_ok=True)
    if screenshot:
        from ..ml.vision.quality import load

        load(screenshot).save(d / "screenshot.jpg", quality=90)  # decoded and re-encoded: never trust client bytes
    known = decision == KNOWN and taxon_id is not None
    with db.session() as s:
        s.add(db.Visit(id=vid, source="live", folder=folder, status="recording", taxon_id=int(taxon_id) if known else None,
                       species=species if known else None, common=common if known else None,
                       confidence=float(confidence) if confidence is not None else None, decision=decision,
                       danger=bool(known and settings.is_dangerous(taxon_id)), started_at=when, last_seen=when,
                       steps=_steps(), result=dict(created_by=user, place=place, **(dict(camera=camera) if camera else {})),
                       live=dict(detections=[dict(t=when.isoformat(), taxon_id=taxon_id if known else None, species=species,
                                                   common=common, confidence=confidence, decision=decision)])))
    with db.session() as s:
        return as_dict(s.get(db.Visit, vid))


def add_live_detections(vid: str, detections: list[dict], last_seen: str | None):
    with db.session() as s:
        v = s.get(db.Visit, vid)
        if v is None:
            raise KeyError(vid)
        live = dict(v.live or {})
        det = list(live.get("detections") or []) + [dict(d) for d in detections[:200]]
        live["detections"] = det[-500:]
        v.live = live
        if last_seen:
            v.last_seen = _utc(last_seen)
        if v.taxon_id is None:  # the visit began with an unidentified animal; adopt the first known species
            k = next((d for d in detections if d.get("decision") == KNOWN and d.get("taxon_id")), None)
            if k:
                v.taxon_id, v.species, v.common, v.confidence = int(k["taxon_id"]), k.get("species"), k.get("common"), k.get("confidence")
                v.decision = KNOWN
                v.danger = settings.is_dangerous(v.taxon_id)


def finish_live_visit(vid: str, video_tmp: Path, ext: str, last_seen: str | None, detections: list[dict]) -> dict:
    if detections or last_seen:
        add_live_detections(vid, detections or [], last_seen)
    with db.session() as s:
        v = s.get(db.Visit, vid)
        if v is None:
            raise KeyError(vid)
        if v.status not in ("recording", "interrupted"):
            raise ValueError(f"visit is already {v.status}")
        dst = vdir(v) / f"video{ext}"
        shutil.move(str(video_tmp), dst)
        v.duration_s = max(0.0, (v.last_seen - v.started_at).total_seconds()) if v.last_seen else None
        v.status = "processing"
        st = dict(v.steps or _steps())
        st["uploading"] = dict(status="completed", message="recording saved")
        v.steps = st
        r = dict(v.result or {})
        r["video_file"] = dst.name
        v.result = r
    return start_processing(vid)


def create_upload(tmp: Path, original_name: str, user: str | None = None, place: dict | None = None) -> dict:
    """Validate (by decoding, not by extension) and store an uploaded video. Analysis starts with start_processing.
    place is where it was uploaded, or where it was filmed when the user set it by hand (source "manual")."""
    ext = Path(original_name or "").suffix.lower()
    if ext not in extract.VIDEO_EXT:
        raise ValueError("unsupported file type: upload an MP4, MOV, WebM or AVI video")
    pr = extract.probe(tmp)  # raises ExtractError for anything that is not a decodable video
    when = db.now()
    vid = uuid.uuid4().hex[:16]
    folder = _unique_folder(None, when)
    d = HISTORY / folder
    d.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), d / f"video{ext}")
    with db.session() as s:
        s.add(db.Visit(id=vid, source="upload", folder=folder, status="uploaded", started_at=when,
                       duration_s=pr["duration_s"], has_audio=pr["has_audio"], original_name=(original_name or "")[:200],
                       steps=_steps(done=("uploading",)), result=dict(video_file=f"video{ext}", probe=pr, created_by=user, place=place)))
    with db.session() as s:
        return dict(as_dict(s.get(db.Visit, vid)), probe=pr)


def start_processing(vid: str, only: list[str] | None = None) -> dict:
    from ..api import jobs

    with db.session() as s:
        v = s.get(db.Visit, vid)
        if v is None:
            raise KeyError(vid)
        st = dict(v.steps or _steps())
        for k in (only or ANALYSIS_STEPS):
            st[k] = dict(status="waiting", message=None)
        v.steps, v.status, v.error = st, "processing", None
    jid = jobs.submit("visit", dict(visit_id=vid, only=only))
    return dict(visit_id=vid, job_id=jid)


# ------------------------------------------------------------------------------------------------------- processing
class _Run:
    def __init__(self, job_id, vid, only):
        self.job_id, self.vid, self.only = job_id, vid, set(only or ANALYSIS_STEPS)

    def need(self, step):
        return step in self.only

    def step(self, name, status, message=None, progress=None):
        with db.session() as s:
            v = s.get(db.Visit, self.vid)
            st = dict(v.steps or {})
            st[name] = dict(status=status, message=message, at=db.now().isoformat())
            v.steps = st
        if self.job_id and progress is not None:
            db.job_update(self.job_id, progress=progress, message=f"{name}: {status}")

    def result(self, **kw):
        with db.session() as s:
            v = s.get(db.Visit, self.vid)
            r = dict(v.result or {})
            r.update(kw)
            v.result = r
            return r


def _frame_entry(d: Path, t, path, r: dict) -> dict:
    e = dict(time_s=round(float(t), 2), file=_rel(d, path), status=r.get("status"))
    if r.get("status") == "completed":
        e.update(decision=r["decision"], taxon_id=r["taxon_id"], species=r["species"], common=r["common"],
                 confidence=r["confidence"], animals=r["animals"], animal_count=r.get("animal_count"),
                 counts=r.get("counts"),
                 boxes=_rel(d, r.get("boxes")), display=_rel(d, r.get("display")),
                 candidates=r["best"]["candidates"],
                 people_blurred=r.get("people_blurred"))
    else:
        e.update(message=r.get("message") or r.get("error"))
    return e


def _segments(timeline: list[dict]) -> list[dict]:
    """Consecutive timeline frames with the same known species merged into detection segments."""
    segs = []
    for e in timeline:
        if e.get("decision") != KNOWN or not e.get("taxon_id"):
            continue
        if segs and segs[-1]["taxon_id"] == e["taxon_id"] and e["time_s"] - segs[-1]["end_s"] <= 3.5:
            s = segs[-1]
            s["end_s"], s["frames"] = e["time_s"], s["frames"] + 1
            s["max_confidence"] = max(s["max_confidence"], e["confidence"] or 0)
        else:
            segs.append(dict(taxon_id=e["taxon_id"], species=e["species"], common=e["common"], start_s=e["time_s"],
                             end_s=e["time_s"], frames=1, max_confidence=e["confidence"] or 0))
    return segs


def _tally(entries: list[dict], source: str) -> dict:
    """Known species reported by one input: frames/windows supporting it and the best score."""
    out = {}
    for e in entries:
        if e.get("decision") == KNOWN and e.get("taxon_id"):
            t = out.setdefault(e["taxon_id"], dict(taxon_id=e["taxon_id"], species=e.get("species"), common=e.get("common"),
                                                   source=source, count=0, best_confidence=0.0))
            t["count"] += 1
            t["best_confidence"] = max(t["best_confidence"], e.get("confidence") or 0.0)
    return out


NO_ANIMAL = "No animal detected"
ANIMAL_UNCERTAIN = "Animal detected, species uncertain"


def _n_animals(e: dict) -> int:
    n = e.get("animal_count")
    return len(e.get("animals") or []) if n is None else int(n)


def _video_summary(timeline: list[dict], min_support: int) -> dict:
    """Across-frame summary of the frame-by-frame analysis (no model, threshold or label is changed here).

    Species: every frame in which the existing open-set policy named a species (on the whole frame or on an animal
    crop) supports it. Frames where it was not named do not count against it, so weak frames cannot cancel strong
    ones. A species named in fewer than `min_support` frames is listed for review instead of being reported: one
    isolated frame is more likely a mistake than a visit. Animal boxes likewise count only when the previous or next
    analysed frame (within 2.5 sampling intervals) also has one: an isolated box in one frame is listed, not counted.
    Counts are the largest number seen in a single frame, never a sum over frames (the same animal appears in many
    frames). Sets e["animal_confirmed"] on the timeline entries."""
    done = [e for e in timeline if e.get("status") == "completed"]
    need = max(1, min(int(min_support), len(done)))
    times = [e["time_s"] for e in done]
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    window = 2.5 * (gaps[len(gaps) // 2] if gaps else 1.0)
    has = [_n_animals(e) > 0 for e in done]
    for i, e in enumerate(done):
        followed = any(a.get("track") is not None for a in e.get("animals") or [])  # video_animals has already dropped flickers
        near = followed or len(done) < 2 or any(has[j] and abs(times[j] - times[i]) <= window for j in (i - 1, i + 1) if 0 <= j < len(done))
        e["animal_confirmed"] = (has[i] and near) if has[i] else None
    sp, classes, isolated = {}, {}, []
    most, most_at, most_counts, with_animals, unnamed, maybe = 0, None, None, 0, 0, {}
    for e in done:
        an = e.get("animals") or []
        n = _n_animals(e)
        if e["animal_confirmed"] is False:
            isolated += [f"{a.get('detector_label')} {a.get('detector_score') or 0:.2f} at {e['time_s']:.0f} s" for a in an] or [
                f"animal box at {e['time_s']:.0f} s"]
            n = 0
        if n > most:
            most, most_at, most_counts = n, e["time_s"], e.get("counts")
        with_animals += n > 0
        if n:
            c = e.get("counts") or {}
            unnamed = max(unnamed, sum(c.get(k) or 0 for k in ("unfamiliar", "unsure", "too_small")))
            for m in c.get("maybe") or []:  # tiny animals: "Maybe <species>", never counted as that species
                maybe[m["taxon_id"]] = max(maybe.get(m["taxon_id"], m), m, key=lambda x: x["count"])
        for a in an:
            if a.get("detector_label"):
                classes[a["detector_label"]] = classes.get(a["detector_label"], 0) + 1
        named = {}
        for a in an:
            if a.get("category") == KNOWN and a.get("taxon_id"):
                named.setdefault(a["taxon_id"], []).append(a)
        if e.get("decision") == KNOWN and e.get("taxon_id") and e["taxon_id"] not in named:  # named on the whole frame
            named[e["taxon_id"]] = [dict(species=e.get("species"), common=e.get("common"), confidence=e.get("confidence"))]
        for tid, regs in named.items():
            s = sp.setdefault(tid, dict(taxon_id=tid, species=regs[0].get("species"), common=regs[0].get("common"),
                                        source="video", frames=0, count=0, best_confidence=0.0, max_visible=0,
                                        max_visible_at_s=None, first_s=e["time_s"], last_s=e["time_s"]))
            s["frames"] = s["count"] = s["frames"] + 1
            s["best_confidence"] = max(s["best_confidence"], max((r.get("confidence") or 0.0) for r in regs))
            if len(regs) > s["max_visible"]:
                s["max_visible"], s["max_visible_at_s"] = len(regs), e["time_s"]
            s["last_s"] = e["time_s"]
    ranked = sorted(sp.values(), key=lambda s: (-s["frames"], -s["best_confidence"]))
    reported = [s for s in ranked if s["frames"] >= need]
    review = [dict(s, review_reason=f"named in only {s['frames']} frame(s); at least {need} needed") for s in ranked
              if s["frames"] < need]
    reasons = [f"{len(done)} frame(s) analysed across the whole video"]
    if done:
        reasons.append(f"animals detected in {with_animals} frame(s); at most {most} in a single frame"
                       + (f" (at {most_at:.0f} s)" if most_at is not None else ""))
    if set(classes) - {"animal"}:
        reasons.append("animal detector classes (generic COCO categories, not species): "
                       + ", ".join(f"{k} x{v}" for k, v in sorted(classes.items(), key=lambda kv: -kv[1])))
    if isolated:
        reasons.append(f"{len(isolated)} isolated animal box(es) not seen in a neighbouring frame were not counted: "
                       + ", ".join(isolated[:8]) + (" ..." if len(isolated) > 8 else ""))
    if reported:
        status = "species"
        message = "; ".join(f"{s['common'] or s['species']} in {s['frames']} frame(s), up to {s['max_visible']} visible at once"
                            for s in reported)
    elif with_animals:
        status, message = "animal_uncertain", ANIMAL_UNCERTAIN
        reasons.append(f"the species model named no species in at least {need} frame(s)")
    else:
        status, message = "no_animal", NO_ANIMAL
    return dict(status=status, message=message, reasons=reasons, frames_analysed=len(done), frames_with_animals=with_animals,
                max_animals_visible=most, max_animals_at_s=most_at, max_unnamed=unnamed, maybe=list(maybe.values()), detector_classes=classes, min_support_frames=need,
                busiest_frame=None if most_counts is None else dict(time_s=most_at, counts=most_counts),
                isolated_boxes=isolated, species=reported, review=review,
                count_method="largest number of animal boxes in a single frame (detector threshold fitted on validation "
                             "camera locations); never summed across frames")


def process_visit(job_id, visit_id, only=None):
    R = _Run(job_id, visit_id, only)
    S = settings.get()
    with db.session() as s:
        v = s.get(db.Visit, visit_id)
        if v is None:
            raise KeyError(visit_id)
        d = vdir(v)
        res = dict(v.result or {})
        video = d / res.get("video_file", "video.webm")
        source = v.source
    art = d / "artefacts"

    # ---- 1. extracting ----------------------------------------------------------------------------------------------
    if R.need("extracting"):
        R.step("extracting", "processing", progress=0.05)
        try:
            pr = extract.probe(video)
            every, most = float(S["video_sample_every_s"]), int(S["video_timeline_max_frames"])
            if video_animals.available():  # animals are followed from frame to frame: short videos need closer frames
                every, most = min(every, max(0.5, (pr["duration_s"] or 0) / 24)), min(most, MOST_FRAMES)
            frames = extract.sample_frames(video, pr["duration_s"], every, most)
            kept, info = extract.select_clear(frames, S["video_max_images"], S["min_sharpness"], S["min_brightness"],
                                              S["dedupe_hamming"])
            for old in ("frames", "timeline"):
                shutil.rmtree(d / old, ignore_errors=True)
            images, kept_t = [], {round(k["time_s"], 3) for k in kept}
            for i, k in enumerate(kept):
                p = extract.save_frame(k["image"], d / "frames" / f"frame_{i + 1:02d}_{k['time_s']:07.2f}s.jpg")
                images.append(dict(time_s=round(k["time_s"], 2), file=_rel(d, p), sharpness=k["sharpness"], brightness=k["brightness"]))
            timeline = []
            for k in info["all"]:
                e = dict(time_s=round(k["time_s"], 2), clear=k["clear"], dark=k["dark"], blurred=k["blurred"],
                         sharpness=k["sharpness"], brightness=k["brightness"], file=None)
                if k["clear"] and round(k["time_s"], 3) not in kept_t:
                    e["file"] = _rel(d, extract.save_frame(k["image"], d / "timeline" / f"t_{k['time_s']:07.2f}s.jpg"))
                elif k["clear"]:
                    e["file"] = next(im["file"] for im in images if abs(im["time_s"] - round(k["time_s"], 2)) < 1e-6)
                timeline.append(e)
            au = extract.extract_audio(video, d / "audio" / "audio.wav")
            au_doc = {k: val for k, val in au.items() if k != "path"}
            if au.get("path"):
                au_doc["file"] = _rel(d, au["path"])
            res = R.result(extraction=dict(probe=pr, frames={k: val for k, val in info.items() if k != "all"},
                                           images=images, timeline=timeline, audio=au_doc))
            with db.session() as s:
                vv = s.get(db.Visit, visit_id)
                vv.has_audio = bool(au.get("has_audio"))
                if vv.source == "upload":
                    vv.duration_s = pr["duration_s"]
            msg = f"{len(images)} clear frame(s) of {info['candidates']} sampled; audio: " + ("yes" if au.get("has_audio") else "no")
            if not images:
                msg += " — No clear image found"
            R.step("extracting", "completed", msg, progress=0.2)
        except Exception as e:
            log(f"visit {visit_id}: extraction failed: {e!r}")
            R.step("extracting", "failed", str(e)[:300], progress=0.2)
            for k in ("images", "audio", "video"):
                if R.need(k):
                    R.step(k, "skipped", "skipped because extraction failed")
            R.only -= {"images", "audio", "video"}
    ex = (res.get("extraction") or {})
    together = {}  # file -> result: every clear frame analysed together, each animal followed through the video

    def whole_video(step: str, lo: float, hi: float) -> dict:
        """Find, follow, name and count the animals of the whole video, then make its outlined copy."""
        clear = [e for e in ex.get("timeline") or [] if e.get("clear") and e.get("file")]
        frames = [dict(time_s=e["time_s"], path=d / e["file"], art=art / f"timeline_{i:03d}") for i, e in enumerate(clear)]
        said = [0.0]

        def tell(done, total, what):
            if time.time() - said[0] > 1.0:
                said[0] = time.time()
                R.step(step, "processing", what, progress=lo + (hi - lo) * 0.75 * done / max(1, total))
        out = video_animals.analyse(frames, tell)
        for e, r in zip(clear, out["results"]):
            together[e["file"]] = _frame_entry(d, e["time_s"], d / e["file"], r)
        outlined = None
        if any(k["animals"] for k in out["keys"]):
            try:
                def paint(share):
                    if time.time() - said[0] > 1.0:
                        said[0] = time.time()
                        R.step(step, "processing", "colouring the animals in the video", progress=lo + (hi - lo) * (0.75 + 0.25 * share))
                clip.render(video, d / "outlined.mp4", out["keys"], (ex.get("probe") or {}).get("duration_s"), paint)
                outlined = "outlined.mp4"
            except Exception as err:  # the results do not depend on it
                log(f"visit {visit_id}: the outlined video could not be made: {err!r}")
        return R.result(outlined_video=outlined, colours={str(k): v for k, v in out["colours"].items()})

    # ---- 2. images --------------------------------------------------------------------------------------------------
    if R.need("images"):
        imgs = ex.get("images") or []
        if not imgs:
            R.step("images", "skipped", "No clear image found", progress=0.4)
        elif not media.ready()["image"]["available"]:
            R.step("images", "skipped", "Not available: the image model is not trained yet", progress=0.4)
        else:
            R.step("images", "processing", f"0/{len(imgs)} frames", progress=0.25)
            entries = []
            if video_animals.available():
                try:
                    res = whole_video("images", 0.22, 0.4)
                except Exception as e:  # fall back to one frame at a time
                    log(f"visit {visit_id}: whole-video analysis failed, frames are analysed one by one: {e!r}")
                    together.clear()
            for i, im in enumerate(imgs):
                if im["file"] in together:
                    entries.append(dict(together[im["file"]]))
                    continue
                r = media.analyze_media("image", d / im["file"], art / f"frame_{i + 1:02d}")
                entries.append(_frame_entry(d, im["time_s"], d / im["file"], r))
                R.step("images", "processing", f"{i + 1}/{len(imgs)} frames", progress=0.25 + 0.15 * (i + 1) / len(imgs))
            ok = [e for e in entries if e["status"] == "completed"]
            res = R.result(images=dict(frames=entries, species=list(_tally(entries, "images").values())))
            if not ok:
                R.step("images", "failed", entries[0].get("message") if entries else "no frame could be analysed", progress=0.4)
            else:
                n_known = sum(e.get("decision") == KNOWN for e in ok)
                n_animal = sum(_n_animals(e) > 0 for e in ok)
                # no verdict here: whether an animal is confirmed needs neighbouring frames (see the video step)
                R.step("images", "completed", f"{len(ok)} frame(s) analysed; animal boxes in {n_animal}; species named in {n_known}",
                       progress=0.4)

    # ---- 3. audio ---------------------------------------------------------------------------------------------------
    if R.need("audio"):
        au = ex.get("audio") or {}
        if not au.get("has_audio"):
            R.step("audio", "skipped", au.get("reason") or "No audio found in this video", progress=0.5)
            res = R.result(audio=dict(status="skipped", message=au.get("reason") or "No audio found in this video"))
        elif not media.ready()["audio"]["available"]:
            R.step("audio", "skipped", "Not available: the audio models are not trained yet", progress=0.5)
            res = R.result(audio=dict(status="not_available", message="Not available: the audio models are not trained yet"))
        else:
            R.step("audio", "processing", progress=0.42)
            r = media.analyze_media("audio", d / au["file"], art / "audio")
            if r.get("status") == "completed":
                for k in ("spectrogram", "denoised"):
                    r[k] = _rel(d, r.get(k))
                r["file"] = au["file"]
                res = R.result(audio=r)
                R.step("audio", "completed", r.get("message") or (fmt_species(r) if r.get("species") else
                                                                  "No species detected from audio"), progress=0.5)
            else:
                res = R.result(audio=dict(status="failed", message=r.get("error") or r.get("message")))
                R.step("audio", "failed", r.get("error") or r.get("message"), progress=0.5)

    # ---- 4. video (frame-based timeline) -----------------------------------------------------------------------------
    if R.need("video"):
        tl = ex.get("timeline") or []
        clear = [e for e in tl if e.get("clear") and e.get("file")]
        if not clear:
            R.step("video", "skipped", "No clear image found", progress=0.7)
            res = R.result(video=dict(status="skipped", message="No clear image found", timeline=tl))
        elif not media.ready()["image"]["available"]:
            R.step("video", "skipped", "Not available: the image model is not trained yet", progress=0.7)
        else:
            done = {f["file"]: f for f in ((res.get("images") or {}).get("frames") or []) if f.get("status") == "completed"}
            R.step("video", "processing", f"0/{len(clear)} frames", progress=0.52)
            if not together and video_animals.available():  # this step was run again on its own
                try:
                    res = whole_video("video", 0.52, 0.68)
                except Exception as e:
                    log(f"visit {visit_id}: whole-video analysis failed, frames are analysed one by one: {e!r}")
                    together.clear()
            done |= together
            timeline = []
            for i, e in enumerate(tl):
                if not (e.get("clear") and e.get("file")):
                    timeline.append(dict(time_s=e["time_s"], status="unclear", message="dark" if e.get("dark") else "blurred"))
                    continue
                if e["file"] in done:
                    f = dict(done[e["file"]])
                else:
                    r = media.analyze_media("image", d / e["file"], art / f"timeline_{i:03d}")
                    f = _frame_entry(d, e["time_s"], d / e["file"], r)
                timeline.append(f)
                R.step("video", "processing", f"{sum(1 for x in timeline if x.get('file'))}/{len(clear)} frames",
                       progress=0.52 + 0.18 * (i + 1) / max(1, len(tl)))
            summ = _video_summary(timeline, S["video_min_support_frames"])
            conf_by_file = {e["file"]: e.get("animal_confirmed") for e in timeline if e.get("file")}
            imgs = res.get("images") or {}
            if imgs.get("frames"):  # the gallery frames are separate entries: give them the same flag
                for f in imgs["frames"]:
                    f["animal_confirmed"] = conf_by_file.get(f.get("file"))
                res = R.result(images=imgs)
            supported = {s["taxon_id"] for s in summ["species"]}
            segs = [g for g in _segments(timeline) if g["taxon_id"] in supported]
            res = R.result(video=dict(status="completed", timeline=timeline, detections=segs, summary=summ,
                                      species=summ["species"], review=summ["review"],
                                      method="no video model exists: frames across the whole video are analysed as photos"))
            if source == "live" and segs:  # the recording often shows the animal for longer than the few live frames did
                seen = max(g["end_s"] for g in segs)
                with db.session() as s:
                    vv = s.get(db.Visit, visit_id)
                    if seen > (vv.duration_s or 0):
                        vv.duration_s, vv.last_seen = seen, vv.started_at + timedelta(seconds=seen)
            R.step("video", "completed", summ["message"], progress=0.7)

    # ---- 5. combining -----------------------------------------------------------------------------------------------
    if R.need("combining"):
        R.step("combining", "processing", progress=0.75)
        try:
            overall = _combine(visit_id, res, S)
            res = R.result(overall=overall)
            R.step("combining", "completed", overall.get("message"), progress=0.92)
        except Exception as e:
            log(f"visit {visit_id}: combining failed: {e!r}")
            overall = _fallback_overall(res, f"Analysis failed: the combined analysis failed: {e}"[:300])
            res = R.result(overall=overall)
            R.step("combining", "failed", str(e)[:300], progress=0.92)
        o = res["overall"]
        with db.session() as s:
            vv = s.get(db.Visit, visit_id)
            if source == "upload" or o.get("taxon_id"):
                vv.taxon_id, vv.species, vv.common = o.get("taxon_id"), o.get("species"), o.get("common")
                vv.confidence, vv.decision = o.get("confidence"), o.get("decision")
            dangerous = set(S["dangerous_taxa"])
            named = {t["taxon_id"] for t in o.get("candidates") or []} | ({vv.taxon_id} if vv.taxon_id else set())
            vv.danger = bool(named & dangerous)
            vv.observation_id = o.get("observation_id")

    # ---- 6. saved ---------------------------------------------------------------------------------------------------
    if R.need("saved"):
        _ensure_screenshot(visit_id)
        _rename_folder(visit_id)
        with db.session() as s:
            vv = s.get(db.Visit, visit_id)
            st = vv.steps or {}
            core = [st.get(k, {}).get("status") for k in ("images", "audio", "video")]
            vv.status = "failed" if (st.get("extracting", {}).get("status") == "failed" or
                                     (core and all(c in ("failed", "skipped") for c in core) and "failed" in core)) else "completed"
            if vv.status == "failed":
                vv.error = st.get("extracting", {}).get("message") or "every analysis step failed"
        R.step("saved", "completed", progress=0.97)
        _write_result_json(visit_id)

    # ---- behaviour slot (after saving; never blocks results, saving or alarms) ------------------------------------------
    _behaviour(visit_id)
    return dict(visit_id=visit_id)


def fmt_species(r: dict) -> str:
    return f"{r.get('common') or r.get('species')} ({(r.get('confidence') or 0) * 100:.0f}%)"


def _all_candidates(res: dict) -> list[dict]:
    """Every species any input named, with that input's own evidence. A species named only by the frames, in fewer
    frames than the video summary requires, is flagged for review (it is never the reported result)."""
    t = {}
    vsum = (res.get("video") or {}).get("summary")
    video = ({s["taxon_id"]: s for s in vsum["species"] + vsum["review"]} if vsum else
             _tally((res.get("video") or {}).get("timeline") or [], "video"))
    for src, items in (("images", _tally((res.get("images") or {}).get("frames") or [], "images")), ("video", video)):
        for k, val in items.items():
            t.setdefault(k, dict(taxon_id=k, species=val["species"], common=val["common"], inputs={}))["inputs"][src] = dict(
                frames=val["count"], best_confidence=val["best_confidence"], max_visible=val.get("max_visible"))
    a = res.get("audio") or {}
    if a.get("status") == "completed" and a.get("decision") == KNOWN and a.get("taxon_id"):
        t.setdefault(a["taxon_id"], dict(taxon_id=a["taxon_id"], species=a["species"], common=a["common"], inputs={}))[
            "inputs"]["audio"] = dict(confidence=a["confidence"])
    if vsum:
        need = vsum["min_support_frames"]
        for c in t.values():
            n = max([c["inputs"][k]["frames"] for k in ("images", "video") if k in c["inputs"]] or [0])
            if "audio" not in c["inputs"] and n < need:
                c["review"], c["review_reason"] = True, f"named in only {n} frame(s); at least {need} needed"
    return sorted(t.values(), key=lambda c: (bool(c.get("review")), -len(c["inputs"]),
                                             -max([x.get("best_confidence", x.get("confidence")) or 0
                                                   for x in c["inputs"].values()] or [0])))


def _seen(res: dict):
    """Animal boxes in the analysed frames (True/False), or None when no frame was analysed."""
    vsum = (res.get("video") or {}).get("summary")
    if vsum is not None:  # the whole-video summary counts only boxes confirmed by a neighbouring frame
        return bool(vsum.get("frames_with_animals"))
    frames = [f for f in (res.get("images") or {}).get("frames") or [] if f.get("status") == "completed"]
    return any(_n_animals(f) > 0 for f in frames) if frames else None


def _heard(res: dict) -> bool:
    """Biological sound that is not noise in the audio track."""
    a = res.get("audio") or {}
    return a.get("status") == "completed" and bool(a.get("biological_windows")) and a.get("decision") not in (None, NOISE)


def _animal_evidence(res: dict) -> bool:
    """Did the input find an animal at all? When frames were analysed they decide (detector boxes); biological sound
    counts only when there was nothing to see, because the sound-activity model (AUROC 0.72) is too weak to overrule
    the frames. An unfamiliar sound next to empty frames is reported separately (see _combine)."""
    seen = _seen(res)
    return seen if seen is not None else _heard(res)


def _counts(res: dict, taxon_id) -> dict:
    """Largest number visible in a single frame: of the reported species when one is reported, else of any animal."""
    vsum = (res.get("video") or {}).get("summary") or {}
    s = next((x for x in vsum.get("species") or [] if x["taxon_id"] == taxon_id), None) if taxon_id else None
    frames = [f for f in (res.get("images") or {}).get("frames") or [] if f.get("status") == "completed"]
    most = vsum.get("max_animals_visible", max([_n_animals(f) for f in frames], default=None))
    at = vsum.get("max_animals_at_s", max(frames, key=_n_animals)["time_s"] if frames else None)
    return dict(max_visible=s["max_visible"] if s else None, max_visible_at_s=s["max_visible_at_s"] if s else None,
                max_animals_visible=most, max_animals_at_s=at, species_list=vsum.get("species") or [],
                animals_detected=_animal_evidence(res))


def _fallback_overall(res: dict, reason: str) -> dict:
    """No fusion result: no combined confidence is invented. The species supported by the most inputs is shown with
    each input's own score."""
    cands = _all_candidates(res)
    top = next((c for c in cands if not c.get("review")), None)
    failed = reason.startswith("Analysis failed")
    headline = (top["common"] or top["species"]) if top else ("Analysis failed" if failed else
                                                             ANIMAL_UNCERTAIN if _animal_evidence(res) else NO_ANIMAL)
    return dict(decision=None, confidence=None, taxon_id=top["taxon_id"] if top else None,
                species=top["species"] if top else None, common=top["common"] if top else None, candidates=cands,
                needs_review=len(cands) > 1, method="no fusion result: species supported by the most inputs, each input's own score",
                message=reason, headline=headline, fusion=dict(available=False), **_counts(res, top["taxon_id"] if top else None))


def _combine(visit_id: str, res: dict, S: dict) -> dict:
    """Existing fusion on the most confident frames + the audio track, through an observation (tabs 1-7)."""
    with db.session() as s:
        v = s.get(db.Visit, visit_id)
        d, started, source = vdir(v), v.started_at, v.source
    vsum = (res.get("video") or {}).get("summary")
    supported = {s["taxon_id"] for s in vsum["species"]} if vsum else None
    # candidate frames: the whole-video timeline when it was analysed (it includes the gallery frames), else the gallery.
    # A frame whose only named species lacks frame support is not passed on: it is listed for review instead.
    pool = ((res.get("video") or {}).get("timeline") if vsum else None) or (res.get("images") or {}).get("frames") or []
    frames = [f for f in pool if f.get("status") == "completed" and f.get("file")
              and not (supported is not None and f.get("decision") == KNOWN and f.get("taxon_id") not in supported)]
    frames.sort(key=lambda f: (f.get("decision") == KNOWN, _n_animals(f) > 0 and f.get("animal_confirmed") is not False,
                               f.get("confidence") or 0), reverse=True)
    pick = [d / f["file"] for f in frames[: int(S["combine_max_images"])]]
    if not pick and (res.get("extraction") or {}).get("images") and media.ready()["image"]["available"]:
        pick = [d / im["file"] for im in sorted(res["extraction"]["images"], key=lambda x: -x["sharpness"])[: int(S["combine_max_images"])]]
    au = (res.get("extraction") or {}).get("audio") or {}
    wav = d / au["file"] if au.get("has_audio") and media.ready()["audio"]["available"] else None
    if not pick and wav is None:
        rd = media.ready()
        if not rd["image"]["available"] and not rd["audio"]["available"]:
            msg = "Not available: the models are not trained yet"
        elif (res.get("extraction") or {}).get("images") or au.get("has_audio"):
            msg = "No species detected"
        else:
            msg = "No clear image found and No audio found in this video"
        return _fallback_overall(res, msg)
    oid = f"vis-{visit_id}"
    od = UPLOADS / oid  # copies: the observation stays valid if the History folder is renamed or deleted
    shutil.rmtree(od, ignore_errors=True)
    od.mkdir(parents=True, exist_ok=True)
    copies = []
    for i, p in enumerate(pick):
        q = od / f"frame_{i + 1}.jpg"
        shutil.copyfile(p, q)
        copies.append(("image", q))
    if wav is not None:
        q = od / "audio.wav"
        shutil.copyfile(wav, q)
        copies.append(("audio", q))
    # The habitat check may use the place only when the animal was really there: at the live camera, or where the user
    # says it was filmed. A video uploaded from this desk says nothing about where the animal was.
    place = res.get("place") or {}
    if source != "live" and place.get("source") != "manual":
        place = {}
    lat, lon = place.get("lat"), place.get("lon")
    loc = _local(started)
    with db.session() as s:
        o = s.get(db.Observation, oid)
        if o is not None:
            for m in s.scalars(select(db.MediaFile).where(db.MediaFile.observation_id == oid)).all():
                s.delete(m)
        else:
            o = db.Observation(id=oid)
            s.add(o)
        o.source = "live camera" if source == "live" else "video upload"
        o.origin = "live camera visit" if source == "live" else "uploaded video"
        o.lat, o.lon = lat, lon
        o.observed_at, o.month, o.hour = started, loc.month, loc.hour + loc.minute / 60
        o.has_image, o.has_audio = any(k == "image" for k, _ in copies), any(k == "audio" for k, _ in copies)
        o.status = "queued"
        o.summary = dict(visit_id=visit_id, submitted_by="history", source=o.origin, place=res.get("place"))
        s.flush()
        for k, q in copies:
            s.add(db.MediaFile(observation_id=oid, kind=k, path=str(q), original_name=q.name, bytes=q.stat().st_size))
    overall = media.analyze_media("combine", observation_id=oid)
    cands = _all_candidates(res)
    if overall.get("taxon_id") and not any(c["taxon_id"] == overall["taxon_id"] for c in cands):
        cands.insert(0, dict(taxon_id=overall["taxon_id"], species=overall["species"], common=overall["common"],
                             inputs=dict(fusion=dict(confidence=overall["confidence"]))))
    fc = (overall.get("fusion") or {}).get("conflict")
    conflict = bool(fc.get("conflict")) if isinstance(fc, dict) else bool(fc)
    tid, a = overall.get("taxon_id"), res.get("audio") or {}
    a_tid = a.get("taxon_id") if a.get("decision") == KNOWN else None
    why = ["the fused evidence conflicts"] if conflict else []
    if supported is None:  # no whole-video summary (timeline skipped): the previous rule
        if len(cands) > 1:
            why.append("the inputs name different species")
    else:
        if a_tid and supported and a_tid not in supported:
            why.append("image and audio name different species")
        if tid and tid not in supported and tid != a_tid:
            why.append("the combined result is not supported by enough frames")
        n_rev = sum(1 for c in cands if c.get("review"))
        if n_rev:
            why.append(f"{n_rev} {'other ' if tid else ''}candidate(s) named in too few frames")
    needs_review = bool(why)
    msg = None
    if not tid:
        msg = ANIMAL_UNCERTAIN if _animal_evidence(res) else NO_ANIMAL
        if _seen(res) is False and _heard(res):
            msg += " in the frames; the audio has a biological sound the models could not name"
        if overall.get("decision") == UNFAMILIAR:
            msg += ". Unfamiliar pattern: listed in the Unknown discovery tab for expert review"
    if needs_review:
        msg = "Needs review: " + "; ".join(why) + (f". {msg}" if msg else "")
    headline = (overall.get("common") or overall.get("species")) if tid else (ANIMAL_UNCERTAIN if _animal_evidence(res) else NO_ANIMAL)
    return dict(overall, candidates=cands, needs_review=needs_review, message=msg, headline=headline, **_counts(res, tid))


def _ensure_screenshot(visit_id: str):
    """Every folder gets screenshot.jpg: the live arrival frame, or for uploads the best (else sharpest) frame."""
    with db.session() as s:
        v = s.get(db.Visit, visit_id)
        d, r = vdir(v), dict(v.result or {})
    if (d / "screenshot.jpg").exists():
        return
    frames = [f for f in ((r.get("images") or {}).get("frames") or []) if f.get("status") == "completed" and f.get("file")]
    frames.sort(key=lambda f: (f.get("decision") == KNOWN, f.get("confidence") or 0), reverse=True)
    if frames and frames[0].get("display") and (d / frames[0]["display"]).exists():
        shutil.copyfile(d / frames[0]["display"], d / "screenshot.jpg")
        _set_result(visit_id, screenshot_blurred=True, screenshot_time_s=frames[0]["time_s"])
        return
    src = frames[0]["file"] if frames else None
    if src is None:
        ims = sorted(((r.get("extraction") or {}).get("images") or []), key=lambda x: -x["sharpness"])
        src = ims[0]["file"] if ims else None
    if src is None:
        tl = [e for e in ((r.get("extraction") or {}).get("timeline") or []) if e.get("file")]
        src = tl[0]["file"] if tl else None
    if src and (d / src).exists():  # no image model: raw frame, so it is served only to researcher keys
        shutil.copyfile(d / src, d / "screenshot.jpg")
        _set_result(visit_id, screenshot_blurred=False)


def _set_result(visit_id: str, **kw):
    with db.session() as s:
        v = s.get(db.Visit, visit_id)
        v.result = dict(v.result or {}, **kw)


def _rename_folder(visit_id: str):
    with db.session() as s:
        v = s.get(db.Visit, visit_id)
        label = (v.common or v.species) if v.decision == KNOWN or (v.source == "live" and v.taxon_id) else None
        cur = v.folder
        want_prefix = safe_name(label) + "_"
        if cur.startswith(want_prefix):
            return
        new = _unique_folder(label, v.started_at, exclude=cur)
        try:
            (HISTORY / cur).rename(HISTORY / new)
            v.folder = new
        except OSError as e:  # e.g. a file is open in a player on Windows: keep the current name
            log(f"visit {visit_id}: folder not renamed ({e})")


def _behaviour(visit_id: str):
    with db.session() as s:
        v = s.get(db.Visit, visit_id)
        r = dict(v.result or {})
        inp = dict(visitId=v.id, mediaPath=str(vdir(v) / r.get("video_file", "")), mediaType="video",
                   species=dict(taxon_id=v.taxon_id, species=v.species, common=v.common, confidence=v.confidence),
                   detections=(r.get("video") or {}).get("detections") or [],
                   startTime=v.started_at.isoformat() if v.started_at else None,
                   endTime=v.last_seen.isoformat() if v.last_seen else None)
    from .behaviour import connected

    if not connected():
        out = dict(NOT_CONNECTED)
    else:
        _set_behaviour(visit_id, dict(NOT_CONNECTED, status="processing", explanation="Behaviour analysis running"))
        out = analyze_behaviour(inp)
    _set_behaviour(visit_id, out)
    _write_result_json(visit_id)


def _set_behaviour(visit_id, out):
    with db.session() as s:
        v = s.get(db.Visit, visit_id)
        r = dict(v.result or {})
        r["behaviour"] = out
        v.result = r


# ------------------------------------------------------------------------------------------------------- queries
def listing(q=None, taxon_id=None, source=None, danger=None, date_from=None, date_to=None, sort="newest",
            page=1, size=48, include_pending=False) -> dict:
    with db.session() as s:
        st = select(db.Visit)
        if not include_pending:
            st = st.where(db.Visit.status != "uploaded")
        if q:
            like = f"%{q}%"
            st = st.where(or_(db.Visit.species.ilike(like), db.Visit.common.ilike(like), db.Visit.folder.ilike(like),
                              db.Visit.original_name.ilike(like)))
        if taxon_id:
            st = st.where(db.Visit.taxon_id == int(taxon_id))
        if source in ("live", "upload"):
            st = st.where(db.Visit.source == source)
        if danger is not None:
            st = st.where(db.Visit.danger.is_(bool(danger)))
        if date_from:
            st = st.where(db.Visit.started_at >= _utc(date_from))
        if date_to:
            st = st.where(db.Visit.started_at <= _utc(date_to))
        order = {"newest": db.Visit.started_at.desc(), "oldest": db.Visit.started_at.asc(),
                 "species": db.Visit.common.asc(), "confidence": db.Visit.confidence.desc(),
                 "duration": db.Visit.duration_s.desc()}.get(sort, db.Visit.started_at.desc())
        rows = s.scalars(st.order_by(order)).all()
        total = len(rows)
        items = [as_dict(v) for v in rows[(page - 1) * size: page * size]]
    return dict(items=items, total=total, page=page, size=size)


KINDS = ("camera", "video", "photo", "sound")
OWN_ORIGINS = ("upload", "live camera visit", "uploaded video")


def record_place(o: db.Observation) -> dict | None:
    """The place kept with an analysed record: where it was recorded or uploaded, else the record's own coordinates."""
    p = (o.summary or {}).get("place")
    if p or o.lat is None:
        return p
    return dict(lat=o.lat, lon=o.lon, source="manual" if o.origin == "upload" else "record")


def history(q=None, kind=None, danger=None, date_from=None, date_to=None, sort="newest", page=1, size=24) -> dict:
    """Everything analysed on this computer in one list: camera visits, videos, and uploaded photos and sounds. The
    dataset samples that fill the other tabs are not part of it. `no_place` counts the ones without a location."""
    dangerous = set(settings.get()["dangerous_taxa"])
    with db.session() as s:
        rows = []
        if kind in (None, "", "camera", "video"):
            for v in s.scalars(select(db.Visit).where(db.Visit.status != "uploaded")).all():
                rows.append(dict(kind="camera" if v.source == "live" else "video", at=v.started_at, row=v, common=v.common,
                                 species=v.species, danger=bool(v.danger), confidence=v.confidence,
                                 place=(v.result or {}).get("place"),
                                 words=[v.folder, v.original_name, (v.result or {}).get("camera")]))
        if kind in (None, "", "photo", "sound"):
            names = {t: (sc, co) for t, sc, co in s.execute(select(db.Species.taxon_id, db.Species.scientific_name,
                                                                   db.Species.common_name)).all()}
            files = {}
            obs = s.scalars(select(db.Observation).where(db.Observation.origin == "upload",
                                                         or_(db.Observation.has_image, db.Observation.has_audio))).all()
            for m in s.scalars(select(db.MediaFile).where(db.MediaFile.observation_id.in_([o.id for o in obs]))).all():
                files.setdefault(m.observation_id, []).append(m)
            for o in obs:
                sc, co = names.get(o.decision_taxon_id, (None, None))
                rows.append(dict(kind="photo" if o.has_image else "sound", at=o.created, row=o, common=co, species=sc,
                                 danger=o.decision_taxon_id in dangerous, confidence=o.decision_confidence,
                                 place=record_place(o), files=files.get(o.id, []),
                                 words=[m.original_name for m in files.get(o.id, [])]))
        no_place = sum(r["place"] is None for r in rows)
        if kind:
            rows = [r for r in rows if r["kind"] == kind]
        if danger is not None:
            rows = [r for r in rows if r["danger"] == bool(danger)]
        if date_from:
            rows = [r for r in rows if r["at"] >= _utc(date_from)]
        if date_to:
            rows = [r for r in rows if r["at"] <= _utc(date_to)]
        if q and q.strip():
            ql = q.strip().lower()
            text = lambda r: " ".join(str(x) for x in (r["common"], r["species"], *r["words"], places.name(
                (r["place"] or {}).get("lat"), (r["place"] or {}).get("lon"))) if x).lower()
            rows = [r for r in rows if ql in text(r)]
        key = {"oldest": lambda r: r["at"], "species": lambda r: (r["common"] or r["species"] or "\uffff").lower(),
               "confidence": lambda r: -(r["confidence"] or 0)}.get(sort)
        rows.sort(key=lambda r: r["at"], reverse=sort != "oldest")
        if key and sort != "oldest":
            rows.sort(key=key)
        total, items = len(rows), []
        for r in rows[(page - 1) * size: page * size]:
            x = r["row"]
            it = dict(kind=r["kind"], id=x.id, at=r["at"].isoformat(), common=r["common"], species=r["species"],
                      danger=r["danger"], confidence=r["confidence"], place=r["place"])
            if r["kind"] in ("camera", "video"):
                d = as_dict(x)
                it.update(link=f"#/history/{x.id}", image=d["screenshot"], status=x.status, decision=x.decision,
                          taxon_id=x.taxon_id, needs_review=d["needs_review"], sensitive=d["sensitive"],
                          duration_s=x.duration_s, camera=d["camera"])
            else:
                pic = next((m for m in r["files"] if m.kind == "image" and (m.derived or {}).get("display")), None)
                it.update(link=f"#/obs/{x.id}", image=f"/api/media/{pic.id}/display" if pic else None,
                          status={"done": "completed", "queued": "processing"}.get(x.status, x.status), decision=x.decision,
                          taxon_id=x.decision_taxon_id, needs_review=False, sensitive=bool(x.sensitive), duration_s=None)
            items.append(it)
    return dict(items=items, total=total, page=page, size=size, no_place=no_place)


def fill_places(place: dict) -> int:
    """The user confirms that everything saved without a location was made here. A camera visit was recorded at this
    place. An upload was only uploaded here, so it says so and never counts as where the animal was. Returns how many."""
    uploaded, done = dict(place, source="saved"), []
    with db.session() as s:
        for v in s.scalars(select(db.Visit).where(db.Visit.status != "uploaded")).all():  # the same records as history()
            if (v.result or {}).get("place"):
                continue
            done.append(v.id)
            if v.source != "live":
                v.result = dict(v.result or {}, place=uploaded)
        live = {v.id for v in s.scalars(select(db.Visit).where(db.Visit.source == "live")).all()}
        for o in s.scalars(select(db.Observation).where(db.Observation.origin == "upload",
                                                        or_(db.Observation.has_image, db.Observation.has_audio))).all():
            if record_place(o) is None:
                o.summary = dict(o.summary or {}, place=uploaded)
                done.append(o.id)
    for i in done:
        if i in live:
            set_place(i, place)
        elif not i.startswith("obs-"):
            _write_result_json(i)
    return len(done)


def set_record_place(oid: str, place: dict):
    """The user says where a record was made. The answer itself is not changed: it was given without this place."""
    with db.session() as s:
        o = s.get(db.Observation, oid)
        if o is None:
            raise KeyError(oid)
        o.lat, o.lon = place["lat"], place["lon"]
        o.lat_public, o.lon_public = db.public_coords(o.lat, o.lon, bool(o.sensitive))
        o.summary = dict(o.summary or {}, place=place)


def set_place(vid: str, place: dict) -> dict:
    """The user says where a visit or video was recorded: keep it with the visit and with its analysed record."""
    with db.session() as s:
        v = s.get(db.Visit, vid)
        if v is None:
            raise KeyError(vid)
        v.result = dict(v.result or {}, place=place)
        oid = v.observation_id if v.observation_id and s.get(db.Observation, v.observation_id) else None
    if oid:
        set_record_place(oid, place)
    _write_result_json(vid)
    return as_dict_by_id(vid)


def as_dict_by_id(vid: str, detail: bool = False) -> dict:
    with db.session() as s:
        v = s.get(db.Visit, vid)
        if v is None:
            raise KeyError(vid)
        return as_dict(v, detail=detail)


def get(vid: str) -> dict:
    with db.session() as s:
        v = s.get(db.Visit, vid)
        if v is None:
            raise KeyError(vid)
        return as_dict(v, detail=True)


def file_path(vid: str, rel: str) -> Path:
    with db.session() as s:
        v = s.get(db.Visit, vid)
        if v is None:
            raise KeyError(vid)
        base = vdir(v).resolve()
    p = (base / rel).resolve()
    if base not in p.parents or not p.is_file():
        raise FileNotFoundError(rel)
    return p


def zip_to(vid: str, out: Path) -> tuple[str, Path]:
    """The whole folder as a zip on disk (videos are stored, not recompressed)."""
    with db.session() as s:
        v = s.get(db.Visit, vid)
        if v is None:
            raise KeyError(vid)
        d, name = vdir(v), v.folder
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                ct = zipfile.ZIP_STORED if p.suffix.lower() in (".mp4", ".mov", ".webm", ".avi", ".m4v", ".jpg", ".png") else zipfile.ZIP_DEFLATED
                z.write(p, f"{name}/{p.relative_to(d).as_posix()}", compress_type=ct)
    return name, out


def delete(vid: str):
    with db.session() as s:
        v = s.get(db.Visit, vid)
        if v is None:
            raise KeyError(vid)
        if v.status == "processing":
            raise ValueError("this visit is being analysed; wait for it to finish")
        d, oid = vdir(v), v.observation_id
        s.delete(v)
        s.execute(sql_delete(db.Alert).where(db.Alert.visit_id == vid))
    shutil.rmtree(d, ignore_errors=True)
    if oid:
        delete_record(oid)


def delete_record(oid: str):
    """Remove an analysed record made here (never a dataset sample): its rows, its copied files and its pictures."""
    with db.session() as s:
        o = s.get(db.Observation, oid)
        if o is None:
            return
        if o.origin not in OWN_ORIGINS:
            raise ValueError("this record belongs to the reference data and cannot be deleted")
        s.delete(o)
    db.VectorIndex._cache.clear()
    for base in (UPLOADS, STORE / "artefacts"):
        shutil.rmtree(base / oid, ignore_errors=True)


def recover() -> dict:
    """At start-up: live visits still 'recording' lost their browser session; 'processing' ones lost their job."""
    n_rec = n_proc = 0
    with db.session() as s:
        queued = {(j.params or {}).get("visit_id") for j in
                  s.scalars(select(db.Job).where(db.Job.kind == "visit", db.Job.status == "queued")).all()}
        for v in s.scalars(select(db.Visit).where(db.Visit.status.in_(("recording", "processing")))).all():
            if v.id in queued:  # its job is resumed by jobs.recover()
                continue
            if v.status == "recording":
                v.status, n_rec = "interrupted", n_rec + 1
                v.error = "the live session ended before the visit was finished (browser closed or server restarted)"
            else:
                v.status, n_proc = "failed", n_proc + 1
                v.error = "interrupted by a server restart: use Retry"
    return dict(interrupted=n_rec, failed=n_proc)
