"""API for the Live Camera, video upload, History, Alerts, Species Info tabs and the behaviour slot.

Only non-AI plumbing lives here (recording, files, history, alerts, settings). Every prediction comes from
services.media.analyze_media, which wraps the existing models without changing them.

Privacy: raw recordings, frames and audio can contain people and voices, so they are served only to researcher
keys (header, or a short-lived signed link for <video>/<audio> elements). Images the visual agent produced (people
blurred) and blurred screenshots are viewable with read access.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import shutil
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Body, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select

from .. import db
from ..config import STORE
from ..ml.decision import KNOWN
from ..services import alerts, behaviour, extract, media, settings, species_info, visits
from ..services import place as places
from . import jobs
from .security import Principal, limiter, principal, require

router = APIRouter()
LIVE_TMP = STORE / "live"
TMP = STORE / "tmp"
_frame_sem = threading.BoundedSemaphore(1)
_SECRET = secrets.token_bytes(32)  # signed media links are valid for this server process only
LINK_TTL = 3600


# ------------------------------------------------------------------------------------------------------- helpers
def _sign(vid: str, exp: int) -> str:
    return hmac.new(_SECRET, f"{vid}:{exp}".encode(), hashlib.sha256).hexdigest()[:32]


def file_token(vid: str) -> str:
    exp = int(time.time()) + LINK_TTL
    return f"{exp}.{_sign(vid, exp)}"


def _token_ok(vid: str, t: str | None) -> bool:
    if not t or "." not in t:
        return False
    exp, sig = t.split(".", 1)
    return exp.isdigit() and int(exp) > time.time() and hmac.compare_digest(sig, _sign(vid, int(exp)))


def _public_file(rel: str, v: dict) -> bool:
    """Files viewable with read access: privacy-processed images only."""
    r = rel.replace("\\", "/")
    if r == "screenshot.jpg":
        return bool((v.get("result") or {}).get("screenshot_blurred"))
    return r.startswith("artefacts/") and r.rsplit("/", 1)[-1] in ("display.jpg", "boxes.jpg", "spectrogram.png")


def _404(e):
    raise HTTPException(404, "not found") from e


def _visit_or_404(vid: str) -> dict:
    try:
        return visits.get(vid)
    except KeyError as e:
        _404(e)


def _seen_by(v: dict, p: Principal) -> dict:
    """A visit, alert or History item as this caller may see it: the exact place of a threatened species is for admins
    (and this computer) only, everyone else gets the 0.2 degree grid."""
    from ..ml.datasets import taxonomy as tx

    sens = bool(v["sensitive"] if "sensitive" in v else v.get("taxon_id") is not None and tx.is_sensitive(int(v["taxon_id"])))
    v["place"] = places.view(v.get("place"), sens, p.has("admin") or (p.has("researcher") and not sens))
    if isinstance(v.get("result"), dict):
        v["result"].pop("place", None)
    return v


def _place(lat, lon, accuracy_m, source) -> dict | None:
    try:
        return places.clean(lat, lon, accuracy_m, source)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


async def _save_upload(f: UploadFile, dst: Path, limit_bytes: int) -> int:
    n = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(dst, "wb") as out:
            while True:
                chunk = await f.read(2**20)
                if not chunk:
                    break
                n += len(chunk)
                if n > limit_bytes:
                    raise HTTPException(413, f"the file is larger than the {limit_bytes // 2**20} MB limit")
                out.write(chunk)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
    return n


def _limit_bytes() -> int:
    return int(float(settings.get()["upload_max_mb"]) * 2**20)


def _check_length(request: Request):
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > _limit_bytes() + 2**20:
        raise HTTPException(413, f"the file is larger than the {settings.get()['upload_max_mb']:.0f} MB limit")


# ------------------------------------------------------------------------------------------------------- settings
@router.get("/api/settings", tags=["settings"])
def get_settings(p: Principal = Depends(require("viewer"))):
    return dict(settings=settings.get(), place=places.view(places.saved(), exact=p.has("researcher")) if p.has("researcher") else None,
                ranges={k: list(v) for k, v in settings.RANGES.items()},
                models=media.ready(), behaviour=dict(connected=behaviour.connected(),
                                                     configured=bool(os.environ.get("ECHOES_BEHAVIOUR_MODEL"))),
                video_types=sorted(extract.VIDEO_EXT))


@router.put("/api/settings", tags=["settings"])
def put_settings(patch: dict = Body(...), p: Principal = Depends(require("researcher"))):
    if "behaviour_enabled" in patch and not p.has("admin"):
        raise HTTPException(403, "connecting the behaviour model needs an admin key")
    try:
        out = settings.update(patch)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    db.audit("settings_changed", user=p.name, target="app", keys=sorted(patch))
    return dict(settings=out, place=places.view(places.saved()))


@router.get("/api/supported-species", tags=["species"])
def supported_species(q: str | None = None, p: Principal = Depends(require("viewer"))):
    """Species the trained models can name, for the Alerts picker (from the models' label sets)."""
    dangerous = set(settings.get()["dangerous_taxa"])
    with db.session() as s:
        rows = s.scalars(select(db.Species).where(db.Species.in_image_model.is_(True) | db.Species.in_audio_model.is_(True))).all()
        items = [dict(taxon_id=r.taxon_id, species=r.scientific_name, common=r.common_name, klass=r.klass,
                      image=bool(r.in_image_model), audio=bool(r.in_audio_model)) for r in rows]
    source = "trained models"
    if not items:  # models not trained yet: the label sets they are being trained on
        source = "planned label sets (models not trained yet)"
        items = [dict(taxon_id=r["taxon_id"], species=r["scientific_name"], common=r["common_name"], klass=r["klass"],
                      image=r["recognised_by"]["image"], audio=r["recognised_by"]["audio"])
                 for r in species_info.load().get("species", [])]
    if q:
        ql = q.lower()
        items = [i for i in items if ql in (i["species"] or "").lower() or ql in (i["common"] or "").lower()]
    for i in items:
        i["dangerous"] = i["taxon_id"] in dangerous
    items.sort(key=lambda i: (not i["dangerous"], (i["common"] or i["species"] or "").lower()))
    return dict(items=items, source=source, dangerous=sorted(dangerous))


# ------------------------------------------------------------------------------------------------------- live
@router.post("/api/live/frame", tags=["live"])
async def live_frame(request: Request, frame: UploadFile = File(...), camera: str | None = Form(None, max_length=80),
                     p: Principal = Depends(require("researcher"))):
    """One camera frame -> species decision and boxes (same analyzeMedia as uploaded videos). Busy -> 429, the client
    simply sends its next frame later; frames are never queued."""
    limiter.check(f"live:{request.client.host if request.client else '-'}", 240, 20)
    data = await frame.read(8 * 2**20 + 1)
    if len(data) > 8 * 2**20:
        raise HTTPException(413, "frame too large")
    if not _frame_sem.acquire(blocking=False):
        raise HTTPException(429, "the previous frame is still being analysed", headers={"Retry-After": "1"})
    try:
        fid = uuid.uuid4().hex[:16]
        d = LIVE_TMP / fid
        d.mkdir(parents=True, exist_ok=True)
        from ..ml.vision.quality import load

        try:
            load(data).save(d / "frame.jpg", quality=90)  # decode + re-encode: never trust client bytes
        except Exception as e:
            shutil.rmtree(d, ignore_errors=True)
            raise HTTPException(422, "the frame is not a readable image") from e
        import anyio

        r = await anyio.to_thread.run_sync(lambda: media.analyze_media("frame", d / "frame.jpg", d / "artefacts", camera=camera))
    finally:
        _frame_sem.release()
    _sweep_live_tmp()
    r["frame_id"] = fid
    r.pop("display", None)
    r.pop("boxes", None)
    r.pop("regions", None)  # the animals carry everything the page draws
    bad = [a for a in r.get("animals") or [] if a["category"] == KNOWN and settings.is_dangerous(a["taxon_id"])]
    for a in bad:
        a["dangerous"] = True
    if bad:  # a dangerous animal is the answer of the frame, even when another animal in it was named with more certainty
        top = max(bad, key=lambda a: a["confidence"] or 0)
        r.update(decision=KNOWN, taxon_id=top["taxon_id"], species=top["species"], common=top["common"], confidence=top["confidence"])
    r["dangerous"] = bool(r.get("decision") == KNOWN and settings.is_dangerous(r.get("taxon_id")))
    return r


def _sweep_live_tmp(max_age_s: float = 300):
    now = time.time()
    if not LIVE_TMP.exists():
        return
    for d in LIVE_TMP.iterdir():
        try:
            if now - d.stat().st_mtime > max_age_s:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


@router.post("/api/visits/live/start", tags=["live"], status_code=201)
async def live_start(frame_id: str | None = Form(None), started_at: str | None = Form(None), taxon_id: int | None = Form(None),
                     species: str | None = Form(None), common: str | None = Form(None), confidence: float | None = Form(None),
                     decision: str | None = Form(None), lat: float | None = Form(None), lon: float | None = Form(None),
                     accuracy_m: float | None = Form(None), place_source: str | None = Form(None),
                     camera: str | None = Form(None, max_length=40), p: Principal = Depends(require("researcher"))):
    """A visit starts at the first detection. The arrival screenshot is the analysed frame with people blurred, saved
    with the place the browser reported for the camera, and with the camera's name when it is one of Center Hub."""
    place = _place(lat, lon, accuracy_m, place_source)
    shot, blurred = None, False
    if frame_id and frame_id.isalnum():
        disp = LIVE_TMP / frame_id / "artefacts" / "display.jpg"
        if disp.exists():
            shot, blurred = disp.read_bytes(), True
    v = visits.create_live_visit(started_at, taxon_id, species, common, confidence, decision, shot, user=p.name, place=place, camera=camera)
    if blurred:
        with db.session() as s:
            vv = s.get(db.Visit, v["id"])
            vv.result = dict(vv.result or {}, screenshot_blurred=True)
    alert = None
    if v["danger"]:
        alert, _ = alerts.raise_alert(v["id"], v["taxon_id"], v["species"], v["common"], v["confidence"], shot is not None)
    return dict(visit=_seen_by(visits.as_dict_by_id(v["id"]), p), alert=alert and _seen_by(dict(alert, place=place, camera=camera), p))


@router.post("/api/visits/{vid}/live/update", tags=["live"])
def live_update(vid: str, body: dict = Body(...), p: Principal = Depends(require("researcher"))):
    try:
        visits.add_live_detections(vid, list(body.get("detections") or []), body.get("last_seen"))
    except KeyError as e:
        _404(e)
    v = visits.as_dict_by_id(vid)
    alert = None
    if v["danger"]:
        alert, _ = alerts.raise_alert(vid, v["taxon_id"], v["species"], v["common"], v["confidence"], bool(v["screenshot"]))
        alert = _seen_by(dict(alert, place=v["place"], camera=v["camera"]), p)
    return dict(visit=_seen_by(v, p), alert=alert)


@router.post("/api/visits/{vid}/live/finish", tags=["live"], status_code=202)
async def live_finish(vid: str, request: Request, video: UploadFile = File(...), last_seen: str | None = Form(None),
                      detections: str | None = Form(None), p: Principal = Depends(require("researcher"))):
    """The visit ended (species absent for the configured time): store the recording and start extraction in the
    background. Live detection and alarms never wait for this."""
    _check_length(request)
    ext = Path(video.filename or "rec.webm").suffix.lower()
    if ext not in extract.VIDEO_EXT:
        ext = ".webm"
    tmp = TMP / f"{uuid.uuid4().hex}{ext}"
    await _save_upload(video, tmp, _limit_bytes())
    try:
        extract.probe(tmp)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise HTTPException(422, f"the recording could not be read: {e}") from e
    try:
        dets = json.loads(detections) if detections else []
        return visits.finish_live_visit(vid, tmp, ext, last_seen, dets if isinstance(dets, list) else [])
    except KeyError as e:
        tmp.unlink(missing_ok=True)
        _404(e)
    except ValueError as e:
        tmp.unlink(missing_ok=True)
        raise HTTPException(409, str(e)) from e


@router.post("/api/visits/{vid}/alert", tags=["alerts"])
def visit_alert(vid: str, p: Principal = Depends(require("researcher"))):
    """Raise the (single) alert for a visit whose species is marked dangerous."""
    v = _visit_or_404(vid)
    if not v["danger"]:
        raise HTTPException(409, "this visit's species is not marked dangerous")
    a, created = alerts.raise_alert(vid, v["taxon_id"], v["species"], v["common"], v["confidence"], bool(v["screenshot"]))
    return dict(alert=_seen_by(dict(a, place=v["place"]), p), created=created)


# ------------------------------------------------------------------------------------------------------- uploads
@router.post("/api/videos", tags=["videos"], status_code=201)
async def upload_video(request: Request, video: UploadFile = File(...), lat: float | None = Form(None),
                       lon: float | None = Form(None), accuracy_m: float | None = Form(None),
                       place_source: str | None = Form(None), p: Principal = Depends(require("researcher"))):
    """Upload one video (MP4 / MOV / WebM / AVI). It is validated by decoding; analysis starts with /analyse. The place
    is where it was uploaded, or where it was filmed when place_source is "manual"."""
    _check_length(request)
    place = _place(lat, lon, accuracy_m, place_source)
    ext = Path(video.filename or "").suffix.lower()
    if ext not in extract.VIDEO_EXT:
        raise HTTPException(415, "unsupported file type: upload an MP4, MOV, WebM or AVI video")
    tmp = TMP / f"{uuid.uuid4().hex}{ext}"
    await _save_upload(video, tmp, _limit_bytes())
    try:
        return _seen_by(visits.create_upload(tmp, Path(video.filename).name, user=p.name, place=place), p)
    except (ValueError, extract.ExtractError) as e:
        tmp.unlink(missing_ok=True)
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise HTTPException(422, f"this file could not be read as a video: {e}") from e


@router.post("/api/visits/{vid}/analyse", tags=["videos"], status_code=202)
def analyse(vid: str, p: Principal = Depends(require("researcher"))):
    v = _visit_or_404(vid)
    if v["status"] in ("processing", "recording"):
        raise HTTPException(409, f"this visit is {v['status']}")
    return visits.start_processing(vid)


@router.post("/api/visits/{vid}/retry", tags=["videos"], status_code=202)
def retry(vid: str, body: dict | None = Body(None), p: Principal = Depends(require("researcher"))):
    """Retry failed steps (or the listed ones); combining and saving always run again afterwards."""
    v = _visit_or_404(vid)
    if v["status"] in ("processing", "recording"):
        raise HTTPException(409, f"this visit is {v['status']}")
    steps = (body or {}).get("steps") or [k for k, s in (v["steps"] or {}).items() if s.get("status") == "failed"]
    if v["status"] in ("failed", "interrupted") and not steps:
        steps = list(visits.ANALYSIS_STEPS)
    bad = [s for s in steps if s not in visits.ANALYSIS_STEPS]
    if bad:
        raise HTTPException(422, f"unknown steps: {bad}")
    if "extracting" in steps:
        steps = list(visits.ANALYSIS_STEPS)
    only = list(dict.fromkeys(steps + ["combining", "saved"]))
    return visits.start_processing(vid, only=only)


# ------------------------------------------------------------------------------------------------------- history
@router.get("/api/history", tags=["history"])
def history(q: str | None = None, kind: str | None = None, danger: bool | None = None, date_from: str | None = None,
            date_to: str | None = None, sort: str = "newest", page: int = Query(1, ge=1), size: int = Query(24, ge=1, le=1000),
            p: Principal = Depends(require("viewer"))):
    """Camera visits, videos, photos and sounds analysed here, in one list."""
    if kind and kind not in visits.KINDS:
        raise HTTPException(422, f"kind must be one of {', '.join(visits.KINDS)}")
    out = visits.history(q, kind, danger, date_from, date_to, sort, page, size)
    for it in out["items"]:
        _seen_by(it, p)
        if it["image"] and it["kind"] in ("camera", "video") and p.has("researcher"):
            it["image"] += f"?t={file_token(it['id'])}"  # not every screenshot is blurred: those need the signed link
    return out


@router.get("/api/visits", tags=["history"])
def list_visits(q: str | None = None, taxon_id: int | None = None, source: str | None = None, danger: bool | None = None,
                date_from: str | None = None, date_to: str | None = None, sort: str = "newest",
                page: int = Query(1, ge=1), size: int = Query(48, ge=1, le=200), p: Principal = Depends(require("viewer"))):
    out = visits.listing(q, taxon_id, source, danger, date_from, date_to, sort, page, size)
    if p.has("researcher"):  # non-blurred screenshots are shown to researchers through a signed link
        for it in out["items"]:
            if it["screenshot"]:
                it["screenshot"] += f"?t={file_token(it['id'])}"
    for it in out["items"]:
        _seen_by(it, p)
    return out


@router.get("/api/visits/{vid}", tags=["history"])
def get_visit(vid: str, p: Principal = Depends(require("viewer"))):
    v = _visit_or_404(vid)
    v["can_play"] = p.has("researcher")
    v["file_token"] = file_token(vid) if p.has("researcher") else None
    return _seen_by(v, p)


@router.post("/api/place-name", tags=["history"])
def place_name(body: dict = Body(...), p: Principal = Depends(require("viewer"))):
    """The nearest town to a point, from the list inside ECHOES: nothing is looked up online, nothing is stored."""
    c = _place(body.get("lat"), body.get("lon"), None, "manual")
    return dict(name=places.name(c["lat"], c["lon"]) if c else None)


@router.post("/api/history/fill-places", tags=["history"])
def fill_places(body: dict = Body(...), p: Principal = Depends(require("researcher"))):
    """Give every History item that has no location the one the user confirmed (items from before places were saved)."""
    place = _place(body.get("lat"), body.get("lon"), body.get("accuracy_m"), "manual")
    if place is None:
        raise HTTPException(422, "send the latitude and longitude")
    n = visits.fill_places(place)
    db.audit("history_places_filled", user=p.name, target=str(n))
    return dict(updated=n)


@router.put("/api/visits/{vid}/place", tags=["history"])
def set_visit_place(vid: str, body: dict = Body(...), p: Principal = Depends(require("researcher"))):
    """Say where a visit or video was recorded (for example one from before places were saved)."""
    place = _place(body.get("lat"), body.get("lon"), body.get("accuracy_m"), "manual")
    if place is None:
        raise HTTPException(422, "send the latitude and longitude")
    try:
        out = visits.set_place(vid, place)
    except KeyError as e:
        _404(e)
    db.audit("visit_place_set", user=p.name, target=vid)
    return _seen_by(out, p)


@router.get("/api/visits/{vid}/file/{rel:path}", tags=["history"])
def visit_file(vid: str, rel: str, request: Request, t: str | None = None):
    v = _visit_or_404(vid)
    if not _public_file(rel, v) and not _token_ok(vid, t):
        p = principal(request)
        if not p.has("researcher"):
            raise HTTPException(403, "recordings, frames and audio can contain people and voices; they need a researcher key")
    try:
        f = visits.file_path(vid, rel)
    except (KeyError, FileNotFoundError) as e:
        _404(e)
    return FileResponse(f, headers={"Cache-Control": "private, max-age=600"})


@router.get("/api/visits/{vid}/download", tags=["history"])
def download_visit(vid: str, request: Request, background: BackgroundTasks, t: str | None = None):
    if not _token_ok(vid, t) and not principal(request).has("researcher"):
        raise HTTPException(403, "downloading a visit folder needs a researcher key")
    TMP.mkdir(parents=True, exist_ok=True)
    try:
        name, path = visits.zip_to(vid, TMP / f"{uuid.uuid4().hex}.zip")
    except KeyError as e:
        _404(e)
    background.add_task(lambda: Path(path).unlink(missing_ok=True))
    return FileResponse(path, media_type="application/zip", filename=f"{name}.zip")


@router.delete("/api/visits/{vid}", tags=["history"])
def delete_visit(vid: str, p: Principal = Depends(require("researcher"))):
    try:
        visits.delete(vid)
    except KeyError as e:
        _404(e)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    db.audit("visit_deleted", user=p.name, target=vid)
    return dict(deleted=vid)


# ------------------------------------------------------------------------------------------------------- alerts
@router.get("/api/alerts", tags=["alerts"])
def list_alerts(limit: int = Query(100, ge=1, le=500), unread: bool = False, p: Principal = Depends(require("viewer"))):
    out = alerts.listing(limit, unread)
    for a in out["items"]:
        _seen_by(a, p)
    return out


@router.post("/api/alerts/read-all", tags=["alerts"])
def alerts_read_all(p: Principal = Depends(require("researcher"))):
    return dict(updated=alerts.mark(None, read=True))


@router.post("/api/alerts/{aid}/read", tags=["alerts"])
def alert_read(aid: int, p: Principal = Depends(require("researcher"))):
    if not alerts.mark(aid, read=True):
        raise HTTPException(404, "alert not found")
    return dict(ok=True)


@router.post("/api/alerts/{aid}/acknowledge", tags=["alerts"])
def alert_ack(aid: int, p: Principal = Depends(require("researcher"))):
    if not alerts.mark(aid, acknowledged=True):
        raise HTTPException(404, "alert not found")
    db.audit("alert_acknowledged", user=p.name, target=str(aid))
    return dict(ok=True)


# ------------------------------------------------------------------------------------------------------- species info
def _visit_counts() -> dict:
    with db.session() as s:
        return dict(s.execute(select(db.Visit.taxon_id, func.count()).where(db.Visit.taxon_id.is_not(None))
                              .group_by(db.Visit.taxon_id)).all())


def _decorate(r: dict, counts: dict, dangerous: set) -> dict:
    r = dict(r)
    r["visits"] = int(counts.get(r["taxon_id"], 0))
    r["marked_dangerous"] = r["taxon_id"] in dangerous
    r["image_url"] = f"/api/species-info/{r['taxon_id']}/image" if r.get("image") else None
    r["sound_url"] = f"/api/species-info/{r['taxon_id']}/sound" if r.get("sound_sample") else None
    return r


@router.get("/api/species-info", tags=["species"])
def species_info_list(q: str | None = None, category: str | None = None, p: Principal = Depends(require("viewer"))):
    doc = species_info.load()
    counts, dangerous = _visit_counts(), set(settings.get()["dangerous_taxa"])
    items = doc.get("species", [])
    if q:
        ql = q.lower()
        items = [r for r in items if ql in (r["scientific_name"] or "").lower() or ql in (r["common_name"] or "").lower()
                 or ql in (r.get("family") or "").lower()]
    if category:
        items = [r for r in items if r["category"] == category]
    cats = sorted({r["category"] for r in doc.get("species", [])})
    return dict(items=[_decorate(r, counts, dangerous) for r in items], categories=cats, created=doc.get("created"),
                missing=bool(doc.get("missing")), note=doc.get("note"), sort=doc.get("sort"),
                overrides_error=doc.get("overrides_error"))


@router.get("/api/species-info/{taxon_id}", tags=["species"])
def species_info_one(taxon_id: int, p: Principal = Depends(require("viewer"))):
    for r in species_info.load().get("species", []):
        if r["taxon_id"] == taxon_id:
            return _decorate(r, _visit_counts(), set(settings.get()["dangerous_taxa"]))
    raise HTTPException(404, "this species is not in the models' label sets")


@router.get("/api/species-info/{taxon_id}/{kind}", tags=["species"])
def species_info_media(taxon_id: int, kind: str, p: Principal = Depends(require("viewer"))):
    if kind not in ("image", "sound"):
        raise HTTPException(404, "not found")
    try:
        return FileResponse(species_info.media_file(taxon_id, kind), headers={"Cache-Control": "public, max-age=86400"})
    except FileNotFoundError as e:
        _404(e)


# ------------------------------------------------------------------------------------------------------- behaviour
@router.get("/api/behaviour/status", tags=["behaviour"])
def behaviour_status(p: Principal = Depends(require("viewer"))):
    on = behaviour.connected()
    return dict(status="connected" if on else "not_connected",
                message=None if on else "Behaviour analysis not connected yet",
                enabled=bool(settings.get()["behaviour_enabled"]), configured=bool(os.environ.get("ECHOES_BEHAVIOUR_MODEL")),
                interface=dict(input=["visitId", "mediaPath", "mediaType", "species", "detections", "startTime", "endTime"],
                               output=["status", "primaryBehaviour", "confidence", "explanation",
                                       "segments[{startSec,endSec,behaviour,confidence}]"]))


# ------------------------------------------------------------------------------------------------------- jobs
@jobs.handler("visit")
def _job_visit(job_id, visit_id, only=None):
    return visits.process_visit(job_id, visit_id, only)
