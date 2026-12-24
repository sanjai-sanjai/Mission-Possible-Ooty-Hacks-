"""ECHOES API (FastAPI). Every prediction it returns was produced by the registered models through the agents; every
metric is read from evaluation reports written by real runs. OpenAPI docs: /docs."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import threading
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from sqlalchemy import func, select

from .. import db
from ..config import CKPT, CONFIGS, ECO_BBOX, MANIFESTS, RAW, REPO, REPORTS, STORE, UPLOADS
from ..ml import registry
from ..ml.decision import AMBIGUOUS, CATEGORIES, KNOWN, NOISE, UNFAMILIAR
from ..utils.logs import log
from . import jobs
from .security import Principal, keys_configured, limiter, open_access, open_to_all, principal, public_read, require, short_keys
from .web import Pages

VERSION = "1.0.0"
FRONTEND = REPO / "apps" / "frontend"
ARTEFACTS = STORE / "artefacts"
TERRAIN = STORE / "terrain"
app = FastAPI(title="ECHOES Beyond the Canopy API", version=VERSION,
              description="Multimodal wildlife intelligence: acoustic and visual recognition, ecological reasoning, "
                          "open-set decisions and pattern discovery. Unfamiliar patterns are leads for expert review, "
                          "never confirmed new species.")
app.add_middleware(CORSMiddleware, allow_origins=[o for o in os.environ.get("ECHOES_CORS", "").split(",") if o],
                   allow_methods=["*"], allow_headers=["*"])
_started = datetime.utcnow()
_warm = dict(status="not started", loaded=[], errors={})


# ------------------------------------------------------------------------------------------------- middleware / start
@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        ip = request.client.host if request.client else "?"
        upload = request.method == "POST" and request.url.path == "/api/observations"
        try:
            limiter.check(f"{ip}:{'up' if upload else 'all'}", 20 if upload else 600, 10 if upload else 120)
        except HTTPException as e:
            return JSONResponse({"detail": e.detail}, status_code=e.status_code, headers=e.headers)
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


def _warm_animals():
    """Load the finder and the outline model, and let each run once: the first run is the slowest."""
    from PIL import Image

    from ..ml.vision import finder, segment
    from ..services.turns import turn

    if finder.available() and segment.available():
        im = Image.new("RGB", (640, 480), (90, 110, 80))
        with turn():
            finder.Finder.get().detect(im)
            segment.Outliner.get().look(im).boxes([[100, 100, 300, 300]])


def _warmup():
    _warm["status"] = "loading"
    for name, fn in (("vision", lambda: __import__("echoes.ml.vision.model", fromlist=["x"]).VisionModel.get().bc.drop_text()),
                     ("audio", lambda: __import__("echoes.ml.audio.model", fromlist=["x"]).AudioModel.get()),
                     ("perch", lambda: __import__("echoes.ml.audio.perch", fromlist=["x"]).Perch.get()),
                     ("detector", lambda: __import__("echoes.ml.vision.detector", fromlist=["x"]).Detector.get()),
                     ("animals", _warm_animals),
                     ("open_set", lambda: __import__("echoes.pipelines.openset", fromlist=["x"]).load_policy()),
                     ("ecology", lambda: __import__("echoes.pipelines.ecology", fromlist=["x"]).load_ecology()),
                     ("fusion", lambda: __import__("echoes.pipelines.fusion", fromlist=["x"]).load_fusion())):
        try:
            fn()
            _warm["loaded"].append(name)
        except Exception as e:
            _warm["errors"][name] = f"{type(e).__name__}: {e}"[:300]
    _warm["status"] = "done"


@app.on_event("startup")
def startup():
    db.init_db()
    for name in short_keys():  # the name only; the key is never logged
        log(f"{name} is shorter than 16 characters and is ignored: requests that need it (from other computers, or with ECHOES_OPEN_ACCESS=0) get 'invalid API key'")
    if open_to_all():
        log("ECHOES_OPEN_ACCESS=all: every request has full access without a key; publish the port on this computer only")
    from ..services import power, visits

    if power.full_speed():
        log("full speed: Windows will not slow the analysis down on battery")
    jobs.recover()
    visits.recover()
    if os.environ.get("ECHOES_WARMUP", "1") == "1":
        threading.Thread(target=_warmup, daemon=True).start()


# --------------------------------------------------------------------------------------------------------- helpers
def _species_map(s) -> dict:
    return {r.taxon_id: r for r in s.scalars(select(db.Species)).all()}


def _coords(o, p: Principal) -> dict:
    if p.has("admin") or (p.has("researcher") and not o.sensitive):
        return dict(lat=o.lat, lon=o.lon, precision="exact")
    return dict(lat=o.lat_public, lon=o.lon_public,
                precision="generalised to 0.2 degrees (threatened species)" if o.sensitive else "exact")


_PUBLIC = Principal("viewer", "safe locations")  # what the public may see, used when "Safe locations" is on


def _place_view(o, p: Principal) -> dict | None:
    from ..services import place as places
    from ..services.visits import record_place

    return places.view(record_place(o), bool(o.sensitive), p.has("admin") or (p.has("researcher") and not o.sensitive))


def _obs_brief(o, sp: dict, p: Principal, media: list | None = None) -> dict:
    t = sp.get(o.decision_taxon_id)
    d = dict(id=o.id, status=o.status, decision=o.decision, taxon_id=o.decision_taxon_id,
             species=t.scientific_name if t else None, common=t.common_name if t else None,
             confidence=o.decision_confidence, novelty=o.novelty, priority=o.priority, cluster_id=o.cluster_id,
             review_status=o.review_status, origin=o.origin, observed_at=o.observed_at.isoformat() if o.observed_at else None,
             created=o.created.isoformat() if o.created else None, has_audio=o.has_audio, has_image=o.has_image,
             habitat_zone=o.habitat_zone, season=o.season, sensitive=o.sensitive, error=o.error, place=_place_view(o, p),
             **_coords(o, p))
    if media is not None:
        d["thumb"] = next((f"/api/media/{m.id}/display" for m in media if m.kind == "image" and (m.derived or {}).get("display")), None)
    return d


def _report(rel: str):
    f = (REPORTS / rel).resolve()
    if REPORTS.resolve() not in f.parents or not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf8"))


def _clean(x):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    return x


# ---------------------------------------------------------------------------------------------------------- health
@app.get("/api/health", tags=["system"])
def health():
    """Liveness: the process answers and the database is reachable."""
    with db.session() as s:
        s.execute(select(1))
    return dict(status="ok", version=VERSION, uptime_s=(datetime.utcnow() - _started).total_seconds())


@app.get("/api/ready", tags=["system"])
def ready():
    """Readiness: registered champions, model loading state, and whether write access is configured."""
    names = ["vision-species", "vision-activity", "audio-species", "audio-activity", "audio-env", "audio-quality",
             "novelty", "ecology", "fusion", "ssl"]
    champs = {n: registry.champion(n) for n in names}
    required = ["vision-species", "audio-species", "audio-activity", "audio-env", "novelty"]
    ok = all(champs[n] for n in required) and not _warm["errors"]
    return JSONResponse(dict(ready=ok, champions=champs, warmup=_warm, write_keys_configured=keys_configured(),
                             public_read=public_read(), local_full_access=open_access(),
                             missing=[n for n in required if not champs[n]]), status_code=200 if ok else 503)


# --------------------------------------------------------------------------------------------------------- overview
@app.get("/api/overview", tags=["dashboard"])
def overview(p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        total = s.scalar(select(func.count(db.Observation.id)))
        by_status = dict(s.execute(select(db.Observation.status, func.count()).group_by(db.Observation.status)).all())
        by_dec = dict(s.execute(select(db.Observation.decision, func.count()).where(db.Observation.status == "done")
                                .group_by(db.Observation.decision)).all())
        species = s.scalar(select(func.count(func.distinct(db.Observation.decision_taxon_id)))
                           .where(db.Observation.decision == KNOWN))
        clusters = s.scalar(select(func.count(db.Cluster.id)).where(db.Cluster.status == "active"))
        open_inv = s.scalar(select(func.count(db.Investigation.id)).where(db.Investigation.status == "open"))
        recent = s.scalars(select(db.Observation).order_by(db.Observation.created.desc()).limit(8)).all()
        sp = _species_map(s)
        media = {}
        for m in s.scalars(select(db.MediaFile).where(db.MediaFile.observation_id.in_([o.id for o in recent]))).all():
            media.setdefault(m.observation_id, []).append(m)
        rec = [_obs_brief(o, sp, p, media.get(o.id, [])) for o in recent]
        top_inv = s.execute(select(db.Investigation, db.Observation).join(
            db.Observation, db.Observation.id == db.Investigation.observation_id).where(
            db.Investigation.status == "open").order_by(db.Investigation.priority.desc()).limit(5)).all()
        inv = [dict(id=i.id, observation_id=o.id, priority=i.priority, decision=o.decision, reasons=i.reasons[:2])
               for i, o in top_inv]
        jobs_running = s.scalar(select(func.count(db.Job.id)).where(db.Job.status.in_(["queued", "running"])))
    headline = {}
    v = _report("training/vision.json") or {}
    a = _report("training/audio.json") or {}
    o_ = _report("openset/openset.json") or {}
    if v.get("champion"):
        headline["image_test_top1"] = v["champion"]["test"].get("top1")
        headline["image_test_macro_f1"] = v["champion"]["test"].get("macro_f1")
    if isinstance(a.get("species"), dict) and "macro_f1" in a["species"]:
        headline["audio_test_top1"] = a["species"].get("top1")
        headline["audio_test_macro_f1"] = a["species"].get("macro_f1")
    for m in ("image", "audio"):
        sel = (o_.get(m) or {}).get("test_selected") or {}
        if sel:
            headline[f"{m}_unknown_auroc"] = sel.get("auroc")
            headline[f"{m}_unknown_fpr95"] = sel.get("fpr95")
    return _clean(dict(total=total, by_status=by_status, by_decision={c: by_dec.get(c, 0) for c in CATEGORIES},
                       species_recognised=species, active_clusters=clusters, open_investigations=open_inv,
                       jobs_active=jobs_running, recent=rec, top_investigations=inv, headline_metrics=headline,
                       headline_source="reports written by the evaluation runs (test splits)"))


# ------------------------------------------------------------------------------------------------- observations
@app.post("/api/observations", tags=["observations"], status_code=202)
async def create_observation(request: Request, images: list[UploadFile] = File(default=[]),
                             audio: UploadFile | None = File(default=None), lat: float | None = Form(None),
                             lon: float | None = Form(None), observed_at: str | None = Form(None),
                             temp_c: float | None = Form(None), humidity_pct: float | None = Form(None),
                             precip_mm: float | None = Form(None), notes: str | None = Form(None),
                             place_lat: float | None = Form(None), place_lon: float | None = Form(None),
                             place_accuracy_m: float | None = Form(None), place_source: str | None = Form(None),
                             p: Principal = Depends(require("researcher"))):
    """Submit an image (or several), an audio recording, or both, with optional location, time and weather.
    The files are validated (content-sniffed format, size, decode) before anything is stored for analysis. The same
    file may be sent again: it is always analysed.

    lat / lon say where the animal was recorded, and the habitat check uses them. place_* say where the file was
    uploaded: they are only kept and shown, unless place_source is "manual" (the user set the recording place)."""
    from ..agents.data import DataQualityAgent
    from ..services import place as places

    try:
        place = places.clean(place_lat, place_lon, place_accuracy_m, place_source)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if place and place["source"] == "manual" and lat is None:
        lat, lon = place["lat"], place["lon"]

    images = [f for f in images if f and f.filename]
    if audio is not None and not audio.filename:
        audio = None
    if not images and audio is None and lat is None:
        raise HTTPException(400, "submit at least an image, an audio recording, or a location")
    if len(images) > 6:
        raise HTTPException(400, "at most 6 images per observation")
    dq = DataQualityAgent()
    obs_id = "obs-" + uuid.uuid4().hex[:16]
    d = UPLOADS / obs_id
    d.mkdir(parents=True, exist_ok=True)
    checks, files = [], []
    try:
        for kind, f in [("image", f) for f in images] + ([("audio", audio)] if audio else []):
            data = await f.read(130 * 2**20 + 1)
            if len(data) > 130 * 2**20:
                raise HTTPException(413, f"{f.filename}: file too large")
            tmp = d / f"{uuid.uuid4().hex}.bin"
            tmp.write_bytes(data)
            r = dq.check_file(tmp, kind)
            r["original_name"] = Path(f.filename).name[:200]
            if not r["ok"]:
                raise HTTPException(422, dict(file=r["original_name"], issues=r["issues"]))
            ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/tiff": ".tif"}.get(
                r["mime"], Path(f.filename).suffix.lower()[:6] or ".bin")
            final = d / f"{kind}-{len(files)}{ext}"
            tmp.replace(final)
            r["path"] = str(final)
            checks.append(r)
            files.append((kind, r))
    except HTTPException:
        import shutil

        shutil.rmtree(d, ignore_errors=True)
        raise
    meta = dq.check_metadata(lat, lon, observed_at, temp_c, humidity_pct, precip_mm)
    c = meta["clean"]
    with db.session() as s:
        s.add(db.Observation(id=obs_id, source="upload", origin="upload", lat=c.get("lat"), lon=c.get("lon"),
                             observed_at=c.get("observed_at"), month=c.get("month"), hour=c.get("hour"),
                             temp_c=c.get("temp_c"), humidity_pct=c.get("humidity_pct"), precip_mm=c.get("precip_mm"),
                             has_audio=any(k == "audio" for k, _ in files), has_image=any(k == "image" for k, _ in files),
                             status="queued", summary=dict(notes=(notes or "")[:2000], submitted_by=p.name, place=place,
                                                           input_issues=meta["issues"] + sum([r["issues"] for _, r in files], []))))
        s.flush()
        for kind, r in files:
            s.add(db.MediaFile(observation_id=obs_id, kind=kind, path=r["path"], original_name=r["original_name"],
                               sha256=r["sha256"], bytes=r["bytes"], mime=r["mime"], width=r.get("width"),
                               height=r.get("height"), duration_s=r.get("duration_s"), derived=dict(phash=r.get("phash"))))
    jid = jobs.submit("analyze", dict(observation_id=obs_id))
    db.audit("observation_submitted", user=p.name, target=obs_id, ip=request.client.host if request.client else None,
             files=len(files))
    return dict(observation_id=obs_id, job_id=jid, input_issues=meta["issues"] + sum([r["issues"] for _, r in files], []))


@jobs.handler("analyze")
def _job_analyze(job_id, observation_id):
    from ..agents.orchestrator import analyze_observation

    db.job_update(job_id, progress=0.1, message=f"analysing {observation_id}")
    return analyze_observation(observation_id)


def _det_box(d) -> dict:
    """One stored animal box in the shape services/counting.py groups (species name only for KNOWN_SPECIES)."""
    from ..ml.decision import KNOWN

    top = (d.species or [{}])[0] if d.species else {}
    known = d.category == KNOWN
    return dict(category=d.category, bbox=d.bbox, taxon_id=top.get("taxon_id") if known else None,
                species=top.get("name") if known else None, common=top.get("common") if known else None)


def _is_animal_box(d) -> bool:
    return bool(d.bbox) and d.detector_label not in ("whole_frame", None) and d.bbox != [0, 0, 1, 1]


def _media_counts(dets, m) -> dict:
    from ..services import colours
    from ..services.counting import count_animals

    mine = [d for d in dets if d.media_id == m.id and _is_animal_box(d)]
    c = count_animals([_det_box(d) for d in mine], (m.derived or {}).get("animal_count"))
    c["legend"] = colours.legend(c, colours.assign([e["taxon_id"] for e in c["species"]]))  # same colours as in the picture
    return {k: v for k, v in c.items() if k != "instances"}


def _labelled_detections(dets, media) -> list[dict]:
    """Stored detections with the per-picture label ("Tiger 2") added to each animal box."""
    from ..services.counting import count_animals

    lab = {}
    for m in media:
        mine = [d for d in dets if d.media_id == m.id and _is_animal_box(d)]
        for d, inst in zip(mine, count_animals([_det_box(x) for x in mine])["instances"]):
            lab[d.id] = inst
    return [dict(media_id=d.media_id, bbox=d.bbox, detector_label=d.detector_label, detector_score=d.detector_score,
                 category=d.category, species=d.species, novelty=d.novelty, taxonomy=d.taxonomy,
                 label=(lab.get(d.id) or {}).get("label"), group=(lab.get(d.id) or {}).get("group"),
                 heatmap=f"/api/artefacts/{d.heatmap_path}" if d.heatmap_path else None) for d in dets]


@app.post("/api/observations/{obs_id}/reanalyze", tags=["observations"], status_code=202)
def reanalyze(obs_id: str, p: Principal = Depends(require("researcher"))):
    with db.session() as s:
        o = s.get(db.Observation, obs_id)
        if o is None:
            raise HTTPException(404, "observation not found")
        o.status = "queued"
    return dict(job_id=jobs.submit("analyze", dict(observation_id=obs_id)))


@app.put("/api/observations/{obs_id}/place", tags=["observations"])
def set_observation_place(obs_id: str, body: dict = Body(...), p: Principal = Depends(require("researcher"))):
    """Say where an uploaded photo or sound was recorded."""
    from ..services import place as places, visits

    try:
        place = places.clean(body.get("lat"), body.get("lon"), body.get("accuracy_m"), "manual")
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if place is None:
        raise HTTPException(422, "send the latitude and longitude")
    with db.session() as s:
        o = s.get(db.Observation, obs_id)
        if o is None:
            raise HTTPException(404, "observation not found")
        if o.origin not in visits.OWN_ORIGINS:
            raise HTTPException(409, "this record belongs to the reference data and keeps its own place")
    visits.set_record_place(obs_id, place)
    db.audit("observation_place_set", user=p.name, target=obs_id)
    with db.session() as s:
        return dict(place=_place_view(s.get(db.Observation, obs_id), p))


@app.delete("/api/observations/{obs_id}", tags=["observations"])
def delete_observation(obs_id: str, p: Principal = Depends(require("researcher"))):
    """Delete a photo or sound uploaded here, with its files and result. Dataset samples cannot be deleted."""
    from ..services import visits

    with db.session() as s:
        o = s.get(db.Observation, obs_id)
        if o is None:
            raise HTTPException(404, "observation not found")
        if o.origin != "upload":
            raise HTTPException(409, "only photos and sounds uploaded here can be deleted this way")
        if o.status in ("queued", "processing"):
            raise HTTPException(409, "this is being analysed; wait for it to finish")
    visits.delete_record(obs_id)
    db.audit("observation_deleted", user=p.name, target=obs_id)
    return dict(deleted=obs_id)


@app.get("/api/observations", tags=["observations"])
def list_observations(decision: str | None = None, taxon_id: int | None = None, cluster_id: str | None = None,
                      status: str | None = None, origin: str | None = None, q: str | None = None,
                      min_lat: float | None = None, max_lat: float | None = None, min_lon: float | None = None,
                      max_lon: float | None = None, date_from: str | None = None, date_to: str | None = None,
                      modality: str | None = None, sort: str = "created", page: int = Query(1, ge=1),
                      size: int = Query(50, ge=1, le=500), p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        st = select(db.Observation)
        if decision:
            st = st.where(db.Observation.decision == decision)
        if taxon_id:
            st = st.where(db.Observation.decision_taxon_id == taxon_id)
        if cluster_id:
            st = st.where(db.Observation.cluster_id == cluster_id)
        if status:
            st = st.where(db.Observation.status == status)
        if origin:
            st = st.where(db.Observation.origin == origin)
        if modality == "audio":
            st = st.where(db.Observation.has_audio)
        elif modality == "image":
            st = st.where(db.Observation.has_image)
        elif modality == "both":
            st = st.where(db.Observation.has_audio, db.Observation.has_image)
        if None not in (min_lat, max_lat, min_lon, max_lon):
            st = st.where(db.Observation.lat_public.between(min_lat, max_lat), db.Observation.lon_public.between(min_lon, max_lon))
        if date_from:
            st = st.where(db.Observation.observed_at >= datetime.fromisoformat(date_from))
        if date_to:
            st = st.where(db.Observation.observed_at <= datetime.fromisoformat(date_to))
        if q:
            ql = f"%{q.lower()}%"
            ids = [t for (t,) in s.execute(select(db.Species.taxon_id).where(
                func.lower(db.Species.scientific_name).like(ql) | func.lower(db.Species.common_name).like(ql))).all()]
            st = st.where(db.Observation.decision_taxon_id.in_(ids) | db.Observation.id.like(f"%{q}%"))
        total = s.scalar(select(func.count()).select_from(st.subquery()))
        order = {"created": db.Observation.created.desc(), "priority": db.Observation.priority.desc().nulls_last(),
                 "novelty": db.Observation.novelty.desc().nulls_last(), "observed": db.Observation.observed_at.desc()}.get(
            sort, db.Observation.created.desc())
        rows = s.scalars(st.order_by(order).offset((page - 1) * size).limit(size)).all()
        sp = _species_map(s)
        media = {}
        for m in s.scalars(select(db.MediaFile).where(db.MediaFile.observation_id.in_([o.id for o in rows]))).all():
            media.setdefault(m.observation_id, []).append(m)
        return _clean(dict(total=total, page=page, size=size, items=[_obs_brief(o, sp, p, media.get(o.id, [])) for o in rows]))


def _media_view(m, p: Principal) -> dict:
    d = dict(id=m.id, kind=m.kind, original_name=m.original_name, bytes=m.bytes, mime=m.mime, duration_s=m.duration_s,
             width=m.width, height=m.height, quality=m.quality)
    dv = m.derived or {}
    if m.kind == "image":
        d.update(display=f"/api/media/{m.id}/display" if dv.get("display") else None,
                 boxes=f"/api/media/{m.id}/boxes" if dv.get("boxes") else None, outlined=bool(dv.get("outlined")), exif=dv.get("exif"),
                 privacy=dv.get("privacy"), detector=dv.get("detector"), detector_threshold=dv.get("detector_threshold"),
                 biological_activity=dv.get("biological_activity"), bio_threshold=dv.get("bio_threshold"),
                 people=len(dv.get("people") or []), vehicles=dv.get("vehicles"))
    else:
        d.update(audio=f"/api/media/{m.id}/audio", denoised=f"/api/media/{m.id}/denoised" if dv.get("denoised") else None,
                 spectrogram=f"/api/media/{m.id}/spectrogram" if dv.get("spectrogram") else None,
                 spectrogram_meta=dv.get("spectrogram_meta"), windows=dv.get("windows"), hop_s=dv.get("hop_s"),
                 act_threshold=dv.get("act_threshold"), human_voice=_human_voice(m))
    return d


def _human_voice(m) -> float:
    w = (m.derived or {}).get("windows") or []
    return max([x.get("environment", {}).get("human", 0) for x in w], default=0.0)


@app.get("/api/observations/{obs_id}", tags=["observations"])
def get_observation(obs_id: str, p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        o = s.get(db.Observation, obs_id)
        if o is None:
            raise HTTPException(404, "observation not found")
        sp = _species_map(s)
        media = s.scalars(select(db.MediaFile).where(db.MediaFile.observation_id == obs_id)).all()
        preds = s.scalars(select(db.Prediction).where(db.Prediction.observation_id == obs_id)).all()
        events = s.scalars(select(db.AcousticEvent).where(db.AcousticEvent.observation_id == obs_id)
                           .order_by(db.AcousticEvent.start_s)).all()
        dets = s.scalars(select(db.Detection).where(db.Detection.observation_id == obs_id)).all()
        expl = s.scalars(select(db.Explanation).where(db.Explanation.observation_id == obs_id)).all()
        traces = s.scalars(select(db.AgentTrace).where(db.AgentTrace.observation_id == obs_id)
                           .order_by(db.AgentTrace.id.desc()).limit(60)).all()
        inv = s.scalars(select(db.Investigation).where(db.Investigation.observation_id == obs_id)).first()
        ann = s.scalars(select(db.Annotation).where(db.Annotation.observation_id == obs_id)).all()
        last_run = (o.summary or {}).get("run_id")
        summ = json.loads(json.dumps(o.summary or {}, default=str))
        summ.pop("place", None)  # shown as observation.place, generalised for a threatened species
        if not p.has("admin") and o.sensitive:
            eco = summ.get("ecology") or {}
            for k in ("plausibility",):
                for v in (eco.get(k) or {}).values():
                    v.pop("nearest_record_km", None)
        out = dict(observation=_obs_brief(o, sp, p), summary=summ,
                   reference=dict(taxon_id=o.reference_taxon_id, role=o.reference_role,
                                  species=sp[o.reference_taxon_id].scientific_name if o.reference_taxon_id in sp else None,
                                  note="dataset label of a held-out observation, shown for evaluation only; models never see it")
                   if o.reference_taxon_id else None,
                   provenance=dict(source=o.source, origin=o.origin, source_url=o.source_url, licence=o.licence,
                                   attribution=o.attribution),
                   context=dict(month=o.month, hour=o.hour, temp_c=o.temp_c, humidity_pct=o.humidity_pct,
                                precip_mm=o.precip_mm, elevation=o.elevation, habitat_zone=o.habitat_zone, season=o.season),
                   media=[dict(_media_view(m, p), counts=_media_counts(dets, m)) if m.kind == "image" else _media_view(m, p)
                          for m in media],
                   predictions=[dict(modality=x.modality, model_version=x.model_version, top=x.top, confidence=x.confidence,
                                     novelty=x.novelty, p_correct=x.p_correct, category=x.category, reasons=x.reasons,
                                     evidence=x.evidence) for x in preds],
                   events=[dict(start=e.start_s, end=e.end_s, category=e.category, species=e.species, activity=e.activity,
                                environment=e.environment, novelty=e.novelty) for e in events],
                   detections=_labelled_detections(dets, media),
                   explanations=[dict(modality=e.modality, method=e.method, data=e.data, faithful=e.faithful,
                                      artifact=f"/api/artefacts/{e.artifact_path}" if e.artifact_path else None) for e in expl],
                   traces=[dict(agent=t.agent, status=t.status, duration_ms=t.duration_ms, model_version=t.model_version,
                                error=t.error, retries=t.retries, inputs=t.inputs, run_id=t.run_id,
                                started=t.started.isoformat()) for t in traces if t.run_id == last_run or not last_run],
                   investigation=None if inv is None else dict(id=inv.id, priority=inv.priority, factors=inv.factors,
                                                               reasons=inv.reasons, status=inv.status),
                   annotations=[dict(id=a.id, user=a.user, action=a.action, taxon_id=a.taxon_id, note=a.note,
                                     approved=a.approved, created=a.created.isoformat()) for a in ann])
    return _clean(out)


@app.get("/api/observations/{obs_id}/similar", tags=["observations"])
def similar(obs_id: str, modality: str = "image", k: int = Query(8, le=30), p: Principal = Depends(require("viewer"))):
    space = {"image": "image-champion", "audio": "audio-recording"}.get(modality)
    if space is None:
        raise HTTPException(400, "modality must be image or audio")
    with db.session() as s:
        e = s.scalars(select(db.Embedding).where(db.Embedding.observation_id == obs_id, db.Embedding.space == space)).first()
        if e is None:
            return dict(items=[], note=f"no {modality} embedding for this observation")
        q = db.from_blob(e.vector)
    hits = db.VectorIndex.search(modality, space, q, k, exclude=obs_id)
    with db.session() as s:
        sp = _species_map(s)
        obs = {o.id: o for o in s.scalars(select(db.Observation).where(db.Observation.id.in_([h[0] for h in hits]))).all()}
        media = {}
        for m in s.scalars(select(db.MediaFile).where(db.MediaFile.observation_id.in_(list(obs)))).all():
            media.setdefault(m.observation_id, []).append(m)
        return _clean(dict(items=[dict(_obs_brief(obs[i], sp, p, media.get(i, [])), similarity=sim) for i, sim in hits if i in obs],
                           method="cosine similarity of stored embeddings"))


# ------------------------------------------------------------------------------------------------------------ media
def _safe_file(path: str | None, roots: list[Path]) -> Path:
    if not path:
        raise HTTPException(404, "not available")
    f = Path(path)
    if not f.is_absolute():
        f = STORE / f
    f = f.resolve()
    if not any(r.resolve() in f.parents for r in roots) or not f.exists():
        raise HTTPException(404, "not available")
    return f


@app.get("/api/media/{media_id}/{what}", tags=["media"])
def media(media_id: int, what: str, p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        m = s.get(db.MediaFile, media_id)
        if m is None:
            raise HTTPException(404, "media not found")
        dv = m.derived or {}
        if what in ("display", "boxes", "spectrogram", "denoised"):
            f = _safe_file(dv.get(what), [ARTEFACTS])
        elif what == "audio" and m.kind == "audio":
            if _human_voice(m) > 0.5 and not p.has("researcher"):
                raise HTTPException(403, "this recording may contain human voices; playback needs a researcher key")
            f = _safe_file(m.path, [UPLOADS, RAW])
        else:
            raise HTTPException(404, "unknown media view")
    if what == "denoised" and _human_voice(m) > 0.5 and not p.has("researcher"):
        raise HTTPException(403, "this recording may contain human voices; playback needs a researcher key")
    return FileResponse(f, headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/artefacts/{rel:path}", tags=["media"])
def artefact(rel: str, p: Principal = Depends(require("viewer"))):
    f = _safe_file(str(STORE / rel), [ARTEFACTS])
    if f.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise HTTPException(404, "not available")
    return FileResponse(f)


# ------------------------------------------------------------------------------------------------------------- jobs
@app.get("/api/jobs", tags=["jobs"])
def list_jobs(status: str | None = None, kind: str | None = None, limit: int = Query(50, le=500),
              p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        st = select(db.Job)
        if status:
            st = st.where(db.Job.status == status)
        if kind:
            st = st.where(db.Job.kind == kind)
        rows = s.scalars(st.order_by(db.Job.created.desc()).limit(limit)).all()
        return _clean([dict(id=j.id, kind=j.kind, status=j.status, progress=j.progress, params=j.params, error=j.error,
                            created=j.created.isoformat(), started=j.started.isoformat() if j.started else None,
                            finished=j.finished.isoformat() if j.finished else None) for j in rows])


@app.get("/api/jobs/{job_id}", tags=["jobs"])
def get_job(job_id: str, p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        j = s.get(db.Job, job_id)
        if j is None:
            raise HTTPException(404, "job not found")
        return _clean(dict(id=j.id, kind=j.kind, status=j.status, progress=j.progress, params=j.params, result=j.result,
                           error=j.error, log=j.log, created=j.created.isoformat(),
                           started=j.started.isoformat() if j.started else None,
                           finished=j.finished.isoformat() if j.finished else None))


@app.post("/api/jobs/{job_id}/cancel", tags=["jobs"])
def cancel_job(job_id: str, p: Principal = Depends(require("researcher"))):
    try:
        st = jobs.cancel(job_id)
    except KeyError:
        raise HTTPException(404, "job not found")
    db.audit("job_cancel", user=p.name, target=job_id, result=st)
    return dict(id=job_id, status=st, note=None if st == "cancelled" else "only queued jobs can be cancelled")


# ---------------------------------------------------------------------------------------------------------- species
@app.get("/api/species", tags=["species"])
def species(role: str | None = None, q: str | None = None, p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        st = select(db.Species)
        if role:
            st = st.where(db.Species.role == role)
        if q:
            ql = f"%{q.lower()}%"
            st = st.where(func.lower(db.Species.scientific_name).like(ql) | func.lower(db.Species.common_name).like(ql))
        rows = s.scalars(st.order_by(db.Species.scientific_name)).all()
        counts = dict(s.execute(select(db.Observation.decision_taxon_id, func.count()).where(
            db.Observation.decision == KNOWN).group_by(db.Observation.decision_taxon_id)).all())
        return [dict(taxon_id=r.taxon_id, name=r.scientific_name, common=r.common_name, klass=r.klass, order=r.order,
                     family=r.family, genus=r.genus, iucn=r.iucn, sensitive=r.sensitive, role=r.role,
                     in_image_model=r.in_image_model, in_audio_model=r.in_audio_model, recognised=counts.get(r.taxon_id, 0))
                for r in rows]


@app.get("/api/species/{taxon_id}", tags=["species"])
def species_detail(taxon_id: int, p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        r = s.get(db.Species, taxon_id)
        if r is None:
            raise HTTPException(404, "species not found")
        n = s.scalar(select(func.count(db.Observation.id)).where(db.Observation.decision_taxon_id == taxon_id,
                                                                db.Observation.decision == KNOWN))
    prof = None
    try:
        from ..pipelines.ecology import load_ecology

        m, v = load_ecology()
        if taxon_id in m.profiles:
            pr = m.profiles[taxon_id]
            prof = dict(model_version=v, presences=pr["n"], elevation_quantiles=pr["elev_q"], month_ratio=pr["month_ratio"],
                        hour_ratio=pr["hour_ratio"] if pr["n_hour"] >= 20 else None, cv=m.cv.get(taxon_id),
                        note="month and hour ratios are relative to all-species observation effort")
    except Exception as e:
        prof = dict(error=str(e)[:200])
    return _clean(dict(taxon_id=r.taxon_id, name=r.scientific_name, common=r.common_name, klass=r.klass, order=r.order,
                       family=r.family, genus=r.genus, iucn=r.iucn, sensitive=r.sensitive, role=r.role,
                       gbif=dict(key=r.gbif_key, name=r.gbif_name), recognised=n, ecology=prof))


# ------------------------------------------------------------------------------------------------------------- map
@app.get("/api/map/observations", tags=["map"])
def map_observations(decision: str | None = None, taxon_id: int | None = None,
                     safe: bool = Query(True, description="Safe locations: threatened species only on the 0.2-degree grid, whatever the caller's role"),
                     p: Principal = Depends(require("viewer"))):
    """Analysed observations with a place. `safe` is on by default and is applied here, on the server: the exact
    position of a sensitive species is then not in the response at all, also not for an admin or for this computer.
    With safe=0 the caller's role decides, as on every other route."""
    with db.session() as s:
        st = select(db.Observation).where(db.Observation.lat_public.is_not(None), db.Observation.status == "done")
        if decision:
            st = st.where(db.Observation.decision == decision)
        if taxon_id:
            st = st.where(db.Observation.decision_taxon_id == taxon_id)
        sp = _species_map(s)
        obs = s.scalars(st.limit(5000)).all()
        thumbs: dict = {}
        for m in s.scalars(select(db.MediaFile).join(db.Observation, db.Observation.id == db.MediaFile.observation_id)
                           .where(db.MediaFile.kind == "image", db.Observation.lat_public.is_not(None))).all():
            if (m.derived or {}).get("display"):
                thumbs.setdefault(m.observation_id, f"/api/media/{m.id}/display")
        feats = []
        for o in obs:
            c = _coords(o, _PUBLIC if safe else p)
            t = sp.get(o.decision_taxon_id)
            feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[c["lon"], c["lat"]]),
                              properties=dict(id=o.id, decision=o.decision, species=t.scientific_name if t else None,
                                              common=t.common_name if t else None, priority=o.priority,
                                              cluster_id=o.cluster_id, precision=c["precision"],
                                              habitat_zone=o.habitat_zone, taxon_id=o.decision_taxon_id,
                                              confidence=o.decision_confidence, sensitive=bool(o.sensitive),
                                              approximate=c["precision"] != "exact", has_audio=o.has_audio,
                                              thumb=thumbs.get(o.id))))
    return _clean(dict(type="FeatureCollection", features=feats, safe=safe, grid_deg=0.2,
                       approximate=sum(f["properties"]["approximate"] for f in feats)))


# Terrain for the 3D map without internet: height tiles saved by scripts/save_terrain.py into $ECHOES_STORE/terrain
@app.get("/api/map/terrain", tags=["map"])
def terrain_status(p: Principal = Depends(require("viewer"))):
    f = TERRAIN / "pack.json"
    if not f.exists():
        return dict(available=False, hint="Run: python scripts/save_terrain.py (once, with internet; about 28 MB)")
    return dict(json.loads(f.read_text(encoding="utf8")), available=True)


@app.get("/api/map/terrain/{z}/{x}/{y}.png", tags=["map"])
def terrain_tile(z: int, x: int, y: int, p: Principal = Depends(require("viewer"))):
    f = TERRAIN / str(z) / str(x) / f"{y}.png"
    if not f.exists():
        raise HTTPException(404, "this terrain tile is not saved")
    return FileResponse(f, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


_suit_cache: dict = {}


def _suitability_grid(taxon_id: int, month: int | None):
    from ..ml.datasets import environment as env
    from ..ml.ecology import SDM_FEATURES
    from ..pipelines.ecology import load_ecology

    m, v = load_ecology()
    key = (v, taxon_id, month)
    if key in _suit_cache:
        return _suit_cache[key]
    if taxon_id not in m.models:
        raise HTTPException(404, "no ecological model for this species")
    step = 0.1
    lats = np.arange(ECO_BBOX["lat"][1] - step / 2, ECO_BBOX["lat"][0], -step)
    lons = np.arange(ECO_BBOX["lon"][0] + step / 2, ECO_BBOX["lon"][1], step)
    X, valid = [], []
    for la in lats:
        for lo in lons:
            c = env.covariates(float(la), float(lo), month, None)
            valid.append(c.get("bio1_mean_temp") is not None)
            X.append([c[f] if c.get(f) is not None else np.nan for f in SDM_FEATURES])
    X = np.array(X, np.float32)
    raw = m.models[taxon_id].predict(X)
    ref = m.profiles[taxon_id]["suitability_ref"]
    pct = np.searchsorted(ref, raw) / max(1, len(ref))
    grid = np.where(np.array(valid), pct, np.nan).reshape(len(lats), len(lons))
    _suit_cache[key] = (grid, lats, lons, v)
    if len(_suit_cache) > 40:
        _suit_cache.pop(next(iter(_suit_cache)))
    return _suit_cache[key]


@app.get("/api/ecology/suitability/{taxon_id}.png", tags=["ecology"])
def suitability_png(taxon_id: int, month: int | None = Query(None, ge=1, le=12), p: Principal = Depends(require("viewer"))):
    from PIL import Image

    from ..ml.render import lut

    grid, *_ = _suitability_grid(taxon_id, month)
    col = lut("viridis")[(np.nan_to_num(grid) * 255).clip(0, 255).astype(np.uint8)]
    alpha = np.where(np.isnan(grid), 0, 170).astype(np.uint8)
    im = Image.fromarray(np.dstack([col, alpha]), "RGBA").resize((grid.shape[1] * 4, grid.shape[0] * 4), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/ecology/suitability/{taxon_id}", tags=["ecology"])
def suitability_meta(taxon_id: int, month: int | None = Query(None, ge=1, le=12), p: Principal = Depends(require("viewer"))):
    grid, lats, lons, v = _suitability_grid(taxon_id, month)
    return _clean(dict(taxon_id=taxon_id, month=month, model_version=v,
                       bounds=[[ECO_BBOX["lat"][0], ECO_BBOX["lon"][0]], [ECO_BBOX["lat"][1], ECO_BBOX["lon"][1]]],
                       resolution_deg=0.1, image=f"/api/ecology/suitability/{taxon_id}.png" + (f"?month={month}" if month else ""),
                       mean_percentile=float(np.nanmean(grid)), cells=int(np.isfinite(grid).sum()),
                       meaning="relative habitat suitability (percentile of the species' own presence records), "
                               "from a presence-only model; not a probability of occurrence"))


@app.get("/api/ecology/context", tags=["ecology"])
def eco_context(lat: float, lon: float, month: int | None = Query(None, ge=1, le=12), hour: float | None = None,
                p: Principal = Depends(require("viewer"))):
    from ..agents.reasoning import EcologicalAgent

    r = EcologicalAgent().analyze(lat, lon, month, hour)
    return _clean(r)


# ------------------------------------------------------------------------------------------------------- analytics
@app.get("/api/analytics", tags=["dashboard"])
def analytics(origin: str | None = None, p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        st = select(db.Observation).where(db.Observation.status == "done")
        if origin:
            st = st.where(db.Observation.origin == origin)
        obs = s.scalars(st).all()
        sp = _species_map(s)
        ev = s.execute(select(db.AcousticEvent.category, db.AcousticEvent.environment)).all()
    known = [o for o in obs if o.decision == KNOWN and o.decision_taxon_id]
    cnt = Counter(o.decision_taxon_id for o in known)
    n = sum(cnt.values())
    shannon = -sum((c / n) * math.log(c / n) for c in cnt.values()) if n else None
    simpson = 1 - sum((c / n) ** 2 for c in cnt.values()) if n else None
    rng = np.random.default_rng(0)
    seq = [o.decision_taxon_id for o in known]
    curve = []
    if seq:
        steps = sorted(set(np.linspace(1, len(seq), min(40, len(seq))).astype(int)))
        acc = np.zeros(len(steps))
        for _ in range(20):
            perm = rng.permutation(seq)
            acc += [len(set(perm[:k])) for k in steps]
        curve = [dict(observations=int(k), species=float(v / 20)) for k, v in zip(steps, acc)]
    hour = {c: [0] * 24 for c in CATEGORIES}
    month = {c: [0] * 12 for c in CATEGORIES}
    for o in obs:
        if o.decision in hour and o.hour is not None:
            hour[o.decision][int(o.hour) % 24] += 1
        if o.decision in month and o.month:
            month[o.decision][o.month - 1] += 1
    zone = Counter((o.habitat_zone or "unknown", o.decision) for o in obs)
    zones = sorted({z for z, _ in zone})
    env_mix = Counter()
    for cat, e in ev:
        if e:
            env_mix[max(e, key=e.get)] += 1
    klass = Counter((sp[t].klass if t in sp else "unknown") for t in seq)
    top = [dict(taxon_id=t, name=sp[t].scientific_name if t in sp else str(t), common=sp[t].common_name if t in sp else None,
                count=c) for t, c in cnt.most_common(25)]
    nov = [o.novelty for o in obs if o.novelty is not None]
    hist = np.histogram(nov, bins=20, range=(0, 1))[0].tolist() if nov else []
    return _clean(dict(observations=len(obs), by_decision={c: sum(o.decision == c for o in obs) for c in CATEGORIES},
                       richness=len(cnt), shannon=shannon, simpson=simpson, accumulation=curve, hour=hour, month=month,
                       habitat_zones=dict(zones=zones, counts={c: [zone[(z, c)] for z in zones] for c in CATEGORIES}),
                       acoustic_environment=dict(env_mix), classes=dict(klass), top_species=top, novelty_histogram=hist,
                       note="computed from observations processed by this system (a sample of held-out records and "
                            "uploads), not a systematic survey: diversity values describe this sample only"))


_trends_cache: dict = {}


@app.get("/api/trends", tags=["dashboard"])
def trends(p: Principal = Depends(require("viewer"))):
    """Biodiversity trends (effort-corrected reporting rates per year and month) and ecological links (model drivers,
    suitability-environment correlations, niches, species found together), written by `build-trends`."""
    path = REPORTS / "trends" / "trends.json"
    if not path.exists():
        raise HTTPException(404, "Trends have not been built yet. Run  .\\make.ps1 build-trends  (it needs internet "
                                 "for the iNaturalist record counts, about 5 minutes).")
    mt = path.stat().st_mtime
    c = _trends_cache.get("data")
    if c is None or c[0] != mt:
        c = _trends_cache["data"] = (mt, json.loads(path.read_text(encoding="utf8")))
    return c[1]


# ------------------------------------------------------------------------------------------- clusters / investigation
def _cluster_view(c) -> dict:
    st = c.stats or {}
    return dict(id=c.id, modality=c.modality, version=c.version, method=c.method, size=c.size, stability=c.stability,
                cohesion=c.cohesion, separation=c.separation, artefact_score=c.artefact_score, priority=c.priority,
                status=c.status, observers=st.get("observers"), distinct_days=st.get("distinct_days"),
                first_seen=st.get("first_seen"), last_seen=st.get("last_seen"), artefact_flags=st.get("artefact_flags"),
                nearest_known=st.get("nearest_known"), priority_detail=st.get("priority"), lat_range=st.get("lat_range"),
                updated=c.updated.isoformat() if c.updated else None)


def _still_grouped(s, ids: list) -> dict:
    """{group id: how many of its records are still unfamiliar}: a record that got a name later has left the group"""
    return dict(s.execute(select(db.Observation.cluster_id, func.count()).where(
        db.Observation.cluster_id.in_(ids), db.Observation.decision == UNFAMILIAR).group_by(db.Observation.cluster_id)).all())


def _cluster_samples(s, ids: list, n: int = 4) -> dict:
    """{group id: up to n small pictures of its most typical records, one picture of each record}"""
    rows = s.execute(select(db.ClusterMember.cluster_id, db.ClusterMember.observation_id, db.MediaFile.id, db.MediaFile.derived)
                     .join(db.Observation, db.Observation.id == db.ClusterMember.observation_id)
                     .join(db.MediaFile, db.MediaFile.observation_id == db.ClusterMember.observation_id)
                     .where(db.ClusterMember.cluster_id.in_(ids), db.MediaFile.kind == "image",
                            db.Observation.cluster_id == db.ClusterMember.cluster_id, db.Observation.decision == UNFAMILIAR)
                     .order_by(db.ClusterMember.probability.desc())).all()
    out: dict = {}
    for cid, oid, mid, derived in rows:
        got = out.setdefault(cid, {})
        if (derived or {}).get("display") and len(got) < n:
            got.setdefault(oid, f"/api/media/{mid}/display")
    return {k: list(v.values()) for k, v in out.items()}


@app.get("/api/clusters", tags=["discovery"])
def clusters(modality: str | None = None, status: str = "active", p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        st = select(db.Cluster).where(db.Cluster.status == status)
        if modality:
            st = st.where(db.Cluster.modality == modality)
        rows = s.scalars(st.order_by(db.Cluster.priority.desc())).all()
        ids = [c.id for c in rows]
        pics, now = _cluster_samples(s, ids), _still_grouped(s, ids)
        out = [dict(_cluster_view(c), samples=pics.get(c.id, []), still=now.get(c.id, 0)) for c in rows]
        pts = []
        for o in s.scalars(select(db.Observation).where(db.Observation.decision == UNFAMILIAR)).all():
            for m in ("image", "audio"):
                xy = (o.summary or {}).get(f"xy_{m}")
                if xy and (modality is None or modality == m):
                    pts.append(dict(id=o.id, modality=m, x=xy[0], y=xy[1], cluster_id=o.cluster_id,
                                    reference_role=o.reference_role))
    sel = _report("discovery/selection.json")
    return _clean(dict(clusters=out, points=pts, selection=sel,
                       note="2-D layout (UMAP) is for display only; clustering ran on the full embeddings"))


@app.get("/api/clusters/{cid}", tags=["discovery"])
def cluster_detail(cid: str, p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        c = s.get(db.Cluster, cid)
        if c is None:
            raise HTTPException(404, "cluster not found")
        mem = s.scalars(select(db.ClusterMember).where(db.ClusterMember.cluster_id == cid)
                        .order_by(db.ClusterMember.probability.desc())).all()
        obs = {o.id: o for o in s.scalars(select(db.Observation).where(db.Observation.id.in_([m.observation_id for m in mem]))).all()}
        media = {}
        for m in s.scalars(select(db.MediaFile).where(db.MediaFile.observation_id.in_(list(obs)))).all():
            media.setdefault(m.observation_id, []).append(m)
        sp = _species_map(s)
        members = [dict(_obs_brief(obs[m.observation_id], sp, p, media.get(m.observation_id, [])),
                        similarity_to_centroid=m.probability, representative=m.representative) for m in mem if m.observation_id in obs]
    return _clean(dict(cluster=_cluster_view(c), members=members))


@app.post("/api/clusters/recluster", tags=["discovery"], status_code=202)
def recluster(p: Principal = Depends(require("researcher"))):
    return dict(job_id=jobs.submit("recluster", {}))


@jobs.handler("recluster")
def _job_recluster(job_id):
    from ..agents.discovery import DiscoveryAgent

    a = DiscoveryAgent()
    return dict(image=a.recluster("image"), audio=a.recluster("audio"))


@app.get("/api/investigations", tags=["investigation"])
def investigations(status: str | None = "open", decision: str | None = None, limit: int = Query(100, le=1000),
                   p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        st = select(db.Investigation, db.Observation).join(db.Observation, db.Observation.id == db.Investigation.observation_id)
        if status:
            st = st.where(db.Investigation.status == status)
        if decision:
            st = st.where(db.Observation.decision == decision)
        rows = s.execute(st.order_by(db.Investigation.priority.desc()).limit(limit)).all()
        sp = _species_map(s)
        media = {}
        for m in s.scalars(select(db.MediaFile).where(db.MediaFile.observation_id.in_([o.id for _, o in rows]))).all():
            media.setdefault(m.observation_id, []).append(m)
        items = [dict(id=i.id, priority=i.priority, factors=i.factors, reasons=i.reasons, status=i.status,
                      cluster_id=i.cluster_id, observation=_obs_brief(o, sp, p, media.get(o.id, []))) for i, o in rows]
        cl = s.scalars(select(db.Cluster).where(db.Cluster.status == "active").order_by(db.Cluster.priority.desc())).all()
    return _clean(dict(items=items, clusters=[_cluster_view(c) for c in cl],
                       weights=json.loads((CONFIGS / "priority.json").read_text(encoding="utf8")),
                       method="transparent heuristic weighted sum (configs/priority.json); not a probability of discovery"))


@app.post("/api/investigations/{inv_id}/status", tags=["investigation"])
def set_inv_status(inv_id: int, status: str = Form(...), p: Principal = Depends(require("researcher"))):
    if status not in ("open", "in_review", "reviewed", "dismissed", "escalated"):
        raise HTTPException(400, "invalid status")
    with db.session() as s:
        i = s.get(db.Investigation, inv_id)
        if i is None:
            raise HTTPException(404, "investigation not found")
        i.status, i.updated = status, db.now()
    db.audit("investigation_status", user=p.name, target=str(inv_id), status=status)
    return dict(id=inv_id, status=status)


# --------------------------------------------------------------------------------------------- feedback / learning
@app.post("/api/observations/{obs_id}/feedback", tags=["learning"])
def feedback(obs_id: str, action: str = Form(...), taxon_id: int | None = Form(None), note: str | None = Form(None),
             p: Principal = Depends(require("researcher"))):
    from ..agents.learning import ContinuousLearningAgent

    try:
        return ContinuousLearningAgent().feedback(obs_id, p.name, action, taxon_id, note)
    except KeyError:
        raise HTTPException(404, "observation not found")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/annotations", tags=["learning"])
def annotations(approved: bool | None = None, p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        st = select(db.Annotation)
        if approved is not None:
            st = st.where(db.Annotation.approved == approved)
        rows = s.scalars(st.order_by(db.Annotation.created.desc()).limit(500)).all()
        return [dict(id=a.id, observation_id=a.observation_id, cluster_id=a.cluster_id, user=a.user, action=a.action,
                     taxon_id=a.taxon_id, note=a.note, approved=a.approved, used_in_training=a.used_in_training,
                     created=a.created.isoformat()) for a in rows]


@app.post("/api/annotations/{aid}/approve", tags=["learning"])
def approve(aid: int, p: Principal = Depends(require("admin"))):
    from ..agents.learning import ContinuousLearningAgent

    try:
        return ContinuousLearningAgent().approve(aid, p.name)
    except KeyError:
        raise HTTPException(404, "annotation not found")


@app.get("/api/learning/drift", tags=["learning"])
def drift_history(p: Principal = Depends(require("viewer"))):
    with db.session() as s:
        rows = s.scalars(select(db.DriftEvent).order_by(db.DriftEvent.created.desc()).limit(100)).all()
        return _clean([dict(kind=r.kind, statistic=r.statistic, value=r.value, threshold=r.threshold, triggered=r.triggered,
                            details=r.details, created=r.created.isoformat()) for r in rows])


@app.post("/api/learning/drift", tags=["learning"])
def drift_run(p: Principal = Depends(require("researcher"))):
    from ..agents.learning import ContinuousLearningAgent

    return _clean(ContinuousLearningAgent().drift())


@app.post("/api/learning/retrain", tags=["learning"], status_code=202)
def retrain(p: Principal = Depends(require("admin"))):
    return dict(job_id=jobs.submit("retrain", dict(user=p.name)))


@jobs.handler("retrain")
def _job_retrain(job_id, user):
    from ..agents.learning import ContinuousLearningAgent

    return ContinuousLearningAgent().retrain_challenger()


@app.post("/api/models/{name}/promote", tags=["models"])
def promote(name: str, version: str = Form(...), reason: str = Form("expert-approved challenger"),
            p: Principal = Depends(require("admin"))):
    from ..agents.learning import ContinuousLearningAgent

    if name != "vision-species":
        raise HTTPException(400, "only vision-species challengers are produced by continuous learning")
    try:
        out = ContinuousLearningAgent().promote(version, p.name, reason)
    except KeyError:
        raise HTTPException(404, "version not found")
    except ValueError as e:
        raise HTTPException(409, str(e))
    jid = jobs.submit("refit_open_set", {})
    return dict(champion=out["champion"], refit_open_set_job=jid)


@app.post("/api/models/{name}/reject", tags=["models"])
def reject_model(name: str, version: str = Form(...), reason: str = Form("rejected by an admin"),
                 p: Principal = Depends(require("admin"))):
    from ..agents.learning import ContinuousLearningAgent

    if name != "vision-species":
        raise HTTPException(400, "only vision-species challengers are produced by continuous learning")
    try:
        return ContinuousLearningAgent().reject(version, p.name, reason)
    except KeyError:
        raise HTTPException(404, "version not found")
    except ValueError as e:
        raise HTTPException(409, str(e))


@jobs.handler("refit_open_set")
def _job_refit(job_id):
    from types import SimpleNamespace

    from ..config import load_profile
    from ..pipelines.openset import fit_open_set

    return dict(ok=bool(fit_open_set(load_profile("hackathon"), SimpleNamespace(force=False, only=None))))


@app.post("/api/models/{name}/rollback", tags=["models"])
def rollback(name: str, p: Principal = Depends(require("admin"))):
    from ..agents.learning import ContinuousLearningAgent

    try:
        out = ContinuousLearningAgent().rollback(name, p.name)
    except (KeyError, ValueError) as e:
        raise HTTPException(409, str(e))
    return dict(champion=out["champion"], history=out["history"][-5:])


# --------------------------------------------------------------------------------------------- training / reports
@app.get("/api/models", tags=["models"])
def models(p: Principal = Depends(require("viewer"))):
    reg = registry._read()
    out = {}
    for name, m in reg.items():
        cards = {}
        for v in m["versions"]:
            f = CKPT / name / v / "card.json"
            if f.exists():
                c = json.loads(f.read_text(encoding="utf8"))
                cards[v] = {k: c.get(k) for k in ("created", "sha256", "hardware", "data", "kind", "note", "parent")}
        out[name] = dict(champion=m["champion"], history=m["history"][-10:],
                         versions=[dict(v, card=cards.get(k)) for k, v in m["versions"].items()])
    return _clean(out)


@app.get("/api/reports", tags=["reports"])
def reports(p: Principal = Depends(require("viewer"))):
    out = []
    for f in sorted(REPORTS.rglob("*.json")):
        out.append(dict(path=str(f.relative_to(REPORTS)).replace("\\", "/"), bytes=f.stat().st_size,
                        modified=datetime.utcfromtimestamp(f.stat().st_mtime).isoformat()))
    return out


@app.get("/api/reports/{rel:path}", tags=["reports"])
def report(rel: str, p: Principal = Depends(require("viewer"))):
    r = _report(rel)
    if r is None:
        raise HTTPException(404, "report not found (has that stage been run?)")
    return _clean(r)


@app.get("/api/training", tags=["reports"])
def training(p: Principal = Depends(require("viewer"))):
    names = ["training/vision.json", "training/audio.json", "training/ecology.json", "training/fusion.json",
             "training/self_supervised.json", "training/camera_traps.json", "openset/openset.json", "calibration.json",
             "evaluation/evaluation.json", "evaluation/benchmark.json", "discovery/selection.json"]
    return _clean({n: (_report(n) is not None) for n in names} | dict(
        jobs=list_jobs(kind=None, status=None, limit=20, p=p)))


# -------------------------------------------------------------------------------------------------------- datasets
@app.get("/api/datasets", tags=["datasets"])
def datasets(p: Principal = Depends(require("viewer"))):
    def rd(f):
        return json.loads(f.read_text(encoding="utf8")) if f.exists() else None

    with db.session() as s:
        rows = s.scalars(select(db.Dataset)).all()
        ds = [dict(name=d.name, source_url=d.source_url, licence=d.licence, attribution=d.attribution,
                   redistributable=d.redistributable, version=d.version, records=d.records, status=d.status, meta=d.meta)
              for d in rows]
    if not ds:  # not yet registered in the database: the licence list from code (same source as the registry)
        from ..pipelines.discover import DATASETS

        ds = [dict(name=n, source_url=u, licence=l, attribution=a, redistributable=r, status="see acquisition log")
              for n, u, l, a, r in DATASETS]
    splits = rd(MANIFESTS / "splits.json")
    return _clean(dict(datasets=ds, acquisition_log=rd(RAW / "acquisition_log.json"),
                       inventory=rd(MANIFESTS / "raw_inventory.json"),
                       preprocessing=_report("preprocessing_report.json") or rd(MANIFESTS / "preprocessing_report.json"),
                       splits=splits))


@app.post("/api/datasets/acquire", tags=["datasets"], status_code=202)
def acquire(steps: str = Form(...), p: Principal = Depends(require("admin"))):
    from ..pipelines.acquire import ALL_STEPS

    st = [x.strip() for x in steps.split(",") if x.strip()]
    if not st or any(x not in ALL_STEPS for x in st):
        raise HTTPException(400, f"steps must be a comma list of {ALL_STEPS}")
    db.audit("acquire", user=p.name, steps=st)
    return dict(job_id=jobs.submit("acquire", dict(steps=st)))


@jobs.handler("acquire")
def _job_acquire(job_id, steps):
    from ..agents.data import AcquisitionAgent

    return AcquisitionAgent().acquire(steps)


@app.post("/api/datasets/validate", tags=["datasets"], status_code=202)
def validate(p: Principal = Depends(require("admin"))):
    return dict(job_id=jobs.submit("validate", {}))


@jobs.handler("validate")
def _job_validate(job_id):
    from ..config import load_profile
    from ..ml.datasets.validate import validate_all

    return _clean(validate_all(load_profile("hackathon"), verify_hash=False))


# ---------------------------------------------------------------------------------------------------- transparency
@app.get("/api/transparency", tags=["transparency"])
def transparency(p: Principal = Depends(require("viewer"))):
    from ..agents import AGENTS

    pol = None
    v = registry.champion("novelty")
    if v and (CKPT / "novelty" / v / "policy.json").exists():
        raw = json.loads((CKPT / "novelty" / v / "policy.json").read_text(encoding="utf8"))
        pol = {m: {k: x for k, x in d.items() if k != "novelty_ref"} for m, d in raw.items()}
    with db.session() as s:
        stats = s.execute(select(db.AgentTrace.agent, db.AgentTrace.status, func.count(), func.avg(db.AgentTrace.duration_ms))
                          .group_by(db.AgentTrace.agent, db.AgentTrace.status)).all()
    ag = {}
    for a, st, n, ms in stats:
        ag.setdefault(a, {})[st] = dict(count=n, mean_ms=ms)
    return _clean(dict(agents=[dict(a, traces=ag.get(a["key"], {})) for a in AGENTS], policy=dict(version=v, modalities=pol),
                       priority_weights=json.loads((CONFIGS / "priority.json").read_text(encoding="utf8")),
                       limitations=_limitations(), categories=CATEGORIES))


def _limitations() -> list[str]:
    f = REPO / "docs" / "limitations.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf8"))
    return []


@app.get("/api/agents", tags=["transparency"])
def agents(p: Principal = Depends(require("viewer"))):
    return transparency(p)["agents"]


@app.get("/api/audit", tags=["system"])
def audit_log(limit: int = Query(200, le=2000), p: Principal = Depends(require("admin"))):
    with db.session() as s:
        rows = s.scalars(select(db.AuditLog).order_by(db.AuditLog.at.desc()).limit(limit)).all()
        return _clean([dict(at=r.at.isoformat(), user=r.user, action=r.action, target=r.target, details=r.details, ip=r.ip)
                       for r in rows])


# ---------------------------------------------------------------------------------------------------------- export
@app.get("/api/export/observations.csv", tags=["export"])
def export_csv(decision: str | None = None, p: Principal = Depends(require("viewer"))):
    data = list_observations(decision=decision, size=500, page=1, p=p, taxon_id=None, cluster_id=None, status="done",
                             origin=None, q=None, min_lat=None, max_lat=None, min_lon=None, max_lon=None, date_from=None,
                             date_to=None, modality=None, sort="created")
    buf = io.StringIO()
    cols = ["id", "decision", "species", "common", "confidence", "novelty", "priority", "cluster_id", "lat", "lon",
            "precision", "observed_at", "habitat_zone", "origin", "review_status"]
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in data["items"]:
        w.writerow(r)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=echoes-observations.csv"})


@app.get("/api/export/observations/{obs_id}.json", tags=["export"])
def export_obs(obs_id: str, p: Principal = Depends(require("viewer"))):
    d = get_observation(obs_id, p)
    return Response(json.dumps(d, indent=1), media_type="application/json",
                    headers={"Content-Disposition": f"attachment; filename={obs_id}.json"})


# ------------------------------------------------------------------- live camera, history, alerts, species info
from .live import router as _live_router  # noqa: E402

app.include_router(_live_router)

# ------------------------------------------------------------------- Center Hub: phones as cameras
from .hub import HUB as _HUB  # noqa: E402
from .hub import router as _hub_router  # noqa: E402

app.include_router(_hub_router)


@app.on_event("shutdown")
def _close_hub():
    _HUB.close()


# Ghost Lens (PS2 bonus mission): read-only routes over data/ghost_out, no heavy models
from .ghost import router as _ghost_router  # noqa: E402

app.include_router(_ghost_router)

# ---------------------------------------------------------------------------------------------------------- frontend
if FRONTEND.exists():
    app.mount("/", Pages(directory=str(FRONTEND), html=True), name="frontend")
