"""API for the Ghost Lens tab (PS2 bonus mission "The Ghost Population").

Read-only routes over the files `python -m echoes.ghost.run` writes to data/ghost_out (override the folder with
ECHOES_GHOST_OUT). Nothing here loads the heavy ECHOES models. /api/ghost/plan?budget=N re-plans the field checks
live with the exact optimiser. /api/ghost/predict and /predict-files answer NEW sites with the trained model in
model.json; what is sent is used for the answer and never stored.
"""
from __future__ import annotations

import gzip
import io
import json
import math
import os
import threading
import zipfile
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel, Field

from ..ghost import contracts as C
from .security import Principal, require

router = APIRouter(prefix="/api/ghost", tags=["ghost"])
_cache: dict[str, tuple[float, object]] = {}
_lock = threading.Lock()
RUN_HINT = "No Ghost Lens results yet. Run: python -m echoes.ghost.run"


def out_dir() -> Path:
    return Path(os.environ.get("ECHOES_GHOST_OUT", str(C.OUT_DIR)))


def _load(name: str):
    p = out_dir() / name
    if not p.exists():
        raise HTTPException(404, RUN_HINT)
    m = p.stat().st_mtime
    with _lock:
        hit = _cache.get(str(p))
        if hit and hit[0] == m:
            return hit[1]
    obj = json.loads(p.read_text(encoding="utf8")) if name.endswith(".json") else pd.read_csv(p, dtype={"top_history": str})
    with _lock:
        _cache[str(p)] = (m, obj)
    return obj


def _records(df: pd.DataFrame) -> list[dict]:
    rows = df.to_dict(orient="records")
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float) and math.isnan(v):
                r[k] = None
    return rows


def _filter(df: pd.DataFrame, **eq) -> pd.DataFrame:
    for col, val in eq.items():
        if val:
            df = df[df[col].astype(str).str.upper() == str(val).strip().upper()]
    return df


@router.get("/status")
def status(p: Principal = Depends(require("viewer"))):
    d = out_dir()
    files = {n: (d / n).exists() for n in C.OUTPUT_FILES if n != "model.json"}  # only the "Try new data" box needs that one
    run = json.loads((d / "run_log.json").read_text(encoding="utf8")) if files.get("run_log.json") else None
    return {"ready": all(files.values()), "files": files, "run": run, "out_dir": str(d), "hint": None if all(files.values()) else RUN_HINT}


@router.get("/summary")
def summary(p: Principal = Depends(require("viewer"))):
    return _load("report.json")


@router.get("/quality")
def quality(p: Principal = Depends(require("viewer"))):
    return _load("data_quality.json")


@router.get("/twins")
def twins(p: Principal = Depends(require("viewer"))):
    return _load("twins.json")


@router.get("/metrics")
def metrics(p: Principal = Depends(require("viewer"))):
    m = dict(_load("metrics.json"))
    m["detection"] = _load("detection_report.json") if (out_dir() / "detection_report.json").exists() else None
    m["planner_backtest"] = _load("planner_backtest.json") if (out_dir() / "planner_backtest.json").exists() else None
    return m


@router.get("/autopsy")
def autopsy(region: str | None = None, species_id: str | None = None, p: Principal = Depends(require("viewer"))):
    return _records(_filter(_load("autopsy.csv"), region=region, species_id=species_id))


@router.get("/calls")
def trend_calls(region: str | None = None, species_id: str | None = None, call: str | None = None,
                split: str | None = None, site_id: str | None = None, p: Principal = Depends(require("viewer"))):
    return _records(_filter(_load("trend_calls.csv"), region=region, species_id=species_id, call=call, split=split,
                            site_id=site_id))


@router.get("/posterior")
def posterior(site_id: str | None = None, species_id: str | None = None, p: Principal = Depends(require("viewer"))):
    if not site_id and not species_id:
        raise HTTPException(400, "give site_id and/or species_id (the full table has 4,800 rows)")
    return _records(_filter(_load("posterior.csv"), site_id=site_id, species_id=species_id))


@router.get("/histories")
def histories(site_id: str | None = None, species_id: str | None = None, p: Principal = Depends(require("viewer"))):
    if not site_id and not species_id:
        raise HTTPException(400, "give site_id and/or species_id (the full table has 1,200 rows)")
    return _records(_filter(_load("histories.csv"), site_id=site_id, species_id=species_id))


@router.get("/site/{site_id}")
def site(site_id: str, p: Principal = Depends(require("viewer"))):
    """Everything the site drawer shows: metadata, the 16 stories and the call for each species, visit counts."""
    sid = site_id.strip().upper()
    sw = _filter(_load("site_wave.csv"), site_id=sid)
    if sw.empty:
        raise HTTPException(404, f"unknown site {sid}")
    hist = _filter(_load("histories.csv"), site_id=sid)
    calls = _filter(_load("trend_calls.csv"), site_id=sid).set_index("species_id")
    post = _filter(_load("posterior.csv"), site_id=sid)
    is_cal = sw.iloc[0]["split"] == "CAL"
    if is_cal:  # the honest check: the held-out answer (this site's fold never saw its truth) beside the truth itself
        cv = _filter(_load("cv_histories.csv"), site_id=sid).set_index("species_id")
        tr = _filter(_load("truth_cal.csv"), site_id=sid).sort_values("wave")
        truth = tr.groupby("species_id")["occupied"].apply(lambda x: "".join(str(int(v)) for v in x)).to_dict()
    species = []
    for r in hist.itertuples():
        po = post[post["species_id"] == r.species_id].sort_values("wave")
        check = None
        if is_cal and r.species_id in cv.index:
            c = cv.loc[r.species_id]
            t = truth.get(r.species_id, "")
            check = {"p_loss": float(c["p_loss"]), "p_gain": float(c["p_gain"]), "top_history": str(c["top_history"]).zfill(4),
                     "truth": t, "true_loss": t[:2] != "00" and t[2:] == "00", "true_gain": t[:2] == "00" and t[2:] != "00"}
        species.append({
            "species_id": r.species_id, "call": calls.loc[r.species_id, "call"], "reason": calls.loc[r.species_id, "reason"],
            "naive_pattern": calls.loc[r.species_id, "naive_pattern"],
            "p_loss": r.p_loss, "p_loss_lo": r.p_loss_lo, "p_loss_hi": r.p_loss_hi, "p_gain": r.p_gain,
            "top_history": str(r.top_history).zfill(4), "top_history_p": r.top_history_p,
            "stories": [float(x) for x in str(r.stories).split(";")],
            "waves": _records(po[["wave", "p_occ", "p_lo", "p_hi", "naive_detected", "usable_visits", "off_visits", "f2_visits"]]),
            "held_out": check,
        })
    first = sw.iloc[0]
    plan = _load("audit_plan.json")
    return {"site_id": sid, "region": first["region"], "split": first["split"], "audit_cost": int(first["audit_cost"]),
            "elevation_m": float(first["elevation_m"]), "habitat": _records(sw[["wave", "canopy_fraction", "fragmentation",
                                                                                  "disturbance_index", "water_availability"]]),
            "in_plan": sid in {s["site_id"] for s in plan.get("sites", [])}, "species": species}


@router.get("/plan")
def plan(budget: int | None = Query(None, ge=1, le=200), p: Principal = Depends(require("viewer"))):
    base = _load("audit_plan.json")
    if budget is None or budget == base.get("budget"):
        return base
    from ..ghost import planner  # light: pandas and numpy only

    rep = _load("report.json")
    species = pd.DataFrame(rep["species"])
    res = planner.plan_audit(_load("histories.csv"), _load("site_wave.csv"), species, budget=budget)
    if not res["feasible"]:
        res["message"] = f"{budget} units cannot cover {C.MIN_SITES_PER_REGION} sites in every region; the minimum is {res['min_budget_needed']}"
    return res


HABITAT = ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability")
LANDSCAPE_FILES = ("site_wave.csv", "trend_calls.csv", "histories.csv", "posterior.csv", "truth_cal.csv", "audit_plan.json",
                   "report.json")
LANDSCAPE_NOTE = "Illustrated landscape. Elevation and habitat come from the dataset; positions do not."
_landscape: dict[str, tuple[tuple, bytes, bytes]] = {}


def _num(v, d: int = 4):
    v = float(v)
    return None if math.isnan(v) else round(v, d)


def build_landscape() -> dict:
    """The 120 sites with habitat, labels and estimates per wave, only from the existing Ghost Lens files (no modelling).
    The dataset gives no coordinates, so there are none here either."""
    waves = list(C.WAVES)
    sw = _load("site_wave.csv")
    hist = _load("histories.csv").set_index(["site_id", "species_id"])
    calls = _load("trend_calls.csv")
    post = _load("posterior.csv").sort_values(["site_id", "species_id", "wave"])
    rep, plan = _load("report.json"), _load("audit_plan.json")
    truth = {k: "".join(str(int(v)) for v in g["occupied"]) for k, g in
             _load("truth_cal.csv").sort_values("wave").groupby(["site_id", "species_id"])}
    planned = {s["site_id"]: dict(order=i + 1, cost=s["cost"], value=_num(s["value"], 2), top_species=s["top_species"])
               for i, s in enumerate(plan.get("sites", []))}
    by_pair = {k: g for k, g in post.groupby(["site_id", "species_id"])}
    by_site = {k: g for k, g in calls.sort_values("species_id").groupby("site_id")}
    sites = []
    for sid, g in sw.sort_values(["site_id", "wave"]).groupby("site_id"):
        g = g.set_index("wave").reindex(waves)
        first, species = g.iloc[0], []
        for r in by_site[sid].itertuples():
            w = by_pair[(sid, r.species_id)].set_index("wave").reindex(waves)
            hh = hist.loc[(sid, r.species_id)]
            species.append(dict(
                species_id=r.species_id, call=r.call, naive_pattern=r.naive_pattern, reason=r.reason,
                p_loss=_num(r.p_loss), p_loss_lo=_num(hh["p_loss_lo"]), p_loss_hi=_num(hh["p_loss_hi"]), p_gain=_num(r.p_gain),
                seen=[int(v) for v in w["naive_detected"]], p=[_num(v) for v in w["p_occ"]], lo=[_num(v) for v in w["p_lo"]],
                hi=[_num(v) for v in w["p_hi"]], usable=[int(v) for v in w["usable_visits"]], off=[int(v) for v in w["off_visits"]],
                f2=[int(v) for v in w["f2_visits"]], truth=truth.get((sid, r.species_id))))
        sites.append(dict(site_id=sid, region=first["region"], split=first["split"], elevation_m=_num(first["elevation_m"], 1),
                          audit_cost=int(first["audit_cost"]), in_plan=sid in planned, plan=planned.get(sid),
                          habitat={k: [_num(v) for v in g[k]] for k in HABITAT}, species=species))
    return dict(note=LANDSCAPE_NOTE, waves=waves, regions=rep["regions"], species=rep["species"], headline=rep["headline"],
                priority=rep["priority"], plan=dict(budget=plan.get("budget"), spent=plan.get("spent"), sites=len(planned)),
                pairs=sum(len(s["species"]) for s in sites), sites=sites)


@router.get("/landscape")
def landscape(request: Request, p: Principal = Depends(require("viewer"))):
    """Everything the 3D Ghost Landscape shows, in one compressed response. Rebuilt only when a source file changes."""
    d = out_dir()
    for n in LANDSCAPE_FILES:
        _load(n)  # 404 with the hint when the pipeline has not run
    stamp = tuple((d / n).stat().st_mtime_ns for n in LANDSCAPE_FILES)
    with _lock:
        hit = _landscape.get(str(d))
    if not hit or hit[0] != stamp:
        raw = json.dumps(build_landscape(), separators=(",", ":"), allow_nan=False).encode("utf8")
        hit = (stamp, raw, gzip.compress(raw, 6))
        with _lock:
            _landscape[str(d)] = hit
    zipped = "gzip" in request.headers.get("accept-encoding", "").lower()
    headers = {"Vary": "Accept-Encoding", "Cache-Control": "no-cache"}
    if zipped:
        headers["Content-Encoding"] = "gzip"
    return Response(hit[2] if zipped else hit[1], media_type="application/json", headers=headers)

# ------------------------------------------------------------------------------------------ new sites, the trained model
MODEL_HINT = "The trained Ghost Lens model is not saved yet. Run: python -m echoes.ghost.model"
MAX_UPLOAD = 40 * 1024 * 1024  # all files together, unzipped (the whole 120-site mission set is about 5 MB)
MAX_SITES = 300
EXAMPLE_SITES = ("SITE-063", "SITE-073")  # two BLIND mission sites, only to show the file format
_model: dict[str, tuple[float, object]] = {}
_files_busy = threading.Lock()


def ghost_model():
    from ..ghost.model import GhostModel

    p = out_dir() / "model.json"
    if not p.exists():
        raise HTTPException(404, MODEL_HINT)
    m = p.stat().st_mtime
    with _lock:
        hit = _model.get(str(p))
    if not hit or hit[0] != m:
        hit = (m, GhostModel.load(p))
        with _lock:
            _model[str(p)] = hit
    return hit[1]


Unit = Field(default=None, ge=0, le=1, allow_inf_nan=False)


class RoundIn(BaseModel):
    """One survey round: 12 marks (6 sound visits, then 6 camera visits; 1 reported, 0 nothing reported, x recorder off)."""

    visits: str = Field(pattern=r"^[01x]{12}$")
    firmware: Literal["F1", "F2"] = "F1"
    noise: float | None = Unit
    obstruction: float | None = Unit
    rain: float | None = Unit
    canopy: float | None = Unit
    fragmentation: float | None = Unit
    disturbance: float | None = Unit
    water: float | None = Unit


class SiteIn(BaseModel):
    species_id: str = Field(max_length=12)
    region: Literal["CENTRAL", "NORTH", "SOUTH"]
    elevation_m: float | None = Field(default=None, ge=0, le=9000, allow_inf_nan=False)
    rounds: list[RoundIn] = Field(min_length=4, max_length=4)


def _answers(model, visits: pd.DataFrame, site_wave: pd.DataFrame) -> list[dict]:
    post, hist, lab = model.predict(visits, site_wave)
    h = hist.set_index(["site_id", "species_id"])
    waves = {k: g for k, g in post.sort_values("wave").groupby(["site_id", "species_id"])}
    out = []
    for r in lab.itertuples():
        x, w = h.loc[(r.site_id, r.species_id)], waves[(r.site_id, r.species_id)]
        out.append(dict(
            site_id=r.site_id, region=r.region, species_id=r.species_id, call=r.call, reason=r.reason, naive_pattern=r.naive_pattern,
            p_loss=_num(r.p_loss), p_loss_lo=_num(x["p_loss_lo"]), p_loss_hi=_num(x["p_loss_hi"]),
            p_gain=_num(r.p_gain), p_gain_lo=_num(x["p_gain_lo"]), p_gain_hi=_num(x["p_gain_hi"]),
            waves=[dict(wave=v.wave, p_occ=_num(v.p_occ), p_lo=_num(v.p_lo), p_hi=_num(v.p_hi), seen=int(v.naive_detected),
                        usable=int(v.usable_visits), off=int(v.off_visits), f2=int(v.f2_visits)) for v in w.itertuples()]))
    return out


@router.get("/model")
def model_info(p: Principal = Depends(require("viewer"))):
    from ..ghost.model import VISIT_PLAN

    m = ghost_model()
    quality = None
    if (out_dir() / "metrics.json").exists():
        q = _load("metrics.json")["occupancy"]
        quality = dict(right=q["model"]["accuracy"], right_by_counting=q["naive"]["accuracy"])
    return dict(m.info, species=m.data["species"], typical=m.typical, ranges=m.ranges, quality=quality,
                visit_plan=[dict(modality=a, time_of_day=b) for a, b in VISIT_PLAN], example_sites=EXAMPLE_SITES)


@router.post("/predict")
def predict(site: SiteIn, p: Principal = Depends(require("viewer"))):
    """A fresh answer for one species at one new site, calculated now by the trained model. Nothing is stored."""
    m = ghost_model()
    sid = site.species_id.strip().upper()
    if sid not in set(m.species["species_id"]):
        raise HTTPException(422, f"The model never learned {sid}. It knows {m.species['species_id'].min()} to {m.species['species_id'].max()}.")
    if all(set(r.visits) == {"x"} for r in site.rounds):
        raise HTTPException(422, "Every recorder is off, so there is nothing to go on. Switch at least one visit on.")
    visits, site_wave = m.tables_from_form(sid, site.region, [r.model_dump() for r in site.rounds], site.elevation_m)
    return dict(_answers(m, visits, site_wave)[0], warnings=m.outside(visits, site_wave), refits=m.info["refits"])


def _read_uploads(files: list[UploadFile]) -> dict[str, pd.DataFrame]:
    """The four CSVs, given one by one or together in a .zip. Other files are ignored."""
    from ..ghost.clean import NEW_FILES

    left, texts = MAX_UPLOAD, {}

    def short(name: str) -> str:
        return name.replace("\\", "/").rsplit("/", 1)[-1].lower()

    def read(fh) -> bytes:  # never more than what is left of the limit, whatever a file says about its own size
        data = fh.read(left + 1)
        if len(data) > left:
            raise HTTPException(413, f"These files are larger than {MAX_UPLOAD // 2 ** 20} MB together.")
        return data

    def take(name: str, fh):
        nonlocal left
        texts[short(name)] = data = read(fh)
        left -= len(data)

    for f in files:
        if (f.filename or "").lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(read(f.file))) as z:
                    for n in z.namelist():
                        if short(n) in NEW_FILES and short(n) not in texts:
                            with z.open(n) as fh:
                                take(n, fh)
            except (zipfile.BadZipFile, RuntimeError, NotImplementedError):
                raise HTTPException(422, f"{f.filename} is not a readable .zip file.") from None
        elif short(f.filename or "") in NEW_FILES:
            take(f.filename, f.file)
    out = {}
    for name, data in texts.items():
        try:
            out[name] = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except (ValueError, UnicodeDecodeError) as e:
            raise HTTPException(422, f"{name} is not a readable CSV file ({type(e).__name__}).") from None
    return out


@router.post("/predict-files")
def predict_files(files: list[UploadFile] = File(...), p: Principal = Depends(require("researcher"))):
    """Fresh answers for every species at every site in the uploaded files (same layout as the mission files, any number
    of sites, no answers needed). Nothing is stored."""
    m = ghost_model()
    raw = _read_uploads(files)
    with _files_busy:  # one at a time: a full survey takes a few seconds of the whole processor
        try:
            if "sites.csv" in raw and len(raw["sites.csv"]) > MAX_SITES:
                raise ValueError(f"At most {MAX_SITES} sites at a time; sites.csv has {len(raw['sites.csv'])}.")
            visits, site_wave, fixes, warnings = m.tables_from_files(raw)
            rows = _answers(m, visits, site_wave)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
    counts = {c: sum(r["call"] == c for r in rows) for c in C.CALLS}
    order = {c: i for i, c in enumerate(("GENUINE_LOSS", "GHOST_DECLINE", "GHOST_INCREASE", "GENUINE_GAIN", "UNCERTAIN", "STABLE"))}
    rows.sort(key=lambda r: (order[r["call"]], -r["p_loss"], r["site_id"], r["species_id"]))
    return dict(sites=len({r["site_id"] for r in rows}), pairs=len(rows), counts=counts, rows=rows, warnings=warnings,
                visits=int(visits["survey_id"].nunique()), fixes=sum(f["count"] for f in fixes if f["rule"] != "missing_marker"), refits=m.info["refits"])


@router.get("/example-files")
def example_files(p: Principal = Depends(require("viewer"))):
    """The four files for two mission sites, as a .zip, to show the layout that /predict-files reads."""
    v, sw = _load("visits.csv"), _load("site_wave.csv")
    v, sw = v[v["site_id"].isin(EXAMPLE_SITES)], sw[sw["site_id"].isin(EXAMPLE_SITES)]
    tables = {
        "sites.csv": sw[sw["wave"] == "W0"][["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation"]],
        "surveys.csv": v.drop_duplicates("survey_id")[["survey_id", "site_id", "wave", "replicate", "modality", "scheduled_minutes",
                                                       "active_minutes", "noise_index", "obstruction_index", "rain_index", "firmware",
                                                       "time_of_day"]],
        "detector_outputs.csv": v[["survey_id", "species_id", "detected"]].rename(columns={"detected": "reported_detection"}),
        "habitat_by_wave.csv": sw[["site_id", "wave", *HABITAT]]}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in tables.items():
            z.writestr(name, df.to_csv(index=False, lineterminator="\r\n"))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="ghost-lens-example.zip"'})
