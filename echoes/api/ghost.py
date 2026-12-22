"""API for the Ghost Lens tab (PS2 bonus mission "The Ghost Population").

Read-only routes over the files `python -m echoes.ghost.run` writes to data/ghost_out (override the folder with
ECHOES_GHOST_OUT). Nothing here loads the heavy ECHOES models. /api/ghost/plan?budget=N re-plans the field checks
live with the exact optimiser.
"""
from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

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
    files = {n: (d / n).exists() for n in C.OUTPUT_FILES}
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
