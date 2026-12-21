"""Ecological intelligence training (Agent 5): presence-only species distribution models.

Data: iNaturalist research-grade occurrence points in peninsular India (every observation used as media anywhere is
removed first), a target-group background sample (same taxa groups, region and quality filter: it shares the
sampling bias of the presences, which is the standard correction for unequal observation effort), WorldClim 2.1
climate and elevation. Validation: 5-fold spatial-block cross-validation (1-degree blocks). Independent test: GBIF
eBird records of the same bird species (a different observer community and protocol).
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..config import CKPT, RAW, REPORTS
from ..ml import registry
from ..ml.ecology import EcologyModel, featurize, load_points
from ..utils.logs import log
from .scores import dump


def _media_obs_ids() -> set:
    ids = set()
    for l in open(RAW / "inat" / "observations.jsonl", encoding="utf8"):
        ids.add(json.loads(l)["obs_id"])
    return ids


def _species() -> list[int]:
    sel = json.loads((RAW / "inat" / "selection.json").read_text(encoding="utf8"))
    return list(dict.fromkeys(int(t) for t in sel["known"] + sel["unknown_val"] + sel["unknown_test"]))


def ebird_test(model: EcologyModel, points: list[dict]) -> dict:
    """AUC of each species model separating independent eBird records from target-group background points, and the
    fraction of genuine eBird records the plausibility check would flag as unusual (false flags of valid records)."""
    from sklearn.metrics import roc_auc_score

    f = RAW / "gbif" / "ebird_sample.jsonl"
    if not f.exists():
        return dict(available=False)
    recs = [json.loads(l) for l in open(f, encoding="utf8")]
    bg = [p for p in points if p["kind"] == "background"]
    rng = np.random.default_rng(0)
    bg = [bg[i] for i in rng.choice(len(bg), min(3000, len(bg)), replace=False)]
    Xb, _ = featurize(bg)
    per, flags, n_flag_total = {}, [], 0
    by = {}
    for r in recs:
        if r.get("decimalLatitude") is None or r.get("inat_taxon") not in model.models:
            continue
        by.setdefault(r["inat_taxon"], []).append(dict(lat=r["decimalLatitude"], lon=r["decimalLongitude"],
                                                        observed_on=(r.get("eventDate") or "")[:10] or None,
                                                        time_observed_at=None))
    for t, pts in by.items():
        if len(pts) < 10:
            continue
        Xp, meta = featurize(pts)
        m = model.models[t]
        sp, sb = m.predict(Xp), m.predict(Xb)
        per[int(t)] = float(roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(sb))], np.r_[sp, sb]))
        for p, mm in list(zip(pts, meta))[:40]:
            pl = model.plausibility(int(t), p["lat"], p["lon"], mm["month"], None)
            if pl.get("overall") is not None:
                flags.append(pl["overall"] < 0.1)
                n_flag_total += 1
    vals = list(per.values())
    return dict(available=True, species=len(per), mean_auc=float(np.mean(vals)) if vals else None,
                median_auc=float(np.median(vals)) if vals else None, per_species=per,
                valid_records_flagged_unusual_rate=float(np.mean(flags)) if flags else None,
                flag_rule="overall plausibility < 0.1", records_checked=n_flag_total)


def missing_data_sensitivity(model: EcologyModel, points: list[dict], species: list[int]) -> dict:
    """Spatial-holdout-free check: AUC on the training points with seasonal features or climate removed, to show how
    much the model leans on each input when it is missing at inference."""
    from sklearn.metrics import roc_auc_score

    from ..ml.ecology import SDM_FEATURES

    rng = np.random.default_rng(1)
    sub = [points[i] for i in rng.choice(len(points), min(12000, len(points)), replace=False)]
    X, _ = featurize(sub)
    taxon = np.array([p.get("query_taxon") or -1 for p in sub])
    kinds = np.array([p["kind"] for p in sub])
    groups = dict(all_inputs=[], no_season=["month_sin", "month_cos"], no_elevation=["elevation"],
                  no_climate=[f for f in SDM_FEATURES if f.startswith("bio")])
    out = {}
    for g, drop in groups.items():
        Xg = X.copy()
        for f in drop:
            Xg[:, SDM_FEATURES.index(f)] = np.nan
        aucs = []
        for s in species:
            if s not in model.models:
                continue
            pres = taxon == s
            bg = kinds == "background"
            if pres.sum() < 10:
                continue
            idx = pres | bg
            aucs.append(roc_auc_score(pres[idx], model.models[s].predict(Xg[idx])))
        out[g] = float(np.mean(aucs)) if aucs else None
    out["note"] = "in-sample discrimination with inputs removed (NaN); measures reliance, not generalisation"
    return out


def train_ecology(profile, args):
    import joblib

    t0 = time.time()
    version = time.strftime("v%Y%m%d-%H%M%S")
    points, stats = load_points(_media_obs_ids())
    log(f"ecology: {stats}")
    model = EcologyModel()
    fit = model.fit(points, _species(), log=log)
    eb = ebird_test(model, points)
    log(f"ecology eBird independent test: mean AUC {eb.get('mean_auc')}")
    sens = missing_data_sensitivity(model, points, list(model.models))
    d = CKPT / "ecology" / version
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, d / "model.joblib")
    metrics = dict(mean_spatial_block_auc=fit["mean_spatial_block_auc"], median_spatial_block_auc=fit["median_spatial_block_auc"],
                   ebird_mean_auc=eb.get("mean_auc"), ebird_false_flag_rate=eb.get("valid_records_flagged_unusual_rate"),
                   species_models=fit["species_models"])
    card = dict(name="ecology", version=version, task="presence-only species distribution (relative suitability)",
                method="LightGBM presence vs target-group background per species; spatial-block CV",
                data=stats, metrics=metrics, limitations=[
                    "presence-only: outputs are relative suitability percentiles, not occurrence probabilities",
                    "WorldClim 10-arc-minute climate and 2.5-arc-minute elevation are coarse for steep Western Ghats terrain",
                    "habitat zone is derived from elevation and rainfall, not an observed land-cover map",
                    "sampling effort is uneven; target-group background reduces but does not remove this bias"])
    (d / "card.json").write_text(json.dumps(card, indent=1), encoding="utf8")
    registry.register("ecology", version, metrics, card, promote=True, note="train-ecology")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "training").mkdir(parents=True, exist_ok=True)
    dump(dict(version=version, seconds=round(time.time() - t0), points=stats, fit=fit, ebird=eb,
              missing_data=sens), REPORTS / "training" / "ecology.json")
    return True


_eco_cache: dict = {}


def load_ecology():
    import joblib

    from ..ml.audio.perch import ModelUnavailable

    v = registry.champion("ecology")
    if not v:
        raise ModelUnavailable("no ecology model is registered; run `make train-ecology`")
    if v not in _eco_cache:
        _eco_cache.clear()
        _eco_cache[v] = joblib.load(CKPT / "ecology" / v / "model.joblib")
    return _eco_cache[v], v
