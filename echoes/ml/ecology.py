"""Ecological intelligence: presence-only species distribution models with target-group background, spatial-block
validation, an independent eBird test, and plausibility scores for range, habitat, elevation, season and hour.

Presence-only data are never treated as presence-absence: outputs are *relative* suitability and are reported as
percentiles of the species' own records, not as probabilities of occurrence.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np

from ..config import RAW
from .datasets import environment as env

SDM_FEATURES = ["elevation", "bio1_mean_temp", "bio4_temp_seasonality", "bio5_max_temp_warmest", "bio6_min_temp_coldest",
                "bio12_annual_precip", "bio15_precip_seasonality", "bio16_precip_wettest_q", "bio17_precip_driest_q",
                "month_sin", "month_cos"]


def haversine_km(lat1, lon1, lat2, lon2):
    r = np.pi / 180
    a = np.sin((lat2 - lat1) * r / 2) ** 2 + np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def load_points(exclude_obs: set) -> tuple[list[dict], dict]:
    """Occurrence and background points, minus every observation used as media anywhere (no leakage)."""
    rows, dropped = [], 0
    for l in open(RAW / "occurrences" / "inat_occurrences.jsonl", encoding="utf8"):
        r = json.loads(l)
        if r["obs_id"] in exclude_obs:
            dropped += 1
            continue
        rows.append(r)
    # spatial thinning: one point per species per 0.05 degree cell (reduces clustered sampling effort)
    seen, thin = set(), []
    for r in rows:
        key = (r["kind"], r.get("query_taxon") or r.get("taxon_id"), round(r["lat"] / 0.05), round(r["lon"] / 0.05))
        if key in seen:
            continue
        seen.add(key)
        thin.append(r)
    return thin, dict(raw=len(rows) + dropped, excluded_media_observations=dropped, after_thinning=len(thin))


def featurize(points: list[dict]) -> tuple[np.ndarray, list]:
    X, meta = [], []
    for r in points:
        t = env.parse_time(r.get("observed_on"), r.get("time_observed_at"))
        c = env.covariates(r["lat"], r["lon"], t["month"], t["hour"], online=False)
        X.append([c[f] if c[f] is not None else np.nan for f in SDM_FEATURES])
        meta.append(dict(lat=r["lat"], lon=r["lon"], month=t["month"], hour=t["hour"], elevation=c["elevation"]))
    return np.array(X, dtype=np.float32), meta


class EcologyModel:
    """One LightGBM presence-vs-background model per species plus empirical range, elevation, season, hour profiles."""

    def __init__(self):
        self.models, self.profiles, self.cv = {}, {}, {}
        self.effort_month = None
        self.effort_hour = None

    # ---- training ---------------------------------------------------------------------------------------------
    def fit(self, points: list[dict], species: list[int], log=print, seed: int = 0) -> dict:
        import lightgbm as lgb
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import GroupKFold

        X, meta = featurize(points)
        kinds = np.array([p["kind"] for p in points])
        taxon = np.array([p.get("query_taxon") or -1 for p in points])
        lat = np.array([m["lat"] for m in meta])
        lon = np.array([m["lon"] for m in meta])
        blocks = (np.floor(lat) * 1000 + np.floor(lon)).astype(int)
        months = np.array([m["month"] or 0 for m in meta])
        hours = np.array([m["hour"] if m["hour"] is not None else -1 for m in meta], dtype=float)
        # observation effort across all points (target group) for bias-corrected season and hour profiles
        self.effort_month = (np.bincount(months[months > 0], minlength=13)[1:] + 1) / (np.sum(months > 0) + 12)
        hv = hours[hours >= 0].astype(int)
        self.effort_hour = (np.bincount(hv, minlength=24) + 1) / (len(hv) + 24)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=10, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=seed,
                      num_threads=int(__import__("os").environ.get("ECHOES_LGB_THREADS", "3")))
        summary = {}
        for s in species:
            pres = taxon == s
            if pres.sum() < 15:
                continue
            bg = (kinds == "background") | ((kinds == "presence") & (taxon != s))
            idx = np.where(pres | bg)[0]
            y = pres[idx].astype(int)
            w = np.where(y == 1, 1.0, pres.sum() / max(1, bg.sum()))  # balance presence and background weight
            aucs = []
            gkf = GroupKFold(n_splits=5)
            for tr, te in gkf.split(idx, y, blocks[idx]):
                if y[te].sum() < 3 or y[te].sum() == len(te):
                    continue
                m = lgb.train(params, lgb.Dataset(X[idx][tr], y[tr], weight=w[tr]), num_boost_round=150)
                aucs.append(roc_auc_score(y[te], m.predict(X[idx][te])))
            model = lgb.train(params, lgb.Dataset(X[idx], y, weight=w), num_boost_round=150)
            self.models[int(s)] = model
            ps = model.predict(X[pres])
            sm = months[pres]
            sh = hours[pres]
            el = np.array([m["elevation"] for m, p in zip(meta, pres) if p and m["elevation"] is not None], float)
            mc = (np.bincount(sm[sm > 0], minlength=13)[1:] + 0.5) / (np.sum(sm > 0) + 6)
            hc = (np.bincount(sh[sh >= 0].astype(int), minlength=24) + 0.5) / (np.sum(sh >= 0) + 12)
            self.profiles[int(s)] = dict(
                n=int(pres.sum()), suitability_ref=np.sort(ps).tolist(),
                lat=lat[pres].tolist(), lon=lon[pres].tolist(),
                elev_q=[float(np.percentile(el, q)) for q in (1, 2.5, 50, 97.5, 99)] if len(el) >= 5 else None,
                month_ratio=(mc / self.effort_month).tolist(), hour_ratio=(hc / self.effort_hour).tolist(),
                n_month=int(np.sum(sm > 0)), n_hour=int(np.sum(sh >= 0)),
                nn_km_ref=self._nn_ref(lat[pres], lon[pres]))
            self.cv[int(s)] = dict(spatial_block_auc=float(np.mean(aucs)) if aucs else None, folds=len(aucs),
                                   presences=int(pres.sum()), background=int(bg.sum()))
            summary[int(s)] = self.cv[int(s)]
        vals = [v["spatial_block_auc"] for v in self.cv.values() if v["spatial_block_auc"] is not None]
        log(f"ecology: {len(self.models)} species models, mean spatial-block AUC {np.mean(vals):.3f}")
        return dict(species_models=len(self.models), mean_spatial_block_auc=float(np.mean(vals)) if vals else None,
                    median_spatial_block_auc=float(np.median(vals)) if vals else None, per_species=summary,
                    features=SDM_FEATURES, points=len(points))

    @staticmethod
    def _nn_ref(lat, lon, cap: int = 400) -> list:
        """Leave-one-out nearest-neighbour distances among the species' own records (its usual spacing)."""
        n = len(lat)
        if n < 3:
            return []
        idx = np.random.default_rng(0).choice(n, min(n, cap), replace=False)
        out = []
        for i in idx:
            d = haversine_km(lat[i], lon[i], lat, lon)
            d[i] = np.inf
            out.append(float(d.min()))
        return sorted(out)

    # ---- inference ------------------------------------------------------------------------------------------------
    def _features(self, lat, lon, month, hour, elevation=None):
        c = env.covariates(lat, lon, month, hour, online=True)
        if elevation is not None:
            c["elevation"] = elevation
        return np.array([[c[f] if c[f] is not None else np.nan for f in SDM_FEATURES]], np.float32), c

    def suitability(self, species: list[int], lat, lon, month=None, hour=None) -> dict:
        if lat is None or lon is None:
            return {}
        X, _ = self._features(lat, lon, month, hour)
        return {s: float(self.models[s].predict(X)[0]) for s in species if s in self.models}

    def plausibility(self, s: int, lat, lon, month=None, hour=None, elevation=None) -> dict:
        """Separate, measured components. A low value flags an unusual record; it never rejects the identification."""
        out = dict(species=s, available=False)
        if s not in self.models or lat is None or lon is None:
            out["reason"] = "no location" if lat is None else "no ecological model for this species"
            return out
        X, c = self._features(lat, lon, month, hour, elevation)
        prof = self.profiles[s]
        suit = float(self.models[s].predict(X)[0])
        ref = prof["suitability_ref"]
        pct = float(np.searchsorted(ref, suit) / max(1, len(ref)))
        d = haversine_km(lat, lon, np.array(prof["lat"]), np.array(prof["lon"]))
        nn = float(d.min())
        nn_ref = prof["nn_km_ref"]
        geo_pct = float(1 - np.searchsorted(nn_ref, nn) / max(1, len(nn_ref))) if nn_ref else None
        el = c.get("elevation")
        eq = prof["elev_q"]
        el_ok = None
        if el is not None and eq:
            el_ok = 1.0 if eq[1] <= el <= eq[3] else 0.5 if eq[0] <= el <= eq[4] else 0.0
        season_ratio = prof["month_ratio"][month - 1] if month else None
        hour_ratio = prof["hour_ratio"][int(hour) % 24] if hour is not None and prof["n_hour"] >= 20 else None
        contrib = self.models[s].predict(X, pred_contrib=True)[0]
        shap = sorted(({"feature": f, "value": None if np.isnan(X[0, i]) else float(X[0, i]), "contribution": float(contrib[i])}
                       for i, f in enumerate(SDM_FEATURES)), key=lambda r: -abs(r["contribution"]))
        comps = [v for v in (pct, geo_pct, el_ok, None if season_ratio is None else min(1.0, season_ratio),
                             None if hour_ratio is None else min(1.0, hour_ratio)) if v is not None]
        overall = float(np.exp(np.mean(np.log(np.clip(comps, 0.02, 1))))) if comps else None
        out.update(available=True, habitat_suitability_percentile=pct, raw_suitability=suit,
                   nearest_record_km=round(nn, 1), geographic_percentile=geo_pct, elevation=el,
                   elevation_range_95=[eq[1], eq[3]] if eq else None, elevation_compatible=el_ok,
                   season_ratio=season_ratio, hour_ratio=hour_ratio, overall=overall,
                   range_anomaly=bool(geo_pct is not None and geo_pct < 0.02 and nn > 50),
                   shap=shap[:6], habitat_zone=c.get("habitat_zone"), season=c.get("season"),
                   evidence_type="model-derived from presence-only occurrence records (relative suitability)")
        return out

    def candidates(self, lat, lon, month=None, hour=None, top: int = 8) -> list[dict]:
        """Ecology-only suggestion list (habitat-based candidates, never a detection)."""
        suit = self.suitability(list(self.models), lat, lon, month, hour)
        res = []
        for s, v in suit.items():
            ref = self.profiles[s]["suitability_ref"]
            res.append(dict(species=s, suitability_percentile=float(np.searchsorted(ref, v) / max(1, len(ref)))))
        return sorted(res, key=lambda r: -r["suitability_percentile"])[:top]

    def prior(self, species: list[int], lat, lon, month=None, hour=None) -> np.ndarray | None:
        """Relative prior over a label space from habitat suitability percentiles (None without location)."""
        if lat is None or lon is None:
            return None
        X, _ = self._features(lat, lon, month, hour)
        out = np.ones(len(species))
        for i, s in enumerate(species):
            if s in self.models:
                ref = self.profiles[s]["suitability_ref"]
                v = float(self.models[s].predict(X)[0])
                out[i] = 0.05 + np.searchsorted(ref, v) / max(1, len(ref))
        return out / out.sum()
