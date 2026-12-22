"""Detection model: how recorders see species, learned only from CAL sites (where the truth is known).

Model A  P(detected | species present)  - trained on usable CAL visits where the species was there
Model B  P(detected | species absent)   - the false-alarm rate, trained on usable CAL visits where it was not

Both are L2-regularised logistic regressions on visit conditions: species, audio or camera, firmware F1/F2 (and
its interaction with modality and species), time of day by guild, minutes recorded, noise, obstruction, rain and
canopy. Visits whose recorder was off get probability 0 in both models, so they never count as evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from . import contracts as C

EPS = 1e-4


class Design:
    """Turns visit rows into a numeric feature matrix (same columns at fit and predict time)."""

    def __init__(self, species: pd.DataFrame, site_wave: pd.DataFrame):
        self.species_ids = sorted(species["species_id"])
        self.guild = species.set_index("species_id")["guild"].to_dict()
        self.guilds = sorted(set(self.guild.values()))
        sp = species.set_index("species_id")
        self.suit = {"audio": sp["audio_suitability"].to_dict(), "camera": sp["camera_suitability"].to_dict()}
        self.canopy = site_wave.set_index(["site_id", "wave"])["canopy_fraction"]
        self.columns: list[str] | None = None
        self.mean = None
        self.std = None

    def raw(self, v: pd.DataFrame) -> pd.DataFrame:
        cam = (v["modality"] == "camera").astype(float).to_numpy()
        f2 = (v["firmware"] == "F2").astype(float).to_numpy()
        X = {"camera": cam, "f2": f2, "f2_camera": f2 * cam}
        sp = v["species_id"].to_numpy()
        for s in self.species_ids:
            is_s = (sp == s).astype(float)
            X[f"sp_{s}"] = is_s
            X[f"sp_{s}_camera"] = is_s * cam
            X[f"sp_{s}_f2"] = is_s * f2
        g = v["species_id"].map(self.guild).to_numpy()
        tod = v["time_of_day"].to_numpy()
        for gu in self.guilds:
            for t in ("day", "night"):
                X[f"{gu}_{t}"] = ((g == gu) & (tod == t)).astype(float)
        mins = v["active_minutes"].clip(lower=0).to_numpy(dtype=float)
        X["log_minutes"] = np.log1p(mins)
        X["effort_frac"] = v["effort_frac"].clip(0, 1).to_numpy(dtype=float)
        aud = 1 - cam
        for c in ("noise_index", "obstruction_index", "rain_index"):
            X[c] = v[c].to_numpy(dtype=float)
        X["noise_audio"] = X["noise_index"] * aud
        X["obstruction_camera"] = X["obstruction_index"] * cam
        X["rain_audio"] = X["rain_index"] * aud
        idx = pd.MultiIndex.from_arrays([v["site_id"], v["wave"]])
        X["canopy"] = self.canopy.reindex(idx).to_numpy(dtype=float)
        X["suitability"] = np.where(cam == 1, v["species_id"].map(self.suit["camera"]), v["species_id"].map(self.suit["audio"]))
        return pd.DataFrame(X, index=v.index)

    def fit_transform(self, v: pd.DataFrame) -> np.ndarray:
        R = self.raw(v)
        self.columns = list(R.columns)
        self.mean = R.mean()
        self.std = R.std().replace(0, 1)
        return ((R - self.mean) / self.std).to_numpy()

    def transform(self, v: pd.DataFrame) -> np.ndarray:
        R = self.raw(v)[self.columns]
        return ((R - self.mean) / self.std).to_numpy()


@dataclass
class GhostDetectionModel:
    """Implements contracts.DetectionModel."""

    design: Design
    model_present: LogisticRegression
    model_absent: LogisticRegression
    info: dict = field(default_factory=dict)

    def _predict(self, model, visits: pd.DataFrame) -> pd.Series:
        p = pd.Series(0.0, index=visits.index)
        on = (visits["active_minutes"] > 0).to_numpy()
        if on.any():
            X = self.design.transform(visits[on])
            p[on] = np.clip(model.predict_proba(X)[:, 1], EPS, 1 - EPS)
        return p

    def p_detect(self, visits: pd.DataFrame) -> pd.Series:
        return self._predict(self.model_present, visits)

    def p_false(self, visits: pd.DataFrame) -> pd.Series:
        return self._predict(self.model_absent, visits)


def training_rows(visits: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Usable CAL visits joined to the CAL truth (the only place truth meets visits)."""
    cal = visits[(visits["split"] == "CAL") & visits["usable"]]
    rows = cal.merge(truth, on=["site_id", "species_id", "wave"], how="inner", validate="many_to_one")
    return rows


def fit_detection(visits: pd.DataFrame, truth: pd.DataFrame, species: pd.DataFrame, site_wave: pd.DataFrame,
                  C_reg: float = 0.5, site_weights: pd.Series | None = None) -> GhostDetectionModel:
    """site_weights (site_id -> how many times the site is drawn) is used by the bootstrap; None = every CAL site once."""
    rows = training_rows(visits, truth)
    if site_weights is not None:
        rows = rows[rows["site_id"].isin(site_weights.index[site_weights > 0])]
    w = rows["site_id"].map(site_weights).to_numpy(dtype=float) if site_weights is not None else None
    design = Design(species, site_wave)
    X = design.fit_transform(rows)
    y = rows["detected"].astype(int).to_numpy()
    occ = rows["occupied"].to_numpy() == 1
    mA = LogisticRegression(C=C_reg, max_iter=3000).fit(X[occ], y[occ], sample_weight=None if w is None else w[occ])
    mB = LogisticRegression(C=C_reg, max_iter=3000).fit(X[~occ], y[~occ], sample_weight=None if w is None else w[~occ])
    info = {"rows_present": int(occ.sum()), "rows_absent": int((~occ).sum()), "C": C_reg,
            "features": len(design.columns)}
    return GhostDetectionModel(design, mA, mB, info)


def _metrics(y, p):
    return {"auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)), "n": int(len(y)),
            "observed_rate": float(np.mean(y)), "predicted_rate": float(np.mean(p))}


def detection_report(visits: pd.DataFrame, truth: pd.DataFrame, species: pd.DataFrame, site_wave: pd.DataFrame,
                     model: GhostDetectionModel, k: int = 5, seed: int = C.SEED) -> dict:
    """Cross-validated quality of both models (folds = whole CAL sites) plus plain-language effects."""
    rows = training_rows(visits, truth)
    sites = rows[["site_id", "region"]].drop_duplicates()
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    pA = np.full(len(rows), np.nan)
    pB = np.full(len(rows), np.nan)
    for tr_idx, te_idx in cv.split(sites, sites["region"], groups=sites["site_id"]):
        tr_sites = set(sites.iloc[tr_idx]["site_id"])
        tr = rows["site_id"].isin(tr_sites).to_numpy()
        m = fit_detection(visits[visits["site_id"].isin(tr_sites)], truth[truth["site_id"].isin(tr_sites)], species,
                          site_wave, model.info.get("C", 0.5))
        te = rows[~tr]
        pA[~tr] = m.p_detect(te).to_numpy()
        pB[~tr] = m.p_false(te).to_numpy()
    y = rows["detected"].astype(int).to_numpy()
    occ = rows["occupied"].to_numpy() == 1
    report = {
        "training_rows": model.info,
        "cv_present_model": _metrics(y[occ], pA[occ]),
        "cv_absent_model": _metrics(y[~occ], pB[~occ]),
        "cv_constant_baseline": {
            "present_brier": float(brier_score_loss(y[occ], np.full(occ.sum(), y[occ].mean()))),
            "absent_brier": float(brier_score_loss(y[~occ], np.full((~occ).sum(), y[~occ].mean()))),
        },
    }
    # observed rates by modality x firmware on CAL (what the data says, before any model)
    tab = rows.groupby(["modality", "firmware", "occupied"])["detected"].agg(["mean", "size"]).reset_index()
    report["observed_rates"] = [
        {"modality": r.modality, "firmware": r.firmware, "species_present": bool(r.occupied), "rate": float(r["mean"]),
         "visits": int(r["size"])} for _, r in tab.iterrows()]
    # firmware effect implied by the model: same visits, firmware switched F1 -> F2
    late = rows[rows["wave"].isin(["W2", "W3"])]
    eff = {}
    for name, fn, mask in (("present", model.p_detect, late["occupied"] == 1), ("absent", model.p_false, late["occupied"] == 0)):
        sub = late[mask]
        out = {}
        for mod in C.MODALITIES:
            s = sub[sub["modality"] == mod]
            a = fn(s.assign(firmware="F1")).mean()
            b = fn(s.assign(firmware="F2")).mean()
            out[mod] = {"F1": float(a), "F2": float(b), "ratio": float(b / a) if a > 0 else None}
        eff[name] = out
    report["firmware_effect_model"] = eff
    coefs = []
    for name, m in (("present", model.model_present), ("absent", model.model_absent)):
        for col, w in zip(model.design.columns, m.coef_[0]):
            coefs.append({"model": name, "feature": col, "weight": float(w)})
    coefs.sort(key=lambda c: -abs(c["weight"]))
    report["top_weights"] = {n: [c for c in coefs if c["model"] == n][:12] for n in ("present", "absent")}
    return report
