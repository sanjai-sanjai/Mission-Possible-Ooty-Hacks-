"""Firmware Twins: a natural experiment that measures the F2 firmware bias on BLIND sites without any truth.

In CENTRAL and NORTH, waves W2 and W3 mixed both firmwares: at the same site, in the same wave, for the same species
and the same modality, some visits ran F1 and others F2. The animals present are the same for both, so any
difference in detection rate between the twins is caused by the firmware. SOUTH ran only F2 after W1, so it has no
twins; its correction comes from the detection model, and this file checks that the model's F2 effect matches what
the BLIND twins show.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import contracts as C


def _pairs(v: pd.DataFrame) -> pd.DataFrame:
    g = v.groupby(["site_id", "region", "split", "wave", "species_id", "modality", "firmware"]).agg(
        rate=("detected", "mean"), visits=("detected", "size"), score=("model_score", "mean"),
        expected=("expected", "mean")).reset_index()
    w = g.pivot_table(index=["site_id", "region", "split", "wave", "species_id", "modality"], columns="firmware",
                      values=["rate", "visits", "score", "expected"])
    w = w.dropna(subset=[("rate", "F1"), ("rate", "F2")])
    out = pd.DataFrame({
        "f1_rate": w[("rate", "F1")], "f2_rate": w[("rate", "F2")],
        "f1_visits": w[("visits", "F1")], "f2_visits": w[("visits", "F2")],
        "f1_score": w[("score", "F1")], "f2_score": w[("score", "F2")],
        "f1_expected": w[("expected", "F1")], "f2_expected": w[("expected", "F2")],
    }).reset_index()
    out["diff"] = out["f2_rate"] - out["f1_rate"]
    return out


def _summary(p: pd.DataFrame, rng: np.random.Generator, n_boot: int = 2000) -> dict:
    if p.empty:
        return {"pairs": 0}
    per_site = p.groupby("site_id")["diff"].agg(["sum", "size"])
    sums, sizes = per_site["sum"].to_numpy(), per_site["size"].to_numpy()
    sites = per_site.index.to_numpy()
    draws = rng.integers(0, len(sites), size=(n_boot, len(sites)))
    boots = sums[draws].sum(1) / sizes[draws].sum(1)  # cluster bootstrap: whole sites are resampled
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "pairs": int(len(p)), "sites": int(len(sites)),
        "f1_rate": float(p["f1_rate"].mean()), "f2_rate": float(p["f2_rate"].mean()),
        "diff": float(p["diff"].mean()), "ci95": [float(lo), float(hi)],
        "ratio": float(p["f2_rate"].mean() / p["f1_rate"].mean()) if p["f1_rate"].mean() > 0 else None,
        "f1_score": float(p["f1_score"].mean()), "f2_score": float(p["f2_score"].mean()),
        "model_expected_f1": float(p["f1_expected"].mean()), "model_expected_f2": float(p["f2_expected"].mean()),
        "model_expected_diff": float((p["f2_expected"] - p["f1_expected"]).mean()),
    }


def firmware_twins(visits: pd.DataFrame, posterior: pd.DataFrame | None = None, det=None,
                   truth: pd.DataFrame | None = None, seed: int = C.SEED) -> dict:
    v = visits[visits["usable"] & visits["wave"].isin(["W2", "W3"])].copy()
    if posterior is not None and det is not None:
        po = posterior.set_index(["site_id", "species_id", "wave"])["p_occ"]
        p_occ = po.reindex(pd.MultiIndex.from_frame(v[["site_id", "species_id", "wave"]])).to_numpy()
        v["expected"] = p_occ * det.p_detect(v).to_numpy() + (1 - p_occ) * det.p_false(v).to_numpy()
    else:
        v["expected"] = np.nan
    pairs = _pairs(v)
    rng = np.random.default_rng(seed)
    blind = pairs[pairs["split"] == "BLIND"]
    res = {
        "definition": "same site, same wave (W2/W3), same species, same modality; F1 visits vs F2 visits. "
                      "Rates are the share of usable visits with a detection.",
        "blind": _summary(blind, rng),
        "all_sites": _summary(pairs, rng),
        "blind_by_modality": {m: _summary(blind[blind["modality"] == m], rng, 500) for m in C.MODALITIES},
        "blind_by_region": {r: _summary(blind[blind["region"] == r], rng, 500) for r in C.REGIONS},
    }
    if truth is not None:
        cal = v[v["split"] == "CAL"].merge(truth, on=["site_id", "species_id", "wave"])
        t = cal.groupby(["occupied", "firmware"])["detected"].mean().unstack()
        res["cal_truth_split"] = {("present" if o == 1 else "absent"): {fw: float(t.loc[o, fw]) for fw in t.columns}
                                  for o in t.index}
    fw = visits[visits["wave"].isin(["W2", "W3"])].drop_duplicates("survey_id").groupby("region")["firmware"].apply(
        lambda s: float((s == "F2").mean()))
    res["f2_share_w2w3_by_region"] = fw.to_dict()
    res["south_note"] = ("South ran only F2 in W2 and W3, so it has no twins of its own. Its correction comes from the "
                         "detection model, and the model's F2 effect is checked against the BLIND twins above.")
    return res
