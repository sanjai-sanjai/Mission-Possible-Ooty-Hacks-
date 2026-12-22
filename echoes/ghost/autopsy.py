"""Trend Autopsy: splits every naive trend (share of sites where a species was detected, W0 -> W3) into its causes.

Four things changed between W0 and W3, and each can move the naive count:
    real       - the species' true presence (posterior from the 16 stories)
    effort     - recorder uptime (minutes recorded, recorders switched off)
    firmware   - F1 replaced by F2 on some or all recorders
    conditions - noise, obstruction, rain and time of day of the visits
For each species x region we evaluate the detection model on hybrid visits that take each of the four from W0 or
W3 (2^4 = 16 worlds) and split the expected change exactly with Shapley values: the parts add up to the expected
naive change. 'residual' is what is left between the observed naive change and the expected one (chance).
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from . import contracts as C

PLAYERS = ("real", "effort", "firmware", "conditions")
DIR_TOL = 0.025


def _hybrid(visits: pd.DataFrame, effort_w: str, firmware_w: str, cond_w: str) -> pd.DataFrame:
    """Visits of every site x species x replicate with effort, firmware and conditions taken from chosen waves."""
    keys = ["site_id", "species_id", "replicate"]
    base = visits[visits["wave"] == cond_w].set_index(keys)
    eff = visits[visits["wave"] == effort_w].set_index(keys)
    fw = visits[visits["wave"] == firmware_w].set_index(keys)
    h = base.copy()
    h["active_minutes"] = eff["active_minutes"].reindex(h.index)
    h["effort_frac"] = eff["effort_frac"].reindex(h.index)
    h["firmware"] = fw["firmware"].reindex(h.index)
    return h.reset_index()


def _any_detection(h: pd.DataFrame, det) -> pd.DataFrame:
    """P(at least one detection at the site-wave) if present / if absent, per site x species."""
    pdet = det.p_detect(h).to_numpy()
    pfal = det.p_false(h).to_numpy()
    g = pd.DataFrame({"site_id": h["site_id"], "species_id": h["species_id"],
                      "l1": np.log1p(-np.clip(pdet, 0, 1 - 1e-9)), "l0": np.log1p(-np.clip(pfal, 0, 1 - 1e-9))})
    s = g.groupby(["site_id", "species_id"])[["l1", "l0"]].sum()
    return pd.DataFrame({"any_present": 1 - np.exp(s["l1"]), "any_absent": 1 - np.exp(s["l0"])})


def _shapley(value: dict[tuple, np.ndarray]) -> dict[str, np.ndarray]:
    n = len(PLAYERS)
    phi = {p: 0.0 for p in PLAYERS}
    for i, p in enumerate(PLAYERS):
        others = [j for j in range(n) if j != i]
        for r in range(n):
            for S in combinations(others, r):
                w = factorial(r) * factorial(n - r - 1) / factorial(n)
                with_i = tuple(1 if (j in S or j == i) else 0 for j in range(n))
                without = tuple(1 if j in S else 0 for j in range(n))
                phi[p] = phi[p] + w * (value[with_i] - value[without])
    return phi


def trend_autopsy(posterior: pd.DataFrame, visits: pd.DataFrame, det, start: str = "W0", end: str = "W3") -> pd.DataFrame:
    occ = posterior.pivot_table(index=["site_id", "species_id"], columns="wave", values="p_occ")
    region = posterior.drop_duplicates(["site_id"]).set_index("site_id")["region"]
    any_det = {}
    for e in (start, end):
        for f in (start, end):
            for c in (start, end):
                any_det[(e, f, c)] = _any_detection(_hybrid(visits, e, f, c), det).reindex(occ.index)
    value = {}
    for bits in np.ndindex(2, 2, 2, 2):
        o, e, f, c = ((end if b else start) for b in bits)
        a = any_det[(e, f, c)]
        p = occ[o].to_numpy()
        value[bits] = p * a["any_present"].to_numpy() + (1 - p) * a["any_absent"].to_numpy()
    phi = _shapley(value)
    per_site = pd.DataFrame({f"{k}_part": v for k, v in phi.items()}, index=occ.index)
    per_site["expected_change"] = value[(1, 1, 1, 1)] - value[(0, 0, 0, 0)]
    per_site["occ_w0"], per_site["occ_w3"] = occ[start].to_numpy(), occ[end].to_numpy()
    naive = posterior.pivot_table(index=["site_id", "species_id"], columns="wave", values="naive_detected").reindex(occ.index)
    per_site["naive_w0"], per_site["naive_w3"] = naive[start].to_numpy(), naive[end].to_numpy()
    per_site = per_site.reset_index()
    per_site["region"] = per_site["site_id"].map(region)
    cols = ["real_part", "effort_part", "firmware_part", "conditions_part", "expected_change", "occ_w0", "occ_w3",
            "naive_w0", "naive_w3"]
    a = per_site.groupby(["species_id", "region"])[cols].mean().reset_index()
    a["naive_change"] = a["naive_w3"] - a["naive_w0"]
    a["residual"] = a["naive_change"] - a["expected_change"]
    a["corrected_change"] = a["occ_w3"] - a["occ_w0"]
    a["verdict"] = [_verdict(n, r) for n, r in zip(a["naive_change"], a["corrected_change"])]
    return a[C.AUTOPSY_COLS].sort_values(["region", "species_id"]).reset_index(drop=True)


def _dir(x: float) -> int:
    return 1 if x > DIR_TOL else (-1 if x < -DIR_TOL else 0)


def _verdict(naive: float, real: float) -> str:
    dn, dr = _dir(naive), _dir(real)
    if dn == dr:
        return {1: "REAL_INCREASE", -1: "REAL_DECLINE", 0: "STABLE"}[dr]
    if dr == -1:
        return "HIDDEN_DECLINE"  # really declining, but the naive count does not show it
    if dr == 1:
        return "HIDDEN_INCREASE"
    return "GHOST_INCREASE" if dn == 1 else "GHOST_DECLINE"


VERDICT_TEXT = {
    "REAL_DECLINE": "Real decline: the count and the corrected trend agree.",
    "REAL_INCREASE": "Real increase: the count and the corrected trend agree.",
    "STABLE": "Stable: no real change and no misleading count.",
    "HIDDEN_DECLINE": "Hidden decline: the species is really declining but ghosts make the count look flat or rising.",
    "HIDDEN_INCREASE": "Hidden increase: the species is really increasing but the count looks flat or falling.",
    "GHOST_INCREASE": "Ghost increase: the count rises, but the species did not really increase.",
    "GHOST_DECLINE": "Ghost decline: the count falls, but the species did not really decline.",
}
