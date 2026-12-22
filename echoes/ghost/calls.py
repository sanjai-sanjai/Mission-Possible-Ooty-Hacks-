"""Trend calls: one plain-English call per site x species, plus the Ghost Index per region.

GENUINE_LOSS    p_loss >= 0.5                       the species was there early and is really gone
GENUINE_GAIN    p_gain >= 0.5                       the species really arrived
GHOST_DECLINE   naive looks like a loss, p_loss < 0.2   it only looks gone (recorders off, weak detection)
GHOST_INCREASE  naive looks like a gain, p_gain < 0.2   it only looks new (F2 false alarms)
STABLE          p_loss < 0.2 and p_gain < 0.2       no real change
UNCERTAIN       anything else                       the evidence is mixed; a field check would settle it
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import contracts as C

SURE = 0.5
LOW = 0.2


def naive_patterns(visits: pd.DataFrame) -> pd.DataFrame:
    v = visits[visits["usable"]]
    early = v[v["wave_idx"] <= 1].groupby(["site_id", "species_id"])["detected"].agg(["max", "sum"])
    late = v[v["wave_idx"] >= 2].groupby(["site_id", "species_id"])["detected"].agg(["max", "sum"])
    late_f2 = v[(v["wave_idx"] >= 2) & (v["firmware"] == "F2")].groupby(["site_id", "species_id"])["detected"].sum()
    allv = visits[visits["wave_idx"] >= 2]
    off_late = allv.groupby(["site_id", "species_id"])["active_minutes"].apply(lambda s: int((s == 0).sum()))
    usable_late = v[v["wave_idx"] >= 2].groupby(["site_id", "species_id"]).size()
    f2_late = allv.groupby(["site_id", "species_id"])["firmware"].apply(lambda s: int((s == "F2").sum()))
    out = pd.DataFrame({"early_any": early["max"], "early_n": early["sum"], "late_any": late["max"],
                        "late_n": late["sum"]}).fillna(0)
    out["late_f2_dets"] = late_f2.reindex(out.index).fillna(0)
    out["off_late"] = off_late.reindex(out.index).fillna(0)
    out["usable_late"] = usable_late.reindex(out.index).fillna(0)
    out["f2_late_visits"] = f2_late.reindex(out.index).fillna(0)
    pat = np.select([(out["early_any"] == 1) & (out["late_any"] == 0), (out["early_any"] == 0) & (out["late_any"] == 1),
                     (out["early_any"] == 1) & (out["late_any"] == 1)],
                    ["seen early, silent late", "silent early, seen late", "seen early and late"], "never seen")
    out["naive_pattern"] = pat
    return out


def _call(pl: float, pg: float, pattern: str) -> str:
    if pl >= SURE:
        return "GENUINE_LOSS"
    if pg >= SURE:
        return "GENUINE_GAIN"
    if pattern == "seen early, silent late" and pl < LOW:
        return "GHOST_DECLINE"
    if pattern == "silent early, seen late" and pg < LOW:
        return "GHOST_INCREASE"
    if pl < LOW and pg < LOW:
        return "STABLE"
    return "UNCERTAIN"


def _n(k: float, word: str) -> str:
    k = int(k)
    return f"{k} {word}" + ("" if k == 1 else "s")


def _pct(p: float) -> str:
    if p < 0.01:
        return "under 1%"
    if p > 0.99:
        return "over 99%"
    return f"{p:.0%}"


def _reason(call: str, r) -> str:
    """Plain-English reason built only from this site's counts and probabilities."""
    pl, pg = r.p_loss, r.p_gain
    early, late, late_f2 = int(r.early_n), int(r.late_n), int(r.late_f2_dets)
    off = f"; {_n(r.off_late, 'late visit')} had the recorder off" if r.off_late else ""
    if call == "GENUINE_LOSS":
        if late == 0:
            return (f"Detected {_n(early, 'time')} in W0-W1, never in {_n(r.usable_late, 'usable late visit')}{off}. "
                    f"Chance it is really gone: {_pct(pl)}.")
        lates = "The late detection" if late == 1 else f"The {late} late detections"
        fw = "" if late_f2 == 0 else (" (on F2 firmware)" if late == 1 else f" ({late_f2} on F2 firmware)")
        verb = "fits" if late == 1 else "fit"
        return (f"Detected {_n(early, 'time')} in W0-W1. {lates}{fw} {verb} the false-alarm rate better than a species "
                f"that is still there. Chance it is really gone: {_pct(pl)}.")
    if call == "GENUINE_GAIN":
        start = "Not detected in W0-W1" if early == 0 else f"Only {_n(early, 'weak early detection')} in W0-W1"
        fw = f" ({late_f2} on F2 firmware)" if late_f2 else ""
        return (f"{start}; detected {_n(late, 'time')} in W2-W3{fw}, more than false alarms explain. "
                f"Chance it truly arrived: {_pct(pg)}.")
    if call == "GHOST_DECLINE":
        why = f"{_n(r.off_late, 'late visit')} had the recorder off, and " if r.off_late else ""
        return (f"Silent in W2-W3, but {why}with this species' detection rate silence is likely even when present. "
                f"Chance it is really gone: only {_pct(pl)}.")
    if call == "GHOST_INCREASE":
        if late_f2:
            fw = ("on F2 firmware, which doubles false alarms" if late == 1 else
                  f"{late_f2} of them on F2 firmware, which doubles false alarms")
        else:
            fw = "a rate that false alarms explain"
        return (f"Detected {_n(late, 'time')} in W2-W3 after none in W0-W1, {fw}. "
                f"Chance it truly arrived: only {_pct(pg)}.")
    if call == "STABLE":
        return (f"Most likely story {r.top_history} ({_pct(r.top_history_p)}); chance of a real loss {_pct(pl)}, "
                f"of a real gain {_pct(pg)}.")
    return (f"Evidence is mixed: chance of a real loss {_pct(pl)}, of a real gain {_pct(pg)}"
            f" ({_n(early, 'early detection')}, {_n(late, 'late detection')}, {late_f2} late on F2{off}). "
            f"A field check would settle it.")


def call_trends(histories: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    pat = naive_patterns(visits)
    h = histories.merge(pat.reset_index(), on=["site_id", "species_id"], how="left")
    h["call"] = [_call(a, b, c) for a, b, c in zip(h["p_loss"], h["p_gain"], h["naive_pattern"])]
    if "top_history_p" not in h:
        h["top_history_p"] = np.nan
    h["reason"] = [_reason(c, r) for c, r in zip(h["call"], h.itertuples())]
    return h[C.CALL_COLS].sort_values(["site_id", "species_id"]).reset_index(drop=True)


def evaluate_calls(cv_hist: pd.DataFrame, visits: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """How often each call is right on held-out CAL sites (calls made without their truth)."""
    h = cv_hist.copy()
    if "top_history_p" not in h:
        h["top_history_p"] = h["stories"].map(lambda s: max(float(x) for x in s.split(";")))
    calls = call_trends(h, visits)
    tw = truth.pivot_table(index=["site_id", "species_id"], columns="wave", values="occupied")
    tw = tw.reindex(pd.MultiIndex.from_frame(calls[["site_id", "species_id"]]))
    early, late = tw[["W0", "W1"]].max(1).to_numpy(), tw[["W2", "W3"]].max(1).to_numpy()
    t_loss, t_gain = (early == 1) & (late == 0), (early == 0) & (late == 1)
    right = {"GENUINE_LOSS": t_loss, "GENUINE_GAIN": t_gain, "GHOST_DECLINE": ~t_loss, "GHOST_INCREASE": ~t_gain,
             "STABLE": ~t_loss & ~t_gain}
    out = {}
    for c in C.CALLS:
        m = (calls["call"] == c).to_numpy()
        d = {"count": int(m.sum())}
        if c in right and m.any():
            d["correct"] = int((m & right[c]).sum())
            d["precision"] = float((m & right[c]).sum() / m.sum())
        if c == "UNCERTAIN" and m.any():
            d["true_losses_inside"] = int((m & t_loss).sum())
            d["true_gains_inside"] = int((m & t_gain).sum())
        out[c] = d
    hidden = ((calls["call"] == "GENUINE_LOSS") & (calls["naive_pattern"] == "seen early and late")).to_numpy()
    out["GENUINE_LOSS"]["still_detected_late"] = {
        "count": int(hidden.sum()), "correct": int((hidden & t_loss).sum()),
        "precision": float((hidden & t_loss).sum() / hidden.sum()) if hidden.any() else None,
        "meaning": "real losses that naive counting misses because late (often F2) false alarms keep 'detecting' them"}
    claims = calls["call"] != "UNCERTAIN"
    ok = np.zeros(len(calls), bool)
    for c, r in right.items():
        ok |= (calls["call"] == c).to_numpy() & r
    out["overall"] = {"decided": int(claims.sum()), "decided_correct": int(ok.sum()),
                      "accuracy_of_decided": float(ok.sum() / max(claims.sum(), 1)),
                      "true_losses_caught": int(((calls["call"] == "GENUINE_LOSS").to_numpy() & t_loss).sum()),
                      "true_losses_total": int(t_loss.sum())}
    return out


def ghost_index(autopsy: pd.DataFrame, species: pd.DataFrame) -> dict:
    """Per region: the share of the naive W0->W3 change caused by ghosts (effort, firmware, conditions),
    weighted by conservation weight. 0% = the counts are honest, 100% = the counts are all ghost."""
    w = species.set_index("species_id")["conservation_weight"].astype(float)
    a = autopsy.copy()
    a["w"] = a["species_id"].map(w)
    ghost = a[["effort_part", "firmware_part", "conditions_part"]].abs().sum(1)
    total = ghost + a["real_part"].abs()
    out = {}
    for r, g in a.assign(ghost=ghost, total=total).groupby("region"):
        out[r] = {
            "ghost_index": float((g["w"] * g["ghost"]).sum() / (g["w"] * g["total"]).sum()),
            "effort_share": float((g["w"] * g["effort_part"].abs()).sum() / (g["w"] * g["total"]).sum()),
            "firmware_share": float((g["w"] * g["firmware_part"].abs()).sum() / (g["w"] * g["total"]).sum()),
            "conditions_share": float((g["w"] * g["conditions_part"].abs()).sum() / (g["w"] * g["total"]).sum()),
            "misleading_trends": int(g["verdict"].isin(["HIDDEN_DECLINE", "HIDDEN_INCREASE", "GHOST_INCREASE",
                                                        "GHOST_DECLINE"]).sum()),
        }
    return out
