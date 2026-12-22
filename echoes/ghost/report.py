"""Report: one JSON (report.json) with the headline, region priorities, model quality, the firmware twins, the audit
plan, data quality and provenance. Every number is read from the files the pipeline wrote; nothing is typed in.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import contracts as C
from .autopsy import VERDICT_TEXT
from .calls import ghost_index


def _read_json(out_dir: Path, name: str) -> dict:
    p = C.out(name, out_dir)
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_report(out_dir: Path | str = C.OUT_DIR, species: pd.DataFrame | None = None, data_dir: Path | str = C.DATA_DIR,
                 run_info: dict | None = None) -> dict:
    out_dir, data_dir = Path(out_dir), Path(data_dir)
    hist = pd.read_csv(C.out("histories.csv", out_dir))
    post = pd.read_csv(C.out("posterior.csv", out_dir))
    calls = pd.read_csv(C.out("trend_calls.csv", out_dir))
    autopsy = pd.read_csv(C.out("autopsy.csv", out_dir))
    metrics = _read_json(out_dir, "metrics.json")
    twins = _read_json(out_dir, "twins.json")
    plan = _read_json(out_dir, "audit_plan.json")
    backtest = _read_json(out_dir, "planner_backtest.json")
    quality = _read_json(out_dir, "data_quality.json")
    if species is None:
        raise ValueError("species table is required")
    w = species.set_index("species_id")["conservation_weight"].astype(float)

    def counts(df):
        return {c: int((df["call"] == c).sum()) for c in C.CALLS}

    headline = {"blind": counts(calls[calls["split"] == "BLIND"]), "cal": counts(calls[calls["split"] == "CAL"]),
                "all": counts(calls)}
    hid = (calls["call"] == "GENUINE_LOSS") & (calls["naive_pattern"] == "seen early and late")
    headline["hidden_losses"] = {"blind": int((hid & (calls["split"] == "BLIND")).sum()), "all": int(hid.sum()),
                                 "meaning": "genuine losses where the detector still reports the species late, so naive "
                                            "counting would say it is still there"}
    b = headline["blind"]
    headline["sentence"] = (
        f"On the 60 BLIND sites we find {b['GENUINE_LOSS']} genuine local losses, while {b['GHOST_DECLINE']} apparent "
        f"losses and {b['GHOST_INCREASE']} apparent arrivals are ghosts of recorder outages and the F2 firmware; "
        f"{headline['hidden_losses']['blind']} of the real losses are hidden from naive counting by late false alarms; "
        f"{b['UNCERTAIN']} cases stay uncertain and drive the field-check plan.")

    gi = ghost_index(autopsy, species)
    h = hist.copy()
    h["w"] = h["species_id"].map(w)
    h["doubt"] = h["w"] * (np.minimum(h["p_loss"], 1 - h["p_loss"]) + np.minimum(h["p_gain"], 1 - h["p_gain"]))
    h["exp_loss_w"] = h["w"] * h["p_loss"]
    h["priority"] = h["exp_loss_w"] + h["doubt"]
    occ = post.groupby(["region", "wave"]).agg(model=("p_occ", "mean"), naive=("naive_detected", "mean")).reset_index()
    regions = {}
    for r in C.REGIONS:
        o = occ[occ["region"] == r].set_index("wave")
        hr = h[h["region"] == r]
        cr = calls[calls["region"] == r]
        sp = hr.groupby("species_id").agg(expected_sites_lost=("p_loss", "sum"), w=("w", "first")).reset_index()
        sp["score"] = sp["expected_sites_lost"] * sp["w"]
        ar = autopsy[autopsy["region"] == r].set_index("species_id")
        top = sp.sort_values("score", ascending=False).head(3)
        regions[r] = {
            "occupancy_model": {wv: float(o.loc[wv, "model"]) for wv in C.WAVES},
            "occupancy_naive": {wv: float(o.loc[wv, "naive"]) for wv in C.WAVES},
            "naive_change_w0_w3": float(o.loc["W3", "naive"] - o.loc["W0", "naive"]),
            "corrected_change_w0_w3": float(o.loc["W3", "model"] - o.loc["W0", "model"]),
            "ghost_index": gi[r]["ghost_index"], "ghost_parts": {k: gi[r][k] for k in ("effort_share", "firmware_share", "conditions_share")},
            "misleading_trends": gi[r]["misleading_trends"],
            "genuine_losses_blind": int(((cr["call"] == "GENUINE_LOSS") & (cr["split"] == "BLIND")).sum()),
            "genuine_losses_all": int((cr["call"] == "GENUINE_LOSS").sum()),
            "uncertain_all": int((cr["call"] == "UNCERTAIN").sum()),
            "expected_weighted_losses": float(hr["exp_loss_w"].sum()),
            "weighted_doubt": float(hr["doubt"].sum()),
            "priority_score": float(hr["priority"].sum()),
            "top_species_at_risk": [{"species_id": s.species_id, "expected_sites_lost": float(s.expected_sites_lost),
                                     "conservation_weight": int(s.w),
                                     "corrected_change": float(ar.loc[s.species_id, "corrected_change"]),
                                     "naive_change": float(ar.loc[s.species_id, "naive_change"]),
                                     "verdict": ar.loc[s.species_id, "verdict"]} for s in top.itertuples()],
        }
    rank = sorted(C.REGIONS, key=lambda r: -regions[r]["priority_score"])
    for i, r in enumerate(rank, 1):
        regions[r]["priority_rank"] = i
    site_pri = h[h["split"] == "BLIND"].groupby(["site_id", "region"]).agg(
        priority=("priority", "sum"), expected_weighted_losses=("exp_loss_w", "sum"), doubt=("doubt", "sum")).reset_index()
    top_sites = site_pri.sort_values("priority", ascending=False).head(10)
    top_species = (h.sort_values("priority", ascending=False).groupby("site_id").head(2).groupby("site_id")["species_id"]
                   .apply(list))
    priority = {
        "formula": "priority = sum over species of conservation_weight x p_loss (expected weighted losses) + "
                   "conservation_weight x (min(p_loss,1-p_loss) + min(p_gain,1-p_gain)) (unresolved doubt)",
        "region_ranking": rank,
        "top_blind_sites": [{"site_id": s.site_id, "region": s.region, "priority": float(s.priority),
                             "expected_weighted_losses": float(s.expected_weighted_losses), "doubt": float(s.doubt),
                             "species": top_species.get(s.site_id, [])} for s in top_sites.itertuples()],
    }
    mis = autopsy[autopsy["verdict"].isin(["HIDDEN_DECLINE", "HIDDEN_INCREASE", "GHOST_INCREASE", "GHOST_DECLINE"])]
    mis = mis.assign(gap=(mis["naive_change"] - mis["corrected_change"]).abs()).sort_values("gap", ascending=False)
    occ_m = metrics.get("occupancy", {})
    tr_m = metrics.get("trends", {})
    ch_m = metrics.get("changes", {})
    model_quality = {
        "method": metrics.get("method"),
        "occupancy_accuracy_model": occ_m.get("model", {}).get("accuracy"),
        "occupancy_accuracy_naive": occ_m.get("naive", {}).get("accuracy"),
        "occupancy_auc_model": occ_m.get("model", {}).get("auc"),
        "brier_model": occ_m.get("model", {}).get("brier"), "brier_naive": occ_m.get("naive", {}).get("brier"),
        "region_wave_mae_model": metrics.get("region_wave", {}).get("mae_model"),
        "region_wave_mae_naive": metrics.get("region_wave", {}).get("mae_naive"),
        "trend_mae_model": tr_m.get("mae_model"), "trend_mae_naive": tr_m.get("mae_naive"),
        "trends_opposite_model": tr_m.get("opposite_direction_model"),
        "trends_opposite_naive": tr_m.get("opposite_direction_naive"),
        "trends_direction_match_model": tr_m.get("direction_match_model"),
        "trends_direction_match_naive": tr_m.get("direction_match_naive"),
        "loss_auc": ch_m.get("loss_auc_model"),
        "loss_precision_model": (ch_m.get("loss_model_at_0.5") or {}).get("precision"),
        "loss_recall_model": (ch_m.get("loss_model_at_0.5") or {}).get("recall"),
        "loss_precision_naive": (ch_m.get("loss_naive_pattern") or {}).get("precision"),
        "loss_recall_naive": (ch_m.get("loss_naive_pattern") or {}).get("recall"),
        "calls": metrics.get("calls", {}),
        "known_weaknesses": metrics.get("known_weaknesses", []),
    }
    inputs = {f: sha256(data_dir / f) for f in C.INPUT_FILES if (data_dir / f).exists()}
    report = {
        "title": "Ghost Lens: what is truly disappearing",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "headline": headline,
        "regions": regions,
        "priority": priority,
        "most_misleading_trends": [
            {"species_id": r.species_id, "region": r.region, "naive_change": float(r.naive_change),
             "corrected_change": float(r.corrected_change), "verdict": r.verdict, "explanation": VERDICT_TEXT[r.verdict],
             "parts": {"real": float(r.real_part), "effort": float(r.effort_part), "firmware": float(r.firmware_part),
                       "conditions": float(r.conditions_part), "residual": float(r.residual)}}
            for r in mis.head(8).itertuples()],
        "verdict_counts": autopsy["verdict"].value_counts().to_dict(),
        "model_quality": model_quality,
        "twins": {k: twins.get(k) for k in ("definition", "blind", "all_sites", "cal_truth_split", "f2_share_w2w3_by_region",
                                            "south_note")},
        "plan": {k: plan.get(k) for k in ("budget", "spent", "value", "per_region", "constraint_ok", "greedy_value",
                                          "min_budget_needed", "share_of_total_value", "candidates")},
        "plan_sites": [s["site_id"] for s in plan.get("sites", [])],
        "planner_backtest": {k: backtest.get(k) for k in ("total_fixable", "optimal", "greedy", "random_mean")},
        "data_quality": {"total_fixes": quality.get("total_fixes"), "fixes_by_rule": quality.get("fixes_by_rule"),
                         "checks_passed": quality.get("checks_passed"), "checks_total": quality.get("checks_total"),
                         "imputation": quality.get("imputation")},
        "species": species[["species_id", "guild", "audio_suitability", "camera_suitability", "conservation_weight"]]
        .assign(conservation_weight=lambda d: d["conservation_weight"].astype(int)).to_dict(orient="records"),
        "provenance": {"contract_version": C.CONTRACT_VERSION, "inputs_sha256": inputs, "run": run_info or {},
                       "blind_truth_used": False,
                       "note": "BLIND sites are predicted from detections and covariates only; truth exists only "
                               "for CAL sites and is used for training and for the held-out checks."},
    }
    return report
