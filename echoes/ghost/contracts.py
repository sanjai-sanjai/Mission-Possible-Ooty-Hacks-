"""Ghost Population: the shared contract (paths, constants, table columns, output files, API routes).

Every Ghost Lens module imports names from here instead of typing them by hand, so a column or file is renamed in
one place only. Bump CONTRACT_VERSION when a column list changes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pandas as pd

CONTRACT_VERSION = "1.1"

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data" / "ghost_population"  # the 6 mission CSVs, never edited
OUT_DIR = REPO / "data" / "ghost_out"  # every generated file (git-ignored)

INPUT_FILES = ("sites.csv", "species.csv", "surveys.csv", "detector_outputs.csv", "habitat_by_wave.csv",
               "reference_occupancy.csv")
WAVES = ("W0", "W1", "W2", "W3")
REGIONS = ("CENTRAL", "NORTH", "SOUTH")
MODALITIES = ("audio", "camera")
FIRMWARES = ("F1", "F2")
TIMES_OF_DAY = ("dawn", "day", "night")
BUDGET = 30  # field-verification resource units
MIN_SITES_PER_REGION = 2
SEED = 7
SCORE_THRESHOLD = 0.55  # the detector reports a detection when model_score >= 0.55 (verified on the data in clean.py)

# ---- tables written to OUT_DIR as CSV ------------------------------------------------------------------------
# visits.csv : one row per survey x species, 57,600 rows
VISIT_COLS = [
    "survey_id", "site_id", "species_id", "region", "split", "wave", "wave_idx", "replicate",
    "modality", "firmware", "time_of_day", "scheduled_minutes", "active_minutes", "effort_frac",
    "noise_index", "obstruction_index", "rain_index", "detected", "model_score", "event_count",
    "usable", "flags",
]
# site_wave.csv : one row per site x wave, 480 rows
SITE_WAVE_COLS = [
    "site_id", "wave", "region", "split", "elevation_m", "initial_canopy", "initial_isolation",
    "audit_cost", "canopy_fraction", "fragmentation", "disturbance_index", "water_availability",
    "d_canopy", "d_disturbance",
]
# truth_cal.csv : CAL sites only, 2,400 rows. BLIND truth does not exist anywhere in this package.
TRUTH_COLS = ["site_id", "species_id", "wave", "occupied"]
# posterior.csv : one row per site x species x wave, 4,800 rows
POSTERIOR_COLS = [
    "site_id", "species_id", "wave", "region", "split", "p_occ", "p_lo", "p_hi", "naive_detected",
    "usable_visits", "off_visits", "f2_visits",
]
# histories.csv : one row per site x species, 1,200 rows
HISTORY_COLS = [
    "site_id", "species_id", "region", "split", "p_loss", "p_loss_lo", "p_loss_hi", "p_gain", "p_gain_lo",
    "p_gain_hi", "p_always", "p_never", "top_history", "top_history_p", "stories",
]
# autopsy.csv : one row per species x region, 30 rows
AUTOPSY_COLS = [
    "species_id", "region", "naive_w0", "naive_w3", "naive_change", "expected_change", "real_part", "effort_part",
    "firmware_part", "conditions_part", "residual", "occ_w0", "occ_w3", "corrected_change", "verdict",
]
# trend_calls.csv : one row per site x species, 1,200 rows
CALLS = ("GENUINE_LOSS", "GHOST_DECLINE", "GHOST_INCREASE", "GENUINE_GAIN", "STABLE", "UNCERTAIN")
CALL_COLS = [
    "site_id", "species_id", "region", "split", "call", "p_loss", "p_gain", "naive_pattern", "reason",
]
# audit_plan.json keys
AUDIT_PLAN_KEYS = [
    "feasible", "budget", "spent", "value", "sites", "per_region", "constraint_ok",
    "greedy_value", "greedy_sites", "curve", "min_budget_needed",
]

OUTPUT_FILES = {  # file -> pipeline stage that writes it
    "data_quality.json": "clean", "visits.csv": "features", "site_wave.csv": "features",
    "truth_cal.csv": "features", "detection_report.json": "detection", "priors_report.json": "occupancy",
    "posterior.csv": "occupancy", "histories.csv": "occupancy", "cv_histories.csv": "evaluate",
    "cv_posterior.csv": "evaluate", "metrics.json": "evaluate", "twins.json": "twins",
    "autopsy.csv": "autopsy", "trend_calls.csv": "calls", "audit_plan.json": "planner",
    "planner_backtest.json": "planner", "report.json": "report", "run_log.json": "run",
    "model.json": "model",  # the trained model itself: answers new sites without refitting (model.py)
}

# New sites (POST /api/ghost/predict and /predict-files) use the trained model in model.json, not a stored result.
# GET routes served by echoes/api/ghost.py and read by apps/frontend/js/pages-ghost.js
API_ROUTES = {
    "/api/ghost/summary": "report.json",
    "/api/ghost/quality": "data_quality.json",
    "/api/ghost/calls": "trend_calls.csv",  # ?region=&species_id=&call=&split=
    "/api/ghost/autopsy": "autopsy.csv",
    "/api/ghost/posterior": "posterior.csv",  # ?site_id=&species_id=
    "/api/ghost/histories": "histories.csv",  # ?site_id=&species_id=
    "/api/ghost/twins": "twins.json",
    "/api/ghost/metrics": "metrics.json",
    "/api/ghost/plan": "audit_plan.json",  # ?budget=N re-plans live
    "/api/ghost/model": "model.json",  # what the model learned from, its species and typical values
    "/api/ghost/landscape": "site_wave.csv",  # plus calls, histories, posterior, truth_cal, plan, report: the 3D view
}


class DetectionModel(Protocol):
    """Implemented in detection.py. Both methods return a float Series aligned to visits.index and give 0.0 for
    rows with usable == False: a recorder that was off is not evidence of absence."""

    def p_detect(self, visits: pd.DataFrame) -> pd.Series:  # P(detected | species present)
        ...

    def p_false(self, visits: pd.DataFrame) -> pd.Series:  # P(detected | species absent)
        ...


def out(name: str, out_dir: Path | None = None) -> Path:
    """Path of a contract output file; creates the output folder on first use."""
    if name not in OUTPUT_FILES:
        raise KeyError(f"{name} is not in the contract; add it to OUTPUT_FILES first")
    d = Path(out_dir) if out_dir is not None else OUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / name
