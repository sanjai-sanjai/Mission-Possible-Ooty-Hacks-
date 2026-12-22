"""Feature tables: visits (one row per survey x species), site_wave (habitat per site and wave), truth (CAL only).

The key rule: a visit whose recorder was off (active_minutes == 0) is NOT evidence that a species is absent.
Such visits get usable = False and are left out of every likelihood. Gaps in effort or weather covariates are
filled from comparable visits and flagged, never silently.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import contracts as C

COVARIATES = ["noise_index", "obstruction_index", "rain_index"]
HABITAT = ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]


def _add_flag(flags: pd.Series, mask: pd.Series, name: str) -> pd.Series:
    return flags.where(~mask, flags.where(flags == "", flags + ";") + name)


def build_visits(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    surv = tables["surveys"].copy()
    sites = tables["sites"][["site_id", "region", "split"]]
    surv = surv.merge(sites, on="site_id", how="left")
    surv["wave_idx"] = surv["wave"].str[1].astype(int)
    flags = pd.Series("", index=surv.index)

    off = surv["active_minutes"] == 0
    flags = _add_flag(flags, off, "recorder_off")
    unknown = surv["active_minutes"].isna()
    frac = surv["active_minutes"] / surv["scheduled_minutes"].astype(float)
    ref = frac.where(~off & ~unknown)
    med = ref.groupby([surv["modality"], surv["wave"], surv["region"]]).transform("median")
    surv.loc[unknown, "active_minutes"] = (med[unknown] * surv.loc[unknown, "scheduled_minutes"].astype(float)).round()
    flags = _add_flag(flags, unknown, "effort_imputed")
    for c in COVARIATES:
        miss = surv[c].isna()
        surv.loc[miss, c] = surv[c].groupby([surv["modality"], surv["wave"]]).transform("median")[miss]
        flags = _add_flag(flags, miss, f"{c.split('_')[0]}_imputed")
    surv["flags"] = flags
    surv["effort_frac"] = surv["active_minutes"] / surv["scheduled_minutes"].astype(float)

    det = tables["detections"].rename(columns={"reported_detection": "detected"})
    v = det.merge(surv, on="survey_id", how="left")
    vflags = v["flags"]
    vflags = _add_flag(vflags, v["rd_from_score"].astype(bool), "detection_from_score")
    nodet = v["detected"].isna() & (v["active_minutes"] > 0)
    vflags = _add_flag(vflags, nodet, "detection_missing")
    v["flags"] = vflags
    v["usable"] = (v["active_minutes"] > 0) & v["detected"].notna()
    v["scheduled_minutes"] = v["scheduled_minutes"].astype(float)
    v["replicate"] = v["replicate"].astype(int)
    v = v[C.VISIT_COLS].sort_values(["site_id", "wave", "replicate", "species_id"]).reset_index(drop=True)
    return v


def build_site_wave(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    hab = tables["habitat"].copy()
    sites = tables["sites"]
    sw = hab.merge(sites, on="site_id", how="left")
    for c in HABITAT:
        miss = sw[c].isna()
        site_mean = sw.groupby("site_id")[c].transform("mean")
        region_med = sw.groupby(["region", "wave"])[c].transform("median")
        sw.loc[miss, c] = site_mean[miss].fillna(region_med[miss])
    sw = sw.sort_values(["site_id", "wave"]).reset_index(drop=True)
    base = sw[sw["wave"] == "W0"].set_index("site_id")
    sw["d_canopy"] = sw["canopy_fraction"] - sw["site_id"].map(base["canopy_fraction"])
    sw["d_disturbance"] = sw["disturbance_index"] - sw["site_id"].map(base["disturbance_index"])
    sw["audit_cost"] = sw["audit_cost"].astype(int)
    return sw[C.SITE_WAVE_COLS]


def habitat_imputed(tables: dict[str, pd.DataFrame]) -> dict[str, int]:
    return {c: int(tables["habitat"][c].isna().sum()) for c in HABITAT}


def build_truth(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ref = tables["reference"].copy()
    cal = set(tables["sites"].loc[tables["sites"]["split"] == "CAL", "site_id"])
    ref = ref[ref["site_id"].isin(cal)]
    ref["occupied"] = ref["occupied"].astype(int)
    return ref[C.TRUTH_COLS].sort_values(["site_id", "species_id", "wave"]).reset_index(drop=True)


def imputation_summary(visits: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> dict:
    per_survey = visits.drop_duplicates("survey_id")
    f = per_survey["flags"]
    return {
        "recorder_off_visits": int(f.str.contains("recorder_off").sum()),
        "effort_imputed_visits": int(f.str.contains("effort_imputed").sum()),
        "covariates_imputed_visits": int(f.str.contains(r"(?:noise|obstruction|rain)_imputed").sum()),
        "detection_from_score_rows": int(visits["flags"].str.contains("detection_from_score").sum()),
        "detection_missing_rows": int(visits["flags"].str.contains("detection_missing").sum()),
        "habitat_values_imputed": habitat_imputed(tables),
        "usable_rows": int(visits["usable"].sum()),
        "unusable_rows": int((~visits["usable"]).sum()),
    }
