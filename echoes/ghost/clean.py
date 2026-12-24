"""Data Doctor: turns the six messy mission CSVs into clean tables and counts every fix it makes.

Rules (each one is counted in data_quality.json):
  1. stray spaces and lower-case IDs (site_id, survey_id, species_id) are normalised
  2. wave labels written as " W3 ", "w0" ... become W0..W3
  3. category labels (firmware, modality, time_of_day, region, guild) are normalised
  4. the three missing markers '', 'NA', 'NULL' become one missing value
  5. 'true' / 'false' in reported_detection become 1 / 0, and scores written as percentages ('19.93%') become 0.1993
  6. exact duplicate rows are dropped (after normalising, so " SITE-001" and "SITE-001" count as the same)
  7. values outside their valid range become missing (never clipped): indices and scores outside [0, 1],
     negative event counts, active minutes below 0 or above the scheduled minutes
  8. a missing reported_detection with a valid model_score is recovered with the detector's own rule
     (detected when score >= 0.55, checked on every row that has both)
Then consistency checks run (IDs agree with each other, every survey has 10 species, 12 visits per site and wave...).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import contracts as C

MISSING = ("", "NA", "NULL")
ID_COLS = {"sites.csv": ["site_id"], "species.csv": ["species_id"], "surveys.csv": ["survey_id", "site_id"],
           "detector_outputs.csv": ["survey_id", "species_id"], "habitat_by_wave.csv": ["site_id"],
           "reference_occupancy.csv": ["site_id", "species_id"]}
WAVE_COLS = {"surveys.csv": ["wave"], "habitat_by_wave.csv": ["wave"], "reference_occupancy.csv": ["wave"]}
CAT_COLS = {"surveys.csv": {"firmware": "upper", "modality": "lower", "time_of_day": "lower"},
            "sites.csv": {"region": "upper"}, "species.csv": {"guild": "lower"}}
NUMERIC = {
    "sites.csv": ["elevation_m", "initial_canopy", "initial_isolation", "audit_cost"],
    "species.csv": ["audio_suitability", "camera_suitability", "conservation_weight"],
    "surveys.csv": ["replicate", "scheduled_minutes", "active_minutes", "noise_index", "obstruction_index", "rain_index"],
    "detector_outputs.csv": ["reported_detection", "model_score", "event_count"],
    "habitat_by_wave.csv": ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"],
    "reference_occupancy.csv": ["occupied"],
}
UNIT_RANGE = {
    "sites.csv": ["initial_canopy", "initial_isolation"],
    "species.csv": ["audio_suitability", "camera_suitability"],
    "surveys.csv": ["noise_index", "obstruction_index", "rain_index"],
    "detector_outputs.csv": ["model_score"],
    "habitat_by_wave.csv": ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"],
}
KEYS = {"sites.csv": ["site_id"], "species.csv": ["species_id"], "surveys.csv": ["survey_id"],
        "detector_outputs.csv": ["survey_id", "species_id"], "habitat_by_wave.csv": ["site_id", "wave"],
        "reference_occupancy.csv": ["site_id", "species_id", "wave"]}
TABLE_NAMES = {"sites.csv": "sites", "species.csv": "species", "surveys.csv": "surveys",
               "detector_outputs.csv": "detections", "habitat_by_wave.csv": "habitat",
               "reference_occupancy.csv": "reference"}


class Doctor:
    """Collects every fix and check so the quality report is built from what actually happened."""

    def __init__(self):
        self.fixes: list[dict] = []
        self.checks: list[dict] = []
        self.warnings: list[str] = []

    def fix(self, file: str, rule: str, count: int, what: str, column: str | None = None):
        if count:
            self.fixes.append({"file": file, "column": column, "rule": rule, "count": int(count), "what": what})

    def check(self, name: str, passed: bool, detail: str):
        self.checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            self.warnings.append(f"{name}: {detail}")


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"mission file missing: {path}. Copy the 6 CSVs into {path.parent}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _normalise_text(df: pd.DataFrame, file: str, doc: Doctor) -> pd.DataFrame:
    df = df.copy()
    handled = set()
    for col in ID_COLS.get(file, []):
        new = df[col].str.strip().str.upper()
        doc.fix(file, "id_format", (new != df[col]).sum(), "ID with stray spaces or lower case", col)
        df[col] = new
        handled.add(col)
    for col in WAVE_COLS.get(file, []):
        new = df[col].str.strip().str.upper()
        doc.fix(file, "wave_label", (new != df[col]).sum(), "wave label written another way (' W3 ', 'w0')", col)
        df[col] = new
        handled.add(col)
    for col, case in CAT_COLS.get(file, {}).items():
        s = df[col].str.strip()
        new = s.str.upper() if case == "upper" else s.str.lower()
        doc.fix(file, "category_label", (new != df[col]).sum(), "category label with spaces or wrong case", col)
        df[col] = new
        handled.add(col)
    for col in df.columns:
        if col in handled:
            continue
        new = df[col].str.strip()
        doc.fix(file, "stray_spaces", (new != df[col]).sum(), "value with stray spaces", col)
        df[col] = new
    return df


def _to_numeric(df: pd.DataFrame, file: str, doc: Doctor) -> pd.DataFrame:
    df = df.copy()
    cols = NUMERIC.get(file, [])
    for marker in MISSING:
        n = int(sum((df[c] == marker).sum() for c in cols))
        label = "blank" if marker == "" else marker
        doc.fix(file, "missing_marker", n, f"missing value written as '{label}'")
    if file == "detector_outputs.csv":
        rd = df["reported_detection"]
        tf = rd.str.lower().isin(["true", "false"])
        doc.fix(file, "true_false_text", tf.sum(), "detection written as 'true'/'false' instead of 1/0", "reported_detection")
        df.loc[tf, "reported_detection"] = rd[tf].str.lower().map({"true": "1", "false": "0"})
        ms = df["model_score"]
        pct = ms.str.endswith("%")
        doc.fix(file, "percent_text", pct.sum(), "score written as a percentage ('19.93%') converted to 0.1993", "model_score")
        df.loc[pct, "model_score"] = (pd.to_numeric(ms[pct].str.rstrip("%"), errors="coerce") / 100).map(repr)
    for c in cols:
        raw = df[c].replace(list(MISSING), np.nan)
        num = pd.to_numeric(raw, errors="coerce")
        bad = num.isna() & raw.notna()
        doc.fix(file, "unparseable_number", bad.sum(), "value that is not a number", c)
        df[c] = num
    return df


def _dedupe(df: pd.DataFrame, file: str, doc: Doctor) -> pd.DataFrame:
    n0 = len(df)
    df = df.drop_duplicates()
    doc.fix(file, "duplicate_row", n0 - len(df), "exact duplicate row (after normalising)")
    conflict = df.duplicated(KEYS[file], keep="first")
    doc.fix(file, "conflicting_duplicate", conflict.sum(), "same key with different values (first kept)")
    return df[~conflict].reset_index(drop=True)


def _ranges(df: pd.DataFrame, file: str, doc: Doctor) -> pd.DataFrame:
    df = df.copy()
    for c in UNIT_RANGE.get(file, []):
        bad = df[c].notna() & ((df[c] < 0) | (df[c] > 1))
        doc.fix(file, "out_of_range", bad.sum(), "value outside 0..1 set to missing (not clipped)", c)
        df.loc[bad, c] = np.nan
    if file == "detector_outputs.csv":
        bad = df["event_count"] < 0
        doc.fix(file, "impossible_value", bad.sum(), "negative event count set to missing", "event_count")
        df.loc[bad, "event_count"] = np.nan
        bad = df["reported_detection"].notna() & ~df["reported_detection"].isin([0, 1])
        doc.fix(file, "impossible_value", bad.sum(), "detection that is not 0 or 1 set to missing", "reported_detection")
        df.loc[bad, "reported_detection"] = np.nan
    if file == "surveys.csv":
        neg = df["active_minutes"] < 0
        doc.fix(file, "impossible_value", neg.sum(), "negative active minutes set to missing", "active_minutes")
        over = df["active_minutes"] > df["scheduled_minutes"]
        doc.fix(file, "impossible_value", over.sum(), "active minutes above the scheduled minutes set to missing",
                "active_minutes")
        df.loc[neg | over, "active_minutes"] = np.nan
    if file == "reference_occupancy.csv":
        bad = df["occupied"].notna() & ~df["occupied"].isin([0, 1])
        doc.fix(file, "impossible_value", bad.sum(), "occupancy that is not 0 or 1 set to missing", "occupied")
        df.loc[bad, "occupied"] = np.nan
    return df


def _recover_detections(det: pd.DataFrame, doc: Doctor) -> pd.DataFrame:
    det = det.copy()
    both = det["reported_detection"].notna() & det["model_score"].notna()
    rule = (det.loc[both, "model_score"] >= C.SCORE_THRESHOLD).astype(int)
    agree = float((rule == det.loc[both, "reported_detection"]).mean()) if both.any() else float("nan")
    doc.check("detector_rule", agree > 0.999,
              f"reported_detection equals (model_score >= {C.SCORE_THRESHOLD}) on {agree:.4%} of {int(both.sum()):,} rows")
    det["rd_from_score"] = False
    lost = det["reported_detection"].isna() & det["model_score"].notna()
    if agree > 0.999:
        det.loc[lost, "reported_detection"] = (det.loc[lost, "model_score"] >= C.SCORE_THRESHOLD).astype(float)
        det.loc[lost, "rd_from_score"] = True
        doc.fix("detector_outputs.csv", "recovered_detection", lost.sum(),
                f"missing detection recovered from its score with the detector's own rule (score >= {C.SCORE_THRESHOLD})",
                "reported_detection")
    else:
        doc.warnings.append("detector rule not exact; missing detections left missing")
    return det


def _consistency(t: dict[str, pd.DataFrame], doc: Doctor):
    sites, species, surv, det, hab, ref = (t[k] for k in ("sites", "species", "surveys", "detections", "habitat", "reference"))
    expect = surv["site_id"] + "-" + surv["wave"] + "-V" + surv["replicate"].astype("Int64").astype(str).str.zfill(2)
    doc.check("survey_id_parts", (expect == surv["survey_id"]).all(),
              f"survey_id = site-wave-replicate on {(expect == surv['survey_id']).mean():.2%} of surveys")
    doc.check("survey_sites_known", surv["site_id"].isin(sites["site_id"]).all(),
              f"{(~surv['site_id'].isin(sites['site_id'])).sum()} surveys at unknown sites")
    doc.check("detections_match_surveys", det["survey_id"].isin(surv["survey_id"]).all(),
              f"{(~det['survey_id'].isin(surv['survey_id'])).sum()} detector rows without a survey")
    per = det.groupby("survey_id")["species_id"].nunique()
    doc.check("ten_species_per_survey", (per == len(species)).all() and len(per) == len(surv),
              f"{(per == len(species)).sum():,} of {len(surv):,} surveys have exactly {len(species)} species rows")
    doc.check("species_known", det["species_id"].isin(species["species_id"]).all(),
              f"{(~det['species_id'].isin(species['species_id'])).sum()} detector rows with an unknown species")
    sw = surv.groupby(["site_id", "wave"]).size()
    doc.check("twelve_visits_per_site_wave", (sw == 12).all() and len(sw) == len(sites) * len(C.WAVES),
              f"{(sw == 12).sum()} of {len(sites) * len(C.WAVES)} site-waves have 12 visits")
    mod_ok = ((surv["replicate"] <= 6) == (surv["modality"] == "audio")).all()
    doc.check("replicate_modality", mod_ok, "replicates 1-6 are audio (60 min), 7-12 camera (240 min)")
    sched_ok = (surv["scheduled_minutes"] == surv["modality"].map({"audio": 60, "camera": 240})).all()
    doc.check("scheduled_minutes", sched_ok, "audio scheduled 60 min, camera 240 min")
    doc.check("waves_valid", surv["wave"].isin(C.WAVES).all() and hab["wave"].isin(C.WAVES).all(), "waves are W0-W3")
    doc.check("habitat_complete", len(hab) == len(sites) * len(C.WAVES),
              f"{len(hab)} habitat rows for {len(sites) * len(C.WAVES)} site-waves")
    doc.check("reference_sites_known", ref["site_id"].isin(sites["site_id"]).all(), "every CAL site is in sites.csv")
    doc.check("reference_complete", (ref.groupby("site_id").size() == len(species) * len(C.WAVES)).all(),
              "every CAL site has 40 truth rows (10 species x 4 waves)")
    m = det.merge(surv[["survey_id", "active_minutes"]], on="survey_id", how="left")
    blank = m["reported_detection"].isna() & m["model_score"].isna() & m["event_count"].isna()
    off = m["active_minutes"] == 0
    doc.check("recorder_off_is_blank", (blank == off).all(),
              f"{int(off.sum()):,} rows from recorders that were off; {int((blank & off).sum()):,} of them have no "
              f"detector output, {int((blank & ~off).sum())} blank rows come from recorders that were on")


def clean_all(data_dir: Path | str = C.DATA_DIR) -> tuple[dict[str, pd.DataFrame], dict]:
    """Read, clean and check the six mission files. Returns (tables, quality report)."""
    data_dir = Path(data_dir)
    doc = Doctor()
    tables: dict[str, pd.DataFrame] = {}
    files_info = {}
    for file in C.INPUT_FILES:
        raw = _read(data_dir / file)
        df = _normalise_text(raw, file, doc)
        df = _to_numeric(df, file, doc)
        df = _dedupe(df, file, doc)
        df = _ranges(df, file, doc)
        tables[TABLE_NAMES[file]] = df
        files_info[file] = {"rows_in": int(len(raw)), "rows_out": int(len(df)), "columns": list(raw.columns)}
    tables["detections"] = _recover_detections(tables["detections"], doc)
    for k, cols in {"surveys": ["replicate", "scheduled_minutes"], "sites": ["audit_cost"],
                    "species": ["conservation_weight"]}.items():
        for c in cols:
            tables[k][c] = tables[k][c].astype("Int64")
    cal = set(tables["reference"]["site_id"])
    tables["sites"]["split"] = np.where(tables["sites"]["site_id"].isin(cal), "CAL", "BLIND")
    _consistency(tables, doc)

    by_rule: dict[str, int] = {}
    for f in doc.fixes:
        by_rule[f["rule"]] = by_rule.get(f["rule"], 0) + f["count"]
    split = tables["sites"].groupby(["region", "split"]).size().unstack(fill_value=0)
    quality = {
        "contract_version": C.CONTRACT_VERSION,
        "files": files_info,
        "fixes": doc.fixes,
        "fixes_by_rule": by_rule,
        "total_fixes": int(sum(by_rule.values())),
        "checks": doc.checks,
        "checks_passed": int(sum(c["passed"] for c in doc.checks)),
        "checks_total": len(doc.checks),
        "split_counts_by_region": {r: {s: int(v) for s, v in row.items()} for r, row in split.iterrows()},
        "warnings": doc.warnings,
    }
    return tables, quality

# ------------------------------------------------------------------------------------- new sites (model.py, the app's upload)
NEW_FILES = {  # file -> (columns that must be there, columns that may be missing)
    "sites.csv": (["site_id", "region"], ["elevation_m", "initial_canopy", "initial_isolation", "audit_cost"]),
    "surveys.csv": (["survey_id", "site_id", "wave", "replicate", "modality", "active_minutes", "firmware", "time_of_day"],
                    ["scheduled_minutes", "noise_index", "obstruction_index", "rain_index"]),
    "detector_outputs.csv": (["survey_id", "species_id", "reported_detection"], ["model_score", "event_count"]),
    "habitat_by_wave.csv": (["site_id", "wave", "canopy_fraction", "fragmentation", "disturbance_index", "water_availability"], []),
}


def clean_new(raw: dict[str, pd.DataFrame], known_species: set[str]) -> tuple[dict[str, pd.DataFrame], list[dict], list[str]]:
    """The same cleaning rules for new sites: four files (no answers needed), any number of sites, and gaps allowed.
    Returns (tables, fixes, warnings). Raises ValueError with a plain message when the files cannot be used."""
    doc, tables = Doctor(), {}
    missing = [f for f in NEW_FILES if f not in raw]
    if missing:
        raise ValueError(f"Missing file: {', '.join(missing)}. Give all four: {', '.join(NEW_FILES)}.")
    for file, (must, may) in NEW_FILES.items():
        df = raw[file].copy()
        df.columns = [str(c).strip().lower() for c in df.columns]
        lost = [c for c in must if c not in df]
        if lost:
            raise ValueError(f"{file} has no column named {', '.join(lost)}.")
        if df.empty:
            raise ValueError(f"{file} has no rows.")
        for c in may:
            if c not in df:
                df[c] = ""
        df = _normalise_text(df[must + may].astype(str), file, doc)
        tables[TABLE_NAMES[file]] = df
    sched = tables["surveys"]["scheduled_minutes"]
    tables["surveys"]["scheduled_minutes"] = sched.mask(sched.isin(MISSING), tables["surveys"]["modality"].map({"audio": "60", "camera": "240"}))
    for file in NEW_FILES:
        t = TABLE_NAMES[file]
        tables[t] = _ranges(_dedupe(_to_numeric(tables[t], file, doc), file, doc), file, doc)
    sites, surv, det, hab = (tables[k] for k in ("sites", "surveys", "detections", "habitat"))

    def allowed(df, file, col, values):
        bad = sorted(set(df.loc[~df[col].isin(values), col]))
        if bad:
            raise ValueError(f"{file}: {col} can only be {', '.join(values)}. Found: {', '.join(map(repr, bad[:5]))}.")

    allowed(sites, "sites.csv", "region", C.REGIONS)
    allowed(surv, "surveys.csv", "wave", C.WAVES)
    allowed(hab, "habitat_by_wave.csv", "wave", C.WAVES)
    allowed(surv, "surveys.csv", "modality", C.MODALITIES)
    allowed(surv, "surveys.csv", "firmware", C.FIRMWARES)
    allowed(surv, "surveys.csv", "time_of_day", C.TIMES_OF_DAY)
    if surv["replicate"].isna().any() or surv["scheduled_minutes"].isna().any():
        raise ValueError("surveys.csv: replicate and scheduled_minutes must be numbers.")

    def drop(df, keep, text):
        if (~keep).any():
            doc.warnings.append(f"{int((~keep).sum()):,} {text}")
        return df[keep].reset_index(drop=True)

    surv = drop(surv, surv["site_id"].isin(sites["site_id"]), "visits skipped: their site is not in sites.csv.")
    unknown = sorted(set(det["species_id"]) - known_species)
    det = drop(det, det["species_id"].isin(known_species),
               f"recorder rows skipped: the model never learned {', '.join(unknown[:5])}. It knows {min(known_species)} to {max(known_species)}.")
    det = drop(det, det["survey_id"].isin(surv["survey_id"]), "recorder rows skipped: their visit is not in surveys.csv.")
    if det.empty:
        raise ValueError(f"No usable recorder rows. The model knows only {min(known_species)} to {max(known_species)}, and every survey_id "
                         "in detector_outputs.csv must also be in surveys.csv.")
    none = sorted(set(sites["site_id"]) - set(surv["site_id"]))
    if none:
        doc.warnings.append(f"{len(none)} sites have no visits and get no answer: {', '.join(none[:5])}.")
    det = _recover_detections(det, doc) if det["model_score"].notna().any() else det.assign(rd_from_score=False)
    surv["replicate"], surv["scheduled_minutes"] = surv["replicate"].astype("Int64"), surv["scheduled_minutes"].astype("Int64")
    tables = {"sites": sites.assign(split="NEW"), "surveys": surv, "detections": det, "habitat": hab[hab["site_id"].isin(sites["site_id"])]}
    return tables, doc.fixes, doc.warnings
