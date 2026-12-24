"""Run the whole Ghost Lens pipeline offline, in order, and write every output to data/ghost_out/.

    python -m echoes.ghost.run            full run (30 bootstrap refits, about a minute)
    python -m echoes.ghost.run --fast     5 bootstrap refits (for tests and quick checks)
    python -m echoes.ghost.run --check    verify the outputs already written (columns, row counts, ranges, rules)
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import autopsy, calls, clean, contracts as C, detection, evaluate, features, model, occupancy, planner, report, twins


def _write_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=1, default=_default), encoding="utf8")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _weaknesses(metrics: dict, tw: dict, auto: pd.DataFrame) -> list[str]:
    out = []
    ch = metrics["changes"]
    lm = ch["loss_model_at_0.5"]
    missed = ch["true_losses"] - lm["correct"]
    out.append(f"Loss recall is {lm['recall']:.0%}: {missed} of {ch['true_losses']} true losses on held-out CAL sites are "
               f"not labelled 'real loss' (most are labelled 'uncertain', which is what the field-check plan targets).")
    gm = ch["gain_model_at_0.5"]
    out.append(f"Gains are harder than losses: the 'real gain' label is right {gm['precision']:.0%} of the time on held-out CAL sites.")
    b = tw.get("blind", {})
    if b.get("pairs"):
        inside = b["ci95"][0] <= b["model_expected_diff"] <= b["ci95"][1]
        out.append(f"Firmware check: the model predicts F2 adds {b['model_expected_diff'] * 100:+.1f} points on BLIND twins; "
                   f"the twins measure {b['diff'] * 100:+.1f} (95% CI {b['ci95'][0] * 100:+.1f} to {b['ci95'][1] * 100:+.1f})"
                   + ("." if inside else ", so the model may slightly overstate the F2 effect on BLIND sites."))
    out.append("The 90% bands are bootstrap refits over CAL sites: they show how much the models themselves could vary, "
               "on top of the probability, which already expresses the doubt about each site.")
    big = auto.loc[auto["residual"].abs().idxmax()]
    out.append(f"Trend Autopsy residuals (chance) reach {big['residual'] * 100:+.0f} points ({big['species_id']} "
               f"{big['region'].title()}); with 40 sites per region a single trend is noisy.")
    return out


def run_pipeline(out_dir: Path = C.OUT_DIR, data_dir: Path = C.DATA_DIR, n_boot: int = 30, budget: int = C.BUDGET,
                 seed: int = C.SEED, log=print) -> dict:
    out_dir, data_dir = Path(out_dir), Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps, t_all = [], time.time()

    def step(name):
        t0 = time.time()

        def done(detail=""):
            steps.append({"step": name, "seconds": round(time.time() - t0, 2), "detail": detail})
            log(f"  {name:<11} {time.time() - t0:6.1f}s  {detail}")
        return done

    log(f"Ghost Lens pipeline -> {out_dir}")
    d = step("clean")
    tables, quality = clean.clean_all(data_dir)
    d(f"{quality['total_fixes']:,} fixes, {quality['checks_passed']}/{quality['checks_total']} checks passed")

    d = step("features")
    visits = features.build_visits(tables)
    site_wave = features.build_site_wave(tables)
    truth = features.build_truth(tables)
    species = tables["species"]
    quality["imputation"] = features.imputation_summary(visits, tables)
    _write_json(quality, C.out("data_quality.json", out_dir))
    visits.to_csv(C.out("visits.csv", out_dir), index=False)
    site_wave.to_csv(C.out("site_wave.csv", out_dir), index=False)
    truth.to_csv(C.out("truth_cal.csv", out_dir), index=False)
    d(f"visits {len(visits):,}, site_wave {len(site_wave)}, truth_cal {len(truth):,}")

    d = step("detection")
    det = detection.fit_detection(visits, truth, species, site_wave)
    det_rep = detection.detection_report(visits, truth, species, site_wave, det, seed=seed)
    _write_json(det_rep, C.out("detection_report.json", out_dir))
    d(f"held-out AUC present {det_rep['cv_present_model']['auc']:.3f}, absent {det_rep['cv_absent_model']['auc']:.3f}")

    d = step("occupancy")
    post, hist, pri, info = occupancy.fit_and_predict(visits, site_wave, truth, species, det, n_boot=n_boot, seed=seed)
    post.to_csv(C.out("posterior.csv", out_dir), index=False)
    hist.to_csv(C.out("histories.csv", out_dir), index=False)
    _write_json(occupancy.priors_report(pri, truth, info["pairs"]), C.out("priors_report.json", out_dir))
    d(f"16 stories x {len(hist):,} site-species, {n_boot} bootstrap refits")

    d = step("model")
    gm = model.GhostModel.from_fit(info["models"], visits, site_wave, truth, species)
    gm.save(C.out("model.json", out_dir))
    d(f"saved: {len(gm.refits)} refits, answers new sites without retraining")

    d = step("evaluate")
    metrics, cv_post, cv_hist = evaluate.cross_validate(visits, site_wave, truth, species, seed=seed)
    cv_hist = cv_hist.assign(top_history_p=cv_hist["stories"].map(lambda s: max(float(x) for x in s.split(";"))))
    metrics["calls"] = calls.evaluate_calls(cv_hist, visits, truth)
    cv_post.to_csv(C.out("cv_posterior.csv", out_dir), index=False)
    cv_hist.to_csv(C.out("cv_histories.csv", out_dir), index=False)
    d(f"held-out occupancy accuracy {metrics['occupancy']['model']['accuracy']:.1%} vs naive "
      f"{metrics['occupancy']['naive']['accuracy']:.1%}")

    d = step("twins")
    tw = twins.firmware_twins(visits, post, det, truth, seed=seed)
    _write_json(tw, C.out("twins.json", out_dir))
    d(f"BLIND twins: F2 {tw['blind']['diff'] * 100:+.1f} pts (95% CI {tw['blind']['ci95'][0] * 100:+.1f} to "
      f"{tw['blind']['ci95'][1] * 100:+.1f}) on {tw['blind']['pairs']:,} pairs")

    d = step("autopsy")
    auto = autopsy.trend_autopsy(post, visits, det)
    auto.to_csv(C.out("autopsy.csv", out_dir), index=False)
    d(f"{len(auto)} trends; misleading: {int(auto['verdict'].str.contains('HIDDEN|GHOST').sum())}")

    d = step("calls")
    tc = calls.call_trends(hist, visits)
    tc.to_csv(C.out("trend_calls.csv", out_dir), index=False)
    metrics["known_weaknesses"] = _weaknesses(metrics, tw, auto)
    _write_json(metrics, C.out("metrics.json", out_dir))
    d(", ".join(f"{k} {v}" for k, v in tc[tc["split"] == "BLIND"]["call"].value_counts().items()) + " (BLIND)")

    d = step("planner")
    plan = planner.plan_audit(hist, site_wave, species, budget=budget)
    _write_json(plan, C.out("audit_plan.json", out_dir))
    calls_cv = calls.call_trends(cv_hist, visits)
    bt = planner.backtest(cv_hist, calls_cv, truth, site_wave, species, budget=budget, seed=seed)
    _write_json(bt, C.out("planner_backtest.json", out_dir))
    d(f"{len(plan['sites'])} sites, {plan['spent']}/{budget} units, value {plan['value']:.1f} (greedy "
      f"{plan['greedy_value']:.1f}); backtest catches {bt['optimal']['share']:.0%} vs random {bt['random_mean']['share']:.0%}")

    d = step("report")
    run_info = {"n_boot": n_boot, "budget": budget, "seed": seed, "steps": steps,
                "python": platform.python_version(), "pandas": pd.__version__,
                "sklearn": __import__("sklearn").__version__, "numpy": np.__version__}
    rep = report.build_report(out_dir, species, data_dir, run_info)
    _write_json(rep, C.out("report.json", out_dir))
    d(rep["headline"]["sentence"][:90] + "...")
    total = round(time.time() - t_all, 1)
    log_obj = {"ok": True, "seconds": total, "steps": steps, "n_boot": n_boot, "budget": budget}
    _write_json(log_obj, C.out("run_log.json", out_dir))
    log(f"done in {total}s")
    return log_obj


def check_outputs(out_dir: Path = C.OUT_DIR, log=print) -> list[str]:
    """Verifies the written outputs against the contract. Returns a list of problems (empty = all good)."""
    out_dir = Path(out_dir)
    problems = []
    expect = {"visits.csv": (C.VISIT_COLS, 57600), "site_wave.csv": (C.SITE_WAVE_COLS, 480),
              "truth_cal.csv": (C.TRUTH_COLS, 2400), "posterior.csv": (C.POSTERIOR_COLS, 4800),
              "histories.csv": (C.HISTORY_COLS, 1200), "autopsy.csv": (C.AUTOPSY_COLS, 30),
              "trend_calls.csv": (C.CALL_COLS, 1200)}
    for name in C.OUTPUT_FILES:
        if not (out_dir / name).exists():
            problems.append(f"missing {name}")
    frames = {}
    for name, (cols, n) in expect.items():
        p = out_dir / name
        if not p.exists():
            continue
        df = pd.read_csv(p)
        frames[name] = df
        if list(df.columns) != cols:
            problems.append(f"{name}: columns {list(df.columns)} != contract")
        if len(df) != n:
            problems.append(f"{name}: {len(df)} rows, expected {n}")
    if "truth_cal.csv" in frames and "site_wave.csv" in frames:
        sw = frames["site_wave.csv"]
        blind = set(sw.loc[sw["split"] == "BLIND", "site_id"])
        if set(frames["truth_cal.csv"]["site_id"]) & blind:
            problems.append("truth_cal.csv contains BLIND sites")
    for name, cols in (("posterior.csv", ["p_occ", "p_lo", "p_hi"]), ("histories.csv", ["p_loss", "p_gain", "p_always", "p_never"])):
        if name in frames:
            for c in cols:
                s = frames[name][c]
                if s.isna().any() or (s < 0).any() or (s > 1).any():
                    problems.append(f"{name}: {c} outside [0, 1] or missing")
    if "histories.csv" in frames:
        stories = frames["histories.csv"]["stories"].str.split(";").map(lambda x: sum(map(float, x)))
        if (stories - 1).abs().max() > 1e-3:
            problems.append("histories.csv: the 16 story probabilities do not sum to 1")
    if "autopsy.csv" in frames:
        a = frames["autopsy.csv"]
        parts = a[["real_part", "effort_part", "firmware_part", "conditions_part"]].sum(1)
        if (parts - a["expected_change"]).abs().max() > 1e-6:
            problems.append("autopsy.csv: parts do not add up to the expected change")
    if "trend_calls.csv" in frames and not frames["trend_calls.csv"]["call"].isin(C.CALLS).all():
        problems.append("trend_calls.csv: unknown call")
    plan_p = out_dir / "audit_plan.json"
    if plan_p.exists():
        plan = json.loads(plan_p.read_text(encoding="utf8"))
        if not plan.get("constraint_ok") or plan.get("spent", 99) > plan.get("budget", 0):
            problems.append("audit_plan.json: budget or region constraint broken")
        if plan.get("greedy_value", 0) > plan.get("value", 0) + 1e-9:
            problems.append("audit_plan.json: greedy beats the exact optimiser")
        if "site_wave.csv" in frames:
            sw = frames["site_wave.csv"]
            cal = set(sw.loc[sw["split"] == "CAL", "site_id"])
            if {s["site_id"] for s in plan.get("sites", [])} & cal:
                problems.append("audit_plan.json: plan includes CAL sites")
    for p in problems:
        log(f"  PROBLEM: {p}")
    log("check passed: every output matches the contract" if not problems else f"check failed: {len(problems)} problem(s)")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m echoes.ghost.run", description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(C.OUT_DIR), help="output folder (default data/ghost_out)")
    ap.add_argument("--data", default=str(C.DATA_DIR), help="folder with the 6 mission CSVs")
    ap.add_argument("--fast", action="store_true", help="5 bootstrap refits instead of 30")
    ap.add_argument("--boot", type=int, default=None, help="number of bootstrap refits")
    ap.add_argument("--budget", type=int, default=C.BUDGET)
    ap.add_argument("--check", action="store_true", help="only verify existing outputs")
    a = ap.parse_args(argv)
    if a.check:
        return 1 if check_outputs(Path(a.out)) else 0
    n_boot = a.boot if a.boot is not None else (5 if a.fast else 30)
    run_pipeline(Path(a.out), Path(a.data), n_boot=n_boot, budget=a.budget)
    return 1 if check_outputs(Path(a.out)) else 0


if __name__ == "__main__":
    sys.exit(main())
