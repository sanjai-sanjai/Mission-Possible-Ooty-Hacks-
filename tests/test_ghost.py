"""Ghost Lens (PS2 bonus mission): cleaning, the 16-story posterior, the exact planner, the Shapley autopsy, the
pipeline contract, the API routes, and an offline run with every network connection blocked.

The pipeline fixture runs the real pipeline on the real mission CSVs (2 bootstrap refits) into a temporary folder.
"""
import itertools
import json
import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from echoes.ghost import calls, clean, contracts as C, detection, features, occupancy, planner, run

pytestmark = pytest.mark.skipif(not all((C.DATA_DIR / f).exists() for f in C.INPUT_FILES),
                                reason="mission CSVs not in data/ghost_population")


@pytest.fixture(scope="module")
def tables():
    return clean.clean_all()


@pytest.fixture(scope="module")
def built(tables):
    t, q = tables
    return features.build_visits(t), features.build_site_wave(t), features.build_truth(t), t["species"]


@pytest.fixture(scope="module")
def pipeline_out(tmp_path_factory):
    """Runs the whole pipeline with every outgoing network connection blocked: proves core processing is offline."""
    out = tmp_path_factory.mktemp("ghost_out")
    real_connect, real_create = socket.socket.connect, socket.create_connection
    attempts = []

    def blocked(*a, **k):
        attempts.append(a)
        raise OSError("network blocked by test_ghost (offline run)")

    socket.socket.connect = blocked
    socket.create_connection = blocked
    try:
        log = run.run_pipeline(out, n_boot=2, log=lambda *a: None)
    finally:
        socket.socket.connect, socket.create_connection = real_connect, real_create
    return out, log, attempts


# ------------------------------------------------------------------------------------------------------ cleaning
def test_clean_counts_every_fix_and_passes_checks(tables):
    t, q = tables
    assert q["checks_passed"] == q["checks_total"], q["warnings"]
    assert len(t["surveys"]) == 5760 and len(t["detections"]) == 57600 and len(t["habitat"]) == 480
    r = q["fixes_by_rule"]
    for rule in ("id_format", "wave_label", "category_label", "missing_marker", "duplicate_row", "out_of_range",
                 "impossible_value", "true_false_text", "percent_text", "recovered_detection"):
        assert r.get(rule, 0) > 0, rule
    s = t["surveys"]
    assert set(s["wave"]) == set(C.WAVES) and set(s["firmware"]) == set(C.FIRMWARES)
    assert set(s["modality"]) == set(C.MODALITIES)
    assert not s["site_id"].str.contains(" ").any() and (s["site_id"] == s["site_id"].str.upper()).all()
    d = t["detections"]
    assert d["model_score"].dropna().between(0, 1).all() and (d["event_count"].dropna() >= 0).all()
    assert d["reported_detection"].dropna().isin([0, 1]).all()


def test_split_is_20_cal_20_blind_per_region(tables):
    t, q = tables
    for r in C.REGIONS:
        assert q["split_counts_by_region"][r] == {"BLIND": 20, "CAL": 20}


def test_recorder_off_visits_are_not_evidence(built):
    v, sw, tr, sp = built
    off = v["active_minutes"] == 0
    assert off.sum() == 4430 and not v.loc[off, "usable"].any()
    assert v.loc[off, "flags"].str.contains("recorder_off").all()
    assert len(v) == 57600 and list(v.columns) == C.VISIT_COLS
    assert list(sw.columns) == C.SITE_WAVE_COLS and len(sw) == 480 and sw.isna().sum().sum() == 0


def test_truth_never_contains_blind_sites(built):
    v, sw, tr, sp = built
    blind = set(sw.loc[sw["split"] == "BLIND", "site_id"])
    assert len(tr) == 2400 and not (set(tr["site_id"]) & blind)
    rows = detection.training_rows(v, tr)
    assert set(rows["split"]) == {"CAL"}


# ----------------------------------------------------------------------------------------------- detection model
def test_detection_model_zero_for_switched_off_recorders(built):
    v, sw, tr, sp = built
    det = detection.fit_detection(v, tr, sp, sw)
    off = v[v["active_minutes"] == 0].head(50)
    assert (det.p_detect(off) == 0).all() and (det.p_false(off) == 0).all()
    on = v[v["usable"]].head(500)
    for p in (det.p_detect(on), det.p_false(on)):
        assert p.between(0, 1).all() and (p > 0).all()
    late = v[v["usable"] & v["wave"].isin(["W2", "W3"])].head(2000)
    assert det.p_false(late.assign(firmware="F2")).mean() > det.p_false(late.assign(firmware="F1")).mean()


# ------------------------------------------------------------------------------------------------- 16 stories
def test_story_table_and_loss_definition():
    assert occupancy.STORIES.shape == (16, 4)
    assert occupancy.STORY_LABELS[0] == "0000" and occupancy.STORY_LABELS[-1] == "1111"
    loss = {occupancy.STORY_LABELS[i] for i in np.where(occupancy.LOSS)[0]}
    gain = {occupancy.STORY_LABELS[i] for i in np.where(occupancy.GAIN)[0]}
    assert loss == {"1000", "0100", "1100"} and gain == {"0010", "0001", "0011"}


def test_posterior_is_exact_and_follows_strong_evidence():
    n = 3
    psi0, eps, gam = np.full(n, 0.5), np.full((n, 3), 0.2), np.full((n, 3), 0.2)
    L1, L0 = np.zeros((n, 4)), np.zeros((n, 4))
    # pair 0: no evidence at all -> the posterior is the prior
    # pair 1: strong evidence of presence in W0, W1 and absence in W2, W3 -> story 1100
    L1[1] = [0, 0, -30, -30]; L0[1] = [-30, -30, 0, 0]
    # pair 2: present everywhere
    L0[2] = [-30, -30, -30, -30]
    post = occupancy.story_posterior(L1, L0, psi0, eps, gam)
    assert np.allclose(post.sum(1), 1)
    prior = np.exp(occupancy.story_log_prior(psi0, eps, gam))
    assert np.allclose(post[0], prior[0] / prior[0].sum())
    assert occupancy.STORY_LABELS[post[1].argmax()] == "1100" and post[1].max() > 0.999
    assert occupancy.STORY_LABELS[post[2].argmax()] == "1111"
    # brute-force check of one posterior entry
    z = occupancy.STORIES[5]
    p = 0.5  # z0 = 0: 1 - psi0
    for t in range(1, 4):
        prev, now = z[t - 1], z[t]
        p *= (0.8 if now else 0.2) if prev else (0.2 if now else 0.8)
    assert np.isclose(prior[0][5], p)


# ------------------------------------------------------------------------------------------------- planner
def test_planner_matches_brute_force():
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(40):
        n = 11
        toy = pd.DataFrame({"site_id": [f"S{i:02d}" for i in range(n)], "region": rng.choice(["A", "B", "C"], n),
                            "cost": rng.integers(1, 6, n), "value": rng.random(n) * 5})
        budget = int(rng.integers(6, 20))
        best = -1.0
        for r in range(n + 1):
            for comb in itertools.combinations(range(n), r):
                g = toy.iloc[list(comb)]
                if g["cost"].sum() <= budget and all((g["region"] == x).sum() >= 2 for x in "ABC"):
                    best = max(best, g["value"].sum())
        o = planner.optimal_plan(toy, budget, 2, regions="ABC")
        if best < 0:
            assert not o["feasible"]
            continue
        checked += 1
        assert abs(o["value"] - best) < 1e-9
        chosen = toy[toy["site_id"].isin(o["sites"])]
        assert chosen["cost"].sum() <= budget and all((chosen["region"] == x).sum() >= 2 for x in "ABC")
        assert planner.greedy_plan(toy, budget, 2, regions="ABC")["value"] <= o["value"] + 1e-9
    assert checked >= 5


def test_planner_refuses_budget_below_minimum():
    toy = pd.DataFrame({"site_id": list("abcdef"), "region": list("AABBCC"), "cost": [3] * 6, "value": [1.0] * 6})
    assert planner.min_budget_needed(toy, 2, regions="ABC") == 18
    assert not planner.optimal_plan(toy, 17, 2, regions="ABC")["feasible"]
    assert planner.optimal_plan(toy, 18, 2, regions="ABC")["feasible"]
    # a required region with too few candidates is infeasible, never silently skipped
    assert planner.min_budget_needed(toy, 2, regions="ABCD") is None
    assert not planner.optimal_plan(toy, 50, 2, regions="ABCD")["feasible"]
    assert not planner.greedy_plan(toy, 50, 2, regions="ABCD")["feasible"]


# ------------------------------------------------------------------------------------------------- calls
def test_call_rules():
    assert calls._call(0.9, 0.0, "seen early and late") == "GENUINE_LOSS"
    assert calls._call(0.05, 0.0, "seen early, silent late") == "GHOST_DECLINE"
    assert calls._call(0.0, 0.1, "silent early, seen late") == "GHOST_INCREASE"
    assert calls._call(0.0, 0.7, "silent early, seen late") == "GENUINE_GAIN"
    assert calls._call(0.01, 0.01, "seen early and late") == "STABLE"
    assert calls._call(0.3, 0.0, "seen early, silent late") == "UNCERTAIN"


# ------------------------------------------------------------------------------------------------- full pipeline
def test_pipeline_runs_offline_and_meets_contract(pipeline_out):
    out, log, attempts = pipeline_out
    assert log["ok"] and not attempts, "the pipeline tried to open a network connection"
    assert run.check_outputs(out, log=lambda *a: None) == []


def test_autopsy_parts_add_up_and_blind_truth_unused(pipeline_out):
    out, _, _ = pipeline_out
    a = pd.read_csv(out / "autopsy.csv")
    parts = a[["real_part", "effort_part", "firmware_part", "conditions_part"]].sum(1)
    assert np.allclose(parts, a["expected_change"], atol=1e-9)
    assert np.allclose(a["expected_change"] + a["residual"], a["naive_change"], atol=1e-9)
    rep = json.loads((out / "report.json").read_text(encoding="utf8"))
    assert rep["provenance"]["blind_truth_used"] is False
    plan = json.loads((out / "audit_plan.json").read_text(encoding="utf8"))
    sw = pd.read_csv(out / "site_wave.csv")
    cal = set(sw.loc[sw["split"] == "CAL", "site_id"])
    assert plan["constraint_ok"] and plan["spent"] <= C.BUDGET and not ({s["site_id"] for s in plan["sites"]} & cal)


def test_model_beats_naive_on_held_out_cal(pipeline_out):
    out, _, _ = pipeline_out
    m = json.loads((out / "metrics.json").read_text(encoding="utf8"))
    assert m["occupancy"]["model"]["accuracy"] > m["occupancy"]["naive"]["accuracy"]
    assert m["occupancy"]["model"]["brier"] < m["occupancy"]["naive"]["brier"]
    assert m["region_wave"]["mae_model"] < m["region_wave"]["mae_naive"]
    assert m["trends"]["opposite_direction_model"] < m["trends"]["opposite_direction_naive"]
    tw = json.loads((out / "twins.json").read_text(encoding="utf8"))
    assert tw["blind"]["pairs"] > 1000 and tw["blind"]["ci95"][0] > 0  # F2 bias is measurable without truth


# ------------------------------------------------------------------------------------------------- API
def test_ghost_api_routes(client, pipeline_out, monkeypatch):
    out, _, _ = pipeline_out
    monkeypatch.setenv("ECHOES_GHOST_OUT", str(out))
    assert client.get("/api/ghost/status").json()["ready"]
    for path in C.API_ROUTES:
        q = "?site_id=SITE-110" if path.endswith(("posterior", "histories")) else ""
        r = client.get(path + q)
        assert r.status_code == 200, (path, r.text[:200])
    assert len(client.get("/api/ghost/calls?split=BLIND").json()) == 600
    assert len(client.get("/api/ghost/autopsy?region=south").json()) == 10
    s = client.get("/api/ghost/site/site-110").json()
    assert s["site_id"] == "SITE-110" and len(s["species"]) == 10 and len(s["species"][0]["stories"]) == 16
    sp01 = next(x for x in s["species"] if x["species_id"] == "SP01")  # CAL site: held-out answer next to the truth
    assert sp01["held_out"]["truth"] == "1100" and sp01["held_out"]["true_loss"] and 0 <= sp01["held_out"]["p_loss"] <= 1
    blind = client.get("/api/ghost/calls?split=BLIND").json()[0]["site_id"]
    assert all(x["held_out"] is None for x in client.get(f"/api/ghost/site/{blind}").json()["species"])
    small = client.get("/api/ghost/plan?budget=12").json()
    assert small["feasible"] and small["spent"] <= 12 and all(v >= 2 for v in small["per_region"].values())
    assert not client.get("/api/ghost/plan?budget=3").json()["feasible"]
    assert client.get("/api/ghost/posterior").status_code == 400
    assert client.get("/api/ghost/site/SITE-999").status_code == 404


def test_landscape_matches_the_other_routes(client, pipeline_out, monkeypatch):
    """The 3D view gets one response; every number in it must be the one the Ghost Lens tab shows."""
    out, _, _ = pipeline_out
    monkeypatch.setenv("ECHOES_GHOST_OUT", str(out))
    r = client.get("/api/ghost/landscape")
    d = r.json()
    assert r.headers["content-encoding"] == "gzip"
    assert client.get("/api/ghost/landscape", headers={"Accept-Encoding": "identity"}).json() == d
    assert len(d["sites"]) == 120 and d["pairs"] == 1200 and all(len(s["species"]) == 10 for s in d["sites"])
    assert {g: sum(s["region"] == g for s in d["sites"]) for g in C.REGIONS} == {"CENTRAL": 40, "NORTH": 40, "SOUTH": 40}
    head = client.get("/api/ghost/summary").json()["headline"]
    for name, keep in (("all", {"BLIND", "CAL"}), ("blind", {"BLIND"}), ("cal", {"CAL"})):
        got = {k: 0 for k in head[name]}
        for s in d["sites"]:
            for x in s["species"]:
                got[x["call"]] += s["split"] in keep
        assert got == head[name]
    hidden = [x for s in d["sites"] for x in s["species"] if x["call"] == "GENUINE_LOSS" and max(x["seen"][2:])]
    assert len(hidden) == head["hidden_losses"]["all"]
    s = next(x for x in d["sites"] if x["site_id"] == "SITE-110")
    one = client.get("/api/ghost/site/SITE-110").json()
    assert s["elevation_m"] == one["elevation_m"] and s["region"] == one["region"] and s["in_plan"] == one["in_plan"]
    for key in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        assert np.allclose(s["habitat"][key], [w[key] for w in one["habitat"]], atol=1e-4)
    for a, b in zip(s["species"], one["species"]):
        assert a["species_id"] == b["species_id"] and a["call"] == b["call"] and a["reason"] == b["reason"]
        assert a["seen"] == [w["naive_detected"] for w in b["waves"]] and a["off"] == [w["off_visits"] for w in b["waves"]]
        assert np.allclose(a["p"], [w["p_occ"] for w in b["waves"]], atol=1e-4) and a["truth"] == b["held_out"]["truth"]
    plan = client.get("/api/ghost/plan").json()
    assert {x["site_id"] for x in d["sites"] if x["in_plan"]} == {x["site_id"] for x in plan["sites"]}


def test_landscape_invents_no_places_or_names(client, pipeline_out, monkeypatch):
    out, _, _ = pipeline_out
    monkeypatch.setenv("ECHOES_GHOST_OUT", str(out))
    d = client.get("/api/ghost/landscape").json()
    assert "positions do not" in d["note"]
    keys = {k for s in d["sites"] for k in s} | {k for s in d["species"] for k in s}
    assert not keys & {"lat", "lon", "latitude", "longitude", "x", "y", "z", "common", "common_name", "scientific_name", "photo"}
    assert all(s["truth"] is None for x in d["sites"] if x["split"] == "BLIND" for s in x["species"])


def test_ghost_api_explains_missing_results(client, tmp_path, monkeypatch):
    monkeypatch.setenv("ECHOES_GHOST_OUT", str(tmp_path))
    r = client.get("/api/ghost/summary")
    assert r.status_code == 404 and "python -m echoes.ghost.run" in r.json()["detail"]
    assert client.get("/api/ghost/status").json()["ready"] is False


def test_results_doc_is_generated_from_outputs(pipeline_out, tmp_path):
    from echoes.ghost import docs

    out, _, _ = pipeline_out
    rep = json.loads((out / "report.json").read_text(encoding="utf8"))
    md = docs.render(out)
    assert rep["headline"]["sentence"] in md and "## Known weaknesses" in md
    assert f"| Real loss | {rep['headline']['blind']['GENUINE_LOSS']} |" in md
    docs.main(["--out", str(out), "--to", str(tmp_path / "R.md")])
    assert (tmp_path / "R.md").read_text(encoding="utf8") == md
