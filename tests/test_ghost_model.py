"""The saved Ghost Lens model: it must give the published answers, work on sites it never saw, and refuse bad input
with a plain message. Everything runs on the real mission files; nothing is refitted by a prediction."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from echoes.ghost import calls, clean, contracts as C, detection, features, model, occupancy

from conftest import RESEARCHER

pytestmark = pytest.mark.skipif(not all((C.DATA_DIR / f).exists() for f in C.INPUT_FILES),
                                reason="mission CSVs not in data/ghost_population")
EARLY = ["100101010010", "010010100100"]
OFF, SILENT = "x" * 12, "0" * 12


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """The model after 2 bootstrap refits, saved and loaded again, with the tables the pipeline itself made."""
    t, _ = clean.clean_all()
    v, sw, truth = features.build_visits(t), features.build_site_wave(t), features.build_truth(t)
    det = detection.fit_detection(v, truth, t["species"], sw)
    post, hist, _, info = occupancy.fit_and_predict(v, sw, truth, t["species"], det, n_boot=2)
    out = tmp_path_factory.mktemp("ghost_model")
    path = model.GhostModel.from_fit(info["models"], v, sw, truth, t["species"]).save(out / "model.json")
    v[v["site_id"].isin(["SITE-063", "SITE-073"])].to_csv(out / "visits.csv", index=False)
    sw.to_csv(out / "site_wave.csv", index=False)
    return {"m": model.GhostModel.load(path), "visits": v, "site_wave": sw, "post": post, "hist": hist, "out": out}


@pytest.fixture()
def api(client, fitted, monkeypatch):
    monkeypatch.setenv("ECHOES_GHOST_OUT", str(fitted["out"]))
    return client


def form(rounds, species="SP06", f2=(), **kw):
    return {"species_id": species, "region": "CENTRAL", **kw,
            "rounds": [{"visits": r, "firmware": "F2" if i in f2 else "F1"} for i, r in enumerate(rounds)]}


def test_saved_model_gives_the_same_answers_as_the_pipeline(fitted):
    post, hist, lab = fitted["m"].predict(fitted["visits"], fitted["site_wave"])
    assert len(lab) == 1200
    for a, b, cols in ((post, fitted["post"], ["p_occ", "p_lo", "p_hi"]),
                       (hist, fitted["hist"], ["p_loss", "p_loss_lo", "p_loss_hi", "p_gain", "p_gain_lo", "p_gain_hi"])):
        assert np.abs(a[cols].to_numpy() - b[cols].to_numpy()).max() < 1e-9
    assert (lab["call"] == calls.call_trends(fitted["hist"], fitted["visits"])["call"]).all()


def test_model_file_holds_numbers_only_and_no_site(fitted):
    text = (fitted["out"] / "model.json").read_text("utf8")
    assert "SITE-" not in text and len(text) < 1_000_000
    d = json.loads(text)
    assert d["info"]["sites"] == 60 and d["info"]["answers"] == 2400  # CAL only; BLIND has no answers to learn from
    assert all(isinstance(x, float) for r in d["refits"] for w in r.values() for x in w)


def test_hidden_sites_given_as_new_files_beat_counting():
    """12 CAL sites are hidden, the model trains on the other 48, and the hidden ones arrive as uploaded files."""
    r = model.holdout_test(only=0)
    assert r["hidden_sites"] == 12 and r["answers_checked"] == 480
    assert r["present_right"] > 0.85 and r["present_right"] > r["present_right_by_counting"] + 0.08


def test_form_answers_follow_the_evidence(api):
    def ask(*a, **k):
        r = api.post("/api/ghost/predict", json=form(*a, **k), headers=RESEARCHER)
        assert r.status_code == 200, r.text
        return r.json()

    off, silent = ask([*EARLY, OFF, OFF]), ask([*EARLY, SILENT, SILENT])
    assert off["naive_pattern"] == silent["naive_pattern"] == "seen early, silent late"  # counting cannot tell them apart
    assert off["call"] == "GHOST_DECLINE" and silent["call"] == "GENUINE_LOSS"
    assert silent["p_loss"] > off["p_loss"] + 0.5
    assert [w["off"] for w in off["waves"]] == [0, 0, 12, 12] and [w["usable"] for w in off["waves"]] == [12, 12, 0, 0]
    late = ask([*EARLY, "000000010000", SILENT], f2=(2, 3))
    assert late["naive_pattern"] == "seen early and late" and late["call"] == "GENUINE_LOSS"  # a hidden loss
    assert ask([*EARLY, *EARLY])["call"] == "STABLE"
    for a in (off, silent, late):
        assert a["p_loss_lo"] <= a["p_loss_hi"] and all(0 <= w["p_occ"] <= 1 for w in a["waves"])
        assert "NEW-SITE" in a["site_id"] and a["warnings"] == []
    assert any("Height" in w for w in ask([*EARLY, SILENT, SILENT], elevation_m=5000)["warnings"])


@pytest.mark.parametrize("body, says", [
    (form([OFF] * 4), "Every recorder is off"), (form([SILENT] * 4, species="SP99"), "never learned SP99"),
    (form([SILENT] * 4, elevation_m=-5), "elevation_m"),
    ({**form([SILENT] * 4), "rounds": [{"visits": SILENT, "noise": 5}] * 4}, "noise"),
    (form([SILENT] * 3), "rounds"), (form([SILENT] * 3 + ["01"]), "visits"), (form([SILENT] * 4, region="GOA"), "region")])
def test_form_refuses_what_the_model_cannot_answer(api, body, says):
    r = api.post("/api/ghost/predict", json=body, headers=RESEARCHER)
    assert r.status_code == 422 and says in r.text


def test_example_files_round_trip_and_nothing_is_stored(api, fitted):
    before = sorted((p.name, p.stat().st_mtime_ns) for p in fitted["out"].iterdir())
    z = api.get("/api/ghost/example-files", headers=RESEARCHER).content
    r = api.post("/api/ghost/predict-files", files=[("files", ("a.zip", z))], headers=RESEARCHER)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["sites"] == 2 and d["pairs"] == 20 == sum(d["counts"].values())  # any number of sites, not only 120
    want = fitted["hist"].set_index(["site_id", "species_id"])["p_loss"]
    assert max(abs(x["p_loss"] - want[(x["site_id"], x["species_id"])]) for x in d["rows"]) < 1e-3
    with zipfile.ZipFile(io.BytesIO(z)) as f:  # the same four files one by one
        parts = [("files", (n, f.read(n))) for n in f.namelist()]
    assert api.post("/api/ghost/predict-files", files=parts, headers=RESEARCHER).json()["rows"] == d["rows"]
    assert sorted((p.name, p.stat().st_mtime_ns) for p in fitted["out"].iterdir()) == before


def test_files_are_checked_with_plain_messages(api):
    z = zipfile.ZipFile(io.BytesIO(api.get("/api/ghost/example-files", headers=RESEARCHER).content))
    good = {n: pd.read_csv(z.open(n), dtype=str, keep_default_na=False) for n in z.namelist()}

    def send(change=None, skip=()):
        t = {n: d.copy() for n, d in good.items() if n not in skip}
        if change:
            change(t)
        files = [("files", (n, d.to_csv(index=False).encode())) for n, d in t.items()]
        return api.post("/api/ghost/predict-files", files=files, headers=RESEARCHER)

    assert "Missing file: surveys.csv" in send(skip=["surveys.csv"]).json()["detail"]
    assert "no column named wave" in send(lambda t: t.update({"surveys.csv": t["surveys.csv"].drop(columns="wave")})).json()["detail"]
    r = send(lambda t: t["sites.csv"].__setitem__("region", "GOA"))
    assert r.status_code == 422 and "region can only be" in r.json()["detail"]
    r = send(lambda t: t["detector_outputs.csv"].__setitem__("species_id", t["detector_outputs.csv"]["species_id"].replace("SP01", "SP77")))
    assert r.status_code == 200 and r.json()["pairs"] == 18 and any("never learned SP77" in w for w in r.json()["warnings"])
    r = send(lambda t: t.update({"habitat_by_wave.csv": t["habitat_by_wave.csv"].iloc[:4]}))  # one site without forest data
    assert r.status_code == 200 and any("Forest values were missing" in w for w in r.json()["warnings"])
    bad = api.post("/api/ghost/predict-files", files=[("files", ("x.zip", b"not a zip"))], headers=RESEARCHER)
    assert bad.status_code == 422 and "not a readable .zip" in bad.json()["detail"]
    assert api.post("/api/ghost/predict-files", files=[("files", ("x.zip", b"x"))]).status_code in (401, 403)  # needs a key


def test_upload_reads_only_the_four_files_and_stops_at_the_limit(api, monkeypatch):
    from echoes.api import ghost

    example = api.get("/api/ghost/example-files", headers=RESEARCHER).content
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(example)) as src, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("notes.csv", b"0" * 6_000_000)  # not one of the four: never unpacked, so it does not count
        for n in src.namelist():
            z.writestr(f"my folder/{n.upper()}", src.read(n))
    size = sum(i.file_size for i in zipfile.ZipFile(io.BytesIO(example)).infolist())
    monkeypatch.setattr(ghost, "MAX_UPLOAD", size + 100)
    r = api.post("/api/ghost/predict-files", files=[("files", ("a.zip", buf.getvalue()))], headers=RESEARCHER)
    assert r.status_code == 200 and r.json()["pairs"] == 20
    monkeypatch.setattr(ghost, "MAX_UPLOAD", size - 100)
    r = api.post("/api/ghost/predict-files", files=[("files", ("a.zip", buf.getvalue()))], headers=RESEARCHER)
    assert r.status_code == 413 and "larger than" in r.json()["detail"]


def test_missing_model_says_how_to_make_it(client, tmp_path, monkeypatch):
    monkeypatch.setenv("ECHOES_GHOST_OUT", str(tmp_path))
    r = client.get("/api/ghost/model", headers=RESEARCHER)
    assert r.status_code == 404 and "echoes.ghost.model" in r.json()["detail"]
