"""The trained Ghost Lens model as a file (model.json), so it can answer sites it has never seen.

    python -m echoes.ghost.model            train on the CAL sites, save data/ghost_out/model.json, and check that the
                                            saved model gives exactly the published results
    python -m echoes.ghost.model --test     the honest test: hide CAL sites, train on the rest, save, load, and give the
                                            hidden sites to the loaded model as if they were new

What is saved: the weights of the five logistic regressions (recorder sees a species that is there, false alarm, present
at the start, lost between rounds, arrived between rounds), once for the main fit and once per bootstrap refit (those
give the ranges), plus the species table and the typical values used to fill gaps. It is plain JSON: numbers only, no
code, no survey rows and no answers from any site.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import calls, clean, contracts as C, features, occupancy
from .detection import EPS, Design, fit_detection
from .occupancy import P_CLIP, PriorDesign

FORMAT = 1
NEW = "NEW"  # the split label of a site that is not in the mission data
WEATHER = ["noise_index", "obstruction_index", "rain_index"]
# the visit plan of the mission survey: 6 sound visits then 6 camera visits, always at these times
VISIT_PLAN = [("audio", t) for t in ("night", "dawn", "day") * 2] + [("camera", t) for t in ("night", "dawn", "day") * 2]
SCHEDULED = {"audio": 60.0, "camera": 240.0}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _fold(lr, design) -> list[float]:
    """[intercept, weights...] on the raw features: the scaling learned at fit time is folded in."""
    mean, std = design.mean.to_numpy(dtype=float), design.std.to_numpy(dtype=float)
    w = lr.coef_[0] / std
    return [float(lr.intercept_[0] - (w * mean).sum()), *map(float, w)]


class GhostModel:
    def __init__(self, data: dict):
        if data.get("format") != FORMAT:
            raise ValueError(f"model.json has format {data.get('format')}, expected {FORMAT}: run python -m echoes.ghost.model")
        self.data = data
        self.species = pd.DataFrame(data["species"])
        self.columns, self.typical, self.ranges, self.info = data["columns"], data["typical"], data["ranges"], data["info"]
        self.refits = [{k: np.asarray(v, dtype=float) for k, v in r.items()} for r in data["refits"]]

    # ------------------------------------------------------------------------------------------------ train and save
    @classmethod
    def from_fit(cls, models: list, visits: pd.DataFrame, site_wave: pd.DataFrame, truth: pd.DataFrame,
                 species: pd.DataFrame) -> "GhostModel":
        """models: [(detection model, priors), ...] from occupancy.fit_and_predict, the main fit first."""
        det, pri = models[0]
        trained = set(truth["site_id"])
        v = visits[visits["site_id"].isin(trained) & visits["usable"]].drop_duplicates("survey_id")
        sw = site_wave[site_wave["site_id"].isin(trained)]
        refits = [{"detect": _fold(d.model_present, d.design), "false_alarm": _fold(d.model_absent, d.design),
                   "start": _fold(p.m_psi0, p.d0), "loss": _fold(p.m_eps, p.dt), "arrival": _fold(p.m_gam, p.dt)}
                  for d, p in models]
        site_cols = ["elevation_m", "initial_isolation", *features.HABITAT]
        q = lambda s: [round(float(x), 4) for x in s.quantile([0.1, 0.5, 0.9])]  # noqa: E731
        return cls({
            "format": FORMAT, "contract_version": C.CONTRACT_VERSION,
            "info": {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sites": len(trained),
                     "answers": int(len(truth)), "reports": det.info["rows_present"] + det.info["rows_absent"],
                     "refits": len(models) - 1, "method": "5 logistic regressions + exact sum over 16 presence stories"},
            "species": json.loads(species[["species_id", "guild", "audio_suitability", "camera_suitability",
                                           "conservation_weight"]].to_json(orient="records")),
            "columns": {"detection": list(det.design.columns), "start": list(pri.d0.cols), "change": list(pri.dt.cols)},
            "typical": {"active_minutes": {m: float(g["active_minutes"].median()) for m, g in v.groupby("modality")},
                        "weather": {c: {m: float(g[c].median()) for m, g in v.groupby("modality")} for c in WEATHER},
                        "site": {c: float(sw[c].median()) for c in site_cols},
                        "levels": {c: q(v[c]) for c in WEATHER}},
            "ranges": {**{c: [float(sw[c].min()), float(sw[c].max())] for c in site_cols},
                       **{c: [float(v[c].min()), float(v[c].max())] for c in WEATHER}},
            "refits": refits})

    def save(self, path: Path) -> Path:
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "GhostModel":
        return cls(json.loads(Path(path).read_text(encoding="utf8")))

    # --------------------------------------------------------------------------------------------------------- predict
    def predict(self, visits: pd.DataFrame, site_wave: pd.DataFrame,
                pairs: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """(posterior, histories, labels) for any sites, with the same columns as the published tables."""
        if pairs is None:
            keys = visits.loc[visits["usable"], ["site_id", "species_id"]].drop_duplicates()
            first = site_wave[site_wave["wave"] == "W0"][["site_id", "region", "split"]]
            pairs = first.merge(keys, on="site_id").sort_values(["site_id", "species_id"]).reset_index(drop=True)
        n = len(pairs)
        u = visits[visits["usable"]]
        X = Design(self.species, site_wave).raw(u)[self.columns["detection"]].to_numpy(dtype=float)
        row = pd.MultiIndex.from_frame(pairs[["site_id", "species_id"]]).get_indexer(
            pd.MultiIndex.from_arrays([u["site_id"], u["species_id"]]))
        keep = row >= 0
        X, y = X[keep], u["detected"].to_numpy(dtype=float)[keep]
        cell = row[keep] * 4 + u["wave_idx"].to_numpy(dtype=int)[keep]
        base = {"site_id": pairs["site_id"].to_numpy(), "species_id": pairs["species_id"].to_numpy()}
        design = PriorDesign(self.species, site_wave)
        X0 = design.raw(pd.DataFrame({**base, "wave": "W0"}))[self.columns["start"]].to_numpy(dtype=float)
        Xt = [design.raw(pd.DataFrame({**base, "wave": f"W{t}", "prev_wave": f"W{t - 1}"}))[self.columns["change"]]
              .to_numpy(dtype=float) for t in (1, 2, 3)]
        for name, A in (("visit", X), ("site", X0), *(("habitat", x) for x in Xt)):
            if np.isnan(A).any():
                raise ValueError(f"missing {name} values reached the model")

        def p(w, A, lo, hi):
            return np.clip(_sigmoid(A @ w[1:] + w[0]), lo, hi)

        def loglik(prob):
            return np.bincount(cell, weights=y * np.log(prob) + (1 - y) * np.log1p(-prob), minlength=4 * n).reshape(n, 4)

        posts = []
        for r in self.refits:
            L1, L0 = loglik(p(r["detect"], X, EPS, 1 - EPS)), loglik(p(r["false_alarm"], X, EPS, 1 - EPS))
            eps, gam = (np.column_stack([p(r[k], x, *P_CLIP) for x in Xt]) for k in ("loss", "arrival"))
            posts.append(occupancy.story_posterior(L1, L0, p(r["start"], X0, *P_CLIP), eps, gam))
        posterior, hist = occupancy.result_tables(pairs, posts[0], posts[1:], visits)
        return posterior, hist, calls.call_trends(hist, visits)

    # ------------------------------------------------------------------------------------------------- new site: a form
    def tables_from_form(self, species_id: str, region: str, rounds: list[dict], elevation_m: float | None = None,
                         site_id: str = "NEW-SITE") -> tuple[pd.DataFrame, pd.DataFrame]:
        """rounds: four dicts with visits (12 marks in VISIT_PLAN order: 1 reported, 0 nothing reported, x recorder off)
        and firmware; noise, obstruction, rain, canopy, fragmentation, disturbance and water are optional (typical values)."""
        site, rows, habitat = self.typical["site"], [], []
        named = {"canopy_fraction": "canopy", "fragmentation": "fragmentation", "disturbance_index": "disturbance",
                 "water_availability": "water"}
        for t, r in enumerate(rounds):
            wave = f"W{t}"
            habitat.append({"site_id": site_id, "wave": wave, **{c: site[c] if r.get(k) is None else float(r[k])
                                                                for c, k in named.items()}})
            for i, (mark, (modality, tod)) in enumerate(zip(r["visits"], VISIT_PLAN)):
                on = mark != "x"
                minutes = self.typical["active_minutes"][modality] if on else 0.0
                rows.append({
                    "survey_id": f"{site_id}-{wave}-V{i + 1:02d}", "site_id": site_id, "species_id": species_id, "region": region,
                    "split": NEW, "wave": wave, "wave_idx": t, "replicate": i + 1, "modality": modality, "firmware": r["firmware"],
                    "time_of_day": tod, "scheduled_minutes": SCHEDULED[modality], "active_minutes": minutes,
                    "effort_frac": minutes / SCHEDULED[modality],
                    **{c: self.typical["weather"][c][modality] if r.get(c[:-6]) is None else float(r[c[:-6]]) for c in WEATHER},
                    "detected": float(mark == "1") if on else np.nan, "model_score": np.nan, "event_count": np.nan,
                    "usable": on, "flags": "" if on else "recorder_off"})
        tables = {"habitat": pd.DataFrame(habitat), "sites": pd.DataFrame([{
            "site_id": site_id, "region": region, "split": NEW, "audit_cost": 0, "initial_canopy": habitat[0]["canopy_fraction"],
            "elevation_m": site["elevation_m"] if elevation_m is None else float(elevation_m),
            "initial_isolation": site["initial_isolation"]}])}
        return pd.DataFrame(rows)[C.VISIT_COLS], features.build_site_wave(tables)

    # ------------------------------------------------------------------------------------------------ new sites: files
    def tables_from_files(self, raw: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], list[str]]:
        """raw: sites.csv, surveys.csv, detector_outputs.csv and habitat_by_wave.csv as text tables, for any number of sites.
        Returns (visits, site_wave, fixes, warnings). Raises ValueError with a plain message when they cannot be used."""
        tables, fixes, warnings = clean.clean_new(raw, set(self.species["species_id"]))
        t = self.typical
        hab = tables["habitat"].set_index(["site_id", "wave"])
        full = pd.MultiIndex.from_product([tables["sites"]["site_id"], C.WAVES], names=["site_id", "wave"])
        gaps = int(hab.reindex(full)[features.HABITAT].isna().any(axis=1).sum())
        if gaps:
            warnings.append(f"Forest values were missing for {gaps} of {len(full)} site rounds; the site's average or a typical value was used.")
        tables["habitat"] = hab.reindex(full).reset_index()
        for c, fill in (("elevation_m", t["site"]["elevation_m"]), ("initial_isolation", t["site"]["initial_isolation"]), ("audit_cost", 0)):
            miss = tables["sites"][c].isna()
            if miss.any() and c != "audit_cost":
                warnings.append(f"{c} was missing for {int(miss.sum())} sites; a typical value was used.")
            tables["sites"][c] = tables["sites"][c].fillna(fill)
        sw = features.build_site_wave(tables)
        for c in features.HABITAT:
            sw[c] = sw[c].fillna(t["site"][c])
        start = sw[sw["wave"] == "W0"].set_index("site_id")
        sw["initial_canopy"] = sw["initial_canopy"].fillna(sw["site_id"].map(start["canopy_fraction"]))
        sw["d_canopy"] = sw["canopy_fraction"] - sw["site_id"].map(start["canopy_fraction"])
        sw["d_disturbance"] = sw["disturbance_index"] - sw["site_id"].map(start["disturbance_index"])

        v = features.build_visits(tables)
        gap = v["active_minutes"].isna()
        v.loc[gap, "active_minutes"] = v.loc[gap, "modality"].map(t["active_minutes"])
        v.loc[gap, "effort_frac"] = v.loc[gap, "active_minutes"] / v.loc[gap, "scheduled_minutes"]
        v["usable"] = (v["active_minutes"] > 0) & v["detected"].notna()
        for c in WEATHER:
            v[c] = v[c].fillna(v["modality"].map(t["weather"][c]))
        if not v["usable"].any():
            raise ValueError("Every recorder in these files was off, so there is nothing to learn from.")
        return v, sw, fixes, warnings + self.outside(v, sw)

    def outside(self, visits: pd.DataFrame, site_wave: pd.DataFrame) -> list[str]:
        """Plain warnings for values the model never saw while learning."""
        names = {"elevation_m": "Height", "initial_isolation": "Isolation", "canopy_fraction": "Tree cover", "fragmentation": "Broken forest",
                 "disturbance_index": "Disturbance", "water_availability": "Water", "noise_index": "Noise",
                 "obstruction_index": "Blocked view", "rain_index": "Rain"}
        out = []
        for c, (lo, hi) in self.ranges.items():
            s = (visits if c in WEATHER else site_wave)[c]
            slack = 0.05 * (hi - lo)
            if ((s < lo - slack) | (s > hi + slack)).any():
                out.append(f"{names[c]} is outside what the model learned from ({lo:g} to {hi:g}), so be careful with this answer.")
        return out


# ------------------------------------------------------------------------------------------------------- command line
def _built(data_dir: Path):
    tables, _ = clean.clean_all(data_dir)
    return tables, features.build_visits(tables), features.build_site_wave(tables), features.build_truth(tables)


def train(data_dir: Path = C.DATA_DIR, n_boot: int = 30, seed: int = C.SEED) -> tuple[GhostModel, pd.DataFrame, pd.DataFrame]:
    tables, visits, site_wave, truth = _built(data_dir)
    det = fit_detection(visits, truth, tables["species"], site_wave)
    _, _, _, info = occupancy.fit_and_predict(visits, site_wave, truth, tables["species"], det, n_boot=n_boot, seed=seed)
    return GhostModel.from_fit(info["models"], visits, site_wave, truth, tables["species"]), visits, site_wave


def compare(model: GhostModel, visits: pd.DataFrame, site_wave: pd.DataFrame, out_dir: Path) -> dict:
    """Largest difference between the saved model's answers and the published tables, and how many labels differ."""
    post, hist, lab = model.predict(visits, site_wave)
    key = ["site_id", "species_id"]
    a = pd.read_csv(out_dir / "posterior.csv").sort_values([*key, "wave"]).reset_index(drop=True)
    b = pd.read_csv(out_dir / "histories.csv").sort_values(key).reset_index(drop=True)
    c = pd.read_csv(out_dir / "trend_calls.csv").sort_values(key).reset_index(drop=True)
    gap = max(float(np.abs(a[x] - post[x]).max()) for x in ("p_occ", "p_lo", "p_hi"))
    gap = max(gap, *(float(np.abs(b[x] - hist[x]).max()) for x in ("p_loss", "p_loss_lo", "p_loss_hi", "p_gain")))
    return {"pairs": len(lab), "largest_difference": gap, "labels_different": int((c["call"] != lab["call"]).sum())}


def holdout_test(data_dir: Path = C.DATA_DIR, folds: int = 5, seed: int = C.SEED, only: int | None = None) -> dict:
    """Hides whole CAL sites, trains on the others, saves and loads the model, and asks it about the hidden sites as new
    ones that arrive as the four files. Their answers are used only to mark the result."""
    from sklearn.model_selection import StratifiedKFold

    tables, visits, site_wave, truth = _built(data_dir)
    sites = tables["sites"][tables["sites"]["split"] == "CAL"].reset_index(drop=True)
    raw = {f: pd.read_csv(Path(data_dir) / f, dtype=str, keep_default_na=False) for f in clean.NEW_FILES}
    marks, loss = [], []
    for k, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(sites, sites["region"])):
        if only is not None and k != only:
            continue
        seen, hidden = set(sites.loc[tr, "site_id"]), set(sites.loc[te, "site_id"])
        v, s, a = (d[d["site_id"].isin(seen)] for d in (visits, site_wave, truth))
        m = GhostModel.from_fit([(fit_detection(v, a, tables["species"], s), occupancy.fit_priors(a, tables["species"], s))],
                                v, s, a, tables["species"])
        m = GhostModel(json.loads(json.dumps(m.data)))
        norm = lambda x: x.str.strip().str.upper()  # noqa: E731
        part = {f: d[norm(d["site_id"]).isin(hidden)] for f, d in raw.items() if "site_id" in d}
        part["detector_outputs.csv"] = raw["detector_outputs.csv"][norm(raw["detector_outputs.csv"]["survey_id"]).str[:8].isin(hidden)]
        nv, ns, _, _ = m.tables_from_files(part)
        post, hist, _ = m.predict(nv, ns)
        j = post.merge(truth, on=["site_id", "species_id", "wave"], validate="one_to_one")
        marks.append(j[["p_occ", "naive_detected", "occupied"]])
        w = truth.pivot(index=["site_id", "species_id"], columns="wave", values="occupied")
        gone = (w[["W0", "W1"]].max(axis=1) == 1) & (w[["W2", "W3"]].max(axis=1) == 0)
        loss.append(pd.DataFrame({"said": hist["p_loss"].to_numpy() >= calls.SURE,
                                  "true": gone.reindex(pd.MultiIndex.from_frame(hist[["site_id", "species_id"]])).to_numpy()}))
    d, x = pd.concat(marks), pd.concat(loss)
    return {"hidden_sites": len(d) // 40, "answers_checked": len(d),
            "present_right": float(((d["p_occ"] >= 0.5) == (d["occupied"] == 1)).mean()),
            "present_right_by_counting": float((d["naive_detected"] == d["occupied"]).mean()),
            "losses_said": int(x["said"].sum()), "losses_said_right": float(x.loc[x["said"], "true"].mean()),
            "losses_found": float(x.loc[x["true"], "said"].mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m echoes.ghost.model", description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(C.DATA_DIR), help="folder with the 6 mission CSVs")
    ap.add_argument("--out", default=str(C.OUT_DIR), help="where to save model.json")
    ap.add_argument("--boot", type=int, default=30, help="number of bootstrap refits (they give the ranges)")
    ap.add_argument("--test", action="store_true", help="only test on hidden CAL sites, save nothing")
    a = ap.parse_args(argv)
    if a.test:
        print(json.dumps(holdout_test(Path(a.data)), indent=1))
        return 0
    m, visits, site_wave = train(Path(a.data), a.boot)
    path = m.save(C.out("model.json", Path(a.out)))
    print(f"saved {path} ({path.stat().st_size / 1024:.0f} KB), trained on {m.info['sites']} sites, {m.info['reports']:,} recorder reports")
    if all((Path(a.out) / f).exists() for f in ("posterior.csv", "histories.csv", "trend_calls.csv")):
        r = compare(GhostModel.load(path), visits, site_wave, Path(a.out))
        same = r["largest_difference"] < 1e-6 and not r["labels_different"]
        print(f"against the published results: {r} -> {'identical' if same else 'DIFFERENT: run python -m echoes.ghost.run'}")
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
