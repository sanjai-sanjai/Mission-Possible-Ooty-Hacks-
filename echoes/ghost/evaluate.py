"""Honest checking: hide CAL sites fold by fold, predict them exactly the way BLIND sites are predicted (no truth),
then compare with the hidden truth. The same numbers are computed for naive counting ("detected at least once"),
so every claim in the report is model vs naive on sites the model never saw.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from . import contracts as C
from . import occupancy as O
from .detection import fit_detection

DIR_TOL = 0.025  # a trend smaller than half a site in 20 counts as flat


def _direction(x: np.ndarray) -> np.ndarray:
    return np.where(x > DIR_TOL, 1, np.where(x < -DIR_TOL, -1, 0))


def cross_validate(visits, site_wave, truth, species, k: int = 5, seed: int = C.SEED) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Returns (metrics, cv_posterior [CAL x species x wave], cv_histories [CAL x species])."""
    cal = site_wave[(site_wave["wave"] == "W0") & (site_wave["split"] == "CAL")][["site_id", "region"]].reset_index(drop=True)
    pairs_all = O.pairs_frame(site_wave, species)
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    post_rows, hist_rows = [], []
    for fold, (tr_idx, te_idx) in enumerate(cv.split(cal, cal["region"], groups=cal["site_id"])):
        tr_sites = set(cal.iloc[tr_idx]["site_id"])
        te_sites = set(cal.iloc[te_idx]["site_id"])
        tr_truth = truth[truth["site_id"].isin(tr_sites)]
        det = fit_detection(visits[visits["site_id"].isin(tr_sites)], tr_truth, species, site_wave)
        pri = O.fit_priors(tr_truth, species, site_wave)
        pairs = pairs_all[pairs_all["site_id"].isin(te_sites)].reset_index(drop=True)
        psi0, eps, gam = pri.predict(pairs["site_id"].to_numpy(), pairs["species_id"].to_numpy())
        te_visits = visits[visits["site_id"].isin(te_sites)]  # no truth is joined to the held-out sites
        L1, L0 = O.visit_loglik(te_visits, det, pairs)
        post = O.story_posterior(L1, L0, psi0, eps, gam)
        S = O.summarise(post)
        h = pairs[["site_id", "species_id", "region", "split"]].copy()
        h["fold"] = fold
        h["p_loss"], h["p_gain"], h["p_always"], h["p_never"] = S["p_loss"], S["p_gain"], S["p_always"], S["p_never"]
        h["top_history"] = [O.STORY_LABELS[i] for i in post.argmax(1)]
        h["stories"] = [";".join(f"{x:.4f}" for x in row) for row in post]
        hist_rows.append(h)
        for t, wave in enumerate(C.WAVES):
            d = pairs[["site_id", "species_id", "region"]].copy()
            d["wave"], d["fold"], d["p_occ"] = wave, fold, S["p_occ"][:, t]
            post_rows.append(d)
    cv_post = pd.concat(post_rows, ignore_index=True)
    cv_hist = pd.concat(hist_rows, ignore_index=True)
    naive = visits[visits["usable"]].groupby(["site_id", "species_id", "wave"])["detected"].max().rename("naive_detected")
    cv_post = cv_post.merge(naive.reset_index(), on=["site_id", "species_id", "wave"], how="left").fillna({"naive_detected": 0})
    cv_post = cv_post.merge(truth, on=["site_id", "species_id", "wave"], how="left")
    return _metrics(cv_post, cv_hist, truth, species, visits), cv_post, cv_hist


def _metrics(cv_post: pd.DataFrame, cv_hist: pd.DataFrame, truth, species, visits) -> dict:
    y, p, n = cv_post["occupied"].to_numpy(), cv_post["p_occ"].to_numpy(), cv_post["naive_detected"].to_numpy()
    occ = {
        "rows": int(len(y)),
        "model": {"auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)),
                  "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), "accuracy": float(((p >= 0.5) == y).mean())},
        "naive": {"brier": float(brier_score_loss(y, n)), "accuracy": float((n == y).mean()),
                  "false_presence_rate": float(((n == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)),
                  "missed_presence_rate": float(((n == 0) & (y == 1)).sum() / max((y == 1).sum(), 1))},
    }
    bins = np.clip((p * 10).astype(int), 0, 9)
    occ["calibration"] = [{"bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}", "predicted": float(p[bins == b].mean()),
                           "observed": float(y[bins == b].mean()), "n": int((bins == b).sum())}
                          for b in range(10) if (bins == b).any()]
    # region x wave occupancy rates
    rw = cv_post.groupby(["region", "wave"]).agg(true=("occupied", "mean"), naive=("naive_detected", "mean"),
                                                model=("p_occ", "mean")).reset_index()
    region_wave = {"table": rw.to_dict(orient="records"),
                   "mae_model": float((rw["model"] - rw["true"]).abs().mean()),
                   "mae_naive": float((rw["naive"] - rw["true"]).abs().mean())}
    # trends W0 -> W3 per species x region
    g = cv_post.groupby(["species_id", "region", "wave"]).agg(true=("occupied", "mean"), naive=("naive_detected", "mean"),
                                                            model=("p_occ", "mean")).reset_index()
    w = g.pivot_table(index=["species_id", "region"], columns="wave", values=["true", "naive", "model"])
    tr = pd.DataFrame({k: w[(k, "W3")] - w[(k, "W0")] for k in ("true", "naive", "model")}).reset_index()
    dt, dn, dm = _direction(tr["true"].to_numpy()), _direction(tr["naive"].to_numpy()), _direction(tr["model"].to_numpy())
    trends = {
        "definition": f"change in share of the 20 CAL sites occupied, W0 to W3; |change| <= {DIR_TOL} counts as flat",
        "n": int(len(tr)),
        "mae_model": float((tr["model"] - tr["true"]).abs().mean()),
        "mae_naive": float((tr["naive"] - tr["true"]).abs().mean()),
        "direction_match_model": int((dm == dt).sum()),
        "direction_match_naive": int((dn == dt).sum()),
        "opposite_direction_model": int((dm * dt == -1).sum()),
        "opposite_direction_naive": int((dn * dt == -1).sum()),
        "sign_differs_naive": int((np.sign(tr["naive"].round(6)) != np.sign(tr["true"].round(6))).sum()),
        "sign_differs_model": int((np.sign(tr["model"].round(6)) != np.sign(tr["true"].round(6))).sum()),
        "table": tr.round(4).to_dict(orient="records"),
    }
    # losses and gains per site x species
    tw = truth.pivot_table(index=["site_id", "species_id"], columns="wave", values="occupied")
    tw = tw.reindex(pd.MultiIndex.from_frame(cv_hist[["site_id", "species_id"]]))
    early, late = tw[["W0", "W1"]].max(1).to_numpy(), tw[["W2", "W3"]].max(1).to_numpy()
    true_loss, true_gain = (early == 1) & (late == 0), (early == 0) & (late == 1)
    nv = visits[visits["usable"] & visits["split"].eq("CAL")]
    ne = nv[nv["wave_idx"] <= 1].groupby(["site_id", "species_id"])["detected"].max()
    nl = nv[nv["wave_idx"] >= 2].groupby(["site_id", "species_id"])["detected"].max()
    key = pd.MultiIndex.from_frame(cv_hist[["site_id", "species_id"]])
    ne, nl = ne.reindex(key).fillna(0).to_numpy(), nl.reindex(key).fillna(0).to_numpy()
    naive_loss, naive_gain = (ne == 1) & (nl == 0), (ne == 0) & (nl == 1)

    def pr(pred, truth_):
        tp = int((pred & truth_).sum())
        return {"flagged": int(pred.sum()), "correct": tp, "precision": tp / pred.sum() if pred.sum() else None,
                "recall": tp / truth_.sum() if truth_.sum() else None}

    pl, pg = cv_hist["p_loss"].to_numpy(), cv_hist["p_gain"].to_numpy()
    changes = {
        "true_losses": int(true_loss.sum()), "true_gains": int(true_gain.sum()), "pairs": int(len(true_loss)),
        "true_losses_by_region": {r: int(true_loss[cv_hist["region"].to_numpy() == r].sum()) for r in C.REGIONS},
        "loss_auc_model": float(roc_auc_score(true_loss, pl)),
        "gain_auc_model": float(roc_auc_score(true_gain, pg)),
        "loss_model_at_0.5": pr(pl >= 0.5, true_loss), "loss_naive_pattern": pr(naive_loss, true_loss),
        "gain_model_at_0.5": pr(pg >= 0.5, true_gain), "gain_naive_pattern": pr(naive_gain, true_gain),
        "expected_vs_true_losses": {"expected": float(pl.sum()), "true": int(true_loss.sum())},
        "expected_vs_true_gains": {"expected": float(pg.sum()), "true": int(true_gain.sum())},
    }
    return {"method": "5-fold cross-validation over whole CAL sites (stratified by region); each held-out fold is "
                      "predicted with models fitted on the other folds and without its truth, exactly like BLIND sites",
            "occupancy": occ, "region_wave": region_wave, "trends": trends, "changes": changes}
