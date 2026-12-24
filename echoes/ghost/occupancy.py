"""16 Stories: the exact posterior of every species' presence history at every site.

Over four waves a species at a site has only 2^4 = 16 possible true histories ("stories"), from 0000 (never there)
to 1111 (always there). For each site x species we score all 16:

    P(story | evidence) is proportional to  prior(story) x likelihood(detections | story)

prior      : psi0 (present at W0), eps (local loss between waves), gam (arrival between waves); logistic models
             learned on CAL sites from site, habitat and habitat change
likelihood : every usable visit, with the detection model: P(detect | present) or P(false alarm | absent).
             Visits with the recorder off are skipped: they carry no evidence.

Because all 16 stories are enumerated, the posterior is exact (no sampling). Intervals come from a bootstrap
over CAL sites (all models refitted on resampled sites).

p_loss : present in W0 or W1 and absent in both W2 and W3   (stories 1000, 0100, 1100)
p_gain : absent in both W0 and W1 and present in W2 or W3   (stories 0010, 0001, 0011)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import contracts as C
from .detection import GhostDetectionModel, fit_detection

STORIES = np.array([[(i >> (3 - t)) & 1 for t in range(4)] for i in range(16)], dtype=float)  # row i = z0 z1 z2 z3
STORY_LABELS = ["".join(str(int(b)) for b in row) for row in STORIES]
EARLY = STORIES[:, :2].max(1) == 1
LATE = STORIES[:, 2:].max(1) == 1
LOSS = EARLY & ~LATE
GAIN = ~EARLY & LATE
ALWAYS = STORIES.min(1) == 1
NEVER = STORIES.max(1) == 0
P_CLIP = (1e-3, 1 - 1e-3)


class PriorDesign:
    """Site and habitat features for the presence / loss / arrival models."""

    def __init__(self, species: pd.DataFrame, site_wave: pd.DataFrame):
        self.species_ids = sorted(species["species_id"])
        self.guild = species.set_index("species_id")["guild"].to_dict()
        self.guilds = sorted(set(self.guild.values()))
        sw = site_wave.set_index(["site_id", "wave"])
        self.sw = sw
        self.cols = None
        self.mean = None
        self.std = None

    def raw(self, keys: pd.DataFrame) -> pd.DataFrame:
        """keys: columns site_id, species_id, wave (the wave the probability is about), and prev_wave (or None)."""
        sw = self.sw.reindex(pd.MultiIndex.from_arrays([keys["site_id"], keys["wave"]]))
        X = {}
        sp = keys["species_id"].to_numpy()
        for s in self.species_ids:
            X[f"sp_{s}"] = (sp == s).astype(float)
        region = sw["region"].to_numpy()
        for r in C.REGIONS[1:]:
            X[f"region_{r}"] = (region == r).astype(float)
        for c in ("elevation_m", "initial_canopy", "initial_isolation", "canopy_fraction", "fragmentation",
                  "disturbance_index", "water_availability"):
            X[c] = sw[c].to_numpy(dtype=float)
        g = keys["species_id"].map(self.guild).to_numpy()
        for gu in self.guilds:
            is_g = (g == gu).astype(float)
            X[f"{gu}_canopy"] = is_g * X["canopy_fraction"]
            X[f"{gu}_disturbance"] = is_g * X["disturbance_index"]
            X[f"{gu}_water"] = is_g * X["water_availability"]
        if "prev_wave" in keys and keys["prev_wave"].notna().all():
            prev = self.sw.reindex(pd.MultiIndex.from_arrays([keys["site_id"], keys["prev_wave"]]))
            X["step_d_canopy"] = X["canopy_fraction"] - prev["canopy_fraction"].to_numpy(dtype=float)
            X["step_d_disturbance"] = X["disturbance_index"] - prev["disturbance_index"].to_numpy(dtype=float)
            X["d_canopy_total"] = sw["d_canopy"].to_numpy(dtype=float)
            X["d_disturbance_total"] = sw["d_disturbance"].to_numpy(dtype=float)
            for gu in self.guilds:
                is_g = (g == gu).astype(float)
                X[f"{gu}_step_d_canopy"] = is_g * X["step_d_canopy"]
            w = keys["wave"].str[1].astype(int).to_numpy()
            X["wave_2"] = (w == 2).astype(float)
            X["wave_3"] = (w == 3).astype(float)
        return pd.DataFrame(X, index=keys.index)

    def fit_transform(self, keys):
        R = self.raw(keys)
        self.cols, self.mean, self.std = list(R.columns), R.mean(), R.std().replace(0, 1)
        return ((R - self.mean) / self.std).to_numpy()

    def transform(self, keys):
        R = self.raw(keys)[self.cols]
        return ((R - self.mean) / self.std).to_numpy()


@dataclass
class Priors:
    d0: PriorDesign
    dt: PriorDesign
    m_psi0: LogisticRegression
    m_eps: LogisticRegression
    m_gam: LogisticRegression

    def predict(self, site_ids: np.ndarray, species_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """psi0[N], eps[N,3], gam[N,3] for every (site, species) pair."""
        k0 = pd.DataFrame({"site_id": site_ids, "species_id": species_ids, "wave": "W0"})
        psi0 = np.clip(self.m_psi0.predict_proba(self.d0.transform(k0))[:, 1], *P_CLIP)
        eps = np.zeros((len(site_ids), 3))
        gam = np.zeros((len(site_ids), 3))
        for t in range(1, 4):
            kt = pd.DataFrame({"site_id": site_ids, "species_id": species_ids, "wave": f"W{t}", "prev_wave": f"W{t - 1}"})
            X = self.dt.transform(kt)
            eps[:, t - 1] = np.clip(self.m_eps.predict_proba(X)[:, 1], *P_CLIP)
            gam[:, t - 1] = np.clip(self.m_gam.predict_proba(X)[:, 1], *P_CLIP)
        return psi0, eps, gam


def _transitions(truth: pd.DataFrame) -> pd.DataFrame:
    wide = truth.pivot_table(index=["site_id", "species_id"], columns="wave", values="occupied").reset_index()
    rows = []
    for t in range(1, 4):
        d = wide[["site_id", "species_id"]].copy()
        d["wave"], d["prev_wave"] = f"W{t}", f"W{t - 1}"
        d["prev"], d["now"] = wide[f"W{t - 1}"].to_numpy(), wide[f"W{t}"].to_numpy()
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def fit_priors(truth: pd.DataFrame, species: pd.DataFrame, site_wave: pd.DataFrame, C_reg: float = 0.3,
               site_weights: pd.Series | None = None) -> Priors:
    if site_weights is not None:
        truth = truth[truth["site_id"].isin(site_weights.index[site_weights > 0])]
    wfun = (lambda d: d["site_id"].map(site_weights).to_numpy(dtype=float)) if site_weights is not None else (lambda d: None)
    w0 = truth[truth["wave"] == "W0"].reset_index(drop=True)
    d0 = PriorDesign(species, site_wave)
    m_psi0 = LogisticRegression(C=C_reg, max_iter=3000).fit(d0.fit_transform(w0), w0["occupied"], sample_weight=wfun(w0))
    tr = _transitions(truth)
    dt = PriorDesign(species, site_wave)
    X = dt.fit_transform(tr)
    pres = (tr["prev"] == 1).to_numpy()
    m_eps = LogisticRegression(C=C_reg, max_iter=3000).fit(X[pres], 1 - tr["now"][pres], sample_weight=None if site_weights is None else wfun(tr)[pres])
    m_gam = LogisticRegression(C=C_reg, max_iter=3000).fit(X[~pres], tr["now"][~pres], sample_weight=None if site_weights is None else wfun(tr)[~pres])
    return Priors(d0, dt, m_psi0, m_eps, m_gam)


def visit_loglik(visits: pd.DataFrame, det: GhostDetectionModel, pairs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Log-likelihood of each (site, species) x wave under 'present' (L1) and 'absent' (L0). Shapes [N, 4]."""
    v = visits[visits["usable"]]
    y = v["detected"].to_numpy(dtype=float)
    pdet = det.p_detect(v).to_numpy()
    pfal = det.p_false(v).to_numpy()
    l1 = y * np.log(pdet) + (1 - y) * np.log1p(-pdet)
    l0 = y * np.log(pfal) + (1 - y) * np.log1p(-pfal)
    g = pd.DataFrame({"site_id": v["site_id"].to_numpy(), "species_id": v["species_id"].to_numpy(),
                      "wave_idx": v["wave_idx"].to_numpy(), "l1": l1, "l0": l0})
    s = g.groupby(["site_id", "species_id", "wave_idx"])[["l1", "l0"]].sum()
    idx = pd.MultiIndex.from_frame(pairs[["site_id", "species_id"]])
    L1 = np.zeros((len(pairs), 4))
    L0 = np.zeros((len(pairs), 4))
    for t in range(4):
        st = s.xs(t, level="wave_idx").reindex(idx)
        L1[:, t] = st["l1"].fillna(0).to_numpy()
        L0[:, t] = st["l0"].fillna(0).to_numpy()
    return L1, L0


def story_log_prior(psi0, eps, gam) -> np.ndarray:
    Z = STORIES
    lp = np.outer(np.log(psi0), Z[:, 0]) + np.outer(np.log1p(-psi0), 1 - Z[:, 0])
    for t in range(1, 4):
        prev, now = Z[:, t - 1], Z[:, t]
        e, g = eps[:, [t - 1]], gam[:, [t - 1]]
        lp += prev * (now * np.log1p(-e) + (1 - now) * np.log(e)) + (1 - prev) * (now * np.log(g) + (1 - now) * np.log1p(-g))
    return lp


def story_posterior(L1, L0, psi0, eps, gam) -> np.ndarray:
    """Exact posterior over the 16 stories, shape [N, 16]."""
    ll = L1 @ STORIES.T + L0 @ (1 - STORIES).T
    lp = story_log_prior(psi0, eps, gam) + ll
    lp -= lp.max(1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(1, keepdims=True)


def pairs_frame(site_wave: pd.DataFrame, species: pd.DataFrame) -> pd.DataFrame:
    s = site_wave[site_wave["wave"] == "W0"][["site_id", "region", "split"]]
    sp = species[["species_id"]]
    return s.merge(sp, how="cross").sort_values(["site_id", "species_id"]).reset_index(drop=True)


def run_once(visits, site_wave, truth, species, det=None, site_weights=None, pairs=None):
    """Fit (or reuse) the models and return (pairs, posterior[N,16])."""
    pairs = pairs_frame(site_wave, species) if pairs is None else pairs
    if det is None:
        det = fit_detection(visits, truth, species, site_wave, site_weights=site_weights)
    pri = fit_priors(truth, species, site_wave, site_weights=site_weights)
    psi0, eps, gam = pri.predict(pairs["site_id"].to_numpy(), pairs["species_id"].to_numpy())
    L1, L0 = visit_loglik(visits, det, pairs)
    return pairs, story_posterior(L1, L0, psi0, eps, gam), pri


def summarise(post: np.ndarray) -> dict[str, np.ndarray]:
    return {"p_occ": post @ STORIES, "p_loss": post[:, LOSS].sum(1), "p_gain": post[:, GAIN].sum(1),
            "p_always": post[:, ALWAYS].sum(1), "p_never": post[:, NEVER].sum(1)}


def _stratified_site_draw(sites: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    parts = []
    for _, g in sites.groupby("region"):
        parts.append(pd.Series(rng.choice(g["site_id"].to_numpy(), size=len(g), replace=True)))
    return pd.concat(parts).value_counts()


def fit_and_predict(visits, site_wave, truth, species, det: GhostDetectionModel, n_boot: int = 30,
                    seed: int = C.SEED) -> tuple[pd.DataFrame, pd.DataFrame, Priors, dict]:
    """Returns (posterior [4,800 rows], histories [1,200 rows], priors, bootstrap info). info["models"] holds the fitted
    models, the main one first and then one per bootstrap refit: model.py saves them so new sites can be answered."""
    pairs, post, pri = run_once(visits, site_wave, truth, species, det=det)
    rng = np.random.default_rng(seed)
    cal_sites = site_wave[(site_wave["wave"] == "W0") & (site_wave["split"] == "CAL")][["site_id", "region"]]
    models, boot_posts = [(det, pri)], []
    for _ in range(n_boot):
        w = _stratified_site_draw(cal_sites, rng)
        det_b = fit_detection(visits, truth, species, site_wave, site_weights=w)
        _, pb, pri_b = run_once(visits, site_wave, truth, species, det=det_b, site_weights=w, pairs=pairs)
        models.append((det_b, pri_b))
        boot_posts.append(pb)
    posterior, hist = result_tables(pairs, post, boot_posts, visits)
    return posterior, hist, pri, {"n_boot": n_boot, "post": post, "pairs": pairs, "models": models}


def result_tables(pairs: pd.DataFrame, post: np.ndarray, boot_posts: list[np.ndarray],
                  visits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The posterior and history tables from the story probabilities; the bands come from the bootstrap refits."""
    S = summarise(post)
    n_boot = len(boot_posts)
    boots = [summarise(pb) for pb in boot_posts]
    B = {k: np.stack([sb[k] for sb in boots]) for k in ("p_occ", "p_loss", "p_gain")} if n_boot else {}

    def band(key):
        if not n_boot:
            return S[key], S[key]
        return np.quantile(B[key], 0.05, axis=0), np.quantile(B[key], 0.95, axis=0)

    occ_lo, occ_hi = band("p_occ")
    loss_lo, loss_hi = band("p_loss")
    gain_lo, gain_hi = band("p_gain")

    v = visits
    det_any = v[v["usable"]].groupby(["site_id", "species_id", "wave"])["detected"].max()
    counts = v.groupby(["site_id", "species_id", "wave"]).agg(
        usable_visits=("usable", "sum"),
        off_visits=("active_minutes", lambda s: int((s == 0).sum())),
        f2_visits=("firmware", lambda s: int((s == "F2").sum())))
    rows = []
    for t, wave in enumerate(C.WAVES):
        d = pairs[["site_id", "species_id", "region", "split"]].copy()
        d["wave"] = wave
        d["p_occ"], d["p_lo"], d["p_hi"] = S["p_occ"][:, t], occ_lo[:, t], occ_hi[:, t]
        rows.append(d)
    posterior = pd.concat(rows, ignore_index=True)
    key = pd.MultiIndex.from_frame(posterior[["site_id", "species_id", "wave"]])
    posterior["naive_detected"] = det_any.reindex(key).fillna(0).astype(int).to_numpy()
    cnt = counts.reindex(key)
    for c in ("usable_visits", "off_visits", "f2_visits"):
        posterior[c] = cnt[c].fillna(0).astype(int).to_numpy()
    posterior = posterior[C.POSTERIOR_COLS].sort_values(["site_id", "species_id", "wave"]).reset_index(drop=True)

    hist = pairs[["site_id", "species_id", "region", "split"]].copy()
    hist["p_loss"], hist["p_loss_lo"], hist["p_loss_hi"] = S["p_loss"], loss_lo, loss_hi
    hist["p_gain"], hist["p_gain_lo"], hist["p_gain_hi"] = S["p_gain"], gain_lo, gain_hi
    hist["p_always"], hist["p_never"] = S["p_always"], S["p_never"]
    top = post.argmax(1)
    hist["top_history"] = [STORY_LABELS[i] for i in top]
    hist["top_history_p"] = post[np.arange(len(post)), top]
    hist["stories"] = [";".join(f"{x:.4f}" for x in row) for row in post]
    return posterior, hist[C.HISTORY_COLS]


def priors_report(pri: Priors, truth: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    """In-sample fit of the prior models on CAL (their honest held-out test is the full CV in evaluate.py)."""
    cal = pairs[pairs["split"] == "CAL"].reset_index(drop=True)
    psi0, eps, gam = pri.predict(cal["site_id"].to_numpy(), cal["species_id"].to_numpy())
    w = truth.pivot_table(index=["site_id", "species_id"], columns="wave", values="occupied")
    w = w.reindex(pd.MultiIndex.from_frame(cal[["site_id", "species_id"]]))
    out = {"psi0": {"auc_in_sample": float(roc_auc_score(w["W0"], psi0)), "mean_pred": float(psi0.mean()),
                    "true_rate": float(w["W0"].mean())}}
    e_true, e_pred, g_true, g_pred = [], [], [], []
    for t in range(1, 4):
        prev, now = w[f"W{t - 1}"].to_numpy(), w[f"W{t}"].to_numpy()
        e_true += list(1 - now[prev == 1]); e_pred += list(eps[prev == 1, t - 1])
        g_true += list(now[prev == 0]); g_pred += list(gam[prev == 0, t - 1])
    out["eps"] = {"auc_in_sample": float(roc_auc_score(e_true, e_pred)), "mean_pred": float(np.mean(e_pred)),
                  "true_rate": float(np.mean(e_true)), "brier": float(brier_score_loss(e_true, e_pred))}
    out["gam"] = {"auc_in_sample": float(roc_auc_score(g_true, g_pred)), "mean_pred": float(np.mean(g_pred)),
                  "true_rate": float(np.mean(g_true)), "brier": float(brier_score_loss(g_true, g_pred))}
    return out
