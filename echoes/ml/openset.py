"""Open-set recognition: novelty scores from logits and learned embeddings, thresholds calibrated on held-out
unknown-validation species, and the evaluation measures (AUROC, AUPR, FPR@95TPR, OSCR, unknown P/R/F1)."""
from __future__ import annotations

import numpy as np

from .calibration import softmax


def _l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


class NoveltyScorer:
    """Fitted on training embeddings and labels. Every score is "higher = more novel"."""

    METHODS = ["msp", "entropy", "energy", "max_logit", "mahalanobis", "prototype", "knn"]

    def fit(self, emb: np.ndarray, y: np.ndarray, n: int, k: int = 10, T: float = 1.0):
        z = _l2(emb)
        self.k, self.T, self.n = k, T, n
        self.train = z.astype(np.float32)
        self.mu = np.stack([z[y == c].mean(0) if (y == c).any() else np.zeros(z.shape[1]) for c in range(n)])
        self.proto = _l2(self.mu)
        cen = z - self.mu[y]
        cov = cen.T @ cen / max(1, len(z) - n)
        cov += np.eye(cov.shape[0]) * (1e-3 * np.trace(cov) / cov.shape[0])  # shrinkage
        self.prec = np.linalg.inv(cov).astype(np.float32)
        return self

    def scores(self, logits: np.ndarray, emb: np.ndarray) -> dict:
        p = softmax(logits, self.T)
        z = _l2(emb).astype(np.float32)
        out = dict(msp=1 - p.max(1), entropy=-(p * np.log(p + 1e-12)).sum(1),
                   energy=-self.T * np.log(np.exp(logits / self.T - (logits / self.T).max(1, keepdims=True)).sum(1))
                   - logits.max(1), max_logit=-logits.max(1))
        # (z - mu)' P (z - mu) for every picture and class, multiplied out so that it needs matrix products only
        zd, mu = z.astype(np.float64), self.mu.astype(np.float64)
        P = (self.prec.astype(np.float64) + self.prec.astype(np.float64).T) / 2
        Pm = P @ mu.T
        maha = np.einsum("nd,nd->n", zd @ P, zd)[:, None] - 2 * zd @ Pm + np.einsum("cd,dc->c", mu, Pm)[None]
        out["mahalanobis"] = maha.min(1).astype(np.float32)
        out["prototype"] = 1 - (z @ self.proto.T).max(1)
        sims = z @ self.train.T
        kk = min(self.k, sims.shape[1])
        out["knn"] = 1 - np.sort(sims, 1)[:, -kk:].mean(1)
        return out

    def nearest_known(self, emb: np.ndarray, top: int = 3) -> tuple[np.ndarray, np.ndarray]:
        s = _l2(emb) @ self.proto.T
        idx = np.argsort(-s, 1)[:, :top]
        return idx, np.take_along_axis(s, idx, 1)


class RankEnsemble:
    """Average of empirical-CDF-normalised scores (fitted on validation knowns) for a chosen set of methods."""

    def fit(self, val_scores: dict, methods: list[str]):
        self.methods = methods
        self.ref = {m: np.sort(val_scores[m]) for m in methods}
        return self

    def __call__(self, scores: dict) -> np.ndarray:
        return np.mean([np.searchsorted(self.ref[m], scores[m]) / len(self.ref[m]) for m in self.methods], 0)


def auroc(known_s, unk_s) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.zeros(len(known_s)), np.ones(len(unk_s))]
    return float(roc_auc_score(y, np.r_[known_s, unk_s]))


def aupr(known_s, unk_s) -> float:
    from sklearn.metrics import average_precision_score

    y = np.r_[np.zeros(len(known_s)), np.ones(len(unk_s))]
    return float(average_precision_score(y, np.r_[known_s, unk_s]))


def fpr_at_tpr(known_s, unk_s, tpr: float = 0.95) -> float:
    """FPR@95TPR with knowns as the positive class: the fraction of unknowns accepted when 95% of knowns are."""
    thr = np.quantile(known_s, tpr)
    return float(np.mean(unk_s <= thr))


def oscr(known_s, known_correct, unk_s) -> float:
    """Open-set classification rate: area under correct-classification-rate vs false-positive-rate."""
    thr = np.unique(np.r_[known_s, unk_s])
    ccr = [np.mean((known_s <= t) & known_correct) for t in thr]
    fpr = [np.mean(unk_s <= t) for t in thr]
    o = np.argsort(fpr)
    return float(np.trapz(np.array(ccr)[o], np.array(fpr)[o]))


def choose_threshold(known_val, unk_val, target_tpr: float | None = None) -> dict:
    """Threshold from validation knowns and validation unknowns (never test species). Default: Youden's J."""
    if target_tpr is not None:
        t = float(np.quantile(known_val, target_tpr))
    else:
        cand = np.unique(np.r_[known_val, unk_val])
        j = [np.mean(known_val <= c) + np.mean(unk_val > c) - 1 for c in cand]
        t = float(cand[int(np.argmax(j))])
    return dict(threshold=t, known_acceptance=float(np.mean(known_val <= t)), unknown_rejection=float(np.mean(unk_val > t)))


def evaluate(known_s, known_correct, unk_s, threshold: float) -> dict:
    from sklearn.metrics import f1_score, precision_score, recall_score

    y = np.r_[np.zeros(len(known_s)), np.ones(len(unk_s))]
    pred = (np.r_[known_s, unk_s] > threshold).astype(int)
    return dict(auroc=auroc(known_s, unk_s), aupr=aupr(known_s, unk_s), fpr95=fpr_at_tpr(known_s, unk_s),
                oscr=oscr(known_s, known_correct, unk_s), unknown_precision=float(precision_score(y, pred, zero_division=0)),
                unknown_recall=float(recall_score(y, pred, zero_division=0)), unknown_f1=float(f1_score(y, pred, zero_division=0)),
                known_rejection_rate=float(np.mean(known_s > threshold)),
                accepted_known_accuracy=float(known_correct[known_s <= threshold].mean()) if (known_s <= threshold).any() else None,
                n_known=int(len(known_s)), n_unknown=int(len(unk_s)))
