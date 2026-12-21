"""Confidence calibration and uncertainty: temperature scaling, Platt and isotonic scaling, split-conformal
prediction sets, and the measures to check them (ECE, Brier, NLL, reliability bins, risk-coverage)."""
from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1))))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single temperature minimising validation NLL (grid then golden-section refinement)."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 120))
    vals = [nll(softmax(logits, t), y) for t in grid]
    t = grid[int(np.argmin(vals))]
    lo, hi = t / 1.2, t * 1.2
    for _ in range(40):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if nll(softmax(logits, m1), y) < nll(softmax(logits, m2), y):
            hi = m2
        else:
            lo = m1
    return float((lo + hi) / 2)


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> tuple[float, list]:
    edges = np.linspace(0, 1, bins + 1)
    e, table = 0.0, []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            table.append(dict(lo=float(edges[i]), hi=float(edges[i + 1]), n=0, conf=None, acc=None))
            continue
        acc, cf = float(correct[m].mean()), float(conf[m].mean())
        e += m.mean() * abs(acc - cf)
        table.append(dict(lo=float(edges[i]), hi=float(edges[i + 1]), n=int(m.sum()), conf=cf, acc=acc))
    return float(e), table


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    oh = np.zeros_like(probs)
    oh[np.arange(len(y)), y] = 1
    return float(np.mean(np.sum((probs - oh) ** 2, 1)))


def calibration_report(logits: np.ndarray, y: np.ndarray, T: float) -> dict:
    out = {}
    for name, t in (("uncalibrated", 1.0), ("temperature", T)):
        p = softmax(logits, t)
        conf, pred = p.max(1), p.argmax(1)
        e, table = ece(conf, (pred == y).astype(float))
        out[name] = dict(ece=e, brier=brier(p, y), nll=nll(p, y), reliability=table)
    out["temperature"]["T"] = T
    return out


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> dict:
    """Selective prediction: accept the most confident first; error rate as coverage grows. AURC summarises it."""
    o = np.argsort(-conf)
    c = correct[o].astype(float)
    cov = np.arange(1, len(c) + 1) / len(c)
    risk = 1 - np.cumsum(c) / np.arange(1, len(c) + 1)
    pts = [dict(coverage=float(cov[i]), risk=float(risk[i]), threshold=float(conf[o][i]))
           for i in np.linspace(0, len(c) - 1, 21).astype(int)]
    return dict(aurc=float(np.mean(risk)), curve=pts)


class Platt:
    def fit(self, s, y):
        from sklearn.linear_model import LogisticRegression

        self.m = LogisticRegression(C=1e4).fit(np.asarray(s).reshape(-1, 1), y)
        return self

    def __call__(self, s):
        return self.m.predict_proba(np.asarray(s).reshape(-1, 1))[:, 1]


class Isotonic:
    def fit(self, s, y):
        from sklearn.isotonic import IsotonicRegression

        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
        return self

    def __call__(self, s):
        return self.m.predict(s)


def binary_calibration_compare(s_val, y_val, s_test, y_test) -> dict:
    """Platt vs isotonic for a binary score (for example the biological-activity detector)."""
    out = {}
    for name, cal in (("platt", Platt()), ("isotonic", Isotonic())):
        cal.fit(s_val, y_val)
        p = np.clip(cal(s_test), 1e-6, 1 - 1e-6)
        e, table = ece(np.maximum(p, 1 - p), ((p >= 0.5) == y_test).astype(float))
        out[name] = dict(ece=e, brier=float(np.mean((p - y_test) ** 2)),
                         nll=float(-np.mean(y_test * np.log(p) + (1 - y_test) * np.log(1 - p))), reliability=table)
    return out


def conformal_threshold(probs_val: np.ndarray, y_val: np.ndarray, alpha: float = 0.1) -> float:
    """Split-conformal (least ambiguous set-valued classifier): score = 1 - p(true class). Exchangeability between
    validation and test observations is assumed; the group-aware split makes that assumption reasonable."""
    s = 1 - probs_val[np.arange(len(y_val)), y_val]
    n = len(s)
    q = np.ceil((n + 1) * (1 - alpha)) / n
    return float(np.quantile(s, min(q, 1.0), method="higher"))


def conformal_sets(probs: np.ndarray, qhat: float) -> list[list[int]]:
    return [list(np.where(1 - p <= qhat)[0]) for p in probs]


def conformal_report(probs_test, y_test, qhat) -> dict:
    sets = conformal_sets(probs_test, qhat)
    cover = np.mean([y_test[i] in s for i, s in enumerate(sets)])
    size = np.array([len(s) for s in sets])
    return dict(coverage=float(cover), mean_set_size=float(size.mean()), singleton_rate=float((size == 1).mean()),
                empty_rate=float((size == 0).mean()), qhat=qhat)
