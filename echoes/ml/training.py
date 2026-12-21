"""Training utilities: heads on embeddings, imbalance-aware losses, multiple-instance learning for weakly
labelled recordings, metrics, early stopping, reproducible seeds, checkpoints with checksums and model cards."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import CKPT


def seed_all(seed: int = 0):
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def hardware() -> dict:
    import psutil
    import torch

    return dict(cpu=platform.processor(), cores=psutil.cpu_count(logical=False), threads=psutil.cpu_count(),
                ram_gb=round(psutil.virtual_memory().total / 2 ** 30, 1), torch=torch.__version__,
                cuda=torch.cuda.is_available(), device=device(), os=platform.platform())


# ------------------------------------------------------------------ losses ------------------------------------------
def class_weights(y: np.ndarray, n: int, kind: str = "inverse", beta: float = 0.999) -> np.ndarray:
    counts = np.bincount(y[y >= 0], minlength=n).astype(float)
    counts = np.maximum(counts, 1)
    if kind == "inverse":
        w = 1.0 / counts
    elif kind == "class_balanced":  # Cui et al. 2019, effective number of samples
        w = (1 - beta) / (1 - beta ** counts)
    else:
        w = np.ones(n)
    return w / w.mean()


def make_loss(kind: str, n: int, y: np.ndarray, gamma: float = 2.0):
    import torch
    import torch.nn.functional as F

    if kind == "ce":
        w = None
    elif kind in ("ce_weighted", "focal_weighted"):
        w = torch.tensor(class_weights(y, n, "inverse"), dtype=torch.float32)
    elif kind in ("class_balanced", "focal_cb"):
        w = torch.tensor(class_weights(y, n, "class_balanced"), dtype=torch.float32)
    elif kind == "focal":
        w = None
    else:
        raise ValueError(kind)

    def loss(logits, target):
        ce = F.cross_entropy(logits, target, weight=w, reduction="none")
        if kind.startswith("focal"):
            pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))
            ce = (1 - pt) ** gamma * ce
        return ce.mean()

    return loss


# ------------------------------------------------------------------ heads -------------------------------------------
def make_head(d_in: int, n_out: int, hidden: int = 0, dropout: float = 0.1):
    import torch.nn as nn

    if hidden:
        return nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(dropout), nn.Linear(d_in, hidden), nn.GELU(),
                             nn.Dropout(dropout), nn.Linear(hidden, n_out))
    return nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(dropout), nn.Linear(d_in, n_out))


class HierHead:
    """Species head plus genus, family and order heads sharing the input. Used to place unfamiliar observations in
    the taxonomy ("probably a kind of parrot") without naming a species."""

    @staticmethod
    def build(d_in, sizes: dict, dropout=0.1):
        import torch.nn as nn

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(d_in)
                self.drop = nn.Dropout(dropout)
                self.heads = nn.ModuleDict({k: nn.Linear(d_in, v) for k, v in sizes.items()})

            def forward(self, x):
                h = self.drop(self.norm(x))
                return {k: m(h) for k, m in self.heads.items()}

        return M()


# ------------------------------------------------------------------ metrics -----------------------------------------
def cls_metrics(y: np.ndarray, logits: np.ndarray, n: int) -> dict:
    from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

    p = logits.argmax(1)
    top5 = np.argsort(-logits, 1)[:, :5]
    m = dict(n=int(len(y)), top1=float((p == y).mean()), top5=float(np.mean([y[i] in top5[i] for i in range(len(y))])),
             macro_f1=float(f1_score(y, p, average="macro", labels=list(range(n)), zero_division=0)),
             micro_f1=float(f1_score(y, p, average="micro", labels=list(range(n)), zero_division=0)),
             balanced_accuracy=float(balanced_accuracy_score(y, p)))
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=list(range(n)), zero_division=0)
    m["per_class"] = dict(precision=pr.round(4).tolist(), recall=rc.round(4).tolist(), f1=f1.round(4).tolist(),
                          support=sup.tolist())
    return m


def confusion(y, p, n) -> list:
    from sklearn.metrics import confusion_matrix

    return confusion_matrix(y, p, labels=list(range(n))).tolist()


def bootstrap_ci(values_fn, groups: np.ndarray, n_boot: int = 300, seed: int = 0) -> tuple[float, float]:
    """Group-aware bootstrap: resample whole observer groups, recompute the metric, return the 95% interval."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([pos[g] for g in pick])
        try:
            vals.append(values_fn(idx))
        except Exception:
            continue
    if not vals:
        return (float("nan"), float("nan"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ------------------------------------------------------------------ fitting -----------------------------------------
@dataclass
class FitResult:
    model: object
    history: list = field(default_factory=list)
    best_epoch: int = 0
    seconds: float = 0.0


def fit_classifier(Xtr, ytr, Xva, yva, n: int, loss: str = "ce", sampler: bool = False, hidden: int = 0,
                   epochs: int = 60, lr: float = 2e-3, wd: float = 1e-3, batch: int = 128, seed: int = 0,
                   patience: int = 10, dropout: float = 0.1) -> FitResult:
    import torch
    from sklearn.metrics import f1_score

    seed_all(seed)
    t0 = time.time()
    Xtr_t, ytr_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    model = make_head(Xtr.shape[1], n, hidden, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lf = make_loss(loss, n, ytr)
    if sampler:
        w = 1.0 / np.bincount(ytr, minlength=n)[ytr]
        samp = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(ytr), replacement=True)
        dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr_t, ytr_t), batch_size=batch, sampler=samp)
    else:
        dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr_t, ytr_t), batch_size=batch, shuffle=True)
    best, best_state, best_ep, bad, hist = -1, None, 0, 0, []
    for ep in range(epochs):
        model.train()
        tl = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            l = lf(model(xb), yb)
            l.backward()
            opt.step()
            tl += float(l) * len(xb)
        sched.step()
        model.eval()
        with torch.no_grad():
            lv = model(Xva_t)
            vloss = float(torch.nn.functional.cross_entropy(lv, torch.tensor(yva)))
            f1 = f1_score(yva, lv.argmax(1).numpy(), average="macro", labels=list(range(n)), zero_division=0)
        hist.append(dict(epoch=ep, train_loss=tl / len(ytr), val_loss=vloss, val_macro_f1=float(f1)))
        if f1 > best + 1e-4:
            best, best_ep, bad = f1, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return FitResult(model=model, history=hist, best_epoch=best_ep, seconds=time.time() - t0)


def predict(model, X, batch: int = 4096) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            r = model(torch.tensor(X[i:i + batch], dtype=torch.float32))
            out.append(r if isinstance(r, dict) else r.numpy())
    if isinstance(out[0], dict):
        return {k: np.concatenate([o[k].numpy() for o in out]) for k in out[0]}
    return np.concatenate(out)


# ------------------------------------------------------------------ MIL for recordings --------------------------------
def pool_bag(logits, kind: str = "lse", r: float = 5.0):
    """Recording-level logit from window logits: max, mean, or log-sum-exp (a smooth max)."""
    import torch

    if kind == "max":
        return logits.max(0).values
    if kind == "mean":
        return logits.mean(0)
    return torch.logsumexp(r * logits, 0) / r - np.log(logits.shape[0]) / r


def fit_mil(bags_tr, Ytr, bags_va, Yva, n_out: int, pool: str = "lse", loss: str = "bce", epochs: int = 40,
            lr: float = 2e-3, wd: float = 1e-3, seed: int = 0, patience: int = 8, hidden: int = 0,
            extra_tr=None, metric=None) -> FitResult:
    """Multiple-instance learning with sigmoid outputs: each recording is a bag of 5 s windows; a label means the
    sound occurs somewhere in the recording. `Ytr` is a [n_bags, n_out] 0/1 matrix (multi-label)."""
    import torch
    import torch.nn.functional as F

    seed_all(seed)
    t0 = time.time()
    d = bags_tr[0].shape[1]
    model = make_head(d, n_out, hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    T = [torch.tensor(b, dtype=torch.float32) for b in bags_tr]
    V = [torch.tensor(b, dtype=torch.float32) for b in bags_va]
    Yt = torch.tensor(Ytr, dtype=torch.float32)
    pos = Yt.sum(0)
    pos_weight = ((len(Yt) - pos) / pos.clamp(min=1)).clamp(max=50)
    best, best_state, best_ep, bad, hist = -1e9, None, 0, 0, []
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(T))
        tl = 0.0
        for k in range(0, len(order), 32):
            opt.zero_grad()
            outs = torch.stack([pool_bag(model(T[i]), pool) for i in order[k:k + 32]])
            tgt = Yt[order[k:k + 32]]
            if loss == "focal":
                p = torch.sigmoid(outs)
                pt = p * tgt + (1 - p) * (1 - tgt)
                l = ((1 - pt) ** 2 * F.binary_cross_entropy_with_logits(outs, tgt, reduction="none")).mean()
            else:
                l = F.binary_cross_entropy_with_logits(outs, tgt, pos_weight=pos_weight)
            l.backward()
            opt.step()
            tl += float(l)
        model.eval()
        with torch.no_grad():
            vo = torch.stack([pool_bag(model(b), pool) for b in V]).numpy()
        score = metric(Yva, vo) if metric else -float(F.binary_cross_entropy_with_logits(torch.tensor(vo), torch.tensor(Yva, dtype=torch.float32)))
        hist.append(dict(epoch=ep, train_loss=tl, val_score=float(score)))
        if score > best + 1e-5:
            best, best_ep, bad = score, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return FitResult(model=model, history=hist, best_epoch=best_ep, seconds=time.time() - t0)


def bag_logits(model, bags, pool: str = "lse") -> tuple[np.ndarray, list]:
    """Recording-level logits and the per-window logits (for localisation)."""
    import torch

    rec, wins = [], []
    with torch.no_grad():
        for b in bags:
            w = model(torch.tensor(b, dtype=torch.float32))
            wins.append(w.numpy())
            rec.append(pool_bag(w, pool).numpy())
    return np.stack(rec), wins


# ------------------------------------------------------------------ checkpoints --------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_checkpoint(name: str, version: str, state: dict, card: dict) -> dict:
    """Save weights + metadata under checkpoints/<name>/<version>/, with a checksum and a model card."""
    import torch

    d = CKPT / name / version
    d.mkdir(parents=True, exist_ok=True)
    torch.save(state, d / "model.pt")
    card = dict(card, name=name, version=version, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                sha256=sha256_file(d / "model.pt"), hardware=hardware())
    (d / "card.json").write_text(json.dumps(card, indent=1, default=str), encoding="utf8")
    return card


def load_checkpoint(name: str, version: str):
    import torch

    d = CKPT / name / version
    p = d / "model.pt"
    if not p.exists():
        raise FileNotFoundError(f"checkpoint {name}/{version} not found")
    card = json.loads((d / "card.json").read_text(encoding="utf8"))
    if sha256_file(p) != card.get("sha256"):
        raise RuntimeError(f"checkpoint {name}/{version} failed its checksum")
    return torch.load(p, map_location="cpu", weights_only=False), card
