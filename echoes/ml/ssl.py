"""Self-supervised representation learning on unlabelled observations.

Acoustic (COLA-style): an adapter on frozen Perch embeddings learns that two windows from the same recording belong
together, against windows from other recordings (InfoNCE). No species labels are used.

Cross-modal: projections of image and audio embeddings into a shared space with a symmetric contrastive loss.
Same-event pairs (one iNaturalist observation with a photo and a recording) are kept apart from species-level pairs
(any photo and any recording of the same species); the two are trained and reported separately.
"""
from __future__ import annotations

import time

import numpy as np


def _mlp(d_in, d_hidden, d_out):
    import torch.nn as nn

    return nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


class AudioSSL:
    def __init__(self, d_in=1536, d_rep=512, d_proj=128):
        self.adapter = _mlp(d_in, 1024, d_rep)
        self.head = _mlp(d_rep, 512, d_proj)

    def fit(self, bags: list[np.ndarray], epochs: int = 30, batch: int = 256, lr: float = 1e-3, temp: float = 0.1,
            seed: int = 0, log=print) -> dict:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        multi = [b for b in bags if len(b) >= 2]
        params = list(self.adapter.parameters()) + list(self.head.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        hist, t0 = [], time.time()
        for ep in range(epochs):
            order = rng.permutation(len(multi))
            tl, nb = 0.0, 0
            for k in range(0, len(order) - 8, batch):
                sel = order[k:k + batch]
                a, b = [], []
                for i in sel:
                    w = rng.choice(len(multi[i]), 2, replace=False)
                    a.append(multi[i][w[0]])
                    b.append(multi[i][w[1]])
                za = F.normalize(self.head(self.adapter(torch.tensor(np.stack(a)))), dim=1)
                zb = F.normalize(self.head(self.adapter(torch.tensor(np.stack(b)))), dim=1)
                logits = za @ zb.T / temp
                tgt = torch.arange(len(sel))
                l = (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)) / 2
                opt.zero_grad()
                l.backward()
                opt.step()
                tl += float(l)
                nb += 1
            hist.append(dict(epoch=ep, loss=tl / max(1, nb)))
        log(f"audio SSL: {len(multi)} multi-window recordings, final loss {hist[-1]['loss']:.3f}")
        return dict(history=hist, recordings=len(multi), seconds=round(time.time() - t0))

    def transform(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.adapter.eval()
        with torch.no_grad():
            return self.adapter(torch.tensor(X, dtype=torch.float32)).numpy()

    def state(self):
        return dict(adapter=self.adapter.state_dict(), head=self.head.state_dict())


class CrossModal:
    def __init__(self, d_img=768, d_aud=1536, d=256):
        import torch

        self.fi = _mlp(d_img, 512, d)
        self.fa = _mlp(d_aud, 512, d)
        self.logit_scale = torch.nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def fit(self, img: np.ndarray, aud: np.ndarray, epochs: int = 200, batch: int = 64, lr: float = 1e-3, seed: int = 0,
            groups: np.ndarray | None = None, log=print) -> dict:
        """img[i] and aud[i] form a positive pair. `groups` (e.g. species) prevents same-group in-batch negatives."""
        import torch
        import torch.nn.functional as F

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        params = list(self.fi.parameters()) + list(self.fa.parameters()) + [self.logit_scale]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
        I, A = torch.tensor(img, dtype=torch.float32), torch.tensor(aud, dtype=torch.float32)
        hist = []
        for ep in range(epochs):
            order = rng.permutation(len(I))
            tl = 0.0
            for k in range(0, len(order), batch):
                b = order[k:k + batch]
                if len(b) < 4:
                    continue
                zi = F.normalize(self.fi(I[b]), dim=1)
                za = F.normalize(self.fa(A[b]), dim=1)
                logits = self.logit_scale.exp().clamp(max=100) * zi @ za.T
                if groups is not None:  # pairs of the same species are not negatives of each other
                    g = torch.tensor(groups[b])
                    same = (g[:, None] == g[None, :]) & ~torch.eye(len(b), dtype=torch.bool)
                    logits = logits.masked_fill(same, -1e4)
                tgt = torch.arange(len(b))
                l = (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)) / 2
                opt.zero_grad()
                l.backward()
                opt.step()
                tl += float(l)
            hist.append(dict(epoch=ep, loss=tl))
        return dict(history=hist[-5:], pairs=len(I))

    def embed(self, img=None, aud=None):
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            zi = F.normalize(self.fi(torch.tensor(img, dtype=torch.float32)), dim=1).numpy() if img is not None else None
            za = F.normalize(self.fa(torch.tensor(aud, dtype=torch.float32)), dim=1).numpy() if aud is not None else None
        return zi, za

    def state(self):
        return dict(fi=self.fi.state_dict(), fa=self.fa.state_dict(), logit_scale=float(self.logit_scale))


def knn_accuracy(train_X, train_y, test_X, test_y, k: int = 5) -> float:
    a = train_X / (np.linalg.norm(train_X, axis=1, keepdims=True) + 1e-9)
    b = test_X / (np.linalg.norm(test_X, axis=1, keepdims=True) + 1e-9)
    s = b @ a.T
    nn = np.argsort(-s, 1)[:, :k]
    pred = [np.bincount(train_y[r], minlength=train_y.max() + 1).argmax() for r in nn]
    return float(np.mean(np.array(pred) == test_y))


def few_shot_accuracy(X, y, shots: int, episodes: int = 50, seed: int = 0) -> float:
    """Prototype classifier from `shots` examples per class, tested on the rest (classes with enough examples)."""
    rng = np.random.default_rng(seed)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    classes = [c for c in np.unique(y) if (y == c).sum() > shots]
    accs = []
    for _ in range(episodes):
        protos, test_idx, test_lab = [], [], []
        for c in classes:
            idx = rng.permutation(np.where(y == c)[0])
            protos.append(Xn[idx[:shots]].mean(0))
            test_idx += idx[shots:].tolist()
            test_lab += [len(protos) - 1] * (len(idx) - shots)
        P = np.stack(protos)
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        pred = (Xn[test_idx] @ P.T).argmax(1)
        accs.append(np.mean(pred == np.array(test_lab)))
    return float(np.mean(accs))


def clustering_quality(X, y) -> dict:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    k = len(np.unique(y))
    lab = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(Xn)
    return dict(ari=float(adjusted_rand_score(y, lab)), nmi=float(normalized_mutual_info_score(y, lab)), k=int(k))
