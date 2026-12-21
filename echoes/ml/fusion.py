"""Multimodal fusion over a shared taxonomic label space, with species-coverage handling.

A modality only speaks about the species it was trained on. Its evidence for a covered species s is the log
likelihood ratio log p_m(s) + log |C_m| (0 when the modality is indifferent); for species it does not cover the
evidence is 0, never negative, so an audio model trained on 30 birds cannot vote against a mammal seen on camera.

Methods compared (fitted on validation data, evaluated on same-event test pairs):
  naive_average      mean of probabilities with uncovered species set to 0 (the common, flawed baseline)
  product_of_experts sum of coverage-aware evidence
  reliability        learned weights from each modality's calibrated confidence and measured quality
  feature_concat     classifier on concatenated embeddings with availability mask (modality dropout)
  attention          transformer over modality tokens with learned missing-modality tokens (modality dropout)
"""
from __future__ import annotations

import numpy as np

from .calibration import softmax


class LabelUnion:
    def __init__(self, taxa: dict[str, list[int]]):
        self.taxa = sorted(set().union(*[set(v) for v in taxa.values()]))
        self.index = {t: i for i, t in enumerate(self.taxa)}
        self.maps = {m: np.array([self.index[t] for t in v]) for m, v in taxa.items()}
        self.cover = {m: np.isin(np.arange(len(self.taxa)), self.maps[m]) for m in taxa}

    def __len__(self):
        return len(self.taxa)

    def evidence(self, m: str, logits: np.ndarray, T: float) -> np.ndarray:
        p = softmax(np.atleast_2d(logits), T)
        e = np.zeros((p.shape[0], len(self.taxa)))
        e[:, self.maps[m]] = np.log(np.clip(p, 1e-9, 1)) + np.log(p.shape[1])
        return e

    def probs(self, m: str, logits: np.ndarray, T: float) -> np.ndarray:
        p = softmax(np.atleast_2d(logits), T)
        q = np.zeros((p.shape[0], len(self.taxa)))
        q[:, self.maps[m]] = p
        return q

    def to_dict(self):
        return dict(taxa=self.taxa, cover={m: np.where(c)[0].tolist() for m, c in self.cover.items()})


def naive_average(probs: list[np.ndarray]) -> np.ndarray:
    return np.mean(probs, 0)


def product_of_experts(evid: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    w = weights or [1.0] * len(evid)
    return softmax(sum(wi * e for wi, e in zip(w, evid)))


class ReliabilityFusion:
    """fused logit(s) = sum_m w_m * evidence_m(s) + w_eco * log prior_eco(s), with
    w_m = softplus(a_m + b_m * confidence_m + c_m * quality_m). Fitted by NLL with modality dropout."""

    MODS = ("image", "audio")

    def fit(self, E: dict, F: dict, prior: np.ndarray | None, y: np.ndarray, epochs: int = 400, seed: int = 0,
            dropout: float = 0.3, l2: float = 1e-2) -> dict:
        import torch

        torch.manual_seed(seed)
        P = {m: torch.zeros(3, requires_grad=True) for m in self.MODS}
        with torch.no_grad():
            for m in self.MODS:
                P[m][0] = 0.5
        w_eco = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam(list(P.values()) + [w_eco], lr=0.05)
        Et = {m: torch.tensor(E[m], dtype=torch.float32) for m in self.MODS}
        Ft = {m: torch.tensor(F[m], dtype=torch.float32) for m in self.MODS}
        Avail = {m: torch.tensor(np.abs(E[m]).sum(1) > 0, dtype=torch.float32) for m in self.MODS}
        Pr = torch.tensor(np.log(np.clip(prior, 1e-9, 1)), dtype=torch.float32) if prior is not None else None
        yt = torch.tensor(y)
        g = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            z = 0
            for m in self.MODS:
                keep = (torch.rand(len(yt), generator=g) > dropout).float() * Avail[m]
                w = torch.nn.functional.softplus(P[m][0] + P[m][1] * Ft[m][:, 0] + P[m][2] * Ft[m][:, 1])
                z = z + (w * keep)[:, None] * Et[m]
            if Pr is not None:
                z = z + torch.nn.functional.softplus(w_eco) * Pr
            loss = torch.nn.functional.cross_entropy(z, yt) + l2 * sum((p ** 2).sum() for p in P.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.params = {m: P[m].detach().numpy().tolist() for m in self.MODS}
        self.w_eco = float(torch.nn.functional.softplus(w_eco).detach())
        return dict(params=self.params, w_eco=self.w_eco, final_loss=float(loss))

    def weights(self, m: str, conf: np.ndarray, qual: np.ndarray) -> np.ndarray:
        a, b, c = self.params[m]
        return np.log1p(np.exp(a + b * conf + c * qual))

    def __call__(self, E: dict, F: dict, prior: np.ndarray | None = None, use_eco: bool = True) -> tuple[np.ndarray, dict]:
        z, used = 0, {}
        for m in self.MODS:
            if m in E and E[m] is not None:
                w = self.weights(m, F[m][:, 0], F[m][:, 1])
                avail = (np.abs(E[m]).sum(1) > 0).astype(float)
                z = z + (w * avail)[:, None] * E[m]
                used[m] = w * avail
        if prior is not None and use_eco:
            z = z + self.w_eco * np.log(np.clip(prior, 1e-9, 1))
            used["ecology"] = np.full(len(prior), self.w_eco)
        if isinstance(z, int):
            raise ValueError("no evidence")
        return softmax(z), used

    def state(self):
        return dict(params=self.params, w_eco=self.w_eco)

    @classmethod
    def from_state(cls, d):
        r = cls()
        r.params, r.w_eco = d["params"], d["w_eco"]
        return r


def build_embedding_fusion(kind: str, d_img: int, d_aud: int, d_eco: int, n_out: int, d: int = 128):
    import torch
    import torch.nn as nn

    class Concat(nn.Module):
        def __init__(self):
            super().__init__()
            self.ni, self.na = nn.LayerNorm(d_img), nn.LayerNorm(d_aud)
            self.net = nn.Sequential(nn.Linear(d_img + d_aud + d_eco + 3, 384), nn.GELU(), nn.Dropout(0.2), nn.Linear(384, n_out))

        def forward(self, img, aud, eco, mask):
            x = torch.cat([self.ni(img) * mask[:, :1], self.na(aud) * mask[:, 1:2], eco * mask[:, 2:3], mask], 1)
            return self.net(x)

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = nn.Sequential(nn.LayerNorm(d_img), nn.Linear(d_img, d))
            self.pa = nn.Sequential(nn.LayerNorm(d_aud), nn.Linear(d_aud, d))
            self.pe = nn.Sequential(nn.Linear(d_eco, d), nn.GELU(), nn.Linear(d, d))
            self.mod = nn.Parameter(torch.randn(3, d) * 0.02)
            self.missing = nn.Parameter(torch.randn(3, d) * 0.02)
            self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            layer = nn.TransformerEncoderLayer(d, 4, 256, 0.1, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)
            self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_out))

        def forward(self, img, aud, eco, mask, return_attention: bool = False):
            t = torch.stack([self.pi(img), self.pa(aud), self.pe(eco)], 1) + self.mod[None]
            t = torch.where(mask[..., None] > 0, t, self.missing[None].expand_as(t))
            h = self.enc(torch.cat([self.cls.expand(len(t), -1, -1), t], 1))
            return self.out(h[:, 0])

    return Concat() if kind == "feature_concat" else Attention()


def train_embedding_fusion(kind, X: dict, y: np.ndarray, Xv: dict, yv: np.ndarray, n_out: int, epochs: int = 40,
                           dropout: float = 0.3, seed: int = 0, log=print) -> tuple[object, list]:
    """X: dict(img, aud, eco, mask) numpy arrays. Modality dropout keeps at least one modality per sample."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = build_embedding_fusion(kind, X["img"].shape[1], X["aud"].shape[1], X["eco"].shape[1], n_out)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    T = {k: torch.tensor(v, dtype=torch.float32) for k, v in X.items()}
    V = {k: torch.tensor(v, dtype=torch.float32) for k, v in Xv.items()}
    yt, hist, best, best_state = torch.tensor(y), [], -1, None
    for ep in range(epochs):
        m.train()
        order = rng.permutation(len(y))
        for k in range(0, len(order), 128):
            b = order[k:k + 128]
            mask = T["mask"][b].clone()
            drop = torch.tensor(rng.random(mask.shape) < dropout, dtype=torch.float32)
            new = mask * (1 - drop)
            empty = new.sum(1) == 0
            new[empty] = mask[empty]
            loss = F.cross_entropy(m(T["img"][b], T["aud"][b], T["eco"][b], new), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            acc = float((m(V["img"], V["aud"], V["eco"], V["mask"]).argmax(1).numpy() == yv).mean())
        hist.append(dict(epoch=ep, val_top1=acc, train_loss=float(loss)))
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    m.eval()
    log(f"fusion {kind}: best validation top-1 {best:.3f}")
    return m, hist


def conflict(pa: np.ndarray | None, pi: np.ndarray | None, union: LabelUnion, conf_thr: float = 0.5,
             qa: float | None = None, qi: float | None = None, q_thr: float = 0.5) -> dict:
    """Classify disagreement between audio and image evidence for one observation (probabilities over the union)."""
    if pa is None or pi is None:
        return dict(conflict=False, reason="single modality")
    ta, ti = int(pa.argmax()), int(pi.argmax())
    if ta == ti:
        return dict(conflict=False, reason="modalities agree")
    ca, ci = float(pa[ta]), float(pi[ti])
    a_ok = ca >= conf_thr and (qa is None or qa >= q_thr)
    i_ok = ci >= conf_thr and (qi is None or qi >= q_thr)
    if a_ok and i_ok:
        both_covered = union.cover["audio"][ti] and union.cover["image"][ta]
        kind = ("possibly two different animals (each modality confident about a species the other also covers)"
                if both_covered else "possibly two different animals or unrelated evidence (species outside the other modality's coverage)")
        return dict(conflict=True, kind="both_confident", reason=kind, audio_top=ta, image_top=ti, audio_conf=ca, image_conf=ci)
    if a_ok and not i_ok:
        return dict(conflict=True, kind="image_unreliable", reason="image evidence is weak or low quality; audio dominates",
                    audio_top=ta, image_top=ti, audio_conf=ca, image_conf=ci)
    if i_ok and not a_ok:
        return dict(conflict=True, kind="audio_unreliable", reason="audio evidence is weak or low quality; image dominates",
                    audio_top=ta, image_top=ti, audio_conf=ca, image_conf=ci)
    return dict(conflict=True, kind="both_weak", reason="both modalities weak and disagreeing: ambiguous",
                audio_top=ta, image_top=ti, audio_conf=ca, image_conf=ci)
