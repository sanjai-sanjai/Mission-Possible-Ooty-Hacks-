"""Partial fine-tuning and self-supervised adaptation of BioCLIP's last transformer block on cached activations.

Cached tokens are the exact input of the last block, so training the tail (last block + ln_post + proj + head) on
them is identical to fine-tuning those layers end to end with the earlier 23 blocks frozen, at about 1/24 of the
compute. Augmentation: random patch-token dropping (the same idea as PatchDropout / masked-token views).
"""
from __future__ import annotations

import time

import numpy as np


class Tail:
    """Trainable tail of the vision encoder plus an optional classification head."""

    def __init__(self, block, ln_post, proj, n_classes: int | None = None, proj_dim: int | None = None):
        import torch
        import torch.nn as nn

        self.block, self.ln_post = block, ln_post
        self.proj = nn.Parameter(proj.clone())
        for p in list(block.parameters()) + list(ln_post.parameters()):
            p.requires_grad_(True)
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, n_classes)) if n_classes else None
        self.ssl_head = nn.Sequential(nn.Linear(768, 512), nn.GELU(), nn.Linear(512, proj_dim)) if proj_dim else None
        self.torch = torch

    def modules(self):
        return [m for m in (self.block, self.ln_post, self.head, self.ssl_head) if m is not None]

    def parameters(self):
        ps = [self.proj]
        for m in self.modules():
            ps += list(m.parameters())
        return ps

    def train(self, flag=True):
        for m in self.modules():
            m.train(flag)

    def embed(self, tok):
        t = self.block(tok)
        t = self.ln_post(t)
        return t[:, 0] @ self.proj

    def state_dict(self):
        return dict(block=self.block.state_dict(), ln_post=self.ln_post.state_dict(), proj=self.proj.detach().clone(),
                    head=self.head.state_dict() if self.head else None,
                    ssl_head=self.ssl_head.state_dict() if self.ssl_head else None)

    def load_state_dict(self, d):
        self.block.load_state_dict(d["block"])
        self.ln_post.load_state_dict(d["ln_post"])
        with self.torch.no_grad():
            self.proj.copy_(d["proj"])
        if self.head and d.get("head"):
            self.head.load_state_dict(d["head"])
        if self.ssl_head and d.get("ssl_head"):
            self.ssl_head.load_state_dict(d["ssl_head"])


def drop_tokens(tok, keep: float, gen):
    """Keep the class token and a random `keep` fraction of patch tokens (positions are already encoded)."""
    import torch

    if keep >= 1.0:
        return tok
    B, L, D = tok.shape
    k = max(1, int((L - 1) * keep))
    idx = torch.argsort(torch.rand(B, L - 1, generator=gen), dim=1)[:, :k] + 1
    idx = torch.cat([torch.zeros(B, 1, dtype=torch.long), idx], 1)
    return torch.gather(tok, 1, idx[..., None].expand(-1, -1, D))


def embed_all(tail: Tail, tokens: np.ndarray, batch: int = 64) -> np.ndarray:
    import torch

    tail.train(False)
    out = []
    with torch.inference_mode():
        for i in range(0, len(tokens), batch):
            out.append(tail.embed(torch.from_numpy(tokens[i:i + batch].astype(np.float32))).numpy())
    return np.concatenate(out)


def finetune_supervised(tail: Tail, tok_tr, ytr, tok_va, yva, n: int, loss_fn, epochs: int = 3, lr_block: float = 2e-5,
                        lr_head: float = 1e-3, batch: int = 32, keep: float = 0.6, seed: int = 0, log=print) -> dict:
    import torch
    from sklearn.metrics import f1_score

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([
        dict(params=[tail.proj] + list(tail.block.parameters()) + list(tail.ln_post.parameters()), lr=lr_block),
        dict(params=list(tail.head.parameters()), lr=lr_head)], weight_decay=0.05)
    steps = epochs * int(np.ceil(len(ytr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_block, lr_head], total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(seed)
    best, best_state, hist = -1, None, []
    t0 = time.time()
    for ep in range(epochs):
        tail.train(True)
        order = rng.permutation(len(ytr))
        tl = 0.0
        for k in range(0, len(order), batch):
            b = order[k:k + batch]
            tok = drop_tokens(torch.from_numpy(tok_tr[b].astype(np.float32)), keep, gen)
            logits = tail.head(tail.embed(tok))
            l = loss_fn(logits, torch.tensor(ytr[b]))
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(tail.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += float(l) * len(b)
            if (k // batch) % 40 == 0:
                log(f"  fine-tune epoch {ep + 1}/{epochs} step {k // batch}/{len(order) // batch} loss {float(l):.3f} "
                    f"({time.time() - t0:.0f}s)")
        tail.train(False)
        ev = embed_all(tail, tok_va)
        with torch.no_grad():
            lv = tail.head(torch.from_numpy(ev)).numpy()
        f1 = f1_score(yva, lv.argmax(1), average="macro", labels=list(range(n)), zero_division=0)
        hist.append(dict(epoch=ep, train_loss=tl / len(ytr), val_macro_f1=float(f1), val_top1=float((lv.argmax(1) == yva).mean()),
                         seconds=round(time.time() - t0)))
        log(f"  fine-tune epoch {ep + 1}: val macro-F1 {f1:.4f}")
        if f1 > best:
            best = f1
            best_state = {k: (v.state_dict() if hasattr(v, "state_dict") else v) for k, v in
                          dict(s=tail.state_dict()).items()}["s"]
            best_state = {k: (({kk: vv.clone() for kk, vv in v.items()}) if isinstance(v, dict) else
                              (v.clone() if hasattr(v, "clone") else v)) for k, v in best_state.items()}
    tail.load_state_dict(best_state)
    return dict(history=hist, best_val_macro_f1=float(best), seconds=round(time.time() - t0))


def ssl_adapt(tail: Tail, tokens, epochs: int = 2, lr: float = 1e-5, lr_head: float = 1e-3, batch: int = 48,
              keep: float = 0.5, temp: float = 0.1, seed: int = 0, log=print) -> dict:
    """Self-supervised adaptation on unlabelled images: two masked-token views of each image must match each other
    (InfoNCE) among the batch. No species labels are used."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([
        dict(params=[tail.proj] + list(tail.block.parameters()) + list(tail.ln_post.parameters()), lr=lr),
        dict(params=list(tail.ssl_head.parameters()), lr=lr_head)], weight_decay=0.05)
    rng = np.random.default_rng(seed)
    hist, t0 = [], time.time()
    for ep in range(epochs):
        tail.train(True)
        order = rng.permutation(len(tokens))
        tl, nb = 0.0, 0
        for k in range(0, len(order) - batch + 1, batch):
            b = order[k:k + batch]
            tok = torch.from_numpy(tokens[b].astype(np.float32))
            z1 = F.normalize(tail.ssl_head(tail.embed(drop_tokens(tok, keep, gen))), dim=1)
            z2 = F.normalize(tail.ssl_head(tail.embed(drop_tokens(tok, keep, gen))), dim=1)
            logits = z1 @ z2.T / temp
            tgt = torch.arange(len(b))
            l = (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)) / 2
            opt.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(tail.parameters(), 1.0)
            opt.step()
            tl += float(l)
            nb += 1
            if nb % 40 == 0:
                log(f"  ssl epoch {ep + 1}/{epochs} step {nb} loss {float(l):.3f} ({time.time() - t0:.0f}s)")
        hist.append(dict(epoch=ep, loss=tl / max(1, nb), seconds=round(time.time() - t0)))
        log(f"  ssl epoch {ep + 1}: loss {tl / max(1, nb):.4f}")
    return dict(history=hist, seconds=round(time.time() - t0), images=len(tokens))
