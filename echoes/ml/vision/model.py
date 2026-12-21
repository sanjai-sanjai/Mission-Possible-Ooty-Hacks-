"""The registered (champion) visual recogniser, loaded for evaluation and live inference.

Inputs are BioCLIP 2 penultimate tokens, so the same code serves cached dataset observations and new uploads.
Outputs: species logits in the champion's embedding space, the frozen BioCLIP embedding (used by the hierarchical
taxonomy heads and the zero-shot reference), and explanations via the trainable tail.
"""
from __future__ import annotations

import threading

import numpy as np

from ..data import LabelSpace
from ..registry import champion
from ..training import HierHead, load_checkpoint, make_head
from .bioclip import BioCLIP, ModelUnavailable, to_tensor


class VisionModel:
    _cache: dict = {}
    _lock = threading.Lock()

    @classmethod
    def get(cls, version: str | None = None) -> "VisionModel":
        version = version or champion("vision-species")
        if not version:
            raise ModelUnavailable("no vision-species model is registered; run `make train-vision`")
        with cls._lock:
            if version not in cls._cache:
                cls._cache = {version: VisionModel(version)}  # keep one version in memory
            return cls._cache[version]

    def __init__(self, version: str):
        import torch

        from .finetune import Tail

        st, card = load_checkpoint("vision-species", version)
        self.version, self.card, self.torch = version, card, torch
        self.labels = LabelSpace.from_json(st["labels"])
        self.n = len(self.labels.taxa)
        self.T = float(st["temperature"])
        self.qhat = float(st["conformal_qhat"])
        self.kind = st["kind"]
        self.probe = make_head(768, self.n, st["probe_hidden"])
        self.probe.load_state_dict(st["probe_state"])
        self.probe.eval()
        self.hier = HierHead.build(768, st["hier_sizes"])
        self.hier.load_state_dict(st["hier_state"])
        self.hier.eval()
        self.hier_labels = st["hier_labels"]
        self.zs_text = np.asarray(st["zero_shot_text"], np.float32)
        self.bc = BioCLIP.get()
        self.tail = None
        if self.kind == "finetuned_tail":
            blk, lnp, proj = self.bc.tail_modules()
            self.tail = Tail(blk, lnp, proj, n_classes=self.n)
            self.tail.load_state_dict(st["tail_state"])
            self.tail.train(False)

    # ---- forward pieces ------------------------------------------------------------------------------------------
    def tokens(self, images) -> "np.ndarray":
        """PIL images -> penultimate tokens [B,257,1024] (float32 tensor)."""
        x = self.torch.stack([to_tensor(im) for im in images])
        with self.torch.inference_mode():
            return self.bc.penultimate(x)

    def from_tokens(self, tok) -> dict:
        """tokens [B,257,1024] -> logits, champion embedding, frozen embedding, hierarchy logits."""
        torch = self.torch
        tok = torch.as_tensor(tok, dtype=torch.float32)
        with torch.inference_mode():
            frozen = self.bc.finish(tok)
            if self.tail is not None:
                emb = self.tail.embed(tok)
                logits = self.tail.head(emb)
            else:
                emb = frozen
                logits = self.probe(frozen)
            hier = self.hier(frozen)
        return dict(logits=logits.numpy(), emb=emb.numpy(), frozen=frozen.numpy(),
                    hier={k: v.numpy() for k, v in hier.items()})

    def from_frozen(self, frozen: np.ndarray) -> dict:
        """Cached frozen embeddings -> outputs (valid only for the frozen-probe champion)."""
        if self.tail is not None:
            raise ValueError("the champion uses a fine-tuned tail; token inputs are required")
        torch = self.torch
        with torch.inference_mode():
            f = torch.as_tensor(frozen, dtype=torch.float32)
            return dict(logits=self.probe(f).numpy(), emb=frozen, frozen=frozen,
                        hier={k: v.numpy() for k, v in self.hier(f).items()})

    def taxonomy(self, hier: dict, i: int) -> dict:
        """Most likely genus, family and order for row i, with probabilities (used for unfamiliar observations)."""
        from ..calibration import softmax

        out = {}
        for lv in ("genus", "family", "order"):
            p = softmax(hier[lv][i:i + 1])[0]
            k = int(p.argmax())
            out[lv] = dict(name=self.hier_labels[lv][k], probability=float(p[k]))
        return out

    # ---- explanation ----------------------------------------------------------------------------------------------
    def explain(self, tok, cls: int, steps: int = 8) -> dict:
        """Patch relevance for class `cls`: integrated gradients on the tokens entering the last block (baseline = the
        image's own mean token, so position information is kept), checked by a deletion test: removing the most
        relevant patches should lower the class logit more than removing random patches."""
        torch = self.torch
        tok = torch.as_tensor(tok[:1], dtype=torch.float32)
        base = tok.mean(1, keepdim=True).expand_as(tok)

        def logit(t):
            if self.tail is not None:
                return self.tail.head(self.tail.embed(t))[:, cls]
            return self.probe(self.bc.finish(t))[:, cls]

        grads = torch.zeros_like(tok)
        for a in np.linspace(1 / steps, 1, steps):
            t = (base + float(a) * (tok - base)).detach().requires_grad_(True)
            with torch.enable_grad():
                l = logit(t).sum()
                g, = torch.autograd.grad(l, t)
            grads += g / steps
        attr = ((tok - base) * grads).sum(-1)[0, 1:]  # per patch
        rel = attr.detach().numpy().reshape(16, 16)
        with torch.inference_mode():
            full = float(logit(tok)[0])
            order = np.argsort(-attr.numpy())
            k = 26  # 10% of 256 patches
            rng = np.random.default_rng(0)

            def without(idx):
                keep = np.setdiff1d(np.arange(256), idx) + 1
                keep = np.r_[0, keep]
                return float(logit(tok[:, keep])[0])

            top_drop = full - without(order[:k])
            rand_drop = float(np.mean([full - without(rng.choice(256, k, replace=False)) for _ in range(5)]))
        return dict(patch_relevance=rel.tolist(), method="integrated gradients on last-block input tokens (8 steps)",
                    deletion_test=dict(logit=full, drop_top10pct=top_drop, drop_random10pct=rand_drop,
                                       faithful=bool(top_drop > rand_drop)))
