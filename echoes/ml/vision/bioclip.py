"""BioCLIP 2 visual encoder (ViT-L/14, pretrained on TreeOfLife-200M), split so the last transformer block can be
trained on cached activations. Frozen path: blocks[0..22] -> block[23] -> ln_post -> class token -> proj."""
from __future__ import annotations

import copy
import threading

import numpy as np

from ...config import MODELS

BIOCLIP_DIR = MODELS / "bioclip2"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
SIZE = 224


class ModelUnavailable(RuntimeError):
    pass


def to_tensor(img, size: int = SIZE):
    """Resize the shortest side to `size` (bicubic), centre-crop, normalise. Returns a [3,H,W] float tensor."""
    import torch
    from PIL import Image

    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - size) // 2, (h - size) // 2
    img = img.crop((l, t, l + size, t + size))
    a = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


class BioCLIP:
    _lock = threading.Lock()
    _inst = None

    def __init__(self, device: str = "cpu"):
        import open_clip
        import torch

        w = BIOCLIP_DIR / "open_clip_model.safetensors"
        if not w.exists():
            raise ModelUnavailable(f"BioCLIP 2 weights not found at {w}; run `make setup`")
        self.device = device
        self.model = open_clip.create_model("ViT-L-14", pretrained=str(w), device=device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.visual = self.model.visual
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14")
        self.n_blocks = len(self.visual.transformer.resblocks)
        self.torch = torch

    @classmethod
    def get(cls) -> "BioCLIP":
        with cls._lock:
            if cls._inst is None:
                cls._inst = BioCLIP()
            return cls._inst

    # ---- split forward -------------------------------------------------------------------------------------
    def penultimate(self, x):
        """[B,3,224,224] -> tokens entering the last block, [B,257,1024]."""
        v = self.visual
        t = v._embeds(x.to(self.device))
        for blk in v.transformer.resblocks[:-1]:
            t = blk(t)
        return t

    def tail_modules(self):
        """Deep copies of the trainable tail: (last block, ln_post, proj)."""
        v = self.visual
        return copy.deepcopy(v.transformer.resblocks[-1]), copy.deepcopy(v.ln_post), v.proj.detach().clone()

    def finish(self, tokens, block=None, ln_post=None, proj=None, return_tokens: bool = False):
        """Tokens entering the last block -> image embedding (768). Optional replacement tail modules."""
        v = self.visual
        block = block if block is not None else v.transformer.resblocks[-1]
        ln_post = ln_post if ln_post is not None else v.ln_post
        proj = proj if proj is not None else v.proj
        t = block(tokens)
        t = ln_post(t)
        emb = t[:, 0] @ proj
        if return_tokens:
            return emb, t[:, 1:] @ proj
        return emb

    def embed(self, x):
        with self.torch.inference_mode():
            return self.finish(self.penultimate(x))

    def drop_text(self):
        """Free the text half (about half a gigabyte). Only training writes prompts; the running app never does."""
        for name in ("transformer", "token_embedding", "ln_final", "text_projection", "positional_embedding"):
            if getattr(self.model, name, None) is not None:
                setattr(self.model, name, None)
        self.tokenizer = None
        with self.torch.no_grad():  # both halves were loaded into one buffer, which is freed once nothing points into it
            for p in self.visual.parameters():
                p.data = p.data.clone()

    def encode_text(self, texts: list[str]):
        if self.tokenizer is None:
            raise ModelUnavailable("the text half of BioCLIP 2 was released to save memory (drop_text)")
        with self.torch.inference_mode():
            tok = self.tokenizer(texts).to(self.device)
            return self.model.encode_text(tok)
