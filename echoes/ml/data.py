"""Assemble model-ready arrays from the canonical table, the frozen split manifest and cached embeddings."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..config import PROCESSED, RAW, SPLITS


@lru_cache(maxsize=1)
def observations():
    import pandas as pd

    df = pd.read_parquet(PROCESSED / "observations.parquet")
    sp = pd.read_csv(SPLITS / "observations.csv")[["observation_id", "split", "group"]]
    return df.merge(sp, on="observation_id", how="left")


@dataclass
class LabelSpace:
    taxa: list[int]
    names: list[str]
    commons: list[str]
    genus: list[str] = field(default_factory=list)
    family: list[str] = field(default_factory=list)
    order: list[str] = field(default_factory=list)
    klass: list[str] = field(default_factory=list)

    @property
    def index(self) -> dict:
        return {t: i for i, t in enumerate(self.taxa)}

    def to_json(self) -> dict:
        return dict(taxa=self.taxa, names=self.names, commons=self.commons, genus=self.genus, family=self.family,
                    order=self.order, klass=self.klass)

    @classmethod
    def from_json(cls, d: dict) -> "LabelSpace":
        return cls(**d)


def label_space(df, min_train: int) -> LabelSpace:
    tr = df[df.split == "train"]
    counts = tr.groupby("taxon_id").size()
    taxa = sorted(int(t) for t, n in counts.items() if n >= min_train)
    first = df.drop_duplicates("taxon_id").set_index("taxon_id")
    g = lambda t, c: (first.loc[t, c] if t in first.index and first.loc[t, c] is not None else "") or ""
    return LabelSpace(taxa=taxa, names=[g(t, "scientific_name") for t in taxa], commons=[g(t, "common_name") for t in taxa],
                      genus=[g(t, "genus") for t in taxa], family=[g(t, "family") for t in taxa],
                      order=[g(t, "order") for t in taxa], klass=[g(t, "klass") for t in taxa])


@dataclass
class VisionData:
    rows: object        # dataframe of rows with images
    emb: np.ndarray     # frozen BioCLIP embeddings [n,768]
    addr: list          # token cache addresses
    y: np.ndarray       # label index in the known label space, -1 for species outside it
    ls: LabelSpace


def vision_data(min_train: int = 10) -> VisionData:
    from ..pipelines.embed import load_photo_embeddings

    df = observations()
    df = df[df.has_image & df.split.notna() & (df.qc_status == "ok")].copy()
    pe = load_photo_embeddings()
    idx = {int(i): k for k, i in enumerate(pe["ids"])}
    df = df[df.photo_id.map(lambda p: int(p) in idx if p == p else False)].copy()
    rows = [idx[int(p)] for p in df.photo_id]
    known = df[df.split.isin(["train", "val", "test"])]
    ls = label_space(known, min_train)
    li = ls.index
    y = np.array([li.get(int(t), -1) if s in ("train", "val", "test", "xregion_test") else -1
                  for t, s in zip(df.taxon_id, df.split)])
    return VisionData(rows=df.reset_index(drop=True), emb=pe["emb"][rows], addr=[pe["addr"][r] for r in rows], y=y, ls=ls)


@dataclass
class AudioData:
    rows: object
    bags: list          # list of [n_windows, 1536] arrays, one per recording
    win_db: list        # per-window loudness (90th percentile frame dB)
    starts: list
    y: np.ndarray
    ls: LabelSpace


def audio_data(min_train: int = 8) -> AudioData:
    from ..pipelines.embed import load_sound_embeddings

    df = observations()
    df = df[df.has_audio & df.split.notna() & (df.qc_status == "ok")].copy()
    se = load_sound_embeddings()
    idx = {int(i): k for k, i in enumerate(se["ids"])}
    df = df[df.sound_id.map(lambda p: int(p) in idx if p == p else False)].copy()
    bags, dbs, sts = [], [], []
    for s in df.sound_id:
        k = idx[int(s)]
        a, b = se["offsets"][k], se["offsets"][k + 1]
        bags.append(se["emb"][a:b])
        dbs.append(se["win_db"][a:b])
        sts.append(se["starts"][a:b])
    known = df[df.split.isin(["train", "val", "test"])]
    ls = label_space(known, min_train)
    li = ls.index
    y = np.array([li.get(int(t), -1) if s in ("train", "val", "test", "xregion_test") else -1
                  for t, s in zip(df.taxon_id, df.split)])
    return AudioData(rows=df.reset_index(drop=True), bags=bags, win_db=dbs, starts=sts, y=y, ls=ls)


ESC_GROUP_CLASSES = ["wildlife", "domestic_animal", "geophony", "human", "machine"]


def esc50_data():
    import pandas as pd

    from ..pipelines.embed import load_esc50_embeddings

    e = load_esc50_embeddings()
    sp = pd.read_csv(SPLITS / "esc50.csv")
    idx = {f: k for k, f in enumerate(e["ids"])}
    sp = sp[sp.id.isin(idx)].reset_index(drop=True)
    X = e["emb"][[idx[f] for f in sp.id]]
    y = np.array([ESC_GROUP_CLASSES.index(g) for g in sp.group])
    return sp, X, y


def selection() -> dict:
    return json.loads((RAW / "inat" / "selection.json").read_text(encoding="utf8"))
