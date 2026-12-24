"""Embedding extraction (incremental and resumable).

Photos: BioCLIP 2 penultimate-layer tokens (cached, float16) and frozen embeddings, plus measured quality and a
perceptual hash. Sounds: Perch 2 embeddings for every 5 s window, plus signal quality. ESC-50 clips likewise.
Decode failures are recorded (corrupted media), never silently dropped.
"""
from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from ..config import EMB, RAW
from ..utils.logs import log

PHOTO_DIR = EMB / "photos"
SOUND_DIR = EMB / "sounds"
ESC_DIR = EMB / "esc50"
CHUNK = 128


def _done_ids(d: Path, key: str = "ids") -> set:
    done = set()
    for f in glob.glob(str(d / "chunk_*.npz")):
        try:
            done |= set(np.load(f, allow_pickle=True)[key].tolist())
        except Exception:
            os.remove(f)
    fails = d / "failures.jsonl"
    if fails.exists():
        for l in open(fails, encoding="utf8"):
            done.add(json.loads(l)["id"])
    return done


def _next_chunk(d: Path) -> int:
    ex = sorted(glob.glob(str(d / "chunk_*.npz")))
    return (int(Path(ex[-1]).stem.split("_")[1]) + 1) if ex else 0


ROLE_PRIORITY = {"known": 0, "unknown_val": 1, "unknown_test": 1, "known_xregion": 2}


def _media(kind: str) -> list[tuple[int, Path]]:
    """Downloaded media in a balanced order: round-robin over (role, species), so a run stopped early (time budget)
    still leaves every species and every split with a similar number of embedded items."""
    from collections import defaultdict

    from ..ml.datasets.inat import media_path

    groups, seen = defaultdict(list), set()
    for l in open(RAW / "inat" / "observations.jsonl", encoding="utf8"):
        o = json.loads(l)
        if not o.get(kind) or not o[kind].get("url"):
            continue
        _, p = media_path(kind, o)
        mid = o[kind]["id"]
        if mid in seen:
            continue
        seen.add(mid)
        if p.exists() and Path(str(p) + ".meta.json").exists():
            groups[(ROLE_PRIORITY.get(o.get("role"), 3), o.get("taxon_id"))].append((mid, p))
    out, keys, k = [], sorted(groups, key=lambda g: (g[0], str(g[1]))), 0
    while True:
        added = False
        for g in keys:
            if k < len(groups[g]):
                out.append(groups[g][k])
                added = True
        if not added:
            return out
        k += 1


def embed_photos(limit: int | None = None) -> dict:
    import torch

    from ..ml.vision.bioclip import BioCLIP, to_tensor
    from ..ml.vision.quality import ImageDecodeError, load, phash, quality_dict

    from concurrent.futures import ThreadPoolExecutor

    torch.set_num_threads(int(os.environ.get("ECHOES_TORCH_THREADS", max(1, (os.cpu_count() or 4) - 2))))
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    done = _done_ids(PHOTO_DIR)  # read once: the files are large
    todo = [(i, p) for i, p in _media("photo") if i not in done]
    if limit:
        todo = todo[:limit]
    if not todo:
        return dict(new=0)
    bc = BioCLIP.get()
    ci = _next_chunk(PHOTO_DIR)
    t0, n = time.time(), 0

    def prep(item):
        mid, p = item
        try:
            im = load(p.read_bytes())
            return mid, p, quality_dict(im), phash(im), to_tensor(im), None
        except (ImageDecodeError, OSError) as e:
            return mid, p, None, None, None, str(e)[:200]

    pool = ThreadPoolExecutor(4)  # decode the next chunk while the encoder runs on this one
    batches = [todo[k:k + CHUNK] for k in range(0, len(todo), CHUNK)]
    pending = pool.map(prep, batches[0]) if batches else None
    for bi in range(len(batches)):
        prepared = list(pending)
        pending = pool.map(prep, batches[bi + 1]) if bi + 1 < len(batches) else None
        ids, tens, quals, hashes = [], [], [], []
        for mid, p, q, h, t, err in prepared:
            if err is not None:
                with open(PHOTO_DIR / "failures.jsonl", "a", encoding="utf8") as f:
                    f.write(json.dumps(dict(id=mid, path=str(p), error=err)) + "\n")
                continue
            ids.append(mid)
            quals.append(q)
            hashes.append(h)
            tens.append(t)
        if not ids:
            continue
        x = torch.stack(tens)
        toks, embs = [], []
        with torch.inference_mode():
            for j in range(0, len(x), 16):
                t = bc.penultimate(x[j:j + 16])
                toks.append(t.to(torch.float16).numpy())
                embs.append(bc.finish(t).numpy())
        np.save(PHOTO_DIR / f"tokens_{ci:05d}.npy", np.concatenate(toks))
        np.savez(PHOTO_DIR / f"chunk_{ci:05d}.npz", ids=np.array(ids), emb=np.concatenate(embs).astype(np.float32),
                 quality=np.array([json.dumps(q) for q in quals]), phash=np.array(hashes))
        ci += 1
        n += len(ids)
        rate = (time.time() - t0) / n
        log(f"photos embedded {n}/{len(todo)} ({rate:.2f} s/photo, about {rate * (len(todo) - n) / 60:.0f} min left)")
    return dict(new=n, seconds=round(time.time() - t0))


def embed_sounds(limit: int | None = None, max_seconds: float = 60.0) -> dict:
    from ..ml.audio.io import AudioDecodeError, decode, frame_rms_db, preprocess, quality_dict, windows
    from ..ml.audio.perch import Perch

    SOUND_DIR.mkdir(parents=True, exist_ok=True)
    done = _done_ids(SOUND_DIR)  # read once: the files are large
    todo = [(i, p) for i, p in _media("sound") if i not in done]
    if limit:
        todo = todo[:limit]
    if not todo:
        return dict(new=0)
    pe = Perch.get()
    ci = _next_chunk(SOUND_DIR)
    t0, n, nwin = time.time(), 0, 0
    for k in range(0, len(todo), 32):
        ids, counts, starts, embs, wdb, quals, infos = [], [], [], [], [], [], []
        for mid, p in todo[k:k + 32]:
            try:
                x, info = decode(p, max_seconds=max_seconds)
            except AudioDecodeError as e:
                with open(SOUND_DIR / "failures.jsonl", "a", encoding="utf8") as f:
                    f.write(json.dumps(dict(id=mid, path=str(p), error=str(e)[:200])) + "\n")
                continue
            q = quality_dict(x)
            x = preprocess(x)
            w, st = windows(x)
            e = pe.run(w)
            ids.append(mid)
            counts.append(len(w))
            starts.append(st)
            embs.append(e)
            wdb.append(np.array([float(np.percentile(frame_rms_db(wi[wi != 0] if (wi != 0).sum() > 2048 else wi), 90))
                                 for wi in w]))
            quals.append(q)
            infos.append(info)
        if not ids:
            continue
        np.savez(SOUND_DIR / f"chunk_{ci:05d}.npz", ids=np.array(ids), counts=np.array(counts),
                 starts=np.concatenate(starts), emb=np.concatenate(embs).astype(np.float32),
                 win_db=np.concatenate(wdb).astype(np.float32), quality=np.array([json.dumps(q) for q in quals]),
                 info=np.array([json.dumps(i) for i in infos]))
        ci += 1
        n += len(ids)
        nwin += int(sum(counts))
        rate = (time.time() - t0) / n
        log(f"sounds embedded {n}/{len(todo)} recordings, {nwin} windows ({rate:.2f} s/recording)")
    return dict(new=n, windows=nwin, seconds=round(time.time() - t0))


def embed_esc50() -> dict:
    from ..ml.audio.io import AudioDecodeError, decode, preprocess, quality_dict, windows
    from ..ml.audio.perch import Perch

    ESC_DIR.mkdir(parents=True, exist_ok=True)
    sel = json.loads((RAW / "esc50" / "selection.json").read_text(encoding="utf8"))
    done = _done_ids(ESC_DIR)
    todo = [r for r in sel if r["filename"] not in done and (RAW / "esc50" / "audio" / r["filename"]).exists()]
    if not todo:
        return dict(new=0)
    pe = Perch.get()
    ci = _next_chunk(ESC_DIR)
    for k in range(0, len(todo), 64):
        ids, embs, quals = [], [], []
        for r in todo[k:k + 64]:
            try:
                x, _ = decode(RAW / "esc50" / "audio" / r["filename"])
            except AudioDecodeError as e:
                with open(ESC_DIR / "failures.jsonl", "a", encoding="utf8") as f:
                    f.write(json.dumps(dict(id=r["filename"], error=str(e)[:200])) + "\n")
                continue
            quals.append(quality_dict(x))
            w, _ = windows(preprocess(x))
            embs.append(pe.run(w[:1])[0])
            ids.append(r["filename"])
        np.savez(ESC_DIR / f"chunk_{ci:05d}.npz", ids=np.array(ids), emb=np.stack(embs).astype(np.float32),
                 quality=np.array([json.dumps(q) for q in quals]))
        ci += 1
        log(f"ESC-50 embedded {k + len(ids)}/{len(todo)}")
    return dict(new=len(todo))


def load_photo_embeddings() -> dict:
    """Consolidated view: ids, emb [N,768], quality dicts, phash, and (chunk, row) addresses of cached tokens."""
    ids, embs, quals, hashes, addr = [], [], [], [], []
    for f in sorted(glob.glob(str(PHOTO_DIR / "chunk_*.npz"))):
        z = np.load(f, allow_pickle=True)
        c = int(Path(f).stem.split("_")[1])
        ids += z["ids"].tolist()
        embs.append(z["emb"])
        quals += [json.loads(q) for q in z["quality"]]
        hashes += z["phash"].tolist()
        addr += [(c, r) for r in range(len(z["ids"]))]
    return dict(ids=np.array(ids), emb=np.concatenate(embs) if embs else np.zeros((0, 768), np.float32),
                quality=quals, phash=hashes, addr=addr)


def load_tokens(addr: list[tuple[int, int]]) -> np.ndarray:
    """Gather cached penultimate tokens [n,257,1024] float16 for the given (chunk,row) addresses."""
    out = np.zeros((len(addr), 257, 1024), np.float16)
    by = {}
    for i, (c, r) in enumerate(addr):
        by.setdefault(c, []).append((i, r))
    for c, lst in by.items():
        mm = np.load(PHOTO_DIR / f"tokens_{c:05d}.npy", mmap_mode="r")
        for i, r in lst:
            out[i] = mm[r]
    return out


class TokenView:
    """Lazy, read-only view of cached tokens for a list of (chunk, row) addresses. Indexing with an int, a slice or an
    index array gathers just those rows from the memory-mapped chunk files, so training on thousands of photos needs
    memory for one batch instead of the whole set (each photo's tokens are about 0.5 MB)."""

    def __init__(self, addr):
        self.addr = list(addr)
        self._mm = {}

    def __len__(self):
        return len(self.addr)

    @property
    def shape(self):
        return (len(self.addr), 257, 1024)

    def _chunk(self, c):
        if c not in self._mm:
            self._mm[c] = np.load(PHOTO_DIR / f"tokens_{c:05d}.npy", mmap_mode="r")
        return self._mm[c]

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            c, r = self.addr[int(idx)]
            return np.array(self._chunk(c)[r])
        sel = range(len(self.addr))[idx] if isinstance(idx, slice) else np.asarray(idx).ravel()
        out = np.empty((len(sel), 257, 1024), np.float16)
        for k, i in enumerate(sel):
            c, r = self.addr[int(i)]
            out[k] = self._chunk(c)[r]
        return out


def load_sound_embeddings() -> dict:
    ids, counts, starts, embs, wdb, quals, infos = [], [], [], [], [], [], []
    for f in sorted(glob.glob(str(SOUND_DIR / "chunk_*.npz"))):
        z = np.load(f, allow_pickle=True)
        ids += z["ids"].tolist()
        counts += z["counts"].tolist()
        starts.append(z["starts"])
        embs.append(z["emb"])
        wdb.append(z["win_db"])
        quals += [json.loads(q) for q in z["quality"]]
        infos += [json.loads(q) for q in z["info"]]
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(int)
    return dict(ids=np.array(ids), counts=np.array(counts), offsets=offs,
                starts=np.concatenate(starts) if starts else np.zeros(0), emb=np.concatenate(embs) if embs else np.zeros((0, 1536), np.float32),
                win_db=np.concatenate(wdb) if wdb else np.zeros(0), quality=quals, info=infos)


def load_esc50_embeddings() -> dict:
    ids, embs, quals = [], [], []
    for f in sorted(glob.glob(str(ESC_DIR / "chunk_*.npz"))):
        z = np.load(f, allow_pickle=True)
        ids += z["ids"].tolist()
        embs.append(z["emb"])
        quals += [json.loads(q) for q in z["quality"]]
    return dict(ids=np.array(ids), emb=np.concatenate(embs) if embs else np.zeros((0, 1536), np.float32), quality=quals)


def embed_all(profile, args):
    steps = args.only.split(",") if args.only else ["photos", "sounds", "esc50"]
    follow = "--follow" in (args.rest or [])
    out = {}
    if "photos" in steps:
        out["photos"] = embed_photos()
        while follow:  # keep embedding photos while the media download is still running
            done = (RAW / "inat" / "media_status.json").exists()
            r = embed_photos()
            if r.get("new", 0) == 0:
                if done:
                    break
                time.sleep(30)
    if "sounds" in steps:
        out["sounds"] = embed_sounds()
    if "esc50" in steps:
        out["esc50"] = embed_esc50()
    log(f"embed: {out}")
    return out
