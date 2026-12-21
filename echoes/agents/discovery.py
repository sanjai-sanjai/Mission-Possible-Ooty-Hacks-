"""Agent 8: pattern discovery over observations the novelty agent marked UNFAMILIAR_BIOLOGICAL_PATTERN.

Batch re-clustering (per modality) with the method and parameters selected on validation unknown species, cluster
statistics (size, centroid, cohesion, separation from known species, stability, quality, geographic spread, temporal
recurrence, independent observers, artefact indicators, closest known references), stable identifiers across
versions, a 2-D layout for display, and online assignment of new observations to existing clusters.
"""
from __future__ import annotations

import json
import time

import numpy as np
from sqlalchemy import delete, select

from .. import db
from ..config import REPORTS
from ..ml import clustering as cl
from ..ml.decision import UNFAMILIAR
from .base import Agent

SPACE = {"image": "image-champion", "audio": "audio-recording"}


_labels_cache: dict = {}


def champion_labels(modality: str) -> dict | None:
    """Label space of the champion recogniser for a modality (names for nearest-known references)."""
    import torch

    from ..config import CKPT
    from ..ml import registry

    name = "vision-species" if modality == "image" else "audio-species"
    v = registry.champion(name)
    if not v:
        return None
    if (name, v) not in _labels_cache:
        st = torch.load(CKPT / name / v / "model.pt", map_location="cpu", weights_only=False)
        _labels_cache[(name, v)] = st["labels"]
    return _labels_cache[(name, v)]


def selected_method(modality: str) -> dict:
    f = REPORTS / "discovery" / "selection.json"
    if f.exists():
        s = json.loads(f.read_text(encoding="utf8")).get(modality)
        if s:
            return s["selected"]
    return dict(method="hdbscan", params=dict(min_cluster_size=3, min_samples=2))


class DiscoveryAgent(Agent):
    name = "pattern_discovery"
    timeout_s = 600.0

    def recluster(self, modality: str) -> dict:
        from .investigation import InvestigationAgent
        from ..pipelines.openset import load_policy

        with db.session() as s:
            rows = s.execute(select(db.Observation, db.Embedding.vector).join(
                db.Embedding, db.Embedding.observation_id == db.Observation.id).where(
                db.Observation.decision == UNFAMILIAR, db.Embedding.modality == modality,
                db.Embedding.space == SPACE[modality])).all()
            obs = [r[0] for r in rows]
            X = np.stack([db.from_blob(r[1]) for r in rows]) if rows else np.zeros((0, 1))
            old = {}
            for c in s.scalars(select(db.Cluster).where(db.Cluster.modality == modality, db.Cluster.status == "active")):
                old[c.id] = {m.observation_id for m in s.scalars(select(db.ClusterMember).where(db.ClusterMember.cluster_id == c.id))}
        if len(obs) < 3:
            return dict(modality=modality, observations=len(obs), clusters=0, note="fewer than 3 unfamiliar observations")
        sel = selected_method(modality)
        lab = cl.run(sel["method"], X, sel["params"])
        stab = cl.stability(X, lab, sel["method"], sel["params"])
        xy = cl.project_2d(X)
        new = {int(k): {obs[i].id for i in np.where(lab == k)[0]} for k in set(lab) if k >= 0}
        ids = cl.match_ids(old, new)
        version = time.strftime("v%Y%m%d-%H%M%S")
        pol, scorers = load_policy()
        sc = scorers.get(modality)
        inv = InvestigationAgent()
        Z = cl.l2(X)
        out_clusters = []
        with db.session() as s:
            n_existing = len(s.scalars(select(db.Cluster.id)).all())
            for cid in old:
                if cid not in ids.values():
                    s.get(db.Cluster, cid).status = "merged_or_dissolved"
            s.execute(delete(db.ClusterMember).where(db.ClusterMember.modality == modality))
            for o in obs:
                s.get(db.Observation, o.id).cluster_id = None
            for k, members in sorted(new.items()):
                cid = ids[k]
                if cid is None:
                    n_existing += 1
                    cid = f"{modality[0].upper()}-{n_existing:04d}"
                idx = np.where(lab == k)[0]
                cen = Z[idx].mean(0)
                cen_n = cen / (np.linalg.norm(cen) + 1e-9)
                sims = Z[idx] @ cen_n
                cohesion = float(sims.mean())
                near = []
                if sc is not None:
                    ki, ks = sc.nearest_known(cen[None], 3)
                    L = champion_labels(modality) or {}
                    near = [dict(index=int(a), similarity=float(b),
                                 taxon_id=(L.get("taxa") or [None] * (int(a) + 1))[int(a)],
                                 name=(L.get("names") or [None] * (int(a) + 1))[int(a)],
                                 common=(L.get("commons") or [None] * (int(a) + 1))[int(a)]) for a, b in zip(ki[0], ks[0])]
                sep = float(1 - near[0]["similarity"]) if near else None
                mo = [obs[i] for i in idx]
                observers = {(o.summary or {}).get("observer") or o.source_url or o.id for o in mo}
                days = {o.observed_at.date().isoformat() for o in mo if o.observed_at}
                lats = [o.lat for o in mo if o.lat is not None]
                q = [((o.summary or {}).get("quality_score")) for o in mo]
                q = [v for v in q if v is not None]
                flags = []
                art = 0.0
                env_art = [((o.summary or {}).get("artefact")) or 0 for o in mo]
                if np.mean(env_art) > 0.4:
                    flags.append("environmental sound dominates member recordings")
                    art = max(art, float(np.mean(env_art)))
                if len(observers) == 1 and len(mo) > 2:
                    flags.append("all members from one source (could be one device or one animal)")
                    art = max(art, 0.5)
                if q and np.mean(q) < 0.3:
                    flags.append("low mean observation quality")
                    art = max(art, 0.5)
                if cohesion > 0.995:
                    flags.append("near-identical members (possible duplicates)")
                    art = max(art, 0.6)
                stats = dict(size=len(mo), observers=len(observers), distinct_days=len(days), stability=stab.get(k, 0.0),
                             cohesion=cohesion, separation=sep, quality=float(np.mean(q)) if q else 0.5,
                             artefact_score=art, artefact_flags=flags,
                             lat_range=[min(lats), max(lats)] if lats else None,
                             first_seen=min(days) if days else None, last_seen=max(days) if days else None,
                             nearest_known=near, method=sel)
                pr = inv.cluster_priority(stats)
                c = s.get(db.Cluster, cid)
                if c is None:
                    c = db.Cluster(id=cid, modality=modality, created=db.now())
                    s.add(c)
                c.version, c.method, c.size, c.centroid = version, sel["method"], len(mo), db.to_blob(cen_n)
                c.stability, c.cohesion, c.separation, c.artefact_score = stats["stability"], cohesion, sep, art
                c.priority, c.status, c.stats, c.updated = pr["score"], "active", stats | dict(priority=pr), db.now()
                rep = set(idx[np.argsort(-sims)[:3]].tolist())
                for i in idx:
                    s.add(db.ClusterMember(cluster_id=cid, observation_id=obs[i].id, modality=modality,
                                           probability=float(Z[i] @ cen_n), representative=i in rep,
                                           x=float(xy[i, 0]), y=float(xy[i, 1])))
                    s.get(db.Observation, obs[i].id).cluster_id = cid
                out_clusters.append(dict(id=cid, size=len(mo), priority=pr["score"]))
            for i in range(len(obs)):  # every unfamiliar observation keeps its display position (clustered or not)
                o = s.get(db.Observation, obs[i].id)
                o.summary = dict(o.summary or {}, **{f"xy_{modality}": [float(xy[i, 0]), float(xy[i, 1])]})
        return dict(modality=modality, observations=len(obs), clusters=len(out_clusters), unclustered=int((lab < 0).sum()),
                    version=version, method=sel, details=out_clusters)

    def assign(self, modality: str, emb: np.ndarray) -> dict | None:
        """Nearest active cluster whose own members are at least as close to its centroid (online, provisional)."""
        with db.session() as s:
            cs = s.scalars(select(db.Cluster).where(db.Cluster.modality == modality, db.Cluster.status == "active")).all()
            best = None
            z = emb / (np.linalg.norm(emb) + 1e-9)
            for c in cs:
                if c.centroid is None:
                    continue
                sim = float(z @ db.from_blob(c.centroid))
                radius = (c.stats or {}).get("cohesion", 0.9) - 0.05
                if sim >= radius and (best is None or sim > best["similarity"]):
                    best = dict(id=c.id, similarity=sim, size=c.size, independent_sources=(c.stats or {}).get("observers", 1))
            return best
