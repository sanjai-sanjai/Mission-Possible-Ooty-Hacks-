"""Operational database (SQLAlchemy 2). SQLite by default; any SQLAlchemy URL works via ECHOES_DATABASE_URL
(PostgreSQL in the containerised deployment). Raw media stay on disk / object storage; rows hold references.

Geospatial queries use indexed latitude/longitude columns with a bounding box then exact haversine filtering;
vector search uses an in-memory cosine index over the embeddings table (both portable across SQLite and PostgreSQL).
"""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np
from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, LargeBinary, String, Text,
                        create_engine, event, func, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import DATABASE_URL, DBDIR


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    role: Mapped[str] = mapped_column(String(16), default="viewer")  # viewer | researcher | admin
    key_hash: Mapped[str | None] = mapped_column(String(128))
    created: Mapped[datetime] = mapped_column(DateTime, default=now)


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    source_url: Mapped[str | None] = mapped_column(Text)
    licence: Mapped[str | None] = mapped_column(Text)
    attribution: Mapped[str | None] = mapped_column(Text)
    redistributable: Mapped[str | None] = mapped_column(Text)
    version: Mapped[str | None] = mapped_column(String(64))
    records: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32), default="registered")
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    registered: Mapped[datetime] = mapped_column(DateTime, default=now)


class Species(Base):
    __tablename__ = "species"
    taxon_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scientific_name: Mapped[str | None] = mapped_column(String(160), index=True)
    common_name: Mapped[str | None] = mapped_column(String(160))
    rank: Mapped[str | None] = mapped_column(String(32))
    klass: Mapped[str | None] = mapped_column(String(64))
    order: Mapped[str | None] = mapped_column(String(64))
    family: Mapped[str | None] = mapped_column(String(64))
    genus: Mapped[str | None] = mapped_column(String(64))
    iucn: Mapped[str | None] = mapped_column(String(8))
    sensitive: Mapped[bool] = mapped_column(Boolean, default=False)
    endemic: Mapped[bool] = mapped_column(Boolean, default=False)
    gbif_key: Mapped[int | None] = mapped_column(Integer)
    gbif_name: Mapped[str | None] = mapped_column(String(160))
    in_image_model: Mapped[bool] = mapped_column(Boolean, default=False)
    in_audio_model: Mapped[bool] = mapped_column(Boolean, default=False)
    role: Mapped[str | None] = mapped_column(String(32))  # known | unknown_val | unknown_test (held out)
    photo_url: Mapped[str | None] = mapped_column(Text)
    wikipedia_url: Mapped[str | None] = mapped_column(Text)


class Observation(Base):
    __tablename__ = "observations"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source: Mapped[str] = mapped_column(String(64), default="upload")
    origin: Mapped[str | None] = mapped_column(String(64))  # e.g. held-out test split, upload, camera-trap test
    source_url: Mapped[str | None] = mapped_column(Text)
    licence: Mapped[str | None] = mapped_column(Text)
    attribution: Mapped[str | None] = mapped_column(Text)
    reference_taxon_id: Mapped[int | None] = mapped_column(Integer)  # dataset label, hidden from models
    reference_role: Mapped[str | None] = mapped_column(String(32))
    lat: Mapped[float | None] = mapped_column(Float)
    lon: Mapped[float | None] = mapped_column(Float)
    lat_public: Mapped[float | None] = mapped_column(Float)
    lon_public: Mapped[float | None] = mapped_column(Float)
    coordinate_precision: Mapped[str | None] = mapped_column(String(32))
    sensitive: Mapped[bool] = mapped_column(Boolean, default=False)
    observed_at: Mapped[datetime | None] = mapped_column(DateTime)
    month: Mapped[int | None] = mapped_column(Integer)
    hour: Mapped[float | None] = mapped_column(Float)
    season: Mapped[str | None] = mapped_column(String(32))
    habitat_zone: Mapped[str | None] = mapped_column(String(64))
    elevation: Mapped[float | None] = mapped_column(Float)
    temp_c: Mapped[float | None] = mapped_column(Float)
    humidity_pct: Mapped[float | None] = mapped_column(Float)
    precip_mm: Mapped[float | None] = mapped_column(Float)
    has_audio: Mapped[bool] = mapped_column(Boolean, default=False)
    has_image: Mapped[bool] = mapped_column(Boolean, default=False)
    has_eco: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    decision: Mapped[str | None] = mapped_column(String(48), index=True)
    decision_taxon_id: Mapped[int | None] = mapped_column(Integer, index=True)
    decision_confidence: Mapped[float | None] = mapped_column(Float)
    novelty: Mapped[float | None] = mapped_column(Float)
    priority: Mapped[float | None] = mapped_column(Float, index=True)
    cluster_id: Mapped[str | None] = mapped_column(String(32), index=True)
    review_status: Mapped[str] = mapped_column(String(32), default="unreviewed")
    summary: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    created: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)
    processed: Mapped[datetime | None] = mapped_column(DateTime)
    __table_args__ = (Index("ix_obs_latlon", "lat", "lon"),)


class MediaFile(Base):
    __tablename__ = "media_files"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(8))  # audio | image
    path: Mapped[str] = mapped_column(Text)
    original_name: Mapped[str | None] = mapped_column(Text)
    sha256: Mapped[str | None] = mapped_column(String(64), index=True)
    bytes: Mapped[int | None] = mapped_column(Integer)
    mime: Mapped[str | None] = mapped_column(String(64))
    duration_s: Mapped[float | None] = mapped_column(Float)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    quality: Mapped[dict] = mapped_column(JSON, default=dict)
    derived: Mapped[dict] = mapped_column(JSON, default=dict)


class AcousticEvent(Base):
    __tablename__ = "acoustic_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    start_s: Mapped[float] = mapped_column(Float)
    end_s: Mapped[float] = mapped_column(Float)
    category: Mapped[str] = mapped_column(String(48))
    species: Mapped[list] = mapped_column(JSON, default=list)
    activity: Mapped[float | None] = mapped_column(Float)
    environment: Mapped[dict] = mapped_column(JSON, default=dict)
    novelty: Mapped[float | None] = mapped_column(Float)


class Detection(Base):
    __tablename__ = "detections"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    media_id: Mapped[int | None] = mapped_column(Integer)
    bbox: Mapped[list | None] = mapped_column(JSON)  # [x, y, w, h] normalised
    detector_label: Mapped[str | None] = mapped_column(String(32))
    detector_score: Mapped[float | None] = mapped_column(Float)
    category: Mapped[str | None] = mapped_column(String(48))
    species: Mapped[list] = mapped_column(JSON, default=list)
    novelty: Mapped[float | None] = mapped_column(Float)
    taxonomy: Mapped[dict] = mapped_column(JSON, default=dict)
    heatmap_path: Mapped[str | None] = mapped_column(Text)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    modality: Mapped[str] = mapped_column(String(16))  # image | audio | ecology | fused
    model_version: Mapped[str | None] = mapped_column(String(160))
    top: Mapped[list] = mapped_column(JSON, default=list)
    confidence: Mapped[float | None] = mapped_column(Float)
    novelty: Mapped[float | None] = mapped_column(Float)
    p_correct: Mapped[float | None] = mapped_column(Float)
    category: Mapped[str | None] = mapped_column(String(48))
    reasons: Mapped[list] = mapped_column(JSON, default=list)
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    created: Mapped[datetime] = mapped_column(DateTime, default=now)


class Explanation(Base):
    __tablename__ = "explanations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    modality: Mapped[str] = mapped_column(String(16))
    method: Mapped[str] = mapped_column(Text)
    data: Mapped[dict] = mapped_column(JSON, default=dict)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    faithful: Mapped[bool | None] = mapped_column(Boolean)


class Embedding(Base):
    __tablename__ = "embeddings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    modality: Mapped[str] = mapped_column(String(16))
    space: Mapped[str] = mapped_column(String(64))
    dim: Mapped[int] = mapped_column(Integer)
    vector: Mapped[bytes] = mapped_column(LargeBinary)


class Cluster(Base):
    __tablename__ = "clusters"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    modality: Mapped[str] = mapped_column(String(16))
    version: Mapped[str] = mapped_column(String(32))
    method: Mapped[str | None] = mapped_column(String(64))
    size: Mapped[int] = mapped_column(Integer, default=0)
    centroid: Mapped[bytes | None] = mapped_column(LargeBinary)
    stability: Mapped[float | None] = mapped_column(Float)
    cohesion: Mapped[float | None] = mapped_column(Float)
    separation: Mapped[float | None] = mapped_column(Float)
    artefact_score: Mapped[float | None] = mapped_column(Float)
    priority: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(32), default="active")
    stats: Mapped[dict] = mapped_column(JSON, default=dict)
    created: Mapped[datetime] = mapped_column(DateTime, default=now)
    updated: Mapped[datetime] = mapped_column(DateTime, default=now)


class ClusterMember(Base):
    __tablename__ = "cluster_members"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    cluster_id: Mapped[str] = mapped_column(ForeignKey("clusters.id", ondelete="CASCADE"), index=True)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    modality: Mapped[str] = mapped_column(String(16))
    probability: Mapped[float | None] = mapped_column(Float)
    representative: Mapped[bool] = mapped_column(Boolean, default=False)
    x: Mapped[float | None] = mapped_column(Float)  # 2-D projection for display only
    y: Mapped[float | None] = mapped_column(Float)


class Investigation(Base):
    __tablename__ = "investigations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[str | None] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    cluster_id: Mapped[str | None] = mapped_column(String(32), index=True)
    priority: Mapped[float] = mapped_column(Float, index=True)
    factors: Mapped[dict] = mapped_column(JSON, default=dict)
    reasons: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(32), default="open")
    created: Mapped[datetime] = mapped_column(DateTime, default=now)
    updated: Mapped[datetime] = mapped_column(DateTime, default=now)


class Annotation(Base):
    __tablename__ = "annotations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[str | None] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    cluster_id: Mapped[str | None] = mapped_column(String(32))
    user: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(32))  # confirm | correct_label | confirm_noise | uncertain | investigate | note
    taxon_id: Mapped[int | None] = mapped_column(Integer)
    note: Mapped[str | None] = mapped_column(Text)
    approved: Mapped[bool] = mapped_column(Boolean, default=False)
    used_in_training: Mapped[str | None] = mapped_column(String(64))
    created: Mapped[datetime] = mapped_column(DateTime, default=now)


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)  # queued running completed failed cancelled
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    log: Mapped[list] = mapped_column(JSON, default=list)
    created: Mapped[datetime] = mapped_column(DateTime, default=now)
    started: Mapped[datetime | None] = mapped_column(DateTime)
    finished: Mapped[datetime | None] = mapped_column(DateTime)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    registered: Mapped[str | None] = mapped_column(String(32))


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[str | None] = mapped_column(String(64))
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    created: Mapped[datetime] = mapped_column(DateTime, default=now)


class DriftEvent(Base):
    __tablename__ = "drift_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(48))
    statistic: Mapped[str] = mapped_column(String(48))
    value: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    triggered: Mapped[bool] = mapped_column(Boolean)
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    created: Mapped[datetime] = mapped_column(DateTime, default=now)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)
    user: Mapped[str | None] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(64))
    target: Mapped[str | None] = mapped_column(String(128))
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    ip: Mapped[str | None] = mapped_column(String(64))


class AgentTrace(Base):
    __tablename__ = "agent_traces"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[str | None] = mapped_column(String(64), index=True)
    run_id: Mapped[str | None] = mapped_column(String(40), index=True)
    agent: Mapped[str] = mapped_column(String(48))
    status: Mapped[str] = mapped_column(String(16))
    started: Mapped[datetime] = mapped_column(DateTime, default=now)
    duration_ms: Mapped[float | None] = mapped_column(Float)
    model_version: Mapped[str | None] = mapped_column(Text)
    inputs: Mapped[dict] = mapped_column(JSON, default=dict)
    outputs: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    retries: Mapped[int] = mapped_column(Integer, default=0)


class Visit(Base):
    """History record: one live-camera visit or one uploaded video, with its own folder under $ECHOES_STORE/history."""
    __tablename__ = "visits"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    source: Mapped[str] = mapped_column(String(8), index=True)  # live | upload
    folder: Mapped[str] = mapped_column(Text)  # folder name inside $ECHOES_STORE/history
    status: Mapped[str] = mapped_column(String(16), default="recording", index=True)
    # recording | uploaded | processing | completed | failed | interrupted
    taxon_id: Mapped[int | None] = mapped_column(Integer, index=True)
    species: Mapped[str | None] = mapped_column(String(160))
    common: Mapped[str | None] = mapped_column(String(160))
    confidence: Mapped[float | None] = mapped_column(Float)
    decision: Mapped[str | None] = mapped_column(String(48))
    danger: Mapped[bool] = mapped_column(Boolean, default=False)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)  # first arrival (live) / upload time
    last_seen: Mapped[datetime | None] = mapped_column(DateTime)
    duration_s: Mapped[float | None] = mapped_column(Float)
    has_audio: Mapped[bool | None] = mapped_column(Boolean)
    observation_id: Mapped[str | None] = mapped_column(String(64))
    original_name: Mapped[str | None] = mapped_column(Text)
    steps: Mapped[dict] = mapped_column(JSON, default=dict)
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    live: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    updated: Mapped[datetime] = mapped_column(DateTime, default=now, onupdate=now)


class Alert(Base):
    """Dangerous-species alert raised by the live camera (at most one per visit)."""
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    visit_id: Mapped[str | None] = mapped_column(String(40), unique=True)
    taxon_id: Mapped[int | None] = mapped_column(Integer)
    species: Mapped[str | None] = mapped_column(String(160))
    common: Mapped[str | None] = mapped_column(String(160))
    confidence: Mapped[float | None] = mapped_column(Float)
    screenshot: Mapped[str | None] = mapped_column(Text)
    created: Mapped[datetime] = mapped_column(DateTime, default=now, index=True)
    read: Mapped[bool] = mapped_column(Boolean, default=False)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)


class AppSetting(Base):
    __tablename__ = "app_settings"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON, default=dict)
    updated: Mapped[datetime] = mapped_column(DateTime, default=now, onupdate=now)


# ----------------------------------------------------------------------------------------------------- engine
_engine = None
_Session = None
_lock = threading.Lock()


def engine():
    global _engine, _Session
    with _lock:
        if _engine is None:
            DBDIR.mkdir(parents=True, exist_ok=True)
            kw = dict(connect_args={"check_same_thread": False, "timeout": 30}) if DATABASE_URL.startswith("sqlite") else {}
            _engine = create_engine(DATABASE_URL, pool_pre_ping=True, json_serializer=jdump, **kw)
            if DATABASE_URL.startswith("sqlite"):
                @event.listens_for(_engine, "connect")
                def _pragma(conn, _):
                    cur = conn.cursor()
                    cur.execute("PRAGMA journal_mode=WAL")
                    cur.execute("PRAGMA foreign_keys=ON")
                    cur.close()
            _Session = sessionmaker(_engine, expire_on_commit=False)
        return _engine


def init_db() -> None:
    """Apply migrations (Alembic) when available; otherwise create tables from the models."""
    from pathlib import Path

    from .config import REPO

    eng = engine()
    ini = REPO / "alembic.ini"
    if ini.exists():
        try:
            from alembic import command
            from alembic.config import Config

            cfg = Config(str(ini))
            cfg.set_main_option("script_location", str(REPO / "migrations"))
            cfg.set_main_option("sqlalchemy.url", DATABASE_URL)
            command.upgrade(cfg, "head")
            return
        except Exception as e:  # recorded; the app still starts with a consistent schema
            print(f"alembic upgrade failed ({e}); creating tables directly")
    Base.metadata.create_all(eng)


@contextmanager
def session():
    engine()
    s = _Session()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def audit(action: str, user: str | None = None, target: str | None = None, ip: str | None = None, **details):
    with session() as s:
        s.add(AuditLog(action=action, user=user, target=target, ip=ip, details=details))


# ----------------------------------------------------------------------------------------------------- helpers
def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, np.float32).tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, np.float32)


class VectorIndex:
    """Cosine nearest-neighbour search over stored embeddings of one (modality, space), refreshed on demand."""

    _cache: dict = {}

    @classmethod
    def search(cls, modality: str, space: str, q: np.ndarray, k: int = 8, exclude: str | None = None) -> list[tuple]:
        key = (modality, space)
        with session() as s:
            n = s.scalar(select(func.count(Embedding.id)).where(Embedding.modality == modality, Embedding.space == space))
        c = cls._cache.get(key)
        if c is None or c["n"] != n:
            with session() as s:
                rows = s.execute(select(Embedding.observation_id, Embedding.vector)
                                 .where(Embedding.modality == modality, Embedding.space == space)).all()
            ids = [r[0] for r in rows]
            M = np.stack([from_blob(r[1]) for r in rows]) if rows else np.zeros((0, len(q)), np.float32)
            M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
            c = cls._cache[key] = dict(n=n, ids=ids, M=M)
        if not len(c["ids"]):
            return []
        qq = np.asarray(q, np.float32)
        qq = qq / (np.linalg.norm(qq) + 1e-9)
        sims = c["M"] @ qq
        order = np.argsort(-sims)
        out = []
        for i in order:
            if c["ids"][i] == exclude:
                continue
            out.append((c["ids"][i], float(sims[i])))
            if len(out) >= k:
                break
        return out


def haversine_km(lat1, lon1, lat2, lon2):
    r = np.pi / 180
    a = np.sin((lat2 - lat1) * r / 2) ** 2 + np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def public_coords(lat, lon, sensitive: bool) -> tuple:
    """Generalise threatened-species locations to a 0.2-degree grid (about 22 km) for public display."""
    if lat is None or lon is None:
        return None, None
    if sensitive:
        return round(round(lat / 0.2) * 0.2, 2), round(round(lon / 0.2) * 0.2, 2)
    return round(lat, 4), round(lon, 4)


def jdump(o) -> str:
    return json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def job_update(job_id: str, **kw):
    with session() as s:
        j = s.get(Job, job_id)
        if j is None:
            return
        msg = kw.pop("message", None)
        for k, v in kw.items():
            setattr(j, k, v)
        if msg:
            j.log = (j.log or []) + [f"{time.strftime('%H:%M:%S')} {msg}"]
