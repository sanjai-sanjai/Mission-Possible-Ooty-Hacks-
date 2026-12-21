"""Agents 1-2: data acquisition and data quality.

Acquisition (1) runs the registered, licence-aware acquisition steps (resumable, rate-limited, checksummed) as a
background job and records provenance. Data quality (2) validates every incoming file and its metadata before any
model sees it: allow-listed formats sniffed from content (never trusted from the filename), size limits, full decode,
corruption, duplicates (sha256 and perceptual hash), coordinates, timestamps and weather values.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .base import Agent

MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_AUDIO_BYTES = 120 * 1024 * 1024
IMAGE_MAGIC = [(b"\xff\xd8\xff", "image/jpeg"), (b"\x89PNG\r\n\x1a\n", "image/png"), (b"RIFF", "image/webp"),
               (b"II*\x00", "image/tiff"), (b"MM\x00*", "image/tiff")]
AUDIO_MAGIC = [(b"RIFF", "audio/wav"), (b"ID3", "audio/mpeg"), (b"\xff\xfb", "audio/mpeg"), (b"\xff\xf3", "audio/mpeg"),
               (b"\xff\xf2", "audio/mpeg"), (b"fLaC", "audio/flac"), (b"OggS", "audio/ogg"), (b"\x1aE\xdf\xa3", "audio/webm"),
               (b"FORM", "audio/aiff"), (b"\x30\x26\xb2\x75", "audio/x-ms-wma")]


def sniff(head: bytes) -> tuple[str | None, str | None]:
    """(kind, mime) from the first bytes. MP4/M4A use an 'ftyp' box at offset 4."""
    for m, mime in IMAGE_MAGIC:
        if head.startswith(m):
            if m == b"RIFF":
                return ("image", mime) if head[8:12] == b"WEBP" else ("audio", "audio/wav") if head[8:12] == b"WAVE" else (None, None)
            return "image", mime
    for m, mime in AUDIO_MAGIC:
        if head.startswith(m):
            return "audio", mime
    if head[4:8] == b"ftyp":
        return "audio", "audio/mp4"
    if len(head) > 2 and head[0] == 0xFF and (head[1] & 0xF6) == 0xF0:
        return "audio", "audio/aac"
    return None, None


class DataQualityAgent(Agent):
    name = "data_quality"
    timeout_s = 120.0

    def check_file(self, path: Path, declared_kind: str | None = None) -> dict:
        from ..ml.audio.io import AudioDecodeError, decode
        from ..ml.vision.quality import ImageDecodeError, load, phash

        data = path.read_bytes()
        kind, mime = sniff(data[:16])
        issues = []
        if kind is None:
            return dict(ok=False, kind=None, issues=["unsupported or unrecognised file format (content sniffed, not the name)"])
        if declared_kind and declared_kind != kind:
            issues.append(f"file content is {kind}, but it was submitted as {declared_kind}")
        limit = MAX_IMAGE_BYTES if kind == "image" else MAX_AUDIO_BYTES
        if len(data) > limit:
            return dict(ok=False, kind=kind, issues=[f"file larger than {limit // 2**20} MB"])
        out = dict(kind=kind, mime=mime, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        if kind == "image":
            try:
                im = load(data)
                out.update(width=im.size[0], height=im.size[1], phash=phash(im))
                if min(im.size) < 64:
                    issues.append("image is smaller than 64 px: too small for recognition")
            except ImageDecodeError as e:
                return dict(out, ok=False, issues=[f"corrupted or unreadable image: {e}"])
        else:
            try:
                x, info = decode(path, max_seconds=600)
                out.update(duration_s=x.size / 32000, truncated=info.get("truncated", False))
                if x.size < 32000:
                    issues.append("recording shorter than 1 s")
                if info.get("truncated"):
                    issues.append("recording is truncated or partly corrupt: the decodable prefix is used")
            except AudioDecodeError as e:
                return dict(out, ok=False, issues=[f"corrupted or unreadable audio: {e}"])
        out.update(ok=True, issues=issues)
        return out

    def check_metadata(self, lat=None, lon=None, observed_at: str | None = None, temp_c=None, humidity_pct=None,
                       precip_mm=None) -> dict:
        issues, clean = [], {}
        if (lat is None) != (lon is None):
            issues.append("only one of latitude / longitude given: location ignored")
        elif lat is not None:
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                issues.append("coordinates out of range: location ignored")
            elif abs(lat) < 1e-6 and abs(lon) < 1e-6:
                issues.append("coordinates are (0, 0), a common missing-value placeholder: location ignored")
            else:
                clean.update(lat=float(lat), lon=float(lon))
        if observed_at:
            try:
                t = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
                if t.tzinfo is None:
                    t = t.replace(tzinfo=timezone(timedelta(hours=5, minutes=30)))  # local time, Western Ghats (IST)
                if t > datetime.now(timezone.utc) + timedelta(days=1):
                    issues.append("timestamp is in the future: time ignored")
                elif t.year < 1950:
                    issues.append("timestamp before 1950: time ignored")
                else:
                    loc = t.astimezone(timezone(timedelta(hours=5, minutes=30)))
                    clean.update(observed_at=t.astimezone(timezone.utc).replace(tzinfo=None), month=loc.month,
                                 hour=loc.hour + loc.minute / 60)
            except ValueError:
                issues.append("unreadable timestamp (use ISO 8601): time ignored")
        for name, v, lo, hi in (("temp_c", temp_c, -30, 55), ("humidity_pct", humidity_pct, 0, 100), ("precip_mm", precip_mm, 0, 1000)):
            if v is None:
                continue
            if lo <= v <= hi:
                clean[name] = float(v)
            else:
                issues.append(f"{name}={v} outside the plausible range [{lo}, {hi}]: ignored")
        return dict(clean=clean, issues=issues)

    def duplicates(self, sha256: str, phash_hex: str | None) -> list[dict]:
        from sqlalchemy import select

        from .. import db

        out = []
        with db.session() as s:
            for m in s.scalars(select(db.MediaFile).where(db.MediaFile.sha256 == sha256)).all():
                out.append(dict(observation_id=m.observation_id, match="identical file"))
            if phash_hex and not out:
                h = int(phash_hex, 16)
                for m in s.scalars(select(db.MediaFile).where(db.MediaFile.kind == "image")).all():
                    p = (m.derived or {}).get("phash")
                    if p and bin(int(p, 16) ^ h).count("1") <= 4:
                        out.append(dict(observation_id=m.observation_id, match="near-duplicate image (perceptual hash)"))
                        if len(out) >= 5:
                            break
        return out


class AcquisitionAgent(Agent):
    name = "data_acquisition"
    timeout_s = 6 * 3600.0

    def acquire(self, steps: list[str], profile_name: str = "hackathon") -> dict:
        from types import SimpleNamespace

        from ..config import load_profile
        from ..pipelines.acquire import ALL_STEPS, download_all

        bad = [s for s in steps if s not in ALL_STEPS]
        if bad:
            raise ValueError(f"unknown acquisition steps {bad}; allowed {ALL_STEPS}")
        return download_all(load_profile(profile_name), SimpleNamespace(only=",".join(steps), force=False))
