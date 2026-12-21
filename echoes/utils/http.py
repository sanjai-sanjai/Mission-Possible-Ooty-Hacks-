"""Polite HTTP with retries, rate limits, response caching and resumable downloads.

Standard library only, so data acquisition can run before the heavy packages are installed.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = "ECHOES-biodiversity-research-prototype/0.1 (non-commercial hackathon research)"


class RateLimiter:
    """At most `per_sec` requests per second across threads."""

    def __init__(self, per_sec: float):
        self.dt = 1.0 / per_sec
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            if now < self.next:
                time.sleep(self.next - now)
                now = self.next
            self.next = now + self.dt


def build_url(url: str, params: dict | None = None) -> str:
    if not params:
        return url
    clean = {k: v for k, v in params.items() if v is not None}
    return url + ("&" if "?" in url else "?") + urllib.parse.urlencode(clean, doseq=True)


def get_json(url: str, params: dict | None = None, limiter: RateLimiter | None = None, retries: int = 6,
             timeout: int = 90, cache: Path | None = None):
    """GET JSON. A cached response is returned without a request. Retries on 429 and 5xx."""
    if cache is not None and cache.exists():
        return json.loads(cache.read_text(encoding="utf8"))
    full = build_url(url, params)
    last = None
    for attempt in range(retries):
        if limiter:
            limiter.wait()
        try:
            req = urllib.request.Request(full, headers={"User-Agent": UA, "Accept": "application/json",
                                                        "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                data = json.loads(raw.decode("utf8"))
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(cache.suffix + ".tmp")
                tmp.write_text(json.dumps(data), encoding="utf8")
                tmp.replace(cache)
            return data
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(90, 3 * 2 ** attempt + random.random()))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, OSError) as e:
            last = e
            time.sleep(min(60, 2 ** attempt + random.random()))
    raise RuntimeError(f"GET failed after {retries} attempts: {full} ({last})")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class TooLarge(Exception):
    pass


def download(url: str, dest: Path, max_bytes: int | None = None, allow_partial: bool = False,
             expected_sha256: str | None = None, retries: int = 6, timeout: int = 120,
             limiter: RateLimiter | None = None) -> dict:
    """Resumable download to `dest`. An existing complete file is not downloaded again.

    max_bytes with allow_partial keeps a decodable prefix (for WAV, MP3, FLAC, OGG streams) and
    marks the result truncated. Without allow_partial, a larger file raises TooLarge.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta_path = dest.with_suffix(dest.suffix + ".meta.json")
    if dest.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf8"))
        if meta.get("complete"):
            return meta
    part = dest.with_suffix(dest.suffix + ".part")
    truncated = False
    last = None
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if max_bytes and have >= max_bytes:
            truncated = True
            break
        headers = {"User-Agent": UA}
        if have or (max_bytes and allow_partial):
            end = f"{max_bytes - 1}" if (max_bytes and allow_partial) else ""
            headers["Range"] = f"bytes={have}-{end}"
        if limiter:
            limiter.wait()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                status = r.status
                total = r.headers.get("Content-Range", "").split("/")[-1] if status == 206 else r.headers.get("Content-Length")
                total = int(total) if total and total.isdigit() else None
                if status == 200 and have:
                    have = 0  # server ignored the range: start again
                if max_bytes and not allow_partial and total and total > max_bytes:
                    raise TooLarge(f"{total} bytes > {max_bytes}")
                mode = "ab" if have else "wb"
                with open(part, mode) as f:
                    while True:
                        b = r.read(1 << 16)
                        if not b:
                            break
                        f.write(b)
                        have += len(b)
                        if max_bytes and have >= max_bytes:
                            if not allow_partial:
                                raise TooLarge(f"> {max_bytes} bytes")
                            truncated = True
                            break
                if max_bytes and allow_partial and status == 206 and total and total > max_bytes:
                    truncated = True
            break
        except TooLarge:
            part.unlink(missing_ok=True)
            raise
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 416:  # range not satisfiable: the part is already complete
                break
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(90, 3 * 2 ** attempt + random.random()))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = e
            time.sleep(min(60, 2 ** attempt + random.random()))
    else:
        raise RuntimeError(f"download failed: {url} ({last})")
    if not part.exists() or part.stat().st_size == 0:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"empty download: {url}")
    part.replace(dest)
    digest = sha256_file(dest)
    if expected_sha256 and digest != expected_sha256:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch for {url}")
    meta = dict(url=url, bytes=dest.stat().st_size, sha256=digest, truncated=truncated, complete=True,
                downloaded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    meta_path.write_text(json.dumps(meta), encoding="utf8")
    return meta
