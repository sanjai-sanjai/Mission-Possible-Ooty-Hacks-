"""Model registry with champion/challenger promotion and rollback. The inference service only loads champions."""
from __future__ import annotations

import json
import threading
import time

from ..config import CKPT

_lock = threading.Lock()
PATH = CKPT / "registry.json"


def _read() -> dict:
    return json.loads(PATH.read_text(encoding="utf8")) if PATH.exists() else {}


def _write(d: dict):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, default=str), encoding="utf8")
    tmp.replace(PATH)


def register(name: str, version: str, metrics: dict, card: dict | None = None, promote: bool = False,
             note: str = "") -> dict:
    with _lock:
        d = _read()
        m = d.setdefault(name, dict(champion=None, history=[], versions={}))
        m["versions"][version] = dict(version=version, metrics=metrics, status="candidate", note=note,
                                      registered=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                      sha256=(card or {}).get("sha256"))
        if promote or m["champion"] is None:
            _promote(m, version, "initial champion" if m["champion"] is None else note)
        _write(d)
        return m


def _promote(m: dict, version: str, reason: str):
    if m["champion"] and m["champion"] in m["versions"]:
        m["versions"][m["champion"]]["status"] = "retired"
    m["history"].append(dict(at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), previous=m["champion"],
                             champion=version, reason=reason))
    m["champion"] = version
    m["versions"][version]["status"] = "champion"


def promote(name: str, version: str, reason: str) -> dict:
    with _lock:
        d = _read()
        _promote(d[name], version, reason)
        _write(d)
        return d[name]


def reject(name: str, version: str, reason: str):
    with _lock:
        d = _read()
        d[name]["versions"][version]["status"] = "rejected"
        d[name]["versions"][version]["rejection"] = reason
        _write(d)


def rollback(name: str) -> dict:
    """Return to the previous champion (kept on disk; never deleted)."""
    with _lock:
        d = _read()
        m = d[name]
        prev = next((h["previous"] for h in reversed(m["history"]) if h["champion"] == m["champion"] and h["previous"]), None)
        if not prev:
            raise ValueError(f"{name}: no previous champion to roll back to")
        _promote(m, prev, f"rollback from {m['champion']}")
        _write(d)
        return m


def champion(name: str) -> str | None:
    return _read().get(name, {}).get("champion")


def all_models() -> dict:
    return _read()
