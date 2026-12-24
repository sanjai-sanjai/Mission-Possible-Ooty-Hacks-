"""API-key roles and rate limiting.

Keys come only from the environment (or the git-ignored .env written by `make setup`): ECHOES_ADMIN_KEY,
ECHOES_RESEARCHER_KEY, ECHOES_VIEWER_KEY. They are compared as SHA-256 digests in constant time and never logged or
returned. Anonymous read access (viewer) is allowed when ECHOES_PUBLIC_READ=1 (the local default); every write
endpoint needs a researcher or admin key, except in local single-user mode (see open_access), which applies only to
requests from this computer. The dashboard never asks for a key; keys are for programs on other computers.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import threading
import time

from fastapi import Depends, HTTPException, Request

ROLES = {"viewer": 0, "researcher": 1, "admin": 2}


def _digest(k: str) -> bytes:
    return hashlib.sha256(k.encode()).digest()


def _keys() -> list[tuple[bytes, str]]:
    out = []
    for role in ("admin", "researcher", "viewer"):
        k = os.environ.get(f"ECHOES_{role.upper()}_KEY", "").strip()  # an env file saved on Windows leaves a trailing CR
        if k and len(k) >= 16:
            out.append((_digest(k), role))
    return out


def keys_configured() -> bool:
    return bool(_keys())


def public_read() -> bool:
    return os.environ.get("ECHOES_PUBLIC_READ", "1") == "1"


def short_keys() -> list[str]:
    """Names of key variables that are set but too short to be used (the key itself is never returned or logged)."""
    return [f"ECHOES_{r.upper()}_KEY" for r in ("admin", "researcher", "viewer")
            if 0 < len(os.environ.get(f"ECHOES_{r.upper()}_KEY", "").strip()) < 16]


def open_access() -> bool:
    """Local single-user mode (the default): every request from this computer (a loopback address) gets full access,
    so the dashboard on the laptop does not ask for a key. Requests from any other address must present a valid key
    and get that key's role. Set ECHOES_OPEN_ACCESS=0 to require keys from this computer too (the Docker image does;
    so should any set-up that puts a proxy on the same machine in front of the server)."""
    return os.environ.get("ECHOES_OPEN_ACCESS", "1") in ("1", "all")


def open_to_all() -> bool:
    """ECHOES_OPEN_ACCESS=all gives full access whatever the address. It is for docker-compose: there the port is
    published on 127.0.0.1 only, so every request does come from this computer, but Docker hides the address it came
    from. Never use it when the port can be reached from other computers."""
    return os.environ.get("ECHOES_OPEN_ACCESS", "1") == "all"


def from_this_computer(request: Request) -> bool:
    host = request.client.host if request.client else ""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return bool(ip.is_loopback or (mapped is not None and mapped.is_loopback))


class Principal:
    def __init__(self, role: str | None, name: str):
        self.role, self.name = role, name

    def has(self, role: str) -> bool:
        return self.role is not None and ROLES[self.role] >= ROLES[role]


def principal(request: Request) -> Principal:
    if open_to_all() or (open_access() and from_this_computer(request)):
        return Principal("admin", "local")
    k = request.headers.get("x-api-key")
    if k:
        d = _digest(k)
        for kd, role in _keys():
            if hmac.compare_digest(d, kd):
                return Principal(role, role)
        raise HTTPException(401, "invalid API key")
    return Principal("viewer" if public_read() else None, "anonymous")


def require(role: str):
    def dep(p: Principal = Depends(principal)) -> Principal:
        if not p.has(role):
            if not keys_configured() and role != "viewer":
                raise HTTPException(403, f"this action needs a {role} API key, and none is configured: run `make setup` "
                                         "to create keys in .env")
            raise HTTPException(401 if p.role is None else 403, f"this action needs the {role} role")
        return p

    return dep


class RateLimiter:
    """Token bucket per client and bucket name."""

    def __init__(self):
        self.b: dict = {}
        self.lock = threading.Lock()

    def check(self, key: str, rate_per_min: float, burst: float):
        with self.lock:
            now = time.monotonic()
            tokens, last = self.b.get(key, (burst, now))
            tokens = min(burst, tokens + (now - last) * rate_per_min / 60.0)
            if tokens < 1:
                raise HTTPException(429, "rate limit exceeded; retry shortly", headers={"Retry-After": "5"})
            self.b[key] = [tokens - 1, now]


limiter = RateLimiter()
