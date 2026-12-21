"""Behaviour-model slot (interface only). Until a model is attached, analyze_behaviour returns status "not_connected".

To connect a model: set ECHOES_BEHAVIOUR_MODEL=package.module:function in .env (the function receives the input dict
below and returns the output dict), then enable "behaviour_enabled" in the Alerts tab settings or via
PUT /api/settings. It runs after species detection, in the background, with a timeout; a failure or delay never
blocks species results, History saving or alarms.

Input : {visitId, mediaPath, mediaType, species, detections, startTime, endTime}
Output: {status, primaryBehaviour, confidence, explanation, segments: [{startSec, endSec, behaviour, confidence}]}
status: "not_connected" | "processing" | "completed" | "failed"
"""
from __future__ import annotations

import importlib
import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FTimeout

_pool = ThreadPoolExecutor(1, thread_name_prefix="behaviour")
NOT_CONNECTED = dict(status="not_connected", primaryBehaviour=None, confidence=None,
                     explanation="Behaviour analysis not connected yet", segments=[])


def _model():
    spec = os.environ.get("ECHOES_BEHAVIOUR_MODEL", "").strip()
    if not spec or ":" not in spec:
        return None
    mod, fn = spec.split(":", 1)
    return getattr(importlib.import_module(mod), fn)


def connected() -> bool:
    from . import settings

    try:
        return bool(settings.get()["behaviour_enabled"]) and _model() is not None
    except Exception:
        return False


def _validate(out) -> dict:
    if not isinstance(out, dict) or out.get("status") not in ("completed", "failed", "processing"):
        return dict(NOT_CONNECTED, status="failed", explanation="the behaviour model returned an invalid result")
    segs = []
    for s in out.get("segments") or []:
        try:
            segs.append(dict(startSec=float(s["startSec"]), endSec=float(s["endSec"]), behaviour=str(s["behaviour"]),
                             confidence=None if s.get("confidence") is None else float(s["confidence"])))
        except (KeyError, TypeError, ValueError):
            continue
    conf = out.get("confidence")
    return dict(status=out["status"], primaryBehaviour=out.get("primaryBehaviour"),
                confidence=None if conf is None else float(conf), explanation=out.get("explanation"), segments=segs)


def analyze_behaviour(inp: dict) -> dict:
    """Returns not_connected unless a model is attached and enabled. Never raises."""
    from . import settings

    if not connected():
        return dict(NOT_CONNECTED)
    try:
        fn = _model()
        fut = _pool.submit(fn, dict(inp))
        return _validate(fut.result(timeout=float(settings.get()["behaviour_timeout_s"])))
    except FTimeout:
        return dict(NOT_CONNECTED, status="failed", explanation="the behaviour model timed out")
    except Exception as e:
        return dict(NOT_CONNECTED, status="failed", explanation=f"the behaviour model failed: {e!r}"[:300])
