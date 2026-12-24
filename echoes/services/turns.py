"""One picture at a time.

Every picture model uses all processor cores. Two pictures analysed side by side therefore slow each other down: measured
on the demo laptop, a live picture took 28 s while a recording was being analysed in the background, and 4 to 8 s alone.
So the work takes turns, one short step at a time, and the live camera goes first: nobody is watching the recording yet.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

_cv = threading.Condition()
_owner: int | None = None
_live = 0  # live pictures waiting for their turn


@contextmanager
def turn(live: bool = False):
    """Hold this around one step of heavy work (a picture, or one batch of animals). Safe to nest in the same thread."""
    global _owner, _live
    me = threading.get_ident()
    if _owner == me:
        yield
        return
    with _cv:
        _live += live
        try:
            _cv.wait_for(lambda: _owner is None and (live or not _live))
            _owner = me
        finally:
            _live -= live
    try:
        yield
    finally:
        with _cv:
            _owner = None
            _cv.notify_all()
