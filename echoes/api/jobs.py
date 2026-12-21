"""Background jobs persisted in the database (queued -> running -> completed | failed | cancelled).

Analyses run one at a time on a dedicated worker (they use most CPU cores); long maintenance jobs (retraining,
re-clustering, acquisition, evaluation) run on a second worker. Jobs that were running when the server stopped are
marked failed on start-up with the reason; queued analysis jobs are resumed.
"""
from __future__ import annotations

import os
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from sqlalchemy import select

from .. import db

_analysis = ThreadPoolExecutor(1, thread_name_prefix="analysis")
_maintenance = ThreadPoolExecutor(1, thread_name_prefix="maintenance")
HANDLERS: dict[str, Callable] = {}
ANALYSIS_KINDS = ("analyze", "visit")  # model inference jobs share the single analysis worker


def handler(kind: str):
    def deco(fn):
        HANDLERS[kind] = fn
        return fn

    return deco


def submit(kind: str, params: dict, job_id: str | None = None) -> str:
    job_id = job_id or uuid.uuid4().hex
    with db.session() as s:
        if s.get(db.Job, job_id) is None:
            s.add(db.Job(id=job_id, kind=kind, status="queued", params=params, log=[]))
    if os.environ.get("ECHOES_JOBS_DISABLED") != "1":  # tests record jobs without executing them
        (_analysis if kind in ANALYSIS_KINDS else _maintenance).submit(_run, job_id)
    return job_id


def _run(job_id: str):
    with db.session() as s:
        j = s.get(db.Job, job_id)
        if j is None or j.status != "queued":
            return  # cancelled before it started
        j.status, j.started = "running", db.now()
        kind, params = j.kind, dict(j.params or {})
    try:
        res = HANDLERS[kind](job_id, **params)
        db.job_update(job_id, status="completed", progress=1.0, result=res if isinstance(res, dict) else {"result": res},
                      finished=db.now(), message="completed")
    except Exception as e:
        db.job_update(job_id, status="failed", error=f"{type(e).__name__}: {e}"[:2000], finished=db.now(),
                      message="failed: " + traceback.format_exc(limit=4)[-800:])


def cancel(job_id: str) -> str:
    with db.session() as s:
        j = s.get(db.Job, job_id)
        if j is None:
            raise KeyError(job_id)
        if j.status == "queued":
            j.status, j.finished = "cancelled", db.now()
            if j.kind == "analyze":
                o = s.get(db.Observation, (j.params or {}).get("observation_id"))
                if o is not None:
                    o.status = "cancelled"
            return "cancelled"
        return j.status  # running jobs finish; completed/failed jobs are unchanged


def recover():
    """On start-up: running -> failed (interrupted); queued analysis jobs are re-submitted."""
    with db.session() as s:
        stuck = s.scalars(select(db.Job).where(db.Job.status == "running")).all()
        for j in stuck:
            j.status, j.error, j.finished = "failed", "interrupted: the server stopped while this job was running", db.now()
            if j.kind == "analyze":
                o = s.get(db.Observation, (j.params or {}).get("observation_id"))
                if o is not None and o.status == "processing":
                    o.status = "failed"
                    o.error = "interrupted by a server restart; re-run the analysis"
        queued = [j.id for j in s.scalars(select(db.Job).where(db.Job.status == "queued")).all()]
    if os.environ.get("ECHOES_JOBS_DISABLED") == "1":
        queued = []
    for jid in queued:
        with db.session() as s:
            kind = s.get(db.Job, jid).kind
        (_analysis if kind in ANALYSIS_KINDS else _maintenance).submit(_run, jid)
    return dict(failed=len(stuck), resumed=len(queued))
