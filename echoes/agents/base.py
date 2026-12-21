"""Agent base: typed results, timeouts, retries and structured execution traces.

Every agent performs real computation (models, algorithms, data services). A failed agent returns a FAILED result
with the error; the orchestrator continues with the remaining evidence instead of crashing the observation.
"""
from __future__ import annotations

import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

OK, FAILED, SKIPPED, TIMEOUT = "completed", "failed", "skipped", "timeout"
_pool = ThreadPoolExecutor(8, thread_name_prefix="agent")


@dataclass
class AgentResult:
    agent: str
    status: str
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    retries: int = 0
    model_version: str | None = None
    inputs: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == OK

    def trace(self) -> dict:
        d = asdict(self)
        d.pop("output")
        return d


class Agent:
    name = "agent"
    timeout_s = 120.0
    retries = 0
    transient = (OSError, TimeoutError, ConnectionError)

    def version(self) -> str | None:
        return None

    def run(self, fn: Callable, *args, inputs: dict | None = None, **kw) -> AgentResult:
        t0 = time.perf_counter()
        attempt, last = 0, None
        while attempt <= self.retries:
            fut = _pool.submit(fn, *args, **kw)
            try:
                out = fut.result(timeout=self.timeout_s)
                return AgentResult(self.name, OK, out, None, (time.perf_counter() - t0) * 1000, attempt,
                                   self._safe_version(), inputs or {})
            except FutTimeout:
                return AgentResult(self.name, TIMEOUT, None, f"timed out after {self.timeout_s:.0f} s",
                                   (time.perf_counter() - t0) * 1000, attempt, self._safe_version(), inputs or {})
            except self.transient as e:
                last = e
                attempt += 1
                time.sleep(0.5 * attempt)
            except Exception as e:
                tb = traceback.format_exc(limit=3)
                return AgentResult(self.name, FAILED, None, f"{type(e).__name__}: {e}"[:600] + "\n" + tb[-600:],
                                   (time.perf_counter() - t0) * 1000, attempt, self._safe_version(), inputs or {})
        return AgentResult(self.name, FAILED, None, f"{type(last).__name__}: {last}"[:600],
                           (time.perf_counter() - t0) * 1000, attempt - 1, self._safe_version(), inputs or {})

    def _safe_version(self):
        try:
            return self.version()
        except Exception:
            return None
