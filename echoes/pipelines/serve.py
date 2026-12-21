"""make run / make stop / make test.

`run` starts the API + dashboard as a background process, records its PID, and reports success only after the
health endpoint answers. `stop` terminates exactly that process. `test` runs the pytest suite.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request

from ..config import LOGS, REPO, STORE

PIDF = STORE / "run" / "api.json"


def _health(url: str, timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(url + "/api/health", timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def run(profile, args):
    host = os.environ.get("ECHOES_HOST", "127.0.0.1")
    port = int(os.environ.get("ECHOES_PORT", "8000"))
    url = f"http://{host}:{port}"
    if PIDF.exists():
        info = json.loads(PIDF.read_text())
        if _health(info["url"]):
            print(f"already running: {info['url']} (pid {info['pid']})")
            return True
    PIDF.parent.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    out = open(LOGS / "api.log", "ab")
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | 0x08000000  # CREATE_NO_WINDOW
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "echoes.api.app:app", "--host", host, "--port", str(port),
                          "--workers", "1"], cwd=str(REPO), stdout=out, stderr=subprocess.STDOUT, creationflags=flags,
                         start_new_session=os.name != "nt")
    PIDF.write_text(json.dumps(dict(pid=p.pid, url=url, started=time.strftime("%Y-%m-%dT%H:%M:%S"))))
    for _ in range(120):
        time.sleep(1)
        h = _health(url)
        if h:
            print(f"ECHOES is up: {url}  (API docs {url}/docs, pid {p.pid}, health {h['status']})")
            return True
        if p.poll() is not None:
            print(f"the server exited with code {p.returncode}; see {LOGS / 'api.log'}")
            return False
    print(f"no health response after 120 s; see {LOGS / 'api.log'}")
    return False


def stop(profile, args):
    if not PIDF.exists():
        print("not running (no PID file)")
        return True
    info = json.loads(PIDF.read_text())
    pid = info["pid"]
    try:
        import psutil

        pr = psutil.Process(pid)
        if "uvicorn" not in " ".join(pr.cmdline()):
            print(f"pid {pid} is not the ECHOES server; not touching it")
        else:
            for c in pr.children(recursive=True):
                c.terminate()
            pr.terminate()
            pr.wait(15)
            print(f"stopped pid {pid}")
    except Exception as e:
        print(f"process {pid} not found ({e}); removing stale PID file")
    PIDF.unlink(missing_ok=True)
    return True


def test(profile, args):
    cmd = [sys.executable, "-m", "pytest", "-q", str(REPO / "tests")] + (args.rest or [])
    return subprocess.call(cmd, cwd=str(REPO)) == 0
