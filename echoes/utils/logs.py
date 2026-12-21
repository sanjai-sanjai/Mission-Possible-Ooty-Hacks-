"""Timestamped console and file logging."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from ..config import LOGS


def log(msg: str, file: str = "echoes.log") -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(Path(LOGS) / file, "a", encoding="utf8") as f:
            f.write(line + "\n")
    except OSError:
        print("(could not write log file)", file=sys.stderr)
