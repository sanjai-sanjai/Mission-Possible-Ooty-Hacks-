"""Sends the dashboard files so that a browser never mixes an old saved copy with a new page.

Without a Cache-Control header a browser may reuse a saved script for days without asking. After an update it then ran
the old scripts with the new design, and the pages stayed empty (seen on 23 Dec 2026). So two things happen here:
every file is sent with "no-cache" (keep a copy, but ask first: an unchanged file costs only a tiny 304 answer), and
the page links each script and style sheet with its version, so a copy saved earlier has another address.
"""
from __future__ import annotations

import re
from pathlib import Path

from fastapi.staticfiles import StaticFiles
from starlette.responses import HTMLResponse

LINK = re.compile(r'(?P<attr>(?:src|href)=")(?P<file>(?:js|css|vendor)/[^"?#]+)"')


def versioned(html: str, root: Path) -> str:
    """index.html with ?v=<time of the last change> on every script and style sheet of ours"""
    def one(m):
        f = root / m["file"]
        return f'{m["attr"]}{m["file"]}?v={f.stat().st_mtime_ns:x}"' if f.is_file() else m[0]

    return LINK.sub(one, html)


class Pages(StaticFiles):
    def file_response(self, full_path, stat_result, scope, status_code=200):
        f = Path(full_path)
        if f.name == "index.html":
            r = HTMLResponse(versioned(f.read_text("utf8"), Path(str(self.directory))), status_code=status_code)
        else:
            r = super().file_response(full_path, stat_result, scope, status_code)
        r.headers["Cache-Control"] = "no-cache"
        return r
