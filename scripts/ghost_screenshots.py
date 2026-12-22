"""Screenshots of the Ghost Lens tab through Chrome DevTools Protocol (headless, own profile, own port).

usage (ECHOES running): python scripts/ghost_screenshots.py docs/ghost/screenshots [http://127.0.0.1:8000]
Needs Chrome and the websockets package (in the ECHOES environment).
"""
import asyncio
import base64
import json
import subprocess
import tempfile
import sys
import time
import urllib.request
from pathlib import Path

import websockets

OUT = Path(sys.argv[1])
BASE = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 9333
PROFILE = Path(tempfile.gettempdir()) / "echoes-ghost-chrome"  # own headless profile, outside the repo
OUT.mkdir(parents=True, exist_ok=True)


class Tab:
    def __init__(self, ws):
        self.ws, self.n, self.pending, self.errors = ws, 0, {}, []

    async def pump(self):
        async for msg in self.ws:
            m = json.loads(msg)
            if "id" in m and m["id"] in self.pending:
                self.pending.pop(m["id"]).set_result(m)
            elif m.get("method") == "Runtime.exceptionThrown":
                self.errors.append(m["params"]["exceptionDetails"].get("text", "") + " " +
                                   json.dumps(m["params"]["exceptionDetails"].get("exception", {}).get("description", ""))[:300])
            elif m.get("method") == "Runtime.consoleAPICalled" and m["params"]["type"] in ("error", "assert"):
                self.errors.append(" ".join(str(a.get("value", a.get("description", ""))) for a in m["params"]["args"])[:300])

    async def send(self, method, **params):
        self.n += 1
        fut = asyncio.get_event_loop().create_future()
        self.pending[self.n] = fut
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        r = await asyncio.wait_for(fut, 60)
        if "error" in r:
            raise RuntimeError(f"{method}: {r['error']}")
        return r.get("result", {})

    async def js(self, expr):
        r = await self.send("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    async def wait_for(self, expr, timeout=40):
        t = time.time()
        while time.time() - t < timeout:
            if await self.js(expr):
                return True
            await asyncio.sleep(0.25)
        raise TimeoutError(expr)

    async def shot(self, name, rect, scale=1.5):
        x, y, w, h = rect
        r = await self.send("Page.captureScreenshot", format="png", captureBeyondViewport=True,
                            clip={"x": x, "y": y, "width": w, "height": h, "scale": scale})
        (OUT / name).write_bytes(base64.b64decode(r["data"]))
        print(f"  {name}: {int(w)}x{int(h)}")


UNPIN = """(() => { const st = document.createElement('style'); st.textContent = 'header.top { position: static !important; } '
  + 'dialog.gl-drawer { max-height: none !important; } dialog.gl-drawer .table-wrap { max-height: none !important; }';
  document.head.append(st); return true; })()"""

RECT = """(sel, i, pad) => { const el = typeof sel === 'string' ? document.querySelectorAll(sel)[i] : sel;
  const r = el.getBoundingClientRect(); return [r.left - pad + scrollX, r.top - pad + scrollY, r.width + 2 * pad, r.height + 2 * pad]; }"""


async def main():
    proc = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={PROFILE}",
                             "--no-first-run", "--no-default-browser-check", "--hide-scrollbars", "--disable-gpu",
                             "--window-size=1440,1000", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list", timeout=1).read())
                page = next(t for t in tabs if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.5)
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=2 ** 28) as ws:
            tab = Tab(ws)
            pump = asyncio.create_task(tab.pump())
            await tab.send("Page.enable")
            await tab.send("Runtime.enable")
            await tab.send("Emulation.setDeviceMetricsOverride", width=1440, height=1000, deviceScaleFactor=1, mobile=False)

            async def load(hash_, ready):
                await tab.send("Page.navigate", url=f"{BASE}/{hash_}")
                await tab.wait_for(ready)
                await asyncio.sleep(2.5)  # charts finish drawing

            secs = "document.querySelectorAll('.ghost-page section.gl-block')"
            await load("#/ghost", f"{secs}.length >= 7 && document.querySelectorAll('.ghost-page .js-plotly-plot').length >= 8")
            rect = f"({RECT})"
            # 01: the whole app with the new tab selected (viewport)
            await tab.shot("01_app_ghost_tab.png", [0, 0, 1440, 1000], scale=1)
            await tab.js(UNPIN)
            # 02: headline (title, lede, tiles, sentence)
            top = await tab.js(f"{rect}('.ghost-page h1', 0, 0)")
            head = await tab.js(f"{rect}('.ghost-page section', 0, 0)")
            await tab.shot("02_headline.png", [head[0] - 16, top[1] - 16, head[2] + 32, head[1] + head[3] - top[1] + 32])
            names = ["03_regions.png", "04_autopsy.png", "05_labels.png", "06_twins.png", "07_budget.png", "08_doctor.png", "09_honest.png"]
            for i, n in enumerate(names):
                await tab.js(f"{secs}[{i}].scrollIntoView()")
                await asyncio.sleep(0.4)
                await tab.shot(n, await tab.js(f"{rect}('.ghost-page section.gl-block', {i}, 16)"))
            # 10: the autopsy waterfall for one misleading trend (SP01 South)
            await tab.js("""(() => { const b = [...document.querySelectorAll('.gl-cell')]; const i = b.findIndex(x => x.closest('.gl-grid') &&
                  x.parentElement && x.textContent.includes('Hidden decline')); const rows = [...document.querySelectorAll('.gl-cell')];
                  rows[2].click(); })()""")
            await asyncio.sleep(1.5)
            await tab.shot("10_autopsy_sp01_south.png", await tab.js(f"{rect}('.ghost-page section.gl-block', 1, 16)"))
            # 11: live re-plan at a small budget
            await tab.js("""(() => { const s = document.querySelector('.gl-slider'); s.value = 12; s.dispatchEvent(new Event('input', {bubbles: true}));
                  s.dispatchEvent(new Event('change', {bubbles: true})); })()""")
            await asyncio.sleep(2.5)
            await tab.shot("11_budget_12_units.png", await tab.js(f"{rect}('.ghost-page section.gl-block', 4, 16)"))

            # 12: the site panel for SITE-110 (a CAL site: held-out answer next to the truth)
            await tab.send("Emulation.setDeviceMetricsOverride", width=1440, height=1500, deviceScaleFactor=1, mobile=False)
            await tab.send("Emulation.setDeviceMetricsOverride", width=1440, height=2200, deviceScaleFactor=1, mobile=False)
            await load("#/ghost/SITE-110", "document.querySelector('dialog.gl-drawer[open] .js-plotly-plot') !== null")
            await tab.js(UNPIN)
            await asyncio.sleep(1.0)
            await tab.js("document.querySelector('dialog.gl-drawer').scrollTop = 0")
            await asyncio.sleep(0.5)
            await tab.shot("12_site_SITE-110.png", await tab.js(f"{rect}(document.querySelector('dialog.gl-drawer'), 0, 0)"))
            # 13: a BLIND site from the plan
            blind = await tab.js("fetch('/api/ghost/plan').then(r => r.json()).then(p => p.sites[0].site_id)")
            await load(f"#/ghost/{blind}", "document.querySelector('dialog.gl-drawer[open] .js-plotly-plot') !== null")
            await tab.js(UNPIN)
            await asyncio.sleep(1.0)
            await tab.shot(f"13_site_{blind}.png", await tab.js(f"{rect}(document.querySelector('dialog.gl-drawer'), 0, 0)"))
            pump.cancel()
            print("page errors:", tab.errors or "none")
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except Exception:
            proc.kill()


asyncio.run(main())
