"""Save the terrain (height) tiles of the study area, so the 3D map still has mountains without internet.

    python scripts/save_terrain.py            zoom 5 to 9: 366 tiles, about 28 MB, into $ECHOES_STORE/terrain
    python scripts/save_terrain.py --check    only report what is saved

Source: Terrain Tiles on AWS (terrarium encoding), open data; credits:
https://github.com/tilezen/joerd/blob/master/docs/attribution.md  The tiles are data: they never go into Git.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from echoes.config import ECO_BBOX, STORE  # noqa: E402

URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
OUT = STORE / "terrain"
ZOOMS = range(5, 10)
PNG = b"\x89PNG\r\n\x1a\n"


def tile(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def wanted() -> list[tuple[int, int, int]]:
    out = []
    for z in ZOOMS:
        x0, y0 = tile(ECO_BBOX["lon"][0], ECO_BBOX["lat"][1], z)
        x1, y1 = tile(ECO_BBOX["lon"][1], ECO_BBOX["lat"][0], z)
        out += [(z, x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    return out


def good(f: Path) -> bool:
    return f.exists() and f.stat().st_size > 100 and f.open("rb").read(8) == PNG


def fetch(t: tuple[int, int, int]) -> str | None:
    z, x, y = t
    f = OUT / str(z) / str(x) / f"{y}.png"
    if good(f):
        return None
    err = "?"
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL.format(z=z, x=x, y=y), headers={"User-Agent": "terrain-pack/1.0"}), timeout=30) as r:
                b = r.read()
            if b[:8] != PNG:
                raise ValueError("not a PNG")
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".part")
            tmp.write_bytes(b)
            tmp.replace(f)
            return None
        except Exception as e:  # noqa: BLE001 - reported below, tile by tile
            err = f"{z}/{x}/{y}: {type(e).__name__}: {e}"
            time.sleep(1 + i)
    return err


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--check", action="store_true")
    a = a.parse_args()
    todo = wanted()
    errs = [] if a.check else [e for e in ThreadPoolExecutor(8).map(fetch, todo) if e]
    have = [t for t in todo if good(OUT / str(t[0]) / str(t[1]) / f"{t[2]}.png")]
    size = sum((OUT / str(z) / str(x) / f"{y}.png").stat().st_size for z, x, y in have)
    print(f"terrain tiles saved: {len(have)} of {len(todo)}, {size / 1e6:.1f} MB, in {OUT}")
    for e in errs[:5]:
        print("failed:", e)
    if len(have) == len(todo) and not a.check:  # the app only uses a complete pack
        (OUT / "pack.json").write_text(json.dumps(dict(
            minzoom=min(ZOOMS), maxzoom=max(ZOOMS), tiles=len(have), bytes=size, encoding="terrarium",
            bounds=[ECO_BBOX["lon"][0], ECO_BBOX["lat"][0], ECO_BBOX["lon"][1], ECO_BBOX["lat"][1]],
            source="Terrain Tiles on AWS", credits="https://github.com/tilezen/joerd/blob/master/docs/attribution.md")), encoding="utf8")
    return 0 if len(have) == len(todo) else 1


if __name__ == "__main__":
    raise SystemExit(main())
