"""Environmental covariates for any point: WorldClim 2.1 bioclim (10 arc-minute), WorldClim 2.1 elevation
(2.5 arc-minute, SRTM-derived), season, local hour and a derived habitat zone (labelled as model-derived)."""
from __future__ import annotations

import json
from datetime import datetime
from functools import lru_cache

import numpy as np

from ...config import RAW

WC_DIR = RAW / "worldclim"
BIOS = {1: "bio1_mean_temp", 4: "bio4_temp_seasonality", 5: "bio5_max_temp_warmest", 6: "bio6_min_temp_coldest",
        12: "bio12_annual_precip", 15: "bio15_precip_seasonality", 16: "bio16_precip_wettest_q", 17: "bio17_precip_driest_q"}


@lru_cache(maxsize=1)
def _rasters() -> dict:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    out = {}
    for b in BIOS:
        f = WC_DIR / f"wc2.1_10m_bio_{b}.tif"
        if f.exists():
            a = np.array(Image.open(f), dtype=np.float32)
            a[a < -1e30] = np.nan
            out[b] = a
    return out


def worldclim_at(lat: float, lon: float) -> dict:
    r = _rasters()
    if not r or lat is None or lon is None:
        return {BIOS[b]: None for b in BIOS}
    any_a = next(iter(r.values()))
    h, w = any_a.shape
    row = int((90 - lat) / 180 * h)
    col = int((lon + 180) / 360 * w)
    row, col = min(max(row, 0), h - 1), min(max(col, 0), w - 1)
    out = {}
    for b, a in r.items():
        v = a[row, col]
        out[BIOS[b]] = None if np.isnan(v) else float(v)
    return out


@lru_cache(maxsize=1)
def _elev_raster():
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    f = WC_DIR / "wc2.1_2.5m_elev.tif"
    if not f.exists():
        return None
    a = np.array(Image.open(f), dtype=np.float32)
    a[a < -1e4] = np.nan
    return a


def elevation_at(lat: float, lon: float, online: bool = False) -> float | None:
    """Elevation (m) from the WorldClim 2.1 2.5-arc-minute raster (SRTM-derived). The same source is used for
    training points and live observations, so the ecology model sees consistent inputs. `online` is accepted for
    backwards compatibility and ignored: no network call is made."""
    if lat is None or lon is None:
        return None
    a = _elev_raster()
    if a is None:
        return None
    h, w = a.shape
    row = min(max(int((90 - lat) / 180 * h), 0), h - 1)
    col = min(max(int((lon + 180) / 360 * w), 0), w - 1)
    v = a[row, col]
    return None if np.isnan(v) else float(v)


def season(month: int | None) -> str | None:
    if not month:
        return None
    return {12: "winter", 1: "winter", 2: "winter", 3: "pre-monsoon", 4: "pre-monsoon", 5: "pre-monsoon",
            6: "monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon", 10: "post-monsoon", 11: "post-monsoon"}[month]


def habitat_zone(elev: float | None, precip: float | None) -> str | None:
    """Derived from elevation and climate (not an observed land-cover class)."""
    if elev is None and precip is None:
        return None
    band = None if elev is None else ("lowland" if elev < 300 else "foothill" if elev < 800 else
                                      "mid-elevation" if elev < 1500 else "montane" if elev < 2000 else "upper montane")
    moist = None if precip is None else ("arid" if precip < 750 else "dry" if precip < 1250 else
                                         "moist" if precip < 2500 else "wet")
    return " ".join(x for x in (moist, band) if x)


def parse_time(observed_on: str | None, time_observed_at: str | None) -> dict:
    """Validated date parts. Invalid or future dates become missing (never invented)."""
    out = dict(date=None, month=None, year=None, hour=None, doy=None, time_valid=False)
    now = datetime.now()
    if observed_on:
        try:
            d = datetime.strptime(observed_on[:10], "%Y-%m-%d")
            if datetime(1900, 1, 1) <= d <= now:
                out.update(date=d.strftime("%Y-%m-%d"), month=d.month, year=d.year, doy=d.timetuple().tm_yday)
        except ValueError:
            pass
    if time_observed_at:
        try:
            t = datetime.fromisoformat(time_observed_at.replace("Z", "+00:00"))
            out.update(hour=t.hour + t.minute / 60, time_valid=True)
        except ValueError:
            pass
    return out


def valid_coords(lat, lon) -> bool:
    try:
        return lat is not None and lon is not None and -90 <= float(lat) <= 90 and -180 <= float(lon) <= 180 \
            and not (abs(float(lat)) < 1e-6 and abs(float(lon)) < 1e-6)
    except (TypeError, ValueError):
        return False


def covariates(lat, lon, month=None, hour=None, online: bool = False) -> dict:
    """Everything the ecology model reads for one point. Missing inputs stay missing."""
    ok = valid_coords(lat, lon)
    wc = worldclim_at(lat, lon) if ok else {BIOS[b]: None for b in BIOS}
    el = elevation_at(lat, lon, online=online) if ok else None
    cov = dict(lat=float(lat) if ok else None, lon=float(lon) if ok else None, elevation=el, month=month, hour=hour,
               month_sin=None if not month else float(np.sin(2 * np.pi * month / 12)),
               month_cos=None if not month else float(np.cos(2 * np.pi * month / 12)),
               hour_sin=None if hour is None else float(np.sin(2 * np.pi * hour / 24)),
               hour_cos=None if hour is None else float(np.cos(2 * np.pi * hour / 24)))
    cov.update(wc)
    cov["season"] = season(month)
    cov["habitat_zone"] = habitat_zone(el, wc.get("bio12_annual_precip"))
    return cov


ECO_FEATURES = ["lat", "lon", "elevation", "month_sin", "month_cos", "hour_sin", "hour_cos"] + list(BIOS.values())
