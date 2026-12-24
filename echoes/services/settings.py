"""User settings for the live camera, video extraction and alerts (stored in the app_settings table)."""
from __future__ import annotations

from .. import db

KEY = "app"
DEFAULTS = dict(
    absence_timeout_s=15.0,        # a live visit ends after the species has been absent this long
    live_interval_s=1.0,           # minimum gap between live frame analyses (each analysis takes a few seconds on CPU)
    upload_max_mb=500,             # largest accepted video upload
    video_max_images=12,           # clearest frames kept from a video
    video_timeline_max_frames=240, # frames analysed across the whole video (one per video_sample_every_s; spread evenly
                                   # over longer videos)
    video_sample_every_s=1.0,      # candidate frame spacing
    video_min_support_frames=2,    # a species named in fewer analysed frames than this is listed for review, not reported
    min_sharpness=60.0,            # Laplacian variance below this = blurred (same measure as the image-quality module)
    min_brightness=0.08,           # mean luminance below this = too dark
    dedupe_hamming=6,              # perceptual-hash distance at or below this = near-duplicate frame
    combine_max_images=3,          # most confident frames passed to the existing fusion step
    dangerous_taxa=[],             # taxon ids marked dangerous in the Alerts tab
    alarm_volume=0.8,
    alarm_muted=False,
    camera_lat=None,               # last known place of this computer: used when the browser reports none
    camera_lon=None,
    camera_accuracy_m=None,
    camera_place_source=None,      # device (reported by the browser) | manual (set by the user on a map)
    behaviour_enabled=False,       # run the attached behaviour model (see README) after species detection
    behaviour_timeout_s=120.0,
)
RANGES = dict(absence_timeout_s=(3, 600), live_interval_s=(0.2, 30), upload_max_mb=(1, 4096), video_max_images=(1, 48),
              video_timeline_max_frames=(1, 1200), video_sample_every_s=(0.2, 30), video_min_support_frames=(1, 30),
              min_sharpness=(0, 5000),
              min_brightness=(0, 1), dedupe_hamming=(0, 32), combine_max_images=(1, 12), alarm_volume=(0, 1),
              behaviour_timeout_s=(5, 3600))


def get() -> dict:
    with db.session() as s:
        row = s.get(db.AppSetting, KEY)
        stored = dict(row.value) if row else {}
    out = dict(DEFAULTS)
    out.update({k: v for k, v in stored.items() if k in DEFAULTS})
    return out


def validate(patch: dict) -> dict:
    clean, errors = {}, []
    for k, v in patch.items():
        if k not in DEFAULTS:
            errors.append(f"unknown setting {k!r}")
            continue
        if k in RANGES:
            try:
                v = float(v)
            except (TypeError, ValueError):
                errors.append(f"{k} must be a number")
                continue
            lo, hi = RANGES[k]
            if not lo <= v <= hi:
                errors.append(f"{k} must be between {lo} and {hi}")
                continue
            if isinstance(DEFAULTS[k], int) and not isinstance(DEFAULTS[k], bool):
                v = int(round(v))
        elif k in ("alarm_muted", "behaviour_enabled"):
            v = bool(v)
        elif k == "dangerous_taxa":
            try:
                v = sorted({int(x) for x in (v or [])})
            except (TypeError, ValueError):
                errors.append("dangerous_taxa must be a list of taxon ids")
                continue
        elif k in ("camera_lat", "camera_lon"):
            if v in (None, ""):
                v = None
            else:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    errors.append(f"{k} must be a number or empty")
                    continue
                lim = 90 if k == "camera_lat" else 180
                if not -lim <= v <= lim:
                    errors.append(f"{k} out of range")
                    continue
        elif k == "camera_accuracy_m":
            try:
                v = None if v in (None, "") else round(float(v))
            except (TypeError, ValueError):
                errors.append("camera_accuracy_m must be a number or empty")
                continue
        elif k == "camera_place_source" and v not in (None, "device", "manual"):
            errors.append("camera_place_source must be device or manual")
            continue
        clean[k] = v
    if errors:
        raise ValueError("; ".join(errors))
    return clean


def update(patch: dict) -> dict:
    clean = validate(patch)
    with db.session() as s:
        row = s.get(db.AppSetting, KEY)
        cur = dict(row.value) if row else {}
        cur.update(clean)
        if row is None:
            s.add(db.AppSetting(key=KEY, value=cur))
        else:
            row.value = cur
    return get()


def is_dangerous(taxon_id) -> bool:
    return taxon_id is not None and int(taxon_id) in set(get()["dangerous_taxa"])
