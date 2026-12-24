"""Where something was recorded or uploaded: the place this computer's browser reports, or one the user set on a map.

A place is dict(lat, lon, accuracy_m, source, at). source says how it is known:
  device  the browser reported it at that moment
  saved   the browser reported nothing, so this is the last place it reported
  manual  the user set it by hand: it is where the animal was recorded

Names ("Near Ooty") come from the short list below, so a location never leaves the computer to be looked up.
"""
from __future__ import annotations

from .. import db

SOURCES = ("device", "saved", "manual")
AT_KM, NEAR_KM, FAR_KM = 5, 25, 100

# Town centres, latitude and longitude to 0.01 degrees (about 1 km).
TOWNS = {
    "Ooty": (11.41, 76.70), "Coonoor": (11.35, 76.80), "Kotagiri": (11.42, 76.86), "Gudalur": (11.50, 76.50),
    "Masinagudi": (11.57, 76.64), "Mettupalayam": (11.30, 76.94), "Coimbatore": (11.02, 76.96), "Pollachi": (10.66, 77.01),
    "Valparai": (10.33, 76.95), "Tiruppur": (11.11, 77.34), "Erode": (11.34, 77.72), "Salem": (11.66, 78.15),
    "Madurai": (9.93, 78.12), "Kodaikanal": (10.24, 77.49), "Tiruchirappalli": (10.79, 78.70), "Tirunelveli": (8.71, 77.76),
    "Chennai": (13.08, 80.27), "Vellore": (12.92, 79.13), "Puducherry": (11.94, 79.83), "Hosur": (12.74, 77.83),
    "Thiruvananthapuram": (8.52, 76.94), "Kochi": (9.97, 76.28), "Kumily": (9.60, 77.17), "Munnar": (10.09, 77.06),
    "Thrissur": (10.53, 76.21), "Palakkad": (10.78, 76.65), "Kozhikode": (11.26, 75.78), "Kalpetta": (11.61, 76.08),
    "Kannur": (11.87, 75.37), "Mangaluru": (12.91, 74.86), "Madikeri": (12.42, 75.74), "Mysuru": (12.30, 76.64),
    "Bengaluru": (12.97, 77.59), "Chikkamagaluru": (13.32, 75.77), "Agumbe": (13.50, 75.09), "Shivamogga": (13.93, 75.57),
    "Hubballi": (15.36, 75.12), "Belagavi": (15.85, 74.50), "Panaji": (15.49, 73.83), "Mahabaleshwar": (17.92, 73.66),
    "Pune": (18.52, 73.86), "Mumbai": (19.08, 72.88), "Hyderabad": (17.39, 78.49), "New Delhi": (28.61, 77.21),
}


def name(lat, lon, accuracy_m=None) -> str | None:
    """"Ooty", "Near Ooty", "40 km from Ooty", or None when no listed town is within 100 km."""
    if lat is None or lon is None:
        return None
    km, town = min((float(db.haversine_km(lat, lon, a, b)), t) for t, (a, b) in TOWNS.items())
    if km <= AT_KM and (accuracy_m or 0) <= 1000 * AT_KM:
        return town
    if km <= NEAR_KM:
        return f"Near {town}"
    return f"{km:.0f} km from {town}" if km <= FAR_KM else None


def clean(lat=None, lon=None, accuracy_m=None, source: str | None = None) -> dict | None:
    """A validated place, or None when none was given. Raises ValueError for coordinates that cannot be right."""
    if lat is None and lon is None:
        return None
    if lat is None or lon is None:
        raise ValueError("a location needs both a latitude and a longitude")
    try:
        lat, lon = float(lat), float(lon)
        acc = None if accuracy_m in (None, "") else float(accuracy_m)
    except (TypeError, ValueError) as e:
        raise ValueError("the location must be numbers") from e
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):  # also refuses NaN
        raise ValueError("the location is outside the map: check the latitude and longitude")
    if abs(lat) < 1e-6 and abs(lon) < 1e-6:
        raise ValueError("0, 0 is a missing location, not a place")
    acc = round(acc) if acc is not None and 0 <= acc <= 5e6 else None
    return dict(lat=round(lat, 6), lon=round(lon, 6), accuracy_m=acc, source=source if source in SOURCES else "device",
                at=db.now().isoformat())


def saved() -> dict | None:
    """The last place this computer reported (kept in the settings), labelled as such."""
    from . import settings

    s = settings.get()
    if s["camera_lat"] is None or s["camera_lon"] is None:
        return None
    src = "manual" if s["camera_place_source"] == "manual" else "saved"
    return dict(lat=s["camera_lat"], lon=s["camera_lon"], accuracy_m=s["camera_accuracy_m"], source=src, at=db.now().isoformat())


def view(p: dict | None, sensitive: bool = False, exact: bool = True) -> dict | None:
    """What a caller may see. Without exact access, a threatened species gets the 0.2 degree grid, named from the grid
    point so that the name gives nothing away either."""
    if not p or p.get("lat") is None or p.get("lon") is None:
        return None
    hide = sensitive and not exact
    lat, lon = (p["lat"], p["lon"]) if exact else db.public_coords(p["lat"], p["lon"], sensitive)
    acc = None if hide else p.get("accuracy_m")
    return dict(lat=lat, lon=lon, accuracy_m=acc, source=p.get("source"), area=hide, name=name(lat, lon, 22000 if hide else acc))
