"""3D map: safe locations (the exact place of a threatened species never leaves the server while the switch is on)
and the saved terrain tiles."""
import json

import pytest

from conftest import ADMIN, RESEARCHER
from echoes import db

EXACT = (11.412345, 76.698765)  # made-up test place, not a real sighting
PLAIN = (10.123456, 76.987654)


@pytest.fixture(scope="module")
def two_sightings(client):
    rows = []
    with db.session() as s:
        for oid, (lat, lon), sens in (("t3d-sensitive", EXACT, True), ("t3d-plain", PLAIN, False)):
            la, lo = db.public_coords(lat, lon, sens)
            s.add(db.Observation(id=oid, status="done", decision="KNOWN_SPECIES", lat=lat, lon=lon, lat_public=la, lon_public=lo,
                                 sensitive=sens))
            rows.append(oid)
        s.commit()
    yield {"sensitive": rows[0], "plain": rows[1]}
    with db.session() as s:
        for oid in rows:
            s.delete(s.get(db.Observation, oid))
        s.commit()


def _feature(body, oid):
    return next(f for f in body["features"] if f["properties"]["id"] == oid)


@pytest.mark.parametrize("headers", [{}, RESEARCHER, ADMIN])
def test_safe_locations_is_the_default_for_every_role(client, two_sightings, headers):
    r = client.get("/api/map/observations", headers=headers)
    body = r.json()
    assert body["safe"] is True
    for exact in (str(EXACT[0]), str(EXACT[1]), str(EXACT[0])[:7], str(EXACT[1])[:7]):
        assert exact not in r.text, "an exact coordinate of a sensitive species is in the response"
    f = _feature(body, two_sightings["sensitive"])
    lon, lat = f["geometry"]["coordinates"]
    assert (lat, lon) == db.public_coords(*EXACT, True)
    assert abs(lat / 0.2 - round(lat / 0.2)) < 1e-6 and abs(lon / 0.2 - round(lon / 0.2)) < 1e-6
    assert f["properties"]["approximate"] and f["properties"]["sensitive"] and body["approximate"] >= 1
    g = _feature(body, two_sightings["plain"])
    assert not g["properties"]["approximate"] and g["geometry"]["coordinates"] == [round(PLAIN[1], 4), round(PLAIN[0], 4)]


def test_safe_locations_on_this_computer_too(two_sightings, monkeypatch):
    """The laptop has full access (loopback = admin). The switch must still hide the exact place there."""
    from fastapi.testclient import TestClient

    from echoes.api.app import app

    monkeypatch.setenv("ECHOES_OPEN_ACCESS", "1")
    local = TestClient(app, client=("127.0.0.1", 50000))
    assert str(EXACT[0]) not in local.get("/api/map/observations").text
    assert str(EXACT[0]) not in local.get("/api/map/observations?safe=1&decision=KNOWN_SPECIES").text
    assert str(EXACT[0]) in local.get("/api/map/observations?safe=0").text  # switched off on purpose: role decides


def test_switch_off_needs_the_right_role(client, two_sightings):
    for headers, allowed in (({}, False), (RESEARCHER, False), (ADMIN, True)):
        r = client.get("/api/map/observations?safe=0", headers=headers)
        assert (str(EXACT[0]) in r.text) is allowed
        assert _feature(r.json(), two_sightings["sensitive"])["properties"]["approximate"] is not allowed


def test_terrain_pack(client, tmp_path, monkeypatch):
    from echoes.api import app as mod

    monkeypatch.setattr(mod, "TERRAIN", tmp_path)
    assert client.get("/api/map/terrain").json()["available"] is False
    assert client.get("/api/map/terrain/5/22/14.png").status_code == 404
    (tmp_path / "5" / "22").mkdir(parents=True)
    (tmp_path / "5" / "22" / "14.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "pack.json").write_text(json.dumps({"minzoom": 5, "maxzoom": 9, "tiles": 366}), encoding="utf8")
    assert client.get("/api/map/terrain").json()["tiles"] == 366
    assert client.get("/api/map/terrain/5/22/14.png").headers["content-type"] == "image/png"
    assert client.get("/api/map/terrain/5/22/..%2f..%2fpack.json").status_code in (404, 422)


def test_pages_keep_the_two_kinds_of_data_apart():
    """The real map never reads Ghost Lens data, and the Ghost Landscape never reads real sightings or real species."""
    from pathlib import Path
    web = Path(__file__).parents[1] / "apps" / "frontend"
    real, ghost, page = ((web / p).read_text("utf8") for p in ("js/map3d-real.js", "js/map3d-ghost.js", "index.html"))
    assert "/api/ghost" not in real and "SITE-" not in real
    for route in ("/api/map/observations", "/api/species-info", "/api/ecology"):
        assert route in real and route not in ghost
    assert "Illustrated landscape. Elevation and habitat come from the dataset; positions do not." in ghost
    assert "tile.openstreetmap.org" not in real + ghost
    for name, code, line in (("real", real, "host.append(box);"), ("ghost", ghost, "host.append(canvas);")):
        assert any(x.strip() == line for x in code.splitlines()), f"the {name} view is never put on the page"  # once hidden by a comment
    assert "s2cloudless-2025_3857" in real and "Contains modified Copernicus Sentinel data 2025" in real
    for f in ("js/map3d.js", "js/map3d-real.js", "js/map3d-ghost.js", "css/map3d.css"):
        assert f in page
    assert "vendor/maplibre" not in page and "vendor/three" not in page  # the big libraries load only when a view opens
    for f in ("maplibre/maplibre-gl.js", "maplibre/LICENSE.txt", "three/three.module.js", "three/LICENSE"):
        assert (web / "vendor" / f).stat().st_size > 500
