"""Where things were recorded, the one History list, analysing the same file again, and deleting. Isolated database."""
import io
import json

import numpy as np
import pytest

from conftest import ADMIN, RESEARCHER
from test_visits import iso, make_video  # noqa: F401  (iso is a fixture)

OOTY = dict(lat=11.41234, lon=76.69876, accuracy_m=35)
DEN = dict(lat=11.51237, lon=76.61239, accuracy_m=35)  # used for the tiger only, so a leak cannot hide behind other rows
TIGER = dict(taxon_id=41967, species="Panthera tigris", common="Tiger")
MACAQUE = dict(taxon_id=43448, species="Macaca radiata", common="Bonnet Macaque")  # threatened, like the tiger
PEAFOWL = dict(taxon_id=1204, species="Pavo cristatus", common="Indian Peafowl")  # not threatened


def png(seed=1):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(seed).random((120, 160, 3)) * 255).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture()
def here(iso, monkeypatch):  # noqa: F811
    """Uploaded photos also go to the temporary folder, not to the real store."""
    from echoes.api import app

    monkeypatch.setattr(app, "UPLOADS", iso / "uploads")
    return iso


def photo(client, seed=1, name="photo.png", data=None, headers=RESEARCHER):
    return client.post("/api/observations", files={"images": (name, png(seed), "image/png")}, data=data or {}, headers=headers)


# ------------------------------------------------------------------------------------------------- names and checks
def test_place_names_come_from_the_built_in_list():
    from echoes.services import place

    assert place.name(11.41, 76.70) == "Ooty"
    assert place.name(11.41, 76.70, accuracy_m=20000) == "Near Ooty"  # a rough fix never claims the town itself
    assert place.name(11.30, 76.62) == "Near Ooty"
    assert place.name(12.0, 77.2).endswith(("Mysuru", "Erode", "Coimbatore", "Masinagudi", "Kotagiri", "Mettupalayam"))
    assert place.name(12.0, 70.0) is None and place.name(None, None) is None


def test_place_is_checked():
    from echoes.services import place

    assert place.clean() is None
    p = place.clean("11.41", "76.7", "30.4", "device")
    assert (p["lat"], p["lon"], p["accuracy_m"], p["source"]) == (11.41, 76.7, 30, "device")
    for bad in ((11, None), (0, 0), (91, 10), (float("nan"), 10), ("x", 1)):
        with pytest.raises(ValueError):
            place.clean(*bad)


# ------------------------------------------------------------------------------------------------- live camera
def test_live_visit_keeps_the_camera_place(client, here):
    from echoes.ml.decision import KNOWN

    r = client.post("/api/visits/live/start", data=dict(PEAFOWL, confidence=0.9, decision=KNOWN, place_source="device", **OOTY), headers=RESEARCHER)
    assert r.status_code == 201, r.text
    v = r.json()["visit"]
    assert v["place"] == dict(lat=OOTY["lat"], lon=OOTY["lon"], accuracy_m=35, source="device", area=False, name="Ooty")
    card = next(i for i in client.get("/api/history", headers=RESEARCHER).json()["items"] if i["id"] == v["id"])
    assert card["kind"] == "camera" and card["place"]["name"] == "Ooty"
    assert client.get(f"/api/visits/{v['id']}", headers=RESEARCHER).json()["place"]["accuracy_m"] == 35
    assert client.post("/api/visits/live/start", data=dict(lat=95, lon=76), headers=RESEARCHER).status_code == 422


def test_exact_place_of_a_threatened_species_stays_private(client, here):
    """The tiger's exact place is for this computer (admin) only; others get the 0.2 degree grid, everywhere."""
    from echoes import db
    from echoes.ml.decision import KNOWN
    from echoes.services import visits

    client.put("/api/settings", json={"dangerous_taxa": [TIGER["taxon_id"]]}, headers=RESEARCHER)
    try:
        r = client.post("/api/visits/live/start", data=dict(TIGER, confidence=0.9, decision=KNOWN, place_source="device", **DEN), headers=ADMIN).json()
        vid = r["visit"]["id"]
        assert r["visit"]["place"]["lat"] == DEN["lat"] and r["alert"]["place"]["name"] == "Near Masinagudi"
        visits._write_result_json(vid)
        for headers in ({}, RESEARCHER):
            for url in ("/api/history", "/api/visits", f"/api/visits/{vid}", "/api/alerts"):
                text = client.get(url, headers=headers).text
                assert vid in text, url
                assert str(DEN["lat"]) not in text and str(DEN["lon"]) not in text, (url, headers)
        p = client.get(f"/api/visits/{vid}", headers=RESEARCHER).json()["place"]
        assert p["area"] is True and p["accuracy_m"] is None
        assert (p["lat"], p["lon"]) == db.public_coords(DEN["lat"], DEN["lon"], True)
        saved = client.get(f"/api/visits/{vid}/file/result.json", headers=RESEARCHER).text
        assert str(DEN["lat"]) not in saved
        assert client.get(f"/api/visits/{vid}", headers=ADMIN).json()["place"]["lat"] == DEN["lat"]
    finally:
        client.put("/api/settings", json={"dangerous_taxa": []}, headers=RESEARCHER)


def test_a_species_without_a_record_is_treated_as_threatened(monkeypatch):
    """Missing data must never make an exact place public."""
    from echoes.ml.datasets import taxonomy as tx

    assert tx.is_sensitive(TIGER["taxon_id"]) and not tx.is_sensitive(PEAFOWL["taxon_id"])
    monkeypatch.setattr(tx, "taxa", dict)
    assert tx.is_sensitive(TIGER["taxon_id"]) and not tx.is_threatened(TIGER["taxon_id"])
    assert not tx.is_sensitive(None) and not tx.is_sensitive(0)


# ------------------------------------------------------------------------------------------------- videos
@pytest.mark.parametrize("source,given,used", [("upload", "device", False), ("upload", "manual", True), ("live", "device", True)])
def test_habitat_check_uses_only_the_place_of_the_animal(here, monkeypatch, source, given, used):
    """A video uploaded from this desk says nothing about where the animal was; the camera's own place does."""
    from echoes import db
    from echoes.services import media, place, visits

    where = place.clean(OOTY["lat"], OOTY["lon"], 35, given)
    if source == "live":
        v = visits.create_live_visit(None, None, None, None, None, None, None, place=where)
    else:
        v = visits.create_upload(make_video(here / f"{given}.mp4", audio=False), "clip.mp4", place=where)
    frame = visits.HISTORY / v["folder"] / "frames" / "a.jpg"
    frame.parent.mkdir(parents=True, exist_ok=True)
    frame.write_bytes(b"jpg")
    monkeypatch.setattr(media, "ready", lambda: dict(image=dict(available=True), audio=dict(available=True)))
    monkeypatch.setattr(media, "analyze_media", lambda kind, observation_id=None: dict(decision=None, taxon_id=None, observation_id=observation_id))
    res = dict(place=where, extraction=dict(images=[dict(file="frames/a.jpg", sharpness=1.0, time_s=0)], audio={}))
    visits._combine(v["id"], res, dict(combine_max_images=3))
    with db.session() as s:
        o = s.get(db.Observation, f"vis-{v['id']}")
        assert (o.lat is not None) is used
        assert visits.record_place(o)["lat"] == OOTY["lat"]  # shown with the result either way


# ------------------------------------------------------------------------------------------------- photos: always analysed
def test_same_photo_is_analysed_every_time(client, here):
    a, b = photo(client, 7), photo(client, 7, "again.png")
    assert a.status_code == b.status_code == 202
    a, b = a.json(), b.json()
    assert a["observation_id"] != b["observation_id"] and a["job_id"] != b["job_id"]
    for r in (a, b):
        assert "duplicate" not in json.dumps(client.get(f"/api/observations/{r['observation_id']}").json()).lower()


def test_upload_place_is_shown_but_is_not_evidence(client, here):
    oid = photo(client, 11, data=dict(place_lat=OOTY["lat"], place_lon=OOTY["lon"], place_accuracy_m=35, place_source="device")).json()["observation_id"]
    o = client.get(f"/api/observations/{oid}", headers=ADMIN).json()["observation"]
    assert o["place"]["name"] == "Ooty" and o["place"]["source"] == "device"
    assert o["lat"] is None  # the animal was not recorded at this desk, so the map and the habitat check stay out
    oid = photo(client, 12, data=dict(place_lat=OOTY["lat"], place_lon=OOTY["lon"], place_source="manual")).json()["observation_id"]
    assert client.get(f"/api/observations/{oid}", headers=ADMIN).json()["observation"]["lat"] == OOTY["lat"]
    assert photo(client, 13, data=dict(place_lat=500, place_lon=1)).status_code == 422


# ------------------------------------------------------------------------------------------------- one History list
def test_history_holds_visits_and_photos(client, here):
    from echoes.ml.decision import KNOWN

    oid = photo(client, 21, "deer at pond.png", data=dict(place_lat=OOTY["lat"], place_lon=OOTY["lon"])).json()["observation_id"]
    vid = client.post("/api/visits/live/start", data=dict(MACAQUE, confidence=0.9, decision=KNOWN), headers=RESEARCHER).json()["visit"]["id"]
    get = lambda **k: client.get("/api/history", params=dict(size=100, **k), headers=RESEARCHER).json()
    every = {i["id"]: i for i in get()["items"]}
    assert every[oid]["kind"] == "photo" and every[oid]["link"] == f"#/obs/{oid}"
    assert every[vid]["kind"] == "camera" and every[vid]["place"] is None  # none was given: none is invented
    assert {i["kind"] for i in get(kind="photo")["items"]} == {"photo"}
    assert oid in {i["id"] for i in get(q="deer at pond")["items"]} and vid not in {i["id"] for i in get(q="deer at pond")["items"]}
    assert oid in {i["id"] for i in get(q="ooty")["items"]}  # by place name
    assert vid in {i["id"] for i in get(q="bonnet")["items"]}
    ats = [i["at"] for i in get()["items"]]
    assert ats == sorted(ats, reverse=True)
    two = client.get("/api/history", params=dict(size=1, page=2), headers=RESEARCHER).json()
    assert len(two["items"]) == 1 and two["total"] == len(every)
    assert client.get("/api/history?kind=other").status_code == 422


def test_place_can_be_added_later(client, here):
    vid = client.post("/api/visits/live/start", data=dict(decision="x"), headers=RESEARCHER).json()["visit"]["id"]
    assert client.put(f"/api/visits/{vid}/place", json=OOTY).status_code == 403
    assert client.put(f"/api/visits/{vid}/place", json=dict(lat=1), headers=RESEARCHER).status_code == 422
    assert client.put(f"/api/visits/{vid}/place", json=OOTY, headers=RESEARCHER).json()["place"]["source"] == "manual"
    oid = photo(client, 31).json()["observation_id"]
    assert client.put(f"/api/observations/{oid}/place", json=OOTY, headers=RESEARCHER).json()["place"]["name"] == "Ooty"
    assert client.get(f"/api/observations/{oid}", headers=ADMIN).json()["observation"]["lat"] == OOTY["lat"]


# ------------------------------------------------------------------------------------------------- deleting
def test_delete_photo_and_visit(client, here):
    from echoes import db
    from echoes.services import alerts, visits

    oid = photo(client, 41).json()["observation_id"]
    assert client.delete(f"/api/observations/{oid}").status_code == 403
    assert client.delete(f"/api/observations/{oid}", headers=RESEARCHER).status_code == 409  # still in the queue
    with db.session() as s:
        s.get(db.Observation, oid).status = "done"
        s.add(db.Observation(id="inat-test-1", source="inat", origin="test", status="done"))
    folder = here / "uploads" / oid
    assert folder.exists()
    assert client.delete("/api/observations/inat-test-1", headers=ADMIN).status_code == 409  # a dataset sample
    assert client.delete(f"/api/observations/{oid}", headers=RESEARCHER).status_code == 200
    assert not folder.exists() and client.get(f"/api/observations/{oid}").status_code == 404

    v = visits.create_live_visit(None, None, None, None, None, None, None)
    alerts.raise_alert(v["id"], 1, "X y", "X", 0.9, False)
    with db.session() as s:
        s.add(db.Observation(id=f"vis-{v['id']}", source="live camera", origin="live camera visit", status="done"))
        s.get(db.Visit, v["id"]).observation_id = f"vis-{v['id']}"
    (here / "uploads" / f"vis-{v['id']}").mkdir(parents=True)
    assert client.delete(f"/api/visits/{v['id']}", headers=RESEARCHER).status_code == 200
    with db.session() as s:
        assert s.get(db.Observation, f"vis-{v['id']}") is None
    assert not (here / "uploads" / f"vis-{v['id']}").exists()
    assert v["id"] not in client.get("/api/alerts?limit=500").text


# ------------------------------------------------------------------------------------------------- settings
def test_last_known_place_is_kept_in_the_settings(client, here):
    j = client.put("/api/settings", json=dict(camera_lat=OOTY["lat"], camera_lon=OOTY["lon"], camera_accuracy_m=35, camera_place_source="device"), headers=RESEARCHER).json()
    assert j["place"]["name"] == "Ooty" and j["place"]["source"] == "saved"
    assert client.get("/api/settings", headers=RESEARCHER).json()["place"]["lat"] == OOTY["lat"]
    assert client.get("/api/settings").json()["place"] is None  # not for anonymous readers
    assert client.put("/api/settings", json=dict(camera_place_source="guess"), headers=RESEARCHER).status_code == 422
    client.put("/api/settings", json=dict(camera_lat=None, camera_lon=None, camera_accuracy_m=None, camera_place_source=None), headers=RESEARCHER)
    assert client.get("/api/settings", headers=RESEARCHER).json()["place"] is None


def test_older_records_get_the_place_the_user_confirms(client, here):
    """Items without a location get one in a single step; items that have one keep it."""
    from echoes.ml.decision import KNOWN

    old = client.post("/api/visits/live/start", data=dict(PEAFOWL, confidence=0.9, decision=KNOWN), headers=RESEARCHER).json()["visit"]["id"]
    kept = client.post("/api/visits/live/start", data=dict(PEAFOWL, confidence=0.9, decision=KNOWN, place_source="device", **DEN), headers=RESEARCHER).json()["visit"]["id"]
    before = client.get("/api/history", headers=RESEARCHER).json()
    assert before["no_place"] >= 1
    assert client.post("/api/history/fill-places", json={}, headers=RESEARCHER).status_code == 422
    r = client.post("/api/history/fill-places", json=dict(lat=OOTY["lat"], lon=OOTY["lon"]), headers=RESEARCHER)
    assert r.status_code == 200 and r.json()["updated"] == before["no_place"]
    after = client.get("/api/history", headers=RESEARCHER).json()
    where = {i["id"]: i["place"] for i in after["items"]}
    assert after["no_place"] == 0 and where[old]["name"] == "Ooty" and where[kept]["lat"] == DEN["lat"]


def test_place_name_is_answered_without_saving(client, here):
    assert client.post("/api/place-name", json=dict(lat=11.41, lon=76.70), headers=RESEARCHER).json() == {"name": "Ooty"}
    assert client.post("/api/place-name", json=dict(lat=99, lon=76.70), headers=RESEARCHER).status_code == 422
