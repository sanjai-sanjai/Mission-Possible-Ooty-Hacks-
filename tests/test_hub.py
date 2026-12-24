"""Center Hub: phones as cameras. The network side must open only the camera page, and only with a camera's own link."""
import json
import re
import ssl
import struct
import threading
import time
import urllib.error
import urllib.request

import pytest

from conftest import RESEARCHER

JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 64


@pytest.fixture()
def hub(client, tmp_path, monkeypatch):
    """The hub without its https server (that one has its own test)"""
    from echoes.api import hub as m

    fresh = m.Hub()
    monkeypatch.setattr(m, "HUB", fresh)
    monkeypatch.setattr(fresh, "open", lambda: (setattr(fresh, "host", "10.0.0.5"), setattr(fresh, "port", 8443)))
    monkeypatch.setattr(m, "ANSWER_S", 0.4)
    return m


@pytest.fixture()
def phone(hub):
    from fastapi.testclient import TestClient

    return TestClient(hub.phone)


def add(client):
    r = client.post("/api/hub/cameras", headers=RESEARCHER)
    assert r.status_code == 201, r.text
    return r.json() | dict(code=r.json()["url"].rsplit("/", 1)[1])


def test_only_the_dashboard_can_manage_cameras(client, hub):
    c = add(client)
    for method, path in (("get", ""), ("post", "/cameras"), ("delete", f"/cameras/{c['id']}"), ("get", f"/cameras/{c['id']}/qr.svg"), ("get", "/stream")):
        assert getattr(client, method)("/api/hub" + path).status_code in (401, 403), path


def test_every_camera_gets_its_own_long_link_and_code(client, hub):
    cams = [add(client) for _ in range(hub.MAX_CAMERAS)]
    assert [c["name"] for c in cams] == [f"Camera {i}" for i in range(1, 10)]
    assert len({c["code"] for c in cams}) == 9 and all(re.fullmatch(r"[a-z2-9]{12}", c["code"]) for c in cams)
    assert client.post("/api/hub/cameras", headers=RESEARCHER).status_code == 409, "nine is the most"
    qr = client.get(f"/api/hub/cameras/{cams[0]['id']}/qr.svg", headers=RESEARCHER)
    assert qr.status_code == 200 and qr.headers["content-type"].startswith("image/svg") and "<svg" in qr.text
    client.delete(f"/api/hub/cameras/{cams[3]['id']}", headers=RESEARCHER)
    assert add(client)["name"] == "Camera 4", "a free number is used again"
    r = client.put(f"/api/hub/cameras/{cams[0]['id']}", json=dict(name="  Water   hole "), headers=RESEARCHER)
    assert r.json()["name"] == "Water hole"
    assert client.put(f"/api/hub/cameras/{cams[0]['id']}", json=dict(name=" "), headers=RESEARCHER).status_code == 422


def test_the_network_side_shows_nothing_of_echoes(client, hub, phone):
    c = add(client)
    allowed = {"/c/{code}", "/cam.js", "/cam.css", "/c/{code}/beat", "/c/{code}/offer", "/c/{code}/picture", "/c/{code}/leave"}
    assert {r.path for r in hub.phone.routes} == allowed, "a new address on the network needs a new look at its safety"
    for path in ("/", "/api/health", "/api/history", "/api/settings", "/api/hub", "/api/hub/stream", "/docs", "/openapi.json", "/js/app.js", "/c/", "/cam.html"):
        assert phone.get(path).status_code == 404, path
    page = phone.get(f"/c/{c['code']}")
    assert page.status_code == 200 and "cam.js" in page.text
    assert "default-src 'none'" in page.headers["content-security-policy"] and page.headers["cache-control"] == "no-store"


def test_a_wrong_link_gets_nothing_and_cannot_be_guessed_quickly(client, hub, phone):
    add(client)
    wrong = "a" * 12
    assert phone.get(f"/c/{wrong}").status_code == 404
    assert phone.post(f"/c/{wrong}/beat", json=dict(phone="p1")).status_code == 404
    assert phone.post(f"/c/{wrong}/picture?phone=p1", content=JPEG).status_code == 404
    assert 429 in [phone.get(f"/c/{'b' * 11}{x}").status_code for x in "cdefghjkmnpqrstuvw"]


def test_one_phone_per_camera_and_a_free_camera_can_be_used_again(client, hub, phone, monkeypatch):
    c = add(client)
    cam = hub.HUB.cams[c["id"]]
    assert cam.state == "waiting"
    assert phone.post(f"/c/{c['code']}/beat", json=dict(phone="p1", mode="rtc")).json()["name"] == "Camera 1"
    assert cam.state == "connected" and cam.mode == "rtc"
    assert phone.post(f"/c/{c['code']}/beat", json=dict(phone="p2")).status_code == 409, "a second phone cannot push the first one out"
    phone.post(f"/c/{c['code']}/leave", json=dict(phone="p1"))
    assert cam.state == "lost"
    assert phone.post(f"/c/{c['code']}/beat", json=dict(phone="p2")).status_code == 200
    monkeypatch.setattr(hub, "ALIVE_S", -1)
    assert cam.state == "lost", "a silent phone counts as gone"
    client.delete(f"/api/hub/cameras/{c['id']}", headers=RESEARCHER)
    assert phone.post(f"/c/{c['code']}/beat", json=dict(phone="p2")).status_code == 404, "the link dies with the camera"


def test_the_two_connection_notes_find_each_other(client, hub, phone):
    c, got = add(client), {}
    t = threading.Thread(target=lambda: got.update(phone.post(f"/c/{c['code']}/offer", json=dict(phone="p1", sdp="v=0 phone")).json()))
    hub.ANSWER_S = 5
    t.start()
    end = time.time() + 4
    while time.time() < end and not hub.HUB.cams[c["id"]].offer:
        time.sleep(0.02)
    offer = client.get("/api/hub", headers=RESEARCHER).json()["cameras"][0]["offer"]
    assert offer["sdp"] == "v=0 phone"
    assert client.post(f"/api/hub/cameras/{c['id']}/answer", json=dict(n=offer["n"] + 1, sdp="v=0 x"), headers=RESEARCHER).status_code == 409
    client.post(f"/api/hub/cameras/{c['id']}/answer", json=dict(n=offer["n"], sdp="v=0 laptop"), headers=RESEARCHER)
    t.join(5)
    assert got == dict(sdp="v=0 laptop")
    hub.ANSWER_S = 0.3
    assert phone.post(f"/c/{c['code']}/offer", json=dict(phone="p1", sdp="v=0 again")).json() == dict(sdp=None), "nobody is watching"
    assert phone.post(f"/c/{c['code']}/offer", json=dict(phone="p1", sdp="hello")).status_code == 422


def test_single_pictures_are_checked_and_only_the_newest_is_kept(client, hub, phone):
    c = add(client)
    url = f"/c/{c['code']}/picture?phone=p1"
    assert phone.post(url, content=JPEG + b"1").status_code == 204 and phone.post(url, content=JPEG + b"2").status_code == 204
    assert hub.HUB.cams[c["id"]].picture == JPEG + b"2" and hub.HUB.cams[c["id"]].mode == "jpeg"
    assert phone.post(url, content=b"<html>").status_code == 422
    assert phone.post(url, content=JPEG + b"0" * hub.MAX_PICTURE).status_code == 413
    assert phone.post(f"/c/{c['code']}/beat", content=b"{" * (hub.MAX_NOTE + 1)).status_code == 413
    assert phone.post(f"/c/{c['code']}/beat", content=b"[]").status_code == 422


def test_one_connection_carries_all_cameras_and_a_new_window_takes_over(client, hub, phone):
    import asyncio

    a, b = add(client), add(client)
    for c in (a, b):
        phone.post(f"/c/{c['code']}/picture?phone=p", content=JPEG + c["id"].encode())

    async def go():
        first, seen = hub.feed(), {}
        while len(seen) < 3:
            m = await asyncio.wait_for(first.__anext__(), 3)
            assert struct.unpack(">I", m[1:5])[0] == len(m) - 5
            seen[m[5:13] if m[:1] == b"F" else m[:1]] = m[5:]
        assert {c["id"] for c in json.loads(seen[b"S"])["cameras"]} == {a["id"], b["id"]}
        assert all(seen[c["id"].encode()][8:] == JPEG + c["id"].encode() for c in (a, b)), "every picture goes to its own camera"
        want = hub.HUB.cams[a["id"]].want
        second = hub.feed()
        await second.__anext__()
        assert hub.HUB.cams[a["id"]].want == want + 1, "the phones connect to the new window"
        last = [m async for m in first][-1]
        assert last[:1] == b"T" and hub.HUB.watching
        await second.aclose()
        assert not hub.HUB.watching

    asyncio.run(go())


def test_the_https_server_runs_and_its_certificate_names_the_laptop(client, tmp_path, monkeypatch):
    from cryptography import x509

    from echoes.api import hub as m
    from echoes.services import lan

    monkeypatch.setattr(m, "STORE", tmp_path)
    monkeypatch.setattr(m, "HUB", m.Hub())
    monkeypatch.setattr(lan, "networks", lambda: [dict(name="Test", ip="127.0.0.1")])
    monkeypatch.setenv("ECHOES_HUB_PORT", "18443")
    try:
        c = add(client)
        assert c["url"].startswith(f"https://127.0.0.1:{m.HUB.port}/c/")
        ctx = ssl.create_default_context(cafile=str(tmp_path / "hub" / "phone.crt"))  # full checks: the address must match
        assert b"cam.js" in urllib.request.urlopen(c["url"], context=ctx, timeout=5).read()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"https://127.0.0.1:{m.HUB.port}/api/health", context=ctx, timeout=5)
        cert = x509.load_pem_x509_certificate((tmp_path / "hub" / "phone.crt").read_bytes())
        assert cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is False
        port = m.HUB.port
        add(client)
        assert m.HUB.port == port, "the server is started once"
    finally:
        m.HUB.close()


def test_without_a_network_the_reason_is_said(client, monkeypatch):
    from echoes.api import hub as m
    from echoes.services import lan

    monkeypatch.setattr(m, "HUB", m.Hub())
    monkeypatch.setattr(lan, "networks", lambda: [])
    r = client.post("/api/hub/cameras", headers=RESEARCHER)
    assert r.status_code == 409 and "same Wi-Fi" in r.json()["detail"]


def test_history_and_alerts_say_which_camera_it_was(client, tmp_path, monkeypatch):
    from echoes.services import settings, visits

    monkeypatch.setattr(visits, "HISTORY", tmp_path / "history")
    monkeypatch.setattr(settings, "is_dangerous", lambda t: True)
    r = client.post("/api/visits/live/start", data=dict(taxon_id=41967, species="Panthera tigris", common="Tiger", confidence=0.9, decision="KNOWN_SPECIES", camera="Water hole"), headers=RESEARCHER)
    assert r.status_code == 201, r.text
    vid = r.json()["visit"]["id"]
    assert r.json()["visit"]["camera"] == "Water hole" and r.json()["alert"]["camera"] == "Water hole"
    items = client.get("/api/history?q=water+hole", headers=RESEARCHER).json()["items"]
    assert [(i["id"], i["camera"]) for i in items] == [(vid, "Water hole")]
    alert = next(a for a in client.get("/api/alerts", headers=RESEARCHER).json()["items"] if a["visit_id"] == vid)
    assert alert["camera"] == "Water hole"
