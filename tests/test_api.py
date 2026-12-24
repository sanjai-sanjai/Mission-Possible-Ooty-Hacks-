"""API tests: health, authorisation, upload validation, path safety, jobs, exports. Uses an isolated database."""
from conftest import ADMIN, RESEARCHER


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_ready_reports_state_honestly(client):
    r = client.get("/api/ready")
    body = r.json()
    assert r.status_code == (200 if body["ready"] else 503)
    assert "champions" in body and "missing" in body


def test_read_endpoints(client):
    for u in ("/api/overview", "/api/observations", "/api/analytics", "/api/clusters", "/api/investigations", "/api/models",
              "/api/datasets", "/api/transparency", "/api/species", "/api/map/observations", "/api/jobs", "/api/reports",
              "/api/annotations", "/api/learning/drift", "/api/agents"):
        assert client.get(u).status_code == 200, u


def test_openapi_lists_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/observations" in paths and "/api/health" in paths and len(paths) >= 40


def test_writes_need_keys(client):
    assert client.post("/api/observations", data={"lat": "11.4"}).status_code == 403
    assert client.post("/api/observations", data={"lat": "11.4"}, headers={"X-API-Key": "wrong-key-wrong-key-1234"}).status_code == 401
    assert client.post("/api/clusters/recluster").status_code == 403
    assert client.post("/api/learning/retrain", headers=RESEARCHER).status_code == 403  # admin only
    assert client.get("/api/audit").status_code == 403
    assert client.get("/api/audit", headers=ADMIN).status_code == 200


def test_local_full_access_is_only_for_this_computer(client, monkeypatch):
    """Local single-user mode: requests from a loopback address get full access; requests from any other address need
    a valid key and get that key's role; with the mode off, keys are needed from this computer too."""
    from fastapi.testclient import TestClient

    from echoes.api.app import app

    monkeypatch.setenv("ECHOES_OPEN_ACCESS", "1")
    local, remote = TestClient(app, client=("127.0.0.1", 50000)), TestClient(app, client=("203.0.113.7", 50000))
    assert local.get("/api/audit").status_code == 200  # this computer: full access
    assert remote.get("/api/audit").status_code == 403  # any other address: keys as usual
    assert remote.get("/api/audit", headers=RESEARCHER).status_code == 403
    assert remote.post("/api/learning/retrain", headers=RESEARCHER).status_code == 403
    assert remote.get("/api/audit", headers={"X-API-Key": "wrong-key-wrong-key-1234"}).status_code == 401
    assert remote.post("/api/observations", data={"lat": "11.4"}).status_code == 403
    assert remote.get("/api/audit", headers=ADMIN).status_code == 200
    monkeypatch.setenv("ECHOES_OPEN_ACCESS", "0")
    assert local.get("/api/audit").status_code == 403  # mode off: keys from this computer too
    assert local.get("/api/audit", headers=ADMIN).status_code == 200


def test_docker_mode_needs_no_key_and_is_never_the_default(monkeypatch):
    """ECHOES_OPEN_ACCESS=all is for docker-compose, whose port is published on 127.0.0.1 only."""
    from pathlib import Path

    from fastapi.testclient import TestClient

    from echoes.api.app import app
    from echoes.api.security import open_to_all

    remote = TestClient(app, client=("172.18.0.1", 50000))
    monkeypatch.setenv("ECHOES_OPEN_ACCESS", "all")
    assert remote.get("/api/audit").status_code == 200
    for v in ("1", "0"):
        monkeypatch.setenv("ECHOES_OPEN_ACCESS", v)
        assert remote.get("/api/audit").status_code == 403
    monkeypatch.delenv("ECHOES_OPEN_ACCESS")
    assert not open_to_all() and remote.get("/api/audit").status_code == 403
    compose = (Path(__file__).parents[1] / "infrastructure" / "docker-compose.yml").read_text(encoding="utf8")
    ports = compose.split("ports:")[1].split("restart:")[0]
    assert 'ECHOES_OPEN_ACCESS: "all"' in compose and ports.count("- ") == 1 and '"127.0.0.1:8000:8000"' in ports


def test_short_keys_are_reported_by_name_only(monkeypatch):
    from echoes.api.security import short_keys

    monkeypatch.setenv("ECHOES_VIEWER_KEY", "short")
    assert short_keys() == ["ECHOES_VIEWER_KEY"]  # names only, never the value


def test_key_with_trailing_carriage_return_still_works(client, monkeypatch):
    """docker run --env-file keeps the CR of a .env saved on Windows; the key must still match."""
    from fastapi.testclient import TestClient

    from echoes.api.app import app

    monkeypatch.setenv("ECHOES_OPEN_ACCESS", "0")
    monkeypatch.setenv("ECHOES_ADMIN_KEY", ADMIN["X-API-Key"] + "\r")
    assert TestClient(app, client=("203.0.113.7", 50000)).get("/api/audit", headers=ADMIN).status_code == 200


def test_upload_rejects_spoofed_and_empty(client):
    r = client.post("/api/observations", files={"images": ("x.jpg", b"not an image at all", "image/jpeg")}, headers=RESEARCHER)
    assert r.status_code == 422
    r = client.post("/api/observations", files={"audio": ("x.wav", b"RIFF\x00\x00\x00\x00WAVEjunkjunk", "audio/wav")}, headers=RESEARCHER)
    assert r.status_code == 422
    assert client.post("/api/observations", headers=RESEARCHER).status_code == 400


def test_location_only_observation_is_accepted_and_queued(client):
    r = client.post("/api/observations", data={"lat": "11.41", "lon": "76.70", "observed_at": "2026-12-01T06:00:00"}, headers=RESEARCHER)
    assert r.status_code == 202
    body = r.json()
    j = client.get(f"/api/jobs/{body['job_id']}").json()
    assert j["kind"] == "analyze"
    o = client.get(f"/api/observations/{body['observation_id']}")
    assert o.status_code == 200


def test_path_traversal_blocked(client):
    assert client.get("/api/artefacts/../db/echoes.db").status_code == 404
    assert client.get("/api/artefacts/..%2F..%2Fsecret.txt").status_code == 404
    assert client.get("/api/reports/../../etc/passwd").status_code == 404


def test_not_found_and_validation(client):
    assert client.get("/api/observations/does-not-exist").status_code == 404
    assert client.get("/api/observations?size=100000").status_code == 422
    assert client.post("/api/observations/does-not-exist/feedback", data={"action": "confirm"}, headers=RESEARCHER).status_code == 404
    assert client.post("/api/jobs/nope/cancel", headers=RESEARCHER).status_code == 404


def test_csv_export(client):
    r = client.get("/api/export/observations.csv")
    assert r.status_code == 200 and r.text.startswith("id,decision,species")
