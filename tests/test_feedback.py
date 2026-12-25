"""Expert feedback loop, end to end through the API on the isolated test database (conftest): a researcher's
correction is stored with an audit entry, only an admin can approve it, and the training gate refuses corrections it
cannot use safely (not approved, evaluation-split records, no image embedding) with a stated reason instead of
training on them silently. No model is trained here."""
import pytest

from conftest import ADMIN, RESEARCHER


def _upload(client) -> str:
    r = client.post("/api/observations", data={"lat": "11.41", "lon": "76.70", "observed_at": "2026-12-01T06:00:00"},
                    headers=RESEARCHER)
    assert r.status_code == 202
    return r.json()["observation_id"]


def _held_out_record(oid: str) -> str:
    from echoes import db

    with db.session() as s:
        if s.get(db.Observation, oid) is None:
            s.add(db.Observation(id=oid, source="iNaturalist", origin="held-out test split", reference_role="known_test",
                                 status="done", has_image=True))
    return oid


def _reasons():
    from echoes.agents.learning import ContinuousLearningAgent

    use, skipped = ContinuousLearningAgent().training_annotations()
    return {u["id"] for u in use}, {s["id"]: s["reason"] for s in skipped}


def test_feedback_validation_and_roles(client):
    oid = _upload(client)
    url = f"/api/observations/{oid}/feedback"
    assert client.post(url, data={"action": "confirm"}).status_code == 403            # viewers cannot write
    assert client.post(url, data={"action": "rename"}, headers=RESEARCHER).status_code == 400
    assert client.post(url, data={"action": "correct_label"}, headers=RESEARCHER).status_code == 400  # needs taxon_id
    assert client.post("/api/observations/obs-missing-0000/feedback", data={"action": "confirm"},
                       headers=RESEARCHER).status_code == 404


def test_correction_is_stored_approved_and_audited(client):
    oid = _upload(client)
    r = client.post(f"/api/observations/{oid}/feedback", data={"action": "correct_label", "taxon_id": "43697",
                                                              "note": "tusks and ear shape visible"}, headers=RESEARCHER)
    assert r.status_code == 200
    aid = r.json()["id"]
    pending = {a["id"]: a for a in client.get("/api/annotations", params={"approved": "false"}).json()}
    assert pending[aid]["action"] == "correct_label" and pending[aid]["taxon_id"] == 43697
    assert pending[aid]["approved"] is False and not pending[aid]["used_in_training"]
    assert client.get(f"/api/observations/{oid}").json()["observation"]["review_status"] == "corrected"
    assert client.post(f"/api/annotations/{aid}/approve", headers=RESEARCHER).status_code == 403  # admins only
    assert client.post(f"/api/annotations/{aid}/approve", headers=ADMIN).json()["approved"] is True
    assert aid in {a["id"] for a in client.get("/api/annotations", params={"approved": "true"}).json()}
    audit = {(e["action"], e["target"]) for e in client.get("/api/audit", headers=ADMIN).json()}
    assert ("annotation", oid) in audit and ("annotation_approved", str(aid)) in audit


def test_training_gate_explains_every_unusable_correction(client):
    up = _upload(client)  # an upload without a photo, so it has no image embedding
    a1 = client.post(f"/api/observations/{up}/feedback", data={"action": "correct_label", "taxon_id": "43697"},
                     headers=RESEARCHER).json()["id"]
    held = _held_out_record("inat-feedback-test-0001")
    a2 = client.post(f"/api/observations/{held}/feedback", data={"action": "confirm"}, headers=RESEARCHER).json()["id"]
    use, why = _reasons()
    assert why[a1] == "not approved by an admin" and why[a2] == "not approved by an admin"
    for aid in (a1, a2):
        assert client.post(f"/api/annotations/{aid}/approve", headers=ADMIN).status_code == 200
    use, why = _reasons()
    assert a1 not in use and why[a1].startswith("no image embedding")
    assert a2 not in use and why[a2].startswith("observation belongs to an evaluation split")


def test_registry_promotion_rejection_and_rollback(tmp_path, monkeypatch):
    """Champion / challenger bookkeeping on a temporary registry file (the real registry is never touched)."""
    import pytest

    from echoes.ml import registry

    monkeypatch.setattr(registry, "PATH", tmp_path / "registry.json")
    registry.register("m", "v1", {"f1": 0.80})
    assert registry.champion("m") == "v1"                      # the first version becomes champion
    registry.register("m", "v2", {"f1": 0.70})
    assert registry.champion("m") == "v1"                      # a challenger is never promoted by registering it
    registry.reject("m", "v2", "worse on the test split")
    assert registry.all_models()["m"]["versions"]["v2"]["status"] == "rejected"
    registry.register("m", "v3", {"f1": 0.85})
    registry.promote("m", "v3", "better on the test split")
    assert registry.champion("m") == "v3" and registry.all_models()["m"]["versions"]["v1"]["status"] == "retired"
    registry.rollback("m")
    assert registry.champion("m") == "v1"                      # the previous champion is restored, nothing deleted
    assert set(registry.all_models()["m"]["versions"]) == {"v1", "v2", "v3"}
    registry.register("solo", "only", {})
    with pytest.raises(ValueError):
        registry.rollback("solo")                              # no previous champion: refused, not guessed


def test_learning_gate_blocks_promotion_and_rollback_works(tmp_path, monkeypatch):
    import pytest

    from echoes.agents.learning import ContinuousLearningAgent
    from echoes.ml import registry

    monkeypatch.setattr(registry, "PATH", tmp_path / "registry.json")
    registry.register("vision-species", "v-base", {})
    registry.register("vision-species", "v-bad", {"gate": {"test_macro_f1_not_worse": False, "annotation_accuracy_not_worse": True}})
    agent = ContinuousLearningAgent()
    with pytest.raises(ValueError):
        agent.promote("v-bad", "admin", "trying a challenger that failed its gate")
    assert registry.champion("vision-species") == "v-base"
    registry.register("vision-species", "v-good", {"gate": {"test_macro_f1_not_worse": True, "annotation_accuracy_not_worse": True}})
    agent.promote("v-good", "admin", "gate passed")
    assert registry.champion("vision-species") == "v-good"
    agent.rollback("vision-species", "admin")
    assert registry.champion("vision-species") == "v-base"


@pytest.mark.parametrize("dataset", ["real", "small", "missing"])
def test_training_gate_refuses_uploads_that_copy_evaluation_photos(client, tmp_path, monkeypatch, dataset):
    """An upload whose photo is a held-out test photo must never reach training (it would inflate the test split that
    decides promotion); an upload with a photo that is not in the dataset is accepted. The embeddings stored here are
    placeholders for the gate logic only: no model is trained or evaluated in this test. It runs on the real dataset
    where there is one, and everywhere on a dataset of one photo. Without a dataset no photo is accepted."""
    import hashlib

    import numpy as np
    import pandas as pd
    from PIL import Image

    from echoes import db
    from echoes.config import PROCESSED
    from echoes.ml import data as D

    rng = np.random.default_rng(1)
    if dataset == "real":
        if not (PROCESSED / "observations.parquet").exists():
            pytest.skip("the dataset is not on this computer")
        df = D.observations()
    else:
        held = tmp_path / "held-out.png"
        Image.fromarray((rng.random((96, 128, 3)) * 255).astype(np.uint8)).save(held)
        df = pd.DataFrame([dict(split="test", photo_path=str(held), photo_id=1, taxon_id=43697)])
        monkeypatch.setattr(D, "observations", lambda: df)
    test_photo = df[(df.split == "test") & df.photo_path.notna()].iloc[0]
    copy_bytes = open(test_photo.photo_path, "rb").read()
    if dataset == "missing":
        def gone():
            raise FileNotFoundError("observations.parquet")
        monkeypatch.setattr(D, "observations", gone)
    own = tmp_path / "own.png"
    Image.fromarray((rng.random((96, 128, 3)) * 255).astype(np.uint8)).save(own)  # not a dataset photo
    ids = {}
    with db.session() as s:
        for name, path, data in (("copy", test_photo.photo_path, copy_bytes), ("own", str(own), own.read_bytes())):
            oid = f"obs-gate-{dataset}-{name}-0001"
            ids[name] = oid
            s.add(db.Observation(id=oid, source="upload", origin="upload", status="done", has_image=True))
            s.flush()
            s.add(db.MediaFile(observation_id=oid, kind="image", path=str(path), sha256=hashlib.sha256(data).hexdigest(),
                               derived={}))
            s.add(db.Embedding(observation_id=oid, modality="image", space="image-champion", dim=768,
                               vector=db.to_blob(np.zeros(768, np.float32))))
    aids = {}
    for name, oid in ids.items():
        aids[name] = client.post(f"/api/observations/{oid}/feedback", data={"action": "correct_label",
                                 "taxon_id": str(int(test_photo.taxon_id))}, headers=RESEARCHER).json()["id"]
        assert client.post(f"/api/annotations/{aids[name]}/approve", headers=ADMIN).status_code == 200
    use, why = _reasons()
    if dataset == "missing":
        assert not use and all(why[a].startswith("the dataset evaluation photos are not on this computer") for a in aids.values())
        return
    assert aids["copy"] not in use and why[aids["copy"]].startswith("the photo is a copy of a dataset evaluation photo")
    assert aids["own"] in use


def test_failed_gate_is_recorded_as_rejected_and_admin_can_reject(tmp_path, monkeypatch, client):
    import pytest

    from echoes.agents.learning import ContinuousLearningAgent
    from echoes.ml import registry

    monkeypatch.setattr(registry, "PATH", tmp_path / "registry.json")
    registry.register("vision-species", "v-base", {})
    registry.register("vision-species", "v-bad", {"gate": {"test_macro_f1_not_worse": False, "annotation_accuracy_not_worse": True}})
    registry.register("vision-species", "v-ok", {"gate": {"test_macro_f1_not_worse": True, "annotation_accuracy_not_worse": True}})
    agent = ContinuousLearningAgent()
    with pytest.raises(ValueError):
        agent.promote("v-bad", "admin", "trying a challenger that failed its gate")
    versions = registry._read()["vision-species"]["versions"]
    assert versions["v-bad"]["status"] == "rejected" and "gate" in versions["v-bad"]["rejection"]
    with pytest.raises(ValueError):
        agent.promote("v-bad", "admin", "a second attempt stays refused")
    # explicit rejection through the API: admin only, champion cannot be rejected
    assert client.post("/api/models/vision-species/reject", data={"version": "v-ok"}, headers=RESEARCHER).status_code == 403
    r = client.post("/api/models/vision-species/reject", data={"version": "v-ok", "reason": "expert prefers the current model"},
                    headers=ADMIN)
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    assert client.post("/api/models/vision-species/reject", data={"version": "v-base"}, headers=ADMIN).status_code == 409
    with pytest.raises(ValueError):
        agent.promote("v-ok", "admin", "after rejection")
    assert registry.champion("vision-species") == "v-base"
