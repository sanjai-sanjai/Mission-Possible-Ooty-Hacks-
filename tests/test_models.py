"""Model-loading and end-to-end tests on REAL held-out data with the registered models. Skipped (with the reason)
until the training stages have run."""
import json

import numpy as np
import pytest

from conftest import champion, needs_models


@needs_models
def test_champions_load_with_verified_checksums():
    from echoes.ml.audio.model import AudioModel
    from echoes.ml.vision.model import VisionModel

    vm = VisionModel.get()
    am = AudioModel.get()
    assert vm.n == len(vm.labels.taxa) > 1 and am.n == len(am.labels.taxa) > 1
    assert vm.T > 0 and am.T > 0


@needs_models
def test_policy_thresholds_were_fitted_on_validation():
    from echoes.pipelines.openset import load_policy

    pol, sc = load_policy()
    for m, p in pol.items():
        assert p.fitted_on.get("unknown_val", 0) > 0, m
        assert 0 <= p.t_unknown <= 1


@needs_models
def test_unknown_test_species_are_not_in_any_label_space():
    from echoes.ml.audio.model import AudioModel
    from echoes.ml.data import selection
    from echoes.ml.vision.model import VisionModel

    sel = selection()
    unknown = set(map(int, sel["unknown_val"])) | set(map(int, sel["unknown_test"]))
    assert not unknown & set(VisionModel.get().labels.taxa)
    assert not unknown & set(AudioModel.get().labels.taxa)


@needs_models
def test_end_to_end_on_held_out_photo_and_noise_clip():
    """A held-out test photo and an ESC-50 test-fold noise clip go through all agents; results are persisted."""
    from sqlalchemy import select

    from echoes import db
    from echoes.agents.orchestrator import analyze_observation
    from echoes.config import RAW, SPLITS
    from echoes.ml.data import observations
    from echoes.ml.decision import CATEGORIES
    import pandas as pd

    db.init_db()
    df = observations()
    r = df[(df.split == "test") & df.has_image & (df.qc_status == "ok")].iloc[0]
    esc = pd.read_csv(SPLITS / "esc50.csv")
    e = esc[(esc.split == "test") & (esc.group == "geophony")].iloc[0]
    with db.session() as s:
        s.add(db.Observation(id="e2e-photo", origin="held-out test split", status="queued", has_image=True,
                             lat=r.lat if r.lat == r.lat else None, lon=r.lon if r.lon == r.lon else None,
                             month=int(r.month) if r.month == r.month else None))
        s.add(db.Observation(id="e2e-noise", origin="held-out ESC-50 fold 5", status="queued", has_audio=True))
        s.flush()
        s.add(db.MediaFile(observation_id="e2e-photo", kind="image", path=r.photo_path))
        s.add(db.MediaFile(observation_id="e2e-noise", kind="audio", path=str(RAW / "esc50" / "audio" / e.id)))
    for oid in ("e2e-photo", "e2e-noise"):
        out = analyze_observation(oid)
        assert out["decision"] in CATEGORIES
        with db.session() as s:
            o = s.get(db.Observation, oid)
            assert o.status == "done"
            traces = s.scalars(select(db.AgentTrace).where(db.AgentTrace.observation_id == oid)).all()
            assert len(traces) >= 3
            assert s.scalars(select(db.Explanation).where(db.Explanation.observation_id == oid)).first() is not None
            assert "caveats" in o.summary["narration"]


@needs_models
def test_missing_model_degrades_gracefully(monkeypatch):
    """If the acoustic model cannot load, the observation still completes from the remaining evidence and the failure
    is recorded (no crash, no silent success)."""
    from echoes import db
    from echoes.agents import orchestrator as orch
    from echoes.ml.audio.model import AudioModel
    from echoes.ml.audio.perch import ModelUnavailable
    from echoes.ml.data import observations

    df = observations()
    r = df[(df.split == "test") & df.has_image & df.has_audio & (df.qc_status == "ok")]
    if not len(r):
        pytest.skip("no same-event pair in the test split")
    r = r.iloc[0]
    with db.session() as s:
        s.add(db.Observation(id="e2e-degraded", origin="held-out test split", status="queued", has_image=True, has_audio=True))
        s.flush()
        s.add(db.MediaFile(observation_id="e2e-degraded", kind="image", path=r.photo_path))
        s.add(db.MediaFile(observation_id="e2e-degraded", kind="audio", path=r.sound_path))

    def boom(*a, **k):
        raise ModelUnavailable("simulated outage for the test")

    monkeypatch.setattr(AudioModel, "get", classmethod(lambda cls: boom()))
    orch._orch = None
    out = orch.analyze_observation("e2e-degraded")
    orch._orch = None
    with db.session() as s:
        o = s.get(db.Observation, "e2e-degraded")
        assert o.status == "done"
        assert "acoustic_intelligence" in (o.summary.get("failed_agents") or [])
    assert out["decision"] is not None


def test_extension_keeps_every_old_class_row_and_trains_only_new_rows():
    """Phase 3: adding species copies the current head's rows exactly; with the gradient mask only new rows move."""
    import torch

    from echoes.pipelines.extend import _mask_hooks, _warm_rows

    g = torch.Generator().manual_seed(0)
    old_w, old_b = torch.randn(3, 8, generator=g), torch.randn(3, generator=g)
    old, new = ["a", "b", "c"], ["a", "b", "c", "d"]
    protos = {"d": torch.randn(8, generator=g)}
    W, b, is_new = _warm_rows(old_w, old_b, old, new, protos)
    assert torch.equal(W[:3], old_w) and torch.equal(b[:3], old_b) and list(is_new) == [False, False, False, True]
    assert abs(float(W[3].norm()) - float(old_w.norm(dim=1).mean())) < 1e-5
    lin = torch.nn.Linear(8, 4)
    with torch.no_grad():
        lin.weight.copy_(W), lin.bias.copy_(b)
    hooks = _mask_hooks(lin, is_new)
    opt = torch.optim.SGD(lin.parameters(), lr=0.5)
    loss = torch.nn.functional.cross_entropy(lin(torch.randn(16, 8, generator=g)), torch.randint(0, 4, (16,), generator=g))
    loss.backward()
    opt.step()
    for h in hooks:
        h.remove()
    assert torch.equal(lin.weight[:3].detach(), old_w) and torch.equal(lin.bias[:3].detach(), old_b)
    assert not torch.equal(lin.weight[3].detach(), W[3])


def test_decode_errors_do_not_show_server_paths(tmp_path):
    from echoes.ml.audio.io import AudioDecodeError, decode
    from echoes.services.extract import ExtractError, probe

    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 8)
    for fn, err in ((probe, ExtractError), (decode, AudioDecodeError)):
        with pytest.raises(err) as e:
            fn(bad)
        assert str(tmp_path) not in str(e.value) and "broken.mp4" not in str(e.value)
