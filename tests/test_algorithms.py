"""Unit tests of the decision, open-set, calibration, fusion, clustering and drift algorithms (synthetic arrays)."""
import numpy as np
import pytest

from echoes.ml.decision import AMBIGUOUS, KNOWN, NOISE, UNFAMILIAR, ModalityPolicy, fit_youden, four_way_report


def policy(**kw):
    d = dict(modality="image", novelty_methods=["energy"], novelty_ref={"energy": list(np.linspace(0, 1, 101))},
             t_unknown=0.8, c_known=0.6, bio_threshold=0.5, p_correct_min=0.3)
    d.update(kw)
    return ModalityPolicy(**d)


def test_decision_order_noise_first():
    p = policy()
    assert p.decide(novelty=0.99, confidence=0.99, bio=0.1, p_correct=0.9)[0] == NOISE


def test_decision_low_quality_is_insufficient():
    assert policy().decide(novelty=0.1, confidence=0.99, bio=0.9, p_correct=0.1)[0] == AMBIGUOUS


def test_novel_is_never_forced_into_known():
    # even at maximal confidence, an observation beyond the novelty threshold is not given a known name
    cat, why = policy().decide(novelty=0.95, confidence=0.999, bio=0.9, p_correct=0.9)
    assert cat == UNFAMILIAR and "novelty" in why[0]


def test_known_and_ambiguous():
    assert policy().decide(novelty=0.2, confidence=0.7)[0] == KNOWN
    assert policy().decide(novelty=0.2, confidence=0.3)[0] == AMBIGUOUS


def test_policy_roundtrip():
    p = policy()
    assert ModalityPolicy.from_dict(p.to_dict()).t_unknown == p.t_unknown


def test_youden_separates():
    rng = np.random.default_rng(0)
    t = fit_youden(rng.normal(0, 1, 500), rng.normal(4, 1, 500))
    assert 1 < t < 3


def test_four_way_report_counts():
    r = four_way_report([KNOWN, KNOWN, UNFAMILIAR, NOISE], [KNOWN, AMBIGUOUS, UNFAMILIAR, KNOWN])
    assert r[KNOWN]["n"] == 2 and r[KNOWN]["abstained"] == 0.5
    assert r["coverage"] == 0.75


def test_openset_metrics():
    from echoes.ml.openset import auroc, fpr_at_tpr

    known, unk = np.zeros(100), np.ones(100)
    assert auroc(known, unk) == 1.0
    assert fpr_at_tpr(known, unk) == 0.0


def test_novelty_scorer_flags_far_points():
    from echoes.ml.openset import NoveltyScorer

    rng = np.random.default_rng(1)
    centres = rng.normal(0, 5, (4, 16))
    X = np.concatenate([c + rng.normal(0, 0.3, (50, 16)) for c in centres])
    y = np.repeat(np.arange(4), 50)
    sc = NoveltyScorer().fit(X, y, 4, k=5)
    logits = -np.linalg.norm(X[:, None] - centres[None], axis=2)
    far = rng.normal(0, 5, (20, 16)) + 30
    s_in = sc.scores(logits[:20], X[:20])
    s_out = sc.scores(-np.linalg.norm(far[:, None] - centres[None], axis=2), far)
    for m in ("mahalanobis", "knn", "prototype"):
        assert np.mean(s_out[m]) > np.mean(s_in[m])


def test_temperature_scaling_reduces_nll():
    from echoes.ml.calibration import fit_temperature, nll, softmax

    rng = np.random.default_rng(2)
    y = rng.integers(0, 5, 2000)
    logits = rng.normal(0, 1, (2000, 5))
    logits[np.arange(2000), y] += 1.0
    logits *= 6  # overconfident
    T = fit_temperature(logits, y)
    assert T > 1.5
    assert nll(softmax(logits, T), y) < nll(softmax(logits, 1.0), y)


def test_ece_zero_for_perfect_calibration():
    from echoes.ml.calibration import ece

    conf = np.full(1000, 0.7)
    correct = np.r_[np.ones(700), np.zeros(300)]
    e, _ = ece(conf, correct)
    assert e < 1e-9


def test_label_union_coverage_gives_no_evidence_outside():
    from echoes.ml.fusion import LabelUnion

    u = LabelUnion({"image": [1, 2, 3], "audio": [3, 4]})
    e = u.evidence("audio", np.array([[2.0, 0.0]]), 1.0)
    assert e.shape == (1, 4)
    assert e[0, u.index[1]] == 0 and e[0, u.index[2]] == 0  # species the audio model does not know: no evidence


def test_reliability_fusion_single_modality_and_conflict():
    from echoes.ml.fusion import LabelUnion, ReliabilityFusion, conflict

    u = LabelUnion({"image": [1, 2], "audio": [1, 2]})
    rf = ReliabilityFusion()
    rf.params = {"image": [0.0, 1.0, 1.0], "audio": [0.0, 1.0, 1.0]}
    rf.w_eco = 0.5
    p, used = rf({"image": u.evidence("image", np.array([[3.0, 0.0]]), 1.0)}, {"image": np.array([[0.9, 1.0]])})
    assert p[0].argmax() == 0 and "audio" not in used
    pa = u.probs("audio", np.array([[5.0, 0.0]]), 1.0)[0]
    pi = u.probs("image", np.array([[0.0, 5.0]]), 1.0)[0]
    c = conflict(pa, pi, u, conf_thr=0.5)
    assert c["conflict"] and c["kind"] == "both_confident"


def test_clustering_recovers_blobs_and_keeps_ids():
    from echoes.ml import clustering as cl

    rng = np.random.default_rng(3)
    centres = rng.normal(0, 1, (5, 32))
    X = np.concatenate([c + rng.normal(0, 0.05, (20, 32)) for c in centres])
    y = np.repeat(np.arange(5), 20)
    sel = cl.select(X, y)
    assert sel["best"]["nmi"] > 0.9
    lab = cl.run(sel["selected"]["method"], X, sel["selected"]["params"])
    stab = cl.stability(X, lab, sel["selected"]["method"], sel["selected"]["params"], reps=4)
    assert np.mean(list(stab.values())) > 0.8
    old = {"I-0001": set(range(0, 20)), "I-0002": set(range(20, 40))}
    new = {0: set(range(0, 19)), 7: set(range(20, 40)), 9: set(range(40, 60))}
    m = cl.match_ids(old, new)
    assert m[0] == "I-0001" and m[7] == "I-0002" and m[9] is None


def test_psi_detects_shift():
    from echoes.agents.learning import psi

    rng = np.random.default_rng(4)
    a = rng.normal(0, 1, 2000)
    assert psi(a, rng.normal(0, 1, 2000)) < 0.05
    assert psi(a, rng.normal(1.5, 1, 2000)) > 0.2


def test_group_bootstrap_interval_contains_estimate():
    from echoes.ml.training import bootstrap_ci

    rng = np.random.default_rng(5)
    v = rng.random(400) < 0.7
    g = np.repeat(np.arange(80), 5)
    lo, hi = bootstrap_ci(lambda i: float(v[i].mean()), g, 200)
    assert lo < v.mean() < hi
