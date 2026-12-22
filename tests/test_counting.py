"""Per-animal numbering and per-species counts (services/counting.py) and where they appear. Inputs are hand-built
per-box results in the shape media._region returns (algorithm tests, not model results)."""
from types import SimpleNamespace

KNOWN, AMBIG, UNFAM = "KNOWN_SPECIES", "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE", "UNFAMILIAR_BIOLOGICAL_PATTERN"


def _box(x, cat=KNOWN, tid=None, common=None, y=0.4):
    return dict(category=cat, taxon_id=tid, species=f"Sp {tid}" if tid else None, common=common, bbox=[x, y, 0.08, 0.1])


def test_numbers_run_left_to_right_within_each_species():
    from echoes.services.counting import count_animals

    # given in detector-score order, not position order
    boxes = [_box(0.7, tid=1, common="Tiger"), _box(0.1, tid=1, common="Tiger"), _box(0.4, tid=2, common="Chital"),
             _box(0.4, tid=1, common="Tiger", y=0.1), _box(0.9, tid=2, common="Chital"), _box(0.2, AMBIG), _box(0.5, UNFAM)]
    c = count_animals(boxes, animal_count=9)
    assert [i["label"] for i in c["instances"]] == ["Tiger 3", "Tiger 1", "Chital 1", "Tiger 2", "Chital 2",
                                                    "Animal (not sure) 1", "Unfamiliar animal 1"]
    assert [(s["name"], s["count"], s["labels"]) for s in c["species"]] == [
        ("Tiger", 3, ["Tiger 1", "Tiger 2", "Tiger 3"]), ("Chital", 2, ["Chital 1", "Chital 2"])]
    assert (c["unsure"], c["unfamiliar"], c["too_small"], c["total"]) == (1, 1, 2, 9)
    assert c["text"] == "Tiger: 3, Chital: 2, unfamiliar: 1, not sure: 1, too small to name: 2. Total 9 animals"


def test_only_known_species_get_a_species_name():
    from echoes.services.counting import count_animals

    # an ambiguous box that still carries a candidate taxon must not be counted as that species
    c = count_animals([dict(category=AMBIG, taxon_id=5, common="Leopard", bbox=[0.1, 0.1, 0.2, 0.2]),
                       dict(category="ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION", taxon_id=5, common="Leopard", bbox=[0.5, 0.1, 0.2, 0.2])])
    assert c["species"] == [] and c["unsure"] == 2 and [i["label"] for i in c["instances"]] == ["Animal (not sure) 1",
                                                                                              "Animal (not sure) 2"]
    assert count_animals([])["text"] == "No animals counted" and count_animals([], 0)["total"] == 0
    one = count_animals([_box(0.3, tid=9, common="Gaur")], animal_count=1)
    assert one["text"] == "Gaur: 1. Total 1 animal" and one["instances"][0]["label"] == "Gaur 1"


def test_label_regions_writes_labels_onto_boxes():
    from echoes.services.counting import label_regions

    boxes = [_box(0.6, tid=1, common="Tiger"), _box(0.2, tid=1, common="Tiger")]
    c = label_regions(boxes, 2)
    assert [b["label"] for b in boxes] == ["Tiger 2", "Tiger 1"] and all(b["group"] == "species" for b in boxes)
    assert "instances" not in c and c["total"] == 2


def test_labelled_box_picture(tmp_path):
    from PIL import Image

    from echoes.ml.render import draw_boxes

    im = Image.new("RGB", (400, 300), (90, 120, 90))
    boxes = [dict(_box(0.1, tid=1, common="Tiger"), label="Tiger 1", group="species"),
             dict(_box(0.6, AMBIG), label="Animal (not sure) 1", group="unsure")]
    out = Image.open(draw_boxes(im, boxes, tmp_path / "b.jpg")).convert("RGB")
    assert out.getpixel((int(0.1 * 400), int(0.4 * 300) + 15))[1] > 180  # green box edge drawn on the left box


def test_video_summary_reports_the_busiest_frame():
    from echoes.services.visits import _video_summary

    def fr(t, n, text):
        an = [dict(category=AMBIG, detector_label="animal") for _ in range(n)]
        return dict(time_s=float(t), status="completed", decision=AMBIG, taxon_id=None, animals=an, animal_count=n,
                    counts=dict(total=n, text=text))
    s = _video_summary([fr(0, 1, "one"), fr(1, 3, "three"), fr(2, 2, "two")], 2)
    assert s["busiest_frame"] == dict(time_s=1.0, counts=dict(total=3, text="three"))


def test_observation_api_labels_stored_boxes():
    from echoes.api.app import _labelled_detections, _media_counts

    m = SimpleNamespace(id=1, kind="image", derived=dict(animal_count=3))
    def det(i, x, cat, common=None, label="animal"):
        top = [dict(taxon_id=7, name="Panthera tigris", common=common or "Tiger", probability=0.9)]
        return SimpleNamespace(id=i, media_id=1, bbox=[x, 0.2, 0.1, 0.1], detector_label=label, detector_score=0.8,
                               category=cat, species=top, novelty=0.1, taxonomy={}, heatmap_path=None)
    dets = [SimpleNamespace(id=0, media_id=1, bbox=[0, 0, 1, 1], detector_label="whole_frame", detector_score=None,
                            category=KNOWN, species=[], novelty=0.1, taxonomy={}, heatmap_path=None),
            det(1, 0.6, KNOWN), det(2, 0.1, KNOWN), det(3, 0.3, AMBIG)]
    out = _labelled_detections(dets, [m])
    assert [d["label"] for d in out] == [None, "Tiger 2", "Tiger 1", "Animal (not sure) 1"]
    c = _media_counts(dets, m)
    assert c["text"] == "Tiger: 2, not sure: 1. Total 3 animals"


# ------------------------------------------------------------------------------------------------- MegaDetector runner
def test_megadetector_output_to_boxes(monkeypatch):
    """The ONNX outputs (labels, xyxy pixel boxes, scores) become ECHOES boxes; a stand-in session replaces the model."""
    import numpy as np
    from PIL import Image

    from echoes.ml.vision import detector as dm

    seen = {}

    class FakeSession:
        def run(self, _, feeds):
            seen.update(feeds)
            labels = np.array([[0, 1, 2, 0, 0]])
            boxes = np.array([[[100, 50, 300, 250], [0, 0, 40, 80], [350, 200, 420, 300], [10, 10, 20, 20], [390, 290, 900, 900]]],
                             np.float32)
            scores = np.array([[0.91, 0.7, 0.4, 0.01, 0.6]], np.float32)  # 0.01 below min_score
            return labels, boxes, scores

    md = dm.MegaDetector.__new__(dm.MegaDetector)
    md.sess = FakeSession()
    out = md.detect(Image.new("RGB", (400, 300)))
    assert seen["images"].shape == (1, 3, 640, 640) and seen["images"].max() <= 1.0
    assert seen["orig_target_sizes"].tolist() == [[400, 300]]
    assert [(d["group"], d["label"]) for d in out] == [("animal", "animal"), ("person", "person"), ("animal", "animal"),
                                                       ("vehicle", "vehicle")]
    a = out[0]
    assert np.allclose(a["bbox"], [0.25, 50 / 300, 0.5, 200 / 300]) and a["score"] == np.float32(0.91)
    clipped = out[2]  # the box running off the image is clipped to it
    assert np.allclose(clipped["bbox"], [390 / 400, 290 / 300, 10 / 400, 10 / 300])


def test_active_detector_follows_the_empty_frame_model(tmp_path, monkeypatch):
    import json

    from echoes.ml import registry
    from echoes.ml.vision import detector as dm

    monkeypatch.setattr(dm, "CKPT", tmp_path)
    monkeypatch.setattr(dm, "_active", {})
    monkeypatch.setattr(registry, "champion", lambda name: "v1")
    (tmp_path / "vision-activity" / "v1").mkdir(parents=True)
    assert dm.active_name() == "coco"  # no card: models fitted before the field existed used COCO
    monkeypatch.setattr(dm, "_active", {})
    (tmp_path / "vision-activity" / "v1" / "card.json").write_text(json.dumps(dict(detector="megadetector")))
    assert dm.active_name() == "megadetector"
    import pytest

    with pytest.raises(ValueError):
        dm.Detector.get("yolo")


def test_counting_scores():
    from echoes.pipelines.camtrap import count_eval

    gt = [[1], [1, 2, 3], [1, 2], []]  # boxes stand in for annotations; the empty frame is ignored
    pred = [[(0.9, 0)], [(0.9, 0), (0.5, 0), (0.1, 0)], [(0.15, 0)], [(0.9, 0)]]
    c = count_eval(gt, pred, 0.2)
    assert c["n"] == 3 and c["exact"] == 1 / 3 and c["under"] == 2 / 3 and c["over"] == 0
    assert c["n_multi"] == 2 and c["exact_multi"] == 0 and c["missed_all"] == 1 / 3 and c["mean_abs_error"] == 1.0


def test_coco_backs_up_people_when_megadetector_finds_animals(monkeypatch):
    from echoes.ml.vision.detector import Detector, detect_for_app

    def box(group, x, score):
        return dict(group=group, label=group, bbox=[x, 0.1, 0.2, 0.5], score=score)

    md = SimpleNamespace(name="megadetector", version="md",
                         detect=lambda im: [box("animal", 0.05, 0.9), box("person", 0.5, 0.4)])
    coco = SimpleNamespace(name="coco", version="coco",
                           detect=lambda im: [box("animal", 0.06, 0.3), box("person", 0.51, 0.8), box("person", 0.8, 0.7)])
    monkeypatch.setattr(Detector, "_inst", {"megadetector": md, "coco": coco})
    dets, version = detect_for_app(None, md)
    assert version == "md+people:coco"
    # animals only from MegaDetector; the overlapping person keeps COCO's higher score; COCO's extra person is added
    assert [(d["group"], d["score"]) for d in dets] == [("animal", 0.9), ("person", 0.8), ("person", 0.7)]
    dets, version = detect_for_app(None, coco)  # COCO active: nothing extra runs
    assert version == "coco" and len(dets) == 3
