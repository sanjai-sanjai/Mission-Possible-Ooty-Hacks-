"""Finding, following, colouring and counting many animals. Drawn shapes stand in for pictures here: they test the rules,
not the models."""
import itertools

import numpy as np
import pytest
from PIL import Image

from echoes.ml import paint
from echoes.ml.decision import AMBIGUOUS, KNOWN, UNFAMILIAR
from echoes.ml.vision import scene
from echoes.services import colours, follow
from echoes.services.counting import label_regions

G = 64  # side of the drawn outline grid


def shape(x, y, w, h):
    m = np.full((G, G), -10.0, np.float32)
    m[int(y * G):int(np.ceil((y + h) * G)), int(x * G):int(np.ceil((x + w) * G))] = 10.0
    return m


def det(x, y, w, h, score=0.9, kind="mammal", label="deer", outline=None):
    return dict(bbox=[x, y, w, h], score=score, group="animal", kind=kind, label=label,
                outline=shape(x, y, w, h) if outline is None else outline)


# ---- colours ------------------------------------------------------------------------------------------------------------
def test_one_colour_per_species_whatever_the_order():
    taxa = [41944, 43335, 42283, 20526, 41967]
    first = colours.assign(taxa)
    for order in itertools.permutations(taxa):
        assert colours.assign(order) == first
    a = dict(group="species", taxon_id=43335)
    assert colours.of(a, first) == colours.of(dict(a), first) == first[43335]


def test_species_side_by_side_never_look_alike():
    rng = np.random.default_rng(0)
    for _ in range(300):
        c = colours.assign(rng.choice(200_000, size=6, replace=False))
        assert len(set(c.values())) == 6
        assert min(colours._apart(a, b) for a, b in itertools.combinations(c.values(), 2)) >= 100


def test_live_colours_stay_when_a_new_species_walks_in():
    held = {}
    before = dict(colours.assign([43335], held))
    after = colours.assign([12, 43335, 20526], held)
    assert after[43335] == before[43335] and len(set(after.values())) == 3


def test_animals_without_a_name_are_grey():
    used = set(colours.PALETTE)
    for g in ("unsure", "unfamiliar"):
        assert colours.of(dict(group=g, taxon_id=None), {}) not in used


# ---- finding ------------------------------------------------------------------------------------------------------------
def test_a_body_part_is_not_a_second_animal():
    body, head = det(.1, .3, .5, .4), det(.12, .32, .12, .12, score=.6)
    animals, maybes = scene._no_parts([body, head], [])
    assert animals == [body] and maybes == []


def test_a_small_bird_on_a_large_animal_stays_a_maybe():
    animals, maybes = scene._no_parts([det(.1, .3, .5, .4)], [det(.2, .35, .06, .06, .2, "bird", "wild bird"),
                                                             det(.4, .35, .06, .06, .2, "mammal")])
    assert len(animals) == 1 and [m["kind"] for m in maybes] == ["bird"]


def test_two_touching_animals_with_one_outline_are_two():
    both = np.maximum(shape(.1, .3, .3, .4), shape(.4, .3, .3, .4))
    animals, _ = scene._no_parts([det(.1, .3, .33, .4, .9, outline=both.copy()), det(.37, .3, .33, .4, .8, outline=both.copy())], [])
    assert len(animals) == 1  # the same outline twice cannot be told apart
    left = shape(.1, .3, .3, .4)
    animals, _ = scene._no_parts([det(.1, .3, .33, .4, .9, outline=left), det(.37, .3, .33, .4, .8, outline=both.copy())], [])
    assert len(animals) == 2
    assert not ((animals[0]["outline"] > 0) & (animals[1]["outline"] > 0)).any()  # no part of the picture counted twice


def test_the_neighbour_is_painted_over_before_naming():
    im = np.full((200, 200, 3), 120, np.uint8)
    im[60:140, 20:100], im[60:140, 100:180] = (255, 0, 0), (0, 0, 255)
    a, b = det(.1, .3, .4, .4), det(.5, .3, .4, .4)
    piece = np.asarray(scene.cut(Image.fromarray(im), a, [a, b]))
    red, blue = (piece == (255, 0, 0)).all(-1).mean(), (piece == (0, 0, 255)).all(-1).mean()
    assert red > .24 and blue < .01  # all of it is there (a quarter of the piece: there is room around it), its neighbour is not


def test_the_species_model_sees_the_whole_animal():
    """It looks at the middle square of what it is given: a tight wide piece would lose the head and the tail."""
    im = np.full((400, 700, 3), 120, np.uint8)
    im[200:260, 300:310], im[200:260, 500:510] = (255, 0, 0), (0, 0, 255)  # head and tail of a long animal
    piece = scene.cut(Image.fromarray(im), dict(bbox=[300 / 700, .5, .3, .15], outline=None))
    w, h = piece.size
    assert abs(w - h) <= 1
    p = np.asarray(piece)
    assert (p == (255, 0, 0)).all(-1).any() and (p == (0, 0, 255)).all(-1).any()
    edge = scene.cut(Image.fromarray(im), dict(bbox=[.9, .8, .1, .2], outline=None))  # at the edge the square moves inwards
    assert abs(edge.size[0] - edge.size[1]) <= 1


def test_a_withheld_name_is_given_only_beside_a_firm_one():
    from echoes.agents.orchestrator import by_company

    say = lambda cat, taxon, conf: dict(category=cat, taxon_id=taxon, confidence=conf, reasons=["novelty too high"])
    a = by_company([say(KNOWN, 1, .8), say(UNFAMILIAR, 1, .95), say(UNFAMILIAR, 1, .7), say(UNFAMILIAR, 2, .99), say(AMBIGUOUS, 1, .92)])
    assert [d["category"] for d in a] == [KNOWN, KNOWN, UNFAMILIAR, UNFAMILIAR, KNOWN]
    assert "beside it" in a[1]["reasons"][0] and "novelty too high" in a[1]["reasons"][0]
    assert by_company([say(UNFAMILIAR, 1, .99), say(UNFAMILIAR, 1, .99)])[0]["category"] == UNFAMILIAR  # none was firm


def test_doubt_between_sister_species_is_settled_by_the_herd():
    from echoes.agents.orchestrator import by_company

    def say(cat, *guesses):
        top = [dict(taxon_id=t, name=n, probability=p) for t, n, p in guesses]
        return dict(category=cat, taxon_id=top[0]["taxon_id"], confidence=top[0]["probability"], top=top, reasons=["poor view"])

    sav, forest, gaur = (1, "Loxodonta africana"), (2, "Loxodonta cyclotis"), (3, "Bos gaurus")
    firm, unsure = say(KNOWN, (*sav, .97)), lambda: say(AMBIGUOUS, (*sav, .79), (*forest, .2))
    assert by_company([firm, unsure()])[1]["category"] == KNOWN
    assert by_company([firm, say(KNOWN, (*forest, .95)), unsure()])[2]["category"] == AMBIGUOUS       # both are here
    assert by_company([firm, say(AMBIGUOUS, (*forest, .6), (*sav, .39))])[1]["category"] == AMBIGUOUS  # leans the other way
    assert by_company([firm, say(AMBIGUOUS, (*sav, .72), (*gaur, .2))])[1]["category"] == AMBIGUOUS    # not a sister species


def test_a_live_camera_remembers_its_animals():
    from echoes.services.live_animals import NAMED_AT_ONCE, Eye

    e = Eye()
    herd = lambda dx: [dict(det(.05 * i + dx, .5, .04, .1), weak=False) for i in range(12)]
    first = herd(0)
    e.remember(first)
    now = e.choose(first)
    assert len(now) == NAMED_AT_ONCE  # a large herd is named over a few pictures
    for d in now:
        d.update(views=1, logits=np.ones(3), emb=np.ones(3), say="a name")
    second = herd(.005)
    e.remember(second)
    assert sum(d["views"] for d in second) == NAMED_AT_ONCE and sum(d.get("say") == "a name" for d in second) == NAMED_AT_ONCE
    assert all(d["views"] == 0 for d in e.choose(second)[:12 - NAMED_AT_ONCE])  # those not yet named come first
    e.at -= 100  # the camera was off for a while
    third = herd(.005)
    e.remember(third)
    assert all(d["views"] == 0 for d in third)


def test_a_weak_find_counts_only_with_a_matching_species_name(monkeypatch):
    from echoes.agents import orchestrator as o

    monkeypatch.setattr(scene, "broad_kind", lambda t: "bird" if t == 1 else "mammal")
    say = lambda cat, taxon, conf: dict(category=cat, taxon_id=taxon, confidence=conf)
    assert o.backs_up(say(KNOWN, 1, .6), "bird")
    assert not o.backs_up(say(KNOWN, 2, .6), "bird")        # the finder saw a bird, the name is a mammal
    assert o.backs_up(say(KNOWN, 2, .95), "bird")
    assert not o.backs_up(say(KNOWN, 1, .3), "bird")
    for c in (AMBIGUOUS, UNFAMILIAR):
        assert not o.backs_up(say(c, 1, .99), "bird")


# ---- following ----------------------------------------------------------------------------------------------------------
def test_each_animal_is_followed_as_one():
    frames = [[det(.1 + .02 * t, .5, .15, .2), det(.6 - .02 * t, .5, .15, .2), det(.5, .1, .04, .04, kind="bird")] for t in range(8)]
    frames[3] = frames[3][:1] + frames[3][2:]  # the second one is hidden for a moment
    ts = sorted(follow.tracks(frames), key=len, reverse=True)
    assert [len(t) for t in ts] == [8, 8, 7]
    for t in ts:
        assert len({frames[i][k]["kind"] for i, k in t}) == 1


def test_no_animal_is_followed_into_another_scene():
    """The film cuts from a fawn to a leopard at the same place: the leopard must not keep the fawn's name."""
    frames = [[det(.4, .4, .3, .3)] for _ in range(4)]
    assert len(follow.tracks(frames)) == 1
    assert sorted(len(t) for t in follow.tracks(frames, cuts={2})) == [2, 2]
    rng = np.random.default_rng(0)
    meadow = np.zeros((90, 160, 3), np.uint8) + np.array([60, 140, 50], np.uint8)
    meadow[:40] = (120, 170, 220)
    meadow[50:70, 60:90] = (150, 100, 60)
    moved = np.roll(meadow, 6, 1)
    night = rng.integers(0, 60, (90, 160, 3)).astype(np.uint8)
    a, b, c = (follow.look_of(Image.fromarray(x)) for x in (meadow, moved, night))
    assert not follow.new_scene(a, b) and follow.new_scene(b, c)


def test_a_faint_find_on_an_animal_is_a_part_of_it():
    big = det(.4, .3, .4, .5, score=.7, label="giraffe")
    hip = det(.36, .6, .2, .15, score=.1, label="giraffe")
    behind = det(.36, .6, .2, .15, score=.35, label="giraffe")  # found more clearly: another animal, half hidden
    bird = det(.45, .28, .05, .05, score=.1, kind="bird", label="wild bird")
    assert scene._no_parts([dict(big)], [dict(hip)])[1] == []
    assert len(scene._no_parts([dict(big)], [dict(bird)])[1]) == 1
    big["outline"] = shape(.5, .3, .3, .5)
    assert len(scene._no_parts([dict(big)], [dict(behind)])[1]) == 1


def test_two_animals_that_swap_tracks_keep_their_own_names():
    """A leopard and a fawn cross between two frames: each track then shows first one species, then the other."""
    from echoes.services import video_animals as va

    genus = np.array(["Panthera", "Aepyceros", "Equus"])
    leopard, fawn = np.array([.96, .03, .01]), np.array([.02, .97, .01])
    truth = {(i, k): (leopard if (k == 0) == (i < 7) else fawn) for i in range(12) for k in (0, 1)}
    asked = []
    chains = [[(i, k) for i in range(12)] for k in (0, 1)]
    out, views = va._unswap(chains, [[(0, k), (5, k), (11, k)] for k in (0, 1)], asked.extend, truth.__getitem__, genus)
    assert sorted((t[0], t[-1]) for t in out) == [((0, 0), (6, 0)), ((0, 1), (6, 1)), ((7, 0), (11, 0)), ((7, 1), (11, 1))]
    assert len(asked) <= 8 and all(set(v) <= set(t) and v for t, v in zip(out, views))
    doubtful = np.array([.35, .05, .6])  # one unclear view does not make a new animal
    assert va._change(np.stack([leopard, leopard, doubtful]), genus) is None
    assert va._change(np.stack([leopard, fawn]), np.array(["Panthera", "Panthera", "Equus"])) is None  # sister species


def test_an_animal_that_stays_in_place_keeps_its_name():
    from echoes.services import video_animals as va

    def say(cat, *ids):
        return dict(category=cat, taxon_id=ids[0], confidence=.7, top=[dict(taxon_id=t) for t in ids], reasons=["poor view"])

    still, away = [.1, .2, .5, .7], [.6, .2, .3, .5]
    chains = [[(0, 0), (1, 0)], [(2, 0), (3, 0)], [(2, 1)]]
    box = lambda p: away if p[1] == 1 else still
    named = [say(KNOWN, 5), say(AMBIGUOUS, 6, 5), say(AMBIGUOUS, 6, 5)]
    va._same_animal(named, chains, box, set())
    assert [(d["category"], d["taxon_id"]) for d in named] == [(KNOWN, 5), (KNOWN, 5), (AMBIGUOUS, 6)]
    assert "clearer views" in named[1]["reasons"][0] and "poor view" in named[1]["reasons"][0]
    for named, cuts in (([say(KNOWN, 5), say(AMBIGUOUS, 6, 5), say(AMBIGUOUS, 6)], {2}),        # another scene
                        ([say(KNOWN, 5), say(AMBIGUOUS, 6, 7, 8, 5), say(AMBIGUOUS, 6)], set())):  # not among its best guesses
        va._same_animal(named, chains, box, cuts)
        assert named[1]["category"] == AMBIGUOUS


def test_heavy_work_takes_turns_and_the_live_camera_goes_first():
    import threading
    import time

    from echoes.services.turns import turn

    order, now = [], []

    def job(name, live):
        with turn(live=live):
            now.append(name)
            assert len(now) == 1  # never two at once
            order.append(name)
            time.sleep(.02)
            now.remove(name)

    with turn():
        with turn():  # nesting in one thread is fine
            jobs = [threading.Thread(target=job, args=a) for a in (("video 1", False), ("video 2", False), ("live", True))]
            for j in jobs:
                j.start()
                time.sleep(.05)
    for j in jobs:
        j.join(5)
    assert order[0] == "live" and sorted(order) == ["live", "video 1", "video 2"]


def test_one_view_of_a_neighbour_leaves_the_track():
    from echoes.services import video_animals as va

    genus = np.array(["Panthera", "Aepyceros", "Equus"])
    leopard, fawn, unclear = np.array([.99, .005, .005]), np.array([.01, .98, .01]), np.array([.3, .6, .1])
    assert va._odd(np.stack([leopard, leopard, fawn, leopard]), genus) == [2]
    assert va._odd(np.stack([leopard, leopard, unclear, leopard]), genus) == []
    assert va._odd(np.stack([unclear, unclear, leopard, unclear]), genus) == []  # then the clear view is the one to trust
    truth = {(i, 0): fawn if i == 2 else leopard for i in range(5)}
    chain = [(i, 0) for i in range(5)]
    out, _ = va._unswap([chain], [chain], lambda points: None, truth.__getitem__, genus)
    assert sorted(out) == [[(0, 0), (1, 0), (3, 0), (4, 0)], [(2, 0)]]


def test_views_that_disagree_call_for_more_views():
    from echoes.services import video_animals as va

    ostrich, springbok, half = np.array([.98, .02]), np.array([.02, .98]), np.array([.7, .3])
    assert va._doubtful([ostrich, springbok]) and va._doubtful([ostrich, half])
    assert not va._doubtful([ostrich, ostrich])


def test_an_unclear_moment_does_not_split_an_animal():
    from echoes.services import video_animals as va

    genus = np.array(["Struthio", "Melursus", "Antidorcas"])
    ostrich, bent, springbok = np.array([.98, .01, .01]), np.array([.1, .6, .3]), np.array([.01, .01, .98])
    assert va._change(np.stack([bent, bent, bent, ostrich, ostrich]), genus) is None
    assert va._change(np.stack([ostrich, ostrich, springbok, springbok]), genus) == (2, 0, 2)


def test_unclear_views_are_not_evidence_unless_most_are_unclear():
    from echoes.services import video_animals as va

    p = {"a": np.array([.9, .1, 0]), "b": np.array([.6, .4, 0]), "c": np.array([.4, .3, .3]), "d": np.array([.35, .35, .3])}
    assert va._telling(["a", "b", "c"], p.__getitem__) == ["a", "b"]
    assert va._telling(["a", "c", "d"], p.__getitem__) == ["a", "c", "d"]
    assert va._telling(["a", "b", "c", "d"], p.__getitem__) == ["a", "b", "c", "d"]


def test_a_small_animal_is_counted_even_when_its_name_is_held_back():
    from echoes.services import video_animals as va

    egret = dict(category=UNFAMILIAR, taxon_id=20526, confidence=.94)  # a bird
    assert va._surely_an_animal(egret, "bird", 5)
    assert not va._surely_an_animal(egret, "bird", 2) and not va._surely_an_animal(egret, "mammal", 5)
    assert not va._surely_an_animal(dict(egret, confidence=.6), "bird", 5)


def test_a_surprise_in_a_single_frame_is_not_counted():
    from echoes.services import video_animals as va

    egret = dict(category=KNOWN, taxon_id=5, confidence=.93)
    assert va._once_is_enough(egret, {5, 7}) and not va._once_is_enough(egret, {7})
    assert va._once_is_enough(dict(egret, confidence=.99), {7})
    assert not va._once_is_enough(dict(egret, category=AMBIGUOUS), {5})


def test_a_neighbour_is_painted_over_with_its_rim():
    """Outlines are a little too small, so a thin rim of the neighbour used to stay visible and could give its name."""
    from PIL import Image
    from echoes.ml.vision import scene

    a = np.full((200, 200, 3), 90, np.uint8)
    a[60:140, 40:90] = (200, 30, 30)    # this animal
    a[60:140, 110:160] = (30, 30, 220)  # the neighbour; its outline misses 2 pixels on every side
    def find(x0, x1, y0, y1, box):
        o = np.full((200, 200), -5.0, np.float32)
        o[y0:y1, x0:x1] = 5.0
        return dict(bbox=box, outline=o)

    me, other = find(40, 90, 60, 140, [.2, .3, .25, .4]), find(112, 158, 62, 138, [.55, .3, .25, .4])
    piece = np.asarray(scene.cut(Image.fromarray(a), me, [me, other])).astype(int)
    assert not (piece[..., 2] > 180).any()                      # nothing of the neighbour is left
    assert (piece[..., 0] > 180).sum() == 50 * 80               # and nothing of this animal is painted over


def test_two_touching_animals_are_told_apart_by_their_outlines():
    """Their boxes are nearly the same, their outlines are not. One animal found twice still counts once."""
    from echoes.ml.vision import scene

    def find(box, x0, x1, score):
        o = np.full((40, 60), -5.0, np.float32)
        o[10:30, x0:x1] = 5.0
        return dict(bbox=box, score=score, label="x", kind="mammal", group="animal", outline=o)

    a, b = find([.10, .2, .6, .5], 8, 26, .6), find([.02, .2, .62, .6], 27, 42, .5)
    again = find([.12, .2, .6, .5], 9, 26, .5)
    assert scene.iou(a["bbox"], b["bbox"]) > scene.SAME
    kept = scene.once([a, b, again], both=.9)
    assert len(kept) >= 2 and len(scene._no_parts([a, b, again], [])[0]) == 2
    assert len(scene.once([a, dict(b, score=.2)], both=.9)) == 1  # a weak one needs its own place
    assert scene.lies_on(again["outline"], [a["outline"]]) and not scene.lies_on(b["outline"], [a["outline"]])


def test_an_animal_that_left_long_ago_is_a_new_one():
    here = [det(.4, .4, .2, .2)]
    assert len(follow.tracks([here] + [[]] * (follow.MAX_GAP + 1) + [here])) == 2


# ---- drawing ------------------------------------------------------------------------------------------------------------
def _animals(n_a=2, n_b=1):
    out = [dict(category=KNOWN, taxon_id=1, species="A a", common="Aa", confidence=.9, bbox=[.1 + .2 * i, .1, .1, .2]) for i in range(n_a)]
    out += [dict(category=KNOWN, taxon_id=2, species="B b", common="Bb", confidence=.9, bbox=[.1 + .2 * i, .6, .1, .2]) for i in range(n_b)]
    return out


def test_picture_fills_each_animal_with_the_colour_of_its_species(tmp_path):
    animals = _animals()
    counts = label_regions(animals, len(animals))
    col = colours.assign([1, 2])
    for a in animals:
        a["colour"], a["score"] = colours.of(a, col), shape(*a["bbox"])
    grey = Image.new("RGB", (640, 640), (100, 100, 100))
    im = np.asarray(paint.picture(grey, animals, colours.legend(counts, col), counts["total"], tmp_path / "p.jpg")).astype(int)
    assert (tmp_path / "p.jpg").exists()
    at = lambda a: im[int((a["bbox"][1] + .15) * 640), int((a["bbox"][0] + .05) * 640)]
    assert (at(animals[0]) == at(animals[1])).all()              # same species, same colour
    assert np.abs(at(animals[0]) - at(animals[2])).sum() > 60    # another species, another colour
    assert (im[600, 600] == 100).all()                           # nothing outside the animals is touched
    want = .58 * 100 + .42 * np.array(colours.rgb(animals[0]["colour"]))
    assert np.abs(at(animals[0]) - want).max() <= 2


def test_overlapping_animals_never_mix_their_colours():
    big, small = np.zeros((100, 100), bool), np.zeros((100, 100), bool)
    big[10:90, 10:90], small[40:60, 40:60] = True, True
    im = paint.fill(np.full((100, 100, 3), 100, np.uint8), [dict(mask=big, colour=(255, 0, 0)), dict(mask=small, colour=(0, 0, 255))], .5)
    assert tuple(im[50, 50]) == (50, 50, 177) and tuple(im[20, 20]) == (177, 50, 50)


def test_the_key_adds_up():
    animals = _animals(3, 2) + [dict(category=AMBIGUOUS, taxon_id=None, bbox=[.5, .4, .1, .1])]
    counts = label_regions(animals, 7)  # one more was found than could be looked at
    rows = colours.legend(counts, colours.assign([1, 2]))
    assert counts["total"] == 7 == sum(r["count"] for r in rows)
    assert [(r["name"], r["count"]) for r in rows] == [("Aa", 3), ("Bb", 2), ("Animal (not sure)", 2)]


def test_live_shapes_follow_the_outline():
    p = paint.polygons(shape(.25, .5, .25, .25))
    assert len(p) == 1
    xs, ys = np.array(p[0]).T
    assert abs(xs.min() - .25) < .03 and abs(xs.max() - .5) < .03 and abs(ys.min() - .5) < .03 and abs(ys.max() - .75) < .03
    assert paint.polygons(np.full((G, G), -5.0, np.float32)) == []


# ---- the outlined video -------------------------------------------------------------------------------------------------
@pytest.fixture
def clip_of_two(tmp_path):
    """A 2-second film: a white square walks to the right, a textured "person" stands at the right."""
    import av

    p, rng = tmp_path / "in.mp4", np.random.default_rng(1)
    person = rng.integers(0, 255, (60, 30, 3), np.uint8)
    ground = np.kron(rng.integers(60, 120, (20, 40), np.uint8), np.ones((8, 8), np.uint8))[..., None].repeat(3, -1)
    with av.open(str(p), "w") as c:
        v = c.add_stream("libx264", rate=20)
        v.width, v.height, v.pix_fmt, v.options = 320, 160, "yuv420p", dict(crf="12")
        for i in range(40):
            f = ground.copy()
            f[60:100, 20 + 2 * i:60 + 2 * i] = np.kron(rng.integers(200, 255, (5, 5), np.uint8), np.ones((8, 8), np.uint8))[..., None] if i == 0 else sq
            sq = f[60:100, 20 + 2 * i:60 + 2 * i].copy()
            f[60:120, 270:300] = person
            for pk in v.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pk)
        for pk in v.encode(None):
            c.mux(pk)
    return p


def test_outlined_video_moves_with_the_animal_and_keeps_people_blurred(clip_of_two, tmp_path):
    import av

    from echoes.services import clip

    def key(t):
        x = (20 + 40 * t) / 320
        s = np.full((40, 80), -120, np.int8)
        s[15:25, int(x * 80):int(x * 80) + 10] = 120
        return dict(time_s=t, people=[[270 / 320, 60 / 160, 30 / 320, 60 / 160]],
                    counts=dict(total=1, legend=[dict(name="Aa", count=1, colour="#e8352e", taxon_id=1)]),
                    animals=[dict(track=0, bbox=[x, .375, .125, .25], colour="#e8352e", group="species", taxon_id=1, name="Aa", score=s)])

    out = clip.render(clip_of_two, tmp_path / "out.mp4", [key(0.0), key(1.0), key(1.9)], 2.0)
    frames = [(f.time, f.to_ndarray(format="rgb24").astype(int)) for f in av.open(str(tmp_path / "out.mp4")).decode(video=0)]
    assert out["frames"] == len(frames) >= 20 and abs(frames[-1][0] - 1.95) < .15
    orig = {round(f.time, 3): f.to_ndarray(format="rgb24").astype(int) for f in av.open(str(clip_of_two)).decode(video=0)}
    red = lambda f: (f[..., 0] - f[..., 1] > 50) & (f[..., 0] - f[..., 2] > 50)
    for t, f in frames[2:-2]:
        ys, xs = np.nonzero(red(f)[62:98])  # between two keys the colour is where the animal is, not where a key saw it
        assert abs(np.median(xs) - (40 + 40 * t)) < 10, t
        src = orig[min(orig, key=lambda k: abs(k - t))]
        assert f[65:115, 273:297].std() < .55 * src[65:115, 273:297].std(), "the person must stay blurred"


# ---- upload: the whole video is analysed together ------------------------------------------------------------------------
from test_visits import iso, make_video  # noqa: E402,F401


@pytest.fixture
def stand_in(iso, monkeypatch):  # noqa: F811
    """The search for animals is replaced by a fixed answer (2 of species 1, 1 without a name); all else is the real path."""
    from echoes.services import media, video_animals, visits

    monkeypatch.setattr(media, "ready", lambda: {"image": dict(available=True, missing=[]), "audio": dict(available=False, missing=["audio-species"])})
    monkeypatch.setattr(visits, "_combine", lambda vid, res, S: visits._fallback_overall(res, "test"))
    monkeypatch.setattr(video_animals, "available", lambda: True)

    def analyse(frames, progress):
        results, keys, col = [], [], colours.assign([1])
        for f in frames:
            animals = _animals(2, 0) + [dict(category=AMBIGUOUS, taxon_id=None, species=None, common=None, confidence=.2, bbox=[.5, .5, .1, .1])]
            for i, a in enumerate(animals):
                a.update(track=i, candidates=[], detector_label="animal", detector_score=.9)
            counts = label_regions(animals, 3)
            for a in animals:
                a["colour"] = colours.of(a, col)
            counts["legend"] = colours.legend(counts, col)
            results.append(dict(status="completed", decision=KNOWN, taxon_id=1, species="A a", common="Aa", confidence=.9, best=animals[0],
                                animals=animals, animal_count=3, counts=counts, people_blurred=0, display=None, boxes=None))
            keys.append(dict(time_s=f["time_s"], people=[], counts=counts, animals=[
                dict(track=a["track"], bbox=a["bbox"], colour=a["colour"], group=a["group"], taxon_id=a["taxon_id"], name=a["common"],
                     score=np.clip(shape(*a["bbox"]) * 12, -127, 127).astype(np.int8)) for a in animals]))
        progress(1, 1, "test")
        return dict(results=results, keys=keys, colours=col, animals_followed=3)

    monkeypatch.setattr(video_animals, "analyse", analyse)
    return iso


def _upload(folder):
    from echoes.services import visits

    p = make_video(folder / "herd.mp4", seconds=3.0)
    v = visits.create_upload(p, "herd.mp4")
    visits.process_visit(None, v["id"])
    return visits.get(v["id"]), visits


def test_upload_gives_an_outlined_video_colours_and_counts(stand_in):
    v, visits = _upload(stand_in)
    r = v["result"]
    f = visits.HISTORY / v["folder"] / r["outlined_video"]
    from echoes.services.extract import probe

    p = probe(f)
    assert p["has_audio"] and abs(p["duration_s"] - 3.0) < .4 and p["video_codec"] == "h264"
    s = r["video"]["summary"]
    assert s["max_animals_visible"] == 3 and s["max_unnamed"] == 1
    assert [(x["common"], x["max_visible"]) for x in s["species"]] == [("Aa", 2)]
    assert r["colours"] == {"1": colours.assign([1])[1]}
    assert r["outlined_video"] in [x["path"] for x in v["files"]]
    assert not any("score" in a for e in r["video"]["timeline"] for a in e.get("animals") or [])  # no raw outlines in the database


def test_upload_falls_back_to_single_frames(stand_in, monkeypatch):
    from echoes.services import media, video_animals

    monkeypatch.setattr(video_animals, "analyse", lambda *a: 1 / 0)
    one = dict(status="completed", decision=AMBIGUOUS, taxon_id=None, species=None, common=None, confidence=.1, best=dict(candidates=[]),
               animals=[], animal_count=0, counts=None, people_blurred=0, display=None, boxes=None)
    monkeypatch.setattr(media, "analyze_media", lambda *a, **k: dict(one))
    v, _ = _upload(stand_in)
    assert v["steps"]["video"]["status"] == "completed" and not v["result"].get("outlined_video")


def test_a_tiny_animal_gets_a_maybe_and_is_never_counted_as_the_species():
    from echoes.services import video_animals as va

    top = [dict(taxon_id=5, name="Ardea ibis", common="Western Cattle-Egret", probability=.94)]
    d = dict(category=UNFAMILIAR, taxon_id=5, confidence=.94, top=top)
    assert va.tiny_maybe(d, 28, "bird") == dict(taxon_id=5, name="Western Cattle-Egret")
    assert va.tiny_maybe(d, 200, "bird") is None                             # a large unfamiliar animal stays unfamiliar
    assert va.tiny_maybe(dict(d, confidence=.7), 28, "bird") is None
    assert va.tiny_maybe(dict(d, category=AMBIGUOUS), 28, "bird") is None
    assert va.tiny_maybe(d, 28, "mammal") is None and va.tiny_maybe(d, 28, None) is None
    box = dict(category=UNFAMILIAR, taxon_id=None, species=None, common=None, bbox=[.1, .1, .1, .1])
    animals = [dict(box, maybe=va.tiny_maybe(d, 28, "bird")), dict(box, bbox=[.5, .1, .1, .1], maybe=None)]
    c = label_regions(animals, 2)
    assert c["species"] == [] and c["unfamiliar"] == 1 and c["total"] == 2
    assert [a["label"] for a in animals] == ["Maybe Western Cattle-Egret 1", "Unfamiliar animal 1"]
    col = colours.assign([5])
    assert colours.of(animals[0], col) == col[5]
    assert [r["name"] for r in colours.legend(c, col)] == ["Maybe Western Cattle-Egret", "Unfamiliar animal"]


def test_live_another_animal_in_the_same_place_does_not_inherit_the_name():
    """A young impala stood where the leopard had been one picture earlier and was called "Leopard 2"."""
    from echoes.services.live_animals import add_view

    genus, em = np.array(["Panthera", "Aepyceros", "Antidorcas"]), np.ones(4)
    leopard, impala, unclear = np.array([9., 0., 0.]), np.array([0., 8., 3.]), np.array([1., 1.2, 1.1])
    d = dict(views=2, logits=leopard, emb=em, stayed=True)
    assert add_view(d, impala, em, genus, 1.0) == 0 and int(d["logits"].argmax()) == 1 and d["views"] == 1
    d = dict(views=2, logits=leopard, emb=em, stayed=True)
    assert add_view(d, unclear, em, genus, 1.0) == 2 and int(d["logits"].argmax()) == 0  # it only turned its head away


def test_live_a_weak_find_does_not_inherit_a_name_it_does_not_look_like():
    from echoes.services.live_animals import add_view

    genus, em = np.array(["Panthera", "Funambulus", "Pycnonotus", "Turdoides", "Passer"]), np.ones(4)
    leopard, grass = np.array([9., 0., 0., 0., 0.]), np.array([0., 1.3, 1.1, 1., .9])
    d = dict(views=2, logits=leopard, emb=em, weak=True)
    assert add_view(d, grass, em, genus, 1.0) == 0 and int(d["logits"].argmax()) != 0
    d = dict(views=2, logits=leopard, emb=em, weak=False)
    assert add_view(d, grass, em, genus, 1.0) == 2  # a certain animal that turned away keeps its evidence


def test_a_dog_asleep_on_a_cow_is_an_animal_of_its_own():
    def box(x0, y0, x1, y1, score, label):
        m = np.full((100, 100), -10.0, np.float32)
        m[y0:y1, x0:x1] = 5
        return dict(bbox=[x0 / 100, y0 / 100, (x1 - x0) / 100, (y1 - y0) / 100], score=score, label=label, kind="mammal", outline=m)

    for cow, dog in ((.97, .95), (.93, .95)):  # whichever was found more surely
        animals, _ = scene._no_parts([box(5, 5, 95, 95, cow, "cow"), box(40, 6, 70, 36, dog, "dog")], [])
        by = {a["label"]: (a["outline"] > 0).sum() for a in animals}
        assert by == {"cow": 90 * 90 - 30 * 30, "dog": 30 * 30}
    # a head that the finder calls by the same word, or by another word without being sure, is still a part
    assert len(scene._no_parts([box(5, 5, 95, 95, .97, "cow"), box(40, 6, 70, 36, .95, "cow")], [])[0]) == 1
    assert len(scene._no_parts([box(5, 5, 95, 95, .97, "cow"), box(40, 6, 70, 36, .6, "dog")], [])[0]) == 1


# ---- one animal in front of another -------------------------------------------------------------------------------------
class TwoAnimals:
    """Stands in for the outline model: two animals that it cannot tell apart from their boxes, only from points on them."""

    def __init__(self, a, b):
        self.a, self.b, self.gw, self.gh = a > 0, b > 0, G, G

    def boxes(self, boxes):
        return np.stack([np.where(self.a | self.b, 10.0, -10.0)] * len(boxes)).astype(np.float32), np.ones(len(boxes))

    def hints(self, boxes, yes, no):
        out = []
        for y, n in zip(yes, no):
            on = lambda m, pts: sum(bool(m[int(q), int(p)]) for p, q in pts)
            wants_a = on(self.a, y) + on(self.b, n) >= on(self.b, y) + on(self.a, n)
            out.append(np.where(self.a if wants_a else self.b, 10.0, -10.0))
        return np.stack(out).astype(np.float32), np.full(len(out), 0.9)


def young_before_leopard():
    """A young antelope (left, low) in front of a leopard (right, high): the finder's two boxes overlap by more than half."""
    young, leopard = shape(0.1, 0.45, 0.5, 0.4), shape(0.35, 0.15, 0.4, 0.7)
    leopard = np.where(young > 0, -10.0, leopard).astype(np.float32)
    both = np.where((young > 0) | (leopard > 0), 10.0, -10.0).astype(np.float32)
    return young, leopard, both


def test_two_animals_with_one_outline_come_apart():
    young, leopard, both = young_before_leopard()
    r = scene.pull_apart(TwoAnimals(young, leopard), G, G, [([0.1, 0.4, 0.55, 0.45], both, [0.3, 0.15, 0.45, 0.7], both)])[0]
    assert ((r[0] > 0) == (young > 0)).all() and ((r[2] > 0) == (leopard > 0)).all()
    # the same box twice: nothing says where a second animal would be
    assert scene.pull_apart(TwoAnimals(young, leopard), G, G, [([0.1, 0.4, 0.5, 0.45], both, [0.1, 0.4, 0.5, 0.45], both)]) == [None]


def test_a_dropped_box_of_the_finder_offers_the_second_animal():
    young, leopard, both = young_before_leopard()
    im = np.full((G, G, 3), 90, np.uint8)
    im[young > 0], im[leopard > 0] = (170, 90, 50), (220, 200, 120)
    a = det(0.3, 0.15, 0.45, 0.7, outline=both)
    pairs = scene._double(Image.fromarray(im), TwoAnimals(young, leopard), [a], [a, det(0.1, 0.3, 0.6, 0.55, score=0.5)], 2)
    assert len(pairs) == 1 and pairs[0]["animal"] is a
    assert sorted(int((p["outline"] > 0).sum()) for p in pairs[0]["parts"]) == sorted(int((m > 0).sum()) for m in (young, leopard))


def test_halves_are_two_animals_only_with_two_different_firm_names():
    genus = np.array(["Panthera", "Aepyceros", "Panthera"])
    sure = lambda i, p=0.95: np.where(np.arange(3) == i, p, (1 - p) / 2)
    assert scene.two_species(sure(0), sure(1), genus)
    assert not scene.two_species(sure(0), sure(0), genus)          # the front and the back of one leopard
    assert not scene.two_species(sure(0), sure(2), genus)          # leopard or tiger: doubt, not two animals
    assert not scene.two_species(sure(0), sure(1, 0.6), genus)     # an unclear half


def test_doubt_between_two_cats_is_still_not_an_antelope():
    genus, family = ["Panthera", "Acinonyx", "Aepyceros", "Gazella"], ["Felidae", "Felidae", "Bovidae", "Bovidae"]
    some_cat, impala, some_antelope = np.array([0.4, 0.58, 0.01, 0.01]), np.array([0, 0, 0.99, 0.01]), np.array([0, 0.02, 0.5, 0.48])
    assert not scene.two_species(some_cat, impala, genus) and scene.two_species(some_cat, impala, genus, family)
    assert not scene.two_species(impala, some_antelope, genus, family)


@pytest.mark.parametrize("second, animals", [(1, 2), (0, 1)])
def test_an_animal_is_replaced_by_its_halves_only_when_they_differ(monkeypatch, second, animals):
    from types import SimpleNamespace

    from echoes.agents.visual import VisualAgent
    from echoes.ml.vision import model

    young, leopard, both = young_before_leopard()
    whole, parts = det(0.1, 0.15, 0.65, 0.7, outline=both), [det(0.35, 0.15, 0.4, 0.7, outline=leopard), det(0.1, 0.45, 0.5, 0.4, outline=young)]
    vm = SimpleNamespace(labels=SimpleNamespace(names=["Panthera pardus", "Aepyceros melampus"], family=["Felidae", "Bovidae"]), T=1.0, tokens=lambda ps: ps,
                         from_tokens=lambda ps: dict(logits=np.array([[9.0, 0.0], [0.0, 9.0] if second else [9.0, 0.0]])))
    monkeypatch.setattr(model.VisionModel, "get", classmethod(lambda cls: vm))
    found = dict(animals=[whole], maybes=[det(0.1, 0.5, 0.3, 0.3, score=0.2)], pairs=[dict(animal=whole, parts=parts)])
    VisualAgent._apart(Image.new("RGB", (G, G)), found)
    assert len(found["animals"]) == animals and len(found["maybes"]) == (0 if animals == 2 else 1)


def test_the_back_of_an_animal_is_not_a_second_one_of_its_kind():
    front, back = det(0.5, 0.2, 0.3, 0.5), det(0.25, 0.4, 0.25, 0.3, score=0.3)
    whole = shape(0.25, 0.4, 0.25, 0.3)
    whole[front["outline"] > 0] = 10.0
    picture = TwoAnimals(whole, whole)
    scene._belongs(picture, G, G, [front], [back], [front, back, det(0.24, 0.19, 0.58, 0.53, score=0.4)])
    assert back["of"] is front and scene.part_of(back, [front])
    assert not scene.part_of(back, [])  # named as another species: it stays an animal of its own
    alone = det(0.25, 0.4, 0.25, 0.3, score=0.3)
    scene._belongs(picture, G, G, [front], [alone], [front, alone])  # no box holds the two together
    assert not scene.part_of(alone, [front])


# ---- small birds --------------------------------------------------------------------------------------------------------
def _bird_labels():
    from types import SimpleNamespace

    from echoes.ml.vision import scene as sc

    kind = {1: "bird", 2: "bird", 3: "mammal"}
    return SimpleNamespace(taxa=np.array([1, 2, 3]), commons=["Egret", "Wagtail", "Elephant"], names=["E e", "W w", "L l"]), kind, sc


def _seen(*logits):
    p = np.exp(np.array(logits, float)) / np.exp(np.array(logits, float)).sum()
    order = np.argsort(-p)
    return dict(category=AMBIGUOUS, taxon_id=int(order[0]) + 1, confidence=float(p.max()), logits=np.array(logits, float),
                top=[dict(taxon_id=int(i) + 1) for i in order])


def test_small_birds_seen_together_help_each_other(monkeypatch):
    from echoes.services import video_animals as V

    labels, kind, sc = _bird_labels()
    monkeypatch.setattr(sc, "broad_kind", lambda t: kind.get(int(t)))
    clear, clear2, blurred, other = _seen(9, 1, 0), _seen(8, 0, 0), _seen(1.0, 0.8, 1.1), _seen(0, 6, 0)
    assert V.name_small_birds([clear, clear2, blurred, other], 1.0, labels) == [True] * 4
    assert [d["maybe"]["name"] for d in (clear, clear2, blurred)] == ["Egret"] * 3
    assert "maybe" in other  # a clear view of another bird may differ, but it is never called by a firm name
    assert all(d["category"] == AMBIGUOUS for d in (clear, blurred, other))


def test_a_lone_small_find_counts_only_when_both_models_see_a_bird(monkeypatch):
    from echoes.services import video_animals as V

    labels, kind, sc = _bird_labels()
    monkeypatch.setattr(sc, "broad_kind", lambda t: kind.get(int(t)))
    bird, stone = _seen(2, 1, 0), _seen(0, 0, 2)
    assert V.name_small_birds([bird], 1.0, labels) == [True] and bird["maybe"]["label"] == "Small bird"
    assert V.name_small_birds([stone], 1.0, labels) == [False] and "maybe" not in stone
    assert V.name_small_birds([], 1.0, labels) == []


def test_a_dot_is_not_a_small_bird():
    from echoes.services.video_animals import is_small_bird

    assert is_small_bird(["bird", "bird", "mammal"], [20, 22, 18])
    assert not is_small_bird(["bird"] * 4, [8, 8, 8, 9])   # a stone far away
    assert not is_small_bird(["bird"] * 3, [90, 95, 100])  # large enough for the usual rules
    assert not is_small_bird(["mammal", "mammal", "bird"], [20, 20, 20]) and not is_small_bird([], [20])


def test_small_birds_are_counted_under_their_own_label():
    from echoes.services.video_animals import SMALL_BIRD

    a = [dict(category=AMBIGUOUS, taxon_id=3, bbox=[x, 0.5, 0.02, 0.02], maybe=dict(SMALL_BIRD)) for x in (0.1, 0.4)]
    c = label_regions(a)
    assert [x["label"] for x in a] == ["Small bird 1", "Small bird 2"] and c["unsure"] == 0 and not c["species"]
    assert c["maybe"] == [dict(taxon_id=0, name="Small bird", count=2)] and c["text"] == "Small bird: 2. Total 2 animals"
    assert colours.of(a[0], {3: "#112233"}) == colours.UNSURE and colours.legend(c, {})[0]["name"] == "Small bird"


# ---- no surprises from between other animals ------------------------------------------------------------------------------
def test_a_weak_find_between_others_cannot_bring_in_a_tiger():
    from echoes.agents.orchestrator import by_company, no_surprises

    def say(taxon, cat=KNOWN, p=0.99):
        return dict(category=cat, taxon_id=taxon, confidence=p, top=[dict(taxon_id=taxon, name=f"G{taxon} s", probability=p)], reasons=["r"])

    zebra, tiger, held, zebra2 = say(1), say(2), say(2, UNFAMILIAR), say(1)
    out = by_company(no_surprises([zebra, tiger, held, zebra2], [False, True, False, True]))
    assert [d["category"] for d in out] == [KNOWN, AMBIGUOUS, UNFAMILIAR, KNOWN]  # and it does not vouch for another "tiger"
    # found clearly, or standing free, it keeps its name
    assert no_surprises([say(1), say(2)], [False, False])[1]["category"] == KNOWN


def test_crowded_means_that_neighbours_reach_into_its_space():
    d = det(0.4, 0.4, 0.2, 0.2)
    assert scene.crowded(d, [d, det(0.55, 0.35, 0.3, 0.3)])
    assert not scene.crowded(d, [d, det(0.8, 0.1, 0.1, 0.1)]) and not scene.crowded(d, [d])


# ---- empty pictures -----------------------------------------------------------------------------------------------------
def test_a_stick_that_looks_like_a_bird_only_when_enlarged_is_a_maybe():
    stick = dict(det(0.4, 0.4, 0.05, 0.06, score=0.6, kind="bird"), source="zoom")
    assert scene._only_enlarged(stick, [], [], 0.5)
    assert scene._only_enlarged(stick, [det(0.4, 0.4, 0.05, 0.06, score=0.14)], [det(0.4, 0.4, 0.05, 0.06, score=0.3)], 0.5)
    assert not scene._only_enlarged(stick, [det(0.4, 0.4, 0.05, 0.06, score=0.34)], [], 0.5)   # faint in the whole picture
    assert not scene._only_enlarged(stick, [], [det(0.38, 0.38, 0.1, 0.1, score=0.6)], 0.5)    # MegaDetector sees it too
    assert not scene._only_enlarged(dict(stick, bbox=[0.4, 0.4, 0.02, 0.03]), [], [], 0.5)     # too small to be seen unenlarged
    assert not scene._only_enlarged(dict(stick, source="d-fine"), [], [], 0.5)


# ---- an animal that shows itself well only now and then --------------------------------------------------------------------
def test_two_clear_moments_name_an_animal_only_beside_its_own_kind():
    from echoes.services.video_animals import _good_moments

    say = lambda cat, taxon, p=0.99: dict(category=cat, taxon_id=taxon, confidence=p)
    ostrich, bear, springbok = say(KNOWN, 20), say(UNFAMILIAR, 9), say(KNOWN, 7)
    assert _good_moments([bear, say(UNFAMILIAR, 20), say(UNFAMILIAR, 20)], {20}) == [1, 2]             # held back, but sure
    assert _good_moments([bear, say(UNFAMILIAR, 20, 0.7), say(UNFAMILIAR, 20, 0.7)], {20}) == []
    assert _good_moments([bear, ostrich, bear, bear, ostrich], {20, 7}) == [1, 4]
    assert _good_moments([bear, ostrich, bear], {20}) == []                   # once is not enough
    assert _good_moments([ostrich, springbok, ostrich], {20, 7}) == []        # two animals in one track
    assert _good_moments([ostrich, bear, ostrich], {7}) == []                 # no ostrich was firmly named in this video



# ---- one animal behind another: a name may not be borrowed from the neighbour ----------------------------------------------------
def _blob(x0, x1, y0=20, y1=50, n=80):
    a = np.full((n, n), -1.0, np.float32)
    a[y0:y1, x0:x1] = 1
    return a


def _worn(outline, coat, score, **more):
    return dict(outline=outline, bbox=scene._around(outline, None), coat=np.array(coat, float), score=score, group="animal", **more)


def test_the_coat_is_measured_inside_the_outline_and_not_on_the_neighbour():
    from PIL import Image
    from echoes.services.follow import coats, other_coat

    def pair(light):
        a = np.full((80, 80, 3), 120 + light, np.uint8)
        a[20:50, 10:40], a[20:50, 30:60] = 30 + light, (180 + light, 120 + light, 70 + light)
        two = [dict(outline=_blob(10, 40)), dict(outline=_blob(30, 60)), dict(outline=None)]
        coats(Image.fromarray(a), two)
        return two

    (bird, buck, none), (bird2, buck2, _) = pair(0), pair(30)
    assert other_coat(bird["coat"], buck["coat"]) and "coat" not in none
    assert not other_coat(bird["coat"], bird2["coat"]) and not other_coat(buck["coat"], buck2["coat"])  # only the light changed
    assert not other_coat(None, buck["coat"])


def test_a_black_animal_does_not_get_the_name_of_the_brown_one_it_touches():
    from echoes.services.follow import borrowed

    buck, bird = _worn(_blob(30, 60), (0, 5, 15), 0.7), _worn(_blob(5, 32), (-70, 0, 0), 0.4)
    far = _worn(_blob(66, 78, 60, 75), (-70, 0, 0), 0.4)
    assert borrowed([buck, bird], [7, 7]) == {1}
    assert borrowed([buck, bird], [7, 20]) == set() and borrowed([buck, bird], [7, None]) == set()  # another name, or none
    assert borrowed([buck, far], [7, 7]) == set()                                                   # it stands by itself
    like = _worn(_blob(5, 32), (-10, 5, 14), 0.4)
    assert borrowed([buck, like], [7, 7]) == set()                                                  # the same coat
    herd = [(7, _worn(_blob(1, 9), (-65, 0, 0), 0.8)) for _ in range(3)] + [(7, buck)] * 10
    assert borrowed([buck, bird], [7, 7], herd) == set()  # others of this species are as dark here (in the shade)


def test_a_track_that_jumps_to_the_animal_behind_is_taken_apart():
    from echoes.services.video_animals import _own_coat

    brown, black = np.array([0.0, 5, 15]), np.array([-70.0, 0, 0])
    coat = {0: brown, 1: brown, 2: black, 3: brown, 4: black, 5: brown, 6: None}
    probs = lambda p: np.array([0.95, 0.05]) if p[0] != 2 else np.array([0.3, 0.3])
    chains, views = [[(i, 0) for i in range(7)]], [[(0, 0), (2, 0), (3, 0), (5, 0)]]
    apart = _own_coat(chains, views, probs, lambda p: coat[p[0]])
    assert apart == [[(2, 0), (4, 0)]]
    assert [i for i, _ in chains[0]] == [0, 1, 3, 5, 6] and views[0] == [(0, 0), (3, 0), (5, 0)]


def test_what_the_animal_in_front_fills_is_taken_out_of_a_weak_find_behind_it():
    front, both = _worn(_blob(30, 55), (0, 0, 0), 0.7), _worn(_blob(8, 56), (0, 0, 0), 0.3)
    scene._take_out([front], [both])
    assert not (both["outline"] > 0)[:, 30:55].any() and (both["outline"] > 0)[20:50, 8:30].all()
    assert both["of"] is front and both["bbox"][0] + both["bbox"][2] < 0.4   # if it gets the same name it is a part of it
    rim = _worn(_blob(29, 57), (0, 0, 0), 0.3)
    before = rim["outline"].copy()
    scene._take_out([front], [rim])
    assert (rim["outline"] == before).all() and "of" not in rim              # nothing but the other one's rim is left


def test_what_shows_past_the_animal_in_front_is_no_second_animal():
    """An impala stands before a leopard: the haunch on its far side comes as a weak find that touches the leopard nowhere."""
    leopard = _worn(_blob(38, 78, 15, 62), (0, 0, 0), 0.5) | dict(bbox=[0.47, 0.18, 0.5, 0.6])
    impala = _worn(_blob(8, 60, 30, 50), (0, 0, 0), 0.5) | dict(bbox=[0.08, 0.36, 0.7, 0.36])
    leopard["outline"] = np.where(impala["outline"] > 0, -5, leopard["outline"]).astype(np.float32)
    haunch = _worn(_blob(16, 30, 50, 60), (0, 0, 0), 0.15) | dict(bbox=[0.19, 0.5, 0.2, 0.2])
    assert not scene.part_of(haunch, [leopard])
    assert scene.part_of(haunch, [leopard], [impala])
    away = _worn(_blob(1, 7, 50, 60), (0, 0, 0), 0.15) | dict(bbox=[0.0, 0.62, 0.08, 0.12])
    assert not scene.part_of(away, [leopard], [impala])  # beside the animal in front, not behind it
    beside = dict(leopard, outline=_blob(62, 78, 15, 62), bbox=[0.79, 0.18, 0.2, 0.6])
    assert not scene.part_of(haunch, [beside], [impala])  # the one in front hides nothing of this one
    elephant = _worn(_blob(10, 70, 10, 60), (0, 0, 0), 0.9)
    egrets = [_worn(_blob(x, x + 5, 53, 58), (0, 0, 0), 0.2) for x in (20, 50)]
    assert not scene.part_of(egrets[0], [egrets[1]], [elephant])  # two birds at the feet of an elephant are two birds


def test_a_piece_in_the_wrong_track_goes_back_to_its_animal():
    """Its track is named after the impala, but the piece itself looks like the leopard it was found on."""
    from echoes.services import video_animals as V

    leopard, impala = dict(score=0.7), dict(score=0.8)
    piece = dict(weak=True, of=leopard)
    here = [(leopard, 11), (impala, 22)]
    assert V._owner(piece, 22, here) == 11
    assert V._owner(piece, 11, here) is None  # the same name: part_of settles it
    assert V._owner(dict(weak=False, of=leopard), 22, here) is None and V._owner(dict(weak=True), 22, here) is None
    assert V._owner(piece, 22, [(impala, 22)]) is None  # its animal is not counted here: keep what there is


def test_an_animal_that_walks_in_as_the_video_ends_is_counted():
    from echoes.services import video_animals as V

    clear, other = dict(weak=False, outline=_blob(10, 30)), dict(weak=False, outline=_blob(50, 70))
    assert V._no_second_chance([(9, 0)], 10, clear, [other])
    assert not V._no_second_chance([(8, 0)], 10, clear, [other])   # it could have been seen again
    assert not V._no_second_chance([(9, 0)], 10, dict(clear, weak=True), [other])
    assert not V._no_second_chance([(9, 0)], 10, clear, [dict(other, outline=_blob(5, 40))])  # a part of an animal that is counted


def test_a_piece_gives_its_colour_back_to_its_animal():
    front, back = det(0.5, 0.2, 0.3, 0.5, outline=_blob(40, 64, 16, 56)), det(0.25, 0.4, 0.3, 0.3, 0.2, outline=_blob(20, 42, 32, 56))
    whole = scene.joined(front, [back])
    assert ((whole["outline"] > 0) == ((front["outline"] > 0) | (back["outline"] > 0))).all()
    assert np.allclose(whole["bbox"], [0.25, 0.2, 0.55, 0.5]) and whole["score"] == front["score"]
    assert scene.joined(front, []) is front


def test_a_few_animals_seen_once_a_second_are_all_looked_at():
    """Two animals that change sides swap tracks between two pictures. Samples of one second come out 0.97 to 0.99 s apart."""
    from echoes.services import video_animals as V

    assert V._looks(0.985, [66, 62], 66) == 66
    assert V._looks(0.5, [24, 24], 24) == V.VIEWS          # close together: they are followed safely
    assert V._looks(0.985, [25] * 43, 25) == 3             # a herd: a few clear views of each


def test_a_track_that_often_jumps_to_its_neighbour_gives_all_those_views_back():
    """A leopard's track that is on the impala in some pictures, also where only the legs show and no name is sure."""
    from echoes.services import video_animals as va

    genus = np.array(["Panthera", "Aepyceros", "Equus"])
    leopard, fawn, legs = np.array([.99, .005, .005]), np.array([.01, .98, .01]), np.array([.01, .45, .54])
    mine = [leopard, leopard, fawn, legs, leopard, leopard, leopard, legs, leopard]
    truth = {(i, 0): p for i, p in enumerate(mine)} | {(i, 1): leopard for i in (2, 3)}  # the leopard itself, found beside it
    chains = [[(i, 0) for i in range(9)], [(2, 1), (3, 1)]]
    out, views = va._unswap(chains, chains, lambda points: None, truth.__getitem__, genus)
    assert sorted(out) == [[(0, 0), (1, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0)], [(2, 0), (3, 0)], [(2, 1), (3, 1)]]
    # picture 7: no leopard beside it, so it may be the leopard itself in an unclear moment
    assert views == out
    calm = {**truth, (2, 0): leopard}  # a track that never clearly showed another species keeps its unclear moments
    out, _ = va._unswap(chains, chains, lambda points: None, calm.__getitem__, genus)
    assert sorted(out) == sorted(chains)


def test_the_lower_half_under_the_animal_in_front_is_no_second_animal():
    leopard = _worn(_blob(30, 48, 18, 36), (0, 0, 0), 0.5) | dict(bbox=[0.38, 0.22, 0.22, 0.56])
    impala = _worn(_blob(27, 45, 36, 51), (0, 0, 0), 0.7) | dict(bbox=[0.34, 0.34, 0.22, 0.30])
    below = _worn(_blob(30, 44, 51, 62), (0, 0, 0), 0.3) | dict(bbox=[0.38, 0.53, 0.17, 0.25])
    assert scene.part_of(below, [leopard], [impala])
