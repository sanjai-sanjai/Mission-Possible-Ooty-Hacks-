"""What the cleaned-up screens promise: no key, no "already analysed", honest groups, animals of this region first."""
import json
import os
import re
import uuid
from pathlib import Path

import pytest

from conftest import RESEARCHER

WEB = Path(__file__).resolve().parents[1] / "apps" / "frontend"


def test_screens_never_ask_for_a_key_or_mention_an_earlier_analysis():
    index = (WEB / "index.html").read_text("utf8")
    pages = {p.name: p.read_text("utf8") for p in sorted((WEB / "js").glob("*.js"))} | {"index.html": index}
    for name, text in pages.items():
        found = re.search(r"api[ _-]?key|(researcher|admin) (key|access)|already (been )?analy[sz]ed|analy[sz]ed before", text, re.I)
        assert not found, f"{name}: {found.group(0)}"
    loaded = set(re.findall(r'src="/?(?:static/)?(?:js/)([\w-]+\.js)', index))
    assert loaded == set(p.name for p in (WEB / "js").glob("*.js")), "every script is used, and none is missing"


def test_a_group_counts_and_shows_only_records_that_are_still_unfamiliar(client):
    from echoes import db
    from echoes.ml.decision import KNOWN, UNFAMILIAR

    db.init_db()
    cid, ids = f"I-{uuid.uuid4().hex[:6]}", [f"obs-{uuid.uuid4().hex[:16]}" for _ in range(3)]
    with db.session() as s:
        s.add(db.Cluster(id=cid, modality="image", version="test", size=3))
        s.flush()
        for n, oid in enumerate(ids):
            s.add(db.Observation(id=oid, origin="upload", status="completed", has_image=True, decision=KNOWN if n == 2 else UNFAMILIAR, cluster_id=None if n == 2 else cid))
        s.flush()
        for n, oid in enumerate(ids):
            s.add(db.ClusterMember(cluster_id=cid, observation_id=oid, modality="image", probability=0.9 - n / 10))
            for k in range(2):  # two pictures of the same record
                s.add(db.MediaFile(observation_id=oid, kind="image", path=f"{oid}-{k}.jpg", derived=dict(display="x.jpg")))
    group = next(c for c in client.get("/api/clusters", headers=RESEARCHER).json()["clusters"] if c["id"] == cid)
    assert group["still"] == 2, "the third record got a name later, so it has left the group"
    assert len(group["samples"]) == 2, "one picture of each record"


def test_animals_of_this_region_come_first():
    from echoes.services import species_info

    animals = species_info.load()["species"]
    away = [a["away"] for a in animals]
    assert away == sorted(away), "animals from elsewhere are at the end"
    assert any(away) and not away[0]


def test_history_gives_the_whole_list_at_once_but_not_more_than_asked(client):
    assert client.get("/api/history?size=1000", headers=RESEARCHER).status_code == 200
    assert client.get("/api/history?size=1001", headers=RESEARCHER).status_code == 422


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_windows_is_asked_not_to_slow_the_analysis_down():
    from echoes.services.power import full_speed

    assert full_speed() is True


def test_ghost_reasons_are_shown_in_everyday_words():
    """The screens turn every kind of reason into plain words; this keeps the two sides in step."""
    from echoes.ghost import calls

    js, py = (WEB / "js" / "pages-ghost.js").read_text("utf8"), Path(calls.__file__).read_text("utf8")
    for words in ("Most likely story", "in W0-W1", "in W2-W3", "usable late visit", "on F2 firmware", "late on F2"):
        assert words in py, f"calls.py no longer writes {words!r}: update GL.plain in pages-ghost.js"
    assert "GL.plain(a.reason)" in (WEB / "js" / "ghost-try.js").read_text("utf8") and "plain(reason)" in js
    assert json.dumps("Most likely never there")[1:-1].split(" ")[0] in js


def test_a_browser_never_mixes_old_saved_files_with_a_new_page(client, tmp_path):
    page = client.get("/")
    links = re.findall(r'(?:src|href)="((?:js|css|vendor)/[^"]+)"', page.text)
    assert page.headers["cache-control"] == "no-cache" and len(links) > 25
    for link in links:
        assert re.fullmatch(r"[^?]+\?v=[0-9a-f]+", link), f"{link} has no version"
    script = client.get("/" + next(x for x in links if x.startswith("js/app.js")))
    assert script.status_code == 200 and script.headers["cache-control"] == "no-cache"
    same = client.get("/js/app.js", headers={"If-None-Match": script.headers["etag"]})
    assert same.status_code == 304 and same.headers["cache-control"] == "no-cache", "an unchanged file is not sent again"

    from echoes.api.web import versioned

    (tmp_path / "js").mkdir()
    f = tmp_path / "js" / "a.js"
    f.write_text("1")
    os.utime(f, (1, 1))
    old = versioned('<script src="js/a.js">', tmp_path)
    os.utime(f, (2, 2))
    assert versioned('<script src="js/a.js">', tmp_path) != old, "a changed file gets a new address"
