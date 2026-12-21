"""Human-readable view of the training and evaluation data (`python -m echoes dataset-report`).

Writes, under reports/datasets in the store:
  training_data.csv    one row per photo or sound used anywhere (train / val / test / unknown / cross-region), with the
                       species, split, file on disk, licence, the photographer's or recordist's credit and the source
                       page; ESC-50 clips and Caltech Camera Traps frames are listed too. No coordinates are written.
  species_summary.csv  per species: role, photos and sounds in each split, licences.
  gallery.html         a static page (open it from disk) showing real training and test photos per species with
                       their credits, and sound players; species held out as "unknown" are shown separately and
                       marked as never trained on.
The embeddings under embeddings/ are numbers computed from these files; this report is how to inspect the files
themselves. A copy of species_summary.csv is written to docs/ in the repository.
"""
from __future__ import annotations

import csv
import html
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from ..config import RAW, REPO, REPORTS, SPLITS
from ..utils.logs import log

OUT = REPORTS / "datasets"
ROLE = {"train": "training", "val": "validation (model selection, calibration, thresholds)", "test": "test (final scores)",
        "unknown_val": "held-out unknown species, validation", "unknown_test": "held-out unknown species, test",
        "xregion_test": "cross-region test (known species from outside the Western Ghats)"}
PER_SPECIES_TRAIN, PER_SPECIES_TEST, SOUNDS = 6, 2, 2


def _rel(p: str) -> str:
    return os.path.relpath(p, OUT).replace("\\", "/")


def _rows(df):
    for r in df.itertuples():
        base = dict(dataset="iNaturalist", split=r.split, used_for=ROLE.get(r.split, r.split), taxon_id=int(r.taxon_id),
                    scientific_name=r.scientific_name, common_name=r.common_name, klass=r.klass,
                    observation=r.observation_id, observed_on=str(r.observed_on)[:10] if r.observed_on == r.observed_on else "",
                    source_url=r.source_url, qc_status=r.qc_status)
        if r.has_image and isinstance(r.photo_path, str):
            yield dict(base, media="photo", file=r.photo_path, licence=r.photo_licence or r.licence, credit=r.photo_attribution)
        if r.has_audio and isinstance(r.sound_path, str):
            yield dict(base, media="sound", file=r.sound_path, licence=r.sound_licence or r.licence, credit=r.sound_attribution)


def dataset_report(profile, args):
    import pandas as pd

    from ..ml.data import observations

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    df = observations()
    df = df[df.split.isin(list(ROLE))]
    cols = ["dataset", "split", "used_for", "media", "taxon_id", "scientific_name", "common_name", "klass", "file", "licence",
            "credit", "source_url", "observation", "observed_on", "qc_status"]
    n = Counter()
    with open(OUT / "training_data.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in _rows(df):
            w.writerow(row)
            n[(row["dataset"], row["media"], row["split"])] += 1
        esc = SPLITS / "esc50.csv"
        if esc.exists():
            e = pd.read_csv(esc)
            for r in e.itertuples():
                w.writerow(dict(dataset="ESC-50", split=r.split, used_for=f"environmental sound ({r.group}: {r.category})",
                                media="sound", file=str(RAW / "esc50" / "audio" / r.id), licence="CC BY-NC 3.0",
                                credit="ESC-50 (Piczak 2015), Freesound contributors", source_url="https://github.com/karoldvl/ESC-50",
                                observation=r.id, qc_status="ok"))
                n[("ESC-50", "sound", r.split)] += 1
        cct = RAW / "cct" / "selection.json"
        if cct.exists():
            from .camtrap import location_split

            sel = json.loads(cct.read_text(encoding="utf8"))
            part = location_split([r["location"] for r in sel])
            for r in sel:
                cats = sorted({a["category"] for a in r["annotations"]})
                w.writerow(dict(dataset="Caltech Camera Traps", split=part[r["location"]],
                                used_for="empty-frame and animal-detection behaviour (" + ", ".join(cats) + ")", media="photo",
                                file=r["file"], licence="CDLA-Permissive-1.0", credit="Caltech Camera Traps (Beery et al. 2018)",
                                source_url="https://lila.science/datasets/caltech-camera-traps", observation=r["id"],
                                observed_on=str(r.get("date", ""))[:10], qc_status="ok"))
                n[("Caltech Camera Traps", "photo", part[r["location"]])] += 1
    # per-species summary
    summ = []
    for (tid, name, common, klass), g in df.groupby(["taxon_id", "scientific_name", "common_name", "klass"], dropna=False):
        row = dict(taxon_id=int(tid), scientific_name=name, common_name=common, klass=klass,
                   role="held-out unknown (never trained on)" if set(g.split) <= {"unknown_val", "unknown_test"} else "known")
        for sp in ROLE:
            row[f"photos_{sp}"] = int((g.has_image & (g.split == sp)).sum())
            row[f"sounds_{sp}"] = int((g.has_audio & (g.split == sp)).sum())
        row["licences"] = "; ".join(f"{k} {v}" for k, v in Counter(g.licence.fillna("unknown")).most_common())
        summ.append(row)
    summ.sort(key=lambda r: (r["role"] != "known", r["klass"] or "", r["common_name"] or r["scientific_name"]))
    for path in (OUT / "species_summary.csv", REPO / "docs" / "species_summary.csv"):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
            w.writeheader()
            w.writerows(summ)
    _gallery(df, summ, n)
    log(f"dataset report: {sum(n.values())} media rows, {len(summ)} species, written to {OUT} in {time.time() - t0:.0f} s")
    return True


def _gallery(df, summ, n):
    e = html.escape
    by = defaultdict(list)
    for r in df[df.qc_status == "ok"].itertuples():
        by[int(r.taxon_id)].append(r)
    cards, toc = [], defaultdict(list)
    for s in summ:
        rs = by.get(s["taxon_id"], [])
        known = s["role"] == "known"
        pick_tr = [r for r in rs if r.has_image and r.split == "train"][:PER_SPECIES_TRAIN]
        pick_te = [r for r in rs if r.has_image and r.split in ("test", "unknown_test", "unknown_val")][:PER_SPECIES_TEST if known else PER_SPECIES_TRAIN]
        snd = [r for r in rs if r.has_audio and isinstance(r.sound_path, str)][:SOUNDS]
        figs = []
        for r, tag in [(r, "training") for r in pick_tr] + [(r, "test" if known else "held out") for r in pick_te]:
            figs.append(f'<figure><a href="{e(_rel(r.photo_path))}" target="_blank"><img loading="lazy" src="{e(_rel(r.photo_path))}" '
                        f'alt="{e(s["common_name"] or s["scientific_name"])}"></a><figcaption><b class="{tag.replace(" ", "-")}">{tag}</b> '
                        f'{e(str(r.photo_attribution or ""))} · <a href="{e(r.source_url)}" target="_blank">source</a></figcaption></figure>')
        sounds = "".join(f'<div class="snd"><audio controls preload="none" src="{e(_rel(r.sound_path))}"></audio>'
                         f'<span>{e(ROLE.get(r.split, r.split).split(" (")[0])} · {e(str(r.sound_attribution or ""))} · '
                         f'<a href="{e(r.source_url)}" target="_blank">source</a></span></div>' for r in snd)
        sid = f"t{s['taxon_id']}"
        counts = (f'{s["photos_train"]} training / {s["photos_val"]} validation / {s["photos_test"]} test photos; '
                  f'{s["sounds_train"]} / {s["sounds_val"]} / {s["sounds_test"]} sounds') if known else \
                 (f'{s["photos_unknown_val"] + s["photos_unknown_test"]} photos, {s["sounds_unknown_val"] + s["sounds_unknown_test"]} sounds, '
                  'all held out: no model ever trained on this species')
        cards.append(f'<section id="{sid}" data-name="{e((s["common_name"] or "") + " " + s["scientific_name"]).lower()}">'
                     f'<h2>{e(s["common_name"] or s["scientific_name"])} <i>{e(s["scientific_name"])}</i></h2>'
                     f'<p class="meta">{e(s["klass"] or "")} · {counts} · licences: {e(s["licences"])}</p>'
                     f'<div class="figs">{"".join(figs)}</div>{sounds}</section>')
        toc["Known species (recognised by the models)" if known else "Held-out unknown species (never trained on)"].append(
            f'<a href="#{sid}">{e(s["common_name"] or s["scientific_name"])}</a>')
    tot = Counter()
    for (ds, media, split), v in n.items():
        tot[(ds, media)] += v
    totals = " · ".join(f"{ds} {media}s: {v:,}" for (ds, media), v in sorted(tot.items()))
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ECHOES training and test data</title><style>
:root{{--bg:#171c19;--s:#1d2420;--l:#2c3530;--ink:#efefef;--ink2:#a7b0aa;--acc:#66c08a}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}
header{{padding:28px 32px 10px;max-width:1200px}} h1{{margin:0 0 6px;font-size:26px}} p{{color:var(--ink2);max-width:900px}}
nav{{padding:0 32px}} nav h3{{font-size:14px;margin:14px 0 6px;color:var(--ink2)}} nav a{{color:var(--ink);margin:0 10px 4px 0;display:inline-block;font-size:13px}}
input{{background:var(--s);border:1px solid var(--l);color:var(--ink);padding:8px 10px;border-radius:8px;width:320px;margin:10px 0}}
main{{padding:10px 32px 60px}} section{{border-top:1px solid var(--l);padding:18px 0}} h2{{font-size:18px;margin:0}} h2 i{{color:var(--ink2);font-weight:400}}
.meta{{font-size:13px;margin:4px 0 10px}} .figs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px}}
figure{{margin:0;background:var(--s);border:1px solid var(--l);border-radius:8px;overflow:hidden}} figure img{{width:100%;height:150px;object-fit:cover;display:block}}
figcaption{{font-size:11.5px;color:var(--ink2);padding:6px 8px}} figcaption b{{color:var(--bg);background:var(--acc);border-radius:4px;padding:0 5px;font-weight:600}}
figcaption b.test{{background:#338ced}} figcaption b.held-out{{background:#d28e05}} a{{color:#9dc8f7}}
.snd{{display:flex;gap:10px;align-items:center;margin-top:8px;font-size:12px;color:var(--ink2)}} audio{{height:32px}}
</style></head><body><header><h1>Training and test data</h1>
<p>Real files the ECHOES models learned from and were tested on, with each photographer's or recordist's credit and licence.
Training photos teach the models; validation photos choose settings; test photos give the final scores and are never trained on.
Species under "held-out unknown species" were kept out of every model, to test whether the system notices something it does not know.
The full list of every file is in <a href="training_data.csv">training_data.csv</a> and per-species counts are in
<a href="species_summary.csv">species_summary.csv</a>. Locations are not shown.</p><p>{e(totals)}</p>
<input id="q" placeholder="Find a species" aria-label="find a species"></header>
<nav>{"".join(f"<h3>{e(k)}</h3>" + " ".join(v) for k, v in toc.items())}</nav><main>{"".join(cards)}</main>
<script>document.getElementById("q").addEventListener("input",e=>{{const q=e.target.value.trim().toLowerCase();
document.querySelectorAll("main section").forEach(s=>{{s.hidden=q&&!s.dataset.name.includes(q)}})}})</script></body></html>"""
    (OUT / "gallery.html").write_text(page, encoding="utf8")
