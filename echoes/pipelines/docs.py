"""Generate docs/MODEL_REGISTRY.md, docs/DATASET_REGISTRY.md and docs/EXPERIMENT_RESULTS.md from the registry, the
acquisition log, the validated inventory and the evaluation reports. Numbers are copied from files written by real
runs; nothing is typed by hand. Missing reports are listed as not run."""
from __future__ import annotations

import json
import time

from ..config import CKPT, DOCS, MANIFESTS, RAW, REPORTS
from ..ml import registry


def _r(rel):
    f = REPORTS / rel
    return json.loads(f.read_text(encoding="utf8")) if f.exists() else None


def _f(v, d=3):
    if v is None:
        return "—"
    if isinstance(v, (int, float)):
        return f"{v:.{d}f}" if isinstance(v, float) else str(v)
    return str(v)


def _p(v, d=1):
    return "—" if v is None else f"{100 * v:.{d}f}%"


def model_registry() -> str:
    reg = registry._read()
    L = ["# Model registry", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `make registry-docs` from "
         "`checkpoints/registry.json` and the model cards. Checkpoints live outside the repository "
         "(`$ECHOES_STORE/checkpoints`) and are verified by SHA-256 when loaded.", ""]
    if not reg:
        return "\n".join(L + ["No models registered yet."])
    L += ["| Model | Champion | Versions | Key metrics (champion) | SHA-256 (first 12) |", "|---|---|---|---|---|"]
    for name, m in sorted(reg.items()):
        ch = m["versions"].get(m["champion"] or "", {})
        met = {}
        for k, v in (ch.get("metrics") or {}).items():  # one level of nesting (e.g. ssl: per modality)
            if isinstance(v, (int, float)):
                met[k] = v
            elif isinstance(v, dict):
                met.update({f"{k} {kk}": vv for kk, vv in v.items() if isinstance(vv, (int, float))})
        keys = list(met)[:4]
        L.append(f"| {name} | `{m['champion']}` | {len(m['versions'])} | " + ", ".join(f"{k} {_f(met[k])}" for k in keys) +
                 f" | `{(ch.get('sha256') or '')[:12]}` |")
    L += ["", "## Promotion history", ""]
    for name, m in sorted(reg.items()):
        for h in m["history"]:
            L.append(f"- **{name}** {h['at']}: {h['previous']} → {h['champion']} ({h['reason']})")
    L += ["", "## Model cards", ""]
    for name, m in sorted(reg.items()):
        f = CKPT / name / str(m["champion"]) / "card.json"
        if f.exists():
            c = json.loads(f.read_text(encoding="utf8"))
            L += [f"### {name} `{m['champion']}`", ""]
            for k in ("task", "method", "selected", "kind", "data", "limitations", "hardware"):
                if c.get(k) is not None:
                    v = c[k]
                    L.append(f"- **{k}**: " + ("; ".join(map(str, v)) if isinstance(v, list) else json.dumps(v) if isinstance(v, dict) else str(v)))
            if c.get("choose") is not None:
                L.append(f"- **better on unknown-validation clustering**: {json.dumps(c['choose'])}")
            if name == "ssl":
                L.append("- **use**: evaluation only. Nothing in the analysis path loads it, and discovery clusters the frozen "
                         "embeddings; results in `reports/training/self_supervised.json`")
            L.append("")
    return "\n".join(L)


def dataset_registry() -> str:
    from .discover import DATASETS, DATASET_STEP

    acq = json.loads((RAW / "acquisition_log.json").read_text(encoding="utf8")) if (RAW / "acquisition_log.json").exists() else {}
    inv = json.loads((MANIFESTS / "raw_inventory.json").read_text(encoding="utf8")) if (MANIFESTS / "raw_inventory.json").exists() else None
    L = ["# Dataset registry", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `make registry-docs` from the acquisition log "
         "and the validated inventory. Raw data is stored outside the repository and is not committed.", "",
         "| Source | Licence | Attribution | Redistribution | Acquisition status |", "|---|---|---|---|---|"]
    for name, url, lic, attr, red in DATASETS:
        st = acq.get(DATASET_STEP.get(name, ""), {}).get("status", "model weights" if "weights" in name or "detector" in name else "—")
        L.append(f"| [{name}]({url}) | {lic} | {attr} | {red} | {st} |")
    L += ["", "## Acquisition log", ""]
    for k, v in acq.items():
        res = v.get("result") if isinstance(v.get("result"), dict) else {}
        short = {kk: vv for kk, vv in res.items() if isinstance(vv, (int, float, str)) and len(str(vv)) < 80}
        L.append(f"- **{k}**: {v['status']} in {v.get('seconds')} s, finished {v.get('finished_at')}. {json.dumps(short)[:400]}"
                 + (f" Error: {v.get('error')}" if v.get("error") else ""))
    L += ["", "## Validated inventory", ""]
    if inv:
        L.append("```json")
        L.append(json.dumps(inv, indent=1)[:6000])
        L.append("```")
    else:
        L.append("Not validated yet (`make data-validate`).")
    sp = MANIFESTS / "splits.json"
    if sp.exists():
        s = json.loads(sp.read_text(encoding="utf8"))
        L += ["", "## Splits", "", "```json", json.dumps({k: v for k, v in s.items() if k != "rows"}, indent=1)[:5000], "```"]
    return "\n".join(L)


def experiment_results() -> str:
    L = ["# Experiment results", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `make registry-docs` from the reports in "
         "`$ECHOES_STORE/reports`. Profile and hardware are recorded inside each report. Model and threshold choices were made "
         "on validation data; the test numbers below were measured afterwards.", ""]
    v = _r("training/vision.json")
    L.append("## Visual species recognition")
    if v:
        c = v["champion"]["test"]
        ext = _r("training/vision_extension.json")
        if ext and ext.get("version") == v["champion"].get("version"):
            L += [f"- Species: {ext['species']} ({ext['species_before']} from the original training plus "
                  f"{ext['species'] - ext['species_before']} added on 2026-12-20 by extending the trained head); "
                  f"photos train/val/test {ext['images']}",
                  f"- Original {v.get('species')}-species training: photos train/val/test {v.get('images')}"]
        else:
            L.append(f"- Species: {v.get('species')}; photos train/val/test {v.get('images')}")
        L += [f"- Zero-shot BioCLIP baseline (original {v.get('species')}-species test set, n = {v['zero_shot_test'].get('n')}): "
              f"top-1 {_p(v['zero_shot_test'].get('top1'))}, macro-F1 {_f(v['zero_shot_test'].get('macro_f1'))}",
              f"- Champion `{v['champion']['kind']}` ({v['champion'].get('probe')}): test top-1 {_p(c['top1'])}, top-5 {_p(c['top5'])}, "
              f"macro-F1 {_f(c['macro_f1'])}, balanced accuracy {_f(c['balanced_accuracy'])} (n = {c['n']})",
              "", "| Head / loss | Val top-1 | Val macro-F1 |", "|---|---|---|"]
        for k, x in (v.get("probes") or {}).items():
            L.append(f"| {k} | {_p(x['val'].get('top1'))} | {_f(x['val'].get('macro_f1'))} |")
        ft = v.get("finetune_last_block")
        if ft:
            best = max((x["val"].get("macro_f1") or 0) for x in (v.get("probes") or {}).values()) if v.get("probes") else None
            L.append(f"\nLast-block fine-tune: validation top-1 {_p(ft['val'].get('top1'))}, macro-F1 {_f(ft['val'].get('macro_f1'))} "
                     f"({round((ft.get('training') or {}).get('history', [{}])[-1].get('seconds', 0) / 60)} min on CPU). "
                     + (f"The best frozen-backbone head scored {_f(best)} on validation, so the frozen head was kept "
                        "(the choice uses validation data only)." if best is not None and best >= (ft['val'].get('macro_f1') or 0)
                        else "It scored higher on validation than every frozen-backbone head."))
    else:
        L.append("Not run.")
    a = _r("training/audio.json")
    L += ["", "## Acoustic recognition"]
    if a:
        L += [f"- Species (recording level, test): top-1 {_p(a['species'].get('top1'))}, macro-F1 {_f(a['species'].get('macro_f1'))} (n = {a['species'].get('n')})",
              f"- Biological activity vs environmental noise: test AUROC {_f(a['activity'].get('test_auroc'))}",
              f"- Environmental sound groups (ESC-50 test fold): accuracy {_p(a['env'].get('esc50_test_group_accuracy'))}; "
              f"per-group AP {json.dumps({k: round(x, 3) for k, x in (a['env'].get('per_group_ap') or {}).items()})}"]
    else:
        L.append("Not run.")
    o = _r("openset/openset.json")
    L += ["", "## Open-set recognition (held-out unknown-test species)"]
    if o:
        for m in ("image", "audio"):
            r = o.get(m) or {}
            if "test_selected" not in r:
                L.append(f"- {m}: {r.get('error', 'not run')}")
                continue
            t = r["test_selected"]
            L.append(f"- {m}: methods {r['policy']['methods']}; AUROC {_f(t['auroc'])}, AUPR {_f(t['aupr'])}, FPR@95TPR {_f(t['fpr95'])}, "
                     f"OSCR {_f(t['oscr'])}, unknown F1 {_f(t['unknown_f1'])}; near-OOD AUROC {_f(r.get('test_near_ood_auroc'))}, "
                     f"far-OOD AUROC {_f(r.get('test_far_ood_auroc'))}")
            fw = r.get("four_way_test") or {}
            if fw:
                L.append(f"  - four-way: coverage {_p(fw.get('coverage'))}, accuracy when decided {_p(fw.get('accuracy_when_decided'))}")
    else:
        L.append("Not run.")
    c = _r("calibration.json")
    L += ["", "## Calibration"]
    if c:
        for m in ("image", "audio"):
            r = c.get(m) or {}
            if "uncalibrated" in r:
                L.append(f"- {m}: ECE {_f(r['uncalibrated']['ece'], 4)} uncalibrated → " +
                         ", ".join(f"{k} {_f(r[k]['ece'], 4)}" for k in ("temperature", "platt", "isotonic") if k in r) +
                         f" (test ECE; lowest: {r['selected']}). The live system uses temperature scaling, fitted on validation; "
                         "Platt and isotonic were compared on the same test split and are not used live")
    else:
        L.append("Not run.")
    e = _r("training/ecology.json")
    L += ["", "## Ecological models"]
    if e:
        L += [f"- {e['fit']['species_models']} species; spatial-block CV AUC mean {_f(e['fit']['mean_spatial_block_auc'])}, "
              f"median {_f(e['fit']['median_spatial_block_auc'])}",
              f"- Independent eBird test: mean AUC {_f((e.get('ebird') or {}).get('mean_auc'))}; genuine records flagged unusual "
              f"{_p((e.get('ebird') or {}).get('valid_records_flagged_unusual_rate'))}",
              f"- Input reliance (AUC with inputs removed): {json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in (e.get('missing_data') or {}).items() if k != 'note'})}"]
    else:
        L.append("Not run.")
    f = _r("training/fusion.json")
    L += ["", "## Multimodal fusion"]
    if f:
        L.append(f"- Same-event test pairs: n = {f['same_event_test']['n']}")
        for combo, r in (f["same_event_test"].get("results") or {}).items():
            L.append(f"  - {combo}: " + ", ".join(f"{k} {_p(x)}" for k, x in r.items()))
        for k, r in (f.get("single_modality_test") or {}).items():
            L.append(f"- {k}: n = {r['n']}, reliability fusion top-1 {_p((r.get('results') or {}).get('reliability_fusion'))}")
        if f.get("ecology_only_candidates"):
            eo = f["ecology_only_candidates"]
            L.append(f"- Ecology only (candidates, not detections): true species in top-5 {_p(eo['true_species_in_top5'])} (chance {_p(eo['chance_top5'])})")
    else:
        L.append("Not run.")
    d = _r("discovery/selection.json")
    L += ["", "## Pattern discovery (unknown-test species, parameters chosen on unknown-validation species)"]
    if d:
        for m in ("image", "audio"):
            r = d.get(m) or {}
            if "test" in r:
                t = r["test"]
                L.append(f"- {m}: {r['selected']['method']} {json.dumps(r['selected']['params'])}; NMI {_f(t['nmi'])}, ARI {_f(t['ari'])}, "
                         f"purity {_f(t['purity'])}, coverage {_p(t['coverage'])}, stability {_f(t.get('mean_stability'))}"
                         + (f", noise rejection {_p(t['noise_rejection'])}" if t.get("noise_rejection") is not None else ""))
    else:
        L.append("Not run.")
    ct = _r("training/camera_traps.json")
    L += ["", "## Camera traps (Caltech Camera Traps, test camera locations)"]
    if ct:
        d, ctn = ct["detector"], ct["detector"].get("counting_test")
        L += [f"- Animal finder: {ct.get('detector_name', 'coco')} (threshold {_f(d['threshold_fitted_on_validation_locations'])}, "
              "fitted on validation camera locations; people and vehicles also use the COCO finder)",
              f"- Animal detection AP@0.5: all {_f(d['test_all']['ap50'])}, day {_f(d['test_day']['ap50'])}, "
              f"night/IR {_f(d['test_night_infrared']['ap50'])}",
              f"- Empty-frame model: test AUROC {_f(ct['activity']['test']['auroc'])}; empty frames flagged as noise "
              f"{_p(ct['activity']['test']['empty_frames_flagged_noise'])}; animal frames kept {_p(ct['activity']['test']['animal_frames_kept'])}"]
        if ctn:
            L.append(f"- Animal counts ({ctn['n']} animal frames): exact {_p(ctn['exact'])}, with 2 or more animals exact "
                     f"{_p(ctn['exact_multi'])} ({ctn['n_multi']} frames), too high {_p(ctn['over'])}, too low {_p(ctn['under'])}, "
                     f"no animal found {_p(ctn['missed_all'])}, mean error {_f(ctn['mean_abs_error'])} animals per frame")
        au = _r("training/cct_empty_label_audit.json")
        if au:
            c = (au.get("corrections") or au)["counts"]  # labels looked at again later
            L.append(f"- Frames the dataset labels empty, checked by eye: {c['animal']} show an animal, {c['unsure']} unclear, "
                     f"{c['empty']} truly empty (`cct_empty_label_audit.json`); the dataset labels are used unchanged above")
    else:
        L.append("Not run.")
    ev = _r("evaluation/evaluation.json")
    L += ["", "## Robustness and uncertainty"]
    if ev:
        ci = ev.get("confidence_intervals") or {}
        for m in ("image", "audio"):
            if m in ci and "top1" in ci[m]:
                L.append(f"- {m} test top-1 {_p(ci[m]['top1'])} (95% CI {_p(ci[m]['top1_ci95'][0])}–{_p(ci[m]['top1_ci95'][1])}), macro-F1 "
                         f"{_f(ci[m]['macro_f1'])} (95% CI {_f(ci[m]['macro_f1_ci95'][0])}–{_f(ci[m]['macro_f1_ci95'][1])}), {ci[m]['observer_groups']} observer groups")
        an = ev.get("audio_noise_robustness") or {}
        if "snrs" in an:
            L.append(f"- Audio, synthetic mixtures of real test recordings with ESC-50 test noise: clean top-1 {_p(an['clean_top1'])}; " +
                     ", ".join(f"{x['snr']} dB {_p(x['top1'])}" for x in an["by_noise"]["all"]) +
                     "; after spectral denoising " + ", ".join(f"{x['snr']} dB {_p(x['top1'])}" for x in an["denoised"]["all"]))
            if an.get("overlap"):
                L.append(f"- Overlapping calls (two species): both in top-2 {_p(an['overlap']['both_species_in_top2'])} of {an['overlap']['pairs']} pairs")
            if an.get("pure_noise_clips"):
                L.append(f"- Pure ESC-50 noise clips flagged non-biological: {_p(an['pure_noise_clips']['flagged_non_biological'])}")
        im = ev.get("image_degradation") or {}
        if "clean_top1" in im:
            L.append(f"- Image degradation (real test photos): clean {_p(im['clean_top1'])}; " +
                     "; ".join(f"{k} " + ", ".join(f"{x['level']}: {_p(x['top1'])} (ambiguous {_p(x['decisions']['AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE'])})" for x in im[k])
                               for k in im if isinstance(im[k], list) and im[k] and isinstance(im[k][0], dict)))
    else:
        L.append("Not run.")
    s = _r("training/self_supervised.json")
    L += ["", "## Self-supervised representations (frozen → self-supervised)"]
    if s:
        names = dict(knn_top1_known_test="k-NN on known test species", few_shot5_unknown_test="5-shot on unknown-test species",
                     unknown_auroc_knn_unknown_test="unknown detection AUROC (k-NN distance)")
        for m in ("vision", "audio"):
            if m in s:
                fr, ss = s[m]["frozen"], s[m]["ssl"]
                parts = [f"{names[k]} {_f(fr[k])} → {_f(ss[k])}" for k in names if k in fr and k in ss]
                cf, cs = fr.get("clustering_unknown_test", {}), ss.get("clustering_unknown_test", {})
                if "nmi" in cf and "nmi" in cs:
                    parts.append(f"unknown-test clustering NMI {_f(cf['nmi'])} → {_f(cs['nmi'])}")
                L.append(f"- {'photos' if m == 'vision' else 'sounds'}: " + "; ".join(parts))
        se = (s.get("crossmodal") or {}).get("same_event", {}).get("held_out")
        if se:
            L.append(f"- image → sound retrieval on {se['n']} held-out same-event pairs: right species first "
                     f"{_p(se['image_to_audio_species_r1'])}, in the top 5 {_p(se['image_to_audio_species_r5'])}")
        L.append("- Discovery clusters the frozen embeddings; the self-supervised ones are measured, not used "
                 f"(better on unknown-validation clustering: {json.dumps(s.get('discovery_representation'))})")
    else:
        L.append("Not run.")
    b = _r("evaluation/benchmark.json")
    L += ["", "## Latency and memory"]
    if b:
        for k, x in b["latency"].items():
            L.append(f"- {k}: median {x['median_ms']:.0f} ms, p95 {x['p95_ms']:.0f} ms (n = {x['n']})")
        L.append(f"- Process memory after loading models: {b['rss_after_models_mb']:.0f} MB; hardware {json.dumps(b.get('hardware'))}")
    else:
        L.append("Not run.")
    return "\n".join(L)


def write_registries(profile, args):
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "MODEL_REGISTRY.md").write_text(model_registry() + "\n", encoding="utf8")
    (DOCS / "DATASET_REGISTRY.md").write_text(dataset_registry() + "\n", encoding="utf8")
    (DOCS / "EXPERIMENT_RESULTS.md").write_text(experiment_results() + "\n", encoding="utf8")
    print(f"wrote {DOCS / 'MODEL_REGISTRY.md'}, DATASET_REGISTRY.md, EXPERIMENT_RESULTS.md")
    return True
