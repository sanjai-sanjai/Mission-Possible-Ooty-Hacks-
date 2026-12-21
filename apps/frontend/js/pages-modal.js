/* Pages 3-5: Acoustic analysis, Visual analysis, Multimodal reasoning. */
"use strict";

function splitPicker(root, modality, render, hint) {
  const left = h("div"), right = h("div");
  root.append(h("div", { class: "grid", style: { gridTemplateColumns: "minmax(320px, 0.9fr) 1.4fr" } }, card("Observations", left), right));
  right.append(empty("Pick an observation on the left."));
  obsBrowser(left, { modality, size: 15 }, { onPick: o => section(right, () => render(o.id)), emptyHint: hint });
}

PAGES.acoustic = {
  title: "Acoustic analysis", async render(root) {
    root.append(h("h1", {}, "Acoustic analysis"), h("p", { class: "lede" },
      "Recordings are cut into 5-second Perch 2 windows. Each window gets a biological-activity probability, environmental sound classes (rain/wind/water, human, machinery, domestic animals) and multi-label species scores, so overlapping callers are reported separately. Events are consecutive windows with the same decision."));
    const reportBox = h("div");
    root.append(reportBox);
    section(reportBox, async () => {
      const r = await API.get("/api/reports/training/audio.json").catch(() => null);
      if (!r) return empty("Acoustic models not trained yet.", "Run <code>make train-audio</code>.");
      const sp = r.species || {}, act = r.activity || {}, env = r.env || {};
      return h("div", { class: "grid g4" }, tile("Species top-1 (test)", fmt.p(sp.top1, 1), `${fmt.n(sp.n)} test recordings`),
        tile("Species macro-F1 (test)", fmt.f(sp.macro_f1, 3), "recording level, MIL pooling"),
        tile("Biological activity AUROC", fmt.f(act.test_auroc, 3), "bird/frog/insect/mammal vs noise clips"),
        tile("Environmental sound groups", fmt.p(env.esc50_test_group_accuracy, 1), `ESC-50 test fold, ${fmt.n(env.esc50_test_clips)} clips`));
    });
    root.append(h("div", { style: { height: "14px" } }));
    splitPicker(root, "audio", async id => {
      const d = await API.get(`/api/observations/${encodeURIComponent(id)}`);
      const m = d.media.find(x => x.kind === "audio");
      if (!m) return empty("This observation has no audio.");
      const p = d.predictions.find(x => x.modality === "audio");
      return [h("div", { class: "row", style: { marginBottom: "10px" } }, h("h2", { style: { margin: 0 } }, obsLink(id)), cat(d.observation.decision)),
        audioCard(m, d.events, d.explanations), h("div", { style: { height: "12px" } }), p ? predictionCard(p) : empty("No audio prediction stored.")];
    }, "Submit a recording in the Multimodal lab.");
  },
};

PAGES.visual = {
  title: "Visual analysis", async render(root) {
    root.append(h("h1", {}, "Visual analysis"), h("p", { class: "lede" },
      "Photos and camera-trap frames are quality-checked (blur, exposure, infrared), searched for animals, people and vehicles, and every animal crop is recognised on its own, so several animals in one frame get separate answers. People are blurred before anything is displayed."));
    const rb = h("div"); root.append(rb);
    section(rb, async () => {
      const [v, ct] = await Promise.all([API.get("/api/reports/training/vision.json").catch(() => null), API.get("/api/reports/training/camera_traps.json").catch(() => null)]);
      if (!v) return empty("Vision model not trained yet.", "Run <code>make train-vision</code>.");
      const c = v.champion || {};
      const t = [tile("Species top-1 (test)", fmt.p(c.test && c.test.top1, 1), `${c.kind || ""} · ${fmt.n(c.test && c.test.n)} test photos`),
        tile("Species macro-F1 (test)", fmt.f(c.test && c.test.macro_f1, 3), "balanced over species"),
        tile("Zero-shot BioCLIP baseline", fmt.p(v.zero_shot_test && v.zero_shot_test.top1, 1), "top-1, no training")];
      if (ct) t.push(tile("Camera-trap animal detection AP50", fmt.f(ct.detector.test_all.ap50, 3), `night/IR ${fmt.f(ct.detector.test_night_infrared.ap50, 3)} · test locations`));
      return h("div", { class: "grid g4" }, t);
    });
    root.append(h("div", { style: { height: "14px" } }));
    splitPicker(root, "image", async id => {
      const d = await API.get(`/api/observations/${encodeURIComponent(id)}`);
      const ims = d.media.filter(x => x.kind === "image");
      if (!ims.length) return empty("This observation has no image.");
      const p = d.predictions.find(x => x.modality === "image");
      return [h("div", { class: "row", style: { marginBottom: "10px" } }, h("h2", { style: { margin: 0 } }, obsLink(id)), cat(d.observation.decision)),
        ...ims.map(m => m.display ? imageCard(m, d.detections, d.explanations) : empty("Image not processed.")), h("div", { style: { height: "12px" } }),
        p ? predictionCard(p) : empty("No image prediction stored.")];
    }, "Submit a photo in the Multimodal lab.");
  },
};

PAGES.reasoning = {
  title: "Multimodal reasoning", async render(root) {
    root.append(h("h1", {}, "Multimodal reasoning"), h("p", { class: "lede" },
      "How image, sound and habitat evidence are combined. Each modality only gives evidence about the species it was trained on; weights come from calibrated confidence and measured quality; confident disagreement is reported as a conflict (possibly two animals), never averaged away."));
    const rep = h("div"); root.append(rep);
    section(rep, async () => {
      const f = await API.get("/api/reports/training/fusion.json").catch(() => null);
      if (!f) return empty("Fusion not trained yet.", "Run <code>make train-fusion</code>.");
      const parts = [];
      const res = (f.same_event_test || {}).results || {};
      const combos = Object.keys(res);
      if (combos.length) {
        const methods = [...new Set(combos.flatMap(c => Object.keys(res[c])))];
        const z = combos.map(c => methods.map(m => res[c][m] ?? null));
        parts.push(card(`Same-event test pairs: top-1 accuracy (n = ${fmt.n(f.same_event_test.n)})`, h("div", { class: "stack" },
          heat(z, methods.map(m => m.replace(/_/g, " ")), combos, { xlab: "method", ylab: "evidence", height: 120 + 34 * combos.length }),
          h("div", { class: "faint" }, f.selection_note || ""))));
      }
      const single = f.single_modality_test || {};
      if (Object.keys(single).length) {
        const rows = Object.entries(single).map(([k, v]) => ({ k, n: v.n, rf: (v.results || {}).reliability_fusion }));
        parts.push(card("Single modality and with ecology (all test observations)", table([{ label: "Setting", render: r => r.k.replace(/_/g, " ") },
          { label: "n", render: r => fmt.n(r.n), num: true }, { label: "Top-1 (reliability fusion)", render: r => fmt.p(r.rf, 1), num: true }], rows)));
      }
      if (f.same_event_conflicts) parts.push(card("Same-event conflicts on test pairs", kv(Object.fromEntries(Object.entries(f.same_event_conflicts).map(([k, v]) => [k.replace(/_/g, " "), typeof v === "object" ? JSON.stringify(v) : v])))));
      if (f.ecology_only_candidates) parts.push(card("Ecology-only suggestions", kv({ "Observations": f.ecology_only_candidates.n,
        "True species in top-5 habitat candidates": fmt.p(f.ecology_only_candidates.true_species_in_top5, 1),
        "Meaning": "habitat suggestions without any image or sound; never reported as detections" })));
      return h("div", { class: "grid g2" }, parts);
    });
    root.append(h("div", { style: { height: "14px" } }));
    splitPicker(root, "both", async id => {
      const d = await API.get(`/api/observations/${encodeURIComponent(id)}`);
      const s = d.summary || {};
      const preds = d.predictions.filter(p => p.modality === "image" || p.modality === "audio");
      return [h("div", { class: "row", style: { marginBottom: "10px" } }, h("h2", { style: { margin: 0 } }, obsLink(id)), cat(d.observation.decision)),
        h("div", { class: "grid g2" }, preds.map(predictionCard)), h("div", { style: { height: "12px" } }),
        fusionCard(s.fused), h("div", { style: { height: "12px" } }), ecologyCard(s.ecology, d.observation.taxon_id)];
    }, "Same-event photo + sound observations appear here.");
  },
};
