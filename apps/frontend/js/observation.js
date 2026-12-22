/* Observation detail: every panel renders stored outputs of the agents for this observation. */
"use strict";

function topList(top, n = 5) {
  if (!top || !top.length) return empty("No candidates.");
  return h("div", { class: "stack" }, top.slice(0, n).map(t => h("div", {},
    h("div", { class: "row between small" }, h("span", {}, t.common ? `${t.common} ` : "", h("i", { class: "muted" }, t.name || t.taxon_id)),
      h("span", { class: "num" }, fmt.p(t.probability, 1))),
    bar(t.probability))));
}

function predictionCard(p) {
  const ev = p.evidence || {};
  const thr = ev.thresholds || {};
  return card(`${p.modality === "image" ? "Image" : "Audio"} evidence`, h("div", { class: "stack" },
    h("div", { class: "row" }, cat(p.category), h("span", { class: "faint mono" }, p.model_version || "")),
    kv({ "Calibrated confidence": fmt.p(p.confidence, 1), "Novelty (0–1, rank-normalised)": fmt.f(p.novelty, 3),
      "Unknown threshold": fmt.f(thr.t_unknown, 3), "Known-confidence threshold": fmt.f(thr.c_known, 3),
      "Chance correct given quality": p.p_correct == null ? "not estimated" : fmt.p(p.p_correct, 0),
      "Biological activity": ev.biological_activity == null ? "—" : fmt.p(ev.biological_activity, 0) }),
    h("ul", { class: "narration small" }, (p.reasons || []).map(r => h("li", {}, r))),
    h("h3", {}, "Top candidates"), topList(p.top),
    ev.taxonomy ? h("div", { class: "small muted" }, "Hierarchy: ", Object.entries(ev.taxonomy).map(([k, v]) => `${k} ${v.name} (${fmt.p(v.probability)})`).join(" · ")) : null,
    ev.raw_scores ? h("details", {}, h("summary", { class: "faint" }, "Raw novelty scores"), kv(Object.fromEntries(Object.entries(ev.raw_scores).map(([k, v]) => [k, fmt.f(v, 4)])))) : null));
}

function fusionCard(f) {
  if (!f) return card("Multimodal fusion", empty("Fusion not applied", "Needs biological evidence from at least one modality and a registered fusion model."));
  const w = f.weights || {};
  const c = f.conflict || {};
  return card("Multimodal fusion", h("div", { class: "stack" },
    h("div", { class: "row small" }, h("span", { class: "chip" }, `modalities: ${(f.modalities || []).join(" + ")}`),
      (f.missing || []).length ? h("span", { class: "chip warn" }, `missing: ${f.missing.join(", ")}`) : null,
      h("span", { class: "chip" }, f.ecology_used ? "ecological prior used" : "no ecological prior"),
      h("span", { class: "chip" }, f.alignment || "")),
    h("h3", {}, "Contribution of each source (learned reliability weights)"),
    barH(Object.keys(w), Object.values(w), { pct: true, left: 90, height: 60 + 30 * Object.keys(w).length, labelCol: "Source", valueCol: "Share" }),
    h("div", { class: c.conflict ? "note warn" : "note" }, c.conflict ? `Conflict (${c.kind}): ${c.reason}` : (c.reason || "no conflict")),
    h("h3", {}, "Fused candidates"), topList(f.top)));
}

function ecologyCard(e, decisionTaxon) {
  if (!e) return card("Ecological context", empty("Ecology agent did not run."));
  if (!e.available) return card("Ecological context", h("div", { class: "note warn" }, e.reason || "unavailable"));
  const cv = e.covariates || {};
  const pl = (e.plausibility || {})[String(decisionTaxon)] || Object.values(e.plausibility || {})[0];
  const parts = [kv({ "Elevation (m)": fmt.n(cv.elevation), "Habitat zone (derived)": cv.habitat_zone, Season: cv.season,
    "Annual mean temp (°C)": fmt.f(cv.bio1_mean_temp, 1), "Annual precipitation (mm)": fmt.n(cv.bio12_annual_precip),
    "Observed weather": Object.entries(e.observed_weather || {}).filter(([, v]) => v != null).map(([k, v]) => `${k} ${v}`).join(", ") || "not supplied" })];
  if (pl && pl.available) {
    const comps = [["Habitat suitability percentile", pl.habitat_suitability_percentile], ["Geographic percentile", pl.geographic_percentile],
      ["Elevation compatible", pl.elevation_compatible], ["Season ratio (vs effort)", pl.season_ratio == null ? null : Math.min(1, pl.season_ratio)],
      ["Hour ratio (vs effort)", pl.hour_ratio == null ? null : Math.min(1, pl.hour_ratio)]].filter(x => x[1] != null);
    parts.push(h("h3", {}, `Plausibility for ${pl.name || pl.species}`),
      barH(comps.map(c => c[0]), comps.map(c => c[1]), { pct: true, left: 200, labelCol: "Component", valueCol: "Value" }),
      h("div", { class: "small" }, `Overall ${fmt.p(pl.overall)} · nearest documented record ${pl.nearest_record_km ?? "hidden (threatened species)"} km`,
        pl.range_anomaly ? h("span", { class: "chip warn", style: { marginLeft: "8px" } }, "possible range anomaly") : null),
      pl.shap ? h("details", {}, h("summary", { class: "faint" }, "Habitat-model drivers (SHAP)"),
        table([{ label: "Feature", key: "feature" }, { label: "Value", render: r => fmt.f(r.value, 1), num: true }, { label: "Contribution", render: r => fmt.f(r.contribution, 3), num: true }], pl.shap)) : null);
  }
  if ((e.candidates || []).length) parts.push(h("h3", {}, "Habitat-based candidates (not detections)"),
    h("div", { class: "small muted" }, e.candidates.slice(0, 6).map(c => `${c.common || c.name} ${fmt.p(c.suitability_percentile)}`).join(" · ")));
  parts.push(h("div", { class: "faint" }, e.evidence_type || ""));
  return card("Ecological context", h("div", { class: "stack" }, parts));
}

function imageCard(m, dets, expls) {
  const frame = h("div", { class: "media-frame" });
  const img = h("img", { src: m.display, alt: "observation image (people blurred)", loading: "lazy" });
  frame.append(img);
  const mine = dets.filter(d => d.media_id === m.id && d.bbox && d.detector_label !== "whole_frame");
  mine.forEach((d, i) => {
    const [x, y, w, hh] = d.bbox;
    frame.append(h("div", { class: `box ${d.group ? "g-" + d.group : ""}`, style: { left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${hh * 100}%` } },
      h("span", {}, d.label || `${i + 1} ${d.detector_label} ${fmt.p(d.detector_score)}`)));
  });
  const counts = m.counts && m.counts.total ? h("div", { class: "note" }, h("b", {}, "Animals in this picture: "), m.counts.text) : null;
  const q = m.quality || {};
  const heat = dets.find(d => d.media_id === m.id && d.heatmap);
  const ex = expls.find(e => e.modality === "image");
  return card("Image", h("div", { class: "stack" }, frame, counts,
    h("div", { class: "row small" }, h("span", { class: "chip" }, `${m.width || "?"}×${m.height || "?"}`),
      h("span", { class: "chip" }, `blur var ${fmt.n(q.blur_laplacian_var)}`), q.low_light ? h("span", { class: "chip warn" }, "low light") : null,
      q.monochrome ? h("span", { class: "chip" }, "infrared / monochrome") : null,
      m.people ? h("span", { class: "chip" }, `${m.people} person(s) blurred`) : null,
      m.biological_activity != null ? h("span", { class: "chip" }, `animal-present score ${fmt.p(m.biological_activity)} (threshold ${fmt.p(m.bio_threshold)})`) : null),
    mine.length ? table([{ label: "Animal", render: r => r.label || String(mine.indexOf(r) + 1) }, { label: "Detector", render: r => `${r.detector_label} ${fmt.p(r.detector_score)}` },
      { label: "Decision", render: r => cat(r.category) }, { label: "Best match", render: r => r.species && r.species[0] ? `${r.species[0].common || r.species[0].name} ${fmt.p(r.species[0].probability)}` : "—" },
      { label: "Novelty", render: r => fmt.f(r.novelty, 2), num: true }], mine) : h("div", { class: "faint" }, "No animal boxes above the fitted detector threshold; the whole frame was analysed."),
    heat ? h("div", { class: "stack" }, h("h3", {}, "Where the model looked (integrated gradients, model's centre crop)"),
      h("img", { src: heat.heatmap, alt: "relevance heatmap", style: { maxWidth: "360px", borderRadius: "8px" } }),
      ex && ex.data && ex.data.deletion_test ? h("div", { class: ex.faithful ? "note" : "note warn" },
        `Faithfulness check: removing the 10% most relevant patches lowers the class logit by ${fmt.f(ex.data.deletion_test.drop_top10pct, 2)}, ` +
        `random patches by ${fmt.f(ex.data.deletion_test.drop_random10pct, 2)} → ${ex.faithful ? "explanation is informative" : "explanation not better than random; treat with caution"}.`) : null) : null,
    m.exif && Object.keys(m.exif).length ? h("div", { class: "faint" }, "EXIF (GPS removed): ", Object.entries(m.exif).map(([k, v]) => `${k} ${v}`).join(" · ")) : null));
}

function audioCard(m, events, expls) {
  const waveEl = h("div", { class: "wave" });
  const status = h("div", { class: "faint" });
  const body = h("div", { class: "stack" });
  const ctrl = h("div", { class: "row" });
  body.append(waveEl, ctrl, status);
  let ws = null;
  const play = h("button", { class: "btn small", type: "button", onclick: () => ws && ws.playPause() }, "Play / pause");
  const den = m.denoised ? h("button", { class: "btn ghost small", type: "button", onclick: () => load(m.denoised, "denoised copy (listening aid; models read the original)") }, "Denoised") : null;
  const orig = h("button", { class: "btn ghost small", type: "button", onclick: () => load(m.audio, "original recording") }, "Original");
  ctrl.append(play, orig, den || "");
  function load(url, label) {
    if (ws) ws.destroy();
    ws = WaveSurfer.create({ container: waveEl, height: 80, waveColor: "#3e6f9c", progressColor: "#338ced", cursorColor: "#efefef",
      url, fetchParams: API.key() ? { headers: { "X-API-Key": API.key() } } : undefined, normalize: true });
    const regions = ws.registerPlugin(WaveSurfer.Regions.create());
    ws.on("decode", () => {
      status.textContent = `Playing: ${label}. Regions = acoustic events, coloured by decision.`;
      for (const e of events) regions.addRegion({ start: e.start, end: e.end, drag: false, resize: false, color: hexA(CAT_COLOR[e.category] || "#777", 0.22) });
    });
    ws.on("error", err => { status.textContent = String(err).includes("403") ? "Playback restricted: this recording may contain human voices (researcher key needed)." : `Audio could not be loaded: ${err}`; });
  }
  load(m.audio, "original recording");
  if (m.spectrogram) body.append(h("h3", {}, "Log-mel spectrogram (50 Hz–16 kHz)"), h("img", { class: "spectro", src: m.spectrogram, alt: "spectrogram" }));
  const W = m.windows || [];
  if (W.length) {
    const x = W.map(w => (w.start + w.end) / 2);
    const envKeys = Object.keys(W[0].environment || {});
    body.append(h("h3", {}, `Per-window evidence (${W.length} windows, ${m.hop_s}s hop)`),
      lineChart([{ name: "biological activity", x, y: W.map(w => w.activity) }, ...envKeys.map((k, i) => ({ name: `env: ${k}`, x, y: W.map(w => w.environment[k]), color: SERIES[i + 1] }))],
        { xtitle: "time (s)", ytitle: "probability", yrange: [0, 1], height: 260 }));
  }
  if (events.length) body.append(h("h3", {}, "Acoustic events"), table([
    { label: "Start", render: r => fmt.f(r.start, 1), num: true }, { label: "End", render: r => fmt.f(r.end, 1), num: true },
    { label: "Decision", render: r => cat(r.category) }, { label: "Species (window sigmoid ≥ 0.5)", render: r => (r.species || []).slice(0, 3).map(s => `${s.common || s.name} ${fmt.p(s.probability)}`).join(", ") || "—" },
    { label: "Activity", render: r => fmt.p(r.activity), num: true }, { label: "Main env. class", render: r => r.environment ? Object.entries(r.environment).sort((a, b) => b[1] - a[1])[0][0] : "—" }], events));
  const ex = expls.find(e => e.modality === "audio");
  if (ex && ex.data && ex.data.cell_effect) {
    const z = ex.data.cell_effect[0].map((_, f) => ex.data.cell_effect.map(row => row[f]));
    body.append(h("h3", {}, `Time-frequency evidence for the top class (window ${fmt.f(ex.data.window_start, 1)}–${fmt.f(ex.data.window_end, 1)} s)`),
      heat(z, ex.data.cell_effect.map((_, i) => (i * 5 / 16).toFixed(2)), ["0–4 kHz", "4–8 kHz", "8–12 kHz", "12–16 kHz"],
        { diverging: true, xtitle: "time in window (s)", xlab: "t", ylab: "band", height: 220 }),
      h("div", { class: "faint" }, ex.method + ". Positive (blue) cells support the class; the bands are approximate quarters of Perch's mel front end."));
  }
  return card("Audio", body);
}
function hexA(hex, a) { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; }

function tracesCard(tr) {
  if (!tr.length) return card("Agent execution trace", empty("No traces recorded."));
  const max = Math.max(...tr.map(t => t.duration_ms || 0), 1);
  return card("Agent execution trace", h("div", {}, tr.slice().reverse().map(t => h("div", { class: "trace-row" },
    h("span", {}, t.agent.replace(/_/g, " ")), h("div", { class: `trace-bar ${t.status}`, style: { width: `${Math.max(2, 100 * (t.duration_ms || 0) / max)}%` }, title: t.error || t.status }),
    h("span", { class: "num faint" }, `${fmt.ms(t.duration_ms)} ${t.status !== "completed" ? t.status : ""}`))),
  tr.some(t => t.error) ? h("details", {}, h("summary", { class: "faint" }, "Errors"), tr.filter(t => t.error).map(t => h("pre", { class: "mono small" }, `${t.agent}: ${t.error}`))) : null));
}

function feedbackCard(id) {
  const sel = h("select", { "aria-label": "feedback action" }, ["confirm", "correct_label", "confirm_noise", "mark_uncertain", "mark_unfamiliar"].map(a => h("option", { value: a }, a.replace(/_/g, " "))));
  const tax = h("input", { type: "number", placeholder: "taxon id (for correct label)", "aria-label": "taxon id" });
  const note = h("input", { placeholder: "note", "aria-label": "note" });
  const out = h("div", { class: "faint" });
  return card("Expert feedback", h("div", { class: "stack" },
    h("div", { class: "faint" }, "Feedback is audited and only used for retraining after an admin approves it. Feedback on held-out evaluation records is never used for training."),
    h("div", { class: "row" }, sel, tax, note, h("button", { class: "btn", type: "button", onclick: async () => {
      try { const r = await API.post(`/api/observations/${encodeURIComponent(id)}/feedback`, { action: sel.value, taxon_id: tax.value || null, note: note.value || null });
        out.textContent = `Saved annotation #${r.id}.`; toast("Feedback saved"); } catch (e) { out.textContent = e.message; toast(e.message, true); }
    } }, "Submit")), out));
}

async function similarCard(id, modality) {
  const r = await API.get(`/api/observations/${encodeURIComponent(id)}/similar?modality=${modality}&k=8`);
  if (!r.items.length) return h("div", { class: "faint" }, r.note || "No similar observations stored yet.");
  return h("div", { class: "thumbs" }, r.items.map(o => { const t = thumbCard(o); t.querySelector(".meta").append(h("div", { class: "faint" }, `similarity ${fmt.f(o.similarity, 3)}`)); return t; }));
}

async function renderObservation(id) {
  const d = await API.get(`/api/observations/${encodeURIComponent(id)}`);
  const o = d.observation, s = d.summary || {};
  const narr = s.narration;
  const preds = d.predictions.filter(p => p.modality === "image" || p.modality === "audio");
  const head = h("div", { class: "stack" },
    h("div", { class: "row between" }, h("div", {},
      h("h1", {}, o.decision === "KNOWN_SPECIES" ? fmt.sp(o) : (o.decision ? CAT_LABEL[o.decision] : `Observation ${o.status}`)),
      h("div", { class: "row small" }, cat(o.decision), h("span", { class: "mono faint" }, o.id), h("span", { class: "chip" }, o.origin || ""),
        o.cluster_id ? h("a", { class: "chip", href: `#/discovery/${o.cluster_id}` }, `cluster ${o.cluster_id}`) : null,
        o.priority != null ? h("span", { class: "chip" }, `investigation priority ${fmt.f(o.priority, 2)}`) : null,
        o.review_status !== "unreviewed" ? h("span", { class: "chip ok" }, o.review_status) : null)),
    h("div", { class: "row" }, h("a", { class: "btn ghost small", href: `/api/export/observations/${encodeURIComponent(id)}.json` }, "Export JSON"),
      h("button", { class: "btn ghost small", type: "button", onclick: async () => { try { const r = await API.post(`/api/observations/${encodeURIComponent(id)}/reanalyze`, {}); toast("Re-analysis queued"); await pollJob(r.job_id); route(); } catch (e) { toast(e.message, true); } } }, "Re-analyse"))),
    o.status !== "done" ? h("div", { class: "note warn" }, `Status: ${o.status}${o.error ? " — " + o.error : ""}`) : null);
  const explainCard = narr ? card("Explanation", h("div", { class: "stack" }, h("b", {}, narr.headline),
    h("ul", { class: "narration" }, narr.lines.map(l => h("li", { class: l.startsWith("  -") ? "sub" : null }, l.replace(/^  - /, "– ")))),
    h("details", {}, h("summary", { class: "faint" }, "Caveats"), h("ul", { class: "small muted" }, narr.caveats.map(c => h("li", {}, c)))))) : null;
  const ctx = d.context || {};
  const meta = card("Context and provenance", h("div", { class: "stack" }, kv({
    Observed: fmt.dt(o.observed_at), Location: o.lat != null ? `${fmt.f(o.lat, 3)}, ${fmt.f(o.lon, 3)} (${o.precision})` : "not supplied",
    Elevation: ctx.elevation != null ? `${fmt.n(ctx.elevation)} m` : "—", Habitat: ctx.habitat_zone, Season: ctx.season,
    Source: d.provenance.source_url ? h("a", { href: d.provenance.source_url, target: "_blank", rel: "noopener" }, d.provenance.source) : d.provenance.source,
    Licence: d.provenance.licence, Attribution: d.provenance.attribution }),
    (s.input_issues || []).length ? h("div", { class: "note warn" }, "Input checks: " + s.input_issues.join("; ")) : null,
    d.reference ? h("div", { class: "note" }, h("b", {}, "Evaluation reference: "), `${d.reference.species || d.reference.taxon_id || "—"} (${d.reference.role}). `, h("span", { class: "faint" }, d.reference.note)) : null));
  const media = d.media.map(m => m.kind === "image" ? (m.display ? imageCard(m, d.detections, d.explanations) : card("Image", empty("Image not processed yet."))) :
    audioCard(m, d.events, d.explanations));
  const sim = h("div");
  const simCard = card("Similar observations", sim, h("div", { class: "row" },
    o.has_image ? h("button", { class: "btn ghost small", type: "button", onclick: () => section(sim, () => similarCard(id, "image")) }, "by image") : null,
    o.has_audio ? h("button", { class: "btn ghost small", type: "button", onclick: () => section(sim, () => similarCard(id, "audio")) }, "by sound") : null));
  section(sim, () => similarCard(id, o.has_image ? "image" : "audio"));
  const inv = d.investigation ? card("Investigation priority", h("div", { class: "stack" },
    h("div", { class: "row" }, h("b", { class: "num" }, fmt.f(d.investigation.priority, 3)), h("span", { class: "chip" }, d.investigation.status)),
    barH(Object.keys(d.investigation.factors), Object.values(d.investigation.factors), { left: 180, labelCol: "Factor", valueCol: "Value (0–1)", digits: 2 }),
    h("ul", { class: "small" }, d.investigation.reasons.map(r => h("li", {}, r))), h("div", { class: "faint" }, "Transparent heuristic, not a probability of discovery."))) : null;
  return [head, h("div", { class: "grid g2", style: { marginTop: "14px" } },
    h("div", { class: "stack" }, ...media, simCard),
    h("div", { class: "stack" }, explainCard, ...preds.map(predictionCard), fusionCard(s.fused), ecologyCard(s.ecology, o.taxon_id), inv, meta,
      tracesCard(d.traces), feedbackCard(id)))];
}
