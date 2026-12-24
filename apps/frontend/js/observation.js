/* One photo or sound record: the answer first, everything else folded below it. */
"use strict";

function topList(top, n = 5) {
  if (!top || !top.length) return empty("Nothing to compare.");
  return h("div", { class: "guesses" }, top.slice(0, n).map(t => h("div", { class: "guess" }, h("span", {}, t.common || t.name || t.taxon_id), h("span", { class: "num" }, t.probability < 0.01 ? "under 1%" : sureText(t.probability)), bar(t.probability))));
}

/* was an animal really found? A photo decides when there is one; a sound counts only when there is no photo. */
function obsFound(d) {
  const photo = (d.media || []).some(m => m.kind === "image");
  const seen = (d.detections || []).some(x => x.detector_label && x.detector_label !== "whole_frame");
  const heard = (d.events || []).some(e => e.category && e.category !== "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION");
  return { photo, seen, heard, animal: photo ? seen : heard };
}
function obsAnswer(d) {
  const o = d.observation, f = obsFound(d);
  if (o.status === "failed") return { title: "Could not be analysed", say: o.error || "The analysis did not finish. Try again." };
  if (o.status !== "done") return { title: "Working on it", say: "The result appears here when it is ready." };
  if (o.decision === "KNOWN_SPECIES") {
    const names = [spName(o)];
    for (const m of d.media || []) for (const s of (m.counts || {}).species || []) { const n = s.common || s.name; if (n && !names.includes(n)) names.push(n); }
    return { title: joinAnd(names.slice(0, 3)), sci: names.length === 1 && o.common ? o.species : null, sure: o.confidence, sureOf: names.length > 1 ? spName(o) : null };
  }
  if (!f.animal) return { title: NO_ANIMAL, say: f.photo && f.heard ? "The photo shows no animal, but there is an animal sound it could not name." : null };
  return { title: o.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN" ? "Unfamiliar animal" : ANIMAL_UNCERTAIN };
}

/* the reasons in plain words, each one read from the stored result */
function obsWhy(d) {
  const o = d.observation, s = d.summary || {}, out = [], preds = d.predictions || [], im = preds.find(p => p.modality === "image"), au = preds.find(p => p.modality === "audio");
  if (o.status !== "done") return out;
  const best = p => p && p.top && p.top[0] ? p.top[0].common || p.top[0].name : null;
  if (o.decision === "KNOWN_SPECIES") {
    if (im && im.category === "KNOWN_SPECIES") out.push(`The picture matches ${best(im)} much better than any other species ECHOES knows.`);
    if (au && au.category === "KNOWN_SPECIES") out.push(`The sound matches ${best(au)}.`);
    if (im && au && im.category === au.category && best(im) === best(au)) out.push("The picture and the sound agree.");
  } else if (o.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN") {
    out.push("It is different from every species ECHOES knows.");
    const n = s.nearest_known && (Array.isArray(s.nearest_known) ? s.nearest_known[0] : s.nearest_known), name = n && (n.common || n.name) || best(im) || best(au);
    if (name) out.push(`The closest one is ${name}, but not close enough.`);
  } else if (o.decision === "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE") {
    const p = im || au;
    if (p && best(p)) out.push(`Its best guess is ${best(p)}, only ${sureText(p.top[0].probability)} sure.`);
    out.push(im ? "A closer or sharper photo may help." : "A longer or clearer recording may help.");
  } else {
    if (im) out.push("The picture shows no animal.");
    const w = d.media.find(m => m.kind === "audio"), env = w && w.windows && w.windows.length ? Object.entries(w.windows[0].environment || {}).sort((a, b) => b[1] - a[1])[0] : null;
    if (au) out.push(env ? `It sounds like ${env[0].replace(/_/g, " ")}, not an animal.` : "There is no animal sound.");
  }
  if (s.fused && s.fused.conflict && s.fused.conflict.conflict) out.push(im && au && im.category === "KNOWN_SPECIES" && au.category === "KNOWN_SPECIES" ? "The picture and the sound name different animals, so check this one yourself." : "Only one of the two supports this answer, so check this one yourself.");
  return out;
}

/* Name labels on a photo with several animals: each goes where it hides no other label and stays inside the picture, away from the
   other animals if it can. Where there is no room the label is left out: the box stays, and the names are listed beside the photo. */
function placeTags(frame) {
  const W = frame.clientWidth, H = frame.clientHeight, tags = [...frame.querySelectorAll(".box > span")], done = [];
  if (!W || !tags.length) return;
  tags.forEach(t => { t.hidden = false; t.style.cssText = "margin:0;bottom:auto;right:auto;left:0;top:0"; });
  const over = (a, b) => Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
  const all = tags.map(t => { const b = t.parentElement; return { t, w: t.offsetWidth, h: t.offsetHeight, box: [b.offsetLeft, b.offsetTop, b.offsetWidth, b.offsetHeight], edge: b.clientLeft }; });
  for (const a of [...all].sort((p, q) => q.box[2] * q.box[3] - p.box[2] * p.box[3])) {
    const { w, h: ht } = a, [x, y, bw, bh] = a.box;
    const spots = [[x, y - ht - 3], [x + bw - w, y - ht - 3], [x, y + bh + 3], [x + bw - w, y + bh + 3], [x + bw + 4, y], [x - w - 4, y], [x + 4, y + 4]]
      .map(([l, t]) => [Math.max(2, Math.min(W - w - 2, l)), t, w, ht]).filter(r => r[1] >= 2 && r[1] + ht <= H - 2 && !done.some(d => over(r, d)));
    const best = spots.map((r, i) => [all.reduce((sum, o) => sum + (o === a ? 0 : over(r, o.box)), 0) + i, r]).sort((p, q) => p[0] - q[0])[0];
    if (!best) { a.t.hidden = true; continue; }
    done.push(best[1]); a.t.style.left = `${best[1][0] - x - a.edge}px`; a.t.style.top = `${best[1][1] - y - a.edge}px`;
  }
}

function photoView(m, dets) {
  const people = m.people ? h("figcaption", {}, `${plural(m.people, "person", "people")} blurred for privacy`) : null;
  if (m.outlined && m.boxes) return h("figure", {}, h("div", { class: "media-frame" }, h("img", { src: m.boxes, alt: countText(m.counts) || "The analysed photo" })), people);
  const frame = h("div", { class: "media-frame" }, h("img", { src: m.display, alt: countText(m.counts) || "The analysed photo" }));
  for (const d of dets.filter(d => d.media_id === m.id && d.bbox && d.detector_label !== "whole_frame")) {
    const [x, y, w, hh] = d.bbox;
    frame.append(h("div", { class: `box ${d.group ? "g-" + d.group : ""}`, style: { left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${hh * 100}%` } }, h("span", {}, (d.label || "Animal").replace("Animal (not sure)", "Not sure"))));
  }
  new ResizeObserver(() => placeTags(frame)).observe(frame);
  return h("figure", {}, frame, people);
}

function soundView(m, events) {
  const waveEl = h("div", { class: "wave" }), say = h("p", { class: "faint", role: "status" });
  let ws = null, clean = false;
  const play = h("button", { class: "btn small", type: "button", onclick: () => ws && ws.playPause() }, "Play");
  const den = m.denoised ? h("button", { class: "btn ghost small", type: "button", "aria-pressed": "false", onclick: () => { clean = !clean; den.setAttribute("aria-pressed", String(clean)); den.textContent = clean ? "Hear the original" : "Hear it with less noise"; load(clean ? m.denoised : m.audio); } }, "Hear it with less noise") : null;
  function load(url) {
    if (ws) ws.destroy();
    ws = WaveSurfer.create({ container: waveEl, height: 110, waveColor: "#a9b8f0", progressColor: "#5746c6", cursorColor: "#12312b", cursorWidth: 2, barWidth: 3, barGap: 2, barRadius: 3, url, normalize: true });
    const regions = ws.registerPlugin(WaveSurfer.Regions.create());
    ws.on("decode", () => { for (const e of events) if (e.category !== "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION") regions.addRegion({ start: e.start, end: e.end, drag: false, resize: false, color: hexA(CAT_COLOR[e.category] || "#777777", 0.16) }); });
    ws.on("play", () => { play.textContent = "Pause"; }); ws.on("pause", () => { play.textContent = "Play"; }); ws.on("finish", () => { play.textContent = "Play"; });
    ws.on("error", () => { say.textContent = "This recording cannot be played here."; });
  }
  load(m.audio);
  return h("div", { class: "stack" }, waveEl, h("div", { class: "row" }, play, den), say);
}
function hexA(hex, a) { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; }

/* ------------------------------------------------------------------------------------------- the folded parts */
function soundDetails(m, events, expls) {
  const kids = [], W = m.windows || [];
  if (m.spectrogram) kids.push(h("img", { class: "spectro", src: m.spectrogram, alt: "Picture of the sound: time from left to right, pitch from low to high" }));
  if (events.length) kids.push(h("h3", {}, "What is heard, and when"), table([{ label: "From", render: r => fmtSec(r.start), num: true }, { label: "To", render: r => fmtSec(r.end), num: true }, { label: "Answer", render: r => cat(r.category) },
    { label: "Species", render: r => (r.species || []).slice(0, 3).map(s => `${s.common || s.name} ${sureText(s.probability)}`).join(", ") || "—" }], events));
  if (W.length > 1) {
    const x = W.map(w => (w.start + w.end) / 2), envKeys = Object.keys(W[0].environment || {});
    kids.push(h("h3", {}, "Animal sound compared with other sounds"), lineChart([{ name: "animal", x, y: W.map(w => w.activity) }, ...envKeys.map((k, i) => ({ name: k.replace(/_/g, " "), x, y: W.map(w => w.environment[k]), color: SERIES[i + 1] }))],
      { xtitle: "seconds", ytitle: "chance", yrange: [0, 1], pct: true, height: 280 }));
  }
  const ex = expls.find(e => e.modality === "audio");
  if (ex && ex.data && ex.data.cell_effect) {
    const z = ex.data.cell_effect[0].map((_, f) => ex.data.cell_effect.map(row => row[f]));
    kids.push(h("h3", {}, "Which part of the sound decided it"), heat(z, ex.data.cell_effect.map((_, i) => (i * 5 / 16).toFixed(2)), ["0–4 kHz", "4–8 kHz", "8–12 kHz", "12–16 kHz"], { diverging: true, xtitle: "seconds in the window", xlab: "t", ylab: "pitch", height: 240 }),
      h("p", { class: "faint" }, "Blue parts support the answer, red parts speak against it."));
  }
  return h("div", { class: "stack" }, kids.length ? kids : empty("Nothing more is stored for this sound."));
}

function lookedAt(d) {
  const heatOf = d.detections.find(x => x.heatmap), ex = d.explanations.find(e => e.modality === "image");
  if (!heatOf) return null;
  const test = ex && ex.data && ex.data.deletion_test;
  return h("div", { class: "stack" }, h("img", { src: heatOf.heatmap, alt: "Heat map: the bright parts decided the answer", style: { maxWidth: "420px", borderRadius: "12px" } }),
    test ? h("p", { class: "muted" }, ex.faithful ? "Checked: hiding these bright parts changes the answer more than hiding random parts." : "Take this picture with care: hiding the bright parts changed the answer no more than hiding random parts.") : null);
}

function fusionBody(f) {
  const w = f.weights || {}, name = { image: "Picture", audio: "Sound", ecology: "Habitat" };
  return h("div", { class: "stack" }, h("p", { class: "muted" }, (f.conflict || {}).conflict ? "The two do not agree." : "How much each one counted in the answer:"),
    barH(Object.keys(w).map(k => name[k] || k), Object.values(w), { pct: true, left: 90, height: 70 + 34 * Object.keys(w).length, labelCol: "Evidence", valueCol: "Share" }), topList(f.top, 3));
}

function ecologyBody(e, taxon) {
  const cv = e.covariates || {}, pl = (e.plausibility || {})[String(taxon)] || Object.values(e.plausibility || {})[0], kids = [];
  kids.push(facts([["Height", cv.elevation == null ? null : `${fmt.n(cv.elevation)} m`], ["Forest type", cv.habitat_zone], ["Season", cv.season], ["Yearly rain", cv.bio12_annual_precip == null ? null : `${fmt.n(cv.bio12_annual_precip)} mm`]]));
  if (pl && pl.available) {
    kids.push(h("p", {}, `${pl.range_anomaly ? "Unusual: this animal is not normally recorded here. " : ""}The place fits ${pl.common || pl.name || pl.species} ${fmt.p(pl.overall)}.`),
      pl.nearest_record_km != null ? h("p", { class: "faint" }, `Nearest known record: ${fmt.n(pl.nearest_record_km)} km away.`) : null);
    const comps = [["Habitat", pl.habitat_suitability_percentile], ["Region", pl.geographic_percentile], ["Height", pl.elevation_compatible], ["Season", pl.season_ratio == null ? null : Math.min(1, pl.season_ratio)], ["Time of day", pl.hour_ratio == null ? null : Math.min(1, pl.hour_ratio)]].filter(x => x[1] != null);
    kids.push(barH(comps.map(c => c[0]), comps.map(c => Number(c[1])), { pct: true, left: 100, labelCol: "Check", valueCol: "Fit" }));
  }
  if ((e.candidates || []).length) kids.push(h("p", { class: "faint" }, "Other animals that suit this place (not seen here): ", e.candidates.slice(0, 6).map(c => c.common || c.name).join(", "), "."));
  return h("div", { class: "stack" }, kids);
}

function feedbackForm(d) {
  const say = h("p", { class: "faint", role: "status" });
  const send = async (action, taxon) => { try { await API.post(`/api/observations/${enc(d.observation.id)}/feedback`, { action, taxon_id: taxon || null }); say.textContent = "Saved. Thank you."; toast("Feedback saved"); } catch (e) { toast(e.message, true); } };
  const sel = h("select", { "aria-label": "Right species" }, h("option", { value: "" }, "It is another species…"));
  API.get("/api/supported-species").then(r => r.items.slice().sort((a, b) => (a.common || a.species).localeCompare(b.common || b.species)).forEach(s => sel.append(h("option", { value: s.taxon_id }, s.common || s.species)))).catch(() => {});
  sel.onchange = () => { if (sel.value) send("correct_label", sel.value); };
  return h("div", { class: "stack" }, h("p", { class: "muted" }, "Your correction is stored. It is used for training only after someone approves it."),
    h("div", { class: "row" }, h("button", { class: "btn ghost small", type: "button", onclick: () => send("confirm") }, "The answer is right"), h("button", { class: "btn ghost small", type: "button", onclick: () => send("confirm_noise") }, "There is no animal"), sel), say);
}

function tracesBody(tr) {
  const max = Math.max(...tr.map(t => t.duration_ms || 0), 1);
  return h("div", {}, tr.slice().reverse().map(t => h("div", { class: "trace-row" }, h("span", {}, t.agent.replace(/_/g, " ")), h("div", { class: `trace-bar ${t.status}`, style: { width: `${Math.max(2, 100 * (t.duration_ms || 0) / max)}%` }, title: t.error || t.status }),
    h("span", { class: "num faint" }, fmt.ms(t.duration_ms)))));
}

function obsDetails(d) {
  const o = d.observation, s = d.summary || {}, ctx = d.context || {}, kids = [];
  if (s.narration) kids.push(h("h3", {}, "Technical explanation"), technicalWhy(s.narration));
  for (const p of (d.predictions || []).filter(p => ["image", "audio"].includes(p.modality))) {
    const thr = (p.evidence || {}).thresholds || {};
    kids.push(h("h3", {}, p.modality === "image" ? "Picture model" : "Sound model"), kv({ "Answer": cat(p.category), "Confidence": fmt.p(p.confidence, 1), "Novelty": `${fmt.f(p.novelty, 2)} (unfamiliar above ${fmt.f(thr.t_unknown, 2)})`, "Model": p.model_version }));
  }
  if (d.investigation) kids.push(h("h3", {}, "Why an expert should look"), h("ul", { class: "narration" }, d.investigation.reasons.map(r => h("li", {}, r))));
  if ((d.traces || []).length) kids.push(h("h3", {}, "Time each step took"), tracesBody(d.traces));
  kids.push(h("h3", {}, "Record"), kv({ "ID": o.id, "Group": o.cluster_id ? h("a", { href: `#/discovery/${o.cluster_id}` }, o.cluster_id) : null, "Height": ctx.elevation != null ? `${fmt.n(ctx.elevation)} m` : null, "Source": d.provenance.source_url ? h("a", { href: d.provenance.source_url, target: "_blank", rel: "noopener" }, d.provenance.source) : d.provenance.source,
    "Licence": d.provenance.licence, "Credit": d.provenance.attribution }));
  if ((s.input_issues || []).length) kids.push(h("p", { class: "faint" }, "Input checks: " + s.input_issues.join("; ")));
  if (d.reference) kids.push(h("p", { class: "note" }, h("b", {}, "Known answer: "), `${d.reference.species || d.reference.taxon_id || "—"} (${d.reference.role}). ${d.reference.note || ""}`));
  kids.push(h("div", { class: "row" }, h("a", { class: "btn ghost small", href: `/api/export/observations/${enc(o.id)}.json` }, "Download as JSON"),
    h("button", { class: "btn ghost small", type: "button", onclick: async e => { e.target.disabled = true; try { const r = await API.post(`/api/observations/${enc(o.id)}/reanalyze`, {}); toast("Analysing again…"); await pollJob(r.job_id); route(); } catch (err) { toast(err.message, true); e.target.disabled = false; } } }, "Analyse again")));
  return h("div", { class: "stack" }, kids);
}

async function similarList(id, modality) {
  const r = await API.get(`/api/observations/${enc(id)}/similar?modality=${modality}&k=8`);
  return r.items.length ? h("div", { class: "pics sm" }, r.items.map(thumbCard)) : empty("Nothing similar is stored yet.");
}

/* d: the record as the API gives it. opts: {tag, actions} */
function renderObs(d, opts = {}) {
  const o = d.observation, s = d.summary || {}, a = obsAnswer(d), id = o.id, up = o.origin === "upload";
  const photos = d.media.filter(m => m.kind === "image"), sound = d.media.find(m => m.kind === "audio");
  const media = [photos.map(m => m.display ? photoView(m, d.detections) : null), sound ? soundView(sound, d.events) : null].flat().filter(Boolean);
  const counts = photos.map(m => m.outlined && m.counts ? countList(m.counts.legend, m.counts.total) : countText(m.counts)).filter(Boolean);
  const body = answerView(Object.assign({ tag: opts.tag, media: media.length ? media : h("div", { class: "state" }, "The file is not ready yet."), danger: o.dangerous, why: obsWhy(d), actions: opts.actions,
    facts: [[o.observed_at ? "Recorded" : up ? "Uploaded" : "Added", fmt.when(o.observed_at || o.created)],
      ["Location", placeFact({ kind: photos.length ? "photo" : "sound", place: o.place, sensitive: o.sensitive, url: `/api/observations/${enc(id)}/place`, fixed: !up })],
      ["Animals", counts.length === 1 ? counts[0] : counts.length ? h("div", {}, counts.map((c, i) => h("div", {}, `Photo ${i + 1}: `, c))) : null], ["Length", sound && sound.duration_s ? fmtSec(sound.duration_s) : null]] }, a));
  const folds = h("div", { class: "folds" }), preds = (d.predictions || []).filter(p => ["image", "audio"].includes(p.modality) && (p.top || []).length);
  if (preds.length) folds.append(fold("Other possible answers", () => preds.map(p => h("div", { style: { marginBottom: "26px" } }, preds.length > 1 ? h("h3", {}, p.modality === "image" ? "From the picture" : "From the sound") : null, topList(p.top)))));
  if (sound) folds.append(fold("Sound in detail", () => soundDetails(sound, d.events, d.explanations)));
  if (d.detections.some(x => x.heatmap)) folds.append(fold("Where the model looked", () => lookedAt(d)));
  if (s.fused && (s.fused.modalities || []).length > 1) folds.append(fold("Picture and sound together", () => fusionBody(s.fused)));
  if (s.ecology && s.ecology.available) folds.append(fold("Does this animal live here?", () => ecologyBody(s.ecology, o.taxon_id)));
  if (o.status === "done") folds.append(fold("Similar records", () => similarList(id, photos.length ? "image" : "audio")), fold("Is the answer wrong?", () => feedbackForm(d)));
  folds.append(fold("All details", () => obsDetails(d)));
  return [body, folds];
}
async function renderObservation(id, opts) { return renderObs(await API.get(`/api/observations/${enc(id)}`), opts); }
