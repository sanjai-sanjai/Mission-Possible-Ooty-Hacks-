/* One result, shown the same way everywhere: the picture (or player) on the left, the answer on the right, the rest
   folded below. Used by Identify, the live camera and History. Values come from the API; what a model did not return is
   left out or said in plain words, never filled in. */
"use strict";

const NA = "Not available";
const STEP_LABEL = { uploading: "Upload", extracting: "Pick clear pictures and the sound", images: "Look at the pictures", audio: "Listen to the sound",
  video: "Follow the animals through the video", combining: "Put the evidence together", saved: "Save to History" };

function fmtSec(s) {
  if (s == null || isNaN(s)) return "—";
  s = Math.max(0, s); const m = Math.floor(s / 60), r = Math.floor(s % 60);
  return `${m}:${String(r).padStart(2, "0")}`;
}
function fmtBytes(b) { return b == null ? "—" : b < 2 ** 20 ? `${(b / 1024).toFixed(0)} KB` : `${(b / 2 ** 20).toFixed(1)} MB`; }
function sureText(v) { return v == null ? "" : v > 0.99 ? "over 99%" : `${Math.round(100 * v)}%`; }
function spName(o) { return o && (o.common || o.species) ? (o.common || o.species) : null; }
const NO_ANIMAL = "No animal found", ANIMAL_UNCERTAIN = "An animal, not sure which";
function nAnimals(f) { return f.animal_count != null ? f.animal_count : (f.animals || []).length; }
/* one picture of a video: the species when one was named, else whether an animal was found at all */
function frameLabel(f) {
  if (f.status !== "completed") return "Could not be read";
  if (spName(f)) return spName(f);
  if (nAnimals(f) > 0) return f.animal_confirmed === false ? "Seen in this picture only" : "Not sure";
  return f.decision === "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION" || !f.decision ? "No animal" : CAT_LABEL[f.decision];
}
function dangerBadge(on) { return on ? h("span", { class: "danger-badge" }, "Dangerous") : null; }
/* "3 Indian Peafowl, 2 Chital, 1 not sure" from the per-picture count */
function countText(c) {
  if (!c || !c.total) return null;
  const parts = (c.species || []).map(s => `${s.count} ${s.common || s.name || s.species}`);
  for (const m of c.maybe || []) parts.push(`${m.count} ${m.name.replace("Maybe", "maybe")}`);
  if (c.unfamiliar) parts.push(`${c.unfamiliar} unfamiliar`);
  if (c.unsure) parts.push(`${c.unsure} not sure`);
  if (c.too_small) parts.push(`${c.too_small} too small to name`);
  return parts.join(", ");
}
/* dark or light words on a coloured label, whichever is easier to read */
function inkOn(c) { const v = i => parseInt(c.slice(i, i + 2), 16); return 0.299 * v(1) + 0.587 * v(3) + 0.114 * v(5) > 120 ? "#12201c" : "#ffffff"; }
/* the count: one line per species with its colour, then the total. rows: [{name, count, colour, taxon_id}] */
function countList(rows, total, note) {
  if (!rows || !rows.length) return null;
  return h("div", { class: "count-list" }, h("ul", {}, rows.map(r => h("li", {}, h("i", { style: { background: r.colour || "#d5dbe0" }, "aria-hidden": "true" }),
    r.taxon_id ? h("a", { href: `#/species/${r.taxon_id}` }, r.name) : h("span", {}, r.name), h("b", { class: "num" }, r.count)))),
    total != null ? h("p", { class: "faint" }, `${plural(total, "animal")}${note ? ` ${note}` : " in all"}`) : null);
}
function joinAnd(a) { return a.length < 2 ? a.join("") : `${a.slice(0, -1).join(", ")} and ${a.at(-1)}`; }

/* file address inside a visit folder; raw recordings carry the short-lived link the server returned */
function visitFile(v, rel, raw = true) {
  if (!rel) return null;
  const u = `/api/visits/${enc(v.id)}/file/${rel.split("/").map(enc).join("/")}`;
  return raw && v.file_token ? `${u}?t=${enc(v.file_token)}` : u;
}
/* which part of a cropped small picture to keep: the part with the animals */
function animalPlace(f) {
  const b = (f.animals || []).map(a => a.bbox).filter(Boolean), pc = x => `${Math.round(Math.min(1, Math.max(0, x)) * 100)}%`;
  if (!b.length) return null;
  const mid = i => (Math.min(...b.map(x => x[i])) + Math.max(...b.map(x => x[i] + x[i + 2]))) / 2;
  return `${pc(mid(0))} ${pc(mid(1))}`;
}
function visitThumb(v, f) {  // the picture with people blurred and boxes drawn, when there is one
  if (f.boxes) return visitFile(v, f.boxes, false);
  if (f.display) return visitFile(v, f.display, false);
  return v.file_token ? visitFile(v, f.file) : null;
}

/* ------------------------------------------------------------------------------------------------------ the answer */
function answerView(a) {
  return h("section", { class: "answer" }, h("div", { class: "stack" }, a.media),
    h("div", { class: "side-col" },
      h("div", {}, a.danger ? h("div", { style: { marginBottom: "10px" } }, dangerBadge(true)) : null, h(a.tag || "h1", { class: "name" }, a.title), a.sci ? h("div", { class: "sci" }, a.sci) : null),
      a.sure != null ? h("div", { class: "sure" }, h("b", {}, a.sureOf ? `${sureText(a.sure).replace(/^o/, "O")} sure about ${a.sureOf}` : `${sureText(a.sure).replace(/^o/, "O")} sure`), bar(a.sure)) : null,
      a.say ? h("p", {}, a.say) : null,
      facts(a.facts || []),
      (a.why || []).length ? h("div", {}, h("h3", {}, "Why"), h("ul", { class: "narration" }, a.why.map(x => h("li", {}, x)))) : null,
      a.actions ? h("div", { class: "row" }, a.actions) : null));
}

/* the server's own explanation, in its own technical words */
function technicalWhy(n) {
  if (!n) return null;
  return h("div", { class: "stack" }, h("b", {}, n.headline), h("ul", { class: "narration" }, (n.lines || []).map(l => h("li", { class: l.startsWith("  -") ? "sub" : null }, l.replace(/^  - /, "")))),
    (n.caveats || []).length ? h("ul", { class: "narration faint" }, n.caveats.map(c => h("li", {}, c))) : null);
}

/* ------------------------------------------------------------------------------------------------------- the steps */
function renderSteps(v, onRetry) {
  const st = v.steps || {};
  const mark = s => s === "completed" ? icon("check") : s === "failed" ? icon("cross") : null;
  return h("ol", { class: "steps" }, Object.keys(STEP_LABEL).map(k => {
    const s = st[k] || { status: "waiting" }, say = s.status === "failed" || s.status === "skipped" ? s.message : null;
    return h("li", { class: s.status }, h("span", { class: "dot", "aria-hidden": "true" }, mark(s.status)),
      h("span", {}, STEP_LABEL[k], h("span", { class: "visually-hidden" }, `: ${s.status}`), say ? h("small", {}, say) : null,
        s.status === "failed" && onRetry && k !== "uploading" ? h("small", {}, h("button", { class: "linkish", type: "button", onclick: () => onRetry([k]) }, "Try this step again")) : null));
  }));
}

/* ----------------------------------------------------------------------------------------- a video or camera visit */
function visitTitle(v) {
  const r = v.result || {}, o = r.overall;
  const names = o ? [spName(o), ...(o.species_list || []).filter(s => s.taxon_id !== o.taxon_id).map(spName)].filter(Boolean) : [];
  if (names.length) return joinAnd([...new Set(names)].slice(0, 3));
  if (v.status === "processing" || v.status === "recording") return spName(v) || "Working on it";
  if (v.status === "failed" || v.status === "interrupted") return "Could not be analysed";
  if (v.status === "uploaded") return "Not analysed yet";
  if (!o) return spName(v) || "No answer";
  const seen = (o.max_animals_visible || o.max_animals_at_once || 0) > 0 || (((r.images || {}).frames) || []).some(f => f.status === "completed" && nAnimals(f) > 0 && f.animal_confirmed !== false);
  return o.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN" ? "Unfamiliar animal" : seen ? ANIMAL_UNCERTAIN : NO_ANIMAL;
}

function visitWhy(v) {
  const r = v.result || {}, o = r.overall, out = [];
  if (!o) return out;
  const vs = (r.video || {}).summary, main = spName(o), sp = vs && (vs.species || []).find(s => s.taxon_id === o.taxon_id), au = r.audio;
  if (main && sp && vs.frames_analysed) out.push(`Named ${main} in ${sp.frames} of ${plural(vs.frames_analysed, "picture")}, at best ${sureText(sp.best_confidence)} sure.`);
  else if (vs && vs.frames_analysed) out.push(vs.frames_with_animals ? `An animal was seen in ${vs.frames_with_animals} of ${plural(vs.frames_analysed, "picture")}.` : `No animal was seen in ${plural(vs.frames_analysed, "picture")}.`);
  if (au && au.status === "completed") out.push(spName(au) ? `The sound says ${spName(au)}, ${sureText(au.confidence)} sure.` : au.biological_windows ? "There are animal sounds, but none it could name." : "No animal sound was heard.");
  else if (v.has_audio === false) out.push("The video has no sound.");
  if (o.fusion && o.fusion.conflict && o.fusion.conflict.conflict && au && spName(au)) out.push("The pictures and the sound name different animals, so check this one yourself.");
  if (!main && o.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN") out.push("It does not look like any species ECHOES knows.");
  return out;
}

/* opts: {tag, actions, onRetry} */
function renderVisitResult(v, opts = {}) {
  const r = v.result || {}, o = r.overall, wrap = h("div");
  const media = { video: null, audio: null };
  const seek = (t, which = "video") => {
    const el = media[which] || media.video;
    if (!el) { toast("This recording cannot be played here.", true); return; }
    el.currentTime = Math.max(0, t || 0); el.play().catch(() => {}); el.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" });
  };
  const shot = v.screenshot ? (v.file_token && !r.screenshot_blurred && !v.screenshot.includes("?") ? `${v.screenshot}?t=${enc(v.file_token)}` : v.screenshot) : null;
  const shotImg = () => h("img", { class: "shot-img", src: shot, alt: "", onerror: e => e.target.remove() });
  let left;
  if (r.outlined_video && r.video_file && v.file_token) {  // the copy with every animal coloured; one click shows the original
    const vid = media.video = h("video", { controls: true, preload: "metadata", playsinline: true, src: visitFile(v, r.outlined_video), class: "player" });
    const swap = h("button", { class: "btn ghost small", type: "button", "aria-pressed": "false" }, "Show the original");
    swap.onclick = () => {
      const plain = swap.getAttribute("aria-pressed") !== "true", at = vid.currentTime, playing = !vid.paused;
      swap.setAttribute("aria-pressed", String(plain)); swap.textContent = plain ? "Show the colours" : "Show the original";
      vid.src = visitFile(v, plain ? r.video_file : r.outlined_video);
      vid.addEventListener("loadedmetadata", () => { vid.currentTime = at; if (playing) vid.play().catch(() => {}); }, { once: true });
    };
    left = h("div", { class: "stack" }, vid, h("div", {}, swap));
  }
  else if (r.video_file && v.file_token) left = media.video = h("video", { controls: true, preload: "metadata", playsinline: true, src: visitFile(v, r.video_file), poster: shot, class: "player" });
  else left = shot ? shotImg() : h("div", { class: "pic-card" }, h("span", { class: "pic" }, h("span", { class: "nopic" }, icon("video"))));

  const sum = (r.video || {}).summary, rows = sum && r.colours ? (sum.species || []).map(s => ({ taxon_id: s.taxon_id, name: spName(s), count: s.max_visible, colour: r.colours[s.taxon_id] })) : null;
  if (rows) for (const m of sum.maybe || []) if (!rows.some(s => s.taxon_id === m.taxon_id)) rows.push({ ...m, colour: r.colours[m.taxon_id] });
  if (rows && sum.max_unnamed) rows.push({ name: "Animal (not sure)", count: sum.max_unnamed, colour: "#d5dbe0" });
  const most = o && o.max_animals_visible > 0 ? (rows && rows.length ? countList(rows, o.max_animals_visible, "at once, at most") : `Up to ${o.max_animals_visible} at once`) : null;
  wrap.append(answerView({ tag: opts.tag, media: left, danger: v.danger, title: visitTitle(v), sci: o && o.common ? o.species : null, sure: o && spName(o) ? o.confidence : null,
    sureOf: o && (o.species_list || []).length > 1 ? spName(o) : null, say: v.error || null, why: visitWhy(v), actions: opts.actions,
    facts: [[v.source === "live" ? "Seen" : "Uploaded", fmt.when(v.started_at)],
      ["Camera", v.camera],
      ["Location", placeFact({ kind: v.source === "live" ? "camera" : "video", place: v.place, sensitive: v.sensitive, url: `/api/visits/${enc(v.id)}/place` })],
      ["Animals", most], [v.source === "live" ? "Stayed for" : "Length", v.duration_s >= 1 ? fmtSec(v.duration_s) : null]] }));

  /* pictures: click one to jump to that moment */
  const im = r.images, ex = r.extraction || {}, frames = im && (im.frames || []).length ? im.frames : null;
  if (frames || (ex.images || []).length) wrap.append(block("Pictures", h("div", { class: "gallery" }, (frames || ex.images).map(f => {
    const src = frames ? visitThumb(v, f) : v.file_token ? visitFile(v, f.file) : null;
    return h("button", { class: "frame", type: "button", onclick: () => seek(f.time_s), "aria-label": `Play from ${fmtSec(f.time_s)}` }, src ? h("img", { src, alt: "", loading: "lazy", style: { objectPosition: animalPlace(f) || "" } }) : h("span", { class: "nopic" }, icon("photo")),
      h("span", { class: "frame-meta" }, h("b", {}, frames ? frameLabel(f) : ""), h("span", { class: "faint num" }, fmtSec(f.time_s))));
  }))));

  const folds = h("div", { class: "folds" });
  const au = r.audio;
  if (au && au.status === "completed") folds.append(fold("Sound", () => {
    const kids = [];
    if (au.file && v.file_token) { media.audio = h("audio", { controls: true, preload: "metadata", src: visitFile(v, au.file) }); kids.push(media.audio); }
    kids.push(h("p", {}, spName(au) ? `${spName(au)}, ${sureText(au.confidence)} sure.` : au.biological_windows ? "Animal sounds, but none it could name." : "No animal sound."));
    const bio = (au.windows || []).filter(w => w.biological);
    if (bio.length) kids.push(h("div", { class: "windows" }, bio.slice(0, 40).map(w => h("button", { class: "win", type: "button", onclick: () => seek(w.start, media.audio ? "audio" : "video") }, h("span", { class: "num" }, fmtSec(w.start)), " ", spName(w) || "animal sound"))));
    if (au.spectrogram) kids.push(h("img", { class: "spec", src: visitFile(v, au.spectrogram, false), alt: "Picture of the sound: time from left to right, pitch from low to high", loading: "lazy" }));
    return h("div", { class: "stack" }, kids);
  }));

  const vd = r.video, dur = (ex.probe && ex.probe.duration_s) || v.duration_s || 0;
  if (vd && vd.status === "completed" && (vd.detections || []).length) folds.append(fold("When each animal appears", () => h("div", { class: "stack" },
    dur ? h("div", {}, h("div", { class: "timeline" }, vd.detections.map(s => { const at = 100 * s.start_s / dur, w = Math.max(1.5, 100 * (s.end_s - s.start_s + 1) / dur);
      return h("button", { class: "seg-hit", type: "button", "aria-label": `${spName(s)} at ${fmtSec(s.start_s)}`, title: `${spName(s)} ${fmtSec(s.start_s)}`, style: { left: `${at}%`, width: `${Math.min(100 - at, w)}%` }, onclick: () => seek(s.start_s) }); })),
    h("div", { class: "row between faint" }, h("span", {}, "0:00"), h("span", {}, fmtSec(dur)))) : null,
    h("ul", { class: "seglist" }, vd.detections.map(s => h("li", {}, h("button", { class: "linkish", type: "button", onclick: () => seek(s.start_s) }, `${spName(s)}, ${fmtSec(s.start_s)} to ${fmtSec(s.end_s)}`)))))));

  const b = r.behaviour;
  if (b && !["not_connected", undefined].includes(b.status)) folds.append(fold("Behaviour", b.status === "processing" ? loading("Watching the behaviour…") : b.status === "failed" ? h("p", {}, b.explanation || "Behaviour could not be analysed.")
    : h("div", { class: "stack" }, facts([["Behaviour", b.primaryBehaviour], ["How sure", b.confidence == null ? null : sureText(b.confidence)], ["Why", b.explanation]]),
      (b.segments || []).length ? h("ul", { class: "seglist" }, b.segments.map(s => h("li", {}, h("button", { class: "linkish", type: "button", onclick: () => seek(s.startSec) }, `${s.behaviour}, ${fmtSec(s.startSec)} to ${fmtSec(s.endSec)}`)))) : null)));

  if (o && (o.candidates || []).length && o.needs_review) folds.append(fold("Other possible answers", () => table([{ label: "Animal", render: c => h("a", { href: `#/species/${c.taxon_id}` }, spName(c) || c.taxon_id) },
    { label: "Pictures", render: c => c.inputs.images ? `${c.inputs.images.frames}, best ${sureText(c.inputs.images.best_confidence)}` : "—" }, { label: "Sound", render: c => c.inputs.audio ? sureText(c.inputs.audio.confidence) : "—" },
    { label: "Note", render: c => c.review_reason || "" }], o.candidates)));

  folds.append(fold("All details", () => visitDetails(v, opts.onRetry)));
  wrap.append(folds);
  return wrap;
}

function visitDetails(v, onRetry) {
  const r = v.result || {}, o = r.overall, ex = r.extraction || {}, dets = (v.live || {}).detections || [], kids = [];
  kids.push(h("h3", {}, "Steps"), renderSteps(v, v.status === "processing" ? null : onRetry));
  if (o && o.narration) kids.push(h("h3", {}, "Technical explanation"), technicalWhy(o.narration));
  if (ex.frames) kids.push(h("p", { class: "faint" }, `${ex.frames.kept} of ${ex.frames.candidates} sampled pictures kept: ${ex.frames.blurred} blurred, ${ex.frames.dark} dark, ${ex.frames.near_duplicates} almost the same.`));
  if (dets.length) kids.push(h("h3", {}, "Live answers"), table([{ label: "Time", render: d => fmt.time(d.t) }, { label: "Answer", render: d => d.decision === "KNOWN_SPECIES" ? spName(d) : CAT_LABEL[d.decision] || "—" },
    { label: "How sure", num: true, render: d => d.confidence == null ? "—" : sureText(d.confidence) }], dets.slice(-200).reverse()));
  kids.push(h("h3", {}, "Record"), kv(Object.assign({ "Folder": v.folder, "File": v.original_name || null }, o && o.observation_id ? { "Full record": obsLink(o.observation_id) } : {})));
  if ((v.files || []).length) kids.push(h("h3", {}, "Files"), table([
    { label: "File", render: f => v.file_token || f.path.startsWith("artefacts/") ? h("a", { href: visitFile(v, f.path, !f.path.startsWith("artefacts/")), target: "_blank", rel: "noopener" }, f.path) : f.path },
    { label: "Size", num: true, render: f => fmtBytes(f.bytes) }], v.files));
  return h("div", { class: "stack" }, kids);
}

/* ask for a visit until it stops processing; calls onUpdate(visit) each time */
async function pollVisit(id, onUpdate, isAlive = () => true) {
  for (;;) {
    if (!isAlive()) return null;
    let v;
    try { v = await API.get(`/api/visits/${enc(id)}`); }
    catch (e) { if (e.status === 404) throw e; await new Promise(r => setTimeout(r, 3000)); continue; }
    if (!isAlive()) return null;
    onUpdate(v);
    if (!["processing", "recording"].includes(v.status)) return v;
    await new Promise(r => setTimeout(r, 1500));
  }
}
