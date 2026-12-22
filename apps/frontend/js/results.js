/* Shared visit result components: processing steps and result cards. Used by the Live camera page (uploads and
   live visits) and by History, so both show exactly the same thing. Values come from the API; when a model
   returned nothing the card says "Not available" or the specific missing-data message. */
"use strict";

API.json = (path, obj, method = "POST") => API.req(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(obj ?? {}) });

const NA = "Not available";
const STEP_LABEL = { uploading: "Uploading", extracting: "Extracting", images: "Images", audio: "Audio", video: "Video",
  combining: "Combining results", saved: "Saved" };
const STEP_ICON = { waiting: "○", processing: "◌", completed: "✓", skipped: "–", failed: "✕" };

function fmtSec(s) {
  if (s == null || isNaN(s)) return "—";
  s = Math.max(0, s); const m = Math.floor(s / 60), r = Math.floor(s % 60);
  return `${m}:${String(r).padStart(2, "0")}`;
}
function fmtBytes(b) { return b == null ? "—" : b < 2 ** 20 ? `${(b / 1024).toFixed(0)} KB` : `${(b / 2 ** 20).toFixed(1)} MB`; }
function conf(v) { return v == null ? NA : fmt.p(v, 0); }
function spName(o) { return o && (o.common || o.species) ? (o.common || o.species) : null; }
const NO_ANIMAL = "No animal detected", ANIMAL_UNCERTAIN = "Animal detected, species uncertain";
function nAnimals(f) { return f.animal_count != null ? f.animal_count : (f.animals || []).length; }
/* frame / photo label: the species when one was named, else whether an animal was found at all */
function frameLabel(f) {
  if (f.status !== "completed") return `Analysis failed: ${f.message || "unknown error"}`;
  if (spName(f)) return spName(f);
  if (nAnimals(f) > 0) return f.animal_confirmed === false ? "Isolated animal box (not in neighbouring frames)" : ANIMAL_UNCERTAIN;
  return f.decision === "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION" || !f.decision ? NO_ANIMAL : CAT_LABEL[f.decision];
}
function visibleText(n, t) { return n == null ? NA : `up to ${n} at once${t != null ? ` (at ${fmtSec(t)})` : ""}`; }
function dangerBadge(on) { return on ? h("span", { class: "danger-badge", title: "Marked dangerous in the Alerts tab" }, "⚠ Dangerous") : null; }
function sourceBadge(s) { return h("span", { class: `chip src-${s}` }, s === "live" ? "Live" : "Upload"); }
function statusChip(s) {
  const cls = { completed: "ok", processing: "warn", recording: "warn", uploaded: "", failed: "bad", interrupted: "bad" }[s] || "";
  const label = { completed: "Saved", processing: "Processing", recording: "Recording", uploaded: "Not analysed yet", failed: "Failed", interrupted: "Interrupted" }[s] || s;
  return h("span", { class: `chip ${cls}` }, label);
}

/* file URL inside a visit folder; raw files carry the short-lived signed token the detail endpoint returned */
function visitFile(v, rel, raw = true) {
  if (!rel) return null;
  const u = `/api/visits/${encodeURIComponent(v.id)}/file/${rel.split("/").map(encodeURIComponent).join("/")}`;
  return raw && v.file_token ? `${u}?t=${encodeURIComponent(v.file_token)}` : u;
}
function visitThumb(v, f) {  // prefer the agent's privacy-processed image (people blurred, boxes drawn)
  if (f.boxes) return visitFile(v, f.boxes, false);
  if (f.display) return visitFile(v, f.display, false);
  return v.file_token ? visitFile(v, f.file) : null;
}

/* ---------------------------------------------------------------------------------------------- steps */
function renderSteps(v, onRetry) {
  const st = v.steps || {};
  const one = k => {
    const s = st[k] || { status: "waiting" };
    return h("div", { class: `step ${s.status}`, role: "listitem", "aria-label": `${STEP_LABEL[k]}: ${s.status}` },
      h("div", { class: "step-top" }, h("span", { class: "step-ico", "aria-hidden": "true" }, STEP_ICON[s.status] || "○"),
        h("b", {}, STEP_LABEL[k]), h("span", { class: "step-st" }, s.status)),
      s.message ? h("div", { class: "step-msg" }, s.message) : null,
      s.status === "failed" && onRetry && k !== "uploading" ? h("button", { class: "btn small ghost", type: "button", onclick: () => onRetry([k]) }, "Retry") : null);
  };
  return h("div", { class: "stepper", role: "list", "aria-label": "Processing steps" },
    one("uploading"), h("span", { class: "step-arrow", "aria-hidden": "true" }, "→"), one("extracting"), h("span", { class: "step-arrow", "aria-hidden": "true" }, "→"),
    h("div", { class: "step-par" }, one("images"), one("audio"), one("video")), h("span", { class: "step-arrow", "aria-hidden": "true" }, "→"),
    one("combining"), h("span", { class: "step-arrow", "aria-hidden": "true" }, "→"), one("saved"));
}

/* ---------------------------------------------------------------------------------------------- results */
function renderVisitResult(v) {
  const r = v.result || {};
  const wrap = h("div", { class: "stack" });
  const media = { video: null, audio: null };
  const seek = (t, which = "video") => {
    const el = media[which] || media.video;
    if (!el) { toast("Playback needs a researcher key (recordings can contain people and voices).", true); return; }
    el.currentTime = Math.max(0, t || 0); el.play().catch(() => {}); el.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  // overall
  const o = r.overall;
  const shot = v.screenshot ? (v.file_token && !r.screenshot_blurred ? `${v.screenshot}?t=${encodeURIComponent(v.file_token)}` : v.screenshot) : null;
  const ov = h("section", { class: "card overall" + (v.danger ? " is-danger" : "") });
  const title = o ? (spName(o) || o.headline || (o.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN" ? "Unfamiliar pattern" : "No species detected")) :
    (v.status === "processing" ? "Analysing…" : v.status === "failed" ? `Analysis failed${v.error ? `: ${v.error}` : ""}` : spName(v) || NA);
  const others = o ? (o.species_list || []).filter(s => s.taxon_id !== o.taxon_id) : [];
  ov.append(h("div", { class: "overall-grid" },
    h("div", { class: "shot" }, shot ? h("img", { src: shot, alt: `Main screenshot of ${v.folder}`, loading: "lazy", onerror: e => { e.target.replaceWith(h("div", { class: "noimg" }, "Screenshot needs a researcher key")); } }) : h("div", { class: "noimg" }, "No screenshot")),
    h("div", { class: "stack" },
      h("div", { class: "row" }, h("h2", { class: "big" }, title), dangerBadge(v.danger), o && o.decision ? cat(o.decision) : null),
      o && o.species && o.common ? h("div", { class: "muted" }, h("i", {}, o.species)) : null,
      kv({ "Confidence": o ? conf(o.confidence) : NA,
        ...(o && o.max_visible != null ? { [`${spName(o)} visible`]: visibleText(o.max_visible, o.max_visible_at_s) } : {}),
        ...(o && o.max_animals_visible != null ? { "Animals visible": visibleText(o.max_animals_visible, o.max_animals_at_s) } : {}),
        "Source": v.source === "live" ? "Live camera" : "Uploaded video",
        [v.source === "live" ? "Arrived" : "Uploaded at"]: fmt.dt(v.started_at), "Duration": v.duration_s != null ? fmtSec(v.duration_s) : NA,
        "Has audio": v.has_audio == null ? "—" : v.has_audio ? "Yes" : "No", "Method": o ? (o.method || "—") : "—" }),
      others.length ? h("div", { class: "small" }, "Also in this video: ", others.map(s => `${spName(s)} (${s.frames} frame(s), ${visibleText(s.max_visible, s.max_visible_at_s)}, best ${fmt.p(s.best_confidence, 0)})`).join(" · ")) : null,
      o && o.message ? h("div", { class: "note" + (o.needs_review ? " warn" : "") }, o.message) : null,
      o && o.observation_id ? h("div", { class: "faint" }, "Full multimodal record: ", obsLink(o.observation_id), o.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN" ? [" · listed in ", h("a", { href: "#/discovery" }, "Unknown discovery")] : null) : null)));
  if (o) {
    const why = h("details", { class: "why" }, h("summary", {}, "Why this species?"));
    why.append(o.narration ? h("p", {}, o.narration) : h("p", { class: "muted" }, "No explanation was returned for this result."));
    if ((o.reasons || []).length) why.append(h("ul", {}, o.reasons.map(x => h("li", {}, x))));
    if (o.fusion && o.fusion.available) why.append(h("div", { class: "faint" }, `Fusion weights: ${Object.entries(o.fusion.weights || {}).map(([k, w]) => `${k} ${fmt.p(w, 0)}`).join(", ") || "—"}`));
    if ((o.missing || []).length) why.append(h("div", { class: "faint" }, "Missing inputs: " + o.missing.join(", ")));
    ov.append(why);
    if (o.needs_review && (o.candidates || []).length) {
      ov.append(h("div", { class: "review" }, h("b", {}, "Needs review: all candidates"),
        table([{ label: "Candidate", render: c => h("a", { href: `#/species/${c.taxon_id}` }, spName(c) || c.taxon_id) },
          { label: "Note", render: c => c.review_reason || "—" },
          { label: "Images", render: c => c.inputs.images ? `${c.inputs.images.frames} frame(s), best ${fmt.p(c.inputs.images.best_confidence, 0)}` : "—" },
          { label: "Audio", render: c => c.inputs.audio ? fmt.p(c.inputs.audio.confidence, 0) : "—" },
          { label: "Video", render: c => c.inputs.video ? `${c.inputs.video.frames} frame(s), best ${fmt.p(c.inputs.video.best_confidence, 0)}` : "—" },
          { label: "Fusion", render: c => c.inputs.fusion ? fmt.p(c.inputs.fusion.confidence, 0) : "—" }], o.candidates)));
    }
  }
  wrap.append(ov);

  // player (the original file, untouched)
  if (r.video_file) {
    if (v.file_token) {
      media.video = h("video", { controls: true, preload: "metadata", src: visitFile(v, r.video_file), class: "player" });
      wrap.append(card("Recording", media.video, h("span", { class: "faint" }, "click a frame, window or detection to jump to that moment")));
    } else wrap.append(h("div", { class: "note" }, "Playback and downloads need a researcher key: recordings can contain people and voices."));
  }

  const g = h("div", { class: "grid g3 results-grid" });
  // images
  const im = r.images, ex = r.extraction || {};
  const imgBody = h("div", { class: "stack" });
  const imgStep = (v.steps || {}).images || {};
  if (im && (im.frames || []).length) {
    imgBody.append(h("div", { class: "gallery" }, im.frames.map(f => {
      const src = visitThumb(v, f);
      return h("button", { class: "frame", type: "button", onclick: () => seek(f.time_s), title: `Jump to ${fmtSec(f.time_s)}` },
        src ? h("img", { src, alt: `Frame at ${fmtSec(f.time_s)}`, loading: "lazy" }) : h("div", { class: "noimg" }, "frame"),
        h("div", { class: "frame-meta" }, h("span", { class: "mono" }, fmtSec(f.time_s)),
          h("b", {}, frameLabel(f)),
          f.status === "completed" ? h("span", {}, conf(f.confidence)) : null),
        f.counts && f.counts.total ? h("div", { class: "frame-count small" }, f.counts.text) : null);
    })));
    const sp = im.species || [];
    imgBody.append(sp.length ? h("div", { class: "small" }, "Named in frames: ", sp.map(s => `${spName(s)} (${s.count}, best ${fmt.p(s.best_confidence, 0)})`).join(" · "))
      : h("div", { class: "note" }, im.frames.some(f => f.status === "completed" && nAnimals(f) > 0 && f.animal_confirmed !== false) ? ANIMAL_UNCERTAIN : NO_ANIMAL));
  } else {
    imgBody.append(h("div", { class: "note" }, imgStep.message || (ex.images && !ex.images.length ? "No clear image found" : imgStep.status === "processing" ? "Analysing frames…" : NA)));
    if ((ex.images || []).length && v.file_token) imgBody.append(h("div", { class: "gallery" }, ex.images.map(f => h("button", { class: "frame", type: "button", onclick: () => seek(f.time_s) },
      h("img", { src: visitFile(v, f.file), alt: `Frame at ${fmtSec(f.time_s)}`, loading: "lazy" }), h("div", { class: "frame-meta" }, h("span", { class: "mono" }, fmtSec(f.time_s)))))));
  }
  if (ex.frames) imgBody.append(h("div", { class: "faint" }, `${ex.frames.kept} clear of ${ex.frames.candidates} sampled · ${ex.frames.blurred} blurred · ${ex.frames.dark} dark · ${ex.frames.near_duplicates} near-duplicates skipped`));
  g.append(card("Images", imgBody));

  // audio
  const au = r.audio;
  const auBody = h("div", { class: "stack" });
  if (au && au.status === "completed") {
    if (au.file && v.file_token) { media.audio = h("audio", { controls: true, preload: "metadata", src: visitFile(v, au.file) }); auBody.append(media.audio); }
    if (au.spectrogram) auBody.append(h("img", { class: "spec", src: visitFile(v, au.spectrogram, false), alt: "Spectrogram of the audio track", loading: "lazy" }));
    auBody.append(h("div", { class: "row" }, h("b", {}, spName(au) || au.message || "No species detected from audio"), au.decision ? cat(au.decision) : null,
      au.species ? h("span", {}, conf(au.confidence)) : null));
    const bio = (au.windows || []).filter(w => w.biological);
    if (bio.length) auBody.append(h("div", { class: "windows" }, bio.slice(0, 40).map(w => h("button", { class: "win", type: "button", onclick: () => seek(w.start, media.audio ? "audio" : "video"), title: `Jump to ${fmtSec(w.start)}` },
      h("span", { class: "mono" }, `${fmtSec(w.start)}–${fmtSec(w.end)}`), " ", spName(w) || (w.category ? CAT_LABEL[w.category] : w.environment || "sound")))));
    auBody.append(h("div", { class: "faint" }, `${au.biological_windows} of ${(au.windows || []).length} windows contain biological sound`));
  } else {
    auBody.append(h("div", { class: "note" }, (au && au.message) || ((v.steps || {}).audio || {}).message || (v.has_audio === false ? "No audio found in this video" : NA)));
  }
  g.append(card("Audio", auBody));

  // video timeline (frames across the whole video, analysed as photos)
  const vd = r.video;
  const vdBody = h("div", { class: "stack" });
  const dur = (ex.probe && ex.probe.duration_s) || v.duration_s || 0;
  if (vd && vd.status === "completed") {
    const track = h("div", { class: "timeline", role: "group", "aria-label": "Detection timeline" });
    (vd.detections || []).forEach(s => {
      const left = dur ? (100 * s.start_s / dur) : 0, width = dur ? Math.max(1.5, 100 * (s.end_s - s.start_s + 1) / dur) : 2;
      track.append(h("button", { class: "seg", type: "button", style: { left: `${left}%`, width: `${Math.min(100 - left, width)}%` }, title: `${spName(s)} ${fmtSec(s.start_s)}–${fmtSec(s.end_s)}`, onclick: () => seek(s.start_s) }));
    });
    (vd.timeline || []).forEach(f => track.append(h("i", { class: `tick ${f.decision === "KNOWN_SPECIES" ? "k" : f.status === "unclear" ? "u" : ""}`, style: { left: `${dur ? 100 * f.time_s / dur : 0}%` } })));
    vdBody.append(track, h("div", { class: "row between faint" }, h("span", {}, "0:00"), h("span", {}, fmtSec(dur))));
    vdBody.append((vd.detections || []).length ? h("ul", { class: "seglist" }, vd.detections.map(s => h("li", {}, h("button", { class: "linkish", type: "button", onclick: () => seek(s.start_s) },
      `${spName(s)} · ${fmtSec(s.start_s)}–${fmtSec(s.end_s)} · ${s.frames} frame(s), best ${fmt.p(s.max_confidence, 0)}`)))) : h("div", { class: "note" }, (vd.summary && vd.summary.message) || "No species detected"));
    const vs = vd.summary;
    if (vs) {
      (vs.species || []).forEach(s => vdBody.append(h("div", { class: "small" }, h("b", {}, spName(s)), ` · named in ${s.frames} frame(s) · ${visibleText(s.max_visible, s.max_visible_at_s)} · best ${fmt.p(s.best_confidence, 0)}`)));
      vdBody.append(h("div", { class: "small" }, `Animals detected in ${vs.frames_with_animals} of ${vs.frames_analysed} frames · ${visibleText(vs.max_animals_visible, vs.max_animals_at_s)}`));
      if (vs.busiest_frame && vs.busiest_frame.counts) vdBody.append(h("div", { class: "small" }, h("button", { class: "linkish", type: "button", onclick: () => seek(vs.busiest_frame.time_s) }, `Busiest frame (${fmtSec(vs.busiest_frame.time_s)})`), `: ${vs.busiest_frame.counts.text}`));
      if ((vs.review || []).length) vdBody.append(h("div", { class: "note warn" }, "Needs review: ", vs.review.map(s => h("button", { class: "linkish", type: "button", onclick: () => seek(s.first_s) }, `${spName(s)} at ${fmtSec(s.first_s)} (${s.review_reason}, best ${fmt.p(s.best_confidence, 0)})`))));
      if ((vs.reasons || []).length) vdBody.append(h("details", { class: "why" }, h("summary", {}, "Evidence"), h("ul", {}, vs.reasons.map(x => h("li", {}, x)))));
    }
    vdBody.append(h("div", { class: "faint" }, vd.method || ""));
  } else vdBody.append(h("div", { class: "note" }, (vd && vd.message) || ((v.steps || {}).video || {}).message || NA));
  g.append(card("Video", vdBody));
  wrap.append(g);

  // behaviour slot
  const b = r.behaviour || { status: "not_connected" };
  const bBody = h("div", { class: "stack" });
  if (b.status === "not_connected") bBody.append(h("div", { class: "note" }, "Behaviour analysis not connected yet"));
  else if (b.status === "processing") bBody.append(loading("Behaviour analysis running…"));
  else if (b.status === "failed") bBody.append(h("div", { class: "note warn" }, b.explanation || "Behaviour analysis failed"));
  else {
    bBody.append(kv({ "Primary behaviour": b.primaryBehaviour || NA, "Confidence": conf(b.confidence), "Explanation": b.explanation || NA }));
    if ((b.segments || []).length) bBody.append(h("ul", { class: "seglist" }, b.segments.map(s => h("li", {}, h("button", { class: "linkish", type: "button", onclick: () => seek(s.startSec) },
      `${fmtSec(s.startSec)}–${fmtSec(s.endSec)} · ${s.behaviour} · ${conf(s.confidence)}`)))));
  }
  wrap.append(card("Behaviour", bBody));
  return wrap;
}

/* poll a visit until it stops processing; calls onUpdate(visit) each time */
async function pollVisit(id, onUpdate, isAlive = () => true) {
  for (;;) {
    if (!isAlive()) return null;
    let v;
    try { v = await API.get(`/api/visits/${encodeURIComponent(id)}`); }
    catch (e) { if (e.status === 404) throw e; await new Promise(r => setTimeout(r, 3000)); continue; }
    onUpdate(v);
    if (!["processing", "recording"].includes(v.status)) return v;
    await new Promise(r => setTimeout(r, 1500));
  }
}
