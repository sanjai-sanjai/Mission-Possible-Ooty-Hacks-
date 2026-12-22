/* Tab 8: Live camera (continuous detection, visits, alarm) + the upload box (a video, or photos and/or a sound). */
"use strict";

const PERM_TEXT = { unknown: ["Camera off", ""], granted: ["Camera permission granted", "ok"], denied: ["Camera permission denied: allow it in the browser's site settings", "bad"],
  "no-device": ["No camera found", "bad"], "in-use": ["The camera is being used by another app", "bad"], unsupported: ["This browser cannot open a camera here", "bad"],
  disconnected: ["The camera was disconnected", "bad"], error: ["The camera could not be opened", "bad"] };
const CONN_TEXT = { idle: ["Not analysing", ""], ok: ["Connected", "ok"], busy: ["Server busy, skipping a frame", "warn"], offline: ["Server unreachable, retrying", "bad"],
  error: ["Analysis error, retrying", "bad"], key: ["A researcher key is needed", "bad"] };

PAGES.live = {
  title: "Live camera",
  async render(root) {
    root.append(h("h1", {}, "Live camera"),
      h("p", { class: "lede" }, "While the camera is on, every frame sent is identified by the same trained models and decision rules used for uploads. " +
        "A visit starts at the first detection: a screenshot is taken and video with sound is recorded until the animal has been away for the absence time. " +
        "Then the visit is saved to History and analysed in the background. Unfamiliar patterns are also listed in Unknown discovery."));
    let st;
    try { st = await API.get("/api/settings"); } catch (e) { root.append(errorBox(e)); return; }
    const S = st.settings;
    if (!st.models.image.available) root.append(h("div", { class: "note warn" }, `Live species detection is not available yet: the image model is not trained (missing: ${st.models.image.missing.join(", ")}). ` +
      "The camera preview still works; results will show 'Not available' until training finishes."));
    if (!API.key()) root.append(h("div", { class: "note warn" }, "The live camera and video uploads need a researcher key (use the API key button at the top right). Reading History and Species info needs no key."));

    const grid = h("div", { class: "grid live-grid" });
    root.append(grid);

    /* ---------------- camera panel */
    const camSel = h("select", { "aria-label": "Camera" }), micSel = h("select", { "aria-label": "Microphone" });
    const camBtn = h("button", { class: "btn", type: "button" });
    const micBtn = h("button", { class: "btn ghost", type: "button", "aria-pressed": "true" });
    const permChip = h("span", { class: "chip" }), connChip = h("span", { class: "chip" }), latChip = h("span", { class: "chip" });
    const stage = h("div", { class: "live-stage" });
    const overlay = h("canvas", { class: "live-overlay", "aria-hidden": "true" });
    const label = h("div", { class: "live-label", "aria-live": "polite" });
    const rec = h("div", { class: "rec", hidden: true }, h("span", { class: "rec-dot" }), h("span", { class: "rec-t mono" }, "0:00"));
    const placeholder = h("div", { class: "live-off" }, "Camera off");
    stage.append(placeholder, overlay, label, rec);
    Live.mount(stage);

    const fillDevices = async () => {
      const { cams, mics } = await Live.devices();
      camSel.replaceChildren(...(cams.length ? cams.map((d, i) => h("option", { value: d.deviceId }, d.label || `Camera ${i + 1}`)) : [h("option", { value: "" }, "Default camera")]));
      micSel.replaceChildren(...(mics.length ? mics.map((d, i) => h("option", { value: d.deviceId }, d.label || `Microphone ${i + 1}`)) : [h("option", { value: "" }, "Default microphone")]));
      if (Live.camId) camSel.value = Live.camId;
      if (Live.micId) micSel.value = Live.micId;
    };
    await fillDevices().catch(() => {});
    camSel.onchange = () => { Live.camId = camSel.value; if (Live.on && !Live.visit) Live.start().catch(e => toast(e.message, true)); };
    micSel.onchange = () => { Live.micId = micSel.value; if (Live.on && !Live.visit) Live.start().catch(e => toast(e.message, true)); };
    camBtn.onclick = async () => {
      camBtn.disabled = true;
      try { if (Live.on) await Live.stop(); else { await Live.start(); await fillDevices(); } }
      catch (e) { toast(PERM_TEXT[Live.perm] ? PERM_TEXT[Live.perm][0] : String(e.message || e), true); }
      finally { camBtn.disabled = false; }
    };
    micBtn.onclick = () => Live.setMic(!Live.mic);

    const sessionList = h("div", { class: "stack" });
    const draw = () => {
      camBtn.textContent = Live.on ? "Turn camera off" : "Turn camera on";
      micBtn.textContent = Live.mic ? "Microphone on" : "Microphone off"; micBtn.setAttribute("aria-pressed", String(Live.mic));
      const [pt, pc] = PERM_TEXT[Live.perm] || [Live.perm, ""]; permChip.textContent = pt; permChip.className = `chip ${pc}`;
      const [ct, cc] = CONN_TEXT[Live.conn] || [Live.conn, ""]; connChip.textContent = ct; connChip.className = `chip ${cc}`;
      latChip.textContent = Live.latency ? `Analysis ${fmt.ms(Live.latency)}` : "Analysis —";
      placeholder.hidden = Live.on;
      rec.hidden = !Live.visit;
      if (Live.visit) rec.querySelector(".rec-t").textContent = `REC ${fmtSec(Live.recSeconds())}`;
      const r = Live.lastResult;
      label.replaceChildren();
      if (Live.on && r) {
        if (r.status === "not_available") label.append(h("b", {}, "Not available"), h("span", {}, " image model not trained"));
        else if (r.status === "failed") label.append(h("b", {}, "Analysis failed"), h("span", {}, ` ${r.error || ""}`));
        else {
          const name = r.decision === "KNOWN_SPECIES" ? (r.common || r.species) : r.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN" ? "Unfamiliar pattern" :
            PRESENT(r) ? ANIMAL_UNCERTAIN : NO_ANIMAL;
          label.append(h("b", {}, name), r.decision === "KNOWN_SPECIES" ? h("span", {}, ` ${fmt.p(r.confidence, 0)}`) : "", r.dangerous ? h("span", { class: "danger-badge" }, "⚠ Dangerous") : "",
            r.counts && r.counts.total ? h("span", { class: "live-count" }, r.counts.text) : "");
        }
      }
      drawBoxes(overlay, Live.video, Live.on ? r : null);
      sessionList.replaceChildren(...(Live.sessionVisits.length ? Live.sessionVisits.slice(0, 8).map(s => h("div", { class: "row between small" },
        h("a", { href: `#/history/${s.id}` }, s.folder || s.id), h("span", { class: "chip" }, s.status))) : [h("div", { class: "faint" }, "No visits in this session yet.")]));
      if (Live.uploads) sessionList.prepend(h("div", { class: "faint" }, `Saving ${Live.uploads} recording(s) in the background…`));
    };
    const unsub = Live.sub(draw);
    const rz = new ResizeObserver(() => draw()); rz.observe(stage);
    root._cleanup = () => { unsub(); rz.disconnect(); };
    $("#view")._cleanup = root._cleanup;
    draw();

    grid.append(card("Camera", h("div", { class: "stack" },
      h("div", { class: "row" }, camBtn, micBtn, h("label", { class: "inline" }, "Camera", camSel), h("label", { class: "inline" }, "Microphone", micSel)),
      h("div", { class: "row" }, permChip, connChip, latChip),
      stage,
      h("div", { class: "faint" }, `A visit ends after ${S.absence_timeout_s} s without the animal; a frame is analysed about every ${S.live_interval_s} s (after the previous answer). ` +
        "Boxes are drawn only when the detector returned one. People in frames are blurred in saved screenshots."))),
      h("div", { class: "stack" }, card("Visits this session", sessionList, h("a", { href: "#/history", class: "small" }, "History →")), settingsCard(st)));

    /* ---------------- upload */
    root.append(h("h2", { class: "section-title" }, "Upload a video, photos or a sound recording"));
    root.append(uploadBox(S, st.video_types));
  },
};

function drawBoxes(cv, video, r) {
  const W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W; cv.height = H;
  const g = cv.getContext("2d");
  g.clearRect(0, 0, W, H);
  if (!r || r.status !== "completed" || !video || !video.videoWidth) return;
  // the video is letter-boxed inside the stage (object-fit: contain)
  const vr = video.videoWidth / video.videoHeight, sr = W / H;
  const dw = vr > sr ? W : H * vr, dh = vr > sr ? W / vr : H, ox = (W - dw) / 2, oy = (H - dh) / 2;
  for (const a of r.animals || []) {
    if (!a.bbox) continue;
    const [x, y, w, hh] = a.bbox;
    const known = a.category === "KNOWN_SPECIES";
    g.strokeStyle = known ? (r.dangerous && a.taxon_id === r.taxon_id ? "#dc3c3d" : "#66c08a") : a.group === "unfamiliar" ? "#b892ff" : "#e76624"; g.lineWidth = 2;
    g.strokeRect(ox + x * dw, oy + y * dh, w * dw, hh * dh);
    // "Tiger 2": the per-picture label from the server (services/counting.py); never a name the decision did not give
    const txt = `${a.label || (known ? (a.common || a.species) : CAT_LABEL[a.category] || "animal")}${known && a.confidence != null ? " " + fmt.p(a.confidence, 0) : ""}`;
    g.font = "600 13px system-ui, sans-serif";
    const tw = g.measureText(txt).width + 10;
    g.fillStyle = "rgba(11,15,13,.85)"; g.fillRect(ox + x * dw, Math.max(0, oy + y * dh - 20), tw, 20);
    g.fillStyle = "#efefef"; g.fillText(txt, ox + x * dw + 5, Math.max(14, oy + y * dh - 6));
  }
}

function settingsCard(st) {
  const S = st.settings, R = st.ranges;
  const num = (k, lab, step = 1) => h("label", {}, lab, h("input", { type: "number", name: k, value: S[k] ?? "", step, min: R[k] ? R[k][0] : null, max: R[k] ? R[k][1] : null }));
  const f = h("form", { class: "stack" },
    h("div", { class: "form-grid" }, num("absence_timeout_s", "Absence time to end a visit (s)"), num("live_interval_s", "Seconds between analysed frames", 0.5),
      num("upload_max_mb", "Upload size limit (MB)"), num("video_max_images", "Clear frames kept per video"),
      h("label", {}, "Camera latitude (optional)", h("input", { type: "number", name: "camera_lat", value: S.camera_lat ?? "", step: "any", min: -90, max: 90 })),
      h("label", {}, "Camera longitude (optional)", h("input", { type: "number", name: "camera_lon", value: S.camera_lon ?? "", step: "any", min: -180, max: 180 }))),
    h("div", { class: "faint" }, "The location, if set, is used by the existing ecological plausibility check for visits; it is never shown publicly for sensitive species."),
    h("div", { class: "row end" }, h("button", { class: "btn small", type: "submit" }, "Save settings")));
  f.onsubmit = async e => {
    e.preventDefault();
    const patch = {};
    for (const el of f.querySelectorAll("input")) patch[el.name] = el.value === "" ? null : Number(el.value);
    try { await API.json("/api/settings", patch, "PUT"); toast("Settings saved"); Live.loadSettings().catch(() => {}); }
    catch (err) { toast(err.status === 403 || err.status === 401 ? "Saving settings needs a researcher key" : String(err.message), true); }
  };
  return card("Camera & video settings", f);
}

/* ---------------------------------------------------------------------------------- the upload box */
const IMAGE_TYPES = [".jpg", ".jpeg", ".png", ".webp"], AUDIO_TYPES = [".mp3", ".wav", ".m4a", ".ogg", ".oga"];
const MAX_PHOTOS = 6;
const extOf = f => "." + (f.name.split(".").pop() || "").toLowerCase();

/* Headline of an analysed photo/sound observation: the species, or one of the three standard messages. As for videos,
   the photo decides whether an animal is there when a photo was given; a sound counts only when there is no photo. */
function mediaHeadline(d) {
  const o = d.observation;
  if (o.status === "failed") return { title: "Analysis failed", note: o.error || "the analysis did not finish", tone: "bad" };
  if (o.decision === "KNOWN_SPECIES") return { title: fmt.sp(o), tone: "ok" };
  const hasPhoto = (d.media || []).some(m => m.kind === "image");
  const seen = (d.detections || []).some(x => x.detector_label && x.detector_label !== "whole_frame");
  const heard = (d.events || []).some(e => e.category && e.category !== "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION");
  const animal = hasPhoto ? seen : heard;
  const notes = [];
  if (hasPhoto && !seen && heard) notes.push("the sound has a biological pattern the models could not name");
  if (o.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN") notes.push("unfamiliar pattern: listed in the Unknown discovery tab for expert review");
  return { title: animal ? ANIMAL_UNCERTAIN : NO_ANIMAL, note: notes.join("; "), tone: animal ? "warn" : "" };
}

function mediaResult(d) {
  const o = d.observation, s = d.summary || {};
  const hd = mediaHeadline(d);
  const preds = (d.predictions || []).filter(p => p.modality === "image" || p.modality === "audio");
  const own = preds.map(p => h("div", { class: "row between small" },
    h("span", {}, h("b", {}, p.modality === "image" ? "Photo" : "Sound"), " ", cat(p.category),
      p.category === "KNOWN_SPECIES" && p.top && p.top[0] ? ` ${p.top[0].common || p.top[0].name}` : ""),
    h("span", { class: "num" }, p.confidence == null ? "—" : `own score ${fmt.p(p.confidence, 0)}`)));
  const f = s.fused;
  return h("div", { class: "stack" },
    h("div", { class: "row between" }, h("h2", {}, hd.title, " ", o.decision === "KNOWN_SPECIES" ? h("span", { class: "chip ok" }, fmt.p(o.confidence, 0)) : ""),
      h("a", { href: `#/obs/${encodeURIComponent(o.id)}` }, "Open full analysis →")),
    hd.note ? h("div", { class: `note ${hd.tone || ""}` }, hd.note) : null,
    card("Each input's own result", h("div", { class: "stack" }, own.length ? own : empty("No photo or sound result was produced."),
      f && f.available ? h("div", { class: "faint" }, `Combined by the existing fusion (${(f.modalities || []).join(" + ")}): ` +
        `${(f.top && f.top[0]) ? (f.top[0].common || f.top[0].name) + " " + fmt.p(f.top[0].probability, 0) : "—"}` +
        (f.conflict && f.conflict.conflict ? ` · conflict: ${f.conflict.reason}` : "")) :
        h("div", { class: "faint" }, preds.length > 1 ? `Not combined by fusion (${(f && f.reason) || ((s.reasons || []).some(x => String(x).includes("fusion unavailable")) ? "no fusion model is active" : "no biological evidence to combine")}); ` +
          "the decision above comes from the inputs' own results." : ""))),
    h("div", { class: "grid g2" }, ...preds.map(predictionCard)));
}

function uploadBox(S, types) {
  const box = h("section", { class: "card upload" });
  const accept = [...types, ...IMAGE_TYPES, ...AUDIO_TYPES, "video/*", "image/jpeg", "image/png", "image/webp", "audio/*"].join(",");
  const input = h("input", { type: "file", accept, multiple: true, class: "visually-hidden", id: "video-file" });
  const drop = h("label", { class: "dropzone", for: "video-file", tabindex: 0 }, h("b", {}, "Choose a video, photos or a sound recording, or drop them here"),
    h("span", { class: "faint" }, `Video: MP4, MOV, WebM or AVI, with or without sound · Photos: JPG, PNG or WebP (up to ${MAX_PHOTOS}) · ` +
      `Sound: MP3, WAV, M4A or OGG · photos and a sound together are analysed as one observation · up to ${S.upload_max_mb} MB per file`));
  const body = h("div", { class: "stack" });
  box.append(input, drop, body);
  let xhr = null, visit = null, alive = true, objUrl = null, objUrls = [];

  const reset = async (deleteUploaded = true) => {
    if (xhr) { xhr.abort(); xhr = null; }
    if (deleteUploaded && visit && visit.status === "uploaded") { try { await API.req(`/api/visits/${visit.id}`, { method: "DELETE" }); } catch (e) { /* already gone */ } }
    visit = null; if (objUrl) URL.revokeObjectURL(objUrl); objUrl = null;
    objUrls.forEach(u => URL.revokeObjectURL(u)); objUrls = [];
    body.replaceChildren(); drop.hidden = false; input.value = "";
  };
  const pick = () => input.click();
  drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
  drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files.length) chooseFiles(e.dataTransfer.files); });
  input.onchange = () => { if (input.files.length) chooseFiles(input.files); };
  const fail = msg => body.replaceChildren(h("div", { class: "state error", role: "alert" }, msg));

  /* route the chosen files: one video on its own, or photos and/or one sound */
  async function chooseFiles(list) {
    const files = Array.from(list);
    const vids = files.filter(f => types.includes(extOf(f))), imgs = files.filter(f => IMAGE_TYPES.includes(extOf(f))),
      auds = files.filter(f => AUDIO_TYPES.includes(extOf(f)));
    const other = files.filter(f => !vids.includes(f) && !imgs.includes(f) && !auds.includes(f));
    await reset();
    if (other.length) return fail(`${other.map(f => f.name).join(", ")}: unsupported file type. Upload a video (MP4, MOV, WebM, AVI), photos (JPG, PNG, WebP) or a sound (MP3, WAV, M4A, OGG).`);
    if (vids.length) return files.length === 1 ? choose(vids[0]) : fail("Upload a video on its own, one at a time (photos and sounds are uploaded without a video).");
    if (imgs.length > MAX_PHOTOS) return fail(`At most ${MAX_PHOTOS} photos at a time.`);
    if (auds.length > 1) return fail("One sound recording at a time.");
    return chooseMedia(imgs, auds[0] || null);
  }

  async function chooseMedia(imgs, aud, allowDuplicate = false) {
    const all = [...imgs, ...(aud ? [aud] : [])];
    const big = all.find(f => f.size > S.upload_max_mb * 2 ** 20);
    if (big) return fail(`${big.name} is ${fmtBytes(big.size)}, above the ${S.upload_max_mb} MB limit.`);
    if (!API.key()) return fail("Uploading needs a researcher key: use the API key button at the top right.");
    drop.hidden = true;
    objUrls = all.map(f => URL.createObjectURL(f));
    const thumbs = h("div", { class: "row" }, ...imgs.map((f, i) => h("img", { src: objUrls[i], alt: f.name, style: { maxWidth: "140px", maxHeight: "110px", objectFit: "cover", borderRadius: "6px" } })));
    const player = aud ? h("audio", { controls: true, preload: "metadata", src: objUrls[objUrls.length - 1], style: { width: "100%" } }) : null;
    const what = imgs.length && aud ? "One observation: photo + sound (each input's own score is shown next to the combined decision)" :
      imgs.length ? (imgs.length > 1 ? `${imgs.length} photos of one observation` : "Photo") : "Sound recording";
    const meta = kv({ "Photos": imgs.length ? imgs.map(f => f.name).join(", ") : "none", "Sound": aud ? aud.name : "none",
      "Size": fmtBytes(all.reduce((a, f) => a + f.size, 0)), "Analysed as": what });
    const prog = h("progress", { max: 100, value: 0, "aria-label": "Upload progress" });
    const progTxt = h("span", { class: "faint" }, "Ready");
    const analyseBtn = h("button", { class: "btn", type: "button" }, "Analyse");
    const cancelBtn = h("button", { class: "btn ghost", type: "button" }, "Cancel");
    const replaceBtn = h("button", { class: "btn ghost", type: "button" }, "Replace files");
    const out = h("div", { class: "stack" });
    body.replaceChildren(h("div", { class: "grid g2" }, h("div", { class: "stack" }, imgs.length ? thumbs : null, player),
      h("div", { class: "stack" }, meta, h("div", { class: "row" }, prog, progTxt), h("div", { class: "row" }, analyseBtn, cancelBtn, replaceBtn))), out);
    cancelBtn.onclick = () => reset();
    replaceBtn.onclick = () => { reset().then(pick); };
    const run = async (dup) => {
      analyseBtn.disabled = true;
      const fd = new FormData();
      imgs.forEach(f => fd.append("images", f, f.name));
      if (aud) fd.append("audio", aud, aud.name);
      if (dup) fd.append("allow_duplicate", "true");
      let r;
      try {
        r = await new Promise((res, rej) => {
          xhr = new XMLHttpRequest();
          xhr.open("POST", "/api/observations");
          xhr.setRequestHeader("X-API-Key", API.key());
          xhr.upload.onprogress = e => { if (e.lengthComputable) { prog.value = 100 * e.loaded / e.total; progTxt.textContent = `Uploading ${fmt.p(e.loaded / e.total, 0)}`; } };
          xhr.onload = () => { let j = null; try { j = JSON.parse(xhr.responseText); } catch (e) { /* not json */ }
            if (xhr.status >= 200 && xhr.status < 300) res(j); else rej(new ApiError(xhr.status, xhr.statusText, j && j.detail)); };
          xhr.onerror = () => rej(new ApiError(0, "The ECHOES service is not reachable."));
          xhr.onabort = () => rej(new ApiError(0, "Upload cancelled"));
          xhr.send(fd);
        });
      } catch (e) {
        xhr = null;
        if (e.message === "Upload cancelled") return;
        const det = e.body;
        if (e.status === 409 && det && det.duplicates) {
          out.replaceChildren(h("div", { class: "note warn" }, "These files were already analysed. ",
            h("button", { class: "btn small", type: "button", onclick: () => run(true) }, "Analyse again anyway")));
          analyseBtn.disabled = false; progTxt.textContent = ""; return;
        }
        const why = det && det.issues ? `${det.file}: ${det.issues.join("; ")}` : typeof det === "string" ? det : (e.message || "upload failed");
        out.replaceChildren(h("div", { class: "state error", role: "alert" }, h("b", {}, "Analysis failed: "), why));
        analyseBtn.disabled = false; progTxt.textContent = ""; return;
      }
      xhr = null;
      prog.value = 100; progTxt.textContent = "Analysing…";
      out.replaceChildren(loading("Analysing with the trained models…"));
      try {
        const j = await pollJob(r.job_id, jj => { progTxt.textContent = jj.message || "Analysing…"; });
        const d = await API.get(`/api/observations/${encodeURIComponent(r.observation_id)}`);
        if (j.status !== "completed" && d.observation.status !== "failed") d.observation = Object.assign({}, d.observation, { status: "failed", error: j.error || `the analysis job ${j.status}` });
        progTxt.textContent = "Done";
        out.replaceChildren(mediaResult(d));
      } catch (e) { out.replaceChildren(h("div", { class: "state error", role: "alert" }, h("b", {}, "Analysis failed: "), String(e.message || e))); }
    };
    analyseBtn.onclick = () => run(allowDuplicate);
  }

  async function choose(file) {
    await reset();
    const ext = extOf(file);
    if (!types.includes(ext)) { body.replaceChildren(h("div", { class: "state error" }, `${file.name}: unsupported file type. Upload an MP4, MOV, WebM or AVI video.`)); return; }
    if (file.size > S.upload_max_mb * 2 ** 20) { body.replaceChildren(h("div", { class: "state error" }, `${file.name} is ${fmtBytes(file.size)}, above the ${S.upload_max_mb} MB limit.`)); return; }
    if (!API.key()) { body.replaceChildren(h("div", { class: "state error" }, "Uploading needs a researcher key: use the API key button at the top right.")); return; }
    drop.hidden = true;
    objUrl = URL.createObjectURL(file);
    const prev = h("video", { controls: true, preload: "metadata", src: objUrl, class: "player" });
    const meta = kv({ "File": file.name, "Size": fmtBytes(file.size), "Duration": "reading…", "Has audio": "checking…" });
    prev.onloadedmetadata = () => { meta.querySelectorAll("dd")[2].textContent = isFinite(prev.duration) ? fmtSec(prev.duration) : "—"; };
    const prog = h("progress", { max: 100, value: 0, "aria-label": "Upload progress" });
    const progTxt = h("span", { class: "faint" }, "Uploading…");
    const analyseBtn = h("button", { class: "btn", type: "button", disabled: true }, "Analyse video");
    const cancelBtn = h("button", { class: "btn ghost", type: "button" }, "Cancel");
    const replaceBtn = h("button", { class: "btn ghost", type: "button" }, "Replace video");
    const out = h("div", { class: "stack" });
    body.replaceChildren(h("div", { class: "grid g2" }, prev, h("div", { class: "stack" }, meta, h("div", { class: "row" }, prog, progTxt), h("div", { class: "row" }, analyseBtn, cancelBtn, replaceBtn))), out);
    cancelBtn.onclick = () => reset();
    replaceBtn.onclick = () => { reset().then(pick); };

    // upload with progress (fetch has no upload progress)
    const fd = new FormData(); fd.append("video", file, file.name);
    try {
      visit = await new Promise((res, rej) => {
        xhr = new XMLHttpRequest();
        xhr.open("POST", "/api/videos");
        if (API.key()) xhr.setRequestHeader("X-API-Key", API.key());
        xhr.upload.onprogress = e => { if (e.lengthComputable) { prog.value = 100 * e.loaded / e.total; progTxt.textContent = `Uploading ${fmt.p(e.loaded / e.total, 0)}`; } };
        xhr.onload = () => { let j = null; try { j = JSON.parse(xhr.responseText); } catch (e) { /* not json */ }
          if (xhr.status >= 200 && xhr.status < 300) res(j); else rej(new ApiError(xhr.status, (j && (typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail))) || xhr.statusText)); };
        xhr.onerror = () => rej(new ApiError(0, "The ECHOES service is not reachable."));
        xhr.onabort = () => rej(new ApiError(0, "Upload cancelled"));
        xhr.send(fd);
      });
    } catch (e) {
      if (e.message === "Upload cancelled") return;
      progTxt.textContent = ""; out.replaceChildren(errorBox(e)); return;
    } finally { xhr = null; }
    prog.value = 100; progTxt.textContent = "Uploaded";
    const dd = meta.querySelectorAll("dd");
    dd[2].textContent = fmtSec(visit.probe.duration_s); dd[3].textContent = visit.probe.has_audio ? "Yes" : "No";
    analyseBtn.disabled = false;
    analyseBtn.onclick = async () => {
      analyseBtn.disabled = true; cancelBtn.disabled = true;
      try { await API.post(`/api/visits/${visit.id}/analyse`); } catch (e) { out.replaceChildren(errorBox(e)); analyseBtn.disabled = false; return; }
      visit.status = "processing";
      follow(visit.id, out);
    };
  }

  async function follow(id, out) {
    const stepsBox = h("div"), resBox = h("div");
    out.replaceChildren(h("div", { class: "row between" }, h("h2", {}, "Progress"), h("a", { href: `#/history/${id}` }, "Open in History →")), stepsBox, resBox);
    const retry = async steps => { try { await API.json(`/api/visits/${id}/retry`, { steps }); follow(id, out); } catch (e) { toast(e.message, true); } };
    try {
      let last = "";
      await pollVisit(id, v => {
        const key = JSON.stringify([v.status, v.steps]);
        if (key === last) return;  // re-render only when something changed (keeps the player position)
        last = key;
        stepsBox.replaceChildren(renderSteps(v, retry));
        if (v.status !== "processing" || (v.result && v.result.overall)) resBox.replaceChildren(renderVisitResult(v));
      }, () => alive && location.hash.startsWith("#/live"));
    } catch (e) { out.append(errorBox(e)); }
  }
  return box;
}
