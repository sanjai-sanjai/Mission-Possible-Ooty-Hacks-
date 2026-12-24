/* Live camera: one big picture, one button, and what was seen in this session. The engine is in live.js. */
"use strict";

const PERM_TEXT = { denied: "The camera is blocked. Click the icon left of the web address and allow Camera.", "no-device": "No camera was found.", "in-use": "Another app is using the camera. Close it, then try again.",
  unsupported: "This browser cannot open a camera here.", disconnected: "The camera was disconnected.", error: "The camera could not be opened." };

/* [state, words] for the one status line under the picture */
function liveStatus() {
  if (!Live.on) return PERM_TEXT[Live.perm] ? ["bad", PERM_TEXT[Live.perm]] : null;
  if (Live.conn === "offline") return ["bad", "ECHOES is not running. Trying again."];
  if (Live.conn === "error") return ["bad", "The analysis stopped. Trying again."];
  if (Live.visit) return ["ok", "An animal is here. Recording."];
  return Live.lastResult ? ["ok", "Watching for animals"] : ["warn", "Starting"];
}

PAGES.live = {
  title: "Live camera", async render(root) {
    root.append(h("h1", {}, "Live camera"), h("p", { class: "lede" }, "ECHOES names every animal it sees, records the visit and saves it to History. Dangerous animals sound an alarm."));
    Place.find();
    const st = await API.get("/api/settings");
    if (!st.models.image.available) root.append(h("div", { class: "note warn", style: { marginBottom: "24px" } }, "The picture model is missing, so animals cannot be named yet. The camera still works."));

    const overlay = h("canvas", { class: "live-overlay", "aria-hidden": "true" }), label = h("div", { class: "live-label", "aria-live": "polite" });
    const rec = h("div", { class: "rec", hidden: true }, h("span", { class: "rec-dot" }), h("span", { class: "num" }, "0:00"));
    const start = h("button", { class: "btn big", type: "button" }, icon("camera"), "Start camera"), stop = h("button", { class: "btn ghost", type: "button" }, "Stop camera"), mic = h("button", { class: "btn ghost", type: "button" });
    const off = h("div", { class: "live-off" }, start), status = h("div", { class: "live-status", role: "status" }), stage = h("div", { class: "live-stage" }, off, overlay, label, rec);
    Live.mount(stage);
    const go = async b => { b.disabled = true; try { if (Live.on) await Live.stop(); else { await Live.start(); fillDevices(); } } catch (e) { if (!PERM_TEXT[Live.perm]) toast(String(e.message || e), true); } finally { b.disabled = false; } };
    start.onclick = () => go(start); stop.onclick = () => go(stop); mic.onclick = () => Live.setMic(!Live.mic);

    const inView = h("div", { class: "in-view", "aria-live": "polite" }), seen = h("div"), camSel = h("select"), micSel = h("select");
    const fillDevices = async () => {
      const { cams, mics } = await Live.devices(), put = (sel, list, id, word) => { sel.replaceChildren(h("option", { value: "" }, `Default ${word}`), ...list.filter(d => d.deviceId).map((d, i) => h("option", { value: d.deviceId }, d.label || `${word} ${i + 1}`))); sel.value = id || ""; };
      put(camSel, cams, Live.camId, "camera"); put(micSel, mics, Live.micId, "microphone");
    };
    fillDevices().catch(() => {});
    camSel.onchange = () => { Live.camId = camSel.value; if (Live.on && !Live.visit) Live.start().catch(e => toast(e.message, true)); };
    micSel.onchange = () => { Live.micId = micSel.value; if (Live.on && !Live.visit) Live.start().catch(e => toast(e.message, true)); };

    let shownSeen = null, shownView = null, shownPicture = null;
    const shot = h("canvas", { class: "view-shot", role: "img", "aria-label": "The last picture ECHOES looked at, with every animal coloured" });
    const draw = () => {
      off.hidden = Live.on; stop.hidden = mic.hidden = !Live.on;
      mic.textContent = Live.mic ? "Mute microphone" : "Unmute microphone";
      const s = liveStatus(); status.className = `live-status ${s ? s[0] : ""}`; status.replaceChildren(...(s ? [h("i"), s[1]] : [""]));
      rec.hidden = !Live.visit; if (Live.visit) rec.lastChild.textContent = `Recording ${fmtSec(Live.recSeconds())}`;
      const r = Live.on ? Live.lastResult : null; label.replaceChildren(); label.classList.toggle("danger", !!(r && r.dangerous && PRESENT(r)));
      if (r && r.status === "completed" && PRESENT(r)) {
        const known = r.decision === "KNOWN_SPECIES", many = r.counts && r.counts.total > 1;
        if (!many || r.dangerous) label.append(h("b", {}, known ? spName(r) : r.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN" ? "Unfamiliar animal" : ANIMAL_UNCERTAIN), many ? "Dangerous" : [known ? `${sureText(r.confidence).replace(/^o/, "O")} sure` : "", r.dangerous ? "dangerous" : ""].filter(Boolean).join(", "));
      }
      drawBoxes(overlay, Live.video, r);
      const now = !Live.on ? "" : r && r.status === "completed" ? JSON.stringify(PRESENT(r) && r.counts ? [r.counts.legend, r.counts.total] : 0) : "wait";
      if (now !== shownView) { shownView = now; inView.replaceChildren(...(!now ? [] : [h("h2", { style: { fontSize: "20px" } }, "In view now"), now === "wait" ? null : shot, (now !== "wait" && PRESENT(r) && r.counts && countList(r.counts.legend, r.counts.total)) || h("p", { class: "muted" }, now === "wait" ? "Looking" : "No animal")].filter(Boolean))); shownPicture = null; }
      if (now && now !== "wait" && r.picture && r.picture !== shownPicture) { shownPicture = r.picture; showPicture(shot, r); }
      const key = JSON.stringify([Live.sessionVisits.map(x => [x.id, x.status, x.label])]);
      if (key !== shownSeen) { shownSeen = key; seen.replaceChildren(Live.sessionVisits.length ? h("ul", { class: "seen" }, Live.sessionVisits.slice(0, 8).map(x => h("li", {}, h("a", { href: `#/history/${enc(x.id)}` }, h("b", {}, x.label || "Not named"),
        h("small", {}, `${fmt.time(new Date(x.started).toISOString())}, ${{ recording: "recording", uploading: "saving", processing: "being analysed", "no recording": "saved without video", "upload failed": "video not saved" }[x.status] || x.status}`)))))
        : h("p", { class: "muted" }, "Nothing yet.")); }
    };
    const unsub = Live.sub(draw), unmove = Live.subMoves(() => drawBoxes(overlay, Live.video, Live.lastResult)), rz = new ResizeObserver(draw); rz.observe(stage);
    root._cleanup = () => { unsub(); unmove(); rz.disconnect(); };
    root.append(h("div", { class: "live-grid" }, h("div", {}, stage, h("div", { class: "live-bar" }, status, h("div", { class: "row" }, mic, stop))), h("div", {}, inView, h("h2", { style: { fontSize: "20px" } }, "Seen in this session"), seen, h("div", { style: { marginTop: "32px" } }, h("h2", { style: { fontSize: "20px" } }, "Location"), Place.line()))),
      h("div", { class: "folds" }, fold("Camera settings", () => liveSettings(st, camSel, micSel))));
    draw();
  },
};

/* Every animal where it is now (outline-follow.js), or with `still` exactly where the model found it: its shape in the
   colour of its species (the same colour everywhere), and its name. With many animals only the first few of a kind carry the name; the counts beside the picture say the rest. */
function drawBoxes(cv, video, r, still = false) {
  const W = cv.clientWidth, H = cv.clientHeight, dpr = Math.min(2, window.devicePixelRatio || 1), g = cv.getContext("2d");
  cv.width = W * dpr; cv.height = H * dpr; g.scale(dpr, dpr);
  if (!r || r.status !== "completed" || !video || !video.videoWidth) return;
  const vr = video.videoWidth / video.videoHeight, sr = W / H, wide = cv.closest(".cam") ? vr < sr : vr > sr;  // Center Hub fills its tiles (object-fit: cover), elsewhere: contain
  const dw = wide ? W : H * vr, dh = wide ? W / vr : H, ox = (W - dw) / 2, oy = (H - dh) / 2;
  const animals = (r.animals || []).filter(a => a.bbox && (still || !a.lost)), alike = {}, taken = [];
  const kind = a => a.category === "KNOWN_SPECIES" ? a.taxon_id : a.group;  // a guess is not a name: unnamed animals belong together
  for (const a of animals) alike[kind(a)] = (alike[kind(a)] || 0) + 1;
  g.lineJoin = "round";
  for (const a of animals) {
    const [mx, my] = still ? [0, 0] : a.moved || [0, 0], bx = a.bbox[0] + mx, by = a.bbox[1] + my, [, , bw, bh] = a.bbox, known = a.category === "KNOWN_SPECIES", c = a.dangerous ? "#ff3b30" : a.colour || "#ffffff";
    const path = new Path2D();
    if ((a.shape || []).length) for (const s of a.shape) { s.forEach(([px, py], i) => path[i ? "lineTo" : "moveTo"](ox + (px + mx) * dw, oy + (py + my) * dh)); path.closePath(); }
    else path.rect(ox + bx * dw, oy + by * dh, bw * dw, bh * dh);
    g.globalAlpha = 0.3; g.fillStyle = c; g.fill(path); g.globalAlpha = 1;
    g.setLineDash(known ? [] : [7, 5]); g.strokeStyle = "rgba(18,49,43,.55)"; g.lineWidth = 4; g.stroke(path);
    g.strokeStyle = c; g.lineWidth = 2.5; g.stroke(path);
  }
  g.setLineDash([]);
  for (const a of animals) {
    const [mx, my] = still ? [0, 0] : a.moved || [0, 0], bx = a.bbox[0] + mx, by = a.bbox[1] + my, bw = a.bbox[2], known = a.category === "KNOWN_SPECIES", many = alike[kind(a)] > 3;
    if (many && !known) continue;
    g.font = many ? "600 11px 'Segoe UI', sans-serif" : "600 14px 'Segoe UI', sans-serif";
    const txt = many ? String(a.number) : (a.label || (known ? spName(a) : CAT_LABEL[a.category]) || "Animal").replace("Animal (not sure)", "Not sure");
    const th = many ? 17 : 25, tw = g.measureText(txt).width + (many ? 8 : 16), x = Math.min(Math.max(0, ox + (bx + bw / 2) * dw - tw / 2), W - tw); let y = Math.max(0, oy + by * dh - th - 4);
    for (let i = 0; i < 5; i++) { const hit = taken.find(t => x < t[2] && t[0] < x + tw && y < t[3] && t[1] < y + th); if (!hit) break; y = hit[3] + 1; }
    y = Math.max(0, Math.min(y, H - th));
    taken.push([x, y, x + tw, y + th]);
    const c = a.dangerous ? "#b3261e" : a.colour || "#ffffff";
    g.fillStyle = c; g.beginPath(); g.roundRect(x, y, tw, th, 5); g.fill();
    g.fillStyle = inkOn(c); g.fillText(txt, x + (many ? 4 : 8), y + (many ? 12.5 : 17.5));
  }
}

/* the picture an answer is about, with its outlines */
function showPicture(cv, r) {
  const p = r.picture, top = h("canvas"), dpr = Math.min(2, window.devicePixelRatio || 1), W = Math.max(200, cv.clientWidth || 290), H = Math.round(W * p.height / p.width);
  Object.defineProperties(top, { clientWidth: { value: W }, clientHeight: { value: H } });
  drawBoxes(top, { videoWidth: p.width, videoHeight: p.height }, r, true);
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext("2d"); g.drawImage(p, 0, 0, cv.width, cv.height); g.drawImage(top, 0, 0, cv.width, cv.height);
}

function liveSettings(st, camSel, micSel) {
  const S = st.settings, R = st.ranges, num = (k, lab, step = 1) => h("label", {}, lab, h("input", { type: "number", name: k, value: S[k] ?? "", step, min: R[k] ? R[k][0] : null, max: R[k] ? R[k][1] : null }));
  const f = h("form", { class: "stack" }, h("div", { class: "form-grid" }, h("label", {}, "Camera", camSel), h("label", {}, "Microphone", micSel), num("absence_timeout_s", "End a visit after (seconds away)"), num("live_interval_s", "Look every (seconds)", 0.5),
    num("upload_max_mb", "Largest upload (MB)"), num("video_max_images", "Pictures kept per video")), h("button", { class: "btn small", type: "submit" }, "Save settings"));
  f.onsubmit = async e => {
    e.preventDefault();
    const patch = Object.fromEntries([...f.querySelectorAll("input")].map(i => [i.name, i.value === "" ? null : Number(i.value)]));
    try { await API.json("/api/settings", patch, "PUT"); toast("Settings saved"); Live.loadSettings().catch(() => {}); } catch (err) { toast(err.message, true); }
  };
  return f;
}
