/* The phone as an ECHOES camera. It starts at once by sending single pictures to the laptop. Meanwhile it sets up direct
   video to the laptop's browser (WebRTC, only inside this network) and changes over when that works; where the network
   blocks it, the single pictures simply go on. Nothing is sent anywhere else, no sound is taken, and it stops when this
   page is closed. */
"use strict";
const $ = id => document.getElementById(id), sleep = ms => new Promise(r => setTimeout(r, ms));
const BASE = location.pathname.replace(/\/$/, "");
const ME = (() => {
  let k; try { k = sessionStorage.getItem("echoes-phone"); } catch (e) { /* private window */ }
  if (!k) { k = Array.from(crypto.getRandomValues(new Uint8Array(12)), b => b.toString(16).padStart(2, "0")).join(""); try { sessionStorage.setItem("echoes-phone", k); } catch (e) { /* fine */ } }
  return k;
})();
const S = { stream: null, facing: "environment", pc: null, direct: false, sent: 0, done: 0, want: 1, failed: 0, next: 0, running: false, joining: false, watching: true, lock: null, offline: 0, turn: 0, byHand: false, lean: null, flat: null };
const mode = () => S.direct ? "rtc" : Date.now() - S.sent < 4000 ? "jpeg" : "";

function say(text, kind = "") { const el = $("state"); if (el.textContent !== text) el.textContent = text; el.className = kind; }
function help(title, text, button) {
  $("help").hidden = false; $("bar").hidden = true; $("help-title").textContent = title; $("help-text").textContent = text;
  $("go").hidden = !button; if (button) $("go").textContent = button;
}
async function send(what, data) {
  const r = await fetch(`${BASE}/${what}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ phone: ME, ...data }) });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(body.detail || "The laptop did not understand."), { status: r.status });
  return body;
}

/* ---------------------------------------------------------------------------------------------------- camera */
async function openCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error("unsupported");
  if (S.stream) S.stream.getTracks().forEach(t => t.stop());           // many phones can open only one camera at a time
  const size = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 24, max: 30 } };
  S.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { ...size, facingMode: { ideal: S.facing } } });
  S.stream.getVideoTracks()[0].addEventListener("ended", () => { if (S.running) stop("The camera stopped", "Another app may be using it. Start it again here."); });
  $("see").srcObject = S.stream;
  await $("see").play().catch(() => {});
}

/* A phone held sideways with its screen rotation locked still gives an upright picture with the world lying on its side.
   The picture is then turned here, so the laptop always gets it the right way up: by the phone's sense of which way is up
   where the browser allows that, else with the button. */
function paint(cv, k = 1) {
  const v = $("see"), w = Math.round(v.videoWidth * k), h = Math.round(v.videoHeight * k), side = S.turn % 180 !== 0, W = side ? h : w, H = side ? w : h;
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const g = cv.getContext("2d");
  g.setTransform(1, 0, 0, 1, W / 2, H / 2); g.rotate(S.turn * Math.PI / 180); g.drawImage(v, -w / 2, -h / 2, w, h);
}
function flatTrack() {                                                 // the turned picture as a camera of its own
  const v = $("see");
  if (!S.flat) {
    const cv = document.createElement("canvas"); if (!cv.captureStream) return null;
    paint(cv); S.flat = { cv, stream: cv.captureStream(24), busy: false };
  }
  const f = S.flat, next = () => { if (!S.turn || S.flat !== f || !S.running) { f.busy = false; return; } if (v.videoWidth) paint(f.cv); again(); };
  const again = () => v.requestVideoFrameCallback ? v.requestVideoFrameCallback(next) : setTimeout(next, 42);
  if (!f.busy) { f.busy = true; next(); }
  return f.stream.getVideoTracks()[0];
}
const track = () => !S.stream ? null : S.turn ? flatTrack() : S.stream.getVideoTracks()[0];
const tall = () => { const v = $("see"); return v.videoHeight > v.videoWidth && !S.turn; };
async function setTurn(deg) {
  if (deg === S.turn || !S.running) return;
  S.turn = deg;
  const tx = S.pc && S.pc.getSenders()[0], t = track();
  if (tx) { if (t) await tx.replaceTrack(t).catch(() => { S.done = 0; }); else { hangUp(); S.done = S.want; } }
  show();
}
window.addEventListener("deviceorientation", e => {
  const v = $("see"); if (e.beta == null || e.gamma == null || S.byHand || !S.running || !v.videoWidth) return;
  const b = e.beta * Math.PI / 180, g = e.gamma * Math.PI / 180, x = -Math.cos(b) * Math.sin(g), y = Math.sin(b);   // which way is up, seen on the screen
  const front = (S.stream.getVideoTracks()[0].getSettings().facingMode || S.facing) === "user";
  let to = S.turn;
  if (v.videoWidth >= v.videoHeight) to = 0;                           // the screen turned with the phone: already right
  else if (Math.abs(x) > 0.75) to = (x > 0) !== front ? -90 : 90;
  else if (y > 0.75) to = 0;
  if (!S.lean || S.lean.to !== to) S.lean = { to, since: Date.now() };
  else if (Date.now() - S.lean.since > 900) setTurn(to);
});
async function start() {
  $("help").hidden = true; say("Opening the camera");
  try { await openCamera(); } catch (e) {
    say("Camera is off", "bad");
    if (e.name === "NotAllowedError") help("Allow the camera", "This page needs the camera. Press the button and choose Allow. If nothing happens, open the site settings of this page in your browser and allow Camera.", "Try again");
    else if (e.message === "unsupported") help("This browser cannot open the camera", "Open the link in Chrome or Safari. The address must start with https.", null);
    else help("The camera could not be opened", "Close other apps that use the camera, then try again.", "Try again");
    return;
  }
  S.running = true; S.done = 0; S.failed = 0; S.next = 0; S.sent = 0; $("bar").hidden = false;
  keepAwake(); beat(); pictures();
}
function stop(title = "Camera stopped", text = "ECHOES no longer sees this phone.") {
  S.running = false; hangUp(); if (S.stream) S.stream.getTracks().forEach(t => t.stop());
  if (S.flat) S.flat.stream.getTracks().forEach(t => t.stop()); S.flat = null; S.turn = 0; S.byHand = false; $("tip").hidden = true;
  S.stream = null; $("see").srcObject = null; if (S.lock) S.lock.release().catch(() => {}); S.lock = null;
  say("Camera is off", "bad"); help(title, text, "Start camera");
}
async function keepAwake() { try { S.lock = await navigator.wakeLock.request("screen"); } catch (e) { /* not on every phone */ } }

/* ------------------------------------------------------------------------------------------- talking to the laptop */
let beating = false;
async function beat() {
  if (beating) return;
  beating = true;
  while (S.running) {
    try {
      const r = await send("beat", { mode: mode() });
      S.offline = 0; S.watching = r.watching; if (S.want !== r.want) { S.want = r.want; S.failed = 0; S.next = 0; } $("name").textContent = r.name;
      if (r.watching && S.done !== r.want && !S.joining && Date.now() > S.next) connect(r.want);
      show();
    } catch (e) {
      if (e.status === 404 || e.status === 409) { stop(e.status === 404 ? "This camera was removed" : "Camera already in use", e.status === 404 ? "Scan the code in Center Hub again." : e.message); break; }
      if (++S.offline > 1) say("Looking for the laptop", "bad");
    }
    await sleep(S.direct ? 2000 : 1000);
  }
  beating = false;
}
function show() {
  if (!S.running) return;
  $("tip").hidden = !tall();
  if (!S.watching) say("Open Center Hub on the laptop");
  else if (mode()) say("Live on the laptop", "ok");
  else say("Connecting");
}

/* direct video */
function hangUp() { if (S.pc) { S.pc.onconnectionstatechange = null; S.pc.close(); } S.pc = null; S.direct = false; }
async function connect(want) {
  if (!window.RTCPeerConnection || !track()) { S.done = want; return; }
  S.joining = true; hangUp();
  const pc = S.pc = new RTCPeerConnection({ iceServers: [] });         // no outside server: this network only
  let ok = false;
  try {
    const tx = pc.addTransceiver(track(), { direction: "sendonly", streams: [S.stream] });
    await pc.setLocalDescription(await pc.createOffer());
    await gathered(pc);
    const { sdp } = await send("offer", { sdp: pc.localDescription.sdp });
    if (sdp) {
      await pc.setRemoteDescription({ type: "answer", sdp });
      try { const p = tx.sender.getParameters(); p.degradationPreference = "maintain-resolution"; (p.encodings[0] || {}).maxBitrate = 2500000; await tx.sender.setParameters(p); } catch (e) { /* the browser's own choice is fine */ }
      ok = await connected(pc, 12000);
    }
  } catch (e) { /* the single pictures go on; beat() says so when the camera was removed */ }
  S.joining = false;
  if (!S.running || S.pc !== pc) return;
  if (ok) {
    S.direct = true; S.done = want; S.failed = 0;
    pc.onconnectionstatechange = () => { if (S.pc === pc && ["failed", "closed", "disconnected"].includes(pc.connectionState)) lost(pc); };
    send("beat", { mode: "rtc" }).catch(() => {});
  } else {
    hangUp(); S.failed++; S.next = Date.now() + 6000;
    if (S.failed >= 3) S.done = want;                                  // this network blocks direct video
  }
  show();
}
async function lost(pc) {
  await sleep(pc.connectionState === "disconnected" ? 3000 : 0);       // it often comes back by itself
  if (S.pc !== pc || pc.connectionState === "connected") return;
  hangUp(); S.done = 0; show();
}
function gathered(pc) {
  if (pc.iceGatheringState === "complete") return Promise.resolve();
  return Promise.race([new Promise(r => pc.addEventListener("icegatheringstatechange", () => pc.iceGatheringState === "complete" && r())), sleep(1500)]);
}
function connected(pc, ms) {
  return new Promise(r => {
    const t = setTimeout(() => end(false), ms), end = v => { clearTimeout(t); pc.removeEventListener("connectionstatechange", look); r(v); };
    const look = () => { if (pc.connectionState === "connected") end(true); else if (["failed", "closed"].includes(pc.connectionState)) end(false); };
    pc.addEventListener("connectionstatechange", look); look();
  });
}

/* single pictures while there is no direct video: about eight a second, each one only after the last one arrived */
let sending = false;
async function pictures() {
  if (sending) return;
  sending = true;
  const cv = document.createElement("canvas"), v = $("see");
  while (S.running) {
    if (S.direct || !v.videoWidth || !S.watching) { await sleep(150); continue; }
    const k = Math.min(1, 960 / Math.max(v.videoWidth, v.videoHeight)), t0 = performance.now();
    paint(cv, k);
    const blob = await new Promise(r => cv.toBlob(r, "image/jpeg", 0.75));
    try { const r = await fetch(`${BASE}/picture?phone=${ME}`, { method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob }); if (r.ok) { const first = !mode(); S.sent = Date.now(); if (first) show(); } else await sleep(800); } catch (e) { await sleep(800); }
    await sleep(Math.max(10, 120 - (performance.now() - t0)));
  }
  sending = false;
}

/* ---------------------------------------------------------------------------------------------------- buttons */
$("go").onclick = start;
$("turn").onclick = () => { S.byHand = true; setTurn(S.turn === 0 ? -90 : S.turn === -90 ? 90 : 0); };
$("stop").onclick = () => { send("leave").catch(() => {}); stop(); };
$("flip").onclick = async () => {
  const before = S.facing; S.facing = before === "environment" ? "user" : "environment"; $("flip").disabled = true;
  try { await openCamera(); } catch (e) { S.facing = before; await openCamera().catch(() => {}); }
  const t = track(), tx = S.pc && S.pc.getSenders()[0];
  if (t && tx) await tx.replaceTrack(t).catch(() => { S.done = 0; });
  $("flip").disabled = false;
};
document.addEventListener("visibilitychange", () => { if (!document.hidden && S.running) { keepAwake(); $("see").play().catch(() => {}); } });
window.addEventListener("pagehide", () => { if (S.running) navigator.sendBeacon(`${BASE}/leave`, JSON.stringify({ phone: ME })); });
start();
