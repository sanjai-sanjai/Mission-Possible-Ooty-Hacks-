/* Camera engine. `Live` is this computer's own camera; every phone in Center Hub gets its own copy (hub.js). They keep
   running while you switch tabs.

   While the camera is on, a frame is sent for analysis about every `live_interval_s` seconds, and only after the
   previous answer arrived (frames are never queued). Each answer comes from the same analyzeMedia() service that
   analyses uploaded videos. A visit starts at the first detection: arrival screenshot (people blurred by the visual
   agent), recording of video + audio. It ends when the animal has been absent for `absence_timeout_s` seconds, so
   short gaps never create a second visit. The finished recording is uploaded in the background and processed like
   an uploaded video; detection and alarms never wait for that. With several cameras, they take turns (Turns). */
"use strict";

const PRESENT = r => r && r.status === "completed" && (r.decision === "KNOWN_SPECIES" || r.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN" ||
  (r.decision === "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE" && (r.animals || []).length > 0));

/* The server analyses one picture at a time, so the cameras queue here: first come, first served. A picture is taken only
   when its turn has come, so it is never old. */
const Turns = {
  last: Promise.resolve(),
  take() { let done; const before = this.last; this.last = new Promise(r => { done = r; }); return before.then(() => done); },
};

const CameraEngine = {
  sub(fn) { this.subs.add(fn); return () => this.subs.delete(fn); },
  /* fn is called whenever the outlines have moved (about 5 times a second while animals are in view) */
  subMoves(fn) { (this.moves = this.moves || new Set()).add(fn); return () => this.moves.delete(fn); },
  startFollow() { this.stopFollow(); this.follow = new OutlineFollow(); this.followClock = setInterval(() => this.followStep(), FOLLOW.every); },
  stopFollow() { clearInterval(this.followClock); if (this.follow) this.follow.clear(); },
  followStep() {
    const v = this.video, f = this.follow;
    if (!this.on || !f || document.hidden || !v || v.readyState < 2 || v.parentNode === $("#live-holder")) return;
    if (!f.first && !f.animals.length) return;
    f.next(v, v.videoWidth, v.videoHeight);
    if (f.animals.length) (this.moves || []).forEach(fn => { try { fn(this); } catch (e) { console.error(e); } });
  },
  emit() { this.subs.forEach(fn => { try { fn(this); } catch (e) { console.error(e); } }); },

  ensureVideo() {
    if (!this.video) {
      this.video = h("video", { playsinline: true, class: "live-video", "aria-label": "Live camera preview" });
      this.video.muted = true;                                 // as a property: the attribute has no effect on a video made by a script
      this.video.addEventListener("pause", () => { if (this.on) this.video.play().catch(() => {}); });   // browsers pause a video that moves or is out of sight
      $("#live-holder").append(this.video);
    }
    return this.video;
  },
  mount(container) { container.append(this.ensureVideo()); this.video.play().catch(() => {}); },   // moving a video pauses it
  park() { if (this.video && this.video.parentNode !== $("#live-holder")) { $("#live-holder").append(this.video); this.video.play().catch(() => {}); } },

  async devices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return { cams: [], mics: [] };
    const ds = await navigator.mediaDevices.enumerateDevices();
    return { cams: ds.filter(d => d.kind === "videoinput"), mics: ds.filter(d => d.kind === "audioinput") };
  },
  async loadSettings() { this.settings = (await API.get("/api/settings")).settings; return this.settings; },

  async start() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this.perm = "unsupported"; this.emit();
      throw new Error("This browser cannot open a camera here.");
    }
    await this.loadSettings();
    Place.find();                                             // every visit is saved with its place; never waits for the answer
    const want = { video: this.camId ? { deviceId: { exact: this.camId }, width: { ideal: 1280 }, height: { ideal: 720 } } : { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: this.mic ? (this.micId ? { deviceId: { exact: this.micId } } : true) : false };
    let s;
    try { s = await navigator.mediaDevices.getUserMedia(want); }
    catch (e) {
      if (e.name === "NotAllowedError" || e.name === "SecurityError") this.perm = "denied";
      else if (e.name === "NotFoundError" || e.name === "OverconstrainedError") this.perm = "no-device";
      else if (e.name === "NotReadableError") this.perm = "in-use";
      else this.perm = "error";
      this.emit();
      throw e;
    }
    this.stopTracks();
    this.stream = s; this.perm = "granted"; this.on = true; this.errors = 0;
    const v = this.ensureVideo(); v.srcObject = s; await v.play().catch(() => {});
    s.getTracks().forEach(t => t.addEventListener("ended", () => { if (this.on) { this.perm = "disconnected"; this.stop(); } }));
    this.startFollow();
    clearInterval(this.clock);
    this.clock = setInterval(() => { this.checkAbsence(); if (this.visit) this.emit(); }, 1000);  // REC timer + absence
    this.emit();
    this.loop();
  },
  async stop() {
    this.on = false; clearTimeout(this.loopTimer); clearInterval(this.clock); this.stopFollow();
    if (this.visit) await this.endVisit("camera turned off");
    this.stopTracks(); this.lastResult = null; this.conn = "idle"; this.emit();
  },
  stopTracks() { if (this.stream) this.stream.getTracks().forEach(t => t.stop()); this.stream = null; if (this.video) this.video.srcObject = null; },
  setMic(on) {
    this.mic = on;
    const tracks = this.stream ? this.stream.getAudioTracks() : [];
    if (tracks.length) tracks.forEach(t => (t.enabled = on));
    else if (on && this.on && !this.visit) this.start().catch(() => {});
    this.emit();
  },

  /* --------------------------------------------------------------------------------------- detection loop */
  loop(delay = 50) {
    clearTimeout(this.loopTimer);
    if (!this.on) return;
    const wait = Math.max(250, 1000 * (this.settings ? this.settings.live_interval_s : 1));
    this.loopTimer = setTimeout(() => this.tick().finally(() => this.loop(wait)), delay);
  },
  async tick() {
    if (!this.on || this.busy || !this.video || this.video.readyState < 2) return;
    this.busy = true;
    const stream = this.stream, done = await Turns.take(), t0 = performance.now();
    try {
      if (!this.on || this.stream !== stream || this.video.readyState < 2) return;
      const blob = await this.grab(), at = new Date().toISOString();
      const fd = new FormData(); fd.append("frame", blob, "frame.jpg"); if (this.name) fd.append("camera", this.name);
      const r = await API.req("/api/live/frame", { method: "POST", body: fd, signal: AbortSignal.timeout(60000) });
      done();
      if (!this.on || this.stream !== stream) return;   // the camera was stopped or changed meanwhile: a late answer must not start a visit
      this.latency = performance.now() - t0; this.conn = "ok"; this.errors = 0;
      r.at = at;   // when the picture was taken, not when the answer came back
      r.picture = this.looked;   // the very picture the answer is about
      this.follow.answer(r.status === "completed" ? r.animals || [] : []);
      this.lastResult = r;
      await this.onResult(r);
    } catch (e) {
      if (!this.on || this.stream !== stream) return;
      if (e.status === 429) this.conn = "busy";
      else { this.conn = e.status === 0 ? "offline" : "error"; this.errors++; this.lastError = String(e.message || e); }
    } finally {
      done();
      this.busy = false;
      this.checkAbsence();
      this.emit();
      if (this.errors > 0) await new Promise(r => setTimeout(r, Math.min(5000, 1000 * this.errors)));
    }
  },
  grab() {
    const v = this.video, W = v.videoWidth || 1280, H = v.videoHeight || 720, s = Math.min(1, 960 / W);
    this.canvas = this.canvas || document.createElement("canvas");
    this.canvas.width = Math.round(W * s); this.canvas.height = Math.round(H * s);
    this.canvas.getContext("2d").drawImage(v, 0, 0, this.canvas.width, this.canvas.height);
    this.looked = h("canvas", { width: Math.round(W * Math.min(1, 640 / W)), height: Math.round(H * Math.min(1, 640 / W)) });
    this.looked.getContext("2d").drawImage(this.canvas, 0, 0, this.looked.width, this.looked.height);
    if (this.follow) this.follow.sent(this.canvas, this.canvas.width, this.canvas.height);
    return new Promise(res => this.canvas.toBlob(res, "image/jpeg", 0.85));
  },

  async onResult(r) {
    if (r.status !== "completed") return;  // "not_available": the model is not trained; nothing is invented
    if (!PRESENT(r)) { if (this.visit) this.visit.missed++; return; }
    const det = { t: r.at, taxon_id: r.taxon_id, species: r.species, common: r.common, confidence: r.confidence, decision: r.decision };
    if (!this.visit) await this.startVisit(r, det);
    else {
      this.visit.lastSeen = Date.now(); this.visit.lastSeenIso = r.at; this.visit.pending.push(det); this.visit.frames++; this.visit.missed = 0;
      if (r.decision === "KNOWN_SPECIES" && !this.visit.taxon_id) {
        this.visit.taxon_id = r.taxon_id; this.visit.label = r.common || r.species;
        const sv = this.sessionVisits.find(x => x.id === this.visit.id); if (sv) sv.label = this.visit.label;
      }
      if (r.dangerous && !this.visit.alarmed) this.alarm(r);
      if (Date.now() - this.visit.flushed > 8000) this.flush();
    }
  },
  alarm(r, alert) {
    this.visit.alarmed = true;
    this.visit.alert = Object.assign({ visit_id: this.visit.id, species: r.species, common: r.common, confidence: r.confidence, created: r.at, camera: this.name }, alert || {});
    Alarm.trigger(this.visit.alert, true);
  },
  async startVisit(r, det) {
    const v = this.visit = { id: null, started: Date.now(), lastSeen: Date.now(), lastSeenIso: r.at, pending: [], flushed: Date.now(), frames: 1, missed: 0, alert: null,
      label: r.decision === "KNOWN_SPECIES" ? (r.common || r.species) : null, taxon_id: r.decision === "KNOWN_SPECIES" ? r.taxon_id : null,
      decision: r.decision, alarmed: false, chunks: [], rec: null, mime: "", ending: false };
    this.record(v);                                           // start recording before the server answers
    if (r.dangerous) this.alarm(r);                           // the alarm never waits for the server
    try {
      const res = await API.post("/api/visits/live/start", Object.assign({ frame_id: r.frame_id, started_at: r.at, taxon_id: det.taxon_id, species: det.species,
        common: det.common, confidence: det.confidence, decision: det.decision, camera: this.name }, Place.forCamera()));
      v.id = res.visit.id; v.folder = res.visit.folder;
      if (res.alert) { Alarm.alarmedVisits.add(v.id); if (v.alert) { Object.assign(v.alert, res.alert); if (Alarm.current === v.alert) Alarm.render(); } Alarm.setLast(res.alert.id); }
      this.sessionVisits.unshift({ id: v.id, folder: v.folder, label: v.label, started: v.started, status: "recording", camera: this.name });
    } catch (e) { v.error = String(e.message || e); toast(`This visit could not be saved. ${v.error}`, true); }
    this.emit();
  },
  record(v) {
    if (!this.stream || typeof MediaRecorder === "undefined") { v.recError = "This browser cannot record video."; return; }
    const types = ["video/webm;codecs=vp8,opus", "video/webm;codecs=vp9,opus", "video/webm", "video/mp4"];
    v.mime = types.find(t => MediaRecorder.isTypeSupported(t)) || "";
    try {
      v.rec = new MediaRecorder(this.stream, v.mime ? { mimeType: v.mime, videoBitsPerSecond: 1500000 } : {});
      v.rec.ondataavailable = e => { if (e.data && e.data.size) v.chunks.push(e.data); };
      v.rec.start(1000);
    } catch (e) { v.recError = String(e.message || e); }
  },
  async flush() {
    const v = this.visit;
    if (!v || !v.id || !v.pending.length) return;
    const dets = v.pending.splice(0);
    v.flushed = Date.now();
    try {
      const res = await API.json(`/api/visits/${v.id}/live/update`, { detections: dets, last_seen: v.lastSeenIso });
      if (res.alert && !v.alarmed) this.alarm({}, res.alert);
    } catch (e) { v.pending.unshift(...dets); }
  },
  checkAbsence() {
    const v = this.visit;
    if (!v || v.ending || !this.settings || this.busy) return;   // while a picture is being analysed we do not know yet whether the animal left
    if (Date.now() - v.lastSeen < 1000 * this.settings.absence_timeout_s) return;
    if (v.missed >= 2 || this.conn !== "ok") this.endVisit("absent");   // with many cameras a turn comes late, so one look without the animal is not enough
  },
  async endVisit(reason) {
    const v = this.visit;
    if (!v || v.ending) return;
    v.ending = true;
    this.visit = null;           // a new detection can start the next visit straight away
    this.emit();
    const blob = await new Promise(res => {
      if (!v.rec || v.rec.state === "inactive") return res(v.chunks.length ? new Blob(v.chunks, { type: v.mime || "video/webm" }) : null);
      v.rec.onstop = () => res(new Blob(v.chunks, { type: v.mime || "video/webm" }));
      try { v.rec.stop(); } catch (e) { res(null); }
    });
    const sv = this.sessionVisits.find(s => s.id === v.id);
    if (!v.id) return;
    if (!blob || !blob.size) { if (sv) sv.status = "no recording"; toast(`The visit was saved without a video. ${v.recError || ""}`, true); this.emit(); return; }
    const fd = new FormData();
    fd.append("video", blob, (v.mime || "").includes("mp4") ? "visit.mp4" : "visit.webm");
    fd.append("last_seen", v.lastSeenIso);
    fd.append("detections", JSON.stringify(v.pending));
    if (sv) sv.status = "uploading";
    this.uploads++; this.emit();
    try { await API.req(`/api/visits/${v.id}/live/finish`, { method: "POST", body: fd }); if (sv) sv.status = "processing"; }
    catch (e) { if (sv) sv.status = "upload failed"; toast(`The video of this visit could not be saved. ${e.message}`, true); }
    finally { this.uploads--; this.emit(); }
  },
  recSeconds() { return this.visit ? (Date.now() - this.visit.started) / 1000 : 0; },
};

/* one engine with its own picture, visit and results */
function cameraEngine(name = null) {
  return Object.assign(Object.create(CameraEngine), { name, stream: null, video: null, canvas: null, on: false, mic: true, camId: "", micId: "", perm: "unknown", conn: "idle", lastResult: null, latency: null,
    settings: null, busy: false, loopTimer: null, visit: null, sessionVisits: [], uploads: 0, subs: new Set(), errors: 0 });
}
const Live = cameraEngine();
Live.sub(() => { const d = $("#live-dot"); if (d) d.hidden = !Live.on; });

window.addEventListener("beforeunload", e => { if (Live.visit || Hub.list().some(c => c.eye.visit)) { e.preventDefault(); e.returnValue = "A visit is being recorded."; } });
