/* Center Hub engine: phones as cameras. Every phone gets its own copy of the camera engine (live.js), so naming, visits,
   recording and the alarm work exactly as on the Live camera page. It keeps running while you switch tabs.

   One long connection (/api/hub/stream) brings what the phones say, and single pictures until the direct video from a
   phone (WebRTC) works. Single pictures are drawn on a canvas, whose stream is then used like any other camera. */
"use strict";

/* the two things a camera without its own hardware needs on top of the engine */
Object.assign(CameraEngine, {
  watch(stream) {
    this.stream = stream; this.on = true; this.errors = 0; this.conn = "idle";
    const v = this.ensureVideo(); if (v.srcObject !== stream) v.srcObject = stream;
    v.play().catch(() => {});
    clearInterval(this.clock);
    this.clock = setInterval(() => { this.checkAbsence(); if (this.visit) this.emit(); }, 1000);
    this.startFollow(); this.emit(); this.loop();
  },
  lose() {   // no picture: nothing is analysed, and an open visit ends by itself after the usual time
    this.on = false; clearTimeout(this.loopTimer); this.stopFollow(); this.stream = null; this.lastResult = null; this.conn = "lost"; this.emit();
  },
});

const Hub = {
  cams: new Map(), subs: new Set(), state: "closed",   // closed | opening | open | offline | taken
  max: 9, settings: null, _abort: null, _heard: 0,

  sub(fn) { this.subs.add(fn); return () => this.subs.delete(fn); },
  emit() {
    this.subs.forEach(fn => { try { fn(); } catch (e) { console.error(e); } });
    const d = $("#hub-dot"), n = this.list().filter(c => c.eye.on).length;
    if (d) { d.hidden = !n; d.textContent = `${n} on`; }
  },
  list() { return [...this.cams.values()]; },
  park() { this.list().forEach(c => c.eye.park()); },

  /* ------------------------------------------------------------------------------------- the long connection */
  async open(take = false) {
    if (["opening", "open", "offline"].includes(this.state) || (this.state === "taken" && !take)) return;
    this.state = "opening"; this.emit(); Place.find();
    while (this.state !== "taken") {
      const ab = this._abort = new AbortController();
      this._heard = Date.now();
      const dog = setInterval(() => { if (Date.now() - this._heard > 12000) ab.abort(); }, 2000);
      try {
        this.settings = (await API.get("/api/settings")).settings;
        this.list().forEach(c => { c.eye.settings = this.settings; });
        const r = await fetch("/api/hub/stream", { signal: ab.signal, cache: "no-store" });
        if (!r.ok) throw new Error(r.statusText);
        await this.read(r.body.getReader());
      } catch (e) { /* tried again below */ }
      clearInterval(dog); ab.abort();
      if (this.state === "taken") break;
      this.state = "offline"; this.list().forEach(c => this.close(c)); this.emit();
      await new Promise(r => setTimeout(r, 1500));
    }
    this.list().forEach(c => { this.close(c); if (c.eye.visit) c.eye.endVisit("another window took over"); });
    this.emit();
  },
  async read(rd) {
    let buf = new Uint8Array(0);
    for (;;) {
      const { done, value } = await rd.read();
      if (done) return;
      this._heard = Date.now();
      if (buf.length) { const b = new Uint8Array(buf.length + value.length); b.set(buf); b.set(value, buf.length); buf = b; } else buf = value;
      while (buf.length >= 5) {
        const n = new DataView(buf.buffer, buf.byteOffset + 1, 4).getUint32(0);
        if (buf.length < 5 + n) break;
        this.hear(String.fromCharCode(buf[0]), buf.subarray(5, 5 + n));
        buf = buf.subarray(5 + n);
      }
      if (this.state === "taken") return;
    }
  },
  hear(kind, data) {
    const text = d => new TextDecoder().decode(d);
    if (kind === "T") this.state = "taken";
    else if (kind === "F") { const c = this.cams.get(text(data.subarray(0, 8))); if (c) this.picture(c, data.slice(8)); }
    else if (kind === "S") { this.state = "open"; this.update(JSON.parse(text(data))); }
  },
  update(d) {
    this.max = d.max;
    const ids = new Set(d.cameras.map(c => c.id));
    for (const c of this.list()) if (!ids.has(c.id)) this.drop(c);
    for (const x of d.cameras) {
      let c = this.cams.get(x.id);
      if (!c) {
        c = { id: x.id, eye: cameraEngine(x.name), pc: null, answered: 0, direct: null, single: null, canvas: null, drawing: false };
        c.eye.settings = this.settings; c.eye.sub(() => this.emit());
        this.cams.set(x.id, c);
      }
      Object.assign(c, { name: x.name, url: x.url, state: x.state, mode: x.mode }); c.eye.name = x.name;
      if (x.offer && x.offer.n > c.answered) { c.answered = x.offer.n; this.answer(c, x.offer); }
      this.tune(c);
    }
    this.emit();
  },

  /* ----------------------------------------------------------------------------------------- one camera's picture */
  async answer(c, offer) {
    if (c.pc) c.pc.close();
    const pc = c.pc = new RTCPeerConnection({ iceServers: [] });   // this network only, no outside server
    c.direct = null;
    pc.ontrack = e => {
      if (c.pc !== pc) return;
      c.direct = e.streams[0] || new MediaStream([e.track]);
      e.track.onmute = e.track.onunmute = e.track.onended = () => this.tune(c);
      this.tune(c);
    };
    pc.onconnectionstatechange = () => { if (c.pc === pc && ["failed", "closed"].includes(pc.connectionState)) { c.direct = null; this.tune(c); } };
    try {
      await pc.setRemoteDescription({ type: "offer", sdp: offer.sdp });
      await pc.setLocalDescription(await pc.createAnswer());
      if (pc.iceGatheringState !== "complete") await Promise.race([new Promise(r => { pc.onicegatheringstatechange = () => pc.iceGatheringState === "complete" && r(); }), new Promise(r => setTimeout(r, 1500))]);
      await API.json(`/api/hub/cameras/${c.id}/answer`, { n: offer.n, sdp: pc.localDescription.sdp });
    } catch (e) { if (c.pc === pc) { pc.close(); c.pc = null; } }   // the phone tries again, or sends single pictures
  },
  async picture(c, bytes) {
    if (c.drawing) return;
    c.drawing = true;
    try {
      const b = await createImageBitmap(new Blob([bytes], { type: "image/jpeg" })), cv = c.canvas || (c.canvas = document.createElement("canvas"));
      if (cv.width !== b.width || cv.height !== b.height) { cv.width = b.width; cv.height = b.height; }
      cv.getContext("2d").drawImage(b, 0, 0); b.close();
      if (!c.single) { c.single = cv.captureStream(); this.tune(c); }
    } catch (e) { /* the next picture comes soon */ } finally { c.drawing = false; }
  },
  /* use the picture that really arrives, and stop analysing as soon as there is none */
  tune(c) {
    const alive = s => !!s && s.getVideoTracks().some(t => t.readyState === "live" && !t.muted), s = alive(c.direct) ? c.direct : c.mode === "jpeg" ? c.single : null;
    const ok = c.state === "connected" && this.state === "open" && alive(s);
    if (ok && (!c.eye.on || c.eye.stream !== s)) c.eye.watch(s);
    else if (!ok && c.eye.on) c.eye.lose();
  },
  close(c) { if (c.pc) { c.pc.close(); c.pc = null; } c.direct = null; if (c.eye.on) c.eye.lose(); },
  async drop(c) {
    this.cams.delete(c.id); this.close(c);
    if (c.single) c.single.getTracks().forEach(t => t.stop());
    if (c.eye.visit) await c.eye.endVisit("camera removed");
    Hub.gone.push(...c.eye.sessionVisits);
    clearInterval(c.eye.clock); if (c.eye.video) c.eye.video.remove();
    this.emit();
  },
  gone: [],   // visits of removed cameras stay in the list of this session
  visits() { return [...this.gone, ...this.list().flatMap(c => c.eye.sessionVisits)].sort((a, b) => b.started - a.started); },

  async add() { const c = await API.post("/api/hub/cameras"); this.open(true); return c.id; },
  rename(c, name) { return API.json(`/api/hub/cameras/${c.id}`, { name }, "PUT"); },
  remove(c) { return API.req(`/api/hub/cameras/${c.id}`, { method: "DELETE" }); },
  /* after a reload the phones are still there: watch them again, unless another window does */
  async resume() {
    for (const wait of [0, 3000]) {
      await new Promise(r => setTimeout(r, wait));
      try { const d = await API.get("/api/hub"); if (!d.cameras.length) return; if (!d.watching) { this.open(); return; } } catch (e) { return; }
    }
  },
};
