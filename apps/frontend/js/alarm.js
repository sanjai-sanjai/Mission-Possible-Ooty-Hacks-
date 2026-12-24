/* The danger alarm: a banner on every page, a siren tone and a number next to Alerts. One alarm per visit. Uploads never
   sound the alarm; they only carry a "Dangerous" mark. */
"use strict";

const Alarm = {
  ctx: null, gain: null, osc: null, timer: null, playing: false,
  volume: 0.8, muted: false, current: null, lastId: null, soundAsked: false, alarmedVisits: new Set(),

  async init() {
    this.lastId = Number(sessionStorage.getItem("echoes-last-alert") || 0) || null;
    this.soundAsked = sessionStorage.getItem("echoes-sound-asked") === "1";
    await this.loadSettings();
    await this.poll(true);
    setInterval(() => this.poll(false), 10000);
  },
  async loadSettings() {
    try {
      const s = (await API.get("/api/settings")).settings;
      this.volume = s.alarm_volume; this.muted = s.alarm_muted;
      const lv = localStorage.getItem("echoes-alarm-local");
      if (lv) { const o = JSON.parse(lv); this.volume = o.volume ?? this.volume; this.muted = o.muted ?? this.muted; }
    } catch (e) { /* defaults */ }
  },
  saveLocal() { localStorage.setItem("echoes-alarm-local", JSON.stringify({ volume: this.volume, muted: this.muted })); },

  /* unread badge + alerts raised by another window or device */
  async poll(first) {
    let d;
    try { d = await API.get("/api/alerts?limit=5"); } catch (e) { return; }
    const b = $("#alerts-badge");
    if (b) { b.hidden = !d.unread; b.textContent = d.unread > 99 ? "99+" : String(d.unread || ""); }
    const newest = d.items[0];
    if (!newest) return;
    if (first && this.lastId == null) { this.setLast(newest.id); return; }
    const fresh = d.items.filter(a => a.id > (this.lastId || 0) && !a.acknowledged).reverse();
    for (const a of fresh) {
      const age = (Date.now() - new Date(a.created + (a.created.endsWith("Z") ? "" : "Z"))) / 1000;
      if (!this.alarmedVisits.has(a.visit_id) && age < 180) this.trigger(a, true);
    }
    this.setLast(newest.id);
  },
  setLast(id) { this.lastId = Math.max(this.lastId || 0, id); sessionStorage.setItem("echoes-last-alert", String(this.lastId)); },

  /* a dangerous species on the live camera: banner on every tab + sound (once per visit) */
  trigger(a, sound = true) {
    if (a.visit_id && this.alarmedVisits.has(a.visit_id) && this.current && this.current.visit_id === a.visit_id) { this.current = Object.assign(this.current, a); this.render(); return; }
    if (a.visit_id) this.alarmedVisits.add(a.visit_id);
    this.current = a;
    this.render();
    if (sound) this.play();
    if (a.id) this.setLast(a.id);
    this.poll(false);
  },
  render() {
    const box = $("#alert-banner"), a = this.current;
    if (!box) return;
    if (!a) { box.hidden = true; box.replaceChildren(); return; }
    const shot = a.screenshot ? h("img", { src: a.screenshot, alt: "", onerror: e => e.target.remove() }) : null;
    box.hidden = false;
    box.replaceChildren(h("div", { class: "ab-inner" }, shot,
      h("div", { class: "ab-text" }, h("b", {}, `Danger: ${a.common || a.species || "dangerous animal"}`),
        h("span", {}, [a.camera, fmt.when(a.created || new Date().toISOString()), Place.name(a.place || Place.here)].filter(Boolean).join(", "))),
      h("div", { class: "row" },
        this.needsSoundPermission() ? h("button", { class: "btn small ghost", type: "button", onclick: () => this.enableSound() }, "Turn on sound") : h("button", { class: "btn small ghost", type: "button", onclick: () => this.stop() }, "Stop sound"),
        a.visit_id ? h("a", { class: "btn small ghost", href: `#/history/${a.visit_id}` }, "See it") : null,
        a.id ? h("button", { class: "btn small", type: "button", onclick: () => this.acknowledge(a) }, "Mark as seen")
          : h("button", { class: "btn small", type: "button", onclick: () => { this.stop(); this.current = null; this.render(); } }, "Close"))));
  },
  async acknowledge(a) {
    this.stop();
    try { await API.post(`/api/alerts/${a.id}/acknowledge`); }
    catch (e) { toast(String(e.message), true); }
    this.current = null; this.render(); this.poll(false);
    if (typeof PAGES !== "undefined" && location.hash.startsWith("#/alerts")) route();
  },

  /* sound */
  ensureCtx() {
    if (!this.ctx) { const C = window.AudioContext || window.webkitAudioContext; if (!C) return null; this.ctx = new C(); }
    return this.ctx;
  },
  needsSoundPermission() { return !this.soundAsked && (!this.ctx || this.ctx.state === "suspended"); },
  async enableSound() {
    const c = this.ensureCtx();
    if (c) await c.resume().catch(() => {});
    this.soundAsked = true; sessionStorage.setItem("echoes-sound-asked", "1");
    this.render();
    if (this.current && !this.muted && !this.playing) this.play();
  },
  async play(testMs) {
    if (this.muted) return;
    const c = this.ensureCtx();
    if (!c) return;
    if (c.state === "suspended") { await c.resume().catch(() => {}); if (c.state === "suspended") { this.render(); return; } }
    this.stop();
    this.gain = c.createGain(); this.gain.gain.value = 0.25 * this.volume; this.gain.connect(c.destination);
    this.osc = c.createOscillator(); this.osc.type = "square"; this.osc.connect(this.gain); this.osc.start();
    let hi = false;
    const tick = () => { if (this.osc) this.osc.frequency.setValueAtTime((hi = !hi) ? 960 : 640, c.currentTime); };
    tick(); this.timer = setInterval(tick, 420); this.playing = true;
    if (testMs) setTimeout(() => this.stop(), testMs);
    else setTimeout(() => this.stop(), 60000);  // the banner stays; the sound stops after a minute
  },
  stop() {
    clearInterval(this.timer); this.timer = null;
    try { if (this.osc) this.osc.stop(); } catch (e) { /* already stopped */ }
    this.osc = null; if (this.gain) this.gain.disconnect(); this.gain = null; this.playing = false;
  },
  setVolume(v) { this.volume = v; if (this.gain) this.gain.gain.value = 0.25 * v; this.saveLocal(); },
  test() { this.soundAsked = true; sessionStorage.setItem("echoes-sound-asked", "1"); this.play(2500); },
};
