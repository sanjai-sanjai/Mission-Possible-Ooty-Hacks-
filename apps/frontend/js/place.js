/* Where this laptop is, and where something was recorded.

   The browser asks once for permission. The position goes only to ECHOES on this computer, and its name ("Near Ooty")
   comes from a list inside ECHOES, so it is never looked up online. Three kinds of place, never mixed up:
     device  the browser reported it at that moment
     saved   the browser reported nothing, so this is the last known one
     manual  a person set it: this is where the animal was recorded */
"use strict";

const Place = {
  here: null,      // the best place known for this laptop
  state: "idle",   // idle | asking | ok | blocked | unavailable
  _run: null, _subs: new Set(),

  sub(fn) { this._subs.add(fn); return () => this._subs.delete(fn); },
  _set(state, here) { this.state = state; if (here !== undefined) this.here = here; this._subs.forEach(fn => fn()); },

  /* ask the browser; until it answers (or if it cannot) the last known place is used */
  find() { return this._run || (this._run = this._find()); },
  async _find() {
    let byHand = false;
    this._set("asking");
    try { const s = await API.get("/api/settings"); byHand = !!s.place && s.settings.camera_place_source === "manual"; this._set("asking", s.place || null); } catch (e) { /* the browser may still know */ }
    if (byHand) { this._set("ok"); return this.here; }
    try { await this.save(await this.ask()); } catch (e) { this._set(e.code === 1 ? "blocked" : "unavailable"); }
    return this.here;
  },
  ask() {
    return new Promise((ok, no) => {
      if (!navigator.geolocation) { no({ code: 2 }); return; }
      navigator.geolocation.getCurrentPosition(p => ok({ lat: p.coords.latitude, lon: p.coords.longitude, accuracy_m: Math.round(p.coords.accuracy), source: "device" }), no,
        { enableHighAccuracy: true, timeout: 15000, maximumAge: 120000 });
    });
  },
  async save(p) {
    const r = await API.json("/api/settings", { camera_lat: p.lat, camera_lon: p.lon, camera_accuracy_m: p.accuracy_m, camera_place_source: p.source === "manual" ? "manual" : "device" }, "PUT");
    this._set("ok", Object.assign({}, r.place, { source: p.source }));
    return this.here;
  },
  async setHere() {
    const p = await this.pick({ title: "Where is this laptop?", hint: "New camera visits and uploads are saved with this place.", start: this.here });
    if (p) try { await this.save(p); toast("Location saved"); } catch (e) { toast(e.message, true); }
  },

  /* what goes with a camera visit, and with an upload (`own` = the user said where it was recorded) */
  forCamera() { const p = this.here; return p ? { lat: p.lat, lon: p.lon, accuracy_m: p.accuracy_m, place_source: p.source } : {}; },
  forUpload(own) { const p = own || this.here; return p ? { lat: p.lat, lon: p.lon, accuracy_m: p.accuracy_m, place_source: own ? "manual" : p.source === "device" ? "device" : "saved" } : {}; },

  /* words */
  name(p) { return !p ? null : p.name || `${p.lat.toFixed(2)}, ${p.lon.toFixed(2)}`; },
  says(p, kind) {   // "Near Ooty", or "Uploaded near Ooty" when only the place of the upload is known
    const n = Place.name(p);
    if (!n || kind === "camera" || !["device", "saved"].includes(p.source)) return n;
    return `Uploaded ${p.name == null ? "at " + n : n.startsWith("Near ") ? "near " + n.slice(5) : /^\d/.test(n) ? n : "in " + n}`;
  },
  exact(p) {
    const a = p.accuracy_m, near = a == null ? "" : a < 1000 ? `, within ${Math.max(5, 5 * Math.round(a / 5))} m` : `, within about ${Math.round(a / 1000)} km`;
    return p.area ? "Approximate area only" : `${p.lat.toFixed(4)}, ${p.lon.toFixed(4)}${near}`;
  },

  /* one quiet line that keeps itself up to date */
  line(say = "", action = null) {
    const el = h("div", { class: "where" });
    const draw = () => {
      const p = this.here, wait = !p && ["idle", "asking"].includes(this.state);
      el.replaceChildren(icon("pin", "sm"), h("span", {}, p ? [say, h("b", {}, Place.name(p)), p.accuracy_m > 2000 ? " (approximate)" : ""]
        : wait ? "Finding your location. Choose Allow if the browser asks." : this.state === "blocked" ? "Location is blocked in this browser." : "Your location is not known."),
      action ? action() : h("button", { class: "linkish", type: "button", onclick: () => this.setHere() }, p ? "Change" : "Set it on a map"));
    };
    const off = this.sub(() => { if (!el.isConnected && el._was) { off(); return; } el._was = el._was || el.isConnected; draw(); });
    draw();
    return el;
  },

  /* a small dialog with a map, two numbers (for the keyboard) and the laptop's own location; gives null when cancelled */
  pick({ title, hint, start, askWhen = false, when = "" }) {
    return new Promise(done => {
      let src = start ? start.source : "manual", acc = start ? start.accuracy_m : null, map = null, dot = null, out = null;
      const lat = h("input", { type: "number", step: "any", min: -90, max: 90, required: true, placeholder: "11.41", value: start ? start.lat : null });
      const lon = h("input", { type: "number", step: "any", min: -180, max: 180, required: true, placeholder: "76.70", value: start ? start.lon : null });
      const time = askWhen ? h("input", { type: "datetime-local", value: when }) : null;
      const say = h("p", { class: "faint", role: "status" }), box = h("div", { class: "pick-map" });
      const mark = zoom => {
        if (!map || lat.value === "" || lon.value === "" || Math.abs(lat.value) > 90 || Math.abs(lon.value) > 180) return;
        const at = [Number(lat.value), Number(lon.value)];
        if (dot) dot.setLatLng(at); else dot = L.circleMarker(at, { radius: 9, color: "#fff", weight: 3, fillColor: "#5746c6", fillOpacity: 1 }).addTo(map);
        if (zoom) map.setView(at, zoom);
      };
      lat.oninput = lon.oninput = () => { src = "manual"; acc = null; mark(); };
      const gps = h("button", { class: "btn ghost", type: "button", onclick: async () => {
        say.textContent = "Finding your location. Choose Allow if the browser asks.";
        try { const p = await this.ask(); lat.value = p.lat.toFixed(5); lon.value = p.lon.toFixed(5); src = "device"; acc = p.accuracy_m; mark(13); say.textContent = ""; }
        catch (e) { say.textContent = e.code === 1 ? "Location is blocked. Click the icon left of the web address, allow Location, then try again." : "This laptop could not find its location. Click the map instead."; }
      } }, icon("pin", "sm"), "Use this laptop's location");
      const form = h("form", { class: "stack" }, h("h2", {}, title), hint ? h("p", { class: "muted" }, hint) : null, box, h("div", { class: "row" }, gps), say,
        h("div", { class: "form-grid" }, h("label", {}, "Latitude", lat), h("label", {}, "Longitude", lon), time ? h("label", {}, "Date and time (photos and sounds)", time) : null),
        h("div", { class: "row end" }, h("button", { class: "btn ghost", type: "button", onclick: () => dlg.close() }, "Cancel"), h("button", { class: "btn", type: "submit" }, "Save location")));
      const dlg = h("dialog", { class: "wide-dialog", "aria-label": title }, form);
      form.onsubmit = e => { e.preventDefault(); out = { lat: Number(lat.value), lon: Number(lon.value), accuracy_m: acc, source: src === "saved" ? "manual" : src, when: time ? time.value : "" }; dlg.close(); };
      dlg.addEventListener("close", () => { if (map) map.remove(); dlg.remove(); done(out); });
      document.body.append(dlg); dlg.showModal();
      map = L.map(box).setView([11.4, 76.7], 8);
      L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 18, referrerPolicy: "origin", attribution: "© OpenStreetMap contributors" }).addTo(map);
      map.on("click", e => { lat.value = e.latlng.lat.toFixed(5); lon.value = e.latlng.lng.toFixed(5); src = "manual"; acc = null; mark(); });
      setTimeout(() => { map.invalidateSize(); mark(12); }, 30);
    });
  },
};

/* the place of one saved record: name, exact numbers, and a way to add or change it.
   rec: {kind: camera|video|photo|sound, place, sensitive, url (PUT), fixed} */
function placeFact(rec) {
  const box = h("div");
  const draw = () => {
    const p = rec.place;
    const edit = rec.fixed ? null : h("button", { class: "linkish", type: "button", onclick: async () => {
      const n = await Place.pick({ title: "Where was it recorded?", start: p || Place.here });
      if (!n) return;
      try { const r = await API.json(rec.url, { lat: n.lat, lon: n.lon, accuracy_m: n.accuracy_m }, "PUT"); rec.place = r.place; draw(); toast("Location saved"); } catch (e) { toast(e.message, true); }
    } }, p ? "Change" : "Add location");
    if (!p && rec.fixed) { box.replaceChildren("Not recorded"); return; }
    box.replaceChildren(...[p ? h("span", {}, Place.says(p, rec.kind), " ") : null, edit, p ? h("small", {}, Place.exact(p), p.source === "saved" ? ". Last known location." : "") : null,
      p && rec.sensitive && !p.area ? h("small", {}, "This animal is threatened, so keep the exact place private.") : null].filter(Boolean));
  };
  draw();
  return box;
}
