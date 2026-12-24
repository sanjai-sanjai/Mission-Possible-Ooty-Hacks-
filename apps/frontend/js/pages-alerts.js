/* Alerts: the dangerous animals the live camera saw, and which animals should sound the alarm. */
"use strict";

PAGES.alerts = {
  title: "Alerts", async render(root) {
    const list = h("div"), folds = h("div", { class: "folds" });
    root.append(h("h1", {}, "Alerts"), h("p", { class: "lede" }, "When the live camera sees a dangerous animal, an alarm sounds and it is listed here."), list, folds);
    let shown = "";
    const get = () => API.get("/api/alerts?limit=100");
    const show = d => {
      shown = JSON.stringify(d.items);
      if (!d.items.length) return empty("No dangerous animal seen yet.");
      return [d.items.some(a => !a.acknowledged) && d.items.length > 1 ? h("div", { class: "row end", style: { marginBottom: "14px" } }, h("button", { class: "linkish", type: "button", onclick: () => markAll(d.items) }, "Mark all as seen")) : null,
        h("div", { class: "alerts" }, d.items.map(a => h("div", { class: "alert-row" + (a.acknowledged ? "" : " new") },
          a.screenshot ? h("img", { src: a.screenshot, alt: "", loading: "lazy", onerror: e => e.target.replaceWith(h("span", { class: "nopic" }, icon("camera"))) }) : h("span", { class: "nopic" }, icon("camera")),
          h("div", {}, h("b", {}, a.common || a.species || "Dangerous animal"), h("div", { class: "line" }, h("span", {}, fmt.when(a.created)), h("span", { class: "where" }, icon("pin", "sm"), [a.camera, Place.name(a.place) || "No location"].filter(Boolean).join(", ")))),
          h("div", { class: "row" }, a.acknowledged ? null : h("button", { class: "btn small", type: "button", onclick: () => Alarm.acknowledge(a) }, "Mark as seen"), h("a", { class: "btn ghost small", href: `#/history/${enc(a.visit_id)}` }, "Open")))))];
    };
    const markAll = async items => { try { for (const a of items.filter(x => !x.acknowledged)) await API.post(`/api/alerts/${a.id}/acknowledge`); await API.post("/api/alerts/read-all"); Alarm.poll(false); load(); } catch (e) { toast(e.message, true); } };
    const load = () => section(list, async () => show(await get()));
    const t = setInterval(async () => { try { const d = await get(); if (JSON.stringify(d.items) !== shown && list.isConnected) list.replaceChildren(...[show(d)].flat().filter(Boolean)); } catch (e) { /* next time */ } }, 10000);
    root._cleanup = () => clearInterval(t);
    await load();
    const sp = await API.get("/api/supported-species"), names = sp.items.filter(s => sp.dangerous.includes(s.taxon_id)).map(s => s.common || s.species);
    folds.append(fold("Dangerous animals", () => dangerPicker(sp), { hint: names.length ? names.slice(0, 4).join(", ") + (names.length > 4 ? ` and ${names.length - 4} more` : "") : "none chosen" }), fold("Alarm sound", alarmSound));
  },
};

function dangerPicker(d) {
  const chosen = new Set(d.dangerous), search = h("input", { type: "search", placeholder: "Search for an animal", "aria-label": "Search animals" }), ul = h("div", { class: "picker", role: "group", "aria-label": "Animals" });
  const items = d.items.slice().sort((a, b) => (d.dangerous.includes(b.taxon_id) - d.dangerous.includes(a.taxon_id)) || (a.common || a.species).localeCompare(b.common || b.species));
  const save = h("button", { class: "btn small", type: "button", onclick: async () => { try { await API.json("/api/settings", { dangerous_taxa: [...chosen] }, "PUT"); toast("Saved"); route(); } catch (e) { toast(e.message, true); } } }, "Save");
  const draw = () => {
    const q = search.value.trim().toLowerCase(), rows = items.filter(s => !q || `${s.common} ${s.species}`.toLowerCase().includes(q));
    ul.replaceChildren(...(rows.length ? rows.map(s => h("label", { class: "pick" }, h("input", { type: "checkbox", checked: chosen.has(s.taxon_id), onchange: e => { e.target.checked ? chosen.add(s.taxon_id) : chosen.delete(s.taxon_id); } }), s.common || s.species)) : [h("p", { class: "muted" }, "No animal matches.")]));
  };
  search.oninput = draw; draw();
  return h("div", { class: "stack" }, h("p", { class: "muted" }, "Tick the animals that should sound the alarm."), search, ul, save);
}

function alarmSound() {
  const vol = h("input", { type: "range", min: 0, max: 1, step: 0.05, value: Alarm.volume, oninput: () => Alarm.setVolume(Number(vol.value)) });
  const on = h("input", { type: "checkbox", checked: !Alarm.muted, onchange: () => { Alarm.muted = !on.checked; Alarm.saveLocal(); if (Alarm.muted) Alarm.stop(); } });
  return h("div", { class: "stack", style: { maxWidth: "420px" } }, h("label", { class: "inline" }, on, "Play a sound"), h("label", {}, "Volume", vol),
    h("div", { class: "row" }, h("button", { class: "btn ghost small", type: "button", onclick: () => Alarm.test() }, "Test the sound"), h("button", { class: "btn ghost small", type: "button", onclick: () => Alarm.stop() }, "Stop")),
    h("p", { class: "faint" }, "Browsers allow sound only after a click, so test it once before you rely on it."));
}
