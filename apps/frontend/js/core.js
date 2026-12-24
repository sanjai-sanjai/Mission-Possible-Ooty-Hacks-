/* Core: API client, DOM helpers, icons, and the loading / empty / error states. Every value shown comes from the API. */
"use strict";

const PAGES = {};
const CATS = ["KNOWN_SPECIES", "UNFAMILIAR_BIOLOGICAL_PATTERN", "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION",
  "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE"];
const CAT_LABEL = {
  KNOWN_SPECIES: "Known species",
  UNFAMILIAR_BIOLOGICAL_PATTERN: "Unfamiliar",
  ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION: "No animal",
  AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE: "Not sure",
};
/* validated categorical colours in a fixed order; the name is always written next to them. The 3D map has a dark
   surface, so it uses its own steps of the same colours. */
const CAT_COLOR = {
  KNOWN_SPECIES: "#257de0", UNFAMILIAR_BIOLOGICAL_PATTERN: "#f47230",
  ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION: "#00b894", AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE: "#f2a600",
};
const CAT_DARK = {
  KNOWN_SPECIES: "#338ced", UNFAMILIAR_BIOLOGICAL_PATTERN: "#e76624",
  ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION: "#00a888", AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE: "#d28e05",
};

class ApiError extends Error { constructor(status, msg, body) { super(msg); this.status = status; this.body = body; } }
const API = {
  async req(path, opts = {}) {
    let r;
    try { r = await fetch(path, opts); } catch (e) {
      throw new ApiError(0, "ECHOES is not running. Start it, then reload this page.");
    }
    const ct = r.headers.get("content-type") || "";
    const body = ct.includes("application/json") ? await r.json().catch(() => null) : await r.text();
    if (!r.ok) {
      let msg = body && body.detail !== undefined ? body.detail : body;
      if (typeof msg !== "string") msg = JSON.stringify(msg);
      throw new ApiError(r.status, msg || r.statusText, body);
    }
    return body;
  },
  get(path) { return API.req(path); },
  post(path, data) {
    let body = data;
    if (data && !(data instanceof FormData)) { body = new FormData(); Object.entries(data).forEach(([k, v]) => v != null && body.append(k, v)); }
    return API.req(path, { method: "POST", body });
  },
  json(path, data, method = "POST") {
    return API.req(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data || {}) });
  },
};

/* DOM */
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat(Infinity)) {
    if (k == null || k === false) continue;
    el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
  return el;
}
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const enc = encodeURIComponent;

const ICON = {
  home: "M4 11.5 12 5l8 6.5V19a1 1 0 0 1-1 1h-4.5v-5h-5v5H5a1 1 0 0 1-1-1z",
  identify: "M4 9V6a2 2 0 0 1 2-2h3M15 4h3a2 2 0 0 1 2 2v3M20 15v3a2 2 0 0 1-2 2h-3M9 20H6a2 2 0 0 1-2-2v-3M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
  camera: "M4 7h10a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1zM15 11l6-3v8l-6-3",
  hub: "M4 5h7v6H4zM13 5h7v6h-7zM4 13h7v6H4zM13 13h7v6h-7z",
  history: "M4.6 9.5A8 8 0 1 1 4 12M4 4.5v5h5M12 8v4.5l3 2",
  alerts: "M6 16v-5a6 6 0 0 1 12 0v5l1.5 2h-15zM10 20.7a2.1 2.1 0 0 0 4 0",
  map: "M2.5 19 9 7l4.2 7.4 2.6-4L21.5 19zM6.9 11l2.1 1.5L11 11",
  ghost: "M6 20v-9a6 6 0 0 1 12 0v9l-2.4-1.8-1.8 1.8-1.8-1.8-1.8 1.8-1.8-1.8zM9.8 11h.01M14.2 11h.01",
  species: "M5 19C5 10 11 5 20 5c0 9-5 14-13 13M5 19c2-5 5-8 10-10",
  unknown: "M12 3.5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 0 0 0-17zM9.6 9.5a2.5 2.5 0 1 1 3.4 2.3c-.7.3-1 .8-1 1.6v.3M12 16.8h.01",
  about: "M12 6.5C10 5 7 4.5 4 5v13c3-.5 6 0 8 1.5 2-1.5 5-2 8-1.5V5c-3-.5-6 0-8 1.5zM12 6.5v13",
  search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM20 20l-4-4",
  pin: "M12 21c4-4.5 6.5-7.7 6.5-11a6.5 6.5 0 1 0-13 0c0 3.3 2.5 6.5 6.5 11zM12 7.7a2.3 2.3 0 1 0 0 4.6 2.3 2.3 0 0 0 0-4.6z",
  sound: "M4 10v4M8 7v10M12 4v16M16 8v8M20 10.5v3",
  photo: "M5 5h14a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zM4 16l4.5-4.5 4 4L15 13l5 5M15.5 8.7h.01",
  video: "M5 5h14a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zM10 9l5 3-5 3z",
  check: "M5 12.5l4.5 4.5L19 7.5", cross: "M6 6l12 12M18 6L6 18", back: "M14.5 6l-6 6 6 6", enlarge: "M9 4H4v5M15 20h5v-5M4 4l6 6M20 20l-6-6", pen: "M4 20l1-4.5L16 4.5l3.5 3.5L8.5 19zM14 6.5l3.5 3.5",
};
function icon(name, cls = "") {
  const ns = "http://www.w3.org/2000/svg", s = document.createElementNS(ns, "svg"), p = document.createElementNS(ns, "path");
  s.setAttribute("viewBox", "0 0 24 24"); s.setAttribute("class", `icon ${cls}`.trim()); s.setAttribute("aria-hidden", "true");
  p.setAttribute("d", ICON[name] || ""); s.append(p);
  return s;
}

/* formatting */
function asDate(s) { if (!s) return null; const d = new Date(/Z$|[+-]\d\d:\d\d$/.test(s) ? s : s + "Z"); return isNaN(d) ? null : d; }
const fmt = {
  n(v, d = 0) { return v == null || Number.isNaN(v) ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }); },
  p(v, d = 0) { return v == null || Number.isNaN(v) ? "—" : (100 * v).toFixed(d) + "%"; },
  f(v, d = 3) { return v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d); },
  time(s) { const d = asDate(s); return d ? d.toLocaleTimeString("en-GB", { hour: "numeric", minute: "2-digit", hour12: true }).replace(/ (am|pm)$/i, m => m.toLowerCase()) : "—"; },
  day(s) { const d = asDate(s); return d ? d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }) : "—"; },
  dt(s) { return asDate(s) ? `${fmt.day(s)}, ${fmt.time(s)}` : s || "—"; },
  /* "Today, 10:39 am", "Yesterday, 4:12 pm", "21 Dec 2026, 3:19 pm" */
  when(s) {
    const d = asDate(s); if (!d) return "—";
    const start = x => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime(), days = Math.round((start(new Date()) - start(d)) / 864e5);
    return `${days === 0 ? "Today" : days === 1 ? "Yesterday" : fmt.day(s)}, ${fmt.time(s)}`;
  },
  date(s) { return s ? s.slice(0, 10) : "—"; },
  ms(v) { return v == null ? "—" : v < 1000 ? `${v.toFixed(0)} ms` : `${(v / 1000).toFixed(1)} s`; },
  sp(o) { return o && (o.common || o.species || o.name) ? `${o.common ? o.common + " " : ""}${o.species || o.name ? "(" + (o.species || o.name) + ")" : ""}`.trim() : "—"; },
};
function plural(n, one, many) { return `${fmt.n(n)} ${n === 1 ? one : many || one + "s"}`; }

function cat(c) { return h("span", { class: `cat ${c || "none"}` }, c ? CAT_LABEL[c] || c : "Not analysed yet"); }

/* states */
function loading(msg = "Loading…") { return h("div", { class: "state", role: "status" }, h("span", { class: "spinner" }), msg); }
function empty(msg, hint) { return h("div", { class: "state" }, h("div", {}, msg), hint ? h("div", { class: "faint", html: hint }) : null); }
function errorBox(e, retry) {
  const hint = { 404: "It may have been deleted.", 401: "This part works only on the computer that runs ECHOES.", 403: "This part works only on the computer that runs ECHOES.",
    503: "The models may still be starting. Try again in a minute." }[e.status];
  return h("div", { class: "state error", role: "alert" }, h("div", {}, String(e.message || e)), hint ? h("div", { class: "faint" }, hint) : null,
    retry ? h("button", { class: "btn ghost small", type: "button", style: { marginTop: "12px" }, onclick: retry }, "Try again") : null);
}
async function section(container, fn, msg) {
  container.replaceChildren(loading(msg));
  try { const out = await fn(); container.replaceChildren(...[out].flat(Infinity).filter(Boolean)); }
  catch (e) { console.error(e); container.replaceChildren(errorBox(e, () => section(container, fn, msg))); }
}
function toast(msg, isErr = false) {
  document.querySelectorAll(".toast").forEach(t => t.remove());
  const t = h("div", { class: "toast" + (isErr ? " error" : ""), role: "status" }, msg);
  document.body.append(t); setTimeout(() => t.remove(), isErr ? 7000 : 4000);
}

/* building blocks */
function card(title, body, extra) {
  return h("section", { class: "card" }, title ? h("div", { class: "card-head" }, h("h2", {}, title), extra || null) : null, body);
}
function tile(label, value, sub, swatch) {
  return h("div", { class: "tile" }, h("div", { class: "label" }, swatch ? h("span", { class: "swatch", style: { background: swatch } }) : null, label),
    h("div", { class: "value" }, value), sub ? h("div", { class: "sub" }, sub) : null);
}
/* a heading row for a part of a page */
function block(title, ...kids) { return h("section", { class: "block" }, h("div", { class: "block-head" }, h("h2", {}, title)), kids); }
/* closed until the reader opens it; `body` may be a function (also async), so charts are drawn at their real size */
function fold(title, body, opts = {}) {
  const box = h("div", { class: "fold-body" }), d = h("details", { class: "fold", id: opts.id }, h("summary", {}, h("span", {}, title, opts.hint ? h("small", {}, `  ${opts.hint}`) : null)), box);
  let done = false;
  const fill = () => { if (done) return; done = true; if (typeof body === "function") section(box, async () => body()); else box.append(...[body].flat(Infinity).filter(Boolean)); };
  d.addEventListener("toggle", () => { if (d.open) fill(); });
  if (opts.open) { d.open = true; fill(); }
  return d;
}
/* one choice out of a few: items [[value, label], ...] */
function segment(items, value, onpick, label) {
  const box = h("div", { class: "seg", role: "group", "aria-label": label });
  const paint = () => { for (const b of box.children) b.setAttribute("aria-pressed", String(b.dataset.v === String(value))); };
  box.append(...items.map(([v, l]) => h("button", { type: "button", "data-v": v, onclick: () => { if (String(v) === String(value)) return; value = v; paint(); onpick(v); } }, l)));
  paint();
  box.set = v => { value = v; paint(); };
  return box;
}
function table(cols, rows, onClick) {
  const tb = h("tbody");
  for (const r of rows) {
    const tr = h("tr", { class: onClick ? "click" : null, onclick: onClick ? () => onClick(r) : null, tabindex: onClick ? 0 : null,
      onkeydown: onClick ? e => { if (e.key === "Enter") onClick(r); } : null });
    for (const c of cols) {
      const v = c.render ? c.render(r) : r[c.key];
      tr.append(h("td", { class: [c.num ? "num" : "", c.nowrap ? "nowrap" : ""].join(" ").trim() || null }, v instanceof Node ? v : v == null ? "—" : String(v)));
    }
    tb.append(tr);
  }
  return h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, cols.map(c => h("th", { class: c.num ? "num" : null }, c.label)))), tb));
}
function kv(obj) {
  const dl = h("dl", { class: "kv" });
  for (const [k, v] of Object.entries(obj)) { dl.append(h("dt", {}, k), h("dd", {}, v instanceof Node ? v : v == null || v === "" ? "—" : String(v))); }
  return dl;
}
/* facts with a value only: empty ones are left out */
function facts(rows) {
  const dl = h("dl", { class: "facts" });
  for (const [k, v] of rows) if (v != null && v !== "" && v !== false && v !== "Not available") dl.append(h("dt", {}, k), h("dd", {}, v));
  return dl;
}
function bar(v, color) { return h("div", { class: "bar-h", title: fmt.p(v, 1) }, h("i", { style: { width: `${Math.max(0, Math.min(1, v || 0)) * 100}%`, background: color || "" } })); }
function obsLink(id, label) { return h("a", { href: `#/obs/${enc(id)}` }, label || id); }
function backLink(href, label) { return h("a", { class: "back", href }, icon("back", "sm"), label); }

/* one picture, one name, one or two quiet lines: the same card everywhere */
function picCard({ href, img, kind = "photo", title, lines = [], danger = false, badge = null }) {
  const none = () => h("span", { class: "nopic" }, icon(kind === "sound" ? "sound" : kind === "video" || kind === "camera" ? "video" : "photo"), kind === "sound" ? "Sound" : null);
  const pic = h("span", { class: "pic" }, img ? h("img", { src: img, alt: "", loading: "lazy", onerror: e => e.target.replaceWith(none()) }) : none(),
    danger ? h("span", { class: "danger-badge" }, "Dangerous") : badge ? h("span", { class: "chip" }, badge) : null);
  return h("a", { class: "pic-card", href }, pic, h("b", {}, title), lines.filter(Boolean).map(l => h("span", { class: "line" }, l)));
}
function answerName(o) {
  return o.common || o.species || { UNFAMILIAR_BIOLOGICAL_PATTERN: "Unfamiliar animal", ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION: "No animal found",
    AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE: "Not sure" }[o.decision] || (o.status === "failed" ? "Could not be analysed" : o.status && o.status !== "done" ? "Being analysed" : "No answer yet");
}
function thumbCard(o) {
  return picCard({ href: `#/obs/${enc(o.id)}`, img: o.thumb, kind: o.has_image ? "photo" : "sound", title: answerName(o),
    lines: [o.observed_at || o.created ? fmt.day(o.observed_at || o.created) : null, o.place ? [icon("pin", "sm"), Place.says(o.place, /^live/.test(o.origin || "") ? "camera" : o.has_image ? "photo" : "sound")] : null] });
}
async function pollJob(id, onUpdate, timeoutMs = 15 * 60 * 1000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    const j = await API.get(`/api/jobs/${id}`);
    onUpdate && onUpdate(j);
    if (["completed", "failed", "cancelled"].includes(j.status)) return j;
    await new Promise(r => setTimeout(r, 1000));
  }
  throw new Error("This is taking too long. Try again.");
}
