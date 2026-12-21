/* Core: API client, DOM helpers, loading / empty / error states. Every value shown comes from the API. */
"use strict";

const CATS = ["KNOWN_SPECIES", "UNFAMILIAR_BIOLOGICAL_PATTERN", "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION",
  "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE"];
const CAT_LABEL = {
  KNOWN_SPECIES: "Known species",
  UNFAMILIAR_BIOLOGICAL_PATTERN: "Unfamiliar pattern",
  ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION: "Noise / false detection",
  AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE: "Ambiguous / insufficient",
};
const CAT_COLOR = {
  KNOWN_SPECIES: "#338ced", UNFAMILIAR_BIOLOGICAL_PATTERN: "#e76624",
  ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION: "#00a888", AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE: "#d28e05",
};

const API = {
  key() { return sessionStorage.getItem("echoes-key") || ""; },
  setKey(k) { k ? sessionStorage.setItem("echoes-key", k) : sessionStorage.removeItem("echoes-key"); },
  async req(path, opts = {}) {
    const headers = Object.assign({}, opts.headers || {});
    if (API.key()) headers["X-API-Key"] = API.key();
    let r;
    try {
      r = await fetch(path, Object.assign({}, opts, { headers }));
    } catch (e) {
      throw new ApiError(0, "The ECHOES service is not reachable. Start it with `make run`.");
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
};
class ApiError extends Error { constructor(status, msg, body) { super(msg); this.status = status; this.body = body; } }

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

/* formatting */
const fmt = {
  n(v, d = 0) { return v == null || Number.isNaN(v) ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }); },
  p(v, d = 0) { return v == null || Number.isNaN(v) ? "—" : (100 * v).toFixed(d) + "%"; },
  f(v, d = 3) { return v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d); },
  dt(s) { if (!s) return "—"; const d = new Date(s.endsWith("Z") || s.includes("+") ? s : s + "Z"); return isNaN(d) ? s : d.toLocaleString(); },
  date(s) { if (!s) return "—"; return s.slice(0, 10); },
  ms(v) { return v == null ? "—" : v < 1000 ? `${v.toFixed(0)} ms` : `${(v / 1000).toFixed(1)} s`; },
  sp(o) { return o && (o.common || o.species || o.name) ? `${o.common ? o.common + " " : ""}${o.species || o.name ? "(" + (o.species || o.name) + ")" : ""}`.trim() : "—"; },
};

function cat(c) { return h("span", { class: `cat ${c || "none"}` }, c ? CAT_LABEL[c] || c : "not analysed"); }

/* states */
function loading(msg = "Loading…") { return h("div", { class: "state" }, h("span", { class: "spinner" }), msg); }
function empty(msg, hint) { return h("div", { class: "state" }, h("div", {}, msg), hint ? h("div", { class: "faint", style: { marginTop: "6px" }, html: hint }) : null); }
function errorBox(e) {
  const hint = e.status === 503 || e.status === 404 ? "The required model or report may not exist yet. Run the pipeline stages shown in the README." :
    e.status === 401 || e.status === 403 ? "This needs a key with more access. Use the API key button at the top right." : "";
  return h("div", { class: "state error", role: "alert" }, h("b", {}, e.status ? `Error ${e.status}: ` : "Error: "), String(e.message || e),
    hint ? h("div", { class: "faint", style: { marginTop: "6px" } }, hint) : null);
}
async function section(container, fn, msg) {
  container.replaceChildren(loading(msg));
  try { const out = await fn(); container.replaceChildren(...[].concat(out).filter(Boolean)); }
  catch (e) { console.error(e); container.replaceChildren(errorBox(e)); }
}
function toast(msg, isErr = false) {
  const t = h("div", { class: "toast" + (isErr ? " error" : ""), role: "status" }, msg);
  document.body.append(t); setTimeout(() => t.remove(), isErr ? 7000 : 4000);
}
function card(title, body, extra) {
  return h("section", { class: "card" }, title ? h("div", { class: "card-head" }, h("h2", {}, title), extra || null) : null, body);
}
function tile(label, value, sub, swatch) {
  return h("div", { class: "tile" }, h("div", { class: "label" }, swatch ? h("span", { class: "swatch", style: { background: swatch } }) : null, label),
    h("div", { class: "value num" }, value), sub ? h("div", { class: "sub" }, sub) : null);
}
function table(cols, rows, onClick) {
  const tb = h("tbody");
  for (const r of rows) {
    const tr = h("tr", { class: onClick ? "click" : null, onclick: onClick ? () => onClick(r) : null, tabindex: onClick ? 0 : null,
      onkeydown: onClick ? e => { if (e.key === "Enter") onClick(r); } : null });
    for (const c of cols) {
      const v = c.render ? c.render(r) : r[c.key];
      tr.append(h("td", { class: c.num ? "num" : null }, v instanceof Node ? v : v == null ? "—" : String(v)));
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
function bar(v, color) { return h("div", { class: "bar-h", title: fmt.p(v, 1) }, h("i", { style: { width: `${Math.max(0, Math.min(1, v || 0)) * 100}%`, background: color || "" } })); }
function obsLink(id, label) { return h("a", { href: `#/obs/${encodeURIComponent(id)}` }, label || id); }
function thumbCard(o) {
  return h("a", { class: "thumb", href: `#/obs/${encodeURIComponent(o.id)}` },
    h("div", { class: "img", style: o.thumb ? { backgroundImage: `url("${o.thumb}")` } : null }, o.thumb ? "" : (o.has_audio ? "audio" : "no image")),
    h("div", { class: "meta" }, h("b", {}, o.common || o.species || (o.decision ? CAT_LABEL[o.decision] : o.status)), cat(o.decision)));
}
async function pollJob(id, onUpdate, timeoutMs = 15 * 60 * 1000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    const j = await API.get(`/api/jobs/${id}`);
    onUpdate && onUpdate(j);
    if (["completed", "failed", "cancelled"].includes(j.status)) return j;
    await new Promise(r => setTimeout(r, 1500));
  }
  throw new Error("timed out waiting for the job");
}
