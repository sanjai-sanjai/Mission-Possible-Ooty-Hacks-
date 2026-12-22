/* Router, navigation, readiness and API key handling. */
"use strict";

const NAV = [["overview", "Overview"], ["lab", "Multimodal lab"], ["acoustic", "Acoustic analysis"], ["visual", "Visual analysis"],
  ["reasoning", "Multimodal reasoning"], ["discovery", "Unknown discovery"], ["map", "Ecological map"], ["live", "Live camera"],
  ["history", "History"], ["alerts", "Alerts"], ["species", "Species info"], ["ghost", "Ghost Lens"]];

function buildNav() {
  $("#nav").replaceChildren(...NAV.map(([k, l], i) => h("li", {}, h("a", { href: `#/${k}`, "data-k": k }, h("span", { class: "num" }, String(i + 1)), l,
    k === "alerts" ? h("span", { class: "nav-badge", id: "alerts-badge", hidden: true, "aria-label": "unread alerts" }) : null,
    k === "live" ? h("span", { class: "nav-live", id: "live-dot", hidden: true, title: "camera on" }) : null))));
}

async function route() {
  const [, page = "overview", arg] = location.hash.split("/");
  const p = PAGES[page] || PAGES.overview;
  document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("on", a.dataset.k === page || (page === "obs" && false)));
  document.title = `${p.title} · ECHOES`;
  const view = $("#view");
  if (window.Live) Live.park();  // the camera keeps running on every tab
  if (view._cleanup) { try { view._cleanup(); } catch (e) { /* ignore */ } view._cleanup = null; }
  view.replaceChildren();
  try { await p.render(view, arg); } catch (e) { console.error(e); view.append(errorBox(e)); }
  view.focus({ preventScroll: true });
}

async function readiness() {
  const box = $("#ready-box");
  try {
    const r = await fetch("/api/ready", { headers: API.key() ? { "X-API-Key": API.key() } : {} });
    const d = await r.json();
    const ok = d.ready;
    box.replaceChildren(h("div", {}, h("span", { class: "dot", style: { background: ok ? "#0aac23" : "#fbb315" } }), ok ? "Models ready" : "Not ready"),
      h("div", { class: "faint" }, ok ? `warm-up: ${d.warmup.status}` : `missing: ${(d.missing || []).join(", ") || Object.keys(d.warmup.errors || {}).join(", ")}`));
  } catch (e) {
    box.replaceChildren(h("div", {}, h("span", { class: "dot", style: { background: "#dc3c3d" } }), "Service unreachable"));
  }
}

async function whoami() {
  const chip = $("#role-chip");
  if (!API.key()) {
    try { await API.get("/api/audit?limit=1"); chip.textContent = "full access"; chip.className = "chip ok"; }
    catch (e) { chip.textContent = "viewer (no key)"; }
    return;
  }
  try {
    await API.get("/api/audit?limit=1"); chip.textContent = "admin";
  } catch (e) {
    if (e.status === 401) { chip.textContent = "invalid key"; chip.className = "chip bad"; return; }
    chip.textContent = "researcher or viewer key";
  }
  chip.className = "chip ok";
}

document.addEventListener("DOMContentLoaded", () => {
  buildNav();
  window.addEventListener("hashchange", route);
  $("#search").addEventListener("submit", async e => {
    e.preventDefault();
    const q = $("#search-q").value.trim();
    if (!q) return;
    const view = $("#view");
    view.replaceChildren(h("h1", {}, `Search: ${q}`));
    const box = h("div"); view.append(box);
    await section(box, async () => {
      const r = await API.get(`/api/observations?q=${encodeURIComponent(q)}&size=60`);
      return r.items.length ? h("div", { class: "thumbs" }, r.items.map(thumbCard)) : empty("No matches.");
    });
  });
  const dlg = $("#key-dialog");
  $("#key-btn").onclick = () => { $("#key-input").value = API.key(); dlg.showModal(); };
  dlg.addEventListener("close", () => {
    if (dlg.returnValue === "save") API.setKey($("#key-input").value.trim());
    if (dlg.returnValue === "clear") API.setKey("");
    whoami(); readiness(); Alarm.poll(false);
    if (dlg.returnValue === "save" || dlg.returnValue === "clear") route();
  });
  route(); readiness(); whoami();
  Alarm.init();
  setInterval(readiness, 30000);
});
