/* The menu, the router and the search box. */
"use strict";

const NAV = [["overview", "Home", "home"], ["lab", "Identify", "identify"], ["live", "Live camera", "camera"], ["hub", "Center Hub", "hub"], ["history", "History", "history"], ["alerts", "Alerts", "alerts"], null,
  ["map", "Map", "map"], ["ghost", "Ghost Lens", "ghost"], ["species", "Species", "species"], ["discovery", "Unknown patterns", "unknown"], null, ["about", "How it works", "about"]];
/* old tab names still work; pages that belong to a menu entry light it up */
const MOVED = { acoustic: "#/results?show=audio", visual: "#/results?show=image", reasoning: "#/results?show=both" };

function buildNav() {
  $("#nav").replaceChildren(...NAV.map(n => !n ? h("li", { class: "gap", "aria-hidden": "true" }) : h("li", {}, h("a", { href: `#/${n[0]}`, "data-k": n[0] }, icon(n[2]), n[1],
    n[0] === "alerts" ? h("span", { class: "nav-badge", id: "alerts-badge", hidden: true }) : null,
    n[0] === "live" ? h("span", { class: "nav-live", id: "live-dot", hidden: true }, "On") : null,
    n[0] === "hub" ? h("span", { class: "nav-live", id: "hub-dot", hidden: true }) : null))));
}

let shownPage = "";
async function route() {
  const [, page, arg] = /^#?\/?([\w-]*)\/?(.*)$/.exec(location.hash) || [];
  if (MOVED[page]) { location.replace(MOVED[page]); return; }
  const key = PAGES[page] ? page : "overview", p = PAGES[key];
  document.querySelectorAll("#nav a").forEach(a => { const on = a.dataset.k === (p.menu || key); a.classList.toggle("on", on); on ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"); });
  document.title = key === "overview" ? "ECHOES" : `${p.title} - ECHOES`;
  $("#side").classList.remove("open"); $("#menu-btn").setAttribute("aria-expanded", "false");
  const view = $("#view");
  Live.park(); Hub.park();       // the cameras keep running on every page
  if (view._cleanup) { try { view._cleanup(); } catch (e) { console.error(e); } view._cleanup = null; }
  view.replaceChildren(); view.className = p.wide ? "wide" : "";
  window.scrollTo(0, 0);
  const first = !shownPage; shownPage = key;
  try { await p.render(view, arg || undefined); } catch (e) { console.error(e); view.append(errorBox(e, route)); }
  if (!first && shownPage === key && !view.contains(document.activeElement)) view.focus({ preventScroll: true });
}

/* shown only while something is wrong or still starting */
async function readiness() {
  const box = $("#ready-box");
  let say = "";
  try {
    const d = await (await fetch("/api/ready")).json();
    if (!d.ready) say = (d.missing || []).length ? "Some models are missing. Read the setup steps in the README." : "The models are starting. This takes about a minute.";
  } catch (e) { say = "ECHOES is not running."; }
  if (box.textContent !== say) box.textContent = say;
  box.hidden = !say;
  setTimeout(readiness, say ? 4000 : 30000);
}

document.addEventListener("DOMContentLoaded", () => {
  buildNav();
  $("#search").prepend(icon("search", "sm"));
  $("#menu-btn").onclick = () => $("#menu-btn").setAttribute("aria-expanded", String($("#side").classList.toggle("open")));
  window.addEventListener("hashchange", route);
  $("#search").addEventListener("submit", e => {
    e.preventDefault();
    const q = $("#search-q").value.trim();
    if (q) location.hash = `#/results?q=${enc(q)}`;
  });
  route(); readiness(); Alarm.init(); Hub.resume();
});
