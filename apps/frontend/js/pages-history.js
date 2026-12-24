/* History: every camera visit, video, photo and sound, newest first, each with its time and place. */
"use strict";

const KINDS = [["", "All"], ["camera", "Camera"], ["video", "Videos"], ["photo", "Photos"], ["sound", "Sounds"]];

function historyTitle(v) {
  if (v.common || v.species) return v.common || v.species;
  if (["processing", "recording", "queued", "pending"].includes(v.status)) return "Being analysed";
  if (["failed", "interrupted"].includes(v.status)) return "Could not be analysed";
  return v.status === "uploaded" ? "Not analysed yet" : { UNFAMILIAR_BIOLOGICAL_PATTERN: "Unfamiliar animal", ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION: NO_ANIMAL }[v.decision] || "Not sure";
}
function historyCard(v) {
  const named = !!(v.common || v.species);   // an alarm can sound live although the full analysis is not sure afterwards
  return picCard({ href: v.link, img: v.image, kind: v.kind, title: historyTitle(v), danger: v.danger && named, badge: v.danger && !named ? "Alarm sounded" : null,
    lines: [fmt.when(v.at), [icon("pin", "sm"), [v.camera, Place.says(v.place, v.kind) || "No location"].filter(Boolean).join(", ")]] });
}

PAGES.history = {
  title: "History", async render(root, arg) {
    if (arg && !arg.startsWith("?")) return historyDetail(root, decodeURIComponent(arg));
    let kind = "", size = 24, timer = null, shown = "";
    const q = h("input", { type: "search", placeholder: "Search by animal", "aria-label": "Search History" });
    const from = h("input", { type: "date" }), to = h("input", { type: "date" }), danger = h("input", { type: "checkbox" });
    const sort = h("select", {}, [["newest", "Newest first"], ["oldest", "Oldest first"], ["species", "Animal, A to Z"], ["confidence", "Most sure first"]].map(([v, l]) => h("option", { value: v }, l)));
    const more = h("div", { class: "form-grid", hidden: true, id: "more-filters", style: { marginBottom: "30px" } }, h("label", {}, "From", from), h("label", {}, "To", to), h("label", {}, "Order", sort), h("label", { class: "inline", style: { alignSelf: "end", paddingBottom: "9px" } }, danger, "Dangerous animals only"));
    const btn = h("button", { class: "btn ghost", type: "button", "aria-expanded": "false", "aria-controls": "more-filters", onclick: () => { more.hidden = !more.hidden; btn.setAttribute("aria-expanded", String(!more.hidden)); } }, "Filters");
    const list = h("div");
    Place.find();
    root.append(h("h1", {}, "History"), h("p", { class: "lede" }, "Everything ECHOES saw and heard, with the time and place."),
      h("div", { class: "filters" }, segment(KINDS, "", v => { kind = v; size = 24; load(); }, "Kind"), q, btn), more, list);
    const fetchPage = () => {
      const p = new URLSearchParams({ sort: sort.value, page: 1, size });
      if (kind) p.set("kind", kind);
      if (q.value.trim()) p.set("q", q.value.trim());
      if (danger.checked) p.set("danger", "true");
      if (from.value) p.set("date_from", new Date(from.value + "T00:00:00").toISOString());
      if (to.value) p.set("date_to", new Date(to.value + "T23:59:59").toISOString());
      return API.get(`/api/history?${p}`);
    };
    const show = d => {
      shown = JSON.stringify(d.items);
      if (!d.items.length) return d.total === 0 && !kind && !q.value.trim() && !danger.checked && !from.value && !to.value ? empty("Nothing here yet.", "<a href='#/lab'>Identify an animal</a> or <a href='#/live'>open the live camera</a>.") : empty("Nothing matches. Try another search or clear the filters.");
      return [d.no_place && !q.value.trim() ? noPlaceLine(d.no_place, load) : null, h("div", { class: "pics" }, d.items.map(historyCard)), d.total > d.items.length ? h("div", { class: "pager" }, `${d.items.length} of ${d.total}`, h("button", { class: "btn ghost", type: "button", onclick: async e => { e.target.disabled = true; size += 24; const y = scrollY; list.replaceChildren(...[show(await fetchPage())].flat().filter(Boolean)); scrollTo(0, y); } }, "Show more")) : null];
    };
    const load = () => section(list, async () => show(await fetchPage()));
    q.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => { size = 24; load(); }, 300); });
    [from, to, sort, danger].forEach(el => el.addEventListener("change", () => { size = 24; load(); }));
    const t = setInterval(async () => { try { const d = await fetchPage(); if (JSON.stringify(d.items) !== shown && list.isConnected) list.replaceChildren(...[show(d)].flat().filter(Boolean)); } catch (e) { /* next time */ } }, 15000);
    root._cleanup = () => { clearInterval(t); clearTimeout(timer); };
    await load();
  },
};

/* records from before places were saved: only the user knows whether they were made here, so ask */
function noPlaceLine(n, done) {
  const add = async () => {
    const p = Place.here || await Place.pick({ title: "Where were they made?" });
    if (!p) return;
    const say = Place.name(p), dlg = h("dialog", { "aria-label": "Add location" }, h("form", { method: "dialog", class: "stack" }, h("h2", {}, `Were they all made ${/^Near /.test(say) ? "near " + say.slice(5) : /^\d/.test(say) ? say : "in " + say}?`),
      h("p", { class: "muted" }, `This adds the location to ${plural(n, "record")}. Uploads will say "${Place.says({ ...p, source: "saved" }, "photo")}". You can change any of them later.`),
      h("div", { class: "row end" }, h("button", { class: "btn ghost", value: "cancel" }, "Cancel"), h("button", { class: "btn", value: "add" }, "Add location"))));
    dlg.addEventListener("close", async () => {
      dlg.remove();
      if (dlg.returnValue !== "add") return;
      try { const r = await API.json("/api/history/fill-places", { lat: p.lat, lon: p.lon, accuracy_m: p.accuracy_m }); toast(`Location added to ${plural(r.updated, "record")}`); done(); } catch (e) { toast(e.message, true); }
    });
    document.body.append(dlg); dlg.showModal();
  };
  return h("p", { class: "muted", style: { margin: "0 0 26px" } }, `${plural(n, "older record")} ${n === 1 ? "has" : "have"} no location. `, h("button", { class: "linkish", type: "button", onclick: add }, "Add this laptop's location"));
}

async function historyDetail(root, id) {
  root.append(backLink("#/history", "History"));
  const box = h("div"), url = `/api/visits/${enc(id)}`; root.append(box);
  let v;
  try { v = await API.get(url); } catch (e) { box.append(e.status === 404 ? empty("This visit was deleted.") : errorBox(e)); return; }
  const act = async fn => { try { await fn(); await follow(); } catch (e) { toast(e.message, true); } };
  const retry = steps => act(() => API.json(`${url}/retry`, steps ? { steps } : {}));
  const draw = x => {
    v = x;
    if (["processing", "recording"].includes(v.status)) {
      box.replaceChildren(h("h1", {}, spName(v) || "Being analysed"), h("div", { class: "working", style: { marginTop: "26px" } }, v.screenshot ? h("img", { src: v.file_token && !v.screenshot.includes("?") ? `${v.screenshot}?t=${enc(v.file_token)}` : v.screenshot, alt: "" })
        : h("div", { class: "pic-card" }, h("span", { class: "pic" }, h("span", { class: "nopic" }, icon("video")))), h("div", { role: "status" }, renderSteps(v))));
      return;
    }
    box.replaceChildren(renderVisitResult(v, { onRetry: retry, actions: [
      v.status === "uploaded" ? h("button", { class: "btn", type: "button", onclick: () => act(() => API.post(`${url}/analyse`)) }, "Analyse") : ["failed", "interrupted"].includes(v.status) ? h("button", { class: "btn", type: "button", onclick: () => retry() }, "Try again") : null,
      v.file_token ? h("a", { class: "btn ghost", href: `${url}/download?t=${enc(v.file_token)}` }, "Download") : null,
      h("button", { class: "btn ghost", type: "button", onclick: () => confirmDelete({ url, title: visitTitle(v), what: "The video, its pictures and its result" }) }, "Delete")] }));
  };
  const follow = async () => {
    let last = "";
    await pollVisit(id, x => { const k = JSON.stringify([x.status, x.steps]); if (k !== last) { last = k; draw(x); } }, () => box.isConnected);
  };
  draw(v);
  if (["processing", "recording"].includes(v.status)) follow().catch(e => box.append(errorBox(e)));
}

PAGES.obs = {
  title: "Result", menu: "history", async render(root, arg) {
    const id = decodeURIComponent(arg || ""), box = h("div");
    const d = await API.get(`/api/observations/${enc(id)}`).catch(e => { if (e.status === 404) return null; throw e; });
    if (!d) { root.append(backLink("#/history", "History"), empty("This record was deleted.")); return; }
    const up = d.observation.origin === "upload", title = obsAnswer(d).title;
    root.append(up ? backLink("#/history", "History") : backLink("#/results", "All results"), box);
    box.append(...renderObs(d, { actions: up ? [h("button", { class: "btn ghost", type: "button", onclick: () => confirmDelete({ url: `/api/observations/${enc(id)}`, title, what: "The file and its result" }) }, "Delete")] : null }));
    if (["queued", "processing", "pending"].includes(d.observation.status)) { const t = setTimeout(route, 3000); root._cleanup = () => clearTimeout(t); }
  },
};

function confirmDelete({ url, title, what }) {
  const dlg = h("dialog", { "aria-label": "Delete" }, h("form", { method: "dialog", class: "stack" }, h("h2", {}, `Delete "${title}"?`), h("p", { class: "muted" }, `${what} are deleted for good, together with any alert.`),
    h("div", { class: "row end" }, h("button", { class: "btn ghost", value: "cancel" }, "Keep it"), h("button", { class: "btn danger-btn", value: "delete" }, "Delete"))));
  dlg.addEventListener("close", async () => {
    dlg.remove();
    if (dlg.returnValue !== "delete") return;
    try { await API.req(url, { method: "DELETE" }); toast("Deleted"); Alarm.poll(false); location.hash = "#/history"; } catch (e) { toast(e.message, true); }
  });
  document.body.append(dlg); dlg.showModal();
}
