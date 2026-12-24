/* Unknown patterns: unfamiliar animals grouped by how alike they are. Also the flat map used by the Map page. */
"use strict";

function groupTitle(c) { const n = c.still ?? c.size; return c.modality === "audio" ? `${plural(n, "sound")} that sound alike` : `${plural(n, "photo")} that look alike`; }
/* a record on its own is no group, and a record that got a name since has left it; groups of three or more first, the most alike on top */
function realGroups(clusters, kind) { return clusters.filter(c => c.modality === kind && c.still > 1).sort((a, b) => (b.still > 2) - (a.still > 2) || b.cohesion - a.cohesion); }
function closest(c) { const n = (c.nearest_known || [])[0]; return n ? n.common || n.name : null; }

PAGES.discovery = {
  title: "Unknown patterns", async render(root, arg) {
    if (arg) return groupDetail(root, decodeURIComponent(arg));
    const d = await API.get("/api/clusters"), list = h("div");
    const has = m => realGroups(d.clusters, m);
    let kind = has("image").length ? "image" : "audio", n = 9;
    const draw = () => {
      const rows = has(kind);
      list.replaceChildren(rows.length ? h("div", { class: "groups" }, rows.slice(0, n).map(c => h("a", { class: "group", href: `#/discovery/${enc(c.id)}` },
        kind === "image" ? h("span", { class: "strip" }, (c.samples || []).slice(0, 3).map(u => h("span", { style: { backgroundImage: `url("${u}")` } }))) : h("span", { class: "strip sound" }, icon("sound")),
        h("b", {}, groupTitle(c)), h("small", {}, closest(c) ? `Closest known animal: ${closest(c)}` : "Nothing similar is known"))))
        : empty("No groups yet."), rows.length > n ? h("div", { class: "pager" }, `${n} of ${rows.length}`, h("button", { class: "btn ghost", type: "button", onclick: () => { n += 9; draw(); } }, "Show more")) : "");
    };
    root.append(h("h1", {}, "Unknown patterns"), h("p", { class: "lede" }, "Animals that match no species ECHOES knows, grouped by how alike they are. A group is a lead for an expert, not proof of a new species."),
      h("div", { class: "filters" }, segment([["image", "Photos"], ["audio", "Sounds"]], kind, v => { kind = v; n = 9; draw(); }, "Kind")), list,
      h("div", { class: "folds" }, d.points.length ? fold("All unfamiliar records on one chart", () => unfamiliarChart(d)) : null, fold("How well the grouping works", groupingReport), fold("Group again", () => regroup())));
    draw();
  },
};

function regroup() {
  const b = h("button", { class: "btn small", type: "button", onclick: async () => { b.disabled = true; try { const r = await API.post("/api/clusters/recluster", {}); toast("Grouping again…"); await pollJob(r.job_id); route(); } catch (e) { toast(e.message, true); b.disabled = false; } } }, "Group again");
  return h("div", { class: "stack" }, h("p", { class: "muted" }, "Sorts every unfamiliar record into groups again, including the newest ones."), b);
}

function unfamiliarChart(d) {
  return ["image", "audio"].map(m => {
    const P = d.points.filter(p => p.modality === m), cl = P.filter(p => p.cluster_id), un = P.filter(p => !p.cluster_id);
    if (!P.length) return null;
    const mk = (rows, name, color, symbol) => ({ type: "scatter", mode: "markers", name, x: rows.map(p => p.x), y: rows.map(p => p.y), customdata: rows.map(p => p.id), marker: { size: 9, color, symbol, line: { color: CHART.gap, width: 1 } }, hovertemplate: `${name}<br>click to open<extra></extra>` });
    const ax = { showticklabels: false, zeroline: false, showgrid: false, title: "" };
    const el = plot([mk(cl, "In a group", SERIES[0], "circle"), mk(un, "On its own", CHART.quiet, "diamond")], { height: 400, xaxis: ax, yaxis: ax, ariaLabel: "Unfamiliar records placed by likeness" }, { cols: [{ label: "Record", key: "id" }, { label: "Group", key: "cluster_id" }], rows: P });
    setTimeout(() => el.firstChild.on && el.firstChild.on("plotly_click", ev => { location.hash = `#/obs/${enc(ev.points[0].customdata)}`; }), 400);
    return h("div", { style: { marginBottom: "30px" } }, h("h3", {}, m === "image" ? "Photos" : "Sounds"), el);
  }).concat(h("p", { class: "faint" }, "Records that are alike sit close together. The position itself has no other meaning."));
}

async function groupingReport() {
  const r = await API.get("/api/reports/discovery/selection.json").catch(() => null);
  if (!r) return empty("This has not been measured yet.");
  return ["image", "audio"].filter(m => r[m] && !r[m].error).map(m => {
    const x = r[m], comp = Object.entries(x.methods_on_test || {}).map(([k, v]) => ({ k, ...v }));
    return h("div", { class: "stack", style: { marginBottom: "34px" } }, h("h3", {}, m === "image" ? "Photos" : "Sounds"),
      h("p", {}, `Tested on ${fmt.n(x.test.n)} records of ${x.test.species} species the models never saw: ${fmt.p(x.test.purity)} of each group is one species, and ${fmt.p(x.test.coverage)} of the records found a group.`),
      x.test.noise_rejection != null ? h("p", {}, `${fmt.p(x.test.noise_rejection)} of ${x.test.noise_clips} background noises were kept out of the groups.`) : null,
      table([{ label: "Method", render: q => q.k.replace(/_/g, " ") + (q.k === x.selected.method ? " (used)" : "") }, { label: "NMI", render: q => fmt.f(q.nmi, 2), num: true }, { label: "ARI", render: q => fmt.f(q.ari, 2), num: true },
        { label: "Purity", render: q => fmt.p(q.purity), num: true }, { label: "Coverage", render: q => fmt.p(q.coverage), num: true }], comp));
  });
}

async function groupDetail(root, id) {
  root.append(backLink("#/discovery", "Unknown patterns"));
  const d = await API.get(`/api/clusters/${enc(id)}`).catch(e => { if (e.status === 404) return null; throw e; });
  if (!d) { root.append(empty("This group no longer exists. The records may have been grouped again.")); return; }
  const c = d.cluster, members = d.members.filter(m => m.cluster_id === c.id && m.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN"), near = (c.nearest_known || []).slice(0, 3).map(n => n.common || n.name);
  if (!members.length) { root.append(empty("Every record of this group has a name now, so there is nothing left to study here.")); return; }
  c.still = members.length;
  root.append(h("h1", {}, groupTitle(c)), h("p", { class: "lede" }, near.length ? `The closest animals ECHOES knows are ${joinAnd(near)}, but the match is not close enough to give a name.` : "ECHOES knows nothing close to these."),
    (c.artefact_flags || []).length ? h("p", { class: "note warn", style: { marginBottom: "28px" } }, "This may be a recording fault and not an animal.") : "",
    h("div", { class: "pics" }, members.map(thumbCard)),
    h("div", { class: "folds" }, c.priority_detail ? fold("Why an expert should look", h("ul", { class: "narration" }, c.priority_detail.reasons.map(r => h("li", {}, r)))) : null,
      fold("All details", kv({ "Group": c.id, "Records": fmt.n(c.size), "From different people or places": fmt.n(c.observers), "Different days": fmt.n(c.distinct_days), "First and last seen": `${fmt.day(c.first_seen)} to ${fmt.day(c.last_seen)}`,
        "Stability": fmt.f(c.stability, 2), "Likeness inside the group": fmt.f(c.cohesion, 2), "Distance from known species": fmt.f(c.separation, 2), "Priority": fmt.f(c.priority, 2) }))));
}

/* The flat map: the "2D map" view of the Map page (js/map3d.js), and the fallback when 3D is not supported.
   opts: { species, safe, onSpecies }. Returns { destroy }. */
function renderMap2D(root, opts = {}) {
  const arg = opts.species ? String(opts.species) : "", safe = opts.safe !== false, mapEl = h("div", { class: "map" }), side = h("div");
  const spSel = h("select", {}, h("option", { value: "" }, "None"));
  const month = h("select", {}, h("option", { value: "" }, "All year"), [...Array(12)].map((_, i) => h("option", { value: i + 1 }, new Date(2000, i, 1).toLocaleString("en-GB", { month: "long" }))));
  const decSel = h("select", {}, h("option", { value: "" }, "Everything"), CATS.map(c => h("option", { value: c }, CAT_LABEL[c])));
  root.append(h("div", { class: "filters", style: { alignItems: "end" } }, h("label", {}, "Show", decSel), h("label", {}, "Where would it live?", spSel), h("label", {}, "Month", month)),
    mapEl, h("div", { class: "row between", style: { marginTop: "14px" } }, h("div", { class: "legend" }, CATS.map(c => cat(c))), h("span", { class: "faint" }, safe ? "Threatened animals show only a rough area." : "Exact places are shown.")), side);
  side.append(h("p", { class: "muted", style: { marginTop: "18px" } }, "Click the map to see the height, the forest type and which animals suit that place."));
  const m = L.map(mapEl, { preferCanvas: true }).setView([12.5, 76.5], 6);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 17, referrerPolicy: "origin", attribution: "© OpenStreetMap contributors" }).addTo(m);
  L.rectangle([[8, 72.5], [21.5, 80.5]], { color: "#5746c6", weight: 1.5, fill: false }).addTo(m).bindTooltip("Study area");
  const pts = L.layerGroup().addTo(m);
  let overlay = null;
  async function loadPts() {
    pts.clearLayers();
    try {
      const g = await API.get(`/api/map/observations?safe=${safe ? 1 : 0}${decSel.value ? "&decision=" + decSel.value : ""}`);
      for (const f of g.features) {
        const [lon, lat] = f.geometry.coordinates, p = f.properties;
        L.circleMarker([lat, lon], { radius: 6, color: "#ffffff", weight: 1.5, fillColor: CAT_COLOR[p.decision] || "#777777", fillOpacity: 0.95 })
          .bindPopup(`<b>${esc(p.common || p.species || CAT_LABEL[p.decision] || "")}</b><br>${p.approximate ? "Rough area only<br>" : ""}<a href="#/obs/${enc(p.id)}">Open</a>`).addTo(pts);
      }
    } catch (e) { toast(e.message, true); }
  }
  async function loadOverlay() {
    if (overlay) { overlay.remove(); overlay = null; }
    if (!spSel.value) return;
    try {
      const meta = await API.get(`/api/ecology/suitability/${spSel.value}${month.value ? "?month=" + month.value : ""}`);
      overlay = L.imageOverlay(meta.image, meta.bounds, { opacity: 0.75, interactive: false }).addTo(m);
      pts.eachLayer(l => l.bringToFront());
    } catch (e) { toast(e.message, true); }
  }
  m.on("click", e => {
    const { lat, lng } = e.latlng;
    section(side, async () => {
      const r = await API.get(`/api/ecology/context?lat=${lat.toFixed(4)}&lon=${lng.toFixed(4)}${month.value ? "&month=" + month.value : ""}`);
      if (!r.available) return h("p", { class: "note warn", style: { marginTop: "18px" } }, r.reason);
      const c = r.covariates;
      return h("div", { class: "grid g2", style: { marginTop: "28px" } }, h("div", {}, h("h3", {}, "This place"), facts([["Height", `${fmt.n(c.elevation)} m`], ["Forest type", c.habitat_zone], ["Average temperature", `${fmt.f(c.bio1_mean_temp, 1)} °C`], ["Yearly rain", `${fmt.n(c.bio12_annual_precip)} mm`], ["Season", c.season]])),
        h("div", {}, h("h3", {}, "Animals that suit it"), barH(r.candidates.slice(0, 8).map(x => x.common || x.name), r.candidates.slice(0, 8).map(x => x.suitability_percentile), { pct: true, left: 190, labelCol: "Animal", valueCol: "Fit" }), h("p", { class: "faint" }, "This comes from the habitat only. It does not mean the animal was seen here.")));
    });
  });
  decSel.onchange = loadPts; month.onchange = loadOverlay;
  spSel.onchange = () => { loadOverlay(); if (opts.onSpecies) opts.onSpecies(spSel.value); };
  setTimeout(() => m.invalidateSize(), 50);
  API.get("/api/species?role=known").then(sp => {
    sp.sort((a, b) => (a.common || a.name).localeCompare(b.common || b.name)).forEach(s => spSel.append(h("option", { value: s.taxon_id }, s.common || s.name)));
    if (arg && sp.some(s => String(s.taxon_id) === arg)) { spSel.value = arg; loadOverlay(); }
  }).catch(() => { /* the list stays empty */ });
  loadPts();
  return { destroy() { m.remove(); } };
}
