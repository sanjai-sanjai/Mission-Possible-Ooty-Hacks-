/* Pages 6-9: Unknown discovery, Ecological map, Biodiversity analytics, Investigation centre. */
"use strict";

PAGES.discovery = {
  title: "Unknown discovery", async render(root, clusterId) {
    root.append(h("h1", {}, "Unknown pattern discovery"), h("p", { class: "lede" },
      "Observations the open-set policy marked as unfamiliar are grouped by similarity. A cluster is a recurring unfamiliar pattern: a lead for expert review (an unlisted species, an unusual call or pose, a regional variant, or a recurring artefact), never a confirmed new species."));
    const top = h("div"), sel = h("div"), det = h("div");
    root.append(top, h("div", { style: { height: "14px" } }), det, h("div", { style: { height: "14px" } }), sel);
    await section(top, async () => {
      const d = await API.get("/api/clusters");
      const btn = h("button", { class: "btn ghost small", type: "button", onclick: async () => {
        try { const r = await API.post("/api/clusters/recluster", {}); toast("Re-clustering started"); await pollJob(r.job_id); route(); } catch (e) { toast(e.message, true); } } }, "Re-cluster now");
      const pts = d.points;
      const parts = [];
      if (pts.length) {
        const byMod = m => pts.filter(p => p.modality === m);
        const traces = [];
        for (const m of ["image", "audio"]) {
          const P = byMod(m);
          if (!P.length) continue;
          const cl = P.filter(p => p.cluster_id), un = P.filter(p => !p.cluster_id);
          traces.push({ type: "scattergl", mode: "markers", name: `${m}: clustered`, x: cl.map(p => p.x), y: cl.map(p => p.y), text: cl.map(p => `${p.cluster_id} · ${p.id}`),
            customdata: cl.map(p => p.id), marker: { size: 8, color: m === "image" ? SERIES[0] : SERIES[1], line: { color: "#171c19", width: 1 } }, hovertemplate: "%{text}<extra></extra>", xaxis: m === "image" ? "x" : "x2", yaxis: m === "image" ? "y" : "y2" });
          traces.push({ type: "scattergl", mode: "markers", name: `${m}: unclustered`, x: un.map(p => p.x), y: un.map(p => p.y), text: un.map(p => p.id), customdata: un.map(p => p.id),
            marker: { size: 7, color: "#5b6660" }, hovertemplate: "%{text} (unclustered)<extra></extra>", xaxis: m === "image" ? "x" : "x2", yaxis: m === "image" ? "y" : "y2" });
        }
        const both = byMod("image").length && byMod("audio").length;
        const plt = plot(traces, { height: 380, grid: both ? { rows: 1, columns: 2, pattern: "independent" } : undefined,
          xaxis: { title: "UMAP 1 (image)", showticklabels: false, zeroline: false }, yaxis: { title: "UMAP 2", showticklabels: false, zeroline: false },
          xaxis2: { title: "UMAP 1 (audio)", showticklabels: false, zeroline: false, gridcolor: "#262d29" }, yaxis2: { showticklabels: false, zeroline: false, gridcolor: "#262d29" } },
        { cols: [{ label: "Observation", key: "id" }, { label: "Modality", key: "modality" }, { label: "Cluster", key: "cluster_id" }], rows: pts }, "chart tall");
        plt.firstChild.addEventListener("plotly_click", () => {});
        setTimeout(() => plt.firstChild.on && plt.firstChild.on("plotly_click", ev => { const id = ev.points[0].customdata; if (id) location.hash = `#/obs/${encodeURIComponent(id)}`; }), 300);
        parts.push(card("Unfamiliar observations (2-D layout for display only)", h("div", { class: "stack" }, plt, h("div", { class: "faint" }, d.note)), btn));
      } else {
        parts.push(card("Unfamiliar observations", empty("No unfamiliar observations yet.", "They appear after analysis (<code>make seed</code> processes held-out unknown species)."), btn));
      }
      const list = d.clusters.length ? table([{ label: "Cluster", key: "id" }, { label: "Modality", key: "modality" }, { label: "Size", key: "size", num: true },
        { label: "Sources", key: "observers", num: true }, { label: "Stability", render: r => fmt.f(r.stability, 2), num: true },
        { label: "Cohesion", render: r => fmt.f(r.cohesion, 2), num: true }, { label: "Artefact", render: r => fmt.f(r.artefact_score, 2), num: true },
        { label: "Priority", render: r => fmt.f(r.priority, 2), num: true }, { label: "Closest known", render: r => (r.nearest_known || [])[0] ? `${r.nearest_known[0].common || r.nearest_known[0].name} (${fmt.f(r.nearest_known[0].similarity, 2)})` : "—" }],
      d.clusters, r => location.hash = `#/discovery/${r.id}`) : empty("No clusters yet.");
      parts.push(card(`Clusters (${d.clusters.length})`, list));
      return h("div", { class: "grid g2" }, parts);
    });
    section(sel, async () => {
      const r = await API.get("/api/reports/discovery/selection.json").catch(() => null);
      if (!r) return card("Clustering evaluation", empty("Not run yet.", "Run <code>make discover-patterns</code>."));
      const blocks = ["image", "audio"].filter(m => r[m] && !r[m].error).map(m => {
        const x = r[m];
        const comp = Object.entries(x.methods_on_test || {}).map(([k, v]) => ({ k, ...v }));
        return card(`${m === "image" ? "Image" : "Audio"} clustering on held-out unknown-test species`, h("div", { class: "stack" },
          h("div", { class: "grid g4" }, tile("NMI", fmt.f(x.test.nmi, 3), `${x.selected.method}`), tile("ARI", fmt.f(x.test.ari, 3)),
            tile("Purity", fmt.f(x.test.purity, 3), `coverage ${fmt.p(x.test.coverage)}`), tile("Stability", fmt.f(x.test.mean_stability, 3), "subsample Jaccard")),
          x.test.noise_rejection != null ? h("div", { class: "note" }, `Environmental noise kept out of biological clusters: ${fmt.p(x.test.noise_rejection, 1)} of ${x.test.noise_clips} ESC-50 test clips.`) : null,
          table([{ label: "Method (params chosen on validation species)", render: r => `${r.k} ${JSON.stringify(r.params)}` }, { label: "NMI", render: r => fmt.f(r.nmi, 3), num: true },
            { label: "ARI", render: r => fmt.f(r.ari, 3), num: true }, { label: "Purity", render: r => fmt.f(r.purity, 3), num: true },
            { label: "Coverage", render: r => fmt.p(r.coverage), num: true }, { label: "Silhouette", render: r => fmt.f(r.silhouette, 3), num: true },
            { label: "Davies-Bouldin", render: r => fmt.f(r.davies_bouldin, 2), num: true }], comp),
          h("div", { class: "faint" }, `${x.test.n} observations of ${x.test.species} species never used for training or tuning. ${x.selection_rule}.`)));
      });
      return h("div", { class: "grid g2" }, blocks);
    });
    if (clusterId) {
      await section(det, async () => {
        const d = await API.get(`/api/clusters/${encodeURIComponent(clusterId)}`);
        const c = d.cluster;
        return card(`Cluster ${c.id}`, h("div", { class: "stack" },
          h("div", { class: "grid g6" }, tile("Members", fmt.n(c.size)), tile("Independent sources", fmt.n(c.observers)), tile("Distinct days", fmt.n(c.distinct_days)),
            tile("Stability", fmt.f(c.stability, 2)), tile("Separation from known", fmt.f(c.separation, 2)), tile("Priority", fmt.f(c.priority, 2), "heuristic")),
          (c.artefact_flags || []).length ? h("div", { class: "note warn" }, "Artefact indicators: " + c.artefact_flags.join("; ")) : null,
          c.priority_detail ? h("ul", { class: "small" }, c.priority_detail.reasons.map(r => h("li", {}, r))) : null,
          (c.nearest_known || []).length ? h("div", { class: "small muted" }, "Closest known species: " + c.nearest_known.map(n => `${n.common || n.name} (${fmt.f(n.similarity, 2)})`).join(", ")) : null,
          h("div", { class: "thumbs" }, d.members.map(o => { const t = thumbCard(o); t.querySelector(".meta").append(h("div", { class: "faint" }, `${o.representative ? "representative · " : ""}sim ${fmt.f(o.similarity_to_centroid, 2)}`)); return t; }))));
      });
    }
  },
};

PAGES.map = {
  title: "Ecological map", async render(root, arg) {
    root.append(h("h1", {}, "Ecological map"), h("p", { class: "lede" },
      "Analysed observations and habitat suitability from the species distribution models (presence-only, relative values); biodiversity trends and ecological links below the map. Threatened species are shown on a 0.2° grid. Click anywhere to see the environmental covariates and habitat-based candidates for that point."));
    const mapEl = h("div", { class: "map" });
    const side = h("div", { class: "stack" });
    const spSel = h("select", { "aria-label": "species for suitability" }, h("option", { value: "" }, "Suitability layer: none"));
    const month = h("select", { "aria-label": "month" }, h("option", { value: "" }, "all months"), [...Array(12)].map((_, i) => h("option", { value: i + 1 }, new Date(2000, i, 1).toLocaleString(undefined, { month: "long" }))));
    const decSel = h("select", { "aria-label": "decision" }, h("option", { value: "" }, "All decisions"), CATS.map(c => h("option", { value: c }, CAT_LABEL[c])));
    const legend = h("div", { class: "legend" }, CATS.map(c => h("span", {}, h("span", { class: "swatch", style: { background: CAT_COLOR[c] } }), CAT_LABEL[c])));
    root.append(h("div", { class: "row", style: { marginBottom: "10px" } }, decSel, spSel, month, legend),
      h("div", { class: "grid", style: { gridTemplateColumns: "1.6fr 1fr" } }, mapEl, card("Point context", side)));
    side.append(empty("Click on the map."));
    const m = L.map(mapEl, { preferCanvas: true }).setView([12.5, 76.5], 6);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 17, attribution: "© OpenStreetMap contributors" }).addTo(m);
    L.rectangle([[8, 72.5], [21.5, 80.5]], { color: "#66c08a", weight: 1, fill: false, dashArray: null }).addTo(m).bindTooltip("Study region (ecological models)");
    let pts = L.layerGroup().addTo(m), overlay = null;
    async function loadPts() {
      pts.clearLayers();
      try {
        const g = await API.get(`/api/map/observations${decSel.value ? "?decision=" + decSel.value : ""}`);
        for (const f of g.features) {
          const [lon, lat] = f.geometry.coordinates; const p = f.properties;
          L.circleMarker([lat, lon], { radius: 6, color: "#171c19", weight: 1, fillColor: CAT_COLOR[p.decision] || "#777", fillOpacity: 0.9 })
            .bindPopup(`<b>${esc(p.common || p.species || CAT_LABEL[p.decision] || "")}</b><br>${esc(CAT_LABEL[p.decision] || "")}<br><span class="faint">${esc(p.precision)}</span><br><a href="#/obs/${encodeURIComponent(p.id)}">open observation</a>`).addTo(pts);
        }
        toast(`${g.features.length} observations on the map`);
      } catch (e) { toast(e.message, true); }
    }
    async function loadOverlay() {
      if (overlay) { overlay.remove(); overlay = null; }
      if (!spSel.value) return;
      try {
        const meta = await API.get(`/api/ecology/suitability/${spSel.value}${month.value ? "?month=" + month.value : ""}`);
        overlay = L.imageOverlay(meta.image, meta.bounds, { opacity: 0.75, interactive: false }).addTo(m);
        pts.bringToFront && pts.eachLayer(l => l.bringToFront());
        toast(`Suitability: ${meta.meaning}`);
      } catch (e) { toast(e.message, true); }
    }
    m.on("click", async e => {
      const { lat, lng } = e.latlng;
      await section(side, async () => {
        const r = await API.get(`/api/ecology/context?lat=${lat.toFixed(4)}&lon=${lng.toFixed(4)}${month.value ? "&month=" + month.value : ""}`);
        if (!r.available) return h("div", { class: "note warn" }, r.reason);
        const c = r.covariates;
        return [kv({ Point: `${lat.toFixed(3)}, ${lng.toFixed(3)}`, "Elevation (m)": fmt.n(c.elevation), "Habitat zone (derived)": c.habitat_zone,
          "Annual mean temp (°C)": fmt.f(c.bio1_mean_temp, 1), "Annual precipitation (mm)": fmt.n(c.bio12_annual_precip), Season: c.season }),
        h("h3", {}, "Habitat-based candidates"), barH(r.candidates.map(x => x.common || x.name), r.candidates.map(x => x.suitability_percentile), { pct: true, left: 190, labelCol: "Species", valueCol: "Suitability percentile" }),
        h("div", { class: "faint" }, r.candidates_note)];
      });
    });
    decSel.onchange = loadPts; spSel.onchange = loadOverlay; month.onchange = loadOverlay;
    setTimeout(() => m.invalidateSize(), 50);
    try {
      const sp = await API.get("/api/species?role=known");
      sp.forEach(s => spSel.append(h("option", { value: s.taxon_id }, `Suitability: ${s.common || s.name}`)));
      if (arg && sp.some(s => String(s.taxon_id) === arg)) { spSel.value = arg; loadOverlay(); }  // #/map/<taxon_id>
    } catch (e) { /* species list unavailable: layer selector stays empty */ }
    spSel.addEventListener("change", () => history.replaceState(null, "", spSel.value ? `#/map/${spSel.value}` : "#/map"));
    loadPts();
    const trendsBox = h("div", { id: "trends" });  // biodiversity trends and ecological links (js/trends.js)
    root.append(trendsBox);
    renderTrends(trendsBox, arg);
  },
};
