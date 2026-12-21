/* Pages 1-2: Overview and Multimodal analysis lab. */
"use strict";

const PAGES = {};

PAGES.overview = {
  title: "Overview", async render(root) {
    root.append(h("h1", {}, "Overview"), h("p", { class: "lede" },
      "Status of the platform: what has been analysed, how the evidence was decided, and what needs an expert. Figures come from observations processed by the models and from evaluation reports on held-out test data."));
    const body = h("div"); root.append(body);
    await section(body, async () => {
      const d = await API.get("/api/overview");
      const hm = d.headline_metrics || {};
      const tiles = h("div", { class: "grid g4" },
        tile("Observations analysed", fmt.n(d.by_status.done || 0), `${fmt.n(d.total)} registered · ${fmt.n(d.jobs_active)} jobs active`),
        tile("Species recognised", fmt.n(d.species_recognised), "distinct species with a known-species decision"),
        tile("Active unfamiliar clusters", fmt.n(d.active_clusters), "recurring unfamiliar patterns"),
        tile("Open investigations", fmt.n(d.open_investigations), "awaiting expert review"));
      const cats = h("div", { class: "grid g4" }, CATS.map(c => tile(CAT_LABEL[c], fmt.n(d.by_decision[c]), d.by_status.done ? fmt.p(d.by_decision[c] / d.by_status.done, 1) + " of analysed" : "", CAT_COLOR[c])));
      const metricRows = [["Image species top-1 (test)", hm.image_test_top1], ["Image species macro-F1 (test)", hm.image_test_macro_f1],
        ["Audio species top-1 (test)", hm.audio_test_top1], ["Audio species macro-F1 (test)", hm.audio_test_macro_f1],
        ["Image unknown-species AUROC (test)", hm.image_unknown_auroc], ["Audio unknown-species AUROC (test)", hm.audio_unknown_auroc]].filter(r => r[1] != null);
      const metrics = card("Headline evaluation (held-out test splits)", metricRows.length ? h("div", { class: "stack" },
        table([{ label: "Metric", key: 0 }, { label: "Value", render: r => fmt.f(r[1], 3), num: true }], metricRows),
        h("div", { class: "faint" }, d.headline_source, ". Full results, confidence intervals and baselines: Training centre.")) :
        empty("No evaluation reports yet.", "Run <code>make train-vision</code>, <code>make train-audio</code> and <code>make fit-open-set</code>."));
      const recent = card("Recently analysed", d.recent.length ? h("div", { class: "thumbs" }, d.recent.map(thumbCard)) :
        empty("No observations yet.", "Submit one in the Multimodal lab, or load held-out records with <code>make seed</code>."));
      const inv = card("Highest-priority investigations", d.top_investigations.length ? table([
        { label: "Priority", render: r => fmt.f(r.priority, 2), num: true }, { label: "Decision", render: r => cat(r.decision) },
        { label: "Observation", render: r => obsLink(r.observation_id) }, { label: "Why", render: r => r.reasons.join("; ") }], d.top_investigations,
      r => location.hash = `#/obs/${encodeURIComponent(r.observation_id)}`) : empty("Nothing waiting for review."));
      const nDec = CATS.reduce((a, c) => a + (d.by_decision[c] || 0), 0);
      const dec = card("Decisions", nDec ? catBars(["all analysed"], Object.fromEntries(CATS.map(c => [c, [d.by_decision[c]]])), { height: 220, xtitle: "" })
        : empty("No decisions yet.", "They appear here as observations are analysed."));
      return [tiles, h("div", { style: { height: "14px" } }), cats, h("div", { class: "grid g2", style: { marginTop: "14px" } }, metrics, dec), h("div", { class: "grid g2", style: { marginTop: "14px" } }, recent, inv)];
    });
  },
};

PAGES.lab = {
  title: "Multimodal lab", async render(root) {
    root.append(h("h1", {}, "Multimodal analysis lab"), h("p", { class: "lede" },
      "Submit a photo, a sound recording, or both from the same event, with optional location, time and weather. Every result comes from the trained models; nothing is filled in when evidence is missing."));
    const imgs = h("input", { type: "file", accept: "image/*", multiple: true, "aria-label": "images" });
    const aud = h("input", { type: "file", accept: "audio/*,video/mp4,.m4a,.flac,.ogg,.wav,.mp3", "aria-label": "audio" });
    const lat = h("input", { type: "number", step: "any", placeholder: "e.g. 11.41" });
    const lon = h("input", { type: "number", step: "any", placeholder: "e.g. 76.70" });
    const when = h("input", { type: "datetime-local" });
    const temp = h("input", { type: "number", step: "any" }), rh = h("input", { type: "number", step: "any" }), pr = h("input", { type: "number", step: "any" });
    const notes = h("input", { placeholder: "optional notes" });
    const dup = h("input", { type: "checkbox" });
    const status = h("div", { "aria-live": "polite" });
    const result = h("div");
    const mapEl = h("div", { class: "map", style: { height: "260px" } });
    const form = h("form", { class: "card stack", onsubmit: async e => {
      e.preventDefault();
      const fd = new FormData();
      [...imgs.files].forEach(f => fd.append("images", f));
      if (aud.files[0]) fd.append("audio", aud.files[0]);
      [["lat", lat], ["lon", lon], ["temp_c", temp], ["humidity_pct", rh], ["precip_mm", pr], ["notes", notes]].forEach(([k, el]) => el.value && fd.append(k, el.value));
      if (when.value) fd.append("observed_at", when.value);
      if (dup.checked) fd.append("allow_duplicate", "true");
      status.replaceChildren(loading("Uploading and validating…"));
      result.replaceChildren();
      try {
        const r = await API.post("/api/observations", fd);
        status.replaceChildren(h("div", { class: "note" }, `Accepted ${r.observation_id}. `, r.input_issues.length ? `Input notes: ${r.input_issues.join("; ")}` : ""));
        const prog = h("div", { class: "faint" }); status.append(prog);
        const j = await pollJob(r.job_id, j => prog.textContent = `Job ${j.status}${j.log && j.log.length ? " · " + j.log[j.log.length - 1] : ""}`);
        if (j.status !== "completed") { status.append(errorBox(new Error(j.error || j.status))); return; }
        await section(result, () => renderObservation(r.observation_id), "Loading results…");
      } catch (err) { status.replaceChildren(errorBox(err)); }
    } },
    h("div", { class: "grid g2" }, h("label", {}, "Image(s) — JPEG, PNG, WebP, TIFF; up to 6", imgs), h("label", {}, "Audio — WAV, MP3, FLAC, OGG, M4A/AAC, WebM", aud)),
    h("div", { class: "form-grid" }, h("label", {}, "Latitude", lat), h("label", {}, "Longitude", lon), h("label", {}, "Date and time (local)", when),
      h("label", {}, "Temperature °C", temp), h("label", {}, "Humidity %", rh), h("label", {}, "Precipitation mm", pr), h("label", {}, "Notes", notes)),
    h("details", {}, h("summary", { class: "faint" }, "Pick the location on a map"), mapEl),
    h("div", { class: "row between" }, h("label", { class: "row", style: { display: "flex" } }, dup, "analyse again even if the file was already submitted"),
      h("button", { class: "btn", type: "submit" }, "Analyse")),
    h("div", { class: "faint" }, "Uploading needs a researcher key. Files are checked by content, size and full decode before analysis; GPS in photo metadata is discarded; people in photos are blurred before display."));
    root.append(form, h("div", { style: { height: "12px" } }), status, result);
    form.querySelector("details").addEventListener("toggle", () => {
      if (mapEl._map) return;
      const m = L.map(mapEl).setView([11.4, 76.7], 7);
      L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 17, attribution: "© OpenStreetMap contributors" }).addTo(m);
      let mk = null;
      m.on("click", e => { lat.value = e.latlng.lat.toFixed(5); lon.value = e.latlng.lng.toFixed(5); if (mk) mk.remove(); mk = L.marker(e.latlng).addTo(m); });
      mapEl._map = m; setTimeout(() => m.invalidateSize(), 50);
    });
  },
};

PAGES.obs = {
  title: "Observation", async render(root, id) {
    const body = h("div"); root.append(body);
    await section(body, () => renderObservation(decodeURIComponent(id)));
  },
};

/* observation list used by several pages */
async function obsBrowser(root, query, opts = {}) {
  const box = h("div");
  const state = Object.assign({ page: 1, size: opts.size || 24, decision: "", sort: "created" }, query);
  const dsel = h("select", { "aria-label": "decision filter", onchange: () => { state.decision = dsel.value; state.page = 1; load(); } },
    h("option", { value: "" }, "All decisions"), CATS.map(c => h("option", { value: c }, CAT_LABEL[c])));
  const ssel = h("select", { "aria-label": "sort", onchange: () => { state.sort = ssel.value; load(); } },
    [["created", "Newest"], ["priority", "Priority"], ["novelty", "Novelty"], ["observed", "Observed date"]].map(([v, l]) => h("option", { value: v }, l)));
  const pager = h("div", { class: "row" });
  root.append(h("div", { class: "row", style: { marginBottom: "10px" } }, dsel, ssel, pager), box);
  async function load() {
    const q = new URLSearchParams(Object.fromEntries(Object.entries(state).filter(([, v]) => v !== "" && v != null)));
    await section(box, async () => {
      const r = await API.get(`/api/observations?${q}`);
      pager.replaceChildren(h("span", { class: "faint" }, `${fmt.n(r.total)} observations`),
        h("button", { class: "btn ghost small", disabled: state.page <= 1, onclick: () => { state.page--; load(); } }, "‹"),
        h("span", { class: "faint" }, `page ${state.page}`),
        h("button", { class: "btn ghost small", disabled: state.page * state.size >= r.total, onclick: () => { state.page++; load(); } }, "›"));
      if (!r.items.length) return empty("No matching observations.", opts.emptyHint);
      return opts.onPick ? table([{ label: "Observation", render: o => o.id }, { label: "Decision", render: o => cat(o.decision) },
        { label: "Best match", render: o => fmt.sp(o) }, { label: "Confidence", render: o => fmt.p(o.confidence), num: true },
        { label: "Novelty", render: o => fmt.f(o.novelty, 2), num: true }, { label: "Origin", key: "origin" }], r.items, opts.onPick)
        : h("div", { class: "thumbs" }, r.items.map(thumbCard));
    });
  }
  await load();
}
