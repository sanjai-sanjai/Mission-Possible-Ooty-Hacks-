/* How it works: four steps, how often it is right, and what it cannot do. Also the list of all results and the search. */
"use strict";

PAGES.about = {
  title: "How it works", async render(root) {
    root.append(h("h1", {}, "How it works"), h("p", { class: "lede" }, "ECHOES runs on this computer. It gives an answer only when it is sure enough, and says so when it is not."),
      h("ol", { class: "how" }, [["It looks and listens", "Give it a photo, a video or a sound, or turn on the live camera."], ["It finds the animals", "Every animal is marked and counted. People are blurred."],
        ["It gives a name, or not", "A clear match gets a name. Anything else is called unfamiliar or not sure."], ["It remembers", "The result is saved with its time and place. Dangerous animals sound an alarm."]].map(([a, b]) => h("li", {}, h("b", {}, a), h("span", {}, b)))));
    const right = h("div"); root.append(block("How often it is right", right));
    await section(right, async () => {
      const [ov, vis, aud, gh] = await Promise.all([API.get("/api/overview"), API.get("/api/reports/training/vision.json").catch(() => null), API.get("/api/reports/training/audio.json").catch(() => null), API.get("/api/ghost/summary").catch(() => null)]);
      const hm = ov.headline_metrics || {}, vt = vis && vis.champion && vis.champion.test, at = aud && aud.species, q = gh && gh.model_quality, acc = q && q.occupancy_accuracy_model;
      return [h("div", { class: "grid g3" }, tile("Photos", fmt.p(hm.image_test_top1), vt ? `of ${fmt.n(vt.n)} test photos, ${vis.champion.species} species` : "of the test photos"), tile("Sounds", fmt.p(hm.audio_test_top1), at ? `of ${fmt.n(at.n)} test sounds, ${aud.labels.taxa.length} species` : "of the test sounds"),
        acc ? tile("Ghost Lens", fmt.p(acc), `of known answers hidden from it. Counting gets ${fmt.p(q.occupancy_accuracy_naive)}`) : null), h("p", { class: "muted", style: { marginTop: "22px" } }, "The test photos and sounds were never used for training."),
      h("div", { class: "folds" }, fold("Accuracy in detail", () => accuracyDetail(hm, vis, aud)), fold("Every answer so far", () => answersSoFar(ov)))];
    });
    root.append(block("What it cannot do yet", h("ul", { class: "narration", style: { fontSize: "16px", gap: "10px" } }, ["Animals outside its list cannot be named. They are marked as unfamiliar.", "Very small, hidden or crowded animals can be missed.",
      "Many animals close together are harder to count and name.", "A location helps only a little. The picture or the sound decides."].map(t => h("li", {}, t)))));
  },
};

function accuracyDetail(hm, vis, aud) {
  const vt = (vis && vis.champion && vis.champion.test) || {}, at = (aud && aud.species) || {}, row = (k, a, b) => ({ k, a, b });
  return h("div", { class: "stack" }, table([{ label: "Measure", key: "k" }, { label: "Photos", key: "a", num: true }, { label: "Sounds", key: "b", num: true }], [
    row("The first answer is right", fmt.p(hm.image_test_top1, 1), fmt.p(hm.audio_test_top1, 1)), row("The right answer is in the first five", fmt.p(vt.top5, 1), fmt.p(at.top5, 1)), row("Average over species (macro F1)", fmt.f(hm.image_test_macro_f1, 2), fmt.f(hm.audio_test_macro_f1, 2)),
    row("Tells known from unknown species (AUROC)", fmt.f(hm.image_unknown_auroc, 2), fmt.f(hm.audio_unknown_auroc, 2)), row("Unknown species wrongly accepted, when 95% of known ones are accepted", fmt.p(hm.image_unknown_fpr95), fmt.p(hm.audio_unknown_fpr95))]),
    aud && aud.activity ? h("p", { class: "muted" }, `It hears ${fmt.p(aud.activity.test_recall_animal)} of animal sounds and rejects ${fmt.p(aud.activity.test_specificity_noise)} of background noise.`) : null);
}

function answersSoFar(ov) {
  const v = CATS.map(c => ov.by_decision[c] || 0);
  return h("div", { class: "stack" }, h("p", {}, `${fmt.n(ov.total)} photos, videos and sounds analysed, ${ov.species_recognised} species found.`),
    plot([{ type: "bar", orientation: "h", y: CATS.map(c => CAT_LABEL[c]), x: v, text: v.map(String), textposition: "outside", cliponaxis: false, marker: { color: CATS.map(c => CAT_COLOR[c]) }, hovertemplate: "%{y}: %{x}<extra></extra>" }],
      { height: 230, showlegend: false, margin: { l: 120, r: 50, t: 6, b: 30 }, yaxis: { autorange: "reversed" }, ariaLabel: "Answers by kind" }, { cols: [{ label: "Answer", key: "a" }, { label: "Records", key: "n", num: true }], rows: CATS.map((c, i) => ({ a: CAT_LABEL[c], n: fmt.n(v[i]) })) }),
    h("div", {}, h("a", { class: "btn ghost", href: "#/results" }, "See all results")));
}

PAGES.results = {
  title: "Results", menu: "about", async render(root, arg) {
    const p0 = new URLSearchParams((arg || "").replace(/^\?/, "")), q = (p0.get("q") || "").trim();
    let show = p0.get("show") || "", dec = "", size = 24;
    if (q) { document.querySelectorAll("#nav a").forEach(a => { a.classList.remove("on"); a.removeAttribute("aria-current"); }); $("#search-q").value = q; }
    const list = h("div"), sel = h("select", { "aria-label": "Answer", onchange: () => { dec = sel.value; size = 24; load(); } }, h("option", { value: "" }, "All answers"), CATS.map(c => h("option", { value: c }, CAT_LABEL[c])));
    root.append(h("h1", {}, q ? `Results for "${q}"` : "All results"), h("p", { class: "lede" }, q ? "Species and records that match your search." : "Everything ECHOES has analysed, including the sample photos and sounds it came with."));
    if (q) {
      const sp = await API.get(`/api/species-info?q=${enc(q)}`).catch(() => ({ items: [] }));
      if (sp.items && sp.items.length) root.append(h("h2", {}, "Species"), h("div", { class: "pics", style: { marginBottom: "60px" } }, sp.items.slice(0, 4).map(speciesCard)), h("h2", {}, "Records"));
    }
    root.append(h("div", { class: "filters" }, segment([["", "All"], ["image", "Photos"], ["audio", "Sounds"], ["both", "Photo and sound"]], show, v => { show = v; size = 24; load(); }, "Kind"), sel), list);
    const get = () => { const p = new URLSearchParams({ size, sort: "created" }); if (q) p.set("q", q); if (show) p.set("modality", show); if (dec) p.set("decision", dec); return API.get(`/api/observations?${p}`); };
    const draw = d => d.items.length ? [h("div", { class: "pics" }, d.items.map(thumbCard)), d.total > d.items.length ? h("div", { class: "pager" }, `${d.items.length} of ${fmt.n(d.total)}`, size < 200 ? h("button", { class: "btn ghost", type: "button", onclick: async e => { e.target.disabled = true; size = Math.min(200, size + 24); const y = scrollY; list.replaceChildren(...draw(await get()).filter(Boolean)); scrollTo(0, y); } }, "Show more") : null) : null]
      : [empty(q ? `No records for "${q}".` : "Nothing matches these filters.", q ? "Check the spelling, or look in <a href='#/species'>Species</a>." : null)];
    const load = () => section(list, async () => draw(await get()));
    await load();
  },
};
