/* Tab 12: Ghost Lens - PS2 bonus mission "The Ghost Population".
   What is truly disappearing, not merely what is no longer being detected. Every number comes from /api/ghost/*,
   which serves the files written by `python -m echoes.ghost.run` (offline; BLIND truth is never used). */
"use strict";

const GL = {
  CALLS: ["GENUINE_LOSS", "GHOST_DECLINE", "GHOST_INCREASE", "GENUINE_GAIN", "UNCERTAIN", "STABLE"],
  LABEL: { GENUINE_LOSS: "Real loss", GHOST_DECLINE: "Ghost decline", GHOST_INCREASE: "Ghost increase", GENUINE_GAIN: "Real gain",
    STABLE: "Stable", UNCERTAIN: "Uncertain" },
  HINT: { GENUINE_LOSS: "was there early and is really gone", GHOST_DECLINE: "looks gone, is not", GHOST_INCREASE: "looks new, is not",
    GENUINE_GAIN: "really arrived", STABLE: "no real change", UNCERTAIN: "evidence is mixed: check in the field" },
  /* validated with the dataviz palette checker (dark surface): red, blue, teal + two neutrals; ghosts share teal and are
     told apart by hatching and their label, never by colour alone */
  COLOR: { GENUINE_LOSS: "#eb6263", GENUINE_GAIN: "#338ced", GHOST_DECLINE: "#00a888", GHOST_INCREASE: "#00a888",
    UNCERTAIN: "#8a948e", STABLE: "#3d4741" },
  PATTERN: { GHOST_DECLINE: "\\", GHOST_INCREASE: "/" },
  PART: { real: ["Real change", "#338ced"], effort: ["Recorder uptime", "#e76624"], firmware: ["Firmware F2", "#00a888"],
    conditions: ["Noise and weather", "#7d8781"], residual: ["Chance", "#4b5550"] },
  VERDICT: { REAL_DECLINE: "Real decline", REAL_INCREASE: "Real increase", STABLE: "Stable", HIDDEN_DECLINE: "Hidden decline",
    HIDDEN_INCREASE: "Hidden increase", GHOST_INCREASE: "Ghost increase", GHOST_DECLINE: "Ghost decline" },
  VERDICT_TEXT: {
    REAL_DECLINE: "The count and the corrected trend agree: a real decline.",
    REAL_INCREASE: "The count and the corrected trend agree: a real increase.",
    STABLE: "No real change, and the count does not mislead.",
    HIDDEN_DECLINE: "Really declining, but ghosts make the count look flat or rising.",
    HIDDEN_INCREASE: "Really increasing, but the count looks flat or falling.",
    GHOST_INCREASE: "The count rises, but the species did not really increase.",
    GHOST_DECLINE: "The count falls, but the species did not really decline.",
  },
  MISLEADING: ["HIDDEN_DECLINE", "HIDDEN_INCREASE", "GHOST_INCREASE", "GHOST_DECLINE"],
  RULE: { id_format: "IDs with spaces or lower case", wave_label: "Wave labels written other ways", category_label: "Category labels with spaces or wrong case",
    missing_marker: "Missing values written as '', NA, NULL", duplicate_row: "Exact duplicate rows", out_of_range: "Values outside 0 to 1",
    impossible_value: "Impossible values (negative minutes or counts)", true_false_text: "'true' / 'false' instead of 1 / 0",
    percent_text: "Scores written as percentages", recovered_detection: "Missing detections recovered from the score",
    stray_spaces: "Values with stray spaces", unparseable_number: "Values that are not numbers", conflicting_duplicate: "Conflicting duplicates" },
  pts(v, d = 0) { return v == null ? "—" : `${v >= 0 ? "+" : "−"}${Math.abs(100 * v).toFixed(d)} pts`; },
};

function glCall(c) { return h("span", { class: `gcall ${c}`, title: GL.HINT[c] }, GL.LABEL[c] || c); }
function glVerdict(v) { return h("span", { class: `gverdict ${GL.MISLEADING.includes(v) ? "mis" : ""}` }, GL.VERDICT[v] || v); }

PAGES.ghost = {
  title: "Ghost Lens",
  async render(root, arg) {
    root.classList.add("ghost-page");
    root.append(h("h1", {}, "Ghost Lens"),
      h("p", { class: "lede" }, "Discover what is truly disappearing, not merely what is no longer being detected. The Ghost Population ",
        "survey changed under the animals: recorders were switched off more often and new F2 firmware raised false alarms. ",
        "Ghost Lens separates real change from these ghosts, with an exact probability for every site and species."));
    const body = h("div");
    root.append(body);
    await section(body, async () => {
      const st = await API.get("/api/ghost/status");
      if (!st.ready) return empty("No Ghost Lens results yet.", "Run <code>python -m echoes.ghost.run</code> in the project folder (about 30 seconds, offline), then reload this tab.");
      const [rep, autopsy, twins, plan, quality, metrics] = await Promise.all(["summary", "autopsy", "twins", "plan", "quality", "metrics"]
        .map(p => API.get(`/api/ghost/${p}`)));
      const drawer = glDrawer();
      const openSite = id => drawer.open(id);
      const out = [glHeadline(rep, st), glRegions(rep), glAutopsy(rep, autopsy), glCallsSection(rep, openSite), glTwins(twins),
        await glBudget(plan, metrics, openSite), glDoctor(quality), glHonest(rep, metrics), drawer.el];
      if (arg) setTimeout(() => openSite(decodeURIComponent(arg)), 0);
      return out;
    }, "Reading Ghost Lens results…");
  },
};

/* ---------------------------------------------------------------------------------------------------- headline */
function glHeadline(rep, st) {
  const b = rep.headline.blind, mq = rep.model_quality, hid = rep.headline.hidden_losses;
  const run = st.run || {};
  const meta = h("div", { class: "row gl-meta" },
    h("span", { class: "chip ok" }, "BLIND truth used: none"), h("span", { class: "chip" }, "Runs offline"),
    h("span", { class: "chip" }, `Contract v${rep.provenance.contract_version}`),
    h("span", { class: "chip" }, `Run ${fmt.dt(rep.generated_at)} · ${fmt.n(run.seconds, 0)} s`));
  const tiles = h("div", { class: "grid g6 gl-tiles" },
    tile("Real losses", fmt.n(b.GENUINE_LOSS), "BLIND site-species pairs, chance of loss ≥ 50%", GL.COLOR.GENUINE_LOSS),
    tile("Hidden real losses", fmt.n(hid.blind), `of the ${fmt.n(b.GENUINE_LOSS)}: gone, yet still 'detected' late by false alarms`, GL.COLOR.GENUINE_LOSS),
    tile("Ghost declines", fmt.n(b.GHOST_DECLINE), "look gone on BLIND sites, are not", GL.COLOR.GHOST_DECLINE),
    tile("Ghost increases", fmt.n(b.GHOST_INCREASE), "look new on BLIND sites, are not", GL.COLOR.GHOST_INCREASE),
    tile("Uncertain", fmt.n(b.UNCERTAIN), "BLIND pairs sent to the field-check plan", GL.COLOR.UNCERTAIN),
    tile("Right on hidden sites", fmt.p(mq.occupancy_accuracy_model, 1), `naive counting ${fmt.p(mq.occupancy_accuracy_naive, 1)} (CAL sites held out)`));
  return h("section", { class: "stack" }, meta, tiles, h("div", { class: "note" }, rep.headline.sentence));
}

/* ------------------------------------------------------------------------------------- naive vs corrected by region */
function glRegions(rep) {
  const waves = ["W0", "W1", "W2", "W3"];
  const cards = ["CENTRAL", "NORTH", "SOUTH"].map(r => {
    const d = rep.regions[r];
    const naive = waves.map(w => d.occupancy_naive[w]), model = waves.map(w => d.occupancy_model[w]);
    const chart = plot([
      { type: "scatter", mode: "lines+markers", name: "Naive count (detected at least once)", x: waves, y: naive,
        line: { color: "#a7b0aa", width: 2, dash: "dot" }, marker: { size: 8, color: "#a7b0aa" }, hovertemplate: "Naive %{x}: %{y:.0%}<extra></extra>" },
      { type: "scatter", mode: "lines+markers", name: "Corrected (16 stories)", x: waves, y: model,
        line: { color: "#338ced", width: 2 }, marker: { size: 8, color: "#338ced" }, hovertemplate: "Corrected %{x}: %{y:.0%}<extra></extra>" },
    ], { height: 250, yaxis: { tickformat: ".0%", range: [0.3, 0.95], title: "occupied" }, hovermode: "x unified",
      legend: { orientation: "h", y: 1.18, x: 0 }, margin: { l: 56, r: 12, t: 40, b: 30 }, ariaLabel: `${r}: naive count versus corrected occupancy by wave` },
    { cols: [{ label: "Wave", key: "w" }, { label: "Naive", key: "n", num: true }, { label: "Corrected", key: "m", num: true }],
      rows: waves.map((w, i) => ({ w, n: fmt.p(naive[i], 1), m: fmt.p(model[i], 1) })) });
    const top = d.top_species_at_risk[0];
    return h("section", { class: "card" },
      h("div", { class: "card-head" }, h("h2", {}, r[0] + r.slice(1).toLowerCase()), h("span", { class: "chip" + (d.priority_rank === 1 ? " warn" : "") }, `Priority #${d.priority_rank}`)),
      h("div", { class: "gl-change" },
        h("div", {}, h("span", { class: "faint" }, "Naive says"), h("b", { class: "num" }, GL.pts(d.naive_change_w0_w3))),
        h("div", {}, h("span", { class: "faint" }, "Really"), h("b", { class: "num" }, GL.pts(d.corrected_change_w0_w3))),
        h("div", {}, h("span", { class: "faint" }, "Ghost Index"), h("b", { class: "num" }, fmt.p(d.ghost_index, 0)))),
      chart,
      h("div", { class: "faint" }, `${d.genuine_losses_all} real losses (${d.genuine_losses_blind} on BLIND sites), ${d.misleading_trends} of 10 species trends misleading. `,
        top ? `Most at risk: ${top.species_id} (about ${fmt.n(top.expected_sites_lost, 1)} sites lost).` : ""));
  });
  return h("section", { class: "gl-block" }, h("h2", { class: "section-title" }, "Naive count vs what is really there, W0 to W3"),
    h("p", { class: "faint gl-explain" }, "Ghost Index: the share of the change in counts caused by recorder uptime, firmware and conditions rather than by the animals (weighted by conservation weight)."),
    h("div", { class: "grid g3" }, cards));
}

/* --------------------------------------------------------------------------------------------------- trend autopsy */
function glAutopsy(rep, rows) {
  const species = [...new Set(rows.map(r => r.species_id))].sort();
  const regions = ["CENTRAL", "NORTH", "SOUTH"];
  const guild = Object.fromEntries(rep.species.map(s => [s.species_id, s.guild.replace("_", " ")]));
  const byKey = Object.fromEntries(rows.map(r => [`${r.species_id}|${r.region}`, r]));
  const first = rep.most_misleading_trends[0] || rows[0];
  let sel = `${first.species_id}|${first.region}`;
  const detail = h("div", { class: "gl-autopsy-detail" });
  const grid = h("div", { class: "gl-grid", role: "grid", "aria-label": "Trend autopsy: species by region" });
  const arrow = v => v > 0.025 ? "↑" : v < -0.025 ? "↓" : "→";
  const draw = () => {
    grid.replaceChildren(h("div", { class: "gl-gh" }, "Species"), ...regions.map(r => h("div", { class: "gl-gh" }, r[0] + r.slice(1).toLowerCase())));
    for (const s of species) {
      grid.append(h("div", { class: "gl-gs" }, h("b", {}, s), h("span", { class: "faint" }, guild[s] || "")));
      for (const r of regions) {
        const a = byKey[`${s}|${r}`];
        const mis = GL.MISLEADING.includes(a.verdict);
        grid.append(h("button", { class: `gl-cell ${mis ? "mis" : ""} ${sel === `${s}|${r}` ? "on" : ""}`, type: "button",
          "aria-pressed": String(sel === `${s}|${r}`), title: `${s} ${r}: ${GL.VERDICT[a.verdict]}`,
          onclick: () => { sel = `${s}|${r}`; draw(); } },
        h("span", { class: "gl-cell-v" }, GL.VERDICT[a.verdict]),
        h("span", { class: "num" }, `count ${arrow(a.naive_change)} ${GL.pts(a.naive_change)}`),
        h("span", { class: "num" }, `real ${arrow(a.corrected_change)} ${GL.pts(a.corrected_change)}`)));
      }
    }
    detail.replaceChildren(glWaterfall(byKey[sel], guild));
  };
  draw();
  const nMis = rows.filter(r => GL.MISLEADING.includes(r.verdict)).length;
  return h("section", { class: "gl-block" },
    h("h2", { class: "section-title" }, "Trend Autopsy: why each count went up or down"),
    h("p", { class: "faint gl-explain" }, `${nMis} of ${rows.length} species trends mislead (outlined). Pick a cell: the waterfall splits the change in the naive count `,
      "into real change, recorder uptime, firmware and conditions (exact Shapley split of the expected change; 'chance' is what is left)."),
    h("div", { class: "gl-autopsy" }, h("div", { class: "card" }, grid), h("div", { class: "card" }, detail)));
}

function glWaterfall(a, guild) {
  const steps = [["real", a.real_part], ["effort", a.effort_part], ["firmware", a.firmware_part], ["conditions", a.conditions_part], ["residual", a.residual]];
  const x = ["Count W0"], y = [a.naive_w0], base = [0], col = ["#a7b0aa"], text = [fmt.p(a.naive_w0, 0)];
  let cum = a.naive_w0;
  for (const [k, v] of steps) {
    x.push(GL.PART[k][0]); base.push(Math.min(cum, cum + v)); y.push(Math.abs(v)); col.push(GL.PART[k][1]); text.push(GL.pts(v, 1));
    cum += v;
  }
  x.push("Count W3"); y.push(a.naive_w3); base.push(0); col.push("#a7b0aa"); text.push(fmt.p(a.naive_w3, 0));
  const lo = Math.max(0, Math.min(...base) - 0.08), hi = Math.min(1, Math.max(...base.map((b, i) => b + y[i])) + 0.08);
  const chart = plot([{ type: "bar", x, y, base, marker: { color: col, line: { color: "#171c19", width: 2 } }, text, textposition: "outside",
    cliponaxis: false, hovertemplate: "%{x}: %{text}<extra></extra>" }],
  { height: 300, yaxis: { tickformat: ".0%", range: [lo, hi], title: "sites with a detection" }, showlegend: false, bargap: 0.25,
    margin: { l: 60, r: 10, t: 16, b: 60 }, ariaLabel: "Trend autopsy waterfall" },
  { cols: [{ label: "Step", key: "s" }, { label: "Change", key: "v", num: true }], rows: x.map((s, i) => ({ s, v: text[i] })) });
  return h("div", { class: "stack" },
    h("div", { class: "card-head" }, h("h2", {}, `${a.species_id} (${guild[a.species_id] || ""}), ${a.region[0] + a.region.slice(1).toLowerCase()}`), glVerdict(a.verdict)),
    h("p", { class: "muted gl-says" }, `The count says ${GL.pts(a.naive_change)}; the animals really changed by ${GL.pts(a.corrected_change)} `,
      `(share of sites occupied ${fmt.p(a.occ_w0, 0)} → ${fmt.p(a.occ_w3, 0)}). ${GL.VERDICT_TEXT[a.verdict]}`),
    chart,
    h("div", { class: "legend" }, Object.values(GL.PART).map(([l, c]) => h("span", {}, h("span", { class: "swatch", style: { background: c } }), l))),
    h("p", { class: "muted small" }, "The waterfall counts detections, the sentence above counts animals. A real change in the share of ",
      "sites occupied shows up smaller in the detections, because a species that is there is not found on every visit."));
}

/* --------------------------------------------------------------------------------------------- calls per site */
function glCallsSection(rep, openSite) {
  const wrap = h("div");
  let split = "BLIND", callSel = "", regionSel = "";
  const chartBox = h("div"), tableBox = h("div");
  const splitBtns = h("div", { class: "row", role: "group", "aria-label": "Sites" });
  const callSelect = h("select", { "aria-label": "Label" }, h("option", { value: "" }, "All labels"), GL.CALLS.map(c => h("option", { value: c }, GL.LABEL[c])));
  const regionSelect = h("select", { "aria-label": "Region" }, h("option", { value: "" }, "All regions"), ["CENTRAL", "NORTH", "SOUTH"].map(r => h("option", { value: r }, r)));
  const siteInput = h("input", { type: "search", placeholder: "Open a site, e.g. SITE-110", "aria-label": "Open a site" });
  const load = async () => {
    await section(chartBox, async () => {
      const q = new URLSearchParams(); if (split) q.set("split", split);
      const rows = await API.get(`/api/ghost/calls?${q}`);
      const regions = ["CENTRAL", "NORTH", "SOUTH"];
      const traces = GL.CALLS.map(c => ({ type: "bar", orientation: "h", name: GL.LABEL[c], y: regions, x: regions.map(r => rows.filter(x => x.region === r && x.call === c).length),
        marker: { color: GL.COLOR[c], line: { color: "#171c19", width: 2 }, pattern: GL.PATTERN[c] ? { shape: GL.PATTERN[c], fillmode: "overlay", fgcolor: "#0e1210", size: 7, solidity: 0.35 } : undefined },
        hovertemplate: `${GL.LABEL[c]}: %{x}<extra>%{y}</extra>` }));
      return plot(traces, { barmode: "stack", height: 260, xaxis: { title: "site-species pairs" }, yaxis: { autorange: "reversed" },
        legend: { orientation: "h", y: 1.32, x: 0, traceorder: "normal" }, margin: { l: 80, r: 10, t: 64, b: 40 }, ariaLabel: "Labels by region" },
      { cols: [{ label: "Region", key: "r" }, ...GL.CALLS.map(c => ({ label: GL.LABEL[c], key: c, num: true }))],
        rows: regions.map(r => Object.assign({ r }, ...GL.CALLS.map(c => ({ [c]: rows.filter(x => x.region === r && x.call === c).length })))) });
    });
    await section(tableBox, async () => {
      const q = new URLSearchParams(); if (split) q.set("split", split); if (callSel) q.set("call", callSel); if (regionSel) q.set("region", regionSel);
      const rows = await API.get(`/api/ghost/calls?${q}`);
      rows.sort((a, b) => GL.CALLS.indexOf(a.call) - GL.CALLS.indexOf(b.call) || b.p_loss - a.p_loss);
      if (!rows.length) return empty("No site-species pairs with this label.");
      return h("div", { class: "stack" }, h("div", { class: "faint" }, `${rows.length} site-species pairs. Click a row to open the site.`),
        table([{ label: "Site", key: "site_id" }, { label: "Region", key: "region" }, { label: "Species", key: "species_id" },
          { label: "Label", render: r => glCall(r.call) }, { label: "Chance of loss", render: r => fmt.p(r.p_loss, 0), num: true },
          { label: "Chance of gain", render: r => fmt.p(r.p_gain, 0), num: true }, { label: "Why", render: r => h("span", { class: "wrap" }, r.reason) }],
        rows.slice(0, 300), r => openSite(r.site_id)));
    });
  };
  const mk = (v, l) => h("button", { class: "chip filter" + (split === v ? " on" : ""), type: "button", "aria-pressed": String(split === v), "data-v": v,
    onclick: () => { split = v; splitBtns.querySelectorAll("button").forEach(b => { const on = b.dataset.v === v; b.classList.toggle("on", on); b.setAttribute("aria-pressed", String(on)); }); load(); } }, l);
  splitBtns.append(mk("BLIND", "BLIND sites"), mk("CAL", "CAL sites"), mk("", "All 120 sites"));
  callSelect.onchange = () => { callSel = callSelect.value; load(); };
  regionSelect.onchange = () => { regionSel = regionSelect.value; load(); };
  siteInput.addEventListener("keydown", e => { if (e.key === "Enter" && siteInput.value.trim()) openSite(siteInput.value.trim()); });
  wrap.append(h("h2", { class: "section-title" }, "Every site and species, labelled"),
    h("p", { class: "faint gl-explain" }, GL.CALLS.map(c => `${GL.LABEL[c]}: ${GL.HINT[c]}`).join(" · ")),
    h("div", { class: "row filters" }, splitBtns, callSelect, regionSelect, siteInput),
    h("div", { class: "grid g2" }, h("div", { class: "card" }, h("h3", {}, "Labels by region"), chartBox), h("div", { class: "card" }, h("h3", {}, "What the labels say"), glLegendList())),
    h("div", { class: "card", style: { marginTop: "14px" } }, tableBox));
  load();
  return h("section", { class: "gl-block" }, wrap);
}

function glLegendList() {
  return h("ul", { class: "gl-legend-list" }, GL.CALLS.map(c => h("li", {}, glCall(c), h("span", { class: "muted" }, " ", GL.HINT[c]))),
    h("li", { class: "faint" }, "Real loss: present in W0 or W1 and absent in both W2 and W3 with a chance of 50% or more. Ghost labels: the naive pattern says loss or gain, but the chance is under 20%."));
}

/* --------------------------------------------------------------------------------------------- firmware twins */
function glTwins(t) {
  const b = t.blind;
  const rows = [["All twins", b], ["Audio", t.blind_by_modality.audio], ["Camera", t.blind_by_modality.camera]].filter(r => r[1] && r[1].pairs);
  const chart = plot([
    { type: "bar", name: "F1 firmware", x: rows.map(r => r[0]), y: rows.map(r => r[1].f1_rate), marker: { color: "#338ced", line: { color: "#171c19", width: 2 } },
      text: rows.map(r => fmt.p(r[1].f1_rate, 1)), textposition: "outside", cliponaxis: false, hovertemplate: "F1 %{x}: %{y:.1%}<extra></extra>" },
    { type: "bar", name: "F2 firmware", x: rows.map(r => r[0]), y: rows.map(r => r[1].f2_rate), marker: { color: "#e76624", line: { color: "#171c19", width: 2 } },
      text: rows.map(r => fmt.p(r[1].f2_rate, 1)), textposition: "outside", cliponaxis: false, hovertemplate: "F2 %{x}: %{y:.1%}<extra></extra>" },
  ], { barmode: "group", height: 260, yaxis: { tickformat: ".0%", title: "visits with a detection", rangemode: "tozero" }, legend: { orientation: "h", y: -0.2 },
    margin: { l: 56, r: 10, t: 18, b: 40 }, ariaLabel: "Firmware twins: detection rate on F1 and F2 visits at the same BLIND site, wave and species" },
  { cols: [{ label: "Twins", key: "a" }, { label: "Pairs", key: "n", num: true }, { label: "F1", key: "f1", num: true }, { label: "F2", key: "f2", num: true }, { label: "F2 − F1", key: "d", num: true }],
    rows: rows.map(r => ({ a: r[0], n: fmt.n(r[1].pairs), f1: fmt.p(r[1].f1_rate, 1), f2: fmt.p(r[1].f2_rate, 1), d: GL.pts(r[1].diff, 1) })) });
  const cal = t.cal_truth_split || {};
  const inside = b.model_expected_diff >= b.ci95[0] && b.model_expected_diff <= b.ci95[1];
  const facts = h("div", { class: "stack" },
    h("div", { class: "gl-big" }, h("b", { class: "num" }, GL.pts(b.diff, 1)), h("span", { class: "muted" }, ` more detections per visit on F2 (95% CI ${GL.pts(b.ci95[0], 1)} to ${GL.pts(b.ci95[1], 1)})`)),
    h("p", { class: "muted" }, `Measured on ${fmt.n(b.pairs)} twin pairs at ${b.sites} BLIND sites: same site, same wave, same species, same modality, `,
      "one visit on F1 and one on F2. The animals are the same, so the difference is the firmware. No truth is used."),
    h("p", { class: "muted" }, `The detection model, trained only on CAL sites, predicts ${GL.pts(b.model_expected_diff, 1)} for these same visits`,
      inside ? " — inside the measured interval." : ` — just outside the measured interval, so it may slightly overstate F2 on BLIND sites.`),
    cal.absent ? table([{ label: "On CAL sites (truth known)", key: "k" }, { label: "F1", key: "f1", num: true }, { label: "F2", key: "f2", num: true }], [
      { k: "Species absent: false alarms", f1: fmt.p(cal.absent.F1, 1), f2: fmt.p(cal.absent.F2, 1) },
      { k: "Species present: detections", f1: fmt.p(cal.present.F1, 1), f2: fmt.p(cal.present.F2, 1) }]) : null,
    h("div", { class: "faint" }, t.south_note));
  return h("section", { class: "gl-block" }, h("h2", { class: "section-title" }, "Firmware Twins: proving the F2 bias without any truth"),
    h("div", { class: "grid g2" }, h("div", { class: "card" }, chart), h("div", { class: "card" }, facts)));
}

/* ------------------------------------------------------------------------------------------------- truth budget */
async function glBudget(plan0, metrics, openSite) {
  const min = plan0.min_budget_needed, maxB = Math.max(60, plan0.budget);
  const slider = h("input", { type: "range", min, max: maxB, value: plan0.budget, step: 1, "aria-label": "Budget in units", class: "gl-slider" });
  const val = h("b", { class: "num gl-budget-val" }, String(plan0.budget));
  const result = h("div"), curveBox = h("div");
  const bt = metrics.planner_backtest;
  const drawCurve = budget => {
    const c = plan0.curve;
    curveBox.replaceChildren(plot([
      { type: "scatter", mode: "lines", name: "Exact optimiser", x: c.map(r => r.budget), y: c.map(r => r.optimal), line: { color: "#338ced", width: 2 },
        hovertemplate: "Optimal at %{x} units: %{y:.1f}<extra></extra>" },
      { type: "scatter", mode: "lines", name: "Greedy (best value per cost)", x: c.map(r => r.budget), y: c.map(r => r.greedy), line: { color: "#e76624", width: 2, dash: "dot" },
        hovertemplate: "Greedy at %{x} units: %{y:.1f}<extra></extra>" },
    ], { height: 260, xaxis: { title: "budget (units)" }, yaxis: { title: "value (weighted)" }, hovermode: "x unified",
      shapes: [{ type: "line", x0: budget, x1: budget, y0: 0, y1: 1, yref: "paper", line: { color: "#efefef", width: 1, dash: "dash" } }],
      legend: { orientation: "h", y: 1.2, x: 0 }, margin: { l: 60, r: 10, t: 40, b: 40 }, ariaLabel: "Value of the field-check plan by budget" },
    { cols: [{ label: "Budget", key: "b", num: true }, { label: "Optimal", key: "o", num: true }, { label: "Greedy", key: "g", num: true }],
      rows: c.map(r => ({ b: r.budget, o: fmt.f(r.optimal, 2), g: fmt.f(r.greedy, 2) })) }));
  };
  const draw = async budget => {
    await section(result, async () => {
      const p = budget === plan0.budget ? plan0 : await API.get(`/api/ghost/plan?budget=${budget}`);
      if (!p.feasible) return empty(p.message || "Not feasible.");
      const checks = h("div", { class: "row" }, ["CENTRAL", "NORTH", "SOUTH"].map(r => h("span", { class: "chip " + (p.per_region[r] >= 2 ? "ok" : "bad") },
        `${p.per_region[r] >= 2 ? "✓" : "✗"} ${r[0] + r.slice(1).toLowerCase()}: ${p.per_region[r]} sites`)),
      h("span", { class: "chip " + (p.spent <= p.budget ? "ok" : "bad") }, `${p.spent <= p.budget ? "✓" : "✗"} ${p.spent} of ${p.budget} units`));
      const gain = p.greedy_value > 0 ? (p.value - p.greedy_value) / p.greedy_value : 0;
      const summary = h("p", { class: "muted" }, `${p.sites.length} BLIND sites. They remove ${fmt.f(p.value, 1)} weighted expected wrong calls, `,
        `${fmt.p(p.share_of_total_value, 0)} of all the doubt on BLIND sites. Greedy reaches ${fmt.f(p.greedy_value, 1)}`,
        gain > 0.0005 ? ` (the exact plan is ${fmt.p(gain, 1)} better).` : " (the same value at this budget).");
      const tbl = table([{ label: "Site", key: "site_id" }, { label: "Region", key: "region" }, { label: "Cost", key: "cost", num: true },
        { label: "Value", render: r => fmt.f(r.value, 2), num: true }, { label: "Expected losses", render: r => fmt.f(r.expected_losses, 1), num: true },
        { label: "Species in doubt", render: r => r.top_species.join(", ") }], p.sites, r => openSite(r.site_id));
      return h("div", { class: "stack" }, checks, summary, tbl);
    });
    drawCurve(budget);
  };
  let timer = null;
  slider.addEventListener("input", () => { val.textContent = slider.value; clearTimeout(timer); timer = setTimeout(() => draw(Number(slider.value)), 180); });
  draw(plan0.budget);
  const btText = bt ? h("div", { class: "note" }, `Backtest on CAL sites (planned from held-out predictions, then scored with the truth): the plan's sites hold `,
    `${fmt.p(bt.optimal.share, 0)} of the conservation-weighted wrong or uncertain labels, against ${fmt.p(bt.random_mean.share, 0)} for random plans `,
    `of the same budget (greedy: ${fmt.p(bt.greedy.share, 0)}).`) : null;
  return h("section", { class: "gl-block" }, h("h2", { class: "section-title" }, "Truth Budget: where to send the field team"),
    h("p", { class: "faint gl-explain" }, `Value of checking a site: for each species, conservation weight × the chance our loss or gain label there is wrong. `,
      `Exact dynamic programme, BLIND sites only, at least 2 sites in every region (needs at least ${min} units).`),
    h("div", { class: "grid g2" },
      h("div", { class: "card stack" }, h("div", { class: "row between" }, h("label", { class: "inline" }, "Budget ", slider), h("span", {}, val, h("span", { class: "faint" }, " units"))), result),
      h("div", { class: "card stack" }, h("h3", {}, "Value by budget"), curveBox, btText)));
}

/* ------------------------------------------------------------------------------------------------- data doctor */
function glDoctor(q) {
  const rules = Object.entries(q.fixes_by_rule).sort((a, b) => b[1] - a[1]);
  const chart = barH(rules.map(r => GL.RULE[r[0]] || r[0]), rules.map(r => r[1]), { left: 270, xtitle: "fixes", labelCol: "Fix", valueCol: "Count",
    text: rules.map(r => fmt.n(r[1])), color: "#338ced" });
  const im = q.imputation || {};
  const checks = h("ul", { class: "gl-checks" }, q.checks.map(c => h("li", { class: c.passed ? "ok" : "bad" }, h("b", {}, c.passed ? "✓ " : "✗ "), c.detail)));
  return h("section", { class: "gl-block" }, h("h2", { class: "section-title" }, `Data Doctor: ${fmt.n(q.total_fixes)} fixes, ${q.checks_passed} of ${q.checks_total} checks passed`),
    h("div", { class: "grid g2" }, h("div", { class: "card" }, h("h3", {}, "Every fix, counted"), chart),
      h("div", { class: "card stack" }, h("h3", {}, "Consistency checks"), checks,
        h("div", { class: "note" }, `${fmt.n(im.recorder_off_visits)} visits had the recorder off: they are never counted as "not detected". `,
          `${fmt.n(im.effort_imputed_visits)} visits had impossible or missing minutes (filled from similar visits, flagged); `,
          `${fmt.n(im.detection_from_score_rows)} missing detections were recovered from the score with the detector's own rule.`))));
}

/* ------------------------------------------------------------------------------------------------- honest check */
function glHonest(rep, m) {
  const q = rep.model_quality, c = m.calls || {};
  const rows = [
    ["Presence right (site, species, wave)", fmt.p(q.occupancy_accuracy_model, 1), fmt.p(q.occupancy_accuracy_naive, 1)],
    ["Brier score (lower is better)", fmt.f(q.brier_model, 3), fmt.f(q.brier_naive, 3)],
    ["Region × wave occupancy error", fmt.p(q.region_wave_mae_model, 1), fmt.p(q.region_wave_mae_naive, 1)],
    ["Species trends pointing the wrong way (of 30)", fmt.n(q.trends_opposite_model), fmt.n(q.trends_opposite_naive)],
    ["Trend error (W0 to W3)", GL.pts(q.trend_mae_model, 1).replace("+", ""), GL.pts(q.trend_mae_naive, 1).replace("+", "")],
    ["Losses flagged that are real", fmt.p(q.loss_precision_model, 0), fmt.p(q.loss_precision_naive, 0)],
    ["Real losses found", fmt.p(q.loss_recall_model, 0), fmt.p(q.loss_recall_naive, 0)],
  ];
  const callRows = GL.CALLS.filter(k => c[k] && c[k].precision != null).map(k => ({ k, n: c[k].count, p: c[k].precision }));
  return h("section", { class: "gl-block" }, h("h2", { class: "section-title" }, "How we checked: CAL sites hidden fold by fold"),
    h("p", { class: "faint gl-explain" }, m.method),
    h("div", { class: "grid g2" },
      h("div", { class: "card" }, table([{ label: "On hidden CAL sites", key: 0 }, { label: "Ghost Lens", key: 1, num: true }, { label: "Naive count", key: 2, num: true }], rows)),
      h("div", { class: "card stack" }, h("h3", {}, "How often each label is right"),
        table([{ label: "Label", render: r => glCall(r.k) }, { label: "Given", key: "n", num: true }, { label: "Right", render: r => fmt.p(r.p, 0), num: true }], callRows),
        h("h3", {}, "Known weaknesses"), h("ul", { class: "gl-weak" }, (q.known_weaknesses || []).map(w => h("li", {}, w))))));
}

/* ------------------------------------------------------------------------------------------------- site drawer */
function glDrawer() {
  const dlg = h("dialog", { class: "gl-drawer", "aria-label": "Site details" });
  dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });
  const open = async id => {
    const body = h("div");
    dlg.replaceChildren(h("div", { class: "row between" }, h("h2", {}, id.toUpperCase()), h("button", { class: "btn ghost small", type: "button", onclick: () => dlg.close() }, "Close")), body);
    if (!dlg.open) dlg.showModal();
    await section(body, async () => {
      const s = await API.get(`/api/ghost/site/${encodeURIComponent(id)}`);
      const head = h("div", { class: "row" }, h("span", { class: "chip" }, s.region), h("span", { class: "chip" + (s.split === "CAL" ? "" : " ok") }, s.split === "CAL" ? "CAL site (truth known)" : "BLIND site (no truth)"),
        h("span", { class: "chip" }, `audit cost ${s.audit_cost}`), h("span", { class: "chip" }, `${fmt.n(s.elevation_m)} m`), s.in_plan ? h("span", { class: "chip warn" }, "In the field-check plan") : null);
      const detail = h("div");
      const pick = sp => detail.replaceChildren(glSpecies(sp));
      const tbl = table([{ label: "Species", key: "species_id" }, { label: "Label", render: r => glCall(r.call) },
        { label: "Chance of loss", render: r => `${fmt.p(r.p_loss, 0)} (${fmt.p(r.p_loss_lo, 0)}–${fmt.p(r.p_loss_hi, 0)})`, num: true },
        { label: "Chance of gain", render: r => fmt.p(r.p_gain, 0), num: true }, { label: "Most likely story", render: r => h("span", { class: "mono" }, r.top_history) },
        ...(s.split === "CAL" ? [
          { label: "Held-out chance of loss", render: r => r.held_out ? fmt.p(r.held_out.p_loss, 0) : "–", num: true },
          { label: "True story", render: r => r.held_out ? h("span", { class: "mono", title: r.held_out.true_loss ? "a real loss" : r.held_out.true_gain ? "a real gain" : "" },
            r.held_out.truth + (r.held_out.true_loss ? " (loss)" : r.held_out.true_gain ? " (gain)" : "")) : "–" }] : []),
        { label: "Why", render: r => h("span", { class: "wrap" }, r.reason) }], s.species, pick);
      const note = s.split === "CAL" ? h("p", { class: "muted small" }, "CAL site: the main columns come from models that saw this site's truth. "
        + "The held-out column comes from the cross-validation fold that never saw it; compare it with the true story.") : null;
      pick(s.species.find(x => x.call === "GENUINE_LOSS") || s.species[0]);
      return h("div", { class: "stack" }, head, note, tbl, detail);
    });
  };
  return { el: dlg, open };
}

function glSpecies(sp) {
  const labels = ["0000", "0001", "0010", "0011", "0100", "0101", "0110", "0111", "1000", "1001", "1010", "1011", "1100", "1101", "1110", "1111"];
  const kind = l => (l[0] === "1" || l[1] === "1") && l[2] === "0" && l[3] === "0" ? "GENUINE_LOSS" : l[0] === "0" && l[1] === "0" && (l[2] === "1" || l[3] === "1") ? "GENUINE_GAIN" : "STABLE";
  const stories = plot([{ type: "bar", x: labels, y: sp.stories, marker: { color: labels.map(l => kind(l) === "STABLE" ? "#5f6a64" : GL.COLOR[kind(l)]), line: { color: "#171c19", width: 2 } },
    hovertemplate: "story %{x}: %{y:.1%}<extra></extra>" }],
  { height: 220, yaxis: { tickformat: ".0%", title: "probability" }, xaxis: { title: "story: present (1) or absent (0) in W0 W1 W2 W3", type: "category", tickfont: { family: "ui-monospace, Consolas, monospace" } },
    margin: { l: 56, r: 10, t: 8, b: 56 }, showlegend: false, ariaLabel: "Probability of each of the 16 stories" },
  { cols: [{ label: "Story", key: "s" }, { label: "Probability", key: "p", num: true }], rows: labels.map((s, i) => ({ s, p: fmt.p(sp.stories[i], 1) })) });
  const w = sp.waves;
  const waves = plot([
    { type: "scatter", mode: "lines", x: w.map(r => r.wave), y: w.map(r => r.p_hi), line: { width: 0 }, hoverinfo: "skip", showlegend: false },
    { type: "scatter", mode: "lines", x: w.map(r => r.wave), y: w.map(r => r.p_lo), fill: "tonexty", fillcolor: "rgba(51,140,237,.18)", line: { width: 0 }, name: "90% band", hoverinfo: "skip" },
    { type: "scatter", mode: "lines+markers", name: "Chance present", x: w.map(r => r.wave), y: w.map(r => r.p_occ), line: { color: "#338ced", width: 2 }, marker: { size: 8 },
      hovertemplate: "%{x}: %{y:.0%}<extra></extra>" },
    { type: "scatter", mode: "markers", name: "Detected at least once", x: w.map(r => r.wave), y: w.map(r => r.naive_detected ? 1.04 : -0.04),
      marker: { symbol: w.map(r => r.naive_detected ? "triangle-down" : "x"), size: 10, color: "#a7b0aa" }, hovertemplate: "%{x}: %{text}<extra></extra>",
      text: w.map(r => `${r.naive_detected ? "detected" : "not detected"}; ${r.usable_visits} usable visits, ${r.off_visits} recorder off, ${r.f2_visits} on F2`) },
  ], { height: 220, yaxis: { tickformat: ".0%", range: [-0.1, 1.1], title: "chance present" }, legend: { orientation: "h", y: -0.3 }, margin: { l: 56, r: 10, t: 8, b: 40 },
    ariaLabel: "Chance the species is present in each wave" },
  { cols: [{ label: "Wave", key: "wave" }, { label: "Chance present", key: "p", num: true }, { label: "Band", key: "b" }, { label: "Detected", key: "d" }, { label: "Usable / off / F2", key: "v" }],
    rows: w.map(r => ({ wave: r.wave, p: fmt.p(r.p_occ, 0), b: `${fmt.p(r.p_lo, 0)}–${fmt.p(r.p_hi, 0)}`, d: r.naive_detected ? "yes" : "no", v: `${r.usable_visits} / ${r.off_visits} / ${r.f2_visits}` })) });
  return h("div", { class: "stack" }, h("div", { class: "card-head" }, h("h3", {}, `${sp.species_id}: the 16 stories`), glCall(sp.call)), h("p", { class: "muted" }, sp.reason),
    h("div", { class: "grid g2" }, stories, waves));
}
