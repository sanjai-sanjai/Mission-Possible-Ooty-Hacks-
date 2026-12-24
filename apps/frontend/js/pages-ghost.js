/* Ghost Lens, the 12-hour mission "The Ghost Population": which animals are really gone, and which only look gone.
   Every number comes from /api/ghost/*, which serves the files written by `python -m echoes.ghost.run` (offline; the
   answers of the BLIND sites are never used). The page opens with the result and the "Try new data" box; everything
   else waits, closed, below them. */
"use strict";

const GL = {
  WAVES: ["W0", "W1", "W2", "W3"], REGIONS: ["CENTRAL", "NORTH", "SOUTH"],
  CALLS: ["GENUINE_LOSS", "GHOST_DECLINE", "GHOST_INCREASE", "GENUINE_GAIN", "UNCERTAIN", "STABLE"],
  LABEL: { GENUINE_LOSS: "Real loss", GHOST_DECLINE: "Ghost decline", GHOST_INCREASE: "Ghost increase", GENUINE_GAIN: "Real gain",
    STABLE: "Stable", UNCERTAIN: "Uncertain" },
  HINT: { GENUINE_LOSS: "was there early and is really gone", GHOST_DECLINE: "looks gone, is not", GHOST_INCREASE: "looks new, is not",
    GENUINE_GAIN: "really arrived", STABLE: "no real change", UNCERTAIN: "evidence is mixed: check in the field" },
  /* red, blue, teal and two neutrals, checked with the dataviz palette tool on both backgrounds; the two ghosts share
     teal and are told apart by hatching and their label, never by colour alone. DARK is for the 3D map. */
  COLOR: { GENUINE_LOSS: "#ec4647", GENUINE_GAIN: "#257de0", GHOST_DECLINE: "#00b894", GHOST_INCREASE: "#00b894", UNCERTAIN: "#8a9d96", STABLE: "#dbe4e1" },
  DARK: { GENUINE_LOSS: "#eb6263", GENUINE_GAIN: "#338ced", GHOST_DECLINE: "#00a888", GHOST_INCREASE: "#00a888", UNCERTAIN: "#8a948e", STABLE: "#3d4741" },
  PATTERN: { GHOST_DECLINE: "\\", GHOST_INCREASE: "/" },
  PART: { real: ["Real change", "#257de0"], effort: ["Recorders off", "#f47230"], firmware: ["New software", "#00b894"],
    conditions: ["Noise, rain", "#8a9d96"], residual: ["Chance", "#c3cfca"] },
  VERDICT: { REAL_DECLINE: "Real decline", REAL_INCREASE: "Real increase", STABLE: "Stable", HIDDEN_DECLINE: "Hidden decline",
    HIDDEN_INCREASE: "Hidden increase", GHOST_INCREASE: "Ghost increase", GHOST_DECLINE: "Ghost decline" },
  VERDICT_TEXT: {
    REAL_DECLINE: "Both agree: it is really declining.",
    REAL_INCREASE: "Both agree: it is really increasing.",
    STABLE: "Nothing really changed, and the count does not mislead.",
    HIDDEN_DECLINE: "It is really declining, but the count hides it.",
    HIDDEN_INCREASE: "It is really increasing, but the count hides it.",
    GHOST_INCREASE: "The count rises, but the animal did not really increase.",
    GHOST_DECLINE: "The count falls, but the animal did not really decline.",
  },
  MISLEADING: ["HIDDEN_DECLINE", "HIDDEN_INCREASE", "GHOST_INCREASE", "GHOST_DECLINE"],
  RULE: { id_format: "Site codes written differently", wave_label: "Survey names written differently", category_label: "Category names written differently",
    missing_marker: "Missing values", duplicate_row: "Rows entered twice", out_of_range: "Values outside 0 to 1",
    impossible_value: "Impossible values, such as minus minutes", true_false_text: "True or false instead of 1 or 0",
    percent_text: "Scores written as percentages", recovered_detection: "Missing reports found again from the score",
    stray_spaces: "Extra spaces", unparseable_number: "Numbers that cannot be read", conflicting_duplicate: "Rows that disagree" },
  pts(v, d = 0) { return v == null ? "—" : `${v >= 0 ? "+" : "−"}${Math.abs(100 * v).toFixed(d)} points`; },
  chance(v) { return v < 0.01 ? "under 1%" : v > 0.99 ? "over 99%" : fmt.p(v, 0); },
  region(r) { return r[0] + r.slice(1).toLowerCase(); },
  /* the reason in everyday words; the numbers stay as they are */
  plain(reason) {
    return reason.replace(/^Most likely story ([01]{4}) \(([^)]*)\).*$/, (_, s, p) => {
      const on = [...s].flatMap((c, i) => c === "1" ? [`W${i}`] : []);
      return `Most likely ${on.length === 4 ? "there all along" : on.length ? `there only in ${on.join(on.length === 2 ? " and " : ", ").replace(/, (W\d)$/, " and $1")}` : "never there"} (${p} sure).`;
    }).replace(/\bin W0-W1/g, "in the first two surveys").replace(/\bin W2-W3/g, "in the last two surveys")
      .replace(/never in (\d+) usable late visits?/, "never in the $1 later visits that count").replace(/fits? the false-alarm rate better than a species that is still there/, m => m.startsWith("fits") ? "looks like a false alarm" : "look like false alarms")
      .replace(/with this species' detection rate silence is likely even when present/, "this animal is easily missed").replace(/more than false alarms explain/, "too often to be false alarms")
      .replace(/\bon F2 firmware/g, "on the new software").replace(/late on F2\b/, "late on the new software").replace("which doubles false alarms", "which gives twice as many false alarms")
      .replace(/chance of a real loss (.*?), of a real gain (.*?) \(/, "chance it is gone $1, chance it arrived $2 (").replace("A field check would settle it", "A visit would settle it").replace(/\b1 time\b/g, "once").replace("only under", "under");
  },
  why(r) { return this.plain(r.reason).replace(/ Chance it is really gone: [^.]*\.$/, ""); },   // the chance has its own column
};

function glCall(c) { return h("span", { class: `gcall ${c}`, title: GL.HINT[c] }, GL.LABEL[c] || c); }
function glVerdict(v) { return h("span", { class: `gverdict ${GL.MISLEADING.includes(v) ? "mis" : ""}` }, GL.VERDICT[v] || v); }

PAGES.ghost = {
  title: "Ghost Lens",
  async render(root, arg) {
    root.classList.add("ghost-page");
    root.append(h("h1", {}, "Ghost Lens"), h("p", { class: "lede" }, "Forest recorders make mistakes. Ghost Lens tells you which animals are really gone, and which only look gone."));
    const body = h("div");
    root.append(body);
    await section(body, async () => {
      const st = await API.get("/api/ghost/status");
      if (!st.ready) return empty("No Ghost Lens results yet.", "Run <code>python -m echoes.ghost.run</code> in the project folder (about 30 seconds, no internet needed), then reload this page.");
      const get = p => API.get(`/api/ghost/${p}`), rep = await get("summary");
      const drawer = glDrawer(), openSite = id => drawer.open(id);
      const out = [glHeadline(rep), await glTry(), h("div", { class: "folds" },
        fold("Where to check first", async () => glBudget(await get("plan"), await get("metrics"), openSite), { hint: "the sites a field team should visit" }),
        fold("Losses by region", () => glRegions(rep)),
        fold("Every site and animal", () => glCallsSection(openSite)),
        fold("Why simple counting misleads", async () => [glAutopsy(rep, await get("autopsy")), glTwins(await get("twins"))]),
        fold("Problems found in the data", async () => glDoctor(await get("quality"))),
        fold("How we know, and what it cannot do", async () => glHonest(rep, await get("metrics")))), drawer.el];
      if (arg === "try") setTimeout(() => document.getElementById("gl-try")?.scrollIntoView(), 0);  // #/ghost/try
      else if (arg) setTimeout(() => openSite(decodeURIComponent(arg)), 0);
      return out;
    }, "Reading the Ghost Lens results…");
  },
};

/* ---------------------------------------------------------------------------------------------------- headline */
function glHeadline(rep) {
  const all = rep.headline.all, mq = rep.model_quality;
  return h("div", { class: "grid g4 gl-tiles" },
    tile("Really gone", fmt.n(all.GENUINE_LOSS), "one animal at one site, by our best estimate"),
    tile("Hidden losses", fmt.n(rep.headline.hidden_losses.all), "of these, gone but still reported"),
    tile("Only ghosts", fmt.n(all.GHOST_DECLINE + all.GHOST_INCREASE), "look changed, but are not"),
    tile("Right on hidden answers", fmt.p(mq.occupancy_accuracy_model, 0), `simple counting gets ${fmt.p(mq.occupancy_accuracy_naive, 0)}`));
}

/* ------------------------------------------------------------------------------------------------ where to check */
function glBudget(plan0, metrics, openSite) {
  const slider = h("input", { type: "range", min: plan0.min_budget_needed, max: Math.max(60, plan0.budget), value: plan0.budget, step: 1, class: "gl-slider" });
  const val = h("b", { class: "num" }), result = h("div"), bt = metrics.planner_backtest;
  const show = () => { val.textContent = `${slider.value} units`; slider.setAttribute("aria-valuetext", val.textContent); };
  const draw = budget => section(result, async () => {
    const p = budget === plan0.budget ? plan0 : await API.get(`/api/ghost/plan?budget=${budget}`);
    if (!p.feasible) return empty(p.message || "This is too little effort for a plan.");
    return h("div", { class: "stack" },
      h("p", {}, h("b", {}, `Visit these ${p.sites.length} sites`), `: ${GL.REGIONS.map(r => `${p.per_region[r]} in ${GL.region(r)}`).join(", ")}. They settle ${fmt.p(p.share_of_total_value, 0)} of all the doubt.`),
      table([{ label: "Site", key: "site_id", nowrap: true }, { label: "Region", render: r => GL.region(r.region) }, { label: "Effort", key: "cost", num: true },
        { label: "Animals probably lost", render: r => fmt.f(r.expected_losses, 1), num: true }, { label: "Check these first", render: r => r.top_species.join(", ") }], p.sites, r => openSite(r.site_id)));
  });
  let timer = 0;
  slider.addEventListener("input", () => { show(); clearTimeout(timer); timer = setTimeout(() => draw(Number(slider.value)), 180); });
  show(); draw(plan0.budget);
  return [h("p", { class: "muted" }, "Visiting a site takes effort. This plan settles the most doubt for the effort you have."),
    h("label", { class: "gl-effort" }, "Effort you have", slider, val), result,
    fold("How the plan is chosen", () => {
      const c = plan0.curve;
      return [h("p", { class: "muted" }, "A site is worth more when its animals matter more and when our answer there is less certain. ECHOES compares every combination and keeps the best one, with at least two sites in each region."),
        bt ? h("p", { class: "muted" }, `Tested on sites with known answers: the chosen sites held ${fmt.p(bt.optimal.share, 0)} of the wrong or uncertain labels. Random plans with the same effort held ${fmt.p(bt.random_mean.share, 0)}.`) : null,
        plot([
          { type: "scatter", mode: "lines", name: "Best plan", x: c.map(r => r.budget), y: c.map(r => r.optimal), line: { color: "#257de0", width: 2 }, hovertemplate: "Best plan: %{y:.1f}<extra></extra>" },
          { type: "scatter", mode: "lines", name: "Simple rule", x: c.map(r => r.budget), y: c.map(r => r.greedy), line: { color: "#f47230", width: 2, dash: "dot" }, hovertemplate: "Simple rule: %{y:.1f}<extra></extra>" },
        ], { height: 280, xaxis: { title: "effort (units)" }, yaxis: { title: "doubt settled" }, hovermode: "x unified", legend: { orientation: "h", y: 1.16, x: 0 }, margin: { l: 60, r: 10, t: 40, b: 46 }, ariaLabel: "Doubt settled by the plan for each amount of effort" },
        { cols: [{ label: "Effort", key: "b", num: true }, { label: "Best plan", key: "o", num: true }, { label: "Simple rule", key: "g", num: true }], rows: c.map(r => ({ b: r.budget, o: fmt.f(r.optimal, 2), g: fmt.f(r.greedy, 2) })) })];
    })];
}

/* ---------------------------------------------------------------------------------------------- losses by region */
function glRegions(rep) {
  const cards = [...GL.REGIONS].sort((a, b) => rep.regions[a].priority_rank - rep.regions[b].priority_rank).map(r => {
    const d = rep.regions[r], says = GL.WAVES.map(w => d.occupancy_naive[w]), is = GL.WAVES.map(w => d.occupancy_model[w]);
    const line = (name, y, color, dash) => ({ type: "scatter", mode: "lines+markers", name, x: GL.WAVES, y, line: { color, width: 2, dash }, marker: { size: 8, color }, hovertemplate: `${name}: %{y:.0%}<extra></extra>` });
    return h("section", { class: "card" }, h("div", { class: "card-head" }, h("h3", {}, GL.region(r)), d.priority_rank === 1 ? h("span", { class: "chip" }, "Look here first") : null),
      facts([["Recorders say", GL.pts(d.naive_change_w0_w3)], ["Really", GL.pts(d.corrected_change_w0_w3)], ["Real losses", fmt.n(d.genuine_losses_all)], ["Recorder error", fmt.p(d.ghost_index, 0)]]),
      plot([line("Recorders say", says, CHART.quiet, "dot"), line("Our estimate", is, "#257de0")], { height: 250, yaxis: { tickformat: ".0%", range: [0.3, 0.95] }, hovermode: "x unified",
        legend: { orientation: "h", y: 1.2, x: 0 }, margin: { l: 48, r: 10, t: 40, b: 30 }, ariaLabel: `${GL.region(r)}: share of places with animals in each survey` },
      { cols: [{ label: "Survey", key: "w" }, { label: "Recorders say", key: "n", num: true }, { label: "Our estimate", key: "m", num: true }], rows: GL.WAVES.map((w, i) => ({ w, n: fmt.p(says[i], 1), m: fmt.p(is[i], 1) })) }));
  });
  return [h("p", { class: "muted" }, "The share of places with animals, from the first survey (W0) to the last (W3)."), h("div", { class: "grid g3" }, cards),
    h("p", { class: "faint" }, "Recorder error is the part of the change that comes from the recorders, not from the animals.")];
}

/* ------------------------------------------------------------------------------------------ every site and animal */
function glCallsSection(openSite) {
  let known = "", call = "", region = "", rows = null, shown = 15;
  const list = h("div");
  const option = (v, l) => h("option", { value: v }, l);
  const callSelect = h("select", { "aria-label": "Label", onchange: () => { call = callSelect.value; shown = 15; draw(); } }, option("", "All labels"), GL.CALLS.map(c => option(c, GL.LABEL[c])));
  const regionSelect = h("select", { "aria-label": "Region", onchange: () => { region = regionSelect.value; shown = 15; draw(); } }, option("", "All regions"), GL.REGIONS.map(r => option(r, GL.region(r))));
  const site = h("input", { type: "search", placeholder: "Open a site, such as SITE-110", "aria-label": "Open a site", onkeydown: e => { if (e.key === "Enter" && site.value.trim()) openSite(site.value.trim()); } });
  const draw = () => {
    const hit = rows.filter(r => (!known || r.split === known) && (!call || r.call === call) && (!region || r.region === region));
    if (!hit.length) { list.replaceChildren(empty("Nothing has this label here.")); return; }
    list.replaceChildren(h("p", { class: "muted" }, `${fmt.n(hit.length)} answers. Pick one to open the site.`),
      table([{ label: "Site", key: "site_id", nowrap: true }, { label: "Animal", key: "species_id", nowrap: true }, { label: "Label", render: r => glCall(r.call) },
        { label: "Chance it is gone", render: r => GL.chance(r.p_loss), num: true, nowrap: true }, { label: "Why", render: r => h("span", { class: "wrap" }, GL.why(r)) }], hit.slice(0, shown), r => openSite(r.site_id)),
      hit.length > shown ? h("div", { class: "pager" }, `${shown} of ${fmt.n(hit.length)}`, h("button", { class: "btn ghost", type: "button", onclick: () => { shown += 30; draw(); } }, "Show more")) : "");
  };
  section(list, async () => {
    rows = await API.get("/api/ghost/calls");
    rows.sort((a, b) => GL.CALLS.indexOf(a.call) - GL.CALLS.indexOf(b.call) || b.p_loss - a.p_loss);
    setTimeout(draw, 0);
    return loading();
  });
  return [h("dl", { class: "gl-labels" }, GL.CALLS.map(c => h("div", {}, h("dt", {}, glCall(c)), h("dd", {}, GL.HINT[c])))),
    h("div", { class: "filters" }, segment([["", "All sites"], ["BLIND", "Answer not known"], ["CAL", "Answer known"]], known, v => { known = v; shown = 15; draw(); }, "Sites"), callSelect, regionSelect, site), list];
}

/* ------------------------------------------------------------------------------------ why simple counting misleads */
function glAutopsy(rep, rows) {
  const species = [...new Set(rows.map(r => r.species_id))].sort(), guild = Object.fromEntries(rep.species.map(s => [s.species_id, s.guild.replaceAll("_", " ")]));
  const byKey = Object.fromEntries(rows.map(r => [`${r.species_id}|${r.region}`, r])), first = rep.most_misleading_trends[0] || rows[0];
  let sel = `${first.species_id}|${first.region}`;
  const detail = h("div", { "aria-live": "polite" }), cells = new Map();
  const grid = h("div", { class: "gl-grid", role: "group", "aria-label": "Trend of each animal in each region" }, h("span"), GL.REGIONS.map(r => h("span", { class: "gl-gh" }, GL.region(r))),
    species.map(s => [h("span", { class: "gl-gs" }, h("b", {}, s), h("small", {}, guild[s] || "")), GL.REGIONS.map(r => {
      const a = byKey[`${s}|${r}`], b = h("button", { class: `gl-cell ${GL.MISLEADING.includes(a.verdict) ? "mis" : ""}`, type: "button", "aria-label": `${s}, ${GL.region(r)}: ${GL.VERDICT[a.verdict]}`, onclick: () => pick(`${s}|${r}`) }, GL.VERDICT[a.verdict]);
      cells.set(`${s}|${r}`, b);
      return b;
    })]));
  const pick = k => { sel = k; cells.forEach((b, key) => b.setAttribute("aria-pressed", String(key === sel))); detail.replaceChildren(glWaterfall(byKey[sel], guild)); };
  pick(sel);
  return h("div", { class: "stack" }, h("p", { class: "muted" }, `${rows.filter(r => GL.MISLEADING.includes(r.verdict)).length} of ${rows.length} trends mislead (marked yellow). Pick one to see what really happened.`), h("div", { class: "gl-autopsy" }, grid, detail));
}

function glWaterfall(a, guild) {
  const steps = [["real", a.real_part], ["effort", a.effort_part], ["firmware", a.firmware_part], ["conditions", a.conditions_part], ["residual", a.residual]];
  const x = ["Count, W0"], y = [a.naive_w0], base = [0], col = [CHART.quiet], text = [fmt.p(a.naive_w0, 0)];
  let sum = a.naive_w0;
  for (const [k, v] of steps) { x.push(GL.PART[k][0]); base.push(Math.min(sum, sum + v)); y.push(Math.abs(v)); col.push(GL.PART[k][1]); text.push(`${v >= 0 ? "+" : "−"}${Math.abs(100 * v).toFixed(0)}`); sum += v; }
  x.push("Count, W3"); y.push(a.naive_w3); base.push(0); col.push(CHART.quiet); text.push(fmt.p(a.naive_w3, 0));
  const lo = Math.max(0, Math.min(...base) - 0.08), hi = Math.min(1.06, Math.max(...base.map((b, i) => b + y[i])) + 0.1);
  return h("div", { class: "card stack" },
    h("div", { class: "card-head" }, h("h3", {}, `${a.species_id} in ${GL.region(a.region)}`), glVerdict(a.verdict)),
    h("p", { class: "muted" }, `${guild[a.species_id] ? guild[a.species_id][0].toUpperCase() + guild[a.species_id].slice(1) + ". " : ""}The recorders say ${GL.pts(a.naive_change)}, the truth is about ${GL.pts(a.corrected_change)}. ${GL.VERDICT_TEXT[a.verdict]}`),
    plot([{ type: "bar", x, y, base, marker: { color: col, line: { color: CHART.gap, width: 2 } }, text, textposition: "outside", cliponaxis: false, hovertemplate: "%{x}: %{text}<extra></extra>" }],
      { height: 320, yaxis: { tickformat: ".0%", range: [lo, hi], title: "sites with a report" }, showlegend: false, bargap: 0.25, margin: { l: 60, r: 10, t: 16, b: 70 }, ariaLabel: "What changed the count between the first and the last survey" },
      { cols: [{ label: "Step", key: "s" }, { label: "Change", key: "v", num: true }], rows: x.map((s, i) => ({ s, v: text[i] })) }),
    h("p", { class: "faint" }, "The bars count reports. A real change looks smaller there, because an animal that is present is not reported on every visit."));
}

function glTwins(t) {
  const b = t.blind, cal = t.cal_truth_split || {}, rows = [["All", b], ["Sound", t.blind_by_modality.audio], ["Camera", t.blind_by_modality.camera]].filter(r => r[1] && r[1].pairs);
  const bars = (name, key, color) => ({ type: "bar", name, x: rows.map(r => r[0]), y: rows.map(r => r[1][key]), marker: { color, line: { color: CHART.gap, width: 2 } }, text: rows.map(r => fmt.p(r[1][key], 0)), textposition: "outside", cliponaxis: false, hovertemplate: `${name}, %{x}: %{y:.1%}<extra></extra>` });
  return h("div", { class: "stack gl-twins" }, h("h3", {}, "The new recorder software reports more animals"),
    h("p", { class: "muted" }, `We compared ${fmt.n(b.pairs)} pairs of visits: same site, same survey, same animal, but old software against new. The animals are the same, so the extra reports come from the software.`),
    plot([bars("Old software (F1)", "f1_rate", "#257de0"), bars("New software (F2)", "f2_rate", "#f47230")], { barmode: "group", height: 300, yaxis: { tickformat: ".0%", title: "visits with a report", rangemode: "tozero" }, legend: { orientation: "h", y: -0.14, x: 0 }, margin: { l: 60, r: 10, t: 26, b: 60 }, ariaLabel: "Share of visits with a report, old and new software" },
      { cols: [{ label: "Recorder", key: "a" }, { label: "Pairs", key: "n", num: true }, { label: "Old", key: "f1", num: true }, { label: "New", key: "f2", num: true }, { label: "Difference", key: "d", num: true }], rows: rows.map(r => ({ a: r[0], n: fmt.n(r[1].pairs), f1: fmt.p(r[1].f1_rate, 1), f2: fmt.p(r[1].f2_rate, 1), d: GL.pts(r[1].diff, 1) })) }),
    fold("The numbers behind this", () => [
      h("p", { class: "muted" }, `The new software reports ${GL.pts(b.diff, 1)} more often per visit (95% range ${GL.pts(b.ci95[0], 1)} to ${GL.pts(b.ci95[1], 1)}). Our model, trained on other sites, expected ${GL.pts(b.model_expected_diff, 1)} for the same visits.`),
      cal.absent ? table([{ label: "Where the answer is known", key: "k" }, { label: "Old", key: "f1", num: true }, { label: "New", key: "f2", num: true }], [
        { k: "Animal not there, reported anyway", f1: fmt.p(cal.absent.F1, 1), f2: fmt.p(cal.absent.F2, 1) }, { k: "Animal there, and reported", f1: fmt.p(cal.present.F1, 1), f2: fmt.p(cal.present.F2, 1) }]) : null,
      t.south_note ? h("p", { class: "faint" }, t.south_note) : null]));
}

/* --------------------------------------------------------------------------------------- problems found in the data */
function glDoctor(q) {
  const rules = Object.entries(q.fixes_by_rule).sort((a, b) => b[1] - a[1]), im = q.imputation || {};
  return [h("p", { class: "muted" }, `The files needed ${fmt.n(q.total_fixes)} fixes before the model could use them. ${q.checks_passed === q.checks_total ? `All ${q.checks_total}` : `${q.checks_passed} of ${q.checks_total}`} checks passed afterwards.`),
    barH(rules.map(r => GL.RULE[r[0]] || r[0]), rules.map(r => r[1]), { left: 290, labelCol: "Fix", valueCol: "Count", text: rules.map(r => fmt.n(r[1])), color: "#257de0", height: Math.max(200, 38 * rules.length + 40) }),
    h("p", { class: "muted" }, `${fmt.n(im.recorder_off_visits)} visits had the recorder switched off. They never count as "no animal".`),
    fold(`The ${q.checks_total} checks`, h("ul", { class: "gl-checks" }, q.checks.map(c => h("li", { class: c.passed ? "ok" : "bad" }, icon(c.passed ? "check" : "cross", "sm"), h("span", {}, h("span", { class: "visually-hidden" }, c.passed ? "Passed: " : "Failed: "), c.detail)))))];
}

/* ------------------------------------------------------------------------------- how we know, and what it cannot do */
function glHonest(rep, m) {
  const q = rep.model_quality, c = m.calls || {}, all = c.overall || {}, cols = [{ label: "", key: 0 }, { label: "Ghost Lens", key: 1, num: true }, { label: "Simple counting", key: 2, num: true }];
  const labels = GL.CALLS.filter(k => c[k] && c[k].precision != null).map(k => ({ k, n: c[k].count, p: c[k].precision }));
  return [h("p", { class: "muted" }, "We hid the answers of some sites, let Ghost Lens predict them, then compared. We repeated this until every site with a known answer had been hidden once."),
    table(cols, [["Right about whether an animal is there", fmt.p(q.occupancy_accuracy_model, 1), fmt.p(q.occupancy_accuracy_naive, 1)], ["When it says lost, it is right", fmt.p(q.loss_precision_model, 0), fmt.p(q.loss_precision_naive, 0)],
      ["Real losses it finds", fmt.p(q.loss_recall_model, 0), fmt.p(q.loss_recall_naive, 0)], ["Trends pointing the wrong way, out of 30", fmt.n(q.trends_opposite_model), fmt.n(q.trends_opposite_naive)]]),
    h("div", { class: "grid g2 gl-honest" },
      h("div", {}, h("h3", {}, "How often each label is right"), table([{ label: "Label", render: r => glCall(r.k) }, { label: "Given", key: "n", num: true }, { label: "Right", render: r => fmt.p(r.p, 0), num: true }], labels)),
      h("div", {}, h("h3", {}, "What it cannot do yet"), h("ul", { class: "narration" },
        all.true_losses_total ? h("li", {}, `It missed ${all.true_losses_total - all.true_losses_caught} of ${all.true_losses_total} real losses in this test. Most of them were marked Uncertain.`) : null,
        c.GENUINE_GAIN ? h("li", {}, `New arrivals are harder: "Real gain" is right ${fmt.p(c.GENUINE_GAIN.precision, 0)} of the time.`) : null,
        h("li", {}, "The sites without known answers cannot be checked here."), h("li", {}, "It knows only the 10 coded animals of this survey.")))),
    fold("More measures and notes", () => [table(cols, [["Brier score, lower is better", fmt.f(q.brier_model, 3), fmt.f(q.brier_naive, 3)], ["Error in the share of places with animals", fmt.p(q.region_wave_mae_model, 1), fmt.p(q.region_wave_mae_naive, 1)],
      ["Error in the trends, W0 to W3", GL.pts(q.trend_mae_model, 1).replace("+", ""), GL.pts(q.trend_mae_naive, 1).replace("+", "")]]), h("p", { class: "faint" }, `Method: ${m.method}.`), h("ul", { class: "narration faint" }, (q.known_weaknesses || []).map(w => h("li", {}, w)))])];
}

/* --------------------------------------------------------------------------------------------- one site, in a dialog */
function glDrawer() {
  const dlg = h("dialog", { class: "gl-drawer", "aria-label": "Site details" });
  dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });
  const open = async id => {
    const body = h("div");
    dlg.replaceChildren(h("div", { class: "row between" }, h("h2", {}, id.toUpperCase()), h("button", { class: "btn ghost small", type: "button", onclick: () => dlg.close() }, "Close")), body);
    if (!dlg.open) dlg.showModal();
    await section(body, async () => {
      const s = await API.get(`/api/ghost/site/${encodeURIComponent(id)}`), cal = s.split === "CAL", detail = h("div");
      const truth = r => !r.held_out ? "—" : r.held_out.true_loss ? "Really gone" : r.held_out.true_gain ? "Really arrived" : "No loss or gain";
      const pick = sp => detail.replaceChildren(glSpecies(sp));
      pick(s.species.find(x => x.call === "GENUINE_LOSS") || s.species[0]);
      return h("div", { class: "stack" },
        h("p", { class: "muted" }, `${GL.region(s.region)} region, ${fmt.n(s.elevation_m)} m high. ${cal ? "The true answer is known here." : "The true answer is not known here."}${s.in_plan ? " This site is in the visit plan." : ""}`),
        table([{ label: "Animal", key: "species_id", nowrap: true }, { label: "Label", render: r => glCall(r.call) }, { label: "Chance it is gone", render: r => GL.chance(r.p_loss), num: true, nowrap: true },
          { label: "Range", render: r => `${fmt.p(r.p_loss_lo, 0)} to ${fmt.p(r.p_loss_hi, 0)}`, nowrap: true }, ...(cal ? [{ label: "Chance in the test", render: r => r.held_out ? fmt.p(r.held_out.p_loss, 0) : "—", num: true }, { label: "True answer", render: truth }] : []),
          { label: "Why", render: r => h("span", { class: "wrap" }, GL.why(r)) }], s.species, pick),
        cal ? h("p", { class: "faint" }, "The labels here come from a model that has seen this site's answer. \"Chance in the test\" comes from one that has not, so compare that one with the true answer.") : null, detail);
    });
  };
  return { el: dlg, open };
}

function glSpecies(sp) {
  const w = sp.waves, codes = Array.from({ length: 16 }, (_, i) => i.toString(2).padStart(4, "0"));
  const kind = l => (l[0] === "1" || l[1] === "1") && l.endsWith("00") ? "GENUINE_LOSS" : l.startsWith("00") && l !== "0000" ? "GENUINE_GAIN" : "STABLE";
  return h("div", { class: "card stack" }, h("div", { class: "card-head" }, h("h3", {}, `${sp.species_id} here`), glCall(sp.call)), h("p", { class: "muted" }, GL.plain(sp.reason)),
    plot([
      { type: "scatter", mode: "lines", x: w.map(r => r.wave), y: w.map(r => r.p_hi), line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { type: "scatter", mode: "lines", x: w.map(r => r.wave), y: w.map(r => r.p_lo), fill: "tonexty", fillcolor: "rgba(37,125,224,.16)", line: { width: 0 }, name: "90% range", hoverinfo: "skip" },
      { type: "scatter", mode: "lines+markers", name: "Chance it is there", x: w.map(r => r.wave), y: w.map(r => r.p_occ), line: { color: "#257de0", width: 2 }, marker: { size: 8 }, hovertemplate: "%{x}: %{y:.0%}<extra></extra>" },
      { type: "scatter", mode: "markers", name: "Reported at least once", x: w.map(r => r.wave), y: w.map(r => r.naive_detected ? 1.05 : null), marker: { symbol: "triangle-down", size: 11, color: CHART.text }, text: w.map(r => `${r.usable_visits} visits, ${r.off_visits} switched off, ${r.f2_visits} on new software`), hovertemplate: "%{x}: %{text}<extra></extra>" },
    ], { height: 280, yaxis: { tickformat: ".0%", range: [-0.05, 1.14], title: "chance it is there" }, legend: { orientation: "h", y: -0.16 }, margin: { l: 60, r: 10, t: 8, b: 60 }, ariaLabel: `Chance that ${sp.species_id} is there in each survey` },
    { cols: [{ label: "Survey", key: "wave" }, { label: "Chance it is there", key: "p", num: true }, { label: "Range", key: "b" }, { label: "Reported", key: "d" }, { label: "Visits", key: "u", num: true }, { label: "Switched off", key: "o", num: true }, { label: "New software", key: "f", num: true }],
      rows: w.map(r => ({ wave: r.wave, p: fmt.p(r.p_occ, 0), b: `${fmt.p(r.p_lo, 0)} to ${fmt.p(r.p_hi, 0)}`, d: r.naive_detected ? "Yes" : "No", u: r.usable_visits, o: r.off_visits, f: r.f2_visits })) }),
    fold("All 16 possible histories", () => plot([{ type: "bar", x: codes, y: sp.stories, marker: { color: codes.map(l => kind(l) === "STABLE" ? CHART.quiet : GL.COLOR[kind(l)]), line: { color: CHART.gap, width: 2 } }, hovertemplate: "%{x}: %{y:.1%}<extra></extra>" }],
      { height: 260, yaxis: { tickformat: ".0%", title: "chance" }, xaxis: { title: "there (1) or not (0) in W0, W1, W2 and W3", type: "category" }, margin: { l: 56, r: 10, t: 8, b: 66 }, showlegend: false, ariaLabel: "Chance of each of the 16 possible histories" },
      { cols: [{ label: "History", key: "s" }, { label: "Chance", key: "p", num: true }], rows: codes.map((s, i) => ({ s, p: fmt.p(sp.stories[i], 1) })) })));
}
