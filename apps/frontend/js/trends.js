/* Biodiversity trends and ecological links: a section of the Ecological map page. Data: /api/trends, written by
   `build-trends` (iNaturalist yearly / monthly record counts, corrected for recording effort, plus the ecology models). */
"use strict";

const T_MONTHS = [...Array(12)].map((_, i) => new Date(2000, i, 1).toLocaleString(undefined, { month: "short" }));
const T_DIR = { rising: "Rising", falling: "Falling", "no clear change": "No clear change", "too few records": "Too few records" };
const T_CLASS = { Aves: "bird", Mammalia: "mammal", Amphibia: "amphibian", Reptilia: "reptile" };
const T_POS = "#338ced", T_NEG = "#eb6263";  // diverging poles from charts.js

function tName(s) { return s ? (s.common ? `${s.common} (${s.name})` : s.name) : "—"; }
function tMedian(a) { const b = [...a].sort((x, y) => x - y); const m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; }

function tRateChart(s) {
  const cw = T_CLASS[s.klass] || "class";
  const yrs = s.yearly.filter(r => r.effort > 0 && r.year >= 2010);
  const used = yrs.filter(r => r.usable), other = yrs.filter(r => !r.usable);
  const hov = `%{x}: %{y:.2%} of ${cw} records<br>%{customdata[0]:,} of %{customdata[1]:,} (95%: %{customdata[2]:.2%} to %{customdata[3]:.2%})<extra></extra>`;
  const cd = rs => rs.map(r => [r.n, r.effort, r.lo, r.hi]);
  const traces = [
    { type: "scatter", mode: "lines", x: [...used.map(r => r.year), ...used.map(r => r.year).reverse()],
      y: [...used.map(r => r.hi), ...used.map(r => r.lo).reverse()], fill: "toself", fillcolor: "rgba(51,140,237,0.16)",
      line: { width: 0 }, hoverinfo: "skip", showlegend: false },
    { type: "scatter", mode: "lines+markers", name: "Reporting rate (years used)", x: used.map(r => r.year), y: used.map(r => r.rate),
      line: { color: SERIES[0], width: 2 }, marker: { size: 8, color: SERIES[0], line: { color: "#171c19", width: 2 } }, customdata: cd(used), hovertemplate: hov },
  ];
  if (other.length) traces.push({ type: "scatter", mode: "markers", name: "Not used (partial year or too few records)", x: other.map(r => r.year),
    y: other.map(r => r.rate), marker: { size: 8, color: "rgba(0,0,0,0)", line: { color: "#a7b0aa", width: 1.5 } }, customdata: cd(other), hovertemplate: hov });
  const t = s.trend || {};
  if (t.tested && (t.direction === "rising" || t.direction === "falling") && used.length) {
    const b = tMedian(used.map(r => r.rate - t.slope_per_year * r.year));
    const x0 = used[0].year, x1 = used[used.length - 1].year;
    traces.push({ type: "scatter", mode: "lines", name: "Trend (Theil-Sen)", x: [x0, x1], y: [b + t.slope_per_year * x0, b + t.slope_per_year * x1],
      line: { color: "#efefef", width: 2, dash: "dash" }, hoverinfo: "skip" });
  }
  return plot(traces, { height: 300, showlegend: traces.length > 2, xaxis: { dtick: 2 },
    yaxis: { title: `share of ${cw} records`, tickformat: ".1%", rangemode: "tozero" }, ariaLabel: `Reporting rate by year for ${tName(s)}` },
  { cols: [{ label: "Year", key: "y" }, { label: "Records", key: "n", num: true }, { label: `All ${cw} records`, key: "e", num: true },
    { label: "Reporting rate", key: "r", num: true }, { label: "95% interval", key: "ci" }, { label: "Used", key: "u" }],
    rows: yrs.map(r => ({ y: r.year, n: fmt.n(r.n), e: fmt.n(r.effort), r: fmt.p(r.rate, 2), ci: `${fmt.p(r.lo, 2)} to ${fmt.p(r.hi, 2)}`, u: r.usable ? "yes" : "no" })) });
}

function tSeasonChart(s) {
  const cw = T_CLASS[s.klass] || "class";
  const m = s.monthly;
  const tr = [{ type: "bar", x: T_MONTHS, y: m.map(r => r.rate), marker: { color: SERIES[0] },
    error_y: { type: "data", symmetric: false, array: m.map(r => r.hi == null ? 0 : r.hi - r.rate), arrayminus: m.map(r => r.lo == null ? 0 : r.rate - r.lo),
      color: "#a7b0aa", thickness: 1, width: 3 },
    customdata: m.map(r => [r.n, r.effort]), hovertemplate: `%{x}: %{y:.2%} of ${cw} records (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>` }];
  return plot(tr, { height: 260, showlegend: false, yaxis: { title: `share of ${cw} records`, tickformat: ".1%", rangemode: "tozero" },
    ariaLabel: `Reporting rate by month for ${tName(s)}` },
  { cols: [{ label: "Month", key: "m" }, { label: "Records (all years)", key: "n", num: true }, { label: "Reporting rate", key: "r", num: true }],
    rows: m.map((r, i) => ({ m: T_MONTHS[i], n: fmt.n(r.n), r: fmt.p(r.rate, 2) })) });
}

function tCorrChart(eco, labels, feats) {
  const vals = feats.map(f => eco.correlations[f]);
  const tr = [{ type: "bar", orientation: "h", y: labels, x: vals, marker: { color: vals.map(v => (v || 0) >= 0 ? T_POS : T_NEG) },
    text: vals.map(v => fmt.f(v, 2)), textposition: "outside", cliponaxis: false,
    hovertemplate: "%{y}: Spearman %{x:.2f}<extra></extra>" }];
  return plot(tr, { height: 26 * labels.length + 60, margin: { l: 190, r: 46, t: 6, b: 34 }, showlegend: false,
    xaxis: { range: [-1.15, 1.15], title: "habitat suitability falls  ←  →  rises", zeroline: true }, yaxis: { autorange: "reversed" },
    ariaLabel: "Correlation of habitat suitability with each variable" },
  { cols: [{ label: "Variable", key: "a" }, { label: "Spearman correlation", key: "b", num: true }], rows: labels.map((a, i) => ({ a, b: fmt.f(vals[i], 2) })) });
}

function tHeatmap(rep, bySp) {
  const eco = rep.ecology;
  const rows = rep.species.filter(s => s.ecology).sort((a, b) => (a.klass || "").localeCompare(b.klass || "") || (a.common || a.name).localeCompare(b.common || b.name));
  const z = rows.map(s => eco.features.map(f => s.ecology.correlations[f]));
  return plot([{ type: "heatmap", z, x: eco.feature_labels, y: rows.map(s => s.common || s.name), colorscale: DIVERGING, zmin: -1, zmax: 1, zmid: 0,
    hovertemplate: "%{y}<br>%{x}: Spearman %{z:.2f}<extra></extra>", xgap: 2, ygap: 2, colorbar: { thickness: 10, outlinewidth: 0, tickfont: { color: "#a7b0aa" } } }],
  { height: Math.max(400, 15 * rows.length + 120), margin: { l: 200, r: 20, t: 10, b: 120 }, xaxis: { tickangle: -35 }, yaxis: { autorange: "reversed", tickfont: { size: 10 } },
    ariaLabel: "Habitat suitability correlations, all species" },
  { cols: [{ label: "Species", key: "s" }, ...eco.feature_labels.map((l, i) => ({ label: l, key: "c" + i, num: true }))],
    rows: rows.map((s, j) => Object.assign({ s: tName(s) }, ...z[j].map((v, i) => ({ ["c" + i]: fmt.f(v, 2) })))) });
}

async function renderTrends(root, arg) {
  root.append(h("h2", { style: { marginTop: "26px", fontSize: "18px" } }, "Trends and ecological links"),
    h("p", { class: "lede" }, "How often each species turns up in Western Ghats iNaturalist records, corrected for the growing number of people " +
      "recording, and what the trained habitat models say shapes where it lives. These are leads for proper surveys, not population counts."));
  const box = h("div"); root.append(box);
  let rep;
  try { rep = await API.get("/api/trends"); } catch (e) { box.append(errorBox(e)); return; }
  const bySp = Object.fromEntries(rep.species.map(s => [String(s.taxon_id), s]));
  const S = rep.summary;
  box.append(h("div", { class: "grid g4", style: { marginBottom: "14px" } },
    tile("Species analysed", fmt.n(rep.species.length), "recognised by the photo or sound model"),
    tile("Rising", fmt.n(S.rising), "reporting rate up, q < 0.05", T_POS),
    tile("Falling", fmt.n(S.falling), "reporting rate down, q < 0.05", T_NEG),
    tile("No clear change", fmt.n(S["no clear change"]), `${fmt.n(S.leaning_not_significant || 0)} lean up or down before correcting for ${fmt.n(rep.species.length - S["too few records"])} tests; ${fmt.n(S["too few records"])} too few records`)));

  const ranked = [...rep.species].sort((a, b) => (a.trend.q ?? 2) - (b.trend.q ?? 2) || b.records_total - a.records_total);
  const sel = h("select", { "aria-label": "species for trends" },
    [...rep.species].sort((a, b) => (a.common || a.name).localeCompare(b.common || b.name)).map(s =>
      h("option", { value: s.taxon_id }, `${s.common || s.name} · ${T_DIR[s.trend.direction] || ""}`)));
  sel.value = arg && bySp[arg] ? arg : String(ranked[0].taxon_id);
  const head = h("div", { class: "row", style: { marginBottom: "10px" } }, h("label", { class: "muted" }, "Species "), sel);
  const detail = h("div");
  box.append(head, detail);

  const sigMoving = rep.species.filter(s => s.trend.direction === "rising" || s.trend.direction === "falling");
  const moving = (sigMoving.length ? sigMoving : rep.species.filter(s => s.trend.leaning))
    .sort((a, b) => (b.trend.pct_of_mean_per_year || 0) - (a.trend.pct_of_mean_per_year || 0));
  const lists = h("div", { class: "grid g2", style: { marginTop: "14px" } },
    card(sigMoving.length ? "Rising and falling species" : "Worth a closer look (not significant)", moving.length ? table([
      { label: "Species", key: "s", render: r => tName(r) }, { label: "Trend", key: "d", render: r => r.trend.leaning ? `leans ${r.trend.leaning}` : T_DIR[r.trend.direction] },
      { label: "Change per year", key: "c", num: true, render: r => `${r.trend.pct_of_mean_per_year > 0 ? "+" : ""}${fmt.n(r.trend.pct_of_mean_per_year, 1)}%` },
      { label: "Years", key: "y", num: true, render: r => `${r.trend.first}–${r.trend.last}` }, { label: "p", key: "p", num: true, render: r => fmt.f(r.trend.p, 3) },
      { label: "q", key: "q", num: true, render: r => fmt.f(r.trend.q, 3) }],
    moving, r => { sel.value = String(r.taxon_id); show(); detail.scrollIntoView({ behavior: "smooth", block: "start" }); })
      : empty("No species passes the trend test after correcting for testing many species at once."),
    h("span", { class: "faint" }, sigMoving.length ? "change per year as % of the species' average rate"
      : "p < 0.05 for one species, but q ≥ 0.05 after correcting for testing every species: leads for a survey, not findings")),
    card("Found together most often", rep.cooccurrence.top_pairs.length ? table([
      { label: "Species A", key: "a", render: r => tName(bySp[String(r.a)]) }, { label: "Species B", key: "b", render: r => tName(bySp[String(r.b)]) },
      { label: "Shared cells", key: "n", num: true, render: r => fmt.n(r.shared_cells) }, { label: "× chance", key: "l", num: true, render: r => fmt.n(r.lift, 1) }],
    rep.cooccurrence.top_pairs.slice(0, 12)) : empty("No pair is recorded together more than chance."),
    h("span", { class: "faint" }, `${fmt.n(rep.cooccurrence.pairs_significant)} of ${fmt.n(rep.cooccurrence.pairs_tested)} pairs, q < 0.05`)));
  box.append(lists);

  const heatBox = h("div");
  const heatDetails = h("details", { class: "card", style: { marginTop: "14px" } }, h("summary", {}, "All species: how habitat suitability follows each variable"), heatBox);
  heatDetails.addEventListener("toggle", () => { if (heatDetails.open && !heatBox.childElementCount && rep.ecology.available) heatBox.append(tHeatmap(rep, bySp)); });
  const m = rep.method;
  box.append(heatDetails, h("details", { class: "card", style: { marginTop: "14px" } }, h("summary", {}, "Method and caveats"),
    kv({ Region: rep.region, Source: rep.source, "Reporting rate": m.rate, Uncertainty: m.interval, Trend: m.trend,
      "Partial year": `${m.partial_year_excluded} is shown but not used for the trend`,
      "Habitat links": rep.ecology.available ? `ecology model ${rep.ecology.version}: share of model gain per variable, and Spearman correlation between predicted suitability and each variable over ${fmt.n(rep.ecology.background_points)} real recording locations` : "ecology model not available",
      "Found together": `records in the same ${rep.cooccurrence.cell_degrees}° cells (about 11 km) more often than an effort-aware chance model predicts (${rep.cooccurrence.null_model || "independence"}); one-sided Poisson test, Benjamini-Hochberg q < 0.05. A plain independence test would call ${fmt.n(rep.cooccurrence.pairs_above_naive_independence)} of ${fmt.n(rep.cooccurrence.pairs_tested)} pairs "together" because recording is concentrated in hotspots. Shows where people record species together, not that they interact.`,
      Built: fmt.dt(rep.built) }),
    h("div", { class: "note warn", style: { marginTop: "10px" } }, m.caveat)));

  function show() {
    const s = bySp[sel.value];
    const t = s.trend, eco = s.ecology;
    const verdict = t.tested ? `${T_DIR[t.direction]}${t.leaning ? ` (leans ${t.leaning}, not significant after correction)` : ""}: ${t.pct_of_mean_per_year > 0 ? "+" : ""}${fmt.n(t.pct_of_mean_per_year, 1)}% of its average rate per year, ${t.first}–${t.last} (Kendall p ${fmt.f(t.p, 3)}, q ${fmt.f(t.q, 3)})`
      : `Not tested: fewer than 8 usable years of records (${fmt.n(s.records_total)} records in all)`;
    const parts = [
      h("div", { class: `note${t.direction === "falling" ? " warn" : ""}`, style: { marginBottom: "12px" } }, h("b", {}, tName(s)), ` · ${verdict}`,
        s.peak_months.length ? ` · recorded most in ${s.peak_months.map(i => T_MONTHS[i - 1]).join(", ")}` : ""),
      h("div", { class: "grid g2" }, card("Reporting rate by year", tRateChart(s)), card("Season", tSeasonChart(s),
        h("span", { class: "faint" }, "all years together"))),
    ];
    if (eco) {
      const feats = rep.ecology.features, labels = rep.ecology.feature_labels;
      parts.push(h("div", { class: "grid g2", style: { marginTop: "14px" } },
        card("What shapes its range", barH(eco.drivers.map(d => d.label), eco.drivers.map(d => d.share), { pct: true, left: 190, labelCol: "Variable", valueCol: "Share of model gain" }),
          h("span", { class: "faint" }, `habitat model, spatial-block AUC ${fmt.f(eco.spatial_block_auc, 2)}`)),
        card("Habitat links", tCorrChart(eco, labels, feats),
          h("span", { class: "faint" }, eco.elevation ? `typically ${fmt.n(eco.elevation.p2_5)}–${fmt.n(eco.elevation.p97_5)} m (median ${fmt.n(eco.elevation.p50)} m)` : ""))));
    } else {
      parts.push(h("div", { class: "note", style: { marginTop: "14px" } }, "No habitat model for this species yet (it was added to the photo model after the habitat models were trained), so only its record trends are shown."));
    }
    const tog = (s.together || []).filter(x => bySp[String(x.taxon_id)]);
    parts.push(card("Often recorded in the same places", tog.length ? table([
      { label: "Species", key: "s", render: r => tName(bySp[String(r.taxon_id)]) }, { label: "Shared cells", key: "n", num: true, render: r => fmt.n(r.shared_cells) },
      { label: "× chance", key: "l", num: true, render: r => fmt.n(r.lift, 1) }, { label: "q", key: "q", num: true, render: r => fmt.f(r.q, 3) }], tog)
      : empty(eco ? "No species is recorded with it more often than chance." : "No occurrence records for this species in the habitat data."), null));
    parts[parts.length - 1].style.marginTop = "14px";
    detail.replaceChildren(...parts);
  }
  sel.onchange = show;
  show();
}
