/* Trends and ecological links: a section under the map. Data: /api/trends, written by
   `build-trends` (iNaturalist yearly / monthly record counts, corrected for recording effort, plus the ecology models). */
"use strict";

const T_MONTHS = [...Array(12)].map((_, i) => new Date(2000, i, 1).toLocaleString(undefined, { month: "short" }));
const T_CLASS = { Aves: "bird", Mammalia: "mammal", Amphibia: "amphibian", Reptilia: "reptile" };
const T_POS = DIVERGING[2][1], T_NEG = DIVERGING[0][1];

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
      y: [...used.map(r => r.hi), ...used.map(r => r.lo).reverse()], fill: "toself", fillcolor: "rgba(37,125,224,0.14)",
      line: { width: 0 }, hoverinfo: "skip", showlegend: false },
    { type: "scatter", mode: "lines+markers", name: "Share of records", x: used.map(r => r.year), y: used.map(r => r.rate),
      line: { color: SERIES[0], width: 2 }, marker: { size: 8, color: SERIES[0], line: { color: CHART.gap, width: 2 } }, customdata: cd(used), hovertemplate: hov },
  ];
  if (other.length) traces.push({ type: "scatter", mode: "markers", name: "Not used: too few records", x: other.map(r => r.year),
    y: other.map(r => r.rate), marker: { size: 8, color: "rgba(0,0,0,0)", line: { color: CHART.quiet, width: 1.5 } }, customdata: cd(other), hovertemplate: hov });
  const t = s.trend || {};
  if (t.tested && (t.direction === "rising" || t.direction === "falling") && used.length) {
    const b = tMedian(used.map(r => r.rate - t.slope_per_year * r.year));
    const x0 = used[0].year, x1 = used[used.length - 1].year;
    traces.push({ type: "scatter", mode: "lines", name: "Trend", x: [x0, x1], y: [b + t.slope_per_year * x0, b + t.slope_per_year * x1],
      line: { color: CHART.ink, width: 2, dash: "dash" }, hoverinfo: "skip" });
  }
  return plot(traces, { height: 300, showlegend: traces.length > 2, xaxis: { dtick: innerWidth < 700 ? 5 : 2, tick0: 2010 },
    yaxis: { title: `share of ${cw} records`, tickformat: ".1%", rangemode: "tozero" }, ariaLabel: `Share of records by year for ${tName(s)}` },
  { cols: [{ label: "Year", key: "y" }, { label: "Records", key: "n", num: true }, { label: `All ${cw} records`, key: "e", num: true },
    { label: "Share", key: "r", num: true }, { label: "Likely range (95%)", key: "ci" }, { label: "Used", key: "u" }],
    rows: yrs.map(r => ({ y: r.year, n: fmt.n(r.n), e: fmt.n(r.effort), r: fmt.p(r.rate, 2), ci: `${fmt.p(r.lo, 2)} to ${fmt.p(r.hi, 2)}`, u: r.usable ? "yes" : "no" })) });
}

function tSeasonChart(s) {
  const cw = T_CLASS[s.klass] || "class";
  const m = s.monthly;
  const tr = [{ type: "bar", x: T_MONTHS, y: m.map(r => r.rate), marker: { color: SERIES[0] },
    error_y: { type: "data", symmetric: false, array: m.map(r => r.hi == null ? 0 : r.hi - r.rate), arrayminus: m.map(r => r.lo == null ? 0 : r.rate - r.lo),
      color: CHART.quiet, thickness: 1, width: 3 },
    customdata: m.map(r => [r.n, r.effort]), hovertemplate: `%{x}: %{y:.2%} of ${cw} records (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>` }];
  return plot(tr, { height: 260, showlegend: false, yaxis: { title: `share of ${cw} records`, tickformat: ".1%", rangemode: "tozero" },
    ariaLabel: `Share of records by month for ${tName(s)}` },
  { cols: [{ label: "Month", key: "m" }, { label: "Records (all years)", key: "n", num: true }, { label: "Share", key: "r", num: true }],
    rows: m.map((r, i) => ({ m: T_MONTHS[i], n: fmt.n(r.n), r: fmt.p(r.rate, 2) })) });
}

function tCorrChart(eco, labels, feats) {
  const vals = feats.map(f => eco.correlations[f]);
  const tr = [{ type: "bar", orientation: "h", y: labels, x: vals, marker: { color: vals.map(v => (v || 0) >= 0 ? T_POS : T_NEG) },
    text: vals.map(v => fmt.f(v, 2)), textposition: "outside", cliponaxis: false,
    hovertemplate: "%{y}: %{x:.2f}<extra></extra>" }];
  return plot(tr, { height: 26 * labels.length + 60, margin: { l: 190, r: 46, t: 6, b: 34 }, showlegend: false,
    xaxis: { range: [-1.15, 1.15], title: "worse | better", zeroline: true }, yaxis: { autorange: "reversed" },
    ariaLabel: "How the fit changes with each condition" },
  { cols: [{ label: "Condition", key: "a" }, { label: "Correlation", key: "b", num: true }], rows: labels.map((a, i) => ({ a, b: fmt.f(vals[i], 2) })) });
}

function tHeatmap(rep, bySp) {
  const eco = rep.ecology;
  const rows = rep.species.filter(s => s.ecology).sort((a, b) => (a.klass || "").localeCompare(b.klass || "") || (a.common || a.name).localeCompare(b.common || b.name));
  const z = rows.map(s => eco.features.map(f => s.ecology.correlations[f]));
  return plot([{ type: "heatmap", z, x: eco.feature_labels, y: rows.map(s => s.common || s.name), colorscale: DIVERGING, zmin: -1, zmax: 1, zmid: 0,
    hovertemplate: "%{y}<br>%{x}: %{z:.2f}<extra></extra>", xgap: 2, ygap: 2, colorbar: { thickness: 10, outlinewidth: 0, tickfont: { color: CHART.quiet } } }],
  { height: Math.max(400, 15 * rows.length + 120), margin: { l: 200, r: 20, t: 10, b: 120 }, xaxis: { tickangle: -35 }, yaxis: { autorange: "reversed", tickfont: { size: 10 } },
    ariaLabel: "How the fit of every animal changes with each condition" },
  { cols: [{ label: "Animal", key: "s" }, ...eco.feature_labels.map((l, i) => ({ label: l, key: "c" + i, num: true }))],
    rows: rows.map((s, j) => Object.assign({ s: tName(s) }, ...z[j].map((v, i) => ({ ["c" + i]: fmt.f(v, 2) })))) });
}

async function renderTrends(root, arg) {
  let rep;
  try { rep = await API.get("/api/trends"); } catch (e) { root.append(errorBox(e)); return; }
  const bySp = Object.fromEntries(rep.species.map(s => [String(s.taxon_id), s])), S = rep.summary, eco = rep.ecology, co = rep.cooccurrence, m = rep.method;
  const name = s => s ? s.common || s.name : "—";
  root.append(h("p", { class: "muted" }, "How often people record each animal in the Western Ghats. Use it to choose what to survey: it does not count animals."),
    h("p", {}, `${S.rising || S.falling ? `Of ${fmt.n(rep.species.length)} animals, ${fmt.n(S.rising)} are clearly recorded more often than before and ${fmt.n(S.falling)} clearly less often.` : `None of the ${fmt.n(rep.species.length)} animals is clearly recorded more or less often than before.`} ${fmt.n(S["too few records"])} have too few records to tell.`));

  const ranked = [...rep.species].sort((a, b) => (a.trend.q ?? 2) - (b.trend.q ?? 2) || b.records_total - a.records_total);
  const sel = h("select", {}, [...rep.species].sort((a, b) => name(a).localeCompare(name(b))).map(s => h("option", { value: s.taxon_id }, name(s))));
  sel.value = arg && bySp[arg] ? arg : String(ranked[0].taxon_id);
  const detail = h("div");
  root.append(h("div", { class: "filters" }, h("label", {}, "Animal ", sel)), detail);

  const pick = r => { sel.value = String(r.taxon_id); show(); sel.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" }); };
  const change = t => `${t.pct_of_mean_per_year > 0 ? "+" : ""}${fmt.n(t.pct_of_mean_per_year, 1)}%`;
  root.append(h("div", { class: "folds" },
    fold("Animals worth a closer look", () => {
      const sure = rep.species.filter(s => ["rising", "falling"].includes(s.trend.direction)), list = (sure.length ? sure : rep.species.filter(s => s.trend.leaning))
        .sort((a, b) => (b.trend.pct_of_mean_per_year || 0) - (a.trend.pct_of_mean_per_year || 0));
      return h("div", {}, h("p", { class: "muted" }, sure.length ? "These changes are clear, even after testing every animal." : "These lean one way, but it could still be chance."),
        list.length ? table([{ label: "Animal", render: name }, { label: "Recorded", render: r => r.trend.pct_of_mean_per_year > 0 ? "More often" : "Less often" },
          { label: "Change a year", num: true, render: r => change(r.trend) }, { label: "Years", render: r => `${r.trend.first} to ${r.trend.last}`, nowrap: true }], list, pick) : empty("None at the moment."));
    }),
    fold("Animals often recorded together", () => h("div", {}, h("p", { class: "muted" }, "Recorded in the same places more often than chance. This does not mean they need each other."),
      co.top_pairs.length ? table([{ label: "Animal", render: r => name(bySp[String(r.a)]) }, { label: "And", render: r => name(bySp[String(r.b)]) }, { label: "Shared places", num: true, render: r => fmt.n(r.shared_cells) },
        { label: "Times more than chance", num: true, render: r => fmt.n(r.lift, 1) }], co.top_pairs.slice(0, 12)) : empty("No pair is recorded together more than chance."))),
    eco.available ? fold("Every animal and its habitat", () => h("div", {}, h("p", { class: "muted" }, "Blue: the place suits the animal better when this is higher. Red: worse."), tHeatmap(rep, bySp))) : null,
    fold("How this is worked out", () => h("div", {}, h("p", {}, m.caveat),
      facts([["Area", rep.region], ["Records", rep.source], ["How often", m.rate], ["Uncertainty", m.interval], ["Change over the years", m.trend], ["Left out", `${m.partial_year_excluded} is shown, but not used for the change`],
        ["Habitat", eco.available ? `Model ${eco.version}, over ${fmt.n(eco.background_points)} real recording places. A bar shows how strongly the fit follows each condition (Spearman correlation).` : "No habitat model"],
        ["Recorded together", `Same ${co.cell_degrees}° square (about 11 km), compared with chance (${co.null_model || "independence"}), Poisson test with Benjamini-Hochberg q < 0.05: ${fmt.n(co.pairs_significant)} of ${fmt.n(co.pairs_tested)} pairs`],
        ["Made", fmt.when(rep.built)]])))));

  function show() {
    const s = bySp[sel.value], t = s.trend, e = s.ecology, months = s.peak_months.map(i => T_MONTHS[i - 1]);
    const says = !t.tested ? `Too few years of records to see a change (${fmt.n(s.records_total)} records).`
      : ["rising", "falling"].includes(t.direction) ? `Recorded ${t.direction === "rising" ? "more" : "less"} often: about ${change(t)} a year, ${t.first} to ${t.last}.`
      : `No clear change from ${t.first} to ${t.last}${t.leaning ? `, though it leans ${t.leaning}` : ""}.`;
    const together = (s.together || []).filter(x => bySp[String(x.taxon_id)]);
    detail.replaceChildren(h("p", { style: { marginBottom: "22px" } }, h("b", {}, says), months.length ? ` Most records are from ${months.join(", ")}.` : ""),
      h("div", { class: "grid g2" }, card("By year", tRateChart(s)), card("By month", tSeasonChart(s))),
      h("div", { class: "folds" },
        e ? fold("Why it lives where it does", () => h("div", { class: "stack" }, e.elevation ? h("p", {}, `Usually found between ${fmt.n(e.elevation.p2_5)} m and ${fmt.n(e.elevation.p97_5)} m.`) : null,
          h("div", { class: "grid g2" }, card("What matters most", barH(e.drivers.map(d => d.label), e.drivers.map(d => d.share), { pct: true, left: 190, labelCol: "Condition", valueCol: "Share" })),
            card("Better or worse when higher", tCorrChart(e, eco.feature_labels, eco.features))))) : h("p", { class: "muted" }, "There is no habitat model for this animal yet."),
        together.length ? fold("Often recorded in the same places", () => table([{ label: "Animal", render: r => name(bySp[String(r.taxon_id)]) }, { label: "Shared places", num: true, render: r => fmt.n(r.shared_cells) },
          { label: "Times more than chance", num: true, render: r => fmt.n(r.lift, 1) }], together, pick)) : null));
  }
  sel.onchange = show;
  show();
}
