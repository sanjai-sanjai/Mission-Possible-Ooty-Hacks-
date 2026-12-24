/* Plotly wrappers with one consistent, validated look: hairline grid, thin marks, hover by default, one y-axis per
   chart, categorical hues in fixed order, and a table behind every chart. */
"use strict";

const SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
const SEQ_BLUE = [[0, "#f3f7fc"], [0.15, "#cce3fd"], [0.4, "#7cb2f2"], [0.7, "#257de0"], [1, "#0e3d7e"]];
const DIVERGING = [[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]];
const CHART = { ink: "#12312b", text: "#47605a", grid: "#e2e9e6", axis: "#b7c5c0", gap: "#ffffff", quiet: "#8a9d96" };

function baseLayout(extra = {}) {
  const ax = { gridcolor: CHART.grid, linecolor: CHART.axis, zerolinecolor: CHART.axis, tickfont: { color: CHART.text }, automargin: true };
  return Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: '"Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif', size: 14, color: CHART.text },
    margin: { l: 56, r: 16, t: 10, b: 44 },
    xaxis: ax, yaxis: Object.assign({}, ax),
    hoverlabel: { bgcolor: "#ffffff", bordercolor: CHART.axis, font: { color: CHART.ink, size: 14 } },
    legend: { orientation: "h", y: -0.18, font: { color: CHART.text } },
    bargap: 0.35,
  }, extra);
}
const CFG = { displaylogo: false, responsive: true, displayModeBar: false };

/* plot(traces, layout, {cols, rows}): the table is the accessible version of the chart */
function plot(traces, layout = {}, data = null, cls = "chart") {
  const wrap = h("div");
  const div = h("div", { class: cls, role: "img", "aria-label": layout.ariaLabel || "chart" });
  wrap.append(div);
  if (data && data.rows && data.rows.length) {
    wrap.append(h("details", { class: "data-table" }, h("summary", {}, "Show the numbers"), table(data.cols, data.rows)));
  }
  let waited = 0;
  requestAnimationFrame(function draw() {
    if (!div.isConnected && waited++ < 600) { requestAnimationFrame(draw); return; }   // drawn before it is on the page, a chart gets the wrong width
    const l = baseLayout(layout);
    for (const ax of ["xaxis", "yaxis"]) if (layout[ax]) l[ax] = Object.assign({}, baseLayout()[ax], layout[ax]);
    Plotly.newPlot(div, traces, l, CFG);
  });
  return wrap;
}

function barH(labels, values, opts = {}) {
  const t = [{ type: "bar", orientation: "h", y: labels, x: values, marker: { color: opts.color || SERIES[0] },
    hovertemplate: `%{y}: %{x${opts.pct ? ":.1%" : ""}}<extra></extra>`, text: opts.text, textposition: "outside", cliponaxis: false }];
  return plot(t, { margin: { l: opts.left || 170, r: 40, t: 6, b: 34 }, height: opts.height || Math.max(180, 28 * labels.length + 50),
    xaxis: { title: opts.xtitle || "", tickformat: opts.pct ? ".0%" : "" }, yaxis: { autorange: "reversed" }, showlegend: false },
  { cols: [{ label: opts.labelCol || "Item", key: "a" }, { label: opts.valueCol || "Value", key: "b", num: true }],
    rows: labels.map((a, i) => ({ a, b: opts.pct ? fmt.p(values[i], 1) : fmt.n(values[i], opts.digits || 0) })) });
}

function catBars(x, byCat, opts = {}) {
  /* stacked bars by kind of answer (fixed hue order) */
  const traces = CATS.map(c => ({ type: "bar", name: CAT_LABEL[c], x, y: byCat[c] || x.map(() => 0), marker: { color: CAT_COLOR[c], line: { color: CHART.gap, width: 2 } },
    hovertemplate: `${CAT_LABEL[c]}: %{y}<extra>%{x}</extra>` }));
  return plot(traces, { barmode: opts.stack === false ? "group" : "stack", height: opts.height || 300, xaxis: { title: opts.xtitle || "" },
    yaxis: { title: opts.ytitle || "records" } },
  { cols: [{ label: opts.xtitle || "", key: "x" }, ...CATS.map(c => ({ label: CAT_LABEL[c], key: c, num: true }))],
    rows: x.map((v, i) => Object.assign({ x: v }, ...CATS.map(c => ({ [c]: (byCat[c] || [])[i] ?? 0 })))) });
}

function lineChart(series, opts = {}) {
  /* series: [{name, x, y}] in fixed hue order */
  const traces = series.map((s, i) => ({ type: "scatter", mode: "lines+markers", name: s.name, x: s.x, y: s.y,
    line: { color: s.color || SERIES[i], width: 2 }, marker: { size: 8, color: s.color || SERIES[i] } }));
  return plot(traces, { height: opts.height || 300, hovermode: "x unified", showlegend: series.length > 1,
    xaxis: { title: opts.xtitle || "", range: opts.xrange }, yaxis: { title: opts.ytitle || "", range: opts.yrange, tickformat: opts.pct ? ".0%" : "" } },
  { cols: [{ label: opts.xtitle || "x", key: "x" }, ...series.map((s, i) => ({ label: s.name, key: "s" + i, num: true }))],
    rows: (series[0] ? series[0].x : []).map((x, j) => Object.assign({ x }, ...series.map((s, i) => ({ ["s" + i]: fmt.f(s.y[j], 3) })))) });
}

function heat(z, x, y, opts = {}) {
  return plot([{ type: "heatmap", z, x, y, colorscale: opts.diverging ? DIVERGING : SEQ_BLUE, zmid: opts.diverging ? 0 : undefined, xgap: 2, ygap: 2,
    hovertemplate: `${opts.ylab || "y"} %{y}, ${opts.xlab || "x"} %{x}: %{z:.3f}<extra></extra>`, colorbar: { thickness: 10, outlinewidth: 0, tickfont: { color: CHART.text } } }],
  { height: opts.height || 300, xaxis: { title: opts.xtitle || "" }, yaxis: { title: opts.ytitle || "", autorange: opts.reverseY ? "reversed" : true } },
  opts.noTable ? null : { cols: [{ label: opts.ylab || "row", key: "r" }, ...x.map((c, i) => ({ label: String(c), key: "c" + i, num: true }))],
    rows: y.map((r, j) => Object.assign({ r }, ...x.map((c, i) => ({ ["c" + i]: fmt.f(z[j][i], 3) })))) });
}
