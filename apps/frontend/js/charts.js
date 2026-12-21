/* Plotly wrappers with one consistent, validated look: dark surface, hairline grid, thin marks, hover by default,
   one y-axis per chart, categorical hues in fixed order, a data table under every chart. */
"use strict";

const SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
const SEQ_BLUE = [[0, "#1d2420"], [0.15, "#0e3d7e"], [0.4, "#1b64be"], [0.7, "#338ced"], [1, "#9dc8f7"]];
const DIVERGING = [[0, "#eb6263"], [0.5, "#383838"], [1, "#338ced"]];

function baseLayout(extra = {}) {
  return Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12, color: "#a7b0aa" },
    margin: { l: 52, r: 16, t: 10, b: 40 },
    xaxis: { gridcolor: "#262d29", linecolor: "#474747", zerolinecolor: "#474747", tickfont: { color: "#a7b0aa" }, automargin: true },
    yaxis: { gridcolor: "#262d29", linecolor: "#474747", zerolinecolor: "#474747", tickfont: { color: "#a7b0aa" }, automargin: true },
    hoverlabel: { bgcolor: "#1d2420", bordercolor: "#3a453f", font: { color: "#efefef" } },
    legend: { orientation: "h", y: -0.18, font: { color: "#a7b0aa" } },
    bargap: 0.35,
  }, extra);
}
const CFG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] };

/* plot(container, traces, layout, tableRows?) — tableRows: {cols:[...], rows:[...]} for the accessible data table */
function plot(traces, layout = {}, data = null, cls = "chart") {
  const wrap = h("div");
  const div = h("div", { class: cls, role: "img", "aria-label": layout.ariaLabel || "chart" });
  wrap.append(div);
  if (data && data.rows && data.rows.length) {
    wrap.append(h("details", { class: "data-table" }, h("summary", {}, "Data table"), table(data.cols, data.rows)));
  }
  requestAnimationFrame(() => {
    const l = baseLayout(layout);
    for (const ax of ["xaxis", "yaxis"]) if (layout[ax]) l[ax] = Object.assign({}, baseLayout()[ax], layout[ax]);
    Plotly.newPlot(div, traces, l, CFG);
  });
  return wrap;
}

function barH(labels, values, opts = {}) {
  const t = [{ type: "bar", orientation: "h", y: labels, x: values, marker: { color: opts.color || SERIES[0] },
    hovertemplate: `%{y}: %{x${opts.pct ? ":.1%" : ""}}<extra></extra>`, text: opts.text, textposition: "outside", cliponaxis: false }];
  return plot(t, { margin: { l: opts.left || 170, r: 40, t: 6, b: 34 }, height: opts.height || Math.max(180, 26 * labels.length + 50),
    xaxis: { title: opts.xtitle || "", tickformat: opts.pct ? ".0%" : "" }, yaxis: { autorange: "reversed" }, showlegend: false },
  { cols: [{ label: opts.labelCol || "Item", key: "a" }, { label: opts.valueCol || "Value", key: "b", num: true }],
    rows: labels.map((a, i) => ({ a, b: opts.pct ? fmt.p(values[i], 1) : fmt.n(values[i], opts.digits || 0) })) });
}

function catBars(x, byCat, opts = {}) {
  /* stacked bars by decision category (fixed hue order) */
  const traces = CATS.map(c => ({ type: "bar", name: CAT_LABEL[c], x, y: byCat[c] || x.map(() => 0), marker: { color: CAT_COLOR[c], line: { color: "#171c19", width: 1 } },
    hovertemplate: `${CAT_LABEL[c]}: %{y}<extra>%{x}</extra>` }));
  return plot(traces, { barmode: opts.stack === false ? "group" : "stack", height: opts.height || 300, xaxis: { title: opts.xtitle || "" },
    yaxis: { title: opts.ytitle || "observations" } },
  { cols: [{ label: opts.xtitle || "x", key: "x" }, ...CATS.map(c => ({ label: CAT_LABEL[c], key: c, num: true }))],
    rows: x.map((v, i) => Object.assign({ x: v }, ...CATS.map(c => ({ [c]: (byCat[c] || [])[i] ?? 0 })))) });
}

function lineChart(series, opts = {}) {
  /* series: [{name, x, y}] in fixed hue order */
  const traces = series.map((s, i) => ({ type: "scatter", mode: "lines+markers", name: s.name, x: s.x, y: s.y,
    line: { color: s.color || SERIES[i], width: 2 }, marker: { size: 6, color: s.color || SERIES[i] } }));
  return plot(traces, { height: opts.height || 300, hovermode: "x unified", showlegend: series.length > 1,
    xaxis: { title: opts.xtitle || "", range: opts.xrange }, yaxis: { title: opts.ytitle || "", range: opts.yrange, tickformat: opts.pct ? ".0%" : "" } },
  { cols: [{ label: opts.xtitle || "x", key: "x" }, ...series.map((s, i) => ({ label: s.name, key: "s" + i, num: true }))],
    rows: (series[0] ? series[0].x : []).map((x, j) => Object.assign({ x }, ...series.map((s, i) => ({ ["s" + i]: fmt.f(s.y[j], 3) })))) });
}

function heat(z, x, y, opts = {}) {
  return plot([{ type: "heatmap", z, x, y, colorscale: opts.diverging ? DIVERGING : SEQ_BLUE, zmid: opts.diverging ? 0 : undefined,
    hovertemplate: `${opts.ylab || "y"} %{y}, ${opts.xlab || "x"} %{x}: %{z:.3f}<extra></extra>`, colorbar: { thickness: 10, outlinewidth: 0, tickfont: { color: "#a7b0aa" } } }],
  { height: opts.height || 300, xaxis: { title: opts.xtitle || "" }, yaxis: { title: opts.ytitle || "", autorange: opts.reverseY ? "reversed" : true } },
  opts.noTable ? null : { cols: [{ label: opts.ylab || "row", key: "r" }, ...x.map((c, i) => ({ label: String(c), key: "c" + i, num: true }))],
    rows: y.map((r, j) => Object.assign({ r }, ...x.map((c, i) => ({ ["c" + i]: fmt.f(z[j][i], 3) })))) });
}
