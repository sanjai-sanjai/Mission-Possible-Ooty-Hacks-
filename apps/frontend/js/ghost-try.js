/* Ghost Lens: "Try new data". The visitor enters what the recorders reported at a new site (or uploads files) and the
   trained model answers now, through POST /api/ghost/predict and /predict-files. Nothing is stored. */
"use strict";

const GT = {
  WAVES: ["W0", "W1", "W2", "W3"],
  NEXT: { 0: "1", 1: "x", x: "0" },
  STATE: { 0: "on, nothing reported", 1: "reported the animal", x: "switched off" },
  COUNTING: { "seen early, silent late": "It looks gone", "silent early, seen late": "It looks new", "seen early and late": "It looks still there", "never seen": "It was never there" },
  /* the names say only what is entered; the answer always comes from the model */
  EXAMPLES: [
    { name: "Recorders switched off later", rounds: ["100101010010", "010010100100", "xxxxxxxxxxxx", "xxxxxxxxxxxx"], f2: [] },
    { name: "Recorders on, but silent later", rounds: ["100101010010", "010010100100", "000000000000", "000000000000"], f2: [] },
    { name: "Silent, then one report on new software", rounds: ["100101010010", "010010100100", "000000010000", "000000000000"], f2: [2, 3] },
    { name: "First reports come late", rounds: ["000000000000", "000000000000", "000100000000", "000000000010"], f2: [2, 3] },
    { name: "Reported in every round", rounds: ["100101010010", "010010100100", "010010010010", "100100100100"], f2: [] },
  ],
  WEATHER: [["noise", "Noise", "noise_index"], ["rain", "Rain", "rain_index"], ["obstruction", "Blocked view", "obstruction_index"]],
  FOREST: [["canopy", "Tree cover", "canopy_fraction"], ["disturbance", "Disturbance", "disturbance_index"], ["fragmentation", "Broken forest", "fragmentation"], ["water", "Water", "water_availability"]],
};

async function glTry() {
  const wrap = h("section", { class: "block", id: "gl-try" });
  let info;
  try { info = await API.get("/api/ghost/model"); }
  catch (e) { wrap.append(h("h2", {}, "Try new data"), empty("The trained model is not saved yet.", "Run <code>python -m echoes.ghost.model</code> in the project folder (about 1 minute), then reload this tab.")); return wrap; }
  const form = gtForm(info), files = gtFiles(info);
  files.hidden = true;
  const say = h("p", { class: "muted", style: { marginBottom: "20px" } }, `Say what the recorders reported at a new site. The model, trained on ${fmt.n(info.reports)} recorder reports, answers at once.`);
  wrap.append(h("div", { class: "block-head" }, h("h2", {}, "Try new data"), segment([["tap", "Tap it in"], ["files", "Upload files"]], "tap", v => { form.hidden = say.hidden = v !== "tap"; files.hidden = v !== "files"; }, "How to give new data")), say, form, files);
  return wrap;
}

/* ---------------------------------------------------------------------------------------------------- tap it in */
function gtForm(info) {
  const state = { species: "SP06", region: "CENTRAL", elevation: "", rounds: GT.WAVES.map(() => ({ visits: [], firmware: "F1" })) };
  const result = h("div", { class: "card gt-result", role: "status", "aria-live": "polite", "aria-label": "The model's answer" });
  const grid = h("div", { class: "gt-grid", role: "group", "aria-label": "Visits in the four survey rounds" });
  const cells = [], soft = [];
  let turn = 0, timer = 0;

  const paint = (t, i) => {
    const s = state.rounds[t].visits[i], plan = info.visit_plan[i], b = cells[t][i];
    b.className = `gt-cell s${s}`;
    b.textContent = s === "1" ? "●" : s === "x" ? "✕" : "";
    const says = `Round ${GT.WAVES[t]}, ${plan.modality === "audio" ? "sound" : "camera"} visit ${i % 6 + 1}, ${plan.time_of_day}: ${GT.STATE[s]}`;
    b.setAttribute("aria-label", `${says}. Press to change.`); b.title = says;
  };
  const fill = (t, marks) => { state.rounds[t].visits = [...marks]; for (let i = 0; i < 12; i++) paint(t, i); };
  const focusCell = (t, i) => { for (const row of cells) for (const c of row) c.tabIndex = -1; cells[t][i].tabIndex = 0; cells[t][i].focus(); };

  grid.append(h("span"), h("span", { class: "gt-h gt-six" }, "Sound recorders"), h("span", { class: "gt-h gt-six" }, "Cameras"), h("span", { class: "gt-h" }, "Software"), h("span"));
  GT.WAVES.forEach((w, t) => {
    cells.push([]);
    const block = m => h("span", { class: "gt-cells", "data-kind": m ? "camera" : "sound" }, Array.from({ length: 6 }, (_, k) => {
      const i = m * 6 + k;
      const b = h("button", { type: "button", tabindex: t + i === 0 ? 0 : -1, onclick: () => {
        state.rounds[t].visits[i] = GT.NEXT[state.rounds[t].visits[i]]; paint(t, i); focusCell(t, i); ask(true);
      }, onkeydown: e => {
        const move = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
        if (!move) return;
        e.preventDefault(); focusCell((t + move[0] + 4) % 4, (i + move[1] + 12) % 12);
      } });
      cells[t][i] = b;
      return b;
    }));
    const sw = h("select", { "aria-label": `Recorder software in round ${w}`, onchange: () => { state.rounds[t].firmware = sw.value; ask(true); } },
      h("option", { value: "F1" }, "Old"), h("option", { value: "F2" }, "New"));
    soft.push(sw);
    grid.append(h("b", { class: "gt-w" }, w, h("small", {}, ["first", "", "", "last"][t])), block(0), block(1), sw,
      h("span", { class: "gt-row-tools" },
        h("button", { type: "button", class: "linkish", "aria-label": `Switch all recorders off in ${w}`, onclick: () => { fill(t, "x".repeat(12)); ask(true); } }, "All off"),
        h("button", { type: "button", class: "linkish", "aria-label": `All recorders on and silent in ${w}`, onclick: () => { fill(t, "0".repeat(12)); ask(true); } }, "Silent")));
  });

  const chips = GT.EXAMPLES.map(x => h("button", { type: "button", class: "chip filter", "aria-pressed": "false", onclick: e => { load(x); mark(e.currentTarget); ask(); } }, x.name));
  const mark = on => chips.forEach(c => { c.classList.toggle("on", c === on); c.setAttribute("aria-pressed", String(c === on)); });
  const load = x => { x.rounds.forEach((r, t) => { fill(t, r); state.rounds[t].firmware = soft[t].value = x.f2.includes(t) ? "F2" : "F1"; }); };

  const species = h("select", { id: "gt-sp", onchange: () => { state.species = species.value; ask(); } },
    info.species.map(s => h("option", { value: s.species_id, selected: s.species_id === state.species }, `${s.species_id} (${s.guild.replaceAll("_", " ")})`)));
  const region = h("select", { id: "gt-re", onchange: () => { state.region = region.value; ask(); } },
    ["NORTH", "CENTRAL", "SOUTH"].map(r => h("option", { value: r, selected: r === state.region }, r[0] + r.slice(1).toLowerCase())));
  const elev = h("input", { id: "gt-el", type: "number", min: 0, max: 9000, step: 10, placeholder: fmt.n(info.typical.site.elevation_m), oninput: () => { state.elevation = elev.value; ask(); } });

  const pct = v => String(Math.round(100 * v));
  const more = h("details", { class: "gt-more" }, h("summary", {}, "Weather and forest (optional)"),
    h("p", { class: "faint" }, "Left alone, typical values are used."),
    h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, "Round"), GT.WEATHER.map(x => h("th", {}, x[1])), GT.FOREST.map(x => h("th", {}, `${x[1]} %`)))),
      h("tbody", {}, GT.WAVES.map((w, t) => h("tr", {}, h("td", {}, w),
        GT.WEATHER.map(([k, name, col]) => { const lv = info.typical.levels[col]; const s = h("select", { "aria-label": `${name} in ${w}`, onchange: () => { state.rounds[t][k] = s.value === "" ? null : Number(s.value); ask(); } },
          h("option", { value: "" }, "Typical"), h("option", { value: lv[0] }, "Low"), h("option", { value: lv[2] }, "High")); return h("td", {}, s); }),
        GT.FOREST.map(([k, name, col]) => { const s = h("input", { type: "number", min: 0, max: 100, step: 5, "aria-label": `${name} in ${w}, percent`, placeholder: pct(info.typical.site[col]),
          oninput: () => { state.rounds[t][k] = s.value === "" ? null : Math.max(0, Math.min(100, Number(s.value))) / 100; ask(); } }); return h("td", {}, s); })))))));

  function ask(edited) {
    if (edited) mark(null);
    clearTimeout(timer);
    result.classList.add("busy");
    timer = setTimeout(run, 180);
  }
  async function run() {
    const my = ++turn;
    try {
      const a = await API.req("/api/ghost/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
        species_id: state.species, region: state.region, elevation_m: state.elevation === "" ? null : Number(state.elevation),
        rounds: state.rounds.map(r => ({ ...r, visits: r.visits.join("") })) }) });
      if (my === turn) result.replaceChildren(...gtAnswer(a));
    } catch (e) {
      if (my === turn) result.replaceChildren(h("h3", {}, "No answer yet"), h("p", { class: "muted" }, e.status === 422 && !String(e.message).startsWith("[") ? e.message : e.status === 422 ? "One of the values is not allowed. Check the numbers." : String(e.message)));
    }
    if (my === turn) result.classList.remove("busy");
  }

  load(GT.EXAMPLES[0]); mark(chips[0]);
  result.append(loading("Asking the model…"));
  ask();
  return h("div", { class: "gt-two" },
    h("div", { class: "card stack" },
      h("div", { class: "gt-fields" }, h("label", { for: "gt-sp" }, "Animal", species), h("label", { for: "gt-re" }, "Region", region), h("label", { for: "gt-el" }, "Height (m)", elev)),
      h("div", {}, h("div", { class: "gt-label" }, "Start from an example"), h("div", { class: "row gt-chips" }, chips)),
      h("div", {}, h("div", { class: "gt-label" }, "What the recorders reported. Tap a square to change it."),
        h("div", { class: "row gt-key" }, h("span", {}, h("i", { class: "gt-cell s1" }, "●"), "reported"), h("span", {}, h("i", { class: "gt-cell s0" }), "on, nothing"), h("span", {}, h("i", { class: "gt-cell sx" }, "✕"), "switched off")),
        grid),
      more),
    result);
}

function gtAnswer(a) {
  const gain = a.p_gain > a.p_loss, p = gain ? a.p_gain : a.p_loss, lo = gain ? a.p_gain_lo : a.p_loss_lo, hi = gain ? a.p_gain_hi : a.p_loss_hi;
  const say = GL.chance;
  const span = say(lo) === say(hi) ? null : `Range: ${say(lo)} to ${say(hi)}`;
  return [
    h("div", { class: "card-head" }, h("h3", {}, "The model's answer"), glCall(a.call)),
    h("div", { class: "gt-big" }, h("b", { class: "num" }, say(p)), h("span", {}, gain ? "chance it really arrived" : "chance it is really gone", span ? h("small", {}, span) : null)),
    h("dl", { class: "gt-vs" }, h("dt", {}, "Only counting reports"), h("dd", {}, GT.COUNTING[a.naive_pattern] || "No answer"), h("dt", {}, "Our model"), h("dd", {}, `${GL.LABEL[a.call]}: ${GL.HINT[a.call]}`)),
    h("div", { class: "gt-label" }, "Chance it is there, survey by survey"),
    h("div", { class: "gt-bars" }, a.waves.map(w => h("div", {}, h("span", { class: "num" }, say(w.p_occ)),
      h("span", { class: "gt-bar", "aria-hidden": "true" }, h("i", { style: { height: `${Math.max(2, 100 * w.p_occ)}%` } })),
      h("b", {}, w.wave), h("small", {}, w.usable === 0 ? "all off" : w.seen ? "reported" : "silent")))),
    h("p", { class: "gt-why" }, GL.plain(a.reason)),
    (a.warnings || []).map(w => h("div", { class: "note warn" }, w)),
    h("p", { class: "faint" }, "Worked out just now. Nothing you enter is saved."),
  ].flat();
}

/* ------------------------------------------------------------------------------------------------- upload files */
function gtSave(blob, name) {
  const a = h("a", { href: URL.createObjectURL(blob), download: name });
  document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

function gtFiles(info) {
  const out = h("div", { role: "status", "aria-live": "polite" });
  const input = h("input", { type: "file", id: "gt-files", multiple: true, accept: ".csv,.zip" });
  const go = h("button", { class: "btn", type: "button", onclick: async () => {
    if (!input.files.length) { out.replaceChildren(h("div", { class: "note warn" }, "Choose the files first.")); return; }
    go.disabled = true; out.replaceChildren(loading("The model is working…"));
    try {
      const fd = new FormData(); for (const f of input.files) fd.append("files", f);
      out.replaceChildren(...gtTable(await API.post("/api/ghost/predict-files", fd)));
    } catch (e) { out.replaceChildren(e.status === 422 || e.status === 413 ? h("div", { class: "note warn", role: "alert" }, e.message) : errorBox(e)); }
    go.disabled = false;
  } }, "Get answers");
  const example = h("button", { class: "btn ghost", type: "button", onclick: async () => {
    try {
      const r = await fetch("/api/ghost/example-files");
      if (!r.ok) throw new Error(`Error ${r.status}`);
      gtSave(await r.blob(), "ghost-lens-example.zip");
    } catch (e) { toast(`Could not download the example: ${e.message}`, true); }
  } }, "Download example files");
  return h("div", { class: "card stack" },
    h("p", { class: "muted" }, "Add the four survey files, or one .zip with all four: ", ["sites.csv", "surveys.csv", "detector_outputs.csv", "habitat_by_wave.csv"].flatMap((f, i) => [i ? ", " : "", h("code", {}, f)]),
      `. Up to 300 sites, with the animals ${info.species[0].species_id} to ${info.species.at(-1).species_id}.`),
    h("div", { class: "row" }, h("label", { for: "gt-files", class: "gt-label" }, "Files"), input, go, example),
    h("p", { class: "faint" }, `Not sure about the layout? The example files hold two of the organisers' sites (${info.example_sites.join(" and ")}).`),
    out);
}

function gtTable(r) {
  const cols = [{ label: "Site", key: "site_id", nowrap: true }, { label: "Animal", key: "species_id", nowrap: true }, { label: "Our model", render: x => glCall(x.call) },
    { label: "Chance it is gone", render: x => fmt.p(x.p_loss, 0), num: true }, { label: "Only counting", render: x => GT.COUNTING[x.naive_pattern] || "—" }, { label: "Why", render: x => GL.plain(x.reason) }];
  const csv = () => {
    const q = v => { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s; };
    const head = ["site_id", "species_id", "region", "label", "chance_gone", "chance_gone_low", "chance_gone_high", "chance_arrived", ...GT.WAVES.map(w => `chance_present_${w}`), "only_counting", "reason"];
    const rows = r.rows.map(x => [x.site_id, x.species_id, x.region, GL.LABEL[x.call], x.p_loss, x.p_loss_lo, x.p_loss_hi, x.p_gain, ...x.waves.map(w => w.p_occ), GT.COUNTING[x.naive_pattern], GL.plain(x.reason)]);
    gtSave(new Blob(["\ufeff" + [head, ...rows].map(l => l.map(q).join(",")).join("\r\n")], { type: "text/csv" }), "ghost-lens-answers.csv");
  };
  const shown = r.rows.slice(0, 200);
  return [
    h("div", { class: "row between" }, h("b", {}, `${fmt.n(r.pairs)} answers for ${fmt.n(r.sites)} ${r.sites === 1 ? "site" : "sites"}, from ${fmt.n(r.visits)} visits`), h("button", { class: "btn ghost small", type: "button", onclick: csv }, "Download answers (CSV)")),
    h("div", { class: "row gt-counts" }, GL.CALLS.map(c => h("span", {}, glCall(c), h("b", { class: "num" }, fmt.n(r.counts[c]))))),
    r.warnings.map(w => h("div", { class: "note warn" }, w)),
    table(cols, shown),
    r.rows.length > shown.length ? h("p", { class: "faint" }, `Showing the first ${shown.length}. The CSV has all ${fmt.n(r.rows.length)}.`) : null,
    h("p", { class: "faint" }, "Worked out just now. Your files are not saved."),
  ].flat().filter(Boolean);
}
