/* The Map page: the shell around the three views (Western Ghats 3D, Ghost Landscape, 2D map).
   It owns the view switch, search box, panels, share link, table view, quality mode and the story tour. The scenes live in
   map3d-real.js (MapLibre) and map3d-ghost.js (Three.js); only one of them exists at a time.
   Share links: #/map/ghats?species=43448   #/map/ghost?site=SITE-073&wave=3&lens=truth   #/map/<taxon_id> (old links). */
"use strict";

const M3 = {
  VIEWS: [["ghats", "Western Ghats 3D"], ["ghost", "Ghost Landscape"], ["2d", "2D map"]],
  IUCN: { CR: "Critically endangered", EN: "Endangered", VU: "Vulnerable", NT: "Near threatened", LC: "Least concern", DD: "Data deficient" },
  _loaded: {},
  stats: { fps: null, low: false, view: null },

  script(src) {
    return M3._loaded[src] || (M3._loaded[src] = new Promise((ok, no) => {
      document.head.append(h("script", { src, onload: ok, onerror: () => { delete M3._loaded[src]; no(new Error(`could not load ${src}`)); } }));
    }));
  },
  css(href) { if (!M3._loaded[href]) { M3._loaded[href] = true; document.head.append(h("link", { rel: "stylesheet", href })); } },
  webgl2() { try { const g = document.createElement("canvas").getContext("webgl2"); const ok = !!g; g?.getExtension("WEBGL_lose_context")?.loseContext(); return ok; } catch (e) { return false; } },
  reduced() { return matchMedia("(prefers-reduced-motion: reduce)").matches; },
  phone() { return matchMedia("(max-width: 860px)").matches; },
  /* one tiny real satellite tile answers "is there internet, and does the map server accept us?". A busy computer or a slow
     line needs more time than a quiet one, so it is asked twice before we say there is no internet. */
  async online() {
    if (!navigator.onLine) return false;
    for (const ms of [5000, 9000]) {
      const c = new AbortController(), t = setTimeout(() => c.abort(), ms);
      try { if ((await fetch("https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2025_3857/default/g/3/3/5.jpg", { signal: c.signal, cache: "no-store" })).ok) return true; }
      catch (e) { /* asked again, then offline */ } finally { clearTimeout(t); }
    }
    return false;
  },

  /* ---- markers: every decision has its own colour AND its own shape */
  shape(g, decision, x, y, r) {
    g.beginPath();
    if (decision === "KNOWN_SPECIES") g.arc(x, y, r, 0, 7);
    else if (decision === "UNFAMILIAR_BIOLOGICAL_PATTERN") { const q = r * 1.22; g.moveTo(x, y - q); g.lineTo(x + q, y); g.lineTo(x, y + q); g.lineTo(x - q, y); g.closePath(); }
    else if (decision === "ENVIRONMENTAL_NOISE_OR_FALSE_DETECTION") g.rect(x - r * .88, y - r * .88, r * 1.76, r * 1.76);
    else { const q = r * 1.28; g.moveTo(x, y - q); g.lineTo(x + q * .98, y + q * .72); g.lineTo(x - q * .98, y + q * .72); g.closePath(); }
  },
  pin(decision, stem = true, k = 2) {
    const w = 30, H = stem ? 44 : 26, c = document.createElement("canvas"); c.width = w * k; c.height = H * k;
    const g = c.getContext("2d"); g.scale(k, k); g.lineJoin = "round";
    if (stem) {
      g.fillStyle = "rgba(0,0,0,.35)"; g.beginPath(); g.ellipse(15, 41.5, 5, 1.8, 0, 0, 7); g.fill();
      g.fillStyle = "#f6f3ea"; g.beginPath(); g.moveTo(12.4, 21); g.lineTo(17.6, 21); g.lineTo(15, 42); g.closePath(); g.fill();
    }
    M3.shape(g, decision, 15, 13.5, 9.2); g.fillStyle = CAT_DARK[decision] || "#8a948e"; g.fill(); g.lineWidth = 2.2; g.strokeStyle = "#fff"; g.stroke();
    g.fillStyle = "rgba(255,255,255,.95)"; g.beginPath(); g.arc(15, decision === "AMBIGUOUS_OR_INSUFFICIENT_EVIDENCE" ? 15 : 13.5, 2.6, 0, 7); g.fill();
    return c;
  },
  img(canvas, alt = "") { return h("img", { src: canvas.toDataURL(), alt }); },
};

/* ------------------------------------------------------------------------------------------------ search box (combobox) */
function m3Combo({ label, placeholder, items, onpick, onclear, value }) {
  const id = "m3-list-" + Math.random().toString(36).slice(2, 7);
  const list = h("ul", { id, role: "listbox", hidden: true, "aria-label": label });
  const input = h("input", { type: "search", placeholder, "aria-label": label, role: "combobox", "aria-expanded": "false", "aria-controls": id, "aria-autocomplete": "list", autocomplete: "off", value: value || null });
  let shown = [], at = -1;
  const close = () => { list.hidden = true; input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant"); at = -1; };
  const mark = i => { at = i; [...list.children].forEach((li, j) => li.setAttribute("aria-selected", j === i)); const el = list.children[i]; if (el) { input.setAttribute("aria-activedescendant", el.id); el.scrollIntoView({ block: "nearest" }); } };
  const pick = it => { input.value = it.label; close(); onpick(it); };
  const open = () => {
    const q = input.value.trim().toLowerCase();
    shown = items().filter(it => !q || `${it.label} ${it.sub || ""} ${it.id}`.toLowerCase().includes(q)).slice(0, 40);
    list.replaceChildren(...(shown.length ? shown.map((it, i) => h("li", { id: `${id}-${i}`, role: "option", "aria-selected": "false", onmousedown: e => { e.preventDefault(); pick(it); } }, it.label, it.sub ? h("span", {}, it.sub) : null))
      : [h("li", { role: "option", "aria-disabled": "true" }, "No match")]));
    list.hidden = false; input.setAttribute("aria-expanded", "true"); at = -1;
  };
  input.addEventListener("input", () => { if (!input.value.trim() && onclear) onclear(); open(); });
  input.addEventListener("focus", open);
  input.addEventListener("blur", close);
  input.addEventListener("keydown", e => {
    if (e.key === "ArrowDown") { e.preventDefault(); if (list.hidden) open(); mark(Math.min(shown.length - 1, at + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); mark(Math.max(0, at - 1)); }
    else if (e.key === "Enter" && shown.length && !list.hidden) { e.preventDefault(); pick(shown[Math.max(0, at)]); }
    else if (e.key === "Escape") { if (!list.hidden) { e.stopPropagation(); close(); } }
  });
  return { el: h("div", { class: "m3-search m3-glass" }, input, list), input, set: v => { input.value = v || ""; } };
}

/* ------------------------------------------------------------------------------------------------------------ the page */
function m3Parse(arg) {
  const [head = "", qs = ""] = String(arg || "").split("?");
  const q = new URLSearchParams(qs), old = /^\d+$/.test(head);
  const wave = Math.min(3, Math.max(0, parseInt(q.get("wave") ?? "0", 10) || 0));
  return {
    view: old ? "ghats" : M3.VIEWS.some(v => v[0] === head) ? head : "ghats",
    species: old ? head : /^\d+$/.test(q.get("species") || "") ? q.get("species") : "",
    month: /^([1-9]|1[0-2])$/.test(q.get("month") || "") ? q.get("month") : "",
    safe: q.get("safe") !== "0", outside: q.get("outside") === "1",
    site: /^SITE-\d{3}$/i.test(q.get("site") || "") ? q.get("site").toUpperCase() : "",
    wave, lens: q.get("lens") === "truth" ? "truth" : "recorders",
    sp: /^SP\d\d$/i.test(q.get("sp") || "") ? q.get("sp").toUpperCase() : "",
    label: GL.CALLS.includes(q.get("label")) ? q.get("label") : "",
    region: ["NORTH", "CENTRAL", "SOUTH"].includes(q.get("region")) ? q.get("region") : "",
    split: ["BLIND", "CAL"].includes(q.get("split")) ? q.get("split") : "",
    plan: q.get("plan") === "1",
  };
}
function m3Link(s) {
  const q = new URLSearchParams();
  if (s.view === "ghost") {
    if (s.site) q.set("site", s.site);
    if (s.wave) q.set("wave", s.wave);
    if (s.lens === "truth") q.set("lens", "truth");
    for (const k of ["sp", "label", "region", "split"]) if (s[k]) q.set(k, s[k]);
    if (s.plan) q.set("plan", "1");
  } else {
    if (s.species) q.set("species", s.species);
    if (s.month) q.set("month", s.month);
    if (!s.safe) q.set("safe", "0");
    if (s.outside && s.view === "ghats") q.set("outside", "1");
  }
  const t = q.toString();
  return `#/map/${s.view}${t ? "?" + t : ""}`;
}

PAGES.map = {
  title: "Map", wide: true, async render(root, arg) {
    const state = m3Parse(arg);
    let alive = true, turn = 0, scene = null, story = null, low = localStorageGet("echoes-map-quality") === "low", offline = false;
    root.append(h("h1", {}, "Map"), h("p", { class: "lede" }, "The real Western Ghats with our sightings, and a drawn forest that shows the Ghost Lens results."));

    /* stage */
    const host = h("div", { class: "m3-host" }), top = h("div", { class: "m3-top" }), badge = h("div", { class: "m3-badge m3-glass", hidden: true });
    const bottom = h("div", { class: "m3-bottom" }), legend = h("div", { class: "m3-legend m3-glass", hidden: true }), extra = h("div");
    const panel = h("aside", { class: "m3-panel m3-glass", hidden: true, "aria-label": "Details", tabindex: "-1" });
    const note = h("div", { class: "m3-note m3-glass", hidden: true, role: "status" }), live = h("div", { class: "visually-hidden", "aria-live": "polite" });
    const creditText = h("div"), quality = h("button", { type: "button", onclick: () => setLow(!low, true) }), credit = h("div", { class: "m3-credit" }, creditText, quality);
    const stage = h("div", { class: "m3", role: "region", "aria-label": "3D map" }, host, extra, badge, legend, bottom, top, panel, note, credit, live);
    const flat = h("div", { hidden: true, class: "m3-flat" });
    root.append(stage, flat);
    root.append(h("div", { class: "folds" }, fold("Trends and ecological links", async () => { const box = h("div", { class: "trends" }); await renderTrends(box, state.species); return box; }, { id: "trends", hint: "which animals are recorded more or less often, and why they live where they do" })));

    /* the credit line can take one row or five: everything at the bottom sits just above it */
    const creditSize = new ResizeObserver(() => stage.style.setProperty("--m3-credit", `${credit.offsetHeight}px`)); creditSize.observe(credit);
    /* and the zoom buttons sit just below the message in the corner */
    const badgeSize = new ResizeObserver(() => stage.style.setProperty("--m3-badge", `${badge.offsetHeight}px`)); badgeSize.observe(badge);

    /* helpers the scenes use */
    let noteTimer = 0, again = 0, back = null, onClose = null;
    const ctx = {
      state, stage, get low() { return low; }, get offline() { return offline; }, set offline(v) { offline = v; },
      live(t) { live.textContent = t; },
      note(t, ms = 5000) { clearTimeout(noteTimer); note.replaceChildren(t); note.hidden = !t; if (t && ms) noteTimer = setTimeout(() => { note.hidden = true; }, ms); },
      save() { if (alive) history.replaceState(null, "", m3Link(state)); },
      badge(...kids) { const k = kids.flat().filter(Boolean); badge.replaceChildren(...k); badge.hidden = !k.length; },
      legend(...kids) { const k = kids.flat().filter(Boolean); legend.replaceChildren(...k); legend.hidden = !k.length; },
      bottom(...kids) { bottom.replaceChildren(...kids.flat().filter(Boolean)); },
      extra, credits(html) { creditText.innerHTML = html; },
      search(combo) { slot.replaceChildren(combo ? combo.el : ""); },
      panel({ title, sub, body, wide, close }) {
        if (panel.hidden) back = document.activeElement;
        onClose = close || null;
        const box = h("div", { class: "m3-panel-body" });
        panel.className = "m3-panel m3-glass" + (wide ? " wide" : "");
        panel.replaceChildren(h("div", { class: "m3-panel-head" }, h("div", {}, h("h2", {}, title), sub ? h("div", { class: "sub" }, sub) : null),
          h("button", { class: "m3-x", type: "button", "aria-label": "Close panel", onclick: () => ctx.closePanel() }, "×")), box);
        box.append(...[].concat(body || []).flat().filter(Boolean));
        panel.hidden = false; stage.classList.add("has-panel");
        panel.focus({ preventScroll: true });
        return box;
      },
      closePanel(silent) {
        if (panel.hidden) return;
        panel.hidden = true; stage.classList.remove("has-panel");
        const f = onClose; onClose = null; if (f && !silent) f();
        if (back && back.isConnected) back.focus({ preventScroll: true }); back = null;
      },
      get panelOpen() { return !panel.hidden; },
      /* the scenes report frame times here; below 22 frames a second for 3 seconds in a row we switch to low quality */
      fps(v) { M3.stats.fps = v; slow = v < 22 ? slow + 1 : 0; if (slow >= 3 && !low && localStorageGet("echoes-map-quality") !== "high") { setLow(true); ctx.note("This computer is busy, so the map switched to low quality to stay smooth."); } },
      /* offline: keep asking quietly, and bring the satellite pictures back when it answers, unless somebody is reading a card */
      waitOnline(camera) { clearTimeout(again); again = setTimeout(async () => {
        if (!alive || state.view !== "ghats") return;
        if (!panel.hidden || story || !(await M3.online())) return ctx.waitOnline(camera);
        if (alive && state.view === "ghats") { await ctx.retry(camera()); ctx.note("The internet is back, so the satellite pictures are on."); }
      }, 10000); },
      async retry(at) { offline = false; await open("ghats", { still: true, at }); },
    };
    let slow = 0;
    function setLow(v, byHand) {
      low = v; slow = 0; M3.stats.low = v; stage.classList.toggle("low", v);
      quality.textContent = `Quality: ${v ? "low" : "high"}`; quality.setAttribute("aria-label", `Map quality is ${v ? "low" : "high"}. Press to change.`);
      if (byHand) localStorageSet("echoes-map-quality", v ? "low" : "high");
      scene?.setLow?.(v);
    }

    /* top bar */
    const seg = h("div", { class: "m3-seg m3-glass", role: "group", "aria-label": "Map view" });
    const slot = h("div", { class: "m3-hide-story", style: { display: "contents" } });
    const storyBtn = h("button", { class: "m3-btn m3-glass accent m3-hide-story", type: "button", "aria-label": "Tell me the story", onclick: () => startStory() }, "▶ ", h("span", { class: "m3-wide-only" }, "Tell me the story"), h("span", { class: "m3-phone-only" }, "Story"));
    const tableBtn = h("button", { class: "m3-btn m3-glass m3-hide-story", type: "button", onclick: () => scene?.table?.() }, "Table");
    const legendBtn = h("button", { class: "m3-btn m3-glass m3-legend-btn m3-hide-story", type: "button", "aria-expanded": "false", onclick: () => legendBtn.setAttribute("aria-expanded", stage.classList.toggle("legend-open")) }, "Legend");
    const fsBtn = h("button", { class: "m3-btn m3-glass", type: "button", "aria-label": "Full screen", title: "Full screen", onclick: () => document.fullscreenElement ? document.exitFullscreen() : stage.requestFullscreen?.().catch(() => ctx.note("This browser does not allow full screen here.")) }, "⛶");
    const makeSeg = box => box.replaceChildren(...M3.VIEWS.map(([k, l]) => h("button", { type: "button", "aria-pressed": String(state.view === k), onclick: () => { stopStory(); open(k); } }, l)));
    top.append(seg, slot, h("span", { class: "m3-spacer" }), storyBtn, legendBtn, tableBtn, fsBtn);

    /* switching views: the old scene is destroyed (graphics memory freed) before the new one starts */
    async function open(view, opts = {}) {
      const my = ++turn, byKey = seg.contains(document.activeElement) || flat.contains(document.activeElement);  // keep the keyboard focus on the view switch
      clearTimeout(again); scene?.destroy(); scene = null; M3.stats.view = null; M3.stats.fps = null;
      ctx.closePanel(true); ctx.badge(); ctx.legend(); ctx.bottom(); ctx.search(null); ctx.note(""); extra.replaceChildren(); host.replaceChildren(); flat.replaceChildren();
      if (view !== "2d" && !M3.webgl2()) { toast("3D is not supported in this browser, so ECHOES shows the 2D map.", true); view = "2d"; }
      state.view = view; ctx.save(); makeSeg(seg);
      stage.hidden = view === "2d"; flat.hidden = view !== "2d"; if (byKey && view !== "2d") seg.querySelector("[aria-pressed=true]").focus({ preventScroll: true });
      if (view === "2d") {
        const seg2 = h("div", { class: "m3-seg m3-glass", role: "group", "aria-label": "Map view" }); makeSeg(seg2);
        flat.append(h("div", { class: "row between", style: { marginBottom: "22px" } }, seg2, m3SafeSwitch(ctx, () => open("2d")))); if (byKey) seg2.querySelector("[aria-pressed=true]").focus({ preventScroll: true });
        const box = h("div"); flat.append(box);
        scene = renderMap2D(box, { species: state.species, safe: state.safe, onSpecies: v => { state.species = v; ctx.save(); } }) || { destroy() {} };
        M3.stats.view = "2d";
        return null;
      }
      const load = h("div", { class: "m3-loading" }, h("div", {}, h("span", { class: "spinner" }), view === "ghats" ? "Loading the mountains…" : "Growing the forest…"));
      host.append(load);
      try {
        const made = await (view === "ghats" ? Map3DReal : Map3DGhost).create(host, ctx, opts);
        if (!alive || my !== turn) { made?.destroy(); return null; }
        scene = made; load.remove(); scene.setLow?.(low); M3.stats.view = view;
        return scene;
      } catch (e) {
        console.error(e);
        if (!alive || my !== turn) return null;
        if (view === "ghats" || /webgl|context/i.test(String(e))) { toast(`The 3D view could not start (${e.message || e}). Showing the 2D map.`, true); return open("2d"); }
        host.replaceChildren(h("div", { class: "m3-loading" }, errorBox(e)));
        return null;
      }
    }

    /* ------------------------------------------------------------------------------------------ "Tell me the story" */
    function stopStory() { if (!story) return; clearInterval(story.timer); story.box.remove(); stage.classList.remove("story"); story = null; storyBtn.focus({ preventScroll: true }); }
    async function startStory() {
      stopStory(); ctx.closePanel(true);
      const steps = m3StorySteps(ctx, async (v, o) => state.view === v && scene ? scene : open(v, o));
      const title = h("h2"), text = h("p"), bar = h("i"), count = h("span", { class: "faint" });
      const pause = h("button", { class: "btn ghost small", type: "button", onclick: () => { story.paused = !story.paused; pause.textContent = story.paused ? "Resume" : "Pause"; } }, "Pause");
      const next = h("button", { class: "btn small", type: "button", onclick: () => go(story.i + 1) }, "Next");
      const box = h("div", { class: "m3-story m3-glass", role: "dialog", "aria-label": "Guided story" }, h("div", { "aria-live": "polite" }, title, text), h("div", { class: "m3-prog" }, bar),
        h("div", { class: "row" }, count, h("div", { class: "row" }, pause, next, h("button", { class: "btn ghost small", type: "button", onclick: stopStory }, "Exit"))));
      stage.append(box); stage.classList.add("story");
      story = { i: -1, t: 0, paused: false, busy: false, box, timer: 0 };
      const mine = story;
      async function go(i) {
        if (story !== mine || mine.busy) return;
        if (i >= steps.length) { stopStory(); return; }
        mine.i = i; mine.t = 0; mine.busy = true; bar.style.width = "0";
        const s = steps[i];
        title.textContent = s.title; text.textContent = typeof s.text === "function" ? "…" : s.text; count.textContent = `${i + 1} of ${steps.length}`; next.textContent = i === steps.length - 1 ? "Finish" : "Next";
        try { const said = await s.run(); if (story !== mine) return; text.textContent = said || (typeof s.text === "function" ? s.text() : s.text); } catch (e) { console.error(e); }
        mine.busy = false; mine.t = 0;
      }
      let last = performance.now();
      mine.timer = setInterval(() => {
        const now = performance.now(), dt = now - last; last = now;
        if (story !== mine || mine.paused || mine.busy || document.hidden) return;
        mine.t += dt; bar.style.width = `${Math.min(100, 100 * mine.t / steps[mine.i].ms)}%`;
        if (mine.t >= steps[mine.i].ms) go(mine.i + 1);
      }, 100);
      next.focus({ preventScroll: true });
      await go(0);
    }

    stage.addEventListener("keydown", e => {
      if (e.key !== "Escape") return;
      if (story) stopStory(); else if (!panel.hidden) ctx.closePanel(); else return;
      e.stopPropagation();
    });
    root._cleanup = () => { alive = false; turn++; stopStory(); clearTimeout(noteTimer); clearTimeout(again); creditSize.disconnect(); badgeSize.disconnect(); scene?.destroy(); scene = null; if (document.fullscreenElement === stage) document.exitFullscreen(); };
    M3.debug = { state, open, get scene() { return scene; }, startStory, get story() { return story; } };
    setLow(low);
    await open(state.view);
  },
};

function localStorageGet(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
function localStorageSet(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private window: the choice lasts for this page only */ } }

/* "Safe locations": on by default. The server does the hiding; switching it off asks first. */
function m3SafeSwitch(ctx, reload) {
  const b = h("button", { class: "m3-chip", type: "button", role: "switch", "aria-checked": String(ctx.state.safe), "aria-pressed": String(ctx.state.safe),
    title: "When on, the server sends threatened species only as an approximate area", onclick: () => {
      if (ctx.state.safe && !confirm("Show exact places of threatened animals?\n\nOnly do this in private. Exact places can help poachers.")) return;
      ctx.state.safe = !ctx.state.safe; ctx.save(); reload();
    } }, ctx.state.safe ? "Safe locations: on" : "Safe locations: off");
  return b;
}

/* seven steps, 60 seconds; every number is read from the loaded data */
function m3StorySteps(ctx, need) {
  const S = ctx.state; let real, ghost;
  const wait = ms => new Promise(r => setTimeout(r, ms));
  return [
    { title: "The Western Ghats", ms: 9000, text: "", run: async () => { Object.assign(S, { species: "", outside: false }); real = await need("ghats"); real.reset(); real.home(true); const n = real.counts();
      return `These are the real mountains. Each pin is a photo or sound ECHOES analysed: ${fmt.n(n.shown)} sightings here, ${fmt.n(n.known)} of them named.`; } },
    { title: "Some places stay secret", ms: 8000, text: "", run: async () => { real = await need("ghats"); const t = real.focusThreatened();
      return t ? `${t.name} is ${t.status.toLowerCase()}. ECHOES shows only an approximate area, never the exact place, so the map cannot help a poacher.` : "Threatened species are shown only as an approximate area, never the exact place."; } },
    { title: "A second landscape", ms: 7000, text: "", run: async () => { Object.assign(S, { site: "", wave: 0, lens: "recorders", sp: "", label: "", region: "", split: "", plan: false }); ghost = await need("ghost"); ghost.reset(); ghost.overview(true);
      return `Now ${ghost.data.sites.length} monitoring sites, watched over four survey waves. Trees, water and clearings come from the dataset. The layout is illustrated.`; } },
    { title: "What the recorders say", ms: 10000, text: "", run: async () => { ghost = await need("ghost"); await ghost.setLens("recorders", true); ghost.play(); const n = ghost.counts();
      return `Time moves from W0 to W3. Counting only what the recorders heard and saw, ${fmt.n(n.looksGone)} species-site pairs seem to vanish.`; } },
    { title: "What is really true", ms: 11000, text: "", run: async () => { ghost = await need("ghost"); await ghost.setWave(3); await wait(50); ghost.setLens("truth"); const n = ghost.counts();
      return `Our best estimate is different: ${fmt.n(n.GENUINE_LOSS)} are really gone, and ${fmt.n(n.hidden)} of those still seem present because of false alarms. ${fmt.n(n.GHOST_DECLINE)} others only look gone.`; } },
    { title: "Where it hurts most", ms: 8000, text: "", run: async () => { ghost = await need("ghost"); await ghost.setWave(3, true); await ghost.setLens("truth", true); const p = ghost.data.priority.top_blind_sites[0]; ghost.flySite(p.site_id, { quiet: true });
      return `${p.site_id} in the ${p.region.toLowerCase()} region is our top-priority site with no known answer. Most at risk there: ${p.species.join(" and ")}.`; } },
    { title: "What to do next", ms: 7000, text: "", run: async () => { ghost = await need("ghost"); await ghost.setLens("truth", true); ghost.clearSite(); ghost.setPlan(true, true); ghost.overview(); const p = ghost.data.plan;
      return `The gold beams are our field-check plan: ${p.sites} sites for ${p.spent} units of effort, chosen where one visit teaches us the most.`; } },
  ];
}
