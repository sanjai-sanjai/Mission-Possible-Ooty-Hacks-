/* Center Hub: the wall of phone cameras. The screen splits by itself, one part for each camera. The engine is in hub.js. */
"use strict";

PAGES.hub = {
  title: "Center Hub", wide: true, async render(root) {
    const add = h("button", { class: "btn", type: "button", onclick: () => newCam() }, icon("camera"), "Add camera");
    const full = h("button", { class: "btn ghost", type: "button", onclick: () => fill(true) }, "Full screen"), small = h("button", { class: "btn small hub-exit", type: "button", onclick: () => fill(false) }, "Exit full screen");
    const wall = h("div", { class: "wall", role: "group", "aria-label": "Cameras" }), note = h("div"), seen = h("div"), below = h("div", { class: "hub-below" });
    const first = h("div", { class: "hub-empty" }, icon("hub"), h("h2", {}, "No cameras yet"), h("p", {}, "Every phone you connect becomes one camera on this screen."), h("button", { class: "btn big", type: "button", onclick: () => newCam() }, icon("camera"), "Add camera"));
    root.append(h("div", { class: "hub-head" }, h("div", {}, h("h1", {}, "Center Hub"), h("p", { class: "lede" }, "Every camera on one screen, watched by ECHOES.")), h("div", { class: "row" }, full, add)), note, first, wall, small, below);
    below.append(h("div", {}, h("h2", {}, "Seen in this session"), seen), h("div", {}, h("h2", {}, "Location"), Place.line()));
    const st = await API.get("/api/settings");
    if (!st.models.image.available) root.insertBefore(h("div", { class: "note warn", style: { marginBottom: "24px" } }, "The picture model is missing, so animals cannot be named yet. The cameras still work."), first);

    const tiles = new Map();
    let big = null, shownSeen = null;
    /* the wall fills the window even where the browser refuses real full screen; the alarm stays on top of it */
    const fill = on => {
      if (on === document.body.classList.contains("hub-full")) return;
      document.body.classList.toggle("hub-full", on);
      if (on) { document.documentElement.requestFullscreen?.().catch(() => {}); small.focus(); } else { if (document.fullscreenElement) document.exitFullscreen().catch(() => {}); full.focus(); }
    };
    const esc = e => { if (e.key === "Escape" && !document.querySelector("dialog[open]")) fill(false); }, left = () => { if (!document.fullscreenElement) fill(false); };
    document.addEventListener("keydown", esc); document.addEventListener("fullscreenchange", left);
    const newCam = async () => {
      add.disabled = true;
      try { const id = await Hub.add(); await until(() => Hub.cams.has(id), 6000); if (Hub.cams.has(id)) connectPhone(Hub.cams.get(id)); }
      catch (e) { toast(e.message, true); } finally { add.disabled = false; draw(); }
    };
    const draw = () => {
      const cams = Hub.list(), live = cams.filter(c => c.eye.on).length;
      for (const [id, t] of tiles) if (!Hub.cams.has(id)) { t.unmove(); t.el.remove(); tiles.delete(id); if (big === id) big = null; }
      for (const c of cams) if (!tiles.has(c.id)) { const t = camTile(c, () => { big = big === c.id ? null : c.id; draw(); }); tiles.set(c.id, t); wall.append(t.el); c.eye.mount(t.stage); }
      const n = cams.length;
      wall.dataset.n = n; wall.classList.toggle("one-big", big != null && n > 1); const one = big != null && n > 1;  // the big picture takes 3 x 3 places, the others stand beside it and then below it
      wall.style.setProperty("--cols", one ? 4 : n < 2 ? 1 : n < 5 ? 2 : 3); wall.style.setProperty("--rows", one ? 3 + Math.max(0, Math.ceil((n - 4) / 4)) : n < 3 ? 1 : n < 7 ? 2 : 3);
      for (const [id, t] of tiles) { t.el.classList.toggle("big", id === big && n > 1); t.draw(id === big, n); }
      first.hidden = n > 0 || Hub.state === "taken"; wall.hidden = !n; full.hidden = !n; if (!n) fill(false); add.hidden = !n; below.hidden = !n && !Hub.visits().length;
      add.disabled = n >= Hub.max; add.title = n >= Hub.max ? `${Hub.max} cameras is the most` : "";
      const bad = { offline: "ECHOES is not running. Trying again.", taken: "Center Hub is open in another window." }[Hub.state];
      note.replaceChildren(...(bad ? [h("div", { class: "note warn row between", style: { marginBottom: "24px" } }, bad, Hub.state === "taken" ? h("button", { class: "btn small", type: "button", onclick: () => Hub.open(true) }, "Watch here instead") : null)] : []));
      const list = Hub.visits(), key = JSON.stringify([live, list.map(v => [v.id, v.status, v.label, v.camera])]);
      if (key !== shownSeen) {
        shownSeen = key;
        seen.replaceChildren(list.length ? h("ul", { class: "seen hub-seen" }, list.slice(0, 9).map(v => h("li", {}, h("a", { href: `#/history/${enc(v.id)}` }, h("b", {}, v.label || "Not named"), h("small", {}, `${v.camera}, ${fmt.time(new Date(v.started).toISOString())}`), VISIT_STATE[v.status] ? h("small", {}, VISIT_STATE[v.status]) : null))))
          : h("p", { class: "muted" }, "Nothing yet."));
      }
    };
    const off = Hub.sub(draw), rz = new ResizeObserver(draw); rz.observe(wall);
    root._cleanup = () => { off(); tiles.forEach(t => t.unmove()); rz.disconnect(); fill(false); document.removeEventListener("keydown", esc); document.removeEventListener("fullscreenchange", left); };
    draw();
    Hub.open();
  },
};
const VISIT_STATE = { recording: "Recording", uploading: "Saving", processing: "Being analysed", "no recording": "Saved without video", "upload failed": "Video not saved" };
async function until(ok, ms) { const t0 = Date.now(); while (!ok() && Date.now() - t0 < ms) await new Promise(r => setTimeout(r, 60)); }

/* one part of the screen */
function camTile(c, enlarge) {
  const tool = (name, ic, fn) => h("button", { type: "button", "aria-label": name, title: name, onclick: fn }, icon(ic, "sm"));
  const overlay = h("canvas", { class: "live-overlay", "aria-hidden": "true" }), label = h("div", { class: "live-label", "aria-live": "polite" }), name = h("b"), dot = h("i"), rec = h("span", { class: "cam-rec", hidden: true }, h("span", { class: "rec-dot" }), h("span", { class: "num" }));
  const off = h("div", { class: "live-off" }), bigger = tool("Enlarge", "enlarge", enlarge), stage = h("div", { class: "cam-stage" });
  const el = h("section", { class: "cam" }, stage, overlay, off, h("div", { class: "cam-top" }, h("div", { class: "cam-name" }, dot, name, rec), h("div", { class: "cam-tools" }, bigger, tool("Rename", "pen", () => renameCam(c)), tool("Remove", "cross", () => removeCam(c)))), label);
  let shownOff = null, shownLabel = null;
  const draw = (isBig, n) => {
    const eye = c.eye, r = eye.on ? eye.lastResult : null, here = !!(r && r.status === "completed" && PRESENT(r)), bad = here && r.dangerous;
    el.setAttribute("aria-label", c.name); name.textContent = c.name;
    dot.className = eye.on ? "ok" : c.state === "waiting" ? "" : "bad";
    bigger.hidden = n < 2; bigger.setAttribute("aria-label", isBig ? "Show all cameras" : "Enlarge"); bigger.title = isBig ? "Show all cameras" : "Enlarge"; bigger.setAttribute("aria-pressed", String(isBig));
    el.classList.toggle("danger", bad);
    rec.hidden = !eye.visit || !eye.on; if (eye.visit) rec.lastChild.textContent = fmtSec(eye.recSeconds());
    const why = eye.on ? "" : c.state === "waiting" ? "waiting" : c.state === "connected" ? "joining" : "lost";
    if (why !== shownOff) {
      shownOff = why; off.hidden = !why;
      const code = t => h("button", { class: "btn", type: "button", onclick: () => connectPhone(c) }, icon("camera"), t);
      off.replaceChildren(...(why === "waiting" ? [code("Connect phone camera")] : why === "joining" ? [h("div", {}, "Connecting")] : why === "lost" ? [h("div", {}, "The phone is not connected."), code("Connect again")] : []));
    }
    const known = here && r.decision === "KNOWN_SPECIES", many = here && r.counts && r.counts.total > 1 ? countText(r.counts) : null;
    const words = here ? [known ? spName(r) : r.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN" ? "Unfamiliar animal" : ANIMAL_UNCERTAIN, `${many || (known ? `${sureText(r.confidence).replace(/^o/, "O")} sure` : "")}${bad ? ", dangerous" : ""}`] : null;
    const list = many ? countList(r.counts.legend, r.counts.total) : null, key = JSON.stringify([words, list && r.counts.legend]);
    if (key !== shownLabel) { shownLabel = key; label.replaceChildren(...(words ? [h("b", {}, words[0]), list || words[1]] : [])); }
    label.classList.toggle("danger", bad);
    drawBoxes(overlay, eye.video, r);
  };
  const unmove = c.eye.subMoves(() => drawBoxes(overlay, c.eye.video, c.eye.lastResult));
  return { el, stage, draw, unmove };
}

/* the code to scan; closes by itself when the phone is there */
async function connectPhone(c) {
  const info = await API.get("/api/hub").catch(() => ({ networks: [] }));
  const status = h("div", { class: "live-status", role: "status" }), qr = h("img", { class: "qr", alt: "Code to scan with the phone", width: 260, height: 260 }), link = h("a", { target: "_blank", rel: "noopener" });
  const show = async () => {
    qr.src = `/api/hub/cameras/${c.id}/qr.svg?t=${Date.now()}`;
    const me = (await API.get("/api/hub").catch(() => ({ cameras: [] }))).cameras.find(x => x.id === c.id);
    if (me) { link.textContent = me.url; link.href = me.url; }
  };
  const net = info.networks.length > 1 ? h("label", {}, "Network the phone uses", h("select", { onchange: async e => { try { await API.json("/api/hub/network", { host: e.target.value }, "PUT"); await show(); } catch (err) { toast(err.message, true); } } },
    info.networks.map(n => h("option", { value: n.ip, selected: n.ip === info.host }, `${n.name} (${n.ip})`)))) : null;
  const dlg = h("dialog", { class: "wide-dialog", "aria-label": `Connect ${c.name}` }, h("div", { class: "pair" }, qr, h("div", { class: "stack" }, h("h2", {}, `Connect ${c.name}`),
    h("ol", { class: "pair-steps" }, h("li", {}, "Put the phone on the same Wi-Fi as this laptop. The phone's own hotspot works too."), h("li", {}, "Scan the code with the phone's camera and open the link."),
      h("li", {}, "The phone warns once that it does not know this page. Choose ", h("b", {}, "Advanced"), ", then ", h("b", {}, "Proceed"), ". On an iPhone choose ", h("b", {}, "Show Details"), ", then ", h("b", {}, "visit this website"), "."), h("li", {}, "Choose ", h("b", {}, "Allow"), " for the camera.")),
    net, status)), h("div", { class: "pair-link" }, h("span", {}, link), h("button", { class: "linkish", type: "button", onclick: async () => { try { await navigator.clipboard.writeText(link.href); toast("Link copied"); } catch (e) { toast("The link could not be copied.", true); } } }, "Copy link")),
    h("div", { class: "row end" }, h("button", { class: "btn ghost", type: "button", onclick: () => dlg.close() }, "Close")));
  let joined = false;
  const draw = () => {
    if (!Hub.cams.has(c.id)) { dlg.close(); return; }
    const s = c.eye.on ? ["ok", "Connected"] : c.state === "connected" ? ["warn", "The phone is here. Starting the picture"] : ["warn", "Waiting for the phone"];
    status.className = `live-status ${s[0]}`; if (status.textContent !== s[1]) status.replaceChildren(h("i"), s[1]);
    if (c.eye.on && !joined) { joined = true; setTimeout(() => { if (dlg.open) dlg.close(); toast(`${c.name} is connected`); }, 900); }
  };
  const off = Hub.sub(draw);
  dlg.addEventListener("close", () => { off(); dlg.remove(); });
  document.body.append(dlg); dlg.showModal(); show(); draw();
}

function renameCam(c) {
  const name = h("input", { type: "text", maxlength: 40, required: true, value: c.name, "aria-label": "Name of the camera" });
  const dlg = h("dialog", { "aria-label": "Rename camera" }, h("form", { method: "dialog", class: "stack", onsubmit: async e => { e.preventDefault(); try { await Hub.rename(c, name.value); dlg.close(); } catch (err) { toast(err.message, true); } } },
    h("h2", {}, "Name this camera"), h("p", { class: "muted" }, "History shows this name, for example \"Waterhole\" or \"North gate\"."), name, h("div", { class: "row end" }, h("button", { class: "btn ghost", type: "button", onclick: () => dlg.close() }, "Cancel"), h("button", { class: "btn", type: "submit" }, "Save name"))));
  dlg.addEventListener("close", () => dlg.remove());
  document.body.append(dlg); dlg.showModal(); name.select();
}
function removeCam(c) {
  const go = () => Hub.remove(c).catch(e => toast(e.message, true));
  if (c.state !== "connected") { go(); return; }
  const dlg = h("dialog", { "aria-label": "Remove camera" }, h("form", { method: "dialog", class: "stack" }, h("h2", {}, `Remove ${c.name}?`), h("p", { class: "muted" }, "The phone stops sending its picture. What it has seen stays in History."),
    h("div", { class: "row end" }, h("button", { class: "btn ghost", value: "cancel" }, "Keep it"), h("button", { class: "btn danger-btn", value: "remove" }, "Remove"))));
  dlg.addEventListener("close", () => { dlg.remove(); if (dlg.returnValue === "remove") go(); });
  document.body.append(dlg); dlg.showModal();
}
