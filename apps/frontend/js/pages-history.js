/* Tab 9: History - one folder per live visit or uploaded video, with all its files and results. */
"use strict";

PAGES.history = {
  title: "History",
  async render(root, arg) {
    if (arg) return historyDetail(root, decodeURIComponent(arg));
    root.append(h("h1", {}, "History"),
      h("p", { class: "lede" }, "Every live-camera visit and uploaded video is saved as a folder named after the species and arrival time " +
        "(for example Indian-Peafowl_2026-12-19_18-42-10, or Unidentified_… when no species was named). Records are kept across restarts."));
    const q = h("input", { type: "search", placeholder: "Search species, folder or file name…", "aria-label": "Search History" });
    const sort = h("select", { "aria-label": "Sort" }, [["newest", "Newest first"], ["oldest", "Oldest first"], ["species", "Species A–Z"], ["confidence", "Highest confidence"], ["duration", "Longest"]].map(([v, l]) => h("option", { value: v }, l)));
    const source = h("select", { "aria-label": "Source" }, [["", "Live and uploads"], ["live", "Live camera"], ["upload", "Uploads"]].map(([v, l]) => h("option", { value: v }, l)));
    const danger = h("select", { "aria-label": "Danger" }, [["", "All species"], ["true", "Dangerous only"]].map(([v, l]) => h("option", { value: v }, l)));
    const species = h("select", { "aria-label": "Species" }, h("option", { value: "" }, "Any species"));
    const from = h("input", { type: "date", "aria-label": "From date" }), to = h("input", { type: "date", "aria-label": "To date" });
    const list = h("div"), pager = h("div", { class: "row end" });
    root.append(h("div", { class: "row filters" }, q, sort, source, danger, species, h("label", { class: "inline" }, "From", from), h("label", { class: "inline" }, "To", to)), list, pager);
    API.get("/api/species-info").then(d => d.items.forEach(s => species.append(h("option", { value: s.taxon_id }, s.common_name !== "Not available" ? s.common_name : s.scientific_name)))).catch(() => {});
    let page = 1, timer = null;
    const load = () => section(list, async () => {
      const p = new URLSearchParams({ sort: sort.value, page, size: 24 });
      if (q.value.trim()) p.set("q", q.value.trim());
      if (source.value) p.set("source", source.value);
      if (danger.value) p.set("danger", danger.value);
      if (species.value) p.set("taxon_id", species.value);
      if (from.value) p.set("date_from", new Date(from.value + "T00:00:00").toISOString());
      if (to.value) p.set("date_to", new Date(to.value + "T23:59:59").toISOString());
      const d = await API.get(`/api/visits?${p}`);
      pager.replaceChildren(
        h("span", { class: "faint" }, `${d.total} folder(s)`),
        h("button", { class: "btn small ghost", type: "button", disabled: page <= 1, onclick: () => { page--; load(); } }, "Previous"),
        h("button", { class: "btn small ghost", type: "button", disabled: page * d.size >= d.total, onclick: () => { page++; load(); } }, "Next"));
      if (!d.items.length) return empty(d.total === 0 && !q.value && !source.value && !danger.value && !species.value ? "No visits yet." : "No folders match these filters.",
        "Turn on the <a href='#/live'>Live camera</a> or upload a video there.");
      return h("div", { class: "folders" }, d.items.map(v => folderCard(v, load)));
    }, "Loading History…");
    q.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => { page = 1; load(); }, 300); });
    [sort, source, danger, species, from, to].forEach(el => el.addEventListener("change", () => { page = 1; load(); }));
    load();
    const t = setInterval(() => { if (location.hash === "#/history") load(); }, 20000);
    root._cleanup = () => clearInterval(t);
  },
};

function folderCard(v, onDeleted) {
  const name = spName(v) || (v.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN" ? "Unfamiliar pattern" : "Unidentified");
  const del = h("button", { class: "btn small ghost danger", type: "button", title: `Delete ${v.folder}`, style: { marginLeft: "auto" },
    onclick: e => { e.preventDefault(); e.stopPropagation(); confirmDelete(v, onDeleted); } }, "Delete");
  return h("a", { class: "folder" + (v.danger ? " is-danger" : ""), href: `#/history/${encodeURIComponent(v.id)}` },
    h("div", { class: "img" }, v.screenshot ? h("img", { src: v.screenshot, alt: "", loading: "lazy", onerror: e => { e.target.replaceWith(h("span", {}, "screenshot needs a researcher key")); } }) : h("span", {}, v.status === "uploaded" ? "not analysed" : "no screenshot")),
    h("div", { class: "meta" },
      h("div", { class: "fname mono", title: v.folder }, "📁 ", v.folder),
      h("b", {}, name),
      h("div", { class: "small muted" }, `🕒 ${v.source === "live" ? "Found" : "Uploaded"} ${fmt.dt(v.started_at)}`),
      h("div", { class: "small muted" }, v.lat != null && v.lon != null ? `📍 ${v.lat.toFixed(4)}, ${v.lon.toFixed(4)}` : "📍 Location not set"),
      h("div", { class: "row small" }, h("span", {}, v.duration_s != null ? fmtSec(v.duration_s) : "—"), h("span", {}, `conf. ${conf(v.confidence)}`)),
      h("div", { class: "row" }, sourceBadge(v.source), dangerBadge(v.danger), v.status !== "completed" ? statusChip(v.status) : null,
        v.needs_review ? h("span", { class: "chip warn" }, "needs review") : null, del)));
}

async function historyDetail(root, id) {
  root.append(h("a", { href: "#/history", class: "small" }, "← History"));
  const head = h("div"), stepsBox = h("div"), resBox = h("div"), files = h("div"), liveBox = h("div");
  root.append(head, stepsBox, resBox, liveBox, files);
  let v;
  try { v = await API.get(`/api/visits/${encodeURIComponent(id)}`); }
  catch (e) { root.append(e.status === 404 ? empty("This History folder no longer exists.") : errorBox(e)); return; }
  const retry = async steps => {
    try { await API.json(`/api/visits/${id}/retry`, steps ? { steps } : {}); toast("Retrying…"); follow(); }
    catch (e) { toast(e.status === 403 ? "Retrying needs a researcher key" : e.message, true); }
  };
  const draw = vv => {
    v = vv;
    const name = spName(v) || (v.decision === "UNFAMILIAR_BIOLOGICAL_PATTERN" ? "Unfamiliar pattern" : "Unidentified");
    const dl = h("a", { class: "btn small ghost", href: v.file_token ? `/api/visits/${encodeURIComponent(v.id)}/download?t=${encodeURIComponent(v.file_token)}` : "#",
      onclick: e => { if (!v.file_token) { e.preventDefault(); toast("Downloading needs a researcher key", true); } } }, "Download folder (.zip)");
    const del = h("button", { class: "btn small ghost danger", type: "button", onclick: () => confirmDelete(v) }, "Delete…");
    head.replaceChildren(h("div", { class: "row between" },
      h("div", {}, h("h1", { class: "mono folder-title" }, "📁 ", v.folder), h("div", { class: "row" }, h("b", {}, name), sourceBadge(v.source), dangerBadge(v.danger), statusChip(v.status))),
      h("div", { class: "row" }, ["failed", "interrupted"].includes(v.status) ? h("button", { class: "btn small", type: "button", onclick: () => retry() }, "Retry") : null,
        v.status === "uploaded" ? h("button", { class: "btn small", type: "button", onclick: async () => { try { await API.post(`/api/visits/${id}/analyse`); follow(); } catch (e) { toast(e.message, true); } } }, "Analyse video") : null,
        dl, del)),
      v.error ? h("div", { class: "note warn" }, v.error) : "");
    stepsBox.replaceChildren(card("Processing steps", renderSteps(v, ["processing"].includes(v.status) ? null : retry)));
    resBox.replaceChildren(renderVisitResult(v));
    const dets = (v.live || {}).detections || [];
    liveBox.replaceChildren(dets.length ? card(`Live detections (${dets.length})`, table([
      { label: "Time", render: d => fmt.dt(d.t) }, { label: "Result", render: d => d.decision === "KNOWN_SPECIES" ? (d.common || d.species) : CAT_LABEL[d.decision] || "—" },
      { label: "Confidence", num: true, render: d => conf(d.confidence) }], dets.slice(-200).reverse())) : "");
    files.replaceChildren(card(`Files in this folder (${(v.files || []).length})`, (v.files || []).length ? table([
      { label: "File", render: f => v.file_token || f.path.startsWith("artefacts/") ? h("a", { href: visitFile(v, f.path, !f.path.startsWith("artefacts/")), target: "_blank", rel: "noopener" }, f.path) : f.path },
      { label: "Size", num: true, render: f => fmtBytes(f.bytes) }], v.files) : empty("No files.")));
  };
  const follow = async () => {
    let last = "";
    try {
      await pollVisit(id, vv => { const k = JSON.stringify([vv.status, vv.steps, vv.folder]); if (k !== last) { last = k; draw(vv); } },
        () => location.hash.startsWith(`#/history/${id}`) || location.hash.startsWith(`#/history/${encodeURIComponent(id)}`));
    } catch (e) { if (e.status === 404) root.replaceChildren(empty("This History folder no longer exists.")); }
  };
  draw(v);
  if (["processing", "recording"].includes(v.status)) follow();
}

function confirmDelete(v, onDone) {
  const dlg = h("dialog", { class: "confirm" }, h("form", { method: "dialog", class: "stack" },
    h("h3", {}, "Delete this History folder?"),
    h("p", {}, "This permanently deletes ", h("b", { class: "mono" }, v.folder), " and every file in it (video, screenshot, frames, audio, results). This cannot be undone."),
    v.observation_id ? h("p", { class: "faint" }, `The analysed multimodal record ${v.observation_id} in tabs 1–7 is kept.`) : "",
    h("div", { class: "row end" }, h("button", { class: "btn ghost", value: "cancel" }, "Cancel"), h("button", { class: "btn danger-btn", value: "delete" }, "Delete permanently"))));
  document.body.append(dlg);
  dlg.addEventListener("close", async () => {
    if (dlg.returnValue === "delete") {
      try { await API.req(`/api/visits/${encodeURIComponent(v.id)}`, { method: "DELETE" }); toast("Folder deleted"); if (onDone) onDone(); else location.hash = "#/history"; }
      catch (e) { toast(e.status === 403 || e.status === 401 ? "Deleting needs a researcher key" : e.message, true); }
    }
    dlg.remove();
  });
  dlg.showModal();
}
