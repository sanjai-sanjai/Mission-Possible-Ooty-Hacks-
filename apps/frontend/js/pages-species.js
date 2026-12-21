/* Tab 11: Species info - fact sheets for the species the models were built to recognise. Facts come with their
   source; anything without a source says "Not available". */
"use strict";

PAGES.species = {
  title: "Species info",
  async render(root, arg) {
    if (arg) return speciesDetail(root, Number(arg));
    root.append(h("h1", {}, "Species info"),
      h("p", { class: "lede" }, "The species the ECHOES models can name, most important first (threatened, then endemic, then most observed). " +
        "Photos and sound samples are licensed dataset files shown with their credit. Fields without a sourced fact say \"Not available\"."));
    const q = h("input", { type: "search", placeholder: "Search common or scientific name, or family…", "aria-label": "Search species" });
    const chips = h("div", { class: "row", role: "group", "aria-label": "Category" });
    const list = h("div");
    root.append(h("div", { class: "row filters" }, q, chips), list);
    let catSel = "", timer = null, cats = null;
    const load = () => section(list, async () => {
      const p = new URLSearchParams();
      if (q.value.trim()) p.set("q", q.value.trim());
      if (catSel) p.set("category", catSel);
      const d = await API.get(`/api/species-info?${p}`);
      if (d.missing) return empty("The species fact sheet has not been built yet.", "Run <code>python -m echoes species-info</code>.");
      if (!cats) {
        cats = d.categories;
        const mk = (v, l) => h("button", { class: "chip filter" + (catSel === v ? " on" : ""), type: "button", "aria-pressed": String(catSel === v),
          onclick: () => { catSel = v; chips.querySelectorAll("button").forEach(b => { const on = b.dataset.v === v; b.classList.toggle("on", on); b.setAttribute("aria-pressed", String(on)); }); load(); }, "data-v": v }, l);
        chips.replaceChildren(mk("", "All"), ...cats.map(c => mk(c, c)));
      }
      const out = [];
      if (d.overrides_error) out.push(h("div", { class: "note warn" }, d.overrides_error));
      if (!d.items.length) out.push(empty("No species match."));
      else out.push(h("div", { class: "species-grid" }, d.items.map(s => h("a", { class: "sp-card" + (s.marked_dangerous ? " is-danger" : ""), href: `#/species/${s.taxon_id}` },
        h("div", { class: "img" }, s.image_url ? h("img", { src: s.image_url, alt: `${s.common_name}`, loading: "lazy" }) : h("span", {}, "no licensed image")),
        h("div", { class: "meta" }, h("b", {}, s.common_name), h("i", { class: "faint" }, s.scientific_name),
          h("div", { class: "row small" }, h("span", { class: "chip" }, s.category), iucnChip(s.conservation_status), s.endemic ? h("span", { class: "chip" }, "endemic") : null,
            dangerBadge(s.marked_dangerous)),
          h("div", { class: "faint" }, [s.recognised_by.image ? "photo model" : null, s.recognised_by.audio ? "sound model" : null].filter(Boolean).join(" · ") +
            (s.visits ? ` · ${s.visits} visit(s)` : "")))))));
      out.push(h("p", { class: "faint" }, `${d.items.length} species · ${d.sort || ""} · built ${fmt.dt(d.created)}`));
      return out;
    }, "Loading species…");
    q.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(load, 250); });
    load();
  },
};

const IUCN_NAME = { LC: "Least concern", NT: "Near threatened", VU: "Vulnerable", EN: "Endangered", CR: "Critically endangered", EW: "Extinct in the wild", EX: "Extinct", DD: "Data deficient" };
function iucnChip(s) {
  if (!s || s === NA) return h("span", { class: "chip" }, "IUCN: Not available");
  const cls = ["VU", "EN", "CR"].includes(s) ? "bad" : s === "NT" ? "warn" : "ok";
  return h("span", { class: `chip ${cls}`, title: IUCN_NAME[s] || s }, `IUCN ${s}`);
}
function fact(v) { return v == null || v === "" ? NA : v; }

async function speciesDetail(root, id) {
  root.append(h("a", { href: "#/species", class: "small" }, "← Species info"));
  let s;
  try { s = await API.get(`/api/species-info/${id}`); }
  catch (e) { root.append(e.status === 404 ? empty("This species is not in the models' label sets.") : errorBox(e)); return; }
  const img = s.image ? h("figure", { class: "sp-figure" }, h("img", { src: s.image_url, alt: s.common_name }),
    h("figcaption", { class: "faint" }, `${s.image.credit || "credit not recorded"} · ${String(s.image.license).toUpperCase()} · `, h("a", { href: s.image.source_url, target: "_blank", rel: "noopener" }, s.image.source))) :
    h("div", { class: "state" }, "No licensed image available");
  const desc = h("div", { class: "stack" }, h("p", {}, fact(s.description)),
    s.wikipedia ? h("div", { class: "faint" }, "Description from ", h("a", { href: s.wikipedia.url, target: "_blank", rel: "noopener" }, `Wikipedia: ${s.wikipedia.title}`), " (CC BY-SA 4.0).") : null);
  const sound = h("div", { class: "stack" }, h("div", {}, fact(s.sound)));
  if (s.sound_sample) sound.append(h("audio", { controls: true, preload: "none", src: s.sound_url }),
    h("div", { class: "faint" }, `Sample: ${s.sound_sample.credit || "credit not recorded"} · ${String(s.sound_sample.license).toUpperCase()} · `, h("a", { href: s.sound_sample.source_url, target: "_blank", rel: "noopener" }, s.sound_sample.source)));
  root.append(h("div", { class: "row between" }, h("div", {}, h("h1", {}, s.common_name), h("div", { class: "row" }, h("i", { class: "muted" }, s.scientific_name), iucnChip(s.conservation_status),
    s.endemic ? h("span", { class: "chip" }, "endemic") : null, dangerBadge(s.marked_dangerous)))),
    h("div", { class: "grid g2" }, card(null, img), card("About", h("div", { class: "stack" }, desc, kv({
      "Common name": fact(s.common_name), "Scientific name": fact(s.scientific_name), "Category": fact(s.category),
      "Family": fact(s.family), "Order": fact(s.order),
      "Conservation status": s.conservation_status && s.conservation_status !== NA ? `${IUCN_NAME[s.conservation_status] || s.conservation_status} (${s.conservation_source || "source not recorded"})` : NA,
      "Recognised by": [s.recognised_by.image ? "photo model" : null, s.recognised_by.audio ? "sound model" : null].filter(Boolean).join(", ") || NA })))),
    h("div", { class: "grid g2" },
      card("Field guide", kv({ "Habitat": fact(s.habitat), "Diet": fact(s.diet), "Activity time": fact(s.activity_time), "Features": fact(s.features) })),
      card("Safety", h("div", { class: "stack" }, kv({ "Danger level": fact(s.danger_level), "Safety advice": fact(s.safety_advice),
        "Alarm": s.marked_dangerous ? "Marked dangerous in the Alerts tab: the live camera sounds an alarm for this species" : "Not marked dangerous (change in the Alerts tab)" })))),
    card("Sound", sound));
  if (s.activity_detail) root.append(h("p", { class: "faint" }, `Activity time: ${s.activity_detail.note} (n = ${s.activity_detail.n}).`));
  const vbox = h("div");
  root.append(card(`History visits (${s.visits})`, vbox, h("a", { href: "#/history", class: "small" }, "History →")));
  section(vbox, async () => {
    const d = await API.get(`/api/visits?taxon_id=${id}&size=12`);
    return d.items.length ? h("div", { class: "folders" }, d.items.map(folderCard)) : empty("No visits of this species yet.");
  });
  root.append(card("Sources", h("ul", { class: "sources" }, (s.sources || []).map(x => h("li", {}, h("b", {}, x.field), ": ", x.url ? h("a", { href: x.url, target: "_blank", rel: "noopener" }, x.source) : x.source))),
    h("span", { class: "faint" }, "Add sourced facts in data/species_info_overrides.json")));
}
