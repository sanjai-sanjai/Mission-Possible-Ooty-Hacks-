/* Species: the animals the models can name. Facts come from the fact sheet; a missing fact is left out. */
"use strict";

const IUCN_NAME = { LC: "Least concern", NT: "Near threatened", VU: "Vulnerable", EN: "Endangered", CR: "Critically endangered", EW: "Extinct in the wild", EX: "Extinct", DD: "Not enough data" };
const IUCN_CLASS = { VU: "bad", EN: "bad", CR: "bad", NT: "warn", LC: "ok" };
const has = v => v != null && v !== "" && v !== NA;

PAGES.species = {
  title: "Species", async render(root, arg) {
    if (arg) return speciesDetail(root, Number(arg));
    const all = await API.get("/api/species-info");
    if (all.missing) { root.append(h("h1", {}, "Species"), empty("The species list has not been built yet.")); return; }
    const q = h("input", { type: "search", placeholder: "Search by name", "aria-label": "Search species" }), list = h("div");
    let kind = "";
    const draw = () => {
      const s = q.value.trim().toLowerCase(), rows = all.items.filter(x => (!kind || x.category === kind) && (!s || `${x.common_name} ${x.scientific_name} ${x.family}`.toLowerCase().includes(s)));
      list.replaceChildren(rows.length ? h("div", { class: "pics" }, rows.map(speciesCard)) : empty("No species matches."));
    };
    q.oninput = draw;
    root.append(h("h1", {}, "Species"), h("p", { class: "lede" }, `The ${all.items.length} animals ECHOES can name.`),
      h("div", { class: "filters" }, segment([["", "All"], ...all.categories.map(c => [c, c])], "", v => { kind = v; draw(); }, "Kind of animal"), q), list);
    draw();
  },
};
function speciesCard(s) {
  return picCard({ href: `#/species/${s.taxon_id}`, img: s.image_url, title: has(s.common_name) ? s.common_name : s.scientific_name, danger: s.marked_dangerous,
    lines: [h("i", {}, s.scientific_name), ["VU", "EN", "CR"].includes(s.conservation_status) ? h("span", { class: "chip bad", style: { marginTop: "5px" } }, IUCN_NAME[s.conservation_status]) : null] });
}

function creditLine(x) {
  const c = x.credit || "Credit not recorded", m = /^\(c\) (.+), some rights reserved \((.+)\)$/.exec(c);   // iNaturalist's own wording, said once
  return h("span", {}, m ? `${m[1]}, ${m[2]}, ` : `${c}, ${String(x.license || "").toUpperCase()}, `, x.source_url ? h("a", { href: x.source_url, target: "_blank", rel: "noopener" }, x.source || "source") : x.source);
}

async function speciesDetail(root, id) {
  root.append(backLink("#/species", "Species"));
  let s;
  try { s = await API.get(`/api/species-info/${id}`); } catch (e) { root.append(e.status === 404 ? empty("ECHOES does not know this species.") : errorBox(e)); return; }
  const cs = s.conservation_status, visits = await API.get(`/api/visits?taxon_id=${id}&size=8`).catch(() => ({ items: [], total: 0 }));
  root.append(h("section", { class: "answer" },
    h("figure", { class: "sp-photo" }, s.image ? h("img", { src: s.image_url, alt: s.common_name }) : h("div", { class: "state" }, "No photo with a free licence was found."), s.image ? h("figcaption", {}, creditLine(s.image)) : null),
    h("div", { class: "side-col" }, h("div", {}, s.marked_dangerous ? h("div", { style: { marginBottom: "10px" } }, dangerBadge(true)) : null, h("h1", { class: "name" }, has(s.common_name) ? s.common_name : s.scientific_name), h("div", { class: "sci" }, s.scientific_name)),
      h("div", { class: "row" }, has(cs) ? h("span", { class: `chip ${IUCN_CLASS[cs] || ""}` }, IUCN_NAME[cs] || cs) : null, s.endemic ? h("span", { class: "chip" }, "Found only in this region") : null),
      has(s.description) ? h("p", {}, s.description) : null, s.wikipedia ? h("p", { class: "faint" }, "Text from ", h("a", { href: s.wikipedia.url, target: "_blank", rel: "noopener" }, `Wikipedia: ${s.wikipedia.title}`), ", CC BY-SA 4.0") : null,
      s.sound_sample ? h("div", { class: "stack" }, h("audio", { controls: true, preload: "none", src: s.sound_url, "aria-label": `Sound of ${s.common_name}` }), h("p", { class: "faint" }, "Sound: ", creditLine(s.sound_sample))) : null,
      facts([["Family", s.family], ["Lives in", s.habitat], ["Eats", s.diet], ["Active", s.activity_time], ["Looks", s.features], ["Danger", s.danger_level], ["Stay safe", s.safety_advice],
        ["Recognised by", joinAnd([s.recognised_by.image ? "photo" : null, s.recognised_by.audio ? "sound" : null].filter(Boolean))]]),
      h("div", { class: "row" }, h("a", { class: "btn ghost", href: `#/map/ghats?species=${id}` }, icon("map", "sm"), "Show on the map")))));
  if (visits.items.length) root.append(block("Seen here", h("div", { class: "pics" }, visits.items.map(v => historyCard({ link: `#/history/${enc(v.id)}`, image: v.screenshot, kind: v.source === "live" ? "camera" : "video", at: v.started_at, common: v.common, species: v.species, danger: v.danger, place: v.place, status: v.status, decision: v.decision })))));
  if ((s.sources || []).length) root.append(h("div", { class: "folds" }, fold("Sources", h("ul", { class: "sources" }, s.sources.map(x => h("li", {}, `${x.field}: `, x.url ? h("a", { href: x.url, target: "_blank", rel: "noopener" }, x.source) : x.source))))));
}
