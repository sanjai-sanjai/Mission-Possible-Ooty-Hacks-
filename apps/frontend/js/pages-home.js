/* Home: one real result, the features worth showing first, and the latest sightings. */
"use strict";

/* the pond photo and exactly what ECHOES answered for it (boxes are x, y, width, height as fractions of the picture) */
const POND = {
  boxes: [["Peafowl 1", [0.0322, 0.6705, 0.1789, 0.1825]], ["Chital 1", [0.3992, 0.4593, 0.1906, 0.3092]], ["Chital 2", [0.7092, 0.6037, 0.0951, 0.1731], "below"],
    ["Peafowl 2", [0.6681, 0.4842, 0.1181, 0.0936]], ["Peafowl 3", [0.7575, 0.4691, 0.0783, 0.0977], "right"], ["Not sure", [0.8579, 0.0941, 0.0213, 0.0451], "unsure"]],
};
const TIGER_BOX = [0.2367, 0.1774, 0.6274, 0.6452];  // the real result: Tiger, over 99%
function tagBox(label, [x, y, w, hh], cls = "", i = 0) {
  return h("div", { class: `tagbox ${cls}`, style: { left: `${100 * x}%`, top: `${100 * y}%`, width: `${100 * w}%`, height: `${100 * hh}%` } }, h("span", {}, label));
}

PAGES.overview = {
  title: "Home", async render(root) {
    const knows = h("p", { class: "faint" });
    const hero = h("section", { class: "hero play" },
      h("div", {}, h("h1", {}, "Which animal is that?"),
        h("p", { class: "lede" }, "Show ECHOES a photo, a video or a sound from the Western Ghats. It names the animals, counts them, and says so when it is not sure."),
        h("div", { class: "row" }, h("a", { class: "btn big", href: "#/lab" }, "Identify an animal"), h("a", { class: "btn ghost big", href: "#/live" }, "Open live camera")), knows),
      h("figure", {}, h("div", { class: "hero-pic" }, h("img", { src: "img/pond.jpg", width: 1254, height: 706, alt: "A forest pond with two chital and three peafowl, each marked by ECHOES" }),
        POND.boxes.map((b, i) => { const t = tagBox(...b); t.style.setProperty("--i", i); return t; })),
      h("figcaption", {}, h("b", {}, "A real answer: 3 Indian Peafowl, 2 Chital, 1 not sure"), h("span", {}, "Photo: Santulan Mahanta, CC BY 2.0"))));
    const spot = h("div"), also = h("div"), latest = h("div");
    root.append(hero, spot, also, latest, h("details", { class: "credits" }, h("summary", {}, "Picture credits"), h("ul", {},
      h("li", {}, h("a", { href: "https://commons.wikimedia.org/wiki/File:Chital_deer,_India_2014-01-12.jpg", target: "_blank", rel: "noopener" }, "Chital deer, India"), " by Santulan Mahanta, CC BY 2.0. Boxes added by ECHOES."),
      h("li", {}, "Tiger at Mudumalai by Timothy A. Gonsalves, CC BY-SA 4.0. Cropped, box added by ECHOES."),
      h("li", {}, h("a", { href: "https://cloudless.eox.at", target: "_blank", rel: "noopener" }, "EOxCloudless"), " by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2025), CC BY-NC-SA 4.0."))));

    API.get("/api/supported-species").then(d => { knows.textContent = `Knows ${d.items.filter(s => s.image).length} species by sight and ${d.items.filter(s => s.audio).length} by sound.`; }).catch(() => {});
    API.get("/api/ghost/summary").then(r => spot.replaceWith(homeGhost(r))).catch(() => spot.remove());
    homeAlso(also);
    API.get("/api/history?size=4").then(d => { if (d.items.length) latest.replaceWith(h("section", { class: "block" }, h("div", { class: "block-head" }, h("h2", {}, "Latest sightings"), h("a", { href: "#/history" }, "Open History")),
      h("div", { class: "pics" }, d.items.map(historyCard)))); }).catch(() => {});
  },
};

/* every dot is one real loss; the filled ones are those the recorders did not show */
function homeGhost(r) {
  const all = r.headline.all.GENUINE_LOSS, hid = r.headline.hidden_losses.all;
  return h("section", { class: "spot", "aria-labelledby": "spot-h" },
    h("div", {}, h("h2", { id: "spot-h" }, `${fmt.n(hid)} of ${fmt.n(all)} losses were hidden`),
      h("p", {}, "Forest recorders make mistakes. They can keep reporting an animal that is already gone. Ghost Lens finds these hidden losses and shows the field team where to check first."),
      h("a", { class: "btn", href: "#/ghost" }, "Open Ghost Lens")),
    h("div", {}, h("div", { class: "dots", role: "img", "aria-label": `${hid} hidden losses out of ${all}` }, Array.from({ length: all }, (_, i) => h("i", { class: i < hid ? "hid" : null }))),
      h("div", { class: "dots-key" }, h("span", {}, h("i", { class: "hid" }), h("span", {}, "Still reported, but gone")), h("span", {}, h("i"), h("span", {}, "Silent and gone"))),
      h("p", { style: { fontSize: "14.5px", marginTop: "12px", maxWidth: "none" } }, "One dot is one species lost from one monitoring site, by our best estimate.")));
}

function homeAlso(box) {
  const four = h("div", { class: "four" });
  box.replaceWith(h("section", { class: "also", "aria-label": "More to explore" },
    h("a", { href: "#/map" }, h("div", { class: "pic" }, h("img", { src: "img/map.jpg", alt: "", loading: "lazy" })), h("h3", {}, "3D map"), h("p", {}, "Fly over the real mountains and see where each animal was found.")),
    h("a", { href: "#/live" }, h("div", { class: "pic" }, h("img", { src: "img/tiger.jpg", alt: "", loading: "lazy" }), tagBox("Tiger", TIGER_BOX)), h("h3", {}, "Danger alarm"), h("p", {}, "The live camera sounds an alarm the moment it sees a dangerous animal.")),
    h("a", { href: "#/discovery" }, h("div", { class: "pic" }, four), h("h3", {}, "Unknown patterns"), h("p", {}, "Animals that match no known species are grouped for an expert to study."))));
  API.get("/api/clusters?modality=image").then(d => {
    const pics = realGroups(d.clusters, "image").flatMap(c => c.samples.slice(0, 1)).slice(0, 4);
    four.replaceChildren(...pics.map(u => h("span", {}, h("img", { src: u, alt: "", loading: "lazy" }))));
  }).catch(() => {});
}
