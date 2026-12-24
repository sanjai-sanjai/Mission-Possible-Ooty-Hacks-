/* View 1 of the Ecological map: the real Western Ghats in 3D (MapLibre GL JS, loaded only when this view opens).
   Real places only: nothing from the Ghost Lens dataset is ever drawn here, because that dataset has no coordinates.
   Threatened species arrive from the server already moved to the 0.2-degree grid while "Safe locations" is on. */
"use strict";

const Map3DReal = (() => {
  const BOX = { w: 72.5, s: 8, e: 80.5, n: 21.5 };  // the study area of the ecological models
  const FAR = { center: [77.4, 13.6], zoom: 4.9, pitch: 0, bearing: 0 };
  const HOME = { center: [76.62, 11.22], zoom: 9.25, pitch: 70, bearing: -18 };
  const PLACES = [["Nilgiris", { center: [76.7, 11.4], zoom: 10, pitch: 66, bearing: -25 }], ["Anamalai", { center: [76.98, 10.3], zoom: 10, pitch: 66, bearing: 15 }],
    ["Agasthyamalai", { center: [77.25, 8.65], zoom: 10.2, pitch: 66, bearing: -30 }], ["Coorg", { center: [75.75, 12.33], zoom: 10, pitch: 64, bearing: 25 }],
    ["Goa Ghats", { center: [74.25, 15.4], zoom: 9.8, pitch: 64, bearing: 20 }]];
  const AWS = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png";
  const SAT = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2025_3857/default/g/{z}/{y}/{x}.jpg";
  const TERRAIN_CREDIT = '<a href="https://github.com/tilezen/joerd/blob/master/docs/attribution.md" target="_blank" rel="noopener">Terrain Tiles</a> (SRTM and others, courtesy of USGS; ETOPO1, NOAA)';
  const CREDIT = `<a href="https://cloudless.eox.at" target="_blank" rel="noopener">EOxCloudless https://cloudless.eox.at</a> by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2025), non-commercial use, CC BY-NC-SA 4.0 · ${TERRAIN_CREDIT} · <a href="https://openfreemap.org" target="_blank" rel="noopener">OpenFreeMap</a> <a href="https://www.openmaptiles.org/" target="_blank" rel="noopener">© OpenMapTiles</a> Data from <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> · <a href="https://maplibre.org/" target="_blank" rel="noopener">MapLibre</a>`;
  const RADIUS_KM = 15.7;  // half the diagonal of a 0.2-degree cell: the true place is always inside the circle
  const inBox = ([lon, lat]) => lon >= BOX.w && lon <= BOX.e && lat >= BOX.s && lat <= BOX.n;
  const fc = features => ({ type: "FeatureCollection", features });

  function circle([lon, lat], km) {
    const pts = [];
    for (let i = 0; i <= 72; i++) { const a = i / 72 * 2 * Math.PI; pts.push([lon + km / (111.32 * Math.cos(lat * Math.PI / 180)) * Math.cos(a), lat + km / 110.57 * Math.sin(a)]); }
    return { type: "Polygon", coordinates: [pts] };
  }

  /* The mountains of the study area are saved on this computer, so they are read from here even when there is internet: the
     map is there at once, also on a slow line, and only the satellite pictures have to travel. */
  function savedTerrain(pack) {
    if (!pack.available) return () => undefined;
    const [w, s, e, n] = pack.bounds, at = (lon, lat, z) => { const k = 2 ** z; return [Math.floor((lon + 180) / 360 * k), Math.floor((1 - Math.asinh(Math.tan(lat * Math.PI / 180)) / Math.PI) / 2 * k)]; };
    return url => {
      const m = /\/terrarium\/(\d+)\/(\d+)\/(\d+)\.png$/.exec(url); if (!m) return;
      const [z, x, y] = m.slice(1).map(Number); if (z < pack.minzoom || z > pack.maxzoom) return;
      const [x0, y1] = at(w, s, z), [x1, y0] = at(e, n, z);
      if (x >= x0 && x <= x1 && y >= y0 && y <= y1) return { url: `${location.origin}/api/map/terrain/${z}/${x}/${y}.png` };
    };
  }

  function style(online, pack) {
    const dem = online ? { tiles: [AWS], maxzoom: 12 } : { tiles: [`${location.origin}/api/map/terrain/{z}/{x}/{y}.png`], minzoom: pack.minzoom, maxzoom: pack.maxzoom, bounds: pack.bounds };
    const src = () => Object.assign({ type: "raster-dem", encoding: "terrarium", tileSize: 256 }, dem);
    const name = ["coalesce", ["get", "name:en"], ["get", "name:latin"], ["get", "name"]];
    const halo = { "text-halo-color": "rgba(8,12,10,.85)", "text-halo-width": 1.4 };
    const s = {
      version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": online ? "#14303a" : "#17211c" } }],
      sky: { "sky-color": "#5f93b8", "horizon-color": "#e9dcc3", "fog-color": "#cfd6cf", "sky-horizon-blend": .6, "horizon-fog-blend": .7, "fog-ground-blend": .82, "atmosphere-blend": 0 },
    };
    const terrain = online || pack.available;
    if (terrain) { s.sources.dem = src(); s.sources.shade = src(); s.terrain = { source: "dem", exaggeration: 1.5 }; }
    /* the painted relief lies under the satellite pictures, so a place without its picture yet is a mountain, not a hole */
    if (pack.available) s.layers.push({ id: "relief", type: "color-relief", source: "shade", paint: { "color-relief-color": ["interpolate", ["linear"], ["elevation"], -50, "#1c3a46", 0, "#24505a", 5, "#3d5a3f", 400, "#5b7248", 900, "#8a8a55", 1500, "#a88f66", 2200, "#cdbfa3", 2700, "#efe9dc"] } });
    if (online) {
      s.glyphs = "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf";
      s.sources.sat = { type: "raster", tiles: [SAT], tileSize: 256, maxzoom: 14 };
      s.sources.omt = { type: "vector", url: "https://tiles.openfreemap.org/planet" };
      s.layers.push({ id: "sat", type: "raster", source: "sat", paint: { "raster-saturation": .12, "raster-contrast": .06, "raster-fade-duration": 0 } });
    }
    if (terrain) s.layers.push({ id: "hill", type: "hillshade", source: "shade", paint: { "hillshade-exaggeration": online ? .28 : .55, "hillshade-shadow-color": "#0b1512", "hillshade-highlight-color": "#fff3d6", "hillshade-accent-color": "#18261f" } });
    if (online) s.layers.push(
      { id: "state", type: "line", source: "omt", "source-layer": "boundary", filter: ["all", ["==", ["get", "admin_level"], 4], ["!=", ["get", "maritime"], 1]], paint: { "line-color": "#fff", "line-opacity": .35, "line-width": 1, "line-dasharray": [3, 2] } },
      { id: "l-park", type: "symbol", source: "omt", "source-layer": "park", minzoom: 8.5, filter: ["has", "name"], layout: { "text-field": name, "text-font": ["Noto Sans Italic"], "text-size": 11.5, "text-max-width": 8 }, paint: Object.assign({ "text-color": "#bff0c6" }, halo) },
      { id: "l-peak", type: "symbol", source: "omt", "source-layer": "mountain_peak", minzoom: 9, filter: ["has", "name"], layout: { "text-field": ["concat", "▲ ", name, "\n", ["to-string", ["get", "ele"]], " m"], "text-font": ["Noto Sans Regular"], "text-size": 11, "text-anchor": "bottom" }, paint: Object.assign({ "text-color": "#ffe7b8" }, halo) },
      { id: "l-town", type: "symbol", source: "omt", "source-layer": "place", minzoom: 7.5, filter: ["match", ["get", "class"], ["town"], true, false], layout: { "text-field": name, "text-font": ["Noto Sans Regular"], "text-size": 12 }, paint: Object.assign({ "text-color": "#f1f4f1" }, halo) },
      { id: "l-city", type: "symbol", source: "omt", "source-layer": "place", minzoom: 4, filter: ["match", ["get", "class"], ["city"], true, false], layout: { "text-field": name, "text-font": ["Noto Sans Bold"], "text-size": ["interpolate", ["linear"], ["zoom"], 5, 11, 10, 15] }, paint: Object.assign({ "text-color": "#fff" }, halo) },
      { id: "l-state", type: "symbol", source: "omt", "source-layer": "place", minzoom: 3, maxzoom: 7, filter: ["match", ["get", "class"], ["state"], true, false], layout: { "text-field": name, "text-font": ["Noto Sans Italic"], "text-size": 12, "text-transform": "uppercase", "text-letter-spacing": .12 }, paint: Object.assign({ "text-color": "#e6eadf" }, halo) });
    return s;
  }

  /* images made here, so they also work without internet (no font server needed) */
  function clusterImage(id) {  // "cl-<known>-<unfamiliar>-<noise>-<ambiguous>": a ring with the share of each decision
    const n = id.split("-").slice(1).map(Number), total = n.reduce((a, b) => a + b, 0), r = total < 10 ? 16 : total < 40 ? 19 : 23, k = 2, d = r * 2 + 4;
    const c = document.createElement("canvas"); c.width = c.height = d * k; const g = c.getContext("2d"); g.scale(k, k);
    g.fillStyle = "rgba(12,17,14,.90)"; g.beginPath(); g.arc(d / 2, d / 2, r, 0, 7); g.fill();
    let a = -Math.PI / 2; g.lineWidth = 4.5;
    n.forEach((v, i) => { if (!v) return; const b = a + v / total * 2 * Math.PI; g.strokeStyle = CAT_DARK[CATS[i]]; g.beginPath(); g.arc(d / 2, d / 2, r - 2.2, a, b); g.stroke(); a = b; });
    g.fillStyle = "#fff"; g.font = `700 ${total > 99 ? 13 : 14}px system-ui, "Segoe UI", sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(String(total), d / 2, d / 2 + 1);
    return g.getImageData(0, 0, c.width, c.height);
  }
  function areaLabel() {
    const k = 2, c = document.createElement("canvas"); c.width = 116 * k; c.height = 20 * k; const g = c.getContext("2d"); g.scale(k, k);
    g.font = '600 11px system-ui, "Segoe UI", sans-serif'; g.textAlign = "center"; g.textBaseline = "middle"; g.fillStyle = "rgba(12,17,14,.82)"; g.beginPath(); g.roundRect(1, 1, 114, 18, 9); g.fill(); g.fillStyle = "#ffe6a6"; g.fillText("Approximate area", 58, 10.5);
    return g.getImageData(0, 0, c.width, c.height);
  }
  function areaImage(id) {  // "ar-<count>-<decision index>": soft marker for an approximate area
    const [, n, dec] = id.split("-").map(Number), k = 2, w = 44, H = 44;
    const c = document.createElement("canvas"); c.width = w * k; c.height = H * k; const g = c.getContext("2d"); g.scale(k, k);
    const x = w / 2, y = 22, gr = g.createRadialGradient(x, y, 2, x, y, 21);
    gr.addColorStop(0, "rgba(255,209,92,.75)"); gr.addColorStop(.55, "rgba(255,209,92,.35)"); gr.addColorStop(1, "rgba(255,209,92,0)");
    g.fillStyle = gr; g.beginPath(); g.arc(x, y, 21, 0, 7); g.fill();
    M3.shape(g, CATS[dec], x, y, 9); g.fillStyle = CAT_DARK[CATS[dec]]; g.fill(); g.lineWidth = 2; g.strokeStyle = "#ffe6a6"; g.setLineDash([3, 2]); g.stroke(); g.setLineDash([]);
    g.textAlign = "center"; g.textBaseline = "middle";
    if (n > 1) { g.fillStyle = "#fff"; g.font = '700 11px system-ui, "Segoe UI", sans-serif'; g.fillText(String(n), x, y + .5); }
    return g.getImageData(0, 0, c.width, c.height);
  }

  /* the habitat picture has rows of equal latitude; the map needs rows of equal Mercator height, so redraw row by row */
  async function warp(url, bounds) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`habitat picture: error ${r.status}`);
    const im = await createImageBitmap(await r.blob()), H = im.height * 2, c = document.createElement("canvas"); c.width = im.width; c.height = H;
    const g = c.getContext("2d"), [[s], [n]] = bounds, m = lat => Math.asinh(Math.tan(lat * Math.PI / 180)), inv = y => Math.atan(Math.sinh(y)) * 180 / Math.PI;
    for (let y = 0; y < H; y++) { const lat = inv(m(n) + (m(s) - m(n)) * (y + .5) / H); g.drawImage(im, 0, Math.min(im.height - 1, Math.max(0, (n - lat) / (n - s) * im.height - .5)), im.width, 1, 0, y, im.width, 1); }
    im.close?.();
    return c.toDataURL();
  }

  async function create(host, ctx, opts = {}) {
    M3.css("vendor/maplibre/maplibre-gl.css");
    let online = !ctx.offline && navigator.onLine;
    const answers = online ? M3.online() : null;   // asked now, used later: the map does not wait for the answer
    const got = await Promise.all([M3.script("vendor/maplibre/maplibre-gl.js"), API.get("/api/map/terrain").catch(() => ({ available: false })),
      API.get("/api/species-info").catch(() => ({ items: [] })), API.get(`/api/map/observations?safe=${ctx.state.safe ? 1 : 0}`)]);
    const pack = got[1], info = got[2]; let data = got[3];
    const S = ctx.state, species = new Map(info.items.map(s => [String(s.taxon_id), s])), reduced = M3.reduced();
    /* haze colour behind the map, so a gap at the far edge of the terrain is not a black line */
    const box = h("div", { style: { position: "absolute", inset: 0, background: "#cfcabc" } });
    host.append(box);
    const hidden = new Set(); let gone = false, suit = null, suitTurn = 0, opacity = .55, satErrors = 0;
    if (S.species && !data.features.some(f => String(f.properties.taxon_id) === S.species) && !species.has(S.species)) S.species = "";

    const map = new maplibregl.Map({
      container: box, style: style(online, pack), ...FAR, maxPitch: 78, minZoom: online ? 3 : 5, maxZoom: online ? 15 : 11.5,
      transformRequest: savedTerrain(pack), attributionControl: false, pixelRatio: ctx.low ? 1 : Math.min(devicePixelRatio || 1, 1.5), fadeDuration: 0, maxTileCacheSize: 60, refreshExpiredTiles: false,
      canvasContextAttributes: { antialias: false, powerPreference: "high-performance" },
    });
    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "top-left");
    map.getCanvas().setAttribute("aria-label", "3D map of the Western Ghats. Arrow keys move, plus and minus zoom, shift with arrow keys turns and tilts. Use the Table button for a list.");
    map.on("styleimagemissing", e => { if (e.id.startsWith("cl-")) map.addImage(e.id, clusterImage(e.id), { pixelRatio: 2 }); else if (e.id === "ar-label") map.addImage(e.id, areaLabel(), { pixelRatio: 2 }); else if (e.id.startsWith("ar-")) map.addImage(e.id, areaImage(e.id), { pixelRatio: 2 }); });
    map.on("error", e => {
      if (gone) return;
      if (online && ["sat", "dem", "shade"].includes(e.sourceId) && ++satErrors === 8) { M3.online().then(ok => { if (!ok) lost(); else satErrors = 0; }); }
      else if (!e.sourceId) console.error(e.error || e);
    });
    await new Promise((ok, no) => { const late = setTimeout(() => no(new Error("the map did not start")), 25000); for (const e of ["style.load", "remove"]) map.once(e, () => { clearTimeout(late); ok(); }); });
    if (gone) return { destroy() {} };

    /* ---------------------------------------------------------------------------------------------- sightings */
    CATS.forEach((c, i) => { const p = M3.pin(c); map.addImage(`pin-${i}`, p.getContext("2d").getImageData(0, 0, p.width, p.height), { pixelRatio: 2 }); });
    const props = {}; CATS.forEach((c, i) => { props[`n${i}`] = ["+", ["case", ["==", ["get", "k"], i], 1, 0]]; });
    map.addSource("obs", { type: "geojson", data: fc([]), cluster: true, clusterRadius: 44, clusterMaxZoom: 12, clusterProperties: props });
    map.addSource("areas", { type: "geojson", data: fc([]) }); map.addSource("area-pins", { type: "geojson", data: fc([]) });
    map.addSource("box", { type: "geojson", data: { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: [[BOX.w, BOX.s], [BOX.e, BOX.s], [BOX.e, BOX.n], [BOX.w, BOX.n], [BOX.w, BOX.s]] } } });
    /* everything painted on the ground must come before the first label: a label layer in between makes the graphics card
       draw the whole terrain twice (measured on this laptop: 17 instead of 58 frames a second) */
    const ground = map.getLayer("l-park") ? "l-park" : undefined;
    map.addLayer({ id: "box", type: "line", source: "box", paint: { "line-color": "#8fe0ab", "line-opacity": .6, "line-width": 1.2 } }, ground);
    map.addLayer({ id: "areas", type: "fill", source: "areas", paint: { "fill-color": "#ffd15c", "fill-opacity": .2 } }, ground);
    map.addLayer({ id: "areas-line", type: "line", source: "areas", paint: { "line-color": "#ffd15c", "line-opacity": .8, "line-width": 1.6, "line-dasharray": [2, 2] } }, ground);
    const pin = { "icon-allow-overlap": true, "icon-ignore-placement": true, "icon-pitch-alignment": "viewport" };
    map.addLayer({ id: "area-pins", type: "symbol", source: "area-pins", layout: Object.assign({ "icon-image": ["concat", "ar-", ["to-string", ["get", "n"]], "-", ["to-string", ["get", "k"]]] }, pin) });
    map.addLayer({ id: "area-labels", type: "symbol", source: "area-pins", minzoom: 9.4, layout: { "icon-image": "ar-label", "icon-anchor": "top", "icon-offset": [0, 20], "icon-pitch-alignment": "viewport", "icon-padding": 6 } });  // may overlap nothing: labels thin out by themselves
    map.addLayer({ id: "pins", type: "symbol", source: "obs", filter: ["!", ["has", "point_count"]], layout: Object.assign({ "icon-image": ["concat", "pin-", ["get", "k"]], "icon-anchor": "bottom", "icon-size": ["interpolate", ["linear"], ["zoom"], 5, .75, 10, 1.05] }, pin) });
    map.addLayer({ id: "clusters", type: "symbol", source: "obs", filter: ["has", "point_count"], layout: Object.assign({ "icon-image": ["concat", "cl-", ["to-string", ["get", "n0"]], "-", ["to-string", ["get", "n1"]], "-", ["to-string", ["get", "n2"]], "-", ["to-string", ["get", "n3"]]] }, pin) });

    const wanted = f => !hidden.has(f.properties.decision) && (!S.species || String(f.properties.taxon_id) === S.species) && (S.outside || inBox(f.geometry.coordinates));
    let shown = [];
    function draw() {
      shown = data.features.filter(wanted);
      const cells = new Map();
      for (const f of shown) if (f.properties.approximate) { const key = f.geometry.coordinates.join(); if (!cells.has(key)) cells.set(key, []); cells.get(key).push(f); }
      map.getSource("obs").setData(fc(shown.filter(f => !f.properties.approximate).map(f => ({ type: "Feature", geometry: f.geometry, properties: { id: f.properties.id, k: Math.max(0, CATS.indexOf(f.properties.decision)) } }))));
      map.getSource("areas").setData(fc([...cells.values()].map(v => ({ type: "Feature", properties: {}, geometry: circle(v[0].geometry.coordinates, RADIUS_KM) }))));
      map.getSource("area-pins").setData(fc([...cells].map(([key, v]) => ({ type: "Feature", geometry: v[0].geometry, properties: { key, n: v.length, k: Math.max(0, CATS.indexOf(v[0].properties.decision)) } }))));
      map._cells = cells; legend(); outsideNote();
      ctx.live(`${shown.length} sightings on the map`);
    }
    function legend() {
      const base = data.features.filter(f => (!S.species || String(f.properties.taxon_id) === S.species) && (S.outside || inBox(f.geometry.coordinates)));
      ctx.legend(h("h3", {}, S.species ? spName(S.species) : "Sightings"), CATS.filter(c => !S.species || base.some(f => f.properties.decision === c)).map(c => h("button", { class: "m3-key", type: "button", "aria-pressed": String(!hidden.has(c)), onclick: () => { hidden.has(c) ? hidden.delete(c) : hidden.add(c); draw(); } },
        M3.img(M3.pin(c, false)), CAT_LABEL[c], h("b", {}, fmt.n(base.filter(f => f.properties.decision === c).length)))),
      h("p", {}, "Gold area: a threatened animal is somewhere inside. Number: several sightings close together."));
    }
    function outsideNote() {
      const n = data.features.filter(f => !inBox(f.geometry.coordinates) && !hidden.has(f.properties.decision) && (!S.species || String(f.properties.taxon_id) === S.species)).length;
      ctx.badge(online ? null : h("span", {}, pack.available ? "No internet, so the map shows saved terrain without satellite pictures. " : "No internet and no saved terrain, so only the sightings are shown. ", h("button", { class: "linkish", type: "button", onclick: () => ctx.retry(camera()) }, "Try again")),
        n ? h("span", {}, S.outside ? `${fmt.n(n)} sightings outside the study area are shown. ` : `${fmt.n(n)} sightings outside the study area. `, h("button", { class: "linkish", type: "button", onclick: () => { S.outside = !S.outside; ctx.save(); draw(); if (S.outside) map.easeTo({ center: [79, 19], zoom: 4.2, pitch: 0, bearing: 0, duration: reduced ? 0 : 1800 }); } }, S.outside ? "Hide them" : "Show them")) : null);
    }
    /* the satellite server does not answer: the saved mountains are on screen already, so say it once and keep asking */
    function lost() {
      if (gone || !online) return;
      online = false; ctx.offline = true; if (map.getLayer("hill")) map.setPaintProperty("hill", "hillshade-exaggeration", .55);
      outsideNote(); ctx.waitOnline(camera);
    }
    const camera = () => ({ center: map.getCenter(), zoom: map.getZoom(), pitch: map.getPitch(), bearing: map.getBearing() });
    const spName = id => species.get(String(id))?.common_name || data.features.find(f => String(f.properties.taxon_id) === String(id))?.properties.common || `species ${id}`;
    const spFeatures = id => data.features.filter(f => String(f.properties.taxon_id) === String(id));

    /* ------------------------------------------------------------------------------------------------ species card */
    function speciesBits(id, own) {   // own: a photo of this very sighting takes the place of the reference photo
      const s = species.get(String(id)); if (!s) return [];
      const sound = s.sound_url && s.sound_sample ? h("div", {}, h("audio", { controls: true, preload: "none", src: s.sound_url, style: { width: "100%", height: "36px" }, "aria-label": `Sound of ${s.common_name}` }), h("div", { class: "faint" }, `Sound: ${s.sound_sample.credit || "credit not recorded"}`)) : null;
      const st = s.conservation_status, words = M3.IUCN[st];
      return [s.image_url && !own ? h("figure", { class: "m3-photo" }, h("img", { src: s.image_url, alt: `${s.common_name}, reference photo`, loading: "lazy" }), h("figcaption", {}, "Reference photo: ", s.image ? creditLine(s.image) : "credit not recorded")) : null,
        words ? h("div", { class: "row" }, h("span", { class: `m3-status ${st}` }, words)) : null, sound];
    }
    function flyAll(id) {
      const fs = spFeatures(id).filter(f => S.outside || inBox(f.geometry.coordinates)); if (!fs.length) { ctx.note("No sightings of this species inside the study area."); return; }
      const b = new maplibregl.LngLatBounds(); fs.forEach(f => b.extend(f.geometry.coordinates));
      map.fitBounds(b, { padding: pad(70), maxZoom: 9.5, pitch: 48, bearing: 0, duration: reduced ? 0 : 2200 });
    }
    const pad = (n = 0) => ({ top: n + 50, bottom: n + 40, left: n, right: n + (!M3.phone() && ctx.panelOpen ? 380 : 0) });

    function sightingCard(f) {
      const p = f.properties, id = p.taxon_id != null ? String(p.taxon_id) : "", known = id && (species.has(id) || p.common || p.species);
      ctx.panel({ title: known ? p.common || p.species : CAT_LABEL[p.decision], sub: known ? h("i", {}, p.species) : null, body: [
        p.thumb ? h("figure", { class: "m3-photo" }, h("img", { src: p.thumb, alt: "Photo of this sighting", loading: "lazy" })) : null, ...(known ? speciesBits(id, p.thumb) : []),
        facts([["Sure", p.decision === "KNOWN_SPECIES" ? sureText(p.confidence) : null], ["Forest type", p.habitat_zone], ["Recorded as", p.thumb ? null : p.has_audio ? "Sound" : null], ["Place", p.approximate ? "Approximate area, about 22 km wide, to protect this animal" : "Exact place"]]),
        known ? h("div", { class: "row" }, h("button", { class: "btn small", type: "button", onclick: () => setSpecies(id) }, "Show its habitat"), h("button", { class: "btn ghost small", type: "button", onclick: () => flyAll(id) }, `Fly to all ${fmt.n(spFeatures(id).length)} sightings`)) : null,
        h("div", {}, h("a", { href: `#/obs/${encodeURIComponent(p.id)}` }, "Open this result"), p.approximate ? h("div", { class: "faint" }, "That page shows the exact place, so open it in private.") : null)] });
    }
    function listPanel(fs, title, sub) {
      ctx.panel({ title, sub, body: h("ul", { class: "m3-list" }, fs.map(f => h("li", {}, h("button", { type: "button", onclick: () => sightingCard(f) }, M3.img(M3.pin(f.properties.decision, false)), h("span", {}, h("b", {}, f.properties.common || f.properties.species || CAT_LABEL[f.properties.decision]), h("div", { class: "faint" }, CAT_LABEL[f.properties.decision])))))) });
    }

    /* ----------------------------------------------------------------------------------- species search and habitat */
    const months = [...Array(12)].map((_, i) => new Date(2000, i, 1).toLocaleString(undefined, { month: "long" }));
    async function habitat() {
      const my = ++suitTurn;
      if (map.getLayer("suit")) map.removeLayer("suit"); if (map.getSource("suit")) map.removeSource("suit"); suit = null;
      if (!S.species) return;
      const state = document.getElementById("m3-suit"); state?.replaceChildren(h("span", { class: "spinner" }), "Working out the habitat layer…");
      try {
        const meta = await API.get(`/api/ecology/suitability/${S.species}${S.month ? "?month=" + S.month : ""}`), url = await warp(meta.image, meta.bounds);
        if (gone || my !== suitTurn) return;
        const [[s, w], [n, e]] = meta.bounds;
        map.addSource("suit", { type: "image", url, coordinates: [[w, n], [e, n], [e, s], [w, s]] });
        map.addLayer({ id: "suit", type: "raster", source: "suit", paint: { "raster-opacity": opacity, "raster-fade-duration": 0 } }, map.getLayer("state") ? "state" : "box");
        suit = meta; document.getElementById("m3-suit")?.replaceChildren(h("div", { class: "m3-ramp" }), h("div", { class: "m3-ramp-lab" }, h("span", {}, "less suitable"), h("span", {}, "more suitable")), h("div", { class: "note", style: { marginTop: "8px" } }, "How well each place suits this animal. It is not proof that the animal is there."));
      } catch (err) { if (my === suitTurn && !gone) document.getElementById("m3-suit")?.replaceChildren(h("div", { class: "note warn" }, err.status === 404 ? "There is no habitat model for this species." : String(err.message || err))); }
    }
    function speciesPanel() {
      const id = S.species, n = spFeatures(id), inside = n.filter(f => inBox(f.geometry.coordinates)).length, s = species.get(id);
      const month = h("select", { "aria-label": "Month for the habitat layer", onchange: () => { S.month = month.value; ctx.save(); habitat(); } }, h("option", { value: "" }, "whole year"), months.map((m, i) => h("option", { value: i + 1 }, m))); month.value = S.month;
      const op = h("input", { type: "range", min: 0, max: 100, value: Math.round(opacity * 100), "aria-label": "Habitat layer strength", oninput: () => { opacity = op.value / 100; if (map.getLayer("suit")) map.setPaintProperty("suit", "raster-opacity", opacity); } });
      ctx.panel({ title: spName(id), sub: h("i", {}, s?.scientific_name || n[0]?.properties.species || ""), close: () => {}, body: [
        ...speciesBits(id), h("div", {}, h("b", {}, `${fmt.n(inside)} sightings`), ` in the study area${n.length > inside ? `, ${fmt.n(n.length - inside)} outside` : ""}`),
        h("div", { class: "row" }, h("label", { class: "inline" }, "Month", month), h("label", { class: "inline" }, "Strength", op)), h("div", { id: "m3-suit" }),
        h("div", { class: "row" }, h("button", { class: "btn small", type: "button", onclick: () => flyAll(id) }, "Fly to all sightings"), h("button", { class: "btn ghost small", type: "button", onclick: () => setSpecies("") }, "Show all species"), h("a", { class: "small", href: `#/species/${id}` }, "Species page"))] });
    }
    function setSpecies(id, quiet) {
      S.species = id ? String(id) : ""; if (!id) S.month = ""; ctx.save(); draw(); combo.set(id ? spName(id) : "");
      if (id && !quiet) { speciesPanel(); flyAll(id); } else if (!id && !quiet) ctx.closePanel(true);
      habitat();
    }
    const combo = m3Combo({ label: "Search species", placeholder: innerWidth < 700 ? "Animal" : "Search for an animal", value: S.species ? spName(S.species) : "", onpick: it => setSpecies(it.id), onclear: () => S.species && setSpecies(""),
      items: () => { const n = {}; data.features.forEach(f => { const t = f.properties.taxon_id; if (t != null) n[t] = (n[t] || 0) + 1; }); const all = new Map(info.items.map(s => [String(s.taxon_id), { id: String(s.taxon_id), label: s.common_name || s.scientific_name, sub: `${s.scientific_name}, ${plural(n[s.taxon_id] || 0, "sighting")}` }]));
        data.features.forEach(f => { const p = f.properties, t = String(p.taxon_id); if (p.taxon_id != null && !all.has(t)) all.set(t, { id: t, label: p.common || p.species, sub: `${p.species}, ${plural(n[t], "sighting")}` }); });
        return [...all.values()].sort((a, b) => (n[b.id] || 0) - (n[a.id] || 0) || a.label.localeCompare(b.label)); } });
    ctx.search(combo);

    /* --------------------------------------------------------------------------------------------- clicks and hover */
    const HIT = ["area-pins", "pins", "clusters"];
    map.on("click", async e => {
      if (intro) return;
      const pt = [[e.point.x - 4, e.point.y - 4], [e.point.x + 4, e.point.y + 4]], hit = map.queryRenderedFeatures(pt, { layers: HIT })[0];
      if (!hit) return point(e.lngLat);
      if (hit.layer.id === "pins") return sightingCard(data.features.find(f => f.properties.id === hit.properties.id));
      if (hit.layer.id === "area-pins") { const v = map._cells.get(hit.properties.key) || []; return v.length === 1 ? sightingCard(v[0]) : listPanel(v, "Approximate area", `${v.length} threatened or protected sightings in this area`); }
      const src = map.getSource("obs"), z = await src.getClusterExpansionZoom(hit.properties.cluster_id);
      if (z <= 12.5 && z > map.getZoom() + .05) return map.easeTo({ center: hit.geometry.coordinates, zoom: Math.min(z + .4, 13), duration: reduced ? 0 : 900 });
      const leaves = await src.getClusterLeaves(hit.properties.cluster_id, 60, 0), ids = new Set(leaves.map(l => l.properties.id));
      listPanel(data.features.filter(f => ids.has(f.properties.id)), "Sightings close together", `${ids.size} sightings at almost the same place`);
    });
    map.on("mousemove", e => { map.getCanvas().style.cursor = map.queryRenderedFeatures(e.point, { layers: HIT }).length ? "pointer" : ""; });
    async function point({ lat, lng }) {
      const bodyBox = ctx.panel({ title: "What could live here", sub: `${lat.toFixed(3)}, ${lng.toFixed(3)}` });
      await section(bodyBox, async () => {
        const r = await API.get(`/api/ecology/context?lat=${lat.toFixed(4)}&lon=${lng.toFixed(4)}${S.month ? "&month=" + S.month : ""}`);
        if (!r.available) return h("div", { class: "note warn" }, r.reason);
        const c = r.covariates;
        return [facts([["Height", `${fmt.n(c.elevation)} m`], ["Forest type", c.habitat_zone], ["Average temperature", `${fmt.f(c.bio1_mean_temp, 1)} °C`], ["Yearly rain", `${fmt.n(c.bio12_annual_precip)} mm`], ["Season", c.season]]),
          h("h3", {}, "Animals this place suits"), h("div", { class: "stack" }, r.candidates.map(x => h("div", {}, h("div", { class: "row between small" }, h("span", {}, x.common || x.name), h("b", {}, fmt.p(x.suitability_percentile))), bar(x.suitability_percentile)))), h("div", { class: "faint" }, "100% is the best kind of place for that animal. It is not proof that it is there.")];
      });
    }

    /* ------------------------------------------------------------------------------------------ camera and bottom bar */
    let intro = false;
    const fly = (to, ms = 3200) => { intro = false; map.stop(); if (reduced) map.jumpTo(Object.assign({ padding: pad() }, to)); else map.flyTo(Object.assign({ duration: ms, padding: pad(), essential: true }, to)); };
    function home(fromFar) {
      if (reduced) { map.jumpTo(HOME); return; }
      if (!fromFar) return fly(HOME);
      map.jumpTo(FAR);
      intro = true; map.flyTo(Object.assign({ duration: 4000, essential: true, curve: 1.2 }, HOME));
      map.once("moveend", () => { intro = false; });
    }
    const skip = () => { if (!intro) return; intro = false; map.stop(); map.jumpTo(HOME); setTimeout(() => { intro = false; }, 0); };
    ctx.stage.addEventListener("pointerdown", skip, true); document.addEventListener("keydown", skip, true);
    const exLabel = h("b", { class: "num" }, "1.5×");
    const ex = h("input", { type: "range", min: 1, max: 2.5, step: .1, value: 1.5, "aria-label": "Mountain height", oninput: () => { exLabel.textContent = `${Number(ex.value).toFixed(1)}×`; if (map.getSource("dem")) map.setTerrain({ source: "dem", exaggeration: Number(ex.value) }); } });
    const reload = async () => { data = await API.get(`/api/map/observations?safe=${S.safe ? 1 : 0}`); ctx.closePanel(true); draw(); bottom(); };
    const bottom = () => ctx.bottom(h("div", { class: "m3-bar m3-glass" }, h("div", { class: "row", style: { gap: "6px" }, role: "group", "aria-label": "Fly to" }, PLACES.map(([n, to]) => h("button", { class: "m3-chip", type: "button", onclick: () => fly(to) }, n))),
      h("label", { title: "1× is the true height" }, "Height", ex, exLabel), m3SafeSwitch(ctx, reload)));
    ctx.credits(online ? CREDIT : `${pack.available ? TERRAIN_CREDIT + " · " : ""}<a href="https://maplibre.org/" target="_blank" rel="noopener">MapLibre</a>`);
    bottom(); draw();

    /* frame rate while the camera moves (MapLibre draws only when something changes) */
    let frames = 0, t0 = 0, opened = Infinity;   // the first seconds say nothing about this computer: everything is still loading
    map.on("render", () => { const now = performance.now(); if (!map.isMoving() || intro || now - opened < 6000) { frames = 0; t0 = now; return; } if (!t0 || now - t0 > 2500) { t0 = now; frames = 0; } frames++; if (now - t0 >= 1000) { ctx.fps(Math.round(frames * 1000 / (now - t0))); frames = 0; t0 = now; } });

    function table3() {
      const nm = f => f.properties.common || f.properties.species || "", rows = [...shown].sort((a, b) => !nm(a) - !nm(b) || nm(a).localeCompare(nm(b)));
      ctx.panel({ title: "Sightings on the map", sub: `${fmt.n(rows.length)} shown now`, wide: true, body: h("div", { class: "table-wrap", style: { maxHeight: "none" } }, table([{ label: "Animal", render: f => h("button", { class: "linkish", type: "button", onclick: () => { const p = f.geometry.coordinates; sightingCard(f); fly({ center: p, zoom: Math.max(9.5, map.getZoom()), pitch: 60 }, 1800); } }, f.properties.common || f.properties.species || "Not named") },
        { label: "Answer", render: f => cat(f.properties.decision) }, { label: "Sure", num: true, nowrap: true, render: f => f.properties.decision === "KNOWN_SPECIES" ? sureText(f.properties.confidence) : "" }, { label: "Forest type", render: f => f.properties.habitat_zone }, { label: "Place", render: f => f.properties.approximate ? "Approximate area" : `${f.geometry.coordinates[1].toFixed(2)}, ${f.geometry.coordinates[0].toFixed(2)}` }], rows).firstChild) });
    }

    const onVis = () => { if (document.hidden) map.stop(); };
    document.addEventListener("visibilitychange", onVis);
    if (online) answers.then(ok => { if (!ok) lost(); }); else ctx.waitOnline(camera);
    const far = !opts.at && !S.species && !S.outside && !opts.still && !reduced;
    map.jumpTo(opts.at || (S.outside && !S.species ? { center: [79, 19], zoom: 4.2 } : far ? FAR : HOME));
    /* show the first picture when it is complete, or after three seconds with what is there: the rest fills in */
    await Promise.race([new Promise(ok => { map.once("idle", ok); map.once("remove", ok); }), new Promise(ok => setTimeout(ok, 3000))]);
    if (gone) return { destroy() {} };
    if (S.species) { speciesPanel(); habitat(); if (!opts.at) flyAll(S.species); } else if (far) home(true);
    opened = performance.now();

    return {
      map, get shown() { return shown; }, get data() { return data; }, get online() { return online; }, home, table: table3, setSpecies, fly, point,
      reset() { hidden.clear(); setSpecies("", true); ctx.closePanel(true); draw(); },
      counts: () => ({ shown: shown.length, known: shown.filter(f => f.properties.decision === "KNOWN_SPECIES").length }),
      focusThreatened() {  // the threatened species with the most approximate areas inside the study area
        const n = {}; data.features.forEach(f => { const p = f.properties, s = species.get(String(p.taxon_id)); if (p.approximate && p.decision === "KNOWN_SPECIES" && s?.threatened && inBox(f.geometry.coordinates)) n[p.taxon_id] = (n[p.taxon_id] || 0) + 1; });
        const id = Object.keys(n).sort((a, b) => n[b] - n[a] || a - b)[0]; if (!id) return null;
        setSpecies(id, true); const f = shown.find(x => x.properties.approximate && inBox(x.geometry.coordinates)); fly({ center: f.geometry.coordinates, zoom: 9.4, pitch: 58, bearing: 20 }, 2600);
        return { name: spName(id), status: M3.IUCN[species.get(id).conservation_status] || "threatened" };
      },
      setLow(v) { map.setPixelRatio(v ? 1 : Math.min(devicePixelRatio || 1, 1.5)); if (map.getLayer("hill") && online) map.setLayoutProperty("hill", "visibility", v ? "none" : "visible"); },
      destroy() { gone = true; ctx.stage.removeEventListener("pointerdown", skip, true); document.removeEventListener("keydown", skip, true); document.removeEventListener("visibilitychange", onVis); map.remove(); box.remove(); },
    };
  }
  return { create, BOX };
})();
