/* View 2 of the Ecological map: the Ghost Landscape (Three.js, loaded only when this view opens; needs no internet).
   An illustrated landscape for the 120 Ghost Lens sites. The dataset gives region, elevation and habitat but no coordinates,
   so the layout is invented here from the site ID (always the same) and the page always says so. Everything else is data:
   height = elevation, trees = canopy, gaps = fragmentation, bare soil = disturbance, pond and green ground = water.
   SP01 to SP10 stay codes: a group silhouette is the only picture they get. */
"use strict";

const Map3DGhost = (() => {
  const REGIONS = ["NORTH", "CENTRAL", "SOUTH"], CENTER = { NORTH: [-76, -24], CENTRAL: [0, 0], SOUTH: [76, 20] };
  const HW = 42, HD = 35, SLOTS = 125, FOREST_R = 5.3, POND_AT = 3.0, POND_FLAT = 2.0, SCAN = 150;
  const Y = elev => (elev - 550) * .0200;
  const GUILD = { canopy_bird: "Canopy bird", understory_bird: "Understory bird", ground_mammal: "Ground mammal", nocturnal_mammal: "Nocturnal mammal", amphibian: "Amphibian" };
  const CELL = { canopy_bird: 0, understory_bird: 1, ground_mammal: 2, nocturnal_mammal: 3, amphibian: 4, question: 5, dot: 6 };
  const PATTERN = { "seen early and late": 0, "silent early, seen late": 1, "seen early, silent late": 2, "never seen": 3 };
  const HAB = [["canopy_fraction", "Tree cover", "#66c08a"], ["fragmentation", "Forest broken up", "#d7a24a"], ["disturbance_index", "Disturbance", "#e07a52"], ["water_availability", "Water", "#4aa3df"]];
  const LABEL = "Illustrated landscape. Elevation and habitat come from the dataset; positions do not.";
  const cap = s => s[0] + s.slice(1).toLowerCase();

  /* ------------------------------------------------------------------------------------- layout: pure, no graphics */
  function rng(text) {  // mulberry32 seeded by an FNV-1a hash: the same text always gives the same numbers
    let a = 2166136261; for (const c of text) a = Math.imul(a ^ c.charCodeAt(0), 16777619);
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const hash2 = (x, z, s) => { let n = Math.imul(x, 374761393) + Math.imul(z, 668265263) + Math.imul(s, 1274126177); n = Math.imul(n ^ (n >>> 13), 1103515245); return ((n ^ (n >>> 16)) >>> 0) / 4294967296; };
  function noise(x, z, s) { const i = Math.floor(x), j = Math.floor(z), u = x - i, v = z - j, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v); return (hash2(i, j, s) * (1 - a) + hash2(i + 1, j, s) * a) * (1 - b) + (hash2(i, j + 1, s) * (1 - a) + hash2(i + 1, j + 1, s) * a) * b; }
  const ridged = (x, z, s) => { let v = 0, a = .5, f = 1; for (let o = 0; o < 5; o++) { const n = 1 - Math.abs(2 * noise(x * f, z * f, s + o) - 1); v += a * n * n; a *= .5; f *= 2.07; } return v; };

  function solve(A, b) {  // Gaussian elimination with pivoting, for the small height correction
    const n = b.length;
    for (let i = 0; i < n; i++) {
      let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
      [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]];
      for (let r = i + 1; r < n; r++) { const f = A[r][i] / A[i][i]; if (!f) continue; for (let c = i; c < n; c++) A[r][c] -= f * A[i][c]; b[r] -= f * b[i]; }
    }
    for (let i = n - 1; i >= 0; i--) { for (let c = i + 1; c < n; c++) b[i] -= A[i][c] * b[c]; b[i] /= A[i][i]; }
    return b;
  }

  function layoutRegion(name, sites) {
    const R = rng("range-" + name), seed = Math.floor(R() * 9999), [cx, cz] = CENTER[name], top = Y(Math.max(...sites.map(s => s.elevation_m)));
    const peaks = [...Array(5)].map((_, i) => ({ x: (i - 2) * 14 + (R() - .5) * 7, z: (R() - .5) * 18, h: .55 + .4 * R(), sx: 13 + 6 * R(), sz: 13 + 6 * R() }));
    peaks[1 + Math.floor(R() * 3)].h = 1.12;
    const raw = (x, z) => {
      const r = Math.hypot(x / HW, z / HD) + (noise(x * .09 + 50, z * .09 + 50, seed) - .5) * .28, e = 1 - smooth(.34, 1.2, r);
      let p = 0; for (const k of peaks) { const d = ((x - k.x) / k.sx) ** 2 + ((z - k.z) / k.sz) ** 2; p += (k.h * Math.exp(-d)) ** 3; } p = Math.cbrt(p);
      return e * (.12 + p * (.70 + .50 * ridged(x * .040 + 9, z * .040 + 9, seed)));
    };
    let mx = 0; for (let x = -HW; x <= HW; x += 1.5) for (let z = -HD; z <= HD; z += 1.5) mx = Math.max(mx, raw(x, z));
    const scale = (top + 1.2) / mx, base = (x, z) => raw(x, z) * scale - .8;
    const placed = [];
    for (const s of [...sites].sort((a, b) => b.elevation_m - a.elevation_m || (a.site_id < b.site_id ? -1 : 1))) {
      const r = rng(s.site_id), want = Y(s.elevation_m); let best = null, cost = 1e9;
      for (let k = 0; k < 700; k++) {
        const a = r() * 2 * Math.PI, q = Math.sqrt(r()) * .95, x = Math.cos(a) * q * HW, z = Math.sin(a) * q * HD;
        let c = Math.abs(base(x, z) - want) * .9; for (const p of placed) { const d = Math.hypot(p.x - x, p.z - z); if (d < 9) c += (9 - d) * 2.4; }
        if (c < cost) { cost = c; best = { x, z }; }
      }
      placed.push({ id: s.site_id, s, x: best.x, z: best.z, y: want });
    }
    const S2 = 2 * 4.4 * 4.4, K = (a, b) => Math.exp(-((a.x - b.x) ** 2 + (a.z - b.z) ** 2) / S2);
    const w = solve(placed.map(a => placed.map(b => K(a, b))), placed.map(p => p.y - base(p.x, p.z)));
    const fixed = (x, z) => { let y = base(x, z); for (let i = 0; i < placed.length; i++) { const d = (placed[i].x - x) ** 2 + (placed[i].z - z) ** 2; if (d < 330) y += w[i] * Math.exp(-d / S2); } return y; };
    for (const p of placed) {  // the pond sits on a small terrace on the gentlest nearby ground
      let best = 1e9; const r = rng("pond-" + p.id), a0 = r() * 6.28;
      for (let k = 0; k < 16; k++) { const a = a0 + k * Math.PI / 8, x = p.x + Math.cos(a) * POND_AT, z = p.z + Math.sin(a) * POND_AT, y = fixed(x, z), c = Math.abs(y - p.y) + (y < .7 ? 3 : 0) + placed.reduce((t, o) => t + (o !== p && Math.hypot(o.x - x, o.z - z) < POND_AT ? 4 : 0), 0); if (c < best) { best = c; p.pond = { x, z, y: Math.max(.7, y) }; } }
    }
    const height = (x, z) => { let y = fixed(x, z); for (const p of placed) { const d = Math.hypot(p.pond.x - x, p.pond.z - z); if (d < 2.9) y += (p.pond.y - y) * (1 - smooth(POND_FLAT, 2.9, d)); } return y; };
    return { name, cx, cz, seed, placed, height, top };
  }

  /* 125 tree places per site. At wave w exactly round(canopy x 125) of them carry a tree. Which ones stay is decided by
     fragmentation: 0 keeps one solid wood around the site, 1 keeps scattered clumps with gaps between them. */
  function treesOf(p, height, slots = SLOTS) {
    const r = rng("trees-" + p.id), out = [], ps = Math.floor(r() * 9999);
    for (let k = 0; out.length < slots; k++) {
      const q = Math.sqrt((k + .5) / (slots * 1.22)) * FOREST_R * (.93 + .14 * r()), a = k * 2.399963 + r() * .5, x = p.x + Math.cos(a) * q, z = p.z + Math.sin(a) * q;
      if (k < slots * 3 && Math.hypot(x - p.pond.x, z - p.pond.z) < 1.95) continue;
      out.push({ x, z, y: height(x, z) - .06, dist: q / FOREST_R, patch: 1 - ridged(x * .33 + 7, z * .33 + 7, ps), rnd: r(), size: .78 + .5 * r(), turn: r() * 6.28, tone: r(), kind: r() < .3 ? 1 : 0, d: [0, 0, 0, 0] });
    }
    const pr = [...out].sort((a, b) => a.patch - b.patch); pr.forEach((t, i) => { t.patchRank = i / slots; });
    for (let w = 0; w < 4; w++) {
      const f = p.s.habitat.fragmentation[w], n = Math.round(p.s.habitat.canopy_fraction[w] * 1000) * slots / 1000;
      [...out].sort((a, b) => ((1 - f) * a.dist + f * a.patchRank + .06 * a.rnd) - ((1 - f) * b.dist + f * b.patchRank + .06 * b.rnd)).forEach((t, i) => { t.d[w] = n - (i + .5); });
    }
    return out;
  }
  const treeCount = (trees, w) => trees.filter(t => t.d[w] >= 0).length;

  /* ------------------------------------------------------------------------------------------------ group silhouettes */
  function glyph(g, cell) {  // drawn in a 64 x 64 box
    const el = (x, y, a, b, t = 0) => { g.moveTo(x + a * Math.cos(t), y + a * Math.sin(t)); g.ellipse(x, y, a, b, t, 0, 7); }, poly = (...p) => { g.moveTo(p[0], p[1]); for (let i = 2; i < p.length; i += 2) g.lineTo(p[i], p[i + 1]); g.closePath(); };
    g.beginPath();
    if (cell === 0) { g.moveTo(5, 21); g.bezierCurveTo(14, 13, 24, 17, 31, 28); g.bezierCurveTo(37, 14, 49, 9, 60, 14); g.bezierCurveTo(52, 19, 46, 27, 43, 36); g.lineTo(52, 40); g.lineTo(42, 42); g.bezierCurveTo(36, 48, 28, 49, 22, 47); g.lineTo(8, 55); g.lineTo(16, 43); g.bezierCurveTo(21, 39, 23, 36, 22, 32); g.bezierCurveTo(18, 25, 12, 22, 5, 21); g.closePath(); }
    else if (cell === 1) { el(30, 34, 15, 11, -.35); el(44, 21, 8, 8); poly(50, 18, 60, 22, 50, 25); poly(19, 36, 4, 50, 10, 53, 27, 43); poly(28, 42, 30, 42, 30, 57, 28, 57); poly(35, 42, 37, 42, 37, 57, 35, 57); poly(22, 56, 43, 56, 43, 59, 22, 59); }
    else if (cell === 2) { el(28, 31, 18, 9.5); poly(38, 26, 48, 12, 55, 16, 45, 34); el(53, 15, 7.5, 4.6, .3); poly(47, 12, 45, 2, 48, 3, 51, 11); poly(51, 11, 54, 2, 56, 4, 55, 13); for (const x of [13, 19, 36, 42]) poly(x, 34, x + 5, 34, x + 3.6, 58, x + 1, 58); poly(11, 27, 5, 33, 8, 36, 14, 32); }
    else if (cell === 3) { el(30, 40, 16, 8.5, -.12); el(48, 32, 8, 6.6, .2); poly(43, 28, 43, 19, 49, 26); poly(49, 26, 54, 19, 54, 29); for (const x of [18, 24, 37, 42]) poly(x, 42, x + 5, 42, x + 4, 57, x + 1, 57); g.moveTo(17, 40); g.bezierCurveTo(2, 40, 2, 22, 13, 20); g.bezierCurveTo(19, 20, 18, 27, 13, 26); g.bezierCurveTo(8, 28, 11, 35, 19, 35); g.closePath(); g.moveTo(34, 5); g.bezierCurveTo(26, 7, 26, 20, 36, 20); g.bezierCurveTo(30, 16, 30, 9, 34, 5); g.closePath(); }
    else if (cell === 4) { el(33, 37, 17, 11, -.3); el(47, 25, 10, 7.5, -.1); el(45, 18, 4.3, 4.3); el(20, 44, 11, 7, .25); poly(12, 47, 30, 52, 34, 57, 8, 57); poly(38, 42, 45, 40, 48, 54, 55, 57, 41, 57); }
    else if (cell === 6) el(32, 32, 20, 20);
  }
  function icon(cell, { fill = "#fff", line = null, hatch = 0, q = false, size = 52 } = {}) {  // the same drawings for the HTML panels
    const c = document.createElement("canvas"); c.width = c.height = size; const g = c.getContext("2d"); g.scale(size / 64, size / 64); g.lineJoin = "round";
    if (line) { glyph(g, cell); g.strokeStyle = line; g.lineWidth = 5; g.stroke(); g.globalCompositeOperation = "destination-out"; glyph(g, cell); g.fill(); g.globalCompositeOperation = "source-over"; }
    if (fill) { glyph(g, cell); g.fillStyle = fill; g.fill(); }
    if (hatch) { g.globalCompositeOperation = "destination-out"; g.lineWidth = 3; g.beginPath(); for (let i = -64; i < 128; i += 9) { g.moveTo(i, hatch > 0 ? 64 : 0); g.lineTo(i + 64, hatch > 0 ? 0 : 64); } g.stroke(); g.globalCompositeOperation = "source-over"; }
    if (q) { g.font = "800 40px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.lineWidth = 7; g.strokeStyle = "#0b0e0c"; g.strokeText("?", 32, 34); g.fillStyle = "#fff"; g.fillText("?", 32, 34); }
    return c;
  }
  const callIcon = (call, cell) => icon(cell, call === "GENUINE_LOSS" ? { fill: null, line: GL.DARK[call] } : call === "GHOST_DECLINE" ? { fill: GL.DARK[call], hatch: -1 } : call === "GHOST_INCREASE" ? { fill: GL.DARK[call], hatch: 1 }
    : call === "UNCERTAIN" ? { fill: "#6d7771", q: true } : call === "STABLE" ? { fill: "#8a968f" } : { fill: GL.DARK[call] });

  function atlas(T) {  // red = body, green = outline
    const N = 128, c = document.createElement("canvas"); c.width = N * 8; c.height = N; const g = c.getContext("2d"); g.fillStyle = "#000"; g.fillRect(0, 0, c.width, N);
    for (let i = 0; i < 7; i++) {
      const body = document.createElement("canvas"), rim = document.createElement("canvas"); body.width = body.height = rim.width = rim.height = N;
      for (const [cv, col, edge] of [[body, "#f00", false], [rim, "#0f0", true]]) {
        const q = cv.getContext("2d"); q.translate(8, 8); q.scale((N - 16) / 64, (N - 16) / 64); q.lineJoin = "round"; q.fillStyle = q.strokeStyle = col;
        if (i === 5) { q.font = "800 54px system-ui, sans-serif"; q.textAlign = "center"; q.textBaseline = "middle"; if (edge) { q.lineWidth = 10; q.strokeText("?", 32, 35); } else q.fillText("?", 32, 35); continue; }
        if (edge) { glyph(q, i); q.lineWidth = 6; q.stroke(); q.globalCompositeOperation = "destination-out"; glyph(q, i); q.fill(); } else { glyph(q, i); q.fill(); }
      }
      g.globalCompositeOperation = "lighter"; g.drawImage(body, i * N, 0); g.drawImage(rim, i * N, 0); g.globalCompositeOperation = "source-over";
    }
    const t = new T.CanvasTexture(c); t.colorSpace = T.NoColorSpace; t.anisotropy = 4; return t;
  }
  function noiseTexture(T) {  // seamless value noise, used for ground detail and mist
    const N = 256, d = new Uint8Array(N * N * 4);
    const at = (x, y, p, s) => { const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v), q = (k, l) => hash2(((k % p) + p) % p, ((l % p) + p) % p, s); return (q(i, j) * (1 - a) + q(i + 1, j) * a) * (1 - b) + (q(i, j + 1) * (1 - a) + q(i + 1, j + 1) * a) * b; };
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { let v = 0, a = .5; for (let o = 0, p = 8; o < 4; o++, p *= 2) { v += a * at(x / N * p, y / N * p, p, o + 3); a *= .5; } const k = (y * N + x) * 4; d[k] = d[k + 1] = d[k + 2] = Math.min(255, Math.max(0, ((v / .9375 - .5) * 1.7 + .5) * 255)); d[k + 3] = 255; }
    const t = new T.DataTexture(d, N, N); t.wrapS = t.wrapT = T.RepeatWrapping; t.magFilter = T.LinearFilter; t.minFilter = T.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 4; t.needsUpdate = true; return t;
  }

  /* --------------------------------------------------------------------------------------------------------- the scene */
  async function create(host, ctx) {
    const [T, { OrbitControls }, data] = await Promise.all([import(new URL("vendor/three/three.module.js", document.baseURI).href), import(new URL("vendor/three/OrbitControls.js", document.baseURI).href), API.get("/api/ghost/landscape")]);
    const S = ctx.state, reduced = M3.reduced(), trash = [], keep = o => { trash.push(o); return o; };
    if (S.site && !data.sites.some(s => s.site_id === S.site)) S.site = "";
    if (S.sp && !data.species.some(s => s.species_id === S.sp)) S.sp = "";
    const regions = REGIONS.map(r => layoutRegion(r, data.sites.filter(s => s.region === r)));
    const spots = new Map(); regions.forEach(R => R.placed.forEach(p => spots.set(p.id, { ...p, R, wx: p.x + R.cx, wz: p.z + R.cz })));
    const order = data.sites.map(s => s.site_id);

    const renderer = new T.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.toneMapping = T.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.12;
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFShadowMap; renderer.shadowMap.autoUpdate = false;
    const canvas = renderer.domElement; canvas.tabIndex = 0; canvas.setAttribute("role", "application"); canvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none";
    canvas.setAttribute("aria-label", "Illustrated 3D landscape of 120 monitoring sites. Arrow keys move, plus and minus zoom, N and P go to the next and previous site, 0 to 3 choose the survey wave, L changes the lens. The Table button gives a list.");
    host.append(canvas);
    const scene = new T.Scene(), FOG = new T.Color("#c3c8b8"); scene.fog = new T.FogExp2(FOG, .0019);
    const camera = new T.PerspectiveCamera(36, 1, .5, 1400), controls = new OrbitControls(camera, canvas);
    Object.assign(controls, { enableDamping: !reduced, dampingFactor: .08, minDistance: 11, maxDistance: 470, maxPolarAngle: 1.46, screenSpacePanning: false, zoomToCursor: true });

    /* values shared by every shader */
    const U = { uW: { value: new T.Vector4(1, 0, 0, 0) }, uTime: { value: 0 }, uScan: { value: SCAN }, uFrom: { value: 0 }, uTo: { value: 0 }, uGlow: { value: 0 }, uOne: { value: 0 }, uPick: { value: new T.Vector3() }, uNoise: { value: keep(noiseTexture(T)) }, uAtlas: { value: keep(atlas(T)) } };

    /* light and sky: early morning */
    const SUN = new T.Vector3(-.62, .5, .42).normalize(), sun = new T.DirectionalLight("#ffdcae", 3.3); sun.position.copy(SUN).multiplyScalar(210); sun.castShadow = true; sun.shadow.mapSize.set(4096, 2048);
    Object.assign(sun.shadow.camera, { left: -135, right: 135, top: 62, bottom: -62, near: 20, far: 420 }); sun.shadow.bias = -.0008; sun.shadow.normalBias = .25;
    scene.add(sun, sun.target, new T.HemisphereLight("#b9d3ee", "#4b4a33", 1.35));
    const sky = new T.Mesh(keep(new T.SphereGeometry(1000, 24, 16)), keep(new T.ShaderMaterial({ side: T.BackSide, depthWrite: false, fog: false, uniforms: { uSun: { value: SUN }, uFog: { value: FOG } },
      vertexShader: "varying vec3 vD; void main(){ vD = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
      fragmentShader: "varying vec3 vD; uniform vec3 uSun, uFog; void main(){ float h = max(vD.y, 0.); vec3 c = mix(uFog * 1.05, vec3(.52,.66,.74), smoothstep(0., .16, h)); c = mix(c, vec3(.17,.33,.50), smoothstep(.12, .62, h)); float s = max(dot(normalize(vD), normalize(vec3(uSun.x, .10, -.75))), 0.); c += vec3(1.,.62,.30) * (pow(s, 6.) * .28 + pow(s, 60.) * .35); gl_FragColor = vec4(c, 1.); #include <colorspace_fragment>\n }".replace("#include", "\n#include") })));
    sky.frustumCulled = false; scene.add(sky);

    /* ---- ground: elevation is geometry; disturbance and water are colours that change with the wave */
    const groundMat = keep(new T.MeshLambertMaterial({ color: "#ffffff" }));
    groundMat.onBeforeCompile = sh => {
      Object.assign(sh.uniforms, U);
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute vec4 aDist, aWet; uniform vec4 uW; varying vec2 vData; varying vec3 vPos, vNor;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvData = vec2(dot(aDist, uW), dot(aWet, uW)); vPos = position; vNor = normal;");
      sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nuniform sampler2D uNoise; uniform float uScan, uGlow; varying vec2 vData; varying vec3 vPos, vNor;").replace("#include <color_fragment>", `
        float n1 = texture2D(uNoise, vPos.xz * .017).r, n2 = texture2D(uNoise, vPos.xz * .083 + .37).r, n3 = texture2D(uNoise, vPos.xz * .36).r, n = n1 * .4 + n2 * .35 + n3 * .25;
        float flat_ = normalize(vNor).y, y = vPos.y;
        vec3 dry = mix(vec3(.235,.205,.080), vec3(.34,.295,.125), n), lush = mix(vec3(.030,.078,.022), vec3(.092,.170,.046), n);
        vec3 c = mix(dry, lush, smoothstep(.05, .95, vData.y * .85 + (n - .5) * .5));
        c = mix(c, mix(vec3(.16,.19,.085), vec3(.25,.26,.13), n), smoothstep(15., 25., y + (n - .5) * 8.) * .6);
        c = mix(c, mix(vec3(.13,.115,.095), vec3(.29,.26,.21), n3), smoothstep(.60, .40, flat_ + (n2 - .5) * .20));
        float bare = smoothstep(-.03, .10, vData.x * .92 - (n2 * .55 + n3 * .45)) * step(.001, vData.x);
        c = mix(c, mix(vec3(.30,.115,.050), vec3(.46,.235,.115), n3), bare * .92);
        c = mix(c, mix(vec3(.018,.045,.018), vec3(.075,.120,.045), smoothstep(.25, .75, n1 * .5 + n2 * .5)), smoothstep(2.6, -.1, y) * .85);
        diffuseColor.rgb = c;`).replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\ntotalEmissiveRadiance += vec3(.25,1.,.78) * uGlow * (exp(-abs(vPos.x - uScan) * .75) * .8 + exp(-abs(vPos.x - uScan) * .12) * .10);");
    };
    const NX = 150, NZ = 112, SX = HW * 2.5, SZ = HD * 2.56;
    for (const R of regions) {
      const n = (NX + 1) * (NZ + 1), pos = new Float32Array(n * 3), di = new Float32Array(n * 4), we = new Float32Array(n * 4), idx = new Uint32Array(NX * NZ * 6);
      for (let j = 0, k = 0; j <= NZ; j++) for (let i = 0; i <= NX; i++, k++) {
        const x = (i / NX - .5) * SX, z = (j / NZ - .5) * SZ; let sum = 0; const D = [0, 0, 0, 0], M = [0, 0, 0, 0];
        for (const p of R.placed) { const d2 = (p.x - x) ** 2 + (p.z - z) ** 2; if (d2 > 170) continue; const g = Math.exp(-d2 / 15), hb = p.s.habitat; sum += g; for (let w = 0; w < 4; w++) { D[w] += g * hb.disturbance_index[w]; M[w] += g * hb.water_availability[w]; } }
        const near = Math.min(1, sum * 1.7); pos.set([x + R.cx, R.height(x, z), z + R.cz], k * 3);
        for (let w = 0; w < 4; w++) { di[k * 4 + w] = sum > 1e-4 ? D[w] / sum * near : 0; we[k * 4 + w] = .78 * (1 - near) + (sum > 1e-4 ? M[w] / sum * near : 0); }
      }
      for (let j = 0, k = 0; j < NZ; j++) for (let i = 0; i < NX; i++) { const a = j * (NX + 1) + i, b = a + NX + 1; idx.set([a, b, a + 1, b, b + 1, a + 1], k); k += 6; }
      const g = keep(new T.BufferGeometry()); g.setAttribute("position", new T.BufferAttribute(pos, 3)); g.setAttribute("aDist", new T.BufferAttribute(di, 4)); g.setAttribute("aWet", new T.BufferAttribute(we, 4)); g.setIndex(new T.BufferAttribute(idx, 1)); g.computeVertexNormals();
      const m = new T.Mesh(g, groundMat); m.castShadow = m.receiveShadow = true; scene.add(m);
    }
    const plain = keep(new T.PlaneGeometry(1500, 1500)); plain.rotateX(-Math.PI / 2);
    plain.setAttribute("aDist", new T.Float32BufferAttribute(new Array(16).fill(0), 4)); plain.setAttribute("aWet", new T.Float32BufferAttribute(new Array(16).fill(.78), 4));
    const valley = new T.Mesh(plain, groundMat); valley.position.y = -.25; valley.receiveShadow = true; scene.add(valley);
    /* far ridges fading into the haze: scenery only, seen from inside the ring */
    [[320, 34, "#8ba39c", 5], [430, 62, "#a9b8ae", 4], [560, 98, "#c3cabc", 3]].forEach(([rad, high, color, f], k) => {
      const P = [], I = [], n = 260; for (let i = 0; i <= n; i++) { const a = i / n * 2 * Math.PI, u = Math.cos(a) * f, v = Math.sin(a) * f, y = high * (.30 + .9 * ridged(u + 20, v + 20, 70 + k)); P.push(Math.cos(a) * rad, -4, Math.sin(a) * rad, Math.cos(a) * rad, y, Math.sin(a) * rad); if (i < n) I.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2); }
      const g = keep(new T.BufferGeometry()); g.setAttribute("position", new T.Float32BufferAttribute(P, 3)); g.setIndex(I); const m = new T.Mesh(g, keep(new T.MeshBasicMaterial({ color, fog: false, toneMapped: false, side: T.BackSide }))); m.renderOrder = -1; m.frustumCulled = false; scene.add(m);
    });

    /* ---- trees */
    function treeGeometry(kind) {
      const P = [], N = [], C = [], I = [], t = (1 + Math.sqrt(5)) / 2, V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map(v => { const l = Math.hypot(...v); return v.map(c => c / l); });
      const F = [0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1];
      const V1 = V.slice(), F1 = [], mid = new Map(), half = (i, j) => { const k = Math.min(i, j) + "_" + Math.max(i, j); if (!mid.has(k)) { const v = V[i].map((c, q) => c + V[j][q]), l = Math.hypot(...v); mid.set(k, V1.push(v.map(c => c / l)) - 1); } return mid.get(k); };
      for (let i = 0; i < F.length; i += 3) { const [a, b, c] = [F[i], F[i + 1], F[i + 2]], d = half(a, b), e = half(b, c), g = half(c, a); F1.push(a, d, g, d, b, e, g, e, c, d, e, g); }
      const blob = (x, y, z, a, b, r, fine) => { const o = P.length / 3; (fine ? V1 : V).forEach(v => { const k = .80 + .36 * r(), py = y + v[1] * b * k; P.push(x + v[0] * a * k, py, z + v[2] * a * k); const l = Math.hypot(v[0], v[1] + .35, v[2]); N.push(v[0] / l, (v[1] + .35) / l, v[2] / l); const s = .5 + .5 * smooth(y - b, y + b, py); C.push(s, s, s); }); (fine ? F1 : F).forEach(f => I.push(o + f)); };
      const r = rng("tree" + kind), o = 0, th = kind ? .82 : .45, tw = .045;
      for (const y of [0, th]) for (let k = 0; k < 3; k++) { const a = k * 2.094; P.push(Math.cos(a) * tw, y, Math.sin(a) * tw); N.push(Math.cos(a), 0, Math.sin(a)); C.push(.75, .52, .36); }
      for (let k = 0; k < 3; k++) { const a = o + k, b = o + (k + 1) % 3; I.push(a, a + 3, b, b, a + 3, b + 3); }
      if (kind) { blob(0, .92, 0, .36, .42, r, true); blob(.12, 1.30, .05, .22, .24, r); } else { blob(-.07, .58, .04, .47, .34, r, true); blob(.22, .80, -.08, .29, .25, r); }
      const g = keep(new T.BufferGeometry()); g.setAttribute("position", new T.Float32BufferAttribute(P, 3)); g.setAttribute("normal", new T.Float32BufferAttribute(N, 3)); g.setAttribute("color", new T.Float32BufferAttribute(C, 3)); g.setIndex(I); return g;
    }
    const grow = sh => { Object.assign(sh.uniforms, U); sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute vec4 aD; uniform vec4 uW;").replace("#include <begin_vertex>", "#include <begin_vertex>\nfloat grown = dot(aD, uW); transformed *= grown < 0. ? 0. : clamp(grown * .8 + .45, 0., 1.);"); };
    const treeMat = keep(new T.MeshLambertMaterial({ vertexColors: true })), treeShade = keep(new T.MeshDepthMaterial({ depthPacking: T.RGBADepthPacking })); treeShade.onBeforeCompile = grow;
    treeMat.onBeforeCompile = sh => {  // leaf-like light and dark speckle, so crowns do not look like smooth balls
      grow(sh); sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vLeaf;").replace("vec3 transformed", "vec3 transformed").replace("float grown", "vLeaf = position + instanceMatrix[3].xyz * .37; float grown");
      sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nuniform sampler2D uNoise; varying vec3 vLeaf;").replace("#include <color_fragment>", "#include <color_fragment>\nfloat lf = texture2D(uNoise, vLeaf.xy * .55 + vLeaf.z * .21).r * .5 + texture2D(uNoise, vLeaf.zy * 1.1 + vLeaf.x * .33).r * .5; diffuseColor.rgb *= .42 + 1.16 * lf;");
    };
    const treeGeo = [treeGeometry(0), treeGeometry(1)]; let treeMeshes = [], treeData = new Map();
    function plant(slots) {
      treeMeshes.forEach(m => { scene.remove(m); m.geometry.dispose(); m.dispose(); }); treeMeshes = []; treeData = new Map();
      const m4 = new T.Matrix4(), q = new T.Quaternion(), up = new T.Vector3(0, 1, 0), col = new T.Color();
      for (const R of regions) {
        const all = R.placed.flatMap(p => { const t = treesOf(p, R.height, slots); treeData.set(p.id, t); return t; });
        for (const kind of [0, 1]) {
          const list = all.filter(t => t.kind === kind), g = treeGeo[kind].clone(), d = new Float32Array(list.length * 4), m = new T.InstancedMesh(g, treeMat, list.length), big = Math.sqrt(SLOTS / slots);
          list.forEach((t, i) => { d.set(t.d, i * 4); const s = t.size * 1.22 * big; m.setMatrixAt(i, m4.compose(new T.Vector3(t.x + R.cx, t.y, t.z + R.cz), q.setFromAxisAngle(up, t.turn), new T.Vector3(s, s, s))); m.setColorAt(i, col.setHSL(.25 + .085 * t.tone, .38 + .16 * t.rnd, .155 + .10 * t.rnd)); });
          g.setAttribute("aD", new T.InstancedBufferAttribute(d, 4)); m.customDepthMaterial = treeShade; m.castShadow = true; m.receiveShadow = false; m.computeBoundingSphere(); scene.add(m); treeMeshes.push(m);
        }
      }
      renderer.shadowMap.needsUpdate = true;
    }

    /* ---- ponds, stems, selection ring, plan beams, mist, scanning light */
    const wetAttr = list => new T.InstancedBufferAttribute(new Float32Array(list.flatMap(p => p.s.habitat.water_availability)), 4), all = [...spots.values()];
    const pondGeo = keep(new T.CircleGeometry(1, 26)); pondGeo.rotateX(-Math.PI / 2); pondGeo.setAttribute("aWet", wetAttr(all));
    const pondMat = keep(new T.MeshStandardMaterial({ color: "#ffffff", roughness: .22, metalness: .1, transparent: true }));
    pondMat.onBeforeCompile = sh => { Object.assign(sh.uniforms, U); sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute vec4 aWet; uniform vec4 uW; varying float vWet; varying float vEdge;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvWet = dot(aWet, uW); vEdge = length(position.xz); transformed.xz *= .32 + 1.5 * vWet;");
      sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying float vWet, vEdge;").replace("#include <color_fragment>", "diffuseColor.rgb = mix(vec3(.22,.17,.08), vec3(.035,.17,.20), smoothstep(.1, .7, vWet)); diffuseColor.a = .96 * smoothstep(1., .90, vEdge);"); };
    const ponds = new T.InstancedMesh(pondGeo, pondMat, all.length), M = new T.Matrix4(); all.forEach((p, i) => ponds.setMatrixAt(i, M.makeTranslation(p.pond.x + p.R.cx, p.pond.y + .07, p.pond.z + p.R.cz))); ponds.frustumCulled = false; ponds.receiveShadow = true; scene.add(ponds);
    const LIFT = 3.1, stem = keep(new T.BufferGeometry()); stem.setAttribute("position", new T.Float32BufferAttribute(all.flatMap(p => [p.wx, p.y, p.wz, p.wx, p.y + LIFT - .6, p.wz]), 3));
    scene.add(new T.LineSegments(stem, keep(new T.LineBasicMaterial({ color: "#fff6df", transparent: true, opacity: .42 }))));
    const ring = new T.Mesh(keep(new T.RingGeometry(1.18, 1.32, 48)), keep(new T.MeshBasicMaterial({ color: "#8ff0b4", side: T.DoubleSide, transparent: true, opacity: .95, depthTest: false }))); ring.rotation.x = -Math.PI / 2; ring.renderOrder = 5; ring.visible = false; scene.add(ring);
    const planSites = data.sites.filter(s => s.in_plan).sort((a, b) => a.plan.order - b.plan.order), beamGeo = keep(new T.CylinderGeometry(.42, .75, 24, 14, 1, true)); beamGeo.translate(0, 12, 0);
    const beams = new T.InstancedMesh(beamGeo, keep(new T.ShaderMaterial({ transparent: true, depthWrite: false, side: T.DoubleSide, blending: T.AdditiveBlending, vertexShader: "varying float vH, vD; void main(){ vH = position.y / 24.; vec4 v = modelViewMatrix * instanceMatrix * vec4(position, 1.); vD = -v.z; gl_Position = projectionMatrix * v; }", fragmentShader: "varying float vH, vD; void main(){ gl_FragColor = vec4(1., .74, .26, mix(.10, .62, smoothstep(20., 110., vD)) * pow(1. - vH, 1.6)); }" })), planSites.length);
    planSites.forEach((s, i) => { const p = spots.get(s.site_id); beams.setMatrixAt(i, M.makeTranslation(p.wx, p.y, p.wz)); }); beams.frustumCulled = false; beams.renderOrder = 3; scene.add(beams);
    const mistGeo = keep(new T.PlaneGeometry(1, 1)); mistGeo.rotateX(-Math.PI / 2);
    const mistMat = keep(new T.ShaderMaterial({ transparent: true, depthWrite: false, uniforms: { uTime: U.uTime, uNoise: U.uNoise }, vertexShader: "varying vec2 vU; varying vec3 vP; void main(){ vU = uv; vec4 w = modelMatrix * vec4(position, 1.); vP = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }",
      fragmentShader: "varying vec2 vU; varying vec3 vP; uniform sampler2D uNoise; uniform float uTime; void main(){ float n = texture2D(uNoise, vP.xz * .0042 + vec2(uTime * .0016, vP.y * .17)).r * .65 + texture2D(uNoise, vP.xz * .013 - vec2(uTime * .0024, vP.y * .1)).r * .35; float e = smoothstep(.5, .20, length(vU - .5)) * smoothstep(12., 60., distance(vP, cameraPosition)); gl_FragColor = vec4(.93, .92, .86, smoothstep(.24, .72, n) * e * .50); }" }));
    const mist = new T.Group(); for (const [x, y, z, w, d] of [[0, 1.2, 20, 620, 460], [0, 2.7, -20, 560, 400], [0, 4.3, 0, 470, 330]]) { const m = new T.Mesh(mistGeo, mistMat); m.position.set(x, y, z); m.scale.set(w, 1, d); m.renderOrder = 2; mist.add(m); } scene.add(mist);
    const scanGeo = keep(new T.PlaneGeometry(130, 60)); scanGeo.rotateY(Math.PI / 2);
    const scanMesh = new T.Mesh(scanGeo, keep(new T.ShaderMaterial({ transparent: true, depthWrite: false, side: T.DoubleSide, blending: T.AdditiveBlending, uniforms: { uGlow: U.uGlow }, vertexShader: "varying vec2 vU; void main(){ vU = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }", fragmentShader: "varying vec2 vU; uniform float uGlow; void main(){ float a = pow(1. - vU.y, 1.5) * smoothstep(0., .12, vU.x) * smoothstep(1., .88, vU.x); gl_FragColor = vec4(.35, 1., .82, a * .33 * uGlow); }" }))); scanMesh.position.y = 28; scanMesh.visible = false; scanMesh.renderOrder = 6; scene.add(scanMesh);

    /* ---- 1,200 species marks in one draw call */
    const marks = data.sites.flatMap(s => s.species.map((x, i) => ({ s, x, i, p: spots.get(s.site_id), cell: CELL[data.species[i].guild], call: GL.CALLS.indexOf(x.call), pat: PATTERN[x.naive_pattern] })));
    const quad = keep(new T.InstancedBufferGeometry()); quad.setAttribute("position", new T.Float32BufferAttribute([-.5, -.5, 0, .5, -.5, 0, .5, .5, 0, -.5, .5, 0], 3)); quad.setIndex([0, 1, 2, 0, 2, 3]); quad.instanceCount = marks.length;
    const inst = (f, n) => new T.InstancedBufferAttribute(new Float32Array(marks.flatMap(f)), n);
    quad.setAttribute("aPos", inst(m => [m.p.wx, m.p.y + LIFT, m.p.wz], 3)); quad.setAttribute("aSeen", inst(m => m.x.seen.map(v => v ? 1 : 0), 4)); quad.setAttribute("aP", inst(m => m.x.p, 4)); quad.setAttribute("aInfo", inst(m => [m.call, m.cell, m.i, m.pat], 4));
    const vis = inst(() => [1], 1); quad.setAttribute("aVis", vis);
    const markMat = keep(new T.ShaderMaterial({ transparent: true, depthWrite: false, uniforms: U, vertexShader: `
      attribute vec3 aPos; attribute vec4 aSeen, aP, aInfo; attribute float aVis; uniform vec4 uW; uniform float uScan, uFrom, uTo, uOne; uniform vec3 uPick; varying vec2 vFar;
      varying vec2 vQ; varying vec4 vInfo; varying vec3 vState; varying float vPhase;
      void main(){
        float truth = aPos.x < uScan ? uTo : uFrom, late = uW.z + uW.w, p = dot(aP, uW), seen = dot(aSeen, uW), call = aInfo.x, size = 1.;
        if (truth > .5) { if (call > 4.5) size = .36; else if (call > 2.5 && call < 3.5) size = mix(.42, 1.08, p); }
        else { bool gone = aInfo.w > 1.5 && aInfo.w < 2.5 && late > .5; if (seen < .5 && !gone) size = .26; else size = .9; }
        vQ = position.xy + .5; vInfo = aInfo; vState = vec3(truth, p, seen); vPhase = fract(aPos.x * .37 + aPos.z * .71 + aInfo.z * .13);
        vec4 mv = viewMatrix * vec4(aPos, 1.); float far = clamp(-mv.z / 88., .80, 2.75);
        vFar = vec2(smoothstep(60., 150., -mv.z), uPick.z > .5 && distance(aPos.xz, uPick.xy) > .1 ? .30 : 1.);
        vec2 slot = uOne > .5 ? vec2(0., .5) : vec2(mod(aInfo.z, 5.) - 2., 1. - floor(aInfo.z / 5.)) * 1.06; if (uOne > .5) size *= 2.1;
        mv.xy += (slot + position.xy * size) * far * aVis; gl_Position = aVis < .5 ? vec4(2., 2., 2., 1.) : projectionMatrix * mv;
      }`, fragmentShader: `
      uniform sampler2D uAtlas; uniform float uTime; uniform vec4 uW; varying vec2 vQ, vFar; varying vec4 vInfo; varying vec3 vState; varying float vPhase;
      vec2 cell(float c, vec2 q){ return texture2D(uAtlas, vec2((c + clamp(q.x, .02, .98)) / 8., q.y)).rg; }
      void main(){
        vec2 t = cell(vInfo.y, vQ); float call = floor(vInfo.x + .5), p = vState.y, a = 0.; vec3 c = vec3(1.);
        if (vState.x < .5) {
          bool gone = vInfo.w > 1.5 && vInfo.w < 2.5 && uW.z + uW.w > .5;
          if (vState.z > .5) { c = mix(vec3(.10,.09,.06), vec3(.97,.92,.80), smoothstep(.3, .6, t.r)); a = max(t.r, t.g * .75); }
          else if (gone) { c = mix(vec3(.05), vec3(1.,.95,.82), smoothstep(.2, .6, t.g)); a = max(t.g, t.r * .50); }
          else { c = vec3(.97,.92,.80); a = cell(6., vQ).r * .30; }
        } else if (call < .5) { c = mix(mix(vec3(.10,.02,.02), vec3(.86,.18,.19), max(p, vFar.x * .75)), vec3(1.,.36,.36), smoothstep(.2, .6, t.g)); a = max(t.g, t.r * mix(.55, .95, p)); }
        else if (call < 2.5) { float s = call < 1.5 ? vQ.x + vQ.y : vQ.x - vQ.y; float hatch = smoothstep(.35, .5, abs(fract(s * 5.) - .5) * 2. ); float flick = .78 + .22 * sin(uTime * 3.4 + vPhase * 40.); c = mix(vec3(.02,.12,.10), vec3(.12,.95,.78), max(t.g, hatch)); a = max(t.g * .9, t.r * mix(.38, .85, hatch)) * flick; }
        else if (call < 3.5) { c = mix(vec3(.02,.06,.14), vec3(.27,.62,1.), smoothstep(.2, .5, t.r)); a = max(t.r * (.25 + .75 * p), t.g * .9); }
        else if (call < 4.5) { vec2 q = cell(5., vQ); c = mix(mix(vec3(.56,.62,.59), vec3(.03), q.g), vec3(1.), q.r); a = max(max(t.r * .62, t.g * .5), max(q.r, q.g * .9)); }
        else { c = vec3(.72,.80,.74); a = cell(6., vQ).r * (.20 + .45 * p); }
        a *= vFar.y; if (a < .02) discard; gl_FragColor = vec4(c, a);
      }` }));
    const markMesh = new T.Mesh(quad, markMat); markMesh.frustumCulled = false; markMesh.renderOrder = 4; scene.add(markMesh);

    /* ------------------------------------------------------------------------------------------------- filters, counts */
    const siteOk = s => (!S.region || s.region === S.region) && (!S.split || s.split === S.split), markOk = m => siteOk(m.s) && (!S.sp || m.x.species_id === S.sp) && (!S.label || m.x.call === S.label);
    let shown = marks;
    function counts(list = shown) {
      const n = { pairs: list.length, looksGone: 0, looksNew: 0, still: 0, never: 0, hidden: 0 }; GL.CALLS.forEach(c => { n[c] = 0; });
      for (const m of list) { n[m.x.call]++; n[["still", "looksNew", "looksGone", "never"][m.pat]]++; if (m.x.call === "GENUINE_LOSS" && m.pat < 2) n.hidden++; }
      return n;
    }
    const atWave = (w, list = shown) => ({ seen: list.reduce((a, m) => a + (m.x.seen[w] ? 1 : 0), 0), est: list.reduce((a, m) => a + m.x.p[w], 0) });
    function applyFilters() {
      shown = marks.filter(markOk); marks.forEach((m, i) => { vis.array[i] = markOk(m) ? 1 : 0; }); vis.needsUpdate = true; U.uOne.value = S.sp ? 1 : 0;
      beams.visible = S.plan; head(); legend(); labels(); ctx.save(); wake();
      if (filterEls.sp) for (const [k, e] of Object.entries(filterEls)) e.value = S[k];
      planBtn.setAttribute("aria-pressed", String(S.plan));
    }

    /* ---------------------------------------------------------------------------------------------- headline and legend */
    const headBig = h("div", { class: "big" }), headSmall = h("div", { class: "small" }), headBox = h("div", { class: "m3-head m3-glass" }, headBig, headSmall); ctx.extra.append(headBox);
    const B = (v, c) => h("b", { class: c || null }, fmt.n(v));
    function head() {
      const sweep = U.uGlow.value > 0, x = U.uScan.value, after = sweep ? shown.filter(m => m.p.wx < x) : shown, truth = U.uTo.value > .5;
      if (truth) { const n = counts(after); headBig.replaceChildren(B(n.GENUINE_LOSS, "loss"), " really gone, ", B(n.GHOST_DECLINE + n.GHOST_INCREASE, "ghost"), " only ghosts"); headSmall.textContent = `${fmt.n(n.hidden)} of the real losses still look present to the recorders. This is our best estimate, because only some of the sites have known answers.`; }
      else { const n = counts(after); headBig.replaceChildren(B(n.looksGone), " look gone, ", B(n.looksNew), " look new"); headSmall.textContent = "What you get by only counting what the recorders reported, early surveys (W0, W1) against late ones (W2, W3)."; }
      if (shown.length !== marks.length) headSmall.textContent += ` Filter on: ${fmt.n(shown.length)} of ${fmt.n(marks.length)} species-site pairs.`;
    }
    function legend() {
      const truth = S.lens === "truth", base = marks.filter(m => siteOk(m.s) && (!S.sp || m.x.species_id === S.sp)), n = counts(base), cell = S.sp ? CELL[data.species.find(s => s.species_id === S.sp).guild] : CELL.amphibian;
      const row = (img, text, v, title) => h("div", { class: "m3-key", style: { cursor: "default" }, title }, M3.img(img), text, h("b", {}, fmt.n(v)));
      ctx.legend(h("h3", {}, truth ? "Best estimate (press to show only one)" : "Recorder reports, early against late"),
        truth ? GL.CALLS.map(c => h("button", { class: "m3-key pick", type: "button", title: GL.HINT[c], "aria-pressed": String(S.label === c), onclick: () => { S.label = S.label === c ? "" : c; applyFilters(); } }, M3.img(c === "STABLE" ? icon(6, { fill: "#a9b7ae", size: 26 }) : callIcon(c, cell)), GL.LABEL[c], h("b", {}, fmt.n(n[c]))))
          : [row(icon(cell, { fill: "#f7ebcc" }), "Seen early and late", n.still), row(icon(cell, { fill: "#f7ebcc" }), "Looks new", n.looksNew), row(icon(cell, { fill: null, line: "#fff2d1" }), "Looks gone (empty shape)", n.looksGone), row(icon(6, { fill: "#a9a08a", size: 26 }), "Never seen", n.never)],
        h("p", {}, "Trees: canopy. Gaps: broken forest. Red soil: disturbance. Pond and green ground: water."));
    }

    /* ------------------------------------------------------------------------------------------------- labels over the map */
    const layer = h("div", { style: { position: "absolute", inset: 0, overflow: "hidden", pointerEvents: "none", zIndex: 2 } }); ctx.extra.append(layer);
    const regionEls = regions.map(R => ({ v: new T.Vector3(R.cx, R.top + 9, R.cz), el: layer.appendChild(h("button", { class: "m3-lab m3-region", type: "button", style: { pointerEvents: "auto" }, "aria-label": `${cap(R.name)} region summary`, onclick: () => regionPanel(R.name) }, R.name)) }));
    const costEls = planSites.map(s => { const p = spots.get(s.site_id); return { v: new T.Vector3(p.wx, p.y + LIFT + 3.4, p.wz), s, el: layer.appendChild(h("div", { class: "m3-lab m3-cost" }, `${s.plan.order} · cost ${s.plan.cost}`)) }; });
    const pick = { v: new T.Vector3(), el: layer.appendChild(h("div", { class: "m3-lab m3-pin-lab" })) }, tip = h("div", { class: "m3-tip m3-glass", hidden: true }); layer.append(tip);
    function labels() { costEls.forEach(c => { c.el.hidden = !S.plan || !siteOk(c.s); }); const p = S.site && spots.get(S.site); pick.el.hidden = !p; ring.visible = !!p; U.uPick.value.set(p ? p.wx : 0, p ? p.wz : 0, p ? 1 : 0); if (p) { pick.el.textContent = `${S.site} · ${fmt.n(p.s.elevation_m)} m`; pick.v.set(p.wx, p.y + LIFT + 2.9, p.wz); ring.position.set(p.wx, p.y + .5, p.wz); } }
    const tmp = new T.Vector3(); let W = 1, HH = 1;
    const screen = v => { tmp.copy(v).project(camera); return tmp.z > 1 ? null : [(tmp.x + 1) / 2 * W, (1 - tmp.y) / 2 * HH]; };
    const place = o => { if (o.el.hidden) return; const s = screen(o.v); o.el.style.visibility = s ? "visible" : "hidden"; if (s) o.el.style.transform = `translate(${s[0].toFixed(1)}px,${s[1].toFixed(1)}px) translate(-50%,-50%)`; };
    function nearest(x, y, max = 30) { let best = null, bd = max; const v = new T.Vector3(); for (const p of all) { if (!siteOk(p.s)) continue; for (const up of [.6, LIFT + .6]) { const s = screen(v.set(p.wx, p.y + up, p.wz)); if (!s) continue; const d = Math.hypot(s[0] - x, s[1] - y); if (d < bd) { bd = d; best = p; } } } return best; }

    /* --------------------------------------------------------------------------------------------------- time and lens */
    let t = S.wave, alive = true, playing = false, waveJob = 0, lensJob = 0;
    const slider = h("input", { type: "range", min: 0, max: 3, step: 1, value: S.wave, "aria-label": "Survey wave", "aria-valuetext": data.waves[S.wave], oninput: () => { stop(); setWave(+slider.value); } });
    const ticks = data.waves.map(w => h("b", {}, w)), now = h("div", { class: "now", "aria-live": "off" }), playBtn = h("button", { class: "m3-chip", type: "button", onclick: () => playing ? stop() : play() }, "▶ Play");
    function setT(v) {
      t = v; const i = Math.min(3, Math.floor(v + 1e-6)), f = i === 3 ? 0 : smooth(0, 1, v - i), w = [0, 0, 0, 0]; w[i] = 1 - f; if (i < 3) w[i + 1] = f; U.uW.value.set(...w);
      const exact = Math.abs(v - Math.round(v)) < 1e-6; ticks.forEach((b, k) => b.classList.toggle("on", exact && k === Math.round(v)));
      if (exact) { const a = atWave(Math.round(v)); now.textContent = `${data.waves[Math.round(v)]}: recorders report ${fmt.n(a.seen)} of ${fmt.n(shown.length)} species-site pairs, our estimate is ${fmt.n(a.est)}.`; }
      else now.textContent = `${data.waves[i]} to ${data.waves[i + 1]}: animation between two surveys, not data.`;
      if (exact || !renderer.shadowMap.enabled) renderer.shadowMap.needsUpdate = true; wake();
    }
    const tween = (ms, step, dead) => new Promise(done => { if (reduced || ms <= 0) { step(1); return done(true); } const t0 = performance.now(); active++; const f = () => { if (!alive || dead()) { active--; return done(false); } const k = Math.min(1, (performance.now() - t0) / ms); step(k); if (k < 1) requestAnimationFrame(f); else { active--; done(true); } }; requestAnimationFrame(f); });
    async function setWave(w, instant) {
      const my = ++waveJob, from = t; S.wave = w; slider.value = w; slider.setAttribute("aria-valuetext", data.waves[w]); ctx.save();
      await tween(instant ? 0 : 1300 * Math.max(.6, Math.abs(w - from)), k => setT(k >= 1 ? w : from + (w - from) * k), () => my !== waveJob);
    }
    function stop() { playing = false; waveJob++; playBtn.textContent = "▶ Play"; if (Math.abs(t - Math.round(t)) > 1e-6) setT(Math.round(t)); S.wave = Math.round(t); slider.value = S.wave; ctx.save(); }
    async function play() {
      if (playing) return; playing = true; playBtn.textContent = "❚❚ Pause"; if (t >= 3) await setWave(0, true);
      while (alive && playing && S.wave < 3) { await new Promise(r => setTimeout(r, 700)); if (!alive || !playing) return; await setWave(S.wave + 1); }
      if (alive && playing) { playing = false; playBtn.textContent = "▶ Play"; }
    }
    const lensBtns = [["recorders", "What the recorders say"], ["truth", "What is really true"]].map(([k, l]) => h("button", { type: "button", "data-l": k, "aria-pressed": "false", onclick: () => setLens(k) }, l));
    async function setLens(l, instant) {
      const my = ++lensJob, to = l === "truth" ? 1 : 0, was = U.uTo.value; S.lens = l; if (l !== "truth") S.label = "";
      lensBtns.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.l === l))); ctx.save(); shown = marks.filter(markOk); applyVis(); legend();
      const done = () => { U.uFrom.value = U.uTo.value = to; U.uScan.value = SCAN; U.uGlow.value = 0; scanMesh.visible = false; applyFilters(); setT(t); };
      if (instant || reduced || was === to) { done(); return; }
      U.uFrom.value = was; U.uTo.value = to; scanMesh.visible = true;
      const ok = await tween(2600, k => { const x = -SCAN + 2 * SCAN * k; U.uScan.value = x; U.uGlow.value = 1; scanMesh.position.x = x; head(); }, () => my !== lensJob);
      if (ok || my === lensJob) { done(); ctx.live(l === "truth" ? `Best estimate: ${headBig.textContent}` : `Recorders: ${headBig.textContent}`); }
    }
    const applyVis = () => { marks.forEach((m, i) => { vis.array[i] = markOk(m) ? 1 : 0; }); vis.needsUpdate = true; };

    /* ------------------------------------------------------------------------------------------------------------- camera */
    let flight = 0;
    const HOMEDIR = new T.Vector3(.10, .26, .95).normalize();
    function fly(target, dir, dist, ms = 1900) {
      const my = ++flight, p0 = camera.position.clone(), t0 = controls.target.clone(), p1 = target.clone().addScaledVector(dir, dist), arc = Math.min(26, p0.distanceTo(p1) * .10);
      return tween(ms, k => { const e = k * k * k * (k * (k * 6 - 15) + 10); controls.target.lerpVectors(t0, target, e); camera.position.lerpVectors(p0, p1, e); camera.position.y += Math.sin(Math.PI * e) * arc; camera.lookAt(controls.target); }, () => my !== flight);
    }
    const shift = () => !M3.phone() && ctx.panelOpen ? .18 : 0;
    function overview(slow) { const d = Math.min(455, Math.max(196, 236 / (2 * Math.tan(18 * Math.PI / 180) * camera.aspect))); return fly(new T.Vector3(7 + shift() * 90, M3.phone() ? 0 : 17, 4), HOMEDIR, d, slow ? 2600 : 1900); }
    function flyTo(p, dist = 23) {  // the lowest view angle, from the most open side, that no mountain blocks
      const eye = new T.Vector3(p.wx, p.y + 2.2, p.wz), ground = (x, z) => Math.max(...regions.map(R => R.height(x - R.cx, z - R.cz))), a0 = Math.atan2(p.z + 26, p.x); let best = null, cost = 1e9;
      for (let k = -4; k <= 4; k++) for (let e = .24; e < 1.2; e += .12) {
        const a = a0 + k * .3, d = new T.Vector3(Math.cos(a) * Math.cos(e), Math.sin(e), Math.sin(a) * Math.cos(e)); let ok = true;
        for (let q = .22; q <= 1.05 && ok; q += .11) if (ground(eye.x + d.x * dist * q, eye.z + d.z * dist * q) + 1.7 > eye.y + d.y * dist * q) ok = false;
        const c = e * 2 + Math.abs(k) * .16; if (ok && c < cost) { cost = c; best = d; }
      }
      const dir = best || new T.Vector3(0, .8, .6), side = new T.Vector3(dir.z, 0, -dir.x).normalize().multiplyScalar(shift() * dist * .9); return fly(eye.add(side), dir, dist);
    }
    function flySite(id, { quiet } = {}) { const p = spots.get(id); if (!p) return; S.site = id; ctx.save(); labels(); if (quiet) ctx.closePanel(true); else sitePanel(id); flyTo(p, M3.phone() ? 30 : 23); wake(); }
    const step = d => { const list = order.filter(id => siteOk(spots.get(id).s)); if (!list.length) return; const i = list.indexOf(S.site); flySite(list[i < 0 ? 0 : (i + d + list.length) % list.length]); canvas.focus({ preventScroll: true }); };

    /* ------------------------------------------------------------------------------------------------------------- panels */
    const NSs = "http://www.w3.org/2000/svg", sv = (n, a, ...c) => { const e = document.createElementNS(NSs, n); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); e.append(...c); return e; };
    function habChart([key, name, color], s) { const v = s.habitat[key]; return h("div", {}, h("b", {}, name), ` ${fmt.p(v[0], 0)} → ${fmt.p(v[3], 0)}`, sv("svg", { viewBox: "0 0 120 46", width: "100%", role: "img", "aria-label": `${name}: ${v.map((x, w) => `W${w} ${fmt.p(x, 0)}`).join(", ")}` }, ...v.flatMap((x, w) => [sv("rect", { x: 6 + w * 29, y: 34 - 30 * x, width: 20, height: Math.max(1, 30 * x), rx: 2, fill: color, opacity: w === S.wave ? 1 : .55 }), sv("text", { x: 16 + w * 29, y: 44, "text-anchor": "middle", "font-size": 8.5, fill: "#97a29b" }, `W${w}`)]))); }
    function spChart(x) {
      const X = w => 74 + w * 62, Yp = p => 62 - 34 * p, el = [sv("text", { x: 0, y: 14, "font-size": 10, fill: "#b9c2bc" }, "Recorders"), sv("text", { x: 0, y: 48, "font-size": 10, fill: "#b9c2bc" }, "Estimate"), sv("line", { x1: 60, x2: 276, y1: 62, y2: 62, stroke: "#ffffff22" }), sv("line", { x1: 60, x2: 276, y1: 28, y2: 28, stroke: "#ffffff14" })];
      el.push(sv("path", { d: `M${x.hi.map((p, w) => `${X(w)} ${Yp(p)}`).join("L")}L${[...x.lo].map((p, w) => `${X(w)} ${Yp(p)}`).reverse().join("L")}Z`, fill: "#7fd6a0", opacity: .22 }), sv("path", { d: `M${x.p.map((p, w) => `${X(w)} ${Yp(p)}`).join("L")}`, fill: "none", stroke: "#8fe0ab", "stroke-width": 2 }));
      x.seen.forEach((v, w) => el.push(sv("rect", { x: X(w) - 6, y: 4, width: 12, height: 12, rx: 3, fill: v ? "#f7ebcc" : "none", stroke: "#f7ebcc", "stroke-width": 1.4, opacity: v ? 1 : .55 }), sv("circle", { cx: X(w), cy: Yp(x.p[w]), r: 3, fill: "#8fe0ab" }), sv("text", { x: X(w), y: 75, "text-anchor": "middle", "font-size": 9.5, fill: w === S.wave ? "#b9efcb" : "#97a29b" }, `W${w}`)));
      return sv("svg", { viewBox: "0 0 280 78", width: "100%", role: "img", "aria-label": x.p.map((p, w) => `W${w}: recorders ${x.seen[w] ? "report it" : "silent"}, estimate ${fmt.p(p, 0)}`).join("; ") }, ...el);
    }
    const list = v => v.join(", ");
    function spCard(x, i) {
      const g = data.species[i].guild;
      return h("div", { class: "m3-sp" }, h("div", { class: "m3-sp-top" }, M3.img(callIcon(x.call, CELL[g])), h("div", {}, h("b", {}, x.species_id), h("div", { class: "faint" }, GUILD[g])), glCall(x.call)), spChart(x),
        h("div", { class: "row between small" }, h("span", { class: "muted" }, "Chance it is really gone"), h("span", {}, h("b", {}, fmt.p(x.p_loss, 0)), ` (${fmt.p(x.p_loss_lo, 0)} to ${fmt.p(x.p_loss_hi, 0)})`)),
        h("div", { class: "m3-range", "aria-hidden": "true" }, h("i", { style: { left: `${100 * x.p_loss_lo}%`, width: `${Math.max(1, 100 * (x.p_loss_hi - x.p_loss_lo))}%` } }), h("u", { style: { left: `calc(${100 * x.p_loss}% - 1px)` } })),
        h("p", {}, GL.plain(x.reason)), h("p", { class: "faint" }, `Visits from W0 to W3 with the recorder off: ${list(x.off)}. With the new software: ${list(x.f2)}.`),
        x.truth ? h("p", {}, h("b", {}, "Known answer (CAL): "), [...x.truth].map((c, w) => `W${w} ${c === "1" ? "there" : "not there"}`).join(", ")) : null);
    }
    function sitePanel(id) {
      const p = spots.get(id), s = p.s, n = counts(marks.filter(m => m.s === s)), rank = c => GL.CALLS.indexOf(c), list2 = s.species.map((x, i) => [x, i]).sort((a, b) => rank(a[0].call) - rank(b[0].call) || b[0].p_loss - a[0].p_loss);
      ctx.panel({ title: id, sub: `${cap(s.region)} region, ${fmt.n(s.elevation_m)} m high. The true answer is ${s.split === "CAL" ? "known" : "not known"} here.`, close: () => { S.site = ""; ctx.save(); labels(); wake(); }, body: [
        h("div", { class: "row" }, h("button", { class: "m3-chip", type: "button", onclick: () => step(-1) }, "← Previous"), h("button", { class: "m3-chip", type: "button", onclick: () => step(1) }, "Next →"), h("a", { class: "small", href: `#/ghost/${id}` }, "Open in Ghost Lens")),
        h("div", {}, h("b", { style: { color: "#ff9c9c" } }, plural(n.GENUINE_LOSS, "real loss", "real losses")), `, ${plural(n.GHOST_DECLINE + n.GHOST_INCREASE, "ghost")}, ${plural(n.GENUINE_GAIN, "real gain")}, ${n.UNCERTAIN} uncertain, ${n.STABLE} stable`),
        s.in_plan ? h("div", { class: "note" }, `In the field-check plan: visit ${s.plan.order}, cost ${s.plan.cost}. Check ${list([].concat(s.plan.top_species || []).map(v => v.species_id || v))}.`) : null,
        h("div", { class: "m3-hab" }, HAB.map(k => habChart(k, s))), h("div", {}, list2.map(([x, i]) => spCard(x, i)))] });
    }
    function regionPanel(name) {
      const r = data.regions[name], R = regions.find(x => x.name === name), sites = data.sites.filter(s => s.region === name), top = data.priority.top_blind_sites.filter(s => s.region === name).slice(0, 4);
      ctx.panel({ title: `${cap(name)} region`, sub: `${sites.length} sites, number ${r.priority_rank} of 3 to check first`, body: [
        kv({ "Real losses": `${fmt.n(r.genuine_losses_all)} (${fmt.n(r.genuine_losses_blind)} where the answer is not known)`, "False change": fmt.p(r.ghost_index, 0), "Still uncertain": fmt.n(r.uncertain_all), Elevation: `${fmt.n(Math.min(...sites.map(s => s.elevation_m)))} to ${fmt.n(Math.max(...sites.map(s => s.elevation_m)))} m` }),
        h("div", { class: "faint" }, "False change: the part of the change in counts that came from the recorders, not from the animals."),
        h("h3", {}, "Species most at risk"), h("ul", { class: "m3-list" }, r.top_species_at_risk.map(x => { const i = data.species.findIndex(s => s.species_id === x.species_id), g = data.species[i].guild; return h("li", {}, h("button", { type: "button", onclick: () => { S.sp = x.species_id; S.region = name; applyFilters(); setT(t); } }, M3.img(icon(CELL[g], { fill: "#ff9c9c" })), h("span", {}, h("b", {}, x.species_id), ` ${GUILD[g]}`, h("div", { class: "faint" }, `About ${fmt.n(x.expected_sites_lost)} sites lost. ${GL.VERDICT[x.verdict] || ""}: recorders ${GL.pts(x.naive_change)}, corrected ${GL.pts(x.corrected_change)}`)))); })),
        top.length ? h("h3", {}, "Sites to check first") : null, top.length ? h("ul", { class: "m3-list" }, top.map(s => h("li", {}, h("button", { type: "button", onclick: () => flySite(s.site_id) }, h("span", {}, h("b", {}, s.site_id), h("div", { class: "faint" }, `Most at risk: ${s.species.join(", ")}`)))))) : null] });
      fly(new T.Vector3(R.cx + shift() * 60, 11, R.cz), HOMEDIR, M3.phone() ? 185 : 112);
    }
    function table3() {
      const rows = [...shown].sort((a, b) => a.call - b.call || b.x.p_loss - a.x.p_loss);
      ctx.panel({ title: "Species at each site", sub: `${fmt.n(rows.length)} of ${fmt.n(marks.length)} species-site pairs. ● reported by the recorders, ○ silent.`, wide: true, body: h("div", { class: "table-wrap", style: { maxHeight: "none" } }, table([
        { label: "Site", render: m => h("button", { class: "linkish", type: "button", onclick: () => flySite(m.s.site_id) }, m.s.site_id) }, { label: "Region", render: m => cap(m.s.region) }, { label: "Elevation", num: true, render: m => `${fmt.n(m.s.elevation_m)} m` }, { label: "Answers", render: m => m.s.split },
        { label: "Species", render: m => `${m.x.species_id} · ${GUILD[data.species[m.i].guild]}` }, { label: "Best estimate", render: m => glCall(m.x.call) }, { label: "Chance really gone", num: true, render: m => fmt.p(m.x.p_loss, 0) }, { label: "Recorders W0 to W3", render: m => m.x.seen.map(v => v ? "●" : "○").join(" ") }, { label: "Estimate at W3", num: true, render: m => fmt.p(m.x.p[3], 0) }], rows).firstChild) });
    }

    /* ------------------------------------------------------------------------------------------------------------- bottom bar */
    const sel = (k, label, opts) => { const e = h("select", { "aria-label": label, onchange: () => { S[k] = e.value; applyFilters(); setT(t); } }, h("option", { value: "" }, label), opts.map(([v, l]) => h("option", { value: v }, l))); e.value = S[k]; return e; };
    const filterEls = { sp: sel("sp", "All species", data.species.map(s => [s.species_id, `${s.species_id} ${GUILD[s.guild]}`])), region: sel("region", "All regions", REGIONS.map(r => [r, cap(r)])), split: sel("split", "BLIND and CAL", [["BLIND", "BLIND sites"], ["CAL", "CAL sites"]]) };
    const planBtn = h("button", { class: "m3-chip", type: "button", "aria-pressed": String(S.plan), onclick: () => setPlan(!S.plan) }, "Field-check plan");
    function setPlan(v, quiet) { S.plan = v; applyFilters(); if (v && !quiet) ctx.note(`Field-check plan: ${data.plan.sites} sites, cost ${data.plan.spent} of a budget of ${data.plan.budget}. The numbers give the visiting order.`, 6000); }
    const filters = h("div", { class: "m3-filters" }, filterEls.sp, filterEls.region, filterEls.split), filterBtn = h("button", { class: "m3-chip m3-phone-only", type: "button", "aria-expanded": "false", onclick: () => filterBtn.setAttribute("aria-expanded", String(filters.classList.toggle("open"))) }, "Filters");
    ctx.bottom(h("div", { class: "m3-stackbar" }, h("div", { class: "m3-lens m3-glass", role: "group", "aria-label": "Ghost Lens switch" }, lensBtns),
      h("div", { class: "m3-bar m3-glass m3-ghostbar" }, h("div", { class: "m3-time" }, playBtn, slider, h("div", { class: "ticks" }, ticks), now), h("div", { class: "m3-ghostside" }, filters, h("div", { class: "row", style: { gap: "6px" } }, filterBtn, planBtn, h("button", { class: "m3-chip", type: "button", onclick: () => { ctx.closePanel(true); S.site = ""; labels(); overview(); } }, "Whole view"))))));
    ctx.search(m3Combo({ label: "Find a site", placeholder: "Find a site…", value: "", onpick: it => flySite(it.id), items: () => data.sites.filter(siteOk).map(s => ({ id: s.site_id, label: s.site_id, sub: `${cap(s.region)} · ${fmt.n(s.elevation_m)} m · ${s.split}` })) }));
    ctx.badge(h("span", {}, data.note === LABEL ? data.note : LABEL)); ctx.credits('No map tiles: this landscape is drawn on your computer with <a href="https://threejs.org/" target="_blank" rel="noopener">Three.js</a>. Data: The Ghost Population dataset, analysed by <a href="#/ghost">Ghost Lens</a>.');

    /* ------------------------------------------------------------------------------------------------------------- input */
    let hot = 0, active = 0, down = null, onScreen = true; const wake = (ms = 1600) => { hot = Math.max(hot, performance.now() + ms); };
    controls.addEventListener("start", () => { flight++; wake(); }); controls.addEventListener("change", () => wake(700));
    const at = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    canvas.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY]; });
    canvas.addEventListener("pointerup", e => { if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return; const p = nearest(...at(e), e.pointerType === "touch" ? 44 : 30); if (p) flySite(p.id); });
    canvas.addEventListener("pointermove", e => { if (e.buttons || e.pointerType === "touch") { tip.hidden = true; return; } const [x, y] = at(e), p = nearest(x, y); canvas.style.cursor = p ? "pointer" : "grab"; tip.hidden = !p; if (p) { const n = counts(marks.filter(m => m.s === p.s && markOk(m))), late = `${n.looksGone} look gone, ${n.looksNew} look new`; tip.textContent = `${p.id} · ${fmt.n(p.s.elevation_m)} m · ${p.s.split} · ${S.lens === "truth" ? `${n.GENUINE_LOSS} really gone, ${n.GHOST_DECLINE + n.GHOST_INCREASE} ghosts` : late}`; tip.style.left = `${Math.min(W - 170, Math.max(170, x))}px`; tip.style.top = `${Math.max(60, y)}px`; } });
    canvas.addEventListener("pointerleave", () => { tip.hidden = true; });
    canvas.addEventListener("keydown", e => {
      if (e.ctrlKey || e.metaKey || e.altKey) return; const k = e.key.toLowerCase(), d = camera.position.distanceTo(controls.target), f = new T.Vector3().subVectors(controls.target, camera.position).setY(0).normalize(), r = new T.Vector3(-f.z, 0, f.x), mv = (v, q) => { flight++; v.multiplyScalar(q * d * .08); camera.position.add(v); controls.target.add(v); };
      if (k === "arrowup") mv(f, 1); else if (k === "arrowdown") mv(f, -1); else if (k === "arrowright") mv(r, 1); else if (k === "arrowleft") mv(r, -1);
      else if (k === "+" || k === "=" || k === "-" || k === "_") { flight++; const q = k === "-" || k === "_" ? 1.15 : .87; if (d * q > 11 && d * q < 470) camera.position.sub(controls.target).multiplyScalar(q).add(controls.target); }
      else if (k === "n") step(1); else if (k === "p") step(-1); else if (/^[0-3]$/.test(k)) { stop(); setWave(+k); } else if (k === "l") setLens(S.lens === "truth" ? "recorders" : "truth"); else if (k === "h") overview(); else return;
      e.preventDefault(); wake();
    });

    /* ------------------------------------------------------------------------------------------------------------- drawing */
    const resize = () => { const r = host.getBoundingClientRect(); W = Math.max(1, r.width); HH = Math.max(1, r.height); renderer.setPixelRatio(ctx.low ? Math.min(devicePixelRatio || 1, 1) * .8 : Math.min(devicePixelRatio || 1, 1.5)); renderer.setSize(W, HH, false); camera.aspect = W / HH; camera.updateProjectionMatrix(); wake(); };
    const ro = new ResizeObserver(resize); ro.observe(host);
    const io = new IntersectionObserver(e => { onScreen = e[e.length - 1].isIntersecting; if (onScreen) wake(); }); io.observe(host);
    let raf = 0, last = 0, frames = 0, tick = performance.now(), run = 0;
    function frame(n) {
      raf = requestAnimationFrame(frame); if (!onScreen) { frames = 0; tick = n; return; }
      const busy = n < hot || active > 0; if (!busy && (reduced || n - last < 66)) { frames = 0; tick = n; return; }  // resting: about 15 pictures a second for the flicker and mist
      if (!reduced) U.uTime.value += Math.min(.1, (n - last) / 1000); last = n; if (controls.enableDamping) controls.update();
      if (camera.position.y < 1.5) camera.position.y = 1.5;
      renderer.render(scene, camera); regionEls.forEach(place); if (S.plan) costEls.forEach(place); if (S.site) place(pick); run++;
      if (busy) { frames++; if (n - tick >= 1000) { if (frames > 3) ctx.fps(Math.round(frames * 1000 / (n - tick))); frames = 0; tick = n; } } else { frames = 0; tick = n; }
    }
    function setLow(v) { sun.castShadow = !v; renderer.shadowMap.enabled = !v; mist.visible = !v; groundMat.needsUpdate = treeMat.needsUpdate = true; plant(v ? 60 : SLOTS); resize(); }
    const lost = e => { e.preventDefault(); ctx.note("The graphics card stopped the 3D view. Switch to another view and back to restart it.", 0); }; canvas.addEventListener("webglcontextlost", lost);

    plant(ctx.low ? 60 : SLOTS); if (ctx.low) { sun.castShadow = false; renderer.shadowMap.enabled = false; mist.visible = false; }
    resize(); camera.position.set(30, 170, 330); controls.target.set(0, 5, 2); camera.lookAt(controls.target); setT(S.wave);
    U.uFrom.value = U.uTo.value = S.lens === "truth" ? 1 : 0; lensBtns.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.l === S.lens))); applyFilters();
    renderer.compile(scene, camera); raf = requestAnimationFrame(frame); if (S.site) flySite(S.site); else overview(true);

    return {
      data, counts, atWave, regions, spots, overview, flySite, setWave, setLens, setPlan, play, stop, table: table3, setLow, regionPanel, get shown() { return shown; }, get frames() { return run; }, info: () => ({ calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, memory: { ...renderer.info.memory } }),
      trees: w => new Map([...treeData].map(([id, l]) => [id, treeCount(l, w)])), get slots() { return ctx.low ? 60 : SLOTS; }, camera, controls, renderer,
      clearSite() { S.site = ""; ctx.save(); labels(); wake(); },
      reset() { stop(); Object.assign(S, { site: "", sp: "", label: "", region: "", split: "", plan: false }); ctx.closePanel(true); applyFilters(); },
      destroy() {
        alive = false; flight++; waveJob++; lensJob++; cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); canvas.removeEventListener("webglcontextlost", lost); controls.dispose();
        treeMeshes.forEach(m => { m.geometry.dispose(); m.dispose(); }); ponds.dispose(); beams.dispose(); sun.shadow.map?.dispose(); trash.forEach(o => o.dispose()); scene.clear(); renderer.dispose(); renderer.forceContextLoss(); canvas.remove();
      },
    };
  }
  return { create, layoutRegion, treesOf, treeCount, Y, REGIONS, LABEL };
})();
if (typeof module !== "undefined") module.exports = Map3DGhost;  // the layout can be checked in Node without a browser
