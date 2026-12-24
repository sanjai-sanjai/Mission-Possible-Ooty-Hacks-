/* Keep each outline on its animal in the live picture. An answer belongs to a picture taken some seconds ago, and the
   animals have moved since. While the server is looking, small grey copies of the camera picture are kept (about 5 a
   second). When the answer arrives, every animal is followed through them up to now, and from then on in each new copy.
   Following means: find the same pattern of light and dark again, close to where it was. An animal that cannot be found
   again is marked `lost`, and its outline is hidden until the next answer: no outline is better than a wrong one. */
"use strict";

const FOLLOW = { width: 200, every: 200, reach: 6, points: 140, same: 0.55, learn: 0.12, patience: 2 };

class OutlineFollow {
  constructor() { this.cv = document.createElement("canvas"); this.g = this.cv.getContext("2d", { willReadFrequently: true }); this.clear(); }
  clear() { this.first = null; this.since = []; this.animals = []; }

  /* small grey copy of a picture (a video or a canvas) */
  copy(src, W, H) {
    const w = FOLLOW.width, k = Math.max(40, Math.round(w * H / W));
    if (this.cv.width !== w || this.cv.height !== k) { this.cv.width = w; this.cv.height = k; }
    this.g.drawImage(src, 0, 0, w, k);
    const d = this.g.getImageData(0, 0, w, k).data, v = new Float32Array(w * k);
    for (let i = 0; i < v.length; i++) v[i] = 0.3 * d[4 * i] + 0.59 * d[4 * i + 1] + 0.11 * d[4 * i + 2];
    return { v, w, h: k };
  }

  /* the picture that is being sent to the server */
  sent(src, W, H) { this.first = this.copy(src, W, H); this.since = []; }

  /* the answer for that picture */
  answer(animals) {
    const p = this.first;
    this.animals = p ? animals.filter(a => a.bbox).map(a => this.learn(a, p)) : [];
    for (const q of this.since) this.step(q);
    this.first = null; this.since = [];
  }

  /* a new camera picture */
  next(src, W, H) {
    const p = this.copy(src, W, H);
    if (this.first) { this.since.push(p); if (this.since.length > 200) this.since.splice(1, 1); }
    this.step(p);
  }

  learn(a, p) {
    const [bx, by, bw, bh] = a.bbox, x0 = bx * p.w, y0 = by * p.h, w = bw * p.w, h = bh * p.h;
    const gap = Math.max(1, Math.sqrt(w * h / FOLLOW.points)), shape = a.shape || [], xs = [], ys = [];
    const holds = (x, y) => {
      let yes = !shape.length;
      for (const s of shape) for (let i = 0, j = s.length - 1; i < s.length; j = i++) {
        const [ax, ay] = s[i], [cx, cy] = s[j];
        if ((ay > y) !== (cy > y) && x < (cx - ax) * (y - ay) / (cy - ay) + ax) yes = !yes;
      }
      return yes;
    };
    for (let y = y0 + gap / 2; y < y0 + h; y += gap) for (let x = x0 + gap / 2; x < x0 + w; x += gap) if (holds(x / p.w, y / p.h)) { xs.push(Math.round(x)); ys.push(Math.round(y)); }
    const t = { a, xs, ys, dx: 0, dy: 0, vx: 0, vy: 0, bad: 0, look: null };
    t.look = this.read(t, p, 0, 0);
    a.moved = [0, 0]; a.lost = false;
    return t;
  }

  /* the grey values of an animal's points at a place; null when it is mostly outside the picture */
  read(t, p, dx, dy) {
    const n = t.xs.length, out = new Float32Array(n); let seen = 0, sum = 0;
    for (let i = 0; i < n; i++) {
      const x = t.xs[i] + dx, y = t.ys[i] + dy;
      if (x < 0 || y < 0 || x >= p.w || y >= p.h) { out[i] = NaN; continue; }
      out[i] = p.v[y * p.w + x]; sum += out[i]; seen++;
    }
    if (seen < 6 || seen < 0.4 * n) return null;
    const mean = sum / seen; let dev = 0;
    for (let i = 0; i < n; i++) { out[i] = Number.isNaN(out[i]) ? 0 : out[i] - mean; dev += out[i] * out[i]; }
    dev = Math.sqrt(dev / seen);
    for (let i = 0; i < n; i++) out[i] /= Math.max(dev, 4);   // below 4 grey levels it is noise, not a pattern
    return out;
  }
  like(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s / a.length; }

  step(p) {
    for (const t of this.animals) {
      if (t.a.lost || !t.look) { t.a.lost = true; continue; }
      let best = -1, bx = t.dx, by = t.dy, now = null; const R = FOLLOW.reach, gx = t.dx + Math.round(t.vx), gy = t.dy + Math.round(t.vy);
      const flat = 1 - Math.min(1, this.like(t.look, t.look));   // hardly any pattern: expect less
      const at = (x, y) => {
        const v = this.read(t, p, x, y); if (!v) return;
        const s = this.like(t.look, v) - 0.004 * Math.hypot(x - gx, y - gy);   // of two equal places, the nearer one
        if (s > best) { best = s; bx = x; by = y; now = v; }
      };
      for (let y = -R; y <= R; y += 2) for (let x = -R; x <= R; x += 2) at(gx + x, gy + y);   // every second place first
      if (now) for (let y = -1, cx = bx, cy = by; y <= 1; y++) for (let x = -1; x <= 1; x++) if (x || y) at(cx + x, cy + y);
      if (!now || best < FOLLOW.same - 0.4 * flat) { if (++t.bad > FOLLOW.patience) t.a.lost = true; continue; }
      t.bad = 0; t.vx = 0.5 * t.vx + 0.5 * (bx - t.dx); t.vy = 0.5 * t.vy + 0.5 * (by - t.dy); t.dx = bx; t.dy = by;
      for (let i = 0; i < now.length; i++) t.look[i] += FOLLOW.learn * (now[i] - t.look[i]);
      t.a.moved = [bx / p.w, by / p.h];
    }
  }
}
