"""The outlined copy of a video: every animal covered by its species colour, moving with it, and a key with the counts.

The outlines were found on a few frames per second ("key" frames, video_animals.py). In between, they are carried along
with the motion of the picture (dense optical flow), forward from the key before and backward from the key after, and the
two are blended. People are blurred for the whole stretch between two keys in which either key shows them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..ml import paint

SIDE = 960        # longer side of the finished video
FPS = 12.5
MOST = 1600       # finished frames; a long video gets fewer per second instead of taking for ever
FEW = 4           # up to this many animals of one kind get a name label; larger groups are explained by the key


def _flow(dis, a, b):
    """For every cell of picture b: where it was in picture a."""
    import cv2

    f = dis.calc(b, a, None)
    h, w = f.shape[:2]
    return cv2.resize(f, (w // 2, h // 2), interpolation=cv2.INTER_AREA) / 2.0


def _carry(scores: list[np.ndarray], flow) -> list[np.ndarray]:
    import cv2

    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + flow[..., 0].astype(np.float32), gy + flow[..., 1].astype(np.float32)
    return [cv2.remap(s, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-60.0) for s in scores]


def _hide(rgb: np.ndarray, a: list, b: list) -> np.ndarray:
    """Blur every person box of both keys and the whole path between a box and its nearest partner in the other key."""
    import cv2

    boxes = [list(x) for x in a + b]
    for x in a:
        for y in sorted(b, key=lambda y: abs(x[0] - y[0]) + abs(x[1] - y[1]))[:1]:
            x0, y0 = min(x[0], y[0]), min(x[1], y[1])
            boxes.append([x0, y0, max(x[0] + x[2], y[0] + y[2]) - x0, max(x[1] + x[3], y[1] + y[3]) - y0])
    if not boxes:
        return rgb
    H, W = rgb.shape[:2]
    out = rgb.copy()
    for x, y, w, h in boxes:
        x0, y0 = int(max(0, (x - 0.08 * w) * W)), int(max(0, (y - 0.08 * h) * H))
        x1, y1 = int(min(W, (x + 1.08 * w) * W) + 1), int(min(H, (y + 1.08 * h) * H) + 1)
        if x1 - x0 > 1 and y1 - y0 > 1:
            out[y0:y1, x0:x1] = cv2.GaussianBlur(rgb[y0:y1, x0:x1], (0, 0), max(6.0, max(H, W) / 60))
    return out


def _frame(rgb, key, scores: dict, people_a, people_b):
    from PIL import Image

    H, W = rgb.shape[:2]
    rgb = _hide(rgb, people_a, people_b)
    shown = []
    for a in key["all"]:
        if a["track"] in scores:
            m = paint.mask_of(scores[a["track"]], (W, H))
            if m.any():
                shown.append(dict(a, mask=m, rgb=tuple(int(a["colour"][i:i + 2], 16) for i in (1, 3, 5))))
    im = Image.fromarray(paint.fill(rgb, [dict(mask=s["mask"], colour=s["rgb"]) for s in shown]))
    alike = {}
    for s in shown:
        alike[s["group"], s["taxon_id"]] = alike.get((s["group"], s["taxon_id"]), 0) + 1
        ys, xs = np.nonzero(s["mask"])
        s["bbox"] = [xs.min() / W, ys.min() / H, (xs.max() - xs.min()) / W, (ys.max() - ys.min()) / H]
    names = [dict(s, label=s["name"], number=0) for s in shown if s["name"] and alike[s["group"], s["taxon_id"]] <= FEW]
    paint.labels(im, names, few=len(names))
    c = key["counts"]
    paint.key(im, c["legend"], c["total"])
    return np.asarray(im)


class _Sound:
    """The original sound, re-encoded and handed over in step with the pictures."""

    def __init__(self, src, out):
        import av

        from .extract import _open

        self.c = _open(src)
        a = next((s for s in self.c.streams if s.type == "audio"), None)
        self.on = a is not None
        if self.on:
            self.out, self.t = out, 0.0
            self.stream = out.add_stream("aac", rate=44100)
            self.stream.layout = "stereo"
            self.res = av.AudioResampler(format="fltp", layout="stereo", rate=44100)
            self.frames = self.c.decode(a)

    def until(self, t: float | None):
        """Write sound up to time t (None: to the end)."""
        while self.on and (t is None or self.t <= t):
            try:
                fr = next(self.frames)
            except Exception:  # the end, or a damaged track: the pictures go on without sound
                self.on = False
                for p in self.stream.encode(None):
                    self.out.mux(p)
                break
            self.t = float(fr.time) if fr.time is not None else self.t + fr.samples / max(1, fr.sample_rate)
            for x in self.res.resample(fr):
                x.pts = None
                for p in self.stream.encode(x):
                    self.out.mux(p)


def render(src, out, keys: list[dict], duration_s: float | None, progress=lambda share: None) -> dict:
    """keys: from video_animals.analyse. Writes an MP4 (H.264, original sound as AAC). Returns dict(file, frames, fps)."""
    from fractions import Fraction

    import av
    import cv2

    from .extract import _open, _to_pil

    fps = float(np.clip(MOST / max(1e-6, duration_s or 60.0), 2.0, FPS))
    keys = sorted(keys, key=lambda k: k["time_s"])
    for i, k in enumerate(keys):  # an animal of a neighbouring key may still be on its way in or out
        near = {a["track"]: a for j in (i - 1, i + 1) if 0 <= j < len(keys) for a in keys[j]["animals"]}
        k["all"] = list((near | {a["track"]: a for a in k["animals"]}).values())
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    grid = next((a["score"].shape for k in keys for a in k["animals"]), None)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.mp4")
    c, o = _open(src), av.open(str(tmp), "w", options=dict(movflags="+faststart"))
    n, tick = 0, Fraction(1, 90000)
    buf: list[tuple] = []  # (time, picture, small grey picture) from the key before up to, not including, the next key
    before, waiting = None, list(keys)
    ov = sound = None

    def write(t, rgb):
        nonlocal n
        fr = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        fr.pts, fr.time_base = int(round(t / tick)), tick
        for p in ov.encode(fr):
            o.mux(p)
        sound.until(t)
        n += 1

    def finish(a, b, b_grey):
        """Paint and write the buffered pictures between key a and key b (either may be missing)."""
        fwd, bwd = [None] * len(buf), [None] * len(buf)
        if a is not None and a["animals"] and buf:
            cur = fwd[0] = [x["score"].astype(np.float32) for x in a["animals"]]
            for i in range(1, len(buf)):
                cur = fwd[i] = _carry(cur, _flow(dis, buf[i - 1][2], buf[i][2]))
        if b is not None and b["animals"]:
            cur, last = [x["score"].astype(np.float32) for x in b["animals"]], b_grey
            for i in range(len(buf) - 1, -1, -1):
                cur = bwd[i] = _carry(cur, _flow(dis, last, buf[i][2]))
                last = buf[i][2]
        for i, (t, rgb, _) in enumerate(buf):
            w = 0.0 if b is None else 1.0 if a is None else float(np.clip((t - a["time_s"]) / max(1e-6, b["time_s"] - a["time_s"]), 0, 1))
            fa = {} if fwd[i] is None else dict(zip([x["track"] for x in a["animals"]], fwd[i]))
            fb = {} if bwd[i] is None else dict(zip([x["track"] for x in b["animals"]], bwd[i]))
            now = {k: (1 - w) * fa[k] + w * fb[k] for k in fa.keys() & fb.keys()}
            now |= {k: v for k, v in fa.items() if k not in fb and w < 0.5} | {k: v for k, v in fb.items() if k not in fa and w >= 0.5}
            key = a if a is not None and (w < 0.5 or b is None) else b
            if key is not None:
                rgb = _frame(rgb, key, now, a["people"] if a else [], b["people"] if b else [])
            write(t, rgb)
        buf.clear()

    try:
        vs = next(s for s in c.streams if s.type == "video")
        vs.thread_type = "AUTO"
        next_t = -1.0
        for fr in c.decode(vs):
            t = float(fr.time) if fr.time is not None else None
            if t is None:
                continue
            at_key = bool(waiting) and t >= waiting[0]["time_s"] - 0.006
            if not at_key and t + 1e-6 < next_t:
                continue
            next_t = max(next_t + 1 / fps, t + 0.5 / fps)
            rgb = np.asarray(_to_pil(fr, SIDE).convert("RGB"))
            rgb = np.ascontiguousarray(rgb[: rgb.shape[0] // 2 * 2, : rgb.shape[1] // 2 * 2])  # H.264 needs even sides
            if ov is None:
                ov = o.add_stream("libx264", rate=round(fps))
                ov.height, ov.width, ov.pix_fmt = rgb.shape[0], rgb.shape[1], "yuv420p"
                ov.options = dict(crf="21", preset="veryfast")
                ov.codec_context.time_base = tick
                sound = _Sound(src, o)
            gh, gw = grid or (rgb.shape[0] // 8, rgb.shape[1] // 8)
            grey = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (gw * 2, gh * 2), interpolation=cv2.INTER_AREA)
            if at_key:
                k = waiting.pop(0)
                while waiting and t >= waiting[0]["time_s"] - 0.006:
                    k = waiting.pop(0)
                finish(before, k, grey)
                before = k
                progress(1 - len(waiting) / len(keys))
            buf.append((t, rgb, grey))
            if len(buf) > 240:  # a very long stretch without keys: do not keep it all in memory
                finish(before, None, None)
                before = None
        finish(before, None, None)
        if ov is None:
            raise ValueError("the video has no pictures")
        for p in ov.encode(None):
            o.mux(p)
        sound.until(None)
        sound.c.close()
    finally:
        c.close()
        o.close()
    tmp.replace(out)
    return dict(file=str(out), frames=n, fps=round(fps, 1))
