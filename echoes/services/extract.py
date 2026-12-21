"""Non-AI media extraction from videos (PyAV, the FFmpeg libraries): probing, frame sampling across the whole video,
blur / darkness / near-duplicate filtering with the existing image-quality measures, and audio-track extraction to the
format the acoustic agent reads (mono WAV, 32 kHz). The original video file is only read, never modified."""
from __future__ import annotations

from pathlib import Path

import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".webm", ".avi", ".m4v"}
AUDIO_SR = 32000


class ExtractError(Exception):
    pass


def _open(path):
    import av

    try:
        return av.open(str(path))
    except Exception as e:  # av.error.FFmpegError and OS errors
        raise ExtractError(f"not a readable video file: {getattr(e, 'strerror', None) or e}") from e  # no server path in the message


def probe(path) -> dict:
    c = _open(path)
    try:
        vs = next((s for s in c.streams if s.type == "video"), None)
        if vs is None:
            raise ExtractError("the file has no video stream")
        aus = next((s for s in c.streams if s.type == "audio"), None)
        dur = c.duration / 1e6 if c.duration else None
        if not dur and vs.duration and vs.time_base:
            dur = float(vs.duration * vs.time_base)
        if not dur:  # e.g. browser (MediaRecorder) WebM files carry no duration: read packet timestamps
            last = 0.0
            for pkt in c.demux(vs):
                if pkt.pts is not None and pkt.time_base:
                    last = max(last, float(pkt.pts * pkt.time_base))
            dur = last or None
        fps = float(vs.average_rate) if vs.average_rate else None
        return dict(duration_s=dur, width=vs.codec_context.width, height=vs.codec_context.height, fps=fps,
                    video_codec=vs.codec_context.name, has_audio=aus is not None,
                    audio_codec=aus.codec_context.name if aus is not None else None,
                    container=c.format.name, size_bytes=Path(path).stat().st_size)
    finally:
        c.close()


def _to_pil(frame, max_side=1280):
    im = frame.to_image()
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    return im


def sample_frames(path, duration_s: float | None, every_s: float, max_frames: int) -> list[tuple[float, "Image.Image"]]:
    """Up to `max_frames` frames spread evenly across the whole video (one per `every_s` seconds for short videos)."""
    n = max(1, min(int(max_frames), int((duration_s or 0) // max(every_s, 0.05)) + 1)) if duration_s else int(max_frames)
    targets = [duration_s * (i + 0.5) / n for i in range(n)] if duration_s else None
    c = _open(path)
    out = []
    try:
        vs = next(s for s in c.streams if s.type == "video")
        vs.thread_type = "AUTO"
        if targets is None:  # unknown duration: take the first frames at about every_s spacing
            last = -1e9
            for fr in c.decode(vs):
                t = float(fr.time or 0.0)
                if t - last >= every_s:
                    out.append((t, _to_pil(fr)))
                    last = t
                    if len(out) >= max_frames:
                        break
            return out
        ti = 0
        for fr in c.decode(vs):  # sequential decode: robust for every container, including WebM without cues
            t = float(fr.time) if fr.time is not None else None
            if t is None:
                continue
            while ti < len(targets) and t >= targets[ti]:
                if not out or out[-1][0] != t:
                    out.append((t, _to_pil(fr)))
                ti += 1
            if ti >= len(targets):
                break
        return out
    finally:
        c.close()


def frame_quality(im) -> dict:
    from ..ml.vision.quality import phash, quality_dict

    q = quality_dict(im)
    return dict(sharpness=q["blur_laplacian_var"], brightness=q["brightness"], monochrome=q["monochrome"], phash=phash(im))


def _hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def select_clear(frames: list[tuple[float, object]], max_images: int, min_sharpness: float, min_brightness: float,
                 hamming: int) -> tuple[list[dict], dict]:
    """Drop blurred, dark and near-duplicate frames; keep the clearest `max_images`, in time order."""
    rows = []
    for t, im in frames:
        q = frame_quality(im)
        q.update(time_s=t, image=im, dark=q["brightness"] < min_brightness, blurred=q["sharpness"] < min_sharpness)
        q["clear"] = not q["dark"] and not q["blurred"]
        rows.append(q)
    kept, dups = [], 0
    for r in sorted([r for r in rows if r["clear"]], key=lambda r: -r["sharpness"]):
        if any(_hamming(r["phash"], k["phash"]) <= hamming for k in kept):
            dups += 1
            continue
        kept.append(r)
        if len(kept) >= max_images:
            break
    kept.sort(key=lambda r: r["time_s"])
    info = dict(candidates=len(rows), dark=sum(r["dark"] for r in rows), blurred=sum(r["blurred"] and not r["dark"] for r in rows),
                near_duplicates=dups, kept=len(kept))
    return kept, dict(info, all=rows)


def save_frame(im, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=90)
    return str(path)


def extract_audio(path, out_wav: Path, sr: int = AUDIO_SR) -> dict:
    """Decode the audio track, mix to mono, resample to `sr` and write a 16-bit WAV."""
    import av
    import soundfile as sf

    c = _open(path)
    try:
        aus = next((s for s in c.streams if s.type == "audio"), None)
        if aus is None:
            return dict(has_audio=False, reason="No audio found in this video")
        res = av.AudioResampler(format="flt", layout="mono", rate=sr)
        chunks = []
        for fr in c.decode(aus):
            for f in res.resample(fr):
                chunks.append(f.to_ndarray().reshape(-1))
        for f in res.resample(None):
            chunks.append(f.to_ndarray().reshape(-1))
    except av.error.FFmpegError as e:
        return dict(has_audio=False, reason=f"the audio track could not be decoded: {e}")
    finally:
        c.close()
    x = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
    if x.size < sr // 2:
        return dict(has_audio=False, reason="No audio found in this video (the audio track is empty)")
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, np.clip(x, -1, 1), sr, subtype="PCM_16")
    return dict(has_audio=True, path=str(out_wav), duration_s=x.size / sr, sample_rate=sr, silent=peak < 1e-4)
