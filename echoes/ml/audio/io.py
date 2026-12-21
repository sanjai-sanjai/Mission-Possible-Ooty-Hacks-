"""Audio decoding, signal quality and acoustic features. Works on any format FFmpeg (PyAV) can read."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

SR = 32_000          # Perch 2 sample rate
WIN = 5 * SR         # Perch 2 window: 5 s
ALLOWED_EXT = {".wav", ".mp3", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".mp4", ".webm", ".opus", ".wma", ".aif", ".aiff"}


class AudioDecodeError(Exception):
    pass


def decode(path: str | Path, sr: int = SR, max_seconds: float | None = None) -> tuple[np.ndarray, dict]:
    """Decode to mono float32 at `sr`. Truncated files keep every frame that decoded cleanly."""
    import av

    info = {"path": str(path)}
    chunks, total = [], 0
    limit = int(max_seconds * sr) if max_seconds else None
    try:
        container = av.open(str(path))
    except Exception as e:  # not a media file, unsupported, or corrupt header
        raise AudioDecodeError(f"cannot open: {getattr(e, 'strerror', None) or e}") from e  # no server path in the message
    try:
        streams = [s for s in container.streams if s.type == "audio"]
        if not streams:
            raise AudioDecodeError("no audio stream")
        st = streams[0]
        info.update(source_sr=st.rate or st.codec_context.sample_rate, channels=st.channels or st.codec_context.channels,
                    codec=st.codec_context.name, container=container.format.name)
        res = av.AudioResampler(format="flt", layout="mono", rate=sr)
        truncated = False
        try:
            for frame in container.decode(st):
                for out in res.resample(frame):
                    a = out.to_ndarray().reshape(-1)
                    chunks.append(a)
                    total += a.size
                if limit and total >= limit:
                    break
        except Exception:  # damaged or cut stream: keep what decoded
            truncated = True
        try:
            for out in res.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
        except Exception:
            pass
    finally:
        container.close()
    if not chunks:
        raise AudioDecodeError("no decodable audio frames")
    x = np.concatenate(chunks).astype(np.float32)
    if limit:
        x = x[:limit]
    if x.size < sr // 4:
        raise AudioDecodeError("shorter than 0.25 s")
    if not np.isfinite(x).all():
        x = np.nan_to_num(x)
    info.update(duration=x.size / sr, truncated_stream=truncated)
    return x, info


def windows(x: np.ndarray, hop: int = WIN, win: int = WIN, min_tail: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Cut into Perch windows. The tail window is zero-padded if at least `min_tail` samples remain."""
    starts = list(range(0, max(1, x.size - win + 1), hop))
    if not starts:
        starts = [0]
    last = starts[-1] + win
    if x.size - last >= min_tail:
        starts.append(last if hop == win else starts[-1] + hop)
    out = np.zeros((len(starts), win), np.float32)
    for i, s in enumerate(starts):
        seg = x[s:s + win]
        out[i, :seg.size] = seg
    return out, np.array(starts) / SR


@dataclass
class AudioQuality:
    duration_s: float
    rms_dbfs: float
    peak: float
    clipping_fraction: float
    silence_fraction: float
    snr_db: float
    dc_offset: float
    spectral_flatness: float
    band_energy_ratio: float  # energy 1-10 kHz (most animal calls) / total


def frame_rms_db(x: np.ndarray, frame: int = 1024) -> np.ndarray:
    n = max(1, x.size // frame)
    f = x[: n * frame].reshape(n, frame)
    return 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-12)


def quality(x: np.ndarray, sr: int = SR) -> AudioQuality:
    """Measured signal statistics. SNR: loud frames (90th percentile) over the noise floor (20th percentile)."""
    db = frame_rms_db(x)
    snr = float(np.percentile(db, 90) - np.percentile(db, 20)) if db.size > 4 else 0.0
    spec = np.abs(np.fft.rfft(x[: min(x.size, 30 * sr)] * 1.0)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(min(x.size, 30 * sr), 1 / sr)
    flat = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
    band = float(spec[(freqs >= 1000) & (freqs <= 10000)].sum() / spec.sum())
    return AudioQuality(
        duration_s=x.size / sr, rms_dbfs=float(10 * np.log10(np.mean(x ** 2) + 1e-12)), peak=float(np.abs(x).max()),
        clipping_fraction=float(np.mean(np.abs(x) >= 0.999)), silence_fraction=float(np.mean(db < -60)),
        snr_db=snr, dc_offset=float(np.mean(x)), spectral_flatness=flat, band_energy_ratio=band)


def preprocess(x: np.ndarray) -> np.ndarray:
    """Gentle conditioning only: remove DC offset and normalise the peak. No denoising before the models, so faint
    calls are never removed; denoised audio is produced separately for listening and comparison."""
    x = x - np.mean(x)
    peak = np.abs(x).max()
    if peak > 1e-6:
        x = x / peak * 0.9
    return x.astype(np.float32)


def spectral_denoise(x: np.ndarray, sr: int = SR, strength: float = 1.0) -> np.ndarray:
    """Spectral subtraction against a noise profile from the quietest 20% of frames (for listening, not inference)."""
    import scipy.signal as ss

    f, t, Z = ss.stft(x, fs=sr, nperseg=1024, noverlap=768)
    mag, ph = np.abs(Z), np.angle(Z)
    energy = mag.sum(axis=0)
    quiet = energy <= np.percentile(energy, 20)
    noise = np.median(mag[:, quiet], axis=1, keepdims=True) if quiet.any() else np.median(mag, axis=1, keepdims=True)
    clean = np.maximum(mag - strength * noise, 0.08 * mag)  # spectral floor keeps faint calls audible
    _, y = ss.istft(clean * np.exp(1j * ph), fs=sr, nperseg=1024, noverlap=768)
    y = y[: x.size]
    if y.size < x.size:
        y = np.pad(y, (0, x.size - y.size))
    return y.astype(np.float32)


def bandpass(x: np.ndarray, sr: int = SR, lo: float = 150.0, hi: float = 15000.0) -> np.ndarray:
    import scipy.signal as ss

    sos = ss.butter(4, [lo, min(hi, sr / 2 - 100)], btype="band", fs=sr, output="sos")
    return ss.sosfiltfilt(sos, x).astype(np.float32)


def engineered_features(x: np.ndarray, sr: int = SR) -> dict:
    """Classical descriptors kept for ablations and explanations (librosa)."""
    import librosa

    y = x[: min(x.size, 30 * sr)]
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=512)) + 1e-9
    mf = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=64)), n_mfcc=13)
    cent = librosa.feature.spectral_centroid(S=S, sr=sr)
    bw = librosa.feature.spectral_bandwidth(S=S, sr=sr)
    roll = librosa.feature.spectral_rolloff(S=S, sr=sr)
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=512)
    rms = librosa.feature.rms(S=S)
    f0 = cent[0]
    fm = float(np.mean(np.abs(np.diff(f0)))) if f0.size > 1 else 0.0
    harm, perc = librosa.effects.hpss(y) if y.size > sr else (y, y * 0)
    hr = float(np.sum(harm ** 2) / (np.sum(harm ** 2) + np.sum(perc ** 2) + 1e-12))
    feats = {f"mfcc_{i}": float(v) for i, v in enumerate(mf.mean(axis=1))}
    feats.update(centroid=float(cent.mean()), bandwidth=float(bw.mean()), rolloff=float(roll.mean()),
                 contrast=float(contrast.mean()), zcr=float(zcr.mean()), rms=float(rms.mean()),
                 freq_modulation=fm, harmonic_ratio=hr, onset_rate=float(len(librosa.onset.onset_detect(y=y, sr=sr)) / (y.size / sr)))
    return feats


def quality_dict(x: np.ndarray) -> dict:
    return asdict(quality(x))
