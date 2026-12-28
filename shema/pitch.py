"""Cent-precision pitch tracking and microtonal scale analysis.

Non-Western traditions (Gnawa guembri, maqam, gamelan) do not live on the
12-tone equal-tempered grid. This module tracks f0 in cents, builds a folded
pitch histogram, and estimates the actual scale degrees the performer uses —
so transcription can snap to the *performed* scale instead of forcing 12-TET.
"""

from __future__ import annotations

import numpy as np

from .features import HOP

A440_MIDI = 69.0


def track_f0(y: np.ndarray, sr: int, fmin: float = 50.0, fmax: float = 1500.0) -> dict:
    """Track f0 with the best available engine (torchcrepe > pyin).

    Returns {times, f0_hz, confidence, engine} with unvoiced frames as NaN.
    """
    try:
        return _crepe(y, sr, fmin, fmax)
    except Exception:  # noqa: BLE001 - fall back to librosa
        return _pyin(y, sr, fmin, fmax)


def _crepe(y: np.ndarray, sr: int, fmin: float, fmax: float) -> dict:
    import torch
    import torchcrepe

    target_sr = 16000
    if sr != target_sr:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    audio = torch.from_numpy(y.astype(np.float32))[None]
    hop = 160  # 10ms
    f0, periodicity = torchcrepe.predict(
        audio, target_sr, hop_length=hop, fmin=fmin, fmax=fmax,
        model="tiny", batch_size=512, device="cpu", return_periodicity=True,
    )
    f0 = f0[0].numpy().astype(float)
    conf = periodicity[0].numpy().astype(float)
    times = np.arange(len(f0)) * hop / target_sr
    f0[conf < 0.4] = np.nan
    return {"times": times, "f0_hz": f0, "confidence": conf, "engine": "torchcrepe-tiny"}


def _pyin(y: np.ndarray, sr: int, fmin: float, fmax: float) -> dict:
    import librosa

    f0, voiced, prob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, hop_length=HOP)
    times = librosa.times_like(f0, sr=sr, hop_length=HOP)
    f0 = np.where(voiced, f0, np.nan)
    return {"times": times, "f0_hz": f0, "confidence": prob, "engine": "pyin"}


def hz_to_cents(f0_hz: np.ndarray, ref_hz: float = 440.0) -> np.ndarray:
    """Absolute cents relative to ref (A4=440 -> 0 cents at A4)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1200.0 * np.log2(f0_hz / ref_hz)


def pitch_histogram_folded(f0_hz: np.ndarray, resolution: int = 10) -> np.ndarray:
    """Histogram of pitch folded to one octave, `resolution`-cent bins.

    Returns (1200 // resolution,) normalized histogram aligned so bin 0 = C.
    """
    cents = hz_to_cents(f0_hz[~np.isnan(f0_hz)])
    if cents.size == 0:
        return np.zeros(1200 // resolution)
    # A440 is 900 cents above C; shift so 0 = C.
    folded = np.mod(cents + 900.0, 1200.0)
    bins = 1200 // resolution
    hist, _ = np.histogram(folded, bins=bins, range=(0, 1200))
    total = hist.sum()
    return hist / total if total else hist.astype(float)


def detect_scale(f0_hz: np.ndarray, resolution: int = 10) -> dict:
    """Estimate the performed scale from a folded pitch histogram.

    Returns scale degrees in cents from the tonic, deviation of each degree
    from 12-TET, and a tuning-system verdict (12-TET / near-12-TET with
    inflections / non-12-TET). This is what makes Gnawa/maqam material
    transcribable honestly.
    """
    from scipy.signal import find_peaks

    hist = pitch_histogram_folded(f0_hz, resolution)
    if hist.sum() == 0:
        return {"degrees": [], "tuning_system": "unknown"}

    # Smooth circularly, then peak-pick.
    kernel = np.array([0.25, 0.5, 1.0, 0.5, 0.25])
    padded = np.concatenate([hist[-2:], hist, hist[:2]])
    smooth = np.convolve(padded, kernel / kernel.sum(), mode="same")[2:-2]
    peaks, props = find_peaks(smooth, height=smooth.max() * 0.12, distance=60 // resolution)
    if peaks.size == 0:
        return {"degrees": [], "tuning_system": "unknown"}

    heights = props["peak_heights"]
    tonic_bin = int(peaks[np.argmax(heights)])
    degrees = []
    for peak, height in sorted(zip(peaks, heights), key=lambda t: (t[0] - tonic_bin) % (1200 // resolution)):
        cents_from_tonic = ((peak - tonic_bin) * resolution) % 1200
        nearest_semitone = round(cents_from_tonic / 100.0) * 100
        deviation = cents_from_tonic - nearest_semitone
        if deviation <= -600:
            deviation += 1200
        degrees.append(
            {
                "cents_from_tonic": int(cents_from_tonic),
                "nearest_12tet_semitone": int(nearest_semitone % 1200) // 100,
                "deviation_cents": int(deviation),
                "weight": round(float(height / heights.max()), 3),
            }
        )

    deviations = [abs(d["deviation_cents"]) for d in degrees]
    max_dev = max(deviations) if deviations else 0
    if max_dev <= 15:
        system = "12-TET (equal temperament)"
    elif max_dev <= 35:
        system = "near-12-TET with expressive inflections"
    else:
        system = "non-12-TET / microtonal tuning"

    tonic_cents_abs = tonic_bin * resolution  # cents above C
    pitch_classes = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    tonic_pc = pitch_classes[int(round(tonic_cents_abs / 100.0)) % 12]
    tonic_dev = tonic_cents_abs - round(tonic_cents_abs / 100.0) * 100

    return {
        "tonic_estimate": tonic_pc,
        "tonic_deviation_cents": int(tonic_dev),
        "n_degrees": len(degrees),
        "degrees": degrees,
        "tuning_system": system,
        "histogram_resolution_cents": resolution,
    }


def snap_to_scale(midi_float: float, scale_cents: list[int], tonic_midi: float) -> float:
    """Snap a fractional MIDI pitch to the nearest learned scale degree."""
    if not scale_cents:
        return round(midi_float)
    cents_from_tonic = (midi_float - tonic_midi) * 100.0
    octave, rem = divmod(cents_from_tonic, 1200.0)
    best = min(scale_cents + [scale_cents[0] + 1200], key=lambda d: abs(d - rem))
    return tonic_midi + (octave * 1200.0 + best) / 100.0
