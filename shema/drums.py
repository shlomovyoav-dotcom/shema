"""Drum transcription and groove analysis (micro-timing, swing).

Beat-machine music (Dilla, Flying Lotus) lives in the deviations *from* the
grid, so we report every hit's micro-timing offset, per-class feel, and swing
ratio — not just a quantized pattern.
"""

from __future__ import annotations

import numpy as np

from .features import HOP

DRUM_CLASSES = ("kick", "snare", "hat")


def _classify_hit(y: np.ndarray, sr: int, onset_sample: int, win: float = 0.06) -> tuple[str, float]:
    """Classify one onset by band-energy profile. Returns (class, velocity 0-1)."""
    seg = y[onset_sample : onset_sample + int(win * sr)]
    if seg.size < 32:
        return "hat", 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    total = spec.sum() + 1e-12

    low = spec[freqs < 150].sum() / total
    mid = spec[(freqs >= 150) & (freqs < 1200)].sum() / total
    high = spec[freqs >= 4000].sum() / total

    if low > 0.45 and low > high:
        cls = "kick"
    elif high > 0.42 and high > low:
        cls = "hat"
    else:
        cls = "snare" if mid >= 0.2 else ("kick" if low > high else "hat")
    velocity = float(np.sqrt(np.mean(seg**2)))
    return cls, velocity


def transcribe_drums(y: np.ndarray, sr: int) -> dict:
    """Onset-based drum transcription with grid alignment and micro-timing."""
    import librosa

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    onsets = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=HOP, backtrack=True, units="samples"
    )
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)

    velocities = []
    hits = []
    for onset in onsets:
        cls, vel = _classify_hit(y, sr, int(onset))
        velocities.append(vel)
        hits.append({"time": round(onset / sr, 4), "class": cls, "_vel": vel})
    vmax = max(velocities) if velocities else 1.0
    for hit in hits:
        hit["velocity"] = round(hit.pop("_vel") / (vmax + 1e-12), 2)

    grid = _align_to_grid(hits, beat_times, tempo)
    groove = analyze_groove(grid, tempo)
    pattern = _pattern_summary(grid)

    return {
        "tempo_bpm": round(tempo, 1),
        "n_hits": len(grid),
        "hits": grid,
        "groove": groove,
        "pattern_by_class": pattern,
    }


def _align_to_grid(hits: list[dict], beat_times: np.ndarray, tempo: float) -> list[dict]:
    """Attach bar/beat/16th position + deviation vs the *tracked* beats.

    Each hit is located inside its actual beat interval (handles tempo drift
    and tracker phase), then snapped to the nearest 16th within that beat.
    """
    if len(beat_times) < 2:
        return hits
    times = np.asarray(beat_times, dtype=float)

    raw = []
    for hit in hits:
        t = hit["time"]
        i = int(np.searchsorted(times, t, side="right")) - 1
        if i < 0 or i >= len(times) - 1:
            raw.append((hit, None, None, None))
            continue
        interval = float(times[i + 1] - times[i])
        frac = (t - times[i]) / interval
        raw.append((hit, i, frac, interval))

    phase = _estimate_phase(
        [f for _, _, f, _ in raw if f is not None],
        [h.get("velocity", 0.5) for h, _, f, _ in raw if f is not None],
    )

    out = []
    for hit, i, frac, interval in raw:
        if frac is None:
            out.append(dict(hit))
            continue
        corrected = frac - phase
        beat_idx = i
        if corrected < -0.125:  # rolled back past this beat's start
            corrected += 1.0
            beat_idx -= 1
        slot = round(corrected * 4)
        deviation = (corrected - slot / 4.0) * interval
        if slot == 4:
            slot = 0
            beat_idx += 1
        bar, beat_in_bar = divmod(max(beat_idx, 0), 4)
        out.append(
            {
                **hit,
                "bar": int(bar + 1),
                "beat": int(beat_in_bar + 1),
                "sixteenth": int(slot + 1),
                "beat_fraction": round(float(corrected % 1.0), 3),
                "deviation_ms": round(float(deviation) * 1000.0, 1),
            }
        )
    return out


def _estimate_phase(fracs: list[float], weights: list[float]) -> float:
    """Beat-tracker phase error: offset of the dominant (velocity-weighted)
    hit cluster from the grid. Corrected so downbeat hits sit at fraction 0."""
    if len(fracs) < 4:
        return 0.0
    hist, edges = np.histogram(fracs, bins=50, range=(0.0, 1.0), weights=np.asarray(weights))
    peak = int(np.argmax(hist))
    center = (edges[peak] + edges[peak + 1]) / 2.0
    cluster = []
    for f in fracs:
        d = f - center
        if d > 0.5:
            d -= 1.0
        elif d < -0.5:
            d += 1.0
        if abs(d) <= 0.1:
            cluster.append(center + d)
    phase = float(np.median(cluster)) if cluster else center
    if phase > 0.5:
        phase -= 1.0
    # Only correct plausible tracker error; large offsets mean the dominant
    # cluster is genuinely syncopated, not a phase problem.
    return phase if abs(phase) <= 0.2 else 0.0


def analyze_groove(grid: list[dict], tempo: float) -> dict:
    """Micro-timing feel: per-class push/drag, swing ratio, grid tightness."""
    if not grid:
        return {"feel": "unknown"}
    beat = 60.0 / tempo
    sub_ms = beat / 4.0 * 1000.0

    per_class = {}
    for cls in DRUM_CLASSES:
        devs = [h["deviation_ms"] for h in grid if h.get("class") == cls and "deviation_ms" in h]
        if devs:
            per_class[cls] = {
                "mean_ms": round(float(np.mean(devs)), 1),
                "spread_ms": round(float(np.std(devs)), 1),
                "tendency": "pushes ahead" if np.mean(devs) < -5 else
                            "drags behind" if np.mean(devs) > 5 else "on the grid",
            }

    all_devs = [abs(h["deviation_ms"]) for h in grid if "deviation_ms" in h]
    tightness = float(np.mean(all_devs)) if all_devs else 0.0
    rel = tightness / sub_ms if sub_ms else 0.0
    feel = (
        "machine-quantized" if rel < 0.06
        else "tight but human" if rel < 0.15
        else "loose / swung feel" if rel < 0.3
        else "drunk / heavily off-grid (Dilla-esque)"
    )

    swing = _swing_ratio(grid, tempo)
    return {
        "grid_tightness_ms": round(tightness, 1),
        "feel": feel,
        "swing_ratio": swing,
        "swing_description": _describe_swing(swing),
        "per_class": per_class,
    }


def _swing_ratio(grid: list[dict], tempo: float) -> float | None:
    """Ratio of on-8th to off-8th spacing: 1.0 = straight, 2.0 = triplet swing."""
    offbeats = [
        h["beat_fraction"]
        for h in grid
        if 0.3 < h.get("beat_fraction", 0.0) < 0.85
    ]
    if len(offbeats) < 3:
        return None
    mean_off = float(np.median(offbeats))
    # 0.5 -> straight (ratio 1); 0.667 -> triplet swing (ratio 2).
    ratio = mean_off / (1.0 - mean_off)
    return round(ratio, 2)


def _describe_swing(ratio: float | None) -> str:
    if ratio is None:
        return "not enough off-beat hits to measure"
    if ratio < 1.15:
        return "straight 8ths/16ths"
    if ratio < 1.45:
        return "light swing / shuffle lean"
    if ratio < 1.8:
        return "medium swing"
    if ratio < 2.3:
        return "hard triplet swing"
    return "extreme swing / broken feel"


def _pattern_summary(grid: list[dict], bars: int = 2) -> dict[str, list[str]]:
    """First `bars` bars as 16-step lanes per class ('x' = hit, '.' = rest)."""
    lanes = {}
    for cls in DRUM_CLASSES:
        steps = ["."] * (16 * bars)
        for hit in grid:
            if hit.get("class") != cls or "bar" not in hit:
                continue
            if hit["bar"] > bars:
                continue
            idx = (hit["bar"] - 1) * 16 + (hit["beat"] - 1) * 4 + (hit["sixteenth"] - 1)
            if 0 <= idx < len(steps):
                steps[idx] = "X" if hit.get("velocity", 0) > 0.6 else "x"
        lanes[cls] = ["".join(steps[i : i + 16]) for i in range(0, 16 * bars, 16)]
    return lanes
