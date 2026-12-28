"""Key detection via Krumhansl-Schmuckler profile correlation."""

from __future__ import annotations

import numpy as np

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Kessler probe-tone profiles.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _correlate(chroma_mean: np.ndarray) -> tuple[str, str, float, np.ndarray]:
    best = ("C", "major", -2.0)
    scores = np.zeros(24)
    for shift in range(12):
        rotated = np.roll(chroma_mean, -shift)
        for idx, (profile, mode) in enumerate(((_MAJOR, "major"), (_MINOR, "minor"))):
            r = float(np.corrcoef(rotated, profile)[0, 1])
            scores[shift * 2 + idx] = r
            if r > best[2]:
                best = (PITCH_CLASSES[shift], mode, r)
    return best[0], best[1], best[2], scores


def detect_key(chroma: np.ndarray) -> dict:
    """chroma: (12, n_frames) chromagram. Returns key estimate with confidence."""
    mean = chroma.mean(axis=1)
    # No energy, or a flat chroma (every pitch class equal: silence floor,
    # white noise). Correlation is undefined there (NaN); naming a key would
    # be invented, so say "unknown" instead of defaulting to C major.
    if mean.sum() <= 0 or float(np.std(mean)) < 1e-9 * max(1.0, float(mean.max())):
        return {"tonic": None, "mode": None, "name": "unknown", "confidence": 0.0}
    tonic, mode, r, scores = _correlate(mean)
    ordered = np.sort(scores)[::-1]
    margin = float(ordered[0] - ordered[1])  # gap to runner-up = confidence proxy
    return {
        "tonic": tonic,
        "mode": mode,
        "name": f"{tonic} {mode}",
        "confidence": round(max(0.0, min(1.0, r)), 3),
        "margin": round(margin, 3),
    }


def key_per_section(chroma: np.ndarray, frame_bounds: list[int]) -> list[dict]:
    """Key estimate per section (frame boundary indices into the chromagram)."""
    results = []
    edges = list(frame_bounds)
    if not edges or edges[0] != 0:
        edges = [0, *edges]
    if edges[-1] != chroma.shape[1]:
        edges = [*edges, chroma.shape[1]]
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 4:
            continue
        results.append(detect_key(chroma[:, a:b]))
    return results


def roman_numeral(chord_root: str, chord_quality: str, key_tonic: str, key_mode: str) -> str:
    """Best-effort roman-numeral label of a chord within a key."""
    degrees_major = {0: "I", 2: "II", 4: "III", 5: "IV", 7: "V", 9: "VI", 11: "VII"}
    degrees_minor = {0: "I", 2: "II", 3: "III", 5: "IV", 7: "V", 8: "VI", 10: "VII"}
    try:
        interval = (PITCH_CLASSES.index(chord_root) - PITCH_CLASSES.index(key_tonic)) % 12
    except ValueError:
        return "?"
    table = degrees_major if key_mode == "major" else degrees_minor
    if interval not in table:
        flat = {1: "bII", 3: "bIII", 6: "bV", 8: "bVI", 10: "bVII"}
        label = flat.get(interval, "?")
    else:
        label = table[interval]
    if chord_quality.startswith("min") or chord_quality == "dim":
        label = label.lower()
    if chord_quality == "dim":
        label += "°"
    elif chord_quality == "maj7":
        label += "maj7"
    elif "7" in chord_quality:
        label += "7"
    elif chord_quality == "sus4":
        label += "sus4"
    return label
