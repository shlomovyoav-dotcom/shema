"""Emotional-structure analysis: how a track's intensity evolves over time.

For each structural section we measure energy, brightness, rhythmic density,
and mode color, label the transition from the previous section (lift / drop /
build / breakdown), and classify the overall arc shape. Claude turns this into
an emotional narrative, citing the section evidence.
"""

from __future__ import annotations

import numpy as np

from .features import HOP


def _section_metrics(y: np.ndarray, sr: int, start: float, end: float) -> dict:
    import librosa

    seg = y[int(start * sr) : int(end * sr)]
    if seg.size < sr // 4:
        return {}
    rms = librosa.feature.rms(y=seg, hop_length=HOP)[0]
    centroid = librosa.feature.spectral_centroid(y=seg, sr=sr, hop_length=HOP)[0]
    onset_env = librosa.onset.onset_strength(y=seg, sr=sr, hop_length=HOP)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    chroma = librosa.feature.chroma_cqt(y=seg, sr=sr, hop_length=HOP)

    from .key import detect_key

    key_est = detect_key(chroma)
    return {
        "energy_db": round(float(librosa.amplitude_to_db(np.array([rms.mean() + 1e-9]))[0]), 1),
        "brightness_hz": round(float(centroid.mean()), 0),
        "onset_density": round(float(len(onsets) / max(1e-9, end - start)), 2),
        "local_mode": key_est.get("mode"),
    }


def _transition_label(prev: dict, cur: dict) -> str:
    if not prev or not cur:
        return "opening"
    delta_e = cur["energy_db"] - prev["energy_db"]
    delta_d = cur["onset_density"] - prev["onset_density"]
    if delta_e >= 4 and delta_d >= 0:
        return "lift / arrival (energy jumps up)"
    if delta_e >= 2:
        return "build (energy rising)"
    if delta_e <= -6 and cur["onset_density"] < max(0.5, prev["onset_density"] * 0.6):
        return "breakdown (stripped back)"
    if delta_e <= -3:
        return "drop / release (energy falls)"
    return "steady (holds the level)"


def _arc_shape(energies: list[float]) -> dict:
    n = len(energies)
    if n < 2:
        return {"shape": "single section", "climax_position": None}
    e = np.array(energies, dtype=float)
    span = float(e.max() - e.min())
    peak = int(np.argmax(e))
    trough = int(np.argmin(e))
    climax_pos = round(peak / (n - 1), 2)

    if span < 3.0:
        shape = "flat / steady-state (constant intensity)"
    elif np.all(np.diff(e) >= -1.5) and peak >= n - 2:
        shape = "rising (builds toward a final climax)"
    elif np.all(np.diff(e) <= 1.5) and peak <= 1:
        shape = "falling (front-loaded, winds down)"
    elif 0 < peak < n - 1 and e[0] < e[peak] - 2 and e[-1] < e[peak] - 2:
        shape = "arch (builds to a mid climax, then resolves)"
    elif 0 < trough < n - 1 and e[0] > e[trough] + 2 and e[-1] > e[trough] + 2:
        shape = "valley (mid-track breakdown framed by intensity)"
    else:
        shape = "wave (alternating tension and release)"
    return {"shape": shape, "climax_position": climax_pos, "dynamic_span_db": round(span, 1)}


def emotional_structure(y: np.ndarray, sr: int, sections: list[dict]) -> dict:
    """Per-section emotional metrics + transitions + overall arc."""
    detailed = []
    prev: dict = {}
    for section in sections:
        metrics = _section_metrics(y, sr, section["start"], section["end"])
        if not metrics:
            continue
        entry = {
            "label": section["label"],
            "start": section["start"],
            "end": section["end"],
            **metrics,
            "transition": _transition_label(prev, metrics),
        }
        detailed.append(entry)
        prev = metrics

    arc = _arc_shape([s["energy_db"] for s in detailed])
    mode_shifts = [
        f"{a['label']}->{b['label']}: {a['local_mode']} to {b['local_mode']}"
        for a, b in zip(detailed[:-1], detailed[1:])
        if a.get("local_mode") and b.get("local_mode") and a["local_mode"] != b["local_mode"]
    ]
    return {
        "sections": detailed,
        "arc": arc,
        "mode_shifts": mode_shifts,
        "hint": (
            "Narrate the emotional journey section by section using the "
            "transitions and arc shape; anchor claims to energy_db, "
            "onset_density, brightness, and mode shifts."
        ),
    }
