"""Turn raw features into a musician-readable cue vector for Claude to reason over.

Shema does not name genres or emotions itself; it emits calibrated perceptual
cues ("very bright", "loose timing", "2 chord changes/bar") and leaves the
semantic interpretation to the LLM, which can cite this evidence.
"""

from __future__ import annotations


def _level(value: float | None, bands: list[tuple[float, str]], default: str = "unknown") -> str:
    if value is None:
        return default
    for threshold, label in bands:
        if value < threshold:
            return label
    return bands[-1][1]


def tempo_class(bpm: float | None) -> str:
    return _level(bpm, [(70, "very slow (largo)"), (90, "slow (andante)"),
                        (110, "moderate"), (130, "upbeat (allegro)"),
                        (160, "fast"), (1e9, "very fast (presto)")])


def cue_vector(analysis: dict) -> dict:
    r = analysis.get("rhythm", {})
    t = analysis.get("timbre", {})
    d = analysis.get("dynamics", {})
    h = analysis.get("harmony", {})

    cues = {
        "tempo": tempo_class(r.get("tempo_bpm")),
        "timing_feel": _level(r.get("beat_stability"),
                              [(0.6, "rubato / free time"), (0.85, "loose, human timing"),
                               (0.95, "steady"), (1.1, "metronomic / quantized")]),
        "rhythmic_density": _level(r.get("onset_density_per_sec"),
                                   [(1.0, "sparse"), (2.5, "moderate"),
                                    (5.0, "busy"), (1e9, "very dense")]),
        "brightness": _level(t.get("spectral_centroid_hz"),
                             [(1200, "dark / warm"), (2200, "balanced"),
                              (3500, "bright"), (1e9, "very bright / harsh")]),
        "texture": _level(t.get("spectral_flatness"),
                          [(0.01, "tonal / pitched"), (0.05, "mixed tonal-noisy"),
                           (1.1, "noisy / percussive-textured")]),
        "percussiveness": _level(t.get("percussive_ratio"),
                                 [(0.25, "harmonic-dominated (pads/voices/strings)"),
                                  (0.45, "balanced band texture"),
                                  (1.1, "percussion-forward / beat-driven")]),
        "dynamics": _level(d.get("dynamic_range_db"),
                           [(6, "flat / heavily compressed"), (12, "controlled"),
                            (20, "dynamic"), (1e9, "very dynamic / dramatic swings")]),
        "mode_color": {"major": "major (tends brighter/happier)",
                       "minor": "minor (tends darker/sadder)"}.get(h.get("mode"), "ambiguous tonality"),
        "harmonic_pace": _level(h.get("harmonic_rhythm_changes_per_sec"),
                                [(0.1, "static harmony (drone-like)"),
                                 (0.35, "slow harmonic rhythm"),
                                 (0.8, "active harmonic rhythm"),
                                 (1e9, "very rapid chord movement")]),
    }
    sections = analysis.get("structure", [])
    labels = [s["label"] for s in sections]
    cues["form"] = "-".join(labels) if labels else "unknown"
    cues["form_variety"] = _level(float(len(set(labels))) if labels else None,
                                  [(2, "repetitive / loop-based"), (3, "verse-chorus scale variety"),
                                   (1e9, "through-composed / many distinct sections")])
    return cues


def interpretation_hints(cues: dict) -> list[str]:
    """Short reminders shipped with every report so the LLM reasons responsibly."""
    return [
        "Name genre/emotion yourself by combining these cues with the chord "
        "progression, form, and any source metadata; cite specific cues as evidence.",
        f"Tempo feel: {cues['tempo']}; timing: {cues['timing_feel']}.",
        f"Tonality: {cues['mode_color']}; harmonic pace: {cues['harmonic_pace']}.",
        f"Timbre: {cues['brightness']}, {cues['percussiveness']}.",
        "Confidence caveat: chords use template matching (leadsheet quality); "
        "meter and sections are estimates. Say so when it matters.",
    ]
