"""Beat and downbeat tracking.

Default engine: beat_this (CPJKU, Foscarin et al., ISMIR 2024), MIT licence for
code and weights (https://github.com/CPJKU/beat_this). Install:
    pip install git+https://github.com/CPJKU/beat_this.git
Falls back to librosa.beat.beat_track (no downbeats) when beat_this is missing.

Why (shema/training/log.md, 2026-12-14): on Real-Book-graded recordings librosa
locked Giant Steps at half time (143.6 vs book 286) and read Waltz for Debby as
4/4; beat_this gave 300 BPM and 3/4. Book tempo/meter used only to check, never
to set a parameter.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_MODEL = None


def available() -> bool:
    try:
        import beat_this  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def beats_per_bar(beats: np.ndarray, downbeats: np.ndarray) -> int | None:
    """Median number of beats between consecutive downbeats (pure, tested)."""
    beats = np.asarray(beats, float); downbeats = np.asarray(downbeats, float)
    if len(downbeats) < 2:
        return None
    counts = [int(((beats >= a - 1e-6) & (beats < b - 1e-6)).sum()) for a, b in zip(downbeats[:-1], downbeats[1:])]
    counts = [c for c in counts if c > 0]
    return int(np.median(counts)) if counts else None


def track(audio_path: str | Path, engine: str = "auto") -> dict:
    """Return {engine, beats_s, downbeats_s, beats_per_bar, tempo_bpm}."""
    if engine in ("auto", "beat_this") and available():
        global _MODEL
        from beat_this.inference import File2Beats
        if _MODEL is None:
            _MODEL = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)
        b, d = _MODEL(str(audio_path))
        b, d = np.asarray(b, float), np.asarray(d, float)
        return {"engine": "beat_this", "beats_s": b, "downbeats_s": d,
                "beats_per_bar": beats_per_bar(b, d),
                "tempo_bpm": float(60.0 / np.median(np.diff(b))) if len(b) > 1 else None}
    if engine == "beat_this":
        raise RuntimeError("beat_this is not installed")
    import librosa
    y, sr = librosa.load(str(audio_path), sr=22050)
    t, fr = librosa.beat.beat_track(y=y, sr=sr)
    b = librosa.frames_to_time(fr, sr=sr)
    return {"engine": "librosa", "beats_s": b, "downbeats_s": np.array([]), "beats_per_bar": None,
            "tempo_bpm": float(np.asarray(t).flat[0])}
