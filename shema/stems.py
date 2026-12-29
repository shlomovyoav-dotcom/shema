"""Stem separation: Demucs when installed, HPSS fallback otherwise.

Separating the mix is what makes hard material transcribable: isolate the sax
from the rhythm section before pitch tracking, or the drums before groove
analysis. Stems are cached next to the download cache.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import audio_io

STEM_NAMES = ("vocals", "drums", "bass", "other")


def _stem_cache(source_path: Path) -> Path:
    key = hashlib.sha1(str(source_path).encode()).hexdigest()[:16]
    out = audio_io.cache_dir().parent / "stems" / key
    out.mkdir(parents=True, exist_ok=True)
    return out


def demucs_available() -> bool:
    try:
        import demucs.api  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def separate(source: str, model: str = "htdemucs") -> dict:
    """Separate a source into stems. Returns {engine, stems: {name: path}}.

    Uses Demucs (state of the art) when available; otherwise falls back to
    harmonic/percussive separation so downstream tools still work.
    """
    path, meta = audio_io.resolve_to_file(source)
    cache = _stem_cache(path)

    existing = {n: cache / f"{n}.wav" for n in STEM_NAMES}
    cached_engine = (cache / "engine.txt").read_text() if (cache / "engine.txt").exists() else "cached"
    # A rough split made before Demucs was installed is done again, not served forever.
    stale = cached_engine.startswith("hpss") and demucs_available()
    if all(p.exists() for p in existing.values()) and not stale:
        return _with_note({
            "engine": cached_engine,
            "source": meta,
            "stems": {n: str(p) for n, p in existing.items()},
        })

    if demucs_available():
        stems = _separate_demucs(path, cache, model)
        engine = f"demucs:{model}"
    else:
        stems = _separate_hpss(path, cache)
        engine = "hpss-fallback"
    (cache / "engine.txt").write_text(engine)
    return _with_note({"engine": engine, "source": meta, "stems": stems})


def _with_note(result: dict) -> dict:
    """Say what the fallback cannot do, so nobody analyzes its empty vocals file."""
    if result["engine"].startswith("hpss"):
        result["note"] = (
            "Demucs is not installed (deep tier), so this is a rough harmonic/percussive split: "
            "'other' is everything pitched, 'bass' is its low end, and 'vocals' is silent."
        )
    return result


def _separate_demucs(path: Path, cache: Path, model: str) -> dict[str, str]:
    import soundfile as sf
    from demucs.api import Separator

    separator = Separator(model=model, progress=False)
    _origin, separated = separator.separate_audio_file(str(path))
    sr = separator.samplerate
    out = {}
    for name, tensor in separated.items():
        target = cache / f"{name}.wav"
        sf.write(target, tensor.cpu().numpy().T, sr)
        out[name] = str(target)
    return out


def _separate_hpss(path: Path, cache: Path) -> dict[str, str]:
    """Fallback: harmonic->other, percussive->drums; vocals/bass approximated."""
    import librosa
    import soundfile as sf

    y, sr = librosa.load(str(path), sr=None, mono=True)
    y_harm, y_perc = librosa.effects.hpss(y, margin=3.0)

    # Crude bass approximation: low-passed harmonic component.
    from scipy.signal import butter, sosfilt

    sos = butter(4, 180, btype="low", fs=sr, output="sos")
    y_bass = sosfilt(sos, y_harm).astype(np.float32)

    out = {}
    for name, data in (
        ("vocals", np.zeros(1, dtype=np.float32)),  # not separable without a model
        ("drums", y_perc),
        ("bass", y_bass),
        ("other", y_harm),
    ):
        target = cache / f"{name}.wav"
        sf.write(target, data, sr)
        out[name] = str(target)
    return out


def stem_source(source: str, stem: str | None) -> str:
    """Resolve `stem` ('vocals'/'drums'/'bass'/'other'/None) to an audio path."""
    if stem is None or stem == "mix":
        return source
    if stem not in STEM_NAMES:
        raise ValueError(f"unknown stem {stem!r}; choose from {STEM_NAMES} or 'mix'")
    result = separate(source)
    if stem == "vocals" and result["engine"].startswith("hpss"):
        raise RuntimeError(
            "the vocals stem needs Demucs, part of the deep tier (run install-deep.sh in Shema's plugin "
            "folder). Without it use stem='other', or no stem for the full mix."
        )
    return result["stems"][stem]
