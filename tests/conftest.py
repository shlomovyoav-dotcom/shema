"""Synthetic ground-truth audio fixtures: known tempo, key, chords, melody."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

SR = 22050

NOTE_HZ = {
    "C2": 65.41, "G2": 98.00, "A2": 110.00, "F2": 87.31,
    "C3": 130.81, "E3": 164.81, "F3": 174.61, "G3": 196.00, "A3": 220.00, "B3": 246.94,
    "C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00, "A4": 440.00,
    "C5": 523.25,
}

CHORDS = {
    "C": ["C3", "E3", "G3", "C4"],
    "Am": ["A2", "C3", "E3", "A3"],
    "F": ["F2", "A2", "C3", "F3"],
    "G": ["G2", "B3", "D4", "G3"],
}


def _tone(freq: float, dur: float, sr: int = SR) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    # A few harmonics + decay -> piano-ish, gives chroma something realistic.
    wave = (
        1.0 * np.sin(2 * np.pi * freq * t)
        + 0.4 * np.sin(2 * np.pi * 2 * freq * t)
        + 0.2 * np.sin(2 * np.pi * 3 * freq * t)
    )
    env = np.exp(-2.2 * t)
    return wave * env


def _click(dur: float = 0.03, sr: int = SR) -> np.ndarray:
    rng = np.random.default_rng(0)
    burst = rng.standard_normal(int(dur * sr))
    return burst * np.exp(-60 * np.arange(len(burst)) / sr)


def render_progression(
    chord_names: list[str], bpm: float = 120.0, beats_per_chord: int = 4, loops: int = 4
) -> np.ndarray:
    beat = 60.0 / bpm
    total = int(beat * beats_per_chord * len(chord_names) * loops * SR) + SR
    out = np.zeros(total)
    cursor = 0.0
    for _ in range(loops):
        for name in chord_names:
            start = int(cursor * SR)
            for b in range(beats_per_chord):
                # Re-strike the chord every beat so beat tracking has onsets.
                pos = start + int(b * beat * SR)
                tone = sum(_tone(NOTE_HZ[n], beat) for n in CHORDS[name]) * 0.2
                end = min(pos + len(tone), total)
                out[pos:end] += tone[: end - pos]
                click = _click() * 0.5
                out[pos : pos + len(click)] += click[: max(0, total - pos)][: len(click)]
            cursor += beats_per_chord * beat
    peak = np.abs(out).max()
    return (out / peak * 0.8).astype(np.float32)


def render_melody(note_names: list[str], note_dur: float = 0.5) -> np.ndarray:
    out = np.concatenate([_tone(NOTE_HZ[n], note_dur) for n in note_names])
    return (out / np.abs(out).max() * 0.8).astype(np.float32)


@pytest.fixture(scope="session")
def progression_wav(tmp_path_factory) -> str:
    """16 bars of C-Am-F-G at 120 BPM in C major (~32s)."""
    path = tmp_path_factory.mktemp("audio") / "progression.wav"
    sf.write(path, render_progression(["C", "Am", "F", "G"]), SR)
    return str(path)


@pytest.fixture(scope="session")
def melody_wav(tmp_path_factory) -> str:
    """C4 D4 E4 G4 C5, half a second each."""
    path = tmp_path_factory.mktemp("audio") / "melody.wav"
    sf.write(path, render_melody(["C4", "D4", "E4", "G4", "C5"]), SR)
    return str(path)


@pytest.fixture()
def style_dir(tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("SHEMA_STYLE_DIR", str(tmp_path / "styles"))
    return str(tmp_path / "styles")
