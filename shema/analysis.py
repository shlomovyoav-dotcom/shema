"""Orchestrates the full listen() pipeline; single entry point used by tools."""

from __future__ import annotations

import numpy as np

from . import audio_io, chords, describe, emotion, features, key, structure, validity
from .features import HOP


def analyze(
    source: str,
    start: float = 0.0,
    duration: float | None = None,
    include_chords: bool = True,
    include_structure: bool = True,
    include_semantics: bool = False,
) -> dict:
    """Full perceptual analysis of a source. Returns a JSON-safe report dict."""
    import librosa

    y, sr, meta = audio_io.load_audio(source, start=start, duration=duration)
    total = len(y) / sr

    rhythm = features.rhythm(y, sr)
    beat_frames = rhythm.pop("_beat_frames")
    beat_times = rhythm.pop("_beat_times")
    rhythm.pop("_onset_env")

    dyn = features.dynamics(y, sr)
    dyn.pop("_rms")
    timb = features.timbre(y, sr)
    y_harm = timb.pop("_y_harm")

    chroma = features.chromagram(y_harm, sr)
    key_est = key.detect_key(chroma)

    report: dict = {
        "source": meta,
        "duration_sec": round(total, 2),
        "rhythm": rhythm,
        "dynamics": dyn,
        "timbre": timb,
        "harmony": {**key_est, "mode": key_est.get("mode")},
    }

    try:
        width = audio_io.stereo_width(source, start=start, duration=duration)
        if width is not None:
            report["timbre"]["stereo_width"] = width
    except Exception:  # noqa: BLE001 - width is best-effort for remote sources
        pass

    chord_events: list[dict] = []
    if include_chords and len(beat_times) >= 2:
        chroma_sync, boundary_times = features.beat_sync(chroma, beat_frames, sr)
        chord_events = chords.detect_chords(chroma_sync, boundary_times)
        bpb = rhythm["meter_estimate"]["beats_per_bar"]
        report["harmony"]["chord_events"] = chord_events
        report["harmony"]["progression_loop"] = chords.progression_summary(chord_events)
        report["harmony"]["progression_roman"] = [
            key.roman_numeral(ev_root, ev_quality, key_est["tonic"], key_est["mode"])
            for ev_root, ev_quality in _loop_roots(chord_events, report["harmony"]["progression_loop"])
        ] if key_est.get("tonic") else []
        report["harmony"]["bars"] = chords.group_into_bars(chord_events, beats_per_bar=bpb)[:64]
        report["harmony"]["harmonic_rhythm_changes_per_sec"] = chords.harmonic_rhythm(
            chord_events, total
        )

    if include_structure:
        try:
            mfcc_full = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=HOP)
            chroma_sync, boundary_times = features.beat_sync(chroma, beat_frames, sr)
            mfcc_sync, _ = features.beat_sync(mfcc_full, beat_frames, sr)
            sections = structure.segment(chroma_sync, mfcc_sync, boundary_times, total)
        except Exception:  # noqa: BLE001
            sections = [{"label": "A", "start": 0.0, "end": round(total, 2)}]
        report["structure"] = sections

        # Per-section key -> detect modulations.
        frame_bounds = [
            int(s["start"] * sr / HOP) for s in sections[1:]
        ]
        section_keys = key.key_per_section(chroma, frame_bounds)
        if len({k["name"] for k in section_keys if k["name"] != "unknown"}) > 1:
            report["harmony"]["modulations"] = [
                {"section": sections[i]["label"], "start": sections[i]["start"], **k}
                for i, k in enumerate(section_keys)
            ]

        report["emotional_structure"] = emotion.emotional_structure(y, sr, sections)

    if include_semantics:
        try:
            from . import semantics

            tags = semantics.top_tags(y, sr)
            if tags:
                report["semantics"] = tags
        except Exception:  # noqa: BLE001 - semantic layer must never break listen()
            pass

    # Every report carries its own validity block: which of the numbers above
    # are meaningless on this material. Guarded like the semantic layer — a
    # failure here must never take listen() down with it.
    try:
        report["validity"] = validity.analysis_block(
            y, sr, beat_times=beat_times, tempo_bpm=rhythm.get("tempo_bpm")
        )
    except Exception:  # noqa: BLE001
        report["validity"] = {
            "summary": "validity checks did not run; treat every number as unverified",
            "do_not_infer": ["attack/decay", "partial-ratio timbre"],
        }

    cues = describe.cue_vector(report)
    report["cues"] = cues
    report["interpretation_hints"] = describe.interpretation_hints(cues)
    return report


def _loop_roots(events: list[dict], loop: list[str]) -> list[tuple[str, str]]:
    by_name = {ev["chord"]: (ev["root"], ev["quality"]) for ev in events}
    return [by_name[name] for name in loop if name in by_name]


