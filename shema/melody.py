"""Note transcription: polyphonic (Basic Pitch) and monophonic (f0 tracking).

`transcribe_notes` is the high-level entry: it can isolate a stem first
(sax solo vs rhythm section), pick the best available engine, report each
note's deviation from 12-TET in cents, and snap to a learned style scale.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import HOP


def transcribe(
    y_harm: np.ndarray,
    sr: int,
    tempo_bpm: float | None = None,
    fmin_note: str = "C2",
    fmax_note: str = "C6",
    min_note_ms: float = 80.0,
) -> list[dict]:
    """Returns note events: {note, midi, start, end, duration, duration_beats}."""
    import librosa

    f0, voiced_flag, _voiced_prob = librosa.pyin(
        y_harm,
        fmin=librosa.note_to_hz(fmin_note),
        fmax=librosa.note_to_hz(fmax_note),
        sr=sr,
        hop_length=HOP,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=HOP)
    midi = np.full_like(f0, np.nan)
    valid = voiced_flag & ~np.isnan(f0)
    midi[valid] = librosa.hz_to_midi(f0[valid])

    notes: list[dict] = []
    frame_dur = HOP / sr
    min_frames = max(2, int(min_note_ms / 1000.0 / frame_dur))

    i = 0
    n = len(midi)
    while i < n:
        if np.isnan(midi[i]):
            i += 1
            continue
        j = i
        # Extend while voiced and within +-0.6 semitone of the running median.
        while j < n and not np.isnan(midi[j]):
            seg_median = np.median(midi[i : j + 1])
            if abs(midi[j] - seg_median) > 0.6:
                break
            j += 1
        if j - i >= min_frames:
            pitch = int(round(float(np.median(midi[i:j]))))
            start, end = float(times[i]), float(times[min(j, n - 1)])
            note = {
                "note": librosa.midi_to_note(pitch),
                "midi": pitch,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
            }
            if tempo_bpm:
                beat = 60.0 / tempo_bpm
                note["duration_beats"] = round((end - start) / beat, 2)
            notes.append(note)
        i = max(j, i + 1)

    return _merge_repeats(notes)


def _merge_repeats(notes: list[dict], gap: float = 0.03) -> list[dict]:
    """Merge same-pitch notes separated by tiny unvoiced gaps (pyin dropouts)."""
    merged: list[dict] = []
    for note in notes:
        if (
            merged
            and merged[-1]["midi"] == note["midi"]
            and note["start"] - merged[-1]["end"] <= gap
        ):
            merged[-1]["end"] = note["end"]
            merged[-1]["duration"] = round(note["end"] - merged[-1]["start"], 3)
            if "duration_beats" in note:
                merged[-1]["duration_beats"] = round(
                    merged[-1].get("duration_beats", 0) + note["duration_beats"], 2
                )
        else:
            merged.append(dict(note))
    return merged


def basic_pitch_available() -> bool:
    try:
        import basic_pitch.inference  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _transcribe_basic_pitch(audio_path: str, offset: float = 0.0) -> list[dict]:
    """Polyphonic AMT via Spotify's Basic Pitch (handles fast dense lines)."""
    import contextlib
    import sys

    import librosa
    import basic_pitch
    from basic_pitch import ICASSP_2022_MODEL_PATH
    # Recent TensorFlow cannot load basic-pitch's saved_model; prefer the bundled ONNX file (as audio_to_leadsheet does).
    _onnx = Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
    model_path = _onnx if _onnx.exists() else ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    # Basic Pitch prints progress to stdout, which would corrupt the MCP
    # stdio JSON-RPC channel — reroute to stderr.
    with contextlib.redirect_stdout(sys.stderr):
        _output, _midi, note_events = predict(
            audio_path,
            model_path,
            onset_threshold=0.4,
            frame_threshold=0.25,
            minimum_note_length=55.0,
        )
    notes = []
    for event in sorted(note_events, key=lambda e: e[0]):
        start, end, midi_pitch, amplitude = event[0], event[1], int(event[2]), float(event[3])
        bends = event[4] if len(event) > 4 else None
        note = {
            "note": librosa.midi_to_note(midi_pitch),
            "midi": midi_pitch,
            "start": round(float(start) + offset, 3),
            "end": round(float(end) + offset, 3),
            "duration": round(float(end - start), 3),
            "velocity": round(amplitude, 2),
        }
        if bends is not None and len(bends):
            # Pitch bends are in ~cents/100 units per frame; report the extremes.
            bend_cents = np.asarray(bends, dtype=float) * 100.0 / 3.0
            note["bend_cents_range"] = [int(bend_cents.min()), int(bend_cents.max())]
        notes.append(note)
    return notes


def _transcribe_f0(y: np.ndarray, sr: int, offset: float = 0.0, min_note_ms: float = 60.0) -> list[dict]:
    """Monophonic transcription from cent-precision f0 (crepe/pyin)."""
    import librosa

    from .pitch import track_f0

    tracked = track_f0(y, sr)
    times, f0 = tracked["times"], tracked["f0_hz"]
    midi = np.full_like(f0, np.nan)
    valid = ~np.isnan(f0)
    midi[valid] = librosa.hz_to_midi(f0[valid])

    frame_dur = float(np.median(np.diff(times))) if len(times) > 1 else HOP / sr
    min_frames = max(2, int(min_note_ms / 1000.0 / frame_dur))

    notes: list[dict] = []
    i, n = 0, len(midi)
    while i < n:
        if np.isnan(midi[i]):
            i += 1
            continue
        j = i
        while j < n and not np.isnan(midi[j]):
            if abs(midi[j] - np.median(midi[i : j + 1])) > 0.6:
                break
            j += 1
        if j - i >= min_frames:
            exact = float(np.median(midi[i:j]))
            pitch = int(round(exact))
            notes.append(
                {
                    "note": librosa.midi_to_note(pitch),
                    "midi": pitch,
                    "midi_exact": round(exact, 2),
                    "cents_off_12tet": int(round((exact - pitch) * 100)),
                    "start": round(float(times[i]) + offset, 3),
                    "end": round(float(times[min(j, n - 1)]) + offset, 3),
                    "duration": round(float(times[min(j, n - 1)] - times[i]), 3),
                }
            )
        i = max(j, i + 1)
    return _merge_repeats(notes)


def transcribe_notes(
    source: str,
    start: float = 0.0,
    duration: float | None = None,
    stem: str | None = None,
    engine: str = "auto",
    style: str | None = None,
    midi_path: str | None = None,
) -> dict:
    """High-level note transcription with stem isolation and style priors.

    engine: 'auto' (Basic Pitch if installed, else f0), 'polyphonic', 'f0',
            'yourmt3' (optional, GPL-3.0, separate process; never the default
            until it wins a benchmark — see SHEMA_NEXT.md step 4).
    style: name of a learned style whose priors (scale, range) refine output.
    """
    if engine not in ("auto", "polyphonic", "f0", "yourmt3"):
        raise ValueError(f"unknown engine {engine!r}")

    import librosa

    from . import audio_io
    from .pitch import detect_scale, snap_to_scale, track_f0
    from .stems import stem_source

    actual_source = stem_source(source, stem)
    path, meta = audio_io.resolve_to_file(actual_source)

    use_bp = engine in ("auto", "polyphonic") and basic_pitch_available()
    if engine == "polyphonic" and not basic_pitch_available():
        raise RuntimeError("the polyphonic engine needs basic-pitch, part of the deep tier: run install-deep.sh "
                           "in Shema's plugin folder, or use engine='f0' for a single melodic line")

    y, sr, _ = audio_io.load_audio(actual_source, start=start, duration=duration)

    ymt3_extra = None
    if engine == "yourmt3":
        from . import yourmt3

        payload = yourmt3.transcribe(str(path), start=start, duration=duration)
        notes, n_drums = yourmt3.to_shema_notes(payload)
        engine_used = f"yourmt3 ({payload.get('model')}, subprocess, GPL-3.0)"
        ymt3_extra = {"drum_hits_excluded": n_drums,
                      "realtime_factor": payload.get("realtime_factor"),
                      "timing_sec": payload.get("timing_sec"),
                      "midi": payload.get("midi")}
    elif use_bp:
        if start > 0 or duration is not None:
            import soundfile as sf
            import tempfile

            clip = Path(tempfile.mkdtemp(prefix="shema_clip_")) / "clip.wav"
            sf.write(clip, y, sr)
            notes = _transcribe_basic_pitch(str(clip), offset=start)
        else:
            notes = _transcribe_basic_pitch(str(path))
        engine_used = "basic-pitch (polyphonic)"
    else:
        notes = _transcribe_f0(y, sr, offset=start)
        engine_used = "f0-tracking (monophonic)"

    tuning = detect_scale(track_f0(y, sr)["f0_hz"])

    applied_style = None
    if style:
        from . import styles as style_lib

        profile = style_lib.load_or_create(style)
        priors = profile.get("transcription_priors") or {}
        scale_cents = priors.get("scale_cents_from_tonic") or []
        if scale_cents:
            tonic_pc = priors.get("tonic_pc", "C")
            from .key import PITCH_CLASSES

            tonic_midi = 60 + PITCH_CLASSES.index(tonic_pc)
            lo, hi = priors.get("range_midi", [0, 127])
            refined = []
            for note in notes:
                exact = note.get("midi_exact", float(note["midi"]))
                snapped = snap_to_scale(exact, scale_cents, float(tonic_midi))
                new_midi = int(round(snapped))
                if not (lo - 2 <= new_midi <= hi + 2):
                    continue  # outside the style's tessitura -> likely artifact
                refined.append(
                    {**note, "midi": new_midi, "note": librosa.midi_to_note(new_midi)}
                )
            notes = refined
            applied_style = {
                "style": style,
                "scale_cents": scale_cents,
                "tonic": tonic_pc,
                "range_midi": priors.get("range_midi"),
            }

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    try:
        tempo_fn = librosa.feature.tempo
    except AttributeError:  # librosa < 0.10
        tempo_fn = librosa.beat.tempo
    tempo = float(np.atleast_1d(tempo_fn(onset_envelope=onset_env, sr=sr))[0])

    report = {
        "source": meta,
        "stem": stem or "mix",
        "engine": engine_used,
        "tempo_bpm": round(tempo, 1),
        "n_notes": len(notes),
        "notes": notes,
        "note_sequence": " ".join(n["note"] for n in notes),
        "tuning_analysis": tuning,
        "style_priors_applied": applied_style,
    }
    if ymt3_extra is not None:
        report["yourmt3"] = ymt3_extra
    if midi_path and notes:
        report["midi_file"] = to_midi_file(notes, midi_path, tempo_bpm=tempo or 120.0)
    return report


def to_midi_file(notes: list[dict], path: str, tempo_bpm: float = 120.0) -> str:
    """Write note events to a single-track MIDI file. Returns the path."""
    import mido

    ticks_per_beat = 480
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm), time=0))

    def to_ticks(seconds: float) -> int:
        return int(round(seconds * tempo_bpm / 60.0 * ticks_per_beat))

    cursor = 0
    for note in sorted(notes, key=lambda x: x["start"]):
        on = to_ticks(note["start"])
        off = to_ticks(note["end"])
        track.append(mido.Message("note_on", note=note["midi"], velocity=90, time=max(0, on - cursor)))
        track.append(mido.Message("note_off", note=note["midi"], velocity=0, time=max(1, off - on)))
        cursor = off

    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out))
    return str(out)
