"""Learning from existing transcriptions (ground truth).

This is how Shema *improves*: feed it audio + a trusted reference transcription
(MIDI or JSON note list). It (1) scores its own transcription against the
reference (note-level F1), keeping an accuracy history per style, and
(2) extracts style priors from the reference — scale, tessitura, interval and
duration vocabulary — which then condition future transcriptions of that style
(scale snapping, range limits).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ONSET_TOL = 0.05  # seconds
PITCH_TOL = 0.5   # semitones

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def load_reference(path: str) -> list[dict]:
    """Load a reference transcription: .mid/.midi via mido, or .json note list.

    JSON format: [{"midi": 60, "start": 0.0, "end": 0.5}, ...]
    """
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"reference not found: {path}")
    if p.suffix.lower() in (".mid", ".midi"):
        return _load_midi(p)
    if p.suffix.lower() == ".json":
        notes = json.loads(p.read_text(encoding="utf-8"))
        return sorted(
            [{"midi": int(n["midi"]), "start": float(n["start"]), "end": float(n["end"])} for n in notes],
            key=lambda n: n["start"],
        )
    raise ValueError(f"unsupported reference format: {p.suffix} (use .mid or .json)")


def _load_midi(path: Path) -> list[dict]:
    import mido

    mid = mido.MidiFile(str(path))
    notes: list[dict] = []
    active: dict[tuple[int, int], float] = {}
    # Iterating the file merges all tracks and applies the tempo map to every
    # one of them. (Walking tracks one by one used the last tempo seen, so a
    # tempo change in a separate tempo track shifted every note after it.)
    # Type-2 files hold independent sequences and cannot be merged.
    if mid.type == 2:
        streams = [mido.merge_tracks([t]) for t in mid.tracks]
        timed = [_timed(mid, s) for s in streams]
    else:
        timed = [_timed(mid, mido.merge_tracks(mid.tracks))]
    for stream in timed:
        for now, msg in stream:
            if msg.type == "note_on" and msg.velocity > 0:
                active[(msg.channel, msg.note)] = now
            elif msg.type in ("note_off", "note_on"):
                start = active.pop((msg.channel, msg.note), None)
                if start is not None:
                    notes.append({"midi": msg.note, "start": round(start, 4), "end": round(now, 4)})
    return sorted(notes, key=lambda n: n["start"])


def _timed(mid, messages):
    """Yield (absolute seconds, message), following set_tempo as it occurs."""
    import mido

    tempo = 500000  # default 120 BPM
    now = 0.0
    for msg in messages:
        now += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        yield now, msg


def evaluate(estimated: list[dict], reference: list[dict]) -> dict:
    """Note-level precision/recall/F1 (onset within 50ms, pitch within 50 cents).

    Uses mir_eval when available, otherwise a greedy bipartite match.
    """
    if not reference:
        return {"error": "empty reference"}
    if not estimated:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n_ref": len(reference), "n_est": 0}

    try:
        import mir_eval.transcription as mt

        ref_i = np.array([[n["start"], max(n["end"], n["start"] + 0.05)] for n in reference])
        ref_p = np.array([440.0 * 2 ** ((n["midi"] - 69) / 12.0) for n in reference])
        est_i = np.array([[n["start"], max(n["end"], n["start"] + 0.05)] for n in estimated])
        est_p = np.array([440.0 * 2 ** ((n["midi"] - 69) / 12.0) for n in estimated])
        p, r, f, _ = mt.precision_recall_f1_overlap(
            ref_i, ref_p, est_i, est_p, onset_tolerance=ONSET_TOL, offset_ratio=None
        )
        method = "mir_eval"
    except Exception:  # noqa: BLE001
        p, r, f = _greedy_match(estimated, reference)
        method = "greedy"

    return {
        "precision": round(float(p), 3),
        "recall": round(float(r), 3),
        "f1": round(float(f), 3),
        "n_ref": len(reference),
        "n_est": len(estimated),
        "method": method,
    }


def _greedy_match(estimated: list[dict], reference: list[dict]) -> tuple[float, float, float]:
    used = set()
    matches = 0
    for est in estimated:
        for idx, ref in enumerate(reference):
            if idx in used:
                continue
            if abs(est["start"] - ref["start"]) <= ONSET_TOL and abs(est["midi"] - ref["midi"]) <= PITCH_TOL:
                used.add(idx)
                matches += 1
                break
    p = matches / len(estimated)
    r = matches / len(reference)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def extract_priors(reference: list[dict]) -> dict:
    """Distill a reference transcription into reusable style priors."""
    if not reference:
        return {}
    pitches = np.array([n["midi"] for n in reference])
    durations = np.array([max(1e-3, n["end"] - n["start"]) for n in reference])
    intervals = np.diff(pitches)
    # span = earliest start to latest end of ANY note (the last-listed note need not end last)
    span = max(1e-3, max(n["end"] for n in reference) - min(n["start"] for n in reference))

    pc_hist = np.zeros(12)
    for p in pitches:
        pc_hist[int(p) % 12] += 1
    pc_hist /= pc_hist.sum()
    tonic_pc = int(np.argmax(pc_hist))
    scale_pcs = [int(i) for i in np.where(pc_hist > 0.03)[0]]
    scale_cents = sorted(((pc - tonic_pc) % 12) * 100 for pc in scale_pcs)

    return {
        "n_notes": len(reference),
        "tonic_pc": PITCH_CLASSES[tonic_pc],
        "scale_cents_from_tonic": scale_cents,
        "pitch_class_weights": {PITCH_CLASSES[i]: round(float(w), 3) for i, w in enumerate(pc_hist) if w > 0.01},
        "range_midi": [int(pitches.min()), int(pitches.max())],
        "median_note_duration": round(float(np.median(durations)), 3),
        "notes_per_second": round(len(reference) / (span + 1e-9), 2),
        "interval_profile": {
            "stepwise_ratio": round(float(np.mean(np.abs(intervals) <= 2)), 3) if len(intervals) else None,
            "leap_ratio": round(float(np.mean(np.abs(intervals) >= 5)), 3) if len(intervals) else None,
            "mean_abs_interval": round(float(np.mean(np.abs(intervals))), 2) if len(intervals) else None,
        },
    }


def learn_from_transcription(
    source: str,
    reference_path: str,
    style_name: str,
    start: float = 0.0,
    duration: float | None = None,
    stem: str | None = None,
) -> dict:
    """Full loop: transcribe -> score vs reference -> store priors + accuracy.

    The stored priors condition future transcriptions of this style, and the
    accuracy history shows whether the engine is getting better on it.
    """
    from . import styles
    from .melody import transcribe_notes

    reference = load_reference(reference_path)
    est = transcribe_notes(source, start=start, duration=duration, stem=stem)
    scores = evaluate(est["notes"], reference)
    priors = extract_priors(reference)

    profile = styles.load_or_create(style_name)
    entry = {
        "source": source,
        "reference": reference_path,
        "scores": scores,
        "engine": est.get("engine"),
        "learned_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    profile.setdefault("transcription_history", []).append(entry)
    profile["transcription_priors"] = _merge_priors(
        profile.get("transcription_priors"), priors
    )
    styles.save(profile)

    return {
        "style": style_name,
        "scores": scores,
        "priors_learned": priors,
        "history_length": len(profile["transcription_history"]),
        "note": (
            "Priors stored. Future transcribe_notes(style=...) calls for this "
            "style will snap pitches to the learned scale and range."
        ),
    }


def _merge_priors(old: dict | None, new: dict) -> dict:
    if not old:
        return new
    merged = dict(new)
    old_scale = set(old.get("scale_cents_from_tonic", []))
    new_scale = set(new.get("scale_cents_from_tonic", []))
    merged["scale_cents_from_tonic"] = sorted(old_scale | new_scale)
    if old.get("range_midi") and new.get("range_midi"):
        merged["range_midi"] = [
            min(old["range_midi"][0], new["range_midi"][0]),
            max(old["range_midi"][1], new["range_midi"][1]),
        ]
    return merged
