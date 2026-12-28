"""Interactive listening reports: analyze → shema.listen/1 payload → template.

The viewer lives in ``report/template.html`` (see ``report/README``-notes in
the repo root README): one time axis governs the hero, the chord lane, the
piano roll and the arc; clicking a chord bar seeks *and voices the chord*
through Web Audio; confidence is drawn (bars under 0.60 hatch in coral); the
footer prints "unmeasured" until an eval stamp (``shema.eval.stamp_report``)
has been written into the payload.

This module adapts a full ``analyze()`` result into the ``shema.listen/1``
contract (``report/demo_report.json`` is the schema by example) and fills the
template. Both files are written: the HTML (open in a browser) and the payload
JSON (feed to ``stamp_report`` after an eval run, or into the viewer's
"load report" button).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path

import numpy as np

from .validity import unverified_fields as validity_fields

_TEMPLATE = Path(__file__).resolve().parent.parent / "report" / "template.html"


def reports_dir() -> Path:
    root = os.environ.get("SHEMA_REPORTS") or os.path.join(
        os.path.expanduser("~"), ".shema", "reports"
    )
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in name.strip().lower())[:60]


def _curves(y: np.ndarray, sr: int, points_per_sec: float = 3.0) -> tuple[list, list]:
    """Energy + brightness as [[t, v], ...] pairs on a shared time base."""
    import librosa

    duration = len(y) / sr
    n_points = max(16, int(duration * points_per_sec))
    hop = max(512, len(y) // (n_points * 2))
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    times = librosa.times_like(rms, sr=sr, hop_length=hop)

    def resample(v: np.ndarray) -> np.ndarray:
        win = np.hanning(7)
        v = np.convolve(v, win / win.sum(), mode="same")
        idx = np.linspace(0, len(v) - 1, n_points).astype(int)
        return v[idx]

    rms_db = librosa.amplitude_to_db(rms + 1e-9)
    rms_db = np.clip(rms_db, rms_db.max() - 42, rms_db.max())
    energy = resample((rms_db - rms_db.min()) / max(1e-9, np.ptp(rms_db)))
    bright = resample(np.clip(centroid, 0, 6000) / 6000.0)
    t = resample(times)
    e_curve = [[round(float(a), 3), round(float(b), 4)] for a, b in zip(t, energy)]
    b_curve = [[round(float(a), 3), round(float(b), 4)] for a, b in zip(t, bright)]
    return e_curve, b_curve


def _norm(value, lo: float, hi: float) -> float:
    if value is None:
        return 0.0
    return round(max(0.0, min(1.0, (float(value) - lo) / (hi - lo))), 3)


def to_listen_v1(
    source: str,
    start: float = 0.0,
    duration: float | None = 180.0,
    include_melody: bool = True,
    on_progress=None,
) -> dict:
    """Run the pipeline and shape the result to the shema.listen/1 contract.

    ``on_progress(stage: str)`` is called as each pipeline stage begins, so a
    caller (the web app) can narrate the listening in real time.
    """

    def _stage(name: str) -> None:
        if on_progress:
            on_progress(name)

    from . import audio_io
    from .analysis import analyze

    _stage("listening — rhythm, key, chords, structure")
    report = analyze(source, start=start, duration=duration)
    _stage("tracing energy and brightness")
    y, sr, meta = audio_io.load_audio(source, start=start, duration=duration)
    total = len(y) / sr
    energy_curve, brightness_curve = _curves(y, sr)

    rhythm = report.get("rhythm", {})
    harmony = report.get("harmony", {})
    dyn = report.get("dynamics", {})
    timb = report.get("timbre", {})
    emo = report.get("emotional_structure", {})
    emo_sections = {s["label"]: s for s in emo.get("sections", [])}

    spb = 60.0 / max(1e-9, rhythm.get("tempo_bpm") or 120.0)
    bar_sec = spb * (rhythm.get("meter_estimate", {}).get("beats_per_bar") or 4)

    chord_events = [
        {
            "chord": ev["chord"],
            "bar": int(ev["start"] / bar_sec) + 1,
            "start": ev["start"],
            "end": ev["end"],
            "confidence": ev["score"],
        }
        for ev in harmony.get("chord_events", [])
    ]

    sections = []
    for s in report.get("structure", []):
        es = emo_sections.get(s["label"], {})
        sections.append(
            {
                "label": s["label"],
                "start": s["start"],
                "end": s["end"],
                "energy": _norm(es.get("energy_db"), -40.0, 0.0),
                "brightness": _norm(es.get("brightness_hz"), 0.0, 6000.0),
                "rhythmic_density": _norm(es.get("onset_density"), 0.0, 8.0),
            }
        )

    transitions = [
        {"at": s["start"], "label": s["transition"]}
        for s in emo.get("sections", [])
        if s.get("transition") and s["transition"] not in ("opening",)
    ]

    melody = None
    if include_melody:
        try:
            _stage("transcribing the melody")
            from .melody import transcribe_notes

            mel = transcribe_notes(source, start=start, duration=duration)
            melody = {
                "engine": mel.get("engine", "unknown"),
                "stem": mel.get("stem") or "mix",
                "notes": [
                    {
                        "pitch": n["midi"],
                        "name": n["note"],
                        "start": round(n["start"] - start, 3),
                        "dur": round(n["end"] - n["start"], 3),
                        "cents_off": n.get("cents_off_12tet", 0),
                    }
                    for n in mel["notes"]
                    if n["start"] - start <= total
                ],
            }
        except Exception:  # noqa: BLE001 - melody panel is optional in the viewer
            melody = None

    cue_levels = {
        "tempo class": _norm(rhythm.get("tempo_bpm"), 0, 200),
        "timing feel": rhythm.get("beat_stability") or 0.0,
        "rhythmic density": _norm(rhythm.get("onset_density_per_sec"), 0, 8),
        "brightness": _norm(timb.get("spectral_centroid_hz"), 0, 5000),
        "percussiveness": timb.get("percussive_ratio") or 0.0,
        "dynamics": _norm(dyn.get("dynamic_range_db"), 0, 25),
    }
    cue_names = {
        "tempo class": "tempo", "timing feel": "timing_feel",
        "rhythmic density": "rhythmic_density", "brightness": "brightness",
        "percussiveness": "percussiveness", "dynamics": "dynamics",
    }
    cues = [
        {"name": name, "value": str(report.get("cues", {}).get(key, "—")),
         "level": round(float(cue_levels[name]), 3)}
        for name, key in cue_names.items()
    ]

    title = meta.get("title") or Path(str(source)).stem
    payload = {
        "schema": "shema.listen/1",
        "track": {
            "title": title,
            "artist": meta.get("artist") or meta.get("uploader") or "",
            "source": meta.get("resolved_from", str(source)),
            "duration_sec": report["duration_sec"],
            "analyzed_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        },
        "rhythm": {
            "tempo_bpm": rhythm.get("tempo_bpm"),
            "beat_stability": rhythm.get("beat_stability"),
            "meter_estimate": rhythm.get("meter_estimate")
            or {"beats_per_bar": 4, "confidence": 0.0},
            "onset_density_per_sec": rhythm.get("onset_density_per_sec"),
        },
        "harmony": {
            "tonic": harmony.get("tonic"),
            "mode": harmony.get("mode"),
            "name": harmony.get("name"),
            "confidence": harmony.get("confidence"),
            "margin": harmony.get("margin"),
            "harmonic_rhythm_per_bar": round(
                (harmony.get("harmonic_rhythm_changes_per_sec") or 0.0) * bar_sec, 2
            ),
            "modulations": [
                {"at": m.get("start"), "to": m.get("name"), "confidence": m.get("confidence")}
                for m in harmony.get("modulations", [])
            ],
            "chord_events": chord_events,
        },
        "loudness": {
            "integrated_lufs": dyn.get("integrated_lufs"),
            "dynamic_range_db": dyn.get("dynamic_range_db"),
        },
        "timbre": {
            "energy_curve": energy_curve,
            "brightness_curve": brightness_curve,
            "harmonic_percussive_ratio": round(
                (1.0 - (timb.get("percussive_ratio") or 0.5))
                / max(1e-9, timb.get("percussive_ratio") or 0.5), 2
            ),
            "stereo_width": timb.get("stereo_width"),
        },
        "sections": sections,
        "transitions": transitions,
        "emotional_arc": {
            "shape": emo.get("arc", {}).get("shape"),
            "climax_position": emo.get("arc", {}).get("climax_position"),
        },
        "cues": cues,
        # The report's own validity block travels with the payload, so the
        # viewer can say which numbers no guard checks (SHEMA_NEXT: a report
        # without its validity block is unverified).
        "validity": report.get("validity") or {
            "summary": "validity checks did not run; treat every number as unverified",
            "unverified": validity_fields(),
        },
        "evidence": {
            "engine": "shema 0.3.1",
            "chord_model": "template + viterbi (84 states)",
            # Filled by shema.eval.stamp_report after a real eval run —
            # the viewer prints "unmeasured" until then, on purpose.
            "eval": {
                "suite": "not yet run on held-out real audio",
                "note_f1": None,
                "chord_mirex": None,
            },
        },
    }
    if melody:
        payload["melody"] = melody
    return payload


def render_report(
    source: str,
    output_path: str | None = None,
    start: float = 0.0,
    duration: float | None = 180.0,
    include_melody: bool = True,
) -> dict:
    """Analyze a source and write the interactive HTML report + payload JSON.

    The report is self-contained (no network): click the hero to seek, click a
    chord bar to seek and hear the chord voiced, attach your own audio with
    "load audio". Returns both file paths.
    """
    payload = to_listen_v1(source, start=start, duration=duration,
                           include_melody=include_melody)

    template = _TEMPLATE.read_text(encoding="utf-8")
    html = template.replace("__DATA__", json.dumps(payload))

    out = (Path(output_path).expanduser() if output_path
           else reports_dir() / (_slug(payload["track"]["title"]) + ".html"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    payload_file = out.with_suffix(".json")
    payload_file.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    return {
        "report_file": str(out),
        "payload_file": str(payload_file),
        "title": payload["track"]["title"],
        "summary": {
            "tempo_bpm": payload["rhythm"]["tempo_bpm"],
            "key": payload["harmony"]["name"],
            "chords": len(payload["harmony"]["chord_events"]),
            "arc": payload["emotional_arc"]["shape"],
        },
        "note": (
            "Open the HTML in any browser — playable, seekable, chords voiced "
            "on click. The footer reads 'unmeasured' until shema.eval."
            "stamp_report writes an eval result into the payload JSON."
        ),
    }
