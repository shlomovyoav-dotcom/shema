"""Optional YourMT3+ backend, called as a separate process.

YourMT3+ is GPL-3.0. Shema never imports it, or anything that imports it.
This module only locates an install, runs ``third_party/yourmt3/run_transcribe.py``
in YourMT3's own venv, and parses the single JSON line it prints.

Install (once): see the YourMT3 project's own instructions. Location defaults to
``~/music-ai/yourmt3``; override with ``SHEMA_YOURMT3_DIR``.

Measured on a Mac (Apple silicon, CPU, torch 2.5.1): a 10 s clip took
10.55 s to transcribe plus 1.2 s to load — real-time factor ~1.06. Fine for
files; not live. Its examples/ folder (MAPS, Slakh, MusicNet, RWC) is drawn
from its training data, so it must not be used to score its accuracy.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

RUNNER = Path(__file__).resolve().parent.parent / "third_party" / "yourmt3" / "run_transcribe.py"
DRUM_CHANNEL = 9  # General MIDI channel 10, zero-based


def install_dir() -> Path:
    return Path(os.environ.get("SHEMA_YOURMT3_DIR", "~/music-ai/yourmt3")).expanduser()


def available() -> bool:
    root = install_dir()
    return (root / ".venv" / "bin" / "python").exists() and (root / "src").is_dir() \
        and RUNNER.exists()


def transcribe(audio_path: str, start: float = 0.0, duration: float | None = None,
               out_dir: str | None = None, timeout_sec: float = 1800.0) -> dict:
    """Run YourMT3+ on a file. Returns the runner's JSON payload.

    Notes come back in absolute file seconds (``start`` already added).
    """
    if not available():
        raise RuntimeError(
            f"YourMT3+ not installed at {install_dir()} (set SHEMA_YOURMT3_DIR); "
            "see the YourMT3 project's own instructions")

    import tempfile

    out = out_dir or tempfile.mkdtemp(prefix="shema_ymt3_")
    root = install_dir()
    cmd = [str(root / ".venv" / "bin" / "python"), str(RUNNER),
           str(Path(audio_path).resolve()), out,
           "--start", str(float(start)), "--root", str(root)]
    if duration is not None:
        cmd += ["--duration", str(float(duration))]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
        raise RuntimeError(f"YourMT3+ runner failed (exit {proc.returncode}):\n{tail}")

    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.startswith("{")]
    if not lines:
        raise RuntimeError("YourMT3+ runner printed no JSON result")
    return json.loads(lines[-1])


def to_shema_notes(payload: dict) -> tuple[list[dict], int]:
    """Convert runner notes to Shema's note dicts.

    Drum hits (MIDI channel 10) are not pitches; they are dropped from the
    pitched list and their count returned separately so nothing vanishes
    silently. Velocity is scaled to 0-1 to match Basic Pitch's amplitude.
    """
    import librosa

    pitched, drums = [], 0
    for n in payload.get("notes", []):
        if n.get("channel") == DRUM_CHANNEL:
            drums += 1
            continue
        midi = int(n["pitch"])
        start, end = float(n["start"]), float(n["end"])
        pitched.append({
            "note": librosa.midi_to_note(midi),
            "midi": midi,
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
            "velocity": round(int(n.get("velocity", 100)) / 127.0, 2),
            "channel": int(n.get("channel", 0)),
        })
    pitched.sort(key=lambda x: (x["start"], x["midi"]))
    return pitched, drums
