"""Persistent track library for the studio.

Layout under ``~/.shema/app`` (override with ``SHEMA_APP_DIR``):

    library.json          index: one summary row per track
    audio/<id>.<ext>      the audio the report plays
    payloads/<id>.json    full shema.listen/1 payloads (stampable by the eval
                          harness — the viewer footer stays honest)
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import threading
from pathlib import Path

_LOCK = threading.Lock()


def app_dir() -> Path:
    root = os.environ.get("SHEMA_APP_DIR") or os.path.join(
        os.path.expanduser("~"), ".shema", "app"
    )
    path = Path(root)
    (path / "audio").mkdir(parents=True, exist_ok=True)
    (path / "payloads").mkdir(parents=True, exist_ok=True)
    (path / "follows").mkdir(parents=True, exist_ok=True)
    return path


def _index_file() -> Path:
    return app_dir() / "library.json"


def _read_index() -> list[dict]:
    f = _index_file()
    if not f.exists():
        return []
    return json.loads(f.read_text(encoding="utf-8"))


def _write_index(rows: list[dict]) -> None:
    _index_file().write_text(json.dumps(rows, indent=1), encoding="utf-8")


def new_id() -> str:
    return secrets.token_hex(6)


def _spark(payload: dict, points: int = 28) -> list[float]:
    curve = payload.get("timbre", {}).get("energy_curve") or []
    if not curve:
        return []
    values = [v for _, v in curve]
    step = max(1, len(values) // points)
    return [round(max(values[i : i + step]), 3) for i in range(0, len(values), step)][:points]


def add_track(track_id: str, payload: dict, audio_src: Path) -> dict:
    """Store audio + payload and index a summary row. Returns the row."""
    base = app_dir()
    ext = audio_src.suffix.lower() or ".wav"
    dest = base / "audio" / f"{track_id}{ext}"
    if audio_src.resolve() != dest.resolve():
        shutil.copyfile(audio_src, dest)
    payload["track"]["audio_url"] = f"/api/audio/{track_id}"
    (base / "payloads" / f"{track_id}.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8"
    )

    row = {
        "id": track_id,
        "title": payload["track"]["title"],
        "artist": payload["track"]["artist"],
        "source": payload["track"]["source"],
        "duration_sec": payload["track"]["duration_sec"],
        "analyzed_at": payload["track"]["analyzed_at"],
        "tempo_bpm": payload["rhythm"]["tempo_bpm"],
        "key": payload["harmony"]["name"],
        "chords": len(payload["harmony"]["chord_events"]),
        "arc": payload["emotional_arc"]["shape"],
        "spark": _spark(payload),
        "audio_ext": ext,
    }
    with _LOCK:
        rows = [r for r in _read_index() if r["id"] != track_id]
        rows.insert(0, row)
        _write_index(rows)
    return row


def list_tracks() -> list[dict]:
    with _LOCK:
        return _read_index()


def get_track(track_id: str) -> dict | None:
    for row in list_tracks():
        if row["id"] == track_id:
            return row
    return None


def payload_path(track_id: str) -> Path:
    return app_dir() / "payloads" / f"{track_id}.json"


def follow_path(follow_id: str) -> Path:
    return app_dir() / "follows" / f"{follow_id}.json"


def save_follow(follow_id: str, payload: dict) -> Path:
    path = follow_path(follow_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def audio_path(track_id: str) -> Path | None:
    row = get_track(track_id)
    if not row:
        return None
    path = app_dir() / "audio" / f"{track_id}{row['audio_ext']}"
    return path if path.exists() else None


def remove_track(track_id: str) -> bool:
    with _LOCK:
        rows = _read_index()
        kept = [r for r in rows if r["id"] != track_id]
        if len(kept) == len(rows):
            return False
        _write_index(kept)
    for folder, suffixes in (("payloads", [".json"]), ("audio", [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"])):
        for suffix in suffixes:
            f = app_dir() / folder / f"{track_id}{suffix}"
            if f.exists():
                f.unlink()
    return True
