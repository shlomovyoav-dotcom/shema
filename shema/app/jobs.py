"""Background listening jobs with staged, human-readable progress."""

from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

from . import library

_JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()


def get_job(job_id: str) -> dict | None:
    with _LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def _update(job_id: str, **fields) -> None:
    with _LOCK:
        _JOBS[job_id].update(fields)


def _run_follow(job_id: str, source: str, chart: str, title_hint: str | None,
                duration: float | None) -> None:
    from ..audio_io import resolve_to_file
    from ..follow import follow_chart

    try:
        _update(job_id, status="running", stage="fetching the audio")
        local, _meta = resolve_to_file(source)
        _update(job_id, stage="tracking the form")
        payload = follow_chart(str(local), chart, duration=duration)
        payload["schema"] = "shema.follow/1"
        payload["real_audio_accuracy"] = "unmeasured"
        if title_hint:
            payload["source_title"] = title_hint
        follow_id = library.new_id()
        library.save_follow(follow_id, payload)
        local = Path(local)
        if local.parent == library.app_dir() / "uploads":
            local.unlink(missing_ok=True)
        _update(job_id, status="done", stage="done", follow_id=follow_id)
    except Exception as exc:  # noqa: BLE001 - job errors surface in the UI
        _update(
            job_id,
            status="error",
            stage="failed",
            error=str(exc) or exc.__class__.__name__,
            trace=traceback.format_exc(limit=3),
        )


def _run(job_id: str, source: str, title_hint: str | None, duration: float | None) -> None:
    from ..audio_io import resolve_to_file
    from ..report import to_listen_v1

    try:
        _update(job_id, status="running", stage="fetching the audio")
        local, meta = resolve_to_file(source)

        payload = to_listen_v1(
            str(local),
            duration=duration,
            on_progress=lambda stage: _update(job_id, stage=stage),
        )
        if title_hint:
            payload["track"]["title"] = title_hint
        elif meta.get("title"):
            payload["track"]["title"] = meta["title"]
        if meta.get("uploader") and not payload["track"]["artist"]:
            payload["track"]["artist"] = meta["uploader"]
        if meta.get("resolved_from"):
            payload["track"]["source"] = meta["resolved_from"]

        _update(job_id, stage="filing it in the library")
        track_id = library.new_id()
        library.add_track(track_id, payload, Path(local))
        # Uploads land in a scratch dir; the library keeps its own copy.
        local = Path(local)
        if local.parent == library.app_dir() / "uploads":
            local.unlink(missing_ok=True)
        _update(job_id, status="done", stage="done", track_id=track_id)
    except Exception as exc:  # noqa: BLE001 - job errors surface in the UI
        _update(
            job_id,
            status="error",
            stage="failed",
            error=str(exc) or exc.__class__.__name__,
            trace=traceback.format_exc(limit=3),
        )


def _new_job(source: str) -> str:
    job_id = library.new_id()
    with _LOCK:
        _JOBS[job_id] = {
            "id": job_id,
            "status": "queued",
            "stage": "queued",
            "source": source,
            "created": time.time(),
            "track_id": None,
            "follow_id": None,
            "error": None,
        }
    return job_id


def submit(source: str, title_hint: str | None = None, duration: float | None = None) -> str:
    """Start a listening job; returns the job id immediately."""
    job_id = _new_job(source)
    thread = threading.Thread(
        target=_run, args=(job_id, source, title_hint, duration), daemon=True
    )
    thread.start()
    return job_id


def submit_follow(
    source: str,
    chart: str,
    title_hint: str | None = None,
    duration: float | None = None,
) -> str:
    """Start a chart-follow job; returns the job id immediately."""
    job_id = _new_job(source)
    _update(job_id, stage="queued to follow " + chart)
    thread = threading.Thread(
        target=_run_follow,
        args=(job_id, source, chart, title_hint, duration),
        daemon=True,
    )
    thread.start()
    return job_id
