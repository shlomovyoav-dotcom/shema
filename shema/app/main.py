"""FastAPI server for the shema listening studio."""

from __future__ import annotations

import html
import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from .. import charts as shema_charts
from ..shared.web import routes as _trainer_routes
from . import jobs, library

_ROOT = Path(__file__).resolve().parents[2]
_VIEWER = _ROOT / "report" / "template.html"
_HOME = Path(__file__).parent / "web" / "index.html"

_AUDIO_TYPES = {
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
    ".flac": "audio/flac", ".ogg": "audio/ogg", ".webm": "audio/webm",
}

_BACK_LINK = (
    '<a href="/" style="position:fixed;left:14px;bottom:14px;z-index:60;'
    'font:600 11px ui-monospace,monospace;letter-spacing:.08em;'
    'text-decoration:none;color:#e8edf1;background:#2a3138;'
    'padding:7px 12px;border-radius:999px;opacity:.92">&#8592; library</a>'
)

app = FastAPI(title="shema studio", docs_url=None, redoc_url=None)
app.router.routes.extend(_trainer_routes())


def _save_upload(file: UploadFile) -> Path:
    uploads = library.app_dir() / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "").suffix.lower() or ".wav"
    if suffix not in _AUDIO_TYPES:
        raise HTTPException(415, f"unsupported audio type: {suffix}")
    dest = uploads / f"{library.new_id()}{suffix}"
    return dest


async def _source_from_request(
    file: UploadFile | None, url: str | None
) -> tuple[str, str | None]:
    if file is not None and file.filename:
        dest = _save_upload(file)
        dest.write_bytes(await file.read())
        return str(dest), Path(file.filename).stem
    if url and url.strip():
        return url.strip(), None
    raise HTTPException(400, "send an audio file or a url")


def _require_bundled_chart(chart: str | None) -> str:
    if not chart or not chart.strip():
        raise HTTPException(400, "chart is required")
    chart_id = chart.strip()
    known = {c["id"] for c in shema_charts.list_charts()}
    if chart_id not in known:
        raise HTTPException(404, f"no chart {chart_id}")
    return chart_id


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return _HOME.read_text(encoding="utf-8")


@app.get("/api/charts")
def api_charts() -> list[dict]:
    return shema_charts.list_charts()


@app.post("/api/analyze")
async def analyze(
    file: UploadFile | None = File(None),
    url: str | None = Form(None),
    duration: float | None = Form(None),
) -> JSONResponse:
    source, title_hint = await _source_from_request(file, url)
    job_id = jobs.submit(source, title_hint=title_hint, duration=duration)
    return JSONResponse({"job_id": job_id})


@app.post("/api/follow")
async def follow(
    file: UploadFile | None = File(None),
    url: str | None = Form(None),
    chart: str | None = Form(None),
    duration: float | None = Form(None),
) -> JSONResponse:
    chart_id = _require_bundled_chart(chart)
    source, title_hint = await _source_from_request(file, url)
    job_id = jobs.submit_follow(
        source, chart_id, title_hint=title_hint, duration=duration
    )
    return JSONResponse({"job_id": job_id})


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "no such job")
    job.pop("trace", None)
    return job


@app.get("/api/library")
def library_index() -> list[dict]:
    return library.list_tracks()


@app.delete("/api/library/{track_id}")
def library_remove(track_id: str) -> dict:
    if not library.remove_track(track_id):
        raise HTTPException(404, "no such track")
    return {"removed": track_id}


@app.get("/api/audio/{track_id}")
def audio(track_id: str) -> FileResponse:
    path = library.audio_path(track_id)
    if not path:
        raise HTTPException(404, "no audio for this track")
    return FileResponse(path, media_type=_AUDIO_TYPES.get(path.suffix, "application/octet-stream"))


@app.get("/api/payload/{track_id}")
def payload(track_id: str) -> FileResponse:
    path = library.payload_path(track_id)
    if not path.exists():
        raise HTTPException(404, "no such track")
    return FileResponse(path, media_type="application/json")


@app.get("/api/follows/{follow_id}")
def follow_payload(follow_id: str) -> FileResponse:
    path = library.follow_path(follow_id)
    if not path.exists():
        raise HTTPException(404, "no such follow")
    return FileResponse(path, media_type="application/json")


def _follow_page(data: dict) -> str:
    title = html.escape((data.get("chart") or {}).get("title") or "chart follow")
    rows = []
    for entry in data.get("timeline") or []:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(entry.get('form_bar', '')))}</td>"
            f"<td>{html.escape(str(entry.get('chord', '')))}</td>"
            f"<td>{html.escape(str(entry.get('start', '')))}–{html.escape(str(entry.get('end', '')))}</td>"
            f"<td>{html.escape(str(entry.get('agreement', '')))}</td>"
            "</tr>"
        )
    table = "\n".join(rows) or "<tr><td colspan='4'>no timeline</td></tr>"
    agreement = html.escape(str(data.get("mean_agreement", "—")))
    entered = html.escape(str(data.get("entered_at_form_bar", "—")))

    anchor_check = data.get("anchor_check")
    if anchor_check:
        err_bars = anchor_check.get("mean_phase_error_bars", "—")
        drift = anchor_check.get("drift_sec", "—")
        accuracy_chip = (
            f'<span class="chip" title="phase error against this chart\'s '
            f'printed timestamps, wrapped into one chorus">'
            f'phase error vs anchors: {html.escape(str(err_bars))} bars '
            f'(drift {html.escape(str(drift))}s)</span>'
        )
        accuracy_note = (
            "phase error is measured against this chart's own printed anchor "
            "timestamps, wrapped into one chorus (chorus identity is ambiguous "
            "in a cyclic form). a small, near-constant error means the tracker "
            "is locked but this recording may be timed differently from the "
            "source that was transcribed; a growing error means the tempo is "
            "wrong. this is a real measurement, not a synthetic-audio claim."
        )
    else:
        accuracy_chip = '<span class="chip">real-audio accuracy: unmeasured</span>'
        accuracy_note = (
            "agreement is cosine similarity against the written changes. "
            "this chart carries no printed anchor timestamps, so phase "
            "accuracy is unmeasured for this track."
        )

    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>shema · {title}</title>
<style>
body{{margin:0;font-family:-apple-system,Segoe UI,sans-serif;background:#e9edf0;color:#2a3138}}
main{{max-width:720px;margin:0 auto;padding:28px 18px 80px}}
h1{{font-size:22px;margin:0 0 6px}}
.ml{{font:10px/1.4 ui-monospace,monospace;letter-spacing:.12em;text-transform:lowercase;color:#8d99a3}}
.chips{{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0 22px}}
.chip{{border:1px solid #d5dde2;background:#fff;border-radius:6px;padding:4px 8px;font:11px ui-monospace,monospace}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #d5dde2;border-radius:10px;overflow:hidden}}
th,td{{text-align:left;padding:8px 10px;font-size:13px;border-bottom:1px solid #eef2f4}}
th{{font:10px ui-monospace,monospace;letter-spacing:.08em;text-transform:uppercase;color:#8d99a3}}
footer{{margin-top:28px}}
</style></head><body>
{_BACK_LINK}
<main>
<p class="ml">chart follow · position in a known form</p>
<h1>{title}</h1>
<div class="chips">
  <span class="chip">entered bar {entered}</span>
  <span class="chip">mean agreement {agreement}</span>
  {accuracy_chip}
</div>
<table>
  <thead><tr><th>bar</th><th>chord</th><th>time</th><th>agree</th></tr></thead>
  <tbody>{table}</tbody>
</table>
<footer><span class="ml">{accuracy_note}</span></footer>
</main></body></html>
"""


@app.get("/follow/{follow_id}", response_class=HTMLResponse)
def follow_page(follow_id: str) -> str:
    path = library.follow_path(follow_id)
    if not path.exists():
        raise HTTPException(404, "no such follow")
    data = json.loads(path.read_text(encoding="utf-8"))
    return _follow_page(data)


@app.get("/track/{track_id}", response_class=HTMLResponse)
def track_page(track_id: str) -> str:
    path = library.payload_path(track_id)
    if not path.exists():
        raise HTTPException(404, "no such track")
    data = json.loads(path.read_text(encoding="utf-8"))
    page = _VIEWER.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data))
    return page.replace("<body>", "<body>" + _BACK_LINK, 1)


def run(host: str = "127.0.0.1", port: int = 8340) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="warning")
