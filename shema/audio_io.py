"""Source resolution: local files, YouTube/direct URLs (yt-dlp), Spotify metadata.

Every tool funnels through :func:`load_audio` so callers can pass a file path,
a URL, or a ``ytsearch:`` query interchangeably. Spotify audio is never
downloaded; Spotify links resolve to metadata + YouTube search queries.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_SR = 22050

_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_SPOTIFY_RE = re.compile(
    r"open\.spotify\.com/(?:intl-[a-z]{2}/)?(track|album|playlist|artist)/([A-Za-z0-9]+)"
)


def cache_dir() -> Path:
    root = os.environ.get("SHEMA_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "shema"
    )
    path = Path(root) / "downloads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_spotify(source: str) -> bool:
    return bool(_SPOTIFY_RE.search(source))


def _download(source: str) -> Path:
    """Fetch a URL or ytsearch: query to a cached wav via yt-dlp + ffmpeg."""
    key = hashlib.sha1(source.encode("utf-8")).hexdigest()[:16]
    target = cache_dir() / key
    existing = target.with_suffix(".wav")
    if existing.exists():
        return existing
    if os.environ.get("SHEMA_ALLOW_DOWNLOAD") != "1":
        raise RuntimeError(
            "Shema does not download audio by default (opt-in switch). Supply a "
            "local file, or set SHEMA_ALLOW_DOWNLOAD=1 to opt in to fetching "
            f"{source!r} yourself."
        )
    import yt_dlp

    # quiet+noprogress are load-bearing: any stdout noise corrupts the MCP
    # stdio JSON-RPC channel.
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(target) + ".%(ext)s",
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
        "noplaylist": True,
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "wav"}
        ],
    }
    cookies = os.environ.get("SHEMA_COOKIES_FILE")
    if cookies:
        opts["cookiefile"] = cookies

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(source, download=True)
    except yt_dlp.utils.DownloadError as exc:
        message = str(exc)
        if "not a bot" in message or "Sign in" in message:
            raise RuntimeError(
                "YouTube blocked this network as a bot. On a personal machine "
                "this usually works; otherwise export browser cookies and set "
                "SHEMA_COOKIES_FILE to the cookies.txt path."
            ) from exc
        raise
    if info and info.get("entries"):
        info = info["entries"][0]
    if not existing.exists():
        raise RuntimeError(f"download produced no audio for {source!r}")
    meta = {
        "title": (info or {}).get("title"),
        "uploader": (info or {}).get("uploader"),
        "webpage_url": (info or {}).get("webpage_url"),
        "duration": (info or {}).get("duration"),
    }
    existing.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return existing


def resolve_to_file(source: str) -> tuple[Path, dict]:
    """Return (local wav/audio path, source metadata) for any supported source."""
    source = source.strip()
    if is_spotify(source):
        raise ValueError(
            "Spotify audio cannot be downloaded. Call resolve_spotify() to get "
            "track titles, then analyze via the suggested YouTube search query."
        )
    if _URL_RE.match(source) or source.startswith("ytsearch"):
        path = _download(source)
        meta_file = path.with_suffix(".json")
        meta = (
            json.loads(meta_file.read_text(encoding="utf-8"))
            if meta_file.exists()
            else {}
        )
        meta["resolved_from"] = source
        return path, meta

    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"audio file not found: {source}")
    return path, {"resolved_from": str(path)}


def load_audio(
    source: str,
    start: float = 0.0,
    duration: float | None = None,
    sr: int = DEFAULT_SR,
) -> tuple[np.ndarray, int, dict]:
    """Load mono audio from any source. Returns (y, sr, meta)."""
    import librosa

    path, meta = resolve_to_file(source)
    y, sr = librosa.load(
        str(path), sr=sr, mono=True, offset=start, duration=duration
    )
    if y.size == 0:
        raise ValueError(f"no audio decoded from {source!r} (offset too large?)")
    meta["analyzed_seconds"] = round(len(y) / sr, 2)
    meta["analysis_offset"] = start
    return y, sr, meta


def stereo_width(source: str, start: float = 0.0, duration: float | None = None) -> float | None:
    """Side/mid energy ratio in [0, 1]; None for mono sources."""
    import librosa

    path, _ = resolve_to_file(source)
    y, _sr = librosa.load(str(path), sr=DEFAULT_SR, mono=False, offset=start, duration=duration)
    if y.ndim != 2 or y.shape[0] < 2:
        return None
    mid = (y[0] + y[1]) / 2.0
    side = (y[0] - y[1]) / 2.0
    mid_e = float(np.mean(mid**2)) + 1e-12
    side_e = float(np.mean(side**2))
    return round(side_e / (side_e + mid_e), 3)


def resolve_spotify(url: str) -> dict:
    """Spotify page -> metadata + YouTube search queries (no credentials, no audio)."""
    match = _SPOTIFY_RE.search(url)
    if not match:
        raise ValueError(f"not a Spotify URL: {url!r}")
    kind, item_id = match.group(1), match.group(2)

    result: dict = {"kind": kind, "id": item_id, "url": url, "tracks": []}

    oembed = "https://open.spotify.com/oembed?url=" + urllib.parse.quote(url, safe="")
    try:
        with urllib.request.urlopen(oembed, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        result["title"] = data.get("title")
    except Exception as exc:  # noqa: BLE001 - network best-effort
        result["oembed_error"] = str(exc)

    # The public embed page carries a JSON payload with track listings for
    # albums/playlists. Best-effort scrape; degrade gracefully to title only.
    try:
        embed_url = f"https://open.spotify.com/embed/{kind}/{item_id}"
        req = urllib.request.Request(embed_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        m = re.search(
            r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>',
            html,
            re.DOTALL,
        )
        if m:
            payload = json.loads(m.group(1))
            entity = (
                payload.get("props", {})
                .get("pageProps", {})
                .get("state", {})
                .get("data", {})
                .get("entity", {})
            )
            result.setdefault("title", entity.get("title") or entity.get("name"))
            for item in entity.get("trackList", []) or []:
                result["tracks"].append(
                    {
                        "title": item.get("title"),
                        "artist": item.get("subtitle"),
                        "duration_ms": item.get("duration"),
                    }
                )
            artists = entity.get("artists") or []
            if artists and not result["tracks"]:
                result["artist"] = ", ".join(
                    a.get("name", "") for a in artists if isinstance(a, dict)
                )
    except Exception as exc:  # noqa: BLE001
        result["embed_error"] = str(exc)

    def query(title: str | None, artist: str | None = None) -> str | None:
        if not title:
            return None
        text = f"{artist} - {title}" if artist else title
        return "ytsearch1:" + text + " audio"

    if result["tracks"]:
        for track in result["tracks"]:
            track["youtube_query"] = query(track.get("title"), track.get("artist"))
    else:
        result["youtube_query"] = query(result.get("title"), result.get("artist"))
    result["note"] = (
        "Spotify audio is never downloaded. Pass a youtube_query value as the "
        "source of listen/transcribe tools to analyze a matching recording."
    )
    return result
