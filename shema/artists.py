"""Artist dossiers: actually listen through an artist's catalog and know it.

`study_artist` takes a Spotify artist/playlist/album page (or an explicit list
of sources), listens to each track, and builds a persistent dossier:
per-track musical + emotional reports, recurring chord progressions
(transposition-aware via roman numerals), recurring melodic motifs
(transposition-invariant interval patterns), emotional-arc tendencies, and
optional lyrics with hook detection. Built for artist management ("know my
catalog, explain it") and for learning from an artist you admire.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np


def artist_dir() -> Path:
    root = os.environ.get("SHEMA_ARTIST_DIR") or os.path.join(
        os.path.expanduser("~"), ".shema", "artists"
    )
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in name.strip().lower())


def _resolve_track_sources(artist: str, sources: list[str] | None, max_tracks: int) -> tuple[str, list[dict]]:
    """Returns (artist_name, [{source, title}]) from a Spotify page or explicit list."""
    from .audio_io import is_spotify, resolve_spotify

    if sources:
        return artist, [{"source": s, "title": Path(s).stem if not s.startswith(("http", "ytsearch")) else s} for s in sources[:max_tracks]]

    if is_spotify(artist):
        resolved = resolve_spotify(artist)
        name = resolved.get("title") or artist
        tracks = []
        for track in resolved.get("tracks", [])[:max_tracks]:
            if track.get("youtube_query"):
                tracks.append({"source": track["youtube_query"], "title": track.get("title")})
        if not tracks:
            raise ValueError(
                "no tracks found on the Spotify page; pass sources=[...] explicitly"
            )
        return name, tracks

    raise ValueError(
        "artist must be a Spotify artist/album/playlist URL, or pass sources=[...] "
        "with local files / YouTube URLs"
    )


def study_artist(
    artist: str,
    sources: list[str] | None = None,
    max_tracks: int = 5,
    duration_per_track: float | None = 120.0,
    include_lyrics: bool = False,
    include_motifs: bool = True,
) -> dict:
    """Listen through a catalog and build/extend the artist dossier."""
    from .analysis import analyze
    from .melody import transcribe_notes

    name, tracks = _resolve_track_sources(artist, sources, max_tracks)
    path = artist_dir() / (_slug(name) + ".json")
    dossier = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {"artist": name, "tracks": []}
    )
    known_titles = {t.get("title") for t in dossier["tracks"]}

    errors = []
    per_track_notes: dict[str, list[dict]] = {
        t["title"]: t.get("_notes", []) for t in dossier["tracks"] if t.get("_notes")
    }

    for track in tracks:
        title = track.get("title") or track["source"]
        if title in known_titles:
            continue
        try:
            report = analyze(track["source"], duration=duration_per_track)
            entry: dict = {
                "title": report["source"].get("title") or title,
                "source": track["source"],
                "studied_at": time.strftime("%Y-%m-%d %H:%M"),
                "tempo_bpm": report["rhythm"]["tempo_bpm"],
                "key": report["harmony"].get("name"),
                "mode": report["harmony"].get("mode"),
                "progression_loop": report["harmony"].get("progression_loop", []),
                "progression_roman": report["harmony"].get("progression_roman", []),
                "form": report.get("cues", {}).get("form"),
                "cues": report.get("cues", {}),
                "emotional_structure": report.get("emotional_structure", {}),
                "timbre_mfcc": report["timbre"].get("mfcc_mean"),
                "brightness_hz": report["timbre"].get("spectral_centroid_hz"),
                "dynamic_range_db": report["dynamics"].get("dynamic_range_db"),
            }
            if include_motifs:
                notes_rep = transcribe_notes(
                    track["source"], duration=min(duration_per_track or 60.0, 60.0)
                )
                entry["_notes"] = [
                    {"midi": n["midi"], "start": n["start"], "end": n["end"]}
                    for n in notes_rep["notes"]
                ]
                per_track_notes[entry["title"]] = entry["_notes"]
            if include_lyrics:
                try:
                    from .lyrics import transcribe_lyrics

                    lyr = transcribe_lyrics(track["source"], duration=duration_per_track)
                    entry["lyrics"] = {
                        "full_text": lyr["full_text"],
                        "language": lyr["language"],
                        "hook_candidates": lyr["structure"]["hook_candidates"],
                        "repetition_ratio": lyr["structure"]["repetition_ratio"],
                        "words_per_minute": lyr["words_per_minute"],
                    }
                except Exception as exc:  # noqa: BLE001 - lyrics are best-effort
                    entry["lyrics_error"] = str(exc)
            dossier["tracks"].append(entry)
        except Exception as exc:  # noqa: BLE001 - keep studying other tracks
            errors.append({"source": track["source"], "error": str(exc)})

    dossier["signature"] = _signature(dossier["tracks"], per_track_notes)
    dossier["updated_at"] = time.strftime("%Y-%m-%d %H:%M")
    path.write_text(json.dumps(dossier, indent=2, ensure_ascii=False), encoding="utf-8")

    public = {k: v for k, v in dossier.items() if k != "tracks"}
    public["tracks"] = [
        {k: v for k, v in t.items() if k != "_notes"} for t in dossier["tracks"]
    ]
    return {**public, "file": str(path), "errors": errors}


def _signature(tracks: list[dict], per_track_notes: dict[str, list[dict]]) -> dict:
    """Cross-catalog aggregation: what makes this artist this artist."""
    if not tracks:
        return {}

    tempos = [t["tempo_bpm"] for t in tracks if t.get("tempo_bpm")]
    keys = Counter(t["key"] for t in tracks if t.get("key"))
    modes = Counter(t["mode"] for t in tracks if t.get("mode"))
    forms = Counter(t["form"] for t in tracks if t.get("form"))
    arcs = Counter(
        t.get("emotional_structure", {}).get("arc", {}).get("shape")
        for t in tracks
        if t.get("emotional_structure", {}).get("arc", {}).get("shape")
    )

    progressions = Counter()
    for t in tracks:
        roman = t.get("progression_roman") or []
        if len(roman) >= 2:
            progressions["-".join(roman)] += 1

    signature: dict = {
        "n_tracks_studied": len(tracks),
        "tempo": {
            "mean_bpm": round(float(np.mean(tempos)), 1) if tempos else None,
            "range_bpm": [round(min(tempos), 1), round(max(tempos), 1)] if tempos else None,
        },
        "key_preferences": dict(keys.most_common(5)),
        "mode_tendency": dict(modes),
        "recurring_progressions": [
            {"progression": p, "n_tracks": c} for p, c in progressions.most_common(5)
        ],
        "form_habits": dict(forms.most_common(3)),
        "emotional_arc_tendencies": dict(arcs.most_common()),
        "brightness_hz_mean": round(
            float(np.mean([t["brightness_hz"] for t in tracks if t.get("brightness_hz")])), 0
        ) if any(t.get("brightness_hz") for t in tracks) else None,
    }

    if per_track_notes and len(per_track_notes) >= 1:
        from .motifs import find_recurring_motifs

        signature["recurring_melodic_motifs"] = find_recurring_motifs(per_track_notes)

    lyric_words: Counter = Counter()
    hooks = []
    for t in tracks:
        lyr = t.get("lyrics") or {}
        for hook in lyr.get("hook_candidates", []):
            hooks.append({"track": t["title"], **hook})
        for word in (lyr.get("full_text") or "").lower().split():
            if len(word) > 3:
                lyric_words[word.strip(".,!?\"'")] += 1
    if hooks:
        signature["lyrical"] = {
            "hooks_across_catalog": hooks[:10],
            "frequent_words": dict(lyric_words.most_common(15)),
        }
    return signature


def get_artist(name: str) -> dict:
    path = artist_dir() / (_slug(name) + ".json")
    if not path.exists():
        raise FileNotFoundError(f"no dossier for {name!r}; run study_artist first")
    dossier = json.loads(path.read_text(encoding="utf-8"))
    dossier["tracks"] = [
        {k: v for k, v in t.items() if k != "_notes"} for t in dossier.get("tracks", [])
    ]
    return dossier


def list_artists() -> list[dict]:
    out = []
    for path in sorted(artist_dir().glob("*.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            out.append(
                {
                    "artist": d.get("artist", path.stem),
                    "n_tracks": len(d.get("tracks", [])),
                    "updated_at": d.get("updated_at"),
                }
            )
        except Exception:  # noqa: BLE001
            continue
    return out
