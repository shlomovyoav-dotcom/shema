"""Persistent style library: learn styles from tracks, match new audio to them.

A style profile aggregates per-track scalar features (tempo, brightness,
dynamics, harmonic pace, percussiveness, mode) plus a mean MFCC timbre vector
and a chord-quality vocabulary. Profiles are JSON files that survive sessions,
so Claude accumulates listening experience over time.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from .analysis import analyze

_SCALAR_KEYS = {
    "tempo_bpm": ("rhythm", "tempo_bpm"),
    "beat_stability": ("rhythm", "beat_stability"),
    "onset_density": ("rhythm", "onset_density_per_sec"),
    "brightness_hz": ("timbre", "spectral_centroid_hz"),
    "flatness": ("timbre", "spectral_flatness"),
    "percussive_ratio": ("timbre", "percussive_ratio"),
    "dynamic_range_db": ("dynamics", "dynamic_range_db"),
    "harmonic_pace": ("harmony", "harmonic_rhythm_changes_per_sec"),
}


def style_dir() -> Path:
    root = os.environ.get("SHEMA_STYLE_DIR") or os.path.join(
        os.path.expanduser("~"), ".shema", "styles"
    )
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in name.strip().lower())


def _track_vector(report: dict) -> dict:
    vec = {}
    for key, (section, field) in _SCALAR_KEYS.items():
        value = report.get(section, {}).get(field)
        vec[key] = float(value) if value is not None else None
    vec["mode_minor"] = 1.0 if report.get("harmony", {}).get("mode") == "minor" else 0.0
    vec["mfcc"] = report.get("timbre", {}).get("mfcc_mean", [])
    loop = report.get("harmony", {}).get("progression_loop", [])
    vec["chords"] = loop
    return vec


def load_or_create(style_name: str) -> dict:
    path = style_dir() / (_slug(style_name) + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"name": style_name, "tracks": [], "notes": ""}


def save(profile: dict) -> str:
    path = style_dir() / (_slug(profile["name"]) + ".json")
    path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


def learn_style(
    style_name: str,
    sources: list[str],
    notes: str = "",
    duration_per_track: float | None = 120.0,
) -> dict:
    """Analyze sources and merge them into a (new or existing) style profile."""
    path = style_dir() / (_slug(style_name) + ".json")
    profile = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {"name": style_name, "tracks": [], "notes": notes}
    )
    if notes:
        profile["notes"] = notes

    errors = []
    for source in sources:
        try:
            report = analyze(source, duration=duration_per_track)
            profile["tracks"].append(
                {
                    "source": report["source"].get("title")
                    or report["source"].get("resolved_from"),
                    "vector": _track_vector(report),
                    "cues": report.get("cues", {}),
                    "added_at": time.strftime("%Y-%m-%d %H:%M"),
                }
            )
        except Exception as exc:  # noqa: BLE001 - keep learning from other tracks
            errors.append({"source": source, "error": str(exc)})

    profile["summary"] = _summarize(profile["tracks"])
    path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "style": style_name,
        "file": str(path),
        "n_tracks_total": len(profile["tracks"]),
        "summary": profile["summary"],
        "errors": errors,
    }


def _summarize(tracks: list[dict]) -> dict:
    if not tracks:
        return {}
    summary: dict = {}
    for key in list(_SCALAR_KEYS) + ["mode_minor"]:
        values = [t["vector"].get(key) for t in tracks if t["vector"].get(key) is not None]
        if values:
            summary[key] = {
                "mean": round(float(np.mean(values)), 3),
                "std": round(float(np.std(values)), 3),
            }
    mfccs = [t["vector"]["mfcc"] for t in tracks if t["vector"].get("mfcc")]
    if mfccs:
        summary["mfcc_mean"] = [round(float(v), 2) for v in np.mean(mfccs, axis=0)]
    chord_counts: dict[str, int] = {}
    for t in tracks:
        for chord in t["vector"].get("chords", []):
            chord_counts[chord] = chord_counts.get(chord, 0) + 1
    summary["common_chords"] = sorted(chord_counts, key=chord_counts.get, reverse=True)[:8]
    return summary


def list_styles() -> list[dict]:
    out = []
    for path in sorted(style_dir().glob("*.json")):
        try:
            profile = json.loads(path.read_text(encoding="utf-8"))
            out.append(
                {
                    "name": profile.get("name", path.stem),
                    "n_tracks": len(profile.get("tracks", [])),
                    "notes": profile.get("notes", ""),
                }
            )
        except Exception:  # noqa: BLE001
            continue
    return out


def get_style(style_name: str) -> dict:
    path = style_dir() / (_slug(style_name) + ".json")
    if not path.exists():
        raise FileNotFoundError(f"no style named {style_name!r}; see list_styles()")
    return json.loads(path.read_text(encoding="utf-8"))


def identify_style(source: str, duration: float | None = 120.0) -> dict:
    """Rank the track against every learned style with per-dimension detail."""
    styles = [json.loads(p.read_text(encoding="utf-8")) for p in style_dir().glob("*.json")]
    styles = [s for s in styles if s.get("summary")]
    if not styles:
        return {"error": "style library is empty; call learn_style first"}

    report = analyze(source, duration=duration)
    vec = _track_vector(report)

    rankings = []
    for style in styles:
        summary = style["summary"]
        dims, detail = [], {}
        for key in list(_SCALAR_KEYS) + ["mode_minor"]:
            if key not in summary or vec.get(key) is None:
                continue
            mean, std = summary[key]["mean"], max(summary[key]["std"], _floor(key))
            z = abs(vec[key] - mean) / std
            sim = float(np.exp(-0.5 * z * z))  # gaussian membership in [0,1]
            dims.append(sim)
            detail[key] = {"track": vec[key], "style_mean": mean, "similarity": round(sim, 3)}
        mfcc_sim = None
        if summary.get("mfcc_mean") and vec.get("mfcc"):
            a, b = np.array(vec["mfcc"]), np.array(summary["mfcc_mean"])
            mfcc_sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            mfcc_sim = (mfcc_sim + 1) / 2
            dims.append(mfcc_sim)
            detail["timbre_mfcc"] = {"similarity": round(mfcc_sim, 3)}
        score = round(float(np.mean(dims)), 3) if dims else 0.0
        rankings.append({"style": style["name"], "score": score, "dimensions": detail})

    rankings.sort(key=lambda r: r["score"], reverse=True)
    return {
        "source": report["source"],
        "track_cues": report.get("cues", {}),
        "rankings": rankings,
        "best_match": rankings[0]["style"] if rankings else None,
    }


def _floor(key: str) -> float:
    """Minimum std per dimension so single-track styles don't over-penalize."""
    floors = {
        "tempo_bpm": 8.0,
        "beat_stability": 0.05,
        "onset_density": 0.5,
        "brightness_hz": 250.0,
        "flatness": 0.01,
        "percussive_ratio": 0.08,
        "dynamic_range_db": 2.0,
        "harmonic_pace": 0.1,
        "mode_minor": 0.3,
    }
    return floors.get(key, 0.1)
