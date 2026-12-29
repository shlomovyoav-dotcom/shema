"""Lyrics transcription (faster-whisper on the vocals stem) + structure mining.

Beyond raw text we detect repetition structure: lines that recur are chorus /
hook candidates, which is what an artist-management or songwriting analysis
actually needs.
"""

from __future__ import annotations

import os
import re
from collections import Counter


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def transcribe_lyrics(
    source: str,
    language: str | None = None,
    use_vocal_stem: bool = True,
    start: float = 0.0,
    duration: float | None = None,
) -> dict:
    """Transcribe sung/spoken words with timestamps + repetition analysis."""
    if not whisper_available():
        raise RuntimeError(
            "lyrics need faster-whisper, part of the deep tier: run "
            "install-deep.sh in Shema's plugin folder (it downloads a small "
            "model on first use)"
        )
    from faster_whisper import WhisperModel

    from . import audio_io
    from .stems import demucs_available, stem_source

    actual = source
    stem_used = "mix"
    if use_vocal_stem and demucs_available():
        try:
            actual = stem_source(source, "vocals")
            stem_used = "vocals (demucs)"
        except Exception:  # noqa: BLE001 - fall back to the mix
            pass

    path, meta = audio_io.resolve_to_file(actual)

    model_size = os.environ.get("SHEMA_WHISPER_MODEL", "base")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments_iter, info = model.transcribe(
        str(path),
        language=language,
        vad_filter=True,
        clip_timestamps=f"{start},{start + duration}" if duration else "0",
    )

    segments = [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
        for s in segments_iter
        if s.text.strip()
    ]
    text = " ".join(s["text"] for s in segments)

    return {
        "source": meta,
        "stem_used": stem_used,
        "model": f"faster-whisper/{model_size}",
        "language": info.language,
        "language_probability": round(float(info.language_probability), 2),
        "segments": segments,
        "full_text": text,
        "structure": repetition_structure(segments),
        "words_per_minute": _wpm(segments),
    }


def _normalize_line(text: str) -> str:
    return re.sub(r"[^\w\s']", "", text.lower()).strip()


def repetition_structure(segments: list[dict]) -> dict:
    """Repetition mining: hook/chorus candidates from repeated lines AND
    repeated word n-grams (robust to how the ASR happens to cut segments)."""
    normalized = [(_normalize_line(s["text"]), s) for s in segments]

    # Line-level repeats.
    line_counts = Counter(n for n, _ in normalized if len(n.split()) >= 3)
    repeated_lines = {line: c for line, c in line_counts.items() if c >= 2}

    # Phrase-level repeats across the whole text (3-6 word n-grams).
    words = _normalize_line(" ".join(s["text"] for s in segments)).split()
    phrase_counts: Counter = Counter()
    for n in range(3, 7):
        for i in range(len(words) - n + 1):
            phrase_counts[" ".join(words[i : i + n])] += 1
    repeated_phrases = {p: c for p, c in phrase_counts.items() if c >= 2}

    merged: dict[str, int] = dict(repeated_lines)
    # Prefer the longest phrase per repeated family; skip sub-phrases and
    # rotations (phrases sharing most of their words with a kept one).
    for phrase, count in sorted(repeated_phrases.items(), key=lambda kv: (-len(kv[0]), -kv[1])):
        words_p = set(phrase.split())
        overlapping = any(
            phrase in kept
            or len(words_p & set(kept.split())) / max(1, len(words_p)) > 0.6
            for kept in merged
        )
        if not overlapping:
            merged[phrase] = count
    hooks = sorted(merged.items(), key=lambda kv: (kv[1], len(kv[0])), reverse=True)

    labeled = []
    for norm, seg in normalized:
        is_hook = norm in repeated_lines or any(h in norm for h, _ in hooks[:5])
        labeled.append({**seg, "role": "hook/chorus candidate" if is_hook else "verse material"})

    hook_words = sum(c * len(p.split()) for p, c in hooks[:5])
    return {
        "hook_candidates": [{"line": line, "times": c} for line, c in hooks[:5]],
        "repetition_ratio": round(min(1.0, hook_words / max(1, len(words))), 2),
        "labeled_segments": labeled,
    }


def _wpm(segments: list[dict]) -> float | None:
    if not segments:
        return None
    words = sum(len(s["text"].split()) for s in segments)
    span = segments[-1]["end"] - segments[0]["start"]
    return round(words / span * 60.0, 1) if span > 0 else None
