"""Beat-synchronous chord recognition: full vocabulary + Viterbi decoding.

Perception v2: 7 chord qualities (maj, min, 7, maj7, min7, dim, sus4) over 12
roots = 84 states, decoded jointly with a Viterbi pass whose self-transition
bias models the fact that real music holds chords for beats/bars at a time.
This replaces per-beat argmax + median filtering — the decoder trades a
slightly worse frame here for a musically coherent sequence overall.
"""

from __future__ import annotations

import numpy as np

from .key import PITCH_CLASSES

_QUALITIES: dict[str, list[int]] = {
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "min7": [0, 3, 7, 10],
    "dim": [0, 3, 6],
    "sus4": [0, 5, 7],
}


def _templates() -> tuple[np.ndarray, list[tuple[str, str]]]:
    rows, labels = [], []
    for root in range(12):
        for quality, intervals in _QUALITIES.items():
            vec = np.zeros(12)
            for iv in intervals:
                vec[(root + iv) % 12] = 1.0
            vec[root] += 0.5  # weight the root slightly
            rows.append(vec / np.linalg.norm(vec))
            labels.append((PITCH_CLASSES[root], quality))
    return np.array(rows), labels


_TEMPLATE_MATRIX, _TEMPLATE_LABELS = _templates()


def chord_name(root: str, quality: str) -> str:
    if quality == "maj":
        return root
    if quality == "min":
        return root + "m"
    if quality == "min7":
        return root + "m7"
    return root + quality


def _viterbi(scores: np.ndarray, self_bias: float = 2.2, beta: float = 9.0) -> np.ndarray:
    """Max-product decoding over chord states.

    scores: (n_states, n_beats) template similarities in [0, 1].
    self_bias: log-space bonus for staying on the same chord — the musical
    prior that harmonies persist. beta: emission sharpness (softmax temp).
    Returns the best state path (n_beats,).
    """
    n_states, n = scores.shape
    # Log-emissions via tempered softmax so near-ties stay near-ties.
    logits = beta * scores
    log_emit = logits - np.log(np.exp(logits - logits.max(axis=0)).sum(axis=0)) - logits.max(axis=0)

    delta = log_emit[:, 0].copy()
    back = np.zeros((n_states, n), dtype=np.int32)
    for t in range(1, n):
        # Transition: best predecessor is either yourself (+ self_bias) or the
        # globally best other state; uniform switch cost keeps this O(states).
        stay = delta + self_bias
        best_prev = int(delta.argmax())
        switch = delta[best_prev]
        take_stay = stay >= switch
        delta = np.where(take_stay, stay, switch) + log_emit[:, t]
        back[:, t] = np.where(take_stay, np.arange(n_states), best_prev)

    path = np.zeros(n, dtype=np.int32)
    path[-1] = int(delta.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


def detect_chords(
    chroma_sync: np.ndarray,
    boundary_times: np.ndarray,
    smoothing_beats: int = 3,  # kept for API compat; Viterbi handles smoothing
    min_score: float = 0.5,
) -> list[dict]:
    """chroma_sync: (12, n_beats) beat-synchronous chroma; boundary_times has
    n_beats + 1 entries (interval edges). Returns chord events:
    {chord, root, quality, start, end, beats, score}.
    """
    n = chroma_sync.shape[1]
    if n == 0:
        return []
    norms = np.linalg.norm(chroma_sync, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    scores = _TEMPLATE_MATRIX @ (chroma_sync / norms)  # (84, n_beats)
    best = _viterbi(scores)
    best_scores = scores[best, np.arange(n)]

    # Interval i spans times[i] .. times[i+1].
    times = np.asarray(boundary_times, dtype=float)
    while len(times) < n + 1:
        step = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
        times = np.append(times, times[-1] + step)

    events: list[dict] = []
    idx = 0
    while idx < n:
        j = idx
        while j < n and best[j] == best[idx]:
            j += 1
        root, quality = _TEMPLATE_LABELS[int(best[idx])]
        score = float(best_scores[idx:j].mean())
        events.append(
            {
                "chord": chord_name(root, quality) if score >= min_score else "N.C.",
                "root": root,
                "quality": quality,
                "start": round(float(times[idx]), 3),
                "end": round(float(times[min(j, n)]), 3),
                "beats": int(j - idx),
                "score": round(score, 3),
            }
        )
        idx = j
    return events


def group_into_bars(events: list[dict], beats_per_bar: int = 4) -> list[dict]:
    """Re-express chord events as bars: [{bar, chords: [names]}]."""
    if not events:
        return []
    flat: list[str] = []
    for ev in events:
        flat.extend([ev["chord"]] * ev["beats"])
    bars = []
    for bar_idx in range(0, len(flat), beats_per_bar):
        beats = flat[bar_idx : bar_idx + beats_per_bar]
        dedup = [beats[0]]
        for name in beats[1:]:
            if name != dedup[-1]:
                dedup.append(name)
        bars.append({"bar": bar_idx // beats_per_bar + 1, "chords": dedup})
    return bars


def progression_summary(events: list[dict], max_len: int = 8) -> list[str]:
    """Most common short chord loop (change-level, ignoring N.C.)."""
    names = [ev["chord"] for ev in events if ev["chord"] != "N.C."]
    dedup = [names[0]] if names else []
    for name in names[1:]:
        if name != dedup[-1]:
            dedup.append(name)
    if len(dedup) <= max_len:
        return dedup
    best_seq, best_count = dedup[:4], 0
    for size in (4, 3, 2):
        counts: dict[tuple, int] = {}
        for i in range(len(dedup) - size + 1):
            seq = tuple(dedup[i : i + size])
            counts[seq] = counts.get(seq, 0) + 1
        seq, count = max(counts.items(), key=lambda kv: (kv[1], len(kv[0])))
        if count > best_count and count >= 2:
            best_seq, best_count = list(seq), count
    return best_seq


def harmonic_rhythm(events: list[dict], duration: float) -> float:
    """Chord changes per second (proxy for harmonic pace)."""
    changes = max(0, len([e for e in events if e["chord"] != "N.C."]) - 1)
    return round(changes / duration, 3) if duration > 0 else 0.0
