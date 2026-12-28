"""Recurring musical motif mining across a set of note transcriptions.

Motifs are represented as interval sequences (semitone steps between
consecutive notes), which makes matching transposition-invariant: the same
lick in C and in F# counts as one motif. This is how we surface an artist's
melodic fingerprints across a catalog.
"""

from __future__ import annotations

from collections import Counter, defaultdict

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def interval_ngrams(notes: list[dict], n_min: int = 3, n_max: int = 5,
                    max_gap: float = 1.0, register_window: int = 14) -> Counter:
    """Count interval n-grams in one track's note list (monophonic reading).

    Notes further apart than max_gap seconds break the phrase (a motif does
    not span a long rest). Notes far outside the track's median register are
    dropped first — polyphonic transcription occasionally hallucinates octave
    outliers that would corrupt the interval sequence.
    """
    if not notes:
        return Counter()
    import statistics

    median_midi = statistics.median(n["midi"] for n in notes)
    filtered = [n for n in notes if abs(n["midi"] - median_midi) <= register_window]
    ordered = sorted(filtered, key=lambda x: x["start"])
    phrases: list[list[int]] = [[]]
    for prev, cur in zip(ordered[:-1], ordered[1:]):
        if cur["start"] - prev["end"] > max_gap:
            phrases.append([])
            continue
        phrases[-1].append(int(cur["midi"] - prev["midi"]))

    counts: Counter = Counter()
    for intervals in phrases:
        for n in range(n_min, n_max + 1):
            for i in range(len(intervals) - n + 1):
                gram = tuple(intervals[i : i + n])
                if all(g == 0 for g in gram):
                    continue  # repeated single pitch is not a melodic motif
                counts[gram] += 1
    return counts


def _spell(gram: tuple, start_midi: int = 60) -> str:
    """Render an interval motif as example notes from C4 for readability."""
    pitches = [start_midi]
    for step in gram:
        pitches.append(pitches[-1] + step)
    def name(m: int) -> str:
        return NOTE_NAMES[m % 12] + str(m // 12 - 1)
    return " ".join(name(p) for p in pitches)


def find_recurring_motifs(
    per_track_notes: dict[str, list[dict]],
    min_tracks: int = 2,
    min_total: int = 3,
    top_k: int = 10,
) -> list[dict]:
    """Motifs shared across tracks (or heavily repeated within one).

    Returns motifs sorted by (n_tracks, total occurrences), each with the
    interval pattern, an example spelling, and per-track counts.
    """
    per_track_counts = {track: interval_ngrams(notes) for track, notes in per_track_notes.items()}

    presence: dict[tuple, dict[str, int]] = defaultdict(dict)
    for track, counts in per_track_counts.items():
        for gram, count in counts.items():
            presence[gram][track] = count

    results = []
    for gram, track_counts in presence.items():
        total = sum(track_counts.values())
        n_tracks = len(track_counts)
        if n_tracks < min_tracks and total < min_total:
            continue
        results.append(
            {
                "intervals": list(gram),
                "length_notes": len(gram) + 1,
                "example_from_C4": _spell(gram),
                "n_tracks": n_tracks,
                "total_occurrences": total,
                "per_track": track_counts,
            }
        )

    # Prefer motifs spanning more tracks, then longer, then more frequent;
    # drop sub-motifs contained in a stronger longer motif.
    results.sort(key=lambda m: (m["n_tracks"], m["length_notes"], m["total_occurrences"]), reverse=True)
    pruned: list[dict] = []
    for motif in results:
        contained = any(
            _is_subsequence(tuple(motif["intervals"]), tuple(kept["intervals"]))
            and motif["n_tracks"] <= kept["n_tracks"]
            for kept in pruned
        )
        if not contained:
            pruned.append(motif)
        if len(pruned) >= top_k:
            break
    return pruned


def _is_subsequence(small: tuple, big: tuple) -> bool:
    if len(small) >= len(big):
        return False
    return any(big[i : i + len(small)] == small for i in range(len(big) - len(small) + 1))
