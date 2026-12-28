"""Metrics. Thin, deliberate wrappers over mir_eval.

Two opinions are encoded here.

First: report onset-only *and* onset+offset note F1. Onset-only is the number
everyone quotes and it flatters a transcriber that gets durations wrong, which
is precisely the failure mode that makes a lead sheet unreadable.

Second: never report a single F1 without an interval. A 12-track suite has
enough per-track variance that a 0.04 difference between two runs is usually
nothing, and a bootstrap interval makes that visible instead of arguable.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

import numpy as np
import mir_eval


# --------------------------------------------------------------------- notes
@dataclass
class NoteScore:
    onset_f1: float
    onset_precision: float
    onset_recall: float
    offset_f1: float          # onset + offset + pitch
    n_ref: int
    n_est: int

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


def _to_arrays(notes) -> tuple[np.ndarray, np.ndarray]:
    """notes: iterable of (onset_sec, offset_sec, midi_pitch)."""
    notes = [n for n in notes if n[1] > n[0]]
    if not notes:
        return np.zeros((0, 2)), np.zeros((0,))
    intervals = np.array([[n[0], n[1]] for n in notes], dtype=float)
    pitches = np.array([mir_eval.util.midi_to_hz(float(n[2])) for n in notes], dtype=float)
    return intervals, pitches


def score_notes(ref_notes, est_notes, onset_tolerance: float = 0.05) -> NoteScore:
    ref_i, ref_p = _to_arrays(ref_notes)
    est_i, est_p = _to_arrays(est_notes)
    if len(ref_i) == 0:
        raise ValueError("reference has no notes — nothing to score against")
    if len(est_i) == 0:
        return NoteScore(0.0, 0.0, 0.0, 0.0, len(ref_i), 0)

    p_on, r_on, f_on, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_i, ref_p, est_i, est_p,
        onset_tolerance=onset_tolerance, offset_ratio=None)
    _, _, f_off, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_i, ref_p, est_i, est_p,
        onset_tolerance=onset_tolerance, offset_ratio=0.2)
    return NoteScore(f_on, p_on, r_on, f_off, len(ref_i), len(est_i))


# -------------------------------------------------------------------- chords
CHORD_VOCABS = ("root", "majmin", "sevenths", "mirex")


def score_chords(ref_intervals, ref_labels, est_intervals, est_labels) -> dict:
    """MIREX-style weighted chord symbol recall across four vocabularies.

    `majmin` is the number comparable to the published template-matching and
    neural results; `sevenths` is the one that matters for a jazz lead sheet
    and is always the lower of the two.
    """
    ref_intervals = np.asarray(ref_intervals, dtype=float)
    est_intervals = np.asarray(est_intervals, dtype=float)
    est_intervals, est_labels = mir_eval.util.adjust_intervals(
        est_intervals, list(est_labels), ref_intervals.min(), ref_intervals.max(),
        mir_eval.chord.NO_CHORD, mir_eval.chord.NO_CHORD)
    intervals, ref_l, est_l = mir_eval.util.merge_labeled_intervals(
        ref_intervals, list(ref_labels), est_intervals, list(est_labels))
    durations = mir_eval.util.intervals_to_durations(intervals)

    out = {}
    for vocab in CHORD_VOCABS:
        comparison = getattr(mir_eval.chord, vocab)(ref_l, est_l)
        out[vocab] = round(float(mir_eval.chord.weighted_accuracy(comparison, durations)), 4)
    return out


# -------------------------------------------------------------------- tuning
def score_tuning(ref_cents, est_cents) -> dict:
    """For the microtonal claim: per-degree absolute error in cents.

    A tuning system verdict is only credible if the per-degree error is
    reported, not just a pass/fail against a 10-cent threshold.
    """
    if len(ref_cents) != len(est_cents):
        raise ValueError(
            f"degree count mismatch: reference has {len(ref_cents)}, "
            f"estimate has {len(est_cents)}. Recovering the wrong number of "
            "scale degrees is itself the result — do not pad to compare."
        )
    errs = [abs(float(a) - float(b)) for a, b in zip(ref_cents, est_cents)]
    return {
        "per_degree_cents": [round(e, 2) for e in errs],
        "max_cents": round(max(errs), 2),
        "mean_cents": round(sum(errs) / len(errs), 2),
        "within_10_cents": sum(e <= 10 for e in errs),
        "n_degrees": len(errs),
    }


# ----------------------------------------------------------------- aggregate
def bootstrap_ci(values, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap over per-track scores."""
    values = [float(v) for v in values]
    if len(values) < 2:
        return (values[0], values[0]) if values else (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values)
    means = arr[rng.integers(0, len(arr), size=(n, len(arr)))].mean(axis=1)
    return (round(float(np.quantile(means, alpha / 2)), 4),
            round(float(np.quantile(means, 1 - alpha / 2)), 4))


def aggregate(per_track: list[float], label: str = "score") -> dict:
    lo, hi = bootstrap_ci(per_track)
    return {
        "metric": label,
        "mean": round(statistics.fmean(per_track), 4),
        "median": round(statistics.median(per_track), 4),
        "ci95": [lo, hi],
        "n_tracks": len(per_track),
        "worst": round(min(per_track), 4),
    }


def compare(before: list[float], after: list[float], label: str = "score") -> dict:
    """Paired comparison for the learn_transcription claim.

    Returns the delta with a bootstrap interval over *paired differences*, and
    says plainly whether the interval crosses zero. The interesting claim is
    "priors help on held-out sources", and that claim is only supported if the
    interval sits above zero.
    """
    if len(before) != len(after):
        raise ValueError("paired comparison needs the same tracks in both runs")
    diffs = [aft - bef for bef, aft in zip(before, after)]
    lo, hi = bootstrap_ci(diffs)
    return {
        "metric": label,
        "before": aggregate(before, label),
        "after": aggregate(after, label),
        "delta_mean": round(statistics.fmean(diffs), 4),
        "delta_ci95": [lo, hi],
        "supported": bool(lo > 0),
        "verdict": ("priors help on held-out sources" if lo > 0 else
                    "no measurable effect on held-out sources — the interval "
                    "crosses zero"),
    }
