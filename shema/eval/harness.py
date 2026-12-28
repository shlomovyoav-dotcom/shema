"""The runner.

Point it at a local dataset root and a transcribe function; it produces a
score, an interval, and a stamp that the HTML report reads. Until that stamp
exists the report shows "unmeasured", which is the honest state of every
number Shema currently quotes.

No dataset is downloaded here. GuitarSet, MAESTRO, MedleyDB and Slakh each
carry their own terms; the adapters read a directory you already have and fail
with a specific message if the layout is not what they expect.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import asdict
from typing import Callable, Iterable

from .metrics import (NoteScore, aggregate, compare, score_chords, score_notes)
from .splits import Item, LeakageError, Split, source_disjoint_split, write_split

# Published figures, for reading your own result in context. These are
# literature values, NOT measured by this harness — never mix them into a
# results table without this label attached.
PUBLISHED_BASELINES = {
    "basic_pitch": {
        "guitarset_note_f1_no_offset": 0.79,
        "vocals_molina_note_f1_no_offset": 0.52,
        "dense_full_mix_note_f1": 0.38,
        "note": "Spotify Basic Pitch, published evaluation",
    },
    "chords_majmin": {
        "binary_templates_f": 0.55,
        "learned_templates_f": 0.61,
        "hmm_smoothed_f": 0.72,
        "neural_btc": 0.89,
        "note": "published chord-recognition results on recorded audio",
    },
}


# ------------------------------------------------------------------ adapters
def _need(path: str, what: str) -> None:
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"{what} not found at {path}. This harness never downloads data — "
            f"obtain {what} under its own terms and pass --root."
        )


def guitarset(root: str) -> list[Item]:
    """GuitarSet: source_id is the player, which is how the dataset's own
    six-fold protocol splits. Filenames look like `00_BN1-129-Eb_comp`."""
    _need(root, "GuitarSet")
    audio_dir = os.path.join(root, "audio_mono-mic")
    anno_dir = os.path.join(root, "annotation")
    items = []
    for wav in sorted(glob.glob(os.path.join(audio_dir, "*.wav"))):
        stem = os.path.basename(wav).rsplit("_mic", 1)[0]
        ref = os.path.join(anno_dir, stem + ".jams")
        if not os.path.exists(ref):
            continue
        player = stem.split("_", 1)[0]
        items.append(Item(item_id=stem, audio_path=wav, ref_path=ref,
                          source_id=f"player-{player}", kind="notes",
                          meta={"suite": "guitarset"}))
    if not items:
        raise FileNotFoundError(
            f"GuitarSet layout not recognised under {root}. Expected "
            "audio_mono-mic/*.wav alongside annotation/*.jams."
        )
    return items


def own_catalogue(root: str) -> list[Item]:
    """Your own recordings with your own trusted transcriptions.

    This is the suite that actually matters for Shema's differentiator: it is
    the only one where the priors are supposed to be personal. Layout:

        root/<artist>/<track>.wav
        root/<artist>/<track>.mid      (or .json in shema note format)

    source_id is the artist folder, so priors fitted on one artist are never
    scored on that artist.
    """
    _need(root, "your catalogue")
    items = []
    for artist_dir in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(artist_dir):
            continue
        artist = os.path.basename(artist_dir)
        for audio in sorted(glob.glob(os.path.join(artist_dir, "*.wav")) +
                            glob.glob(os.path.join(artist_dir, "*.flac"))):
            base = os.path.splitext(audio)[0]
            ref = next((base + ext for ext in (".mid", ".midi", ".json")
                        if os.path.exists(base + ext)), None)
            if ref is None:
                continue
            items.append(Item(item_id=os.path.basename(base), audio_path=audio,
                              ref_path=ref, source_id=artist, kind="notes",
                              meta={"suite": "own_catalogue"}))
    if not items:
        raise FileNotFoundError(
            f"no audio+reference pairs under {root}. Each recording needs a "
            "trusted .mid/.json next to it — an untrusted reference produces a "
            "confident wrong number."
        )
    return items


SUITES: dict[str, Callable[[str], list[Item]]] = {
    "guitarset": guitarset,
    "own_catalogue": own_catalogue,
}


# -------------------------------------------------------------------- runner
TranscribeFn = Callable[[str, dict | None], Iterable[tuple]]
"""(audio_path, priors_or_None) -> iterable of (onset_sec, offset_sec, midi)."""

LoadRefFn = Callable[[str], Iterable[tuple]]
FitPriorsFn = Callable[[list[Item]], dict]


def run_notes(
    items: list[Item],
    transcribe: TranscribeFn,
    load_ref: LoadRefFn,
    fit_priors: FitPriorsFn | None = None,
    fit_fraction: float = 0.4,
    seed: int = 0,
    out_dir: str = "eval_out",
) -> dict:
    """Score note transcription, optionally with a paired prior-conditioned run.

    When `fit_priors` is given, the same held-out tracks are transcribed twice —
    once cold, once with priors fitted on a source-disjoint fit split — and the
    delta is reported as a paired difference with an interval. That is the only
    form in which a "learning improved F1" claim survives contact.
    """
    os.makedirs(out_dir, exist_ok=True)
    priors = None
    if fit_priors is not None:
        split: Split = source_disjoint_split(items, fit_fraction, seed)
        write_split(split, os.path.join(out_dir, "split.json"))
        priors = fit_priors(split.fit)
        test = split.test
    else:
        test = items

    cold, warm, rows = [], [], []
    for it in test:
        ref = list(load_ref(it.ref_path))
        s0: NoteScore = score_notes(ref, list(transcribe(it.audio_path, None)))
        cold.append(s0.onset_f1)
        row = {"item": it.item_id, "source": it.source_id, "cold": s0.as_dict()}
        if priors is not None:
            s1: NoteScore = score_notes(ref, list(transcribe(it.audio_path, priors)))
            warm.append(s1.onset_f1)
            row["with_priors"] = s1.as_dict()
        rows.append(row)

    result = {
        "suite": test[0].meta.get("suite", "unknown") if test else "empty",
        "n_test_tracks": len(test),
        "test_sources": sorted({i.source_id for i in test}),
        "onset_f1": aggregate(cold, "note onset F1"),
        "per_track": rows,
        "published_baselines": PUBLISHED_BASELINES,
    }
    if priors is not None:
        result["prior_effect"] = compare(cold, warm, "note onset F1")
    with open(os.path.join(out_dir, "eval_report.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def run_chords(items, transcribe_chords, load_ref_chords, out_dir="eval_out") -> dict:
    """Score chord estimation. Reports every vocabulary, because a majmin
    number quoted alone is the standard way this task gets oversold."""
    os.makedirs(out_dir, exist_ok=True)
    rows, majmin, sevenths = [], [], []
    for it in items:
        ri, rl = load_ref_chords(it.ref_path)
        ei, elab = transcribe_chords(it.audio_path)
        s = score_chords(ri, rl, ei, elab)
        rows.append({"item": it.item_id, "source": it.source_id, **s})
        majmin.append(s["majmin"])
        sevenths.append(s["sevenths"])
    result = {
        "n_tracks": len(items),
        "majmin": aggregate(majmin, "chord majmin WCSR"),
        "sevenths": aggregate(sevenths, "chord sevenths WCSR"),
        "per_track": rows,
        "published_baselines": PUBLISHED_BASELINES["chords_majmin"],
    }
    with open(os.path.join(out_dir, "chord_report.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


# ------------------------------------------------------- stamp into a report
def stamp_report(listen_report_path: str, eval_result: dict,
                 chord_result: dict | None = None) -> None:
    """Write measured scores into a listen report's evidence block.

    The HTML viewer prints "unmeasured" and a warning until this has run, so a
    chart can never be shared looking authoritative when nothing has been
    checked.
    """
    with open(listen_report_path) as f:
        rep = json.load(f)
    ev = rep.setdefault("evidence", {}).setdefault("eval", {})
    ev["suite"] = eval_result.get("suite")
    ev["note_f1"] = eval_result["onset_f1"]["mean"]
    ev["note_f1_ci95"] = eval_result["onset_f1"]["ci95"]
    ev["n_test_tracks"] = eval_result["n_test_tracks"]
    if "prior_effect" in eval_result:
        ev["prior_delta"] = eval_result["prior_effect"]["delta_mean"]
        ev["prior_delta_ci95"] = eval_result["prior_effect"]["delta_ci95"]
        ev["prior_supported"] = eval_result["prior_effect"]["supported"]
    if chord_result:
        ev["chord_mirex"] = chord_result["majmin"]["mean"]
        ev["chord_sevenths"] = chord_result["sevenths"]["mean"]
    with open(listen_report_path, "w") as f:
        json.dump(rep, f, separators=(",", ":"))


def run_engines(
    items: list[Item],
    engines: dict[str, Callable[[str], Iterable]],
    load_ref: LoadRefFn,
    out_dir: str = "eval_out",
    group_key: str = "instrument",
) -> dict:
    """Score several transcription engines on the SAME tracks, per group.

    SHEMA_NEXT step 4: keep whichever backend wins for each instrument, and do
    not switch a default without numbers. So every engine sees identical
    items, scores are grouped by `item.meta[group_key]`, and each challenger is
    compared to the FIRST engine with a paired interval. A group where the
    interval crosses zero has no winner, and says so.

    `engines` maps a name to fn(audio_path) -> iterable of
    (onset_sec, offset_sec, midi_pitch).
    """
    if len(engines) < 2:
        raise ValueError("comparing engines needs at least two")
    os.makedirs(out_dir, exist_ok=True)
    names = list(engines)
    baseline = names[0]

    per_track, groups = [], {}
    for it in items:
        ref = list(load_ref(it.ref_path))
        g = str(it.meta.get(group_key, "unknown"))
        row = {"item": it.item_id, "source": it.source_id, group_key: g}
        for name in names:
            s: NoteScore = score_notes(ref, list(engines[name](it.audio_path)))
            row[name] = s.as_dict()
            groups.setdefault(g, {}).setdefault(name, []).append(s.onset_f1)
        per_track.append(row)

    by_group = {}
    for g, scores in sorted(groups.items()):
        entry = {"n_tracks": len(scores[baseline]),
                 "onset_f1": {n: aggregate(scores[n], f"{n} onset F1") for n in names}}
        vs = {}
        for n in names[1:]:
            if len(scores[n]) >= 2:
                c = compare(scores[baseline], scores[n], f"{n} - {baseline} onset F1")
                c["verdict"] = (f"{n} beats {baseline} on held-out tracks" if c["supported"]
                                else f"no measurable advantage for {n} — the interval "
                                     "crosses or sits below zero")
                vs[n] = c
        entry["vs_" + baseline] = vs
        winner, why = baseline, "no challenger's paired interval sits above zero"
        best = None
        for n, c in vs.items():
            if c.get("supported") and (best is None or c["delta_ci95"][0] > best[1]):
                best = (n, c["delta_ci95"][0])
        if best:
            winner, why = best[0], f"{best[0]}'s paired interval sits above zero"
        entry["keep"] = winner if len(scores[baseline]) >= 2 else None
        entry["reason"] = why if entry["keep"] else "fewer than 2 tracks — no verdict"
        by_group[g] = entry

    result = {"engines": names, "baseline": baseline, "group_key": group_key,
              "n_tracks": len(items), "by_" + group_key: by_group,
              "per_track": per_track}
    with open(os.path.join(out_dir, "engine_comparison.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result
