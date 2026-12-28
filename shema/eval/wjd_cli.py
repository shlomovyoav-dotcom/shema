"""Command line for the WJD suite.

    # 1. see what's in the database, and how dense it gets
    python -m shema.eval.wjd_cli survey --db ~/wjazzd.db

    # 2. emit the list of recordings to locate (auto-fills unambiguous matches)
    python -m shema.eval.wjd_cli manifest --db ~/wjazzd.db \\
        --audio-root ~/Music --out wjd_audio.csv --instrument ts --min-nps 6

    # 3. score, with priors fitted on a source-disjoint fit split
    python -m shema.eval.wjd_cli run --db ~/wjazzd.db --manifest wjd_audio.csv \\
        --split performer --out-dir eval_out --no-priors

    # 4. engines head to head, per instrument (SHEMA_NEXT step 4)
    python -m shema.eval.wjd_cli compare-engines --db ~/wjazzd.db \\
        --manifest wjd_audio.csv --engines auto,yourmt3
"""
from __future__ import annotations

import argparse
import json
import sys

from .harness import run_engines, run_notes
from .wjd import WJDError
from .wjd import (connect, density_report, list_solos, load_audio_manifest,
                  make_loader, wjd_items, write_audio_manifest)


def _filters(a):
    return dict(
        instruments=[a.instrument] if a.instrument else None,
        performers=[a.performer] if a.performer else None,
        min_notes=a.min_notes,
        min_notes_per_sec=a.min_nps,
    )


def cmd_survey(a) -> int:
    con = connect(a.db)
    solos = list_solos(con, **_filters(a))
    if not solos:
        print("no solos matched those filters."); return 1
    by_p: dict[str, int] = {}
    for s in solos:
        by_p[s.performer] = by_p.get(s.performer, 0) + 1
    print(f"\n{len(solos)} solos · {len(by_p)} performers · "
          f"{sum(s.n_notes for s in solos):,} notes\n")
    print(f"{'performer':<22}{'title':<30}{'inst':<6}{'bpm':>7}"
          f"{'notes':>8}{'n/sec':>8}")
    print("-" * 81)
    for d in density_report(solos)[:a.top]:
        print(f"{d['performer'][:21]:<22}{d['title'][:29]:<30}"
              f"{d['instrument']:<6}{d['tempo_bpm']:>7.0f}"
              f"{d['n_notes']:>8}{d['notes_per_sec']:>8.1f}")
    print("-" * 81)
    print("published transcribers were measured near 0.79 F1 on clean solo guitar\n"
          "and near 0.38 on dense full-band mixes. Everything above ~8 notes/sec\n"
          "is outside the range anyone has reported a number for.\n")
    return 0


def cmd_manifest(a) -> int:
    con = connect(a.db)
    solos = list_solos(con, **_filters(a))
    filled = write_audio_manifest(solos, a.out, audio_root=a.audio_root)
    print(f"wrote {a.out}: {len(solos)} solos, {filled} audio paths auto-matched.")
    if filled < len(solos):
        print(f"fill in audio_path for the remaining {len(solos) - filled} rows.\n"
              "WJD ships no audio, and a wrong take scores as a transcription\n"
              "failure rather than as the mistake it is — so nothing is guessed.")
    return 0


def cmd_run(a) -> int:
    con = connect(a.db)
    solos = list_solos(con, **_filters(a))
    audio = load_audio_manifest(a.manifest)
    items = wjd_items(con, solos, audio, a.db, split_by=a.split, frame=a.frame)
    print(f"{len(items)} solos with audio · split by {a.split} · frame {a.frame}")

    if not a.no_priors:
        # Labelled as failing (AGENTS.md rule 4) rather than half-wired: the
        # prior-fitting path needs learn_transcription(source, reference_path,
        # style_name) per track, which this CLI does not yet supply.
        print("\nprior-conditioned runs are not wired into this CLI yet.\n"
              "re-run with --no-priors for a cold score, or call run_notes()\n"
              "directly with a fit_priors function.", file=sys.stderr)
        return 2

    res = run_notes(
        items=items,
        transcribe=lambda path, _priors: _notes_as_tuples(path, a.engine),
        load_ref=make_loader(con, frame=a.frame),
        fit_priors=None, out_dir=a.out_dir,
    )
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("per_track", "published_baselines")}, indent=2))
    return 0


def _notes_as_tuples(path: str, engine: str):
    """transcribe_notes returns a report; the scorer wants (onset, offset, midi)."""
    from shema.melody import transcribe_notes

    rep = transcribe_notes(path, engine=engine)
    return [(n["start"], n["end"], n["midi"]) for n in rep["notes"]]


def cmd_compare_engines(a) -> int:
    con = connect(a.db)
    solos = list_solos(con, **_filters(a))
    audio = load_audio_manifest(a.manifest)
    items = wjd_items(con, solos, audio, a.db, split_by="performer", frame=a.frame)
    names = [e.strip() for e in a.engines.split(",") if e.strip()]
    print(f"{len(items)} solos with audio · engines {names} · frame {a.frame}")
    if not items:
        print("no solos with audio — fill in the manifest first.", file=sys.stderr)
        return 1
    res = run_engines(
        items=items,
        engines={n: (lambda path, _n=n: _notes_as_tuples(path, _n)) for n in names},
        load_ref=make_loader(con, frame=a.frame),
        out_dir=a.out_dir,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "per_track"}, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="shema.eval.wjd_cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--db", required=True, help="path to wjazzd.db")
        sp.add_argument("--instrument", help="ts, as, ss, tp, tb, cl, bs, ...")
        sp.add_argument("--performer")
        sp.add_argument("--min-notes", type=int, default=0)
        sp.add_argument("--min-nps", type=float, default=0.0,
                        dest="min_nps", help="minimum notes per second")

    s = sub.add_parser("survey"); common(s)
    s.add_argument("--top", type=int, default=25); s.set_defaults(fn=cmd_survey)

    m = sub.add_parser("manifest"); common(m)
    m.add_argument("--audio-root"); m.add_argument("--out", default="wjd_audio.csv")
    m.set_defaults(fn=cmd_manifest)

    r = sub.add_parser("run"); common(r)
    r.add_argument("--manifest", required=True)
    r.add_argument("--split", choices=["performer", "record"], default="performer")
    r.add_argument("--frame", choices=["track", "solo"], default="track")
    r.add_argument("--fit-fraction", type=float, default=0.4)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--no-priors", action="store_true")
    r.add_argument("--engine", default="auto",
                   choices=["auto", "polyphonic", "f0", "yourmt3"])
    r.add_argument("--out-dir", default="eval_out"); r.set_defaults(fn=cmd_run)

    c = sub.add_parser("compare-engines",
                       help="score engines on the same solos, per instrument"); common(c)
    c.add_argument("--manifest", required=True)
    c.add_argument("--engines", default="auto,yourmt3",
                   help="comma list; the FIRST is the baseline the others must beat")
    c.add_argument("--frame", choices=["track", "solo"], default="track")
    c.add_argument("--out-dir", default="eval_out"); c.set_defaults(fn=cmd_compare_engines)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except WJDError as e:            # an expected problem, not a crash
        print(f"\n{e}\n", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
