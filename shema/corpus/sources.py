"""Corpus — where an idiom's training material legitimately comes from.

The instinct is to feed it every songbook you can find. Two problems with
that, and the second is the one that matters.

The first is legal: published transcriptions of living artists are sold by
those artists. A product whose differentiator is derived from ingesting them
carries a liability that grows with its success.

The second is strategic: a corpus anyone can buy is a corpus any competitor can
buy. If Shema's advantage is "we scanned the books", the advantage lasts until
someone else scans the books. If the advantage is "it has heard *your*
transcriptions", it cannot be copied at any price, because nobody else has
them.

So this module reads three kinds of thing, and only three:

  public domain    scores whose copyright has expired — Bach through Brahms
  openly licensed  research corpora released for exactly this use
  yours            transcriptions you made, in MusicXML, MIDI or shema JSON

Every source carries its licence in `SOURCES` and the loader prints it. If a
number ever ends up in a pitch deck, the provenance is one command away.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

SOURCES = {
    "music21": dict(
        what="Bach chorales, Palestrina, Beethoven, Mozart, Haydn, Schumann, "
             "Chopin, Josquin, Monteverdi, plus ~1100 folk tunes",
        licence="public domain (works); BSD (music21 itself)",
        get="pip install music21 — the corpus ships with the package",
        n="~3,200 scores",
    ),
    "asap": dict(
        what="MusicXML scores aligned to MAESTRO piano performances — 16 "
             "composers including the Brahms op. 118 no. 2",
        licence="CC BY-NC-SA 4.0 (dataset); works are public domain",
        get="github.com/fosfrancesco/asap-dataset",
        n="1,067 performances, all with an xml score",
    ),
    "wjd": dict(
        what="456 jazz solos transcribed by hand, aligned to the recordings, "
             "with beat, chord and form annotations — 20 of them Coltrane",
        licence="free for research; cite Pfleiderer et al. 2017",
        get="jazzomat.hfm-weimar.de — see shema/eval/wjd.py",
        n="456 solos, ~200,000 notes",
    ),
    "maestro": dict(
        what="200 hours of virtuoso piano with audio and MIDI aligned to ~3 ms",
        licence="CC BY-NC-SA 4.0",
        get="magenta.tensorflow.org/datasets/maestro",
        n="1,276 performances",
    ),
    "guitarset": dict(
        what="guitar audio with per-string note annotations, six players",
        licence="CC BY 4.0",
        get="zenodo — GuitarSet",
        n="360 excerpts",
    ),
    "yours": dict(
        what="transcriptions you made yourself, in MusicXML, MIDI or JSON",
        licence="yours",
        get="point --root at the folder",
        n="however many you have — and this is the one that matters",
    ),
}


def print_sources() -> None:
    print("\nlegitimate sources for idiom fitting\n" + "=" * 72)
    for k, v in SOURCES.items():
        print(f"\n  {k}\n    {v['what']}\n    licence: {v['licence']}"
              f"\n    {v['n']}\n    {v['get']}")
    print("\n" + "=" * 72)
    print("Not on this list: published songbooks and transcription collections\n"
          "of living artists. They are sold by the people who made them, and a\n"
          "corpus anyone can buy is not a moat.\n")


# ------------------------------------------------------------------- loading
def _skyline(stream):
    """Melody from a polyphonic score: the highest sounding note at each onset.

    Crude next to real voice separation, and correct often enough for the
    statistics an idiom is made of — an idiom is a distribution, not a
    performance.
    """
    from music21 import chord as m21chord, note as m21note

    events = {}
    for el in stream.recurse().notes:
        off = float(el.offset if el.activeSite is None else el.getOffsetInHierarchy(stream))
        if isinstance(el, m21chord.Chord):
            p = max(n.pitch.midi for n in el.notes)
        elif isinstance(el, m21note.Note):
            p = el.pitch.midi
        else:
            continue
        dur = float(el.duration.quarterLength)
        if dur <= 0:
            continue
        prev = events.get(off)
        if prev is None or p > prev[0]:
            events[off] = (p, dur)
    out = []
    for off in sorted(events):
        p, d = events[off]
        out.append((off, off + d, int(p)))
    return out


def load_score(path: str) -> dict | None:
    """One score → one idiom-fitting entry. Quarter notes are the time unit,
    which makes `beat_sec` exactly 1.0 and keeps tempo out of the statistics."""
    from music21 import converter

    try:
        s = converter.parse(path)
    except Exception:
        return None
    notes = _skyline(s)
    if len(notes) < 24:
        return None
    try:
        k = s.analyze("key")
        tonic_pc = k.tonic.pitchClass
        keyname = f"{k.tonic.name} {k.mode}"
    except Exception:
        tonic_pc, keyname = 0, "unknown"
    return {"notes": notes, "tonic_pc": tonic_pc, "beat_sec": 1.0,
            "source": os.path.basename(path), "key": keyname}


def load_folder(root: str, limit: int | None = None) -> list[dict]:
    """Every MusicXML / MIDI / shema-JSON file under a folder. This is the
    entry point for your own transcriptions."""
    pats = ("*.musicxml", "*.xml", "*.mxl", "*.mid", "*.midi", "*.krn", "*.json")
    paths = sorted(p for pat in pats
                   for p in glob.glob(os.path.join(root, "**", pat), recursive=True))
    out = []
    for p in paths:
        if p.endswith(".json"):
            try:
                d = json.load(open(p))
                notes = [(n["start"], n["start"] + n["dur"], int(round(n["pitch"])))
                         for n in d.get("melody", {}).get("notes", d.get("notes", []))]
                if len(notes) >= 24:
                    out.append({"notes": notes,
                                "tonic_pc": int(d.get("tonic_pc", 0)),
                                "beat_sec": float(d.get("beat_sec", 0.5)),
                                "source": os.path.basename(p), "key": ""})
            except Exception:
                pass
        else:
            e = load_score(p)
            if e:
                out.append(e)
        if limit and len(out) >= limit:
            break
    return out


def load_music21(composer: str, limit: int = 30) -> list[dict]:
    """Public-domain scores that ship with music21 — no download at all."""
    from music21 import corpus

    out = []
    for p in corpus.getComposer(composer)[:limit * 2]:
        e = load_score(str(p))
        if e:
            out.append(e)
        if len(out) >= limit:
            break
    return out


def load_wjd_performer(db_path: str, performer: str) -> list[dict]:
    """A jazz soloist's own lines, from the Weimar transcriptions."""
    from ..eval.wjd import connect, list_solos, solo_notes

    con = connect(db_path)
    solos = list_solos(con, performers=[performer])
    if not solos:
        raise ValueError(f"no solos by {performer} in this database — "
                         "run `wjd_cli survey` to see who is in it")
    out = []
    for s in solos:
        notes = solo_notes(con, s.melid, frame="solo")
        tonic = 0
        if s.key:
            names = {"C": 0, "Db": 1, "C#": 1, "D": 2, "Eb": 3, "D#": 3, "E": 4,
                     "F": 5, "Gb": 6, "F#": 6, "G": 7, "Ab": 8, "G#": 8, "A": 9,
                     "Bb": 10, "A#": 10, "B": 11}
            tonic = names.get(s.key.split("-")[0].strip(), 0)
        out.append({"notes": notes, "tonic_pc": tonic,
                    "beat_sec": 60.0 / max(1.0, s.avgtempo),
                    "source": f"{s.performer} — {s.title}", "key": s.key})
    return out
