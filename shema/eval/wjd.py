"""Weimar Jazz Database adapter.

456 note-for-note solo transcriptions by hand, time-aligned to the original
recordings, with beat, chord, form and chorus annotations — including 20 John
Coltrane solos, from "Blues by Five" (1956) up to "Impressions" (1961) at 4954
notes and 293 BPM. That is the hardest material a transcriber will ever see,
and it is the only place where "can Shema write Coltrane" stops being an
opinion.

Three traps are handled here explicitly, because each one silently produces a
wrong number rather than an error:

1. **The onset offset.** `melody.onset` is measured from the start of the *solo
   cut*, not the start of the track. `transcription_info.solostart_sec` is the
   offset. Score a full track against un-offset onsets and every note misses;
   score a solo cut against offset onsets and every note misses. This module
   makes the frame of reference an explicit argument that must be chosen.

2. **Fractional pitch.** `melody.pitch` is fractional MIDI. Rounding it is
   correct for note metrics and wrong for tuning: the fractional part *is* the
   intonation, and `melody.f0_med_dev` carries the median deviation from 12-TET
   in cents. Both are exposed separately.

3. **The split.** WJD has one performer across many records, and the same tune
   across many performers. `split_by="performer"` answers "do priors learned
   from other players transfer" — the generalization claim. `split_by="record"`
   answers "does learning from a player's other records help on this one" — the
   personalization claim, which is the actual product, and which must never be
   quoted as the first. The mode is stamped into every item so the two cannot
   be confused downstream.

WJD ships no audio: the transcriptions are aligned to commercial recordings you
must own. `write_audio_manifest` emits the list of recordings to locate, and
`load_audio_manifest` reads it back.

Database: https://jazzomat.hfm-weimar.de/  (cite Pfleiderer et al. 2017)
"""
from __future__ import annotations

import csv
import os
import re
import sqlite3
from dataclasses import dataclass, field

from .splits import Item, LeakageError, Split, assert_no_leakage

REQUIRED_TABLES = {"melody", "solo_info", "transcription_info",
                   "track_info", "record_info", "beats"}


class WJDError(RuntimeError):
    pass


# --------------------------------------------------------------------- model
@dataclass
class Solo:
    melid: int
    performer: str
    title: str
    instrument: str        # ts, as, ss, tp, tb, cl, bcl, bs, cor, p, g, vib...
    style: str
    key: str
    signature: str
    avgtempo: float
    tempoclass: str
    rhythmfeel: str
    chorus_count: int
    n_notes: int
    record_title: str
    record_artist: str
    release_date: str
    filename_track: str
    solostart_sec: float
    solotime: str
    status: str
    recordid: int

    @property
    def notes_per_sec(self) -> float:
        return round(self.n_notes / max(1e-6, self.duration_sec), 2)

    duration_sec: float = 0.0

    def label(self) -> str:
        return f"{self.performer} — {self.title} ({self.instrument})"


# ----------------------------------------------------------------- open / list
def connect(db_path: str) -> sqlite3.Connection:
    if not os.path.exists(db_path):
        raise WJDError(
            f"no database at {db_path}. Download wjazzd.db from "
            "https://jazzomat.hfm-weimar.de/download/download.html — this "
            "module never fetches it for you."
        )
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    have = {r["name"] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    missing = REQUIRED_TABLES - have
    if missing:
        raise WJDError(
            "this file is not a Weimar Jazz Database. Missing table(s): "
            + ", ".join(sorted(missing)) + ". Found: " + ", ".join(sorted(have))
        )
    return con


def list_solos(
    con: sqlite3.Connection,
    instruments: list[str] | None = None,
    performers: list[str] | None = None,
    styles: list[str] | None = None,
    min_notes: int = 0,
    min_notes_per_sec: float = 0.0,
    final_only: bool = True,
) -> list[Solo]:
    """Filter the catalogue. `min_notes_per_sec` is the useful knob for the
    hard-material question: a Coltrane sheets-of-sound chorus sits far above
    the density where published transcribers were measured."""
    rows = con.execute("""
        SELECT s.melid, s.performer, s.title, s.instrument, s.style, s.key,
               s.signature, s.avgtempo, s.tempoclass, s.rhythmfeel,
               s.chorus_count, s.recordid,
               r.recordtitle, r.artist AS record_artist, r.releasedate,
               t.filename_track,
               ti.solostart_sec, ti.solotime, ti.status,
               (SELECT COUNT(*)   FROM melody m WHERE m.melid = s.melid) AS n_notes,
               (SELECT MAX(m.onset + m.duration) FROM melody m
                 WHERE m.melid = s.melid) AS mel_end,
               (SELECT MIN(m.onset) FROM melody m WHERE m.melid = s.melid) AS mel_start
          FROM solo_info s
          LEFT JOIN transcription_info ti ON ti.melid   = s.melid
          LEFT JOIN track_info  t         ON t.trackid  = s.trackid
          LEFT JOIN record_info r         ON r.recordid = s.recordid
      ORDER BY s.performer, s.title
    """).fetchall()

    out: list[Solo] = []
    for r in rows:
        if final_only and r["status"] and r["status"].upper() != "FINAL":
            continue
        n = r["n_notes"] or 0
        if n < min_notes:
            continue
        dur = float((r["mel_end"] or 0) - (r["mel_start"] or 0))
        if min_notes_per_sec and dur > 0 and n / dur < min_notes_per_sec:
            continue
        s = Solo(
            melid=r["melid"], performer=r["performer"] or "unknown",
            title=r["title"] or "", instrument=(r["instrument"] or "").lower(),
            style=r["style"] or "", key=r["key"] or "",
            signature=r["signature"] or "", avgtempo=float(r["avgtempo"] or 0),
            tempoclass=r["tempoclass"] or "", rhythmfeel=r["rhythmfeel"] or "",
            chorus_count=int(r["chorus_count"] or 0), n_notes=n,
            record_title=r["recordtitle"] or "", record_artist=r["record_artist"] or "",
            release_date=str(r["releasedate"] or ""),
            filename_track=r["filename_track"] or "",
            solostart_sec=float(r["solostart_sec"] or 0.0),
            solotime=r["solotime"] or "", status=r["status"] or "",
            recordid=int(r["recordid"] or 0), duration_sec=dur,
        )
        if instruments and s.instrument not in {i.lower() for i in instruments}:
            continue
        if performers and s.performer not in set(performers):
            continue
        if styles and s.style.lower() not in {x.lower() for x in styles}:
            continue
        out.append(s)
    return out


# ----------------------------------------------------------------- references
def solo_notes(con, melid: int, frame: str = "track") -> list[tuple]:
    """Reference notes as (onset, offset, midi).

    frame="track"  → seconds from the start of the full recording (add solostart)
    frame="solo"   → seconds from the start of the solo excerpt (as stored)

    Pick the one that matches the audio you are about to transcribe. There is
    no safe default here, so the argument is required to be one of the two and
    is recorded in the item metadata.
    """
    if frame not in ("track", "solo"):
        raise ValueError("frame must be 'track' or 'solo'")
    off = 0.0
    if frame == "track":
        row = con.execute(
            "SELECT solostart_sec FROM transcription_info WHERE melid=?",
            (melid,)).fetchone()
        if row is None or row["solostart_sec"] is None:
            raise WJDError(
                f"melid {melid} has no solostart_sec, so it cannot be placed in "
                "full-track time. Use frame='solo' with a solo excerpt instead."
            )
        off = float(row["solostart_sec"])
    rows = con.execute(
        "SELECT onset, duration, pitch FROM melody WHERE melid=? ORDER BY onset",
        (melid,)).fetchall()
    if not rows:
        raise WJDError(f"melid {melid} has no notes")
    return [(float(r["onset"]) + off,
             float(r["onset"]) + off + float(r["duration"]),
             round(float(r["pitch"])))
            for r in rows]


def solo_tuning_reference(con, melid: int) -> list[dict]:
    """Per-note deviation from 12-TET in cents — WJD's own measurement.

    This is the ground truth `analyze_tuning` has never been checked against.
    `f0_mod` labels the note as vibrato / fall-off / bend / slide, which is
    exactly the material that makes a raw cent deviation misleading if you
    average over it blindly.
    """
    rows = con.execute("""SELECT onset, pitch, duration, f0_med_dev, f0_mod,
                                 f0_range, f0_freq_hz
                            FROM melody WHERE melid=? ORDER BY onset""",
                       (melid,)).fetchall()
    return [{"onset": float(r["onset"]), "midi": float(r["pitch"]),
             "duration": float(r["duration"]),
             "cents_off_12tet": (None if r["f0_med_dev"] is None
                                 else float(r["f0_med_dev"])),
             "modulation": r["f0_mod"] or "",
             "mod_range_cents": r["f0_range"], "mod_hz": r["f0_freq_hz"]}
            for r in rows]


# ---------------------------------------------------------------- chord labels
_ROOT = r"(?P<root>[A-G][b#]?)"
# Jazzomat writes the triad as '' | - | + | o | sus, then the seventh, then
# extensions, then an optional /bass. Mapped to mir_eval shorthand.
_QUALITY = [
    ("j7", "maj7"), ("maj7", "maj7"),
    ("-j7", "minmaj7"), ("-7", "min7"), ("-6", "min6"), ("-", "min"),
    ("m7b5", "hdim7"), ("%7", "hdim7"), ("%", "hdim7"),
    ("o7", "dim7"), ("o", "dim"),
    ("+7", "aug"), ("+j7", "aug"), ("+", "aug"),
    ("sus7", "sus4"), ("sus", "sus4"),
    ("7", "7"), ("6", "maj6"), ("", "maj"),
]
_EXT = re.compile(r"(9|11|13|b9|#9|#11|b13|b5|#5|alt)+$")


def wjd_chord_to_mireval(label: str) -> str | None:
    """Convert one WJD chord label to mir_eval shorthand. None if unrecognised.

    Deliberately returns None instead of guessing: a symbol quietly mapped to
    'maj' becomes a chord score that is wrong in the flattering direction.
    """
    if label is None:
        return None
    s = label.strip()
    if not s or s.upper() in ("NC", "N.C.", "N"):
        return "N"
    s = s.split("/")[0]                      # drop slash bass
    m = re.match(_ROOT, s)
    if not m:
        return None
    root, rest = m.group("root"), s[m.end():]
    rest = _EXT.sub("", rest)                # strip tensions, keep the core
    for token, shorthand in _QUALITY:
        if rest == token:
            return f"{root}:{shorthand}"
    return None


def solo_chords(con, melid: int, frame: str = "track") -> tuple[list, list, list]:
    """Beat-annotated chords collapsed into intervals.

    Returns (intervals, labels, unrecognised_symbols). The third element is not
    decoration: if it is non-empty, the chord score covers less of the solo
    than it appears to, and you need to extend the mapping before quoting a
    number.
    """
    off = 0.0
    if frame == "track":
        row = con.execute("SELECT solostart_sec FROM transcription_info WHERE melid=?",
                          (melid,)).fetchone()
        off = float(row["solostart_sec"]) if row and row["solostart_sec"] else 0.0
    rows = con.execute(
        "SELECT onset, chord FROM beats WHERE melid=? ORDER BY onset",
        (melid,)).fetchall()
    if not rows:
        raise WJDError(f"melid {melid} has no beat annotations")

    intervals, labels, unknown = [], [], []
    cur_label, cur_start = None, None
    for r in rows:
        raw = (r["chord"] or "").strip()
        if not raw:                       # blank = chord continues
            continue
        mapped = wjd_chord_to_mireval(raw)
        if mapped is None:
            unknown.append(raw)
            mapped = "N"                  # excluded from scoring, not guessed
        t = float(r["onset"]) + off
        if mapped != cur_label:
            if cur_label is not None:
                intervals.append([cur_start, t]); labels.append(cur_label)
            cur_label, cur_start = mapped, t
    last = float(rows[-1]["onset"]) + off
    if cur_label is not None and last > cur_start:
        intervals.append([cur_start, last]); labels.append(cur_label)
    return intervals, labels, sorted(set(unknown))


# ------------------------------------------------------------- audio manifest
MANIFEST_FIELDS = ["melid", "performer", "title", "instrument", "record",
                   "release", "solotime", "solostart_sec", "expected_filename",
                   "audio_path"]


def write_audio_manifest(solos: list[Solo], path: str, audio_root: str | None = None) -> int:
    """Emit the list of recordings to locate, one row per solo.

    If `audio_root` is given, every audio file under it is matched against the
    track filename WJD expects and the path is pre-filled where the match is
    unambiguous. Ambiguous and missing rows are left blank for you to fill —
    never guessed, because the wrong take of "Body and Soul" scores as a
    catastrophic transcription failure rather than as the mistake it is.
    """
    index: dict[str, list[str]] = {}
    if audio_root:
        for dirpath, _, files in os.walk(audio_root):
            for f in files:
                if os.path.splitext(f)[1].lower() in (".wav", ".flac", ".mp3", ".m4a", ".aif", ".aiff"):
                    index.setdefault(_norm(os.path.splitext(f)[0]), []).append(
                        os.path.join(dirpath, f))
    filled = 0
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for s in solos:
            guess = ""
            if index:
                key = _norm(f"{s.performer} {s.title}")
                cands = index.get(_norm(os.path.splitext(s.filename_track)[0]), [])
                if not cands:
                    cands = [p for k, v in index.items() if key and key in k for p in v]
                if len(cands) == 1:
                    guess = cands[0]; filled += 1
            w.writerow({
                "melid": s.melid, "performer": s.performer, "title": s.title,
                "instrument": s.instrument, "record": s.record_title,
                "release": s.release_date, "solotime": s.solotime,
                "solostart_sec": f"{s.solostart_sec:.3f}",
                "expected_filename": s.filename_track, "audio_path": guess,
            })
    return filled


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def load_audio_manifest(path: str) -> dict[int, str]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {int(r["melid"]): r["audio_path"].strip()
           for r in rows if r.get("audio_path", "").strip()}
    if not out:
        raise WJDError(
            f"{path} has no audio_path filled in for any solo. WJD ships no "
            "audio — point the manifest at recordings you own before running."
        )
    return out


# -------------------------------------------------------------------- items
def wjd_items(
    con,
    solos: list[Solo],
    audio: dict[int, str],
    db_path: str,
    split_by: str = "performer",
    frame: str = "track",
) -> list[Item]:
    """Turn solos into evaluable items.

    split_by="performer" — source_id is the player. Answers: do priors learned
        from other players transfer to a player never seen? This is the
        generalization claim, and the only one comparable to published numbers.
    split_by="record"    — source_id is the record. Answers: does learning from
        a player's other records help on this one? This is the personalization
        claim — the actual product — and the item metadata says so, so it can
        never be reported as the generalization claim by accident.
    """
    if split_by not in ("performer", "record"):
        raise ValueError("split_by must be 'performer' or 'record'")
    items: list[Item] = []
    missing = []
    for s in solos:
        path = audio.get(s.melid, "")
        if not path or not os.path.exists(path):
            missing.append(s.label()); continue
        source = (s.performer if split_by == "performer"
                  else f"{s.performer}|record-{s.recordid}")
        items.append(Item(
            item_id=f"wjd-{s.melid}",
            audio_path=path,
            ref_path=f"{db_path}#melid={s.melid}",
            source_id=source,
            kind="notes",
            meta={
                "suite": f"wjd/{split_by}",
                "claim": ("generalization to an unseen player" if split_by == "performer"
                          else "personalization within a player, across records"),
                "frame": frame,
                "performer": s.performer, "title": s.title,
                "instrument": s.instrument, "style": s.style,
                "tempo_bpm": s.avgtempo, "n_notes": s.n_notes,
                "notes_per_sec": s.notes_per_sec,
                "solo_start_sec": s.solostart_sec,
                "solo_duration_sec": round(s.duration_sec, 2),
            },
        ))
    if not items:
        raise WJDError(
            "no solo had a usable audio file. First "
            + str(min(3, len(missing))) + " missing: " + "; ".join(missing[:3])
        )
    return items


def make_loader(con, frame: str = "track"):
    """A load_ref function for shema.eval.run_notes, bound to this connection."""
    def load_ref(ref_path: str):
        melid = int(ref_path.rsplit("melid=", 1)[1])
        return solo_notes(con, melid, frame=frame)
    return load_ref


def density_report(solos: list[Solo]) -> list[dict]:
    """Rank the suite by note density — the axis every published transcriber
    degrades along, and the one your hard-material claim rests on."""
    return sorted(
        ({"performer": s.performer, "title": s.title, "instrument": s.instrument,
          "tempo_bpm": s.avgtempo, "n_notes": s.n_notes,
          "notes_per_sec": s.notes_per_sec} for s in solos),
        key=lambda d: -d["notes_per_sec"])
