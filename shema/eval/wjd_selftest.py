"""WJD adapter self-test — runs with no database and no audio, in under a second.

It builds a small SQLite file with the documented WJazzD schema, wires it
through the real adapter and the real harness, and checks the things that
silently produce wrong numbers rather than errors.

Run:  python -m shema.eval.wjd_selftest
"""
from __future__ import annotations

import os
import sqlite3
import tempfile

from .harness import run_notes
from .metrics import score_notes
from .splits import LeakageError, source_disjoint_split
from .wjd import (Solo, WJDError, connect, density_report, list_solos,
                  make_loader, solo_chords, solo_notes, solo_tuning_reference,
                  wjd_chord_to_mireval, wjd_items, write_audio_manifest)

OK, FAIL = "  ok  ", " FAIL "
passed = True


def check(name, cond, detail=""):
    global passed
    passed = passed and bool(cond)
    print(f"[{OK if cond else FAIL}] {name}" + (f"  — {detail}" if detail else ""))
    return bool(cond)


SCHEMA = """
CREATE TABLE melody (eventid INTEGER PRIMARY KEY, melid INTEGER, onset REAL,
  pitch REAL, duration REAL, bar INTEGER, beat INTEGER, beatdur REAL,
  loud_med REAL, f0_mod TEXT, f0_range REAL, f0_freq_hz REAL, f0_med_dev REAL);
CREATE TABLE solo_info (melid INTEGER, trackid INTEGER, compid INTEGER,
  recordid INTEGER, performer TEXT, title TEXT, titleaddon TEXT,
  solopart INTEGER, instrument TEXT, style TEXT, avgtempo FLOAT,
  tempoclass TEXT, rhythmfeel TEXT, key TEXT, signature TEXT,
  chord_changes TEXT, chorus_count INTEGER);
CREATE TABLE transcription_info (melid INTEGER, trackid INTEGER,
  filename_sv TEXT, filename_solo TEXT, solotime TEXT, solostart_sec FLOAT,
  status TEXT);
CREATE TABLE track_info (trackid INTEGER PRIMARY KEY, compid INTEGER,
  recordid INTEGER, filename_track TEXT, lineup TEXT, mbzid TEXT,
  trackno INTEGER, recordingdate TEXT);
CREATE TABLE record_info (recordid INTEGER PRIMARY KEY, artist TEXT,
  recordtitle TEXT, label TEXT, recordbib TEXT, mbzid TEXT, releasedate TEXT);
CREATE TABLE beats (beatid INTEGER PRIMARY KEY, melid INTEGER, onset REAL,
  bar INTEGER, beat INTEGER, signature TEXT, chord TEXT, form TEXT,
  bass_pitch INTEGER, chorus_id INTEGER);
CREATE TABLE composition_info (compid INTEGER PRIMARY KEY, title TEXT,
  composer TEXT, form TEXT, template TEXT, tonalitytype TEXT, genre TEXT);
"""

# performer, title, instrument, recordid, solostart, density(notes/sec), chords
FIXTURE = [
    ("John Coltrane",  "Giant Steps",  "ts", 1, 61.5,  9.0, ["B", "D7", "G", "Bb7", "Eb"]),
    ("John Coltrane",  "Countdown",    "ts", 1, 18.0, 10.5, ["Eb-7", "F#7", "B", "D7"]),
    ("John Coltrane",  "Impressions",  "ts", 2, 96.2, 11.8, ["D-7", "Eb-7"]),
    ("Sonny Rollins",  "St. Thomas",   "ts", 3, 44.0,  4.5, ["C", "G7", "C", "F"]),
    ("Sonny Rollins",  "Blue Seven",   "ts", 3, 71.0,  3.8, ["Bb7", "Eb7", "Bb7"]),
    ("Lee Konitz",     "Marshmallow",  "as", 4, 12.0,  6.2, ["Cj7", "A-7", "D-7", "G7"]),
    ("Lee Konitz",     "Wow",          "as", 5, 30.0,  5.1, ["F", "D7", "G-7", "C7"]),
    ("Ben Webster",    "My Ideal",     "ts", 6, 22.5,  2.1, ["Eb", "C-7", "F-7", "Bb7"]),
]


def build_db(path: str) -> None:
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    eid = 1
    for melid, (perf, title, inst, recid, start, dens, chords) in enumerate(FIXTURE, 1):
        con.execute("""INSERT OR IGNORE INTO record_info (recordid, artist,
                       recordtitle, label, releasedate) VALUES (?,?,?,?,?)""",
                    (recid, perf, f"record {recid}", "Test", "1960"))
        con.execute("""INSERT INTO track_info (trackid, recordid, filename_track)
                       VALUES (?,?,?)""",
                    (melid, recid, f"{perf.replace(' ','')}_{title.replace(' ','')}.wav"))
        con.execute("""INSERT INTO solo_info (melid, trackid, recordid, performer,
                       title, instrument, style, avgtempo, tempoclass, rhythmfeel,
                       key, signature, chorus_count)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (melid, melid, recid, perf, title, inst, "Hardbop",
                     240.0, "UP", "SWING", "B-maj", "4/4", 3))
        con.execute("""INSERT INTO transcription_info (melid, trackid, solotime,
                       solostart_sec, status) VALUES (?,?,?,?,?)""",
                    (melid, melid, "01:01-02:01", start, "FINAL"))
        # 20 seconds of solo at the stated density, onsets relative to the cut
        n = int(dens * 20)
        step = 20.0 / n
        for i in range(n):
            con.execute("""INSERT INTO melody (eventid, melid, onset, pitch,
                           duration, bar, beat, f0_mod, f0_med_dev)
                           VALUES (?,?,?,?,?,?,?,?,?)""",
                        (eid, melid, round(i * step, 4),
                         60 + (i * 5) % 19, round(step * 0.8, 4),
                         1 + i // 8, 1 + i % 4,
                         "bend" if i % 17 == 0 else "",
                         -31.0 if i % 17 == 0 else 3.5))
            eid += 1
        for b, ch in enumerate(chords):
            con.execute("""INSERT INTO beats (melid, onset, bar, beat, chord,
                           chorus_id) VALUES (?,?,?,?,?,?)""",
                        (melid, round(b * 4.0, 3), b + 1, 1, ch, 1))
        con.execute("""INSERT INTO beats (melid, onset, bar, beat, chord, chorus_id)
                       VALUES (?,?,?,?,?,?)""",
                    (melid, len(chords) * 4.0, len(chords) + 1, 1, chords[0], 2))
    con.commit()
    con.close()


def main() -> int:
    print("\nshema.eval.wjd self-test\n" + "-" * 62)
    tmp = tempfile.mkdtemp(prefix="wjd-selftest-")
    db_path = os.path.join(tmp, "wjazzd.db")
    build_db(db_path)

    # 1 ── it refuses to read something that is not WJD ---------------------
    bogus = os.path.join(tmp, "not_wjd.db")
    sqlite3.connect(bogus).executescript("CREATE TABLE songs (id INTEGER);")
    try:
        connect(bogus)
        check("a non-WJD sqlite file must be rejected", False)
    except WJDError as e:
        check("a non-WJD sqlite file is rejected by name", "Missing table" in str(e))

    con = connect(db_path)

    # 2 ── catalogue and filters -------------------------------------------
    solos = list_solos(con)
    check("all FINAL solos are listed", len(solos) == len(FIXTURE),
          f"{len(solos)} solos, {len({s.performer for s in solos})} performers")

    dense = list_solos(con, instruments=["ts"], min_notes_per_sec=9.0)
    check("density filter isolates the hard material",
          {s.title for s in dense} == {"Giant Steps", "Countdown", "Impressions"},
          ", ".join(sorted(s.title for s in dense)))

    top = density_report(solos)[0]
    check("density report ranks the densest solo first",
          top["title"] == "Impressions",
          f"{top['performer']} — {top['title']} at {top['notes_per_sec']} notes/sec")

    # 3 ── the onset-offset trap -------------------------------------------
    solo_frame = solo_notes(con, 1, frame="solo")
    track_frame = solo_notes(con, 1, frame="track")
    delta = track_frame[0][0] - solo_frame[0][0]
    check("track frame adds solostart_sec, solo frame does not",
          abs(delta - 61.5) < 1e-6 and abs(solo_frame[0][0]) < 1e-6,
          f"offset {delta:.1f}s")

    wrong = score_notes(track_frame, solo_frame)
    check("mixing the two frames scores 0.0, so the trap cannot pass silently",
          wrong.onset_f1 == 0.0, f"F1={wrong.onset_f1:.2f} across a 61.5s shift")

    try:
        solo_notes(con, 1, frame="absolute")
        check("an unknown frame must be rejected", False)
    except ValueError:
        check("an unknown frame is rejected", True)

    # 4 ── chords: mapped, or reported, never guessed -----------------------
    pairs = [("C", "C:maj"), ("D7", "D:7"), ("Eb-7", "Eb:min7"), ("Cj7", "C:maj7"),
             ("F#o7", "F#:dim7"), ("B%7", "B:hdim7"), ("Gsus", "G:sus4"),
             ("C-j7", "C:minmaj7"), ("A7b9", "A:7"), ("D-7/G", "D:min7"),
             ("NC", "N")]
    bad = [(a, wjd_chord_to_mireval(a)) for a, b in pairs if wjd_chord_to_mireval(a) != b]
    check("WJD chord symbols map to mir_eval shorthand", not bad, str(bad[:3]))
    check("an unrecognised symbol returns None rather than a guess",
          wjd_chord_to_mireval("Cquux9") is None)

    iv, labels, unknown = solo_chords(con, 1, frame="track")
    check("beat chords collapse into intervals in track time",
          len(iv) >= 4 and abs(iv[0][0] - 61.5) < 1e-6 and not unknown,
          f"{len(iv)} chord spans, first at {iv[0][0]:.1f}s, {len(unknown)} unmapped")

    # 5 ── tuning ground truth ---------------------------------------------
    tun = solo_tuning_reference(con, 1)
    bends = [t for t in tun if t["modulation"] == "bend"]
    check("per-note cent deviation and modulation labels come through",
          bends and abs(bends[0]["cents_off_12tet"] + 31.0) < 1e-6,
          f"{len(bends)} bent notes, first at {bends[0]['cents_off_12tet']:.0f}¢")

    # 6 ── the split trap ---------------------------------------------------
    audio = {}
    for s in solos:
        p = os.path.join(tmp, f"{s.melid}.wav")
        open(p, "wb").write(b"RIFF")
        audio[s.melid] = p

    by_perf = wjd_items(con, solos, audio, db_path, split_by="performer")
    sp = source_disjoint_split(by_perf, fit_fraction=0.5, seed=1)
    overlap = {i.source_id for i in sp.fit} & {i.source_id for i in sp.test}
    check("performer split holds players apart", not overlap,
          f"fit {sorted({i.source_id for i in sp.fit})} / "
          f"test {sorted({i.source_id for i in sp.test})}")

    by_rec = wjd_items(con, solos, audio, db_path, split_by="record")
    claims = {i.meta["claim"] for i in by_rec}
    check("record split labels itself as the personalization claim",
          claims == {"personalization within a player, across records"})

    coltrane_only = [i for i in by_perf if i.meta["performer"] == "John Coltrane"]
    try:
        source_disjoint_split(coltrane_only)
        check("one performer alone must not yield a split", False)
    except LeakageError:
        check("one performer alone raises instead of scoring itself", True,
              "you cannot hold out Coltrane from Coltrane")

    # 7 ── manifest ---------------------------------------------------------
    man = os.path.join(tmp, "audio.csv")
    filled = write_audio_manifest(solos, man)
    header = open(man).readline().strip()
    check("manifest lists every recording to locate, unguessed",
          filled == 0 and header.endswith("audio_path")
          and len(open(man).readlines()) == len(solos) + 1,
          f"{len(solos)} rows, 0 auto-filled without an audio root")

    # 8 ── end to end through the real harness ------------------------------
    load_ref = make_loader(con, frame="track")

    def fake_transcribe(audio_path, priors):
        """Stands in for shema.transcribe_notes: drops notes, and drops fewer
        when priors are present. Only the plumbing is under test here."""
        melid = int(os.path.basename(audio_path).split(".")[0])
        ref = solo_notes(con, melid, frame="track")
        keep = 0.94 if priors else 0.70
        return [n for i, n in enumerate(ref) if (i * 997) % 100 < keep * 100]

    res = run_notes(items=by_perf, transcribe=fake_transcribe, load_ref=load_ref,
                    fit_priors=lambda items: {"scale": [0, 2, 4], "n": len(items)},
                    fit_fraction=0.5, seed=1, out_dir=os.path.join(tmp, "out"))
    eff = res["prior_effect"]
    check("harness runs the suite and reports a paired, interval-backed delta",
          res["n_test_tracks"] > 0 and eff["supported"],
          f"{res['n_test_tracks']} held-out solos, F1 "
          f"{eff['before']['mean']} → {eff['after']['mean']}, "
          f"ci {eff['delta_ci95']}")
    check("the eval report names which claim it measured",
          res["suite"] == "wjd/performer", res["suite"])

    print("-" * 62)
    print(("all checks passed" if passed else "SOME CHECKS FAILED") + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
