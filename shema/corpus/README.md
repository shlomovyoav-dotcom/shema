# Corpus — where an idiom's training material legitimately comes from

## charts/

Machine-readable lead sheets (`shema.chart/1`). The two bundled charts are
**invented** for Shema's tests and demo; they are not taken from any recording,
transcription or publication (2026-10-31 decision: no charts from other people's
transcriptions in the shipped plugin):

- `example_abac_bb.json` — invented 32-bar ABAC form, written for Bb tenor
  (`transpose_to_concert: -2`), with anchors that only exercise `anchor_check`.
- `example_f_minor_24.json` — invented 24-bar form, no anchor times; the
  wrong-chart control. Bar 18 is flagged `"uncertain": true` only to exercise
  that schema field.

These are what `shema.follow.follow_chart` tracks position against, and the
note-level scaffolding for idiom fitting once matching audio/MIDI exists.

```bash
python -c "from shema.corpus import print_sources; print_sources()"
```

| source | what | licence |
|---|---|---|
| **music21** | ~3,200 public-domain scores: 433 Bach, 1,318 Palestrina, Beethoven, Mozart, Haydn, Schumann, Chopin, plus ~1,100 folk tunes | PD works, ships with the package |
| **ASAP** | MusicXML scores aligned to MAESTRO piano recordings, 16 composers — including Brahms op. 118 no. 2 | CC BY-NC-SA 4.0 |
| **WJD** | 456 jazz solos transcribed by hand, aligned to the records, with beat/chord/form — 20 Coltrane | free for research |
| **MAESTRO** | 200 h of piano, audio and MIDI aligned to ~3 ms | CC BY-NC-SA 4.0 |
| **GuitarSet** | guitar audio with per-string note annotations, six players | CC BY 4.0 |
| **yours** | transcriptions you made — MusicXML, MIDI, or shema JSON | yours |

Not on this list: published songbooks and transcription collections of living
artists. They are sold by the people who made them. And strategically, a corpus
anyone can buy is not a moat — the last row is.

## Measured, on real scores

72 MusicXML scores from ASAP, fitted with `shema.priors.fit_idiom`:

```
Bach          lives on 5, 1, 2, 6, 3; 35% of motion stepwise; register 68 ± 9
Schubert      lives on 5, 1, 2, 4, 3; 23% stepwise;           register 68 ± 11
Debussy       lives on 5, 1, 4, b7, 2; 5.32 notes/beat;        register 70 ± 14
Ravel         lives on 5, 1, b3, 2, 4; 5.84 notes/beat;        register 68 ± 15
Scriabin      lives on 1, b3, b6, 4, 5;                        register 68 ± 15
Liszt         lives on 5, 1, b6, 2, 4;                         register 72 ± 18
```

Bach the most stepwise and the most tightly registered; Ravel and Debussy the
densest; Scriabin's b3 and b6 and Liszt's b6 showing up without being asked
for; Liszt with the widest hands on the instrument. None of that was put in by
hand — it is what `fit_idiom` found.

## One honest limitation

Melody is taken from a piano score by skyline — the highest sounding note at
each onset. On monophonic material (a sax solo, a sung line) that is exact. On
piano it jumps between voices, which inflates large leaps: the `±14` entries in
the profiles above are the interval model's clipping edge absorbing those
jumps, not a real habit. Classical piano therefore gives a weaker idiom than a
single-line instrument does. For fitting an idiom that will condition a
transcriber, prefer monophonic sources: WJD solos, your own single-line
transcriptions.

---

## Reading engraved scores without OCR

`sibelius_pdf.py` reads vector PDFs exported from Sibelius — which is most
professional charts, including anything you engrave yourself. Those PDFs are
not pictures:

- chord symbols are **text** in a chord font (`OpusChordsSans`), with positions
- noteheads are **glyphs** in a music font (`Norfolk`), with exact positions
- staff lines are **vector rules** — five evenly spaced, giving the reference
  frame that turns a notehead's y into a pitch

So the page reads as geometry, with none of optical music recognition's error
rate. The Sibelius chord encoding is decoded in `CHORD_GLYPHS`
(`¨`=flat, `©`=sharp, `^`=major-seventh triangle, `Ø`=half-diminished, `š`=sus).

`harmonic_profile()` returns aggregate statistics only — chord-family shares,
root-motion distribution, slash-chord and alteration rates. It does not return
the charts. The score stays in the book.

**Measured on 187 lead sheets** (12,626 chord symbols, 4% unreadable glyphs):

| root motion | share |
|---|---|
| stepwise — up or down a tone or semitone | **43.3%** |
| up a 4th / down a 5th | 13.2% |

| | |
|---|---|
| minor + major-7th colour | 55.5% |
| dominant | 17.7% |
| half-diminished | 1.0% |
| slash chords / pedals | 13.7% |

A caution that applies to every number above: a share is not a finding until it
has a baseline. 13.2% descending fifths is only interesting next to the same
statistic computed over standard repertoire — which WJD's `solo_info.
chord_changes` field supplies for 456 recorded solos, and which
`shema/eval/wjd.py` already opens. Run that before quoting any of this.

The comparison that needs no external baseline is the composer against himself:
per-album profiles show slash chords and pedals rising from 8.9% across
1996–2005 to 21.4% across 2012–2023, while stepwise motion stays flat at ~42%.
That is the artist dossier working on real material.

## From chords to the notes themselves

`read_pdf_notes()` recovers pitch from the noteheads. No OCR: a notehead's
baseline y, measured against the five staff rules, *is* its pitch.

The fonts predate SMuFL, so the codepoints were identified from the geometry
itself — the only evidence that cannot be wrong about the font it came from:

| glyph | identified as | evidence |
|---|---|---|
| `0x153` | notehead | 298 on a test page, every baseline landing on a half-space step (median residual 0.014) |
| `0x23` | sharp | 30/30 sat immediately left of a notehead at exactly the same height |
| `0x62` | flat | 55/55, the same |
| `0x26` | G clef | anchored at staff-step 2.00 — the G line |

**Measured: 39,775 noteheads across 188 charts.**

### It checks itself

There is no external ground truth for this book, so the extraction is validated
against the book's own internal consistency: every melody note sits under a
chord symbol, and if pitches were read a step or an octave off, agreement
between melody and harmony would collapse.

**78.8% of extracted notes are a chord tone or common tension of the chord
printed above them** (median 78.3%, worst chart 55.4%). Chance for a
seven-note set is about 58%, so the extraction is clearly working — but 79% is
not 95%, and the gap is part genuine passing tones and part extraction error
that has not been separated yet. Treat the pitch stream as good enough for
statistics and not yet good enough to print as a transcription.

### What is still missing

- **Durations.** They live in beams and flags, which is a separate problem.
  `notes_per_beat` in a score-derived idiom is therefore meaningless and should
  be ignored — the `1.00` it reports is an artefact of indexing notes, not a
  measurement.
- **Per-chart key.** Currently taken as the most frequent chord root, which is
  a rough proxy. The key signature is already parsed in `read_notes` and should
  be used instead before the degree profile is trusted.

Until both are fixed, use this reader for the harmonic profile, which is exact,
and treat the melodic profile as provisional.

## Durations and key — attempted, not solved

Both are in `sibelius_pdf.py` (`read_rhythm`, `bar_sum_check`, `read_key`,
`resolve_tonic`) and both are labelled here as not working, because they do not
yet pass their own check.

**The check.** A bar has to add up to its time signature. That is ground truth
the score supplies about itself, so the share of bars that sum is a real
accuracy figure with nothing external needed.

**The result: 20.7% of bars sum to four beats.** Testing each chart against its
*own* most common bar sum instead — which removes the meter as a variable —
gives 29.3%. So the failure is the durations, not the assumed meter.

One real fix was found along the way and is in the code. A stem attaches at the
*side* of a notehead: down-stems on the left, up-stems on the right, one
notehead width across. Searching a symmetric window around the notehead origin
found only the down-stems, so a third of all notes looked stemless and were
read as whole notes. Matching both attachment points dropped whole notes from
33.7% to 11.7% and left a plausible distribution (41% eighths, 43% quarters) —
but it did not move the bar arithmetic, which means the remaining causes are
elsewhere:

- **Rests are not read at all.** A melody bar with rests can never sum from its
  noteheads alone. This is almost certainly the largest single cause and the
  next thing to fix.
- **Half notes are never detected** — 0% in the distribution, which cannot be
  right. The open-notehead codepoint has not been identified yet; only the
  black notehead (`0x153`) is known.
- **Ties are not handled**, so a note held across a barline is counted twice.

`read_key` is in the same state: 28 of 54 charts report no key signature at
all, two report impossible counts of ten and eleven flats, and the signature
agrees with the chord roots on only 30% of charts. It is picking up accidentals
that are not part of the signature.

**So: use the harmonic profile, which is exact. Use the pitch stream for
statistics. Do not use durations or key yet.**
