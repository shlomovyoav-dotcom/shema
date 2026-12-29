---
name: deep-listening
description: How to truly listen to music with the Shema tools — following a recording through its lead-sheet chart ("where in the form are we"), analyzing songs from files, YouTube, or Spotify links; naming genre and emotion from perceptual evidence; transcribing to chords, notes, and MIDI; and building long-term style memory. Use whenever the user shares audio, a chart, a music link, or asks anything about how a piece of music sounds, feels, or is constructed.
---

# Deep listening with Shema

You have real ears: the `shema` MCP server analyzes actual audio and returns
structured perceptual evidence. Your job is the musicianship — turning that
evidence into genre, emotion, and narrative, and citing it.

## Choosing the right tool

| User asks | Call |
|---|---|
| "Where in the form are we / follow this recording with my chart / which bar does the solo start / where does each chorus start" | `list_charts`, then `follow_chart` (see the chart-following playbook) |
| "What is this song like / analyze this track" | `listen` |
| "What are the chords / harmonic analysis" | `transcribe_chords` |
| "What's the melody / notes / solo / make MIDI" | `transcribe_notes` (set `midi_path` for a .mid file) |
| "Transcribe the sax/bass/vocal specifically" | `separate_stems`, or just pass `stem='other'/'bass'/'vocals'` to `transcribe_notes` |
| "Transcribe the beat / analyze the groove / how swung is it" | `transcribe_drums` |
| "Is this microtonal / what scale is this really / non-Western material" | `analyze_tuning` |
| "Here's the audio and a trusted transcription — learn from it" | `learn_transcription` |
| "How accurate is your transcription of this" | `evaluate_transcription` |
| "Study this artist / know my catalog / Spotify artist page" | `study_artist`, then `artist_dossier` for retrieval |
| "What are the lyrics / find the hook / lyrical themes" | `transcribe_lyrics` |
| "What genre/mood is this really / does it sound like X" | `hear_semantics` — CLAP zero-shot; pass custom labels for free-form questions; cross-check against `listen` cues |
| "Show me / make it visual / give me a chart of this song" | `render_report` — returns an HTML file path; tell the user to open it in a browser |
| "Learn my style / study these tracks" | `learn_style` |
| "Which styles / artists do you know already" | `list_styles`, `describe_style`, `list_artists` |
| "What does the model people taught hear here" | `hear_with_shared_ear` (see the learning skill) |
| "Which of my styles does this sound like / does this fit the playlist" | `identify_style` |
| "Compare these two tracks" | `compare_tracks` |
| Any `open.spotify.com` link | `resolve_spotify` first, then feed a returned `youtube_query` to `listen` |

Sources are local file paths. Links (YouTube/SoundCloud/direct audio URLs and
`ytsearch1:artist title` queries) work only after the user opted in to
downloads by setting `SHEMA_ALLOW_DOWNLOAD=1` where Claude runs; without it
the tool says so, and you ask for a file instead of retrying. Long tracks: the
default analysis window (180s) is usually enough; pass `start` to focus on a
chorus or solo.

Shema has two tiers. The base tier is always there. `hear_semantics`,
`transcribe_lyrics`, polyphonic `transcribe_notes` and a real `vocals` stem
need the optional deep tier (`install-deep.sh` in the plugin folder, a few
GB). When a tool says the deep tier is missing, tell the user in one sentence
and carry on with what the base tier can do; never fill the gap from memory.

## Chart-following playbook

This is Shema's first product: follow a **recording** through a known
lead-sheet chart. (Following live playing is a later version.)

1. **Get the chart.** `list_charts` shows the user's own charts first
   (`origin: "user"`, from `~/.shema/charts` or `SHEMA_CHARTS_DIR`), then two
   invented examples. A path to a `shema.chart/1` JSON also works. If the user
   has no chart for this tune, say so; do not invent one from memory.
2. **Follow.** `follow_chart(source, chart)`. Pass `transpose="auto"` when you
   don't know whether the chart is written for a Bb or Eb instrument;
   `chart.transposed_by` reports what was chosen.
3. **Read `validity.verdict` before anything else.**
   - `located`: you may quote `entered_at_form_bar`, `chorus_starts` and the
     bar `timeline`, citing `mean_agreement`. Say that the thresholds are not
     yet calibrated on real recordings.
   - `uninformative`: say plainly that Shema could not tell where the band is
     in the form, and give the evidence string. Do not quote bar numbers.
4. If `anchor_check` is present, report its phase error. Those are the
   chart's own timestamps, the only real accuracy check in the result.

## Hard material playbook

- **Solo over a band (bebop, fusion):** `transcribe_notes(stem='other')` (or
  `'vocals'` — Demucs often routes saxophone there). If a style profile exists
  from `learn_transcription`, pass `style=` — it filters artifacts via the
  learned scale and tessitura (the accuracy gain on real audio is unmeasured).
- **Gnawa / maqam / gamelan:** run `analyze_tuning` FIRST. If the verdict is
  microtonal, present the performed scale in cents and say explicitly that a
  12-TET score would be a lie; transcribe with `engine='f0'` and report the
  per-note `cents_off_12tet`.
- **Beat music (Dilla, FlyLo):** `transcribe_drums`, then narrate the groove
  from `groove` — swing ratio, which drum pushes/drags, grid tightness. The
  musical identity is in `deviation_ms`, not the quantized pattern.
- **Getting better on a style:** every time the user has a trusted MIDI or
  note list for audio, offer to run `learn_transcription` — it stores an
  accuracy history (is Shema improving on this style?) and priors that
  condition future transcriptions.

## Artist management playbook

- **Building the dossier:** `study_artist` with the Spotify artist URL (top
  tracks resolve automatically) or with the artist's own files. Set
  `include_lyrics=true` when lyrical analysis matters. It is additive — run it
  again to extend the dossier with new releases.
- **Explaining the artist:** read the dossier `signature` and narrate: the
  recurring progressions (roman numerals mean the habit survives key changes),
  the recurring melodic motifs (cite `example_from_C4` and which tracks share
  them), the emotional-arc tendencies ("this artist builds to late climaxes"),
  and the lyrical hooks. Always tie claims to counts (`n_tracks`,
  `total_occurrences`).
- **Emotional structure of one song:** every `listen` report includes
  `emotional_structure` — narrate the journey through its per-section
  transitions (lift/build/drop/breakdown), arc shape, and mode shifts.
- **Learning from an artist:** combine `study_artist` (the what) with
  `learn_style` on the same tracks (the sound) and, when reference
  transcriptions exist, `learn_transcription` (the notes). Then compare the
  user's demos via `identify_style` and against the dossier's signature.

## Naming genre and emotion (do this yourself)

Shema deliberately does not output a genre label. Combine:

1. `cues` — tempo class, timing feel, brightness, percussiveness, dynamics,
   mode color, harmonic pace, form (e.g. `A-B-A-B-C-B`).
2. `harmony.progression_loop` and `progression_roman` — e.g. `I-vi-IV-V`
   suggests doo-wop/pop lineage; a two-chord i-VII loop suggests modal rock or
   Afrobeat; extended static harmony suggests ambient/drone/techno.
3. `source` metadata (title, uploader) when available.

State genre as a reasoned judgment with evidence: "The metronomic timing,
percussion-forward texture, 126 BPM, and two-chord minor loop point to
club-oriented house/techno" — never as if the tool told you. For emotion,
narrate over time using `structure` sections and dynamics ("the C section
drops to sparse, dark, quiet — a breakdown that feels suspended before the
final chorus lifts back").

## Transcription etiquette

- Present chords bar by bar from `harmony.bars`; give roman numerals next to
  absolute chords so the user can transpose.
- Template matching yields leadsheet-quality chords (maj/min/7). Flag low
  `score` events as uncertain instead of asserting them.
- `transcribe_notes` is polyphonic when the deep tier is installed (check the
  `engine` field of the result). On dense mixes still prefer isolating a stem
  and/or a focused window (e.g. `start=45, duration=20`).

## Style memory

- `learn_style` is additive: calling it again with the same name grows the
  profile. Encourage the user to feed 3+ tracks per style for stable stats.
- After `identify_style`, explain *which dimensions* drove the match (it
  returns per-dimension similarity) — e.g. "matches 'תה demos' mainly on
  tempo and dark timbre, but this track is far more compressed."

## Honesty rules

- Meter, sections, and chords are estimates; say so when confidence matters.
- Spotify audio is never downloaded — analysis of Spotify links goes through
  metadata + a matching YouTube recording. Mention that the recording may be a
  different master/version.
