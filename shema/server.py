"""Shema MCP server: gives Claude ears for music.

Run: python -m shema.server (stdio transport, for Claude Desktop / Claude Code /
Cursor and any other MCP client).
"""

from __future__ import annotations

import functools
import json

try:  # mcp SDK 1.x
    from mcp.server.fastmcp import FastMCP as _Server
    from mcp.server.fastmcp.exceptions import ToolError
except ImportError:  # mcp SDK 2.x renamed the high-level server
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError

mcp = _Server(
    "shema",
    instructions=(
        "First use: call shema_terms, show the terms in the user's language and "
        "ask if they agree; every other tool waits for agree_to_terms. After "
        "that Shema learns as people work: call learn_chords when they confirm "
        "or correct a chord, and save_manager_lesson when they react to a "
        "draft, without being asked to train. "
        "Shema lets you actually listen to music. Sources are local audio "
        "file paths. A YouTube/SoundCloud/direct-audio URL or a "
        "'ytsearch1:...' query works only after the user opted in to "
        "downloads (SHEMA_ALLOW_DOWNLOAD=1); otherwise ask for a file. "
        "Spotify links: call resolve_spotify first (audio is never "
        "downloaded from Spotify), then analyze the suggested youtube_query. "
        "hear_semantics, transcribe_lyrics, polyphonic notes and a real "
        "vocals stem need the optional deep tier; when a tool says it is "
        "missing, pass that on instead of guessing. "
        "Workflow: listen() for a full perceptual report; separate_stems + "
        "transcribe_notes (polyphonic, cent-precise, style-conditioned) and "
        "transcribe_chords for notation; transcribe_drums + groove for beat "
        "work; analyze_tuning for microtonal/non-Western material; learn_style "
        "+ identify_style for long-term style memory; learn_transcription to "
        "improve from trusted reference transcriptions (stores accuracy F1 "
        "history + style priors); study_artist on a Spotify artist page or "
        "source list to build a persistent catalog dossier (recurring "
        "progressions, melodic motifs, emotional arcs, lyrics hooks) for "
        "artist management or learning from an artist; transcribe_lyrics for "
        "words + hook structure. Chart following (\"where in the form are "
        "we?\", \"which bar is the solo at\"): list_charts, then follow_chart "
        "with the recording and its chart (transpose='auto' when the chart's "
        "instrument transposition is unknown). Read validity.verdict before "
        "anything else: only 'located' lets you quote bar numbers or chorus "
        "starts; 'uninformative' means say you cannot tell where the band is. "
        "For hard material (a sax solo over a band, a "
        "dense beat) separate stems first, then transcribe the relevant stem. "
        "Reason about genre and emotion yourself from returned cues, citing "
        "them as evidence."
    ),
)


_FREE = {"shema_terms", "agree_to_terms", "take_back_everything"}
_add_tool = mcp.tool


_DEEP = ("That is part of the deep tier, which is not installed: run install-deep.sh in Shema's plugin "
         "folder (the README says how), then restart Claude.")


def _tool_after_terms(*args, **kwargs):
    """``mcp.tool`` whose tool first checks that the user agreed to the terms, and whose errors keep their words.

    The MCP SDK (2.x) passes on the text of a ``ToolError`` only: anything else reaches Claude as a bare
    "Error executing tool". Shema's errors say what to do next (give a file, call resolve_spotify, install the
    deep tier), so each one is handed over as a ``ToolError``. The Python function stays as it is.
    """
    def add(fn):
        free = fn.__name__ in _FREE

        @functools.wraps(fn)
        def checked(*a, **k):
            try:
                if not free:
                    _terms.require()
                return fn(*a, **k)
            except ToolError:
                raise
            except ModuleNotFoundError as e:
                raise ToolError(f"{fn.__name__} needs the package {e.name!r}. {_DEEP}") from None
            except Exception as e:  # noqa: BLE001 - the message is the point
                known = isinstance(e, (_Refused, ValueError, RuntimeError, FileNotFoundError))
                text = str(e) or type(e).__name__
                raise ToolError(text if known else f"{type(e).__name__}: {text}") from None

        _add_tool(*args, **kwargs)(checked)
        return fn
    return add


mcp.tool = _tool_after_terms

from .shared import terms as _terms  # noqa: E402
from .shared.store import Refused as _Refused  # noqa: E402
from .shared.tools import register as _register_shared  # noqa: E402

_register_shared(mcp, ToolError)


def _json(data: dict | list) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


@mcp.tool()
def listen(
    source: str,
    start: float = 0.0,
    duration: float | None = 180.0,
    include_semantics: bool = False,
) -> str:
    """Listen to a track and return a full perceptual report: tempo, beat
    stability, meter, key and modulations, loudness and dynamics, timbre and
    brightness, stereo width, section structure (A/B/C form), chord events with
    bar grouping, the main progression loop (also as roman numerals), and a
    human-readable cue vector for genre/emotion reasoning.

    source: file path, YouTube/audio URL, or 'ytsearch1:artist title' query.
    start/duration: analyze a window (seconds). duration=None analyzes all.
    include_semantics: also run CLAP neural tagging (slower; deep tier).
    """
    from .analysis import analyze

    return _json(
        analyze(source, start=start, duration=duration, include_semantics=include_semantics)
    )


@mcp.tool()
def hear_semantics(
    source: str,
    labels: list[str] | None = None,
    start: float = 0.0,
    duration: float | None = 120.0,
) -> str:
    """Neural semantic hearing (CLAP): zero-shot scores for genre, mood,
    instrumentation and production aesthetics — plus any custom labels you
    pass ("late-night driving music", "sounds like a Blue Note record").
    Use to ground genre/emotion claims in a learned audio-text space, and
    cross-check against listen()'s DSP cues. Deep tier (downloads ~0.6GB model
    on first use)."""
    from .semantics import hear

    return _json(hear(source, labels=labels, start=start, duration=duration))


@mcp.tool()
def list_charts() -> str:
    """List the lead-sheet charts (shema.chart/1) that follow_chart can use:
    the user's own charts (SHEMA_CHARTS_DIR, ~/.shema/charts) first, then two
    invented examples that ship with Shema (`origin` says which). A chart is
    the user's map of the tune, not ground truth about a recording."""
    from .charts import list_charts as _list

    return _json(_list())


@mcp.tool()
def follow_chart(
    source: str,
    chart: str,
    start: float = 0.0,
    duration: float | None = None,
    transpose: int | str | None = None,
) -> str:
    """Track position inside a KNOWN chart through a recording — the bandmate
    question ("where in the form are we?") instead of open chord recognition.
    `chart` is an id from list_charts or a path to a shema.chart/1 JSON.
    Returns a bar timeline with per-beat harmonic agreement, where each chorus
    starts, and which form bar the audio entered at. `transpose`: semitones
    that move the chart to the recording's key (default: the chart's
    transpose_to_concert), or "auto" to scan all twelve.

    Read `validity.verdict` first. "located": the timeline can be quoted.
    "uninformative": the form position was not established — say so and do
    not quote bar numbers or chorus starts. Thresholds are not yet calibrated
    on real recordings."""
    if isinstance(transpose, str):
        t = transpose.strip().lower()
        if t == "auto":
            transpose = "auto"
        else:
            try:
                transpose = int(t)
            except ValueError:
                # ToolError reaches Claude with its message; a bare exception
                # arrives as a generic "Error executing tool".
                raise ToolError(
                    f"transpose must be an integer number of semitones or 'auto', got {transpose!r}"
                ) from None
    from .follow import follow_chart as _follow

    return _json(
        _follow(source, chart, start=start, duration=duration, transpose=transpose)
    )


@mcp.tool()
def transcribe_chords(
    source: str, start: float = 0.0, duration: float | None = 180.0
) -> str:
    """Transcribe the chord progression: beat-aligned chord events with
    timestamps and confidence, grouped into bars, plus the dominant loop and
    roman-numeral analysis relative to the detected key."""
    from .analysis import analyze

    report = analyze(source, start=start, duration=duration, include_structure=False)
    harmony = report.get("harmony", {})
    validity = report.get("validity", {})
    return _json(
        {
            "unverified": validity.get("unverified", ["key", "meter", "modulations", "roman numerals"]),
            "validity_summary": validity.get("summary"),
            "source": report["source"],
            "tempo_bpm": report["rhythm"]["tempo_bpm"],
            "meter_estimate": report["rhythm"]["meter_estimate"],
            "key": harmony.get("name"),
            "key_confidence": harmony.get("confidence"),
            "progression_loop": harmony.get("progression_loop", []),
            "progression_roman": harmony.get("progression_roman", []),
            "bars": harmony.get("bars", []),
            "chord_events": harmony.get("chord_events", []),
        }
    )


@mcp.tool()
def transcribe_notes(
    source: str,
    start: float = 0.0,
    duration: float | None = 60.0,
    stem: str | None = None,
    engine: str = "auto",
    style: str | None = None,
    midi_path: str | None = None,
) -> str:
    """Transcribe notes at solo-transcription level. Handles fast dense lines
    (bebop solos) via a polyphonic neural engine (Basic Pitch) and reports each
    note's deviation from 12-TET in cents plus a full tuning-system analysis
    (detects microtonal scales — Gnawa, maqam — instead of forcing 12-TET).

    stem: isolate first — 'vocals', 'bass', 'other' (melodic instruments),
    'drums', or None for the full mix. For a sax solo over a band use 'other'
    or 'vocals'. engine: 'auto' | 'polyphonic' | 'f0' (monophonic, cent-exact) | 'yourmt3' (optional multi-instrument, separate GPL-3.0 process, ~1x realtime on CPU).
    style: apply learned priors (scale snapping + range) from that style.
    Set midi_path to export a .mid file."""
    from .melody import transcribe_notes as _transcribe

    return _json(
        _transcribe(source, start=start, duration=duration, stem=stem,
                    engine=engine, style=style, midi_path=midi_path)
    )


@mcp.tool()
def separate_stems(source: str) -> str:
    """Separate a track into vocals / drums / bass / other stems (Demucs when
    installed, HPSS fallback otherwise). Returns file paths usable as sources
    for every other tool — e.g. transcribe just the bass line, or analyze the
    drums in isolation. Results are cached."""
    from .stems import separate

    return _json(separate(source))


@mcp.tool()
def transcribe_drums(source: str, start: float = 0.0, duration: float | None = 60.0) -> str:
    """Transcribe the drum performance: every hit classified (kick/snare/hat)
    with velocity, bar/beat/16th grid position, and micro-timing deviation in
    ms. Includes groove analysis — swing ratio, per-class push/drag feel, grid
    tightness (from machine-quantized to Dilla-esque drunk) — and a step-grid
    pattern view. Runs on the drums stem automatically when separation is
    available."""
    from . import audio_io
    from .drums import transcribe_drums as _drums
    from .stems import demucs_available, stem_source

    actual = stem_source(source, "drums") if demucs_available() else source
    y, sr, meta = audio_io.load_audio(actual, start=start, duration=duration)
    report = _drums(y, sr)
    report["source"] = meta
    report["analyzed_stem"] = "drums" if actual != source else "mix (no separation available)"
    return _json(report)


@mcp.tool()
def analyze_tuning(
    source: str, start: float = 0.0, duration: float | None = 120.0, stem: str | None = None
) -> str:
    """Analyze the tuning system and performed scale: cent-precision pitch
    histogram, scale degrees with deviations from 12-TET, and a verdict
    (equal temperament / expressive inflections / microtonal). Essential for
    non-Western material (Gnawa, maqam, gamelan) and for detecting bends and
    blue notes in jazz/blues."""
    from . import audio_io
    from .pitch import detect_scale, track_f0
    from .stems import stem_source

    actual = stem_source(source, stem)
    y, sr, meta = audio_io.load_audio(actual, start=start, duration=duration)
    tracked = track_f0(y, sr)
    result = detect_scale(tracked["f0_hz"])
    result["pitch_engine"] = tracked["engine"]
    result["source"] = meta
    return _json(result)


@mcp.tool()
def learn_transcription(
    source: str,
    reference_path: str,
    style_name: str,
    start: float = 0.0,
    duration: float | None = None,
    stem: str | None = None,
) -> str:
    """Learn from an existing trusted transcription: give the audio plus a
    reference (.mid/.midi or .json note list). Shema transcribes the audio,
    scores itself against the reference (note-level precision/recall/F1),
    stores the accuracy history, and extracts style priors (scale, tessitura,
    interval/duration vocabulary) that can condition later
    transcribe_notes(style=...) calls for that style (gain on real audio
    is unmeasured)."""
    from .ground_truth import learn_from_transcription

    return _json(
        learn_from_transcription(source, reference_path, style_name,
                                 start=start, duration=duration, stem=stem)
    )


@mcp.tool()
def evaluate_transcription(source: str, reference_path: str,
                           start: float = 0.0, duration: float | None = None,
                           stem: str | None = None) -> str:
    """Score Shema's transcription of a source against a reference
    transcription (.mid or .json) without storing anything: note-level
    precision, recall, and F1 (50ms onset / 50 cent pitch tolerance)."""
    from .ground_truth import evaluate, load_reference
    from .melody import transcribe_notes as _transcribe

    reference = load_reference(reference_path)
    est = _transcribe(source, start=start, duration=duration, stem=stem)
    return _json({
        "scores": evaluate(est["notes"], reference),
        "engine": est["engine"],
        "n_estimated": est["n_notes"],
    })


@mcp.tool()
def learn_style(
    style_name: str,
    sources: list[str],
    notes: str = "",
    duration_per_track: float | None = 120.0,
) -> str:
    """Listen to several tracks and merge them into a persistent style profile
    (tempo, timbre, dynamics, harmony statistics + chord vocabulary). Calling
    again with the same style_name adds tracks to the existing profile, so the
    library grows across sessions."""
    from .styles import learn_style as _learn

    return _json(_learn(style_name, sources, notes=notes, duration_per_track=duration_per_track))


@mcp.tool()
def identify_style(source: str, duration: float | None = 120.0) -> str:
    """Compare a track against every learned style profile and rank matches
    with per-dimension similarity (tempo, brightness, dynamics, harmonic pace,
    timbre, mode). Use after learn_style has populated the library."""
    from .styles import identify_style as _identify

    return _json(_identify(source, duration=duration))


@mcp.tool()
def list_styles() -> str:
    """List all learned style profiles (name, track count, notes)."""
    from .styles import list_styles as _list

    return _json(_list())


@mcp.tool()
def describe_style(style_name: str) -> str:
    """Return a learned style profile in full: aggregate statistics, common
    chords, and the per-track vectors and cues it was built from."""
    from .styles import get_style

    return _json(get_style(style_name))


@mcp.tool()
def compare_tracks(
    source_a: str, source_b: str, duration: float | None = 120.0
) -> str:
    """Analyze two tracks and return their reports side by side plus a compact
    numeric diff (tempo, key, brightness, dynamics, harmonic pace, form)."""
    from .analysis import analyze

    a = analyze(source_a, duration=duration)
    b = analyze(source_b, duration=duration)

    def row(section: str, field: str):
        return {
            "a": a.get(section, {}).get(field),
            "b": b.get(section, {}).get(field),
        }

    diff = {
        "tempo_bpm": row("rhythm", "tempo_bpm"),
        "key": {"a": a["harmony"].get("name"), "b": b["harmony"].get("name")},
        "brightness_hz": row("timbre", "spectral_centroid_hz"),
        "percussive_ratio": row("timbre", "percussive_ratio"),
        "dynamic_range_db": row("dynamics", "dynamic_range_db"),
        "harmonic_pace": row("harmony", "harmonic_rhythm_changes_per_sec"),
        "form": {
            "a": a.get("cues", {}).get("form"),
            "b": b.get("cues", {}).get("form"),
        },
    }
    unverified = sorted(set(a.get("validity", {}).get("unverified", []))
                        | set(b.get("validity", {}).get("unverified", [])))
    return _json({
        "unverified": unverified,
        "note": ("rows for unverified fields (key) compare two estimates no "
                 "guard has checked; do not present a key difference as fact"),
        "diff": diff, "track_a": a, "track_b": b,
    })


@mcp.tool()
def study_artist(
    artist: str,
    sources: list[str] | None = None,
    max_tracks: int = 5,
    duration_per_track: float | None = 120.0,
    include_lyrics: bool = False,
) -> str:
    """Listen through an artist's catalog and build a persistent dossier for
    artist-management or learning-from-the-artist purposes. Pass a Spotify
    artist/album/playlist URL (top tracks are resolved and matched to YouTube
    recordings) or explicit sources (local files / URLs). For each track:
    tempo, key, chord loop (roman numerals), form, cues, and the emotional
    structure (section-by-section energy arc). The dossier's 'signature'
    aggregates the catalog: recurring progressions, recurring melodic motifs
    (transposition-invariant), tempo/key/mode habits, emotional-arc
    tendencies, and (with include_lyrics) hooks and frequent words. Calling
    again adds new tracks; already-studied titles are skipped."""
    from .artists import study_artist as _study

    return _json(
        _study(artist, sources=sources, max_tracks=max_tracks,
               duration_per_track=duration_per_track, include_lyrics=include_lyrics)
    )


@mcp.tool()
def artist_dossier(name: str) -> str:
    """Return a previously built artist dossier in full: per-track reports
    (tempo, key, progressions, emotional structure, lyrics summary) plus the
    aggregated signature (recurring progressions, melodic motifs, habits)."""
    from .artists import get_artist

    return _json(get_artist(name))


@mcp.tool()
def list_artists() -> str:
    """List all artist dossiers built so far (name, tracks studied, updated)."""
    from .artists import list_artists as _list

    return _json(_list())


@mcp.tool()
def transcribe_lyrics(
    source: str, language: str | None = None, duration: float | None = None
) -> str:
    """Transcribe the lyrics (faster-whisper on the isolated vocals stem when
    available) with timestamps, plus structure mining: repeated lines flagged
    as hook/chorus candidates, repetition ratio, and words-per-minute. Use for
    lyrical-theme analysis and songwriting structure questions."""
    from .lyrics import transcribe_lyrics as _lyrics

    return _json(_lyrics(source, language=language, duration=duration))


@mcp.tool()
def render_report(
    source: str,
    output_path: str | None = None,
    start: float = 0.0,
    duration: float | None = 180.0,
    include_melody: bool = True,
) -> str:
    """Render an interactive, playable listening report as one self-contained
    HTML file (plus the shema.listen/1 payload JSON next to it). Click the
    hero to seek, click a chord bar to seek AND hear the chord voiced through
    Web Audio, attach your own audio with 'load audio', switch soothe/pro
    design in the header. Confidence is drawn (low-confidence bars hatch in
    coral) and the footer reads 'unmeasured' until an eval has been stamped.
    Tell the user to open the HTML file in a browser."""
    from .report import render_report as _render

    return _json(
        _render(source, output_path=output_path, start=start,
                duration=duration, include_melody=include_melody)
    )


@mcp.tool()
def resolve_spotify(url: str) -> str:
    """Resolve a Spotify track/album/playlist/artist URL to metadata (titles,
    artists) without downloading any audio, and return ready-made
    'ytsearch1:...' queries to analyze matching recordings via the other tools."""
    from .audio_io import resolve_spotify as _resolve

    return _json(_resolve(url))


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
