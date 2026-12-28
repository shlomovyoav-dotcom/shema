"""Lead-sheet charts (shema.chart/1): parse, expand, transpose.

A chart is the trusted map of a tune's harmony — bar-by-bar chords, form
length, and (when the transcription gives them) time anchors. Charts are what
`shema.follow` tracks position against: chart *following* is a much stronger
game than open chord recognition, because the answer space collapses from
"any of 84 chords" to "where in a known form are we".

Where charts come from, searched in this order:

1. every folder in ``SHEMA_CHARTS_DIR`` (``os.pathsep``-separated);
2. the user's own folder, ``~/.shema/charts`` (override with ``SHEMA_HOME``);
3. the bundled examples in ``shema/corpus/charts/`` — invented changes written
   for Shema's tests and demo, not taken from any recording or publication.

Charts read from other people's published transcriptions do not ship with the
plugin (owner decision, 28 Oct 2026). A chart is the user's own data, kept in
their own folder.
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

CHARTS_DIR = Path(__file__).resolve().parent / "corpus" / "charts"


def chart_dirs() -> list[tuple[str, Path]]:
    """Folders searched for charts, most specific first, as (origin, path)."""
    dirs: list[tuple[str, Path]] = []
    for part in os.environ.get("SHEMA_CHARTS_DIR", "").split(os.pathsep):
        if part.strip():
            dirs.append(("user", Path(part).expanduser()))
    home = Path(os.environ.get("SHEMA_HOME", "~/.shema")).expanduser()
    dirs.append(("user", home / "charts"))
    dirs.append(("bundled example", CHARTS_DIR))
    return dirs

_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Interval sets by normalized quality. A symbol must match one of these keys
# exactly (after _QUALITY_ALIASES); anything else is refused, not guessed.
# Extensions follow the rule already used by 7b9/m7b9: the written chord plus
# the one tone its name adds, nothing implied (C13 is C7 + A, no D or F; Cm11
# is Cm7 + F, no D). Stacked alterations (C7b9#11, C13b9) are still refused.
_QUALITY_PCS: dict[str, tuple[int, ...]] = {
    "maj9": (0, 2, 4, 7, 11),
    "m9": (0, 2, 3, 7, 10),
    "m11": (0, 3, 5, 7, 10),
    "9": (0, 2, 4, 7, 10),
    "7#9": (0, 3, 4, 7, 10),
    "7#11": (0, 4, 6, 7, 10),
    "7b5": (0, 4, 6, 10),
    "13": (0, 4, 7, 9, 10),
    "add9": (0, 2, 4, 7),
    "69": (0, 2, 4, 7, 9),
    "maj7": (0, 4, 7, 11),
    "mmaj7": (0, 3, 7, 11),
    "m7b5": (0, 3, 6, 10),
    "m7b9": (0, 1, 3, 7, 10),
    "m7": (0, 3, 7, 10),
    "m6": (0, 3, 7, 9),
    "m": (0, 3, 7),
    "7sus4": (0, 5, 7, 10),
    "7b9": (0, 1, 4, 7, 10),
    "7#5": (0, 4, 8, 10),
    "7": (0, 4, 7, 10),
    "aug": (0, 4, 8),
    "dim7": (0, 3, 6, 9),
    "dim": (0, 3, 6),
    "sus4": (0, 5, 7),
    "6": (0, 4, 7, 9),
    "": (0, 4, 7),
}

# Other spellings of the same qualities, after the maj/min/- normalization.
# Each alias names exactly the tones of its target; no tone is dropped.
_QUALITY_ALIASES: dict[str, str] = {
    "M7": "maj7",
    "+": "aug", "(#5)": "aug",
    "+7": "7#5", "7+": "7#5", "aug7": "7#5", "7(#5)": "7#5",
    "mmaj7": "mmaj7", "m(maj7)": "mmaj7", "mM7": "mmaj7",
    "M9": "maj9",
    "7(#9)": "7#9", "7(#11)": "7#11", "7(b5)": "7b5",
    "(add9)": "add9", "6/9": "69",
}

_ROOT_RE = re.compile(r"^([A-G])([#b]?)")


def parse_symbol(symbol: str) -> dict:
    """Parse a chord symbol ("Am7b5", "Eb7sus4", "Ab/C") into root/quality/pcs.

    Returns {"root": pitch class, "quality": str, "pcs": [pitch classes],
    "bass": pc or None}. Raises ValueError on symbols it cannot read — a chart
    with an unreadable symbol should fail loudly, not be guessed at.
    """
    sym = symbol.strip()
    if sym.upper() in ("N.C.", "NC"):
        return {"root": None, "quality": "N.C.", "pcs": [], "bass": None}

    # "6/9" is a quality, not a slash chord; read it before splitting on "/".
    sym = sym.replace("6/9", "69")
    bass = None
    if "/" in sym:
        sym, bass_str = sym.split("/", 1)
        m = _ROOT_RE.match(bass_str.strip())
        if not m or m.end() != len(bass_str.strip()):
            # "C/Eb7" or "C/Ex": the part after "/" must be one note, nothing
            # more, or the trailing text would be silently dropped.
            raise ValueError(f"unreadable bass note in {symbol!r}")
        bass = (_PC[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]) % 12

    m = _ROOT_RE.match(sym)
    if not m:
        raise ValueError(f"unreadable chord symbol {symbol!r}")
    root = (_PC[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]) % 12
    rest = sym[m.end():]

    # Normalize spellings: maj7/MAJ7/M7 → maj7; min/- → m.
    q = rest.replace("MAJ", "maj").replace("Maj", "maj")
    q = q.replace("min", "m").replace("-", "m")
    q = _QUALITY_ALIASES.get(q, q)
    if q not in _QUALITY_PCS:
        raise ValueError(f"unknown chord quality {rest!r} in {symbol!r}")

    pcs = sorted({(root + iv) % 12 for iv in _QUALITY_PCS[q]}
                 | ({bass} if bass is not None else set()))
    return {"root": root, "quality": q, "pcs": pcs, "bass": bass}


def transpose_symbol_pcs(parsed: dict, semitones: int) -> dict:
    if parsed["root"] is None:
        return parsed
    return {
        "root": (parsed["root"] + semitones) % 12,
        "quality": parsed["quality"],
        "pcs": sorted((p + semitones) % 12 for p in parsed["pcs"]),
        "bass": None if parsed["bass"] is None else (parsed["bass"] + semitones) % 12,
    }


def _chart_files() -> dict[str, tuple[str, Path]]:
    """id -> (origin, path). An id found in an earlier folder wins."""
    found: dict[str, tuple[str, Path]] = {}
    for origin, folder in chart_dirs():
        if not folder.is_dir():
            continue
        for f in sorted(list(folder.glob("*.json")) + list(folder.glob("*.chart"))):
            found.setdefault(f.stem, (origin, f))
    return found


# ------------------------------------------------------------ text charts
# A chart a musician can type. One "| ... |" bar per cell, chords split evenly
# across the bar unless written "Cm7:3". "%" repeats the previous bar.
#
#   title: Daiida
#   meter: 4/4
#   transpose: 0          # semitones from written to concert (optional)
#   tempo: 132            # hint only (optional)
#   pickup: 0             # bars before form bar 1 (optional)
#   chorus 2 @ 1:04.5     # optional timed anchors: when chorus 2 starts
#   | Cm7 | F7 | Bbmaj7 Ebmaj7 | Am7b5 D7b9 |
#   | Gm7 | % | ... |
#
# Meter changes: start a bar with "[5/4]" (or "[6/8]") and that meter holds
# until the next change, as in notation. Beats are counted in the header
# meter's unit with the note value kept constant, so in a 4/4 chart "[6/8]"
# is a 3-beat bar and "[5/4]" a 5-beat bar; a meter that does not divide into
# whole beats of that unit (7/8 in a 4/4 chart) is refused. Write the header
# in the smallest unit the tune needs ("meter: 8/8") when in doubt.

_TIME_RE = re.compile(r"^(?:(\d+):)?(\d+(?:\.\d+)?)$")


def _seconds(text: str) -> float:
    m = _TIME_RE.match(text.strip())
    if not m:
        raise ValueError(f"unreadable time {text!r} (use 64.5 or 1:04.5)")
    return float(m.group(1) or 0) * 60 + float(m.group(2))


def _split_beats(n: int, beats: int) -> list[int]:
    if n > beats:
        raise ValueError(f"{n} chords do not fit in {beats} beats")
    base, extra = divmod(beats, n)
    return [base + (1 if i < extra else 0) for i in range(n)]


def parse_text_chart(text: str, chart_id: str = "chart") -> dict:
    """Read the typed chart format above into a shema.chart/1 dict."""
    head: dict[str, str] = {}
    anchor_specs: list[tuple[str, int, float]] = []
    cells: list[str] = []
    for raw in text.splitlines():
        # "# comment" needs a space after '#', so F#m7 and C#7 survive.
        line = re.sub(r"(?:^|\s)#(?:\s.*)?$", "", raw).strip()
        if not line:
            continue
        if "|" in line:
            cells.extend(c.strip() for c in line.split("|") if c.strip())
            continue
        m = re.match(r"^(chorus|bar)\s+(\d+)\s*@\s*(\S+)$", line, re.I)
        if m:
            anchor_specs.append((m.group(1).lower(), int(m.group(2)), _seconds(m.group(3))))
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            head[k.strip().lower()] = v.strip()
            continue
        raise ValueError(f"{chart_id}: cannot read line {raw!r}")

    num, _, den = head.get("meter", "4/4").partition("/")
    base_beats, base_den = int(num), int(den or 4)
    beats = base_beats
    bar_meter = [base_beats, base_den]
    bars: list[dict] = []
    prev: list[dict] | None = None
    for i, cell in enumerate(cells, start=1):
        mm = re.match(r"^\[(\d+)/(\d+)\]\s*", cell)
        if mm:
            n_, d_ = int(mm.group(1)), int(mm.group(2))
            if n_ < 1 or d_ < 1 or (n_ * base_den) % d_:
                raise ValueError(
                    f"{chart_id} bar {i}: [{n_}/{d_}] is not a whole number of "
                    f"1/{base_den} beats; write the header meter in a smaller unit")
            beats = n_ * base_den // d_
            bar_meter = [n_, d_]
            cell = cell[mm.end():].strip() or "%"
        if cell == "%":
            if prev is None:
                raise ValueError(f"{chart_id}: bar 1 cannot be '%'")
            if sum(c["beats"] for c in prev) == beats:
                chords = [dict(c) for c in prev]
            else:  # same harmony, held for this bar's (different) length
                chords = [{"symbol": prev[-1]["symbol"], "beats": beats}]
        else:
            toks = cell.split()
            explicit = [t.rsplit(":", 1) if ":" in t else (t, None) for t in toks]
            if all(b is not None for _, b in explicit):
                lens = [int(b) for _, b in explicit]
                if any(n < 1 for n in lens):
                    raise ValueError(f"{chart_id} bar {i}: every chord needs at least 1 beat")
            elif any(b is not None for _, b in explicit):
                raise ValueError(f"{chart_id} bar {i}: give beats for every chord or none")
            else:
                lens = _split_beats(len(toks), beats)
            chords = []
            for (sym, _), n in zip(explicit, lens):
                parse_symbol(sym)  # fail loudly on an unreadable symbol
                chords.append({"symbol": sym, "beats": n})
            if sum(lens) != beats:
                raise ValueError(f"{chart_id} bar {i}: chords cover {sum(lens)} beats, meter has {beats}")
        bar = {"bar": i, "chords": chords}
        if beats != base_beats or bar_meter != [base_beats, base_den]:
            bar["beats"] = beats
            bar["meter"] = list(bar_meter)
        bars.append(bar)
        prev = chords
    if not bars:
        raise ValueError(f"{chart_id}: no bars found (write them as | Cm7 | F7 |)")

    pickup = int(head.get("pickup", 0) or 0)
    anchors = []
    for kind, n, t in anchor_specs:
        bar = pickup + 1 + len(bars) * (n - 1) if kind == "chorus" else n
        anchors.append({"bar": bar, "chorus": n if kind == "chorus" else None,
                        "label": f"{kind} {n}", "time_sec": t})
    transpose = head.get("transpose")
    tempo = head.get("tempo")
    return {
        "schema": "shema.chart/1",
        "title": head.get("title", chart_id),
        "composer": head.get("composer"),
        "performer": head.get("performer"),
        "transcriber": head.get("transcriber"),
        "provenance": head.get("provenance", "typed chart (shema text format)"),
        "written_for": head.get("written_for"),
        "transpose_to_concert": int(transpose) if transpose not in (None, "") else None,
        "meter": [base_beats, base_den],
        "tempo_bpm": float(tempo) if tempo not in (None, "") else None,
        "form_bars": len(bars),
        "pickup_bars": pickup,
        "anchors": anchors,
        "bars": bars,
    }


def _read_chart_file(path: Path) -> dict:
    if path.suffix.lower() in (".chart", ".txt"):
        return parse_text_chart(path.read_text(encoding="utf-8"), path.stem)
    return json.loads(path.read_text(encoding="utf-8"))


def list_charts() -> list[dict]:
    out = []
    for cid, (origin, f) in sorted(_chart_files().items()):
        try:
            c = _read_chart_file(f)
        except (OSError, ValueError):
            continue
        if c.get("schema") != "shema.chart/1":
            continue
        out.append({
            "id": cid,
            "origin": origin,
            "title": c.get("title"),
            "performer": c.get("performer"),
            "album": c.get("album"),
            "form_bars": c.get("form_bars"),
            "written_key": c.get("written_key"),
            "tempo_bpm": c.get("tempo_bpm"),
            "transcriber": c.get("transcriber"),
        })
    return out


def load_chart(chart: str) -> dict:
    """Load a chart by id (searched in chart_dirs()) or by file path."""
    path = Path(chart).expanduser()
    if not path.exists():
        hit = _chart_files().get(chart)
        path = hit[1] if hit else path
    if not path.exists():
        known = ", ".join(c["id"] for c in list_charts()) or "none"
        where = ", ".join(str(p) for _, p in chart_dirs())
        raise FileNotFoundError(
            f"no chart {chart!r}. Known charts: {known}. Folders searched: {where}"
        )
    data = _read_chart_file(path)
    if data.get("schema") != "shema.chart/1":
        raise ValueError(f"{path} is not a shema.chart/1 file")
    if len(data["bars"]) != data["form_bars"]:
        raise ValueError(
            f"{path}: form_bars={data['form_bars']} but {len(data['bars'])} bars listed"
        )
    return data


def shuffled_bars(chart: dict, seed: int = 0) -> dict:
    """Same bars, wrong order: a control that keeps key and chord vocabulary.

    Used by ``follow.follow_chart`` as an in-product control and by
    ``eval.follow_real`` as an eval control. A chart whose bars are all the
    same comes back unchanged in content, so it cannot beat itself.

    The order must differ in chord CONTENT, not only in bar index (2026-12-01):
    swapping two identical bars is a different index order but the same chart,
    and a control equal to the chart can never be beaten by it.
    """
    bars = [dict(b) for b in chart["bars"]]
    content = [repr(b.get("chords")) for b in bars]
    order = list(range(len(bars)))
    rng = random.Random(seed)
    for _ in range(1000):
        rng.shuffle(order)
        if [content[j] for j in order] != content:
            break
    out = dict(chart)
    out["title"] = f"{chart.get('title')} (bars shuffled, control)"
    out["anchors"] = []
    out["bars"] = [dict(bars[j], bar=i + 1) for i, j in enumerate(order)]
    return out


def distinct_shuffles(chart: dict, n: int, max_seed: int = 200) -> list[dict]:
    """Up to ``n`` shuffled-bar controls that differ from the chart AND from
    each other in chord content order (2026-12-04).

    Seeds are tried in order 0, 1, 2 ...; a seed whose order repeats the chart
    or an earlier control is skipped. Fewer than ``n`` come back when the chart
    has fewer other orders (a 3-bar Fm7 Fm7 Bb7 has two); none when every bar
    is the same. The caller must report ``len(result)``, not ``n``.
    """
    content = [repr(b.get("chords")) for b in chart["bars"]]
    seen = {tuple(content)}
    out: list[dict] = []
    for seed in range(max_seed):
        if len(out) >= n:
            break
        c = shuffled_bars(chart, seed=seed)
        key = tuple(repr(b.get("chords")) for b in c["bars"])
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def bar_beats(chart: dict, bar: dict) -> int:
    """Beats in one bar: its own meter change if it has one, else the chart's."""
    return int(bar.get("beats") or chart["meter"][0])


def form_beats(chart: dict) -> int:
    """Beats in one chorus of the form (mixed meters summed bar by bar)."""
    return sum(bar_beats(chart, b) for b in chart["bars"])


def beat_grid(chart: dict, transpose: int = 0) -> list[dict]:
    """Expand one chorus of the form into a per-beat chord grid.

    Returns one entry per beat of the form: {"form_bar", "beat_in_bar",
    "symbol", "pcs", "bass_pc"} (bass_pc is None for N.C.). Chords shorter than the bar occupy their stated beats.
    """
    grid: list[dict] = []
    for bar in chart["bars"]:
        if any(int(ch["beats"]) < 1 for ch in bar["chords"]):
            # A 0 or negative chord would let the bar sum match while the
            # grid runs past the bar line (Cm7:5 F7:-1 in 4/4).
            raise ValueError(f"bar {bar['bar']}: every chord needs at least 1 beat")
        stated = sum(ch["beats"] for ch in bar["chords"])
        expected = bar_beats(chart, bar)
        if stated != expected:
            raise ValueError(
                f"bar {bar['bar']}: chords cover {stated} beats, meter has {expected}"
            )
        beat = 0
        for ch in bar["chords"]:
            parsed = transpose_symbol_pcs(parse_symbol(ch["symbol"]), transpose)
            for _ in range(ch["beats"]):
                grid.append({
                    "form_bar": bar["bar"],
                    "beat_in_bar": beat,
                    "symbol": ch["symbol"],
                    "pcs": parsed["pcs"],
                    # Lowest note the chart implies: slash bass, else root.
                    "bass_pc": (parsed["bass"] if parsed["bass"] is not None
                                else parsed["root"]),
                })
                beat += 1
    return grid
