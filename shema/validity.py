"""Guards that say when a measurement does NOT mean what it looks like.

Every one of these exists because the corresponding mistake was actually made
while analysing real material, caught only by luck, and would have been
reported as a finding.

The repo rule is "never report a number without the split that produced it"
(AGENTS.md 1). This module is the listening equivalent: **never report a
measurement without the control that makes it interpretable.** A percussive
ratio of 1.8% sounds like "nothing is being struck" until you measure the same
thing elsewhere in the same track and find it reads 0.1-3.2% everywhere.

Four failure modes, four guards:

``control_baseline``   An absolute reading is meaningless without the
                       distribution of that same metric on that same material.
``octave_doubling``    When a part plays a note and its octave, the "2nd
                       harmonic" in the spectrum is the other NOTE. Partial
                       ratio analysis is invalid, and it is also the most
                       common interval mis-hearing (an octave read as a 3rd).
``envelope_validity``  Attack and decay only mean something on isolated or
                       monophonic material. On a mix they measure the overlap
                       of unrelated sources: measured 271 ms then 3531 ms for
                       the same bass note, both meaningless.
``grid_search``        Before quantising anything, find the grid the material
                       is ALREADY on. A line 98% within 40 ms of eighth-note
                       triplets reads as only 62% against sixteenths;
                       quantising it to sixteenths destroys the part.

Nothing here decides for the caller. Each returns a verdict plus the evidence
behind it, so an uninformative measurement can be reported as uninformative.
"""

from __future__ import annotations

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# --------------------------------------------------------------------------
# 1. Control baselines
# --------------------------------------------------------------------------

def percussive_ratio(y: np.ndarray, sr: int, margin: float = 4.0) -> float:
    """Share of energy in the percussive component, 0-1.

    Deliberately paired with ``control_baseline``: the absolute value of this
    metric depends so strongly on ``margin`` and on the material that it says
    almost nothing on its own.
    """
    import librosa

    if np.sqrt(np.mean(y ** 2)) < 1e-5:
        return float("nan")
    harm, perc = librosa.effects.hpss(y, margin=margin)
    ep, eh = float(np.sum(perc ** 2)), float(np.sum(harm ** 2))
    return ep / (ep + eh + 1e-20)


def onset_rate(y: np.ndarray, sr: int) -> float:
    """Onsets per second."""
    import librosa

    if np.sqrt(np.mean(y ** 2)) < 1e-5:
        return float("nan")
    on = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    return len(on) / (len(y) / sr + 1e-9)


def spectral_flatness(y: np.ndarray, sr: int) -> float:
    import librosa

    if np.sqrt(np.mean(y ** 2)) < 1e-5:
        return float("nan")
    return float(np.mean(librosa.feature.spectral_flatness(y=y)))


METRICS = {
    "percussive_ratio": percussive_ratio,
    "onset_rate": onset_rate,
    "spectral_flatness": spectral_flatness,
}


def control_baseline(
    path_or_y,
    sr: int | None = None,
    metric: str = "percussive_ratio",
    at: float | None = None,
    window: float = 8.0,
    n_probes: int = 7,
    duration: float | None = None,
) -> dict:
    """Measure `metric` at `at`, and at `n_probes` points across the material.

    Returns the local reading *and* the baseline it has to beat to mean
    anything. ``verdict`` is:

      ``informative``    local reading sits outside the baseline spread
      ``uninformative``  local reading is ordinary for this material — the
                         number carries no information and must not be
                         reported as a finding
      ``undetermined``   too few usable probes to judge

    The case this was written for: percussive ratio 1.8% at the point of
    interest looked like "no struck instrument", but probes across the track
    returned 0.1%-3.2%, i.e. the method reads low on everything here.
    """
    import librosa

    fn = METRICS.get(metric)
    if fn is None:
        raise ValueError(f"unknown metric {metric!r}; have {sorted(METRICS)}")

    if isinstance(path_or_y, (str, bytes)):
        total = float(librosa.get_duration(path=path_or_y))
        if duration:
            total = min(total, duration)

        def grab(t: float):
            y, _sr = librosa.load(path_or_y, sr=sr or 44100, mono=True,
                                  offset=t, duration=window)
            return y, _sr
    else:
        y_all = np.asarray(path_or_y)
        sr = int(sr or 44100)
        total = len(y_all) / sr

        def grab(t: float):
            a = int(t * sr)
            return y_all[a:a + int(window * sr)], sr

    probe_times = list(np.linspace(0.0, max(total - window, 0.0), n_probes))
    baseline = []
    for t in probe_times:
        yy, ss = grab(float(t))
        if len(yy) < int(0.5 * (sr or 44100)):
            continue
        v = fn(yy, ss)
        if np.isfinite(v):
            baseline.append((round(float(t), 2), float(v)))

    out: dict = {
        "metric": metric,
        "window_sec": window,
        "baseline": [{"at_sec": t, "value": round(v, 5)} for t, v in baseline],
    }
    if not baseline:
        return {**out, "verdict": "undetermined",
                "reason": "no probe window had usable signal"}

    vals = np.array([v for _, v in baseline])
    lo, hi = float(vals.min()), float(vals.max())
    med = float(np.median(vals))
    out["baseline_median"] = round(med, 5)
    out["baseline_range"] = [round(lo, 5), round(hi, 5)]

    if at is None:
        return {**out, "verdict": "undetermined",
                "reason": "no point of interest given; baseline only"}

    yy, ss = grab(float(at))
    local = fn(yy, ss) if len(yy) else float("nan")
    out["at_sec"] = at
    out["value"] = round(float(local), 5) if np.isfinite(local) else None
    if not np.isfinite(local):
        return {**out, "verdict": "undetermined", "reason": "no signal at that point"}

    spread = hi - lo
    pct = float((vals < local).mean())
    out["percentile_within_baseline"] = round(pct, 3)
    if spread <= 0 or lo <= local <= hi:
        out["verdict"] = "uninformative"
        out["reason"] = (
            f"{metric}={local:.3f} sits inside the range this material returns "
            f"anyway ({lo:.3f}-{hi:.3f}); the reading carries no information"
        )
    else:
        out["verdict"] = "informative"
        direction = "above" if local > hi else "below"
        out["reason"] = (
            f"{metric}={local:.3f} is {direction} everything measured elsewhere "
            f"({lo:.3f}-{hi:.3f})"
        )
    return out


# --------------------------------------------------------------------------
# 2. Octave doubling
# --------------------------------------------------------------------------

def octave_doubling(pitches_hz, tolerance_cents: float = 45.0) -> dict:
    """Detect a pitch sounding together with its own octave.

    Two consequences, both of which have bitten:

    * **Timbre**: the peak at 2x the fundamental is then a separate NOTE, not
      the second harmonic. Any partial-ratio reasoning over that spectrum is
      invalid, and will happily report a "clean harmonic series".
    * **Interval**: an octave ostinato is easy to mis-hear as a smaller
      interval. A low line alternating A#1/A#2 was transcribed by ear as
      C#-A#, a minor third. Writing the third instead of the octave changes
      the harmony from hollow to consonant.
    """
    hz, dropped = _clean_hz(pitches_hz)
    if len(hz) < 2:
        if dropped:
            # Guards default to refusing (AGENTS.md rule 9): a pitch we could
            # not read may be the octave we are looking for.
            return {"octave_doubled": None, "pairs": [], "dropped": dropped,
                    "partial_analysis_valid": False,
                    "reason": (f"{dropped} pitch(es) were not a positive finite "
                               "frequency; fewer than two usable pitches left, "
                               "so octave doubling cannot be ruled out")}
        return {"octave_doubled": False, "pairs": [],
                "partial_analysis_valid": True, "reason": "fewer than two pitches"}

    pairs = []
    for i in range(len(hz)):
        for j in range(i + 1, len(hz)):
            lo, hi = sorted((hz[i], hz[j]))
            cents = 1200.0 * np.log2(hi / lo)
            k = round(cents / 1200.0)
            if k >= 1 and abs(cents - 1200.0 * k) <= tolerance_cents:
                pairs.append({
                    "low_hz": round(lo, 2), "high_hz": round(hi, 2),
                    "octaves_apart": int(k),
                    "error_cents": round(float(cents - 1200.0 * k), 1),
                    "low_note": hz_to_note(lo), "high_note": hz_to_note(hi),
                })

    doubled = bool(pairs)
    return {
        "octave_doubled": doubled,
        "pairs": pairs,
        "dropped": dropped,
        "partial_analysis_valid": not doubled,
        "reason": (
            "a pitch sounds with its own octave, so the 2x peak is that note, "
            "not a harmonic — do not infer timbre from partial ratios here"
            if doubled else "no octave doubling found"
        ),
    }


def _positive_hz(f) -> float | None:
    """A frequency as float, or None if it is not a positive finite number."""
    try:
        v = float(f)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) and v > 0 else None


def _clean_hz(pitches_hz) -> tuple[list[float], int]:
    """Keep the positive finite frequencies; count the rest as dropped.

    0 Hz / None is how pitch trackers write "unvoiced" and is not counted;
    NaN, infinity, negatives and non-numbers are counted, because they mean
    the reading failed, not that nothing sounded.
    """
    hz, dropped = [], 0
    for p in pitches_hz:
        v = _positive_hz(p)
        if v is not None:
            hz.append(v)
        elif p is None or (isinstance(p, (int, float)) and p == 0):
            continue
        else:
            dropped += 1
    return hz, dropped


def hz_to_note(f: float) -> str:
    f = _positive_hz(f)
    if f is None:
        return "?"
    m = int(round(69 + 12 * np.log2(float(f) / 440.0)))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def interval_report(f_low: float, f_high: float) -> dict:
    """Name an interval, keeping the octave and the interval class separate.

    Reporting only the interval class turns an octave into a unison and a
    minor tenth into a minor third. Both numbers go in the report.
    """
    a, b = _positive_hz(f_low), _positive_hz(f_high)
    if a is None or b is None:
        # 0 Hz against A4 used to come back as a "unison"; NaN crashed.
        bad = [repr(x) for x, v in ((f_low, a), (f_high, b)) if v is None]
        return {"cents": None, "semitones": None, "octaves": None,
                "interval_class": None, "compound_name": None,
                "low_note": "?", "high_note": "?",
                "verdict": "undetermined",
                "reason": f"{', '.join(bad)} is not a positive finite frequency"}
    lo, hi = sorted((a, b))
    cents = 1200.0 * np.log2(hi / lo)
    semis = cents / 100.0
    # Round before counting octaves. A real octave measures 1194 cents, not
    # 1200, and truncating that to 0 octaves reported an octave as a unison.
    semis_q = int(round(semis))
    NAMES = ["unison", "minor 2nd", "major 2nd", "minor 3rd", "major 3rd",
             "perfect 4th", "tritone", "perfect 5th", "minor 6th", "major 6th",
             "minor 7th", "major 7th"]
    octaves, cls = divmod(semis_q, 12)
    name = NAMES[cls]
    if octaves and cls == 0:
        compound = "octave" if octaves == 1 else f"{octaves} octaves"
    elif octaves:
        compound = f"{octaves} octave(s) + {name}"
    else:
        compound = name
    return {
        "cents": round(float(cents), 1),
        "semitones": round(float(semis), 2),
        "octaves": int(octaves),
        "interval_class": name,
        "compound_name": compound,
        "low_note": hz_to_note(lo), "high_note": hz_to_note(hi),
    }


# --------------------------------------------------------------------------
# 3. Envelope validity
# --------------------------------------------------------------------------

def envelope_validity(y: np.ndarray, sr: int, isolated: bool = False) -> dict:
    """Is attack/decay measurable on this audio, or is it a mix?

    On overlapping polyphonic material an amplitude envelope is the sum of
    unrelated sources, and the attack time it yields is an artefact. The same
    bass note measured 271 ms and then 3531 ms depending only on the filtering
    in front of it; neither was the instrument's attack.

    **This guard defaults to refusing.** It was first written the other way —
    look for evidence of contamination, else pass — and it passed a full
    orchestral mix as "a single decaying source". Spectral tests did not save
    it: that passage is a narrow harmonic stack on one pitch, so "fraction of
    energy explained by one harmonic series" came out at 0.97 and concurrent
    pitch classes at 1. The contamination was never spectral. It was temporal:
    roughly twenty re-articulations inside the window.

    So the question is not "does this look like a mix" but "is this one note".
    A window holds one note's envelope only if it holds one note. Anything
    else — including a single pitch restruck twenty times — returns invalid.

    Pass ``isolated=True`` when the audio came from a stem separator; that
    relaxes nothing about the one-note requirement, it only records why you
    believe the source is clean.
    """
    import librosa

    if np.sqrt(np.mean(y ** 2)) < 1e-5:
        return {"valid": False, "reason": "silent", "n_onsets": 0,
                "concurrent_pitch_classes": 0, "remedy": None}

    dur = len(y) / sr
    # Tuned against both directions: a clean decaying note must give 1, and a
    # window of re-articulations must give >1. A finer hop (128) manufactures
    # ~14 phantom onsets inside the decay of a single sine, which would refuse
    # everything and make the guard useless in the other direction.
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time",
                                        hop_length=512, delta=0.12,
                                        backtrack=True)
    n = int(len(onsets))

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    strength = chroma.mean(axis=1)
    strength = strength / (strength.max() + 1e-12)
    concurrent = int(np.sum(strength > 0.55))

    env = np.abs(y)
    win = max(int(0.02 * sr) | 1, 3)
    env = np.convolve(env, np.ones(win) / win, mode="same")
    pk = int(np.argmax(env))
    after = env[pk:]
    rebounds = 0
    if len(after) > 10:
        seg = after[:: max(len(after) // 200, 1)]
        peak = seg[0] + 1e-12
        rebounds = int(np.sum(np.diff(seg) > 0.15 * peak))

    # Refuse unless positively shown to be a single note.
    reasons = []
    if n > 1:
        reasons.append(f"{n} note onsets in this window — not one note")
    if concurrent > 2:
        reasons.append(f"{concurrent} pitch classes sounding at once")
    if rebounds > 2:
        reasons.append(f"envelope rises again {rebounds}x after its peak")

    valid = not reasons
    return {
        "valid": valid,
        "n_onsets": n,
        "concurrent_pitch_classes": concurrent,
        "duration_sec": round(dur, 2),
        "post_peak_rebounds": rebounds,
        "isolated_claimed": bool(isolated),
        "reason": ("single decaying note; attack/decay are measurable"
                   if valid else "; ".join(reasons)
                   + " — attack/decay here describe the window, not an instrument"),
        "remedy": None if valid else
        ("separate the stem (shema.stems), then window a SINGLE note from it "
         "before measuring attack or decay"),
    }


# --------------------------------------------------------------------------
# 4. Grid search and quantisation
# --------------------------------------------------------------------------

GRIDS = {
    "1/4": 1.0, "1/8": 0.5, "1/16": 0.25, "1/32": 0.125,
    "1/4 triplet": 2.0 / 3.0, "1/8 triplet": 1.0 / 3.0, "1/16 triplet": 1.0 / 6.0,
    "dotted 1/8": 0.75,
}


def _clean_timing(onset_beats, bpm) -> tuple[np.ndarray, str | None]:
    """Drop non-finite onsets and refuse a tempo that is not a real tempo.

    A negative, zero, NaN or infinite bpm used to come back as a confident
    answer: -120 bpm put every onset "within tolerance" (negative ms) and
    named 1/4; infinite bpm made every deviation 0 ms and named a "machine".
    A missing onset (NaN) crashed the groove template. Refuse instead.
    """
    try:
        t = float(bpm)
    except (TypeError, ValueError):
        return np.asarray([], dtype=float), f"tempo {bpm!r} is not a number"
    if not np.isfinite(t) or t <= 0:
        return np.asarray([], dtype=float), f"tempo {t} bpm is not a positive finite tempo"
    b = np.asarray([float(x) for x in onset_beats], dtype=float)
    return b[np.isfinite(b)], None


def grid_search(onset_beats, bpm: float, tolerance_ms: float = 40.0) -> dict:
    """Which grid is this material ALREADY on?

    Run before any quantise. A line that is 98% within 40 ms of eighth-note
    triplets and only 62% against sixteenths is a triplet feel; quantising it
    to sixteenths is destructive and irreversible in the take.

    ``onset_beats`` are positions in beats (not seconds).
    """
    b, bad_tempo = _clean_timing(onset_beats, bpm)
    if bad_tempo:
        return {"best": None, "reason": bad_tempo, "candidates": []}
    if len(b) < 4:
        return {"best": None, "reason": "fewer than 4 onsets", "candidates": []}

    ms_per_beat = 60_000.0 / float(bpm)
    rows = []
    for name, div in GRIDS.items():
        rem = np.abs((b / div) - np.round(b / div)) * div
        dev_ms = rem * ms_per_beat
        rows.append({
            "grid": name,
            "within_tolerance_pct": round(100.0 * float((dev_ms <= tolerance_ms).mean()), 1),
            "median_dev_ms": round(float(np.median(dev_ms)), 2),
            "mean_dev_ms": round(float(np.mean(dev_ms)), 2),
        })

    # Prefer the coarsest grid that still explains the material: a finer grid
    # always fits at least as well, so "best fit" alone would always pick 1/32.
    rows.sort(key=lambda r: (-r["within_tolerance_pct"], r["median_dev_ms"]))
    top = rows[0]["within_tolerance_pct"]
    explaining = [r for r in rows if r["within_tolerance_pct"] >= top - 2.0]
    best = max(explaining, key=lambda r: GRIDS[r["grid"]])

    straight = {r["grid"]: r for r in rows}
    note = None
    tri = max((straight[g]["within_tolerance_pct"] for g in
               ("1/8 triplet", "1/16 triplet", "1/4 triplet")), default=0)
    sixteen = straight.get("1/16", {}).get("within_tolerance_pct", 0)
    if tri - sixteen > 15:
        note = ("triplet feel: fits triplets far better than sixteenths "
                f"({tri:.0f}% vs {sixteen:.0f}%) — do not quantise to 1/16")

    return {"best": best["grid"], "candidates": rows, "tempo_bpm": bpm,
            "tolerance_ms": tolerance_ms, "warning": note}


def quantization_report(onset_beats, bpm: float, grid: float = 0.5,
                        slots_per_bar: int = 8) -> dict:
    """How human is this timing, and what is the player's groove template?

    Two findings this encodes:

    * Deviation of exactly 0.00 ms from the grid means a machine placed the
      notes. That is measurable and worth saying outright.
    * What makes a repeating figure sound played is not randomness but
      CONSISTENCY: the same slot in the bar is reliably early or late. The
      per-slot mean offset is that player's fingerprint. Scattering notes with
      random jitter of the same magnitude sounds sloppy instead of human.
    """
    b, bad_tempo = _clean_timing(onset_beats, bpm)
    if bad_tempo:
        return {"verdict": "undetermined", "reason": bad_tempo}
    if not (np.isfinite(grid) and grid > 0):
        return {"verdict": "undetermined", "reason": f"grid {grid} is not a positive beat length"}
    if len(b) < 4:
        return {"verdict": "undetermined", "reason": "fewer than 4 onsets"}

    ms_per_beat = 60_000.0 / float(bpm)
    dev_beats = (b / grid) - np.round(b / grid)
    dev_ms = dev_beats * grid * ms_per_beat

    slots: dict[int, list[float]] = {}
    for pos, d in zip(b, dev_ms):
        slot = int(round((pos % (slots_per_bar * grid)) / grid)) % slots_per_bar
        slots.setdefault(slot, []).append(float(d))
    template = {s: round(float(np.mean(v)), 2) for s, v in sorted(slots.items())}

    within = np.array([np.mean(np.abs(np.array(v))) for v in slots.values()])
    consistency = None
    if len(slots) > 1:
        spread_between = float(np.std(list(template.values())))
        spread_within = float(np.mean([np.std(v) for v in slots.values()]))
        consistency = round(spread_between / (spread_within + 1e-9), 3)

    mx = float(np.max(np.abs(dev_ms)))
    if mx < 1.0:
        verdict, reason = "machine", "no note deviates from the grid by even 1 ms"
    elif consistency is not None and consistency >= 0.8:
        verdict, reason = ("human-consistent",
                           "deviations recur by metric position — a groove, not noise")
    else:
        verdict, reason = ("human-loose",
                           "deviations vary without a per-slot pattern; reads as "
                           "unsteady rather than as a feel")

    return {
        "verdict": verdict,
        "reason": reason,
        "mean_abs_dev_ms": round(float(np.mean(np.abs(dev_ms))), 2),
        "max_abs_dev_ms": round(mx, 2),
        "groove_template_ms": template,
        "template_consistency": consistency,
        "note": ("template_consistency is between-slot spread over within-slot "
                 "spread; >= 0.8 means the timing repeats with the bar"),
    }


# --------------------------------------------------------------------------
# 5. The block every report carries
# --------------------------------------------------------------------------

_OCTAVE_HOP = 512  # librosa.cqt default hop, stated so the floor matches it


def _octaves_from_audio(y: np.ndarray, sr: int, top: int = 6) -> dict:
    """Find the strongest sustained pitches and test them for octave doubling.

    Chroma cannot answer this — it folds octaves together by construction, so
    the one representation most of the pipeline runs on is blind to exactly
    the thing that invalidates partial-ratio timbre analysis.
    """
    import librosa

    y = np.asarray(y, dtype=float)
    # Guards default to refusing (AGENTS.md rule 9). Silence and a clip
    # shorter than one CQT hop give no evidence either way; both used to be
    # passed as "safe for partial-ratio timbre". A 10-sample A1+A2 octave read
    # "no doubling found"; from ~30 ms on it is found.
    if y.size and np.all(np.isfinite(y)):
        if y.size < _OCTAVE_HOP:
            return {"octave_doubled": None, "pairs": [],
                    "partial_analysis_valid": False,
                    "reason": (f"clip is {y.size} samples, shorter than one "
                               f"analysis hop ({_OCTAVE_HOP}); octave doubling "
                               "cannot be ruled out")}
        if np.sqrt(np.mean(y ** 2)) < 1e-5:
            return {"octave_doubled": None, "pairs": [],
                    "partial_analysis_valid": False,
                    "reason": "silent; nothing to check, partial-ratio timbre "
                              "not cleared"}

    try:
        C = np.abs(librosa.cqt(y, sr=sr, fmin=librosa.note_to_hz("C1"),
                               n_bins=72, bins_per_octave=12,
                               hop_length=_OCTAVE_HOP))
        freqs = librosa.cqt_frequencies(72, fmin=librosa.note_to_hz("C1"))
        mean = C.mean(axis=1)
        if mean.max() <= 0:
            return {"octave_doubled": None, "pairs": [],
                    "partial_analysis_valid": False,
                    "reason": "no pitched energy; partial-ratio timbre not cleared"}
        keep = np.argsort(mean)[::-1][:top]
        strong = [float(freqs[i]) for i in keep if mean[i] > 0.35 * mean.max()]
        return octave_doubling(strong)
    except Exception as e:  # noqa: BLE001 - the block must never break listen()
        # Refuse: a check that could not run has not cleared anything
        # (AGENTS.md rule 9). NaN audio used to land here and be passed.
        return {"octave_doubled": None, "pairs": [],
                "partial_analysis_valid": False,
                "reason": f"octave check could not run ({type(e).__name__}); "
                          "partial-ratio timbre not cleared"}


# Measurements that every report shows but no guard here checks. Until one
# does, they are labelled "unverified" wherever they are shown (AGENTS.md
# rule 4; council 2026-10-26). Evidence for each is a known-truth control
# that failed, not an assumption.
UNCHECKED = {
    "key": ("no guard checks key; on a 4/4 F-major render it read C major, "
            "and on white noise it read B minor"),
    "meter": "no guard checks meter; on the same 4/4 render it read 3/4",
    "modulations": "derived from the same unchecked key estimate",
    "roman numerals": "written relative to the unchecked key",
}


def unverified_fields() -> list[str]:
    return list(UNCHECKED)


def analysis_block(y: np.ndarray, sr: int, beat_times=None,
                   tempo_bpm: float | None = None) -> dict:
    """Assemble the validity block for a report.

    Answers, for this specific material: can attack/decay be trusted, is
    partial-ratio timbre analysis safe, which grid is the material already on,
    and is the timing a machine's or a player's.
    """
    import librosa

    block: dict = {
        "envelope": envelope_validity(y, sr),
        "octaves": _octaves_from_audio(y, sr),
    }

    if tempo_bpm and beat_times is not None and len(np.atleast_1d(beat_times)) >= 2:
        try:
            bt = np.asarray(beat_times, dtype=float)
            onset_sec = librosa.onset.onset_detect(y=y, sr=sr, units="time")
            if len(onset_sec) >= 4:
                # seconds -> beats, by interpolating against the beat grid
                beats_idx = np.arange(len(bt), dtype=float)
                onset_beats = np.interp(onset_sec, bt, beats_idx,
                                        left=np.nan, right=np.nan)
                onset_beats = onset_beats[np.isfinite(onset_beats)]
                if len(onset_beats) >= 4:
                    block["grid"] = grid_search(onset_beats, bpm=float(tempo_bpm))
                    best = block["grid"].get("best")
                    div = GRIDS.get(best, 0.5)
                    block["timing"] = quantization_report(
                        onset_beats, bpm=float(tempo_bpm), grid=div)
        except Exception:  # noqa: BLE001
            pass

    unsafe = []
    if not block["envelope"].get("valid"):
        unsafe.append("attack/decay")
    if not block["octaves"].get("partial_analysis_valid"):
        unsafe.append("partial-ratio timbre")
    block["do_not_infer"] = unsafe
    block["unverified"] = unverified_fields()
    block["unverified_why"] = dict(UNCHECKED)
    unchecked = ", ".join(UNCHECKED) + " have no guard and are unverified"
    block["summary"] = (
        "no guard disqualified the measurements it checks; " + unchecked
        if not unsafe else
        "do not infer " + " or ".join(unsafe) + " from this material; " + unchecked
    )
    return block
