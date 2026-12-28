"""Chart following — position tracking inside a known form.

Open chord recognition asks "which of 84 chords is sounding?". Following asks
a far easier and far more useful question: "given the chart of this tune,
where in the form are we right now?" — the thing a bandmate actually knows.
The answer space collapses from 84^T sequences to a cyclic walk through the
form, so dense solos over sparse comping (the material that breaks chord
recognition) still leave enough harmonic scent to stay oriented.

Method: beat-synchronous chroma → cosine emission against the chart's
per-beat chord templates → Viterbi over cyclic form positions. Transitions
advance one beat (normal), hold (the band stretches), or skip one (rushing /
a dropped beat estimate). The decoded path yields a bar-by-bar timeline,
chorus boundaries, and a per-beat harmonic agreement score.

Offline today (full file in, timeline out); the state machine is the same one
a live tracker would run over a streaming beat detector.
"""

from __future__ import annotations

import numpy as np

from . import charts as _charts


# --- tempo-octave correction (2026-09-15) -----------------------------------
# Jazz beat trackers often lock an octave low (80 BPM on a 160 tune).
# We try the native estimate, its half and double, plus the chart's written
# tempo_bpm when present, then pick the best via _pick_tempo.

def _tempo_candidates(bpm: float) -> list[float]:
    """Octave neighbours of a tempo estimate."""
    seen: set[int] = set()
    out: list[float] = []
    for c in [bpm, bpm * 0.5, bpm * 2.0]:
        key = round(c)
        if 55.0 <= c <= 240.0 and key not in seen:
            seen.add(key)
            out.append(round(float(c), 2))
    return out


def _pick_tempo(scored: list[dict], hint_bpm: float | None = None) -> dict:
    """Prefer a chart tempo hint, then the jazz-combo octave, when close.

    Half-tempo lock walks a 32-bar form at half speed (measured on Coltrane
    2026-09-14). A 0.03 agreement slack is enough to pick 160 over 80 without
    inventing a better chroma fit.
    """
    if not scored:
        raise ValueError("no beat-grid candidate produced a path")
    best = max(scored, key=lambda r: r["agreement"])
    if hint_bpm:
        near = [r for r in scored if abs(r["bpm"] - hint_bpm) / hint_bpm <= 0.12]
        if near:
            hinted = max(near, key=lambda r: r["agreement"])
            if hinted["agreement"] >= best["agreement"] - 0.03:
                return hinted
    in_band = [r for r in scored if 110.0 <= r["bpm"] <= 200.0]
    if in_band:
        jazz_best = max(in_band, key=lambda r: r["agreement"])
        if jazz_best["agreement"] >= best["agreement"] - 0.03:
            return jazz_best
    return best


# --- rigid (tempo x phase) alignment (2026-09-17) ----------------------------
# The beat tracker decides two things the follower depends on: the tempo
# octave and the downbeat phase. It is unreliable on both (123 BPM native on a
# 161.5 BPM Coltrane take). A rigid grid needs neither: at a fixed tempo the
# form position of every frame is determined by a single phase offset, so we
# search (bpm, phase) directly against frame-level chroma and let the beat
# tracker out of the loop entirely. The Viterbi still runs afterwards, on the
# grid this search chose, to absorb local stretching.

_SCAN_HALFWIDTH = 0.06  # +/-6% around each tempo candidate


def _template_matrix(grid: list[dict]) -> np.ndarray:
    """(n_positions, 12) unit-norm chord templates for a beat grid."""
    t = np.zeros((len(grid), 12))
    for i, cell in enumerate(grid):
        if cell["pcs"]:
            t[i, cell["pcs"]] = 1.0
        else:  # N.C. — flat template, indifferent
            t[i, :] = 1.0 / 12.0
    return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)


# --- bass weighting (2026-11-22) -----------------------------------------------
# Full-range chroma is dominated by the melody and the solo, which wander off
# the chord. The bass usually states the chart's root (or slash bass) on the
# beat, so a second, low-register chroma (C1-B2) is compared with a one-hot on
# that note and mixed in. Weight 0.3 was set before any test and not tuned.
# Measured on the author's own tunes (18 recordings, 13 tunes, 234 controls: own
# chart shuffled + every other tune's chart), at the UNCHANGED thresholds
# 0.08/0.20: own chart located 9/18 (was 6/18), false locates 0/234 (was
# 0/234). Leave-one-tune-out thresholds: 10/18 (was 9/18), 0/234.
# notes/follow-train-2026-11-22/RESULTS.md has the table and the variants
# that did not help (centred chroma, log chroma, windowed scan).
# Those counts predate the bass presence gate below (2026-11-24) and have not
# been re-run with it.
BASS_WEIGHT = 0.3


def _bass_matrix(grid: list[dict]) -> np.ndarray:
    """(n_positions, 12) one-hot on each beat's bass note; flat for N.C."""
    t = np.zeros((len(grid), 12))
    for i, cell in enumerate(grid):
        if cell.get("bass_pc") is not None:
            t[i, cell["bass_pc"]] = 1.0
        else:
            t[i, :] = 1.0 / np.sqrt(12)
    return t


def _unit_cols(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=0, keepdims=True) + 1e-9)


def _similarity(grid: list[dict], chroma: np.ndarray,
                bass: np.ndarray | None,
                bass_mask: np.ndarray | None = None) -> np.ndarray:
    """(n_positions, n_frames) agreement between chart beats and audio frames.

    Cosine of chord template vs full chroma, mixed with bass-note vs bass
    chroma when a bass chroma is given. Both inputs are column-normalised here.
    ``bass_mask`` (one bool per frame) says where a bass is actually sounding;
    frames without one use the chord match alone (see ``_bass_presence``).
    """
    sim = _template_matrix(grid) @ _unit_cols(chroma)
    if bass is None:
        return sim
    w = BASS_WEIGHT if bass_mask is None else BASS_WEIGHT * np.asarray(bass_mask, float)
    return (1 - w) * sim + w * (_bass_matrix(grid) @ _unit_cols(bass))


# --- bass presence gate (2026-11-24) -------------------------------------------
# Bass chroma is normalised per frame, so where nothing sounds below C3 it is
# leakage from the chord voices, rescaled to full size, and the bass term
# mixes that in at 30%. Measured on chart renders with no bass (pads at
# octaves 3-4): lift over wrong phases 0.52 -> 0.38 (abac) and 0.42 -> 0.30
# (f-minor) with the ungated term; verdicts unchanged. Rule 9: the bass term
# now needs positive evidence of a bass: the C1-B2 band must hold at least
# BASS_MIN_RATIO of the energy of the two octaves above it (C3-B4). Set on
# synthetic renders only (no bass: per-frame ratio p90 0.084; a bass as loud
# as one chord voice: median 0.39), not on any real recording.
BASS_MIN_RATIO = 0.25


def _bass_presence(y_harm: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """One bool per frame: does the low band (C1-B2) carry a bass of its own?"""
    import librosa

    c = np.abs(librosa.cqt(y_harm, sr=sr, hop_length=hop,
                           fmin=librosa.note_to_hz("C1"), n_bins=48)) ** 2
    low, upper = c[:24].sum(axis=0), c[24:].sum(axis=0)
    return low >= BASS_MIN_RATIO * upper + 1e-12


def _scan_grid(sim: np.ndarray, frame_times: np.ndarray, n_pos: int,
               bpms: np.ndarray, n_phase: int) -> tuple[float, float, float]:
    """Best (score, bpm, phase) over a rigid walk through the form.

    ``sim`` is (n_positions, n_frames) template-vs-chroma cosine. A candidate
    maps each frame to ``floor((t - phase) * beats_per_sec) % n_pos``.
    """
    idx = np.arange(sim.shape[1])
    best = (-1.0, float(bpms[0]), 0.0)
    for bpm in bpms:
        bps = float(bpm) / 60.0
        period = n_pos / bps
        for phase in np.linspace(0.0, period, n_phase, endpoint=False):
            pos = np.floor((frame_times - phase) * bps).astype(np.int64) % n_pos
            score = float(sim[pos, idx].mean())
            if score > best[0]:
                best = (score, float(bpm), float(phase))
    return best


def _rigid_align(chroma: np.ndarray, frame_times: np.ndarray, chart_data: dict,
                 transposes: list[int], bpm_seeds: list[float],
                 bass: np.ndarray | None = None,
                 bass_mask: np.ndarray | None = None) -> dict:
    """Pick tempo, form phase, and transposition by direct grid search.

    Coarse pass over every seed tempo's +/-6% band, then a fine pass around
    the winner. Returns the alignment plus ``phase_margin`` — how far the
    winning phase beats the best phase at least a bar away, which is the
    honest measure of whether the form was actually located or merely guessed.
    """
    # "At least a bar away": with mixed meters, the shortest bar (the stricter
    # control: more rival phases sit close to the winner).
    beats_per_bar = min(_charts.bar_beats(chart_data, b) for b in chart_data["bars"])

    coarse_bpms: list[float] = []
    for seed in bpm_seeds:
        lo, hi = seed * (1 - _SCAN_HALFWIDTH), seed * (1 + _SCAN_HALFWIDTH)
        coarse_bpms.extend(np.arange(lo, hi + 1e-9, 0.5))
    coarse_bpms = sorted({round(b, 3) for b in coarse_bpms if 55.0 <= b <= 320.0})

    best: dict | None = None
    sims: dict[int, np.ndarray] = {}
    for transpose in transposes:
        grid = _charts.beat_grid(chart_data, transpose=transpose)
        sim = _similarity(grid, chroma, bass, bass_mask)
        sims[transpose] = sim
        n_pos = len(grid)
        score, bpm, phase = _scan_grid(
            sim, frame_times, n_pos, np.array(coarse_bpms), n_pos)
        fine = np.arange(bpm - 0.6, bpm + 0.601, 0.05)
        score, bpm, phase = _scan_grid(sim, frame_times, n_pos, fine, n_pos * 4)
        if best is None or score > best["agreement"]:
            best = {"agreement": score, "bpm": bpm, "phase": phase,
                    "transpose": transpose, "sim": sim, "n_pos": n_pos}

    # Phase margin: best rival phase at least one bar away, at the won tempo.
    sim, n_pos = best["sim"], best["n_pos"]
    bps = best["bpm"] / 60.0
    period = n_pos / bps
    idx = np.arange(sim.shape[1])
    rival_scores: list[float] = []
    # Under transpose="auto" the winner is a best-of-12; the control must be
    # drawn from every key the scan tried (all their phases are wrong
    # placements), or margin and lift are inflated by the selection itself.
    for tr, tsim in sims.items():
        for phase in np.linspace(0.0, period, n_pos, endpoint=False):
            if tr == best["transpose"]:
                gap = abs(phase - best["phase"])
                gap = min(gap, period - gap)
                if gap < beats_per_bar / bps:
                    continue
            pos = np.floor((frame_times - phase) * bps).astype(np.int64) % n_pos
            rival_scores.append(float(tsim[pos, idx].mean()))
    # No rivals (form shorter than a bar of phases) => no control => no
    # verdict; NaN makes following_validity refuse rather than pass trivially.
    rival = max(rival_scores) if rival_scores else float("nan")
    best["phase_margin"] = round(best["agreement"] - rival, 4)
    # Control: what this chart scores at the same tempo with the form placed
    # wrongly. A winning score is only informative against this spread.
    rs = np.array(rival_scores) if rival_scores else np.array([np.nan])
    best["rival_mean"] = round(float(rs.mean()), 4)
    best["rival_std"] = round(float(rs.std()), 4)
    best["n_rivals"] = len(rival_scores)
    best.pop("sim")
    return best


def _anchor_check(chart_data: dict, bpm: float, phase: float) -> dict | None:
    """Score the alignment against the chart's printed time anchors.

    Anchors carry an absolute bar number and the time the transcriber printed
    for it. This turns "real-recording accuracy is unmeasured" into a number.
    A large *constant* error means the recording is a different master from
    the one transcribed; a growing error means the tempo is wrong.
    """
    anchors = [a for a in (chart_data.get("anchors") or [])
               if a.get("time_sec") is not None]
    if not anchors:
        return None
    beat_sec = 60.0 / bpm
    bars = chart_data["bars"]
    n_form = len(bars)
    period = _charts.form_beats(chart_data) * beat_sec
    # Mean bar length; equals the one bar length when the meter never changes.
    bar_sec = period / n_form
    # Anchor bars use the transcription's numbering, which counts pickup bars;
    # `phase` is where FORM bar 1 sits. Without this, pickups add phantom error.
    pickup = int(chart_data.get("pickup_bars") or 0)

    def _beats_before(form_index: int) -> int:
        # Beats from form bar 1 to the start of form bar (form_index + 1),
        # walking whole choruses (and backwards for pickups).
        whole, rest = divmod(form_index, n_form)
        return whole * _charts.form_beats(chart_data) + sum(
            _charts.bar_beats(chart_data, b) for b in bars[:rest])

    rows = []
    for a in anchors:
        predicted = phase + _beats_before(a["bar"] - pickup - 1) * beat_sec
        err = predicted - float(a["time_sec"])
        # Which chorus we are in is ambiguous in a cyclic form (and the
        # transcriber may have started counting at a different one); the
        # answerable question is the phase *within* the form, so wrap.
        phase_err = (err + period / 2) % period - period / 2
        rows.append({
            "bar": a["bar"], "label": a.get("label"),
            "printed_sec": float(a["time_sec"]),
            "predicted_sec": round(predicted, 2),
            "error_sec": round(err, 2),
            "phase_error_sec": round(phase_err, 2),
            "phase_error_bars": round(phase_err / bar_sec, 2),
        })
    errs = np.array([r["error_sec"] for r in rows])
    perrs = np.array([r["phase_error_sec"] for r in rows])
    return {
        "anchors": rows,
        "chorus_period_sec": round(period, 2),
        "mean_phase_error_sec": round(float(perrs.mean()), 2),
        "mean_phase_error_bars": round(float(perrs.mean() / bar_sec), 2),
        "max_abs_phase_error_bars": round(float(np.abs(perrs).max() / bar_sec), 2),
        "drift_sec": round(float(errs.max() - errs.min()), 2),
        "note": (
            "phase_error_sec = where we place the anchor's bar minus the "
            "transcriber's printed time, wrapped into one chorus (chorus "
            "identity is ambiguous in a cyclic form). Small drift_sec with a "
            "non-zero mean phase error means the tempo is locked but the form "
            "phase disagrees with the printed anchors; growing drift means "
            "the tempo is wrong"
        ),
    }


# Not tuned on real recordings (bass weighting kept them unchanged; see
# BASS_WEIGHT). Set between the wrong-chart control (margin
# 0.033, lift 0.09) and the matching synthetic render (0.25, 0.50); checked only against
# synthetic audio rendered from the chart and against noise / wrong-chart
# controls (tests/test_follow.py). Do not tune on the owner's eval set.
MIN_PHASE_MARGIN = 0.08
MIN_LIFT_OVER_RIVALS = 0.20
# Shuffled-bar controls run through the same search; the best one is the bar.
N_SHUFFLE_CONTROLS = 3


def following_validity(align: dict, auto_transpose: bool = False,
                       shuffle_agreement: float | None = None) -> dict:
    """Did the scan locate the form, or just report its best of many guesses?

    Defaults to refusing: ``located`` needs positive evidence on both tests.
    ``phase_margin`` alone can be small by luck of a flat score surface;
    ``lift`` compares the winner with the *typical* wrong placement.
    """
    margin = float(align["phase_margin"])
    lift = float(align["agreement"]) - float(align["rival_mean"])
    # Matched-selection control (2026-11-26): the winner is a best-of-many
    # over tempo, phase and (under "auto") key, while the rival phases above
    # are drawn at the won tempo only. The bar-shuffled chart goes through the
    # SAME search, so its best score carries the same selection. The real
    # chart must beat it (the caller passes the best of several shuffles);
    # no threshold, strictly greater. Missing => refuse.
    if shuffle_agreement is None or np.isnan(shuffle_agreement):
        shuffle_gap = float("nan")
    else:
        shuffle_gap = float(align["agreement"]) - float(shuffle_agreement)
    beats_shuffle = bool(shuffle_gap > 0.0)
    ok = (bool(align.get("n_rivals", 0)) and margin >= MIN_PHASE_MARGIN
          and lift >= MIN_LIFT_OVER_RIVALS and beats_shuffle)
    out = {
        "verdict": "located" if ok else "uninformative",
        "phase_margin": round(margin, 4),
        "lift_over_wrong_phases": round(lift, 4),
        "rival_phase_mean": align["rival_mean"],
        "rival_phase_std": align["rival_std"],
        "shuffled_chart_agreement": (None if shuffle_agreement is None
                                     else round(float(shuffle_agreement), 4)),
        "gap_over_shuffled_chart": (None if np.isnan(shuffle_gap)
                                    else round(shuffle_gap, 4)),
        "thresholds": {"phase_margin": MIN_PHASE_MARGIN,
                       "lift": MIN_LIFT_OVER_RIVALS,
                       "gap_over_shuffled_chart": "> 0",
                       "calibrated_on_real_audio": False},
        "evidence": (
            "winning form placement beats the best rival placement by the "
            "margin and the average wrong placement by the lift, and the "
            "chart beats its own bars shuffled under the same search"),
    }
    if not ok:
        out["evidence"] = (
            "the form position was not established: do not read the timeline "
            "or chorus_starts as where the band is in the form")
        if shuffle_agreement is None or np.isnan(shuffle_agreement):
            out["evidence"] += (
                "; no shuffled-bar control exists for this chart (every bar "
                "is the same), so the verdict cannot be checked and is refused")
        elif not beats_shuffle:
            out["evidence"] += (
                "; the chart with its bars shuffled scored as well or better "
                "under the same tempo/phase/key search, so the match is to the "
                "chord vocabulary, not the form")
    if auto_transpose:
        out["caveat"] = ("transposition was searched over 12 keys; the control "
                         "pools wrong placements from all 12 keys")
    return out


def _beats_at_bpm(onset: np.ndarray, sr: int, hop: int,
                  bpm: float) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    _tempo, beats = librosa.beat.beat_track(
        onset_envelope=onset, sr=sr, hop_length=hop, bpm=bpm, trim=False,
    )
    times = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    return beats, times


def _beat_chroma(y: np.ndarray, sr: int):
    """Chroma, bass chroma (C1-B2), bass-present mask, onset envelope, hop,
    native tempo estimate."""
    import librosa

    y_harm = librosa.effects.harmonic(y=y, margin=4.0)
    hop = 512
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop)
    bass = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop,
                                      fmin=librosa.note_to_hz("C1"), n_octaves=2)
    bass_mask = _bass_presence(y_harm, sr, hop)[:chroma.shape[1]]
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo_est, _beats = librosa.beat.beat_track(
        onset_envelope=onset, sr=sr, hop_length=hop, trim=False,
    )
    tempo_est = float(np.atleast_1d(tempo_est)[0])
    return chroma, bass, bass_mask, onset, hop, tempo_est


def _emissions(chroma_sync: np.ndarray, grid: list[dict],
               bass_sync: np.ndarray | None = None,
               bass_mask_sync: np.ndarray | None = None) -> np.ndarray:
    """(n_positions, n_beats) agreement between audio and chart beats."""
    return _similarity(grid, chroma_sync, bass_sync, bass_mask_sync)


def _viterbi_cyclic(emissions: np.ndarray, p_advance: float = 0.86,
                    p_hold: float = 0.07, p_skip: float = 0.07,
                    beta: float = 6.0, start_pos: int | None = None,
                    start_weight: float = 3.0) -> np.ndarray:
    """Max-product decode over cyclic form positions.

    ``start_pos`` is the position the rigid alignment believes the first beat
    sits at. It enters as a prior, not a constraint: the decode may still
    leave it if the chroma insists, but it stops a locally attractive wrong
    entry point from rotating the whole form.
    """
    n_pos, n_t = emissions.shape
    log_em = beta * emissions
    moves = np.log(np.array([p_hold, p_advance, p_skip]))
    prior = np.full(n_pos, -np.log(n_pos))
    if start_pos is not None:
        prior[int(start_pos) % n_pos] += start_weight
    delta = log_em[:, 0] + prior
    psi = np.zeros((n_pos, n_t), dtype=np.int32)
    for t in range(1, n_t):
        cand = np.stack([
            delta + moves[0],
            np.roll(delta, 1) + moves[1],
            np.roll(delta, 2) + moves[2],
        ])
        best = cand.argmax(axis=0)
        delta = cand[best, np.arange(n_pos)] + log_em[:, t]
        psi[:, t] = best
    path = np.zeros(n_t, dtype=np.int32)
    path[-1] = int(delta.argmax())
    for t in range(n_t - 1, 0, -1):
        step = psi[path[t], t]  # 0 hold, 1 advance, 2 skip
        path[t - 1] = (path[t] - step) % n_pos
    return path


def _build_timeline(grid: list[dict], path: np.ndarray, beat_times: np.ndarray,
                    agreement: np.ndarray, start: float) -> list[dict]:
    """Contiguous runs of the same form bar. Each run's ``agreement`` is the
    true mean over its beats (it used to be a running pairwise average, which
    weights the last beat of a run at 1/2 and the first at 1/2^n)."""
    timeline: list[dict] = []
    sums: list[float] = []
    counts: list[int] = []
    for t in range(len(path)):
        bar = grid[path[t]]["form_bar"]
        at = float(beat_times[t]) + start
        if timeline and timeline[-1]["form_bar"] == bar:
            timeline[-1]["end"] = at
            sums[-1] += float(agreement[t])
            counts[-1] += 1
        else:
            timeline.append({"form_bar": bar, "chord": grid[path[t]]["symbol"],
                             "start": round(at, 3), "end": at})
            sums.append(float(agreement[t]))
            counts.append(1)
    for entry, total, n in zip(timeline, sums, counts):
        entry["end"] = round(entry["end"], 3)
        entry["agreement"] = round(total / n, 3)
    return timeline


def follow_chart(source: str, chart: str, start: float = 0.0,
                 duration: float | None = None,
                 transpose: int | str | None = None) -> dict:
    """Track position in a known chart through a recording.

    ``transpose`` moves the chart's written pitches to match the audio
    (e.g. -2 for a chart written for Bb tenor against a concert recording).
    Defaults to the chart's own ``transpose_to_concert`` when set; pass
    ``"auto"`` to let the alignment scan choose among all twelve.
    """
    from . import audio_io
    import librosa

    chart_data = _charts.load_chart(chart)
    auto_transpose = transpose == "auto"
    if auto_transpose:
        transposes = list(range(-6, 6))
    else:
        if transpose is None:
            transpose = chart_data.get("transpose_to_concert") or 0
        transposes = [int(transpose)]

    y, sr, _meta = audio_io.load_audio(source, start=start, duration=duration)
    chroma, bass, bass_mask, onset, hop, tempo_est = _beat_chroma(y, sr)
    frame_times = librosa.frames_to_time(
        np.arange(chroma.shape[1]), sr=sr, hop_length=hop)

    hint = chart_data.get("tempo_bpm")
    seeds = _tempo_candidates(tempo_est)
    if hint:
        for extra in _tempo_candidates(float(hint)):
            if not any(abs(extra - s) < 1.0 for s in seeds):
                seeds.append(extra)

    align = _rigid_align(chroma, frame_times, chart_data, transposes, seeds,
                         bass=bass, bass_mask=bass_mask)
    # Control: the same chart, bars shuffled, same search. One shuffle is a
    # coin flip against a chart that carries no form information, so the
    # chart must beat the BEST of N_SHUFFLE_CONTROLS distinct shuffles
    # (fixed seeds 0..N-1; no threshold, strictly greater).
    # Only controls with a different chord order count; a short chart may have
    # fewer than N, a chart of identical bars has none (verdict then refuses).
    shuffle_aligns = [
        _rigid_align(chroma, frame_times, ctrl, transposes, seeds,
                     bass=bass, bass_mask=bass_mask)
        for ctrl in _charts.distinct_shuffles(chart_data, N_SHUFFLE_CONTROLS)]
    shuffle_best = (max(a["agreement"] for a in shuffle_aligns)
                    if shuffle_aligns else None)
    transpose = align["transpose"]
    grid = _charts.beat_grid(chart_data, transpose=transpose)
    n_pos = len(grid)

    # Beat grid synthesized from the alignment, not from the beat tracker:
    # beat k sits at phase + k/bps and lands on form position k % n_pos.
    bps = align["bpm"] / 60.0
    k0 = int(np.ceil((frame_times[0] - align["phase"]) * bps))
    k_end = int(np.floor((frame_times[-1] - align["phase"]) * bps))
    if k_end - k0 < 8:
        raise ValueError("audio too short to track a form at this tempo")
    ks = np.arange(k0, k_end + 1)
    beat_times = align["phase"] + ks / bps
    beat_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=hop)
    beat_frames = np.clip(beat_frames, 0, chroma.shape[1] - 1)

    chroma_sync = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
    bass_sync = librosa.util.sync(bass, beat_frames, aggregate=np.median)
    mask_sync = librosa.util.sync(bass_mask[None, :].astype(float), beat_frames,
                                  aggregate=np.mean)[0] >= 0.5
    n_beats = min(chroma_sync.shape[1], len(beat_times))
    em = _emissions(chroma_sync[:, :n_beats], grid, bass_sync[:, :n_beats],
                    mask_sync[:n_beats])
    path = _viterbi_cyclic(em, start_pos=int(ks[0]) % n_pos)
    agreement = em[path, np.arange(n_beats)]
    beat_times = beat_times[:n_beats]

    first_bar = _charts.bar_beats(chart_data, chart_data["bars"][0])
    last_two = sum(_charts.bar_beats(chart_data, b) for b in chart_data["bars"][-2:])

    timeline = _build_timeline(grid, path, beat_times, agreement, start)

    # Chorus boundaries: wherever the decoded position wraps past the top.
    chorus_starts = [
        round(float(beat_times[t]) + start, 3)
        for t in range(1, n_beats)
        if path[t] < first_bar and path[t - 1] >= n_pos - last_two
    ]

    return {
        "chart": {
            "title": chart_data["title"],
            "performer": chart_data.get("performer"),
            "form_bars": chart_data["form_bars"],
            "transposed_by": transpose,
        },
        "n_beats_tracked": int(n_beats),
        "tempo_bpm": round(float(align["bpm"]), 2),
        "tempo_native": round(float(tempo_est), 1),
        "alignment": {
            "method": "rigid tempo x phase scan, Viterbi refinement",
            "form_phase_sec": round(float(align["phase"]), 3),
            "chorus_period_sec": round(n_pos / bps, 3),
            "rigid_agreement": round(float(align["agreement"]), 3),
            "phase_margin": align["phase_margin"],
            "transpose_chosen_by": "scan" if auto_transpose else "chart",
            # Share of frames where a bass was heard and the bass term used.
            "bass_frames_used": round(float(np.mean(bass_mask)), 3),
        },
        "validity": {**following_validity(align, auto_transpose, shuffle_best),
                     "n_shuffle_controls": len(shuffle_aligns)},
        "anchor_check": _anchor_check(chart_data, align["bpm"], align["phase"]),
        "entered_at_form_bar": int(grid[path[0]]["form_bar"]),
        "mean_agreement": round(float(agreement.mean()), 3),
        "chorus_starts": chorus_starts,
        "timeline": timeline,
        "note": (
            "agreement is cosine similarity between heard chroma and the "
            "chart's chord at the decoded position (0-1); low stretches mean "
            "the band is outside the written changes or the tracker drifted"
        ),
    }
