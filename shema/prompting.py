"""Reference -> generation prompt, and generated file -> did it obey?

Text-to-music services (Sonilo, Suno, Artlist) take no reference audio, only
text. A loose prompt ("dark, A major, 129 bpm, sparse...") gets its mood
followed and its numbers ignored: asked for A major / C# minor at 100 bpm,
Sonilo returned F major and F# minor at 117.5.

So this module does two things:

``prompt_from_reference``  measure a reference with ``analyze()`` and write a
    prompt that LEADS with key, tempo and length — stated once, first, with
    nothing else numeric competing — followed by measured character words.
``check_generation``       measure what came back against those targets and
    report the exact fix: semitones to transpose, tempo ratio to warp, or
    "regenerate" when the correction is too large to be clean.
"""

from __future__ import annotations

from .key import PITCH_CLASSES

# Conventional spellings, which is what a prompt reader expects.
SPELL = {
    "major": {"C#": "D-flat", "D#": "E-flat", "F#": "F-sharp", "G#": "A-flat", "A#": "B-flat"},
    "minor": {"C#": "C-sharp", "D#": "E-flat", "F#": "F-sharp", "G#": "G-sharp", "A#": "B-flat"},
}

# Corrections beyond these sound processed rather than played.
MAX_CLEAN_SEMITONES = 3
MAX_CLEAN_TEMPO_PCT = 6.0


def _spoken_key(tonic: str, mode: str) -> str:
    return f"{SPELL.get(mode, {}).get(tonic, tonic)} {mode}"


def _bucket(value, edges, labels):
    for edge, label in zip(edges, labels):
        if value < edge:
            return label
    return labels[-1]


def facts_from_report(report: dict) -> dict:
    """Plain-language, measured descriptors from an analyze() report."""
    h, rh, d, t = report["harmony"], report["rhythm"], report["dynamics"], report["timbre"]
    facts = {
        "key": h.get("name"),
        "key_confidence": h.get("confidence"),
        "tempo_bpm": rh.get("tempo_bpm"),
        "duration_sec": report.get("duration_sec"),
        "loudness": _bucket(d.get("integrated_lufs", -23), [-28, -20], ["very quiet", "moderate level", "loud"]),
        "dynamics": _bucket(d.get("dynamic_range_db", 15), [8, 18], ["heavily compressed", "controlled dynamics", "wide dynamics"]),
        "density": _bucket(rh.get("onset_density_per_sec", 2), [1.5, 3.5], ["sparse", "moderately active", "busy"]),
        "brightness": _bucket(t.get("spectral_centroid_hz", 1800), [1300, 2400], ["dark", "balanced", "bright"]),
        "pulse": "steady pulse" if (rh.get("beat_stability") or 0) >= 0.9 else "loose, rubato pulse",
        "percussive": (t.get("percussive_ratio") or 0) >= 0.45,
    }
    return facts


def build_prompt(tonic: str, mode: str, tempo_bpm: float, duration_sec: float | None,
                 character: list[str], palette: str | None = None) -> str:
    """Key, tempo and length first and alone; then character; then palette."""
    head = f"{_spoken_key(tonic, mode)}, {round(float(tempo_bpm))} bpm"
    if duration_sec:
        head += f", {round(float(duration_sec))} seconds"
    body = ", ".join(c for c in character if c)
    out = f"{head}. {body[:1].upper() + body[1:]}." if body else f"{head}."
    if palette:
        out += f" {palette.strip()}"
    return out


def prompt_from_reference(path: str, palette: str | None = None,
                          key: str | None = None, tempo_bpm: float | None = None,
                          start: float = 0.0, duration: float | None = None) -> dict:
    """Measure a reference and write a generation prompt from it.

    `key` ("A major", "C# minor") and `tempo_bpm` override the measurement —
    use them when the cue sheet knows better than template key detection.
    A key measured below 0.5 confidence is reported as uncertain; pass `key`.
    """
    from .analysis import analyze

    rep = analyze(path, start=start, duration=duration, include_structure=False)
    f = facts_from_report(rep)

    if key:
        tonic, mode = key.split()[0], key.split()[1].lower()
        key_source = "given"
    else:
        tonic, mode = rep["harmony"].get("tonic"), rep["harmony"].get("mode")
        key_source = "measured"
    bpm = float(tempo_bpm) if tempo_bpm else float(f["tempo_bpm"])

    character = [f["density"], f["pulse"], f["dynamics"], f["loudness"], f"{f['brightness']} timbre"]
    if f["percussive"]:
        character.append("percussion-forward")
    prompt = build_prompt(tonic, mode, bpm, f["duration_sec"], character, palette)

    warnings = []
    if key_source == "measured" and (f["key_confidence"] or 0) < 0.5:
        warnings.append(f"key '{f['key']}' measured at low confidence {f['key_confidence']}; "
                        "pass key= from the cue sheet")
    return {"prompt": prompt, "targets": {"key": f"{tonic} {mode}", "tempo_bpm": bpm,
                                          "duration_sec": f["duration_sec"]},
            "key_source": key_source, "facts": f, "warnings": warnings,
            "validity": rep.get("validity", {}).get("summary")}


def _pc(name: str) -> int:
    return PITCH_CLASSES.index(name)


def key_correction(target: str, measured: str) -> dict:
    """Smallest transposition taking `measured` onto `target`.

    Same mode: semitones between tonics. Different mode: also report whether
    `measured` is the relative key (same notes — no transpose needed, just a
    different centre), which a transpose cannot fix.
    """
    t_tonic, t_mode = target.split()[0], target.split()[1].lower()
    m_tonic, m_mode = measured.split()[0], measured.split()[1].lower()
    st = (_pc(t_tonic) - _pc(m_tonic)) % 12
    if st > 6:
        st -= 12
    relative = False
    if t_mode != m_mode:
        rel = (_pc(m_tonic) + (3 if m_mode == "minor" else -3)) % 12
        relative = rel == _pc(t_tonic)
    return {"semitones": st if t_mode == m_mode else None,
            "same_mode": t_mode == m_mode, "relative_key": relative}


def check_generation(path: str, target_key: str, target_bpm: float,
                     tolerance_bpm: float = 3.0) -> dict:
    """Did the generated audio obey key and tempo? If not, what's the fix?

    Tolerance is 3 bpm because the tempo tracker works on a coarse grid: a
    synthetic track at exactly 120 bpm measures 117.5. A tighter tolerance
    would flag correct audio as wrong.
    """
    from .analysis import analyze

    rep = analyze(path, include_structure=False)
    m_key = rep["harmony"].get("name", "unknown")
    m_bpm = float(rep["rhythm"]["tempo_bpm"])

    # tempo trackers often lock to half or double time; accept those as matches
    candidates = [m_bpm, m_bpm / 2, m_bpm * 2]
    best = min(candidates, key=lambda b: abs(b - target_bpm))
    tempo_ok = abs(best - target_bpm) <= tolerance_bpm
    tempo_pct = round(100.0 * (target_bpm / best - 1.0), 2)

    key_ok = m_key.lower() == target_key.lower()
    corr = key_correction(target_key, m_key) if m_key != "unknown" else None

    fixes, clean = [], True
    if not key_ok and corr:
        if corr["same_mode"]:
            fixes.append(f"transpose {corr['semitones']:+d} semitones")
            clean &= abs(corr["semitones"]) <= MAX_CLEAN_SEMITONES
        elif corr["relative_key"]:
            fixes.append("relative key (same notes, other centre) — usable, or regenerate")
        else:
            fixes.append("wrong mode — regenerate")
            clean = False
    if not tempo_ok:
        fixes.append(f"warp {tempo_pct:+.1f}%")
        clean &= abs(tempo_pct) <= MAX_CLEAN_TEMPO_PCT

    verdict = "matches" if key_ok and tempo_ok else ("fixable" if clean else "regenerate")
    return {"verdict": verdict, "measured_key": m_key,
            "key_confidence": rep["harmony"].get("confidence"),
            "measured_bpm": round(m_bpm, 1), "target_key": target_key,
            "target_bpm": target_bpm, "key_ok": key_ok, "tempo_ok": tempo_ok,
            "fixes": fixes, "integrated_lufs": rep["dynamics"].get("integrated_lufs")}


if __name__ == "__main__":  # python -m shema.prompting REF.wav [--key "A major"] [--bpm 129]
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--key"); ap.add_argument("--bpm", type=float)
    ap.add_argument("--palette")
    ap.add_argument("--check", action="store_true",
                    help="treat PATH as a generated file and check it against --key/--bpm")
    a = ap.parse_args()
    if a.check:
        print(json.dumps(check_generation(a.path, a.key, a.bpm), indent=2))
    else:
        print(json.dumps(prompt_from_reference(a.path, palette=a.palette, key=a.key,
                                               tempo_bpm=a.bpm), indent=2, default=str))
