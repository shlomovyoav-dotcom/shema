"""Core perceptual feature extraction (rhythm, dynamics, timbre, energy)."""

from __future__ import annotations

import numpy as np

HOP = 512


def rhythm(y: np.ndarray, sr: int) -> dict:
    import librosa

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])

    stability = None
    if len(beat_times) > 3:
        ibis = np.diff(beat_times)
        stability = round(float(1.0 - min(1.0, np.std(ibis) / (np.mean(ibis) + 1e-9))), 3)

    return {
        "tempo_bpm": round(tempo, 1),
        "n_beats": int(len(beat_times)),
        "beat_stability": stability,  # 1.0 = metronomic, lower = loose/rubato
        "meter_estimate": _meter_estimate(onset_env, beats),
        "onset_density_per_sec": round(
            float(len(librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=HOP))
                  / (len(y) / sr)), 3),
        "_beat_frames": beats,
        "_beat_times": beat_times,
        "_onset_env": onset_env,
    }


def _meter_estimate(onset_env: np.ndarray, beat_frames: np.ndarray) -> dict:
    """Crude 3-vs-4 grouping test: accent periodicity of beat-level onset strength."""
    if len(beat_frames) < 12:
        return {"beats_per_bar": 4, "confidence": 0.0}
    strengths = np.array([
        onset_env[f] if f < len(onset_env) else 0.0 for f in beat_frames
    ])
    strengths = strengths - strengths.mean()
    scores = {}
    for period in (3, 4):
        acc = 0.0
        for phase in range(period):
            acc = max(acc, float(strengths[phase::period].mean()))
        scores[period] = acc
    best = max(scores, key=scores.get)
    total = abs(scores[3]) + abs(scores[4]) + 1e-9
    return {
        "beats_per_bar": int(best),
        "confidence": round(abs(scores[best] - scores[7 - best]) / total, 3),
    }


def dynamics(y: np.ndarray, sr: int) -> dict:
    import librosa

    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    db = librosa.amplitude_to_db(rms + 1e-9)
    loudness = None
    try:
        import pyloudnorm

        meter = pyloudnorm.Meter(sr)
        loudness = round(float(meter.integrated_loudness(y.astype(np.float64))), 2)
    except Exception:  # noqa: BLE001 - loudness is best-effort
        pass
    return {
        "integrated_lufs": loudness,
        "rms_db_mean": round(float(db.mean()), 2),
        "dynamic_range_db": round(float(np.percentile(db, 95) - np.percentile(db, 10)), 2),
        "crest_factor_db": round(
            float(librosa.amplitude_to_db(np.array([np.abs(y).max() + 1e-9]))[0] - db.mean()), 2),
        "_rms": rms,
    }


def timbre(y: np.ndarray, sr: int) -> dict:
    import librosa

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=HOP)[0]
    flatness = librosa.feature.spectral_flatness(y=y, hop_length=HOP)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=HOP)[0]
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=HOP)

    y_harm, y_perc = librosa.effects.hpss(y)
    harm_e = float(np.mean(y_harm**2)) + 1e-12
    perc_e = float(np.mean(y_perc**2)) + 1e-12

    return {
        "spectral_centroid_hz": round(float(centroid.mean()), 1),
        "spectral_rolloff_hz": round(float(rolloff.mean()), 1),
        "spectral_bandwidth_hz": round(float(bandwidth.mean()), 1),
        "spectral_flatness": round(float(flatness.mean()), 4),
        "zero_crossing_rate": round(float(zcr.mean()), 4),
        "percussive_ratio": round(perc_e / (harm_e + perc_e), 3),
        "mfcc_mean": [round(float(v), 2) for v in mfcc.mean(axis=1)],
        "_y_harm": y_harm,
    }


def chromagram(y_harm: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    return librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=HOP)


def beat_sync(
    feature: np.ndarray, beat_frames: np.ndarray, sr: int
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate a framewise feature per beat interval.

    Returns (synced (d, n_intervals), boundary_times (n_intervals + 1,)).
    """
    import librosa

    n = feature.shape[1]
    if len(beat_frames) < 2:
        return (
            feature.mean(axis=1, keepdims=True),
            np.array([0.0, n * HOP / sr]),
        )
    frames = librosa.util.fix_frames(np.asarray(beat_frames), x_min=0, x_max=n)
    synced = librosa.util.sync(feature, frames, aggregate=np.median, pad=False)
    times = librosa.frames_to_time(frames, sr=sr, hop_length=HOP)
    return synced, times
