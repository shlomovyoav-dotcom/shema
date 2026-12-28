"""Players, audio, and a real acoustic front-end.

Everything the front-end sees is rendered audio with a band playing over the
soloist, so the pitch confusions it makes are the confusions a transcriber
actually makes: octaves, fifths, semitone neighbours, notes swallowed by a
piano voicing. Nothing is handed to it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SR = 22050


# ------------------------------------------------------------------- players
@dataclass
class Player:
    """A soloist with habits. Distinct scale, distinct motion, distinct register.

    These are the four things `fit_idiom` recovers, so a player whose habits
    genuinely constrain the space is a player a prior can help with — and a
    player who plays uniformly at random is one it cannot. Both are represented
    below on purpose.
    """
    name: str
    degrees: list          # scale degrees used, relative to tonic
    degree_w: list         # how often each
    steps: list            # preferred melodic motions, semitones
    step_w: list
    lo: int                # register floor / ceiling in MIDI
    hi: int
    brightness: float      # spectral tilt of the horn
    vibrato: float         # cents


PLAYERS = [
    Player("sheets",  [0, 2, 3, 5, 7, 9, 10], [3, 2, 4, 3, 4, 2, 3],
           [1, 2, -1, -2, 3, -3, 5], [5, 5, 5, 5, 2, 2, 1], 58, 82, 0.62, 22),
    Player("blues",   [0, 3, 5, 6, 7, 10],    [5, 4, 3, 2, 4, 3],
           [-1, 0, 1, 3, -3, -5, 7], [4, 3, 4, 3, 3, 2, 1], 52, 74, 0.42, 38),
    Player("bebop",   [0, 2, 4, 5, 7, 9, 11], [3, 2, 3, 2, 4, 2, 2],
           [-1, -2, 1, 2, -4, 4, -7], [5, 4, 4, 4, 2, 2, 1], 55, 79, 0.55, 14),
    Player("modal",   [0, 2, 3, 5, 7, 9],     [4, 2, 4, 2, 4, 2],
           [2, -2, 5, -5, 7, -7, 0], [4, 4, 3, 3, 2, 2, 2], 54, 78, 0.50, 26),
    Player("random",  list(range(12)),        [1] * 12,
           list(range(-7, 8)), [1] * 15,      50, 84, 0.50, 18),
]


def improvise(player: Player, tonic_pc: int, n: int, rng: np.random.Generator) -> list[int]:
    """Generate a line in this player's idiom. Sessions call this fresh, so the
    notes the priors are fitted on are never the notes they are tested on."""
    dw = np.asarray(player.degree_w, dtype=float); dw /= dw.sum()
    sw = np.asarray(player.step_w, dtype=float);  sw /= sw.sum()
    allowed = {(tonic_pc + d) % 12 for d in player.degrees}
    mid = (player.lo + player.hi) // 2
    cur = min(player.hi, max(player.lo,
              mid + int(rng.choice(player.degrees, p=dw))))
    out = [cur]
    for _ in range(n - 1):
        for _try in range(14):
            cand = cur + int(rng.choice(player.steps, p=sw))
            if player.lo <= cand <= player.hi and cand % 12 in allowed:
                cur = cand
                break
        else:                                   # forced back into range
            cur = int(np.clip(cur + int(rng.choice([-1, 1])), player.lo, player.hi))
        out.append(cur)
    return out


# -------------------------------------------------------------------- render
@dataclass
class Session:
    """One recording. Different key, tempo, timbre, band and noise from the
    player's other sessions — so priors cannot transfer through the acoustics."""
    tonic_pc: int
    bpm: float
    backing_db: float
    noise_db: float
    bright_shift: float
    seed: int


def _tone(f0, dur, sr, harmonics, bright, vib_cents, rng):
    n = int(dur * sr)
    t = np.arange(n) / sr
    vib = 1.0 + (vib_cents / 1200.0) * np.sin(2 * np.pi * 5.4 * t) * np.log(2)
    x = np.zeros(n)
    for h in range(1, harmonics + 1):
        amp = (1.0 / h) ** (1.0 + 2.4 * (1.0 - bright))
        x += amp * np.sin(2 * np.pi * f0 * h * t * vib + rng.uniform(0, 6.28))
    env = np.minimum(1.0, np.arange(n) / max(1, int(0.012 * sr)))
    env *= np.minimum(1.0, (n - np.arange(n)) / max(1, int(0.03 * sr)))
    return x * env / (np.abs(x).max() + 1e-9)


def render(player: Player, pitches: list[int], sess: Session, sr: int = SR):
    """Render the solo over a rhythm section. Returns (audio, true_notes)."""
    rng = np.random.default_rng(sess.seed)
    beat = 60.0 / sess.bpm
    durs = rng.choice([beat / 2, beat / 2, beat / 2, beat, beat / 4],
                      size=len(pitches))
    onsets = np.concatenate([[0.0], np.cumsum(durs)[:-1]])
    total = float(onsets[-1] + durs[-1] + 0.6)
    audio = np.zeros(int(total * sr))

    # soloist
    notes = []
    for p, on, du in zip(pitches, onsets, durs):
        f0 = 440.0 * 2 ** ((p - 69) / 12)
        seg = _tone(f0, du * 0.85, sr, 9,
                    np.clip(player.brightness + sess.bright_shift, 0.2, 0.9),
                    player.vibrato, rng)
        i = int(on * sr)
        m = min(len(seg), len(audio) - i)
        if m > 0:
            audio[i:i + m] += seg[:m]
        notes.append((float(on), float(on + du * 0.85), int(p)))

    # rhythm section: a comping voicing every two beats plus a walking bass
    back = np.zeros_like(audio)
    chord_degrees = [0, 3, 7, 10]
    bar = 0
    t = 0.0
    while t < total - 0.4:
        root = (sess.tonic_pc + [0, 5, 7, 5][bar % 4]) % 12
        voicing = [60 + root + d for d in chord_degrees] + [55 + root]
        for p in voicing:
            f0 = 440.0 * 2 ** ((p - 69) / 12)
            seg = _tone(f0, 1.6 * beat, sr, 6, 0.35, 4, rng) * 0.5
            i = int(t * sr)
            m = min(len(seg), len(back) - i)
            if m > 0:
                back[i:i + m] += seg[:m]
        for b in range(2):                      # walking bass, one per beat
            p = 36 + root + int(rng.choice([0, 3, 5, 7]))
            f0 = 440.0 * 2 ** ((p - 69) / 12)
            seg = _tone(f0, 0.8 * beat, sr, 4, 0.25, 0, rng) * 0.8
            i = int((t + b * beat) * sr)
            m = min(len(seg), len(back) - i)
            if m > 0:
                back[i:i + m] += seg[:m]
        t += 2 * beat
        bar += 1

    audio /= (np.abs(audio).max() + 1e-9)
    back /= (np.abs(back).max() + 1e-9)
    audio = audio + back * (10 ** (sess.backing_db / 20))
    audio += rng.normal(0, 10 ** (sess.noise_db / 20), size=audio.shape)
    return (audio / (np.abs(audio).max() + 1e-9)).astype(np.float32), notes


# ------------------------------------------------------------------ frontend
def frontend(audio, sr: int = SR, n_cand: int = 5, fmin_midi: int = 36,
             n_bins: int = 60, onsets_given=None):
    """Real acoustic front-end: CQT salience, onset-segmented, top-k per slot.

    Deliberately not clever. It is a stand-in for whatever polyphonic engine
    Shema runs, and its job in this experiment is only to be *ambiguous in the
    way real engines are ambiguous* — octaves, fifths, neighbours, notes masked
    by the piano.

    Returns (slots, candidates) where slots are (onset, offset) and
    candidates[i] is [(midi, log-prob), ...] sorted best first.
    """
    import librosa

    fmin = librosa.midi_to_hz(fmin_midi)
    C = np.abs(librosa.cqt(y=audio, sr=sr, fmin=fmin, n_bins=n_bins,
                           bins_per_octave=12, hop_length=256))
    times = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=256)

    if onsets_given is not None:
        # Segmentation supplied (in the real system, by the polyphonic engine).
        # This scopes the question to pitch disambiguation, which is the only
        # thing a re-ranking prior can affect at all.
        onsets = np.asarray(onsets_given, dtype=float)
    else:
        onset_f = librosa.onset.onset_detect(y=audio, sr=sr, hop_length=256,
                                             backtrack=True, units="frames")
        if len(onset_f) < 2:
            return [], []
        onsets = librosa.frames_to_time(onset_f, sr=sr, hop_length=256)
    ends = np.append(onsets[1:], times[-1])

    slots, cands = [], []
    for on, off in zip(onsets, ends):
        a, b = np.searchsorted(times, on), np.searchsorted(times, max(off, on + 0.03))
        if b - a < 2:
            continue
        # median across the slot, then subtract a smooth spectral floor so the
        # comping does not simply dominate every frame
        sal = np.median(C[:, a:b], axis=1)
        floor = np.convolve(sal, np.ones(9) / 9, mode="same")
        sal = np.maximum(sal - 0.85 * floor, 1e-6)
        idx = np.argsort(-sal)[:n_cand]
        p = sal[idx] / sal[idx].sum()
        slots.append((float(on), float(off)))
        cands.append([(int(fmin_midi + i), float(np.log(max(pi, 1e-9))))
                      for i, pi in zip(idx, p)])
    return slots, cands
