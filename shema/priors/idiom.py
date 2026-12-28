"""Idiom priors — the thing nobody else has.

A transcriber hears a note and gets a set of candidates: the right pitch, its
octave, its fifth, a neighbour a semitone away. On clean solo piano the top
candidate is usually right. On a saxophone buried in a 1961 quintet it often
isn't, and every published system degrades exactly there.

A musician doesn't resolve that ambiguity acoustically. They resolve it by
knowing the player: this soloist lives in these degrees, moves in these
intervals, sits in this register. Feed that knowledge back into the decoder and
the ambiguous cases stop being coin flips.

That is the whole product. Not "AI that hears music" — a listener that has
heard *you* before.

An Idiom holds four things, all transposition-invariant so they survive a
change of key:

  degrees   — how often each scale degree is played, relative to the tonic
  motion    — P(next interval | previous interval), the shape of a line
  register  — where on the instrument this player lives
  rate      — notes per beat, which governs how much to expect at all

Nothing here is learned from audio. It is learned from transcriptions the
musician already trusts — their own charts, their teacher's, the Omnibook they
copied out by hand at nineteen.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, field

import numpy as np

IV_MIN, IV_MAX = -14, 14          # melodic intervals we model, in semitones
N_IV = IV_MAX - IV_MIN + 1
IV_ZERO = -IV_MIN                 # index of interval 0


def _norm_log(counts: np.ndarray, k: float = 0.6) -> np.ndarray:
    """Add-k smoothed log probability. k>0 so an unseen move is unlikely, not
    impossible — a player who never played a tritone leap has not promised
    never to."""
    p = counts + k
    p = p / p.sum(axis=-1, keepdims=True)
    return np.log(p)


@dataclass
class Idiom:
    name: str
    degrees_logp: list          # 12, indexed by (pitch - tonic) % 12
    motion_logp: list           # N_IV x N_IV, P(next iv | prev iv)
    register_mean: float
    register_sd: float
    notes_per_beat: float
    n_notes_fitted: int
    sources: list = field(default_factory=list)

    # ---------------------------------------------------------------- scoring
    def degree_score(self, midi: int, tonic_pc: int) -> float:
        return self.degrees_logp[int(round(midi - tonic_pc)) % 12]

    def motion_score(self, prev_iv: int | None, iv: int) -> float:
        j = int(np.clip(iv - IV_MIN, 0, N_IV - 1))
        if prev_iv is None:
            row = np.asarray(self.motion_logp).mean(axis=0)
            return float(row[j])
        i = int(np.clip(prev_iv - IV_MIN, 0, N_IV - 1))
        return float(self.motion_logp[i][j])

    def register_score(self, midi: int) -> float:
        z = (midi - self.register_mean) / max(1e-6, self.register_sd)
        return -0.5 * z * z

    # ------------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f)

    @staticmethod
    def load(path: str) -> "Idiom":
        with open(path) as f:
            return Idiom(**json.load(f))

    def describe(self) -> str:
        """What the profile actually says, in words a musician can check.

        This matters as much as the decoding: a prior the player cannot read is
        a prior they cannot correct.
        """
        names = ["1", "b2", "2", "b3", "3", "4", "b5", "5", "b6", "6", "b7", "7"]
        d = np.exp(np.asarray(self.degrees_logp))
        top = np.argsort(-d)[:5]
        mot = np.exp(np.asarray(self.motion_logp)).mean(axis=0)
        moves = np.argsort(-mot)[:4] + IV_MIN
        step = float(mot[IV_ZERO - 2:IV_ZERO + 3].sum())
        return (
            f"{self.name}: lives on {', '.join(names[i] for i in top)}; "
            f"moves mostly by {', '.join(f'{m:+d}' for m in moves if m != 0)}; "
            f"{step:.0%} of motion is stepwise or repeated; "
            f"register {self.register_mean:.0f} ± {self.register_sd:.0f} MIDI; "
            f"{self.notes_per_beat:.2f} notes/beat "
            f"(fitted on {self.n_notes_fitted} notes)"
        )


# ------------------------------------------------------------------- fitting
def fit_idiom(name: str, solos, k: float = 0.6) -> Idiom:
    """Fit from trusted transcriptions.

    `solos` is a list of dicts: {"notes": [(onset, offset, midi), ...],
                                 "tonic_pc": int, "beat_sec": float,
                                 "source": str}
    Transposition invariance comes from folding pitch against `tonic_pc` and
    from modelling intervals rather than pitches: the same line in three keys
    counts as one habit, which is the whole reason a small personal corpus is
    enough.
    """
    deg = np.zeros(12)
    mot = np.zeros((N_IV, N_IV))
    regs, beats, n_notes, sources = [], [], 0, []

    for s in solos:
        notes = sorted(s["notes"], key=lambda n: n[0])
        if len(notes) < 3:
            continue
        tonic = int(s.get("tonic_pc", 0))
        pitches = [int(round(n[2])) for n in notes]
        for p in pitches:
            deg[(p - tonic) % 12] += 1
            regs.append(p)
        ivs = [int(np.clip(b - a, IV_MIN, IV_MAX)) for a, b in zip(pitches, pitches[1:])]
        for a, b in zip(ivs, ivs[1:]):
            mot[a - IV_MIN, b - IV_MIN] += 1
        span = notes[-1][1] - notes[0][0]
        bs = float(s.get("beat_sec", 0.5))
        if span > 0 and bs > 0:
            beats.append(len(notes) / (span / bs))
        n_notes += len(notes)
        sources.append(s.get("source", ""))

    if n_notes == 0:
        raise ValueError("no usable transcriptions — an idiom cannot be fitted "
                         "from nothing, and a uniform prior is not an idiom")

    regs = np.asarray(regs, dtype=float)
    return Idiom(
        name=name,
        degrees_logp=_norm_log(deg, k).tolist(),
        motion_logp=_norm_log(mot, k).tolist(),
        register_mean=float(regs.mean()),
        register_sd=float(max(2.0, regs.std())),
        notes_per_beat=float(np.mean(beats)) if beats else 1.0,
        n_notes_fitted=int(n_notes),
        sources=[s for s in sources if s],
    )


def uniform_idiom(name: str = "cold") -> Idiom:
    """The no-knowledge baseline: every degree, every move, every register
    equally likely. Decoding against this is exactly the acoustic front-end's
    own answer, which is what every other transcriber ships."""
    return Idiom(
        name=name,
        degrees_logp=(np.zeros(12) - math.log(12)).tolist(),
        motion_logp=(np.zeros((N_IV, N_IV)) - math.log(N_IV)).tolist(),
        register_mean=64.0, register_sd=1e6,
        notes_per_beat=1.0, n_notes_fitted=0,
    )


# ------------------------------------------------------------------ decoding
def decode(
    candidates: list[list[tuple[int, float]]],
    idiom: Idiom,
    tonic_pc: int,
    strength: float = 0.35,
) -> list[int]:
    """Viterbi over note slots.

    `candidates[i]` is the front-end's shortlist for slot i as
    (midi, log-probability). `strength` is how far the idiom is allowed to
    move the acoustic answer; at 0 this is exactly argmax of the acoustic
    evidence, which is what every other transcriber ships.

    `strength` is not a taste parameter. It is fitted per player on that
    player's own held-out material by `fit_strength`, and the grid includes 0 —
    so a player whose habits carry no information gets a prior that does
    nothing, discovered rather than assumed.
    """
    w_degree, w_motion, w_register = 0.9 * strength, 1.1 * strength, 0.35 * strength
    w_acoustic = 1.0
    if not candidates:
        return []
    n = len(candidates)
    # state = (candidate index, previous interval bucket)
    prev_scores: dict[tuple[int, int | None], float] = {}
    back: list[dict] = [dict() for _ in range(n)]

    for ci, (midi, alp) in enumerate(candidates[0]):
        s = w_acoustic * alp + w_degree * idiom.degree_score(midi, tonic_pc) \
            + w_register * idiom.register_score(midi)
        prev_scores[(ci, None)] = s

    for i in range(1, n):
        cur: dict[tuple[int, int | None], float] = {}
        for cj, (midi, alp) in enumerate(candidates[i]):
            base = w_acoustic * alp \
                + w_degree * idiom.degree_score(midi, tonic_pc) \
                + w_register * idiom.register_score(midi)
            best, best_state = -1e18, None
            for (ci, piv), sc in prev_scores.items():
                pm = candidates[i - 1][ci][0]
                iv = int(np.clip(midi - pm, IV_MIN, IV_MAX))
                tot = sc + w_motion * idiom.motion_score(piv, iv)
                if tot > best:
                    best, best_state, best_iv = tot, (ci, piv), iv
            cur[(cj, best_iv)] = best + base
            back[i][(cj, best_iv)] = best_state
        prev_scores = cur

    state = max(prev_scores, key=prev_scores.get)
    path = [state]
    for i in range(n - 1, 0, -1):
        state = back[i][state]
        path.append(state)
    path.reverse()
    return [candidates[i][st[0]][0] for i, st in enumerate(path)]


# ------------------------------------------------------------ strength fitting
STRENGTH_GRID = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5)


def fit_strength(fit_solos, score_fn, grid=STRENGTH_GRID, k: float = 0.6):
    """Choose how far to trust the idiom, using only the player's own fit data.

    `fit_solos` is a list of dicts with keys: notes, tonic_pc, beat_sec,
    source, candidates, slots. For each candidate strength, every fit solo is
    decoded with an idiom fitted on the *other* fit solos and scored by
    `score_fn(slots, pitches, ref_notes) -> float`. The best strength wins.

    Two properties matter. The grid contains 0, so the method can always
    decline to use the prior; and the idiom used to score a fit solo never
    saw that solo, so the chosen strength is not fitted to itself.
    """
    if len(fit_solos) < 2:
        return 0.0, {}
    curve = {}
    for lam in grid:
        scores = []
        for i, held in enumerate(fit_solos):
            others = [s for j, s in enumerate(fit_solos) if j != i]
            try:
                idi = fit_idiom("inner", others, k=k)
            except ValueError:
                continue
            est = decode(held["candidates"], idi, held["tonic_pc"], strength=lam)
            scores.append(score_fn(held["slots"], est, held["notes"]))
        if scores:
            curve[lam] = float(sum(scores) / len(scores))
    if not curve:
        return 0.0, {}
    best = max(curve, key=curve.get)
    return best, curve
