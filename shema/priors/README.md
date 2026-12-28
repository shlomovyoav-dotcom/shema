# Idiom priors — the part nobody else has

A transcriber hears a note inside a band and gets a shortlist: the right pitch,
its octave, its fifth, a neighbour a semitone away. On clean solo piano the top
guess is usually right. On a horn buried in a quintet it often isn't — and that
is precisely where every published system falls apart.

A musician doesn't resolve that acoustically. They resolve it by knowing the
player. This package does the same thing.

```
idiom.py       fit_idiom()   — learn a player's habits from transcriptions they trust
               decode()      — Viterbi over the shortlist, conditioned on those habits
               fit_strength()— how far to trust the prior, fitted on their own held-out takes
audio.py       synthetic players, rendered into a band, plus a real CQT front-end
experiment.py  the three-condition test, with its own capability check
```

An idiom holds four transposition-invariant things, so the same line in three
keys counts as one habit and a small personal corpus is enough:

- **degrees** — which scale degrees this player lives on
- **motion** — P(next interval | previous interval), the shape of a line
- **register** — where on the instrument they sit
- **rate** — notes per beat

`Idiom.describe()` prints it in words a musician can check and argue with. A
prior you can't read is a prior you can't correct.

## Run it

```bash
pip install librosa numpy scipy mir_eval
python -m shema.priors.experiment      # ~10 min, writes priors_experiment.json
```

## What it measured

5 players x 4 sessions, each session in its own key, tempo, timbre, band level
and noise, each with a freshly improvised line. Priors are never fitted on the
notes they are tested on.

| condition | note F1 | delta vs cold | 95% CI |
|---|---|---|---|
| cold — the front-end's own answer | 0.465 | — | — |
| decoded with **other players'** idioms | 0.716 | +0.251 | [0.176, 0.327] |
| decoded with the player's **own** idiom | 0.897 | +0.431 | [0.350, 0.508] |

own vs other players: **+0.180**, CI [0.115, 0.255] — clear of zero.

Generic musical priors help. The player's own helps more than twice as much.
That gap is the entire product thesis, and it is the number that had never been
measured.

## Why the generalization condition is in there

It is the control. If both conditions improved equally, the setup would just be
rewarding "any prior at all" and the word *yours* would mean nothing. Running
only the flattering condition is how the 0.84 -> 0.99 number happened.

## What this is not

- **Synthetic audio.** Rendered horns over a rendered band, not a 1961 quintet.
- **Pitch only.** Onsets are supplied to the front-end, so this measures whether
  the idiom picks the right pitch from an ambiguous shortlist. It says nothing
  about rhythm.
- **A chosen difficulty.** The band level and noise were set until the right
  answer sat in the shortlist but not on top 50% of the time. That regime was
  chosen, not discovered — but it is the regime the product exists for. Quiet
  the band and the front-end is right on its own; break the onsets and nothing
  is recoverable. The experiment prints its own shortlist statistics and oracle
  ceiling first, so you can always see whether it was capable of answering.

## The prediction to falsify

On real recordings from the Weimar Jazz Database (`shema/eval/wjd.py`), the
same ordering should hold — cold < generic < personal — at a smaller margin.
If the ordering holds, the moat is real. If personal and generic come out
level, the moat is "we have priors", which anyone can copy in a month.
