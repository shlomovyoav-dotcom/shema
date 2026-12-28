"""Do corrections help people the shared model has not heard? Synthetic players only; a hypothesis, not a finding.

Run: python training/shared/simulate.py   (needs node)
Two starting points: the shipped base, and a "textbook" base fitted only on players who play plain voicings.
"""
import json
import subprocess
from pathlib import Path

import numpy as np

from shema.shared import model as M

HERE = Path(__file__).parent


def players(seed, n, chords, kind):
    return json.loads(subprocess.run(["node", str(HERE / "synth.js"), str(seed), str(n), str(chords), kind], capture_output=True, check=True, text=True).stdout)


def spoil(people, share):
    r = np.random.default_rng(3)
    return [dict(p, ex=[[v, int(r.integers(M.NC))] for v, _ in p["ex"]]) if i < share * len(people) else p for i, p in enumerate(people)]


crowd, test = players(5, 40, 40, "odd"), players(9, 40, 32, "odd")
textbook = M.fit(players(1, 40, 48, "plain"), np.zeros(200))
score = lambda w: 100 * np.mean([M.accuracy(w, p["ex"]) for p in test])
for start, base in (("shipped base", M.base_weights()), ("textbook base", textbook)):
    print(f"{start}: {score(base):.1f}% on 40 new players")
    for what, share in (("honest", 0), ("1 in 5 people wrong on everything", 0.2), ("everyone wrong", 1)):
        for n in (5, 10, 20, 40):
            s = M.shared_model(spoil(crowd[:n], share), base)
            print(f"  {what}, {n} people: fitted {score(s['candidate']):.1f}%, gate low {100 * s['low']:+.1f}, released={s['released']}, in use {score(s['weights']):.1f}%")
