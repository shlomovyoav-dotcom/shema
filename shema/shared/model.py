"""The shared ear, in numpy. Twin of ``app/web/train/engine.js`` (same features, same objective).

A lesson is a list of ``[24 ints 0-99, class]``: pooled treble and bass pitch-class energy for one chord,
and the chord the musician says it was. No audio, title, time or order is in it.

``shared_model`` fits on everyone but releases the result only when it beats the base weights on people it was
not fitted on. The base weights come from synthetic chords (``training/shared/make_base.js``), so neither they
nor anything fitted here carries the non-commercial terms of ``chordnet``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

QUALITIES = ["maj", "7", "maj7", "m", "m7", "m7b5", "dim", "sus4"]
SUFFIX = ["", "7", "maj7", "m", "m7", "m7b5", "dim", "sus4"]
NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
SR, N_FFT, HOP = 22050, 8192, 2048
DIM, NC = 24, 96
PERSON_CAP, PRIOR, MIN_PEOPLE = 80, 0.3, 5


def base_weights() -> np.ndarray:
    return np.array(json.loads((Path(__file__).parent / "base.json").read_text())["weights"])


def label(k: int) -> str:
    return NAMES[k % 12] + SUFFIX[k // 12]


def parse_chord(s: str) -> int:
    """"Bb-7" -> class, or -1 for a quality the model does not have. Twin of ``parseChord`` in engine.js."""
    m = re.match(r"^([A-Ga-g])([#b♯♭]?)([^/]*)(/.*)?$", s.strip())
    if not m:
        return -1
    root = ({"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m[1].upper()] + {"": 0, "#": 1, "♯": 1}.get(m[2], -1)) % 12
    q = re.sub(r"[()\s]", "", m[3]).replace("♭", "b").replace("♯", "#")
    q = re.sub(r"Δ|\^|Maj|MAJ|^M(?=[79]|$)|^j7", "maj", q)
    q = re.sub(r"°|^o(?=7|$)", "dim", re.sub(r"ø7?|^h7?$", "m7b5", re.sub(r"^(min|mi|-)", "m", q)))
    if re.search(r"^(maj|6|69|6/9|add9|2|5)?$", q):
        return QUALITIES.index("maj7" if q == "maj" and re.search(r"[Δ^]|7", m[3]) else "maj") * 12 + root
    for pattern, name in ((r"^maj(7|9|11|13)", "maj7"), (r"^m7?b5|^m7-5|^m9b5|^m11b5", "m7b5"), (r"^dim", "dim"), (r"^m(6|69|add9)?$", "m"),
                          (r"^m(7|9|11|13)", "m7"), (r"^(7|9|11|13)?sus", "sus4"), (r"^(7|9|11|13|alt)", "7")):
        if re.search(pattern, q):
            return QUALITIES.index(name) * 12 + root
    return -1


def valid_example(e) -> bool:
    ok = isinstance(e, (list, tuple)) and len(e) == 2 and isinstance(e[0], (list, tuple)) and len(e[0]) == DIM
    return ok and all(type(x) is int and 0 <= x <= 99 for x in e[0]) and type(e[1]) is int and 0 <= e[1] < NC


def _design(V: np.ndarray) -> np.ndarray:
    """(N, 24) -> (N, 12 roots, 25): the inputs as seen from each root, plus a bias."""
    turned = [np.concatenate([np.roll(V[:, :12], -r, 1), np.roll(V[:, 12:], -r, 1), np.ones((len(V), 1))], 1) for r in range(12)]
    return np.stack(turned, 1)


def log_probs(w: np.ndarray, V: np.ndarray) -> np.ndarray:
    z = np.einsum("nrf,qf->nqr", _design(np.atleast_2d(V)), w.reshape(8, DIM + 1)).reshape(-1, NC)
    top = z.max(1, keepdims=True)
    return z - top - np.log(np.exp(z - top).sum(1, keepdims=True))


def _arrays(ex) -> tuple[np.ndarray, np.ndarray]:
    return np.array([e[0] for e in ex], float) / 99, np.array([e[1] for e in ex], int)


def fit(people: list[dict], base: np.ndarray, prior: float = PRIOR) -> np.ndarray:
    """MAP fit pulled toward ``base``. One person counts for at most PERSON_CAP chords."""
    from scipy.optimize import minimize

    people = [p for p in people if p["ex"]]
    if not people:
        return base.copy()
    parts = [_arrays(p["ex"]) for p in people]
    X, y = _design(np.concatenate([v for v, _ in parts])), np.concatenate([k for _, k in parts])
    s = np.concatenate([np.full(len(k), min(1.0, PERSON_CAP / len(k))) for _, k in parts])
    n, idx = len(y), np.arange(len(y))

    def loss(w):
        z = np.einsum("nrf,qf->nqr", X, w.reshape(8, DIM + 1)).reshape(n, NC)
        top = z.max(1, keepdims=True)
        norm = top[:, 0] + np.log(np.exp(z - top).sum(1))
        P = np.exp(z - norm[:, None])
        P[idx, y] -= 1
        g = np.einsum("nqr,nrf->qf", (P * s[:, None]).reshape(n, 8, 12), X).ravel()
        return (s * (norm - z[idx, y])).sum() + prior / 2 * ((w - base) ** 2).sum(), g + prior * (w - base)

    return minimize(loss, base, jac=True, method="L-BFGS-B", options={"maxiter": 200}).x


def accuracy(w: np.ndarray, ex) -> float:
    V, y = _arrays(ex)
    return float((log_probs(w, V).argmax(1) == y).mean())


def shared_model(people: list[dict], base: np.ndarray | None = None) -> dict:
    """``people``: [{id, ex}]. Folds are by person, so nobody is scored by a model that heard them."""
    base = base_weights() if base is None else base
    P = sorted((p for p in people if len(p["ex"]) >= 4), key=lambda p: p["id"])
    out = {"people": len(P), "chords": sum(len(p["ex"]) for p in P), "needed": MIN_PEOPLE, "released": False,
           "weights": base, "candidate": fit(P, base)}
    if len(P) < 2:
        return out
    K = min(8, len(P))
    before, after = np.zeros(len(P)), np.zeros(len(P))
    for k in range(K):
        w = fit([p for i, p in enumerate(P) if i % K != k], base)
        for i in range(k, len(P), K):
            before[i], after[i] = accuracy(base, P[i]["ex"]), accuracy(w, P[i]["ex"])
    lift = after - before
    low = lift.mean() - 2 * lift.std(ddof=1) / np.sqrt(len(P))
    out.update(before=float(before.mean()), after=float(after.mean()), lift=float(lift.mean()), low=float(low))
    out["released"] = bool(len(P) >= MIN_PEOPLE and low > 0)
    if out["released"]:
        out["weights"] = out["candidate"]
    return out


# ------------------------------------------------------------------ hearing
def chroma(y: np.ndarray) -> np.ndarray:
    """(T, 24) from mono audio at 22.05 kHz: interpolated spectral peaks, tuned, split treble / bass."""
    T = len(y) // HOP + 1
    pad = np.concatenate([np.zeros(N_FFT // 2), y, np.zeros(N_FFT)])
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    lo, hi = int(np.ceil(40 * N_FFT / SR)), int(2100 * N_FFT / SR)
    frames = []
    for t in range(T):
        m = np.abs(np.fft.rfft(pad[t * HOP: t * HOP + N_FFT] * win))
        k = np.arange(lo, hi + 1)
        top = m[k].max()
        k = k[(m[k] >= top * 0.01) & (m[k] > m[k - 1]) & (m[k] >= m[k + 1])] if top > 1e-3 else k[:0]
        a, b, c = np.log(m[k - 1] + 1e-12), np.log(m[k] + 1e-300), np.log(m[k + 1] + 1e-12)
        den = a - 2 * b + c
        f = (k + np.where(den != 0, 0.5 * (a - c) / np.where(den == 0, 1, den), 0)) * SR / N_FFT
        frames.append((69 + 12 * np.log2(f / 440), np.sqrt(m[k])))
    p, g = np.concatenate([f[0] for f in frames]), np.concatenate([f[1] for f in frames])
    tun = float(np.angle((g * np.exp(2j * np.pi * p))[p > 45].sum()) / (2 * np.pi)) if len(p) else 0.0
    out = np.zeros((T, DIM))
    for t, (p, g) in enumerate(frames):
        p = p - tun
        low = np.floor(p).astype(int)
        f = p - low
        for half, gain in ((0, np.clip((p - 48) / 6, 0, 1)), (12, np.clip((57 - p) / 9, 0, 1))):
            np.add.at(out[t], half + low % 12, g * (1 - f) * gain)
            np.add.at(out[t], half + (low + 1) % 12, g * f * gain)
    return out


def pool(ch: np.ndarray, t0: float, t1: float) -> np.ndarray:
    a = min(len(ch) - 1, int(np.floor(t0 * SR / HOP + 0.5)))
    v = ch[a: max(a + 1, int(np.floor(t1 * SR / HOP + 0.5)))].sum(0)
    for o in (0, 12):
        n = np.linalg.norm(v[o:o + 12])
        v[o:o + 12] = v[o:o + 12] / n if n > 1e-9 else 0
    return v


def hear(y: np.ndarray, times: np.ndarray, w: np.ndarray, hold: float = 2.0) -> list[dict]:
    """Chords over consecutive windows ``times[i]..times[i+1]``; a change costs ``hold`` nats."""
    if len(times) < 2:
        return []
    ch = chroma(y)
    L = log_probs(w, np.array([pool(ch, a, b) for a, b in zip(times[:-1], times[1:])]))
    d, back = L[0], []
    for row in L[1:]:
        j = int(d.argmax())
        stay = d >= d[j] - hold
        back.append(np.where(stay, np.arange(NC), j))
        d = np.where(stay, d, d[j] - hold) + row
    path = [int(d.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    out: list[dict] = []
    for i, k in enumerate(reversed(path)):
        if out and out[-1]["k"] == k:
            out[-1]["end"] = round(float(times[i + 1]), 3)
            out[-1]["_p"].append(L[i, k])
        else:
            out.append({"k": k, "chord": label(k), "start": round(float(times[i]), 3), "end": round(float(times[i + 1]), 3), "_p": [L[i, k]]})
    for e in out:
        e["confidence"] = round(float(np.exp(np.mean(e.pop("_p")))), 3)
        del e["k"]
    return out
