/* Shema shared ear: audio -> chroma -> chords, and the fit that learns from corrections.
 *
 * Pure functions, no DOM. The page, the Node tests and the base-weight script all run this file;
 * shema/shared/model.py is the numpy twin (tests/test_shared_model.py keeps the two in step).
 *
 * The model is a transposition-equivariant softmax: 8 qualities x 24 inputs (12 treble + 12 bass
 * pitch classes, measured from the root) + 8 biases. A correction in one key teaches all twelve. */
(function (root, make) {
  if (typeof module === "object" && module.exports) module.exports = make();
  else root.ShemaEngine = make();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const SR = 22050, N_FFT = 8192, HOP = 2048;
  const QUALITIES = ["maj", "7", "maj7", "m", "m7", "m7b5", "dim", "sus4"];
  const SUFFIX = { maj: "", "7": "7", maj7: "maj7", m: "m", m7: "m7", m7b5: "m7b5", dim: "dim", sus4: "sus4" };
  const TONES = { maj: [0, 4, 7], "7": [0, 4, 7, 10], maj7: [0, 4, 7, 11], m: [0, 3, 7], m7: [0, 3, 7, 10],
    m7b5: [0, 3, 6, 10], dim: [0, 3, 6], sus4: [0, 5, 7] };
  const NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
  const NQ = QUALITIES.length, DIM = 24, NP = NQ * (DIM + 1), NC = NQ * 12;
  const PERSON_CAP = 80, PRIOR = 0.3, MIN_PEOPLE = 5;

  const label = (k) => NAMES[k % 12] + SUFFIX[QUALITIES[(k / 12) | 0]];
  const classOf = (rootPc, quality) => QUALITIES.indexOf(quality) * 12 + rootPc;

  // ---------------------------------------------------------------- FFT
  const plans = {};
  function plan(n) {
    if (plans[n]) return plans[n];
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2), rev = new Uint32Array(n), win = new Float64Array(n);
    for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = Math.sin(2 * Math.PI * i / n); }
    const bits = Math.log2(n);
    for (let i = 0; i < n; i++) {
      let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      rev[i] = r; win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n);
    }
    return plans[n] = { cos, sin, rev, win, re: new Float64Array(n), im: new Float64Array(n) };
  }
  /** Magnitudes of one Hann-windowed frame centred on `centre`; samples outside the signal are 0. */
  function frame(x, centre, n, out) {
    const { cos, sin, rev, win, re, im } = plan(n), a = centre - n / 2;
    for (let i = 0; i < n; i++) { const j = a + i; re[rev[i]] = j >= 0 && j < x.length ? x[j] * win[i] : 0; im[i] = 0; }
    for (let size = 2; size <= n; size *= 2) {
      const h = size / 2, step = n / size;
      for (let s = 0; s < n; s += size) for (let k = 0; k < h; k++) {
        const c = cos[k * step], d = sin[k * step], p = s + k, q = p + h;
        const tr = re[q] * c + im[q] * d, ti = im[q] * c - re[q] * d;
        re[q] = re[p] - tr; im[q] = im[p] - ti; re[p] += tr; im[p] += ti;
      }
    }
    for (let k = 0; k <= n / 2; k++) out[k] = Math.sqrt(re[k] * re[k] + im[k] * im[k]);
    return out;
  }

  // ---------------------------------------------------------------- features
  /** Spectral peaks 40-2100 Hz as [midi pitch, sqrt magnitude], per frame. */
  function peaks(x) {
    const T = Math.floor(x.length / HOP) + 1, mag = new Float64Array(N_FFT / 2 + 1), out = [];
    const lo = Math.ceil(40 * N_FFT / SR), hi = Math.floor(2100 * N_FFT / SR);
    for (let t = 0; t < T; t++) {
      frame(x, t * HOP, N_FFT, mag);
      let top = 0; for (let k = lo; k <= hi; k++) if (mag[k] > top) top = mag[k];
      const row = [];
      if (top > 1e-3) for (let k = lo; k <= hi; k++) {
        const b = mag[k];
        if (b < top * 0.01 || b <= mag[k - 1] || b < mag[k + 1]) continue;
        const la = Math.log(mag[k - 1] + 1e-12), lb = Math.log(b), lc = Math.log(mag[k + 1] + 1e-12), den = la - 2 * lb + lc;
        const f = (k + (den ? 0.5 * (la - lc) / den : 0)) * SR / N_FFT;
        row.push([69 + 12 * Math.log2(f / 440), Math.sqrt(b)]);
      }
      out.push(row);
    }
    return out;
  }
  /** How far the recording sits from A440, in semitones (-0.5..0.5). */
  function tuning(pk) {
    let c = 0, s = 0;
    for (const row of pk) for (const [p, m] of row) if (p > 45) { const a = 2 * Math.PI * p; c += m * Math.cos(a); s += m * Math.sin(a); }
    return c || s ? Math.atan2(s, c) / (2 * Math.PI) : 0;
  }
  /** Per frame: 12 treble + 12 bass pitch classes. The two overlap between C3 and C4 on purpose. */
  function chroma(pk, tun) {
    return pk.map((row) => {
      const v = new Float64Array(DIM);
      for (const [p0, m] of row) {
        const p = p0 - tun, lo = Math.floor(p), f = p - lo, a = ((lo % 12) + 12) % 12, b = (a + 1) % 12;
        const tr = Math.min(1, Math.max(0, (p - 48) / 6)), ba = Math.min(1, Math.max(0, (57 - p) / 9));
        v[a] += m * (1 - f) * tr; v[b] += m * f * tr; v[12 + a] += m * (1 - f) * ba; v[12 + b] += m * f * ba;
      }
      return v;
    });
  }
  /** Mean over [t0,t1) seconds, each half scaled to unit length. */
  function pool(ch, t0, t1) {
    const v = new Float64Array(DIM), a = Math.min(ch.length - 1, Math.round(t0 * SR / HOP)), b = Math.min(ch.length, Math.max(a + 1, Math.round(t1 * SR / HOP)));
    for (let t = a; t < b; t++) for (let i = 0; i < DIM; i++) v[i] += ch[t][i];
    for (const o of [0, 12]) {
      let n = 0; for (let i = 0; i < 12; i++) n += v[o + i] ** 2;
      n = Math.sqrt(n); for (let i = 0; i < 12; i++) v[o + i] = n > 1e-9 ? v[o + i] / n : 0;
    }
    return v;
  }

  // ---------------------------------------------------------------- beats
  function beats(x) {
    const n = 1024, hop = 512, fps = SR / hop, T = Math.floor(x.length / hop) + 1, on = new Float64Array(T);
    let prev = new Float64Array(n / 2 + 1), cur = new Float64Array(n / 2 + 1);
    for (let t = 0; t < T; t++) {
      frame(x, t * hop, n, cur);
      let s = 0; for (let k = 1; k <= n / 2; k++) { cur[k] = Math.log1p(10 * cur[k]); if (t) s += Math.max(0, cur[k] - prev[k]); }
      on[t] = s; [prev, cur] = [cur, prev];
    }
    const w = Math.round(fps), o = on.map((v, i) => { let s = 0, c = 0; for (let j = Math.max(0, i - w); j < Math.min(T, i + w); j++) { s += on[j]; c++; } return Math.max(0, v - s / c); });
    let sd = Math.sqrt(o.reduce((a, b) => a + b * b, 0) / T) || 1; for (let i = 0; i < T; i++) o[i] /= sd;
    let best = 0, lag = Math.round(fps * 0.5);
    for (let L = Math.floor(fps * 60 / 210); L <= Math.ceil(fps * 60 / 50); L++) {
      let s = 0; for (let i = L; i < T; i++) s += o[i] * o[i - L];
      s = s / Math.max(1, T - L) * Math.exp(-0.5 * (Math.log2(60 * fps / L / 110) / 0.9) ** 2);
      if (s > best) { best = s; lag = L; }
    }
    const D = new Float64Array(T), P = new Int32Array(T).fill(-1);
    for (let t = 0; t < T; t++) {
      let m = 0, a = -1;
      for (let j = Math.max(0, t - 2 * lag); j <= t - (lag >> 1); j++) { const s = D[j] - 100 * Math.log((t - j) / lag) ** 2; if (a < 0 || s > m) { m = s; a = j; } }
      D[t] = o[t] + (a >= 0 ? Math.max(0, m) : 0); P[t] = a >= 0 && m > 0 ? a : -1;
    }
    let e = Math.max(0, T - 1 - lag); for (let t = e; t < T; t++) if (D[t] > D[e]) e = t;
    const out = []; for (let t = e; t >= 0; t = P[t]) out.push(t / fps);
    out.reverse();
    const per = lag / fps, end = x.length / SR;
    while (out.length && out[0] - per > -0.05) out.unshift(Math.max(0, out[0] - per));
    while (out.length && out[out.length - 1] + per < end) out.push(out[out.length - 1] + per);
    if (out.length < 2) return { bpm: 60 / per, times: Array.from({ length: Math.ceil(end / per) }, (_, i) => i * per) };
    return { bpm: 60 * (out.length - 1) / (out[out.length - 1] - out[0]), times: out };
  }

  // ---------------------------------------------------------------- model
  /** log P(class | v). class = quality * 12 + root. */
  function logp(w, v) {
    const z = new Float64Array(NC); let top = -Infinity;
    for (let q = 0; q < NQ; q++) for (let r = 0; r < 12; r++) {
      const o = q * (DIM + 1); let s = w[o + DIM];
      for (let i = 0; i < 12; i++) { const j = (i + r) % 12; s += w[o + i] * v[j] + w[o + 12 + i] * v[12 + j]; }
      z[q * 12 + r] = s; if (s > top) top = s;
    }
    let n = 0; for (let k = 0; k < NC; k++) n += Math.exp(z[k] - top);
    n = Math.log(n) + top; for (let k = 0; k < NC; k++) z[k] -= n;
    return z;
  }
  const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  /** `people`: [{id, ex: [[v24, class], ...]}]. MAP fit pulled toward `base`; one person counts for at most PERSON_CAP chords. */
  function fit(people, base, opts) {
    const { iters = 240, prior = PRIOR } = opts || {}, w = Float64Array.from(base), g = new Float64Array(NP), m = new Float64Array(NP), s = new Float64Array(NP);
    const rows = []; let total = 0;
    for (const p of people) { const c = Math.min(1, PERSON_CAP / p.ex.length); for (const e of p.ex) { rows.push([e[0], e[1], c]); total += c; } }
    if (!rows.length) return w;
    for (let it = 1; it <= iters; it++) {
      for (let i = 0; i < NP; i++) g[i] = prior * (w[i] - base[i]) / total;
      for (const [v, y, c] of rows) {
        const lp = logp(w, v);
        for (let q = 0; q < NQ; q++) for (let r = 0; r < 12; r++) {
          const k = q * 12 + r, d = c * (Math.exp(lp[k]) - (k === y ? 1 : 0)) / total, o = q * (DIM + 1);
          if (Math.abs(d) < 1e-9) continue;
          g[o + DIM] += d; for (let i = 0; i < 12; i++) { const j = (i + r) % 12; g[o + i] += d * v[j]; g[o + 12 + i] += d * v[12 + j]; }
        }
      }
      const lr = 0.1 * Math.min(1, 2 * (1 - it / (iters + 1)));
      for (let i = 0; i < NP; i++) {
        m[i] = 0.9 * m[i] + 0.1 * g[i]; s[i] = 0.99 * s[i] + 0.01 * g[i] * g[i];
        w[i] -= lr * (m[i] / (1 - 0.9 ** it)) / (Math.sqrt(s[i] / (1 - 0.99 ** it)) + 1e-6);
      }
    }
    return w;
  }
  const accuracy = (w, ex) => ex.reduce((a, e) => a + (argmax(logp(w, e[0])) === e[1]), 0) / ex.length;
  /** Fit on everyone, but release it only if it beats the base on people it has not heard. */
  function shared(people, base, opts) {
    const P = people.filter((p) => p.ex.length >= 4).slice().sort((a, b) => (a.id < b.id ? -1 : 1));
    const chords = P.reduce((a, p) => a + p.ex.length, 0), out = { people: P.length, chords, needed: MIN_PEOPLE, released: false, weights: Float64Array.from(base), candidate: fit(P, base, opts) };
    if (P.length < 2) return out;
    const K = Math.min(8, P.length), before = [], after = [];
    for (let k = 0; k < K; k++) {
      const w = fit(P.filter((_, i) => i % K !== k), base, opts);
      P.forEach((p, i) => { if (i % K === k) { before.push(accuracy(base, p.ex)); after.push(accuracy(w, p.ex)); } });
    }
    const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length, lift = after.map((a, i) => a - before[i]), d = mean(lift);
    const se = Math.sqrt(lift.reduce((a, v) => a + (v - d) ** 2, 0) / Math.max(1, lift.length - 1) / lift.length);
    Object.assign(out, { before: mean(before), after: mean(after), lift: d, low: d - 2 * se });
    out.released = P.length >= MIN_PEOPLE && out.low > 0;
    if (out.released) out.weights = out.candidate;
    return out;
  }

  // ---------------------------------------------------------------- decoding and charts
  /** Best chord path; each change costs `hold` nats. */
  function decode(rows, hold) {
    const T = rows.length, bp = []; if (!T) return [];
    let d = Float64Array.from(rows[0]);
    for (let t = 1; t < T; t++) {
      const j = argmax(d), sw = d[j] - hold, b = new Int32Array(NC), e = new Float64Array(NC);
      for (let k = 0; k < NC; k++) { if (d[k] >= sw) { b[k] = k; e[k] = d[k]; } else { b[k] = j; e[k] = sw; } e[k] += rows[t][k]; }
      bp.push(b); d = e;
    }
    const path = new Array(T); path[T - 1] = argmax(d);
    for (let t = T - 1; t > 0; t--) path[t - 1] = bp[t - 1][path[t]];
    return path;
  }
  /** "Bb-7" -> class, or -1 when the quality is not one the model has. */
  function parseChord(s) {
    const m = /^([A-Ga-g])([#b♯♭]?)([^/]*)(\/.*)?$/.exec(s.trim()); if (!m) return -1;
    let r = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[m[1].toUpperCase()]; if (m[2] === "#" || m[2] === "♯") r++; else if (m[2]) r--;
    r = (r + 12) % 12;
    const q = m[3].replace(/[()\s]/g, "").replace(/♭/g, "b").replace(/♯/g, "#").replace(/Δ|\^|Maj|MAJ|^M(?=[79]|$)|^j7/g, "maj").replace(/^(min|mi|-)/, "m").replace(/ø7?|^h7?$/g, "m7b5").replace(/°|^o(?=7|$)/g, "dim");
    const is = (re) => re.test(q); let k = null;
    if (is(/^(maj|6|69|6\/9|add9|2|5)?$/)) k = q === "maj" && /[Δ^]|7/.test(m[3]) ? "maj7" : "maj";
    else if (is(/^maj(7|9|11|13)/)) k = "maj7";
    else if (is(/^m7?b5|^m7-5|^m9b5|^m11b5/)) k = "m7b5";
    else if (is(/^dim/)) k = "dim";
    else if (is(/^m(6|69|add9)?$/)) k = "m";
    else if (is(/^m(7|9|11|13)/)) k = "m7";
    else if (is(/^(7|9|11|13)?sus/)) k = "sus4";
    else if (is(/^(7|9|11|13|alt)/)) k = "7";
    return k ? classOf(r, k) : -1;
  }
  /** "| Dm7 G7 | C | % |" -> one entry per beat: {k, text}. k = -1 is kept in time but never taught. */
  function parseChart(text, perBar) {
    const bars = [], bad = [];
    for (const raw of text.replace(/[\r\n]+/g, "|").split("|")) {
      const cell = raw.trim(); if (!cell) continue;
      if (/^[%𝄎]$/.test(cell)) { if (bars.length) bars.push(bars[bars.length - 1]); continue; }
      const toks = cell.split(/\s+/), bar = [];
      const ch = toks.map((t) => { if (/^[/.\-]$/.test(t)) return null; const k = parseChord(t); if (k < 0) bad.push(t); return { k, text: t }; });
      const last = bars.length ? bars[bars.length - 1][perBar - 1] : { k: -1, text: "" };
      if (ch.includes(null) && ch.length === perBar) ch.forEach((c, i) => bar.push(c || bar[i - 1] || last));
      else { const c = ch.filter(Boolean); for (let b = 0; b < perBar; b++) bar.push(c[Math.min(c.length - 1, Math.floor(b * c.length / perBar))] || last); }
      bars.push(bar);
    }
    return { beats: bars.flat(), bars: bars.length, bad };
  }
  const shift = (k, s) => (k < 0 ? -1 : ((k / 12) | 0) * 12 + (k % 12 + s + 12) % 12);
  /** Lay a looping chart on the beats. Tries every start beat and all twelve keys; the eleven wrong keys are the control. */
  function align(rows, chart) {
    const L = chart.length, starts = Math.min(L, 64), byKey = [];
    if (!L || !rows.length || chart.every((c) => c.k < 0)) return null;
    for (let s = 0; s < 12; s++) {
      let b = { score: -Infinity, offset: 0 };
      for (let o = 0; o < starts; o++) {
        let sum = 0, n = 0;
        for (let t = 0; t < rows.length; t++) { const k = shift(chart[(t + o) % L].k, s); if (k >= 0) { sum += Math.max(-8, rows[t][k]); n++; } }
        if (n && sum / n > b.score) b = { score: sum / n, offset: o };
      }
      byKey.push(b);
    }
    const best = argmax(byKey.map((b) => b.score)), others = byKey.filter((_, i) => i !== best).map((b) => b.score).sort((a, b) => b - a);
    return { offset: byKey[0].offset, key: best, keyOffset: byKey[best].offset, margin: byKey[best].score - others[0], score: byKey[0].score,
      free: rows.reduce((a, r) => a + r[argmax(r)], 0) / rows.length };
  }
  /** Beat trackers often land on half or double time, so try the chart on all three grids. `hear(t0, t1)` returns log P. */
  function layOut(beatTimes, chart, hear) {
    const dbl = []; beatTimes.forEach((t, i) => { dbl.push(t); if (i + 1 < beatTimes.length) dbl.push((t + beatTimes[i + 1]) / 2); });
    let best = null;
    for (const times of [beatTimes, dbl, beatTimes.filter((_, i) => i % 2 === 0), beatTimes.filter((_, i) => i % 2 === 1)]) {
      if (times.length < 5) continue;
      const a = align(times.slice(0, -1).map((t, i) => hear(t, times[i + 1])), chart); if (!a) return null;
      a.times = times; a.lost = a.free - Math.max(a.score, a.key ? a.score + a.margin : a.score);
      if (!best || a.lost < best.lost) best = a;
    }
    // Fits: this key beats the other eleven, and the chart explains the sound nearly as well as free listening does.
    if (best) best.fits = best.key === 0 && best.margin > 0.35 && best.lost < 2;
    return best;
  }
  /** What a lesson sends: 24 numbers 0-99 and a chord class per example, in shuffled order. */
  function pack(ex, rnd) {
    const a = ex.map(([v, k]) => [Array.from(v, (x) => Math.max(0, Math.min(99, Math.round(x * 99)))), k]);
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor((rnd || Math.random)() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    return a;
  }
  function unpack(a) {
    if (!Array.isArray(a)) return [];
    return a.filter((e) => Array.isArray(e) && Array.isArray(e[0]) && e[0].length === DIM && e[0].every((x) => Number.isFinite(x) && x >= 0 && x <= 99) && Number.isInteger(e[1]) && e[1] >= 0 && e[1] < NC)
      .map(([v, k]) => [Float64Array.from(v, (x) => x / 99), k]);
  }
  /** Everything the page needs from a mono 22.05 kHz signal. */
  function listen(x) {
    const pk = peaks(x), tun = tuning(pk), ch = chroma(pk, tun), b = beats(x);
    return { tuning: tun, chroma: ch, bpm: b.bpm, beats: b.times, peaks: pk };
  }
  return { SR, N_FFT, HOP, QUALITIES, SUFFIX, TONES, NAMES, NQ, DIM, NP, NC, PERSON_CAP, PRIOR, MIN_PEOPLE,
    label, classOf, frame, peaks, tuning, chroma, pool, beats, logp, argmax, fit, accuracy, shared, decode, parseChord, parseChart, align, layOut, shift, pack, unpack, listen };
});
