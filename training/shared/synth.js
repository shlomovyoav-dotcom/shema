/* Synthetic chords with known labels, for the base weights and for tests. Nothing here comes from a recording. */
"use strict";
const E = require("../../shema/app/web/train/engine.js");
function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function tone(x, t0, dur, midi, amp, tim) {
  const f = 440 * 2 ** ((midi - 69) / 12), a = Math.round(t0 * E.SR), n = Math.min(x.length - a, Math.round(dur * E.SR));
  for (let h = 1; h <= tim.partials && f * h < 9000; h++) {
    const g = amp * tim.roll ** (h - 1) * (h % 2 ? 1 : tim.even), w = 2 * Math.PI * f * h * Math.sqrt(1 + tim.stiff * h * h) / E.SR, ph = h * 1.7;
    for (let i = 0; i < n; i++) x[a + i] += g * Math.sin(w * i + ph) * Math.exp(-i / E.SR * tim.decay * (1 + 0.15 * h)) * Math.min(1, i / 90, (n - i) / 200);
  }
}
/** A player: a timbre and habits. `odd` widens both past what the base weights were fitted on. */
function player(r, odd) {
  const u = (a, b) => a + (b - a) * r();
  return { tim: { partials: Math.round(u(4, odd ? 16 : 10)), roll: u(0.35, odd ? 0.9 : 0.7), even: u(0.3, 1), stiff: u(0, odd ? 4e-4 : 1e-4), decay: u(0.6, 3) },
    rootless: odd ? u(0.3, 0.9) : u(0, 0.3), bass: odd ? u(0, 0.7) : u(0.6, 1), walk: odd ? u(0.2, 0.7) : u(0, 0.25),
    ext: odd ? u(0.2, 0.7) : u(0, 0.2), solo: odd ? u(0.2, 0.8) : u(0, 0.3), noise: u(0.001, odd ? 0.03 : 0.008), detune: odd ? u(-0.3, 0.3) : u(-0.1, 0.1) };
}
/** Render a list of classes, `dur` seconds each. */
function render(r, p, classes, dur) {
  const x = new Float32Array(Math.round(classes.length * dur * E.SR)), pick = (a) => a[Math.floor(r() * a.length)];
  classes.forEach((k, c) => {
    const q = E.QUALITIES[(k / 12) | 0], root = k % 12, iv = E.TONES[q], t = c * dur; let v = iv.slice();
    if (r() < p.rootless && v.length > 3) v = v.slice(1);
    if (r() < p.ext) v.push(q === "dim" || q === "m7b5" ? 5 : 2);
    for (const i of v) { let m = 60 + (root + i) % 12 - (r() < 0.35 ? 12 : 0); tone(x, t + r() * 0.02, dur * 0.97, m + p.detune, 0.09 * (0.6 + 0.8 * r()), p.tim); }
    if (r() < p.bass) { const steps = r() < p.walk ? 4 : 1; for (let s = 0; s < steps; s++) tone(x, t + s * dur / steps, dur / steps * 0.95, 36 + (root + (s ? pick(iv.concat([2, 5])) : 0)) % 12 + p.detune, 0.28, { partials: 5, roll: 0.5, even: 1, stiff: 0, decay: 1.5 }); }
    if (r() < p.solo) for (let s = 0; s < 4; s++) tone(x, t + s * dur / 4, dur / 4, 72 + (root + pick(iv.concat([2, 5, 9, 1]))) % 12 + p.detune, 0.1, p.tim);
  });
  for (let i = 0; i < x.length; i++) x[i] += p.noise * (2 * r() - 1);
  return x;
}
function examples(r, p, n) {
  const ks = Array.from({ length: n }, () => Math.floor(r() * E.NC)), x = render(r, p, ks, 1), pk = E.peaks(x), ch = E.chroma(pk, E.tuning(pk));
  return ks.map((k, i) => [E.pool(ch, i + 0.05, i + 0.95), k]);
}
module.exports = { E, rng, tone, player, render, examples };
if (require.main === module) { // node synth.js SEED PEOPLE CHORDS odd|plain -> lessons as JSON on stdout
  const [seed, n, m, kind] = process.argv.slice(2), r = rng(+seed);
  process.stdout.write(JSON.stringify(Array.from({ length: +n }, (_, i) => ({ id: "p" + String(i).padStart(3, "0"), ex: E.pack(examples(r, player(r, kind === "odd"), +m), r) }))));
}
