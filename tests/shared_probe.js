/* Prints what engine.js computes, for tests/test_shared_model.py. */
const { E, rng, player, render, examples } = require("../training/shared/synth.js");
const r = rng(4), base = require("../shema/shared/base.json").weights, ks = E.parseChart("| Dm7 | G7 | Cmaj7 | Am7 | Fmaj7 | Bm7b5 | E7 | Am |", 1).beats.map((c) => c.k);
const p = player(r, false), x = render(r, p, [0, 0].concat(ks, ks), 2), other = E.parseChart("| Eb7 | Abm | B | Gb7 | Bbsus4 | Ebm | Db | A7 |", 4).beats, chart = E.parseChart("| Dm7 | G7 | Cmaj7 | Am7 |\n| Fmaj7 | Bm7b5 | E7 | Am |", 4).beats;
const pk = E.peaks(x), ch = E.chroma(pk, E.tuning(pk)), hear = (a, b) => E.logp(base, E.pool(ch, a, b));
const grid = Array.from({ length: 37 }, (_, i) => i), good = E.layOut(grid, chart, hear), bad = E.layOut(grid, other, hear); // one beat = 1 s, half the real tempo
const people = Array.from({ length: 3 }, (_, i) => ({ id: "p" + i, ex: E.unpack(E.pack(examples(r, player(r, true), 12), r)) }));
const names = ["C", "Bb-7", "F#ø", "Ebmaj9", "G13", "Dm6", "A7sus4", "C^7", "Bdim7", "G/B", "E7alt", "Caug", "H7", "CM7", "Dmi7", "Go"];
process.stdout.write(JSON.stringify({ audio: Array.from(x.subarray(0, 4 * E.SR), (v) => +v.toFixed(7)), pooled: [[0.1, 1.9], [2.1, 3.9]].map(([a, b]) => { const q = E.peaks(x.slice(0, 4 * E.SR)); return Array.from(E.pool(E.chroma(q, E.tuning(q)), a, b)); }),
  logp: Array.from(E.logp(base, people[0].ex[0][0])), people: people.map((q) => ({ id: q.id, ex: q.ex.map(([v, k]) => [Array.from(v, (z) => Math.round(z * 99)), k]) })), fitted: Array.from(E.fit(people, base)),
  good: { fits: good.fits, key: good.key, step: good.times[1] - good.times[0], first: chart.length && E.label(chart[good.offset % chart.length].k), at4: E.label(chart[(good.times.findIndex((t) => t >= 4) + good.offset) % chart.length].k) }, bad: { fits: bad.fits }, names: Object.fromEntries(names.map((n) => [n, E.parseChord(n) < 0 ? null : E.label(E.parseChord(n))])) }));
