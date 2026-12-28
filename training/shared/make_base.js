/* Fits shema/shared/base.json from synthetic chords only. Run: node training/shared/make_base.js */
"use strict";
const fs = require("fs"), path = require("path"), { E, rng, player, examples } = require("./synth.js");
const w0 = new Float64Array(E.NP);
E.QUALITIES.forEach((q, i) => { for (const t of E.TONES[q]) { w0[i * 25 + t] = 4; } w0[i * 25 + 12] = 3; });
const make = (seed, n, m) => { const r = rng(seed); return Array.from({ length: n }, (_, i) => ({ id: "s" + i, ex: examples(r, player(r, i % 3 === 0), m) })); };
const w = E.fit(make(1, 60, 64), w0, { iters: 300, prior: 0.5 }), test = make(2, 20, 48);
const acc = (w) => (100 * test.reduce((a, p) => a + E.accuracy(w, p.ex), 0) / test.length).toFixed(1);
console.log("unseen synthetic players: templates", acc(w0), "base", acc(w));
const out = path.join(__dirname, "../../shema/shared/base.json");
fs.writeFileSync(out, JSON.stringify({ format: "shema.ear/1", source: "synthetic chords only (training/shared/make_base.js)", weights: Array.from(w, (v) => +v.toFixed(4)) }) + "\n");
