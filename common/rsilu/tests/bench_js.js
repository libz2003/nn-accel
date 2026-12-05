// bench_js.js — ns per element of the JS functions (informative). usage: node bench_js.js
'use strict';
const path = require('path');
const fs = require('fs');
const R = require(path.join(__dirname, '..', 'js', 'rsilu.js'));
const N = 4096, x = new Float64Array(N), b = new Float64Array(N), y = new Float64Array(N), yf = new Float32Array(N), h = new Float32Array(N);
let s = 1; for (let i = 0; i < N; i++) { s = (s * 1103515245 + 12345) >>> 0; x[i] = (s / 4294967296 - 0.5) * 12; b[i] = x[(i * 7) % N] * 0.3 + 0.1; }
const K = {
  'rsilu (double)': () => { for (let i = 0; i < N; i++) y[i] = R.rsilu(x[i]); },
  'rsiluArray': () => R.rsiluArray(x, y, N),
  'rsiluStoreF32': () => R.rsiluStoreF32(x, yf, N),
  'rsiluF32 (fround per op)': () => { for (let i = 0; i < N; i++) yf[i] = R.rsiluF32(x[i]); },
  'rswigluGate': () => R.rswigluGate(x, b, h, N),
  'rswigluGateF32': () => R.rswigluGateF32(x, b, h, N),
  'rsiluDeriv': () => { for (let i = 0; i < N; i++) y[i] = R.rsiluDeriv(x[i]); },
  'silu exact (x / (1 + Math.exp(-x)))': () => { for (let i = 0; i < N; i++) y[i] = x[i] / (1 + Math.exp(-x[i])); },
};
const best = {};
for (const k in K) { best[k] = 1e30; for (let w = 0; w < 300; w++) K[k](); }
for (let r = 0; r < 9; r++) for (const k in K) {
  const reps = 1000, t0 = process.hrtime.bigint();
  for (let q = 0; q < reps; q++) K[k]();
  const ns = Number(process.hrtime.bigint() - t0) / (reps * N);
  if (ns < best[k]) best[k] = ns;
}
const out = { node: process.version, ns_per_element_best_of_9: Object.fromEntries(Object.entries(best).map(([k, v]) => [k, +v.toFixed(3)])),
  note: '4096 elements, x uniform in [-6, 6]; other jobs were running' };
fs.writeFileSync(path.join(__dirname, 'out', 'bench_js.json'), JSON.stringify(out, null, 1));
console.log(JSON.stringify(out, null, 1));
