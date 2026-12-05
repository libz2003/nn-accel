// q_bench_js.js — ns per element of the QSiLU JS functions, next to the RSiLU ones and exact SiLU (informative; run only on a quiet
// machine, not niced). usage: node q_bench_js.js [rounds]. Interleaved rounds (the starting function rotates); median / min / max
// over rounds. Writes tests/out/q_bench_js.json (with the 1-minute load average before and after).
'use strict';
const path = require('path');
const fs = require('fs');
const os = require('os');
const Q = require(path.join(__dirname, '..', 'js', 'qsilu.js'));
const R = require(path.join(__dirname, '..', 'js', 'rsilu.js'));
const N = 4096, x = new Float64Array(N), b = new Float64Array(N), y = new Float64Array(N), yf = new Float32Array(N), h = new Float32Array(N);
let s = 1; for (let i = 0; i < N; i++) { s = (s * 1103515245 + 12345) >>> 0; x[i] = (s / 4294967296 - 0.5) * 12; b[i] = x[(i * 7) % N] * 0.3 + 0.1; }
const fr = Math.fround, mexp = Math.exp;
const K = {
  'qsilu (double, loop)': () => { for (let i = 0; i < N; i++) y[i] = Q.qsilu(x[i]); },
  'qsiluArray': () => Q.qsiluArray(x, y, N),
  'qsiluStoreF32': () => Q.qsiluStoreF32(x, yf, N),
  'qsiluF32 (loop, fround per op)': () => { for (let i = 0; i < N; i++) yf[i] = Q.qsiluF32(x[i]); },
  'qsiluF32Array': () => Q.qsiluF32Array(x, yf, N),
  'qswigluGate': () => Q.qswigluGate(x, b, h, N),
  'qswigluGateF32': () => Q.qswigluGateF32(x, b, h, N),
  'qsiluDeriv (loop)': () => { for (let i = 0; i < N; i++) y[i] = Q.qsiluDeriv(x[i]); },
  '[rsilu] rsilu (double, loop)': () => { for (let i = 0; i < N; i++) y[i] = R.rsilu(x[i]); },
  '[rsilu] rsiluArray': () => R.rsiluArray(x, y, N),
  '[rsilu] rsiluF32 (loop)': () => { for (let i = 0; i < N; i++) yf[i] = R.rsiluF32(x[i]); },
  '[rsilu] rswigluGate': () => R.rswigluGate(x, b, h, N),
  '[rsilu] rswigluGateF32': () => R.rswigluGateF32(x, b, h, N),
  '[exact] silu x / (1 + Math.exp(-x)) (loop)': () => { for (let i = 0; i < N; i++) y[i] = x[i] / (1 + mexp(-x[i])); },
  '[exact] swiglu gate fround(silu(a) * b)': () => { for (let i = 0; i < N; i++) h[i] = fr(x[i] / (1 + mexp(-x[i])) * b[i]); },
};
const ROUNDS = +(process.argv[2] || 15), REPS = 500, names = Object.keys(K);
const load0 = os.loadavg()[0];
for (const k of names) for (let w = 0; w < 300; w++) K[k]();  // warm up
const T = Object.fromEntries(names.map((k) => [k, []]));
for (let r = 0; r < ROUNDS; r++) for (let j = 0; j < names.length; j++) {
  const k = names[(j + r) % names.length];
  const t0 = process.hrtime.bigint();
  for (let q = 0; q < REPS; q++) K[k]();
  T[k].push(Number(process.hrtime.bigint() - t0) / (REPS * N));
}
const load1 = os.loadavg()[0];
const stat = (v) => { v.sort((a, c) => a - c); const m = v.length >> 1; const med = v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  return { median: +med.toFixed(3), min: +v[0].toFixed(3), max: +v[v.length - 1].toFixed(3) }; };
const out = { date: new Date().toISOString(), node: process.version, v8: process.versions.v8, rounds: ROUNDS, reps_per_round: REPS,
  load1_before_after: [+load0.toFixed(2), +load1.toFixed(2)],
  ns_per_element: Object.fromEntries(names.map((k) => [k, stat(T[k])])),
  note: '4096 elements, x uniform in [-6, 6]; interleaved rounds, starting function rotates; not niced' };
fs.writeFileSync(path.join(__dirname, 'out', 'q_bench_js.json'), JSON.stringify(out, null, 1));
console.log(JSON.stringify(out, null, 1));
