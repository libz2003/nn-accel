// bench_js.js — ns per element of the RTanh JS functions next to the other MLP activations (relu, RSiLU, QSiLU) and Math.tanh
// (informative; run only on a quiet machine, not niced). "MLP step" = what tfm.js does per hidden unit: a = act(x[i]) in double,
// y[i] = a (Float64Array), z[i] = a (Float32Array: the float32 store). Every kernel is its own closure (no shared call-site feedback).
// usage: node bench_js.js [rounds]. Interleaved rounds (the starting kernel rotates); median / min / max over rounds.
// Writes tests/out/bench_js.json (with the 1-minute load average before and after).
'use strict';
const path = require('path');
const fs = require('fs');
const os = require('os');
const T = require(path.join(__dirname, '..', 'js', 'rtanh.js'));
const R = require(path.join(__dirname, '..', '..', 'rsilu', 'js', 'rsilu.js'));
const Q = require(path.join(__dirname, '..', '..', 'rsilu', 'js', 'qsilu.js'));
const N = 4096, x = new Float64Array(N), y = new Float64Array(N), z = new Float32Array(N);
let s = 7; for (let i = 0; i < N; i++) { s = (s * 1664525 + 1013904223) >>> 0; x[i] = (s / 4294967296 - 0.5) * 12; }
const rtanh = T.rtanh, rsilu = R.rsilu, qsilu = Q.qsilu, mtanh = Math.tanh;
const K = {
  'MLP step rtanh (act + y + Float32Array z)': () => { for (let i = 0; i < N; i++) { const a = rtanh(x[i]); y[i] = a; z[i] = a; } },
  'MLP step relu': () => { for (let i = 0; i < N; i++) { const v = x[i]; const a = v < 0 ? 0 : v; y[i] = a; z[i] = a; } },
  'MLP step rsilu': () => { for (let i = 0; i < N; i++) { const a = rsilu(x[i]); y[i] = a; z[i] = a; } },
  'MLP step qsilu': () => { for (let i = 0; i < N; i++) { const a = qsilu(x[i]); y[i] = a; z[i] = a; } },
  'rtanh (double, loop)': () => { for (let i = 0; i < N; i++) y[i] = rtanh(x[i]); },
  'rtanhArray': () => T.rtanhArray(x, y, N),
  'rtanhStoreF32': () => T.rtanhStoreF32(x, z, N),
  '[reference] Math.tanh (loop)': () => { for (let i = 0; i < N; i++) y[i] = mtanh(x[i]); },
};
const ROUNDS = +(process.argv[2] || 15), REPS = 500, names = Object.keys(K);
const load0 = os.loadavg()[0];
for (const k of names) for (let w = 0; w < 300; w++) K[k]();  // warm up
const TT = Object.fromEntries(names.map((k) => [k, []]));
for (let r = 0; r < ROUNDS; r++) for (let j = 0; j < names.length; j++) {
  const k = names[(j + r) % names.length];
  const t0 = process.hrtime.bigint();
  for (let q = 0; q < REPS; q++) K[k]();
  TT[k].push(Number(process.hrtime.bigint() - t0) / (REPS * N));
}
const load1 = os.loadavg()[0];
const stat = (v) => { v.sort((a, c) => a - c); const m = v.length >> 1; const med = v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  return { median: +med.toFixed(3), min: +v[0].toFixed(3), max: +v[v.length - 1].toFixed(3) }; };
const out = { date: new Date().toISOString(), node: process.version, v8: process.versions.v8, rounds: ROUNDS, reps_per_round: REPS,
  load1_before_after: [+load0.toFixed(2), +load1.toFixed(2)],
  ns_per_element: Object.fromEntries(names.map((k) => [k, stat(TT[k])])),
  note: '4096 elements, x uniform in [-6, 6]; interleaved rounds, starting kernel rotates; not niced; preliminary unless the load was low' };
fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
fs.writeFileSync(path.join(__dirname, 'out', 'bench_js.json'), JSON.stringify(out, null, 1));
console.log(JSON.stringify(out, null, 1));
