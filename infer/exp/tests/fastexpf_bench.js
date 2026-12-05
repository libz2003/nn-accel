// fastexpf_bench.js -- ns per element of fastexpf.js against Math.fround(Math.exp(x)) and Math.fround(crexp(x))
// (informative; timing only on a quiet machine, not niced). usage: node fastexpf_bench.js [out.json] [rounds]
// Interleaved rounds (the starting function rotates each round); median / best / worst round; load average before / after.
'use strict';
const path = require('path');
const fs = require('fs');
const PT = require('../../../common/tests/lib/portable.js');
const os = require('os');
const F = require(path.join(__dirname, '..', 'js', 'fastexpf.js'));
const { crexp } = require(path.join(__dirname, '..', 'js', 'crexp.js'));
const N = 4096, x = new Float32Array(N), y = new Float32Array(N);
const fr = Math.fround, mexp = Math.exp, fe = F.fastexpf;
const K = {
  'fastexpf (loop)': () => { for (let i = 0; i < N; i++) y[i] = fe(x[i]); },
  'fastexpfArray': () => F.fastexpfArray(x, y, N),
  'Math.fround(Math.exp) (loop)': () => { for (let i = 0; i < N; i++) y[i] = fr(mexp(x[i])); },
  'Math.fround(crexp) (loop)': () => { for (let i = 0; i < N; i++) y[i] = fr(crexp(x[i])); },
};
const sets = { 'softmax [-20, 0]': [-20, 0], '[-87, 88]': [-87, 88], '[-1, 1]': [-1, 1] };
const ROUNDS = +(process.argv[3] || 15), names = Object.keys(K);
const out = { date: new Date().toISOString(), node: process.version, v8: process.versions.v8, rounds: ROUNDS, reps_per_round: 50,
  load1_before: +os.loadavg()[0].toFixed(2), ns_per_element: {} };
for (const [name, [lo, hi]] of Object.entries(sets)) {
  let s = 1;
  for (let i = 0; i < N; i++) { s = (Math.imul(s, 1103515245) + 12345) >>> 0; x[i] = lo + (hi - lo) * (s / 4294967296); }
  const res = {};
  for (const k of Object.keys(K)) for (let w = 0; w < 50; w++) K[k](); // warm up
  const T = Object.fromEntries(Object.keys(K).map((k) => [k, []]));
  for (let r = 0; r < ROUNDS; r++) {
    for (let j = 0; j < names.length; j++) {
      const k = names[(j + r) % names.length];
      const t0 = process.hrtime.bigint();
      for (let rep = 0; rep < 50; rep++) K[k]();
      T[k].push(Number(process.hrtime.bigint() - t0) / (50 * N));
    }
  }
  for (const [k, v] of Object.entries(T)) {
    v.sort((a, b) => a - b);
    const m = v.length >> 1, med = v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
    res[k] = { median: +med.toFixed(2), best: +v[0].toFixed(2), worst: +v[v.length - 1].toFixed(2) };
  }
  out.ns_per_element[name] = res;
}
out.load1_after = +os.loadavg()[0].toFixed(2);
const dst = process.argv[2] || path.join(__dirname, 'out', 'fastexpf_bench_js.json');
fs.mkdirSync(path.dirname(dst), { recursive: true });
PT.writeJson(dst, out, { newline: true });
console.log(JSON.stringify(out));
