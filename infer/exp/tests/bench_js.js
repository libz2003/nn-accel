// bench_js.js -- ns per element of crexp.js against the engine's Math.exp (informative). usage: node bench_js.js [out.json]
'use strict';
const path = require('path');
const fs = require('fs');
const PT = require('../../../common/tests/lib/portable.js');
const C = require(path.join(__dirname, '..', 'js', 'crexp.js'));
const N = 4096, x = new Float64Array(N), y = new Float64Array(N);
const sets = { 'softmax [-50, 0]': [-50, 0], '[-1, 1]': [-1, 1], '[-708, 708]': [-708, 708] };
const crexp = C.crexp, mexp = Math.exp;
const K = {
  'crexp (loop)': () => { for (let i = 0; i < N; i++) y[i] = crexp(x[i]); },
  'crexpArray': () => C.crexpArray(x, y, N),
  'Math.exp (loop)': () => { for (let i = 0; i < N; i++) y[i] = mexp(x[i]); },
  'Math.exp patched to crexp (loop)': () => { for (let i = 0; i < N; i++) y[i] = Math.exp(x[i]); },
  'accurate path alone (_accurate, BigInt)': () => { for (let i = 0; i < N; i += 64) y[i] = C._accurate(x[i]); },
};
const out = { node: process.version, v8: process.versions.v8, ns_per_element_best_of_9: {}, note: '4096 elements; other jobs were running' };
for (const [name, [lo, hi]] of Object.entries(sets)) {
  let s = 1;
  for (let i = 0; i < N; i++) { s = (Math.imul(s, 1103515245) + 12345) >>> 0; x[i] = lo + (hi - lo) * (s / 4294967296); }
  const best = {};
  const restore = C.patchMathExp();
  restore();
  for (const k in K) best[k] = 1e30;
  for (let w = 0; w < 300; w++) for (const k in K) { if (k.startsWith('accurate') && w > 20) continue; const r = k.includes('patched') ? C.patchMathExp() : null; K[k](); if (r) r(); }
  for (let r = 0; r < 9; r++) for (const k in K) {
    const rs = k.includes('patched') ? C.patchMathExp() : null;
    const acc = k.startsWith('accurate'), reps = acc ? 5 : 500, t0 = process.hrtime.bigint();
    for (let q = 0; q < reps; q++) K[k]();
    const ns = Number(process.hrtime.bigint() - t0) / (reps * (acc ? N / 64 : N));
    if (rs) rs();
    if (ns < best[k]) best[k] = ns;
  }
  out.ns_per_element_best_of_9[name] = Object.fromEntries(Object.entries(best).map(([k, v]) => [k, +v.toFixed(3)]));
}
const o = process.argv[2] || path.join(__dirname, 'out', 'bench_js.json');
PT.writeJson(o, out);
console.log(JSON.stringify(out, null, 1));
