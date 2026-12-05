// Single-fault variants of RSiLU.rsiluF32 (the float32 canonical order of DESIGN.md §2.7), for T10 c: infer/js/tfm.js's load-time
// check of rsilu.js (rsProbe() inputs compared with its own float32 evaluation) must notice every variant that changes any
// result. Variants: each float32 coefficient (and the constants 1, 2) +-1 ulp or left in double; each of the 18 roundings left
// out; no guard; max instead of the select; the double RSiLU rounded once.
'use strict';
const RSiLU = require('../../rsilu/js/rsilu.js');

const fr = Math.fround;
const DV = new DataView(new ArrayBuffer(4));
const ulp = (v, k) => { DV.setFloat32(0, v); DV.setUint32(0, DV.getUint32(0) + k); return DV.getFloat32(0); }; // |v| up / down
const C = RSiLU.COEFFS;
const DBL = { n0: C.n[0], n1: C.n[1], n2: C.n[2], d0: C.d[0], d1: C.d[1], d2: C.d[2], d3: C.d[3], d4: C.d[4], d5: C.d[5] };
const COEF = Object.keys(DBL);
// the 18 roundings, in the order of evaluation
const ROUND = ['x', 'N1.mul', 'N1.add', 'N0.mul', 'N0.add', 'D4.mul', 'D4.add', 'D3.mul', 'D3.add', 'D2.mul', 'D2.add', 'D1.mul', 'D1.add',
  'D0.mul', 'D0.add', 'R.mul', 'R.div', 'y'];

function make(m) {
  const k = {};
  for (const c of COEF) k[c] = fr(DBL[c]);
  if (m.coef) k[m.coef] = m.dbl ? DBL[m.coef] : ulp(k[m.coef], m.delta);
  const r = {};
  for (const n of ROUND) r[n] = n === m.skip ? (v) => v : fr;
  const guard = !m.noGuard, maxSel = !!m.maxSel;
  return function rsiluF32Variant(x) {
    const xf = r.x(x);
    let t = Math.abs(xf);
    if (guard && t > 1e6) t = 1e6;
    let N = k.n2;
    N = r['N1.add'](r['N1.mul'](N * t) + k.n1);
    N = r['N0.add'](r['N0.mul'](N * t) + k.n0);
    let D = k.d5;
    for (let i = 4; i >= 0; i--) D = r[`D${i}.add`](r[`D${i}.mul`](D * t) + k['d' + i]);
    const R = r['R.div'](r['R.mul'](-t * N) / D);
    return r.y((maxSel ? Math.max(xf, 0) : (xf < 0 ? 0 : xf)) + R);
  };
}

function variants() {
  const v = [['canonical (control)', make({})]];
  for (const c of COEF) {
    v.push([`${c} +1 ulp`, make({ coef: c, delta: 1 })]);
    v.push([`${c} -1 ulp`, make({ coef: c, delta: -1 })]);
    if (fr(DBL[c]) !== DBL[c]) v.push([`${c} in double`, make({ coef: c, dbl: true })]);
  }
  for (const n of ROUND) v.push([`rounding ${n} left out`, make({ skip: n })]);
  v.push(['no guard', make({ noGuard: true })]);
  v.push(['max instead of select', make({ maxSel: true })]);
  v.push(['double RSiLU rounded once', (x) => fr(RSiLU.rsilu(fr(x)))]);
  return v;
}

module.exports = { make, variants, ROUND, COEF };
