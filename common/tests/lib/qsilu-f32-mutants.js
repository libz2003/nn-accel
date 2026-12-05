// Single-fault variants of QSiLU.qsiluF32 (the float32 canonical order of DESIGN.md §2.7, 1.2.0), for T11 c: infer/js/tfm.js's load-time
// check of qsilu.js (qProbe() inputs compared with its own float32 evaluation) must notice every variant that changes any result.
// Variants: the float32 constant a' +-1 ulp or left in double, the constant 2 +-1 ulp; each of the 6 roundings left out (leaving
// out the rounding of D * t is D * t + 2 fused, up to a double rounding); no guard; max instead of the select; the double QSiLU
// rounded once.
'use strict';
const QSiLU = require('../../rsilu/js/qsilu.js');

const fr = Math.fround;
const DV = new DataView(new ArrayBuffer(4));
const ulp = (v, k) => { DV.setFloat32(0, v); DV.setUint32(0, DV.getUint32(0) + k); return DV.getFloat32(0); }; // |v| up / down
const A = QSiLU.COEFFS.a;
// the 6 roundings, in the order of evaluation
const ROUND = ['x', 'D.mulA', 'D.mulT', 'D.add', 'R.div', 'y'];

function make(m) {
  const k = { a: fr(A), two: 2 };
  if (m.coef === 'a') k.a = m.dbl ? A : ulp(k.a, m.delta);
  if (m.coef === 'two') k.two = ulp(2, m.delta);
  const r = {};
  for (const n of ROUND) r[n] = n === m.skip ? (v) => v : fr;
  const guard = !m.noGuard, maxSel = !!m.maxSel;
  return function qsiluF32Variant(x) {
    const xf = r.x(x);
    let t = Math.abs(xf);
    if (guard && t > 1e6) t = 1e6;
    let D = r['D.mulA'](k.a * t);
    D = r['D.mulT'](D * t);
    D = r['D.add'](D + k.two);
    const R = r['R.div']((-t) / D);
    return r.y((maxSel ? Math.max(xf, 0) : (xf < 0 ? 0 : xf)) + R);
  };
}

function variants() {
  const v = [['canonical (control)', make({})]];
  v.push(['a +1 ulp', make({ coef: 'a', delta: 1 })], ['a -1 ulp', make({ coef: 'a', delta: -1 })], ['a in double', make({ coef: 'a', dbl: true })]);
  v.push(['2 +1 ulp', make({ coef: 'two', delta: 1 })], ['2 -1 ulp', make({ coef: 'two', delta: -1 })]);
  for (const n of ROUND) v.push([`rounding ${n} left out`, make({ skip: n })]);
  v.push(['no guard', make({ noGuard: true })]);
  v.push(['max instead of select', make({ maxSel: true })]);
  v.push(['double QSiLU rounded once', (x) => fr(QSiLU.qsilu(fr(x)))]);
  return v;
}

module.exports = { make, variants, ROUND };
