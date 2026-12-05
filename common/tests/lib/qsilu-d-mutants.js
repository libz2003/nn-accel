// Single-fault variants of QSiLU.qsilu (the double canonical order of DESIGN.md §2.7; the MLP's qsilu activation, 1.4.0), for
// T14 d: infer/js/tfm.js's load-time check of qsilu.js (qProbeD() inputs compared with its own double evaluation) must notice every
// variant that changes any result. Variants: the constant a +-1 ulp or rounded to float32, the constant 2 +-1 ulp; D * t + 2 fused
// (one rounding, exact BigInt fma); the product order a * (t * t); a reciprocal (-t) * (1 / D); no guard, another guard (1e7);
// max instead of the select; the float32 QSiLU (qsiluF32); RSiLU instead of QSiLU; and two equivalent rewrites as controls
// (-(t / D), which is the same IEEE operation; the canonical order itself).
'use strict';
const QSiLU = require('../../rsilu/js/qsilu.js');
const RSiLU = require('../../rsilu/js/rsilu.js');

const DV = new DataView(new ArrayBuffer(8));
const ulp = (v, k) => { DV.setFloat64(0, v); DV.setBigUint64(0, DV.getBigUint64(0) + BigInt(k)); return DV.getFloat64(0); }; // |v| up / down
const A = QSiLU.COEFFS.a;

// exact fma (a * b + c rounded once to double) for finite operands, by BigInt (as infer/tools/make-probe.js)
function dec(v) {
  DV.setFloat64(0, v);
  const hi = DV.getUint32(0), lo = DV.getUint32(4);
  const ex = (hi >>> 20) & 0x7ff;
  let m = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo);
  let e = -1074;
  if (ex !== 0) { m |= 1n << 52n; e = ex - 1075; }
  return [hi >>> 31 ? -m : m, e];
}
function roundExact(M, E) {
  if (M === 0n) return 0;
  const neg = M < 0n;
  if (neg) M = -M;
  let shift = M.toString(2).length - 53;
  let exp = E + shift;
  if (exp < -1074) { shift += -1074 - exp; exp = -1074; }
  let q;
  if (shift > 0) {
    const s = BigInt(shift);
    q = M >> s;
    const rem = M - (q << s), half = 1n << (s - 1n);
    if (rem > half || (rem === half && (q & 1n) === 1n)) q += 1n;
  } else q = M << BigInt(-shift);
  const r = Number(q) * 2 ** exp;
  return neg ? -r : r;
}
function fma(a, b, c) {
  if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c) || a === 0 || b === 0) return a * b + c;
  const [ma, ea] = dec(a), [mb, eb] = dec(b);
  const P = ma * mb, ep = ea + eb;
  const [mc, ec] = dec(c);
  const e = Math.min(ep, ec);
  return roundExact((P << BigInt(ep - e)) + (mc << BigInt(ec - e)), e);
}

function make(m) {
  const a = m.coef === 'a' ? (m.f32 ? Math.fround(A) : ulp(A, m.delta)) : A;
  const two = m.coef === 'two' ? ulp(2, m.delta) : 2;
  const tmax = m.guard === undefined ? 1e6 : m.guard;
  return function qsiluVariant(x) {
    let t = Math.abs(x);
    if (tmax !== null && t > tmax) t = tmax;
    let D;
    if (m.fused) D = fma(a * t, t, two);
    else if (m.order) D = a * (t * t) + two;
    else D = a * t * t + two;
    const R = m.recip ? (-t) * (1 / D) : m.negOut ? -(t / D) : (-t) / D;
    return (m.maxSel ? Math.max(x, 0) : (x < 0 ? 0 : x)) + R;
  };
}

function variants() {
  const v = [['canonical (control)', make({})], ['-(t / D) (control)', make({ negOut: true })]];
  v.push(['a +1 ulp', make({ coef: 'a', delta: 1 })], ['a -1 ulp', make({ coef: 'a', delta: -1 })], ['a in float32', make({ coef: 'a', f32: true })]);
  v.push(['2 +1 ulp', make({ coef: 'two', delta: 1 })], ['2 -1 ulp', make({ coef: 'two', delta: -1 })]);
  v.push(['D * t + 2 fused', make({ fused: true })], ['a * (t * t)', make({ order: true })], ['reciprocal', make({ recip: true })]);
  v.push(['no guard', make({ guard: null })], ['guard 1e7', make({ guard: 1e7 })], ['max instead of select', make({ maxSel: true })]);
  v.push(['float32 QSiLU', (x) => QSiLU.qsiluF32(x)], ['RSiLU', (x) => RSiLU.rsilu(x)]);
  return v;
}

module.exports = { make, variants, fma };
