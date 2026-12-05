// Single-fault variants of RTanh.rtanh (common/rtanh/js/rtanh.js: the MLP's tanh activation of 1.6.0, the double canonical order
// of DESIGN.md §2.7), for T21 d: infer/js/tfm.js's load-time check of rtanh.js (checkRtanh: its own RTanh on the tProbe() inputs)
// must refuse every variant that is not one of the controls. Each variant is evaluated here from RTanh.COEFFS in plain double
// operations (JS never fuses), so the canonical variant is the canonical order itself. Variants: every coefficient p0..p9,
// q0..q10 +-1 ulp; every Horner step of P (or of Q) fused (one rounding: exact BigInt fma of qsilu-d-mutants.js); Estrin's scheme
// for P (or for Q); x * (P / Q); (x * P) * (1 / Q); no clamp; a clamp that turns NaN into 1; no |x| > c branch; the result
// rounded to float32; subnormal inputs flushed to +-0; Math.tanh; the threshold moved in the code (RTanh.COEFFS.c unchanged) to
// 19, 19.5, c -+ 2^-30, c - 11 ulp and c + 17 ulp (c - 10 ulp and c + 17 ulp are the nearest doubles below and above c whose
// quotient is not 1: infer/tools/make-probe.js). Controls (the same IEEE results on every double, by the
// argument given with each): the canonical order; c +-1 ulp and a >= c (at x = +-c and at the next double above c the computed
// quotient is 1 + 2^-52, clamped to 1: common/rtanh/README.md); s = |x| * |x| (the same product as x * x).
'use strict';
const RTanh = require('../../rtanh/js/rtanh.js');
const { fma } = require('./qsilu-d-mutants.js');

const DV = new DataView(new ArrayBuffer(8));
const ulp = (v, k) => { DV.setFloat64(0, v); DV.setBigUint64(0, DV.getBigUint64(0) + BigInt(k)); return DV.getFloat64(0); }; // |v| up / down
const C0 = RTanh.COEFFS;

function horner(cs, s, fused) {
  const n = cs.length - 1;
  let acc = fused ? fma(cs[n], s, cs[n - 1]) : cs[n] * s + cs[n - 1];
  for (let k = n - 2; k >= 0; k--) acc = fused ? fma(acc, s, cs[k]) : acc * s + cs[k];
  return acc;
}
function estrin(cs, s) {
  let c = cs.slice(), x = s;
  while (c.length > 1) {
    const nc = [];
    for (let i = 0; i < c.length; i += 2) nc.push(i + 1 < c.length ? c[i] + c[i + 1] * x : c[i]);
    c = nc;
    x = x * x;
  }
  return c[0];
}

function make(m) {
  const p = C0.p.slice(), q = C0.q.slice();
  let c = C0.c;
  if (m.coef) {
    const [w, k, d] = m.coef;
    if (w === 'c') c = ulp(c, d);
    else if (w === 'p') p[k] = ulp(p[k], d);
    else q[k] = ulp(q[k], d);
  }
  return function rtanhVariant(x) {
    if (m.ftz && x !== 0 && Math.abs(x) < 2 ** -1022) x = x < 0 ? -0 : 0;
    const a = Math.abs(x);
    const t = m.thr === undefined ? c : m.thr;
    if (!m.noSat && (m.ge ? a >= t : a > t)) return x < 0 ? -1 : 1;
    const s = m.sAbs ? a * a : x * x;
    const P = m.estrinP ? estrin(p, s) : horner(p, s, m.fmaP);
    const Q = m.estrinQ ? estrin(q, s) : horner(q, s, m.fmaQ);
    let y;
    if (m.pOverQ) y = x * (P / Q);
    else if (m.recip) y = (x * P) * (1 / Q);
    else y = (x * P) / Q;
    if (!m.noClamp) {
      y = m.nanClamp ? (!(y <= 1) ? 1 : y) : (y > 1 ? 1 : y);
      y = y < -1 ? -1 : y;
    }
    return m.f32 ? Math.fround(y) : y;
  };
}

// [name, function, control]: control = true for the rewrites that give the same results on every double (see the header)
function variants() {
  const v = [['canonical (control)', make({}), true], ['c +1 ulp (control)', make({ coef: ['c', 0, 1] }), true],
    ['c -1 ulp (control)', make({ coef: ['c', 0, -1] }), true], ['a >= c (control)', make({ ge: true }), true],
    ['s = |x| * |x| (control)', make({ sAbs: true }), true]];
  for (const w of ['p', 'q']) for (let k = 0; k < C0[w].length; k++) for (const d of [1, -1]) v.push([`${w}${k} ${d > 0 ? '+' : '-'}1 ulp`, make({ coef: [w, k, d] }), false]);
  v.push(['P Horner fused', make({ fmaP: true }), false], ['Q Horner fused', make({ fmaQ: true }), false]);
  v.push(['P by Estrin', make({ estrinP: true }), false], ['Q by Estrin', make({ estrinQ: true }), false]);
  v.push(['x * (P / Q)', make({ pOverQ: true }), false], ['(x * P) * (1 / Q)', make({ recip: true }), false]);
  v.push(['no clamp', make({ noClamp: true }), false], ['clamp NaN -> 1', make({ nanClamp: true }), false], ['no |x| > c branch', make({ noSat: true }), false]);
  v.push(['result in float32', make({ f32: true }), false], ['subnormal x flushed to 0', make({ ftz: true }), false]);
  v.push(['Math.tanh', (x) => Math.tanh(x), false]);
  for (const [n, t] of [['19', 19], ['19.5', 19.5], ['c - 2^-30', C0.c - 2 ** -30], ['c + 2^-30', C0.c + 2 ** -30], ['c - 11 ulp', ulp(C0.c, -11)],
    ['c + 17 ulp', ulp(C0.c, 17)]]) v.push([`threshold ${n}`, make({ thr: t }), false]);
  return v;
}

module.exports = { make, variants, horner, estrin };
