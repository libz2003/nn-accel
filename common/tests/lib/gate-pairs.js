// The (a, c) double pairs of the float32 gate tests (T10 a: rswiglu, T11 a: qswiglu): specials crossed (+-0, NaN, +-Inf,
// |a| > FLT_MAX, float32 subnormals, t > 1e6), values at and next to float32 rounding midpoints (over all exponents) with random
// partners, random doubles over the whole float32 range. genPairs(n) -> { A, C, nSpecial, nMid } (deterministic).
'use strict';
const G = require('../../tools/gen-random.js');
const DV = new DataView(new ArrayBuffer(8));
function nextD(x, dir) { DV.setFloat64(0, x); let b = DV.getBigUint64(0); b = (x > 0) === (dir > 0) ? b + 1n : b - 1n; DV.setBigUint64(0, b); return DV.getFloat64(0); }
function f32next(f) { DV.setFloat32(0, f); DV.setUint32(0, DV.getUint32(0) + 1); return DV.getFloat32(0); }
function genPairs(n) {
  const r = new G.Rng(20261104);
  const A = new Float64Array(n), C = new Float64Array(n);
  let k = 0;
  const push = (a, c) => { if (k < n) { A[k] = a; C[k] = c; k++; } };
  const FMAX = 3.4028234663852886e38, FMAXMID = 3.4028235677973366e38; // FLT_MAX and the midpoint to 2^128 (rounds to Inf)
  const SP = [0, -0, NaN, Infinity, -Infinity, 4e38, -4e38, FMAX, -FMAX, FMAXMID, nextD(FMAXMID, -1), -FMAXMID, 1e-300, -1e-300,
    1e-39, -1e-39, 2 ** -149, -(2 ** -149), 2 ** -150, nextD(2 ** -150, 1), -(2 ** -150), 3 * 2 ** -150, 1.1754942e-38, 1e-45,
    999999.9, 1e6, nextD(1e6, 1), 1000000.0625, 3e6, -3e6, -2e7, 1e30, -1e30, 1, -1, 0.5, -0.5, 2.5, -7.25, 50, -50, 88.7, -88.7,
    1e-20, -1e-20, 1.2e-7, 65504, -0.1, 0.3333333333333333, 123.456];
  for (const a of SP) for (const c of SP) push(a, c);
  const nSpecial = k;
  // values at / next to float32 rounding midpoints (over all exponents, subnormals included), with random partners
  const rf = () => { // a random float32 value, exponent uniform over the float32 range
    DV.setUint32(0, (r.next32() & 0x807fffff) | ((r.int(0, 254) << 23) >>> 0));
    return DV.getFloat32(0);
  };
  const mids = () => { const f = rf(), m = (f + f32next(f)) / 2; return [m, nextD(m, 1), nextD(m, -1), f]; };
  const target = k + 400000;
  while (k < target) {
    const ma = mids(), mc = mids();
    for (let q = 0; q < 4; q++) push(ma[q], r.gauss() * 3);
    for (let q = 0; q < 4; q++) push(r.gauss() * 3, mc[q]);
    push(ma[0], mc[0]);
  }
  const nMid = k - nSpecial;
  // random doubles: Gaussian at several scales, and log-uniform magnitudes 1e-46 .. 1e39
  while (k < n) {
    const s = r.pick([0.01, 0.3, 1, 3, 10, 30, 1000]);
    const lg = () => (r.chance(0.5) ? -1 : 1) * 10 ** (-46 + 85 * r.u());
    if (r.chance(0.7)) push(r.gauss() * s, r.gauss()); else push(r.chance(0.5) ? lg() : r.gauss() * s, r.chance(0.5) ? lg() : r.gauss());
  }
  return { A, C, nSpecial, nMid };
}
const sameF = (x, y) => (x !== x && y !== y) || (x === y && (x !== 0 || 1 / x === 1 / y));
function cmpArr(a, b) { let d = 0, first = -1; for (let i = 0; i < a.length; i++) if (!sameF(a[i], b[i])) { d++; if (first < 0) first = i; } return { diff: d, first }; }

module.exports = { genPairs, nextD, f32next, sameF, cmpArr };
