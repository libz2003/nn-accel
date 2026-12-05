// GENERATED from rtanh.js by tools/make_mjs.js; do not edit. ES module: import R from './rtanh.mjs' or
// import { rtanh, rtanhArray, ... } from './rtanh.mjs'. Same functions and results as rtanh.js.
// rtanh.js (as ESM) — RTanh, the rational tanh of the MLP activation "tanh", for JavaScript (Node CommonJS: require('./rtanh.js');
// browser: <script src="rtanh.js"> → globalThis.RTanh; ES modules / "type": "module" projects: rtanh.mjs, generated from this file
// by tools/make_mjs.js).
//
//   RTanh(x) = x P(s) / Q(s),  s = x^2,  P = 1 + p1 s + ... + p9 s^9,  Q = 1 + q1 s + ... + q10 s^10   for |x| <= c = 19.0625;
//            = +-1 (the sign of x) for |x| > c;  the result clamped to [-1, 1]
//
// The (9,10) minimax relative rational fit of tanh on [0, 19.0625], see ../rtanh.json. Not Math.tanh and not correctly rounded
// (a few ulps; ../README.md, ../proof/); odd, |RTanh| <= 1, not monotone in double; for every float32 input the float32 store
// Math.fround(rtanh(x)) is the correctly rounded float32 tanh (../proof/).
// Canonical op order (identical to c/rtanh.h, so results are bit-identical to the C functions):
//   a = |x|; if (a > c) return x < 0 ? -1 : 1;  s = x * x;
//   P = p9 * s; P = P + p8; P = P * s; P = P + p7; ...; P = P * s; P = P + p0   (the same for Q with q10 ... q0)
//   y = x * P; y = y / Q; y = y > 1 ? 1 : y; y = y < -1 ? -1 : y
// JS engines never fuse multiply-add and never replace a division by a reciprocal multiply, so plain double arithmetic in this
// order is the canonical double result. NaN -> NaN (NaN > c is false), +-0 -> +-0, +-Infinity -> +-1.
//
// API
//   rtanh(x)                       double                       (= C rtanh_d)
//   rtanhArray(x, y, n)            y[i] = rtanh(x[i])           (y: Float64Array or Array; = C rtanh_d_array)
//   rtanhStoreF32(x, y, n)         y[i] = fround(rtanh(x[i]))   (y: Float32Array; = C rtanh_d_store_f)
//   COEFFS                         { c, p: [p0..p9], q: [q0..q10] } (the exact doubles of ../rtanh.json)
//   n defaults to x.length; y defaults to a new array. Use subarray() for offsets.
const api = (function () {
  'use strict';
  // BEGIN GENERATED constants: tools/make_rtanh.py from ../rtanh.json (do not edit; make_rtanh.py --check verifies)
  const C = 19.0625;                  // 0x1.3100000000000p+4 = bits 4033100000000000
  const P0 = 1.0;                     // 0x1.0000000000000p+0 = bits 3ff0000000000000
  const P1 = 0.15268355069483414;     // 0x1.38b22746f8c5ap-3 = bits 3fc38b22746f8c5a
  const P2 = 0.006107007498212229;    // 0x1.903a957b3316bp-8 = bits 3f7903a957b3316b
  const P3 = 9.869771646332588e-05;   // 0x1.9df7ddb8ba369p-14 = bits 3f19df7ddb8ba369
  const P4 = 7.59538229562879e-07;    // 0x1.97c623af441c4p-21 = bits 3ea97c623af441c4
  const P5 = 2.959095880512105e-09;   // 0x1.96b1ee35ac003p-29 = bits 3e296b1ee35ac003
  const P6 = 5.81317316683105e-12;    // 0x1.9910d16a8a3fcp-38 = bits 3d99910d16a8a3fc
  const P7 = 5.371416647256026e-15;   // 0x1.830d25f0c6915p-48 = bits 3cf830d25f0c6915
  const P8 = 1.9624829919124216e-18;  // 0x1.219c82e035bc8p-59 = bits 3c4219c82e035bc8
  const P9 = 1.8190152712297814e-22;  // 0x1.b7cf978146a78p-73 = bits 3b6b7cf978146a78
  const Q0 = 1.0;                     // 0x1.0000000000000p+0 = bits 3ff0000000000000
  const Q1 = 0.48601688402816745;     // 0x1.f1ae68f8d1b82p-2 = bits 3fdf1ae68f8d1b82
  const Q2 = 0.03477930217426812;     // 0x1.1ce97bad515f9p-5 = bits 3fa1ce97bad515f9
  const Q3 = 0.0008578012057175972;   // 0x1.c1bc21000ddddp-11 = bits 3f4c1bc21000dddd
  const Q4 = 9.447077502766665e-06;   // 0x1.3cfdc7202667ap-17 = bits 3ee3cfdc7202667a
  const Q5 = 5.155968429957515e-08;   // 0x1.bae4f1dff70bfp-25 = bits 3e6bae4f1dff70bf
  const Q6 = 1.4324804895775072e-10;  // 0x1.3b017b845d1aap-33 = bits 3de3b017b845d1aa
  const Q7 = 1.956498067082803e-13;   // 0x1.b8906f4ca2032p-43 = bits 3d4b8906f4ca2032
  const Q8 = 1.1732931057274038e-16;  // 0x1.0e8b001e5df56p-53 = bits 3ca0e8b001e5df56
  const Q9 = 2.3611014141765093e-20;  // 0x1.bdffdbc633912p-66 = bits 3bdbdffdbc633912
  const Q10 = 6.737970004736697e-25;  // 0x1.a10f6581b3021p-81 = bits 3aea10f6581b3021
  // END GENERATED constants
  const fr = Math.fround;

  function rtanh(x) {
    const a = Math.abs(x);
    if (a > C) return x < 0 ? -1 : 1;
    const s = x * x;
    let P = P9 * s; P = P + P8;
    P = P * s; P = P + P7;
    P = P * s; P = P + P6;
    P = P * s; P = P + P5;
    P = P * s; P = P + P4;
    P = P * s; P = P + P3;
    P = P * s; P = P + P2;
    P = P * s; P = P + P1;
    P = P * s; P = P + P0;
    let Q = Q10 * s; Q = Q + Q9;
    Q = Q * s; Q = Q + Q8;
    Q = Q * s; Q = Q + Q7;
    Q = Q * s; Q = Q + Q6;
    Q = Q * s; Q = Q + Q5;
    Q = Q * s; Q = Q + Q4;
    Q = Q * s; Q = Q + Q3;
    Q = Q * s; Q = Q + Q2;
    Q = Q * s; Q = Q + Q1;
    Q = Q * s; Q = Q + Q0;
    let y = x * P;
    y = y / Q;
    y = y > 1 ? 1 : y;
    y = y < -1 ? -1 : y;
    return y;
  }

  function rtanhArray(x, y, n) {
    if (n === undefined) n = x.length;
    if (y === undefined) y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = rtanh(x[i]);
    return y;
  }
  function rtanhStoreF32(x, y, n) {
    if (n === undefined) n = x.length;
    if (y === undefined) y = new Float32Array(n);
    for (let i = 0; i < n; i++) y[i] = fr(rtanh(x[i]));
    return y;
  }

  const api = {
    rtanh, rtanhArray, rtanhStoreF32,
    COEFFS: { c: C, p: [P0, P1, P2, P3, P4, P5, P6, P7, P8, P9], q: [Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q8, Q9, Q10] },
  };
  return api;
})();
export default api;
export const { rtanh, rtanhArray, rtanhStoreF32, COEFFS } = api;
