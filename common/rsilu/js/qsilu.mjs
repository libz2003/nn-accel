// GENERATED from qsilu.js by tools/make_mjs.js; do not edit. ES module: import R from './qsilu.mjs' or
// import { qsilu, qsiluF32, ... } from './qsilu.mjs'. Same functions and results as qsilu.js.
// qsilu.js (as ESM) — QSiLU (the "0/2" rational SiLU) for JavaScript (Node CommonJS: require('./qsilu.js'); browser: <script src="qsilu.js">
// → globalThis.QSiLU; ES modules / "type": "module" projects: qsilu.mjs, generated from this file by tools/make_mjs.js).
//
//   QSiLU(x) = max(x, 0) + R(|x|),  R(t) = -t / (2 + a t^2),  a = 1.7064976694215805  (= x / (2 + a x^2) for x < 0)
//
// C^1-norm optimal a for this one-parameter form (|QSiLU - SiLU| <= 0.0802, |QSiLU' - SiLU'| <= 0.0512), see ../qsilu.json.
// Canonical op order (identical to c/qsilu.h, so results are bit-identical to the C functions):
//   t = |x|; if (t > 1e6) t = 1e6;  D = (a * t) * t + 2;  R = (-t) / D;  y = (x < 0 ? 0 : x) + R
// JS engines never fuse multiply-add, so plain double arithmetic is the canonical double result.
// qsiluF32 is the float32 variant (x' = fround(x), a' = fround(a), Math.fround after every op = C qsilu_f / qsilu_f4 bit for bit).
// Why that is exact: every operand is a float32 value, and for +, -, *, / of two float32 values the double result rounded to float32
// equals the float32 operation rounded once (53 >= 2 * 24 + 2: double rounding is innocuous; also for overflow and subnormals); the
// guard, the comparison and the select are exact. So the result does not depend on the engine (same reasoning as tfm's float32
// rswiglu gate, ../../DESIGN.md §5.5).
//
// API
//   qsilu(x)                       double                       (= C qsilu_d)
//   qsiluF32(x)                    float32 value (as a number)  (= C qsilu_f((float)x))
//   qsiluDeriv(x)                  derivative, 1/2 at x = 0     (= C qsilu_d_deriv)
//   qsiluArray(x, y, n)            y[i] = qsilu(x[i])           (y: Float64Array or Array; = C qsilu_d_array)
//   qsiluStoreF32(x, y, n)         y[i] = fround(qsilu(x[i]))   (y: Float32Array; = C qsilu_d_store_f)
//   qsiluF32Array(x, y, n)         y[i] = qsiluF32(x[i])        (y: Float32Array; = C qsilu_f_array)
//   qswigluGate(a, b, h, n)        h[i] = fround(qsilu(a[i]) * b[i])                      (= C qswiglu_d_gate)
//   qswigluGateF32(a, b, h, n)     h[i] = fround(qsiluF32(a[i]) * fround(b[i]))           (= C qswiglu_f_gate / qswiglu_ff_gate)
//   n defaults to x.length (a.length). Use subarray() for offsets.
const api = (function () {
  'use strict';
  // exact double (repr string from fit02.json, see ../qsilu.json and ../provenance/fit02.json); 0x1.b4dd0800ddac2p+0
  const A = 1.7064976694215805;
  const TMAX = 1e6;
  const fr = Math.fround;
  const AF = fr(A);   // 1.7064976692199707 = 0x1.b4dd08p+0

  function qsilu(x) {
    let t = Math.abs(x);
    if (t > TMAX) t = TMAX;
    let D = A * t;
    D = D * t;
    D = D + 2;
    const R = (-t) / D;
    return (x < 0 ? 0 : x) + R;
  }

  function qsiluF32(x) {
    const xf = fr(x);
    let t = Math.abs(xf);
    if (t > TMAX) t = TMAX;
    let D = fr(AF * t);
    D = fr(D * t);
    D = fr(D + 2);
    const R = fr((-t) / D);
    return fr((xf < 0 ? 0 : xf) + R);
  }

  function qsiluDeriv(x) {
    let t = Math.abs(x);
    if (t > TMAX) t = TMAX;
    let u = A * t;
    u = u * t;
    const D = u + 2;
    const q = D * D;
    const Rp = -((2 - u) / q);
    return x > 0 ? 1 + Rp : -Rp;
  }

  function qsiluArray(x, y, n) {
    if (n === undefined) n = x.length;
    if (y === undefined) y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = qsilu(x[i]);
    return y;
  }
  function qsiluStoreF32(x, y, n) {
    if (n === undefined) n = x.length;
    if (y === undefined) y = new Float32Array(n);
    for (let i = 0; i < n; i++) y[i] = fr(qsilu(x[i]));
    return y;
  }
  function qsiluF32Array(x, y, n) {
    if (n === undefined) n = x.length;
    if (y === undefined) y = new Float32Array(n);
    for (let i = 0; i < n; i++) y[i] = qsiluF32(x[i]);
    return y;
  }
  function qswigluGate(a, b, h, n) {
    if (n === undefined) n = a.length;
    if (h === undefined) h = new Float32Array(n);
    for (let i = 0; i < n; i++) h[i] = fr(qsilu(a[i]) * b[i]);
    return h;
  }
  function qswigluGateF32(a, b, h, n) {
    if (n === undefined) n = a.length;
    if (h === undefined) h = new Float32Array(n);
    for (let i = 0; i < n; i++) h[i] = fr(qsiluF32(a[i]) * fr(b[i]));
    return h;
  }

  const api = {
    qsilu, qsiluF32, qsiluDeriv, qsiluArray, qsiluStoreF32, qsiluF32Array, qswigluGate, qswigluGateF32,
    COEFFS: { a: A, aF32: AF, n: [1], d: [2, 0, A], TMAX },
    MAX_ABS_ERR: 0.0802420882442086,
    MAX_ABS_DERIV_ERR: 0.05120704164351833,
  };
  return api;
})();
export default api;
export const { qsilu, qsiluF32, qsiluDeriv, qsiluArray, qsiluStoreF32, qsiluF32Array, qswigluGate, qswigluGateF32, COEFFS, MAX_ABS_ERR, MAX_ABS_DERIV_ERR } = api;
