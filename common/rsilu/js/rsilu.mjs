// GENERATED from rsilu.js by tools/make_mjs.js; do not edit. ES module: import R from './rsilu.mjs' or
// import { rsilu, rsiluF32, ... } from './rsilu.mjs'. Same functions and results as rsilu.js.
// rsilu.js (as ESM) — RSiLU for JavaScript (Node CommonJS: require('./rsilu.js'); browser: <script src="rsilu.js"> → globalThis.RSiLU;
// ES modules / "type": "module" projects: rsilu.mjs, generated from this file by tools/make_mjs.js).
//
//   RSiLU(x) = max(x, 0) + R(|x|),  R(t) = -t N(t) / D(t),  N = 1 + n1 t + n2 t^2,  D = 2 + d1 t + ... + d5 t^5
//
// Rational C^1-norm approximation of SiLU (|RSiLU - SiLU| <= 2.6182e-4, |RSiLU' - SiLU'| <= 2.2946e-4), see ../coeffs.json.
// Canonical op order (identical to c/rsilu.h, so results are bit-identical to the C functions):
//   t = |x|; if (t > 1e6) t = 1e6;  N = n2; N = N*t + n1; N = N*t + 1;  D = d5; D = D*t + d4; ...; D = D*t + 2;
//   R = (-t * N) / D;  y = (x < 0 ? 0 : x) + R
// JS engines never fuse multiply-add, so plain double arithmetic is the canonical double result.
// rsiluF32 is the float32 variant: Math.fround after every op (= C rsilu_f / rsilu_f4 bit for bit).
//
// API
//   rsilu(x)                       double                       (= C rsilu_d)
//   rsiluF32(x)                    float32 value (as a number)  (= C rsilu_f((float)x))
//   rsiluDeriv(x)                  derivative, 1/2 at x = 0     (= C rsilu_d_deriv)
//   rsiluArray(x, y, n)            y[i] = rsilu(x[i])           (y: Float64Array or Array; = C rsilu_d_array)
//   rsiluStoreF32(x, y, n)         y[i] = fround(rsilu(x[i]))   (y: Float32Array; = C rsilu_d_store_f)
//   rsiluF32Array(x, y, n)         y[i] = rsiluF32(x[i])        (y: Float32Array; = C rsilu_f_array)
//   rswigluGate(a, b, h, n)        h[i] = fround(rsilu(a[i]) * b[i])                      (= C rswiglu_d_gate)
//   rswigluGateF32(a, b, h, n)     h[i] = fround(rsiluF32(a[i]) * fround(b[i]))           (= C rswiglu_f_gate / rswiglu_ff_gate)
//   n defaults to x.length (a.length). Use subarray() for offsets.
const api = (function () {
  'use strict';
  // exact doubles (repr strings from c1fit.json key "sum", see ../coeffs.json and ../provenance/)
  const N1 = -0.16012941218618046, N2 = 0.006209027452172914;
  const D1 = 0.6900671524446602, D2 = 0.31241229911831614, D3 = 0.14417665035299349, D4 = -0.009610808819943344, D5 = 0.008789452745718808;
  // derivative coefficients (k * coefficient, rounded once): N' = N1 + DN1 t, D' = D1 + DD1 t + DD2 t^2 + DD3 t^3 + DD4 t^4
  const DN1 = 0.012418054904345829;
  const DD1 = 0.6248245982366323, DD2 = 0.43252995105898046, DD3 = -0.03844323527977338, DD4 = 0.04394726372859404;
  const TMAX = 1e6;
  const fr = Math.fround;
  const N1F = fr(N1), N2F = fr(N2), D1F = fr(D1), D2F = fr(D2), D3F = fr(D3), D4F = fr(D4), D5F = fr(D5);

  function rsilu(x) {
    let t = Math.abs(x);
    if (t > TMAX) t = TMAX;
    let N = N2;
    N = N * t + N1;
    N = N * t + 1;
    let D = D5;
    D = D * t + D4;
    D = D * t + D3;
    D = D * t + D2;
    D = D * t + D1;
    D = D * t + 2;
    const R = (-t * N) / D;
    return (x < 0 ? 0 : x) + R;
  }

  function rsiluF32(x) {
    const xf = fr(x);
    let t = Math.abs(xf);
    if (t > TMAX) t = TMAX;
    let N = N2F;
    N = fr(fr(N * t) + N1F);
    N = fr(fr(N * t) + 1);
    let D = D5F;
    D = fr(fr(D * t) + D4F);
    D = fr(fr(D * t) + D3F);
    D = fr(fr(D * t) + D2F);
    D = fr(fr(D * t) + D1F);
    D = fr(fr(D * t) + 2);
    const R = fr(fr(-t * N) / D);
    return fr((xf < 0 ? 0 : xf) + R);
  }

  function rsiluDeriv(x) {
    let t = Math.abs(x);
    if (t > TMAX) t = TMAX;
    let N = N2;
    N = N * t + N1;
    N = N * t + 1;
    let D = D5;
    D = D * t + D4;
    D = D * t + D3;
    D = D * t + D2;
    D = D * t + D1;
    D = D * t + 2;
    let Np = DN1;
    Np = Np * t + N1;
    let Dp = DD4;
    Dp = Dp * t + DD3;
    Dp = Dp * t + DD2;
    Dp = Dp * t + DD1;
    Dp = Dp * t + D1;
    const q = N / D;
    const Rp = -q - (t * (Np - q * Dp)) / D;
    return x > 0 ? 1 + Rp : -Rp;
  }

  function rsiluArray(x, y, n) {
    if (n === undefined) n = x.length;
    if (y === undefined) y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = rsilu(x[i]);
    return y;
  }
  function rsiluStoreF32(x, y, n) {
    if (n === undefined) n = x.length;
    if (y === undefined) y = new Float32Array(n);
    for (let i = 0; i < n; i++) y[i] = fr(rsilu(x[i]));
    return y;
  }
  function rsiluF32Array(x, y, n) {
    if (n === undefined) n = x.length;
    if (y === undefined) y = new Float32Array(n);
    for (let i = 0; i < n; i++) y[i] = rsiluF32(x[i]);
    return y;
  }
  function rswigluGate(a, b, h, n) {
    if (n === undefined) n = a.length;
    if (h === undefined) h = new Float32Array(n);
    for (let i = 0; i < n; i++) h[i] = fr(rsilu(a[i]) * b[i]);
    return h;
  }
  function rswigluGateF32(a, b, h, n) {
    if (n === undefined) n = a.length;
    if (h === undefined) h = new Float32Array(n);
    for (let i = 0; i < n; i++) h[i] = fr(rsiluF32(a[i]) * fr(b[i]));
    return h;
  }

  const api = {
    rsilu, rsiluF32, rsiluDeriv, rsiluArray, rsiluStoreF32, rsiluF32Array, rswigluGate, rswigluGateF32,
    COEFFS: { n: [1, N1, N2], d: [2, D1, D2, D3, D4, D5], dn: [N1, DN1], dd: [D1, DD1, DD2, DD3, DD4], TMAX },
    MAX_ABS_ERR: 2.618179459650547e-4,
    MAX_ABS_DERIV_ERR: 2.2945815156092842e-4,
  };
  return api;
})();
export default api;
export const { rsilu, rsiluF32, rsiluDeriv, rsiluArray, rsiluStoreF32, rsiluF32Array, rswigluGate, rswigluGateF32, COEFFS, MAX_ABS_ERR, MAX_ABS_DERIV_ERR } = api;
