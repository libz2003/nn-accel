// Generate c/nnx_probe.h: the kernel probes of nnx_selftest() (DESIGN.md §6.3, review R2). The C library runs its production
// kernels (LayerNorm, linear layers, MLP layers, attention scores, softmax, attention output, FFN gates, pooling, RSiLU) on the
// inputs below and compares their double intermediates (mu, r, sums, scores, p, z, A/z, S/C, ...) and float outputs bit for bit
// with the values computed here by strict IEEE arithmetic in JS (no fusion, the order of DESIGN.md §5.2; crexp, crsqrt, rsilu;
// the rswiglu gate in float32 since 1.1.0: a' = f32(a), c' = f32(c), rsiluF32(a') * c', each float32 operation emulated exactly
// by a double operation and Math.fround; the qswiglu gate (1.2.0) the same with QSiLU's float32 version qsiluF32).
// The inputs are built so that the forbidden compiler transformations change some compared value: every sum has terms that a
// different order would not absorb (1 followed by many 2^-53), divisions have operands where a / b != a * (1 / b), products sit
// where a fused multiply-add rounds differently. The generator emulates those transformations (k-way interleaved sums, pairwise
// trees, reversed order; reciprocal multiplication; fma; FMAX / max instead of compare + select; for the float32 gate also the
// 1.0.0 double gate, float32 fma in the Horner steps, truncating double -> float32 conversion, no 1e6 guard, flush to zero; for
// the qswiglu gate and QSiLU the same list with QSiLU's fused D * t + 2 and its double gate; 1.4.0: for the MLP's double QSiLU
// a fused D * t + 2, a reciprocal, max instead of the select, no guard, a in float32 and the float32 QSiLU) and fails unless each
// one is detected by its probe group (the qswiglu cases and the QSiLU values form their own group NNX_PG_QSILU, 1.2.0; the double
// QSiLU values, qsilu_d / qsilu_d2 and the production mlp_act of a qsilu MLP, the group NNX_PG_QSILUD, 1.4.0). 1.5.0: RMSNorm
// (rms_rows, the group NNX_PG_RMS, cases from a generator of their own after every 1.4.0 case): other orders of the sum of squares,
// a float32 sum, s * (1 / d), no division, eps outside the sqrt, a sqrt that is not correctly rounded, r = sqrt(1 / z), r off by
// an ulp, x * (r * w), (x * w) * r, x * r in float32, a fused (x r) w + b, +0 added without bias, the bias not added, the mean
// subtracted. 1.6.0: the MLP's tanh (RTanh of common/rtanh: rtanh_d, rtanh_d2 and mlp_act of a tanh MLP, the group NNX_PG_TANH,
// appended after NNX_PG_ALLOC so that no earlier group's bit moves; cases from a third generator of their own after every 1.5.0
// case): fused Horner steps in P or in Q, Estrin's scheme for P or for Q, x * (P / Q), (x P) * (1 / Q) (NNX_TEST_BREAK=29), no
// clamp, a NaN-dropping min / max clamp, no |x| > c branch, flush to zero, the coefficients in float32, each of the 21
// coefficients +-1 ulp (the inputs that catch p7, p8, p9, q1, q8, q9, q10 were found by a search over random doubles, see below),
// and the threshold moved in the code (19, 19.5, c -+ 2^-30, c - 11 ulp, c + 17 ulp).
// `node tools/make-probe.js --check` only checks that c/nnx_probe.h is up to date.
'use strict';
const fs = require('fs');
const path = require('path');
const CRExp = require('../exp/js/crexp.js');
const RSiLU = require('../../common/rsilu/js/rsilu.js');
const QSiLU = require('../../common/rsilu/js/qsilu.js');
const RTanh = require('../../common/rtanh/js/rtanh.js');
const NNX = require('../js/tfm.js');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'c/nnx_probe.h');
const crexp = CRExp.crexp, crsqrt = NNX.crsqrt, rsilu = RSiLU.rsilu, rsiluF32 = RSiLU.rsiluF32;
const f32 = Math.fround;
const D53 = 2 ** -53;

// ------------------------------------------------------------------ bits
const DV = new DataView(new ArrayBuffer(8));
const dbits = (v) => { DV.setFloat64(0, v); return DV.getBigUint64(0); };
const fbits = (v) => { DV.setFloat32(0, v); return DV.getUint32(0); };
const hex64 = (v) => '0x' + dbits(v).toString(16).padStart(16, '0') + 'ull';
const hex32 = (v) => '0x' + fbits(v).toString(16).padStart(8, '0') + 'u';
const sameD = (a, b) => (a !== a && b !== b) || dbits(a) === dbits(b);
const sameF = (a, b) => (a !== a && b !== b) || fbits(a) === fbits(b);

// ------------------------------------------------------------------ deterministic random numbers
let seed = 0x2545f4914f6cdd1dn;
function rnd() { // uniform [0, 1), 53 bits
  seed ^= seed << 13n; seed &= (1n << 64n) - 1n; seed ^= seed >> 7n; seed ^= seed << 17n; seed &= (1n << 64n) - 1n;
  return Number(seed >> 11n) / 2 ** 53;
}
const gauss = () => { let u = 0; while (u === 0) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd()); };
const fg = (s) => f32(gauss() * (s || 1)); // a float32 value

// ------------------------------------------------------------------ exact fma (BigInt), for the emulated fusion only
function dec(v) { // finite v -> [m, e]: v = m * 2^e
  DV.setFloat64(0, v);
  const hi = DV.getUint32(0), lo = DV.getUint32(4);
  const ex = (hi >>> 20) & 0x7ff;
  let m = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo);
  let e = -1074;
  if (ex !== 0) { m |= 1n << 52n; e = ex - 1075; }
  return [hi >>> 31 ? -m : m, e];
}
function roundExact(M, E) { // nearest-even double of M * 2^E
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
  if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)) return a * b + c;
  if (a === 0 || b === 0) return a * b + c;
  const [ma, ea] = dec(a), [mb, eb] = dec(b);
  const P = ma * mb, ep = ea + eb;
  if (c === 0) return roundExact(P, ep);
  const [mc, ec] = dec(c);
  const e = Math.min(ep, ec);
  return roundExact((P << BigInt(ep - e)) + (mc << BigInt(ec - e)), e);
}

// nearest-even float32 of M * 2^E (BigInt M): subnormals down to 2^-149, overflow to +-Inf
function roundExactF32(M, E) {
  if (M === 0n) return 0;
  const neg = M < 0n;
  if (neg) M = -M;
  let shift = M.toString(2).length - 24;
  let exp = E + shift;
  if (exp < -149) { shift += -149 - exp; exp = -149; }
  let q;
  if (shift > 0) {
    const sh = BigInt(shift);
    q = M >> sh;
    const rem = M - (q << sh), half = 1n << (sh - 1n);
    if (rem > half || (rem === half && (q & 1n) === 1n)) q += 1n;
  } else q = M << BigInt(-shift);
  const r = f32(Number(q) * 2 ** exp); // exact unless it overflows (then fround gives +-Inf)
  return neg ? -r : r;
}
function fmaF(a, b, c) { // float32 fma: a * b + c (float32 values) rounded once to float32
  if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c) || a === 0 || b === 0) return f32(a * b + c);
  const [ma, ea] = dec(a), [mb, eb] = dec(b);
  const P = ma * mb, ep = ea + eb;
  if (c === 0) return roundExactF32(P, ep);
  const [mc, ec] = dec(c);
  const e = Math.min(ep, ec);
  return roundExactF32((P << BigInt(ep - e)) + (mc << BigInt(ec - e)), e);
}
const F32B = new DataView(new ArrayBuffer(4));
function truncF32(x) { // double -> float32 rounding toward zero (a wrong conversion mode)
  const r = f32(x);
  if (!Number.isFinite(x) || r === x) return r;
  if (Math.abs(r) <= Math.abs(x)) return r;
  F32B.setFloat32(0, r);
  F32B.setUint32(0, F32B.getUint32(0) - 1);
  return F32B.getFloat32(0);
}
const ftz = (v) => (Math.abs(v) < 2 ** -126 ? (v < 0 || Object.is(v, -0) ? -0 : 0) : v);
// rsilu_f(x) (x a float32 value) with the variant switches: fmaF (fused Horner steps), recipF (p * (1 / D)), maxPos (max(x, 0):
// +0 for -0), noClamp (no t > 1e6 guard), ftz (subnormal inputs / results flushed)
function rsiluF32v(x, v) {
  if (v.ftz) x = ftz(x);
  const C = RSiLU.COEFFS, n = C.n.map(f32), d = C.d.map(f32);
  let t = Math.abs(x);
  if (!v.noClamp && t > 1e6) t = 1e6;
  const step = (acc, k) => (v.fmaF ? fmaF(acc, t, k) : f32(f32(acc * t) + k));
  let N = n[2]; N = step(N, n[1]); N = step(N, n[0]);
  let D = d[5]; for (let k = 4; k >= 0; k--) D = step(D, d[k]);
  const p = f32(-t * N);
  const R = v.recipF ? f32(p * f32(1 / D)) : f32(p / D);
  const pos = v.maxPos ? (x !== x ? x : x > 0 ? x : 0) : x < 0 ? 0 : x;
  const y = f32(pos + R);
  return v.ftz ? ftz(y) : y;
}
// qsilu_f(x) (x a float32 value; 1.2.0) with the same switches: fmaF (D * t + 2 fused), recipF ((-t) * (1 / D)), maxPos, noClamp, ftz
function qsiluF32v(x, v) {
  if (v.ftz) x = ftz(x);
  const a = f32(QSiLU.COEFFS.a);
  let t = Math.abs(x);
  if (!v.noClamp && t > 1e6) t = 1e6;
  let D = f32(a * t);
  D = v.fmaF ? fmaF(D, t, 2) : f32(f32(D * t) + 2);
  const R = v.recipF ? f32(-t * f32(1 / D)) : f32(-t / D);
  const pos = v.maxPos ? (x !== x ? x : x > 0 ? x : 0) : x < 0 ? 0 : x;
  const y = f32(pos + R);
  return v.ftz ? ftz(y) : y;
}

// qsilu_d(x) (1.4.0: the MLP's qsilu activation, double) with the switches fmaD (D * t + 2 fused), recipD ((-t) * (1 / D)), maxPos,
// noClamp, aF32 (a rounded to float32), f32 (the float32 QSiLU of f32(x): NNX_TEST_BREAK=16)
function qsiluDv(x, v) {
  if (v.f32) return qsiluF32v(f32(x), {});
  const a = v.aF32 ? f32(QSiLU.COEFFS.a) : QSiLU.COEFFS.a;
  let t = Math.abs(x);
  if (!v.noClamp && t > 1e6) t = 1e6;
  let D = a * t;
  D = v.fmaD ? fma(D, t, 2) : D * t + 2;
  const R = v.recipD ? -t * (1 / D) : -t / D;
  const pos = v.maxPos ? (x !== x ? x : x > 0 ? x : 0) : x < 0 ? 0 : x;
  return pos + R;
}

// ------------------------------------------------------------------ sums: the canonical order and the forbidden ones
// canonical: s = init; s = s + t[0]; s = s + t[1]; ...   (init: the bias or +0)
const seqSum = (init, t) => { let s = init; for (const x of t) s = s + x; return s; };
const treeSum = (a) => { if (a.length === 1) return a[0]; const h = a.length >> 1; return treeSum(a.slice(0, h)) + treeSum(a.slice(h)); };
const SUMV = {
  acc2: (init, t) => accSum(init, t, 2), acc4: (init, t) => accSum(init, t, 4), acc8: (init, t) => accSum(init, t, 8), acc16: (init, t) => accSum(init, t, 16),
  pairwise: (init, t) => treeSum([init].concat(t)), reverse: (init, t) => { let s = init; for (let j = t.length - 1; j >= 0; j--) s = s + t[j]; return s; },
  initLast: (init, t) => seqSum(0, t) + init,
};
function accSum(init, t, k) { // k interleaved accumulators (a vectorized / unrolled reduction), combined pairwise
  const acc = new Array(k).fill(0);
  acc[0] = init;
  t.forEach((x, j) => { acc[j % k] = acc[j % k] + x; });
  return treeSum(acc);
}

// ------------------------------------------------------------------ the kernels in JS (canonical, with switches for the variants)
// v = { sum: name | null (all sums), musum, vsum, recipDiv (a / b -> a * (1 / b)), fmaOut, fmaV, fmaPV, rPert, maxFmax, reluMax, ... }
const sumOf = (v, which) => (v[which] ? SUMV[v[which]] : v.sum ? SUMV[v.sum] : seqSum);
const div = (v, a, b) => (v.recip ? a * (1 / b) : a / b);

function lnRow(x, g, b, eps, v) {
  const d = x.length;
  let mu = sumOf(v, 'musum')(0, x);
  mu = div(v, mu, d);
  const qs = x.map((xi) => xi - mu);
  let vs;
  if (v.fmaV) { vs = 0; for (const q of qs) vs = fma(q, q, vs); } else vs = sumOf(v, 'vsum')(0, qs.map((q) => q * q));
  let r = 1 / crsqrt(div(v, vs, d) + eps);
  if (v.rPert) r = r * (1 + v.rPert * 2 ** -52);
  const yd = x.map((xi, i) => (v.fmaOut ? fma((xi - mu) * r, g[i], b[i]) : ((xi - mu) * r) * g[i] + b[i]));
  return { mu, r, yd, y: yd.map(f32) };
}
function linRow(W, bias, x, v) { // W: rows of weights (doubles that are float32 values), x: float32 values; v.skip: zero inputs left out
  return W.map((row, i) => sumOf(v)(bias ? bias[i] : 0, row.map((w, j) => w * x[j]).filter((_, j) => !(v.skip && x[j] === 0))));
}
function score(q, k, scale, v) { return sumOf(v)(0, q.map((qe, e) => qe * k[e])) * scale; }
function softmax(att, v) {
  let M = -Infinity;
  for (const s of att) { if (v.maxFmax) { if (s > M || s !== s) M = s; } else if (s > M) M = s; }
  const p = att.map((s) => crexp(s - M));
  return { M, p, z: sumOf(v)(0, p) };
}
function attOut(att, V, vself, pself, z, v) { // V: rows j of dh values
  const dh = V.length ? V[0].length : vself.length;
  const od = [];
  for (let e = 0; e < dh; e++) {
    let A;
    if (v.fmaPV) { A = 0; for (let j = 0; j < att.length; j++) A = fma(att[j], V[j][e], A); if (vself) A = fma(pself, vself[e], A); }
    else {
      const terms = att.map((p, j) => p * V[j][e]);
      if (vself) terms.push(pself * vself[e]);
      A = sumOf(v)(0, terms);
    }
    od.push(div(v, A, z));
  }
  return { od, out: od.map(f32) };
}
function ffnVal(kind, a, c, v) {
  if (kind === 0) return v.reluMax ? (a > 0 ? a : 0) : v.reluMaxnm ? (a !== a ? 0 : a < 0 ? 0 : a === 0 ? 0 : a) : a < 0 ? 0 : a;
  return div(v, a, 1 + crexp(-a)) * c;
}
// the rswiglu gate (1.1.0) -> { g: [a', c'], hid }: a' = f32(a), c' = f32(c), hid = f32(rsilu_f(a') * c'); gateD = the 1.0.0
// double gate f32(rsilu(a) * c); truncConv = conversion toward zero
function gateVal(a, c, v, kind) {
  const conv = v.truncConv ? truncF32 : f32;
  let af = conv(a), cf = conv(c);
  if (v.ftz) { af = ftz(af); cf = ftz(cf); }
  const q = kind === 3; // qswiglu (1.2.0): QSiLU's float32 version; gateD = the double gate f32(qsilu(a) * c)
  if (v.gateD) return { g: [af, cf], hid: f32((q ? QSiLU.qsilu(a) : rsilu(a)) * c) };
  let hid = f32((q ? qsiluF32v(af, v) : rsiluF32v(af, v)) * cf);
  if (v.ftz) hid = ftz(hid);
  return { g: [af, cf], hid };
}

// ------------------------------------------------------------------ the probe cases
const cases = { ln: [], lin: [], mlp: [], sc: [], sm: [], ao: [], ffn: [], pool: [], rs: [] };

// LayerNorm. d = 2^k + 1 rows with 1, then 2^k - 1 values 2^-53, then 2^-k: in the canonical order every 2^-53 is absorbed, the
// sum is 1 + 2^-k and mu = 2^-k exactly; any other order keeps some 2^-53. Plus random rows where mu / d, v / d differ from the
// reciprocal products, and rows with -0, a constant row (variance 0), big and small values.
function lnCase(rows, eps, gs) {
  const d = rows[0].length;
  const g = Array.from({ length: d }, () => f32(1 + gauss() * (gs || 0.3))), b = Array.from({ length: d }, () => fg(0.5));
  cases.ln.push({ rows, d, eps, g, b });
}
function absorbRow(k, first) { // [1, 2^-53 x (2^k - 1), 2^-k] (first = false: the tiny values first, then 1, then 2^-k)
  const n = 2 ** k + 1, row = [];
  if (first !== false) { row.push(1); for (let i = 0; i < n - 2; i++) row.push(D53); }
  else { for (let i = 0; i < n - 2; i++) row.push(D53); row.push(1); }
  row.push(2 ** -k);
  return row.map(f32);
}
function recipRow(d, scale) { // random row where mu / d and v / d both differ from mu * (1 / d), v * (1 / d)
  for (let it = 0; it < 100000; it++) {
    const row = Array.from({ length: d }, () => fg(scale));
    const S = seqSum(0, row), mu = S / d;
    const vs = seqSum(0, row.map((x) => (x - mu) * (x - mu)));
    if (S / d !== S * (1 / d) && vs / d !== vs * (1 / d)) return row;
  }
  throw new Error('recipRow: none found');
}
lnCase([absorbRow(5), absorbRow(5, false), recipRow(33, 1), recipRow(33, 30)], 1e-5);
lnCase([absorbRow(6), recipRow(65, 0.01), Array.from({ length: 65 }, (_, i) => (i % 3 === 0 ? -0 : f32(0.25))).map(f32)], 1e-6);
lnCase([recipRow(7, 1), new Array(7).fill(f32(1.5)), [1e3, -1e-3, 3, -0, 7, 2.5e-7, -40].map(f32)], 1e-5);
lnCase([recipRow(12, 2), recipRow(12, 0.5)], 0.1);
lnCase([[f32(0.75)]], 1e-5); // d = 1: variance 0

// linear layers (lin): the 4-, 2- and 1-row paths, outputs in blocks of 32 / 16 / 8; per output: bias 1, then products 2^-53 that the
// canonical order absorbs (W = 2^-53, x = 1), mixed with random rows
function linCase(nt, nin, nout, hasB) {
  const os = (nout + 7) & ~7;
  const W = [], bias = [];
  for (let i = 0; i < os; i++) {
    const absorb = i < nout && i % 3 === 0;
    W.push(Array.from({ length: nin }, (_, j) => (i >= nout ? 0 : absorb ? (j === 0 ? 1 : D53) : fg(1 / Math.sqrt(nin)))));
    bias.push(i >= nout ? 0 : absorb ? 1 : fg(0.5));
  }
  const X = Array.from({ length: nt }, (_, t) => Array.from({ length: nin }, (_, j) => (t % 2 === 0 ? f32(1) : fg())));
  cases.lin.push({ nt, nin, os, nout, hasB, W, bias, X });
}
linCase(1, 17, 40, true); linCase(2, 9, 16, true); linCase(4, 33, 8, false); linCase(5, 65, 34, true); linCase(3, 1, 8, true); linCase(4, 2, 32, true);

// MLP layers (mlp_lin, float weights, zero inputs skipped): absorbing rows; a -0 bias with a +0 product (full order: +0, skipping: -0)
function mlpCase(nin, nout, hasB, special) {
  const os = (nout + 7) & ~7;
  const x = Array.from({ length: nin }, (_, j) => (j % 4 === 3 ? 0 : j % 7 === 5 ? -0 : j % 2 ? f32(1) : fg()));
  const W = [], bias = [];
  for (let i = 0; i < os; i++) {
    const absorb = i < nout && i % 2 === 0;
    W.push(Array.from({ length: nin }, (_, j) => (i >= nout ? 0 : absorb ? (j === 0 ? 1 : D53) : fg(0.5))));
    bias.push(i >= nout ? 0 : absorb ? 1 : fg(0.5));
  }
  if (special) { // output 1: bias -0, products -0 for every nonzero input, and a +0 input (skipped) with weight 1 in front:
    x[0] = 0; //   the full order gives -0 + (+0) = +0; skipping the zero input without the recompute would give -0 (§5.4 c)
    for (let j = 0; j < nin; j++) W[1][j] = x[j] > 0 ? -0 : 0;
    W[1][0] = 1;
    bias[1] = -0;
  }
  if (!hasB) for (let i = 0; i < os; i++) bias[i] = 0;
  cases.mlp.push({ nin, nout, os, hasB, W, bias, x });
}
mlpCase(19, 12, true, true); mlpCase(40, 33, true, false); mlpCase(8, 3, false, false);

// scores and the candidate's score against itself: dh 1..17, n keys across the 8-key blocks; key 0 / even keys absorb
function scCase(dh, n) {
  const ldk = (n + 2) & ~1;
  const q = Array.from({ length: dh }, (_, e) => (e === 0 ? f32(1) : n % 2 ? f32(1) : fg()));
  const K = []; // K[j][e]
  for (let j = 0; j < n; j++) K.push(Array.from({ length: dh }, (_, e) => (j % 2 === 0 ? (e === 0 ? f32(1) : D53) : fg())));
  const kself = Array.from({ length: dh }, (_, e) => (e === 0 ? f32(1) : D53));
  cases.sc.push({ dh, n, ldk, scale: 1 / crsqrt(dh), q, K, kself });
}
for (const [dh, n] of [[1, 1], [3, 2], [8, 7], [9, 8], [16, 9], [17, 17], [5, 23]]) scCase(dh, n);

// softmax: the maximum first, then scores whose p ~ 0.8 * 2^-53 (absorbed into z = 1 in order, not by any other order);
// random scores; a NaN (skipped by the maximum, FMAX would return it); n across the pairs of the NEON max
function smCase(att) { cases.sm.push({ att }); }
smCase([0].concat(new Array(16).fill(-37)));
smCase(new Array(8).fill(-37).concat([0], new Array(8).fill(-37)));
smCase(Array.from({ length: 9 }, () => gauss() * 3));
smCase(Array.from({ length: 2 }, () => gauss() * 3));
smCase([NaN, 1.5, -2, 0.25]);
smCase([-0.5]);

// attention output: rows j of V (float values), p_j doubles from crexp, z the sum (reciprocal-sensitive), the candidate's own
// value last; dh 1..17 (the 8-blocks, pairs and scalar tail of NEON); the first rows absorb: p = 1, v = 1 then p = 1, v = 2^-53
function aoCase(n, dh, self) {
  const ldv = (dh + 1) & ~1;
  const att = [], V = [];
  for (let j = 0; j < n; j++) {
    if (j < 4) { att.push(1); V.push(Array.from({ length: dh }, (_, e) => (e % 2 === 0 ? (j === 0 ? f32(1) : D53) : fg()))); }
    else { att.push(crexp(-Math.abs(gauss()) * 2)); V.push(Array.from({ length: dh }, () => fg())); }
  }
  const vself = self ? Array.from({ length: dh }, () => fg()) : null;
  const pself = self ? crexp(-0.7) : 0;
  const z = seqSum(0, att) + (self ? pself : 0) + 0.1234567;
  cases.ao.push({ n, dh, ldv, att, V, vself, pself, z });
}
for (const [n, dh, s] of [[5, 8, false], [9, 17, true], [6, 3, true], [12, 16, false], [7, 1, true], [4, 2, false], [10, 9, true]]) aoCase(n, dh, s);

// FFN activations: relu (-0, NaN, signs), swiglu (a / (1 + e) reciprocal-sensitive); rswiglu (float32 gate, since 1.1.0): h = 15
// and 13 run the NEON conversion (4 lanes), rswiglu_ff_gate's 8- and 4-lane blocks and the scalar tail; a, c are doubles (not
// float32 values, like real ff1 outputs) with -0, NaN, +-Inf, |a| > FLT_MAX (-> +-Inf), values that round to 0 / -0, t > 1e6,
// float32 subnormal results, and values at / next to float32 rounding midpoints (nearest even vs truncation)
function ffnCase(kind, rows, h, special) {
  const hp = (h + 7) & ~7;
  const A = [], Cc = [];
  for (let r = 0; r < rows; r++) {
    const a = Array.from({ length: h }, () => f32(gauss() * 3)), c = Array.from({ length: h }, () => fg());
    if (special) { a[0] = -0; if (h > 1) a[1] = NaN; if (h > 2) a[2] = 0; if (h > 3) a[3] = -1e-300; if (h > 4) a[4] = 50; if (h > 5) a[5] = -50; }
    A.push(a); Cc.push(c);
  }
  cases.ffn.push({ kind, rows, h, hp, A, C: Cc });
}
function midpoints() { // a float32 value f, its ulp u: f + u/2 (exact midpoint: ties to even), and the doubles just above / below it
  const f = f32(gauss() * 4);
  F32B.setFloat32(0, f);
  F32B.setUint32(0, F32B.getUint32(0) + 1);
  const m = (f + F32B.getFloat32(0)) / 2;
  const up = m + Math.abs(m) * 2 ** -40, dn = m - Math.abs(m) * 2 ** -40;
  return [m, up, dn];
}
function gateCase(rows, h, special, kind) {
  const hp = (h + 7) & ~7;
  const A = [], Cc = [];
  for (let r = 0; r < rows; r++) {
    const a = Array.from({ length: h }, () => gauss() * 3), c = Array.from({ length: h }, () => gauss());
    if (special === 1 && r === 0) { // specials in a (with ordinary c)
      [-0, 0, NaN, Infinity, -Infinity, 4e38, -4e38, -1e-300, 3e6, -2e7, 1e-39, -3e-39, ...midpoints()].forEach((x, i) => { if (i < h) a[i] = x; });
    }
    if (special === 1 && r === 1) { // specials in c: zero products, rounding to +-0, subnormal results, Inf * 0, NaN
      const cs = [0, -0, 1e-50, -1e-50, 1e-40, 3e-39, -3e-39, Infinity, NaN, -4e38, ...midpoints()];
      cs.forEach((x, i) => { if (i < h) c[i] = x; });
      a[7] = 0; a[8] = 1.5; a[5] = 2; a[6] = -2; // a[7] = 0 with c = Inf: 0 * Inf = NaN; 2 * 3e-39: a subnormal product
    }
    if (special === 2) { const m = midpoints().concat(midpoints(), midpoints()); for (let i = 0; i < h; i++) { if (i % 2) a[i] = m[i % m.length]; else c[i] = m[i % m.length]; } }
    A.push(a); Cc.push(c);
  }
  cases.ffn.push({ kind: kind || 2, rows, h, hp, A, C: Cc });
}
ffnCase(0, 2, 9, true); ffnCase(0, 1, 2, true); ffnCase(1, 2, 9, true); ffnCase(1, 3, 1, false);
gateCase(3, 15, 1); gateCase(2, 13, 2); gateCase(2, 4, 0); gateCase(1, 3, 0); gateCase(1, 1, 0);
// the qswiglu gate (1.2.0, kind 3): the same shapes and specials (group NNX_PG_QSILU in C)
gateCase(3, 15, 1, 3); gateCase(2, 13, 2, 3); gateCase(2, 4, 0, 3); gateCase(1, 3, 0, 3); gateCase(1, 1, 0, 3);

// pooling S / C: C not a power of 2, values where S / C != S * (1 / C)
function poolCase(d, C) {
  const S = [];
  while (S.length < d) { const s = gauss() * 10; if (s / C !== s * (1 / C)) S.push(s); }
  cases.pool.push({ d, C, S });
}
poolCase(9, 3); poolCase(16, 22); poolCase(3, 7);

// RSiLU (rsilu_d): special values and the clamp
cases.rs.push({ x: [0, -0, 1, -1, 0.5, -0.5, 3.75, -3.75, 1e-300, -1e-300, 5e-324, 999999.5, 1e6, 1e6 + 1, -1e7, 1e300, -1e300, Infinity, -Infinity, NaN, 12.345, -7.25e-3] });
cases.rs.push({ x: [1e-39, -1e-39, 3e6, -3e6, 4e38, -4e38, 2.5, -2.5, 7.75, -17.125, 0.1, -0.3, 1.2e-7, -6.5e-5, 41, -96] });
// 1.4.0: inputs where a fused D * t + 2 changes the double QSiLU (about 1 input in 40 does; found by a search over random doubles)
cases.rs.push({ x: [0.9299290180206299, -1.4630355834960938, -1.359026338905096, 0.5318112969398499, -0.8299339413642883, 1.913450837135315, -2.8794169425964355, -0.9653858095407486] });
// the dh = 8 two-row attention kernels (1.3.0; nnx__kprobe runs them on every dh = 8 case too): scores across two 8-key
// blocks and three key pairs (n = 21, ldk = 22: the last pair with the padding key), a key pair only; outputs with the
// candidate's own term (n = 11, 3). Drawn last, so that the random values of all other cases (also the searched ones below) stay
// as they were: their own seed, then the old state back.
{
  const s0 = seed;
  seed = 0x5851f42d4c957f2dn;
  scCase(8, 21); scCase(8, 2);
  aoCase(11, 8, true); aoCase(3, 8, true);
  seed = s0;
}
// +0 scores from -0 products (critic F1): q = +0 against negative keys (also the own key), so every product is -0 and the
// score +0 + -0 + ... = +0. A compiler that folds the +0 start into the first product (-fno-signed-zeros with the 8 e-steps
// unrolled, as scores2_dh8 and self_score(.., 8, ..) in att_two) gives -0. n = 11: an 8-key block and two key pairs. No random
// values drawn.
{
  const dh = 8, n = 11, ldk = (n + 2) & ~1;
  const q = new Array(dh).fill(0);
  const K = Array.from({ length: n }, (_, j) => Array.from({ length: dh }, (_, e) => -f32(1 + ((j + e) % 5) * 0.25)));
  const kself = Array.from({ length: dh }, (_, e) => -f32(0.5 + e));
  cases.sc.push({ dh, n, ldk, scale: 1 / crsqrt(dh), q, K, kself });
}

// ------------------------------------------------------------------ expected values (canonical)
const C0 = {};
const run = {
  ln: (c, v) => c.rows.map((x) => lnRow(x, c.g, c.b, c.eps, v)),
  lin: (c, v) => c.X.map((x) => linRow(c.W, c.hasB ? c.bias : null, x, v)),
  mlp: (c, v) => linRow(c.W.slice(0, c.nout), c.hasB ? c.bias.slice(0, c.nout) : null, c.x, v),
  sc: (c, v) => ({ att: c.K.map((k) => score(c.q, k, c.scale, v)), self: score(c.q, c.kself, c.scale, v) }),
  sm: (c, v) => softmax(c.att, v),
  ao: (c, v) => attOut(c.att, c.V, c.vself, c.pself, c.z, v),
  ffn: (c, v) => c.A.map((a, r) => a.map((ai, i) => (c.kind >= 2 ? gateVal(ai, c.C[r][i], v, c.kind) : ffnVal(c.kind, ai, c.C[r][i], v)))),
  pool: (c, v) => c.S.map((s) => div(v, s, c.C)),
  rs: (c, v) => { const yqd = c.x.map((x) => qsiluDv(x, v)); return { y: c.x.map((x) => rsilu(x)), yf: c.x.map((x) => rsiluF32v(f32(x), v)), yq: c.x.map((x) => qsiluF32v(f32(x), v)), yqd, yqz: yqd.map(f32) }; },
};
// flatten a result into [kind ('d' | 'f'), value] pairs (what the C probe compares)
function flat(kind, r) {
  const o = [];
  const D = (x) => o.push(['d', x]), F = (x) => o.push(['f', x]);
  if (kind === 'ln') for (const q of r) { D(q.mu); D(q.r); q.yd.forEach(D); q.y.forEach(F); }
  else if (kind === 'lin') for (const row of r) row.forEach(D);
  else if (kind === 'mlp') r.forEach(D);
  else if (kind === 'sc') { r.att.forEach(D); D(r.self); }
  else if (kind === 'sm') { D(r.M); r.p.forEach(D); D(r.z); }
  else if (kind === 'ao') { r.od.forEach(D); r.out.forEach(F); }
  else if (kind === 'ffn') {
    for (const row of r) {
      if (typeof row[0] === 'object') { row.forEach((q) => F(q.g[0])); row.forEach((q) => F(q.g[1])); row.forEach((q) => F(q.hid)); }
      else { row.forEach(D); row.forEach((x) => F(f32(x))); }
    }
  }
  else if (kind === 'pool') { r.forEach(D); r.forEach((x) => F(f32(x))); }
  else if (kind === 'rs') { r.y.forEach(D); r.yf.forEach(F); r.yq.forEach(F); r.yqd.forEach(D); r.yqz.forEach(F); }
  else if (kind === 'rms') for (const q of r) { D(q.ms); D(q.r); q.yd.forEach(D); q.y.forEach(F); } // 1.5.0
  else if (kind === 'th') { r.y.forEach(D); r.z.forEach(F); } // 1.6.0
  return o;
}
for (const k of Object.keys(cases)) C0[k] = cases[k].map((c) => run[k](c, {}));
// the emulation here (rsiluF32v without switches) is the rsilu library's rsiluF32 bit for bit on every probe input
for (const c of cases.ffn.filter((q) => q.kind === 2)) for (const row of c.A.concat(c.C)) for (const x of row) {
  const a = rsiluF32v(f32(x), {}), b = rsiluF32(x);
  if (!sameF(a, b)) throw new Error(`rsiluF32v(${x}) = ${a} != rsilu.js rsiluF32 ${b}`);
}
for (const c of cases.rs) for (const x of c.x) if (!sameF(rsiluF32v(f32(x), {}), rsiluF32(x))) throw new Error(`rsiluF32v(${x}) != rsiluF32`);
// the same for QSiLU (1.2.0): qsiluF32v without switches is qsilu.js's qsiluF32 and tfm.js's own float32 QSiLU
for (const c of cases.ffn.filter((q) => q.kind === 3)) for (const row of c.A.concat(c.C)) for (const x of row) {
  const a = qsiluF32v(f32(x), {}), b = QSiLU.qsiluF32(x), o = NNX._qsiluF32Own(x);
  if (!sameF(a, b) || !sameF(a, o)) throw new Error(`qsiluF32v(${x}) = ${a} != qsilu.js qsiluF32 ${b} / tfm.js ${o}`);
}
for (const c of cases.rs) for (const x of c.x) if (!sameF(qsiluF32v(f32(x), {}), QSiLU.qsiluF32(x))) throw new Error(`qsiluF32v(${x}) != qsiluF32`);
// 1.4.0: qsiluDv without switches is qsilu.js's double qsilu and tfm.js's own double QSiLU (the MLP's qsilu)
for (const c of cases.rs) for (const x of c.x) {
  const a = qsiluDv(x, {}), b = QSiLU.qsilu(x), o = NNX._qsiluDOwn(x);
  if (!sameD(a, b) || !sameD(a, o)) throw new Error(`qsiluDv(${x}) = ${a} != qsilu.js qsilu ${b} / tfm.js ${o}`);
}

// ------------------------------------------------------------------ the forbidden transformations must change each group
const SUMS = Object.keys(SUMV), SUMS0 = SUMS.filter((s) => s !== 'initLast'); // sums that start at +0 have no initial value to move
const VARIANTS = {
  ln: [...SUMS0.map((s) => ({ musum: s })), ...SUMS0.map((s) => ({ vsum: s })), { recip: 1 }, { fmaOut: 1 }, { fmaV: 1 }, { rPert: 1 }, { rPert: -1 }],
  lin: SUMS.map((s) => ({ sum: s })),
  mlp: [...SUMS.map((s) => ({ sum: s })), { skip: 1 }],
  sc: SUMS0.map((s) => ({ sum: s })),
  sm: [...SUMS0.map((s) => ({ sum: s })), { maxFmax: 1 }],
  ao: [...SUMS0.map((s) => ({ sum: s })), { recip: 1 }, { fmaPV: 1 }],
  ffn: [{ recip: 1 }, { reluMax: 1 }, { reluMaxnm: 1 }, { gateD: 1 }, { fmaF: 1 }, { recipF: 1 }, { maxPos: 1 }, { noClamp: 1 }, { truncConv: 1 }, { ftz: 1 }],
  pool: [{ recip: 1 }],
  rs: [{ fmaF: 1 }, { recipF: 1 }, { maxPos: 1 }, { noClamp: 1 }, { ftz: 1 }],
};
// a variant the structured cases miss gets a searched random case of its own (e.g. a fused q * q + v changes r on ~13% of rows)
const RANDOM = {
  ln: () => { const d = rnd() < 0.5 ? 9 : 33; lnCase([Array.from({ length: d }, () => fg())], 1e-5); return cases.ln[cases.ln.length - 1]; },
};
const hits = (k, c, r0, v) => { const a = flat(k, r0), b = flat(k, run[k](c, v)); let h = 0; a.forEach(([t, x], j) => { if (!(t === 'd' ? sameD(x, b[j][1]) : sameF(x, b[j][1]))) h++; }); return h; };
const detect = {}, searched = {};
for (const k of Object.keys(VARIANTS)) {
  detect[k] = {};
  for (const v of VARIANTS[k]) {
    const name = Object.entries(v).map(([a, b]) => (b === 1 ? a : `${a}=${b}`)).join(',');
    let hit = cases[k].reduce((h, c, i) => h + hits(k, c, C0[k][i], v), 0);
    for (let it = 0; !hit && RANDOM[k] && it < 100000; it++) {
      const c = RANDOM[k]();
      const r0 = run[k](c, {});
      if (hits(k, c, r0, v)) { C0[k].push(r0); hit = hits(k, c, r0, v); searched[k + ':' + name] = it + 1; } else cases[k].pop();
    }
    detect[k][name] = hit;
    if (!hit) throw new Error(`probe group ${k} does not detect ${name}`);
  }
}
// 1.2.0: the C group NNX_PG_QSILU (the qswiglu gate cases and the QSiLU values) on its own must detect every gate variant, and the
// rswiglu cases on their own (group FFN) too
const QVARIANTS = [{ gateD: 1 }, { fmaF: 1 }, { recipF: 1 }, { maxPos: 1 }, { noClamp: 1 }, { truncConv: 1 }, { ftz: 1 }];
detect.qsilu = {};
detect.rswigluCases = {};
for (const v of QVARIANTS) {
  const name = Object.keys(v)[0];
  let hq = 0, hr = 0;
  cases.ffn.forEach((c, i) => { if (c.kind === 3) hq += hits('ffn', c, C0.ffn[i], v); else if (c.kind === 2) hr += hits('ffn', c, C0.ffn[i], v); });
  if (!v.gateD && !v.truncConv) cases.rs.forEach((c, i) => { const a = C0.rs[i].yq, b = run.rs(c, v).yq; a.forEach((x, j) => { if (!sameF(x, b[j])) hq++; }); });
  detect.qsilu[name] = hq;
  detect.rswigluCases[name] = hr;
  if (!hq) throw new Error(`probe group qsilu does not detect ${name}`);
  if (!hr) throw new Error(`the rswiglu probe cases do not detect ${name}`);
}

// 1.4.0: the C group NNX_PG_QSILUD (the double QSiLU values, also through mlp_act) on its own must detect every variant of the
// MLP's double QSiLU
const QDVARIANTS = [{ fmaD: 1 }, { recipD: 1 }, { maxPos: 1 }, { noClamp: 1 }, { aF32: 1 }, { f32: 1 }];
detect.qsiluD = {};
for (const v of QDVARIANTS) {
  const name = Object.keys(v)[0];
  let h = 0;
  cases.rs.forEach((c, i) => { const r0 = C0.rs[i], r1 = run.rs(c, v); r0.yqd.forEach((x, j) => { if (!sameD(x, r1.yqd[j])) h++; }); r0.yqz.forEach((x, j) => { if (!sameF(x, r1.yqz[j])) h++; }); });
  detect.qsiluD[name] = h;
  if (!h) throw new Error(`probe group qsiluD does not detect ${name}`);
}

// 1.5.0: RMSNorm (DESIGN.md §5.2 (3b)), the C group NNX_PG_RMS. Built after every 1.4.0 case and detection block and drawn from a
// second generator of the same form (rndR, its own state), never from rnd: every existing probe value, case and array name stays.
let seedR = 2408851975724816032n;
function rndR() { // uniform [0, 1), 53 bits (the form of rnd)
  seedR ^= seedR << 13n; seedR &= (1n << 64n) - 1n; seedR ^= seedR >> 7n; seedR ^= seedR << 17n; seedR &= (1n << 64n) - 1n;
  return Number(seedR >> 11n) / 2 ** 53;
}
const gaussR = () => { let u = 0; while (u === 0) u = rndR(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rndR()); };
const fgR = (s) => f32(gaussR() * (s || 1));
// the sums of squares: the canonical order (from +0, in index order) and the forbidden ones (SUMV's from +0, and pair2 = the
// adjacent pairs added first, s + (q0 + q1), as NNX_TEST_BREAK 17)
const RSUMV = Object.assign({}, SUMV, {
  pair2: (init, t) => { let s = init, j = 0; for (; j + 2 <= t.length; j += 2) s = s + (t[j] + t[j + 1]); for (; j < t.length; j++) s = s + t[j]; return s; },
});
// one row of RMSNorm (b null: bias off) with the variant switches: ssum (an order of the sum of squares), f32sum (the sum in
// float32), recip (s * (1 / d)), noDiv (ms = s), epsOut (1 / (sqrt(ms) + eps)), sqrtExpLog (r = 1 / exp(0.5 log z)), rsqrtForm
// (r = sqrt(1 / z)), rPert (r * (1 +- 2^-52)), xrw (x * (r * w)), xwr ((x * w) * r), f32mid (x * r rounded to float32 first),
// fmaOut (fused (x r) w + b on bias rows), biasAddZero (bias off adds +0), noBias (bias on, b not added), muSub (LayerNorm's mean
// subtracted, in the squares and the outputs)
function rmsRow(x, g, b, eps, v) {
  const d = x.length;
  const xs = v.muSub ? (() => { const mu = seqSum(0, x) / d; return x.map((xi) => xi - mu); })() : x;
  let s;
  if (v.f32sum) { s = 0; for (const xi of xs) s = f32(s + f32(xi * xi)); }
  else s = (v.ssum ? RSUMV[v.ssum] : seqSum)(0, xs.map((xi) => xi * xi));
  const ms = v.noDiv ? s : v.recip ? s * (1 / d) : s / d;
  let r = v.epsOut ? 1 / (crsqrt(ms) + eps) : v.sqrtExpLog ? 1 / Math.exp(0.5 * Math.log(ms + eps)) : v.rsqrtForm ? crsqrt(1 / (ms + eps)) : 1 / crsqrt(ms + eps);
  if (v.rPert) r = r * (1 + v.rPert * 2 ** -52);
  const yd = xs.map((xi, i) => {
    const p = v.xrw ? xi * (r * g[i]) : v.xwr ? (xi * g[i]) * r : v.f32mid ? f32(xi * r) * g[i] : (xi * r) * g[i];
    if (b === null) return v.biasAddZero ? p + 0 : p;
    if (v.noBias) return p;
    return v.fmaOut ? fma(xi * r, g[i], b[i]) : p + b[i];
  });
  return { ms, r, yd, y: yd.map(f32) };
}
// cases: { rows, d, eps, g, b (null: bias off), has_b }; rmsCase pushes the rows twice, bias off and bias on (one g, one b)
cases.rms = [];
function rmsCase(rows, eps, gs) {
  const d = rows[0].length;
  const g = Array.from({ length: d }, () => f32(1 + gaussR() * (gs || 0.3))), b = Array.from({ length: d }, () => fgR(0.5));
  cases.rms.push({ rows, d, eps, g, b: null, has_b: 0 });
  cases.rms.push({ rows, d, eps, g, b, has_b: 1 });
}
function sqAbsorbRow(k, first) { // [1, 2^-27 x (2^k - 1), 2^-14]: squares 1, 2^-54 (absorbed by 1 in the canonical order), 2^-28
  const n = 2 ** k + 1, row = [];
  if (first !== false) { row.push(1); for (let i = 0; i < n - 2; i++) row.push(2 ** -27); }
  else { for (let i = 0; i < n - 2; i++) row.push(2 ** -27); row.push(1); }
  row.push(2 ** -14);
  return row.map(f32);
}
function rmsRecipRow(d, scale) { // random row whose sum of squares s has s / d != s * (1 / d)
  for (let it = 0; it < 100000; it++) {
    const row = Array.from({ length: d }, () => fgR(scale));
    const S = seqSum(0, row.map((x) => x * x));
    if (S / d !== S * (1 / d)) return row;
  }
  throw new Error('rmsRecipRow: none found');
}
rmsCase([sqAbsorbRow(5), sqAbsorbRow(5, false), rmsRecipRow(33, 1), rmsRecipRow(33, 30)], 1e-5);
rmsCase([sqAbsorbRow(6), sqAbsorbRow(6, false), rmsRecipRow(65, 0.01), Array.from({ length: 65 }, (_, i) => (i % 3 === 0 ? -0 : f32(0.25)))], 1e-6);
rmsCase([rmsRecipRow(7, 1), new Array(7).fill(f32(1.5)), [1e3, -1e-3, 3, -0, 7, 2.5e-7, -40].map(f32)], 1e-3);
rmsCase([rmsRecipRow(12, 2), rmsRecipRow(12, 0.5), [-0, -0, 0, -0, 1.5, -2, -0, 0, -0, -0.5, -0, 3].map(f32)], 0.1);
rmsCase([[f32(0.75)], [-0]], 2 ** -126); // d = 1
rmsCase([new Array(9).fill(-0), [0, -0, 0, -0, 0, -0, 0, -0, 0]], 1e-5); // all +-0: ms = 0
run.rms = (c, v) => c.rows.map((x) => rmsRow(x, c.g, c.b, c.eps, v));
C0.rms = cases.rms.map((c) => run.rms(c, {}));
// the emulation without switches is js/tfm.js's production rmsNorm bit for bit on every probe row (ms, r, outputs before and after
// rounding)
cases.rms.forEach((c, i) => c.rows.forEach((x, j) => {
  const tr = [], y = new Float32Array(c.d);
  NNX._rmsNorm(Float32Array.from(x), 0, c.d, c.g, c.b, c.eps, y, 0, { add: (k, l, t, e, val) => tr.push(val) }, 1, 0, 0);
  const q = C0.rms[i][j];
  if (!sameD(tr[0], q.ms) || !sameD(tr[1], q.r) || q.yd.some((val, e) => !sameD(val, tr[2 + e]) || !sameF(q.y[e], y[e])))
    throw new Error(`rmsRow != tfm.js rmsNorm (case ${i}, row ${j})`);
}));
// the C group NNX_PG_RMS on its own must detect every variant (a variant the structured cases miss gets a searched random case of
// its own, bias on, from rndR)
const RVARIANTS = [...SUMS0.map((s) => ({ ssum: s })), { ssum: 'pair2' }, { f32sum: 1 }, { recip: 1 }, { noDiv: 1 }, { epsOut: 1 },
  { sqrtExpLog: 1 }, { rsqrtForm: 1 }, { rPert: 1 }, { rPert: -1 }, { xrw: 1 }, { xwr: 1 }, { f32mid: 1 }, { fmaOut: 1 },
  { biasAddZero: 1 }, { noBias: 1 }, { muSub: 1 }];
const RRANDOM = () => {
  const d = rndR() < 0.5 ? 9 : 33;
  const g = Array.from({ length: d }, () => f32(1 + gaussR() * 0.3)), b = Array.from({ length: d }, () => fgR(0.5));
  cases.rms.push({ rows: [Array.from({ length: d }, () => fgR())], d, eps: 1e-5, g, b, has_b: 1 });
  return cases.rms[cases.rms.length - 1];
};
detect.rms = {};
for (const v of RVARIANTS) {
  const name = Object.entries(v).map(([a, b]) => (b === 1 ? a : `${a}=${b}`)).join(',');
  let hit = cases.rms.reduce((h, c, i) => h + hits('rms', c, C0.rms[i], v), 0);
  for (let it = 0; !hit && it < 100000; it++) {
    const c = RRANDOM();
    const r0 = run.rms(c, {});
    if (hits('rms', c, r0, v)) { C0.rms.push(r0); hit = hits('rms', c, r0, v); searched['rms:' + name] = it + 1; } else cases.rms.pop();
  }
  detect.rms[name] = hit;
  if (!hit) throw new Error(`probe group rms does not detect ${name}`);
}

// 1.6.0: RTanh, the MLP's tanh (common/rtanh; DESIGN.md §2.7), the C group NNX_PG_TANH. Built after every 1.5.0 case and detection
// block, its random values from a third generator of the same form (rndT, its own state), never from rnd / rndR: every existing
// probe value, case and array name stays.
let seedT = 0x3c6ef372fe94f82bn;
function rndT() { // uniform [0, 1), 53 bits (the form of rnd)
  seedT ^= seedT << 13n; seedT &= (1n << 64n) - 1n; seedT ^= seedT >> 7n; seedT ^= seedT << 17n; seedT &= (1n << 64n) - 1n;
  return Number(seedT >> 11n) / 2 ** 53;
}
const ftzD = (v) => (Math.abs(v) < 2 ** -1022 ? (v < 0 || Object.is(v, -0) ? -0 : 0) : v);
const stepUlp = (v, d) => { DV.setFloat64(0, v); DV.setBigUint64(0, DV.getBigUint64(0) + BigInt(d)); return DV.getFloat64(0); }; // v > 0
// rtanh_d(x) with the variant switches: fmaP / fmaQ (every Horner step of P / Q fused), estrinP / estrinQ (P / Q by Estrin's
// scheme: pairs c_2j + c_2j+1 s, then Horner in s^2), xPQ (x * (P / Q)), recip ((x P) * (1 / Q): NNX_TEST_BREAK=29), noClamp,
// clampNM (FMINNM / FMAXNM: NaN -> 1), noSat (no |x| > c branch), ftz (subnormal inputs and results flushed), coefF32 (the
// coefficients rounded to float32), coef: [which ('p' | 'q'), k, +-1] (one coefficient one ulp up / down)
// thr: the |x| > c branch with another threshold in the code (RTANH_C itself unchanged)
function rtanhV(x, v) {
  if (v.ftz) x = ftzD(x);
  let p = RTanh.COEFFS.p.slice(), q = RTanh.COEFFS.q.slice();
  if (v.coef) { const [w, k, d] = v.coef; const a = w === 'p' ? p : q; a[k] = stepUlp(a[k], d); }
  if (v.coefF32) { p = p.map(f32); q = q.map(f32); }
  if (!v.noSat && Math.abs(x) > (v.thr === undefined ? RTanh.COEFFS.c : v.thr)) return x < 0 ? -1 : 1;
  const s = x * x;
  const horner = (cs, fused) => {
    const n = cs.length - 1;
    let acc = fused ? fma(cs[n], s, cs[n - 1]) : cs[n] * s + cs[n - 1];
    for (let k = n - 2; k >= 0; k--) acc = fused ? fma(acc, s, cs[k]) : acc * s + cs[k];
    return acc;
  };
  const estrin = (cs) => {
    const e = [];
    for (let j = 0; j < cs.length; j += 2) e.push(j + 1 < cs.length ? cs[j] + cs[j + 1] * s : cs[j]);
    const s2 = s * s;
    let acc = e[e.length - 1];
    for (let j = e.length - 2; j >= 0; j--) acc = acc * s2 + e[j];
    return acc;
  };
  const P = v.estrinP ? estrin(p) : horner(p, v.fmaP), Q = v.estrinQ ? estrin(q) : horner(q, v.fmaQ);
  let y = v.xPQ ? x * (P / Q) : v.recip ? (x * P) * (1 / Q) : (x * P) / Q;
  if (v.clampNM) { y = y !== y || y > 1 ? 1 : y; y = y < -1 ? -1 : y; } else if (!v.noClamp) { y = y > 1 ? 1 : y; y = y < -1 ? -1 : y; }
  return v.ftz ? ftzD(y) : y;
}
cases.th = [];
const C_T = RTanh.COEFFS.c;
// specials: zeros, NaN, infinities, subnormals, x around 2^-30 (below it the result is x), s underflowing, the first drop in double
// (2.6178217030016602e-08), values where the clamp starts acting (17.08 .. 17.74), c and its neighbours, large and huge values
cases.th.push({ x: [0, -0, NaN, Infinity, -Infinity, 5e-324, -5e-324, 2.2250738585072014e-308, -1e-310, 2 ** -30, -(2 ** -30) * (1 + 2 ** -52),
  2 ** -29, 1e-300, -1e-160, 1e-8, 2.6178217030016602e-08, 0.5, -1, 1, 2.5, -3.75, 9.0109, -15.68677, 17.0808, -17.734, C_T, -C_T,
  stepUlp(C_T, 1), -stepUlp(C_T, -1), 20, -25, 1e200, -1e300, 1.7976931348623157e308] });
// 26 inputs, 2 for each of 13 one-ulp coefficient changes (p7, p8, p9, q8, q9, q10 up and down, q1 up) that change the double result
// there (rare for the high coefficients:
// a search over random doubles, half of them in [12, 17.8], drew 1.9 million (q10 + 1 ulp) and 3.9 million (q10 - 1 ulp) inputs to
// find 3 each; signs alternated here, RTanh is odd bit for bit)
cases.th.push({ x: [17.50249084797098, 12.447253058697479, 13.744304252549416, 16.693435564062213, 15.450690897302529, 16.576648622822013,
  15.043799645200195, 17.71541535988789, 15.55500790098824, 17.424646991012505, 17.535091994045708, 15.698050925113774, 2.738065663277592,
  3.533170619285019, 16.4906169834897, 17.753290222491678, 15.24211458969474, 16.4442754183166, 17.782816283086667, 15.234632682008288,
  16.314111340709857, 17.23827976552846, 17.73605269358922, 15.985027412869092, 16.326444680081728, 17.76933069402549].map((x, i) => (i % 2 ? -x : x)) });
// random doubles with full significands: 48 uniform in [-19.5, 19.5], 31 with |x| log-uniform in 2^-30 .. 2^4.5 (odd counts on purpose)
cases.th.push({ x: Array.from({ length: 48 }, () => (rndT() - 0.5) * 39) });
cases.th.push({ x: Array.from({ length: 31 }, () => (rndT() < 0.5 ? -1 : 1) * 2 ** (-30 + rndT() * 34.5)) });
// the threshold: c - 10 ulp is the largest double <= c and c + 17 ulp the smallest double > c where the quotient (without the
// |x| > c branch, clamp kept) is not 1 (checked below), so with these four inputs a threshold moved in the code anywhere outside
// [c - 10 ulp, c + 16 ulp] changes a result, and a threshold inside that range gives the same result for every double
const TH_LO = stepUlp(C_T, -10), TH_HI = stepUlp(C_T, 17);
{
  const q = (x) => rtanhV(x, { noSat: 1 });
  for (let k = -10; k <= 17; k++) if ((q(stepUlp(C_T, k)) !== 1) !== (k === -10 || k === 17)) throw new Error(`tanh threshold inputs: c ${k} ulp`);
}
cases.th.push({ x: [TH_LO, -TH_HI, TH_HI, -TH_LO] });
run.th =(c, v) => { const y = c.x.map((x) => rtanhV(x, v)); return { y, z: y.map(f32) }; };
C0.th = cases.th.map((c) => run.th(c, {}));
// the emulation without switches is rtanh.js's rtanh and tfm.js's own copy (the MLP's tanh) bit for bit on every probe input
for (const c of cases.th) for (const x of c.x) {
  const a = rtanhV(x, {}), b = RTanh.rtanh(x), o = NNX._rtanhOwn(x);
  if (!sameD(a, b) || !sameD(a, o)) throw new Error(`rtanhV(${x}) = ${a} != rtanh.js rtanh ${b} / tfm.js ${o}`);
}
// the C group NNX_PG_TANH on its own must detect every variant (one not detected by the cases above gets a searched random case
// of its own, values uniform in [-19.5, 19.5] from rndT)
const TVARIANTS = [{ fmaP: 1 }, { fmaQ: 1 }, { estrinP: 1 }, { estrinQ: 1 }, { xPQ: 1 }, { recip: 1 }, { noClamp: 1 }, { clampNM: 1 }, { noSat: 1 },
  { ftz: 1 }, { coefF32: 1 }];
for (const w of ['p', 'q']) for (let k = 0; k < RTanh.COEFFS[w].length; k++) for (const d of [1, -1]) TVARIANTS.push({ coef: [w, k, d] });
// a threshold moved in the code: 19, 19.5, c -+ 2^-30, c - 11 ulp, c + 17 ulp (the nearest moves that change a result)
for (const t of [19, 19.5, C_T - 2 ** -30, C_T + 2 ** -30, stepUlp(C_T, -11), TH_HI]) TVARIANTS.push({ thr: t });
const thHits = (c, r0, v) => { const r1 = run.th(c, v); let h = 0; r0.y.forEach((x, j) => { if (!sameD(x, r1.y[j])) h++; }); r0.z.forEach((x, j) => { if (!sameF(x, r1.z[j])) h++; }); return h; };
// thresholds inside [c - 10 ulp, c + 16 ulp] give the same result for every double (above): they must change no probe value
for (const t of [stepUlp(C_T, -10), stepUlp(C_T, -1), stepUlp(C_T, 1), stepUlp(C_T, 16)]) {
  if (cases.th.some((c, i) => thHits(c, C0.th[i], { thr: t }))) throw new Error(`tanh threshold ${t} (equivalent) changes a probe value`);
}
detect.tanh = {};
for (const v of TVARIANTS) {
  const name = v.coef ? `${v.coef[0]}${v.coef[1]}${v.coef[2] > 0 ? '+' : '-'}1ulp` : v.thr !== undefined ? `thr${v.thr}` : Object.keys(v)[0];
  let hit = cases.th.reduce((h, c, i) => h + thHits(c, C0.th[i], v), 0);
  for (let it = 0; !hit && it < 100000; it++) {
    cases.th.push({ x: Array.from({ length: 9 }, () => (rndT() - 0.5) * 39) });
    const r0 = run.th(cases.th[cases.th.length - 1], {});
    const h = thHits(cases.th[cases.th.length - 1], r0, v);
    if (h) { C0.th.push(r0); hit = h; searched['tanh:' + name] = it + 1; } else cases.th.pop();
  }
  detect.tanh[name] = hit;
  if (!hit) throw new Error(`probe group tanh does not detect ${name}`);
}

// ------------------------------------------------------------------ C header
const L = [];
let nid = 0;
const arr64 = (vals) => { const n = `nnx_pr_d${nid++}`; L.push(`static const uint64_t ${n}[${Math.max(vals.length, 1)}] = {${vals.length ? vals.map(hex64).join(', ') : '0'}};`); return n; };
const arr32 = (vals) => { const n = `nnx_pr_f${nid++}`; L.push(`static const uint32_t ${n}[${Math.max(vals.length, 1)}] = {${vals.length ? vals.map(hex32).join(', ') : '0'}};`); return n; };
const tbl = [];
let scratch = 0;
const need = (n) => { scratch = Math.max(scratch, n); };
// LN: x (rows x d floats), g, b (d doubles), want: per row mu, r, yd[d] (doubles) and y[d] (floats)
const lnRows = cases.ln.map((c, i) => {
  const W = C0.ln[i];
  need(c.rows.length * c.d * 4 + 8 * c.d + 64);
  return `{${c.rows.length}, ${c.d}, ${hex64(c.eps)}, ${arr32(c.rows.flat())}, ${arr64(c.g)}, ${arr64(c.b)}, ${arr64(W.flatMap((q) => [q.mu, q.r]))}, ${arr64(W.flatMap((q) => q.yd))}, ${arr32(W.flatMap((q) => q.y))}}`;
});
tbl.push(`static const nnx_pr_ln nnx_pr_ln_cases[${lnRows.length}] = {\n  ${lnRows.join(',\n  ')}\n};`);
const linRows = cases.lin.map((c, i) => {
  need(c.nin * c.os + c.os + c.nt * c.nin + c.nt * (c.nin + 2) + c.nt * c.os + 64);
  const Wt = []; for (let j = 0; j < c.nin; j++) for (let o = 0; o < c.os; o++) Wt.push(c.W[o][j]);
  return `{${c.nt}, ${c.nin}, ${c.os}, ${c.hasB ? 1 : 0}, ${arr64(Wt)}, ${arr64(c.bias)}, ${arr32(c.X.flat())}, ${arr64(C0.lin[i].flat())}}`;
});
tbl.push(`static const nnx_pr_lin nnx_pr_lin_cases[${linRows.length}] = {\n  ${linRows.join(',\n  ')}\n};`);
const mlpRows = cases.mlp.map((c, i) => {
  need(c.nin * c.os + 2 * c.os + 2 * c.nin + 64);
  need(c.nin * c.os / 2 + 2 * c.nin + c.os + 4 * c.os + 4 * c.nin + 3 * c.nin + 64); // the block-kernel probe (4 rows; doubles)
  const Wt = []; for (let j = 0; j < c.nin; j++) for (let o = 0; o < c.os; o++) Wt.push(c.W[o][j]);
  return `{${c.nin}, ${c.nout}, ${c.os}, ${c.hasB ? 1 : 0}, ${arr32(Wt)}, ${arr64(c.bias)}, ${arr32(c.x)}, ${arr64(C0.mlp[i])}}`;
});
tbl.push(`static const nnx_pr_mlp nnx_pr_mlp_cases[${mlpRows.length}] = {\n  ${mlpRows.join(',\n  ')}\n};`);
const scRows = cases.sc.map((c, i) => {
  need(c.dh * c.ldk + 3 * c.dh + c.ldk + 64);
  const Kt = []; for (let e = 0; e < c.dh; e++) for (let j = 0; j < c.ldk; j++) Kt.push(j < c.n ? c.K[j][e] : 0);
  return `{${c.dh}, ${c.n}, ${c.ldk}, ${hex64(c.scale)}, ${arr64(c.q)}, ${arr64(Kt)}, ${arr64(c.kself)}, ${arr64(C0.sc[i].att)}, ${hex64(C0.sc[i].self)}}`;
});
tbl.push(`static const nnx_pr_sc nnx_pr_sc_cases[${scRows.length}] = {\n  ${scRows.join(',\n  ')}\n};`);
const smRows = cases.sm.map((c, i) => {
  need(c.att.length + 8);
  return `{${c.att.length}, ${arr64(c.att)}, ${hex64(C0.sm[i].M)}, ${arr64(C0.sm[i].p)}, ${hex64(C0.sm[i].z)}}`;
});
tbl.push(`static const nnx_pr_sm nnx_pr_sm_cases[${smRows.length}] = {\n  ${smRows.join(',\n  ')}\n};`);
const aoRows = cases.ao.map((c, i) => {
  need(c.n + c.n * c.ldv + c.ldv + 2 * c.dh + 64);
  const Vh = []; for (let j = 0; j < c.n; j++) for (let e = 0; e < c.ldv; e++) Vh.push(e < c.dh ? c.V[j][e] : 0);
  const vs = c.vself ? Array.from({ length: c.ldv }, (_, e) => (e < c.dh ? c.vself[e] : 0)) : [];
  return `{${c.n}, ${c.dh}, ${c.ldv}, ${c.vself ? 1 : 0}, ${arr64(c.att)}, ${arr64(Vh)}, ${arr64(vs)}, ${hex64(c.pself)}, ${hex64(c.z)}, ${arr64(C0.ao[i].od)}, ${arr32(C0.ao[i].out)}}`;
});
tbl.push(`static const nnx_pr_ao nnx_pr_ao_cases[${aoRows.length}] = {\n  ${aoRows.join(',\n  ')}\n};`);
const ffnRows = cases.ffn.map((c, i) => {
  const ys = 2 * c.hp;
  need(c.rows * ys + c.rows * c.h + c.rows * c.hp + 64);
  const Y = []; for (let r = 0; r < c.rows; r++) for (let q = 0; q < ys; q++) Y.push(q < c.h ? c.A[r][q] : q >= c.hp && q < c.hp + c.h ? c.C[r][q - c.hp] : 0);
  if (c.kind >= 2) { // rswiglu, qswiglu: v unused; g: per row a'[h], c'[h]; hid
    const g = C0.ffn[i].flatMap((row) => row.map((q) => q.g[0]).concat(row.map((q) => q.g[1])));
    return `{${c.kind}, ${c.rows}, ${c.h}, ${c.hp}, ${arr64(Y)}, ${arr64([])}, ${arr32(g)}, ${arr32(C0.ffn[i].flat().map((q) => q.hid))}}`;
  }
  return `{${c.kind}, ${c.rows}, ${c.h}, ${c.hp}, ${arr64(Y)}, ${arr64(C0.ffn[i].flat())}, ${arr32([])}, ${arr32(C0.ffn[i].flat().map(f32))}}`;
});
tbl.push(`static const nnx_pr_ffn nnx_pr_ffn_cases[${ffnRows.length}] = {\n  ${ffnRows.join(',\n  ')}\n};`);
const poolRows = cases.pool.map((c, i) => { need(2 * c.d + 64); return `{${c.d}, ${c.C}, ${arr64(c.S)}, ${arr64(C0.pool[i])}, ${arr32(C0.pool[i].map(f32))}}`; });
tbl.push(`static const nnx_pr_pool nnx_pr_pool_cases[${poolRows.length}] = {\n  ${poolRows.join(',\n  ')}\n};`);
const rsRows = cases.rs.map((c, i) => { need(2 * c.x.length + 8); return `{${c.x.length}, ${arr64(c.x)}, ${arr64(C0.rs[i].y)}, ${arr32(C0.rs[i].yf)}, ${arr32(C0.rs[i].yq)}, ${arr64(C0.rs[i].yqd)}, ${arr32(C0.rs[i].yqz)}}`; });
tbl.push(`static const nnx_pr_rs nnx_pr_rs_cases[${rsRows.length}] = {\n  ${rsRows.join(',\n  ')}\n};`);
// RMS (1.5.0; emitted after every 1.4.0 array, so their names stay): x (rows x d floats), g, b (d doubles; b empty when bias off),
// want: per row ms, r, yd[d] (doubles) and y[d] (floats)
const rmsRows = cases.rms.map((c, i) => {
  const W = C0.rms[i];
  need(c.rows.length * c.d * 4 + 8 * c.d + 64);
  return `{${c.rows.length}, ${c.d}, ${c.has_b}, ${hex64(c.eps)}, ${arr32(c.rows.flat())}, ${arr64(c.g)}, ${arr64(c.has_b ? c.b : [])}, ${arr64(W.flatMap((q) => [q.ms, q.r]))}, ${arr64(W.flatMap((q) => q.yd))}, ${arr32(W.flatMap((q) => q.y))}}`;
});
tbl.push(`static const nnx_pr_rms nnx_pr_rms_cases[${rmsRows.length}] = {\n  ${rmsRows.join(',\n  ')}\n};`);
// TANH (1.6.0; emitted after every 1.5.0 array and table, so their names and lines stay): x, y = rtanh_d(x), z = (float)y
const thRows = cases.th.map((c, i) => { need(2 * c.x.length + 8); return `{${c.x.length}, ${arr64(c.x)}, ${arr64(C0.th[i].y)}, ${arr32(C0.th[i].z)}}`; });
tbl.push(`static const nnx_pr_th nnx_pr_th_cases[${thRows.length}] = {\n  ${thRows.join(',\n  ')}\n};`);

const nValues = Object.keys(cases).reduce((a, k) => a + cases[k].reduce((b, c, i) => b + flat(k, C0[k][i]).length, 0), 0);
const text = `/* nnx_probe.h -- GENERATED by tools/make-probe.js. Do not edit by hand.
 * Kernel probes of nnx_selftest() (nnx__kprobe in c/nnx_fwd.c; DESIGN.md §6.3, review R2): inputs and the expected double
 * intermediates / float outputs of the production kernels (bit patterns; NaN = any NaN), computed by strict IEEE arithmetic in
 * JS. ${nValues} values. The inputs make k-way interleaved, pairwise and reversed sums, reciprocal divisions, fused products and
 * FMAX / max instead of compare + select change some of them; for the float32 rswiglu and qswiglu gates also their double gates,
 * fused float32 Horner steps (QSiLU: D * t + 2), truncating conversions, a missing 1e6 guard and flush to zero (checked by the
 * generator, per group; the qswiglu cases and the QSiLU values are the group NNX_PG_QSILU, 1.2.0; the MLP's double QSiLU, qsilu_d,
 * qsilu_d2 and mlp_act, the group NNX_PG_QSILUD, 1.4.0: fused D * t + 2, reciprocal, max, no guard, a in float32, float32 QSiLU).
 * 1.5.0: RMSNorm (rms_rows, bias off and on), the group NNX_PG_RMS: ms, r, outputs before and after rounding; detects other orders
 * and a float32 sum of squares, reciprocal or missing division, eps outside the sqrt, a sqrt not correctly rounded, r = sqrt(1 / z),
 * r off by an ulp, x * (r * w), (x * w) * r, x * r in float32, fma, +0 added without bias, the bias not added, the mean subtracted.
 * 1.6.0: the MLP's tanh (rtanh_d, rtanh_d2 and mlp_act of a tanh MLP), the group NNX_PG_TANH, after NNX_PG_ALLOC so that no earlier
 * group's bit moves: detects fused Horner steps, Estrin's scheme, x * (P / Q), a reciprocal of Q, no clamp, a NaN-dropping clamp,
 * no |x| > c branch, flush to zero, float32 coefficients, each coefficient +-1 ulp and a threshold moved in the code. */
#ifndef NNX_PROBE_H
#define NNX_PROBE_H
enum { NNX_PG_LN = 0, NNX_PG_LIN, NNX_PG_MLP, NNX_PG_SCORE, NNX_PG_SOFTMAX, NNX_PG_ATTOUT, NNX_PG_FFN, NNX_PG_POOL, NNX_PG_RSILU, NNX_PG_QSILU, NNX_PG_QSILUD, NNX_PG_RMS, NNX_PG_ALLOC, NNX_PG_TANH };
#define NNX_PR_SCRATCH ${scratch} /* doubles of scratch the largest case needs */
#define NNX_PR_VALUES ${nValues}
typedef struct { int rows, d; uint64_t eps; const uint32_t *x; const uint64_t *g, *b, *st, *yd; const uint32_t *y; } nnx_pr_ln;
typedef struct { int nt, nin, os, has_b; const uint64_t *Wt, *b; const uint32_t *x; const uint64_t *Y; } nnx_pr_lin;
typedef struct { int nin, nout, os, has_b; const uint32_t *Wt; const uint64_t *b; const uint32_t *x; const uint64_t *Y; } nnx_pr_mlp;
typedef struct { int dh, n, ldk; uint64_t scale; const uint64_t *q, *Kt, *kself, *att; uint64_t self; } nnx_pr_sc;
typedef struct { int n; const uint64_t *att; uint64_t M; const uint64_t *p; uint64_t z; } nnx_pr_sm;
typedef struct { int n, dh, ldv, has_self; const uint64_t *att, *Vh, *vself; uint64_t pself, z; const uint64_t *od; const uint32_t *out; } nnx_pr_ao;
typedef struct { int kind, rows, h, hp; const uint64_t *Y, *v; const uint32_t *g, *hid; } nnx_pr_ffn; /* rswiglu, qswiglu: g = a', c' per row */
typedef struct { int d, C; const uint64_t *S, *pd; const uint32_t *mp; } nnx_pr_pool;
/* y = rsilu_d(x), yf = rsilu_f((float)x), yq = qsilu_f((float)x); yqd = qsilu_d(x), yqz = (float)qsilu_d(x) (1.4.0) */
typedef struct { int n; const uint64_t *x, *y; const uint32_t *yf, *yq; const uint64_t *yqd; const uint32_t *yqz; } nnx_pr_rs;
/* RMSNorm (1.5.0): st = ms, r per row; b empty when has_b is 0 (bias off) */
typedef struct { int rows, d, has_b; uint64_t eps; const uint32_t *x; const uint64_t *g, *b, *st, *yd; const uint32_t *y; } nnx_pr_rms;
/* RTanh (1.6.0): y = rtanh_d(x), z = (float)y */
typedef struct { int n; const uint64_t *x, *y; const uint32_t *z; } nnx_pr_th;
${L.join('\n')}
${tbl.join('\n')}
#endif /* NNX_PROBE_H */
`;
if (process.argv.includes('--check')) {
  const same = fs.existsSync(OUT) && fs.readFileSync(OUT, 'utf8') === text;
  console.log(JSON.stringify({ cProbeUpToDate: same }));
  process.exit(same ? 0 : 1);
}
fs.writeFileSync(OUT, text);
console.log(JSON.stringify({ wrote: path.relative(ROOT, OUT), values: nValues, bytes: text.length, scratch, searched, detected: detect }));
