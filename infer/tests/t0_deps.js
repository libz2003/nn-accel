// T0 (DESIGN.md §8): the dependencies and the JS-side self-checks.
//   crexp's own self-test; rsilu.js coefficients == the rswiglu definition (§2.7: the doubles, their float32 roundings, and
//   rsilu.js's rsiluF32 == tfm.js's own float32 evaluation from the 9 float32 hex values on 200k inputs); 1.2.0: qsilu.js's constant a
//   (double, float32 bits) and qsiluF32 == tfm.js's own float32 QSiLU on 200k inputs; 1.4.0: qsilu.js's double qsilu (the MLP's
//   qsilu) == tfm.js's own double QSiLU on 200k doubles; 1.6.0: rtanh.js's constants == common/rtanh/rtanh.json's hex bits and its
//   rtanh (the MLP's tanh) == tfm.js's own RTanh on 200k doubles and on tfm.js's probe inputs; NNXTfm.selfTest() (golden models);
//   the schema embedded in js/tfm.js == common/spec/schema.json; the golden data is up to date; crsqrt == Math.sqrt (V8: IEEE) on
//   random / hard inputs, and crsqrt still IEEE-correct when Math.sqrt is replaced by one that is off by one ulp half of the time.
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const CRExp = require('../exp/js/crexp.js');
const RSiLU = require('../../common/rsilu/js/rsilu.js');
const NNX = require('../js/tfm.js');
const PT = require('../../common/tests/lib/portable.js');
const ROOT = path.resolve(__dirname, '..');
const res = {};
res.crexpSelfTest = CRExp.selfTest();
const hex = (v) => NNX._f64hex(v);
res.rsiluCoeffs = JSON.stringify(RSiLU.COEFFS.n.map(hex)) === JSON.stringify(['3ff0000000000000', 'bfc47f1ede3bd217', '3f796ea31d8d831e']) &&
  JSON.stringify(RSiLU.COEFFS.d.map(hex)) === JSON.stringify(['4000000000000000', '3fe61507b57965ae', '3fd3fe9027e534a2', '3fc27461670e749e', 'bf83aed4ec8ee0f6', '3f82003460bda4e7']) &&
  RSiLU.COEFFS.TMAX === 1e6;
{ // the float32 coefficients the rswiglu gate uses (since 1.1.0)
  const F = new DataView(new ArrayBuffer(4));
  const fh = (v) => { F.setFloat32(0, v); return F.getUint32(0).toString(16).padStart(8, '0'); };
  const want = ['3f800000', 'be23f8f7', '3bcb7519', '40000000', '3f30a83e', '3e9ff481', '3e13a30b', 'bc1d76a7', '3c1001a3'];
  const have = RSiLU.COEFFS.n.concat(RSiLU.COEFFS.d).map(fh);
  let s0 = 0x1234567n, diff = 0, n = 0;
  const r32 = () => { s0 ^= s0 << 13n; s0 &= (1n << 64n) - 1n; s0 ^= s0 >> 7n; s0 ^= s0 << 17n; s0 &= (1n << 64n) - 1n; return Number(s0 & 0xffffffffn); };
  for (let i = 0; i < 200000; i++, n++) {
    F.setUint32(0, r32());
    const x = F.getFloat32(0), a = RSiLU.rsiluF32(x), b = NNX._rsiluF32Own(x);
    if (!((a !== a && b !== b) || (a === b && 1 / a === 1 / b))) diff++;
  }
  res.rsiluF32Coeffs = { float32Hex: JSON.stringify(have) === JSON.stringify(want), rsiluF32VsOwn: { inputs: n, differ: diff } };
  res.rsiluCoeffs = res.rsiluCoeffs && res.rsiluF32Coeffs.float32Hex && diff === 0;
}
{ // 1.2.0: the qswiglu gate's constant a (double and float32 bits) and qsilu.js's qsiluF32 == tfm.js's own float32 QSiLU on 200k inputs
  const QSiLU = require('../../common/rsilu/js/qsilu.js');
  const F = new DataView(new ArrayBuffer(4));
  const fh = (v) => { F.setFloat32(0, v); return F.getUint32(0).toString(16).padStart(8, '0'); };
  let s0 = 0x7654321n, diff = 0, n = 0;
  const r32 = () => { s0 ^= s0 << 13n; s0 &= (1n << 64n) - 1n; s0 ^= s0 >> 7n; s0 ^= s0 << 17n; s0 &= (1n << 64n) - 1n; return Number(s0 & 0xffffffffn); };
  for (let i = 0; i < 200000; i++, n++) {
    F.setUint32(0, r32());
    const x = F.getFloat32(0), a = QSiLU.qsiluF32(x), b = NNX._qsiluF32Own(x);
    if (!((a !== a && b !== b) || (a === b && 1 / a === 1 / b))) diff++;
  }
  res.qsiluConst = { aHex: hex(QSiLU.COEFFS.a), aF32Hex: fh(QSiLU.COEFFS.a), tmax: QSiLU.COEFFS.TMAX, qsiluF32VsOwn: { inputs: n, differ: diff } };
  res.qsiluConst.ok = res.qsiluConst.aHex === '3ffb4dd0800ddac2' && res.qsiluConst.aF32Hex === '3fda6e84' && res.qsiluConst.tmax === 1e6 && diff === 0;
  // 1.4.0: the double QSiLU (MLP act qsilu) on 200k doubles: random bit patterns and values near [-8, 8]
  const D8 = new DataView(new ArrayBuffer(8));
  let dd = 0, nd = 0;
  for (let i = 0; i < 200000; i++, nd++) {
    let x;
    if (i & 1) { D8.setUint32(0, r32()); D8.setUint32(4, r32()); x = D8.getFloat64(0); } else x = ((r32() & 1) ? -1 : 1) * (1 + r32() / 4294967296 + r32() / 2 ** 64) * 2 ** ((r32() % 7) - 4);
    const a = QSiLU.qsilu(x), b = NNX._qsiluDOwn(x);
    if (!(Object.is(a, b) || (a !== a && b !== b))) dd++;
  }
  res.qsiluConst.qsiluVsOwn = { inputs: nd, differ: dd };
  res.qsiluConst.ok = res.qsiluConst.ok && dd === 0;
}
{ // 1.6.0: the MLP's tanh. rtanh.js's constants (c, p0..p9, q0..q10) = the hex bits of common/rtanh/rtanh.json, the same check as
  // tfm.js's load-time one; rtanh.js's rtanh == tfm.js's own RTanh on 200k doubles (random bit patterns, |x| = m * 2^e with m
  // in [1, 2) and e uniform in [-35, 5], uniform in [12, 17.8] where the high coefficients matter) and on tfm.js's probe inputs
  // (tProbe)
  const RTanh = require('../../common/rtanh/js/rtanh.js');
  const J = JSON.parse(fs.readFileSync(path.join(ROOT, '../common/rtanh/rtanh.json'), 'utf8'));
  const C = RTanh.COEFFS;
  const constsHex = hex(C.c) === J.c_hex && C.p.length === J.p_hex.length && C.q.length === J.q_hex.length &&
    C.p.every((v, i) => hex(v) === J.p_hex[i]) && C.q.every((v, i) => hex(v) === J.q_hex[i]);
  const D8 = new DataView(new ArrayBuffer(8));
  let s1 = 0x0f1e2d3c4b5a6978n, n = 0, diff = 0;
  const r32 = () => { s1 ^= s1 << 13n; s1 &= (1n << 64n) - 1n; s1 ^= s1 >> 7n; s1 ^= s1 << 17n; s1 &= (1n << 64n) - 1n; return Number(s1 & 0xffffffffn); };
  const same = (a, b) => Object.is(a, b) || (a !== a && b !== b);
  for (let i = 0; i < 200000; i++, n++) {
    let x;
    const k = i % 3, sg = (r32() & 1) ? -1 : 1, m = 1 + r32() / 4294967296 + r32() / 2 ** 64;
    if (k === 0) { D8.setUint32(0, r32()); D8.setUint32(4, r32()); x = D8.getFloat64(0); } else if (k === 1) x = sg * m * 2 ** ((r32() % 41) - 35); else x = sg * (12 + (m - 1) * 5.8);
    if (!same(RTanh.rtanh(x), NNX._rtanhOwn(x))) diff++;
  }
  const tp = NNX._tProbe();
  const probeDiff = tp.filter((x) => !same(RTanh.rtanh(x), NNX._rtanhOwn(x))).length;
  res.rtanhConst = { cHex: hex(C.c), constsHex, tfmConstsOk: NNX._rtanhConstsOk(), rtanhVsOwn: { inputs: n, differ: diff }, probe: { inputs: tp.length, differ: probeDiff } };
  res.rtanhConst.ok = constsHex && res.rtanhConst.tfmConstsOk && diff === 0 && probeDiff === 0 && tp.length > 4000;
}
res.nnxSelfTest = NNX.selfTest();
res.embeddedSchema = cp.spawnSync(process.execPath, [path.join(ROOT, 'tools/embed-schema.js'), '--check']).status === 0;
res.goldenUpToDate = cp.spawnSync(process.execPath, [path.join(ROOT, '../common/tools/make-golden.js'), '--check']).status === 0;
// crsqrt
const DV = new DataView(new ArrayBuffer(8));
const fromBits = (b) => { DV.setBigUint64(0, b); return DV.getFloat64(0); };
const bitsOf = (v) => { DV.setFloat64(0, v); return DV.getBigUint64(0); };
let s = 0x9e3779b97f4a7c15n;
const rnd = () => { s ^= s << 13n; s &= (1n << 64n) - 1n; s ^= s >> 7n; s ^= s << 17n; s &= (1n << 64n) - 1n; return s; };
const xs = [];
for (let i = 0; i < 300000; i++) { const x = fromBits(rnd() & 0x7fffffffffffffffn); if (x > 0 && x < Infinity) xs.push(x); }
for (let i = 0; i < 50000; i++) { const r = 1 + Number(rnd() >> 12n) / 2 ** 52; xs.push(r * r, r * r * (1 + 2 ** -52), r * r * 2 ** -1070, r * r * 2 ** 900); }
const sqrt0 = Math.sqrt;
let bad = 0;
for (const x of xs) if (NNX.crsqrt(x) !== sqrt0(x)) bad++;
res.crsqrtVsMathSqrt = { inputs: xs.length, differ: bad };
let flip = 0;
Math.sqrt = function (x) { const r = sqrt0(x); if (!(r > 0) || r === Infinity) return r; flip ^= 1; return flip ? fromBits(bitsOf(r) + (rnd() & 1n ? 1n : -1n)) : r; };
let bad2 = 0;
try { for (const x of xs) if (NNX.crsqrt(x) !== sqrt0(x)) bad2++; } finally { Math.sqrt = sqrt0; }
res.crsqrtWithFaultyMathSqrt = { inputs: xs.length, wrong: bad2, stats: NNX._stats() };
res.pass = res.crexpSelfTest === 0 && res.rsiluCoeffs && res.qsiluConst.ok && res.rtanhConst.ok && res.nnxSelfTest === 0 && res.embeddedSchema && res.goldenUpToDate && bad === 0 && bad2 === 0;
PT.writeJson(path.join(PT.OUT, 't0_deps.json'), res);
console.log(JSON.stringify(res));
process.exitCode = res.pass ? 0 : 1;
