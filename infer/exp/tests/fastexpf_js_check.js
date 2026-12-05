// fastexpf_js_check.js -- js/fastexpf.js against the C header, bit for bit. Writes tests/out/fastexpf_js.json.
// Exit status: 0 only if passed, 1 otherwise.
// usage: node fastexpf_js_check.js in.bin out.bin fma_cases.bin
//   in.bin / out.bin: inputs and the C scalar results (fastexpf_check dump: selftest vectors, specials, all 299 ties of
//     n = rint(t), +-65536 bit patterns around every edge, every 257th bit pattern, 2e6 random); compared for fastexpf (Number input),
//     fastexpfArray on a Float32Array (whole, and in place), NaN results: any NaN.
//   fma_cases.bin: (a, b, c, hardware fmaf) records from fastexpf_fma_check; fma32 must match every one.
//   Negative controls (must differ somewhere): fastexpf with an unfused fma (product rounded to float32 first), and with
//   plain Math.round (ties rounded up, not to even: differs on 20 of the 299 ties, all in the dump and in the selftest);
//   informative: the naive fma emulations on the fma cases. All 2^32 inputs: tests/fastexpf_js_all.js.
//   Also: selfTest(), and loading as a classic browser script (globalThis.FastExpF).
'use strict';
const fs = require('fs');
const path = require('path');
const PT = require('../../../common/tests/lib/portable.js');
const vm = require('vm');
const SRC = path.join(__dirname, '..', 'js', 'fastexpf.js');
const F = require(SRC);
const fr = Math.fround;
const [inP, outP, fmaP] = process.argv.slice(2);
const out = {};

function u32file(p) {
  const b = fs.readFileSync(p);
  return new Uint32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
const isNaNBits = (u) => (u & 0x7fffffff) >>> 0 > 0x7f800000;

// ---- selftest, browser global
out.selftest_bad = F.selfTest();
{
  const ctx = vm.createContext({ Math, Float32Array, Float64Array, DataView, ArrayBuffer, Number, Infinity, NaN, Array, Object });
  vm.runInContext(fs.readFileSync(SRC, 'utf8'), ctx, { filename: 'fastexpf.js' });
  out.browser_global_selftest_bad = ctx.FastExpF ? ctx.FastExpF.selfTest() : -1;
}

// ---- fma32 vs hardware fmaf
{
  const R = u32file(fmaP), f = new Float32Array(R.buffer, R.byteOffset, R.length);
  const n = R.length / 4;
  let bad = 0, naiveD = 0, naiveU = 0;
  const ex = [];
  const ok = (y, want) => (isNaNBits(want) ? y !== y : F._bits(y) === want && fr(y) === y);
  for (let i = 0; i < n; i++) {
    const a = f[4 * i], b = f[4 * i + 1], c = f[4 * i + 2], want = R[4 * i + 3];
    if (!ok(F.fma32(a, b, c), want)) { bad++; if (ex.length < 3) ex.push([a, b, c]); }
    if (!ok(fr(a * b + c), want)) naiveD++;
    if (!ok(fr(fr(a * b) + c), want)) naiveU++;
  }
  out.fma32 = { cases: n, wrong: bad, examples: ex, naive_double_rounding_wrong: naiveD, naive_unfused_wrong: naiveU };
}

// ---- fastexpf vs C
const IN = u32file(inP), WANT = u32file(outP);
const N = IN.length;
const X = new Float32Array(IN.buffer, IN.byteOffset, N);
function compare(fn) {
  let bad = 0, nanIn = 0;
  const ex = [];
  for (let i = 0; i < N; i++) {
    const y = fn(X[i]), w = WANT[i];
    if (isNaNBits(IN[i])) nanIn++;
    const good = isNaNBits(w) ? y !== y : (F._bits(y) === w && fr(y) === y);
    if (!good) { bad++; if (ex.length < 3) ex.push(IN[i].toString(16)); }
  }
  return { bad, nanIn, ex };
}
{
  const t0 = process.hrtime.bigint();
  const s = compare(F.fastexpf);
  const ns = Number(process.hrtime.bigint() - t0) / N;
  out.fastexpf = { n: N, nan_inputs: s.nanIn, mismatches: s.bad, examples: s.ex, ns_per_value_incl_check: +ns.toFixed(1) };
  // arrays: Float32Array output (whole), and in place
  const Y = F.fastexpfArray(X);
  const YU = new Uint32Array(Y.buffer);
  const Z = Float32Array.from(X);
  F.fastexpfArray(Z, Z);
  const ZU = new Uint32Array(Z.buffer);
  let badA = 0, badZ = 0;
  for (let i = 0; i < N; i++) {
    const w = WANT[i];
    if (isNaNBits(w)) { if (!isNaNBits(YU[i])) badA++; if (!isNaNBits(ZU[i])) badZ++; continue; }
    if (YU[i] !== w) badA++;
    if (ZU[i] !== w) badZ++;
  }
  out.fastexpfArray = { mismatches: badA, in_place_mismatches: badZ };
}
// ---- negative controls
{
  const unfused = F._make((a, b, c) => fr(fr(a * b) + c));
  out.negative_control_unfused_fma = { mismatches: compare(unfused).bad };
  out.negative_control_half_up_rint = { mismatches: compare(F._make(F.fma32, true)).bad };
}
out.passed = out.selftest_bad === 0 && out.browser_global_selftest_bad === 0 && out.fma32.wrong === 0 && out.fma32.cases > 0 &&
  out.fastexpf.mismatches === 0 && out.fastexpf.n >= 10000000 && out.fastexpfArray.mismatches === 0 &&
  out.fastexpfArray.in_place_mismatches === 0 && out.negative_control_unfused_fma.mismatches > 0 &&
  out.negative_control_half_up_rint.mismatches > 0;
out.node = process.version;
fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
PT.writeJson(path.join(__dirname, 'out', 'fastexpf_js.json'), out, { newline: true });
console.log(JSON.stringify(out));
process.exitCode = out.passed ? 0 : 1;
