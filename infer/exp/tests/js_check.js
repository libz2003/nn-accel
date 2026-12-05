// js_check.js -- every JS entry point of crexp.js on an input file, compared bit for bit with reference results.
// usage: node js_check.js inputs.bin ref.bin cats.txt accurate_stride [dump.bin]   -> one JSON object on stdout
//   crexp (per category, with slow-path statistics), crexpArray (whole, chunked, in place), Math.exp after
//   patchMathExp(), _accurate directly on every stride-th eligible input, the F = 384 level on every 10*stride-th, selfTest,
//   and the ambiguity test (a level at F = 128 with a 2^62-unit window on every stride-th input: results it calls certain
//   must be right, the ambiguous ones are settled by F = 384). Also counts how often the engine's own Math.exp differs from
//   RN(e^x) (informative).
'use strict';
const fs = require('fs');
const path = require('path');
const C = require(path.join(__dirname, '..', 'js', 'crexp.js'));
const [inp, refp, catp, strideS, dump] = process.argv.slice(2);
const x = new Float64Array(fs.readFileSync(inp).buffer.slice(0));
const ref = new BigUint64Array(fs.readFileSync(refp).buffer.slice(0));
const N = x.length, stride = +strideS;
const cats = fs.readFileSync(catp, 'utf8').trim().split('\n').map((l) => { const [n, s, c] = l.split(' '); return [n, +s, +c]; });
const y = new Float64Array(N), yb = new BigUint64Array(y.buffer);
const EXP = 0x7ff0000000000000n, MANT = 0xfffffffffffffn, QUIET = 0x0008000000000000n;
const same = (got, want) => ((want & EXP) === EXP && (want & MANT) !== 0n) ? ((got & EXP) === EXP && (got & QUIET) !== 0n) : got === want;
const tmp = new Float64Array(1), tmpb = new BigUint64Array(tmp.buffer);
const bitsOf = (v) => { tmp[0] = v; return tmpb[0]; };
const ENGINE_EXP = Math.exp;
const out = { node: process.version, v8: process.versions.v8, n: N, selftest_bad: C.selfTest(), categories: {} };
let bad = 0, slow = 0, acc = 0, acc2 = 0, unres = 0, engWrong = 0;
for (const [name, s, c] of cats) {
  C.resetStats();
  let b = 0;
  const ex = [];
  for (let i = s; i < s + c; i++) {
    y[i] = C.crexp(x[i]);
    if (!same(yb[i], ref[i])) { if (b < 3) ex.push([x[i], yb[i].toString(16), ref[i].toString(16)]); b++; }
  }
  const st = C.stats();
  let eng = 0; // the engine's own Math.exp (not correctly rounded): how often it differs from RN(e^x)
  for (let i = s; i < s + c; i++) if (!same(bitsOf(ENGINE_EXP(x[i])), ref[i])) eng++;
  out.categories[name] = { n: c, scalar_bad: b, slow: st.slow, accurate: st.accurate192, level2: st.accurate384, unresolved: st.unresolved,
    engine_math_exp_not_rn: eng, examples: ex };
  bad += b; slow += st.slow; acc += st.accurate192; acc2 += st.accurate384; unres += st.unresolved; engWrong += eng;
}
Object.assign(out, { scalar_bad: bad, slow, accurate: acc, level2: acc2, unresolved: unres, engine_math_exp_not_rn: engWrong });
{ // FNV-1a (32 bit, two offset bases) over the bytes of the results, as in c_check.c
  const u8 = new Uint8Array(y.buffer);
  let h1 = 2166136261, h2 = 0x9747b28c;
  for (let i = 0; i < u8.length; i++) { h1 = Math.imul(h1 ^ u8[i], 16777619) >>> 0; h2 = Math.imul(h2 ^ u8[i], 16777619) >>> 0; }
  out.scalar_hash = h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0');
}
if (dump) fs.writeFileSync(dump, Buffer.from(y.buffer));
// arrays
const z = new Float64Array(N), zb = new BigUint64Array(z.buffer);
const cnt = () => { let b = 0; for (let i = 0; i < N; i++) if (!same(zb[i], ref[i])) b++; return b; };
C.crexpArray(x, z, N);
out.array_bad = cnt();
z.fill(0);
for (let i = 0, k = 0; i < N; k++) { const len = Math.min(1 + (k * 7) % 37, N - i); C.crexpArray(x.subarray(i, i + len), z.subarray(i, i + len)); i += len; }
out.array_chunked_bad = cnt();
z.set(x);
C.crexpArray(z, z);
out.array_inplace_bad = cnt();
// Math.exp patched
const restore = C.patchMathExp();
z.fill(0);
for (let i = 0; i < N; i++) z[i] = Math.exp(x[i]);
restore();
out.patched_math_exp_bad = cnt();
out.math_exp_restored = Math.exp !== C.crexp;
// accurate path directly
let an = 0, ab = 0, ln = 0, lb = 0, lamb = 0;
C.resetStats();
for (let i = 0; i < N; i += stride) {
  const v = x[i];
  if (!(Math.abs(v) >= 2 ** -60 && v >= -745.14 && v <= 709.79)) continue;
  an++;
  if (!same(bitsOf(C._accurate(v)), ref[i])) ab++;
  if (an % 10 === 0) {
    const [r, ok] = C._accLevel(v, 384, 31);
    ln++;
    if (!ok) lamb++;
    if (!same(bitsOf(r), ref[i])) lb++;
  }
}
out.accurate_direct = { n: an, bad: ab, level2_calls: C.stats().accurate384 };
out.level384_direct = { n: ln, bad: lb, ambiguous: lamb };
// ambiguity test (as CREXP_TEST_AMBIG in C): a level at F = 128 with a window of 2^62 units is ambiguous for ~1e-4 of the
// inputs; every result it calls certain must be right, and the F = 384 level must settle the ambiguous ones
{
  let n = 0, amb = 0, certainWrong = 0, after = 0, afterWrong = 0;
  const D = 1n << 62n;
  for (let i = 0; i < N; i += stride) {
    const v = x[i];
    if (!(Math.abs(v) >= 2 ** -60 && v >= -745.14 && v <= 709.79)) continue;
    n++;
    const [r, ok] = C._accLevel(v, 128, 13, D);
    if (ok) { if (!same(bitsOf(r), ref[i])) certainWrong++; continue; }
    amb++;
    const [r2, ok2] = C._accLevel(v, 384, 31, D);
    after++;
    if (!ok2 || !same(bitsOf(r2), ref[i])) afterWrong++;
  }
  out.ambiguity_test = { F: 128, deg: 13, D_units: '2^62', n, ambiguous: amb, certain_but_wrong: certainWrong, level384_after_ambiguous: after,
    level384_after_ambiguous_wrong: afterWrong, passed: certainWrong === 0 && afterWrong === 0 && amb > 0 };
}
out.passed = (bad | out.array_bad | out.array_chunked_bad | out.array_inplace_bad | out.patched_math_exp_bad | ab | lb | lamb | unres) === 0
  && out.selftest_bad === 0 && out.math_exp_restored && out.ambiguity_test.passed;
console.log(JSON.stringify(out));
