// T21 (DESIGN.md §8; library 1.6.0): the MLP activation tanh, z = f32(RTanh(s)) with RTanh the rtanh library's rational tanh in
// double (common/rtanh: x P(s) / Q(s), s = x * x, +-1 for |x| > c = 19.0625, clamped to [-1, 1]; not libm's tanh).
//   a. the activation: >= 10^7 doubles (specials: +-0, +-Inf, NaN, subnormals, 2^-30, c and its neighbours; infer/js/tfm.js's probe
//      inputs tProbe(); windows of +-1000 doubles around +-c, +-2^-30, +-17.0808, +-2^-1022 and +-9.0109; random bit patterns;
//      random doubles of every exponent; uniform in [-20, 20]; log-uniform in [2^-40, 4]; uniform in [16.5, 19.5]; every float32 in
//      [12, c) and in [-1.25, -1)) through the C kernel of the forward passes (mlp_act via `nnx_test act`: NEON in rows of 85, 64
//      and 13 (pairs and the scalar tail), portable in rows of 85 and 13, -O0 (NEON and portable), -O2 generic, -ffp-contract=on
//      (NEON) and fast (NEON and portable), trace (NEON and portable), the forbidden options that compile (unsafe_*); x86_64, x86_64_O0,
//      x86_64_fma_fast, x86_64_fpfast under Rosetta 2), rtanh.js's rtanh (the function a loaded tanh MLP calls: checked to be that
//      function) and its array / store entry points, infer/js/tfm.js's own RTanh (rtanhOwn), and the PyTorch side (lib/t21_torch.py
//      act: MlpModel.activation in float64 = rtanh.py's rtanh_torch, rtanh.py's numpy reference, the storage-point emulation's z,
//      rtanh_ref_store_f): y and z = f32(y) bit for bit, 0 differences. The float32 training path (MlpModel.activation in float32)
//      = torch.tanh bit for bit; the float64 backward = g * (1 - t * t) bit for bit; how many float32 training values differ from
//      the spec's z is reported. relu, rsilu and qsilu through `nnx_test act` = JS too. Coverage: NaN, results +-1 by the threshold,
//      the clamp acting, subnormal and -0 results, subnormal z.
//   b. tanh MLPs (40 random, 8 of Wizard sizes, 18 stress: -0 / zero / big weights, 6 "wide": first layer x 16 so that sums pass
//      17.0808 and c; 1 "zexp": its outputs are its hidden z values, with sums chosen so that RTanh lies next to a float32
//      rounding boundary, see zexpModel) on rows like T12's: JS = an independent dense reference (the full order, tfm.js's own RTanh); forwardBatch =
//      forward (block sizes 1..9, 13, 16, 33, K; padded strides; row lists; rows [] writes nothing; trace on: lastTraces = the
//      single rows' traces). C = JS (`nnx_test run` with batch items: single, row lists, nnx_mlp_batch in chunks of 1, 2, 3, 4, 5,
//      7, 8, 16 and all rows) on every build of T12 d (NEON / portable, -O0 / -O2 / -O3, contraction off / on / fast, trace, the
//      forbidden options that compile, mb_union / mb_rows, ASan + UBSan; x86_64 under Rosetta 2): outputs and traces, 0
//      differences; break29 (a reciprocal of Q) must change some. The Node addon (forward, forwardBatch, traces, info.act) = JS.
//      PyTorch (t21_torch.py models): the canonical-order float64 forward with the model's own activation = JS bit for bit;
//      model.py's own float64 + emulate_f32 forward within 1e-6 (1 + |y|); float32 within 1e-3 on the non-stress models; export of
//      the loaded model = the file. Training smoke (t21_torch.py train: float32 steps, gradcheck / gradgradcheck in float64, compile).
//   c. before / after the 1.5.1 tree (tests/ref/1.5.1, files pinned by sha256): js/tfm.js 1.5.1 and the 1.5.1 C builds (NEON,
//      portable, trace) give the same outputs and traces as JS and the C builds (NEON, portable, trace) now for relu / rsilu /
//      qsilu MLPs (random, Wizard sizes, stress, wide; single, row lists, batches); the same MLPs rewritten by this library's write_model ("nnx-tfm <version>") read by the 1.5.1
//      readers (JS, Python, C) with the same outputs; the 1.5.1 Python package and this one give bit-identical float32, float64 and
//      emulate_f32 outputs on them; the golden models of 1.5.1 are the first cases now, unchanged, then golden-mlp-tanh; the 1.5.1
//      readers (JS, Python, C) refuse an act "tanh" file with E_VALUE at "act".
//   d. negative controls: C builds whose tanh is broken fail nnx_selftest() through the kernel probe group TANH (bit 13): rtanh.h
//      without barriers + -ffp-contract=fast (gate_nobarrier_fast, NEON and portable), NNX_TEST_BREAK=29; rtanh.h copies with every
//      Horner step of P (or of Q) fused, or with the threshold 19 in the code (NEON, portable); an rtanh.h copy whose q10 is 1 ulp
//      off fails nnx_selftest() and refuses
//      tanh MLPs (E_UNSUPPORTED) while relu / rsilu / qsilu MLPs load; an unchanged copy through the same -I is the control. JS: an
//      rtanh.js whose rtanh is missing, rounded to float32 or Math.tanh, or whose COEFFS q10 or c differ, makes load() of a tanh MLP
//      fail with E_UNSUPPORTED (with _noSelfTest, relu / rsilu / qsilu MLPs and the qswiglu transformer still load; selfTest()
//      fails); so does every non-control variant of tests/lib/rtanh-d-mutants.js, each shown to change results on the part a
//      inputs, while the controls change none and load; tfm.js without rtanh.js (browser order: crexp.js, rsilu.js, qsilu.js,
//      sha256.js) throws on load. Python: t21_torch.py neg.
//   e. format and versions: the schema's MLP act enum is [relu, rsilu, qsilu, tanh] (default relu), and infer/js/tfm.js's embedded
//      copy, infer/c/nnx_schema.h (compiled: `nnx_test schemadefault`, NEON and portable), Python (spec.MLP_ACTS, nt.MLP_ACTS) and
//      tools/gen-random.js (MLP_ACTS) equal it; NNX_ACT_TANH = 3, NNX_PG_TANH = bit 13 (QSILUD still bit 10); generated files up
//      to date (schema, golden, probes, bundle); the same library version (at least 1.6.0) in JS, Python, C and the addon;
//      write_model writes act tanh and meta.producer "nnx-tfm <version>"; buildModel writes act tanh; infer/tools/inspect.js shows
//      act tanh; T1 has the tanh cases; rtanh.js's COEFFS = rtanh.json's hex bits.
// Usage: PY=python3 node tests/t21_tanh.js [--workers 6] -> tests/out/t21_tanh.json. Needs the C builds of run_all.sh's c_build
// (infer/tests/c/build.sh all unsafe breaks gate mb asan asan_trace asan_port; x86 with Rosetta 2), infer/node/build.sh and
// infer/build/nnx-tfm.bundle.js (infer/tools/bundle.js; T7 writes it); the 1.5.1 files of tests/ref/1.5.1 (byte copies, checked
// against tests/ref/MANIFEST.tsv). Builds its own variants under tmp/t21. Deletes only tmp/t21/v151, which each run empties and
// fills again from tests/ref/1.5.1; the rest of tmp/t21 is left (large outputs are truncated to 0 bytes after use; each run
// overwrites its files).
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const crypto = require('crypto');
const vm = require('vm');
const NNX = require('../../infer/js/tfm.js');
const RTanh = require('../rtanh/js/rtanh.js');
const RSiLU = require('../rsilu/js/rsilu.js');
const G = require('../tools/gen-random.js');
const S = require('../../infer/tests/lib/seg.js');
const MU = require('./lib/rtanh-d-mutants.js');
const PT = require('./lib/portable.js');
const RF = require('./lib/ref-files.js');

const ROOT = path.resolve(__dirname, '..');
const REPO = path.resolve(ROOT, '..');
const TMP = path.join(ROOT, 'tmp', 't21');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const WORKERS = Number(arg('--workers', 6));
const PY = process.env.PY || 'python3';
const REF = '1.5.1'; // nnx-tfm 1.5.1, the last release before tanh: tests/ref/1.5.1
const REF_VERSION = '1.5.1';
const REF_SHA256 = { 'infer/js/tfm.js': '885c0e78c04de5426a1de29b622b585cdf73d109cc13938a5c92da1f3c747fba',
  'common/spec/golden/golden.json': 'e586f409327fd58a31c63f48ecdff03a769dfdf9a359ad59a4d664e016e61353',
  'infer/c/nnx_golden.h': 'e0107159812421b825f3cc3721181919722a3e96776e225b614b90a7173fbd5e' };
const ACTS_160 = ['relu', 'rsilu', 'qsilu', 'tanh']; // the MLP act enum of 1.6.0 (tanh appended)
const TANH_BIT = 1 << 13; // NNX_PG_TANH (infer/c/nnx_probe.h; after NNX_PG_ALLOC, so no earlier group's bit moved)
const C_TANH = RTanh.COEFFS.c;
const ROSETTA = process.platform === 'darwin' && process.arch === 'arm64' && cp.spawnSync('arch', ['-x86_64', '/usr/bin/true']).status === 0;
const VARIANTS = ['neon', 'port', 'neon_O0', 'port_O0', 'neon_O2_generic', 'contract_on', 'contract_fast', 'port_contract_fast', 'trace', 'trace_port', 'trace_O0',
  'unsafe_assoc', 'unsafe_recip', 'unsafe_afn_nsz', 'unsafe_port_assoc', 'trace_unsafe_assoc', 'trace_unsafe_recip',
  'mb_union', 'mb_rows', 'mb_union_port', 'mb_rows_port', 'mb_union_trace', 'mb_rows_trace', 'asan', 'asan_port', 'asan_trace'];
const X86 = ROSETTA ? ['x86_64', 'x86_64_trace', 'x86_64_fma_fast', 'x86_64_O0', 'x86_64_fpfast', 'x86_64_fpfast_trace'] : [];
const isX86 = (v) => v.startsWith('x86_64');
const drvPath = (v, base) => path.join(base || path.join(ROOT, '../infer/tests/build'), v, 'nnx_test');
const drvCmd = (v, a, base) => (isX86(v) ? ['arch', ['-x86_64', drvPath(v, base), ...a]] : [drvPath(v, base), a]);
const f32 = Math.fround;
const sha = (f) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const placeholder = { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] };
const sameF = (a, b) => a.length === b.length && S.diffCount(a, b) === 0;
const readAB = (p) => { const b = fs.readFileSync(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const clear = (p) => fs.writeFileSync(p, ''); // a large output after use, or a file to be written by the next run (never a stale result)
const cat = (arrs) => { let n = 0; for (const a of arrs) n += a.length; const o = new Float32Array(n); let p = 0; for (const a of arrs) { o.set(a, p); p += a.length; } return o; };
const DV = new DataView(new ArrayBuffer(8));
const ulpStep = (v, k) => { DV.setFloat64(0, v); DV.setBigUint64(0, DV.getBigUint64(0) + BigInt(k)); return DV.getFloat64(0); }; // |v| up (k > 0) / down
const nextUp = (v) => ulpStep(v, 1);
const nextDown = (v) => ulpStep(v, -1);
const hex64 = (v) => { DV.setFloat64(0, v); return DV.getBigUint64(0).toString(16).padStart(16, '0'); };
const semverGE = (v, w) => { const a = v.split('.').map(Number), b = w.split('.').map(Number); for (let i = 0; i < 3; i++) if (a[i] !== b[i]) return a[i] > b[i]; return true; };
function runPool(cmds, W) {
  return new Promise((ok) => {
    let next = 0, running = 0;
    const results = new Array(cmds.length);
    if (!cmds.length) { ok(results); return; }
    const start = () => {
      while (running < W && next < cmds.length) {
        const i = next++;
        running++;
        const p = cp.spawn('nice', ['-n', '10', ...cmds[i]], { stdio: ['ignore', 'ignore', 'pipe'] });
        let err = '';
        p.stderr.on('data', (d) => { err += d; });
        p.on('exit', (code) => { results[i] = { code, err: PT.scrub(err).slice(-400) }; running--; if (next >= cmds.length && running === 0) ok(results); else start(); });
      }
    };
    start();
  });
}
// stored error texts are scrubbed before they are cut (here, in runPool above, and below): a cut inside a path would hide it
// from the scrub at the write
const pyRun = (a) => { const p = cp.spawnSync('nice', ['-n', '10', PY, '-B', path.join(__dirname, 'lib/t21_torch.py'), ...a], { encoding: 'utf8', maxBuffer: 1 << 26, env: Object.assign({}, process.env, { PYTHONDONTWRITEBYTECODE: '1' }) }); return p.status === 0 ? JSON.parse(p.stdout.trim().split('\n').pop()) : { error: PT.scrub(p.stderr || '').slice(-800) }; };
// t21_torch.py train reports its MPS and compile checks as "skipped" (SKIP_MPS or no MPS device, SKIP_COMPILE): they become skip
// records, listed in the result's skippedParts, so that a run without them never reads as complete (pass is unchanged)
const skipped = [];
function torchSkips(train, at) {
  for (const [k, reason] of [['mps', process.env.SKIP_MPS ? PT.REASONS.skipMps : PT.REASONS.noMps], ['compile', PT.REASONS.skipCompile]]) {
    if (train && train[k] === 'skipped') { train[k] = PT.partSkipped(reason, []); skipped.push(`${at}.${k}`); }
  }
  return train;
}

// T21's own fast generator for the 10^7 inputs (xoshiro128**, 32-bit words; its own start constants)
class Fast {
  constructor(a, b, c, d) { this.s = Uint32Array.of(a, b, c, d); }
  next() {
    const s = this.s, rotl = (x, k) => (x << k) | (x >>> (32 - k));
    const r = Math.imul(rotl(Math.imul(s[1], 5), 7), 9) >>> 0;
    const t = s[1] << 9;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 11);
    return r;
  }
  u() { return ((this.next() >>> 5) * 67108864 + (this.next() >>> 6)) / 9007199254740992; } // [0, 1), 53 bits
  sign() { return this.next() & 1 ? -1 : 1; }
  int(a, b) { return a + Math.floor(this.u() * (b - a + 1)); }
}

// ------------------------------------------------------------------ a. the activation on >= 10^7 doubles
function f32Range(lo, hi) { // every float32 in [lo, hi) (lo < hi, same sign), as doubles
  const F = new Float32Array(1), U = new Uint32Array(F.buffer);
  F[0] = lo; const a = U[0]; F[0] = hi; const b = U[0];
  const n = Math.abs(b - a), dir = b > a ? 1 : -1, out = new Float64Array(n);
  for (let i = 0; i < n; i++) { U[0] = a + dir * i; out[i] = F[0]; }
  return out;
}
function actInputs() {
  const f = new Fast(0x7e2a1c35, 0x93b4d0f1, 0x2c5e8a17, 0x6d1f4b09);
  const head = [0, -0, Infinity, -Infinity, NaN, 5e-324, -5e-324, 1e-320, -1e-320, 2.2250738585072014e-308, -2.2250738585072014e-308,
    nextDown(2.2250738585072014e-308), 2 ** -30, -(2 ** -30), nextUp(2 ** -30), nextDown(2 ** -30), 2 ** -29, 1e-300, -1e-300, 1e300, -1e300,
    1.7976931348623157e308, -1.7976931348623157e308, C_TANH, -C_TANH, nextUp(C_TANH), -nextUp(C_TANH), nextDown(C_TANH), -nextDown(C_TANH),
    17.0808, -17.0808, 19, -19, 1, -1, 0.5, -0.5, 2, -2, 9.0109, 15.68677, -15.68677, 3.4028234663852886e38, -3.4028234663852886e38,
    1.401298464324817e-45, -1.401298464324817e-45, 1.1754943508222875e-38, -1.1754943508222875e-38, 1e6, -1e6];
  for (const v of NNX._tProbe()) head.push(v);
  for (const c of [C_TANH, 2 ** -30, 17.0808, 2.2250738585072014e-308, 9.0109]) for (const sg of [1, -1]) for (let k = -1000; k <= 1000; k++) head.push(sg * ulpStep(c, k));
  const parts = [Float64Array.from(head)];
  const fill = (n, g) => { const a = new Float64Array(n); for (let i = 0; i < n; i++) a[i] = g(); return a; };
  const bits = new Float64Array(1000000), BU = new Uint32Array(bits.buffer); // random bit patterns (little endian: lo, hi)
  for (let i = 0; i < BU.length; i++) BU[i] = f.next();
  parts.push(bits);
  parts.push(fill(1000000, () => f.sign() * Math.min((1 + f.u()) * 2 ** f.int(-1074, 1023), Number.MAX_VALUE))); // every exponent
  parts.push(fill(2000000, () => (f.u() - 0.5) * 40)); // uniform in [-20, 20]
  parts.push(fill(1000000, () => f.sign() * (1 + f.u()) * 2 ** f.int(-40, 1))); // log-uniform in [2^-40, 4)
  parts.push(fill(500000, () => f.sign() * (16.5 + 3 * f.u()))); // uniform in [16.5, 19.5]: where the clamp acts and the threshold
  parts.push(f32Range(12, C_TANH)); // every float32 in [12, c)
  parts.push(f32Range(-1.25, -1)); // every float32 in [-1.25, -1)
  let n = 0;
  for (const p of parts) n += p.length;
  const X = new Float64Array(n);
  let o = 0;
  for (const p of parts) { X.set(p, o); o += p.length; }
  return X;
}
function cmpD(a, b) { let d = 0; for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i]) && !(a[i] !== a[i] && b[i] !== b[i])) d++; return { values: a.length, diff: d }; }
function partA(res) {
  const X = actInputs(), N = X.length;
  const inp = path.join(TMP, 'act.in.f64');
  fs.writeFileSync(inp, Buffer.from(X.buffer));
  // JS: the function a loaded tanh MLP calls, rtanh.js's entry points, tfm.js's own RTanh
  const g = NNX._golden().find((q) => q.model.kind === 'mlp' && q.model.act === 'tanh');
  const gm = NNX.load(g.model);
  const yJ = new Float64Array(N), yO = new Float64Array(N);
  for (let i = 0; i < N; i++) { yJ[i] = RTanh.rtanh(X[i]); yO[i] = NNX._rtanhOwn(X[i]); }
  const zJ = Float32Array.from(yJ);
  const out = { inputs: N, js: { goldenModel: g.model.name, mlpCallsRtanhJs: gm.act === 3 && gm.actF === RTanh.rtanh, ownVsRtanhJs: cmpD(yO, yJ),
    arrayVsScalar: cmpD(RTanh.rtanhArray(X), yJ), storeF32VsZ: cmpD(RTanh.rtanhStoreF32(X), zJ) } };
  out.c = {};
  const runs = [['neon', 85], ['neon', 64], ['neon', 13], ['port', 85], ['port', 13], ['neon_O0', 85], ['port_O0', 85], ['neon_O2_generic', 85], ['contract_on', 85],
    ['contract_fast', 85], ['port_contract_fast', 85], ['trace', 85], ['trace_port', 85], ['unsafe_assoc', 85], ['unsafe_recip', 85], ['unsafe_afn_nsz', 85], ['unsafe_port_assoc', 85]]
    .concat(ROSETTA ? [['x86_64', 85], ['x86_64_O0', 85], ['x86_64_fma_fast', 85], ['x86_64_fpfast', 85]] : []);
  const o = path.join(TMP, 'act.out.bin');
  const runAct = (v, h, kind) => {
    clear(o);
    const [cmd, a] = drvCmd(v, ['act', inp, String(h), o, kind]);
    const p = cp.spawnSync('nice', ['-n', '10', cmd, ...a]);
    if (p.status !== 0) return { error: PT.scrub(String(p.stderr)).slice(0, 200) };
    const ab = readAB(o);
    clear(o);
    if (ab.byteLength !== 12 * N) return { error: `output has ${ab.byteLength} bytes, not ${12 * N}` };
    return { y: new Float64Array(ab, 0, N), z: new Float32Array(ab, 8 * N, N) };
  };
  for (const [v, h] of runs) {
    const r = runAct(v, h, 'tanh');
    out.c[`${v}_h${h}`] = r.error ? r : { y: cmpD(r.y, yJ), z: cmpD(r.z, zJ) };
  }
  // relu, rsilu and qsilu through the same kernel (NEON, portable): unchanged
  out.cOtherActs = {};
  for (const v of ['neon', 'port']) for (const kind of ['relu', 'rsilu', 'qsilu']) {
    const r = runAct(v, 85, kind);
    if (r.error) { out.cOtherActs[`${v}_${kind}`] = r; continue; }
    const want = Float64Array.from(X, (s) => (kind === 'relu' ? (s < 0 ? 0 : s) : kind === 'rsilu' ? RSiLU.rsilu(s) : NNX._qsiluDOwn(s)));
    out.cOtherActs[`${v}_${kind}`] = { y: cmpD(r.y, want), z: cmpD(r.z, Float32Array.from(want)) };
  }
  // PyTorch
  const po = path.join(TMP, 'act.torch.bin');
  clear(po);
  const t = pyRun(['act', inp, po]);
  if (t.error) out.torch = t;
  else {
    const ab = readAB(po);
    clear(po);
    if (ab.byteLength !== 28 * N) out.torch = { error: `torch output has ${ab.byteLength} bytes` };
    else {
      const d = (k) => new Float64Array(ab, 8 * k * N, N), fz = (k) => new Float32Array(ab, 16 * N + 4 * k * N, N);
      out.torch = { act64: cmpD(d(0), yJ), ref: cmpD(d(1), yJ), emuZ: cmpD(fz(0), zJ), refStore: cmpD(fz(1), zJ),
        act32VsTorchTanh: t.act32VsTorchTanh, bwdVsNumpy: t.bwdVsNumpy, f32TrainingZDiffersFromSpec: t.act32DiffersFromSpecZ, info: { n: t.n, torch: t.torch } };
    }
  }
  // coverage (the reference function's own branches; clampActs: |x| <= c and the unclamped quotient outside [-1, 1])
  const noClamp = MU.make({ noClamp: true });
  const cov = { yNaN: 0, yByThreshold: 0, clampActs: 0, ySubnormal: 0, yNegZero: 0, zSubnormal: 0, zOneBelowOne: 0 };
  for (let i = 0; i < N; i++) {
    const x = X[i], y = yJ[i], z = zJ[i];
    if (y !== y) cov.yNaN++;
    else if (Math.abs(x) > C_TANH) cov.yByThreshold++;
    else if (Math.abs(noClamp(x)) > 1) cov.clampActs++;
    if (y !== 0 && Math.abs(y) < 2 ** -1022) cov.ySubnormal++;
    if (y === 0 && 1 / y < 0) cov.yNegZero++;
    if (z !== 0 && Math.abs(z) < 2 ** -126) cov.zSubnormal++;
    if (Math.abs(z) === 1 && Math.abs(y) < 1) cov.zOneBelowOne++;
  }
  out.coverage = cov;
  clear(inp);
  const zero = (q) => q && q.diff === 0 && q.values === N;
  out.pass = N >= 1e7 && out.js.mlpCallsRtanhJs && zero(out.js.ownVsRtanhJs) && zero(out.js.arrayVsScalar) && zero(out.js.storeF32VsZ) &&
    Object.keys(out.c).length === runs.length && Object.values(out.c).every((q) => zero(q.y) && zero(q.z)) &&
    Object.keys(out.cOtherActs).length === 6 && Object.values(out.cOtherActs).every((q) => zero(q.y) && zero(q.z)) &&
    !out.torch.error && ['act64', 'ref', 'emuZ', 'refStore'].every((k) => zero(out.torch[k])) && out.torch.act32VsTorchTanh === 0 && out.torch.bwdVsNumpy === 0 &&
    Object.values(out.coverage).every((v) => v > 0);
  res.act = out;
  console.log('act', JSON.stringify(out));
  return X;
}

// ------------------------------------------------------------------ models and rows (as T12 / T14)
const SPECIAL = [NaN, Infinity, -Infinity, 0, -0, 3.4028234663852886e38, -3.4028234663852886e38, 1.401298464324817e-45, -1.401298464324817e-45, 1, -1, 1e-30, 0, -0, 0];
const KINDS = ['bin02', 'bin10', 'bin30', 'bin60', 'bin95', 'gauss', 'wizard', 'zeroPos', 'zeroNeg', 'zero', 'subnormal', 'huge', 'special'];
function rowOf(r, n, kind) {
  const x = new Float32Array(n);
  const bin = /^bin(\d+)$/.exec(kind);
  if (bin) { const p = Number(bin[1]) / 100; for (let j = 0; j < n; j++) { const u = r.u(); x[j] = u < p ? 1 : u < p + 0.03 ? -0 : 0; } return x; }
  if (kind === 'zeroPos') return x;
  if (kind === 'zeroNeg') return x.fill(-0);
  if (kind === 'special') { for (let j = 0; j < n; j++) x[j] = SPECIAL[r.int(0, SPECIAL.length - 1)]; return x; }
  return G.inputs(r, n, kind);
}
function rowsFor(r, n, gi) {
  const out = [];
  const sparse = rowOf(r, n, 'bin10');
  for (let t = 0; t < 4; t++) out.push(sparse.slice()); // identical rows: the union path
  for (let t = 0; t < 3; t++) { const x = new Float32Array(n); for (let j = 0; j < n; j++) if (j % 3 === t) x[j] = r.chance(0.5) ? 1 : f32(r.gauss()); out.push(x); }
  out.push(gi % 2 ? new Float32Array(n).fill(-0) : new Float32Array(n)); // disjoint supports + a zero row: the row path
  for (let t = 0; t < 4; t++) out.push(rowOf(r, n, 'gauss'));
  for (let k = 0; k < 2 * KINDS.length; k++) out.push(rowOf(r, n, KINDS[(k + gi) % KINDS.length]));
  out.push(rowOf(r, n, 'bin02'));
  return out;
}
const WIZ = [[462, [512, 512], 126], [153, [256, 256], 21], [773, [512, 512], 21], [95, [128, 128], 1], [462, [16], 21], [773, [64], 5, false], [153, [], 26], [9, [7, 5], 3]];
// the first layer's weights and bias x 16 (exact in float32 unless they overflow): sums beyond 17.0808 (the clamp) and c
const wide = (W) => { for (const k of ['mlp.0.weight', 'mlp.0.bias']) { const a = W.get(k); if (a) for (let i = 0; i < a.length; i++) a[i] *= 16; } };
function specs(acts, seed) {
  const r = new G.Rng(seed);
  const sp = [];
  for (let i = 0; i < 40; i++) sp.push({ cfg: G.genMlp(r, 2100 + i, { acts }), group: 'random' });
  WIZ.forEach(([nin, hid, nout, bias], i) => sp.push({ cfg: { format: 'nnx-tfm', version: 1, kind: 'mlp', name: 'wiz' + i, inputs: { x: nin }, hidden: hid, act: acts[i % acts.length], bias: bias !== false, outputs: { n: nout } }, group: 'wizardSize' }));
  const rs = new G.Rng(seed + 1);
  const WST = ['negzero', 'zero', 'big', 'negzero', null, 'negzero'];
  for (let i = 0; i < 18; i++) {
    const c = G.genMlp(rs, 2200 + i, { acts });
    if (i % 3 === 0) c.bias = true;
    sp.push({ cfg: c, group: 'stress', wstress: WST[i % WST.length] });
  }
  const rw = new G.Rng(seed + 2);
  for (let i = 0; i < 6; i++) {
    const c = G.genMlp(rw, 2300 + i, { acts });
    if (!c.hidden.length) c.hidden = [9];
    c.bias = true;
    sp.push({ cfg: c, group: 'wide', post: wide });
  }
  return sp;
}
function buildAll(sp, seed, dir) {
  const r = new G.Rng(seed);
  fs.mkdirSync(dir, { recursive: true });
  return sp.map((s, i) => {
    const cfg = Object.assign({}, s.cfg, { name: 't21m' + i });
    const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
    const W = G.weights(r, lay, { stress: s.wstress || undefined });
    if (s.post) s.post(W);
    const b = NNX.buildModel(cfg, W, { file: `m${i}.bin` });
    const rowsX = rowsFor(r, cfg.inputs.x, i);
    const nr = r.int(1, Math.min(cfg.outputs.n, 9));
    const list = [];
    for (let k = 0; k < nr; k++) list.push(r.int(0, cfg.outputs.n - 1));
    list.push(list[0]);
    const base = path.join(dir, `m${i}`);
    fs.writeFileSync(base + '.json', b.json);
    fs.writeFileSync(base + '.bin', b.bin);
    fs.writeFileSync(base + '.in.f32', Buffer.from(cat(rowsX).buffer));
    return { i, group: s.group, cfg: b.config, T: Object.fromEntries([...W]), json: b.json, bin: b.bin, rowsX, list, base, file: base + '.json', act: b.config.act };
  });
}
// a tanh MLP whose outputs are its hidden z values (so that a tanh path that differs from RTanh by a few double ulps changes an
// output, also in forwardBatch's block path with trace off): inputs (1, 1) in every row; H hidden units whose sums
// s = (b + w0) + w1 are chosen doubles t (exactly: w1 = f32(t), w0 = f32(t - w1), b = t - w1 - w0, a float32), t found next to
// atanh of a float32 midpoint m (the middle of two neighbouring float32 values) so that RTanh(t) is as close to m as the doubles
// near atanh(m) allow; the last layer is the identity (weight 1 on the diagonal, 0 elsewhere, bias 0), so output i = z_i
function zexpModel(dir, i) {
  const H = 256, F = new Float32Array(1), U = new Uint32Array(F.buffer);
  const nextF = (f) => { F[0] = f; U[0]++; return F[0]; }; // next float32 above f > 0
  const ys = [];
  for (let k = 0; k < 96; k++) ys.push(2 ** (-20 + (20 * k) / 96)); // log-uniform in [2^-20, 1)
  for (let k = 0; k < 128; k++) ys.push(0.5 + ((0.5 - 2 ** -20) * k) / 128); // uniform in [0.5, 1 - 2^-20)
  for (let k = 0; k < 32; k++) ys.push(1 - (k + 1) * 2 ** -24); // the top float32 values below 1 (m up to 1 - 2^-25)
  const W0 = new Float32Array(H * 2), B0 = new Float32Array(H), W1 = new Float32Array(H * H), B1 = new Float32Array(H);
  const st = { units: H, maxDistUlp: 0, sumsExact: 0 };
  ys.forEach((y0, u) => {
    const f = f32(y0), m = (f + nextF(f)) / 2, um = ulpStep(m, 1) - m;
    // a bracket lo < hi of doubles with RTanh(lo) < m < RTanh(hi), bisected down to neighbours, then the nearest of the doubles
    // within 300 of them
    const t0 = Math.atanh(m);
    let dl = 2 ** -40 * Math.max(t0, 1), lo = t0 - dl, hi = t0 + dl;
    while (!(RTanh.rtanh(lo) < m && RTanh.rtanh(hi) > m)) { dl *= 2; lo = t0 - dl; hi = t0 + dl; }
    while (nextUp(lo) < hi) { const mid = (lo + hi) / 2, q = mid > lo && mid < hi ? mid : nextUp(lo); if (RTanh.rtanh(q) < m) lo = q; else hi = q; }
    let best = null, bd = Infinity;
    for (let j = -300; j <= 300; j++) { const t = ulpStep(lo, j), d = Math.abs(RTanh.rtanh(t) - m); if (d < bd) { bd = d; best = t; } }
    const t = u % 2 ? -best : best;
    const w1 = f32(t), w0 = f32(t - w1), b = f32(t - w1 - w0);
    if ((b + w0) + w1 === t) st.sumsExact++;
    st.maxDistUlp = Math.max(st.maxDistUlp, bd / um);
    W0[2 * u] = w0; W0[2 * u + 1] = w1; B0[u] = b; W1[u * H + u] = 1;
  });
  const cfg = { format: 'nnx-tfm', version: 1, kind: 'mlp', name: 't21m' + i, inputs: { x: 2 }, hidden: [H], act: 'tanh', bias: true, outputs: { n: H } };
  const W = new Map([['mlp.0.weight', W0], ['mlp.0.bias', B0], ['mlp.1.weight', W1], ['mlp.1.bias', B1]]);
  const b = NNX.buildModel(cfg, W, { file: `m${i}.bin` });
  const rowsX = Array.from({ length: 9 }, () => Float32Array.of(1, 1));
  const list = [0, 1, 128, 255, 0];
  const base = path.join(dir, `m${i}`);
  fs.writeFileSync(base + '.json', b.json);
  fs.writeFileSync(base + '.bin', b.bin);
  fs.writeFileSync(base + '.in.f32', Buffer.from(cat(rowsX).buffer));
  return { M: { i, group: 'zexp', cfg: b.config, T: Object.fromEntries([...W]), json: b.json, bin: b.bin, rowsX, list, base, file: base + '.json', act: b.config.act }, st };
}

// the dense reference (§5.2 (6), the full order; tanh = tfm.js's own RTanh, qsilu = its own QSiLU, rsilu.js, relu); counts the
// hidden sums of tanh layers: above c, and where the clamp acts (|s| <= c, unclamped quotient outside [-1, 1])
const TCOV = { sums: 0, aboveC: 0, clampActs: 0 };
const NOCLAMP = MU.make({ noClamp: true });
function refForward(cfg, T, x, rows) {
  const dims = [cfg.inputs.x].concat(cfg.hidden || [], [cfg.outputs.n]);
  const bias = cfg.bias !== false;
  const act = cfg.act === 'tanh' ? NNX._rtanhOwn : cfg.act === 'qsilu' ? NNX._qsiluDOwn : cfg.act === 'rsilu' ? RSiLU.rsilu : cfg.act === 'relu' ? (s) => (s < 0 ? 0 : s) : null;
  if (!act) throw new Error(`refForward: unknown act ${cfg.act}`);
  let h = x;
  const y = new Float32Array(dims[dims.length - 1]);
  for (let l = 0; l + 1 < dims.length; l++) {
    const W = T[`mlp.${l}.weight`], b = bias ? T[`mlp.${l}.bias`] : null, nin = dims[l], nout = dims[l + 1];
    const last = l + 2 === dims.length;
    const z = new Float32Array(nout);
    const list = last && rows ? rows : null;
    const nr = list ? list.length : nout;
    for (let k = 0; k < nr; k++) {
      const i = list ? list[k] : k;
      let s = b !== null ? b[i] : 0;
      for (let j = 0; j < nin; j++) s += W[i * nin + j] * h[j];
      if (last) y[i] = s;
      else {
        if (cfg.act === 'tanh' && !rows) { TCOV.sums++; if (Math.abs(s) > C_TANH) TCOV.aboveC++; else if (Math.abs(NOCLAMP(s)) > 1) TCOV.clampActs++; }
        z[i] = act(s);
      }
    }
    h = z;
  }
  return y;
}
function items(models, tag) {
  const out = [];
  for (const M of models) {
    const K = M.rowsX.length;
    const it = { model: M.file, in: M.base + '.in.f32', contexts: K, k: [], single: 1, rows: M.list, batch: [1, 2, 3, 4, 5, 7, 8, 16, K], bpad: M.i % 2 ? 3 : 0, tag };
    out.push(it);
    fs.writeFileSync(M.base + 'e.json', M.json);
    out.push(Object.assign({}, it, { model: M.base + 'e.json', rows: [], batch: [4, 3], bpad: 1 }));
  }
  return out;
}
const segOf = (it, who) => it.model.replace(/\.json$/, `.${who}.seg`);
// C (variant v, driver under base) against the JS segments: one output name for every variant, marked "not written" before the
// run, so a driver that writes nothing is counted as an error, never compared with an earlier variant's output
async function runVariant(its, v, base) {
  const chunks = Array.from({ length: Math.max(1, Math.min(WORKERS, 4)) }, () => []);
  its.forEach((it, i) => {
    const fb = segOf(it, 'c');
    clear(fb);
    fs.writeFileSync(fb + '.json', JSON.stringify({ error: 'not written by this run' }));
    chunks[i % chunks.length].push(Object.assign({}, it, { out: fb }));
  });
  const cmds = chunks.map((ch, w) => { const jf = path.join(TMP, `job-${w}-${its[0].tag}.json`); fs.writeFileSync(jf, JSON.stringify({ items: ch })); const [c, a] = drvCmd(v, ['run', jf], base); return [c, ...a]; });
  const rr = await runPool(cmds, chunks.length);
  const tot = { values: 0, diff: 0, traces: 0, traceDiff: 0, structure: 0, errors: 0, exit: rr.map((x) => x.code), bad: [] };
  its.forEach((it, i) => {
    const fa = segOf(it, 'js'), fb = segOf(it, 'c');
    let meta = null;
    try { meta = JSON.parse(fs.readFileSync(fb + '.json', 'utf8')); } catch (e) { meta = { error: String(e) }; }
    if (meta.error) { tot.errors++; return; }
    const r = S.compare(S.readSegs(fa), S.readSegs(fb));
    for (const k of ['values', 'diff', 'traces', 'traceDiff', 'structure']) tot[k] += r[k];
    if ((r.diff || r.traceDiff || r.structure) && tot.bad.length < 8) tot.bad.push({ i, diff: r.diff, traceDiff: r.traceDiff, structure: r.structure, first: r.firstDiff });
    clear(fb);
  });
  return tot;
}

// ------------------------------------------------------------------ b. tanh MLPs: JS, C, Node, PyTorch
async function partB(res) {
  const models = buildAll(specs(['tanh'], 2101), 2104, path.join(TMP, 'b'));
  const zx = zexpModel(path.join(TMP, 'b'), models.length); // appended last: the other models keep their weights
  models.push(zx.M);
  const b = { models: models.length, byGroup: {}, zexp: zx.st, js: { rows: 0, refDiff: 0, listDiff: 0, batchCalls: 0, batchRowDiff: 0, batchListDiff: 0, emptyListWrote: 0, traceBatchDiff: 0 } };
  for (const M of models) b.byGroup[M.group] = (b.byGroup[M.group] || 0) + 1;
  const st0 = NNX._stats().mlp;
  const BS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 33];
  const J = b.js;
  for (const M of models) {
    const m = NNX.load(M.json, M.bin), mt = NNX.load(M.json, M.bin, { trace: true });
    const K = M.rowsX.length, nI = m.nIn, nO = m.nOut, X = cat(M.rowsX);
    const single = [], singleL = [], traces = [];
    for (let k = 0; k < K; k++) {
      const x = X.subarray(k * nI, (k + 1) * nI);
      const y = m.forward(x);
      J.rows++;
      if (!sameF(y, refForward(M.cfg, M.T, x))) J.refDiff++;
      const yl = m.forward(x, null, M.list);
      const want = refForward(M.cfg, M.T, x, M.list);
      if (!sameF(Float32Array.from(M.list, (q) => yl[q]), Float32Array.from(M.list, (q) => want[q]))) J.listDiff++;
      mt.forward(x);
      traces.push(mt.lastTrace);
      single.push(y); singleL.push(yl);
    }
    for (const B of BS.concat([K])) for (const pad of [0, 3]) {
      const st = nI + pad, off = pad ? 5 : 0;
      const Xb = new Float32Array(off + K * st).fill(NaN);
      for (let k = 0; k < K; k++) Xb.set(X.subarray(k * nI, (k + 1) * nI), off + k * st);
      const Y = new Float32Array(K * nO).fill(-7), YL = new Float32Array(K * nO).fill(-7), YE = new Float32Array(K * nO).fill(-7);
      for (let k0 = 0; k0 < K; k0 += B) {
        const R = Math.min(B, K - k0);
        m.forwardBatch(Xb, R, { offset: off + k0 * st, stride: st, out: Y.subarray(k0 * nO) });
        m.forwardBatch(Xb, R, { offset: off + k0 * st, stride: st, out: YL.subarray(k0 * nO), rows: M.list });
        m.forwardBatch(Xb, R, { offset: off + k0 * st, stride: st, out: YE.subarray(k0 * nO), rows: [] });
        J.batchCalls += 3;
      }
      for (let k = 0; k < K; k++) {
        if (!sameF(Y.subarray(k * nO, (k + 1) * nO), single[k])) J.batchRowDiff++;
        const yl = YL.subarray(k * nO, (k + 1) * nO);
        for (let q = 0; q < nO; q++) {
          const w = M.list.includes(q) ? singleL[k][q] : -7;
          if (!(Object.is(yl[q], w) || (yl[q] !== yl[q] && w !== w))) { J.batchListDiff++; break; }
        }
      }
      if (YE.some((v) => v !== -7)) J.emptyListWrote++;
    }
    const Yt = mt.forwardBatch(X, K);
    if (mt.lastTraces.length !== K || mt.lastTraces.some((t, k) => t !== traces[k])) J.traceBatchDiff++;
    for (let k = 0; k < K; k++) if (!sameF(Yt.subarray(k * nO, (k + 1) * nO), single[k])) J.batchRowDiff++;
  }
  const st1 = NNX._stats().mlp;
  J.paths = Object.fromEntries(Object.keys(st1).map((k) => [k, st1[k] - (st0[k] || 0)]));
  J.tanhSums = Object.assign({}, TCOV);
  J.pass = J.refDiff === 0 && J.listDiff === 0 && J.batchRowDiff === 0 && J.batchListDiff === 0 && J.emptyListWrote === 0 && J.traceBatchDiff === 0 &&
    zx.st.sumsExact === zx.st.units && zx.st.maxDistUlp <= 1 && J.rows > 1500 && ['sparse', 'dense', 'fix0', 'union', 'rows'].every((k) => J.paths[k] > 0) && TCOV.aboveC > 0 && TCOV.clampActs > 0;
  console.log('b js', JSON.stringify(J));
  // C = JS
  const its = items(models, 'b');
  const { runItem } = require('../../infer/tests/lib/run-js-seg.js');
  const jsNoTrace = { values: 0, diff: 0 };
  for (const it of its) {
    runItem(Object.assign({}, it, { out: segOf(it, 'js') }), false);
    runItem(Object.assign({}, it, { out: segOf(it, 'jsnt'), trace: 0 }), false);
    const r = S.compare(S.readSegs(segOf(it, 'js')), S.readSegs(segOf(it, 'jsnt')));
    jsNoTrace.values += r.values; jsNoTrace.diff += r.diff + r.structure;
  }
  b.c = { items: its.length, jsNoTrace, variants: {}, negative: {} };
  for (const v of VARIANTS.concat(X86)) { b.c.variants[v] = await runVariant(its, v); console.log('b c', v, JSON.stringify(Object.assign({}, b.c.variants[v], { bad: b.c.variants[v].bad.length }))); }
  for (const v of ['break29', 'gate_nobarrier_fast', 'gate_nobarrier_fast_port']) {
    const r = await runVariant(its, v);
    b.c.negative[v] = { traceDiff: r.traceDiff, diff: r.diff, errors: r.errors, caught: r.traceDiff + r.diff > 0 };
  }
  const traceVars = VARIANTS.concat(X86).filter((v) => v.includes('trace'));
  b.c.pass = Object.values(b.c.variants).every((t) => t.diff === 0 && t.traceDiff === 0 && t.structure === 0 && t.errors === 0 && t.values > 0 && t.exit.every((e) => e === 0)) &&
    traceVars.every((v) => b.c.variants[v].traces > 0) && jsNoTrace.diff === 0 && jsNoTrace.values > 0 && b.c.negative.break29.caught && b.c.negative.break29.errors === 0;
  // Node addon
  {
    const NN = require('../../infer/node');
    const e = { models: 0, rows: 0, diff: 0, traceDiff: 0, infoAct: new Set() };
    for (const M of models) {
      const j = NNX.load(M.json, M.bin), n = NN.load(M.json, M.bin), nt = NN.load(M.json, M.bin, { trace: true }), jt = NNX.load(M.json, M.bin, { trace: true });
      e.infoAct.add(n.info.act);
      const K = M.rowsX.length, nI = j.nIn, nO = j.nOut, X = cat(M.rowsX);
      e.models++;
      for (const B of [1, 4, 7, K]) {
        const Y = new Float32Array(K * nO), YN = new Float32Array(K * nO);
        for (let k0 = 0; k0 < K; k0 += B) {
          const R = Math.min(B, K - k0);
          j.forwardBatch(X, R, { offset: k0 * nI, out: Y.subarray(k0 * nO) });
          n.forwardBatch(X, R, { offset: k0 * nI, out: YN.subarray(k0 * nO) });
        }
        e.rows += K;
        e.diff += S.diffCount(Y, YN) ? 1 : 0;
        for (let k = 0; k < K; k++) if (!sameF(n.forward(X.subarray(k * nI, (k + 1) * nI)), Y.subarray(k * nO, (k + 1) * nO))) e.diff++;
      }
      nt.forwardBatch(X, K, { rows: M.list });
      jt.forwardBatch(X, K, { rows: M.list });
      if (nt.lastTraces.length !== K || nt.lastTraces.some((t, k) => t !== jt.lastTraces[k])) e.traceDiff++;
    }
    e.infoAct = [...e.infoAct];
    e.pass = e.diff === 0 && e.traceDiff === 0 && e.rows > 0 && JSON.stringify(e.infoAct) === '["tanh"]';
    b.addon = e;
    console.log('b addon', JSON.stringify(e));
  }
  // PyTorch
  {
    const lst = path.join(TMP, 'b-torch.json');
    const ti = models.map((M) => ({ model: M.file, in: M.base + '.in.f32', K: M.rowsX.length, out: M.base }));
    fs.writeFileSync(lst, JSON.stringify({ items: ti, tmp: path.join(TMP, 'b-rt') }));
    fs.mkdirSync(path.join(TMP, 'b-rt'), { recursive: true });
    for (const M of models) for (const s of ['.ord.f32', '.emu.f32', '.f32.f32']) clear(M.base + s);
    const t = pyRun(['models', lst]);
    const p = Object.assign({ py: t }, { ordDiff: 0, emuBitDiff: 0, emuGateFail: 0, f32GateFail: 0, f32Compared: 0, values: 0, sizeErrors: 0 });
    if (!t.error) {
      for (const M of models) {
        const m = NNX.load(M.json, M.bin), K = M.rowsX.length, nO = m.nOut, X = cat(M.rowsX);
        const want = m.forwardBatch(X, K);
        const rd = (s) => new Float32Array(readAB(M.base + s));
        const ord = rd('.ord.f32'), emu = rd('.emu.f32'), w32 = rd('.f32.f32');
        if (ord.length !== want.length || emu.length !== want.length || w32.length !== want.length) { p.sizeErrors++; continue; }
        p.values += want.length;
        p.ordDiff += S.diffCount(ord, want);
        p.emuBitDiff += S.diffCount(emu, want);
        for (let i = 0; i < want.length; i++) {
          const a = want[i], q = emu[i];
          if (a !== a || q !== q) { if ((a !== a) !== (q !== q)) p.emuGateFail++; continue; }
          if (!Number.isFinite(a) || !Number.isFinite(q)) { if (a !== q) p.emuGateFail++; continue; }
          if (Math.abs(a - q) > 1e-6 * (1 + Math.abs(a))) p.emuGateFail++;
        }
        if (M.group !== 'stress') for (let k = 0; k < K; k++) { // float32 smoke on rows without special values
          const row = M.rowsX[k];
          if (row.some((v) => !Number.isFinite(v) || Math.abs(v) > 1e3 || (v !== 0 && Math.abs(v) < 1e-30))) continue;
          for (let i = 0; i < nO; i++) { const a = want[k * nO + i], q = w32[k * nO + i]; p.f32Compared++; if (!(Math.abs(a - q) <= 1e-3 * (1 + Math.abs(a)))) p.f32GateFail++; }
        }
      }
    }
    p.train = torchSkips(pyRun(['train']), 'models.torch.train');
    p.pass = !t.error && t.models === models.length && t.actTanh === models.length && t.roundTripSame === models.length && t.errors.length === 0 &&
      p.sizeErrors === 0 && p.ordDiff === 0 && p.emuGateFail === 0 && p.f32GateFail === 0 && p.f32Compared > 1000 && p.values > 0 && !!p.train.pass;
    b.torch = p;
    console.log('b torch', JSON.stringify(p));
  }
  b.pass = J.pass && b.c.pass && b.addon.pass && b.torch.pass;
  res.models = b;
  return models;
}

// ------------------------------------------------------------------ c. before / after 1.5.1
function goldenBlocksC(text) { // infer/c/nnx_golden.h: per case the text from its name comment through its x array
  const L = text.split('\n'), blocks = [];
  for (let i = 0; ; i++) {
    const s = L.indexOf(`static const char nnx_golden_json_${i}[] =`);
    if (s < 0) break;
    const e = L.findIndex((l, k) => k > s && l.startsWith(`static const uint32_t nnx_golden_x_${i}[`));
    if (e < 0) throw new Error(`nnx_golden.h: case ${i} has no x array`);
    blocks.push(L.slice(s - 1, e + 1).join('\n'));
  }
  return blocks;
}
async function partC(res, tModels) {
  const c = {};
  const OLD = path.join(TMP, 'v151');
  // the 1.5.1 tree: every file of tests/ref/1.5.1, checked against MANIFEST.tsv, copied into OLD (emptied first, so no file of an
  // earlier run can stand in for a missing one) with its old path
  for (const [f, h] of Object.entries(REF_SHA256)) RF.refBytes('T21', REF, f, h); // the manifest agrees with the pins below
  RF.refTree('T21', REF, OLD);
  c.refSha256 = Object.fromEntries(Object.keys(REF_SHA256).map((f) => [f, sha(path.join(OLD, f))]));
  if (Object.entries(REF_SHA256).some(([f, h]) => c.refSha256[f] !== h)) throw new Error(`T21: files of ${REF} differ from the pinned sha256 ${JSON.stringify(c.refSha256)}`);
  const bd = cp.spawnSync('nice', ['-n', '10', 'bash', path.join(OLD, 'infer/tests/c/build.sh'), 'neon', 'port', 'trace'], { encoding: 'utf8' });
  if (bd.status !== 0) throw new Error('T21: building the 1.5.1 C driver failed: ' + bd.stderr.slice(-400));
  const OJS = require(path.join(OLD, 'infer/js/tfm.js'));
  const OB = path.join(OLD, 'infer/tests/build');
  c.oldVersions = { js: OJS.VERSION, c: JSON.parse(cp.execFileSync(drvPath('neon', OB), ['selftest'], { encoding: 'utf8' })).version };
  // relu / rsilu / qsilu MLPs: JS 1.5.1 = JS now (single, rows, batches, traces); C 1.5.1 = C now (segment files)
  const models = buildAll(specs(['relu', 'rsilu', 'qsilu'], 2111), 2114, path.join(TMP, 'c'));
  const j = { models: models.length, byAct: {}, rows: 0, outDiff: 0, listDiff: 0, batchDiff: 0, traceDiff: 0 };
  for (const M of models) {
    j.byAct[M.act] = (j.byAct[M.act] || 0) + 1;
    const m = NNX.load(M.json, M.bin), o = OJS.load(M.json, M.bin), mt = NNX.load(M.json, M.bin, { trace: true }), ot = OJS.load(M.json, M.bin, { trace: true });
    const K = M.rowsX.length, nI = m.nIn, X = cat(M.rowsX);
    for (let k = 0; k < K; k++) {
      const x = X.subarray(k * nI, (k + 1) * nI);
      j.rows++;
      if (!sameF(m.forward(x), o.forward(x))) j.outDiff++;
      if (!sameF(m.forward(x, null, M.list), o.forward(x, null, M.list))) j.listDiff++;
      mt.forward(x); ot.forward(x);
      if (mt.lastTrace !== ot.lastTrace) j.traceDiff++;
    }
    for (const B of [1, 3, 4, 5, 8, K]) {
      const Y = new Float32Array(K * m.nOut), YO = new Float32Array(K * m.nOut);
      for (let k0 = 0; k0 < K; k0 += B) { const R = Math.min(B, K - k0); m.forwardBatch(X, R, { offset: k0 * nI, out: Y.subarray(k0 * m.nOut) }); o.forwardBatch(X, R, { offset: k0 * nI, out: YO.subarray(k0 * m.nOut) }); }
      j.batchDiff += S.diffCount(Y, YO);
    }
  }
  j.pass = j.rows > 1500 && j.outDiff === 0 && j.listDiff === 0 && j.batchDiff === 0 && j.traceDiff === 0 && ['relu', 'rsilu', 'qsilu'].every((a) => j.byAct[a] > 10);
  c.js = j;
  const { runItem } = require('../../infer/tests/lib/run-js-seg.js');
  {
    const its = items(models, 'c');
    for (const it of its) runItem(Object.assign({}, it, { out: segOf(it, 'js') }), false);
    // the current builds (trace, NEON, portable) against JS now, the 1.5.1 builds (trace, NEON, portable) against JS now (so C 1.5.1 = C now = JS
    // now = JS 1.5.1)
    c.c = { now: await runVariant(its, 'trace'), nowNeon: await runVariant(its, 'neon'), nowPort: await runVariant(its, 'port'), old: await runVariant(its, 'trace', OB),
      oldNeon: await runVariant(its, 'neon', OB), oldPort: await runVariant(its, 'port', OB) };
    c.c.pass = Object.values(c.c).every((t) => t.diff === 0 && t.traceDiff === 0 && t.structure === 0 && t.errors === 0 && t.values > 0) && c.c.now.traces > 0 && c.c.old.traces > 0;
  }
  // the same MLPs written by this library's write_model, read by the 1.5.1 readers
  {
    const wdir = path.join(TMP, 'c', 'w');
    fs.mkdirSync(wdir, { recursive: true });
    const pairs = models.map((M) => [M.file, path.join(wdir, path.basename(M.file))]);
    const lst = path.join(TMP, 'c-rewrite.json');
    fs.writeFileSync(lst, JSON.stringify({ items: pairs }));
    const rw = pyRun(['rewrite', lst]);
    const w = { rewrite: rw, jsFiles: 0, jsDiff: 0, jsErrors: [] };
    const wm = models.map((M, i) => Object.assign({}, M, { file: pairs[i][1], base: pairs[i][1].replace(/\.json$/, ''), json: fs.readFileSync(pairs[i][1], 'utf8') }));
    for (const M of wm) {
      fs.copyFileSync(models[M.i].base + '.in.f32', M.base + '.in.f32');
      try {
        const o = OJS.loadFile(M.file), m = NNX.load(models[M.i].json, models[M.i].bin);
        const K = M.rowsX.length, X = cat(M.rowsX);
        w.jsDiff += S.diffCount(o.forwardBatch(X, K), m.forwardBatch(X, K));
        w.jsFiles++;
      } catch (e) { w.jsErrors.push(`${path.basename(M.file)}: ${e.code || e.message}`); }
    }
    const its = items(wm, 'w');
    for (const it of its) runItem(Object.assign({}, it, { out: segOf(it, 'js') }), false);
    w.cOld = await runVariant(its, 'neon', OB);
    w.pass = !rw.error && rw.files === models.length && rw.errors.length === 0 && JSON.stringify(rw.producers) === JSON.stringify([`nnx-tfm ${NNX.VERSION}`]) &&
      w.jsFiles === models.length && w.jsDiff === 0 && w.cOld.diff === 0 && w.cOld.errors === 0 && w.cOld.structure === 0 && w.cOld.values > 0;
    c.written = w;
    // PyTorch: the 1.5.1 package and this one on the original files, the 1.5.1 package on the rewritten files: read_model
    // (tensors) and float32, float64, emulate_f32 outputs bit for bit
    const dump = (trainPy, ms, tag) => {
      const l = path.join(TMP, `c-dump-${tag}.json`);
      const outs = ms.map((M) => M.base + '.' + tag);
      for (const o of outs) for (const s of ['.d32.f32', '.d64.f64', '.demu.f32']) clear(o + s);
      fs.writeFileSync(l, JSON.stringify({ items: ms.map((M, i) => ({ model: M.file, in: M.base + '.in.f32', K: M.rowsX.length, out: outs[i] })) }));
      return { r: pyRun(['dump', trainPy, l]), outs };
    };
    const dn = dump(path.join(REPO, 'train/python'), models, 'new'), dold = dump(path.join(OLD, 'train/python'), models, 'old'), dw = dump(path.join(OLD, 'train/python'), wm, 'oldw');
    const tq = { versions: [dn.r.version, dold.r.version, dw.r.version], errors: [], tensorsDiffer: 0, producersWritten: [], values: 0, diffOld: 0, diffOldWritten: 0, sizeErrors: 0 };
    for (const d of [dn, dold, dw]) if (d.r.error) tq.errors.push(d.r.error.slice(-300)); else for (const m of d.r.models) if (m.code) tq.errors.push(`${m.model}: ${m.code}`);
    if (!tq.errors.length) {
      models.forEach((M, i) => {
        const a = dn.r.models[i], b2 = dold.r.models[i], w2 = dw.r.models[i];
        if (a.tensorsSha256 !== b2.tensorsSha256 || a.tensorsSha256 !== w2.tensorsSha256) tq.tensorsDiffer++;
        if (!tq.producersWritten.includes(w2.producer)) tq.producersWritten.push(w2.producer);
        for (const s of ['.d32.f32', '.d64.f64', '.demu.f32']) {
          const ty = s === '.d64.f64' ? Float64Array : Float32Array;
          const A = new ty(readAB(dn.outs[i] + s)), B = new ty(readAB(dold.outs[i] + s)), Wv = new ty(readAB(dw.outs[i] + s));
          if (A.length !== B.length || A.length !== Wv.length || A.length !== M.rowsX.length * M.cfg.outputs.n) { tq.sizeErrors++; continue; }
          tq.values += A.length;
          tq.diffOld += s === '.d64.f64' ? cmpD(A, B).diff : S.diffCount(A, B);
          tq.diffOldWritten += s === '.d64.f64' ? cmpD(A, Wv).diff : S.diffCount(A, Wv);
        }
      });
    }
    tq.pass = !tq.errors.length && tq.versions[0] === NNX.VERSION && tq.versions[1] === REF_VERSION && tq.versions[2] === REF_VERSION && tq.tensorsDiffer === 0 &&
      JSON.stringify(tq.producersWritten) === JSON.stringify([`nnx-tfm ${NNX.VERSION}`]) && tq.sizeErrors === 0 && tq.values > 0 && tq.diffOld === 0 && tq.diffOldWritten === 0;
    c.torch = tq;
  }
  // goldens: those of 1.5.1 are the first cases now, unchanged (golden.json, the GOLDEN block of tfm.js, infer/c/nnx_golden.h);
  // the current JS reproduces them and golden-mlp-tanh
  {
    const og = JSON.parse(fs.readFileSync(path.join(OLD, 'common/spec/golden/golden.json'), 'utf8')).cases;
    const ng = JSON.parse(fs.readFileSync(path.join(ROOT, 'spec/golden/golden.json'), 'utf8')).cases;
    const oj = OJS._golden(), nj = NNX._golden();
    const oh = goldenBlocksC(fs.readFileSync(path.join(OLD, 'infer/c/nnx_golden.h'), 'utf8')), nh = goldenBlocksC(fs.readFileSync(path.join(ROOT, '../infer/c/nnx_golden.h'), 'utf8'));
    c.golden = { old: og.length, now: ng.length, prefixSame: og.every((g, i) => JSON.stringify(g) === JSON.stringify(ng[i])),
      jsPrefixSame: oj.length === og.length && oj.every((g, i) => JSON.stringify(g) === JSON.stringify(nj[i])), cBlocksOld: oh.length, cBlocksNow: nh.length,
      cPrefixSame: oh.every((b2, i) => b2 === nh[i]), firstSha256Same: og.every((g, i) => ng[i] && g.sha256 === ng[i].sha256),
      selfTest: NNX.selfTest(), added: ng.slice(og.length).map((g) => g.model.name) };
    c.golden.pass = c.golden.old === 9 && c.golden.prefixSame && c.golden.jsPrefixSame && c.golden.cBlocksOld === 9 && c.golden.cPrefixSame && c.golden.firstSha256Same &&
      c.golden.cBlocksNow === c.golden.now && c.golden.selfTest === 0 && JSON.stringify(c.golden.added) === '["golden-mlp-tanh"]';
  }
  // the 1.5.1 readers on a tanh MLP file
  {
    const f = tModels.find((M) => M.group === 'wizardSize' && M.cfg.hidden.length).file;
    const r = {};
    try { OJS.loadFile(f); r.js = { code: 'loaded' }; } catch (e) { r.js = { code: e.code || String(e), path: e.path }; }
    const code = 'import json, sys\nsys.dont_write_bytecode = True\nsys.path.insert(0, sys.argv[1])\nimport nnx_tfm as nt\ntry:\n    c, t, i = nt.read_model(sys.argv[2]); print(json.dumps({"code": "loaded", "version": nt.__version__}))\nexcept nt.NnxError as e:\n    print(json.dumps({"code": e.code, "path": e.path, "version": nt.__version__}))\n';
    const p = cp.spawnSync(PY, ['-B', '-c', code, path.join(OLD, 'train/python'), f], { encoding: 'utf8', env: Object.assign({}, process.env, { PYTHONDONTWRITEBYTECODE: '1' }) });
    r.python = p.status === 0 ? JSON.parse(p.stdout.trim().split('\n').pop()) : { error: PT.scrub(p.stderr).slice(-300) };
    const d = path.join(TMP, 'c'), jf = path.join(d, 'old-job.json'), of = path.join(d, 'old-t.seg');
    fs.writeFileSync(path.join(d, 'empty.f32'), Buffer.alloc(0));
    fs.writeFileSync(jf, JSON.stringify({ items: [{ model: f, in: path.join(d, 'empty.f32'), out: of, contexts: 0 }] }));
    fs.writeFileSync(of + '.json', '');
    cp.spawnSync(drvPath('neon', OB), ['run', jf]);
    try { const m = JSON.parse(fs.readFileSync(of + '.json', 'utf8')); r.c = m.error ? { code: m.error.code, path: m.error.path } : { code: 'loaded' }; } catch (e) { r.c = { error: String(e) }; }
    r.pass = ['js', 'python', 'c'].every((s) => r[s].code === 'E_VALUE' && r[s].path === 'act') && r.python.version === REF_VERSION;
    c.oldReaders = r;
  }
  c.pass = c.oldVersions.js === REF_VERSION && c.oldVersions.c === REF_VERSION && c.js.pass && c.c.pass && c.written.pass && c.torch.pass && c.golden.pass && c.oldReaders.pass;
  res.before151 = c;
  console.log('before151', JSON.stringify(c));
}

// ------------------------------------------------------------------ d. negative controls
async function partD(res, tModels, X) {
  const d = { c: {}, js: {} };
  const st = (v) => JSON.parse(cp.execFileSync(drvPath(v), ['selftest'], { encoding: 'utf8' }));
  for (const v of ['gate_nobarrier_fast', 'gate_nobarrier_fast_port', 'break29', 'gate_nobarrier_off', 'neon', 'port']) {
    const o = st(v);
    d.c[v] = { selftest: o.selftest, kprobe: o.kprobe, kprobeGroups: o.kprobeGroups, tanhGroup: (o.kprobeGroups & TANH_BIT) !== 0 };
  }
  // builds against a patched copy of rtanh.h (found first through -I: infer/c/nnx_internal.h takes rtanh.h from the include
  // path when there is one): every Horner step of P (or of Q) fused; the threshold 19 in the code; q10 + 1 ulp; and the unchanged
  // header (control)
  const TH = fs.readFileSync(path.join(ROOT, 'rtanh/c/rtanh.h'), 'utf8');
  const fuse = (s, X1, n0, n1) => { // X1 = 'P' / 'Q'; coefficients n0 > n1 >= 0 (n0 the leading one)
    const L = X1 === 'P' ? 'P' : 'Q';
    let t = s;
    const a0 = `double ${L} = RTANH_${L}${n0} * s; RSILU_KEEP(${L}); ${L} = ${L} + RTANH_${L}${n0 - 1};`;
    const b0 = `float64x2_t ${L} = vmulq_f64(vdupq_n_f64(RTANH_${L}${n0}), s); RSILU_KEEP(${L}); ${L} = vaddq_f64(${L}, vdupq_n_f64(RTANH_${L}${n0 - 1}));`;
    if (t.split(a0).length !== 2 || t.split(b0).length !== 2) throw new Error(`rtanh.h fma patch ${L}: leading anchors not found once`);
    t = t.replace(a0, `double ${L} = fma(RTANH_${L}${n0}, s, RTANH_${L}${n0 - 1});`).replace(b0, `float64x2_t ${L} = vfmaq_f64(vdupq_n_f64(RTANH_${L}${n0 - 1}), vdupq_n_f64(RTANH_${L}${n0}), s);`);
    for (let k = n0 - 2; k >= n1; k--) {
      const a = `${L} = ${L} * s; RSILU_KEEP(${L}); ${L} = ${L} + RTANH_${L}${k};`, b = `RSILU_MA2(${L}, s, RTANH_${L}${k});`;
      if (t.split(a).length !== 2 || t.split(b).length !== 2) throw new Error(`rtanh.h fma patch ${L}${k}: anchors not found once`);
      t = t.replace(a, `${L} = fma(${L}, s, RTANH_${L}${k});`).replace(b, `${L} = vfmaq_f64(vdupq_n_f64(RTANH_${L}${k}), ${L}, s);`);
    }
    return t;
  };
  const patches = {
    control: (s) => s,
    fmaP: (s) => fuse(s, 'P', 9, 0),
    fmaQ: (s) => fuse(s, 'Q', 10, 0),
    thr19: (s) => { // the |x| > c branch with 19 in the code (scalar and NEON), RTANH_C unchanged
      const a = 'if (a > RTANH_C) return', b = 'vcgtq_f64(vabsq_f64(x), vdupq_n_f64(RTANH_C))';
      if (s.split(a).length !== 2 || s.split(b).length !== 2) throw new Error('rtanh.h threshold patch: anchors not found once');
      return s.replace(a, 'if (a > 19.0) return').replace(b, 'vcgtq_f64(vabsq_f64(x), vdupq_n_f64(19.0))');
    },
    q10Plus1ulp: (s) => {
      const a = `#define RTANH_Q10 ${RTanh.COEFFS.q[10]} `;
      if (s.split(a).length !== 2) throw new Error('rtanh.h constant patch: anchor not found once');
      return s.replace(a, `#define RTANH_Q10 ${nextUp(RTanh.COEFFS.q[10])} `);
    },
  };
  const tq = tModels.filter((M) => M.group === 'wizardSize' && M.cfg.hidden.length).slice(0, 2);
  const others = (() => { // a relu, an rsilu and a qsilu MLP (made here)
    const out = [];
    for (const act of ['relu', 'rsilu', 'qsilu']) {
      const cfg = { format: 'nnx-tfm', version: 1, kind: 'mlp', name: 'neg' + act, inputs: { x: 12 }, hidden: [9], act, outputs: { n: 3 } };
      const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
      const b = NNX.buildModel(cfg, G.weights(new G.Rng(2120 + act.length), lay), { file: `neg-${act}.bin` });
      const f = path.join(TMP, 'd', `neg-${act}.json`);
      fs.mkdirSync(path.dirname(f), { recursive: true });
      fs.writeFileSync(f, b.json); fs.writeFileSync(f.replace(/\.json$/, '.bin'), b.bin);
      out.push({ act, file: f });
    }
    return out;
  })();
  const loadCode = (drv, f) => {
    const jf = path.join(TMP, 'd', 'load-job.json'), of = path.join(TMP, 'd', 'load.seg');
    fs.writeFileSync(path.join(TMP, 'd', 'empty.f32'), Buffer.alloc(0));
    fs.writeFileSync(jf, JSON.stringify({ items: [{ model: f, in: path.join(TMP, 'd', 'empty.f32'), out: of, contexts: 0 }] }));
    fs.writeFileSync(of + '.json', '');
    cp.spawnSync(drv, ['run', jf]);
    try { const m = JSON.parse(fs.readFileSync(of + '.json', 'utf8')); return m.error ? m.error.code : 'loaded'; } catch (e) { return 'no output'; }
  };
  d.cPatched = {};
  const builds = [];
  for (const [name, fn] of Object.entries(patches)) for (const port of [false, true]) {
    const key = `${name}${port ? '_port' : ''}`;
    const inc = path.join(TMP, 'd', `rtanh-${key}`);
    fs.mkdirSync(inc, { recursive: true });
    fs.writeFileSync(path.join(inc, 'rtanh.h'), fn(TH));
    const out = path.join(TMP, 'd', `build-${key}`);
    fs.mkdirSync(out, { recursive: true });
    clear(path.join(out, 'nnx_test'));
    const src = ['../infer/tests/c/nnx_test.c', '../infer/c/nnx_json.c', '../infer/c/nnx_util.c', '../infer/c/nnx_spec.c', '../infer/c/nnx_load.c', '../infer/c/nnx_fwd.c', '../infer/c/nnx_selftest.c'].map((f) => path.join(ROOT, f));
    const flags = ['-std=c11', '-fno-fast-math', '-Wall', '-Wextra', '-Wno-unused-parameter', '-Werror', '-pthread', '-O3', '-mcpu=native', '-ffp-contract=off'].concat(port ? ['-DNNX_NO_NEON'] : []);
    builds.push({ key, inc, drv: path.join(out, 'nnx_test'), cmd: ['clang', ...flags, '-I' + inc, '-I' + path.join(ROOT, '../infer/c'), '-I' + path.join(ROOT, '../infer/exp/c'), '-I' + path.join(ROOT, 'rsilu/c'), '-o', path.join(out, 'nnx_test'), ...src, '-lm'] });
  }
  const br = await runPool(builds.map((b2) => b2.cmd), Math.max(1, Math.min(WORKERS, 4)));
  builds.forEach((b2, i) => {
    if (br[i].code !== 0) { d.cPatched[b2.key] = { buildError: br[i].err }; return; }
    const o = JSON.parse(cp.execFileSync(b2.drv, ['selftest'], { encoding: 'utf8' }));
    const r = { selftest: o.selftest, kprobeGroups: o.kprobeGroups, tanhGroup: (o.kprobeGroups & TANH_BIT) !== 0, load: {} };
    for (const M of tq) r.load[path.basename(M.file)] = loadCode(b2.drv, M.file);
    for (const q of others) r.load[q.act] = loadCode(b2.drv, q.file);
    d.cPatched[b2.key] = r;
  });
  // JS: patched rtanh.js (in this process; tfm.js reloaded around each patch)
  const reload = () => { for (const k of Object.keys(require.cache).filter((k2) => /infer[/\\]js[/\\]tfm\.js$/.test(k2) || /rtanh[/\\]js[/\\]rtanh\.js$/.test(k2))) delete require.cache[k]; };
  const tf = tq[0].file;
  const bad = (patch) => {
    reload();
    const Q = require('../rtanh/js/rtanh.js');
    const keep = { rtanh: Q.rtanh, COEFFS: Q.COEFFS };
    patch(Q);
    const N2 = require('../../infer/js/tfm.js');
    const code = (f) => { try { f(); return 'loaded'; } catch (e) { return e.code || String(e); } };
    const gq = N2._golden().find((x) => x.model.ffn && x.model.ffn.kind === 'qswiglu');
    const r = { tanhMlpLoad: code(() => N2.loadFile(tf, { _noSelfTest: true })), reluLoad: code(() => N2.loadFile(others[0].file, { _noSelfTest: true })),
      rsiluLoad: code(() => N2.loadFile(others[1].file, { _noSelfTest: true })), qsiluLoad: code(() => N2.loadFile(others[2].file, { _noSelfTest: true })),
      qswigluLoad: code(() => N2.load(gq.model, undefined, { _noSelfTest: true })), selfTestFailures: N2.selfTest() };
    Object.assign(Q, keep);
    reload();
    return r;
  };
  d.js.rtanhRoundedF32 = bad((Q) => { const q = Q.rtanh; Q.rtanh = (x) => f32(q(x)); });
  d.js.rtanhMissing = bad((Q) => { Q.rtanh = undefined; });
  d.js.rtanhMathTanh = bad((Q) => { Q.rtanh = (x) => Math.tanh(x); });
  d.js.coeffsQ10Changed = bad((Q) => { Q.COEFFS = Object.assign({}, Q.COEFFS, { q: Q.COEFFS.q.slice(0, 10).concat([nextUp(Q.COEFFS.q[10])]) }); });
  d.js.coeffsCChanged = bad((Q) => { Q.COEFFS = Object.assign({}, Q.COEFFS, { c: nextUp(Q.COEFFS.c) }); });
  d.js.unpatched = bad(() => {});
  {
    // the reference inputs: part a's (>= 10^7 doubles; the random parts first, the float32 slices last); a non-control variant's
    // count stops at 1000 differences (enough to show it is not equivalent; the BigInt fma variants are slow)
    const probe = NNX._tProbe();
    const ref = RTanh.rtanh;
    const variants = {};
    let missed = 0;
    for (const [name, f, control] of MU.variants()) {
      let differ = 0, probeHits = 0;
      const cap = control ? Infinity : 1000;
      for (let i = 0; i < X.length && differ < cap; i++) { const a = f(X[i]), b2 = ref(X[i]); if (!Object.is(a, b2) && !(a !== a && b2 !== b2)) differ++; }
      for (const x of probe) if (!Object.is(f(x), NNX._rtanhOwn(x))) probeHits++;
      const r = bad((Q) => { Q.rtanh = f; });
      const ok = (control ? differ === 0 && r.tanhMlpLoad === 'loaded' && r.selfTestFailures === 0 : differ > 0 && r.tanhMlpLoad === 'E_UNSUPPORTED') &&
        r.reluLoad === 'loaded' && r.rsiluLoad === 'loaded' && r.qsiluLoad === 'loaded' && r.qswigluLoad === 'loaded';
      if (!ok) missed++;
      variants[name] = { control, refInputsDiffer: control ? differ : (differ >= cap ? `>= ${cap}` : differ), probeInputsDiffer: probeHits, tanhMlpLoad: r.tanhMlpLoad, ok };
    }
    const names = Object.keys(variants);
    d.js.mutants = { referenceInputs: X.length, probeInputs: probe.length, variants: names.length, controls: names.filter((k) => variants[k].control).length,
      missed, byVariant: variants };
  }
  // tfm.js without rtanh.js: the browser order (crexp.js, rsilu.js, qsilu.js, sha256.js, tfm.js) in a fresh context
  let noRtanhMsg = null; // the raw message for the check below; the result keeps a scrubbed copy
  {
    const ctx = vm.createContext({ Math, Object, Array, Uint8Array, Float32Array, Float64Array, Int32Array, Uint32Array, BigUint64Array, BigInt, DataView, ArrayBuffer, Symbol, Map, Set, Number, String, Error, TypeError, RangeError, JSON, TextDecoder, TextEncoder });
    ctx.globalThis = ctx;
    let err = null;
    try {
      for (const f of ['../infer/exp/js/crexp.js', 'rsilu/js/rsilu.js', 'rsilu/js/qsilu.js', '../infer/js/sha256.js', '../infer/js/tfm.js']) vm.runInContext(fs.readFileSync(path.join(ROOT, f), 'utf8'), ctx, { filename: f });
    } catch (e) { err = String(e.message || e); }
    noRtanhMsg = err && err.slice(0, 160);
    d.js.withoutRtanhJs = { threw: err !== null, message: err && PT.scrub(err).slice(0, 160), withAll: (() => { try { const c2 = vm.createContext({}); vm.runInContext(fs.readFileSync(path.join(ROOT, '../infer/build/nnx-tfm.bundle.js'), 'utf8'), c2); return typeof c2.NNXTfm.load === 'function' && typeof c2.RTanh.rtanh === 'function'; } catch (e) { return String(e); } })() };
  }
  // Python
  d.python = pyRun(['neg', tf, others[0].file, path.join(TMP, 'd', 'py')]);
  const jsBad = (r) => r.tanhMlpLoad === 'E_UNSUPPORTED' && r.reluLoad === 'loaded' && r.rsiluLoad === 'loaded' && r.qsiluLoad === 'loaded' && r.qswigluLoad === 'loaded' && r.selfTestFailures > 0;
  const cp0 = d.cPatched;
  const loadsOk = (k, tanhWant) => Object.entries(cp0[k].load).every(([n, v]) => (['relu', 'rsilu', 'qsilu'].includes(n) ? v === 'loaded' : v === tanhWant));
  d.pass = ['gate_nobarrier_fast', 'gate_nobarrier_fast_port', 'break29'].every((v) => d.c[v].selftest > 0 && d.c[v].tanhGroup) &&
    ['gate_nobarrier_off', 'neon', 'port'].every((v) => d.c[v].selftest === 0) &&
    ['control', 'control_port'].every((k) => cp0[k] && cp0[k].selftest === 0 && loadsOk(k, 'loaded')) &&
    ['fmaP', 'fmaP_port', 'fmaQ', 'fmaQ_port', 'thr19', 'thr19_port'].every((k) => cp0[k] && cp0[k].selftest > 0 && cp0[k].tanhGroup) &&
    ['q10Plus1ulp', 'q10Plus1ulp_port'].every((k) => cp0[k] && cp0[k].selftest > 0 && loadsOk(k, 'E_UNSUPPORTED')) &&
    ['rtanhRoundedF32', 'rtanhMissing', 'rtanhMathTanh', 'coeffsQ10Changed', 'coeffsCChanged'].every((k) => jsBad(d.js[k])) &&
    d.js.unpatched.tanhMlpLoad === 'loaded' && d.js.unpatched.selfTestFailures === 0 &&
    d.js.mutants.missed === 0 && d.js.mutants.variants === MU.variants().length && d.js.mutants.controls === 5 &&
    d.js.withoutRtanhJs.threw && /rtanh\.js/.test(noRtanhMsg) && d.js.withoutRtanhJs.withAll === true && !!d.python.pass;
  res.negativeControls = d;
  console.log('negativeControls', JSON.stringify(Object.assign({}, d, { js: Object.assign({}, d.js, { mutants: Object.assign({}, d.js.mutants, { byVariant: undefined }) }) })));
}

// ------------------------------------------------------------------ e. format, defaults, versions, generated files
function partE(res, tModels) {
  const e = {};
  const schema = JSON.parse(fs.readFileSync(path.join(ROOT, 'spec/schema.json'), 'utf8'));
  const af = (S0) => S0.mlp.fields.find((f) => f.key === 'act');
  e.schema = { enum: af(schema).enum, default: af(schema).default };
  e.jsEmbedded = { enum: af(NNX.SCHEMA).enum, default: af(NNX.SCHEMA).default };
  e.cCompiled = Object.fromEntries(['neon', 'port'].map((v) => [v, JSON.parse(cp.execFileSync(drvPath(v), ['schemadefault'], { encoding: 'utf8' }))]));
  e.genRandom = G.MLP_ACTS;
  e.python = pyRun(['spec', path.join(TMP, 'e')]);
  {
    const h = fs.readFileSync(path.join(ROOT, '../infer/c/nnx_tfm.h'), 'utf8'), pr = fs.readFileSync(path.join(ROOT, '../infer/c/nnx_probe.h'), 'utf8');
    const en = /^enum \{ (NNX_PG_[^}]*) \};/m.exec(pr);
    const groups = en ? en[1].split(',').map((s) => s.trim().split(' ')[0]) : [];
    e.cEnums = { actTanh: /NNX_ACT_TANH = 3\b/.test(h), groups: groups.length, tanhBit: groups.indexOf('NNX_PG_TANH'), qsiludBit: groups.indexOf('NNX_PG_QSILUD') };
  }
  const chk = (t) => cp.spawnSync(process.execPath, [path.join(ROOT, t), '--check']).status === 0;
  e.upToDate = { schemaJs: chk('../infer/tools/embed-schema.js'), schemaC: chk('../infer/tools/embed-schema-c.js'), golden: chk('tools/make-golden.js'), goldenC: chk('../infer/tools/embed-golden-c.js'), probe: chk('../infer/tools/make-probe.js') };
  {
    const bj = JSON.parse(fs.readFileSync(path.join(ROOT, '../infer/build/bundle.json'), 'utf8'));
    e.upToDate.bundle = Object.keys(bj.parts).includes('../common/rtanh/js/rtanh.js') && Object.entries(bj.parts).every(([p, h]) => sha(path.join(ROOT, '../infer', p)) === h) &&
      sha(path.join(ROOT, '../infer/build/nnx-tfm.bundle.js')) === bj.sha256;
  }
  const NN = require('../../infer/node');
  e.versions = { js: NNX.VERSION, python: e.python.version, pythonSpec: e.python.specVersion, c: JSON.parse(cp.execFileSync(drvPath('neon'), ['selftest'], { encoding: 'utf8' })).version, addon: NN._addon().version() };
  {
    const c = { format: 'nnx-tfm', version: 1, kind: 'mlp', inputs: { x: 3 }, hidden: [2], act: 'tanh', outputs: { n: 1 } };
    const lay = NNX.layoutOf(Object.assign({}, c, { weights: placeholder }));
    e.jsBuildModelTanh = JSON.parse(NNX.buildModel(c, G.weights(new G.Rng(2130), lay)).json).act;
  }
  const f = tModels.find((M) => M.group === 'wizardSize' && M.cfg.hidden.length).file;
  const ins = cp.spawnSync(process.execPath, [path.join(ROOT, '../infer/tools/inspect.js'), f], { encoding: 'utf8' });
  e.inspect = { exit: ins.status, act: (() => { try { return JSON.parse(ins.stdout.slice(0, ins.stdout.lastIndexOf('}') + 1)).act; } catch (x) { return null; } })() };
  {
    const idx = JSON.parse(fs.readFileSync(path.join(__dirname, 'cases/index.json'), 'utf8'));
    e.t1Cases = idx.filter((q) => /^(canonical )?MLP (with )?act (tanh|Tanh|TANH)\b|^ffn\.kind tanh\b/.test(q.what)).map((q) => [q.id, q.expect]);
  }
  {
    const j = JSON.parse(fs.readFileSync(path.join(ROOT, 'rtanh/rtanh.json'), 'utf8'));
    const C0 = RTanh.COEFFS;
    e.rtanhJson = { sha256: sha(path.join(ROOT, 'rtanh/rtanh.json')), coeffsEqualJsonHex: hex64(C0.c) === String(j.c_hex).toLowerCase() &&
      JSON.stringify(C0.p.map(hex64)) === JSON.stringify(j.p_hex.map((h) => String(h).toLowerCase())) && JSON.stringify(C0.q.map(hex64)) === JSON.stringify(j.q_hex.map((h) => String(h).toLowerCase())) };
  }
  const EN = JSON.stringify(e.schema.enum), V = NNX.VERSION;
  e.pass = JSON.stringify(e.schema.enum.slice(0, ACTS_160.length)) === JSON.stringify(ACTS_160) && e.schema.default === 'relu' && JSON.stringify(e.jsEmbedded) === JSON.stringify(e.schema) &&
    Object.values(e.cCompiled).every((x) => x.mlpAct === 'relu' && JSON.stringify(x.mlpActs) === EN) &&
    JSON.stringify(e.genRandom) === EN && !e.python.error && JSON.stringify(e.python.specActs) === EN && JSON.stringify(e.python.pkgActs) === EN &&
    e.python.specDefault === 'relu' && e.python.pkgDefault === 'relu' && e.python.writeTanh.act === 'tanh' && e.python.writeTanh.producer === `nnx-tfm ${V}` &&
    e.cEnums.actTanh && 1 << e.cEnums.tanhBit === TANH_BIT && e.cEnums.tanhBit === e.cEnums.groups - 1 && e.cEnums.qsiludBit === 10 &&
    Object.values(e.upToDate).every((x) => x === true) && typeof V === 'string' && /^\d+\.\d+\.\d+$/.test(V) && semverGE(V, '1.6.0') &&
    ['js', 'python', 'pythonSpec', 'c', 'addon'].every((k) => e.versions[k] === V) && e.jsBuildModelTanh === 'tanh' && e.inspect.exit === 0 && e.inspect.act === 'tanh' &&
    e.t1Cases.filter(([, x]) => x === 'ok').length === 1 && e.t1Cases.filter(([, x]) => x === 'E_VALUE').length === 3 && e.rtanhJson.coeffsEqualJsonHex;
  res.format = e;
  console.log('format', JSON.stringify(e));
}

(async function main() {
  const t0 = Date.now();
  fs.mkdirSync(TMP, { recursive: true });
  const res = { version: NNX.VERSION, ref: REF, rosetta: ROSETTA };
  let t = Date.now();
  const X = partA(res); res.act.seconds = (Date.now() - t) / 1000;
  t = Date.now(); const tModels = await partB(res); res.models.seconds = (Date.now() - t) / 1000;
  t = Date.now(); await partC(res, tModels); res.before151.seconds = (Date.now() - t) / 1000;
  t = Date.now(); await partD(res, tModels, X); res.negativeControls.seconds = (Date.now() - t) / 1000;
  t = Date.now(); partE(res, tModels); res.format.seconds = (Date.now() - t) / 1000;
  res.seconds = Math.round((Date.now() - t0) / 1000);
  if (skipped.length) res.skippedParts = skipped;
  res.pass = res.act.pass && res.models.pass && res.before151.pass && res.negativeControls.pass && res.format.pass;
  PT.writeJson(path.join(__dirname, 'out', 't21_tanh.json'), res);
  console.log(JSON.stringify({ pass: res.pass, seconds: res.seconds }));
  process.exitCode = res.pass ? 0 : 1;
})().catch((e) => { console.error(e); process.exitCode = 1; });
