// T14 (DESIGN.md §8; library 1.4.0): the MLP activation qsilu, z = f32(qsilu_d(s)) with QSiLU's canonical double version.
//   a. the activation: >= 1M doubles (specials: +-0, +-Inf, NaN, subnormals, around the 1e6 guard, around FLT_MAX, 1e300; the
//      infer/js/tfm.js probe inputs qProbeD(); inputs where a fused D * t + 2 changes the result; random doubles of every exponent, near
//      [-8, 8] and float32 values) through the C kernel of the forward passes (mlp_act via `nnx_test act`: NEON build in rows of 85,
//      64 and 13 (pairs and the scalar tail), portable, -O0, -ffp-contract=fast (NEON and portable), trace build), qsilu.js's
//      qsilu (the function infer/js/tfm.js's qsilu MLPs call: checked to be that function), infer/js/tfm.js's own double QSiLU, and the PyTorch
//      side (tests/lib/t14_torch.py act: MlpModel.activation in float64 with the backends auto / eager / naive, qsilu.py's numpy
//      reference, the storage-point emulation's z): y and z = f32(y) bit for bit, 0 differences. The float32 training path
//      (MlpModel.activation in float32, eager / naive) = qsilu.py's qsilu_ref_f32 = qsilu.js's qsiluF32 bit for bit; how many z it
//      gives differently from the spec's double version is reported. relu and rsilu through `nnx_test act` = JS too.
//   b. qsilu MLPs (40 random, 8 of Wizard sizes, 18 stress: -0 / zero / big weights) on rows like T12's (sparse 0/1 at densities
//      2..95 %, Gaussian, +-0 rows, subnormal, huge -> Inf / NaN, NaN / Inf / FLT_MAX inputs, blocks for the union and the row path):
//      JS = an independent dense reference (the full order, tfm.js's own QSiLU); forwardBatch = forward (block sizes 1..9, 13, 16,
//      33, K; padded strides; row lists; rows [] writes nothing; trace on: lastTraces = the single rows' traces); all JS MLP paths
//      used. C = JS in the T2 / T12 way (`nnx_test run` with batch items: single, row lists, nnx_mlp_batch in chunks of 1, 2, 3, 4,
//      5, 7, 8, 16 and all rows) on every build of T12 d (NEON / portable, -O0 / -O2 / -O3, contraction off / on / fast, trace,
//      the forbidden options that compile, mb_union / mb_rows (the two batch paths forced), ASan + UBSan; x86_64 under Rosetta 2):
//      outputs and traces, 0 differences; break16 (the MLP's qsilu in float32) must change some. The Node addon (forward,
//      forwardBatch, traces, info.act) = JS. PyTorch (t14_torch.py models): the canonical-order float64 forward with the model's
//      own activation (MlpModel.activation, f32 storage) = JS bit for bit; model.py's own float64 + emulate_f32 forward within
//      1e-6 (1 + |y|) (bit-identical outputs reported: torch's matmul order is not the canonical one); float32 within 1e-3 on the
//      non-stress models; export of the loaded model = the file (sha256, modelId). Training smoke (t14_torch.py train).
//   c. before / after 1.3.0 (tests/ref/1.3.0, files pinned by sha256): js/tfm.js 1.3.0 and the 1.3.0 C build give the same
//      outputs and traces as now for relu / rsilu MLPs (random, Wizard sizes, stress; single, row lists, batches); the golden
//      models of 1.3.0 are the first cases of spec/golden/golden.json, unchanged; the 1.3.0 readers (JS, Python, C) refuse an act
//      "qsilu" file cleanly (E_VALUE at "act").
//   d. negative controls: C builds whose double QSiLU is broken fail nnx_selftest() through the kernel probe group QSILUD (bit 10):
//      qsilu.h without barriers + -ffp-contract=fast (NEON, portable), a qsilu.h copy with D * t + 2 as an explicit fma (NEON,
//      portable), NNX_TEST_BREAK=16; a qsilu.h copy whose a is 1 ulp off fails nnx_selftest() and refuses to load a qsilu MLP
//      (E_UNSUPPORTED) while relu and rsilu MLPs load; controls pass (without barriers but -ffp-contract=off; neon; port). JS: a
//      qsilu.js whose qsilu is missing, rounded to float32, or whose constant a differs makes load() of a qsilu MLP fail with
//      E_UNSUPPORTED (with _noSelfTest, relu / rsilu MLPs and the qswiglu transformer still load; selfTest() fails, so by
//      default every load is refused); so does every single-fault variant of qsilu (tests/lib/qsilu-d-mutants.js) that changes
//      any result on 1M reference inputs; tfm.js without qsilu.js
//      (browser order: crexp.js, rsilu.js, sha256.js only) throws on load. Python: t14_torch.py neg.
//   e. format and versions: the schema's MLP act enum starts with [relu, rsilu, qsilu] (1.6.0 appended tanh: T21 e) with the
//      default relu, and infer/js/tfm.js's embedded copy, infer/c/nnx_schema.h (compiled: `nnx_test schemadefault`, NEON and
//      portable), Python (spec.MLP_ACTS, DEFAULT_MLP_ACT) and tools/gen-random.js (MLP_ACTS) equal it; generated files up to date
//      (schema, golden, probes, bundle); the same library version in JS, Python, C and the addon (since 1.6.0 compared with
//      infer/js/tfm.js's VERSION instead of a literal); write_model writes act (also "relu" when left out) and meta.producer
//      "nnx-tfm <that version>"; infer/tools/inspect.js shows act qsilu; T1 has the qsilu cases.
// Usage: node tests/t14_qsilu.js [--workers 6] [--keep]  -> tests/out/t14_qsilu.json. Needs the C builds of run_all.sh's c_build
// (infer/tests/c/build.sh all unsafe breaks gate mb asan asan_trace asan_port; x86 with Rosetta 2) and infer/node/build.sh; builds its own
// variants under tmp/t14. Part c copies the 1.3.0 files of tests/ref/1.3.0 (byte copies, checked against tests/ref/MANIFEST.tsv)
// to tmp/t14/v130 and builds and runs them there.
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const crypto = require('crypto');
const vm = require('vm');
const NNX = require('../../infer/js/tfm.js');
const QSiLU = require('../rsilu/js/qsilu.js');
const RSiLU = require('../rsilu/js/rsilu.js');
const G = require('../tools/gen-random.js');
const S = require('../../infer/tests/lib/seg.js');
const PT = require('./lib/portable.js');
const RF = require('./lib/ref-files.js');

const ROOT = path.resolve(__dirname, '..');
const TMP = path.join(ROOT, 'tmp', 't14');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const WORKERS = Number(arg('--workers', 6));
const KEEP = args.includes('--keep');
const PY = process.env.PY || 'python3';
const REF = '1.3.0'; // tfm 1.3.0 (with the reviewed branchless MLP scans): tests/ref/1.3.0
const REF_SHA256 = { 'tfm/js/tfm.js': '7e4cf013fd6d5e20c5f2e8ba4e65be0ee538d55e469b7f3facd12ce3486c1c17', 'tfm/spec/golden/golden.json': '3d6b35797178c654502033a5297ffae2133c1ebdaad0511899f9ad4683207a47' };
const QSILUD_BIT = 1 << 10; // NNX_PG_QSILUD (infer/c/nnx_probe.h)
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
const cat = (arrs) => { let n = 0; for (const a of arrs) n += a.length; const o = new Float32Array(n); let p = 0; for (const a of arrs) { o.set(a, p); p += a.length; } return o; };
const DV = new DataView(new ArrayBuffer(8));
const nextUp = (v) => { DV.setFloat64(0, v); DV.setBigUint64(0, DV.getBigUint64(0) + 1n); return DV.getFloat64(0); }; // |v| up (v != 0)
const nextDown = (v) => { DV.setFloat64(0, v); DV.setBigUint64(0, DV.getBigUint64(0) - 1n); return DV.getFloat64(0); };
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
        p.on('exit', (code) => { results[i] = { code, err: err.slice(-400) }; running--; if (next >= cmds.length && running === 0) ok(results); else start(); });
      }
    };
    start();
  });
}
// stored error texts are scrubbed before they are cut: a cut inside a path would hide it from the scrub at the write
const pyRun = (a) => { const p = cp.spawnSync('nice', ['-n', '10', PY, '-B', path.join(__dirname, 'lib/t14_torch.py'), ...a], { encoding: 'utf8', maxBuffer: 1 << 26, env: Object.assign({}, process.env, { PYTHONDONTWRITEBYTECODE: '1' }) }); return p.status === 0 ? JSON.parse(p.stdout.trim().split('\n').pop()) : { error: PT.scrub(p.stderr || '').slice(-800) }; };
// t14_torch.py train reports its MPS and compile checks as "skipped" (SKIP_MPS or no MPS device, SKIP_COMPILE): they become skip
// records, listed in the result's skippedParts, so that a run without them never reads as complete (pass is unchanged)
const skipped = [];
function torchSkips(train, at) {
  for (const [k, reason] of [['mps', process.env.SKIP_MPS ? PT.REASONS.skipMps : PT.REASONS.noMps], ['compile', PT.REASONS.skipCompile]]) {
    if (train && train[k] === 'skipped') { train[k] = PT.partSkipped(reason, []); skipped.push(`${at}.${k}`); }
  }
  return train;
}

// ------------------------------------------------------------------ a. the activation on >= 1M doubles
function actInputs() {
  const r = new G.Rng(1401);
  const x = [0, -0, Infinity, -Infinity, NaN, 5e-324, -5e-324, 1e-320, -1e-320, 2.2250738585072014e-308, -2.2250738585072014e-308, 1e-300, -1e-300,
    1e300, -1e300, 1.7976931348623157e308, -1.7976931348623157e308, 1e6, -1e6, nextUp(1e6), -nextUp(1e6), nextDown(1e6), -nextDown(1e6), 1e7, -1e7,
    3.4028234663852886e38, -3.4028234663852886e38, 3.4028235677973366e38, -3.4028235677973366e38, nextDown(3.4028235677973366e38), 1.401298464324817e-45,
    -1.401298464324817e-45, 7e-46, -7e-46, 1.1754943508222875e-38, -1.1754943508222875e-38, 1, -1, 2, -2, 0.5, -0.5];
  for (const v of NNX._qProbeD()) x.push(v);
  // where a fused D * t + 2 changes the result (about 1 in 40 near [-4, 4]): many such inputs
  for (let i = 0; i < 262144; i++) x.push((r.chance(0.5) ? -1 : 1) * (1 + r.u()) * 2 ** r.int(-4, 1));
  for (let i = 0; i < 262144; i++) { const e = r.int(-1074, 1023); x.push((r.chance(0.5) ? -1 : 1) * Math.min((1 + r.u()) * 2 ** e, Number.MAX_VALUE)); } // every exponent
  for (let i = 0; i < 262144; i++) x.push((r.chance(0.5) ? -1 : 1) * (1 + r.u()) * 2 ** r.int(-30, 25));
  for (let i = 0; i < 262144; i++) x.push(f32((r.chance(0.5) ? -1 : 1) * (1 + r.u()) * 2 ** r.int(-40, 30))); // float32 values
  return Float64Array.from(x);
}
function cmpD(a, b) { let d = 0; for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i]) && !(a[i] !== a[i] && b[i] !== b[i])) d++; return { values: a.length, diff: d }; }
function partA(res) {
  const X = actInputs(), N = X.length;
  const inp = path.join(TMP, 'act.in.f64');
  fs.writeFileSync(inp, Buffer.from(X.buffer));
  // JS: the function a loaded qsilu MLP calls, qsilu.js's qsilu, tfm.js's own double QSiLU
  const g = NNX._golden().find((q) => q.model.kind === 'mlp' && q.model.act === 'qsilu');
  const gm = NNX.load(g.model);
  const yJ = new Float64Array(N), yO = new Float64Array(N);
  for (let i = 0; i < N; i++) { yJ[i] = QSiLU.qsilu(X[i]); yO[i] = NNX._qsiluDOwn(X[i]); }
  const zJ = Float32Array.from(yJ);
  const out = { inputs: N, js: { mlpCallsQsiluJs: gm.act === 2 && gm.actF === QSiLU.qsilu, ownVsQsiluJs: cmpD(yO, yJ) } };
  out.c = {};
  const runs = [['neon', 85], ['neon', 64], ['neon', 13], ['port', 85], ['port', 13], ['neon_O0', 85], ['contract_fast', 85], ['port_contract_fast', 85], ['trace', 85]]
    .concat(ROSETTA ? [['x86_64', 85], ['x86_64_fma_fast', 85]] : []);
  const runAct = (v, h, kind) => {
    const o = path.join(TMP, `act.${v}.${h}.${kind}.bin`);
    const [cmd, a] = drvCmd(v, ['act', inp, String(h), o, kind]);
    const p = cp.spawnSync('nice', ['-n', '10', cmd, ...a]);
    if (p.status !== 0) return { error: PT.scrub(String(p.stderr)).slice(0, 200) };
    const ab = readAB(o);
    fs.rmSync(o);
    return { y: new Float64Array(ab, 0, N), z: new Float32Array(ab, 8 * N, N) };
  };
  for (const [v, h] of runs) {
    const r = runAct(v, h, 'qsilu');
    out.c[`${v}_h${h}`] = r.error ? r : { y: cmpD(r.y, yJ), z: cmpD(r.z, zJ) };
  }
  // relu and rsilu through the same kernel (NEON, portable)
  out.cOtherActs = {};
  for (const v of ['neon', 'port']) for (const kind of ['relu', 'rsilu']) {
    const r = runAct(v, 85, kind);
    if (r.error) { out.cOtherActs[`${v}_${kind}`] = r; continue; }
    const want = Float64Array.from(X, (s) => (kind === 'relu' ? (s < 0 ? 0 : s) : RSiLU.rsilu(s)));
    out.cOtherActs[`${v}_${kind}`] = { y: cmpD(r.y, want), z: cmpD(r.z, Float32Array.from(want)) };
  }
  // PyTorch
  const po = path.join(TMP, 'act.torch.bin');
  const t = pyRun(['act', inp, po]);
  if (t.error) out.torch = t;
  else {
    const ab = readAB(po);
    const d = (k) => new Float64Array(ab, 8 * k * N, N), f = (k) => new Float32Array(ab, 32 * N + 4 * k * N, N);
    const qf = Float32Array.from(X, (v) => QSiLU.qsiluF32(v));
    out.torch = { auto: cmpD(d(0), yJ), eager: cmpD(d(1), yJ), naive: cmpD(d(2), yJ), ref: cmpD(d(3), yJ), emuZ: cmpD(f(0), zJ),
      f32eagerVsQsiluF32: cmpD(f(1), qf), f32naiveVsQsiluF32: cmpD(f(2), qf), f32refVsQsiluF32: cmpD(f(3), qf), f32TrainingZDiffersFromSpec: cmpD(f(1), zJ).diff, info: t };
    fs.rmSync(po);
  }
  let nan = 0, inf = 0, sub = 0, negz = 0, clamp = 0, zsub = 0, zinf = 0;
  for (let i = 0; i < N; i++) {
    const y = yJ[i], z = zJ[i];
    if (y !== y) nan++; else if (!Number.isFinite(y)) inf++; else if (y !== 0 && Math.abs(y) < 2 ** -1022) sub++; else if (y === 0 && 1 / y < 0) negz++;
    if (Math.abs(X[i]) > 1e6) clamp++;
    if (z !== 0 && Math.abs(z) < 2 ** -126) zsub++;
    if (Number.isFinite(y) && !Number.isFinite(z)) zinf++;
  }
  out.coverage = { yNaN: nan, yInf: inf, ySubnormal: sub, yNegZero: negz, tAbove1e6: clamp, zSubnormal: zsub, zOverflow: zinf };
  fs.rmSync(inp);
  const zero = (q) => q && q.diff === 0 && q.values === N;
  out.pass = N >= 1 << 20 && out.js.mlpCallsQsiluJs && zero(out.js.ownVsQsiluJs) && Object.keys(out.c).length === runs.length &&
    Object.values(out.c).every((q) => zero(q.y) && zero(q.z)) && Object.values(out.cOtherActs).every((q) => zero(q.y) && zero(q.z)) &&
    !out.torch.error && ['auto', 'eager', 'naive', 'ref', 'emuZ', 'f32eagerVsQsiluF32', 'f32naiveVsQsiluF32', 'f32refVsQsiluF32'].every((k) => zero(out.torch[k])) &&
    out.torch.f32TrainingZDiffersFromSpec > 0 && Object.values(out.coverage).every((v) => v > 0);
  res.act = out;
  console.log('act', JSON.stringify(out));
}

// ------------------------------------------------------------------ models and rows (as T12)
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
function specs(acts, seed) {
  const r = new G.Rng(seed);
  const sp = [];
  for (let i = 0; i < 40; i++) sp.push({ cfg: G.genMlp(r, 1400 + i, { acts }), group: 'random' });
  WIZ.forEach(([nin, hid, nout, bias], i) => sp.push({ cfg: { format: 'nnx-tfm', version: 1, kind: 'mlp', name: 'wiz' + i, inputs: { x: nin }, hidden: hid, act: acts[i % acts.length], bias: bias !== false, outputs: { n: nout } }, group: 'wizardSize' }));
  const rs = new G.Rng(seed + 1);
  const WST = ['negzero', 'zero', 'big', 'negzero', null, 'negzero'];
  for (let i = 0; i < 18; i++) {
    const c = G.genMlp(rs, 1500 + i, { acts });
    if (i % 3 === 0) c.bias = true;
    sp.push({ cfg: c, group: 'stress', wstress: WST[i % WST.length] });
  }
  return sp;
}
function buildAll(sp, seed, dir) {
  const r = new G.Rng(seed);
  fs.mkdirSync(dir, { recursive: true });
  return sp.map((s, i) => {
    const cfg = Object.assign({}, s.cfg, { name: 't14m' + i });
    const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
    const W = G.weights(r, lay, { stress: s.wstress || undefined });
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
// the dense reference (§5.2 (6), the full order; the activation from tfm.js's own QSiLU / rsilu.js / relu)
function refForward(cfg, T, x, rows) {
  const dims = [cfg.inputs.x].concat(cfg.hidden || [], [cfg.outputs.n]);
  const bias = cfg.bias !== false;
  const act = cfg.act === 'qsilu' ? NNX._qsiluDOwn : cfg.act === 'rsilu' ? RSiLU.rsilu : (cfg.act || 'relu') === 'relu' ? (s) => (s < 0 ? 0 : s) : null;
  if (!act) throw new Error(`refForward: unknown act ${cfg.act}`); // 1.6.0: no silent fallback to relu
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
      if (last) y[i] = s; else z[i] = act(s);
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
async function runVariant(its, v, base, keep) {
  const chunks = Array.from({ length: Math.max(1, Math.min(WORKERS, 4)) }, () => []);
  its.forEach((it, i) => chunks[i % chunks.length].push(Object.assign({}, it, { out: segOf(it, v) })));
  const cmds = chunks.map((ch, w) => { const jf = path.join(TMP, `job-${v}-${w}-${its[0].tag}.json`); fs.writeFileSync(jf, JSON.stringify({ items: ch })); const [c, a] = drvCmd(v, ['run', jf], base); return [c, ...a]; });
  const rr = await runPool(cmds, chunks.length);
  const tot = { values: 0, diff: 0, traces: 0, traceDiff: 0, structure: 0, errors: 0, exit: rr.map((x) => x.code), bad: [] };
  its.forEach((it, i) => {
    const fa = segOf(it, 'js'), fb = segOf(it, v);
    if (!fs.existsSync(fb) || JSON.parse(fs.readFileSync(fb + '.json', 'utf8')).error) { tot.errors++; return; }
    const r = S.compare(S.readSegs(fa), S.readSegs(fb));
    for (const k of ['values', 'diff', 'traces', 'traceDiff', 'structure']) tot[k] += r[k];
    if ((r.diff || r.traceDiff || r.structure) && tot.bad.length < 8) tot.bad.push({ i, diff: r.diff, traceDiff: r.traceDiff, structure: r.structure, first: r.firstDiff });
    if (!keep) { fs.rmSync(fb, { force: true }); fs.rmSync(fb + '.json', { force: true }); }
  });
  return tot;
}

// ------------------------------------------------------------------ b. qsilu MLPs: JS, C, Node, PyTorch
async function partB(res) {
  const models = buildAll(specs(['qsilu'], 1402), 1404, path.join(TMP, 'b'));
  const b = { models: models.length, byGroup: {}, js: { rows: 0, refDiff: 0, listDiff: 0, batchCalls: 0, batchRowDiff: 0, batchListDiff: 0, emptyListWrote: 0, traceBatchDiff: 0 } };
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
  J.pass = J.refDiff === 0 && J.listDiff === 0 && J.batchRowDiff === 0 && J.batchListDiff === 0 && J.emptyListWrote === 0 && J.traceBatchDiff === 0 &&
    J.rows > 1500 && ['sparse', 'dense', 'fix0', 'union', 'rows'].every((k) => J.paths[k] > 0);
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
  for (const v of VARIANTS.concat(X86)) { b.c.variants[v] = await runVariant(its, v, null, KEEP); console.log('b c', v, JSON.stringify(Object.assign({}, b.c.variants[v], { bad: b.c.variants[v].bad.length }))); }
  for (const v of ['break16', 'gate_nobarrier_fast', 'gate_nobarrier_fast_port']) {
    const r = await runVariant(its, v, null, false);
    b.c.negative[v] = { traceDiff: r.traceDiff, diff: r.diff, errors: r.errors, caught: r.traceDiff + r.diff > 0 };
  }
  const traceVars = VARIANTS.concat(X86).filter((v) => v.includes('trace'));
  b.c.pass = Object.values(b.c.variants).every((t) => t.diff === 0 && t.traceDiff === 0 && t.structure === 0 && t.errors === 0 && t.values > 0 && t.exit.every((e) => e === 0)) &&
    traceVars.every((v) => b.c.variants[v].traces > 0) && jsNoTrace.diff === 0 && jsNoTrace.values > 0 && b.c.negative.break16.caught;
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
    e.pass = e.diff === 0 && e.traceDiff === 0 && e.rows > 0 && JSON.stringify(e.infoAct) === '["qsilu"]';
    b.addon = e;
    console.log('b addon', JSON.stringify(e));
  }
  // PyTorch
  {
    const lst = path.join(TMP, 'b-torch.json');
    const ti = models.map((M) => ({ model: M.file, in: M.base + '.in.f32', K: M.rowsX.length, out: M.base }));
    fs.writeFileSync(lst, JSON.stringify({ items: ti, tmp: path.join(TMP, 'b-rt') }));
    fs.mkdirSync(path.join(TMP, 'b-rt'), { recursive: true });
    const t = pyRun(['models', lst]);
    const p = Object.assign({ py: t }, { ordDiff: 0, emuBitDiff: 0, emuGateFail: 0, f32GateFail: 0, f32Compared: 0, values: 0 });
    if (!t.error) {
      for (const M of models) {
        const m = NNX.load(M.json, M.bin), K = M.rowsX.length, nO = m.nOut, X = cat(M.rowsX);
        const want = m.forwardBatch(X, K);
        const rd = (s) => new Float32Array(readAB(M.base + s));
        const ord = rd('.ord.f32'), emu = rd('.emu.f32'), w32 = rd('.f32.f32');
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
    p.pass = !t.error && t.models === models.length && t.actQsilu === models.length && t.roundTripSame === models.length && t.errors.length === 0 &&
      p.ordDiff === 0 && p.emuGateFail === 0 && p.f32GateFail === 0 && p.f32Compared > 1000 && p.values > 0 && !!p.train.pass;
    b.torch = p;
    console.log('b torch', JSON.stringify(p));
  }
  b.pass = J.pass && b.c.pass && b.addon.pass && b.torch.pass;
  res.models = b;
  return models;
}

// ------------------------------------------------------------------ c. before / after 1.3.0
async function partC(res, qModels) {
  const c = {};
  const OLD = path.join(TMP, 'v130');
  // the 1.3.0 tree: every file of tests/ref/1.3.0, checked against MANIFEST.tsv, copied into OLD (emptied first) with its old path
  for (const [f, h] of Object.entries(REF_SHA256)) RF.refBytes('T14', REF, f, h); // the manifest agrees with the pins below
  RF.refTree('T14', REF, OLD);
  c.refSha256 = Object.fromEntries(Object.keys(REF_SHA256).map((f) => [f, sha(path.join(OLD, f))]));
  if (Object.entries(REF_SHA256).some(([f, h]) => c.refSha256[f] !== h)) throw new Error(`T14: files of ${REF} differ from the pinned sha256 ${JSON.stringify(c.refSha256)}`);
  const bd = cp.spawnSync('nice', ['-n', '10', 'bash', path.join(OLD, 'tfm/tests/c/build.sh'), 'neon', 'trace'], { encoding: 'utf8' });
  if (bd.status !== 0) throw new Error('T14: building the 1.3.0 C driver failed: ' + bd.stderr.slice(-400));
  const OJS = require(path.join(OLD, 'tfm/js/tfm.js'));
  const OB = path.join(OLD, 'tfm/tests/build');
  c.oldVersions = { js: OJS.VERSION, c: JSON.parse(cp.execFileSync(drvPath('neon', OB), ['selftest'], { encoding: 'utf8' })).version };
  // relu / rsilu MLPs: JS 1.3.0 = JS now (single, rows, batches, traces); C 1.3.0 = C now (segment files)
  const models = buildAll(specs(['relu', 'rsilu'], 1412), 1414, path.join(TMP, 'c'));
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
  j.pass = j.rows > 1500 && j.outDiff === 0 && j.listDiff === 0 && j.batchDiff === 0 && j.traceDiff === 0 && j.byAct.relu > 10 && j.byAct.rsilu > 10;
  c.js = j;
  {
    const its = items(models, 'c');
    const { runItem } = require('../../infer/tests/lib/run-js-seg.js');
    for (const it of its) runItem(Object.assign({}, it, { out: segOf(it, 'js') }), false);
    // the current builds against JS now, the 1.3.0 builds against JS now (so C 1.3.0 = C now = JS now = JS 1.3.0)
    c.c = { now: await runVariant(its, 'trace', null, false), old: await runVariant(its, 'trace', OB, false), oldNeon: await runVariant(its, 'neon', OB, false) };
    c.c.pass = Object.values(c.c).every((t) => t.diff === 0 && t.traceDiff === 0 && t.structure === 0 && t.errors === 0 && t.values > 0) && c.c.now.traces > 0 && c.c.old.traces > 0;
  }
  // goldens: those of 1.3.0 are the first cases now, unchanged; the current JS reproduces them (and all others)
  {
    const og = JSON.parse(fs.readFileSync(path.join(OLD, 'tfm/spec/golden/golden.json'), 'utf8')).cases;
    const ng = JSON.parse(fs.readFileSync(path.join(ROOT, 'spec/golden/golden.json'), 'utf8')).cases;
    c.golden = { old: og.length, now: ng.length, prefixSame: og.every((g, i) => JSON.stringify(g) === JSON.stringify(ng[i])), selfTest: NNX.selfTest(), added: ng.slice(og.length).map((g) => g.model.name) };
    c.golden.pass = c.golden.prefixSame && c.golden.selfTest === 0 && JSON.stringify(c.golden.added) === '["golden-mlp-qsilu","golden-kv-rmsnorm","golden-ctx-rmsnorm-bias","golden-mlp-tanh"]';
  }
  // the 1.3.0 readers on a qsilu MLP file
  {
    const f = qModels.find((M) => M.group === 'wizardSize' && M.cfg.hidden.length).file;
    const r = {};
    try { OJS.loadFile(f); r.js = { code: 'loaded' }; } catch (e) { r.js = { code: e.code || String(e), path: e.path }; }
    const code = 'import json, sys\nsys.dont_write_bytecode = True\nsys.path.insert(0, sys.argv[1])\nimport nnx_tfm as nt\ntry:\n    c, t, i = nt.read_model(sys.argv[2]); print(json.dumps({"code": "loaded", "version": nt.__version__}))\nexcept nt.NnxError as e:\n    print(json.dumps({"code": e.code, "path": e.path, "version": nt.__version__}))\n';
    const p = cp.spawnSync(PY, ['-B', '-c', code, path.join(OLD, 'tfm/python'), f], { encoding: 'utf8' });
    r.python = p.status === 0 ? JSON.parse(p.stdout.trim().split('\n').pop()) : { error: PT.scrub(p.stderr).slice(-300) };
    const d = path.join(TMP, 'c'), jf = path.join(d, 'old-job.json'), of = path.join(d, 'old-q.seg');
    fs.writeFileSync(path.join(d, 'empty.f32'), Buffer.alloc(0));
    fs.writeFileSync(jf, JSON.stringify({ items: [{ model: f, in: path.join(d, 'empty.f32'), out: of, contexts: 0 }] }));
    cp.spawnSync(drvPath('neon', OB), ['run', jf]);
    try { const m = JSON.parse(fs.readFileSync(of + '.json', 'utf8')); r.c = m.error ? { code: m.error.code, path: m.error.path } : { code: 'loaded' }; } catch (e) { r.c = { error: String(e) }; }
    r.pass = ['js', 'python', 'c'].every((s) => r[s].code === 'E_VALUE' && r[s].path === 'act') && r.python.version === '1.3.0';
    c.oldReaders = r;
  }
  c.pass = c.oldVersions.js === '1.3.0' && c.oldVersions.c === '1.3.0' && c.js.pass && c.c.pass && c.golden.pass && c.oldReaders.pass;
  res.before130 = c;
  console.log('before130', JSON.stringify(c));
}

// ------------------------------------------------------------------ d. negative controls
async function partD(res, qModels) {
  const d = { c: {}, js: {} };
  const st = (v, base) => JSON.parse(cp.execFileSync(drvPath(v, base), ['selftest'], { encoding: 'utf8' }));
  for (const v of ['gate_nobarrier_fast', 'gate_nobarrier_fast_port', 'break16', 'gate_nobarrier_off', 'neon', 'port']) {
    const o = st(v);
    d.c[v] = { selftest: o.selftest, kprobe: o.kprobe, kprobeGroups: o.kprobeGroups, qsiludGroup: (o.kprobeGroups & QSILUD_BIT) !== 0 };
  }
  // builds against a patched copy of rsilu/c: qsilu_d / qsilu_d2 with an explicit fma for D * t + 2; a + 1 ulp
  const QH = fs.readFileSync(path.join(ROOT, 'rsilu/c/qsilu.h'), 'utf8');
  const RH = fs.readFileSync(path.join(ROOT, 'rsilu/c/rsilu.h'), 'utf8');
  const patches = {
    fma: (s) => {
      const a = 'D = D * t; RSILU_KEEP(D);\n  D = D + 2.0;\n  const double R';
      const b = 'RSILU_MA2(D, t, 2.0);                      /* D = D*t; barrier; D = D + 2 */';
      if (s.split(a).length !== 2 || s.split(b).length !== 2) throw new Error('qsilu.h fma patch: anchors not found');
      return s.replace(a, 'D = fma(D, t, 2.0);\n  const double R').replace(b, 'D = vfmaq_f64(vdupq_n_f64(2.0), D, t);');
    },
    aPlus1ulp: (s) => {
      const a = '#define QSILU_A 1.7064976694215805 ';
      if (s.split(a).length !== 2) throw new Error('qsilu.h constant patch: anchor not found');
      return s.replace(a, `#define QSILU_A ${nextUp(QSiLU.COEFFS.a)} `);
    },
  };
  const qi = qModels.filter((M) => M.group === 'wizardSize' && M.cfg.hidden.length).slice(0, 2);
  const others = (() => { // a relu and an rsilu MLP (made here)
    const out = [];
    for (const act of ['relu', 'rsilu']) {
      const cfg = { format: 'nnx-tfm', version: 1, kind: 'mlp', name: 'neg' + act, inputs: { x: 12 }, hidden: [9], act, outputs: { n: 3 } };
      const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
      const b = NNX.buildModel(cfg, G.weights(new G.Rng(act.length), lay), { file: `neg-${act}.bin` });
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
    fs.rmSync(of + '.json', { force: true });
    cp.spawnSync(drv, ['run', jf]);
    try { const m = JSON.parse(fs.readFileSync(of + '.json', 'utf8')); return m.error ? m.error.code : 'loaded'; } catch (e) { return 'no output'; }
  };
  d.cPatched = {};
  for (const [name, fn] of Object.entries(patches)) for (const port of [false, true]) {
    const inc = path.join(TMP, 'd', `rsilu-${name}`);
    fs.mkdirSync(inc, { recursive: true });
    fs.writeFileSync(path.join(inc, 'qsilu.h'), fn(QH));
    fs.writeFileSync(path.join(inc, 'rsilu.h'), RH);
    const out = path.join(TMP, 'd', `build-${name}${port ? '-port' : ''}`);
    fs.mkdirSync(out, { recursive: true });
    const src = ['../infer/tests/c/nnx_test.c', '../infer/c/nnx_json.c', '../infer/c/nnx_util.c', '../infer/c/nnx_spec.c', '../infer/c/nnx_load.c', '../infer/c/nnx_fwd.c', '../infer/c/nnx_selftest.c'].map((f) => path.join(ROOT, f));
    const flags = ['-std=c11', '-fno-fast-math', '-pthread', '-O3', '-mcpu=native', '-ffp-contract=off'].concat(port ? ['-DNNX_NO_NEON'] : []);
    const b = cp.spawnSync('nice', ['-n', '10', 'clang', ...flags, '-I' + path.join(ROOT, '../infer/c'), '-I' + path.join(ROOT, '../infer/exp/c'), '-I' + inc, '-o', path.join(out, 'nnx_test'), ...src, '-lm'], { encoding: 'utf8' });
    const key = `${name}${port ? '_port' : ''}`;
    if (b.status !== 0) { d.cPatched[key] = { buildError: PT.scrub(b.stderr).slice(-300) }; continue; }
    const o = JSON.parse(cp.execFileSync(path.join(out, 'nnx_test'), ['selftest'], { encoding: 'utf8' }));
    const r = { selftest: o.selftest, kprobeGroups: o.kprobeGroups, qsiludGroup: (o.kprobeGroups & QSILUD_BIT) !== 0, load: {} };
    for (const M of qi) r.load[path.basename(M.file)] = loadCode(path.join(out, 'nnx_test'), M.file);
    for (const q of others) r.load[q.act] = loadCode(path.join(out, 'nnx_test'), q.file);
    d.cPatched[key] = r;
  }
  // JS: patched qsilu.js (in this process; tfm.js reloaded around each patch)
  const reload = () => { for (const k of Object.keys(require.cache).filter((k2) => /(?:tfm|infer)[/\\]js[/\\]tfm\.js$/.test(k2) || /rsilu[/\\]js[/\\]qsilu\.js$/.test(k2))) delete require.cache[k]; };
  const qf = qi[0].file;
  const bad = (patch) => {
    reload();
    const Q = require('../rsilu/js/qsilu.js');
    const keep = { qsilu: Q.qsilu, COEFFS: Q.COEFFS };
    patch(Q);
    const N2 = require('../../infer/js/tfm.js');
    const code = (f) => { try { f(); return 'loaded'; } catch (e) { return e.code || String(e); } };
    const gq = N2._golden().find((x) => x.model.ffn && x.model.ffn.kind === 'qswiglu');
    const r = { qsiluMlpLoad: code(() => N2.loadFile(qf, { _noSelfTest: true })), reluLoad: code(() => N2.loadFile(others[0].file, { _noSelfTest: true })),
      rsiluLoad: code(() => N2.loadFile(others[1].file, { _noSelfTest: true })), qswigluLoad: code(() => N2.load(gq.model, undefined, { _noSelfTest: true })), selfTestFailures: N2.selfTest() };
    Object.assign(Q, keep);
    reload();
    return r;
  };
  d.js.qsiluRoundedF32 = bad((Q) => { const q = Q.qsilu; Q.qsilu = (x) => f32(q(x)); });
  d.js.qsiluMissing = bad((Q) => { Q.qsilu = undefined; });
  d.js.qsiluAChanged = bad((Q) => { Q.COEFFS = Object.assign({}, Q.COEFFS, { a: nextUp(Q.COEFFS.a) }); });
  {
    const MU = require('./lib/qsilu-d-mutants.js');
    const rng = new G.Rng(1415);
    const ref = [0, -0, Infinity, -Infinity, NaN, 1e6, -1e6, nextUp(1e6), -nextUp(1e6), 5e-324, -5e-324, 1e300];
    for (let i = 0; i < 1000000; i++) {
      if (i % 3 === 0) { DV.setUint32(0, Math.floor(rng.u() * 4294967296)); DV.setUint32(4, Math.floor(rng.u() * 4294967296)); ref.push(DV.getFloat64(0)); }
      else if (i % 3 === 1) ref.push((rng.chance(0.5) ? -1 : 1) * (1 + rng.u()) * 2 ** rng.int(-40, 40));
      else ref.push((rng.chance(0.5) ? -1 : 1) * (1 + rng.u()) * 2 ** rng.int(-4, 2));
    }
    const probe = NNX._qProbeD();
    const variants = {};
    let missed = 0, minProbeHits = Infinity;
    const equivalentNames = [];
    for (const [name, f] of MU.variants()) {
      let differ = 0, probeHits = 0;
      for (const x of ref) { const a = f(x), b2 = QSiLU.qsilu(x); if (!Object.is(a, b2) && !(a !== a && b2 !== b2)) differ++; }
      for (const x of probe) if (!Object.is(f(x), NNX._qsiluDOwn(x))) probeHits++;
      const r = bad((Q) => { Q.qsilu = f; });
      const expect = differ > 0 ? 'E_UNSUPPORTED' : 'loaded';
      const ok = r.qsiluMlpLoad === expect && r.reluLoad === 'loaded' && r.rsiluLoad === 'loaded' && r.qswigluLoad === 'loaded';
      if (!ok) missed++;
      if (differ === 0) equivalentNames.push(name); else minProbeHits = Math.min(minProbeHits, probeHits);
      variants[name] = { refInputsDiffer: differ, probeInputsDiffer: probeHits, qsiluMlpLoad: r.qsiluMlpLoad, ok };
    }
    d.js.mutants = { referenceInputs: ref.length, probeInputs: probe.length, variants: Object.keys(variants).length, missed, equivalentNames, minProbeHitsOfDiffering: minProbeHits, byVariant: variants };
  }
  // tfm.js without qsilu.js: the browser order (crexp.js, rsilu.js, sha256.js, tfm.js) in a fresh context
  let noQsiluMsg = null; // the raw message for the check below; the result keeps a scrubbed copy
  {
    const ctx = vm.createContext({ Math, Object, Array, Uint8Array, Float32Array, Float64Array, Int32Array, Uint32Array, BigUint64Array, BigInt, DataView, ArrayBuffer, Symbol, Map, Set, Number, String, Error, TypeError, RangeError, JSON, TextDecoder, TextEncoder });
    ctx.globalThis = ctx;
    let err = null;
    try {
      for (const f of ['../infer/exp/js/crexp.js', 'rsilu/js/rsilu.js', '../infer/js/sha256.js', '../infer/js/tfm.js']) vm.runInContext(fs.readFileSync(path.join(ROOT, f), 'utf8'), ctx, { filename: f });
    } catch (e) { err = String(e.message || e); }
    noQsiluMsg = err && err.slice(0, 160);
    d.js.withoutQsiluJs = { threw: err !== null, message: err && PT.scrub(err).slice(0, 160), withAll: (() => { try { const c2 = vm.createContext({}); vm.runInContext(fs.readFileSync(path.join(ROOT, '../infer/build/nnx-tfm.bundle.js'), 'utf8'), c2); return typeof c2.NNXTfm.load === 'function'; } catch (e) { return String(e); } })() };
  }
  // Python
  d.python = pyRun(['neg', qf, others[0].file, path.join(TMP, 'd', 'py')]);
  const jsBad = (r) => r.qsiluMlpLoad === 'E_UNSUPPORTED' && r.reluLoad === 'loaded' && r.rsiluLoad === 'loaded' && r.selfTestFailures > 0;
  const cp0 = d.cPatched;
  d.pass = ['gate_nobarrier_fast', 'gate_nobarrier_fast_port', 'break16'].every((v) => d.c[v].selftest > 0 && d.c[v].qsiludGroup) &&
    ['gate_nobarrier_off', 'neon', 'port'].every((v) => d.c[v].selftest === 0) &&
    ['fma', 'fma_port'].every((k) => cp0[k] && cp0[k].selftest > 0 && cp0[k].qsiludGroup) &&
    ['aPlus1ulp', 'aPlus1ulp_port'].every((k) => cp0[k] && cp0[k].selftest > 0 && Object.entries(cp0[k].load).every(([n, v]) => (n === 'relu' || n === 'rsilu' ? v === 'loaded' : v === 'E_UNSUPPORTED'))) &&
    jsBad(d.js.qsiluRoundedF32) && jsBad(d.js.qsiluMissing) && jsBad(d.js.qsiluAChanged) && d.js.qsiluMissing.qswigluLoad === 'loaded' &&
    d.js.mutants.missed === 0 && d.js.mutants.variants === 15 && JSON.stringify(d.js.mutants.equivalentNames) === JSON.stringify(['canonical (control)', '-(t / D) (control)']) &&
    d.js.withoutQsiluJs.threw && /qsilu\.js/.test(noQsiluMsg) && d.js.withoutQsiluJs.withAll === true && !!d.python.pass;
  res.negativeControls = d;
  console.log('negativeControls', JSON.stringify(Object.assign({}, d, { js: Object.assign({}, d.js, { mutants: Object.assign({}, d.js.mutants, { byVariant: undefined }) }) })));
}

// ------------------------------------------------------------------ e. format, defaults, versions, generated files
function partE(res, qModels) {
  const e = {};
  const schema = JSON.parse(fs.readFileSync(path.join(ROOT, 'spec/schema.json'), 'utf8'));
  const af = (S0) => S0.mlp.fields.find((f) => f.key === 'act');
  e.schema = { enum: af(schema).enum, default: af(schema).default };
  e.jsEmbedded = { enum: af(NNX.SCHEMA).enum, default: af(NNX.SCHEMA).default };
  e.cCompiled = Object.fromEntries(['neon', 'port'].map((v) => [v, JSON.parse(cp.execFileSync(drvPath(v), ['schemadefault'], { encoding: 'utf8' }))]));
  e.genRandom = G.MLP_ACTS;
  e.python = pyRun(['spec', path.join(TMP, 'e')]);
  const chk = (t) => cp.spawnSync(process.execPath, [path.join(ROOT, t), '--check']).status === 0;
  e.upToDate = { schemaJs: chk('../infer/tools/embed-schema.js'), schemaC: chk('../infer/tools/embed-schema-c.js'), golden: chk('tools/make-golden.js'), goldenC: chk('../infer/tools/embed-golden-c.js'), probe: chk('../infer/tools/make-probe.js') };
  {
    const bj = JSON.parse(fs.readFileSync(path.join(ROOT, '../infer/build/bundle.json'), 'utf8'));
    e.upToDate.bundle = Object.entries(bj.parts).every(([p, h]) => sha(path.join(ROOT, '../infer', p)) === h) && sha(path.join(ROOT, '../infer/build/nnx-tfm.bundle.js')) === bj.sha256;
  }
  const NN = require('../../infer/node');
  e.versions = { js: NNX.VERSION, python: e.python.version, c: JSON.parse(cp.execFileSync(drvPath('neon'), ['selftest'], { encoding: 'utf8' })).version, addon: NN._addon().version() };
  {
    const c = { format: 'nnx-tfm', version: 1, kind: 'mlp', inputs: { x: 3 }, hidden: [2], outputs: { n: 1 } };
    const lay = NNX.layoutOf(Object.assign({}, c, { weights: placeholder }));
    e.jsBuildModelNoAct = JSON.parse(NNX.buildModel(c, G.weights(new G.Rng(2), lay)).json).act;
  }
  const f = qModels.find((M) => M.group === 'wizardSize' && M.cfg.hidden.length).file;
  const ins = cp.spawnSync(process.execPath, [path.join(ROOT, '../infer/tools/inspect.js'), f], { encoding: 'utf8' });
  e.inspect = { exit: ins.status, act: (() => { try { return JSON.parse(ins.stdout.slice(0, ins.stdout.lastIndexOf('}') + 1)).act; } catch (x) { return null; } })() };
  {
    const idx = JSON.parse(fs.readFileSync(path.join(__dirname, 'cases/index.json'), 'utf8'));
    e.t1Cases = idx.filter((q) => /^(canonical )?MLP (with )?act (qsilu|QSiLU|qswiglu)\b/.test(q.what)).map((q) => [q.id, q.expect]);
  }
  // the enum starts with the three acts of 1.4.0 in this order (later acts are appended: tanh, 1.6.0, is pinned by T21 e); every
  // copy equals the schema's enum. The library version: the same on the four sides, written into meta.producer (its value is
  // derived from infer/js/tfm.js's VERSION, not repeated here)
  const A3 = ['relu', 'rsilu', 'qsilu'];
  const EN = JSON.stringify(e.schema.enum), V = NNX.VERSION;
  e.pass = JSON.stringify(e.schema.enum.slice(0, A3.length)) === JSON.stringify(A3) && e.schema.default === 'relu' && JSON.stringify(e.jsEmbedded) === JSON.stringify(e.schema) &&
    Object.values(e.cCompiled).every((x) => x.mlpAct === 'relu' && JSON.stringify(x.mlpActs) === EN && x.ffnKind === 'qswiglu') &&
    JSON.stringify(e.genRandom) === EN && !e.python.error && JSON.stringify(e.python.specActs) === EN && JSON.stringify(e.python.pkgActs) === EN &&
    e.python.specDefault === 'relu' && e.python.pkgDefault === 'relu' && e.python.writeNoAct.act === 'relu' && e.python.writeQsilu.act === 'qsilu' &&
    typeof V === 'string' && /^\d+\.\d+\.\d+$/.test(V) && e.python.writeQsilu.producer === `nnx-tfm ${V}` && Object.values(e.upToDate).every((x) => x === true) &&
    ['js', 'python', 'c', 'addon'].every((k) => e.versions[k] === V) && e.jsBuildModelNoAct === 'relu' && e.inspect.exit === 0 && e.inspect.act === 'qsilu' &&
    e.t1Cases.filter(([, x]) => x === 'ok').length === 2 && e.t1Cases.filter(([, x]) => x === 'E_VALUE').length === 2;
  res.format = e;
  console.log('format', JSON.stringify(e));
}

(async function main() {
  const t0 = Date.now();
  fs.rmSync(TMP, { recursive: true, force: true });
  fs.mkdirSync(TMP, { recursive: true });
  const res = { version: NNX.VERSION, ref: REF, rosetta: ROSETTA };
  let t = Date.now();
  partA(res); res.act.seconds = (Date.now() - t) / 1000;
  t = Date.now(); const qModels = await partB(res); res.models.seconds = (Date.now() - t) / 1000;
  t = Date.now(); await partC(res, qModels); res.before130.seconds = (Date.now() - t) / 1000;
  t = Date.now(); await partD(res, qModels); res.negativeControls.seconds = (Date.now() - t) / 1000;
  t = Date.now(); partE(res, qModels); res.format.seconds = (Date.now() - t) / 1000;
  res.seconds = Math.round((Date.now() - t0) / 1000);
  if (skipped.length) res.skippedParts = skipped;
  res.pass = res.act.pass && res.models.pass && res.before130.pass && res.negativeControls.pass && res.format.pass;
  if (res.pass && !KEEP) fs.rmSync(TMP, { recursive: true, force: true });
  PT.writeJson(path.join(__dirname, 'out', 't14_qsilu.json'), res);
  console.log(JSON.stringify({ pass: res.pass, seconds: res.seconds }));
  process.exitCode = res.pass ? 0 : 1;
})().catch((e) => { console.error(e); process.exitCode = 1; });
