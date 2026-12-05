// T10 (DESIGN.md §8; library 1.1.0): the rswiglu gate is the float32 gate, hid = rsiluF32(f32(a)) *f f32(c).
//   a. gate: >= 1M (a, c) double pairs (specials crossed: +-0, NaN, +-Inf, |a| > FLT_MAX, float32 subnormals, t > 1e6; values
//      at and next to float32 rounding midpoints; random doubles over the whole float32 range) through the C kernel of the
//      forward passes (ffn_act via `nnx_test gate`: NEON build in rows of 85 and 13, portable build), infer/js/tfm.js's gate and the
//      PyTorch float32-storage-point mode (model.rswiglu_f32_exact): a', c' and hid bit for bit, 0 differences. Reported: how
//      many hid the 1.0.0 double gate f32(rsilu(a) * c) gives differently, and the float32 training path (rsilu "eager", CPU).
//   b. before / after: the T2 random models (+ T3's 120 structures, group t3) through infer/js/tfm.js: every relu / swiglu / MLP
//      model (relu and rsilu) gives the outputs, K / V, u and traces of 1.0.0 bit for bit (sha256 of the segment files of
//      infer/tests/lib/run-js-seg.js vs tests/t10_before.json, made from the 1.0.0 js/tfm.js); rswiglu models differ. Also C (NEON,
//      portable) = JS on all of them.
//   c. negative controls: builds where the float32 gate is broken must fail nnx_selftest() through the kernel probe group FFN:
//      rsilu.h without barriers + -ffp-contract=fast (NEON and portable; clang fuses the float32 Horner steps), NNX_TEST_BREAK=10
//      (the double gate of 1.0.0); control: without barriers but -ffp-contract=off passes. JS: an rsilu.js whose rsiluF32 is not
//      the float32 canonical order makes load() of an rswiglu model fail with E_UNSUPPORTED; so does every single-fault variant
//      of rsiluF32 (tests/lib/rsilu-f32-mutants.js: each coefficient +-1 ulp or in double, each rounding left out, no guard, max
//      instead of the select) that changes any result on 1M reference inputs.
//   d. the 1.0.0 guard and the re-export path (Python read_model(..., allow_old_rswiglu=True) + write_model): JS, C (driver and
//      Node addon) and Python refuse the old file with E_UNSUPPORTED and load the re-exported one. (T1 has the guard's cases.)
// Usage: node tests/t10_gate.js [--workers 4] [--skip-build] [--make-before OLD_TFM_DIR]  -> tests/out/t10_gate.json
//   --make-before: rewrite tests/t10_before.json from OLD_TFM_DIR, the tfm folder of a 1.0.0 tree (with its rsilu and exp folders
//   beside it; the public repository has no history before 1.7.0 and tests/ref holds no 1.0.0 files). Normal runs only read tests/t10_before.json.
'use strict';
const fs = require('fs');
const path = require('path');
// a file's bytes as float32 (copy exactly the file's bytes: small reads come from Node's shared buffer pool, at an offset)
function readF32(p) { const b = fs.readFileSync(p); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); }
const cp = require('child_process');
const crypto = require('crypto');
const NNX = require('../../infer/js/tfm.js');
const RSiLU = require('../rsilu/js/rsilu.js');
const G = require('../tools/gen-random.js');
const { makeModels } = require('../../infer/tests/lib/t2-models.js');
const S = require('../../infer/tests/lib/seg.js');
const PT = require('./lib/portable.js');

const ROOT = path.resolve(__dirname, '..');
const TMP = path.join(ROOT, 'tmp', 't10');
const BEFORE = path.join(__dirname, 't10_before.json');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const WORKERS = Number(arg('--workers', 4));
const PY = process.env.PY || 'python3';
const fr = Math.fround;
const drv = (v) => path.join(ROOT, '../infer/tests/build', v, 'nnx_test');
const FFN_BIT = 1 << 6; // NNX_PG_FFN (infer/c/nnx_probe.h)

// ------------------------------------------------------------------ a. the gate on (a, c) pairs (tests/lib/gate-pairs.js)
const { genPairs, sameF, cmpArr } = require('./lib/gate-pairs.js');
const DV = new DataView(new ArrayBuffer(8));

function partA(res) {
  const N = (1 << 20) + 4096;
  const { A, C, nSpecial, nMid } = genPairs(N);
  const inp = path.join(TMP, 'gate.in.f64');
  const buf = Buffer.alloc(16 * N);
  Buffer.from(A.buffer).copy(buf, 0);
  Buffer.from(C.buffer).copy(buf, 8 * N);
  fs.writeFileSync(inp, buf);
  // JS: infer/js/tfm.js's gate (the code of the forward pass), rows of 85
  const t0 = Date.now();
  const hidJ = new Float32Array(N);
  const H = 85;
  const lin = new Float64Array(2 * H), row = new Float32Array(H);
  for (let k0 = 0; k0 < N; k0 += H) {
    const h = Math.min(H, N - k0);
    for (let i = 0; i < h; i++) { lin[i] = A[k0 + i]; lin[h + i] = C[k0 + i]; }
    NNX._rswigluGateF32(lin, h, row, null, 0, 0);
    hidJ.set(row.subarray(0, h), k0);
  }
  const jsMs = Date.now() - t0;
  const ga = Float32Array.from(A, fr), gc = Float32Array.from(C, fr);
  // the library's own float32 RSiLU, as a cross-check of the forward's gate
  const hidLib = new Float32Array(N);
  RSiLU.rswigluGateF32(A, C, hidLib, N);
  // 1.0.0's double gate
  const hidOld = new Float32Array(N);
  RSiLU.rswigluGate(A, C, hidOld, N);
  const out = { pairs: N, specialPairs: nSpecial, midpointPairs: nMid, jsMs, js: { vsRsiluLibGateF32: cmpArr(hidJ, hidLib) } };
  // C: the forward's ffn_act
  out.c = {};
  for (const [v, h] of [['neon', 85], ['neon', 13], ['port', 85]]) {
    const o = path.join(TMP, `gate.${v}.${h}.f32`);
    const p = cp.spawnSync('nice', ['-n', '10', drv(v), 'gate', inp, String(h), o]);
    // stored error texts are scrubbed before they are cut: a cut inside a path would hide it from the scrub at the write
    if (p.status !== 0) { out.c[`${v}_h${h}`] = { error: PT.scrub(String(p.stderr)).slice(0, 200) }; continue; }
    const R = readF32(o);
    out.c[`${v}_h${h}`] = { aPrime: cmpArr(R.subarray(0, N), ga), cPrime: cmpArr(R.subarray(N, 2 * N), gc), hid: cmpArr(R.subarray(2 * N), hidJ) };
    fs.rmSync(o);
  }
  // PyTorch
  const po = path.join(TMP, 'gate.torch.f32');
  const pp = cp.spawnSync('nice', ['-n', '10', PY, '-B', path.join(__dirname, 'lib/t10_gate_torch.py'), 'gate', inp, po], { encoding: 'utf8' });
  if (pp.status !== 0) out.torch = { error: PT.scrub(pp.stderr).slice(-400) };
  else {
    const R = readF32(po);
    out.torch = { aPrime: cmpArr(R.subarray(0, N), ga), cPrime: cmpArr(R.subarray(N, 2 * N), gc), hid: cmpArr(R.subarray(2 * N, 3 * N), hidJ),
      trainEagerCpu: cmpArr(R.subarray(3 * N), hidJ) };
    fs.rmSync(po);
  }
  const old = cmpArr(hidOld, hidJ);
  out.oldDoubleGate = { differ: old.diff, fraction: old.diff / N };
  // where the double gate differs: by kind of pair
  const kinds = { special: [0, nSpecial], midpoint: [nSpecial, nSpecial + nMid], random: [nSpecial + nMid, N] };
  out.oldDoubleGate.byKind = Object.fromEntries(Object.entries(kinds).map(([k, [a, b]]) => {
    let d = 0;
    for (let i = a; i < b; i++) if (!sameF(hidOld[i], hidJ[i])) d++;
    return [k, { pairs: b - a, differ: d }];
  }));
  // what the pairs contain
  let nan = 0, inf = 0, sub = 0, negz = 0, bigA = 0, clamp = 0;
  for (let i = 0; i < N; i++) {
    const h = hidJ[i];
    if (h !== h) nan++; else if (!Number.isFinite(h)) inf++; else if (h !== 0 && Math.abs(h) < 2 ** -126) sub++; else if (h === 0 && 1 / h < 0) negz++;
    if (Number.isFinite(A[i]) && Math.abs(A[i]) > 3.4028234663852886e38) bigA++;
    if (Math.abs(ga[i]) > 1e6) clamp++;
  }
  out.coverage = { hidNaN: nan, hidInf: inf, hidSubnormal: sub, hidNegZero: negz, aBeyondFltMax: bigA, tAbove1e6: clamp };
  fs.rmSync(inp);
  const zero = (x) => x && x.diff === 0;
  out.pass = zero(out.js.vsRsiluLibGateF32) && Object.values(out.c).every((x) => zero(x.aPrime) && zero(x.cPrime) && zero(x.hid)) && Object.keys(out.c).length === 3 &&
    !!out.torch && zero(out.torch.aPrime) && zero(out.torch.cPrime) && zero(out.torch.hid) && out.oldDoubleGate.differ > 0 && N >= 1 << 20 &&
    nan > 0 && inf > 0 && sub > 0 && negz > 0 && bigA > 0 && clamp > 0;
  res.gate = out;
  console.log('gate', JSON.stringify(out));
}

// ------------------------------------------------------------------ b. before / after on the T2 (+ T3) random models
function runAll(items, who, runner) {
  const chunks = [];
  for (let w = 0; w < WORKERS; w++) chunks.push([]);
  items.forEach((it, i) => chunks[i % WORKERS].push(Object.assign({}, it, { out: it.model.replace(/\.json$/, `.${who}.seg`) })));
  return Promise.all(chunks.map((ch, w) => {
    const jf = path.join(TMP, `job-${who}-${w}.json`);
    fs.writeFileSync(jf, JSON.stringify({ items: ch }));
    const cmd = runner ? [process.execPath, runner, jf] : [drv(who), 'run', jf];
    return new Promise((ok) => {
      const p = cp.spawn('nice', ['-n', '10', ...cmd], { stdio: ['ignore', 'ignore', 'pipe'] });
      let err = '';
      p.stderr.on('data', (d) => { err += d; });
      p.on('exit', (code) => ok({ code, err: err.slice(0, 300) }));
    });
  }));
}
const segOf = (it, who) => it.model.replace(/\.json$/, `.${who}.seg`);
const sha = (f) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
function digests(f) { // all: the whole segment file (outputs, K / V, u, traces); out: only the float segments (outputs, K / V, u)
  const h = crypto.createHash('sha256');
  for (const g of S.readSegs(f)) if (g.type === 1 || g.type === 2) { h.update(Buffer.from([g.type, 0, 0, 0])); h.update(Buffer.from(new Uint32Array([g.n]).buffer)); h.update(Buffer.from(g.data.buffer, g.data.byteOffset, g.data.byteLength)); }
  return { all: sha(f), out: h.digest('hex') };
}
const isGate = (it) => it.kind === 'tfm' && it.ffn === 'rswiglu';

async function partB(res) {
  const items = makeModels(path.join(TMP, 'b'), { t3: true });
  const t0 = Date.now();
  const jr = await runAll(items, 'js', path.join(__dirname, '../../infer/tests/lib/run-js-seg.js'));
  if (jr.some((x) => x.code !== 0)) throw new Error('JS runner failed: ' + JSON.stringify(jr));
  const out = { models: items.length, jsSeconds: (Date.now() - t0) / 1000 };
  const now = items.map((it) => digests(segOf(it, 'js')));
  if (args.includes('--make-before')) { // 1.0.0's js/tfm.js on the same files: write the manifest (and report the differences)
    const old = path.resolve(arg('--make-before'));
    const runner = path.join(old, 'tests/lib/run-js-seg.js');
    const ver = require(path.join(old, 'js/tfm.js')).VERSION;
    const br = await runAll(items, 'before', runner);
    if (br.some((x) => x.code !== 0)) throw new Error('1.0.0 runner failed: ' + JSON.stringify(br));
    const entries = items.map((it, i) => { const g = digests(segOf(it, 'before')); return { i, group: it.group, kind: it.kind, ffn: it.ffn || it.act, sha256: g.all, outSha256: g.out }; });
    let gv = 0, gd = 0, gt = 0, gtd = 0, gm = 0;
    for (const it of items.filter(isGate)) {
      const c = S.compare(S.readSegs(segOf(it, 'before')), S.readSegs(segOf(it, 'js')));
      gv += c.values; gd += c.diff; gt += c.traces; gtd += c.traceDiff; if (c.diff) gm++;
    }
    const man = { about: 'tests/t10_gate.js part b: sha256 of the tests/lib/run-js-seg.js segment files of the T2 random models (+ T3 structures) computed by nnx-tfm 1.0.0 (js/tfm.js before the float32 rswiglu gate): sha256 = the whole file (outputs, K / V, u, traces), outSha256 = the float segments only (outputs, K / V, u). Made with --make-before.',
      madeWith: { version: ver, tfmJsSha256: sha(path.join(old, 'js/tfm.js')), runJsSegSha256: sha(runner) }, made: new Date().toISOString().slice(0, 10),
      rswigluAt1_0_0VsNow: { models: items.filter(isGate).length, modelsWithOutputDiff: gm, values: gv, valuesDiffer: gd, traces: gt, tracesDiffer: gtd },
      entries };
    fs.writeFileSync(BEFORE, JSON.stringify(man, null, 0).replace(/\},\{/g, '},\n{') + '\n');
    out.manifestWritten = man.rswigluAt1_0_0VsNow;
  }
  const man = JSON.parse(fs.readFileSync(BEFORE, 'utf8'));
  const tally = {};
  let mismatch = 0;
  items.forEach((it, i) => {
    const e = man.entries[i];
    const key = `${it.kind === 'mlp' ? 'mlp-' + it.act : it.ffn}`;
    const t = tally[key] || (tally[key] = { models: 0, same: 0, differ: 0, outputsSame: 0, outputsDiffer: 0 });
    t.models++;
    if (!e || e.group !== it.group || e.kind !== it.kind) { mismatch++; return; }
    if (e.sha256 === now[i].all) t.same++; else t.differ++;
    if (e.outSha256 === now[i].out) t.outputsSame++; else t.outputsDiffer++;
  });
  out.byKind = tally;
  out.manifest = { made: man.made, madeWith: man.madeWith, rswigluAt1_0_0VsNow: man.rswigluAt1_0_0VsNow, entries: man.entries.length, structureMismatch: mismatch };
  // C = JS on the same models (NEON and portable production builds)
  out.c = {};
  for (const v of ['neon', 'port']) {
    const rr = await runAll(items, v);
    const tot = { values: 0, diff: 0, structure: 0, errors: 0, exit: rr.map((x) => x.code) };
    for (const it of items) {
      const ma = JSON.parse(fs.readFileSync(segOf(it, 'js') + '.json', 'utf8')), mb = JSON.parse(fs.readFileSync(segOf(it, v) + '.json', 'utf8'));
      if (ma.error || mb.error) { tot.errors++; continue; }
      const c = S.compare(S.readSegs(segOf(it, 'js')), S.readSegs(segOf(it, v)));
      tot.values += c.values; tot.diff += c.diff; tot.structure += c.structure;
    }
    out.c[v] = tot;
  }
  const nonGate = Object.entries(tally).filter(([k]) => k !== 'rswiglu');
  out.pass = mismatch === 0 && man.entries.length === items.length && nonGate.every(([, t]) => t.differ === 0 && t.same === t.models && t.outputsSame === t.models) &&
    !!tally.rswiglu && tally.rswiglu.outputsDiffer > 0 &&
    Object.values(out.c).every((t) => t.diff === 0 && t.structure === 0 && t.errors === 0 && t.values > 0 && t.exit.every((e) => e === 0));
  res.beforeAfter = out;
  console.log('beforeAfter', JSON.stringify(out));
}

// ------------------------------------------------------------------ c. negative controls
function partC(res) {
  const out = {};
  if (!args.includes('--skip-build')) {
    const b = cp.spawnSync('nice', ['-n', '10', 'bash', path.join(__dirname, '../../infer/tests/c/build.sh'), 'gate', 'break10'], { encoding: 'utf8' });
    if (b.status !== 0) throw new Error('build failed: ' + b.stderr);
  }
  const st = (v) => JSON.parse(cp.execFileSync(drv(v), ['selftest'], { encoding: 'utf8' }));
  for (const v of ['gate_nobarrier_fast', 'gate_nobarrier_fast_port', 'break10', 'gate_nobarrier_off']) {
    const o = st(v);
    out[v] = { selftest: o.selftest, kprobe: o.kprobe, kprobeGroups: o.kprobeGroups, ffnGroup: (o.kprobeGroups & FFN_BIT) !== 0,
      flags: fs.readFileSync(path.join(ROOT, '../infer/tests/build', v, 'FLAGS'), 'utf8').trim() };
  }
  // does clang fuse there at all? count fmadd / fmla instructions on single registers in the gate kernel's object code
  const fused = (extra) => {
    const o = path.join(TMP, 'fwd.o');
    const c = cp.spawnSync('clang', ['-O3', '-mcpu=native', '-std=c11', ...extra, '-I' + path.join(ROOT, '..', 'infer', 'c'), '-I' + path.join(ROOT, '../infer/exp/c'), '-I' + path.join(ROOT, 'rsilu/c'), '-c', '-o', o, path.join(ROOT, '../infer/c/nnx_fwd.c')]);
    if (c.status !== 0) return null;
    const t = cp.spawnSync('otool', ['-tv', o], { encoding: 'utf8', maxBuffer: 1 << 28 }).stdout;
    fs.rmSync(o);
    return (t.match(/\bfml[as]\.4s|\bfmadd\s+s/g) || []).length;
  };
  out.float32FmaInstructions = { production: fused(['-ffp-contract=off']), noBarrierContractFast: fused(['-ffp-contract=fast', '-DRSILU_NO_BARRIER']), contractFastWithBarriers: fused(['-ffp-contract=fast']) };
  // JS: an rsilu.js whose rsiluF32 is not the float32 canonical order (here: the double RSiLU rounded once)
  const bad = (patch) => {
    const keys = Object.keys(require.cache).filter((k) => /(?:tfm|infer)[/\\]js[/\\]tfm\.js$/.test(k) || /rsilu[/\\]js[/\\]rsilu\.js$/.test(k));
    for (const k of keys) delete require.cache[k];
    const R = require('../rsilu/js/rsilu.js');
    const keep = { rsiluF32: R.rsiluF32 };
    patch(R);
    const N2 = require('../../infer/js/tfm.js');
    let code = 'loaded';
    try { const g = N2._golden().find((x) => x.model.ffn && x.model.ffn.kind === 'rswiglu'); N2.load(g.model, undefined, { _noSelfTest: true }); } catch (e) { code = e.code || String(e); }
    const relu = N2._golden().find((x) => x.model.ffn && x.model.ffn.kind === 'relu');
    let reluCode = 'loaded';
    try { N2.load(relu.model, undefined, { _noSelfTest: true }); } catch (e) { reluCode = e.code || String(e); }
    const selfTest = N2.selfTest();
    Object.assign(R, keep);
    for (const k of Object.keys(require.cache).filter((k2) => /(?:tfm|infer)[/\\]js[/\\]tfm\.js$/.test(k2) || /rsilu[/\\]js[/\\]rsilu\.js$/.test(k2))) delete require.cache[k];
    return { rswigluLoad: code, reluLoad: reluCode, selfTestFailures: selfTest };
  };
  out.jsRsiluF32Rounded = bad((R) => { const d = R.rsilu; R.rsiluF32 = (x) => fr(d(fr(x))); });
  out.jsRsiluF32Missing = bad((R) => { R.rsiluF32 = undefined; });
  // JS: single-fault variants of rsiluF32 (tests/lib/rsilu-f32-mutants.js). A variant that changes any result on the reference
  // inputs (1M random float32: half log-uniform magnitudes 2^-40 .. 2^41, half random bit patterns; plus the specials) must make
  // load() of an rswiglu model fail (E_UNSUPPORTED) while a relu model still loads; a variant equal to rsiluF32 on all of them
  // must load (only "rounding x left out" is: the gate passes float32 values only).
  {
    const MU = require('./lib/rsilu-f32-mutants.js');
    const rng = new G.Rng(1010);
    const ref = [0, -0, Infinity, -Infinity, NaN, 1e6, -1e6, 999999.9375, 1000000.0625, 1.401298464324817e-45, -1.1754942106924411e-38];
    for (let i = 0; i < 1000000; i++) {
      if (i & 1) { DV.setUint32(0, Math.floor(rng.u() * 4294967296)); ref.push(DV.getFloat32(0)); }
      else ref.push((rng.chance(0.5) ? -1 : 1) * fr((1 + rng.u()) * 2 ** rng.int(-40, 40)));
    }
    const probe = NNX._rsProbe();
    const sameV = (a, b) => (a !== a && b !== b) || Object.is(a, b);
    const variants = {};
    let missed = 0, equivalent = 0, minProbeHits = Infinity;
    const equivalentNames = [];
    for (const [name, f] of MU.variants()) {
      let differ = 0, probeHits = 0;
      for (const x of ref) if (!sameV(f(x), RSiLU.rsiluF32(x))) differ++;
      for (const x of probe) if (!sameV(f(x), NNX._rsiluF32Own(x))) probeHits++;
      const r = bad((R) => { R.rsiluF32 = f; });
      const expect = differ > 0 ? 'E_UNSUPPORTED' : 'loaded';
      const ok = r.rswigluLoad === expect && r.reluLoad === 'loaded';
      if (!ok) missed++;
      if (differ === 0) { equivalent++; equivalentNames.push(name); } else minProbeHits = Math.min(minProbeHits, probeHits);
      variants[name] = { refInputsDiffer: differ, probeInputsDiffer: probeHits, rswigluLoad: r.rswigluLoad, reluLoad: r.reluLoad, ok };
    }
    out.jsRsiluF32Variants = { referenceInputs: ref.length, probeInputs: probe.length, variants: Object.keys(variants).length,
      caughtOrEquivalentOk: Object.keys(variants).length - missed, missed, equivalent, equivalentNames, minProbeHitsOfDiffering: minProbeHits, byVariant: variants };
  }
  out.pass = ['gate_nobarrier_fast', 'gate_nobarrier_fast_port', 'break10'].every((v) => out[v].selftest > 0 && out[v].ffnGroup) &&
    out.gate_nobarrier_off.selftest === 0 && out.jsRsiluF32Rounded.rswigluLoad === 'E_UNSUPPORTED' && out.jsRsiluF32Rounded.reluLoad === 'loaded' &&
    out.jsRsiluF32Rounded.selfTestFailures > 0 && out.jsRsiluF32Missing.rswigluLoad === 'E_UNSUPPORTED' &&
    out.jsRsiluF32Variants.missed === 0 && out.jsRsiluF32Variants.variants === 47 &&
    JSON.stringify(out.jsRsiluF32Variants.equivalentNames) === JSON.stringify(['canonical (control)', 'rounding x left out']);
  res.negativeControls = out;
  console.log('negativeControls', JSON.stringify(out));
}

// ------------------------------------------------------------------ d. the 1.0.0 guard and the re-export path
function partD(res) {
  const d = path.join(TMP, 'reexport');
  const p = cp.spawnSync('nice', ['-n', '10', PY, '-B', path.join(__dirname, 'lib/t10_gate_torch.py'), 'reexport', d], { encoding: 'utf8' });
  const out = { python: p.status === 0 ? JSON.parse(p.stdout.trim().split('\n').pop()) : { error: PT.scrub(p.stderr).slice(-400) } };
  const jsLoad = (f) => { try { NNX.loadFile(f); return 'loaded'; } catch (e) { return e.code || String(e); } };
  out.js = { old: jsLoad(path.join(d, 'old.json')), new: jsLoad(path.join(d, 'new.json')) };
  const NN = require('../../infer/node');
  const addonLoad = (f) => { try { NN.loadFile(f); return 'loaded'; } catch (e) { return e.code || String(e); } };
  out.addon = { old: addonLoad(path.join(d, 'old.json')), new: addonLoad(path.join(d, 'new.json')) };
  const cLoad = (f, tag) => {
    const jf = path.join(d, `job-${tag}.json`), of = path.join(d, `${tag}.seg`);
    fs.writeFileSync(path.join(d, 'x.f32'), Buffer.alloc(0));
    fs.writeFileSync(jf, JSON.stringify({ items: [{ model: f, in: path.join(d, 'x.f32'), out: of, contexts: 0 }] }));
    cp.spawnSync(drv('neon'), ['run', jf]);
    const m = JSON.parse(fs.readFileSync(of + '.json', 'utf8'));
    return m.error ? m.error.code : 'loaded';
  };
  out.c = { old: cLoad(path.join(d, 'old.json'), 'old'), new: cLoad(path.join(d, 'new.json'), 'new') };
  out.pass = !!out.python.pass && ['js', 'addon', 'c'].every((k) => out[k].old === 'E_UNSUPPORTED' && out[k].new === 'loaded');
  res.guard = out;
  console.log('guard', JSON.stringify(out));
}

(async function main() {
  const t0 = Date.now();
  fs.rmSync(TMP, { recursive: true, force: true });
  fs.mkdirSync(TMP, { recursive: true });
  const res = { version: NNX.VERSION };
  partA(res);
  await partB(res);
  partC(res);
  partD(res);
  res.seconds = Math.round((Date.now() - t0) / 1000);
  res.pass = res.gate.pass && res.beforeAfter.pass && res.negativeControls.pass && res.guard.pass;
  if (res.pass) fs.rmSync(TMP, { recursive: true, force: true });
  PT.writeJson(path.join(__dirname, 'out', 't10_gate.json'), res);
  console.log(JSON.stringify({ pass: res.pass, seconds: res.seconds }));
  process.exitCode = res.pass ? 0 : 1;
})().catch((e) => { console.error(e); process.exitCode = 1; });
