// T11 (DESIGN.md §8; library 1.2.0): the qswiglu FFN, hid = qsiluF32(f32(a)) *f f32(c), and the default ffn.kind = qswiglu.
//   a. gate: >= 1M (a, c) double pairs (tests/lib/gate-pairs.js, the pairs of T10 a: specials crossed, float32 rounding midpoints,
//      random doubles over the float32 range) through the C kernel of the forward passes (ffn_act via `nnx_test gate ... qswiglu`:
//      NEON build in rows of 85 and 13, portable build), infer/js/tfm.js's gate, qsilu.js's qswigluGateF32, the PyTorch
//      float32-storage-point mode (model.qswiglu_f32_exact), the float32 training path on the CPU (qsilu "eager" and "naive") and
//      the RT02 training gate (S_EAGER['0/2'] of runs/v5-tfm-full/ratglu02/lib/rq_gate.py of the Wizard project): a', c' and hid
//      bit for bit, 0 differences. Reported: how many hid the double QSwiGLU gate f32(qsilu(a) * c) and the rswiglu gate give
//      differently. Without WIZARD_ROOT only the RT02 column is skipped (gate.torch.rt02Gate and its info gate.torch.info.rt02 are
//      part-skip records, both listed in skippedParts); everything else of T11 runs. With WIZARD_ROOT set, rq_gate.py is required.
//   b. before / after against 1.1.0: the T2 random models (+ T3's 120 structures) through infer/js/tfm.js give the outputs, K / V, u and
//      traces of 1.1.0 bit for bit for every relu / swiglu / rswiglu / MLP model (sha256 of the infer/tests/lib/run-js-seg.js segment
//      files vs tests/t11_before.json, made by the 1.1.0 js/tfm.js); the 1.1.0 readers (JS, Python, C) refuse a qswiglu file
//      (E_VALUE at ffn.kind) and read a file without ffn.kind as rswiglu (recorded in the manifest). The 134 qswiglu models of
//      infer/tests/lib/t2-models.js: C (NEON, portable) = JS (T2 compares them in every build variant).
//   c. negative controls: builds where the qswiglu gate is broken fail nnx_selftest() through the kernel probe group QSILU (bit 9):
//      qsilu.h without barriers + -ffp-contract=fast (NEON and portable: D * t + 2 fused), NNX_TEST_BREAK=11 (the double gate);
//      control: without barriers but -ffp-contract=off passes. JS: a qsilu.js whose qsiluF32 is the double QSiLU rounded once, or
//      missing, or whose constant a differs, makes load() of a qswiglu model fail with E_UNSUPPORTED (relu and rswiglu still
//      load; selfTest() fails); so does every single-fault variant of qsiluF32 (tests/lib/qsilu-f32-mutants.js) that changes any
//      result on 1M reference inputs. Python: io.check_qsilu_consts refuses a +-1 ulp, a in float32, another guard (part d).
//   d. the default lives in spec/schema.json only: its ffn.kind default == infer/js/tfm.js's embedded copy == NNX.DEFAULT_FFN_KIND ==
//      the table compiled into C (`nnx_test schemadefault`, NEON and portable; infer/c/nnx_schema.h up to date) == Python's
//      spec.DEFAULT_FFN_KIND / nnx_tfm.DEFAULT_FFN_KIND == what io.write_model and NNX.buildModel write for a config without
//      ffn.kind (written out: "kind": "qswiglu") == "qswiglu"; the FFN kinds of gen-random.js and Python == the schema's enum.
//      A model file without ffn.kind (and one without ffn) loads as qswiglu in Python, JS, C and the Node addon, with the same
//      modelId and outputs (and traces) bit-identical to the same file with "qswiglu" written out.
// Usage: node tests/t11_qswiglu.js [--workers 4] [--make-before OLD_TFM_DIR]  -> tests/out/t11_qswiglu.json
//   --make-before: rewrite tests/t11_before.json from a 1.1.0 tree OLD_TFM_DIR: the 1.1.0 files tfm/js, tfm/python, tfm/tests/lib,
//     tfm/tests/c, tfm/c, tfm/spec, tfm/tools, rsilu/js, rsilu/c, rsilu/python, rsilu/coeffs.json, exp/js and exp/c in their 1.1.0
//     layout, e.g. under tmp/v110, with the old C driver built (bash tmp/v110/tfm/tests/c/build.sh neon); then OLD_TFM_DIR =
//     tmp/v110/tfm. The 1.1.0 tree is not among the reference files of common/tests/ref (1.2.0, 1.3.0, 1.4.0-metal, 1.5.1).
//   The C builds must exist (infer/tests/c/build.sh neon port breaks gate; run_all.sh's c_build).
'use strict';
const fs = require('fs');
const path = require('path');
const PT = require('./lib/portable.js');
// a file's bytes as float32 (copy exactly the file's bytes: small reads come from Node's shared buffer pool, at an offset)
function readF32(p) { const b = fs.readFileSync(p); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); }
const cp = require('child_process');
const crypto = require('crypto');
const NNX = require('../../infer/js/tfm.js');
const QSiLU = require('../rsilu/js/qsilu.js');
const RSiLU = require('../rsilu/js/rsilu.js');
const G = require('../tools/gen-random.js');
const { makeModels } = require('../../infer/tests/lib/t2-models.js');
const { genPairs, sameF, cmpArr } = require('./lib/gate-pairs.js');
const S = require('../../infer/tests/lib/seg.js');

const ROOT = path.resolve(__dirname, '..');
const TMP = path.join(ROOT, 'tmp', 't11');
const BEFORE = path.join(__dirname, 't11_before.json');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const WORKERS = Number(arg('--workers', 4));
const PY = process.env.PY || 'python3';
const fr = Math.fround;
const drv = (v) => path.join(ROOT, '../infer/tests/build', v, 'nnx_test');
const QSILU_BIT = 1 << 9; // NNX_PG_QSILU (infer/c/nnx_probe.h)
const sha = (f) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const DV = new DataView(new ArrayBuffer(8));

// ------------------------------------------------------------------ a. the gate on (a, c) pairs
function partA(res) {
  const N = (1 << 20) + 4096;
  const { A, C, nSpecial, nMid } = genPairs(N);
  const inp = path.join(TMP, 'gate.in.f64');
  const buf = Buffer.alloc(16 * N);
  Buffer.from(A.buffer).copy(buf, 0);
  Buffer.from(C.buffer).copy(buf, 8 * N);
  fs.writeFileSync(inp, buf);
  // JS: infer/js/tfm.js's gate (the code of the forward pass), rows of 85
  const hidJ = new Float32Array(N);
  const H = 85;
  const lin = new Float64Array(2 * H), row = new Float32Array(H);
  for (let k0 = 0; k0 < N; k0 += H) {
    const h = Math.min(H, N - k0);
    for (let i = 0; i < h; i++) { lin[i] = A[k0 + i]; lin[h + i] = C[k0 + i]; }
    NNX._qswigluGateF32(lin, h, row, null, 0, 0);
    hidJ.set(row.subarray(0, h), k0);
  }
  const ga = Float32Array.from(A, fr), gc = Float32Array.from(C, fr);
  const hidLib = QSiLU.qswigluGateF32(A, C, new Float32Array(N), N);
  const hidD = QSiLU.qswigluGate(A, C, new Float32Array(N), N);      // the double QSwiGLU gate (break 11)
  const hidR = RSiLU.rswigluGateF32(A, C, new Float32Array(N), N);   // the rswiglu gate (another function)
  const out = { pairs: N, specialPairs: nSpecial, midpointPairs: nMid, js: { vsQsiluLibGateF32: cmpArr(hidJ, hidLib) } };
  out.c = {};
  for (const [v, h] of [['neon', 85], ['neon', 13], ['port', 85]]) {
    const o = path.join(TMP, `gate.${v}.${h}.f32`);
    const p = cp.spawnSync('nice', ['-n', '10', drv(v), 'gate', inp, String(h), o, 'qswiglu']);
    // stored error texts are scrubbed before they are cut: a cut inside a path would hide it from the scrub at the write
    if (p.status !== 0) { out.c[`${v}_h${h}`] = { error: PT.scrub(String(p.stderr)).slice(0, 200) }; continue; }
    const R = readF32(o);
    out.c[`${v}_h${h}`] = { aPrime: cmpArr(R.subarray(0, N), ga), cPrime: cmpArr(R.subarray(N, 2 * N), gc), hid: cmpArr(R.subarray(2 * N), hidJ) };
    fs.rmSync(o);
  }
  // the RT02 column needs the Wizard project (t11_torch.py reads the same switch: five columns without it, six with it)
  const wiz = PT.wizardRoot() !== null;
  const rt02Skip = PT.partSkipped(PT.REASONS.wizard, ['$WIZARD_ROOT/runs/v5-tfm-full/ratglu02/lib/rq_gate.py']);
  const po = path.join(TMP, 'gate.torch.f32');
  const pp = cp.spawnSync('nice', ['-n', '10', PY, '-B', path.join(__dirname, 'lib/t11_torch.py'), 'gate', inp, po], { encoding: 'utf8' });
  if (pp.status !== 0) out.torch = { error: PT.scrub(pp.stderr).slice(-600) };
  else {
    const R = readF32(po);
    const seg = (k) => R.subarray(k * N, (k + 1) * N);
    const cols = wiz ? 6 : 5;
    if (R.length !== cols * N) out.torch = { error: `t11_torch.py gate wrote ${R.length / N} columns, expected ${cols}` };
    else {
      out.torch = { aPrime: cmpArr(seg(0), ga), cPrime: cmpArr(seg(1), gc), emu: cmpArr(seg(2), hidJ), trainEagerCpu: cmpArr(seg(3), hidJ),
        trainNaiveCpu: cmpArr(seg(4), hidJ), rt02Gate: wiz ? cmpArr(seg(5), hidJ) : rt02Skip, info: JSON.parse(pp.stdout.trim().split('\n').pop()) };
    }
    fs.rmSync(po);
  }
  out.doubleGateDiffers = cmpArr(hidD, hidJ).diff;
  out.rswigluGateDiffers = cmpArr(hidR, hidJ).diff;
  let nan = 0, inf = 0, sub = 0, negz = 0, clamp = 0;
  for (let i = 0; i < N; i++) {
    const h = hidJ[i];
    if (h !== h) nan++; else if (!Number.isFinite(h)) inf++; else if (h !== 0 && Math.abs(h) < 2 ** -126) sub++; else if (h === 0 && 1 / h < 0) negz++;
    if (Math.abs(ga[i]) > 1e6) clamp++;
  }
  out.coverage = { hidNaN: nan, hidInf: inf, hidSubnormal: sub, hidNegZero: negz, tAbove1e6: clamp };
  fs.rmSync(inp);
  const zero = (x) => x && x.diff === 0;
  // the RT02 column counts only when it ran: with WIZARD_ROOT set it must have run (and t11_torch.py must agree)
  const rt02Ran = wiz && !!out.torch && !out.torch.error && !PT.isPartSkipped(out.torch.info.rt02);
  const rt02Ok = wiz ? rt02Ran && zero(out.torch.rt02Gate) && out.torch.info.rt02ASameBits === true
    : !!out.torch && PT.isPartSkipped(out.torch.rt02Gate) && !!out.torch.info && PT.isPartSkipped(out.torch.info.rt02);
  out.pass = zero(out.js.vsQsiluLibGateF32) && Object.keys(out.c).length === 3 && Object.values(out.c).every((x) => zero(x.aPrime) && zero(x.cPrime) && zero(x.hid)) &&
    !!out.torch && ['aPrime', 'cPrime', 'emu', 'trainEagerCpu', 'trainNaiveCpu'].every((k) => zero(out.torch[k])) && rt02Ok &&
    out.doubleGateDiffers > 0 && out.rswigluGateDiffers > 0 && N >= 1 << 20 && nan > 0 && inf > 0 && sub > 0 && negz > 0 && clamp > 0;
  res.gate = out;
  console.log('gate', JSON.stringify(out));
}

// ------------------------------------------------------------------ helpers: run items through JS / C / the 1.1.0 JS
function runAll(items, who, runner) {
  const chunks = [];
  for (let w = 0; w < WORKERS; w++) chunks.push([]);
  items.forEach((it, i) => chunks[i % WORKERS].push(Object.assign({}, it, { out: it.model.replace(/\.json$/, `.${who}.seg`) })));
  return Promise.all(chunks.map((ch, w) => {
    if (!ch.length) return Promise.resolve({ code: 0 });
    const jf = path.join(TMP, `job-${who}-${w}-${Date.now()}.json`);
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
const metaOf = (it, who) => JSON.parse(fs.readFileSync(segOf(it, who) + '.json', 'utf8'));
function digests(f) { // all: the whole segment file (outputs, K / V, u, traces); out: only the float segments
  const h = crypto.createHash('sha256');
  for (const g of S.readSegs(f)) if (g.type === 1 || g.type === 2) { h.update(Buffer.from([g.type, 0, 0, 0])); h.update(Buffer.from(new Uint32Array([g.n]).buffer)); h.update(Buffer.from(g.data.buffer, g.data.byteOffset, g.data.byteLength)); }
  return { all: sha(f), out: h.digest('hex') };
}
const isQ = (it) => it.kind === 'tfm' && it.ffn === 'qswiglu';

// variants of a qswiglu model file: ffn.kind left out, ffn left out (when hidden and bias are the defaults)
function noKindVariants(it) {
  const j = JSON.parse(fs.readFileSync(it.model, 'utf8'));
  const out = [];
  const a = JSON.parse(JSON.stringify(j));
  delete a.ffn.kind;
  const fa = it.model.replace(/\.json$/, '.nokind.json');
  fs.writeFileSync(fa, JSON.stringify(a));
  out.push(Object.assign({}, it, { model: fa, variant: 'noKind', of: it.model }));
  if (j.ffn.bias === true && j.ffn.hidden === Math.floor((4 * j.d + 1) / 3)) {
    const b = JSON.parse(JSON.stringify(j));
    delete b.ffn;
    const fb = it.model.replace(/\.json$/, '.noffn.json');
    fs.writeFileSync(fb, JSON.stringify(b));
    out.push(Object.assign({}, it, { model: fb, variant: 'noFfn', of: it.model }));
  }
  return out;
}

// the 1.1.0 readers (tree OLD) on a few files: JS load, Python read_model, C (OLD's tests/build/neon driver, `run` of 0 contexts)
function oldReaders(OLD, files) {
  const OJS = require(path.join(OLD, 'js/tfm.js'));
  const r = {};
  for (const [tag, f] of Object.entries(files)) {
    const o = {};
    try { const m = OJS.loadFile(f); o.js = { code: 'loaded', ffn: m.config.ffn.kind }; } catch (e) { o.js = { code: e.code || String(e), path: e.path }; }
    const code = 'import json, sys\nsys.path.insert(0, sys.argv[1])\nimport nnx_tfm as nt\ntry:\n    c, t, i = nt.read_model(sys.argv[2]); print(json.dumps({"code": "loaded", "ffn": c["ffn"]["kind"], "version": nt.__version__}))\nexcept nt.NnxError as e:\n    print(json.dumps({"code": e.code, "path": e.path, "version": nt.__version__}))\n';
    const p = cp.spawnSync(PY, ['-B', '-c', code, path.join(OLD, 'python'), f], { encoding: 'utf8' });
    o.python = p.status === 0 ? JSON.parse(p.stdout.trim().split('\n').pop()) : { error: PT.scrub(p.stderr).slice(-300) };
    const d = path.dirname(f), jf = path.join(d, `old-job-${tag}.json`), of = path.join(d, `old-${tag}.seg`);
    fs.writeFileSync(path.join(d, 'empty.f32'), Buffer.alloc(0));
    fs.writeFileSync(jf, JSON.stringify({ items: [{ model: f, in: path.join(d, 'empty.f32'), out: of, contexts: 0 }] }));
    const c = cp.spawnSync(path.join(OLD, 'tests/build/neon/nnx_test'), ['run', jf]);
    try { const m = JSON.parse(fs.readFileSync(of + '.json', 'utf8')); o.c = m.error ? { code: m.error.code, path: m.error.path } : { code: 'loaded' }; } catch (e) { o.c = { error: PT.scrub(String(c.stderr)).slice(0, 200) }; }
    r[tag] = o;
  }
  return r;
}

// ------------------------------------------------------------------ b. before / after against 1.1.0
async function partB(res) {
  const items = makeModels(path.join(TMP, 'b'), { t3: true, qswiglu: true });
  const t0 = Date.now();
  const jr = await runAll(items, 'js', path.join(__dirname, '../../infer/tests/lib/run-js-seg.js'));
  if (jr.some((x) => x.code !== 0)) throw new Error('JS runner failed: ' + JSON.stringify(jr));
  const out = { models: items.length, qswigluModels: items.filter(isQ).length, jsSeconds: (Date.now() - t0) / 1000 };
  const now = items.map((it) => digests(segOf(it, 'js')));
  const q0 = items.find((it) => isQ(it) && it.hasCand && it.nCtx); // a qswiglu model with candidates and a context head
  const qvars = noKindVariants(q0);
  if (args.includes('--make-before')) {
    const old = path.resolve(arg('--make-before'));
    const runner = path.join(old, 'tests/lib/run-js-seg.js');
    const ver = require(path.join(old, 'js/tfm.js')).VERSION;
    const br = await runAll(items, 'before', runner);
    if (br.some((x) => x.code !== 0)) throw new Error('1.1.0 runner failed: ' + JSON.stringify(br));
    const entries = items.map((it, i) => {
      const m = metaOf(it, 'before');
      if (m.error) return { i, group: it.group, kind: it.kind, ffn: it.ffn || it.act, error: m.error.code, errorPath: m.error.path };
      const g = digests(segOf(it, 'before'));
      return { i, group: it.group, kind: it.kind, ffn: it.ffn || it.act, sha256: g.all, outSha256: g.out };
    });
    // the 1.1.0 readers on a qswiglu file and on the same file without ffn.kind / ffn; and what 1.1.0 computes for the latter
    const readers = oldReaders(old, Object.fromEntries([['qswiglu', q0.model]].concat(qvars.map((v) => [v.variant, v.model]))));
    const bv = await runAll(qvars, 'before', runner);
    const nv = await runAll(qvars, 'jsv', path.join(__dirname, '../../infer/tests/lib/run-js-seg.js'));
    if (bv.concat(nv).some((x) => x.code !== 0)) throw new Error('runner failed (no-kind variants)');
    const noKindOld = qvars.map((v) => { const c = S.compare(S.readSegs(segOf(v, 'before')), S.readSegs(segOf(v, 'jsv'))); return { variant: v.variant, values: c.values, valuesDiffer: c.diff }; });
    const man = { about: 'tests/t11_qswiglu.js part b: sha256 of the tests/lib/run-js-seg.js segment files of the T2 random models (+ T3 structures, + the qswiglu group) computed by nnx-tfm 1.1.0 (js/tfm.js before qswiglu): sha256 = the whole file (outputs, K / V, u, traces), outSha256 = the float segments only; error = the 1.1.0 load error (qswiglu models). oldReaders: the 1.1.0 JS / Python / C readers on a qswiglu file and on the same file without ffn.kind (and without ffn); noKindOld: 1.1.0 (as rswiglu) vs 1.2.0 (as qswiglu) outputs of those files. Made with --make-before.',
      madeWith: { version: ver, tfmJsSha256: sha(path.join(old, 'js/tfm.js')), runJsSegSha256: sha(runner) }, made: new Date().toISOString().slice(0, 10),
      oldReaders: readers, noKindOld, entries };
    fs.writeFileSync(BEFORE, JSON.stringify(man, null, 0).replace(/\},\{/g, '},\n{') + '\n');
    out.manifestWritten = { entries: entries.length, oldReaders: readers, noKindOld };
  }
  const man = JSON.parse(fs.readFileSync(BEFORE, 'utf8'));
  const tally = {};
  let mismatch = 0;
  items.forEach((it, i) => {
    const e = man.entries[i];
    const key = it.kind === 'mlp' ? 'mlp-' + it.act : it.ffn;
    const t = tally[key] || (tally[key] = { models: 0, same: 0, differ: 0, outputsSame: 0, oldError: {} });
    t.models++;
    if (!e || e.group !== it.group || e.kind !== it.kind || (e.ffn !== (it.ffn || it.act))) { mismatch++; return; }
    if (e.error) { t.oldError[`${e.error} ${e.errorPath}`] = (t.oldError[`${e.error} ${e.errorPath}`] || 0) + 1; return; }
    if (e.sha256 === now[i].all) t.same++; else t.differ++;
    if (e.outSha256 === now[i].out) t.outputsSame++;
  });
  out.byKind = tally;
  out.manifest = { made: man.made, madeWith: man.madeWith, entries: man.entries.length, structureMismatch: mismatch, oldReaders: man.oldReaders, noKindOld: man.noKindOld };
  // C = JS on the qswiglu models (NEON and portable production builds; T2 does every variant)
  const qi = items.filter(isQ);
  out.c = {};
  for (const v of ['neon', 'port']) {
    const rr = await runAll(qi, v);
    const tot = { values: 0, diff: 0, structure: 0, errors: 0, exit: rr.map((x) => x.code) };
    for (const it of qi) {
      const ma = metaOf(it, 'js'), mb = metaOf(it, v);
      if (ma.error || mb.error) { tot.errors++; continue; }
      const c = S.compare(S.readSegs(segOf(it, 'js')), S.readSegs(segOf(it, v)));
      tot.values += c.values; tot.diff += c.diff + c.traceDiff; tot.structure += c.structure;
    }
    out.c[v] = tot;
  }
  const oldQ = (k) => man.oldReaders && man.oldReaders[k];
  const refusedQ = oldQ('qswiglu') && ['js', 'python', 'c'].every((s) => oldQ('qswiglu')[s].code === 'E_VALUE' && oldQ('qswiglu')[s].path === 'ffn.kind');
  const noKindAsRswiglu = oldQ('noKind') && ['js', 'python', 'c'].every((s) => oldQ('noKind')[s].code === 'loaded') && oldQ('noKind').js.ffn === 'rswiglu' && oldQ('noKind').python.ffn === 'rswiglu';
  out.old110 = { qswigluRefusedCleanly: !!refusedQ, noKindReadAsRswiglu: !!noKindAsRswiglu, noKindOutputsDifferFrom120: (man.noKindOld || []).every((x) => x.valuesDiffer > 0) };
  const nonQ = Object.entries(tally).filter(([k]) => k !== 'qswiglu');
  out.pass = mismatch === 0 && man.entries.length === items.length && nonQ.length === 5 &&
    nonQ.every(([, t]) => t.differ === 0 && t.same === t.models && t.outputsSame === t.models && Object.keys(t.oldError).length === 0) &&
    !!tally.qswiglu && tally.qswiglu.models >= 130 && JSON.stringify(Object.keys(tally.qswiglu.oldError)) === JSON.stringify(['E_VALUE ffn.kind']) &&
    out.old110.qswigluRefusedCleanly && out.old110.noKindReadAsRswiglu && out.old110.noKindOutputsDifferFrom120 && (man.noKindOld || []).length > 0 &&
    Object.values(out.c).every((t) => t.diff === 0 && t.structure === 0 && t.errors === 0 && t.values > 0 && t.exit.every((e) => e === 0));
  res.beforeAfter = out;
  console.log('beforeAfter', JSON.stringify(out));
  return items;
}

// ------------------------------------------------------------------ c. negative controls
function partC(res) {
  const out = {};
  const st = (v) => JSON.parse(cp.execFileSync(drv(v), ['selftest'], { encoding: 'utf8' }));
  for (const v of ['gate_nobarrier_fast', 'gate_nobarrier_fast_port', 'break11', 'gate_nobarrier_off', 'neon', 'port']) {
    const o = st(v);
    out[v] = { selftest: o.selftest, kprobe: o.kprobe, kprobeGroups: o.kprobeGroups, qsiluGroup: (o.kprobeGroups & QSILU_BIT) !== 0,
      flags: fs.readFileSync(path.join(ROOT, '../infer/tests/build', v, 'FLAGS'), 'utf8').trim() };
  }
  const reload = () => {
    for (const k of Object.keys(require.cache).filter((k2) => /(?:tfm|infer)[/\\]js[/\\]tfm\.js$/.test(k2) || /rsilu[/\\]js[/\\]qsilu\.js$/.test(k2))) delete require.cache[k];
  };
  const bad = (patch) => {
    reload();
    const Q = require('../rsilu/js/qsilu.js');
    const keep = { qsiluF32: Q.qsiluF32, COEFFS: Q.COEFFS };
    patch(Q);
    const N2 = require('../../infer/js/tfm.js');
    const loadCode = (kind) => {
      const g = N2._golden().find((x) => x.model.ffn && x.model.ffn.kind === kind);
      try { N2.load(g.model, undefined, { _noSelfTest: true }); return 'loaded'; } catch (e) { return e.code || String(e); }
    };
    const r = { qswigluLoad: loadCode('qswiglu'), rswigluLoad: loadCode('rswiglu'), reluLoad: loadCode('relu'), selfTestFailures: N2.selfTest() };
    Object.assign(Q, keep);
    reload();
    return r;
  };
  out.jsQsiluF32Rounded = bad((Q) => { const d = Q.qsilu; Q.qsiluF32 = (x) => fr(d(fr(x))); });
  out.jsQsiluF32Missing = bad((Q) => { Q.qsiluF32 = undefined; });
  out.jsQsiluAChanged = bad((Q) => { DV.setFloat64(0, Q.COEFFS.a); DV.setBigUint64(0, DV.getBigUint64(0) + 1n); Q.COEFFS = Object.assign({}, Q.COEFFS, { a: DV.getFloat64(0) }); });
  {
    const MU = require('./lib/qsilu-f32-mutants.js');
    const rng = new G.Rng(1011);
    const ref = [0, -0, Infinity, -Infinity, NaN, 1e6, -1e6, 999999.9375, 1000000.0625, 1.401298464324817e-45, -1.1754942106924411e-38];
    const D4 = new DataView(new ArrayBuffer(4));
    for (let i = 0; i < 1000000; i++) {
      if (i & 1) { D4.setUint32(0, Math.floor(rng.u() * 4294967296)); ref.push(D4.getFloat32(0)); }
      else ref.push((rng.chance(0.5) ? -1 : 1) * fr((1 + rng.u()) * 2 ** rng.int(-40, 40)));
    }
    const probe = NNX._qProbe();
    const sameV = (a, b) => (a !== a && b !== b) || Object.is(a, b);
    const variants = {};
    let missed = 0, minProbeHits = Infinity;
    const equivalentNames = [];
    for (const [name, f] of MU.variants()) {
      let differ = 0, probeHits = 0;
      for (const x of ref) if (!sameV(f(x), QSiLU.qsiluF32(x))) differ++;
      for (const x of probe) if (!sameV(f(x), NNX._qsiluF32Own(x))) probeHits++;
      const r = bad((Q) => { Q.qsiluF32 = f; });
      const expect = differ > 0 ? 'E_UNSUPPORTED' : 'loaded';
      const ok = r.qswigluLoad === expect && r.reluLoad === 'loaded' && r.rswigluLoad === 'loaded';
      if (!ok) missed++;
      if (differ === 0) equivalentNames.push(name); else minProbeHits = Math.min(minProbeHits, probeHits);
      variants[name] = { refInputsDiffer: differ, probeInputsDiffer: probeHits, qswigluLoad: r.qswigluLoad, ok };
    }
    out.jsQsiluF32Variants = { referenceInputs: ref.length, probeInputs: probe.length, variants: Object.keys(variants).length, missed,
      equivalentNames, minProbeHitsOfDiffering: minProbeHits, byVariant: variants };
  }
  const jsBad = (r) => r.qswigluLoad === 'E_UNSUPPORTED' && r.reluLoad === 'loaded' && r.rswigluLoad === 'loaded' && r.selfTestFailures > 0;
  out.pass = ['gate_nobarrier_fast', 'gate_nobarrier_fast_port', 'break11'].every((v) => out[v].selftest > 0 && out[v].qsiluGroup) &&
    ['gate_nobarrier_off', 'neon', 'port'].every((v) => out[v].selftest === 0) &&
    jsBad(out.jsQsiluF32Rounded) && jsBad(out.jsQsiluF32Missing) && jsBad(out.jsQsiluAChanged) &&
    out.jsQsiluF32Variants.missed === 0 && out.jsQsiluF32Variants.variants === 15 &&
    JSON.stringify(out.jsQsiluF32Variants.equivalentNames) === JSON.stringify(['canonical (control)', 'rounding x left out']);
  res.negativeControls = out;
  console.log('negativeControls', JSON.stringify(Object.assign({}, out, { jsQsiluF32Variants: Object.assign({}, out.jsQsiluF32Variants, { byVariant: undefined }) })));
}

// ------------------------------------------------------------------ d. the default: one source; files without ffn.kind
async function partD(res, items) {
  const out = {};
  const schema = JSON.parse(fs.readFileSync(path.join(ROOT, 'spec/schema.json'), 'utf8'));
  const kf = (S0) => S0.tfm.fields.find((f) => f.key === 'ffn').fields.find((f) => f.key === 'kind');
  out.schemaDefault = kf(schema).default;
  out.schemaEnum = kf(schema).enum;
  out.jsEmbeddedDefault = kf(NNX.SCHEMA).default;
  out.jsDefaultConst = NNX.DEFAULT_FFN_KIND;
  out.jsEmbeddedUpToDate = cp.spawnSync(process.execPath, [path.join(ROOT, '../infer/tools/embed-schema.js'), '--check']).status === 0;
  out.cHeaderUpToDate = cp.spawnSync(process.execPath, [path.join(ROOT, '../infer/tools/embed-schema-c.js'), '--check']).status === 0;
  out.cCompiled = Object.fromEntries(['neon', 'port'].map((v) => [v, JSON.parse(cp.execFileSync(drv(v), ['schemadefault'], { encoding: 'utf8' }))]));
  out.schemaSha256 = sha(path.join(ROOT, 'spec/schema.json'));
  out.genRandomKinds = G.FFN_KINDS;
  // JS buildModel of a config without ffn.kind writes it out
  {
    const c = { format: 'nnx-tfm', version: 1, kind: 'tfm', d: 4, layers: 1, attention: { heads: 2 }, ffn: { hidden: 3 }, inputs: { ctx: 2 },
      projections: [{ name: 'p', in: 2 }], tokens: { ctx: [{ name: 't', parts: [{ proj: 'p', cols: [[0, 2]] }] }] }, outputs: { ctx: { n: 1 } } };
    const lay = NNX.layoutOf(Object.assign({}, c, { weights: { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] } }));
    const b = NNX.buildModel(c, G.weights(new G.Rng(5), lay));
    out.jsBuildModelWrites = JSON.parse(b.json).ffn;
  }
  // files without ffn.kind: the N-C1F-sized qswiglu models and three random ones (with candidates / context head)
  const qi = items.filter((it) => it.kind === 'tfm' && it.ffn === 'qswiglu');
  const pick = qi.filter((it) => it.d === 64).concat(qi.filter((it) => it.d !== 64 && it.hasCand).slice(0, 2), qi.filter((it) => !it.hasCand).slice(0, 1));
  const vars = [];
  for (const it of pick) for (const v of noKindVariants(it)) vars.push(v);
  out.files = { models: pick.length, variants: vars.length, noFfn: vars.filter((v) => v.variant === 'noFfn').length };
  // JS and C (NEON, portable): segment files (outputs, K / V, u, traces in the trace run) equal to those of the explicit file
  const rj = await runAll(vars, 'jsv', path.join(__dirname, '../../infer/tests/lib/run-js-seg.js'));
  const cmpTo = (who, base) => {
    const t = { values: 0, diff: 0, structure: 0, errors: 0, modelIdDiff: 0 };
    for (const v of vars) {
      const it = items.find((x) => x.model === v.of);
      const ma = metaOf(v, who), mb = metaOf(it, base);
      if (ma.error || mb.error) { t.errors++; continue; }
      if (ma.modelId !== mb.modelId) t.modelIdDiff++;
      const c = S.compare(S.readSegs(segOf(v, who)), S.readSegs(segOf(it, base)));
      t.values += c.values; t.diff += c.diff + c.traceDiff; t.structure += c.structure;
    }
    return t;
  };
  out.js = Object.assign(cmpTo('jsv', 'js'), { exit: rj.map((x) => x.code), kinds: [...new Set(vars.map((v) => NNX.loadFile(v.model).config.ffn.kind))] });
  out.c = {};
  for (const w of ['neon', 'port']) {
    const jf = path.join(TMP, `job-nokind-${w}.json`);
    fs.writeFileSync(jf, JSON.stringify({ items: vars.map((v) => Object.assign({}, v, { out: segOf(v, 'c' + w) })) }));
    const p = cp.spawnSync(drv(w), ['run', jf]);
    out.c[w] = Object.assign(cmpTo('c' + w, 'js'), { exit: p.status });
  }
  // the Node addon: info.ffn.kind and the outputs (context head, u, candidate batch) of each variant == those of the explicit file
  {
    const NN = require('../../infer/node');
    const t = { models: 0, values: 0, diff: 0, kinds: new Set(), modelIdDiff: 0, errors: 0 };
    for (const v of vars) {
      try {
        const it = items.find((x) => x.model === v.of);
        const ma = NN.loadFile(v.model), mb = NN.loadFile(it.model);
        t.kinds.add(ma.info.ffn.kind);
        if (ma.info.modelId !== mb.info.modelId) t.modelIdDiff++;
        const X = readF32(it.in);
        let p = 0;
        for (let c = 0; c < Math.min(4, it.contexts); c++) {
          const ca = ma.context(X.subarray(p, p + ma.ctxDim)), cb = mb.context(X.subarray(p, p + mb.ctxDim));
          p += ma.ctxDim;
          const pairs = [[ca.out, cb.out], [ca.u, cb.u]];
          const K = it.k[c] || 0;
          if (K && ma.hasCand) { pairs.push([ma.candBatch(ca, X, K, { offset: p }), mb.candBatch(cb, X, K, { offset: p })]); p += K * ma.candDim; }
          for (const [a, b] of pairs) if (a) { t.values += a.length; for (let i = 0; i < a.length; i++) if (!sameF(a[i], b[i])) t.diff++; }
        }
        t.models++;
      } catch (e) { t.errors++; t.error = PT.scrub(String(e.message || e)).slice(0, 200); }
    }
    out.addon = Object.assign(t, { kinds: [...t.kinds] });
  }
  // Python: write_model, read_model, TfmModel (float32 and the float64 emulation) on the same pairs
  {
    const lf = path.join(TMP, 'default-list.json');
    const pairs = vars.map((v) => { const it = items.find((x) => x.model === v.of); return { a: it.model, b: v.model, in: it.in, contexts: Math.min(3, it.contexts), k: it.k[0] || 0 }; });
    fs.writeFileSync(lf, JSON.stringify({ pairs, dir: TMP }));
    const p = cp.spawnSync('nice', ['-n', '10', PY, '-B', path.join(__dirname, 'lib/t11_torch.py'), 'default', lf], { encoding: 'utf8' });
    out.python = p.status === 0 ? JSON.parse(p.stdout.trim().split('\n').pop()) : { error: PT.scrub(p.stderr).slice(-600) };
  }
  const Q = 'qswiglu';
  const zero = (t) => t && t.diff === 0 && t.structure === 0 && t.errors === 0 && t.modelIdDiff === 0 && t.values > 0;
  out.singleSource = out.schemaDefault === Q && out.jsEmbeddedDefault === Q && out.jsDefaultConst === Q && out.jsEmbeddedUpToDate && out.cHeaderUpToDate &&
    Object.values(out.cCompiled).every((x) => x.ffnKind === Q && x.schemaSha256 === out.schemaSha256) && !!out.python.pass &&
    out.python.specDefault === Q && out.python.packageDefault === Q && JSON.stringify(out.python.ffnKinds) === JSON.stringify(out.schemaEnum) &&
    JSON.stringify(out.genRandomKinds) === JSON.stringify(out.schemaEnum) && out.jsBuildModelWrites && out.jsBuildModelWrites.kind === Q &&
    out.python.writeModel_noKind.ffn.kind === Q;
  out.noKindFiles = out.files.models >= 4 && out.files.noFfn >= 1 && zero(out.js) && JSON.stringify(out.js.kinds) === JSON.stringify([Q]) && out.js.exit.every((e) => e === 0) &&
    Object.values(out.c).every((t) => zero(t) && t.exit === 0) && out.addon.errors === 0 && out.addon.diff === 0 && out.addon.values > 0 && out.addon.modelIdDiff === 0 &&
    JSON.stringify(out.addon.kinds) === JSON.stringify([Q]) && !!out.python.pass;
  out.pass = out.singleSource && out.noKindFiles;
  res.defaultKind = out;
  console.log('defaultKind', JSON.stringify(out));
}

(async function main() {
  const t0 = Date.now();
  fs.rmSync(TMP, { recursive: true, force: true });
  fs.mkdirSync(TMP, { recursive: true });
  const res = { version: NNX.VERSION };
  partA(res);
  const items = await partB(res);
  partC(res);
  await partD(res, items);
  res.seconds = Math.round((Date.now() - t0) / 1000);
  // nested part skips, dotted (the parts' own pass values count only what ran)
  res.skippedParts = ['gate.torch.rt02Gate', 'gate.torch.info.rt02'].filter((k) => PT.isPartSkipped(k.split('.').reduce((o, p) => o && o[p], res)));
  res.pass = res.gate.pass && res.beforeAfter.pass && res.negativeControls.pass && res.defaultKind.pass;
  if (res.pass) fs.rmSync(TMP, { recursive: true, force: true });
  PT.writeJson(path.join(__dirname, 'out', 't11_qswiglu.json'), res);
  console.log(JSON.stringify({ pass: res.pass, seconds: res.seconds }));
  process.exitCode = res.pass ? 0 : 1;
})().catch((e) => { console.error(e); process.exitCode = 1; });
