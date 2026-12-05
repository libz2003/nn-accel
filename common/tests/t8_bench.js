// T8, JS part (DESIGN.md §8): speed of infer/js/tfm.js, single thread, µs per call.
//   A. JS-new vs src/ai.js as is (Math.exp), same nets and real positions: N-C1F and bid4-kv-L3 (context, candidate), an f16 MLP
//      (src/playnet.js). Gate: JS-new <= 1.10 x ai.js (reported; the machine has a training run on it, so treat it as indicative).
//   B. Costs inside infer/js/tfm.js, each against a copy of tfm.js with one thing changed: trace hooks removed (review F1: their cost when
//      the trace is off), crsqrt -> Math.sqrt, crexp -> Math.exp (both only for timing: the copies are not the spec).
// A and B alternate for >= 5 rounds; ratios are geometric means over rounds. Usage: node tests/t8_bench.js [rounds]
// Needs the Wizard project: without WIZARD_ROOT the whole bench is skipped (skip record, exit 77; common/tests/lib/portable.js).
'use strict';
const fs = require('fs');
const path = require('path');
const PT = require('./lib/portable.js');
const NNX = require('../../infer/js/tfm.js');
const POS = require('../wizard/positions.js');
const { loadAI, wizardRoot } = require('../wizard/ai-ref.js');
const ROOT = path.resolve(__dirname, '..');
const ROUNDS = Number(process.argv[2] || 7);
const now = () => Number(process.hrtime.bigint()) / 1e3;
const conv = [['runs/v5-tfm-full/nextjs/nets/N-C1F.js', 'N-C1F'], ['runs/v5-tfm-full/nextjs/nets/bid4-kv-L3.js', 'bid4-kv-L3'], ['src/playnet.js', 'playnet']];

if (!PT.wizardRoot()) {
  PT.skipTest('t8_bench', PT.REASONS.wizard, ['$WIZARD_ROOT/src/ai.js', '$WIZARD_ROOT/src/engine.js', '$WIZARD_ROOT/src/bidnet-rl.js',
    ...conv.map(([f]) => '$WIZARD_ROOT/' + f)]);
}
const W = wizardRoot();
const T = loadAI(W).WizardAI(require(PT.need('src/engine.js'))(), {}).__t;
const P = POS.get({});
const NETS = path.join(ROOT, 'tmp/t8');
fs.mkdirSync(NETS, { recursive: true });
const cp = require('child_process');
for (const [f, n] of conv) {
  const src = PT.need(f); // required with WIZARD_ROOT set, also when the converted copy in tmp/t8 exists
  if (fs.existsSync(path.join(NETS, n + '.json'))) continue;
  const r = cp.spawnSync(process.env.PY || 'python3', ['-B', '-c', `import sys; sys.path.insert(0, 'python'); from nnx_tfm import wizard as W; x = W.convert_files([sys.argv[1]], sys.argv[2], at='none', names=[sys.argv[3]], trust_js=True)[0]; sys.exit(0 if x['ok'] else 'not converted: ' + x['reason'])`, src, NETS, n], { cwd: path.join(ROOT, '..', 'train'), encoding: 'utf8' });
  if (r.status !== 0) throw new Error(r.stderr);
}

// a copy of tfm.js with replacements (requires resolved to absolute paths)
function variant(name, reps) {
  let src = fs.readFileSync(path.join(ROOT, '../infer/js/tfm.js'), 'utf8')
    .replace(/require\('\.\.\/exp\//g, `require('${path.join(ROOT, '..', 'infer', 'exp')}/`).replace(/require\('\.\.\/\.\.\/common\/rsilu\//g, `require('${path.join(ROOT, 'rsilu')}/`).replace(/require\('\.\.\/\.\.\/common\/rtanh\//g, `require('${path.join(ROOT, 'rtanh')}/`).replace("require('./sha256.js')", `require('${path.join(ROOT, '../infer/js/sha256.js')}')`);
  for (const [re, to] of reps) { const before = src; src = src.replace(re, to); if (src === before) throw new Error(`${name}: pattern ${re} not found`); }
  const f = path.join(ROOT, 'tmp', `tfm-bench-${name}.js`);
  fs.writeFileSync(f, src);
  return require(f);
}
const NOHOOK = variant('nohooks', [[/if \(TR !== null\) (\{[^{}]*\}|[^;\n]*;)/g, '']]);
const MSQRT = variant('mathsqrt', [[/const r = 1 \/ crsqrt\(v \/ d \+ eps\);/, 'const r = 1 / Math.sqrt(v / d + eps);']]);
const MEXP = variant('mathexp', [[/const p = crexp\(att\[j\] - M\);/g, 'const p = Math.exp(att[j] - M);']]);

function loadNx(lib, n) {
  const j = fs.readFileSync(path.join(NETS, n + '.json'));
  return lib.load(new Uint8Array(j), new Uint8Array(fs.readFileSync(path.join(NETS, n + '.bin'))));
}
function spec(f) { const s = require(path.join(W, f)); return typeof s === 'function' ? s() : s; }

// workloads: per net, contexts and candidates (ours: packed candidate stream; ai.js: full features + precomputed F)
function kvWork(n, file, decisions) {
  const ours = loadNx(NNX, n);
  const app = ours.config.app.wizard;
  const net = T.loadNet(spec(file), app.slot === 'bid' ? 153 : [462, 473, 773], file);
  const W2 = decisions.map((d) => {
    const Fs = net.fz ? d.xs.map((x) => T.tfmF(net, x)) : null;
    const xks = d.xs.map((x, i) => {
      const xk = new Float32Array(ours.candDim);
      let o = 0;
      for (const p of app.candPack) { if (p.from === 'x') { xk.set(x.subarray(p.cols[0], p.cols[1]), o); o += p.cols[1] - p.cols[0]; } else { xk.set(Fs[i], o); o += p.n; } }
      return xk;
    });
    return { ctx: d.ctx, xs: d.xs, Fs, xks };
  });
  return { n, net, ours, work: W2 };
}
const per = new Map();
const plays = P.plays.filter((p) => { const c = per.get(p.n) || 0; if (c >= 60) return false; per.set(p.n, c + 1); return true; }).map((p) => ({ ctx: p.ctxF, xs: p.xs }));
const bids = P.bids.slice(0, 240).map((b) => ({ ctx: b.xs[0], xs: b.xs }));
const kv = [kvWork('N-C1F', 'runs/v5-tfm-full/nextjs/nets/N-C1F.js', plays), kvWork('bid4-kv-L3', 'runs/v5-tfm-full/nextjs/nets/bid4-kv-L3.js', bids)];

function timeAi(k) {
  let tc = 0, tk = 0, nc = 0, nk = 0, sink = 0;
  for (const w of k.work) {
    let t = now();
    const c = T.tfmKVContext(k.net, w.ctx);
    tc += now() - t; nc++;
    t = now();
    for (let i = 0; i < w.xs.length; i++) sink += (k.net.fz ? T.tfmKVCand(k.net, c, w.xs[i], w.Fs[i]) : T.tfmKVCand(k.net, c, w.xs[i]))[0];
    tk += now() - t; nk += w.xs.length;
  }
  return { ctx: tc / nc, cand: tk / nk, sink };
}
function timeNx(m, k) {
  let tc = 0, tk = 0, nc = 0, nk = 0, sink = 0;
  for (const w of k.work) {
    let t = now();
    const c = m.context(w.ctx);
    tc += now() - t; nc++;
    t = now();
    for (const xk of w.xks) sink += m.cand(c, xk)[0];
    tk += now() - t; nk += w.xks.length;
  }
  return { ctx: tc / nc, cand: tk / nk, sink };
}
const gm = (a) => Math.exp(a.reduce((s, v) => s + Math.log(v), 0) / a.length);
const res = { rounds: ROUNDS, A: {}, B: {} };
for (const k of kv) {
  const libs = { new: NNX, nohooks: NOHOOK, mathsqrt: MSQRT, mathexp: MEXP };
  const ms = Object.fromEntries(Object.entries(libs).map(([nm, lib]) => [nm, loadNx(lib, k.n)]));
  timeAi(k); for (const nm in ms) timeNx(ms[nm], k); // warm-up
  const R = { ai: [], new: [], nohooks: [], mathsqrt: [], mathexp: [] };
  for (let r = 0; r < ROUNDS; r++) {
    R.ai.push(timeAi(k));
    for (const nm of ['new', 'nohooks', 'mathsqrt', 'mathexp']) R[nm].push(timeNx(ms[nm], k));
  }
  const ratio = (a, b, f) => gm(R[a].map((x, i) => x[f] / R[b][i][f]));
  const med = (a, f) => R[a].map((x) => x[f]).sort((p, q) => p - q)[Math.floor(ROUNDS / 2)];
  res.A[k.n] = { usCtxAi: med('ai', 'ctx'), usCtxNew: med('new', 'ctx'), usCandAi: med('ai', 'cand'), usCandNew: med('new', 'cand'),
    ratioCtx: ratio('new', 'ai', 'ctx'), ratioCand: ratio('new', 'ai', 'cand') };
  res.B[k.n] = { hooksCostCtx: ratio('new', 'nohooks', 'ctx'), hooksCostCand: ratio('new', 'nohooks', 'cand'),
    crsqrtCostCtx: ratio('new', 'mathsqrt', 'ctx'), crsqrtCostCand: ratio('new', 'mathsqrt', 'cand'),
    crexpCostCtx: ratio('new', 'mathexp', 'ctx'), crexpCostCand: ratio('new', 'mathexp', 'cand') };
}
// MLP
{
  const ours = loadNx(NNX, 'playnet');
  const net = T.loadNet(spec('src/playnet.js'), [462, 473, 773], 'playnet');
  const xs = plays.flatMap((p) => p.xs).slice(0, 600);
  const R = { ai: [], new: [] };
  let sink = 0;
  for (let r = 0; r <= ROUNDS; r++) {
    let t = now(); for (const x of xs) sink += T.netForward(net, x)[0]; const a = (now() - t) / xs.length;
    t = now(); for (const x of xs) sink += ours.forward(x)[0]; const b = (now() - t) / xs.length;
    if (r) { R.ai.push(a); R.new.push(b); }
  }
  res.A.playnetMLP = { usAi: R.ai.sort((p, q) => p - q)[ROUNDS >> 1], usNew: R.new.sort((p, q) => p - q)[ROUNDS >> 1], ratio: gm(R.new.map((v, i) => v / R.ai[i])), sink: sink > -1 };
}
res.gate = 1.10;
res.passGate = Object.values(res.A).every((a) => ['ratioCtx', 'ratioCand', 'ratio'].every((k) => a[k] === undefined || a[k] <= res.gate));
PT.writeJson(path.join(__dirname, 'out', 't8_bench.json'), res);
console.log(JSON.stringify(res, null, 1));
