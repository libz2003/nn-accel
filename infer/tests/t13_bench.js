// T13 bench (DESIGN.md §8 T13): speed of the dh = 8 two-row attention kernel. Report only, not in run_all.sh (needs a 1.2.0 tree
// and quiet CPU). Same method as T8's C part (tests/t8c_bench.js): single thread, through the Node addons, on the real positions of
// common/wizard/positions.js; in every round the implementations take turns (rotated start), ratios are geometric means over rounds of the
// per-round ratios (with min..max), times are medians (with min..max); os.loadavg() before every round.
//   a. N-C1F and bid4-kv-L3: C 1.2.0 (the addon of the 1.2.0 tree: one row at a time), C now (two rows for dh = 8), runs/native-fwd
//      (its build/native_fwd.node, read-only; the same nets packed from src/ai.js's net objects): contexts, candidate batches,
//      single candidates (out given on every side since 2026-11-05: before, the tfm side allocated its output array per call,
//      ~0.3–0.4 µs). new / old and new / native-fwd (the "1.05–1.11" comparison of common/README.md). Also T8's parrot MLP
//      [462, 512, 512, 21] on 600 real rows, one row per call (C now has the branchless nonzero scan of the bench stage).
//   b. random structures (d 32 / 64, L 2, C 8 / 32, dh 8 / 16 / 32, qswiglu): C now vs C 1.2.0 (dh != 8 checks that the +0
//      barriers of the review fix cost nothing on the one-row path).
// Needs a complete 1.2.0 tree as described in tests/t12_bench.js (the public repository has no history before 1.7.0; its build/ from its node/build.sh), and
// this tree's build/ (bash node/build.sh).
// Needs the Wizard project (src/, runs/native-fwd, T4's cache): without WIZARD_ROOT it prints the skip line and exits 77 (skip record in --out).
// Usage: node tests/t13_bench.js --old OLD_TFM_DIR [--rounds 9] [--only a|b] [--out tmp/t13-bench/t13_bench.json]
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const PT = require('../../common/tests/lib/portable.js');
const ROOT = path.resolve(__dirname, '..');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const OUT = path.resolve(arg('--out', path.join(ROOT, 'tmp/t13-bench/t13_bench.json')));
const NF_REL = 'runs/native-fwd/build/native_fwd.node';
if (!PT.wizardRoot()) {
  PT.skipTest('t13_bench', PT.REASONS.wizard, ['$WIZARD_ROOT/src/ai.js', '$WIZARD_ROOT/src/engine.js', `$WIZARD_ROOT/${NF_REL}`,
    '$WIZARD_ROOT/runs/v5-tfm-full/nextjs/nets', `${PT.T4_NETS} (made by T4 from $WIZARD_ROOT)`], OUT);
}
if (!arg('--old')) { console.error('usage: node tests/t13_bench.js --old OLD_TFM_DIR [--rounds 9] [--only a|b] [--out file]'); process.exit(2); }
const OLD = path.resolve(arg('--old'));
const ROUNDS = Number(arg('--rounds', 9)), ONLY = arg('--only', '');

const NNX = require('../js/tfm.js');
const NN = require('../node');
const OLDNN = require(path.join(OLD, 'node'));
const G = require('../../common/tools/gen-random.js');
const POS = require('../../common/wizard/positions.js');
const { loadAI } = require('../../common/wizard/ai-ref.js');
const NETS = PT.t4Nets();
const NF = require(PT.need(NF_REL));

const now = () => Number(process.hrtime.bigint()) / 1e3;
const med = (a) => { const s = a.slice().sort((p, q) => p - q), n = s.length; return n % 2 ? s[(n - 1) >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2; };
const gm = (a) => Math.exp(a.reduce((s, v) => s + Math.log(v), 0) / a.length);
const summ = (a) => ({ med: +med(a).toPrecision(4), min: +Math.min(...a).toPrecision(4), max: +Math.max(...a).toPrecision(4) });
const ratio = (a) => ({ gm: +gm(a).toFixed(3), min: +Math.min(...a).toFixed(3), max: +Math.max(...a).toFixed(3) });
const load = () => os.loadavg().map((v) => +v.toFixed(2));
const res = { started: new Date().toISOString(), machine: `${os.cpus()[0].model}, ${os.cpus().length} cores, ${os.platform()} ${os.release()}`, node: process.version,
  old: OLD, oldAddon: OLDNN.info, addon: NN.info, nativeFwd: `$WIZARD_ROOT/${NF_REL}`, rounds: ROUNDS, loads: [] };

const W = PT.wizardRoot();
const T = loadAI(W).WizardAI(require(PT.need('src/engine.js'))(), {}).__t;
const P = POS.get({});
const spec = (f) => { const s = require(PT.need(f)); return typeof s === 'function' ? s() : s; };
const ensure = (name) => { const f = path.join(NETS, name + '.json'); if (!fs.existsSync(f)) throw new Error(`${f} missing: run common/tests/t4_wizard.js first`); return f; };

// as tests/t8c_bench.js kvWork, with the 1.2.0 addon as a further implementation
function kvWork(nnxFile, srcFile, decisions) {
  const js = NNX.loadFile(nnxFile), nat = NN.loadFile(nnxFile), old = OLDNN.loadFile(nnxFile);
  const app = js.config.app.wizard;
  const net = T.loadNet(spec(srcFile), app.slot === 'bid' ? 153 : [462, 473, 773], srcFile);
  const candA = net.seg[net.T - 1].a, candB = net.seg[net.T - 1].b, n = candB - candA, fzn = net.fz ? net.fz.n : 0;
  const work = decisions.map((d) => {
    const Fs = net.fz ? d.xs.map((x) => T.tfmF(net, x)) : null;
    const K = d.xs.length;
    const X = new Float32Array(K * js.candDim);
    d.xs.forEach((x, i) => {
      let o = i * js.candDim;
      for (const p of app.candPack) { if (p.from === 'x') { X.set(x.subarray(p.cols[0], p.cols[1]), o); o += p.cols[1] - p.cols[0]; } else { X.set(Fs[i], o); o += p.n; } }
    });
    const Xn = new Float32Array(K * n), Fn = fzn ? new Float32Array(K * fzn) : null;
    d.xs.forEach((x, i) => { Xn.set(x.subarray(candA, candB), i * n); if (Fn) Fn.set(Fs[i].subarray(0, fzn), i * fzn); });
    return { ctx: d.ctx, K, X, Xn, Fn, Y: new Float32Array(K * js.nCand), Yn: new Float32Array(K * net.nout), y1: new Float32Array(js.nCand) };
  });
  const desc = { d: net.d, heads: net.heads, ff: net.ff, eps: net.eps, T: net.T, L: net.blocks.length, nout: net.nout, ctxmean: net.readout === 'ctxmean' ? 1 : 0, fzn,
    segs: net.seg.map((s) => (s.r ? { r: s.r, n: s.n, W: s.W, bias: s.bias } : { a: s.a, b: s.b, n: s.b - s.a, W: s.W, bias: s.bias })),
    type_: net.type_, blocks: net.blocks, lnfg: net.lnfg, lnfb: net.lnfb, outW: net.outW, outb: net.outb, fzW: net.fzW };
  const h = NF.packTfm(desc);
  const nf = { h, cache: new Float64Array(NF.cacheSize(h)), y1: new Float32Array(net.nout), fzn, n };
  // the three give the same outputs (T4b checks C = native-fwd; here only a sanity check on the first decision)
  const w0 = work[0];
  const c0 = nat.context(w0.ctx), c1 = old.context(w0.ctx);
  const ya = nat.candBatch(c0, w0.X, w0.K).slice(), yb = old.candBatch(c1, w0.X, w0.K).slice();
  for (let i = 0; i < ya.length; i++) if (!Object.is(ya[i], yb[i])) throw new Error('old and new addon differ');
  return { nat, old, nf, work };
}
function timeKv(kind, k) {
  let tc = 0, tk = 0, t1 = 0, nc = 0, nk = 0, n1 = 0, sink = 0, c = null;
  for (const w of k.work) {
    if (kind === 'nf') {
      const f = k.nf;
      let t = now(); NF.tfmCtx(f.h, w.ctx, f.cache); tc += now() - t; nc++;
      t = now(); NF.tfmCandBatch(f.h, f.cache, w.Xn, w.K, w.Fn, w.Yn); tk += now() - t; nk += w.K; sink += w.Yn[0];
      t = now(); NF.tfmCandBatch(f.h, f.cache, w.Xn.subarray(0, f.n), 1, w.Fn ? w.Fn.subarray(0, f.fzn) : null, f.y1); t1 += now() - t; n1++;
      continue;
    }
    const m = kind === 'new' ? k.nat : k.old;
    let t = now(); c = m.context(w.ctx, c); tc += now() - t; nc++;
    t = now(); m.candBatch(c, w.X, w.K, { out: w.Y }); tk += now() - t; nk += w.K; sink += w.Y[0];
    t = now(); m.cand(c, w.X.subarray(0, m.candDim), w.y1); t1 += now() - t; n1++; // out given, as native-fwd's f.y1 (2026-11-05 review M3)
  }
  return { ctx: tc / nc, cand: tk / nk, single: t1 / n1, sink };
}

function partA() {
  const per = new Map();
  const plays = P.plays.filter((p) => { const c = per.get(p.n) || 0; if (c >= 60) return false; per.set(p.n, c + 1); return true; }).map((p) => ({ ctx: p.ctxF, xs: p.xs }));
  const bids = P.bids.slice(0, 240).map((b) => ({ ctx: b.xs[0], xs: b.xs }));
  const kvs = [['N-C1F', kvWork(ensure('runs__v5-tfm-full__nextjs__nets__N-C1F'), 'runs/v5-tfm-full/nextjs/nets/N-C1F.js', plays)],
    ['bid4-kv-L3', kvWork(ensure('runs__v5-tfm-full__nextjs__nets__bid4-kv-L3'), 'runs/v5-tfm-full/nextjs/nets/bid4-kv-L3.js', bids)]];
  const kinds = ['old', 'new', 'nf'];
  res.a = {};
  for (const [name, k] of kvs) {
    for (let w = 0; w < 2; w++) for (const kd of kinds) timeKv(kd, k); // warm-up
    const R = Object.fromEntries(kinds.map((kd) => [kd, []]));
    for (let r = 0; r < ROUNDS; r++) {
      res.loads.push({ part: 'a ' + name, round: r, load: load() });
      for (let q = 0; q < kinds.length; q++) { const kd = kinds[(q + r) % kinds.length]; R[kd][r] = timeKv(kd, k); }
    }
    const o = { decisions: k.work.length, candidates: k.work.reduce((a, w) => a + w.K, 0), us: {}, newOverOld: {}, newOverNativeFwd: {}, oldOverNativeFwd: {} };
    for (const f of ['ctx', 'cand', 'single']) {
      o.us[f] = Object.fromEntries(kinds.map((kd) => [kd, summ(R[kd].map((x) => x[f]))]));
      o.newOverOld[f] = ratio(R.new.map((x, i) => x[f] / R.old[i][f]));
      o.newOverNativeFwd[f] = ratio(R.new.map((x, i) => x[f] / R.nf[i][f]));
      o.oldOverNativeFwd[f] = ratio(R.old.map((x, i) => x[f] / R.nf[i][f]));
    }
    res.a[name] = o;
    console.log(name, JSON.stringify(o));
  }
  { // the parrot MLP [462, 512, 512, 21] (T8's MLP row): C 1.2.0, C now (branchless nonzero scan), native-fwd, one row per call
    const f = ensure('nets__clone-sim-play');
    const nat = NN.loadFile(f), old = OLDNN.loadFile(f);
    const net = T.loadNet(spec('nets/clone-sim-play.js'), [462, 473, 773], 'nets/clone-sim-play.js');
    const xs = plays.flatMap((p) => p.xs).slice(0, 600).map((x) => x.subarray(0, nat.nIn));
    const y = new Float32Array(nat.nOut), yn = new Float32Array(nat.nOut);
    const h = NF.packMlp(net.map((l) => ({ nin: l.nin, nout: l.nout, W: l.W, b: l.b })));
    let sink = 0;
    const run = { old: () => { for (const x of xs) sink += old.forward(x, y)[0]; }, new: () => { for (const x of xs) sink += nat.forward(x, y)[0]; },
      nf: () => { for (const x of xs) { NF.mlpFwd(h, x, yn); sink += yn[0]; } } };
    const R = { old: [], new: [], nf: [] };
    for (let w = 0; w < 2; w++) for (const kd of kinds) run[kd]();
    for (let r = 0; r < ROUNDS; r++) {
      res.loads.push({ part: 'a parrot', round: r, load: load() });
      for (let q = 0; q < kinds.length; q++) { const kd = kinds[(q + r) % kinds.length]; const t = now(); run[kd](); R[kd][r] = (now() - t) / xs.length; }
    }
    res.a.parrot = { rows: xs.length, us: Object.fromEntries(kinds.map((kd) => [kd, summ(R[kd])])), newOverOld: ratio(R.new.map((v, i) => v / R.old[i])),
      newOverNativeFwd: ratio(R.new.map((v, i) => v / R.nf[i])), oldOverNativeFwd: ratio(R.old.map((v, i) => v / R.nf[i])), sink: sink === sink };
    console.log('parrot', JSON.stringify(res.a.parrot));
  }
}

function partB() {
  const r = new G.Rng(88);
  const placeholder = { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] };
  const cases = [];
  for (const d of [32, 64]) for (const C of [8, 32]) for (const dh of [8, 16, 32]) {
    const H = d / dh;
    const cfg = { format: 'nnx-tfm', version: 1, kind: 'tfm', d, layers: 2, attention: { heads: H, headDim: dh }, ffn: { kind: 'qswiglu' }, inputs: { ctx: 16 * C, cand: 24 },
      projections: [{ name: 'p', in: 16 }, { name: 'c', in: 24 }],
      tokens: { ctx: Array.from({ length: C }, (_, t) => ({ name: 't' + t, parts: [{ proj: 'p', cols: [[16 * t, 16 * t + 16]] }] })), cand: { name: 'k', parts: [{ proj: 'c', cols: [[0, 24]] }] } },
      outputs: { cand: { n: 32, pooled: true } } };
    const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
    const b = NNX.buildModel(cfg, G.weights(r, lay), { file: 'x.bin' });
    const x = G.inputs(r, 16 * C, 'wizard'), X = G.inputs(r, 8 * 24, 'wizard');
    cases.push({ d, C, dh, H, m: { new: NN.load(b.json, b.bin), old: OLDNN.load(b.json, b.bin) }, x, X, t: { new: [], old: [] } });
  }
  const tm = (c, v, reps) => { const m = c.m[v]; let h = null; let t = now(); for (let i = 0; i < reps; i++) h = m.context(c.x, h); const tc = (now() - t) / reps; t = now(); for (let i = 0; i < reps; i++) m.candBatch(h, c.X, 8); return [tc, (now() - t) / reps / 8]; };
  for (const c of cases) { tm(c, 'new', 20); tm(c, 'old', 20); }
  for (let round = 0; round < ROUNDS; round++) {
    res.loads.push({ part: 'b', round, load: load() });
    cases.forEach((c, ci) => { for (let q = 0; q < 2; q++) { const v = ['new', 'old'][(q + round + ci) % 2]; c.t[v].push(tm(c, v, 200)); } });
  }
  res.b = cases.map((c) => ({ d: c.d, C: c.C, dh: c.dh, H: c.H, usCtxOld: summ(c.t.old.map((v) => v[0])), usCtxNew: summ(c.t.new.map((v) => v[0])),
    usCandOld: summ(c.t.old.map((v) => v[1])), usCandNew: summ(c.t.new.map((v) => v[1])),
    ctxNewOverOld: ratio(c.t.new.map((v, i) => v[0] / c.t.old[i][0])), candNewOverOld: ratio(c.t.new.map((v, i) => v[1] / c.t.old[i][1])) }));
  for (const o of res.b) console.log(JSON.stringify(o));
}

if (ONLY !== 'b') partA();
if (ONLY !== 'a') partB();
res.finished = new Date().toISOString();
PT.writeJson(OUT, res);
console.log('wrote', OUT);
