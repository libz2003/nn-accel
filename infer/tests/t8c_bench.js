// T8, C part (DESIGN.md §8): speed of the C library through the Node addon (build/nnx_tfm.node), single thread, µs per call, on
// the real positions of common/wizard/positions.js. The three implementations take turns in every round (>= 5 rounds; the machine has
// other jobs running), ratios are geometric means over rounds, times are medians.
//   C-new vs JS-new (js/tfm.js): N-C1F and bid4-kv-L3 contexts (gate >= 8x), candidates in batches (per candidate, gate >= 4x);
//   the parrot MLP clone-sim-play [462, 512, 512, 21] (gate >= 10x).
//   C-new vs runs/native-fwd (its build/native_fwd.node, read-only; the same nets packed from src/ai.js's net objects):
//   time ratio C-new / native-fwd (gate <= 1.25), contexts, candidate batches, single candidates, MLP.
//   speed table of random structures (d 32 / 64 / 128, L 2 / 4, C 8 / 32, dh 8 / 16 / 32, relu / rswiglu): report only.
// Needs the Wizard project: without WIZARD_ROOT the whole test is skipped (skip record, exit 77); with it every input is required,
// runs/native-fwd/build/native_fwd.node too.
// Usage: node tests/t8c_bench.js [rounds]  -> ../common/tests/out/t8c_bench.json
'use strict';
const fs = require('fs');
const path = require('path');
const PT = require('../../common/tests/lib/portable.js');
if (!PT.wizardRoot()) {
  PT.skipTest('t8c_bench', PT.REASONS.wizard, ['$WIZARD_ROOT/src/ai.js', '$WIZARD_ROOT/src/engine.js', '$WIZARD_ROOT/runs/native-fwd/build/native_fwd.node',
    '$WIZARD_ROOT/runs/v5-tfm-full/nextjs/nets', `${PT.T4_NETS} (made by T4 from $WIZARD_ROOT)`]);
}
const NNX = require('../js/tfm.js');
const NN = require('../node');
const G = require('../../common/tools/gen-random.js');
const POS = require('../../common/wizard/positions.js');
const { loadAI } = require('../../common/wizard/ai-ref.js');

const ROUNDS = Number(process.argv[2] || 7);
const NETS = PT.t4Nets();
const now = () => Number(process.hrtime.bigint()) / 1e3;
const gm = (a) => Math.exp(a.reduce((s, v) => s + Math.log(v), 0) / a.length);
const med = (a) => a.slice().sort((p, q) => p - q)[Math.floor(a.length / 2)];

const W = PT.wizardRoot();
const T = loadAI(W).WizardAI(require(PT.need('src/engine.js'))(), {}).__t;
const NF = require(PT.need('runs/native-fwd/build/native_fwd.node')); // required with WIZARD_ROOT
const P = POS.get({});
const spec = (f) => { const s = require(PT.need(f)); return typeof s === 'function' ? s() : s; };
const ensure = (name, src) => {
  const f = path.join(NETS, name + '.json');
  if (!fs.existsSync(f)) throw new Error(`${f} missing: run common/tests/t4_wizard.js first (it converts the nets)`);
  return f;
};

function kvWork(nnxFile, srcFile, decisions) {
  const js = NNX.loadFile(nnxFile), nat = NN.loadFile(nnxFile);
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
    return { ctx: d.ctx, K, X, Xn, Fn, Y: new Float32Array(K * js.nCand), Yn: new Float32Array(K * net.nout) };
  });
  let nf = null;
  if (NF) {
    const desc = { d: net.d, heads: net.heads, ff: net.ff, eps: net.eps, T: net.T, L: net.blocks.length, nout: net.nout, ctxmean: net.readout === 'ctxmean' ? 1 : 0, fzn,
      segs: net.seg.map((s) => (s.r ? { r: s.r, n: s.n, W: s.W, bias: s.bias } : { a: s.a, b: s.b, n: s.b - s.a, W: s.W, bias: s.bias })),
      type_: net.type_, blocks: net.blocks, lnfg: net.lnfg, lnfb: net.lnfb, outW: net.outW, outb: net.outb, fzW: net.fzW };
    const h = NF.packTfm(desc);
    nf = { h, cache: new Float64Array(NF.cacheSize(h)), y1: new Float32Array(net.nout), fzn, n };
  }
  return { js, nat, nf, work };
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
    const m = kind === 'js' ? k.js : k.nat;
    let t = now(); c = m.context(w.ctx, c); tc += now() - t; nc++;
    t = now(); m.candBatch(c, w.X, w.K, { out: w.Y }); tk += now() - t; nk += w.K; sink += w.Y[0];
    t = now(); m.cand(c, w.X.subarray(0, m.candDim)); t1 += now() - t; n1++;
  }
  return { ctx: tc / nc, cand: tk / nk, single: t1 / n1, sink };
}

const res = { rounds: ROUNDS, nativeFwd: '$WIZARD_ROOT/runs/native-fwd/build/native_fwd.node', addon: NN.info, kv: {}, mlp: {}, table: [] };
const per = new Map();
const plays = P.plays.filter((p) => { const c = per.get(p.n) || 0; if (c >= 60) return false; per.set(p.n, c + 1); return true; }).map((p) => ({ ctx: p.ctxF, xs: p.xs }));
const bids = P.bids.slice(0, 240).map((b) => ({ ctx: b.xs[0], xs: b.xs }));
const kvs = [['N-C1F', kvWork(ensure('runs__v5-tfm-full__nextjs__nets__N-C1F'), 'runs/v5-tfm-full/nextjs/nets/N-C1F.js', plays)],
  ['bid4-kv-L3', kvWork(ensure('runs__v5-tfm-full__nextjs__nets__bid4-kv-L3'), 'runs/v5-tfm-full/nextjs/nets/bid4-kv-L3.js', bids)]];
for (const [name, k] of kvs) {
  const kinds = NF ? ['js', 'c', 'nf'] : ['js', 'c'];
  for (const kd of kinds) timeKv(kd, k); // warm-up
  const R = Object.fromEntries(kinds.map((kd) => [kd, []]));
  for (let r = 0; r < ROUNDS; r++) for (const kd of kinds) R[kd].push(timeKv(kd, k));
  const ratio = (a, b, f) => gm(R[a].map((x, i) => x[f] / R[b][i][f]));
  const o = { usCtx: {}, usCandBatch: {}, usCandSingle: {} };
  for (const kd of kinds) { o.usCtx[kd] = med(R[kd].map((x) => x.ctx)); o.usCandBatch[kd] = med(R[kd].map((x) => x.cand)); o.usCandSingle[kd] = med(R[kd].map((x) => x.single)); }
  o.speedupCtxVsJs = ratio('js', 'c', 'ctx');
  o.speedupCandBatchVsJs = ratio('js', 'c', 'cand');
  o.speedupCandSingleVsJs = ratio('js', 'c', 'single');
  if (NF) { o.ratioCtxVsNativeFwd = ratio('c', 'nf', 'ctx'); o.ratioCandBatchVsNativeFwd = ratio('c', 'nf', 'cand'); o.ratioCandSingleVsNativeFwd = ratio('c', 'nf', 'single'); }
  o.decisions = k.work.length;
  o.candidates = k.work.reduce((a, w) => a + w.K, 0);
  res.kv[name] = o;
  console.log(name, JSON.stringify(o));
}
// parrot MLP
{
  const f = ensure('nets__clone-sim-play');
  const js = NNX.loadFile(f), nat = NN.loadFile(f);
  const net = T.loadNet(spec('nets/clone-sim-play.js'), [462, 473, 773], 'nets/clone-sim-play.js');
  const xs = plays.flatMap((p) => p.xs).slice(0, 600).map((x) => x.subarray(0, js.nIn));
  const y = new Float32Array(js.nOut), yn = new Float32Array(js.nOut);
  const h = NF ? NF.packMlp(net.map((l) => ({ nin: l.nin, nout: l.nout, W: l.W, b: l.b }))) : null;
  const R = { js: [], c: [], nf: [] };
  let sink = 0;
  for (let r = 0; r <= ROUNDS; r++) {
    let t = now(); for (const x of xs) sink += js.forward(x, y)[0]; const a = (now() - t) / xs.length;
    t = now(); for (const x of xs) sink += nat.forward(x, y)[0]; const b = (now() - t) / xs.length;
    let c = 0;
    if (h) { t = now(); for (const x of xs) { NF.mlpFwd(h, x, yn); sink += yn[0]; } c = (now() - t) / xs.length; }
    if (r) { R.js.push(a); R.c.push(b); if (h) R.nf.push(c); }
  }
  res.mlp.parrot = { dims: [462, 512, 512, 21], usJs: med(R.js), usC: med(R.c), usNativeFwd: h ? med(R.nf) : null, speedupVsJs: gm(R.js.map((v, i) => v / R.c[i])),
    ratioVsNativeFwd: h ? gm(R.c.map((v, i) => v / R.nf[i])) : null, sink: sink === sink };
  console.log('parrot', JSON.stringify(res.mlp.parrot));
}
// speed table of random structures (C vs JS)
{
  const r = new G.Rng(88);
  const placeholder = { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] };
  for (const d of [32, 64, 128]) for (const L of [2, 4]) for (const C of [8, 32]) for (const dh of [8, 16, 32]) for (const ffn of ['relu', 'rswiglu']) {
    if (dh > d) continue;
    const H = Math.max(1, d / dh);
    const cfg = { format: 'nnx-tfm', version: 1, kind: 'tfm', d, layers: L, attention: { heads: H, headDim: dh }, ffn: { kind: ffn }, inputs: { ctx: 16 * C, cand: 24 },
      projections: [{ name: 'p', in: 16 }, { name: 'c', in: 24 }],
      tokens: { ctx: Array.from({ length: C }, (_, t) => ({ name: 't' + t, parts: [{ proj: 'p', cols: [[16 * t, 16 * t + 16]] }] })), cand: { name: 'k', parts: [{ proj: 'c', cols: [[0, 24]] }] } },
      outputs: { cand: { n: 32, pooled: true } } };
    const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
    const b = NNX.buildModel(cfg, G.weights(r, lay), { file: 'x.bin' });
    const js = NNX.load(b.json, b.bin), nat = NN.load(b.json, b.bin);
    const x = G.inputs(r, js.ctxDim, 'wizard'), X = G.inputs(r, 8 * 24, 'wizard');
    const tm = (m, reps) => { let c = null; let t = now(); for (let i = 0; i < reps; i++) c = m.context(x, c); const tc = (now() - t) / reps; t = now(); for (let i = 0; i < reps; i++) m.candBatch(c, X, 8); return [tc, (now() - t) / reps / 8]; };
    tm(nat, 3); tm(js, 2);
    const a = tm(js, 6), c = tm(nat, 40);
    res.table.push({ d, L, C, dh, H, ffn, usCtxJs: +a[0].toFixed(1), usCtxC: +c[0].toFixed(2), usCandJs: +a[1].toFixed(2), usCandC: +c[1].toFixed(3), ctxSpeedup: +(a[0] / c[0]).toFixed(1), candSpeedup: +(a[1] / c[1]).toFixed(1) });
  }
}
const k1 = res.kv['N-C1F'], k2 = res.kv['bid4-kv-L3'];
res.gates = {
  ctxVsJs8x: k1.speedupCtxVsJs >= 8 && k2.speedupCtxVsJs >= 8,
  candBatchVsJs4x: k1.speedupCandBatchVsJs >= 4 && k2.speedupCandBatchVsJs >= 4,
  mlpVsJs10x: res.mlp.parrot.speedupVsJs >= 10,
  vsNativeFwd125: [k1.ratioCtxVsNativeFwd, k1.ratioCandBatchVsNativeFwd, k2.ratioCtxVsNativeFwd, k2.ratioCandBatchVsNativeFwd, res.mlp.parrot.ratioVsNativeFwd].every((v) => v <= 1.25),
};
res.passGate = Object.values(res.gates).every((v) => v === true);
PT.writeJson(path.join(PT.OUT, 't8c_bench.json'), res);
console.log(JSON.stringify({ gates: res.gates, passGate: res.passGate }));
