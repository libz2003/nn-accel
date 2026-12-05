// The random models and inputs of T2 (DESIGN.md §8 T2), shared by tests/t2_c_vs_js.js, common/tests/t10_gate.js (which compares the
// outputs with those of 1.0.0) and common/tests/t11_qswiglu.js (with those of 1.1.0). makeModels(dir, { t3, qswiglu }) writes
// dir/m/m<i>.json, .bin, .in.f32 (dir is emptied first) and returns the job items: 300 random transformers (G.configs(41, 300)),
// 40 MLPs, 50 MLP rows = [] copies, 30 stress models; with t3: also the 120 structures of T3 (G.configs(3, 120), T3's defaults;
// weights and inputs drawn here), group 't3'; with qswiglu (1.2.0): last, group 'qswiglu': 120 random qswiglu transformers
// (G.configs(44, 120, { ffnKinds: ['qswiglu'] })), 2 of the N-C1F size (d 64, 8 heads of 8, 22 context tokens, 74 candidate
// inputs, 126 pooled outputs, hidden 85; 2 and 3 layers) and 12 stress models (big / -0 / zero weights; +-0, subnormal, huge
// inputs; d = 1); with qsilu (1.4.0): after those, group 'qsilu': 48 random MLPs with act qsilu (G.genMlp(.., { acts: ['qsilu'] })),
// 4 of Wizard sizes (462-512-512-126, 153-256-256-21, 773-64-5 without biases, 95-128-128-1) and 12 stress MLPs (big / -0 / zero
// weights; +-0, subnormal, huge inputs); with rmsnorm (1.5.0): after those, group 'rmsnorm': 80 random RMSNorm transformers
// (G.configs(.., { ffnKinds: G.FFN_KINDS, norms: ['rmsnorm'] }): bias on or off), 2 of the N-C1F size (qswiglu, hidden 85; 2
// layers bias off, 3 layers bias on), 12 stress models (bias alternating off / on; d = 1 every third) and the crafted model
// 'rms-negzero' (bias off; -0 in a token's norm input, so a bias-off norm that adds +0 shows); with tanh (1.6.0): after those,
// group 'tanh': 48 random MLPs with act tanh, 4 of Wizard sizes, 12 stress MLPs and the crafted 'tanh-wide' (tanhSpecs). The models before them (and their
// weights and inputs) are those of 1.1.0 (1.2.0 for the qswiglu group, 1.4.0 for the qsilu group, 1.5.0 for the rmsnorm group),
// whatever the options.
'use strict';
const fs = require('fs');
const path = require('path');
const NNX = require('../../js/tfm.js');
const G = require('../../../common/tools/gen-random.js');

const KS = [1, 2, 7, 8, 9, 16, 17];
const placeholder = { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] };

function makeModels(TMP, opts) {
  opts = opts || {};
  fs.rmSync(TMP, { recursive: true, force: true });
  fs.mkdirSync(path.join(TMP, 'm'), { recursive: true });
  const r = new G.Rng(20261104);
  const specs = [];
  for (const c of G.configs(41, 300, { mlpShare: 0 })) specs.push({ cfg: c, group: 'random' });
  const rm = new G.Rng(42);
  for (let i = 0; i < 40; i++) specs.push({ cfg: G.genMlp(rm, 1000 + i), group: 'mlp' });
  const rs = new G.Rng(43);
  const WST = ['big', 'negzero', 'zero', 'negzero', 'big', null];
  const IST = ['zero', 'subnormal', 'huge', 'wizard', 'zero', 'huge'];
  for (let i = 0; i < 30; i++) {
    let c = i < 20 ? G.genTfm(rs, 2000 + i) : G.genMlp(rs, 2000 + i);
    if (i < 20 && i % 3 === 0) { // d = 1: LayerNorm of one value (variance 0)
      c = Object.assign({}, c, { d: 1, attention: { heads: rs.int(1, 2), headDim: rs.pick([1, 2, 3]), bias: rs.chance(0.5) }, ffn: Object.assign({}, c.ffn, { kind: i % 2 ? 'relu' : c.ffn.kind }) });
      if (c.ffn.hidden === undefined && rs.chance(0.5)) c.ffn.hidden = rs.pick([1, 3]);
    }
    if (i < 20 && i % 4 === 1) c = Object.assign({}, c, { ffn: Object.assign({}, c.ffn, { kind: 'relu' }) });
    specs.push({ cfg: c, group: 'stress', wstress: WST[i % WST.length], istress: IST[(i + Math.floor(i / 6)) % IST.length] });
  }
  if (opts.t3) for (const c of G.configs(3, 120, { mlpShare: 0.12 })) specs.push({ cfg: c, group: 't3' }); // T3's structures (after T2's)
  if (opts.qswiglu) for (const sp of qswigluSpecs()) specs.push(sp); // 1.2.0 (last: the models above keep their weights and inputs)
  if (opts.qsilu) for (const sp of qsiluSpecs()) specs.push(sp); // 1.4.0 (after all others, the same reason)
  if (opts.rmsnorm) for (const sp of rmsSpecs()) specs.push(sp); // 1.5.0 (after all others, the same reason)
  if (opts.tanh) for (const sp of tanhSpecs()) specs.push(sp); // 1.6.0 (after all others, the same reason)
  const items = [];
  specs.forEach((s, i) => {
    const cfg = Object.assign({}, s.cfg, { name: 't2m' + i });
    const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
    const W = G.weights(r, lay, { stress: s.wstress || undefined });
    if (s.post) s.post(W); // 1.5.0: a crafted change of the drawn weights (rms-negzero)
    const b = NNX.buildModel(cfg, W, { file: `m${i}.bin` });
    const base = path.join(TMP, 'm', `m${i}`);
    fs.writeFileSync(base + '.json', b.json);
    fs.writeFileSync(base + '.bin', b.bin);
    const m = NNX.load(b.json, b.bin);
    const contexts = s.group === 'stress' ? 12 : s.group === 't3' ? 8 : 20;
    const xs = [], ks = [];
    for (let q = 0; q < contexts; q++) {
      const kind = s.istress ? (q % 3 === 2 ? 'wizard' : s.istress) : q % 2 ? 'gauss' : 'wizard';
      if (m.kind === 'mlp') { xs.push(G.inputs(r, m.nIn, kind)); continue; }
      xs.push(G.inputs(r, m.ctxDim, kind));
      const K = m.hasCand ? KS[(i + q) % KS.length] : 0;
      ks.push(K);
      if (K) xs.push(G.inputs(r, K * m.candDim, kind));
    }
    let tot = 0;
    for (const x of xs) tot += x.length;
    const X = new Float32Array(tot);
    let p = 0;
    for (const x of xs) { X.set(x, p); p += x.length; }
    fs.writeFileSync(base + '.in.f32', Buffer.from(X.buffer));
    const it = { model: base + '.json', in: base + '.in.f32', contexts, k: ks, single: 1, group: s.group, kind: m.kind };
    if (m.kind === 'mlp') {
      it.act = m.config.act;
      const nr = r.int(1, Math.min(m.nOut, 12));
      const rows = [];
      for (let k = 0; k < nr; k++) rows.push(r.int(0, m.nOut - 1));
      rows.push(rows[0]); // a duplicate
      it.rows = rows;
      // the same model and inputs with rows = [] (no output row; the hidden layers' trace is compared): a copy of the JSON under
      // another name, so that its outputs get their own files
      fs.writeFileSync(base + 'e.json', b.json);
      items.push(Object.assign({}, it, { model: base + 'e.json', rows: [], contexts: Math.min(contexts, 4), group: 'mlpRowsEmpty' }));
    } else {
      it.d = m.d; it.C = m.C; it.L = m.L; it.H = m.H; it.dh = m.dh; it.ffn = m.config.ffn.kind; it.hasCand = m.hasCand; it.pooled = m.pooled; it.nCtx = m.nCtx;
      it.norm = m.config.norm.kind; it.normBias = m.normBias; // 1.5.0
    }
    items.push(it);
  });
  return items;
}


// N-C1F-sized structure (the layout of tests/t10_bench.js): d 64, 8 heads of 8, 22 context tokens of 18 inputs (4 shared
// projections + 6), candidates of 74 inputs, 126 pooled outputs
function nc1f(kind, hidden, layers) {
  const ctx = [];
  for (let t = 0; t < 22; t++) ctx.push({ name: `t${t}`, parts: [{ proj: t < 16 ? `g${t >> 2}` : `p${t}`, cols: [[t * 18, t * 18 + 18]] }] });
  const projections = [0, 1, 2, 3].map((g) => ({ name: `g${g}`, in: 18, bias: true })).concat(Array.from({ length: 6 }, (_, k) => ({ name: `p${16 + k}`, in: 18, bias: true })));
  projections.push({ name: 'cand', in: 74, bias: true });
  return { format: 'nnx-tfm', version: 1, kind: 'tfm', name: `nc1f-${kind}`, d: 64, layers, attention: { heads: 8, headDim: 8 }, ffn: { kind, hidden },
    inputs: { ctx: 396, cand: 74 }, projections, tokens: { ctx, cand: { name: 'c', parts: [{ proj: 'cand', cols: [[0, 74]] }] } }, outputs: { cand: { n: 126, pooled: true } } };
}
function qswigluSpecs() {
  const out = [];
  for (const c of G.configs(44, 120, { mlpShare: 0, ffnKinds: ['qswiglu'] })) out.push({ cfg: c, group: 'qswiglu' });
  out.push({ cfg: nc1f('qswiglu', 85, 2), group: 'qswiglu' }, { cfg: nc1f('qswiglu', 85, 3), group: 'qswiglu' });
  const rs = new G.Rng(45);
  const WST = ['big', 'negzero', 'zero', 'negzero', 'big', null];
  const IST = ['zero', 'subnormal', 'huge', 'wizard', 'zero', 'huge'];
  for (let i = 0; i < 12; i++) {
    let c = G.genTfm(rs, 3000 + i, { ffnKinds: ['qswiglu'] });
    if (i % 4 === 0) c = Object.assign({}, c, { d: 1, attention: { heads: rs.int(1, 2), headDim: rs.pick([1, 2, 3]), bias: rs.chance(0.5) } }); // d = 1
    out.push({ cfg: c, group: 'qswiglu', wstress: WST[i % WST.length], istress: IST[(i + Math.floor(i / 6)) % IST.length] });
  }
  return out;
}

// 1.4.0: MLPs with the qsilu activation
function qsiluSpecs() {
  const out = [];
  const rm = new G.Rng(46);
  for (let i = 0; i < 48; i++) out.push({ cfg: G.genMlp(rm, 4000 + i, { acts: ['qsilu'] }), group: 'qsilu' });
  const H = { format: 'nnx-tfm', version: 1, kind: 'mlp', act: 'qsilu' };
  for (const [nin, hid, n, bias] of [[462, [512, 512], 126, true], [153, [256, 256], 21, true], [773, [64], 5, false], [95, [128, 128], 1, true]])
    out.push({ cfg: Object.assign({}, H, { name: `wq${nin}`, inputs: { x: nin }, hidden: hid, bias, outputs: { n } }), group: 'qsilu' });
  const rs = new G.Rng(47);
  const WST = ['big', 'negzero', 'zero', 'negzero', 'big', null];
  const IST = ['zero', 'subnormal', 'huge', 'wizard', 'zero', 'huge'];
  for (let i = 0; i < 12; i++) {
    const c = G.genMlp(rs, 5000 + i, { acts: ['qsilu'] });
    if (i % 3 === 0) c.bias = true;
    out.push({ cfg: c, group: 'qsilu', wstress: WST[i % WST.length], istress: IST[(i + Math.floor(i / 6)) % IST.length] });
  }
  return out;
}

// 1.5.0: RMSNorm transformers (group 'rmsnorm'), drawn from generators of their own
function rmsSpecs() {
  const out = [];
  for (const c of G.configs(264586, 80, { mlpShare: 0, ffnKinds: G.FFN_KINDS, norms: ['rmsnorm'] })) out.push({ cfg: c, group: 'rmsnorm' });
  out.push({ cfg: Object.assign(nc1f('qswiglu', 85, 2), { norm: { kind: 'rmsnorm' } }), group: 'rmsnorm' },
    { cfg: Object.assign(nc1f('qswiglu', 85, 3), { norm: { kind: 'rmsnorm', bias: true } }), group: 'rmsnorm' });
  const rs = new G.Rng(957197);
  const WST = ['big', 'negzero', 'zero', 'negzero', 'big', null];
  const IST = ['zero', 'subnormal', 'huge', 'wizard', 'zero', 'huge'];
  for (let i = 0; i < 12; i++) {
    let c = G.genTfm(rs, 6000 + i, { ffnKinds: G.FFN_KINDS, norms: ['rmsnorm'] });
    if (i % 3 === 0) c = Object.assign({}, c, { d: 1, attention: { heads: rs.int(1, 2), headDim: rs.pick([1, 2, 3]), bias: rs.chance(0.5) } }); // d = 1
    c.norm = i % 2 ? { kind: 'rmsnorm', eps: c.norm.eps, bias: true } : { kind: 'rmsnorm', eps: c.norm.eps }; // bias off / on by index
    out.push({ cfg: c, group: 'rmsnorm', wstress: WST[i % WST.length], istress: IST[(i + Math.floor(i / 6)) % IST.length] });
  }
  // rms-negzero: the context token t1 has no parts, so LN1's input row of t1 is type_emb.ctx row 1, whose even elements are set to
  // -0 after the draw: RMS without bias must give -0 there (break 23 / the JS mutant "p + 0" turn them into +0)
  const tok = (name, ...parts) => ({ name, parts: parts.map(([proj, cols]) => ({ proj, cols })) });
  out.push({ cfg: { format: 'nnx-tfm', version: 1, kind: 'tfm', name: 'rms-negzero', d: 6, layers: 1, attention: { heads: 2 },
    ffn: { kind: 'relu' }, norm: { kind: 'rmsnorm' }, typeEmbedding: true, inputs: { ctx: 5, cand: 3 },
    projections: [{ name: 'a', in: 5, bias: true }, { name: 'b', in: 3, bias: true }],
    tokens: { ctx: [tok('t0', ['a', [[0, 5]]]), tok('t1')], cand: tok('c', ['b', [[0, 3]]]) }, outputs: { cand: { n: 3, pooled: true } } },
  group: 'rmsnorm', wstress: 'negzero', istress: 'zero',
  post: (W) => { const te = W.get('type_emb.ctx'); for (let k = 0; k < 6; k += 2) te[6 + k] = -0; } });
  return out;
}

// 1.6.0: MLPs with the tanh activation (group 'tanh'), drawn from generators of their own: 48 random (G.genMlp(.., { acts: ['tanh']
// })), 4 of Wizard sizes, 12 stress MLPs (big / -0 / zero weights; +-0, subnormal, huge inputs) and the crafted 'tanh-wide'
function tanhSpecs() {
  const out = [];
  const rm = new G.Rng(610601);
  for (let i = 0; i < 48; i++) out.push({ cfg: G.genMlp(rm, 7000 + i, { acts: ['tanh'] }), group: 'tanh' });
  const H = { format: 'nnx-tfm', version: 1, kind: 'mlp', act: 'tanh' };
  for (const [nin, hid, n, bias] of [[462, [512, 512], 126, true], [153, [256, 256], 21, true], [773, [64], 5, false], [95, [128, 128], 1, true]])
    out.push({ cfg: Object.assign({}, H, { name: `wt${nin}`, inputs: { x: nin }, hidden: hid, bias, outputs: { n } }), group: 'tanh' });
  const rs = new G.Rng(610602);
  const WST = ['big', 'negzero', 'zero', 'negzero', 'big', null];
  const IST = ['zero', 'subnormal', 'huge', 'wizard', 'zero', 'huge'];
  for (let i = 0; i < 12; i++) {
    const c = G.genMlp(rs, 7100 + i, { acts: ['tanh'] });
    if (i % 3 === 0) c.bias = true;
    out.push({ cfg: c, group: 'tanh', wstress: WST[i % WST.length], istress: IST[(i + Math.floor(i / 6)) % IST.length] });
  }
  // tanh-wide: the first layer's weights and biases x 16 (exact in float32) after the draw, so that first-layer sums reach the
  // region where the clamp acts (above 17.0808) and the +-1 branch (|s| > 19.0625)
  out.push({ cfg: { format: 'nnx-tfm', version: 1, kind: 'mlp', name: 'tanh-wide', inputs: { x: 16 }, hidden: [64, 33], act: 'tanh', bias: true, outputs: { n: 5 } },
    group: 'tanh', post: (W) => { for (const k of ['mlp.0.weight', 'mlp.0.bias']) { const a = W.get(k); for (let i = 0; i < a.length; i++) a[i] *= 16; } } });
  return out;
}

module.exports = { makeModels, KS, nc1f };
