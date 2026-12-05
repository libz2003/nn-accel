// Random nnx-tfm structures, weights and inputs (fixed seeds) for the tests (DESIGN.md §8 T2, T3, T6; review F3, F4).
//
//   const G = require('./gen-random.js');
//   G.configs(seed, n, { mlpShare, ffnKinds, acts, norms }) -> [config (architecture only, no weights)]  (tfm and mlp)
//     ffnKinds: the FFN kinds to pick from (default KINDS_V11 = relu, swiglu, rswiglu: the 1.1.0 list, so the structures of every
//     fixed seed stay those of 1.1.0; 1.2.0's qswiglu models come from ffnKinds: ['qswiglu'] or FFN_KINDS, one draw either way)
//     acts: the MLP activations to pick from (default ACTS_V13 = relu, rsilu; 1.4.0's qsilu MLPs: acts: ['qsilu'] or MLP_ACTS;
//       1.6.0's tanh MLPs: acts: ['tanh'] or MLP_ACTS)
//     norms: 1.5.0, the norm kinds to pick from (default: none drawn, every model LayerNorm; an RMS model gets bias on with
//       probability 0.5); drawn after every 1.4.0 draw of a model, so the default stream and its models are unchanged
//   G.weights(rng, config, { stress })    -> Map name -> Float32Array (random values, F2a-style scales; stress variants)
//   G.inputs(rng, n, kind)                -> Float32Array (half 0/1-like features with some -0, half Gaussian)
//   G.Rng(seed)                           -> deterministic generator: .u() in [0, 1), .int(a, b), .pick(arr), .gauss()
// CLI: node gen-random.js --configs N --seed S [--mlp-share P] [--ffn-kinds k1,k2] [--acts a1,a2] [--norms k1,k2] [--out file.json]   (prints / writes the configs as JSON)
'use strict';

class Rng {
  constructor(seed) { this.s = BigInt.asUintN(64, BigInt(seed) * 0x9e3779b97f4a7c15n + 0x2545f4914f6cdd1dn); }
  next32() { // xorshift64*
    let x = this.s;
    x ^= x >> 12n; x ^= BigInt.asUintN(64, x << 25n); x ^= x >> 27n;
    this.s = x;
    return Number(BigInt.asUintN(64, x * 0x2545f4914f6cdd1dn) >> 32n);
  }
  u() { return (this.next32() * 2 ** 21 + (this.next32() >>> 11)) / 2 ** 53; }
  int(a, b) { return a + Math.floor(this.u() * (b - a + 1)); }
  pick(arr) { return arr[Math.floor(this.u() * arr.length)]; }
  chance(p) { return this.u() < p; }
  gauss() { let u = this.u(); if (u < 1e-300) u = 1e-300; return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * this.u()); }
}

const D_EVEN = [4, 8, 12, 16, 24, 36, 48, 64, 96, 128];
const D_ODD = [1, 3, 5, 7, 9, 33];
const D_TWO = [2];
const DH = [1, 2, 3, 4, 6, 8, 12, 16, 32];
const HID = [1, 3, 7, 8, 33, 64, 85, 128, 170];
const CS = [1, 2, 3, 5, 8, 13, 22, 31, 40];
const NOUT = [1, 2, 3, 5, 7, 21, 64, 126];
const EPS = [1e-5, 1e-6, 1e-3, 0.1];

// one random range [a, b) inside [0, dim) (width 1 with some probability: projections with in = 1)
function range(r, dim) {
  const w = r.chance(0.25) ? 1 : r.int(1, Math.min(dim, 24));
  const a = r.int(0, dim - w);
  return [a, a + w];
}

const KINDS_V11 = ['relu', 'swiglu', 'rswiglu'];
const FFN_KINDS = ['relu', 'swiglu', 'rswiglu', 'qswiglu']; // = spec/schema.json's enum (tests/t11_qswiglu.js checks)
const NORMS = ['layernorm', 'rmsnorm']; // = spec/schema.json's norm.kind enum (tests/t18_rmsnorm.js checks)
function genTfm(r, i, opts) {
  const d = i % 3 === 0 ? r.pick(D_ODD) : r.chance(0.08) ? r.pick(D_TWO) : r.chance(0.3) ? r.pick(D_ODD) : r.pick(D_EVEN);
  const H = r.int(1, 8);
  let headDim;
  if (d % H === 0 && r.chance(0.5)) headDim = undefined; else headDim = r.pick(DH);
  if (headDim === undefined && d % H !== 0) headDim = r.pick(DH);
  const L = r.int(1, 4);
  const kind = r.pick((opts && opts.ffnKinds) || KINDS_V11);
  const hidden = r.chance(0.3) ? undefined : r.pick(HID);
  const C = r.pick(CS);
  const typeEmbedding = r.chance(0.8);
  const ctxDim = r.int(1, 160);
  const hasCand = r.chance(0.75);
  const candDim = hasCand ? r.int(1, 70) : 0;
  const projections = [];
  const byIn = new Map();
  const mkPart = (dim) => {
    const nr = r.int(1, 3);
    const cols = [];
    let w = 0;
    for (let k = 0; k < nr; k++) { const c = range(r, dim); cols.push(c); w += c[1] - c[0]; }
    let name;
    const pool = byIn.get(w);
    if (pool && r.chance(0.5)) name = r.pick(pool);
    else {
      name = 'p' + projections.length;
      projections.push({ name, in: w, bias: r.chance(0.8) });
      if (!byIn.has(w)) byIn.set(w, []);
      byIn.get(w).push(name);
    }
    return { proj: name, cols };
  };
  const ctx = [];
  for (let t = 0; t < C; t++) {
    const np = typeEmbedding ? r.int(0, 3) : r.int(1, 3);
    const parts = [];
    for (let k = 0; k < np; k++) parts.push(mkPart(ctxDim));
    ctx.push({ name: 't' + t, parts });
  }
  if (!hasCand && projections.length === 0) ctx[0].parts.push(mkPart(ctxDim)); // a model needs at least one projection
  const cfg = {
    format: 'nnx-tfm', version: 1, kind: 'tfm', name: 'rand' + i, d, layers: L,
    attention: { heads: H, bias: r.chance(0.8) }, ffn: { kind, bias: r.chance(0.8) }, norm: { eps: r.pick(EPS) }, typeEmbedding,
    inputs: { ctx: ctxDim }, projections, tokens: { ctx }, outputs: {},
  };
  if (headDim !== undefined) cfg.attention.headDim = headDim;
  if (hidden !== undefined) cfg.ffn.hidden = hidden;
  if (hasCand) {
    const np = r.int(1, 3);
    const parts = [];
    for (let k = 0; k < np; k++) parts.push(mkPart(candDim));
    cfg.tokens.cand = { name: 'cand', parts };
    cfg.inputs.cand = candDim;
    cfg.outputs.cand = { n: r.pick(NOUT), pooled: r.chance(0.5) };
  }
  if (!hasCand || r.chance(0.3)) cfg.outputs.ctx = { n: r.pick(NOUT) };
  if (opts && opts.norms) { // 1.5.0: drawn only when asked, after every 1.4.0 draw (the default stream is unchanged)
    const nk = r.pick(opts.norms);
    if (nk !== 'layernorm') { cfg.norm.kind = nk; if (r.chance(0.5)) cfg.norm.bias = true; }
  }
  return cfg;
}

const ACTS_V13 = ['relu', 'rsilu'];
const MLP_ACTS = ['relu', 'rsilu', 'qsilu', 'tanh']; // = spec/schema.json's enum of the MLP act (tests/t14_qsilu.js checks)
// opts.acts: the activations to pick from (default ACTS_V13 = relu, rsilu: the 1.3.0 list, so the MLPs of every fixed seed stay
// those of 1.3.0; 1.4.0's qsilu MLPs and 1.6.0's tanh MLPs come from acts: ['qsilu'] / ['tanh'] or MLP_ACTS, one draw either way)
function genMlp(r, i, opts) {
  const nh = r.int(0, 3);
  const hidden = [];
  for (let k = 0; k < nh; k++) hidden.push(r.pick([1, 3, 7, 16, 33, 64, 128]));
  return { format: 'nnx-tfm', version: 1, kind: 'mlp', name: 'mlp' + i, inputs: { x: r.int(1, 300) }, hidden, act: r.pick((opts && opts.acts) || ACTS_V13), bias: r.chance(0.8), outputs: { n: r.pick([1, 2, 5, 21, 126, 441]) } };
}

function configs(seed, n, opts) {
  opts = opts || {};
  const r = new Rng(seed);
  const share = opts.mlpShare === undefined ? 0.12 : opts.mlpShare;
  const out = [];
  for (let i = 0; i < n; i++) out.push(r.chance(share) ? genMlp(r, i, opts) : genTfm(r, i, opts));
  return out;
}

// weights: F2a-style scales (LN gain 1 + N(0, 0.3^2), biases and type vectors N(0, 0.5^2), matrices N(0, 1/in)), rounded to float32.
// stress: 'big' (matrices x 20: attention scores to +-200, exp underflow), 'negzero' (every bias -0, a third of the weights -0),
// 'zero' (all matrices 0: LayerNorm of constant rows).
function weights(r, layout, opts) {
  opts = opts || {};
  const m = new Map();
  for (const t of layout.tensors) {
    const a = new Float32Array(t.numel);
    const isLnW = /(ln1|ln2|lnf)\.weight$/.test(t.name);
    const isBias = /\.bias$/.test(t.name);
    const isType = t.name.startsWith('type_emb');
    const fanIn = t.shape.length === 2 ? t.shape[1] : 1;
    for (let k = 0; k < a.length; k++) {
      let v;
      if (isLnW) v = 1 + 0.3 * r.gauss();
      else if (isBias || isType) v = 0.5 * r.gauss();
      else v = r.gauss() / Math.sqrt(fanIn);
      if (opts.stress === 'big' && !isLnW && !isBias) v *= 20;
      if (opts.stress === 'zero' && !isLnW && !isBias && !isType) v = 0;
      if (opts.stress === 'negzero') {
        if (isBias) v = -0;
        else if (!isLnW && r.chance(0.33)) v = -0;
      }
      a[k] = v;
    }
    m.set(t.name, a);
  }
  return m;
}

// inputs: kind 'wizard' (0 / 1 / some -0 / a few Gaussian), 'gauss', 'zero' (+-0 only), 'subnormal', 'huge' (1e30 and 3e38: Inf / NaN inside)
function inputs(r, n, kind) {
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v;
    switch (kind) {
      case 'gauss': v = r.gauss(); break;
      case 'zero': v = r.chance(0.5) ? 0 : -0; break;
      case 'subnormal': v = (r.chance(0.5) ? 1 : -1) * r.int(1, 1000) * 2 ** -149; break;
      case 'huge': v = r.chance(0.3) ? (r.chance(0.5) ? 1 : -1) * (r.chance(0.5) ? 1e30 : 3e38) : r.gauss(); break; // 3e38: float32 overflow -> Inf, NaN
      default: { const u = r.u(); v = u < 0.55 ? 0 : u < 0.8 ? 1 : u < 0.83 ? -0 : r.gauss(); }
    }
    x[i] = v;
  }
  return x;
}

module.exports = { Rng, configs, weights, inputs, genTfm, genMlp, KINDS_V11, FFN_KINDS, ACTS_V13, MLP_ACTS, NORMS };

if (require.main === module) {
  const a = process.argv.slice(2);
  const get = (k, d) => { const i = a.indexOf(k); return i >= 0 ? a[i + 1] : d; };
  const kinds = get('--ffn-kinds'); // e.g. --ffn-kinds qswiglu (default: KINDS_V11)
  const acts = get('--acts'); // e.g. --acts qsilu (default: ACTS_V13)
  const norms = get('--norms'); // e.g. --norms rmsnorm (1.5.0; default: none drawn, LayerNorm)
  const out = configs(Number(get('--seed', 1)), Number(get('--configs', 10)), { mlpShare: Number(get('--mlp-share', 0.12)), ffnKinds: kinds ? kinds.split(',') : undefined, acts: acts ? acts.split(',') : undefined, norms: norms ? norms.split(',') : undefined });
  const text = JSON.stringify(out);
  const f = get('--out');
  if (f) require('fs').writeFileSync(f, text); else process.stdout.write(text + '\n');
}
