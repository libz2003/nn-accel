// Golden models for the self-test (DESIGN.md §5.5, review F8b) and for T7 / the C self-test: a few small models with fixed
// weights and inputs, their outputs computed by infer/js/tfm.js, identified by the sha256 of the float32 output bits.
// Writes spec/golden/golden.json (with the outputs as base64 too) and embeds the cases (without outputs) into infer/js/tfm.js.
// `node tools/make-golden.js --check` only checks that both are up to date.
'use strict';
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const NNX = require('../../infer/js/tfm.js');
const G = require('./gen-random.js');
const SHA = require('../../infer/js/sha256.js');

const P = (name, n, bias = true) => ({ name, in: n, bias });
const tok = (name, ...parts) => ({ name, parts: parts.map(([proj, cols]) => ({ proj, cols })) });
const H = { format: 'nnx-tfm', version: 1 };
const SPECS = [
  // every golden model names its FFN kind (1.2.0: the default changed from rswiglu to qswiglu; the golden data stays put)
  { cfg: Object.assign({}, H, { kind: 'tfm', name: 'golden-kv-rswiglu', d: 6, layers: 2, attention: { heads: 2 }, ffn: { kind: 'rswiglu' }, inputs: { ctx: 9, cand: 5 },
    projections: [P('a', 3), P('b', 4), P('f', 2, false)],
    tokens: { ctx: [tok('t0', ['a', [[0, 3]]]), tok('t1', ['a', [[3, 6]]], ['f', [[7, 9]]]), tok('t2', ['b', [[5, 9]]]), tok('reg')], cand: tok('c', ['b', [[0, 2], [3, 5]]], ['f', [[1, 3]]]) },
    outputs: { cand: { n: 7, pooled: true }, ctx: { n: 3 } } }), k: 4 },
  { cfg: Object.assign({}, H, { kind: 'tfm', name: 'golden-ctx-swiglu', d: 5, layers: 1, attention: { heads: 2, headDim: 3, bias: false }, ffn: { kind: 'swiglu', hidden: 3 },
    norm: { eps: 0.001 }, typeEmbedding: false, inputs: { ctx: 7 }, projections: [P('p', 4), P('q', 3, false)],
    tokens: { ctx: [tok('x', ['p', [[0, 4]]]), tok('y', ['q', [[4, 7]]]), tok('z', ['p', [[3, 7]]])] }, outputs: { ctx: { n: 2 } } }), k: 0 },
  { cfg: Object.assign({}, H, { kind: 'tfm', name: 'golden-kv-relu', d: 8, layers: 1, attention: { heads: 4 }, ffn: { kind: 'relu' }, inputs: { ctx: 6, cand: 3 },
    projections: [P('u', 6), P('v', 3)], tokens: { ctx: [tok('t', ['u', [[0, 6]]])], cand: tok('c', ['v', [[0, 3]]]) }, outputs: { cand: { n: 5 } } }), k: 3 },
  { cfg: Object.assign({}, H, { kind: 'mlp', name: 'golden-mlp-rsilu', inputs: { x: 6 }, hidden: [5, 4], act: 'rsilu', outputs: { n: 3 } }), n: 3 },
  { cfg: Object.assign({}, H, { kind: 'mlp', name: 'golden-mlp-relu', inputs: { x: 4 }, hidden: [3], bias: false, outputs: { n: 2 } }), n: 2 },
  // 1.2.0: the qswiglu gate (hidden 13: the 8- and 4-lane blocks and the scalar tail of qswiglu_ff_gate), pooled with a context head
  { cfg: Object.assign({}, H, { kind: 'tfm', name: 'golden-kv-qswiglu', d: 7, layers: 2, attention: { heads: 3, headDim: 2 }, ffn: { kind: 'qswiglu', hidden: 13 }, inputs: { ctx: 8, cand: 4 },
    projections: [P('a', 3), P('b', 4, false)],
    tokens: { ctx: [tok('t0', ['a', [[0, 3]]]), tok('t1', ['b', [[3, 7]]]), tok('t2', ['a', [[5, 8]]])], cand: tok('c', ['b', [[0, 4]]]) },
    outputs: { cand: { n: 5, pooled: true }, ctx: { n: 2 } } }), k: 9 },
  // 1.4.0: the MLP's qsilu (hidden 7 and 5: NEON pairs and the scalar tail of mlp_act), 4 rows
  { cfg: Object.assign({}, H, { kind: 'mlp', name: 'golden-mlp-qsilu', inputs: { x: 9 }, hidden: [7, 5], act: 'qsilu', outputs: { n: 3 } }), n: 4 },
  // 1.5.0: RMSNorm. Bias off: d 7 (NEON pairs and the scalar tail), 2 layers, a token without parts, pooled with a
  // context head; bias on: the bias path, context only, eps 0.001
  { cfg: Object.assign({}, H, { kind: 'tfm', name: 'golden-kv-rmsnorm', d: 7, layers: 2, attention: { heads: 3, headDim: 2 },
    ffn: { kind: 'qswiglu', hidden: 9 }, norm: { kind: 'rmsnorm' }, inputs: { ctx: 8, cand: 4 },
    projections: [P('a', 3), P('b', 4, false)],
    tokens: { ctx: [tok('t0', ['a', [[0, 3]]]), tok('t1', ['b', [[3, 7]]]), tok('reg')], cand: tok('c', ['b', [[0, 4]]]) },
    outputs: { cand: { n: 5, pooled: true }, ctx: { n: 2 } } }), k: 6 },
  { cfg: Object.assign({}, H, { kind: 'tfm', name: 'golden-ctx-rmsnorm-bias', d: 5, layers: 1,
    attention: { heads: 1, headDim: 4, bias: false },
    ffn: { kind: 'relu', hidden: 6 }, norm: { kind: 'rmsnorm', bias: true, eps: 0.001 }, typeEmbedding: false,
    inputs: { ctx: 7 },
    projections: [P('p', 4), P('q', 3, false)], tokens: { ctx: [tok('x', ['p', [[0, 4]]]), tok('y', ['q', [[4, 7]]])] },
    outputs: { ctx: { n: 3 } } }), k: 0 },
  // 1.6.0: the MLP's tanh (hidden 9 and 7: NEON pairs and the scalar tail of mlp_act), 5 rows; the inputs x 16 (exact), so that
  // some first-layer sums lie in (17.0808, 19.0625], where the clamp can act, and some above 19.0625 (2 and 7 of the 45). This case
  // comes last, so the values drawn for the cases above are unchanged.
  { cfg: Object.assign({}, H, { kind: 'mlp', name: 'golden-mlp-tanh', inputs: { x: 10 }, hidden: [9, 7], act: 'tanh', outputs: { n: 3 } }), n: 5, xscale: 16 },
];

function make() {
  const r = new G.Rng(20261103);
  const cases = [];
  for (const s of SPECS) {
    const lay = NNX.layoutOf(Object.assign({}, s.cfg, { weights: { dtype: 'f32', endian: 'little', align: 64, base64: '', bytes: 0, sha256: '0'.repeat(64), tensors: [] } }));
    const b = NNX.buildModel(s.cfg, G.weights(r, lay), { embed: true });
    const m = NNX.load(b.config, undefined, { _noSelfTest: true });
    const nIn = m.kind === 'mlp' ? s.n * m.nIn : m.ctxDim + s.k * m.candDim;
    const X = G.inputs(r, nIn, 'wizard');
    for (let i = 0; i < X.length; i += 3) X[i] = r.gauss();
    if (s.xscale) for (let i = 0; i < X.length; i++) X[i] *= s.xscale; // 1.6.0 tanh case: a power of 2, exact in float32
    const g = { model: b.config, inputs: NNX.b64encode(new Uint8Array(X.buffer)) };
    if (m.kind === 'mlp') g.n = s.n; else g.k = s.k;
    const Y = NNX._goldenOutputs(g);
    g.sha256 = SHA.sha256Hex(new Uint8Array(Y.buffer));
    cases.push({ g, outputs: NNX.b64encode(new Uint8Array(Y.buffer)), modelId: b.modelId });
  }
  return cases;
}

const cases = make();
const embedded = cases.map((c) => c.g);
const file = { about: 'golden models: outputs = js/tfm.js (DESIGN.md §5.5); C self-test and T7 use them. Made by tools/make-golden.js.', cases: cases.map((c) => Object.assign({}, c.g, { outputs: c.outputs, modelId: c.modelId })) };
const JS = path.join(ROOT, '../infer/js/tfm.js');
const src = fs.readFileSync(JS, 'utf8');
const A = '  // BEGIN GENERATED GOLDEN (common/tools/make-golden.js) -- do not edit by hand\n', B = '  // END GENERATED GOLDEN\n';
const a = src.indexOf(A), b = src.indexOf(B);
if (a < 0 || b < a) throw new Error('golden markers not found');
const body = '  const GOLDEN = ' + JSON.stringify(embedded) + ';\n';
const out = src.slice(0, a + A.length) + body + src.slice(b);
const gf = path.join(ROOT, 'spec/golden/golden.json');
if (process.argv.includes('--check')) {
  const same = out === src && fs.existsSync(gf) && fs.readFileSync(gf, 'utf8') === JSON.stringify(file, null, 1) + '\n';
  console.log(JSON.stringify({ goldenUpToDate: same }));
  process.exit(same ? 0 : 1);
}
fs.mkdirSync(path.dirname(gf), { recursive: true });
fs.writeFileSync(gf, JSON.stringify(file, null, 1) + '\n');
if (out !== src) fs.writeFileSync(JS, out);
console.log(JSON.stringify({ cases: cases.length, bytes: body.length }));
