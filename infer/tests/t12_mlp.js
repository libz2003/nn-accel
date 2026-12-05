// T12 (DESIGN.md §8): the MLP zero skip of js/tfm.js and the multi-row MLP call (js forwardBatch, C nnx_mlp_batch, Node
// forwardBatch), bit for bit.
//   a. JS = JS 1.2.0 (js/tfm.js of 1.2.0, the dense loop, common/tests/ref/1.2.0): outputs (all rows, row lists) and traces on random
//      MLPs (common/tools/gen-random.js), Wizard-sized ones (462-512-512-126, 153-256-256-21, 773-512-512-21, 95-128-128-1, 462-16-21,
//      rsilu; 1.6.0: a 462-256-256-21 tanh MLP, last, which JS 1.2.0 cannot load: compared with the dense reference only) and stress models (-0 biases and weights, zero and big matrices); inputs: sparse 0/1 rows at densities 2..95 %,
//      Gaussian, all +0 / all -0 / mixed +-0 rows, float32 subnormals, huge (-> Inf / NaN in the hidden layers), NaN / +-Inf /
//      FLT_MAX inputs, and blocks built for both batch paths (identical rows: union path; rows with disjoint supports that
//      together cover every input, plus an all-zero row: row path with a full union).
//      forwardBatch = forward: block sizes 1..9, 13, 16, 33, K (odd tails), offsets, strides with NaN padding, row lists (with a
//      duplicate; [] writes nothing), trace on (lastTraces = the single rows' traces). The JS paths are counted (_stats().mlp):
//      sparse, dense, +-0 recomputations, union and row blocks must all occur.
//   b. NaN / Inf weights (load option [NNX._allowNonFinite], a symbol, tests only; the string key "_allowNonFinite" from plain
//      data is refused): JS forward / forwardBatch = an independent dense reference (the 1.2.0 loop, itself checked against
//      JS 1.2.0 in a), so no zero input is skipped where 0 * Inf = NaN matters.
//   c. the C kernels on one layer with NaN / Inf weights (`nnx_test mlplayer`: the single-row kernel, the block kernel with its
//      own choice, forced union path, forced row path; blocks of 4 with tails) = the dense reference sums (doubles), on every
//      build below. Negative controls: break8 (no +-0 recomputation), break12 (zero inputs skipped despite a NaN / Inf
//      weight), break13 (the row path asks the union, not the row, whether a term was skipped) must each give differences;
//      break13 also under the block kernel's own choice (the crafted wide case "fixw").
//   d. C = JS in the T2 way (tests/c/nnx_test.c `run`, tests/lib/run-js-seg.js) with "batch" items: single, row lists, and
//      nnx_mlp_batch in chunks of 1, 2, 3, 4, 5, 7, 8, 16 and all rows (stride padding NaN), traces per row: every build variant
//      of T2 (NEON / portable, -O0 / -O2 / -O3, contraction off / on / fast, trace builds, the forbidden options that compile,
//      x86_64 under Rosetta 2) plus the forced-path builds mb_union / mb_rows (NEON, portable, trace) and the ASan + UBSan builds
//      (asan, asan_port, asan_trace: poisoned gaps between the workspace buffers): 0 differences, no sanitizer error, traces
//      equal. JS without trace (the block kernel) = JS with trace (single rows). break8 and break13 must change some trace.
//   e. the Node addon (build/nnx_tfm.node, nnx_tfm_trace.node): forward / forwardBatch = JS, per-row traces = JS; API edges:
//      X overlapping out (shifted), rows = [] (sentinels stay), argument errors (both sides E_ARG / E_STATE).
//   f. the Wizard MLP nets (common/tmp/t4/nets, made by T4) on real positions (common/wizard/positions.js): JS = JS 1.2.0, forwardBatch =
//      forward (blocks 4, 7, all), Node = JS, C (neon, port, mb_union, mb_rows via nnx_test run with batch) = JS. Skipped (reported)
//      without WIZARD_ROOT; with it T4's cache (nets and convert.json) is required.
//   g. JS mutants (patched copies of js/tfm.js): no +-0 recomputation, recomputation for a +0 instead of a -0 bias, skipping
//      despite a NaN / Inf weight, no recomputation in the union path, a union of the first row only: each must be caught by a / b.
// The reference js/tfm.js 1.2.0 is read from common/tests/ref/1.2.0/tfm/js/tfm.js (common/tests/lib/ref-files.js: checked against
// common/tests/ref/MANIFEST.tsv) and against its sha256 pinned here (REF_SHA256).
// Usage: node tests/t12_mlp.js [--workers 6] [--wizard-rows 160] [--keep]  -> ../common/tests/out/t12_mlp.json
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const NNX = require('../js/tfm.js');
const G = require('../../common/tools/gen-random.js');
const S = require('./lib/seg.js');
const RSiLU = require('../../common/rsilu/js/rsilu.js');
const QSiLU = require('../../common/rsilu/js/qsilu.js');
const RTanh = require('../../common/rtanh/js/rtanh.js');
const PT = require('../../common/tests/lib/portable.js');
const RF = require('../../common/tests/lib/ref-files.js');

const ROOT = path.resolve(__dirname, '..');
const TMP = path.join(ROOT, 'tmp', 't12');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const WORKERS = Number(arg('--workers', 6));
const WIZ_ROWS = Number(arg('--wizard-rows', 160));
const KEEP = args.includes('--keep');
const REF = '1.2.0'; // the last js/tfm.js without the MLP zero skip (common/tests/ref/1.2.0)
const REF_SHA256 = 'fc106f50d5bdd35026c64fcae30a936185fa2f3c1a590374c368abd4ea614d63'; // sha256 of that file
const ROSETTA = process.platform === 'darwin' && process.arch === 'arm64' && cp.spawnSync('arch', ['-x86_64', '/usr/bin/true']).status === 0;
const VARIANTS = ['neon', 'port', 'neon_O0', 'port_O0', 'neon_O2_generic', 'contract_on', 'contract_fast', 'port_contract_fast', 'trace', 'trace_port', 'trace_O0',
  'unsafe_assoc', 'unsafe_recip', 'unsafe_afn_nsz', 'unsafe_port_assoc', 'trace_unsafe_assoc', 'trace_unsafe_recip',
  'mb_union', 'mb_rows', 'mb_union_port', 'mb_rows_port', 'mb_union_trace', 'mb_rows_trace', 'asan', 'asan_port', 'asan_trace'];
const X86 = ROSETTA ? ['x86_64', 'x86_64_trace', 'x86_64_fma_fast', 'x86_64_O0', 'x86_64_fpfast', 'x86_64_fpfast_trace'] : [];
const BREAKS = ['break8', 'break12', 'break13'];
const isX86 = (v) => v.startsWith('x86_64');
const drvCmd = (v, a) => (isX86(v) ? ['arch', ['-x86_64', path.join(ROOT, 'tests/build', v, 'nnx_test'), ...a]] : [path.join(ROOT, 'tests/build', v, 'nnx_test'), a]);
const f32 = Math.fround;
const placeholder = { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] };
const bitsF = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('hex');
const sameF = (a, b) => a.length === b.length && S.diffCount(a, b) === 0;

// ------------------------------------------------------------------ JS 1.2.0 (reference) and mutants: copies with absolute requires
function jsCopy(text, name) {
  const abs = (p) => JSON.stringify(path.join(ROOT, p));
  const t = text.replace("require('../../exp/js/crexp.js')", `require(${abs('exp/js/crexp.js')})`).replace("require('../../rsilu/js/rsilu.js')", `require(${abs('../common/rsilu/js/rsilu.js')})`)
    .replace("require('../../rsilu/js/qsilu.js')", `require(${abs('../common/rsilu/js/qsilu.js')})`).replace("require('./sha256.js')", `require(${abs('js/sha256.js')})`)
    .replace("require('../exp/js/crexp.js')", `require(${abs('exp/js/crexp.js')})`).replace("require('../../common/rsilu/js/rsilu.js')", `require(${abs('../common/rsilu/js/rsilu.js')})`)
    .replace("require('../../common/rsilu/js/qsilu.js')", `require(${abs('../common/rsilu/js/qsilu.js')})`)
    .replace("require('../../common/rtanh/js/rtanh.js')", `require(${abs('../common/rtanh/js/rtanh.js')})`); // 1.6.0
  // every require rewritten: 4 in the reference js/tfm.js 1.2.0, 5 since 1.6.0 (rtanh.js)
  const want = text.includes("require('../../common/rtanh/js/rtanh.js')") ? 5 : 4;
  if ((t.match(/require\("\//g) || []).length !== want) throw new Error(`jsCopy ${name}: requires not rewritten`);
  const f = path.join(TMP, name);
  fs.writeFileSync(f, t);
  return require(f);
}

// ------------------------------------------------------------------ inputs
const SPECIAL = [NaN, Infinity, -Infinity, 0, -0, 3.4028234663852886e38, -3.4028234663852886e38, 1.401298464324817e-45, -1.401298464324817e-45, 1, -1, 1e-30, 0, -0, 0];
function rowOf(r, n, kind) {
  const x = new Float32Array(n);
  const bin = /^bin(\d+)$/.exec(kind);
  if (bin) { const p = Number(bin[1]) / 100; for (let j = 0; j < n; j++) { const u = r.u(); x[j] = u < p ? 1 : u < p + 0.03 ? -0 : 0; } return x; }
  if (kind === 'zeroPos') return x;
  if (kind === 'zeroNeg') return x.fill(-0);
  if (kind === 'special') { for (let j = 0; j < n; j++) x[j] = SPECIAL[r.int(0, SPECIAL.length - 1)]; return x; }
  return G.inputs(r, n, kind);
}
// K rows for a model with n inputs: groups of 4 starting at multiples of 4 (so blocks of 4, 8, 16 see them whole)
const KINDS = ['bin02', 'bin10', 'bin30', 'bin60', 'bin95', 'gauss', 'wizard', 'zeroPos', 'zeroNeg', 'zero', 'subnormal', 'huge', 'special'];
function rowsFor(r, n, gi) {
  const out = [];
  const sparse = rowOf(r, n, 'bin10');
  for (let t = 0; t < 4; t++) out.push(sparse.slice()); // identical rows: the union path
  for (let t = 0; t < 3; t++) { const x = new Float32Array(n); for (let j = 0; j < n; j++) if (j % 3 === t) x[j] = r.chance(0.5) ? 1 : f32(r.gauss()); out.push(x); }
  out.push(gi % 2 ? new Float32Array(n).fill(-0) : new Float32Array(n)); // disjoint supports covering every input + a zero row: the row path
  for (let t = 0; t < 4; t++) out.push(rowOf(r, n, 'gauss')); // dense rows: the union path
  for (let k = 0; k < 2 * KINDS.length; k++) out.push(rowOf(r, n, KINDS[(k + gi) % KINDS.length]));
  out.push(rowOf(r, n, 'bin02'));
  return out;
}
const cat = (arrs) => { let n = 0; for (const a of arrs) n += a.length; const o = new Float32Array(n); let p = 0; for (const a of arrs) { o.set(a, p); p += a.length; } return o; };

// ------------------------------------------------------------------ the dense reference (§5.2 (6), the loop of 1.2.0)
// the activation of each MLP act by name (1.6.0: explicit for every act; an unknown act throws, it is never compared with another
// act's function)
const ACT_REF = new Map([['relu', (s) => (s < 0 ? 0 : s)], ['rsilu', RSiLU.rsilu], ['qsilu', QSiLU.qsilu], ['tanh', RTanh.rtanh]]);
function actRef(name) {
  const f = ACT_REF.get(name);
  if (!f) throw new Error(`T12 dense reference: unknown MLP act ${JSON.stringify(name)}`);
  return f;
}
function refForward(cfg, T, x, rows) {
  const dims = [cfg.inputs.x].concat(cfg.hidden || [], [cfg.outputs.n]);
  const bias = cfg.bias !== false;
  const act = actRef(cfg.act || 'relu');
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

// ------------------------------------------------------------------ models of a, b, d, e
function modelSpecs() {
  const r = new G.Rng(1201);
  const sp = [];
  for (let i = 0; i < 44; i++) sp.push({ cfg: G.genMlp(r, 1200 + i), group: 'random' });
  const wiz = [[462, [512, 512], 126], [153, [256, 256], 21], [773, [512, 512], 21], [95, [128, 128], 1], [462, [16], 21], [462, [256, 256], 21, 'rsilu'], [153, [], 26], [773, [64], 5, 'relu', false]];
  wiz.forEach(([nin, hid, nout, act, bias], i) => sp.push({ cfg: { format: 'nnx-tfm', version: 1, kind: 'mlp', name: 'wiz' + i, inputs: { x: nin }, hidden: hid, act: act || 'relu', bias: bias !== false, outputs: { n: nout } }, group: 'wizardSize' }));
  const rs = new G.Rng(1202);
  const WST = ['negzero', 'zero', 'big', 'negzero', null, 'negzero'];
  for (let i = 0; i < 18; i++) {
    const c = G.genMlp(rs, 1300 + i);
    if (i % 3 === 0) c.bias = true;
    sp.push({ cfg: c, group: 'stress', wstress: WST[i % WST.length] });
  }
  // 1.6.0: a Wizard-sized tanh MLP, after all others (their weights and inputs stay those drawn before)
  sp.push({ cfg: { format: 'nnx-tfm', version: 1, kind: 'mlp', name: 'wizt', inputs: { x: 462 }, hidden: [256, 256], act: 'tanh', bias: true, outputs: { n: 21 } }, group: 'wizardSize' });
  return sp;
}
function buildAll(specs) {
  const r = new G.Rng(1203);
  return specs.map((s, i) => {
    const cfg = Object.assign({}, s.cfg, { name: 't12m' + i });
    const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
    const W = G.weights(r, lay, { stress: s.wstress || undefined });
    const b = NNX.buildModel(cfg, W, { file: `m${i}.bin` });
    const T = Object.fromEntries([...W].map(([k, v]) => [k, v]));
    const rowsX = rowsFor(r, cfg.inputs.x, i);
    const nr = r.int(1, Math.min(cfg.outputs.n, 9));
    const list = [];
    for (let k = 0; k < nr; k++) list.push(r.int(0, cfg.outputs.n - 1));
    list.push(list[0]);
    return { i, group: s.group, cfg: b.config, T, json: b.json, bin: b.bin, rowsX, list };
  });
}

// ------------------------------------------------------------------ a: JS = JS 1.2.0, forwardBatch = forward
function partA(models, OLD, res) {
  const a = { models: models.length, rows: 0, outDiff: 0, listDiff: 0, traceDiff: 0, refDiff: 0, batchCalls: 0, batchRowDiff: 0, batchListDiff: 0, emptyListWrote: 0, traceBatchDiff: 0, bad: [] };
  const BS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 33];
  a.withoutOld = 0; // 1.6.0: tanh models (JS 1.2.0 cannot load them): every check below but the comparisons with JS 1.2.0
  for (const M of models) {
    const hasOld = M.cfg.act !== 'tanh';
    if (!hasOld) a.withoutOld++;
    const m = NNX.load(M.json, M.bin), mt = NNX.load(M.json, M.bin, { trace: true });
    const o = hasOld ? OLD.load(M.json, M.bin) : m, ot = hasOld ? OLD.load(M.json, M.bin, { trace: true }) : mt;
    const K = M.rowsX.length, nI = m.nIn, nO = m.nOut;
    const X = cat(M.rowsX);
    const single = [], singleL = [], traces = [];
    for (let k = 0; k < K; k++) {
      const x = X.subarray(k * nI, (k + 1) * nI);
      const y = m.forward(x), yo = o.forward(x);
      a.rows++;
      if (!sameF(y, yo)) { a.outDiff++; if (a.bad.length < 10) a.bad.push({ model: M.i, row: k, what: 'out' }); }
      if (!sameF(y, refForward(M.cfg, M.T, x))) a.refDiff++;
      const yl = m.forward(x, null, M.list), ylo = o.forward(x, null, M.list);
      if (!sameF(Float32Array.from(M.list, (q) => yl[q]), Float32Array.from(M.list, (q) => ylo[q]))) a.listDiff++;
      mt.forward(x); ot.forward(x);
      if (mt.lastTrace !== ot.lastTrace) { a.traceDiff++; if (a.bad.length < 10) a.bad.push({ model: M.i, row: k, what: 'trace' }); }
      traces.push(mt.lastTrace);
      mt.forward(x, null, M.list); ot.forward(x, null, M.list);
      if (mt.lastTrace !== ot.lastTrace) a.traceDiff++;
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
        a.batchCalls += 3;
      }
      for (let k = 0; k < K; k++) {
        if (!sameF(Y.subarray(k * nO, (k + 1) * nO), single[k])) { a.batchRowDiff++; if (a.bad.length < 10) a.bad.push({ model: M.i, row: k, B, pad, what: 'batch' }); }
        const yl = YL.subarray(k * nO, (k + 1) * nO);
        for (let q = 0; q < nO; q++) {
          const want = M.list.includes(q) ? singleL[k][q] : -7;
          if (!(Object.is(yl[q], want) || (yl[q] !== yl[q] && want !== want))) { a.batchListDiff++; break; }
        }
      }
      if (YE.some((v) => v !== -7)) a.emptyListWrote++;
    }
    // trace on: lastTraces = the single rows' traces (and the outputs unchanged)
    const Yt = mt.forwardBatch(X, K);
    if (mt.lastTraces.length !== K || mt.lastTraces.some((t, k) => t !== traces[k])) a.traceBatchDiff++;
    for (let k = 0; k < K; k++) if (!sameF(Yt.subarray(k * nO, (k + 1) * nO), single[k])) a.batchRowDiff++;
  }
  a.paths = NNX._stats().mlp;
  a.pass = a.outDiff === 0 && a.listDiff === 0 && a.traceDiff === 0 && a.refDiff === 0 && a.batchRowDiff === 0 && a.batchListDiff === 0 && a.emptyListWrote === 0 && a.traceBatchDiff === 0 &&
    a.rows > 1000 && ['sparse', 'dense', 'fix0', 'union', 'rows'].every((k) => a.paths[k] > 0);
  res.a = a;
}

// ------------------------------------------------------------------ b: NaN / Inf weights in JS
function nonfiniteModels() {
  const r = new G.Rng(1204);
  const out = [];
  const BAD = [NaN, Infinity, -Infinity];
  for (let i = 0; i < 24; i++) {
    const cfg = Object.assign(G.genMlp(r, 1400 + i), { name: 'nf' + i });
    if (i % 4 === 0) cfg.hidden = [];
    const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
    const W = G.weights(r, lay, { stress: i % 3 === 0 ? 'negzero' : undefined });
    // nonfinite weights in a few input columns of some layers (the rows below have zeros there)
    const cols = new Map();
    for (const t of lay.tensors) {
      if (!t.name.endsWith('.weight') || (r.chance(0.3) && !t.name.startsWith('mlp.0.'))) continue;
      const [nout, nin] = t.shape, a = W.get(t.name), cs = [];
      for (let c = 0; c < Math.max(1, nin >> 4); c++) cs.push(r.int(0, nin - 1));
      for (const c of cs) for (let q = 0; q < 1 + (nout >> 2); q++) a[r.int(0, nout - 1) * nin + c] = BAD[r.int(0, 2)];
      cols.set(t.name, cs);
    }
    const b = NNX.buildModel(cfg, W, { embed: true });
    const n = cfg.inputs.x, c0 = cols.get('mlp.0.weight') || [];
    const rowsX = [];
    for (let k = 0; k < 22; k++) {
      const x = rowOf(r, n, KINDS[(k + i) % KINDS.length]);
      if (k % 2 === 0) for (const c of c0) x[c] = k % 4 ? 0 : -0; // zero inputs where the weights are NaN / Inf
      rowsX.push(x);
    }
    out.push({ i, cfg: b.config, json: b.json, T: Object.fromEntries([...W]), rowsX });
  }
  return out;
}
function partB(nfm, res) {
  const b = { models: nfm.length, rows: 0, diff: 0, batchDiff: 0, nanRef: 0, refusedWithoutFlag: 0, refusedStringKey: 0, nodeRefused: 0, bad: [] };
  const NN = require('../node');
  for (const M of nfm) {
    try { NNX.load(M.json); } catch (e) { if (e.code === 'E_NONFINITE') b.refusedWithoutFlag++; }
    try { NNX.load(M.json, undefined, JSON.parse('{"_allowNonFinite": true}')); } catch (e) { if (e.code === 'E_NONFINITE') b.refusedStringKey++; } // plain data cannot carry the symbol
    try { NN.load(M.json); } catch (e) { if (e.code === 'E_NONFINITE') b.nodeRefused++; }
    const m = NNX.load(M.json, undefined, { [NNX._allowNonFinite]: true });
    const X = cat(M.rowsX), K = M.rowsX.length, nI = m.nIn, nO = m.nOut;
    const refs = [];
    for (let k = 0; k < K; k++) {
      const x = X.subarray(k * nI, (k + 1) * nI);
      const want = refForward(M.cfg, M.T, x);
      refs.push(want);
      b.rows++;
      for (const v of want) if (v !== v) { b.nanRef++; break; }
      if (!sameF(m.forward(x), want)) { b.diff++; if (b.bad.length < 10) b.bad.push({ model: M.i, row: k }); }
    }
    for (const B of [1, 3, 4, 5, 8, K]) {
      const Y = new Float32Array(K * nO);
      for (let k0 = 0; k0 < K; k0 += B) m.forwardBatch(X, Math.min(B, K - k0), { offset: k0 * nI, out: Y.subarray(k0 * nO) });
      for (let k = 0; k < K; k++) if (!sameF(Y.subarray(k * nO, (k + 1) * nO), refs[k])) b.batchDiff++;
    }
  }
  b.pass = b.diff === 0 && b.batchDiff === 0 && b.nanRef > 0 && b.refusedWithoutFlag === b.models && b.refusedStringKey === b.models && b.nodeRefused === b.models;
  res.b = b;
}

// ------------------------------------------------------------------ c: one C layer with NaN / Inf weights (nnx_test mlplayer)
function layerCases() {
  const r = new G.Rng(1205);
  const cases = [];
  const BAD = [NaN, Infinity, -Infinity];
  const NIN = [1, 2, 3, 8, 9, 33, 100, 462], NOUT = [1, 3, 5, 8, 9, 21, 64], KS = [1, 2, 3, 4, 5, 7, 8, 9, 13];
  for (let c = 0; c < 72; c++) {
    const nin = NIN[c % NIN.length], nout = NOUT[(c * 3) % NOUT.length], K = KS[(c * 5) % KS.length], hasB = c % 5 !== 4;
    const W = new Float32Array(nout * nin), b = new Float32Array(nout);
    for (let k = 0; k < W.length; k++) W[k] = c % 6 === 2 && r.chance(0.3) ? -0 : r.gauss() / Math.sqrt(nin);
    for (let i = 0; i < nout; i++) b[i] = c % 3 === 0 ? -0 : 0.5 * r.gauss();
    const bad = c % 4 !== 3 ? [r.int(0, nin - 1), r.int(0, nin - 1)] : []; // a quarter of the cases: finite weights (skipping on)
    for (const j of bad) for (let i = 0; i < nout; i++) if (r.chance(0.5)) W[i * nin + j] = BAD[r.int(0, 2)];
    const X = new Float32Array(K * nin);
    for (let k = 0; k < K; k++) {
      const x = rowOf(r, nin, KINDS[(k + c) % KINDS.length]);
      if (k % 2 === 0) for (const j of bad) x[j] = k % 4 ? 0 : -0;
      X.set(x, k * nin);
    }
    cases.push({ nin, nout, K, hasB, W, b, X });
  }
  // crafted: break8 / break13 (bias -0, a full union from disjoint rows, then a zero row: the full order gives +0), break12
  // (an Inf weight on a zero input: the full order gives NaN)
  {
    const nin = 3, nout = 2, K = 4, W = Float32Array.from([1, 1, 1, 2, 2, 2]), b = Float32Array.from([-0, -0]);
    cases.push({ nin, nout, K, hasB: true, W, b, X: Float32Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]), crafted: 'fix0' });
    cases.push({ nin: 4, nout: 1, K: 5, hasB: true, W: Float32Array.from([Infinity, 1, 2, 3]), b: Float32Array.from([1]), X: Float32Array.from([0, 1, 1, 1, 0, 0, 1, 0, -0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1]), crafted: 'inf' });
  }
  // crafted (review of the 2026-11-05 speed change, L1): break13 under the production choice (mode 1). The fix0 case above is
  // narrow (os <= 32: mode 1 goes row by row through mlp_lin); this one is wide (os 40) and takes the block rule: 3 rows with
  // disjoint supports covering all 132 inputs (U = nin), then a zero row, bias -0; U = sum of nz picks the row path, and break13
  // then leaves the zero row's -0 (full order: +0)
  {
    const nin = 132, nout = 40, K = 4, W = new Float32Array(nout * nin), b = new Float32Array(nout).fill(-0), X = new Float32Array(K * nin);
    for (let i = 0; i < nout; i++) for (let j = 0; j < nin; j++) W[i * nin + j] = 1 + ((i + j) % 3);
    for (let j = 0; j < nin; j++) X[(j % 3) * nin + j] = 1;
    cases.push({ nin, nout, K, hasB: true, W, b, X, crafted: 'fixw' });
  }
  return cases;
}
function layerRef(cs) {
  const Y = new Float64Array(cs.K * cs.nout);
  for (let k = 0; k < cs.K; k++) for (let i = 0; i < cs.nout; i++) {
    let s = cs.hasB ? cs.b[i] : 0;
    for (let j = 0; j < cs.nin; j++) s += cs.W[i * cs.nin + j] * cs.X[k * cs.nin + j];
    Y[k * cs.nout + i] = s;
  }
  return Y;
}
function partC(res) {
  const cases = layerCases();
  const dir = path.join(TMP, 'layer');
  fs.mkdirSync(dir, { recursive: true });
  cases.forEach((cs, c) => {
    const parts = [Buffer.from(Int32Array.from([cs.nin, cs.nout, cs.K, cs.hasB ? 1 : 0]).buffer), Buffer.from(cs.W.buffer)];
    if (cs.hasB) parts.push(Buffer.from(cs.b.buffer));
    parts.push(Buffer.from(cs.X.buffer));
    fs.writeFileSync(path.join(dir, `c${c}.bin`), Buffer.concat(parts));
  });
  const refs = cases.map(layerRef);
  const c = { cases: cases.length, nonfiniteCases: cases.filter((cs) => cs.W.some((v) => !Number.isFinite(v))).length, refNaN: refs.filter((Y) => Y.some((v) => v !== v)).length, builds: {}, breaks: {} };
  const builds = ['neon', 'port', 'neon_O0', 'port_O0', 'contract_fast', 'port_contract_fast', 'unsafe_assoc', 'unsafe_port_assoc', 'trace', 'mb_union', 'mb_rows', 'mb_union_port', 'mb_rows_port', 'asan', 'asan_port']
    .concat(ROSETTA ? ['x86_64', 'x86_64_fma_fast', 'x86_64_fpfast'] : []);
  const run = (v) => {
    const r = { values: 0, diff: 0, byMode: [0, 0, 0, 0], errors: 0, craftedDiff: {} };
    cases.forEach((cs, i) => {
      const out = path.join(dir, `c${i}.${v}.f64`);
      const [cmd, a] = drvCmd(v, ['mlplayer', path.join(dir, `c${i}.bin`), out]);
      const p = cp.spawnSync(cmd, a);
      if (p.status !== 0) { r.errors++; return; }
      const b = fs.readFileSync(out);
      fs.rmSync(out, { force: true });
      const Y = new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
      const n = cs.K * cs.nout;
      for (let mode = 0; mode < 4; mode++) {
        const d = S.diffCount(Y.subarray(mode * n, (mode + 1) * n), refs[i]);
        r.values += n; r.diff += d; r.byMode[mode] += d;
        if (cs.crafted) r.craftedDiff[cs.crafted + mode] = d;
      }
    });
    return r;
  };
  for (const v of builds) c.builds[v] = run(v);
  for (const v of BREAKS) { const r = run(v); c.breaks[v] = Object.assign(r, { caught: r.diff > 0 }); }
  c.pass = Object.values(c.builds).every((r) => r.diff === 0 && r.errors === 0 && r.values > 0) && Object.values(c.breaks).every((r) => r.caught && r.errors === 0) &&
    c.nonfiniteCases >= 40 && c.refNaN > 0 &&
    c.breaks.break13.craftedDiff.fix03 > 0 && c.breaks.break13.craftedDiff.fixw1 > 0 && c.breaks.break12.craftedDiff.inf0 > 0 && c.breaks.break8.craftedDiff.fix00 > 0;
  res.c = c;
}

// ------------------------------------------------------------------ d: C = JS (T2 way) with batch items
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
function writeItems(models, sub) {
  const dir = path.join(TMP, sub);
  fs.mkdirSync(dir, { recursive: true });
  const items = [];
  for (const M of models) {
    const base = path.join(dir, `m${M.i}`);
    fs.writeFileSync(base + '.json', M.json);
    fs.writeFileSync(base + '.bin', M.bin);
    fs.writeFileSync(base + '.in.f32', Buffer.from(cat(M.rowsX).buffer));
    const K = M.rowsX.length;
    const it = { model: base + '.json', in: base + '.in.f32', contexts: K, k: [], single: 1, rows: M.list, batch: [1, 2, 3, 4, 5, 7, 8, 16, K], bpad: M.i % 2 ? 3 : 0 };
    items.push(it);
    fs.writeFileSync(base + 'e.json', M.json);
    items.push(Object.assign({}, it, { model: base + 'e.json', rows: [], batch: [4, 3], bpad: 1 }));
  }
  return items;
}
async function partD(models, res) {
  const { runItem } = require('./lib/run-js-seg.js');
  const items = writeItems(models, 'd');
  const segOf = (it, who) => it.model.replace(/\.json$/, `.${who}.seg`);
  for (const it of items) { runItem(Object.assign({}, it, { out: segOf(it, 'js') }), false); runItem(Object.assign({}, it, { out: segOf(it, 'jsnt'), trace: 0 }), false); }
  const d = { items: items.length, variants: {}, breaks: {}, jsNoTrace: { values: 0, diff: 0 } };
  for (const it of items) { const r = S.compare(S.readSegs(segOf(it, 'js')), S.readSegs(segOf(it, 'jsnt'))); d.jsNoTrace.values += r.values; d.jsNoTrace.diff += r.diff + r.structure; }
  const runVariant = async (v) => {
    const chunks = Array.from({ length: Math.max(1, Math.min(WORKERS, 4)) }, () => []);
    items.forEach((it, i) => chunks[i % chunks.length].push(Object.assign({}, it, { out: segOf(it, v) })));
    const cmds = chunks.map((ch, w) => { const jf = path.join(TMP, `job-d-${v}-${w}.json`); fs.writeFileSync(jf, JSON.stringify({ items: ch })); const [c, a] = drvCmd(v, ['run', jf]); return [c, ...a]; });
    const rr = await runPool(cmds, chunks.length);
    const tot = { values: 0, diff: 0, traces: 0, traceDiff: 0, structure: 0, errors: 0, exit: rr.map((x) => x.code), bad: [] };
    items.forEach((it, i) => {
      const fa = segOf(it, 'js'), fb = segOf(it, v);
      if (!fs.existsSync(fb) || JSON.parse(fs.readFileSync(fb + '.json', 'utf8')).error) { tot.errors++; return; }
      const r = S.compare(S.readSegs(fa), S.readSegs(fb));
      for (const k of ['values', 'diff', 'traces', 'traceDiff', 'structure']) tot[k] += r[k];
      if ((r.diff || r.traceDiff || r.structure) && tot.bad.length < 8) tot.bad.push({ i, diff: r.diff, traceDiff: r.traceDiff, structure: r.structure, first: r.firstDiff });
      if (!KEEP) { fs.rmSync(fb, { force: true }); fs.rmSync(fb + '.json', { force: true }); }
    });
    return tot;
  };
  for (const v of VARIANTS.concat(X86)) { d.variants[v] = await runVariant(v); console.log('d', v, JSON.stringify(Object.assign({}, d.variants[v], { bad: d.variants[v].bad.length }))); }
  for (const v of BREAKS) { const r = await runVariant(v); d.breaks[v] = { traceDiff: r.traceDiff, diff: r.diff, caught: r.traceDiff + r.diff > 0 }; console.log('d', v, JSON.stringify(d.breaks[v])); }
  d.breaks.break12.note = 'reported only: these models have finite weights, so skipping regardless of them changes nothing (c catches break12)';
  const traceVars = VARIANTS.concat(X86).filter((v) => v.includes('trace'));
  d.pass = Object.values(d.variants).every((t) => t.diff === 0 && t.traceDiff === 0 && t.structure === 0 && t.errors === 0 && t.values > 0 && t.exit.every((e) => e === 0)) &&
    traceVars.every((v) => d.variants[v].traces > 0) && d.jsNoTrace.diff === 0 && d.jsNoTrace.values > 0 && d.breaks.break8.caught && d.breaks.break13.caught;
  res.d = d;
}

// ------------------------------------------------------------------ e: the Node addon
function partE(models, res) {
  const NN = require('../node');
  const e = { models: 0, rows: 0, diff: 0, traceDiff: 0, edges: { checks: 0, failed: 0, bad: [] } };
  const chk = (name, ok) => { e.edges.checks++; if (!ok) { e.edges.failed++; if (e.edges.bad.length < 12) e.edges.bad.push(name); } };
  const code = (f) => { try { f(); return 'none'; } catch (x) { return x.code || 'JS:' + String(x.message).slice(0, 60); } };
  for (const M of models) {
    const j = NNX.load(M.json, M.bin), n = NN.load(M.json, M.bin), nt = NN.load(M.json, M.bin, { trace: true }), jt = NNX.load(M.json, M.bin, { trace: true });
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
    if (M.i % 6 !== 0) continue;
    // API edges (both sides)
    const want = j.forwardBatch(X, K);
    for (const [label, m] of [['js', j], ['native', n]]) {
      { const buf = new Float32Array(K * Math.max(nI, nO) + 8); buf.set(X.subarray(0, K * nI), 3); const Y = m.forwardBatch(buf, K, { offset: 3, out: buf.subarray(0, K * nO) }); chk(`${label} X overlaps out`, sameF(Y.subarray(0, K * nO), want)); }
      { const Y = new Float32Array(K * nO).fill(-7); m.forwardBatch(X, K, { out: Y, rows: [] }); chk(`${label} rows []`, Y.every((v) => v === -7)); }
      { const Y = new Float32Array(K * nO).fill(-7); m.forwardBatch(X, K, { out: Y, rows: new Int32Array(0) }); chk(`${label} rows Int32Array(0)`, Y.every((v) => v === -7)); }
      chk(`${label} K 0`, code(() => m.forwardBatch(X, 0)) === 'E_ARG');
      chk(`${label} K 1.5`, code(() => m.forwardBatch(X, 1.5)) === 'E_ARG');
      chk(`${label} stride < nIn`, code(() => m.forwardBatch(X, 1, { stride: nI - 1 })) === 'E_ARG');
      chk(`${label} X too short`, code(() => m.forwardBatch(X, K + 1)) === 'E_ARG');
      chk(`${label} offset`, code(() => m.forwardBatch(X, K, { offset: 1 })) === 'E_ARG');
      chk(`${label} out too short`, code(() => m.forwardBatch(X, K, { out: new Float32Array(K * nO - 1) })) === 'E_ARG');
      chk(`${label} rows out of range`, code(() => m.forwardBatch(X, K, { rows: [nO] })) === 'E_ARG');
      chk(`${label} X not Float32Array`, code(() => m.forwardBatch(Array.from(X), K)) === 'E_ARG');
    }
    // the low-level addon call refuses Y overlapping X or the model's memory, rows overlapping Y (E_ARG)
    const A = NN._addon(), h = A.pack(M.json, M.bin, 0);
    { const buf = new Float32Array(K * (nI + nO)); chk('addon mlpBatch Y overlaps X', code(() => A.mlpBatch(h, buf.subarray(0, K * nI), K, nI, 0, buf.subarray(K * nI - 1), null)) === 'E_ARG'); }
    chk('addon mlpBatch Y overlaps the model', code(() => A.mlpBatch(h, X, 1, nI, 0, new Float32Array(h, 0, nO), null)) === 'E_ARG');
    { const buf = new Float32Array(K * nO + 2); chk('addon mlpBatch rows overlap Y', code(() => A.mlpBatch(h, X, K, nI, 0, buf.subarray(0, K * nO), new Int32Array(buf.buffer, 0, 1))) === 'E_ARG'); }
    chk('addon mlpBatch ok', code(() => A.mlpBatch(h, X, K, nI, 0, new Float32Array(K * nO), null)) === 'none');
  }
  // a transformer model refuses forwardBatch (E_STATE) on both sides
  {
    const c = G.genTfm(new G.Rng(5), 1);
    const lay = NNX.layoutOf(Object.assign({}, c, { weights: placeholder }));
    const b = NNX.buildModel(c, G.weights(new G.Rng(6), lay), { embed: true });
    chk('js tfm forwardBatch', code(() => NNX.load(b.json).forwardBatch(new Float32Array(10), 1)) === 'E_STATE');
    chk('native tfm forwardBatch', code(() => NN.load(b.json).forwardBatch(new Float32Array(10), 1)) === 'E_STATE');
  }
  e.pass = e.diff === 0 && e.traceDiff === 0 && e.edges.failed === 0 && e.rows > 0;
  res.e = e;
}

// ------------------------------------------------------------------ f: the Wizard MLP nets
function wizardWorker(w, W, jobsFile, outFile) {
  const OLD = require(path.join(TMP, 'ref-1.2.0-tfm.js'));
  const NN = require('../node');
  const POS = require('../../common/wizard/positions.js');
  const P = POS.get({});
  const jobs = JSON.parse(fs.readFileSync(jobsFile, 'utf8'));
  const out = [];
  for (let ji = w; ji < jobs.length; ji += W) {
    const job = jobs[ji];
    const r = { file: job.file, rows: 0, oldDiff: 0, batchDiff: 0, nodeDiff: 0 };
    try {
      const m = NNX.loadFile(job.nnx), o = OLD.loadFile(job.nnx), n = NN.loadFile(job.nnx);
      const slot = (m.config.app && m.config.app.wizard && m.config.app.wizard.slot) || 'play';
      const src = slot === 'bid' ? P.bids : slot === 'trump' ? P.trumps : P.plays;
      const xs = [];
      for (let q = 0; xs.length < WIZ_ROWS && q < src.length; q++) for (const x of src[(q * 7919 + ji) % src.length].xs) if (xs.length < WIZ_ROWS) xs.push(x.subarray(0, m.nIn));
      const K = xs.length, nO = m.nOut, X = cat(xs);
      const single = xs.map((x) => m.forward(x));
      r.rows = K;
      xs.forEach((x, k) => { if (!sameF(o.forward(x), single[k])) r.oldDiff++; if (!sameF(n.forward(x), single[k])) r.nodeDiff++; });
      for (const B of [4, 7, K]) {
        const Y = new Float32Array(K * nO), YN = new Float32Array(K * nO);
        for (let k0 = 0; k0 < K; k0 += B) { const R = Math.min(B, K - k0); m.forwardBatch(X, R, { offset: k0 * m.nIn, out: Y.subarray(k0 * nO) }); n.forwardBatch(X, R, { offset: k0 * m.nIn, out: YN.subarray(k0 * nO) }); }
        for (let k = 0; k < K; k++) { if (!sameF(Y.subarray(k * nO, (k + 1) * nO), single[k])) r.batchDiff++; if (!sameF(YN.subarray(k * nO, (k + 1) * nO), single[k])) r.nodeDiff++; }
      }
      if (ji % 3 === 0) { // C via nnx_test run with batch (a third of the nets)
        const base = path.join(TMP, 'f', `n${ji}`);
        fs.writeFileSync(base + '.in.f32', Buffer.from(X.buffer));
        r.item = { model: job.nnx, in: base + '.in.f32', contexts: K, k: [], single: 1, batch: [4, 5, K], bpad: ji % 2, trace: 0 };
      }
    } catch (e) { r.error = String(e.stack || e); } // the full text: partF scrubs it, then cuts it
    out.push(r);
  }
  fs.writeFileSync(outFile, JSON.stringify(out));
}
async function partF(res) {
  const nets = PT.t4Nets(); // null without WIZARD_ROOT; with it a missing cache is an error (run T4 first)
  if (!nets) {
    res.f = PT.partSkipped(PT.REASONS.wizard, [`${PT.T4_NETS} and common/tmp/t4/convert.json (made by T4 from $WIZARD_ROOT)`, '$WIZARD_ROOT/src (positions, common/wizard/positions.js)']);
    return;
  }
  const conv = path.join(path.dirname(nets), 'convert.json');
  const f = { nets: 0, rows: 0, oldDiff: 0, batchDiff: 0, nodeDiff: 0, errors: 0, c: {} };
  if (!fs.existsSync(conv)) throw new Error('WIZARD_ROOT is set but common/tmp/t4/convert.json (made by T4, t4_wizard.js) is missing: run T4 first');
  // each net from this tree's cache (convert.json holds the path T4 wrote it to)
  const jobs = JSON.parse(fs.readFileSync(conv, 'utf8')).filter((e) => e.ok && e.kind === 'mlp').map((e) => ({ file: e.file, nnx: path.join(nets, path.basename(e.out)) }));
  // the positions cache (common/tmp/positions) made once here: workers that make a cold cache at the same time can read a half-written one
  require('../../common/wizard/positions.js').get({});
  fs.mkdirSync(path.join(TMP, 'f'), { recursive: true });
  const jf = path.join(TMP, 'f', 'jobs.json');
  fs.writeFileSync(jf, JSON.stringify(jobs));
  const outs = Array.from({ length: WORKERS }, (_, w) => path.join(TMP, 'f', `res-${w}.json`));
  const rr = await runPool(outs.map((o, w) => [process.execPath, __filename, '--wizard-worker', String(w), String(WORKERS), jf, o, '--wizard-rows', String(WIZ_ROWS)]), WORKERS);
  if (rr.some((x) => x.code !== 0)) f.workerErrors = rr.filter((x) => x.code !== 0).map((x) => x.err);
  const all = [].concat(...outs.map((o) => (fs.existsSync(o) ? JSON.parse(fs.readFileSync(o, 'utf8')) : [])));
  for (const r of all) { f.nets++; f.rows += r.rows; f.oldDiff += r.oldDiff; f.batchDiff += r.batchDiff; f.nodeDiff += r.nodeDiff; if (r.error) { f.errors++; if (!f.firstError) f.firstError = PT.scrub(r.error).slice(0, 400); } }
  const items = all.filter((r) => r.item).map((r) => r.item);
  const { runItem } = require('./lib/run-js-seg.js');
  const segOf = (it, who) => it.in.replace(/\.in\.f32$/, `.${who}.seg`);
  for (const it of items) runItem(Object.assign({}, it, { out: segOf(it, 'js') }), false);
  for (const v of ['neon', 'port', 'mb_union', 'mb_rows']) {
    const chunks = Array.from({ length: WORKERS }, () => []);
    items.forEach((it, i) => chunks[i % WORKERS].push(Object.assign({}, it, { out: segOf(it, v) })));
    const cmds = chunks.filter((ch) => ch.length).map((ch, w) => { const j = path.join(TMP, 'f', `job-${v}-${w}.json`); fs.writeFileSync(j, JSON.stringify({ items: ch })); return [path.join(ROOT, 'tests/build', v, 'nnx_test'), 'run', j]; });
    const rr2 = await runPool(cmds, WORKERS);
    const t = { items: items.length, values: 0, diff: 0, structure: 0, errors: 0, exit: rr2.map((x) => x.code) };
    for (const it of items) {
      const fb = segOf(it, v);
      if (!fs.existsSync(fb)) { t.errors++; continue; }
      const r = S.compare(S.readSegs(segOf(it, 'js')), S.readSegs(fb));
      t.values += r.values; t.diff += r.diff; t.structure += r.structure;
      if (!KEEP) { fs.rmSync(fb, { force: true }); fs.rmSync(fb + '.json', { force: true }); }
    }
    f.c[v] = t;
  }
  f.pass = f.nets >= 100 && f.errors === 0 && !f.workerErrors && f.oldDiff === 0 && f.batchDiff === 0 && f.nodeDiff === 0 && f.rows > 0 &&
    Object.values(f.c).every((t) => t.diff === 0 && t.structure === 0 && t.errors === 0 && t.values > 0 && t.exit.every((e) => e === 0));
  res.f = f;
}

// ------------------------------------------------------------------ g: JS mutants
const MUTANTS = {
  noFix0: ['    return s === 0 && negZero(s0) ? fix0(W, row, h, o, nin, s0) : s;', '    return s;'],
  fixWrongZero: ['const negZero = (v) => v === 0 && 1 / v < 0;', 'const negZero = (v) => v === 0 && 1 / v > 0;'],
  skipNonFinite: ['    if (!finite) { MS.dense++; return -1; }\n', ''],
  unionNoFix0: ['const fx = U < nin && negZero(bi);', 'const fx = false;'],
  unionFirstRow: ['if (h[o0 + j] !== 0 || h[o1 + j] !== 0 || h[o2 + j] !== 0 || h[o3 + j] !== 0) uidx[U++] = j;', 'if (h[o0 + j] !== 0) uidx[U++] = j;'],
};
function partG(models, nfm, res) {
  const src = fs.readFileSync(path.join(ROOT, 'js/tfm.js'), 'utf8');
  const g = {};
  for (const [name, [from, to]] of Object.entries(MUTANTS)) {
    const r = { applied: src.split(from).length === 2, diff: 0 };
    if (r.applied) {
      const M = jsCopy(src.replace(from, to), `mut-${name}.js`);
      for (const mm of models) {
        const m = M.load(mm.json, mm.bin, { _noSelfTest: true });
        const K = mm.rowsX.length, X = cat(mm.rowsX), nI = m.nIn, nO = m.nOut;
        const Y = m.forwardBatch(X, K);
        for (let k = 0; k < K; k++) {
          const want = refForward(mm.cfg, mm.T, X.subarray(k * nI, (k + 1) * nI));
          if (!sameF(m.forward(X.subarray(k * nI, (k + 1) * nI)), want)) r.diff++;
          if (!sameF(Y.subarray(k * nO, (k + 1) * nO), want)) r.diff++;
        }
      }
      for (const mm of nfm) {
        const m = M.load(mm.json, undefined, { _noSelfTest: true, [M._allowNonFinite]: true });
        for (const x of mm.rowsX) if (!sameF(m.forward(x), refForward(mm.cfg, mm.T, x))) r.diff++;
      }
    }
    r.caught = r.applied && r.diff > 0;
    g[name] = r;
  }
  g.pass = Object.values(g).every((r) => r.caught);
  res.g = g;
}

// ------------------------------------------------------------------ main
async function main() {
  const t0 = Date.now();
  fs.rmSync(TMP, { recursive: true, force: true });
  fs.mkdirSync(TMP, { recursive: true });
  const res = { ref: REF, rosetta: ROSETTA };
  const refText = RF.refBytes('T12', REF, 'tfm/js/tfm.js', REF_SHA256).toString('utf8'); // missing or changed: an error naming the file
  const refSha = require('crypto').createHash('sha256').update(refText, 'utf8').digest('hex');
  if (refSha !== REF_SHA256) throw new Error(`T12: js/tfm.js ${REF} has sha256 ${refSha}, expected ${REF_SHA256}`);
  res.refSha256 = refSha;
  const OLD = jsCopy(refText, 'ref-1.2.0-tfm.js');
  const models = buildAll(modelSpecs());
  const nfm = nonfiniteModels();
  let t = Date.now();
  partA(models, OLD, res); res.a.seconds = (Date.now() - t) / 1000; console.log('a', JSON.stringify(Object.assign({}, res.a, { bad: res.a.bad.length })));
  t = Date.now(); partB(nfm, res); res.b.seconds = (Date.now() - t) / 1000; console.log('b', JSON.stringify(res.b));
  t = Date.now(); partC(res); res.c.seconds = (Date.now() - t) / 1000; console.log('c', JSON.stringify({ pass: res.c.pass, breaks: res.c.breaks }));
  t = Date.now(); await partD(models, res); res.d.seconds = (Date.now() - t) / 1000; console.log('d', JSON.stringify({ pass: res.d.pass, breaks: res.d.breaks, jsNoTrace: res.d.jsNoTrace }));
  t = Date.now(); partE(models, res); res.e.seconds = (Date.now() - t) / 1000; console.log('e', JSON.stringify(res.e));
  t = Date.now(); await partF(res); if (!PT.isPartSkipped(res.f)) res.f.seconds = (Date.now() - t) / 1000; console.log('f', JSON.stringify(res.f));
  t = Date.now(); partG(models, nfm, res); res.g.seconds = (Date.now() - t) / 1000; console.log('g', JSON.stringify(res.g));
  res.seconds = Math.round((Date.now() - t0) / 1000);
  res.skippedParts = PT.skippedParts(res);
  res.pass = ['a', 'b', 'c', 'd', 'e', 'f', 'g'].every((k) => res[k] && (res[k].pass || PT.isPartSkipped(res[k])));
  if (res.pass && !KEEP) fs.rmSync(TMP, { recursive: true, force: true });
  PT.writeJson(path.join(PT.OUT, 't12_mlp.json'), res);
  console.log(JSON.stringify({ pass: res.pass, seconds: res.seconds }));
  process.exitCode = res.pass ? 0 : 1;
}

if (args[0] === '--wizard-worker') wizardWorker(Number(args[1]), Number(args[2]), args[3], args[4]);
else main().catch((e) => { console.error(e); process.exitCode = 1; });
