// T6 (DESIGN.md §8) and the JS side of the trace (appendix A).
// Determinism: the same outputs (sha256 of all float32 bits) for: a second pass, reversed model order, interleaved models,
// single cand vs candBatch, Context reuse, models loaded with trace on, reload after GC, and two worker threads at once.
// Trace: deterministic; candBatch traces == single cand traces; the 'list' mode's items mix to the same sum; and two deliberate
// double-level changes in a copy of tfm.js (LayerNorm ((x-mu)*r)*g -> (x-mu)*(r*g); u's bias added last) change the trace on
// (nearly) every call while the float32 outputs (nearly) never change -- the reason the C = JS test compares traces.
// Usage: node --expose-gc tests/t6_determinism.js   -> ../common/tests/out/t6_determinism.json
//   (without --expose-gc the part afterGcReload is skipped: "not supported by this runtime")
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');
const NNX = require('../js/tfm.js');
const G = require('../../common/tools/gen-random.js');
const PT = require('../../common/tests/lib/portable.js');
const ROOT = path.resolve(__dirname, '..');
const REAL_NETS = ['runs__v5-tfm-full__nextjs__nets__N-C1F.json', 'runs__v5-tfm-full__nextjs__nets__bid4-kv-L3.json', 'runs__tfm-online__run2__lanes__3p__snapshots__v42__play.json'];

function makeModels() {
  const r = new G.Rng(606);
  const cfgs = G.configs(66, 24);
  const models = [];
  for (const c of cfgs) {
    const lay = NNX.layoutOf(Object.assign({}, c, { weights: { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] } }));
    const b = NNX.buildModel(c, G.weights(r, lay), { file: 'm.bin' });
    const isMlp = c.kind === 'mlp';
    const m0 = NNX.load(b.json, b.bin);
    const inputs = [];
    for (let q = 0; q < 3; q++) {
      if (isMlp) inputs.push({ x: G.inputs(r, m0.nIn, q % 2 ? 'gauss' : 'wizard') });
      else inputs.push({ x: G.inputs(r, m0.ctxDim, q % 2 ? 'gauss' : 'wizard'), X: m0.hasCand ? G.inputs(r, 5 * m0.candDim, 'gauss') : null, K: 5 });
    }
    models.push({ json: b.json, bin: b.bin, inputs });
  }
  // real nets from T4's cache: none without WIZARD_ROOT (the part realNets is skipped), all three required with it
  const dir = PT.t4Nets();
  for (const n of dir ? REAL_NETS : []) {
    const f = path.join(dir, n);
    if (!fs.existsSync(f)) throw new Error(`WIZARD_ROOT is set but ${PT.T4_NETS}/${n} (made by T4, t4_wizard.js) is missing`);
    const json = fs.readFileSync(f, 'utf8');
    const bin = new Uint8Array(fs.readFileSync(f.replace(/\.json$/, '.bin')));
    const m0 = NNX.load(json, bin);
    const inputs = [];
    for (let q = 0; q < 2; q++) inputs.push({ x: G.inputs(r, m0.ctxDim, 'wizard'), X: G.inputs(r, 6 * m0.candDim, 'wizard'), K: 6 });
    models.push({ json, bin, inputs, real: n });
  }
  return models;
}

// all outputs of one model for its inputs, as one sha256 (mode: 'batch' | 'single' | 'reuse')
function runOne(m, spec, mode) {
  const h = crypto.createHash('sha256');
  const put = (a) => h.update(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
  let reuse = null;
  for (const inp of spec.inputs) {
    if (m.kind === 'mlp') { put(m.forward(inp.x)); continue; }
    const c = mode === 'reuse' ? (reuse = m.context(inp.x, reuse)) : m.context(inp.x);
    if (c.out) put(c.out);
    if (c.u) put(c.u);
    for (let l = 0; l < c.K.length; l++) { put(c.K[l]); put(c.V[l]); }
    if (!m.hasCand) continue;
    if (mode === 'single') for (let k = 0; k < inp.K; k++) put(m.cand(c, inp.X.subarray(k * m.candDim, (k + 1) * m.candDim)));
    else put(m.candBatch(c, inp.X, inp.K));
  }
  return h.digest('hex');
}

function allShas(specs, order, opts, mode) {
  const out = new Array(specs.length);
  const ms = specs.map((s) => NNX.load(s.json, s.bin, opts));
  for (const i of order) out[i] = runOne(ms[i], specs[i], mode);
  return out;
}

if (!isMainThread) {
  const specs = workerData.specs.map((s) => ({ json: s.json, bin: new Uint8Array(s.bin), inputs: s.inputs.map((q) => ({ x: new Float32Array(q.x), X: q.X ? new Float32Array(q.X) : null, K: q.K })) }));
  parentPort.postMessage(allShas(specs, specs.map((_, i) => i), {}, 'batch'));
} else {
  (async function main() {
    const t0 = Date.now();
    const specs = makeModels();
    const idx = specs.map((_, i) => i);
    const base = allShas(specs, idx, {}, 'batch');
    const res = { models: specs.length, realNets: PT.wizardRoot() ? specs.filter((s) => s.real).map((s) => s.real)
      : PT.partSkipped(PT.REASONS.wizard, REAL_NETS.map((n) => `${PT.T4_NETS}/${n} (made by T4 from $WIZARD_ROOT)`)) };
    const cmp = (name, shas) => { res[name] = shas.every((s, i) => s === base[i]); };
    cmp('secondPass', allShas(specs, idx, {}, 'batch'));
    cmp('reversedOrder', allShas(specs, idx.slice().reverse(), {}, 'batch'));
    cmp('singleVsBatch', allShas(specs, idx, {}, 'single'));
    cmp('contextReuse', allShas(specs, idx, {}, 'reuse'));
    cmp('traceOnSameOutputs', allShas(specs, idx, { trace: true }, 'batch'));
    // interleaved: all contexts of all models first, then all candidates (models' scratch buffers interleave)
    {
      const ms = specs.map((s) => NNX.load(s.json, s.bin));
      const ctxs = specs.map((s, i) => (ms[i].kind === 'mlp' ? null : s.inputs.map((q) => ms[i].context(q.x))));
      const shas = specs.map((s, i) => {
        const m = ms[i], h = crypto.createHash('sha256');
        const put = (a) => h.update(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
        s.inputs.forEach((q, j) => {
          if (m.kind === 'mlp') { put(m.forward(q.x)); return; }
          const c = ctxs[i][j];
          if (c.out) put(c.out);
          if (c.u) put(c.u);
          for (let l = 0; l < c.K.length; l++) { put(c.K[l]); put(c.V[l]); }
          if (m.hasCand) put(m.candBatch(c, q.X, q.K));
        });
        return h.digest('hex');
      });
      cmp('interleaved', shas);
    }
    if (global.gc) { global.gc(); cmp('afterGcReload', allShas(specs, idx, {}, 'batch')); } else res.afterGcReload = PT.partSkipped(PT.REASONS.noRuntime, ['node --expose-gc']);
    // two worker threads at the same time
    const wspecs = specs.map((s) => ({ json: s.json, bin: Array.from(s.bin), inputs: s.inputs.map((q) => ({ x: Array.from(q.x), X: q.X ? Array.from(q.X) : null, K: q.K })) }));
    const ws = await Promise.all([0, 1].map(() => new Promise((ok, bad) => { const w = new Worker(__filename, { workerData: { specs: wspecs } }); w.on('message', ok); w.on('error', bad); })));
    res.workerThreads = ws.every((shas) => shas.every((s, i) => s === base[i]));
    // ---- trace
    const tr = { calls: 0, deterministic: true, batchEqualsSingle: true, listSumMatches: true };
    for (const s of specs) {
      const a = NNX.load(s.json, s.bin, { trace: true }), b = NNX.load(s.json, s.bin, { trace: 'list' });
      for (const q of s.inputs) {
        tr.calls++;
        if (a.kind === 'mlp') {
          a.forward(q.x); const t1 = a.lastTrace; a.forward(q.x);
          if (a.lastTrace !== t1) tr.deterministic = false;
          b.forward(q.x);
          if (b.lastTrace !== t1) tr.deterministic = false;
          continue;
        }
        const c1 = a.context(q.x), c2 = a.context(q.x), c3 = b.context(q.x);
        if (c1.trace !== c2.trace || c1.trace !== c3.trace) tr.deterministic = false;
        let sum = 0n;
        for (const [id, bits] of c3.traceList) sum = (sum + NNX._smix(id ^ NNX._smix(bits))) & ((1n << 64n) - 1n);
        if (sum !== c3.trace) tr.listSumMatches = false;
        if (!a.hasCand) continue;
        a.candBatch(c1, q.X, q.K);
        const bt = a.lastTraces.slice();
        for (let k = 0; k < q.K; k++) { a.cand(c1, q.X.subarray(k * a.candDim, (k + 1) * a.candDim)); if (a.lastTrace !== bt[k]) tr.batchEqualsSingle = false; }
      }
    }
    res.trace = tr;
    // ---- deliberate double-level changes (in a copy of tfm.js under tmp/): does the trace see them, do the outputs?
    const src = fs.readFileSync(path.join(ROOT, 'js/tfm.js'), 'utf8').replace(/require\('\.\.\/exp\//g, `require('${path.join(ROOT, 'exp')}/`).replace(/require\('\.\.\/\.\.\/common\/rsilu\//g, `require('${path.join(ROOT, '..', 'common', 'rsilu')}/`).replace("require('./sha256.js')", `require('${path.join(ROOT, 'js/sha256.js')}')`);
    const variants = {
      lnOrder: ['const val = (x[xo + i] - mu) * r * g[i] + b[i];', 'const val = (x[xo + i] - mu) * (r * g[i]) + b[i];'],
      uBiasLast: ['            let s = bc[i];\n            const row = i * d;\n            for (let j = 0; j < d; j++) s += Wp[row + j] * m[j];', '            let s = 0;\n            const row = i * d;\n            for (let j = 0; j < d; j++) s += Wp[row + j] * m[j];\n            s = bc[i] + s;'],
    };
    res.negativeControls = {};
    fs.mkdirSync(path.join(ROOT, 'tmp'), { recursive: true });
    for (const [name, [a, b]] of Object.entries(variants)) {
      if (src.split(a).length !== 2) { res.negativeControls[name] = 'anchor not found'; continue; }
      const f = path.join(ROOT, 'tmp', `tfm-${name}.js`);
      fs.writeFileSync(f, src.replace(a, b));
      delete require.cache[f];
      const B = require(f);
      // per call: did any traced double change (the two 'list' traces differ), did the trace sum change, did a float32 output change
      const st = { calls: 0, doublesChanged: 0, traceChanged: 0, traceMissed: 0, outputChanged: 0 };
      const listsDiffer = (A, B) => A.length !== B.length || A.some((e, i) => e[0] !== B[i][0] || e[1] !== B[i][1]);
      const bytesDiffer = (u, v) => Buffer.compare(Buffer.from(u.buffer, u.byteOffset, u.byteLength), Buffer.from(v.buffer, v.byteOffset, v.byteLength)) !== 0;
      for (const s of specs) {
        const ma = NNX.load(s.json, s.bin, { trace: 'list' }), mb = B.load(s.json, s.bin, { trace: 'list' });
        if (ma.kind === 'mlp' || (name === 'uBiasLast' && !ma.pooled)) continue;
        for (const q of s.inputs) {
          const ca = ma.context(q.x), cb = mb.context(q.x);
          st.calls++;
          const dbl = listsDiffer(ca.traceList, cb.traceList);
          if (dbl) st.doublesChanged++;
          if (ca.trace !== cb.trace) st.traceChanged++;
          if (dbl && ca.trace === cb.trace) st.traceMissed++;
          let outDiff = !!ca.out && bytesDiffer(ca.out, cb.out);
          if (ma.hasCand && bytesDiffer(ma.candBatch(ca, q.X, q.K), mb.candBatch(cb, q.X, q.K))) outDiff = true;
          if (outDiff) st.outputChanged++;
        }
      }
      res.negativeControls[name] = st;
    }
    // ---- stress structures (review F4: -0 biases, -0 weights, all-zero matrices, huge weights; +-0 / subnormal / 1e30 inputs, NaN / Inf
    // activations): no exception, a second pass gives the same bits (NaN compared as NaN), the trace is deterministic
    {
      const r = new G.Rng(4242);
      const st = { models: 0, calls: 0, nanOutputs: 0, infOutputs: 0, negZeroOutputs: 0, errors: [], repeatSame: true, traceSame: true };
      const cfgs = G.configs(4243, 30).filter((c) => c.kind === 'tfm').concat([{ format: 'nnx-tfm', version: 1, kind: 'tfm', name: 'd1', d: 1, layers: 2,
        attention: { heads: 1 }, ffn: { kind: 'rswiglu', hidden: 1 }, inputs: { ctx: 3, cand: 2 }, projections: [{ name: 'p', in: 1 }, { name: 'q', in: 2 }],
        tokens: { ctx: [{ name: 'a', parts: [{ proj: 'p', cols: [[0, 1]] }] }, { name: 'b', parts: [{ proj: 'p', cols: [[2, 3]] }] }], cand: { name: 'c', parts: [{ proj: 'q', cols: [[0, 2]] }] } },
        outputs: { cand: { n: 3, pooled: true }, ctx: { n: 2 } } }]);
      const kinds = ['big', 'negzero', 'zero', undefined];
      const inKinds = ['zero', 'subnormal', 'huge', 'wizard'];
      const same = (a, b) => a.length === b.length && Array.from(a).every((v, i) => Object.is(v, b[i]));
      cfgs.forEach((c, i) => {
        try {
          const lay = NNX.layoutOf(Object.assign({}, c, { weights: { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] } }));
          const b = NNX.buildModel(c, G.weights(r, lay, { stress: kinds[i % 4] }), { file: 'm.bin' });
          const m = NNX.load(b.json, b.bin, { trace: true });
          st.models++;
          for (const ik of inKinds) {
            const x = G.inputs(r, m.ctxDim, ik), X = m.hasCand ? G.inputs(r, 3 * m.candDim, ik) : null;
            const run = () => {
              const cx = m.context(x);
              const out = [];
              if (cx.out) out.push(...cx.out);
              if (m.hasCand) out.push(...m.candBatch(cx, X, 3));
              return { out, trace: cx.trace, tr: m.hasCand ? m.lastTraces.slice() : [] };
            };
            const A = run(), B = run();
            st.calls++;
            if (!same(A.out, B.out)) st.repeatSame = false;
            if (A.trace !== B.trace || A.tr.some((t, k) => t !== B.tr[k])) st.traceSame = false;
            for (const v of A.out) { if (v !== v) st.nanOutputs++; else if (!Number.isFinite(v)) st.infOutputs++; else if (Object.is(v, -0)) st.negZeroOutputs++; }
          }
        } catch (e) { st.errors.push(String(e.message).slice(0, 100)); }
      });
      res.stress = st;
    }
    res.seconds = Math.round((Date.now() - t0) / 100) / 10;
    const nc = Object.values(res.negativeControls);
    res.pass = ['secondPass', 'reversedOrder', 'singleVsBatch', 'contextReuse', 'traceOnSameOutputs', 'interleaved', 'workerThreads'].every((k) => res[k] === true) &&
      (res.afterGcReload === true || PT.isPartSkipped(res.afterGcReload)) && tr.deterministic && tr.batchEqualsSingle && tr.listSumMatches &&
      res.stress.errors.length === 0 && res.stress.repeatSame && res.stress.traceSame && res.stress.calls > 0 &&
      nc.every((s) => typeof s === 'object' && s.calls > 0 && s.doublesChanged > 0 && s.traceMissed === 0 && s.traceChanged === s.doublesChanged);
    res.skippedParts = PT.skippedParts(res);
    PT.writeJson(path.join(PT.OUT, 't6_determinism.json'), res);
    console.log(JSON.stringify(res));
    process.exitCode = res.pass ? 0 : 1;
  })().catch((e) => { console.error(e); process.exitCode = 1; });
}
