// T6, C part (DESIGN.md §8): determinism of the native models (node/index.js over build/nnx_tfm.node), on the model set of
// t6_determinism.js (24 random structures + N-C1F, bid4-kv-L3 and the 3-player J3 from T4's cache; without WIZARD_ROOT the
// part realNets, these three and the Wizard MLP of the C threads, is skipped and reported). The sha256 of all outputs per
// model (context head, u, K / V of models with candidates, candidates) must equal js/tfm.js's for: a second pass, reversed model order, interleaved models,
// single cand vs candBatch, Context reuse, the trace build (build/nnx_tfm_trace.node), reload after GC, two worker threads at once
// (the addon is context-aware), and C threads (tests/build/neon/nnx_test threads: 4 pthreads, one workspace each, one model; on
// 2 random MLPs and a Wizard MLP net with 13 rows each, every thread also runs nnx_mlp_batch and compares it bit for bit with nnx_mlp).
// Traces: the trace build's traces equal js/tfm.js's (contexts, candBatch, single cand, MLP).
// API edges (reviews R1, R8): JS, native and the native trace build give the same full output arrays (prefilled with a sentinel)
// and traces for: MLP rows = [] / empty Int32Array (no row written) and duplicate rows; outputs sharing memory with the inputs (x
// and out the same array or overlapping, rows overlapping out, candBatch's out overlapping X, cand's out overlapping xk), equal to
// the results with separate arrays; outputs overlapping the Context: E_ARG on both sides.
// Usage: node --expose-gc tests/t6c_determinism.js   -> ../common/tests/out/t6c_determinism.json
//   (without --expose-gc the part afterGcReload is skipped: "not supported by this runtime")
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const cp = require('child_process');
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');
const NNX = require('../js/tfm.js');
const NN = require('../node');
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
    const m0 = NNX.load(b.json, b.bin);
    const inputs = [];
    for (let q = 0; q < 3; q++) {
      if (m0.kind === 'mlp') inputs.push({ x: G.inputs(r, m0.nIn, q % 2 ? 'gauss' : 'wizard') });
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

// ------------------------------------------------------------------ API edges: JS vs native vs native trace build, full arrays
function apiEdges(specs0) {
  const r = { checks: 0, failed: 0, mlpModels: 0, candModels: 0, bad: [] };
  // extra MLPs: no hidden layer (out = x in place is the case of review R8), more outputs than inputs, rsilu, two hidden layers;
  // 1.4.0: qsilu (last, so the others keep their weights); 1.6.0: tanh (after it, the same reason)
  const rg = new G.Rng(616);
  const extra = [{ x: 6, hidden: [], n: 4 }, { x: 3, hidden: [], n: 9 }, { x: 7, hidden: [5], n: 3, act: 'rsilu' }, { x: 4, hidden: [6, 3], n: 4 }, { x: 9, hidden: [7, 5], n: 3, act: 'qsilu' },
    { x: 10, hidden: [9, 7], n: 3, act: 'tanh' }].map((q) => {
    const c = { format: 'nnx-tfm', version: 1, kind: 'mlp', name: 'edge', inputs: { x: q.x }, hidden: q.hidden, act: q.act || 'relu', outputs: { n: q.n } };
    const lay = NNX.layoutOf(Object.assign({}, c, { weights: { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] } }));
    const b = NNX.buildModel(c, G.weights(rg, lay), { file: 'm.bin' });
    return { json: b.json, bin: b.bin, inputs: [{ x: G.inputs(rg, q.x, 'gauss') }] };
  });
  const specs = extra.concat(specs0);
  const libs = [['js', (s) => NNX.load(s.json, s.bin, { trace: true })], ['native', (s) => NN.load(s.json, s.bin)], ['nativeTrace', (s) => NN.load(s.json, s.bin, { trace: true })]];
  const bits = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('hex');
  const check = (name, outs) => { // outs: [lib, value] -> all equal (and the first equals want when given)
    r.checks++;
    const v0 = outs[0][1];
    if (!outs.every(([, v]) => v === v0)) { r.failed++; if (r.bad.length < 12) r.bad.push({ name, outs: outs.map(([l, v]) => [l, String(v).slice(0, 80)]) }); }
  };
  const errCode = (f) => { try { f(); return 'ok'; } catch (e) { return e.code || 'EXC ' + e.message; } };
  const SENT = -7;
  for (const s of specs) {
    const ms = libs.map(([n, ld]) => [n, ld(s)]);
    const m0 = ms[0][1];
    if (m0.kind === 'mlp') {
      if (r.mlpModels >= 10) continue;
      r.mlpModels++;
      const x = s.inputs[0].x, n = m0.nOut;
      for (const [tag, rows] of [['rows []', []], ['rows Int32Array(0)', new Int32Array(0)], ['rows dup', [n - 1, 0, n - 1]], ['rows none', null]]) {
        const res = ms.map(([l, m]) => { const y = new Float32Array(n).fill(SENT); m.forward(x, y, rows); return [l, bits(y) + '/' + (l === 'native' ? '' : String(m.lastTrace))]; });
        check(`${tag} (out, trace)`, res.map(([l, v]) => [l, v.split('/')[0]]));
        check(`${tag} trace`, res.filter(([l]) => l !== 'native').map(([l, v]) => [l, v.split('/')[1]]));
      }
      // in place: x and out the same array; out overlapping x shifted by one; rows overlapping out
      const want = bits(ms[0][1].forward(x));
      check('x and out the same array', ms.map(([l, m]) => { const buf = new Float32Array(Math.max(n, m0.nIn)); buf.set(x.subarray(0, m0.nIn)); m.forward(buf, buf); return [l, bits(buf.subarray(0, n))]; }).concat([['want', want]]));
      check('out overlaps x (shifted)', ms.map(([l, m]) => { const buf = new Float32Array(m0.nIn + n + 1); buf.set(x.subarray(0, m0.nIn), 1); m.forward(buf.subarray(1, 1 + m0.nIn), buf.subarray(0, n)); return [l, bits(buf.subarray(0, n))]; }).concat([['want', want]]));
      check('rows overlap out', ms.map(([l, m]) => {
        const ab = new ArrayBuffer(4 * (n + 2));
        const y = new Float32Array(ab, 0, n).fill(SENT), rows = new Int32Array(ab, 0, 2);
        rows[0] = n - 1; rows[1] = 0;
        m.forward(x, y, rows);
        return [l, bits(new Uint8Array(ab))];
      }));
      continue;
    }
    if (!m0.hasCand || r.candModels >= 8) continue;
    r.candModels++;
    const q = s.inputs[0], K = q.K, n = m0.nCand, cd = m0.candDim;
    const cs = ms.map(([l, m]) => [l, m, m.context(q.x)]);
    const want = bits(cs[0][1].candBatch(cs[0][2], q.X, K));
    check('candBatch out overlaps X', cs.map(([l, m, c]) => {
      const buf = new Float32Array(K * Math.max(n, cd) + K * cd);
      buf.set(q.X.subarray(0, K * cd), 0);
      const Y = m.candBatch(c, buf, K, { out: buf.subarray(0, K * n) });
      return [l, bits(Y)];
    }).concat([['want', want]]));
    // context(x, reuse) with x inside the reused Context's memory (JS: K[0] or u; native: the cache, whose header C writes first)
    const inCtx = (c, len) => { for (const a of [c.K[0], c.u, c.cache]) if (a && a.byteLength >= 4 * len) return new Float32Array(a.buffer, a.byteOffset, len); return null; };
    if (cs.every(([, , c]) => inCtx(c, m0.ctxDim))) {
      check('context x inside the reused Context', cs.map(([l, m, c]) => {
        const c2 = m.context(q.x);
        const xv = inCtx(c2, m0.ctxDim);
        xv.set(q.x.subarray(0, m0.ctxDim));
        m.context(xv, c2);
        return [l, bits(m.candBatch(c2, q.X, K))];
      }).concat([['want', want]]));
    }
    check('cand out overlaps xk', cs.map(([l, m, c]) => {
      const buf = new Float32Array(Math.max(n, cd));
      buf.set(q.X.subarray(0, cd));
      m.cand(c, buf.subarray(0, cd), buf.subarray(0, n));
      return [l, bits(buf.subarray(0, n))];
    }).concat([['want', bits(cs[0][1].cand(cs[0][2], q.X.subarray(0, cd)))]]));
    // an output view of n floats inside the Context's memory (JS: K[0] or u; native: the cache), if one fits on every side
    const ctxView = (c) => {
      for (const a of [c.K[0], c.u, c.cache]) if (a && a.byteLength >= 4 * n) return new Float32Array(a.buffer, a.byteOffset, n);
      return null;
    };
    if (cs.every(([, , c]) => ctxView(c))) {
      check('cand out overlaps the Context', cs.map(([l, m, c]) => [l, errCode(() => m.cand(c, q.X.subarray(0, cd), ctxView(c)))]).concat([['want', 'E_ARG']]));
      check('candBatch out overlaps the Context', cs.map(([l, m, c]) => [l, errCode(() => m.candBatch(c, q.X, 1, { out: ctxView(c) }))]).concat([['want', 'E_ARG']]));
    }
  }
  r.bad = r.bad.slice(0, 12);
  return r;
}

function runOne(m, spec, mode) {
  const h = crypto.createHash('sha256');
  const put = (a) => h.update(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
  let reuse = null;
  for (const inp of spec.inputs) {
    if (m.kind === 'mlp') { put(m.forward(inp.x)); continue; }
    const c = mode === 'reuse' ? (reuse = m.context(inp.x, reuse)) : m.context(inp.x);
    if (c.out) put(c.out);
    if (c.u) put(c.u);
    if (m.hasCand) for (let l = 0; l < m.L; l++) { put(c.K[l]); put(c.V[l]); } // context-only models: native contexts keep no K / V (C cache size 0)
    if (!m.hasCand) continue;
    if (mode === 'single') for (let k = 0; k < inp.K; k++) put(m.cand(c, inp.X.subarray(k * m.candDim, (k + 1) * m.candDim)));
    else put(m.candBatch(c, inp.X, inp.K));
  }
  return h.digest('hex');
}
function allShas(lib, specs, order, opts, mode) {
  const out = new Array(specs.length);
  const ms = specs.map((s) => lib.load(s.json, s.bin, opts));
  for (const i of order) out[i] = runOne(ms[i], specs[i], mode);
  return out;
}

if (!isMainThread) {
  const specs = workerData.specs.map((s) => ({ json: s.json, bin: new Uint8Array(s.bin), inputs: s.inputs.map((q) => ({ x: new Float32Array(q.x), X: q.X ? new Float32Array(q.X) : null, K: q.K })) }));
  parentPort.postMessage(allShas(NN, specs, specs.map((_, i) => i), {}, 'batch'));
} else {
  (async function main() {
    const t0 = Date.now();
    const specs = makeModels();
    const idx = specs.map((_, i) => i);
    const base = allShas(NNX, specs, idx, {}, 'batch'); // js/tfm.js
    // without WIZARD_ROOT one skipped part covers both uses of T4's cache: the three real nets and the Wizard MLP of the C threads
    const res = { models: specs.length, realNets: PT.wizardRoot() ? specs.filter((s) => s.real).map((s) => s.real)
      : PT.partSkipped(PT.REASONS.wizard, REAL_NETS.map((n) => `${PT.T4_NETS}/${n} (made by T4 from $WIZARD_ROOT)`)
        .concat([`${PT.T4_NETS}: its first MLP net, for the C threads (made by T4 from $WIZARD_ROOT)`])),
    addon: NN.info.addonSha256 };
    const cmp = (name, shas) => { res[name] = shas.every((s, i) => s === base[i]); };
    cmp('nativeEqualsJs', allShas(NN, specs, idx, {}, 'batch'));
    cmp('secondPass', allShas(NN, specs, idx, {}, 'batch'));
    cmp('reversedOrder', allShas(NN, specs, idx.slice().reverse(), {}, 'batch'));
    cmp('singleVsBatch', allShas(NN, specs, idx, {}, 'single'));
    cmp('contextReuse', allShas(NN, specs, idx, {}, 'reuse'));
    cmp('traceBuildSameOutputs', allShas(NN, specs, idx, { trace: true }, 'batch'));
    {
      const ms = specs.map((s) => NN.load(s.json, s.bin));
      const ctxs = specs.map((s, i) => (ms[i].kind === 'mlp' ? null : s.inputs.map((q) => ms[i].context(q.x))));
      cmp('interleaved', specs.map((s, i) => {
        const m = ms[i], h = crypto.createHash('sha256');
        const put = (a) => h.update(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
        s.inputs.forEach((q, j) => {
          if (m.kind === 'mlp') { put(m.forward(q.x)); return; }
          const c = ctxs[i][j];
          if (c.out) put(c.out);
          if (c.u) put(c.u);
          if (m.hasCand) for (let l = 0; l < m.L; l++) { put(c.K[l]); put(c.V[l]); }
          if (m.hasCand) put(m.candBatch(c, q.X, q.K));
        });
        return h.digest('hex');
      }));
    }
    if (global.gc) { global.gc(); cmp('afterGcReload', allShas(NN, specs, idx, {}, 'batch')); } else res.afterGcReload = PT.partSkipped(PT.REASONS.noRuntime, ['node --expose-gc']);
    const wspecs = specs.map((s) => ({ json: s.json, bin: Array.from(s.bin), inputs: s.inputs.map((q) => ({ x: Array.from(q.x), X: q.X ? Array.from(q.X) : null, K: q.K })) }));
    const ws = await Promise.all([0, 1].map(() => new Promise((ok, bad) => { const w = new Worker(__filename, { workerData: { specs: wspecs } }); w.on('message', ok); w.on('error', bad); })));
    res.workerThreads = ws.every((shas) => shas.every((s, i) => s === base[i]));
    // traces: native trace build vs js/tfm.js
    const tr = { calls: 0, equal: 0 };
    for (const s of specs) {
      const a = NNX.load(s.json, s.bin, { trace: true }), b = NN.load(s.json, s.bin, { trace: true });
      for (const q of s.inputs) {
        if (a.kind === 'mlp') { a.forward(q.x); b.forward(q.x); tr.calls++; if (a.lastTrace === b.lastTrace) tr.equal++; continue; }
        const ca = a.context(q.x), cb = b.context(q.x);
        tr.calls++; if (ca.trace === cb.trace) tr.equal++;
        if (!a.hasCand) continue;
        a.candBatch(ca, q.X, q.K); b.candBatch(cb, q.X, q.K);
        for (let k = 0; k < q.K; k++) { tr.calls++; if (a.lastTraces[k] === b.lastTraces[k]) tr.equal++; }
        a.cand(ca, q.X.subarray(0, a.candDim)); b.cand(cb, q.X.subarray(0, b.candDim));
        tr.calls++; if (a.lastTrace === b.lastTrace) tr.equal++;
      }
    }
    res.trace = tr;
    res.apiEdges = apiEdges(specs);
    // C threads: one model, 4 pthreads with a workspace each, = one thread (driver)
    res.cThreads = [];
    const tmp = path.join(ROOT, 'tmp', 't6c');
    fs.mkdirSync(tmp, { recursive: true });
    const drv = path.join(ROOT, 'tests/build/neon/nnx_test');
    if (!fs.existsSync(drv)) cp.execFileSync('bash', [path.join(__dirname, 'c/build.sh'), 'neon']);
    // MLP models (2 random + 1 Wizard MLP net, 13 rows each: blocks of 4 and a tail of 1 in nnx_mlp_batch, which the C threads
    // also run and compare bit for bit with nnx_mlp)
    const mlpSpecs = specs.filter((x) => NNX.load(x.json, x.bin).kind === 'mlp').slice(0, 2).map((x, k) => ({ json: x.json, bin: x.bin, mlpRows: true, seed: 700 + k }));
    {
      const wdir = PT.t4Nets(); // null without WIZARD_ROOT (part realNets); with it a Wizard MLP net is required
      const wf = wdir ? fs.readdirSync(wdir).filter((f) => f.endsWith('.json')).sort().find((f) => /"kind":\s*"mlp"/.test(fs.readFileSync(path.join(wdir, f), 'utf8'))) : undefined;
      if (wdir && !wf) throw new Error(`WIZARD_ROOT is set but ${PT.T4_NETS} (made by T4, t4_wizard.js) has no MLP net`);
      if (wf) mlpSpecs.push({ json: fs.readFileSync(path.join(wdir, wf), 'utf8'), bin: new Uint8Array(fs.readFileSync(path.join(wdir, wf.replace(/\.json$/, '.bin')))), mlpRows: true, seed: 799, wiz: wf });
    }
    for (const ms of mlpSpecs) {
      const m0 = NNX.load(ms.json, ms.bin), r = new G.Rng(ms.seed);
      ms.inputs = [];
      for (let q = 0; q < 13; q++) ms.inputs.push({ x: G.inputs(r, m0.nIn, ['wizard', 'gauss', 'zero', 'wizard'][q % 4]) });
    }
    res.cThreadsMlp = mlpSpecs.length;
    for (const s of specs.filter((x) => x.real).concat(specs.slice(0, 3), mlpSpecs)) {
      const i = s.mlpRows ? `mlp${mlpSpecs.indexOf(s)}` : specs.indexOf(s);
      const jf = path.join(tmp, `m${i}.json`);
      const j = JSON.parse(s.json);
      fs.writeFileSync(jf, s.json);
      fs.writeFileSync(path.join(tmp, j.weights.file), s.bin);
      const m = NNX.load(s.json, s.bin);
      const parts = [];
      for (const q of s.inputs) { parts.push(q.x); if (m.kind === 'tfm' && m.hasCand) parts.push(q.X); }
      let n = 0;
      for (const p of parts) n += p.length;
      const X = new Float32Array(n);
      let o = 0;
      for (const p of parts) { X.set(p, o); o += p.length; }
      fs.writeFileSync(path.join(tmp, `m${i}.in.f32`), Buffer.from(X.buffer));
      const K = m.kind === 'tfm' && m.hasCand ? s.inputs[0].K : 0;
      const p = cp.spawnSync('nice', ['-n', '10', drv, 'threads', jf, path.join(tmp, `m${i}.in.f32`), '4', String(s.inputs.length), String(K)], { encoding: 'utf8' });
      let r = null;
      try { r = JSON.parse(p.stdout.trim()); } catch (e) { r = { error: PT.scrub(p.stderr).slice(-200) }; }
      res.cThreads.push(Object.assign({ model: s.real || s.wiz || 'random' + i }, r));
    }
    res.seconds = Math.round((Date.now() - t0) / 1000);
    res.pass = ['nativeEqualsJs', 'secondPass', 'reversedOrder', 'singleVsBatch', 'contextReuse', 'traceBuildSameOutputs', 'interleaved', 'afterGcReload', 'workerThreads'].every((k) => res[k] === true || PT.isPartSkipped(res[k])) &&
      tr.calls > 0 && tr.equal === tr.calls && res.cThreads.length > 0 && res.cThreadsMlp >= 2 && res.cThreads.every((x) => x.same === true && x.fails === 0) &&
      res.apiEdges.checks > 0 && res.apiEdges.failed === 0 && res.apiEdges.mlpModels > 0 && res.apiEdges.candModels > 0;
    res.skippedParts = PT.skippedParts(res);
    PT.writeJson(path.join(PT.OUT, 't6c_determinism.json'), res);
    console.log(JSON.stringify(res));
    process.exitCode = res.pass ? 0 : 1;
  })().catch((e) => { console.error(e); process.exitCode = 1; });
}
