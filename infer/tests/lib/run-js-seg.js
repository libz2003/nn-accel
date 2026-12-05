// JS side of the C = JS tests (T2, T4b): the same job format and output segments as `tests/build/<v>/nnx_test run job.json`
// (tests/c/nnx_test.c), computed by js/tfm.js with trace on. Usage: node run-js-seg.js job.json [first last]  (items first..last-1)
// Segments: "NNXSEG01", then per segment u8 type (1 f32, 2 f64, 3 u64 trace, 4 trace-list pairs), 3 pad, u32 count, data.
//   MLP: per context: y (nOut), trace; with rows: y[rows[k]] (in list order), trace. With batch: [B, ...] (T12): per B, forwardBatch
//   in chunks of B rows (rows nIn + bpad apart, padding NaN): all outputs, the rows' traces; with rows: the listed outputs, traces.
//   transformer: per context: ctx head (nCtx), u (pooled), K[l], V[l] (models with candidates), context trace; then for K > 0:
//   candBatch outputs, their traces; with single: the K single cand outputs, their traces.
'use strict';
const fs = require('fs');
const path = require('path');
const NNX = require('../../js/tfm.js');
// the scrub helper of the repository, looked up from this file's folder upwards (a copy of this runner below a tmp folder, as T18
// makes, finds it too): an error message is scrubbed before it is cut
let up = __dirname;
while (!fs.existsSync(path.join(up, 'common/tests/lib/portable.js')) && path.dirname(up) !== up) up = path.dirname(up);
const PT = require(path.join(up, 'common/tests/lib/portable.js'));

function writer(file) {
  const parts = [Buffer.from('NNXSEG01')];
  return {
    seg(type, arr) {
      const h = Buffer.alloc(8);
      h[0] = type;
      h.writeUInt32LE(arr ? arr.length / (type === 4 ? 2 : 1) : 0, 4);
      parts.push(h);
      if (arr && arr.length) parts.push(Buffer.from(Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength))); // copy: Context arrays are reused
    },
    close() { fs.writeFileSync(file, Buffer.concat(parts)); },
  };
}
const u64 = (list) => BigUint64Array.from(list);
const pairs = (list) => { const a = new BigUint64Array(2 * list.length); list.forEach(([id, b], i) => { a[2 * i] = id; a[2 * i + 1] = b; }); return a; };

function runItem(it, listMode) {
  const meta = {};
  const tr = it.trace !== 0; // item.trace = 0: no trace (empty trace segments, like a production C build)
  if (!tr) listMode = false;
  let m;
  try {
    m = NNX.loadFile(it.model, { trace: tr ? (listMode ? 'list' : true) : false });
  } catch (e) {
    fs.writeFileSync(it.out + '.json', JSON.stringify({ error: { code: e.code || 'JS', path: e.path || '', message: PT.scrub(String(e.message)).slice(0, 200) } }));
    return;
  }
  const raw = fs.readFileSync(it.in);
  const X = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const W = writer(it.out);
  let p = 0;
  if (m.kind === 'mlp') {
    const rows = it.rows || null;
    for (let c = 0; c < it.contexts; c++) {
      const x = X.subarray(p, p + m.nIn);
      W.seg(1, m.forward(x));
      W.seg(3, tr ? u64([m.lastTrace]) : null);
      if (listMode) W.seg(4, pairs(m.lastTraceList));
      if (rows) {
        const y = m.forward(x, null, rows);
        W.seg(1, Float32Array.from(rows, (r) => y[r]));
        W.seg(3, tr ? u64([m.lastTrace]) : null);
        if (listMode) W.seg(4, pairs(m.lastTraceList));
      }
      p += m.nIn;
    }
    if (it.batch && it.contexts > 0) { // T12: forwardBatch in chunks of B rows, input rows nIn + bpad apart (padding NaN)
      const K = it.contexts, nI = m.nIn, nO = m.nOut, st = nI + (it.bpad || 0);
      const Xb = new Float32Array(K * st).fill(NaN);
      for (let k = 0; k < K; k++) Xb.set(X.subarray(k * nI, (k + 1) * nI), k * st);
      for (const B of it.batch) {
        for (let pass = 0; pass < (rows ? 2 : 1); pass++) {
          const Yb = new Float32Array(K * nO).fill(-7), trs = [];
          for (let k0 = 0; k0 < K; k0 += B) {
            const R = Math.min(B, K - k0);
            m.forwardBatch(Xb, R, { offset: k0 * st, stride: st, out: Yb.subarray(k0 * nO, (k0 + R) * nO), rows: pass ? rows : undefined });
            if (tr) trs.push(...m.lastTraces);
          }
          if (pass) { const S = new Float32Array(K * rows.length); for (let k = 0; k < K; k++) rows.forEach((r, q) => { S[k * rows.length + q] = Yb[k * nO + r]; }); W.seg(1, S); } else W.seg(1, Yb);
          W.seg(3, tr ? u64(trs) : null);
        }
      }
    }
  } else {
    let ctx = null;
    for (let c = 0; c < it.contexts; c++) {
      ctx = m.context(X.subarray(p, p + m.ctxDim), ctx);
      p += m.ctxDim;
      W.seg(1, ctx.out || new Float32Array(0));
      if (m.pooled) W.seg(2, ctx.u);
      if (m.hasCand) for (let l = 0; l < m.L; l++) { W.seg(1, ctx.K[l]); W.seg(1, ctx.V[l]); }
      W.seg(3, tr ? u64([ctx.trace]) : null);
      if (listMode) W.seg(4, pairs(ctx.traceList));
      const K = it.k ? it.k[c] || 0 : 0;
      if (K > 0 && m.hasCand) {
        const Y = m.candBatch(ctx, X, K, { offset: p });
        W.seg(1, Y);
        W.seg(3, tr ? u64(m.lastTraces) : null);
        if (listMode) W.seg(4, new BigUint64Array(0));
        if (it.single) {
          const Ys = new Float32Array(K * m.nCand), trs = [];
          for (let k = 0; k < K; k++) {
            Ys.set(m.cand(ctx, X.subarray(p + k * m.candDim, p + (k + 1) * m.candDim)), k * m.nCand);
            trs.push(m.lastTrace);
          }
          W.seg(1, Ys);
          W.seg(3, tr ? u64(trs) : null);
        }
        p += K * m.candDim;
      }
    }
  }
  W.close();
  meta.modelId = m.info.modelId;
  meta.sha256 = m.info.sha256;
  meta.used = p;
  meta.inputs = X.length;
  fs.writeFileSync(it.out + '.json', JSON.stringify(meta));
}

if (require.main === module) {
  const job = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const a = Number(process.argv[3] || 0), b = Number(process.argv[4] || job.items.length);
  const listMode = !!process.env.NNX_TRACE_LIST;
  for (let i = a; i < b && i < job.items.length; i++) runItem(job.items[i], listMode);
}
module.exports = { runItem };
