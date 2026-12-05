// Run models in JS for the Python-driven tests (t3_torch.py). Usage: node run-js.js job.json
// job = { items: [ { model: "x.json", in: "x.in.f32", out: "x.out.f32", contexts: n, k: [k_0 .. k_{n-1}] } ] }
//   transformer: input per context i = ctxDim floats, then k_i candidate rows of candDim floats;
//                output per context i = ctx head (nCtx floats, if any), then k_i * nCand candidate outputs (candBatch)
//   MLP:         input = contexts rows of nIn floats; output = contexts rows of nOut floats
// Writes out (float32 little-endian) and out + ".json" = { modelId, identity, info } (or { error: {code, message} }).
'use strict';
const fs = require('fs');
const NNX = require('../../../infer/js/tfm.js');
const job = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
for (const it of job.items) {
  let meta;
  try {
    const m = NNX.loadFile(it.model);
    const raw = fs.readFileSync(it.in);
    const X = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
    const outs = [];
    let p = 0;
    if (m.kind === 'mlp') {
      for (let i = 0; i < it.contexts; i++) { outs.push(m.forward(X.subarray(p, p + m.nIn))); p += m.nIn; }
    } else {
      for (let i = 0; i < it.contexts; i++) {
        const c = m.context(X.subarray(p, p + m.ctxDim));
        p += m.ctxDim;
        if (c.out) outs.push(c.out);
        const k = it.k ? it.k[i] : 0;
        if (k > 0) { outs.push(m.candBatch(c, X, k, { offset: p })); p += k * m.candDim; }
      }
    }
    if (p !== X.length) throw new Error(`input has ${X.length} floats, used ${p}`);
    let n = 0;
    for (const o of outs) n += o.length;
    const Y = new Float32Array(n);
    let q = 0;
    for (const o of outs) { Y.set(o, q); q += o.length; }
    fs.writeFileSync(it.out, Buffer.from(Y.buffer));
    meta = { modelId: m.info.modelId, identity: NNX.identityText(m.config), info: m.info };
  } catch (e) {
    meta = { error: { code: e.code || 'JS', message: String(e.message) } };   // whole: a caller that stores it scrubs it, then cuts it
  }
  fs.writeFileSync(it.out + '.json', JSON.stringify(meta));
}
