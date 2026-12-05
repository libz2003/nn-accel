// T7 (DESIGN.md §8): build/nnx-tfm.bundle.js loaded the browser way (a fresh vm context: no module, require, process, Buffer;
// TextDecoder / TextEncoder given as a browser has them). Checks: the bundle's selfTest() == 0 (golden models), and random
// models (JSON text + bytes) give the same output bits inside the vm as js/tfm.js in Node.
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const NNX = require('../js/tfm.js');
const G = require('../../common/tools/gen-random.js');
const PT = require('../../common/tests/lib/portable.js');
const ROOT = path.resolve(__dirname, '..');
require('child_process').execFileSync(process.execPath, [path.join(ROOT, 'tools/bundle.js')]);
const code = fs.readFileSync(path.join(ROOT, 'build/nnx-tfm.bundle.js'), 'utf8');
const ctx = vm.createContext({ TextDecoder, TextEncoder });
vm.runInContext(code, ctx, { filename: 'nnx-tfm.bundle.js' });
const res = { selfTest: vm.runInContext('NNXTfm.selfTest()', ctx), hasRequire: vm.runInContext('typeof require', ctx), models: 0, outputs: 0, diff: 0 };
const r = new G.Rng(7);
const cfgs = G.configs(17, 40);
for (const c of cfgs) {
  const lay = NNX.layoutOf(Object.assign({}, c, { weights: { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] } }));
  const b = NNX.buildModel(c, G.weights(r, lay), { file: 'm.bin' });
  const m = NNX.load(b.json, b.bin);
  const nIn = m.kind === 'mlp' ? m.nIn : m.ctxDim + 3 * m.candDim;
  const X = G.inputs(r, nIn, r.chance(0.5) ? 'wizard' : 'gauss');
  let Y;
  if (m.kind === 'mlp') Y = m.forward(X);
  else { const cx = m.context(X.subarray(0, m.ctxDim)); Y = m.hasCand ? m.candBatch(cx, X, 3, { offset: m.ctxDim }) : cx.out; }
  ctx.__json = b.json; ctx.__bin = NNX.b64encode(b.bin); ctx.__x = NNX.b64encode(new Uint8Array(X.buffer));
  const got = vm.runInContext(`(function () {
    const N = NNXTfm, bin = N.b64decodeStrict(__bin, 'bin'), xb = N.b64decodeStrict(__x, 'x');
    const X = new Float32Array(xb.slice().buffer);
    const m = N.load(__json, bin);
    let Y;
    if (m.kind === 'mlp') Y = m.forward(X);
    else { const cx = m.context(X.subarray(0, m.ctxDim)); Y = m.hasCand ? m.candBatch(cx, X, 3, { offset: m.ctxDim }) : cx.out; }
    return N.b64encode(new Uint8Array(Y.buffer));
  })()`, ctx);
  res.models++;
  res.outputs += Y.length;
  if (got !== NNX.b64encode(new Uint8Array(Y.buffer))) res.diff++;
}
res.pass = res.selfTest === 0 && res.hasRequire === 'undefined' && res.diff === 0 && res.models === cfgs.length;
PT.writeJson(path.join(PT.OUT, 't7_browser.json'), res);
console.log(JSON.stringify(res));
process.exitCode = res.pass ? 0 : 1;
