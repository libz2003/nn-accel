// nnx-tfm native models for Node (DESIGN.md §6.4): the C library through the Node-API addon build/nnx_tfm.node, with the same API
// as js/tfm.js's models and bit-identical results.
//   const NN = require('.../infer/node');
//   const m = NN.load(config, weights, { verify: true, trace: false });   // config: object, JSON text or UTF-8 bytes
//   NN.loadFile(jsonPath, opts);
//   m.info, m.config (canonical, from js/tfm.js's validator), m.context(x, reuse), m.cand(c, xk, out), m.candBatch(c, X, K, { stride, offset, out }),
//   m.forward(x, out, rows), m.forwardBatch(X, K, { stride, offset, out, rows }); NN.info = { addonSha256, node, napi, neon, built, selftestMs }
//   Outputs may share memory with the inputs (inputs are copied first where C would read them late); outputs overlapping the
//   Context: E_ARG (as js/tfm.js).
// Loading the addon checks: its sha256 = build/BUILD.json's, same platform / arch, Node-API >= the one it was built for,
// nnx_selftest() == 0 (crexp, rsilu / qsilu / rtanh constants, sqrt, FTZ, kernel probes, golden models), and the golden models of js/tfm.js give the same output bits
// natively and in JS. Any failure throws.
// trace: true needs build/nnx_tfm_trace.node (node/build.sh builds it): then c.trace (BigInt), m.lastTrace / m.lastTraces as in JS.
// Errors are NNX.NnxError (.code 'E_ARG' etc., .path) as in js/tfm.js. A config object is validated by js/tfm.js first (so its
// errors are JS's), then handed to C as JSON text (C validates again). A JSON text given as a JS string is UTF-8 encoded first
// (a lone surrogate would become U+FFFD; such texts are invalid as UTF-8 bytes anyway).
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const os = require('os');
const NNX = require('../js/tfm.js');

const BUILD_DIR = path.join(__dirname, '..', 'build');
const addons = {};

function sha256File(f) { return crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex'); }

function loadAddon(kind) { // kind: 'prod' | 'trace'
  if (addons[kind]) return addons[kind];
  const B = JSON.parse(fs.readFileSync(path.join(BUILD_DIR, 'BUILD.json'), 'utf8'));
  const rec = B.addons[kind];
  if (!rec) throw new Error(`nnx-tfm node: no ${kind} addon in build/BUILD.json (run node/build.sh)`);
  const file = path.join(BUILD_DIR, rec.file);
  const sha = sha256File(file);
  if (sha !== rec.sha256) throw new Error(`nnx-tfm node: ${rec.file} sha256 ${sha.slice(0, 12)} != build/BUILD.json ${rec.sha256.slice(0, 12)} (rerun node/build.sh)`);
  if (process.platform !== B.platform || process.arch !== B.arch || os.endianness() !== 'LE') throw new Error(`nnx-tfm node: built for ${B.platform} / ${B.arch}, this is ${process.platform} / ${process.arch}`);
  if (!(Number(process.versions.napi) >= Number(B.napiVersion))) throw new Error(`nnx-tfm node: needs Node-API ${B.napiVersion}, this node has ${process.versions.napi}`);
  const t0 = process.hrtime.bigint();
  const A = require(file);
  const st = A.selftest();
  if (st !== 0) throw new Error(`nnx-tfm node: nnx_selftest() = ${st} (this build does not compute the spec's bits)`);
  // golden models of js/tfm.js: native outputs bit-identical to JS
  for (const g of NNX._golden()) {
    const json = JSON.stringify(g.model);
    const h = A.pack(json, null, 0);
    const I = A.info(h);
    const xs = NNX.b64decodeStrict(g.inputs, 'golden');
    const X = new Float32Array(xs.slice().buffer);
    const outs = [];
    if (I.kind === 'mlp') {
      for (let k = 0; k < g.n; k++) { const y = new Float32Array(I.nOut); A.mlp(h, X.subarray(k * I.inputs, (k + 1) * I.inputs), y, null); outs.push(y); }
    } else {
      const cache = new Float64Array(Math.ceil(I.cacheBytes / 8));
      const out = new Float32Array(I.nCtx);
      A.context(h, X.subarray(0, I.ctxDim), I.hasCand ? cache : null, out);
      if (I.nCtx) outs.push(out);
      if (I.hasCand) { const Y = new Float32Array(g.k * I.nCand); A.cand(h, cache, X, g.k, I.candDim, I.ctxDim, Y); outs.push(Y); }
    }
    const want = NNX._goldenOutputs(g);
    let n = 0;
    for (const o of outs) n += o.length;
    const got = new Float32Array(n);
    let p = 0;
    for (const o of outs) { got.set(o, p); p += o.length; }
    if (Buffer.compare(Buffer.from(got.buffer), Buffer.from(want.buffer, want.byteOffset, want.byteLength)) !== 0) throw new Error(`nnx-tfm node: golden model ${g.model.name}: native != js/tfm.js`);
  }
  const selftestMs = Number(process.hrtime.bigint() - t0) / 1e6;
  addons[kind] = { A, info: { addonSha256: sha, file: rec.file, node: process.versions.node, napi: process.versions.napi, builtNode: B.node, neon: !!(A.buildFlags() & 1), trace: !!(A.buildFlags() & 2), built: B.built, selftestMs } };
  return addons[kind];
}

const fail = (code, p, msg) => { throw new NNX.NnxError(code, p, msg); };
// typed arrays sharing memory (same buffer, intersecting byte ranges): as in js/tfm.js, inputs that overlap the output are copied
// first and outputs that overlap the Context are refused (review R8); the addon itself refuses what would be unsafe for it
const overlaps = (a, b) => ArrayBuffer.isView(a) && ArrayBuffer.isView(b) && a.buffer === b.buffer && a.byteLength > 0 && b.byteLength > 0 &&
  a.byteOffset < b.byteOffset + b.byteLength && b.byteOffset < a.byteOffset + a.byteLength;
const wrapErr = (e) => { if (e && typeof e.code === 'string' && /^E_/.test(e.code) && !(e instanceof NNX.NnxError)) return new NNX.NnxError(e.code, e.path || '', e.message); return e; };
function call(f) { try { return f(); } catch (e) { throw wrapErr(e); } }
const isF32 = (x) => x instanceof Float32Array;

class NativeContext {
  #model;
  constructor(model, cache, out, u, K, V) {
    this.#model = model;
    this.cache = cache; // Float64Array (header, u, K / V)
    this.out = out;
    this.u = u;
    this.K = K;
    this.V = V;
    this.trace = undefined;
  }
  static modelOf(c) { return #model in c ? c.#model : null; }
}

class NativeModel {
  #A;
  #h;
  #tr;
  constructor(A, h, config, trace) {
    this.#A = A;
    this.#h = h;
    this.#tr = !!trace;
    const I = A.info(h);
    this.config = config;
    this.kind = I.kind;
    this.native = true;
    if (I.kind === 'tfm') {
      this.d = I.d; this.L = I.layers; this.H = I.heads; this.dh = I.headDim; this.HD = I.heads * I.headDim; this.C = I.ctxTokens;
      this.ctxDim = I.ctxDim; this.candDim = I.candDim; this.nCand = I.nCand; this.pooled = I.pooled; this.nCtx = I.nCtx; this.hasCand = I.hasCand;
      this.info = { kind: 'tfm', d: I.d, layers: I.layers, heads: I.heads, headDim: I.headDim, ffn: { kind: I.ffnKind, hidden: I.ffnHidden, bias: I.ffnBias },
        typeEmbedding: I.typeEmbedding, eps: I.eps, norm: { kind: I.normKind, bias: I.normBias }, ctxTokens: I.ctxTokens, ctxDim: I.ctxDim, candDim: I.candDim, nCand: I.nCand, pooled: I.pooled, nCtx: I.nCtx,
        cacheBytes: I.cacheBytes, sha256: I.sha256, modelId: I.modelId, params: I.params, bytes: I.bytes, packedBytes: I.packedBytes };
    } else {
      this.nIn = I.inputs; this.nOut = I.nOut;
      this.info = { kind: 'mlp', inputs: I.inputs, hidden: config.hidden.slice(), act: I.act, bias: I.bias, nOut: I.nOut, sha256: I.sha256, modelId: I.modelId,
        params: I.params, bytes: I.bytes, packedBytes: I.packedBytes };
    }
    this.lastTrace = undefined;
    this.lastTraces = undefined;
  }

  context(x, reuse) {
    if (this.kind !== 'tfm') fail('E_STATE', '', 'context is for transformer models');
    if (!isF32(x)) fail('E_ARG', 'x', 'x must be a Float32Array');
    if (x.length < this.ctxDim) fail('E_ARG', 'x', `x has ${x.length} values, the model reads ${this.ctxDim}`);
    let c;
    if (reuse !== undefined && reuse !== null) {
      if (!(reuse instanceof NativeContext) || NativeContext.modelOf(reuse) !== this) fail('E_STATE', 'reuse', 'not a Context of this model');
      c = reuse;
    } else {
      const cache = this.hasCand ? new Float64Array(Math.ceil(this.info.cacheBytes / 8)) : null;
      const kvb = this.C * this.HD * 4, ub = this.pooled ? 8 * this.nCand : 0;
      const K = [], V = [];
      if (cache) for (let l = 0; l < this.L; l++) { K.push(new Float32Array(cache.buffer, 32 + ub + l * 2 * kvb, this.C * this.HD)); V.push(new Float32Array(cache.buffer, 32 + ub + l * 2 * kvb + kvb, this.C * this.HD)); }
      c = new NativeContext(this, cache, this.nCtx ? new Float32Array(this.nCtx) : null, this.pooled ? new Float64Array(cache.buffer, 32, this.nCand) : null, K, V);
    }
    if (c.cache && overlaps(x, c.cache)) x = x.slice(0, this.ctxDim); // C writes the cache header before it reads x (JS reads x first)
    call(() => this.#A.context(this.#h, x, c.cache, c.out));
    if (this.#tr) c.trace = this.#A.trace(this.#h)[0];
    return c;
  }

  #checkCtx(c) {
    if (this.kind !== 'tfm' || !this.hasCand) fail('E_STATE', '', 'this model has no candidate head');
    if (!(c instanceof NativeContext) || NativeContext.modelOf(c) !== this) fail('E_STATE', 'ctx', 'not a Context of this model (call m.context first)');
  }

  cand(c, xk, out) {
    this.#checkCtx(c);
    if (!isF32(xk)) fail('E_ARG', 'xk', 'xk must be a Float32Array');
    if (xk.length < this.candDim) fail('E_ARG', 'xk', `xk has ${xk.length} values, the model reads ${this.candDim}`);
    let y = out;
    if (y === undefined || y === null) y = new Float32Array(this.nCand);
    else if (!isF32(y) || y.length < this.nCand) fail('E_ARG', 'out', `out must be a Float32Array with >= ${this.nCand} values`);
    else if (overlaps(y, c.cache)) fail('E_ARG', 'out', 'out overlaps the Context (its K / V / u)');
    call(() => this.#A.cand(this.#h, c.cache, xk, 1, this.candDim, 0, y)); // xk is read completely before y is written
    if (this.#tr) this.lastTrace = this.#A.trace(this.#h)[0];
    return y;
  }

  candBatch(c, X, K, opts) {
    this.#checkCtx(c);
    opts = opts || {};
    const stride = opts.stride === undefined ? this.candDim : opts.stride;
    const off = opts.offset === undefined ? 0 : opts.offset;
    if (!isF32(X)) fail('E_ARG', 'X', 'X must be a Float32Array');
    if (!Number.isInteger(K) || K < 1) fail('E_ARG', 'K', 'K must be an integer >= 1');
    if (!Number.isInteger(stride) || stride < this.candDim) fail('E_ARG', 'stride', `stride must be an integer >= candDim (${this.candDim})`);
    if (!Number.isInteger(off) || off < 0 || off + (K - 1) * stride + this.candDim > X.length) fail('E_ARG', 'X', 'X is too short for K rows');
    let Y = opts.out;
    if (Y === undefined || Y === null) Y = new Float32Array(K * this.nCand);
    else if (!isF32(Y) || Y.length < K * this.nCand) fail('E_ARG', 'out', `out must be a Float32Array with >= ${K * this.nCand} values`);
    else if (overlaps(Y, c.cache)) fail('E_ARG', 'out', 'out overlaps the Context (its K / V / u)');
    let Xr = X, o0 = off;
    if (overlaps(X, Y)) { Xr = X.slice(off, off + (K - 1) * stride + this.candDim); o0 = 0; } // C reads 8 rows per block: copy first
    call(() => this.#A.cand(this.#h, c.cache, Xr, K, stride, o0, Y));
    if (this.#tr) this.lastTraces = Array.from(this.#A.trace(this.#h));
    return Y;
  }

  forward(x, out, rows) {
    if (this.kind !== 'mlp') fail('E_STATE', '', 'forward is for MLP models (use context / cand)');
    if (!isF32(x)) fail('E_ARG', 'x', 'x must be a Float32Array');
    if (x.length < this.nIn) fail('E_ARG', 'x', `x has ${x.length} values, the model reads ${this.nIn}`);
    let y = out;
    if (y === undefined || y === null) y = new Float32Array(this.nOut);
    else if (!isF32(y) || y.length < this.nOut) fail('E_ARG', 'out', `out must be a Float32Array with >= ${this.nOut} values`);
    let r = null;
    if (rows !== undefined && rows !== null) {
      if (typeof rows.length !== 'number') fail('E_ARG', 'rows', 'rows must be an array of row numbers');
      if (overlaps(rows, y)) rows = rows.slice();
      for (let k = 0; k < rows.length; k++) { const v = rows[k]; if (!Number.isInteger(v) || v < 0 || v >= this.nOut) fail('E_ARG', 'rows', `row ${v} out of range 0..${this.nOut - 1}`); }
      r = rows instanceof Int32Array ? rows : Int32Array.from(rows); // an empty list: no row is written (as in JS)
    }
    call(() => this.#A.mlp(this.#h, x, y, r)); // C computes every layer before writing y: x may overlap y
    if (this.#tr) this.lastTrace = this.#A.trace(this.#h)[0];
    return y;
  }

  forwardBatch(X, K, opts) {
    if (this.kind !== 'mlp') fail('E_STATE', '', 'forwardBatch is for MLP models (use context / cand)');
    opts = opts || {};
    const stride = opts.stride === undefined ? this.nIn : opts.stride;
    const off = opts.offset === undefined ? 0 : opts.offset;
    if (!isF32(X)) fail('E_ARG', 'X', 'X must be a Float32Array');
    if (!Number.isInteger(K) || K < 1) fail('E_ARG', 'K', 'K must be an integer >= 1');
    if (!Number.isInteger(stride) || stride < this.nIn) fail('E_ARG', 'stride', `stride must be an integer >= the model's inputs (${this.nIn})`);
    if (!Number.isInteger(off) || off < 0 || off + (K - 1) * stride + this.nIn > X.length) fail('E_ARG', 'X', 'X is too short for K rows');
    let Y = opts.out;
    if (Y === undefined || Y === null) Y = new Float32Array(K * this.nOut);
    else if (!isF32(Y) || Y.length < K * this.nOut) fail('E_ARG', 'out', `out must be a Float32Array with >= ${K * this.nOut} values`);
    let rows = opts.rows, r = null;
    if (rows !== undefined && rows !== null) {
      if (typeof rows.length !== 'number') fail('E_ARG', 'rows', 'rows must be an array of row numbers');
      if (overlaps(rows, Y)) rows = rows.slice();
      for (let k = 0; k < rows.length; k++) { const v = rows[k]; if (!Number.isInteger(v) || v < 0 || v >= this.nOut) fail('E_ARG', 'rows', `row ${v} out of range 0..${this.nOut - 1}`); }
      r = rows instanceof Int32Array ? rows : Int32Array.from(rows);
    }
    let Xr = X, o0 = off;
    if (overlaps(X, Y)) { Xr = X.slice(off, off + (K - 1) * stride + this.nIn); o0 = 0; } // C reads 4 rows per block: copy first
    call(() => this.#A.mlpBatch(this.#h, Xr, K, stride, o0, Y, r));
    if (this.#tr) this.lastTraces = Array.from(this.#A.trace(this.#h));
    return Y;
  }
}

function load(config, weights, opts) {
  opts = opts || {};
  const { A } = loadAddon(opts.trace ? 'trace' : 'prod');
  let text, canon = null;
  if (typeof config === 'string') text = config;
  else if (config instanceof Uint8Array) text = config;
  else if (config instanceof ArrayBuffer) text = new Uint8Array(config);
  else {
    canon = NNX.validate(config); // JS's errors for objects
    text = JSON.stringify(config);
  }
  let bin = null;
  if (weights !== undefined && weights !== null) {
    if (weights instanceof ArrayBuffer || weights instanceof Uint8Array) bin = weights;
    else if (ArrayBuffer.isView(weights)) bin = new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
    else fail('E_ARG', 'weights', 'weights must be an ArrayBuffer or Uint8Array');
  }
  const h = call(() => A.pack(text, bin, opts.verify === false ? 2 : 0));
  if (canon === null) canon = NNX.validate(text);
  return new NativeModel(A, h, canon, opts.trace);
}

function loadFile(jsonPath, opts) {
  const bytes = fs.readFileSync(jsonPath);
  let obj;
  try { obj = JSON.parse(bytes.toString('utf8')); } catch (e) { obj = null; }
  let bin;
  if (obj && typeof obj === 'object' && obj.weights && typeof obj.weights.file === 'string' && /^(?!.*\.\.)[A-Za-z0-9._+=@,~-]{1,255}$/.test(obj.weights.file)) {
    const b = fs.readFileSync(path.join(path.dirname(jsonPath), obj.weights.file));
    bin = new Uint8Array(b.buffer, b.byteOffset, b.length);
  }
  return load(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.length), bin, opts);
}

module.exports = {
  load, loadFile, NativeModel, NativeContext, NnxError: NNX.NnxError,
  get info() { return loadAddon('prod').info; },
  traceInfo() { return loadAddon('trace').info; },
  selftest() { return loadAddon('prod').A.selftest(); },
  _addon(kind) { return loadAddon(kind || 'prod').A; },
};
