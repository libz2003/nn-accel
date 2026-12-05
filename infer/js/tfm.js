// tfm.js -- nnx-tfm models in JavaScript: validate, load, and run the forward passes of DESIGN.md §5.2 exactly.
// Node CommonJS: require('.../infer/js/tfm.js') (loads ../exp/js/crexp.js, ../../common/rsilu/js/rsilu.js, ../../common/rsilu/js/qsilu.js,
// ../../common/rtanh/js/rtanh.js, ./sha256.js); browser / Web Worker: load crexp.js, rsilu.js, qsilu.js, rtanh.js, sha256.js first
// (or build/nnx-tfm.bundle.js), then use globalThis.NNXTfm.
//
// Numerics (DESIGN.md §5): weights and activations are float32 values, all sums are double, accumulators start at +0,
// every operation is a separately rounded IEEE double operation (JS never fuses), values are rounded to float32 exactly where
// §5.1 says (stores into Float32Array). exp is crexp (correctly rounded); the rswiglu gate is the rsilu library's float32
// version (since 1.1.0: a' = fround(a), c' = fround(c), hid = fround(rsiluF32(a') * c'), every float32 operation emulated
// exactly by a double operation and one Math.fround), the qswiglu gate (since 1.2.0, the default FFN) the same with the rsilu
// library's float32 QSiLU (qsilu.js qsiluF32), the MLP's rsilu and qsilu (since 1.4.0) their canonical double versions
// (rsilu.js rsilu, qsilu.js qsilu), the MLP's tanh (since 1.6.0) the rtanh library's rational tanh in double (rtanh.js rtanh; not
// Math.tanh); sqrt is crsqrt (correctly
// rounded even if the engine's Math.sqrt were not). So every result is the unique result of the spec: the C library computes
// the same bits.
//
// API (DESIGN.md §6.2)
//   const NNX = require('./tfm.js');
//   const m = NNX.load(config, weights, { verify: true, trace: false })
//       config: object, JSON text, or UTF-8 bytes (Uint8Array / ArrayBuffer); weights: bytes of the .bin (when
//       config.weights.file) or omitted (config.weights.base64). Does all checks of §2.5 / §4.3. trace: true | 'list' (tests).
//   NNX.loadFile(jsonPath, opts)                 Node only: the JSON and the .bin next to it
//   m.info, m.config                             summary / canonical config (with defaults)
//   transformer: const c = m.context(x, reuse)  x: Float32Array, length >= ctxDim -> Context { out, u, K[l], V[l], trace }
//                m.cand(c, xk, out)              xk: Float32Array, length >= candDim -> Float32Array(nCand)
//                m.candBatch(c, X, K, { stride, offset, out }) -> Float32Array(K * nCand); bit-identical to K calls of cand
//   MLP:         m.forward(x, out, rows)         rows: only these output rows are computed (others untouched)
//                m.forwardBatch(X, K, { stride, offset, out, rows }) -> Float32Array(K * nOut); bit-identical to K calls of forward
//   Outputs may share memory with the inputs (the inputs are copied first); outputs overlapping the Context: E_ARG.
//   NNX.validate(config) -> canonical config; NNX.NnxError (.code, .path); NNX.selfTest() -> number of failures
'use strict';
(function (root, factory) {
  if (typeof module === 'object' && module && module.exports) {
    module.exports = factory(require('../exp/js/crexp.js'), require('../../common/rsilu/js/rsilu.js'), require('../../common/rsilu/js/qsilu.js'), require('../../common/rtanh/js/rtanh.js'), require('./sha256.js'), true);
  } else {
    root.NNXTfm = factory(root.CRExp, root.RSiLU, root.QSiLU, root.RTanh, root.NNXSha256, false);
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function (CRExp, RSiLU, QSiLU, RTanh, SHA, isNode) {
  'use strict';
  if (!CRExp || !RSiLU || !QSiLU || !RTanh || !SHA) throw new Error('nnx-tfm: needs crexp.js, rsilu.js, qsilu.js, rtanh.js and sha256.js loaded first');
  const crexp = CRExp.crexp;
  const rsilu = RSiLU.rsilu, rsiluF32 = RSiLU.rsiluF32;
  const qsilu = QSiLU.qsilu, qsiluF32 = QSiLU.qsiluF32;
  const rtanh = RTanh.rtanh; // the MLP's tanh (1.6.0)
  const fround = Math.fround;
  const VERSION = '1.7.0';
  // tests only (T12): load(json, bin, { [NNX._allowNonFinite]: true }) loads an MLP with NaN / Inf weights (a symbol, so no options
  // object made from plain data can carry it); C, Node and Python always reject such a file (§4.3 step 6)
  const ALLOW_NF = Symbol('nnx.allowNonFinite');

  // BEGIN GENERATED SCHEMA (tools/embed-schema.js from ../../common/spec/schema.json) -- do not edit by hand
  const SCHEMA = {"about":"nnx-tfm format v1 field tables (DESIGN.md §2.2, §2.3, §2.5, §4.2). Single source for the Python, JS and C validators and of every default (ffn.kind: qswiglu since library 1.2.0); norm.kind rmsnorm and norm.bias since 1.5.0: norm.bias has no constant default (defaultByKind by norm.kind; layer 3 drops a value equal to it, DESIGN.md §2.5 step 15; unsupportedByKind = refused values, E_UNSUPPORTED): js/tfm.js embeds a copy (tools/embed-schema.js), c/nnx_schema.h is generated from it (tools/embed-schema-c.js), tests check they are equal (T0, T11). Walk order and error codes: DESIGN.md §2.5.","format":"nnx-tfm","version":1,"kinds":["tfm","mlp"],"patterns":{"name":"^[A-Za-z][A-Za-z0-9_]{0,63}$","sha256":"^[0-9a-f]{64}$","file":"^(?!.*\\.\\.)[A-Za-z0-9._+=@,~-]{1,255}$","base64":"^[A-Za-z0-9+/]*={0,2}$"},"limits":{"jsonBytes":536870912,"jsonDepth":64,"params":268435456,"cacheBytes":1073741824,"base64Bytes":268435456,"headsTimesHeadDim":16384},"defs":{"projection":{"type":"object","fields":[{"key":"name","type":"string","required":true,"pattern":"name"},{"key":"in","type":"int","required":true,"min":1,"max":16777216},{"key":"bias","type":"bool","default":true}]},"part":{"type":"object","fields":[{"key":"proj","type":"string","required":true,"pattern":"name"},{"key":"cols","type":"array","required":true,"minItems":1,"maxItems":4096,"items":{"type":"intpair"}}]},"token":{"type":"object","fields":[{"key":"name","type":"string","required":true,"pattern":"name"},{"key":"parts","type":"array","required":true,"minItems":0,"maxItems":16,"items":{"ref":"part"}}]},"tensor":{"type":"object","fields":[{"key":"name","type":"string","required":true},{"key":"shape","type":"array","required":true,"items":{"type":"int"}},{"key":"offset","type":"int","required":true}]},"weights":{"type":"object","fields":[{"key":"dtype","type":"string","required":true,"enum":["f32"],"otherwise":"E_UNSUPPORTED"},{"key":"endian","type":"string","required":true,"enum":["little"],"otherwise":"E_UNSUPPORTED"},{"key":"align","type":"int","required":true,"enum":[64],"otherwise":"E_UNSUPPORTED"},{"key":"file","type":"string","pattern":"file"},{"key":"base64","type":"string"},{"key":"bytes","type":"int","required":true},{"key":"sha256","type":"string","required":true,"pattern":"sha256"},{"key":"tensors","type":"array","required":true,"items":{"ref":"tensor"}}]}},"tfm":{"type":"object","reserved":["positions","cache"],"fields":[{"key":"format","type":"string","required":true},{"key":"version","type":"int","required":true},{"key":"kind","type":"string","required":true},{"key":"name","type":"string"},{"key":"d","type":"int","required":true,"min":1,"max":4096},{"key":"layers","type":"int","required":true,"min":1,"max":256},{"key":"attention","type":"object","required":true,"fields":[{"key":"heads","type":"int","required":true,"min":1,"max":256},{"key":"headDim","type":"int","min":1,"max":1024,"computedDefault":"d/heads"},{"key":"bias","type":"bool","default":true},{"key":"mask","type":"string","default":"ctx-full","enum":["ctx-full"],"unsupported":["causal"]}]},{"key":"ffn","type":"object","default":{},"fields":[{"key":"kind","type":"string","default":"qswiglu","enum":["relu","swiglu","rswiglu","qswiglu"],"unsupported":["reglu","relu2","gelu","geglu"]},{"key":"hidden","type":"int","min":1,"max":65536,"computedDefault":"ffnHidden"},{"key":"bias","type":"bool","default":true}]},{"key":"norm","type":"object","default":{},"fields":[{"key":"kind","type":"string","default":"layernorm","enum":["layernorm","rmsnorm"]},{"key":"eps","type":"number","default":0.00001,"positive":true,"min":1.1754943508222875e-38},{"key":"bias","type":"bool","defaultByKind":{"layernorm":true,"rmsnorm":false},"unsupportedByKind":{"layernorm":[false]}}]},{"key":"typeEmbedding","type":"bool","default":true},{"key":"inputs","type":"object","required":true,"fields":[{"key":"ctx","type":"int","required":true,"min":1,"max":16777216},{"key":"cand","type":"int","min":1,"max":16777216}]},{"key":"projections","type":"array","required":true,"minItems":1,"maxItems":4096,"items":{"ref":"projection"}},{"key":"tokens","type":"object","required":true,"reserved":["step"],"fields":[{"key":"ctx","type":"array","required":true,"minItems":1,"maxItems":4096,"items":{"ref":"token"}},{"key":"cand","ref":"token"}]},{"key":"outputs","type":"object","required":true,"fields":[{"key":"cand","type":"object","fields":[{"key":"n","type":"int","required":true,"min":1,"max":1048576},{"key":"pooled","type":"bool","default":false}]},{"key":"ctx","type":"object","fields":[{"key":"n","type":"int","required":true,"min":1,"max":1048576}]}]},{"key":"weights","ref":"weights","required":true},{"key":"meta","type":"any"},{"key":"app","type":"object","open":true}]},"mlp":{"type":"object","reserved":[],"fields":[{"key":"format","type":"string","required":true},{"key":"version","type":"int","required":true},{"key":"kind","type":"string","required":true},{"key":"name","type":"string"},{"key":"inputs","type":"object","required":true,"fields":[{"key":"x","type":"int","required":true,"min":1,"max":16777216}]},{"key":"hidden","type":"array","required":true,"minItems":0,"maxItems":64,"items":{"type":"int","min":1,"max":65536}},{"key":"act","type":"string","default":"relu","enum":["relu","rsilu","qsilu","tanh"]},{"key":"bias","type":"bool","default":true},{"key":"outputs","type":"object","required":true,"fields":[{"key":"n","type":"int","required":true,"min":1,"max":1048576}]},{"key":"weights","ref":"weights","required":true},{"key":"meta","type":"any"},{"key":"app","type":"object","open":true}]}};
  // END GENERATED SCHEMA

  // ------------------------------------------------------------------------------------------------ errors
  class NnxError extends Error {
    constructor(code, path, message) {
      super(`${code}${path ? ' at ' + path : ''}: ${message}`);
      this.name = 'NnxError';
      this.code = code;
      this.path = path || '';
    }
  }
  const fail = (code, path, msg) => { throw new NnxError(code, path, msg); };
  const isObj = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
  const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
  const join = (p, k) => (p ? p + '.' + k : k);

  // ------------------------------------------------------------------------------------------------ text level (§2.5 layer 0)
  const LIM = SCHEMA.limits;

  function utf8Length(s) {
    let n = 0;
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i);
      if (c < 0x80) n += 1;
      else if (c < 0x800) n += 2;
      else if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length && (s.charCodeAt(i + 1) & 0xfc00) === 0xdc00) { n += 4; i++; }
      else n += 3;
    }
    return n;
  }

  // Depth (<= jsonDepth) and duplicate keys, on the raw text (JSON.parse cannot see duplicates). Invalid JSON may be reported
  // here or by JSON.parse afterwards: both are E_FORMAT.
  function scanText(text) {
    const n = text.length;
    const stack = []; // per open container: Set of keys (object) or null (array)
    let keyPos = false;
    let i = 0;
    while (i < n) {
      const ch = text.charCodeAt(i);
      if (ch === 0x22) {
        let j = i + 1;
        for (;;) {
          const q = text.indexOf('"', j);
          if (q < 0) fail('E_FORMAT', '', 'not JSON (unterminated string)');
          let k = q - 1, bs = 0;
          while (k > i && text.charCodeAt(k) === 0x5c) { bs++; k--; }
          if ((bs & 1) === 0) { j = q; break; }
          j = q + 1;
        }
        if (keyPos) {
          let key = text.slice(i + 1, j);
          if (key.indexOf('\\') >= 0) {
            try { key = JSON.parse(text.slice(i, j + 1)); } catch (e) { fail('E_FORMAT', '', 'not JSON (bad string escape)'); }
          }
          const set = stack[stack.length - 1];
          if (set.has(key)) fail('E_FORMAT', '', `duplicate key ${JSON.stringify(key)}`);
          set.add(key);
          keyPos = false;
        }
        i = j + 1;
        continue;
      }
      if (ch === 0x7b || ch === 0x5b) {
        stack.push(ch === 0x7b ? new Set() : null);
        if (stack.length > LIM.jsonDepth) fail('E_FORMAT', '', `nesting deeper than ${LIM.jsonDepth}`);
        keyPos = ch === 0x7b;
      } else if (ch === 0x7d || ch === 0x5d) {
        stack.pop();
        keyPos = false;
      } else if (ch === 0x2c) {
        keyPos = stack.length > 0 && stack[stack.length - 1] !== null;
      }
      i++;
    }
  }

  function parseText(text) {
    if (text.length > LIM.jsonBytes || (text.length > LIM.jsonBytes / 3 && utf8Length(text) > LIM.jsonBytes)) fail('E_FORMAT', '', 'JSON text larger than 512 MiB');
    if (text.charCodeAt(0) === 0xfeff) fail('E_FORMAT', '', 'byte order mark at the start');
    scanText(text);
    try {
      return JSON.parse(text);
    } catch (e) {
      return fail('E_FORMAT', '', 'not JSON (' + String(e && e.message).slice(0, 80) + ')');
    }
  }

  function decodeBytes(bytes) {
    const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    if (b.length > LIM.jsonBytes) fail('E_FORMAT', '', 'JSON text larger than 512 MiB');
    if (b.length >= 3 && b[0] === 0xef && b[1] === 0xbb && b[2] === 0xbf) fail('E_FORMAT', '', 'byte order mark at the start');
    let s;
    try {
      s = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(b);
    } catch (e) {
      return fail('E_FORMAT', '', 'not valid UTF-8');
    }
    return parseText(s);
  }

  // nesting depth of a given object (arrays and objects only; the outermost counts 1), as scanText counts brackets
  function objDepth(v, d) {
    const arr = Array.isArray(v);
    if (!arr && !isObj(v)) return;
    if (d > LIM.jsonDepth) fail('E_FORMAT', '', `nesting deeper than ${LIM.jsonDepth}`);
    if (arr) { for (const x of v) objDepth(x, d + 1); } else { for (const k of Object.keys(v)) objDepth(v[k], d + 1); }
  }

  function toObject(config) {
    if (typeof config === 'string') return parseText(config);
    if (config instanceof Uint8Array || config instanceof ArrayBuffer) return decodeBytes(config);
    if (Array.isArray(config) || isObj(config)) { objDepth(config, 1); return config; }
    return fail('E_FORMAT', '', 'config must be an object, JSON text or UTF-8 bytes');
  }

  // ------------------------------------------------------------------------------------------------ schema walk (§2.5 layers 1, 2)
  const PAT = {};
  for (const k of Object.keys(SCHEMA.patterns)) PAT[k] = new RegExp(SCHEMA.patterns[k]);

  function resolve(f) {
    if (!f.ref) return f;
    const base = SCHEMA.defs[f.ref];
    const out = Object.assign({}, base);
    for (const k of Object.keys(f)) if (k !== 'ref') out[k] = f[k];
    out.type = base.type;
    return out;
  }

  // deep copy of JSON data; keys are defined as own properties (o[k] = ... with k = "__proto__" would set the prototype; review R5)
  function copyJSON(v) {
    if (Array.isArray(v)) return v.map(copyJSON);
    if (isObj(v)) {
      const o = {};
      for (const k of Object.keys(v)) Object.defineProperty(o, k, { value: copyJSON(v[k]), writable: true, enumerable: true, configurable: true });
      return o;
    }
    return v;
  }

  const isIntVal = (v) => typeof v === 'number' && Number.isFinite(v) && Math.floor(v) === v;

  function walkValue(f, v, path) {
    switch (f.type) {
      case 'int': {
        if (!isIntVal(v)) fail('E_SCHEMA', path, `must be an integer, is ${JSON.stringify(v)}`);
        if (f.enum && !f.enum.includes(v)) fail(f.otherwise || 'E_VALUE', path, `must be one of ${JSON.stringify(f.enum)}, is ${v}`);
        if ((f.min !== undefined && v < f.min) || (f.max !== undefined && v > f.max)) fail('E_VALUE', path, `must be in ${f.min}..${f.max}, is ${v}`);
        return v === 0 ? 0 : v;
      }
      case 'number':
        if (typeof v !== 'number') fail('E_SCHEMA', path, `must be a number, is ${JSON.stringify(v)}`);
        if (f.positive && !(v > 0 && v < Infinity)) fail('E_VALUE', path, `must be a finite positive number, is ${v}`);
        if (f.min !== undefined && v < f.min) fail('E_VALUE', path, `must be >= ${f.min}, is ${v}`);
        return v;
      case 'bool':
        if (v !== true && v !== false) fail('E_SCHEMA', path, `must be true or false, is ${JSON.stringify(v)}`);
        return v;
      case 'string':
        if (typeof v !== 'string') fail('E_SCHEMA', path, `must be a string, is ${JSON.stringify(v)}`);
        if (f.pattern && !PAT[f.pattern].test(v)) fail('E_SCHEMA', path, `${JSON.stringify(v)} does not match the ${f.pattern} pattern`);
        if (f.enum && !f.enum.includes(v)) {
          if (f.unsupported && f.unsupported.includes(v)) fail('E_UNSUPPORTED', path, `${JSON.stringify(v)} is not supported in v1`);
          fail(f.otherwise || 'E_VALUE', path, `must be one of ${JSON.stringify(f.enum)}, is ${JSON.stringify(v)}`);
        }
        return v;
      case 'array': {
        if (!Array.isArray(v)) fail('E_SCHEMA', path, 'must be an array');
        if ((f.minItems !== undefined && v.length < f.minItems) || (f.maxItems !== undefined && v.length > f.maxItems))
          fail('E_VALUE', path, `must have ${f.minItems || 0}..${f.maxItems} items, has ${v.length}`);
        const it = resolve(f.items);
        const out = new Array(v.length);
        for (let i = 0; i < v.length; i++) out[i] = walkValue(it, v[i], `${path}[${i}]`);
        return out;
      }
      case 'intpair':
        if (!Array.isArray(v) || v.length !== 2 || !isIntVal(v[0]) || !isIntVal(v[1])) fail('E_SCHEMA', path, `must be an integer pair [a, b], is ${JSON.stringify(v)}`);
        return [v[0] === 0 ? 0 : v[0], v[1] === 0 ? 0 : v[1]];
      case 'object':
        return walkObject(f, v, path);
      case 'any':
        return copyJSON(v);
      default:
        throw new Error('schema: unknown type ' + f.type);
    }
  }

  function walkObject(f, obj, path) {
    if (!isObj(obj)) fail('E_SCHEMA', path, 'must be an object');
    if (f.open) return copyJSON(obj);
    for (const k of f.reserved || []) if (has(obj, k)) fail('E_UNSUPPORTED', join(path, k), 'reserved for a later version');
    const known = new Set(f.fields.map((x) => x.key));
    for (const k of Object.keys(obj)) if (!known.has(k)) fail('E_SCHEMA', join(path, k), 'unknown key');
    const out = {};
    for (const fld of f.fields) {
      const fs = resolve(fld);
      const p = join(path, fld.key);
      if (!has(obj, fld.key)) {
        if (fld.required) fail('E_SCHEMA', p, 'missing');
        if (fld.default !== undefined) out[fld.key] = fs.type === 'object' ? walkObject(fs, copyJSON(fld.default), p) : copyJSON(fld.default);
        continue;
      }
      out[fld.key] = walkValue(fs, obj[fld.key], p);
    }
    return out;
  }

  // canonical key order (schema order), dropping absent keys
  function reorder(f, v) {
    f = resolve(f);
    if (f.type === 'object' && !f.open && isObj(v)) {
      const o = {};
      for (const fld of f.fields) if (has(v, fld.key)) o[fld.key] = reorder(fld, v[fld.key]);
      return o;
    }
    if (f.type === 'array' && Array.isArray(v)) return v.map((x) => reorder(f.items, x));
    return v;
  }

  // ------------------------------------------------------------------------------------------------ cross-field rules (§2.5 layer 3)
  const ffnGate = (kind) => (kind === 'relu' ? 1 : 2);
  // the FFN kinds by name (the forward's switch); the default for a config without ffn.kind is the schema's (filled in by the
  // layer-2 walk), DEFAULT_FFN_KIND below only reads it
  const FFN_KINDS = { relu: 0, swiglu: 1, rswiglu: 2, qswiglu: 3 };
  const DEFAULT_FFN_KIND = SCHEMA.tfm.fields.find((f) => f.key === 'ffn').fields.find((f) => f.key === 'kind').default;
  // 1.5.0: norm.kind rmsnorm and norm.bias, whose default depends on the kind (the schema's defaultByKind; refused values in
  // unsupportedByKind); layer 3 step 15 below drops a value equal to the default from the canonical form
  const NORM_FIELD = (k) => SCHEMA.tfm.fields.find((f) => f.key === 'norm').fields.find((f) => f.key === k);
  const NORM_BIAS_DEFAULT = NORM_FIELD('bias').defaultByKind;
  const NORM_BIAS_UNSUP = NORM_FIELD('bias').unsupportedByKind || {};

  function finishTfm(c) {
    const pnames = new Map();
    c.projections.forEach((p, i) => {
      if (pnames.has(p.name)) fail('E_SCHEMA', `projections[${i}].name`, `duplicate projection name ${p.name}`);
      pnames.set(p.name, i);
    });
    const toks = c.tokens.ctx.map((t, i) => [t, `tokens.ctx[${i}]`]);
    if (c.tokens.cand !== undefined) toks.push([c.tokens.cand, 'tokens.cand']);
    const tnames = new Set();
    for (const [t, p] of toks) {
      if (tnames.has(t.name)) fail('E_SCHEMA', p + '.name', `duplicate token name ${t.name}`);
      tnames.add(t.name);
    }
    for (const [t, p] of toks) t.parts.forEach((pt, k) => { if (!pnames.has(pt.proj)) fail('E_SCHEMA', `${p}.parts[${k}].proj`, `no projection named ${pt.proj}`); });
    const A = c.attention;
    if (A.headDim === undefined) {
      if (c.d % A.heads !== 0) fail('E_SCHEMA', 'attention.headDim', 'required when d is not a multiple of heads');
      A.headDim = c.d / A.heads;
    }
    const hasT = c.tokens.cand !== undefined, hasO = c.outputs.cand !== undefined, hasI = c.inputs.cand !== undefined;
    if (hasT !== hasO || hasT !== hasI) fail('E_SCHEMA', hasT ? (hasO ? 'inputs.cand' : 'outputs.cand') : 'tokens.cand', 'tokens.cand, outputs.cand and inputs.cand must all be present or all absent');
    if (!hasT && c.outputs.ctx === undefined) fail('E_SCHEMA', 'outputs.ctx', 'a model without candidates needs outputs.ctx');
    if (has(c.weights, 'file') === has(c.weights, 'base64')) fail('E_SCHEMA', 'weights', 'exactly one of weights.file and weights.base64');
    if (A.heads * A.headDim > LIM.headsTimesHeadDim) fail('E_VALUE', 'attention.headDim', `heads * headDim = ${A.heads * A.headDim} > ${LIM.headsTimesHeadDim}`);
    if (c.ffn.hidden === undefined) c.ffn.hidden = c.ffn.kind === 'relu' ? 2 * c.d : Math.floor((4 * c.d + 1) / 3);
    const used = new Uint8Array(c.projections.length);
    for (const [t, p] of toks) {
      const dim = p === 'tokens.cand' ? c.inputs.cand : c.inputs.ctx;
      t.parts.forEach((pt, k) => {
        let w = 0;
        pt.cols.forEach(([a, b], r) => {
          if (a < 0 || a >= b || b > dim) fail('E_VALUE', `${p}.parts[${k}].cols[${r}]`, `[${a}, ${b}] must have 0 <= a < b <= ${dim}`);
          w += b - a;
        });
        const pi = pnames.get(pt.proj);
        if (w !== c.projections[pi].in) fail('E_VALUE', `${p}.parts[${k}].cols`, `width ${w} != projection ${pt.proj}.in = ${c.projections[pi].in}`);
        used[pi] = 1;
      });
    }
    c.projections.forEach((p, i) => { if (!used[i]) fail('E_VALUE', `projections[${i}]`, `projection ${p.name} is never used`); });
    for (const [t, p] of toks) {
      if (t.parts.length === 0 && p === 'tokens.cand') fail('E_VALUE', p + '.parts', 'the candidate token needs at least one part');
      if (t.parts.length === 0 && !c.typeEmbedding) fail('E_VALUE', p + '.parts', 'a token without parts needs typeEmbedding');
    }
    // 15 (1.5.0): norm.bias: a refused value, then a value equal to the kind's default leaves the canonical form
    const N = c.norm;
    if (has(N, 'bias')) {
      if ((NORM_BIAS_UNSUP[N.kind] || []).includes(N.bias)) fail('E_UNSUPPORTED', 'norm.bias', `${N.kind} with bias ${N.bias} is not supported`);
      if (N.bias === NORM_BIAS_DEFAULT[N.kind]) delete N.bias;
    }
  }

  function finishMlp(c) {
    if (has(c.weights, 'file') === has(c.weights, 'base64')) fail('E_SCHEMA', 'weights', 'exactly one of weights.file and weights.base64');
  }

  // ------------------------------------------------------------------------------------------------ tensor table (§2.6, §4.1)
  function layoutOf(c) {
    const T = [];
    const add = (name, shape) => T.push({ name, shape });
    if (c.kind === 'tfm') {
      const d = c.d, HD = c.attention.heads * c.attention.headDim, g = ffnGate(c.ffn.kind), h = c.ffn.hidden;
      const nb = has(c.norm, 'bias') ? c.norm.bias : NORM_BIAS_DEFAULT[c.norm.kind]; // 1.5.0: <norm>.bias iff the norm has a bias
      for (const p of c.projections) { add(`proj.${p.name}.weight`, [d, p.in]); if (p.bias) add(`proj.${p.name}.bias`, [d]); }
      if (c.typeEmbedding) { add('type_emb.ctx', [c.tokens.ctx.length, d]); if (c.tokens.cand !== undefined) add('type_emb.cand', [1, d]); }
      for (let l = 0; l < c.layers; l++) {
        const b = `blocks.${l}.`;
        add(b + 'ln1.weight', [d]); if (nb) add(b + 'ln1.bias', [d]);
        add(b + 'attn.qkv.weight', [3 * HD, d]); if (c.attention.bias) add(b + 'attn.qkv.bias', [3 * HD]);
        add(b + 'attn.proj.weight', [d, HD]); if (c.attention.bias) add(b + 'attn.proj.bias', [d]);
        add(b + 'ln2.weight', [d]); if (nb) add(b + 'ln2.bias', [d]);
        add(b + 'ffn.ff1.weight', [g * h, d]); if (c.ffn.bias) add(b + 'ffn.ff1.bias', [g * h]);
        add(b + 'ffn.ff2.weight', [d, h]); if (c.ffn.bias) add(b + 'ffn.ff2.bias', [d]);
      }
      add('lnf.weight', [d]); if (nb) add('lnf.bias', [d]);
      if (c.outputs.cand !== undefined) {
        const n = c.outputs.cand.n;
        add('head.cand.weight', [n, d]);
        if (c.outputs.cand.pooled) add('head.cand.pool_weight', [n, d]);
        add('head.cand.bias', [n]);
      }
      if (c.outputs.ctx !== undefined) { add('head.ctx.weight', [c.outputs.ctx.n, d]); add('head.ctx.bias', [c.outputs.ctx.n]); }
    } else {
      const dims = [c.inputs.x].concat(c.hidden, [c.outputs.n]);
      for (let l = 0; l + 1 < dims.length; l++) { add(`mlp.${l}.weight`, [dims[l + 1], dims[l]]); if (c.bias) add(`mlp.${l}.bias`, [dims[l + 1]]); }
    }
    let off = 0, params = 0;
    for (const t of T) {
      t.numel = t.shape.reduce((a, b) => a * b, 1);
      t.offset = off;
      off = Math.ceil((off + 4 * t.numel) / 64) * 64;
      params += t.numel;
    }
    let cacheBytes = 0;
    if (c.kind === 'tfm' && c.tokens.cand !== undefined) {
      cacheBytes = 32 + (c.outputs.cand.pooled ? 8 * c.outputs.cand.n : 0) + c.layers * 2 * c.tokens.ctx.length * c.attention.heads * c.attention.headDim * 4;
    }
    return { tensors: T, bytes: off, params, cacheBytes };
  }

  function checkLimits(c, lay) {
    if (lay.params > LIM.params) fail('E_VALUE', '', `${lay.params} parameters > ${LIM.params}`);
    if (lay.cacheBytes > LIM.cacheBytes) fail('E_VALUE', '', `KV cache ${lay.cacheBytes} bytes > ${LIM.cacheBytes}`);
    if (has(c.weights, 'base64') && lay.bytes > LIM.base64Bytes) fail('E_VALUE', 'weights.base64', `embedded weights ${lay.bytes} bytes > ${LIM.base64Bytes}`);
  }

  // full validation of a config object (layers 1..3) -> { c: canonical, lay }
  function validateObject(obj) {
    if (!isObj(obj)) fail('E_FORMAT', '', 'not a JSON object');
    if (obj.format !== SCHEMA.format) fail('E_FORMAT', 'format', `must be ${JSON.stringify(SCHEMA.format)}`);
    if (!has(obj, 'version')) fail('E_SCHEMA', 'version', 'missing');
    if (!isIntVal(obj.version)) fail('E_SCHEMA', 'version', 'must be an integer');
    if (obj.version !== SCHEMA.version) fail('E_VERSION', 'version', `format version ${obj.version} (this reader knows ${SCHEMA.version})`);
    if (!has(obj, 'kind')) fail('E_SCHEMA', 'kind', 'missing');
    if (typeof obj.kind !== 'string' || !SCHEMA.kinds.includes(obj.kind)) fail('E_SCHEMA', 'kind', `unknown kind ${JSON.stringify(obj.kind)}`);
    const spec = SCHEMA[obj.kind];
    const c = walkObject(spec, obj, '');
    if (c.kind === 'tfm') finishTfm(c); else finishMlp(c);
    const lay = layoutOf(c);
    checkLimits(c, lay);
    return { c: reorder(spec, c), lay };
  }

  function validate(config) {
    return validateObject(toObject(config)).c;
  }

  // ------------------------------------------------------------------------------------------------ identity / modelId (§4.4)
  const DV = new DataView(new ArrayBuffer(8));
  function f64hex(v) {
    DV.setFloat64(0, v);
    return DV.getUint32(0).toString(16).padStart(8, '0') + DV.getUint32(4).toString(16).padStart(8, '0');
  }
  function identityText(c) {
    const ser = (v, path) => {
      if (path === 'norm.eps') return JSON.stringify('f64:' + f64hex(v));
      if (typeof v === 'number') { if (!Number.isInteger(v)) throw new Error('identity: non-integer ' + path); return String(v); }
      if (typeof v === 'boolean' || typeof v === 'string') return JSON.stringify(v);
      if (Array.isArray(v)) return '[' + v.map((x) => ser(x, path + '[]')).join(',') + ']';
      return '{' + Object.keys(v).map((k) => JSON.stringify(k) + ':' + ser(v[k], path ? path + '.' + k : k)).join(',') + '}';
    };
    const o = {};
    for (const k of Object.keys(c)) if (k !== 'name' && k !== 'meta' && k !== 'app' && k !== 'weights') o[k] = c[k];
    return ser(o, '');
  }
  function modelIdOf(c, binSha) {
    return SHA.sha256HexOfString(identityText(c) + '\n' + binSha);
  }

  // ------------------------------------------------------------------------------------------------ strict base64 (§4.2)
  const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const B64V = new Int16Array(128).fill(-1);
  for (let i = 0; i < 64; i++) B64V[B64.charCodeAt(i)] = i;
  function b64decodeStrict(s, path) {
    const n = s.length;
    if (n % 4 !== 0 || !PAT.base64.test(s)) fail('E_FORMAT', path, 'not strict base64 (alphabet / padding / length)');
    let pad = 0;
    if (n && s.charCodeAt(n - 1) === 61) pad++;
    if (n > 1 && s.charCodeAt(n - 2) === 61) pad++;
    const out = new Uint8Array((n / 4) * 3 - pad);
    let o = 0;
    for (let i = 0; i < n; i += 4) {
      const a = B64V[s.charCodeAt(i)], b = B64V[s.charCodeAt(i + 1)];
      const c2 = s.charCodeAt(i + 2), d2 = s.charCodeAt(i + 3);
      const c = c2 === 61 ? 0 : B64V[c2], d = d2 === 61 ? 0 : B64V[d2];
      const v = (a << 18) | (b << 12) | (c << 6) | d;
      if (o < out.length) out[o++] = v >>> 16;
      if (o < out.length) out[o++] = (v >>> 8) & 255;
      if (o < out.length) out[o++] = v & 255;
      if (i + 4 === n) {
        if (pad === 2 && (b & 15) !== 0) fail('E_FORMAT', path, 'base64: nonzero trailing bits');
        if (pad === 1 && (c & 3) !== 0) fail('E_FORMAT', path, 'base64: nonzero trailing bits');
      }
    }
    return out;
  }
  function b64encode(bytes) {
    let s = '';
    const n = bytes.length;
    let i = 0;
    const parts = [];
    for (; i + 2 < n; i += 3) {
      const v = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
      s += B64[v >>> 18] + B64[(v >>> 12) & 63] + B64[(v >>> 6) & 63] + B64[v & 63];
      if (s.length > 65536) { parts.push(s); s = ''; }
    }
    if (i < n) {
      const v = (bytes[i] << 16) | ((i + 1 < n ? bytes[i + 1] : 0) << 8);
      s += B64[v >>> 18] + B64[(v >>> 12) & 63] + (i + 1 < n ? B64[(v >>> 6) & 63] : '=') + '=';
    }
    parts.push(s);
    return parts.join('');
  }

  // ------------------------------------------------------------------------------------------------ correctly rounded sqrt (§5.5)
  const SPLIT = 134217729; // 2^27 + 1
  const F64 = new Float64Array(1), U32 = new Uint32Array(F64.buffer);
  const LE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
  const HI = LE ? 1 : 0, LO = LE ? 0 : 1;
  const P2_1000 = 2 ** 1000, P2_M1000 = 2 ** -1000, P2_500 = 2 ** 500, P2_M500 = 2 ** -500, P2_M900 = 2 ** -900, P2_900 = 2 ** 900;
  const P2_M40 = 2 ** -40;
  let nSqrtFix = 0, nSqrtExact = 0;

  function crsqrt(x) {
    const r = Math.sqrt(x);
    if (!(x > 0) || x === Infinity) return r; // +-0, negative, NaN, +Inf: IEEE special values
    if (x < P2_M900) return crsqrt(x * P2_1000) * P2_M500;
    if (x > P2_900) return crsqrt(x * P2_M1000) * P2_500;
    return sqrtFix(x, r);
  }
  // here 2^-900 <= x <= 2^900, so r is normal, r*r and the Dekker error terms neither overflow nor underflow
  function sqrtFix(x, r) {
    for (let it = 0; it < 4; it++) {
      F64[0] = r;
      const hi = U32[HI], ex = (hi >>> 20) & 0x7ff;
      const pow2 = (hi & 0xfffff) === 0 && U32[LO] === 0;
      U32[HI] = (ex - 52) << 20; U32[LO] = 0;
      const u = F64[0]; // ulp above r
      const ul = pow2 ? 0.5 * u : u; // ulp below r
      const P = r * r;
      const cs = SPLIT * r, rh = cs - (cs - r), rl = r - rh;
      const Q = ((rh * rh - P) + rh * rl + rl * rh) + rl * rl; // r*r = P + Q exactly
      const rho = (x - P) - Q; // ~ x - r^2 (x - P is exact: P is within a factor 2 of x)
      const up = r * u + 0.25 * u * u, dn = r * ul - 0.25 * ul * ul; // (r + u/2)^2 - r^2, r^2 - (r - ul/2)^2
      const m = P2_M40 * up;
      if (rho < up - m && rho > -dn + m) return r;
      if (rho > up + m) { nSqrtFix++; r = r + u; continue; }
      if (rho < -dn - m) { nSqrtFix++; r = r - ul; continue; }
      break;
    }
    return sqrtExact(x, r);
  }
  // exact decision with BigInt near a rounding midpoint (probability ~2^-50)
  function bitsOf(v) { DV.setFloat64(0, v); return DV.getBigUint64(0); }
  function fromBits(b) { DV.setBigUint64(0, b); return DV.getFloat64(0); }
  function mantExp(v) { // v positive finite: v = M * 2^E, M integer
    const b = bitsOf(v), e = Number((b >> 52n) & 0x7ffn), f = b & 0xfffffffffffffn;
    return e === 0 ? [f, -1074] : [f | (1n << 52n), e - 1075];
  }
  function cmpScaled(A, ea, B, eb) { // sign of A*2^ea - B*2^eb (A, B >= 0 BigInt)
    const e = Math.min(ea, eb);
    const a = A << BigInt(ea - e), b = B << BigInt(eb - e);
    return a > b ? 1 : a < b ? -1 : 0;
  }
  function sqrtExact(x, r) {
    nSqrtExact++;
    const [X, ex] = mantExp(x);
    for (let it = 0; it < 64; it++) {
      const [R, er] = mantExp(r); // r normal: R in [2^52, 2^53)
      const up = 2n * R + 1n; // (r + u/2) = up * 2^(er-1)
      if (cmpScaled(X, ex, up * up, 2 * er - 2) >= 0) { r = fromBits(bitsOf(r) + 1n); continue; }
      const lo = R === 1n << 52n ? 4n * R - 1n : 2n * R - 1n, el = R === 1n << 52n ? er - 2 : er - 1; // r - ul/2
      if (cmpScaled(X, ex, lo * lo, 2 * el) <= 0) { r = fromBits(bitsOf(r) - 1n); continue; }
      return r;
    }
    throw new Error('crsqrt: no convergence');
  }

  // ------------------------------------------------------------------------------------------------ trace (appendix A)
  const M64 = (1n << 64n) - 1n;
  const QNAN = 0x7ff8000000000000n;
  function smix(x) {
    let z = (x + 0x9e3779b97f4a7c15n) & M64;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & M64;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & M64;
    return z ^ (z >> 31n);
  }
  class Tracer {
    constructor(list) { this.sum = 0n; this.keepList = !!list; this.list = null; }
    begin() { this.sum = 0n; if (this.keepList) this.list = []; }
    add(kind, l, t, i, v) {
      const id = (BigInt(kind) << 56n) | (BigInt(l) << 48n) | (BigInt(t) << 28n) | BigInt(i);
      const bits = v !== v ? QNAN : bitsOf(v);
      this.sum = (this.sum + smix(id ^ smix(bits))) & M64;
      if (this.list) this.list.push([id, bits]);
    }
    end() { const s = this.sum; this.sum = 0n; return s; }
  }
  const CAND_T = (1 << 20) - 1;

  // ------------------------------------------------------------------------------------------------ load (§4.3)
  function getBin(c, weights, path) {
    if (has(c.weights, 'base64')) {
      if (weights !== undefined && weights !== null) fail('E_ARG', 'weights', 'the config embeds its weights (weights.base64): do not pass weights');
      return b64decodeStrict(c.weights.base64, 'weights.base64');
    }
    if (weights === undefined || weights === null) fail('E_ARG', 'weights', `pass the bytes of ${c.weights.file}`);
    if (weights instanceof ArrayBuffer) return new Uint8Array(weights);
    if (weights instanceof Uint8Array) return weights;
    if (ArrayBuffer.isView(weights)) return new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
    return fail('E_ARG', 'weights', 'weights must be an ArrayBuffer or Uint8Array');
  }

  // §2.7: the coefficients rsilu.js uses. The MLP's rsilu uses the 9 doubles (RSiLU.COEFFS); the rswiglu gate uses their float32
  // roundings inside RSiLU.rsiluF32, which are not exported: so their float32 bit patterns are checked, and rsiluF32 itself is
  // compared bit for bit with this file's own float32 evaluation from the 9 float32 hex values on rsProbe(): 22 special inputs and
  // 4096 float32 values (fixed xorshift32 sequence; magnitudes log-uniform in 2^-3 .. 2^4, 2^-12 .. 2^21, 2^-30 .. 2^26: 2048 /
  // 1536 / 512 values). Tested (T10 c): every single
  // change of rsiluF32 that alters any result on 1M random float32 inputs -- each coefficient (and the constants 1, 2) +-1 ulp,
  // each of the 18 roundings left out, no guard, max instead of the select, the double RSiLU rounded once -- changes at least
  // one rsProbe() result. Cost: about 0.3 ms, once per process (only when a model uses rswiglu or rsilu).
  const RS_F32_HEX = { n: [0x3f800000, 0xbe23f8f7, 0x3bcb7519], d: [0x40000000, 0x3f30a83e, 0x3e9ff481, 0x3e13a30b, 0xbc1d76a7, 0x3c1001a3] };
  const F4 = new DataView(new ArrayBuffer(4));
  const f32bits = (v) => { F4.setFloat32(0, v); return F4.getUint32(0); };
  const f32of = (b) => { F4.setUint32(0, b); return F4.getFloat32(0); };
  const RS_N32 = RS_F32_HEX.n.map(f32of), RS_D32 = RS_F32_HEX.d.map(f32of);
  function rsiluF32Own(x) { // the float32 canonical order (DESIGN.md §2.7), independent of rsilu.js
    const n = RS_N32, d = RS_D32;
    const xf = fround(x);
    let t = Math.abs(xf);
    if (t > 1e6) t = 1e6;
    let N = n[2];
    N = fround(fround(N * t) + n[1]); N = fround(fround(N * t) + n[0]);
    let D = d[5];
    for (let k = 4; k >= 0; k--) D = fround(fround(D * t) + d[k]);
    return fround((xf < 0 ? 0 : xf) + fround(fround(-t * N) / D));
  }
  function rsProbe() {
    const p = [0, -0, 1, -1, 0.5, -3.75, 2.5e-3, 7.125, -11.5, 31, -64.25, 999999.5, -999999.5, 1e6, -1e6, 1000000.0625, 3e6, -2e7,
      1e-39, Infinity, -Infinity, NaN];
    let s = 0x9e3779b9;
    const next = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s; };
    // magnitude 2^e * (1 + m / 2^23), sign from the top bit; e uniform in [-3, 3] (2048 values: where a coefficient's last bit
    // matters least often), [-12, 20] (1536) and [-30, 25] (512)
    const at = (lo, hi, k) => { for (let i = 0; i < k; i++) { const r = next(); p.push(fround((r >>> 31 ? -1 : 1) * (1 + (next() >>> 9) / 8388608) * 2 ** (lo + (r & 0xffff) % (hi - lo + 1)))); } };
    at(-3, 3, 2048); at(-12, 20, 1536); at(-30, 25, 512);
    return p;
  }
  let rsiluChecked = 0; // 1 = passed
  function checkRsiluCoeffs() {
    if (rsiluChecked === 1) return;
    const want = { n: ['3ff0000000000000', 'bfc47f1ede3bd217', '3f796ea31d8d831e'],
      d: ['4000000000000000', '3fe61507b57965ae', '3fd3fe9027e534a2', '3fc27461670e749e', 'bf83aed4ec8ee0f6', '3f82003460bda4e7'] };
    const C = RSiLU.COEFFS;
    const ok = C && Array.isArray(C.n) && Array.isArray(C.d) && C.n.length === 3 && C.d.length === 6 && C.TMAX === 1e6 &&
      C.n.every((v, i) => f64hex(v) === want.n[i]) && C.d.every((v, i) => f64hex(v) === want.d[i]);
    if (!ok) fail('E_UNSUPPORTED', '', 'rsilu.js coefficients differ from the rswiglu definition (DESIGN.md §2.7)');
    const okF = typeof rsiluF32 === 'function' && C.n.every((v, i) => f32bits(fround(v)) === RS_F32_HEX.n[i]) &&
      C.d.every((v, i) => f32bits(fround(v)) === RS_F32_HEX.d[i]) &&
      rsProbe().every((x) => { const a = rsiluF32(x), b = rsiluF32Own(x); return (a !== a && b !== b) || (a === b && 1 / a === 1 / b); });
    if (!okF) fail('E_UNSUPPORTED', '', 'rsilu.js float32 RSiLU (rsiluF32) differs from the rswiglu gate definition (DESIGN.md §2.7)');
    rsiluChecked = 1;
  }

  // §2.7 (1.2.0): the constant of the qswiglu gate. qsilu.js's qsiluF32 uses a' = fround(a) of the exported double a: a's
  // double and float32 bit patterns are checked (QSiLU.COEFFS: a, aF32, n = [1], d = [2, 0, a], TMAX), and qsiluF32 itself is
  // compared bit for bit with this file's own float32 QSiLU (from the float32 hex 3fda6e84) on qProbe(): 22 special inputs, 10
  // inputs that catch a' left in double, and 4096 float32 values (the same xorshift32 scheme as rsProbe, another seed). Tested (T11 c): every single change of qsiluF32
  // that alters any result on 1M random float32 inputs -- a +-1 ulp or in double, the constant 2 +-1 ulp, each of the 5 roundings
  // left out, D * t + 2 fused, no guard, max instead of the select, the double QSiLU rounded once -- changes at least one qProbe()
  // result. Cost: well under 1 ms, once per process (only when a model uses qswiglu).
  const QS_AF32_HEX = 0x3fda6e84, QS_A_HEX = '3ffb4dd0800ddac2';
  const QS_AF32 = f32of(QS_AF32_HEX);
  function qsiluF32Own(x) { // the float32 canonical order (DESIGN.md §2.7), independent of qsilu.js
    const xf = fround(x);
    let t = Math.abs(xf);
    if (t > 1e6) t = 1e6;
    let D = fround(QS_AF32 * t);
    D = fround(D * t);
    D = fround(D + 2);
    return fround((xf < 0 ? 0 : xf) + fround((-t) / D));
  }
  function qProbe() {
    // specials (as float32 values: the gate passes only float32 values), then 10 inputs where a' in double instead of float32
    // changes the result (found by a search over 4M random float32 values: about 1 in 2,800, all negative)
    const p = [0, -0, 1, -1, 0.5, -3.75, 2.5e-3, 7.125, -11.5, 31, -64.25, 999999.5, -999999.5, 1e6, -1e6, 1000000.0625, 3e6, -2e7,
      1e-39, Infinity, -Infinity, NaN, -320.3470764160156, -100082.28125, -5.034689426422119, -110.5638656616211, -55225.51171875,
      -0.5812638401985168, -5.51141881942749, -12.179604530334473, -6.268129825592041, -2937.610595703125].map(fround);
    let s = 0x7f4a7c15;
    const next = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s; };
    const at = (lo, hi, k) => { for (let i = 0; i < k; i++) { const r = next(); p.push(fround((r >>> 31 ? -1 : 1) * (1 + (next() >>> 9) / 8388608) * 2 ** (lo + (r & 0xffff) % (hi - lo + 1)))); } };
    at(-3, 3, 2048); at(-12, 20, 1536); at(-30, 25, 512);
    return p;
  }
  function qsiluConstsOk() { // QSiLU.COEFFS: a (double and float32 bits), n = [1], d = [2, 0, a], TMAX
    const C = QSiLU.COEFFS;
    return !!(C && typeof C.a === 'number' && f64hex(C.a) === QS_A_HEX && C.TMAX === 1e6 && Array.isArray(C.n) && C.n.length === 1 && C.n[0] === 1 &&
      Array.isArray(C.d) && C.d.length === 3 && f64hex(C.d[0]) === '4000000000000000' && f64hex(C.d[1]) === '0000000000000000' && f64hex(C.d[2]) === QS_A_HEX &&
      f32bits(fround(C.a)) === QS_AF32_HEX && typeof C.aF32 === 'number' && f64hex(C.aF32) === f64hex(QS_AF32));
  }
  let qsiluChecked = 0; // 1 = passed
  function checkQsiluConsts() {
    if (qsiluChecked === 1) return;
    const ok = qsiluConstsOk();
    if (!ok) fail('E_UNSUPPORTED', '', 'qsilu.js constants differ from the qswiglu definition (DESIGN.md §2.7)');
    const okF = typeof qsiluF32 === 'function' &&
      qProbe().every((x) => { const a = qsiluF32(x), b = qsiluF32Own(x); return (a !== a && b !== b) || (a === b && 1 / a === 1 / b); });
    if (!okF) fail('E_UNSUPPORTED', '', 'qsilu.js float32 QSiLU (qsiluF32) differs from the qswiglu gate definition (DESIGN.md §2.7)');
    qsiluChecked = 1;
  }

  // §2.7 (1.4.0): the MLP's qsilu activation is qsilu.js's double QSiLU (qsilu: a in double, every operation a double one). The
  // constants are checked as for the qswiglu gate (qsiluConstsOk), and qsilu itself is compared bit for bit with this file's own
  // double QSiLU (from the double hex 3ffb4dd0800ddac2) on qProbeD(): the qProbe() values and 4096 doubles with full 53-bit
  // significands (xorshift32, magnitudes log-uniform in 2^-3 .. 2^3, 2^-12 .. 2^20, 2^-30 .. 2^25: 2048 / 1536 / 512 values) and
  // a few double specials (subnormals, around the 1e6 guard, 1e300). Tested (T14 d): every single change of qsilu that alters any
  // result on 1M reference inputs -- a +-1 ulp or in float32, the constant 2 +-1 ulp, D * t + 2 fused, the product order, a
  // reciprocal, no guard, max instead of the select, the float32 QSiLU -- changes at least one qProbeD() result. Cost: well under
  // 1 ms, once per process (only when a model uses the MLP's qsilu).
  const QS_A = (() => { const v = new DataView(new ArrayBuffer(8)); v.setBigUint64(0, BigInt('0x' + QS_A_HEX)); return v.getFloat64(0); })();
  function qsiluDOwn(x) { // the double canonical order (DESIGN.md §2.7), independent of qsilu.js
    let t = Math.abs(x);
    if (t > 1e6) t = 1e6;
    let D = QS_A * t;
    D = D * t;
    D = D + 2;
    return (x < 0 ? 0 : x) + (-t) / D;
  }
  function qProbeD() {
    const p = qProbe().concat([5e-324, -5e-324, 2.2250738585072014e-308, -2.2250738585072014e-308, 1e-300, -1e-300, 1e300, -1e300,
      999999.9999999999, -999999.9999999999, 1000000.0000000001, -1000000.0000000001, 0.1, -0.1, 1 / 3, -2 / 3, Math.PI, -Math.E]);
    let s = 0x2c1b3c6d;
    const next = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s; };
    // magnitude 2^e * (1 + m / 2^52) with a 52-bit m from two draws, sign from the top bit of the first
    const at = (lo, hi, k) => { for (let i = 0; i < k; i++) { const r = next(); const m = (next() >>> 6) * 2 ** 26 + (next() >>> 6); p.push((r >>> 31 ? -1 : 1) * (1 + m / 2 ** 52) * 2 ** (lo + (r & 0xffff) % (hi - lo + 1))); } };
    at(-3, 3, 2048); at(-12, 20, 1536); at(-30, 25, 512);
    return p;
  }
  let qsiluDChecked = 0; // 1 = passed
  function checkQsiluD() {
    if (qsiluDChecked === 1) return;
    if (!qsiluConstsOk()) fail('E_UNSUPPORTED', '', 'qsilu.js constants differ from the qsilu definition (DESIGN.md §2.7)');
    const ok = typeof qsilu === 'function' && qProbeD().every((x) => Object.is(qsilu(x), qsiluDOwn(x)));
    if (!ok) fail('E_UNSUPPORTED', '', 'qsilu.js double QSiLU (qsilu) differs from the MLP qsilu definition (DESIGN.md §2.7)');
    qsiluDChecked = 1;
  }

  // §2.7 (1.6.0): the MLP's tanh activation is rtanh.js's RTanh (common/rtanh: x P(s) / Q(s) with s = x * x in double, +-1 for
  // |x| > c, clamped to [-1, 1]; not Math.tanh). Its constants RTanh.COEFFS (c, p[0..9], q[0..10]) are compared bit for bit with the
  // hex bits below (common/rtanh/rtanh.json: c_hex, p_hex, q_hex), and rtanh itself bit for bit with this file's own RTanh (rtanhOwn,
  // from those bits, the canonical order) on tProbe(): 34 specials (zeros, NaN, infinities, subnormals, 2^-30, c and its
  // neighbours, huge values); 26 inputs, 2 for each of 13 one-ulp coefficient changes (p7, p8, p9, q8, q9, q10 up and down, q1 up)
  // that change the result there (the same inputs as infer/tools/make-probe.js's tanh cases; rare for the high coefficients: a
  // search over random doubles, half of them in [12, 17.8], drew 1.9 million (q10 + 1 ulp) and 3.9 million (q10 - 1 ulp) inputs
  // to find 3 each); 4096 doubles with full 53-bit significands (xorshift32; |x| = m * 2^e, m in [1, 2), e uniform in [-3, 4]: 2048
  // values, e uniform in [-30, 5]: 1024 values; uniform in [12, 17.8]: 1024 values); and +-(c - 10 ulp), +-(c + 17 ulp), the
  // nearest doubles below and above c where the quotient is not +-1 (make-probe.js's threshold case: a threshold moved in the code
  // changes one of them). It runs when a tanh MLP is loaded, and through selfTest()'s golden model golden-mlp-tanh at every load()
  // of any model until the self-test has passed (unless _noSelfTest); after it has passed once, it is skipped.
  const RT_HEX = { c: '4033100000000000',
    p: ['3ff0000000000000', '3fc38b22746f8c5a', '3f7903a957b3316b', '3f19df7ddb8ba369', '3ea97c623af441c4', '3e296b1ee35ac003', '3d99910d16a8a3fc',
      '3cf830d25f0c6915', '3c4219c82e035bc8', '3b6b7cf978146a78'],
    q: ['3ff0000000000000', '3fdf1ae68f8d1b82', '3fa1ce97bad515f9', '3f4c1bc21000dddd', '3ee3cfdc7202667a', '3e6bae4f1dff70bf', '3de3b017b845d1aa',
      '3d4b8906f4ca2032', '3ca0e8b001e5df56', '3bdbdffdbc633912', '3aea10f6581b3021'] };
  const f64ofHex = (h) => { const v = new DataView(new ArrayBuffer(8)); v.setBigUint64(0, BigInt('0x' + h)); return v.getFloat64(0); };
  const RT_C = f64ofHex(RT_HEX.c), RT_P = RT_HEX.p.map(f64ofHex), RT_Q = RT_HEX.q.map(f64ofHex);
  function rtanhOwn(x) { // the double canonical order (DESIGN.md §2.7), independent of rtanh.js
    if (Math.abs(x) > RT_C) return x < 0 ? -1 : 1;
    const s = x * x;
    let P = RT_P[9] * s;
    P = P + RT_P[8];
    for (let k = 7; k >= 0; k--) { P = P * s; P = P + RT_P[k]; }
    let Q = RT_Q[10] * s;
    Q = Q + RT_Q[9];
    for (let k = 8; k >= 0; k--) { Q = Q * s; Q = Q + RT_Q[k]; }
    let y = x * P;
    y = y / Q;
    y = y > 1 ? 1 : y;
    return y < -1 ? -1 : y;
  }
  function tProbe() {
    const up = (v) => { const d = new DataView(new ArrayBuffer(8)); d.setFloat64(0, v); d.setBigUint64(0, d.getBigUint64(0) + 1n); return d.getFloat64(0); };
    const p = [0, -0, NaN, Infinity, -Infinity, 5e-324, -5e-324, 2.2250738585072014e-308, -1e-310, 2 ** -30, -(2 ** -30) * (1 + 2 ** -52), 2 ** -29,
      1e-300, -1e-160, 1e-8, 2.6178217030016602e-08, 0.5, -1, 1, 2.5, -3.75, 9.0109, -15.68677, 17.0808, -17.734, RT_C, -RT_C, up(RT_C),
      -19.062499999999996, 20, -25, 1e200, -1e300, 1.7976931348623157e308,
      17.50249084797098, -12.447253058697479, 13.744304252549416, -16.693435564062213, 15.450690897302529, -16.576648622822013,
      15.043799645200195, -17.71541535988789, 15.55500790098824, -17.424646991012505, 17.535091994045708, -15.698050925113774, 2.738065663277592,
      -3.533170619285019, 16.4906169834897, -17.753290222491678, 15.24211458969474, -16.4442754183166, 17.782816283086667, -15.234632682008288,
      16.314111340709857, -17.23827976552846, 17.73605269358922, -15.985027412869092, 16.326444680081728, -17.76933069402549];
    let s = 0x5be0cd19;
    const next = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s; };
    const sig = () => 1 + ((next() >>> 6) * 2 ** 26 + (next() >>> 6)) / 2 ** 52; // 1 + a 52-bit fraction
    // magnitude 2^e * sig() with e uniform in [lo, hi], sign from the top bit of the first draw
    const at = (lo, hi, k) => { for (let i = 0; i < k; i++) { const r = next(); p.push((r >>> 31 ? -1 : 1) * sig() * 2 ** (lo + (r & 0xffff) % (hi - lo + 1))); } };
    at(-3, 4, 2048); at(-30, 5, 1024);
    for (let i = 0; i < 1024; i++) { const r = next(); p.push((r >>> 31 ? -1 : 1) * (12 + (sig() - 1) * 5.8)); }
    const lo = 19.062499999999964, hi = 19.06250000000006; // c - 10 ulp, c + 17 ulp (the threshold)
    p.push(lo, -hi, hi, -lo);
    return p;
  }
  function rtanhConstsOk() { // RTanh.COEFFS: c, p (10), q (11), bit for bit
    const C = RTanh.COEFFS;
    const same = (v, h) => typeof v === 'number' && f64hex(v) === h;
    return !!(C && same(C.c, RT_HEX.c) && Array.isArray(C.p) && C.p.length === 10 && C.p.every((v, i) => same(v, RT_HEX.p[i])) &&
      Array.isArray(C.q) && C.q.length === 11 && C.q.every((v, i) => same(v, RT_HEX.q[i])));
  }
  let rtanhChecked = 0; // 1 = passed
  function checkRtanh() {
    if (rtanhChecked === 1) return;
    if (!rtanhConstsOk()) fail('E_UNSUPPORTED', '', 'rtanh.js constants differ from the tanh definition (DESIGN.md §2.7)');
    const ok = typeof rtanh === 'function' && tProbe().every((x) => Object.is(rtanh(x), rtanhOwn(x)));
    if (!ok) fail('E_UNSUPPORTED', '', 'rtanh.js RTanh (rtanh) differs from the MLP tanh definition (DESIGN.md §2.7)');
    rtanhChecked = 1;
  }

  // §2.7 (1.1.0): an rswiglu model written by nnx-tfm < 1.1.0 (the double gate) is refused: meta.producer "nnx-tfm X.Y.Z..." with
  // X.Y.Z < 1.1.0, or (fit.py's exports before 1.1.0) meta.fit without meta.producer. Other producers / no meta: not checked.
  const PRODUCER_RE = /^nnx-tfm ([0-9]{1,9})\.([0-9]{1,9})\.([0-9]{1,9})(?![0-9])/;
  function checkOldRswiglu(c) {
    if (c.kind !== 'tfm' || c.ffn.kind !== 'rswiglu' || !isObj(c.meta)) return;
    const msg = (who) => `rswiglu became the float32 gate in nnx-tfm 1.1.0; this file was ${who} (double gate): re-export it with nnx-tfm >= 1.1.0 (DESIGN.md §2.7)`;
    if (!has(c.meta, 'producer')) {
      if (has(c.meta, 'fit') && isObj(c.meta.fit)) fail('E_UNSUPPORTED', 'meta.fit', msg('exported by fit.py before 1.1.0'));
      return;
    }
    const p = c.meta.producer;
    const m = typeof p === 'string' ? PRODUCER_RE.exec(p) : null;
    if (!m) return;
    const v = [Number(m[1]), Number(m[2]), Number(m[3])];
    if (v[0] > 1 || (v[0] === 1 && v[1] >= 1)) return;
    fail('E_UNSUPPORTED', 'meta.producer', msg(`written by nnx-tfm ${v.join('.')}`));
  }

  let selfTested = 0; // 0 = not yet, 1 = passed (set by selfTest)
  function load(config, weights, opts) {
    opts = opts || {};
    const { c, lay } = validateObject(toObject(config));
    // §4.3 2: tensor table and bytes
    const tt = c.weights.tensors;
    if (tt.length !== lay.tensors.length) fail('E_SHAPE', 'weights.tensors', `${tt.length} tensors, the config implies ${lay.tensors.length}`);
    for (let i = 0; i < tt.length; i++) {
      const a = tt[i], b = lay.tensors[i];
      if (a.name !== b.name || a.offset !== b.offset || a.shape.length !== b.shape.length || a.shape.some((v, k) => v !== b.shape[k]))
        fail('E_SHAPE', `weights.tensors[${i}]`, `${JSON.stringify(a)} != expected ${JSON.stringify({ name: b.name, shape: b.shape, offset: b.offset })}`);
    }
    if (c.weights.bytes !== lay.bytes) fail('E_SHAPE', 'weights.bytes', `${c.weights.bytes} != ${lay.bytes}`);
    // 3: bytes
    const bin = getBin(c, weights, 'weights');
    if (bin.length !== lay.bytes) fail('E_FORMAT', 'weights', `binary has ${bin.length} bytes, expected ${lay.bytes}`);
    // 4: checksum
    const sha = SHA.sha256Hex(bin);
    if (opts.verify !== false && sha !== c.weights.sha256) fail('E_CHECKSUM', 'weights.sha256', `sha256 ${sha} != ${c.weights.sha256}`);
    // 5: padding
    let end = 0;
    const T = lay.tensors;
    for (let i = 0; i <= T.length; i++) {
      const next = i < T.length ? T[i].offset : lay.bytes;
      for (let k = end; k < next; k++) if (bin[k] !== 0) fail('E_FORMAT', 'weights', `padding byte ${k} is not 0`);
      if (i < T.length) end = T[i].offset + 4 * T[i].numel;
    }
    // 7 (before 6 needs the float view): byte order
    if (!LE) fail('E_UNSUPPORTED', '', 'big-endian machine');
    // the model owns a private copy (a loaded model never changes, even if the caller reuses its buffer)
    const buf = new Uint8Array(bin.length);
    buf.set(bin);
    const all = new Float32Array(buf.buffer, 0, buf.length >> 2);
    // 6: finite
    const views = new Map();
    for (const t of T) {
      const v = all.subarray(t.offset >> 2, (t.offset >> 2) + t.numel);
      if (!(opts[ALLOW_NF] === true && c.kind === 'mlp')) for (let k = 0; k < v.length; k++) if (!Number.isFinite(v[k])) fail('E_NONFINITE', `weights.tensors.${t.name}`, `element ${k} is ${v[k]}`); // ALLOW_NF: tests only (T12)
      views.set(t.name, v);
    }
    checkOldRswiglu(c);
    const usesRsilu = c.kind === 'tfm' ? c.ffn.kind === 'rswiglu' : c.act === 'rsilu';
    if (usesRsilu) checkRsiluCoeffs();
    if (c.kind === 'tfm' && c.ffn.kind === 'qswiglu') checkQsiluConsts();
    if (c.kind === 'mlp' && c.act === 'qsilu') checkQsiluD();
    if (c.kind === 'mlp' && c.act === 'tanh') checkRtanh(); // 1.6.0
    if (selfTested === 0 && !opts._noSelfTest) { if (selfTest() !== 0) fail('E_UNSUPPORTED', '', `nnx-tfm self-test failed (first failure: ${selfTestFirstFail}); a broken crexp.js / rsilu.js / qsilu.js / rtanh.js, or a JS engine without the required IEEE double arithmetic`); }
    const info = { sha256: sha, modelId: modelIdOf(c, sha), params: lay.params, bytes: lay.bytes };
    return c.kind === 'tfm' ? new TfmModel(c, lay, views, info, opts) : new MlpModel(c, lay, views, info, opts);
  }

  function loadFile(jsonPath, opts) {
    if (!isNode) throw new Error('loadFile is Node only');
    const fs = require('fs'), path = require('path');
    const bytes = fs.readFileSync(jsonPath);
    const obj = decodeBytes(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.length));
    let bin;
    if (isObj(obj) && isObj(obj.weights) && typeof obj.weights.file === 'string' && PAT.file.test(obj.weights.file)) {
      const b = fs.readFileSync(path.join(path.dirname(jsonPath), obj.weights.file));
      bin = new Uint8Array(b.buffer, b.byteOffset, b.length);
    }
    return load(obj, bin, opts);
  }

  // ------------------------------------------------------------------------------------------------ kernels (§5.2)
  // LayerNorm of x[xo .. xo+d) -> y[yo ..] (Float32Array: f32 store); trace kinds k0 (mu), k0+1 (r), k0+2 (output)
  function layerNorm(x, xo, d, g, b, eps, y, yo, TR, k0, l, t) {
    let mu = 0;
    for (let i = 0; i < d; i++) mu += x[xo + i];
    mu /= d;
    let v = 0;
    for (let i = 0; i < d; i++) { const q = x[xo + i] - mu; v += q * q; }
    const r = 1 / crsqrt(v / d + eps);
    if (TR !== null) { TR.add(k0, l, t, 0, mu); TR.add(k0 + 1, l, t, 0, r); }
    for (let i = 0; i < d; i++) {
      const val = (x[xo + i] - mu) * r * g[i] + b[i];
      y[yo + i] = val;
      if (TR !== null) TR.add(k0 + 2, l, t, i, val);
    }
  }

  // RMSNorm (§5.2 (3b), 1.5.0) of x[xo .. xo+d) -> y[yo ..] (Float32Array: f32 store); b === null: bias off (nothing added, so a -0
  // product stays -0); trace kinds k0 (ms = s / d), k0+1 (r), k0+2 (output before rounding)
  function rmsNorm(x, xo, d, g, b, eps, y, yo, TR, k0, l, t) {
    let s = 0;
    for (let i = 0; i < d; i++) { const xi = x[xo + i]; s += xi * xi; }
    const ms = s / d;
    const r = 1 / crsqrt(ms + eps);
    if (TR !== null) { TR.add(k0, l, t, 0, ms); TR.add(k0 + 1, l, t, 0, r); }
    for (let i = 0; i < d; i++) {
      const p = x[xo + i] * r * g[i];
      const val = b !== null ? p + b[i] : p;
      y[yo + i] = val;
      if (TR !== null) TR.add(k0 + 2, l, t, i, val);
    }
  }

  // ------------------------------------------------------------------------------------------------ transformer
  class Context {
    constructor(model) {
      const C = model.C, HD = model.HD;
      this.model = model;
      this.K = []; this.V = [];
      for (let l = 0; l < model.L; l++) { this.K.push(new Float32Array(C * HD)); this.V.push(new Float32Array(C * HD)); }
      this.u = model.pooled ? new Float64Array(model.nCand) : null;
      this.m = model.needPool ? new Float32Array(model.d) : null;
      this.out = model.nCtx ? new Float32Array(model.nCtx) : null;
      this.trace = undefined;
      this.traceList = undefined;
    }
  }

  function isF32(x) { return x instanceof Float32Array; }
  // do two typed arrays share memory (the same ArrayBuffer / SharedArrayBuffer, intersecting byte ranges)? Inputs that overlap the
  // output are copied first, so the result is the one of separate arrays, as in C (review R8); outputs that overlap the Context's
  // K / V / u are refused (E_ARG): the candidates read them while the outputs are written.
  function overlaps(a, b) {
    return ArrayBuffer.isView(a) && ArrayBuffer.isView(b) && a.buffer === b.buffer && a.byteLength > 0 && b.byteLength > 0 &&
      a.byteOffset < b.byteOffset + b.byteLength && b.byteOffset < a.byteOffset + a.byteLength;
  }
  function ctxOverlap(ctx, y) {
    if (ctx.u && overlaps(y, ctx.u)) return true;
    for (let l = 0; l < ctx.K.length; l++) if (overlaps(y, ctx.K[l]) || overlaps(y, ctx.V[l])) return true;
    return false;
  }

  // rswiglu gate (§5.2 (4), since 1.1.0; = RSiLU.rswigluGateF32 on a', c', NOT RSiLU.rswigluGate, which is the double gate of
  // 1.0.0): lin[0, h) = a, lin[h, 2h) = c (doubles) -> hid[i] = rsiluF32(a'_i) *f c'_i with
  // a' = f32(a), c' = f32(c). rsiluF32 rounds after every operation and the product is rounded once: a double + - * / of two
  // float32 values rounded to float32 equals the float32 operation (53 >= 2 * 24 + 2), so this is C's rswiglu_ff_gate bit for bit.
  // Trace: kind 43 = a', c' (index i, h + i), kind 12 = hid.
  function rswigluGateF32(lin, h, hid, TR, l, tn) {
    for (let i = 0; i < h; i++) {
      const af = fround(lin[i]), cf = fround(lin[h + i]);
      const v = fround(rsiluF32(af) * cf);
      hid[i] = v;
      if (TR !== null) { TR.add(43, l, tn, i, af); TR.add(43, l, tn, h + i, cf); TR.add(12, l, tn, i, v); }
    }
  }
  // qswiglu gate (§5.2 (4), since 1.2.0; = QSiLU.qswigluGateF32 on a', c'): the same as rswigluGateF32 with qsilu.js's float32 QSiLU
  // (qsiluF32: fround after every operation, a' = fround(a) of the constant a), = C's qswiglu_ff_gate bit for bit. Trace: kinds
  // 43 and 12 as for rswiglu.
  function qswigluGateF32(lin, h, hid, TR, l, tn) {
    for (let i = 0; i < h; i++) {
      const af = fround(lin[i]), cf = fround(lin[h + i]);
      const v = fround(qsiluF32(af) * cf);
      hid[i] = v;
      if (TR !== null) { TR.add(43, l, tn, i, af); TR.add(43, l, tn, h + i, cf); TR.add(12, l, tn, i, v); }
    }
  }

  class TfmModel {
    constructor(c, lay, views, info, opts) {
      const A = c.attention;
      this.kind = 'tfm';
      this.config = c;
      this.d = c.d; this.L = c.layers; this.H = A.heads; this.dh = A.headDim; this.HD = this.H * this.dh;
      this.C = c.tokens.ctx.length;
      this.ffnKind = FFN_KINDS[c.ffn.kind];
      if (this.ffnKind === undefined) fail('E_VALUE', 'ffn.kind', `unknown FFN kind ${c.ffn.kind}`); // unreachable after validation
      this.g = ffnGate(c.ffn.kind); this.h = c.ffn.hidden;
      this.eps = c.norm.eps;
      this.normKind = c.norm.kind; // 1.5.0: layernorm or rmsnorm; bias from the canonical form, else the kind's default
      this.normBias = has(c.norm, 'bias') ? c.norm.bias : NORM_BIAS_DEFAULT[c.norm.kind];
      this.normFn = this.normKind === 'rmsnorm' ? rmsNorm : layerNorm;
      this.scale = 1 / crsqrt(this.dh);
      this.ctxDim = c.inputs.ctx;
      this.hasCand = c.tokens.cand !== undefined;
      this.candDim = this.hasCand ? c.inputs.cand : 0;
      this.nCand = this.hasCand ? c.outputs.cand.n : 0;
      this.pooled = this.hasCand && c.outputs.cand.pooled;
      this.nCtx = c.outputs.ctx !== undefined ? c.outputs.ctx.n : 0;
      this.needPool = this.pooled || this.nCtx > 0;
      const W = (n) => views.get(n) || null;
      const projByName = new Map();
      c.projections.forEach((p) => projByName.set(p.name, { W: W(`proj.${p.name}.weight`), b: p.bias ? W(`proj.${p.name}.bias`) : null, nin: p.in }));
      const mkTok = (t) => t.parts.map((pt) => {
        const p = projByName.get(pt.proj);
        const r = new Int32Array(pt.cols.length * 2);
        pt.cols.forEach(([a, b], k) => { r[2 * k] = a; r[2 * k + 1] = b; });
        return { W: p.W, b: p.b, nin: p.nin, r };
      });
      this.ctxTok = c.tokens.ctx.map(mkTok);
      this.candTok = this.hasCand ? mkTok(c.tokens.cand) : null;
      this.typeCtx = c.typeEmbedding ? W('type_emb.ctx') : null;
      this.typeCand = c.typeEmbedding && this.hasCand ? W('type_emb.cand') : null;
      this.blocks = [];
      for (let l = 0; l < this.L; l++) {
        const p = `blocks.${l}.`;
        this.blocks.push({
          ln1g: W(p + 'ln1.weight'), ln1b: W(p + 'ln1.bias'), qkvW: W(p + 'attn.qkv.weight'), qkvb: W(p + 'attn.qkv.bias'),
          projW: W(p + 'attn.proj.weight'), projb: W(p + 'attn.proj.bias'), ln2g: W(p + 'ln2.weight'), ln2b: W(p + 'ln2.bias'),
          ff1W: W(p + 'ffn.ff1.weight'), ff1b: W(p + 'ffn.ff1.bias'), ff2W: W(p + 'ffn.ff2.weight'), ff2b: W(p + 'ffn.ff2.bias'),
        });
      }
      this.lnfg = W('lnf.weight'); this.lnfb = W('lnf.bias');
      this.Wc = W('head.cand.weight'); this.Wp = W('head.cand.pool_weight'); this.bc = W('head.cand.bias');
      this.Wx = W('head.ctx.weight'); this.bx = W('head.ctx.bias');
      // scratch (one model = one thread)
      const d = this.d, C = this.C, HD = this.HD, gh = this.g * this.h;
      this.tok = new Float32Array(C * d); this.xt = new Float32Array(C * d); this.qkv = new Float32Array(C * 3 * HD);
      this.o = new Float32Array(C * HD); this.hf = new Float32Array(C * d);
      this.lin = new Float64Array(Math.max(d, 3 * HD, gh, 1)); this.hid = new Float32Array(this.h);
      this.att = new Float64Array(C + 1);
      this.tok1 = new Float32Array(d); this.xt1 = new Float32Array(d); this.qkv1 = new Float32Array(3 * HD); this.o1 = new Float32Array(HD); this.hf1 = new Float32Array(d);
      this.TR = opts.trace ? new Tracer(opts.trace === 'list') : null;
      this.lastTrace = undefined; this.lastTraces = undefined; this.lastTraceList = undefined;
      this.info = Object.assign({
        kind: 'tfm', d, layers: this.L, heads: this.H, headDim: this.dh, ffn: { kind: c.ffn.kind, hidden: this.h, bias: c.ffn.bias },
        typeEmbedding: c.typeEmbedding, eps: this.eps, norm: { kind: this.normKind, bias: this.normBias }, ctxTokens: C, ctxDim: this.ctxDim, candDim: this.candDim, nCand: this.nCand,
        pooled: this.pooled, nCtx: this.nCtx, cacheBytes: lay.cacheBytes,
      }, info);
    }

    // token t (token number tn for the trace) from parts over x (offset xo) -> dst[dOff .. dOff+d)
    _token(parts, type, typeOff, x, xo, dst, dOff, tn) {
      const d = this.d, TR = this.TR;
      if (parts.length === 0) {
        for (let i = 0; i < d; i++) dst[dOff + i] = type[typeOff + i];
        return;
      }
      for (let k = 0; k < parts.length; k++) {
        const P = parts[k], Wt = P.W, bt = P.b, nin = P.nin, r = P.r, nr = r.length;
        for (let i = 0; i < d; i++) {
          let s = bt !== null ? bt[i] : 0;
          let col = i * nin;
          for (let q = 0; q < nr; q += 2) { const e = r[q + 1]; for (let j = r[q]; j < e; j++) s += Wt[col++] * x[xo + j]; }
          let v;
          if (k === 0) v = type !== null ? s + type[typeOff + i] : s;
          else v = dst[dOff + i] + s;
          dst[dOff + i] = v;
          if (TR !== null) { TR.add(42, 0, tn, k * d + i, s); TR.add(16 + k, 0, tn, i, v); }
        }
      }
    }

    // FFN + its residual for one row (tok[to ..]), using xt[xo ..] as LN2 output
    _ffn(B, tok, to, l, tn) {
      const d = this.d, h = this.h, TR = this.TR, lin = this.lin, hid = this.hid, xt = this.xt1;
      const W1 = B.ff1W, b1 = B.ff1b, W2 = B.ff2W, b2 = B.ff2b;
      const gh = this.g * h;
      for (let i = 0; i < gh; i++) {
        let s = b1 !== null ? b1[i] : 0;
        const row = i * d;
        for (let j = 0; j < d; j++) s += W1[row + j] * xt[j];
        lin[i] = s;
        if (TR !== null) TR.add(14, l, tn, i, s);
      }
      const fk = this.ffnKind;
      if (fk === 2) rswigluGateF32(lin, h, hid, TR, l, tn);
      else if (fk === 3) qswigluGateF32(lin, h, hid, TR, l, tn);
      else {
        for (let i = 0; i < h; i++) {
          const a = lin[i];
          const v = fk === 0 ? (a < 0 ? 0 : a) : (a / (1 + crexp(-a))) * lin[h + i];
          hid[i] = v;
          if (TR !== null) TR.add(12, l, tn, i, v);
        }
      }
      for (let i = 0; i < d; i++) {
        let s = b2 !== null ? b2[i] : 0;
        const row = i * h;
        for (let j = 0; j < h; j++) s += W2[row + j] * hid[j];
        const v = tok[to + i] + s;
        tok[to + i] = v;
        if (TR !== null) { TR.add(39, l, tn, i, s); TR.add(13, l, tn, i, v); }
      }
    }

    // attention projection + residual for one row: o[oo ..] -> tok[to ..]
    _proj(B, o, oo, tok, to, l, tn) {
      const d = this.d, HD = this.HD, TR = this.TR, Wp = B.projW, bp = B.projb;
      for (let i = 0; i < d; i++) {
        let s = bp !== null ? bp[i] : 0;
        const row = i * HD;
        for (let j = 0; j < HD; j++) s += Wp[row + j] * o[oo + j];
        const v = tok[to + i] + s;
        tok[to + i] = v;
        if (TR !== null) { TR.add(15, l, tn, i, s); TR.add(8, l, tn, i, v); }
      }
    }

    context(x, reuse) {
      if (!isF32(x)) fail('E_ARG', 'x', 'x must be a Float32Array');
      if (x.length < this.ctxDim) fail('E_ARG', 'x', `x has ${x.length} values, the model reads ${this.ctxDim}`);
      let ctx;
      if (reuse !== undefined && reuse !== null) {
        if (!(reuse instanceof Context) || reuse.model !== this) fail('E_STATE', 'reuse', 'not a Context of this model');
        ctx = reuse;
      } else ctx = new Context(this);
      const TR = this.TR;
      if (TR !== null) TR.begin();
      const d = this.d, C = this.C, L = this.L, H = this.H, dh = this.dh, HD = this.HD, eps = this.eps, scale = this.scale;
      const tok = this.tok, xt = this.xt, qkv = this.qkv, o = this.o, lin = this.lin, att = this.att;
      const NF = this.normFn; // layerNorm or rmsNorm (1.5.0)
      for (let t = 0; t < C; t++) this._token(this.ctxTok[t], this.typeCtx, t * d, x, 0, tok, t * d, t);
      const H3 = 3 * HD;
      for (let l = 0; l < L; l++) {
        const B = this.blocks[l];
        const kvOnly = l === L - 1 && !this.needPool;
        for (let t = 0; t < C; t++) NF(tok, t * d, d, B.ln1g, B.ln1b, eps, xt, t * d, TR, 1, l, t);
        const r0 = kvOnly ? HD : 0;
        const Wq = B.qkvW, bq = B.qkvb;
        for (let t = 0; t < C; t++) {
          const xo = t * d, qo = t * H3;
          for (let i = r0; i < H3; i++) {
            let s = bq !== null ? bq[i] : 0;
            const row = i * d;
            for (let j = 0; j < d; j++) s += Wq[row + j] * xt[xo + j];
            qkv[qo + i] = s;
            if (TR !== null) TR.add(4, l, t, i, s);
          }
        }
        const K = ctx.K[l], V = ctx.V[l];
        for (let t = 0; t < C; t++) for (let i = 0; i < HD; i++) { K[t * HD + i] = qkv[t * H3 + HD + i]; V[t * HD + i] = qkv[t * H3 + 2 * HD + i]; }
        if (kvOnly) break;
        // attention among the context tokens (J = 0..C-1)
        for (let t = 0; t < C; t++) {
          const qb = t * H3;
          for (let hh = 0; hh < H; hh++) {
            const qo = qb + hh * dh, ko = hh * dh;
            let M = -Infinity;
            for (let j = 0; j < C; j++) {
              let s = 0;
              const kb = j * HD + ko;
              for (let e = 0; e < dh; e++) s += qkv[qo + e] * K[kb + e];
              s *= scale;
              att[j] = s;
              if (s > M) M = s;
              if (TR !== null) TR.add(40, l, t, hh * (C + 1) + j, s);
            }
            let z = 0;
            for (let j = 0; j < C; j++) {
              const p = crexp(att[j] - M);
              att[j] = p;
              z += p;
              if (TR !== null) TR.add(41, l, t, hh * (C + 1) + j, p);
            }
            if (TR !== null) { TR.add(5, l, t, hh, M); TR.add(6, l, t, hh, z); }
            for (let e = 0; e < dh; e++) {
              let Ae = 0;
              for (let j = 0; j < C; j++) Ae += att[j] * V[j * HD + ko + e];
              const v = Ae / z;
              o[t * HD + hh * dh + e] = v;
              if (TR !== null) TR.add(7, l, t, hh * dh + e, v);
            }
          }
        }
        for (let t = 0; t < C; t++) this._proj(B, o, t * HD, tok, t * d, l, t);
        const xt1 = this.xt1;
        for (let t = 0; t < C; t++) {
          NF(tok, t * d, d, B.ln2g, B.ln2b, eps, xt1, 0, TR, 9, l, t);
          this._ffn(B, tok, t * d, l, t);
        }
      }
      if (this.needPool) {
        const hf = this.hf, m = ctx.m;
        for (let t = 0; t < C; t++) NF(tok, t * d, d, this.lnfg, this.lnfb, eps, hf, t * d, TR, 32, 0, t);
        for (let i = 0; i < d; i++) {
          let s = 0;
          for (let t = 0; t < C; t++) s += hf[t * d + i];
          const v = s / C;
          m[i] = v;
          if (TR !== null) TR.add(35, 0, 0, i, v);
        }
        if (this.nCtx) {
          const Wx = this.Wx, bx = this.bx, out = ctx.out;
          for (let i = 0; i < this.nCtx; i++) {
            let s = bx[i];
            const row = i * d;
            for (let j = 0; j < d; j++) s += Wx[row + j] * m[j];
            out[i] = s;
            if (TR !== null) TR.add(38, 0, 0, i, s);
          }
        }
        if (this.pooled) {
          const Wp = this.Wp, bc = this.bc, u = ctx.u;
          for (let i = 0; i < this.nCand; i++) {
            let s = bc[i];
            const row = i * d;
            for (let j = 0; j < d; j++) s += Wp[row + j] * m[j];
            u[i] = s;
            if (TR !== null) TR.add(36, 0, 0, i, s);
          }
        }
      }
      if (TR !== null) { ctx.trace = TR.end(); ctx.traceList = TR.list; }
      return ctx;
    }

    _checkCtx(ctx) {
      if (!this.hasCand) fail('E_STATE', '', 'this model has no candidate head');
      if (!(ctx instanceof Context) || ctx.model !== this) fail('E_STATE', 'ctx', 'not a Context of this model (call m.context first)');
    }

    // one candidate: xk[xo .. xo+candDim) -> y[yo .. yo+nCand)
    _cand(ctx, xk, xo, y, yo) {
      const TR = this.TR;
      if (TR !== null) TR.begin();
      const d = this.d, C = this.C, L = this.L, H = this.H, dh = this.dh, HD = this.HD, eps = this.eps, scale = this.scale;
      const tok = this.tok1, xt = this.xt1, q = this.qkv1, o = this.o1, att = this.att, T = CAND_T;
      const NF = this.normFn; // layerNorm or rmsNorm (1.5.0)
      this._token(this.candTok, this.typeCand, 0, xk, xo, tok, 0, T);
      const H3 = 3 * HD;
      for (let l = 0; l < L; l++) {
        const B = this.blocks[l];
        NF(tok, 0, d, B.ln1g, B.ln1b, eps, xt, 0, TR, 1, l, T);
        const Wq = B.qkvW, bq = B.qkvb;
        for (let i = 0; i < H3; i++) {
          let s = bq !== null ? bq[i] : 0;
          const row = i * d;
          for (let j = 0; j < d; j++) s += Wq[row + j] * xt[j];
          q[i] = s;
          if (TR !== null) TR.add(4, l, T, i, s);
        }
        const K = ctx.K[l], V = ctx.V[l];
        for (let hh = 0; hh < H; hh++) {
          const qo = hh * dh;
          let M = -Infinity;
          for (let j = 0; j < C; j++) {
            let s = 0;
            const kb = j * HD + qo;
            for (let e = 0; e < dh; e++) s += q[qo + e] * K[kb + e];
            s *= scale;
            att[j] = s;
            if (s > M) M = s;
            if (TR !== null) TR.add(40, l, T, hh * (C + 1) + j, s);
          }
          {
            let s = 0;
            for (let e = 0; e < dh; e++) s += q[qo + e] * q[HD + qo + e];
            s *= scale;
            att[C] = s;
            if (s > M) M = s;
            if (TR !== null) TR.add(40, l, T, hh * (C + 1) + C, s);
          }
          let z = 0;
          for (let j = 0; j <= C; j++) {
            const p = crexp(att[j] - M);
            att[j] = p;
            z += p;
            if (TR !== null) TR.add(41, l, T, hh * (C + 1) + j, p);
          }
          if (TR !== null) { TR.add(5, l, T, hh, M); TR.add(6, l, T, hh, z); }
          for (let e = 0; e < dh; e++) {
            let Ae = 0;
            for (let j = 0; j < C; j++) Ae += att[j] * V[j * HD + qo + e];
            Ae += att[C] * q[2 * HD + qo + e];
            const v = Ae / z;
            o[qo + e] = v;
            if (TR !== null) TR.add(7, l, T, qo + e, v);
          }
        }
        this._proj(B, o, 0, tok, 0, l, T);
        NF(tok, 0, d, B.ln2g, B.ln2b, eps, xt, 0, TR, 9, l, T);
        this._ffn(B, tok, 0, l, T);
      }
      const hf = this.hf1;
      NF(tok, 0, d, this.lnfg, this.lnfb, eps, hf, 0, TR, 32, 0, T);
      const n = this.nCand, Wc = this.Wc;
      const base = this.pooled ? ctx.u : this.bc;
      for (let i = 0; i < n; i++) {
        let s = base[i];
        const row = i * d;
        for (let j = 0; j < d; j++) s += Wc[row + j] * hf[j];
        y[yo + i] = s;
        if (TR !== null) TR.add(37, 0, T, i, s);
      }
      if (TR !== null) return TR.end();
      return undefined;
    }

    cand(ctx, xk, out) {
      this._checkCtx(ctx);
      if (!isF32(xk)) fail('E_ARG', 'xk', 'xk must be a Float32Array');
      if (xk.length < this.candDim) fail('E_ARG', 'xk', `xk has ${xk.length} values, the model reads ${this.candDim}`);
      let y = out;
      if (y === undefined || y === null) y = new Float32Array(this.nCand);
      else if (!isF32(y) || y.length < this.nCand) fail('E_ARG', 'out', `out must be a Float32Array with >= ${this.nCand} values`);
      else if (ctxOverlap(ctx, y)) fail('E_ARG', 'out', 'out overlaps the Context (its K / V / u)');
      const tr = this._cand(ctx, xk, 0, y, 0); // xk is read completely before y is written
      if (this.TR !== null) { this.lastTrace = tr; this.lastTraceList = this.TR.list; }
      return y;
    }

    candBatch(ctx, X, K, opts) {
      this._checkCtx(ctx);
      opts = opts || {};
      const stride = opts.stride === undefined ? this.candDim : opts.stride;
      const off = opts.offset === undefined ? 0 : opts.offset;
      if (!isF32(X)) fail('E_ARG', 'X', 'X must be a Float32Array');
      if (!Number.isInteger(K) || K < 1) fail('E_ARG', 'K', 'K must be an integer >= 1');
      if (!Number.isInteger(stride) || stride < this.candDim) fail('E_ARG', 'stride', `stride must be an integer >= candDim (${this.candDim})`);
      if (!Number.isInteger(off) || off < 0 || off + (K - 1) * stride + this.candDim > X.length) fail('E_ARG', 'X', 'X is too short for K rows');
      const n = this.nCand;
      let Y = opts.out;
      if (Y === undefined || Y === null) Y = new Float32Array(K * n);
      else if (!isF32(Y) || Y.length < K * n) fail('E_ARG', 'out', `out must be a Float32Array with >= ${K * n} values`);
      else if (ctxOverlap(ctx, Y)) fail('E_ARG', 'out', 'out overlaps the Context (its K / V / u)');
      let Xr = X, o0 = off;
      if (overlaps(X, Y)) { Xr = X.slice(off, off + (K - 1) * stride + this.candDim); o0 = 0; } // rows read later must not see outputs
      const traces = this.TR !== null ? [] : undefined;
      for (let k = 0; k < K; k++) {
        const tr = this._cand(ctx, Xr, o0 + k * stride, Y, k * n);
        if (traces) traces.push(tr);
      }
      if (traces) this.lastTraces = traces;
      return Y;
    }

    forward() { fail('E_STATE', '', 'forward is for MLP models (use context / cand)'); }
    forwardBatch() { fail('E_STATE', '', 'forwardBatch is for MLP models (use context / candBatch)'); }
  }

  // ------------------------------------------------------------------------------------------------ MLP
  // A layer's sums s_i = DOT(b_i or +0; W row i; h) (§5.2 (6)), W row-major (nout x nin). Zero skip (DESIGN.md §5.4 c, as the C
  // library): when every weight of the layer is finite, the terms of inputs h_j = +-0 are left out (each is w * (+-0) = +-0, and
  // adding +-0 changes nothing but the sign of an exact zero); a sum that ends at +-0 with a term left out and a -0 bias is then
  // recomputed in full order (from any other start no partial sum is ever -0, so both zeros are +0: §5.4 c, the lemma). So every
  // sum is bit for bit the full one. With a NaN / Inf weight nothing is skipped (0 * Inf = NaN).
  // The sparse loop is taken when at most MLP_SPARSE of the inputs are nonzero (any choice gives the same bits).
  const MLP_SPARSE = 0.75;
  const MLP_MB = 4; // rows per block of forwardBatch (any block size gives the same bits)
  const MS = { sparse: 0, dense: 0, fix0: 0, union: 0, rows: 0 }; // path counters (tests: _stats().mlp)
  function allFinite(a) { for (let k = 0; k < a.length; k++) if (!Number.isFinite(a[k])) return false; return true; }
  // the nonzero inputs of h[o .. o + nin): indices idx[io ..], values xv[io ..] -> their number, or -1 = take the dense loop
  function mlpNz(h, o, nin, finite, idx, xv, io) {
    if (!finite) { MS.dense++; return -1; }
    const lim = MLP_SPARSE * nin;
    let nz = 0;
    for (let j = 0; j < nin; j++) { const v = h[o + j]; if (v !== 0) { idx[io + nz] = j; xv[io + nz] = v; if (++nz > lim) { MS.dense++; return -1; } } }
    MS.sparse++;
    return nz;
  }
  function dotDense(W, row, h, o, nin, s) { for (let j = 0; j < nin; j++) s += W[row + j] * h[o + j]; return s; }
  function dotSparse(W, row, idx, xv, io, nz, s) { for (let q = io, e = io + nz; q < e; q++) s += W[row + idx[q]] * xv[q]; return s; }
  const negZero = (v) => v === 0 && 1 / v < 0;
  function fix0(W, row, h, o, nin, s0) { MS.fix0++; return dotDense(W, row, h, o, nin, s0); } // +-0 from a -0 bias: the full order decides the sign (§5.4 c)
  // sum i of one row: nz from mlpNz (-1: dense)
  function mlpSum(W, b, i, nin, h, o, nz, idx, xv, io) {
    const row = i * nin;
    const s0 = b !== null ? b[i] : 0;
    if (nz < 0) return dotDense(W, row, h, o, nin, s0);
    const s = dotSparse(W, row, idx, xv, io, nz, s0);
    return s === 0 && negZero(s0) ? fix0(W, row, h, o, nin, s0) : s;
  }

  class MlpModel {
    constructor(c, lay, views, info, opts) {
      this.kind = 'mlp';
      this.config = c;
      this.dims = [c.inputs.x].concat(c.hidden, [c.outputs.n]);
      // every act of the schema's enum by name (2: qsilu, 1.4.0; 3: tanh, 1.6.0); anything else is refused, never run as another act
      this.act = c.act === 'relu' ? 0 : c.act === 'rsilu' ? 1 : c.act === 'qsilu' ? 2 : c.act === 'tanh' ? 3 : -1;
      if (this.act < 0) fail('E_VALUE', 'act', `unknown MLP activation ${JSON.stringify(c.act)}`); // unreachable after validation
      this.actF = this.act === 1 ? rsilu : this.act === 2 ? qsilu : this.act === 3 ? rtanh : null; // the double activation (relu is inlined)
      this.layers = [];
      let maxW = 1;
      for (let l = 0; l + 1 < this.dims.length; l++) {
        const W = views.get(`mlp.${l}.weight`);
        this.layers.push({ W, b: c.bias ? views.get(`mlp.${l}.bias`) : null, nin: this.dims[l], nout: this.dims[l + 1], buf: new Float32Array(this.dims[l + 1]), finite: allFinite(W) });
        maxW = Math.max(maxW, this.dims[l], this.dims[l + 1]);
      }
      this.nIn = c.inputs.x; this.nOut = c.outputs.n;
      // scratch: nonzero inputs of MLP_MB rows (idx, xv), their union (uidx) and its values (xu, input-major), hidden rows (hb0, hb1)
      this.maxW = maxW;
      this.idx = new Int32Array(MLP_MB * maxW); this.xv = new Float64Array(MLP_MB * maxW);
      this.uidx = new Int32Array(maxW); this.xu = new Float64Array(MLP_MB * maxW); this.nzs = new Int32Array(MLP_MB);
      this.hb = [new Float32Array(MLP_MB * maxW), new Float32Array(MLP_MB * maxW)];
      this.TR = opts.trace ? new Tracer(opts.trace === 'list') : null;
      this.lastTrace = undefined; this.lastTraceList = undefined; this.lastTraces = undefined;
      this.info = Object.assign({ kind: 'mlp', inputs: this.nIn, hidden: c.hidden.slice(), act: c.act, bias: c.bias, nOut: this.nOut }, info);
    }

    #checkRows(rows, y) {
      if (rows === undefined || rows === null) return null;
      if (typeof rows.length !== 'number') fail('E_ARG', 'rows', 'rows must be an array of row numbers');
      if (overlaps(rows, y)) rows = rows.slice(); // the rows must not change while the outputs are written
      const n = this.nOut;
      for (let k = 0; k < rows.length; k++) { const r = rows[k]; if (!Number.isInteger(r) || r < 0 || r >= n) fail('E_ARG', 'rows', `row ${r} out of range 0..${n - 1}`); }
      return rows;
    }

    forward(x, out, rows) {
      if (!isF32(x)) fail('E_ARG', 'x', 'x must be a Float32Array');
      if (x.length < this.nIn) fail('E_ARG', 'x', `x has ${x.length} values, the model reads ${this.nIn}`);
      const n = this.nOut;
      let y = out;
      if (y === undefined || y === null) y = new Float32Array(n);
      else if (!isF32(y) || y.length < n) fail('E_ARG', 'out', `out must be a Float32Array with >= ${n} values`);
      rows = this.#checkRows(rows, y);
      if (overlaps(x, y)) x = x.slice(0, this.nIn); // an MLP without hidden layers would read inputs it already overwrote
      this.#row(x, 0, y, 0, rows);
      return y;
    }

    // one row: input h[ho ..], outputs y[yo + i]; trace (if on) begun and ended here
    #row(x, xo, y, yo, rows) {
      const TR = this.TR;
      if (TR !== null) TR.begin();
      const idx = this.idx, xv = this.xv;
      let h = x, ho = xo;
      const NL = this.layers.length;
      for (let l = 0; l < NL; l++) {
        const { W, b, nin, nout, finite } = this.layers[l];
        const nz = mlpNz(h, ho, nin, finite, idx, xv, 0);
        if (l + 1 < NL) {
          const z = this.layers[l].buf;
          const relu = this.act === 0, actF = this.actF;
          for (let i = 0; i < nout; i++) {
            const s = mlpSum(W, b, i, nin, h, ho, nz, idx, xv, 0);
            const a = relu ? (s < 0 ? 0 : s) : actF(s);
            z[i] = a;
            if (TR !== null) { TR.add(50, l, 0, i, s); TR.add(48, l, 0, i, a); }
          }
          h = z; ho = 0;
        } else {
          const nr = rows === null ? nout : rows.length;
          for (let k = 0; k < nr; k++) {
            const i = rows === null ? k : rows[k];
            const s = mlpSum(W, b, i, nin, h, ho, nz, idx, xv, 0);
            y[yo + i] = s;
            if (TR !== null) TR.add(49, l, 0, i, s);
          }
        }
      }
      if (TR !== null) { this.lastTrace = TR.end(); this.lastTraceList = TR.list; }
    }

    // K rows X[offset + k * stride ..] -> Y[k * nOut ..] (all outputs, or only the listed rows); bit-identical to K calls of
    // forward. Rows go in blocks of MLP_MB: a layer's weight row i is used for all rows of the block while it is in cache, and
    // when the rows' nonzero inputs overlap enough (union U with U * (R + 1) <= 2 * sum of nz, as C), the block runs over the
    // union with one weight load per term for all rows (a row's zero inputs in the union add w * (+-0) = +-0, a term of its
    // full order; +-0 sums from a -0 bias are recomputed unless the union is every input). With trace on: K single rows, lastTraces = their traces.
    forwardBatch(X, K, opts) {
      opts = opts || {};
      const nIn = this.nIn, n = this.nOut;
      const stride = opts.stride === undefined ? nIn : opts.stride;
      const off = opts.offset === undefined ? 0 : opts.offset;
      if (!isF32(X)) fail('E_ARG', 'X', 'X must be a Float32Array');
      if (!Number.isInteger(K) || K < 1) fail('E_ARG', 'K', 'K must be an integer >= 1');
      if (!Number.isInteger(stride) || stride < nIn) fail('E_ARG', 'stride', `stride must be an integer >= the model's inputs (${nIn})`);
      if (!Number.isInteger(off) || off < 0 || off + (K - 1) * stride + nIn > X.length) fail('E_ARG', 'X', 'X is too short for K rows');
      let Y = opts.out;
      if (Y === undefined || Y === null) Y = new Float32Array(K * n);
      else if (!isF32(Y) || Y.length < K * n) fail('E_ARG', 'out', `out must be a Float32Array with >= ${K * n} values`);
      const rows = this.#checkRows(opts.rows, Y);
      let Xr = X, o0 = off;
      if (overlaps(X, Y)) { Xr = X.slice(off, off + (K - 1) * stride + nIn); o0 = 0; }
      if (this.TR !== null) {
        const traces = [];
        for (let k = 0; k < K; k++) { this.#row(Xr, o0 + k * stride, Y, k * n, rows); traces.push(this.lastTrace); }
        this.lastTraces = traces;
        return Y;
      }
      for (let k0 = 0; k0 < K; k0 += MLP_MB) this.#block(Xr, o0 + k0 * stride, stride, Math.min(MLP_MB, K - k0), Y, k0 * n, rows);
      return Y;
    }

    // R rows (1..MLP_MB): input row t at X[xo + t * xs ..], outputs at Y[yo + t * nOut ..]
    #block(X, xo, xs, R, Y, yo, rows) {
      const idx = this.idx, xv = this.xv, uidx = this.uidx, xu = this.xu, mw = this.maxW, n = this.nOut, nzs = this.nzs;
      let h = X, ho = xo, hs = xs;
      const NL = this.layers.length;
      for (let l = 0; l < NL; l++) {
        const { W, b, nin, nout, finite } = this.layers[l];
        const last = l + 1 === NL;
        const z = this.hb[l & 1];
        const nr = last && rows !== null ? rows.length : nout;
        // per-row nonzero inputs (nz < 0: dense) and the union path decision
        let tot = 0;
        for (let t = 0; t < R; t++) { nzs[t] = mlpNz(h, ho + t * hs, nin, finite, idx, xv, t * mw); tot += nzs[t] < 0 ? nin : nzs[t]; }
        let U = 0;
        if (R === MLP_MB) {
          if (finite) {
            const o0 = ho, o1 = ho + hs, o2 = ho + 2 * hs, o3 = ho + 3 * hs;
            for (let j = 0; j < nin; j++) if (h[o0 + j] !== 0 || h[o1 + j] !== 0 || h[o2 + j] !== 0 || h[o3 + j] !== 0) uidx[U++] = j;
          } else { for (let j = 0; j < nin; j++) uidx[j] = j; U = nin; }
        }
        if (R === MLP_MB && U * (MLP_MB + 1) <= 2 * tot) {
          MS.union++;
          for (let q = 0; q < U; q++) { const j = uidx[q]; for (let t = 0; t < 4; t++) xu[4 * q + t] = h[ho + t * hs + j]; }
          for (let k = 0; k < nr; k++) {
            const i = last && rows !== null ? rows[k] : k;
            const row = i * nin;
            const bi = b !== null ? b[i] : 0;
            let s0 = bi, s1 = bi, s2 = bi, s3 = bi;
            for (let q = 0, p = 0; q < U; q++, p += 4) {
              const w = W[row + uidx[q]];
              s0 += w * xu[p]; s1 += w * xu[p + 1]; s2 += w * xu[p + 2]; s3 += w * xu[p + 3];
            }
            const fx = U < nin && negZero(bi); // +-0 sums are recomputed only from a -0 bias (§5.4 c)
            this.#put(l, last, i, fx && s0 === 0 ? fix0(W, row, h, ho, nin, bi) : s0, z, 0, Y, yo);
            this.#put(l, last, i, fx && s1 === 0 ? fix0(W, row, h, ho + hs, nin, bi) : s1, z, mw, Y, yo + n);
            this.#put(l, last, i, fx && s2 === 0 ? fix0(W, row, h, ho + 2 * hs, nin, bi) : s2, z, 2 * mw, Y, yo + 2 * n);
            this.#put(l, last, i, fx && s3 === 0 ? fix0(W, row, h, ho + 3 * hs, nin, bi) : s3, z, 3 * mw, Y, yo + 3 * n);
          }
        } else {
          MS.rows++;
          for (let k = 0; k < nr; k++) {
            const i = last && rows !== null ? rows[k] : k;
            for (let t = 0; t < R; t++) this.#put(l, last, i, mlpSum(W, b, i, nin, h, ho + t * hs, nzs[t], idx, xv, t * mw), z, t * mw, Y, yo + t * n);
          }
        }
        h = z; ho = 0; hs = mw;
      }
    }

    #put(l, last, i, s, z, zo, Y, yo) {
      if (last) Y[yo + i] = s;
      else z[zo + i] = this.act === 0 ? (s < 0 ? 0 : s) : this.actF(s);
    }

    context() { fail('E_STATE', '', 'context is for transformer models'); }
    cand() { fail('E_STATE', '', 'cand is for transformer models'); }
    candBatch() { fail('E_STATE', '', 'candBatch is for transformer models'); }
  }

  // ------------------------------------------------------------------------------------------------ writing (tests, tools)
  // Build the canonical config + binary for given tensors (Map or object name -> Float32Array, in any order).
  // embed: weights.base64 instead of weights.file. Returns { config (object), bin (Uint8Array), json (text) }.
  function buildModel(config, tensors, opts) {
    opts = opts || {};
    const cfg = copyJSON(config);
    const w = { dtype: 'f32', endian: 'little', align: 64, bytes: 0, sha256: '0'.repeat(64), tensors: [] };
    if (opts.embed) w.base64 = ''; else w.file = opts.file || 'model.bin';
    cfg.weights = w;
    // first pass: canonical form and layout (weights table filled after)
    const obj = Object.assign({}, cfg);
    const { c, lay } = validateObject(Object.assign(obj, { weights: Object.assign({}, w) }));
    const bin = new Uint8Array(lay.bytes);
    const f = new Float32Array(bin.buffer);
    const get = (n) => (tensors instanceof Map ? tensors.get(n) : tensors[n]);
    for (const t of lay.tensors) {
      const v = get(t.name);
      if (!v || v.length !== t.numel) throw new Error(`buildModel: tensor ${t.name} needs ${t.numel} values, got ${v ? v.length : 'none'}`);
      f.set(v, t.offset >> 2);
    }
    const sha = SHA.sha256Hex(bin);
    c.weights.bytes = lay.bytes;
    c.weights.sha256 = sha;
    c.weights.tensors = lay.tensors.map((t) => ({ name: t.name, shape: t.shape.slice(), offset: t.offset }));
    if (opts.embed) c.weights.base64 = b64encode(bin);
    const canon = reorder(SCHEMA[c.kind], c);
    return { config: canon, bin, json: JSON.stringify(canon), modelId: modelIdOf(canon, sha) };
  }

  // value dump for cross-language comparisons (numbers as bit patterns, object keys sorted by UTF-16 code units)
  function valueDump(v) {
    if (v === null) return 'null';
    if (v === true) return 'true';
    if (v === false) return 'false';
    if (typeof v === 'number') return '#' + f64hex(v);
    if (typeof v === 'string') {
      let s = '"';
      for (let i = 0; i < v.length; i++) {
        const c = v.charCodeAt(i);
        s += c >= 0x20 && c <= 0x7e && c !== 0x22 && c !== 0x5c ? v[i] : '\\u' + c.toString(16).padStart(4, '0');
      }
      return s + '"';
    }
    if (Array.isArray(v)) return '[' + v.map(valueDump).join(',') + ']';
    const keys = Object.keys(v).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    return '{' + keys.map((k) => valueDump(k) + ':' + valueDump(v[k])).join(',') + '}';
  }

  // ------------------------------------------------------------------------------------------------ self-test (§5.5)
  // BEGIN GENERATED GOLDEN (common/tools/make-golden.js) -- do not edit by hand
  const GOLDEN = [{"model":{"format":"nnx-tfm","version":1,"kind":"tfm","name":"golden-kv-rswiglu","d":6,"layers":2,"attention":{"heads":2,"headDim":3,"bias":true,"mask":"ctx-full"},"ffn":{"kind":"rswiglu","hidden":8,"bias":true},"norm":{"kind":"layernorm","eps":0.00001},"typeEmbedding":true,"inputs":{"ctx":9,"cand":5},"projections":[{"name":"a","in":3,"bias":true},{"name":"b","in":4,"bias":true},{"name":"f","in":2,"bias":false}],"tokens":{"ctx":[{"name":"t0","parts":[{"proj":"a","cols":[[0,3]]}]},{"name":"t1","parts":[{"proj":"a","cols":[[3,6]]},{"proj":"f","cols":[[7,9]]}]},{"name":"t2","parts":[{"proj":"b","cols":[[5,9]]}]},{"name":"reg","parts":[]}],"cand":{"name":"c","parts":[{"proj":"b","cols":[[0,2],[3,5]]},{"proj":"f","cols":[[1,3]]}]}},"outputs":{"cand":{"n":7,"pooled":true},"ctx":{"n":3}},"weights":{"dtype":"f32","endian":"little","align":64,"base64":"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","bytes":4992,"sha256":"59b8164e18ed08f5b86982febfb199e20722d5a66e0cdd0a1ece1406a2b3e220","tensors":[{"name":"proj.a.weight","shape":[6,3],"offset":0},{"name":"proj.a.bias","shape":[6],"offset":128},{"name":"proj.b.weight","shape":[6,4],"offset":192},{"name":"proj.b.bias","shape":[6],"offset":320},{"name":"proj.f.weight","shape":[6,2],"offset":384},{"name":"type_emb.ctx","shape":[4,6],"offset":448},{"name":"type_emb.cand","shape":[1,6],"offset":576},{"name":"blocks.0.ln1.weight","shape":[6],"offset":640},{"name":"blocks.0.ln1.bias","shape":[6],"offset":704},{"name":"blocks.0.attn.qkv.weight","shape":[18,6],"offset":768},{"name":"blocks.0.attn.qkv.bias","shape":[18],"offset":1216},{"name":"blocks.0.attn.proj.weight","shape":[6,6],"offset":1344},{"name":"blocks.0.attn.proj.bias","shape":[6],"offset":1536},{"name":"blocks.0.ln2.weight","shape":[6],"offset":1600},{"name":"blocks.0.ln2.bias","shape":[6],"offset":1664},{"name":"blocks.0.ffn.ff1.weight","shape":[16,6],"offset":1728},{"name":"blocks.0.ffn.ff1.bias","shape":[16],"offset":2112},{"name":"blocks.0.ffn.ff2.weight","shape":[6,8],"offset":2176},{"name":"blocks.0.ffn.ff2.bias","shape":[6],"offset":2368},{"name":"blocks.1.ln1.weight","shape":[6],"offset":2432},{"name":"blocks.1.ln1.bias","shape":[6],"offset":2496},{"name":"blocks.1.attn.qkv.weight","shape":[18,6],"offset":2560},{"name":"blocks.1.attn.qkv.bias","shape":[18],"offset":3008},{"name":"blocks.1.attn.proj.weight","shape":[6,6],"offset":3136},{"name":"blocks.1.attn.proj.bias","shape":[6],"offset":3328},{"name":"blocks.1.ln2.weight","shape":[6],"offset":3392},{"name":"blocks.1.ln2.bias","shape":[6],"offset":3456},{"name":"blocks.1.ffn.ff1.weight","shape":[16,6],"offset":3520},{"name":"blocks.1.ffn.ff1.bias","shape":[16],"offset":3904},{"name":"blocks.1.ffn.ff2.weight","shape":[6,8],"offset":3968},{"name":"blocks.1.ffn.ff2.bias","shape":[6],"offset":4160},{"name":"lnf.weight","shape":[6],"offset":4224},{"name":"lnf.bias","shape":[6],"offset":4288},{"name":"head.cand.weight","shape":[7,6],"offset":4352},{"name":"head.cand.pool_weight","shape":[7,6],"offset":4544},{"name":"head.cand.bias","shape":[7],"offset":4736},{"name":"head.ctx.weight","shape":[3,6],"offset":4800},{"name":"head.ctx.bias","shape":[3],"offset":4928}]}},"inputs":"jHRCvwAAAAAAAAAAR96ivwAAgD+glI2/rSn7vgAAAAAAAIA/hSKIvgAAAABiQzA/C9p4vgAAAAAAAAAAYsqyvwAAgD8AAAAAKeabvwAAAIAAAAAAHrBjPwAAgD992Wg/Bs0FwAAAAAAAAAAAzWLJPgAAAAA=","k":4,"sha256":"f684049f33dac93cd390a853b248481b52d9857df5c3d1e36e6d62e096f2c983"},{"model":{"format":"nnx-tfm","version":1,"kind":"tfm","name":"golden-ctx-swiglu","d":5,"layers":1,"attention":{"heads":2,"headDim":3,"bias":false,"mask":"ctx-full"},"ffn":{"kind":"swiglu","hidden":3,"bias":true},"norm":{"kind":"layernorm","eps":0.001},"typeEmbedding":false,"inputs":{"ctx":7},"projections":[{"name":"p","in":4,"bias":true},{"name":"q","in":3,"bias":false}],"tokens":{"ctx":[{"name":"x","parts":[{"proj":"p","cols":[[0,4]]}]},{"name":"y","parts":[{"proj":"q","cols":[[4,7]]}]},{"name":"z","parts":[{"proj":"p","cols":[[3,7]]}]}]},"outputs":{"ctx":{"n":2}},"weights":{"dtype":"f32","endian":"little","align":64,"base64":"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","bytes":1600,"sha256":"1c68e841611c0d71bd9e6e9f2614004279c37f6dae4a5a3477394003bea0d82f","tensors":[{"name":"proj.p.weight","shape":[5,4],"offset":0},{"name":"proj.p.bias","shape":[5],"offset":128},{"name":"proj.q.weight","shape":[5,3],"offset":192},{"name":"blocks.0.ln1.weight","shape":[5],"offset":256},{"name":"blocks.0.ln1.bias","shape":[5],"offset":320},{"name":"blocks.0.attn.qkv.weight","shape":[18,5],"offset":384},{"name":"blocks.0.attn.proj.weight","shape":[5,6],"offset":768},{"name":"blocks.0.ln2.weight","shape":[5],"offset":896},{"name":"blocks.0.ln2.bias","shape":[5],"offset":960},{"name":"blocks.0.ffn.ff1.weight","shape":[6,5],"offset":1024},{"name":"blocks.0.ffn.ff1.bias","shape":[6],"offset":1152},{"name":"blocks.0.ffn.ff2.weight","shape":[5,3],"offset":1216},{"name":"blocks.0.ffn.ff2.bias","shape":[5],"offset":1280},{"name":"lnf.weight","shape":[5],"offset":1344},{"name":"lnf.bias","shape":[5],"offset":1408},{"name":"head.ctx.weight","shape":[2,5],"offset":1472},{"name":"head.ctx.bias","shape":[2],"offset":1536}]}},"inputs":"3waoPwAAAAAAAAAAPwWavgAAAAAAAAAAInBtvw==","k":0,"sha256":"f0ed43ea0e587324263d050e39e0f2dd9645b98b7b7c4bc35e89c05823b9d23f"},{"model":{"format":"nnx-tfm","version":1,"kind":"tfm","name":"golden-kv-relu","d":8,"layers":1,"attention":{"heads":4,"headDim":2,"bias":true,"mask":"ctx-full"},"ffn":{"kind":"relu","hidden":16,"bias":true},"norm":{"kind":"layernorm","eps":0.00001},"typeEmbedding":true,"inputs":{"ctx":6,"cand":3},"projections":[{"name":"u","in":6,"bias":true},{"name":"v","in":3,"bias":true}],"tokens":{"ctx":[{"name":"t","parts":[{"proj":"u","cols":[[0,6]]}]}],"cand":{"name":"c","parts":[{"proj":"v","cols":[[0,3]]}]}},"outputs":{"cand":{"n":5,"pooled":false}},"weights":{"dtype":"f32","endian":"little","align":64,"base64":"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","bytes":3584,"sha256":"8948f24d1abfc5031bc98dfad9cff75115235157f32dab1616df879179bbd6f5","tensors":[{"name":"proj.u.weight","shape":[8,6],"offset":0},{"name":"proj.u.bias","shape":[8],"offset":192},{"name":"proj.v.weight","shape":[8,3],"offset":256},{"name":"proj.v.bias","shape":[8],"offset":384},{"name":"type_emb.ctx","shape":[1,8],"offset":448},{"name":"type_emb.cand","shape":[1,8],"offset":512},{"name":"blocks.0.ln1.weight","shape":[8],"offset":576},{"name":"blocks.0.ln1.bias","shape":[8],"offset":640},{"name":"blocks.0.attn.qkv.weight","shape":[24,8],"offset":704},{"name":"blocks.0.attn.qkv.bias","shape":[24],"offset":1472},{"name":"blocks.0.attn.proj.weight","shape":[8,8],"offset":1600},{"name":"blocks.0.attn.proj.bias","shape":[8],"offset":1856},{"name":"blocks.0.ln2.weight","shape":[8],"offset":1920},{"name":"blocks.0.ln2.bias","shape":[8],"offset":1984},{"name":"blocks.0.ffn.ff1.weight","shape":[16,8],"offset":2048},{"name":"blocks.0.ffn.ff1.bias","shape":[16],"offset":2560},{"name":"blocks.0.ffn.ff2.weight","shape":[8,16],"offset":2624},{"name":"blocks.0.ffn.ff2.bias","shape":[8],"offset":3136},{"name":"lnf.weight","shape":[8],"offset":3200},{"name":"lnf.bias","shape":[8],"offset":3264},{"name":"head.cand.weight","shape":[5,8],"offset":3328},{"name":"head.cand.bias","shape":[5],"offset":3520}]}},"inputs":"sAqevoaTzL4bBUM/TzI7PQAAAAAAAAAABjmEv/Jj5T8AAIA/2C+vvwAAAADljN++uROgPwAAAAAAAIA/","k":3,"sha256":"bf59d4c3e78c0455326ce88d6a5d4d860bf22f49fc54cbd8606e8849ac6dc8a2"},{"model":{"format":"nnx-tfm","version":1,"kind":"mlp","name":"golden-mlp-rsilu","inputs":{"x":6},"hidden":[5,4],"act":"rsilu","bias":true,"outputs":{"n":3},"weights":{"dtype":"f32","endian":"little","align":64,"base64":"k/FQve5uAb7/a7o+hMwBPxgGJL9jr1G+jNp5PmxTVr0Dt96+HiQNP1MExj5rpqi9A2uuvrt9GL46rJg+TNKCPefo9L5EuqU90Oy/PfvLZD0+sTk/Xb5/PSVN2r2PFIU+YB+yPjJayj4kxK8+chrKPrLDjT77sqS+AAAAAAAAAACMMwe+yrg2vlr/jb2CrvW+aVfUvgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAdOOhPtGjGT+QTDw+ckGzPpi/ob7GhFE/MA+FvJrD5j2bR6C+91MSPzCsYj87o6c+wcbJPtbmRT8QhC8/N1uYPhNhVL1vQAa+z20pvODduL4AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADCPKI+PDYTvoWjVz7vATg/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQq8sP91i2DwcFEM/gFnWvjbJ3D4OgI+/WZvwvt6YQL9hGTQ/kRvXvmb8Dz9c/OO+AAAAAAAAAAAAAAAAAAAAAOIeQb5O4l6/GL+4vwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=","bytes":512,"sha256":"1af4a8936c0f4b2e26d83fe97a74bb053b3ed288be0c1152322111457401968a","tensors":[{"name":"mlp.0.weight","shape":[5,6],"offset":0},{"name":"mlp.0.bias","shape":[5],"offset":128},{"name":"mlp.1.weight","shape":[4,5],"offset":192},{"name":"mlp.1.bias","shape":[4],"offset":320},{"name":"mlp.2.weight","shape":[3,4],"offset":384},{"name":"mlp.2.bias","shape":[3],"offset":448}]}},"inputs":"lSKFPtqtc78AAIA/8IFsPwAAAAAn1Y2/JFVdPwAAAACRX5S9ocE9vgAAgD8AAAAA4UhwPwAAAAAAAAAAhuZJvAAAAAAAAAAA","n":3,"sha256":"6b7e1893e978e9a74e15320d81d6c9da202820dcaa85892ba6311dcf81f1dbaf"},{"model":{"format":"nnx-tfm","version":1,"kind":"mlp","name":"golden-mlp-relu","inputs":{"x":4},"hidden":[3],"act":"relu","bias":false,"outputs":{"n":2},"weights":{"dtype":"f32","endian":"little","align":64,"base64":"8QAAPxkwh75IfMS8I54iP2mZez67wUu/uGpDvvfaHT9vgrK9isVCvzZ+aL4I0Ga/AAAAAAAAAAAAAAAAAAAAAIlJD7/8Vxu/km9XPz8bFz+FNlm/9mCFPgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=","bytes":128,"sha256":"5ac78bea2fcc7e26db249992c1c2d7826e1553d7fdc97a485e1542801399d717","tensors":[{"name":"mlp.0.weight","shape":[3,4],"offset":0},{"name":"mlp.1.weight","shape":[2,3],"offset":64}]}},"inputs":"3uravwAAAAAAAAAAzSwqvwAAAAAAAAAA/mg9vwAAAAA=","n":2,"sha256":"286f8f5aa3ebf6cfdf7cb76d32204c720b951b3fc0cc32bfb963e41a3cbfce0b"},{"model":{"format":"nnx-tfm","version":1,"kind":"tfm","name":"golden-kv-qswiglu","d":7,"layers":2,"attention":{"heads":3,"headDim":2,"bias":true,"mask":"ctx-full"},"ffn":{"kind":"qswiglu","hidden":13,"bias":true},"norm":{"kind":"layernorm","eps":0.00001},"typeEmbedding":true,"inputs":{"ctx":8,"cand":4},"projections":[{"name":"a","in":3,"bias":true},{"name":"b","in":4,"bias":false}],"tokens":{"ctx":[{"name":"t0","parts":[{"proj":"a","cols":[[0,3]]}]},{"name":"t1","parts":[{"proj":"b","cols":[[3,7]]}]},{"name":"t2","parts":[{"proj":"a","cols":[[5,8]]}]}],"cand":{"name":"c","parts":[{"proj":"b","cols":[[0,4]]}]}},"outputs":{"cand":{"n":5,"pooled":true},"ctx":{"n":2}},"weights":{"dtype":"f32","endian":"little","align":64,"base64":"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","bytes":6208,"sha256":"b79d87a73534a9b9a1fec4450265fa130e778a8da029d7d523a9b5d7720ab563","tensors":[{"name":"proj.a.weight","shape":[7,3],"offset":0},{"name":"proj.a.bias","shape":[7],"offset":128},{"name":"proj.b.weight","shape":[7,4],"offset":192},{"name":"type_emb.ctx","shape":[3,7],"offset":320},{"name":"type_emb.cand","shape":[1,7],"offset":448},{"name":"blocks.0.ln1.weight","shape":[7],"offset":512},{"name":"blocks.0.ln1.bias","shape":[7],"offset":576},{"name":"blocks.0.attn.qkv.weight","shape":[18,7],"offset":640},{"name":"blocks.0.attn.qkv.bias","shape":[18],"offset":1152},{"name":"blocks.0.attn.proj.weight","shape":[7,6],"offset":1280},{"name":"blocks.0.attn.proj.bias","shape":[7],"offset":1472},{"name":"blocks.0.ln2.weight","shape":[7],"offset":1536},{"name":"blocks.0.ln2.bias","shape":[7],"offset":1600},{"name":"blocks.0.ffn.ff1.weight","shape":[26,7],"offset":1664},{"name":"blocks.0.ffn.ff1.bias","shape":[26],"offset":2432},{"name":"blocks.0.ffn.ff2.weight","shape":[7,13],"offset":2560},{"name":"blocks.0.ffn.ff2.bias","shape":[7],"offset":2944},{"name":"blocks.1.ln1.weight","shape":[7],"offset":3008},{"name":"blocks.1.ln1.bias","shape":[7],"offset":3072},{"name":"blocks.1.attn.qkv.weight","shape":[18,7],"offset":3136},{"name":"blocks.1.attn.qkv.bias","shape":[18],"offset":3648},{"name":"blocks.1.attn.proj.weight","shape":[7,6],"offset":3776},{"name":"blocks.1.attn.proj.bias","shape":[7],"offset":3968},{"name":"blocks.1.ln2.weight","shape":[7],"offset":4032},{"name":"blocks.1.ln2.bias","shape":[7],"offset":4096},{"name":"blocks.1.ffn.ff1.weight","shape":[26,7],"offset":4160},{"name":"blocks.1.ffn.ff1.bias","shape":[26],"offset":4928},{"name":"blocks.1.ffn.ff2.weight","shape":[7,13],"offset":5056},{"name":"blocks.1.ffn.ff2.bias","shape":[7],"offset":5440},{"name":"lnf.weight","shape":[7],"offset":5504},{"name":"lnf.bias","shape":[7],"offset":5568},{"name":"head.cand.weight","shape":[5,7],"offset":5632},{"name":"head.cand.pool_weight","shape":[5,7],"offset":5824},{"name":"head.cand.bias","shape":[5],"offset":6016},{"name":"head.ctx.weight","shape":[2,7],"offset":6080},{"name":"head.ctx.bias","shape":[2],"offset":6144}]}},"inputs":"EWYzPwAAAAAAAAAAoPOyPwAAAAAAAAAAeVmAvwAAAAAAAAAA17LIvwAAAAAAAAAAOHq1PoKZUD8AAIA/HaH7vwAAAAAAAAAASQhfvwAAgD8jVDI+1g6tPwAAgD8AAAAAQtqcvgAAgD/7ums+62m9PwAAgD8AAIA/5psevwAAAIAAAIA/dvPzvgAAAAAAAIA/d4FaPgAAAAAAAAAAUaJXPwAAgD/hdR2/xqYxQAAAAAA=","k":9,"sha256":"6f6ce03ccc69b07d6a5702c356e27bc35c698b5615e3c02e0e8781ab6a02e67c"},{"model":{"format":"nnx-tfm","version":1,"kind":"mlp","name":"golden-mlp-qsilu","inputs":{"x":9},"hidden":[7,5],"act":"qsilu","bias":true,"outputs":{"n":3},"weights":{"dtype":"f32","endian":"little","align":64,"base64":"AKYUvz/zLj+61tk8CBmcvt3/Bb7M67K+tQZQvqXXxT6jYay+OP/oPpsjt72bHyK9Mqy8Pl8rZT65fji9T8+CvgEODr5pdBi/4NzQPg35Bb4sE0a9APsKPqWVyr12hoY+9MeXvp9+Dj9uZdQ+QcvTPosGVz+5E92+7I9svk+0X75STki9gxApvjmiLTxhsxw+KYW8PmAqur7kj009r5jPPodOzr3Wi9e+9e3DPpi7i70fNo2+kq1nvkwkWT7NCwk/roa3PVzlWb2vVwM+cCCovWIlvD5iorc88ultvTV+Zr0vUxA/RNWHPhSUIT3+vo++hNKSPsFslb4cr1q+AAAAAIAsH79qZBY/9tSYPS5pLb399u0+t+OhP7PDYr0AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB8Rhy/ug+XvUiTIb/RGQU/CcaEvdRrAb/8XGM+dcggv5mQF77/DWE+iTGKvlWMpj7nrcm9+c/LPoUnw73XYCg/i2avvRQc674k7eG+wX3MvZ9p6L2XM7++EiBUvomtGb+BASM/TDnSPTt6o74Op6W8tpXDvs1f7j6tSb67xNxLPigLAb/N84O+FDmKPgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAApmxw+ffbbPB05371kUFq/CtADvgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA7zxHPl57Sz+jtsg+3zs4vyJ0jb+lTty+1I4zP1BzZ755xUS+TPbIvsuSpD6tUfq+UzocvzpYqT87VjI/AAAAAEq3/j5zWco+efYgvwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=","bytes":704,"sha256":"46c41e3901972276cf7fae7e48c2fc09f09ae724636821e9e641138e8a95d73e","tensors":[{"name":"mlp.0.weight","shape":[7,9],"offset":0},{"name":"mlp.0.bias","shape":[7],"offset":256},{"name":"mlp.1.weight","shape":[5,7],"offset":320},{"name":"mlp.1.bias","shape":[5],"offset":512},{"name":"mlp.2.weight","shape":[3,5],"offset":576},{"name":"mlp.2.bias","shape":[3],"offset":640}]}},"inputs":"no/OPgAAAAAAAIA/OfAmvgAAAAAAAAAARqaUPwAAAAAAAAAA/MLUPwAAAAAAAAAARqAqvwAAAAAAAAAAau7YPwAAAAAAAAAAq9e5PwAAgD9omRU/MkHGP4QIqz8AAAAAmqOAPwAAgD8AAIA/PHu2PwAAAAAAAAAA50vPPgAAAACEoWW/QOJjvwAAgD8AAAAA","n":4,"sha256":"5f40b99784b87930250a9420d3f300f0c54cdf9af4ef52e297dadad1b2e4df48"},{"model":{"format":"nnx-tfm","version":1,"kind":"tfm","name":"golden-kv-rmsnorm","d":7,"layers":2,"attention":{"heads":3,"headDim":2,"bias":true,"mask":"ctx-full"},"ffn":{"kind":"qswiglu","hidden":9,"bias":true},"norm":{"kind":"rmsnorm","eps":0.00001},"typeEmbedding":true,"inputs":{"ctx":8,"cand":4},"projections":[{"name":"a","in":3,"bias":true},{"name":"b","in":4,"bias":false}],"tokens":{"ctx":[{"name":"t0","parts":[{"proj":"a","cols":[[0,3]]}]},{"name":"t1","parts":[{"proj":"b","cols":[[3,7]]}]},{"name":"reg","parts":[]}],"cand":{"name":"c","parts":[{"proj":"b","cols":[[0,4]]}]}},"outputs":{"cand":{"n":5,"pooled":true},"ctx":{"n":2}},"weights":{"dtype":"f32","endian":"little","align":64,"base64":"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","bytes":5120,"sha256":"b30343358e7a7a1895a01c0c226107eb78829252669493d5eb54a63feb21caa5","tensors":[{"name":"proj.a.weight","shape":[7,3],"offset":0},{"name":"proj.a.bias","shape":[7],"offset":128},{"name":"proj.b.weight","shape":[7,4],"offset":192},{"name":"type_emb.ctx","shape":[3,7],"offset":320},{"name":"type_emb.cand","shape":[1,7],"offset":448},{"name":"blocks.0.ln1.weight","shape":[7],"offset":512},{"name":"blocks.0.attn.qkv.weight","shape":[18,7],"offset":576},{"name":"blocks.0.attn.qkv.bias","shape":[18],"offset":1088},{"name":"blocks.0.attn.proj.weight","shape":[7,6],"offset":1216},{"name":"blocks.0.attn.proj.bias","shape":[7],"offset":1408},{"name":"blocks.0.ln2.weight","shape":[7],"offset":1472},{"name":"blocks.0.ffn.ff1.weight","shape":[18,7],"offset":1536},{"name":"blocks.0.ffn.ff1.bias","shape":[18],"offset":2048},{"name":"blocks.0.ffn.ff2.weight","shape":[7,9],"offset":2176},{"name":"blocks.0.ffn.ff2.bias","shape":[7],"offset":2432},{"name":"blocks.1.ln1.weight","shape":[7],"offset":2496},{"name":"blocks.1.attn.qkv.weight","shape":[18,7],"offset":2560},{"name":"blocks.1.attn.qkv.bias","shape":[18],"offset":3072},{"name":"blocks.1.attn.proj.weight","shape":[7,6],"offset":3200},{"name":"blocks.1.attn.proj.bias","shape":[7],"offset":3392},{"name":"blocks.1.ln2.weight","shape":[7],"offset":3456},{"name":"blocks.1.ffn.ff1.weight","shape":[18,7],"offset":3520},{"name":"blocks.1.ffn.ff1.bias","shape":[18],"offset":4032},{"name":"blocks.1.ffn.ff2.weight","shape":[7,9],"offset":4160},{"name":"blocks.1.ffn.ff2.bias","shape":[7],"offset":4416},{"name":"lnf.weight","shape":[7],"offset":4480},{"name":"head.cand.weight","shape":[5,7],"offset":4544},{"name":"head.cand.pool_weight","shape":[5,7],"offset":4736},{"name":"head.cand.bias","shape":[5],"offset":4928},{"name":"head.ctx.weight","shape":[2,7],"offset":4992},{"name":"head.ctx.bias","shape":[2],"offset":5056}]}},"inputs":"GwhFPgAAgD8AAAAASEa9P45wIsA4dEo+PuhvPwAAgD8AAAAAm4RuvwAAgD+9vgZAMPIfvwAAAAAAAAAAUEdRPy2eID4AAIA/NA/kPwAAgD8AAAAANImGPwAAAAAAAIA/d8sCvwAAgD8AAAAAXeEqvypQXz0AAAAAv4BcPwAAAAA=","k":6,"sha256":"578d8954327e4865345888fa24a0097876b08cad9eb2c5b079a5463d5682a336"},{"model":{"format":"nnx-tfm","version":1,"kind":"tfm","name":"golden-ctx-rmsnorm-bias","d":5,"layers":1,"attention":{"heads":1,"headDim":4,"bias":false,"mask":"ctx-full"},"ffn":{"kind":"relu","hidden":6,"bias":true},"norm":{"kind":"rmsnorm","eps":0.001,"bias":true},"typeEmbedding":false,"inputs":{"ctx":7},"projections":[{"name":"p","in":4,"bias":true},{"name":"q","in":3,"bias":false}],"tokens":{"ctx":[{"name":"x","parts":[{"proj":"p","cols":[[0,4]]}]},{"name":"y","parts":[{"proj":"q","cols":[[4,7]]}]}]},"outputs":{"ctx":{"n":3}},"weights":{"dtype":"f32","endian":"little","align":64,"base64":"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","bytes":1536,"sha256":"0003ec89945c5125599e645741da2cc4404ca08f3197f87868170bfeaa636b61","tensors":[{"name":"proj.p.weight","shape":[5,4],"offset":0},{"name":"proj.p.bias","shape":[5],"offset":128},{"name":"proj.q.weight","shape":[5,3],"offset":192},{"name":"blocks.0.ln1.weight","shape":[5],"offset":256},{"name":"blocks.0.ln1.bias","shape":[5],"offset":320},{"name":"blocks.0.attn.qkv.weight","shape":[12,5],"offset":384},{"name":"blocks.0.attn.proj.weight","shape":[5,4],"offset":640},{"name":"blocks.0.ln2.weight","shape":[5],"offset":768},{"name":"blocks.0.ln2.bias","shape":[5],"offset":832},{"name":"blocks.0.ffn.ff1.weight","shape":[6,5],"offset":896},{"name":"blocks.0.ffn.ff1.bias","shape":[6],"offset":1024},{"name":"blocks.0.ffn.ff2.weight","shape":[5,6],"offset":1088},{"name":"blocks.0.ffn.ff2.bias","shape":[5],"offset":1216},{"name":"lnf.weight","shape":[5],"offset":1280},{"name":"lnf.bias","shape":[5],"offset":1344},{"name":"head.ctx.weight","shape":[3,5],"offset":1408},{"name":"head.ctx.bias","shape":[3],"offset":1472}]}},"inputs":"opEyv8u6mr4AAACAS7Fvv2h0eD8AAAAA3Lilvg==","k":0,"sha256":"a5b27ece4e9e8fcb781ee40f3a82c7ed78e072fca05f2e11e579b9f41b68814b"},{"model":{"format":"nnx-tfm","version":1,"kind":"mlp","name":"golden-mlp-tanh","inputs":{"x":10},"hidden":[9,7],"act":"tanh","bias":true,"outputs":{"n":3},"weights":{"dtype":"f32","endian":"little","align":64,"base64":"FuOOvsjmLb6C08O9LFcqPUYDoL6rJ+k+Va6JviA0k76ggJ4+SFv1vmqkA75bMvI+z+DcvZyPJT5Eh4e+dhSCPt9AuD6yTz++SKfVPsj/rT50los+GcACP26U0T6D2wW+hM0SPimF/D7E+sA+8vWXvkx3pb79ALy+pquzPD1cqr6X9m4+Ss+tPudmlr7fIha+ueoYPybtRD0j5qq9JiARv10ACD/YJhS/Da6lPkp02z7zFqW+Wy8BPn8hBL+TCRQ+9MiGPkWLkT6RZS+/8iuLPU+haD9VCpY8KTw8vk6mC7znCce8OtnKvEd1ur7YEg6/pfgdPcrQIz7NnKe+nnc3vlJU1r6L0047vrh5vZe0nT66W4M/X3tnvr2LaD5aTuE+5hKivll6uLyDdQo/1/6VvvuSn74C5eK+DkrqvZnS4z7FegA5SytqPUTi7723G8Q+04rlPtlChrwIzk0/DeE2v/LYWb7G28a9AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABnukvoc1sr4fBMk+GUM+P52D6L7PAEq+q6y+PvRLeT4t1LO6AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAOaQp72VP3i+CXqAPqDKvz7Uk/e9LtrIPmlhFb6CDp69DEPevpakuz6XWLa9yqHqPcz6i76n/Jm8BN75voXJlz42/dI+4qTavv9cCL5R3i69gJR6vqSPDL/eVdM+UnKKPoPZAD/INbK9V0K6PpSj574f4n09K0UMPuUagr7V4hI+us6zvVmMIr6lPAQ/QeiZvrbPAj9ICJg90fjXvi7LZT4uK3I9AU/cPjipSD+5dVY/a40FPn2iAL4uIwo/bFlVPpkIRj7FgIG+hwwLv/fXyL5IBuc+JG1vP2xjXD6lqem+bQY/vUsRGL6Gvsg9JUmVvlMjhT46ixA+DCAEvwAAAAAQVT6/h/EyP4TcwD7BY5O9HAliPa7Rfr4B+l0+AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQszHvqPEZj5jToI+/ZgPPlZkkj7FiIi+83vIPvbQjj1H2Pi9IwE7PwbHzb6HSUw9ww/RvugOAj+NaNW988MPPQK3kbxmJJY+LXahPkkznL2vV4E9AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADYDG++LCzmvpuEI74AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA","bytes":960,"sha256":"080a20d3a915532120dfe46dba31e238168924146af5d38162a71775c0904944","tensors":[{"name":"mlp.0.weight","shape":[9,10],"offset":0},{"name":"mlp.0.bias","shape":[9],"offset":384},{"name":"mlp.1.weight","shape":[7,9],"offset":448},{"name":"mlp.1.bias","shape":[7],"offset":704},{"name":"mlp.2.weight","shape":[3,7],"offset":768},{"name":"mlp.2.bias","shape":[3],"offset":896}]}},"inputs":"6jmfwAAAAAAAAAAAJBsDwAAAAADWIIFAOpU1wQAAAAAAAAAAZdNGwAAAAAAAAAAA9LJmQZ9P5UAAAAAAdfGhQa7FyMEAAAAAUZwbQQAAgEEAAAAAdSERQQAAAAAAAAAAoS7BQAAAAACLAwZAJ1hpQQAAAAAAAIBBrybuQAAAgEEKCwRA404VwQAAAAAAAAAABHcNwgAAAAAAAAAAU9iSwYjbVsEof6rBVW8VQRISoEEAAAAASMI7wAWdbsEAAAAABquTwQAAAAA=","n":5,"sha256":"0014a1f6371f2c94c1eb293be7fbcbb001b610c60d69a0822fceb3017f98eefb"}];
  // END GENERATED GOLDEN

  // outputs of a golden case: g = { model (config with weights.base64), inputs (base64 of float32), n (MLP rows) or k (candidates) }
  // transformer: context of the first ctxDim inputs (ctx head output, if any), then the k candidate rows (candBatch);
  // MLP: n rows of nIn. -> Float32Array of all outputs
  function goldenOutputs(g, loadOpts) {
    const m = load(g.model, undefined, Object.assign({ _noSelfTest: true }, loadOpts || {}));
    const xs = b64decodeStrict(g.inputs, 'golden.inputs');
    const X = new Float32Array(xs.slice().buffer);
    const out = [];
    if (m.kind === 'mlp') {
      for (let k = 0; k < g.n; k++) out.push(m.forward(X.subarray(k * m.nIn, (k + 1) * m.nIn)));
    } else {
      const cx = m.context(X.subarray(0, m.ctxDim));
      if (cx.out) out.push(cx.out);
      if (m.hasCand) out.push(m.candBatch(cx, X, g.k, { offset: m.ctxDim }));
    }
    let n = 0;
    for (const o of out) n += o.length;
    const Y = new Float32Array(n);
    let p = 0;
    for (const o of out) { Y.set(o, p); p += o.length; }
    return Y;
  }

  // 0 = this engine computes the spec's bits: crexp's own test, crsqrt spot checks, and the golden models (outputs compared by
  // sha256 of their float32 bits; common/tools/make-golden.js). Runs once, on the first load().
  let selfTestFirstFail = ''; // first failing part of the last selfTest() run ('' = none), named in the load error
  function selfTest() {
    let bad = 0;
    const note = (what) => { bad++; if (!selfTestFirstFail) selfTestFirstFail = what; };
    selfTestFirstFail = '';
    if (CRExp.selfTest() !== 0) note('crexp self-test (crexp.js)');
    for (const [x, r] of [[2, 1.4142135623730951], [0.5, 0.7071067811865476], [1e-300, 1e-150], [3, 1.7320508075688772], [1e300, 1e150], [5e-324, 2.2227587494850775e-162]]) if (crsqrt(x) !== r) note(`crsqrt(${x})`);
    for (const g of GOLDEN || []) {
      try {
        const Y = goldenOutputs(g);
        if (SHA.sha256Hex(new Uint8Array(Y.buffer)) !== g.sha256) note(`golden model ${g.model && g.model.name}: outputs differ`);
      } catch (e) { note(`golden model ${g.model && g.model.name}: ${e && e.message ? e.message : e}`); }
    }
    if (bad === 0) selfTested = 1;
    return bad;
  }

  return {
    VERSION, DEFAULT_FFN_KIND, NnxError, validate, load, loadFile, selfTest, crsqrt, layoutOf: (c) => layoutOf(validate(c)),
    identityText, modelIdOf, buildModel, valueDump, b64decodeStrict, b64encode, SCHEMA,
    Context, TfmModel, MlpModel,
    _stats: () => ({ sqrtFix: nSqrtFix, sqrtExact: nSqrtExact, mlp: Object.assign({}, MS) }), _allowNonFinite: ALLOW_NF, _goldenOutputs: goldenOutputs, _golden: () => GOLDEN,
    _sqrtExact: sqrtExact, _f64hex: f64hex, _smix: smix, _rswigluGateF32: rswigluGateF32, _rsiluF32Own: rsiluF32Own, _rsProbe: rsProbe,
    _qswigluGateF32: qswigluGateF32, _qsiluF32Own: qsiluF32Own, _qProbe: qProbe, _qsiluDOwn: qsiluDOwn, _qProbeD: qProbeD,
    _rtanhOwn: rtanhOwn, _tProbe: tProbe, _rtanhConstsOk: rtanhConstsOk, // 1.6.0 (the MLP's tanh)
    _rmsNorm: rmsNorm, _layerNorm: layerNorm,
  };
});
