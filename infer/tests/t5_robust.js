// T5 (DESIGN.md §8): robustness of the C library.
//   a. ASan + UBSan builds of the test driver (tests/c/build.sh asan, asan_trace, asan_port; packed models and workspaces get
//      poisoned gaps between their arrays, see NNX_GAP): 60 random structures and 10 Wizard nets (T4's cache common/tmp/t4/nets;
//      without WIZARD_ROOT the part models.wizard is skipped and reported, with it all 10 are required), outputs (and traces) compared with
//      JS on the way; 4 threads on one model; the API contract test (nnx_test apitest: error codes of the runtime calls); the loader
//      fuzz below. Pass: no sanitizer report, no crash, 0 differences.
//   b. loader fuzz, 20,000 inputs from the valid T1 cases and random models: JSON fields changed / deleted / retyped, unknown keys,
//      text bytes flipped / inserted / deleted / truncated, duplicate keys, binary bits flipped with the sha256 recomputed (so the
//      shape / padding / finiteness checks are reached), binary truncated or extended. Every input through C (ASan build, in memory)
//      and JS (js/tfm.js): the same accept / reject and the same error code; accepted models are also run once (C, ASan).
//   c. leaks --atExit (macOS) on the production driver: T2-style runs, the fuzz inputs (all the error paths), the self-test: 0 leaks.
//   d. the addon built with ASan + UBSan, run inside node (DYLD_INSERT_LIBRARIES): golden models, random models vs JS, argument errors,
//      and the memory-safety rules of the low-level calls (reviews R1, R3, R8: lengths without wrap-around, no written array over the
//      model's memory or the cache, rows not over y; an empty rows list writes nothing).
//   e. node: load and drop a model max(1000, ceil(1000 MiB / packed size)) times (N-C1F if converted, else a random one): the
//      ArrayBuffer memory stays small and RSS grows by less than a tenth of the volume the loads allocated.
//   f. node (audit 2026-12-03, row 2): MLP rows in a SharedArrayBuffer that a worker changes during the calls (tests/lib/rows-race.js,
//      about a second, safe by construction): 0 stores out of range through mlp, mlpBatch, forward and forwardBatch, and the race
//      exercised in each (calls refused with E_ARG and calls passed). Skipped (reported, not failed) without SharedArrayBuffer or
//      worker_threads. A race test can miss: the fix is the copy of rows in node/nnx_tfm_node.c, this part checks it under load.
// Tools: the ASan runtime from ASAN_RT or `clang -print-file-name`, the Node-API headers as node/build.sh finds them (tests/lib/tool-paths.js).
// Usage: node --expose-gc tests/t5_robust.js [--fuzz 20000] [--keep]   -> ../common/tests/out/t5_robust.json (tmp/t5 is removed when it passes)
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const crypto = require('crypto');
const NNX = require('../js/tfm.js');
const G = require('../../common/tools/gen-random.js');
const S = require('./lib/seg.js');
const PT = require('../../common/tests/lib/portable.js');
const TP = require('./lib/tool-paths.js');

const ROOT = path.resolve(__dirname, '..');
const TMP = path.join(ROOT, 'tmp', 't5');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const NFUZZ = Number(arg('--fuzz', 20000));
const ASAN_RT = TP.asanRt();
const NODE_INC = TP.nodeInc();
const placeholder = { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] };
const sha = (b) => crypto.createHash('sha256').update(b).digest('hex');
const ASAN_ENV = Object.assign({}, process.env, { ASAN_OPTIONS: 'detect_leaks=0:halt_on_error=1:abort_on_error=0', UBSAN_OPTIONS: 'print_stacktrace=1:halt_on_error=1' });

function sh(cmd, argv, opts) { return cp.spawnSync(cmd, argv, Object.assign({ encoding: 'utf8', maxBuffer: 1 << 30 }, opts || {})); }
const sanitizerReport = (s) => /ERROR: AddressSanitizer|runtime error:|SUMMARY: (Address|Undefined)/.test(s || '');

// ------------------------------------------------------------------ models + JS references
function writeModel(dir, name, cfg, r, wopts) {
  const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
  const b = NNX.buildModel(cfg, G.weights(r, lay, wopts), { file: name + '.bin' });
  fs.writeFileSync(path.join(dir, name + '.json'), b.json);
  fs.writeFileSync(path.join(dir, name + '.bin'), b.bin);
  return path.join(dir, name + '.json');
}
function makeInputs(r, file, contexts, K, kind) {
  const m = NNX.loadFile(file);
  const xs = [], ks = [];
  for (let q = 0; q < contexts; q++) {
    if (m.kind === 'mlp') { xs.push(G.inputs(r, m.nIn, kind)); continue; }
    xs.push(G.inputs(r, m.ctxDim, kind));
    const k = m.hasCand ? K : 0;
    ks.push(k);
    if (k) xs.push(G.inputs(r, k * m.candDim, kind));
  }
  let n = 0;
  for (const x of xs) n += x.length;
  const X = new Float32Array(n);
  let p = 0;
  for (const x of xs) { X.set(x, p); p += x.length; }
  fs.writeFileSync(file.replace(/\.json$/, '.in.f32'), Buffer.from(X.buffer));
  const it = { model: file, in: file.replace(/\.json$/, '.in.f32'), contexts, k: ks, single: 1 };
  if (m.kind === 'mlp') it.rows = [0, m.nOut - 1];
  return it;
}

// ------------------------------------------------------------------ fuzz
function fuzzInputs(r, bases, n) {
  const out = [];
  const SPECIAL = ['1e400', '-0', '64.0', '1e-400', '-1', '0', '1.5', '2147483648', '1e20', 'true', 'false', 'null', '"x"', '""', '"relu"', '"causal"', '"rmsnorm"', '"名"', '[]', '{}', '[1,2]', '"f16"', '"big"', '32'];
  const KEYS = ['positions', 'cache', 'zzz', 'step', 'headDim', 'hidden', 'bias', 'pooled', 'n'];
  for (let i = 0; i < n; i++) {
    const B = bases[i % bases.length];
    let text = B.json, bin = B.bin;
    const op = r.int(0, 11);
    if (op <= 4) { // object-level change at a random path
      const obj = JSON.parse(text);
      const paths = [];
      const walk = (v, p) => {
        if (p.length && !(p[p.length - 1] === 'base64')) paths.push(p);
        if (p.length > 6) return;
        if (Array.isArray(v)) v.forEach((x, k) => { if (k < 6 || r.chance(0.05)) walk(x, p.concat([k])); });
        else if (v && typeof v === 'object') for (const k of Object.keys(v)) walk(v[k], p.concat([k]));
      };
      walk(obj, []);
      const p = r.pick(paths);
      let parent = obj;
      for (let k = 0; k + 1 < p.length; k++) parent = parent[p[k]];
      const last = p[p.length - 1];
      const tok = '__NNX_SPECIAL__';
      let special = null;
      if (op === 0) { if (Array.isArray(parent)) parent.splice(last, 1); else delete parent[last]; }
      else if (op === 1 || op === 2) { special = r.pick(SPECIAL); parent[last] = tok; }
      else if (op === 3) { const k = r.pick(KEYS); const host = parent[last] && typeof parent[last] === 'object' && !Array.isArray(parent[last]) ? parent[last] : parent; if (!Array.isArray(host)) host[k] = r.int(0, 3); }
      else { const v = parent[last]; if (typeof v === 'number') parent[last] = v + r.pick([-1, 1, 7, -64, 0.5]); else if (Array.isArray(v) && v.length) v.push(JSON.parse(JSON.stringify(v[0]))); else parent[last] = typeof v === 'string' ? v + 'x' : 3; }
      text = JSON.stringify(obj);
      if (special !== null) text = text.replace(JSON.stringify(tok), special);
    } else if (op <= 7) { // text bytes
      const b = Buffer.from(text, 'utf8');
      const pos = r.int(0, Math.max(0, b.length - 1));
      let nb;
      if (op === 5) { nb = Buffer.from(b); nb[pos] = r.pick([0x7b, 0x7d, 0x5b, 0x5d, 0x2c, 0x3a, 0x22, 0x5c, 0x30, 0x2d, 0x65, 0x20, 0xff, 0xc3, 0x00, 0x0a, b[pos] ^ (1 << r.int(0, 7))]); }
      else if (op === 6) nb = Buffer.concat([b.subarray(0, pos), Buffer.from([r.pick([0x20, 0x2c, 0x22, 0x31, 0x7b, 0xef])]), b.subarray(pos)]);
      else nb = r.chance(0.5) ? b.subarray(0, pos) : Buffer.concat([b.subarray(0, pos), b.subarray(pos + 1)]);
      out.push({ json: nb, bin, base: B.id, op });
      continue;
    } else if (op === 8) { // duplicate key
      text = text.replace(/\{"format"/, '{"d": 4, "format"').replace(/"kind":"(tfm|mlp)"/, (m) => m + ',"kind":"tfm"');
    } else if (bin) { // binary: flip bits and recompute sha256, or truncate / extend, or keep the old sha256
      const nb = Buffer.from(bin);
      const obj = JSON.parse(text);
      if (op === 9 || op === 10) {
        const k = r.int(0, Math.max(0, (nb.length >> 2) - 1));
        if (op === 9) nb.writeUInt32LE((nb.readUInt32LE(4 * k) ^ (1 << r.int(0, 31))) >>> 0, 4 * k);
        else nb.writeUInt32LE(r.pick([0x7f800000, 0xff800000, 0x7fc00000, 0x00000001, 0x80000000]), 4 * k);
        obj.weights.sha256 = sha(nb);
        text = JSON.stringify(obj);
        out.push({ json: Buffer.from(text), bin: nb, base: B.id, op });
      } else {
        const cut = r.chance(0.5) ? nb.subarray(0, Math.max(0, nb.length - 4 * r.int(1, 3))) : Buffer.concat([nb, Buffer.alloc(4 * r.int(1, 3))]);
        if (r.chance(0.5)) { obj.weights.sha256 = sha(cut); text = JSON.stringify(obj); }
        out.push({ json: Buffer.from(text), bin: cut, base: B.id, op });
      }
      continue;
    }
    out.push({ json: Buffer.from(text, 'utf8'), bin, base: B.id, op });
  }
  return out;
}
function writeFuzzFile(file, list) {
  const parts = [];
  for (const f of list) {
    const h = Buffer.alloc(8);
    h.writeUInt32LE(f.json.length, 0);
    h.writeUInt32LE(f.bin ? f.bin.length : 0xffffffff, 4);
    parts.push(h, f.json);
    if (f.bin) parts.push(f.bin);
  }
  fs.writeFileSync(file, Buffer.concat(parts));
}
function jsResult(f) {
  try {
    const m = NNX.load(new Uint8Array(f.json.buffer, f.json.byteOffset, f.json.length), f.bin ? new Uint8Array(f.bin.buffer, f.bin.byteOffset, f.bin.length) : undefined);
    return { code: 'ok', id: m.info.modelId };
  } catch (e) {
    return { code: e instanceof NNX.NnxError ? e.code : 'JS:' + String(e.message).slice(0, 60), path: e.path };
  }
}

// ------------------------------------------------------------------ main
(async function main() {
  const t0 = Date.now();
  fs.rmSync(TMP, { recursive: true, force: true });
  const MD = path.join(TMP, 'm');
  fs.mkdirSync(MD, { recursive: true });
  const res = {};
  const b = sh('nice', ['-n', '10', 'bash', path.join(__dirname, 'c/build.sh'), 'asan', 'asan_trace', 'asan_port', 'neon']);
  if (b.status !== 0) throw new Error('build failed: ' + b.stderr);
  // ---- a. models: 60 random (incl. stress) + 10 Wizard nets
  const r = new G.Rng(5050);
  const items = [];
  G.configs(505, 50, { mlpShare: 0.15 }).forEach((c, i) => items.push(makeInputs(r, writeModel(MD, 'r' + i, c, r), 4, [1, 7, 9, 16][i % 4], i % 2 ? 'gauss' : 'wizard')));
  const rs = new G.Rng(5051);
  for (let i = 0; i < 10; i++) {
    const c = i < 7 ? G.genTfm(rs, 9000 + i) : G.genMlp(rs, 9000 + i);
    items.push(makeInputs(r, writeModel(MD, 's' + i, c, r, { stress: ['big', 'negzero', 'zero'][i % 3] }), 4, 9, ['zero', 'huge', 'subnormal', 'wizard'][i % 4]));
  }
  const want = ['runs__v5-tfm-full__nextjs__nets__N-C1F', 'runs__v5-tfm-full__nextjs__nets__bid4-kv-L3', 'runs__tfm-online__run2__lanes__3p__snapshots__v42__play', 'runs__tfm-online__run2__lanes__3p__snapshots__v42__bid',
    'optB-L3-h2', 'test-uni-mean-d48', 'src__playnet', 'cond', 'trump', 'bid5-gap-c1'];
  const netDir = PT.t4Nets(); // null without WIZARD_ROOT (the part is skipped); with it the cache and all 10 nets are required
  const realNets = [];
  if (netDir) {
    const files = fs.readdirSync(netDir).filter((f) => f.endsWith('.json'));
    for (const w of want) {
      const f = files.find((x) => x.includes(w) && !realNets.includes(x));
      if (!f) throw new Error(`WIZARD_ROOT is set but ${PT.T4_NETS} (made by T4, t4_wizard.js) has no net matching "${w}"`);
      realNets.push(f);
    }
  }
  for (const f of realNets) { // copy (inputs next to the model)
    const base = path.join(MD, 'w_' + f.replace(/\.json$/, ''));
    fs.copyFileSync(path.join(netDir, f), base + '.json');
    const binName = JSON.parse(fs.readFileSync(path.join(netDir, f), 'utf8')).weights.file;
    if (binName) { fs.copyFileSync(path.join(netDir, binName), path.join(MD, binName)); fs.copyFileSync(path.join(netDir, binName), base + '.bin'); }
    items.push(makeInputs(r, base + '.json', 3, 8, 'wizard'));
  }
  res.models = { random: 50, stress: 10, wizard: netDir ? realNets : PT.partSkipped(PT.REASONS.wizard, [`${PT.T4_NETS} (made by T4 from $WIZARD_ROOT)`]) };
  const job = (who, list) => { const jf = path.join(TMP, `job-${who}.json`); fs.writeFileSync(jf, JSON.stringify({ items: list.map((it) => Object.assign({}, it, { out: it.model.replace(/\.json$/, `.${who}.seg`) })) })); return jf; };
  require('./lib/run-js-seg.js');
  sh(process.execPath, [path.join(__dirname, 'lib/run-js-seg.js'), job('js', items)]);
  res.asanRuns = {};
  for (const v of ['asan', 'asan_trace', 'asan_port']) {
    const p = sh('nice', ['-n', '10', path.join(ROOT, 'tests/build', v, 'nnx_test'), 'run', job(v, items)], { env: ASAN_ENV });
    let diff = 0, traceDiff = 0, values = 0, traces = 0;
    for (const it of items) {
      const c = S.compare(S.readSegs(it.model.replace(/\.json$/, '.js.seg')), S.readSegs(it.model.replace(/\.json$/, `.${v}.seg`)));
      diff += c.diff + c.structure; traceDiff += c.traceDiff; values += c.values; traces += c.traces;
    }
    res.asanRuns[v] = { exit: p.status, report: sanitizerReport(p.stderr), values, diff, traces, traceDiff, stderr: PT.scrub(p.stderr).slice(-300) };
  }
  // threads under ASan (one workspace per thread)
  {
    const tm = items.find((it) => it.model.includes('w_runs__v5-tfm-full__nextjs__nets__N-C1F')) || items[0];
    const p = sh(path.join(ROOT, 'tests/build/asan/nnx_test'), ['threads', tm.model, tm.in, '4', '2', tm.k && tm.k[0] ? String(tm.k[0]) : '0'], { env: ASAN_ENV });
    res.asanThreads = { exit: p.status, report: sanitizerReport(p.stderr), out: p.stdout.trim().slice(0, 200) };
  }
  // API contract of the runtime calls (foreign / invalid caches, workspaces, K, stride, rows, handles), under ASan
  {
    const pick = (re) => items.find((it) => re.test(it.model));
    const a = pick(/N-C1F/) || items.find((it) => it.k.length && it.k[0]), b2 = pick(/bid4-kv-L3/) || items.filter((it) => it.k.length && it.k[0])[1];
    const mm = pick(/playnet/) || items.find((it) => it.rows);
    res.apiArgs = [a.model, b2.model, mm.model];
    const p = sh(path.join(ROOT, 'tests/build/asan/nnx_test'), ['apitest', ...res.apiArgs], { env: ASAN_ENV });
    let o = null;
    try { o = JSON.parse(p.stdout.trim()); } catch (e) { o = null; }
    res.asanApi = { exit: p.status, report: sanitizerReport(p.stderr), result: o, stderr: PT.scrub(p.stderr).slice(-300) };
  }
  // ---- b. fuzz
  const bases = [];
  const idx = JSON.parse(fs.readFileSync(path.join(__dirname, '../../common/tests/cases/index.json'), 'utf8'));
  for (const c of idx.filter((x) => x.expect === 'ok')) {
    const jf = path.join(__dirname, '..', '..', 'common', 'tests', 'cases', c.file);
    const json = fs.readFileSync(jf, 'utf8');
    const o = JSON.parse(json);
    bases.push({ id: c.id, json, bin: o.weights.file ? fs.readFileSync(path.join(__dirname, '..', '..', 'common', 'tests', 'cases', o.weights.file)) : null });
  }
  for (let i = 0; i < 20; i++) { const it = items[i]; bases.push({ id: 'r' + i, json: fs.readFileSync(it.model, 'utf8'), bin: fs.readFileSync(it.model.replace(/\.json$/, '.bin')) }); }
  const fz = fuzzInputs(new G.Rng(777), bases, NFUZZ);
  const fzFile = path.join(TMP, 'fuzz.bin');
  writeFuzzFile(fzFile, fz);
  const pc = sh('nice', ['-n', '10', path.join(ROOT, 'tests/build/asan/nnx_test'), 'loadmem', fzFile], { env: ASAN_ENV });
  const lines = pc.stdout.split('\n').filter((x) => x.length);
  const fres = { inputs: fz.length, cLines: lines.length, exit: pc.status, report: sanitizerReport(pc.stderr), acceptDiff: 0, codeDiff: 0, idDiff: 0, accepted: 0, byCode: {}, examples: [] };
  fz.forEach((f, i) => {
    const j = jsResult(f);
    const [cc, cx] = (lines[i] || 'MISSING\t').split('\t');
    fres.byCode[j.code] = (fres.byCode[j.code] || 0) + 1;
    if ((cc === 'ok') !== (j.code === 'ok')) fres.acceptDiff++;
    if (cc !== j.code) { fres.codeDiff++; if (fres.examples.length < 12) fres.examples.push({ i, base: f.base, op: f.op, c: cc, cPath: cx, js: j.code, jsPath: j.path }); }
    if (cc === 'ok') { fres.accepted++; if (JSON.parse(cx) !== j.id) fres.idDiff++; }
  });
  fres.stderr = PT.scrub(pc.stderr).slice(-300);
  res.fuzz = fres;
  // ---- c. leaks (production build, not ASan)
  res.leaks = {};
  const leaks = (name, argv) => {
    const p = sh('leaks', ['--atExit', '--', path.join(ROOT, 'tests/build/neon/nnx_test'), ...argv]);
    const m = /(\d+) leaks? for (\d+) total leaked bytes/.exec(p.stdout + p.stderr);
    res.leaks[name] = { leaks: m ? Number(m[1]) : null, bytes: m ? Number(m[2]) : null, exit: p.status };
  };
  const small = items.slice(0, 20);
  leaks('run', ['run', job('neon', small)]);
  const fzSmall = path.join(TMP, 'fuzz-small.bin');
  writeFuzzFile(fzSmall, fz.slice(0, 3000));
  leaks('fuzz', ['loadmem', fzSmall]);
  leaks('selftest', ['selftest']);
  leaks('apitest', ['apitest', ...res.apiArgs]);
  // ---- d. the addon under ASan
  {
    const AD = path.join(TMP, 'addon');
    fs.mkdirSync(AD, { recursive: true });
    const src = ['node/nnx_tfm_node.c', 'c/nnx_json.c', 'c/nnx_util.c', 'c/nnx_spec.c', 'c/nnx_load.c', 'c/nnx_fwd.c', 'c/nnx_selftest.c'].map((f) => path.join(ROOT, f));
    const bb = sh('nice', ['-n', '10', 'clang', '-O1', '-g', '-fno-omit-frame-pointer', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-mcpu=native', '-ffp-contract=off', '-fno-fast-math', '-std=c11',
      '-DNNX_TRACE', '-I' + NODE_INC, '-I' + path.join(ROOT, 'c'), '-I' + path.join(ROOT, 'exp/c'), '-I' + path.join(ROOT, '../common/rsilu/c'), '-shared', '-undefined', 'dynamic_lookup', '-o', path.join(AD, 'nnx_tfm_asan.node'), ...src]);
    const script = path.join(AD, 'run.js');
    fs.writeFileSync(script, `
const A = require(${JSON.stringify(path.join(AD, 'nnx_tfm_asan.node'))});
const NNX = require(${JSON.stringify(path.join(ROOT, 'js/tfm.js'))});
const items = ${JSON.stringify(items.slice(0, 40))};
const fs = require('fs');
let diff = 0, n = 0, errs = 0;
if (A.selftest() !== 0) throw new Error('selftest');
for (const it of items) {
  const h = A.pack(fs.readFileSync(it.model), fs.readFileSync(it.model.replace(/\\.json$/, '.bin')), 0);
  const I = A.info(h); const j = NNX.loadFile(it.model);
  const raw = fs.readFileSync(it.in); const X = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  let p = 0;
  for (let c = 0; c < it.contexts; c++) {
    if (I.kind === 'mlp') { const y = new Float32Array(I.nOut); A.mlp(h, X.subarray(p, p + I.inputs), y, null); const yj = j.forward(X.subarray(p, p + I.inputs)); n++; if (Buffer.compare(Buffer.from(y.buffer), Buffer.from(yj.buffer)) !== 0) diff++; p += I.inputs; continue; }
    const cache = new Float64Array(Math.ceil(I.cacheBytes / 8)); const out = new Float32Array(I.nCtx);
    A.context(h, X.subarray(p, p + I.ctxDim), cache, out); const cj = j.context(X.subarray(p, p + I.ctxDim)); p += I.ctxDim; n++;
    if (I.nCtx && Buffer.compare(Buffer.from(out.buffer), Buffer.from(cj.out.buffer)) !== 0) diff++;
    const K = it.k[c];
    if (K) { const Y = new Float32Array(K * I.nCand); A.cand(h, cache, X, K, I.candDim, p, Y); const Yj = j.candBatch(cj, X, K, { offset: p }); n++; if (Buffer.compare(Buffer.from(Y.buffer), Buffer.from(Yj.buffer)) !== 0) diff++; A.trace(h); p += K * I.candDim; }
  }
  // argument errors (must throw, not crash)
  const bad = [() => A.context(new ArrayBuffer(64), new Float32Array(4), null, null), () => A.context(h, new Float64Array(4), null, null),
    () => A.cand(h, new Float64Array(1), new Float32Array(1), 1, 1, 0, new Float32Array(1)), () => A.mlp(h, new Float32Array(0), new Float32Array(0), new Int32Array([99999])),
    () => A.cacheRead(h, new Float64Array(1), 2, 999), () => A.pack('{', null, 0), () => A.pack(fs.readFileSync(it.model), null, 0)];
  for (const f of bad) { try { f(); } catch (e) { errs++; } }
}
// reviews R1, R3, R8: the low-level calls stay memory-safe for any arguments (ASan watches): lengths checked without wrapping
// around, written arrays that overlap the model's memory or the cache, rows overlapping y: E_ARG; an empty rows list writes nothing
const mem = { checks: 0, fails: 0, bad: [] };
const expectErr = (name, f) => { mem.checks++; try { f(); mem.fails++; mem.bad.push(name + ': no error'); } catch (e) { if (e.code !== 'E_ARG') { mem.fails++; mem.bad.push(name + ': ' + (e.code || e.message)); } } };
{
  const n = 4096; // the reviewer's case: nCand = 4096, K = 2^52, stride = offset = 4096: K * nCand and offset + (K - 1) * stride + candDim wrap
  const cfg = { format: 'nnx-tfm', version: 1, kind: 'tfm', d: 2, layers: 1, attention: { heads: 1 }, ffn: { kind: 'relu' }, inputs: { ctx: 1, cand: 1 },
    projections: [{ name: 'a', in: 1 }], tokens: { ctx: [{ name: 't', parts: [{ proj: 'a', cols: [[0, 1]] }] }], cand: { name: 'k', parts: [{ proj: 'a', cols: [[0, 1]] }] } },
    outputs: { cand: { n, pooled: true } } };
  const lay = NNX.layoutOf(Object.assign({ weights: { dtype: 'f32', endian: 'little', align: 64, base64: '', bytes: 0, sha256: '0'.repeat(64), tensors: [] } }, cfg));
  const T = {}; for (const t of lay.tensors) T[t.name] = new Float32Array(t.numel).fill(0.01);
  const b = NNX.buildModel(cfg, T, { embed: true });
  const h = A.pack(b.json, null, 0), I = A.info(h);
  const cbuf = new ArrayBuffer(Math.ceil(I.cacheBytes / 8) * 8 + 4 * n);
  const cache = new Float64Array(cbuf, 0, Math.ceil(I.cacheBytes / 8));
  A.context(h, new Float32Array(1), cache, null);
  const X = new Float32Array(1024), Y = new Float32Array(1024);
  expectErr('cand K = 2^52, stride = offset = 4096 (wraps)', () => A.cand(h, cache, X, 2 ** 52, 4096, 4096, Y));
  expectErr('cand K = 2^53 - 1', () => A.cand(h, cache, X, 2 ** 53 - 1, 1, 0, Y));
  expectErr('cand offset = 2^53 - 1', () => A.cand(h, cache, X, 1, 1, 2 ** 53 - 1, Y));
  expectErr('cand stride = 2^53 - 1, K = 3', () => A.cand(h, cache, X, 3, 2 ** 53 - 1, 0, Y));
  expectErr('cand out overlaps the cache', () => A.cand(h, cache, X, 1, 1, 0, new Float32Array(cbuf, 0, n)));
  expectErr('cand out overlaps the model', () => A.cand(h, cache, X, 1, 1, 0, new Float32Array(h, 0, n)));
  expectErr('context cache overlaps the model', () => A.context(h, new Float32Array(1), new Float64Array(h, 0, Math.ceil(I.cacheBytes / 8)), null));
  const Yg = new Float32Array(n); A.cand(h, cache, X, 1, 1, 0, Yg); // still a valid context after the refused calls
  mem.checks++; if (!(Yg[0] === Yg[0])) { mem.fails++; mem.bad.push('cand after refused calls'); }
}
{
  const cfg = { format: 'nnx-tfm', version: 1, kind: 'mlp', inputs: { x: 3 }, hidden: [4], outputs: { n: 5 } };
  const T = { 'mlp.0.weight': Float32Array.from({ length: 12 }, (_, i) => (i % 5) - 2), 'mlp.0.bias': new Float32Array(4).fill(0.5),
    'mlp.1.weight': Float32Array.from({ length: 20 }, (_, i) => (i % 7) - 3), 'mlp.1.bias': new Float32Array(5).fill(1) };
  const b = NNX.buildModel(cfg, T, { embed: true });
  const h = A.pack(b.json, null, 0);
  const x = Float32Array.of(1, 2, 3);
  for (const rows of [new Int32Array(0), new Int32Array(new ArrayBuffer(0))]) {
    const y = new Float32Array(5).fill(-7); A.mlp(h, x, y, rows);
    mem.checks++; if (!y.every((v) => v === -7)) { mem.fails++; mem.bad.push('mlp rows = [] wrote ' + Array.from(y).join(' ')); }
  }
  const ab = new ArrayBuffer(4 * 6);
  expectErr('mlp rows overlap y', () => A.mlp(h, x, new Float32Array(ab, 0, 5), new Int32Array(ab, 4, 2)));
  expectErr('mlp y overlaps the model', () => A.mlp(h, x, new Float32Array(h, 0, 5), null));
  expectErr('mlp rows overlap the model', () => A.mlp(h, x, new Float32Array(5), new Int32Array(h, 0, 2)));
}
console.log(JSON.stringify({ n, diff, errs, mem }));
`);
    // DYLD_INSERT_LIBRARIES must be set after nice: SIP-protected /usr/bin binaries drop DYLD_* variables
    const p = bb.status === 0 ? sh('nice', ['-n', '10', 'env', 'DYLD_INSERT_LIBRARIES=' + ASAN_RT, process.execPath, script], { env: ASAN_ENV }) : { status: -1, stdout: '', stderr: bb.stderr };
    let o = null;
    try { o = JSON.parse(p.stdout.trim().split('\n').pop()); } catch (e) { o = null; }
    res.asanAddon = { build: bb.status, exit: p.status, report: sanitizerReport(p.stderr), result: o, stderr: PT.scrub(p.stderr || '').slice(-400) };
  }
  // ---- e. node: load / drop max(1000, ceil(1000 MiB / packedBytes)) times, in a fresh process (RSS ten times at equal steps, after
  // a GC); the count makes the allocated volume at least about 1000 MB for every model (1000 loads for the Wizard net)
  {
    const nnx = realNets.length ? path.join(MD, 'w_' + realNets[0]) : items[0].model;
    const script = path.join(TMP, 'reload.js');
    fs.writeFileSync(script, `
const fs = require('fs'); const NN = require(${JSON.stringify(path.join(ROOT, 'node'))});
const nnx = ${JSON.stringify(nnx)};
const json = fs.readFileSync(nnx), bin = fs.readFileSync(nnx.replace(/\\.json$/, '.bin'));
const rss = [];
let packed = NN.load(new Uint8Array(json), new Uint8Array(bin)).info.packedBytes;
const loads = Math.max(1000, Math.ceil(1000 * 1048576 / packed));
const at = new Set(Array.from({ length: 10 }, (_, k) => Math.round(loads * (k + 1) / 10)));
for (let i = 0; i < loads; i++) {
  const m = NN.load(new Uint8Array(json), new Uint8Array(bin));
  packed = m.info.packedBytes;
  if (m.kind === 'tfm') { const c = m.context(new Float32Array(m.ctxDim)); if (m.hasCand) m.candBatch(c, new Float32Array(4 * m.candDim), 4); } else m.forward(new Float32Array(m.nIn));
  if (at.has(i + 1)) { global.gc(); const u = process.memoryUsage(); rss.push([u.rss, u.arrayBuffers]); }
}
console.log(JSON.stringify({ loads, packedBytes: packed, rss }));
`);
    const p = sh('nice', ['-n', '10', process.execPath, '--expose-gc', script]);
    let o = null;
    try { o = JSON.parse(p.stdout.trim()); } catch (e) { o = null; }
    // gates (at the end of the test): the ArrayBuffer memory (where the packed models live) stays below 64 MB at every sample, and
    // RSS grows from the second sample to the last by less than a tenth of allocatedMB (= loads * packedBytes; macOS malloc keeps
    // freed pages, so RSS moves by a few tens of MB without a leak, while a leak of the models grows it by about allocatedMB)
    res.nodeReload = o ? { model: path.basename(nnx), loads: o.loads, packedBytes: o.packedBytes, allocatedMB: Math.round(o.loads * o.packedBytes / 1048576),
      rssMB: o.rss.map((x) => Math.round(x[0] / 1048576)), arrayBuffersMB: o.rss.map((x) => Math.round(x[1] / 1048576)),
      rssGrowthMB: Math.round((o.rss[o.rss.length - 1][0] - o.rss[1][0]) / 1048576), maxArrayBuffersMB: Math.round(Math.max(...o.rss.map((x) => x[1])) / 1048576), gc: true }
      : { error: PT.scrub(p.stderr || '').slice(-300), gc: false };
  }
  // ---- f. rows in a SharedArrayBuffer changed by a worker during the calls (production addon), in a fresh process
  {
    const p = sh(process.execPath, [path.join(__dirname, 'lib/rows-race.js'), '--ms', '250']);
    let o = null;
    try { o = JSON.parse(p.stdout.trim().split('\n').pop()); } catch (e) { o = null; }
    res.rowsRace = o ? Object.assign({ exit: p.status }, o) : { exit: p.status, error: PT.scrub(p.stderr || '').slice(-300) };
    if (o && o.skipped) console.error(`t5 f skipped: ${o.skipped}`);
  }
  res.seconds = Math.round((Date.now() - t0) / 1000);
  res.skippedParts = (PT.isPartSkipped(res.models.wizard) ? ['models.wizard'] : []).concat(PT.skippedParts(res));
  const ar = Object.values(res.asanRuns);
  res.pass = ar.every((x) => x.exit === 0 && !x.report && x.diff === 0 && x.traceDiff === 0 && x.values > 0) && res.asanRuns.asan_trace.traces > 0 &&
    res.asanThreads.exit === 0 && !res.asanThreads.report &&
    res.asanApi.exit === 0 && !res.asanApi.report && res.asanApi.result && res.asanApi.result.apiFailures === 0 && res.asanApi.result.apiChecks > 30 &&
    fres.exit === 0 && !fres.report && fres.cLines === fres.inputs && fres.acceptDiff === 0 && fres.codeDiff === 0 && fres.idDiff === 0 &&
    Object.values(res.leaks).every((x) => x.leaks === 0) &&
    res.asanAddon.exit === 0 && !res.asanAddon.report && res.asanAddon.result && res.asanAddon.result.diff === 0 &&
    res.asanAddon.result.mem && res.asanAddon.result.mem.checks === 13 && res.asanAddon.result.mem.fails === 0 &&
    res.nodeReload.gc && res.nodeReload.maxArrayBuffersMB < 64 && res.nodeReload.rssGrowthMB < res.nodeReload.allocatedMB / 10 &&
    res.rowsRace.exit === 0 && (res.rowsRace.pass === true || PT.isPartSkipped(res.rowsRace));
  if (res.pass && !args.includes('--keep')) fs.rmSync(TMP, { recursive: true, force: true }); // review R9: ~0.6 GB of fuzz inputs, models, outputs
  PT.writeJson(path.join(PT.OUT, 't5_robust.json'), res);
  console.log(JSON.stringify(res, (k, v) => (k === 'stderr' || k === 'examples' ? undefined : v)));
  process.exitCode = res.pass ? 0 : 1;
})().catch((e) => { console.error(e); process.exitCode = 1; });
