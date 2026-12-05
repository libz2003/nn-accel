// T18 (1.5.0, step 4 part 4a): RMSNorm in the file format and the readers (DESIGN.md §2.2, §2.5 step 15, §2.6, §5.2 (3b)).
//   a2       nothing of LayerNorm moves: the first 7 cases of spec/golden/golden.json, of the GOLDEN block of infer/js/tfm.js and of
//            infer/c/nnx_golden.h equal those of 1.4.0-metal (tests/ref/1.4.0-metal, sha256-pinned) and only the two RMS cases follow
//            (then the cases of later versions, LATER_GOLDEN: golden-mlp-tanh, 1.6.0); every T1 case of
//            1.4.0-metal, matched by its "what" text, keeps its verdict, but the three "kind: unsupported rmsnorm" cases, which are now
//            the valid RMS-bias-on cases of the same ids; infer/c/nnx_probe.h only gained lines (the RMS group; 1.6.0: also
//            the TANH group).
//   schema   the compiled norm table (nnx_test schemadefault, neon and port) = Python's spec = JS's SCHEMA = gen-random's NORMS;
//            the generated files are up to date (embed-schema, embed-schema-c, make-golden, embed-golden-c, make-probe --check).
//   kernel   >= 200,000 rows through `nnx_test norm` (the production norm_rows) in the builds neon, port, neon_O0, contract_fast,
//            port_contract_fast, trace, asan (and x86_64, x86_64_fma_fast with Rosetta 2) = infer/js/tfm.js's rmsNorm = an independent
//            double reference written here (§5.2 (3b) with Math.sqrt, checked equal to crsqrt on these inputs): ms, r, the outputs
//            before rounding and the float outputs bit for bit (NaN = NaN); d 1 .. 128, eps 2^-126 .. 0.1, bias off and on, rows
//            Gaussian, 0/1-like with -0, all +-0, float32 subnormals, 1e30 / 3e38, +-Inf, wide scales, constant; LayerNorm through
//            the same tool = infer/js/tfm.js's layerNorm (a control that the tool works).
//   models   the RMS models of T2 (infer/tests/lib/t2-models.js group 'rmsnorm') through the asan, asan_trace, asan_port and trace builds
//            (C = JS, traces included) and the Node addon (prod and trace: outputs, K / V, u and traces = JS); info.norm of JS and
//            the addon (C's nnx_info) agree; nnx_test threads (4 threads = 1) on a bias-off and a bias-on model.
//   t1rms    the T1 cases of RMSNorm (v-rms*, s053 / s226 / s408, rs*, n*) in C (neon), JS and Python: results and error paths
//            equal on all three; the modelId of "layernorm with bias true written out" is v-kv's, of "rmsnorm with bias false
//            written out" v-rms's.
//   mutants  JS mutants J1..J13 of rmsNorm (patched copies of infer/js/tfm.js under tmp/t18; each patch applies exactly once): each
//            must change some output or trace of the 'rmsnorm' models against the C trace build, with every runner exiting 0 and
//            no error (design 7.7; only J10, the broken dispatch, may also be caught by failing); the null control J0 (an
//            identity patch through the same copy and runner) must give no difference, exit 0 and no error, selfTest() 0; the
//            other selfTest() results are information. The C breaks 17..28 (infer/tests/c/build.sh) must fail nnx_selftest() in the
//            NNX_PG_RMS group.
// Usage: PY=python3 node tests/t18_rmsnorm.js [--workers 6]  -> tests/out/t18_rmsnorm.json   (tmp/t18 is left for run_all.sh)
// The 1.4.0-metal files come from tests/ref/1.4.0-metal (byte copies, checked against tests/ref/MANIFEST.tsv and the pins below);
// the old T1 case files only as their sha256 (tests/ref/1.4.0-metal/cases.sha256.tsv).
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const crypto = require('crypto');
const NNX = require('../../infer/js/tfm.js');
const G = require('../tools/gen-random.js');
const S = require('../../infer/tests/lib/seg.js');
const { makeModels } = require('../../infer/tests/lib/t2-models.js');
const PT = require('./lib/portable.js');
const RF = require('./lib/ref-files.js');

const ROOT = path.resolve(__dirname, '..');
const TMP = path.join(ROOT, 'tmp', 't18');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const WORKERS = Number(arg('--workers', 6));
const PY = process.env.PY || 'python3';
const REF = '1.4.0-metal'; // the last 1.4.0 state of the Metal transformer work (step 4 began there): tests/ref/1.4.0-metal
const REF_SHA256 = {
  'tfm/spec/golden/golden.json': 'b11a03963efe4031e5323056e82ce78e680347232588768cfac7390ca5412770',
  'tfm/js/tfm.js': '99f667bd3afbf0fbe5d6291ed778ec9a917960485db8ddb04c8def586c405198',
  'tfm/c/nnx_golden.h': 'e30868f78df1b6388c10368b92df465afeba907ce2f1957b6b1d7eb06966aee6',
  'tfm/tests/cases/index.json': 'bf703ffa1f718fd22b3bedb8daba3b592bb96ed39e2cb1c6adc79d20f33a84cd',
  'tfm/c/nnx_probe.h': '07160f24f80dd1d6dd9ba4879169646ad152264c6827fdc31ba6f88da2f737fe',
};
const ADDED_GOLDEN = ['golden-kv-rmsnorm', 'golden-ctx-rmsnorm-bias'];
const LATER_GOLDEN = ['golden-mlp-tanh']; // appended after the RMS cases by later versions (1.6.0: the MLP's tanh, T21)
const NOW_GOLDEN = ADDED_GOLDEN.concat(LATER_GOLDEN);
const ROSETTA = process.platform === 'darwin' && process.arch === 'arm64' && cp.spawnSync('arch', ['-x86_64', '/usr/bin/true']).status === 0;
const KERNEL_BUILDS = ['neon', 'port', 'neon_O0', 'contract_fast', 'port_contract_fast', 'trace', 'asan'].concat(ROSETTA ? ['x86_64', 'x86_64_fma_fast'] : []);
const MODEL_BUILDS = ['trace', 'asan', 'asan_trace', 'asan_port'];
const BREAKS = [17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28].map((k) => 'break' + k);
const isX86 = (v) => v.startsWith('x86_64');
const drv = (v) => path.join(ROOT, '../infer/tests/build', v, 'nnx_test');
const drvCmd = (v, a) => (isX86(v) ? ['arch', ['-x86_64', drv(v), ...a]] : [drv(v), a]);
const runDrv = (v, a, opts) => { const [c, x] = drvCmd(v, a); return cp.spawnSync(c, x, Object.assign({ encoding: 'utf8', maxBuffer: 1 << 30 }, opts)); };
const sha = (b) => crypto.createHash('sha256').update(b).digest('hex');
function refFile(f) {
  const b = RF.refBytes('T18', REF, f, REF_SHA256[f]);
  if (sha(b) !== REF_SHA256[f]) throw new Error(`${REF}:${f}: sha256 ${sha(b)} is not the pinned one`);
  return b.toString('utf8');
}
function ensureBuilds(list) {
  const missing = list.filter((v) => !fs.existsSync(drv(v)));
  if (!missing.length) return;
  const b = cp.spawnSync('nice', ['-n', '10', 'bash', path.join(__dirname, '../../infer/tests/c/build.sh'), ...missing], { encoding: 'utf8' });
  // error texts that can reach the result (here through the stack that step() stores) are scrubbed before they are cut: a cut
  // inside a path would hide it from the scrub at the write
  if (b.status !== 0) throw new Error('build failed: ' + PT.scrub(b.stderr || '').slice(-400));
}

// ------------------------------------------------------------------ a2: LayerNorm does not move
function goldenBlock(src) {
  const A = '  // BEGIN GENERATED GOLDEN', B = '  // END GENERATED GOLDEN';
  const a = src.indexOf(A), b = src.indexOf(B);
  if (a < 0 || b < a) throw new Error('GOLDEN markers not found');
  const m = /^  const GOLDEN = (.*);\n$/s.exec(src.slice(src.indexOf('\n', a) + 1, b));
  if (!m) throw new Error('GOLDEN block not parsed');
  return JSON.parse(m[1]);
}
// infer/c/nnx_golden.h -> { blocks: per case the text from its name comment through its x array, rows: the table rows (no trailing comma),
// n: NNX_GOLDEN_N, rest: every other line (the first line and the table's size apart) }
function goldenH(text) {
  const L = text.split('\n');
  const t0 = L.findIndex((l) => l.startsWith('static const nnx_golden_case nnx_golden['));
  const t1 = L.indexOf('};', t0);
  if (t0 < 0 || t1 < 0) throw new Error('nnx_golden.h: table not found');
  const blocks = [], drop = new Set([0]);
  for (let i = 0; ; i++) {
    const s = L.indexOf(`static const char nnx_golden_json_${i}[] =`);
    if (s < 0) break;
    const e = L.findIndex((l, k) => k > s && l.startsWith(`static const uint32_t nnx_golden_x_${i}[`));
    if (e < 0) throw new Error(`nnx_golden.h: case ${i} has no x array`);
    blocks.push(L.slice(s - 1, e + 1).join('\n'));
    for (let k = s - 1; k <= e; k++) drop.add(k);
  }
  for (let k = t0 + 1; k < t1; k++) drop.add(k);
  const rows = L.slice(t0 + 1, t1).map((l) => l.replace(/,$/, ''));
  const nm = /^#define NNX_GOLDEN_N (\d+)$/m.exec(text);
  const rest = L.filter((_, k) => !drop.has(k)).map((l) => l.replace(/^static const nnx_golden_case nnx_golden\[\d+\]/, 'TABLE').replace(/^#define NNX_GOLDEN_N \d+$/, 'N'));
  return { blocks, rows, n: nm ? Number(nm[1]) : -1, rest: rest.join('\n') };
}
const THREE = { 'kv: kind: unsupported rmsnorm @ norm.kind': 'kv', 'pooled: kind: unsupported rmsnorm @ norm.kind': 'pooled', 'ctx: kind: unsupported rmsnorm @ norm.kind': 'ctx' };
const NEW_WHAT = (b) => `${b}: kind: rmsnorm with bias on and the LayerNorm tensors (1.5.0; E_UNSUPPORTED before) @ norm.kind`;
// tests/ref/1.4.0-metal/cases.sha256.tsv (columns path, sha256): the sha256 of each old T1 case file, by its path in that tree
function oldCaseHashes() {
  const f = path.join(RF.REF_DIR, REF, 'cases.sha256.tsv');
  let text;
  try { text = fs.readFileSync(f, 'utf8'); } catch (e) { throw new Error(`T18 needs ${RF.REF_REL}/${REF}/cases.sha256.tsv: missing`); }
  const L = text.split('\n').filter((l) => l);
  if (L[0] !== 'path\tsha256') throw new Error(`${RF.REF_REL}/${REF}/cases.sha256.tsv: the header is not "path<TAB>sha256"`);
  return new Map(L.slice(1).map((l) => l.split('\t')));
}
function partA2() {
  const r = {};
  // golden.json
  const go = JSON.parse(refFile('tfm/spec/golden/golden.json')), gn = JSON.parse(fs.readFileSync(path.join(ROOT, 'spec/golden/golden.json'), 'utf8'));
  const gj = { oldCases: go.cases.length, newCases: gn.cases.length, firstSame: 0, added: gn.cases.slice(go.cases.length).map((c) => c.model.name),
    aboutSame: go.about === gn.about, keysSame: JSON.stringify(Object.keys(go)) === JSON.stringify(Object.keys(gn)) };
  go.cases.forEach((c, i) => { if (gn.cases[i] && JSON.stringify(c) === JSON.stringify(gn.cases[i])) gj.firstSame++; });
  gj.pass = gj.oldCases === 7 && gj.newCases === 7 + NOW_GOLDEN.length && gj.firstSame === 7 && JSON.stringify(gj.added) === JSON.stringify(NOW_GOLDEN) && gj.aboutSame && gj.keysSame;
  r.goldenJson = gj;
  // the GOLDEN block of infer/js/tfm.js
  const jo = goldenBlock(refFile('tfm/js/tfm.js')), jn = goldenBlock(fs.readFileSync(path.join(ROOT, '../infer/js/tfm.js'), 'utf8'));
  const jb = { oldCases: jo.length, newCases: jn.length, firstSame: jo.filter((c, i) => jn[i] && JSON.stringify(c) === JSON.stringify(jn[i])).length,
    added: jn.slice(jo.length).map((c) => c.model.name) };
  jb.pass = jb.oldCases === 7 && jb.newCases === 7 + NOW_GOLDEN.length && jb.firstSame === 7 && JSON.stringify(jb.added) === JSON.stringify(NOW_GOLDEN);
  r.goldenJs = jb;
  // infer/c/nnx_golden.h
  const ho = goldenH(refFile('tfm/c/nnx_golden.h')), hn = goldenH(fs.readFileSync(path.join(ROOT, '../infer/c/nnx_golden.h'), 'utf8'));
  const hb = { oldCases: ho.blocks.length, newCases: hn.blocks.length, blocksSame: ho.blocks.filter((b, i) => b === hn.blocks[i]).length,
    rowsSame: ho.rows.filter((b, i) => b === hn.rows[i]).length, newRows: hn.rows.length, n: hn.n, restSame: ho.rest === hn.rest,
    added: hn.blocks.slice(ho.blocks.length).map((b) => b.split('\n')[0]) };
  hb.pass = hb.oldCases === 7 && hb.newCases === 7 + NOW_GOLDEN.length && hb.blocksSame === 7 && ho.rows.length === 7 && hb.rowsSame === 7 &&
    hb.newRows === 7 + NOW_GOLDEN.length && hb.n === 7 + NOW_GOLDEN.length && hb.restSame && JSON.stringify(hb.added) === JSON.stringify(NOW_GOLDEN.map((n) => `/* ${n} */`));
  r.goldenC = hb;
  // T1 cases, matched by their "what" text
  const oi = JSON.parse(refFile('tfm/tests/cases/index.json')), ni = JSON.parse(fs.readFileSync(path.join(__dirname, 'cases/index.json'), 'utf8'));
  const byWhat = new Map(ni.map((c) => [c.what, c])), byId = new Map(ni.map((c) => [c.id, c]));
  const t = { oldCases: oi.length, newCases: ni.length, whatsUniqueOld: new Set(oi.map((c) => c.what)).size === oi.length,
    whatsUniqueNew: byWhat.size === ni.length, verdictKept: 0, three: 0, sameIdFile: 0, bad: [],
    prefixOrderSame: oi.every((c, i) => ni[i] && ni[i].id === c.id) };
  for (const c of oi) {
    if (THREE[c.what]) {
      const n = byId.get(c.id);
      if (!byWhat.has(c.what) && n && n.what === NEW_WHAT(THREE[c.what]) && n.expect === 'ok' && n.file === c.file) t.three++;
      else t.bad.push({ id: c.id, what: c.what });
      continue;
    }
    const n = byWhat.get(c.what);
    if (n && n.expect === c.expect) t.verdictKept++; else t.bad.push({ id: c.id, what: c.what, expect: c.expect, now: n && n.expect });
    if (n && n.id === c.id && n.file === c.file) t.sameIdFile++;
  }
  // information: the bytes of the old case files, compared by sha256 in the order of the old index (the three slots are expected
  // to differ); a case file of the old index without a row in the hash list is an error, never a silent "differ"
  const files = oi.map((c) => c.file);
  const old = oldCaseHashes();
  const noRow = files.filter((f) => !old.has(`tfm/tests/cases/${f}`));
  if (noRow.length) throw new Error(`${RF.REF_REL}/${REF}/cases.sha256.tsv has no row for ${noRow.length} case files of the old index, e.g. ${noRow[0]}`);
  t.bytesSame = 0; t.bytesDiffer = [];
  for (const f of files) {
    const a = old.get(`tfm/tests/cases/${f}`), p = path.join(__dirname, 'cases', f);
    if (fs.existsSync(p) && sha(fs.readFileSync(p)) === a) t.bytesSame++; else t.bytesDiffer.push(f);
  }
  t.newIds = ni.filter((c) => !oi.some((o) => o.id === c.id)).length;
  t.bad = t.bad.slice(0, 20);
  t.pass = t.whatsUniqueOld && t.whatsUniqueNew && t.three === 3 && t.verdictKept === oi.length - 3 && t.prefixOrderSame;
  r.t1 = t;
  // infer/c/nnx_probe.h: every line of 1.4.0-metal's (but the first comment block, the enum line, NNX_PR_SCRATCH, NNX_PR_VALUES) appears in the
  // new file in the same order (the RMS group was only appended)
  const po = refFile('tfm/c/nnx_probe.h').split('\n'), pn = fs.readFileSync(path.join(ROOT, '../infer/c/nnx_probe.h'), 'utf8').split('\n');
  const e0 = po.findIndex((l) => l.includes('*/'));
  let j = 0, missing = 0, checked = 0;
  po.forEach((l, i) => {
    if (i <= e0 || l.startsWith('enum { NNX_PG_') || l.startsWith('#define NNX_PR_SCRATCH') || l.startsWith('#define NNX_PR_VALUES')) return;
    checked++;
    while (j < pn.length && pn[j] !== l) j++;
    if (j >= pn.length) { missing++; j = 0; } else j++;
  });
  r.probe = { checked, missing, oldLines: po.length, newLines: pn.length, pass: checked > 0 && missing === 0 };
  r.pass = gj.pass && jb.pass && hb.pass && t.pass && r.probe.pass;
  return r;
}

// ------------------------------------------------------------------ schema: one norm table on every side
function partSchema() {
  const r = {};
  r.c = Object.fromEntries(['neon', 'port'].map((v) => [v, JSON.parse(runDrv(v, ['schemadefault']).stdout)]));
  const code = 'import json, sys\nsys.path.insert(0, sys.argv[1] + "/python")\nfrom nnx_tfm import spec as S\n' +
    'print(json.dumps({"kinds": list(S.NORM_KINDS), "default": S.NORM_BIAS_DEFAULT, "unsup": {k: list(v) for k, v in S.NORM_BIAS_UNSUPPORTED.items()}, "defaultKind": S.DEFAULT_NORM_KIND}))';
  const p = cp.spawnSync(PY, ['-B', '-c', code, path.join(ROOT, '..', 'train')], { encoding: 'utf8', env: Object.assign({}, process.env, { PYTHONDONTWRITEBYTECODE: '1' }) });
  r.python = p.status === 0 ? JSON.parse(p.stdout) : { error: PT.scrub(p.stderr || '').slice(-300) };
  const NF = NNX.SCHEMA.tfm.fields.find((f) => f.key === 'norm').fields;
  const K = NF.find((f) => f.key === 'kind'), B = NF.find((f) => f.key === 'bias');
  r.js = { kinds: K.enum, default: B.defaultByKind, unsup: B.unsupportedByKind || {}, defaultKind: K.default };
  r.genRandom = G.NORMS;
  const kinds = JSON.stringify(r.js.kinds);
  let ok = r.python.kinds && JSON.stringify(r.python.kinds) === kinds && JSON.stringify(G.NORMS) === kinds && r.python.defaultKind === r.js.defaultKind &&
    r.js.defaultKind === 'layernorm' && kinds === '["layernorm","rmsnorm"]';
  for (const v of ['neon', 'port']) {
    const c = r.c[v];
    ok = ok && JSON.stringify(c.normKinds) === kinds;
    for (const k of r.js.kinds) {
      const off = (r.js.unsup[k] || []).includes(false) ? 1 : 0;
      ok = ok && c.normBiasDefault[k] === +r.js.default[k] && r.python.default[k] === r.js.default[k] &&
        c.normBiasOffRefused[k] === off && ((r.python.unsup[k] || []).includes(false) ? 1 : 0) === off;
    }
  }
  r.tablesEqual = !!ok;
  r.upToDate = Object.fromEntries(['embed-schema.js', 'embed-schema-c.js', 'make-golden.js', 'embed-golden-c.js', 'make-probe.js'].map((t) =>
    [t, cp.spawnSync(process.execPath, [path.join(ROOT, t === 'make-golden.js' ? 'tools' : '../infer/tools', t), '--check']).status === 0]));
  r.pass = r.tablesEqual && Object.values(r.upToDate).every((x) => x);
  return r;
}

// ------------------------------------------------------------------ kernel: nnx_test norm = rmsNorm = the reference
const f32 = Math.fround;
const KD = [1, 2, 3, 7, 8, 9, 33, 64, 65, 128];
const KEPS = [2 ** -126, 1e-6, 1e-5, 1e-3, 0.1];
const KROWS = ['gauss', 'wizard', 'zero', 'subnormal', 'huge', 'inf', 'wide', 'const'];
function kernelRow(r, d, kind) {
  if (kind === 'const') return new Float32Array(d).fill(f32(r.gauss() * 3));
  if (kind === 'wide') return Float32Array.from({ length: d }, () => r.gauss() * 2 ** r.int(-60, 60));
  if (kind === 'inf') { const x = G.inputs(r, d, 'gauss'); x[r.int(0, d - 1)] = r.chance(0.5) ? Infinity : -Infinity; return x; }
  return G.inputs(r, d, kind);
}
function kernelRecords() {
  const r = new G.Rng(900388);
  const recs = [];
  const gains = (d, kind) => Float64Array.from({ length: d }, (_, i) => { const g = f32(1 + 0.3 * r.gauss()); return kind === 'zero' && i % 2 ? -g : g; });
  const biases = (d) => Float64Array.from({ length: d }, () => f32(0.5 * r.gauss()));
  for (const d of KD) for (const eps of KEPS) for (const hb of [0, 1]) for (const kind of KROWS) {
    const rows = 256, X = new Float32Array(rows * d);
    for (let q = 0; q < rows; q++) X.set(kernelRow(r, d, kind), q * d);
    recs.push({ kind: 1, rows, d, hb, eps, X, g: gains(d, kind), b: hb ? biases(d) : null, rowKind: kind });
  }
  for (const d of KD) for (const eps of [1e-5, 0.1]) for (const kind of ['gauss', 'wizard', 'zero', 'const']) { // LayerNorm (control)
    const rows = 32, X = new Float32Array(rows * d);
    for (let q = 0; q < rows; q++) X.set(kernelRow(r, d, kind), q * d);
    recs.push({ kind: 0, rows, d, hb: 1, eps, X, g: gains(d, kind), b: biases(d), rowKind: kind });
  }
  return recs;
}
function writeNormInput(file, recs) {
  const parts = [Buffer.from('NNXNRM01')];
  for (const c of recs) {
    const h = Buffer.alloc(24);
    h.writeInt32LE(c.kind, 0); h.writeInt32LE(c.rows, 4); h.writeInt32LE(c.d, 8); h.writeInt32LE(c.hb, 12); h.writeDoubleLE(c.eps, 16);
    parts.push(h, Buffer.from(c.X.buffer, c.X.byteOffset, c.X.byteLength), Buffer.from(c.g.buffer, c.g.byteOffset, c.g.byteLength));
    if (c.hb) parts.push(Buffer.from(c.b.buffer, c.b.byteOffset, c.b.byteLength));
  }
  fs.writeFileSync(file, Buffer.concat(parts));
}
// infer/js/tfm.js's kernels with a recording trace (k0 = 1): st = [mu or ms, r] per row, yd, y
function jsNorm(c) {
  const st = new Float64Array(2 * c.rows), yd = new Float64Array(c.rows * c.d), y = new Float32Array(c.rows * c.d);
  const fn = c.kind === 1 ? NNX._rmsNorm : NNX._layerNorm;
  for (let q = 0; q < c.rows; q++) {
    const TR = { add: (k, l, t, e, v) => { if (k === 1) st[2 * q] = v; else if (k === 2) st[2 * q + 1] = v; else if (k === 3) yd[q * c.d + e] = v; } };
    fn(c.X, q * c.d, c.d, c.g, c.b, c.eps, y, q * c.d, TR, 1, 0, q);
  }
  return { st, yd, y };
}
// the independent reference (§5.2 (3b), written here with Math.sqrt): s = +0, s = s + x_i * x_i in index order; ms = s / d;
// r = 1 / sqrt(ms + eps); p = (x_i * r) * w_i; bias on: p + b_i, off: p (nothing added); y = f32
function refRms(c) {
  const st = new Float64Array(2 * c.rows), yd = new Float64Array(c.rows * c.d), y = new Float32Array(c.rows * c.d);
  let sqrtDiff = 0;
  for (let q = 0; q < c.rows; q++) {
    const o = q * c.d;
    let s = 0;
    for (let i = 0; i < c.d; i++) { const xi = c.X[o + i]; s = s + xi * xi; }
    const ms = s / c.d, z = ms + c.eps, sq = Math.sqrt(z), r = 1 / sq;
    if (S.diffCount(Float64Array.of(sq), Float64Array.of(NNX.crsqrt(z)))) sqrtDiff++;
    st[2 * q] = ms; st[2 * q + 1] = r;
    for (let i = 0; i < c.d; i++) {
      const p = (c.X[o + i] * r) * c.g[i];
      const v = c.b ? p + c.b[i] : p;
      yd[o + i] = v; y[o + i] = f32(v);
    }
  }
  return { st, yd, y, sqrtDiff };
}
function partKernel() {
  ensureBuilds(KERNEL_BUILDS);
  const recs = kernelRecords();
  const inF = path.join(TMP, 'norm.in.bin'), outF = path.join(TMP, 'norm.out.bin');
  writeNormInput(inF, recs);
  const exp = recs.map(jsNorm);
  const r = { records: recs.length, rmsRows: 0, lnRows: 0, rmsValues: 0, refDiff: 0, sqrtDiff: 0, builds: {} };
  const cov = { negZeroOutBiasOff: 0, nanOut: 0, infOut: 0, subnormalOut: 0, zeroMs: 0, d1: 0, biasOff: 0, biasOn: 0 };
  recs.forEach((c, i) => {
    if (c.kind !== 1) { r.lnRows += c.rows; return; }
    r.rmsRows += c.rows; r.rmsValues += c.rows * c.d;
    if (c.hb) cov.biasOn += c.rows; else cov.biasOff += c.rows;
    if (c.d === 1) cov.d1 += c.rows;
    const ref = refRms(c), e = exp[i];
    r.refDiff += S.diffCount(ref.st, e.st) + S.diffCount(ref.yd, e.yd) + S.diffCount(ref.y, e.y);
    r.sqrtDiff += ref.sqrtDiff;
    for (let q = 0; q < c.rows; q++) if (e.st[2 * q] === 0) cov.zeroMs++;
    for (const v of e.y) { if (v !== v) cov.nanOut++; else if (!Number.isFinite(v)) cov.infOut++; else if (v === 0 && 1 / v < 0 && !c.hb) cov.negZeroOutBiasOff++; else if (v !== 0 && Math.abs(v) < 2 ** -126) cov.subnormalOut++; }
  });
  r.coverage = cov;
  for (const v of KERNEL_BUILDS) {
    const t = Date.now();
    const p = runDrv(v, ['norm', inF, outF]);
    const b = { exit: p.status, rms: 0, ln: 0, values: 0 };
    if (p.status === 0) {
      const buf = fs.readFileSync(outF);
      let o = 0;
      const take = (n, T) => { const a = new T(buf.buffer.slice(buf.byteOffset + o, buf.byteOffset + o + n * T.BYTES_PER_ELEMENT)); o += n * T.BYTES_PER_ELEMENT; return a; };
      recs.forEach((c, i) => {
        const st = take(2 * c.rows, Float64Array), yd = take(c.rows * c.d, Float64Array), y = take(c.rows * c.d, Float32Array);
        const d = S.diffCount(st, exp[i].st) + S.diffCount(yd, exp[i].yd) + S.diffCount(y, exp[i].y);
        if (c.kind === 1) b.rms += d; else b.ln += d;
        b.values += st.length + yd.length + y.length;
      });
      b.sizeOk = o === buf.length;
    } else b.err = PT.scrub(p.stderr || '').slice(-300);
    b.seconds = (Date.now() - t) / 1000;
    r.builds[v] = b;
    console.log('kernel', v, JSON.stringify(b));
  }
  r.pass = r.rmsRows >= 200000 && r.refDiff === 0 && r.sqrtDiff === 0 && cov.negZeroOutBiasOff > 0 && cov.zeroMs > 0 && cov.d1 > 0 &&
    KERNEL_BUILDS.every((v) => r.builds[v].exit === 0 && r.builds[v].sizeOk && r.builds[v].rms === 0 && r.builds[v].ln === 0 && r.builds[v].values > 0);
  return r;
}

// ------------------------------------------------------------------ models: C = JS and the addon on the RMS models of T2
function runAll(items, who, runner) { // runner: a JS script (run-js-seg.js or a mutant's copy); else the C build `who`
  const chunks = Array.from({ length: WORKERS }, () => []);
  items.forEach((it, i) => chunks[i % WORKERS].push(Object.assign({}, it, { out: it.model.replace(/\.json$/, `.${who}.seg`) })));
  return Promise.all(chunks.map((ch, w) => {
    const jf = path.join(TMP, `job-${who}-${w}.json`);
    fs.writeFileSync(jf, JSON.stringify({ items: ch }));
    const [c, a] = runner ? [process.execPath, [runner, jf]] : drvCmd(who, ['run', jf]);
    return new Promise((ok) => {
      const p = cp.spawn('nice', ['-n', '10', c, ...a], { stdio: ['ignore', 'ignore', 'pipe'] });
      let err = '';
      p.stderr.on('data', (d) => { err += d; });
      p.on('exit', (code) => ok({ code, err: err.slice(0, 300) }));
    });
  }));
}
function compareAll(items, a, b) { // segment files of `a` (reference) and `b`
  const tot = { models: 0, values: 0, diff: 0, traces: 0, traceDiff: 0, structure: 0, errors: 0, modelIdDiff: 0, negzero: 0 };
  for (const it of items) {
    tot.models++;
    try {
      const fa = it.model.replace(/\.json$/, `.${a}.seg`), fb = it.model.replace(/\.json$/, `.${b}.seg`);
      const ma = JSON.parse(fs.readFileSync(fa + '.json', 'utf8')), mb = JSON.parse(fs.readFileSync(fb + '.json', 'utf8'));
      if (ma.error || mb.error) { tot.errors++; continue; }
      if (ma.modelId !== mb.modelId) tot.modelIdDiff++;
      const c = S.compare(S.readSegs(fa), S.readSegs(fb));
      for (const k of ['values', 'diff', 'traces', 'traceDiff', 'structure', 'negzero']) tot[k] += c[k];
    } catch (e) { tot.errors++; }
  }
  return tot;
}
function addonPart(items) {
  const NN = require('../../infer/node');
  const st = { models: 0, values: 0, diff: 0, traces: 0, traceDiff: 0, infoDiff: 0, kv: 0, u: 0 };
  const cmp = (a, b) => { st.values += a.length; st.diff += S.diffCount(a, b); };
  const cmpT = (a, b) => { st.traces += a.length; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) st.traceDiff++; };
  for (const it of items) {
    const json = fs.readFileSync(it.model, 'utf8'), bin = fs.readFileSync(it.model.replace(/\.json$/, '.bin'));
    const J = NNX.load(json, bin, { trace: true }), N = NN.load(json, bin), NT = NN.load(json, bin, { trace: true });
    st.models++;
    const want = JSON.stringify({ kind: it.norm, bias: it.normBias });
    if (JSON.stringify(J.info.norm) !== want || JSON.stringify(N.info.norm) !== want || JSON.stringify(NT.info.norm) !== want) st.infoDiff++;
    const raw = fs.readFileSync(it.in), X = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
    let p = 0;
    for (let c = 0; c < it.contexts; c++) {
      const x = X.subarray(p, p + J.ctxDim);
      p += J.ctxDim;
      const cj = J.context(x), cn = N.context(x), ct = NT.context(x);
      if (cj.out) { cmp(cj.out, cn.out); cmp(cj.out, ct.out); }
      if (J.hasCand) {
        for (let l = 0; l < J.L; l++) { cmp(cj.K[l], cn.K[l]); cmp(cj.V[l], cn.V[l]); cmp(cj.K[l], ct.K[l]); cmp(cj.V[l], ct.V[l]); st.kv++; }
        if (cj.u) { cmp(cj.u, cn.u); cmp(cj.u, ct.u); st.u++; }
      }
      cmpT([cj.trace], [ct.trace]);
      const K = it.k[c] || 0;
      if (K && J.hasCand) {
        const yj = J.candBatch(cj, X, K, { offset: p }), tj = J.lastTraces.slice();
        cmp(yj, N.candBatch(cn, X, K, { offset: p }));
        cmp(yj, NT.candBatch(ct, X, K, { offset: p }));
        cmpT(tj, NT.lastTraces);
        for (let k = 0; k < K; k++) {
          const xk = X.subarray(p + k * J.candDim, p + (k + 1) * J.candDim);
          const y1 = J.cand(cj, xk);
          cmp(y1, N.cand(cn, xk));
          cmp(y1, NT.cand(ct, xk));
          cmpT([J.lastTrace], [NT.lastTrace]);
        }
        p += K * J.candDim;
      }
    }
  }
  st.pass = st.models > 0 && st.values > 0 && st.diff === 0 && st.traces > 0 && st.traceDiff === 0 && st.infoDiff === 0 && st.kv > 0 && st.u > 0;
  return st;
}
function threadsPart(items) {
  const r = [];
  for (const nb of [false, true]) {
    const it = items.find((x) => x.hasCand && x.normBias === nb && x.d > 1);
    if (!it) { r.push({ normBias: nb, error: 'no model' }); continue; }
    const m = NNX.loadFile(it.model), rr = new G.Rng(558593 + (nb ? 1 : 0)), K = 7, contexts = 3;
    const parts = [];
    for (let c = 0; c < contexts; c++) { parts.push(G.inputs(rr, m.ctxDim, 'gauss'), G.inputs(rr, K * m.candDim, 'wizard')); }
    const n = parts.reduce((a, x) => a + x.length, 0), X = new Float32Array(n);
    let o = 0;
    for (const x of parts) { X.set(x, o); o += x.length; }
    const f = path.join(TMP, `threads-${nb}.in.f32`);
    fs.writeFileSync(f, Buffer.from(X.buffer));
    const p = runDrv('neon', ['threads', it.model, f, '4', String(contexts), String(K)]);
    let o2 = null;
    try { o2 = JSON.parse(p.stdout.trim()); } catch (e) { o2 = { error: PT.scrub(p.stderr || '').slice(-200) }; }
    r.push(Object.assign({ normBias: nb, d: it.d }, o2));
  }
  return { runs: r, pass: r.length === 2 && r.every((x) => x.same === true && x.fails === 0 && x.threads === 4) };
}
async function partModels() {
  ensureBuilds(['neon'].concat(MODEL_BUILDS));
  const all = makeModels(path.join(TMP, 'm'), { qswiglu: true, qsilu: true, rmsnorm: true });
  const items = all.filter((x) => x.group === 'rmsnorm');
  const r = { models: items.length, biasOff: items.filter((x) => !x.normBias).length, biasOn: items.filter((x) => x.normBias).length, builds: {} };
  const jr = await runAll(items, 'js', path.join(__dirname, '../../infer/tests/lib/run-js-seg.js'));
  r.jsExit = jr.map((x) => x.code);
  for (const v of MODEL_BUILDS) {
    const rr = await runAll(items, v);
    const c = compareAll(items, 'js', v);
    c.exit = rr.map((x) => x.code);
    r.builds[v] = c;
    console.log('models', v, JSON.stringify(c));
  }
  r.addon = addonPart(items);
  console.log('models addon', JSON.stringify(r.addon));
  r.threads = threadsPart(items);
  r.pass = r.models >= 95 && r.biasOff >= 30 && r.biasOn >= 30 && r.jsExit.every((e) => e === 0) &&
    MODEL_BUILDS.every((v) => { const c = r.builds[v]; return c.exit.every((e) => e === 0) && c.values > 0 && c.diff === 0 && c.traceDiff === 0 && c.structure === 0 && c.errors === 0 && c.modelIdDiff === 0; }) &&
    ['trace', 'asan_trace'].every((v) => r.builds[v].traces > 0) && r.builds.trace.negzero > 0 && r.addon.pass && r.threads.pass;
  return { r, items };
}

// ------------------------------------------------------------------ t1rms: the RMS cases of T1 on three sides, error paths included
function partT1() {
  const src = path.join(__dirname, 'cases'), dir = path.join(TMP, 't1');
  fs.mkdirSync(dir, { recursive: true });
  fs.cpSync(src, dir, { recursive: true, force: true });
  const idx = JSON.parse(fs.readFileSync(path.join(src, 'index.json'), 'utf8'));
  const sel = idx.filter((c) => /^(v-rms|rs\d|n\d)/.test(c.id) || ['s053', 's226', 's408', 'v-kv'].includes(c.id));
  fs.writeFileSync(path.join(dir, 'index.json'), JSON.stringify(sel));
  const p = runDrv('neon', ['t1', dir]);
  const C = new Map(JSON.parse(p.stdout).map((x) => [x.id, x]));
  const js = new Map();
  for (const c of sel) {
    try {
      const m = NNX.loadFile(path.join(dir, c.file));
      js.set(c.id, { result: 'ok', dump: NNX.valueDump(m.config), modelId: m.info.modelId });
    } catch (e) { js.set(c.id, e instanceof NNX.NnxError ? { result: e.code, path: e.path } : { result: 'IO' }); }
  }
  const code = `
import json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "python"))
from nnx_tfm import io as IO, spec as S
out = {}
for c in json.load(open(os.path.join(sys.argv[2], "index.json"), encoding="utf-8")):
    try:
        cfg, _, info = IO.read_model(os.path.join(sys.argv[2], c["file"]))
        out[c["id"]] = {"result": "ok", "dump": S.value_dump(cfg), "modelId": info["modelId"]}
    except S.NnxError as e:
        out[c["id"]] = {"result": e.code, "path": e.path}
    except OSError:
        out[c["id"]] = {"result": "IO"}
print(json.dumps(out))
`;
  const pp = cp.spawnSync(PY, ['-B', '-c', code, path.join(ROOT, '..', 'train'), dir], { encoding: 'utf8', maxBuffer: 1 << 30, env: Object.assign({}, process.env, { PYTHONDONTWRITEBYTECODE: '1' }) });
  const py = pp.status === 0 ? JSON.parse(pp.stdout) : null;
  const r = { cases: sel.length, valid: 0, invalid: 0, mismatches: 0, pathsDiffer: 0, dumpsDiffer: 0, modelIdsDiffer: 0, bad: [], python: py ? 'ok' : PT.scrub(pp.stderr || '').slice(-300) };
  const mid = {};
  for (const c of sel) {
    const rc = C.get(c.id), rj = js.get(c.id), rp = py && py[c.id];
    const ok = rc && rp && rc.result === c.expect && rj.result === c.expect && rp.result === c.expect;
    if (!ok) { r.mismatches++; r.bad.push({ id: c.id, expect: c.expect, c: rc && rc.result, js: rj.result, py: rp && rp.result }); continue; }
    if (c.expect === 'ok') {
      r.valid++;
      const dc = NNX.valueDump(JSON.parse(rc.canon));
      if (dc !== rj.dump || dc !== rp.dump) r.dumpsDiffer++;
      if (rc.modelId !== rj.modelId || rc.modelId !== rp.modelId) r.modelIdsDiffer++;
      mid[c.what] = rc.modelId; mid['#' + c.id] = rc.modelId;
    } else {
      r.invalid++;
      if (rc.path !== rj.path || rc.path !== rp.path) { r.pathsDiffer++; r.bad.push({ id: c.id, cPath: rc.path, jsPath: rj.path, pyPath: rp.path }); }
    }
  }
  r.idLayernormBiasTrueIsVkv = !!mid['#v-kv'] && mid['layernorm with bias true written out (the default; canonical without bias)'] === mid['#v-kv'];
  r.idRmsBiasFalseIsVrms = !!mid['#v-rms'] && mid['rmsnorm with bias false written out (the default)'] === mid['#v-rms'];
  r.idRmsDiffersFromKv = !!mid['#v-rms'] && mid['#v-rms'] !== mid['#v-kv'];
  r.bad = r.bad.slice(0, 20);
  r.pass = py !== null && r.cases >= 380 && r.mismatches === 0 && r.pathsDiffer === 0 && r.dumpsDiffer === 0 && r.modelIdsDiffer === 0 && r.valid >= 10 &&
    r.idLayernormBiasTrueIsVkv && r.idRmsBiasFalseIsVrms && r.idRmsDiffersFromKv;
  return r;
}

// ------------------------------------------------------------------ mutants: JS (patched copies) and the C breaks
const SUMLOOP = 'for (let i = 0; i < d; i++) { const xi = x[xo + i]; s += xi * xi; }';
const PLINE = 'const p = x[xo + i] * r * g[i];';
const VLINE = 'const val = b !== null ? p + b[i] : p;';
const RLINE = 'const r = 1 / crsqrt(ms + eps);';
const MUTANTS = [
  ['J1', 'sum of squares in reverse order', [[SUMLOOP, 'for (let i = d - 1; i >= 0; i--) { const xi = x[xo + i]; s += xi * xi; }']]],
  ['J2', 'ms = s * (1 / d)', [['const ms = s / d;', 'const ms = s * (1 / d);']]],
  ['J3', 'r = 1 / (sqrt(ms) + eps)', [[RLINE, 'const r = 1 / (crsqrt(ms) + eps);']]],
  ['J4', 'r = 1 / exp(0.5 log(ms + eps))', [[RLINE, 'const r = 1 / Math.exp(0.5 * Math.log(ms + eps));']]],
  ['J5', 'r = sqrt(1 / (ms + eps))', [[RLINE, 'const r = crsqrt(1 / (ms + eps));']]],
  ['J6', 'x * (r * w)', [[PLINE, 'const p = x[xo + i] * (r * g[i]);']]],
  ['J7', 'bias off: p + 0', [[VLINE, 'const val = b !== null ? p + b[i] : p + 0;']]],
  ['J8', 'the mean subtracted (RMS computed as LayerNorm)', [['let s = 0;\n    ' + SUMLOOP, 'let mu = 0;\n    for (let i = 0; i < d; i++) mu += x[xo + i];\n    mu /= d;\n    let s = 0;\n    for (let i = 0; i < d; i++) { const xi = x[xo + i] - mu; s += xi * xi; }'],
    [PLINE, 'const p = (x[xo + i] - mu) * r * g[i];']]],
  ['J9', 'bias on but not added', [[VLINE, 'const val = p;']]],
  ['J10', 'normFn = layerNorm for every model (the dispatch broken)', [["this.normFn = this.normKind === 'rmsnorm' ? rmsNorm : layerNorm;", 'this.normFn = layerNorm;']]],
  ['J11', '(x * w) * r', [[PLINE, 'const p = x[xo + i] * g[i] * r;']]],
  ['J12', 'x * r rounded to float32 first', [[PLINE, 'const p = Math.fround(x[xo + i] * r) * g[i];']]],
  ['J13', 'the sum of squares in float32', [[SUMLOOP, 'for (let i = 0; i < d; i++) { const xi = x[xo + i]; s = Math.fround(s + Math.fround(xi * xi)); }']]],
];
const NULL_MUTANT = ['J0', 'identity patch (null control: must not be caught)', [[PLINE, PLINE]]]; // FIX1 (V3-1)
const FAIL_MAY_CATCH = new Set(['J10']); // design 7.7: "must throw or differ"
function jsCopy(text, dir) { // a copy of infer/js/tfm.js with absolute requires (as infer/tests/t12_mlp.js), and run-js-seg.js loading it
  const abs = (p) => JSON.stringify(path.join(ROOT, p));
  const t = text.replace("require('../../exp/js/crexp.js')", `require(${abs('../infer/exp/js/crexp.js')})`).replace("require('../../rsilu/js/rsilu.js')", `require(${abs('rsilu/js/rsilu.js')})`)
    .replace("require('../../rsilu/js/qsilu.js')", `require(${abs('rsilu/js/qsilu.js')})`).replace("require('./sha256.js')", `require(${abs('../infer/js/sha256.js')})`)
    .replace("require('../exp/js/crexp.js')", `require(${abs('../infer/exp/js/crexp.js')})`).replace("require('../../common/rsilu/js/rsilu.js')", `require(${abs('rsilu/js/rsilu.js')})`)
    .replace("require('../../common/rsilu/js/qsilu.js')", `require(${abs('rsilu/js/qsilu.js')})`)
    .replace("require('../../common/rtanh/js/rtanh.js')", `require(${abs('rtanh/js/rtanh.js')})`); // 1.6.0
  if ((t.match(/require\("\//g) || []).length !== 5) throw new Error('jsCopy: requires not rewritten');
  fs.mkdirSync(dir, { recursive: true });
  const f = path.join(dir, 'tfm.js');
  fs.writeFileSync(f, t);
  // the runner loads the copy without its self-test (the golden RMS cases would refuse most mutants at load): a mutant is caught
  // by the models' outputs and traces; its selfTest() result is reported apart
  const rs = fs.readFileSync(path.join(__dirname, '../../infer/tests/lib/run-js-seg.js'), 'utf8');
  const LOADOPT = "{ trace: tr ? (listMode ? 'list' : true) : false }";
  if (rs.split("require('../../js/tfm.js')").length !== 2 || rs.split(LOADOPT).length !== 2) throw new Error('jsCopy: run-js-seg.js anchors not found once');
  const rf = path.join(dir, 'run-js-seg.js');
  fs.writeFileSync(rf, rs.replace("require('../../js/tfm.js')", `require(${JSON.stringify(f)})`).replace(LOADOPT, "{ trace: tr ? (listMode ? 'list' : true) : false, _noSelfTest: true }"));
  return { lib: f, runner: rf };
}
async function partMutants(items) {
  const r = { js: {}, c: {} };
  const src = fs.readFileSync(path.join(ROOT, '../infer/js/tfm.js'), 'utf8');
  for (const [name, what, reps] of [NULL_MUTANT].concat(MUTANTS)) {
    const m = { what };
    try {
      let t = src;
      for (const [a, b] of reps) {
        const n = t.split(a).length - 1;
        if (n !== 1) throw new Error(`the patch applies ${n} times`);
        t = t.replace(a, () => b);
      }
      const { lib, runner } = jsCopy(t, path.join(TMP, 'mut', name));
      try { m.selfTest = require(lib).selfTest(); } catch (e) { m.selfTest = 'threw: ' + PT.scrub(String(e.message)).slice(0, 80); }
      const rr = await runAll(items, name, runner);
      const c = compareAll(items, 'trace', name);
      Object.assign(m, { exit: rr.map((x) => x.code), diff: c.diff, traceDiff: c.traceDiff, structure: c.structure, errors: c.errors });
      const clean = m.exit.every((e) => e === 0) && c.errors === 0;
      m.caught = FAIL_MAY_CATCH.has(name) ? c.diff + c.traceDiff + c.structure + c.errors > 0 : clean && c.diff + c.traceDiff > 0;
      if (name === NULL_MUTANT[0]) m.nullOk = clean && c.diff === 0 && c.traceDiff === 0 && c.structure === 0 && m.selfTest === 0 && m.exit.length > 0;
    } catch (e) { m.error = PT.scrub(String(e.message)).slice(0, 200); m.caught = false; }
    r.js[name] = m;
    console.log('mutant', name, JSON.stringify(m));
  }
  ensureBuilds(BREAKS);
  const enumLine = fs.readFileSync(path.join(ROOT, '../infer/c/nnx_probe.h'), 'utf8').split('\n').find((l) => l.startsWith('enum { NNX_PG_'));
  const bit = enumLine.slice(enumLine.indexOf('{') + 1, enumLine.indexOf('}')).split(',').map((s) => s.trim().replace(/ = 0$/, '')).indexOf('NNX_PG_RMS');
  r.rmsBit = bit;
  for (const v of BREAKS) {
    const o = JSON.parse(runDrv(v, ['selftest']).stdout);
    r.c[v] = { selftest: o.selftest, kprobeGroups: o.kprobeGroups, rmsGroup: bit >= 0 && !!(o.kprobeGroups & (1 << bit)) };
  }
  r.nullControlOk = r.js[NULL_MUTANT[0]].nullOk === true && r.js[NULL_MUTANT[0]].caught === false;
  r.pass = MUTANTS.every(([n]) => r.js[n].caught) && r.nullControlOk && bit > 0 && BREAKS.every((v) => r.c[v].selftest !== 0 && r.c[v].rmsGroup);
  return r;
}

(async function main() {
  const t0 = Date.now();
  fs.mkdirSync(TMP, { recursive: true });
  const res = { version: NNX.VERSION, ref: REF, rosetta: ROSETTA };
  const stack = (e) => PT.scrub(String(e && e.stack || e)).slice(0, 600); // scrubbed before the cut, as above
  const step = (name, fn) => { try { res[name] = fn(); } catch (e) { res[name] = { pass: false, error: stack(e) }; } console.log(name, JSON.stringify({ pass: res[name].pass })); };
  step('a2', partA2);
  step('schema', partSchema);
  step('kernel', partKernel);
  let items = null;
  try { const o = await partModels(); res.models = o.r; items = o.items; } catch (e) { res.models = { pass: false, error: stack(e) }; }
  console.log('models', JSON.stringify({ pass: res.models.pass }));
  step('t1rms', partT1);
  if (items) {
    try { res.mutants = await partMutants(items); } catch (e) { res.mutants = { pass: false, error: stack(e) }; }
  } else res.mutants = { pass: false, error: 'no models' };
  console.log('mutants', JSON.stringify({ pass: res.mutants.pass }));
  res.seconds = Math.round((Date.now() - t0) / 1000);
  res.pass = ['a2', 'schema', 'kernel', 'models', 't1rms', 'mutants'].every((k) => res[k] && res[k].pass === true);
  PT.writeJson(path.join(__dirname, 'out', 't18_rmsnorm.json'), res);
  console.log(JSON.stringify({ pass: res.pass, seconds: res.seconds }));
  process.exitCode = res.pass ? 0 : 1;
})().catch((e) => { console.error(e); process.exitCode = 1; });
