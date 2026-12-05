// T13 (DESIGN.md §8): the dh = 8 two-row attention kernel of the C forward passes (1.3.0: runs/native-fwd's attn2_dh8 brought
// into c/nnx_fwd.c as scores2_dh8 / att_exp2 / att_out2_dh8, used by att_head for row pairs of the context tokens and of every
// candidate chunk when the head dim is 8, NEON builds), bit for bit.
//   a. kernel: one attention head through the code of the forward passes (`nnx_test attn` -> nnx__attn_test -> att_head) on random
//      records: head dims 8 (most) and 1, 2, 3, 4, 5, 7, 9, 12, 16, 24, 32; 1..40 keys (odd and even, 22 = N-C1F); 1..17 query
//      rows (odd tails); with and without the candidate's own key / value; values Gaussian, 0/1-like with -0, wide, and mixes of
//      +-0, NaN, +-Inf, +-FLT_MAX, float32 subnormals, 1e30 (scores of +-Inf, NaN; maxima of -Inf; p = NaN or 0; outputs NaN /
//      Inf / -0 / subnormal), scales 1/sqrt(dh) and others; 64 more records of +-0 queries whose score products are all -0. Each record row by row (mode 0) and with the forward passes' choice
//      (mode 1: row pairs through the two-row kernel when dh = 8 in NEON builds): scores, p, M, z, outputs before rounding and
//      the float outputs = a strict JS reference (the loops of js/tfm.js, crexp) and mode 0 = mode 1 bit for bit (NaN payloads
//      too), on every build variant of T2 (NEON / portable, -O0 / -O2 / -O3, contraction off / on / fast, trace builds, the
//      forbidden options that compile), the ASan + UBSan builds and, under Rosetta 2, the x86_64 builds.
//   b. models: C = JS in the T2 way (tests/c/nnx_test.c `run`, tests/lib/run-js-seg.js; trace on) on random transformers with
//      head dim 8 (heads 1..8; all FFN kinds; 1..4 layers; context sizes 1..40, odd and even; candidates 1, 2, 3, 5, 7, 8, 9, 16, 17
//      per context in one batch and singly) and other head dims (1, 3, 4, 7, 9, 16), the N-C1F size (8 heads of 8, 22 context
//      tokens; relu, swiglu, rswiglu, qswiglu; 2 and 3 layers) and stress models (big / -0 / zero weights; +-0, subnormal, huge
//      inputs -> Inf / NaN inside): outputs, K / V, u, single and batch candidates, traces: every build of a.
//   c. Wizard nets (common/tmp/t4/nets, made by T4): every converted transformer with head dim 8, 0/1-like inputs: C (neon, port, trace,
//      asan) = JS; break14 must change their traces (the two-row kernel really runs on the Wizard nets). Skipped (reported) without
//      WIZARD_ROOT; with it T4's cache is required.
//   d. Node addon (build/nnx_tfm.node, nnx_tfm_trace.node): context, single and batch candidates = JS, traces = JS (dh 8 and other).
//   e. negative controls (NNX_TEST_BREAK, trace builds): 14 = the two-row scores summed in reverse e order, 15 = the two-row output
//      adds the candidate's own term first. Each must change a (mode 1 only; mode 0 stays = reference), the traces of b and the
//      kernel probes of nnx_selftest() (groups SCORE / ATTOUT); every other build's nnx_selftest() is 0.
// Usage: node tests/t13_attn.js [--workers 6] [--skip-build] [--keep]  -> ../common/tests/out/t13_attn.json
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const NNX = require('../js/tfm.js');
const G = require('../../common/tools/gen-random.js');
const S = require('./lib/seg.js');
const { nc1f } = require('./lib/t2-models.js');
const crexp = require('../exp/js/crexp.js').crexp;
const PT = require('../../common/tests/lib/portable.js');

const ROOT = path.resolve(__dirname, '..');
const TMP = path.join(ROOT, 'tmp', 't13');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const WORKERS = Number(arg('--workers', 6));
const KEEP = args.includes('--keep');
const f32 = Math.fround;
const ROSETTA = process.platform === 'darwin' && process.arch === 'arm64' && cp.spawnSync('arch', ['-x86_64', '/usr/bin/true']).status === 0;
const VARIANTS = ['neon', 'port', 'neon_O0', 'port_O0', 'neon_O2_generic', 'contract_on', 'contract_fast', 'port_contract_fast', 'trace', 'trace_port', 'trace_O0',
  'unsafe_assoc', 'unsafe_recip', 'unsafe_afn_nsz', 'unsafe_port_assoc', 'trace_unsafe_assoc', 'trace_unsafe_recip', 'asan', 'asan_trace', 'asan_port'];
const X86 = ROSETTA ? ['x86_64', 'x86_64_trace', 'x86_64_fma_fast', 'x86_64_O0', 'x86_64_fpfast', 'x86_64_fpfast_trace'] : [];
const BREAKS = ['break14', 'break15'];
const ALL = VARIANTS.concat(X86);
const isX86 = (v) => v.startsWith('x86_64');
const drv = (v, a) => (isX86(v) ? ['arch', ['-x86_64', path.join(ROOT, 'tests/build', v, 'nnx_test'), ...a]] : [path.join(ROOT, 'tests/build', v, 'nnx_test'), a]);
const neonBuild = (v) => !isX86(v) && !/port/.test(v); // builds with the two-row kernel (arm64, NEON)
const placeholder = { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] };

// ------------------------------------------------------------------ a. kernel records
const FMAX = 3.4028234663852886e38;
const SPEC = [0, -0, NaN, Infinity, -Infinity, FMAX, -FMAX, 2 ** -149, -(2 ** -149), 1e-40, -1e-40, 1e30, -1e30, 1, -1, 2 ** -24];
function val(r, kind) {
  switch (kind) {
    case 'gauss': return f32(r.gauss());
    case 'wide': return f32(r.gauss() * r.pick([1, 8, 60, 1e3]));
    case 'special': return r.chance(0.2) ? r.pick(SPEC) : f32(r.gauss() * r.pick([1, 4, 30]));
    case 'nan': return r.chance(0.5) ? r.pick(SPEC) : f32(r.gauss());
    default: { const u = r.u(); return u < 0.55 ? 0 : u < 0.8 ? 1 : u < 0.83 ? -0 : f32(r.gauss()); }
  }
}
const KDH = [8, 8, 8, 8, 8, 8, 1, 2, 3, 4, 5, 7, 9, 12, 16, 24, 32];
const KR = [1, 2, 3, 4, 5, 7, 8, 9, 16, 17];
const KKIND = ['gauss', 'gauss', 'wizard', 'wide', 'special', 'nan'];
function makeRecords(n) {
  const r = new G.Rng(20261113);
  const recs = [];
  for (let i = 0; i < n; i++) {
    const dh = r.pick(KDH), nk = r.chance(0.2) ? 22 : r.int(1, 40), R = r.pick(KR), self = r.chance(0.5) ? 1 : 0;
    const scale = r.chance(0.8) ? 1 / NNX.crsqrt(dh) : r.pick([1, 0.125, 3.5, 1e-3, 1e3]);
    // value kinds per array: q, own k / v, K, V (rows of NaNs next to normal rows come from 'nan' / 'special')
    const kq = r.pick(KKIND), kk = r.pick(KKIND), kv = r.pick(KKIND);
    const Q = new Float32Array(R * 3 * dh), K = new Float32Array(nk * dh), V = new Float32Array(nk * dh);
    for (let t = 0; t < R; t++) {
      const rowKind = r.chance(0.1) ? 'nan' : kq; // some rows of their own kind (one row of a pair odd, the other normal)
      for (let e = 0; e < dh; e++) { Q[t * 3 * dh + e] = val(r, rowKind); Q[t * 3 * dh + dh + e] = val(r, kk); Q[t * 3 * dh + 2 * dh + e] = val(r, kv); }
    }
    for (let k = 0; k < nk * dh; k++) { K[k] = val(r, kk); V[k] = val(r, kv); }
    recs.push({ dh, n: nk, R, self, scale, Q, K, V });
  }
  return recs;
}
// +-0 records (critic F1): q rows of +0 against negative keys (or -0 against positive ones), the own key too, so that every
// product of a score is -0 and the score is +0 + -0 + ... = +0 (a compiler folding the +0 start under -fno-signed-zeros gives -0;
// T2's unsafe_assoc / afn_nsz builds must still match). Some V columns all -0 (outputs +0, not -0). Own seed: the random records
// above stay as they were.
function makeZeroRecords(n) {
  const r = new G.Rng(20261117);
  const recs = [];
  for (let i = 0; i < n; i++) {
    const dh = i % 8 === 7 ? r.pick([1, 3, 4, 9, 16]) : 8, nk = r.chance(0.2) ? 22 : r.int(1, 40), R = r.pick(KR), self = i % 2;
    const scale = r.chance(0.7) ? 1 / NNX.crsqrt(dh) : r.pick([1, 0.125, 3.5]);
    const sg = r.chance(0.5) ? 1 : -1; // q = +0 with keys < 0, or q = -0 with keys > 0
    const mag = () => f32(Math.abs(r.gauss()) + 2 ** -10) * -sg;
    const Q = new Float32Array(R * 3 * dh), K = new Float32Array(nk * dh), V = new Float32Array(nk * dh);
    const vzero = Array.from({ length: dh }, () => r.chance(0.3));
    for (let t = 0; t < R; t++) {
      const zrow = !r.chance(0.15); // a few ordinary rows next to the +-0 rows
      for (let e = 0; e < dh; e++) {
        Q[t * 3 * dh + e] = zrow ? (sg > 0 ? 0 : -0) : f32(r.gauss());
        Q[t * 3 * dh + dh + e] = mag();
        Q[t * 3 * dh + 2 * dh + e] = vzero[e] ? -0 : f32(r.gauss());
      }
    }
    for (let k = 0; k < nk * dh; k++) { K[k] = mag(); V[k] = vzero[k % dh] ? -0 : f32(r.gauss()); }
    recs.push({ dh, n: nk, R, self, scale, Q, K, V });
  }
  return recs;
}
function encodeRecords(recs) {
  const parts = [];
  for (const c of recs) {
    const h = Buffer.alloc(24);
    h.writeInt32LE(c.dh, 0); h.writeInt32LE(c.n, 4); h.writeInt32LE(c.R, 8); h.writeInt32LE(c.self, 12); h.writeDoubleLE(c.scale, 16);
    parts.push(h, Buffer.from(c.Q.buffer), Buffer.from(c.K.buffer), Buffer.from(c.V.buffer));
  }
  return Buffer.concat(parts);
}
// strict reference of one head (the loops of js/tfm.js): per row dbg (2 n + 4 + dh doubles, the layout of nnx__attn_test) and out
function refRecord(c) {
  const { dh, n, R, self, scale, Q, K, V } = c, dbs = 2 * n + 4 + dh, T = self ? n + 1 : n;
  const dbg = new Float64Array(R * dbs), out = new Float32Array(R * dh);
  for (let t = 0; t < R; t++) {
    const q = Q.subarray(t * 3 * dh, t * 3 * dh + dh), ks = Q.subarray(t * 3 * dh + dh, t * 3 * dh + 2 * dh), vs = Q.subarray(t * 3 * dh + 2 * dh, t * 3 * dh + 3 * dh);
    const att = new Float64Array(T), D = dbg.subarray(t * dbs, (t + 1) * dbs);
    for (let j = 0; j < T; j++) {
      const kr = j < n ? K.subarray(j * dh, (j + 1) * dh) : ks;
      let s = 0;
      for (let e = 0; e < dh; e++) s += q[e] * kr[e];
      s *= scale;
      att[j] = s;
      D[j] = s;
    }
    let M = -Infinity;
    for (let j = 0; j < T; j++) if (att[j] > M) M = att[j];
    let z = 0;
    for (let j = 0; j < T; j++) { const p = crexp(att[j] - M); att[j] = p; z += p; D[n + 1 + j] = p; }
    D[2 * n + 2] = M;
    D[2 * n + 3] = z;
    for (let e = 0; e < dh; e++) {
      let A = 0;
      for (let j = 0; j < n; j++) A += att[j] * V[j * dh + e];
      if (self) A += att[n] * vs[e];
      const v = A / z;
      D[2 * n + 4 + e] = v;
      out[t * dh + e] = v;
    }
  }
  return { dbg, out };
}
// C output of all records: per record mode 0 then mode 1, each dbg + out
function readAttn(file, recs) {
  const b = fs.readFileSync(file);
  const res = [];
  let p = 0;
  for (const c of recs) {
    const dbs = 2 * c.n + 4 + c.dh, nd = c.R * dbs, no = c.R * c.dh, m = [];
    for (let mode = 0; mode < 2; mode++) {
      const dbg = new Float64Array(b.buffer.slice(b.byteOffset + p, b.byteOffset + p + nd * 8)); p += nd * 8;
      const out = new Float32Array(b.buffer.slice(b.byteOffset + p, b.byteOffset + p + no * 4)); p += no * 4;
      m.push({ dbg, out });
    }
    res.push(m);
  }
  if (p !== b.length) throw new Error(`${file}: ${b.length - p} trailing bytes`);
  return res;
}
const strictDiff = (a, b) => { const x = Buffer.from(a.buffer, a.byteOffset, a.byteLength), y = Buffer.from(b.buffer, b.byteOffset, b.byteLength); let d = 0; const w = a.BYTES_PER_ELEMENT; for (let i = 0; i < x.length; i += w) if (x.compare(y, i, i + w, i, i + w) !== 0) d++; return d; };

function partA(recs, refs, builds) {
  const inF = path.join(TMP, 'attn.in');
  fs.writeFileSync(inF, encodeRecords(recs));
  const res = {};
  for (const v of builds) {
    const outF = path.join(TMP, `attn.${v}.out`);
    const [cmd, a] = drv(v, ['attn', inF, outF]);
    const p = cp.spawnSync('nice', ['-n', '10', cmd, ...a], { encoding: 'utf8', maxBuffer: 1 << 26 });
    const st = { exit: p.status, err: PT.scrub(p.stderr || '').slice(0, 300), values: 0, mode0VsRef: 0, mode1VsRef: 0, mode0VsMode1Strict: 0, recordsDiff1: 0, dh8Diff1: 0, selfDiff1: 0, otherDiff1: 0 };
    if (p.status === 0) {
      const C = readAttn(outF, recs);
      recs.forEach((c, i) => {
        const R0 = refs[i], [m0, m1] = C[i];
        st.values += R0.dbg.length + R0.out.length;
        const d0 = S.diffCount(R0.dbg, m0.dbg) + S.diffCount(R0.out, m0.out), d1 = S.diffCount(R0.dbg, m1.dbg) + S.diffCount(R0.out, m1.out);
        st.mode0VsRef += d0;
        st.mode1VsRef += d1;
        st.mode0VsMode1Strict += strictDiff(m0.dbg, m1.dbg) + strictDiff(m0.out, m1.out);
        if (d1) { st.recordsDiff1++; if (c.dh === 8) st.dh8Diff1++; else st.otherDiff1++; if (c.self) st.selfDiff1++; }
      });
    }
    fs.rmSync(outF, { force: true });
    res[v] = st;
    console.log('a', v, JSON.stringify(st));
  }
  return res;
}
function coverageA(recs, refs) {
  const cv = { records: recs.length, rows: 0, dh8Rows: 0, dh8Pairs: 0, dh8Tails: 0, withSelf: 0, nanOut: 0, infOut: 0, negZeroOut: 0, subnormalOut: 0, nanScores: 0, infScores: 0, mNegInf: 0, zZero: 0, headDims: [...new Set(recs.map((c) => c.dh))].sort((a, b) => a - b) };
  recs.forEach((c, i) => {
    cv.rows += c.R;
    if (c.dh === 8) { cv.dh8Rows += c.R; cv.dh8Pairs += c.R >> 1; cv.dh8Tails += c.R & 1; }
    if (c.self) cv.withSelf++;
    const { dbg, out } = refs[i], dbs = 2 * c.n + 4 + c.dh;
    for (const v of out) { if (v !== v) cv.nanOut++; else if (!isFinite(v)) cv.infOut++; else if (v === 0 && 1 / v < 0) cv.negZeroOut++; else if (v !== 0 && Math.abs(v) < 2 ** -126) cv.subnormalOut++; }
    for (let t = 0; t < c.R; t++) {
      for (let j = 0; j <= c.n; j++) { const s = dbg[t * dbs + j]; if (s !== s) cv.nanScores++; else if (!isFinite(s)) cv.infScores++; }
      if (dbg[t * dbs + 2 * c.n + 2] === -Infinity) cv.mNegInf++;
      if (dbg[t * dbs + 2 * c.n + 3] === 0) cv.zZero++;
    }
  });
  return cv;
}

// ------------------------------------------------------------------ b. models
const KS = [1, 2, 3, 5, 7, 8, 9, 16, 17];
function makeModels(dir) {
  fs.mkdirSync(path.join(dir, 'm'), { recursive: true });
  const r = new G.Rng(20261114), rs = new G.Rng(20261115);
  const specs = [];
  for (let i = 0; i < 150; i++) {
    const c = G.genTfm(rs, 6000 + i, { ffnKinds: G.FFN_KINDS });
    const dh = i % 5 === 4 ? rs.pick([1, 3, 4, 7, 9, 16]) : 8;
    specs.push({ cfg: Object.assign({}, c, { attention: Object.assign({}, c.attention, { headDim: dh }) }), group: dh === 8 ? 'dh8' : 'other' });
  }
  for (const kind of G.FFN_KINDS) for (const L of [2, 3]) specs.push({ cfg: nc1f(kind, kind === 'relu' ? 128 : 85, L), group: 'nc1f' });
  const WST = ['big', 'negzero', 'zero', 'negzero', 'big', null];
  const IST = ['zero', 'subnormal', 'huge', 'wizard', 'zero', 'huge'];
  for (let i = 0; i < 24; i++) {
    const c = G.genTfm(rs, 7000 + i, { ffnKinds: G.FFN_KINDS });
    specs.push({ cfg: Object.assign({}, c, { attention: Object.assign({}, c.attention, { headDim: 8 }) }), group: 'stress', wstress: WST[i % WST.length], istress: IST[(i + Math.floor(i / 6)) % IST.length] });
  }
  const items = [];
  specs.forEach((s, i) => {
    const cfg = Object.assign({}, s.cfg, { name: 't13m' + i });
    const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
    const W = G.weights(r, lay, { stress: s.wstress || undefined });
    const b = NNX.buildModel(cfg, W, { file: `m${i}.bin` });
    const base = path.join(dir, 'm', `m${i}`);
    fs.writeFileSync(base + '.json', b.json);
    fs.writeFileSync(base + '.bin', b.bin);
    const m = NNX.load(b.json, b.bin);
    const contexts = s.group === 'stress' ? 8 : 12;
    const xs = [], ks = [];
    for (let q = 0; q < contexts; q++) {
      const kind = s.istress ? (q % 3 === 2 ? 'wizard' : s.istress) : q % 2 ? 'gauss' : 'wizard';
      xs.push(G.inputs(r, m.ctxDim, kind));
      const K = m.hasCand ? KS[(i + q) % KS.length] : 0;
      ks.push(K);
      if (K) xs.push(G.inputs(r, K * m.candDim, kind));
    }
    writeInputs(base + '.in.f32', xs);
    items.push({ id: 'm' + i, model: base + '.json', in: base + '.in.f32', contexts, k: ks, single: 1, group: s.group, d: m.d, C: m.C, L: m.L, H: m.H, dh: m.dh, ffn: m.config.ffn.kind, hasCand: m.hasCand, pooled: m.pooled });
  });
  return items;
}
function writeInputs(file, xs) {
  let tot = 0;
  for (const x of xs) tot += x.length;
  const X = new Float32Array(tot);
  let p = 0;
  for (const x of xs) { X.set(x, p); p += x.length; }
  fs.writeFileSync(file, Buffer.from(X.buffer));
}
const segOf = (it, who) => path.join(TMP, 'seg', `${it.id}.${who}.seg`);
function runAll(items, who) {
  fs.mkdirSync(path.join(TMP, 'seg'), { recursive: true });
  const chunks = [];
  for (let w = 0; w < WORKERS; w++) chunks.push([]);
  items.forEach((it, i) => chunks[i % WORKERS].push(Object.assign({}, it, { out: segOf(it, who) })));
  return Promise.all(chunks.map((ch, w) => {
    const jf = path.join(TMP, `job-${who}-${w}.json`);
    fs.writeFileSync(jf, JSON.stringify({ items: ch }));
    const [cmd, a] = who === 'js' ? [process.execPath, [path.join(__dirname, 'lib/run-js-seg.js'), jf]] : drv(who, ['run', jf]);
    return new Promise((ok) => {
      const p = cp.spawn('nice', ['-n', '10', cmd, ...a], { stdio: ['ignore', 'ignore', 'pipe'] });
      let err = '';
      p.stderr.on('data', (d) => { err += d; });
      p.on('exit', (code) => ok({ code, err: PT.scrub(err).slice(0, 400) }));
    });
  }));
}
function compareAll(items, who) {
  const tot = { models: 0, segs: 0, values: 0, diff: 0, traces: 0, traceDiff: 0, structure: 0, errors: 0, modelIdDiff: 0, nan: 0, negzero: 0, dh8TraceDiff: 0, otherTraceDiff: 0 };
  const bad = [];
  items.forEach((it) => {
    const a = segOf(it, 'js'), b = segOf(it, who);
    let ma, mb;
    try { ma = JSON.parse(fs.readFileSync(a + '.json', 'utf8')); mb = JSON.parse(fs.readFileSync(b + '.json', 'utf8')); } catch (e) { tot.errors++; bad.push({ id: it.id, error: 'missing output' }); return; }
    tot.models++;
    if (ma.error || mb.error) { tot.errors++; bad.push({ id: it.id, js: ma.error, c: mb.error }); return; }
    if (ma.modelId !== mb.modelId) tot.modelIdDiff++;
    const r = S.compare(S.readSegs(a), S.readSegs(b));
    for (const k of ['segs', 'values', 'diff', 'traces', 'traceDiff', 'structure', 'nan', 'negzero']) tot[k] += r[k];
    if (it.dh === 8) tot.dh8TraceDiff += r.traceDiff; else tot.otherTraceDiff += r.traceDiff;
    if (r.diff || r.traceDiff || r.structure) bad.push({ id: it.id, group: it.group, dh: it.dh, diff: r.diff, traceDiff: r.traceDiff, structure: r.structure, first: r.firstDiff });
  });
  tot.bad = bad.slice(0, 12);
  return tot;
}
const rmSegs = (items, who) => { for (const it of items) { const f = segOf(it, who); fs.rmSync(f, { force: true }); fs.rmSync(f + '.json', { force: true }); } };
const clean = (c) => c.diff === 0 && c.traceDiff === 0 && c.structure === 0 && c.errors === 0 && c.modelIdDiff === 0 && c.values > 0 && c.exit.every((e) => e === 0);

// ------------------------------------------------------------------ c. Wizard nets with head dim 8
function wizardItems(dir) {
  const NETS = PT.t4Nets(); // null without WIZARD_ROOT; with it a missing cache is an error (run T4 first)
  if (!NETS) return null;
  fs.mkdirSync(path.join(dir, 'w'), { recursive: true });
  const r = new G.Rng(20261116);
  const items = [];
  for (const f of fs.readdirSync(NETS).filter((x) => x.endsWith('.json')).sort()) {
    let m;
    try { m = NNX.loadFile(path.join(NETS, f)); } catch (e) { continue; }
    if (m.kind !== 'tfm' || m.dh !== 8) continue;
    const contexts = 4, xs = [], ks = [];
    for (let q = 0; q < contexts; q++) {
      xs.push(G.inputs(r, m.ctxDim, 'wizard'));
      const K = m.hasCand ? KS[(items.length + q) % KS.length] : 0;
      ks.push(K);
      if (K) xs.push(G.inputs(r, K * m.candDim, 'wizard'));
    }
    const id = 'w' + items.length;
    writeInputs(path.join(dir, 'w', id + '.in.f32'), xs);
    items.push({ id, net: f, model: path.join(NETS, f), in: path.join(dir, 'w', id + '.in.f32'), contexts, k: ks, single: 1, dh: 8, C: m.C, H: m.H, hasCand: m.hasCand });
  }
  return items;
}

// ------------------------------------------------------------------ d. Node addon
function partD(items) {
  const NN = require('../node');
  const st = { models: 0, values: 0, diff: 0, traces: 0, traceDiff: 0, dh8: 0, addon: NN.info, traceAddon: null };
  for (const it of items) {
    const json = fs.readFileSync(it.model, 'utf8'), bin = fs.readFileSync(it.model.replace(/\.json$/, '.bin'));
    const J = NNX.load(json, bin, { trace: true }), N = NN.load(json, bin), NT = NN.load(json, bin, { trace: true });
    st.traceAddon = NN.traceInfo ? NN.traceInfo().file : null;
    st.models++;
    if (it.dh === 8) st.dh8++;
    const raw = fs.readFileSync(it.in), X = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
    const cmp = (a, b) => { st.values += a.length; st.diff += S.diffCount(a, b); };
    const cmpT = (a, b) => { st.traces += a.length; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) st.traceDiff++; };
    let p = 0;
    for (let c = 0; c < it.contexts; c++) {
      const x = X.subarray(p, p + J.ctxDim);
      p += J.ctxDim;
      const cj = J.context(x), cn = N.context(x), ct = NT.context(x);
      if (cj.out) { cmp(cj.out, cn.out); cmp(cj.out, ct.out); }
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
  return st;
}

(async function main() {
  const t0 = Date.now();
  const res = { version: NNX.VERSION, rosetta: ROSETTA };
  fs.rmSync(TMP, { recursive: true, force: true });
  fs.mkdirSync(TMP, { recursive: true });
  if (!args.includes('--skip-build')) {
    const b = cp.spawnSync('nice', ['-n', '10', 'bash', path.join(__dirname, 'c/build.sh'), ...ALL, ...BREAKS], { encoding: 'utf8' });
    if (b.status !== 0) throw new Error('build failed: ' + b.stderr);
  }
  // e (part): nnx_selftest() of every build; the breaks must fail it in the attention groups (NNX_PG_SCORE = 3, NNX_PG_ATTOUT = 5)
  const st = (v) => { const [cmd, a] = drv(v, ['selftest']); return JSON.parse(cp.execFileSync(cmd, a, { encoding: 'utf8' })); };
  res.selftest = Object.fromEntries(ALL.map((v) => [v, st(v).selftest]));
  res.breakSelftest = Object.fromEntries(BREAKS.map((v) => { const o = st(v); return [v, { selftest: o.selftest, kprobeGroups: o.kprobeGroups, attnGroup: !!(o.kprobeGroups & ((1 << 3) | (1 << 5))) }]; }));

  // a. kernel
  let t = Date.now();
  const recs = makeRecords(3000).concat(makeZeroRecords(64)), refs = recs.map(refRecord);
  res.a = { coverage: coverageA(recs, refs), builds: partA(recs, refs, ALL), breaks: partA(recs, refs, BREAKS) };
  res.a.seconds = (Date.now() - t) / 1000;
  res.a.pass = Object.values(res.a.builds).every((s) => s.exit === 0 && s.values > 0 && s.mode0VsRef === 0 && s.mode1VsRef === 0 && s.mode0VsMode1Strict === 0) &&
    ['break14', 'break15'].every((v) => res.a.breaks[v].exit === 0 && res.a.breaks[v].mode0VsRef === 0 && res.a.breaks[v].mode1VsRef > 0 && res.a.breaks[v].otherDiff1 === 0) &&
    res.a.breaks.break15.recordsDiff1 === res.a.breaks.break15.selfDiff1 && res.a.coverage.dh8Pairs > 1000 && res.a.coverage.dh8Tails > 100 && res.a.coverage.nanOut > 0 &&
    res.a.coverage.infOut > 0 && res.a.coverage.negZeroOut > 0 && res.a.coverage.mNegInf > 0;

  // b. models
  t = Date.now();
  const items = makeModels(TMP);
  const tf = items;
  res.b = { models: items.length, groups: Object.fromEntries(['dh8', 'other', 'nc1f', 'stress'].map((g) => [g, items.filter((x) => x.group === g).length])),
    coverage: { dh8: tf.filter((x) => x.dh === 8).length, headDims: [...new Set(tf.map((x) => x.dh))].sort((a, b) => a - b), ctxTokens: [...new Set(tf.map((x) => x.C))].sort((a, b) => a - b),
      oddC: tf.filter((x) => x.C % 2).length, withCand: tf.filter((x) => x.hasCand).length, pooled: tf.filter((x) => x.pooled).length, layers: [...new Set(tf.map((x) => x.L))].sort(),
      ffn: Object.fromEntries(G.FFN_KINDS.map((k) => [k, tf.filter((x) => x.ffn === k).length])), heads: [...new Set(tf.filter((x) => x.dh === 8).map((x) => x.H))].sort((a, b) => a - b) },
    variants: {}, breaks: {} };
  const jr = await runAll(items, 'js');
  if (jr.some((x) => x.code !== 0)) throw new Error('JS runner failed: ' + JSON.stringify(jr));
  for (const v of ALL.concat(BREAKS)) {
    const rr = await runAll(items, v);
    const c = compareAll(items, v);
    c.exit = rr.map((x) => x.code);
    c.err = rr.map((x) => x.err).filter(Boolean).slice(0, 2);
    if (BREAKS.includes(v)) res.b.breaks[v] = { traceDiffCalls: c.traceDiff, dh8TraceDiff: c.dh8TraceDiff, otherTraceDiff: c.otherTraceDiff, outputDiffValues: c.diff, exit: c.exit, caught: c.traceDiff > 0 && c.otherTraceDiff === 0 };
    else res.b.variants[v] = c;
    if (!KEEP && (BREAKS.includes(v) || clean(c))) rmSegs(items, v);
    console.log('b', v, JSON.stringify(Object.assign({}, c, { bad: c.bad.length })));
  }
  res.b.seconds = (Date.now() - t) / 1000;
  const traceV = ['trace', 'trace_port', 'trace_O0', 'trace_unsafe_assoc', 'trace_unsafe_recip', 'asan_trace'].concat(ROSETTA ? ['x86_64_trace', 'x86_64_fpfast_trace'] : []);
  res.b.pass = Object.values(res.b.variants).every(clean) && traceV.every((v) => res.b.variants[v].traces > 0) && Object.values(res.b.breaks).every((b) => b.caught) &&
    res.b.coverage.dh8 >= 100 && res.b.coverage.oddC > 0 && res.b.groups.nc1f === 8 && res.b.groups.stress === 24 && res.b.groups.other > 0;

  // c. Wizard nets
  t = Date.now();
  const witems = wizardItems(TMP);
  if (!witems) res.c = PT.partSkipped(PT.REASONS.wizard, [`${PT.T4_NETS} (made by T4 from $WIZARD_ROOT)`]);
  else {
    res.c = { nets: witems.length, withCand: witems.filter((x) => x.hasCand).length, ctxTokens: [...new Set(witems.map((x) => x.C))].sort((a, b) => a - b), builds: {} };
    const wj = await runAll(witems, 'js');
    if (wj.some((x) => x.code !== 0)) throw new Error('JS runner failed (Wizard nets): ' + JSON.stringify(wj));
    for (const v of ['neon', 'port', 'trace', 'trace_port', 'asan', 'break14', 'break15']) {
      const rr = await runAll(witems, v);
      const c = compareAll(witems, v);
      c.exit = rr.map((x) => x.code);
      res.c.builds[v] = { values: c.values, diff: c.diff, traces: c.traces, traceDiff: c.traceDiff, structure: c.structure, errors: c.errors, modelIdDiff: c.modelIdDiff, exit: c.exit, clean: clean(c), bad: c.bad.slice(0, 3) };
      if (!KEEP) rmSegs(witems, v);
      console.log('c', v, JSON.stringify(res.c.builds[v]));
    }
    res.c.seconds = (Date.now() - t) / 1000;
    res.c.pass = witems.length > 0 && ['neon', 'port', 'trace', 'trace_port', 'asan'].every((v) => res.c.builds[v].clean) && res.c.builds.trace.traces > 0 &&
      res.c.builds.break14.traceDiff > 0 && (res.c.withCand === 0 || res.c.builds.break15.traceDiff > 0);
    if (!KEEP) rmSegs(witems, 'js');
  }

  // d. Node addon (dh 8 and other head dims, nc1f, stress)
  t = Date.now();
  const sub = items.filter((x, i) => x.group !== 'dh8' || i % 4 === 0);
  res.d = partD(sub);
  res.d.seconds = (Date.now() - t) / 1000;
  res.d.pass = res.d.models > 0 && res.d.values > 0 && res.d.diff === 0 && res.d.traces > 0 && res.d.traceDiff === 0 && res.d.addon.neon === true;
  if (!KEEP) rmSegs(items, 'js');

  res.e = { selftestAllZero: Object.values(res.selftest).every((x) => x === 0), breakSelftest: res.breakSelftest };
  res.e.pass = res.e.selftestAllZero && Object.values(res.breakSelftest).every((b) => b.selftest > 0 && b.attnGroup);
  res.seconds = Math.round((Date.now() - t0) / 1000);
  res.skippedParts = PT.skippedParts(res);
  res.pass = ['a', 'b', 'c', 'd', 'e'].every((k) => res[k].pass === true || PT.isPartSkipped(res[k]));
  if (res.pass && !KEEP) fs.rmSync(TMP, { recursive: true, force: true });
  PT.writeJson(path.join(PT.OUT, 't13_attn.json'), res);
  console.log(JSON.stringify({ pass: res.pass, a: res.a.pass, b: res.b.pass, c: res.c.pass, d: res.d.pass, e: res.e.pass, seconds: res.seconds }));
  process.exitCode = res.pass ? 0 : 1;
})().catch((e) => { console.error(e); process.exitCode = 1; });
