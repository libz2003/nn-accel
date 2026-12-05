// T12 bench (DESIGN.md §8 T12): speed of the JS MLP zero skip and of the multi-row MLP call (JS / Node forwardBatch, C
// nnx_mlp_batch). Report only, not in run_all.sh (it needs a 1.2.0 tree and ~15 min of quiet CPU). Not niced; one process at a time.
//   a. JS zero skip: js/tfm.js of 1.2.0 (the dense loop) vs this js/tfm.js vs this one with the path counters (MS.*++) taken out,
//      in one process, in a rotated order per round: every Wizard MLP net of common/tmp/t4/nets (made by T4) on 160 real candidate rows
//      (common/wizard/positions.js, the rows T12 f uses), and random MLPs (773-512-512-21, 462-512-512-126) on rows of a given density.
//   b. batch vs one at a time, on 640 real rows in decision order (the candidates of a decision are neighbours) of 11 Wizard nets
//      and on dense Gaussian rows: JS (1.2.0 forward, forward, forwardBatch), Node (1.2.0 addon forward, forward, forwardBatch),
//      C (tests/build/neon/nnx_test bench of the 1.2.0 tree and of this tree: k = 0 nnx_mlp per row, k >= 1 nnx_mlp_batch), blocks
//      of K = 1, 8, 32, 128 rows; C runs each (build, mode) as its own process, in a rotated order per round.
//   Per (case, variant): µs per row, median over the rounds and the min..max; ratios per round, median and min..max over rounds;
//   os.loadavg() before every round.
// Needs a complete 1.2.0 tree (tfm/, rsilu/ and exp/ side by side, with its tests/build/neon from its tests/c/build.sh neon and its
//   build/ from its node/build.sh). The public repository has no history before 1.7.0 (common/tests/ref/1.2.0 holds only its js/tfm.js).
//   Also this tree's tests/build/neon (bash tests/c/build.sh neon) and build/ (bash node/build.sh).
// Needs the Wizard project (T4's cache and the positions): without WIZARD_ROOT it prints the skip line and exits 77 (skip record in --out).
// Usage: node tests/t12_bench.js --old OLD_TFM_DIR [--rounds 9] [--c-rounds 9] [--only a|b] [--out tmp/t12-bench/t12_bench.json]
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const cp = require('child_process');
const PT = require('../../common/tests/lib/portable.js');
const ROOT = path.resolve(__dirname, '..');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const OUT = path.resolve(arg('--out', path.join(ROOT, 'tmp/t12-bench/t12_bench.json')));
if (!PT.wizardRoot()) PT.skipTest('t12_bench', PT.REASONS.wizard, [`${PT.T4_NETS} and common/tmp/t4/convert.json (made by T4 from $WIZARD_ROOT)`, '$WIZARD_ROOT/src (positions)'], OUT);
const NETS = PT.t4Nets();
if (!arg('--old')) { console.error('usage: node tests/t12_bench.js --old OLD_TFM_DIR [--rounds 9] [--c-rounds 9] [--only a|b] [--out file]'); process.exit(2); }
const OLD = path.resolve(arg('--old'));
const ROUNDS = Number(arg('--rounds', 9)), C_ROUNDS = Number(arg('--c-rounds', 9)), ONLY = arg('--only', '');
const DIR = path.join(path.dirname(OUT), 'work');
fs.mkdirSync(DIR, { recursive: true });

const NNX = require('../js/tfm.js');
const OLDJS = require(path.join(OLD, 'js/tfm.js'));
const NN = require('../node');
const OLDNN = require(path.join(OLD, 'node'));
const G = require('../../common/tools/gen-random.js');
const POS = require('../../common/wizard/positions.js');

// this js/tfm.js without the MLP path counters (absolute requires, as T12's copies)
function noCounters() {
  const abs = (p) => JSON.stringify(path.join(ROOT, p));
  let t = fs.readFileSync(path.join(ROOT, 'js/tfm.js'), 'utf8');
  t = t.replace("require('../../exp/js/crexp.js')", `require(${abs('exp/js/crexp.js')})`).replace("require('../../rsilu/js/rsilu.js')", `require(${abs('../common/rsilu/js/rsilu.js')})`)
    .replace("require('../../rsilu/js/qsilu.js')", `require(${abs('../common/rsilu/js/qsilu.js')})`).replace("require('./sha256.js')", `require(${abs('js/sha256.js')})`)
    .replace("require('../exp/js/crexp.js')", `require(${abs('exp/js/crexp.js')})`).replace("require('../../common/rsilu/js/rsilu.js')", `require(${abs('../common/rsilu/js/rsilu.js')})`)
    .replace("require('../../common/rsilu/js/qsilu.js')", `require(${abs('../common/rsilu/js/qsilu.js')})`)
    .replace("require('../../common/rtanh/js/rtanh.js')", `require(${abs('../common/rtanh/js/rtanh.js')})`); // 1.6.0
  if ((t.match(/require\("\//g) || []).length !== 5) throw new Error('noCounters: requires not rewritten');
  const n = (t.match(/MS\.\w+\+\+;/g) || []).length;
  t = t.replace(/MS\.\w+\+\+;\s*/g, '');
  if (n < 6 || /MS\.\w+\+\+/.test(t)) throw new Error('noCounters: counters not removed');
  const f = path.join(DIR, 'tfm-nocount.js');
  fs.writeFileSync(f, t);
  return require(f);
}
const NOCNT = noCounters();

const now = () => Number(process.hrtime.bigint()) / 1e3;
const med = (a) => { const s = a.slice().sort((p, q) => p - q), n = s.length; return n % 2 ? s[(n - 1) >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2; };
const summ = (a) => ({ med: +med(a).toPrecision(4), min: +Math.min(...a).toPrecision(4), max: +Math.max(...a).toPrecision(4) });
const gm = (a) => Math.exp(a.reduce((s, v) => s + Math.log(v), 0) / a.length);
const load = () => os.loadavg().map((v) => +v.toFixed(2));
const cat = (arrs) => { let n = 0; for (const a of arrs) n += a.length; const o = new Float32Array(n); let p = 0; for (const a of arrs) { o.set(a, p); p += a.length; } return o; };
const res = { started: new Date().toISOString(), machine: `${os.cpus()[0].model}, ${os.cpus().length} cores, ${os.platform()} ${os.release()}`, node: process.version,
  old: OLD, rounds: ROUNDS, cRounds: C_ROUNDS, loads: [] };
const P = POS.get({});
// convert.json of T4; each net is read from this tree's cache (e.out is the path T4 wrote it to)
const conv = JSON.parse(fs.readFileSync(path.join(path.dirname(NETS), 'convert.json'), 'utf8')).filter((e) => e.ok && e.kind === 'mlp')
  .map((e) => Object.assign({}, e, { out: path.join(NETS, path.basename(e.out)) }));
const srcOf = (m) => { const s = (m.config.app && m.config.app.wizard && m.config.app.wizard.slot) || 'play'; return s === 'bid' ? P.bids : s === 'trump' ? P.trumps : P.plays; };
let sink = 0;

// ------------------------------------------------------------------ a: JS zero skip
function partA() {
  const VAR = { old: OLDJS, new: NNX, nocnt: NOCNT };
  const names = Object.keys(VAR);
  const cases = [];
  conv.forEach((e, ji) => {
    const m = { old: OLDJS.loadFile(e.out), new: NNX.loadFile(e.out), nocnt: NOCNT.loadFile(e.out) };
    const src = srcOf(m.new), xs = [];
    for (let q = 0; xs.length < 160 && q < src.length; q++) for (const x of src[(q * 7919 + ji) % src.length].xs) if (xs.length < 160) xs.push(x.subarray(0, m.new.nIn));
    let nz = 0; for (const x of xs) for (let j = 0; j < x.length; j++) if (x[j] !== 0) nz++;
    cases.push({ name: e.name, group: 'wizard', dims: m.new.config.inputs.x + '-' + m.new.config.hidden.join('-') + '-' + m.new.config.outputs.n, density: nz / (xs.length * m.new.nIn), m, xs, y: new Float32Array(m.new.nOut), t: { old: [], new: [], nocnt: [] } });
  });
  const r = new G.Rng(1104);
  const placeholder = { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] };
  for (const [nin, hid, nout] of [[773, [512, 512], 21], [462, [512, 512], 126]]) {
    const cfg = { format: 'nnx-tfm', version: 1, kind: 'mlp', name: `r${nin}`, inputs: { x: nin }, hidden: hid, act: 'relu', bias: true, outputs: { n: nout } };
    const lay = NNX.layoutOf(Object.assign({}, cfg, { weights: placeholder }));
    const b = NNX.buildModel(cfg, G.weights(r, lay), { file: 'x.bin' });
    const m = { old: OLDJS.load(b.json, b.bin), new: NNX.load(b.json, b.bin), nocnt: NOCNT.load(b.json, b.bin) };
    for (const dens of [0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 'gauss']) {
      const xs = [];
      for (let k = 0; k < 128; k++) { const x = new Float32Array(nin); for (let j = 0; j < nin; j++) x[j] = dens === 'gauss' ? r.gauss() : r.u() < dens ? 1 : 0; xs.push(x); }
      cases.push({ name: `${nin}-${hid.join('-')}-${nout} ${dens === 'gauss' ? 'gauss' : 'bin ' + dens}`, group: 'random', dims: `${nin}-${hid.join('-')}-${nout}`, density: dens, m, xs, y: new Float32Array(nout), t: { old: [], new: [], nocnt: [] } });
    }
  }
  const pass = (c, v) => { const m = c.m[v], y = c.y; const t = now(); for (const x of c.xs) m.forward(x, y); const dt = (now() - t) / c.xs.length; sink += y[0]; return dt; };
  for (let w = 0; w < 2; w++) for (const c of cases) for (const v of names) pass(c, v); // warm-up (JIT)
  for (let round = 0; round < ROUNDS; round++) {
    res.loads.push({ part: 'a', round, load: load() });
    cases.forEach((c, ci) => { for (let q = 0; q < 3; q++) { const v = names[(q + round + ci) % 3]; c.t[v].push(pass(c, v)); } });
    console.log('a round', round, load().join(' '));
  }
  const out = cases.map((c) => ({ name: c.name, group: c.group, dims: c.dims, density: typeof c.density === 'number' ? +c.density.toFixed(3) : c.density, usOld: summ(c.t.old), usNew: summ(c.t.new), usNoCnt: summ(c.t.nocnt),
    newOverOld: summ(c.t.new.map((v, i) => v / c.t.old[i])), noCntOverNew: summ(c.t.nocnt.map((v, i) => v / c.t.new[i])) }));
  const wiz = out.filter((c) => c.group === 'wizard');
  const byDims = {};
  for (const c of wiz) (byDims[c.dims] = byDims[c.dims] || []).push(c);
  res.a = {
    wizardNets: wiz.length,
    wizardGeoMeanNewOverOld: +gm(wiz.map((c) => c.newOverOld.med)).toFixed(3),
    wizardRangeNewOverOld: [+Math.min(...wiz.map((c) => c.newOverOld.med)).toFixed(3), +Math.max(...wiz.map((c) => c.newOverOld.med)).toFixed(3)],
    wizardGeoMeanNoCntOverNew: +gm(wiz.map((c) => c.noCntOverNew.med)).toFixed(3),
    wizardByDims: Object.fromEntries(Object.entries(byDims).map(([d, a]) => [d, { nets: a.length, density: +(a.reduce((s, c) => s + c.density, 0) / a.length).toFixed(3),
      usOld: +med(a.map((c) => c.usOld.med)).toPrecision(4), usNew: +med(a.map((c) => c.usNew.med)).toPrecision(4), newOverOld: +gm(a.map((c) => c.newOverOld.med)).toFixed(3), noCntOverNew: +gm(a.map((c) => c.noCntOverNew.med)).toFixed(3) }])),
    random: out.filter((c) => c.group === 'random'),
    wizard: wiz,
  };
}

// ------------------------------------------------------------------ b: batch vs one at a time
const KS = [1, 8, 32, 128];
function partB() {
  // the 5 nets of 1.3.0, then (2026-11-05 review, M1 / M2) Wizard nets with small or narrow layers: 462-128-128-126,
  // 462-128-128-21, 462-8 / 16 / 32-21, 153-16-16-21
  const pick = ['nets__clone-sim-play', 'nets__oh1-play-512', 'nets__3pcg2-play-oth-512-d10', 'nets__r0-bid-sim', 'runs__trump-net__3pcg2-3p__trump',
    'nets__r6-5p-play-oth-128', 'nets__r6-4p-play-128', 'runs__v5-fill__nets__wk-r2-h8', 'runs__v5-fill__nets__wk-r2-h16', 'runs__v5-fill__nets__wk-r2-h32',
    'runs__v5-fill__nets__wk-bid-h16'];
  const cases = [];
  const NROW = 640;
  for (const name of pick) {
    const e = conv.find((q) => q.name === name);
    if (!e) throw new Error(`net ${name} not in common/tmp/t4/convert.json`);
    const m = NNX.loadFile(e.out);
    const src = srcOf(m), xs = [];
    for (let q = 0; xs.length < NROW; q++) for (const x of src[q % src.length].xs) if (xs.length < NROW) xs.push(x.subarray(0, m.nIn));
    cases.push({ name, file: e.out, rows: 'real', xs });
  }
  { // dense Gaussian rows on the parrot net (no zero to skip: the union path always)
    const e = conv.find((q) => q.name === 'nets__clone-sim-play'), m = NNX.loadFile(e.out), r = new G.Rng(5);
    cases.push({ name: 'nets__clone-sim-play', file: e.out, rows: 'gauss', xs: Array.from({ length: NROW }, () => { const x = new Float32Array(m.nIn); for (let j = 0; j < m.nIn; j++) x[j] = r.gauss(); return x; }) });
  }
  for (const c of cases) {
    c.js = NNX.loadFile(c.file); c.jsOld = OLDJS.loadFile(c.file); c.nat = NN.loadFile(c.file); c.natOld = OLDNN.loadFile(c.file);
    c.nIn = c.js.nIn; c.nOut = c.js.nOut; c.X = cat(c.xs); c.Y = new Float32Array(c.xs.length * c.nOut); c.y = new Float32Array(c.nOut);
    c.in = path.join(DIR, `b-${c.name}-${c.rows}.f32`); fs.writeFileSync(c.in, Buffer.from(c.X.buffer, c.X.byteOffset, c.X.byteLength));
    c.T = {};
  }
  const N = (c) => c.xs.length;
  const single = (m) => (c) => { const t = now(); for (const x of c.xs) m(c).forward(x, c.y); sink += c.y[0]; return (now() - t) / N(c); };
  const batch = (m, K) => (c) => { const t = now(); for (let k0 = 0; k0 < N(c); k0 += K) m(c).forwardBatch(c.X, Math.min(K, N(c) - k0), { offset: k0 * c.nIn, out: c.Y.subarray(k0 * c.nOut) }); sink += c.Y[0]; return (now() - t) / N(c); };
  const V = { 'js-old-single': single((c) => c.jsOld), 'js-single': single((c) => c.js), 'node-old-single': single((c) => c.natOld), 'node-single': single((c) => c.nat) };
  for (const K of KS) { V[`js-batch${K}`] = batch((c) => c.js, K); V[`node-batch${K}`] = batch((c) => c.nat, K); }
  const vn = Object.keys(V);
  for (let w = 0; w < 2; w++) for (const c of cases) for (const v of vn) V[v](c);
  for (let round = 0; round < ROUNDS; round++) {
    res.loads.push({ part: 'b-js', round, load: load() });
    cases.forEach((c, ci) => { for (let q = 0; q < vn.length; q++) { const v = vn[(q + round + ci) % vn.length]; (c.T[v] = c.T[v] || []).push(V[v](c)); } });
    console.log('b js/node round', round, load().join(' '));
  }
  // C: one process per (build, mode)
  const BIN = { old: path.join(OLD, 'tests/build/neon/nnx_test'), new: path.join(ROOT, 'tests/build/neon/nnx_test') };
  // the old tree's nnx_mlp_batch too (K = 8, 32), when it has one (1.3.0 and later: --old at a later version, e.g. a 1.4.0 tree
  // from before the 2026-11-05 C speed change; the 1.2.0 tree's nnx_test bench ignores K for MLPs, so it is left out there)
  const oldHasBatch = fs.readFileSync(path.join(OLD, 'c/nnx_fwd.c'), 'utf8').includes('nnx__mlp_batch');
  const CV = [['c-old-single', 'old', 0], ['c-single', 'new', 0]].concat(KS.map((K) => [`c-batch${K}`, 'new', K]))
    .concat(oldHasBatch ? [8, 32].map((K) => [`c-old-batch${K}`, 'old', K]) : []);
  for (let round = 0; round < C_ROUNDS; round++) {
    res.loads.push({ part: 'b-c', round, load: load() });
    cases.forEach((c, ci) => {
      for (let q = 0; q < CV.length; q++) {
        const [v, b, K] = CV[(q + round + ci) % CV.length];
        const reps = c.nIn <= 153 ? 40 : 8;
        const o = JSON.parse(cp.execFileSync(BIN[b], ['bench', c.file, c.in, String(N(c)), String(K), String(reps)], { encoding: 'utf8' }));
        (c.T[v] = c.T[v] || []).push(o.usCtx);
      }
    });
    console.log('b c round', round, load().join(' '));
  }
  res.b = cases.map((c) => {
    const o = { name: c.name, rows: c.rows, dims: c.js.config.inputs.x + '-' + c.js.config.hidden.join('-') + '-' + c.nOut, n: N(c), us: {}, speedupVsSingle: {} };
    for (const v of Object.keys(c.T)) o.us[v] = summ(c.T[v]);
    for (const [pre, base] of [['js', 'js-single'], ['node', 'node-single'], ['c', 'c-single']]) {
      for (const K of KS) { const a = c.T[base], b = c.T[`${pre}-batch${K}`]; if (a && b && a.length === b.length) o.speedupVsSingle[`${pre}-batch${K}`] = summ(a.map((x, i) => x / b[i])); }
      const old = c.T[`${pre}-old-single`], a = c.T[base];
      if (old && a) o.speedupVsSingle[`${pre}-single vs 1.2.0`] = summ(old.map((x, i) => x / a[i]));
      for (const K of [8, 32]) { // the old tree's batch: vs its own single calls, and new batch vs old batch (> 1 = new faster)
        const ob = c.T[`${pre}-old-batch${K}`], nb = c.T[`${pre}-batch${K}`];
        if (ob && old) o.speedupVsSingle[`${pre}-old-batch${K} (vs old single)`] = summ(old.map((x, i) => x / ob[i]));
        if (ob && nb) o.speedupVsSingle[`${pre}-batch${K} vs old batch${K}`] = summ(ob.map((x, i) => x / nb[i]));
      }
    }
    console.log(JSON.stringify(o));
    return o;
  });
}

if (ONLY !== 'b') partA();
if (ONLY !== 'a') partB();
res.finished = new Date().toISOString();
res.sink = sink === sink;
PT.writeJson(OUT, res);
console.log('wrote', OUT, res.a ? JSON.stringify({ geo: res.a.wizardGeoMeanNewOverOld, range: res.a.wizardRangeNewOverOld, nocnt: res.a.wizardGeoMeanNoCntOverNew }) : '');
