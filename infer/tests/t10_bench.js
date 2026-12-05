// T10 bench (DESIGN.md §8 T10; library 1.1.0): speed of the float32 rswiglu gate vs the 1.0.0 double gate. Report only, not in
// run_all.sh (it needs a 1.0.0 tree and ~5 min of quiet CPU).
// C: tests/build/neon/nnx_test bench (pure C, single thread) of the 1.0.0 tree and of this tree, on an N-C1F-sized model (d 64,
// L 2, H 8, dh 8, 22 context tokens, candidates of 74 inputs, 126 pooled outputs) with rswiglu (hidden 85) and with relu (hidden
// 128, the reference). Each round runs the 4 (build, model) pairs as separate processes in a rotated order; per process 300
// contexts x 8 candidates (one batch) x 3 reps. JS: the same models in one process, old and new js/tfm.js alternating.
// Needs a 1.0.0 tree (tfm/, rsilu/ and exp/ side by side, with its tests/build/neon from its tests/c/build.sh neon). The public
// repository has no history before 1.7.0, and common/tests/ref holds no 1.0.0 files.
// Usage: node tests/t10_bench.js --old OLD_TFM_DIR [--c-rounds 30] [--js-rounds 10] [--out tmp/t10-bench/t10_bench.json]
//   (run under nice; this tree's tests/build/neon must be built: bash tests/c/build.sh neon)
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const PT = require('../../common/tests/lib/portable.js');
const ROOT = path.resolve(__dirname, '..');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
if (!arg('--old')) { console.error('usage: node tests/t10_bench.js --old OLD_TFM_DIR [--c-rounds 30] [--js-rounds 10] [--out file]'); process.exit(2); }
const OLD = path.resolve(arg('--old'));
const NNX = require('../js/tfm.js');
const OLDJS = require(path.join(OLD, 'js/tfm.js'));
const G = require('../../common/tools/gen-random.js');
const C_ROUNDS = Number(arg('--c-rounds', 30)), JS_ROUNDS = Number(arg('--js-rounds', 10));
const OUT = path.resolve(arg('--out', path.join(ROOT, 'tmp/t10-bench/t10_bench.json')));
const DIR = path.join(path.dirname(OUT), 'work');
fs.mkdirSync(DIR, { recursive: true });

function cfg(kind, hidden) {
  const ctx = [];
  for (let t = 0; t < 22; t++) ctx.push({ name: `t${t}`, parts: [{ proj: t < 16 ? `g${t >> 2}` : `p${t}`, cols: [[t * 18, t * 18 + 18]] }] });
  const projections = [0, 1, 2, 3].map((g) => ({ name: `g${g}`, in: 18, bias: true })).concat(Array.from({ length: 6 }, (_, k) => ({ name: `p${16 + k}`, in: 18, bias: true })));
  projections.push({ name: 'cand', in: 74, bias: true });
  return { format: 'nnx-tfm', version: 1, kind: 'tfm', name: `bench-${kind}`, d: 64, layers: 2, attention: { heads: 8, headDim: 8 }, ffn: { kind, hidden },
    inputs: { ctx: 396, cand: 74 }, projections, tokens: { ctx, cand: { name: 'c', parts: [{ proj: 'cand', cols: [[0, 74]] }] } }, outputs: { cand: { n: 126, pooled: true } } };
}
const r = new G.Rng(7);
const MODELS = {};
for (const [k, h] of [['rswiglu', 85], ['relu', 128]]) {
  const c = cfg(k, h);
  const lay = NNX.layoutOf(Object.assign({}, c, { weights: { dtype: 'f32', endian: 'little', align: 64, file: 'x.bin', bytes: 0, sha256: '0'.repeat(64), tensors: [] } }));
  const b = NNX.buildModel(c, G.weights(r, lay), { file: `${k}.bin` });
  fs.writeFileSync(path.join(DIR, `${k}.json`), b.json);
  fs.writeFileSync(path.join(DIR, `${k}.bin`), b.bin);
  MODELS[k] = { json: path.join(DIR, `${k}.json`), cfg: b.json, bin: b.bin };
}
const NCTX = 300, K = 8, REPS = 3;
const X = new Float32Array(NCTX * (396 + K * 74));
for (let i = 0; i < X.length; i++) X[i] = i % 3 === 0 ? r.gauss() : r.chance(0.4) ? 1 : 0;
const IN = path.join(DIR, 'in.f32');
fs.writeFileSync(IN, Buffer.from(X.buffer));
const BUILDS = { old: path.join(OLD, 'tests/build/neon/nnx_test'), new: path.join(ROOT, 'tests/build/neon/nnx_test') };
const stats = (a) => { const n = a.length, m = a.reduce((s, v) => s + v, 0) / n, sd = Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (n - 1)); const T = { 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 16: 2.120, 20: 2.086, 24: 2.064, 30: 2.042 }; const t = T[n - 1] || T[Object.keys(T).map(Number).filter((k) => k <= n - 1).pop()] || 2; return { mean: m, ci95: t * sd / Math.sqrt(n), sd, cv: sd / m, n }; };

// ---- C
const C = { old: { rswiglu: [], relu: [] }, new: { rswiglu: [], relu: [] } };
const pairs = [['old', 'rswiglu'], ['new', 'rswiglu'], ['old', 'relu'], ['new', 'relu']];
for (let round = 0; round < C_ROUNDS; round++) {
  for (let q = 0; q < 4; q++) {
    const [b, m] = pairs[(q + round) % 4];
    const o = JSON.parse(cp.execFileSync(BUILDS[b], ['bench', MODELS[m].json, IN, String(NCTX), String(K), String(REPS)], { encoding: 'utf8' }));
    C[b][m].push({ ctx: o.usCtx * 1000, cand: o.usCand * 1000, dec: o.usCtx * 1000 + K * o.usCand * 1000 });
  }
}
const sumC = {};
for (const b of ['old', 'new']) {
  sumC[b] = {};
  for (const m of ['rswiglu', 'relu']) sumC[b][m] = { nsCtx: stats(C[b][m].map((x) => x.ctx)), nsCand: stats(C[b][m].map((x) => x.cand)), nsDecision: stats(C[b][m].map((x) => x.dec)) };
  sumC[b].rswigluSlowerThanReluPct = stats(C[b].rswiglu.map((x, i) => 100 * (x.dec / C[b].relu[i].dec - 1)));
}
sumC.newVsOldRswigluDecisionPct = stats(C.new.rswiglu.map((x, i) => 100 * (x.dec / C.old.rswiglu[i].dec - 1)));
sumC.newVsOldReluDecisionPct = stats(C.new.relu.map((x, i) => 100 * (x.dec / C.old.relu[i].dec - 1)));

// ---- JS (one process, the two libraries alternating)
const now = () => Number(process.hrtime.bigint());
const JS = { old: { rswiglu: [], relu: [] }, new: { rswiglu: [], relu: [] } };
const LIB = { old: OLDJS, new: NNX };
const LM = {};
for (const b of ['old', 'new']) { LM[b] = {}; for (const m of ['rswiglu', 'relu']) LM[b][m] = LIB[b].load(MODELS[m].cfg, MODELS[m].bin); }
const JN = 60;
function jsRun(mm) {
  let tc = 0, tk = 0, p = 0, ctx = null;
  for (let c = 0; c < JN; c++) {
    let t0 = now();
    ctx = mm.context(X.subarray(p, p + 396), ctx);
    tc += now() - t0;
    p += 396;
    t0 = now();
    mm.candBatch(ctx, X, K, { offset: p });
    tk += now() - t0;
    p += K * 74;
  }
  return { ctx: tc / JN, cand: tk / (JN * K), dec: (tc + tk) / JN };
}
for (const b of ['old', 'new']) for (const m of ['rswiglu', 'relu']) jsRun(LM[b][m]); // warm up
for (let round = 0; round < JS_ROUNDS; round++) for (let q = 0; q < 4; q++) { const [b, m] = pairs[(q + round) % 4]; JS[b][m].push(jsRun(LM[b][m])); }
const sumJ = {};
for (const b of ['old', 'new']) {
  sumJ[b] = {};
  for (const m of ['rswiglu', 'relu']) sumJ[b][m] = { nsCtx: stats(JS[b][m].map((x) => x.ctx)), nsCand: stats(JS[b][m].map((x) => x.cand)), nsDecision: stats(JS[b][m].map((x) => x.dec)) };
  sumJ[b].rswigluSlowerThanReluPct = stats(JS[b].rswiglu.map((x, i) => 100 * (x.dec / JS[b].relu[i].dec - 1)));
}
sumJ.newVsOldRswigluDecisionPct = stats(JS.new.rswiglu.map((x, i) => 100 * (x.dec / JS.old.rswiglu[i].dec - 1)));
// sanity: relu outputs identical old / new, rswiglu different
const c1 = LM.old.relu.context(X.subarray(0, 396)), c2 = LM.new.relu.context(X.subarray(0, 396));
const y1 = LM.old.relu.candBatch(c1, X, K, { offset: 396 }), y2 = LM.new.relu.candBatch(c2, X, K, { offset: 396 });
const g1 = LM.old.rswiglu.candBatch(LM.old.rswiglu.context(X.subarray(0, 396)), X, K, { offset: 396 }), g2 = LM.new.rswiglu.candBatch(LM.new.rswiglu.context(X.subarray(0, 396)), X, K, { offset: 396 });
const res = { load: cp.execSync('uptime').toString().trim(), c: sumC, js: sumJ, sanity: { reluSame: y1.every((v, i) => Object.is(v, y2[i])), rswigluDiffer: g1.filter((v, i) => !Object.is(v, g2[i])).length, outputs: g1.length },
  setup: { old: OLD, oldVersion: OLDJS.VERSION, newVersion: NNX.VERSION, contexts: NCTX, K, reps: REPS, cRounds: C_ROUNDS, jsRounds: JS_ROUNDS, jsContextsPerRound: JN } };
PT.writeJson(OUT, res);
const f = (s) => `${s.mean.toFixed(0)} ± ${s.ci95.toFixed(0)}`;
const fp = (s) => `${s.mean.toFixed(1)} ± ${s.ci95.toFixed(1)} %`;
for (const [nm, S] of [['C', sumC], ['JS', sumJ]]) {
  console.log(`${nm}: ns per context / candidate / decision (context + 8 candidates), mean ± 95% CI`);
  for (const b of ['old', 'new']) for (const m of ['rswiglu', 'relu']) console.log(`  ${b} ${m}: ${f(S[b][m].nsCtx)} / ${f(S[b][m].nsCand)} / ${f(S[b][m].nsDecision)}  (cv ${(100 * S[b][m].nsDecision.cv).toFixed(1)}%)`);
  for (const b of ['old', 'new']) console.log(`  ${b}: rswiglu slower than relu per decision: ${fp(S[b].rswigluSlowerThanReluPct)}`);
  console.log(`  new vs old rswiglu per decision: ${fp(S.newVsOldRswigluDecisionPct)}`);
}
console.log(JSON.stringify(res.sanity), res.load);
