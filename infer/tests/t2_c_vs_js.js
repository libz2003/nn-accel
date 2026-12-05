// T2 (DESIGN.md §8): C = JS on random structures, bit for bit, traces included.
//   models: 300 random transformers (common/tools/gen-random.js; d with >= 1/3 odd, head dims 1..32, 1..4 layers, all FFN kinds, with and
//   without candidates / pooling / context head / type vectors / biases), 40 MLPs (relu, rsilu; rows), 30 stress models (big
//   weights: scores to +-200; -0 biases and weights; zero matrices; d = 1; inputs +-0, float32 subnormals, 1e30 / 3e38 -> Inf / NaN);
//   1.2.0: 134 qswiglu models (120 random, 2 of the N-C1F size, 12 stress; tests/lib/t2-models.js, group qswiglu).
//   1.4.0: 64 MLPs with act qsilu (48 random, 4 of Wizard sizes, 12 stress; group qsilu) and their rows = [] copies.
//   1.5.0: 95 RMSNorm transformers, bias off and on (80 random, 2 of the N-C1F size, 12 stress, the crafted rms-negzero; group
//   rmsnorm).
//   1.6.0: 65 MLPs with act tanh (48 random, 4 of Wizard sizes, 12 stress, the crafted tanh-wide whose first-layer sums reach the
//   clamp region and |s| > 19.0625; group tanh) and their rows = [] copies.
//   inputs: 20 contexts per model (stress: 12), candidates per context 1, 2, 7, 8, 9, 16, 17 (across the chunk size 8), half 0/1-like
//   with some -0, half Gaussian; every candidate both in one batch and singly; MLP rows lists (with a duplicate).
//   compared with js/tfm.js (trace on): every C build variant (tests/c/build.sh: NEON / portable, -O3 / -O2 / -O0, -ffp-contract
//   off / on / fast, trace builds; with Rosetta 2 also x86_64: SSE2, AVX2 + FMA with -ffp-contract=fast, -O0, trace): outputs, K / V,
//   u, single and batch, traces (trace builds). Must be 0 differences.
//   negative controls: NNX_TEST_BREAK=1..11 and 16 (trace builds; 10 = the double rswiglu gate of 1.0.0, 11 = the double qswiglu gate,
//   16 = the MLP's qsilu in float32; 17..28 = RMSNorm, 1.5.0; 29 = the MLP's tanh with y * (1 / Q) instead of y / Q, 1.6.0): each must
//   change the trace of some calls (outputs only reported; their nnx_selftest() results too: the kernel probes see most of them without
//   a trace; break 29 must also fail nnx_selftest() in the probe group NNX_PG_TANH).
//   forbidden FP options (review R2): the ones that compile (-fassociative-math, -freciprocal-math, -fapprox-func, -fno-signed-zeros;
//   x86_64: -ffp-model=fast) are variants like the others (the pragmas of c/nnx_internal.h: 0 differences, traces equal); without
//   the pragmas (-DNNX_TEST_NO_FP_PRAGMA) nnx_selftest() must fail; -ffast-math, -ffp-model=fast, -funsafe-math-optimizations
//   must not compile on arm64 (#error). With the allowed options the pragmas change no machine code (text sections compared).
//   MLPs also run with rows = [] (no row written; the trace of the hidden layers is compared).
//   trace debug mode: the sorted (id, bits) lists of C (nnx_ws_trace_list) and JS ('list') are equal; the items mix to the trace.
//   lint: tests/t2_lint.sh. Segment files of clean variants are deleted at once, tmp/t2 at the end when everything passed (R9).
//   Usage: node tests/t2_c_vs_js.js [--workers 6] [--skip-build] [--keep]  -> ../common/tests/out/t2_c_vs_js.json
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const NNX = require('../js/tfm.js');
const { makeModels: makeModelsIn } = require('./lib/t2-models.js');
const S = require('./lib/seg.js');
const PT = require('../../common/tests/lib/portable.js');

const ROOT = path.resolve(__dirname, '..');
const TMP = path.join(ROOT, 'tmp', 't2');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const WORKERS = Number(arg('--workers', 6));
const VARIANTS = ['neon', 'port', 'neon_O0', 'port_O0', 'neon_O2_generic', 'contract_on', 'contract_fast', 'port_contract_fast', 'trace', 'trace_port', 'trace_O0',
  'unsafe_assoc', 'unsafe_recip', 'unsafe_afn_nsz', 'unsafe_port_assoc', 'trace_unsafe_assoc', 'trace_unsafe_recip'];
const BREAKS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29];
const TANH_BIT = 1 << 13; // NNX_PG_TANH (infer/c/nnx_probe.h; 1.6.0)
// x86_64 builds, run under Rosetta 2 when it is installed: SSE2, AVX2 + FMA with -ffp-contract=fast, -O0, trace, -ffp-model=fast
const ROSETTA = process.platform === 'darwin' && process.arch === 'arm64' && cp.spawnSync('arch', ['-x86_64', '/usr/bin/true']).status === 0;
const X86 = ROSETTA ? ['x86_64', 'x86_64_trace', 'x86_64_fma_fast', 'x86_64_O0', 'x86_64_fpfast', 'x86_64_fpfast_trace'] : [];
// without the pragmas: nnx_selftest() must catch these (not compared: their results are not the spec's)
const NOPRAGMA = ['nopragma_assoc', 'nopragma_recip', 'nopragma_port_assoc'].concat(ROSETTA ? ['x86_64_nopragma_fpfast'] : []);
const KEEP = process.argv.includes('--keep');
const isX86 = (v) => v.startsWith('x86_64');
// run `who` (js or a build variant) over all items in WORKERS parallel processes; outputs <base>.<who>.seg
function runAll(items, who) {
  const chunks = [];
  for (let w = 0; w < WORKERS; w++) chunks.push([]);
  items.forEach((it, i) => chunks[i % WORKERS].push(Object.assign({}, it, { out: it.model.replace(/\.json$/, `.${who}.seg`) })));
  const procs = chunks.map((ch, w) => {
    const jf = path.join(TMP, `job-${who}-${w}.json`);
    fs.writeFileSync(jf, JSON.stringify({ items: ch }));
    const drv = path.join(ROOT, 'tests/build', who, 'nnx_test');
    const cmd = who === 'js' ? [process.execPath, path.join(__dirname, 'lib/run-js-seg.js'), jf] : isX86(who) ? ['arch', '-x86_64', drv, 'run', jf] : [drv, 'run', jf];
    return new Promise((ok) => {
      const p = cp.spawn('nice', ['-n', '10', ...cmd], { stdio: ['ignore', 'ignore', 'pipe'] });
      let err = '';
      p.stderr.on('data', (d) => { err += d; });
      p.on('exit', (code) => ok({ code, err: err.slice(0, 500) }));
    });
  });
  return Promise.all(procs);
}

// delete the segment files of `who` (and their .json)
function rmSegs(items, who) {
  for (const it of items) { const f = it.model.replace(/\.json$/, `.${who}.seg`); fs.rmSync(f, { force: true }); fs.rmSync(f + '.json', { force: true }); }
}

function compareAll(items, who) {
  const tot = { models: 0, segs: 0, values: 0, diff: 0, traces: 0, traceDiff: 0, structure: 0, errors: 0, modelIdDiff: 0, nan: 0, negzero: 0 };
  const bad = [];
  items.forEach((it, i) => {
    const a = it.model.replace(/\.json$/, '.js.seg'), b = it.model.replace(/\.json$/, `.${who}.seg`);
    const ma = JSON.parse(fs.readFileSync(a + '.json', 'utf8')), mb = JSON.parse(fs.readFileSync(b + '.json', 'utf8'));
    tot.models++;
    if (ma.error || mb.error) { tot.errors++; bad.push({ i, js: ma.error, c: mb.error }); return; }
    if (ma.modelId !== mb.modelId) tot.modelIdDiff++;
    const r = S.compare(S.readSegs(a), S.readSegs(b));
    for (const k of ['segs', 'values', 'diff', 'traces', 'traceDiff', 'structure', 'nan', 'negzero']) tot[k] += r[k];
    if (r.diff || r.traceDiff || r.structure) bad.push({ i, group: it.group, diff: r.diff, traceDiff: r.traceDiff, structure: r.structure, first: r.firstDiff });
  });
  tot.bad = bad.slice(0, 20);
  return tot;
}

(async function main() {
  const t0 = Date.now();
  const res = { variants: {}, breaks: {} };
  if (!args.includes('--skip-build')) {
    const b = cp.spawnSync('nice', ['-n', '10', 'bash', path.join(__dirname, 'c/build.sh'), ...VARIANTS, ...X86, ...NOPRAGMA, 'breaks'], { encoding: 'utf8' });
    if (b.status !== 0) throw new Error('build failed: ' + b.stderr);
  }
  const st = (v) => JSON.parse(cp.execFileSync(isX86(v) ? 'arch' : path.join(ROOT, 'tests/build', v, 'nnx_test'),
    isX86(v) ? ['-x86_64', path.join(ROOT, 'tests/build', v, 'nnx_test'), 'selftest'] : ['selftest'], { encoding: 'utf8' }));
  res.selftest = {};
  res.kprobe = {};
  for (const v of VARIANTS.concat(X86)) { const o = st(v); res.selftest[v] = o.selftest; res.kprobe[v] = o.kprobe; }
  // review R2: without the pragmas the forbidden options must make nnx_selftest() fail (kernel probe groups: NNX_PG_* bits)
  res.noPragma = {};
  for (const v of NOPRAGMA) { const o = st(v); res.noPragma[v] = { selftest: o.selftest, kprobe: o.kprobe, kprobeGroups: o.kprobeGroups, caught: o.selftest !== 0 }; }
  res.breakSelftest = {};
  for (const k of BREAKS) { const o = st('break' + k); res.breakSelftest['break' + k] = { selftest: o.selftest, kprobeGroups: o.kprobeGroups }; }
  // the options that must not compile on arm64 (#error in c/nnx_internal.h)
  res.refused = {};
  for (const [name, flags] of [['fast_math', ['-ffast-math']], ['fp_model_fast', ['-ffp-model=fast']], ['fp_model_aggressive', ['-ffp-model=aggressive']],
    ['unsafe_math', ['-funsafe-math-optimizations']], ['assoc_recip_afn_nsz', ['-fassociative-math', '-freciprocal-math', '-fapprox-func', '-fno-signed-zeros', '-fno-trapping-math']]]) {
    const p = cp.spawnSync('clang', ['-std=c11', '-O3', ...flags, '-I' + path.join(ROOT, 'c'), '-I' + path.join(ROOT, 'exp/c'), '-I' + path.join(ROOT, '../common/rsilu/c'), '-c', '-o', '/dev/null', path.join(ROOT, 'c/nnx_fwd.c')], { encoding: 'utf8' });
    const m = /error: "(nnx_tfm: [^"]*)"/.exec(p.stderr || '');
    res.refused[name] = { exit: p.status, error: m ? m[1] : PT.scrub(p.stderr || '').slice(0, 160), refused: p.status !== 0 && !!m };
  }
  // the pragmas of c/nnx_internal.h change nothing in a build with the allowed options: the same machine code (text section) for
  // every source file with and without them (production flags)
  {
    const PT = path.join(TMP, 'pragma');
    fs.mkdirSync(PT, { recursive: true });
    const text = (src, extra) => {
      const o = path.join(PT, path.basename(src) + (extra.length ? '.nop' : '') + '.o');
      const c = cp.spawnSync('clang', ['-O3', '-mcpu=native', '-ffp-contract=off', '-fno-fast-math', '-std=c11', ...extra, '-I' + path.join(ROOT, 'c'), '-I' + path.join(ROOT, 'exp/c'), '-I' + path.join(ROOT, '../common/rsilu/c'), '-c', '-o', o, src]);
      if (c.status !== 0) return null;
      return cp.spawnSync('otool', ['-tv', o], { encoding: 'utf8', maxBuffer: 1 << 28 }).stdout.split('\n').slice(1).join('\n');
    };
    const srcs = ['nnx_fwd.c', 'nnx_selftest.c', 'nnx_load.c', 'nnx_spec.c', 'nnx_json.c', 'nnx_util.c'].map((f) => path.join(ROOT, 'c', f));
    res.pragmaSameCode = Object.fromEntries(srcs.map((f) => { const a = text(f, []), b = text(f, ['-DNNX_TEST_NO_FP_PRAGMA']); return [path.basename(f), a !== null && a === b]; }));
  }
  res.rosetta = ROSETTA;
  const items = makeModelsIn(TMP, { qswiglu: true, qsilu: true, rmsnorm: true, tanh: true });
  const g = (k) => items.filter((x) => x.group === k).length;
  res.models = { total: items.length, random: g('random'), mlp: g('mlp'), mlpRowsEmpty: g('mlpRowsEmpty'), stress: g('stress'), qswiglu: g('qswiglu'), qsilu: g('qsilu'), rmsnorm: g('rmsnorm'), tanh: g('tanh') };
  const tf = items.filter((x) => x.kind === 'tfm');
  res.coverage = {
    oddD: tf.filter((x) => x.d % 2).length, dValues: [...new Set(tf.map((x) => x.d))].sort((a, b) => a - b), headDims: [...new Set(tf.map((x) => x.dh))].sort((a, b) => a - b),
    layers: [...new Set(tf.map((x) => x.L))].sort(), ffn: Object.fromEntries(['relu', 'swiglu', 'rswiglu', 'qswiglu'].map((k) => [k, tf.filter((x) => x.ffn === k).length])),
    withCand: tf.filter((x) => x.hasCand).length, pooled: tf.filter((x) => x.pooled).length, ctxHead: tf.filter((x) => x.nCtx).length, ctxTokens: [...new Set(tf.map((x) => x.C))].sort((a, b) => a - b),
    rmsBias: { off: tf.filter((x) => x.norm === 'rmsnorm' && !x.normBias).length, on: tf.filter((x) => x.norm === 'rmsnorm' && x.normBias).length }, // 1.5.0
  };
  let t = Date.now();
  const jr = await runAll(items, 'js');
  res.jsSeconds = (Date.now() - t) / 1000;
  if (jr.some((x) => x.code !== 0)) throw new Error('JS runner failed: ' + JSON.stringify(jr));
  for (const v of VARIANTS.concat(X86)) {
    t = Date.now();
    const rr = await runAll(items, v);
    const c = compareAll(items, v);
    c.seconds = (Date.now() - t) / 1000;
    c.exit = rr.map((x) => x.code);
    res.variants[v] = c;
    if (!KEEP && !c.diff && !c.traceDiff && !c.structure && !c.errors) rmSegs(items, v);
    console.log(v, JSON.stringify(Object.assign({}, c, { bad: c.bad.length })));
  }
  for (const k of BREAKS) {
    const v = 'break' + k;
    const rr = await runAll(items, v);
    const c = compareAll(items, v);
    res.breaks[v] = { traceDiffCalls: c.traceDiff, outputDiffValues: c.diff, exit: rr.map((x) => x.code), caught: c.traceDiff > 0 };
    if (!KEEP) rmSegs(items, v);
    console.log(v, JSON.stringify(res.breaks[v]));
  }
  // trace debug mode (appendix A): the (id, bits) items of a call, sorted, are the same in C (nnx_ws_trace_list) and JS ('list');
  // contexts and MLP calls of 12 models (a candidate batch's list is one list for the whole call in C, so it is not compared);
  // 1.5.0: and of the first RMSNorm model with the bias off and the first with it on (the 12 lie before the rmsnorm group)
  {
    const rmsSub = [items.find((it) => it.norm === 'rmsnorm' && !it.normBias), items.find((it) => it.norm === 'rmsnorm' && it.normBias)].filter(Boolean);
    const sub = items.filter((it, i) => i % 31 === 0).slice(0, 12).concat(rmsSub).map((it) => Object.assign({}, it, { contexts: Math.min(it.contexts, 2) }));
    const env = Object.assign({}, process.env, { NNX_TRACE_LIST: '1' });
    const mk = (who) => { const jf = path.join(TMP, `job-list-${who}.json`); fs.writeFileSync(jf, JSON.stringify({ items: sub.map((it) => Object.assign({}, it, { out: it.model.replace(/\.json$/, `.list.${who}.seg`) })) })); return jf; };
    cp.spawnSync(process.execPath, [path.join(__dirname, 'lib/run-js-seg.js'), mk('js')], { env });
    cp.spawnSync(path.join(ROOT, 'tests/build/trace/nnx_test'), ['run', mk('c')], { env });
    const lr = { models: sub.length, lists: 0, items: 0, differ: 0, sumMatches: 0, rmsModels: rmsSub.length, rmsLists: 0 };
    const key = (a, k) => a[2 * k].toString(16).padStart(16, '0') + a[2 * k + 1].toString(16).padStart(16, '0');
    for (const it of sub) {
      const A = S.readSegs(it.model.replace(/\.json$/, '.list.js.seg')), B = S.readSegs(it.model.replace(/\.json$/, '.list.c.seg'));
      for (let i = 0; i < A.length && i < B.length; i++) {
        if (A[i].type !== 4 || !A[i].n || !B[i].n || A[i - 1].type !== 3 || A[i - 1].n !== 1) continue; // contexts / MLP calls
        lr.lists++;
        if (it.norm === 'rmsnorm') lr.rmsLists++;
        const ka = [], kb = [];
        for (let k = 0; k < A[i].n; k++) ka.push(key(A[i].data, k));
        for (let k = 0; k < B[i].n; k++) kb.push(key(B[i].data, k));
        ka.sort(); kb.sort();
        lr.items += ka.length;
        if (ka.length !== kb.length || ka.some((v, k) => v !== kb[k])) lr.differ++;
        // the items mix to the call's trace (C side)
        let sum = 0n;
        for (let k = 0; k < B[i].n; k++) sum = (sum + NNX._smix(B[i].data[2 * k] ^ NNX._smix(B[i].data[2 * k + 1]))) & ((1n << 64n) - 1n);
        if (sum === B[i - 1].data[0]) lr.sumMatches++;
      }
    }
    res.traceList = lr;
    console.log('traceList', JSON.stringify(lr));
  }
  const lint = cp.spawnSync('bash', [path.join(__dirname, 't2_lint.sh')], { encoding: 'utf8' });
  res.lint = { pass: lint.status === 0, out: (lint.stdout + lint.stderr).trim() };
  // the lint must fail on a source with an extra #ifdef NNX_TRACE (copy of the tree in tmp)
  {
    const fake = path.join(TMP, 'lintneg');
    fs.mkdirSync(path.join(fake, 'c'), { recursive: true });
    fs.mkdirSync(path.join(fake, 'tests'), { recursive: true });
    for (const f of fs.readdirSync(path.join(ROOT, 'c'))) fs.copyFileSync(path.join(ROOT, 'c', f), path.join(fake, 'c', f));
    fs.appendFileSync(path.join(fake, 'c', 'nnx_fwd.c'), '\n#ifdef NNX_TRACE\nstatic int nnx__lint_probe;\n#endif\n');
    fs.copyFileSync(path.join(__dirname, 't2_lint.sh'), path.join(fake, 'tests', 't2_lint.sh'));
    res.lint.negativeCaught = cp.spawnSync('bash', [path.join(fake, 'tests', 't2_lint.sh')]).status === 1;
  }
  res.seconds = Math.round((Date.now() - t0) / 1000);
  const vals = Object.values(res.variants);
  res.cProbeUpToDate = cp.spawnSync(process.execPath, [path.join(ROOT, 'tools/make-probe.js'), '--check']).status === 0;
  res.pass = Object.values(res.selftest).every((x) => x === 0) && vals.every((c) => c.diff === 0 && c.traceDiff === 0 && c.structure === 0 && c.errors === 0 && c.modelIdDiff === 0 && c.values > 0 && c.exit.every((e) => e === 0)) &&
    ['trace', 'trace_port', 'trace_O0', 'trace_unsafe_assoc', 'trace_unsafe_recip'].concat(ROSETTA ? ['x86_64_trace', 'x86_64_fpfast_trace'] : []).every((v) => res.variants[v].traces > 0) &&
    Object.values(res.breaks).every((b) => b.caught) && res.lint.pass && res.lint.negativeCaught &&
    Object.values(res.noPragma).every((x) => x.caught) && Object.values(res.refused).every((x) => x.refused) && res.cProbeUpToDate &&
    Object.values(res.pragmaSameCode).every((x) => x === true) &&
    res.traceList.lists > 0 && res.traceList.differ === 0 && res.traceList.sumMatches === res.traceList.lists &&
    res.coverage.oddD * 3 >= tf.length && res.models.mlpRowsEmpty > 0 && res.models.qswiglu >= 130 && res.breaks.break11 && res.breaks.break11.caught &&
    res.models.qsilu >= 64 && res.breaks.break16 && res.breaks.break16.caught &&
    res.models.rmsnorm >= 95 && res.coverage.rmsBias.off >= 30 && res.coverage.rmsBias.on >= 30 && // 1.5.0
    res.traceList.rmsModels === 2 && res.traceList.rmsLists > 0 && // 1.5.0 (FIX1, V2-3: the trace lists of RMS models too)
    res.models.tanh >= 65 && res.breaks.break29 && res.breaks.break29.caught && // 1.6.0
    res.breakSelftest.break29.selftest !== 0 && (res.breakSelftest.break29.kprobeGroups & TANH_BIT) !== 0;
  if (res.pass && !KEEP) fs.rmSync(TMP, { recursive: true, force: true });
  PT.writeJson(path.join(PT.OUT, 't2_c_vs_js.json'), res);
  console.log(JSON.stringify({ pass: res.pass, models: res.models, seconds: res.seconds }));
  process.exitCode = res.pass ? 0 : 1;
})().catch((e) => { console.error(e); process.exitCode = 1; });
