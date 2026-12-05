// tests/out/summary.json: the state and the key numbers of every test, the verdict of the run, and the sha256 of the files the
// results depend on. Exit code 1 when something failed (with REQUIRE_COMPLETE=1 also when anything was skipped), else 0.
// One state per test:
//   pass      the result is from this run and says pass, nothing skipped
//   partial   it passed, but some parts were skipped (listed in "skippedParts", or part records {"skipped": reason, "needs", "pass": null})
//   skipped   a whole-test skip record {"test", "skipped": true, "pass": null, "reason", "needs", "made"} (the test exited 77)
//   fail      the result says fail; or summary.js cannot read a result that passed (state pass or partial); or, with run.json "wizard": true,
//             something was skipped for "WIZARD_ROOT not set"; or (--final) its step failed, or exited 77 without a skip record
//   missing   no result file, an unreadable one, or one older than this run's start (tests/out/run.json "started"): the test died
//             before writing, and the file is the previous run's
// A skipped test or part is never counted as passed. The benches (t8_bench, t8c_bench, t9_fit_bench) report and do not gate; when
// the run skipped them (run.json "skipBench"), their previous files are shown as skipped (SKIP_BENCH) with staleNotRunThisTime.
// Verdict (summary.json "verdict", printed as "VERDICT: ..."): "PASSED (complete)", "PASSED WITH SKIPS (<n> skipped: <reasons>)" or
// "FAIL (...)"; also "pass", "complete" and "skipped" (every skipped test and part with its reason).
// summary_t9.js adds T9 and recomputes the verdict; "node tests/summary.js --final" (the last step of run_all.sh) adds t23_portable
// and the exit statuses of the steps (environment STEPS_FAILED, STEPS_SKIPPED: names separated by spaces), fails when an entry of
// summary_t9.js is absent, and prints the verdict line.
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const PT = require('./lib/portable.js');
const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(__dirname, 'out');
const readJson = (f) => { try { return JSON.parse(fs.readFileSync(f, 'utf8')); } catch (e) { return null; } };
const J = (n) => readJson(path.join(OUT, n + '.json'));
const sha = (f) => { try { return crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex'); } catch (e) { return null; } };
const flag = (v) => !!v && v !== '0';
// tests/out/run.json (written by run_all.sh): when this run started, whether it skipped the benchmarks and whether the Wizard parts
// were on. Without run.json nothing can be called fresh: the verdict is FAIL.
const RUN = J('run');
const START = RUN && typeof RUN.started === 'string' ? Date.parse(RUN.started) : NaN;
const SKIP_BENCH_RUN = RUN ? RUN.skipBench === true : flag(process.env.SKIP_BENCH);
const WIZARD_RUN = RUN && typeof RUN.wizard === 'boolean' ? RUN.wizard : !!process.env.WIZARD_ROOT;
const REQUIRE = flag(process.env.REQUIRE_COMPLETE);
const BENCHES = ['t8_bench', 't8c_bench', 't9_fit_bench'];
const runProblems = () => (Number.isFinite(START) ? [] : ['tests/out/run.json is missing or has no start time, so no result can be called fresh (run tests/run_all.sh)']);

// a bench result is stale when its out file is older than the start of the last run_all.sh run (tests/out/run.json);
// without run.json, fall back to the SKIP_BENCH environment variable
const staleBench = (n) => {
  if (Number.isFinite(START)) { try { return fs.statSync(path.join(OUT, n + '.json')).mtimeMs < START - 1000 || undefined; } catch (e) { return undefined; } }
  return flag(process.env.SKIP_BENCH) ? true : undefined;
};

// The result of test n: { x: the parsed file } or { why } when there is none; stale: older than this run (1000 ms tolerance).
function load(n) {
  const f = path.join(OUT, n + '.json');
  let st;
  try { st = fs.statSync(f); } catch (e) { return { why: 'no result file' }; }
  const x = readJson(f);
  if (!x || typeof x !== 'object' || Array.isArray(x)) return { why: 'unreadable result file' };
  return { x, stale: Number.isFinite(START) && st.mtimeMs < START - 1000 };
}

// The skipped parts of a result: the names in "skippedParts" and every part record {"skipped": reason, "pass": null} inside it
// (dotted paths), each once, with its reason and needs.
function partsOf(x) {
  const found = [];
  const walk = (v, p, depth) => {
    if (!v || typeof v !== 'object' || depth > 64) return;
    if (PT.isPartSkipped(v)) { found.push([p, v]); return; }
    for (const [k, w] of Object.entries(v)) if (!(depth === 0 && k === 'skippedParts')) walk(w, p ? p + '.' + k : k, depth + 1);
  };
  for (const [k, w] of Object.entries(x)) if (k !== 'skippedParts') walk(w, k, 1);
  const out = [];
  const used = new Set();
  const listed = Array.isArray(x.skippedParts) ? x.skippedParts.filter((k) => typeof k === 'string') : [];
  for (const name of listed) {
    const hit = found.find(([p]) => p === name) || found.find(([p]) => p.endsWith('.' + name) && !used.has(p));
    if (hit) used.add(hit[0]);
    out.push({ part: name, reason: hit ? hit[1].skipped : 'not given', needs: hit && Array.isArray(hit[1].needs) ? hit[1].needs : [] });
  }
  for (const [p, rec] of found) if (!used.has(p)) out.push({ part: p, reason: rec.skipped, needs: Array.isArray(rec.needs) ? rec.needs : [] });
  return out;
}

// The state of test n (kind 'test' or 'bench') and its result when it is from this run (or a skipped bench's previous file).
function judge(n, kind) {
  const r = load(n);
  const bench = kind === 'bench';
  if (bench && SKIP_BENCH_RUN && (r.why || r.stale)) return { st: { state: 'skipped', reason: PT.REASONS.skipBench, needs: [] }, x: r.x || null, old: true };
  if (r.why) return { st: { state: 'missing', why: r.why }, x: null };
  if (r.stale) return { st: { state: 'missing', why: 'older than this run (tests/out/run.json started)' }, x: null };
  const x = r.x;
  let st;
  if (x.skipped === true) {                    // a whole-test skip record; an old {"skipped": true, "pass": true} is a skip too, never a pass
    st = { state: 'skipped', reason: typeof x.reason === 'string' ? x.reason : 'not given', needs: Array.isArray(x.needs) ? x.needs : [] };
  } else {
    const parts = partsOf(x);
    const pass = x.pass === undefined && x.summary && typeof x.summary === 'object' ? x.summary.pass : x.pass;   // T4 keeps it in "summary"
    const ok = bench || pass === true;
    st = !ok ? { state: 'fail', why: `pass is ${JSON.stringify(pass)}` } : parts.length ? { state: 'partial' } : { state: 'pass' };
    if (parts.length) st.skippedParts = parts;
  }
  // with the Wizard parts on, a skip for "WIZARD_ROOT not set" cannot be right: it is a failure
  if (WIZARD_RUN && (st.reason === PT.REASONS.wizard || (st.skippedParts || []).some((p) => p.reason === PT.REASONS.wizard))) {
    st.state = 'fail';
    st.why = 'skipped for "WIZARD_ROOT not set", but this run had WIZARD_ROOT set (run.json "wizard": true)';
  }
  return { st, x };
}

// The summary entry of test n: its state first, then the key numbers (view) of its result. A whole-test skip record is shown as
// it is; a view that cannot read the result is recorded (viewError) and fails a test in the state pass or partial.
const RAW = {};
function entry(n, kind, view) {
  const { st, x, old } = judge(n, kind);
  if (x && !old) RAW[n] = x;
  let v = {};
  if (x && x.skipped === true) v = { skipped: true, pass: x.pass === undefined ? null : x.pass };   // reason and needs: from judge()
  else if (x) {
    try { v = view(x) || {}; } catch (e) {
      const msg = String((e && e.message) || e);
      v = { viewError: msg };
      if (st.state === 'pass' || st.state === 'partial') Object.assign(st, { state: 'fail', why: 'summary.js cannot read this result: ' + msg });
    }
  }
  return Object.assign({ state: st.state }, st, v);
}

// A part of a result: shown as {skipped, needs, pass: null} when it is a part record, else through f (x && f(x) as before).
const P = (x, f) => (!x ? x : PT.isPartSkipped(x) ? { skipped: x.skipped, needs: x.needs, pass: null } : f(x));
const dv = (v) => (PT.isPartSkipped(v) ? 'skipped' : v && v.diff);   // the diff of a column, or 'skipped'
const okv = (v) => (PT.isPartSkipped(v) ? 'skipped' : v && v.ok);    // the ok of a part, or 'skipped'
const map = (o, f) => o && Object.fromEntries(Object.entries(o).map(([k, v]) => [k, f(v, k)]));

// pass, complete, verdict and the lists of summary.json, from the states of all entries and the problems (texts; each text once).
function finish(s, allProblems) {
  const problems = [...new Set(allProblems)];
  const failed = [];
  const missing = [];
  const skipped = [];
  for (const [n, e] of Object.entries(s.tests)) {
    const state = e && typeof e === 'object' ? e.state : undefined;
    if (state === 'fail') failed.push(n);
    else if (state !== 'pass' && state !== 'partial' && state !== 'skipped') missing.push(n);
    if (state === 'skipped') skipped.push({ test: n, part: null, reason: e.reason, needs: e.needs || [] });
    if (e && Array.isArray(e.skippedParts)) for (const p of e.skippedParts) skipped.push({ test: n, part: p.part, reason: p.reason, needs: p.needs || [] });
  }
  const reasons = [...new Set(skipped.map((k) => k.reason))].join(', ');
  const incomplete = skipped.length > 0;
  const pass = !failed.length && !missing.length && !problems.length && !(REQUIRE && incomplete);
  const why = [];
  if (failed.length) why.push('failed: ' + failed.join(', '));
  if (missing.length) why.push('missing: ' + missing.join(', '));
  why.push(...problems);
  if (REQUIRE && incomplete) why.push(`incomplete: ${skipped.length} skipped: ${reasons}`);
  Object.assign(s, {
    pass, complete: pass && !incomplete,
    verdict: !pass ? `FAIL (${why.join('; ')})` : incomplete ? `PASSED WITH SKIPS (${skipped.length} skipped: ${reasons})` : 'PASSED (complete)',
    wizard: WIZARD_RUN, requireComplete: REQUIRE, skipped, failed, missing, problems,
  });
  return s;
}

// The problems recorded by the other scripts, without the ones of `from` (each script replaces its own).
const otherProblems = (s, from) => (Array.isArray(s.problems) ? s.problems.filter((p) => typeof p === 'string' && !p.startsWith(from + ': ')) : []);
const fresh = (s) => !!(s && s.made && Number.isFinite(START) && Date.parse(s.made) >= START - 1000);
const write = (s) => PT.writeJson(path.join(OUT, 'summary.json'), s);

// The sha256 of a Wizard input (only with WIZARD_ROOT set; missing = a problem, as for the tests).
function wizardSha(rel, problems) {
  let root;
  try { root = PT.wizardRoot(); } catch (e) { problems.push('summary.js: ' + e.message); return 'error: WIZARD_ROOT is not usable'; }
  if (!root) return 'not used (WIZARD_ROOT not set)';
  try { return sha(PT.need(rel)); } catch (e) { problems.push('summary.js: ' + e.message); return 'missing'; }
}

function main() {
  const problems = runProblems().map((p) => 'summary.js: ' + p);
  const E = (n, f) => entry(n, BENCHES.includes(n) ? 'bench' : 'test', f);
  const BUILD = readJson(path.join(ROOT, '../infer/build/BUILD.json'));
  const s = {
    made: new Date().toISOString(),
    pass: null, complete: null, verdict: null,
    tests: {
      t0_deps: E('t0_deps', (t0) => ({ pass: t0.pass, rsiluF32Coeffs: t0.rsiluF32Coeffs, qsiluConst: t0.qsiluConst, crsqrt: t0.crsqrtVsMathSqrt, crsqrtFaulty: t0.crsqrtWithFaultyMathSqrt })),
      t1_validate: E('t1_validate', (t1) => ({ pass: t1.pass, cases: t1.cases, valid: t1.valid, invalid: t1.invalid, mismatches: t1.mismatches, errorPathsDiffer: t1.errorPathsDiffer, byExpected: t1.byExpected })),
      t3_torch: E('t3_torch', (t3) => ({ pass: t3.pass, structures: t3.structures, outputs: t3.outputs, maxErr: t3.maxErr, mps: t3.mps, emuOutputsNotBitIdentical: t3.emuOutputsNotBitIdentical,
        negativeControls: map(t3.negativeControls, (v) => `${v.caught}/${v.cases}`), pytorch: t3.pytorch,
        epsBound: t3.epsBound, rsiluNoBytecode: t3.rsiluNoBytecode, qsiluNoBytecode: t3.qsiluNoBytecode, qswigluStructures: t3.qswigluStructures,
        rmsStructures: t3.rmsStructures, rmsBias: t3.rmsBias, rmsNegativeControls: map(t3.rmsNegativeControls, (v) => `${v.byOutputs}/${v.cases}`) })),
      t4_wizard: E('t4_wizard', (t4) => ({ pass: t4.summary.pass, files: t4.summary.files, converted: t4.summary.converted, unsupported: t4.summary.unsupported, refused: t4.summary.refused, checked: t4.summary.checked,
        rows: t4.summary.rows, diff: t4.summary.diff, batchDiff: t4.summary.batchDiff, kvRows: t4.summary.kvRows, kvDiff: t4.summary.kvDiff, uRows: t4.summary.uRows, uDiff: t4.summary.uDiff,
        condRows: t4.summary.condRows, condDiff: t4.summary.condDiff, plainMathExp: t4.summary.plain, positions: t4.summary.positions && t4.summary.positions.counts })),
      t4f_swiglu: E('t4f_swiglu', (t4f) => ({ pass: t4f.pass, bid: t4f.bid, play: t4f.play })),
      t4g_ratglu: E('t4g_ratglu', (t4g) => ({ pass: t4g.pass, runsUntouched: t4g.runsUntouched,
        a: P(t4g.a, (a) => ({ pass: a.pass, pairs: a.pairs, ratglu: a.ratglu && { '2/5': a.ratglu['2/5'], '1/3': a.ratglu['1/3'] },
          ratglu02: a.ratglu02 && { '0/2': a.ratglu02['0/2'], '2/5': a.ratglu02['2/5'] }, gateSeedsStatic: a.gateSeedsStatic && a.gateSeedsStatic.pass })),
        b: P(t4g.b, (b) => ({ pass: b.pass, exports: map(b.exports, (v) => (v.ok ? v.ffnKind : 'refused')),
          checkpointsSame: b.checkpoints && Object.values(b.checkpoints).filter((v) => v.sameBinary && v.sameModelId).length,
          refusedCheckpoints: b.refusedCheckpoints && Object.values(b.refusedCheckpoints).filter((v) => v.refused).length,
          logChecks: map(b.logChecks, (v) => (v.ok ? 'accepted' : 'refused')),
          mutantsRefused: b.mutants && `${Object.values(b.mutants).filter((v) => v.refused).length}/${Object.keys(b.mutants).length}`, gateSeeds: b.gateSeeds })),
        c: P(t4g.c, (c) => Object.fromEntries(['pass', 'rt02', 'rt25', 'rt02x', 'rt25x'].map((k) => [k, c[k]]))) })),
      t4c_checkpoint: E('t4c_checkpoint', (t4c) => ({ pass: t4c.pass, pairs: t4c.pairs.length, same: t4c.pairs.filter((p) => p.sameBinary && p.sameModelId).length })),
      t4h_trust_js: E('t4h_trust_js', (t4h) => ({ pass: t4h.pass, checks: map(t4h.checks, (v) => v.marker && v.report) })),
      t6_determinism: E('t6_determinism', (t6) => ({ pass: t6.pass, negativeControls: t6.negativeControls, trace: t6.trace })),
      t7_browser: E('t7_browser', (t7) => t7),
      t8_bench: E('t8_bench', (t8) => ({ passGate: t8.passGate, A: t8.A, B: t8.B, staleNotRunThisTime: staleBench('t8_bench') })),
      t1c_validate: E('t1c_validate', (t1c) => ({ pass: t1c.pass, cases: t1c.cases, mismatches: t1c.mismatches, pathsDifferCvsJs: t1c.pathsDifferCvsJs, pathsDifferCvsPy: t1c.pathsDifferCvsPy,
        valid: t1c.valid, dumpsEqual: t1c.dumpsEqual, modelIdsEqual: t1c.modelIdsEqual, localeSame: t1c.localeSame, localeProbe: t1c.localeProbe })),
      t2_c_vs_js: E('t2_c_vs_js', (t2) => ({ pass: t2.pass, models: t2.models, coverage: t2.coverage && { oddD: t2.coverage.oddD, headDims: t2.coverage.headDims, ffn: t2.coverage.ffn },
        noPragma: t2.noPragma, refused: map(t2.refused, (v) => v.refused), breakSelftest: t2.breakSelftest, cProbeUpToDate: t2.cProbeUpToDate,
        pragmaSameCode: t2.pragmaSameCode,
        variants: map(t2.variants, (v) => ({ values: v.values, diff: v.diff, traces: v.traces, traceDiff: v.traceDiff })),
        breaks: map(t2.breaks, (v) => ({ caught: v.caught, traceDiffCalls: v.traceDiffCalls, outputDiffValues: v.outputDiffValues })),
        lint: t2.lint && t2.lint.pass && t2.lint.negativeCaught })),
      t4b_c_wizard: E('t4b_c_wizard', (t4b) => ({ pass: t4b.pass, nets: t4b.nets, refused: t4b.refused, b: P(t4b.b, (b) => ({ values: b.values, diff: b.diff, traces: b.traces, traceDiff: b.traceDiff })), f: t4b.f,
        d: P(t4b.d, (d) => ({ nets: d.nets, rows: d.rows, diff: d.diff, condRows: d.condRows, condDiff: d.condDiff, meanPoolNotSupported: d.meanPoolNotSupported })), tmp: t4b.tmp })),
      t5_robust: E('t5_robust', (t5) => ({ pass: t5.pass, asan: map(t5.asanRuns, (v) => (PT.isPartSkipped(v) ? 'skipped' : { report: v.report, diff: v.diff })), api: t5.asanApi && t5.asanApi.result,
        fuzz: P(t5.fuzz, (z) => ({ inputs: z.inputs, accepted: z.accepted, codeDiff: z.codeDiff, report: z.report })), leaks: t5.leaks, addon: t5.asanAddon && t5.asanAddon.result,
        addonReport: t5.asanAddon && t5.asanAddon.report,
        nodeReload: P(t5.nodeReload, (r) => ({ loads: r.loads, rssGrowthMB: r.rssGrowthMB, maxArrayBuffersMB: r.maxArrayBuffersMB })),
        rowsRace: P(t5.rowsRace, (r) => ({ pass: r.pass, skipped: r.skipped, outOfRangeStores: r.outOfRangeStores })) })),
      t6c_determinism: E('t6c_determinism', (t6c) => ({ pass: t6c.pass, trace: t6c.trace, workerThreads: t6c.workerThreads, cThreads: t6c.cThreads && t6c.cThreads.length, apiEdges: t6c.apiEdges })),
      t8c_bench: E('t8c_bench', (t8c) => ({ passGate: t8c.passGate, gates: t8c.gates, kv: t8c.kv, mlp: t8c.mlp, staleNotRunThisTime: staleBench('t8c_bench') })),
      t10_gate: E('t10_gate', (t10) => ({ pass: t10.pass, version: t10.version,
        gate: P(t10.gate, (g) => ({ pass: g.pass, pairs: g.pairs, c: map(g.c, (v) => (v.hid ? v.hid.diff + (v.aPrime.diff + v.cPrime.diff) : v)),
          js: g.js.vsRsiluLibGateF32.diff, torch: g.torch && g.torch.hid && { hid: dv(g.torch.hid), aPrime: dv(g.torch.aPrime), cPrime: dv(g.torch.cPrime), trainEagerCpu: dv(g.torch.trainEagerCpu) },
          oldDoubleGate: g.oldDoubleGate, coverage: g.coverage })),
        beforeAfter: P(t10.beforeAfter, (ba) => ({ pass: ba.pass, models: ba.models, byKind: ba.byKind, rswigluAt1_0_0VsNow: ba.manifest.rswigluAt1_0_0VsNow,
          c: map(ba.c, (v) => ({ values: v.values, diff: v.diff })) })),
        negativeControls: map(t10.negativeControls, (v) => (v && v.selftest !== undefined ? { selftest: v.selftest, ffnGroup: v.ffnGroup } : v && v.byVariant ? Object.assign({}, v, { byVariant: undefined }) : v)),
        guard: P(t10.guard, (gd) => ({ pass: gd.pass, js: gd.js, addon: gd.addon, c: gd.c, python: gd.python && { oldRefused: gd.python.oldRefused, newProducer: gd.python.newProducer, pass: gd.python.pass } })) })),
      t11_qswiglu: E('t11_qswiglu', (t11) => ({ pass: t11.pass, version: t11.version,
        gate: P(t11.gate, (g) => ({ pass: g.pass, pairs: g.pairs, c: map(g.c, (v) => (v.hid ? v.hid.diff + v.aPrime.diff + v.cPrime.diff : v)),
          js: g.js.vsQsiluLibGateF32.diff,
          torch: g.torch && g.torch.emu && Object.fromEntries(['aPrime', 'cPrime', 'emu', 'trainEagerCpu', 'trainNaiveCpu', 'rt02Gate'].map((k) => [k, dv(g.torch[k])])),
          rt02: g.torch && g.torch.info && g.torch.info.rt02 && g.torch.info.rt02.sha256, doubleGateDiffers: g.doubleGateDiffers, rswigluGateDiffers: g.rswigluGateDiffers, coverage: g.coverage })),
        beforeAfter: P(t11.beforeAfter, (ba) => ({ pass: ba.pass, models: ba.models, byKind: ba.byKind, old110: ba.old110,
          c: map(ba.c, (v) => ({ values: v.values, diff: v.diff })) })),
        negativeControls: P(t11.negativeControls, (nc) => ({ pass: nc.pass,
          c: Object.fromEntries(['gate_nobarrier_fast', 'gate_nobarrier_fast_port', 'break11', 'gate_nobarrier_off'].map((k) => [k, { selftest: nc[k].selftest, qsiluGroup: nc[k].qsiluGroup }])),
          js: { rounded: nc.jsQsiluF32Rounded, missing: nc.jsQsiluF32Missing, aChanged: nc.jsQsiluAChanged,
            variants: nc.jsQsiluF32Variants.variants, missed: nc.jsQsiluF32Variants.missed, equivalent: nc.jsQsiluF32Variants.equivalentNames } })),
        defaultKind: P(t11.defaultKind, (dk) => ({ pass: dk.pass, singleSource: dk.singleSource, noKindFiles: dk.noKindFiles, schemaDefault: dk.schemaDefault,
          files: dk.files, js: dk.js && dk.js.values, c: map(dk.c, (v) => ({ values: v.values, diff: v.diff })),
          addon: dk.addon && { values: dk.addon.values, diff: dk.addon.diff }, python: dk.python && dk.python.pass })) })),
      // "ref": the version label of the old reference the test compares with (common/tests/ref/<label>)
      t12_mlp: E('t12_mlp', (t12) => ({ pass: t12.pass, ref: t12.ref,
        a: P(t12.a, (a) => ({ pass: a.pass, models: a.models, rows: a.rows, outDiff: a.outDiff, traceDiff: a.traceDiff, batchRowDiff: a.batchRowDiff, paths: a.paths })),
        b: P(t12.b, (b) => ({ pass: b.pass, rows: b.rows, diff: b.diff, batchDiff: b.batchDiff })),
        c: P(t12.c, (c) => ({ pass: c.pass, cases: c.cases, builds: map(c.builds, (v) => v.diff), breaks: map(c.breaks, (v) => ({ caught: v.caught, diff: v.diff })) })),
        d: P(t12.d, (d) => ({ pass: d.pass, variants: map(d.variants, (v) => ({ values: v.values, diff: v.diff, traces: v.traces, traceDiff: v.traceDiff })), breaks: d.breaks, jsNoTrace: d.jsNoTrace })),
        e: P(t12.e, (e) => ({ pass: e.pass, rows: e.rows, diff: e.diff, edges: e.edges && { checks: e.edges.checks, failed: e.edges.failed } })),
        f: P(t12.f, (f) => ({ pass: f.pass, nets: f.nets, rows: f.rows, oldDiff: f.oldDiff, batchDiff: f.batchDiff, nodeDiff: f.nodeDiff, c: map(f.c, (v) => v.diff) })),
        g: t12.g })),
      t13_attn: E('t13_attn', (t13) => ({ pass: t13.pass, version: t13.version, selftest: t13.e && t13.e.selftestAllZero, breakSelftest: t13.breakSelftest,
        a: P(t13.a, (a) => ({ pass: a.pass, coverage: a.coverage, builds: map(a.builds, (v) => v.mode0VsRef + v.mode1VsRef + v.mode0VsMode1Strict),
          breaks: map(a.breaks, (v) => ({ mode0VsRef: v.mode0VsRef, mode1VsRef: v.mode1VsRef, recordsDiff1: v.recordsDiff1, otherDiff1: v.otherDiff1 })) })),
        b: P(t13.b, (b) => ({ pass: b.pass, models: b.models, groups: b.groups, coverage: b.coverage,
          variants: map(b.variants, (v) => ({ values: v.values, diff: v.diff, traces: v.traces, traceDiff: v.traceDiff })), breaks: b.breaks })),
        c: P(t13.c, (c) => ({ pass: c.pass, nets: c.nets, withCand: c.withCand, builds: map(c.builds, (v) => ({ values: v.values, diff: v.diff, traces: v.traces, traceDiff: v.traceDiff })) })),
        d: P(t13.d, (d) => ({ pass: d.pass, models: d.models, dh8: d.dh8, values: d.values, diff: d.diff, traces: d.traces, traceDiff: d.traceDiff })) })),
      t14_qsilu: E('t14_qsilu', (t14) => ({ pass: t14.pass, version: t14.version, ref: t14.ref,
        act: P(t14.act, (act) => ({ pass: act.pass, inputs: act.inputs, js: act.js, c: map(act.c, (v) => (v.y ? v.y.diff + v.z.diff : v)),
          torch: act.torch && act.torch.auto && Object.fromEntries(['auto', 'eager', 'naive', 'ref', 'emuZ', 'f32eagerVsQsiluF32', 'f32naiveVsQsiluF32', 'f32refVsQsiluF32'].map((k) => [k, dv(act.torch[k])])),
          f32TrainingZDiffersFromSpec: act.torch && act.torch.f32TrainingZDiffersFromSpec, coverage: act.coverage })),
        models: P(t14.models, (m) => ({ pass: m.pass, models: m.models, byGroup: m.byGroup, js: m.js && Object.assign({}, m.js, { paths: undefined }),
          c: m.c && { pass: m.c.pass, variants: map(m.c.variants, (v) => ({ values: v.values, diff: v.diff, traces: v.traces, traceDiff: v.traceDiff })), negative: m.c.negative },
          addon: m.addon, torch: m.torch && { pass: m.torch.pass, ordDiff: m.torch.ordDiff, emuBitDiff: m.torch.emuBitDiff, values: m.torch.values, emuGateFail: m.torch.emuGateFail, f32GateFail: m.torch.f32GateFail, train: m.torch.train } })),
        before130: P(t14.before130, (b) => ({ pass: b.pass, js: b.js, c: b.c && Object.fromEntries(Object.entries(b.c).filter(([k]) => k !== 'pass').map(([k, v]) => [k, { values: v.values, diff: v.diff, traceDiff: v.traceDiff }])),
          golden: b.golden, oldReaders: b.oldReaders })),
        negativeControls: P(t14.negativeControls, (nc) => ({ pass: nc.pass, c: map(nc.c, (v) => ({ selftest: v.selftest, qsiludGroup: v.qsiludGroup })),
          cPatched: nc.cPatched, js: nc.js && Object.assign({}, nc.js, { mutants: nc.js.mutants && Object.assign({}, nc.js.mutants, { byVariant: undefined }) }),
          python: nc.python && nc.python.pass })),
        format: P(t14.format, (f) => ({ pass: f.pass, schema: f.schema, versions: f.versions, upToDate: f.upToDate, t1Cases: f.t1Cases })) })),
      t18_rmsnorm: E('t18_rmsnorm', (t18) => ({ pass: t18.pass, version: t18.version, ref: t18.ref,
        a2: P(t18.a2, (a2) => ({ pass: a2.pass, goldenJson: a2.goldenJson && a2.goldenJson.pass, goldenJs: a2.goldenJs && a2.goldenJs.pass,
          goldenC: a2.goldenC && a2.goldenC.pass, t1: a2.t1 && { pass: a2.t1.pass, oldCases: a2.t1.oldCases, verdictKept: a2.t1.verdictKept, three: a2.t1.three, newIds: a2.t1.newIds },
          probe: a2.probe && a2.probe.pass })),
        schema: P(t18.schema, (sc) => ({ pass: sc.pass, tablesEqual: sc.tablesEqual, upToDate: sc.upToDate })),
        kernel: P(t18.kernel, (k) => ({ pass: k.pass, rmsRows: k.rmsRows, lnRows: k.lnRows, refDiff: k.refDiff, sqrtDiff: k.sqrtDiff,
          builds: map(k.builds, (v) => ({ rms: v.rms, ln: v.ln, values: v.values })) })),
        models: P(t18.models, (m) => ({ pass: m.pass, models: m.models, biasOff: m.biasOff, biasOn: m.biasOn,
          builds: map(m.builds, (v) => ({ values: v.values, diff: v.diff, traces: v.traces, traceDiff: v.traceDiff })),
          addon: m.addon && { values: m.addon.values, diff: m.addon.diff, traces: m.addon.traces, traceDiff: m.addon.traceDiff, infoDiff: m.addon.infoDiff },
          threads: m.threads && m.threads.pass })),
        t1rms: P(t18.t1rms, (t) => ({ pass: t.pass, cases: t.cases, valid: t.valid, mismatches: t.mismatches, pathsDiffer: t.pathsDiffer })),
        mutants: P(t18.mutants, (m) => ({ pass: m.pass, nullControlOk: m.nullControlOk, js: map(m.js, (v) => v.caught), c: map(m.c, (v) => v.rmsGroup) })) })),
      t18_rms_py: E('t18_rms_py', (t18py) => ({ pass: t18py.pass, version: t18py.version, a7: t18py.a7 && t18py.a7.pass, fit: t18py.fit && t18py.fit.pass, canon: t18py.canon && t18py.canon.pass })),
      t15_metal_lint: E('t15_metal_lint', (t15ml) => ({ pass: t15ml.pass })),
      t15_reference: E('t15_reference', (t15ref) => ({ pass: t15ref.pass })),
      ts3_block_lint: E('ts3_block_lint', (ts3bl) => ({ pass: ts3bl.pass })),
      t19_site_lint: E('t19_site_lint', (t19lint) => ({ pass: t19lint.pass })),
      t19_default: E('t19_default', (t19) => ({ pass: t19.pass, parts: map(t19.parts, okv) })),
      t20_unpickle: E('t20_unpickle', (t20) => ({ pass: t20.pass, version: t20.version,
        parts: map(t20.parts, okv), failedCases: t20.parts && t20.parts.routes && t20.parts.routes.failed_cases })),
      t21_tanh: E('t21_tanh', (t21) => ({ pass: t21.pass, version: t21.version, ref: t21.ref,
        act: P(t21.act, (act) => ({ pass: act.pass, inputs: act.inputs, js: act.js, c: map(act.c, (v) => (v.y ? v.y.diff + v.z.diff : v)),
          cOtherActs: map(act.cOtherActs, (v) => (v.y ? v.y.diff + v.z.diff : v)),
          torch: act.torch && act.torch.act64 && Object.assign(Object.fromEntries(['act64', 'ref', 'emuZ', 'refStore'].map((k) => [k, dv(act.torch[k])])),
            { act32VsTorchTanh: act.torch.act32VsTorchTanh, bwdVsNumpy: act.torch.bwdVsNumpy, f32TrainingZDiffersFromSpec: act.torch.f32TrainingZDiffersFromSpec }), coverage: act.coverage })),
        models: P(t21.models, (m) => ({ pass: m.pass, models: m.models, byGroup: m.byGroup, js: m.js && Object.assign({}, m.js, { paths: undefined }),
          c: m.c && { pass: m.c.pass, variants: map(m.c.variants, (v) => ({ values: v.values, diff: v.diff, traces: v.traces, traceDiff: v.traceDiff })), negative: m.c.negative },
          addon: m.addon, torch: m.torch && { pass: m.torch.pass, ordDiff: m.torch.ordDiff, emuBitDiff: m.torch.emuBitDiff, values: m.torch.values, emuGateFail: m.torch.emuGateFail, f32GateFail: m.torch.f32GateFail, train: m.torch.train } })),
        before151: P(t21.before151, (b) => ({ pass: b.pass, js: b.js, c: b.c && Object.fromEntries(Object.entries(b.c).filter(([k]) => k !== 'pass').map(([k, v]) => [k, { values: v.values, diff: v.diff, traceDiff: v.traceDiff }])),
          written: b.written && { pass: b.written.pass, jsFiles: b.written.jsFiles, jsDiff: b.written.jsDiff, cOldDiff: b.written.cOld && b.written.cOld.diff },
          torch: b.torch, golden: b.golden, oldReaders: b.oldReaders })),
        negativeControls: P(t21.negativeControls, (nc) => ({ pass: nc.pass, c: map(nc.c, (v) => ({ selftest: v.selftest, tanhGroup: v.tanhGroup })),
          cPatched: nc.cPatched, js: nc.js && Object.assign({}, nc.js, { mutants: nc.js.mutants && Object.assign({}, nc.js.mutants, { byVariant: undefined }) }),
          python: nc.python && nc.python.pass })),
        format: P(t21.format, (f) => ({ pass: f.pass, schema: f.schema, versions: f.versions, cEnums: f.cEnums, upToDate: f.upToDate, t1Cases: f.t1Cases, rtanhJson: f.rtanhJson })) })),
      t22_write_model: E('t22_write_model', (t22) => ({ pass: t22.pass, refused: map(t22.refused, (v) => v.ok), controls: map(t22.controls, (v) => v.ok) })),
    },
    depends: {},
  };
  const t4 = s.tests.t4_wizard;
  s.depends = {
    'common/rsilu/js/rsilu.js': sha(path.join(ROOT, 'rsilu/js/rsilu.js')), 'common/rsilu/python/rsilu.py': sha(path.join(ROOT, 'rsilu/python/rsilu.py')),
    'common/rsilu/coeffs.json': sha(path.join(ROOT, 'rsilu/coeffs.json')), 'infer/exp/js/crexp.js': sha(path.join(ROOT, '../infer/exp/js/crexp.js')), 'infer/exp/c/crexp.h': sha(path.join(ROOT, '../infer/exp/c/crexp.h')),
    'infer/js/tfm.js': sha(path.join(ROOT, '../infer/js/tfm.js')), 'common/spec/schema.json': sha(path.join(ROOT, 'spec/schema.json')),
    'Wizard src/ai.js': t4.state === 'skipped' ? 'not used (t4_wizard skipped)' : RAW.t4_wizard && RAW.t4_wizard.summary ? RAW.t4_wizard.summary.aiSha256 : null,
    'common/rsilu/c/rsilu.h': sha(path.join(ROOT, 'rsilu/c/rsilu.h')), 'common/rsilu/c/qsilu.h': sha(path.join(ROOT, 'rsilu/c/qsilu.h')),
    'common/rsilu/js/qsilu.js': sha(path.join(ROOT, 'rsilu/js/qsilu.js')), 'common/rsilu/python/qsilu.py': sha(path.join(ROOT, 'rsilu/python/qsilu.py')), 'common/rsilu/qsilu.json': sha(path.join(ROOT, 'rsilu/qsilu.json')),
    // Wizard inputs (gate sources of T4g and T11): only with WIZARD_ROOT set, through the helper (a missing one is a failure)
    'runs/v5-tfm-full/ratglu02/lib/rq_gate.py': wizardSha('runs/v5-tfm-full/ratglu02/lib/rq_gate.py', problems),
    'runs/v5-tfm-full/ratglu/lib/rt_gate.py': wizardSha('runs/v5-tfm-full/ratglu/lib/rt_gate.py', problems),
    'runs/v5-tfm-full/gate-seeds/lib/rq_gate.py': wizardSha('runs/v5-tfm-full/gate-seeds/lib/rq_gate.py', problems),
    // 1.6.0: the rtanh library (the MLP's tanh) and T21
    ...Object.fromEntries(['common/rtanh/rtanh.json', 'common/rtanh/c/rtanh.h', 'common/rtanh/js/rtanh.js', 'common/rtanh/python/rtanh.py', 'common/tests/t21_tanh.js',
      'common/tests/lib/t21_torch.py', 'common/tests/lib/rtanh-d-mutants.js'].map((f) => [f, sha(path.join(ROOT, '..', f))])),
    // audit of 2026-12-03: T22
    'train/tests/t22_write_model.py': sha(path.join(ROOT, '../train/tests/t22_write_model.py')),
    ...Object.fromEntries(['train/python/nnx_tfm/__init__.py', 'train/python/nnx_tfm/spec.py', 'train/python/nnx_tfm/io.py', 'train/python/nnx_tfm/model.py', 'train/python/nnx_tfm/wizard.py', 'train/python/nnx_tfm/fit.py',
      'common/spec/golden/golden.json', 'common/tests/t10_before.json', 'common/tests/t10_gate.js', 'common/tests/lib/rsilu-f32-mutants.js', 'common/tests/t3_torch.py', 'common/tests/cases/index.json',
      'common/tests/t11_before.json', 'common/tests/t11_qswiglu.js', 'common/tests/lib/qsilu-f32-mutants.js', 'common/tests/lib/t11_torch.py', 'common/tests/lib/gate-pairs.js', 'infer/tests/lib/t2-models.js', 'infer/tests/t12_mlp.js', 'infer/tests/t13_attn.js',
      'common/tests/t14_qsilu.js', 'common/tests/lib/t14_torch.py', 'common/tests/lib/qsilu-d-mutants.js', 'infer/tests/lib/run-js-seg.js', 'infer/tests/lib/tool-paths.js', 'infer/tests/c/nnx_test.c',
      'common/tests/t18_rmsnorm.js', 'train/tests/t18_rms_py.py', 'common/tools/make-golden.js', 'infer/tools/make-probe.js', 'common/tools/gen-random.js',
      'common/tests/t4g_ratglu.py', 'common/tests/lib/rat_orig.py', 'common/tests/lib/rat_import.py', 'common/wizard/net-list.js',
      'train/tools/dump-wizard-net.js', 'train/tests/t4h_trust_js.py',
      'train/python/nnx_tfm/metal/plan.py', 'train/tests/t19_default.py', 'train/tests/t19_site_lint.py', 'train/tests/t19_sites.tsv', 'train/tests/t20_unpickle.py'].map((f) => [f, sha(path.join(ROOT, '..', f))])),
    ...Object.fromEntries(['infer/c/nnx_tfm.h', 'infer/c/nnx_internal.h', 'infer/c/nnx_schema.h', 'infer/c/nnx_golden.h', 'infer/c/nnx_probe.h', 'infer/c/nnx_json.c', 'infer/c/nnx_util.c', 'infer/c/nnx_spec.c', 'infer/c/nnx_load.c', 'infer/c/nnx_fwd.c',
      'infer/c/nnx_selftest.c', 'infer/node/nnx_tfm_node.c', 'infer/node/index.js'].map((f) => [f, sha(path.join(ROOT, '..', f))])),
    'infer/build/nnx_tfm.node': BUILD && BUILD.addons && BUILD.addons.prod ? BUILD.addons.prod.sha256 : null,
    'runs/native-fwd/build/native_fwd.node': wizardSha('runs/native-fwd/build/native_fwd.node', problems),
    // the reference files of old versions (common/tests/ref) the tests of this run compared with
    'common/tests/ref/MANIFEST.tsv': sha(path.join(ROOT, 'tests/ref/MANIFEST.tsv')),
  };
  finish(s, problems);
  write(s);
  for (const p of s.problems) console.error(p);
  console.log(JSON.stringify({ pass: s.pass, complete: s.complete, tests: Object.fromEntries(Object.entries(s.tests).map(([k, v]) => [k, v.state])) }));
  console.log('summary: ' + s.verdict);
  process.exitCode = s.pass ? 0 : 1;
}

// The last step of run_all.sh: T23 (the guard) and the exit statuses of the steps join the verdict; prints "VERDICT: ...".
function final() {
  let s = J('summary');
  const problems = [];
  if (!s || typeof s !== 'object' || !s.tests || typeof s.tests !== 'object') {
    s = { made: null, pass: null, complete: null, verdict: null, tests: {}, depends: {} };
    problems.push('run_all.sh: tests/out/summary.json is missing or unreadable (summary.js failed)');
  } else {
    problems.push(...otherProblems(s, 'run_all.sh'));
    if (!fresh(s)) problems.push('run_all.sh: tests/out/summary.json is older than this run (summary.js failed before writing it)');
  }
  s.tests.t23_portable = entry('t23_portable', 'test', (t) => ({ pass: t.pass, mode: t.mode, files: t.files, hits: t.hits, byPattern: t.byPattern }));
  // summary_t9.js adds these; without them it failed before writing (run_all.sh only counts its exit code)
  for (const n of ['t9_fit_cpu', 't9_fit_mps', 't9_fit_bench']) {
    if (!s.tests[n]) problems.push(`run_all.sh: summary.json has no ${n} entry (summary_t9.js failed before writing it)`);
  }
  const names = (v) => (v || '').split(/\s+/).filter(Boolean);
  const steps = { failed: names(process.env.STEPS_FAILED), skipped: names(process.env.STEPS_SKIPPED) };
  for (const n of steps.failed) {
    const e = s.tests[n];
    if (!e) problems.push(`run_all.sh: step ${n} failed (tests/out/${n}.log)`);
    else if (e.state !== 'fail' && e.state !== 'missing') Object.assign(e, { state: 'fail', why: `the step failed (tests/out/${n}.log)` });
  }
  for (const n of steps.skipped) {
    const e = s.tests[n];
    if (!e) problems.push(`run_all.sh: step ${n} exited 77 (skipped), but it has no result file to hold a skip record`);
    else if (e.state === 'pass' || e.state === 'partial') Object.assign(e, { state: 'fail', why: 'the step exited 77 (skipped), but its result is not a skip record' });
  }
  s.steps = steps;
  finish(s, problems);
  write(s);
  for (const p of s.problems) console.error(p);
  console.log('VERDICT: ' + s.verdict);
  process.exitCode = s.pass ? 0 : 1;
}

module.exports = { OUT, RUN, START, REQUIRE, WIZARD_RUN, J, sha, load, judge, entry, partsOf, staleBench, finish, otherProblems, fresh, write };
if (require.main === module) { if (process.argv.includes('--final')) final(); else main(); }
