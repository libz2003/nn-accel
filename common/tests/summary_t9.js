// Adds the T9 results (training loop, train/python/nnx_tfm/fit.py) to tests/out/summary.json (run after summary.js; it does not touch the
// other entries), records the sha256 of fit.py and recomputes the verdict (the states and rules of summary.js). Exit code 1 if a T9
// result failed or is missing (older than this run counts as missing; with REQUIRE_COMPLETE=1 a skipped T9 test fails too); a skipped
// T9 test (t9_fit_mps or t9_fit_bench with SKIP_MPS or without an MPS device) is "skipped", never a pass. summary.json's pass becomes
// false, with summaryStale: true, when tests/out/run.json has a start time and summary.json is older than it, or is missing or has
// no readable `made`: summary.js then failed before writing it, so its entries are the previous run's or there are none (since
// 2026-11-26; the exit code still counts T9 only, run_all.sh counts summary.js's).
'use strict';
const path = require('path');
const L = require('./summary.js');
const ROOT = path.resolve(__dirname, '..');
const s0 = L.J('summary');
const s = s0 && typeof s0 === 'object' && s0.tests && typeof s0.tests === 'object' ? s0 : { tests: {}, depends: {} };
if (!s.depends || typeof s.depends !== 'object') s.depends = {};
const checks = (r) => r && r.checks && { passed: r.checks.filter((c) => c.ok).length, total: r.checks.length, failed: r.checks.filter((c) => !c.ok).map((c) => c.name) };
s.tests.t9_fit_cpu = L.entry('t9_fit_cpu', 'test', (cpu) => ({ pass: cpu.pass, checks: checks(cpu),
  e2e: cpu.e2e && { bestValLoss: cpu.e2e.best_val_loss, threshold: cpu.e2e.threshold, jsEmuErr: cpu.e2e.js_emu_err }, seconds: cpu.seconds_total }));
s.tests.t9_fit_mps = L.entry('t9_fit_mps', 'test', (mps) => ({ pass: mps.pass, checks: checks(mps), resumeBitwise: mps.s1_resume && mps.s1_resume.bitwise,
  seconds: mps.seconds_total }));
s.tests.t9_fit_bench = L.entry('t9_fit_bench', 'bench', (bench) => ({ msPerStep: bench.ms_per_step_median, speedup: bench.speedup, rounds: bench.rounds, noisy: bench.noisy,
  staleNotRunThisTime: L.staleBench('t9_fit_bench') }));
s.depends['train/python/nnx_tfm/fit.py'] = L.sha(path.join(ROOT, '../train/python/nnx_tfm/fit.py'));
const states = ['t9_fit_cpu', 't9_fit_mps', 't9_fit_bench'].map((n) => s.tests[n].state);
const t9ok = states.every((st) => st === 'pass' || st === 'partial' || st === 'skipped') && !(L.REQUIRE && states.some((st) => st !== 'pass'));
// summary.json older than this run (1000 ms tolerance, as the result files), missing or without a readable made: summary.js failed
// before writing it; its entries are the previous run's (or there are none)
const summaryStale = !!(Number.isFinite(L.START) && !L.fresh(s));
if (summaryStale) s.summaryStale = true; else delete s.summaryStale;
const problems = L.otherProblems(s, 'summary_t9.js');
if (summaryStale) problems.push('summary_t9.js: tests/out/summary.json is older than this run (summary.js failed before writing it)');
L.finish(s, problems);
L.write(s);
console.log(JSON.stringify({ t9_fit_cpu: s.tests.t9_fit_cpu.state, t9_fit_mps: s.tests.t9_fit_mps.state, t9_fit_bench: s.tests.t9_fit_bench.state, pass: s.pass,
  ...(summaryStale ? { summaryStale: true } : {}) }));
console.log('summary: ' + s.verdict);
process.exitCode = t9ok ? 0 : 1;
