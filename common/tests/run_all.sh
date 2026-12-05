#!/bin/bash
# All nnx-tfm tests (DESIGN.md §8): T0, T1 (Python / JS / C), T2 (C = JS), T3, T4 (JS vs ai.js; C vs JS, native-fwd; SwiGLU, RT02 / RT25),
# T4f, T4g (the rational-gate A/B nets through the converter), T4c, T4h (the converter runs a .js net only with --trust-js; audit of 2026-12-03),
# T5 (ASan / UBSan, fuzz, leaks), T6 (JS and native), T7, T8 (JS and C), T9 (training loop fit.py), T10 (the float32 rswiglu gate of 1.1.0),
# T11 (the qswiglu FFN and the default ffn.kind of 1.2.0), T12 (the JS MLP zero skip and the multi-row MLP call), T13 (the dh = 8
# two-row attention kernel of the C forward passes), T14 (the MLP activation qsilu of 1.4.0), T18 (RMSNorm in the file format and the
# readers, 1.5.0). Since 1.5.0 (step 4): T15 lint / reference and the blocked-sum lint of the Metal block (CPU only), T19 (the
# default block backend; the construction-site lint). 1.5.1: T20 (whole models unpickled in a new process: the gate libraries, the
# public exact helpers, the first gate load from several threads at once; MPS parts without SKIP_MPS). 1.6.0: T21 (the MLP activation
# tanh: the rtanh library's RTanh in C, JS and PyTorch, before / after the 1.5.1 tree, negative controls). Audit of 2026-12-03:
# T22 (write_model with overwrite=False refuses before it writes anything). T23 (after the summaries): no file of the repository
# names the machine or the person that ran the tests (paths, login, e-mail addresses, tokens).
# Runs on macOS on Apple silicon only (Darwin arm64); elsewhere it stops at once with exit code 2.
# Wizard parts: only the environment variable WIZARD_ROOT (the absolute path of the Wizard project) switches them on. Set: every Wizard
# input is required and a missing one fails. Not set: the tests and parts that need the Wizard project are skipped and say so.
# Step lines: "ok" (exit 0), "SKIP" (exit 77: the test wrote a skip record) or "FAIL" (any other exit status).
# Results: common/tests/out/*.json, summary.json (the state of every test, the skipped tests and parts with their reasons, the verdict).
# The last line is the verdict: "VERDICT: PASSED (complete)", "VERDICT: PASSED WITH SKIPS (<n> skipped: <reasons>)" or "VERDICT: FAIL (...)".
# Exit code: 0 = nothing failed (complete, or passed with skips), 1 = a failure (a step, summary.js, summary_t9.js or T23), 2 = cannot
# run here (wrong platform). REQUIRE_COMPLETE=1: any skip is a failure ("VERDICT: FAIL (incomplete: ...)", exit 1). On a failure the
# tmp clean-up at the end is skipped.
#   PY=/path/to/python3 (torch, numpy)   SKIP_MPS=1 (no MPS check)   SKIP_COMPILE=1 (no torch.compile smoke)   T4_WORKERS=8   C_WORKERS=6
#   SKIP_BENCH=1: no speed benchmarks (T8 JS / C, T9 bench); their tests/out files are then the previous run's (summary.json shows them
#   as skipped)
#   TMPDIR: at most 60 characters (torch's socket path below it must stay under macOS's 104-byte limit, else T20 fails); a longer one
#   gets a warning line
# CPU work runs under nice -n 10, at most T4_WORKERS / C_WORKERS processes. bash (not zsh). Takes ~21 minutes in full (2026-11-25).
# Temporary files (review R9): t2, t4b and t5 delete their large outputs as they go and remove their tmp/ directory when they pass;
# at the end of a passing run the caches common/tmp/t4 (converted nets) and common/tmp/positions (self-play positions) are left, plus the five
# tfm.js variant copies T6 and T8 rewrite each run (infer/tmp/tfm-lnOrder.js, tfm-uBiasLast.js, common/tmp/tfm-bench-{nohooks,mathsqrt,mathexp}.js)
# and T21's common/tmp/t21 (T21 deletes only tmp/t21/v151, which each run empties and fills again from tests/ref/1.5.1; it overwrites
# its other files each run and truncates its large outputs to 0 bytes).
set -u
if [ "$(uname -s 2>/dev/null)" != Darwin ] || [ "$(uname -m 2>/dev/null)" != arm64 ]; then
  echo "run_all.sh: these tests run only on macOS on Apple silicon (Darwin arm64), not on $(uname -s 2>/dev/null) $(uname -m 2>/dev/null)"
  exit 2
fi
tmpdir=${TMPDIR:-}
if [ ${#tmpdir} -gt 60 ]; then
  echo "warning: TMPDIR is ${#tmpdir} characters long (more than 60): torch's socket path below it can pass macOS's 104-byte limit and T20 then fails; use a shorter TMPDIR"
fi
if [ -n "${WIZARD_ROOT:-}" ]; then wizard=true; mode="Wizard parts: on (WIZARD_ROOT is set; every Wizard input is required)"
else wizard=false; mode="Wizard parts: off (WIZARD_ROOT is not set; the tests and parts that need the Wizard project are skipped)"; fi
if [ -n "${REQUIRE_COMPLETE:-}" ] && [ "${REQUIRE_COMPLETE}" != 0 ]; then mode="$mode; REQUIRE_COMPLETE: any skip fails"; fi
echo "$mode"
cd "$(dirname "$0")/.."
PY=${PY:-python3}
OUT=tests/out
mkdir -p "$OUT"
export PYTHONDONTWRITEBYTECODE=1
# tests/out/run.json: when this run started, whether it skipped the benchmarks and whether the Wizard parts were on. summary.js counts
# a result file older than this start as missing (the test died before writing; so a later "node tests/summary.js" alone cannot make
# old results look current) and a skip for "WIZARD_ROOT not set" in a run with "wizard": true as a failure
printf '{"started":"%s","skipBench":%s,"wizard":%s}\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$([ -n "${SKIP_BENCH:-}" ] && echo true || echo false)" "$wizard" > "$OUT/run.json"
fail=0
failed=""
skipped=""
run() {
  local name=$1; shift
  local t0=$SECONDS st why
  nice -n 10 "$@" > "$OUT/$name.log" 2>&1
  st=$?
  if [ $st = 0 ]; then echo "ok    $name ($((SECONDS - t0)) s)"
  elif [ $st = 77 ]; then
    why=$(sed -n 's/^SKIP [^:]*: //p' "$OUT/$name.log" | tail -n 1)
    echo "SKIP  $name ($((SECONDS - t0)) s: ${why:-see $OUT/$name.log})"; skipped="$skipped $name"
  else echo "FAIL  $name ($((SECONDS - t0)) s, exit $st, see $OUT/$name.log)"; failed="$failed $name"; fail=1; fi
}
run t0_deps node ../infer/tests/t0_deps.js
run c_build bash -c 'node ../infer/tools/make-probe.js --check && bash ../infer/tests/c/build.sh all unsafe nopragma breaks gate mb asan asan_trace asan_port && { arch -x86_64 /usr/bin/true 2>/dev/null && bash ../infer/tests/c/build.sh x86 || true; } && bash ../infer/node/build.sh'
run t1_cases "$PY" -B tests/t1_cases.py
run t1_validate "$PY" -B tests/t1_validate.py
run t1c_validate env PY="$PY" node tests/t1c_validate.js
run t2_c_vs_js node ../infer/tests/t2_c_vs_js.js --workers "${C_WORKERS:-6}" --skip-build
run t3_torch "$PY" -B tests/t3_torch.py
run t4_wizard env PY="$PY" node tests/t4_wizard.js --workers "${T4_WORKERS:-8}"
run t4b_c_wizard env PY="$PY" node tests/t4b_c_wizard.js --workers "${C_WORKERS:-6}"
run t4f_swiglu "$PY" -B tests/t4f_swiglu.py
run t4g_ratglu "$PY" -B tests/t4g_ratglu.py
run t4c_checkpoint "$PY" -B ../train/tests/t4c_checkpoint.py
run t4h_trust_js "$PY" -B ../train/tests/t4h_trust_js.py   # audit of 2026-12-03: .js nets only with --trust-js (CPU, about 2 s)
run t5_robust node --expose-gc ../infer/tests/t5_robust.js
run t6_determinism node --expose-gc ../infer/tests/t6_determinism.js
run t6c_determinism node --expose-gc ../infer/tests/t6c_determinism.js
run t7_browser node ../infer/tests/t7_browser.js
run t10_gate env PY="$PY" node tests/t10_gate.js --workers "${C_WORKERS:-6}" --skip-build
run t11_qswiglu env PY="$PY" node tests/t11_qswiglu.js --workers "${C_WORKERS:-6}"
run t12_mlp node ../infer/tests/t12_mlp.js --workers "${C_WORKERS:-6}"
run t13_attn node ../infer/tests/t13_attn.js --workers "${C_WORKERS:-6}" --skip-build
run t14_qsilu env PY="$PY" node tests/t14_qsilu.js --workers "${C_WORKERS:-6}"
run t21_tanh env PY="$PY" node tests/t21_tanh.js --workers "${C_WORKERS:-6}"   # 1.6.0: the MLP activation tanh
run t18_rmsnorm env PY="$PY" node tests/t18_rmsnorm.js --workers "${C_WORKERS:-6}"
run t18_rms_py "$PY" -B ../train/tests/t18_rms_py.py
# step 4 (1.5.0): the Metal block's CPU checks, the default block backend (T19) and the construction-site lint (B5);
# all CPU only, no seed argument
run t15_metal_lint "$PY" -B ../train/tests/t15_metal_lint.py
run t15_reference "$PY" -B ../train/tests/t15_reference.py
run ts3_block_lint "$PY" -B ../train/tests/ts3_block_lint.py --out "$OUT/ts3_block_lint.json"
run t19_site_lint "$PY" -B ../train/tests/t19_site_lint.py
run t19_default "$PY" -B ../train/tests/t19_default.py
# 1.5.1: models unpickled in a new process, the first gate load from several threads (T20; CPU parts ~26 s; MPS parts
# ~14 s, after the CPU parts, skipped with SKIP_MPS=1; ~40 s in all, 2026-11-25)
run t20_unpickle "$PY" -B ../train/tests/t20_unpickle.py
# audit of 2026-12-03: write_model's refusal (overwrite=False) leaves the folder unchanged (T22; CPU, about a second)
run t22_write_model "$PY" -B ../train/tests/t22_write_model.py
if [ -z "${SKIP_BENCH:-}" ]; then
run t8_bench env PY="$PY" node tests/t8_bench.js
run t8c_bench node ../infer/tests/t8c_bench.js 7
fi
# T9: the training loop train/python/nnx_tfm/fit.py (CPU part ~2.5 min; MPS part ~1 min and the speed bench <= 3 min, both skipped with SKIP_MPS=1)
run t9_fit_cpu "$PY" -B tests/t9_fit_cpu.py
run t9_fit_mps "$PY" -B ../train/tests/t9_fit_mps.py
if [ -z "${SKIP_BENCH:-}" ]; then run t9_fit_bench "$PY" -B ../train/tests/t9_fit_bench.py; fi
node tests/summary.js || fail=1   # exit code 1 when summary.json's pass is false or summary.js fails (1.5.1 final check B2-7)
node tests/summary_t9.js || fail=1   # exit code 1 when a T9 result is missing or failed (review F7)
run t23_portable node tests/t23_portable.js   # the guard, after the summaries (it scans summary.json too)
# the verdict: summary.json with T23 and the exit statuses of the steps (a step that exited 77 must have written a skip record);
# its last line is "VERDICT: ...", and a FAIL verdict (or none) makes the exit code 1
verdict=$(STEPS_FAILED="$failed" STEPS_SKIPPED="$skipped" node tests/summary.js --final | tail -n 1)
case "$verdict" in
  "VERDICT: "*) ;;
  *) verdict="VERDICT: FAIL (summary.js --final gave no verdict)"; fail=1 ;;
esac
case "$verdict" in "VERDICT: FAIL"*) fail=1 ;; esac
if [ $fail != 0 ]; then case "$verdict" in "VERDICT: PASSED"*) verdict="VERDICT: FAIL (a step or a summary script above failed)" ;; esac; fi
if [ $fail = 0 ]; then rm -rf tmp/t3 ../train/tmp/t4c tmp/t4f tmp/t4g ../infer/tmp/t6c tmp/t8 tmp/t10 tmp/t11 ../infer/tmp/t12 ../infer/tmp/t13 tmp/t14 ../train/tmp/t19 ../train/tmp/t20 tmp/t18 ../train/tmp/t18py; fi
if [ $fail = 0 ]; then rm -rf ../train/tmp/t9; fi
for d in tmp ../infer/tmp ../train/tmp; do echo "${d}: $(du -sh "${d}" 2>/dev/null | cut -f1) left ($(ls "${d}" 2>/dev/null | tr '\n' ' '))"; done
echo "$verdict"
exit $fail
