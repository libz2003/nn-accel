#!/bin/bash
# Runs every test and benchmark of exp/; outputs in tests/out/*.json, summary in tests/out/summary.json.
# Needs: clang, node, a python with numpy, mpmath, gmpy2 (MPFR, second reference).
#   PY=/path/to/python3 tests/run_all.sh      (default: python3 on PATH)
#   REF_WORKERS=8 PAR_JOBS=6                   (reference workers / parallel C checks; all under nice -n 10)
#   SEARCH_LOG2=30 SEARCH_WORKERS=8            (directed search for the fast path's largest error: 8 x 2^30 samples per
#                                               variant reproduce the README numbers; SEARCH_LOG2=26 is 16 times quicker)
#   ONLY_FASTEXPF=1                            (only the fastexpf tests; the summary marks the other results as
#                                               "kept (not rerun)" with their old pass value, and "only_fastexpf": true)
#   SKIP_BENCH=1                               (no timing: bench_c / bench_gate / bench_js / fastexpf_bench; run_bench.py
#                                               also writes accurate_rate and other_exp, which are skipped with it)
#   THREADS=8                                  (fastexpf sweep and parity builds: threads per run)
# About 20 minutes on an M5 Pro with other jobs running (the directed search alone about 8), plus about 22 for fastexpf
# (ONLY_FASTEXPF=1 SKIP_BENCH=1: 22 minutes, almost all in fastexpf_parity.py: 22 builds x 2^32 inputs, the -O0 and
# Rosetta 2 builds slowest; PARITY_STEP=16 is about 16 times quicker but then checks only every 16th input).
# Exit status: 0 only if summary.json's all_passed is true; a test of this run whose output file is older than the run (it died
# before writing it) counts as failed ("stale"). Each test step exits 1 when its verdict is a failure (also when run alone); this
# script goes on, the summary is still written, and a step that exited non-zero counts as failed even if its output file says
# passed (it crashed after writing it). The benchmarks have no verdict (their exit status does not depend on the timings), but
# run_bench.py fails the run when it exits non-zero (key bench_c; it stops when a required input is missing: the fdlibm header
# with WIZARD_ROOT set, or NF_EXP_H). The other benchmark steps are not checked: a failed one only prints no "done" line.
# The summary's last line (and summary.json "skipped") says what this run skipped: the benchmarks with SKIP_BENCH=1, and the fdlibm
# column of bench_c / other_exp without WIZARD_ROOT (run_bench.py; NF_EXP_H can name the header instead). Skips do not fail the run.
# tests/summary_check.py checks this summary step on fake output folders and this script on a fake test folder of stubs (no real
# test is run; a few seconds).
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export PY="${PY:-python3}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${T}/build" "${T}/out" "${T}/../tmp"
export TMPDIR="$(cd "${T}/../tmp" && pwd -P)"
START="$(date +%s)"
N="nice -n 10"
ARCH="-mcpu=native"; [[ "$(uname -m)" == "x86_64" ]] && ARCH="-march=native"
FAILED=""  # "name=status" of every test step that exited non-zero (a failed verdict or a crash); the summary reads it
failed() { FAILED="${FAILED} $1=$2"; }
# The summary is written when this script ends: after the last step, and also when a step that is not a test step (a build, the
# inputs, the dumps a test reads) stops it under set -e, so it never ends without one; the exit status is then that step's (not 0).
summary() {
"${PY}" - "${T}/out" "${ONLY_FASTEXPF:-0}" "${START}" "${FAILED}" <<'PYEOF'
import json, os, sys
o = sys.argv[1]
only = sys.argv[2] == "1"
start = float(sys.argv[3])
exits = dict(x.split("=") for x in sys.argv[4].split())  # the test steps that exited non-zero: name -> exit status
S = {}
for f in ("generated", "parity", "js_global", "nan_controls", "hard_cases", "fast_error", "fast_error_search",
          "fastexpf_generated", "fastexpf_sweep", "fastexpf_fma", "fastexpf_js", "fastexpf_js_all", "fastexpf_pyref",
          "fastexpf_parity"):
    p = os.path.join(o, f + ".json")
    kept = only and not f.startswith("fastexpf")
    if not os.path.exists(p):
        v = "not run"
    elif not kept and os.path.getmtime(p) < start:
        v = "stale (not written by this run)"
    else:
        try:
            v = json.load(open(p)).get("passed")
        except (OSError, ValueError, AttributeError):  # empty or cut short: the step died while writing it
            v = "unreadable output"
    if not kept and f in exits and v is True:  # exited non-zero after writing passed (a crash at the end): failed
        v = f"exit {exits[f]} (its output says passed)"
    if kept:
        v = f"kept (not rerun): passed={v}"
    S[f] = v
# run_bench.py has no verdict, but it stops when a required input is missing (WIZARD_ROOT set: the fdlibm header): a failure
if "bench_c" in exits:
    S["bench_c"] = f"exit {exits['bench_c']} (run_bench.py: see its error above)"
S["only_fastexpf"] = only
S["all_passed"] = all(v is True or v == "kept (not rerun): passed=True" for k, v in S.items() if k != "only_fastexpf")
S["exit_status"] = exits  # of the test steps that exited non-zero (a failed verdict or a crash)
# what this run skipped (not a failure), as skip records {"skipped": reason, "needs", "pass": null}: the parts that the benchmarks of
# this run recorded as skipped (the fdlibm column without WIZARD_ROOT), and the benchmarks themselves with SKIP_BENCH=1
skipped = {}
for f in ("bench_c", "other_exp"):
    p = os.path.join(o, f + ".json")
    if os.path.exists(p) and os.path.getmtime(p) >= start:
        try:
            d = json.load(open(p))
            skipped.update({f + "." + k: d[k] for k in d.get("skippedParts", [])})
        except (OSError, ValueError, AttributeError, KeyError, TypeError):
            pass
if os.environ.get("SKIP_BENCH", "0") == "1":
    for f in ([] if only else ["bench_c", "accurate_rate", "other_exp", "bench_gate", "bench_js"]) + ["fastexpf_bench_c", "fastexpf_bench_js"]:
        skipped[f] = {"skipped": "SKIP_BENCH", "needs": [], "pass": None}
S["skipped"] = skipped
S["skippedParts"] = list(skipped)
json.dump(S, open(os.path.join(o, "summary.json"), "w"), indent=1)
print(json.dumps(S))
by = {}
for k, v in skipped.items():
    by.setdefault(v.get("skipped") if isinstance(v, dict) else str(v), []).append(k)
print("skipped: " + ("; ".join(f"{r}: {', '.join(ks)}" for r, ks in by.items()) or "nothing"))
sys.exit(0 if S["all_passed"] else 1)
PYEOF
}
on_exit() { local st=$?; trap - EXIT; summary || { [[ ${st} != 0 ]] || st=1; }; exit "${st}"; }
trap on_exit EXIT
if [[ "${ONLY_FASTEXPF:-0}" != 1 ]]; then
${N} "${PY}" -B "${T}/check_generated.py" > /dev/null && echo "generated: done" || failed generated $?
${N} "${PY}" -B "${T}/gen_inputs.py"
${N} "${PY}" -B "${T}/refs.py" "${T}/build/inputs.bin"
${N} "${PY}" -B "${T}/run_parity.py" | tail -1 || failed parity $?
${N} node "${T}/js_global_check.js" > /dev/null && echo "js_global: done" || failed js_global $?
${N} "${PY}" -B "${T}/nan_controls.py" > /dev/null && echo "nan_controls: done" || failed nan_controls $?
${N} "${PY}" -B "${T}/hard_cases.py" "${T}/build/c_check_o3_off" "${T}/build/c_check_o3_no_fma" "${T}/build/c_check_o3_test_ambig" || failed hard_cases $?
for v in fma nofma; do
  extra=""; [[ "${v}" == nofma ]] && extra="-DCREXP_NO_FMA"
  clang -std=c11 -O3 -Wall -Wextra -Werror ${extra} -o "${T}/build/fast_err_${v}" "${T}/fast_err.c" -lm
  ${N} "${T}/build/fast_err_${v}" "${T}/build/inputs.bin" 8 "${T}/build/fe_${v}_main.bin" > /dev/null
  ${N} "${T}/build/fast_err_${v}" "${T}/build/hard.bin" 1 "${T}/build/fe_${v}_hard.bin" > /dev/null
done
${N} "${PY}" -B "${T}/fast_err.py" fma_main="${T}/build/fe_fma_main.bin" fma_hard="${T}/build/fe_fma_hard.bin" \
  nofma_main="${T}/build/fe_nofma_main.bin" nofma_hard="${T}/build/fe_nofma_hard.bin" > /dev/null && echo "fast_error: done" || failed fast_error $?
rm -f "${T}"/build/fe_*.bin
for v in fma nofma; do
  extra=""; [[ "${v}" == nofma ]] && extra="-DCREXP_NO_FMA"
  clang -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror ${extra} -o "${T}/build/fast_err_search_${v}" "${T}/fast_err_search.c" -lm
done
"${PY}" -B "${T}/fast_err_search.py" | tail -1 && echo "fast_error_search: done" || failed fast_error_search $?
if [[ "${SKIP_BENCH:-0}" != 1 ]]; then
${N} "${PY}" -B "${T}/run_bench.py" > /dev/null && echo "bench_c, accurate_rate, other_exp: done" || failed bench_c $?
"${PY}" -B "${T}/bench_gate.py" > /dev/null && echo "bench_gate: done"
${N} node "${T}/bench_js.js" > /dev/null && echo "bench_js: done"
fi
fi
# ---- fastexpf (float32, not correctly rounded): constants, exhaustive sweep, fma emulation, JS, exact model, compile flags
${N} "${PY}" -B "${T}/fastexpf_check_generated.py" > /dev/null && echo "fastexpf_generated: done" || failed fastexpf_generated $?
"${PY}" -B "${T}/fastexpf_sweep.py" | tail -c 400 && echo "fastexpf_sweep: done" || failed fastexpf_sweep $?
clang -std=c11 -O3 ${ARCH} -ffp-contract=off -Wall -Wextra -Werror -o "${T}/build/fastexpf_fma_check" "${T}/fastexpf_fma_check.c" -lm
${N} "${T}/build/fastexpf_fma_check" 20000000 "${T}/build/fastexpf_fma_js.bin" 300000 > "${T}/out/fastexpf_fma.json" && echo "fastexpf_fma: done" || failed fastexpf_fma $?
${N} "${T}/build/fastexpf_check" dump "${T}/build/fastexpf_in.bin" "${T}/build/fastexpf_out.bin" > /dev/null
${N} node "${T}/fastexpf_js_check.js" "${T}/build/fastexpf_in.bin" "${T}/build/fastexpf_out.bin" "${T}/build/fastexpf_fma_js.bin" > /dev/null && echo "fastexpf_js: done" || failed fastexpf_js $?
${N} "${T}/build/fastexpf_check" chunkhash "${THREADS:-8}" > "${T}/build/fastexpf_chunkhash.json"
THREADS="${THREADS:-8}" ${N} node "${T}/fastexpf_js_all.js" "${T}/build/fastexpf_chunkhash.json" > /dev/null && echo "fastexpf_js_all: done" || failed fastexpf_js_all $?
${N} "${PY}" -B "${T}/fastexpf_pyref.py" "${T}/build/fastexpf_in.bin" "${T}/build/fastexpf_out.bin" > /dev/null && echo "fastexpf_pyref: done" || failed fastexpf_pyref $?
"${PY}" -B "${T}/fastexpf_parity.py" | tail -1 && echo "fastexpf_parity: done" || failed fastexpf_parity $?
if [[ "${SKIP_BENCH:-0}" != 1 ]]; then
  clang -std=c11 -O3 ${ARCH} -ffp-contract=off -Wall -Wextra -Werror -o "${T}/build/fastexpf_bench" "${T}/fastexpf_bench.c" -lm
  "${T}/build/fastexpf_bench" 31 > "${T}/out/fastexpf_bench_c.json" && echo "fastexpf_bench_c: done"
  node "${T}/fastexpf_bench.js" > /dev/null && echo "fastexpf_bench_js: done"
fi
true  # the end of the steps: the exit status is the summary's (on_exit), not that of the last benchmark
