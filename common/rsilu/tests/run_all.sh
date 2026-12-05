#!/bin/bash
# Runs every test and benchmark (RSiLU and QSiLU); outputs in tests/out/*.json (QSiLU: tests/out/q_*.json), summary in
# tests/out/summary.json.
# Needs: clang, node, a python with torch (>= 2.4; MPS parts are skipped without MPS), numpy, mpmath; common/tests/lib/portable.py.
#   PY=/path/to/python3 tests/run_all.sh          (default: python3 on PATH)
#   SKIP_MPS=1 tests/run_all.sh                    (no MPS tests / benchmarks; the MPS cases of the compile tests are skipped)
#   SKIP_BENCH=1 tests/run_all.sh                  (no timing at all: C, JS, MPS and PyTorch CPU benchmarks are skipped; tests only)
#   ONLY=rsilu | ONLY=qsilu tests/run_all.sh       (only that function's tests; the summary still lists every output found)
#   WIZARD_ROOT=<Wizard project> tests/run_all.sh  (q_check_literals.py also reads the RT02 training source there; unset: that
#                                                   key is skipped)
# What was skipped now and why (the reasons of common/tests/lib/portable.py): summary.json "skipped" and the last line printed.
# Exit status: 0 only if every test of the function(s) run now passed (summary.json "this_run_passed"; a skipped part does not
# count); 1 otherwise. A test run now whose output file is missing ("no output") or older than this run ("stale (not written by
# this run)": it died before writing it) counts as failed; without MPS (SKIP_MPS=1 or no device) the MPS tests do not count.
# Each test step exits 1 when its verdict is a failure (also when run alone); this script goes on, the summary is still written,
# and a step that exited non-zero counts as failed even if its output file says passed (it crashed after writing it). The
# benchmarks have no verdict (their exit status does not depend on the timings).
# tests/summary_check.py checks this summary step on fake output folders and this script on a fake test folder of stubs (no real
# test is run; a few seconds).
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(dirname "${T}")"
export PY="${PY:-python3}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${ROOT}/tmp/inductor" "${T}/out"
export TMPDIR="${ROOT}/tmp" TORCHINDUCTOR_CACHE_DIR="${ROOT}/tmp/inductor"
START="$(date +%s)"
N="nice -n 10"
ONLY="${ONLY:-}"
case "${ONLY}" in ""|rsilu|qsilu) ;; *) echo "run_all.sh: ONLY must be rsilu or qsilu" >&2; exit 2 ;; esac
R=1; Q=1
[[ "${ONLY}" == qsilu ]] && R=0
[[ "${ONLY}" == rsilu ]] && Q=0
BENCH=1; BENCH_WHY=""; [[ -n "${SKIP_BENCH:-}" ]] && BENCH=0 && BENCH_WHY=skipBench
HAS_MPS=$("${PY}" -c 'import torch; print(int(torch.backends.mps.is_available()))')
# MPS_WHY: why the MPS tests do not run now, as a key of portable.py's REASONS (the compile tests decide the same way); empty = run
MPS_WHY=""; if [[ -n "${SKIP_MPS:-}" ]]; then MPS_WHY=skipMps; elif [[ "${HAS_MPS}" != 1 ]]; then MPS_WHY=noMps; fi
MPS=0; [[ -z "${MPS_WHY}" ]] && MPS=1
FAILED=""  # "name=status" of every test step that exited non-zero (a failed verdict or a crash); the summary reads it
failed() { FAILED="${FAILED} $1=$2"; }

if [[ ${R} == 1 ]]; then
  ${N} "${PY}" -B "${T}/check_literals.py" || failed literals $?
  "${T}/run_parity.sh" || failed parity $?
  ${N} node "${T}/js_global_check.js" || failed js_global $?
  ${N} "${PY}" -B "${T}/accuracy.py" > /dev/null && echo "accuracy: done" || failed accuracy $?
  ${N} "${PY}" -B "${T}/test_torch_cpu.py" | tail -1 || failed torch_cpu $?
  if [[ ${MPS} == 1 ]]; then ${N} "${PY}" -B "${T}/test_torch_mps.py" | tail -1 || failed torch_mps $?; fi
  ${N} "${PY}" -B "${T}/test_compile.py" 2>/dev/null | tail -1 || failed compile $?
fi
if [[ ${Q} == 1 ]]; then
  ${N} "${PY}" -B "${T}/q_check_literals.py" || failed q_literals $?
  "${T}/q_run_parity.sh" || failed q_parity $?
  ${N} node "${T}/q_js_global_check.js" || failed q_js_global $?
  ${N} "${PY}" -B "${T}/q_accuracy.py" > /dev/null && echo "q_accuracy: done" || failed q_accuracy $?
  ${N} "${PY}" -B "${T}/q_test_torch_cpu.py" | tail -1 || failed q_torch_cpu $?
  if [[ ${MPS} == 1 ]]; then ${N} "${PY}" -B "${T}/q_test_torch_mps.py" | tail -1 || failed q_torch_mps $?; fi
  ${N} "${PY}" -B "${T}/q_test_compile.py" 2>/dev/null | tail -1 || failed q_compile $?
fi
if [[ ${BENCH} == 1 ]]; then
  if [[ ${R} == 1 ]]; then
    if [[ ${MPS} == 1 ]]; then
      ${N} "${PY}" -B "${T}/bench_mps.py" > /dev/null 2>&1 && echo "bench_mps: done"
      ${N} "${PY}" -B "${T}/bench_metal_contract.py" > /dev/null 2>&1 && echo "bench_metal_contract: done"
    fi
    "${T}/run_bench_c.sh" > /dev/null && echo "bench_c: done"
    ${N} node "${T}/bench_js.js" > /dev/null && echo "bench_js: done"
  fi
  if [[ ${Q} == 1 ]]; then
    # QSiLU timing runs are not niced (run them on a quiet machine); each records the load average before / after
    if [[ ${MPS} == 1 ]]; then "${PY}" -B "${T}/q_bench_torch.py" mps > /dev/null 2>&1 && echo "q_bench_torch mps: done"; fi
    "${PY}" -B "${T}/q_bench_torch.py" cpu > /dev/null 2>&1 && echo "q_bench_torch cpu: done"
    "${T}/q_run_bench_c.sh" > /dev/null && echo "q_bench_c: done"
    node "${T}/q_bench_js.js" > /dev/null && echo "q_bench_js: done"
  fi
fi
"${PY}" - "${T}/out" "${ONLY}" "${START}" "${MPS}" "${FAILED}" "${MPS_WHY}" "${BENCH_WHY}" "${ROOT}/../tests/lib" <<'PYEOF'
import json, os, sys
o = sys.argv[1]
this_run = sys.argv[2] or "all"
start, mps = float(sys.argv[3]), sys.argv[4] == "1"
exits = dict(x.split("=") for x in sys.argv[5].split())  # the test steps that exited non-zero: name -> exit status
mps_why, bench_why = sys.argv[6], sys.argv[7]  # keys of portable.py's REASONS, or "" (not skipped)
sys.path.insert(0, sys.argv[8])
import portable as PT
S = {}
mine = []  # the tests run now: those of the function(s) run now, the MPS ones only with MPS
written = {}  # outputs written by this run: name -> content (for their skipped parts)
skipped = {}  # what was skipped now -> reason
for f in ("literals", "parity", "js_global", "accuracy", "torch_cpu", "torch_mps", "compile",
          "q_literals", "q_parity", "q_js_global", "q_accuracy", "q_torch_cpu", "q_torch_mps", "q_compile"):
    p = os.path.join(o, f + ".json")
    mine_fn = this_run == "all" or f.startswith("q_") == (this_run == "qsilu")
    ran = mine_fn and (mps or not f.endswith("torch_mps"))
    if mine_fn and not ran:
        skipped[f] = PT.REASONS[mps_why]
    # a test run now must have written its output now: a missing or older file means it died before writing it (a failing
    # command before `&&` does not stop the script)
    if not os.path.exists(p):
        S[f] = "no output" if ran else "not run"
    elif ran and os.path.getmtime(p) < start:
        S[f] = "stale (not written by this run)"
    else:
        try:
            d = json.load(open(p))
            S[f] = d.get("passed")
            if ran:
                written[f] = d
        except (OSError, ValueError, AttributeError):  # empty or cut short: the step died while writing it
            S[f] = "unreadable output"
    if ran and f in exits and S[f] is True:  # exited non-zero after writing passed (a crash at the end): failed
        S[f] = f"exit {exits[f]} (its output says passed)"
    if ran:
        mine.append(f)
S["all_passed"] = all(v is True for v in S.values() if v != "not run")
S["this_run"] = this_run
# exit status: only the tests run now (with ONLY or without MPS, the other outputs may be old)
S["this_run_passed"] = all(S[k] is True for k in mine)
S["exit_status"] = exits  # of the test steps that exited non-zero (a failed verdict or a crash)
# the skipped parts of the outputs written now ("skippedParts", dotted for nested parts), then the benchmarks
for f, d in written.items():
    for k in d.get("skippedParts") or []:
        r = d.get(k)
        if r is None:
            r = d
            for kk in k.split("."):
                r = r.get(kk) if isinstance(r, dict) else None
        skipped[f + "." + k] = r["skipped"] if PT.is_part_skipped(r) else "unknown (no skip record)"
if bench_why:
    skipped["benchmarks"] = PT.REASONS[bench_why]
elif mps_why:
    skipped["MPS benchmarks"] = PT.REASONS[mps_why]
S["skipped"] = skipped
PT.write_json(os.path.join(o, "summary.json"), S)
print(json.dumps(S))
why = {}
for k, r in skipped.items():
    why.setdefault(r, []).append(k)
print("skipped:", "; ".join(f"({r}) {', '.join(ks)}" for r, ks in why.items()) if why else "nothing")
sys.exit(0 if S["this_run_passed"] else 1)
PYEOF
