#!/bin/bash
# Runs every RTanh test (and, unless SKIP_BENCH is set, the benchmarks); outputs in tests/out/*.json, summary in tests/out/summary.json.
# CPU only. Needs: clang, otool (or objdump), node, a python with numpy, torch (CPU), gmpy2 (MPFR) and mpmath (tests only; the library
# itself needs none of them).
#   PY=/path/to/python3 tests/run_all.sh        (default: python3 on PATH)
#   SKIP_BENCH=1 tests/run_all.sh               (no timing: bench_c / bench_js are skipped)
#   SKIP_MUTANTS=1 tests/run_all.sh             (run_parity.sh without the 31 header-mutant builds; the summary then fails)
#   FULL_F32=1 tests/run_all.sh                 (also accuracy.py --f32 over every float32 in [2^-29, 32), about 2 minutes)
#   RTANH_PROTO=<dir> RTANH_S1=<file> ...       (also run_proto_identity.sh: bit-identity with the design's prototype)
#   SKIP_PROOF=1 tests/run_all.sh               (without proof/run_proofs.sh; MPFR_PREFIX=<prefix> adds its MPFR measurement)
# Exit status: 0 only if every test run now passed (summary.json "all_passed").
set -euo pipefail
T="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
ROOT="$(dirname "${T}")"
export PY="${PY:-python3}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${ROOT}/tmp" "${T}/out" "${T}/build"
export TMPDIR="${ROOT}/tmp"
N=(nice -n 10)
st=0
RAN=(remez)
run() { local name="$1"; shift; RAN+=("${name}"); if "$@"; then echo "${name}: ok"; else echo "${name}: FAILED"; st=1; fi; }

run generator "${N[@]}" "${PY}" -I -B "${ROOT}/tools/make_rtanh.py" --check
# the Remez fit reproduces the record and rtanh.json bit for bit (about 3 s)
if "${N[@]}" "${PY}" -I -B "${ROOT}/tools/remez.py" 9 10 19.0625 60 --out "${T}/build/remez_rerun.json" --check "${ROOT}/rtanh.json" 2> "${T}/build/remez_check.txt"; then rz=true; else rz=false; fi
"${PY}" -I -B -c 'import json,sys; d=json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); d["passed"]=sys.argv[3]=="true"; json.dump(d, open(sys.argv[2],"w"), indent=1)' "${T}/build/remez_check.txt" "${T}/out/remez.json" "${rz}"
echo "remez: ${rz}"; [[ "${rz}" == true ]] || st=1
run literals "${N[@]}" "${PY}" -I -B "${T}/check_literals.py"
run parity bash "${T}/run_parity.sh"
run js_global "${N[@]}" node "${T}/js_global_check.js"
run accuracy "${N[@]}" "${PY}" -I -B "${T}/accuracy.py"
if [[ -n "${FULL_F32:-}" ]]; then run accuracy_f32 "${N[@]}" "${PY}" -I -B "${T}/accuracy.py" --f32 0x31000000 0x42000000; fi
run torch "${N[@]}" "${PY}" -I -B "${T}/test_torch.py"
if [[ -n "${RTANH_PROTO:-}" && -n "${RTANH_S1:-}" ]]; then run proto_identity bash "${T}/run_proto_identity.sh"; fi
# the proofs, items 1-6 (proof/run_proofs.sh, about 1-3 minutes, at most 4 processes): full outputs in tests/build/proof, the
# numbers without machine paths in tests/out/proof.json (proof/summary.py). MPFR_PREFIX (optional) adds the MPFR measurement next to
# item 4. SKIP_PROOF=1 skips them.
if [[ -z "${SKIP_PROOF:-}" ]]; then
  RAN+=(proof)
  if PYTHON="${PY}" "${N[@]}" bash "${ROOT}/proof/run_proofs.sh" "${T}/build/proof" > "${T}/build/proof.log" 2>&1; then pr=true; else pr=false; fi
  if "${PY}" -I -B "${ROOT}/proof/summary.py" "${T}/build/proof" "${pr}" "${T}/out/proof.json"; then echo "proof: ok"; else echo "proof: FAILED"; st=1; fi
fi
if [[ -z "${SKIP_BENCH:-}" ]]; then
  # timing runs are not niced (run them on a quiet machine); each records the load average
  bash "${T}/run_bench_c.sh" > /dev/null && echo "bench_c: done"
  node "${T}/bench_js.js" > /dev/null && echo "bench_js: done"
fi
"${PY}" -I -B - "${T}/out" "${RAN[@]}" <<'PYEOF'
import json, os, sys
o, ran = sys.argv[1], set(sys.argv[2:])
S = {}
for f in ("remez", "literals", "parity", "js_global", "accuracy", "accuracy_f32", "torch", "proto_identity", "proof"):
    p = os.path.join(o, f + ".json")
    S[f] = (json.load(open(p)).get("passed") if os.path.exists(p) else "no output") if f in ran else "not run"
S["all_passed"] = all(v is True for k, v in S.items() if v != "not run")
S["note"] = "only the tests run by this invocation count; 'not run' = skipped now (an older output file may exist)"
json.dump(S, open(os.path.join(o, "summary.json"), "w"), indent=1)
print(json.dumps(S))
PYEOF
"${PY}" -I -B -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["all_passed"] else 1)' "${T}/out/summary.json" || st=1
exit ${st}
