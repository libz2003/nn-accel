#!/bin/bash
# (a) + part of (b): C builds vs JS vs numpy reference, bit for bit. Also: no fused multiply-add in the C binaries,
# and -ffast-math must be rejected at compile time. Writes tests/out/parity.json, tests/out/build-checks.json.
# Exit status: 0 only if parity.json says passed (compare_parity.py's exit status; 1 otherwise), non-zero also when a step fails.
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
B="${T}/build"; O="${T}/out"; mkdir -p "${B}" "${O}"
PY="${PY:-python3}"
# disassembler for the fused-instruction count (otool on macOS, objdump elsewhere); no silent 0 without one
if command -v otool > /dev/null; then DIS="otool -tv"; elif command -v objdump > /dev/null; then DIS="objdump -d"; else
  echo "run_parity.sh: need otool or objdump to count fused instructions" >&2; exit 1; fi
ARCHF="-mcpu=native"; [[ "$(uname -m)" == x86_64 ]] && ARCHF="-march=native"
export PYTHONDONTWRITEBYTECODE=1
N="nice -n 10"
${N} "${PY}" -B "${T}/gen_inputs.py"
CF="-std=c11 -Wall -Wextra -Werror"
declare -a VARS=(
  "o3_off:-O3 ${ARCHF} -ffp-contract=off"
  "o3_fast:-O3 ${ARCHF} -ffp-contract=fast"
  "o3_on:-O3 ${ARCHF} -ffp-contract=on"
  "o3_off_nobarrier:-O3 ${ARCHF} -ffp-contract=off -DRSILU_NO_BARRIER"
  "o3_on_nobarrier:-O3 ${ARCHF} -ffp-contract=on -DRSILU_NO_BARRIER"
  "o3_portable:-O3 ${ARCHF} -ffp-contract=off -DRSILU_NO_NEON"
  "o3_portable_fast:-O3 ${ARCHF} -ffp-contract=fast -DRSILU_NO_NEON"
  "o3_fast_generic_barrier:-O3 ${ARCHF} -ffp-contract=fast -DRSILU_GENERIC_BARRIER"
  "o3_fpmodel_fast:-O3 ${ARCHF} -ffp-model=fast"
  "o0:-O0 -ffp-contract=off"
  "o2_cxx:CXX -O2 -ffp-contract=fast"
  "o3_fast_nobarrier_EXPECTED_FAIL:-O3 ${ARCHF} -ffp-contract=fast -DRSILU_NO_BARRIER"
)
SPECS=()
CHK="{"
for v in "${VARS[@]}"; do
  name="${v%%:*}"; flags="${v#*:}"
  if [[ "${flags}" == CXX* ]]; then
    flags="${flags#CXX }"
    ${N} clang++ -x c++ -std=c++17 -Wall -Wextra -Werror ${flags} -o "${B}/c_parity_${name}" "${T}/c_parity.c"
  else
    ${N} clang ${CF} ${flags} -o "${B}/c_parity_${name}" "${T}/c_parity.c" -lm
  fi
  # fused multiply-add instructions anywhere in the binary (the driver has no other FP arithmetic)
  dis=$(${DIS} "${B}/c_parity_${name}")
  [[ -n "${dis}" ]] || { echo "run_parity.sh: empty disassembly" >&2; exit 1; }
  nf=$(printf '%s\n' "${dis}" | grep -ciE '\bv?f(n)?m(add|sub|la|ls)[0-9a-z]*\b' || true)
  ${N} "${B}/c_parity_${name}" "${B}/inputs.bin" "${B}/c_${name}.bin"
  SPECS+=("${name}=${B}/c_${name}.bin")
  CHK="${CHK}\"${name}\": {\"flags\": \"${flags}\", \"fused_fp_instructions\": ${nf}},"
done
# -ffast-math and -ffinite-math-only must fail to compile (with the header's own #error)
rej() { if clang ${CF} -O2 $1 -c -o /dev/null "${T}/c_parity.c" 2> "${B}/rej.err"; then echo false; else grep -q "rsilu.h: $2" "${B}/rej.err" && echo true || echo false; fi; }
fm=$(rej -ffast-math -ffast-math); fin=$(rej -ffinite-math-only -ffinite-math-only)
CHK="${CHK}\"fast_math_rejected\": ${fm}, \"finite_math_only_rejected\": ${fin}, \"disassembler\": \"${DIS}\", \"clang\": \"$(clang --version | head -1)\"}"
# written through the shared scrub (common/tests/lib/portable.py: the clang line is the tool's own text)
echo "${CHK}" | "${PY}" -c 'import json,sys; sys.path.insert(0, sys.argv[2]); import portable as PT; d=json.load(sys.stdin); PT.write_json(sys.argv[1], d); print(json.dumps(d))' "${O}/build-checks.json" "${T}/../../tests/lib"
${N} node "${T}/js_parity.js" "${B}/inputs.bin" "${B}/js.bin"
st=0
${N} "${PY}" -B "${T}/compare_parity.py" "${B}/inputs.bin" "${B}/js.bin" "${SPECS[@]}" || st=$?
rm -f "${B}"/*.bin
exit ${st}
