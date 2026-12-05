#!/bin/bash
# RTanh (a): C builds of c/rtanh.h vs JS (js/rtanh.js and the generated rtanh.mjs) vs the numpy reference vs PyTorch float64, bit for
# bit, on tests/build/inputs.bin (gen_inputs.py, ~16.4M inputs); every C entry point (scalar, both NEON lanes, array and store_f over
# chunks of 1..13, in place). Also: no fused multiply-add instruction in any C binary (otool / objdump), -ffast-math and
# -ffinite-math-only refused at compile time (rsilu.h's #error), and the negative controls: the barrier-free -ffp-contract=fast builds
# (EXPECTED_FAIL_*) and the header mutants of make_mutants.py (MUT_*) must differ from JS; INFO_* builds (the forbidden options
# without this header's pragmas) are reported only. Writes tests/out/parity.json, tests/out/build-checks.json.
# The variant flags are the repository's (infer/tests/c/build.sh: BASE flags, then the variant's; -DRSILU_NO_NEON is this library's
# form of -DNNX_NO_NEON) plus the library's own (contraction without barriers, -ffp-model=fast, C++).
set -euo pipefail
T="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
B="${T}/build"; O="${T}/out"; mkdir -p "${B}" "${O}"
PY="${PY:-python3}"
export PYTHONDONTWRITEBYTECODE=1
if command -v otool > /dev/null; then DIS=(otool -tv); elif command -v objdump > /dev/null; then DIS=(objdump -d); else
  echo "run_parity.sh: need otool or objdump to count fused instructions" >&2; exit 1; fi
ARCHF="-mcpu=native"; [[ "$(uname -m)" == x86_64 ]] && ARCHF="-march=native"
N=(nice -n 10)
BASE=(-std=c11 -fno-fast-math -Wall -Wextra -Wno-unused-parameter -Werror -pthread)
flags() {
  case "$1" in
    neon) echo "-O3 ${ARCHF} -ffp-contract=off" ;;
    port) echo "-O3 ${ARCHF} -ffp-contract=off -DRSILU_NO_NEON" ;;
    neon_O0) echo "-O0 -ffp-contract=off" ;;
    port_O0) echo "-O0 -ffp-contract=off -DRSILU_NO_NEON" ;;
    neon_O2_generic) echo "-O2 -mcpu=apple-m1 -ffp-contract=off" ;;
    contract_on) echo "-O3 ${ARCHF} -ffp-contract=on" ;;
    contract_fast) echo "-O3 ${ARCHF} -ffp-contract=fast" ;;
    port_contract_fast) echo "-O3 ${ARCHF} -ffp-contract=fast -DRSILU_NO_NEON" ;;
    unsafe_assoc) echo "-O3 ${ARCHF} -fassociative-math -fno-signed-zeros -fno-trapping-math" ;;
    unsafe_recip) echo "-O3 ${ARCHF} -freciprocal-math" ;;
    unsafe_afn_nsz) echo "-O3 ${ARCHF} -fapprox-func -fno-signed-zeros" ;;
    unsafe_port_assoc) echo "-O3 ${ARCHF} -DRSILU_NO_NEON -fassociative-math -fno-signed-zeros -fno-trapping-math" ;;
    unsafe_math_opt) echo "-O3 ${ARCHF} -funsafe-math-optimizations" ;;
    fpmodel_fast) echo "-O3 ${ARCHF} -ffp-model=fast" ;;
    fast_generic_barrier) echo "-O3 ${ARCHF} -ffp-contract=fast -DRSILU_GENERIC_BARRIER" ;;
    nobarrier_off) echo "-O3 ${ARCHF} -ffp-contract=off -DRSILU_NO_BARRIER" ;;
    nobarrier_on) echo "-O3 ${ARCHF} -ffp-contract=on -DRSILU_NO_BARRIER" ;;
    cxx_O2_fast) echo "CXX -O2 ${ARCHF} -ffp-contract=fast" ;;
    INFO_unsafe_recip_nopragma) echo "-O3 ${ARCHF} -freciprocal-math -DRTANH_TEST_NO_FP_PRAGMA" ;;
    INFO_unsafe_assoc_nopragma) echo "-O3 ${ARCHF} -fassociative-math -fno-signed-zeros -fno-trapping-math -DRTANH_TEST_NO_FP_PRAGMA" ;;
    INFO_fpmodel_fast_nopragma) echo "-O3 ${ARCHF} -ffp-model=fast -DRTANH_TEST_NO_FP_PRAGMA" ;;
    INFO_unsafe_math_opt_nopragma) echo "-O3 ${ARCHF} -funsafe-math-optimizations -DRTANH_TEST_NO_FP_PRAGMA" ;;
    EXPECTED_FAIL_nobarrier_fast) echo "-O3 ${ARCHF} -ffp-contract=fast -DRSILU_NO_BARRIER" ;;
    EXPECTED_FAIL_port_nobarrier_fast) echo "-O3 ${ARCHF} -ffp-contract=fast -DRSILU_NO_BARRIER -DRSILU_NO_NEON" ;;
    MUT_*) echo "-O3 ${ARCHF} -ffp-contract=off" ;;
    *) echo "unknown variant $1" >&2; return 1 ;;
  esac
}
VARS=(neon port neon_O0 port_O0 neon_O2_generic contract_on contract_fast port_contract_fast unsafe_assoc unsafe_recip unsafe_afn_nsz
      unsafe_port_assoc unsafe_math_opt fpmodel_fast fast_generic_barrier nobarrier_off nobarrier_on cxx_O2_fast INFO_unsafe_recip_nopragma
      INFO_unsafe_assoc_nopragma INFO_fpmodel_fast_nopragma INFO_unsafe_math_opt_nopragma EXPECTED_FAIL_nobarrier_fast EXPECTED_FAIL_port_nobarrier_fast)
if [[ -z "${SKIP_MUTANTS:-}" ]]; then
  while IFS= read -r m; do VARS+=("MUT_${m}"); done < <("${N[@]}" "${PY}" -I -B "${T}/make_mutants.py")
fi

"${N[@]}" "${PY}" -I -B "${T}/gen_inputs.py" > "${B}/gen_inputs.out"
"${N[@]}" node "${T}/js_parity.js" "${B}/inputs.bin" "${B}/js.bin"
SPECS=()
CHK="{"
for v in "${VARS[@]}"; do
  read -r -a FL <<< "$(flags "${v}")"
  EXTRA=()
  [[ "${v}" == MUT_* ]] && EXTRA=("-DRTANH_HEADER=\"${B}/mut/${v#MUT_}/rtanh.h\"")
  if [[ "${FL[0]}" == CXX ]]; then
    "${N[@]}" clang++ -x c++ -std=c++17 -Wall -Wextra -Werror "${FL[@]:1}" -o "${B}/c_parity_${v}" "${T}/c_parity.c"
  else
    "${N[@]}" clang "${BASE[@]}" "${FL[@]}" ${EXTRA[@]+"${EXTRA[@]}"} -o "${B}/c_parity_${v}" "${T}/c_parity.c" -lm
  fi
  # fused multiply-add instructions anywhere in the binary (the driver has no other floating-point arithmetic)
  dis=$("${DIS[@]}" "${B}/c_parity_${v}")
  [[ -n "${dis}" ]] || { echo "run_parity.sh: empty disassembly" >&2; exit 1; }
  nf=$(printf '%s\n' "${dis}" | grep -ciE '\bv?f(n)?m(add|sub|la|ls)[0-9a-z]*\b' || true)
  # stream the outputs straight into the comparison (48 bytes per input, 784,690,272 bytes = 748 MiB per build), so nothing large is left on disk
  "${N[@]}" "${B}/c_parity_${v}" "${B}/inputs.bin" /dev/stdout | "${N[@]}" "${PY}" -I -B "${T}/compare_variant.py" "${B}/inputs.bin" "${B}/js.bin" "${v}" "${B}/cmp_${v}.json"
  SPECS+=("${v}=${B}/cmp_${v}.json")
  CHK="${CHK}\"${v}\": {\"flags\": \"${FL[*]}\", \"fused_fp_instructions\": ${nf}},"
done
# -ffast-math and -ffinite-math-only must fail to compile (with rsilu.h's own #error, which rtanh.h includes)
rej() { if clang "${BASE[@]}" -O2 "$1" -c -o /dev/null "${T}/c_parity.c" 2> "${B}/rej.err"; then echo false; else grep -q "rsilu.h: $2" "${B}/rej.err" && echo true || echo false; fi; }
fm=$(rej -ffast-math -ffast-math); fin=$(rej -ffinite-math-only -ffinite-math-only)
CHK="${CHK}\"fast_math_rejected\": ${fm}, \"finite_math_only_rejected\": ${fin}, \"disassembler\": \"${DIS[*]}\", \"clang\": \"$(clang --version | head -1)\"}"
# written through the shared scrub (common/tests/lib/portable.py: the clang line is the tool's own text)
echo "${CHK}" | "${PY}" -I -B -c 'import json,sys; sys.path.insert(0, sys.argv[2]); import portable as PT; d=json.load(sys.stdin); PT.write_json(sys.argv[1], d); print(json.dumps({k: (v["fused_fp_instructions"] if isinstance(v, dict) else v) for k, v in d.items()}))' "${O}/build-checks.json" "${T}/../../tests/lib"
"${N[@]}" "${PY}" -I -B "${T}/compare_parity.py" "${B}/inputs.bin" "${B}/js.bin" "${SPECS[@]}"
# tests/build/inputs.bin, js.bin (~0.85 GB together) and the binaries stay; the next run overwrites them (tests/build is git-ignored)
