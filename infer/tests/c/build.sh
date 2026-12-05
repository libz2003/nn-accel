#!/bin/bash
# Build the C test driver (tests/c/nnx_test.c + c/*.c) in the variants of DESIGN.md §8 T2 / T5 into tests/build/<variant>/nnx_test.
#   bash tests/c/build.sh [variant ...]     (default: all; "breaks" = break1..break29 (14, 15: the dh = 8 two-row attention, T13; 16: the MLP's qsilu in float32, T14; 17..28: RMSNorm, 1.5.0, T2 / T18; 29: the MLP's tanh with a reciprocal of Q, 1.6.0, T2); "gate" = the float32 gate's negative controls;
#                                            "mb" = nnx_mlp_batch with one block path forced (T12);
#                                            "x86" = the x86_64 variants, need Rosetta 2 to run;
#                                            "unsafe" = forbidden FP options that compile, "nopragma" = the same without the pragmas)
# Production flags (DESIGN.md §6.3): -O3 -mcpu=native -ffp-contract=off -fno-fast-math -std=c11. Variants change one thing each;
# the trace builds add only -DNNX_TRACE (F1). The variant's flags come after the base ones (an -fno-fast-math after them would
# cancel -fassociative-math, -freciprocal-math). -ffast-math, -ffp-model=fast and -funsafe-math-optimizations do not compile on
# arm64 (#error, review R2); the "unsafe" variants are the forbidden options that do compile: the pragmas of c/nnx_internal.h must
# make them give the spec's bits (t2 compares them like the others); the "nopragma" ones (-DNNX_TEST_NO_FP_PRAGMA, tests only)
# must fail nnx_selftest().
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
OUT="${D}/tests/build"
SRC=("${D}/tests/c/nnx_test.c" "${D}/c/nnx_json.c" "${D}/c/nnx_util.c" "${D}/c/nnx_spec.c" "${D}/c/nnx_load.c" "${D}/c/nnx_fwd.c" "${D}/c/nnx_selftest.c")
INC=(-I"${D}/c" -I"${D}/exp/c" -I"${D}/../common/rsilu/c")
BASE=(-std=c11 -fno-fast-math -Wall -Wextra -Wno-unused-parameter -Werror -pthread)
flags() {
  case "$1" in
    neon) echo "-O3 -mcpu=native -ffp-contract=off" ;;
    port) echo "-O3 -mcpu=native -ffp-contract=off -DNNX_NO_NEON" ;;
    neon_O0) echo "-O0 -ffp-contract=off" ;;
    port_O0) echo "-O0 -ffp-contract=off -DNNX_NO_NEON" ;;
    neon_O2_generic) echo "-O2 -mcpu=apple-m1 -ffp-contract=off" ;;
    contract_on) echo "-O3 -mcpu=native -ffp-contract=on" ;;
    contract_fast) echo "-O3 -mcpu=native -ffp-contract=fast" ;;
    port_contract_fast) echo "-O3 -mcpu=native -ffp-contract=fast -DNNX_NO_NEON" ;;
    trace) echo "-O3 -mcpu=native -ffp-contract=off -DNNX_TRACE" ;;
    trace_port) echo "-O3 -mcpu=native -ffp-contract=off -DNNX_NO_NEON -DNNX_TRACE" ;;
    trace_O0) echo "-O0 -ffp-contract=off -DNNX_TRACE" ;;
    break[1-9]|break1[0-9]|break2[0-9]) echo "-O3 -mcpu=native -ffp-contract=off -DNNX_TRACE -DNNX_TEST_BREAK=${1#break}" ;;
    # nnx_mlp_batch with one path forced for every block (tests/t12_mlp.js): NNX_TEST_MB=1 the union path, 2 the row path
    mb_union) echo "-O3 -mcpu=native -ffp-contract=off -DNNX_TEST_MB=1" ;;
    mb_rows) echo "-O3 -mcpu=native -ffp-contract=off -DNNX_TEST_MB=2" ;;
    mb_union_port) echo "-O3 -mcpu=native -ffp-contract=off -DNNX_NO_NEON -DNNX_TEST_MB=1" ;;
    mb_rows_port) echo "-O3 -mcpu=native -ffp-contract=off -DNNX_NO_NEON -DNNX_TEST_MB=2" ;;
    mb_union_trace) echo "-O3 -mcpu=native -ffp-contract=off -DNNX_TRACE -DNNX_TEST_MB=1" ;;
    mb_rows_trace) echo "-O3 -mcpu=native -ffp-contract=off -DNNX_TRACE -DNNX_TEST_MB=2" ;;
    # the float32 rswiglu / qswiglu gates without the fma barriers of rsilu.h (qsilu.h uses them too) and with contraction on
    # (common/tests/t10_gate.js, common/tests/t11_qswiglu.js: nnx_selftest() must catch it if clang fuses the float32 Horner steps / QSiLU's
    # D * t + 2); the same with the portable path (scalar rsilu_f, qsilu_f) and production flags
    gate_nobarrier_fast) echo "-O3 -mcpu=native -ffp-contract=fast -DRSILU_NO_BARRIER" ;;
    gate_nobarrier_fast_port) echo "-O3 -mcpu=native -ffp-contract=fast -DRSILU_NO_BARRIER -DNNX_NO_NEON" ;;
    gate_nobarrier_off) echo "-O3 -mcpu=native -ffp-contract=off -DRSILU_NO_BARRIER" ;;
    asan) echo "-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -ffp-contract=off" ;;
    asan_trace) echo "-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -ffp-contract=off -DNNX_TRACE" ;;
    asan_port) echo "-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -ffp-contract=off -DNNX_NO_NEON" ;;
    # x86_64 (run with `arch -x86_64` under Rosetta 2): SSE2, the "+x" barriers, crexp without fma; and AVX2 + FMA with contraction on
    x86_64) echo "-arch x86_64 -O3 -ffp-contract=off" ;;
    x86_64_trace) echo "-arch x86_64 -O3 -ffp-contract=off -DNNX_TRACE" ;;
    x86_64_fma_fast) echo "-arch x86_64 -O3 -march=haswell -ffp-contract=fast" ;;
    x86_64_O0) echo "-arch x86_64 -O0 -ffp-contract=on" ;;
    x86_64_fpfast) echo "-arch x86_64 -O3 -ffp-model=fast" ;;            # no macro on x86_64: the pragmas must neutralize it
    x86_64_fpfast_trace) echo "-arch x86_64 -O3 -ffp-model=fast -DNNX_TRACE" ;;
    x86_64_nopragma_fpfast) echo "-arch x86_64 -O3 -ffp-model=fast -DNNX_TEST_NO_FP_PRAGMA" ;;
    # forbidden options that compile (no macro): with the pragmas the same bits; without them nnx_selftest() must fail
    unsafe_assoc) echo "-O3 -mcpu=native -fassociative-math -fno-signed-zeros -fno-trapping-math" ;;
    unsafe_recip) echo "-O3 -mcpu=native -freciprocal-math" ;;
    unsafe_afn_nsz) echo "-O3 -mcpu=native -fapprox-func -fno-signed-zeros" ;;
    unsafe_port_assoc) echo "-O3 -mcpu=native -DNNX_NO_NEON -fassociative-math -fno-signed-zeros -fno-trapping-math" ;;
    trace_unsafe_assoc) echo "-O3 -mcpu=native -fassociative-math -fno-signed-zeros -fno-trapping-math -DNNX_TRACE" ;;
    trace_unsafe_recip) echo "-O3 -mcpu=native -freciprocal-math -DNNX_TRACE" ;;
    nopragma_assoc) echo "-O3 -mcpu=native -fassociative-math -fno-signed-zeros -fno-trapping-math -DNNX_TEST_NO_FP_PRAGMA" ;;
    nopragma_recip) echo "-O3 -mcpu=native -freciprocal-math -DNNX_TEST_NO_FP_PRAGMA" ;;
    nopragma_port_assoc) echo "-O3 -mcpu=native -DNNX_NO_NEON -fassociative-math -fno-signed-zeros -fno-trapping-math -DNNX_TEST_NO_FP_PRAGMA" ;;
    *) echo "unknown variant $1" >&2; return 1 ;;
  esac
}
ALL=(neon port neon_O0 port_O0 neon_O2_generic contract_on contract_fast port_contract_fast trace trace_port trace_O0)
want=()
if [ $# -eq 0 ]; then want=("${ALL[@]}"); else
  for v in "$@"; do
    if [ "$v" = all ]; then want+=("${ALL[@]}"); elif [ "$v" = breaks ]; then want+=(break1 break2 break3 break4 break5 break6 break7 break8 break9 break10 break11 break12 break13 break14 break15 break16 break17 break18 break19 break20 break21 break22 break23 break24 break25 break26 break27 break28 break29);
    elif [ "$v" = mb ]; then want+=(mb_union mb_rows mb_union_port mb_rows_port mb_union_trace mb_rows_trace);
    elif [ "$v" = gate ]; then want+=(gate_nobarrier_fast gate_nobarrier_fast_port gate_nobarrier_off);
    elif [ "$v" = x86 ]; then want+=(x86_64 x86_64_trace x86_64_fma_fast x86_64_O0 x86_64_fpfast x86_64_fpfast_trace x86_64_nopragma_fpfast);
    elif [ "$v" = unsafe ]; then want+=(unsafe_assoc unsafe_recip unsafe_afn_nsz unsafe_port_assoc trace_unsafe_assoc trace_unsafe_recip);
    elif [ "$v" = nopragma ]; then want+=(nopragma_assoc nopragma_recip nopragma_port_assoc); else want+=("$v"); fi
  done
fi
for v in "${want[@]}"; do
  f=$(flags "$v")
  mkdir -p "${OUT}/${v}"
  # shellcheck disable=SC2086
  clang "${BASE[@]}" ${f} "${INC[@]}" -o "${OUT}/${v}/nnx_test" "${SRC[@]}" -lm
  echo "${f}" > "${OUT}/${v}/FLAGS"
done
echo "built: ${want[*]}"
