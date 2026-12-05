#!/bin/bash
# build_c.sh OUTDIR [PROTO_DIR] -- builds the C proof programs with the repository's production flags
# (infer/tests/c/build.sh: -std=c11 -fno-fast-math -Wall -Wextra -Wno-unused-parameter -Werror, -O3 -mcpu=native
# -ffp-contract=off) and fails unless every binary has 0 fused multiply-add instructions (otool).
#   default: the library, ../c/rtanh.h (with ../../rsilu/c for rsilu.h);
#   PROTO_DIR given: the prototype tanhx.h in that folder (-DRT_USE_PROTO);
#   RSILU_DIR (environment) overrides the rsilu.h folder; MPFR_PREFIX (environment) also builds measure_f32 against
#   MPFR (e.g. a conda environment that has include/mpfr.h and lib/libmpfr.dylib).
set -euo pipefail
HERE="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
OUT="$1"
PROTO="${2:-}"
RSILU="${RSILU_DIR:-${HERE}/../../rsilu/c}"
BASE=(-std=c11 -fno-fast-math -Wall -Wextra -Wno-unused-parameter -Werror)
PROD=(-O3 -mcpu=native -ffp-contract=off)
if [ -n "${PROTO}" ]; then
  INC=(-DRT_USE_PROTO -I"${PROTO}" -I"${RSILU}" -I"${HERE}")
else
  INC=(-I"${HERE}/../c" -I"${RSILU}" -I"${HERE}")
fi
mkdir -p "${OUT}"
BINS=(f32_filter mono_dbl qsteps)
clang "${BASE[@]}" "${PROD[@]}" "${INC[@]}" -o "${OUT}/f32_filter" "${HERE}/f32_filter.c" -lm
clang "${BASE[@]}" "${PROD[@]}" "${INC[@]}" -o "${OUT}/mono_dbl" "${HERE}/mono_dbl.c" -lm
clang "${BASE[@]}" "${PROD[@]}" "${INC[@]}" -o "${OUT}/qsteps" "${HERE}/qsteps.c" -lm
if [ -n "${MPFR_PREFIX:-}" ]; then
  clang "${BASE[@]}" "${PROD[@]}" "${INC[@]}" -I"${MPFR_PREFIX}/include" -o "${OUT}/measure_f32" "${HERE}/measure_f32.c" \
    -L"${MPFR_PREFIX}/lib" -Wl,-rpath,"${MPFR_PREFIX}/lib" -lmpfr -lgmp -lm
  BINS+=(measure_f32)
fi
for b in "${BINS[@]}"; do
  n="$(otool -tv "${OUT}/${b}" | /usr/bin/grep -c -E '[[:space:]](fmadd|fmsub|fnmadd|fnmsub|fmla|fmls)(\.[0-9a-z]+)?[[:space:]]' || true)"
  echo "${b} fused_multiply_add_instructions ${n}"
  if [ "${n}" != "0" ]; then echo "FAIL: fused instructions in ${b}" >&2; exit 3; fi
done
echo "clang: $(clang --version | head -1)"
echo "flags: ${BASE[*]} ${PROD[*]}"
