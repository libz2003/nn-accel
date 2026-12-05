#!/bin/bash
# T2 lint (DESIGN.md §6.3, review F1): in the C sources, NNX_TRACE may be tested by the preprocessor only at the one place where
# the macro is defined (c/nnx_internal.h); kernels contain only NNX_TRACE(...) calls (and `if (NNX_TRACE_ON)` statements, never a
# preprocessor conditional on NNX_TRACE or NNX_TRACE_ON). Prints the offending lines and exits 1.
set -u
D="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
hits=$(grep -nE '^[[:space:]]*#[[:space:]]*(if|ifdef|ifndef|elif)\b.*NNX_TRACE' "${D}"/c/*.c "${D}"/c/*.h "${D}"/node/*.c 2>/dev/null || true)
allowed='c/nnx_internal.h'
bad=$(printf '%s\n' "${hits}" | grep -v "^${D}/${allowed}:" | grep -v '^$' || true)
n_def=$(printf '%s\n' "${hits}" | grep -c "^${D}/${allowed}:" || true)
if [ -n "${bad}" ] || [ "${n_def}" != 1 ]; then
  echo "t2_lint: #if/#ifdef on NNX_TRACE outside the macro definition (allowed: exactly one in ${allowed}; found ${n_def} there):"
  printf '%s\n' "${bad}"
  exit 1
fi
echo "t2_lint: ok (one #ifdef NNX_TRACE, in ${allowed})"
