#!/bin/bash
# QSiLU C micro-benchmark (with the RSiLU counterparts and exact SiLU in the same binary): default build (asm barriers) and
# -DRSILU_NO_BARRIER, both -O3 -mcpu=native -ffp-contract=off. Writes tests/out/q_bench_c.json (with the 1-minute load average
# before and after each binary). Not niced. Timing: run it only on a quiet machine.
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
B="${T}/build"; mkdir -p "${B}" "${T}/out"
PY="${PY:-python3}"
ROUNDS="${ROUNDS:-21}"
ARCHF="-mcpu=native"; [[ "$(uname -m)" == x86_64 ]] && ARCHF="-march=native"
F="-std=c11 -O3 ${ARCHF} -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror"
clang ${F} -o "${B}/q_bench_c" "${T}/q_bench_c.c" -lm
clang ${F} -DRSILU_NO_BARRIER -o "${B}/q_bench_c_nb" "${T}/q_bench_c.c" -lm
load() { "${PY}" -c 'import os; print(round(os.getloadavg()[0], 2))'; }
l0=$(load); r1=$("${B}/q_bench_c" "${ROUNDS}"); l1=$(load); r2=$("${B}/q_bench_c_nb" "${ROUNDS}"); l2=$(load)
"${PY}" -c 'import json,sys,platform,subprocess,time; d={"date": time.strftime("%Y-%m-%d %H:%M %Z"), "flags": sys.argv[3], "machine": (subprocess.run(["sysctl","-n","machdep.cpu.brand_string"],capture_output=True,text=True).stdout.strip() if platform.system()=="Darwin" else platform.processor() or platform.machine()), "load1_before_between_after": [float(v) for v in sys.argv[5:8]], "default_barriers": json.loads(sys.argv[1]), "no_barrier": json.loads(sys.argv[2]), "note": "median / min / max over interleaved rounds (starting kernel rotates); each round 1000 reps over 4096 L1-resident elements, x uniform in [-6, 6]; not niced; exact SiLU uses the system libm exp / expf (scalar, not vectorized)"}; json.dump(d, open(sys.argv[4],"w"), indent=1); print(json.dumps(d, indent=1))' "${r1}" "${r2}" "${F}" "${T}/out/q_bench_c.json" "${l0}" "${l1}" "${l2}"
