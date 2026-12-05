#!/bin/bash
# (g) C micro-benchmark: default build (asm barriers) and -DRSILU_NO_BARRIER, both -O3 -mcpu=native -ffp-contract=off.
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
B="${T}/build"; mkdir -p "${B}" "${T}/out"
PY="${PY:-python3}"
ARCHF="-mcpu=native"; [[ "$(uname -m)" == x86_64 ]] && ARCHF="-march=native"
F="-std=c11 -O3 ${ARCHF} -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror"
clang ${F} -o "${B}/bench_c" "${T}/bench_c.c" -lm
clang ${F} -DRSILU_NO_BARRIER -o "${B}/bench_c_nb" "${T}/bench_c.c" -lm
r1=$(nice -n 10 "${B}/bench_c" 9); r2=$(nice -n 10 "${B}/bench_c_nb" 9)
"${PY}" -c 'import json,sys,platform,subprocess; d={"flags": sys.argv[3], "machine": (subprocess.run(["sysctl","-n","machdep.cpu.brand_string"],capture_output=True,text=True).stdout.strip() if platform.system()=="Darwin" else platform.processor() or platform.machine()), "default_barriers": json.loads(sys.argv[1]), "no_barrier": json.loads(sys.argv[2]), "note": "best of 9 rounds x 2000 reps over 4096 L1-resident elements, x uniform in [-6, 6]; other jobs were running (nice 10)"}; json.dump(d, open(sys.argv[4],"w"), indent=1); print(json.dumps(d, indent=1))' "${r1}" "${r2}" "${F}" "${T}/out/bench_c.json"
