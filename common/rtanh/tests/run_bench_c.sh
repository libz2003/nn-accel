#!/bin/bash
# RTanh C micro-benchmark (bench_c.c, with relu / RSiLU / QSiLU and libm tanh in the same binary): the NEON build and the portable build
# (-DRSILU_NO_NEON), both with the production flags (-O3 -mcpu=native -ffp-contract=off -fno-fast-math). Writes tests/out/bench_c.json
# with the 1-minute load average before, between and after the two binaries. Not niced. Timing: run it only on a quiet machine.
set -euo pipefail
T="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
B="${T}/build"; mkdir -p "${B}" "${T}/out"
PY="${PY:-python3}"
ROUNDS="${ROUNDS:-21}"
ARCHF="-mcpu=native"; [[ "$(uname -m)" == x86_64 ]] && ARCHF="-march=native"
F=(-std=c11 -O3 "${ARCHF}" -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
clang "${F[@]}" -o "${B}/bench_c_neon" "${T}/bench_c.c" -lm
clang "${F[@]}" -DRSILU_NO_NEON -o "${B}/bench_c_port" "${T}/bench_c.c" -lm
load() { "${PY}" -I -B -c 'import os; print(round(os.getloadavg()[0], 2))'; }
l0=$(load); r1=$("${B}/bench_c_neon" "${ROUNDS}"); l1=$(load); r2=$("${B}/bench_c_port" "${ROUNDS}"); l2=$(load)
"${PY}" -I -B -c 'import json,sys,platform,subprocess,time; d={"date": time.strftime("%Y-%m-%d %H:%M %Z"), "flags": sys.argv[3], "machine": (subprocess.run(["sysctl","-n","machdep.cpu.brand_string"],capture_output=True,text=True).stdout.strip() if platform.system()=="Darwin" else platform.processor() or platform.machine()), "load1_before_between_after": [float(v) for v in sys.argv[5:8]], "neon": json.loads(sys.argv[1]), "portable": json.loads(sys.argv[2]), "note": "median / min / max over interleaved rounds (starting kernel rotates); each round 1000 reps over 4096 L1-resident elements, x uniform in [-6, 6]; MLP step = act in double + Y store + float z store (as nnx_fwd.c mlp_act); not niced; preliminary unless the load was low"}; json.dump(d, open(sys.argv[4],"w"), indent=1); print(json.dumps(d, indent=1))' "${r1}" "${r2}" "${F[*]}" "${T}/out/bench_c.json" "${l0}" "${l1}" "${l2}"
