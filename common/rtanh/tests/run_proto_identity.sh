#!/bin/bash
# RTanh vs the prototype the design stage verified (tanhx.h, tanhx.js, tanhx_ref.py, variant b1; development scratch, not in this repository), bit for bit,
# on the design's input set S1 (a file of doubles) and on F = every float32 in [2^-29, 32) as doubles (bits 0x31000000..0x41ffffff,
# 285,212,672 values): C (NEON and portable builds, production flags; scalar, array, store_f), JS (rtanh.js), numpy and torch float64.
# Not part of the library's own test list (the prototype is not shipped); run_all.sh runs it only when both variables are set:
#   RTANH_PROTO=<prototype dir> RTANH_S1=<s1.f64> tests/run_proto_identity.sh        -> tests/out/proto_identity.json
set -euo pipefail
T="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
B="${T}/build"; O="${T}/out"; mkdir -p "${B}" "${O}"
PY="${PY:-python3}"
: "${RTANH_PROTO:?set RTANH_PROTO to the prototype directory}" "${RTANH_S1:?set RTANH_S1 to the s1.f64 file}"
RS="$(dirname "${T}")/../rsilu/c"
BASE=(-std=c11 -fno-fast-math -Wall -Wextra -Wno-unused-parameter -Werror -pthread -I"${RTANH_PROTO}" -I"${RS}")
clang "${BASE[@]}" -O3 -mcpu=native -ffp-contract=off -o "${B}/proto_identity_neon" "${T}/proto_identity.c" -lm
clang "${BASE[@]}" -O3 -mcpu=native -ffp-contract=off -DRSILU_NO_NEON -o "${B}/proto_identity_port" "${T}/proto_identity.c" -lm
F_LO=0x31000000; F_HI=0x42000000
r() { echo "\"$1\": $2,"; }
{
  echo "{"
  r c_neon_s1 "$("${B}/proto_identity_neon" file "${RTANH_S1}")"
  r c_neon_F "$("${B}/proto_identity_neon" f32 ${F_LO} ${F_HI})"
  r c_port_s1 "$("${B}/proto_identity_port" file "${RTANH_S1}")"
  r c_port_F "$("${B}/proto_identity_port" f32 ${F_LO} ${F_HI})"
  r js_s1 "$(node "${T}/proto_identity.js" "${RTANH_PROTO}" file "${RTANH_S1}")"
  r js_F "$(node "${T}/proto_identity.js" "${RTANH_PROTO}" f32 $((F_LO)) $((F_HI)))"
  r py_s1 "$("${PY}" -I -B "${T}/proto_identity.py" "${RTANH_PROTO}" file "${RTANH_S1}")"
  r py_F "$("${PY}" -I -B "${T}/proto_identity.py" "${RTANH_PROTO}" f32 ${F_LO} ${F_HI})"
  echo "\"sha256\": {\"tanhx.h\": \"$(shasum -a 256 "${RTANH_PROTO}/tanhx.h" | cut -c1-64)\", \"tanhx.js\": \"$(shasum -a 256 "${RTANH_PROTO}/tanhx.js" | cut -c1-64)\", \"tanhx_ref.py\": \"$(shasum -a 256 "${RTANH_PROTO}/tanhx_ref.py" | cut -c1-64)\", \"s1\": \"$(shasum -a 256 "${RTANH_S1}" | cut -c1-64)\"}"
  echo "}"
} > "${B}/proto_identity.raw.json"
"${PY}" -I -B - "${B}/proto_identity.raw.json" "${O}/proto_identity.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
diffs = {k: {f: v for f, v in r.items() if f.startswith("diff")} for k, r in d.items() if k != "sha256"}
d["total_differences"] = sum(sum(v.values()) for v in diffs.values())
d["n_s1"] = d["c_neon_s1"]["n"]; d["n_F"] = d["c_neon_F"]["n"]
d["same_n_everywhere"] = all(r["n"] == (d["n_s1"] if k.endswith("s1") else d["n_F"]) for k, r in d.items() if isinstance(r, dict) and "n" in r)
d["passed"] = d["total_differences"] == 0 and d["same_n_everywhere"] and d["n_F"] == 285212672
json.dump(d, open(sys.argv[2], "w"), indent=1)
print(json.dumps({"passed": d["passed"], "n_s1": d["n_s1"], "n_F": d["n_F"], "total_differences": d["total_differences"]}))
sys.exit(0 if d["passed"] else 1)
PYEOF
