"""Exhaustive sweep of fastexpf over all 2^32 float32 bit patterns (tests/fastexpf_check.c, mode "sweep", default build
-O3 -mcpu=native -ffp-contract=off): every entry point against the scalar function, NaN results, and the error of every
result against e^x (reference crexp.h: RN53(e^x)). Inputs where RN53(e^x) lies exactly on a float32 rounding boundary
(RN24(e^x) not decidable from it) are listed by the C program and decided here with mpmath (300 bits).
Also compares the per-range numbers with the float32 prototype's table (runs/f32-fwd/native-f32/out/expf-err.jsonl,
2026-11-04: same algorithm, same ranges, same error definition), checks monotonicity (no decreasing step over all non-NaN
inputs) and pins the hash of all 2^32 scalar results (GOLDEN_HASH: a change of any result fails; if the algorithm is ever
changed on purpose, update it together with the README). Env THREADS (default 8). Writes tests/out/fastexpf_sweep.json.
Exit status: 0 only if passed, 1 otherwise."""
import json
import os
import platform
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
B = os.path.join(HERE, "build")
O = os.path.join(HERE, "out")
ARCH = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"
THREADS = os.environ.get("THREADS", "8")
BOUND_ULP = 1.0353  # README / header: max error over all inputs is 1.03523 ulp (printed with 6 decimals, compared unrounded)
GOLDEN_HASH = "638ce44ac17e5675"  # all 2^32 scalar results, hashed as in fastexpf_check.c (2026-11-04)
# the prototype's table (expf-err.jsonl): range bits -> (n, max ulp, > 0.5 ulp, > 1 ulp)
PROTO = {
    ("0x80000000", "0xc2aeac4f"): (1118743632, 1.0352, 9036169, 280),
    ("0xc2aeac50", "0xc2dc0000"): (2970545, 0.7494, 45143, 0),
    ("0xc2dc0001", "0xff800000"): (1017380864, 0.0012, 0, 0),
    ("0x00000001", "0x42b17217"): (1118925335, 1.0313, 8259911, 240),
    ("0x42b17218", "0x7f800000"): (1020169705, 0.0000, 0, 0),
}

exe = os.path.join(B, "fastexpf_check")
os.makedirs(B, exist_ok=True)
os.makedirs(O, exist_ok=True)
subprocess.run(f"clang -std=c11 -O3 {ARCH} -ffp-contract=off -Wall -Wextra -Werror -pthread -o {exe} {os.path.join(HERE, 'fastexpf_check.c')} -lm",
               shell=True, check=True)
r = subprocess.run(["nice", "-n", "10", exe, "sweep", THREADS], capture_output=True, text=True, check=True)
d = json.loads(r.stdout)

# ambiguous RN24(e^x): decide with mpmath (the C program lists up to 4 per chunk; all must be listed to decide them all)
amb_listed = [x for rg in d["ranges"] for x in rg["ambiguous_x"]]
d["rn_ambiguous_resolved"] = []
if d["rn_ambiguous"]:
    import mpmath as mp
    sys.path.insert(0, os.path.join(HERE, "..", "tools"))
    from fastexpf_model import bits32, rn32  # noqa: E402
    from fractions import Fraction as Q

    def mpq(v):
        s, m, e, _ = v._mpf_
        q = Q(int(m)) * (Q(2) ** int(e))
        return -q if s else q
    for xs in amb_listed:
        x = struct.unpack("<f", struct.pack("<I", int(xs, 16)))[0]
        with mp.workprec(300):
            rn = bits32(rn32(mpq(mp.exp(mp.mpf(x)))))
        d["rn_ambiguous_resolved"].append({"x": xs, "rn_exp": f"0x{rn:08x}"})
d["rn_ambiguous_all_listed"] = len(amb_listed) == d["rn_ambiguous"]

rep = {}
for rg in d["ranges"]:
    key = tuple(rg["bits"])
    if key in PROTO:
        n, mx, oh, oo = PROTO[key]
        rep[rg["range"]] = n == rg["n"] and abs(mx - rg["max_ulp"]) < 5e-5 and oh == rg["over_half_ulp"] and oo == rg["over_one_ulp"]
d["reproduces_prototype_table"] = rep
d["max_ulp_within_documented_bound"] = d["max_ulp"] < BOUND_ULP
d["golden_hash"] = GOLDEN_HASH
d["hash_equals_golden"] = d["hash"] == GOLDEN_HASH
d["over_half_equals_not_rn"] = all(rg["over_half_ulp"] == rg["not_rn"] for rg in d["ranges"])
d["passed"] = bool(d["passed"] and d["n"] == 1 << 32 and d["max_ulp_within_documented_bound"] and all(rep.values()) and len(rep) == 5
                   and d["rn_ambiguous_all_listed"] and d["over_half_equals_not_rn"] and d["hash_equals_golden"]
                   and d["monotone_violations"] == 0)
PT.write_json(os.path.join(O, "fastexpf_sweep.json"), d)
print(json.dumps({k: v for k, v in d.items() if k != "ranges"}))
sys.exit(0 if d["passed"] else 1)
