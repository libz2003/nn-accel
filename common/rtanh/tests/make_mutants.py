"""Negative controls for run_parity.sh: mutated copies of c/rtanh.h, each with ONE plausible implementation fault, written to
tests/build/mut/<name>/rtanh.h (rsilu.h included by absolute path). run_parity.sh compiles c_parity.c against each with the production
flags and compare_parity.py requires that the parity comparison sees it (outputs differ from JS), except for the two threshold mutants:
moving c by one ulp changes no output (RTanh is exactly +-1 on both sides of c, see the README), so those must be caught by
check_literals.py and tools/make_rtanh.py --check instead (they are, see tests/out/literals.json).
Every substitution must match the expected number of times, so no mutant is silently equal to the header.
usage: make_mutants.py            prints the mutant names, one per line"""
import json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
H = open(os.path.join(ROOT, "c", "rtanh.h"), encoding="utf-8").read()
RSILU = os.path.normpath(os.path.join(ROOT, "..", "rsilu", "c", "rsilu.h"))
J = json.load(open(os.path.join(ROOT, "rtanh.json"), encoding="utf-8"))
OUT = os.path.join(HERE, "build", "mut")


def sub(text, old, new, count):
    k = text.count(old)
    if k != count:
        raise SystemExit(f"make_mutants: {old!r} found {k} times, expected {count}")
    return text.replace(old, new)


def define(text, name, v):
    pat = re.compile(r"^(#define " + name + r" )(\S+)( +/\*)", re.M)
    m = list(pat.finditer(text))
    if len(m) != 1:
        raise SystemExit(f"make_mutants: #define {name} not found once")
    return pat.sub(lambda mm: mm.group(1) + repr(v) + mm.group(3), text)


base = sub(H, '#include "../../rsilu/c/rsilu.h"', f'#include "{RSILU}"', 1)
M = {}
# 1-ulp changes of every constant (up), and of p9 / q10 / p1 / q1 down
consts = [("C", J["c"])] + [(f"P{k}", v) for k, v in enumerate(J["p"])] + [(f"Q{k}", v) for k, v in enumerate(J["q"])]
for nm, v in consts:
    M[f"coef_{nm}_up1ulp" if nm != "C" else "threshold_up1ulp"] = define(base, "RTANH_" + nm, math.nextafter(v, math.inf))
for nm, v in [("C", J["c"]), ("P9", J["p"][9]), ("Q10", J["q"][10]), ("P1", J["p"][1]), ("Q1", J["q"][1])]:
    M[f"coef_{nm}_down1ulp" if nm != "C" else "threshold_down1ulp"] = define(base, "RTANH_" + nm, math.nextafter(v, -math.inf))
# y = x * (P / Q) instead of (x * P) / Q
t = sub(base, "  double y = x * P; RSILU_KEEP(y);\n  y = y / Q;\n", "  double y = P / Q;\n  y = x * y;\n", 1)
M["order_divide_before_multiply"] = sub(t, "  float64x2_t y = vmulq_f64(x, P); RSILU_KEEP(y);\n  y = vdivq_f64(y, Q);\n",
                                        "  float64x2_t y = vdivq_f64(P, Q);\n  y = vmulq_f64(x, y);\n", 1)
# Estrin instead of Horner for P (products still barriered: only the order of evaluation changes)
lines = [l for l in base.split("\n")]
sc_first = "  double P = RTANH_P9 * s; RSILU_KEEP(P); P = P + RTANH_P8;"
i0 = lines.index(sc_first)
estrin_sc = ("  double s2 = s * s; RSILU_KEEP(s2); double s4 = s2 * s2; RSILU_KEEP(s4); double s8 = s4 * s4; RSILU_KEEP(s8);\n"
             "  double e0 = RTANH_P1 * s; RSILU_KEEP(e0); e0 = e0 + RTANH_P0;\n"
             "  double e1 = RTANH_P3 * s; RSILU_KEEP(e1); e1 = e1 + RTANH_P2;\n"
             "  double e2 = RTANH_P5 * s; RSILU_KEEP(e2); e2 = e2 + RTANH_P4;\n"
             "  double e3 = RTANH_P7 * s; RSILU_KEEP(e3); e3 = e3 + RTANH_P6;\n"
             "  double e4 = RTANH_P9 * s; RSILU_KEEP(e4); e4 = e4 + RTANH_P8;\n"
             "  e1 = e1 * s2; RSILU_KEEP(e1); e0 = e0 + e1; e3 = e3 * s2; RSILU_KEEP(e3); e2 = e2 + e3;\n"
             "  e2 = e2 * s4; RSILU_KEEP(e2); e0 = e0 + e2; e4 = e4 * s8; RSILU_KEEP(e4);\n"
             "  double P = e0 + e4;")
assert all(lines[i0 + k].lstrip().startswith("P = P * s;") for k in range(1, 9)), "make_mutants: scalar P block changed"
lines[i0:i0 + 9] = estrin_sc.split("\n")
nv_first = "  float64x2_t P = vmulq_f64(vdupq_n_f64(RTANH_P9), s); RSILU_KEEP(P); P = vaddq_f64(P, vdupq_n_f64(RTANH_P8));"
j0 = lines.index(nv_first)
assert all(lines[j0 + k].lstrip().startswith("RSILU_MA2(P, s,") for k in range(1, 9)), "make_mutants: NEON P block changed"
E = "vdupq_n_f64"
estrin_nv = (f"  float64x2_t s2 = vmulq_f64(s, s); RSILU_KEEP(s2); float64x2_t s4 = vmulq_f64(s2, s2); RSILU_KEEP(s4);\n"
             f"  float64x2_t s8 = vmulq_f64(s4, s4); RSILU_KEEP(s8);\n"
             f"  float64x2_t e0 = vmulq_f64({E}(RTANH_P1), s); RSILU_KEEP(e0); e0 = vaddq_f64(e0, {E}(RTANH_P0));\n"
             f"  float64x2_t e1 = vmulq_f64({E}(RTANH_P3), s); RSILU_KEEP(e1); e1 = vaddq_f64(e1, {E}(RTANH_P2));\n"
             f"  float64x2_t e2 = vmulq_f64({E}(RTANH_P5), s); RSILU_KEEP(e2); e2 = vaddq_f64(e2, {E}(RTANH_P4));\n"
             f"  float64x2_t e3 = vmulq_f64({E}(RTANH_P7), s); RSILU_KEEP(e3); e3 = vaddq_f64(e3, {E}(RTANH_P6));\n"
             f"  float64x2_t e4 = vmulq_f64({E}(RTANH_P9), s); RSILU_KEEP(e4); e4 = vaddq_f64(e4, {E}(RTANH_P8));\n"
             f"  e1 = vmulq_f64(e1, s2); RSILU_KEEP(e1); e0 = vaddq_f64(e0, e1); e3 = vmulq_f64(e3, s2); RSILU_KEEP(e3); e2 = vaddq_f64(e2, e3);\n"
             f"  e2 = vmulq_f64(e2, s4); RSILU_KEEP(e2); e0 = vaddq_f64(e0, e2); e4 = vmulq_f64(e4, s8); RSILU_KEEP(e4);\n"
             f"  float64x2_t P = vaddq_f64(e0, e4);")
lines[j0:j0 + 9] = estrin_nv.split("\n")
M["order_estrin_for_P"] = "\n".join(lines)
# a multiply by the reciprocal instead of the division
t = sub(base, "  y = y / Q;\n", "  y = y * (1.0 / Q);\n", 1)
M["reciprocal_multiply"] = sub(t, "  y = vdivq_f64(y, Q);\n", "  y = vmulq_f64(y, vdivq_f64(vdupq_n_f64(1.0), Q));\n", 1)
# no clamp to [-1, 1]
t = sub(base, "  y = y > 1.0 ? 1.0 : y;\n  y = y < -1.0 ? -1.0 : y;\n", "", 1)
M["clamp_removed"] = sub(t, "  y = vbslq_f64(vcgtq_f64(y, one), one, y);\n  y = vbslq_f64(vcltq_f64(y, mone), mone, y);\n", "", 1)

os.makedirs(OUT, exist_ok=True)
for nm, text in M.items():
    if text == base:
        raise SystemExit(f"make_mutants: {nm} equals the header")
    d = os.path.join(OUT, nm)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "rtanh.h"), "w", encoding="utf-8").write(text)
    print(nm)
