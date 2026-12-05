"""Constants of fastexpf (the fast float32 exp, c/fastexpf.h and js/fastexpf.js), with their provenance checked by mpmath.

Run:   python3 -B tools/fastexpf_constants.py           prints the analysis, writes fastexpf_constants.json and the generated
                                                       blocks of c/fastexpf.h and js/fastexpf.js (BEGIN/END GENERATED)
       python3 -B tools/fastexpf_constants.py --check   recomputes everything and fails if any of those files differs;
                                                       the last stdout line is a JSON summary

What is checked (mpmath, 200 bits):
  LOG2E = RN24(1/ln2), LN2HI = RN24(ln2), LN2LO = RN24(ln2 - LN2HI)          (RN24 = nearest float32, ties to even)
  C2..C6: the float32 minimax coefficients of q(r) in e^r ~ 1 + r + r^2 q(r) (relative error, Lawson-weighted least
    squares on 4001 Chebyshev points of [-ln2/2, ln2/2], then rounded to float32; the fit of the float32 prototype,
    runs/f32-fwd/native-f32/tools/fit_expf.py, 2026-11-04). The fit is rerun here (numpy) and must give the same
    float32 coefficients ("refit_equal"); their approximation error is measured on the whole reduced range [-RMAX, RMAX].
  RMAX: a bound on |r| for every float32 input (derivation in reduction_bound()).
  Self-test vectors: inputs (specials, range edges, the |n| = 125 / 126 switch, ties of n = rint(t) -- every tie in
    [-110, 89] where half-up rounding would give another result --, the worst inputs of the exhaustive sweep) and fastexpf's own result bits from the exact model tools/fastexpf_model.py (not RN(e^x):
    fastexpf is not correctly rounded; the json also lists RN(e^x) and the error in ulp for each).
"""
import json
import math
import os
import sys
from fractions import Fraction as Q

import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from fastexpf_model import bits32, f32, model_bits, pow2, rn32  # noqa: E402

CHECK = "--check" in sys.argv
mp.mp.prec = 200
LN2 = mp.log(2)


def mpq(v):
    """mpf -> exact Fraction"""
    sgn, m, e, _ = mp.mpf(v)._mpf_  # (sign, mantissa, exponent, bitcount); man_exp would drop the sign
    q = Q(int(m)) * pow2(int(e))
    return -q if sgn else q


def hexf(f):
    """float32 value as a C hex-float literal without trailing zeros, e.g. 0x1.715476p+0"""
    if f < 0:
        return "-" + hexf(-f)
    h = f.hex()  # 0x1.7154760000000p+0
    mant, ex = h.split("p")
    mant = mant.rstrip("0").rstrip(".")
    return f"{mant}p{ex}"


def lit(f):
    s = repr(f)
    assert float(s) == f
    return s


# ------------------------------------------------------------------ the constants (values of the float32 prototype)
K = {
    "LOG2E": float.fromhex("0x1.715476p+0"),
    "LN2HI": float.fromhex("0x1.62e43p-1"),
    "LN2LO": float.fromhex("-0x1.05c61p-29"),
    "C2": float.fromhex("0x1.fffffep-2"),
    "C3": float.fromhex("0x1.555492p-3"),
    "C4": float.fromhex("0x1.555682p-5"),
    "C5": float.fromhex("0x1.1239b2p-7"),
    "C6": float.fromhex("0x1.6bd8fep-10"),
}
for k, v in K.items():
    assert rn32(Q(v)) == v, f"{k} is not a float32"

R = {"constants": {}, "checks": {}}
ok = True


def chk(name, cond):
    global ok
    R["checks"][name] = bool(cond)
    ok = ok and bool(cond)


chk("LOG2E = RN24(1/ln2)", K["LOG2E"] == rn32(mpq(1 / LN2)))
chk("LN2HI = RN24(ln2)", K["LN2HI"] == rn32(mpq(LN2)))
chk("LN2LO = RN24(ln2 - LN2HI)", K["LN2LO"] == rn32(mpq(LN2) - Q(K["LN2HI"])))
prov = {
    "LOG2E": "RN24(1/ln2)",
    "LN2HI": "RN24(ln2) (21 significant bits)",
    "LN2LO": "RN24(ln2 - LN2HI)",
    "C2": "minimax q(r), coefficient of r^0 (float32)",
    "C3": "minimax q(r), coefficient of r^1 (float32)",
    "C4": "minimax q(r), coefficient of r^2 (float32)",
    "C5": "minimax q(r), coefficient of r^3 (float32)",
    "C6": "minimax q(r), coefficient of r^4 (float32)",
}
for k, v in K.items():
    R["constants"][k] = {"hex": hexf(v), "decimal": lit(v), "bits": f"0x{bits32(v):08x}", "provenance": prov[k]}
R["ln2_split_error_log2"] = float(mp.log(abs(mp.mpf(K["LN2HI"]) + mp.mpf(K["LN2LO"]) - LN2), 2))


# ------------------------------------------------------------------ reduction range
def reduction_bound():
    """|r| <= RMAX for every float32 input. After the clamp |x| <= 110; t = RN24(x LOG2E), |t| < 159 < 256, so
    |t - x LOG2E| <= 2^-17 (half an ulp in [128, 256)); n = rint(t), |t - n| <= 1/2. Hence
        |x - n ln2| = ln2 |x/ln2 - n| <= ln2 (1/2 + 2^-17 + 110 |1/ln2 - LOG2E|).
    The computed r = RN24(RN24(x - n LN2HI) - n LN2LO) differs from x - n ln2 by n |LN2HI + LN2LO - ln2| plus the two
    roundings (half an ulp of a value < 1 each, <= 2^-25 together); everything is bounded crudely by + 2^-20."""
    a = mp.mpf(1) / 2 + mp.mpf(2) ** -17 + 110 * abs(1 / LN2 - mp.mpf(K["LOG2E"]))
    return float(LN2 * a + mp.mpf(2) ** -20)


RMAX = reduction_bound()
R["RMAX"] = RMAX
R["RMAX_over_half_ln2"] = float(RMAX / (LN2 / 2))


def poly_relerr(L, npts=20001):
    """max |(1 + r + r^2 q(r)) / e^r - 1| on a grid of [-L, L] (exact arithmetic with the float32 coefficients)"""
    c = [mp.mpf(K[f"C{i}"]) for i in range(2, 7)]
    m = mp.mpf(0)
    with mp.workprec(120):
        for i in range(npts):
            X = mp.mpf(-L) + 2 * mp.mpf(L) * i / (npts - 1)
            q = mp.mpf(0)
            for v in reversed(c):
                q = q * X + v
            p = 1 + X + X * X * q
            m = max(m, abs(p / mp.exp(X) - 1))
    return float(m)


R["poly_relerr_half_ln2"] = poly_relerr(float(LN2 / 2))
R["poly_relerr_RMAX"] = poly_relerr(RMAX)
R["poly_relerr_RMAX_in_ulp_at_1"] = R["poly_relerr_RMAX"] / 2.0 ** -23


# ------------------------------------------------------------------ refit (the prototype's fit, numpy)
def refit():
    try:
        import numpy as np
    except ImportError:
        return None
    mp_ = mp.mp.dps
    mp.mp.dps = 50
    try:
        L = float(mp.log(2) / 2)
        N = 4001
        r = np.sort(np.cos(np.pi * (np.arange(N) + 0.5) / N) * L)
        ex = np.array([float(mp.exp(mp.mpf(x))) for x in r])
        t = np.array([float((mp.exp(mp.mpf(x)) - 1 - mp.mpf(x)) / mp.mpf(x) ** 2) if x != 0 else 0.5 for x in r])
        A = np.vander(r, 5, increasing=True)
        wt = r ** 2 / ex
        w = np.ones(N)
        for _ in range(200):
            W = w * wt
            c, *_ = np.linalg.lstsq(A * W[:, None], t * W, rcond=None)
            e = np.abs((A @ c - t) * wt)
            w = w * e
            w /= w.sum()
            w = np.maximum(w, 1e-30)
        return [float(v) for v in np.float32(c)]
    finally:
        mp.mp.dps = mp_


rf = refit()
R["refit"] = None if rf is None else [hexf(v) for v in rf]
R["refit_equal"] = None if rf is None else rf == [K[f"C{i}"] for i in range(2, 7)]
if rf is not None:
    chk("refit gives the same float32 coefficients", R["refit_equal"])


# ------------------------------------------------------------------ self-test vectors
def near(v, k):
    """the float32 nearest to v and its k neighbours on each side (bit patterns)"""
    u = bits32(rn32(mpq(v)))
    return [u + d for d in range(-k, k + 1)]


def tie_inputs():
    """float32 x with RN24(x LOG2E) exactly k + 1/2 for k in {0, 1, 2, 125} and their negatives (the first one found
    near each; n = rint(t) is a tie: rounds to even). These six (125.5 has none) do not tell ties-to-even from half-up:
    see all_ties()."""
    out = []
    for h in (0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 125.5, -125.5):
        u0 = bits32(rn32(mpq(mp.mpf(h) / mp.mpf(K["LOG2E"]))))
        for d in range(-4096, 4097):
            u = u0 + d
            if rn32(Q(f32(u)) * Q(K["LOG2E"])) == h:
                out.append(u)
                break
    return out


def all_ties():
    """every float32 x in [-110, 89] with t = RN24(x LOG2E) exactly a half-integer (all of them: for each h = k + 1/2
    with |h| < 160 the x near h / LOG2E are scanned; ulp(t) <= 2 ulp(x) LOG2E, so +-8 bit patterns cover every x with
    RN24(x LOG2E) = h). Returns (all ties, those where half-up rounding of t gives another result)."""
    ties = set()
    for k in range(-160, 160):
        h = k + 0.5
        u0 = bits32(rn32(mpq(mp.mpf(h) / mp.mpf(K["LOG2E"]))))
        for d in range(-8, 9):
            u = u0 + d
            x = f32(u)
            if -110 <= x <= 89 and rn32(Q(x) * Q(K["LOG2E"])) == h:
                assert d not in (-8, 8), "scan window too small"
                ties.add(u)
    ties = sorted(ties, key=lambda u: f32(u))
    disc = [u for u in ties if model_bits(u, K) != model_bits(u, K, half_up=True)]
    return ties, disc


TIES, TIES_DISC = all_ties()
R["ties_all"] = [f"0x{u:08x}" for u in TIES]
R["ties_half_up_differs"] = [f"0x{u:08x}" for u in TIES_DISC]
chk("ties exist where half-up rint gives another result (selftest can tell the tie rules apart)", len(TIES_DISC) > 0)


ST = []
ST += [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x80800000, 0x33800000, 0xB3800000]  # zeros, tiny
ST += [0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000, 0x40000000, 0x41200000, 0xC1200000, 0xC1A00000, 0xC2480000]  # 1, -1, .5, 2, 10, -10, -20, -50
ST += [bits32(float.fromhex(h)) for h in ("-0x1.76fe08p+2", "0x1.abae6p+4", "-0x1.601a64p+6", "-0x1.d2259ap+3")]  # sweep's worst
ST += [0x42B17217, 0x42B17218, 0x42B20000, 0x42C80000, 0x7F7FFFFF, 0x7F800000]  # last finite, first overflow, 89, 100, max, inf
ST += [0xC2AEAC4F, 0xC2AEAC50]  # last normal result, first subnormal result
ST += near(mp.log(mp.mpf(2) ** -150), 1)  # where results reach 0
ST += near(mp.log(mp.mpf(2) ** -149), 0)
ST += [0xC2DC0000, 0xC2DC0001, 0xC47A0000, 0xFF7FFFFF, 0xFF800000]  # -110, below, -1000, -max, -inf
ST += near(125.5 * LN2, 1) + near(-125.5 * LN2, 1)  # |n| = 125 / 126 switch
ST += [bits32(88.0), bits32(-87.0), bits32(-100.0)]
ST += tie_inputs()
ST += TIES_DISC  # ties where ties-to-even matters (half-up rint gives another result)
ST += [0x7FC00000, 0xFFC01234, 0x7F800001, 0xFF812345]  # NaNs: quiet, negative quiet with payload, signalling, negative signalling
ST = sorted(set(u & 0xFFFFFFFF for u in ST), key=ST.index)
ST_Y = [model_bits(u, K) for u in ST]


def rn_exp_bits(u):
    x = f32(u)
    if math.isnan(x):
        return None
    if x == -math.inf:
        return 0
    if x == math.inf:
        return 0x7F800000
    if x > 89:
        return 0x7F800000
    if x < -110:
        return 0
    with mp.workprec(300):
        return bits32(rn32(mpq(mp.exp(mp.mpf(x)))))


def ulp_err(u, y):
    x = f32(u)
    if math.isnan(x) or abs(x) == math.inf or x > 89 or x < -110:
        return 0.0
    with mp.workprec(300):
        t = mp.exp(mp.mpf(x))
        e = max(int(mp.floor(mp.log(t, 2))), -126)
        yv = f32(y)
        if yv == math.inf:
            return float("inf")
        return float(abs(mp.mpf(yv) - t) / mp.mpf(2) ** (e - 23))


R["selftest"] = [{"x": f"0x{u:08x}", "x_value": repr(f32(u)), "y": f"0x{y:08x}",
                  "rn_exp": None if rn_exp_bits(u) is None else f"0x{rn_exp_bits(u):08x}", "err_ulp": (lambda e: round(e, 4) if math.isfinite(e) else "inf")(ulp_err(u, y))}
                 for u, y in zip(ST, ST_Y)]
R["selftest_ties_found"] = len(tie_inputs())
R["ties_total"] = len(TIES)
R["ties_half_up_differs_count"] = len(TIES_DISC)
R["passed_checks"] = ok


# ------------------------------------------------------------------ emit
def c_block():
    o = ["/* BEGIN GENERATED by tools/fastexpf_constants.py -- do not edit by hand */"]
    for k in K:
        v = K[k]
        h = hexf(v) + "f"
        if v < 0:
            h = f"({h})"
        o.append(f"#define FASTEXPF__{k} {h}  /* {prov[k]} = {lit(v)} */")
    o.append(f"/* self-test: input bits and fastexpf's result bits (exact model tools/fastexpf_model.py; NaN -> quiet NaN, same sign / payload) */")
    o.append(f"#define FASTEXPF__NST {len(ST)}")
    o.append("static const uint32_t fastexpf__st[FASTEXPF__NST][2] = {")
    for i in range(0, len(ST), 4):
        o.append("  " + " ".join(f"{{0x{u:08x}u, 0x{y:08x}u}}," for u, y in zip(ST[i:i + 4], ST_Y[i:i + 4])))
    o.append("};")
    o.append("/* END GENERATED */")
    return "\n".join(o)


def js_block():
    o = ["  // BEGIN GENERATED by tools/fastexpf_constants.py -- do not edit by hand"]
    for k in K:
        o.append(f"  const {k} = {lit(K[k])}; // {prov[k]} = {hexf(K[k])}")
    o.append("  // self-test: [input bits, result bits] (exact model tools/fastexpf_model.py; NaN results: any NaN)")
    o.append("  const ST = [")
    for i in range(0, len(ST), 4):
        o.append("    " + " ".join(f"[0x{u:08x}, 0x{y:08x}]," for u, y in zip(ST[i:i + 4], ST_Y[i:i + 4])))
    o.append("  ];")
    o.append("  // END GENERATED")
    return "\n".join(o)


def splice(path, block):
    src = open(path).read()
    i = src.index("BEGIN GENERATED")
    i = src.rfind("\n", 0, i) + 1
    k = src.index("END GENERATED", i)
    k = src.index("\n", k) + 1
    return src[:i] + block + "\n" + src[k:]


targets = {os.path.join(ROOT, "fastexpf_constants.json"): json.dumps(R, indent=1, allow_nan=False) + "\n"}  # strict JSON (node reads it)
for path, block in ((os.path.join(ROOT, "c", "fastexpf.h"), c_block()), (os.path.join(ROOT, "js", "fastexpf.js"), js_block())):
    if os.path.exists(path):
        targets[path] = splice(path, block)
bad = []
for path, content in targets.items():
    old = open(path).read() if os.path.exists(path) else None
    if CHECK:
        if old != content:
            bad.append(os.path.relpath(path, ROOT))
    elif old != content:
        open(path, "w").write(content)
        print("wrote", os.path.relpath(path, ROOT))
summary = {"in_sync": not bad, "differs": bad, "checks_passed": ok, "checks": R["checks"], "refit_equal": R["refit_equal"],
           "RMAX": RMAX, "poly_relerr_half_ln2": R["poly_relerr_half_ln2"], "poly_relerr_RMAX": R["poly_relerr_RMAX"],
           "selftest_vectors": len(ST), "ties_found": R["selftest_ties_found"], "ties_total": len(TIES),
           "ties_half_up_differs": len(TIES_DISC)}
if not CHECK:
    print(json.dumps({k: v for k, v in R.items() if k not in ("selftest",)}, indent=1))
print(json.dumps(summary))
sys.exit(0 if (ok and (not CHECK or not bad)) else 1)
