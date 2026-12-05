"""Constants, tables and error bounds of crexp (correctly rounded exp), all computed with mpmath.

Run:   python3 -B tools/gen_constants.py            prints the analysis, writes constants.json and the generated blocks
                                                     of c/crexp.h and js/crexp.js (between the BEGIN/END GENERATED markers)
       python3 -B tools/gen_constants.py --check    recomputes everything and fails if any of those files differs

Nothing here is copied from another library: the table, the reduction constants and the polynomial come from mpmath
(working precision 600 bits; the polynomial from a weighted Remez exchange at 300 bits), and every error bound below is
derived step by step from the operation sequence of the code (see README.md, "误差分析").

Method (Tang's table-driven exp):
    x = kd * ln2/N + r,  kd = round(x * N/ln2),  N = 128,  |r| <= RMAX ~ ln2/256
    exp(x) = 2^q * 2^(j/N) * exp(r),  kd = 128 q + j,  0 <= j < 128
    2^(j/N) = Th[j] + Tl[j] (double-double table),  exp(r) - 1 = r + r^2/2 + r^3 (c3 + c4 r + c5 r^2 + c6 r^3)
The fast path returns the double-double s + yl with |s + yl - exp(x)/2^q| <= E_ABS (proved below); its rounding test
RN(s + RN(yl + E)) == RN(s + RN(yl - E)) then decides correct rounding. Otherwise the accurate path (integer fixed point,
192 then 384 fractional bits) is used.
"""
import json
import math
import os
import re
import struct
import sys

import mpmath as mp
from mpmath import mpf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CHECK = "--check" in sys.argv
mp.mp.prec = 600
LN2 = mp.log(2)
N = 128
LOGN = 7


def rn(v):
    """round an mpf (normal range) to the nearest double, ties to even"""
    with mp.workprec(600):
        f = float(mp.mpf(v))  # mpmath: context rounding is round-to-nearest
    assert abs(mpf(f) - v) <= abs(v) * mpf(2) ** -53, "rn"
    return f


def hu(M):
    """half an ulp of the largest double of magnitude <= M (normal range): |RN(z) - z| <= hu(M) whenever |z| <= M"""
    M = mpf(M)
    assert M > 0
    e = int(mp.floor(mp.log(M, 2)))
    while mpf(2) ** e > M:
        e -= 1
    while mpf(2) ** (e + 1) <= M:
        e += 1
    return mpf(2) ** (max(e, -1022) - 53)


def bits_of(f):
    return int.from_bytes(struct.pack("<d", f), "little")


def nbits(f):
    """number of significant bits of a double"""
    m, e = math.frexp(abs(f))
    n = 53
    mi = int(m * 2 ** 53)
    while mi and mi % 2 == 0:
        mi //= 2
        n -= 1
    return n


def trunc_bits(v, nb):
    """truncate an mpf to nb significant bits (toward zero)"""
    m, e = mp.frexp(v)
    s = mp.floor(abs(m) * 2 ** nb)
    return mp.sign(m) * mp.ldexp(s, e - nb)


def log2s(v):
    v = mpf(v)
    return float(mp.log(v, 2)) if v > 0 else float("-inf")


R = {}  # everything that goes into constants.json
notes = []


def note(s):
    notes.append(s)
    print(s)


# ------------------------------------------------------------------ reduction constants
IL = rn(N / LN2)                      # RN(128/ln2), used as kd = round(x*IL)
SHIFT = 6755399441055744.0            # 1.5 * 2^52: RN(v + SHIFT) - SHIFT = nearest integer of v for |v| < 2^51
L = LN2 / N
L1 = rn(L)                            # fma variant: x - kd*L1 is exact (one fma)
L2 = rn(L - mpf(L1))
L3 = L - mpf(L1) - mpf(L2)
L1J = trunc_bits(L, 36)               # no-fma variant (JS / C without fma): 36-bit pieces, kd*L1J and kd*L2J exact
L2J = trunc_bits(L - L1J, 36)
L3J = rn(L - L1J - mpf(L2J))
L4J = L - L1J - L2J - mpf(L3J)
L1J, L2J = float(L1J), float(L2J)
assert nbits(L1J) <= 36 and nbits(L2J) <= 36
FAST_LIM = 708.0                      # fast path for |x| <= 708
KDMAX = int(mp.floor(FAST_LIM * mpf(IL) + mpf(1) / 2 + mpf(10) ** -6))
assert KDMAX == 130743 and KDMAX < 2 ** 17       # kd*L1J, kd*L2J exact (17 + 36 bits)
R["reduction"] = {
    "N": N, "IL": IL, "SHIFT": SHIFT, "L1": L1, "NL2": -L2, "L1J": L1J, "L2J": L2J, "NL3J": -L3J,
    "log2_abs_L3": log2s(abs(L3)), "log2_abs_L4J": log2s(abs(L4J)), "KDMAX": KDMAX, "FAST_LIM": FAST_LIM,
}
note(f"IL={IL!r} L1={L1!r} L2={L2!r} |L3|=2^{log2s(abs(L3)):.2f}  L1J={L1J!r} L2J={L2J!r} L3J={L3J!r} |L4J|=2^{log2s(abs(L4J)):.2f}")

# |rh| <= RMAX: kd = nearest integer of x*IL (fma variant) or of RN(x*IL) (no-fma variant), |x| <= 708
#   |x*N/ln2 - kd| <= 1/2 + |x|*|N/ln2 - IL| (+ 2^-53 |x*IL| without fma);  |rh - (x - kd ln2/N)| <= KDMAX*|L - L1| (fma)
#   or KDMAX*|L - L1J - L2J| + hu(RMAX) (no fma). RMAX below is ln2/256 * (1 + 2^-33), checked against both.
RMAX = LN2 / 256 * (1 + mpf(2) ** -33)
dev_fma = L * (FAST_LIM * abs(N / LN2 - mpf(IL))) + KDMAX * abs(L - mpf(L1))
dev_nofma = L * (FAST_LIM * abs(N / LN2 - mpf(IL)) + mpf(2) ** -53 * FAST_LIM * mpf(IL) * (1 + mpf(2) ** -52)) \
    + KDMAX * abs(L - mpf(L1J) - mpf(L2J)) + mpf(2) ** -62
assert LN2 / 256 + dev_fma < RMAX and LN2 / 256 + dev_nofma < RMAX
R["RMAX"] = float(RMAX)
note(f"RMAX = ln2/256*(1+2^-33) = {float(RMAX)!r}; needed excess fma {float(dev_fma):.3e}, no-fma {float(dev_nofma):.3e}")

# ------------------------------------------------------------------ table 2^(j/128) = Th + Tl
TH, TL = [], []
tau = mpf(0)
for j in range(N):
    v = mp.power(2, mpf(j) / N)
    th = rn(v)
    tl = rn(v - mpf(th))
    TH.append(th)
    TL.append(tl)
    tau = max(tau, abs(v - mpf(th) - mpf(tl)))
assert TH[0] == 1.0 and TL[0] == 0.0
THM = max(TH)
TLM = max(abs(t) for t in TL)
R["table"] = {"tau_max_abs": float(tau), "log2_tau": log2s(tau), "Th_max": THM, "Tl_max_abs": TLM}
note(f"table: |2^(j/128) - Th - Tl| <= 2^{log2s(tau):.2f}, max Th = {THM!r}, max |Tl| = 2^{log2s(TLM):.2f}")

# ------------------------------------------------------------------ polynomial: weighted Remez
# minimise max_{|r|<=RMAX} |r^3 (G(r) - p(r))|,  G(r) = (e^r - 1 - r - r^2/2) / r^3 = sum_{n>=0} r^n/(n+3)!,  deg p = 3


def G_series(r, prec_bits):
    s = mpf(0)
    t = mpf(1) / 6
    n = 0
    eps = mpf(2) ** -(prec_bits + 20)
    while True:
        s += t
        n += 1
        t = t * r / (n + 3)
        if abs(t) < eps:
            return s


def remez(a, deg=3, iters=80):
    """Remez exchange for min max_{|x|<=a} |x^3 (G(x) - p(x))|. Multi-point exchange when the error curve shows n+1
    alternating extrema, otherwise a single-point exchange with the global maximum (keeps the alternation)."""
    n = deg + 1
    pts = [-a * mp.cos(mp.pi * (mpf(i) / n) ** mpf("1.07")) for i in range(n + 1)]  # asymmetric start (symmetric nodes are singular)
    best = None
    for it in range(iters):
        A = mp.matrix(n + 1, n + 1)
        b = mp.matrix(n + 1, 1)
        for i, x in enumerate(pts):
            for jj in range(n):
                A[i, jj] = x ** 3 * x ** jj
            A[i, n] = (-1) ** i
            b[i] = x ** 3 * G_series(x, 300)
        sol = mp.lu_solve(A, b)
        c = [sol[jj] for jj in range(n)]
        h = sol[n]

        def E(x):
            p = mpf(0)
            for ci in reversed(c):
                p = p * x + ci
            return x ** 3 * (G_series(x, 300) - p)
        M = 4000
        xs = [-a + 2 * a * i / M for i in range(M + 1)]
        es = [E(x) for x in xs]
        ext = [xs[i] for i in range(M + 1) if (i == 0 or abs(es[i]) >= abs(es[i - 1])) and (i == M or abs(es[i]) >= abs(es[i + 1]))]
        ref = []
        for x0 in ext:
            lo, hi = max(-a, x0 - 2 * a / M), min(a, x0 + 2 * a / M)
            for _ in range(80):
                m1, m2 = lo + (hi - lo) * mpf("0.381966"), lo + (hi - lo) * mpf("0.618034")
                if abs(E(m1)) > abs(E(m2)):
                    hi = m2
                else:
                    lo = m1
            ref.append(((lo + hi) / 2, E((lo + hi) / 2)))
        xg, vg = max(ref, key=lambda t: abs(t[1]))
        runs = []
        for x, v in sorted(ref):
            if runs and mp.sign(v) == mp.sign(runs[-1][1]):
                if abs(v) > abs(runs[-1][1]):
                    runs[-1] = (x, v)
            else:
                runs.append((x, v))
        mx = abs(vg)
        if best is None or mx < best[1]:
            best = (c, mx)
        if mx / abs(h) < 1 + mpf(10) ** -12:
            break
        if len(runs) >= n + 1:
            while len(runs) > n + 1:
                runs.pop(0 if abs(runs[0][1]) < abs(runs[-1][1]) else -1)
            pts = [x for x, _ in runs]
        else:  # single exchange: put the global maximum into the reference, keeping alternating signs
            sg = mp.sign(vg)
            sgn = [mp.sign(E(p)) for p in pts]
            if xg < pts[0]:
                pts = [xg] + pts[1:] if sg == sgn[0] else [xg] + pts[:-1]
            elif xg > pts[-1]:
                pts = pts[:-1] + [xg] if sg == sgn[-1] else pts[1:] + [xg]
            else:
                i = max(ii for ii in range(n + 1) if pts[ii] <= xg)
                if i == n:
                    pts[n] = xg
                elif sg == sgn[i]:
                    pts[i] = xg
                else:
                    pts[i + 1] = xg
    return best


with mp.workprec(300):
    cR, remez_err = remez(RMAX)
C = [rn(ci) for ci in cR]                      # c3, c4, c5, c6 rounded to double
note(f"remez: max |r^3 (G - p)| = 2^{log2s(remez_err):.3f}; coefficients (double) {C}")


def poly_bound(coef, a, M=1 << 16):
    """rigorous sup_{|r|<=a} |E(r)|, E(r) = sum_{n>=3} r^n/n! - r^3 (c3 + c4 r + c5 r^2 + c6 r^3):
    on each cell [m - h/2, m + h/2] of a uniform grid, |E| <= |E(m)| + |E'(m)| h/2 + M2 h^2/8, M2 >= sup|E''| from the
    series with absolute values."""
    with mp.workprec(320):
        c = [mpf(x) for x in coef]
        d = [mpf(1) / mp.factorial(k) - c[k - 3] for k in range(3, 7)]   # coefficient of r^k, k = 3..6

        def E_and_dE(r):
            e = sum(d[k - 3] * r ** k for k in range(3, 7))
            de = sum(k * d[k - 3] * r ** (k - 1) for k in range(3, 7))
            t = r ** 7 / 5040
            dt = 7 * r ** 6 / 5040
            k = 7
            while abs(t) > mpf(2) ** -330 or abs(dt) > mpf(2) ** -330:
                e += t
                de += dt
                k += 1
                t = t * r / k
                dt = dt * r / (k - 1)
            return e, de
        M2 = sum(abs(d[k - 3]) * k * (k - 1) * a ** (k - 2) for k in range(3, 7))
        k = 7
        while True:
            term = k * (k - 1) * a ** (k - 2) / mp.factorial(k)
            M2 += term
            if term < mpf(2) ** -300:
                break
            k += 1
        M2 *= 2  # tail of the tail
        h = 2 * a / M
        best = mpf(0)
        for i in range(M):
            m = -a + h * (i + mpf(1) / 2)
            e, de = E_and_dE(m)
            best = max(best, abs(e) + abs(de) * h / 2 + M2 * h * h / 8)
        return best


EPS_POLY = poly_bound(C, RMAX)
note(f"polynomial error with double coefficients (rigorous grid bound): 2^{log2s(EPS_POLY):.3f}")
GMAX = max(abs(sum(mpf(C[k]) * r ** k for k in range(4))) for r in (-RMAX, RMAX))  # |p| is monotone on [-a, a]
R["poly"] = {"c3": C[0], "c4": C[1], "c5": C[2], "c6": C[3], "remez_err": float(remez_err), "eps_poly": float(EPS_POLY),
             "log2_eps_poly": log2s(EPS_POLY), "domain": float(RMAX), "pmax": float(GMAX)}


# ------------------------------------------------------------------ fast-path error bounds
def fast_bound(variant, E_try):
    """bound on |s + yl - exp(x)/2^q| (absolute, unscaled, value in [0.997, 1.995]) for the C fma variant ("fma")
    and the no-fma variant ("nofma" = JS = C without fma). Returns (total, yl_abs, terms)."""
    a = RMAX
    T = {}
    two53 = mpf(2) ** -53
    if variant == "fma":
        rl_abs = KDMAX * abs(mpf(L2)) * (1 + two53)                       # rl = RN(kd*NL2)
        d_rl = hu(KDMAX * abs(mpf(L2))) + KDMAX * abs(L3)                  # |rl - rho|, rho = -kd (ln2/N - L1)
    else:
        rl0 = hu(a)                                                        # TwoSum error of rh = RN(r1 - p2)
        p3 = KDMAX * abs(mpf(L3J)) * (1 + two53)
        rl_abs = (rl0 + p3) * (1 + two53)
        d_rl = hu(KDMAX * abs(mpf(L3J))) + hu(rl_abs) + KDMAX * abs(L4J)
    rho = rl_abs + d_rl
    T["reduction |rl - rho|"] = d_rl
    ph_abs = (a + a * a / 2) * (1 + two53)
    e1_abs = hu(a + a * a / 2) + (hu(a * a) / 2 if variant == "nofma" else 0)
    err_A = hu(e1_abs) + mpf(2) ** -1000                                   # rounding of e1 (+ underflow slack)
    T["e1 rounding"] = err_A
    # polynomial g ~ p(rh) = c3 + c4 rh + c5 rh^2 + c6 rh^3
    c3, c4, c5, c6 = [abs(mpf(v)) for v in C]
    a_abs = c3 + a * c4
    b_abs = c5 + a * c6
    err_a = hu(a_abs) + (hu(a * c4) if variant == "nofma" else 0)
    err_b = hu(b_abs) + (hu(a * c6) if variant == "nofma" else 0)
    err_sq = hu(a * a)
    sq_abs = a * a + err_sq
    g_abs = (a_abs + err_a) + sq_abs * (b_abs + err_b)
    err_g = hu(g_abs) + (hu(sq_abs * (b_abs + err_b)) if variant == "nofma" else 0)
    g_abs += err_g
    dg = err_g + err_a + a * a * err_b + err_sq * (b_abs + err_b)
    err_rh3 = a * err_sq + hu(a ** 3 * (1 + 2 * two53))
    rh3_abs = a ** 3 + err_rh3
    err_pgr = hu(rh3_abs * g_abs)
    pg_abs = rh3_abs * g_abs + err_pgr
    err_pg = EPS_POLY + err_rh3 * g_abs + a ** 3 * dg + err_pgr
    T["polynomial approximation"] = EPS_POLY
    T["polynomial evaluation"] = err_rh3 * g_abs + a ** 3 * dg + err_pgr
    Pmax = mp.exp(a) - 1
    Gm = GMAX
    # pl ~ e^(rh + rho) - 1 - ph
    if variant == "fma":
        c_abs = rl_abs * (1 + ph_abs)
        err_c = hu(c_abs)
        opr_term = pg_abs * two53                                          # |opr - (1 + rl)| <= 2^-53
        cross = rl_abs * err_pg + d_rl * a ** 3 * Gm                       # pg*rl - rho*rh^3*G
    else:
        c_abs = rl_abs * (1 + ph_abs) * (1 + two53)
        err_c = hu(rl_abs * ph_abs) + hu(c_abs)
        opr_term = 0
        cross = rho * a ** 3 * Gm                                          # rho*rh^3*G (not computed)
    c3_abs = c_abs + err_c + e1_abs + err_A
    err_c3 = hu(c3_abs)
    pl_abs = pg_abs * (1 + rl_abs + two53) + c3_abs + err_c3
    err_pl = hu(pl_abs)
    pl_abs += err_pl
    quad = rho * rho / 2 * mp.exp(rho) * (1 + Pmax)                        # (e^rho - 1 - rho)(1 + P)
    T["cross terms"] = cross + d_rl * (1 + ph_abs) + rho * (e1_abs + err_A) + quad
    T["pl rounding"] = opr_term + err_c + err_c3 + err_pl
    dp = err_pg + cross + d_rl * (1 + ph_abs) + rho * (e1_abs + err_A) + err_A + quad + opr_term + err_c + err_c3 + err_pl
    # reconstruction s + yl ~ (Th + Tl)(1 + ph + pl)
    thm, tlm = mpf(THM), mpf(TLM)
    res2 = hu(thm * (1 + ph_abs))                                          # |Th + Th*ph - s|
    if variant == "fma":
        e2_abs = res2
        err_e2 = hu(res2)
        m1_abs = tlm * (1 + ph_abs) * (1 + two53)
        err_m1 = hu(m1_abs)
    else:
        e2_abs = res2 + hu(thm * ph_abs)                                   # Fast2Sum error + Dekker low part
        err_e2 = hu(e2_abs)
        m1_abs = tlm * (1 + ph_abs) * (1 + two53)
        err_m1 = hu(tlm * ph_abs) + hu(m1_abs)
    m3_abs = m1_abs + err_m1 + e2_abs + err_e2
    err_m3 = hu(m3_abs)
    yl_abs = m3_abs + err_m3 + thm * pl_abs * (1 + two53)
    err_yl = hu(yl_abs) + (hu(thm * pl_abs) if variant == "nofma" else 0)
    yl_abs += err_yl
    T["table rounding"] = tau * (1 + mp.exp(a + rho))
    T["reconstruction rounding"] = tlm * pl_abs + err_e2 + err_m1 + err_m3 + err_yl
    total = (thm + tlm) * dp + tau * (1 + mp.exp(a + rho)) + tlm * pl_abs + err_e2 + err_m1 + err_m3 + err_yl + mpf(2) ** -1000
    slack = hu(yl_abs + E_try)                                             # RN(yl +- E) rounding
    T["rounding-test slack"] = slack
    return total, slack, yl_abs, T, rl_abs


E_ABS = None
bounds = {}
for variant in ("fma", "nofma"):
    tot, slack, yl_abs, T, rl_abs = fast_bound(variant, mpf(2) ** -70)
    bounds[variant] = (tot, slack, yl_abs, T, rl_abs)
need = max(b[0] + b[1] for b in bounds.values())
# E: a double with 4 significant bits, >= need * (1 + 2^-10)
e = int(mp.floor(mp.log(need, 2)))
E_ABS = float(mp.ceil(need * (1 + mpf(2) ** -10) / mpf(2) ** (e - 3)) * mpf(2) ** (e - 3))
assert mpf(E_ABS) >= need * (1 + mpf(2) ** -10) and nbits(E_ABS) <= 4
for variant in ("fma", "nofma"):        # re-check with the final E (slack depends on E)
    tot, slack, yl_abs, T, rl_abs = fast_bound(variant, mpf(E_ABS))
    assert tot + slack <= mpf(E_ABS)
    bounds[variant] = (tot, slack, yl_abs, T, rl_abs)
R["fast_bound"] = {}
for variant, (tot, slack, yl_abs, T, rl_abs) in bounds.items():
    R["fast_bound"][variant] = {
        "total_abs": float(tot), "log2_total": log2s(tot), "test_slack": float(slack), "yl_abs_max": float(yl_abs),
        "rl_abs_max": float(rl_abs), "terms_log2": {k: log2s(v) for k, v in T.items()},
    }
    note(f"fast path [{variant}]: |s + yl - v| <= 2^{log2s(tot):.3f}  (yl <= 2^{log2s(yl_abs):.2f}, |rl| <= 2^{log2s(rl_abs):.2f})")
    for k, v in T.items():
        note(f"    {k:28s} 2^{log2s(v):8.3f}")
R["E_ABS"] = E_ABS
note(f"E = {E_ABS!r} = {E_ABS.hex()} = 2^{log2s(E_ABS):.3f}  (rounding test: RN(s + RN(yl + E)) == RN(s + RN(yl - E)))")
# probability that the test fails ~ 2E / ulp(s); s in [0.997, 2)
note(f"expected accurate-path rate for s in [1,2): ~2E/2^-52 = {float(2 * mpf(E_ABS) / mpf(2) ** -52):.2e}")

# ------------------------------------------------------------------ fast range: scaling is an exponent add
kmin, kmax = -KDMAX, KDMAX
qmin, jmin = kmin // 128, kmin % 128
qmax, jmax = kmax // 128, kmax % 128
umin = mp.power(2, mpf(jmin) / N) * mp.exp(-RMAX) * (1 - mpf(2) ** -50)   # smallest unscaled value with q = qmin
assert qmin == -1022 and jmin >= 1 and umin >= 1          # biased exponent of the result >= 1023 - 1022 = 1
assert qmax == 1021                                        # unscaled < 2: biased exponent <= 1023 + 1021 < 2047
# every x with |x| <= 708 has exp(x) in the normal range, so RN commutes with the exact scaling by 2^q
assert mp.exp(-FAST_LIM) > mpf(2) ** -1022 and mp.exp(FAST_LIM) < mpf(2) ** 1023
R["fast_range"] = {"lim": FAST_LIM, "q_min": qmin, "j_at_q_min": jmin, "q_max": qmax}

# ------------------------------------------------------------------ special ranges
X_OVF = 709.79   # x > X_OVF: RN(e^x) = +inf
X_UNF = -745.14  # x < X_UNF: RN(e^x) = +0
assert mp.exp(mpf(X_OVF)) > (2 - mpf(2) ** -53) * mpf(2) ** 1023
assert mp.exp(mpf(X_UNF)) < mpf(2) ** -1075
# exact thresholds (for the tests and the README)
xo = rn(mp.log((2 - mpf(2) ** -53) * mpf(2) ** 1023))
while mp.exp(mpf(xo)) >= (2 - mpf(2) ** -53) * mpf(2) ** 1023:
    xo = math.nextafter(xo, -math.inf)
while mp.exp(mpf(math.nextafter(xo, math.inf))) < (2 - mpf(2) ** -53) * mpf(2) ** 1023:
    xo = math.nextafter(xo, math.inf)
xu = rn(mp.log(mpf(2) ** -1075))
while mp.exp(mpf(xu)) > mpf(2) ** -1075:
    xu = math.nextafter(xu, -math.inf)
while mp.exp(mpf(math.nextafter(xu, math.inf))) <= mpf(2) ** -1075:
    xu = math.nextafter(xu, math.inf)
xs = rn(mp.log(mpf(2) ** -1022))
R["thresholds"] = {"X_OVF": X_OVF, "X_UNF": X_UNF, "largest_finite": xo, "largest_finite_hex": xo.hex(),
                   "largest_zero": xu, "largest_zero_hex": xu.hex(), "subnormal_below_approx": xs}
note(f"largest x with finite exp: {xo!r} ({xo.hex()}); largest x with exp = +0: {xu!r} ({xu.hex()}); subnormal below ~{xs!r}")
TINY = 2.0 ** -60   # |x| < TINY: RN(e^x) = 1 (true for |x| <= 2^-54)
R["TINY"] = TINY

# ------------------------------------------------------------------ accurate path (integer fixed point)
# R = X - k*LN2_F in units u = 2^-F (0 <= R < LN2_F), rho = R u 2^-S, Horner with truncations, S squarings.
S_HALVE = 8
LN2_BITS = 448
LN2W = int(mp.floor(LN2 * mpf(2) ** LN2_BITS))
LN2_WORDS = [(LN2W >> (32 * i)) & 0xFFFFFFFF for i in range(LN2_BITS // 32)]
INVLN2 = rn(1 / LN2)
KMAX = 1076                                                 # |floor(x/ln2)| for X_UNF <= x <= X_OVF
assert abs(math.floor(X_UNF / math.log(2))) <= KMAX and abs(math.floor(X_OVF / math.log(2))) <= KMAX
LEVELS = []
for F in (192, 384):
    rho_max = LN2 / mpf(2) ** S_HALVE
    d = 1
    while True:
        tail = rho_max ** (d + 1) / mp.factorial(d + 1) / (1 - rho_max / (d + 2))
        if tail <= mpf(2) ** -(F + 2):
            break
        d += 1
    u = mpf(2) ** -F
    alpha0 = u * mp.exp(rho_max) + tail                     # Horner (all truncations downward) + Taylor tail
    alpha = alpha0
    for _ in range(S_HALVE):
        alpha = 2 * alpha + u                               # squaring: (1 - a)^2 - u >= 1 - (2a + u)
    red = KMAX * u * (1 + mpf(2) ** -40)                    # |k| (ln2 - LN2_F u) and e^|.| - 1
    Dreal = 2 * (alpha + red) / u                           # |P - e^r 2^F| (e^(Ru) < 2), in units u
    D = 4096
    assert Dreal < D
    LEVELS.append({"F": F, "taylor_degree": d, "halvings": S_HALVE, "D_units": D, "D_needed": float(Dreal),
                   "log2_rel_err": log2s(D * u)})
    note(f"accurate path F={F}: Taylor degree {d}, {S_HALVE} squarings, |P - e^r 2^F| <= {float(Dreal):.1f} < D = {D} units "
         f"(relative <= 2^{log2s(D * u):.1f})")
R["accurate"] = {"LN2_BITS": LN2_BITS, "LN2_words_le32": [f"0x{w:08x}" for w in LN2_WORDS], "INVLN2": INVLN2,
                 "KMAX": KMAX, "levels": LEVELS}
R["notes"] = notes
R["generator"] = "tools/gen_constants.py (mpmath %s, prec 600; Remez at 300 bits)" % mp.__version__

# ------------------------------------------------------------------ self-test inputs (crexp_selftest / selfTest)
sys.path.insert(0, HERE)
from refexp import exp_rn_bits  # noqa: E402
nx = math.nextafter
ST_X = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1e-10, -1e-10, 0.1, -20.25, -49.875, 3.7, 100.0, -100.0, 700.25, -700.25,
        2.0 ** -53, 3 * 2.0 ** -53, 5 * 2.0 ** -53, -(2.0 ** -54), -(2.0 ** -54) * (1 + 2.0 ** -52), -3 * 2.0 ** -54,
        2.0 ** -54, 2.0 ** -60, 2.0 ** -1074, -(2.0 ** -1074), FAST_LIM, -FAST_LIM, nx(FAST_LIM, math.inf),
        nx(-FAST_LIM, -math.inf), 709.0, xo, nx(xo, math.inf), -720.5, -740.0, -745.0, xu, nx(xu, math.inf),
        -745.14, 709.79, 1e300, -1e300, math.inf, -math.inf, math.nan, 0.6931471805599453, -0.6931471805599453,
        float(L1) * 0.5]
assert len(ST_X) == 48
ST_Y = [exp_rn_bits(v) for v in ST_X]
R["selftest"] = [[f"0x{bits_of(v):016x}", f"0x{y:016x}"] for v, y in zip(ST_X, ST_Y)]

# ------------------------------------------------------------------ emit
def lit(f):
    """exact double literal accepted by C99/C++11 and JS: shortest round-trip decimal"""
    s = repr(f)
    assert float(s) == f
    return s


def c_block():
    out = []
    out.append("/* BEGIN GENERATED by tools/gen_constants.py -- do not edit by hand */")
    out.append(f"#define CREXP__IL {lit(IL)}            /* RN(128/ln2) = {IL.hex()} */")
    out.append(f"#define CREXP__SHIFT {lit(SHIFT)}       /* 1.5 * 2^52 */")
    out.append(f"#define CREXP__L1 {lit(L1)}         /* RN(ln2/128) = {L1.hex()} */")
    out.append(f"#define CREXP__NL2 ({lit(-L2)})       /* -RN(ln2/128 - L1) = {(-L2).hex()} */")
    out.append(f"#define CREXP__L1J {lit(L1J)}        /* ln2/128 cut to 36 bits = {L1J.hex()} */")
    out.append(f"#define CREXP__L2J {lit(L2J)}      /* next 36 bits = {L2J.hex()} */")
    out.append(f"#define CREXP__NL3J ({lit(-L3J)})    /* -RN(rest) = {(-L3J).hex()} */")
    for i, c in enumerate(C):
        out.append(f"#define CREXP__C{i + 3} {lit(c)}  /* {c.hex()} */")
    out.append(f"#define CREXP__E {lit(E_ABS)}       /* rounding-test bound = {E_ABS.hex()} = 2^{log2s(E_ABS):.3f} */")
    out.append(f"#define CREXP__FAST_LIM {lit(FAST_LIM)}")
    out.append(f"#define CREXP__X_OVF {lit(X_OVF)}")
    out.append(f"#define CREXP__X_UNF ({lit(X_UNF)})")
    out.append(f"#define CREXP__TINY {lit(TINY)}  /* 2^-60 */")
    out.append(f"#define CREXP__INVLN2 {lit(INVLN2)}  /* RN(1/ln2) */")
    for lv in LEVELS:
        out.append(f"#define CREXP__DEG{lv['F']} {lv['taylor_degree']}")
    out.append(f"#define CREXP__HALVE {S_HALVE}")
    out.append(f"#define CREXP__DUNITS {LEVELS[0]['D_units']}")
    out.append("/* 2^(j/128) = T[2j] + T[2j+1] (Th, Tl), |error| <= 2^%.1f */" % log2s(tau))
    out.append("static const double crexp__T[256] = {")
    for j in range(0, N, 2):
        out.append("  " + ", ".join(f"{lit(TH[k])}, {lit(TL[k])}" for k in (j, j + 1)) + ",")
    out.append("};")
    out.append(f"/* floor(ln2 * 2^{LN2_BITS}), 32-bit words, least significant first */")
    out.append(f"static const uint32_t crexp__ln2w[{len(LN2_WORDS)}] = {{")
    for i in range(0, len(LN2_WORDS), 7):
        out.append("  " + ", ".join(f"0x{w:08x}u" for w in LN2_WORDS[i:i + 7]) + ",")
    out.append("};")
    out.append("/* self-test: inputs and RN(e^x) (mpmath), as bits */")
    out.append(f"static const uint64_t crexp__st_x[{len(ST_X)}] = {{")
    for i in range(0, len(ST_X), 4):
        out.append("  " + ", ".join(f"0x{bits_of(v):016x}ull" for v in ST_X[i:i + 4]) + ",")
    out.append("};")
    out.append(f"static const uint64_t crexp__st_y[{len(ST_Y)}] = {{")
    for i in range(0, len(ST_Y), 4):
        out.append("  " + ", ".join(f"0x{y:016x}ull" for y in ST_Y[i:i + 4]) + ",")
    out.append("};")
    out.append("/* END GENERATED */")
    return "\n".join(out)


def js_block():
    out = []
    out.append("  // BEGIN GENERATED by tools/gen_constants.py -- do not edit by hand")
    out.append(f"  const IL = {lit(IL)}; // RN(128/ln2)")
    out.append(f"  const SHIFT = {lit(SHIFT)}; // 1.5 * 2^52")
    out.append(f"  const L1J = {lit(L1J)}, L2J = {lit(L2J)}, NL3J = {lit(-L3J)}; // ln2/128 = L1J + L2J - NL3J + O(2^-151)")
    out.append(f"  const C3 = {lit(C[0])}, C4 = {lit(C[1])}, C5 = {lit(C[2])}, C6 = {lit(C[3])};")
    out.append(f"  const E = {lit(E_ABS)}; // rounding-test bound, 2^{log2s(E_ABS):.3f}")
    out.append(f"  const FAST_LIM = {lit(FAST_LIM)}, X_OVF = {lit(X_OVF)}, X_UNF = {lit(X_UNF)}, TINY = {lit(TINY)};")
    out.append(f"  const INVLN2 = {lit(INVLN2)};")
    out.append(f"  const LEVELS = [{', '.join('[%d, %d]' % (lv['F'], lv['taylor_degree']) for lv in LEVELS)}]; // [F, Taylor degree]")
    out.append(f"  const HALVE = {S_HALVE}, DUNITS = {LEVELS[0]['D_units']};")
    out.append(f"  const LN2_BITS = {LN2_BITS}, LN2_448 = 0x{LN2W:x}n; // floor(ln2 * 2^{LN2_BITS})")
    out.append("  // 2^(j/128) = T[2j] + T[2j+1]")
    out.append("  const T = new Float64Array([")
    for j in range(0, N, 2):
        out.append("    " + ", ".join(f"{lit(TH[k])}, {lit(TL[k])}" for k in (j, j + 1)) + ",")
    out.append("  ]);")
    out.append("  // self-test: [input bits, RN(e^x) bits] (mpmath)")
    out.append("  const ST = [")
    for i in range(0, len(ST_X), 3):
        out.append("    " + " ".join(f"['{bits_of(v):016x}', '{y:016x}']," for v, y in zip(ST_X[i:i + 3], ST_Y[i:i + 3])))
    out.append("  ];")
    out.append("  // END GENERATED")
    return "\n".join(out)


def splice(path, block, begin, end):
    src = open(path).read()
    i = src.index(begin)
    i = src.rfind("\n", 0, i) + 1
    k = src.index(end, i)
    k = src.index("\n", k) + 1
    return src[:i] + block + "\n" + src[k:]


R_json = json.dumps(R, indent=1)
targets = {
    os.path.join(ROOT, "constants.json"): R_json + "\n",
}
for path, block, b, e in ((os.path.join(ROOT, "c", "crexp.h"), c_block(), "BEGIN GENERATED", "END GENERATED"),
                          (os.path.join(ROOT, "js", "crexp.js"), js_block(), "BEGIN GENERATED", "END GENERATED")):
    if os.path.exists(path):
        targets[path] = splice(path, block, b, e)
bad = []
for path, content in targets.items():
    old = open(path).read() if os.path.exists(path) else None
    if CHECK:
        if old != content:
            bad.append(os.path.relpath(path, ROOT))
    elif old != content:
        open(path, "w").write(content)
        print("wrote", os.path.relpath(path, ROOT))
if CHECK:
    print(json.dumps({"in_sync": not bad, "differs": bad}))
    sys.exit(1 if bad else 0)
