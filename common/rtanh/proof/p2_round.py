# p2_round.py -- proof item 2: a rigorous bound of the ROUNDING error of the canonical double evaluation, in exact
# rational arithmetic (fractions.Fraction; no floating point is used for any bound).
#
# Model: IEEE 754 binary64, round to nearest (ties to even), no fused operations (the library's KEEP barriers and
# -ffp-contract=off / JS semantics give exactly this), no flush to zero. u = 2^-53. Every operation of the canonical order
#     s = x*x;  P = p9*s; P = P + p8; P = P*s; P = P + p7; ... ; P = P + p0   (Q the same with q10 .. q0)
#     y = x*P;  y = y/Q;  y > 1 ? 1 : y;  y < -1 ? -1 : y        (|x| > c returns +-1 before any of this)
# returns fl(a op b) = (a op b)(1 + d) with |d| <= u whenever the exact result is 0 or in the normal range.
#
# x < 0 reduces to x > 0: s, P, Q are the same bits, y = x*P and y/Q only change sign (round to nearest is symmetric),
# the clamp is symmetric; so the computed function is odd, like tanh. +-0 gives +-0 exactly (s = 0, P = Q = 1).
#
# (a) 0 < x <= 2^-30 (this includes every subnormal x and every x whose square underflows): the computed P and Q are
#     exactly 1, so t^ = fl(fl(x*1)/1) = x. Proof: s^ = fl(x^2) <= fl(2^-60) = 2^-60 (fl is monotone). By induction from
#     k = 9 down: P^_{k+1} = p_{k+1}, so 0 <= fl(P^_{k+1} s^) <= fl(p_{k+1} 2^-60) <= p_{k+1} 2^-60 (1+u), and the script
#     checks p_{k+1} 2^-60 (1+u) < p_k 2^-54 <= half an ulp of p_k for k = 0..8 (q likewise), so fl(m + p_k) = p_k
#     (fl is monotone and p_k <= m + p_k < p_k + half ulp). Then e_tiny = x/tanh(x) - 1 lies in [0, (s/3)/(1 - s/3)] with
#     s = x^2 <= 2^-60, because 1 - s/3 <= tanh(x)/x <= 1 (the bracket of p1_approx.py with K = 1 and K = 0).
# (b) 2^-30 <= x <= c: no underflow or overflow (the script bounds every intermediate: the smallest nonzero exact
#     result is about p9 * 2^-60 > 2^-1022, the largest about 1.07e6 < 2^1023), so the model applies to every operation.
#     Horner, with all p_k > 0 and s^ >= 0: write P_k(s) for the exact Horner partials at the computed s^ (P_9 = p9,
#     P_k = P_{k+1} s^ + p_k) and P^_k = P_k(s^) (1 + r_k). Then r_9 = 0 and
#         P^_k = (P_{k+1} s^ (1 + r_{k+1})(1 + a_k) + p_k)(1 + b_k) = P_k (1 + w_k((1 + r_{k+1})(1 + a_k) - 1)) (1 + b_k),
#     w_k = P_{k+1}(s^) s^ / P_k(s^) in [0, 1). w_k = 1 - p_k / P_k(s^) increases with s^, and s^ <= c^2 (c^2 is a double:
#     fl is monotone), so w_k <= W_k := w_k(c^2). Hence r_k in [L_k, U_k] with
#         1 + U_k = (1 + u)(1 + W_k((1 + U_{k+1})(1 + u) - 1)),   1 + L_k = (1 - u)(1 + W_k((1 + L_{k+1})(1 - u) - 1)).
#     The argument s^ = s(1 + d0), s = x^2: R = P/Q satisfies |ln R(s^) - ln R(s)| <= Phi |ln(1 + d0)| <= Phi l,
#     l = -ln(1 - u) <= u/(1 - u), Phi >= sup over [0, c^2] of |sigma R'/R| = |sigma P'/P - sigma Q'/Q| (each of
#     sigma P'(sigma) and P(sigma) increases with sigma, so on a piece [sa, sb] sigma P'/P lies in
#     [sa P'(sa)/P(sb), sb P'(sb)/P(sa)]; the same for Q; the script takes the max over pieces of width 1/64 in x).
#     Then t^ = fl(fl(x P^)/Q^) = t(x) * (R(s^)/R(s)) * (1 + r_P)/(1 + r_Q) * (1 + d_y)(1 + d_d), t(x) = x P(s)/Q(s), so
#         t^/t in [F_lo, F_hi],  F_hi = e^{Phi l} (1 + U_P)(1 + u)^2 / (1 + L_Q),  F_lo = e^{-Phi l} (1 + L_P)(1 - u)^2 / (1 + U_Q),
#     with e^z <= 1/(1 - z) and e^-z >= 1 - z for 0 <= z < 1. The clamp only replaces t^ > 1 by 1; as 0 < tanh(x) < 1,
#     that never increases |t^ - tanh(x)|.
# The bound is independent of x in [2^-30, c] (it is attained by the weights at s = c^2); the script also prints the
# same bound with the weights at smaller s (as a table: the bound for all x <= X), for information.
#
# usage: p2_round.py [--consts FILE] [--out FILE]
import sys, os, json, time
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consts as CO

U = Fr(1, 2 ** 53)


def horner_partials(c, s):
    """exact Horner partials P_k(s), k = n..0, as a dict"""
    n = len(c) - 1
    Pk = {n: c[n]}
    for k in range(n - 1, -1, -1):
        Pk[k] = Pk[k + 1] * s + c[k]
    return Pk


def horner_bounds(c, S):
    """(U_0, L_0, weights) for coefficients c (c[0] = constant term) with s^ <= S"""
    n = len(c) - 1
    Pk = horner_partials(c, S)
    Uk, Lk = Fr(0), Fr(0)
    W = {}
    for k in range(n - 1, -1, -1):
        w = Pk[k + 1] * S / Pk[k]
        W[k] = w
        Uk = (1 + U) * (1 + w * ((1 + Uk) * (1 + U) - 1)) - 1
        Lk = (1 - U) * (1 + w * ((1 + Lk) * (1 - U) - 1)) - 1
    return Uk, Lk, W


def poly(c, s):
    acc = Fr(0)
    for a in reversed(c):
        acc = acc * s + a
    return acc


def dpoly_s(c, s):
    """s * c'(s) = sum k c_k s^k"""
    acc = Fr(0)
    sp = Fr(1)
    for k, a in enumerate(c):
        acc += k * a * sp
        sp *= s
    return acc


def phi_bound(P, Q, c, steps_per_unit=64):
    """max over pieces of |sigma P'/P - sigma Q'/Q| on sigma in [0, c^2], pieces = squares of an x grid of step 1/64"""
    N = int(c * steps_per_unit)
    xs = [Fr(j, steps_per_unit) for j in range(N + 1)]
    if xs[-1] < c:
        xs.append(c)
    worst, at = Fr(0), None
    for xa, xb in zip(xs[:-1], xs[1:]):
        sa, sb = xa * xa, xb * xb
        Alo, Ahi = dpoly_s(P, sa) / poly(P, sb), dpoly_s(P, sb) / poly(P, sa)
        Blo, Bhi = dpoly_s(Q, sa) / poly(Q, sb), dpoly_s(Q, sb) / poly(Q, sa)
        lo, hi = Alo - Bhi, Ahi - Blo
        m = max(abs(lo), abs(hi))
        if m > worst:
            worst, at = m, (float(xa), float(xb))
    return worst, at


def tiny_region(P, Q):
    """part (a): p_{k+1} 2^-60 (1+u) < p_k 2^-54 for all k, both polynomials"""
    ok = True
    ratios = []
    for c in (P, Q):
        for k in range(len(c) - 1):
            lhs = c[k + 1] * Fr(1, 2 ** 60) * (1 + U)
            rhs = c[k] * Fr(1, 2 ** 54)
            ok = ok and lhs < rhs
            ratios.append(float(lhs / rhs))
    s = Fr(1, 2 ** 60)
    e_tiny = (s / 3) / (1 - s / 3)
    return ok, max(ratios), e_tiny


def factor_bounds(UP, LP, UQ, LQ, Phi):
    l = U / (1 - U)              # >= -ln(1 - u)
    z = Phi * l
    assert z < 1
    Fhi = (1 / (1 - z)) * (1 + UP) * (1 + U) ** 2 / (1 + LQ)
    Flo = (1 - z) * (1 + LP) * (1 - U) ** 2 / (1 + UQ)
    return Fhi, Flo


def bounds(K):
    """(F_lo, F_hi, Phi_used, e_tiny, ok) as exact rationals: t^/t in [F_lo, F_hi] for 2^-30 <= |x| <= c"""
    P, Q, c = K['P'], K['Q'], K['C']
    S = c * c
    UP, LP, _ = horner_bounds(P, S)
    UQ, LQ, _ = horner_bounds(Q, S)
    Phi, _ = phi_bound(P, Q, c)
    Phi_r = Fr(int(Phi * 10 ** 6) + 1, 10 ** 6)
    Fhi, Flo = factor_bounds(UP, LP, UQ, LQ, Phi_r)
    ok_tiny, _, e_tiny = tiny_region(P, Q)
    return Flo, Fhi, Phi_r, e_tiny, ok_tiny


def main():
    path, rest = CO.cli_path(sys.argv[1:])
    outp = rest[rest.index('--out') + 1] if '--out' in rest else None
    t0 = time.time()
    K = CO.load(path)
    P, Q, c = K['P'], K['Q'], K['C']
    S = c * c
    assert float(S) == float(c) * float(c) and Fr(float(c) * float(c)) == S, 'c^2 must be a double'
    UP, LP, WP = horner_bounds(P, S)
    UQ, LQ, WQ = horner_bounds(Q, S)
    Phi, Phi_at = phi_bound(P, Q, c)
    Phi_r = Fr(int(Phi * 10 ** 6) + 1, 10 ** 6)       # rounded up
    Fhi, Flo = factor_bounds(UP, LP, UQ, LQ, Phi_r)
    ok_tiny, worst_ratio, e_tiny = tiny_region(P, Q)
    # range checks for part (b): smallest nonzero exact intermediate and the largest one
    smin = Fr(1, 2 ** 60)
    smallest = min(P[-1], Q[-1]) * smin * (1 - U)
    PmaxC = poly(P, S) * (1 + UP)
    QmaxC = poly(Q, S) * (1 + UQ)
    largest = max(PmaxC * c * (1 + U), QmaxC, S)
    no_ufl_ofl = smallest > Fr(1, 2 ** 1022) and largest < 2 ** 1023
    # the x-dependent bound (informational): weights at s = X^2 bound all x <= X (Phi kept global)
    table = []
    for X in (Fr(1, 64), Fr(1, 4), Fr(1), Fr(2), Fr(4), Fr(8), Fr(12), Fr(15), Fr(16), Fr(18), c):
        up_, lp_, _ = horner_bounds(P, X * X)
        uq_, lq_, _ = horner_bounds(Q, X * X)
        fh, fl = factor_bounds(up_, lp_, uq_, lq_, Phi_r)
        table.append({'x_max': float(X), 'bound_rel': '%.4e' % float(max(fh - 1, 1 - fl)), 'in_u': round(float(max(fh - 1, 1 - fl) / U), 3)})
    Er = max(Fhi - 1, 1 - Flo)
    out = {'item': 2, 'what': 'relative rounding error t^/t - 1 of the canonical double evaluation, t = x P(x^2)/Q(x^2) exact, for 2^-30 <= |x| <= c; t^ = x exactly for |x| <= 2^-30',
           'constants': CO.describe(K), 'model': 'IEEE binary64, round to nearest even, no fused ops, no flush to zero; u = 2^-53',
           'tiny_region': {'P_and_Q_exactly_1_for_abs_x_le_2^-30': ok_tiny, 'largest_ratio_p[k+1]2^-60(1+u)/(p[k]2^-54)': worst_ratio,
                           'rel_err_of_t=x_vs_tanh_upper': '%.4e' % float(e_tiny)},
           'no_underflow_overflow_on_[2^-30,c]': no_ufl_ofl, 'smallest_nonzero_intermediate_lower': '%.4e' % float(smallest),
           'largest_intermediate_upper': '%.6e' % float(largest),
           'horner_P': {'U': float(UP), 'L': float(LP), 'U_in_u': round(float(UP / U), 4), 'L_in_u': round(float(LP / U), 4),
                        'weights_at_c2': {str(k): round(float(v), 6) for k, v in sorted(WP.items())}},
           'horner_Q': {'U': float(UQ), 'L': float(LQ), 'U_in_u': round(float(UQ / U), 4), 'L_in_u': round(float(LQ / U), 4),
                        'weights_at_c2': {str(k): round(float(v), 6) for k, v in sorted(WQ.items())}},
           'Phi_sup_abs_sigma_dlnR': float(Phi), 'Phi_used_rounded_up': str(Phi_r), 'Phi_worst_piece_x': Phi_at,
           'F_hi_minus_1': float(Fhi - 1), 'one_minus_F_lo': float(1 - Flo),
           'proven_bound_E_round': CO.dec_up(Er, 4), 'E_round_in_u': round(float(Er / U), 4),
           'bound_for_all_x_le_x_max_informational': table,
           'all_proven': bool(ok_tiny and no_ufl_ofl), 'seconds': round(time.time() - t0, 2)}
    js = json.dumps(out, indent=1)
    print(js)
    if outp:
        with open(outp, 'w') as f:
            f.write(js + '\n')
    return 0 if out['all_proven'] else 1


if __name__ == '__main__':
    sys.exit(main())
