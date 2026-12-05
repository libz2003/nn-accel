# p1_approx.py -- proof item 1: a rigorous upper bound of the APPROXIMATION error of the exact rational
#     e(x) = t(x) / tanh(x) - 1,   t(x) = x P(x^2) / Q(x^2),   on 0 < x <= c,
# with P, Q the EXACT rational values of the double coefficients (no floating-point evaluation is modelled here; that is
# p2_round.py). e is even in x, so 0 < x <= c covers -c <= x < 0.
#
# Part A, 0 < x <= x1 (default 1/2, so s = x^2 in (0, 1/4]), exact rational arithmetic (gmpy2.mpq):
#   g(s) := tanh(x)/x. From the partial fraction (Mittag-Leffler) expansion tanh x = sum_{k>=1} 8x / ((2k-1)^2 pi^2 + 4x^2)
#   (it follows from the partial fractions of coth, DLMF 4.36.3, coth z = 1/z + 2z sum_k 1/(z^2 + k^2 pi^2), and
#   tanh z = 2 coth 2z - coth z), g(s) = sum_k A_k / (1 + r_k s) with A_k = 8/((2k-1)^2 pi^2) > 0,
#   r_k = 4/((2k-1)^2 pi^2) > 0. For every s >= 0 and every K: 1/(1+y) = sum_{n<=K} (-y)^n + (-y)^{K+1}/(1+y), hence
#       g(s) = G_K(s) + R_K(s),  G_K(s) = sum_{n=0..K} (-1)^n a_n s^n,  a_n = sum_k A_k r_k^n,
#       R_K(s) = (-1)^{K+1} sum_k A_k (r_k s)^{K+1} / (1 + r_k s),  so  |R_K(s)| <= a_{K+1} s^{K+1}  (s >= 0).
#   a_n = 2^{2n+2} (2^{2n+2} - 1) |B_{2n+2}| / (2n+2)!  (exact rationals from the Bernoulli numbers; a_0 = 1, a_1 = 1/3,
#   a_2 = 2/15, a_3 = 17/315 are checked). With K = 1: g(s) >= 1 - s/3.
#   e = P/(Q g) - 1 = N / (Q g) with N = P - Q g = D_K - Q R_K, D_K := P - Q G_K an exact rational polynomial. So
#       |e(s)| <= |D_K(s)| / (Q(s) g(s)) + a_{K+1} s^{K+1} / g(s),
#   and on a piece [sa, sb]: Q >= Q(sa) >= 1 (positive coefficients), g >= 1 - sb/3, |D_K| <= sum_j |d_j| h^j (exact Taylor
#   shift of D_K to the piece's midpoint, h = half width), s^{K+1} <= sb^{K+1}.
# Part B, x1 <= x <= c: Taylor models of order n (default 16) in x with interval coefficients (iv.py: MPFR, directed rounding):
#   on pieces X = [a, b] of width 1/64 (default), mid m, half width h:  e(m + v) = sum_{k<n} e_k(m) v^k + e_n(xi) v^n (Lagrange remainder, xi in X);
#   e_k(m) from the series at the point m, e_n(xi) enclosed by the same series computed over the whole interval X; the
#   series of tanh comes from T' = 1 - T^2 with T_0 = [tanh_down(a), tanh_up(b)] (MPFR's tanh is correctly rounded).
#   Bound on the piece: |e_0(m)| + sum_{k=1..n-1} |e_k(m)| h^k + |e_n(X)| h^n. Pieces are bisected until the bound is
#   <= the target.
# The script proves sup_{0<x<=c} |e(x)| <= max over all pieces of the piece bounds (printed as proven_sup_abs_e), and
# also prints a sampled maximum (mpmath, 60 digits) for comparison. Output: one JSON object (stdout and --out FILE).
#
# usage: p1_approx.py [--consts FILE] [--target 8.38e-17] [--order 16] [--x1 1/2] [--width 0.015625] [--K 30] [--jobs 4] [--out FILE]
#   (--x1 moves the boundary between Part A and Part B, for a cross-check; Part A needs x1 < pi/2 for its series to be useful)
import sys, os, json, time
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consts as CO
import iv
import gmpy2
from gmpy2 import mpq, mpfr

ARGS = {'--target': '8.38e-17', '--order': '16', '--jobs': '4', '--out': None, '--K': '30', '--width': '0.015625', '--x1': '1/2'}


def parse(argv):
    path, rest = CO.cli_path(argv)
    i = 0
    while i < len(rest):
        if rest[i] in ARGS:
            ARGS[rest[i]] = rest[i + 1]; i += 2
        else:
            raise SystemExit('unknown argument ' + rest[i])
    return path


# ------------------------------------------------------------------ part A (exact rationals)
def bernoulli_even(m):
    """B_0..B_m as Fractions (B_1 = -1/2 convention irrelevant: only even indices are used)"""
    B = [Fraction(0)] * (m + 1)
    B[0] = Fraction(1)
    from math import comb
    for k in range(1, m + 1):
        B[k] = -sum(comb(k + 1, j) * B[j] for j in range(k)) / (k + 1)
    return B


def tanh_over_x_coeffs(K):
    """a_0..a_{K+1}: tanh(x)/x = sum (-1)^n a_n x^{2n}"""
    from math import factorial
    B = bernoulli_even(2 * K + 4)
    a = []
    for n in range(K + 2):
        m = 2 * n + 2
        a.append(Fraction(2 ** m * (2 ** m - 1)) * abs(B[m]) / factorial(m))
    assert a[0] == 1 and a[1] == Fraction(1, 3) and a[2] == Fraction(2, 15) and a[3] == Fraction(17, 315) and a[4] == Fraction(62, 2835)
    return a


def poly_mul(A, B):
    out = [mpq(0)] * (len(A) + len(B) - 1)
    for i, x in enumerate(A):
        if x == 0:
            continue
        for j, y in enumerate(B):
            out[i + j] += x * y
    return out


def poly_eval(A, s):
    acc = mpq(0)
    for c in reversed(A):
        acc = acc * s + c
    return acc


def taylor_shift(A, m):
    """coefficients of A(m + v) in v (exact)"""
    c = list(A)
    n = len(c) - 1
    for i in range(n):
        for j in range(n - 1, i - 1, -1):
            c[j] = c[j] + m * c[j + 1]
    return c


def part_a(K_, target, x1):
    P = [mpq(f.numerator, f.denominator) for f in K_['P']]
    Q = [mpq(f.numerator, f.denominator) for f in K_['Q']]
    Kser = int(ARGS['--K'])
    a = [mpq(f.numerator, f.denominator) for f in tanh_over_x_coeffs(Kser)]
    G = [(-1) ** n * a[n] for n in range(Kser + 1)]
    QG = poly_mul(Q, G)
    D = [(P[i] if i < len(P) else mpq(0)) - QG[i] for i in range(len(QG))]
    assert D[0] == 0
    aK1 = a[Kser + 1]
    S1 = mpq(x1) ** 2
    stack = [(mpq(0), S1)]
    leaves, worst, worst_at = 0, mpq(0), None
    while stack:
        sa, sb = stack.pop()
        m = (sa + sb) / 2
        h = (sb - sa) / 2
        d = taylor_shift(D, m)
        bD = mpq(0)
        hp = mpq(1)
        for dj in d:
            bD += abs(dj) * hp
            hp *= h
        glo = 1 - sb / 3
        bound = bD / (poly_eval(Q, sa) * glo) + aK1 * sb ** (Kser + 1) / glo
        if bound <= target:
            leaves += 1
            if bound > worst:
                worst, worst_at = bound, (sa, sb)
            continue
        if h < mpq(1, 2 ** 40):
            raise SystemExit('part A: piece [%s, %s] does not reach the target (bound %s)' % (float(sa), float(sb), float(bound)))
        stack += [(sa, m), (m, sb)]
    return {'x_range': [0, float(x1)], 'series_terms_K': Kser, 'remainder_coeff_a_K+1': float(aK1),
            'pieces': leaves, 'proven_sup_abs_e': float(worst), 'proven_sup_abs_e_exact': '%d/%d' % (worst.numerator, worst.denominator),
            'worst_piece_s': [float(worst_at[0]), float(worst_at[1])]}


# ------------------------------------------------------------------ part B (Taylor models, intervals)
G_P = G_Q = None
G_N = 12
G_TARGET = None


def init_worker(p, q, n, target):
    global G_P, G_Q, G_N, G_TARGET
    iv.set_prec(128)
    G_P = [iv.exact(v) for v in p]
    G_Q = [iv.exact(v) for v in q]
    G_N = n
    G_TARGET = target


def series_e(x0, n):
    """Taylor coefficients (intervals) of r(x0 + v) = t/tanh at x0 (an interval: the coefficients enclose those at
    every point of x0); r_0 - 1 = e_0, r_k = e_k for k >= 1"""
    one = (mpfr(1), mpfr(1))
    x = [x0, one] + [iv.zero() for _ in range(n - 1)]
    s = [iv.sqr(x0), iv.mulint(x0, 2), one] + [iv.zero() for _ in range(n - 2)]
    Pser = iv.s_const(G_P[-1], n)
    for c in reversed(G_P[:-1]):
        Pser = iv.s_mul(Pser, s)
        Pser[0] = iv.add(Pser[0], c)
    Qser = iv.s_const(G_Q[-1], n)
    for c in reversed(G_Q[:-1]):
        Qser = iv.s_mul(Qser, s)
        Qser[0] = iv.add(Qser[0], c)
    num = iv.s_mul(x, Pser)
    t = iv.s_div(num, Qser)
    T = iv.s_tanh(x0, n)
    return iv.s_div(t, T)


def piece_bound(a, b):
    """a, b: dyadic rationals (exact mpfr); returns (bound as mpfr rounded up, details)"""
    n = G_N
    m = iv.DN.div(iv.DN.add(a, b), 2)          # exact: a, b dyadic with few bits
    assert m == iv.UP.div(iv.UP.add(a, b), 2)
    h = iv.UP.sub(b, m)
    assert h == iv.DN.sub(b, m)
    rm = series_e((m, m), n)
    rX = series_e((a, b), n)
    e0 = iv.sub(rm[0], (mpfr(1), mpfr(1)))
    acc = iv.absmax(e0)
    hp = mpfr(1)
    for k in range(1, n):
        hp = iv.UP.mul(hp, h)
        acc = iv.UP.add(acc, iv.UP.mul(iv.absmax(rm[k]), hp))
    hp = iv.UP.mul(hp, h)
    rem = iv.UP.mul(iv.absmax(rX[n]), hp)
    acc = iv.UP.add(acc, rem)
    return acc, rem


def run_piece(ab):
    a0, b0 = ab
    stack = [(mpfr(a0, 128), mpfr(b0, 128))]
    out = []
    worst, worst_ab, maxrem = mpfr(0), None, mpfr(0)
    leaves, splits = 0, 0
    while stack:
        a, b = stack.pop()
        bound, rem = piece_bound(a, b)
        if bound <= G_TARGET:
            leaves += 1
            if bound > worst:
                worst, worst_ab = bound, (a, b)
            maxrem = max(maxrem, rem)
            continue
        if b - a < mpfr(2) ** -30:
            return {'fail': [float(a), float(b), float(bound)]}
        m = iv.DN.div(iv.DN.add(a, b), 2)
        assert m == iv.UP.div(iv.UP.add(a, b), 2)
        splits += 1
        stack += [(a, m), (m, b)]
    return {'leaves': leaves, 'splits': splits, 'worst': worst, 'worst_ab': [float(worst_ab[0]), float(worst_ab[1])],
            'maxrem': maxrem}


def sampled_max(K_, x1, c):
    """for comparison only (not part of the proof): max |e| on a grid refined by golden section, mpmath 60 digits"""
    import mpmath as mp
    mp.mp.dps = 60
    p = [mp.mpf(v) for v in K_['p']]
    q = [mp.mpf(v) for v in K_['q']]

    def e(x):
        s = x * x
        P = mp.mpf(0)
        for v in reversed(p): P = P * s + v
        Q = mp.mpf(0)
        for v in reversed(q): Q = Q * s + v
        return x * P / Q / mp.tanh(x) - 1
    N = 4000
    xs = [mp.mpf(c) * j / N for j in range(1, N + 1)]
    es = [abs(e(x)) for x in xs]
    j = max(range(N), key=lambda i: es[i])
    lo, hi = xs[max(j - 1, 0)], xs[min(j + 1, N - 1)]
    gr = (mp.sqrt(5) - 1) / 2
    for _ in range(100):
        a1, b1 = hi - gr * (hi - lo), lo + gr * (hi - lo)
        if abs(e(a1)) > abs(e(b1)): hi = b1
        else: lo = a1
    xm = (lo + hi) / 2
    return {'sampled_max_abs_e': mp.nstr(abs(e(xm)), 10), 'at_x': mp.nstr(xm, 12), 'sign': int(mp.sign(e(xm))),
            'grid_points': N, 'e_at': {s_: mp.nstr(e(mp.mpf(s_)), 6) for s_ in ('1e-8', '0.001', '0.1', '0.5', '1', '5', '10', '15', '19.0625')}}


def self_checks(K_):
    """sanity checks of the code (not part of the logical proof): the interval series at a point must contain the Taylor
    coefficients mpmath computes (60 digits, numerical differentiation), the tanh series must contain the closed forms,
    the partial-fraction formula and the bracket of Part A must hold at sample points"""
    import mpmath as mp
    mp.mp.dps = 60
    p = [mp.mpf(v) for v in K_['p']]
    q = [mp.mpf(v) for v in K_['q']]

    def r(x):
        s = x * x
        P = mp.mpf(0)
        for v in reversed(p): P = P * s + v
        Q = mp.mpf(0)
        for v in reversed(q): Q = Q * s + v
        return x * P / Q / mp.tanh(x)
    out = {}
    init_worker(K_['p'], K_['q'], 6, mpfr(1))
    worst = 0
    for m in ('0.75', '3.0', '15.5'):
        ser = series_e((mpfr(m, 128), mpfr(m, 128)), 6)
        ref = mp.taylor(r, mp.mpf(m), 6)
        for k in range(7):
            lo, hi = mp.mpf(str(ser[k][0])), mp.mpf(str(ser[k][1]))
            tol = mp.mpf(10) ** -36
            ok = lo - tol <= ref[k] <= hi + tol
            worst = max(worst, 0 if ok else 1)
        T = iv.s_tanh((mpfr(m, 128), mpfr(m, 128)), 3)
        th = mp.tanh(mp.mpf(m)); sech2 = 1 - th * th
        for k, v in ((1, sech2), (2, -th * sech2), (3, sech2 * (3 * th * th - 1) / 3)):
            tol = mp.mpf(10) ** -35
            if not (mp.mpf(str(T[k][0])) - tol <= v <= mp.mpf(str(T[k][1])) + tol):
                worst = 1
    out['series_contain_mpmath_taylor_and_tanh_closed_forms'] = (worst == 0)
    # partial fractions: tanh x = sum_k 8x/((2k-1)^2 pi^2 + 4x^2) (sum to k = 10^5 plus the integral tail estimate)
    x = mp.mpf('0.3')
    S = mp.nsum(lambda k: 8 * x / ((2 * k - 1) ** 2 * mp.pi ** 2 + 4 * x * x), [1, mp.inf])
    out['partial_fraction_rel_diff_at_0.3'] = mp.nstr(abs(S / mp.tanh(x) - 1), 3)
    # the bracket g in [G_K - a_{K+1} s^{K+1}, G_K + a_{K+1} s^{K+1}] at s = 0.25 and 2.0 (the latter beyond Part A)
    Kser = int(ARGS['--K'])
    a = tanh_over_x_coeffs(Kser)
    okb = True
    for sv in ('0.01', '0.25', '2.0'):
        sm = mp.mpf(sv)
        g = mp.tanh(mp.sqrt(sm)) / mp.sqrt(sm)
        G = sum((-1) ** n * mp.mpf(a[n].numerator) / a[n].denominator * sm ** n for n in range(Kser + 1))
        rem = mp.mpf(a[Kser + 1].numerator) / a[Kser + 1].denominator * sm ** (Kser + 1)
        sgn = (-1) ** (Kser + 1)
        okb = okb and (min(0, sgn) * rem - mp.mpf(10) ** -50 <= g - G <= max(0, sgn) * rem + mp.mpf(10) ** -50)
    out['bracket_holds_at_s_0.01_0.25_2.0'] = okb
    return out


def main():
    path = parse(sys.argv[1:])
    t0 = time.time()
    K_ = CO.load(path)
    desc = CO.describe(K_)
    target = Fraction(ARGS['--target'])
    n = int(ARGS['--order'])
    x1 = Fraction(ARGS['--x1'])
    assert 0 < x1 <= 1 and (x1 * 2 ** 20).denominator == 1, 'x1: a dyadic rational in (0, 1]'
    c = K_['C']
    A = part_a(K_, mpq(target.numerator, target.denominator), x1)
    tA = time.time() - t0
    w = Fraction(ARGS['--width'])
    pieces = []
    a = x1
    while a < c:
        b = min(a + w, c)
        pieces.append((float(a), float(b)))   # dyadic, exact as doubles
        a = b
    import multiprocessing as mpc
    tgt = gmpy2.context(precision=128, round=gmpy2.RoundDown).div(mpfr(target.numerator, 128), mpfr(target.denominator, 128))
    with mpc.get_context('fork').Pool(int(ARGS['--jobs']), initializer=init_worker, initargs=(K_['p'], K_['q'], n, tgt)) as pool:
        res = pool.map(run_piece, pieces, chunksize=1)
    fails = [r['fail'] for r in res if 'fail' in r]
    ok = [r for r in res if 'fail' not in r]
    worstB = max(r['worst'] for r in ok) if ok else None
    wr = max(ok, key=lambda r: r['worst']) if ok else None
    B = {'x_range': [float(x1), float(c)], 'order': n, 'initial_pieces': len(pieces), 'initial_width': float(w),
         'leaves': sum(r['leaves'] for r in ok), 'splits': sum(r['splits'] for r in ok),
         'proven_sup_abs_e': float(iv.UP.add(worstB, 0)) if worstB is not None else None,
         'proven_sup_abs_e_exact': '%d/%d' % worstB.as_integer_ratio() if worstB is not None else None,
         'worst_piece': wr['worst_ab'] if wr else None,
         'max_remainder_term': float(max(r['maxrem'] for r in ok)) if ok else None, 'fails': fails[:20]}
    checks = self_checks(K_)
    proven = checks['series_contain_mpmath_taylor_and_tanh_closed_forms'] and checks['bracket_holds_at_s_0.01_0.25_2.0'] and (not fails) and Fraction(A['proven_sup_abs_e_exact']) <= target and Fraction(B['proven_sup_abs_e_exact']) <= target
    # the total proven bound as a decimal rounded UP to 4 significant digits
    sup = max(Fraction(A['proven_sup_abs_e_exact']), Fraction(B['proven_sup_abs_e_exact'])) if proven else None
    out = {'item': 1, 'what': 'sup over 0 < |x| <= c of |x P(x^2)/Q(x^2) / tanh(x) - 1| for the exact rational with the double coefficients',
           'constants': desc, 'target': ARGS['--target'], 'part_A': A, 'part_B': B, 'all_proven': proven,
           'proven_bound_E_approx': CO.dec_up(sup, 4) if proven else None,
           'proven_bound_E_approx_exact_sup_of_pieces': str(sup) if proven else None,
           'comparison_not_proof': sampled_max(K_, x1, K_['c']), 'code_self_checks': checks,
           'seconds': round(time.time() - t0, 1), 'seconds_part_A': round(tA, 1)}
    js = json.dumps(out, indent=1, default=str)
    print(js)
    if ARGS['--out']:
        with open(ARGS['--out'], 'w') as f:
            f.write(js + '\n')
    return 0 if proven else 1


if __name__ == '__main__':
    sys.exit(main())
