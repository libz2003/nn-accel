# p3_sat.py -- proof item 3: saturation and clamp.
#
# (1) |x| > c (including +-inf) returns +-1 with the sign of x. tanh is odd and increasing with 0 < tanh(x) < 1 for x > 0, so
#     the relative error 1/tanh(x) - 1 = 2/(e^{2x} - 1) decreases in x and is < 2/(e^{2c} - 1) =: E_sat for every x > c.
#     E_sat is bounded above with MPFR (exp rounded down, the quotient rounded up); 2c = 38.125 is exact.
# (2) The clamp: for 0 < x <= c the computed y = fl(fl(x P^)/Q^) is >= 0, so only "y > 1 -> 1" can act; since
#     0 < tanh(x) < 1, replacing y > 1 by 1 strictly decreases |y - tanh(x)|: the clamp never increases the error, and the
#     bound of items 1 + 2 holds after it. The case x < 0 is the mirror image (the computed function is odd).
# (3) The threshold: c itself is evaluated by the formula (the test is a > c). The script evaluates the canonical order
#     (canon.py) on the last 2^16 doubles up to c (c included) and on the first 2^4 doubles above c, compares each with tanh
#     (MPFR, 160 bits) and reports: t^(c), its distance from 1, the largest relative error in that window, the number of
#     window points where the clamp acted, and the jump t^(next(c)) - t^(c). "No jump that breaks the bound" is then a
#     consequence of items 1, 2 and (1): on both sides of c the result is within the total bound of tanh, and tanh is
#     continuous; the measured jump is printed next to that.
# (4) Measured (not proven), the results near c: over the last 2^20 doubles up to c (c included) the same comparison with tanh, and
#     how often the result is 1, 1 - 2^-53, or 1 - k 2^-53 for each k (all results there are in (0, 1]); the window of (3) is the
#     last 2^16 of them.
#
# usage: p3_sat.py [--consts FILE] [--out FILE]
import sys, os, json, math, time
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consts as CO
import canon
import gmpy2
from gmpy2 import mpfr


def main():
    path, rest = CO.cli_path(sys.argv[1:])
    outp = rest[rest.index('--out') + 1] if '--out' in rest else None
    t0 = time.time()
    K = CO.load(path)
    p, q, c = K['p'], K['q'], K['c']
    DN = gmpy2.context(precision=200, round=gmpy2.RoundDown)
    UPc = gmpy2.context(precision=200, round=gmpy2.RoundUp)
    two_c = mpfr(2 * c, 200)
    assert two_c == 2 * Fr(c)
    E = DN.exp(two_c)                     # <= e^{2c}
    den = DN.sub(E, 1)                    # <= e^{2c} - 1
    Esat = UPc.div(2, den)                # >= 2/(e^{2c} - 1)
    Esat_fr = Fr(*Esat.as_integer_ratio())
    # the window around c
    ctx = gmpy2.context(precision=160)
    rows = []
    x = c
    xs = []
    for i in range(1 << 20):
        xs.append(x)
        x = math.nextafter(x, 0.0)
    xs = xs[::-1]
    n16 = len(xs) - (1 << 16)                 # xs[n16:] = the last 2^16 doubles up to c (the window of (3))
    above = []
    x = c
    for i in range(16):
        x = math.nextafter(x, math.inf)
        above.append(x)
    maxrel, maxrel_x, clamp_n = 0.0, None, 0
    maxrel20, maxrel20_x, clamp20_n = 0.0, None, 0
    hist, tmin, tmin_x, tmin_xlast = {}, 2.0, None, None
    for i, x in enumerate(xs + above):
        t = canon.rtanh_canon(x, p, q, c)
        y = canon.rtanh_canon(x, p, q, c, clamp=False)
        th = ctx.tanh(mpfr(x, 160))
        rel = float(abs(ctx.div(ctx.sub(mpfr(t, 160), th), th)))
        if x <= c:
            k = (1.0 - t) / 2.0 ** -53            # exact: t is a double in [1/2, 1] here (asserted)
            assert 0.5 <= t <= 1.0 and k == int(k)
            hist[int(k)] = hist.get(int(k), 0) + 1
            if t < tmin:
                tmin, tmin_x = t, x
            if t == tmin:
                tmin_xlast = x
            if y > 1.0:
                clamp20_n += 1
            if rel > maxrel20:
                maxrel20, maxrel20_x = rel, x
        if i < n16:
            continue                          # below the 2^16 window of (3)
        if x <= c and y > 1.0:
            clamp_n += 1
        if rel > maxrel:
            maxrel, maxrel_x = rel, x
    tc = canon.rtanh_canon(c, p, q, c)
    tc_unclamped = canon.rtanh_canon(c, p, q, c, clamp=False)
    tprev = canon.rtanh_canon(math.nextafter(c, 0.0), p, q, c)
    tnext = canon.rtanh_canon(math.nextafter(c, math.inf), p, q, c)
    th_c = ctx.tanh(mpfr(c, 160))
    out = {'item': 3, 'constants': CO.describe(K),
           'E_sat_upper': CO.dec_up(Esat_fr, 4), 'E_sat_upper_exact': '%d/%d' % Esat.as_integer_ratio(),
           'one_minus_tanh_c': float(ctx.sub(1, th_c)), 'half_ulp_below_1': 2.0 ** -54,
           't_hat_at_c': tc.hex(), 't_hat_at_c_unclamped': tc_unclamped.hex(),
           't_hat_at_prev_c': tprev.hex(), 't_hat_at_next_c': tnext.hex(),
           'jump_next_c_minus_c': tnext - tc, 'jump_in_ulps_of_1_below': (tnext - tc) / 2.0 ** -53,
           'window': {'doubles_below_c_incl_c': len(xs) - n16, 'doubles_above_c': len(above),
                      'max_rel_err_vs_mpfr': maxrel, 'at_x': maxrel_x.hex() if maxrel_x is not None else None,
                      'clamp_acted_count': clamp_n},
           'window_2^20_measured': {'doubles_below_c_incl_c': len(xs), 'from_x': xs[0].hex(), 'from_x_dec': xs[0],
                                    'results_equal_1': hist.get(0, 0), 'results_equal_1_minus_2^-53': hist.get(1, 0),
                                    'results_other': len(xs) - hist.get(0, 0) - hist.get(1, 0),
                                    'count_by_k_for_t_equal_1_minus_k_2^-53': {str(k): hist[k] for k in sorted(hist)},
                                    'smallest_t': tmin.hex(), 'smallest_t_as_k': int((1.0 - tmin) / 2.0 ** -53),
                                    'smallest_t_count': hist[int((1.0 - tmin) / 2.0 ** -53)],
                                    'smallest_t_at_x': tmin_x.hex(), 'smallest_t_at_x_dec': tmin_x,
                                    'smallest_t_at_largest_x': tmin_xlast.hex(), 'smallest_t_at_largest_x_dec': tmin_xlast,
                                    'max_rel_err_vs_mpfr': maxrel20, 'at_x': maxrel20_x.hex() if maxrel20_x is not None else None,
                                    'clamp_acted_count': clamp20_n},
           'clamp_never_increases_error': 'proof in the header (0 < tanh(x) < 1 for x > 0)',
           'seconds': round(time.time() - t0, 2)}
    js = json.dumps(out, indent=1)
    print(js)
    if outp:
        with open(outp, 'w') as f:
            f.write(js + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
