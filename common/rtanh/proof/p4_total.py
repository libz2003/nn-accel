# p4_total.py -- proof item 4: the total relative error bound of the computed rtanh_d as ONE number.
#
# For every double x (NaN excluded; x = +-0 gives +-0 = tanh(+-0) exactly):
#   |x| > c (incl. +-inf):   |t^/tanh - 1| <= E_sat                                     (p3_sat.py, item 3)
#   0 < |x| <= 2^-30:        t^ = x, |x/tanh(x) - 1| <= e_tiny                            (p2_round.py, part (a))
#   2^-30 <= |x| <= c:       t^/tanh = F (1 + e(x)), F in [F_lo, F_hi] (p2_round.py, part (b)), |e| <= E_approx
#                            (p1_approx.py, item 1), and the clamp never increases the error (p3_sat.py), so
#                            t^/tanh - 1 lies in [F_lo (1 - E_approx) - 1, F_hi (1 + E_approx) - 1].
#   B = max of the three cases, printed as a decimal rounded UP (4 significant digits) and in units of u = 2^-53.
#   In ulps of the exact value v = |tanh x|: |t^ - tanh| <= B v < B 2^53 ulp(v) (ulp(v) > v 2^-53).
#   Where the clamp can act: for 2^-30 <= x <= c the value before the clamp is <= F_hi (1 + E_approx) tanh x (items 1, 2), and
#   for 0 < x <= 2^-30 it is x < 1; so it is <= 1 (the clamp does nothing) whenever tanh x <= 1/(F_hi (1 + E_approx)), i.e. for
#   |x| <= X_noclamp = atanh(1/(F_hi (1 + E_approx))), printed rounded DOWN (MPFR, directed rounding; x < 0 by oddness).
# Inputs: the JSON outputs of p1_approx.py (E_approx) and p3_sat.py (E_sat); F_lo, F_hi, e_tiny are recomputed exactly
# with p2_round.bounds(). Optional: the JSON lines of measure_f32 (measured maxima, for comparison only).
# usage: p4_total.py --p1 P1.json --p3 P3.json [--measured M.jsonl ...] [--consts FILE] [--out FILE]
import sys, os, json
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consts as CO
import p2_round as P2


def main():
    path, rest = CO.cli_path(sys.argv[1:])
    a = {'--p1': None, '--p3': None, '--out': None}
    meas = []
    i = 0
    while i < len(rest):
        if rest[i] == '--measured':
            meas.append(rest[i + 1])
        else:
            a[rest[i]] = rest[i + 1]
        i += 2
    K = CO.load(path)
    p1 = json.load(open(a['--p1']))
    p3 = json.load(open(a['--p3']))
    desc = CO.describe(K)
    assert p1['constants']['consts_sha256'] == desc['consts_sha256'] == p3['constants']['consts_sha256'], 'inputs proven for other constants'
    assert p1['all_proven'], 'item 1 not proven'
    Ea = Fr(p1['proven_bound_E_approx'])
    Esat = Fr(p3['E_sat_upper'])
    Flo, Fhi, Phi, e_tiny, ok_tiny = P2.bounds(K)
    assert ok_tiny
    mid_hi = Fhi * (1 + Ea) - 1
    mid_lo = 1 - Flo * (1 - Ea)
    B = max(mid_hi, mid_lo, Esat, e_tiny)
    U = Fr(1, 2 ** 53)
    out = {'item': 4, 'constants': desc,
           'E_approx_item1': p1['proven_bound_E_approx'], 'E_sat_item3': p3['E_sat_upper'], 'e_tiny_item2a': CO.dec_up(e_tiny, 4),
           'F_hi_minus_1_item2b': CO.dec_up(Fhi - 1, 6), 'one_minus_F_lo_item2b': CO.dec_up(1 - Flo, 6),
           'upper_side_2^-30_to_c': CO.dec_up(mid_hi, 6), 'lower_side_2^-30_to_c': CO.dec_up(mid_lo, 6),
           'TOTAL_BOUND_B': CO.dec_up(B, 4), 'TOTAL_BOUND_B_in_u': float(B / U), 'TOTAL_BOUND_B_hex_up': None,
           'in_ulps_of_exact_value_at_most': float(B * 2 ** 53),
           'statement': 'for every double x that is not NaN: |rtanh_d(x) - tanh(x)| <= B |tanh(x)| (x = +-0: equality)'}
    # the bound as a double rounded up (for the C filter of item 5)
    import math
    b = float(Fr(out['TOTAL_BOUND_B']))
    while Fr(b) < Fr(out['TOTAL_BOUND_B']):
        b = math.nextafter(b, 1.0)
    out['TOTAL_BOUND_B_hex_up'] = b.hex()
    import gmpy2
    DN = gmpy2.context(precision=128, round=gmpy2.RoundDown)
    r = Fhi * (1 + Ea)
    xa = DN.atanh(DN.div(gmpy2.mpz(r.denominator), gmpy2.mpz(r.numerator)))   # <= atanh(1/r): both steps rounded down
    xf = Fr(*xa.as_integer_ratio())
    out['clamp_cannot_act_for_abs_x_at_most'] = '%d.%04d' % divmod(math.floor(xf * 10 ** 4), 10 ** 4)
    m = []
    for f in meas:
        for line in open(f):
            if line.strip():
                m.append(json.loads(line))
    if m:
        best_r = max(m, key=lambda r: r['max_rel'])
        best_u = max(m, key=lambda r: r['max_ulp'])
        out['measured_not_proof'] = {'inputs': 'float32 patterns %s' % ', '.join('[%#x, %#x)' % (r['lo'], r['hi']) for r in m),
                                     'n': sum(r['n'] for r in m), 'max_rel': best_r['max_rel'], 'max_rel_x': best_r['max_rel_x'],
                                     'max_ulp': best_u['max_ulp'], 'max_ulp_x': best_u['max_ulp_x'],
                                     'mean_ulp': sum(r['sum_ulp'] for r in m) / sum(r['n'] for r in m),
                                     'share_over_1ulp': sum(r['n_over_1ulp'] for r in m) / sum(r['n'] for r in m),
                                     'bound_over_measured_max_rel': float(B) / best_r['max_rel']}
    js = json.dumps(out, indent=1)
    print(js)
    if a['--out']:
        with open(a['--out'], 'w') as f:
            f.write(js + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
