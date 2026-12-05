# p5_f32.py -- proof item 5: for EVERY float32 bit pattern (all 2^32: zeros, subnormals, normals, both signs, infinities,
# NaNs), (float)rtanh_d((double)x) equals the correctly rounded float32 tanh(x) (NaN -> a NaN).
#
# Step 1 (C, f32_filter, 4 shards of 2^30 patterns): every pattern is decided by the proven total bound B of item 4
#   (see f32_filter.c: the interval [|t|/(1+B), |t|/(1-B)] that holds tanh(x) rounds to z at both ends), or written to
#   the undecided list. NaN / inf / zero patterns are checked against their exact results.
# Step 2 (MPFR via gmpy2): for every undecided pattern, with z = (float)t from the C run and m-, m+ the exact midpoints
#   between z and its float32 neighbours, tanh(x) is enclosed by MPFR's tanh rounded down and up at precision p
#   (p = 64, 128, 256, ... 16384 until decided): m- < lo and hi < m+ proves RN32(tanh x) = z; hi < m- or lo > m+ proves a
#   FAILURE (reported exactly); otherwise the precision is doubled (an exact tie would never resolve and is reported as
#   unresolved; none can occur, tanh of a nonzero rational is transcendental, but the script does not rely on it).
# Cross-checks (evidence, not part of the logic): (a) the C result t equals the Python canonical order (canon.py) bit for
#   bit on every undecided and every sampled pattern (u % 20011 == 0, 214,631 patterns); (b) every sampled pattern is
#   also decided by MPFR, so the filter's accepted answers are re-checked on that sample; (c) negative control: for up to
#   60 undecided and 60 sampled patterns per shard, each float32 neighbour of z (|value| <= 1) must be reported as FAIL.
# usage: p5_f32.py --bin DIR --p4 P4.json --work DIR [--jobs 4] [--consts FILE] [--out FILE]
import sys, os, json, struct, subprocess, time
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consts as CO
import canon
import gmpy2
from gmpy2 import mpfr
import numpy as np


def f32_of_bits(u):
    return struct.unpack('<f', struct.pack('<I', u))[0]


def to_f32(d):
    return struct.unpack('<f', struct.pack('<f', d))[0]


def neighbours(z):
    z32 = np.float32(z)
    up = float(np.nextafter(z32, np.float32(np.inf)))
    dn = float(np.nextafter(z32, np.float32(-np.inf)))
    return dn, up


def decide(x, z):
    """('ok' | 'FAIL' | 'unresolved', precision, distance of tanh to the nearest midpoint in float32 ulps of z)"""
    dn, up = neighbours(z)
    zf = Fr(z)
    m_lo = (Fr(dn) + zf) / 2
    m_hi = (zf + Fr(up)) / 2
    gap = Fr(up) - zf
    p = 64
    while p <= 16384:
        D = gmpy2.context(precision=p, round=gmpy2.RoundDown)
        U = gmpy2.context(precision=p, round=gmpy2.RoundUp)
        X = mpfr(x, p)
        assert X == x
        lo = Fr(*D.tanh(X).as_integer_ratio())
        hi = Fr(*U.tanh(X).as_integer_ratio())
        if m_lo < lo and hi < m_hi:
            d = min(lo - m_lo, m_hi - hi) / gap
            return 'ok', p, float(d)
        if hi < m_lo or lo > m_hi:
            return 'FAIL', p, float(min(abs(lo - m_lo), abs(hi - m_hi)) / gap)
        p *= 2
    return 'unresolved', p, 0.0


def read_recs(fn):
    data = open(fn, 'rb').read()
    assert len(data) % 12 == 0
    for i in range(0, len(data), 12):
        u, tb = struct.unpack('<IQ', data[i:i + 12])
        yield u, struct.unpack('<d', struct.pack('<Q', tb))[0]


def main():
    path, rest = CO.cli_path(sys.argv[1:])
    a = {'--bin': None, '--p4': None, '--work': None, '--jobs': '4', '--out': None}
    for i in range(0, len(rest), 2):
        a[rest[i]] = rest[i + 1]
    K = CO.load(path)
    p, q, c = K['p'], K['q'], K['c']
    p4 = json.load(open(a['--p4']))
    assert p4['constants']['consts_sha256'] == CO.describe(K)['consts_sha256']
    Bhex = p4['TOTAL_BOUND_B_hex_up']
    # the C filter's widening (f32_filter.c): Bf = fl(2B + 4u); computed lo <= |t| (1 - Bf (1-u)) (1+u) must be <= |t|/(1+B)
    # and computed hi >= |t| (1 + Bf (1-u)) (1-u) must be >= |t|/(1-B); checked exactly for the B used
    Bd = float.fromhex(Bhex)
    assert Fr(Bd) >= Fr(p4['TOTAL_BOUND_B'])
    Bf = 2.0 * Bd + 4.0 * 2.0 ** -53
    uq = Fr(1, 2 ** 53)
    widen_ok = (1 - Fr(Bf) * (1 - uq)) * (1 + uq) * (1 + Fr(Bd)) <= 1 and (1 + Fr(Bf) * (1 - uq)) * (1 - uq) * (1 - Fr(Bd)) >= 1
    assert widen_ok
    os.makedirs(a['--work'], exist_ok=True)
    t0 = time.time()
    J = int(a['--jobs'])
    edges = [((1 << 32) * k) // J for k in range(J + 1)]
    procs = []
    for k in range(J):
        und = os.path.join(a['--work'], 'undecided_%d.bin' % k)
        sam = os.path.join(a['--work'], 'sample_%d.bin' % k)
        cmd = [os.path.join(a['--bin'], 'f32_filter'), str(edges[k]), str(edges[k + 1]), Bhex, und, sam]
        procs.append((subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True), und, sam))
    shards = []
    rc = 0
    for pr, und, sam in procs:
        o, _ = pr.communicate()
        rc |= pr.returncode
        shards.append(json.loads(o))
    t_c = time.time() - t0
    tot = {k: sum(s[k] for s in shards) for k in ('n', 'nan', 'nan_bad', 'inf', 'inf_bad', 'zero', 'zero_bad', 'decided',
                                                  'decided_z_is_1', 'undecided', 'impossible', 'neon_lane_compares',
                                                  'neon_mismatch', 'odd_checked', 'odd_bad', 'abs_t_gt_1', 'samples', 't_drops', 'z_drops')}
    assert tot['n'] == 1 << 32
    # step 2: MPFR for the undecided patterns
    t1 = time.time()
    res = {'ok': 0, 'FAIL': 0, 'unresolved': 0}
    fails, prec_hist, canon_mismatch, min_d, min_d_x = [], {}, 0, None, None
    und_list = []
    for _, und, _ in procs:
        for u, t in read_recs(und):
            x = f32_of_bits(u)
            if canon.rtanh_canon(x, p, q, c).hex() != t.hex():
                canon_mismatch += 1
            z = to_f32(t)
            r, prec, d = decide(x, z)
            res[r] += 1
            prec_hist[prec] = prec_hist.get(prec, 0) + 1
            und_list.append(u)
            if r == 'ok' and (min_d is None or d < min_d):
                min_d, min_d_x = d, x
            if r != 'ok':
                fails.append({'u': '%08x' % u, 'x': x.hex(), 't': t.hex(), 'z': z.hex(), 'result': r, 'prec': prec, 'dist_ulps32': d})
    t_mp = time.time() - t1
    # cross-check on the sample
    t2 = time.time()
    sres = {'ok': 0, 'FAIL': 0, 'unresolved': 0}
    s_canon_mismatch, s_fail = 0, []
    nsam = 0
    for _, _, sam in procs:
        for u, t in read_recs(sam):
            nsam += 1
            x = f32_of_bits(u)
            ct = canon.rtanh_canon(x, p, q, c)
            if not (ct != ct and t != t) and ct.hex() != t.hex():
                s_canon_mismatch += 1
            if x != x or x in (float('inf'), float('-inf')) or x == 0:
                continue
            r, prec, d = decide(x, to_f32(t))
            sres[r] += 1
            if r != 'ok':
                s_fail.append({'u': '%08x' % u, 'result': r})
    t_s = time.time() - t2
    # negative control of the MPFR checker: a neighbour of the right z must be reported as a FAILURE
    neg = {'tried': 0, 'reported_FAIL': 0}
    for _, und, sam in procs:
        for fn in (und, sam):
            for u, t in list(read_recs(fn))[:60]:
                x = f32_of_bits(u)
                if x != x or x in (float('inf'), float('-inf')) or x == 0:
                    continue
                z = to_f32(t)
                for wrong in neighbours(z):
                    if abs(wrong) > 1.0:
                        continue
                    neg['tried'] += 1
                    if decide(x, wrong)[0] == 'FAIL':
                        neg['reported_FAIL'] += 1
    proven = (rc == 0 and tot['nan_bad'] == 0 and tot['inf_bad'] == 0 and tot['zero_bad'] == 0 and tot['impossible'] == 0
              and res['FAIL'] == 0 and res['unresolved'] == 0)
    out = {'item': 5, 'constants': CO.describe(K), 'B_used': Bhex, 'B_decimal_item4': p4['TOTAL_BOUND_B'],
           'function': shards[0]['fn'], 'shards': shards, 'totals': tot,
           'all_patterns': tot['n'], 'finite_nonzero_decided_by_bound': tot['decided'], 'undecided_sent_to_mpfr': tot['undecided'],
           'mpfr_results': res, 'mpfr_precision_histogram': {str(k): v for k, v in sorted(prec_hist.items())},
           'undecided_patterns_hex': ['%08x' % u for u in sorted(und_list)][:2000],
           'closest_to_a_midpoint_among_undecided_float32_ulps': min_d, 'closest_x': min_d_x.hex() if min_d_x is not None else None,
           'failures': fails, 'undecided_C_vs_python_canon_mismatch': canon_mismatch,
           'sample': {'patterns': nsam, 'C_vs_python_canon_mismatch': s_canon_mismatch, 'mpfr': sres, 'fails': s_fail[:20]},
           'checker_negative_control_neighbour_of_z': neg, 'filter_widening_inequalities_hold': widen_ok,
           'STATEMENT_PROVEN': proven and neg['tried'] > 0 and neg['reported_FAIL'] == neg['tried'],
           'seconds_C': round(t_c, 1), 'seconds_mpfr_undecided': round(t_mp, 1), 'seconds_sample': round(t_s, 1)}
    js = json.dumps(out, indent=1)
    print(js)
    if a['--out']:
        with open(a['--out'], 'w') as f:
            f.write(js + '\n')
    return 0 if proven else 1


if __name__ == '__main__':
    sys.exit(main())
