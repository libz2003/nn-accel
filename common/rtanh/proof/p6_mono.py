# p6_mono.py -- proof item 6: monotonicity facts.
#
# Proven (from the total bound B of item 4; no computation needed beyond B):
#   (a) Drops are bounded: for doubles 0 <= x < x', tanh(x') > tanh(x) gives
#           t^(x') >= (1 - B) tanh(x') > (1 - B) tanh(x) >= t^(x) (1 - B)/(1 + B),
#       so a drop t^(x) - t^(x') is at most t^(x) 2B/(1 + B). The spacing of doubles just below a positive v is >= v 2^-53, so
#       a drop is less than 2B/(1 + B) 2^53 ulps (ulp = spacing just below the larger value). The same holds for x < 0 (odd).
#   (b) A drop needs tanh(x')/tanh(x) < (1 + B)/(1 - B): along consecutive doubles tanh grows by at most a factor
#       1 + 2^-52 (x tanh'/tanh <= 1), far less than 1 + 2B, so the bound alone excludes drops NOWHERE in (2^-30, c];
#       for |x| <= 2^-30 (t^ = x) and |x| > c (t^ = +-1) the function is monotone (proven in items 2 and 3).
#   (c) z = (float)t^ is non-decreasing on float32 inputs: by item 5, z(x) = RN32(tanh x) for every float32 x, and both
#       RN32 and tanh are non-decreasing.
#   (d) Where a drop can occur (the argument; README.md of this folder, item 6): for 0 < x <= c the computed s^ = fl(x x), P^ and
#       Q^ (positive coefficients, every Horner operation separately rounded and monotone in its non-negative operands) and
#       y^ = fl(x P^) are non-decreasing in x; for a fixed Q^, fl(y^ / Q^) and the clamp are non-decreasing in y^. So between
#       neighbouring doubles x- < x a drop needs Q^(x) > Q^(x-): a drop can occur only where the computed Q steps up (not every
#       step gives one). Enumerated (qsteps.c, exhaustive by this argument): every step of Q^ for x in [2^-30, 2^-14] and t^ at
#       it; with t^ = x for |x| <= 2^-30 (item 2) the first drop found there is the first drop for x > 0 (and, by oddness, the
#       first in |x|). qsteps.c also checks itself: its own canonical evaluation = the C function at every step, and brute-force
#       walks over 2^24 consecutive doubles (around the first drop and from 1.5 2^-7) find the same steps and drops.
# Measured (not proven): drops of t^ along consecutive doubles in windows (mono_dbl, N doubles from each start), and
# along consecutive float32 inputs (all of them; from the item 5 run's shard records).
# usage: p6_mono.py --bin DIR --p4 P4.json [--p5 P5.json] [--n 16777216] [--jobs 4] [--consts FILE] [--out FILE]
import sys, os, json, subprocess, time
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consts as CO


def main():
    path, rest = CO.cli_path(sys.argv[1:])
    a = {'--bin': None, '--p4': None, '--p5': None, '--n': str(1 << 24), '--jobs': '4', '--out': None}
    for i in range(0, len(rest), 2):
        a[rest[i]] = rest[i + 1]
    K = CO.load(path)
    p4 = json.load(open(a['--p4']))
    assert p4['constants']['consts_sha256'] == CO.describe(K)['consts_sha256']
    B = Fr(p4['TOTAL_BOUND_B'])
    drop_rel = 2 * B / (1 + B)
    drop_ulps = drop_rel * 2 ** 53
    c = K['c']
    starts = []
    for k in range(-30, 5):
        starts.append(2.0 ** k)
    for k in range(-10, 4):
        starts.append(1.5 * 2.0 ** k)
    starts += [float(v) for v in range(1, 20)]
    starts += [15.68677, 15.6868, 16.97, 17.5]
    n = int(a['--n'])
    xc = c
    import math
    for _ in range(n):
        xc = math.nextafter(xc, 0.0)
    starts.append(xc)                       # the last window ends exactly at c
    starts = sorted(set(s for s in starts if s < c))
    J = int(a['--jobs'])
    t0 = time.time()
    procs = []
    for k in range(J):
        part = starts[k::J]
        cmd = [os.path.join(a['--bin'], 'mono_dbl'), str(n)] + [s.hex() for s in part]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True))
    rows = []
    for pr in procs:
        o, _ = pr.communicate()
        rows += [json.loads(l) for l in o.splitlines() if l.strip()]
    rows.sort(key=lambda r: r['x0_dec'])
    worst = max(rows, key=lambda r: r['max_drop_ulps'])
    out = {'item': 6, 'constants': CO.describe(K), 'B_item4': p4['TOTAL_BOUND_B'],
           'proven_max_drop_relative_to_larger_value': CO.dec_up(drop_rel, 4),
           'proven_max_drop_ulps': float(drop_ulps),
           'proven_monotone': ['|x| <= 2^-30 (t = x)', '|x| > c (t = +-1)', 'z = (float)t on float32 inputs (from item 5)'],
           'windows': {'doubles_per_window': n, 'count': len(rows), 'total_drops': sum(r['drops'] for r in rows),
                       'total_z_drops': sum(r['z_drops'] for r in rows),
                       'max_drop_ulps': worst['max_drop_ulps'], 'max_drop_ulps_x': worst['max_drop_ulps_x'],
                       'rows': [{'x0': r['x0_dec'], 'drops': r['drops'], 'max_drop_ulps': r['max_drop_ulps'],
                                 'at': r['max_drop_ulps_x'], 'z_drops': r['z_drops']} for r in rows]},
           'seconds_windows': round(time.time() - t0, 1)}
    # (d): every step of the computed Q in [2^-30, 2^-14] (one process, after the windows: at most 4 at a time)
    t1 = time.time()
    cmd = [os.path.join(a['--bin'], 'qsteps'), (2.0 ** -30).hex(), (2.0 ** -14).hex(), str(1 << 24), (1.5 * 2.0 ** -7).hex()]
    cmd += [v.hex() for v in K['q']] + [v.hex() for v in K['p']]
    qs = json.loads(subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True).stdout)
    checks_ok = (qs['t_equals_x_at_lo'] and qs['t_equals_x_just_below_lo'] and qs['own_eval_vs_fn_mismatches'] == 0
                 and qs['q_just_below_step_not_previous_value'] == 0 and qs['brute_force_at_first_drop']['agree']
                 and qs['brute_force_from_x1']['agree'])
    qs['share_of_steps_with_a_drop'] = round(qs['drops'] / qs['q_steps'], 4) if qs['q_steps'] else None
    qs['self_checks_ok'] = checks_ok
    qs['first_drop_for_x_gt_0'] = qs['first_drop_x_dec'] if (checks_ok and qs['drops']) else None
    qs['argument'] = ('a drop between neighbouring doubles 0 < x- < x <= c needs Q^(x) > Q^(x-) (header (d), README.md of proof/, '
                      'item 6); every step of Q^ in [lo, hi] enumerated by bisection; t^ = x for |x| <= 2^-30 (item 2)')
    qs['seconds'] = round(time.time() - t1, 1)
    out['q_steps_enumerated'] = qs
    if a['--p5']:
        p5 = json.load(open(a['--p5']))
        sh = p5['shards']
        w = max(sh, key=lambda s: s['t_max_drop_ulps'])
        out['float32_inputs_all'] = {'t_drops': p5['totals']['t_drops'], 'z_drops': p5['totals']['z_drops'],
                                     't_max_drop': max(s['t_max_drop'] for s in sh), 't_max_drop_ulps': w['t_max_drop_ulps'],
                                     't_max_drop_ulps_x': w['t_max_drop_ulps_x']}
    js = json.dumps(out, indent=1)
    print(js)
    if a['--out']:
        with open(a['--out'], 'w') as f:
            f.write(js + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
