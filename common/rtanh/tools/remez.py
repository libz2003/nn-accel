# remez.py -- the fit behind RTanh: minimax rational approximation tanh(x) ~ x * P(s) / Q(s), s = x^2, P(0) = Q(0) = 1, on
# x in [0, c], minimizing the RELATIVE error max |x P/Q - tanh x| / tanh x (rational Remez: Newton on the reference system,
# then exchange of the reference with the alternating extrema; mpmath).
#
# This is the designer's script of the tanh design (stage D2, 2026-11-26: tmp/tanh/d2/src/remez.py, sha256 6d084da9...) with
# only these changes: this comment, the options --out / --check below and the final output step. The fit itself (start
# reference, Newton step, grids, extrema search, exchange, stopping rule, output formatting) is unchanged, so it reproduces
# the record ../provenance/remez_9_10_19.0625.json: every key the record has (n, m, c, E, emax, qmin_on_grid, p, q, extrema_x,
# hist) comes out with the identical value (mpmath 1.3.0; checked 2026-11-26). The record was written by an earlier state of the
# same script that did not yet print the keys "pin", "sat_rel_at_c" and "endpoint_rel_err", so the files are not byte-identical.
#
#   python3 -I -B tools/remez.py 9 10 19.0625 60                       -> the JSON record on stdout (about 3 seconds)
#   python3 -I -B tools/remez.py 9 10 19.0625 60 --out FILE           -> the same JSON into FILE
#   python3 -I -B tools/remez.py 9 10 19.0625 60 --check ../rtanh.json -> exit 0 only if every coefficient of the new fit,
#        rounded to the nearest double exactly as tools/make_rtanh.py rounds the record (Python float() of the 40-digit
#        decimal string: correctly rounded), equals rtanh.json's p / q bit for bit, and every key of the record has the same
#        value in the new output (p, q, E, emax, extrema, history); prints what differs otherwise (on stderr).
#
# usage: python remez.py n m c [dps] [pin] [--out FILE] [--check RTANH_JSON]
#   pin=1: also force c*P(c^2) = Q(c^2) (t(c) = 1 exactly: continuous saturation); then the reference has N points in (0, c)
#   and the endpoint error is fixed (= 1/tanh(c) - 1). RTanh uses no pin (dps 60).
# Output JSON: coefficients p1..pn, q1..qm (40-digit mp strings; p0 = q0 = 1 implied), E (the levelled error), emax (max |e|
# found on a 6000-point grid plus refinement), reference extrema, the iteration history.
import sys, json
import mpmath as mp

_args = sys.argv[1:]
OUT = CHECK = None
if '--out' in _args:
    i = _args.index('--out'); OUT = _args[i + 1]; del _args[i:i + 2]
if '--check' in _args:
    i = _args.index('--check'); CHECK = _args[i + 1]; del _args[i:i + 2]
sys.argv = sys.argv[:1] + _args

n, m, c = int(sys.argv[1]), int(sys.argv[2]), mp.mpf(sys.argv[3])
mp.mp.dps = int(sys.argv[4]) if len(sys.argv) > 4 else 50
PIN = len(sys.argv) > 5 and sys.argv[5] == '1'
N = n + m  # unknowns p1..pn, q1..qm ; plus E -> N+1 reference points

def g(s):
    if s == 0:
        return mp.mpf(1)
    r = mp.sqrt(s)
    return mp.tanh(r) / r

def pv(cf, s):  # cf[0] = 1 implied: 1 + cf[0] s + cf[1] s^2 ...
    acc = mp.mpf(0)
    for a in reversed(cf):
        acc = acc * s + a
    return 1 + acc * s

def err(p, q, s):
    return pv(p, s) / pv(q, s) / g(s) - 1

S = c * c

def newton(p, q, E, ref):
    G = [g(s) for s in ref]
    for it in range(60):
        F = []
        J = mp.matrix(N + 1, N + 1)
        if PIN:  # row 0: P(S) - Q(S)/c = 0  (c P(S) = Q(S)); then N reference rows
            F.append(pv(p, S) - pv(q, S) / c)
            for k in range(n):
                J[0, k] = S ** (k + 1)
            for k in range(m):
                J[0, n + k] = -S ** (k + 1) / c
            J[0, N] = 0
        off = 1 if PIN else 0
        for i0, s in enumerate(ref):
            i = i0 + off
            sg = 1 if i0 % 2 == 0 else -1
            P, Q = pv(p, s), pv(q, s)
            F.append(P - G[i0] * (1 + sg * E) * Q)
            for k in range(n):
                J[i, k] = s ** (k + 1)
            for k in range(m):
                J[i, n + k] = -G[i0] * (1 + sg * E) * s ** (k + 1)
            J[i, N] = -G[i0] * sg * Q
        d = mp.lu_solve(J, mp.matrix(F))
        p = [p[k] - d[k] for k in range(n)]
        q = [q[k] - d[n + k] for k in range(m)]
        E = E - d[N]
        if max(abs(v) for v in d) < mp.mpf(10) ** (-mp.mp.dps + 8):
            break
    return p, q, E

def grid(K):
    # dense grid in x, denser near 0 and c (Chebyshev-like in x)
    return [c * (1 - mp.cos(mp.pi * j / K)) / 2 for j in range(1, K + 1)]

def extrema(p, q, K=3000):
    xs = grid(K)
    es = [err(p, q, x * x) for x in xs]
    # split into sign runs, take max |e| in each, refine by golden section on |e|
    runs = []
    cur = [0]
    for j in range(1, len(xs)):
        if mp.sign(es[j]) == mp.sign(es[cur[-1]]) or es[j] == 0:
            cur.append(j)
        else:
            runs.append(cur); cur = [j]
    runs.append(cur)
    pts = []
    for r in runs:
        j = max(r, key=lambda k: abs(es[k]))
        lo = xs[j - 1] if j > 0 else mp.mpf(0)
        hi = xs[j + 1] if j + 1 < len(xs) else c
        if j + 1 >= len(xs):
            if PIN:
                continue
            pts.append((c, err(p, q, S))); continue
        f = lambda x: -abs(err(p, q, x * x))
        a, b = lo, hi
        gr = (mp.sqrt(5) - 1) / 2
        x1, x2 = b - gr * (b - a), a + gr * (b - a)
        f1, f2 = f(x1), f(x2)
        for _ in range(80):
            if f1 < f2:
                a, x1, f1 = x1, x2, f2; x2 = a + gr * (b - a); f2 = f(x2)
            else:
                b, x2, f2 = x2, x1, f1; x1 = b - gr * (b - a); f1 = f(x1)
        xm = (a + b) / 2
        pts.append((xm, err(p, q, xm * xm)))
    return pts

def choose(pts):
    # keep an alternating subsequence of length N+1 with the largest |e| (standard: merge same-sign, then trim smallest ends)
    seq = []
    for x, e in pts:
        if seq and mp.sign(seq[-1][1]) == mp.sign(e):
            if abs(e) > abs(seq[-1][1]):
                seq[-1] = (x, e)
        else:
            seq.append((x, e))
    while len(seq) > NREF:
        if abs(seq[0][1]) < abs(seq[-1][1]):
            seq.pop(0)
        else:
            seq.pop()
    return seq

NREF = N if PIN else N + 1
# initial reference: Chebyshev-like points in x on (0, c]  (PIN: on (0, c))
ref = [(c * (1 - mp.cos(mp.pi * (i + 1) / (NREF + (1 if PIN else 0)))) / 2) ** 2 for i in range(NREF)]
p, q, E = [mp.mpf(0)] * n, [mp.mpf(0)] * m, mp.mpf(0)
hist = []
if PIN:  # warm start: the unpinned minimax (N+1 points incl. c), then its N interior reference points
    PIN = False; NREF = N + 1
    ref0 = [(c * (1 - mp.cos(mp.pi * (i + 1) / (N + 1))) / 2) ** 2 for i in range(N + 1)]
    p, q, E = newton(p, q, E, ref0)
    for it in range(40):
        seq = choose(extrema(p, q, 2000))
        if len(seq) < NREF:
            break
        emax0 = max(abs(e) for _, e in seq)
        ref0 = [x * x for x, _ in seq]
        if emax0 <= abs(E) * (1 + mp.mpf('1e-6')):
            break
        p, q, E = newton(p, q, E, ref0)
    PIN = True; NREF = N
    ref = ref0[:N]
p, q, E = newton(p, q, E, ref)
for it in range(40):
    pts = extrema(p, q, 2000 if it < 30 else 4000)
    seq = choose(pts)
    emax = max(abs(e) for _, e in pts)
    hist.append([float(abs(E)), float(emax), len(seq)])
    if len(seq) < NREF:
        print(json.dumps({"error": "lost alternation", "hist": hist}), flush=True)
        sys.exit(1)
    if emax <= abs(E) * (1 + mp.mpf('1e-6')):
        break
    ref = [x * x for x, _ in seq]
    p, q, E = newton(p, q, E, ref)

pts = extrema(p, q, 6000)
emax = max(abs(e) for _, e in pts)
sat = 1 / mp.tanh(c) - 1  # relative error of t = 1 at x = c
endpoint_err = err(p, q, S)
# poles of Q on [0, S]? (Q > 0 check at grid)
qmin = min(pv(q, (c * j / 5000) ** 2) for j in range(5001))
out = {"n": n, "m": m, "c": str(c), "pin": PIN, "sat_rel_at_c": mp.nstr(sat, 8), "endpoint_rel_err": mp.nstr(endpoint_err, 8), "E": mp.nstr(abs(E), 12), "emax": mp.nstr(emax, 12), "qmin_on_grid": mp.nstr(qmin, 6),
       "p": [mp.nstr(v, 40) for v in p], "q": [mp.nstr(v, 40) for v in q],
       "extrema_x": [mp.nstr(x, 20) for x, _ in pts], "hist": hist}
text = json.dumps(out)
if OUT:
    with open(OUT, "w") as f:
        f.write(text + "\n")
else:
    print(text)
if CHECK:
    import os
    R = json.load(open(CHECK, encoding="utf-8"))
    rec = json.load(open(os.path.join(os.path.dirname(os.path.abspath(CHECK)), R["provenance"]["source"]), encoding="utf-8"))
    pd, qd = [1.0] + [float(v) for v in out["p"]], [1.0] + [float(v) for v in out["q"]]
    bad = []
    if [v.hex() for v in pd] != R["p_hexfloat"]:
        bad.append(("p", [v.hex() for v in pd], R["p_hexfloat"]))
    if [v.hex() for v in qd] != R["q_hexfloat"]:
        bad.append(("q", [v.hex() for v in qd], R["q_hexfloat"]))
    for k in rec:
        if out.get(k) != rec[k]:
            bad.append(("record " + k, out[k], rec[k]))
    if float(out["c"]) != R["c"]:
        bad.append(("c", out["c"], R["c"]))
    print(json.dumps({"check": os.path.basename(CHECK), "coefficients_bit_identical": not any(b[0] in ("p", "q", "c") for b in bad),
                      "record_strings_identical": not any(b[0].startswith("record") for b in bad), "differences": bad}),
          file=sys.stderr)
    sys.exit(1 if bad else 0)
