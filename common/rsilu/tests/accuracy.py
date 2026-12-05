"""(b) Accuracy of RSiLU vs SiLU in float64 (dense grid + local refinement of each maximum), compared with c1fit.json.
Also: the float64 canonical evaluation vs the exact rational (mpmath, 50 digits), and the analytic derivative vs mpmath.
Writes tests/out/accuracy.json.
Exit status: 0 only if passed, 1 otherwise."""
import json, os, sys
import numpy as np
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import rsilu  # noqa: E402

C = json.load(open(os.path.join(HERE, "..", "coeffs.json")))
LV, LD = C["error_bounds"]["max_abs_value_err_vs_silu"], C["error_bounds"]["max_abs_deriv_err_vs_silu"]


def sig(x):
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + e), e / (1 + e))


def silu(x):
    return x * sig(x)


def dsilu(x):
    s = sig(x)
    return s * (1 + x * (1 - s))


ev = lambda x: rsilu.rsilu_ref(x) - silu(x)
ed = lambda x: rsilu.rsilu_ref_deriv(x) - dsilu(x)


def sup(fn, lo, hi, h):
    xs = np.arange(lo, hi + h / 2, h)
    e = np.abs(fn(xs))
    # local maxima of |e| on the grid, keep those within 1% of the top
    loc = np.flatnonzero((e[1:-1] >= e[:-2]) & (e[1:-1] >= e[2:])) + 1
    loc = loc[e[loc] > 0.99 * e.max()]
    best = (0.0, 0.0)
    for i in loc:
        a, b = xs[i] - h, xs[i] + h
        for _ in range(8):  # zoom: 2001-point grid, shrink to +-2 steps around the max
            g = np.linspace(a, b, 2001)
            eg = np.abs(fn(g))
            j = int(np.argmax(eg))
            st = (b - a) / 2000
            a, b = g[j] - 2 * st, g[j] + 2 * st
        if eg[j] > best[0]:
            best = (float(eg[j]), float(g[j]))
    return best, float(e.max())


out = {}
(v, xv), vgrid = sup(ev, -60, 60, 1e-4)
(d, xd), dgrid = sup(ed, -60, 60, 1e-4)
# tails: |x| up to 1e7 on a log grid (both channels decay)
tl = np.concatenate([-np.logspace(np.log10(60), 7, 200001), np.logspace(np.log10(60), 7, 200001)])
out["value"] = {"max_abs_err": v, "at_x": xv, "grid_1e-4_max": vgrid, "c1fit_level": LV, "rel_diff_vs_c1fit": abs(v - LV) / LV,
                "tail_max_|x|>60": float(np.abs(ev(tl)).max())}
out["deriv"] = {"max_abs_err": d, "at_x": xd, "grid_1e-4_max": dgrid, "c1fit_level": LD, "rel_diff_vs_c1fit": abs(d - LD) / LD,
                "tail_max_|x|>60": float(np.abs(ed(tl)).max())}
out["deriv_at_0"] = {"+0": float(rsilu.rsilu_ref_deriv(0.0)), "-0": float(rsilu.rsilu_ref_deriv(-0.0))}
out["value_at_0"] = {"+0": repr(float(rsilu.rsilu_ref(0.0))), "-0": repr(float(rsilu.rsilu_ref(-0.0)))}

# float64 canonical evaluation vs exact rational (50 digits)
mp.mp.dps = 50
n = [mp.mpf(s) for s in C["n_repr"]]
dd = [mp.mpf(s) for s in C["d_repr"]]
def exact(x):
    t = abs(mp.mpf(x)); t = min(t, mp.mpf(10) ** 6)
    N = n[0] + n[1] * t + n[2] * t ** 2
    D = sum(dd[k] * t ** k for k in range(6))
    Np = n[1] + 2 * n[2] * t
    Dp = sum(k * dd[k] * t ** (k - 1) for k in range(1, 6))
    R = -t * N / D
    Rp = -N / D - t * (Np * D - N * Dp) / D ** 2
    return max(mp.mpf(x), 0) + R, (1 + Rp if x > 0 else -Rp)
rng = np.random.default_rng(7)
xs = np.concatenate([rng.standard_normal(1500) * 3, rng.uniform(-40, 40, 1000), rng.standard_normal(500) * 1e-3])
ref_v, ref_d = rsilu.rsilu_ref(xs), rsilu.rsilu_ref_deriv(xs)
abs_v, abs_d, ulp_v, ulp_d = [], [], [], []
for x, a, b in zip(xs, ref_v, ref_d):
    ev_, ed_ = exact(float(x))
    abs_v.append(float(abs(mp.mpf(a) - ev_))); abs_d.append(float(abs(mp.mpf(b) - ed_)))
    if abs(ev_) >= 1e-3:
        ulp_v.append(float(abs(mp.mpf(a) - ev_) / np.spacing(abs(float(ev_)))))
    if abs(ed_) >= 1e-3:
        ulp_d.append(float(abs(mp.mpf(b) - ed_) / np.spacing(abs(float(ed_)))))
out["float64_eval_vs_exact_rational"] = {"n_points": int(xs.size), "max_abs_err_value": max(abs_v), "max_abs_err_deriv": max(abs_d),
                                         "max_ulp_value_where_|y|>=1e-3": max(ulp_v), "max_ulp_deriv_where_|y'|>=1e-3": max(ulp_d),
                                         "x_range": "|x| <= ~40 (normal(0, 3), uniform(-40, 40), normal(0, 1e-3))",
                                         "note": "rounding error of the canonical double evaluation (not the approximation error); "
                                                 "relative error is large only next to the zeros of N(t), where the value itself is ~0"}
# large |x| (log-uniform 40 .. 3e7, both signs): absolute error grows with |x|, relative error stays at the ulp level
xb = np.sign(rng.standard_normal(600)) * 10.0 ** rng.uniform(np.log10(40), np.log10(3e7), 600)
bv, bd = rsilu.rsilu_ref(xb), rsilu.rsilu_ref_deriv(xb)
ab_v, ab_d, ul_v = [], [], []
for x, a, b in zip(xb, bv, bd):
    ev_, ed_ = exact(float(x))
    ab_v.append(float(abs(mp.mpf(a) - ev_))); ab_d.append(float(abs(mp.mpf(b) - ed_)))
    ul_v.append(float(abs(mp.mpf(a) - ev_) / np.spacing(abs(float(ev_)))))
out["float64_eval_vs_exact_rational_large_x"] = {"n_points": int(xb.size), "x_range": "40 <= |x| <= 3e7 (log-uniform)",
                                                 "max_abs_err_value": max(ab_v), "max_ulp_value": max(ul_v), "max_abs_err_deriv": max(ab_d)}
# shape facts: N(t) has two positive roots, so RSiLU(x) > 0 (tiny) for x in (-t2, -t1), unlike SiLU (< 0 for all x < 0)
r = sorted(float(z.real) for z in np.roots([rsilu.N2, rsilu.N1, 1.0]))
g = np.linspace(-r[1], -r[0], 200001)
yv = rsilu.rsilu_ref(g)
out["shape"] = {"N_roots_t": r, "positive_on_x_interval": [-r[1], -r[0]], "max_value_there": float(yv.max()), "at_x": float(g[np.argmax(yv)]),
                "silu_there": float(silu(np.array([g[np.argmax(yv)]]))[0]),
                "min_value_x<0": float(rsilu.rsilu_ref(np.linspace(-20, 0, 2000001)).min()), "silu_min": float(silu(np.linspace(-20, 0, 2000001)).min())}
# float32 variant (every op in float32, float32 coefficients; = C rsilu_f / JS rsiluF32, see parity.json f32_value)
def rs_f32(xf):
    f = np.float32
    with np.errstate(all="ignore"):
        t = np.abs(xf); t = np.where(t > f(1e6), f(1e6), t)
        N = f(rsilu.N2) * t + f(rsilu.N1); N = N * t + f(1)
        D = f(rsilu.D5) * t + f(rsilu.D4); D = D * t + f(rsilu.D3); D = D * t + f(rsilu.D2); D = D * t + f(rsilu.D1); D = D * t + f(2)
        return (np.where(xf < 0, f(0), xf) + (-t * N) / D).astype(f)
xf = (np.arange(-600000, 600001) * 1e-4).astype(np.float32)
yf = rs_f32(xf).astype(np.float64); yd = rsilu.rsilu_ref(xf.astype(np.float64))
out["float32_variant"] = {"grid": "x = float32(i * 1e-4), |x| <= 60", "max_abs_diff_vs_double_rsilu": float(np.abs(yf - yd).max()),
                          "max_abs_err_vs_silu": float(np.abs(yf - silu(xf.astype(np.float64))).max()),
                          "max_abs_diff_vs_double_rsilu_where_|x|<=8": float(np.abs(yf - yd)[np.abs(xf) <= 8].max())}
out["passed"] = bool(out["value"]["rel_diff_vs_c1fit"] < 1e-8 and out["deriv"]["rel_diff_vs_c1fit"] < 1e-8 and out["deriv_at_0"]["+0"] == 0.5
                     and out["value"]["tail_max_|x|>60"] < LV and out["deriv"]["tail_max_|x|>60"] < LD)
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "accuracy.json"), out)
print(json.dumps(out, indent=1))
sys.exit(0 if out["passed"] else 1)
