"""QSiLU accuracy in float64: |QSiLU - SiLU| and |QSiLU' - SiLU'| (dense grid + local refinement of each maximum, and the tails),
relative error by region, the local optimality of a (C^1 norm at a +- 1e-4, 1e-3 on the fit's grid), the canonical double
evaluation vs the exact rational (mpmath, 50 digits), the float32 variant, shape facts. Compared with fit02.json via qsilu.json.
Writes tests/out/q_accuracy.json.
Exit status: 0 only if passed, 1 otherwise."""
import json, os, sys
import numpy as np
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import qsilu  # noqa: E402

C = json.load(open(os.path.join(HERE, "..", "qsilu.json"), encoding="utf-8"))
EB = C["error_bounds"]
LV, LD = EB["max_abs_value_err_vs_silu"], EB["max_abs_deriv_err_vs_silu"]
A = qsilu.A


def sig(x):
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + e), e / (1 + e))


def silu(x):
    return x * sig(x)


def dsilu(x):
    s = sig(x)
    return s * (1 + x * (1 - s))


ev = lambda x: qsilu.qsilu_ref(x) - silu(x)
ed = lambda x: qsilu.qsilu_ref_deriv(x) - dsilu(x)


def sup(fn, lo, hi, h):
    xs = np.arange(lo, hi + h / 2, h)
    e = np.abs(fn(xs))
    loc = np.flatnonzero((e[1:-1] >= e[:-2]) & (e[1:-1] >= e[2:])) + 1
    loc = loc[e[loc] > 0.99 * e.max()]
    best = (0.0, 0.0)
    for i in loc:
        a, b = xs[i] - h, xs[i] + h
        for _ in range(8):
            g = np.linspace(a, b, 2001)
            eg = np.abs(fn(g))
            j = int(np.argmax(eg))
            st = (b - a) / 2000
            a, b = g[j] - 2 * st, g[j] + 2 * st
        if eg[j] > best[0]:
            best = (float(eg[j]), float(g[j]))
    return best, float(e.max()), sorted({round(abs(float(xs[i])), 3) for i in loc})


out = {}
with np.errstate(all="ignore"):
    (v, xv), vgrid, vloc = sup(ev, -60, 60, 1e-4)
    (d, xd), dgrid, dloc = sup(ed, -60, 60, 1e-4)
    tl = np.concatenate([-np.logspace(np.log10(60), 7, 200001), np.logspace(np.log10(60), 7, 200001)])
    out["value"] = {"max_abs_err": v, "at_x": xv, "maxima_|x|": vloc, "grid_1e-4_max": vgrid, "fit02_level": LV,
                    "rel_diff_vs_fit02": abs(v - LV) / LV, "tail_max_|x|>60": float(np.abs(ev(tl)).max()),
                    "note": "the error is even in x (QSiLU(x) - SiLU(x) = R(|x|) - SiLU(-|x|)): both signs reach the maximum"}
    out["deriv"] = {"max_abs_err": d, "at_x": xd, "maxima_|x|": dloc, "grid_1e-4_max": dgrid, "fit02_level": LD,
                    "rel_diff_vs_fit02": abs(d - LD) / LD, "tail_max_|x|>60": float(np.abs(ed(tl)).max())}
    out["c1_norm_sum"] = {"measured": v + d, "fit02": EB["c1_norm_sum"]}
    # relative error |QSiLU - SiLU| / |SiLU| by region (unbounded for x -> -inf: SiLU decays like |x| e^-|x|, QSiLU like 1/(a|x|))
    rel = {}
    for name, lo, hi in (("x in (0, 60]", 1e-4, 60.0), ("x in [-2, 0)", -2.0, -1e-4), ("x in [-4, 0)", -4.0, -1e-4), ("x in [-6, 0)", -6.0, -1e-4)):
        xs = np.linspace(lo, hi, 2_000_001)
        r = np.abs(ev(xs)) / np.abs(silu(xs))
        rel[name] = {"max_rel_err": float(r.max()), "at_x": float(xs[int(np.argmax(r))])}
    rel["examples"] = {repr(x0): {"qsilu": float(qsilu.qsilu_ref(x0)), "silu": float(silu(np.array(x0))), "rel_err": float(abs(ev(np.array(x0))) / abs(silu(np.array(x0))))}
                       for x0 in (-8.0, -10.0, -20.0)}
    out["relative_error"] = rel

# local optimality of a: the C^1 norm on fit02.py's own grid (t in [0, 40] step 5e-5, [40, 4000] step ~0.099), at a and a +- 1e-4, 1e-3
T = np.concatenate([np.linspace(0, 40, 800001), np.linspace(40, 4000, 40001)[1:]])
s_ = 0.5 * (1 + np.tanh(-T / 2)); G, DG = -T * s_, s_ - T * s_ * (1 - s_)


def c1(a):
    D = 2 + a * T * T
    R, dR = -T / D, -(D - T * 2 * a * T) / D ** 2
    return float(np.max(np.abs(R - G)) + np.max(np.abs(-dR - DG)))


c0 = c1(A)
loc = {f"{k:+g}": c1(A + k) - c0 for k in (-1e-3, -1e-4, 1e-4, 1e-3)}
out["a_local_optimality"] = {"c1_at_a_fit_grid": c0, "fit02_c1": EB["c1_norm_sum"], "c1(a+k) - c1(a)": loc, "all_larger": all(v > 0 for v in loc.values())}
out["deriv_at_0"] = {"+0": float(qsilu.qsilu_ref_deriv(0.0)), "-0": float(qsilu.qsilu_ref_deriv(-0.0))}
out["value_at_0"] = {"+0": repr(float(qsilu.qsilu_ref(0.0))), "-0": repr(float(qsilu.qsilu_ref(-0.0)))}

# canonical double evaluation vs the exact rational (50 digits)
mp.mp.dps = 50
am = mp.mpf(C["a_repr"])


def exact(x):
    t = min(abs(mp.mpf(x)), mp.mpf(10) ** 6)
    D = 2 + am * t * t
    R = -t / D
    Rp = -(2 - am * t * t) / D ** 2
    return max(mp.mpf(x), 0) + R, (1 + Rp if x > 0 else -Rp)


rng = np.random.default_rng(7)
xs = np.concatenate([rng.standard_normal(1500) * 3, rng.uniform(-40, 40, 1000), rng.standard_normal(500) * 1e-3])
ref_v, ref_d = qsilu.qsilu_ref(xs), qsilu.qsilu_ref_deriv(xs)
abs_v, abs_d, ulp_v, ulp_d, worst = [], [], [], [], (0.0, 0.0)
for x, a, b in zip(xs, ref_v, ref_d):
    ev_, ed_ = exact(float(x))
    abs_v.append(float(abs(mp.mpf(a) - ev_))); abs_d.append(float(abs(mp.mpf(b) - ed_)))
    if abs(ev_) >= 1e-3:
        u = float(abs(mp.mpf(a) - ev_) / np.spacing(abs(float(ev_))))
        ulp_v.append(u)
        if u > worst[0]:
            worst = (u, float(x))
    if abs(ed_) >= 1e-3:
        ulp_d.append(float(abs(mp.mpf(b) - ed_) / np.spacing(abs(float(ed_)))))
out["float64_eval_vs_exact_rational"] = {"n_points": int(xs.size), "x_range": "normal(0, 3), uniform(-40, 40), normal(0, 1e-3)",
                                         "max_abs_err_value": max(abs_v), "max_abs_err_deriv": max(abs_d),
                                         "max_ulp_value_where_|y|>=1e-3": max(ulp_v), "worst_ulp_at_x": worst[1],
                                         "max_ulp_deriv_where_|y'|>=1e-3": max(ulp_d),
                                         "note": "rounding error of the canonical double evaluation (not the approximation error)"}
xb = np.sign(rng.standard_normal(600)) * 10.0 ** rng.uniform(np.log10(40), np.log10(3e7), 600)
bv, bd = qsilu.qsilu_ref(xb), qsilu.qsilu_ref_deriv(xb)
ab_v, ab_d, ul_v = [], [], []
for x, a, b in zip(xb, bv, bd):
    ev_, ed_ = exact(float(x))
    ab_v.append(float(abs(mp.mpf(a) - ev_))); ab_d.append(float(abs(mp.mpf(b) - ed_)))
    ul_v.append(float(abs(mp.mpf(a) - ev_) / np.spacing(abs(float(ev_)))))
out["float64_eval_vs_exact_rational_large_x"] = {"n_points": int(xb.size), "x_range": "40 <= |x| <= 3e7 (log-uniform)",
                                                 "max_abs_err_value": max(ab_v), "max_ulp_value": max(ul_v), "max_abs_err_deriv": max(ab_d)}
# shape facts
g = np.linspace(-20, 0, 2_000_001)
yv = qsilu.qsilu_ref(g)
out["shape"] = {"min_value_x<0": float(yv.min()), "at_x": float(g[int(np.argmin(yv))]), "exact_argmin": -float(np.sqrt(2 / A)),
                "exact_min": float(-np.sqrt(2 / A) / 4), "fit02_dip": EB["min_value_x<0"], "fit02_dip_at": EB["min_at_x"],
                "silu_min": float(silu(g).min()), "silu_argmin": float(g[int(np.argmin(silu(g)))]),
                "values_at_-3_-6_-20": [float(qsilu.qsilu_ref(v_)) for v_ in (-3.0, -6.0, -20.0)], "fit02_values": EB["value_at_-3_-6_-20"],
                "silu_at_-3_-6_-20": [float(silu(np.array(v_))) for v_ in (-3.0, -6.0, -20.0)],
                "second_derivative_at_0": "0 (QSiLU(x) = x/2 + a|x|^3 / (2 (2 + a x^2)); SiLU''(0) = 1/2)",
                "minus_inf": float(qsilu.qsilu_ref(-np.inf)), "note": "min of x/(2 + a x^2) on x < 0 is at x = -sqrt(2/a), value -1/(2 sqrt(2a))"}
# float32 variant (= C qsilu_f / JS qsiluF32, tests/out/q_parity.json)
xf = (np.arange(-600000, 600001) * 1e-4).astype(np.float32)
with np.errstate(all="ignore"):
    yf = qsilu.qsilu_ref_f32(xf).astype(np.float64); yd = qsilu.qsilu_ref(xf.astype(np.float64))
out["float32_variant"] = {"grid": "x = float32(i * 1e-4), |x| <= 60", "max_abs_diff_vs_double_qsilu": float(np.abs(yf - yd).max()),
                          "max_abs_diff_vs_double_qsilu_where_|x|<=8": float(np.abs(yf - yd)[np.abs(xf) <= 8].max()),
                          "max_ulp_diff_vs_double_where_|y|>=1e-3": float((np.abs(yf - yd) / np.spacing(np.abs(yd).astype(np.float32)).astype(np.float64))[np.abs(yd) >= 1e-3].max()),
                          "max_abs_err_vs_silu": float(np.abs(yf - silu(xf.astype(np.float64))).max())}
out["passed"] = bool(out["value"]["rel_diff_vs_fit02"] < 1e-6 and out["deriv"]["rel_diff_vs_fit02"] < 1e-6 and out["deriv_at_0"]["+0"] == 0.5
                     and out["deriv_at_0"]["-0"] == 0.5 and out["value_at_0"] == {"+0": "0.0", "-0": "-0.0"}
                     and out["value"]["tail_max_|x|>60"] < LV and out["deriv"]["tail_max_|x|>60"] < LD and out["a_local_optimality"]["all_larger"]
                     and abs(out["shape"]["min_value_x<0"] - EB["min_value_x<0"]) < 1e-9
                     and out["float64_eval_vs_exact_rational"]["max_ulp_value_where_|y|>=1e-3"] < 8)
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "q_accuracy.json"), out)
print(json.dumps(out, indent=1))
sys.exit(0 if out["passed"] else 1)
