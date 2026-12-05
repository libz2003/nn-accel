"""Write ../coeffs.json from the fit record c1fit.json (key "sum").
Run: python3 -B tools/make_coeffs.py [path/to/c1fit.json]   (default: ../provenance/c1fit.json, a copy of the Wizard
project's runs/swiglu-approx/c1fit/c1fit.json made 2026-11-03)"""
import json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "provenance", "c1fit.json")
J = json.load(open(SRC))["sum"]

N_REPR = ["1.0", "-0.16012941218618046", "0.006209027452172914"]
D_REPR = ["2.0", "0.6900671524446602", "0.31241229911831614", "0.14417665035299349", "-0.009610808819943344", "0.008789452745718808"]
assert J["n_repr"] == N_REPR and J["d_repr"] == D_REPR, "c1fit.json changed"
n = [float(s) for s in N_REPR]
d = [float(s) for s in D_REPR]
assert [repr(x) for x in n] == N_REPR and [repr(x) for x in d] == D_REPR
assert n == J["n"] and d == J["d"]

f32 = lambda x: float(np.float32(x))
hexd = lambda x: struct.pack(">d", x).hex()
hexf = lambda x: struct.pack(">f", x).hex()
# derivative coefficients (computed in double, as the C/JS code computes them): N' = dn0 + dn1 t, D' = dd0 + dd1 t + ... + dd4 t^4
dn = [n[1], 2.0 * n[2]]
dd = [d[1], 2.0 * d[2], 3.0 * d[3], 4.0 * d[4], 5.0 * d[5]]

out = {
    "name": "RSiLU",
    "definition": "RSiLU(x) = max(x, 0) + R(|x|),  R(t) = -t * N(t) / D(t),  N(t) = 1 + n1 t + n2 t^2,  D(t) = 2 + d1 t + ... + d5 t^5",
    "properties": "R(0) = 0, R'(0) = -1/2: RSiLU is C^1 on R with RSiLU(0) = 0, RSiLU'(0) = 1/2 (like SiLU); D has no real root t >= 0",
    "n_repr": N_REPR,
    "d_repr": D_REPR,
    "n": n,
    "d": d,
    "n_hex": [hexd(x) for x in n],
    "d_hex": [hexd(x) for x in d],
    "n_f32": [f32(x) for x in n],
    "d_f32": [f32(x) for x in d],
    "n_f32_repr": [repr(f32(x)) for x in n],
    "d_f32_repr": [repr(f32(x)) for x in d],
    "n_f32_hex": [hexf(f32(x)) for x in n],
    "d_f32_hex": [hexf(f32(x)) for x in d],
    "deriv_coeffs": {
        "note": "N'(t) = dn[0] + dn[1] t, D'(t) = dd[0] + ... + dd[4] t^4; each = k * coefficient, rounded once in double",
        "dn_repr": [repr(x) for x in dn],
        "dd_repr": [repr(x) for x in dd],
    },
    "guard_tmax": 1e6,
    "error_bounds": {
        "max_abs_value_err_vs_silu": J["levels"][0],
        "max_abs_deriv_err_vs_silu": J["levels"][1],
        "c1_norm_sum": J["sum"],
        "active_t": J["active_t"],
        "active_channel": J["active_channel"],
        "kkt_residual": J["kkt_residual"],
        "multipliers_all_positive": J["multipliers_all_positive"],
        "note": "minimizes ||e||_inf + ||e'||_inf over rationals of this form (first-order/KKT optimal); levels from c1fit.json (mpmath/Newton), re-measured in tests/out/accuracy.json",
    },
    "canonical_op_order_double": [
        "t = |x|; if (t > 1e6) t = 1e6",
        "N = n2; N = N*t + n1; N = N*t + 1      (separate mul and add, never fma)",
        "D = d5; D = D*t + d4; D = D*t + d3; D = D*t + d2; D = D*t + d1; D = D*t + 2",
        "R = (-t * N) / D                        (one IEEE division)",
        "y = (x < 0 ? 0 : x) + R                 (not fmax: keeps RSiLU(-0) = -0)",
    ],
    "canonical_op_order_float32": "same ops, every op in float32 (coefficients rounded to float32); in JS: Math.fround after every op",
    "canonical_deriv_order_double": [
        "t, N, D as above; Np = dn1*t + dn0; Dp = dd4; Dp = Dp*t + dd3; ...; Dp = Dp*t + dd0",
        "q = N / D; Rp = -q - t * (Np - q * Dp) / D",
        "y' = x > 0 ? 1 + Rp : -Rp   (gives 1/2 at x = 0)",
    ],
    "provenance": {
        "source": "provenance/c1fit.json, key \"sum\" (copy of Wizard runs/swiglu-approx/c1fit/c1fit.json; fit: provenance/c1fit_sum.py on provenance/c1fit.py; plots: provenance/c1fit-plots.png)",
        "date": "2026-11-03",
        "objective": "standard C^1 norm ||RSiLU - SiLU||_inf + ||RSiLU' - SiLU'||_inf, constraints f(0) = 0, f'(0) = 1/2 built in",
    },
}
json.dump(out, open(os.path.join(ROOT, "coeffs.json"), "w"), indent=1)
print(json.dumps({"n_f32_repr": out["n_f32_repr"], "d_f32_repr": out["d_f32_repr"], "dn": out["deriv_coeffs"]["dn_repr"], "dd": out["deriv_coeffs"]["dd_repr"]}, indent=1))
