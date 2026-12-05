"""Write ../qsilu.json (the QSiLU constant a and its record) from the fit record fit02.json (key "x/(2+a x²)：C¹ 和范数最优").
Run: python3 -B tools/make_qcoeffs.py [path/to/fit02.json]   (default: ../provenance/fit02.json, a copy of the Wizard project's
runs/swiglu-approx/fit02/fit02.json made 2026-11-04; the same file the RT02 training read, runs/v5-tfm-full/ratglu02/lib/rq_gate.py)"""
import json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "provenance", "fit02.json")
KEY = "x/(2+a x²)：C¹ 和范数最优"
J = json.load(open(SRC, encoding="utf-8"))[KEY]

A_REPR = "1.7064976694215805"
A_HEX = "0x1.b4dd0800ddac2p+0"           # the value hard-coded in the RT02 training (rq_gate.TASK_02_A_HEX)
a = float(A_REPR)
assert J["a"] == a and repr(J["a"]) == A_REPR and a.hex() == A_HEX, "fit02.json changed"
assert J["b"] == 0.0, "fit02.json: the record must have no linear term in D"
af = float(np.float32(a))
hexd = lambda x: struct.pack(">d", x).hex()
hexf = lambda x: struct.pack(">f", x).hex()

out = {
    "name": "QSiLU",
    "definition": "QSiLU(x) = max(x, 0) + R(|x|),  R(t) = -t / (2 + a t^2);  equivalently x / (2 + a x^2) for x < 0 and x - x / (2 + a x^2) "
                  "for x >= 0, i.e. x * (1/2 + a x|x| / (2 (2 + a x^2)))",
    "family": "rational SiLU family of this library: R(t) = -t N(t) / D(t) with N = 1 (degree 0) and D = 2 + 0 t + a t^2 (degree 2): the '0/2' form "
              "(RSiLU is the '2/5' form, coeffs.json)",
    "properties": "R(0) = 0, R'(0) = -1/2: QSiLU is C^1 on R with QSiLU(0) = 0, QSiLU'(0) = 1/2 (like SiLU); QSiLU''(0) = 0 (SiLU: 1/2); "
                  "D >= 2 > 0 for all t; the tail decays like -1/(a |x|) for x -> -inf (SiLU decays exponentially)",
    "a_repr": A_REPR,
    "a": a,
    "a_hex": hexd(a),
    "a_hexfloat": A_HEX,
    "a_f32": af,
    "a_f32_repr": repr(af),
    "a_f32_hex": hexf(af),
    "a_f32_hexfloat": af.hex(),
    "n": [1.0],
    "d": [2.0, 0.0, a],
    "guard_tmax": 1e6,
    "error_bounds": {
        "max_abs_value_err_vs_silu": J["e"],
        "value_err_at_abs_x": J["e_at"],
        "max_abs_deriv_err_vs_silu": J["de"],
        "deriv_err_at_abs_x": J["de_at"],
        "c1_norm_sum": J["c1"],
        "min_value_x<0": J["dip"],
        "min_at_x": J["dip_at"],
        "value_at_-3_-6_-20": [J["f_m3"], J["f_m6"], J["f_m20"]],
        "note": "from fit02.json (numpy grid of t in [0, 4000], step 5e-5 on [0, 40]); re-measured in tests/out/q_accuracy.json",
    },
    "canonical_op_order_double": [
        "t = |x|; if (t > 1e6) t = 1e6",
        "D = a*t; D = D*t; D = D + 2          (a*t first, then *t; separate mul and add, never fma)",
        "R = (-t) / D                         (one IEEE division; the numerator -t is exact)",
        "y = (x < 0 ? 0 : x) + R              (not fmax: keeps QSiLU(-0) = -0)",
    ],
    "canonical_op_order_float32": "x' = f32(x), a' = f32(a); the same ops, every op in float32; in JS: Math.fround after every op",
    "canonical_deriv_order_double": [
        "t as above; u = a*t; u = u*t          (the same product as in D)",
        "D = u + 2; q = D*D; Rp = -((2 - u) / q)      (R'(t) = -(2 - a t^2) / D^2; one division)",
        "y' = x > 0 ? 1 + Rp : -Rp            (gives 1/2 at x = 0)",
    ],
    "training_equivalence": "the RT02 training code (Wizard runs/v5-tfm-full/ratglu02/lib/rq_gate.py) computes D = t*a + 0.0; D = D*t + 2 and "
                            "R = (-t) / D with t = where(x < 0, -x, x) + 0.0 clamped at 1e6: t*a = a*t, and + 0.0 is exact because t*a >= +0 "
                            "(NaN stays NaN), so it is the canonical double / float32 order above bit for bit",
    "provenance": {
        "source": "provenance/fit02.json, key \"x/(2+a x²)：C¹ 和范数最优\" (copy of Wizard runs/swiglu-approx/fit02/fit02.json; fit: provenance/fit02.py; "
                  "plot: provenance/fit02.png)",
        "date": "2026-11-04",
        "objective": "C^1 norm ||QSiLU - SiLU||_inf + ||QSiLU' - SiLU'||_inf over the single parameter a (D = 2 + a t^2, N = 1); "
                     "coarse scan of a in [0.005, 20] (8000 values, coarse t grid), then 80 golden-section steps on the fine t grid",
        "local_check": "Wizard runs/v5-tfm-full/ratglu02/tests/test_gate.out: the C^1 norm at a +- 1e-3 and a +- 1e-4 is larger than at a; "
                       "re-checked in tests/out/q_accuracy.json",
    },
}
json.dump(out, open(os.path.join(ROOT, "qsilu.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ("a_repr", "a_hex", "a_f32_repr", "a_f32_hex")}, indent=1))
