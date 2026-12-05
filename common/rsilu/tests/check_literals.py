"""Every coefficient literal in c/rsilu.h, js/rsilu.js and python/rsilu.py equals coeffs.json (exact double / float32 value).
Writes tests/out/literals.json.
Exit status: 0 only if passed, 1 otherwise."""
import json, os, re, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "python"))
import rsilu  # noqa: E402

C = json.load(open(os.path.join(ROOT, "coeffs.json")))
n, d = C["n"], C["d"]
want = {"N1": n[1], "N2": n[2], "D1": d[1], "D2": d[2], "D3": d[3], "D4": d[4], "D5": d[5],
        "DN1": 2.0 * n[2], "DD1": 2.0 * d[2], "DD2": 3.0 * d[3], "DD3": 4.0 * d[4], "DD4": 5.0 * d[5]}
assert [repr(v) for v in (want["DN1"], want["DD1"], want["DD2"], want["DD3"], want["DD4"])] == C["deriv_coeffs"]["dn_repr"][1:] + C["deriv_coeffs"]["dd_repr"][1:]
f32 = lambda v: float(np.float32(v))
res = {}
h = open(os.path.join(ROOT, "c", "rsilu.h")).read()
for k, v in want.items():
    m = re.search(r"#define RSILU_%s \(?([-0-9.e]+)\)?\n" % k, h)
    res[f"c_{k}"] = float(m.group(1)) == v
for k in ("N1", "N2", "D1", "D2", "D3", "D4", "D5"):
    m = re.search(r"#define RSILU_%sF \(?([-0-9.e]+)f\)?\n" % k, h)
    res[f"c_{k}F"] = f32(float(m.group(1))) == f32(want[k]) and float(m.group(1)) == f32(want[k])
res["c_TMAX"] = "#define RSILU_TMAX 1e6\n" in h and "#define RSILU_TMAXF 1e6f\n" in h
j = open(os.path.join(ROOT, "js", "rsilu.js")).read()
for k, v in want.items():
    m = re.search(r"\b%s = ([-0-9.e]+)[,;]" % k, j)
    res[f"js_{k}"] = m is not None and float(m.group(1)) == v
res["js_TMAX"] = "const TMAX = 1e6;" in j
for k, v in want.items():
    res[f"py_{k}"] = getattr(rsilu, k) == v
res["py_n_d"] = rsilu.N_COEF == n and rsilu.D_COEF == d and rsilu.TMAX == 1e6
res["py_error_bounds"] = rsilu.MAX_ABS_ERR == C["error_bounds"]["max_abs_value_err_vs_silu"] and rsilu.MAX_ABS_DERIV_ERR == C["error_bounds"]["max_abs_deriv_err_vs_silu"]
# Metal literals (float32) generated from the same doubles
for k in ("N1", "N2", "D1", "D2", "D3", "D4", "D5", "DN1", "DD1", "DD2", "DD3", "DD4"):
    m = re.search(r"\b%s = ([-0-9.e]+)f[,;]" % k, rsilu._METAL_SRC)
    res[f"metal_{k}"] = m is not None and float(m.group(1)) == f32(want[k])
res["coeffs_json_f32"] = C["n_f32"] == [f32(v) for v in n] and C["d_f32"] == [f32(v) for v in d]
res["passed"] = all(res.values())
PT.write_json(os.path.join(HERE, "out", "literals.json"), res)
print("literals:", "ALL MATCH" if res["passed"] else {k: v for k, v in res.items() if not v})
sys.exit(0 if res["passed"] else 1)
