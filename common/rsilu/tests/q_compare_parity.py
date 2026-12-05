"""QSiLU: compare C outputs (several builds) with JS outputs, the numpy references and the PyTorch paths (float64 eager / naive,
float32 eager / naive on CPU, and the float32 storage-point emulation qsilu_f32_exact / qswiglu_f32_exact), bit for bit; run the
negative controls; write tests/out/q_parity.json.
usage: q_compare_parity.py <q_inputs.bin> <q_js.bin> <variant>=<qc_variant.json> ...   (the JSONs from q_compare_variant.py)
Exit status: 0 only if passed, 1 otherwise."""
import json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)
import qsilu  # noqa: E402

from q_compare_variant import JS_KINDS, cmp, load  # noqa: E402  (same directory)

raw = open(sys.argv[1], "rb").read()
n = struct.unpack("<q", raw[:8])[0]
x = np.frombuffer(raw, "<f8", n, 8)
bb = np.frombuffer(raw, "<f8", n, 8 + 8 * n)
js = load(sys.argv[2], JS_KINDS, n)
res = {"n_inputs": int(n), "nan_rule": "non-NaN outputs bit for bit (incl. the sign of zero); NaN compared as a class",
       "js_internal": {}, "c_vs_js": {}, "numpy_ref_vs_js": {}, "torch_vs_js": {}}
res["js_internal"]["d_array_vs_d"] = cmp(js["d_array"], js["d"])
res["js_internal"]["f_array_vs_f"] = cmp(js["f_array"], js["f"])
res["js_internal"]["f_array_default_vs_f"] = cmp(js["f_array_default"], js["f"])
for spec in sys.argv[3:]:
    name, path = spec.split("=", 1)
    res["c_vs_js"][name] = json.load(open(path))     # written by q_compare_variant.py (that build's outputs vs JS, per kind)
f = np.float32
with np.errstate(all="ignore"):
    res["numpy_ref_vs_js"]["value"] = cmp(qsilu.qsilu_ref(x), js["d"])
    res["numpy_ref_vs_js"]["deriv"] = cmp(qsilu.qsilu_ref_deriv(x), js["deriv"])
    res["numpy_ref_vs_js"]["store_f"] = cmp(qsilu.qsilu_ref(x).astype(f), js["store_f"])
    res["numpy_ref_vs_js"]["gate_d"] = cmp((qsilu.qsilu_ref(x) * bb).astype(f), js["gate_d"])
    xf, bf = x.astype(f), bb.astype(f)
    yf = qsilu.qsilu_ref_f32(xf)
    res["numpy_ref_vs_js"]["f32_value"] = cmp(yf, js["f"])
    res["numpy_ref_vs_js"]["f32_gate"] = cmp((yf * bf).astype(f), js["gate_f"])

# PyTorch on CPU (no MPS here): float64 eager / naive forward and the eager backward; float32 eager / naive forward and the float32
# gate (all ops in float32); the float32 storage-point emulation on float64 tensors.
import torch  # noqa: E402
torch.set_num_threads(int(os.environ.get("Q_TORCH_THREADS", "2")))
tx, tb = torch.from_numpy(x.copy()), torch.from_numpy(bb.copy())
with torch.no_grad():
    for be in ("eager", "naive"):
        res["torch_vs_js"][f"f64_{be}_value"] = cmp(qsilu.qsilu(tx, be).numpy(), js["d"])
        res["torch_vs_js"][f"f32_{be}_value"] = cmp(qsilu.qsilu(tx.float(), be).numpy(), js["f"])
        res["torch_vs_js"][f"f32_{be}_gate"] = cmp(qsilu.qswiglu(tx.float(), tb.float(), be).numpy(), js["gate_f"])
    res["torch_vs_js"]["f32_exact_value (float64 tensor in)"] = cmp(qsilu.qsilu_f32_exact(tx).float().numpy(), js["f"])
    res["torch_vs_js"]["f32_exact_gate (float64 tensors in)"] = cmp(qsilu.qswiglu_f32_exact(tx, tb).float().numpy(), js["gate_f"])
    res["torch_vs_js"]["f32_exact_gate_u (u = [a | b])"] = cmp(
        qsilu.qswiglu_f32_exact(torch.stack([tx, tb], -1).reshape(-1, 2)).float().reshape(-1).numpy(), js["gate_f"])
fin = torch.isfinite(tx)
xg = tx[fin].clone().requires_grad_()
qsilu.qsilu(xg, "eager").sum().backward()
jd = js["deriv"][fin.numpy()]
res["torch_vs_js"]["f64_eager_backward_vs_deriv (finite x)"] = cmp(xg.grad.numpy(), np.ascontiguousarray(jd))

# negative controls: plausible wrong implementations must be caught by this comparison (each must give mismatches > 0)
def mut_value(order="aT_T", a=qsilu.A, guard=True, fmax=False):
    with np.errstate(all="ignore"):
        t = np.abs(x)
        if guard:
            t = np.where(t > 1e6, 1e6, t)
        D = (a * t) * t if order == "aT_T" else a * (t * t)
        D = D + 2.0
        return (np.fmax(x, 0.0) if fmax else np.where(x < 0, 0.0, x)) + (-t) / D


def mut_deriv():
    t = np.minimum(np.abs(x), 1e6)
    u = (qsilu.A * t) * t
    D = u + 2.0
    Rp = -(((2.0 - u) / D) / D)
    return np.where(x > 0, 1.0 + Rp, -Rp)


with np.errstate(all="ignore"):
    neg = {
        "order a*(t*t) instead of (a*t)*t": cmp(mut_value(order="a_TT"), js["d"])["mismatches"],
        "a off by one ulp": cmp(mut_value(a=np.nextafter(qsilu.A, 2.0)), js["d"])["mismatches"],
        "no 1e6 guard": cmp(mut_value(guard=False), js["d"])["mismatches"],
        "float32 variant = double QSiLU rounded once": cmp(qsilu.qsilu_ref(xf.astype(np.float64)).astype(f), js["f"])["mismatches"],
        "float32 variant with the double a": cmp(np.where(xf < 0, f(0), xf) + (-np.minimum(np.abs(xf), f(1e6))) /
                                                 ((np.float64(qsilu.A) * np.minimum(np.abs(xf), f(1e6)).astype(np.float64)).astype(f)
                                                  * np.minimum(np.abs(xf), f(1e6)) + f(2)), js["f"])["mismatches"],
        "float32 gate without rounding b to float32 first": cmp((qsilu.qsilu_ref_f32(xf).astype(np.float64) * bb).astype(f), js["gate_f"])["mismatches"],
        "double gate with the float32 QSiLU": cmp((qsilu.qsilu_ref_f32(xf).astype(np.float64) * bb).astype(f), js["gate_d"])["mismatches"],
        "fmax(x, 0) instead of the select (-0 -> +0)": cmp(mut_value(fmax=True), js["d"])["mismatches"],
        "derivative as ((2 - u) / D) / D (two divisions)": cmp(mut_deriv(), js["deriv"])["mismatches"],
    }
res["negative_controls_mismatches"] = neg
res["negative_controls_all_detected"] = all(v > 0 for v in neg.values())

# special values (JS)
sp = {}
for v in (0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e6, -1e6, 1e300, -1e300, 3.4028235677973366e38, -3.4028235677973366e38):
    i = np.flatnonzero((x == v) & (np.signbit(x) == np.signbit(v))) if v == v else np.flatnonzero(np.isnan(x))
    i = int(i[0])
    sp[repr(v)] = {"qsilu": repr(float(js["d"][i])), "qsiluF32": repr(float(js["f"][i])), "deriv": repr(float(js["deriv"][i]))}
res["special_values_js"] = sp
allc = sum(r["mismatches"] for name, v in res["c_vs_js"].items() if "EXPECTED_FAIL" not in name for r in v.values())
res["expected_fail_note"] = ("variants named *_EXPECTED_FAIL demonstrate why the asm barriers exist (clang -ffp-contract=fast without "
                             "them fuses (a*t)*t + 2 into an fma); not counted")
allr = (sum(r["mismatches"] for r in res["numpy_ref_vs_js"].values()) + sum(r["mismatches"] for r in res["js_internal"].values())
        + sum(r["mismatches"] for r in res["torch_vs_js"].values()))
res["total_mismatches_c_vs_js"] = allc
res["total_mismatches_ref_torch_and_js_internal"] = allr
ef = {name: {k: r["mismatches"] for k, r in v.items()} for name, v in res["c_vs_js"].items() if "EXPECTED_FAIL" in name}
res["expected_fail_mismatches_per_kind"] = ef
# Every output kind except "deriv" must show the fusion. The derivative has no fusable product: its only mul+add pairs share the
# product u = (a t) t (D = u + 2 and 2 - u), and clang does not contract a product with two uses, so even the barrier-free
# -ffp-contract=fast build computes it canonically (its count is reported, not required). The barriers stay for other compilers.
res["expected_fail_exempt_kinds"] = {"deriv": "u = (a t) t is used twice (u + 2, 2 - u): clang does not contract it, nothing to detect"}
res["expected_fail_every_kind_detects"] = (all(m > 0 for v in ef.values() for k, m in v.items() if k not in res["expected_fail_exempt_kinds"])
                                           if ef else None)
bc = json.load(open(os.path.join(HERE, "out", "q_build-checks.json")))
fused = {k: v["fused_fp_instructions"] for k, v in bc.items() if isinstance(v, dict) and "EXPECTED_FAIL" not in k}
res["build_checks_ok"] = all(v == 0 for v in fused.values()) and bc.get("fast_math_rejected") is True and bc.get("finite_math_only_rejected") is True
res["passed"] = (allc == 0 and allr == 0 and res["build_checks_ok"] and res["expected_fail_every_kind_detects"] is True
                 and res["negative_controls_all_detected"] and len(res["c_vs_js"]) >= 2)
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "q_parity.json"), res)
print(json.dumps({"passed": res["passed"], "c_vs_js_mismatches": allc, "ref_torch_js_mismatches": allr, "build_checks_ok": res["build_checks_ok"],
                  "expected_fail_every_kind_detects": res["expected_fail_every_kind_detects"],
                  "negative_controls": neg, "variants": list(res["c_vs_js"])}))
for name, v in res["c_vs_js"].items():
    bad = {k: r["mismatches"] for k, r in v.items() if r["mismatches"]}
    if bad: print(name, bad)
for k, r in list(res["numpy_ref_vs_js"].items()) + list(res["torch_vs_js"].items()):
    if r["mismatches"]: print("MISMATCH", k, r["mismatches"], r["examples"])
sys.exit(0 if res["passed"] else 1)
