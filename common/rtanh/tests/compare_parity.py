"""RTanh: compare the C outputs (every build of run_parity.sh) with the JS outputs (rtanh.js and rtanh.mjs), the numpy reference and the
PyTorch float64 function, bit for bit; check the negative controls (C builds without barriers under -ffp-contract=fast, C header
mutants, numpy mutants); write tests/out/parity.json.
usage: compare_parity.py <inputs.bin> <js.bin> <variant>=<cmp_variant.json> ...   (the JSONs from compare_variant.py)
Comparison rule (all comparisons): non-NaN outputs bit for bit, the sign of zero included; NaN compared as a class."""
import json, math, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)
import rtanh  # noqa: E402

from compare_variant import JS_KINDS, cmp, load  # noqa: E402  (same directory)

n = struct.unpack("<q", open(sys.argv[1], "rb").read(8))[0]
x = np.array(np.memmap(sys.argv[1], dtype="<f8", mode="r", offset=8, shape=(n,)))
js = load(sys.argv[2], JS_KINDS, n)
info = json.load(open(os.path.join(HERE, "build", "inputs.json")))
res = {"n_inputs": int(n), "inputs": info, "nan_rule": "non-NaN outputs bit for bit (incl. the sign of zero); NaN compared as a class",
       "js_internal": {}, "c_vs_js": {}, "info_builds_vs_js": {}, "expected_fail_vs_js": {}, "c_mutants_vs_js": {},
       "numpy_ref_vs_js": {}, "torch_vs_js": {}}
f32 = np.float32
d = np.asarray(js["d"])
res["js_internal"]["d_array_vs_d"] = cmp(js["d_array"], d)
res["js_internal"]["store_f_vs_fround_d"] = cmp(js["store_f"], d.astype(f32))
res["js_internal"]["d_array_default_vs_d"] = cmp(js["d_array_default"], d)
res["js_internal"]["store_f_default_vs_store_f"] = cmp(js["store_f_default"], js["store_f"])
res["js_internal"]["mjs_d_vs_d"] = cmp(js["d_mjs"], d)
res["js_internal"]["mjs_store_f_vs_store_f"] = cmp(js["store_f_mjs"], js["store_f"])
for spec in sys.argv[3:]:
    name, path = spec.split("=", 1)
    r = json.load(open(path))
    key = ("expected_fail_vs_js" if name.startswith("EXPECTED_FAIL") else "c_mutants_vs_js" if name.startswith("MUT_")
           else "info_builds_vs_js" if name.startswith("INFO_") else "c_vs_js")
    res[key][name] = r if key in ("c_vs_js", "expected_fail_vs_js") else {k: v["mismatches"] for k, v in r.items()}

with np.errstate(all="ignore"):
    res["numpy_ref_vs_js"]["value"] = cmp(rtanh.rtanh_ref(x), d)
    res["numpy_ref_vs_js"]["store_f"] = cmp(rtanh.rtanh_ref_store_f(x), js["store_f"])

# PyTorch float64 on CPU (eager): the forward without and with autograd recording (the graph's forward must be the same function)
import torch  # noqa: E402
torch.set_num_threads(int(os.environ.get("RTANH_TORCH_THREADS", "2")))
tx = torch.from_numpy(x.copy())
with torch.no_grad():
    ty = rtanh.rtanh_torch(tx).numpy()
res["torch_vs_js"]["f64_value"] = cmp(ty, d)
res["torch_vs_js"]["f64_value_store_f"] = cmp(ty.astype(f32), js["store_f"])
sl = slice(0, 2_000_000)
xg = tx[sl].clone().requires_grad_()
yg = rtanh.rtanh_torch(xg)
res["torch_vs_js"]["f64_value_with_grad (first 2M inputs)"] = cmp(yg.detach().numpy(), np.ascontiguousarray(d[sl]))
del ty, xg, yg
# the backward on every input: x.grad = g * (1 - t*t) with t the forward result, bit for bit against the same ops in numpy (t = the JS
# output d); g is a deterministic upstream gradient in [-3, 3] (not all ones, so the final multiply is exercised)
xb = tx.clone().requires_grad_()
gb = np.linspace(-3.0, 3.0, n)
rtanh.rtanh_torch(xb).backward(torch.from_numpy(gb))
with np.errstate(all="ignore"):
    want_grad = gb * (1.0 - d * d)
res["torch_vs_js"]["f64_backward_eq_g*(1-t*t) (all inputs)"] = cmp(xb.grad.numpy(), want_grad)
res["torch_backward_negative_for_g>0"] = int(((xb.grad.numpy() < 0) & (gb > 0)).sum())
del tx, xb, gb, want_grad


# ---------------------------------------------------------------- numpy negative controls (each must change some output)
def ev(p=rtanh.P, q=rtanh.Q, c=rtanh.C, order="horner", recip=False, clamp=True, divfirst=False):
    with np.errstate(all="ignore"):
        s = x * x
        if order == "horner":
            Pv = p[9] * s; Pv = Pv + p[8]
            for k in range(7, -1, -1):
                Pv = Pv * s; Pv = Pv + p[k]
        else:  # Estrin, every product rounded
            s2 = s * s; s4 = s2 * s2; s8 = s4 * s4
            e = [p[2 * i + 1] * s + p[2 * i] for i in range(5)]
            Pv = (e[0] + e[1] * s2) + (e[2] + e[3] * s2) * s4
            Pv = Pv + e[4] * s8
        Qv = q[10] * s; Qv = Qv + q[9]
        for k in range(8, -1, -1):
            Qv = Qv * s; Qv = Qv + q[k]
        if divfirst:
            y = x * (Pv / Qv)
        else:
            y = x * Pv
            y = y * (1.0 / Qv) if recip else y / Qv
        if clamp:
            y = np.where(y > 1.0, 1.0, y); y = np.where(y < -1.0, -1.0, y)
        return np.where(np.abs(x) > c, np.where(x < 0, -1.0, 1.0), y)


assert cmp(ev(), d)["mismatches"] == 0, "compare_parity: the numpy mutant evaluator itself differs from JS"
neg = {}
for nm, k in [(f"p{k}", k) for k in range(10)]:
    for dirn, to in (("+1ulp", math.inf), ("-1ulp", -math.inf)):
        p = list(rtanh.P); p[k] = math.nextafter(p[k], to)
        neg[f"{nm} {dirn}"] = cmp(ev(p=p), d)["mismatches"]
for nm, k in [(f"q{k}", k) for k in range(11)]:
    for dirn, to in (("+1ulp", math.inf), ("-1ulp", -math.inf)):
        q = list(rtanh.Q); q[k] = math.nextafter(q[k], to)
        neg[f"{nm} {dirn}"] = cmp(ev(q=q), d)["mismatches"]
neg["Estrin instead of Horner for P"] = cmp(ev(order="estrin"), d)["mismatches"]
neg["x * (P / Q) instead of (x * P) / Q"] = cmp(ev(divfirst=True), d)["mismatches"]
neg["y * (1 / Q) instead of y / Q"] = cmp(ev(recip=True), d)["mismatches"]
neg["clamp to [-1, 1] removed"] = cmp(ev(clamp=False), d)["mismatches"]
equiv = {"threshold c +1ulp": cmp(ev(c=math.nextafter(rtanh.C, math.inf)), d)["mismatches"],
         "threshold c -1ulp": cmp(ev(c=math.nextafter(rtanh.C, -math.inf)), d)["mismatches"]}
res["numpy_negative_controls_mismatches"] = neg
res["numpy_negative_controls_all_detected"] = all(v > 0 for v in neg.values())
res["threshold_mutants_numpy_mismatches"] = equiv
res["threshold_note"] = ("moving c by one ulp can change only the outputs at x = +-c (c - 1 ulp: there the threshold then gives +-1) and at "
                         "x = +-nextafter(c, inf) (c + 1 ulp: there the formula is then used); at both points the formula x P/Q is "
                         "1 + 2^-52, which the clamp makes 1, so the output is +-1 either way ('values_at_c'): the mutants are "
                         "output-equivalent and are caught by check_literals.py / make_rtanh.py --check instead")
cc = np.array([math.nextafter(rtanh.C, 0.0), rtanh.C, math.nextafter(rtanh.C, math.inf)])
xs_save = x
x = cc
with np.errstate(all="ignore"):
    raw_c = ev(clamp=False, c=math.inf)
x = xs_save
res["values_at_c"] = {cv.hex(): {"rtanh": float(rtanh.rtanh_ref(cv)).hex(), "x_P_over_Q_unclamped": float(rv).hex()}
                      for cv, rv in zip(cc.tolist(), raw_c.tolist())}
w = np.flatnonzero((np.abs(x) >= 19.0) & (np.abs(x) <= 19.125))
res["values_near_c"] = {"n_inputs_with_19<=|x|<=19.125": int(w.size), "n_outputs_not_+-1": int((np.abs(d[w]) != 1.0).sum()),
                        "note": "below c the output is not always +-1 (the rounded formula; proof/p3_sat.py counts the values near c)"}
# where the clamp acts: x P / Q > 1 before the clamp (the clamp mutant needs such inputs)
with np.errstate(all="ignore"):
    raw = ev(clamp=False)
res["clamp_active_inputs"] = int(((np.abs(raw) > 1.0) & (np.abs(x) <= rtanh.C)).sum())
lo_one = np.abs(x)[(np.abs(d) == 1.0) & (np.abs(x) <= rtanh.C)]
res["smallest_|x|_with_output_+-1_in_inputs"] = float(lo_one.min()) if lo_one.size else None

# C mutants: each must differ somewhere (threshold ones are output-equivalent, reported apart)
mut = res["c_mutants_vs_js"]
res["c_mutants_detected"] = {k: (sum(v.values()) > 0) for k, v in mut.items()}
res["c_mutants_required"] = [k for k in mut if "threshold" not in k]
res["c_mutants_all_required_detected"] = (all(res["c_mutants_detected"][k] for k in res["c_mutants_required"]) if mut else None)
res["c_mutants_threshold_mismatches"] = {k: sum(v.values()) for k, v in mut.items() if "threshold" in k}

# special values (JS d; the C builds equal it)
sp = {}
for v in (0.0, -0.0, float("inf"), float("-inf"), float("nan"), 5e-324, -5e-324, 1e-300, 19.0625, -19.0625, 1e300):
    i = np.flatnonzero((x == v) & (np.signbit(x) == np.signbit(v))) if v == v else np.flatnonzero(np.isnan(x))
    i = int(i[0])
    sp[repr(v)] = {"rtanh": float(d[i]).hex() if d[i] == d[i] else "nan", "store_f": repr(float(js["store_f"][i]))}
res["special_values_js"] = sp
res["specials_ok"] = (sp["0.0"]["rtanh"] == "0x0.0p+0" and sp["-0.0"]["rtanh"] == "-0x0.0p+0" and sp["inf"]["rtanh"] == "0x1.0000000000000p+0"
                      and sp["-inf"]["rtanh"] == "-0x1.0000000000000p+0" and sp["nan"]["rtanh"] == "nan"
                      and sp["5e-324"]["rtanh"] == (5e-324).hex() and sp["1e-300"]["rtanh"] == (1e-300).hex())
odd_i = np.flatnonzero(np.isfinite(x))
with np.errstate(all="ignore"):
    neg_ref = rtanh.rtanh_ref(-x[odd_i])
res["odd_bitwise_failures (numpy ref, rtanh(-x) vs -rtanh(x), finite x)"] = int((neg_ref.view(np.uint64) != (-d[odd_i]).view(np.uint64)).sum())
res["abs_gt_1"] = int((np.abs(d) > 1.0).sum())
res["nan_in_nan_out_mismatch"] = int((np.isnan(d) != np.isnan(x)).sum())

ef = {name: {k: r["mismatches"] for k, r in v.items()} for name, v in res["expected_fail_vs_js"].items()}
res["expected_fail_mismatches_per_kind"] = ef
res["expected_fail_every_kind_detects"] = all(m > 0 for v in ef.values() for m in v.values()) if ef else None
allc = sum(r["mismatches"] for v in res["c_vs_js"].values() for r in v.values())
allr = (sum(r["mismatches"] for r in res["numpy_ref_vs_js"].values()) + sum(r["mismatches"] for r in res["js_internal"].values())
        + sum(r["mismatches"] for r in res["torch_vs_js"].values()))
res["total_mismatches_c_vs_js"] = allc
res["total_mismatches_ref_torch_and_js_internal"] = allr
bc = json.load(open(os.path.join(HERE, "out", "build-checks.json")))
fused = {k: v["fused_fp_instructions"] for k, v in bc.items() if isinstance(v, dict) and "EXPECTED_FAIL" not in k}
res["fused_fp_instructions_per_build (EXPECTED_FAIL excluded)"] = fused
res["build_checks_ok"] = all(v == 0 for v in fused.values()) and bc.get("fast_math_rejected") is True and bc.get("finite_math_only_rejected") is True
res["passed"] = (allc == 0 and allr == 0 and res["build_checks_ok"] and res["expected_fail_every_kind_detects"] is True
                 and res["numpy_negative_controls_all_detected"] and res["c_mutants_all_required_detected"] in (True, None)
                 and res["specials_ok"] and res["abs_gt_1"] == 0 and res["nan_in_nan_out_mismatch"] == 0
                 and res["odd_bitwise_failures (numpy ref, rtanh(-x) vs -rtanh(x), finite x)"] == 0 and len(res["c_vs_js"]) >= 2
                 and res["torch_backward_negative_for_g>0"] == 0)
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "parity.json"), res)
print(json.dumps({"passed": res["passed"], "c_builds": len(res["c_vs_js"]), "c_vs_js_mismatches": allc, "ref_torch_js_mismatches": allr,
                  "build_checks_ok": res["build_checks_ok"], "expected_fail_every_kind_detects": res["expected_fail_every_kind_detects"],
                  "c_mutants_all_required_detected": res["c_mutants_all_required_detected"],
                  "c_mutants_threshold_mismatches": res["c_mutants_threshold_mismatches"],
                  "numpy_negative_controls_all_detected": res["numpy_negative_controls_all_detected"],
                  "numpy_negative_controls_min": min(neg.values()), "info_builds": {k: sum(v.values()) for k, v in res["info_builds_vs_js"].items()},
                  "clamp_active_inputs": res["clamp_active_inputs"], "specials_ok": res["specials_ok"]}))
for name, v in res["c_vs_js"].items():
    bad = {k: r["mismatches"] for k, r in v.items() if r["mismatches"]}
    if bad:
        print(name, bad)
for k, r in list(res["numpy_ref_vs_js"].items()) + list(res["torch_vs_js"].items()) + list(res["js_internal"].items()):
    if r["mismatches"]:
        print("MISMATCH", k, r["mismatches"], r["examples"])
sys.exit(0 if res["passed"] else 1)
