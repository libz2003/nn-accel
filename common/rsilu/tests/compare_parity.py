"""Compare C outputs (several builds) with JS outputs and the numpy reference; write tests/out/parity.json.
usage: compare_parity.py <inputs.bin> <js.bin> <variant>=<c.bin> ...
Exit status: 0 only if passed, 1 otherwise."""
import json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import rsilu  # noqa: E402

C_KINDS = [("d_scalar", 8), ("d2_lane0", 8), ("d2_lane1", 8), ("d_array", 8), ("d_store_f", 4), ("deriv", 8), ("f_scalar", 4),
           ("f4_lane0", 4), ("f4_lane1", 4), ("f4_lane2", 4), ("f4_lane3", 4), ("f_array", 4), ("gate_d", 4), ("gate_f", 4), ("gate_ff", 4),
           ("f_array_inplace", 4), ("d_array_inplace", 8)]
JS_KINDS = [("d", 8), ("d_array", 8), ("store_f", 4), ("deriv", 8), ("f", 4), ("f_array", 4), ("gate_d", 4), ("gate_f", 4), ("f_array_default", 4)]
C_TO_JS = {"d_scalar": "d", "d2_lane0": "d", "d2_lane1": "d", "d_array": "d", "d_array_inplace": "d", "d_store_f": "store_f",
           "deriv": "deriv", "f_scalar": "f", "f4_lane0": "f", "f4_lane1": "f", "f4_lane2": "f", "f4_lane3": "f", "f_array": "f",
           "f_array_inplace": "f", "gate_d": "gate_d", "gate_f": "gate_f", "gate_ff": "gate_f"}


def load(path, kinds, n):
    raw = open(path, "rb").read()
    out, off = {}, 0
    for k, sz in kinds:
        dt = "<f8" if sz == 8 else "<f4"
        out[k] = np.frombuffer(raw, dtype=dt, count=n, offset=off)
        off += sz * n
    assert off == len(raw), (path, off, len(raw))
    return out


def cmp(a, b):
    na, nb = np.isnan(a), np.isnan(b)
    ib = a.view(np.uint64 if a.itemsize == 8 else np.uint32)
    jb = b.view(np.uint64 if b.itemsize == 8 else np.uint32)
    bad = (na != nb) | (~na & (ib != jb))
    idx = np.flatnonzero(bad)[:5]
    return {"n": int(a.size), "non_nan": int((~na).sum()), "nan_both": int((na & nb).sum()), "mismatches": int(bad.sum()),
            "examples": [[int(i), float(a[i]), float(b[i])] for i in idx]}


raw = open(sys.argv[1], "rb").read()
n = struct.unpack("<q", raw[:8])[0]
x = np.frombuffer(raw, "<f8", n, 8)
js = load(sys.argv[2], JS_KINDS, n)
res = {"n_inputs": int(n), "nan_rule": "non-NaN outputs bit for bit (incl. the sign of zero); NaN compared as a class", "js_internal": {}, "c_vs_js": {}, "numpy_ref_vs_js": {}}
for k in ("d_array",):
    res["js_internal"]["d_array_vs_d"] = cmp(js["d_array"], js["d"])
res["js_internal"]["f_array_vs_f"] = cmp(js["f_array"], js["f"])
res["js_internal"]["f_array_default_vs_f"] = cmp(js["f_array_default"], js["f"])
for spec in sys.argv[3:]:
    name, path = spec.split("=", 1)
    c = load(path, C_KINDS, n)
    res["c_vs_js"][name] = {k: cmp(c[k], js[C_TO_JS[k]]) for k, _ in C_KINDS}
res["numpy_ref_vs_js"]["value"] = cmp(rsilu.rsilu_ref(x), js["d"])
res["numpy_ref_vs_js"]["deriv"] = cmp(rsilu.rsilu_ref_deriv(x), js["deriv"])
# float32 numpy reference (float32 ufuncs, float32 coefficients) vs JS rsiluF32
with np.errstate(all="ignore"):
    yf = rsilu.rsilu_ref_f32(x.astype(np.float32))
res["numpy_ref_vs_js"]["f32_value"] = cmp(yf, js["f"])
# special values (JS)
sp = {}
for v in (0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e6, -1e6, 1e300, -1e300):
    i = np.flatnonzero((x == v) & (np.signbit(x) == np.signbit(v))) if v == v else np.flatnonzero(np.isnan(x))
    i = int(i[0])
    sp[repr(v)] = {"rsilu": repr(float(js["d"][i])), "rsiluF32": repr(float(js["f"][i])), "deriv": repr(float(js["deriv"][i]))}
res["special_values_js"] = sp
allc = sum(r["mismatches"] for name, v in res["c_vs_js"].items() if "EXPECTED_FAIL" not in name for r in v.values())
res["expected_fail_note"] = ("variants named *_EXPECTED_FAIL demonstrate why the header's asm barriers exist (clang "
                             "-ffp-contract=fast without them fuses mul+add despite #pragma clang fp contract(off)); not counted")
allr = sum(r["mismatches"] for r in res["numpy_ref_vs_js"].values()) + sum(r["mismatches"] for r in res["js_internal"].values())
res["total_mismatches_c_vs_js"] = allc
res["total_mismatches_ref_and_js_internal"] = allr
# the demo build must be caught by every output kind (shows each kind is a working detector of fused mul+add)
ef = {name: {k: r["mismatches"] for k, r in v.items()} for name, v in res["c_vs_js"].items() if "EXPECTED_FAIL" in name}
res["expected_fail_mismatches_per_kind"] = ef
res["expected_fail_every_kind_detects"] = all(m > 0 for v in ef.values() for m in v.values()) if ef else None
# build checks (written by run_parity.sh before this script): 0 fused instructions, fast-math / finite-math rejected
bc = json.load(open(os.path.join(HERE, "out", "build-checks.json")))
fused = {k: v["fused_fp_instructions"] for k, v in bc.items() if isinstance(v, dict) and "EXPECTED_FAIL" not in k}
res["build_checks_ok"] = all(v == 0 for v in fused.values()) and bc.get("fast_math_rejected") is True and bc.get("finite_math_only_rejected") is True
res["passed"] = allc == 0 and allr == 0 and res["build_checks_ok"] and res["expected_fail_every_kind_detects"] is not False
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "parity.json"), res)
print(json.dumps({"passed": res["passed"], "c_vs_js_mismatches": allc, "ref_js_mismatches": allr, "build_checks_ok": res["build_checks_ok"],
                  "expected_fail_every_kind_detects": res["expected_fail_every_kind_detects"], "variants": list(res["c_vs_js"])}))
for name, v in res["c_vs_js"].items():
    bad = {k: r["mismatches"] for k, r in v.items() if r["mismatches"]}
    if bad: print(name, bad)
sys.exit(0 if res["passed"] else 1)
