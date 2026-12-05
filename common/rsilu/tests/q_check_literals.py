"""QSiLU: the constant a in qsilu.json equals its source record (provenance/fit02.json) and the value the RT02 training hard-coded, and
every literal of a in c/qsilu.h, js/qsilu.js (+ the generated qsilu.mjs), python/qsilu.py and its Metal source is that exact double /
its float32 rounding. Writes tests/out/q_literals.json.
The key training_source_rq_gate reads the RT02 training source in the Wizard project: only with WIZARD_ROOT set (then the file is
required); without it the key is a skip record and listed in "skippedParts".
Exit status: 0 only if passed, 1 otherwise."""
import json, os, re, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "python"))
import qsilu  # noqa: E402

C = json.load(open(os.path.join(ROOT, "qsilu.json"), encoding="utf-8"))
FIT = json.load(open(os.path.join(ROOT, "provenance", "fit02.json"), encoding="utf-8"))["x/(2+a x²)：C¹ 和范数最优"]
A_TRAINING_HEX = "0x1.b4dd0800ddac2p+0"     # runs/v5-tfm-full/ratglu02/lib/rq_gate.py TASK_02_A_HEX (the RT02 training)
a = float(C["a_repr"])
af = float(np.float32(a))
hexd = lambda x: struct.pack(">d", x).hex()
hexf = lambda x: struct.pack(">f", x).hex()
res = {}
# qsilu.json internally consistent, equal to the source record and the training's value
res["json_repr_value_hex"] = (repr(a) == C["a_repr"] and C["a"] == a and C["a_hex"] == hexd(a) and C["a_hexfloat"] == a.hex()
                              and float.fromhex(C["a_hexfloat"]) == a)
res["json_f32"] = (C["a_f32"] == af and C["a_f32_repr"] == repr(af) and C["a_f32_hex"] == hexf(af) and C["a_f32_hexfloat"] == af.hex()
                   and float(np.float32(C["a"])) == C["a_f32"])
res["json_eq_fit02"] = FIT["a"] == a and FIT["b"] == 0.0
res["json_eq_training_value"] = a.hex() == A_TRAINING_HEX
res["json_n_d_tmax"] = C["n"] == [1.0] and C["d"] == [2.0, 0.0, a] and C["guard_tmax"] == 1e6
res["json_error_bounds_eq_fit02"] = (C["error_bounds"]["max_abs_value_err_vs_silu"] == FIT["e"] and C["error_bounds"]["max_abs_deriv_err_vs_silu"] == FIT["de"]
                                     and C["error_bounds"]["c1_norm_sum"] == FIT["c1"])
# the training source itself, in the Wizard project (WIZARD_ROOT set: required; unset: skipped)
RQ = "runs/v5-tfm-full/ratglu02/lib/rq_gate.py"
try:
    rq = PT.need(RQ) if PT.wizard_root() else None
except PT.WizardError as e:  # WIZARD_ROOT set but wrong, or the file missing: a failure that names the path
    rq = None
    res["training_source_rq_gate"] = False
    res["training_source_rq_gate_error"] = str(e)
if rq:
    src = open(rq, encoding="utf-8").read()
    m1, m2 = re.search(r"^TASK_02_A = (\S+)$", src, re.M), re.search(r'^TASK_02_A_HEX = "(\S+)"$', src, re.M)
    res["training_source_rq_gate"] = bool(m1 and m2 and float(m1.group(1)) == a and m2.group(1) == A_TRAINING_HEX)
elif "training_source_rq_gate" not in res:
    res["training_source_rq_gate"] = PT.part_skipped(PT.REASONS["wizard"], ["$WIZARD_ROOT/" + RQ])
# C
h = open(os.path.join(ROOT, "c", "qsilu.h")).read()
m = re.search(r"#define QSILU_A ([-0-9.e]+) +/\* (0x[0-9a-fp.+-]+) = bits ([0-9a-f]{16}) \*/\n", h)
res["c_A"] = bool(m) and float(m.group(1)) == a and float.fromhex(m.group(2)) == a and m.group(3) == hexd(a)
m = re.search(r"#define QSILU_AF ([-0-9.e]+)f +/\* \(float\)QSILU_A = (0x[0-9a-fp.+-]+)f = bits ([0-9a-f]{8}) \*/\n", h)
res["c_AF"] = bool(m) and float(m.group(1)) == af and float(np.float32(float(m.group(1)))) == af and float.fromhex(m.group(2)) == af and m.group(3) == hexf(af)
res["c_TMAX"] = "#define QSILU_TMAX 1e6\n" in h and "#define QSILU_TMAXF 1e6f\n" in h
# numeric literals in the code part of the header other than the constants' names: only 2.0 / 2.0f / 1.0 / 0.0 (no stray coefficient)
code = re.sub(r"/\*.*?\*/", "", h, flags=re.S)
code = re.sub(r"//[^\n]*", "", code)
code = re.sub(r"#define QSILU_[A-Z]+ [^\n]*\n", "", code)
lits = set(re.findall(r"(?<![\w.])(\d+\.\d*(?:e[-+]?\d+)?f?|\d+e[-+]?\d+f?)(?![\w.])", code))
res["c_no_other_float_literals"] = lits <= {"2.0", "2.0f", "1.0", "0.0", "0.0f"}
res["c_other_literals_seen"] = sorted(lits)
# JS (+ the generated .mjs must be the same code)
for fn in ("qsilu.js", "qsilu.mjs"):
    j = open(os.path.join(ROOT, "js", fn)).read()
    m = re.search(r"\bconst A = ([-0-9.e]+);", j)
    res[f"js_{fn}_A"] = bool(m) and float(m.group(1)) == a
    res[f"js_{fn}_TMAX"] = "const TMAX = 1e6;" in j and "const AF = fr(A);" in j
    m = re.search(r"MAX_ABS_ERR: ([-0-9.e]+),\s*MAX_ABS_DERIV_ERR: ([-0-9.e]+),", j)
    res[f"js_{fn}_error_consts"] = bool(m) and float(m.group(1)) == FIT["e"] and float(m.group(2)) == FIT["de"]
# Python module and its Metal source
res["py_A"] = qsilu.A == a and qsilu.A_REPR == C["a_repr"] and qsilu.A_F32 == af and qsilu.TMAX == 1e6
res["py_error_consts"] = qsilu.MAX_ABS_ERR == FIT["e"] and qsilu.MAX_ABS_DERIV_ERR == FIT["de"]
m = re.search(r"constant float QA = ([-0-9.e]+)f;", qsilu._METAL_SRC)
res["metal_QA"] = bool(m) and float(m.group(1)) == af and float(np.float32(float(m.group(1)))) == af
res["metal_TMAX_and_contract_off"] = "constant float TMAX = 1e6f;" in qsilu._METAL_SRC and "#pragma METAL fp contract(off)" in qsilu._METAL_SRC
# the JS module's exported constants (the code actually used, not just the text)
import subprocess  # noqa: E402
out = subprocess.run(["node", "-e", "const Q = require(process.argv[1]); console.log(JSON.stringify([Q.COEFFS.a, Q.COEFFS.aF32, Q.COEFFS.TMAX, Q.COEFFS.d]))",
                      os.path.join(ROOT, "js", "qsilu.js")], capture_output=True, text=True, check=True).stdout
ja, jaf, jt, jd = json.loads(out)
res["js_runtime_consts"] = ja == a and jaf == af and jt == 1e6 and jd == [2.0, 0.0, a]
bools = {k: v for k, v in res.items() if isinstance(v, bool)}  # a skipped part (a dict) counts neither way
res["skippedParts"] = PT.skipped_parts(res)
res["passed"] = all(bools.values())
PT.write_json(os.path.join(HERE, "out", "q_literals.json"), res)
print("q_literals:", "ALL MATCH" if res["passed"] else {k: v for k, v in bools.items() if not v},
      *(f"(skipped: {k}, {res[k]['skipped']})" for k in res["skippedParts"]), res.get("training_source_rq_gate_error", ""))
sys.exit(0 if res["passed"] else 1)
