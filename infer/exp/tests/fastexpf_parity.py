"""fastexpf.h under many compile flags: tests/fastexpf_check.c is built in each variant below and run in "check" mode on
every float32 bit pattern (PARITY_STEP=k: every k-th only). Each build must pass its own checks (scalar = portable =
NEON consecutive = NEON mixed lanes = array, NaN in -> same NaN quieted, selftest) and give the same hash of all scalar
results as every other build, as tests/out/fastexpf_sweep.json (the exhaustive error sweep of the default build) and
therefore as the exact Python model and JS (tests/fastexpf_pyref.py, fastexpf_js_check.js).
Variants: -O0/-O1/-O2/-O3/-Os, -ffp-contract=off/on/fast, -ffp-model=fast, -funsafe-math-optimizations, -fno-honor-nans,
-fno-honor-infinities, C++17, no NEON, no fma (portable path as fastexpf), and on Apple silicon x86_64 builds under Rosetta 2
(without -mfma the header picks the portable path; with -mfma the scalar fma path, "+x" barriers).
Also: the fused multiply-add instructions in an object with only the fastexpf entry points (fastexpf_probe.c) must equal
the count for the same flags plus -ffp-contract=off (0 for no-fma builds), and -ffast-math / -ffinite-math-only /
-ffp-model=aggressive must be rejected by the header's #error.
Negative controls (must be caught): FASTEXPF_TEST_UNFUSED (the portable fma rounds the product first: portable != scalar,
and the x86_64 no-fma build's hash changes), FASTEXPF_TEST_C2_ULP (one coefficient one ulp off: hash and selftest change).
Env: THREADS (default 8), PARITY_STEP (default 1). Writes tests/out/fastexpf_parity.json.
Exit status: 0 only if passed, 1 otherwise."""
import json
import os
import platform
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
B = os.path.join(HERE, "build")
O = os.path.join(HERE, "out")
ARCH = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"
THREADS = os.environ.get("THREADS", "8")
STEP = os.environ.get("PARITY_STEP", "1")
V = [
    ("o3_off", "c", f"-O3 {ARCH} -ffp-contract=off"),
    ("o3_on", "c", f"-O3 {ARCH} -ffp-contract=on"),
    ("o3_fast", "c", f"-O3 {ARCH} -ffp-contract=fast"),
    ("o3_fpmodel_fast", "c", f"-O3 {ARCH} -ffp-model=fast"),
    ("o3_unsafe_math", "c", f"-O3 {ARCH} -ffp-contract=fast -funsafe-math-optimizations"),
    ("o2_fast", "c", f"-O2 {ARCH} -ffp-contract=fast"),
    ("o1", "c", f"-O1 {ARCH}"),
    ("os_fast", "c", f"-Os {ARCH} -ffp-contract=fast"),
    ("o0_off", "c", "-O0 -ffp-contract=off"),
    ("o0_fast", "c", "-O0 -ffp-contract=fast"),
    ("o2_cxx_fast", "cxx", f"-O2 {ARCH} -ffp-contract=fast"),
    ("o3_no_neon", "c", f"-O3 {ARCH} -ffp-contract=fast -DFASTEXPF_NO_NEON"),
    ("o3_no_fma", "c", f"-O3 {ARCH} -ffp-contract=fast -DFASTEXPF_NO_FMA"),
    ("o3_no_fma_unsafe_math", "c", f"-O3 {ARCH} -funsafe-math-optimizations -DFASTEXPF_NO_FMA"),
    ("o0_no_fma", "c", "-O0 -DFASTEXPF_NO_FMA"),
    ("o3_no_honor_nans", "c", f"-O3 {ARCH} -fno-honor-nans"),
    ("o0_no_honor_nans", "c", "-O0 -fno-honor-nans"),
    ("o3_no_honor_infinities", "c", f"-O3 {ARCH} -fno-honor-infinities"),
]
NEG = [
    ("neg_unfused", "c", f"-O3 {ARCH} -DFASTEXPF_TEST_UNFUSED"),
    ("neg_c2_ulp", "c", f"-O3 {ARCH} -DFASTEXPF_TEST_C2_ULP"),
]
if platform.system() == "Darwin" and platform.machine() == "arm64" and subprocess.run(["arch", "-x86_64", "/usr/bin/true"]).returncode == 0:
    V += [
        ("x86_64_no_fma_fast", "c", "-arch x86_64 -O3 -ffp-contract=fast"),
        ("x86_64_fma_fast", "c", "-arch x86_64 -O3 -mfma -mavx2 -ffp-contract=fast"),
        ("x86_64_fma_unsafe_math", "c", "-arch x86_64 -O3 -mfma -mavx2 -funsafe-math-optimizations"),
        ("x86_64_no_honor_nans", "c", "-arch x86_64 -O3 -fno-honor-nans"),
    ]
    NEG += [("neg_x86_64_no_fma_unfused", "c", "-arch x86_64 -O3 -DFASTEXPF_TEST_UNFUSED")]
CFLAGS = "-Wall -Wextra -Werror"
FUSED = re.compile(r"\bv?f(n)?m(add|sub|la|ls)[0-9a-z]*\b", re.I)


def cc(lang, flags, src, out, extra=""):
    if lang == "cxx":
        cmd = f"clang++ -x c++ -std=c++17 {CFLAGS} {flags} {extra} -o {out} {src}"
    else:
        cmd = f"clang -std=c11 {CFLAGS} {flags} {extra} -o {out} {src}"
    subprocess.run(cmd, shell=True, check=True)


def fused(name, lang, flags):
    obj = os.path.join(B, f"fx_probe_{name}.o")
    cc(lang, flags, os.path.join(HERE, "fastexpf_probe.c"), obj, "-c")
    dis = "otool -tv" if shutil.which("otool") else "objdump -d"
    txt = subprocess.run(f"{dis} {obj}", shell=True, check=True, capture_output=True, text=True).stdout
    assert len(txt) > 500, "empty disassembly"
    os.remove(obj)
    return sum(1 for l in txt.splitlines() if FUSED.search(l))


def build_run(name, lang, flags):
    exe = os.path.join(B, f"fastexpf_check_{name}")
    cc(lang, flags, os.path.join(HERE, "fastexpf_check.c"), exe, "-pthread -lm" if lang == "c" else "-pthread")
    pre = ["arch", "-x86_64"] if "x86_64" in name else []
    r = subprocess.run(["nice", "-n", "10"] + pre + [exe, "check", THREADS, STEP], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def main():
    os.makedirs(O, exist_ok=True)
    res = {"clang": subprocess.run(["clang", "--version"], capture_output=True, text=True).stdout.splitlines()[0], "step": int(STEP), "variants": {}, "negative_controls": {}}
    for name, lang, flags in V:
        d = build_run(name, lang, flags)
        d["flags"] = flags
        d["lang"] = lang
        d["fused_fp_instructions"] = fused(name, lang, flags)
        d["fused_with_contract_off"] = fused(name + "_off", lang, flags + " -ffp-contract=off -Wno-overriding-option")
        res["variants"][name] = d
        print(f"{name:26s} passed={d['passed']} hash={d['hash']} n={d['n']} fused={d['fused_fp_instructions']}/{d['fused_with_contract_off']}", flush=True)
    for name, lang, flags in NEG:
        d = build_run(name, lang, flags)
        d["flags"] = flags
        res["negative_controls"][name] = d
        print(f"{name:26s} passed={d['passed']} hash={d['hash']} mismatch_portable={d['mismatch_portable']} selftest_bad={d['selftest_bad']}", flush=True)
    VV = res["variants"]
    ref = VV["o3_off"]["hash"]
    res["all_hashes_equal"] = all(v["hash"] == ref for v in VV.values())
    sw = os.path.join(O, "fastexpf_sweep.json")
    if STEP == "1" and os.path.exists(sw):
        res["sweep_hash"] = json.load(open(sw))["hash"]
        res["equal_to_sweep_hash"] = res["sweep_hash"] == ref
    else:
        res["equal_to_sweep_hash"] = None
    res["all_variants_passed"] = all(v["passed"] for v in VV.values())
    res["fused_counts_equal_to_contract_off"] = all(v["fused_fp_instructions"] == v["fused_with_contract_off"] for v in VV.values())
    res["no_fma_builds_have_no_fused"] = all(VV[n]["fused_fp_instructions"] == 0 for n in VV if "no_fma" in n)
    src = os.path.join(HERE, "fastexpf_probe.c")

    def rejected(flag):
        p = subprocess.run(f"clang -std=c11 -O2 {flag} -c -o /dev/null {src}", shell=True, capture_output=True, text=True)
        return p.returncode != 0 and "fastexpf.h: -ff" in p.stderr
    res["fast_math_rejected"] = rejected("-ffast-math")
    res["finite_math_only_rejected"] = rejected("-ffinite-math-only")
    res["fp_model_aggressive_rejected"] = rejected("-ffp-model=aggressive")
    N = res["negative_controls"]
    caught = {
        "neg_unfused": N["neg_unfused"]["mismatch_portable"] > 0 and not N["neg_unfused"]["passed"],
        "neg_c2_ulp": N["neg_c2_ulp"]["hash"] != ref and N["neg_c2_ulp"]["selftest_bad"] > 0 and not N["neg_c2_ulp"]["passed"],
    }
    if "neg_x86_64_no_fma_unfused" in N:
        caught["neg_x86_64_no_fma_unfused"] = N["neg_x86_64_no_fma_unfused"]["hash"] != ref
    res["negative_controls_caught"] = caught
    res["passed"] = bool(res["all_variants_passed"] and res["all_hashes_equal"] and res["equal_to_sweep_hash"] is not False
                         and res["fused_counts_equal_to_contract_off"] and res["no_fma_builds_have_no_fused"]
                         and res["fast_math_rejected"] and res["finite_math_only_rejected"] and res["fp_model_aggressive_rejected"]
                         and all(caught.values()))
    PT.write_json(os.path.join(O, "fastexpf_parity.json"), res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("variants", "negative_controls")}))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
