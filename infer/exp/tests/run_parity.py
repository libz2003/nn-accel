"""Correctness and bit-identity across builds: compiles tests/c_check.c in 24 ways on arm64 (optimisation -O0/-O1/-O2/-O3/-Os,
-ffp-contract off/on/fast, fast-math-like flags the header cannot detect, -fno-honor-nans / -fno-honor-infinities (no
macro reveals them), C++, no NEON, no fma, 32-bit limbs, generic "+m" barrier, forced F = 384 level, and the
CREXP_TEST_AMBIG builds, whose first accurate level (F = 128, window 2^62 units) finds nearly every input that failed
the fast path's test ambiguous, so that the F = 384 path really runs after an ambiguous result) plus 5 x86_64 builds run under Rosetta 2 (no fma / fma, "+x" barrier, -fno-honor-nans),
runs each on all inputs of gen_inputs.py against the mpmath reference, runs tests/js_check.js, and compares the scalar
results of every build and of JS (hash of all output bytes; exact diff for the default build vs JS, NaN payloads included).
Also: fused multiply-add instructions in an object with only the crexp entry points (tests/fused_probe.c) per build must
equal the count for the same flags plus -ffp-contract=off (no contraction beyond the explicit fma calls; 0 without fma),
and -ffast-math / -ffinite-math-only / -ffp-model=aggressive must be rejected by the header's #error. The CREXP_TEST_AMBIG
builds must report level-2 calls (> 0) and no unresolved result.
Writes tests/out/correctness.json (default build + JS per category) and tests/out/parity.json.
Exit status: 0 only if passed, 1 otherwise."""
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
B = os.path.join(HERE, "build")
O = os.path.join(HERE, "out")
ARCH = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"
VARIANTS = [
    ("o3_off", "c", f"-O3 {ARCH} -ffp-contract=off"),
    ("o3_on", "c", f"-O3 {ARCH} -ffp-contract=on"),
    ("o3_fast", "c", f"-O3 {ARCH} -ffp-contract=fast"),
    ("o3_fpmodel_fast", "c", f"-O3 {ARCH} -ffp-model=fast"),
    ("o3_unsafe_math", "c", f"-O3 {ARCH} -funsafe-math-optimizations"),
    ("o0_off", "c", "-O0 -ffp-contract=off"),
    ("o0_fast", "c", "-O0 -ffp-contract=fast"),
    ("o2_cxx_fast", "cxx", f"-O2 {ARCH} -ffp-contract=fast"),
    ("o3_no_neon", "c", f"-O3 {ARCH} -ffp-contract=fast -DCREXP_NO_NEON"),
    ("o3_no_fma", "c", f"-O3 {ARCH} -DCREXP_NO_FMA"),
    ("o3_no_fma_fast", "c", f"-O3 {ARCH} -ffp-contract=fast -DCREXP_NO_FMA"),
    ("o3_no_fma_unsafe_math", "c", f"-O3 {ARCH} -funsafe-math-optimizations -DCREXP_NO_FMA"),
    ("o0_no_fma_mp32", "c", "-O0 -DCREXP_NO_FMA -DCREXP_MP32"),
    ("o3_mp32", "c", f"-O3 {ARCH} -DCREXP_MP32"),
    ("o3_generic_barrier_fast", "c", f"-O3 {ARCH} -ffp-contract=fast -DCREXP_GENERIC_BARRIER"),
    ("o3_force_level2", "c", f"-O3 {ARCH} -DCREXP_TEST_FORCE_LEVEL2"),
    ("o1", "c", f"-O1 {ARCH}"),
    ("os_fast", "c", f"-Os {ARCH} -ffp-contract=fast"),
    ("o3_no_honor_nans", "c", f"-O3 {ARCH} -fno-honor-nans"),
    ("o0_no_honor_nans", "c", "-O0 -fno-honor-nans"),
    ("o3_no_honor_nans_no_fma", "c", f"-O3 {ARCH} -fno-honor-nans -DCREXP_NO_FMA"),
    ("o3_no_honor_infinities", "c", f"-O3 {ARCH} -fno-honor-infinities"),
    ("o3_test_ambig", "c", f"-O3 {ARCH} -DCREXP_TEST_AMBIG"),
    ("o0_test_ambig_mp32_no_fma", "c", "-O0 -DCREXP_TEST_AMBIG -DCREXP_MP32 -DCREXP_NO_FMA"),
]
# x86_64 builds, run under Rosetta 2 when available (barrier "+x"; without -mfma the header picks the no-fma path)
if platform.system() == "Darwin" and platform.machine() == "arm64" and subprocess.run(["arch", "-x86_64", "/usr/bin/true"]).returncode == 0:
    VARIANTS += [
        ("x86_64_no_fma_fast", "c", "-arch x86_64 -O3 -ffp-contract=fast"),
        ("x86_64_fma_fast", "c", "-arch x86_64 -O3 -mfma -mavx2 -ffp-contract=fast"),
        ("x86_64_fma_unsafe_math", "c", "-arch x86_64 -O3 -mfma -mavx2 -funsafe-math-optimizations"),
        ("x86_64_no_honor_nans", "c", "-arch x86_64 -O3 -fno-honor-nans"),
        ("x86_64_fma_no_honor_nans", "c", "-arch x86_64 -O3 -mfma -mavx2 -fno-honor-nans"),
    ]
CFLAGS = "-Wall -Wextra -Werror"
FUSED = re.compile(r"\bv?f(n)?m(add|sub|la|ls)[0-9a-z]*\b", re.I)


def compile_variant(name, lang, flags, src, out, extra=""):
    if lang == "cxx":
        cmd = f"clang++ -x c++ -std=c++17 {CFLAGS} {flags} {extra} -o {out} {src}"
    else:
        cmd = f"clang -std=c11 {CFLAGS} {flags} {extra} -o {out} {src} -lm"
    subprocess.run(cmd, shell=True, check=True)


def fused_count(name, lang, flags):
    obj = os.path.join(B, f"probe_{name}.o")
    if lang == "cxx":
        cmd = f"clang++ -x c++ -std=c++17 {CFLAGS} {flags} -c -o {obj} {os.path.join(HERE, 'fused_probe.c')}"
    else:
        cmd = f"clang -std=c11 {CFLAGS} {flags} -c -o {obj} {os.path.join(HERE, 'fused_probe.c')}"
    subprocess.run(cmd, shell=True, check=True)
    dis = "otool -tv" if shutil.which("otool") else "objdump -d"
    txt = subprocess.run(f"{dis} {obj}", shell=True, check=True, capture_output=True, text=True).stdout
    assert len(txt) > 1000, "empty disassembly"
    return sum(1 for l in txt.splitlines() if FUSED.search(l)), dis


def run(name):
    stride = "50" if name.startswith("o0") else "10"
    exe = os.path.join(B, f"c_check_{name}")
    pre = ["arch", "-x86_64"] if name.startswith("x86_64") else []
    args = ["nice", "-n", "10"] + pre + [exe, os.path.join(B, "inputs.bin"), os.path.join(B, "inputs.bin.ref"), os.path.join(B, "cats.txt"), stride]
    if name == "o3_off":
        args.append(os.path.join(B, "c_default.out"))
    r = subprocess.run(args, capture_output=True, text=True, check=True)
    return name, json.loads(r.stdout)


def main():
    os.makedirs(O, exist_ok=True)
    src = os.path.join(HERE, "c_check.c")
    res = {"variants": {}, "clang": subprocess.run(["clang", "--version"], capture_output=True, text=True).stdout.splitlines()[0]}
    for name, lang, flags in VARIANTS:
        compile_variant(name, lang, flags, src, os.path.join(B, f"c_check_{name}"))
        nf, dis = fused_count(name, lang, flags)
        nf_off, _ = fused_count(name + "_contract_off", lang, flags + " -ffp-contract=off -Wno-overriding-option")
        res["variants"][name] = {"lang": lang, "flags": flags, "fused_fp_instructions": nf, "fused_with_contract_off": nf_off}
    res["disassembler"] = dis
    with ThreadPoolExecutor(max_workers=int(os.environ.get("PAR_JOBS", "6"))) as ex:
        for name, d in ex.map(run, [v[0] for v in VARIANTS]):
            if name == "o3_off":
                PT.write_json(os.path.join(O, "correctness.json"), d)
            d.pop("categories")
            res["variants"][name].update(d)
            print(f"{name:28s} passed={d['passed']} scalar_bad={d['scalar_bad']} d2_bad={d['d2_bad']} hash={d['scalar_hash']} "
                  f"fused={res['variants'][name]['fused_fp_instructions']}", flush=True)
    r = subprocess.run(["nice", "-n", "10", "node", os.path.join(HERE, "js_check.js"), os.path.join(B, "inputs.bin"), os.path.join(B, "inputs.bin.ref"),
                        os.path.join(B, "cats.txt"), "10", os.path.join(B, "js.out")], capture_output=True, text=True, check=True)
    js = json.loads(r.stdout)
    cc = json.load(open(os.path.join(O, "correctness.json")))
    PT.write_json(os.path.join(O, "correctness.json"), {"c_o3_off": cc, "js": js})
    js.pop("categories")
    res["js"] = js
    a = np.fromfile(os.path.join(B, "c_default.out"), dtype=np.uint64)
    b = np.fromfile(os.path.join(B, "js.out"), dtype=np.uint64)
    res["c_vs_js_exact_differences"] = int(np.count_nonzero(a != b))
    hashes = {v["scalar_hash"] for v in res["variants"].values()} | {js["scalar_hash"]}
    res["all_scalar_hashes_equal"] = len(hashes) == 1
    # fused instruction counts: the same as with -ffp-contract=off (only the explicit fma calls), 0 without fma
    V = res["variants"]
    res["fused_counts_equal_to_contract_off"] = all(v["fused_fp_instructions"] == v["fused_with_contract_off"] for v in V.values())
    res["no_fma_builds_have_no_fused"] = all(V[n]["fused_fp_instructions"] == 0 for n in V if "no_fma" in n)
    # #error checks

    def rejected(flag, msg):
        p = subprocess.run(f"clang -std=c11 -O2 {flag} -c -o /dev/null {src}", shell=True, capture_output=True, text=True)
        return p.returncode != 0 and f"crexp.h: {msg}" in p.stderr
    res["fast_math_rejected"] = rejected("-ffast-math", "-ffast-math")
    res["finite_math_only_rejected"] = rejected("-ffinite-math-only", "-ffinite-math-only")
    res["fp_model_aggressive_rejected"] = rejected("-ffp-model=aggressive", "-ffast-math")
    # CREXP_TEST_AMBIG: ambiguous first-level results must really occur (and all be resolved at F = 384)
    amb = {n: {"level2": V[n]["level2"], "accurate": V[n]["accurate"], "unresolved": V[n]["unresolved"]} for n in V if "test_ambig" in n}
    res["test_ambig_builds"] = amb
    res["test_ambig_level2_seen"] = bool(amb) and all(a["level2"] > 0 and a["unresolved"] == 0 for a in amb.values())
    res["n_inputs"] = int(a.size)
    res["passed"] = bool(all(v["passed"] for v in V.values()) and js["passed"] and res["c_vs_js_exact_differences"] == 0
                         and res["all_scalar_hashes_equal"] and res["fused_counts_equal_to_contract_off"] and res["no_fma_builds_have_no_fused"]
                         and res["fast_math_rejected"] and res["finite_math_only_rejected"] and res["fp_model_aggressive_rejected"]
                         and res["test_ambig_level2_seen"] and js.get("ambiguity_test", {}).get("passed") is True)
    PT.write_json(os.path.join(O, "parity.json"), res)
    for f in ("c_default.out", "js.out"):
        os.remove(os.path.join(B, f))
    print(json.dumps({k: v for k, v in res.items() if k not in ("variants", "js")}))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
