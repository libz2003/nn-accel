"""Speed and accurate-path rate. Writes tests/out/bench_c.json (bench_c.c: default build, with the fdlibm port of
runs/native-fwd, and the no-fma portable build), tests/out/accurate_rate.json (accurate_rate.c, fma and
no-fma builds) and tests/out/other_exp.json (other_exp.c: how often the system libm exp and the fdlibm port differ from
RN(e^x) on the test inputs; needs tests/build/inputs.bin and its .ref from run_all.sh). Flags as the native addon: -O3 -mcpu=native -ffp-contract=off.
The fdlibm port: NF_EXP_H (a path; must exist), else $WIZARD_ROOT/runs/native-fwd/src/fdlibm_exp.h (required when WIZARD_ROOT is set).
Without both, the fdlibm column is left out of bench_c.json and other_exp.json and recorded there as a skipped part
("fdlibm_port", reason "WIZARD_ROOT not set"). The results record the header as $WIZARD_ROOT/... (scrubbed, common/tests/lib/portable.py)."""
import json
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)

B = os.path.join(HERE, "build")
O = os.path.join(HERE, "out")
ARCH = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"
F = f"-std=c11 -O3 {ARCH} -ffp-contract=off -Wall -Wextra -Werror"
NF_REL = "runs/native-fwd/src/fdlibm_exp.h"
if os.environ.get("NF_EXP_H"):
    NF = os.environ["NF_EXP_H"]
    if not os.path.isfile(NF):
        sys.exit(f"run_bench.py: NF_EXP_H={NF} does not exist")
elif PT.wizard_root():
    NF = PT.need(NF_REL)  # WIZARD_ROOT set: required
else:
    NF = None
NF_SKIPPED = None if NF else PT.part_skipped(PT.REASONS["wizard"], ["$WIZARD_ROOT/" + NF_REL])


def sh(cmd):
    return subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True).stdout


def machine():
    if platform.system() == "Darwin":
        return sh("sysctl -n machdep.cpu.brand_string").strip()
    return platform.processor() or platform.machine()


def mark(d):
    """the fdlibm column as a skipped part when it was left out (other_exp.c then counts 0 for it: those counts are dropped)"""
    if NF_SKIPPED:
        d.pop("fdlibm_port_not_rn", None)
        for c in d.get("categories", {}).values():
            c.pop("fdlibm_port_not_rn", None)
        d["fdlibm_port"] = NF_SKIPPED
    d["skippedParts"] = PT.skipped_parts(d)
    return d


nf = f"-DNF_EXP_H='\"{NF}\"'" if NF else ""
sh(f"clang {F} {nf} -o {B}/bench_c {HERE}/bench_c.c -lm")
sh(f"clang {F} -DCREXP_NO_FMA -o {B}/bench_c_nofma {HERE}/bench_c.c -lm")
load0 = os.getloadavg()
r1 = json.loads(sh(f"nice -n 10 {B}/bench_c 15"))
r2 = json.loads(sh(f"nice -n 10 {B}/bench_c_nofma 15"))
out = {"flags": F, "machine": machine(), "fdlibm_port": NF, "default": r1, "no_fma_portable": r2,
       "load_average_before": load0, "load_average_after": os.getloadavg(),
       "note": ("15 rounds; per round each kernel runs once (rotating start), 300 reps over 4096 L1-resident inputs (accurate path: 3), "
                "thread CPU time; median and best round per kernel; paired_ratio = crexp time / fdlibm-port time of the same round "
                "(median, min, max over rounds); other jobs were running (nice 10)")}
PT.write_json(os.path.join(O, "bench_c.json"), mark(out))
print(json.dumps(out["default"]["distributions"]["softmax [-50, 0]"]))
sh(f"clang {F} -o {B}/accurate_rate {HERE}/accurate_rate.c -lm")
sh(f"clang {F} -DCREXP_NO_FMA -o {B}/accurate_rate_nofma {HERE}/accurate_rate.c -lm")
a1 = json.loads(sh(f"nice -n 10 {B}/accurate_rate 500"))
a2 = json.loads(sh(f"nice -n 10 {B}/accurate_rate_nofma 100"))
C = json.load(open(os.path.join(os.path.dirname(HERE), "constants.json")))
acc = {"fma": a1, "no_fma": a2, "expected_rate_upper": 2 * C["E_ABS"] / 2 ** -52,
       "note": "rate = accurate-path calls / calls; expected ~ 2E/ulp(s) for random inputs (s in [1, 2): ulp 2^-52)",
       "cost_ns_per_accurate_call": {"c": r1["distributions"]["softmax [-50, 0]"]["ns_per_element"]["accurate path alone (crexp__accurate)"]["median"]}}
PT.write_json(os.path.join(O, "accurate_rate.json"), acc)
print(json.dumps(acc["fma"]))

if os.path.exists(os.path.join(B, "inputs.bin.ref")):
    sh(f"clang {F} {nf} -o {B}/other_exp {HERE}/other_exp.c -lm")
    oe = json.loads(sh(f"nice -n 10 {B}/other_exp {B}/inputs.bin {B}/inputs.bin.ref {B}/cats.txt"))
    oe["note"] = ("results that differ from RN(e^x) (crexp: 0). fdlibm port = runs/native-fwd/src/fdlibm_exp.h = Node 26 Math.exp bit for bit; "
                  "libm = " + platform.system() + " system exp")
    PT.write_json(os.path.join(O, "other_exp.json"), mark(oe))
    print(json.dumps({k: v for k, v in oe.items() if k not in ("categories", "fdlibm_port", "skippedParts")}))
