"""NaN under -fno-honor-nans (review 2026-11-03, F2), with negative controls. No predefined macro reveals
-fno-honor-nans, so crexp.h cannot reject it; instead NaN is recognised by its bit pattern (slow path) and the fast-path
entry test |x| <= 708 is an integer comparison. This test builds a small program (crexp, crexp_array, crexp_d2 on NaNs
with sign / payload, read through volatile so nothing is folded at compile time; plus crexp_selftest()) in several
configurations, from the current header and from two patched copies that restore the earlier code:
  old_slow_nan_test: `if (x != x) return x + x;` in crexp__slow (reported by the review: NaN -> +0 on arm64)
  old_fp_entry_test: `fabs(x) <= CREXP__FAST_LIM` as the fast-path entry (found while fixing: on x86_64 NaN with a payload
                     entered the fast path and came out as an ordinary number)
Expected: the current header gives quiet NaN with the same sign and payload everywhere and crexp_selftest() == 0; each
patched copy fails somewhere, and wherever it fails crexp_selftest() reports it. Writes tests/out/nan_controls.json.
Exit status: 0 only if passed, 1 otherwise."""
import json
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
ROOT = os.path.dirname(HERE)
B = os.path.join(HERE, "build", "nan_controls")
O = os.path.join(HERE, "out")
PROG = r"""
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "crexp.h"
int main(void) {
  static const uint64_t nb[5] = {0x7ff8000000000000ull, 0xfff4000000001234ull, 0x7ff0000000000001ull, 0x7fffffffffffffffull, 0xfff8000000000000ull};
  int bad = 0;
  for (int i = 0; i < 5; i++) {
    volatile uint64_t vb = nb[i];
    uint64_t u = vb; double x; memcpy(&x, &u, 8);
    const uint64_t want = nb[i] | 0x0008000000000000ull;
    double y = crexp(x), ya[1];
    crexp_array(&x, ya, 1);
    uint64_t yb, yab; memcpy(&yb, &y, 8); memcpy(&yab, &ya[0], 8);
    bad += (yb != want) + (yab != want);
#if CREXP_NEON
    float64x2_t v = crexp_d2(vcombine_f64(vdup_n_f64(0.5), vdup_n_f64(x)));
    bad += vgetq_lane_u64(vreinterpretq_u64_f64(v), 1) != want;
    v = crexp_d2(vcombine_f64(vdup_n_f64(x), vdup_n_f64(-1.5)));
    bad += vgetq_lane_u64(vreinterpretq_u64_f64(v), 0) != want;
#endif
  }
  printf("{\"wrong_nan_results\": %d, \"selftest\": %d, \"neon\": %d, \"fma\": %d}\n", bad, crexp_selftest(), CREXP_NEON, CREXP_FMA);
  return 0;
}
"""
CONFIGS = [  # name, flags, run prefix
    ("arm64 -O3 -fno-honor-nans", "-O3 -mcpu=native -fno-honor-nans", []),
    ("arm64 -O0 -fno-honor-nans", "-O0 -fno-honor-nans", []),
    ("arm64 -O3 -fno-honor-nans no fma", "-O3 -mcpu=native -fno-honor-nans -DCREXP_NO_FMA", []),
    ("arm64 -O3 (default)", "-O3 -mcpu=native", []),
]
if platform.system() == "Darwin" and platform.machine() == "arm64" and subprocess.run(["arch", "-x86_64", "/usr/bin/true"]).returncode == 0:
    CONFIGS += [
        ("x86_64 -O3 -fno-honor-nans", "-arch x86_64 -O3 -fno-honor-nans", ["arch", "-x86_64"]),
        ("x86_64 -O3 -mfma -fno-honor-nans", "-arch x86_64 -O3 -mfma -mavx2 -fno-honor-nans", ["arch", "-x86_64"]),
    ]


def headers():
    s = open(os.path.join(ROOT, "c", "crexp.h")).read()
    slow_new = "  if (crexp__isnan_bits(x)) return crexp__dbl(crexp__bits(x) | 0x0008000000000000ull);\n"
    gate_new = "static inline int crexp__fast_range(double x) { return (crexp__bits(x) & 0x7fffffffffffffffull) <= CREXP__FAST_LIM_BITS; }"
    assert s.count(slow_new) == 1 and s.count(gate_new) == 1, "crexp.h changed: update the anchors of tests/nan_controls.py"
    return {
        "current": s,
        "old_slow_nan_test": s.replace(slow_new, "  if (x != x) return x + x;\n"),
        "old_fp_entry_test": s.replace(gate_new, "static inline int crexp__fast_range(double x) { return fabs(x) <= CREXP__FAST_LIM; }"),
    }


def main():
    os.makedirs(B, exist_ok=True)
    open(os.path.join(B, "prog.c"), "w").write(PROG)
    res = {"note": __doc__.split("\n\n")[0], "results": {}}
    for hname, text in headers().items():
        d = os.path.join(B, hname)
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "crexp.h"), "w").write(text)
        res["results"][hname] = {}
        for cname, flags, pre in CONFIGS:
            exe = os.path.join(d, "prog_" + "".join(c if c.isalnum() else "_" for c in cname))
            subprocess.run(f"clang -std=c11 -Wall -Wextra -Werror {flags} -I{d} -o {exe} {os.path.join(B, 'prog.c')} -lm", shell=True, check=True)
            r = json.loads(subprocess.run(pre + [exe], capture_output=True, text=True, check=True).stdout)
            res["results"][hname][cname] = r
    cur = res["results"]["current"].values()
    res["current_all_correct"] = all(r["wrong_nan_results"] == 0 and r["selftest"] == 0 for r in cur)
    ctl = {}
    for h in ("old_slow_nan_test", "old_fp_entry_test"):
        rs = res["results"][h].values()
        ctl[h] = {"configs_with_wrong_nans": sum(r["wrong_nan_results"] > 0 for r in rs),
                  "selftest_catches_every_failure": all(r["selftest"] > 0 for r in rs if r["wrong_nan_results"] > 0)}
    res["negative_controls"] = ctl
    res["passed"] = bool(res["current_all_correct"] and all(c["configs_with_wrong_nans"] > 0 and c["selftest_catches_every_failure"] for c in ctl.values()))
    PT.write_json(os.path.join(O, "nan_controls.json"), res)
    print(json.dumps({k: res[k] for k in ("current_all_correct", "negative_controls", "passed")}))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
