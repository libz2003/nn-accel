"""Speed cost of the integer fast-path entry test (review 2026-11-03, F2): the current crexp.h decides |x| <= 708 on the bit
pattern (scalar crexp__fast_range, NEON vcleq_u64); before, it was fabs(x) <= 708 / vcaleq_f64. Builds one program with
both: the current header, and a copy with the old floating-point entry test whose symbols are renamed (crexp -> oldx),
so both run in the same process, alternating, 31 rounds, thread CPU time, softmax inputs in [-50, 0]. Flags as the native
addon (-O3 -mcpu=native -ffp-contract=off). Writes tests/out/bench_gate.json (medians, ns per element)."""
import json
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
ROOT = os.path.dirname(HERE)
B = os.path.join(HERE, "build", "bench_gate")
O = os.path.join(HERE, "out")
PROG = r"""
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "oldx.h"
#include "crexp.h"
#define NE 4096
#define R 31
static double X[NE], Y[NE];
static volatile double sink;
static double tcpu(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
__attribute__((noinline)) static void o_s(void) { for (int i = 0; i < NE; i++) Y[i] = oldx(X[i]); }
__attribute__((noinline)) static void n_s(void) { for (int i = 0; i < NE; i++) Y[i] = crexp(X[i]); }
__attribute__((noinline)) static void o_2(void) { for (int i = 0; i < NE; i += 2) vst1q_f64(Y + i, oldx_d2(vld1q_f64(X + i))); }
__attribute__((noinline)) static void n_2(void) { for (int i = 0; i < NE; i += 2) vst1q_f64(Y + i, crexp_d2(vld1q_f64(X + i))); }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
int main(void) {
  uint64_t s = 88172645463325252ULL;
  for (int i = 0; i < NE; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; X[i] = -50.0 * ((double)(s >> 11) / 9007199254740992.0); }
  void (*F[4])(void) = {o_s, n_s, o_2, n_2};
  const char *nm[4] = {"scalar, old fp entry test", "scalar, integer entry test", "NEON, old fp entry test", "NEON, integer entry test"};
  static double t[4][R];
  for (int r = 0; r < R; r++)
    for (int k0 = 0; k0 < 4; k0++) {
      const int k = (k0 + r) % 4;
      F[k]();
      const double t0 = tcpu();
      for (int q = 0; q < 300; q++) F[k]();
      t[k][r] = (tcpu() - t0) / (300.0 * NE);
      sink += Y[r];
    }
  printf("{");
  for (int k = 0; k < 4; k++) { qsort(t[k], R, sizeof(double), cmpd); printf("%s\"%s\": %.3f", k ? ", " : "", nm[k], t[k][R / 2]); }
  printf("}\n");
  return 0;
}
"""


def main():
    os.makedirs(B, exist_ok=True)
    s = open(os.path.join(ROOT, "c", "crexp.h")).read()
    gate_new = "static inline int crexp__fast_range(double x) { return (crexp__bits(x) & 0x7fffffffffffffffull) <= CREXP__FAST_LIM_BITS; }"
    neon_new = ("  const uint64x2_t inr = vcleq_u64(vandq_u64(vreinterpretq_u64_f64(x), vdupq_n_u64(0x7fffffffffffffffull)),\n"
                "                                   vdupq_n_u64(CREXP__FAST_LIM_BITS)); /* |x| <= 708 by the bits, as crexp__fast_range */\n")
    assert s.count(gate_new) == 1 and s.count(neon_new) == 1, "crexp.h changed: update the anchors of tests/bench_gate.py"
    old = s.replace(gate_new, "static inline int crexp__fast_range(double x) { return fabs(x) <= CREXP__FAST_LIM; }")
    old = old.replace(neon_new, "  const uint64x2_t inr = vcaleq_f64(x, vdupq_n_f64(CREXP__FAST_LIM));\n")
    old = old.replace("crexp", "oldx").replace("CREXP", "OLDX")
    open(os.path.join(B, "crexp.h"), "w").write(s)
    open(os.path.join(B, "oldx.h"), "w").write(old)
    open(os.path.join(B, "prog.c"), "w").write(PROG)
    exe = os.path.join(B, "bench_gate")
    arch = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"
    subprocess.run(f"clang -std=c11 -O3 {arch} -ffp-contract=off -Wall -Wextra -I{B} -o {exe} {os.path.join(B, 'prog.c')} -lm", shell=True, check=True)
    load0 = os.getloadavg()
    r = json.loads(subprocess.run(["nice", "-n", "10", exe], capture_output=True, text=True, check=True).stdout)
    out = {"note": __doc__.split("\n\n")[0], "ns_per_element_median_of_31": r, "load_average_before": load0, "load_average_after": os.getloadavg(),
           "ratio_integer_over_fp": {"scalar": r["scalar, integer entry test"] / r["scalar, old fp entry test"],
                                     "NEON": r["NEON, integer entry test"] / r["NEON, old fp entry test"]}}
    PT.write_json(os.path.join(O, "bench_gate.json"), out)
    print(json.dumps(out["ns_per_element_median_of_31"]), json.dumps(out["ratio_integer_over_fp"]))


if __name__ == "__main__":
    main()
