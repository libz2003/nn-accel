// q_bench_c.c — ns per element of the qsilu.h kernels, next to their rsilu.h counterparts and exact SiLU (libm exp / expf)
// in the same binary. L1-resident arrays of 4096, x uniform in [-6, 6]. R interleaved rounds (the starting kernel rotates
// each round); per kernel the median, min and max over rounds. usage: q_bench_c [rounds] (JSON on stdout).
// NOT run by the test suite unless asked (run_all.sh without SKIP_BENCH). Timing only on a quiet machine.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../c/qsilu.h"

#define NE 4096
#define REPS 1000
#define RMAXR 101
static double X[NE], B[NE], Y[NE];
static float XF[NE], BF[NE], YF[NE], H[NE];
static volatile double sink;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

static inline double silu_d(double x) { return x / (1.0 + exp(-x)); }
static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }

__attribute__((noinline)) static void k_q_d_scalar(void) { for (int i = 0; i < NE; i++) Y[i] = qsilu_d(X[i]); }
__attribute__((noinline)) static void k_q_d_array(void) { qsilu_d_array(X, Y, NE); }
__attribute__((noinline)) static void k_q_d_store_f(void) { qsilu_d_store_f(X, YF, NE); }
__attribute__((noinline)) static void k_q_f_scalar(void) { for (int i = 0; i < NE; i++) YF[i] = qsilu_f(XF[i]); }
__attribute__((noinline)) static void k_q_f_array(void) { qsilu_f_array(XF, YF, NE); }
__attribute__((noinline)) static void k_q_gate_d(void) { qswiglu_d_gate(X, B, H, NE); }
__attribute__((noinline)) static void k_q_gate_f(void) { qswiglu_f_gate(X, B, H, NE); }
__attribute__((noinline)) static void k_q_gate_ff(void) { qswiglu_ff_gate(XF, BF, H, NE); }
__attribute__((noinline)) static void k_q_deriv(void) { for (int i = 0; i < NE; i++) Y[i] = qsilu_d_deriv(X[i]); }
__attribute__((noinline)) static void k_r_d_scalar(void) { for (int i = 0; i < NE; i++) Y[i] = rsilu_d(X[i]); }
__attribute__((noinline)) static void k_r_d_array(void) { rsilu_d_array(X, Y, NE); }
__attribute__((noinline)) static void k_r_f_scalar(void) { for (int i = 0; i < NE; i++) YF[i] = rsilu_f(XF[i]); }
__attribute__((noinline)) static void k_r_f_array(void) { rsilu_f_array(XF, YF, NE); }
__attribute__((noinline)) static void k_r_gate_d(void) { rswiglu_d_gate(X, B, H, NE); }
__attribute__((noinline)) static void k_r_gate_ff(void) { rswiglu_ff_gate(XF, BF, H, NE); }
__attribute__((noinline)) static void k_r_deriv(void) { for (int i = 0; i < NE; i++) Y[i] = rsilu_d_deriv(X[i]); }
__attribute__((noinline)) static void k_s_d(void) { for (int i = 0; i < NE; i++) Y[i] = silu_d(X[i]); }
__attribute__((noinline)) static void k_s_f(void) { for (int i = 0; i < NE; i++) YF[i] = silu_f(XF[i]); }
__attribute__((noinline)) static void k_s_gate_d(void) { for (int i = 0; i < NE; i++) H[i] = (float)(silu_d(X[i]) * B[i]); }
__attribute__((noinline)) static void k_s_gate_ff(void) { for (int i = 0; i < NE; i++) H[i] = silu_f(XF[i]) * BF[i]; }
__attribute__((noinline)) static void k_relu_ff(void) { for (int i = 0; i < NE; i++) H[i] = (XF[i] < 0 ? 0.0f : XF[i]) * BF[i]; }

int main(int argc, char **argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : 21;
  if (rounds < 1) rounds = 1;
  if (rounds > RMAXR) rounds = RMAXR;
  uint64_t s = 88172645463325252ULL;
  for (int i = 0; i < NE; i++) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    X[i] = ((double)(s >> 11) / 9007199254740992.0 - 0.5) * 12; B[i] = X[(i * 7) % NE] * 0.3 + 0.1;
    XF[i] = (float)X[i]; BF[i] = (float)B[i];
  }
  struct { const char *name; void (*f)(void); } K[] = {
    {"qsilu_d scalar", k_q_d_scalar}, {"qsilu_d_array (qsilu_d2, NEON 2 lanes)", k_q_d_array}, {"qsilu_d_store_f", k_q_d_store_f},
    {"qsilu_f scalar", k_q_f_scalar}, {"qsilu_f_array (qsilu_f4, NEON 4 lanes)", k_q_f_array},
    {"qswiglu_d_gate", k_q_gate_d}, {"qswiglu_f_gate", k_q_gate_f}, {"qswiglu_ff_gate", k_q_gate_ff}, {"qsilu_d_deriv scalar", k_q_deriv},
    {"[rsilu] rsilu_d scalar", k_r_d_scalar}, {"[rsilu] rsilu_d_array", k_r_d_array}, {"[rsilu] rsilu_f scalar", k_r_f_scalar},
    {"[rsilu] rsilu_f_array", k_r_f_array}, {"[rsilu] rswiglu_d_gate", k_r_gate_d}, {"[rsilu] rswiglu_ff_gate", k_r_gate_ff},
    {"[rsilu] rsilu_d_deriv scalar", k_r_deriv},
    {"[exact] silu double x/(1+exp(-x)) scalar", k_s_d}, {"[exact] silu float x/(1+expf(-x)) scalar", k_s_f},
    {"[exact] swiglu gate double -> float", k_s_gate_d}, {"[exact] swiglu gate float", k_s_gate_ff},
    {"[reference] float ReGLU gate loop (auto-vectorized)", k_relu_ff}};
  const int nk = sizeof(K) / sizeof(K[0]);
  static double t[32][RMAXR];
  for (int k = 0; k < nk; k++) K[k].f();  // warm up
  for (int r = 0; r < rounds; r++)
    for (int j = 0; j < nk; j++) {
      const int k = (j + r) % nk;
      K[k].f();
      const double t0 = now();
      for (int q = 0; q < REPS; q++) K[k].f();
      t[k][r] = (now() - t0) / ((double)REPS * NE) * 1e9;
      sink += Y[r] + YF[r] + H[r];
    }
  printf("{\"neon\": %d, \"barrier\": %d, \"rounds\": %d, \"reps_per_round\": %d, \"ns_per_element\": {", RSILU_NEON, RSILU_BARRIER, rounds, REPS);
  for (int k = 0; k < nk; k++) {
    qsort(t[k], (size_t)rounds, sizeof(double), cmpd);
    const double med = rounds % 2 ? t[k][rounds / 2] : 0.5 * (t[k][rounds / 2 - 1] + t[k][rounds / 2]);
    printf("%s\"%s\": {\"median\": %.3f, \"min\": %.3f, \"max\": %.3f}", k ? ", " : "", K[k].name, med, t[k][0], t[k][rounds - 1]);
  }
  printf("}}\n");
  return 0;
}
