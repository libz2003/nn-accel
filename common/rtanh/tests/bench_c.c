// bench_c.c — ns per element of the rtanh.h kernels next to the other MLP activations (relu, rsilu.h's RSiLU, qsilu.h's QSiLU) and libm
// tanh, in the same binary. "MLP step" = what the forward does per hidden unit (as nnx_fwd.c mlp_act): a = act(X[i]) in double, Y[i] = a,
// z[i] = (float)a, with NEON pairs (vcvt_f32_f64 store) and a scalar tail; here X -> Y, z (not in place, so every repetition sees the
// same inputs). L1-resident arrays of 4096, X uniform in [-6, 6]. R interleaved rounds (the starting kernel rotates each round); per
// kernel the median, min and max over rounds. usage: bench_c [rounds] (JSON on stdout). Timing only on a quiet machine.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../c/rtanh.h"
#include "../../rsilu/c/qsilu.h"

#define NE 4096
#define REPS 1000
#define RMAXR 101
static double X[NE], Y[NE];
static float Z[NE];
static volatile double sink;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

#if RSILU_NEON
#define MLP_STEP(NAME, PAIR, ONE)                                                                     \
  __attribute__((noinline)) static void NAME(void) {                                                  \
    int i = 0;                                                                                        \
    for (; i + 2 <= NE; i += 2) {                                                                     \
      const float64x2_t a = PAIR(vld1q_f64(X + i));                                                   \
      vst1q_f64(Y + i, a); vst1_f32(Z + i, vcvt_f32_f64(a));                                          \
    }                                                                                                 \
    for (; i < NE; i++) { const double a = ONE(X[i]); Y[i] = a; Z[i] = (float)a; }                    \
  }
static inline float64x2_t relu2(float64x2_t s) { return vbslq_f64(vcltq_f64(s, vdupq_n_f64(0.0)), vdupq_n_f64(0.0), s); }
#else
#define MLP_STEP(NAME, PAIR, ONE)                                                                     \
  __attribute__((noinline)) static void NAME(void) {                                                  \
    for (int i = 0; i < NE; i++) { const double a = ONE(X[i]); Y[i] = a; Z[i] = (float)a; }           \
  }
#endif
static inline double relu1(double s) { return s < 0 ? 0.0 : s; }
MLP_STEP(k_mlp_rtanh, rtanh_d2, rtanh_d)
MLP_STEP(k_mlp_relu, relu2, relu1)
MLP_STEP(k_mlp_rsilu, rsilu_d2, rsilu_d)
MLP_STEP(k_mlp_qsilu, qsilu_d2, qsilu_d)
__attribute__((noinline)) static void k_rtanh_scalar(void) { for (int i = 0; i < NE; i++) Y[i] = rtanh_d(X[i]); }
__attribute__((noinline)) static void k_rtanh_array(void) { rtanh_d_array(X, Y, NE); }
__attribute__((noinline)) static void k_rtanh_store_f(void) { rtanh_d_store_f(X, Z, NE); }
__attribute__((noinline)) static void k_libm_tanh(void) { for (int i = 0; i < NE; i++) Y[i] = tanh(X[i]); }

int main(int argc, char **argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : 21;
  if (rounds < 1) rounds = 1;
  if (rounds > RMAXR) rounds = RMAXR;
  uint64_t s = 0x2545F4914F6CDD1DULL;  // this file's own generator state
  for (int i = 0; i < NE; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; X[i] = ((double)(s >> 11) / 9007199254740992.0 - 0.5) * 12; }
  struct { const char *name; void (*f)(void); } K[] = {
    {"MLP step rtanh (act + Y + float z)", k_mlp_rtanh}, {"MLP step relu", k_mlp_relu}, {"MLP step rsilu", k_mlp_rsilu},
    {"MLP step qsilu", k_mlp_qsilu}, {"rtanh_d scalar loop", k_rtanh_scalar}, {"rtanh_d_array", k_rtanh_array},
    {"rtanh_d_store_f", k_rtanh_store_f}, {"[reference] libm tanh scalar loop", k_libm_tanh}};
  const int nk = sizeof(K) / sizeof(K[0]);
  static double t[16][RMAXR];
  for (int k = 0; k < nk; k++) K[k].f();  // warm up
  for (int r = 0; r < rounds; r++)
    for (int j = 0; j < nk; j++) {
      const int k = (j + r) % nk;
      K[k].f();
      const double t0 = now();
      for (int q = 0; q < REPS; q++) K[k].f();
      t[k][r] = (now() - t0) / ((double)REPS * NE) * 1e9;
      sink += Y[r] + Z[r];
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
