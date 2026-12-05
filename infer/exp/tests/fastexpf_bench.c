// fastexpf_bench.c -- ns per element of fastexpf (NEON fastexpf_f4, fastexpf_array, scalar, portable) against crexp
// rounded to float32 (crexp_d2 on both halves, as the float32 prototype's expf4_crexp) and the system libm expf.
// L1-resident arrays of 4096 float32 inputs, three input sets. R rounds (default 31); in each round every kernel runs once
// (the starting kernel rotates), timed with the thread's CPU time; reports per kernel the median and best round, and the
// paired ratio fastexpf_f4 / crexp-float32 of the same round (median, min, max). The worst round is reported too (max_ns).
// usage: fastexpf_bench [rounds]   (JSON on stdout). Build: clang -std=c11 -O3 -mcpu=native -ffp-contract=off ... -lm
// Timing only on a quiet machine.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../c/crexp.h"
#include "../c/fastexpf.h"

#define NE 4096
#define RMAXR 101
#define REP 64
static float X[NE], Y[NE];
static volatile float sink;
static double tcpu(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double median(const double *a, int n) {
  double b[RMAXR];
  for (int i = 0; i < n; i++) b[i] = a[i];
  qsort(b, (size_t)n, sizeof(double), cmpd);
  return n % 2 ? b[n / 2] : 0.5 * (b[n / 2 - 1] + b[n / 2]);
}

__attribute__((noinline)) static void k_scalar(void) { for (int i = 0; i < NE; i++) Y[i] = fastexpf(X[i]); }
__attribute__((noinline)) static void k_portable(void) { for (int i = 0; i < NE; i++) Y[i] = fastexpf_portable(X[i]); }
__attribute__((noinline)) static void k_array(void) { fastexpf_array(X, Y, NE); }
__attribute__((noinline)) static void k_libm(void) { for (int i = 0; i < NE; i++) Y[i] = expf(X[i]); }
#if FASTEXPF_NEON
__attribute__((noinline)) static void k_f4(void) { for (int i = 0; i < NE; i += 4) vst1q_f32(Y + i, fastexpf_f4(vld1q_f32(X + i))); }
__attribute__((noinline)) static void k_crexp_f32(void) {
  for (int i = 0; i < NE; i += 4) {
    const float32x4_t x = vld1q_f32(X + i);
    const float64x2_t a = crexp_d2(vcvt_f64_f32(vget_low_f32(x))), b = crexp_d2(vcvt_high_f64_f32(x));
    vst1q_f32(Y + i, vcombine_f32(vcvt_f32_f64(a), vcvt_f32_f64(b)));
  }
}
#else
__attribute__((noinline)) static void k_f4(void) { k_array(); }
__attribute__((noinline)) static void k_crexp_f32(void) { for (int i = 0; i < NE; i++) Y[i] = (float)crexp((double)X[i]); }
#endif

__attribute__((noinline)) static void k_crexp_scalar(void) { for (int i = 0; i < NE; i++) Y[i] = (float)crexp((double)X[i]); }

typedef struct { const char *name; void (*f)(void); } Kernel;
static const Kernel KS[] = {{"fastexpf_f4 (NEON loop)", k_f4}, {"fastexpf_array", k_array}, {"fastexpf (scalar loop)", k_scalar},
                            {"fastexpf_portable (scalar, no fma)", k_portable}, {"crexp -> float32 (crexp_d2 x 2)", k_crexp_f32},
                            {"libm expf (scalar)", k_libm}, {"crexp -> float32 (scalar loop)", k_crexp_scalar}};
#define NK ((int)(sizeof KS / sizeof KS[0]))

int main(int argc, char **argv) {
  int R = argc > 1 ? atoi(argv[1]) : 31;
  if (R < 1) R = 1;
  if (R > RMAXR) R = RMAXR;
  static const struct { const char *name; double lo, hi; } SETS[] = {{"softmax [-20, 0]", -20, 0}, {"[-87, 88]", -87, 88}, {"[-1, 1]", -1, 1}};
  double la0[1] = {-1}, la1[1] = {-1};
  getloadavg(la0, 1);
  printf("{\"rounds\": %d, \"elements\": %d, \"reps_per_round\": %d, \"neon\": %d, \"selftest_bad\": %d, \"load1_before\": %.2f, \"sets\": {", R, NE, REP, FASTEXPF_NEON, fastexpf_selftest(), la0[0]);
  for (int s = 0; s < 3; s++) {
    uint64_t st = 0x9E3779B97F4A7C15ull + (uint64_t)s;
    for (int i = 0; i < NE; i++) {
      st ^= st << 13; st ^= st >> 7; st ^= st << 17;
      X[i] = (float)(SETS[s].lo + (SETS[s].hi - SETS[s].lo) * ((double)(st >> 11) / 9007199254740992.0));
    }
    double t[NK][RMAXR], ratio[RMAXR];
    for (int k = 0; k < NK; k++) KS[k].f(); // warm up
    for (int r = 0; r < R; r++) {
      for (int j = 0; j < NK; j++) {
        const int k = (j + r) % NK;
        const double t0 = tcpu();
        for (int rep = 0; rep < REP; rep++) { KS[k].f(); sink = Y[rep]; }
        t[k][r] = (tcpu() - t0) / ((double)REP * NE);
      }
      ratio[r] = t[0][r] / t[4][r];
    }
    printf("%s\"%s\": {", s ? ", " : "", SETS[s].name);
    for (int k = 0; k < NK; k++) {
      double best = t[k][0];
      for (int r = 1; r < R; r++) best = t[k][r] < best ? t[k][r] : best;
      double worst = t[k][0];
      for (int r = 1; r < R; r++) worst = t[k][r] > worst ? t[k][r] : worst;
      printf("%s\"%s\": {\"median_ns\": %.3f, \"best_ns\": %.3f, \"max_ns\": %.3f}", k ? ", " : "", KS[k].name, median(t[k], R), best, worst);
    }
    double lo = ratio[0], hi = ratio[0];
    for (int r = 1; r < R; r++) { lo = ratio[r] < lo ? ratio[r] : lo; hi = ratio[r] > hi ? ratio[r] : hi; }
    printf(", \"paired_ratio_f4_over_crexp_f32\": {\"median\": %.3f, \"min\": %.3f, \"max\": %.3f}}", median(ratio, R), lo, hi);
  }
  getloadavg(la1, 1);
  printf("}, \"load1_after\": %.2f}\n", la1[0]);
  return 0;
}
