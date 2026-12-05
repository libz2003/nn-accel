// bench_c.c -- ns per element of crexp (scalar, crexp_d2, crexp_array) against the fdlibm port used by the native addon
// before 2026-11-03 (runs/native-fwd/src/fdlibm_exp.h: nf_exp, nf_exp2; only compiled into this test program) and the
// system libm exp. Also the accurate path alone (ns per call). L1-resident arrays of 4096 inputs.
// R rounds (default 15); in each round every kernel runs once (the starting kernel rotates), timed with the thread's CPU
// time. Reports per kernel the best and the median round, and the paired ratios crexp / nf_exp and crexp_d2 / nf_exp2
// of the same round (median, min, max): a ratio measured within one round is far less sensitive to the machine's load
// than two separately measured times. usage: bench_c [rounds]   (JSON on stdout)
// Build: -DNF_EXP_H='"path/to/fdlibm_exp.h"' to include the fdlibm port (skipped otherwise).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../c/crexp.h"
#ifdef NF_EXP_H
#include NF_EXP_H
#define HAVE_NF 1
#else
#define HAVE_NF 0
#endif

#define NE 4096
#define RMAXR 63
static double X[NE], Y[NE];
static volatile double sink;
static double tcpu(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double median(const double *a, int n) {
  double b[RMAXR];
  for (int i = 0; i < n; i++) b[i] = a[i];
  qsort(b, n, sizeof(double), cmpd);
  return n % 2 ? b[n / 2] : 0.5 * (b[n / 2 - 1] + b[n / 2]);
}
static double vmin(const double *a, int n) { double m = a[0]; for (int i = 1; i < n; i++) m = a[i] < m ? a[i] : m; return m; }
static double vmax(const double *a, int n) { double m = a[0]; for (int i = 1; i < n; i++) m = a[i] > m ? a[i] : m; return m; }

__attribute__((noinline)) static void k_scalar(void) { for (int i = 0; i < NE; i++) Y[i] = crexp(X[i]); }
__attribute__((noinline)) static void k_array(void) { crexp_array(X, Y, NE); }
__attribute__((noinline)) static void k_libm(void) { for (int i = 0; i < NE; i++) Y[i] = exp(X[i]); }
__attribute__((noinline)) static void k_acc(void) { for (int i = 0; i < NE; i++) Y[i] = crexp__accurate(X[i]); }
#if CREXP_NEON
__attribute__((noinline)) static void k_d2(void) { for (int i = 0; i < NE; i += 2) vst1q_f64(Y + i, crexp_d2(vld1q_f64(X + i))); }
#endif
#if HAVE_NF
__attribute__((noinline)) static void k_nf(void) { for (int i = 0; i < NE; i++) Y[i] = nf_exp(X[i]); }
__attribute__((noinline)) static void k_nf2(void) { for (int i = 0; i < NE; i += 2) vst1q_f64(Y + i, nf_exp2(vld1q_f64(X + i))); }
#endif

int main(int argc, char **argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : 15;
  if (rounds < 1) rounds = 1;
  if (rounds > RMAXR) rounds = RMAXR;
  struct { const char *name; void (*f)(void); } K[9];
  int nk = 0, i_s = -1, i_d2 = -1, i_nf = -1, i_nf2 = -1;
  i_s = nk; K[nk].name = "crexp (scalar loop)"; K[nk++].f = k_scalar;
#if CREXP_NEON
  i_d2 = nk; K[nk].name = "crexp_d2 (NEON, per element)"; K[nk++].f = k_d2;
#endif
  K[nk].name = "crexp_array"; K[nk++].f = k_array;
#if HAVE_NF
  i_nf = nk; K[nk].name = "nf_exp (fdlibm port, scalar loop)"; K[nk++].f = k_nf;
  i_nf2 = nk; K[nk].name = "nf_exp2 (fdlibm port, NEON, per element)"; K[nk++].f = k_nf2;
#endif
  K[nk].name = "libm exp (scalar loop)"; K[nk++].f = k_libm;
  K[nk].name = "accurate path alone (crexp__accurate)"; K[nk++].f = k_acc;
  const struct { const char *name; double lo, hi; } D[] = {{"softmax [-50, 0]", -50, 0}, {"[-1, 1]", -1, 1}, {"[-708, 708]", -708, 708}};
  printf("{\"neon\": %d, \"fma\": %d, \"have_fdlibm_port\": %d, \"rounds\": %d, \"clock\": \"thread CPU time\", \"distributions\": {",
         CREXP_NEON, CREXP_FMA, HAVE_NF, rounds);
  for (int d = 0; d < 3; d++) {
    uint64_t s = 88172645463325252ULL + (uint64_t)d;
    for (int i = 0; i < NE; i++) {
      s ^= s << 13; s ^= s >> 7; s ^= s << 17;
      X[i] = D[d].lo + (D[d].hi - D[d].lo) * ((double)(s >> 11) / 9007199254740992.0);
    }
    double t[9][RMAXR];
    for (int r = 0; r < rounds; r++)
      for (int k0 = 0; k0 < nk; k0++) {
        const int k = (k0 + r) % nk;
        const int reps = K[k].f == k_acc ? 3 : 300;
        K[k].f();
        const double t0 = tcpu();
        for (int q = 0; q < reps; q++) K[k].f();
        t[k][r] = (tcpu() - t0) / ((double)reps * NE);
        sink += Y[r];
      }
    printf("%s\"%s\": {\"ns_per_element\": {", d ? ", " : "", D[d].name);
    for (int k = 0; k < nk; k++)
      printf("%s\"%s\": {\"median\": %.3f, \"best\": %.3f}", k ? ", " : "", K[k].name, median(t[k], rounds), vmin(t[k], rounds));
    printf("}, \"paired_ratio_crexp_over_fdlibm\": {");
    const int pairs[2][2] = {{i_s, i_nf}, {i_d2, i_nf2}};
    const char *pn[2] = {"scalar: crexp / nf_exp", "NEON: crexp_d2 / nf_exp2"};
    int first = 1;
    for (int p = 0; p < 2; p++) {
      if (pairs[p][0] < 0 || pairs[p][1] < 0) continue;
      double q[RMAXR];
      for (int r = 0; r < rounds; r++) q[r] = t[pairs[p][0]][r] / t[pairs[p][1]][r];
      printf("%s\"%s\": {\"median\": %.3f, \"min\": %.3f, \"max\": %.3f}", first ? "" : ", ", pn[p], median(q, rounds), vmin(q, rounds), vmax(q, rounds));
      first = 0;
    }
    printf("}}");
  }
  printf("}}\n");
  return 0;
}
