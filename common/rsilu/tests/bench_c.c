// bench_c.c — (g) ns per element of the rsilu.h kernels (L1-resident arrays of 4096, best of R rounds). usage: bench_c <rounds>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../c/rsilu.h"

#define NE 4096
static double X[NE], B[NE], Y[NE];
static float XF[NE], BF[NE], YF[NE], H[NE];
static volatile double sink;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

__attribute__((noinline)) static void k_d_scalar(void) { for (int i = 0; i < NE; i++) Y[i] = rsilu_d(X[i]); }
__attribute__((noinline)) static void k_d_array(void) { rsilu_d_array(X, Y, NE); }
__attribute__((noinline)) static void k_d_store_f(void) { rsilu_d_store_f(X, YF, NE); }
__attribute__((noinline)) static void k_f_scalar(void) { for (int i = 0; i < NE; i++) YF[i] = rsilu_f(XF[i]); }
__attribute__((noinline)) static void k_f_array(void) { rsilu_f_array(XF, YF, NE); }
__attribute__((noinline)) static void k_gate_d(void) { rswiglu_d_gate(X, B, H, NE); }
__attribute__((noinline)) static void k_gate_f(void) { rswiglu_f_gate(X, B, H, NE); }
__attribute__((noinline)) static void k_gate_ff(void) { rswiglu_ff_gate(XF, BF, H, NE); }
__attribute__((noinline)) static void k_deriv(void) { for (int i = 0; i < NE; i++) Y[i] = rsilu_d_deriv(X[i]); }

int main(int argc, char **argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : 7;
  uint64_t s = 88172645463325252ULL;
  for (int i = 0; i < NE; i++) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    X[i] = ((double)(s >> 11) / 9007199254740992.0 - 0.5) * 12; B[i] = X[(i * 7) % NE] * 0.3 + 0.1;
    XF[i] = (float)X[i]; BF[i] = (float)B[i];
  }
  struct { const char *name; void (*f)(void); } K[] = {
    {"rsilu_d scalar", k_d_scalar}, {"rsilu_d_array (rsilu_d2, NEON 2 lanes)", k_d_array}, {"rsilu_d_store_f", k_d_store_f},
    {"rsilu_f scalar", k_f_scalar}, {"rsilu_f_array (rsilu_f4, NEON 4 lanes)", k_f_array},
    {"rswiglu_d_gate", k_gate_d}, {"rswiglu_f_gate", k_gate_f}, {"rswiglu_ff_gate", k_gate_ff}, {"rsilu_d_deriv scalar", k_deriv}};
  const int nk = sizeof(K) / sizeof(K[0]);
  double best[16];
  for (int k = 0; k < nk; k++) best[k] = 1e30;
  for (int r = 0; r < rounds; r++)
    for (int k = 0; k < nk; k++) {
      int reps = 2000;
      K[k].f();
      double t0 = now();
      for (int q = 0; q < reps; q++) K[k].f();
      double ns = (now() - t0) / ((double)reps * NE) * 1e9;
      if (ns < best[k]) best[k] = ns;
      sink += Y[r] + YF[r] + H[r];
    }
  printf("{\"neon\": %d, \"barrier\": %d, \"ns_per_element_best_of_rounds\": {", RSILU_NEON, RSILU_BARRIER);
  for (int k = 0; k < nk; k++) printf("%s\"%s\": %.3f", k ? ", " : "", K[k].name, best[k]);
  printf("}}\n");
  return 0;
}
