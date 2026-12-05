// accurate_rate.c -- how often crexp needs its accurate path, on random inputs from several distributions (xorshift,
// uniform doubles; "logits": x = z_i - max_j z_j for groups of 64 Gaussian logits, sigma 4). usage: accurate_rate <n_millions>
#define CREXP_STATS
#include <stdio.h>
#include <stdlib.h>
#include "../c/crexp.h"

static uint64_t s = 0x9E3779B97F4A7C15ull;
static double u01(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (double)(s >> 11) / 9007199254740992.0; }
static double gauss(void) { /* Box-Muller (libm log/cos/sqrt; only generates inputs) */
  const double a = u01() + 1e-300, b = u01();
  return sqrt(-2 * log(a)) * cos(6.283185307179586 * b);
}

int main(int argc, char **argv) {
  const long long M = (argc > 1 ? atoll(argv[1]) : 100) * 1000000LL;
  const struct { const char *name; double lo, hi; } D[] = {{"uniform [-50, 0]", -50, 0}, {"uniform [-1, 0]", -1, 0}, {"uniform [-708, 708]", -708, 708}};
  volatile double sink = 0;
  printf("{\"fma\": %d, \"calls_per_set\": %lld, \"sets\": {", CREXP_FMA, M);
  for (int d = 0; d < 4; d++) {
    memset(crexp_stats, 0, sizeof(crexp_stats));
    double z[64];
    for (long long i = 0; i < M; i++) {
      double x;
      if (d < 3) x = D[d].lo + (D[d].hi - D[d].lo) * u01();
      else {
        if (i % 64 == 0) {
          double mx = -1e300;
          for (int k = 0; k < 64; k++) { z[k] = 4 * gauss(); if (z[k] > mx) mx = z[k]; }
          for (int k = 0; k < 64; k++) z[k] -= mx;
        }
        x = z[i % 64];
      }
      sink += crexp(x);
    }
    printf("%s\"%s\": {\"slow\": %llu, \"accurate\": %llu, \"level2\": %llu, \"rate\": %.3e}", d ? ", " : "", d < 3 ? D[d].name : "logits z - max z (sigma 4)",
           crexp_stats[0], crexp_stats[1], crexp_stats[2], (double)crexp_stats[1] / (double)M);
  }
  printf("}}\n");
  return 0;
}
