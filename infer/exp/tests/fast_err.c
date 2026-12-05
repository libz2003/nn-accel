// fast_err.c -- records the fast path's double-double s + yl (and kd) for inputs |x| <= 708, for tests/fast_err.py.
// usage: fast_err inputs.bin stride out.bin   (every stride-th input; out: records of 4 doubles x, s, yl, kd)
#define CREXP_TEST_HOOKS
#include <stdio.h>
#include <stdlib.h>
#include "../c/crexp.h"
int main(int argc, char **argv) {
  if (argc < 4) return 2;
  FILE *f = fopen(argv[1], "rb");
  fseek(f, 0, SEEK_END);
  const size_t n = (size_t)ftell(f) / 8;
  fseek(f, 0, SEEK_SET);
  double *x = (double *)malloc(8 * n);
  if (fread(x, 8, n, f) != n) return 2;
  fclose(f);
  const size_t stride = (size_t)atol(argv[2]);
  FILE *o = fopen(argv[3], "wb");
  size_t m = 0;
  for (size_t i = 0; i < n; i += stride) {
    if (!(fabs(x[i]) <= CREXP__FAST_LIM)) continue;
    (void)crexp(x[i]);
    const double rec[4] = {x[i], crexp__hook[0], crexp__hook[1], crexp__hook[2]};
    fwrite(rec, 8, 4, o);
    m++;
  }
  fclose(o);
  printf("{\"records\": %zu, \"fma\": %d}\n", m, CREXP_FMA);
  return 0;
}
