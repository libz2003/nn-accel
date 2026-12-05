/* measure_f32.c -- MEASUREMENT (not a proof) next to item 4: the largest relative error and the largest error in ulps of
 * the exact value (ulp of v in [2^(e-1), 2^e) = 2^(e-53)) of t = RT_D(x) against MPFR's tanh at 128 bits, over the float32
 * bit patterns [LO, HI) taken as double inputs (finite, nonzero; NaN / inf / 0 are skipped).
 * Default range of p5/p4 drivers: F = every float32 in [2^-29, 32) = patterns [0x31000000, 0x42000000).
 * usage: measure_f32 LO HI   -> one JSON line. Needs MPFR (build_c.sh with MPFR_PREFIX). */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <mpfr.h>
#include "rt_fn.h"

int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: measure_f32 LO HI\n"); return 2; }
  uint64_t fp;
  if (!rt_fpcr_ok(&fp)) { fprintf(stderr, "FPCR not in the model\n"); return 2; }
  const uint64_t lo = strtoull(argv[1], 0, 0), hi = strtoull(argv[2], 0, 0);
  mpfr_t X, T, D;
  mpfr_inits2(128, X, T, D, (mpfr_ptr)0);
  double maxrel = 0, maxrel_x = 0, maxulp = 0, maxulp_x = 0, sumulp = 0;
  uint64_t n = 0, over1 = 0;
  for (uint64_t u = lo; u < hi; u++) {
    const float f = rt_float((uint32_t)u);
    if (isnan(f) || isinf(f) || f == 0) continue;
    const double x = (double)f, t = RT_D(x);
    mpfr_set_d(X, x, MPFR_RNDN);
    mpfr_tanh(T, X, MPFR_RNDN);
    mpfr_set_d(D, t, MPFR_RNDN);
    mpfr_sub(D, D, T, MPFR_RNDN);
    mpfr_abs(D, D, MPFR_RNDN);
    const double err = mpfr_get_d(D, MPFR_RNDN);
    const long e = mpfr_get_exp(T);                      /* |T| in [2^(e-1), 2^e) */
    const double ulp = ldexp(1.0, (int)(e - 53));
    mpfr_div(D, D, T, MPFR_RNDN);
    const double rel = fabs(mpfr_get_d(D, MPFR_RNDN));
    const double eu = err / ulp;
    n++;
    sumulp += eu;
    if (eu > 1.0) over1++;
    if (rel > maxrel) { maxrel = rel; maxrel_x = x; }
    if (eu > maxulp) { maxulp = eu; maxulp_x = x; }
  }
  printf("{\"fn\": \"%s\", \"lo\": %llu, \"hi\": %llu, \"n\": %llu, \"max_rel\": %.6g, \"max_rel_x\": %.17g, \"max_ulp\": %.6g, "
         "\"max_ulp_x\": %.17g, \"sum_ulp\": %.10g, \"n_over_1ulp\": %llu}\n",
         RT_NAME, (unsigned long long)lo, (unsigned long long)hi, (unsigned long long)n, maxrel, maxrel_x, maxulp, maxulp_x, sumulp,
         (unsigned long long)over1);
  mpfr_clears(X, T, D, (mpfr_ptr)0);
  return 0;
}
