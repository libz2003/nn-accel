/* mono_dbl.c -- proof item 6 (measurement part): drops of the double function t = RT_D(x) along CONSECUTIVE doubles.
 * For each window start x0 (arguments, hexfloat or decimal) it walks N consecutive doubles upward from x0 (stopping after c
 * if the window reaches it) and counts drops t(x_{i+1}) < t(x_i), the largest drop in absolute terms and in units of the
 * spacing of doubles just below the larger value ("ulps"), and the same for z = (float)t (expected: 0 drops, see item 5).
 * usage: mono_dbl N x0 [x0 ...]   -> one JSON line per window */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "rt_fn.h"

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: mono_dbl N x0 [x0 ...]\n"); return 2; }
  uint64_t fp;
  if (!rt_fpcr_ok(&fp)) { fprintf(stderr, "FPCR not in the model\n"); return 2; }
  const uint64_t N = strtoull(argv[1], 0, 0);
  for (int a = 2; a < argc; a++) {
    double x = strtod(argv[a], 0);
    const double x0 = x;
    double prev = RT_D(x);
    float zprev = (float)prev;
    uint64_t drops = 0, zdrops = 0, steps = 0;
    double maxd = 0, maxd_x = 0, maxu = 0, maxu_x = 0;
    for (uint64_t i = 0; i < N; i++) {
      x = nextafter(x, INFINITY);
      const double t = RT_D(x);
      const float z = (float)t;
      steps++;
      if (t < prev) {
        drops++;
        const double d = prev - t, sp = prev - nextafter(prev, 0.0), du = d / sp;
        if (d > maxd) { maxd = d; maxd_x = x; }
        if (du > maxu) { maxu = du; maxu_x = x; }
      }
      if (z < zprev) zdrops++;
      prev = t; zprev = z;
    }
    printf("{\"fn\": \"%s\", \"x0\": \"%a\", \"x0_dec\": %.17g, \"x_end\": %.17g, \"steps\": %llu, \"drops\": %llu, \"max_drop\": %.6g, "
           "\"max_drop_x\": %.17g, \"max_drop_ulps\": %.6g, \"max_drop_ulps_x\": %.17g, \"z_drops\": %llu}\n",
           RT_NAME, x0, x0, x, (unsigned long long)steps, (unsigned long long)drops, maxd, maxd_x, maxu, maxu_x, (unsigned long long)zdrops);
    fflush(stdout);
  }
  return 0;
}
