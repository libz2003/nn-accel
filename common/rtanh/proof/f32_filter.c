/* f32_filter.c -- proof item 5 (the C part): every float32 bit pattern u in [lo, hi) as a double input x = (double)f.
 *
 * For each u it computes t = RT_D(x) and z = (float)t (the library's store), and decides whether z is the correctly rounded
 * float32 tanh(x) WITHOUT a high-precision tanh where it can:
 *   NaN f:     z must be a NaN;   f = +-inf: z must be +-1 (= tanh(+-inf));   f = +-0: z must have the bits of f.
 *   otherwise: the proven total bound B (argument, a hexfloat) gives |t - tanh(x)| <= B |tanh(x)|, so
 *              tanh(x) lies in [|t|/(1+B), |t|/(1-B)] (sign of t = sign of x). The program widens this to
 *              [lo, hi] = [|t| - |t| Bf, min(|t| + |t| Bf, 1)] with Bf = 2B + 4u (u = 2^-53), which contains that interval
 *              even after the two roundings of each computation: computed lo <= |t| (1 - Bf (1-u)) (1+u) <= |t|/(1+B) and
 *              computed hi >= |t| (1 + Bf (1-u)) (1-u) >= |t|/(1-B) hold for Bf = 2B + 4u and 0 < B < 1e-10; the cap 1 is
 *              valid because |tanh x| < 1 for finite x.
 *              Round to nearest float32 is monotone, so RN32(tanh x) lies in [(float)lo, (float)hi] (the conversion
 *              double -> float is IEEE round to nearest). If (float)lo == (float)hi == |z|, then RN32(tanh x) = z: decided.
 *              Otherwise the pattern is UNDECIDED and written to the undecided file for the MPFR step (p5_f32.py).
 * It also records, as by-products:
 *   - scalar = NEON pair: RT_D2 on (x, x') for both lane positions must give the scalar's bits (NEON builds);
 *   - oddness: for patterns with the sign bit clear, RT_D(-x) must be the bits of -RT_D(x);
 *   - monotonicity along consecutive patterns of one sign (item 6): drops of t and of z;
 *   - a deterministic sample (u % 20011 == 0) written with t's bits for the cross-checks of p5_f32.py.
 * usage: f32_filter LO HI B_HEX UNDECIDED_FILE SAMPLE_FILE   (LO, HI as decimal or 0x hex; HI exclusive, <= 2^32)
 * Output: one JSON line on stdout. Exit 0 when nothing failed outright (undecided patterns are not failures). */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "rt_fn.h"

#define CH 4096

int main(int argc, char **argv) {
  if (argc != 6) { fprintf(stderr, "usage: f32_filter LO HI B_HEX UNDECIDED_FILE SAMPLE_FILE\n"); return 2; }
  uint64_t fp;
  if (!rt_fpcr_ok(&fp)) { fprintf(stderr, "FPCR not in the model (round to nearest, FZ = 0): 0x%llx\n", (unsigned long long)fp); return 2; }
  const uint64_t lo = strtoull(argv[1], 0, 0), hi = strtoull(argv[2], 0, 0);
  const double B = strtod(argv[3], 0);
  if (!(B > 0 && B < 1e-10) || hi > (1ull << 32) || lo >= hi) { fprintf(stderr, "bad arguments\n"); return 2; }
  const double Bf = 2.0 * B + 4.0 * 0x1p-53;
  FILE *fu = fopen(argv[4], "wb"), *fs = fopen(argv[5], "wb");
  if (!fu || !fs) { fprintf(stderr, "cannot open output files\n"); return 2; }
  uint64_t n = 0, n_nan = 0, n_nan_bad = 0, n_inf = 0, n_inf_bad = 0, n_zero = 0, n_zero_bad = 0, n_dec = 0, n_und = 0,
           n_dec_sat = 0, n_impossible = 0, n_neon_cmp = 0, n_neon_bad = 0, n_odd = 0, n_odd_bad = 0, n_sample = 0,
           drops = 0, zdrops = 0, n_abs_gt1 = 0;
  double maxdrop = 0, maxdrop_x = 0, maxdrop_ulp = 0, maxdrop_ulp_x = 0;
  double prev_t = NAN; float prev_z = NAN; int prev_valid = 0; uint32_t prev_u = 0;
  static double xs[CH], ts[CH];
  if (lo != 0 && lo != 0x80000000ull) {                 /* the pair across the shard boundary counts here */
    const uint32_t pu = (uint32_t)(lo - 1);
    if (!isnan(rt_float(pu))) { prev_u = pu; prev_t = RT_D((double)rt_float(pu)); prev_z = (float)prev_t; prev_valid = 1; }
  }
  for (uint64_t u0 = lo; u0 < hi; u0 += CH) {
    const size_t m = (size_t)((hi - u0) < CH ? (hi - u0) : CH);
    for (size_t i = 0; i < m; i++) xs[i] = (double)rt_float((uint32_t)(u0 + i));
    for (size_t i = 0; i < m; i++) ts[i] = RT_D(xs[i]);
#if RSILU_NEON
    for (size_t i = 0; i + 1 < m; i += 2) {           /* lane positions 0 and 1, and swapped */
      float64x2_t r = RT_D2(vld1q_f64(xs + i));
      double a[2]; vst1q_f64(a, r);
      const double sw[2] = {xs[i + 1], xs[i]};
      float64x2_t r2 = RT_D2(vld1q_f64(sw));
      double b2[2]; vst1q_f64(b2, r2);
      n_neon_cmp += 4;
      if (rt_bits(a[0]) != rt_bits(ts[i])) n_neon_bad++;
      if (rt_bits(a[1]) != rt_bits(ts[i + 1])) n_neon_bad++;
      if (rt_bits(b2[0]) != rt_bits(ts[i + 1])) n_neon_bad++;
      if (rt_bits(b2[1]) != rt_bits(ts[i])) n_neon_bad++;
    }
#endif
    for (size_t i = 0; i < m; i++) {
      const uint32_t u = (uint32_t)(u0 + i);
      const float f = rt_float(u);
      const double x = xs[i], t = ts[i];
      const float z = (float)t;
      n++;
      if ((u % 20011u) == 0) {
        fwrite(&u, 4, 1, fs); const uint64_t tb = rt_bits(t); fwrite(&tb, 8, 1, fs); n_sample++;
      }
      if (!(u & 0x80000000u)) {                         /* oddness */
        const double tn = RT_D(-x);
        n_odd++;
        if (!(isnan(t) && isnan(tn)) && rt_bits(tn) != (rt_bits(t) ^ 0x8000000000000000ull)) n_odd_bad++;
      }
      if (t > 1.0 || t < -1.0) n_abs_gt1++;
      if (isnan(f)) { n_nan++; if (!isnan(z)) n_nan_bad++; prev_valid = 0; continue; }
      /* monotonicity along consecutive patterns of one sign: x increases with u for u < 2^31, decreases for u >= 2^31 */
      if (prev_valid && ((prev_u ^ u) & 0x80000000u) == 0 && u == prev_u + 1) {
        const int pos = !(u & 0x80000000u);
        const double d = pos ? prev_t - t : t - prev_t;    /* > 0: a drop of the function along increasing x */
        if (d > 0) {
          drops++;
          const double ref = pos ? prev_t : t;            /* the larger value */
          const double sp = ref - nextafter(ref, 0.0);    /* spacing of doubles just below it */
          const double du = d / sp;
          if (d > maxdrop) { maxdrop = d; maxdrop_x = pos ? x : -x; }
          if (du > maxdrop_ulp) { maxdrop_ulp = du; maxdrop_ulp_x = pos ? x : -x; }
        }
        const float dz = pos ? prev_z - z : z - prev_z;
        if (dz > 0) zdrops++;
      }
      prev_t = t; prev_z = z; prev_valid = 1; prev_u = u;
      if (isinf(f)) { n_inf++; if (z != (f > 0 ? 1.0f : -1.0f)) n_inf_bad++; continue; }
      if (f == 0) { n_zero++; if (rt_fbits(z) != u) n_zero_bad++; continue; }
      const double at = fabs(t);
      double l = at - at * Bf, h = at + at * Bf;
      if (h > 1.0) h = 1.0;
      const float zl = (float)l, zh = (float)h, za = fabsf(z);
      if (zl == za && zh == za) { n_dec++; if (za == 1.0f) n_dec_sat++; continue; }
      if (zl == zh) n_impossible++;    /* cannot happen: RN32(l) <= RN32(|t|) <= RN32(h) */
      n_und++;
      fwrite(&u, 4, 1, fu); const uint64_t tb = rt_bits(t); fwrite(&tb, 8, 1, fu);
    }
  }
  fclose(fu); fclose(fs);
  printf("{\"fn\": \"%s\", \"lo\": %llu, \"hi\": %llu, \"B\": \"%a\", \"Bf\": \"%a\", \"fpcr\": \"0x%llx\", \"neon\": %d, \"n\": %llu, "
         "\"nan\": %llu, \"nan_bad\": %llu, \"inf\": %llu, \"inf_bad\": %llu, \"zero\": %llu, \"zero_bad\": %llu, "
         "\"decided\": %llu, \"decided_z_is_1\": %llu, \"undecided\": %llu, \"impossible\": %llu, "
         "\"neon_lane_compares\": %llu, \"neon_mismatch\": %llu, \"odd_checked\": %llu, \"odd_bad\": %llu, \"abs_t_gt_1\": %llu, "
         "\"samples\": %llu, \"t_drops\": %llu, \"t_max_drop\": %.17g, \"t_max_drop_x\": %.17g, \"t_max_drop_ulps\": %.6g, "
         "\"t_max_drop_ulps_x\": %.17g, \"z_drops\": %llu}\n",
         RT_NAME, (unsigned long long)lo, (unsigned long long)hi, B, Bf, (unsigned long long)fp, (int)RSILU_NEON,
         (unsigned long long)n, (unsigned long long)n_nan, (unsigned long long)n_nan_bad, (unsigned long long)n_inf,
         (unsigned long long)n_inf_bad, (unsigned long long)n_zero, (unsigned long long)n_zero_bad, (unsigned long long)n_dec,
         (unsigned long long)n_dec_sat, (unsigned long long)n_und, (unsigned long long)n_impossible,
         (unsigned long long)n_neon_cmp, (unsigned long long)n_neon_bad, (unsigned long long)n_odd, (unsigned long long)n_odd_bad,
         (unsigned long long)n_abs_gt1, (unsigned long long)n_sample, (unsigned long long)drops, maxdrop, maxdrop_x, maxdrop_ulp,
         maxdrop_ulp_x, (unsigned long long)zdrops);
  return (n_nan_bad || n_inf_bad || n_zero_bad || n_impossible || n_neon_bad || n_odd_bad || n_abs_gt1) ? 1 : 0;
}
