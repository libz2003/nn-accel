/* proto_identity.c — rtanh.h against the prototype the design stage verified (variant B1 of tanhx.h, stage D2/K of the tanh design;
 * not part of this library: compiled with -I <prototype dir> -I <rsilu/c>), bit for bit, on a file of doubles or on every float32 in a
 * bit range. Compared per input: rtanh_d vs tanhx_b1_d; rtanh_d_array (NEON pairs + tail) vs tanhx_b1_d_array; rtanh_d_store_f vs the
 * prototype's MLP step z (tanhx_b1_mlp) and vs (float)tanhx_b1_d. NaN outputs compare as a class, every other output bit for bit.
 *   proto_identity file IN.f64          proto_identity f32 LOBITS HIBITS        -> one JSON line of counts */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../c/rtanh.h"
#include "tanhx.h"

static int same_d(double p, double q) {
  uint64_t a, b; memcpy(&a, &p, 8); memcpy(&b, &q, 8);
  const int na = p != p, nb = q != q;
  return na || nb ? na && nb : a == b;
}
static int same_f(float p, float q) {
  uint32_t a, b; memcpy(&a, &p, 4); memcpy(&b, &q, 4);
  const int na = p != p, nb = q != q;
  return na || nb ? na && nb : a == b;
}

#define CH (1u << 20)
int main(int argc, char **argv) {
  FILE *f = NULL; uint64_t lo = 0, hi = 0, cur = 0; int mode;
  if (argc == 3 && !strcmp(argv[1], "file")) { f = fopen(argv[2], "rb"); if (!f) { perror("open"); return 1; } mode = 0; }
  else if (argc == 4 && !strcmp(argv[1], "f32")) { lo = strtoull(argv[2], NULL, 0); hi = strtoull(argv[3], NULL, 0); cur = lo; mode = 1; }
  else { fprintf(stderr, "usage: proto_identity file IN.f64 | f32 LO HI\n"); return 2; }
  double *x = malloc(CH * 8), *ya = malloc(CH * 8), *yb = malloc(CH * 8), *Y = malloc(CH * 8);
  float *za = malloc(CH * 4), *zb = malloc(CH * 4);
  uint64_t n = 0, d_scalar = 0, d_array = 0, d_store_vs_mlp = 0, d_store_vs_scalar = 0, d_mlp_Y = 0, nan_out = 0;
  for (;;) {
    size_t m = 0;
    if (mode == 0) m = fread(x, 8, CH, f);
    else while (m < CH && cur < hi) { const uint32_t u = (uint32_t)cur++; float v; memcpy(&v, &u, 4); x[m++] = (double)v; }
    if (!m) break;
    for (size_t i = 0; i < m; i++) { const double a = rtanh_d(x[i]), b = tanhx_b1_d(x[i]); d_scalar += !same_d(a, b); nan_out += a != a; }
    rtanh_d_array(x, ya, m); tanhx_b1_d_array(x, yb, m);
    for (size_t i = 0; i < m; i++) d_array += !same_d(ya[i], yb[i]);
    rtanh_d_store_f(x, za, m);
    memcpy(Y, x, m * 8); tanhx_b1_mlp(Y, zb, m);
    for (size_t i = 0; i < m; i++) {
      d_store_vs_mlp += !same_f(za[i], zb[i]);
      d_store_vs_scalar += !same_f(za[i], (float)tanhx_b1_d(x[i]));
      d_mlp_Y += !same_d(Y[i], ya[i]);
    }
    n += m;
  }
  printf("{\"n\": %llu, \"neon\": %d, \"barrier\": %d, \"diff_scalar\": %llu, \"diff_array\": %llu, \"diff_store_f_vs_proto_mlp_z\": %llu, "
         "\"diff_store_f_vs_f32_proto_scalar\": %llu, \"diff_proto_mlp_Y_vs_array\": %llu, \"nan_outputs\": %llu}\n",
         (unsigned long long)n, RSILU_NEON, RSILU_BARRIER, (unsigned long long)d_scalar, (unsigned long long)d_array,
         (unsigned long long)d_store_vs_mlp, (unsigned long long)d_store_vs_scalar, (unsigned long long)d_mlp_Y, (unsigned long long)nan_out);
  return 0;
}
