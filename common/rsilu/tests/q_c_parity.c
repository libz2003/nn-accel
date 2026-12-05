// q_c_parity.c — runs every qsilu.h entry point on tests/build/q_inputs.bin and writes the outputs (see C_KINDS in q_compare_parity.py).
// usage: q_c_parity <q_inputs.bin> <out.bin>   (out may be /dev/stdout: q_run_parity.sh pipes it into q_compare_variant.py)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../c/qsilu.h"

static uint64_t rs = 0x243F6A8885A308D3ULL;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

static void put(FILE *f, const void *p, size_t sz, size_t n) { if (fwrite(p, sz, n, f) != n) { perror("fwrite"); exit(1); } }

int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: %s in.bin out.bin\n", argv[0]); return 2; }
  FILE *fi = fopen(argv[1], "rb");
  int64_t n64;
  if (!fi || fread(&n64, 8, 1, fi) != 1) { perror("read"); return 1; }
  const size_t n = (size_t)n64;
  double *x = (double *)malloc(n * 8), *b = (double *)malloc(n * 8), *yd = (double *)malloc(n * 8);
  float *xf = (float *)malloc(n * 4), *bf = (float *)malloc(n * 4), *yf = (float *)malloc(n * 4);
  if (fread(x, 8, n, fi) != n || fread(b, 8, n, fi) != n) { perror("read"); return 1; }
  fclose(fi);
  for (size_t i = 0; i < n; i++) { xf[i] = (float)x[i]; bf[i] = (float)b[i]; }
  FILE *fo = fopen(argv[2], "wb");
  // chunk lengths 1..13 (tails and misaligned starts for the array helpers)
  size_t *cl = (size_t *)malloc(n * sizeof(size_t)), nc = 0;
  for (size_t i = 0; i < n;) { size_t c = 1 + rnd() % 13; if (i + c > n) c = n - i; cl[nc++] = c; i += c; }

  // 0 d_scalar
  for (size_t i = 0; i < n; i++) yd[i] = qsilu_d(x[i]);
  put(fo, yd, 8, n);
#if RSILU_NEON
  // 1, 2 d2 lane 0 / lane 1 (other lane = random input)
  for (size_t i = 0; i < n; i++) { const double o = x[rnd() % n]; double v[2] = {x[i], o}; float64x2_t r = qsilu_d2(vld1q_f64(v)); yd[i] = vgetq_lane_f64(r, 0); }
  put(fo, yd, 8, n);
  for (size_t i = 0; i < n; i++) { const double o = x[rnd() % n]; double v[2] = {o, x[i]}; float64x2_t r = qsilu_d2(vld1q_f64(v)); yd[i] = vgetq_lane_f64(r, 1); }
  put(fo, yd, 8, n);
#else
  for (int k = 0; k < 2; k++) { for (size_t i = 0; i < n; i++) yd[i] = qsilu_d(x[i]); put(fo, yd, 8, n); }
#endif
  // 3 d_array (chunks)
  { size_t i = 0; for (size_t c = 0; c < nc; c++) { qsilu_d_array(x + i, yd + i, cl[c]); i += cl[c]; } put(fo, yd, 8, n); }
  // 4 d_store_f
  { size_t i = 0; for (size_t c = 0; c < nc; c++) { qsilu_d_store_f(x + i, yf + i, cl[c]); i += cl[c]; } put(fo, yf, 4, n); }
  // 5 deriv
  for (size_t i = 0; i < n; i++) yd[i] = qsilu_d_deriv(x[i]);
  put(fo, yd, 8, n);
  // 6 f_scalar
  for (size_t i = 0; i < n; i++) yf[i] = qsilu_f(xf[i]);
  put(fo, yf, 4, n);
  // 7..10 f4 lanes 0..3
  for (int L = 0; L < 4; L++) {
#if RSILU_NEON
    for (size_t i = 0; i < n; i++) {
      float v[4]; for (int k = 0; k < 4; k++) v[k] = xf[rnd() % n];
      v[L] = xf[i];
      float out[4]; vst1q_f32(out, qsilu_f4(vld1q_f32(v)));
      yf[i] = out[L];
    }
#else
    for (size_t i = 0; i < n; i++) yf[i] = qsilu_f(xf[i]);
#endif
    put(fo, yf, 4, n);
  }
  // 11 f_array
  { size_t i = 0; for (size_t c = 0; c < nc; c++) { qsilu_f_array(xf + i, yf + i, cl[c]); i += cl[c]; } put(fo, yf, 4, n); }
  // 12 gate_d, 13 gate_f, 14 gate_ff
  { size_t i = 0; for (size_t c = 0; c < nc; c++) { qswiglu_d_gate(x + i, b + i, yf + i, cl[c]); i += cl[c]; } put(fo, yf, 4, n); }
  { size_t i = 0; for (size_t c = 0; c < nc; c++) { qswiglu_f_gate(x + i, b + i, yf + i, cl[c]); i += cl[c]; } put(fo, yf, 4, n); }
  { size_t i = 0; for (size_t c = 0; c < nc; c++) { qswiglu_ff_gate(xf + i, bf + i, yf + i, cl[c]); i += cl[c]; } put(fo, yf, 4, n); }
  // 15 in-place f_array (y == x) and 16 in-place d_array, whole array at once
  memcpy(yf, xf, n * 4); qsilu_f_array(yf, yf, n); put(fo, yf, 4, n);
  memcpy(yd, x, n * 8); qsilu_d_array(yd, yd, n); put(fo, yd, 8, n);
  // 17 in-place float gate (h == a), whole array at once
  memcpy(yf, xf, n * 4); qswiglu_ff_gate(yf, bf, yf, n); put(fo, yf, 4, n);
  fclose(fo);
  fprintf(stderr, "q_c_parity: n=%zu chunks=%zu neon=%d barrier=%d\n", n, nc, RSILU_NEON, RSILU_BARRIER);
  return 0;
}
