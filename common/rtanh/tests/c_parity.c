// c_parity.c — runs every rtanh.h entry point on tests/build/inputs.bin and writes the outputs, kind after kind (see C_KINDS in
// compare_variant.py): 0 rtanh_d; 1, 2 rtanh_d2 lane 0 / lane 1 (the other lane holds a random other input; portable build:
// rtanh_d again); 3 rtanh_d_array over chunks of 1..13 elements (tails, misaligned starts); 4 rtanh_d_store_f over the same
// chunks; 5 rtanh_d_array in place (y == x), whole array; 6 rtanh_d_store_f, whole array.
// usage: c_parity <inputs.bin> <out.bin>   (out may be /dev/stdout: run_parity.sh pipes it into compare_variant.py)
// -DRTANH_HEADER='"path"' compiles a mutated copy of the header instead (run_parity.sh's negative controls).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef RTANH_HEADER
#include RTANH_HEADER
#else
#include "../c/rtanh.h"
#endif

static uint64_t rs = 0x9E3779B97F4A7C15ULL;  // the generator's state (any odd constant; this file's own)
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

static void put(FILE *f, const void *p, size_t sz, size_t n) { if (fwrite(p, sz, n, f) != n) { perror("fwrite"); exit(1); } }

int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: %s in.bin out.bin\n", argv[0]); return 2; }
  FILE *fi = fopen(argv[1], "rb");
  int64_t n64;
  if (!fi || fread(&n64, 8, 1, fi) != 1) { perror("read"); return 1; }
  const size_t n = (size_t)n64;
  double *x = (double *)malloc(n * 8), *yd = (double *)malloc(n * 8);
  float *yf = (float *)malloc(n * 4);
  if (!x || !yd || !yf || fread(x, 8, n, fi) != n) { perror("read"); return 1; }
  fclose(fi);
  FILE *fo = fopen(argv[2], "wb");
  if (!fo) { perror("open out"); return 1; }
  size_t *cl = (size_t *)malloc(n * sizeof(size_t)), nc = 0;
  for (size_t i = 0; i < n;) { size_t c = 1 + rnd() % 13; if (i + c > n) c = n - i; cl[nc++] = c; i += c; }

  // 0 scalar
  for (size_t i = 0; i < n; i++) yd[i] = rtanh_d(x[i]);
  put(fo, yd, 8, n);
#if RSILU_NEON
  // 1, 2 NEON pair, lane 0 / lane 1
  for (size_t i = 0; i < n; i++) { double v[2] = {x[i], x[rnd() % n]}; yd[i] = vgetq_lane_f64(rtanh_d2(vld1q_f64(v)), 0); }
  put(fo, yd, 8, n);
  for (size_t i = 0; i < n; i++) { double v[2] = {x[rnd() % n], x[i]}; yd[i] = vgetq_lane_f64(rtanh_d2(vld1q_f64(v)), 1); }
  put(fo, yd, 8, n);
#else
  for (int k = 0; k < 2; k++) { for (size_t i = 0; i < n; i++) yd[i] = rtanh_d(x[i]); put(fo, yd, 8, n); }
#endif
  // 3 d_array, 4 d_store_f (chunks)
  { size_t i = 0; for (size_t c = 0; c < nc; c++) { rtanh_d_array(x + i, yd + i, cl[c]); i += cl[c]; } put(fo, yd, 8, n); }
  { size_t i = 0; for (size_t c = 0; c < nc; c++) { rtanh_d_store_f(x + i, yf + i, cl[c]); i += cl[c]; } put(fo, yf, 4, n); }
  // 5 in-place d_array, 6 d_store_f, whole array at once
  memcpy(yd, x, n * 8); rtanh_d_array(yd, yd, n); put(fo, yd, 8, n);
  rtanh_d_store_f(x, yf, n); put(fo, yf, 4, n);
  fclose(fo);
  fprintf(stderr, "c_parity: n=%zu chunks=%zu neon=%d barrier=%d\n", n, nc, RSILU_NEON, RSILU_BARRIER);
  return 0;
}
