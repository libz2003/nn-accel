// c_eval.c — the C function as accuracy.py measures it: built as a shared library (production flags) that exports
// c_eval_array(x, y, n) = rtanh_d_array(x, y, n) for ctypes. Built with -DC_EVAL_MAIN it is a command-line tool instead:
// c_eval <in.f64> <out.f64> (a raw file of little-endian doubles, no header).
#include <stdio.h>
#include <stdlib.h>
#include "../c/rtanh.h"

void c_eval_array(const double *x, double *y, size_t n);
void c_eval_array(const double *x, double *y, size_t n) { rtanh_d_array(x, y, n); }
int c_eval_info(void);
int c_eval_info(void) { return RSILU_NEON * 10 + RSILU_BARRIER; }

#ifdef C_EVAL_MAIN
int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: %s in.f64 out.f64\n", argv[0]); return 2; }
  FILE *fi = fopen(argv[1], "rb"), *fo = fopen(argv[2], "wb");
  if (!fi || !fo) { perror("open"); return 1; }
  enum { CH = 1 << 20 };
  double *x = (double *)malloc(CH * 8), *y = (double *)malloc(CH * 8);
  size_t n, tot = 0;
  while ((n = fread(x, 8, CH, fi)) > 0) {
    c_eval_array(x, y, n);
    if (fwrite(y, 8, n, fo) != n) { perror("write"); return 1; }
    tot += n;
  }
  fclose(fi); fclose(fo);
  fprintf(stderr, "c_eval: n=%zu neon=%d\n", tot, RSILU_NEON);
  return 0;
}
#endif
