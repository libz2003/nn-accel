// other_exp.c -- informative: how often other exp implementations differ from RN(e^x) on the test inputs: the system libm
// exp and the fdlibm port of runs/native-fwd (= Node 26's Math.exp bit for bit; only compiled into this test program).
// usage: other_exp inputs.bin ref.bin cats.txt   (JSON on stdout). Build with -DNF_EXP_H='"path/fdlibm_exp.h"'.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef NF_EXP_H
#include NF_EXP_H
#endif
static uint64_t bitsd(double v) { uint64_t u; memcpy(&u, &v, 8); return u; }
static int same(uint64_t got, uint64_t want) {
  if ((want & 0x7ff0000000000000ull) == 0x7ff0000000000000ull && (want & 0xfffffffffffffull))
    return (got & 0x7ff0000000000000ull) == 0x7ff0000000000000ull && (got & 0xfffffffffffffull);
  return got == want;
}
static void *slurp(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb");
  if (!f) exit(2);
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  void *b = malloc((size_t)sz);
  if (fread(b, 1, (size_t)sz, f) != (size_t)sz) exit(2);
  fclose(f);
  *n = (size_t)sz;
  return b;
}
int main(int argc, char **argv) {
  if (argc < 4) return 2;
  size_t nb, nr;
  const double *x = (const double *)slurp(argv[1], &nb);
  const uint64_t *ref = (const uint64_t *)slurp(argv[2], &nr);
  FILE *fc = fopen(argv[3], "r");
  char name[64];
  size_t s, c;
  int first = 1;
  unsigned long long tl = 0, tn = 0, tot = 0;
  printf("{\"categories\": {");
  while (fscanf(fc, "%63s %zu %zu", name, &s, &c) == 3) {
    unsigned long long bl = 0, bn = 0;
    for (size_t i = s; i < s + c; i++) {
      bl += !same(bitsd(exp(x[i])), ref[i]);
#ifdef NF_EXP_H
      bn += !same(bitsd(nf_exp(x[i])), ref[i]);
#endif
    }
    printf("%s\"%s\": {\"n\": %zu, \"libm_not_rn\": %llu, \"fdlibm_port_not_rn\": %llu}", first ? "" : ", ", name, c, bl, bn);
    first = 0; tl += bl; tn += bn; tot += c;
  }
  printf("}, \"n\": %llu, \"libm_not_rn\": %llu, \"fdlibm_port_not_rn\": %llu, \"have_fdlibm_port\": %d}\n", tot, tl, tn,
#ifdef NF_EXP_H
         1
#else
         0
#endif
  );
  return 0;
}
