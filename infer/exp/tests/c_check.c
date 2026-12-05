// c_check.c -- every C entry point of crexp.h on an input file, compared bit for bit with reference results.
// usage: c_check inputs.bin ref.bin cats.txt accurate_stride [dump.bin]   -> one JSON object on stdout
//   scalar crexp (per category, with slow-path statistics), crexp_d2 (each input in lane 0 and in lane 1, partnered with
//   another input through a fixed permutation), crexp_array (whole, chunked with odd lengths, in place),
//   crexp__accurate directly on every accurate_stride-th eligible input, the F = 384 level on every 10*stride-th,
//   crexp_selftest. NaN reference: any quiet NaN is accepted. dump.bin: the scalar results (for C vs JS comparison).
//   Built with -DCREXP_TEST_AMBIG, "level2" counts the ambiguous first-level results that went on to F = 384.
#define CREXP_STATS
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include "../c/crexp.h"

static uint64_t bitsd(double v) { uint64_t u; memcpy(&u, &v, 8); return u; }
static int same(uint64_t got, uint64_t want) {
  if ((want & 0x7ff0000000000000ull) == 0x7ff0000000000000ull && (want & 0xfffffffffffffull))
    return (got & 0x7ff0000000000000ull) == 0x7ff0000000000000ull && (got & 0x0008000000000000ull);
  return got == want;
}
static void *slurp(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(2); }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  void *b = malloc((size_t)sz + 16);
  if (fread(b, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "read %s\n", p); exit(2); }
  fclose(f);
  *n = (size_t)sz;
  return b;
}

#define MAXC 64
static char cname[MAXC][64];
static size_t cstart[MAXC], ccount[MAXC];
static int ncat;

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: c_check inputs.bin ref.bin cats.txt stride [dump.bin]\n"); return 2; }
  size_t nb, nr;
  const double *x = (const double *)slurp(argv[1], &nb);
  const uint64_t *ref = (const uint64_t *)slurp(argv[2], &nr);
  const size_t N = nb / 8;
  const long stride = atol(argv[4]);
  if (nr != nb) { fprintf(stderr, "size mismatch\n"); return 2; }
  FILE *fc = fopen(argv[3], "r");
  while (ncat < MAXC && fscanf(fc, "%63s %zu %zu", cname[ncat], &cstart[ncat], &ccount[ncat]) == 3) ncat++;
  fclose(fc);
  double *y = (double *)malloc(8 * N + 16), *z = (double *)malloc(8 * N + 16);
  printf("{\"neon\": %d, \"fma\": %d, \"limb_bits\": %d, \"level1_F\": %d, \"window_units\": %" PRIu64 ", \"n\": %zu, \"selftest_bad\": %d, "
         "\"categories\": {", CREXP_NEON, CREXP_FMA, CREXP__LB, CREXP__F1, (uint64_t)CREXP__D, N, crexp_selftest());
  unsigned long long tot_bad = 0, tot_slow = 0, tot_acc = 0, tot_acc2 = 0, tot_unres = 0;
  for (int c = 0; c < ncat; c++) {
    memset(crexp_stats, 0, sizeof(crexp_stats));
    unsigned long long bad = 0;
    char ex[512] = "";
    for (size_t i = cstart[c]; i < cstart[c] + ccount[c]; i++) {
      y[i] = crexp(x[i]);
      if (!same(bitsd(y[i]), ref[i])) {
        if (bad < 3) snprintf(ex + strlen(ex), sizeof(ex) - strlen(ex), "%s[\"%a\", \"%016" PRIx64 "\", \"%016" PRIx64 "\"]",
                              bad ? ", " : "", x[i], bitsd(y[i]), ref[i]);
        bad++;
      }
    }
    printf("%s\"%s\": {\"n\": %zu, \"scalar_bad\": %llu, \"slow\": %llu, \"accurate\": %llu, \"level2\": %llu, \"unresolved\": %llu, "
           "\"examples\": [%s]}", c ? ", " : "", cname[c], ccount[c], bad, crexp_stats[0], crexp_stats[1], crexp_stats[2], crexp_stats[3], ex);
    tot_bad += bad; tot_slow += crexp_stats[0]; tot_acc += crexp_stats[1]; tot_acc2 += crexp_stats[2]; tot_unres += crexp_stats[3];
  }
  printf("}, \"scalar_bad\": %llu, \"slow\": %llu, \"accurate\": %llu, \"level2\": %llu, \"unresolved\": %llu", tot_bad, tot_slow, tot_acc,
         tot_acc2, tot_unres);
  { /* FNV-1a (32 bit, two offset bases) over the bytes of the scalar results: compared across builds and with JS */
    uint32_t h1 = 2166136261u, h2 = 0x9747b28cu;
    const unsigned char *yb = (const unsigned char *)y;
    for (size_t i = 0; i < 8 * N; i++) { h1 = (h1 ^ yb[i]) * 16777619u; h2 = (h2 ^ yb[i]) * 16777619u; }
    printf(", \"scalar_hash\": \"%08x%08x\"", h1, h2);
  }
  if (argc > 5) {
    FILE *fo = fopen(argv[5], "wb");
    fwrite(y, 8, N, fo);
    fclose(fo);
  }
  /* d2: input i in lane 0 with partner perm(i) in lane 1, and the other way round */
  unsigned long long d2_bad = 0, d2_n = 0;
#if CREXP_NEON
  {
    uint64_t P = 2654435761u;
    while (1) { /* P coprime to N */
      uint64_t a = P, b = N;
      while (b) { uint64_t t = a % b; a = b; b = t; }
      if (a == 1) break;
      P += 2;
    }
    for (size_t i = 0; i < N; i++) {
      const size_t p = (size_t)(((unsigned __int128)i * P + 12345) % N);
      float64x2_t v = crexp_d2(vcombine_f64(vdup_n_f64(x[i]), vdup_n_f64(x[p])));
      d2_bad += !same(bitsd(vgetq_lane_f64(v, 0)), ref[i]) + !same(bitsd(vgetq_lane_f64(v, 1)), ref[p]);
      v = crexp_d2(vcombine_f64(vdup_n_f64(x[p]), vdup_n_f64(x[i])));
      d2_bad += !same(bitsd(vgetq_lane_f64(v, 0)), ref[p]) + !same(bitsd(vgetq_lane_f64(v, 1)), ref[i]);
      d2_n += 4;
    }
  }
#endif
  /* arrays */
  unsigned long long a_bad = 0, ac_bad = 0, ai_bad = 0;
  crexp_array(x, z, N);
  for (size_t i = 0; i < N; i++) a_bad += !same(bitsd(z[i]), ref[i]);
  memset(z, 0, 8 * N);
  for (size_t i = 0, k = 0; i < N; k++) {
    size_t len = 1 + (k * 7) % 37;
    if (len > N - i) len = N - i;
    crexp_array(x + i, z + i, len);
    i += len;
  }
  for (size_t i = 0; i < N; i++) ac_bad += !same(bitsd(z[i]), ref[i]);
  memcpy(z, x, 8 * N);
  crexp_array(z + 1, z + 1, N - 1); /* in place, odd alignment */
  crexp_array(z, z, 1);
  for (size_t i = 0; i < N; i++) ai_bad += !same(bitsd(z[i]), ref[i]);
  printf(", \"d2_lanes\": %llu, \"d2_bad\": %llu, \"array_bad\": %llu, \"array_chunked_bad\": %llu, \"array_inplace_bad\": %llu", d2_n, d2_bad,
         a_bad, ac_bad, ai_bad);
  /* accurate path directly */
  unsigned long long acc_n = 0, acc_bad = 0, l2_n = 0, l2_bad = 0, l2_amb = 0;
  for (size_t i = 0; i < N; i += (size_t)stride) {
    const double v = x[i];
    if (!(fabs(v) >= CREXP__TINY && v >= CREXP__X_UNF && v <= CREXP__X_OVF)) continue;
    acc_n++;
    acc_bad += !same(bitsd(crexp__accurate(v)), ref[i]);
    if (acc_n % 10 == 0) {
      double r;
      l2_n++;
      l2_amb += !crexp__acc_level(v, 384, CREXP__DEG384, &r);
      l2_bad += !same(bitsd(r), ref[i]);
    }
  }
  printf(", \"accurate_direct\": {\"n\": %llu, \"bad\": %llu, \"level2_calls\": %llu}, \"level384_direct\": {\"n\": %llu, \"bad\": %llu, "
         "\"ambiguous\": %llu}", acc_n, acc_bad, crexp_stats[2], l2_n, l2_bad, l2_amb);
  printf(", \"passed\": %s}\n",
         (tot_bad | d2_bad | a_bad | ac_bad | ai_bad | acc_bad | l2_bad | l2_amb | tot_unres) == 0 && crexp_selftest() == 0 ? "true" : "false");
  return 0;
}
