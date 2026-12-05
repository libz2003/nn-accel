// fast_err_search.c -- directed search for the largest error of the fast path, |s + yl - e^x / 2^q| (the quantity that
// tools/gen_constants.py bounds), where the bound's terms are largest. Random inputs are not enough: the error is close to
// the bound only when 2^(j/128) is near 2 and |r| is near RMAX (polynomial error and evaluation errors both largest), and
// even there only for rare alignments of the rounding errors.
//   mode edge: j in [J0, 127] (default J0 = 96: 2^(j/128) >= 1.68), |r| in [1 - W, 1] RMAX (default W = 0.005), random
//              sign, q uniform with |x| <= 708
//   mode all:  every j, r uniform in [-RMAX, RMAX]
// The reference is computed here in double-double, independently of crexp's evaluation: r = x - kd ln2/128 with a
// triple-double ln2/128, e^r by a degree-10 Taylor polynomial, 2^(j/128) by a degree-40 Taylor series at start-up
// (checked against crexp's table to 2^-104); accuracy ~2^-100 absolute, ~1e-7 E. fast_err.py re-checks the kept
// records with mpmath (200 bits).
// usage: fast_err_search <seed> <log2 samples> <edge|all> <out.bin> [keep [J0 [W]]]
//   out.bin: the `keep` (default 2048) largest records by |err|: 5 doubles x, s, yl, kd, err/E (signed)
//   stdout:  one JSON object (samples, fast-path samples, max |err|/E and its input, counts above 0.85 E and 0.9 E)
// Build: clang -O3 -ffp-contract=off [-DCREXP_NO_FMA] (the double-double code below must not be contracted).
#define CREXP_TEST_HOOKS
#define CREXP_STATS
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../c/crexp.h"

typedef struct { double h, l; } dd;
static dd two_sum(double a, double b) { const double s = a + b, bb = s - a; return (dd){s, (a - (s - bb)) + (b - bb)}; }
static dd quick_sum(double a, double b) { const double s = a + b; return (dd){s, b - (s - a)}; } // |a| >= |b|
static dd two_prod(double a, double b) { const double p = a * b; return (dd){p, __builtin_fma(a, b, -p)}; }
static dd dd_add(dd a, dd b) { dd s = two_sum(a.h, b.h); return quick_sum(s.h, s.l + (a.l + b.l)); }
static dd dd_add_d(dd a, double b) { dd s = two_sum(a.h, b); return quick_sum(s.h, s.l + a.l); }
static dd dd_mul(dd a, dd b) { dd p = two_prod(a.h, b.h); return quick_sum(p.h, p.l + (a.h * b.l + a.l * b.h)); }

static const double LN2_128[3] = {0x1.62e42fefa39efp-8, 0x1.abc9e3b39803fp-63, 0x1.7b57a079a1934p-118}; // ln2/128 (mpmath)
static const double RMAXD = 0x1.62e42ff055111p-9;                                                      // ln2/256 (1 + 2^-33)
static dd INVF[41];  // 1/n!
static dd T2[128];   // 2^(j/128)

static dd exp_series(dd a, int deg) { // sum a^n/n!, n <= deg, Horner in double-double
  dd acc = INVF[deg];
  for (int n = deg - 1; n >= 0; n--) acc = dd_add(dd_mul(acc, a), INVF[n]);
  return acc;
}
static dd red(double x, double kd) { // x - kd ln2/128 as a double-double (kd < 2^17: kd*c2 is ~2^-98, its rounding ~2^-151)
  const dd p0 = two_prod(kd, LN2_128[0]), p1 = two_prod(kd, LN2_128[1]);
  dd r = two_sum(x, -p0.h);
  r = dd_add_d(r, -p0.l);
  r = dd_add_d(r, -p1.h);
  r = dd_add_d(r, -p1.l);
  return dd_add_d(r, -kd * LN2_128[2]);
}
static double err_over_E(double x, double s, double yl, double kd) { // (s + yl - 2^(j/128) e^r) / E
  const long k = (long)kd;
  const int j = (int)(((k % 128) + 128) % 128);
  const dd v = dd_mul(T2[j], exp_series(red(x, kd), 10));
  // s - v.h is exact (Sterbenz: both are within 2^-26 of v); adding yl with TwoSum keeps it exact; then e.h is close to
  // v.l (their difference is the error, << v.l), so e.h - v.l is exact too. Rounding yl - v.l directly would cost ulp(yl)
  // ~ 2^-80 ~ 0.05 E.
  const dd e = two_sum(s - v.h, yl);
  return ((e.h - v.l) + e.l) / CREXP__E;
}

static uint64_t S0, S1;
static uint64_t rnd(void) { uint64_t a = S0, b = S1; S0 = b; a ^= a << 23; S1 = a ^ b ^ (a >> 17) ^ (b >> 26); return S1 + b; }
static double u01(void) { return (double)(rnd() >> 11) * 0x1p-53; }

typedef struct { double x, s, yl, kd, e; } rec;
static int by_abs_err(const void *a, const void *b) {
  const double u = fabs(((const rec *)a)->e), v = fabs(((const rec *)b)->e);
  return u < v ? 1 : u > v ? -1 : 0;
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: fast_err_search seed log2_samples edge|all out.bin [keep]\n"); return 2; }
  const uint64_t seed = strtoull(argv[1], 0, 10);
  const int lg = atoi(argv[2]);
  const int edge = strcmp(argv[3], "edge") == 0;
  if (!edge && strcmp(argv[3], "all") != 0) { fprintf(stderr, "mode must be edge or all\n"); return 2; }
  const size_t keep = argc > 5 ? (size_t)atol(argv[5]) : 2048;
  const long J0 = argc > 6 ? atol(argv[6]) : 96;
  const double W = argc > 7 ? atof(argv[7]) : 0.005;
  if (keep < 1 || J0 < 0 || J0 > 127 || !(W > 0 && W <= 1)) { fprintf(stderr, "bad keep / J0 / W\n"); return 2; }
  // 1/n! and 2^(j/128) in double-double
  INVF[0] = (dd){1, 0};
  for (int n = 1; n <= 40; n++) {
    const double q = INVF[n - 1].h / n;
    const dd p = two_prod(q, (double)n);
    INVF[n] = quick_sum(q, (((INVF[n - 1].h - p.h) - p.l) + INVF[n - 1].l) / n);
  }
  for (int j = 0; j < 128; j++) {
    const dd a0 = two_prod((double)j, LN2_128[0]), a1 = two_prod((double)j, LN2_128[1]);
    dd a = dd_add(a0, a1);
    a = dd_add_d(a, (double)j * LN2_128[2]);
    T2[j] = exp_series(a, 40);
    const double d = (T2[j].h - crexp__T[2 * j]) + (T2[j].l - crexp__T[2 * j + 1]);
    if (!(fabs(d) <= 0x1p-104)) { fprintf(stderr, "2^(%d/128) disagrees with crexp's table: %a\n", j, d); return 3; }
  }
  S0 = 0x9E3779B97F4A7C15ull ^ seed;
  S1 = 0xD1B54A32D192ED03ull + 0x632BE59BD9B4E019ull * seed;
  for (int i = 0; i < 16; i++) rnd();
  const uint64_t N = 1ull << lg;
  rec *top = (rec *)malloc(sizeof(rec) * (2 * keep + 1));
  size_t nt = 0;
  double floor_e = 0; // records below this |err|/E cannot enter the kept set any more
  uint64_t nfast = 0, n85 = 0, n90 = 0;
  double best = 0, bestx = 0;
  for (uint64_t i = 0; i < N; i++) {
    double x;
    if (edge) {
      const long q = (long)(rnd() % 2042) - 1021;
      const long j = J0 + (long)(rnd() % (uint64_t)(128 - J0));
      const double r = ((rnd() & 1) ? 1.0 : -1.0) * RMAXD * (1.0 - W * u01());
      x = (double)(128 * q + j) * LN2_128[0] + r;
    } else {
      const long q = (long)(rnd() % 2042) - 1021;
      const long j = (long)(rnd() % 128);
      x = (double)(128 * q + j) * LN2_128[0] + RMAXD * (2.0 * u01() - 1.0);
    }
    if (!(fabs(x) <= CREXP__FAST_LIM)) continue;
    const unsigned long long slow0 = crexp_stats[0];
    volatile double y = crexp(x);
    (void)y;
    if (crexp_stats[0] != slow0) continue; // the rounding test failed: the fast path's result is not used
    nfast++;
    const double e = err_over_E(x, crexp__hook[0], crexp__hook[1], crexp__hook[2]);
    const double ae = fabs(e);
    if (ae >= 0.85) n85++;
    if (ae >= 0.9) n90++;
    if (ae > best) { best = ae; bestx = x; }
    if (ae > floor_e) {
      top[nt++] = (rec){x, crexp__hook[0], crexp__hook[1], crexp__hook[2], e};
      if (nt == 2 * keep) { qsort(top, nt, sizeof(rec), by_abs_err); nt = keep; floor_e = fabs(top[keep - 1].e); }
    }
  }
  qsort(top, nt, sizeof(rec), by_abs_err);
  if (nt > keep) nt = keep;
  FILE *o = fopen(argv[4], "wb");
  if (!o || fwrite(top, sizeof(rec), nt, o) != nt) { fprintf(stderr, "cannot write %s\n", argv[4]); return 2; }
  fclose(o);
  printf("{\"seed\": %" PRIu64 ", \"mode\": \"%s\", \"j0\": %ld, \"w\": %g, \"fma\": %d, \"samples\": %" PRIu64 ", \"fast\": %" PRIu64
         ", \"kept\": %zu, \"max_err_over_E\": %.7f, \"argmax_x\": \"%a\", \"count_ge_0.85E\": %" PRIu64 ", \"count_ge_0.90E\": %" PRIu64 "}\n",
         seed, edge ? "edge" : "all", edge ? J0 : 0L, edge ? W : 1.0, CREXP_FMA, N, nfast, nt, best, bestx, n85, n90);
  return 0;
}
