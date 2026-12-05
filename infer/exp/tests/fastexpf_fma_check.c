// fastexpf_fma_check.c -- the portable float32 fma of c/fastexpf.h (fastexpf__fma_emu: binary64 TwoSum + midpoint
// correction, the same algorithm as fma32 in js/fastexpf.js) against the hardware fmaf, on random and crafted cases.
// Also counts how often the naive emulations are wrong on the same cases:
//   naive_double = (float)((double)a * b + c)  (double rounding), naive_unfused = (float)((double)(float)(a * b) + c).
// Classes: random bit patterns (finite), random values with exponents in [-70, 70], double-rounding midpoints (a b + c
// within 2^-60 of a float32 midpoint, on either side, c with odd and even last bit), cancellation (c ~ -a b),
// subnormal results (random), the overflow boundary 2^128 - 2^103 (just below: FLT_MAX), a product 2^2 .. 2^-30 ulp(c)
// next to c (TwoSum with a large exponent gap; cannot land on a float32 midpoint, so the naive emulations are right there
// too: coverage only), subnormal midpoints (a b within 2^-60 of 2^-150 next to a subnormal or small normal c, so the
// binary64 sum often lands exactly on a float32 midpoint in the subnormal range).
// The crafted midpoint classes (double-rounding midpoints, overflow boundary, subnormal midpoints) must each make the
// naive double-rounding emulation go wrong somewhere: that shows they bite.
// usage: fastexpf_fma_check [cases_per_class] [js_cases.bin [js_per_class]]   -> JSON on stdout
// Exit status: 0 only if passed, 1 otherwise.
//   js_cases.bin: records (a, b, c, fmaf(a, b, c)) as 4 u32 each, for tests/fastexpf_js_check.js
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../c/fastexpf.h"

#if !FASTEXPF_FMA
#error "needs hardware fma as the reference"
#endif

static inline uint32_t ub(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float fb(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t S = 0x2545F4914F6CDD1Dull;
static inline uint64_t rnd(void) { S ^= S << 13; S ^= S >> 7; S ^= S << 17; return S; }
static inline float rfinite(void) { for (;;) { const float f = fb((uint32_t)(rnd() >> 32)); if (isfinite(f)) return f; } }
static inline float rexp(int lo, int hi) { // random sign, mantissa, exponent in [lo, hi]
  const int e = lo + (int)(rnd() % (uint64_t)(hi - lo + 1));
  return ldexpf((float)(1.0 + (double)(rnd() >> 41) / 8388608.0), e) * ((rnd() & 1) ? -1.0f : 1.0f);
}
static int same(float a, float b) { return ub(a) == ub(b) || (isnan(a) && isnan(b)); }

static void gen(int cls, float *a, float *b, float *c) {
  switch (cls) {
  case 0: *a = rfinite(); *b = rfinite(); *c = rfinite(); return;
  case 1: *a = rexp(-70, 70); *b = rexp(-70, 70); *c = rexp(-70, 70); return;
  case 2: { // midpoint, below or above: a = 1 + k 2^-23, b = +-2^(E-24) (1 - k 2^-23), a b = +-2^(E-24) (1 - k^2 2^-46)
    const int E = -100 + (int)(rnd() % 220);
    const uint32_t k = 1 + (uint32_t)(rnd() % 255);
    const float cm = rexp(0, 0);
    *c = ldexpf(fabsf(cm), E); // random mantissa (odd or even last bit), exponent E
    if (fabsf(*c) == ldexpf(1.0f, E)) *c = ldexpf(1.5f, E);
    *a = 1.0f + (float)k * 0x1p-23f;
    *b = ldexpf(1.0f - (float)k * 0x1p-23f, E - 24) * ((rnd() & 1) ? -1.0f : 1.0f);
    if (rnd() & 1) { *c = -*c; *b = -*b; }
    if (rnd() & 1) { const float t = *a; *a = *b; *b = t; }
    return;
  }
  case 3: { // cancellation
    *a = rexp(-40, 40); *b = rexp(-40, 40);
    *c = -(*a * *b) * (1.0f + (float)((int)(rnd() % 9) - 4) * 0x1p-23f);
    return;
  }
  case 4: { // subnormal results
    *a = rexp(-80, -60); *b = rexp(-80, -60); *c = rexp(-149, -120);
    if (rnd() & 1) *c = fb((uint32_t)(rnd() >> 41)) * ((rnd() & 1) ? -1.0f : 1.0f);
    return;
  }
  case 5: { // overflow boundary: c = +-FLT_MAX, a b = +-2^103 (1 - k^2 2^-46) or +-2^103 (1 + small)
    const uint32_t k = 1 + (uint32_t)(rnd() % 255);
    const float s = (rnd() & 1) ? -1.0f : 1.0f;
    *c = s * FLT_MAX;
    *a = 1.0f + (float)k * 0x1p-23f;
    *b = s * ldexpf((rnd() & 1) ? 1.0f - (float)k * 0x1p-23f : 1.0f + (float)((int)(rnd() % 5) - 2) * 0x1p-23f, 103);
    if (rnd() & 1) *b = -*b * 0.5f;
    return;
  }
  case 6: { // product from 4 ulp(c) down to 2^-30 ulp(c): spans of 53 to 101 bits
    const int ec = -30 + (int)(rnd() % 61), j = -2 + (int)(rnd() % 33);
    *c = rexp(ec, ec); *a = rexp(0, 0); *b = rexp(ec - 24 - j, ec - 24 - j);
    return;
  }
  default: { // subnormal midpoints: a = (1 + k 2^-23) 2^ea, b = (1 -+ k 2^-23) 2^(-150 - ea - j), j in {0, 1, 2}, so
             // a b = 2^(-150 - j) (1 - k^2 2^-46) or slightly above; c a random subnormal or small normal (|c| < 2^-124)
    const uint32_t k = 1 + (uint32_t)(rnd() % 255);
    const int ea = -20 - (int)(rnd() % 60);
    *a = ldexpf(1.0f + (float)k * 0x1p-23f, ea);
    *b = ldexpf((rnd() & 1) ? 1.0f - (float)k * 0x1p-23f : 1.0f + (float)k * 0x1p-23f, -150 - ea - (int)(rnd() % 3));
    *c = fb((uint32_t)(rnd() % (1u << 25)));
    if (rnd() & 1) *a = -*a;
    if (rnd() & 1) *c = -*c;
    if (rnd() & 1) { const float t = *a; *a = *b; *b = t; }
    return;
  }
  }
}
#define NCLS 8
static const char *NAMES[NCLS] = {"random bits", "random, exponents [-70, 70]", "double-rounding midpoints", "cancellation",
                                  "subnormal results", "overflow boundary", "product 2^2 .. 2^-30 ulp(c) (no midpoints)",
                                  "subnormal midpoints"};
static const int CRAFTED[NCLS] = {0, 0, 1, 0, 0, 1, 0, 1}; // must make naive_double wrong

int main(int argc, char **argv) {
  const long per = argc > 1 ? atol(argv[1]) : 20000000;
  FILE *js = argc > 2 ? fopen(argv[2], "wb") : NULL;
  const long jsper = argc > 3 ? atol(argv[3]) : 300000;
  uint64_t bad_total = 0, naive_total = 0;
  int crafted_bite = 1;
  printf("{\"cases_per_class\": %ld, \"classes\": {", per);
  for (int cls = 0; cls < NCLS; cls++) {
    uint64_t bad = 0, nd = 0, nu = 0, exact_mid = 0;
    char ex[256] = "";
    for (long i = 0; i < per; i++) {
      float a, b, c;
      gen(cls, &a, &b, &c);
      volatile float va = a, vb = b, vc = c; // opaque: no compile-time folding
      const float ref = __builtin_fmaf(va, vb, vc);
      const float emu = fastexpf__fma_emu(va, vb, vc);
      const double s = (double)va * (double)vb + (double)vc;
      const float naive_d = (float)s, naive_u = (float)((double)(float)((double)va * (double)vb) + (double)vc);
      if (!same(ref, emu)) {
        if (bad < 2) snprintf(ex + strlen(ex), sizeof ex - strlen(ex), "%s[\"%a\", \"%a\", \"%a\"]", bad ? ", " : "", (double)a, (double)b, (double)c);
        bad++;
      }
      if (!same(ref, naive_d)) nd++;
      if (!same(ref, naive_u)) nu++;
      { const float m = (float)s; if ((double)m != s && !isinf(m)) { const double o = 2.0 * s - (double)m; if ((double)(float)o == o) exact_mid++; } }
      if (js && i < jsper) {
        const uint32_t rec[4] = {ub(a), ub(b), ub(c), ub(ref)};
        fwrite(rec, 4, 4, js);
      }
    }
    bad_total += bad;
    naive_total += nd;
    if (CRAFTED[cls] && nd == 0) crafted_bite = 0;
    printf("%s\"%s\": {\"emu_wrong\": %" PRIu64 ", \"naive_double_rounding_wrong\": %" PRIu64 ", \"naive_unfused_wrong\": %" PRIu64
           ", \"binary64_sum_on_float32_midpoint\": %" PRIu64 ", \"crafted_midpoints\": %s, \"examples\": [%s]}",
           cls ? ", " : "", NAMES[cls], bad, nd, nu, exact_mid, CRAFTED[cls] ? "true" : "false", ex);
  }
  if (js) fclose(js);
  printf("}, \"emu_wrong_total\": %" PRIu64 ", \"naive_double_rounding_wrong_total\": %" PRIu64
         ", \"every_crafted_class_bites\": %s, \"passed\": %s}\n", bad_total, naive_total, crafted_bite ? "true" : "false",
         bad_total == 0 && naive_total > 0 && crafted_bite ? "true" : "false");
  return bad_total == 0 && naive_total > 0 && crafted_bite ? 0 : 1;
}
