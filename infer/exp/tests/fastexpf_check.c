// fastexpf_check.c -- every entry point of c/fastexpf.h on every float32 bit pattern (all 2^32), multi-threaded.
//
//   fastexpf_check check [threads] [step]   scalar fastexpf vs fastexpf_portable, fastexpf_f4 (consecutive lanes, and each
//                                           input alone in lane i % 4 next to partners that force the other scaling
//                                           branch / a NaN / overflow), fastexpf_array (two calls with varying split, in
//                                           place every 16th block); NaN results (quiet, same sign and payload); a hash
//                                           of the scalar results in input order (equal across builds); selftest.
//                                           step > 1: only every step-th bit pattern (hash then differs).
//   fastexpf_check sweep [threads]          check + the error of every result against e^x (crexp.h: RN53(e^x), whose
//                                           error is <= 2^-29 float32 ulp): per range max / mean ulp, inputs > 0.5 /
//                                           > 1 ulp, results != RN24(e^x) and their distance in ulp (bit patterns);
//                                           monotonicity (f(x) never decreases as x increases, over all non-NaN x).
//   fastexpf_check dump in.bin out.bin      test inputs for js/ and Python (u32 little endian) and the scalar results:
//                                           selftest vectors, specials, every tie of n = rint(t) in [-110, 89] (t an
//                                           exact half-integer: 299), +-65536 bit patterns around every edge, every
//                                           257th bit pattern, 2 * 10^6 random ones.
//   fastexpf_check chunkhash [threads]      for tests/fastexpf_js_all.js: two 32-bit hashes (FNV-1a and multiplicative)
//                                           of the scalar results of each 2^24 consecutive bit patterns (256 chunks),
//                                           NaN results canonicalized to 0x7fc00000 (JS keeps no payloads).
// JSON on stdout. Build: clang -std=c11 -O3 -mcpu=native -pthread fastexpf_check.c -lm (any of the flags in
// fastexpf_parity.py).
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../c/crexp.h"
#include "../c/fastexpf.h"

static inline uint32_t ub(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float fb(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int isnan_u(uint32_t u) { return (u & 0x7fffffffu) > 0x7f800000u; }

typedef struct { const char *name; uint32_t a, b; } Range; // bit patterns [a, b], inclusive
static const Range RANGES[] = {
    {"x <= 0, normal results: [-87.3365, -0]", 0x80000000u, 0xC2AEAC4Fu},
    {"subnormal / zero results: [-110, -87.3365)", 0xC2AEAC50u, 0xC2DC0000u},
    {"x < -110 down to -inf (clamped)", 0xC2DC0001u, 0xFF800000u},
    {"+0", 0x00000000u, 0x00000000u},
    {"positive, finite results: (0, 88.7228]", 0x00000001u, 0x42B17217u},
    {"positive overflow: (88.7228, +inf]", 0x42B17218u, 0x7F800000u},
    {"NaN, sign +", 0x7F800001u, 0x7FFFFFFFu},
    {"NaN, sign -", 0xFF800001u, 0xFFFFFFFFu},
};
#define NR ((int)(sizeof RANGES / sizeof RANGES[0]))
#define CHUNK (1u << 20)
#define MAXAMB 64

typedef struct {
  int range;
  uint64_t a, b; // [a, b) as 64-bit
  // check
  uint64_t n, mis_portable, mis_neon, mis_neon_mixed, mis_array, nan_bad, hash;
  // sweep
  double maxulp, sumulp, maxrel;
  uint32_t worst;
  uint64_t over_half, over_one, not_rn, d1, d2plus, amb, inf_bad, mono_bad;
  uint32_t ambx[4];
} Chunk;

static Chunk *chunks;
static size_t nchunks, next_chunk;
static int sweep;
static uint64_t step = 1;

static double ulpf(double y) {
  int e;
  if (y == 0) return ldexp(1.0, -149);
  frexp(fabs(y), &e);
  int ex = e - 1;
  if (ex < -126) ex = -126;
  return ldexp(1.0, ex - 23);
}

#if FASTEXPF_NEON
// partners for the mixed-lane NEON check: 0.5 (fast scaling), -100 (forces the two-step scaling of the whole vector),
// NaN, 89 (overflow)
static const uint32_t PARTNERS[4][3] = {
    {0x3f000000u, 0x3f000000u, 0x3f000000u}, {0xc2c80000u, 0x3f000000u, 0xc2c80000u},
    {0x7fc01234u, 0xc2c80000u, 0x3f000000u}, {0x42b20000u, 0x7fc00000u, 0xc2dc0000u}};
#endif

static void do_chunk(Chunk *C) {
  float xs[64], ys[64], yp[64], yn[64], ya[64], yb[64];
  uint32_t us[64];
  uint64_t h = 0xcbf29ce484222325ull;
  uint64_t blk = 0;
  // monotonicity (sweep): previous bit pattern's result; bit order is x order for x >= +0 and the reverse for x <= -0
  int has_prev = 0;
  float prev = 0;
  if (sweep && C->a != 0 && C->a != 0x80000000u && !isnan_u((uint32_t)C->a)) { prev = fastexpf(fb((uint32_t)(C->a - 1))); has_prev = 1; }
  for (uint64_t u0 = C->a; u0 < C->b; u0 += 64 * step, blk++) {
    int cnt = 0;
    for (; cnt < 64 && u0 + (uint64_t)cnt * step < C->b; cnt++) us[cnt] = (uint32_t)(u0 + (uint64_t)cnt * step);
    for (int i = 0; i < 64; i++) xs[i] = fb(us[i < cnt ? i : 0]);
    for (int i = 0; i < cnt; i++) { ys[i] = fastexpf(xs[i]); yp[i] = fastexpf_portable(xs[i]); }
#if FASTEXPF_NEON
    for (int i = 0; i < 64; i += 4) vst1q_f32(yn + i, fastexpf_f4(vld1q_f32(xs + i)));
#else
    for (int i = 0; i < 64; i++) yn[i] = fastexpf(xs[i]);
#endif
    {
      const int L = cnt - (int)(blk % 13 < (uint64_t)cnt ? blk % 13 : 0);
      fastexpf_array(xs, ya, (size_t)L);
      fastexpf_array(xs + L, ya + L, (size_t)(cnt - L));
      if (blk % 16 == 0) {
        memcpy(yb, xs, sizeof xs);
        fastexpf_array(yb, yb, (size_t)cnt);
        for (int i = 0; i < cnt; i++) if (ub(yb[i]) != ub(ya[i])) C->mis_array++;
      }
    }
    for (int i = 0; i < cnt; i++) {
      const uint32_t u = us[i], y = ub(ys[i]);
      h = (h ^ y) * 0x100000001b3ull;
      C->n++;
      if (ub(yp[i]) != y) C->mis_portable++;
      if (ub(yn[i]) != y) C->mis_neon++;
      if (ub(ya[i]) != y) C->mis_array++;
#if FASTEXPF_NEON
      {
        const int k = (int)(u & 3), s = (int)((u >> 2) & 3);
        float in[4], out[4];
        for (int j = 0, m = 0; j < 4; j++) in[j] = j == k ? xs[i] : fb(PARTNERS[s][m++]);
        vst1q_f32(out, fastexpf_f4(vld1q_f32(in)));
        if (ub(out[k]) != y) C->mis_neon_mixed++;
      }
#endif
      if (isnan_u(u)) {
        if (y != (u | 0x00400000u)) C->nan_bad++;
        continue;
      }
      if (!sweep) continue;
      if (has_prev && (u < 0x80000000u ? ys[i] < prev : ys[i] > prev)) C->mono_bad++;
      prev = ys[i];
      has_prev = 1;
      const double t = crexp((double)xs[i]); // RN53(e^x)
      const float f = ys[i];
      // RN24(e^x): (float)t, unless t is exactly a float32 rounding boundary (then e^x is within 2^-53 of it: ambiguous)
      const float m = (float)t;
      int amb = 0;
      if ((double)m != t) {
        if (isinf(m)) amb = t == 0x1.ffffffp+127;
        else { const double o = 2.0 * t - (double)m; amb = (double)(float)o == o; }
      }
      if (amb) {
        if (C->amb < 4) C->ambx[C->amb] = u;
        C->amb++;
      } else {
        const uint32_t a = ub(f), b = ub(m);
        const uint32_t d = a > b ? a - b : b - a;
        if (d) C->not_rn++;
        if (d == 1) C->d1++;
        if (d > 1) C->d2plus++;
      }
      if (!isfinite(t) || t == 0) { if (ub(f) != ub((float)t)) C->inf_bad++; continue; }
      if (isinf(f)) { if (t < 0x1.ffffffp+127) C->inf_bad++; continue; } // only when RN24(e^x) is inf
      const double ul = ulpf(t), ef = fabs((double)f - t) / ul;
      C->sumulp += ef;
      if (ef > 0.5) C->over_half++;
      if (ef > 1.0) C->over_one++;
      if (ef > C->maxulp || (ef == C->maxulp && u < C->worst)) { C->maxulp = ef; C->worst = u; }
      if (t >= 0x1p-126) { const double rel = fabs((double)f - t) / t; if (rel > C->maxrel) C->maxrel = rel; }
    }
  }
  C->hash = h;
}

static void *worker(void *arg) {
  (void)arg;
  for (;;) {
    const size_t i = __atomic_fetch_add(&next_chunk, 1, __ATOMIC_RELAXED);
    if (i >= nchunks) return NULL;
    do_chunk(&chunks[i]);
  }
}

static void dump(const char *pin, const char *pout) {
  size_t cap = 1u << 25, n = 0;
  uint32_t *in = (uint32_t *)malloc(cap * 4);
#define ADD(v) do { if (n < cap) in[n++] = (uint32_t)(v); } while (0)
  for (int i = 0; i < FASTEXPF__NST; i++) ADD(fastexpf__st[i][0]);
  static const uint32_t sp[] = {0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u,
                                0xff800001u, 0x7fffffffu, 0xffffffffu, 0x7f7fffffu, 0xff7fffffu, 0x00000001u, 0x80000001u,
                                0x00800000u, 0x80800000u, 0x3f800000u, 0xbf800000u};
  for (size_t i = 0; i < sizeof sp / 4; i++) ADD(sp[i]);
  // every float32 x in [-110, 89] with t = RN24(x LOG2E) an exact half-integer (n = rint(t) is a tie; for 20 of them
  // half-up rounding gives another result): the x near h / LOG2E for every half-integer h, +-8 bit patterns
  // (ulp(t) <= 2 ulp(x) LOG2E); the same enumeration as all_ties() in tools/fastexpf_constants.py
  size_t nties = 0;
  for (int k = -160; k < 160; k++) {
    const float h = (float)k + 0.5f;
    const uint32_t u0 = ub((float)((double)h / (double)FASTEXPF__LOG2E));
    for (int d = -8; d <= 8; d++) {
      const float x = fb(u0 + (uint32_t)d);
      volatile float vx = x;
      const float t = vx * FASTEXPF__LOG2E;
      if (x >= -110.0f && x <= 89.0f && t == h) { ADD(ub(x)); nties++; }
    }
  }
  // windows of +-65536 bit patterns: -110, 89, last finite / first inf, last normal / first subnormal result, zero results,
  // the |n| = 125 / 126 switch on both sides, n = 0 / +-1 switch (+-ln2/2), +-0, +-1
  static const uint32_t ctr[] = {0xc2dc0000u, 0x42b20000u, 0x42b17217u, 0xc2aeac4fu, 0xc2cff1b4u, 0x42adfaddu, 0xc2adfaddu,
                                 0x3eb17218u, 0xbeb17218u, 0x00010000u, 0x80010000u, 0x3f800000u, 0xbf800000u};
  for (size_t c = 0; c < sizeof ctr / 4; c++)
    for (int64_t d = -65536; d < 65536; d++) ADD((uint32_t)((int64_t)ctr[c] + d));
  for (uint64_t u = 97; u < (1ull << 32); u += 257) ADD(u);
  uint64_t s = 0x9E3779B97F4A7C15ull;
  for (int i = 0; i < 2000000; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ADD(s >> 32); }
#undef ADD
  uint32_t *out = (uint32_t *)malloc(n * 4);
  for (size_t i = 0; i < n; i++) out[i] = ub(fastexpf(fb(in[i])));
  FILE *f = fopen(pin, "wb"), *g = fopen(pout, "wb");
  if (!f || !g || fwrite(in, 4, n, f) != n || fwrite(out, 4, n, g) != n) { fprintf(stderr, "write failed\n"); exit(2); }
  fclose(f);
  fclose(g);
  printf("{\"dumped\": %zu, \"ties\": %zu}\n", n, nties);
}

#define NHC 256
static uint32_t HC1[NHC], HC2[NHC];
static int next_hc;
static void *hc_worker(void *arg) {
  (void)arg;
  for (;;) {
    const int c = __atomic_fetch_add(&next_hc, 1, __ATOMIC_RELAXED);
    if (c >= NHC) return NULL;
    uint32_t h1 = 2166136261u, h2 = 0;
    const uint64_t lo = (uint64_t)c << 24;
    for (uint64_t u = lo; u < lo + (1u << 24); u++) {
      uint32_t y = ub(fastexpf(fb((uint32_t)u)));
      if (isnan_u(y)) y = 0x7fc00000u;
      h1 = (h1 ^ y) * 16777619u;
      h2 = h2 * 2654435761u + y;
    }
    HC1[c] = h1;
    HC2[c] = h2;
  }
}

static void chunkhash(int threads) {
  pthread_t th[64];
  const int T = threads < 1 ? 1 : threads > 64 ? 64 : threads;
  for (int i = 0; i < T; i++) pthread_create(&th[i], NULL, hc_worker, NULL);
  for (int i = 0; i < T; i++) pthread_join(th[i], NULL);
  printf("{\"chunks\": %d, \"selftest_bad\": %d, \"fnv\": [", NHC, fastexpf_selftest());
  for (int c = 0; c < NHC; c++) printf("%s%u", c ? ", " : "", HC1[c]);
  printf("], \"mul\": [");
  for (int c = 0; c < NHC; c++) printf("%s%u", c ? ", " : "", HC2[c]);
  printf("]}\n");
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: fastexpf_check check|sweep [threads] [step] | dump in.bin out.bin | chunkhash [threads]\n"); return 2; }
  if (!strcmp(argv[1], "chunkhash")) {
    chunkhash(argc > 2 ? atoi(argv[2]) : 8);
    return 0;
  }
  if (!strcmp(argv[1], "dump")) {
    if (argc < 4) return 2;
    dump(argv[2], argv[3]);
    return 0;
  }
  sweep = !strcmp(argv[1], "sweep");
  const int threads = argc > 2 ? atoi(argv[2]) : 8;
  if (argc > 3) step = strtoull(argv[3], NULL, 10);
  if (step < 1) step = 1;
  if (sweep && (step != 1 || crexp_selftest() != 0)) { fprintf(stderr, "sweep: step must be 1 and crexp_selftest must pass\n"); return 2; }
  // chunks: each range cut into CHUNK-sized pieces; with step > 1 the global sequence u = 0, step, 2 step, ... is kept
  size_t cap = 4096 + NR;
  chunks = (Chunk *)calloc(cap + 8, sizeof(Chunk));
  for (int r = 0; r < NR; r++) {
    uint64_t a = RANGES[r].a, b = (uint64_t)RANGES[r].b + 1;
    if (step > 1) a = (a + step - 1) / step * step;
    for (uint64_t s = a; s < b; s += (uint64_t)CHUNK * step) {
      Chunk *C = &chunks[nchunks++];
      C->range = r;
      C->a = s;
      C->b = s + (uint64_t)CHUNK * step < b ? s + (uint64_t)CHUNK * step : b;
    }
  }
  pthread_t th[64];
  const int T = threads < 1 ? 1 : threads > 64 ? 64 : threads;
  for (int i = 0; i < T; i++) pthread_create(&th[i], NULL, worker, NULL);
  for (int i = 0; i < T; i++) pthread_join(th[i], NULL);
  // merge in input-bit order (chunks are already sorted by range, ranges are not in bit order: sort by a)
  Chunk **ord = (Chunk **)malloc(nchunks * sizeof(Chunk *));
  for (size_t i = 0; i < nchunks; i++) ord[i] = &chunks[i];
  for (size_t i = 1; i < nchunks; i++) { Chunk *c = ord[i]; size_t j = i; while (j > 0 && ord[j - 1]->a > c->a) { ord[j] = ord[j - 1]; j--; } ord[j] = c; }
  uint64_t H = 0, tot[7] = {0};
  for (size_t i = 0; i < nchunks; i++) {
    H = H * 0x9E3779B97F4A7C15ull + ord[i]->hash;
    tot[0] += ord[i]->n; tot[1] += ord[i]->mis_portable; tot[2] += ord[i]->mis_neon; tot[3] += ord[i]->mis_neon_mixed;
    tot[4] += ord[i]->mis_array; tot[5] += ord[i]->nan_bad;
  }
  const int st = fastexpf_selftest();
  printf("{\"mode\": \"%s\", \"step\": %" PRIu64 ", \"neon\": %d, \"fma\": %d, \"selftest_bad\": %d, \"n\": %" PRIu64
         ", \"mismatch_portable\": %" PRIu64 ", \"mismatch_neon\": %" PRIu64 ", \"mismatch_neon_mixed_lanes\": %" PRIu64
         ", \"mismatch_array\": %" PRIu64 ", \"nan_bad\": %" PRIu64 ", \"hash\": \"%016" PRIx64 "\"",
         sweep ? "sweep" : "check", step, FASTEXPF_NEON, FASTEXPF_FMA, st, tot[0], tot[1], tot[2], tot[3], tot[4], tot[5], H);
  int ok = st == 0 && tot[1] == 0 && tot[2] == 0 && tot[3] == 0 && tot[4] == 0 && tot[5] == 0;
  if (sweep) {
    printf(", \"ranges\": [");
    double gmax = 0;
    uint64_t gd2 = 0, gamb = 0, ginf = 0, gmono = 0;
    for (int r = 0; r < NR; r++) {
      double maxulp = 0, sum = 0, maxrel = 0;
      uint32_t worst = 0;
      uint64_t n = 0, oh = 0, oo = 0, nr = 0, d1 = 0, d2 = 0, amb = 0, ib = 0, mb = 0;
      uint32_t ax[4];
      int na = 0;
      for (size_t i = 0; i < nchunks; i++) {
        const Chunk *C = ord[i];
        if (C->range != r) continue;
        n += C->n; sum += C->sumulp; oh += C->over_half; oo += C->over_one; nr += C->not_rn; d1 += C->d1; d2 += C->d2plus; ib += C->inf_bad; mb += C->mono_bad;
        for (uint64_t k = 0; k < C->amb && k < 4 && na < 4; k++) ax[na++] = C->ambx[k];
        amb += C->amb;
        if (C->maxulp > maxulp) { maxulp = C->maxulp; worst = C->worst; }
        if (C->maxrel > maxrel) maxrel = C->maxrel;
      }
      gmax = maxulp > gmax ? maxulp : gmax; gd2 += d2; gamb += amb; ginf += ib; gmono += mb;
      printf("%s\n {\"range\": \"%s\", \"bits\": [\"0x%08x\", \"0x%08x\"], \"x\": [\"%.9g\", \"%.9g\"], \"n\": %" PRIu64 ", \"max_ulp\": %.6f, \"worst_x\": \"%a\", \"worst_x_bits\": \"0x%08x\", "
             "\"mean_ulp\": %.4f, \"over_half_ulp\": %" PRIu64 ", \"over_one_ulp\": %" PRIu64 ", \"not_rn\": %" PRIu64 ", \"one_ulp_from_rn\": %" PRIu64
             ", \"two_or_more_ulp_from_rn\": %" PRIu64 ", \"max_rel_normal\": %.3e, \"rn_ambiguous\": %" PRIu64 ", \"inf_or_zero_wrong\": %" PRIu64 ", \"monotone_violations\": %" PRIu64 ", \"ambiguous_x\": [",
             r ? "," : "", RANGES[r].name, RANGES[r].a, RANGES[r].b, (double)fb(RANGES[r].a), (double)fb(RANGES[r].b), n, maxulp, (double)fb(worst), worst,
             n ? sum / (double)n : 0.0, oh, oo, nr, d1, d2, maxrel, amb, ib, mb);
      for (int k = 0; k < na; k++) printf("%s\"0x%08x\"", k ? ", " : "", ax[k]);
      printf("]}");
    }
    printf("], \"max_ulp\": %.6f, \"two_or_more_ulp_from_rn\": %" PRIu64 ", \"rn_ambiguous\": %" PRIu64 ", \"inf_or_zero_wrong\": %" PRIu64
           ", \"monotone_violations\": %" PRIu64, gmax, gd2, gamb, ginf, gmono);
    ok = ok && gd2 == 0 && ginf == 0 && gmax < 1.5 && gmono == 0;
  }
  printf(", \"passed\": %s}\n", ok ? "true" : "false");
  return 0;
}
