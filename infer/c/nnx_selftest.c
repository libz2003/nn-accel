/* nnx_selftest.c -- nnx_selftest(): does this build compute the spec's bits? (DESIGN.md §6.3)
 *   crexp's own self-test; the rsilu coefficients, double and float32, and the qsilu constant a, double and float32 (§2.7); the rtanh
 *   constants of the MLP's tanh (1.6.0: c, p0..p9, q0..q10, nnx__rtanh_consts_ok); sqrt correctly rounded on a few inputs; no FTZ / DAZ (subnormal
 *   results and inputs survive); the kernel probes (nnx__kprobe, c/nnx_probe.h: double intermediates of the production kernels
 *   bit for bit, on inputs where a reordered sum, a reciprocal, a fused product or a max instruction changes them; review R2);
 *   the golden models of common/spec/golden (c/nnx_golden.h): outputs compared by sha256. */
#include <stdlib.h>

#include "nnx_internal.h"
#include "nnx_golden.h"

static int golden_case(const nnx_golden_case *g) {
  nnx_model *m = NULL;
  nnx_error err;
  if (nnx_load(g->json, g->json_len, NULL, 0, &m, &err) != NNX_OK) return 1;
  const nnx_info *I = nnx_model_info(m);
  float *X = (float *)malloc(g->nx * sizeof(float) + 4);
  size_t ny = 0;
  if (I->kind == NNX_KIND_MLP) ny = (size_t)g->n * I->mlp_out;
  else ny = (size_t)I->n_ctx + (I->has_cand ? (size_t)g->k * I->n_cand : 0);
  float *Y = (float *)malloc(ny * sizeof(float) + 4);
  void *cache = NULL;
  int bad = !X || !Y;
  if (!bad) memcpy(X, g->x, g->nx * sizeof(float));
  if (!bad && I->kind == NNX_KIND_MLP) {
    for (int r = 0; r < g->n && !bad; r++)
      bad = nnx_mlp(m, NULL, X + (size_t)r * I->mlp_in, (size_t)I->mlp_in, Y + (size_t)r * I->mlp_out, NULL, 0) != NNX_OK;
  } else if (!bad) {
    if (I->cache_bytes && posix_memalign(&cache, 64, I->cache_bytes) != 0) cache = NULL;
    bad = I->cache_bytes && !cache;
    if (!bad) bad = nnx_context(m, NULL, X, (size_t)I->ctx_dim, cache, I->cache_bytes, I->n_ctx ? Y : NULL) != NNX_OK;
    if (!bad && I->has_cand)
      bad = nnx_cand(m, NULL, cache, I->cache_bytes, X + I->ctx_dim, (size_t)g->k, (size_t)I->cand_dim, Y + I->n_ctx) != NNX_OK;
  }
  if (!bad) {
    char hex[65];
    nnx_sha256_hex(Y, ny * sizeof(float), hex);
    bad = memcmp(hex, g->sha256, 64) != 0;
  }
  free(cache);
  free(X);
  free(Y);
  nnx_model_free(m);
  return bad;
}

int nnx_selftest(void) {
  int bad = 0;
  if (crexp_selftest() != 0) bad++;
  {
    static const uint64_t want[9] = {0x3ff0000000000000ull, 0xbfc47f1ede3bd217ull, 0x3f796ea31d8d831eull, 0x4000000000000000ull, 0x3fe61507b57965aeull,
                                     0x3fd3fe9027e534a2ull, 0x3fc27461670e749eull, 0xbf83aed4ec8ee0f6ull, 0x3f82003460bda4e7ull};
    static const uint32_t want_f[9] = {0x3f800000u, 0xbe23f8f7u, 0x3bcb7519u, 0x40000000u, 0x3f30a83eu, 0x3e9ff481u, 0x3e13a30bu, 0xbc1d76a7u, 0x3c1001a3u};
    const double have[9] = {1.0, RSILU_N1, RSILU_N2, 2.0, RSILU_D1, RSILU_D2, RSILU_D3, RSILU_D4, RSILU_D5};
    const float have_f[9] = {1.0f, RSILU_N1F, RSILU_N2F, 2.0f, RSILU_D1F, RSILU_D2F, RSILU_D3F, RSILU_D4F, RSILU_D5F}; /* the rswiglu gate's */
    for (int i = 0; i < 9; i++) {
      uint64_t b;
      uint32_t bf;
      memcpy(&b, &have[i], 8);
      memcpy(&bf, &have_f[i], 4);
      if (b != want[i]) bad++;
      if (bf != want_f[i]) bad++;
    }
    if (RSILU_TMAX != 1e6 || RSILU_TMAXF != 1e6f) bad++;
  }
  {
    /* the qswiglu gate's constants (1.2.0): a = 0x1.b4dd0800ddac2p+0, its float32 rounding 0x1.b4dd08p+0f, the guard */
    const double a = QSILU_A;
    const float af = QSILU_AF;
    uint64_t b;
    uint32_t bf;
    memcpy(&b, &a, 8);
    memcpy(&bf, &af, 4);
    if (b != 0x3ffb4dd0800ddac2ull) bad++;
    if (bf != 0x3fda6e84u || (float)a != af) bad++;
    if (QSILU_TMAX != 1e6 || QSILU_TMAXF != 1e6f) bad++;
  }
  if (!nnx__rtanh_consts_ok()) bad++; /* the MLP tanh's constants (1.6.0): c, p0..p9, q0..q10 of rtanh.h, bit for bit */
  {
    /* subnormal results and inputs (FTZ / DAZ would flush them); sqrt correctly rounded */
    volatile double a = 0x1p-1022, b = 0x1p-1060, two = 2.0, x2 = 2.0, x3 = 3.0, tiny = 5e-324;
    volatile float fa = 0x1p-126f, fh = 0.5f;
    const double h = a / two;
    if (h != 0x1p-1023) bad++;
    if (b * 0x1p60 != 0x1p-1000) bad++;
    if ((float)(fa * fh) != 0x1p-127f) bad++;
    if (sqrt(x2) != 1.4142135623730951 || sqrt(x3) != 1.7320508075688772 || sqrt(tiny) != 2.2227587494850775e-162) bad++;
  }
  bad += nnx__kprobe(NULL);
  for (int i = 0; i < NNX_GOLDEN_N; i++) bad += golden_case(&nnx_golden[i]);
  return bad;
}
