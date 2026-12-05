/* nnx_load.c -- the weight checks of DESIGN.md §4.3 (same order and codes as js/tfm.js and train/python/nnx_tfm/io.py), packing
 * (§5.4 e: weights transposed to "input-major, outputs padded to 8", stored as double for the transformer and as float for MLPs;
 * both exact), workspaces, file loading, cache reads. */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

#include "nnx_internal.h"
#include "nnx_schema.h"


/* ---------------------------------------------------------------- strict base64 (§4.2) */
static int b64v(unsigned c) {
  if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
  if (c >= 'a' && c <= 'z') return (int)(c - 'a' + 26);
  if (c >= '0' && c <= '9') return (int)(c - '0' + 52);
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}
/* decodes s (n chars) into out (n / 4 * 3 bytes max); returns the byte count, or -1 if not strict base64 */
static long b64_decode_strict(const char *s, size_t n, uint8_t *out) {
  if (n % 4) return -1;
  size_t pad = 0;
  if (n && s[n - 1] == '=') pad++;
  if (n > 1 && s[n - 2] == '=') pad++;
  for (size_t i = 0; i < n - pad; i++)
    if (b64v((unsigned char)s[i]) < 0) return -1; /* also: '=' before the end */
  size_t o = 0;
  for (size_t i = 0; i < n; i += 4) {
    const int a = b64v((unsigned char)s[i]), b = b64v((unsigned char)s[i + 1]);
    const int c = s[i + 2] == '=' ? 0 : b64v((unsigned char)s[i + 2]);
    const int d = s[i + 3] == '=' ? 0 : b64v((unsigned char)s[i + 3]);
    if (a < 0 || b < 0 || c < 0 || d < 0) return -1;
    const uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) | ((uint32_t)c << 6) | (uint32_t)d;
    const int last = i + 4 == n;
    if (last && pad == 2) {
      if (b & 15) return -1;
      out[o++] = (uint8_t)(v >> 16);
    } else if (last && pad == 1) {
      if (c & 3) return -1;
      out[o++] = (uint8_t)(v >> 16);
      out[o++] = (uint8_t)(v >> 8);
    } else {
      out[o++] = (uint8_t)(v >> 16);
      out[o++] = (uint8_t)(v >> 8);
      out[o++] = (uint8_t)v;
    }
  }
  return (long)o;
}

/* ---------------------------------------------------------------- §4.3 checks */
static int check_table(const nnx_config *c, nnx_error *err) {
  const nnx_jv *tt = c->w_tensors;
  if ((int64_t)tt->n != c->nt) {
    nnx_set_err(err, NNX_E_SHAPE, "weights.tensors", "%u tensors, the config implies %d", tt->n, c->nt);
    return NNX_E_SHAPE;
  }
  for (int i = 0; i < c->nt; i++) {
    const nnx_jv *e = &tt->u.a[i];
    const nnx_jv *nm = nnx_jget(e, "name"), *sh = nnx_jget(e, "shape"), *of = nnx_jget(e, "offset");
    const nnx_ltensor *t = &c->lt[i];
    int ok = nm->n == strlen(t->name) && memcmp(nm->u.s, t->name, nm->n) == 0 && of->u.num == (double)t->offset && (int)sh->n == t->nshape;
    for (int k = 0; ok && k < t->nshape; k++) ok = sh->u.a[k].u.num == (double)t->shape[k];
    if (!ok) {
      char p[64];
      snprintf(p, sizeof p, "weights.tensors[%d]", i);
      nnx_set_err(err, NNX_E_SHAPE, p, "differs from the expected %s", t->name);
      return NNX_E_SHAPE;
    }
  }
  if (c->w_bytes != (double)c->bytes) {
    nnx_set_err(err, NNX_E_SHAPE, "weights.bytes", "%.17g != %llu", c->w_bytes, (unsigned long long)c->bytes);
    return NNX_E_SHAPE;
  }
  return 0;
}
/* §2.7: the rsilu.h constants this build compiled in. The MLP's rsilu uses the 9 doubles, the rswiglu gate (since 1.1.0) their
 * float32 roundings (the macros RSILU_*F and the literals 1.0f, 2.0f of rsilu_f / rsilu_f4); both and the guard t > 1e6. */
static int rsilu_coeffs_ok(void) {
  static const uint64_t want[9] = {0x3ff0000000000000ull, 0xbfc47f1ede3bd217ull, 0x3f796ea31d8d831eull, 0x4000000000000000ull, 0x3fe61507b57965aeull,
                                   0x3fd3fe9027e534a2ull, 0x3fc27461670e749eull, 0xbf83aed4ec8ee0f6ull, 0x3f82003460bda4e7ull};
  static const uint32_t want_f[9] = {0x3f800000u, 0xbe23f8f7u, 0x3bcb7519u, 0x40000000u, 0x3f30a83eu, 0x3e9ff481u, 0x3e13a30bu, 0xbc1d76a7u, 0x3c1001a3u};
  const double have[9] = {1.0, RSILU_N1, RSILU_N2, 2.0, RSILU_D1, RSILU_D2, RSILU_D3, RSILU_D4, RSILU_D5};
  const float have_f[9] = {1.0f, RSILU_N1F, RSILU_N2F, 2.0f, RSILU_D1F, RSILU_D2F, RSILU_D3F, RSILU_D4F, RSILU_D5F};
  for (int i = 0; i < 9; i++) {
    uint64_t b;
    uint32_t bf;
    memcpy(&b, &have[i], 8);
    memcpy(&bf, &have_f[i], 4);
    if (b != want[i] || bf != want_f[i]) return 0;
  }
  return RSILU_TMAX == 1e6 && RSILU_TMAXF == 1e6f;
}
/* §2.7 (1.2.0): the qsilu.h constants of the qswiglu gate: a (double, the definition) and its float32 rounding (what qsilu_f /
 * qsilu_f4 use), the guard 1e6 in double and float32 (the literal 2.0f of qsilu_f is checked by the kernel probes). 1.4.0: also
 * the MLP's qsilu activation, which uses the double a and guard (qsilu_d / qsilu_d2; the literal 2.0 is checked by the probes). */
static int qsilu_consts_ok(void) {
  const double a = QSILU_A;
  const float af = QSILU_AF;
  uint64_t b;
  uint32_t bf;
  memcpy(&b, &a, 8);
  memcpy(&bf, &af, 4);
  return b == 0x3ffb4dd0800ddac2ull && bf == 0x3fda6e84u && (float)a == af && QSILU_TMAX == 1e6 && QSILU_TMAXF == 1e6f;
}
/* §2.7 (1.6.0): the rtanh.h constants of the MLP's tanh (rtanh_d / rtanh_d2): the threshold c and the 21 coefficients p0..p9,
 * q0..q10, bit for bit against the hex bits of common/rtanh/rtanh.json (c_hex, p_hex, q_hex). Probe values alone are weak here:
 * q10 + 1 ulp changes 11 results among all float32 inputs in [2^-29, 32) (common/rtanh/README.md). */
int nnx__rtanh_consts_ok(void) {
  static const uint64_t want[22] = {0x4033100000000000ull,
                                    0x3ff0000000000000ull, 0x3fc38b22746f8c5aull, 0x3f7903a957b3316bull, 0x3f19df7ddb8ba369ull, 0x3ea97c623af441c4ull,
                                    0x3e296b1ee35ac003ull, 0x3d99910d16a8a3fcull, 0x3cf830d25f0c6915ull, 0x3c4219c82e035bc8ull, 0x3b6b7cf978146a78ull,
                                    0x3ff0000000000000ull, 0x3fdf1ae68f8d1b82ull, 0x3fa1ce97bad515f9ull, 0x3f4c1bc21000ddddull, 0x3ee3cfdc7202667aull,
                                    0x3e6bae4f1dff70bfull, 0x3de3b017b845d1aaull, 0x3d4b8906f4ca2032ull, 0x3ca0e8b001e5df56ull, 0x3bdbdffdbc633912ull,
                                    0x3aea10f6581b3021ull};
  const double have[22] = {RTANH_C,
                           RTANH_P0, RTANH_P1, RTANH_P2, RTANH_P3, RTANH_P4, RTANH_P5, RTANH_P6, RTANH_P7, RTANH_P8, RTANH_P9,
                           RTANH_Q0, RTANH_Q1, RTANH_Q2, RTANH_Q3, RTANH_Q4, RTANH_Q5, RTANH_Q6, RTANH_Q7, RTANH_Q8, RTANH_Q9, RTANH_Q10};
  for (int i = 0; i < 22; i++) {
    uint64_t b;
    memcpy(&b, &have[i], 8);
    if (b != want[i]) return 0;
  }
  return 1;
}
/* §2.7 (1.1.0): an rswiglu model written by nnx-tfm < 1.1.0 (computed with the double gate) is refused. The producer is
 * meta.producer = "nnx-tfm X.Y.Z..." (written by the library since 1.1.0); fit.py's exports before 1.1.0 have meta.fit and no
 * meta.producer. Returns 0, or NNX_E_UNSUPPORTED with err filled. */
static int old_rswiglu(const nnx_config *c, nnx_error *err) {
  if (c->kind != NNX_KIND_TFM || c->ffn != NNX_FFN_RSWIGLU) return 0;
  const nnx_jv *meta = nnx_jget(c->root, "meta");
  if (!meta || meta->t != NNX_J_OBJ) return 0;
  const nnx_jv *p = nnx_jget(meta, "producer"), *fit = nnx_jget(meta, "fit");
  if (!p) {
    if (fit && fit->t == NNX_J_OBJ) {
      nnx_set_err(err, NNX_E_UNSUPPORTED, "meta.fit",
                  "rswiglu became the float32 gate in nnx-tfm 1.1.0; this file was exported by fit.py before 1.1.0 (double gate): re-export it with nnx-tfm >= 1.1.0 (DESIGN.md §2.7)");
      return NNX_E_UNSUPPORTED;
    }
    return 0;
  }
  if (p->t != NNX_J_STR || p->n < 8 || memcmp(p->u.s, "nnx-tfm ", 8) != 0) return 0;
  long v[3];
  uint32_t k = 8;
  for (int part = 0; part < 3; part++) {
    uint32_t nd = 0;
    v[part] = 0;
    while (k < p->n && p->u.s[k] >= '0' && p->u.s[k] <= '9') {
      if (++nd > 9) return 0;
      v[part] = v[part] * 10 + (p->u.s[k] - '0');
      k++;
    }
    if (nd == 0) return 0;
    if (part < 2) {
      if (k >= p->n || p->u.s[k] != '.') return 0;
      k++;
    }
  }
  if (v[0] > 1 || (v[0] == 1 && v[1] >= 1)) return 0;
  nnx_set_err(err, NNX_E_UNSUPPORTED, "meta.producer",
              "rswiglu became the float32 gate in nnx-tfm 1.1.0; this file was written by nnx-tfm %ld.%ld.%ld (double gate): re-export it with nnx-tfm >= 1.1.0 (DESIGN.md §2.7)",
              v[0], v[1], v[2]);
  return NNX_E_UNSUPPORTED;
}
/* §4.3 3..7 on the binary (already the right length) */
static int check_bin(const nnx_config *c, const uint8_t *bin, size_t len, unsigned flags, char sha_out[65], nnx_error *err) {
  if (len != c->bytes) {
    nnx_set_err(err, NNX_E_FORMAT, "weights", "binary has %zu bytes, expected %llu", len, (unsigned long long)c->bytes);
    return NNX_E_FORMAT;
  }
  nnx_sha256_hex(bin, len, sha_out);
  if (!(flags & NNX_PACK_NOVERIFY) && memcmp(sha_out, c->w_sha, 64) != 0) {
    nnx_set_err(err, NNX_E_CHECKSUM, "weights.sha256", "sha256 %s != %s", sha_out, c->w_sha);
    return NNX_E_CHECKSUM;
  }
  uint64_t end = 0;
  for (int i = 0; i <= c->nt; i++) {
    const uint64_t next = i < c->nt ? (uint64_t)c->lt[i].offset : c->bytes;
    for (uint64_t k = end; k < next; k++)
      if (bin[k]) {
        nnx_set_err(err, NNX_E_FORMAT, "weights", "padding byte %llu is not 0", (unsigned long long)k);
        return NNX_E_FORMAT;
      }
    if (i < c->nt) end = (uint64_t)c->lt[i].offset + 4 * (uint64_t)c->lt[i].numel;
  }
  for (int i = 0; i < c->nt; i++) {
    const uint8_t *p = bin + c->lt[i].offset;
    for (int64_t k = 0; k < c->lt[i].numel; k++) {
      uint32_t u;
      memcpy(&u, p + 4 * k, 4);
      if ((u & 0x7f800000u) == 0x7f800000u) {
        char pth[160];
        snprintf(pth, sizeof pth, "weights.tensors.%s", c->lt[i].name);
        nnx_set_err(err, NNX_E_NONFINITE, pth, "element %lld is not finite", (long long)k);
        return NNX_E_NONFINITE;
      }
    }
  }
  const int rc = old_rswiglu(c, err);
  if (rc) return rc;
  const int uses_rsilu = c->kind == NNX_KIND_TFM ? c->ffn == NNX_FFN_RSWIGLU : c->m_act == NNX_ACT_RSILU;
  if (uses_rsilu && !rsilu_coeffs_ok()) {
    nnx_set_err(err, NNX_E_UNSUPPORTED, "", "rsilu.h coefficients differ from the rswiglu definition (DESIGN.md §2.7)");
    return NNX_E_UNSUPPORTED;
  }
  if (c->kind == NNX_KIND_TFM && c->ffn == NNX_FFN_QSWIGLU && !qsilu_consts_ok()) {
    nnx_set_err(err, NNX_E_UNSUPPORTED, "", "qsilu.h constants differ from the qswiglu definition (DESIGN.md §2.7)");
    return NNX_E_UNSUPPORTED;
  }
  if (c->kind == NNX_KIND_MLP && c->m_act == NNX_ACT_QSILU && !qsilu_consts_ok()) { /* 1.4.0: the MLP's qsilu (qsilu_d / qsilu_d2) */
    nnx_set_err(err, NNX_E_UNSUPPORTED, "", "qsilu.h constants differ from the qsilu definition (DESIGN.md §2.7)");
    return NNX_E_UNSUPPORTED;
  }
  if (c->kind == NNX_KIND_MLP && c->m_act == NNX_ACT_TANH && !nnx__rtanh_consts_ok()) { /* 1.6.0: the MLP's tanh (rtanh_d / rtanh_d2) */
    nnx_set_err(err, NNX_E_UNSUPPORTED, "", "rtanh.h constants differ from the tanh definition (DESIGN.md §2.7)");
    return NNX_E_UNSUPPORTED;
  }
  return 0;
}

/* ---------------------------------------------------------------- packing */
typedef struct {
  uint8_t *base; /* NULL: measure */
  size_t used, cap;
} pk;
static void *palloc(pk *P, size_t bytes) {
  const size_t at = P->used, r = (bytes + 15) & ~(size_t)15;
  P->used += r + NNX_GAP;
  if (!P->base) return NULL;
  if (NNX_GAP) NNX_POISON(P->base + at + bytes, r - bytes + NNX_GAP); /* ASan builds: the slack and a gap after the region */
  return P->base + at;
}
static const float *tensor(const nnx_config *c, const uint8_t *bin, const char *name) {
  const int i = nnx_tensor_index(c, name);
  return i < 0 ? NULL : (const float *)(const void *)(bin + c->lt[i].offset);
}
/* W (nout x nin, row-major float) -> Wt[j * os + col(i)] (double); col(i) = (i / grp) * gstride + i % grp */
static void transpose_d(double *Wt, const float *W, int nout, int nin, int os, int grp, int gstride) {
  memset(Wt, 0, (size_t)nin * os * sizeof(double));
  for (int i = 0; i < nout; i++) {
    const int col = (i / grp) * gstride + i % grp;
    for (int j = 0; j < nin; j++) Wt[(size_t)j * os + col] = (double)W[(size_t)i * nin + j];
  }
}
static void vec_d(double *dst, const float *src, int n, int npad, int grp, int gstride) {
  memset(dst, 0, (size_t)npad * sizeof(double));
  if (!src) return;
  for (int i = 0; i < n; i++) dst[(i / grp) * gstride + i % grp] = (double)src[i];
}

static size_t pack_impl(const nnx_config *c, const uint8_t *bin, unsigned flags, uint8_t *base, nnx_model **out) {
  pk P = {base, 0, 0};
  nnx_model *m = (nnx_model *)palloc(&P, sizeof(nnx_model));
  nnx_model mm; /* dims (measure mode too) */
  memset(&mm, 0, sizeof mm);
  if (!m) m = &mm;
  else memset(m, 0, sizeof *m);
  m->kind = c->kind;
  if (c->kind == NNX_KIND_TFM) {
    const int d = c->d, dp = nnx_up8(d), HD = c->HD, HDp = nnx_up8(HD), h = c->h, hp = nnx_up8(h), C = c->C;
    m->d = d; m->dp = dp; m->L = c->L; m->H = c->H; m->dh = c->dh; m->HD = HD; m->HDp = HDp; m->oq = 3 * HDp;
    m->ffn = c->ffn; m->h = h; m->hp = hp; m->of1 = c->g * hp; m->C = C; m->has_cand = c->has_cand;
    m->n_cand = c->n_cand; m->ncp = nnx_up8(c->n_cand > 0 ? c->n_cand : 1); m->pooled = c->pooled; m->n_ctx = c->n_ctx;
    m->nxp = nnx_up8(c->n_ctx > 0 ? c->n_ctx : 1); m->need_pool = c->pooled || c->n_ctx > 0;
    m->ctx_dim = c->ctx_dim; m->cand_dim = c->cand_dim; m->eps = c->eps;
    m->norm_kind = c->norm_kind; m->norm_bias = c->norm_bias; /* 1.5.0 */
    m->scale = 1.0 / sqrt((double)c->dh);
    int max_in = d > HD ? d : HD, max_pin = 1;
    if (h > max_in) max_in = h;
    for (int p = 0; p < c->nproj; p++) {
      if (c->proj[p].in > max_in) max_in = c->proj[p].in;
      if (c->proj[p].in > max_pin) max_pin = c->proj[p].in;
    }
    m->max_in = max_in;
    m->max_pin = max_pin;
    int mos = m->oq > dp ? m->oq : dp;
    if (m->of1 > mos) mos = m->of1;
    if (m->ncp > mos) mos = m->ncp;
    if (m->nxp > mos) mos = m->nxp;
    m->max_os = mos;
    /* projections */
    m->nproj = c->nproj;
    nnx_pproj *pj = (nnx_pproj *)palloc(&P, (size_t)c->nproj * sizeof(nnx_pproj));
    double **pW = (double **)calloc((size_t)c->nproj + 1, sizeof(double *)), **pB = (double **)calloc((size_t)c->nproj + 1, sizeof(double *));
    if (!pW || !pB) {
      free(pW);
      free(pB);
      return 0;
    }
    for (int p = 0; p < c->nproj; p++) {
      pW[p] = (double *)palloc(&P, (size_t)c->proj[p].in * dp * sizeof(double));
      pB[p] = c->proj[p].bias ? (double *)palloc(&P, (size_t)dp * sizeof(double)) : NULL;
    }
    /* context token groups (part k, projection p) */
    int maxK = 0, nentries = 0;
    for (int t = 0; t < C; t++) {
      if (c->ctx[t].np > maxK) maxK = c->ctx[t].np;
      nentries += c->ctx[t].np;
    }
    int *gk = NULL, *gp = NULL, *gn = NULL, ng = 0;
    int *lastg = (int *)malloc(((size_t)c->nproj + 1) * sizeof(int));
    gk = (int *)malloc(((size_t)nentries + 1) * sizeof(int));
    gp = (int *)malloc(((size_t)nentries + 1) * sizeof(int));
    gn = (int *)calloc((size_t)nentries + 1, sizeof(int));
    int *ent_g = (int *)malloc(((size_t)C * 16 + 1) * sizeof(int));
    if (!lastg || !gk || !gp || !gn || !ent_g) {
      free(lastg); free(gk); free(gp); free(gn); free(ent_g); free(pW); free(pB);
      return 0;
    }
    for (int k = 0; k < maxK; k++) {
      for (int p = 0; p < c->nproj; p++) lastg[p] = -1;
      for (int t = 0; t < C; t++) {
        if (c->ctx[t].np <= k) continue;
        const int p = c->ctx[t].parts[k].proj;
        if (lastg[p] < 0) {
          lastg[p] = ng;
          gk[ng] = k;
          gp[ng] = p;
          ng++;
        }
        ent_g[t * 16 + k] = lastg[p];
        gn[lastg[p]]++;
      }
    }
    m->ngroups = ng;
    nnx_group *groups = (nnx_group *)palloc(&P, (size_t)(ng ? ng : 1) * sizeof(nnx_group));
    int32_t *gtok = (int32_t *)palloc(&P, (size_t)(nentries ? nentries : 1) * sizeof(int32_t));
    nnx_rref *grr = (nnx_rref *)palloc(&P, (size_t)(nentries ? nentries : 1) * sizeof(nnx_rref));
    int32_t *rng = (int32_t *)palloc(&P, (size_t)(2 * c->nrng + 2) * sizeof(int32_t));
    int32_t *ctx_np = (int32_t *)palloc(&P, (size_t)C * sizeof(int32_t));
    double *tctx = c->type_emb ? (double *)palloc(&P, (size_t)C * d * sizeof(double)) : NULL;
    double *tcand = c->type_emb && c->has_cand ? (double *)palloc(&P, (size_t)d * sizeof(double)) : NULL;
    const int cnp = c->has_cand ? c->cand.np : 0;
    m->cand_np = cnp;
    int32_t *cproj = (int32_t *)palloc(&P, (size_t)(cnp ? cnp : 1) * sizeof(int32_t));
    nnx_rref *crr = (nnx_rref *)palloc(&P, (size_t)(cnp ? cnp : 1) * sizeof(nnx_rref));
    /* blocks */
    nnx_pblk *blk = (nnx_pblk *)palloc(&P, (size_t)c->L * sizeof(nnx_pblk));
    typedef struct { double *ln1g, *ln1b, *ln2g, *ln2b, *qkvWt, *qkvb, *projWt, *projb, *ff1Wt, *ff1b, *ff2Wt, *ff2b; } bp;
    bp *B = (bp *)calloc((size_t)c->L, sizeof(bp));
    if (!B) {
      free(lastg); free(gk); free(gp); free(gn); free(ent_g); free(pW); free(pB);
      return 0;
    }
    for (int l = 0; l < c->L; l++) {
      B[l].ln1g = (double *)palloc(&P, (size_t)d * 8);
      B[l].ln1b = c->norm_bias ? (double *)palloc(&P, (size_t)d * 8) : NULL; /* NULL: RMS bias off (1.5.0) */
      B[l].qkvWt = (double *)palloc(&P, (size_t)d * m->oq * 8);
      B[l].qkvb = c->attn_bias ? (double *)palloc(&P, (size_t)m->oq * 8) : NULL;
      B[l].projWt = (double *)palloc(&P, (size_t)HD * dp * 8);
      B[l].projb = c->attn_bias ? (double *)palloc(&P, (size_t)dp * 8) : NULL;
      B[l].ln2g = (double *)palloc(&P, (size_t)d * 8);
      B[l].ln2b = c->norm_bias ? (double *)palloc(&P, (size_t)d * 8) : NULL;
      B[l].ff1Wt = (double *)palloc(&P, (size_t)d * m->of1 * 8);
      B[l].ff1b = c->ffn_bias ? (double *)palloc(&P, (size_t)m->of1 * 8) : NULL;
      B[l].ff2Wt = (double *)palloc(&P, (size_t)h * dp * 8);
      B[l].ff2b = c->ffn_bias ? (double *)palloc(&P, (size_t)dp * 8) : NULL;
    }
    double *lnfg = (double *)palloc(&P, (size_t)d * 8), *lnfb = c->norm_bias ? (double *)palloc(&P, (size_t)d * 8) : NULL;
    double *WcT = NULL, *WpT = NULL, *bc = NULL, *WxT = NULL, *bx = NULL;
    if (c->has_cand) {
      WcT = (double *)palloc(&P, (size_t)d * m->ncp * 8);
      if (c->pooled) WpT = (double *)palloc(&P, (size_t)d * m->ncp * 8);
      bc = (double *)palloc(&P, (size_t)m->ncp * 8);
    }
    if (c->n_ctx) {
      WxT = (double *)palloc(&P, (size_t)d * m->nxp * 8);
      bx = (double *)palloc(&P, (size_t)m->nxp * 8);
    }
    m->ws_bytes = nnx__ws_layout(m, NULL, NULL);
    nnx_ws *ws0 = (flags & NNX_PACK_WS) ? (nnx_ws *)palloc(&P, m->ws_bytes) : NULL;
    if (base) {
      char nm[128];
      for (int p = 0; p < c->nproj; p++) {
        snprintf(nm, sizeof nm, "proj.%.*s.weight", (int)c->proj[p].nlen, c->proj[p].name);
        transpose_d(pW[p], tensor(c, bin, nm), d, c->proj[p].in, dp, d, 0);
        if (pB[p]) {
          snprintf(nm, sizeof nm, "proj.%.*s.bias", (int)c->proj[p].nlen, c->proj[p].name);
          vec_d(pB[p], tensor(c, bin, nm), d, dp, d, 0);
        }
        pj[p].in = c->proj[p].in;
        pj[p].Wt = pW[p];
        pj[p].b = pB[p];
      }
      /* groups: prefix sums, then fill in token order */
      int acc = 0;
      for (int g = 0; g < ng; g++) {
        groups[g].k = gk[g];
        groups[g].proj = gp[g];
        groups[g].n = 0;
        groups[g].first = acc;
        acc += gn[g];
      }
      for (int k = 0; k < maxK; k++)
        for (int t = 0; t < C; t++) {
          if (c->ctx[t].np <= k) continue;
          nnx_group *G = &groups[ent_g[t * 16 + k]];
          gtok[G->first + G->n] = t;
          grr[G->first + G->n] = c->ctx[t].parts[k].rr;
          G->n++;
        }
      memcpy(rng, c->rng, (size_t)(2 * c->nrng) * sizeof(int32_t));
      for (int t = 0; t < C; t++) ctx_np[t] = c->ctx[t].np;
      if (tctx) {
        const float *T = tensor(c, bin, "type_emb.ctx");
        for (int i = 0; i < C * d; i++) tctx[i] = (double)T[i];
      }
      if (tcand) {
        const float *T = tensor(c, bin, "type_emb.cand");
        for (int i = 0; i < d; i++) tcand[i] = (double)T[i];
      }
      for (int k = 0; k < cnp; k++) {
        cproj[k] = c->cand.parts[k].proj;
        crr[k] = c->cand.parts[k].rr;
      }
      for (int l = 0; l < c->L; l++) {
#define T_(s) (snprintf(nm, sizeof nm, "blocks.%d.%s", l, s), tensor(c, bin, nm))
        vec_d(B[l].ln1g, T_("ln1.weight"), d, d, d, 0);
        if (B[l].ln1b) vec_d(B[l].ln1b, T_("ln1.bias"), d, d, d, 0);
        transpose_d(B[l].qkvWt, T_("attn.qkv.weight"), 3 * HD, d, m->oq, HD, HDp);
        if (B[l].qkvb) vec_d(B[l].qkvb, T_("attn.qkv.bias"), 3 * HD, m->oq, HD, HDp);
        transpose_d(B[l].projWt, T_("attn.proj.weight"), d, HD, dp, d, 0);
        if (B[l].projb) vec_d(B[l].projb, T_("attn.proj.bias"), d, dp, d, 0);
        vec_d(B[l].ln2g, T_("ln2.weight"), d, d, d, 0);
        if (B[l].ln2b) vec_d(B[l].ln2b, T_("ln2.bias"), d, d, d, 0);
        transpose_d(B[l].ff1Wt, T_("ffn.ff1.weight"), c->g * h, d, m->of1, h, hp);
        if (B[l].ff1b) vec_d(B[l].ff1b, T_("ffn.ff1.bias"), c->g * h, m->of1, h, hp);
        transpose_d(B[l].ff2Wt, T_("ffn.ff2.weight"), d, h, dp, d, 0);
        if (B[l].ff2b) vec_d(B[l].ff2b, T_("ffn.ff2.bias"), d, dp, d, 0);
#undef T_
        blk[l].ln1g = B[l].ln1g; blk[l].ln1b = B[l].ln1b; blk[l].ln2g = B[l].ln2g; blk[l].ln2b = B[l].ln2b;
        blk[l].qkvWt = B[l].qkvWt; blk[l].qkvb = B[l].qkvb; blk[l].projWt = B[l].projWt; blk[l].projb = B[l].projb;
        blk[l].ff1Wt = B[l].ff1Wt; blk[l].ff1b = B[l].ff1b; blk[l].ff2Wt = B[l].ff2Wt; blk[l].ff2b = B[l].ff2b;
      }
      vec_d(lnfg, tensor(c, bin, "lnf.weight"), d, d, d, 0);
      if (lnfb) vec_d(lnfb, tensor(c, bin, "lnf.bias"), d, d, d, 0);
      if (c->has_cand) {
        transpose_d(WcT, tensor(c, bin, "head.cand.weight"), c->n_cand, d, m->ncp, c->n_cand, 0);
        if (WpT) transpose_d(WpT, tensor(c, bin, "head.cand.pool_weight"), c->n_cand, d, m->ncp, c->n_cand, 0);
        vec_d(bc, tensor(c, bin, "head.cand.bias"), c->n_cand, m->ncp, c->n_cand, 0);
      }
      if (c->n_ctx) {
        transpose_d(WxT, tensor(c, bin, "head.ctx.weight"), c->n_ctx, d, m->nxp, c->n_ctx, 0);
        vec_d(bx, tensor(c, bin, "head.ctx.bias"), c->n_ctx, m->nxp, c->n_ctx, 0);
      }
      m->proj = pj;
      m->groups = groups;
      m->gtok = gtok;
      m->grr = grr;
      m->rng = rng;
      m->ctx_np = ctx_np;
      m->type_ctx = tctx;
      m->type_cand = tcand;
      m->cand_proj = cproj;
      m->cand_rr = crr;
      m->blk = blk;
      m->lnfg = lnfg;
      m->lnfb = lnfb;
      m->WcT = WcT;
      m->WpT = WpT;
      m->bc = bc;
      m->WxT = WxT;
      m->bx = bx;
      m->ws0 = ws0;
    }
    free(lastg); free(gk); free(gp); free(gn); free(ent_g); free(pW); free(pB); free(B);
  } else {
    const int ml = c->m_nh + 1;
    m->ml = ml;
    m->m_in = c->m_in;
    m->m_out = c->m_out;
    m->m_act = c->m_act;
    int maxo = 1, maxi = c->m_in;
    nnx_pmlp *lay = (nnx_pmlp *)palloc(&P, (size_t)ml * sizeof(nnx_pmlp));
    float **LW = (float **)calloc((size_t)ml, sizeof(float *));
    double **LB = (double **)calloc((size_t)ml, sizeof(double *));
    if (!LW || !LB) {
      free(LW);
      free(LB);
      return 0;
    }
    int prev = c->m_in;
    for (int l = 0; l < ml; l++) {
      const int nx = l < c->m_nh ? c->m_hid[l] : c->m_out, os = nnx_up8(nx);
      if (os > maxo) maxo = os;
      if (prev > maxi) maxi = prev;
      LW[l] = (float *)palloc(&P, (size_t)prev * os * sizeof(float));
      LB[l] = c->m_bias ? (double *)palloc(&P, (size_t)os * sizeof(double)) : NULL;
      prev = nx;
    }
    m->m_maxo = maxo;
    m->m_maxi = maxi;
    m->ws_bytes = nnx__ws_layout(m, NULL, NULL);
    nnx_ws *ws0 = (flags & NNX_PACK_WS) ? (nnx_ws *)palloc(&P, m->ws_bytes) : NULL;
    if (base) {
      char nm[64];
      prev = c->m_in;
      for (int l = 0; l < ml; l++) {
        const int nx = l < c->m_nh ? c->m_hid[l] : c->m_out, os = nnx_up8(nx);
        snprintf(nm, sizeof nm, "mlp.%d.weight", l);
        const float *W = tensor(c, bin, nm);
        memset(LW[l], 0, (size_t)prev * os * sizeof(float));
        for (int i = 0; i < nx; i++)
          for (int j = 0; j < prev; j++) LW[l][(size_t)j * os + i] = W[(size_t)i * prev + j];
        if (LB[l]) {
          snprintf(nm, sizeof nm, "mlp.%d.bias", l);
          vec_d(LB[l], tensor(c, bin, nm), nx, os, nx, 0);
        }
        lay[l].nin = prev;
        lay[l].nout = nx;
        lay[l].os = os;
        lay[l].Wt = LW[l];
        lay[l].b = LB[l];
        lay[l].finite = nnx__all_finite(LW[l], (size_t)prev * os); /* 1 (E_NONFINITE otherwise); the zero skip relies on it */
        prev = nx;
      }
      m->mlay = lay;
      m->ws0 = ws0;
    }
    free(LW);
    free(LB);
  }
  m->cache_bytes = (size_t)c->cache_bytes;
  if (out) *out = base ? m : NULL;
  return P.used;
}

int nnx_packed_size(const nnx_config *cfg, unsigned flags, size_t *bytes) {
  if (!cfg || !bytes) return NNX_E_ARG;
  const size_t n = pack_impl(cfg, NULL, flags, NULL, NULL);
  if (!n) return NNX_E_NOMEM;
  *bytes = n;
  return NNX_OK;
}

static void fill_info(nnx_model *m, const nnx_config *c, const char *sha, unsigned flags) {
  nnx_info *I = &m->info;
  memset(I, 0, sizeof *I);
  I->kind = c->kind;
  if (c->kind == NNX_KIND_TFM) {
    I->d = c->d; I->layers = c->L; I->heads = c->H; I->head_dim = c->dh; I->ffn_kind = c->ffn; I->ffn_hidden = c->h;
    I->ffn_bias = c->ffn_bias; I->attn_bias = c->attn_bias; I->type_embedding = c->type_emb;
    I->ctx_tokens = c->C; I->ctx_dim = c->ctx_dim; I->cand_dim = c->cand_dim; I->n_cand = c->n_cand; I->n_ctx = c->n_ctx;
    I->has_cand = c->has_cand; I->pooled = c->pooled; I->eps = c->eps;
    I->norm_kind = c->norm_kind; I->norm_bias = c->norm_bias; /* 1.5.0 */
  } else {
    I->mlp_in = c->m_in; I->mlp_out = c->m_out; I->mlp_layers = c->m_nh + 1; I->mlp_act = c->m_act; I->mlp_bias = c->m_bias;
  }
  I->params = (size_t)c->params;
  I->bytes = (size_t)c->bytes;
  I->cache_bytes = (size_t)c->cache_bytes;
  I->ws_bytes = m->ws_bytes;
  I->packed_bytes = m->bytes;
  memcpy(I->sha256, sha, 65);
  nnx_model_id(c, sha, I->model_id);
  uint64_t id8 = 0;
  for (int i = 0; i < 8; i++) {
    const char h = I->model_id[2 * i], l = I->model_id[2 * i + 1];
    const unsigned hv = (unsigned)(h <= '9' ? h - '0' : h - 'a' + 10), lv = (unsigned)(l <= '9' ? l - '0' : l - 'a' + 10);
    id8 |= (uint64_t)((hv << 4) | lv) << (8 * i);
  }
  m->id8 = id8;
  (void)flags;
}

int nnx_pack(const nnx_config *cfg, const void *bin, size_t bin_len, unsigned flags, void *mem, size_t mem_len, nnx_model **out,
             nnx_error *err) {
  if (err) {
    err->code = 0;
    err->path[0] = 0;
    err->msg[0] = 0;
  }
  if (!cfg || !out) {
    nnx_set_err(err, NNX_E_ARG, "", "cfg / out is NULL");
    return NNX_E_ARG;
  }
  *out = NULL;
  int rc = check_table(cfg, err);
  if (rc) return rc;
  uint8_t *dec = NULL;
  const uint8_t *b = (const uint8_t *)bin;
  size_t blen = bin_len;
  if (cfg->b64) {
    if (bin) {
      nnx_set_err(err, NNX_E_ARG, "weights", "the config embeds its weights (weights.base64): do not pass weights");
      return NNX_E_ARG;
    }
    dec = (uint8_t *)malloc(cfg->b64_len / 4 * 3 + 1);
    if (!dec) {
      nnx_set_err(err, NNX_E_NOMEM, "", "out of memory");
      return NNX_E_NOMEM;
    }
    const long n = b64_decode_strict(cfg->b64, cfg->b64_len, dec);
    if (n < 0) {
      free(dec);
      nnx_set_err(err, NNX_E_FORMAT, "weights.base64", "not strict base64");
      return NNX_E_FORMAT;
    }
    b = dec;
    blen = (size_t)n;
  } else if (!bin) {
    nnx_set_err(err, NNX_E_ARG, "weights", "pass the bytes of %.*s", (int)cfg->file_len, cfg->file);
    return NNX_E_ARG;
  }
  if (((uintptr_t)b & 3) && blen) { /* the caller's bytes may sit at any address: pack from an aligned copy (float reads) */
    uint8_t *al = (uint8_t *)malloc(blen);
    if (!al) {
      free(dec);
      nnx_set_err(err, NNX_E_NOMEM, "", "out of memory");
      return NNX_E_NOMEM;
    }
    memcpy(al, b, blen);
    free(dec);
    dec = al;
    b = al;
  }
  char sha[65];
  rc = check_bin(cfg, b, blen, flags, sha, err);
  if (rc) {
    free(dec);
    return rc;
  }
  const size_t need = pack_impl(cfg, NULL, flags, NULL, NULL);
  if (!need) {
    free(dec);
    nnx_set_err(err, NNX_E_NOMEM, "", "out of memory");
    return NNX_E_NOMEM;
  }
  if (!mem || ((uintptr_t)mem & 15) || mem_len < need) {
    free(dec);
    nnx_set_err(err, NNX_E_ARG, "", "mem must be 16-byte aligned with >= %zu bytes", need);
    return NNX_E_ARG;
  }
  nnx_model *m = NULL;
  NNX_UNPOISON(mem, mem_len);
  const size_t used = pack_impl(cfg, b, flags, (uint8_t *)mem, &m);
  free(dec);
  if (!used || !m) {
    nnx_set_err(err, NNX_E_NOMEM, "", "out of memory");
    return NNX_E_NOMEM;
  }
  m->magic = NNX_MODEL_MAGIC;
  m->self = mem;
  m->bytes = mem_len;
  m->malloced = 0;
  fill_info(m, cfg, sha, flags);
  if (m->ws0) nnx__ws_layout(m, m->ws0, (uint8_t *)m->ws0);
  *out = m;
  return NNX_OK;
}

nnx_model *nnx_model_at(void *mem, size_t len) {
  if (!mem || len < sizeof(nnx_model) || ((uintptr_t)mem & 15)) return NULL;
  nnx_model *m = (nnx_model *)mem;
  if (m->magic != NNX_MODEL_MAGIC || m->self != mem || m->bytes != len) return NULL;
  return m;
}

int nnx_load(const char *json, size_t json_len, const void *bin, size_t bin_len, nnx_model **out, nnx_error *err) {
  if (!out) {
    nnx_set_err(err, NNX_E_ARG, "", "out is NULL");
    return NNX_E_ARG;
  }
  *out = NULL;
  nnx_config *c = NULL;
  int rc = nnx_parse(json, json_len, &c, err);
  if (rc) return rc;
  size_t need = 0;
  rc = nnx_packed_size(c, NNX_PACK_WS, &need);
  if (rc) {
    nnx_config_free(c);
    nnx_set_err(err, rc, "", "out of memory");
    return rc;
  }
  void *mem = NULL;
  if (posix_memalign(&mem, 64, need ? need : 16) != 0) mem = NULL;
  if (!mem) {
    nnx_config_free(c);
    nnx_set_err(err, NNX_E_NOMEM, "", "out of memory (%zu bytes)", need);
    return NNX_E_NOMEM;
  }
  rc = nnx_pack(c, bin, bin_len, NNX_PACK_WS, mem, need, out, err);
  nnx_config_free(c);
  if (rc) {
    free(mem);
    return rc;
  }
  (*out)->malloced = 1;
  return NNX_OK;
}

static int read_file(const char *path, uint8_t **data, size_t *len) {
  FILE *f = fopen(path, "rb");
  if (!f) return NNX_E_IO;
  uint8_t *buf = NULL;
  size_t n = 0, cap = 0;
  for (;;) {
    if (cap - n < 65536) {
      const size_t nc = cap ? cap * 2 : 1 << 20;
      if (nc > ((size_t)1 << 34)) {
        free(buf);
        fclose(f);
        return NNX_E_NOMEM;
      }
      uint8_t *nb = (uint8_t *)realloc(buf, nc);
      if (!nb) {
        free(buf);
        fclose(f);
        return NNX_E_NOMEM;
      }
      buf = nb;
      cap = nc;
    }
    const size_t k = fread(buf + n, 1, cap - n, f);
    n += k;
    if (k == 0) break;
  }
  const int bad = ferror(f);
  fclose(f);
  if (bad) {
    free(buf);
    return NNX_E_IO;
  }
  *data = buf;
  *len = n;
  return 0;
}

int nnx_load_file(const char *json_path, nnx_model **out, nnx_error *err) {
  if (!json_path || !out) {
    nnx_set_err(err, NNX_E_ARG, "", "json_path / out is NULL");
    return NNX_E_ARG;
  }
  *out = NULL;
  uint8_t *js = NULL, *bin = NULL;
  size_t jn = 0, bn = 0;
  int rc = read_file(json_path, &js, &jn);
  if (rc) {
    nnx_set_err(err, rc, "", "cannot read %s", json_path);
    return rc;
  }
  nnx_config *c = NULL;
  rc = nnx_parse((const char *)js, jn, &c, err);
  free(js);
  if (rc) return rc;
  if (c->has_file) {
    /* the .bin next to the JSON; the name matches the file pattern (no '/', no "..") */
    const char *slash = strrchr(json_path, '/');
    const size_t dl = slash ? (size_t)(slash - json_path + 1) : 0;
    char *bp = (char *)malloc(dl + c->file_len + 1);
    if (!bp) {
      nnx_config_free(c);
      nnx_set_err(err, NNX_E_NOMEM, "", "out of memory");
      return NNX_E_NOMEM;
    }
    memcpy(bp, json_path, dl);
    memcpy(bp + dl, c->file, c->file_len);
    bp[dl + c->file_len] = 0;
    rc = read_file(bp, &bin, &bn);
    if (rc) {
      nnx_set_err(err, rc, "weights.file", "cannot read %s", bp);
      free(bp);
      nnx_config_free(c);
      return rc;
    }
    free(bp);
  }
  size_t need = 0;
  rc = nnx_packed_size(c, NNX_PACK_WS, &need);
  void *mem = NULL;
  if (!rc && posix_memalign(&mem, 64, need ? need : 16) != 0) mem = NULL;
  if (rc || !mem) {
    free(bin);
    nnx_config_free(c);
    nnx_set_err(err, NNX_E_NOMEM, "", "out of memory");
    return NNX_E_NOMEM;
  }
  rc = nnx_pack(c, c->has_file ? (bin ? bin : (const uint8_t *)"") : NULL, bn, NNX_PACK_WS, mem, need, out, err);
  free(bin);
  nnx_config_free(c);
  if (rc) {
    free(mem);
    return rc;
  }
  (*out)->malloced = 1;
  return NNX_OK;
}

void nnx_model_free(nnx_model *m) {
  if (m && m->magic == NNX_MODEL_MAGIC && m->malloced) {
    void *p = m->self;
    const size_t n = m->bytes;
    m->magic = 0;
    NNX_UNPOISON(p, n);
    free(p);
  }
}
const nnx_info *nnx_model_info(const nnx_model *m) { return m && m->magic == NNX_MODEL_MAGIC ? &m->info : NULL; }
size_t nnx_ws_size(const nnx_model *m) { return m && m->magic == NNX_MODEL_MAGIC ? m->ws_bytes : 0; }
nnx_ws *nnx_ws_init(const nnx_model *m, void *mem, size_t len) {
  if (!m || m->magic != NNX_MODEL_MAGIC || !mem || ((uintptr_t)mem & 15) || len < m->ws_bytes) return NULL;
  nnx__ws_layout(m, (nnx_ws *)mem, (uint8_t *)mem);
  return (nnx_ws *)mem;
}
nnx_ws *nnx_ws_default(const nnx_model *m) { return m && m->magic == NNX_MODEL_MAGIC ? m->ws0 : NULL; }
size_t nnx_cache_size(const nnx_model *m) { return m && m->magic == NNX_MODEL_MAGIC ? m->cache_bytes : 0; }

int nnx_cache_read(const nnx_model *m, const void *cache, size_t cache_len, int what, int layer, void *out, size_t out_len) {
  if (!m || m->magic != NNX_MODEL_MAGIC) return NNX_E_ARG;
  if (m->kind != NNX_KIND_TFM || !m->has_cand) return NNX_E_STATE;
  if (!cache || cache_len < m->cache_bytes || ((uintptr_t)cache & 7) || !out) return NNX_E_ARG;
  const uint8_t *cb = (const uint8_t *)cache;
  const uint64_t *hdr = (const uint64_t *)cache;
  if (what == NNX_CACHE_HDR) {
    if (out_len < 32) return NNX_E_ARG;
    memcpy(out, cb, 32);
    return NNX_OK;
  }
  if (hdr[0] != NNX_CACHE_MAGIC || hdr[1] != m->id8 || hdr[2] != (uint64_t)m->C) return NNX_E_STATE;
  const size_t ub = m->pooled ? 8 * (size_t)m->n_cand : 0, kv = (size_t)m->C * m->HD * 4;
  if (what == NNX_CACHE_U) {
    if (!m->pooled) return NNX_E_STATE;
    if (out_len < ub) return NNX_E_ARG;
    memcpy(out, cb + 32, ub);
    return NNX_OK;
  }
  if (what != NNX_CACHE_K && what != NNX_CACHE_V) return NNX_E_ARG;
  if (layer < 0 || layer >= m->L || out_len < kv) return NNX_E_ARG;
  memcpy(out, cb + 32 + ub + (size_t)layer * 2 * kv + (what == NNX_CACHE_V ? kv : 0), kv);
  return NNX_OK;
}
