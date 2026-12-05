/* nnx_fwd.c -- the forward passes of DESIGN.md §5.2 (context with K / V cache, candidates single and batched, MLP), bit-identical
 * to js/tfm.js. Rules (§5.4): every lane / scalar runs exactly the §5.2 operation sequence; vectorization only across outputs,
 * tokens, candidates, keys (scores) or e (attention outputs); fma only where the product is exact (float32 x float32: W.x, q.k);
 * an NNX_KEEP barrier after every inexact product that is followed by an add (p_j.v, LayerNorm, q.q, scores x scale), so
 * -ffp-contract=on / fast give the same bits; softmax max via FMAXNM or compare + select (never FMAX); ReLU via compare + select;
 * zero inputs are skipped only in MLPs, with the dense recomputation of +-0 results (§5.4 c). Head dim 8 (NEON): two query rows
 * of a head at once (att_head -> att_two; §5.4 f), each row's operations unchanged. The rswiglu gate (since 1.1.0) and
 * the qswiglu gate (since 1.2.0) are float32 (§5.2 (4)): a', c' rounded once from the double ff1 outputs, then rsilu.h's
 * rswiglu_ff_gate / qsilu.h's qswiglu_ff_gate (their own barriers); the MLP's rsilu stays the double rsilu_d / rsilu_d2, and the
 * MLP's qsilu (since 1.4.0) is the double qsilu_d / qsilu_d2, the MLP's tanh (since 1.6.0) the double rtanh_d / rtanh_d2 (rtanh.h).
 * NNX_TEST_BREAK=k (tests only) introduces one deviation each (DESIGN.md §8 T2), to show the trace catches it. */
#include <stdlib.h>

#include "nnx_internal.h"

#if NNX_TEST_BREAK == 4
#define NNX_EXP(x) exp(x) /* break 4: libm exp (not correctly rounded) */
#else
#define NNX_EXP(x) crexp(x)
#endif

/* ================================================================ workspace layout */
typedef struct {
  uint8_t *base;
  size_t used;
} wl;
static void *wa(wl *L, size_t bytes) {
  const size_t at = L->used, r = (bytes + 15) & ~(size_t)15;
  L->used += r + NNX_GAP;
  if (!L->base) return NULL;
  if (NNX_GAP) NNX_POISON(L->base + at + bytes, r - bytes + NNX_GAP); /* ASan builds: slack + gap after every buffer */
  return L->base + at;
}
size_t nnx__ws_layout(const nnx_model *m, nnx_ws *ws, uint8_t *base) {
  wl L = {base, 0};
  if (base && NNX_GAP) NNX_UNPOISON(base, m->ws_bytes); /* re-layout of the same memory */
  nnx_ws *w = (nnx_ws *)wa(&L, sizeof(nnx_ws));
  if (w) {
    memset(w, 0, sizeof *w);
    w->magic = NNX_WS_MAGIC;
    w->m = m;
    w->self = base;
  }
  if (m->kind == NNX_KIND_TFM) {
    const int d = m->d, C = m->C, HD = m->HD, R = NNX_RB, KB = NNX_KB;
    const int CK = C > KB ? C : KB, Cp = (C + 2) & ~1, dhp = (m->dh + 1) & ~1;
    const size_t q = (size_t)C * HD > (size_t)KB * 3 * HD ? (size_t)C * HD : (size_t)KB * 3 * HD;
    float *tok = (float *)wa(&L, (size_t)CK * d * 4);
    float *xt = (float *)wa(&L, (size_t)R * d * 4);
    float *qb = (float *)wa(&L, q * 4);
    float *ob = (float *)wa(&L, (size_t)CK * HD * 4);
    float *kb = m->has_cand ? NULL : (float *)wa(&L, (size_t)C * HD * 4);
    float *vb = m->has_cand ? NULL : (float *)wa(&L, (size_t)C * HD * 4);
    float *hid = (float *)wa(&L, (size_t)R * m->h * 4);
    float *gf = nnx_ffn_f32gate(m->ffn) ? (float *)wa(&L, (size_t)2 * m->hp * 4) : NULL;
    float *gin = (float *)wa(&L, (size_t)R * m->max_pin * 4);
    float *mp = (float *)wa(&L, (size_t)m->dp * 4);
    double *Y = (double *)wa(&L, (size_t)R * m->max_os * 8);
    double *xd = (double *)wa(&L, (size_t)R * (m->max_in + 2) * 8);
    double *att = (double *)wa(&L, (size_t)(2 * (C + 4) + 6 * dhp) * 8); /* att_head: att and q / k / v of two rows */
    double *Kt = (double *)wa(&L, (size_t)m->dh * Cp * 8);
    double *Vh = (double *)wa(&L, (size_t)C * HD * 8); /* V of all heads as doubles (v_all) */
    double *S = (double *)wa(&L, (size_t)d * 8);
    double *ub = (double *)wa(&L, (size_t)m->ncp * 8);
    if (w) {
      w->tok = tok; w->xt = xt; w->qb = qb; w->ob = ob; w->kb = kb; w->vb = vb; w->hid = hid; w->gf = gf; w->gin = gin; w->mp = mp;
      w->Y = Y; w->xd = xd; w->att = att; w->Kt = Kt; w->Vh = Vh; w->S = S; w->ub = ub;
    }
  } else {
    /* NNX_MB rows (nnx_mlp_batch; nnx_mlp uses row 0): Y, h0, h1 rows of m_maxo; idx: the nonzero inputs of each row, then their
     * union; xd: the union's input values of the rows (doubles, input-major), before that the union scan's masks (nin / 4 bytes) */
    const size_t MB = NNX_MB;
    double *Y = (double *)wa(&L, MB * m->m_maxo * 8);
    float *h0 = (float *)wa(&L, MB * m->m_maxo * 4), *h1 = (float *)wa(&L, MB * m->m_maxo * 4);
    int32_t *idx = (int32_t *)wa(&L, (MB + 1) * m->m_maxi * 4);
    double *xd = (double *)wa(&L, MB * m->m_maxi * 8);
    if (w) {
      w->Y = Y;
      w->h0 = h0;
      w->h1 = h1;
      w->idx = idx;
      w->xd = xd;
    }
  }
  uint64_t *tr = NNX_TRACE_ON ? (uint64_t *)wa(&L, NNX_TRACE_KMAX * 8) : NULL;
  if (w) {
    w->tr_out = tr;
    w->bytes = L.used;
  }
  (void)ws;
  return L.used;
}

/* ================================================================ linear layers
 * Y[t * ys + i] = DOT(b[i] or +0; W row i; X row t) for i < os (os a multiple of 8), t < nt: for j = 0, 1, ..., nin - 1,
 * s = s + W[i][j] * x[t][j], where the product of two floats is exact in double, so each step is one fma (= the JS
 * `s += W * x`). Wt is input-major: Wt[j * ldw + i]. xd: scratch for nt * (nin + 2) doubles. */
static void lin(const double *Wt, size_t ldw, int os, const double *b, int nin, const float *X, size_t xs, int nt, double *Y, size_t ys,
                double *xd) {
#if NNX_NEON
  const float64x2_t z = vdupq_n_f64(0.0);
  const int nx = (nin + 1) & ~1, nin2 = nin & ~1;
  for (int t = 0; t < nt; t++) {
    const float *xr = X + (size_t)t * xs;
    double *dr = xd + (size_t)t * nx;
    for (int j = 0; j < nin; j++) dr[j] = (double)xr[j];
    if (nx != nin) dr[nin] = 0.0;
  }
  int t = 0;
  for (; t + 4 <= nt; t += 4) {
    const double *x0 = xd + (size_t)t * nx, *x1 = x0 + nx, *x2 = x1 + nx, *x3 = x2 + nx;
    for (int i = 0; i < os; i += 8) {
      const float64x2_t b0 = b ? vld1q_f64(b + i) : z, b1 = b ? vld1q_f64(b + i + 2) : z, b2 = b ? vld1q_f64(b + i + 4) : z, b3 = b ? vld1q_f64(b + i + 6) : z;
      float64x2_t a00 = b0, a01 = b1, a02 = b2, a03 = b3, a10 = b0, a11 = b1, a12 = b2, a13 = b3;
      float64x2_t a20 = b0, a21 = b1, a22 = b2, a23 = b3, a30 = b0, a31 = b1, a32 = b2, a33 = b3;
      const double *w = Wt + i;
      int j = 0;
      for (; j < nin2; j += 2, w += 2 * ldw) {
        const float64x2_t s0 = vld1q_f64(x0 + j), s1 = vld1q_f64(x1 + j), s2 = vld1q_f64(x2 + j), s3 = vld1q_f64(x3 + j);
        float64x2_t w0 = vld1q_f64(w), w1 = vld1q_f64(w + 2), w2 = vld1q_f64(w + 4), w3 = vld1q_f64(w + 6);
        a00 = vfmaq_laneq_f64(a00, w0, s0, 0); a01 = vfmaq_laneq_f64(a01, w1, s0, 0); a02 = vfmaq_laneq_f64(a02, w2, s0, 0); a03 = vfmaq_laneq_f64(a03, w3, s0, 0);
        a10 = vfmaq_laneq_f64(a10, w0, s1, 0); a11 = vfmaq_laneq_f64(a11, w1, s1, 0); a12 = vfmaq_laneq_f64(a12, w2, s1, 0); a13 = vfmaq_laneq_f64(a13, w3, s1, 0);
        a20 = vfmaq_laneq_f64(a20, w0, s2, 0); a21 = vfmaq_laneq_f64(a21, w1, s2, 0); a22 = vfmaq_laneq_f64(a22, w2, s2, 0); a23 = vfmaq_laneq_f64(a23, w3, s2, 0);
        a30 = vfmaq_laneq_f64(a30, w0, s3, 0); a31 = vfmaq_laneq_f64(a31, w1, s3, 0); a32 = vfmaq_laneq_f64(a32, w2, s3, 0); a33 = vfmaq_laneq_f64(a33, w3, s3, 0);
        const double *w_ = w + ldw;
        w0 = vld1q_f64(w_); w1 = vld1q_f64(w_ + 2); w2 = vld1q_f64(w_ + 4); w3 = vld1q_f64(w_ + 6);
        a00 = vfmaq_laneq_f64(a00, w0, s0, 1); a01 = vfmaq_laneq_f64(a01, w1, s0, 1); a02 = vfmaq_laneq_f64(a02, w2, s0, 1); a03 = vfmaq_laneq_f64(a03, w3, s0, 1);
        a10 = vfmaq_laneq_f64(a10, w0, s1, 1); a11 = vfmaq_laneq_f64(a11, w1, s1, 1); a12 = vfmaq_laneq_f64(a12, w2, s1, 1); a13 = vfmaq_laneq_f64(a13, w3, s1, 1);
        a20 = vfmaq_laneq_f64(a20, w0, s2, 1); a21 = vfmaq_laneq_f64(a21, w1, s2, 1); a22 = vfmaq_laneq_f64(a22, w2, s2, 1); a23 = vfmaq_laneq_f64(a23, w3, s2, 1);
        a30 = vfmaq_laneq_f64(a30, w0, s3, 1); a31 = vfmaq_laneq_f64(a31, w1, s3, 1); a32 = vfmaq_laneq_f64(a32, w2, s3, 1); a33 = vfmaq_laneq_f64(a33, w3, s3, 1);
      }
      for (; j < nin; j++, w += ldw) {
        const float64x2_t s0 = vdupq_n_f64(x0[j]), s1 = vdupq_n_f64(x1[j]), s2 = vdupq_n_f64(x2[j]), s3 = vdupq_n_f64(x3[j]);
        const float64x2_t w0 = vld1q_f64(w), w1 = vld1q_f64(w + 2), w2 = vld1q_f64(w + 4), w3 = vld1q_f64(w + 6);
        a00 = vfmaq_f64(a00, w0, s0); a01 = vfmaq_f64(a01, w1, s0); a02 = vfmaq_f64(a02, w2, s0); a03 = vfmaq_f64(a03, w3, s0);
        a10 = vfmaq_f64(a10, w0, s1); a11 = vfmaq_f64(a11, w1, s1); a12 = vfmaq_f64(a12, w2, s1); a13 = vfmaq_f64(a13, w3, s1);
        a20 = vfmaq_f64(a20, w0, s2); a21 = vfmaq_f64(a21, w1, s2); a22 = vfmaq_f64(a22, w2, s2); a23 = vfmaq_f64(a23, w3, s2);
        a30 = vfmaq_f64(a30, w0, s3); a31 = vfmaq_f64(a31, w1, s3); a32 = vfmaq_f64(a32, w2, s3); a33 = vfmaq_f64(a33, w3, s3);
      }
      double *y0 = Y + (size_t)t * ys + i, *y1 = y0 + ys, *y2 = y1 + ys, *y3 = y2 + ys;
      vst1q_f64(y0, a00); vst1q_f64(y0 + 2, a01); vst1q_f64(y0 + 4, a02); vst1q_f64(y0 + 6, a03);
      vst1q_f64(y1, a10); vst1q_f64(y1 + 2, a11); vst1q_f64(y1 + 4, a12); vst1q_f64(y1 + 6, a13);
      vst1q_f64(y2, a20); vst1q_f64(y2 + 2, a21); vst1q_f64(y2 + 4, a22); vst1q_f64(y2 + 6, a23);
      vst1q_f64(y3, a30); vst1q_f64(y3 + 2, a31); vst1q_f64(y3 + 4, a32); vst1q_f64(y3 + 6, a33);
    }
  }
  for (; t + 2 <= nt; t += 2) {
    const double *x0 = xd + (size_t)t * nx, *x1 = x0 + nx;
    double *y0 = Y + (size_t)t * ys, *y1 = y0 + ys;
    int i = 0;
    for (; i + 16 <= os; i += 16) {
      float64x2_t a[8], c[8];
      for (int k = 0; k < 8; k++) a[k] = c[k] = b ? vld1q_f64(b + i + 2 * k) : z;
      const double *w = Wt + i;
      int j = 0;
      for (; j < nin2; j += 2, w += 2 * ldw) {
        const float64x2_t s0 = vld1q_f64(x0 + j), s1 = vld1q_f64(x1 + j);
        for (int k = 0; k < 8; k++) {
          const float64x2_t wv = vld1q_f64(w + 2 * k);
          a[k] = vfmaq_laneq_f64(a[k], wv, s0, 0);
          c[k] = vfmaq_laneq_f64(c[k], wv, s1, 0);
        }
        for (int k = 0; k < 8; k++) {
          const float64x2_t wv = vld1q_f64(w + ldw + 2 * k);
          a[k] = vfmaq_laneq_f64(a[k], wv, s0, 1);
          c[k] = vfmaq_laneq_f64(c[k], wv, s1, 1);
        }
      }
      for (; j < nin; j++, w += ldw) {
        const float64x2_t s0 = vdupq_n_f64(x0[j]), s1 = vdupq_n_f64(x1[j]);
        for (int k = 0; k < 8; k++) {
          const float64x2_t wv = vld1q_f64(w + 2 * k);
          a[k] = vfmaq_f64(a[k], wv, s0);
          c[k] = vfmaq_f64(c[k], wv, s1);
        }
      }
      for (int k = 0; k < 8; k++) {
        vst1q_f64(y0 + i + 2 * k, a[k]);
        vst1q_f64(y1 + i + 2 * k, c[k]);
      }
    }
    for (; i < os; i += 8) {
      float64x2_t a[4], c[4];
      for (int k = 0; k < 4; k++) a[k] = c[k] = b ? vld1q_f64(b + i + 2 * k) : z;
      const double *w = Wt + i;
      for (int j = 0; j < nin; j++, w += ldw) {
        const float64x2_t s0 = vdupq_n_f64(x0[j]), s1 = vdupq_n_f64(x1[j]);
        for (int k = 0; k < 4; k++) {
          const float64x2_t wv = vld1q_f64(w + 2 * k);
          a[k] = vfmaq_f64(a[k], wv, s0);
          c[k] = vfmaq_f64(c[k], wv, s1);
        }
      }
      for (int k = 0; k < 4; k++) {
        vst1q_f64(y0 + i + 2 * k, a[k]);
        vst1q_f64(y1 + i + 2 * k, c[k]);
      }
    }
  }
  for (; t < nt; t++) {
    const double *x0 = xd + (size_t)t * nx;
    double *y0 = Y + (size_t)t * ys;
    int i = 0;
    for (; i + 32 <= os; i += 32) {
      float64x2_t a[16];
      for (int k = 0; k < 16; k++) a[k] = b ? vld1q_f64(b + i + 2 * k) : z;
      const double *w = Wt + i;
      int j = 0;
      for (; j < nin2; j += 2, w += 2 * ldw) {
        const float64x2_t s = vld1q_f64(x0 + j);
        for (int k = 0; k < 16; k++) a[k] = vfmaq_laneq_f64(a[k], vld1q_f64(w + 2 * k), s, 0);
        for (int k = 0; k < 16; k++) a[k] = vfmaq_laneq_f64(a[k], vld1q_f64(w + ldw + 2 * k), s, 1);
      }
      for (; j < nin; j++, w += ldw) {
        const float64x2_t s = vdupq_n_f64(x0[j]);
        for (int k = 0; k < 16; k++) a[k] = vfmaq_f64(a[k], vld1q_f64(w + 2 * k), s);
      }
      for (int k = 0; k < 16; k++) vst1q_f64(y0 + i + 2 * k, a[k]);
    }
    for (; i < os; i += 8) {
      float64x2_t a0 = b ? vld1q_f64(b + i) : z, a1 = b ? vld1q_f64(b + i + 2) : z, a2 = b ? vld1q_f64(b + i + 4) : z, a3 = b ? vld1q_f64(b + i + 6) : z;
      const double *w = Wt + i;
      for (int j = 0; j < nin; j++, w += ldw) {
        const float64x2_t s = vdupq_n_f64(x0[j]);
        a0 = vfmaq_f64(a0, vld1q_f64(w), s); a1 = vfmaq_f64(a1, vld1q_f64(w + 2), s);
        a2 = vfmaq_f64(a2, vld1q_f64(w + 4), s); a3 = vfmaq_f64(a3, vld1q_f64(w + 6), s);
      }
      vst1q_f64(y0 + i, a0); vst1q_f64(y0 + i + 2, a1); vst1q_f64(y0 + i + 4, a2); vst1q_f64(y0 + i + 6, a3);
    }
  }
#else
  (void)xd;
  for (int t = 0; t < nt; t++) {
    double *y = Y + (size_t)t * ys;
    const float *x = X + (size_t)t * xs;
    for (int i = 0; i < os; i++) y[i] = b ? b[i] : 0.0;
    for (int j = 0; j < nin; j++) {
      const double xj = (double)x[j];
      const double *w = Wt + (size_t)j * ldw;
      for (int i = 0; i < os; i++) y[i] = y[i] + w[i] * xj; /* exact product: one rounding, = fma */
    }
  }
#endif
}

/* ================================================================ MLP layers (§5.2 (6), §5.4 c)
 * Y[i] = DOT(b[i] or +0; W row i; x), i < os; float weights (exact in double, so W.x is one fma = the JS `s += W * x`).
 * Zero inputs are skipped when every weight of the layer is finite (finite = 1, always for a loaded model): a skipped term is
 * then w * (+-0) = +-0, and adding +-0 changes nothing but the sign of an exact zero, so the skipped and the full sums are equal
 * as numbers at every step and can differ only in the sign of a final zero. A result that is +-0 is therefore recomputed in full
 * order when some term was skipped and its bias is -0 (from any other start both zeros are +0: DESIGN.md §5.4 c, the proof and
 * the lemma). With a NaN / Inf weight nothing is skipped (0 * Inf = NaN). */
#if NNX_TEST_BREAK == 12
#define NNX_SKIP_OK(finite) ((void)(finite), 1) /* break 12: zero inputs skipped even with a NaN / Inf weight */
#else
#define NNX_SKIP_OK(finite) (finite)
#endif
#ifndef NNX_TEST_MB
#define NNX_TEST_MB 0 /* tests only: 1 = the union path for every block of nnx_mlp_batch, 2 = the row path (same bits either way) */
#endif
int nnx__all_finite(const float *w, size_t n) {
  for (size_t i = 0; i < n; i++) {
    uint32_t u;
    memcpy(&u, w + i, 4);
    if (((u >> 23) & 0xff) == 0xff) return 0;
  }
  return 1;
}
/* the inputs a row keeps (ascending): the nonzero ones, or all when skipping is off -> their number. Branchless: j is stored at
 * idx[nz] for every j and kept by advancing nz (a branch on x[j] != 0 mispredicts on sparse 0/1 rows; idx[0, nz) is the same,
 * the slots from nz on are never read; idx[nz] stays inside idx[0, nin) as nz <= j) */
static int mlp_nz(const float *x, int nin, int finite, int32_t *idx) {
  int nz = 0;
  if (NNX_SKIP_OK(finite)) {
    for (int j = 0; j < nin; j++) {
      idx[nz] = j;
      nz += x[j] != 0.0f;
    }
  } else
    for (int j = 0; j < nin; j++) idx[nz++] = j;
  return nz;
}
#if NNX_TEST_BREAK != 8
/* is v -0? (a bit test, so no compiler option can fold it) */
static inline int mlp_negz(double v) {
  uint64_t u;
  memcpy(&u, &v, 8);
  return u == 0x8000000000000000ull;
}
#endif
/* the outputs k < nout of one row that are +-0 and start at a -0 bias, recomputed in full order (padding outputs are never read).
 * Only a -0 start needs it: from a start other than -0 no partial sum, skipped or full, is ever -0 (§5.4 c, the lemma), so both
 * zeros are +0. */
static void mlp_fix0(const float *Wt, int os, const double *b, int nin, int nout, const float *x, double *Y) {
#if NNX_TEST_BREAK != 8
  if (!b) return;
  for (int k = 0; k < nout; k++) {
    if (Y[k] != 0.0 || !mlp_negz(b[k])) continue;
    double s = b[k];
    for (int j = 0; j < nin; j++) s = s + (double)Wt[(size_t)j * os + k] * (double)x[j];
    Y[k] = s;
  }
#else
  (void)Wt; (void)os; (void)b; (void)nin; (void)nout; (void)x; (void)Y; /* break 8: no recomputation of +-0 results */
#endif
}
#if NNX_NEON
static inline float64x2_t mlp_w2(const float *p) { return vcvt_f64_f32(vld1_f32(p)); }
/* outputs i .. i + 31 / i .. i + 7 of one row over its kept inputs idx[0, nz) */
static inline void mlp_blk32(const float *Wt, int os, const double *b, int i, const float *x, const int32_t *idx, int nz, double *Y) {
  const float64x2_t z = vdupq_n_f64(0.0);
  float64x2_t a[16];
  for (int k = 0; k < 16; k++) a[k] = b ? vld1q_f64(b + i + 2 * k) : z;
  for (int q = 0; q < nz; q++) {
    const int j = idx[q];
    const float *w = Wt + (size_t)j * os + i;
    const float64x2_t s = vdupq_n_f64((double)x[j]);
    for (int k = 0; k < 16; k++) a[k] = vfmaq_f64(a[k], mlp_w2(w + 2 * k), s);
  }
  for (int k = 0; k < 16; k++) vst1q_f64(Y + i + 2 * k, a[k]);
}
static inline void mlp_blk8(const float *Wt, int os, const double *b, int i, const float *x, const int32_t *idx, int nz, double *Y) {
  const float64x2_t z = vdupq_n_f64(0.0);
  float64x2_t a0 = b ? vld1q_f64(b + i) : z, a1 = b ? vld1q_f64(b + i + 2) : z, a2 = b ? vld1q_f64(b + i + 4) : z, a3 = b ? vld1q_f64(b + i + 6) : z;
  for (int q = 0; q < nz; q++) {
    const int j = idx[q];
    const float *w = Wt + (size_t)j * os + i;
    const float64x2_t s = vdupq_n_f64((double)x[j]);
    a0 = vfmaq_f64(a0, mlp_w2(w), s); a1 = vfmaq_f64(a1, mlp_w2(w + 2), s);
    a2 = vfmaq_f64(a2, mlp_w2(w + 4), s); a3 = vfmaq_f64(a3, mlp_w2(w + 6), s);
  }
  vst1q_f64(Y + i, a0); vst1q_f64(Y + i + 2, a1); vst1q_f64(Y + i + 4, a2); vst1q_f64(Y + i + 6, a3);
}
#endif
/* all outputs of one row over its kept inputs idx[0, nz) */
static void mlp_row(const float *Wt, int os, const double *b, const float *x, const int32_t *idx, int nz, double *Y) {
#if NNX_NEON
  int i = 0;
  for (; i + 32 <= os; i += 32) mlp_blk32(Wt, os, b, i, x, idx, nz, Y);
  for (; i < os; i += 8) mlp_blk8(Wt, os, b, i, x, idx, nz, Y);
#else
  for (int i = 0; i < os; i++) Y[i] = b ? b[i] : 0.0;
  for (int q = 0; q < nz; q++) {
    const int j = idx[q];
    const double xj = (double)x[j];
    const float *w = Wt + (size_t)j * os;
    for (int i = 0; i < os; i++) Y[i] = Y[i] + (double)w[i] * xj;
  }
#endif
}

/* MLP layer, one row (nnx_mlp). idx: nin ints (scratch). */
static void mlp_lin(const float *Wt, int os, const double *b, int nin, int nout, const float *x, int32_t *idx, double *Y, int finite) {
  const int nz = mlp_nz(x, nin, finite, idx);
  mlp_row(Wt, os, b, x, idx, nz, Y);
  if (nz < nin) mlp_fix0(Wt, os, b, nin, nout, x, Y);
}

/* the union path of mlp_lin_blk for R rows: xu[q * R + t] = row t's value of input u[q] (double) */
static inline __attribute__((always_inline)) void mlp_union(const int R, const float *Wt, int os, const double *b, const int32_t *u, int U,
                                                            const double *xu, double *Y, size_t ys) {
#if NNX_NEON
  const float64x2_t z = vdupq_n_f64(0.0);
  for (int i = 0; i < os; i += 8) {
    float64x2_t a[NNX_MB][4];
    for (int k = 0; k < 4; k++) {
      const float64x2_t bk = b ? vld1q_f64(b + i + 2 * k) : z;
      for (int t = 0; t < R; t++) a[t][k] = bk;
    }
    const double *xq = xu;
    for (int q = 0; q < U; q++, xq += R) {
      const float *w = Wt + (size_t)u[q] * os + i;
      const float32x4_t wl = vld1q_f32(w), wh = vld1q_f32(w + 4);
      const float64x2_t w0 = vcvt_f64_f32(vget_low_f32(wl)), w1 = vcvt_high_f64_f32(wl), w2 = vcvt_f64_f32(vget_low_f32(wh)), w3 = vcvt_high_f64_f32(wh);
      for (int t = 0; t < R; t++) {
        const float64x2_t s = vdupq_n_f64(xq[t]);
        a[t][0] = vfmaq_f64(a[t][0], w0, s); a[t][1] = vfmaq_f64(a[t][1], w1, s);
        a[t][2] = vfmaq_f64(a[t][2], w2, s); a[t][3] = vfmaq_f64(a[t][3], w3, s);
      }
    }
    for (int t = 0; t < R; t++)
      for (int k = 0; k < 4; k++) vst1q_f64(Y + (size_t)t * ys + i + 2 * k, a[t][k]);
  }
#else
  for (int t = 0; t < R; t++)
    for (int i = 0; i < os; i++) Y[(size_t)t * ys + i] = b ? b[i] : 0.0;
  for (int q = 0; q < U; q++) {
    const float *w = Wt + (size_t)u[q] * os;
    for (int t = 0; t < R; t++) {
      const double xj = xu[(size_t)q * R + t];
      double *y = Y + (size_t)t * ys;
      for (int i = 0; i < os; i++) y[i] = y[i] + (double)w[i] * xj;
    }
  }
#endif
}

/* the union of the R rows' kept inputs, in two steps: mlp_uscan counts the inputs j < nin that are nonzero in some row (U; the test
 * x != 0 of mlp_nz: +-0 are zero, NaN is not) and, NEON, leaves a 4-bit mask per 4 inputs in msk (nin / 4 bytes); mlp_ulist then
 * writes the ascending list u[0, U) from the masks (the inputs past the last multiple of 4 are tested again). The portable build
 * tests every input in both. With skipping off both are the whole of j (no scan). */
#if NNX_NEON
static const uint8_t mlp_pop4[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};
static const int32_t mlp_pos4[16][4] = {
    {0, 0, 0, 0}, {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0}, {2, 0, 0, 0}, {0, 2, 0, 0}, {1, 2, 0, 0}, {0, 1, 2, 0},
    {3, 0, 0, 0}, {0, 3, 0, 0}, {1, 3, 0, 0}, {0, 1, 3, 0}, {2, 3, 0, 0}, {0, 2, 3, 0}, {1, 2, 3, 0}, {0, 1, 2, 3}};
#endif
static int mlp_uscan(const float *X, size_t xs, int R, int nin, int finite, uint8_t *msk) {
  if (!NNX_SKIP_OK(finite)) return nin;
  int j = 0, U = 0;
#if NNX_NEON
  const uint32x4_t bit = {1, 2, 4, 8};
  for (; j + 4 <= nin; j += 4) {
    uint32x4_t z = vceqzq_f32(vld1q_f32(X + j)); /* lanes where every row so far is +-0 */
    for (int t = 1; t < R; t++) z = vandq_u32(z, vceqzq_f32(vld1q_f32(X + (size_t)t * xs + j)));
    const unsigned m = vaddvq_u32(vbicq_u32(bit, z));
    msk[j >> 2] = (uint8_t)m;
    U += mlp_pop4[m];
  }
#else
  (void)msk;
#endif
  for (; j < nin; j++) {
    int any = 0;
    for (int t = 0; t < R; t++) any |= X[(size_t)t * xs + j] != 0.0f;
    U += any;
  }
  return U;
}
/* -> the list's length: U of mlp_uscan unless X changed in between (a SharedArrayBuffer written by another thread while the
 * call runs): the caller uses this length, so u[q] is always a value written here (an input index < nin) */
static int mlp_ulist(const float *X, size_t xs, int R, int nin, int finite, const uint8_t *msk, int32_t *u) {
  if (!NNX_SKIP_OK(finite)) {
    for (int j = 0; j < nin; j++) u[j] = j;
    return nin;
  }
  int j = 0, q = 0;
#if NNX_NEON
  for (; j + 4 <= nin; j += 4) { /* 4 slots written, q + 3 <= j + 3 < nin: inside u[0, nin) */
    const unsigned m = msk[j >> 2];
    vst1q_s32(u + q, vaddq_s32(vdupq_n_s32(j), vld1q_s32(mlp_pos4[m])));
    q += mlp_pop4[m];
  }
#else
  (void)msk;
#endif
  for (; j < nin; j++) {
    int any = 0;
    for (int t = 0; t < R; t++) any |= X[(size_t)t * xs + j] != 0.0f;
    u[q] = j; /* branchless, as mlp_nz */
    q += any;
  }
  return q;
}

/* MLP layer on the R rows (1 <= R <= NNX_MB) of one block of nnx_mlp_batch: row t's inputs at X + t * xs, its sums at Y + t * ys,
 * each bit-identical to mlp_lin on the row. idx: (NNX_MB + 1) * nin ints, xu: NNX_MB * nin doubles (scratch).
 * A row's sum runs over a subset of its terms in the order of j that contains every nonzero input (all inputs when skipping is
 * off), then its +-0 results are recomputed unless the subset was all of j: the argument of mlp_lin holds for any such subset.
 * Three ways to pick the subsets: per row (mlp_lin on each row in turn: exactly the single-row call), the row path (each row its
 * own nonzero inputs, as mlp_lin; the output blocks outermost, so a block's weights come from L1 for the other rows) and the
 * union path (the inputs nonzero in any row, the same for all rows: each weight is read and converted once per block; a row's
 * zero inputs in the union add w * (+-0) = +-0, a term of its full order).
 * mode 0 (production; DESIGN.md §5.4 f, the measurements in §8 T12): one row, or a narrow layer (os <= NNX_MB_OS_NARROW: the
 * union path saves little there and the union scan would cost more), per row; otherwise the union path when
 * U * (4R + 1) <= 6.5 * (sum of nz) (U the union's size, counted first), else the row path.
 * mode 1 / 2 force the union / row path (tests, kernel probes; NNX_TEST_MB overrides both and the narrow-layer rule). */
static void mlp_lin_blk(const float *Wt, int os, const double *b, int nin, int nout, const float *X, size_t xs, int R, int32_t *idx,
                        double *xu, double *Y, size_t ys, int finite, int mode) {
#if NNX_TEST_MB == 0
  if (mode == 0 && (R == 1 || os <= NNX_MB_OS_NARROW)) {
    for (int t = 0; t < R; t++) mlp_lin(Wt, os, b, nin, nout, X + (size_t)t * xs, idx, Y + (size_t)t * ys, finite);
    return;
  }
#endif
  int32_t *u = idx + (size_t)NNX_MB * nin;
  int nzr[NNX_MB];
  long tot = 0;
  for (int t = 0; t < R; t++) {
    nzr[t] = mlp_nz(X + (size_t)t * xs, nin, finite, idx + (size_t)t * nin);
    tot += nzr[t];
  }
  /* can this block take the union path? mode 1: always; mode 0: R >= 2 and the cost test below; NNX_TEST_MB overrides both.
   * U is counted exactly then (and for break 13, whose `skipped` reads U); the list u is built only when the union path is taken. */
#if NNX_TEST_MB == 1
  const int can = 1;
#elif NNX_TEST_MB == 2
  const int can = 0;
#else
  const int can = mode == 1 || (mode == 0 && R > 1);
#endif
  uint8_t *msk = (uint8_t *)xu; /* the scan's masks (nin / 4 bytes) live in xu until the list is built; xu is filled after that */
  int U = can || NNX_TEST_BREAK == 13 ? mlp_uscan(X, xs, R, nin, finite, msk) : 0;
  const int un = can && (NNX_TEST_MB == 1 || mode == 1 || 2 * (long)U * (4 * R + 1) <= 13 * tot);
  if (un) {
    U = mlp_ulist(X, xs, R, nin, finite, msk, u); /* = U, unless X changed since the scan */
    for (int q = 0; q < U; q++)
      for (int t = 0; t < R; t++) xu[(size_t)q * R + t] = (double)X[(size_t)t * xs + u[q]];
    switch (R) {
      case 4: mlp_union(4, Wt, os, b, u, U, xu, Y, ys); break;
      case 3: mlp_union(3, Wt, os, b, u, U, xu, Y, ys); break;
      case 2: mlp_union(2, Wt, os, b, u, U, xu, Y, ys); break;
      default: mlp_union(1, Wt, os, b, u, U, xu, Y, ys); break;
    }
  } else {
#if NNX_NEON
    int i = 0;
    for (; i + 32 <= os; i += 32)
      for (int t = 0; t < R; t++) mlp_blk32(Wt, os, b, i, X + (size_t)t * xs, idx + (size_t)t * nin, nzr[t], Y + (size_t)t * ys);
    for (; i < os; i += 8)
      for (int t = 0; t < R; t++) mlp_blk8(Wt, os, b, i, X + (size_t)t * xs, idx + (size_t)t * nin, nzr[t], Y + (size_t)t * ys);
#else
    for (int t = 0; t < R; t++) mlp_row(Wt, os, b, X + (size_t)t * xs, idx + (size_t)t * nin, nzr[t], Y + (size_t)t * ys);
#endif
  }
  for (int t = 0; t < R; t++) {
#if NNX_TEST_BREAK == 13
    const int skipped = U < nin; /* break 13: the row path asks the union instead of the row whether a term was skipped */
#else
    const int skipped = un ? U < nin : nzr[t] < nin;
#endif
    if (skipped) mlp_fix0(Wt, os, b, nin, nout, X + (size_t)t * xs, Y + (size_t)t * ys);
  }
}

/* ================================================================ LayerNorm (§5.2 (3)) of `rows` rows of d floats; trace kinds k0, k0+1, k0+2;
 * token number of row r: tn0 + r. st, yd: NULL in the forward passes; the kernel probes get mu and r (st[2r], st[2r+1]) and the
 * outputs before rounding (yd[r * d + i]) */
static void ln_rows(nnx_ws *ws, const float *X, size_t xs, int rows, int d, const double *g, const double *b, double eps, float *Yo, size_t ys,
                    unsigned k0, unsigned l, unsigned tn0, double *st, double *yd) {
  const double dd = (double)d;
  for (int r = 0; r < rows; r++) {
    const float *x = X + (size_t)r * xs;
    float *y = Yo + (size_t)r * ys;
    double *ydr = yd ? yd + (size_t)r * d : NULL;
    const unsigned tn = tn0 + (unsigned)r;
    (void)tn; /* trace builds only */
    double mu = 0;
    for (int i = 0; i < d; i++) mu = mu + (double)x[i];
    mu = mu / dd;
    double v = 0;
    for (int i = 0; i < d; i++) {
      const double q = (double)x[i] - mu;
      double qq = q * q;
      NNX_KEEP(qq);
      v = v + qq;
    }
    const double rr = 1.0 / sqrt(v / dd + eps);
    NNX_TRACE(k0, l, tn, 0, mu);
    NNX_TRACE(k0 + 1, l, tn, 0, rr);
    if (st) {
      st[2 * r] = mu;
      st[2 * r + 1] = rr;
    }
    int i = 0;
#if NNX_NEON
    const float64x2_t vmu = vdupq_n_f64(mu), vr = vdupq_n_f64(rr);
    for (; i + 2 <= d; i += 2) {
      const float64x2_t xv = vcvt_f64_f32(vld1_f32(x + i));
#if NNX_TEST_BREAK == 2
      float64x2_t t = vmulq_f64(vmulq_f64(vsubq_f64(xv, vmu), vld1q_f64(g + i)), vr);
#else
      float64x2_t t = vmulq_f64(vmulq_f64(vsubq_f64(xv, vmu), vr), vld1q_f64(g + i));
#endif
      NNX_KEEP(t);
      const float64x2_t val = vaddq_f64(t, vld1q_f64(b + i));
      vst1_f32(y + i, vcvt_f32_f64(val));
      if (ydr) vst1q_f64(ydr + i, val);
      NNX_TRACE(k0 + 2, l, tn, i, vgetq_lane_f64(val, 0));
      NNX_TRACE(k0 + 2, l, tn, i + 1, vgetq_lane_f64(val, 1));
    }
#endif
    for (; i < d; i++) {
#if NNX_TEST_BREAK == 2
      double t = (((double)x[i] - mu) * g[i]) * rr;
#else
      double t = (((double)x[i] - mu) * rr) * g[i];
#endif
      NNX_KEEP(t);
      const double val = t + b[i];
      y[i] = (float)val;
      if (ydr) ydr[i] = val;
      NNX_TRACE(k0 + 2, l, tn, i, val);
    }
  }
}

/* ================================================================ RMSNorm (§5.2 (3b), 1.5.0) of `rows` rows of d floats; trace kinds k0
 * (ms = s / d), k0+1 (r), k0+2 (outputs before rounding); token number of row r: tn0 + r. b == NULL: bias off, nothing is added
 * (the choice is made once per row: two output loops, never a per-element select, so a -0 product stays -0 in every build
 * variant, the no-signed-zeros ones included). st (ms, r per row), yd: as ln_rows (the kernel probes, nnx__norm_test).
 * NNX_TEST_BREAK 17..28 (tests only): one deliberate deviation each from §5.2 (3b), in this kernel only. */
#if NNX_NEON
/* the output product (x * r) * w of two lanes (the canonical order; breaks 22, 26, 27 change it) */
static inline float64x2_t rms_prod2(float64x2_t xv, float64x2_t vr, float64x2_t gv) {
#if NNX_TEST_BREAK == 22
  return vmulq_f64(xv, vmulq_f64(vr, gv)); /* break 22: x * (r * w) */
#elif NNX_TEST_BREAK == 26
  return vmulq_f64(vmulq_f64(xv, gv), vr); /* break 26: (x * w) * r */
#elif NNX_TEST_BREAK == 27
  return vmulq_f64(vcvt_f64_f32(vcvt_f32_f64(vmulq_f64(xv, vr))), gv); /* break 27: x * r rounded to float32 first */
#else
  return vmulq_f64(vmulq_f64(xv, vr), gv);
#endif
}
#endif
/* the output product (x * r) * w of one element (scalar tail, portable builds) */
static inline double rms_prod(double xi, double rr, double gi) {
#if NNX_TEST_BREAK == 22
  return xi * (rr * gi); /* break 22 */
#elif NNX_TEST_BREAK == 26
  return (xi * gi) * rr; /* break 26 */
#elif NNX_TEST_BREAK == 27
  return (double)(float)(xi * rr) * gi; /* break 27 */
#else
  return (xi * rr) * gi;
#endif
}
static void rms_rows(nnx_ws *ws, const float *X, size_t xs, int rows, int d, const double *g, const double *b, double eps, float *Yo,
                     size_t ys, unsigned k0, unsigned l, unsigned tn0, double *st, double *yd) {
  const double dd = (double)d;
  for (int r = 0; r < rows; r++) {
    const float *x = X + (size_t)r * xs;
    float *y = Yo + (size_t)r * ys;
    double *ydr = yd ? yd + (size_t)r * d : NULL;
    const unsigned tn = tn0 + (unsigned)r;
    (void)tn; /* trace builds only */
#if NNX_TEST_BREAK == 24
    double mu = 0; /* break 24: LayerNorm's mean subtracted (RMS computed as LayerNorm, the bias as given) */
    for (int i = 0; i < d; i++) mu = mu + (double)x[i];
    mu = mu / dd;
#endif
    double s = 0;
#if NNX_TEST_BREAK == 17
    {
      int j = 0;
      for (; j + 2 <= d; j += 2) s = s + ((double)x[j] * (double)x[j] + (double)x[j + 1] * (double)x[j + 1]); /* break 17: pairwise */
      for (; j < d; j++) s = s + (double)x[j] * (double)x[j];
    }
#elif NNX_TEST_BREAK == 28
    {
      float sf = 0; /* break 28: the sum of squares in float32 */
      for (int i = 0; i < d; i++) sf = sf + (float)((double)x[i] * (double)x[i]);
      s = (double)sf;
    }
#else
    for (int i = 0; i < d; i++) {
      double xi = (double)x[i];
#if NNX_TEST_BREAK == 24
      xi = xi - mu;
#endif
      double qq = xi * xi; /* exact (float32 x float32); kept for uniformity with ln_rows */
      NNX_KEEP(qq);
      s = s + qq;
    }
#endif
#if NNX_TEST_BREAK == 18
    const double ms = s * (1.0 / dd); /* break 18: a product with 1 / d */
#else
    const double ms = s / dd;
#endif
#if NNX_TEST_BREAK == 19
    const double rr = 1.0 / (sqrt(ms) + eps); /* break 19: eps outside the sqrt */
#elif NNX_TEST_BREAK == 20
    const double rr = 1.0 / exp(0.5 * log(ms + eps)); /* break 20: a sqrt that is not correctly rounded */
#elif NNX_TEST_BREAK == 21
    const double rr = sqrt(1.0 / (ms + eps)); /* break 21: r as the sqrt of the reciprocal */
#else
    const double rr = 1.0 / sqrt(ms + eps);
#endif
    NNX_TRACE(k0, l, tn, 0, ms);
    NNX_TRACE(k0 + 1, l, tn, 0, rr);
    if (st) {
      st[2 * r] = ms;
      st[2 * r + 1] = rr;
    }
    int i = 0;
    if (b) { /* bias on: ((x * r) * w) + b */
#if NNX_NEON
      const float64x2_t vr = vdupq_n_f64(rr);
#if NNX_TEST_BREAK == 24
      const float64x2_t vmu = vdupq_n_f64(mu);
#endif
      for (; i + 2 <= d; i += 2) {
        float64x2_t xv = vcvt_f64_f32(vld1_f32(x + i));
#if NNX_TEST_BREAK == 24
        xv = vsubq_f64(xv, vmu);
#endif
        float64x2_t t = rms_prod2(xv, vr, vld1q_f64(g + i));
        NNX_KEEP(t);
#if NNX_TEST_BREAK == 25
        const float64x2_t val = t; /* break 25: the bias never added */
#else
        const float64x2_t val = vaddq_f64(t, vld1q_f64(b + i));
#endif
        vst1_f32(y + i, vcvt_f32_f64(val));
        if (ydr) vst1q_f64(ydr + i, val);
        NNX_TRACE(k0 + 2, l, tn, i, vgetq_lane_f64(val, 0));
        NNX_TRACE(k0 + 2, l, tn, i + 1, vgetq_lane_f64(val, 1));
      }
#endif
      for (; i < d; i++) {
        double xi = (double)x[i];
#if NNX_TEST_BREAK == 24
        xi = xi - mu;
#endif
        double t = rms_prod(xi, rr, g[i]);
        NNX_KEEP(t);
#if NNX_TEST_BREAK == 25
        const double val = t; /* break 25 */
#else
        const double val = t + b[i];
#endif
        y[i] = (float)val;
        if (ydr) ydr[i] = val;
        NNX_TRACE(k0 + 2, l, tn, i, val);
      }
    } else { /* bias off: (x * r) * w, nothing added */
#if NNX_NEON
      const float64x2_t vr = vdupq_n_f64(rr);
#if NNX_TEST_BREAK == 24
      const float64x2_t vmu = vdupq_n_f64(mu);
#endif
      for (; i + 2 <= d; i += 2) {
        float64x2_t xv = vcvt_f64_f32(vld1_f32(x + i));
#if NNX_TEST_BREAK == 24
        xv = vsubq_f64(xv, vmu);
#endif
        float64x2_t t = rms_prod2(xv, vr, vld1q_f64(g + i));
        NNX_KEEP(t);
#if NNX_TEST_BREAK == 23
        const float64x2_t val = vaddq_f64(t, vdupq_n_f64(0.0)); /* break 23: +0 added when the bias is off */
#else
        const float64x2_t val = t;
#endif
        vst1_f32(y + i, vcvt_f32_f64(val));
        if (ydr) vst1q_f64(ydr + i, val);
        NNX_TRACE(k0 + 2, l, tn, i, vgetq_lane_f64(val, 0));
        NNX_TRACE(k0 + 2, l, tn, i + 1, vgetq_lane_f64(val, 1));
      }
#endif
      for (; i < d; i++) {
        double xi = (double)x[i];
#if NNX_TEST_BREAK == 24
        xi = xi - mu;
#endif
        double t = rms_prod(xi, rr, g[i]);
        NNX_KEEP(t);
#if NNX_TEST_BREAK == 23
        const double val = t + 0.0; /* break 23 */
#else
        const double val = t;
#endif
        y[i] = (float)val;
        if (ydr) ydr[i] = val;
        NNX_TRACE(k0 + 2, l, tn, i, val);
      }
    }
  }
}

/* the norm of the model (norm.kind): RMSNorm (1.5.0) or LayerNorm, the same arguments (b NULL only for RMSNorm without bias) */
static inline void norm_rows(nnx_ws *ws, int kind, const float *X, size_t xs, int rows, int d, const double *g, const double *b, double eps,
                             float *Yo, size_t ys, unsigned k0, unsigned l, unsigned tn0, double *st, double *yd) {
  if (kind == NNX_NORM_RMSNORM) rms_rows(ws, X, xs, rows, d, g, b, eps, Yo, ys, k0, l, tn0, st, yd);
  else ln_rows(ws, X, xs, rows, d, g, b, eps, Yo, ys, k0, l, tn0, st, yd);
}

/* residual: tok[i] = f32(tok[i] + s[i]) for `rows` rows; trace ks (s) and kv (sum) */
static void residual(nnx_ws *ws, float *tok, size_t ts, const double *Yv, size_t ys, int rows, int d, unsigned ks, unsigned kv, unsigned l, unsigned tn0) {
  for (int r = 0; r < rows; r++) {
    float *t = tok + (size_t)r * ts;
    const double *s = Yv + (size_t)r * ys;
    const unsigned tn = tn0 + (unsigned)r;
    (void)tn; /* trace builds only */
    for (int i = 0; i < d; i++) {
#if NNX_TEST_BREAK == 5
      const double v = (double)t[i] + (double)(float)s[i]; /* break 5: projection rounded to float first */
#else
      const double v = (double)t[i] + s[i];
#endif
      t[i] = (float)v;
      NNX_TRACE(ks, l, tn, i, s[i]);
      NNX_TRACE(kv, l, tn, i, v);
    }
  }
}

/* FFN activation on `rows` rows of Y (ff1 outputs: a at [0, hp), c at [hp, 2 hp) when gated) -> hid (float, row stride h).
 * relu, swiglu: the value before rounding is written back to Y[a] (trace kind 12; the kernel probes read it).
 * rswiglu (DESIGN.md §5.2 (4), since 1.1.0) and qswiglu (since 1.2.0): a' = f32(a), c' = f32(c) (rounded once, to nearest even)
 * into gf (a' at [0, h), c' at [hp, hp + h); trace kind 43), then hid = rsilu_f(a') * c' (rswiglu) or qsilu_f(a') * c' (qswiglu)
 * entirely in float32: rsilu.h's rswiglu_ff_gate / qsilu.h's qswiglu_ff_gate (NEON 4 lanes, 8- and 4-lane blocks, scalar tail;
 * every lane the float32 canonical order, barriers after the products). Y is left as it is. */
static void ffn_act(nnx_ws *ws, const nnx_model *m, double *Yv, size_t ys, int rows, float *gf, float *hid, unsigned l, unsigned tn0) {
  const int h = m->h, hp = m->hp, kind = m->ffn;
  if (nnx_ffn_f32gate(kind)) {
    float *ga = gf, *gc = gf + hp;
    for (int r = 0; r < rows; r++) {
      const double *a = Yv + (size_t)r * ys, *c = a + hp;
      float *o = hid + (size_t)r * h;
      const unsigned tn = tn0 + (unsigned)r;
      (void)tn; /* trace builds only */
      for (int i = 0; i < h; i++) NNX_TRACE(14, l, tn, i, a[i]);
      for (int i = 0; i < h; i++) NNX_TRACE(14, l, tn, h + i, c[i]);
      int i = 0;
#if NNX_NEON
      for (; i + 4 <= h; i += 4) { /* FCVTN rounds to nearest even (default FPCR, no FZ) */
        vst1q_f32(ga + i, vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(a + i)), vld1q_f64(a + i + 2)));
        vst1q_f32(gc + i, vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(c + i)), vld1q_f64(c + i + 2)));
      }
#endif
      for (; i < h; i++) {
        ga[i] = (float)a[i];
        gc[i] = (float)c[i];
      }
      for (int q = 0; q < h; q++) NNX_TRACE(43, l, tn, q, ga[q]);
      for (int q = 0; q < h; q++) NNX_TRACE(43, l, tn, h + q, gc[q]);
      if (kind == NNX_FFN_QSWIGLU) {
#if NNX_TEST_BREAK == 11
        qswiglu_d_gate(a, c, o, (size_t)h); /* break 11: the double QSwiGLU gate, hid = f32(qsilu_d(a) * c) */
#else
        qswiglu_ff_gate(ga, gc, o, (size_t)h);
#endif
      } else {
#if NNX_TEST_BREAK == 10
        rswiglu_d_gate(a, c, o, (size_t)h); /* break 10: the double gate of 1.0.0, hid = f32(rsilu_d(a) * c) */
#else
        rswiglu_ff_gate(ga, gc, o, (size_t)h);
#endif
      }
      for (int q = 0; q < h; q++) NNX_TRACE(12, l, tn, q, o[q]);
    }
    return;
  }
  (void)gf;
  for (int r = 0; r < rows; r++) {
    double *a = Yv + (size_t)r * ys;
    const double *c = a + hp;
    float *o = hid + (size_t)r * h;
    const unsigned tn = tn0 + (unsigned)r;
    (void)tn; /* trace builds only */
    for (int i = 0; i < h; i++) NNX_TRACE(14, l, tn, i, a[i]);
    if (kind != NNX_FFN_RELU)
      for (int i = 0; i < h; i++) NNX_TRACE(14, l, tn, h + i, c[i]);
    int i = 0;
#if NNX_NEON
    const float64x2_t z = vdupq_n_f64(0.0), one = vdupq_n_f64(1.0);
    for (; i + 2 <= h; i += 2) {
      const float64x2_t av = vld1q_f64(a + i);
      float64x2_t v;
      if (kind == NNX_FFN_RELU) {
#if NNX_TEST_BREAK == 7
        v = vmaxq_f64(av, z); /* break 7: max instruction (gives +0 for -0) */
#else
        v = vbslq_f64(vcltq_f64(av, z), z, av);
#endif
      } else {
#if NNX_TEST_BREAK == 4
        const float64x2_t e = {exp(-vgetq_lane_f64(av, 0)), exp(-vgetq_lane_f64(av, 1))};
#else
        float64x2_t e = crexp_d2(vnegq_f64(av));
        NNX_KEEP(e);
#endif
        v = vmulq_f64(vdivq_f64(av, vaddq_f64(one, e)), vld1q_f64(c + i));
      }
      vst1q_f64(a + i, v);
      vst1_f32(o + i, vcvt_f32_f64(v));
    }
#endif
    for (; i < h; i++) {
      const double av = a[i];
      double v;
      if (kind == NNX_FFN_RELU) {
#if NNX_TEST_BREAK == 7
        v = av > 0 ? av : 0.0;
#else
        v = av < 0 ? 0.0 : av;
#endif
      } else {
        double e = NNX_EXP(-av);
        NNX_KEEP(e);
        v = (av / (1.0 + e)) * c[i];
      }
      a[i] = v;
      o[i] = (float)v;
    }
    for (int q = 0; q < h; q++) NNX_TRACE(12, l, tn, q, a[q]);
  }
}

/* ================================================================ attention
 * scores of query q (dh doubles) against n keys (Kt: dh x ldk, key j in column j; ldk even >= n + 1) -> att[0, n), times scale */
static void scores(const double *q, int dh, const double *Kt, int ldk, int n, double scale, double *att) {
#if NNX_NEON
  float64x2_t z = vdupq_n_f64(0.0);
  NNX_KEEP(z); /* +0 opaque (hardening, §5.4 f): never folded into the first product under -fno-signed-zeros */
  const float64x2_t sc = vdupq_n_f64(scale);
  int j = 0;
  for (; j < n && j + 8 <= ldk; j += 8) { /* 8 keys: 4 independent chains (each lane: e = 0, 1, ... in order) */
    float64x2_t a0 = z, a1 = z, a2 = z, a3 = z;
    const double *k = Kt + j;
    for (int e = 0; e < dh; e++, k += ldk) {
      const float64x2_t qe = vdupq_n_f64(q[e]);
      a0 = vfmaq_f64(a0, vld1q_f64(k), qe);
      a1 = vfmaq_f64(a1, vld1q_f64(k + 2), qe);
      a2 = vfmaq_f64(a2, vld1q_f64(k + 4), qe);
      a3 = vfmaq_f64(a3, vld1q_f64(k + 6), qe);
    }
    a0 = vmulq_f64(a0, sc);
    a1 = vmulq_f64(a1, sc);
    a2 = vmulq_f64(a2, sc);
    a3 = vmulq_f64(a3, sc);
    NNX_KEEP(a0);
    NNX_KEEP(a1);
    NNX_KEEP(a2);
    NNX_KEEP(a3);
    vst1q_f64(att + j, a0);
    vst1q_f64(att + j + 2, a1);
    vst1q_f64(att + j + 4, a2);
    vst1q_f64(att + j + 6, a3);
  }
  for (; j < n; j += 2) {
    float64x2_t acc = z;
    for (int e = 0; e < dh; e++) acc = vfmaq_f64(acc, vld1q_f64(Kt + (size_t)e * ldk + j), vdupq_n_f64(q[e]));
    acc = vmulq_f64(acc, sc);
    NNX_KEEP(acc);
    vst1q_f64(att + j, acc);
  }
#else
  for (int j = 0; j < n; j++) {
    double s = 0;
    NNX_KEEP(s); /* +0 opaque (hardening, §5.4 f) */
    for (int e = 0; e < dh; e++) s = s + q[e] * Kt[(size_t)e * ldk + j];
    s = s * scale;
    NNX_KEEP(s);
    att[j] = s;
  }
#endif
}
/* M = max of att[0, n) (NaN skipped, -inf if none), as "if s > M then M = s" */
static double att_max(const double *att, int n) {
  double M = -INFINITY;
  int j = 0;
#if NNX_NEON
  if (n >= 2) {
    float64x2_t mx = vdupq_n_f64(-INFINITY);
    for (; j + 2 <= n; j += 2)
#if NNX_TEST_BREAK == 9
      mx = vmaxq_f64(mx, vld1q_f64(att + j)); /* break 9: FMAX propagates NaN */
    M = vmaxvq_f64(mx);
#else
      mx = vmaxnmq_f64(mx, vld1q_f64(att + j));
    M = vmaxnmvq_f64(mx);
#endif
  }
#endif
  for (; j < n; j++) {
#if NNX_TEST_BREAK == 9
    if (att[j] > M || att[j] != att[j]) M = att[j];
#else
    if (att[j] > M) M = att[j];
#endif
  }
  return M;
}
/* z = sum of att[0, n) in order, from +0 */
static inline double att_sum(const double *att, int n) {
  double z = 0;
  int j = 0;
#if NNX_TEST_BREAK == 3
  for (; j + 2 <= n; j += 2) z = z + (att[j] + att[j + 1]); /* break 3: pairwise */
#endif
  for (; j < n; j++) z = z + att[j];
  return z;
}
/* att[j] = exp(att[j] - M) for j < n; returns z = sum in order */
static double att_exp(double *att, int n, double M) {
  int j = 0;
#if NNX_NEON && NNX_TEST_BREAK != 4
  const float64x2_t vm = vdupq_n_f64(M);
  for (; j + 2 <= n; j += 2) vst1q_f64(att + j, crexp_d2(vsubq_f64(vld1q_f64(att + j), vm)));
#endif
  for (; j < n; j++) att[j] = NNX_EXP(att[j] - M);
  return att_sum(att, n);
}
/* out[e] = f32((sum_j p_j v_j[e] (+ p_self vself[e])) / z): products rounded before the add (never fused); traces kind 7.
 * od: NULL in the forward passes; the kernel probes get the values before rounding */
#if NNX_NEON
#if NNX_TEST_BREAK == 1
#define NNX_PV_ADD(acc, p, v) (acc = vfmaq_f64((acc), (p), (v))) /* break 1: fused */
#else
#define NNX_PV_ADD(acc, p, v)                \
  do {                                       \
    float64x2_t pv_ = vmulq_f64((p), (v));   \
    NNX_KEEP(pv_);                           \
    (acc) = vaddq_f64((acc), pv_);           \
  } while (0)
#endif
#endif
static void att_out(nnx_ws *ws, const double *att, int n, const double *Vh, int ldv, const double *vself, double pself, int dh, double z, float *out,
                    unsigned l, unsigned tn, unsigned ibase, double *od) {
  int e = 0;
#if NNX_NEON
  const float64x2_t zz = vdupq_n_f64(z);
  float64x2_t z0 = vdupq_n_f64(0.0);
  NNX_KEEP(z0); /* +0 opaque (hardening, §5.4 f): +0 + p v is never folded to p v (-0) under -fno-signed-zeros */
  for (; e + 8 <= dh; e += 8) { /* 8 outputs: 4 independent chains, each p_j loaded once (each lane: j = 0, 1, ... in order) */
    float64x2_t a0 = z0, a1 = z0, a2 = z0, a3 = z0;
    for (int j = 0; j < n; j++) {
      const float64x2_t p = vdupq_n_f64(att[j]);
      const double *v = Vh + (size_t)j * ldv + e;
      NNX_PV_ADD(a0, p, vld1q_f64(v));
      NNX_PV_ADD(a1, p, vld1q_f64(v + 2));
      NNX_PV_ADD(a2, p, vld1q_f64(v + 4));
      NNX_PV_ADD(a3, p, vld1q_f64(v + 6));
    }
    if (vself) {
      const float64x2_t p = vdupq_n_f64(pself);
      NNX_PV_ADD(a0, p, vld1q_f64(vself + e));
      NNX_PV_ADD(a1, p, vld1q_f64(vself + e + 2));
      NNX_PV_ADD(a2, p, vld1q_f64(vself + e + 4));
      NNX_PV_ADD(a3, p, vld1q_f64(vself + e + 6));
    }
    const float64x2_t o0 = vdivq_f64(a0, zz), o1 = vdivq_f64(a1, zz), o2 = vdivq_f64(a2, zz), o3 = vdivq_f64(a3, zz);
    vst1_f32(out + e, vcvt_f32_f64(o0));
    vst1_f32(out + e + 2, vcvt_f32_f64(o1));
    vst1_f32(out + e + 4, vcvt_f32_f64(o2));
    vst1_f32(out + e + 6, vcvt_f32_f64(o3));
    if (od) {
      vst1q_f64(od + e, o0);
      vst1q_f64(od + e + 2, o1);
      vst1q_f64(od + e + 4, o2);
      vst1q_f64(od + e + 6, o3);
    }
    NNX_TRACE(7, l, tn, ibase + (unsigned)e, vgetq_lane_f64(o0, 0));
    NNX_TRACE(7, l, tn, ibase + (unsigned)e + 1, vgetq_lane_f64(o0, 1));
    NNX_TRACE(7, l, tn, ibase + (unsigned)e + 2, vgetq_lane_f64(o1, 0));
    NNX_TRACE(7, l, tn, ibase + (unsigned)e + 3, vgetq_lane_f64(o1, 1));
    NNX_TRACE(7, l, tn, ibase + (unsigned)e + 4, vgetq_lane_f64(o2, 0));
    NNX_TRACE(7, l, tn, ibase + (unsigned)e + 5, vgetq_lane_f64(o2, 1));
    NNX_TRACE(7, l, tn, ibase + (unsigned)e + 6, vgetq_lane_f64(o3, 0));
    NNX_TRACE(7, l, tn, ibase + (unsigned)e + 7, vgetq_lane_f64(o3, 1));
  }
  for (; e + 2 <= dh; e += 2) {
    float64x2_t acc = z0;
    for (int j = 0; j < n; j++) NNX_PV_ADD(acc, vdupq_n_f64(att[j]), vld1q_f64(Vh + (size_t)j * ldv + e));
    if (vself) NNX_PV_ADD(acc, vdupq_n_f64(pself), vld1q_f64(vself + e));
    const float64x2_t o = vdivq_f64(acc, zz);
    vst1_f32(out + e, vcvt_f32_f64(o));
    if (od) vst1q_f64(od + e, o);
    NNX_TRACE(7, l, tn, ibase + (unsigned)e, vgetq_lane_f64(o, 0));
    NNX_TRACE(7, l, tn, ibase + (unsigned)e + 1, vgetq_lane_f64(o, 1));
  }
#endif
  for (; e < dh; e++) {
    double acc = 0;
    for (int j = 0; j < n; j++) {
#if NNX_TEST_BREAK == 1
      acc = fma(att[j], Vh[(size_t)j * ldv + e], acc);
#else
      double pv = att[j] * Vh[(size_t)j * ldv + e];
      NNX_KEEP(pv);
      acc = acc + pv;
#endif
    }
    if (vself) {
      double pv = pself * vself[e];
      NNX_KEEP(pv);
      acc = acc + pv;
    }
    const double o = acc / z;
    out[e] = (float)o;
    if (od) od[e] = o;
    NNX_TRACE(7, l, tn, ibase + (unsigned)e, o);
  }
}
#if NNX_NEON
/* ---------------------------------------------------------------- two query rows at once, dh = 8 (since 1.3.0; DESIGN.md §5.4 f)
 * The Wizard nets have 8 heads of 8. As runs/native-fwd's attn2_dh8: two query rows (two context tokens or two candidates) of
 * one head share every load of K and V and run as two independent dependency chains. Each lane runs exactly the operation
 * sequence of the one-row kernels above (scores, att_max, att_exp, att_out), so the results are the same bits:
 *   scores: for each key j, acc = +0; acc = fma(K[e][j], q[e], acc) for e = 0..7 in order; acc * scale (NNX_KEEP); the same
 *           8-key blocks and key pairs as scores(), so the same att entries are written (also those past n);
 *   softmax: att_max per row (the same function); exp pairs with crexp_d2 and the scalar tail as att_exp; z per row in order;
 *   output: e in 4 lanes x 2, for each row acc = +0; acc = acc + KEEP(p_j * v_j[e]) for j = 0, 1, ... (then the candidate's own
 *           term), / z, rounded to float.
 * Only the NEON build has them (the portable build keeps the one-row path for every dh). NNX_TEST_BREAK 14 / 15 (tests only) put
 * one deviation into them alone: 14 sums the score products in reverse order (e = 7..0), 15 adds the candidate's own term first. */
#if NNX_TEST_BREAK == 14
#define NNX_S2_E(i) (7 - (i)) /* break 14: e = 7, 6, ..., 0 */
#else
#define NNX_S2_E(i) (i)
#endif
/* one e step of the scores of two rows on 2 x NK accumulators (A: row 0, B: row 1); kc = Kt + j; QA, QB: q of the rows (4 x 2) */
#define NNX_S2_STEP(i, NK)                                                         \
  do {                                                                             \
    const int e_ = NNX_S2_E(i);                                                    \
    const double *k_ = kc + (size_t)e_ * ldk;                                      \
    for (int u = 0; u < (NK); u++) {                                               \
      const float64x2_t kk = vld1q_f64(k_ + 2 * u);                                \
      A[u] = vfmaq_laneq_f64(A[u], kk, QA[NNX_S2_E(i) >> 1], NNX_S2_E(i) & 1);     \
      B[u] = vfmaq_laneq_f64(B[u], kk, QB[NNX_S2_E(i) >> 1], NNX_S2_E(i) & 1);     \
    }                                                                              \
  } while (0)
#define NNX_S2_ALL(NK)     \
  do {                     \
    NNX_S2_STEP(0, NK);    \
    NNX_S2_STEP(1, NK);    \
    NNX_S2_STEP(2, NK);    \
    NNX_S2_STEP(3, NK);    \
    NNX_S2_STEP(4, NK);    \
    NNX_S2_STEP(5, NK);    \
    NNX_S2_STEP(6, NK);    \
    NNX_S2_STEP(7, NK);    \
  } while (0)
/* scores of q0, q1 (8 doubles each) against n keys (Kt: 8 x ldk) -> att0, att1 (each >= ldk doubles), times scale */
static void scores2_dh8(const double *q0, const double *q1, const double *Kt, int ldk, int n, double scale, double *att0, double *att1) {
  float64x2_t z = vdupq_n_f64(0.0);
  NNX_KEEP(z); /* +0 opaque (§5.4 f): the 8 e-steps are unrolled, and under -fno-signed-zeros clang turns fma(+0, k, q) into k * q (-0) */
  const float64x2_t sc = vdupq_n_f64(scale);
  const float64x2_t QA[4] = {vld1q_f64(q0), vld1q_f64(q0 + 2), vld1q_f64(q0 + 4), vld1q_f64(q0 + 6)};
  const float64x2_t QB[4] = {vld1q_f64(q1), vld1q_f64(q1 + 2), vld1q_f64(q1 + 4), vld1q_f64(q1 + 6)};
  int j = 0;
  for (; j < n && j + 8 <= ldk; j += 8) { /* 8 keys (as scores()): 4 + 4 independent chains */
    float64x2_t A[4] = {z, z, z, z}, B[4] = {z, z, z, z};
    const double *kc = Kt + j;
    NNX_S2_ALL(4);
    for (int u = 0; u < 4; u++) {
      float64x2_t a = vmulq_f64(A[u], sc), b = vmulq_f64(B[u], sc);
      NNX_KEEP(a);
      NNX_KEEP(b);
      vst1q_f64(att0 + j + 2 * u, a);
      vst1q_f64(att1 + j + 2 * u, b);
    }
  }
  for (; j < n; j += 2) { /* key pairs (as scores()) */
    float64x2_t A[1] = {z}, B[1] = {z};
    const double *kc = Kt + j;
    NNX_S2_ALL(1);
    float64x2_t a = vmulq_f64(A[0], sc), b = vmulq_f64(B[0], sc);
    NNX_KEEP(a);
    NNX_KEEP(b);
    vst1q_f64(att0 + j, a);
    vst1q_f64(att1 + j, b);
  }
}
#undef NNX_S2_ALL
#undef NNX_S2_STEP
#undef NNX_S2_E
/* the softmax numerators of two rows: att_r[j] = exp(att_r[j] - M_r) for j < n (crexp_d2 pairs, scalar tail: as att_exp);
 * *z_r = sum in order (two interleaved chains) */
static void att_exp2(double *att0, double *att1, int n, double M0, double M1, double *z0, double *z1) {
  int j = 0;
#if NNX_TEST_BREAK != 4
  const float64x2_t m0 = vdupq_n_f64(M0), m1 = vdupq_n_f64(M1);
  for (; j + 2 <= n; j += 2) {
    vst1q_f64(att0 + j, crexp_d2(vsubq_f64(vld1q_f64(att0 + j), m0)));
    vst1q_f64(att1 + j, crexp_d2(vsubq_f64(vld1q_f64(att1 + j), m1)));
  }
#endif
  for (; j < n; j++) {
    att0[j] = NNX_EXP(att0[j] - M0);
    att1[j] = NNX_EXP(att1[j] - M1);
  }
#if NNX_TEST_BREAK == 3
  *z0 = att_sum(att0, n);
  *z1 = att_sum(att1, n);
#else
  double s0 = 0, s1 = 0;
  for (j = 0; j < n; j++) {
    s0 = s0 + att0[j];
    s1 = s1 + att1[j];
  }
  *z0 = s0;
  *z1 = s1;
#endif
}
/* attention outputs of two rows, dh = 8: out_r[e] = f32((sum_j p_r[j] v_j[e] (+ ps_r vs_r[e])) / z_r) as att_out's 8-e block;
 * vs0, vs1 both NULL (context) or both set (candidates); od0, od1: NULL in the forward passes (kernel probes: the doubles) */
static void att_out2_dh8(nnx_ws *ws, const double *p0, const double *p1, int n, const double *Vh, int ldv, const double *vs0, double ps0, const double *vs1,
                         double ps1, double z0, double z1, float *out0, float *out1, unsigned l, unsigned tn0, unsigned tn1, unsigned ibase, double *od0,
                         double *od1) {
  float64x2_t zr = vdupq_n_f64(0.0);
  NNX_KEEP(zr); /* +0 opaque (hardening, §5.4 f), as att_out */
  float64x2_t A[4] = {zr, zr, zr, zr}, B[4] = {zr, zr, zr, zr};
#if NNX_TEST_BREAK == 15
  if (vs0) { /* break 15: the candidate's own term first */
    const float64x2_t pa = vdupq_n_f64(ps0), pb = vdupq_n_f64(ps1);
    for (int u = 0; u < 4; u++) {
      NNX_PV_ADD(A[u], pa, vld1q_f64(vs0 + 2 * u));
      NNX_PV_ADD(B[u], pb, vld1q_f64(vs1 + 2 * u));
    }
  }
#endif
  for (int j = 0; j < n; j++) {
    const double *v = Vh + (size_t)j * ldv;
    const float64x2_t pa = vdupq_n_f64(p0[j]), pb = vdupq_n_f64(p1[j]);
    for (int u = 0; u < 4; u++) {
      const float64x2_t vv = vld1q_f64(v + 2 * u);
      NNX_PV_ADD(A[u], pa, vv);
      NNX_PV_ADD(B[u], pb, vv);
    }
  }
#if NNX_TEST_BREAK != 15
  if (vs0) {
    const float64x2_t pa = vdupq_n_f64(ps0), pb = vdupq_n_f64(ps1);
    for (int u = 0; u < 4; u++) {
      NNX_PV_ADD(A[u], pa, vld1q_f64(vs0 + 2 * u));
      NNX_PV_ADD(B[u], pb, vld1q_f64(vs1 + 2 * u));
    }
  }
#endif
  const float64x2_t Z0 = vdupq_n_f64(z0), Z1 = vdupq_n_f64(z1);
  for (int u = 0; u < 4; u++) {
    const float64x2_t a = vdivq_f64(A[u], Z0), b = vdivq_f64(B[u], Z1);
    vst1_f32(out0 + 2 * u, vcvt_f32_f64(a));
    vst1_f32(out1 + 2 * u, vcvt_f32_f64(b));
    if (od0) {
      vst1q_f64(od0 + 2 * u, a);
      vst1q_f64(od1 + 2 * u, b);
    }
    NNX_TRACE(7, l, tn0, ibase + 2 * (unsigned)u, vgetq_lane_f64(a, 0));
    NNX_TRACE(7, l, tn0, ibase + 2 * (unsigned)u + 1, vgetq_lane_f64(a, 1));
    NNX_TRACE(7, l, tn1, ibase + 2 * (unsigned)u, vgetq_lane_f64(b, 0));
    NNX_TRACE(7, l, tn1, ibase + 2 * (unsigned)u + 1, vgetq_lane_f64(b, 1));
  }
}
#endif /* NNX_NEON */
/* a candidate's score against itself: DOT(+0; q; k; dh) * scale (exact products: q, k are float values) */
static double self_score(const double *q, const double *k, int dh, double scale) {
  double s = 0;
  NNX_KEEP(s); /* +0 opaque (see scores2_dh8): att_two calls this with dh = 8, unrolled, where -fno-signed-zeros would fold +0 + p0 */
  for (int e = 0; e < dh; e++) s = s + q[e] * k[e];
  s = s * scale;
  NNX_KEEP(s);
  return s;
}
/* pooling (§5.2 (5)): mp[i] = f32(S[i] / C), trace kind 35. pd: NULL in the forward pass; the kernel probes get the doubles */
static void pool_finish(nnx_ws *ws, const double *S, int d, int C, float *mp, double *pd) {
  const double dc = (double)C;
  for (int i = 0; i < d; i++) {
    const double v = S[i] / dc;
    mp[i] = (float)v;
    if (pd) pd[i] = v;
    NNX_TRACE(35, 0, 0, i, v);
  }
}
/* K (float, token-major, row stride HD) of the head at column o -> Kt (dh x ldk, zero column padding) as doubles. ldk = (n + 2) & ~1
 * (every caller), so the padding is one or two columns: two plain stores (a padding loop became a bzero call per row) */
static void k_cols(const float *Kc, size_t HD, int o, int n, int dh, double *Kt, int ldk) {
  for (int e = 0; e < dh; e++) {
    double *kt = Kt + (size_t)e * ldk;
    for (int j = 0; j < n; j++) kt[j] = (double)Kc[(size_t)j * HD + o + e];
    kt[n] = 0.0;
    if (n + 2 == ldk) kt[n + 1] = 0.0;
  }
}
/* K / V of one head (tests: nnx__attn_test) -> Kt as k_cols and Vh (n x ldv, zero padding) as doubles */
static void kv_cols(const float *Kc, const float *Vc, size_t HD, int o, int n, int dh, double *Kt, int ldk, double *Vh, int ldv) {
  k_cols(Kc, HD, o, n, dh, Kt, ldk);
  for (int j = 0; j < n; j++) {
    double *v = Vh + (size_t)j * ldv;
    for (int e = 0; e < dh; e++) v[e] = (double)Vc[(size_t)j * HD + o + e];
    for (int e = dh; e < ldv; e++) v[e] = 0.0;
  }
}
/* all heads' V (C x HD floats, contiguous) -> doubles, once per layer (the heads read their columns at row stride HD) */
static void v_all(const float *Vc, size_t n, double *Vd) {
  size_t i = 0;
#if NNX_NEON
  for (; i + 4 <= n; i += 4) {
    const float32x4_t v = vld1q_f32(Vc + i);
    vst1q_f64(Vd + i, vcvt_f64_f32(vget_low_f32(v)));
    vst1q_f64(Vd + i + 2, vcvt_high_f64_f32(v));
  }
#endif
  for (; i < n; i++) Vd[i] = (double)Vc[i];
}

/* ---------------------------------------------------------------- one head of attention for a block of query rows
 * att_one: one query row q (dh doubles; ks, vs: the candidate's own key and value, NULL in the context) against the head's n keys
 * and values (Kt: dh x ldk, Vh: n x ldv) -> out (dh floats); traces kinds 40, 41 (index hh (n + 1) + j, the candidate's own key
 * at j = n), 5, 6, 7. att: >= n + 4 doubles. dbg: NULL in the forward passes; tests get scores[n + 1], p[n + 1], M, z and the
 * outputs before rounding (dh), 2 n + 4 + dh doubles (entries past T = n or n + 1 untouched). */
static void att_one(nnx_ws *ws, int dh, int n, const double *Kt, int ldk, const double *Vh, int ldv, double scale, const double *q, const double *ks,
                    const double *vs, double *att, float *out, unsigned l, unsigned tn, unsigned hh, double *dbg) {
  scores(q, dh, Kt, ldk, n, scale, att);
  const int T = ks ? n + 1 : n;
  if (ks) att[n] = self_score(q, ks, dh, scale);
  for (int j = 0; j < T; j++) NNX_TRACE(40, l, tn, (uint64_t)hh * (n + 1) + j, att[j]);
  if (dbg) memcpy(dbg, att, (size_t)T * 8);
  const double M = att_max(att, T);
  const double z = att_exp(att, T, M);
  for (int j = 0; j < T; j++) NNX_TRACE(41, l, tn, (uint64_t)hh * (n + 1) + j, att[j]);
  NNX_TRACE(5, l, tn, hh, M);
  NNX_TRACE(6, l, tn, hh, z);
  if (dbg) {
    memcpy(dbg + n + 1, att, (size_t)T * 8);
    dbg[2 * n + 2] = M;
    dbg[2 * n + 3] = z;
  }
  att_out(ws, att, n, Vh, ldv, vs, ks ? att[n] : 0.0, dh, z, out, l, tn, hh * (unsigned)dh, dbg ? dbg + 2 * (size_t)n + 4 : NULL);
}
#if NNX_NEON
/* att_two: two query rows of dh = 8 at once (the kernels scores2_dh8, att_exp2, att_out2_dh8); per row the same values, traces and
 * dbg as att_one. ks0, ks1 (vs0, vs1) both NULL or both set; att0, att1: >= n + 4 doubles each */
static void att_two(nnx_ws *ws, int n, const double *Kt, int ldk, const double *Vh, int ldv, double scale, const double *q0, const double *ks0,
                    const double *vs0, const double *q1, const double *ks1, const double *vs1, double *att0, double *att1, float *out0, float *out1,
                    unsigned l, unsigned tn0, unsigned tn1, unsigned hh, double *dbg0, double *dbg1) {
  scores2_dh8(q0, q1, Kt, ldk, n, scale, att0, att1);
  const int T = ks0 ? n + 1 : n;
  if (ks0) {
    att0[n] = self_score(q0, ks0, 8, scale);
    att1[n] = self_score(q1, ks1, 8, scale);
  }
  for (int j = 0; j < T; j++) {
    NNX_TRACE(40, l, tn0, (uint64_t)hh * (n + 1) + j, att0[j]);
    NNX_TRACE(40, l, tn1, (uint64_t)hh * (n + 1) + j, att1[j]);
  }
  if (dbg0) {
    memcpy(dbg0, att0, (size_t)T * 8);
    memcpy(dbg1, att1, (size_t)T * 8);
  }
  const double M0 = att_max(att0, T), M1 = att_max(att1, T);
  double z0, z1;
  att_exp2(att0, att1, T, M0, M1, &z0, &z1);
  for (int j = 0; j < T; j++) {
    NNX_TRACE(41, l, tn0, (uint64_t)hh * (n + 1) + j, att0[j]);
    NNX_TRACE(41, l, tn1, (uint64_t)hh * (n + 1) + j, att1[j]);
  }
  NNX_TRACE(5, l, tn0, hh, M0);
  NNX_TRACE(6, l, tn0, hh, z0);
  NNX_TRACE(5, l, tn1, hh, M1);
  NNX_TRACE(6, l, tn1, hh, z1);
  if (dbg0) {
    memcpy(dbg0 + n + 1, att0, (size_t)T * 8);
    memcpy(dbg1 + n + 1, att1, (size_t)T * 8);
    dbg0[2 * n + 2] = M0;
    dbg0[2 * n + 3] = z0;
    dbg1[2 * n + 2] = M1;
    dbg1[2 * n + 3] = z1;
  }
  att_out2_dh8(ws, att0, att1, n, Vh, ldv, vs0, ks0 ? att0[n] : 0.0, vs1, ks1 ? att1[n] : 0.0, z0, z1, out0, out1, l, tn0, tn1, hh * 8u,
               dbg0 ? dbg0 + 2 * (size_t)n + 4 : NULL, dbg1 ? dbg1 + 2 * (size_t)n + 4 : NULL);
}
#endif
/* one head for R query rows: row r's q (dh floats) at Q + r qs, with the candidate's own key and value at + ko, + vo (ko < 0: none,
 * the context) -> O + r os (dh floats); trace token tn0 + r. Vh: key j's values at Vh + j ldv (ldv = HD in the forward passes:
 * they convert all heads' V once per layer with v_all and pass the head's column; dh rounded up to even in nnx__attn_test).
 * buf: 2 (n + 4) + 6 dhp doubles, dhp = dh rounded up to even (att of two rows, q / k / v of two rows as doubles).
 * two = 1 (the forward passes): rows in pairs through att_two where it exists (NEON build, dh = 8), the odd last row
 * through att_one; two = 0 (tests only): every row through att_one. dbg: NULL, or per row 2 n + 4 + dh doubles (see att_one) */
static void att_head(nnx_ws *ws, int dh, int n, const double *Kt, int ldk, const double *Vh, int ldv, double scale, const float *Q, size_t qs, int ko,
                     int vo, int R, float *O, size_t os, double *buf, unsigned l, unsigned tn0, unsigned hh, int two, double *dbg) {
  const int dhp = (dh + 1) & ~1; /* the q / k / v scratch rows (ldv is V's row stride, may be larger) */
  double *att0 = buf, *q0 = buf + 2 * (size_t)(n + 4), *k0 = q0 + dhp, *v0 = k0 + dhp;
  const size_t dbs = 2 * (size_t)n + 4 + (size_t)dh;
  int r = 0;
#if NNX_NEON
  if (two && dh == 8) {
    double *att1 = buf + (n + 4), *q1 = v0 + dhp, *k1 = q1 + dhp, *v1 = k1 + dhp;
    for (; r + 2 <= R; r += 2) {
      const float *a = Q + (size_t)r * qs, *b = a + qs;
      for (int e = 0; e < 8; e++) {
        q0[e] = (double)a[e];
        q1[e] = (double)b[e];
      }
      if (ko >= 0)
        for (int e = 0; e < 8; e++) {
          k0[e] = (double)a[ko + e];
          v0[e] = (double)a[vo + e];
          k1[e] = (double)b[ko + e];
          v1[e] = (double)b[vo + e];
        }
      att_two(ws, n, Kt, ldk, Vh, ldv, scale, q0, ko >= 0 ? k0 : NULL, ko >= 0 ? v0 : NULL, q1, ko >= 0 ? k1 : NULL, ko >= 0 ? v1 : NULL, att0, att1,
              O + (size_t)r * os, O + (size_t)(r + 1) * os, l, tn0 + (unsigned)r, tn0 + (unsigned)r + 1, hh, dbg ? dbg + (size_t)r * dbs : NULL,
              dbg ? dbg + (size_t)(r + 1) * dbs : NULL);
    }
  }
#endif
  (void)two;
  for (; r < R; r++) {
    const float *a = Q + (size_t)r * qs;
    for (int e = 0; e < dh; e++) q0[e] = (double)a[e];
    if (ko >= 0)
      for (int e = 0; e < dh; e++) {
        k0[e] = (double)a[ko + e];
        v0[e] = (double)a[vo + e];
      }
    att_one(ws, dh, n, Kt, ldk, Vh, ldv, scale, q0, ko >= 0 ? k0 : NULL, ko >= 0 ? v0 : NULL, att0, O + (size_t)r * os, l, tn0 + (unsigned)r, hh,
            dbg ? dbg + (size_t)r * dbs : NULL);
  }
}

/* ================================================================ tokens (§5.2 (2)) */
/* gather the ranges rr of row x into g (width w) */
static inline void gather(const int32_t *rng, nnx_rref rr, const float *x, float *g) {
  int o = 0;
  for (int k = 0; k < rr.nr; k++) {
    const int a = rng[2 * (rr.off + k)], b = rng[2 * (rr.off + k) + 1];
    memcpy(g + o, x + a, (size_t)(b - a) * sizeof(float));
    o += b - a;
  }
}
/* part k of rows: s = LIN(W_k, b_k, g) in Y; k == 0: tok = f32(s + type) (or f32(s)); k >= 1: tok = f32(tok + s) */
static void tok_part(nnx_ws *ws, const nnx_model *m, int k, const double *Yv, size_t ys, int rows, const int32_t *tokidx, float *tok, const double *type,
                     int type_per_row, unsigned tn_cand) {
  const int d = m->d;
  for (int r = 0; r < rows; r++) {
    const int t = tokidx ? tokidx[r] : r;
    const unsigned tn = tokidx ? (unsigned)t : tn_cand + (unsigned)r;
    (void)tn;
    float *o = tok + (size_t)t * d;
    const double *s = Yv + (size_t)r * ys;
    const double *ty = type ? type + (type_per_row ? (size_t)t * d : 0) : NULL;
    for (int i = 0; i < d; i++) {
      double v;
      if (k == 0) v = ty ? s[i] + ty[i] : s[i];
      else v = (double)o[i] + s[i];
      o[i] = (float)v;
      NNX_TRACE(42, 0, tn, (uint64_t)k * d + i, s[i]);
      NNX_TRACE(16 + k, 0, tn, i, v);
    }
  }
}

/* ================================================================ context (§5.2 (1)..(5)) */
int nnx__context(const nnx_model *m, nnx_ws *ws, const float *x, uint8_t *cache, float *ctx_out) {
  const int d = m->d, C = m->C, L = m->L, H = m->H, dh = m->dh, HD = m->HD, HDp = m->HDp, oq = m->oq, R = NNX_RB;
  const int ldk = (C + 2) & ~1;
  float *tok = ws->tok, *xt = ws->xt, *qb = ws->qb, *ob = ws->ob;
  double *Y = ws->Y, *xd = ws->xd;
  const size_t ys = (size_t)m->max_os;
  const size_t ub = m->pooled ? 8 * (size_t)m->n_cand : 0, kvb = (size_t)C * HD * 4;
  ws->tr_main = 0;
  ws->tr_list_n = 0;
  /* tokens: parts in order k = 0, 1, ...; tokens without parts are their type vector */
  for (int t = 0; t < C; t++)
    if (m->ctx_np[t] == 0)
      for (int i = 0; i < d; i++) tok[(size_t)t * d + i] = (float)m->type_ctx[(size_t)t * d + i];
  for (int gi = 0; gi < m->ngroups; gi++) {
    const nnx_group *G = &m->groups[gi];
    const nnx_pproj *P = &m->proj[G->proj];
    for (int r0 = 0; r0 < G->n; r0 += R) {
      const int rows = G->n - r0 < R ? G->n - r0 : R;
      for (int r = 0; r < rows; r++) gather(m->rng, m->grr[G->first + r0 + r], x, ws->gin + (size_t)r * P->in);
      lin(P->Wt, (size_t)m->dp, m->dp, P->b, P->in, ws->gin, (size_t)P->in, rows, Y, ys, xd);
      tok_part(ws, m, G->k, Y, ys, rows, m->gtok + G->first + r0, tok, m->type_ctx, 1, 0);
    }
  }
  for (int l = 0; l < L; l++) {
    const nnx_pblk *B = &m->blk[l];
    const int kvOnly = l == L - 1 && !m->need_pool;
    float *Kc = cache ? (float *)(void *)(cache + 32 + ub + (size_t)l * 2 * kvb) : ws->kb;
    float *Vc = cache ? (float *)(void *)(cache + 32 + ub + (size_t)l * 2 * kvb + kvb) : ws->vb;
    /* LN1, qkv (K, V only in the last layer without pooling), K / V into the cache, Q into qb */
    for (int t0 = 0; t0 < C; t0 += R) {
      const int rows = C - t0 < R ? C - t0 : R;
      norm_rows(ws, m->norm_kind, tok + (size_t)t0 * d, (size_t)d, rows, d, B->ln1g, B->ln1b, m->eps, xt, (size_t)d, 1, (unsigned)l, (unsigned)t0, NULL, NULL);
      const int c0 = kvOnly ? HDp : 0;
      lin(B->qkvWt + c0, (size_t)oq, oq - c0, B->qkvb ? B->qkvb + c0 : NULL, d, xt, (size_t)d, rows, Y, ys, xd);
      for (int r = 0; r < rows; r++) {
        const int t = t0 + r;
        const double *y = Y + (size_t)r * ys;
        if (!kvOnly)
          for (int i = 0; i < HD; i++) {
            qb[(size_t)t * HD + i] = (float)y[i];
            NNX_TRACE(4, l, t, i, y[i]);
          }
        const double *yk = y + HDp - c0, *yv = y + 2 * HDp - c0;
        for (int i = 0; i < HD; i++) {
          Kc[(size_t)t * HD + i] = (float)yk[i];
          Vc[(size_t)t * HD + i] = (float)yv[i];
          NNX_TRACE(4, l, t, HD + i, yk[i]);
          NNX_TRACE(4, l, t, 2 * HD + i, yv[i]);
        }
      }
    }
    if (kvOnly) break;
    /* attention among the context tokens */
    v_all(Vc, (size_t)C * HD, ws->Vh);
    for (int hh = 0; hh < H; hh++) {
      k_cols(Kc, (size_t)HD, hh * dh, C, dh, ws->Kt, ldk);
      att_head(ws, dh, C, ws->Kt, ldk, ws->Vh + hh * dh, HD, m->scale, qb + hh * dh, (size_t)HD, -1, -1, C, ob + hh * dh, (size_t)HD, ws->att, (unsigned)l, 0,
               (unsigned)hh, 1, NULL);
    }
    /* projection + residual, LN2, FFN + residual */
    for (int t0 = 0; t0 < C; t0 += R) {
      const int rows = C - t0 < R ? C - t0 : R;
      float *tk = tok + (size_t)t0 * d;
      lin(B->projWt, (size_t)m->dp, m->dp, B->projb, HD, ob + (size_t)t0 * HD, (size_t)HD, rows, Y, ys, xd);
      residual(ws, tk, (size_t)d, Y, ys, rows, d, 15, 8, (unsigned)l, (unsigned)t0);
      norm_rows(ws, m->norm_kind, tk, (size_t)d, rows, d, B->ln2g, B->ln2b, m->eps, xt, (size_t)d, 9, (unsigned)l, (unsigned)t0, NULL, NULL);
      lin(B->ff1Wt, (size_t)m->of1, m->of1, B->ff1b, d, xt, (size_t)d, rows, Y, ys, xd);
      ffn_act(ws, m, Y, ys, rows, ws->gf, ws->hid, (unsigned)l, (unsigned)t0);
      lin(B->ff2Wt, (size_t)m->dp, m->dp, B->ff2b, m->h, ws->hid, (size_t)m->h, rows, Y, ys, xd);
      residual(ws, tk, (size_t)d, Y, ys, rows, d, 39, 13, (unsigned)l, (unsigned)t0);
    }
  }
  if (m->need_pool) {
    double *S = ws->S;
    for (int i = 0; i < d; i++) S[i] = 0;
    for (int t0 = 0; t0 < C; t0 += R) {
      const int rows = C - t0 < R ? C - t0 : R;
      norm_rows(ws, m->norm_kind, tok + (size_t)t0 * d, (size_t)d, rows, d, m->lnfg, m->lnfb, m->eps, xt, (size_t)d, 32, 0, (unsigned)t0, NULL, NULL);
      for (int r = 0; r < rows; r++)
        for (int i = 0; i < d; i++) S[i] = S[i] + (double)xt[(size_t)r * d + i];
    }
    float *mp = ws->mp;
    pool_finish(ws, S, d, C, mp, NULL);
    if (m->n_ctx) {
      lin(m->WxT, (size_t)m->nxp, m->nxp, m->bx, d, mp, (size_t)d, 1, Y, ys, xd);
      for (int i = 0; i < m->n_ctx; i++) {
        if (ctx_out) ctx_out[i] = (float)Y[i];
        NNX_TRACE(38, 0, 0, i, Y[i]);
      }
    }
    if (m->pooled) {
      double *u = (double *)(void *)(cache + 32);
#if NNX_TEST_BREAK == 6
      lin(m->WpT, (size_t)m->ncp, m->ncp, NULL, d, mp, (size_t)d, 1, Y, ys, xd); /* break 6: bias added last */
      for (int i = 0; i < m->n_cand; i++) Y[i] = Y[i] + m->bc[i];
#else
      lin(m->WpT, (size_t)m->ncp, m->ncp, m->bc, d, mp, (size_t)d, 1, Y, ys, xd);
#endif
      for (int i = 0; i < m->n_cand; i++) {
        u[i] = Y[i];
        NNX_TRACE(36, 0, 0, i, Y[i]);
      }
    }
  }
  if (NNX_TRACE_ON) {
    ws->tr_out[0] = ws->tr_main;
    ws->tr_n = 1;
  }
  return 0;
}

/* ================================================================ candidates: chunks of up to NNX_KB rows, each row as §5.2 */
static void cand_chunk(const nnx_model *m, nnx_ws *ws, const uint8_t *cache, const float *X, size_t stride, int k, float *Yout) {
  const int d = m->d, C = m->C, L = m->L, H = m->H, dh = m->dh, HD = m->HD, HDp = m->HDp, oq = m->oq;
  const int ldk = (C + 2) & ~1;
  float *tok = ws->tok, *xt = ws->xt, *cq = ws->qb, *ob = ws->ob;
  double *Y = ws->Y, *xd = ws->xd;
  const size_t ys = (size_t)m->max_os, H3 = 3 * (size_t)HD;
  const size_t ub = m->pooled ? 8 * (size_t)m->n_cand : 0, kvb = (size_t)C * HD * 4;
  const unsigned T0 = NNX_CT0;
  for (int r = 0; r < NNX_KB; r++) ws->tr_c[r] = 0;
  /* the candidate token */
  for (int kk = 0; kk < m->cand_np; kk++) {
    const nnx_pproj *P = &m->proj[m->cand_proj[kk]];
    for (int r = 0; r < k; r++) gather(m->rng, m->cand_rr[kk], X + (size_t)r * stride, ws->gin + (size_t)r * P->in);
    lin(P->Wt, (size_t)m->dp, m->dp, P->b, P->in, ws->gin, (size_t)P->in, k, Y, ys, xd);
    tok_part(ws, m, kk, Y, ys, k, NULL, tok, m->type_cand, 0, T0);
  }
  for (int l = 0; l < L; l++) {
    const nnx_pblk *B = &m->blk[l];
    const float *Kc = (const float *)(const void *)(cache + 32 + ub + (size_t)l * 2 * kvb), *Vc = (const float *)(const void *)(cache + 32 + ub + (size_t)l * 2 * kvb + kvb);
    norm_rows(ws, m->norm_kind, tok, (size_t)d, k, d, B->ln1g, B->ln1b, m->eps, xt, (size_t)d, 1, (unsigned)l, T0, NULL, NULL);
    lin(B->qkvWt, (size_t)oq, oq, B->qkvb, d, xt, (size_t)d, k, Y, ys, xd);
    for (int r = 0; r < k; r++) {
      const double *y = Y + (size_t)r * ys;
      float *q = cq + (size_t)r * H3;
      for (int i = 0; i < HD; i++) {
        q[i] = (float)y[i];
        q[HD + i] = (float)y[HDp + i];
        q[2 * HD + i] = (float)y[2 * HDp + i];
        NNX_TRACE(4, l, T0 + r, i, y[i]);
        NNX_TRACE(4, l, T0 + r, HD + i, y[HDp + i]);
        NNX_TRACE(4, l, T0 + r, 2 * HD + i, y[2 * HDp + i]);
      }
    }
    v_all(Vc, (size_t)C * HD, ws->Vh);
    for (int hh = 0; hh < H; hh++) {
      k_cols(Kc, (size_t)HD, hh * dh, C, dh, ws->Kt, ldk);
      att_head(ws, dh, C, ws->Kt, ldk, ws->Vh + hh * dh, HD, m->scale, cq + hh * dh, H3, HD, 2 * HD, k, ob + hh * dh, (size_t)HD, ws->att, (unsigned)l, T0,
               (unsigned)hh, 1, NULL);
    }
    lin(B->projWt, (size_t)m->dp, m->dp, B->projb, HD, ob, (size_t)HD, k, Y, ys, xd);
    residual(ws, tok, (size_t)d, Y, ys, k, d, 15, 8, (unsigned)l, T0);
    norm_rows(ws, m->norm_kind, tok, (size_t)d, k, d, B->ln2g, B->ln2b, m->eps, xt, (size_t)d, 9, (unsigned)l, T0, NULL, NULL);
    lin(B->ff1Wt, (size_t)m->of1, m->of1, B->ff1b, d, xt, (size_t)d, k, Y, ys, xd);
    ffn_act(ws, m, Y, ys, k, ws->gf, ws->hid, (unsigned)l, T0);
    lin(B->ff2Wt, (size_t)m->dp, m->dp, B->ff2b, m->h, ws->hid, (size_t)m->h, k, Y, ys, xd);
    residual(ws, tok, (size_t)d, Y, ys, k, d, 39, 13, (unsigned)l, T0);
  }
  norm_rows(ws, m->norm_kind, tok, (size_t)d, k, d, m->lnfg, m->lnfb, m->eps, xt, (size_t)d, 32, 0, T0, NULL, NULL);
  const double *base = m->bc;
  if (m->pooled) {
    double *u = ws->ub;
    memcpy(u, cache + 32, ub);
    for (int i = m->n_cand; i < m->ncp; i++) u[i] = 0.0;
    base = u;
  }
  lin(m->WcT, (size_t)m->ncp, m->ncp, base, d, xt, (size_t)d, k, Y, ys, xd);
  const int n = m->n_cand;
  for (int r = 0; r < k; r++)
    for (int i = 0; i < n; i++) {
      Yout[(size_t)r * n + i] = (float)Y[(size_t)r * ys + i];
      NNX_TRACE(37, 0, T0 + r, i, Y[(size_t)r * ys + i]);
    }
}

void nnx__cand(const nnx_model *m, nnx_ws *ws, const uint8_t *cache, const float *X, size_t K, size_t stride, float *Y) {
  ws->tr_list_n = 0;
  for (size_t k0 = 0; k0 < K; k0 += NNX_KB) {
    const int k = K - k0 < NNX_KB ? (int)(K - k0) : NNX_KB;
    cand_chunk(m, ws, cache, X + k0 * stride, stride, k, Y + k0 * (size_t)m->n_cand);
    if (NNX_TRACE_ON)
      for (int r = 0; r < k; r++)
        if (k0 + (size_t)r < NNX_TRACE_KMAX) ws->tr_out[k0 + (size_t)r] = ws->tr_c[r];
  }
  if (NNX_TRACE_ON) ws->tr_n = (long)K;
}

/* ================================================================ MLP (§5.2 (6)) */
#if NNX_TEST_BREAK == 16
/* break 16: the MLP's qsilu in float32 (the qswiglu gate's version, qsilu_f of f32(s)) instead of the double qsilu_d */
#define MLP_QSILU(s) ((double)qsilu_f((float)(s)))
#else
#define MLP_QSILU(s) qsilu_d(s)
#endif
#if NNX_TEST_BREAK == 29
/* break 29: the MLP's tanh with y * (1 / Q) instead of the division y / Q; everything else as rtanh.h's rtanh_d (constants,
 * Horner order with the barriers, threshold, clamp) */
static double mlp_tanh_recip(double x) {
  static const double p[10] = {RTANH_P0, RTANH_P1, RTANH_P2, RTANH_P3, RTANH_P4, RTANH_P5, RTANH_P6, RTANH_P7, RTANH_P8, RTANH_P9};
  static const double q[11] = {RTANH_Q0, RTANH_Q1, RTANH_Q2, RTANH_Q3, RTANH_Q4, RTANH_Q5, RTANH_Q6, RTANH_Q7, RTANH_Q8, RTANH_Q9, RTANH_Q10};
  if (fabs(x) > RTANH_C) return x < 0 ? -1.0 : 1.0;
  const double s = x * x;
  double P = p[9] * s;
  NNX_KEEP(P);
  P = P + p[8];
  for (int k = 7; k >= 0; k--) {
    P = P * s;
    NNX_KEEP(P);
    P = P + p[k];
  }
  double Q = q[10] * s;
  NNX_KEEP(Q);
  Q = Q + q[9];
  for (int k = 8; k >= 0; k--) {
    Q = Q * s;
    NNX_KEEP(Q);
    Q = Q + q[k];
  }
  double y = x * P;
  NNX_KEEP(y);
  y = y * (1.0 / Q);
  y = y > 1.0 ? 1.0 : y;
  return y < -1.0 ? -1.0 : y;
}
#define MLP_TANH(s) mlp_tanh_recip(s)
#else
#define MLP_TANH(s) rtanh_d(s)
#endif
/* hidden layer l: the activation of the sums Y[0, nout) -> Y (double) and z (float); trace kinds 50, 48. relu: compare + select;
 * rsilu, qsilu (1.4.0): rsilu.h's / qsilu.h's canonical double version (NEON: the pair versions rsilu_d2 / qsilu_d2, the same bits
 * per lane; an odd last value: the scalar one); tanh (1.6.0): rtanh.h's rtanh_d2 / rtanh_d the same way. Every act code is named;
 * any other code aborts (finish_mlp in nnx_spec.c maps every enum value and refuses the rest, so it cannot occur from a file). */
static void mlp_act(nnx_ws *ws, int act, int l, double *Y, float *z, int nout) {
  int i = 0;
  for (int q = 0; q < nout; q++) NNX_TRACE(50, l, 0, q, Y[q]);
#if NNX_NEON
  const float64x2_t zr = vdupq_n_f64(0.0);
  for (; i + 2 <= nout; i += 2) {
    const float64x2_t s = vld1q_f64(Y + i);
    float64x2_t a;
    if (act == NNX_ACT_RELU) {
#if NNX_TEST_BREAK == 7
      a = vmaxq_f64(s, zr);
#else
      a = vbslq_f64(vcltq_f64(s, zr), zr, s);
#endif
    } else if (act == NNX_ACT_RSILU) {
      a = rsilu_d2(s);
    } else if (act == NNX_ACT_QSILU) {
#if NNX_TEST_BREAK == 16
      a = vcombine_f64(vdup_n_f64(MLP_QSILU(vgetq_lane_f64(s, 0))), vdup_n_f64(MLP_QSILU(vgetq_lane_f64(s, 1))));
#else
      a = qsilu_d2(s);
#endif
    } else if (act == NNX_ACT_TANH) {
#if NNX_TEST_BREAK == 29
      a = vcombine_f64(vdup_n_f64(MLP_TANH(vgetq_lane_f64(s, 0))), vdup_n_f64(MLP_TANH(vgetq_lane_f64(s, 1))));
#else
      a = rtanh_d2(s);
#endif
    } else {
      abort(); /* an unknown act code (see above) */
    }
    vst1q_f64(Y + i, a);
    vst1_f32(z + i, vcvt_f32_f64(a));
  }
#endif
  for (; i < nout; i++) {
    const double s = Y[i];
    double a;
    if (act == NNX_ACT_RELU) {
#if NNX_TEST_BREAK == 7
      a = s > 0 ? s : 0.0;
#else
      a = s < 0 ? 0.0 : s;
#endif
    } else if (act == NNX_ACT_RSILU) {
      a = rsilu_d(s);
    } else if (act == NNX_ACT_QSILU) {
      a = MLP_QSILU(s);
    } else if (act == NNX_ACT_TANH) {
      a = MLP_TANH(s);
    } else {
      abort(); /* an unknown act code (see above) */
    }
    Y[i] = a;
    z[i] = (float)a;
  }
  for (int q = 0; q < nout; q++) NNX_TRACE(48, l, 0, q, Y[q]);
}
/* last layer l: y[i] = f32(Y[i]) for every i < nout, or only for the listed rows; trace kind 49 */
static void mlp_store(nnx_ws *ws, int l, const double *Y, float *y, int nout, const int32_t *rows, size_t n_rows) {
  if (rows) {
    for (size_t k = 0; k < n_rows; k++) {
      const int i = rows[k];
      y[i] = (float)Y[i];
      NNX_TRACE(49, l, 0, i, Y[i]);
    }
  } else {
    for (int i = 0; i < nout; i++) {
      y[i] = (float)Y[i];
      NNX_TRACE(49, l, 0, i, Y[i]);
    }
  }
}
/* one row through every layer (nnx__mlp, and nnx_mlp_batch on small nets); the trace accumulates into ws->tr_main */
static void mlp_fwd_row(const nnx_model *m, nnx_ws *ws, const float *x, float *y, const int32_t *rows, size_t n_rows) {
  const float *h = x;
  double *Y = ws->Y;
  for (int l = 0; l < m->ml; l++) {
    const nnx_pmlp *P = &m->mlay[l];
    mlp_lin(P->Wt, P->os, P->b, P->nin, P->nout, h, ws->idx, Y, P->finite);
    if (l + 1 < m->ml) {
      float *z = (l & 1) ? ws->h1 : ws->h0;
      mlp_act(ws, m->m_act, l, Y, z, P->nout);
      h = z;
    } else {
      mlp_store(ws, l, Y, y, P->nout, rows, n_rows);
    }
  }
}
void nnx__mlp(const nnx_model *m, nnx_ws *ws, const float *x, float *y, const int32_t *rows, size_t n_rows) {
  ws->tr_main = 0;
  ws->tr_list_n = 0;
  mlp_fwd_row(m, ws, x, y, rows, n_rows);
  if (NNX_TRACE_ON) {
    ws->tr_out[0] = ws->tr_main;
    ws->tr_n = 1;
  }
}
/* K rows in blocks of NNX_MB: every layer of a block with mlp_lin_blk (each weight read once per block when the union path is
 * taken), then the rows' activations one by one exactly as nnx__mlp. A net whose layers are all small (nin <= NNX_MB_NIN_SMALL:
 * there neither the union path nor the blocked row path beats single rows; DESIGN.md §5.4 f) runs each row through mlp_fwd_row,
 * the code of nnx__mlp.
 * Trace builds: each row's trace is accumulated on its own (ws->tr_main is swapped per row) and is that of nnx__mlp on the row;
 * tr_out[k] = row k's trace. */
void nnx__mlp_batch(const nnx_model *m, nnx_ws *ws, const float *X, size_t K, size_t stride, float *Yo, const int32_t *rows, size_t n_rows) {
  ws->tr_list_n = 0;
  const size_t mo = (size_t)m->m_maxo, no = (size_t)m->m_out;
  int small = NNX_TEST_MB == 0; /* the forced-path test builds always take the blocks */
  for (int l = 0; l < m->ml; l++) small &= m->mlay[l].nin <= NNX_MB_NIN_SMALL;
  if (small) {
    for (size_t k = 0; k < K; k++) {
      ws->tr_main = 0;
      mlp_fwd_row(m, ws, X + k * stride, Yo + k * no, rows, n_rows);
      if (NNX_TRACE_ON && k < NNX_TRACE_KMAX) ws->tr_out[k] = ws->tr_main;
    }
    if (NNX_TRACE_ON) {
      ws->tr_main = 0;
      ws->tr_n = (long)K;
    }
    return;
  }
  for (size_t k0 = 0; k0 < K; k0 += NNX_MB) {
    const int R = K - k0 < NNX_MB ? (int)(K - k0) : NNX_MB;
    uint64_t tacc[NNX_MB] = {0};
    const float *h = X + k0 * stride;
    size_t hs = stride;
    for (int l = 0; l < m->ml; l++) {
      const nnx_pmlp *P = &m->mlay[l];
      mlp_lin_blk(P->Wt, P->os, P->b, P->nin, P->nout, h, hs, R, ws->idx, ws->xd, ws->Y, mo, P->finite, 0);
      float *zb = (l & 1) ? ws->h1 : ws->h0;
      for (int t = 0; t < R; t++) {
        if (NNX_TRACE_ON) ws->tr_main = tacc[t];
        if (l + 1 < m->ml) mlp_act(ws, m->m_act, l, ws->Y + t * mo, zb + t * mo, P->nout);
        else mlp_store(ws, l, ws->Y + t * mo, Yo + (k0 + (size_t)t) * no, P->nout, rows, n_rows);
        if (NNX_TRACE_ON) tacc[t] = ws->tr_main;
      }
      h = zb;
      hs = mo;
    }
    if (NNX_TRACE_ON)
      for (int t = 0; t < R; t++)
        if (k0 + (size_t)t < NNX_TRACE_KMAX) ws->tr_out[k0 + (size_t)t] = tacc[t];
  }
  if (NNX_TRACE_ON) {
    ws->tr_main = 0;
    ws->tr_n = (long)K;
  }
}

/* ================================================================ public entry points (argument checks) */
static nnx_ws *ws_of(const nnx_model *m, nnx_ws *ws) {
  if (!ws) ws = m->ws0;
  if (!ws || ws->magic != NNX_WS_MAGIC || ws->m != m || ws->bytes < m->ws_bytes) return NULL;
  return ws;
}
int nnx_context(const nnx_model *m, nnx_ws *ws, const float *x, size_t x_len, void *cache, size_t cache_len, float *ctx_out) {
  if (!m || m->magic != NNX_MODEL_MAGIC) return NNX_E_ARG;
  if (m->kind != NNX_KIND_TFM) return NNX_E_STATE;
  if (!(ws = ws_of(m, ws))) return NNX_E_STATE;
  uint8_t *cb = (uint8_t *)cache;
  if (m->has_cand) {
    if (!cb || cache_len < m->cache_bytes || ((uintptr_t)cb & 7)) return NNX_E_ARG;
    uint64_t *hdr = (uint64_t *)cache;
    hdr[0] = NNX_CACHE_MAGIC;
    hdr[1] = m->id8;
    hdr[2] = 0; /* invalid until the end */
    hdr[3] = (uint64_t)m->C;
  } else cb = NULL;
  if (!x || x_len < (size_t)m->ctx_dim) return NNX_E_ARG;
  const int rc = nnx__context(m, ws, x, cb, ctx_out);
  if (rc) return rc;
  if (cb) ((uint64_t *)cache)[2] = (uint64_t)m->C;
  return NNX_OK;
}
int nnx_cand(const nnx_model *m, nnx_ws *ws, const void *cache, size_t cache_len, const float *X, size_t K, size_t stride, float *Y) {
  if (!m || m->magic != NNX_MODEL_MAGIC) return NNX_E_ARG;
  if (m->kind != NNX_KIND_TFM || !m->has_cand) return NNX_E_STATE;
  if (!(ws = ws_of(m, ws))) return NNX_E_STATE;
  if (!cache || cache_len < m->cache_bytes || ((uintptr_t)cache & 7)) return NNX_E_ARG;
  const uint64_t *hdr = (const uint64_t *)cache;
  if (hdr[0] != NNX_CACHE_MAGIC || hdr[1] != m->id8 || hdr[2] != (uint64_t)m->C) return NNX_E_STATE;
  if (!X || !Y || K < 1 || stride < (size_t)m->cand_dim) return NNX_E_ARG;
  nnx__cand(m, ws, (const uint8_t *)cache, X, K, stride, Y);
  return NNX_OK;
}
int nnx_mlp(const nnx_model *m, nnx_ws *ws, const float *x, size_t x_len, float *y, const int32_t *rows, size_t n_rows) {
  if (!m || m->magic != NNX_MODEL_MAGIC) return NNX_E_ARG;
  if (m->kind != NNX_KIND_MLP) return NNX_E_STATE;
  if (!(ws = ws_of(m, ws))) return NNX_E_STATE;
  if (!x || !y || x_len < (size_t)m->m_in) return NNX_E_ARG;
  if (rows)
    for (size_t k = 0; k < n_rows; k++)
      if (rows[k] < 0 || rows[k] >= m->m_out) return NNX_E_ARG;
  nnx__mlp(m, ws, x, y, rows, n_rows);
  return NNX_OK;
}
int nnx_mlp_batch(const nnx_model *m, nnx_ws *ws, const float *X, size_t K, size_t stride, float *Y, const int32_t *rows, size_t n_rows) {
  if (!m || m->magic != NNX_MODEL_MAGIC) return NNX_E_ARG;
  if (m->kind != NNX_KIND_MLP) return NNX_E_STATE;
  if (!(ws = ws_of(m, ws))) return NNX_E_STATE;
  if (!X || !Y || K < 1 || stride < (size_t)m->m_in) return NNX_E_ARG;
  /* X reads (K - 1) * stride + mlp_in floats, Y gets K * mlp_out: no overflow, and they must not overlap */
  size_t xn, yn;
  if (__builtin_mul_overflow(K - 1, stride, &xn) || __builtin_add_overflow(xn, (size_t)m->m_in, &xn) || xn > SIZE_MAX / 4 ||
      __builtin_mul_overflow(K, (size_t)m->m_out, &yn) || yn > SIZE_MAX / 4)
    return NNX_E_ARG;
  const uintptr_t xb = (uintptr_t)X, xe = xb + xn * 4, yb = (uintptr_t)Y, ye = yb + yn * 4;
  if (xb < ye && yb < xe) return NNX_E_ARG;
  if (rows)
    for (size_t k = 0; k < n_rows; k++)
      if (rows[k] < 0 || rows[k] >= m->m_out) return NNX_E_ARG;
  nnx__mlp_batch(m, ws, X, K, stride, Y, rows, n_rows);
  return NNX_OK;
}
long nnx_ws_trace(const nnx_ws *ws, uint64_t *out, size_t n) {
  if (!NNX_TRACE_ON || !ws || ws->magic != NNX_WS_MAGIC) return -1;
  const size_t have = (size_t)ws->tr_n < NNX_TRACE_KMAX ? (size_t)ws->tr_n : NNX_TRACE_KMAX;
  for (size_t i = 0; i < n && i < have; i++) out[i] = ws->tr_out[i];
  return ws->tr_n;
}
int nnx_ws_trace_list(nnx_ws *ws, uint64_t *buf, size_t cap) {
  if (!NNX_TRACE_ON || !ws || ws->magic != NNX_WS_MAGIC) return NNX_E_STATE;
  ws->tr_list = buf;
  ws->tr_list_cap = buf ? cap : 0;
  ws->tr_list_n = 0;
  return NNX_OK;
}
long nnx_ws_trace_list_len(const nnx_ws *ws) {
  if (!NNX_TRACE_ON || !ws || ws->magic != NNX_WS_MAGIC) return -1;
  return ws->tr_list_n;
}

/* ================================================================ the float32 gate kernels on given (a, c) pairs (tests only:
 * common/tests/t10_gate.js, common/tests/t11_qswiglu.js). n pairs a[k], c[k] (doubles, as ff1 outputs), in rows of h (the last row may be
 * shorter): the production ffn_act of an rswiglu or qswiglu model (kind) on each row -> ga[k] = a', gc[k] = c', hid[k].
 * Returns 0, or NNX_E_NOMEM / NNX_E_ARG. */
int nnx__gate_test(int kind, const double *a, const double *c, size_t n, int h, float *ga, float *gc, float *hid) {
  if (h < 1 || h > 65536 || !nnx_ffn_f32gate(kind)) return NNX_E_ARG;
  nnx_ws w0; /* NNX_TRACE (trace builds) adds into it; never read */
  memset(&w0, 0, sizeof w0);
  nnx_ws *ws = &w0;
  nnx_model fm;
  memset(&fm, 0, sizeof fm);
  fm.ffn = kind;
  const int hp = nnx_up8(h);
  double *Y = (double *)malloc((size_t)2 * hp * 8);
  float *gf = (float *)malloc((size_t)2 * hp * 4);
  if (!Y || !gf) {
    free(Y);
    free(gf);
    return NNX_E_NOMEM;
  }
  for (size_t k0 = 0; k0 < n; k0 += (size_t)h) {
    const int hr = n - k0 < (size_t)h ? (int)(n - k0) : h;
    fm.h = hr;
    fm.hp = nnx_up8(hr);
    memset(Y, 0, (size_t)2 * hp * 8);
    memcpy(Y, a + k0, (size_t)hr * 8);
    memcpy(Y + fm.hp, c + k0, (size_t)hr * 8);
    ffn_act(ws, &fm, Y, (size_t)2 * fm.hp, 1, gf, hid + k0, 0, 0);
    memcpy(ga + k0, gf, (size_t)hr * 4);
    memcpy(gc + k0, gf + fm.hp, (size_t)hr * 4);
  }
  free(Y);
  free(gf);
  return 0;
}

/* tests only (common/tests/t14_qsilu.js; tanh 1.6.0): the production mlp_act of a hidden layer with activation act (NNX_ACT_*) on n given
 * double sums, in rows of h (the last row may be shorter) -> y[k] (the double activation) and z[k] (its float32 rounding). 0 or NNX_E_*. */
int nnx__mlp_act_test(int act, const double *x, size_t n, int h, double *y, float *z) {
  if (h < 1 || h > 65536 || (act != NNX_ACT_RELU && act != NNX_ACT_RSILU && act != NNX_ACT_QSILU && act != NNX_ACT_TANH) || !x || !y || !z)
    return NNX_E_ARG;
  nnx_ws w0; /* NNX_TRACE (trace builds) adds into it; never read */
  memset(&w0, 0, sizeof w0);
  for (size_t k0 = 0; k0 < n; k0 += (size_t)h) {
    const int hr = n - k0 < (size_t)h ? (int)(n - k0) : h;
    memcpy(y + k0, x + k0, (size_t)hr * 8);
    mlp_act(&w0, act, 0, y + k0, z + k0, hr);
  }
  return 0;
}

/* tests only (common/tests/t18_rmsnorm.js, 1.5.0): `rows` rows of d floats through the production norm (norm_rows) of kind NNX_NORM_LAYERNORM /
 * NNX_NORM_RMSNORM; b NULL = RMS bias off (NNX_E_ARG for LayerNorm); st: 2 doubles per row (mu or ms, r), yd: rows * d doubles (outputs
 * before rounding), Y: rows * d floats */
int nnx__norm_test(int kind, int rows, int d, const float *X, const double *g, const double *b, double eps, float *Y, double *st,
                   double *yd) {
  if ((kind != NNX_NORM_LAYERNORM && kind != NNX_NORM_RMSNORM) || rows < 0 || d < 1 || d > 65536 || !X || !g || !Y || !st || !yd ||
      (kind == NNX_NORM_LAYERNORM && !b))
    return NNX_E_ARG;
  nnx_ws w0; /* NNX_TRACE (trace builds) adds into it; never read */
  memset(&w0, 0, sizeof w0);
  norm_rows(&w0, kind, X, (size_t)d, rows, d, g, b, eps, Y, (size_t)d, 1, 0, 0, st, yd);
  return NNX_OK;
}

int nnx__mlp_layer_test(const float *W, const float *b, int nin, int nout, const float *X, size_t K, int mode, double *Yo) {
  if (nin < 1 || nout < 1 || nin > (1 << 24) || nout > (1 << 24) || mode < 0 || mode > 3 || !W || !X || !Yo) return NNX_E_ARG;
  const int os = nnx_up8(nout);
  float *Wt = (float *)calloc((size_t)nin * os, 4);
  double *bd = b ? (double *)calloc((size_t)os, 8) : NULL, *Y = (double *)malloc((size_t)NNX_MB * os * 8), *xu = (double *)malloc((size_t)NNX_MB * nin * 8);
  int32_t *idx = (int32_t *)malloc((size_t)(NNX_MB + 1) * nin * 4);
  int rc = 0;
  if (!Wt || (b && !bd) || !Y || !xu || !idx) rc = NNX_E_NOMEM;
  if (!rc) {
    for (int i = 0; i < nout; i++)
      for (int j = 0; j < nin; j++) Wt[(size_t)j * os + i] = W[(size_t)i * nin + j];
    if (bd)
      for (int i = 0; i < nout; i++) bd[i] = (double)b[i];
    const int finite = nnx__all_finite(Wt, (size_t)nin * os);
    const size_t step = mode ? NNX_MB : 1;
    for (size_t k0 = 0; k0 < K; k0 += step) {
      const int R = K - k0 < step ? (int)(K - k0) : (int)step;
      if (mode == 0) mlp_lin(Wt, os, bd, nin, nout, X + k0 * nin, idx, Y, finite);
      else mlp_lin_blk(Wt, os, bd, nin, nout, X + k0 * nin, (size_t)nin, R, idx, xu, Y, (size_t)os, finite, mode - 1);
      for (int t = 0; t < R; t++) memcpy(Yo + (k0 + (size_t)t) * nout, Y + (size_t)t * os, (size_t)nout * 8);
    }
  }
  free(Wt); free(bd); free(Y); free(xu); free(idx);
  return rc;
}

int nnx__attn_test(int dh, int n, int R, int self, const float *Q, const float *K, const float *V, double scale, int mode, double *dbg, float *out) {
  if (dh < 1 || dh > 4096 || n < 1 || n > (1 << 20) || R < 0 || R > (1 << 20) || mode < 0 || mode > 1 || !(scale > 0) || !isfinite(scale) || !Q || !K ||
      !V || !dbg || !out)
    return NNX_E_ARG;
  const int ldk = (n + 2) & ~1, ldv = (dh + 1) & ~1;
  double *Kt = (double *)malloc((size_t)dh * ldk * 8), *Vh = (double *)malloc((size_t)n * ldv * 8);
  double *buf = (double *)malloc((2 * (size_t)(n + 4) + 6 * (size_t)ldv) * 8);
  nnx_ws w0; /* NNX_TRACE (trace builds) adds into it; never read */
  memset(&w0, 0, sizeof w0);
  int rc = 0;
  if (!Kt || !Vh || !buf) rc = NNX_E_NOMEM;
  if (!rc) {
    kv_cols(K, V, (size_t)dh, 0, n, dh, Kt, ldk, Vh, ldv);
    const size_t dbs = 2 * (size_t)n + 4 + (size_t)dh;
    for (size_t i = 0; i < (size_t)R * dbs; i++) dbg[i] = 0.0;
    att_head(&w0, dh, n, Kt, ldk, Vh, ldv, scale, Q, 3 * (size_t)dh, self ? dh : -1, self ? 2 * dh : -1, R, out, (size_t)dh, buf, 0, 0, 0, mode,
             dbg);
  }
  free(Kt); free(Vh); free(buf);
  return rc;
}

/* ================================================================ kernel probes (nnx_selftest; DESIGN.md §6.3, review R2)
 * The production kernels above on the inputs of c/nnx_probe.h (tools/make-probe.js): every double intermediate the kernels
 * expose (mu and r of LayerNorm and its outputs before rounding, linear-layer sums, scores, the softmax maximum, p and z, the
 * attention outputs A / z, FFN gate values, pooled means S / C, RSiLU) and the float outputs, compared bit for bit with the
 * values of strict IEEE arithmetic in the order of §5.2. A build whose compiler reorders sums, uses reciprocals, fuses products
 * or turns compare + select into max (forbidden options, a compiler ignoring the pragmas) gives other bits on these inputs. */
#include "nnx_probe.h"

static double pr_d(uint64_t b) {
  double v;
  memcpy(&v, &b, 8);
  return v;
}
static float pr_f(uint32_t b) {
  float v;
  memcpy(&v, &b, 4);
  return v;
}
static int pr_bad_d(double v, uint64_t want) { /* 1 unless v has the bits want (want NaN: any NaN) */
  uint64_t b;
  memcpy(&b, &v, 8);
  if (((want >> 52) & 0x7ff) == 0x7ff && (want & 0xfffffffffffffull)) return v == v;
  return b != want;
}
static int pr_bad_f(float v, uint32_t want) {
  uint32_t b;
  memcpy(&b, &v, 4);
  if (((want >> 23) & 0xff) == 0xff && (want & 0x7fffffu)) return v == v;
  return b != want;
}
typedef struct {
  double *p;
  size_t used, cap; /* doubles */
} pr_arena;
static void *pr_take(pr_arena *A, size_t bytes) { /* zeroed, 16-byte aligned (A->p is malloc'ed) */
  const size_t n = (bytes + 15) / 16 * 2;
  if (A->used + n > A->cap) return NULL;
  void *r = A->p + A->used;
  memset(r, 0, n * 8);
  A->used += n;
  return r;
}
#define PR_N(a) ((int)(sizeof(a) / sizeof((a)[0])))

int nnx__kprobe(unsigned *groups) {
  nnx_ws w0; /* NNX_TRACE (trace builds) adds into it; never read */
  memset(&w0, 0, sizeof w0);
  nnx_ws *ws = &w0;
  unsigned g = 0;
  int bad = 0;
  pr_arena A = {(double *)malloc((size_t)(NNX_PR_SCRATCH + 64) * sizeof(double)), 0, (size_t)NNX_PR_SCRATCH + 64};
  if (!A.p) {
    if (groups) *groups = 1u << NNX_PG_ALLOC;
    return 1;
  }
#define PR_D(grp, v, want)                     \
  do {                                         \
    if (pr_bad_d((v), (want))) {               \
      bad++;                                   \
      g |= 1u << (grp);                        \
    }                                          \
  } while (0)
#define PR_F(grp, v, want)                     \
  do {                                         \
    if (pr_bad_f((v), (want))) {               \
      bad++;                                   \
      g |= 1u << (grp);                        \
    }                                          \
  } while (0)
#define PR_NOMEM()                \
  do {                            \
    bad++;                        \
    g |= 1u << NNX_PG_ALLOC;      \
  } while (0)
  /* LayerNorm: mu, r, outputs before rounding, float outputs */
  for (int c = 0; c < PR_N(nnx_pr_ln_cases); c++) {
    const nnx_pr_ln *P = &nnx_pr_ln_cases[c];
    const int R = P->rows, d = P->d;
    A.used = 0;
    float *x = (float *)pr_take(&A, (size_t)R * d * 4), *y = (float *)pr_take(&A, (size_t)R * d * 4);
    double *gg = (double *)pr_take(&A, (size_t)d * 8), *bb = (double *)pr_take(&A, (size_t)d * 8);
    double *st = (double *)pr_take(&A, (size_t)R * 16), *yd = (double *)pr_take(&A, (size_t)R * d * 8);
    if (!x || !y || !gg || !bb || !st || !yd) { PR_NOMEM(); continue; }
    for (int i = 0; i < R * d; i++) x[i] = pr_f(P->x[i]);
    for (int i = 0; i < d; i++) {
      gg[i] = pr_d(P->g[i]);
      bb[i] = pr_d(P->b[i]);
    }
    ln_rows(ws, x, (size_t)d, R, d, gg, bb, pr_d(P->eps), y, (size_t)d, 1, 0, 0, st, yd);
    for (int i = 0; i < 2 * R; i++) PR_D(NNX_PG_LN, st[i], P->st[i]);
    for (int i = 0; i < R * d; i++) {
      PR_D(NNX_PG_LN, yd[i], P->yd[i]);
      PR_F(NNX_PG_LN, y[i], P->y[i]);
    }
  }
  /* RMSNorm (1.5.0), group RMS: ms, r, outputs before rounding, float outputs; bias off (b NULL) and on */
  for (int c = 0; c < PR_N(nnx_pr_rms_cases); c++) {
    const nnx_pr_rms *P = &nnx_pr_rms_cases[c];
    const int R = P->rows, d = P->d;
    A.used = 0;
    float *x = (float *)pr_take(&A, (size_t)R * d * 4), *y = (float *)pr_take(&A, (size_t)R * d * 4);
    double *gg = (double *)pr_take(&A, (size_t)d * 8), *bb = (double *)pr_take(&A, (size_t)d * 8);
    double *st = (double *)pr_take(&A, (size_t)R * 16), *yd = (double *)pr_take(&A, (size_t)R * d * 8);
    if (!x || !y || !gg || !bb || !st || !yd) { PR_NOMEM(); continue; }
    for (int i = 0; i < R * d; i++) x[i] = pr_f(P->x[i]);
    for (int i = 0; i < d; i++) {
      gg[i] = pr_d(P->g[i]);
      if (P->has_b) bb[i] = pr_d(P->b[i]);
    }
    rms_rows(ws, x, (size_t)d, R, d, gg, P->has_b ? bb : NULL, pr_d(P->eps), y, (size_t)d, 1, 0, 0, st, yd);
    for (int i = 0; i < 2 * R; i++) PR_D(NNX_PG_RMS, st[i], P->st[i]);
    for (int i = 0; i < R * d; i++) {
      PR_D(NNX_PG_RMS, yd[i], P->yd[i]);
      PR_F(NNX_PG_RMS, y[i], P->y[i]);
    }
  }
  /* linear layers (lin): 4-, 2- and 1-row paths */
  for (int c = 0; c < PR_N(nnx_pr_lin_cases); c++) {
    const nnx_pr_lin *P = &nnx_pr_lin_cases[c];
    const int nt = P->nt, nin = P->nin, os = P->os;
    A.used = 0;
    double *Wt = (double *)pr_take(&A, (size_t)nin * os * 8), *b = (double *)pr_take(&A, (size_t)os * 8);
    double *Y = (double *)pr_take(&A, (size_t)nt * os * 8), *xd = (double *)pr_take(&A, (size_t)nt * (nin + 2) * 8);
    float *x = (float *)pr_take(&A, (size_t)nt * nin * 4);
    if (!Wt || !b || !Y || !xd || !x) { PR_NOMEM(); continue; }
    for (int i = 0; i < nin * os; i++) Wt[i] = pr_d(P->Wt[i]);
    for (int i = 0; i < os; i++) b[i] = pr_d(P->b[i]);
    for (int i = 0; i < nt * nin; i++) x[i] = pr_f(P->x[i]);
    lin(Wt, (size_t)os, os, P->has_b ? b : NULL, nin, x, (size_t)nin, nt, Y, (size_t)os, xd);
    for (int i = 0; i < nt * os; i++) PR_D(NNX_PG_LIN, Y[i], P->Y[i]);
  }
  /* MLP layers (mlp_lin: float weights, zero inputs skipped, +-0 results recomputed) */
  for (int c = 0; c < PR_N(nnx_pr_mlp_cases); c++) {
    const nnx_pr_mlp *P = &nnx_pr_mlp_cases[c];
    const int nin = P->nin, nout = P->nout, os = P->os;
    A.used = 0;
    float *Wt = (float *)pr_take(&A, (size_t)nin * os * 4), *x = (float *)pr_take(&A, (size_t)nin * 4);
    double *b = (double *)pr_take(&A, (size_t)os * 8), *Y = (double *)pr_take(&A, (size_t)os * 8);
    int32_t *idx = (int32_t *)pr_take(&A, (size_t)nin * 4);
    if (!Wt || !x || !b || !Y || !idx) { PR_NOMEM(); continue; }
    for (int i = 0; i < nin * os; i++) Wt[i] = pr_f(P->Wt[i]);
    for (int i = 0; i < nin; i++) x[i] = pr_f(P->x[i]);
    for (int i = 0; i < os; i++) b[i] = pr_d(P->b[i]);
    mlp_lin(Wt, os, P->has_b ? b : NULL, nin, nout, x, idx, Y, 1);
    for (int i = 0; i < nout; i++) PR_D(NNX_PG_MLP, Y[i], P->Y[i]);
  }
  /* the block kernel of nnx_mlp_batch (mlp_lin_blk) on the same cases: 4 and 3 copies of the row; mode 0 (the production choice:
   * row by row through mlp_lin for the narrow cases, os <= NNX_MB_OS_NARROW; the block rule, here the union path, for the 33-output
   * case), forced union (the union scan and list, the union kernel), forced row path. Then 4 and 3 rows that differ, against
   * mlp_lin on each row (equal rows cannot catch a union that misses a lane, a row or the tail): the case's weights; the inputs in
   * groups of 4, group G (counted across the cases) nonzero in the lanes of the mask (7G + 3) mod 16 (all 16 masks over the 16
   * groups), lane l of group G only in row (G + l) mod R; the tail (nin mod 4 inputs, lanes l of group G) zero at l = 0 and
   * nonzero after it, also only in row (G + l) mod R. */
  int gbase = 0;
  for (int c = 0; c < PR_N(nnx_pr_mlp_cases); c++) {
    const nnx_pr_mlp *P = &nnx_pr_mlp_cases[c];
    const int nin = P->nin, nout = P->nout, os = P->os;
    A.used = 0;
    float *Wt = (float *)pr_take(&A, (size_t)nin * os * 4), *X = (float *)pr_take(&A, (size_t)NNX_MB * nin * 4);
    double *b = (double *)pr_take(&A, (size_t)os * 8), *Y = (double *)pr_take(&A, (size_t)NNX_MB * os * 8);
    double *xu = (double *)pr_take(&A, (size_t)NNX_MB * nin * 8);
    int32_t *idx = (int32_t *)pr_take(&A, (size_t)(NNX_MB + 1) * nin * 4);
    if (!Wt || !X || !b || !Y || !xu || !idx) { PR_NOMEM(); continue; }
    for (int i = 0; i < nin * os; i++) Wt[i] = pr_f(P->Wt[i]);
    for (int t = 0; t < NNX_MB; t++)
      for (int i = 0; i < nin; i++) X[t * nin + i] = pr_f(P->x[i]);
    for (int i = 0; i < os; i++) b[i] = pr_d(P->b[i]);
    for (int R = NNX_MB - 1; R <= NNX_MB; R++)
      for (int mode = 0; mode <= 2; mode++) {
        mlp_lin_blk(Wt, os, P->has_b ? b : NULL, nin, nout, X, (size_t)nin, R, idx, xu, Y, (size_t)os, 1, mode);
        for (int t = 0; t < R; t++)
          for (int i = 0; i < nout; i++) PR_D(NNX_PG_MLP, Y[(size_t)t * os + i], P->Y[i]);
      }
    float *X2 = (float *)pr_take(&A, (size_t)NNX_MB * nin * 4);
    double *Y1 = (double *)pr_take(&A, (size_t)NNX_MB * os * 8);
    if (!X2 || !Y1) { PR_NOMEM(); continue; }
    for (int R = NNX_MB - 1; R <= NNX_MB; R++) {
      memset(X2, 0, (size_t)NNX_MB * nin * 4);
      for (int j = 0; j < nin; j++) {
        const int G = gbase + (j >> 2), l = j & 3;
        if (j >= (nin & ~3) ? l != 0 : ((7 * G + 3) & 15) >> l & 1)
          X2[(size_t)((G + l) % R) * nin + j] = (float)(1 + j % 5) * (j & 1 ? -0.375f : 0.25f);
      }
      for (int t = 0; t < R; t++) mlp_lin(Wt, os, P->has_b ? b : NULL, nin, nout, X2 + (size_t)t * nin, idx, Y1 + (size_t)t * os, 1);
      for (int mode = 0; mode <= 2; mode++) {
        mlp_lin_blk(Wt, os, P->has_b ? b : NULL, nin, nout, X2, (size_t)nin, R, idx, xu, Y, (size_t)os, 1, mode);
        for (int t = 0; t < R; t++)
          for (int i = 0; i < nout; i++) {
            uint64_t want;
            memcpy(&want, &Y1[(size_t)t * os + i], 8);
            PR_D(NNX_PG_MLP, Y[(size_t)t * os + i], want);
          }
      }
    }
    gbase += nin >> 2;
  }
  /* attention scores and a candidate's score against itself */
  for (int c = 0; c < PR_N(nnx_pr_sc_cases); c++) {
    const nnx_pr_sc *P = &nnx_pr_sc_cases[c];
    const int dh = P->dh, n = P->n, ldk = P->ldk;
    A.used = 0;
    double *q = (double *)pr_take(&A, (size_t)dh * 8), *Kt = (double *)pr_take(&A, (size_t)dh * ldk * 8);
    double *ks = (double *)pr_take(&A, (size_t)dh * 8), *att = (double *)pr_take(&A, (size_t)(ldk + 2) * 8);
    if (!q || !Kt || !ks || !att) { PR_NOMEM(); continue; }
    for (int i = 0; i < dh; i++) {
      q[i] = pr_d(P->q[i]);
      ks[i] = pr_d(P->kself[i]);
    }
    for (int i = 0; i < dh * ldk; i++) Kt[i] = pr_d(P->Kt[i]);
    const double scale = pr_d(P->scale);
    scores(q, dh, Kt, ldk, n, scale, att);
    for (int j = 0; j < n; j++) PR_D(NNX_PG_SCORE, att[j], P->att[j]);
    PR_D(NNX_PG_SCORE, self_score(q, ks, dh, scale), P->self);
  }
  /* softmax: maximum, p, z */
  for (int c = 0; c < PR_N(nnx_pr_sm_cases); c++) {
    const nnx_pr_sm *P = &nnx_pr_sm_cases[c];
    const int n = P->n;
    A.used = 0;
    double *att = (double *)pr_take(&A, (size_t)(n + 2) * 8);
    if (!att) { PR_NOMEM(); continue; }
    for (int j = 0; j < n; j++) att[j] = pr_d(P->att[j]);
    const double M = att_max(att, n);
    PR_D(NNX_PG_SOFTMAX, M, P->M);
    const double z = att_exp(att, n, M);
    for (int j = 0; j < n; j++) PR_D(NNX_PG_SOFTMAX, att[j], P->p[j]);
    PR_D(NNX_PG_SOFTMAX, z, P->z);
  }
  /* attention output: A / z before rounding, float outputs */
  for (int c = 0; c < PR_N(nnx_pr_ao_cases); c++) {
    const nnx_pr_ao *P = &nnx_pr_ao_cases[c];
    const int n = P->n, dh = P->dh, ldv = P->ldv;
    A.used = 0;
    double *att = (double *)pr_take(&A, (size_t)n * 8), *Vh = (double *)pr_take(&A, (size_t)n * ldv * 8);
    double *vs = (double *)pr_take(&A, (size_t)ldv * 8), *od = (double *)pr_take(&A, (size_t)ldv * 8);
    float *out = (float *)pr_take(&A, (size_t)ldv * 4);
    if (!att || !Vh || !vs || !od || !out) { PR_NOMEM(); continue; }
    for (int j = 0; j < n; j++) att[j] = pr_d(P->att[j]);
    for (int i = 0; i < n * ldv; i++) Vh[i] = pr_d(P->Vh[i]);
    if (P->has_self)
      for (int i = 0; i < ldv; i++) vs[i] = pr_d(P->vself[i]);
    att_out(ws, att, n, Vh, ldv, P->has_self ? vs : NULL, pr_d(P->pself), dh, pr_d(P->z), out, 0, 0, 0, od);
    for (int e = 0; e < dh; e++) {
      PR_D(NNX_PG_ATTOUT, od[e], P->od[e]);
      PR_F(NNX_PG_ATTOUT, out[e], P->out[e]);
    }
  }
#if NNX_NEON
  /* the dh = 8 two-row kernels (scores2_dh8, att_exp2, att_out2_dh8) on the same cases: the case in both rows, and the case in one
   * row next to a row of NaNs (each row must give the case's values whatever the other row holds); groups SCORE, SOFTMAX, ATTOUT */
  for (int c = 0; c < PR_N(nnx_pr_sc_cases); c++) {
    const nnx_pr_sc *P = &nnx_pr_sc_cases[c];
    if (P->dh != 8) continue;
    const int n = P->n, ldk = P->ldk;
    A.used = 0;
    double *q = (double *)pr_take(&A, 64), *qn = (double *)pr_take(&A, 64), *Kt = (double *)pr_take(&A, (size_t)8 * ldk * 8);
    double *a0 = (double *)pr_take(&A, (size_t)(ldk + 2) * 8), *a1 = (double *)pr_take(&A, (size_t)(ldk + 2) * 8);
    double *ks = (double *)pr_take(&A, 64);
    if (!q || !qn || !Kt || !a0 || !a1 || !ks) { PR_NOMEM(); continue; }
    for (int i = 0; i < 8; i++) {
      q[i] = pr_d(P->q[i]);
      qn[i] = NAN;
      ks[i] = pr_d(P->kself[i]);
    }
    for (int i = 0; i < 8 * ldk; i++) Kt[i] = pr_d(P->Kt[i]);
    for (int k = 0; k < 3; k++) { /* rows (q, q), (q, NaN), (NaN, q) */
      scores2_dh8(k == 2 ? qn : q, k == 1 ? qn : q, Kt, ldk, n, pr_d(P->scale), a0, a1);
      for (int j = 0; j < n; j++) {
        if (k != 2) PR_D(NNX_PG_SCORE, a0[j], P->att[j]);
        if (k != 1) PR_D(NNX_PG_SCORE, a1[j], P->att[j]);
      }
    }
    PR_D(NNX_PG_SCORE, self_score(q, ks, 8, pr_d(P->scale)), P->self); /* the constant dh = 8 of att_two (unrolled) */
  }
  for (int c = 0; c < PR_N(nnx_pr_sm_cases); c++) {
    const nnx_pr_sm *P = &nnx_pr_sm_cases[c];
    const int n = P->n;
    A.used = 0;
    double *a0 = (double *)pr_take(&A, (size_t)(n + 2) * 8), *a1 = (double *)pr_take(&A, (size_t)(n + 2) * 8);
    if (!a0 || !a1) { PR_NOMEM(); continue; }
    for (int k = 0; k < 3; k++) {
      for (int j = 0; j < n; j++) {
        a0[j] = k == 2 ? NAN : pr_d(P->att[j]);
        a1[j] = k == 1 ? NAN : pr_d(P->att[j]);
      }
      double z0, z1;
      att_exp2(a0, a1, n, k == 2 ? NAN : pr_d(P->M), k == 1 ? NAN : pr_d(P->M), &z0, &z1);
      for (int j = 0; j < n; j++) {
        if (k != 2) PR_D(NNX_PG_SOFTMAX, a0[j], P->p[j]);
        if (k != 1) PR_D(NNX_PG_SOFTMAX, a1[j], P->p[j]);
      }
      if (k != 2) PR_D(NNX_PG_SOFTMAX, z0, P->z);
      if (k != 1) PR_D(NNX_PG_SOFTMAX, z1, P->z);
    }
  }
  for (int c = 0; c < PR_N(nnx_pr_ao_cases); c++) {
    const nnx_pr_ao *P = &nnx_pr_ao_cases[c];
    if (P->dh != 8) continue;
    const int n = P->n, ldv = P->ldv;
    A.used = 0;
    double *p = (double *)pr_take(&A, (size_t)n * 8), *pn = (double *)pr_take(&A, (size_t)n * 8), *Vh = (double *)pr_take(&A, (size_t)n * ldv * 8);
    double *vs = (double *)pr_take(&A, 64), *vn = (double *)pr_take(&A, 64), *od0 = (double *)pr_take(&A, 64), *od1 = (double *)pr_take(&A, 64);
    float *o0 = (float *)pr_take(&A, 32), *o1 = (float *)pr_take(&A, 32);
    if (!p || !pn || !Vh || !vs || !vn || !od0 || !od1 || !o0 || !o1) { PR_NOMEM(); continue; }
    for (int j = 0; j < n; j++) {
      p[j] = pr_d(P->att[j]);
      pn[j] = NAN;
    }
    for (int i = 0; i < n * ldv; i++) Vh[i] = pr_d(P->Vh[i]);
    for (int i = 0; i < 8; i++) {
      vs[i] = P->has_self ? pr_d(P->vself[i]) : 0.0;
      vn[i] = NAN;
    }
    const double ps = pr_d(P->pself), z = pr_d(P->z);
    for (int k = 0; k < 3; k++) {
      const int g0 = k == 2, g1 = k == 1; /* row with NaNs */
      att_out2_dh8(ws, g0 ? pn : p, g1 ? pn : p, n, Vh, ldv, P->has_self ? (g0 ? vn : vs) : NULL, g0 ? NAN : ps, P->has_self ? (g1 ? vn : vs) : NULL,
                   g1 ? NAN : ps, g0 ? NAN : z, g1 ? NAN : z, o0, o1, 0, 0, 0, 0, od0, od1);
      for (int e = 0; e < 8; e++) {
        if (!g0) {
          PR_D(NNX_PG_ATTOUT, od0[e], P->od[e]);
          PR_F(NNX_PG_ATTOUT, o0[e], P->out[e]);
        }
        if (!g1) {
          PR_D(NNX_PG_ATTOUT, od1[e], P->od[e]);
          PR_F(NNX_PG_ATTOUT, o1[e], P->out[e]);
        }
      }
    }
  }
#endif
  /* FFN activations: relu, swiglu: the values before rounding (written back into Y) and the floats; rswiglu, qswiglu: a', c' (the
   * double ff1 outputs rounded once to float32) and hid (float32 gate: NEON 4 lanes, scalar tail; -0, NaN, +-Inf, |a| > FLT_MAX,
   * float32 subnormal results, t > 1e6). The qswiglu cases report in their own group NNX_PG_QSILU (1.2.0). */
  for (int c = 0; c < PR_N(nnx_pr_ffn_cases); c++) {
    const nnx_pr_ffn *P = &nnx_pr_ffn_cases[c];
    const int rows = P->rows, h = P->h, hp = P->hp;
    const size_t ys = 2 * (size_t)hp;
    nnx_model fm;
    memset(&fm, 0, sizeof fm);
    fm.h = h;
    fm.hp = hp;
    fm.ffn = P->kind;
    A.used = 0;
    double *Y = (double *)pr_take(&A, (size_t)rows * ys * 8);
    float *hid = (float *)pr_take(&A, (size_t)rows * h * 4);
    float *gf = (float *)pr_take(&A, (size_t)rows * ys * 4); /* row r: a', c' of that row (ffn_act reuses 2 hp floats) */
    if (!Y || !hid || !gf) { PR_NOMEM(); continue; }
    for (size_t i = 0; i < (size_t)rows * ys; i++) Y[i] = pr_d(P->Y[i]);
    if (nnx_ffn_f32gate(P->kind)) {
      const unsigned grp = P->kind == NNX_FFN_QSWIGLU ? NNX_PG_QSILU : NNX_PG_FFN;
      for (int r = 0; r < rows; r++) { /* row by row, to read a', c' of each row from the kernel's own buffer */
        ffn_act(ws, &fm, Y + (size_t)r * ys, ys, 1, gf + (size_t)r * ys, hid + (size_t)r * h, 0, 0);
        for (int i = 0; i < h; i++) {
          PR_F(grp, gf[(size_t)r * ys + i], P->g[2 * r * h + i]);
          PR_F(grp, gf[(size_t)r * ys + hp + i], P->g[2 * r * h + h + i]);
          PR_F(grp, hid[r * h + i], P->hid[r * h + i]);
        }
      }
      continue;
    }
    ffn_act(ws, &fm, Y, ys, rows, gf, hid, 0, 0);
    for (int r = 0; r < rows; r++)
      for (int i = 0; i < h; i++) {
        PR_D(NNX_PG_FFN, Y[(size_t)r * ys + i], P->v[r * h + i]);
        PR_F(NNX_PG_FFN, hid[r * h + i], P->hid[r * h + i]);
      }
  }
  /* pooling S / C */
  for (int c = 0; c < PR_N(nnx_pr_pool_cases); c++) {
    const nnx_pr_pool *P = &nnx_pr_pool_cases[c];
    const int d = P->d;
    A.used = 0;
    double *S = (double *)pr_take(&A, (size_t)d * 8), *pd = (double *)pr_take(&A, (size_t)d * 8);
    float *mp = (float *)pr_take(&A, (size_t)d * 4);
    if (!S || !pd || !mp) { PR_NOMEM(); continue; }
    for (int i = 0; i < d; i++) S[i] = pr_d(P->S[i]);
    pool_finish(ws, S, d, P->C, mp, pd);
    for (int i = 0; i < d; i++) {
      PR_D(NNX_PG_POOL, pd[i], P->pd[i]);
      PR_F(NNX_PG_POOL, mp[i], P->mp[i]);
    }
  }
  /* RSiLU: rsilu.h's canonical double version (MLP activation; the NEON pair version too) and its float32 version (the rswiglu
   * gate: rsilu_f of f32(x), and the NEON 4-lane rsilu_f4) */
  for (int c = 0; c < PR_N(nnx_pr_rs_cases); c++) {
    const nnx_pr_rs *P = &nnx_pr_rs_cases[c];
    for (int i = 0; i < P->n; i++) PR_D(NNX_PG_RSILU, rsilu_d(pr_d(P->x[i])), P->y[i]);
    for (int i = 0; i < P->n; i++) PR_F(NNX_PG_RSILU, rsilu_f((float)pr_d(P->x[i])), P->yf[i]);
#if NNX_NEON
    for (int i = 0; i + 2 <= P->n; i += 2) {
      const float64x2_t yv = rsilu_d2(vcombine_f64(vdup_n_f64(pr_d(P->x[i])), vdup_n_f64(pr_d(P->x[i + 1]))));
      PR_D(NNX_PG_RSILU, vgetq_lane_f64(yv, 0), P->y[i]);
      PR_D(NNX_PG_RSILU, vgetq_lane_f64(yv, 1), P->y[i + 1]);
    }
    for (int i = 0; i + 4 <= P->n; i += 4) {
      const float xs[4] = {(float)pr_d(P->x[i]), (float)pr_d(P->x[i + 1]), (float)pr_d(P->x[i + 2]), (float)pr_d(P->x[i + 3])};
      float ys4[4];
      vst1q_f32(ys4, rsilu_f4(vld1q_f32(xs)));
      for (int k = 0; k < 4; k++) PR_F(NNX_PG_RSILU, ys4[k], P->yf[i + k]);
    }
#endif
  }
  /* QSiLU (1.2.0): qsilu.h's float32 version (the qswiglu gate: qsilu_f of f32(x), and the NEON 4-lane qsilu_f4), group QSILU */
  for (int c = 0; c < PR_N(nnx_pr_rs_cases); c++) {
    const nnx_pr_rs *P = &nnx_pr_rs_cases[c];
    for (int i = 0; i < P->n; i++) PR_F(NNX_PG_QSILU, qsilu_f((float)pr_d(P->x[i])), P->yq[i]);
#if NNX_NEON
    for (int i = 0; i + 4 <= P->n; i += 4) {
      const float xs[4] = {(float)pr_d(P->x[i]), (float)pr_d(P->x[i + 1]), (float)pr_d(P->x[i + 2]), (float)pr_d(P->x[i + 3])};
      float ys4[4];
      vst1q_f32(ys4, qsilu_f4(vld1q_f32(xs)));
      for (int k = 0; k < 4; k++) PR_F(NNX_PG_QSILU, ys4[k], P->yq[i + k]);
    }
#endif
  }
  /* QSiLU, double (1.4.0; the MLP's qsilu activation), group QSILUD: qsilu.h's canonical double version qsilu_d, its NEON pair
   * version qsilu_d2, and the production mlp_act of a qsilu MLP on the same values as hidden-layer sums (Y in place and z = f32(Y);
   * all n values: NEON pairs; the first n - 1: an odd count, so the scalar tail runs too) */
  for (int c = 0; c < PR_N(nnx_pr_rs_cases); c++) {
    const nnx_pr_rs *P = &nnx_pr_rs_cases[c];
    for (int i = 0; i < P->n; i++) PR_D(NNX_PG_QSILUD, qsilu_d(pr_d(P->x[i])), P->yqd[i]);
#if NNX_NEON
    for (int i = 0; i + 2 <= P->n; i += 2) {
      const float64x2_t yv = qsilu_d2(vcombine_f64(vdup_n_f64(pr_d(P->x[i])), vdup_n_f64(pr_d(P->x[i + 1]))));
      PR_D(NNX_PG_QSILUD, vgetq_lane_f64(yv, 0), P->yqd[i]);
      PR_D(NNX_PG_QSILUD, vgetq_lane_f64(yv, 1), P->yqd[i + 1]);
    }
#endif
    A.used = 0;
    double *Y = (double *)pr_take(&A, (size_t)P->n * 8);
    float *z = (float *)pr_take(&A, (size_t)P->n * 4);
    if (!Y || !z) { PR_NOMEM(); continue; }
    for (int m = P->n; m >= P->n - 1 && m > 0; m--) {
      for (int i = 0; i < m; i++) Y[i] = pr_d(P->x[i]);
      mlp_act(ws, NNX_ACT_QSILU, 0, Y, z, m);
      for (int i = 0; i < m; i++) {
        PR_D(NNX_PG_QSILUD, Y[i], P->yqd[i]);
        PR_F(NNX_PG_QSILUD, z[i], P->yqz[i]);
      }
    }
  }
  /* RTanh (1.6.0; the MLP's tanh activation), group TANH: rtanh.h's canonical double version rtanh_d, its NEON pair version
   * rtanh_d2, and the production mlp_act of a tanh MLP on the same values as hidden-layer sums (Y in place and z = f32(Y); all n
   * values: NEON pairs; the first n - 1: an odd count, so the scalar tail runs too) */
  for (int c = 0; c < PR_N(nnx_pr_th_cases); c++) {
    const nnx_pr_th *P = &nnx_pr_th_cases[c];
    for (int i = 0; i < P->n; i++) PR_D(NNX_PG_TANH, rtanh_d(pr_d(P->x[i])), P->y[i]);
#if NNX_NEON
    for (int i = 0; i + 2 <= P->n; i += 2) {
      const float64x2_t yv = rtanh_d2(vcombine_f64(vdup_n_f64(pr_d(P->x[i])), vdup_n_f64(pr_d(P->x[i + 1]))));
      PR_D(NNX_PG_TANH, vgetq_lane_f64(yv, 0), P->y[i]);
      PR_D(NNX_PG_TANH, vgetq_lane_f64(yv, 1), P->y[i + 1]);
    }
#endif
    A.used = 0;
    double *Y = (double *)pr_take(&A, (size_t)P->n * 8);
    float *z = (float *)pr_take(&A, (size_t)P->n * 4);
    if (!Y || !z) { PR_NOMEM(); continue; }
    for (int m = P->n; m >= P->n - 1 && m > 0; m--) {
      for (int i = 0; i < m; i++) Y[i] = pr_d(P->x[i]);
      mlp_act(ws, NNX_ACT_TANH, 0, Y, z, m);
      for (int i = 0; i < m; i++) {
        PR_D(NNX_PG_TANH, Y[i], P->y[i]);
        PR_F(NNX_PG_TANH, z[i], P->z[i]);
      }
    }
  }
#undef PR_D
#undef PR_F
#undef PR_NOMEM
  free(A.p);
  if (groups) *groups = g;
  return bad;
}
