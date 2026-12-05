/* nnx_internal.h -- shared internals of the nnx-tfm C library (not a public API). */
#ifndef NNX_INTERNAL_H
#define NNX_INTERNAL_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "nnx_tfm.h"

/* Forbidden compiler options (DESIGN.md §5.4): -ffast-math, -ffp-model=fast / aggressive, -funsafe-math-optimizations,
 * -fassociative-math, -freciprocal-math, -fapprox-func, -ffinite-math-only, -fno-signed-zeros. The ones that define a macro are
 * refused here; the others have no macro: the pragmas below switch reassociation and reciprocals off for this code anyway, and
 * nnx_selftest() runs the kernel probes (exact double intermediates on inputs where reordering or reciprocals change them). */
#if defined(__FAST_MATH__)
#error "nnx_tfm: -ffast-math breaks the fixed operation order (C = JS bit-identity); compile without it"
#endif
#if defined(__ARM_FP_FAST)
#error "nnx_tfm: -ffp-model=fast / -funsafe-math-optimizations (__ARM_FP_FAST) break the fixed operation order; compile without them"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "nnx_tfm: -ffinite-math-only breaks NaN / Inf handling and the sign of zero; compile without it"
#endif
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0
#error "nnx_tfm: needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "nnx_tfm: v1 supports little-endian machines only (DESIGN.md §4.3 7)"
#endif

/* For everything below (our kernels and the inline code of crexp.h / rsilu.h / qsilu.h / rtanh.h compiled here): no reassociation, no reciprocals,
 * no contraction, whatever -f options say (clang; review R2). In a build with the allowed options they change nothing (the same
 * machine code). They do not replace the rules of DESIGN.md §5.4: backend options such as -ffp-contract=fast ignore pragmas
 * (hence also the NNX_KEEP barriers). Not used: #pragma float_control(precise, on), which also makes sqrt() a libm call with
 * errno semantics. Tests only: -DNNX_TEST_NO_FP_PRAGMA leaves out the first two, to show that nnx_selftest() catches the options
 * on its own. */
#if defined(__clang__) && !defined(NNX_TEST_NO_FP_PRAGMA)
#pragma clang fp reassociate(off)
#pragma clang fp reciprocal(off)
#endif
#pragma STDC FP_CONTRACT OFF
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

/* -DNNX_NO_NEON: portable C everywhere, including crexp.h, rsilu.h, qsilu.h and rtanh.h (qsilu.h and rtanh.h use rsilu.h's switches) */
#if defined(NNX_NO_NEON)
#ifndef CREXP_NO_NEON
#define CREXP_NO_NEON
#endif
#ifndef RSILU_NO_NEON
#define RSILU_NO_NEON
#endif
#endif
#include "crexp.h"
#include "rsilu.h"
#include "qsilu.h" /* the qswiglu gate (1.2.0): qsilu_f / qsilu_f4 / qswiglu_ff_gate; needs rsilu.h (same directory) */
/* rtanh.h (1.6.0): the MLP's tanh, rtanh_d / rtanh_d2 (common/rtanh/c; it uses rsilu.h, included above, and its switches). Taken
 * from the include path when a build names its directory (-I.../common/rtanh/c, or a test's patched copy), else from its place in
 * the repository relative to this file (infer/c -> common/rtanh/c), so builds that name only infer/c, infer/exp/c and
 * common/rsilu/c need no new -I. */
#if defined(__has_include)
#if __has_include("rtanh.h")
#include "rtanh.h"
#else
#include "../../common/rtanh/c/rtanh.h"
#endif
#else
#include "../../common/rtanh/c/rtanh.h"
#endif
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NNX_NO_NEON)
#define NNX_NEON 1
#include <arm_neon.h>
#else
#define NNX_NEON 0
#endif
#if NNX_NEON && !(CREXP_NEON && RSILU_NEON)
#error "nnx_tfm: NEON kernels need the NEON paths of crexp.h and rsilu.h (qsilu.h and rtanh.h follow rsilu.h)"
#endif

/* NNX_KEEP(v): empty asm that makes v opaque, so a product before it is never fused with an add / sub after it, whatever
 * -ffp-contract says (the pragmas alone are not enough: rsilu's tests saw clang fuse under -ffp-contract=fast, also inside
 * NEON intrinsics). Used after every product that is not exact in double (DESIGN.md §5.4). */
#if defined(__GNUC__) && defined(__aarch64__)
#define NNX_KEEP(v) __asm__("" : "+w"(v))
#elif defined(__GNUC__) && defined(__x86_64__)
#define NNX_KEEP(v) __asm__("" : "+x"(v))
#elif defined(__GNUC__)
#define NNX_KEEP(v) __asm__("" : "+m"(v))
#else
#error "nnx_tfm: needs GCC-compatible inline asm for the fma barriers"
#endif

/* AddressSanitizer builds: every region of the packed model and of a workspace is followed by a poisoned gap, so that an access
 * running past one array into the next is reported (one malloc block would otherwise hide it). No effect on other builds. */
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define NNX_ASAN 1
#endif
#endif
#if !defined(NNX_ASAN) && defined(__SANITIZE_ADDRESS__)
#define NNX_ASAN 1
#endif
#ifndef NNX_ASAN
#define NNX_ASAN 0
#endif
#if NNX_ASAN
#include <sanitizer/asan_interface.h>
#define NNX_GAP 64
#define NNX_POISON(p, n) ASAN_POISON_MEMORY_REGION((p), (n))
#define NNX_UNPOISON(p, n) ASAN_UNPOISON_MEMORY_REGION((p), (n))
#else
#define NNX_GAP 0
#define NNX_POISON(p, n) ((void)(p), (void)(n))
#define NNX_UNPOISON(p, n) ((void)(p), (void)(n))
#endif

#ifndef NNX_TEST_BREAK
#define NNX_TEST_BREAK 0 /* tests only (DESIGN.md §8 T2): 1..29 = one deliberate deviation from §5.2 (17..28: RMSNorm, 1.5.0;
                            29: the MLP's tanh, 1.6.0) */
#endif

/* ================================================================ trace (DESIGN.md appendix A, §6.3 F1)
 * The kernels contain only NNX_TRACE(kind, l, t, i, v); it needs a variable `ws` (nnx_ws *) in scope. Production builds expand
 * it to nothing (the arguments are not evaluated). This is the only place where NNX_TRACE is tested by the preprocessor
 * (tests/t2_lint.sh). t >= NNX_CT0: candidate number t - NNX_CT0 inside the current chunk (token number 2^20 - 1). */
#define NNX_CT0 (1u << 20)
#ifdef NNX_TRACE
#undef NNX_TRACE /* the build flag -DNNX_TRACE becomes the function-like macro below */
#define NNX_TRACE_ON 1
#define NNX_TRACE(kind, l, t, i, v) nnx__trace_add(ws, (unsigned)(kind), (unsigned)(l), (unsigned)(t), (uint64_t)(i), (double)(v))
#else
#define NNX_TRACE_ON 0
#define NNX_TRACE(kind, l, t, i, v) ((void)0)
#endif
#define NNX_TRACE_KMAX 4096 /* traces kept per call (candidates) */

/* ================================================================ JSON values (nnx_json.c) */
enum { NNX_J_NULL = 0, NNX_J_FALSE, NNX_J_TRUE, NNX_J_NUM, NNX_J_STR, NNX_J_ARR, NNX_J_OBJ };
typedef struct nnx_jv nnx_jv;
typedef struct nnx_jm nnx_jm;
struct nnx_jv {
  uint8_t t;
  uint32_t n; /* STR: bytes (WTF-8: UTF-8 that may hold lone surrogates from \u escapes); ARR: items; OBJ: members */
  union {
    double num;
    const char *s;
    nnx_jv *a;
    nnx_jm *o;
  } u;
};
struct nnx_jm {
  const char *k;
  uint32_t kn;
  nnx_jv v;
};

typedef struct nnx_chunk nnx_chunk;
struct nnx_chunk {
  nnx_chunk *next;
  size_t cap, used;
  /* data follows (16-byte aligned) */
};
typedef struct {
  nnx_chunk *head;
  int oom;
} nnx_arena;
void *nnx_arena_alloc(nnx_arena *a, size_t bytes);
void nnx_arena_free(nnx_arena *a);

/* parse (DESIGN.md §2.5 layer 0): text -> *root (in arena a). Returns NNX_OK, NNX_E_FORMAT or NNX_E_NOMEM (msg filled). */
int nnx_json_parse(nnx_arena *a, const char *text, size_t len, nnx_jv **root, char *msg, size_t msgcap);
/* compact JSON of a value (numbers that round-trip, \u escapes for non-ASCII and control characters); returns bytes needed */
typedef struct {
  char *buf;
  size_t cap, n;
} nnx_sbuf;
void nnx_sb_putc(nnx_sbuf *b, char c);
void nnx_sb_puts(nnx_sbuf *b, const char *s, size_t n);
void nnx_sb_printf(nnx_sbuf *b, const char *fmt, ...);
void nnx_json_write_value(nnx_sbuf *b, const nnx_jv *v);
void nnx_json_write_string(nnx_sbuf *b, const char *s, size_t n);
const nnx_jv *nnx_jget(const nnx_jv *obj, const char *key); /* member of an object (NULL if absent / not an object) */
int nnx_jstr_eq(const nnx_jv *v, const char *s);             /* string value equal to the C string s */

/* ================================================================ schema tables (generated: nnx_schema.h) */
enum { NNX_ST_INT = 1, NNX_ST_NUMBER, NNX_ST_BOOL, NNX_ST_STRING, NNX_ST_ARRAY, NNX_ST_INTPAIR, NNX_ST_OBJECT, NNX_ST_ANY };
enum { NNX_PAT_NONE = 0, NNX_PAT_NAME, NNX_PAT_SHA256, NNX_PAT_FILE, NNX_PAT_BASE64 };
enum { NNX_DEF_NONE = 0, NNX_DEF_BOOL, NNX_DEF_STR, NNX_DEF_NUM, NNX_DEF_OBJ };
enum { NNX_CD_NONE = 0, NNX_CD_HEADDIM, NNX_CD_FFNHIDDEN };
typedef struct nnx_stype nnx_stype;
typedef struct nnx_sfield nnx_sfield;
struct nnx_stype {
  int type, pattern;
  int has_min, has_max;
  double min, max;
  int n_senum;
  const char *const *senum;
  int n_ienum;
  const double *ienum;
  int otherwise; /* error code when a value is not in the enum (and not "unsupported") */
  int n_unsup;
  const char *const *unsup;
  int positive;
  int has_min_items, has_max_items;
  double min_items, max_items;
  const nnx_stype *items;
  int n_fields;
  const nnx_sfield *fields;
  int n_reserved;
  const char *const *reserved;
  int open;
};
struct nnx_sfield {
  const char *key;
  int required;
  const nnx_stype *t;
  int def, def_bool;
  const char *def_str;
  double def_num;
  int computed;
};

/* ================================================================ config (nnx_spec.c) */
typedef struct {
  int32_t nr;  /* ranges */
  int32_t off; /* first range: rng[2 * off], rng[2 * off + 1] */
} nnx_rref;
typedef struct {
  const char *name;
  uint32_t nlen;
  int in, bias;
} nnx_cproj;
typedef struct {
  int proj, width;
  nnx_rref rr;
} nnx_cpart;
typedef struct {
  const char *name;
  uint32_t nlen;
  int np;
  nnx_cpart *parts;
} nnx_ctok;
typedef struct {
  char name[96];
  int nshape;
  int64_t shape[2];
  int64_t numel, offset;
} nnx_ltensor;

struct nnx_config {
  nnx_arena ar; /* owns everything below */
  nnx_jv *root, *canon;
  int kind;
  /* tfm */
  int d, L, H, dh, HD, ffn, h, g, attn_bias, ffn_bias, type_emb;
  double eps;
  int norm_kind, norm_bias; /* NNX_NORM_*; 1: the norm has a bias (1.5.0; layer 3 step 15 of nnx_spec.c) */
  int ctx_dim, cand_dim, has_cand, n_cand, pooled, n_ctx, C;
  int nproj;
  nnx_cproj *proj;
  nnx_ctok *ctx, cand;
  int32_t *rng; /* all cols ranges (a, b pairs) */
  int nrng;
  /* mlp */
  int m_in, m_nh, *m_hid, m_act, m_bias, m_out;
  /* weights as written in the config */
  int has_file;
  const char *file;
  uint32_t file_len;
  const char *b64;
  size_t b64_len;
  double w_bytes;
  char w_sha[65];
  const nnx_jv *w_tensors; /* array */
  /* layout implied by the config (§2.6, §4.1) */
  int nt;
  nnx_ltensor *lt;
  uint64_t bytes, params, cache_bytes;
};
int nnx_identity(const nnx_config *c, nnx_sbuf *b);
void nnx_model_id(const nnx_config *c, const char *bin_sha_hex, char out_hex[65]);
int nnx_tensor_index(const nnx_config *c, const char *name); /* index into c->lt, or -1 */

/* ================================================================ sha256 (nnx_util.c) */
typedef struct {
  uint32_t h[8];
  uint64_t len;
  uint8_t buf[64];
  size_t nbuf;
} nnx_sha256;
void nnx_sha256_init(nnx_sha256 *s);
void nnx_sha256_update(nnx_sha256 *s, const void *data, size_t n);
void nnx_sha256_final(nnx_sha256 *s, uint8_t out[32]);
void nnx_sha256_hex(const void *data, size_t n, char out[65]);
void nnx_hex(const uint8_t *in, size_t n, char *out); /* lower-case, NUL-terminated */
void nnx_set_err(nnx_error *err, int code, const char *path, const char *fmt, ...);

/* ================================================================ packed model (nnx_load.c) */
#define NNX_MODEL_MAGIC 0x314c444d584e4e5full /* "_NNXMDL1" */
#define NNX_WS_MAGIC 0x3153575f584e4e5full    /* "_NNX_WS1" */
#define NNX_CACHE_MAGIC 0x31484341584e4e5full /* "_NNXACH1" */
#define NNX_KB 8  /* candidates per chunk */
#define NNX_RB 32 /* context rows per block */
static inline int nnx_up8(int n) { return (n + 7) & ~7; }

typedef struct {
  int in;
  const double *Wt; /* in x dp: Wt[j * dp + i] = W[i][j] (outputs padded to dp with zeros) */
  const double *b;  /* dp or NULL */
} nnx_pproj;
typedef struct {
  int32_t k, proj, n, first; /* part index, projection, rows, first entry in gtok / grr */
} nnx_group;
typedef struct {
  const double *ln1g, *ln1b, *ln2g, *ln2b; /* d; ln1b, ln2b NULL: RMS bias off (1.5.0) */
  const double *qkvWt, *qkvb;              /* d x oq (q at 0, k at HDp, v at 2 HDp), oq */
  const double *projWt, *projb;            /* HD x dp, dp */
  const double *ff1Wt, *ff1b;              /* d x of1 (a at 0, c at hp when gated), of1 */
  const double *ff2Wt, *ff2b;              /* h x dp, dp */
} nnx_pblk;
typedef struct {
  int nin, nout, os;
  int finite;      /* 1: every weight of the layer is finite (always, for a loaded model: E_NONFINITE): zero inputs may be skipped */
  const float *Wt; /* nin x os floats */
  const double *b; /* os or NULL */
} nnx_pmlp;
#define NNX_MB 4 /* MLP rows per block (nnx_mlp_batch) */
#define NNX_MB_NIN_SMALL 128 /* nnx_mlp_batch: a net whose layers all have at most this many inputs runs each row as nnx__mlp
                                (nnx__mlp_batch, DESIGN.md §5.4 f) */
#define NNX_MB_OS_NARROW 32  /* mlp_lin_blk: a layer with at most this many (padded) outputs goes row by row (DESIGN.md §5.4 f) */

struct nnx_model {
  uint64_t magic;
  void *self;
  size_t bytes;
  int malloced;
  nnx_info info;
  uint64_t id8; /* first 8 bytes of the model id (cache header) */
  int kind;
  /* tfm */
  int d, dp, L, H, dh, HD, HDp, oq, ffn, h, hp, of1, C, has_cand, n_cand, ncp, pooled, n_ctx, nxp, need_pool;
  int ctx_dim, cand_dim, max_in, max_os, max_pin;
  double eps, scale;
  int norm_kind, norm_bias; /* NNX_NORM_*; 1: the norm has a bias (1.5.0) */
  int nproj;
  const nnx_pproj *proj;
  int ngroups;
  const nnx_group *groups;
  const int32_t *gtok;
  const nnx_rref *grr;
  const int32_t *rng;
  const int32_t *ctx_np; /* parts per context token */
  const double *type_ctx, *type_cand; /* C x d, d (or NULL) */
  int cand_np;
  const int32_t *cand_proj;
  const nnx_rref *cand_rr;
  const nnx_pblk *blk;
  const double *lnfg, *lnfb; /* d; lnfb NULL: RMS bias off (1.5.0) */
  const double *WcT, *WpT, *bc; /* d x ncp, d x ncp (pooled), ncp */
  const double *WxT, *bx;       /* d x nxp, nxp */
  /* mlp */
  int ml, m_in, m_out, m_maxo, m_maxi, m_act;
  const nnx_pmlp *mlay;
  /* sizes */
  size_t ws_bytes, cache_bytes;
  nnx_ws *ws0;
};

struct nnx_ws {
  uint64_t magic;
  const nnx_model *m;
  void *self;
  size_t bytes;
  float *tok, *xt, *qb, *ob, *kb, *vb, *hid, *gin, *mp;
  float *gf; /* the float32 gates (rswiglu, qswiglu): a' at [0, h), c' at [hp, hp + h) of one row (2 hp floats); NULL for relu, swiglu */
  double *Y, *xd, *att, *Kt, *Vh, *S, *ub;
  int32_t *idx;
  float *h0, *h1;
  /* trace (used by -DNNX_TRACE builds only; present in all builds so that the layout has no #ifdef) */
  uint64_t tr_main, tr_c[NNX_KB];
  uint64_t *tr_out;
  long tr_n;
  uint64_t *tr_list;
  size_t tr_list_cap;
  long tr_list_n;
};

static inline uint64_t nnx__smix(uint64_t x) {
  uint64_t z = x + 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
static inline void nnx__trace_add(nnx_ws *ws, unsigned kind, unsigned l, unsigned t, uint64_t i, double v) {
  uint64_t *acc, bits;
  unsigned tok;
  if (t >= NNX_CT0) {
    acc = &ws->tr_c[t - NNX_CT0];
    tok = NNX_CT0 - 1;
  } else {
    acc = &ws->tr_main;
    tok = t;
  }
  const uint64_t id = ((uint64_t)kind << 56) | ((uint64_t)l << 48) | ((uint64_t)tok << 28) | i;
  memcpy(&bits, &v, 8);
  if (v != v) bits = 0x7ff8000000000000ull;
  *acc += nnx__smix(id ^ nnx__smix(bits));
  if (ws->tr_list) {
    if ((size_t)ws->tr_list_n < ws->tr_list_cap) {
      ws->tr_list[2 * ws->tr_list_n] = id;
      ws->tr_list[2 * ws->tr_list_n + 1] = bits;
    }
    ws->tr_list_n++;
  }
}

/* nnx_fwd.c */
int nnx__context(const nnx_model *m, nnx_ws *ws, const float *x, uint8_t *cache, float *ctx_out);
void nnx__cand(const nnx_model *m, nnx_ws *ws, const uint8_t *cache, const float *X, size_t K, size_t stride, float *Y);
void nnx__mlp(const nnx_model *m, nnx_ws *ws, const float *x, float *y, const int32_t *rows, size_t n_rows);
void nnx__mlp_batch(const nnx_model *m, nnx_ws *ws, const float *X, size_t K, size_t stride, float *Y, const int32_t *rows, size_t n_rows);
/* 1 if all n floats are finite (the MLP layers' zero-skip condition, DESIGN.md §5.4 c) */
int nnx__all_finite(const float *w, size_t n);
/* tests only (tests/t12_mlp.js): one MLP layer, W (nout x nin, row-major floats, any values incl. NaN / Inf), b (nout floats or
 * NULL), K input rows X (K x nin) -> the double sums Y (K x nout) of the production kernels: mode 0 = the single-row kernel
 * (nnx_mlp), 1 = the block kernel of nnx_mlp_batch with its own path choice, 2 = always its union path, 3 = always its row path
 * (blocks of NNX_MB rows, the last one shorter). Skipping is on exactly when every weight is finite, as for loaded models. */
int nnx__mlp_layer_test(const float *W, const float *b, int nin, int nout, const float *X, size_t K, int mode, double *Y);
/* tests only (tests/t13_attn.js): one attention head through the production code (att_head) on R query rows against n keys, any
 * values incl. NaN / Inf: Q (R x 3 dh floats: q, then the row's own k and v, used when self = 1), K, V (n x dh floats), scale ->
 * dbg (R x (2 n + 4 + dh) doubles: scores[n + 1], p[n + 1], M, z, outputs before rounding; zeros where unused) and out (R x dh
 * floats). mode 1 = the forward passes' choice (row pairs through the dh = 8 two-row kernel in the NEON build), 0 = row by row.
 * scale must be finite and > 0 (else NNX_E_ARG), as in models (1 / sqrt(dh)); M is the spec's only when no score is -0 (no
 * underflow of q.k * scale to -0: NEON's FMAXNM gives +0 where "if s > M then M = s" keeps the first -0). */
int nnx__attn_test(int dh, int n, int R, int self, const float *Q, const float *K, const float *V, double scale, int mode, double *dbg, float *out);
size_t nnx__ws_layout(const nnx_model *m, nnx_ws *ws, uint8_t *base); /* base == NULL: size only */
/* kernel probes (part of nnx_selftest, DESIGN.md §6.3; review R2): the production kernels on the inputs of c/nnx_probe.h
 * (tools/make-probe.js), their double intermediates and float outputs compared bit for bit with js/tfm.js's. Returns the number
 * of mismatching values; *groups (if not NULL): bit g set = probe group g had a mismatch (NNX_PG_* in c/nnx_probe.h). */
int nnx__kprobe(unsigned *groups);
/* tests only (common/tests/t10_gate.js, common/tests/t11_qswiglu.js): the float32 gate kernel of the forward passes (ffn_act) of FFN kind
 * `kind` (NNX_FFN_RSWIGLU or NNX_FFN_QSWIGLU) on n given (a, c) pairs in rows of h */
int nnx__gate_test(int kind, const double *a, const double *c, size_t n, int h, float *ga, float *gc, float *hid);
/* tests only (common/tests/t14_qsilu.js, 1.4.0; tanh 1.6.0): the production MLP activation (mlp_act) of kind act (NNX_ACT_RELU / RSILU /
 * QSILU / TANH; any other value: NNX_E_ARG) on n given double sums in rows of h -> y (doubles, the activation) and z (floats, its float32
 * rounding) */
int nnx__mlp_act_test(int act, const double *x, size_t n, int h, double *y, float *z);
/* the rtanh.h constants this build compiled in (RTANH_C, RTANH_P0..P9, RTANH_Q0..Q10) have the bits of the MLP tanh's definition
 * (common/rtanh/rtanh.json; DESIGN.md §2.7): 1 yes, 0 no. nnx_load.c (models with act tanh) and nnx_selftest() use it. */
int nnx__rtanh_consts_ok(void);
/* tests only (common/tests/t18_rmsnorm.js, 1.5.0): `rows` rows of d floats through the production norm (norm_rows) of kind
 * NNX_NORM_LAYERNORM / NNX_NORM_RMSNORM; b NULL = RMS bias off (NNX_E_ARG for LayerNorm); st: 2 doubles per row (mu or ms, r),
 * yd: rows * d doubles (outputs before rounding), Y: rows * d floats */
int nnx__norm_test(int kind, int rows, int d, const float *X, const double *g, const double *b, double eps, float *Y, double *st,
                   double *yd);
/* the float32 gate kinds (a', c' rounded once from the double ff1 outputs, the gate in float32): rswiglu (1.1.0), qswiglu (1.2.0) */
static inline int nnx_ffn_f32gate(int kind) { return kind == NNX_FFN_RSWIGLU || kind == NNX_FFN_QSWIGLU; }

#endif /* NNX_INTERNAL_H */
