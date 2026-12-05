/* nnx_tfm.h -- nnx-tfm models in C: strict loading (DESIGN.md §2.5, §4.3) and the forward passes of §5.2, bit-identical
 * to js/tfm.js (DESIGN.md §5: float32 storage, double accumulation, fixed operation order, correctly rounded exp (../exp)
 * and the rsilu library's canonical RSiLU and QSiLU (../../common/rsilu): the rswiglu gate is RSiLU's float32 version (since 1.1.0), the
 * qswiglu gate (since 1.2.0; the default FFN) QSiLU's float32 version, the MLP's rsilu activation RSiLU's double version, the
 * MLP's qsilu activation (since 1.4.0) QSiLU's double version; the MLP's tanh activation (since 1.6.0) is the rtanh library's
 * rational tanh RTanh in double (../../common/rtanh), not libm's tanh).
 *
 * Build (see node/build.sh, tests/c/build.sh):
 *   clang -O3 -mcpu=native -ffp-contract=off -fno-fast-math -std=c11 -Ic -Iexp/c -I../common/rsilu/c  c/nnx_*.c ...
 *   -DNNX_NO_NEON  portable C (also turns off the NEON paths of crexp.h, rsilu.h, qsilu.h and rtanh.h); the same results
 *   -DNNX_TRACE    test build: the trace of appendix A (nnx_ws_trace); otherwise the same code and flags
 * The kernels put an empty asm barrier after every product that is not exact in double, so -ffp-contract=on / fast give the
 * same results too (tests/t2_c_vs_js.js builds and compares those variants). Forbidden (DESIGN.md §5.4): -ffast-math,
 * -ffp-model=fast / aggressive, -funsafe-math-optimizations, -fassociative-math, -freciprocal-math, -fapprox-func,
 * -ffinite-math-only, -fno-signed-zeros. The ones with a macro are refused (#error); for the others the sources switch
 * reassociation and reciprocals off by pragmas (clang), and nnx_selftest()'s kernel probes catch a build that still deviates.
 *
 * Objects:
 *   nnx_config  parsed and validated config (small, heap; owns the parsed JSON incl. meta / app)
 *   nnx_model   packed model: immutable, can be shared read-only by threads
 *   nnx_ws      workspace (scratch buffers): one per thread
 * Calls do not allocate memory, start threads or touch global mutable state (except nnx_parse / nnx_load*, which allocate).
 */
#ifndef NNX_TFM_H
#define NNX_TFM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NNX_VERSION_STRING "1.7.0"

/* error codes (DESIGN.md §6.5); JS / Python use the names "E_FORMAT" etc. */
enum {
  NNX_OK = 0,
  NNX_E_FORMAT = 1,      /* not JSON, format wrong, bin length, bad base64, nonzero padding, duplicate keys */
  NNX_E_VERSION = 2,     /* version is not 1 */
  NNX_E_SCHEMA = 3,      /* missing / unknown key, wrong type, bad name, unknown projection, keys that belong together */
  NNX_E_VALUE = 4,       /* out of range, cols, unused projection, limits */
  NNX_E_SHAPE = 5,       /* tensor table differs from the one the config implies */
  NNX_E_CHECKSUM = 6,    /* sha256 of the binary */
  NNX_E_NONFINITE = 7,   /* NaN / Inf in the weights */
  NNX_E_UNSUPPORTED = 8, /* reserved keys / values, other dtype, big-endian, rsilu / qsilu / rtanh constants, failed self-test */
  NNX_E_ARG = 9,         /* call arguments: lengths, K < 1, stride < candDim, rows out of range, cache too small / misaligned */
  NNX_E_STATE = 10,      /* cache / workspace of another model, wrong kind of call (cand on a model without candidates, ...) */
  NNX_E_NOMEM = 11,      /* out of memory */
  NNX_E_IO = 12          /* nnx_load_file: cannot read a file (JS / Python report their own I/O errors) */
};

enum { NNX_KIND_TFM = 1, NNX_KIND_MLP = 2 };
enum { NNX_FFN_RELU = 0, NNX_FFN_SWIGLU = 1, NNX_FFN_RSWIGLU = 2, NNX_FFN_QSWIGLU = 3 }; /* info.ffn_kind; the default is common/spec/schema.json's */
enum { NNX_ACT_RELU = 0, NNX_ACT_RSILU = 1, NNX_ACT_QSILU = 2, NNX_ACT_TANH = 3 }; /* info.mlp_act; qsilu since 1.4.0, tanh since 1.6.0 */
enum { NNX_NORM_LAYERNORM = 0, NNX_NORM_RMSNORM = 1 }; /* info.norm_kind (1.5.0); the order of common/spec/schema.json's norm.kind enum */
#define NNX_PACK_WS 1u       /* nnx_pack: put a workspace into the packed memory (nnx_ws_default) */
#define NNX_PACK_NOVERIFY 2u /* nnx_pack: skip only the sha256 comparison (JS / Node: verify: false); all other checks stay */

typedef struct nnx_config nnx_config;
typedef struct nnx_model nnx_model;
typedef struct nnx_ws nnx_ws;

typedef struct {
  int code;       /* NNX_OK or NNX_E_* */
  char path[160]; /* where in the config (same spelling as JS / Python, e.g. "tokens.ctx[3].parts[0].cols[1]"); "" = top / none */
  char msg[256];
} nnx_error;

typedef struct {
  int kind;                                  /* NNX_KIND_TFM / NNX_KIND_MLP */
  /* transformer */
  int d, layers, heads, head_dim, ffn_kind, ffn_hidden, ffn_bias, attn_bias, type_embedding;
  int ctx_tokens, ctx_dim, cand_dim, n_cand, n_ctx, has_cand, pooled;
  double eps;
  /* MLP */
  int mlp_in, mlp_out, mlp_layers, mlp_act, mlp_bias; /* mlp_layers = linear layers = hidden layers + 1 */
  /* both */
  size_t params, bytes;                      /* parameters, size of the .bin */
  size_t cache_bytes;                        /* nnx_cache_size (0 without candidates) */
  size_t ws_bytes;                           /* nnx_ws_size */
  size_t packed_bytes;                       /* size of the packed model (incl. a workspace if NNX_PACK_WS) */
  char sha256[65], model_id[65];             /* lower-case hex; model_id: DESIGN.md §4.4 */
  /* transformer, 1.5.0 (appended: every member above keeps its offset) */
  int norm_kind;                             /* NNX_NORM_* */
  int norm_bias;                             /* 1: the norm has a bias (layernorm: always) */
} nnx_info;

/* ---------------------------------------------------------------- loading
 * nnx_parse: JSON text (UTF-8, no BOM, <= 512 MiB) -> validated config (layers 0..3 of §2.5, defaults filled in).
 * nnx_pack: §4.3 checks (tensor table, binary length, sha256, padding, finiteness, rsilu / qsilu / rtanh constants) and packing into mem
 *   (16-byte aligned, nnx_packed_size bytes). bin = the .bin bytes for weights.file; NULL / 0 for weights.base64.
 *   The packed model does not point into cfg or bin: both can be freed afterwards.
 * nnx_load = nnx_parse + malloc + nnx_pack(NNX_PACK_WS); nnx_load_file reads the JSON and weights.file next to it.
 * Return value: NNX_OK or an error code (also in *err when err != NULL). */
int nnx_parse(const char *json, size_t len, nnx_config **out, nnx_error *err);
void nnx_config_free(nnx_config *cfg);
int nnx_packed_size(const nnx_config *cfg, unsigned flags, size_t *bytes);
int nnx_pack(const nnx_config *cfg, const void *bin, size_t bin_len, unsigned flags, void *mem, size_t mem_len, nnx_model **out,
             nnx_error *err);
int nnx_load(const char *json, size_t json_len, const void *bin, size_t bin_len, nnx_model **out, nnx_error *err);
int nnx_load_file(const char *json_path, nnx_model **out, nnx_error *err);
void nnx_model_free(nnx_model *m); /* only for models from nnx_load / nnx_load_file */
const nnx_info *nnx_model_info(const nnx_model *m);
/* the packed model at mem (e.g. a handle kept by the Node addon), or NULL if mem does not hold one packed at this address
 * with this length (magic, self pointer and length are checked) */
nnx_model *nnx_model_at(void *mem, size_t len);

/* ---------------------------------------------------------------- workspaces */
size_t nnx_ws_size(const nnx_model *m);
nnx_ws *nnx_ws_init(const nnx_model *m, void *mem, size_t len); /* mem 16-byte aligned, len >= nnx_ws_size; NULL on error */
nnx_ws *nnx_ws_default(const nnx_model *m);                     /* the one packed with NNX_PACK_WS (single thread), or NULL */

/* ---------------------------------------------------------------- running (ws == NULL: the default workspace)
 * nnx_context: x has x_len >= ctx_dim floats (more are not read). Models with candidates: cache = nnx_cache_size bytes,
 *   8-byte aligned (header, u, K / V of every layer); it is marked invalid first and valid only when everything succeeded.
 *   ctx_out: n_ctx floats (the context head), may be NULL. Models without candidates: cache may be NULL.
 * nnx_cand: K candidate rows X[k * stride .. + cand_dim) -> Y[k * n_cand ..]; bit-identical to K calls with K = 1.
 * nnx_mlp: y[0 .. n_out) (rows == NULL) or only y[rows[k]] (other entries are not written; n_rows == 0: none).
 * x may overlap y (every layer is computed before y is written); rows must not overlap y.
 * nnx_mlp_batch: K input rows X[k * stride .. + mlp_in) (stride >= mlp_in) -> Y[k * mlp_out .. + mlp_out) (rows == NULL) or only
 *   Y[k * mlp_out + rows[r]]; every row bit-identical to nnx_mlp on it. Rows are computed in blocks of 4; when the rows' nonzero
 *   inputs overlap enough, each weight is read once per block. X [X, X + (K - 1) * stride + mlp_in) must not overlap Y
 *   [Y, Y + K * mlp_out) (a block's outputs are written before the next block's inputs are read): NNX_E_ARG, as for sizes that
 *   overflow; rows must not overlap Y. Trace builds: one trace per row (nnx_ws_trace), each equal to that of nnx_mlp on the row.
 * nnx_mlp, nnx_mlp_batch: rows are range-checked first and read again for every store, so no other thread may change them during
 *   the call (a changed value would be stored unchecked; the Node addon passes its own copy). Inputs changed during a call change
 *   only the results. */
size_t nnx_cache_size(const nnx_model *m);
int nnx_context(const nnx_model *m, nnx_ws *ws, const float *x, size_t x_len, void *cache, size_t cache_len, float *ctx_out);
int nnx_cand(const nnx_model *m, nnx_ws *ws, const void *cache, size_t cache_len, const float *X, size_t K, size_t stride,
             float *Y);
int nnx_mlp(const nnx_model *m, nnx_ws *ws, const float *x, size_t x_len, float *y, const int32_t *rows, size_t n_rows);
int nnx_mlp_batch(const nnx_model *m, nnx_ws *ws, const float *X, size_t K, size_t stride, float *Y, const int32_t *rows,
                  size_t n_rows);

/* ---------------------------------------------------------------- misc */
int nnx_selftest(void);           /* 0 = this build computes the spec's bits: crexp, rsilu / qsilu / rtanh constants, sqrt, no FTZ / DAZ,
                                     the kernel probes (double intermediates of the kernels, bit for bit, c/nnx_probe.h), the
                                     golden models of common/spec/golden (outputs by sha256); else the number of failures */
const char *nnx_strerror(int code); /* "E_FORMAT", ... ("OK" for 0) */
const char *nnx_version(void);      /* "1.7.0" */
int nnx_build_flags(void);          /* bit 0: NEON kernels, bit 1: trace build, bits 8..15: NNX_TEST_BREAK */

/* tests: canonical config as compact JSON (schema key order, defaults filled in, numbers that round-trip, non-ASCII as \u
 * escapes). Writes at most len bytes incl. the terminating NUL; returns the length needed (without the NUL). */
size_t nnx_config_canonical(const nnx_config *cfg, char *buf, size_t len);
/* tests: identity text of §4.4 (same conventions as nnx_config_canonical) */
size_t nnx_config_identity(const nnx_config *cfg, char *buf, size_t len);
/* tests: read the cache. what = NNX_CACHE_U (n_cand doubles), NNX_CACHE_K / NNX_CACHE_V (layer: ctx_tokens * heads * head_dim
 * floats, token-major), NNX_CACHE_HDR (4 uint64: magic, model id prefix, len, cap). Returns NNX_OK or an error code. */
enum { NNX_CACHE_HDR = 0, NNX_CACHE_U = 1, NNX_CACHE_K = 2, NNX_CACHE_V = 3 };
int nnx_cache_read(const nnx_model *m, const void *cache, size_t cache_len, int what, int layer, void *out, size_t out_len);
/* tests, -DNNX_TRACE builds only (others return -1): the traces of the last call on ws (appendix A): one for a context or an
 * MLP forward, one per candidate for nnx_cand, one per row for nnx_mlp_batch. Returns how many there were (copies min(n, that)).
 * nnx_ws_trace_list: also record every item (id, bits) in computation order into buf (2 * cap uint64, NULL = off);
 * nnx_ws_trace_list_len: items of the last call (may exceed cap: only the first cap are stored). */
long nnx_ws_trace(const nnx_ws *ws, uint64_t *out, size_t n);
int nnx_ws_trace_list(nnx_ws *ws, uint64_t *buf, size_t cap);
long nnx_ws_trace_list_len(const nnx_ws *ws);

#ifdef __cplusplus
}
#endif
#endif /* NNX_TFM_H */
