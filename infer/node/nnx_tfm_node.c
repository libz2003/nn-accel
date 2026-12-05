/* nnx_tfm_node.c -- Node-API addon over the nnx-tfm C library (DESIGN.md §6.4). Thin: the model (packed, with its workspace)
 * lives in a JS ArrayBuffer returned by pack(); its lifetime is the GC's (no finalizer: Node-API finalizers do not run inside a
 * long synchronous loop). The handle is checked by magic, self pointer and length (nnx_model_at). Context-aware
 * (NAPI_MODULE_INIT), no global mutable state: loadable in worker threads.
 *   pack(json: string | Uint8Array, bin: Uint8Array | ArrayBuffer | null, flags) -> ArrayBuffer   (flags: 2 = NNX_PACK_NOVERIFY)
 *   context(h, x: Float32Array, cache: Float64Array | null, out: Float32Array | null)
 *   cand(h, cache: Float64Array, X: Float32Array, K, stride, offset, Y: Float32Array)
 *   mlp(h, x: Float32Array, y: Float32Array, rows: Int32Array | null)   (rows given, even empty: only those rows are written)
 *   mlpBatch(h, X: Float32Array, K, stride, offset, Y: Float32Array, rows: Int32Array | null)   (K rows; Y: K * nOut, must not
 *     overlap X)
 *   cacheSize(h) -> bytes; info(h) -> object; cacheRead(h, cache, what, layer) -> Float64Array / Float32Array (tests)
 *   selftest() -> nnx_selftest(); version(); buildFlags()
 *   trace builds (-DNNX_TRACE): trace(h) -> BigUint64Array (the traces of the last call; other builds: E_STATE)
 * These low-level calls are memory-safe for any arguments (review R3): lengths are checked without overflow, and arrays the call
 * writes (cache, out, Y, y) must not overlap the model's memory, rows must not overlap y or the model, Y must not overlap the
 * cache (E_ARG). rows are copied before they are checked (they may live in a SharedArrayBuffer that another thread writes).
 * The handle itself is outside that guarantee (audit 2026-12-03, row 3; documented, the code is unchanged): it is writable memory
 * that holds native pointers, and the check by magic, self pointer and length refuses a copy but not a handle changed in place, so
 * writing into it from JS corrupts the model and can make these calls read and write anywhere in the process. Code in the same
 * process is trusted (DESIGN.md §6.4, the trust boundary); node/index.js keeps the handle private.
 * Errors: thrown Error with .code = "E_ARG" etc. (DESIGN.md §6.5) and .path. */
#define NAPI_VERSION 8
#include <node_api.h>
#include <stdio.h>
#include <stdlib.h>

#include "nnx_internal.h"

#define CALL(env, x)                                                                   \
  do {                                                                                 \
    if ((x) != napi_ok) {                                                              \
      bool pend_ = false;                                                              \
      napi_is_exception_pending((env), &pend_);                                        \
      if (!pend_) napi_throw_error((env), "E_ARG", "nnx-tfm addon: Node-API call failed"); \
      return NULL;                                                                     \
    }                                                                                  \
  } while (0)

static napi_value throw_code(napi_env env, int code, const char *path, const char *msg) {
  napi_value c, m, e, p;
  if (napi_create_string_utf8(env, nnx_strerror(code), NAPI_AUTO_LENGTH, &c) != napi_ok) return NULL;
  if (napi_create_string_utf8(env, msg ? msg : "", NAPI_AUTO_LENGTH, &m) != napi_ok) return NULL;
  if (napi_create_error(env, c, m, &e) != napi_ok) return NULL;
  if (napi_create_string_utf8(env, path ? path : "", NAPI_AUTO_LENGTH, &p) == napi_ok) napi_set_named_property(env, e, "path", p);
  napi_throw(env, e);
  return NULL;
}

static int get_ta(napi_env env, napi_value v, napi_typedarray_type want, void **data, size_t *len) {
  bool is = false;
  if (napi_is_typedarray(env, v, &is) != napi_ok || !is) return 0;
  napi_typedarray_type t;
  napi_value ab;
  size_t off;
  if (napi_get_typedarray_info(env, v, &t, len, data, &ab, &off) != napi_ok) return 0;
  return t == want;
}
/* do [a, a + an) and [b, b + bn) share a byte? (an empty array overlaps nothing; data may be NULL then) */
static int overlap(const void *a, size_t an, const void *b, size_t bn) {
  const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
  return an > 0 && bn > 0 && x < y + bn && y < x + an;
}
static int is_nullish(napi_env env, napi_value v) {
  napi_valuetype t;
  return napi_typeof(env, v, &t) == napi_ok && (t == napi_null || t == napi_undefined);
}
static int get_size(napi_env env, napi_value v, size_t *out) {
  double d;
  if (napi_get_value_double(env, v, &d) != napi_ok || !(d >= 0 && d <= 9007199254740991.0) || d != floor(d)) return 0;
  *out = (size_t)d;
  return 1;
}
/* bytes of a Uint8Array / Buffer / ArrayBuffer */
static int get_bytes(napi_env env, napi_value v, const void **data, size_t *len) {
  bool is = false;
  if (napi_is_arraybuffer(env, v, &is) == napi_ok && is) {
    void *d;
    if (napi_get_arraybuffer_info(env, v, &d, len) != napi_ok) return 0;
    *data = d;
    return 1;
  }
  void *d;
  if (get_ta(env, v, napi_uint8_array, &d, len)) {
    *data = d;
    return 1;
  }
  return 0;
}
/* rows are copied into memory only this call can see before C checks and uses them: the caller's Int32Array may be backed by a
 * SharedArrayBuffer that another thread changes while C runs (a value checked by nnx_mlp would be read again by the store).
 * Up to ROWS_STACK values on the stack, more with malloc (*heap = 1: the caller frees *out). */
#define ROWS_STACK 256
static int rows_copy(const int32_t *rows, size_t nr, int32_t *stack, int32_t **out, int *heap) {
  *heap = 0;
  *out = stack;
  if (nr > ROWS_STACK) {
    if (nr > SIZE_MAX / 4 || !(*out = (int32_t *)malloc(nr * 4))) return 0;
    *heap = 1;
  }
  memcpy(*out, rows, nr * 4);
  return 1;
}
/* the model packed in handle h (and the handle's memory [*mem, *mem + *mlen), which the arrays a call writes must not overlap) */
static nnx_model *model_of(napi_env env, napi_value h, const void **mem, size_t *mlen) {
  bool is = false;
  if (napi_is_arraybuffer(env, h, &is) != napi_ok || !is) return NULL;
  void *p = NULL;
  size_t len = 0;
  if (napi_get_arraybuffer_info(env, h, &p, &len) != napi_ok || !p) return NULL;
  const size_t off = (16 - ((uintptr_t)p & 15)) & 15;
  if (len < off) return NULL;
  *mem = p;
  *mlen = len;
  return nnx_model_at((uint8_t *)p + off, len - off);
}

static napi_value Pack(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value a[3];
  CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  if (argc < 1) return throw_code(env, NNX_E_ARG, "", "pack(json, bin, flags)");
  char *json = NULL;
  const void *jbytes = NULL;
  size_t jlen = 0;
  napi_valuetype t;
  CALL(env, napi_typeof(env, a[0], &t));
  if (t == napi_string) {
    CALL(env, napi_get_value_string_utf8(env, a[0], NULL, 0, &jlen));
    json = (char *)malloc(jlen + 1);
    if (!json) return throw_code(env, NNX_E_NOMEM, "", "out of memory");
    CALL(env, napi_get_value_string_utf8(env, a[0], json, jlen + 1, &jlen));
    jbytes = json;
  } else if (!get_bytes(env, a[0], &jbytes, &jlen)) {
    return throw_code(env, NNX_E_ARG, "config", "config must be JSON text or UTF-8 bytes");
  }
  const void *bin = NULL;
  size_t blen = 0;
  if (argc >= 2 && !is_nullish(env, a[1]) && !get_bytes(env, a[1], &bin, &blen)) {
    free(json);
    return throw_code(env, NNX_E_ARG, "weights", "weights must be an ArrayBuffer or Uint8Array");
  }
  if (argc >= 2 && !is_nullish(env, a[1]) && !bin) bin = ""; /* empty but given */
  uint32_t flags = 0;
  if (argc >= 3 && !is_nullish(env, a[2])) napi_get_value_uint32(env, a[2], &flags);
  nnx_config *cfg = NULL;
  nnx_error err;
  memset(&err, 0, sizeof err);
  int rc = nnx_parse((const char *)jbytes, jlen, &cfg, &err);
  free(json);
  if (rc) return throw_code(env, rc, err.path, err.msg);
  size_t need = 0;
  rc = nnx_packed_size(cfg, NNX_PACK_WS | (flags & NNX_PACK_NOVERIFY), &need);
  if (rc) {
    nnx_config_free(cfg);
    return throw_code(env, rc, "", "out of memory");
  }
  void *data = NULL;
  napi_value ab;
  if (napi_create_arraybuffer(env, need + 16, &data, &ab) != napi_ok) {
    nnx_config_free(cfg);
    bool pend = false;
    napi_is_exception_pending(env, &pend);
    if (pend) return NULL;
    return throw_code(env, NNX_E_NOMEM, "", "cannot allocate the model memory");
  }
  const size_t off = (16 - ((uintptr_t)data & 15)) & 15;
  nnx_model *m = NULL;
  rc = nnx_pack(cfg, bin, blen, NNX_PACK_WS | (flags & NNX_PACK_NOVERIFY), (uint8_t *)data + off, need + 16 - off, &m, &err);
  nnx_config_free(cfg);
  if (rc) return throw_code(env, rc, err.path, err.msg);
  return ab;
}

#define MODEL(env, v)                                                         \
  const void *mmem = NULL;                                                    \
  size_t mlen = 0;                                                            \
  nnx_model *m = model_of((env), (v), &mmem, &mlen);                          \
  if (!m) return throw_code((env), NNX_E_ARG, "", "not an nnx-tfm model handle")

static napi_value Context(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value a[4];
  CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  if (argc < 4) return throw_code(env, NNX_E_ARG, "", "context(h, x, cache, out)");
  MODEL(env, a[0]);
  const nnx_info *I = nnx_model_info(m);
  if (I->kind != NNX_KIND_TFM) return throw_code(env, NNX_E_STATE, "", "context is for transformer models");
  float *x;
  size_t xl;
  if (!get_ta(env, a[1], napi_float32_array, (void **)&x, &xl)) return throw_code(env, NNX_E_ARG, "x", "x must be a Float32Array");
  if (xl < (size_t)I->ctx_dim) return throw_code(env, NNX_E_ARG, "x", "x is shorter than the context input");
  double *cache = NULL;
  size_t cl = 0;
  if (I->has_cand) {
    if (!get_ta(env, a[2], napi_float64_array, (void **)&cache, &cl) || cl * 8 < I->cache_bytes)
      return throw_code(env, NNX_E_ARG, "cache", "cache must be a Float64Array of cacheSize / 8 values");
  }
  float *out = NULL;
  size_t ol = 0;
  if (!is_nullish(env, a[3])) {
    if (!get_ta(env, a[3], napi_float32_array, (void **)&out, &ol) || ol < (size_t)I->n_ctx) return throw_code(env, NNX_E_ARG, "out", "out must be a Float32Array with nCtx values");
  }
  if (overlap(cache, cl * 8, mmem, mlen)) return throw_code(env, NNX_E_ARG, "cache", "cache overlaps the model's memory");
  if (overlap(out, ol * 4, mmem, mlen)) return throw_code(env, NNX_E_ARG, "out", "out overlaps the model's memory");
  const int rc = nnx_context(m, NULL, x, xl, cache, cl * 8, I->n_ctx ? out : NULL);
  if (rc) return throw_code(env, rc, "", "context failed");
  return NULL;
}

static napi_value Cand(napi_env env, napi_callback_info info) {
  size_t argc = 7;
  napi_value a[7];
  CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  if (argc < 7) return throw_code(env, NNX_E_ARG, "", "cand(h, cache, X, K, stride, offset, Y)");
  MODEL(env, a[0]);
  const nnx_info *I = nnx_model_info(m);
  if (I->kind != NNX_KIND_TFM || !I->has_cand) return throw_code(env, NNX_E_STATE, "", "this model has no candidate head");
  double *cache;
  size_t cl;
  if (!get_ta(env, a[1], napi_float64_array, (void **)&cache, &cl)) return throw_code(env, NNX_E_STATE, "ctx", "not a context of this model");
  float *X, *Y;
  size_t xl, yl, K, stride, off, ny, nx;
  if (!get_ta(env, a[2], napi_float32_array, (void **)&X, &xl)) return throw_code(env, NNX_E_ARG, "X", "X must be a Float32Array");
  if (!get_size(env, a[3], &K) || K < 1) return throw_code(env, NNX_E_ARG, "K", "K must be an integer >= 1");
  if (!get_size(env, a[4], &stride) || stride < (size_t)I->cand_dim) return throw_code(env, NNX_E_ARG, "stride", "stride must be an integer >= candDim");
  /* off + (K - 1) * stride + candDim <= xl and K * nCand <= yl, computed without wrapping around (review R3) */
  if (!get_size(env, a[5], &off) || __builtin_mul_overflow(K - 1, stride, &nx) || __builtin_add_overflow(nx, off, &nx) ||
      __builtin_add_overflow(nx, (size_t)I->cand_dim, &nx) || nx > xl)
    return throw_code(env, NNX_E_ARG, "X", "X is too short for K rows");
  if (!get_ta(env, a[6], napi_float32_array, (void **)&Y, &yl) || __builtin_mul_overflow(K, (size_t)I->n_cand, &ny) || ny > yl)
    return throw_code(env, NNX_E_ARG, "out", "out must be a Float32Array with K * nCand values");
  if (overlap(Y, yl * 4, mmem, mlen)) return throw_code(env, NNX_E_ARG, "out", "out overlaps the model's memory");
  if (overlap(Y, yl * 4, cache, cl * 8)) return throw_code(env, NNX_E_ARG, "out", "out overlaps the context's cache");
  const int rc = nnx_cand(m, NULL, cache, cl * 8, X + off, K, stride, Y);
  if (rc == NNX_E_STATE) return throw_code(env, rc, "ctx", "not a valid context of this model");
  if (rc) return throw_code(env, rc, "", "cand failed");
  return NULL;
}

static napi_value Mlp(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value a[4];
  CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  if (argc < 4) return throw_code(env, NNX_E_ARG, "", "mlp(h, x, y, rows)");
  MODEL(env, a[0]);
  const nnx_info *I = nnx_model_info(m);
  if (I->kind != NNX_KIND_MLP) return throw_code(env, NNX_E_STATE, "", "forward is for MLP models");
  float *x, *y;
  size_t xl, yl;
  if (!get_ta(env, a[1], napi_float32_array, (void **)&x, &xl)) return throw_code(env, NNX_E_ARG, "x", "x must be a Float32Array");
  if (xl < (size_t)I->mlp_in) return throw_code(env, NNX_E_ARG, "x", "x is shorter than the model input");
  if (!get_ta(env, a[2], napi_float32_array, (void **)&y, &yl) || yl < (size_t)I->mlp_out) return throw_code(env, NNX_E_ARG, "out", "out must be a Float32Array with nOut values");
  /* rows given (even empty: no row is written) vs not given (all rows). A zero-length Int32Array may have no data pointer, and
   * nnx_mlp reads rows == NULL as "all rows": pass a non-NULL pointer then (review R1) */
  static const int32_t no_rows = 0;
  int32_t *rows = NULL;
  size_t nr = 0;
  const int32_t *rp = NULL; /* what nnx_mlp gets */
  if (!is_nullish(env, a[3])) {
    if (!get_ta(env, a[3], napi_int32_array, (void **)&rows, &nr)) return throw_code(env, NNX_E_ARG, "rows", "rows must be an Int32Array");
    rp = nr > 0 && rows ? rows : &no_rows;
  }
  if (overlap(y, yl * 4, mmem, mlen)) return throw_code(env, NNX_E_ARG, "out", "out overlaps the model's memory");
  if (overlap(rows, nr * 4, y, yl * 4) || overlap(rows, nr * 4, mmem, mlen)) return throw_code(env, NNX_E_ARG, "rows", "rows overlaps out or the model's memory");
  int32_t rstack[ROWS_STACK], *rcopy = NULL;
  int rheap = 0;
  if (rp && nr > 0) {
    if (!rows_copy(rows, nr, rstack, &rcopy, &rheap)) return throw_code(env, NNX_E_NOMEM, "rows", "out of memory");
    rp = rcopy;
  }
  const int rc = nnx_mlp(m, NULL, x, xl, y, rp, nr);
  if (rheap) free(rcopy);
  if (rc == NNX_E_ARG) return throw_code(env, rc, "rows", "row out of range");
  if (rc) return throw_code(env, rc, "", "mlp failed");
  return NULL;
}

static napi_value MlpBatch(napi_env env, napi_callback_info info) {
  size_t argc = 7;
  napi_value a[7];
  CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  if (argc < 7) return throw_code(env, NNX_E_ARG, "", "mlpBatch(h, X, K, stride, offset, Y, rows)");
  MODEL(env, a[0]);
  const nnx_info *I = nnx_model_info(m);
  if (I->kind != NNX_KIND_MLP) return throw_code(env, NNX_E_STATE, "", "forwardBatch is for MLP models");
  float *X, *Y;
  size_t xl, yl, K, stride, off, nx, ny;
  if (!get_ta(env, a[1], napi_float32_array, (void **)&X, &xl)) return throw_code(env, NNX_E_ARG, "X", "X must be a Float32Array");
  if (!get_size(env, a[2], &K) || K < 1) return throw_code(env, NNX_E_ARG, "K", "K must be an integer >= 1");
  if (!get_size(env, a[3], &stride) || stride < (size_t)I->mlp_in) return throw_code(env, NNX_E_ARG, "stride", "stride must be an integer >= the model's inputs");
  /* off + (K - 1) * stride + mlp_in <= xl and K * mlp_out <= yl, without wrapping around */
  if (!get_size(env, a[4], &off) || __builtin_mul_overflow(K - 1, stride, &nx) || __builtin_add_overflow(nx, off, &nx) ||
      __builtin_add_overflow(nx, (size_t)I->mlp_in, &nx) || nx > xl)
    return throw_code(env, NNX_E_ARG, "X", "X is too short for K rows");
  if (!get_ta(env, a[5], napi_float32_array, (void **)&Y, &yl) || __builtin_mul_overflow(K, (size_t)I->mlp_out, &ny) || ny > yl)
    return throw_code(env, NNX_E_ARG, "out", "out must be a Float32Array with K * nOut values");
  static const int32_t no_rows = 0;
  int32_t *rows = NULL;
  size_t nr = 0;
  const int32_t *rp = NULL; /* rows given (even empty: no row is written) vs not given (all rows), as mlp() */
  if (!is_nullish(env, a[6])) {
    if (!get_ta(env, a[6], napi_int32_array, (void **)&rows, &nr)) return throw_code(env, NNX_E_ARG, "rows", "rows must be an Int32Array");
    rp = nr > 0 && rows ? rows : &no_rows;
  }
  if (overlap(Y, yl * 4, mmem, mlen)) return throw_code(env, NNX_E_ARG, "out", "out overlaps the model's memory");
  if (overlap(Y, yl * 4, X, xl * 4)) return throw_code(env, NNX_E_ARG, "out", "out overlaps X");
  if (overlap(rows, nr * 4, Y, yl * 4) || overlap(rows, nr * 4, mmem, mlen)) return throw_code(env, NNX_E_ARG, "rows", "rows overlaps out or the model's memory");
  int32_t rstack[ROWS_STACK], *rcopy = NULL;
  int rheap = 0;
  if (rp && nr > 0) {
    if (!rows_copy(rows, nr, rstack, &rcopy, &rheap)) return throw_code(env, NNX_E_NOMEM, "rows", "out of memory");
    rp = rcopy;
  }
  const int rc = nnx_mlp_batch(m, NULL, X + off, K, stride, Y, rp, nr);
  if (rheap) free(rcopy);
  if (rc == NNX_E_ARG) return throw_code(env, rc, "rows", "row out of range");
  if (rc) return throw_code(env, rc, "", "mlpBatch failed");
  return NULL;
}

static napi_value CacheSize(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value a[1], r;
  CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  if (argc < 1) return throw_code(env, NNX_E_ARG, "", "cacheSize(h)");
  MODEL(env, a[0]);
  CALL(env, napi_create_double(env, (double)nnx_cache_size(m), &r));
  return r;
}

static void set_num(napi_env env, napi_value o, const char *k, double v) {
  napi_value x;
  if (napi_create_double(env, v, &x) == napi_ok) napi_set_named_property(env, o, k, x);
}
static void set_str(napi_env env, napi_value o, const char *k, const char *v) {
  napi_value x;
  if (napi_create_string_utf8(env, v, NAPI_AUTO_LENGTH, &x) == napi_ok) napi_set_named_property(env, o, k, x);
}
static void set_bool(napi_env env, napi_value o, const char *k, int v) {
  napi_value x;
  if (napi_get_boolean(env, v != 0, &x) == napi_ok) napi_set_named_property(env, o, k, x);
}
static napi_value Info(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value a[1], o;
  CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  if (argc < 1) return throw_code(env, NNX_E_ARG, "", "info(h)");
  MODEL(env, a[0]);
  const nnx_info *I = nnx_model_info(m);
  CALL(env, napi_create_object(env, &o));
  static const char *const FFN[] = {"relu", "swiglu", "rswiglu", "qswiglu"}; /* NNX_FFN_* */
  if (I->kind == NNX_KIND_TFM) {
    set_str(env, o, "kind", "tfm");
    set_num(env, o, "d", I->d); set_num(env, o, "layers", I->layers); set_num(env, o, "heads", I->heads); set_num(env, o, "headDim", I->head_dim);
    set_str(env, o, "ffnKind", FFN[I->ffn_kind]); set_num(env, o, "ffnHidden", I->ffn_hidden); set_bool(env, o, "ffnBias", I->ffn_bias);
    set_bool(env, o, "typeEmbedding", I->type_embedding); set_num(env, o, "eps", I->eps); set_num(env, o, "ctxTokens", I->ctx_tokens);
    set_num(env, o, "ctxDim", I->ctx_dim); set_num(env, o, "candDim", I->cand_dim); set_num(env, o, "nCand", I->n_cand); set_bool(env, o, "pooled", I->pooled);
    set_num(env, o, "nCtx", I->n_ctx); set_bool(env, o, "hasCand", I->has_cand);
    set_str(env, o, "normKind", I->norm_kind == NNX_NORM_RMSNORM ? "rmsnorm" : "layernorm"); set_bool(env, o, "normBias", I->norm_bias); /* 1.5.0 */
  } else {
    set_str(env, o, "kind", "mlp");
    set_num(env, o, "inputs", I->mlp_in); set_num(env, o, "nOut", I->mlp_out); set_num(env, o, "linearLayers", I->mlp_layers);
    /* every NNX_ACT_* by name (1.6.0: tanh); an unknown code is an error, never reported as another act */
    const char *act = I->mlp_act == NNX_ACT_RELU ? "relu" : I->mlp_act == NNX_ACT_RSILU ? "rsilu" : I->mlp_act == NNX_ACT_QSILU ? "qsilu"
                    : I->mlp_act == NNX_ACT_TANH ? "tanh" : NULL;
    if (!act) return throw_code(env, NNX_E_STATE, "", "unknown MLP activation code in the model info");
    set_str(env, o, "act", act); set_bool(env, o, "bias", I->mlp_bias);
  }
  set_num(env, o, "cacheBytes", (double)I->cache_bytes);
  set_num(env, o, "params", (double)I->params);
  set_num(env, o, "bytes", (double)I->bytes);
  set_num(env, o, "wsBytes", (double)I->ws_bytes);
  set_num(env, o, "packedBytes", (double)I->packed_bytes);
  set_str(env, o, "sha256", I->sha256);
  set_str(env, o, "modelId", I->model_id);
  return o;
}

static napi_value CacheRead(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value a[4];
  CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  if (argc < 4) return throw_code(env, NNX_E_ARG, "", "cacheRead(h, cache, what, layer)");
  MODEL(env, a[0]);
  const nnx_info *I = nnx_model_info(m);
  double *cache;
  size_t cl;
  int32_t what = 0, layer = 0;
  if (!get_ta(env, a[1], napi_float64_array, (void **)&cache, &cl)) return throw_code(env, NNX_E_ARG, "cache", "cache must be a Float64Array");
  napi_get_value_int32(env, a[2], &what);
  napi_get_value_int32(env, a[3], &layer);
  const size_t n = what == NNX_CACHE_U ? (size_t)I->n_cand * 8 : what == NNX_CACHE_HDR ? 32 : (size_t)I->ctx_tokens * I->heads * I->head_dim * 4;
  void *data = NULL;
  napi_value ab, ta;
  CALL(env, napi_create_arraybuffer(env, n ? n : 8, &data, &ab));
  const int rc = nnx_cache_read(m, cache, cl * 8, what, layer, data, n);
  if (rc) return throw_code(env, rc, "", "cacheRead failed");
  if (what == NNX_CACHE_U) CALL(env, napi_create_typedarray(env, napi_float64_array, n / 8, ab, 0, &ta));
  else if (what == NNX_CACHE_HDR) CALL(env, napi_create_typedarray(env, napi_bigint64_array, 4, ab, 0, &ta));
  else CALL(env, napi_create_typedarray(env, napi_float32_array, n / 4, ab, 0, &ta));
  return ta;
}

static napi_value Selftest(napi_env env, napi_callback_info info) {
  napi_value r;
  CALL(env, napi_create_int32(env, nnx_selftest(), &r));
  return r;
}
static napi_value Version(napi_env env, napi_callback_info info) {
  napi_value r;
  CALL(env, napi_create_string_utf8(env, nnx_version(), NAPI_AUTO_LENGTH, &r));
  return r;
}
static napi_value BuildFlags(napi_env env, napi_callback_info info) {
  napi_value r;
  CALL(env, napi_create_int32(env, nnx_build_flags(), &r));
  return r;
}

/* trace builds: the traces of the last call of the model's default workspace */
static napi_value Trace(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value a[1], ab, ta;
  CALL(env, napi_get_cb_info(env, info, &argc, a, NULL, NULL));
  if (argc < 1) return throw_code(env, NNX_E_ARG, "", "trace(h)");
  MODEL(env, a[0]);
  nnx_ws *ws = nnx_ws_default(m);
  const long n = nnx_ws_trace(ws, NULL, 0);
  if (n < 0) return throw_code(env, NNX_E_STATE, "", "not a trace build (-DNNX_TRACE)");
  const size_t k = (size_t)(n > NNX_TRACE_KMAX ? NNX_TRACE_KMAX : n);
  void *data = NULL;
  CALL(env, napi_create_arraybuffer(env, k * 8 + 8, &data, &ab));
  nnx_ws_trace(ws, (uint64_t *)data, k);
  CALL(env, napi_create_typedarray(env, napi_biguint64_array, k, ab, 0, &ta));
  return ta;
}

NAPI_MODULE_INIT() {
  napi_property_descriptor p[] = {
      {"pack", NULL, Pack, NULL, NULL, NULL, napi_default, NULL},
      {"context", NULL, Context, NULL, NULL, NULL, napi_default, NULL},
      {"cand", NULL, Cand, NULL, NULL, NULL, napi_default, NULL},
      {"mlp", NULL, Mlp, NULL, NULL, NULL, napi_default, NULL},
      {"mlpBatch", NULL, MlpBatch, NULL, NULL, NULL, napi_default, NULL},
      {"cacheSize", NULL, CacheSize, NULL, NULL, NULL, napi_default, NULL},
      {"info", NULL, Info, NULL, NULL, NULL, napi_default, NULL},
      {"cacheRead", NULL, CacheRead, NULL, NULL, NULL, napi_default, NULL},
      {"selftest", NULL, Selftest, NULL, NULL, NULL, napi_default, NULL},
      {"version", NULL, Version, NULL, NULL, NULL, napi_default, NULL},
      {"buildFlags", NULL, BuildFlags, NULL, NULL, NULL, napi_default, NULL},
      {"trace", NULL, Trace, NULL, NULL, NULL, napi_default, NULL},
  };
  if (napi_define_properties(env, exports, sizeof(p) / sizeof(p[0]), p) != napi_ok) return NULL;
  return exports;
}
