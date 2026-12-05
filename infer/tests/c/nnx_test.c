/* nnx_test.c -- test driver for the nnx-tfm C library (DESIGN.md §8: T1, T2, T4, T5, T6, T8, T12, T13). Built by tests/c/build.sh in
 * several variants (NEON / portable, -O0 / -O3, -ffp-contract=off / on / fast, trace, NNX_TEST_BREAK=k, ASan + UBSan).
 *
 *   nnx_test selftest                      -> {"selftest": n, "kprobe": mismatches, "kprobeGroups": bits (NNX_PG_*), "flags": f}
 *   nnx_test run job.json                  forward runs; job = {"items": [{model, in, out, contexts, k: [...], single, rows: [...]}]}
 *                                          writes each item's out file as typed segments (see seg_* below), plus out + ".json"
 *   nnx_test t1 cases_dir [locale]         loads every case of cases_dir/index.json -> JSON array [{id, result, path, canon, modelId}]
 *                                          (locale: setlocale(LC_ALL, locale) first; F9)
 *   nnx_test loadmem list.bin              T5 fuzz: length-prefixed (json, bin) pairs -> one line per pair: code (and path)
 *   nnx_test threads model.json in.f32 n   T6: the same inputs on n threads (one workspace each), compared with one thread
 *   nnx_test bench model.json in.f32 contexts k reps  -> µs per context / per candidate (batch) / per MLP row (MLP: k = 0 one
 *                                          nnx_mlp call per row, k >= 1 nnx_mlp_batch on blocks of k rows; tests/t12_bench.js)
 *   nnx_test apitest kv1.json kv2.json mlp.json   T5: error codes of the runtime calls (foreign / invalid caches, workspaces, ...)
 *   nnx_test gate in.f64 h out.f32 [kind]  T10 / T11: the float32 gate kernel (ffn_act) of kind rswiglu (default) or qswiglu on n
 *                                          (a, c) pairs (in: a[n], c[n] doubles) in rows of h -> out: a'[n], c'[n], hid[n] (floats)
 *   nnx_test schemadefault                 T11: {"ffnKind": the ffn.kind default of the compiled schema table (c/nnx_schema.h),
 *                                          T14: "mlpAct": the MLP act default and "mlpActs": its enum (1.4.0);
 *                                          T18: "normKinds": the compiled norm.kind enum, "normBiasDefault" and
 *                                          "normBiasOffRefused" per kind (the NNX_NORM_BIAS_* macros, 1.5.0)}
 *   nnx_test act in.f64 h out.bin kind     T14: the MLP activation kernel (mlp_act) of kind relu / rsilu / qsilu / tanh (1.6.0) on n double sums
 *                                          (in: x[n]) in rows of h -> out: y[n] (doubles), then z[n] (floats)
 *   nnx_test mlplayer in.bin out.f64       T12: one MLP layer (any weights, NaN / Inf too) through the single-row and the block kernels
 *   nnx_test attn in.bin out.bin           T13: attention heads (any values, NaN / Inf too) row by row and through the forward passes'
 *                                          choice (dh = 8: the two-row kernel); see cmd_attn
 *   nnx_test norm in.bin out.bin           T18 (1.5.0): rows through the production norm (norm_rows, LayerNorm or RMSNorm);
 *                                          in: "NNXNRM01", then records: int32 kind (NNX_NORM_*), rows, d, has_b, float64 eps,
 *                                          float32 x[rows * d], float64 g[d], float64 b[d] (only if has_b); out per record:
 *                                          float64 st[2 * rows] (mu or ms, r), float64 yd[rows * d], float32 y[rows * d]
 *   run: an MLP item with "batch": [B, ...] (and "bpad") also runs nnx_mlp_batch (T12; see run_item)
 * Segments: "NNXSEG01", then per segment u8 type (1 f32, 2 f64, 3 u64 trace, 4 u64 trace-list pairs), 3 pad bytes, u32 count, data. */
#define _DARWIN_C_SOURCE
#include <locale.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "nnx_internal.h"
#include "nnx_schema.h" /* T11 reads the ffn.kind default from the table the validator walks */

static uint8_t *read_all(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  const long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *b = (uint8_t *)malloc((size_t)sz + 1);
  if (b && fread(b, 1, (size_t)sz, f) != (size_t)sz) {
    free(b);
    b = NULL;
  }
  fclose(f);
  if (b) b[sz] = 0;
  *n = (size_t)sz;
  return b;
}
static void seg(FILE *f, int type, const void *data, uint32_t count) {
  const uint8_t h[4] = {(uint8_t)type, 0, 0, 0};
  fwrite(h, 1, 4, f);
  fwrite(&count, 4, 1, f);
  const size_t el = type == 1 ? 4 : type == 4 ? 16 : 8;
  if (count) fwrite(data, el, count, f);
}
static const char *jstr(const nnx_jv *o, const char *k) {
  const nnx_jv *v = nnx_jget(o, k);
  return v && v->t == NNX_J_STR ? v->u.s : NULL;
}
static double jnum(const nnx_jv *o, const char *k, double d) {
  const nnx_jv *v = nnx_jget(o, k);
  return v && v->t == NNX_J_NUM ? v->u.num : d;
}

/* ---------------------------------------------------------------- run */
static int run_item(const nnx_jv *it) {
  const char *mp = jstr(it, "model"), *ip = jstr(it, "in"), *op = jstr(it, "out");
  const int contexts = (int)jnum(it, "contexts", 0), single = (int)jnum(it, "single", 0);
  const nnx_jv *ks = nnx_jget(it, "k"), *rowsj = nnx_jget(it, "rows");
  char metap[4096];
  snprintf(metap, sizeof metap, "%s.json", op);
  FILE *meta = fopen(metap, "w");
  nnx_model *m = NULL;
  nnx_error err;
  memset(&err, 0, sizeof err);
  const int rc = nnx_load_file(mp, &m, &err);
  if (rc) {
    fprintf(meta, "{\"error\":{\"code\":\"%s\",\"path\":\"%s\"}}\n", nnx_strerror(rc), err.path);
    fclose(meta);
    return 0;
  }
  const nnx_info *I = nnx_model_info(m);
  size_t nin = 0;
  float *X = (float *)read_all(ip, &nin);
  nin /= 4;
  FILE *f = fopen(op, "wb");
  fwrite("NNXSEG01", 1, 8, f);
  nnx_ws *ws = nnx_ws_default(m);
  const int listOn = getenv("NNX_TRACE_LIST") != NULL;
  uint64_t *list = NULL;
  const size_t listCap = 4u << 20;
  if (listOn && NNX_TRACE_ON) {
    list = (uint64_t *)malloc(listCap * 16);
    nnx_ws_trace_list(ws, list, listCap);
  }
  uint64_t tr[NNX_TRACE_KMAX];
  size_t p = 0;
  int fails = 0;
#define TRACE_SEG(n)                                                      \
  do {                                                                    \
    long tn_ = nnx_ws_trace(ws, tr, NNX_TRACE_KMAX);                       \
    seg(f, 3, tr, tn_ < 0 ? 0 : (uint32_t)(tn_ > NNX_TRACE_KMAX ? NNX_TRACE_KMAX : tn_)); \
    if (list) {                                                           \
      long ln_ = nnx_ws_trace_list_len(ws);                                 \
      seg(f, 4, list, (uint32_t)(ln_ > (long)listCap ? (long)listCap : ln_)); \
    }                                                                     \
    (void)(n);                                                            \
  } while (0)
  if (I->kind == NNX_KIND_MLP) {
    float *y = (float *)calloc((size_t)I->mlp_out, 4), *yr = (float *)calloc((size_t)I->mlp_out, 4);
    int32_t *rows = NULL;
    size_t nr = 0;
    if (rowsj && rowsj->t == NNX_J_ARR) {
      nr = rowsj->n;
      rows = (int32_t *)malloc((nr + 1) * 4);
      for (size_t k = 0; k < nr; k++) rows[k] = (int32_t)rowsj->u.a[k].u.num;
    }
    float *sel = (float *)malloc((nr + 1) * 4);
    for (int c = 0; c < contexts; c++) {
      if (nnx_mlp(m, ws, X + p, (size_t)I->mlp_in, y, NULL, 0)) fails++;
      seg(f, 1, y, (uint32_t)I->mlp_out);
      TRACE_SEG(1);
      if (rows) {
        if (nnx_mlp(m, ws, X + p, (size_t)I->mlp_in, yr, rows, nr)) fails++;
        for (size_t k = 0; k < nr; k++) sel[k] = yr[rows[k]];
        seg(f, 1, sel, (uint32_t)nr);
        TRACE_SEG(1);
      }
      p += (size_t)I->mlp_in;
    }
    /* T12: "batch": [B, ...] = nnx_mlp_batch over the same contexts in chunks of B rows (the last one shorter), input rows
     * mlp_in + bpad apart (padding NaN); per B: all outputs, the rows' traces; with rows: the listed outputs, the traces */
    const nnx_jv *bj = nnx_jget(it, "batch");
    const size_t nI = (size_t)I->mlp_in, nO = (size_t)I->mlp_out, bst = nI + (size_t)jnum(it, "bpad", 0);
    if (bj && bj->t == NNX_J_ARR && contexts > 0) {
      const size_t K = (size_t)contexts;
      float *Xb = (float *)malloc((K * bst + 1) * 4), *Yb = (float *)malloc(K * nO * 4 + 4), *Sb = (float *)malloc(K * (nr + 1) * 4);
      uint64_t *tb = (uint64_t *)calloc(K + 1, 8);
      const uint32_t zero_nan = 0x7fc00000u;
      for (size_t k = 0; k < K * bst; k++) memcpy(Xb + k, &zero_nan, 4);
      for (size_t k = 0; k < K; k++) memcpy(Xb + k * bst, X + (p - K * nI) + k * nI, nI * 4);
      for (uint32_t bi = 0; bi < bj->n; bi++) {
        const size_t B = (size_t)bj->u.a[bi].u.num;
        for (int pass = 0; pass < (rows ? 2 : 1); pass++) {
          long ntr = 0;
          for (size_t k = 0; k < K * nO; k++) Yb[k] = -7.0f;
          for (size_t k0 = 0; k0 < K; k0 += B) {
            const size_t R = K - k0 < B ? K - k0 : B;
            if (nnx_mlp_batch(m, ws, Xb + k0 * bst, R, bst, Yb + k0 * nO, pass ? rows : NULL, pass ? nr : 0)) fails++;
            const long tn = nnx_ws_trace(ws, tb + k0, R);
            if (tn >= 0) ntr += (long)R;
          }
          if (pass) {
            for (size_t k = 0; k < K; k++)
              for (size_t q = 0; q < nr; q++) Sb[k * nr + q] = Yb[k * nO + (size_t)rows[q]];
            seg(f, 1, Sb, (uint32_t)(K * nr));
          } else
            seg(f, 1, Yb, (uint32_t)(K * nO));
          seg(f, 3, tb, (uint32_t)ntr);
        }
      }
      free(Xb); free(Yb); free(Sb); free(tb);
    }
    free(y);
    free(yr);
    free(rows);
    free(sel);
  } else {
    void *cache = NULL;
    if (I->cache_bytes && posix_memalign(&cache, 64, I->cache_bytes)) cache = NULL;
    float *out = (float *)calloc((size_t)I->n_ctx + 1, 4);
    const size_t kvn = (size_t)I->ctx_tokens * I->heads * I->head_dim;
    float *kv = (float *)malloc(kvn * 4 + 4);
    double *u = (double *)malloc(((size_t)I->n_cand + 1) * 8);
    for (int c = 0; c < contexts; c++) {
      if (nnx_context(m, ws, X + p, (size_t)I->ctx_dim, cache, I->cache_bytes, I->n_ctx ? out : NULL)) fails++;
      p += (size_t)I->ctx_dim;
      seg(f, 1, out, (uint32_t)I->n_ctx);
      if (I->pooled) {
        nnx_cache_read(m, cache, I->cache_bytes, NNX_CACHE_U, 0, u, (size_t)I->n_cand * 8);
        seg(f, 2, u, (uint32_t)I->n_cand);
      }
      if (I->has_cand)
        for (int l = 0; l < I->layers; l++) {
          nnx_cache_read(m, cache, I->cache_bytes, NNX_CACHE_K, l, kv, kvn * 4);
          seg(f, 1, kv, (uint32_t)kvn);
          nnx_cache_read(m, cache, I->cache_bytes, NNX_CACHE_V, l, kv, kvn * 4);
          seg(f, 1, kv, (uint32_t)kvn);
        }
      TRACE_SEG(1);
      const int K = ks && (uint32_t)c < ks->n ? (int)ks->u.a[c].u.num : 0;
      if (K > 0 && I->has_cand) {
        float *Y = (float *)malloc((size_t)K * I->n_cand * 4);
        if (nnx_cand(m, ws, cache, I->cache_bytes, X + p, (size_t)K, (size_t)I->cand_dim, Y)) fails++;
        seg(f, 1, Y, (uint32_t)(K * I->n_cand));
        TRACE_SEG(K);
        if (single) {
          uint64_t *st = (uint64_t *)malloc((size_t)K * 8);
          for (int k = 0; k < K; k++) {
            if (nnx_cand(m, ws, cache, I->cache_bytes, X + p + (size_t)k * I->cand_dim, 1, (size_t)I->cand_dim, Y + (size_t)k * I->n_cand)) fails++;
            if (nnx_ws_trace(ws, st + k, 1) < 0) st[k] = 0;
          }
          seg(f, 1, Y, (uint32_t)(K * I->n_cand));
          seg(f, 3, st, NNX_TRACE_ON ? (uint32_t)K : 0);
          free(st);
        }
        free(Y);
        p += (size_t)K * I->cand_dim;
      }
    }
    free(cache);
    free(out);
    free(kv);
    free(u);
  }
  fclose(f);
  fprintf(meta, "{\"modelId\":\"%s\",\"sha256\":\"%s\",\"fails\":%d,\"used\":%zu,\"inputs\":%zu}\n", I->model_id, I->sha256, fails, p, nin);
  fclose(meta);
  free(X);
  free(list);
  nnx_model_free(m);
  return fails;
}
static int cmd_run(const char *job) {
  size_t n = 0;
  uint8_t *t = read_all(job, &n);
  if (!t) return 2;
  nnx_arena ar = {0};
  nnx_jv *root = NULL;
  char msg[200];
  if (nnx_json_parse(&ar, (const char *)t, n, &root, msg, sizeof msg)) {
    fprintf(stderr, "job: %s\n", msg);
    return 2;
  }
  const nnx_jv *items = nnx_jget(root, "items");
  int bad = 0;
  for (uint32_t i = 0; items && i < items->n; i++) bad += run_item(&items->u.a[i]);
  nnx_arena_free(&ar);
  free(t);
  return bad ? 1 : 0;
}

/* ---------------------------------------------------------------- T1 */
static void json_escape(FILE *o, const char *s) {
  nnx_sbuf b = {0};
  nnx_json_write_string(&b, s, strlen(s));
  fwrite(b.buf, 1, b.n, o);
  free(b.buf);
}
static int cmd_t1(const char *dir, const char *loc) {
  if (loc && !setlocale(LC_ALL, loc)) {
    fprintf(stderr, "setlocale(%s) failed\n", loc);
    return 2;
  }
  char p[4096];
  snprintf(p, sizeof p, "%s/index.json", dir);
  size_t n = 0;
  uint8_t *t = read_all(p, &n);
  if (!t) return 2;
  nnx_arena ar = {0};
  nnx_jv *root = NULL;
  char msg[200];
  if (nnx_json_parse(&ar, (const char *)t, n, &root, msg, sizeof msg)) return 2;
  {
    char probe[16];
    snprintf(probe, sizeof probe, "%.1f", 1.5); /* "1,5" when the decimal comma locale is active */
    printf("[{\"id\":\"__locale\",\"probe\":\"%s\"}", probe);
  }
  for (uint32_t i = 0; i < root->n; i++) {
    const nnx_jv *c = &root->u.a[i];
    snprintf(p, sizeof p, "%s/%s", dir, jstr(c, "file"));
    nnx_model *m = NULL;
    nnx_error err;
    memset(&err, 0, sizeof err);
    const int rc = nnx_load_file(p, &m, &err);
    printf(",\n{\"id\":\"%s\",\"result\":\"%s\"", jstr(c, "id"), rc ? nnx_strerror(rc) : "ok");
    if (rc) {
      printf(",\"path\":");
      json_escape(stdout, err.path);
    } else {
      /* canonical form: parse again for the config (nnx_load_file does not keep it) */
      size_t jn = 0;
      uint8_t *js = read_all(p, &jn);
      nnx_config *cfg = NULL;
      if (js && nnx_parse((const char *)js, jn, &cfg, NULL) == NNX_OK) {
        const size_t need = nnx_config_canonical(cfg, NULL, 0);
        char *buf = (char *)malloc(need + 1);
        nnx_config_canonical(cfg, buf, need + 1);
        printf(",\"canon\":");
        nnx_sbuf b = {0};
        nnx_json_write_string(&b, buf, need);
        fwrite(b.buf, 1, b.n, stdout);
        free(b.buf);
        free(buf);
        nnx_config_free(cfg);
      }
      free(js);
      printf(",\"modelId\":\"%s\"", nnx_model_info(m)->model_id);
      nnx_model_free(m);
    }
    printf("}");
  }
  printf("]\n");
  nnx_arena_free(&ar);
  free(t);
  return 0;
}

/* ---------------------------------------------------------------- T5: in-memory loads of length-prefixed (json, bin) pairs */
static int cmd_loadmem(const char *path) {
  size_t n = 0;
  uint8_t *t = read_all(path, &n);
  if (!t) return 2;
  size_t p = 0;
  while (p + 8 <= n) {
    uint32_t jl, bl;
    memcpy(&jl, t + p, 4);
    memcpy(&bl, t + p + 4, 4);
    p += 8;
    const char *js = (const char *)(t + p);
    p += jl;
    const uint8_t *bin = bl == 0xffffffffu ? NULL : t + p;
    if (bl != 0xffffffffu) p += bl;
    nnx_model *m = NULL;
    nnx_error err;
    memset(&err, 0, sizeof err);
    const int rc = nnx_load(js, jl, bin, bin ? bl : 0, &m, &err);
    printf("%s\t", rc ? nnx_strerror(rc) : "ok");
    if (rc) {
      json_escape(stdout, err.path);
    } else {
      /* run it once on zeros and ones to exercise the kernels under the sanitizers */
      const nnx_info *I = nnx_model_info(m);
      if (I->kind == NNX_KIND_MLP) {
        float *x = (float *)calloc((size_t)I->mlp_in, 4), *y = (float *)calloc((size_t)I->mlp_out, 4);
        for (int i = 0; i < I->mlp_in; i += 3) x[i] = 1.0f;
        nnx_mlp(m, NULL, x, (size_t)I->mlp_in, y, NULL, 0);
        free(x);
        free(y);
      } else {
        float *x = (float *)calloc((size_t)I->ctx_dim + (size_t)I->cand_dim * 3 + 1, 4), *o = (float *)calloc((size_t)I->n_ctx + 1, 4);
        for (int i = 0; i < I->ctx_dim; i += 3) x[i] = 1.0f;
        void *cache = NULL;
        if (I->cache_bytes && posix_memalign(&cache, 64, I->cache_bytes)) cache = NULL;
        nnx_context(m, NULL, x, (size_t)I->ctx_dim, cache, I->cache_bytes, o);
        if (I->has_cand) {
          float *Y = (float *)calloc((size_t)I->n_cand * 3, 4);
          nnx_cand(m, NULL, cache, I->cache_bytes, x + I->ctx_dim, 3, (size_t)I->cand_dim, Y);
          free(Y);
        }
        free(cache);
        free(x);
        free(o);
      }
      printf("\"%s\"", nnx_model_info(m)->model_id);
      nnx_model_free(m);
    }
    printf("\n");
  }
  free(t);
  return 0;
}

/* ---------------------------------------------------------------- T6: threads */
typedef struct {
  const nnx_model *m;
  const float *X;
  int contexts, K;
  uint8_t hash[32];
  int fails;
} thr;
static void *thr_main(void *a) {
  thr *T = (thr *)a;
  const nnx_info *I = nnx_model_info(T->m);
  void *wmem = NULL, *cache = NULL;
  if (posix_memalign(&wmem, 64, I->ws_bytes)) return NULL;
  nnx_ws *ws = nnx_ws_init(T->m, wmem, I->ws_bytes);
  nnx_sha256 s;
  nnx_sha256_init(&s);
  size_t p = 0;
  if (I->kind == NNX_KIND_MLP) {
    const size_t no = (size_t)I->mlp_out, nb = (size_t)T->contexts * no;
    float *Ys = (float *)calloc(nb + 1, 4), *Yb = (float *)calloc(nb + 1, 4);
    for (int rep = 0; rep < 50; rep++) {
      for (int c = 0; c < T->contexts; c++) {
        T->fails += nnx_mlp(T->m, ws, T->X + (size_t)c * I->mlp_in, (size_t)I->mlp_in, Ys + (size_t)c * no, NULL, 0) != 0;
        nnx_sha256_update(&s, Ys + (size_t)c * no, no * 4);
      }
      /* the same rows through nnx_mlp_batch (blocks of 4): the same bits as the single rows */
      T->fails += nnx_mlp_batch(T->m, ws, T->X, (size_t)T->contexts, (size_t)I->mlp_in, Yb, NULL, 0) != 0;
      T->fails += memcmp(Ys, Yb, nb * 4) != 0;
      nnx_sha256_update(&s, Yb, nb * 4);
    }
    free(Ys);
    free(Yb);
  } else {
    if (I->cache_bytes && posix_memalign(&cache, 64, I->cache_bytes)) cache = NULL;
    float *out = (float *)calloc((size_t)I->n_ctx + 1, 4), *Y = (float *)calloc((size_t)T->K * I->n_cand + 1, 4);
    for (int rep = 0; rep < 20; rep++) {
      p = 0;
      for (int c = 0; c < T->contexts; c++) {
        T->fails += nnx_context(T->m, ws, T->X + p, (size_t)I->ctx_dim, cache, I->cache_bytes, out) != 0;
        p += (size_t)I->ctx_dim;
        nnx_sha256_update(&s, out, (size_t)I->n_ctx * 4);
        if (I->has_cand) {
          T->fails += nnx_cand(T->m, ws, cache, I->cache_bytes, T->X + p, (size_t)T->K, (size_t)I->cand_dim, Y) != 0;
          nnx_sha256_update(&s, Y, (size_t)T->K * I->n_cand * 4);
          p += (size_t)T->K * I->cand_dim;
        }
      }
    }
    free(out);
    free(Y);
    free(cache);
  }
  nnx_sha256_final(&s, T->hash);
  free(wmem);
  return NULL;
}
static int cmd_threads(const char *mp, const char *ip, int nth, int contexts, int K) {
  nnx_model *m = NULL;
  nnx_error err;
  if (nnx_load_file(mp, &m, &err)) {
    fprintf(stderr, "load: %s %s\n", nnx_strerror(err.code), err.msg);
    return 2;
  }
  size_t n = 0;
  float *X = (float *)read_all(ip, &n);
  thr one = {m, X, contexts, K, {0}, 0};
  thr_main(&one);
  thr *T = (thr *)calloc((size_t)nth, sizeof(thr));
  pthread_t *th = (pthread_t *)calloc((size_t)nth, sizeof(pthread_t));
  for (int i = 0; i < nth; i++) {
    T[i] = one;
    T[i].fails = 0;
    memset(T[i].hash, 0, 32);
    pthread_create(&th[i], NULL, thr_main, &T[i]);
  }
  int same = 1, fails = one.fails;
  for (int i = 0; i < nth; i++) {
    pthread_join(th[i], NULL);
    same &= memcmp(T[i].hash, one.hash, 32) == 0;
    fails += T[i].fails;
  }
  char hx[65];
  nnx_hex(one.hash, 32, hx);
  printf("{\"threads\":%d,\"same\":%s,\"fails\":%d,\"sha256\":\"%s\"}\n", nth, same ? "true" : "false", fails, hx);
  free(T);
  free(th);
  free(X);
  nnx_model_free(m);
  return same && !fails ? 0 : 1;
}

/* ---------------------------------------------------------------- bench */
static double now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}
static int cmd_bench(const char *mp, const char *ip, int contexts, int K, int reps) {
  nnx_model *m = NULL;
  nnx_error err;
  if (nnx_load_file(mp, &m, &err)) return 2;
  const nnx_info *I = nnx_model_info(m);
  size_t n = 0;
  float *X = (float *)read_all(ip, &n);
  double tc = 0, tk = 0, sink = 0;
  long nc = 0, nk = 0;
  if (I->kind == NNX_KIND_MLP && K > 0) { /* nnx_mlp_batch on blocks of K rows (the last block may be shorter); µs per row */
    float *Y = (float *)calloc((size_t)K * I->mlp_out, 4);
    for (int r = 0; r < reps; r++) { /* one clock read per pass (no per-call clock overhead) */
      const double t0 = now_us();
      for (int c = 0; c < contexts; c += K) {
        const int k = contexts - c < K ? contexts - c : K;
        nnx_mlp_batch(m, NULL, X + (size_t)c * I->mlp_in, (size_t)k, (size_t)I->mlp_in, Y, NULL, 0);
        nc += k;
        sink += Y[0];
      }
      tc += now_us() - t0;
    }
    free(Y);
  } else if (I->kind == NNX_KIND_MLP) {
    float *y = (float *)calloc((size_t)I->mlp_out, 4);
    for (int r = 0; r < reps; r++) { /* one clock read per pass (no per-call clock overhead) */
      const double t0 = now_us();
      for (int c = 0; c < contexts; c++) {
        nnx_mlp(m, NULL, X + (size_t)c * I->mlp_in, (size_t)I->mlp_in, y, NULL, 0);
        nc++;
        sink += y[0];
      }
      tc += now_us() - t0;
    }
    free(y);
  } else {
    void *cache = NULL;
    if (I->cache_bytes && posix_memalign(&cache, 64, I->cache_bytes)) cache = NULL;
    float *out = (float *)calloc((size_t)I->n_ctx + 1, 4), *Y = (float *)calloc((size_t)K * I->n_cand + 1, 4);
    for (int r = 0; r < reps; r++) {
      size_t p = 0;
      for (int c = 0; c < contexts; c++) {
        double t0 = now_us();
        nnx_context(m, NULL, X + p, (size_t)I->ctx_dim, cache, I->cache_bytes, out);
        tc += now_us() - t0;
        nc++;
        p += (size_t)I->ctx_dim;
        if (I->has_cand && K > 0) {
          t0 = now_us();
          nnx_cand(m, NULL, cache, I->cache_bytes, X + p, (size_t)K, (size_t)I->cand_dim, Y);
          tk += now_us() - t0;
          nk += K;
          sink += Y[0];
          p += (size_t)K * I->cand_dim;
        }
      }
    }
    free(cache);
    free(out);
    free(Y);
  }
  printf("{\"usCtx\":%.4f,\"usCand\":%.4f,\"sink\":%d}\n", nc ? tc / nc : 0.0, nk ? tk / nk : 0.0, sink == sink);
  free(X);
  nnx_model_free(m);
  return 0;
}

/* ---------------------------------------------------------------- API contract (T5): error codes of the runtime calls */
static int cmd_apitest(const char *mA, const char *mB, const char *mlp) {
  nnx_model *A = NULL, *B = NULL, *M = NULL;
  nnx_error err;
  int bad = 0, n = 0;
#define EXPECT(expr, code)                                                                   \
  do {                                                                                       \
    const int got_ = (expr);                                                                 \
    n++;                                                                                     \
    if (got_ != (code)) {                                                                    \
      bad++;                                                                                 \
      fprintf(stderr, "apitest: %s -> %s, expected %s\n", #expr, nnx_strerror(got_), nnx_strerror(code)); \
    }                                                                                        \
  } while (0)
  EXPECT(nnx_load_file(mA, &A, &err), NNX_OK);
  EXPECT(nnx_load_file(mB, &B, &err), NNX_OK);
  EXPECT(nnx_load_file(mlp, &M, &err), NNX_OK);
  if (!A || !B || !M) return 2;
  const nnx_info *IA = nnx_model_info(A), *IB = nnx_model_info(B), *IM = nnx_model_info(M);
  nnx_model *Z = A;
  EXPECT(nnx_load_file("/nonexistent/x.json", &Z, &err), NNX_E_IO);
  n++;
  if (Z != NULL) bad++; /* *out = NULL on failure */
  EXPECT(nnx_parse(NULL, 5, NULL, &err), NNX_E_ARG);
  float *x = (float *)calloc((size_t)IA->ctx_dim + 64 * (size_t)IA->cand_dim + 1024, 4);
  float *Y = (float *)calloc(64 * (size_t)IA->n_cand + 1024, 4);
  void *ca = NULL, *cb = NULL;
  if (posix_memalign(&ca, 64, IA->cache_bytes + 64) || posix_memalign(&cb, 64, IB->cache_bytes + 64)) return 2;
  /* fresh cache memory is not a valid cache */
  memset(ca, 0, IA->cache_bytes);
  EXPECT(nnx_cand(A, NULL, ca, IA->cache_bytes, x, 1, (size_t)IA->cand_dim, Y), NNX_E_STATE);
  EXPECT(nnx_context(A, NULL, x, (size_t)IA->ctx_dim, ca, IA->cache_bytes, NULL), NNX_OK);
  EXPECT(nnx_cand(A, NULL, ca, IA->cache_bytes, x, 3, (size_t)IA->cand_dim, Y), NNX_OK);
  /* argument checks */
  EXPECT(nnx_cand(A, NULL, ca, IA->cache_bytes, x, 0, (size_t)IA->cand_dim, Y), NNX_E_ARG);
  EXPECT(nnx_cand(A, NULL, ca, IA->cache_bytes, x, 1, (size_t)IA->cand_dim - 1, Y), IA->cand_dim > 0 ? NNX_E_ARG : NNX_OK);
  EXPECT(nnx_cand(A, NULL, ca, IA->cache_bytes - 1, x, 1, (size_t)IA->cand_dim, Y), NNX_E_ARG);
  EXPECT(nnx_cand(A, NULL, (uint8_t *)ca + 4, IA->cache_bytes, x, 1, (size_t)IA->cand_dim, Y), NNX_E_ARG);
  EXPECT(nnx_context(A, NULL, x, (size_t)IA->ctx_dim - 1, ca, IA->cache_bytes, NULL), NNX_E_ARG);
  /* the failed context left the cache invalid (len = 0): no candidates on it */
  EXPECT(nnx_cand(A, NULL, ca, IA->cache_bytes, x, 1, (size_t)IA->cand_dim, Y), NNX_E_STATE);
  EXPECT(nnx_context(A, NULL, x, (size_t)IA->ctx_dim, ca, IA->cache_bytes, NULL), NNX_OK);
  /* another model's cache (enough bytes, valid header for B) */
  EXPECT(nnx_context(B, NULL, x, (size_t)IB->ctx_dim, cb, IB->cache_bytes, NULL), NNX_OK);
  EXPECT(nnx_cand(A, NULL, cb, IB->cache_bytes > IA->cache_bytes ? IB->cache_bytes : IA->cache_bytes, x, 1, (size_t)IA->cand_dim, Y), NNX_E_STATE);
  /* workspaces: another model's, too small, misaligned */
  EXPECT(nnx_context(A, nnx_ws_default(B), x, (size_t)IA->ctx_dim, ca, IA->cache_bytes, NULL), NNX_E_STATE);
  void *wm = NULL;
  if (posix_memalign(&wm, 64, IA->ws_bytes + 64)) return 2;
  n++;
  if (nnx_ws_init(A, wm, IA->ws_bytes - 1) != NULL) bad++;
  n++;
  if (nnx_ws_init(A, (uint8_t *)wm + 8, IA->ws_bytes) != NULL) bad++;
  nnx_ws *w = nnx_ws_init(A, wm, IA->ws_bytes);
  n++;
  if (!w) bad++;
  EXPECT(nnx_context(A, w, x, (size_t)IA->ctx_dim, ca, IA->cache_bytes, NULL), NNX_OK);
  EXPECT(nnx_cand(A, w, ca, IA->cache_bytes, x, 2, (size_t)IA->cand_dim, Y), NNX_OK);
  /* wrong kind of call */
  EXPECT(nnx_mlp(A, NULL, x, 1 << 20, Y, NULL, 0), NNX_E_STATE);
  EXPECT(nnx_context(M, NULL, x, 1 << 20, NULL, 0, NULL), NNX_E_STATE);
  EXPECT(nnx_cand(M, NULL, ca, IA->cache_bytes, x, 1, 1, Y), NNX_E_STATE);
  /* MLP rows */
  float *xm = (float *)calloc((size_t)IM->mlp_in + 1, 4), *ym = (float *)calloc((size_t)IM->mlp_out + 1, 4);
  int32_t rows[3] = {0, IM->mlp_out - 1, IM->mlp_out};
  EXPECT(nnx_mlp(M, NULL, xm, (size_t)IM->mlp_in, ym, rows, 2), NNX_OK);
  EXPECT(nnx_mlp(M, NULL, xm, (size_t)IM->mlp_in, ym, rows, 3), NNX_E_ARG);
  rows[0] = -1;
  EXPECT(nnx_mlp(M, NULL, xm, (size_t)IM->mlp_in, ym, rows, 1), NNX_E_ARG);
  EXPECT(nnx_mlp(M, NULL, xm, (size_t)IM->mlp_in - 1, ym, NULL, 0), NNX_E_ARG);
  /* nnx_mlp_batch (rows = {-1, mlp_out - 1, mlp_out} here) */
  EXPECT(nnx_mlp_batch(A, NULL, x, 1, 1 << 20, Y, NULL, 0), NNX_E_STATE);
  EXPECT(nnx_mlp_batch(M, nnx_ws_default(A), xm, 1, (size_t)IM->mlp_in, ym, NULL, 0), NNX_E_STATE);
  EXPECT(nnx_mlp_batch(M, NULL, xm, 0, (size_t)IM->mlp_in, ym, NULL, 0), NNX_E_ARG);
  EXPECT(nnx_mlp_batch(M, NULL, xm, 1, (size_t)IM->mlp_in - 1, ym, NULL, 0), NNX_E_ARG);
  EXPECT(nnx_mlp_batch(M, NULL, NULL, 1, (size_t)IM->mlp_in, ym, NULL, 0), NNX_E_ARG);
  EXPECT(nnx_mlp_batch(M, NULL, xm, 1, (size_t)IM->mlp_in, NULL, NULL, 0), NNX_E_ARG);
  EXPECT(nnx_mlp_batch(M, NULL, xm, 1, (size_t)IM->mlp_in, ym, rows, 1), NNX_E_ARG);
  EXPECT(nnx_mlp_batch(M, NULL, xm, 1, (size_t)IM->mlp_in, ym, rows + 2, 1), NNX_E_ARG);
  EXPECT(nnx_mlp_batch(M, NULL, xm, 1, (size_t)IM->mlp_in, ym, rows + 1, 1), NNX_OK);
  EXPECT(nnx_mlp_batch(M, NULL, xm, 1, (size_t)IM->mlp_in, ym, NULL, 0), NNX_OK);
  /* overlapping X and Y; sizes that overflow */
  EXPECT(nnx_mlp_batch(M, NULL, xm, 1, (size_t)IM->mlp_in, xm, NULL, 0), NNX_E_ARG);
  EXPECT(nnx_mlp_batch(M, NULL, xm, 1, (size_t)IM->mlp_in, xm + IM->mlp_in - 1, NULL, 0), NNX_E_ARG);
  EXPECT(nnx_mlp_batch(M, NULL, xm, 2, SIZE_MAX / 2, ym, NULL, 0), NNX_E_ARG);
  EXPECT(nnx_mlp_batch(M, NULL, xm, SIZE_MAX / 2, (size_t)IM->mlp_in, ym, NULL, 0), NNX_E_ARG);
  /* cache reads */
  float *kv = (float *)calloc((size_t)IA->ctx_tokens * IA->heads * IA->head_dim + 1, 4);
  EXPECT(nnx_cache_read(A, ca, IA->cache_bytes, NNX_CACHE_K, IA->layers, kv, (size_t)IA->ctx_tokens * IA->heads * IA->head_dim * 4), NNX_E_ARG);
  EXPECT(nnx_cache_read(A, ca, IA->cache_bytes, NNX_CACHE_V, 0, kv, (size_t)IA->ctx_tokens * IA->heads * IA->head_dim * 4), NNX_OK);
  EXPECT(nnx_cache_read(A, cb, IA->cache_bytes, NNX_CACHE_V, 0, kv, (size_t)IA->ctx_tokens * IA->heads * IA->head_dim * 4), NNX_E_STATE);
  EXPECT(nnx_cache_read(M, ca, IA->cache_bytes, NNX_CACHE_V, 0, kv, 4), NNX_E_STATE);
  /* handles: the packed memory is recognised only at its own address and length */
  n++;
  if (nnx_model_at(A, IA->packed_bytes) != A) bad++;
  n++;
  if (nnx_model_at(A, IA->packed_bytes - 16) != NULL) bad++;
  n++;
  if (nnx_model_at((uint8_t *)wm, IA->ws_bytes) != NULL) bad++;
  printf("{\"apiChecks\":%d,\"apiFailures\":%d}\n", n, bad);
  free(x); free(Y); free(ca); free(cb); free(wm); free(xm); free(ym); free(kv);
  nnx_model_free(A);
  nnx_model_free(B);
  nnx_model_free(M);
  return bad ? 1 : 0;
#undef EXPECT
}

/* ---------------------------------------------------------------- gate (T10, T11): the float32 gate kernel on n (a, c) double pairs
 * in.f64 = a[0..n), c[0..n); rows of h -> out = ga (n floats), gc (n floats), hid (n floats) */
static int cmd_gate(const char *in, int h, const char *out, int kind) {
  size_t nb = 0;
  uint8_t *b = read_all(in, &nb);
  if (!b || nb % 16) return 1;
  const size_t n = nb / 16;
  double *a = (double *)malloc(n * 8 + 8), *c = (double *)malloc(n * 8 + 8);
  float *r = (float *)malloc(3 * n * 4 + 4);
  if (!a || !c || !r) return 1;
  memcpy(a, b, n * 8);
  memcpy(c, b + n * 8, n * 8);
  const int rc = nnx__gate_test(kind, a, c, n, h, r, r + n, r + 2 * n);
  FILE *f = fopen(out, "wb");
  if (!f || rc) return 1;
  fwrite(r, 4, 3 * n, f);
  fclose(f);
  free(a); free(c); free(r); free(b);
  return 0;
}

/* T14 (1.4.0): the MLP activation kernel (mlp_act) on n doubles in rows of h -> out = y (n doubles), z (n floats) */
static int cmd_act(const char *in, int h, const char *out, int act) {
  size_t nb = 0;
  uint8_t *b = read_all(in, &nb);
  if (!b || nb % 8) return 1;
  const size_t n = nb / 8;
  double *x = (double *)malloc(n * 8 + 8), *y = (double *)malloc(n * 8 + 8);
  float *z = (float *)malloc(n * 4 + 4);
  if (!x || !y || !z) return 1;
  memcpy(x, b, n * 8);
  const int rc = nnx__mlp_act_test(act, x, n, h, y, z);
  FILE *f = fopen(out, "wb");
  if (!f || rc) return 1;
  fwrite(y, 8, n, f);
  fwrite(z, 4, n, f);
  fclose(f);
  free(x); free(y); free(z); free(b);
  return 0;
}

/* T12: one MLP layer through the production kernels (nnx__mlp_layer_test), any weights incl. NaN / Inf.
 * in.bin = int32 nin, nout, K, has_b; floats W (nout x nin), b (nout, if has_b), X (K x nin) -> out = the K x nout double sums
 * of modes 0, 1, 2, 3 (single-row kernel; block kernel with its own choice, union path, row path) one after the other */
static int cmd_mlplayer(const char *in, const char *out) {
  size_t nb = 0;
  uint8_t *b = read_all(in, &nb);
  if (!b || nb < 16) return 1;
  int32_t h[4];
  memcpy(h, b, 16);
  const int nin = h[0], nout = h[1], hasb = h[3];
  const size_t K = (size_t)h[2];
  const size_t need = 16 + 4 * ((size_t)nout * nin + (hasb ? (size_t)nout : 0) + K * nin);
  if (nin < 1 || nout < 1 || nb != need) return 1;
  float *W = (float *)malloc((size_t)nout * nin * 4), *bb = hasb ? (float *)malloc((size_t)nout * 4) : NULL, *X = (float *)malloc(K * nin * 4 + 4);
  double *Y = (double *)malloc(4 * K * nout * 8 + 8);
  if (!W || (hasb && !bb) || !X || !Y) return 1;
  size_t o = 16;
  memcpy(W, b + o, (size_t)nout * nin * 4); o += (size_t)nout * nin * 4;
  if (hasb) { memcpy(bb, b + o, (size_t)nout * 4); o += (size_t)nout * 4; }
  memcpy(X, b + o, K * nin * 4);
  int rc = 0;
  for (int mode = 0; mode < 4 && !rc; mode++) rc = nnx__mlp_layer_test(W, bb, nin, nout, X, K, mode, Y + (size_t)mode * K * nout);
  FILE *f = fopen(out, "wb");
  if (!f || rc) return 1;
  fwrite(Y, 8, 4 * K * nout, f);
  fclose(f);
  free(W); free(bb); free(X); free(Y); free(b);
  return 0;
}

/* T13: one attention head through the production code (nnx__attn_test), any values incl. NaN / Inf.
 * in.bin = records, each: int32 dh, n, R, self; f64 scale; floats Q (R x 3 dh), K (n x dh), V (n x dh) -> out = per record,
 * for mode 0 (row by row) then mode 1 (the forward passes' choice): dbg (R x (2 n + 4 + dh) doubles), out (R x dh floats) */
static int cmd_attn(const char *in, const char *out) {
  size_t nb = 0;
  uint8_t *b = read_all(in, &nb);
  if (!b) return 1;
  FILE *f = fopen(out, "wb");
  if (!f) return 1;
  size_t o = 0;
  int rc = 0;
  while (!rc && o < nb) {
    int32_t h[4];
    double sc;
    if (nb - o < 24) { rc = 1; break; }
    memcpy(h, b + o, 16);
    memcpy(&sc, b + o + 16, 8);
    o += 24;
    const int dh = h[0], n = h[1], R = h[2], self = h[3];
    if (dh < 1 || n < 1 || R < 0) { rc = 1; break; }
    const size_t nq = (size_t)R * 3 * dh, nk = (size_t)n * dh, need = 4 * (nq + 2 * nk);
    if (nb - o < need) { rc = 1; break; }
    float *Q = (float *)malloc(nq * 4 + 4), *K = (float *)malloc(nk * 4), *V = (float *)malloc(nk * 4), *y = (float *)malloc((size_t)R * dh * 4 + 4);
    const size_t dbs = 2 * (size_t)n + 4 + (size_t)dh;
    double *dbg = (double *)malloc((size_t)R * dbs * 8 + 8);
    if (!Q || !K || !V || !y || !dbg) { rc = 1; break; }
    memcpy(Q, b + o, nq * 4);
    memcpy(K, b + o + nq * 4, nk * 4);
    memcpy(V, b + o + nq * 4 + nk * 4, nk * 4);
    o += need;
    for (int mode = 0; mode < 2 && !rc; mode++) {
      rc = nnx__attn_test(dh, n, R, self, Q, K, V, sc, mode, dbg, y);
      fwrite(dbg, 8, (size_t)R * dbs, f);
      fwrite(y, 4, (size_t)R * dh, f);
    }
    free(Q); free(K); free(V); free(y); free(dbg);
  }
  fclose(f);
  free(b);
  return rc ? 1 : 0;
}

/* T18 (1.5.0): see the header comment; little-endian throughout (the arm64 / x86_64 hosts) */
static int cmd_norm(const char *in, const char *out) {
  size_t nb = 0;
  uint8_t *b = read_all(in, &nb);
  if (!b || nb < 8 || memcmp(b, "NNXNRM01", 8)) return 1;
  FILE *f = fopen(out, "wb");
  if (!f) return 1;
  size_t o = 8;
  int rc = 0;
  while (!rc && o < nb) {
    int32_t h[4];
    double eps;
    if (nb - o < 24) { rc = 1; break; }
    memcpy(h, b + o, 16);
    memcpy(&eps, b + o + 16, 8);
    o += 24;
    const int kind = h[0], rows = h[1], d = h[2], hb = h[3];
    if (rows < 0 || d < 1 || d > 65536 || (hb != 0 && hb != 1)) { rc = 1; break; }
    const size_t nx = (size_t)rows * d, need = 4 * nx + 8 * (size_t)d * (hb ? 2 : 1);
    if (nb - o < need) { rc = 1; break; }
    float *X = (float *)malloc(nx * 4 + 4), *Y = (float *)malloc(nx * 4 + 4);
    double *g = (double *)malloc((size_t)d * 8), *bb = hb ? (double *)malloc((size_t)d * 8) : NULL;
    double *st = (double *)malloc((size_t)rows * 16 + 16), *yd = (double *)malloc(nx * 8 + 8);
    if (!X || !Y || !g || (hb && !bb) || !st || !yd) { rc = 1; break; }
    memcpy(X, b + o, nx * 4);
    memcpy(g, b + o + nx * 4, (size_t)d * 8);
    if (hb) memcpy(bb, b + o + nx * 4 + (size_t)d * 8, (size_t)d * 8);
    o += need;
    rc = nnx__norm_test(kind, rows, d, X, g, bb, eps, Y, st, yd);
    if (!rc) {
      fwrite(st, 8, 2 * (size_t)rows, f);
      fwrite(yd, 8, nx, f);
      fwrite(Y, 4, nx, f);
    }
    free(X); free(Y); free(g); free(bb); free(st); free(yd);
  }
  fclose(f);
  free(b);
  return rc ? 1 : 0;
}

/* the default of tfm.ffn.kind in the compiled schema table */
static int cmd_schemadefault(void) {
  const nnx_stype *t = nnx_schema_tfm;
  for (int i = 0; i < t->n_fields; i++) {
    if (strcmp(t->fields[i].key, "ffn")) continue;
    const nnx_stype *f = t->fields[i].t;
    for (int k = 0; k < f->n_fields; k++)
      if (!strcmp(f->fields[k].key, "kind") && f->fields[k].def == NNX_DEF_STR) {
        printf("{\"ffnKind\":\"%s\",\"schemaSha256\":\"%s\"", f->fields[k].def_str, NNX_SCHEMA_SHA256);
        const nnx_stype *mt = nnx_schema_mlp; /* 1.4.0: the MLP act default and enum */
        for (int j = 0; j < mt->n_fields; j++)
          if (!strcmp(mt->fields[j].key, "act") && mt->fields[j].def == NNX_DEF_STR) {
            printf(",\"mlpAct\":\"%s\",\"mlpActs\":[", mt->fields[j].def_str);
            for (int e = 0; e < mt->fields[j].t->n_senum; e++) printf("%s\"%s\"", e ? "," : "", mt->fields[j].t->senum[e]);
            printf("]");
          }
        for (int j = 0; j < t->n_fields; j++) /* 1.5.0: the norm kinds and the kind-dependent norm.bias table */
          if (!strcmp(t->fields[j].key, "norm")) {
            const nnx_stype *nt = t->fields[j].t;
            for (int q = 0; q < nt->n_fields; q++)
              if (!strcmp(nt->fields[q].key, "kind")) {
                printf(",\"normKinds\":[");
                for (int e = 0; e < nt->fields[q].t->n_senum; e++) printf("%s\"%s\"", e ? "," : "", nt->fields[q].t->senum[e]);
                printf("]");
              }
          }
        printf(",\"normBiasDefault\":{\"layernorm\":%d,\"rmsnorm\":%d}", NNX_NORM_BIAS_DEFAULT_LAYERNORM, NNX_NORM_BIAS_DEFAULT_RMSNORM);
        printf(",\"normBiasOffRefused\":{\"layernorm\":%d,\"rmsnorm\":%d}", NNX_NORM_BIAS_OFF_REFUSED_LAYERNORM,
               NNX_NORM_BIAS_OFF_REFUSED_RMSNORM);
        printf("}\n");
        return 0;
      }
  }
  return 1;
}

int main(int argc, char **argv) {
  if (argc >= 2 && !strcmp(argv[1], "selftest")) {
    unsigned groups = 0;
    const int kp = nnx__kprobe(&groups);
    printf("{\"selftest\":%d,\"kprobe\":%d,\"kprobeGroups\":%u,\"flags\":%d,\"version\":\"%s\"}\n", nnx_selftest(), kp, groups, nnx_build_flags(),
           nnx_version());
    return 0;
  }
  if (argc >= 3 && !strcmp(argv[1], "run")) return cmd_run(argv[2]);
  if (argc >= 3 && !strcmp(argv[1], "t1")) return cmd_t1(argv[2], argc >= 4 ? argv[3] : NULL);
  if (argc >= 3 && !strcmp(argv[1], "loadmem")) return cmd_loadmem(argv[2]);
  if (argc >= 7 && !strcmp(argv[1], "threads")) return cmd_threads(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), atoi(argv[6]));
  if (argc >= 7 && !strcmp(argv[1], "bench")) return cmd_bench(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), atoi(argv[6]));
  if (argc >= 5 && !strcmp(argv[1], "apitest")) return cmd_apitest(argv[2], argv[3], argv[4]);
  if (argc >= 5 && !strcmp(argv[1], "gate")) {
    /* no kind = rswiglu (T10); any other word than rswiglu / qswiglu is a usage error, never a silent fallback */
    if (argc < 6 || !strcmp(argv[5], "rswiglu")) return cmd_gate(argv[2], atoi(argv[3]), argv[4], NNX_FFN_RSWIGLU);
    if (!strcmp(argv[5], "qswiglu")) return cmd_gate(argv[2], atoi(argv[3]), argv[4], NNX_FFN_QSWIGLU);
    fprintf(stderr, "nnx_test gate: unknown kind '%s' (rswiglu or qswiglu)\n", argv[5]);
    return 2;
  }
  if (argc >= 2 && !strcmp(argv[1], "schemadefault")) return cmd_schemadefault();
  if (argc >= 6 && !strcmp(argv[1], "act")) {
    const int act = !strcmp(argv[5], "relu") ? NNX_ACT_RELU : !strcmp(argv[5], "rsilu") ? NNX_ACT_RSILU : !strcmp(argv[5], "qsilu") ? NNX_ACT_QSILU
                  : !strcmp(argv[5], "tanh") ? NNX_ACT_TANH : -1;
    if (act < 0) { fprintf(stderr, "nnx_test act: unknown kind '%s' (relu, rsilu, qsilu or tanh)\n", argv[5]); return 2; }
    return cmd_act(argv[2], atoi(argv[3]), argv[4], act);
  }
  if (argc >= 4 && !strcmp(argv[1], "mlplayer")) return cmd_mlplayer(argv[2], argv[3]);
  if (argc >= 4 && !strcmp(argv[1], "attn")) return cmd_attn(argv[2], argv[3]);
  if (argc >= 4 && !strcmp(argv[1], "norm")) return cmd_norm(argv[2], argv[3]);
  fprintf(stderr, "usage: nnx_test selftest | run job.json | t1 cases_dir [locale] | loadmem list.bin | threads m.json in.f32 n contexts K | bench m.json in.f32 contexts K reps | gate in.f64 h out.f32 [rswiglu|qswiglu] | schemadefault | act in.f64 h out.bin relu|rsilu|qsilu|tanh | mlplayer in.bin out.f64 | attn in.bin out.bin | norm in.bin out.bin\n");
  return 2;
}
