/* nnx_spec.c -- validation of nnx-tfm configs (DESIGN.md §2.5 layers 1..3), canonical form, tensor layout (§2.6, §4.1), identity
 * text and modelId (§4.4). Same walk order, error codes and error paths as train/python/nnx_tfm/spec.py and js/tfm.js; the field
 * tables are c/nnx_schema.h (generated from common/spec/schema.json). */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "nnx_internal.h"
#include "nnx_schema.h"

/* ---------------------------------------------------------------- walker state, paths, errors */
typedef struct {
  nnx_arena *ar;
  nnx_error *err;
  char path[512];
  size_t plen;
  int code;
} wk;

static int wfail(wk *W, int code, const char *fmt, ...) {
  if (W->code) return W->code;
  W->code = code;
  if (W->err) {
    W->err->code = code;
    snprintf(W->err->path, sizeof W->err->path, "%s", W->path);
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(W->err->msg, sizeof W->err->msg, fmt, ap);
    va_end(ap);
  }
  return code;
}
/* fail at path + "." + key without changing the current path */
static size_t path_key(wk *W, const char *k, size_t kn) {
  const size_t old = W->plen;
  size_t p = W->plen;
  if (p && p + 1 < sizeof W->path) W->path[p++] = '.';
  for (size_t i = 0; i < kn && p + 1 < sizeof W->path; i++) W->path[p++] = k[i];
  W->path[p] = 0;
  W->plen = p;
  return old;
}
static size_t path_idx(wk *W, size_t i) {
  const size_t old = W->plen;
  char t[32];
  const int n = snprintf(t, sizeof t, "[%zu]", i);
  size_t p = W->plen;
  for (int q = 0; q < n && p + 1 < sizeof W->path; q++) W->path[p++] = t[q];
  W->path[p] = 0;
  W->plen = p;
  return old;
}
static void path_pop(wk *W, size_t old) {
  W->plen = old;
  W->path[old] = 0;
}
static int fail_at(wk *W, const char *path, int code, const char *fmt, ...) {
  if (W->code) return W->code;
  W->code = code;
  if (W->err) {
    W->err->code = code;
    snprintf(W->err->path, sizeof W->err->path, "%s", path);
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(W->err->msg, sizeof W->err->msg, fmt, ap);
    va_end(ap);
  }
  return code;
}

/* ---------------------------------------------------------------- patterns (common/spec/schema.json "patterns"; ASCII only) */
static int is_alpha(unsigned c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int is_digit(unsigned c) { return c >= '0' && c <= '9'; }
static int pat_ok(int pat, const char *s, size_t n) {
  const unsigned char *u = (const unsigned char *)s;
  switch (pat) {
    case NNX_PAT_NAME: /* ^[A-Za-z][A-Za-z0-9_]{0,63}$ */
      if (n < 1 || n > 64 || !is_alpha(u[0])) return 0;
      for (size_t i = 1; i < n; i++)
        if (!is_alpha(u[i]) && !is_digit(u[i]) && u[i] != '_') return 0;
      return 1;
    case NNX_PAT_SHA256: /* ^[0-9a-f]{64}$ */
      if (n != 64) return 0;
      for (size_t i = 0; i < n; i++)
        if (!is_digit(u[i]) && !(u[i] >= 'a' && u[i] <= 'f')) return 0;
      return 1;
    case NNX_PAT_FILE: /* ^(?!.*\.\.)[A-Za-z0-9._+=@,~-]{1,255}$ */
      if (n < 1 || n > 255) return 0;
      for (size_t i = 0; i < n; i++) {
        const unsigned c = u[i];
        if (!is_alpha(c) && !is_digit(c) && !strchr("._+=@,~-", (int)c)) return 0;
        if (c == '.' && i + 1 < n && u[i + 1] == '.') return 0;
        if (c == 0) return 0;
      }
      return 1;
    case NNX_PAT_BASE64: { /* ^[A-Za-z0-9+/]*={0,2}$ */
      size_t i = 0;
      while (i < n && (is_alpha(u[i]) || is_digit(u[i]) || u[i] == '+' || u[i] == '/')) i++;
      size_t pad = 0;
      while (i < n && u[i] == '=' && pad < 2) {
        i++;
        pad++;
      }
      return i == n;
    }
    default: return 1;
  }
}

/* ---------------------------------------------------------------- the walk (layers 1, 2) */
static int is_int_val(const nnx_jv *v) { return v && v->t == NNX_J_NUM && isfinite(v->u.num) && floor(v->u.num) == v->u.num; }
static int str_in(const nnx_jv *v, const char *const *list, int n) {
  for (int i = 0; i < n; i++)
    if (nnx_jstr_eq(v, list[i])) return 1;
  return 0;
}
static int has_key(const nnx_jv *obj, const char *k, size_t kn) {
  for (uint32_t i = 0; i < obj->n; i++)
    if (obj->u.o[i].kn == kn && memcmp(obj->u.o[i].k, k, kn) == 0) return 1;
  return 0;
}
static const nnx_jv *get_key(const nnx_jv *obj, const char *k) {
  const size_t kn = strlen(k);
  for (uint32_t i = 0; i < obj->n; i++)
    if (obj->u.o[i].kn == kn && memcmp(obj->u.o[i].k, k, kn) == 0) return &obj->u.o[i].v;
  return NULL;
}
static int walk_value(wk *W, const nnx_stype *st, const nnx_jv *v, nnx_jv *out);
static const nnx_jv EMPTY_OBJ = {NNX_J_OBJ, 0, {0}};

static int walk_object(wk *W, const nnx_stype *st, const nnx_jv *obj, nnx_jv *out) {
  if (obj->t != NNX_J_OBJ) return wfail(W, NNX_E_SCHEMA, "must be an object");
  if (st->open) {
    *out = *obj;
    return 0;
  }
  for (int r = 0; r < st->n_reserved; r++) {
    if (has_key(obj, st->reserved[r], strlen(st->reserved[r]))) {
      const size_t o = path_key(W, st->reserved[r], strlen(st->reserved[r]));
      wfail(W, NNX_E_UNSUPPORTED, "reserved for a later version");
      path_pop(W, o);
      return W->code;
    }
  }
  for (uint32_t i = 0; i < obj->n; i++) {
    const nnx_jm *m = &obj->u.o[i];
    int known = 0;
    for (int f = 0; f < st->n_fields && !known; f++) known = strlen(st->fields[f].key) == m->kn && memcmp(st->fields[f].key, m->k, m->kn) == 0;
    if (!known) {
      const size_t o = path_key(W, m->k, m->kn);
      wfail(W, NNX_E_SCHEMA, "unknown key");
      path_pop(W, o);
      return W->code;
    }
  }
  nnx_jm *mem = (nnx_jm *)nnx_arena_alloc(W->ar, (size_t)(st->n_fields ? st->n_fields : 1) * sizeof(nnx_jm));
  if (!mem) return wfail(W, NNX_E_NOMEM, "out of memory");
  uint32_t n = 0;
  for (int f = 0; f < st->n_fields; f++) {
    const nnx_sfield *F = &st->fields[f];
    const nnx_jv *v = get_key(obj, F->key);
    const size_t o = path_key(W, F->key, strlen(F->key));
    nnx_jv cv;
    memset(&cv, 0, sizeof cv);
    int have = 0;
    if (!v) {
      if (F->required) {
        wfail(W, NNX_E_SCHEMA, "missing");
        path_pop(W, o);
        return W->code;
      }
      switch (F->def) {
        case NNX_DEF_BOOL: cv.t = F->def_bool ? NNX_J_TRUE : NNX_J_FALSE; have = 1; break;
        case NNX_DEF_STR: cv.t = NNX_J_STR; cv.u.s = F->def_str; cv.n = (uint32_t)strlen(F->def_str); have = 1; break;
        case NNX_DEF_NUM: cv.t = NNX_J_NUM; cv.u.num = F->def_num; have = 1; break;
        case NNX_DEF_OBJ:
          if (walk_object(W, F->t, &EMPTY_OBJ, &cv)) {
            path_pop(W, o);
            return W->code;
          }
          have = 1;
          break;
        default: break;
      }
    } else {
      if (walk_value(W, F->t, v, &cv)) {
        path_pop(W, o);
        return W->code;
      }
      have = 1;
    }
    path_pop(W, o);
    if (have) {
      mem[n].k = F->key;
      mem[n].kn = (uint32_t)strlen(F->key);
      mem[n].v = cv;
      n++;
    }
  }
  out->t = NNX_J_OBJ;
  out->n = n;
  out->u.o = mem;
  return 0;
}

static int walk_value(wk *W, const nnx_stype *st, const nnx_jv *v, nnx_jv *out) {
  switch (st->type) {
    case NNX_ST_INT: {
      if (!is_int_val(v)) return wfail(W, NNX_E_SCHEMA, "must be an integer");
      const double x = v->u.num == 0 ? 0.0 : v->u.num;
      if (st->n_ienum) {
        int ok = 0;
        for (int i = 0; i < st->n_ienum && !ok; i++) ok = st->ienum[i] == x;
        if (!ok) return wfail(W, st->otherwise, "value %.17g not allowed", x);
      }
      if ((st->has_min && x < st->min) || (st->has_max && x > st->max))
        return wfail(W, NNX_E_VALUE, "must be in %.17g..%.17g, is %.17g", st->min, st->max, x);
      out->t = NNX_J_NUM;
      out->n = 0;
      out->u.num = x;
      return 0;
    }
    case NNX_ST_NUMBER:
      if (v->t != NNX_J_NUM) return wfail(W, NNX_E_SCHEMA, "must be a number");
      if (st->positive && !(v->u.num > 0 && v->u.num < INFINITY)) return wfail(W, NNX_E_VALUE, "must be a finite positive number");
      if (st->has_min && v->u.num < st->min) return wfail(W, NNX_E_VALUE, "must be >= %.17g, is %.17g", st->min, v->u.num);
      *out = *v;
      return 0;
    case NNX_ST_BOOL:
      if (v->t != NNX_J_TRUE && v->t != NNX_J_FALSE) return wfail(W, NNX_E_SCHEMA, "must be true or false");
      *out = *v;
      return 0;
    case NNX_ST_STRING:
      if (v->t != NNX_J_STR) return wfail(W, NNX_E_SCHEMA, "must be a string");
      if (st->pattern && !pat_ok(st->pattern, v->u.s, v->n)) return wfail(W, NNX_E_SCHEMA, "does not match the pattern");
      if (st->n_senum && !str_in(v, st->senum, st->n_senum)) {
        if (str_in(v, st->unsup, st->n_unsup)) return wfail(W, NNX_E_UNSUPPORTED, "not supported in v1");
        return wfail(W, st->otherwise, "not one of the allowed values");
      }
      *out = *v;
      return 0;
    case NNX_ST_ARRAY: {
      if (v->t != NNX_J_ARR) return wfail(W, NNX_E_SCHEMA, "must be an array");
      if ((st->has_min_items && v->n < st->min_items) || (st->has_max_items && v->n > st->max_items))
        return wfail(W, NNX_E_VALUE, "has %u items, allowed %.17g..%.17g", v->n, st->min_items, st->max_items);
      nnx_jv *a = NULL;
      if (v->n) {
        a = (nnx_jv *)nnx_arena_alloc(W->ar, (size_t)v->n * sizeof(nnx_jv));
        if (!a) return wfail(W, NNX_E_NOMEM, "out of memory");
      }
      for (uint32_t i = 0; i < v->n; i++) {
        const size_t o = path_idx(W, i);
        const int rc = walk_value(W, st->items, &v->u.a[i], &a[i]);
        path_pop(W, o);
        if (rc) return rc;
      }
      out->t = NNX_J_ARR;
      out->n = v->n;
      out->u.a = a;
      return 0;
    }
    case NNX_ST_INTPAIR: {
      if (v->t != NNX_J_ARR || v->n != 2 || !is_int_val(&v->u.a[0]) || !is_int_val(&v->u.a[1]))
        return wfail(W, NNX_E_SCHEMA, "must be an integer pair [a, b]");
      nnx_jv *a = (nnx_jv *)nnx_arena_alloc(W->ar, 2 * sizeof(nnx_jv));
      if (!a) return wfail(W, NNX_E_NOMEM, "out of memory");
      for (int k = 0; k < 2; k++) {
        a[k].t = NNX_J_NUM;
        a[k].n = 0;
        a[k].u.num = v->u.a[k].u.num == 0 ? 0.0 : v->u.a[k].u.num;
      }
      out->t = NNX_J_ARR;
      out->n = 2;
      out->u.a = a;
      return 0;
    }
    case NNX_ST_OBJECT: return walk_object(W, st, v, out);
    case NNX_ST_ANY: *out = *v; return 0;
    default: return wfail(W, NNX_E_UNSUPPORTED, "schema: unknown type");
  }
}

/* ---------------------------------------------------------------- canonical-tree helpers */
static const nnx_stype *field_type(const nnx_stype *st, const char *key) {
  for (int f = 0; f < st->n_fields; f++)
    if (strcmp(st->fields[f].key, key) == 0) return st->fields[f].t;
  return NULL;
}
static int field_pos(const nnx_stype *st, const char *key, size_t kn) {
  for (int f = 0; f < st->n_fields; f++)
    if (strlen(st->fields[f].key) == kn && memcmp(st->fields[f].key, key, kn) == 0) return f;
  return 1 << 30;
}
/* insert key = number into a canonical object (capacity n_fields) at its schema position */
static void canon_insert_num(nnx_jv *obj, const nnx_stype *st, const char *key, double v) {
  const int pos = field_pos(st, key, strlen(key));
  uint32_t at = 0;
  while (at < obj->n && field_pos(st, obj->u.o[at].k, obj->u.o[at].kn) < pos) at++;
  memmove(obj->u.o + at + 1, obj->u.o + at, (obj->n - at) * sizeof(nnx_jm));
  obj->u.o[at].k = key;
  obj->u.o[at].kn = (uint32_t)strlen(key);
  obj->u.o[at].v.t = NNX_J_NUM;
  obj->u.o[at].v.n = 0;
  obj->u.o[at].v.u.num = v;
  obj->n++;
}
static nnx_jv *cget(nnx_jv *obj, const char *k) { return (nnx_jv *)nnx_jget(obj, k); }
/* remove key from a canonical object (1.5.0: norm.bias at its kind's default) */
static void canon_remove(nnx_jv *obj, const char *key) {
  const size_t kn = strlen(key);
  for (uint32_t i = 0; i < obj->n; i++)
    if (obj->u.o[i].kn == kn && memcmp(obj->u.o[i].k, key, kn) == 0) {
      memmove(obj->u.o + i, obj->u.o + i + 1, (obj->n - i - 1) * sizeof(nnx_jm));
      obj->n--;
      return;
    }
}
static int cint(const nnx_jv *obj, const char *k) {
  const nnx_jv *v = nnx_jget(obj, k);
  return v ? (int)v->u.num : 0;
}
static int cbool(const nnx_jv *obj, const char *k) {
  const nnx_jv *v = nnx_jget(obj, k);
  return v && v->t == NNX_J_TRUE;
}

/* ---------------------------------------------------------------- layer 3 (cross-field rules), transformer */
typedef struct {
  const char *s;
  uint32_t n;
  int idx;
} nref;
static int nref_cmp(const void *a, const void *b) {
  const nref *x = (const nref *)a, *y = (const nref *)b;
  const uint32_t m = x->n < y->n ? x->n : y->n;
  const int c = memcmp(x->s, y->s, m);
  if (c) return c;
  if (x->n != y->n) return x->n < y->n ? -1 : 1;
  return x->idx < y->idx ? -1 : x->idx > y->idx;
}
/* first index (in array order) whose name already appeared before, or -1 */
static int first_dup(nref *r, int n) {
  qsort(r, (size_t)n, sizeof *r, nref_cmp);
  int best = -1;
  for (int i = 1; i < n; i++)
    if (r[i].n == r[i - 1].n && memcmp(r[i].s, r[i - 1].s, r[i].n) == 0 && (i < 2 || !(r[i - 2].n == r[i].n && memcmp(r[i - 2].s, r[i].s, r[i].n) == 0)))
      if (best < 0 || r[i].idx < best) best = r[i].idx; /* second occurrence of each group */
  return best;
}
static int find_name(const nref *sorted, int n, const char *s, uint32_t sn) {
  int lo = 0, hi = n - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) / 2;
    const uint32_t m = sorted[mid].n < sn ? sorted[mid].n : sn;
    int c = memcmp(sorted[mid].s, s, m);
    if (!c) c = sorted[mid].n < sn ? -1 : sorted[mid].n > sn ? 1 : 0;
    if (!c) return sorted[mid].idx;
    if (c < 0) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}

static int finish_tfm(wk *W, nnx_config *c) {
  nnx_jv *cn = c->canon;
  nnx_jv *P = cget(cn, "projections"), *T = cget(cn, "tokens"), *A = cget(cn, "attention"), *Fo = cget(cn, "ffn");
  nnx_jv *O = cget(cn, "outputs"), *I = cget(cn, "inputs"), *Wt = cget(cn, "weights");
  nnx_jv *TC = cget(T, "ctx"), *TK = cget(T, "cand");
  const int np = (int)P->n, C = (int)TC->n, nt = C + (TK ? 1 : 0);
  char pb[200];
  /* 7. duplicate projection / token names, unknown projections */
  nref *pr = (nref *)nnx_arena_alloc(W->ar, (size_t)np * sizeof(nref));
  nref *tr = (nref *)nnx_arena_alloc(W->ar, (size_t)nt * sizeof(nref));
  if (!pr || !tr) return wfail(W, NNX_E_NOMEM, "out of memory");
  for (int i = 0; i < np; i++) {
    const nnx_jv *nm = nnx_jget(&P->u.a[i], "name");
    pr[i].s = nm->u.s;
    pr[i].n = nm->n;
    pr[i].idx = i;
  }
  int d = first_dup(pr, np);
  if (d >= 0) {
    snprintf(pb, sizeof pb, "projections[%d].name", d);
    return fail_at(W, pb, NNX_E_SCHEMA, "duplicate projection name");
  }
  for (int i = 0; i < nt; i++) {
    const nnx_jv *tk = i < C ? &TC->u.a[i] : TK;
    const nnx_jv *nm = nnx_jget(tk, "name");
    tr[i].s = nm->u.s;
    tr[i].n = nm->n;
    tr[i].idx = i;
  }
  d = first_dup(tr, nt);
  if (d >= 0) {
    if (d < C) snprintf(pb, sizeof pb, "tokens.ctx[%d].name", d);
    else snprintf(pb, sizeof pb, "tokens.cand.name");
    return fail_at(W, pb, NNX_E_SCHEMA, "duplicate token name");
  }
  /* pr is sorted by name now (first_dup sorted it), names unique: binary search */
  int *pidx = (int *)nnx_arena_alloc(W->ar, (size_t)nt * 16 * sizeof(int) + 16);
  if (!pidx) return wfail(W, NNX_E_NOMEM, "out of memory");
  for (int i = 0; i < nt; i++) {
    const nnx_jv *tk = i < C ? &TC->u.a[i] : TK;
    const nnx_jv *parts = nnx_jget(tk, "parts");
    for (uint32_t k = 0; k < parts->n; k++) {
      const nnx_jv *pj = nnx_jget(&parts->u.a[k], "proj");
      const int q = find_name(pr, np, pj->u.s, pj->n);
      if (q < 0) {
        if (i < C) snprintf(pb, sizeof pb, "tokens.ctx[%d].parts[%u].proj", i, k);
        else snprintf(pb, sizeof pb, "tokens.cand.parts[%u].proj", k);
        return fail_at(W, pb, NNX_E_SCHEMA, "no projection with this name");
      }
      pidx[i * 16 + (int)k] = q;
    }
  }
  /* 8. headDim */
  const nnx_stype *tfm = nnx_schema_tfm;
  const int D = cint(cn, "d"), H = cint(A, "heads");
  if (!nnx_jget(A, "headDim")) {
    if (D % H != 0) return fail_at(W, "attention.headDim", NNX_E_SCHEMA, "required when d is not a multiple of heads");
    canon_insert_num(A, field_type(tfm, "attention"), "headDim", (double)(D / H));
  }
  /* 9. tokens.cand / outputs.cand / inputs.cand together; outputs.ctx without candidates */
  const int hasT = TK != NULL, hasO = nnx_jget(O, "cand") != NULL, hasI = nnx_jget(I, "cand") != NULL;
  if (hasT != hasO || hasT != hasI)
    return fail_at(W, hasT ? (hasO ? "inputs.cand" : "outputs.cand") : "tokens.cand", NNX_E_SCHEMA,
                   "tokens.cand, outputs.cand and inputs.cand must all be present or all absent");
  if (!hasT && !nnx_jget(O, "ctx")) return fail_at(W, "outputs.ctx", NNX_E_SCHEMA, "a model without candidates needs outputs.ctx");
  /* 10. weights.file xor weights.base64 */
  if ((nnx_jget(Wt, "file") != NULL) == (nnx_jget(Wt, "base64") != NULL))
    return fail_at(W, "weights", NNX_E_SCHEMA, "exactly one of weights.file and weights.base64");
  /* 11. heads * headDim */
  const int dh = cint(A, "headDim");
  if ((int64_t)H * dh > NNX_LIM_HEADS_TIMES_HEADDIM) return fail_at(W, "attention.headDim", NNX_E_VALUE, "heads * headDim > 16384");
  if (!nnx_jget(Fo, "hidden")) {
    const int relu = nnx_jstr_eq(nnx_jget(Fo, "kind"), "relu");
    canon_insert_num(Fo, field_type(tfm, "ffn"), "hidden", (double)(relu ? 2 * D : (4 * D + 1) / 3));
  }
  /* 12. cols; 13. unused projections */
  const int ctxDim = cint(I, "ctx"), candDim = hasI ? cint(I, "cand") : 0;
  uint8_t *used = (uint8_t *)nnx_arena_alloc(W->ar, (size_t)np + 1);
  if (!used) return wfail(W, NNX_E_NOMEM, "out of memory");
  memset(used, 0, (size_t)np + 1);
  int nrng = 0;
  for (int i = 0; i < nt; i++) {
    const nnx_jv *tk = i < C ? &TC->u.a[i] : TK;
    const nnx_jv *parts = nnx_jget(tk, "parts");
    const double dim = i < C ? ctxDim : candDim;
    for (uint32_t k = 0; k < parts->n; k++) {
      const nnx_jv *cols = nnx_jget(&parts->u.a[k], "cols");
      double w = 0;
      for (uint32_t r = 0; r < cols->n; r++) {
        const double a = cols->u.a[r].u.a[0].u.num, b = cols->u.a[r].u.a[1].u.num;
        if (a < 0 || a >= b || b > dim) {
          if (i < C) snprintf(pb, sizeof pb, "tokens.ctx[%d].parts[%u].cols[%u]", i, k, r);
          else snprintf(pb, sizeof pb, "tokens.cand.parts[%u].cols[%u]", k, r);
          return fail_at(W, pb, NNX_E_VALUE, "[a, b] must have 0 <= a < b <= %.17g", dim);
        }
        w += b - a;
      }
      nrng += (int)cols->n;
      const int q = pidx[i * 16 + (int)k];
      if (w != nnx_jget(&P->u.a[q], "in")->u.num) {
        if (i < C) snprintf(pb, sizeof pb, "tokens.ctx[%d].parts[%u].cols", i, k);
        else snprintf(pb, sizeof pb, "tokens.cand.parts[%u].cols", k);
        return fail_at(W, pb, NNX_E_VALUE, "width %.17g != the projection's in", w);
      }
      used[q] = 1;
    }
  }
  for (int i = 0; i < np; i++)
    if (!used[i]) {
      snprintf(pb, sizeof pb, "projections[%d]", i);
      return fail_at(W, pb, NNX_E_VALUE, "projection never used");
    }
  /* 14. tokens without parts */
  const int typeEmb = cbool(cn, "typeEmbedding");
  for (int i = 0; i < nt; i++) {
    const nnx_jv *tk = i < C ? &TC->u.a[i] : TK;
    if (nnx_jget(tk, "parts")->n) continue;
    if (i >= C) return fail_at(W, "tokens.cand.parts", NNX_E_VALUE, "the candidate token needs at least one part");
    if (!typeEmb) {
      snprintf(pb, sizeof pb, "tokens.ctx[%d].parts", i);
      return fail_at(W, pb, NNX_E_VALUE, "a token without parts needs typeEmbedding");
    }
  }
  /* 15. norm.bias (1.5.0): a refused value, then a value equal to the kind's default leaves the canonical form */
  {
    nnx_jv *Nm = cget(cn, "norm");
    const nnx_jv *nb = nnx_jget(Nm, "bias");
    const int rms = nnx_jstr_eq(nnx_jget(Nm, "kind"), "rmsnorm"); /* layer 2: "layernorm" or "rmsnorm" */
    const int def = rms ? NNX_NORM_BIAS_DEFAULT_RMSNORM : NNX_NORM_BIAS_DEFAULT_LAYERNORM;
    int bias = def;
    if (nb) {
      bias = nb->t == NNX_J_TRUE;
      if (!bias && (rms ? NNX_NORM_BIAS_OFF_REFUSED_RMSNORM : NNX_NORM_BIAS_OFF_REFUSED_LAYERNORM))
        return fail_at(W, "norm.bias", NNX_E_UNSUPPORTED, "layernorm with bias false is not supported");
      if (bias == def) canon_remove(Nm, "bias");
    }
    c->norm_kind = rms ? NNX_NORM_RMSNORM : NNX_NORM_LAYERNORM;
    c->norm_bias = bias;
  }
  /* typed copy */
  c->d = D;
  c->L = cint(cn, "layers");
  c->H = H;
  c->dh = dh;
  c->HD = H * dh;
  {
    const nnx_jv *fk = nnx_jget(Fo, "kind");
    /* fk is one of the schema's enum values (layer 2), filled in from the schema's default when absent (common/spec/schema.json:
     * nnx_schema.h); every value is mapped by name, there is no fall-through default here */
    c->ffn = nnx_jstr_eq(fk, "relu") ? NNX_FFN_RELU : nnx_jstr_eq(fk, "swiglu") ? NNX_FFN_SWIGLU : nnx_jstr_eq(fk, "rswiglu") ? NNX_FFN_RSWIGLU
           : nnx_jstr_eq(fk, "qswiglu") ? NNX_FFN_QSWIGLU : -1;
    if (c->ffn < 0) return fail_at(W, "ffn.kind", NNX_E_VALUE, "unknown FFN kind"); /* unreachable after layer 2 */
  }
  c->h = cint(Fo, "hidden");
  c->g = c->ffn == NNX_FFN_RELU ? 1 : 2;
  c->ffn_bias = cbool(Fo, "bias");
  c->attn_bias = cbool(A, "bias");
  c->type_emb = typeEmb;
  c->eps = nnx_jget(cget(cn, "norm"), "eps")->u.num;
  c->ctx_dim = ctxDim;
  c->cand_dim = candDim;
  c->has_cand = hasT;
  c->C = C;
  if (hasO) {
    const nnx_jv *oc = nnx_jget(O, "cand");
    c->n_cand = cint(oc, "n");
    c->pooled = cbool(oc, "pooled");
  }
  if (nnx_jget(O, "ctx")) c->n_ctx = cint(nnx_jget(O, "ctx"), "n");
  c->nproj = np;
  c->proj = (nnx_cproj *)nnx_arena_alloc(W->ar, (size_t)np * sizeof(nnx_cproj));
  c->ctx = (nnx_ctok *)nnx_arena_alloc(W->ar, (size_t)C * sizeof(nnx_ctok));
  c->rng = (int32_t *)nnx_arena_alloc(W->ar, (size_t)(2 * nrng + 2) * sizeof(int32_t));
  if (!c->proj || !c->ctx || !c->rng) return wfail(W, NNX_E_NOMEM, "out of memory");
  for (int i = 0; i < np; i++) {
    const nnx_jv *pj = &P->u.a[i];
    c->proj[i].name = nnx_jget(pj, "name")->u.s;
    c->proj[i].nlen = nnx_jget(pj, "name")->n;
    c->proj[i].in = cint(pj, "in");
    c->proj[i].bias = cbool(pj, "bias");
  }
  int ro = 0;
  for (int i = 0; i < nt; i++) {
    const nnx_jv *tk = i < C ? &TC->u.a[i] : TK;
    nnx_ctok *t = i < C ? &c->ctx[i] : &c->cand;
    const nnx_jv *parts = nnx_jget(tk, "parts");
    t->name = nnx_jget(tk, "name")->u.s;
    t->nlen = nnx_jget(tk, "name")->n;
    t->np = (int)parts->n;
    t->parts = (nnx_cpart *)nnx_arena_alloc(W->ar, (size_t)(t->np ? t->np : 1) * sizeof(nnx_cpart));
    if (!t->parts) return wfail(W, NNX_E_NOMEM, "out of memory");
    for (int k = 0; k < t->np; k++) {
      const nnx_jv *cols = nnx_jget(&parts->u.a[k], "cols");
      nnx_cpart *pt = &t->parts[k];
      pt->proj = pidx[i * 16 + k];
      pt->width = c->proj[pt->proj].in;
      pt->rr.nr = (int32_t)cols->n;
      pt->rr.off = ro;
      for (uint32_t r = 0; r < cols->n; r++) {
        c->rng[2 * ro] = (int32_t)cols->u.a[r].u.a[0].u.num;
        c->rng[2 * ro + 1] = (int32_t)cols->u.a[r].u.a[1].u.num;
        ro++;
      }
    }
  }
  c->nrng = ro;
  return 0;
}

static int finish_mlp(wk *W, nnx_config *c) {
  const nnx_jv *cn = c->canon, *Wt = nnx_jget(cn, "weights");
  if ((nnx_jget(Wt, "file") != NULL) == (nnx_jget(Wt, "base64") != NULL))
    return fail_at(W, "weights", NNX_E_SCHEMA, "exactly one of weights.file and weights.base64");
  const nnx_jv *hid = nnx_jget(cn, "hidden");
  c->m_in = cint(nnx_jget(cn, "inputs"), "x");
  c->m_nh = (int)hid->n;
  c->m_hid = (int *)nnx_arena_alloc(W->ar, (size_t)(c->m_nh + 1) * sizeof(int));
  if (!c->m_hid) return wfail(W, NNX_E_NOMEM, "out of memory");
  for (int i = 0; i < c->m_nh; i++) c->m_hid[i] = (int)hid->u.a[i].u.num;
  /* act is one of the schema's enum values (layer 2), filled in from the schema's default when absent; every value is mapped by
   * name (1.6.0: tanh), there is no fall-through default here */
  const nnx_jv *act = nnx_jget(cn, "act");
  c->m_act = nnx_jstr_eq(act, "relu") ? NNX_ACT_RELU : nnx_jstr_eq(act, "rsilu") ? NNX_ACT_RSILU : nnx_jstr_eq(act, "qsilu") ? NNX_ACT_QSILU
           : nnx_jstr_eq(act, "tanh") ? NNX_ACT_TANH : -1;
  if (c->m_act < 0) return fail_at(W, "act", NNX_E_VALUE, "unknown MLP activation"); /* unreachable after layer 2 */
  c->m_bias = cbool(cn, "bias");
  c->m_out = cint(nnx_jget(cn, "outputs"), "n");
  return 0;
}

/* ---------------------------------------------------------------- layout (§2.6, §4.1) */
static int lt_add(wk *W, nnx_config *c, int *cap, const char *name, int nshape, int64_t s0, int64_t s1) {
  if (c->nt == *cap) {
    const int nc = *cap ? 2 * *cap : 64;
    nnx_ltensor *n = (nnx_ltensor *)nnx_arena_alloc(W->ar, (size_t)nc * sizeof(nnx_ltensor));
    if (!n) return wfail(W, NNX_E_NOMEM, "out of memory");
    if (c->nt) memcpy(n, c->lt, (size_t)c->nt * sizeof(nnx_ltensor));
    c->lt = n;
    *cap = nc;
  }
  nnx_ltensor *t = &c->lt[c->nt++];
  snprintf(t->name, sizeof t->name, "%s", name);
  t->nshape = nshape;
  t->shape[0] = s0;
  t->shape[1] = nshape > 1 ? s1 : 0;
  t->numel = nshape > 1 ? s0 * s1 : s0;
  return 0;
}
static int layout(wk *W, nnx_config *c) {
  int cap = 0;
  char nm[128];
  c->nt = 0;
#define ADD1(n, a) do { if (lt_add(W, c, &cap, (n), 1, (a), 0)) return W->code; } while (0)
#define ADD2(n, a, b) do { if (lt_add(W, c, &cap, (n), 2, (a), (b))) return W->code; } while (0)
  if (c->kind == NNX_KIND_TFM) {
    const int64_t d = c->d, HD = c->HD, g = c->g, h = c->h;
    for (int p = 0; p < c->nproj; p++) {
      snprintf(nm, sizeof nm, "proj.%.*s.weight", (int)c->proj[p].nlen, c->proj[p].name);
      ADD2(nm, d, c->proj[p].in);
      if (c->proj[p].bias) {
        snprintf(nm, sizeof nm, "proj.%.*s.bias", (int)c->proj[p].nlen, c->proj[p].name);
        ADD1(nm, d);
      }
    }
    if (c->type_emb) {
      ADD2("type_emb.ctx", c->C, d);
      if (c->has_cand) ADD2("type_emb.cand", 1, d);
    }
    for (int l = 0; l < c->L; l++) {
#define B(s) (snprintf(nm, sizeof nm, "blocks.%d.%s", l, s), nm)
      ADD1(B("ln1.weight"), d);
      if (c->norm_bias) ADD1(B("ln1.bias"), d);
      ADD2(B("attn.qkv.weight"), 3 * HD, d);
      if (c->attn_bias) ADD1(B("attn.qkv.bias"), 3 * HD);
      ADD2(B("attn.proj.weight"), d, HD);
      if (c->attn_bias) ADD1(B("attn.proj.bias"), d);
      ADD1(B("ln2.weight"), d);
      if (c->norm_bias) ADD1(B("ln2.bias"), d);
      ADD2(B("ffn.ff1.weight"), g * h, d);
      if (c->ffn_bias) ADD1(B("ffn.ff1.bias"), g * h);
      ADD2(B("ffn.ff2.weight"), d, h);
      if (c->ffn_bias) ADD1(B("ffn.ff2.bias"), d);
#undef B
    }
    ADD1("lnf.weight", d);
    if (c->norm_bias) ADD1("lnf.bias", d);
    if (c->has_cand) {
      ADD2("head.cand.weight", c->n_cand, d);
      if (c->pooled) ADD2("head.cand.pool_weight", c->n_cand, d);
      ADD1("head.cand.bias", c->n_cand);
    }
    if (c->n_ctx) {
      ADD2("head.ctx.weight", c->n_ctx, d);
      ADD1("head.ctx.bias", c->n_ctx);
    }
  } else {
    int64_t prev = c->m_in;
    for (int l = 0; l <= c->m_nh; l++) {
      const int64_t nx = l < c->m_nh ? c->m_hid[l] : c->m_out;
      snprintf(nm, sizeof nm, "mlp.%d.weight", l);
      ADD2(nm, nx, prev);
      if (c->m_bias) {
        snprintf(nm, sizeof nm, "mlp.%d.bias", l);
        ADD1(nm, nx);
      }
      prev = nx;
    }
  }
#undef ADD1
#undef ADD2
  uint64_t off = 0, params = 0;
  for (int i = 0; i < c->nt; i++) {
    c->lt[i].offset = (int64_t)off;
    off = (off + 4 * (uint64_t)c->lt[i].numel + 63) / 64 * 64;
    params += (uint64_t)c->lt[i].numel;
  }
  c->bytes = off;
  c->params = params;
  c->cache_bytes = 0;
  if (c->kind == NNX_KIND_TFM && c->has_cand)
    c->cache_bytes = 32 + (c->pooled ? 8 * (uint64_t)c->n_cand : 0) + (uint64_t)c->L * 2 * (uint64_t)c->C * (uint64_t)c->HD * 4;
  return 0;
}
int nnx_tensor_index(const nnx_config *c, const char *name) {
  for (int i = 0; i < c->nt; i++)
    if (strcmp(c->lt[i].name, name) == 0) return i;
  return -1;
}

/* ---------------------------------------------------------------- nnx_parse */
int nnx_parse(const char *json, size_t len, nnx_config **out, nnx_error *err) {
  if (err) {
    err->code = 0;
    err->path[0] = 0;
    err->msg[0] = 0;
  }
  if (!out) {
    nnx_set_err(err, NNX_E_ARG, "", "out is NULL");
    return NNX_E_ARG;
  }
  *out = NULL;
  if (!json && len) {
    nnx_set_err(err, NNX_E_ARG, "", "json is NULL");
    return NNX_E_ARG;
  }
  nnx_config *c = (nnx_config *)calloc(1, sizeof(nnx_config));
  if (!c) {
    nnx_set_err(err, NNX_E_NOMEM, "", "out of memory");
    return NNX_E_NOMEM;
  }
  wk W;
  memset(&W, 0, sizeof W);
  W.ar = &c->ar;
  W.err = err;
  char msg[200];
  int rc = nnx_json_parse(&c->ar, json ? json : "", len, &c->root, msg, sizeof msg);
  if (rc) {
    nnx_set_err(err, rc, "", "%s", msg);
    nnx_config_free(c);
    return rc;
  }
  const nnx_jv *r = c->root;
  /* layer 1: header */
  if (r->t != NNX_J_OBJ) rc = fail_at(&W, "", NNX_E_FORMAT, "not a JSON object");
  const nnx_jv *fm = rc ? NULL : get_key(r, "format");
  if (!rc && !nnx_jstr_eq(fm, NNX_SCHEMA_FORMAT)) rc = fail_at(&W, "format", NNX_E_FORMAT, "format must be \"nnx-tfm\"");
  if (!rc) {
    const nnx_jv *v = get_key(r, "version");
    if (!v) rc = fail_at(&W, "version", NNX_E_SCHEMA, "missing");
    else if (!is_int_val(v)) rc = fail_at(&W, "version", NNX_E_SCHEMA, "must be an integer");
    else if (v->u.num != NNX_SCHEMA_VERSION) rc = fail_at(&W, "version", NNX_E_VERSION, "format version %.17g (this reader knows 1)", v->u.num);
  }
  if (!rc) {
    const nnx_jv *k = get_key(r, "kind");
    if (!k) rc = fail_at(&W, "kind", NNX_E_SCHEMA, "missing");
    else if (nnx_jstr_eq(k, "tfm")) c->kind = NNX_KIND_TFM;
    else if (nnx_jstr_eq(k, "mlp")) c->kind = NNX_KIND_MLP;
    else rc = fail_at(&W, "kind", NNX_E_SCHEMA, "unknown kind");
  }
  /* layer 2: the field tables */
  if (!rc) {
    c->canon = (nnx_jv *)nnx_arena_alloc(&c->ar, sizeof(nnx_jv));
    if (!c->canon) rc = fail_at(&W, "", NNX_E_NOMEM, "out of memory");
    else rc = walk_object(&W, c->kind == NNX_KIND_TFM ? nnx_schema_tfm : nnx_schema_mlp, r, c->canon);
  }
  /* layer 3 */
  if (!rc) rc = c->kind == NNX_KIND_TFM ? finish_tfm(&W, c) : finish_mlp(&W, c);
  if (!rc) rc = layout(&W, c);
  if (!rc) {
    const nnx_jv *Wt = nnx_jget(c->canon, "weights");
    if (c->params > NNX_LIM_PARAMS) rc = fail_at(&W, "", NNX_E_VALUE, "%llu parameters > 2^28", (unsigned long long)c->params);
    else if (c->cache_bytes > NNX_LIM_CACHE_BYTES) rc = fail_at(&W, "", NNX_E_VALUE, "KV cache %llu bytes > 2^30", (unsigned long long)c->cache_bytes);
    else if (nnx_jget(Wt, "base64") && c->bytes > NNX_LIM_BASE64_BYTES) rc = fail_at(&W, "weights.base64", NNX_E_VALUE, "embedded weights larger than 256 MiB");
  }
  if (!rc) {
    const nnx_jv *Wt = nnx_jget(c->canon, "weights"), *f = nnx_jget(Wt, "file"), *b = nnx_jget(Wt, "base64");
    c->has_file = f != NULL;
    if (f) {
      c->file = f->u.s;
      c->file_len = f->n;
    }
    if (b) {
      c->b64 = b->u.s;
      c->b64_len = b->n;
    }
    c->w_bytes = nnx_jget(Wt, "bytes")->u.num;
    memcpy(c->w_sha, nnx_jget(Wt, "sha256")->u.s, 64);
    c->w_sha[64] = 0;
    c->w_tensors = nnx_jget(Wt, "tensors");
  }
  if (rc) {
    if (c->ar.oom && err && err->code != NNX_E_NOMEM) nnx_set_err(err, NNX_E_NOMEM, "", "out of memory");
    nnx_config_free(c);
    return rc;
  }
  *out = c;
  return NNX_OK;
}

void nnx_config_free(nnx_config *cfg) {
  if (!cfg) return;
  nnx_arena_free(&cfg->ar);
  free(cfg);
}

/* ---------------------------------------------------------------- canonical text, identity, modelId */
static size_t sb_out(nnx_sbuf *b, char *buf, size_t len) {
  if (b->cap == (size_t)-1) return 0; /* out of memory while writing */
  if (buf && len) {
    const size_t k = b->n < len - 1 ? b->n : len - 1;
    if (k) memcpy(buf, b->buf, k);
    buf[k] = 0;
  }
  const size_t n = b->n;
  free(b->buf);
  return n;
}
size_t nnx_config_canonical(const nnx_config *cfg, char *buf, size_t len) {
  nnx_sbuf b = {0};
  if (!cfg || !cfg->canon) return 0;
  nnx_json_write_value(&b, cfg->canon);
  return sb_out(&b, buf, len);
}
/* identity value: integers in decimal, norm.eps as "f64:<16 hex>" (bit pattern), strings JSON-escaped (ASCII) */
static void ident_value(nnx_sbuf *b, const nnx_jv *v, int is_eps) {
  switch (v->t) {
    case NNX_J_NUM:
      if (is_eps) {
        uint64_t bits;
        uint8_t be[8];
        char hx[17], t[32];
        memcpy(&bits, &v->u.num, 8);
        for (int i = 0; i < 8; i++) be[i] = (uint8_t)(bits >> (56 - 8 * i));
        nnx_hex(be, 8, hx);
        const int n = snprintf(t, sizeof t, "\"f64:%s\"", hx);
        nnx_sb_puts(b, t, (size_t)n);
      } else {
        nnx_json_write_value(b, v); /* integer: decimal */
      }
      break;
    case NNX_J_ARR:
      nnx_sb_putc(b, '[');
      for (uint32_t i = 0; i < v->n; i++) {
        if (i) nnx_sb_putc(b, ',');
        ident_value(b, &v->u.a[i], 0);
      }
      nnx_sb_putc(b, ']');
      break;
    case NNX_J_OBJ:
      nnx_sb_putc(b, '{');
      for (uint32_t i = 0; i < v->n; i++) {
        if (i) nnx_sb_putc(b, ',');
        nnx_json_write_string(b, v->u.o[i].k, v->u.o[i].kn);
        nnx_sb_putc(b, ':');
        ident_value(b, &v->u.o[i].v, 0);
      }
      nnx_sb_putc(b, '}');
      break;
    default: nnx_json_write_value(b, v); break;
  }
}
int nnx_identity(const nnx_config *c, nnx_sbuf *b) {
  const nnx_jv *cn = c->canon;
  nnx_sb_putc(b, '{');
  int first = 1;
  for (uint32_t i = 0; i < cn->n; i++) {
    const nnx_jm *m = &cn->u.o[i];
    if ((m->kn == 4 && !memcmp(m->k, "name", 4)) || (m->kn == 4 && !memcmp(m->k, "meta", 4)) || (m->kn == 3 && !memcmp(m->k, "app", 3)) ||
        (m->kn == 7 && !memcmp(m->k, "weights", 7)))
      continue;
    if (!first) nnx_sb_putc(b, ',');
    first = 0;
    nnx_json_write_string(b, m->k, m->kn);
    nnx_sb_putc(b, ':');
    if (m->kn == 4 && !memcmp(m->k, "norm", 4) && m->v.t == NNX_J_OBJ) {
      nnx_sb_putc(b, '{');
      for (uint32_t j = 0; j < m->v.n; j++) {
        const nnx_jm *q = &m->v.u.o[j];
        if (j) nnx_sb_putc(b, ',');
        nnx_json_write_string(b, q->k, q->kn);
        nnx_sb_putc(b, ':');
        ident_value(b, &q->v, q->kn == 3 && !memcmp(q->k, "eps", 3));
      }
      nnx_sb_putc(b, '}');
    } else {
      ident_value(b, &m->v, 0);
    }
  }
  nnx_sb_putc(b, '}');
  return b->cap == (size_t)-1 ? NNX_E_NOMEM : 0;
}
size_t nnx_config_identity(const nnx_config *cfg, char *buf, size_t len) {
  nnx_sbuf b = {0};
  if (!cfg || !cfg->canon) return 0;
  nnx_identity(cfg, &b);
  return sb_out(&b, buf, len);
}
void nnx_model_id(const nnx_config *c, const char *bin_sha_hex, char out_hex[65]) {
  nnx_sbuf b = {0};
  nnx_identity(c, &b);
  nnx_sb_putc(&b, '\n');
  nnx_sb_puts(&b, bin_sha_hex, 64);
  if (b.cap == (size_t)-1) {
    memset(out_hex, '0', 64);
    out_hex[64] = 0;
    return;
  }
  nnx_sha256_hex(b.buf, b.n, out_hex);
  free(b.buf);
}
