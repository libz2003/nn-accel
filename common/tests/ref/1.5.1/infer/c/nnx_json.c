/* nnx_json.c -- strict JSON (RFC 8259) for nnx-tfm configs: DESIGN.md §2.5 layer 0, F5, F9.
 *   - text <= 512 MiB, no BOM, valid UTF-8 (strict: no overlongs, no surrogates, <= U+10FFFF), nesting depth <= 64
 *     (outermost container = 1), no duplicate keys (compared after decoding), no trailing garbage: else E_FORMAT.
 *   - numbers: RFC 8259 grammar first (no inf / nan / hex / leading zeros / leading '+'), then strtod_l with the C locale, so
 *     the double is the correctly rounded one whatever setlocale says (macOS and glibc strtod round correctly).
 *   - strings are decoded to WTF-8: UTF-8, except that a \u escape of a lone surrogate becomes its 3-byte form (JS and
 *     Python keep lone surrogates too); a \uD8xx\uDCxx pair becomes one supplementary character, as in JS and Python.
 * Writing (nnx_json_write_value): compact JSON, ASCII only (\u escapes), numbers that round-trip (integers in decimal). */
#if defined(__APPLE__)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#else
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif
#include <locale.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#if defined(__APPLE__)
#include <xlocale.h>
#endif

#include "nnx_internal.h"
#include "nnx_schema.h"

/* ---------------------------------------------------------------- arena */
#define NNX_CHUNK_HDR ((sizeof(nnx_chunk) + 15) & ~(size_t)15)
void *nnx_arena_alloc(nnx_arena *a, size_t bytes) {
  if (bytes > ((size_t)1 << 40)) {
    a->oom = 1;
    return NULL;
  }
  bytes = bytes ? (bytes + 15) & ~(size_t)15 : 16;
  nnx_chunk *c = a->head;
  if (!c || c->cap - c->used < bytes) {
    const size_t cap = bytes > 65536 ? bytes : 65536;
    nnx_chunk *n = (nnx_chunk *)malloc(NNX_CHUNK_HDR + cap);
    if (!n) {
      a->oom = 1;
      return NULL;
    }
    n->cap = cap;
    n->used = 0;
    if (c && bytes > 65536) { /* big block: keep filling the current chunk afterwards */
      n->next = c->next;
      c->next = n;
    } else {
      n->next = c;
      a->head = n;
    }
    c = n;
  }
  void *p = (char *)c + NNX_CHUNK_HDR + c->used;
  c->used += bytes;
  return p;
}
void nnx_arena_free(nnx_arena *a) {
  nnx_chunk *c = a->head;
  while (c) {
    nnx_chunk *n = c->next;
    free(c);
    c = n;
  }
  a->head = NULL;
}

/* ---------------------------------------------------------------- growable string buffer */
static void sb_grow(nnx_sbuf *b, size_t need) {
  if (b->cap == (size_t)-1) return; /* failed before */
  if (b->n + need + 1 <= b->cap) return;
  size_t cap = b->cap ? b->cap : 256;
  while (cap < b->n + need + 1) cap *= 2;
  char *nb = (char *)realloc(b->buf, cap);
  if (!nb) {
    free(b->buf);
    b->buf = NULL;
    b->cap = (size_t)-1;
    return;
  }
  b->buf = nb;
  b->cap = cap;
}
void nnx_sb_putc(nnx_sbuf *b, char c) {
  sb_grow(b, 1);
  if (b->cap != (size_t)-1) b->buf[b->n] = c;
  b->n++;
}
void nnx_sb_puts(nnx_sbuf *b, const char *s, size_t n) {
  sb_grow(b, n);
  if (b->cap != (size_t)-1 && n) memcpy(b->buf + b->n, s, n);
  b->n += n;
}
void nnx_sb_printf(nnx_sbuf *b, const char *fmt, ...) {
  char tmp[512];
  va_list ap;
  va_start(ap, fmt);
  int k = vsnprintf(tmp, sizeof tmp, fmt, ap);
  va_end(ap);
  if (k < 0) return;
  if ((size_t)k >= sizeof tmp) k = (int)sizeof tmp - 1;
  nnx_sb_puts(b, tmp, (size_t)k);
}

/* ---------------------------------------------------------------- parser */
typedef struct {
  const unsigned char *p, *end;
  nnx_arena *ar;
  int depth;
  locale_t loc;
  nnx_jv *vs; /* value stack (array items) */
  size_t vn, vcap;
  nnx_jm *ms; /* member stack (object members) */
  size_t mn, mcap;
  char *sb; /* string decode buffer */
  size_t scap;
  char nb[80]; /* number buffer (short numbers) */
  char *msg;
  size_t msgcap;
  int err;
} jp;

static int jfail(jp *P, int code, const char *what) {
  if (!P->err) {
    P->err = code;
    if (P->msg && P->msgcap) snprintf(P->msg, P->msgcap, "%s", what);
  }
  return P->err;
}
static inline void skip_ws(jp *P) {
  while (P->p < P->end && (*P->p == ' ' || *P->p == '\t' || *P->p == '\n' || *P->p == '\r')) P->p++;
}
static int sb_need(jp *P, size_t n) {
  if (n <= P->scap) return 0;
  size_t cap = P->scap ? P->scap : 256;
  while (cap < n) {
    if (cap > ((size_t)1 << 40)) return jfail(P, NNX_E_NOMEM, "out of memory");
    cap *= 2;
  }
  char *nb = (char *)realloc(P->sb, cap);
  if (!nb) return jfail(P, NNX_E_NOMEM, "out of memory");
  P->sb = nb;
  P->scap = cap;
  return 0;
}
static int hex4(const unsigned char *s, unsigned *out) {
  unsigned v = 0;
  for (int i = 0; i < 4; i++) {
    const unsigned c = s[i];
    v <<= 4;
    if (c >= '0' && c <= '9') v |= c - '0';
    else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
    else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
    else return 0;
  }
  *out = v;
  return 1;
}
static size_t put_cp(char *o, unsigned cp) { /* WTF-8 (surrogates allowed) */
  if (cp < 0x80) {
    o[0] = (char)cp;
    return 1;
  }
  if (cp < 0x800) {
    o[0] = (char)(0xc0 | (cp >> 6));
    o[1] = (char)(0x80 | (cp & 63));
    return 2;
  }
  if (cp < 0x10000) {
    o[0] = (char)(0xe0 | (cp >> 12));
    o[1] = (char)(0x80 | ((cp >> 6) & 63));
    o[2] = (char)(0x80 | (cp & 63));
    return 3;
  }
  o[0] = (char)(0xf0 | (cp >> 18));
  o[1] = (char)(0x80 | ((cp >> 12) & 63));
  o[2] = (char)(0x80 | ((cp >> 6) & 63));
  o[3] = (char)(0x80 | (cp & 63));
  return 4;
}
/* strict UTF-8 sequence at p (first byte >= 0x80): its length, or 0 if invalid */
static size_t utf8_seq(const unsigned char *p, const unsigned char *end) {
  const unsigned c = p[0];
  size_t n;
  unsigned lo = 0x80, hi = 0xbf;
  if (c >= 0xc2 && c <= 0xdf) n = 2;
  else if (c == 0xe0) { n = 3; lo = 0xa0; }
  else if ((c >= 0xe1 && c <= 0xec) || c == 0xee || c == 0xef) n = 3;
  else if (c == 0xed) { n = 3; hi = 0x9f; } /* no surrogates */
  else if (c == 0xf0) { n = 4; lo = 0x90; }
  else if (c >= 0xf1 && c <= 0xf3) n = 4;
  else if (c == 0xf4) { n = 4; hi = 0x8f; }
  else return 0;
  if ((size_t)(end - p) < n) return 0;
  if (p[1] < lo || p[1] > hi) return 0;
  for (size_t k = 2; k < n; k++)
    if (p[k] < 0x80 || p[k] > 0xbf) return 0;
  return n;
}
/* string at P->p (after the opening quote) -> arena copy (NUL-terminated) */
static int parse_string(jp *P, const char **out, uint32_t *outn) {
  size_t n = 0;
  const unsigned char *p = P->p;
  /* fast scan: plain ASCII without escapes */
  const unsigned char *q = p;
  while (q < P->end && *q != '"' && *q != '\\' && *q >= 0x20 && *q < 0x80) q++;
  if (q < P->end && *q == '"') {
    const size_t len = (size_t)(q - p);
    if (len > 0xffffffffu) return jfail(P, NNX_E_FORMAT, "string too long");
    char *s = (char *)nnx_arena_alloc(P->ar, len + 1);
    if (!s) return jfail(P, NNX_E_NOMEM, "out of memory");
    memcpy(s, p, len);
    s[len] = 0;
    *out = s;
    *outn = (uint32_t)len;
    P->p = q + 1;
    return 0;
  }
  for (;;) {
    if (p >= P->end) return jfail(P, NNX_E_FORMAT, "not JSON (unterminated string)");
    if (sb_need(P, n + 8)) return P->err;
    const unsigned c = *p;
    if (c == '"') {
      p++;
      break;
    }
    if (c < 0x20) return jfail(P, NNX_E_FORMAT, "not JSON (control character in a string)");
    if (c == '\\') {
      if (p + 1 >= P->end) return jfail(P, NNX_E_FORMAT, "not JSON (bad escape)");
      const unsigned e = p[1];
      p += 2;
      switch (e) {
        case '"': P->sb[n++] = '"'; break;
        case '\\': P->sb[n++] = '\\'; break;
        case '/': P->sb[n++] = '/'; break;
        case 'b': P->sb[n++] = '\b'; break;
        case 'f': P->sb[n++] = '\f'; break;
        case 'n': P->sb[n++] = '\n'; break;
        case 'r': P->sb[n++] = '\r'; break;
        case 't': P->sb[n++] = '\t'; break;
        case 'u': {
          unsigned cp, lo;
          if (P->end - p < 4 || !hex4(p, &cp)) return jfail(P, NNX_E_FORMAT, "not JSON (bad \\u escape)");
          p += 4;
          if (cp >= 0xd800 && cp <= 0xdbff && P->end - p >= 6 && p[0] == '\\' && p[1] == 'u' && hex4(p + 2, &lo) && lo >= 0xdc00 && lo <= 0xdfff) {
            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
            p += 6;
          }
          n += put_cp(P->sb + n, cp);
          break;
        }
        default: return jfail(P, NNX_E_FORMAT, "not JSON (bad escape)");
      }
      continue;
    }
    if (c < 0x80) {
      P->sb[n++] = (char)c;
      p++;
      continue;
    }
    const size_t k = utf8_seq(p, P->end);
    if (!k) return jfail(P, NNX_E_FORMAT, "not valid UTF-8");
    memcpy(P->sb + n, p, k);
    n += k;
    p += k;
  }
  if (n > 0xffffffffu) return jfail(P, NNX_E_FORMAT, "string too long");
  char *s = (char *)nnx_arena_alloc(P->ar, n + 1);
  if (!s) return jfail(P, NNX_E_NOMEM, "out of memory");
  if (n) memcpy(s, P->sb, n);
  s[n] = 0;
  *out = s;
  *outn = (uint32_t)n;
  P->p = p;
  return 0;
}
static int parse_number(jp *P, double *out) {
  const unsigned char *s = P->p, *p = s, *e = P->end;
  if (p < e && *p == '-') p++;
  if (p >= e) return jfail(P, NNX_E_FORMAT, "not JSON (bad number)");
  if (*p == '0') p++;
  else if (*p >= '1' && *p <= '9') { while (p < e && *p >= '0' && *p <= '9') p++; }
  else return jfail(P, NNX_E_FORMAT, "not JSON (bad number)");
  if (p < e && *p == '.') {
    p++;
    if (p >= e || !(*p >= '0' && *p <= '9')) return jfail(P, NNX_E_FORMAT, "not JSON (bad number)");
    while (p < e && *p >= '0' && *p <= '9') p++;
  }
  if (p < e && (*p == 'e' || *p == 'E')) {
    p++;
    if (p < e && (*p == '+' || *p == '-')) p++;
    if (p >= e || !(*p >= '0' && *p <= '9')) return jfail(P, NNX_E_FORMAT, "not JSON (bad number)");
    while (p < e && *p >= '0' && *p <= '9') p++;
  }
  const size_t len = (size_t)(p - s);
  char *buf = P->nb;
  if (len + 1 > sizeof P->nb) {
    if (sb_need(P, len + 1)) return P->err;
    buf = P->sb;
  }
  memcpy(buf, s, len);
  buf[len] = 0;
  if (!P->loc) {
    P->loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (!P->loc) return jfail(P, NNX_E_NOMEM, "newlocale failed");
  }
  char *endp = NULL;
  const double v = strtod_l(buf, &endp, P->loc);
  if (endp != buf + len) return jfail(P, NNX_E_FORMAT, "not JSON (number)");
  *out = v;
  P->p = p;
  return 0;
}
static int vpush(jp *P, const nnx_jv *v) {
  if (P->vn == P->vcap) {
    const size_t cap = P->vcap ? 2 * P->vcap : 64;
    nnx_jv *n = (nnx_jv *)realloc(P->vs, cap * sizeof(nnx_jv));
    if (!n) return jfail(P, NNX_E_NOMEM, "out of memory");
    P->vs = n;
    P->vcap = cap;
  }
  P->vs[P->vn++] = *v;
  return 0;
}
static int mpush(jp *P, const char *k, uint32_t kn, const nnx_jv *v) {
  if (P->mn == P->mcap) {
    const size_t cap = P->mcap ? 2 * P->mcap : 64;
    nnx_jm *n = (nnx_jm *)realloc(P->ms, cap * sizeof(nnx_jm));
    if (!n) return jfail(P, NNX_E_NOMEM, "out of memory");
    P->ms = n;
    P->mcap = cap;
  }
  P->ms[P->mn].k = k;
  P->ms[P->mn].kn = kn;
  P->ms[P->mn].v = *v;
  P->mn++;
  return 0;
}
static int key_cmp(const void *a, const void *b) {
  const nnx_jm *x = *(const nnx_jm *const *)a, *y = *(const nnx_jm *const *)b;
  if (x->kn != y->kn) return x->kn < y->kn ? -1 : 1;
  return memcmp(x->k, y->k, x->kn);
}
static int dup_keys(jp *P, const nnx_jm *m, size_t n) {
  if (n < 2) return 0;
  if (n <= 16) {
    for (size_t i = 1; i < n; i++)
      for (size_t j = 0; j < i; j++)
        if (m[i].kn == m[j].kn && memcmp(m[i].k, m[j].k, m[i].kn) == 0) return 1;
    return 0;
  }
  const nnx_jm **ix = (const nnx_jm **)malloc(n * sizeof(*ix));
  if (!ix) return jfail(P, NNX_E_NOMEM, "out of memory"), 1;
  for (size_t i = 0; i < n; i++) ix[i] = m + i;
  qsort(ix, n, sizeof(*ix), key_cmp);
  int dup = 0;
  for (size_t i = 1; i < n && !dup; i++) dup = key_cmp(&ix[i - 1], &ix[i]) == 0;
  free(ix);
  return dup;
}
static int parse_value(jp *P, nnx_jv *out);
static int parse_container(jp *P, nnx_jv *out, int obj) {
  if (++P->depth > NNX_LIM_JSON_DEPTH) return jfail(P, NNX_E_FORMAT, "nesting deeper than 64");
  P->p++; /* '{' or '[' */
  const size_t base = obj ? P->mn : P->vn;
  skip_ws(P);
  if (P->p < P->end && *P->p == (obj ? '}' : ']')) {
    P->p++;
  } else {
    for (;;) {
      nnx_jv v;
      const char *k = NULL;
      uint32_t kn = 0;
      skip_ws(P);
      if (obj) {
        if (P->p >= P->end || *P->p != '"') return jfail(P, NNX_E_FORMAT, "not JSON (expected a key)");
        P->p++;
        if (parse_string(P, &k, &kn)) return P->err;
        skip_ws(P);
        if (P->p >= P->end || *P->p != ':') return jfail(P, NNX_E_FORMAT, "not JSON (expected ':')");
        P->p++;
      }
      if (parse_value(P, &v)) return P->err;
      if (obj ? mpush(P, k, kn, &v) : vpush(P, &v)) return P->err;
      skip_ws(P);
      if (P->p >= P->end) return jfail(P, NNX_E_FORMAT, "not JSON (unterminated)");
      if (*P->p == ',') {
        P->p++;
        continue;
      }
      if (*P->p == (obj ? '}' : ']')) {
        P->p++;
        break;
      }
      return jfail(P, NNX_E_FORMAT, "not JSON (expected ',' or a closing bracket)");
    }
  }
  const size_t n = (obj ? P->mn : P->vn) - base;
  if (n > 0xffffffffu) return jfail(P, NNX_E_FORMAT, "container too large");
  out->n = (uint32_t)n;
  if (obj) {
    out->t = NNX_J_OBJ;
    out->u.o = NULL;
    if (n) {
      if (dup_keys(P, P->ms + base, n)) return P->err ? P->err : jfail(P, NNX_E_FORMAT, "duplicate key");
      out->u.o = (nnx_jm *)nnx_arena_alloc(P->ar, n * sizeof(nnx_jm));
      if (!out->u.o) return jfail(P, NNX_E_NOMEM, "out of memory");
      memcpy(out->u.o, P->ms + base, n * sizeof(nnx_jm));
    }
    P->mn = base;
  } else {
    out->t = NNX_J_ARR;
    out->u.a = NULL;
    if (n) {
      out->u.a = (nnx_jv *)nnx_arena_alloc(P->ar, n * sizeof(nnx_jv));
      if (!out->u.a) return jfail(P, NNX_E_NOMEM, "out of memory");
      memcpy(out->u.a, P->vs + base, n * sizeof(nnx_jv));
    }
    P->vn = base;
  }
  P->depth--;
  return 0;
}
static int lit(jp *P, const char *w, size_t n) {
  if ((size_t)(P->end - P->p) < n || memcmp(P->p, w, n) != 0) return jfail(P, NNX_E_FORMAT, "not JSON (bad literal)");
  P->p += n;
  return 0;
}
static int parse_value(jp *P, nnx_jv *out) {
  skip_ws(P);
  if (P->p >= P->end) return jfail(P, NNX_E_FORMAT, "not JSON (unexpected end)");
  memset(out, 0, sizeof *out);
  switch (*P->p) {
    case '{': return parse_container(P, out, 1);
    case '[': return parse_container(P, out, 0);
    case '"':
      P->p++;
      out->t = NNX_J_STR;
      return parse_string(P, &out->u.s, &out->n);
    case 't': out->t = NNX_J_TRUE; return lit(P, "true", 4);
    case 'f': out->t = NNX_J_FALSE; return lit(P, "false", 5);
    case 'n': out->t = NNX_J_NULL; return lit(P, "null", 4);
    default:
      if (*P->p == '-' || (*P->p >= '0' && *P->p <= '9')) {
        out->t = NNX_J_NUM;
        return parse_number(P, &out->u.num);
      }
      return jfail(P, NNX_E_FORMAT, "not JSON (unexpected character)");
  }
}

int nnx_json_parse(nnx_arena *a, const char *text, size_t len, nnx_jv **root, char *msg, size_t msgcap) {
  jp P;
  memset(&P, 0, sizeof P);
  P.ar = a;
  P.msg = msg;
  P.msgcap = msgcap;
  if (msg && msgcap) msg[0] = 0;
  if (len > NNX_LIM_JSON_BYTES) return jfail(&P, NNX_E_FORMAT, "JSON text larger than 512 MiB");
  if (len >= 3 && (unsigned char)text[0] == 0xef && (unsigned char)text[1] == 0xbb && (unsigned char)text[2] == 0xbf)
    return jfail(&P, NNX_E_FORMAT, "byte order mark at the start");
  P.p = (const unsigned char *)text;
  P.end = P.p + len;
  nnx_jv *r = (nnx_jv *)nnx_arena_alloc(a, sizeof(nnx_jv));
  int rc = r ? 0 : jfail(&P, NNX_E_NOMEM, "out of memory");
  if (!rc) rc = parse_value(&P, r);
  if (!rc) {
    skip_ws(&P);
    if (P.p != P.end) rc = jfail(&P, NNX_E_FORMAT, "not JSON (trailing characters)");
  }
  free(P.vs);
  free(P.ms);
  free(P.sb);
  if (P.loc) freelocale(P.loc);
  if (!rc) *root = r;
  return rc;
}

/* ---------------------------------------------------------------- lookups */
const nnx_jv *nnx_jget(const nnx_jv *obj, const char *key) {
  if (!obj || obj->t != NNX_J_OBJ) return NULL;
  const size_t kl = strlen(key);
  for (uint32_t i = 0; i < obj->n; i++)
    if (obj->u.o[i].kn == kl && memcmp(obj->u.o[i].k, key, kl) == 0) return &obj->u.o[i].v;
  return NULL;
}
int nnx_jstr_eq(const nnx_jv *v, const char *s) {
  const size_t n = strlen(s);
  return v && v->t == NNX_J_STR && v->n == n && memcmp(v->u.s, s, n) == 0;
}

/* ---------------------------------------------------------------- writing */
/* WTF-8 -> UTF-16 code units, escaped: printable ASCII as is (except " and \), the rest as \uXXXX */
void nnx_json_write_string(nnx_sbuf *b, const char *s, size_t n) {
  static const char hx[] = "0123456789abcdef";
  nnx_sb_putc(b, '"');
  const unsigned char *p = (const unsigned char *)s, *e = p + n;
  while (p < e) {
    unsigned cp;
    const unsigned c = *p;
    if (c < 0x80) { cp = c; p += 1; }
    else if (c < 0xe0 && p + 1 < e) { cp = ((c & 31) << 6) | (p[1] & 63); p += 2; }
    else if (c < 0xf0 && p + 2 < e) { cp = ((c & 15) << 12) | ((p[1] & 63) << 6) | (p[2] & 63); p += 3; }
    else if (p + 3 < e) { cp = ((c & 7) << 18) | ((p[1] & 63) << 12) | ((p[2] & 63) << 6) | (p[3] & 63); p += 4; }
    else { cp = 0xfffd; p = e; } /* cannot happen for parsed strings */
    unsigned u[2];
    int k = 0;
    if (cp >= 0x10000) {
      u[k++] = 0xd800 + ((cp - 0x10000) >> 10);
      u[k++] = 0xdc00 + ((cp - 0x10000) & 0x3ff);
    } else u[k++] = cp;
    for (int q = 0; q < k; q++) {
      const unsigned w = u[q];
      if (w >= 0x20 && w <= 0x7e && w != '"' && w != '\\') nnx_sb_putc(b, (char)w);
      else if (w == '"') nnx_sb_puts(b, "\\\"", 2);
      else if (w == '\\') nnx_sb_puts(b, "\\\\", 2);
      else {
        char t[6] = {'\\', 'u', hx[(w >> 12) & 15], hx[(w >> 8) & 15], hx[(w >> 4) & 15], hx[w & 15]};
        nnx_sb_puts(b, t, 6);
      }
    }
  }
  nnx_sb_putc(b, '"');
}
/* integers (|v| < 2^53) in decimal (-0 as "-0"); other finite doubles: the shortest of %.15g..%.17g that reads back (C locale);
 * +-inf as +-1e999 (JSON readers make it +-Infinity again) */
static void write_number(nnx_sbuf *b, double v) {
  if (v != v) {
    nnx_sb_puts(b, "null", 4);
    return;
  }
  if (v == INFINITY || v == -INFINITY) {
    if (v < 0) nnx_sb_putc(b, '-');
    nnx_sb_puts(b, "1e999", 5);
    return;
  }
  if (v == floor(v) && fabs(v) < 9007199254740992.0) {
    char t[24];
    int k = 0;
    uint64_t u = (uint64_t)fabs(v);
    do {
      t[k++] = (char)('0' + u % 10);
      u /= 10;
    } while (u);
    if (signbit(v)) nnx_sb_putc(b, '-');
    while (k) nnx_sb_putc(b, t[--k]);
    return;
  }
  locale_t loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
  locale_t old = loc ? uselocale(loc) : (locale_t)0;
  char t[40];
  for (int prec = 15; prec <= 17; prec++) {
    snprintf(t, sizeof t, "%.*g", prec, v);
    if (prec == 17 || strtod(t, NULL) == v) break;
  }
  if (loc) {
    uselocale(old);
    freelocale(loc);
  }
  nnx_sb_puts(b, t, strlen(t));
}
void nnx_json_write_value(nnx_sbuf *b, const nnx_jv *v) {
  switch (v->t) {
    case NNX_J_NULL: nnx_sb_puts(b, "null", 4); break;
    case NNX_J_TRUE: nnx_sb_puts(b, "true", 4); break;
    case NNX_J_FALSE: nnx_sb_puts(b, "false", 5); break;
    case NNX_J_NUM: write_number(b, v->u.num); break;
    case NNX_J_STR: nnx_json_write_string(b, v->u.s, v->n); break;
    case NNX_J_ARR:
      nnx_sb_putc(b, '[');
      for (uint32_t i = 0; i < v->n; i++) {
        if (i) nnx_sb_putc(b, ',');
        nnx_json_write_value(b, &v->u.a[i]);
      }
      nnx_sb_putc(b, ']');
      break;
    case NNX_J_OBJ:
      nnx_sb_putc(b, '{');
      for (uint32_t i = 0; i < v->n; i++) {
        if (i) nnx_sb_putc(b, ',');
        nnx_json_write_string(b, v->u.o[i].k, v->u.o[i].kn);
        nnx_sb_putc(b, ':');
        nnx_json_write_value(b, &v->u.o[i].v);
      }
      nnx_sb_putc(b, '}');
      break;
    default: break;
  }
}
