/* rsilu.h — RSiLU, header-only C (C99/C11, also usable from C++).
 *
 *   RSiLU(x) = max(x, 0) + R(|x|),   R(t) = -t * N(t) / D(t)
 *   N(t) = 1 + n1 t + n2 t^2,  D(t) = 2 + d1 t + d2 t^2 + d3 t^3 + d4 t^4 + d5 t^5
 *
 * Rational approximation of SiLU(x) = x / (1 + e^-x) that minimizes the C^1 norm ||e||_inf + ||e'||_inf
 * (|RSiLU - SiLU| <= 2.6182e-4, |RSiLU' - SiLU'| <= 2.2946e-4). RSiLU(0) = 0, RSiLU'(0) = 1/2. See ../coeffs.json.
 *
 * Canonical evaluation (every function below follows it; the JS file js/rsilu.js gives bit-identical results):
 *   t = |x|; if (t > 1e6) t = 1e6            guard against inf/inf (no effect for |x| <= 1e6; NaN stays NaN)
 *   N = n2; N = N*t + n1; N = N*t + 1          Horner, separate multiply and add (never fma)
 *   D = d5; D = D*t + d4; ...; D = D*t + 2
 *   R = (-t * N) / D                           one IEEE division
 *   y = (x < 0 ? 0 : x) + R                    (not fmax: keeps RSiLU(-0) = -0)
 * float32 variant: the same ops, each rounded to float32 (coefficients rounded to float32).
 *
 * API (all static inline):
 *   double rsilu_d(double x)                  canonical double
 *   double rsilu_d_deriv(double x)            derivative (1/2 at x = 0)
 *   float  rsilu_f(float x)                   float32 variant
 *   float64x2_t rsilu_d2(float64x2_t)         NEON, bit-identical to rsilu_d per lane      (only when RSILU_NEON)
 *   float32x4_t rsilu_f4(float32x4_t)         NEON, bit-identical to rsilu_f per lane      (only when RSILU_NEON)
 *   void rsilu_d_array  (const double *x, double *y, size_t n)   y[i] = rsilu_d(x[i])
 *   void rsilu_d_store_f(const double *x, float  *y, size_t n)   y[i] = (float)rsilu_d(x[i])
 *   void rsilu_f_array  (const float  *x, float  *y, size_t n)   y[i] = rsilu_f(x[i])
 *   void rswiglu_d_gate (const double *a, const double *b, float *h, size_t n)  h[i] = (float)(rsilu_d(a[i]) * b[i])
 *   void rswiglu_f_gate (const double *a, const double *b, float *h, size_t n)  h[i] = rsilu_f((float)a[i]) * (float)b[i]
 *   void rswiglu_ff_gate(const float  *a, const float  *b, float *h, size_t n)  h[i] = rsilu_f(a[i]) * b[i]
 *   Array helpers use NEON when available (scalar tail), else the scalar functions; results are identical either way.
 *   In-place use (y == x, or h == a for the float gate) is fine; partially overlapping arrays are not.
 *
 * Build requirements (bit-exactness):
 *   - no -ffast-math / -ffinite-math-only (checked: #error; finite-math turns NaN into finite results and -0 into +0),
 *     FLT_EVAL_METHOD == 0 (checked: #error; x87 is not supported);
 *   - no fused multiply-add. The header protects itself: with GCC-compatible compilers it puts an empty asm barrier
 *     after every multiply that could be fused (register constraint "+w" on aarch64, "+x" on x86_64, a memory
 *     round trip "+m" on other targets), so results stay canonical even under -ffp-contract=fast (tested with clang
 *     on arm64 and, by a reviewer, x86_64 under Rosetta). #pragma clang fp contract(off) is also set, but alone it is
 *     NOT enough: clang -ffp-contract=fast still fuses (tested). Recommended flags anyway: -ffp-contract=off.
 *     MSVC: #pragma fp_contract(off) at file scope, no barrier (untested). Other compilers: #error unless
 *     RSILU_ASSUME_NO_CONTRACT is defined. GCC was not tested (not on this machine).
 * Options:
 *   -DRSILU_NO_NEON     forces the portable scalar path (same results).
 *   -DRSILU_NO_BARRIER  drops the asm barriers. Then compile with -ffp-contract=off (or clang's default "on", which
 *       only fuses within one expression); never "fast" or "fast-honor-pragmas" (the pragma does not reach the bodies
 *       of the NEON intrinsics: tested, fused), and -ffp-model=fast / -funsafe-math-optimizations are not detected.
 *       With GCC (default -ffp-contract=fast) it is an #error unless RSILU_ASSUME_NO_CONTRACT is also defined.
 *   Cost of the barriers (tests/out/bench_c.json): none for the array helpers (NEON), but loops over the scalar
 *       functions no longer auto-vectorize and are 2-4x slower (rsilu_f ~4x, rsilu_d ~2x). For bulk work use the
 *       array helpers, or -DRSILU_NO_BARRIER with -ffp-contract=off.
 */
#ifndef RSILU_H
#define RSILU_H

#include <float.h>
#include <math.h>
#include <stddef.h>

#if defined(__FAST_MATH__)
#error "rsilu.h: -ffast-math breaks the canonical op order (C/JS bit-identity); compile without it"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "rsilu.h: -ffinite-math-only breaks NaN propagation and the sign of zero; compile without it"
#endif
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0
#error "rsilu.h: needs FLT_EVAL_METHOD == 0 (no excess precision, e.g. no x87); use SSE2 / NEON"
#endif

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(RSILU_NO_NEON)
#define RSILU_NEON 1
#include <arm_neon.h>
#else
#define RSILU_NEON 0
#endif

/* ---- coefficients (exact doubles; repr strings from c1fit.json key "sum", see ../coeffs.json and ../provenance/) ---- */
#define RSILU_N1 (-0.16012941218618046)
#define RSILU_N2 0.006209027452172914
#define RSILU_D1 0.6900671524446602
#define RSILU_D2 0.31241229911831614
#define RSILU_D3 0.14417665035299349
#define RSILU_D4 (-0.009610808819943344)
#define RSILU_D5 0.008789452745718808
/* derivative coefficients: N' = N1 + DN1 t,  D' = D1 + DD1 t + DD2 t^2 + DD3 t^3 + DD4 t^4 (k * coefficient, rounded once) */
#define RSILU_DN1 0.012418054904345829
#define RSILU_DD1 0.6248245982366323
#define RSILU_DD2 0.43252995105898046
#define RSILU_DD3 (-0.03844323527977338)
#define RSILU_DD4 0.04394726372859404
/* float32-rounded coefficients (exact float values) */
#define RSILU_N1F (-0.16012941300868988f)
#define RSILU_N2F 0.006209027487784624f
#define RSILU_D1F 0.6900671720504761f
#define RSILU_D2F 0.312412291765213f
#define RSILU_D3F 0.14417664706707f
#define RSILU_D4F (-0.009610808454453945f)
#define RSILU_D5F 0.008789452724158764f
#define RSILU_TMAX 1e6
#define RSILU_TMAXF 1e6f

/* ---- no-fma machinery ---- */
#if defined(__clang__)
#define RSILU_FP_OFF _Pragma("clang fp contract(off)")
#else
#define RSILU_FP_OFF
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#endif
/* RSILU_KEEP(v): empty asm that makes v opaque, so a multiply before it cannot be fused with an add after it.
 * RSILU_GENERIC_BARRIER (test option) forces the "+m" form on aarch64 / x86_64 too. */
#if defined(__GNUC__) && defined(__aarch64__) && !defined(RSILU_NO_BARRIER) && !defined(RSILU_GENERIC_BARRIER)
#define RSILU_KEEP(v) __asm__("" : "+w"(v))
#define RSILU_BARRIER 1
#elif defined(__GNUC__) && defined(__x86_64__) && !defined(RSILU_NO_BARRIER) && !defined(RSILU_GENERIC_BARRIER)
#define RSILU_KEEP(v) __asm__("" : "+x"(v))
#define RSILU_BARRIER 1
#elif defined(__GNUC__) && !defined(RSILU_NO_BARRIER)
#define RSILU_KEEP(v) __asm__("" : "+m"(v))  /* any target: round trip through memory (slower, but never fused) */
#define RSILU_BARRIER 1
#else
#define RSILU_KEEP(v) ((void)0)
#define RSILU_BARRIER 0
#endif
#if !RSILU_BARRIER && !defined(RSILU_ASSUME_NO_CONTRACT)
#if defined(__GNUC__) && !defined(__clang__)
#error "rsilu.h: GCC contracts mul+add by default; compile with -ffp-contract=off and define RSILU_ASSUME_NO_CONTRACT (or drop RSILU_NO_BARRIER)"
#elif !defined(__GNUC__) && !defined(_MSC_VER)
#error "rsilu.h: unknown compiler, no fma barrier; compile with FP contraction off and define RSILU_ASSUME_NO_CONTRACT"
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------- double, scalar */
static inline double rsilu_d(double x) {
  RSILU_FP_OFF
  double t = fabs(x);
  if (t > RSILU_TMAX) t = RSILU_TMAX;
  double N = RSILU_N2, D = RSILU_D5, p;
  N = N * t; RSILU_KEEP(N); N = N + RSILU_N1;
  N = N * t; RSILU_KEEP(N); N = N + 1.0;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D4;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D3;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D2;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D1;
  D = D * t; RSILU_KEEP(D); D = D + 2.0;
  p = -t * N; RSILU_KEEP(p);
  const double R = p / D;
  return (x < 0 ? 0.0 : x) + R;
}

/* derivative: R'(t) = -q - t (N' - q D') / D with q = N / D;  RSiLU'(x) = x > 0 ? 1 + R'(t) : -R'(t)  (= 1/2 at x = 0) */
static inline double rsilu_d_deriv(double x) {
  RSILU_FP_OFF
  double t = fabs(x);
  if (t > RSILU_TMAX) t = RSILU_TMAX;
  double N = RSILU_N2, D = RSILU_D5, Np = RSILU_DN1, Dp = RSILU_DD4, p;
  N = N * t; RSILU_KEEP(N); N = N + RSILU_N1;
  N = N * t; RSILU_KEEP(N); N = N + 1.0;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D4;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D3;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D2;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D1;
  D = D * t; RSILU_KEEP(D); D = D + 2.0;
  Np = Np * t; RSILU_KEEP(Np); Np = Np + RSILU_N1;
  Dp = Dp * t; RSILU_KEEP(Dp); Dp = Dp + RSILU_DD3;
  Dp = Dp * t; RSILU_KEEP(Dp); Dp = Dp + RSILU_DD2;
  Dp = Dp * t; RSILU_KEEP(Dp); Dp = Dp + RSILU_DD1;
  Dp = Dp * t; RSILU_KEEP(Dp); Dp = Dp + RSILU_D1;
  const double q = N / D;
  p = q * Dp; RSILU_KEEP(p);
  double w = Np - p;
  w = t * w; RSILU_KEEP(w);
  const double Rp = -q - w / D;
  return x > 0 ? 1.0 + Rp : -Rp;
}

/* ---------------------------------------------------------------- float32, scalar */
static inline float rsilu_f(float x) {
  RSILU_FP_OFF
  float t = fabsf(x);
  if (t > RSILU_TMAXF) t = RSILU_TMAXF;
  float N = RSILU_N2F, D = RSILU_D5F, p;
  N = N * t; RSILU_KEEP(N); N = N + RSILU_N1F;
  N = N * t; RSILU_KEEP(N); N = N + 1.0f;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D4F;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D3F;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D2F;
  D = D * t; RSILU_KEEP(D); D = D + RSILU_D1F;
  D = D * t; RSILU_KEEP(D); D = D + 2.0f;
  p = -t * N; RSILU_KEEP(p);
  const float R = p / D;
  return (x < 0 ? 0.0f : x) + R;
}

#if RSILU_NEON
/* ---------------------------------------------------------------- NEON, double x2 / float x4 */
#define RSILU_MA2(acc, t, c) do { acc = vmulq_f64(acc, t); RSILU_KEEP(acc); acc = vaddq_f64(acc, vdupq_n_f64(c)); } while (0)
#define RSILU_MA4(acc, t, c) do { acc = vmulq_f32(acc, t); RSILU_KEEP(acc); acc = vaddq_f32(acc, vdupq_n_f32(c)); } while (0)

static inline float64x2_t rsilu_d2(float64x2_t x) {
  RSILU_FP_OFF
  const float64x2_t big = vdupq_n_f64(RSILU_TMAX);
  float64x2_t t = vabsq_f64(x);
  t = vbslq_f64(vcgtq_f64(t, big), big, t);
  float64x2_t N = vdupq_n_f64(RSILU_N2), D = vdupq_n_f64(RSILU_D5);
  RSILU_MA2(N, t, RSILU_N1);
  RSILU_MA2(N, t, 1.0);
  RSILU_MA2(D, t, RSILU_D4);
  RSILU_MA2(D, t, RSILU_D3);
  RSILU_MA2(D, t, RSILU_D2);
  RSILU_MA2(D, t, RSILU_D1);
  RSILU_MA2(D, t, 2.0);
  float64x2_t p = vmulq_f64(vnegq_f64(t), N);
  RSILU_KEEP(p);
  const float64x2_t R = vdivq_f64(p, D);
  const float64x2_t pos = vbslq_f64(vcltq_f64(x, vdupq_n_f64(0.0)), vdupq_n_f64(0.0), x);
  return vaddq_f64(pos, R);
}

static inline float32x4_t rsilu_f4(float32x4_t x) {
  RSILU_FP_OFF
  const float32x4_t big = vdupq_n_f32(RSILU_TMAXF);
  float32x4_t t = vabsq_f32(x);
  t = vbslq_f32(vcgtq_f32(t, big), big, t);
  float32x4_t N = vdupq_n_f32(RSILU_N2F), D = vdupq_n_f32(RSILU_D5F);
  RSILU_MA4(N, t, RSILU_N1F);
  RSILU_MA4(N, t, 1.0f);
  RSILU_MA4(D, t, RSILU_D4F);
  RSILU_MA4(D, t, RSILU_D3F);
  RSILU_MA4(D, t, RSILU_D2F);
  RSILU_MA4(D, t, RSILU_D1F);
  RSILU_MA4(D, t, 2.0f);
  float32x4_t p = vmulq_f32(vnegq_f32(t), N);
  RSILU_KEEP(p);
  const float32x4_t R = vdivq_f32(p, D);
  const float32x4_t pos = vbslq_f32(vcltq_f32(x, vdupq_n_f32(0.0f)), vdupq_n_f32(0.0f), x);
  return vaddq_f32(pos, R);
}

static inline float32x4_t rsilu__ld4f(const double *p) { return vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(p)), vld1q_f64(p + 2)); }
#endif /* RSILU_NEON */

/* ---------------------------------------------------------------- arrays */
static inline void rsilu_d_array(const double *x, double *y, size_t n) {
  size_t i = 0;
#if RSILU_NEON
  for (; i + 4 <= n; i += 4) {
    const float64x2_t r0 = rsilu_d2(vld1q_f64(x + i)), r1 = rsilu_d2(vld1q_f64(x + i + 2));
    vst1q_f64(y + i, r0);
    vst1q_f64(y + i + 2, r1);
  }
  for (; i + 2 <= n; i += 2) vst1q_f64(y + i, rsilu_d2(vld1q_f64(x + i)));
#endif
  for (; i < n; i++) y[i] = rsilu_d(x[i]);
}

static inline void rsilu_d_store_f(const double *x, float *y, size_t n) {
  size_t i = 0;
#if RSILU_NEON
  for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vcvt_high_f32_f64(vcvt_f32_f64(rsilu_d2(vld1q_f64(x + i))), rsilu_d2(vld1q_f64(x + i + 2))));
  for (; i + 2 <= n; i += 2) vst1_f32(y + i, vcvt_f32_f64(rsilu_d2(vld1q_f64(x + i))));
#endif
  for (; i < n; i++) y[i] = (float)rsilu_d(x[i]);
}

static inline void rsilu_f_array(const float *x, float *y, size_t n) {
  size_t i = 0;
#if RSILU_NEON
  for (; i + 8 <= n; i += 8) {
    const float32x4_t r0 = rsilu_f4(vld1q_f32(x + i)), r1 = rsilu_f4(vld1q_f32(x + i + 4));
    vst1q_f32(y + i, r0);
    vst1q_f32(y + i + 4, r1);
  }
  for (; i + 4 <= n; i += 4) vst1q_f32(y + i, rsilu_f4(vld1q_f32(x + i)));
#endif
  for (; i < n; i++) y[i] = rsilu_f(x[i]);
}

/* SwiGLU gate in double, stored as float (as a native forward stores activations): h = (float)(rsilu_d(a) * b) */
static inline void rswiglu_d_gate(const double *a, const double *b, float *h, size_t n) {
  RSILU_FP_OFF
  size_t i = 0;
#if RSILU_NEON
  for (; i + 4 <= n; i += 4) {
    const float64x2_t r0 = vmulq_f64(rsilu_d2(vld1q_f64(a + i)), vld1q_f64(b + i));
    const float64x2_t r1 = vmulq_f64(rsilu_d2(vld1q_f64(a + i + 2)), vld1q_f64(b + i + 2));
    vst1q_f32(h + i, vcvt_high_f32_f64(vcvt_f32_f64(r0), r1));
  }
  for (; i + 2 <= n; i += 2) vst1_f32(h + i, vcvt_f32_f64(vmulq_f64(rsilu_d2(vld1q_f64(a + i)), vld1q_f64(b + i))));
#endif
  for (; i < n; i++) h[i] = (float)(rsilu_d(a[i]) * b[i]);
}

/* SwiGLU gate in float32 from double inputs: h = rsilu_f((float)a) * (float)b */
static inline void rswiglu_f_gate(const double *a, const double *b, float *h, size_t n) {
  RSILU_FP_OFF
  size_t i = 0;
#if RSILU_NEON
  for (; i + 8 <= n; i += 8) {
    const float32x4_t r0 = vmulq_f32(rsilu_f4(rsilu__ld4f(a + i)), rsilu__ld4f(b + i));
    const float32x4_t r1 = vmulq_f32(rsilu_f4(rsilu__ld4f(a + i + 4)), rsilu__ld4f(b + i + 4));
    vst1q_f32(h + i, r0);
    vst1q_f32(h + i + 4, r1);
  }
  for (; i + 4 <= n; i += 4) vst1q_f32(h + i, vmulq_f32(rsilu_f4(rsilu__ld4f(a + i)), rsilu__ld4f(b + i)));
#endif
  for (; i < n; i++) h[i] = rsilu_f((float)a[i]) * (float)b[i];
}

/* SwiGLU gate in float32 from float inputs: h = rsilu_f(a) * b */
static inline void rswiglu_ff_gate(const float *a, const float *b, float *h, size_t n) {
  RSILU_FP_OFF
  size_t i = 0;
#if RSILU_NEON
  for (; i + 8 <= n; i += 8) {
    const float32x4_t r0 = vmulq_f32(rsilu_f4(vld1q_f32(a + i)), vld1q_f32(b + i));
    const float32x4_t r1 = vmulq_f32(rsilu_f4(vld1q_f32(a + i + 4)), vld1q_f32(b + i + 4));
    vst1q_f32(h + i, r0);
    vst1q_f32(h + i + 4, r1);
  }
  for (; i + 4 <= n; i += 4) vst1q_f32(h + i, vmulq_f32(rsilu_f4(vld1q_f32(a + i)), vld1q_f32(b + i)));
#endif
  for (; i < n; i++) h[i] = rsilu_f(a[i]) * b[i];
}

#ifdef __cplusplus
}
#endif
#endif /* RSILU_H */
