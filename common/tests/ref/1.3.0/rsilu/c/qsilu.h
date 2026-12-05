/* qsilu.h — QSiLU, the "0/2" rational SiLU, header-only C (C99/C11, also usable from C++). Needs rsilu.h in the same directory.
 *
 *   QSiLU(x) = max(x, 0) + R(|x|),   R(t) = -t / (2 + a t^2),   a = 1.7064976694215805 (0x1.b4dd0800ddac2p+0)
 *            = x / (2 + a x^2) for x < 0,  x - x / (2 + a x^2) for x >= 0
 *
 * The one-parameter member of the rational SiLU family (N = 1, D = 2 + a t^2) with a minimizing the C^1 norm ||e||_inf + ||e'||_inf
 * (|QSiLU - SiLU| <= 0.0802, |QSiLU' - SiLU'| <= 0.0512; RSiLU is ~300x more accurate). QSiLU(0) = 0, QSiLU'(0) = 1/2. See ../qsilu.json.
 * It is the gate the Wizard RT02 transformer was trained with (QSwiGLU: h = QSiLU(a) * c).
 *
 * Canonical evaluation (every function below follows it; js/qsilu.js gives bit-identical results):
 *   t = |x|; if (t > 1e6) t = 1e6            guard (no effect for |x| <= 1e6; NaN stays NaN)
 *   D = a*t; D = D*t; D = D + 2                (a*t first; separate multiply and add, never fma)
 *   R = (-t) / D                               one IEEE division (-t is exact)
 *   y = (x < 0 ? 0 : x) + R                    (not fmax: keeps QSiLU(-0) = -0)
 * float32 variant: x' = (float)x, a' = (float)a = 1.7064976692199707f (0x1.b4dd08p+0f), the same ops each rounded to float32.
 * Derivative (double): u = a*t; u = u*t; D = u + 2; q = D*D; Rp = -((2 - u) / q); y' = x > 0 ? 1 + Rp : -Rp  (1/2 at x = 0).
 *
 * Special values (double and float32 alike): QSiLU(+-0) = +-0, NaN -> NaN, +inf -> +inf, -inf -> R(1e6) = -5.86e-7 (the guard;
 * SiLU(-inf) would be -0). float32 from double input: (float)x rounds to nearest, so |x| >= 3.4028235677973366e38 (FLT_MAX + half an
 * ulp) becomes +-inf and gives +inf / R(1e6), while FLT_MAX < |x| < that bound becomes +-FLT_MAX. Subnormal inputs and results are computed exactly by IEEE rules (no flush to zero: needs FPCR.FZ = 0 / no DAZ).
 *
 * API (all static inline):
 *   double qsilu_d(double x)                  canonical double
 *   double qsilu_d_deriv(double x)            derivative (1/2 at x = 0)
 *   float  qsilu_f(float x)                   float32 variant
 *   float64x2_t qsilu_d2(float64x2_t)         NEON, bit-identical to qsilu_d per lane      (only when RSILU_NEON)
 *   float32x4_t qsilu_f4(float32x4_t)         NEON, bit-identical to qsilu_f per lane      (only when RSILU_NEON)
 *   void qsilu_d_array  (const double *x, double *y, size_t n)   y[i] = qsilu_d(x[i])
 *   void qsilu_d_store_f(const double *x, float  *y, size_t n)   y[i] = (float)qsilu_d(x[i])
 *   void qsilu_f_array  (const float  *x, float  *y, size_t n)   y[i] = qsilu_f(x[i])
 *   void qswiglu_d_gate (const double *a, const double *b, float *h, size_t n)  h[i] = (float)(qsilu_d(a[i]) * b[i])
 *   void qswiglu_f_gate (const double *a, const double *b, float *h, size_t n)  h[i] = qsilu_f((float)a[i]) * (float)b[i]
 *   void qswiglu_ff_gate(const float  *a, const float  *b, float *h, size_t n)  h[i] = qsilu_f(a[i]) * b[i]
 *   qswiglu_f_gate / qswiglu_ff_gate are the float32 gate (the analogue of tfm's float32 rswiglu gate, DESIGN.md §5.2 (4)).
 *   Array helpers use NEON when available (scalar tail), else the scalar functions; results are identical either way.
 *   In-place use (y == x, or h == a for the float gate) is fine; partially overlapping arrays are not.
 *
 * Build requirements and options: exactly those of rsilu.h, which this header includes and whose machinery it uses (the
 * -ffast-math / -ffinite-math-only / FLT_EVAL_METHOD #errors, RSILU_KEEP asm barriers against fused multiply-add under any
 * -ffp-contract, RSILU_NO_NEON, RSILU_NO_BARRIER, RSILU_GENERIC_BARRIER, RSILU_ASSUME_NO_CONTRACT). The only multiplies that an
 * add follows are D = (a*t)*t + 2 and, in the derivative, 2 - (a*t)*t; both have a barrier after the product.
 * -fno-honor-nans alone is NOT detected (clang defines no macro for it) and breaks NaN / -0 (tested): never use it.
 */
#ifndef QSILU_H
#define QSILU_H

#include "rsilu.h"

/* ---- constant (exact double; repr string from fit02.json, see ../qsilu.json and ../provenance/fit02.json) ---- */
#define QSILU_A 1.7064976694215805           /* 0x1.b4dd0800ddac2p+0 = bits 3ffb4dd0800ddac2 */
#define QSILU_AF 1.7064976692199707f         /* (float)QSILU_A = 0x1.b4dd08p+0f = bits 3fda6e84 */
#define QSILU_TMAX 1e6
#define QSILU_TMAXF 1e6f

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------- double, scalar */
static inline double qsilu_d(double x) {
  RSILU_FP_OFF
  double t = fabs(x);
  if (t > QSILU_TMAX) t = QSILU_TMAX;
  double D = QSILU_A * t; RSILU_KEEP(D);
  D = D * t; RSILU_KEEP(D);
  D = D + 2.0;
  const double R = (-t) / D;
  return (x < 0 ? 0.0 : x) + R;
}

/* derivative: R'(t) = -(2 - a t^2) / D^2;  QSiLU'(x) = x > 0 ? 1 + R'(t) : -R'(t)  (= 1/2 at x = 0) */
static inline double qsilu_d_deriv(double x) {
  RSILU_FP_OFF
  double t = fabs(x);
  if (t > QSILU_TMAX) t = QSILU_TMAX;
  double u = QSILU_A * t; RSILU_KEEP(u);
  u = u * t; RSILU_KEEP(u);
  const double D = u + 2.0;
  const double q = D * D;
  const double Rp = -((2.0 - u) / q);       /* one division (two divisions by D would be merged under -ffp-model=fast: tested) */
  return x > 0 ? 1.0 + Rp : -Rp;
}

/* ---------------------------------------------------------------- float32, scalar */
static inline float qsilu_f(float x) {
  RSILU_FP_OFF
  float t = fabsf(x);
  if (t > QSILU_TMAXF) t = QSILU_TMAXF;
  float D = QSILU_AF * t; RSILU_KEEP(D);
  D = D * t; RSILU_KEEP(D);
  D = D + 2.0f;
  const float R = (-t) / D;
  return (x < 0 ? 0.0f : x) + R;
}

#if RSILU_NEON
/* ---------------------------------------------------------------- NEON, double x2 / float x4 */
static inline float64x2_t qsilu_d2(float64x2_t x) {
  RSILU_FP_OFF
  const float64x2_t big = vdupq_n_f64(QSILU_TMAX);
  float64x2_t t = vabsq_f64(x);
  t = vbslq_f64(vcgtq_f64(t, big), big, t);
  float64x2_t D = vmulq_f64(vdupq_n_f64(QSILU_A), t);
  RSILU_KEEP(D);
  RSILU_MA2(D, t, 2.0);                      /* D = D*t; barrier; D = D + 2 */
  const float64x2_t R = vdivq_f64(vnegq_f64(t), D);
  const float64x2_t pos = vbslq_f64(vcltq_f64(x, vdupq_n_f64(0.0)), vdupq_n_f64(0.0), x);
  return vaddq_f64(pos, R);
}

static inline float32x4_t qsilu_f4(float32x4_t x) {
  RSILU_FP_OFF
  const float32x4_t big = vdupq_n_f32(QSILU_TMAXF);
  float32x4_t t = vabsq_f32(x);
  t = vbslq_f32(vcgtq_f32(t, big), big, t);
  float32x4_t D = vmulq_f32(vdupq_n_f32(QSILU_AF), t);
  RSILU_KEEP(D);
  RSILU_MA4(D, t, 2.0f);
  const float32x4_t R = vdivq_f32(vnegq_f32(t), D);
  const float32x4_t pos = vbslq_f32(vcltq_f32(x, vdupq_n_f32(0.0f)), vdupq_n_f32(0.0f), x);
  return vaddq_f32(pos, R);
}
#endif /* RSILU_NEON */

/* ---------------------------------------------------------------- arrays */
static inline void qsilu_d_array(const double *x, double *y, size_t n) {
  size_t i = 0;
#if RSILU_NEON
  for (; i + 4 <= n; i += 4) {
    const float64x2_t r0 = qsilu_d2(vld1q_f64(x + i)), r1 = qsilu_d2(vld1q_f64(x + i + 2));
    vst1q_f64(y + i, r0);
    vst1q_f64(y + i + 2, r1);
  }
  for (; i + 2 <= n; i += 2) vst1q_f64(y + i, qsilu_d2(vld1q_f64(x + i)));
#endif
  for (; i < n; i++) y[i] = qsilu_d(x[i]);
}

static inline void qsilu_d_store_f(const double *x, float *y, size_t n) {
  size_t i = 0;
#if RSILU_NEON
  for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vcvt_high_f32_f64(vcvt_f32_f64(qsilu_d2(vld1q_f64(x + i))), qsilu_d2(vld1q_f64(x + i + 2))));
  for (; i + 2 <= n; i += 2) vst1_f32(y + i, vcvt_f32_f64(qsilu_d2(vld1q_f64(x + i))));
#endif
  for (; i < n; i++) y[i] = (float)qsilu_d(x[i]);
}

static inline void qsilu_f_array(const float *x, float *y, size_t n) {
  size_t i = 0;
#if RSILU_NEON
  for (; i + 8 <= n; i += 8) {
    const float32x4_t r0 = qsilu_f4(vld1q_f32(x + i)), r1 = qsilu_f4(vld1q_f32(x + i + 4));
    vst1q_f32(y + i, r0);
    vst1q_f32(y + i + 4, r1);
  }
  for (; i + 4 <= n; i += 4) vst1q_f32(y + i, qsilu_f4(vld1q_f32(x + i)));
#endif
  for (; i < n; i++) y[i] = qsilu_f(x[i]);
}

/* QSwiGLU gate in double, stored as float: h = (float)(qsilu_d(a) * b) */
static inline void qswiglu_d_gate(const double *a, const double *b, float *h, size_t n) {
  RSILU_FP_OFF
  size_t i = 0;
#if RSILU_NEON
  for (; i + 4 <= n; i += 4) {
    const float64x2_t r0 = vmulq_f64(qsilu_d2(vld1q_f64(a + i)), vld1q_f64(b + i));
    const float64x2_t r1 = vmulq_f64(qsilu_d2(vld1q_f64(a + i + 2)), vld1q_f64(b + i + 2));
    vst1q_f32(h + i, vcvt_high_f32_f64(vcvt_f32_f64(r0), r1));
  }
  for (; i + 2 <= n; i += 2) vst1_f32(h + i, vcvt_f32_f64(vmulq_f64(qsilu_d2(vld1q_f64(a + i)), vld1q_f64(b + i))));
#endif
  for (; i < n; i++) h[i] = (float)(qsilu_d(a[i]) * b[i]);
}

/* QSwiGLU gate in float32 from double inputs: h = qsilu_f((float)a) * (float)b */
static inline void qswiglu_f_gate(const double *a, const double *b, float *h, size_t n) {
  RSILU_FP_OFF
  size_t i = 0;
#if RSILU_NEON
  for (; i + 8 <= n; i += 8) {
    const float32x4_t r0 = vmulq_f32(qsilu_f4(rsilu__ld4f(a + i)), rsilu__ld4f(b + i));
    const float32x4_t r1 = vmulq_f32(qsilu_f4(rsilu__ld4f(a + i + 4)), rsilu__ld4f(b + i + 4));
    vst1q_f32(h + i, r0);
    vst1q_f32(h + i + 4, r1);
  }
  for (; i + 4 <= n; i += 4) vst1q_f32(h + i, vmulq_f32(qsilu_f4(rsilu__ld4f(a + i)), rsilu__ld4f(b + i)));
#endif
  for (; i < n; i++) h[i] = qsilu_f((float)a[i]) * (float)b[i];
}

/* QSwiGLU gate in float32 from float inputs: h = qsilu_f(a) * b */
static inline void qswiglu_ff_gate(const float *a, const float *b, float *h, size_t n) {
  RSILU_FP_OFF
  size_t i = 0;
#if RSILU_NEON
  for (; i + 8 <= n; i += 8) {
    const float32x4_t r0 = vmulq_f32(qsilu_f4(vld1q_f32(a + i)), vld1q_f32(b + i));
    const float32x4_t r1 = vmulq_f32(qsilu_f4(vld1q_f32(a + i + 4)), vld1q_f32(b + i + 4));
    vst1q_f32(h + i, r0);
    vst1q_f32(h + i + 4, r1);
  }
  for (; i + 4 <= n; i += 4) vst1q_f32(h + i, vmulq_f32(qsilu_f4(vld1q_f32(a + i)), vld1q_f32(b + i)));
#endif
  for (; i < n; i++) h[i] = qsilu_f(a[i]) * b[i];
}

#ifdef __cplusplus
}
#endif
#endif /* QSILU_H */
