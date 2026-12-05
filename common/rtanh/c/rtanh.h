/* rtanh.h — RTanh, the rational tanh of the MLP activation "tanh", header-only C (C99/C11, also usable from C++).
 * Needs common/rsilu/c/rsilu.h. If rsilu.h was included before (RSILU_H defined, e.g. by nnx_internal.h), this header does not
 * open it again; otherwise it includes it by its path relative to this file ("../../rsilu/c/rsilu.h": the library layout
 * common/rtanh/c next to common/rsilu/c). So a copy of this header in a flat include folder works when rsilu.h is included first.
 *
 *   RTanh(x) = x P(s) / Q(s),  s = x^2,  P(s) = 1 + p1 s + ... + p9 s^9,  Q(s) = 1 + q1 s + ... + q10 s^10    for |x| <= c = 19.0625
 *            = +-1 (the sign of x) for |x| > c;   the result is clamped to [-1, 1]
 *
 * The (9,10) rational with the minimax RELATIVE error against tanh on [0, 19.0625] (tools/remez.py; constants: ../rtanh.json).
 * The double function below (constants, operation order, special cases) IS the definition; it is not libm's tanh and not correctly
 * rounded: its relative error against the true tanh is proven <= 2.917e-15 (26.27 ulp; ../proof/ item 4) for every non-NaN double
 * and measured max 8.84 ulp = 9.813e-16 relative at x = 15.68677 over every float32 in [2^-29, 32) (../tests/out/accuracy_f32.json).
 * It is odd bit for bit and |RTanh| <= 1. It is monotone for |x| <= 2^-30, where it is x exactly (../proof/ item 2); above that it is
 * NOT monotone in double: a drop between neighbouring doubles can occur only where the computed Q steps up (the argument:
 * ../proof/README.md, item 6), the first one at |x| = 2.6178217030016602e-08 (every step of the computed Q in [2^-30, 2^-14]
 * enumerated: ../proof/ item 6); measured up to 13 ulp along consecutive doubles (at x = 17.0000000140) and up to 12 ulp on float32
 * inputs; proven < 52.55 ulp (../proof/ item 6). For every float32 input x the
 * float32 store (float)RTanh(x) is the correctly rounded float32 tanh of x, proven over all 2^32 patterns (../proof/ item 5), so z is
 * monotone on float32 inputs. Float32 inputs only: for doubles x near atanh(1 - 2^-25), where tanh x lies within the function's
 * error of the float32 midpoint 1 - 2^-25, z can differ from the correctly rounded float32 tanh.
 *
 * Canonical evaluation (every function below follows it; js/rtanh.js and python/rtanh.py give bit-identical results):
 *   a = |x|; if (a > c) return x < 0 ? -1 : 1      (NaN > c is false: NaN goes on and stays NaN)
 *   s = x*x
 *   P = p9*s; P = P + p8; P = P*s; P = P + p7; ...; P = P*s; P = P + p0      Horner in s: every product is rounded (barrier) before
 *   Q = q10*s; Q = Q + q9; Q = Q*s; Q = Q + q8; ...; Q = Q*s; Q = Q + q0     its add, never fused (no fma); p0 = q0 = 1
 *   y = x*P (rounded: barrier);  y = y / Q            one IEEE division (not a multiply by 1/Q)
 *   y = y > 1 ? 1 : y;  y = y < -1 ? -1 : y           compare and select (NaN stays NaN)
 * Special values: RTanh(+-0) = +-0; NaN -> NaN; +-inf -> +-1; |x| <= 2^-30 (subnormal x included) gives x exactly (the computed
 * P and Q are exactly 1: ../proof/ item 2); IEEE subnormals throughout (no flush to zero: needs FPCR.FZ = 0 / no DAZ).
 *
 * API (all static inline):
 *   double rtanh_d(double x)                                    canonical double
 *   float64x2_t rtanh_d2(float64x2_t x)                         NEON, bit-identical to rtanh_d per lane       (only when RSILU_NEON)
 *   void rtanh_d_array  (const double *x, double *y, size_t n)  y[i] = rtanh_d(x[i])
 *   void rtanh_d_store_f(const double *x, float  *y, size_t n)  y[i] = (float)rtanh_d(x[i])
 *   Array helpers use NEON when available (scalar tail), else the scalar function; results are identical either way. In-place use
 *   (y == x) of rtanh_d_array is fine; partially overlapping arrays are not. There is no float32-arithmetic variant: the MLP computes
 *   its activations in double and only stores z = (float)t.
 *
 * Build requirements and options: those of rsilu.h, whose machinery this header uses (the -ffast-math / -ffinite-math-only /
 * FLT_EVAL_METHOD #errors, the RSILU_KEEP asm barriers against fused multiply-add under any -ffp-contract, RSILU_NEON /
 * -DRSILU_NO_NEON, RSILU_NO_BARRIER, RSILU_GENERIC_BARRIER, RSILU_ASSUME_NO_CONTRACT). Barriers: after every product that an add or
 * the divide follows (the 9 + 10 Horner products and y = x*P). In addition each function starts with RTANH_FP_OFF: with clang the
 * pragmas fp contract(off), fp reassociate(off) and fp reciprocal(off), so that -fassociative-math, -freciprocal-math,
 * -funsafe-math-optimizations and -ffp-model=fast (which define no macro and so cannot be refused) do not reorder the Horner steps
 * or turn y / Q into y * (1/Q) here (tests/run_parity.sh builds with them; -DRTANH_TEST_NO_FP_PRAGMA, tests only, leaves the last
 * two pragmas out).
 * -fno-honor-nans alone is NOT detected (clang defines no macro for it) and can break NaN results: never use it.
 */
#ifndef RTANH_H
#define RTANH_H

#ifndef RSILU_H
#include "../../rsilu/c/rsilu.h"
#endif

/* BEGIN GENERATED constants: tools/make_rtanh.py from ../rtanh.json (do not edit; make_rtanh.py --check verifies) */
#define RTANH_C 19.0625                       /* 0x1.3100000000000p+4 = bits 4033100000000000 */
#define RTANH_P0 1.0                          /* 0x1.0000000000000p+0 = bits 3ff0000000000000 */
#define RTANH_P1 0.15268355069483414          /* 0x1.38b22746f8c5ap-3 = bits 3fc38b22746f8c5a */
#define RTANH_P2 0.006107007498212229         /* 0x1.903a957b3316bp-8 = bits 3f7903a957b3316b */
#define RTANH_P3 9.869771646332588e-05        /* 0x1.9df7ddb8ba369p-14 = bits 3f19df7ddb8ba369 */
#define RTANH_P4 7.59538229562879e-07         /* 0x1.97c623af441c4p-21 = bits 3ea97c623af441c4 */
#define RTANH_P5 2.959095880512105e-09        /* 0x1.96b1ee35ac003p-29 = bits 3e296b1ee35ac003 */
#define RTANH_P6 5.81317316683105e-12         /* 0x1.9910d16a8a3fcp-38 = bits 3d99910d16a8a3fc */
#define RTANH_P7 5.371416647256026e-15        /* 0x1.830d25f0c6915p-48 = bits 3cf830d25f0c6915 */
#define RTANH_P8 1.9624829919124216e-18       /* 0x1.219c82e035bc8p-59 = bits 3c4219c82e035bc8 */
#define RTANH_P9 1.8190152712297814e-22       /* 0x1.b7cf978146a78p-73 = bits 3b6b7cf978146a78 */
#define RTANH_Q0 1.0                          /* 0x1.0000000000000p+0 = bits 3ff0000000000000 */
#define RTANH_Q1 0.48601688402816745          /* 0x1.f1ae68f8d1b82p-2 = bits 3fdf1ae68f8d1b82 */
#define RTANH_Q2 0.03477930217426812          /* 0x1.1ce97bad515f9p-5 = bits 3fa1ce97bad515f9 */
#define RTANH_Q3 0.0008578012057175972        /* 0x1.c1bc21000ddddp-11 = bits 3f4c1bc21000dddd */
#define RTANH_Q4 9.447077502766665e-06        /* 0x1.3cfdc7202667ap-17 = bits 3ee3cfdc7202667a */
#define RTANH_Q5 5.155968429957515e-08        /* 0x1.bae4f1dff70bfp-25 = bits 3e6bae4f1dff70bf */
#define RTANH_Q6 1.4324804895775072e-10       /* 0x1.3b017b845d1aap-33 = bits 3de3b017b845d1aa */
#define RTANH_Q7 1.956498067082803e-13        /* 0x1.b8906f4ca2032p-43 = bits 3d4b8906f4ca2032 */
#define RTANH_Q8 1.1732931057274038e-16       /* 0x1.0e8b001e5df56p-53 = bits 3ca0e8b001e5df56 */
#define RTANH_Q9 2.3611014141765093e-20       /* 0x1.bdffdbc633912p-66 = bits 3bdbdffdbc633912 */
#define RTANH_Q10 6.737970004736697e-25       /* 0x1.a10f6581b3021p-81 = bits 3aea10f6581b3021 */
/* END GENERATED constants */

#if defined(__clang__) && !defined(RTANH_TEST_NO_FP_PRAGMA)
#define RTANH_FP_OFF RSILU_FP_OFF _Pragma("clang fp reassociate(off)") _Pragma("clang fp reciprocal(off)")
#else
#define RTANH_FP_OFF RSILU_FP_OFF
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------- double, scalar */
static inline double rtanh_d(double x) {
  RTANH_FP_OFF
  const double a = fabs(x);
  if (a > RTANH_C) return x < 0 ? -1.0 : 1.0;
  const double s = x * x;
  double P = RTANH_P9 * s; RSILU_KEEP(P); P = P + RTANH_P8;
  P = P * s; RSILU_KEEP(P); P = P + RTANH_P7;
  P = P * s; RSILU_KEEP(P); P = P + RTANH_P6;
  P = P * s; RSILU_KEEP(P); P = P + RTANH_P5;
  P = P * s; RSILU_KEEP(P); P = P + RTANH_P4;
  P = P * s; RSILU_KEEP(P); P = P + RTANH_P3;
  P = P * s; RSILU_KEEP(P); P = P + RTANH_P2;
  P = P * s; RSILU_KEEP(P); P = P + RTANH_P1;
  P = P * s; RSILU_KEEP(P); P = P + RTANH_P0;
  double Q = RTANH_Q10 * s; RSILU_KEEP(Q); Q = Q + RTANH_Q9;
  Q = Q * s; RSILU_KEEP(Q); Q = Q + RTANH_Q8;
  Q = Q * s; RSILU_KEEP(Q); Q = Q + RTANH_Q7;
  Q = Q * s; RSILU_KEEP(Q); Q = Q + RTANH_Q6;
  Q = Q * s; RSILU_KEEP(Q); Q = Q + RTANH_Q5;
  Q = Q * s; RSILU_KEEP(Q); Q = Q + RTANH_Q4;
  Q = Q * s; RSILU_KEEP(Q); Q = Q + RTANH_Q3;
  Q = Q * s; RSILU_KEEP(Q); Q = Q + RTANH_Q2;
  Q = Q * s; RSILU_KEEP(Q); Q = Q + RTANH_Q1;
  Q = Q * s; RSILU_KEEP(Q); Q = Q + RTANH_Q0;
  double y = x * P; RSILU_KEEP(y);
  y = y / Q;
  y = y > 1.0 ? 1.0 : y;
  y = y < -1.0 ? -1.0 : y;
  return y;
}

#if RSILU_NEON
/* ---------------------------------------------------------------- NEON, double x2 (RSILU_MA2: acc = acc*s; barrier; acc = acc + c) */
static inline float64x2_t rtanh_d2(float64x2_t x) {
  RTANH_FP_OFF
  const float64x2_t one = vdupq_n_f64(1.0), mone = vdupq_n_f64(-1.0);
  const float64x2_t s = vmulq_f64(x, x);
  float64x2_t P = vmulq_f64(vdupq_n_f64(RTANH_P9), s); RSILU_KEEP(P); P = vaddq_f64(P, vdupq_n_f64(RTANH_P8));
  RSILU_MA2(P, s, RTANH_P7);
  RSILU_MA2(P, s, RTANH_P6);
  RSILU_MA2(P, s, RTANH_P5);
  RSILU_MA2(P, s, RTANH_P4);
  RSILU_MA2(P, s, RTANH_P3);
  RSILU_MA2(P, s, RTANH_P2);
  RSILU_MA2(P, s, RTANH_P1);
  RSILU_MA2(P, s, RTANH_P0);
  float64x2_t Q = vmulq_f64(vdupq_n_f64(RTANH_Q10), s); RSILU_KEEP(Q); Q = vaddq_f64(Q, vdupq_n_f64(RTANH_Q9));
  RSILU_MA2(Q, s, RTANH_Q8);
  RSILU_MA2(Q, s, RTANH_Q7);
  RSILU_MA2(Q, s, RTANH_Q6);
  RSILU_MA2(Q, s, RTANH_Q5);
  RSILU_MA2(Q, s, RTANH_Q4);
  RSILU_MA2(Q, s, RTANH_Q3);
  RSILU_MA2(Q, s, RTANH_Q2);
  RSILU_MA2(Q, s, RTANH_Q1);
  RSILU_MA2(Q, s, RTANH_Q0);
  float64x2_t y = vmulq_f64(x, P); RSILU_KEEP(y);
  y = vdivq_f64(y, Q);
  y = vbslq_f64(vcgtq_f64(y, one), one, y);
  y = vbslq_f64(vcltq_f64(y, mone), mone, y);
  /* |x| > c: +-1 by the sign of x (the lanes computed above are discarded; NaN lanes are not > c and keep y = NaN) */
  const uint64x2_t big = vcgtq_f64(vabsq_f64(x), vdupq_n_f64(RTANH_C));
  const float64x2_t sg = vbslq_f64(vcltq_f64(x, vdupq_n_f64(0.0)), mone, one);
  return vbslq_f64(big, sg, y);
}
#endif /* RSILU_NEON */

/* ---------------------------------------------------------------- arrays */
static inline void rtanh_d_array(const double *x, double *y, size_t n) {
  size_t i = 0;
#if RSILU_NEON
  for (; i + 4 <= n; i += 4) {
    const float64x2_t r0 = rtanh_d2(vld1q_f64(x + i)), r1 = rtanh_d2(vld1q_f64(x + i + 2));
    vst1q_f64(y + i, r0);
    vst1q_f64(y + i + 2, r1);
  }
  for (; i + 2 <= n; i += 2) vst1q_f64(y + i, rtanh_d2(vld1q_f64(x + i)));
#endif
  for (; i < n; i++) y[i] = rtanh_d(x[i]);
}

static inline void rtanh_d_store_f(const double *x, float *y, size_t n) {
  size_t i = 0;
#if RSILU_NEON
  for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vcvt_high_f32_f64(vcvt_f32_f64(rtanh_d2(vld1q_f64(x + i))), rtanh_d2(vld1q_f64(x + i + 2))));
  for (; i + 2 <= n; i += 2) vst1_f32(y + i, vcvt_f32_f64(rtanh_d2(vld1q_f64(x + i))));
#endif
  for (; i < n; i++) y[i] = (float)rtanh_d(x[i]);
}

#ifdef __cplusplus
}
#endif
#endif /* RTANH_H */
