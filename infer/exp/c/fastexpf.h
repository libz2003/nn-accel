/* fastexpf.h -- fast e^x for float32, header-only C (C99/C11, also C++17). NOT correctly rounded: the float32 companion of
 * crexp.h for speed (softmax), with a measured maximum error of 1.035 ulp over all 2^32 float32 inputs (README.md).
 *
 *   float fastexpf(float x)                       scalar
 *   float32x4_t fastexpf_f4(float32x4_t x)        NEON, four lanes; each lane equals fastexpf bit for bit  (FASTEXPF_NEON)
 *   void fastexpf_array(const float *x, float *y, size_t n)   y[i] = fastexpf(x[i]); NEON when available; y == x is fine
 *   float fastexpf_portable(float x)              the same function without hardware fma (float32 fma emulated exactly in
 *                                                 binary64, the operation sequence of js/fastexpf.js); equal bits
 *   int fastexpf_selftest(void)                   number of wrong results on the built-in vectors (0 = this build is sound)
 *
 * Every entry point gives the same bits for every input (scalar = NEON lanes = array = portable = js/fastexpf.js; tested
 * on all 2^32 inputs in C and in JS; JS: NaN inputs give some NaN, payload not kept). This is a property of the
 * operation sequence, not of correct rounding: every step is one IEEE float32 operation (or an explicit fused
 * multiply-add) in round-to-nearest-even, so any conforming implementation of the same sequence gives the same bits.
 *
 * Method (constants: ../tools/fastexpf_constants.py, which checks them with mpmath; no library code copied):
 *   x = min(max(x, -110), 89)          e^-110 < 2^-158 rounds to +0 and e^89 > FLT_MAX is +inf, so the clamp does not
 *                                      change any result; NaN is handled separately (below)
 *   n = rint(RN(x * LOG2E))            ties to even; n in [-159, 128]
 *   r = fma(-n, LN2HI, x); r = fma(-n, LN2LO, r)        Cody-Waite reduction with two fused multiply-adds, |r| <= 0.3466
 *   q = C2 + r (C3 + r (C4 + r (C5 + r C6)))            Horner, four fma; minimax for the relative error of e^r
 *   p = 1 + fma(r*r, q, r)             e^r ~ 1 + r + r^2 q(r), p in [0.70, 1.42]
 *   y = p * 2^n                        |n| <= 125: n added to the exponent bits (exact, the result is normal);
 *                                      otherwise p * 2^n1 * 2^n2, n1 = floor(n/2), n2 = n - n1 (|n1|, |n2| <= 80): the
 *                                      first product is exact, the second rounds once (subnormal results, +0, +inf)
 *   Both scalings give the same bits whenever |n| <= 125 (both exact), so NEON may pick one per vector.
 *   Error (exhaustive, against RN(e^x) from crexp): < 1.0353 ulp (max 1.03523) for normal results, < 0.75 ulp for
 *   subnormal results; f is monotone (never decreases as x increases);
 *   the result is RN(e^x) for 99.2% of the inputs with normal results and otherwise one ulp away (README.md).
 *   Specials: e^(+-0) = 1, e^+inf = +inf, e^-inf = +0; x >= 0x1.62e43p+6 (88.7228394) gives +inf (as RN(e^x)), the
 *   largest finite result is at x = 0x1.62e42ep+6; x <= -0x1.9fe36ap+6 (-103.972084) gives +0; NaN gives the same NaN
 *   with the quiet bit set (sign and payload kept). errno / FP flags: not specified.
 *
 * Build requirements (as crexp.h):
 *   - no -ffast-math / -ffinite-math-only (#error), FLT_EVAL_METHOD == 0 (#error otherwise).
 *   - default floating-point environment: round to nearest, no flush-to-zero (FTZ would flush subnormal results), and on
 *     AArch64 FPCR.DN = 0 (the NEON path passes a NaN through its arithmetic: with "default NaN" mode a NaN lane would
 *     lose its payload; the scalar path does not depend on it).
 *   - no contraction or reassociation beyond the explicit fma: with GCC-compatible compilers every intermediate goes
 *     through an empty asm barrier ("+w" on aarch64, "+x" on x86_64, "+m" elsewhere), so -ffp-contract=off/on/fast,
 *     -O0..-O3, -ffp-model=fast, -funsafe-math-optimizations and -fno-honor-nans give the same bits (tested:
 *     tests/out/fastexpf_parity.json). NaN is recognised by its bit pattern, never by a floating-point comparison.
 *     MSVC: #pragma fp_contract(off), no barrier (untested). Other compilers: #error unless FASTEXPF_ASSUME_STRICT_FP.
 * Options:
 *   -DFASTEXPF_NO_NEON   no NEON (fastexpf_f4 not defined)
 *   -DFASTEXPF_NO_FMA    fastexpf = fastexpf_portable (automatic when the target has no hardware fma, e.g. x86_64 without -mfma)
 *   Tests only (results change on purpose): -DFASTEXPF_TEST_UNFUSED (portable path: product rounded before the add),
 *   -DFASTEXPF_TEST_C2_ULP (C2 one ulp smaller, all paths).
 */
#ifndef FASTEXPF_H
#define FASTEXPF_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__FAST_MATH__)
#error "fastexpf.h: -ffast-math rewrites the operation sequence; compile without it"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fastexpf.h: -ffinite-math-only breaks NaN / Inf handling; compile without it"
#endif
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0
#error "fastexpf.h: needs FLT_EVAL_METHOD == 0 (no excess precision, e.g. no x87); use SSE2 / NEON"
#endif

/* ---- fma, NEON */
#if !defined(FASTEXPF_NO_FMA) && (defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__) || defined(__ARM_FEATURE_FMA))
#define FASTEXPF_FMA 1
#if defined(__GNUC__)
#define FASTEXPF__FMAF(a, b, c) __builtin_fmaf((a), (b), (c))
#else
#define FASTEXPF__FMAF(a, b, c) fmaf((a), (b), (c))
#endif
#else
#define FASTEXPF_FMA 0
#endif
#if FASTEXPF_FMA && defined(__aarch64__) && defined(__ARM_NEON) && !defined(FASTEXPF_NO_NEON)
#define FASTEXPF_NEON 1
#include <arm_neon.h>
#else
#define FASTEXPF_NEON 0
#endif

/* ---- rint with ties to even (default rounding mode assumed for the fallback) */
#if defined(__has_builtin)
#if __has_builtin(__builtin_roundevenf)
#define FASTEXPF__RNDN(v) __builtin_roundevenf(v)
#endif
#endif
#ifndef FASTEXPF__RNDN
#define FASTEXPF__RNDN(v) nearbyintf(v)
#endif

/* ---- barriers: FASTEXPF__KEEP(v) passes v through an empty asm, so the compiler can neither fuse the operation that made
 * v with a later one nor rewrite algebra across it */
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#endif
#if defined(__GNUC__) && defined(__aarch64__)
#define FASTEXPF__KEEP(v) __asm__("" : "+w"(v))
#define FASTEXPF__KEEPI(v) __asm__("" : "+r"(v))
#elif defined(__GNUC__) && defined(__x86_64__)
#define FASTEXPF__KEEP(v) __asm__("" : "+x"(v))
#define FASTEXPF__KEEPI(v) __asm__("" : "+r"(v))
#elif defined(__GNUC__)
#define FASTEXPF__KEEP(v) __asm__("" : "+m"(v))
#define FASTEXPF__KEEPI(v) __asm__("" : "+m"(v))
#elif defined(_MSC_VER) || defined(FASTEXPF_ASSUME_STRICT_FP)
#define FASTEXPF__KEEP(v) ((void)0)
#define FASTEXPF__KEEPI(v) ((void)0)
#else
#error "fastexpf.h: unknown compiler: no barrier; compile without FP contraction / reassociation and define FASTEXPF_ASSUME_STRICT_FP"
#endif
#if defined(__clang__)
#define FASTEXPF__FP_OFF _Pragma("clang fp contract(off)")
#else
#define FASTEXPF__FP_OFF
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* BEGIN GENERATED by tools/fastexpf_constants.py -- do not edit by hand */
#define FASTEXPF__LOG2E 0x1.715476p+0f  /* RN24(1/ln2) = 1.4426950216293335 */
#define FASTEXPF__LN2HI 0x1.62e43p-1f  /* RN24(ln2) (21 significant bits) = 0.6931471824645996 */
#define FASTEXPF__LN2LO (-0x1.05c61p-29f)  /* RN24(ln2 - LN2HI) = -1.9046542121259336e-09 */
#define FASTEXPF__C2 0x1.fffffep-2f  /* minimax q(r), coefficient of r^0 (float32) = 0.4999999701976776 */
#define FASTEXPF__C3 0x1.555492p-3f  /* minimax q(r), coefficient of r^1 (float32) = 0.1666652113199234 */
#define FASTEXPF__C4 0x1.555682p-5f  /* minimax q(r), coefficient of r^2 (float32) = 0.04166722670197487 */
#define FASTEXPF__C5 0x1.1239b2p-7f  /* minimax q(r), coefficient of r^3 (float32) = 0.008368694223463535 */
#define FASTEXPF__C6 0x1.6bd8fep-10f  /* minimax q(r), coefficient of r^4 (float32) = 0.0013879685429856181 */
/* self-test: input bits and fastexpf's result bits (exact model tools/fastexpf_model.py; NaN -> quiet NaN, same sign / payload) */
#define FASTEXPF__NST 77
static const uint32_t fastexpf__st[FASTEXPF__NST][2] = {
  {0x00000000u, 0x3f800000u}, {0x80000000u, 0x3f800000u}, {0x00000001u, 0x3f800000u}, {0x80000001u, 0x3f800000u},
  {0x007fffffu, 0x3f800000u}, {0x80800000u, 0x3f800000u}, {0x33800000u, 0x3f800000u}, {0xb3800000u, 0x3f7fffffu},
  {0x3f800000u, 0x402df854u}, {0xbf800000u, 0x3ebc5ab2u}, {0x3f000000u, 0x3fd3094cu}, {0xbf000000u, 0x3f1b4598u},
  {0x40000000u, 0x40ec7326u}, {0x41200000u, 0x46ac14eeu}, {0xc1200000u, 0x383e6bceu}, {0xc1a00000u, 0x310da433u},
  {0xc2480000u, 0x1b692bebu}, {0xc0bb7f04u, 0x3b3aff96u}, {0x41d5d730u, 0x52bd24e6u}, {0xc2b00d32u, 0x0040405au},
  {0xc16912cdu, 0x34fd331au}, {0x42b17217u, 0x7f7fff84u}, {0x42b17218u, 0x7f800000u}, {0x42b20000u, 0x7f800000u},
  {0x42c80000u, 0x7f800000u}, {0x7f7fffffu, 0x7f800000u}, {0x7f800000u, 0x7f800000u}, {0xc2aeac4fu, 0x00800026u},
  {0xc2aeac50u, 0x007fffe6u}, {0xc2cff1b3u, 0x00000001u}, {0xc2cff1b4u, 0x00000001u}, {0xc2cff1b5u, 0x00000000u},
  {0xc2ce8ed0u, 0x00000001u}, {0xc2dc0000u, 0x00000000u}, {0xc2dc0001u, 0x00000000u}, {0xc47a0000u, 0x00000000u},
  {0xff7fffffu, 0x00000000u}, {0xff800000u, 0x00000000u}, {0x42adfadcu, 0x7e35046cu}, {0x42adfaddu, 0x7e3504c6u},
  {0x42adfadeu, 0x7e350520u}, {0xc2adfadcu, 0x00b5057bu}, {0xc2adfaddu, 0x00b50520u}, {0xc2adfadeu, 0x00b504c6u},
  {0x42b00000u, 0x7ef882b7u}, {0xc2ae0000u, 0x00b33687u}, {0xc2c80000u, 0x0000001bu}, {0x3eb17218u, 0x3fb504f3u},
  {0x3f851592u, 0x403504f3u}, {0x3fddce9eu, 0x40b504f3u}, {0xbeb17218u, 0x3f3504f3u}, {0xbf851592u, 0x3eb504f3u},
  {0xbfddce9eu, 0x3e3504f3u}, {0xc2a2e3bcu, 0x04b504f3u}, {0xc278258eu, 0x12b504ddu}, {0xc23b2656u, 0x1db504d3u},
  {0xc2359ac4u, 0x1eb5050bu}, {0xc2300f34u, 0x1fb504e9u}, {0xc219e0f1u, 0x23b504e9u}, {0xc1cff1b4u, 0x2cb504f5u},
  {0xc1b9c371u, 0x2eb504f5u}, {0xc1a3952eu, 0x30b504f5u}, {0xc18d66ebu, 0x32b504f5u}, {0x40bc8939u, 0x43b504f1u},
  {0x40e8e5bfu, 0x44b504f1u}, {0x4192f27cu, 0x4cb504f7u}, {0x41a920bfu, 0x4eb504f7u}, {0x41bf4f02u, 0x50b504f7u},
  {0x41d57d45u, 0x52b504f7u}, {0x4227bddbu, 0x5db50503u}, {0x423dec1eu, 0x61b50503u}, {0x426fd434u, 0x6ab504e1u},
  {0x426fd435u, 0x6ab5050eu}, {0x7fc00000u, 0x7fc00000u}, {0xffc01234u, 0xffc01234u}, {0x7f800001u, 0x7fc00001u},
  {0xff812345u, 0xffc12345u},
};
/* END GENERATED */

#ifdef FASTEXPF_TEST_C2_ULP
#define FASTEXPF__C2X (FASTEXPF__C2 - 0x1p-25f) /* test only: one ulp down (C2 is in [2^-2, 2^-1)) */
#else
#define FASTEXPF__C2X FASTEXPF__C2
#endif

static inline uint32_t fastexpf__bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float fastexpf__flt(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline float fastexpf__kf(float v) { FASTEXPF__KEEP(v); return v; }
static inline double fastexpf__kd(double v) { FASTEXPF__KEEP(v); return v; }

/* NaN by the bit pattern, through an integer barrier (a floating-point x != x may be folded away under -fno-honor-nans) */
static inline int fastexpf__isnan(float x) {
  uint32_t u = fastexpf__bits(x);
  FASTEXPF__KEEPI(u);
  return (u & 0x7fffffffu) > 0x7f800000u;
}

/* p * 2^n, p in [0.70, 1.42], n integer in [-159, 128] */
static inline float fastexpf__scale(float p, int32_t n) {
  if (n >= -125 && n <= 125) return fastexpf__flt(fastexpf__bits(p) + ((uint32_t)n << 23)); /* exact, normal */
  {
    const int32_t n1 = (n - (n & 1)) / 2, n2 = n - n1; /* n1 = floor(n / 2) */
    const float s1 = fastexpf__flt((uint32_t)(n1 + 127) << 23), s2 = fastexpf__flt((uint32_t)(n2 + 127) << 23);
    return fastexpf__kf(fastexpf__kf(p * s1) * s2); /* the first product is exact, the second rounds once */
  }
}

/* ---- portable float32 fma: RN24(a b + c) for finite float32 a, b, c, using binary64 only.
 * p = a b is exact (48 bits); s = RN53(p + c) and its exact error e (TwoSum). If RN24(s) != RN24(p + c), a float32
 * rounding boundary lies between p + c and s or at s; boundaries are binary64 numbers and RN53 is monotone, so s is
 * exactly that boundary and e != 0. Then s is the midpoint of m = RN24(s) and o = 2s - m (exact, a float32), and the
 * correct result is the one on the side of e. Overflow: the boundary 2^128 - 2^103 rounds to inf; just below it is
 * FLT_MAX. Same algorithm as fma32 in js/fastexpf.js. */
static inline float fastexpf__fma_emu(float a, float b, float c) {
  const double p = fastexpf__kd((double)a * (double)b);
#ifdef FASTEXPF_TEST_UNFUSED
  return (float)fastexpf__kd((double)(float)p + (double)c); /* negative control: product rounded first */
#else
  const double cd = (double)c;
  const double s = fastexpf__kd(p + cd);
  const float m = (float)s;
  if ((double)m == s) return m; /* s is a float32: RN24(p + c) = s */
  {
    const double bb = fastexpf__kd(s - p);
    const double e = fastexpf__kd(fastexpf__kd(p - fastexpf__kd(s - bb)) + fastexpf__kd(cd - bb));
    if (e == 0) return m;
    if ((fastexpf__bits(m) & 0x7fffffffu) == 0x7f800000u) { /* m = +-inf: |s| >= 2^128 - 2^103 (bit test: no Inf folding) */
      if (fabs(s) == 0x1.ffffffp+127 && (e < 0) != (s < 0)) return s > 0 ? FLT_MAX : -FLT_MAX;
      return m;
    }
    {
      const double o = fastexpf__kd(fastexpf__kd(2.0 * s) - (double)m);
      if ((double)(float)o == o) return e > 0 ? (o > (double)m ? (float)o : m) : (o < (double)m ? (float)o : m);
    }
    return m;
  }
#endif
}

/* ---- the portable path (also the JS algorithm); x is not NaN */
static inline float fastexpf__core_emu(float x) {
  FASTEXPF__FP_OFF
  x = x < -110.0f ? -110.0f : x;
  x = x > 89.0f ? 89.0f : x;
  {
    const float n = fastexpf__kf(FASTEXPF__RNDN(fastexpf__kf(x * FASTEXPF__LOG2E)));
    float r = fastexpf__fma_emu(-n, FASTEXPF__LN2HI, x);
    r = fastexpf__fma_emu(-n, FASTEXPF__LN2LO, r);
    float q = fastexpf__fma_emu(FASTEXPF__C6, r, FASTEXPF__C5);
    q = fastexpf__fma_emu(q, r, FASTEXPF__C4);
    q = fastexpf__fma_emu(q, r, FASTEXPF__C3);
    q = fastexpf__fma_emu(q, r, FASTEXPF__C2X);
    {
      const float r2 = fastexpf__kf(r * r);
      const float p = fastexpf__kf(1.0f + fastexpf__fma_emu(r2, q, r));
      return fastexpf__scale(p, (int32_t)n);
    }
  }
}

static inline float fastexpf_portable(float x) {
  if (fastexpf__isnan(x)) return fastexpf__flt(fastexpf__bits(x) | 0x00400000u);
  return fastexpf__core_emu(x);
}

#if FASTEXPF_FMA
/* ---- scalar with hardware fma; x is not NaN */
static inline float fastexpf__core(float x) {
  FASTEXPF__FP_OFF
  x = x < -110.0f ? -110.0f : x;
  x = x > 89.0f ? 89.0f : x;
  {
    const float n = fastexpf__kf(FASTEXPF__RNDN(fastexpf__kf(x * FASTEXPF__LOG2E)));
    float r = fastexpf__kf(FASTEXPF__FMAF(-n, FASTEXPF__LN2HI, x));
    r = fastexpf__kf(FASTEXPF__FMAF(-n, FASTEXPF__LN2LO, r));
    float q = fastexpf__kf(FASTEXPF__FMAF(FASTEXPF__C6, r, FASTEXPF__C5));
    q = fastexpf__kf(FASTEXPF__FMAF(q, r, FASTEXPF__C4));
    q = fastexpf__kf(FASTEXPF__FMAF(q, r, FASTEXPF__C3));
    q = fastexpf__kf(FASTEXPF__FMAF(q, r, FASTEXPF__C2X));
    {
      const float r2 = fastexpf__kf(r * r);
      const float p = fastexpf__kf(1.0f + fastexpf__kf(FASTEXPF__FMAF(r2, q, r)));
      return fastexpf__scale(p, (int32_t)n);
    }
  }
}

static inline float fastexpf(float x) {
  if (fastexpf__isnan(x)) return fastexpf__flt(fastexpf__bits(x) | 0x00400000u);
  return fastexpf__core(x);
}
#else
static inline float fastexpf(float x) { return fastexpf_portable(x); }
#endif

#if FASTEXPF_NEON
/* ---- NEON, four lanes: the scalar operations lane by lane (no lane looks at another lane, except for choosing the
 * scaling, which gives the same bits either way). NaN: FMAX / FMIN and the arithmetic pass the quieted input NaN on
 * (FPCR.DN = 0), and the integer scaling adds 0 for it (FCVTZS(NaN) = 0). */
static inline float32x4_t fastexpf__k4(float32x4_t v) { FASTEXPF__KEEP(v); return v; }

static inline float32x4_t fastexpf_f4(float32x4_t x) {
  FASTEXPF__FP_OFF
  x = fastexpf__k4(vminq_f32(vmaxq_f32(x, vdupq_n_f32(-110.0f)), vdupq_n_f32(89.0f)));
  {
    const float32x4_t n = fastexpf__k4(vrndnq_f32(fastexpf__k4(vmulq_f32(x, vdupq_n_f32(FASTEXPF__LOG2E)))));
    float32x4_t r = fastexpf__k4(vfmsq_f32(x, n, vdupq_n_f32(FASTEXPF__LN2HI)));
    r = fastexpf__k4(vfmsq_f32(r, n, vdupq_n_f32(FASTEXPF__LN2LO)));
    float32x4_t q = fastexpf__k4(vfmaq_f32(vdupq_n_f32(FASTEXPF__C5), vdupq_n_f32(FASTEXPF__C6), r));
    q = fastexpf__k4(vfmaq_f32(vdupq_n_f32(FASTEXPF__C4), q, r));
    q = fastexpf__k4(vfmaq_f32(vdupq_n_f32(FASTEXPF__C3), q, r));
    q = fastexpf__k4(vfmaq_f32(vdupq_n_f32(FASTEXPF__C2X), q, r));
    {
      const float32x4_t r2 = fastexpf__k4(vmulq_f32(r, r));
      const float32x4_t p = fastexpf__k4(vaddq_f32(vdupq_n_f32(1.0f), fastexpf__k4(vfmaq_f32(r, r2, q))));
      const int32x4_t ni = vcvtq_s32_f32(n); /* exact (n is an integer, |n| <= 159); NaN -> 0 */
      const uint32x4_t big = vcgtq_u32(vreinterpretq_u32_s32(vabsq_s32(ni)), vdupq_n_u32(125));
      if (vmaxvq_u32(big) == 0) return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(ni, 23)));
      {
        /* n1 = floor(n / 2) (arithmetic shift), n2 = n - n1; 2^n1, 2^n2 are normal */
        const int32x4_t n1 = vshrq_n_s32(ni, 1), n2 = vsubq_s32(ni, n1);
        const float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
        const float32x4_t s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
        return fastexpf__k4(vmulq_f32(fastexpf__k4(vmulq_f32(p, s1)), s2));
      }
    }
  }
}
#endif

/* ---- arrays */
static inline void fastexpf_array(const float *x, float *y, size_t n) {
  size_t i = 0;
#if FASTEXPF_NEON
  for (; i + 8 <= n; i += 8) {
    const float32x4_t a = fastexpf_f4(vld1q_f32(x + i)), b = fastexpf_f4(vld1q_f32(x + i + 4));
    vst1q_f32(y + i, a);
    vst1q_f32(y + i + 4, b);
  }
  for (; i + 4 <= n; i += 4) vst1q_f32(y + i, fastexpf_f4(vld1q_f32(x + i)));
#endif
  for (; i < n; i++) y[i] = fastexpf(x[i]);
}

/* number of wrong results on the built-in vectors: scalar, portable, array, and NEON with the input in each lane (the
 * other lanes 0.5, -100 (forces the two-step scaling for the whole vector) and NaN); 0 = this build is sound. Inputs are
 * read through a volatile copy, so the run-time code is tested, not a compile-time evaluation. */
static inline int fastexpf_selftest(void) {
  int i, bad = 0;
  for (i = 0; i < FASTEXPF__NST; i++) {
    volatile uint32_t xb = fastexpf__st[i][0];
    const float x = fastexpf__flt(xb);
    const uint32_t want = fastexpf__st[i][1];
    float ya[1];
    fastexpf_array(&x, ya, 1);
    if (fastexpf__bits(fastexpf(x)) != want) bad++;
    if (fastexpf__bits(fastexpf_portable(x)) != want) bad++;
    if (fastexpf__bits(ya[0]) != want) bad++;
#if FASTEXPF_NEON
    {
      int k;
      for (k = 0; k < 4; k++) {
        float in[4] = {0.5f, -100.0f, 0.0f, 0.5f}, out[4];
        in[2] = fastexpf__flt(0x7fc00000u);
        in[k] = x;
        vst1q_f32(out, fastexpf_f4(vld1q_f32(in)));
        if (fastexpf__bits(out[k]) != want) bad++;
      }
    }
#endif
  }
  return bad;
}

#ifdef __cplusplus
}
#endif
#endif /* FASTEXPF_H */
