/* crexp.h -- correctly rounded e^x for binary64, header-only C (C99/C11, also C++).
 *
 *   double crexp(double x)                      RN(e^x): round-to-nearest-even of the exact e^x, for every double x
 *   float64x2_t crexp_d2(float64x2_t x)         NEON, two lanes; equal to crexp lane by lane       (only when CREXP_NEON)
 *   void crexp_array(const double *x, double *y, size_t n)   y[i] = crexp(x[i]); NEON when available; y == x is fine
 *   int crexp_selftest(void)                    number of wrong results on 48 built-in inputs and 3 NaN bit patterns
 *                                               (0 = this build is sound)
 *
 * Correct rounding makes the result unique: this header (scalar, NEON, with or without fma) and js/crexp.js give the
 * same bits for every input, independent of any libm or JS engine. Specials: e^NaN = NaN (quiet), e^+inf = +inf,
 * e^-inf = +0, e^(+-0) = 1, overflow gives +inf (x > 709.782712893384), results below 2^-1022 are correctly rounded
 * subnormals, and +0 for x <= -745.1332191019412. errno and the FP exception flags are not specified.
 *
 * Method (all constants from ../tools/gen_constants.py, mpmath; nothing copied from another library):
 *   fast path (|x| <= 708): Tang's table method with N = 128.
 *     kd = round(x * 128/ln2), r = x - kd * ln2/128 (|r| <= RMAX = ln2/256 (1 + 2^-33)), kd = 128 q + j,
 *     e^x = 2^q * 2^(j/128) * e^r,  2^(j/128) = Th + Tl (double-double table),
 *     e^r - 1 = rh + rh^2/2 + rh^3 (c3 + c4 rh + c5 rh^2 + c6 rh^3) (weighted minimax; error <= 2^-77.19 with the
 *     double coefficients, rigorous grid bound),
 *     result s + yl (double-double) with |s + yl - e^x / 2^q| <= 2^-75.73 (absolute; e^x / 2^q in [0.997, 1.995];
 *     2^-75.76 for the no-fma path),
 *     a bound proved step by step in tools/gen_constants.py (fast_bound) and README.md. Exactness used: rh = fma(-kd,
 *     L1, x) is exact (x and kd*L1 are multiples of 2^-61, |rh| < 2^-8.5); rh - ph and Th - s are exact (Sterbenz), so
 *     e1 = fma(rh/2, rh, rh - ph) and e2 = fma(Th, ph, Th - s) are the rounding errors of ph = RN(rh + rh^2/2) and
 *     s = RN(Th + Th ph) up to 2^-106 (no fma: Dekker products, Fast2Sum, TwoSum). Terms (log2, absolute): polynomial
 *     -77.19 (x |Th + Tl| < 1.99), its evaluation -79.4, pl rounding -80.5, reconstruction -80.1, reduction -98.5,
 *     table -106. The bound is nearly attained: a directed search (tests/fast_err_search.c: j near 127, |r| near
 *     RMAX, 1.9e10 samples, maxima checked with mpmath) finds 2^-75.796 (fma) and 2^-75.825 (no fma); the proven
 *     bounds are only 4.7% higher. So correctness rests on the proof, not on measured headroom: after any change to E,
 *     the polynomial or the order of operations, rerun tools/gen_constants.py (it asserts E >= bound + test slack).
 *     Rounding test: if RN(s + RN(yl + E)) == RN(s + RN(yl - E)) (E = 0x1.4p-76 = 2^-75.68 covers the bound and the
 *     rounding of yl +- E), RN is monotone, so that common value is RN(e^x / 2^q); scaling by 2^q is exact (|x| <= 708
 *     keeps every result normal). The test fails with probability ~2E/ulp ~ 2^-22.7 for random inputs (measured ~1.2e-7).
 *   accurate path (test failed, or 708 < |x| within the finite range): unsigned integer fixed point with F = 192
 *     fractional bits: k = floor(x/ln2), R = x - k ln2 in [0, ln2) (x is exact in fixed point), e^(R/256) by Taylor
 *     (degree 17, all truncations downward), then 8 squarings. |P - e^r 2^F| < 4096 units, i.e. relative error
 *     < 2^-180. The hardest input of CORE-MATH's hard-case list needs 2^-112.3 (58.3 identical bits after the round
 *     bit; README.md). If even that were ambiguous (never observed), it reruns with F = 384 (error < 2^-372).
 *     That ambiguity branch is exercised by the CREXP_TEST_AMBIG test build (below).
 *
 * Build requirements:
 *   - no -ffast-math / -ffinite-math-only (#error), FLT_EVAL_METHOD == 0 (#error otherwise: no x87).
 *     -fno-honor-nans alone defines no macro; NaN is recognised by its bit pattern (through a volatile copy) before any
 *     floating-point comparison, so such builds still return NaN for NaN (tested). For an unknown compiler or flag set,
 *     call crexp_selftest() once at startup (its NaN check is bit-based too).
 *   - error-free transformations must not be rewritten: with GCC-compatible compilers every operation whose exact
 *     rounding matters is followed by an empty asm barrier (register constraint "+w" on aarch64, "+x" on x86_64, a
 *     memory round trip "+m" elsewhere). Results are then the same under -ffp-contract=off/on/fast, -O0..-O3,
 *     -ffp-model=fast and -funsafe-math-optimizations (all tested; see tests/out/parity.json).
 *     MSVC: #pragma fp_contract(off), no barrier (untested; do not use /fp:fast). Other compilers: #error unless
 *     CREXP_ASSUME_STRICT_FP (no contraction, no reassociation) is defined.
 * Options:
 *   -DCREXP_NO_NEON   no NEON (crexp_d2 is not defined; crexp_array uses the scalar function)
 *   -DCREXP_NO_FMA    portable path without fma (Dekker products; the same operation sequence as js/crexp.js).
 *                     Chosen automatically when the target has no hardware fma (e.g. x86_64 without -mfma).
 *   -DCREXP_MP32      32-bit limbs in the accurate path (automatic when there is no unsigned __int128)
 *   -DCREXP_STATS     count slow-path calls in crexp_stats[] (tests)
 *   -DCREXP_TEST_AMBIG  tests only: the accurate path's first level runs at F = 128 with a window of 2^62 units
 *                     (2^-66 relative), so its ambiguous branch really runs: nearly every input that failed the fast
 *                     path's test (they lie within ~2E of a midpoint) and ~1e-4 of the others go on to F = 384;
 *                     results must not change
 */
#ifndef CREXP_H
#define CREXP_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__FAST_MATH__)
#error "crexp.h: -ffast-math breaks the error-free transformations; compile without it"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "crexp.h: -ffinite-math-only breaks NaN / Inf handling; compile without it"
#endif
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0
#error "crexp.h: needs FLT_EVAL_METHOD == 0 (no excess precision, e.g. no x87); use SSE2 / NEON"
#endif

/* ---- fma, NEON */
#if !defined(CREXP_NO_FMA) && (defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__) || defined(__ARM_FEATURE_FMA))
#define CREXP_FMA 1
#if defined(__GNUC__)
#define CREXP__FMA(a, b, c) __builtin_fma((a), (b), (c))
#else
#define CREXP__FMA(a, b, c) fma((a), (b), (c))
#endif
#else
#define CREXP_FMA 0
#endif
#if CREXP_FMA && defined(__aarch64__) && defined(__ARM_NEON) && !defined(CREXP_NO_NEON)
#define CREXP_NEON 1
#include <arm_neon.h>
#else
#define CREXP_NEON 0
#endif

/* ---- barriers: CREXP__K(v) returns v through an empty asm, so the compiler can neither fuse the operation that made v
 * with a later one nor rewrite algebra across it. CREXP_GENERIC_BARRIER (test option) forces the "+m" form. */
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#endif
#if defined(__GNUC__) && defined(__aarch64__) && !defined(CREXP_GENERIC_BARRIER)
#define CREXP__KEEP(v) __asm__("" : "+w"(v))
#elif defined(__GNUC__) && defined(__x86_64__) && !defined(CREXP_GENERIC_BARRIER)
#define CREXP__KEEP(v) __asm__("" : "+x"(v))
#elif defined(__GNUC__)
#define CREXP__KEEP(v) __asm__("" : "+m"(v))
#elif defined(_MSC_VER) || defined(CREXP_ASSUME_STRICT_FP)
#define CREXP__KEEP(v) ((void)0)
#else
#error "crexp.h: unknown compiler: no barrier; compile without FP contraction / reassociation and define CREXP_ASSUME_STRICT_FP"
#endif
#if defined(__clang__)
#define CREXP__FP_OFF _Pragma("clang fp contract(off)")
#else
#define CREXP__FP_OFF
#endif
#if defined(__GNUC__)
#define CREXP__LIKELY(c) __builtin_expect(!!(c), 1)
#define CREXP__NOINLINE __attribute__((noinline))
#define CREXP__UNUSED __attribute__((unused))
#else
#define CREXP__LIKELY(c) (c)
#define CREXP__NOINLINE
#define CREXP__UNUSED
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* BEGIN GENERATED by tools/gen_constants.py -- do not edit by hand */
#define CREXP__IL 184.6649652337873            /* RN(128/ln2) = 0x1.71547652b82fep+7 */
#define CREXP__SHIFT 6755399441055744.0       /* 1.5 * 2^52 */
#define CREXP__L1 0.0054152123481245725         /* RN(ln2/128) = 0x1.62e42fefa39efp-8 */
#define CREXP__NL2 (-1.8117553233174215e-19)       /* -RN(ln2/128 - L1) = -0x1.abc9e3b39803fp-63 */
#define CREXP__L1J 0.005415212348111709        /* ln2/128 cut to 36 bits = 0x1.62e42fefa0000p-8 */
#define CREXP__L2J 1.2864023111614424e-14      /* next 36 bits = 0x1.cf79abc9e0000p-47 */
#define CREXP__NL3J (-2.392063075014572e-26)    /* -RN(rest) = -0x1.d9cc01f97b57ap-86 */
#define CREXP__C3 0.16666666666666116  /* 0x1.555555555548fp-3 */
#define CREXP__C4 0.04166666666666637  /* 0x1.555555555552bp-5 */
#define CREXP__C5 0.008333335498996328  /* 0x1.111115b7a7098p-7 */
#define CREXP__C6 0.0013888890822516512  /* 0x1.6c16c4be81df2p-10 */
#define CREXP__E 1.6543612251060553e-23       /* rounding-test bound = 0x1.4000000000000p-76 = 2^-75.678 */
#define CREXP__FAST_LIM 708.0
#define CREXP__X_OVF 709.79
#define CREXP__X_UNF (-745.14)
#define CREXP__TINY 8.673617379884035e-19  /* 2^-60 */
#define CREXP__INVLN2 1.4426950408889634  /* RN(1/ln2) */
#define CREXP__DEG192 17
#define CREXP__DEG384 31
#define CREXP__HALVE 8
#define CREXP__DUNITS 4096
/* 2^(j/128) = T[2j] + T[2j+1] (Th, Tl), |error| <= 2^-107.0 */
static const double crexp__T[256] = {
  1.0, 0.0, 1.0054299011128027, 9.499186535455032e-17,
  1.0108892860517005, -1.5234778603368577e-17, 1.016378314910953, -5.77217007319966e-17,
  1.0218971486541166, 5.109225028973444e-17, 1.0274459491187637, -4.9560741746453704e-17,
  1.0330248790212284, 7.600838874027088e-18, 1.0386341019613787, 5.996273788852511e-17,
  1.0442737824274138, 8.551889705537965e-17, 1.0499440858006872, 5.592937848127003e-17,
  1.0556451783605572, 1.759325738772092e-18, 1.061377227289262, -1.1973537085365658e-17,
  1.0671404006768237, -7.899853966841582e-17, 1.0729348675259756, -3.839668843358824e-18,
  1.0787607977571199, -6.656660436056593e-17, 1.0846183622133092, 3.166152845816346e-17,
  1.0905077326652577, -3.046782079812471e-17, 1.0964290818163769, -5.919933484449316e-17,
  1.102382583307841, 5.2660368715706944e-17, 1.1083684117236787, -8.786813845180527e-17,
  1.1143867425958924, 1.0410278456845571e-16, 1.1204377524096067, -6.201085906554179e-17,
  1.1265216186082418, 5.165856758795457e-17, 1.1326385195987192, 3.237356166738e-17,
  1.1387886347566916, 8.912812676025408e-17, 1.1449721444318042, 4.6412898921700107e-17,
  1.1511892299529827, 3.250710218863827e-17, 1.1574400736337511, -9.1238712311344e-17,
  1.1637248587775775, 3.8292048369240935e-17, 1.1700437696832502, -1.8477442017900047e-18,
  1.1763969916502812, 5.554203254218079e-17, 1.182784710984341, 1.542975430079076e-17,
  1.189207115002721, 3.982015231465646e-17, 1.1956643920398273, 4.6166036704814814e-17,
  1.202156731452703, 6.644981499252301e-17, 1.2086843236265816, -4.746725945228984e-17,
  1.215247359980469, -7.712630692681488e-17, 1.2218460329727576, -1.0611021211402691e-16,
  1.22848053610687, -1.89878163130253e-17, 1.2351510639369334, -1.0755244344307841e-16,
  1.241857812073484, 4.658027591836937e-17, 1.2486009771892048, -8.261810999021964e-17,
  1.255380757024691, -6.7113898212968784e-18, 1.2621973503942507, -3.0844648874738465e-17,
  1.2690509571917332, 2.667932131342186e-18, 1.275941778396392, 9.91543024421429e-17,
  1.2828700160787783, 1.713594918243561e-17, 1.2898358734066657, 8.949257530897592e-17,
  1.2968395546510096, 2.5382502794888315e-17, 1.3038812651919358, 8.647675598267871e-17,
  1.3109612115247644, -7.181536135519454e-17, 1.318079601266064, -5.4579558271491535e-17,
  1.3252366431597413, -2.8587312100388614e-17, 1.3324325470831615, -5.101586630916744e-17,
  1.339667524053303, 8.927282594831732e-17, 1.3469417862329458, 3.224065101254679e-17,
  1.3542555469368927, 7.70094837980299e-17, 1.3616090206382248, 1.533787661270668e-18,
  1.3690024229745905, 9.593797919118849e-17, 1.3764359707545302, -6.898588935871801e-17,
  1.383909881963832, -6.770511658794786e-17, 1.3914243757719262, -4.9061748652889893e-17,
  1.3989796725383112, -9.614213209051323e-17, 1.4065759938190154, 7.034914812136422e-18,
  1.4142135623730951, -9.667293313452913e-17, 1.4218926021691656, -1.6077828915890244e-17,
  1.42961333839197, -1.2031642489053655e-17, 1.4373759974489824, -4.2040340164675566e-17,
  1.4451808069770467, -3.0237581349939873e-17, 1.4530279958490526, -5.779948609396106e-17,
  1.460917794180647, -5.600377186075216e-17, 1.4688504333369818, 8.465882756533628e-17,
  1.4768261459394993, -3.483994556892796e-17, 1.4848451658727524, 1.0780086764407481e-16,
  1.4929077282912648, 1.4192920154284036e-17, 1.5010140696264256, -6.413767275790235e-17,
  1.5091644275934228, -1.016455327754295e-16, 1.5173590411982147, -4.308699472043341e-17,
  1.5255981507445384, -1.1024941712342561e-16, 1.533881997840956, 8.875226844438446e-17,
  1.5422108254079407, 7.949834809697621e-17, 1.550584877685, -1.4600706590689385e-17,
  1.559004400237837, 3.7812070533575275e-17, 1.567469639965553, -1.0352061768849722e-16,
  1.5759808451078865, -1.0136916471278304e-17, 1.5845382652524937, -1.9337717034585703e-17,
  1.593142151342267, -1.0094406542311964e-16, 1.6017927556826934, -6.054917453527784e-17,
  1.6104903319492543, 2.4707192569797888e-17, 1.6192351351948637, 2.0941334154229092e-17,
  1.6280274218573478, -6.712955084707084e-17, 1.6368674497669644, 7.698325071319876e-17,
  1.645755478153965, -1.0125679913674773e-16, 1.6546917676561943, 9.643294303196029e-17,
  1.6636765803267364, 5.8909926967131e-17, 1.6727101796415966, -5.476715964599563e-17,
  1.681792830507429, 8.199010020581497e-17, 1.6909247992693053, -9.66967147439488e-17,
  1.7001063537185235, -8.0237193703977e-18, 1.709337763100463, -9.868779456632931e-17,
  1.718619298122478, -1.851380418263111e-17, 1.7279512309618377, -1.0750981861204642e-16,
  1.7373338352737062, 3.164389299292957e-17, 1.746767386199169, -1.0752290483507515e-16,
  1.7562521603732995, 2.960140695448873e-17, 1.7657884359332727, 9.461315018083268e-17,
  1.7753764925265212, 6.429731796556572e-17, 1.785016611318935, 1.5330400121031314e-17,
  1.7947090750031072, 1.8227458427912087e-17, 1.804454167806624, -5.177222408793318e-17,
  1.8142521755003989, -9.969531538920349e-17, 1.8241033854070534, -1.0159627862277083e-16,
  1.8340080864093424, 3.283107224245627e-17, 1.843966568958626, -5.939742026949965e-17,
  1.8539791250833855, 9.761887490727594e-17, 1.864046048397789, 6.540912680620572e-17,
  1.8741676341103, -6.122763413004143e-17, 1.8843441790323345, -8.226593125533711e-17,
  1.8945759815869656, 3.4034035352165297e-17, 1.9048633418176741, 6.533857514718279e-17,
  1.9152065613971474, -1.0619946056195963e-16, 1.925605943636125, -9.914963769693741e-17,
  1.9360617934922943, 1.0332385960676326e-16, 1.9465744175792332, 6.811022349533877e-17,
  1.9571441241754002, 8.960767791036668e-17, 1.9677712232331759, -1.0314928011531132e-16,
  1.978456026387951, 4.0388753109278167e-17, 1.9891988469672663, 8.2051326383692e-18,
};
/* floor(ln2 * 2^448), 32-bit words, least significant first */
static const uint32_t crexp__ln2w[14] = {
  0xc1382144u, 0xed2eae35u, 0x4afa1b10u, 0x559552fbu, 0x6debac98u, 0xe7b87620u, 0x8baafa2bu,
  0x8a0d175bu, 0x7298b62du, 0x40f34326u, 0x03f2f6afu, 0xc9e3b398u, 0xd1cf79abu, 0xb17217f7u,
};
/* self-test: inputs and RN(e^x) (mpmath), as bits */
static const uint64_t crexp__st_x[48] = {
  0x0000000000000000ull, 0x8000000000000000ull, 0x3ff0000000000000ull, 0xbff0000000000000ull,
  0x3fe0000000000000ull, 0xbfe0000000000000ull, 0x3ddb7cdfd9d7bdbbull, 0xbddb7cdfd9d7bdbbull,
  0x3fb999999999999aull, 0xc034400000000000ull, 0xc048f00000000000ull, 0x400d99999999999aull,
  0x4059000000000000ull, 0xc059000000000000ull, 0x4085e20000000000ull, 0xc085e20000000000ull,
  0x3ca0000000000000ull, 0x3cb8000000000000ull, 0x3cc4000000000000ull, 0xbc90000000000000ull,
  0xbc90000000000001ull, 0xbca8000000000000ull, 0x3c90000000000000ull, 0x3c30000000000000ull,
  0x0000000000000001ull, 0x8000000000000001ull, 0x4086200000000000ull, 0xc086200000000000ull,
  0x4086200000000001ull, 0xc086200000000001ull, 0x4086280000000000ull, 0x40862e42fefa39efull,
  0x40862e42fefa39f0ull, 0xc086840000000000ull, 0xc087200000000000ull, 0xc087480000000000ull,
  0xc0874910d52d3052ull, 0xc0874910d52d3051ull, 0xc087491eb851eb85ull, 0x40862e51eb851eb8ull,
  0x7e37e43c8800759cull, 0xfe37e43c8800759cull, 0x7ff0000000000000ull, 0xfff0000000000000ull,
  0x7ff8000000000000ull, 0x3fe62e42fefa39efull, 0xbfe62e42fefa39efull, 0x3f662e42fefa39efull,
};
static const uint64_t crexp__st_y[48] = {
  0x3ff0000000000000ull, 0x3ff0000000000000ull, 0x4005bf0a8b145769ull, 0x3fd78b56362cef38ull,
  0x3ffa61298e1e069cull, 0x3fe368b2fc6f960aull, 0x3ff000000006df38ull, 0x3feffffffff24190ull,
  0x3ff1aec7b35a00d4ull, 0x3e1b93de1e27ca3bull, 0x3b70837cd8bd7f6full, 0x4044394144eeec81ull,
  0x48f3494a9b171bf5ull, 0x36ea8c1f14e2af5dull, 0x7f12fd8e4cbfa413ull, 0x00caf5fe9a485c8eull,
  0x3ff0000000000001ull, 0x3ff0000000000002ull, 0x3ff0000000000003ull, 0x3ff0000000000000ull,
  0x3fefffffffffffffull, 0x3fefffffffffffffull, 0x3ff0000000000000ull, 0x3ff0000000000000ull,
  0x3ff0000000000000ull, 0x3ff0000000000000ull, 0x7fc586f6bf260cf1ull, 0x0017c8ab2288c9abull,
  0x7fc586f6bf260fa2ull, 0x0017c8ab2288c6b2ull, 0x7fdd422d2be5dc9bull, 0x7fefffffffffff2aull,
  0x7ff0000000000000ull, 0x00000005cf08fff0ull, 0x0000000000000055ull, 0x0000000000000001ull,
  0x0000000000000000ull, 0x0000000000000001ull, 0x0000000000000000ull, 0x7ff0000000000000ull,
  0x7ff0000000000000ull, 0x0000000000000000ull, 0x7ff0000000000000ull, 0x0000000000000000ull,
  0x7ff8000000000000ull, 0x4000000000000000ull, 0x3fe0000000000000ull, 0x3ff00b1afa5abcbfull,
};
/* END GENERATED */

#define CREXP__SHIFT_BITS 0x4338000000000000ull /* bits of CREXP__SHIFT */
#define CREXP__SPLIT 134217729.0                /* 2^27 + 1 (Veltkamp) */
#define CREXP__FAST_LIM_BITS 0x4086200000000000ull /* bits of CREXP__FAST_LIM = 708.0 (crexp_selftest checks) */

/* accurate path: first level (F1 fractional bits, Taylor degree DEG1), second level F = 384; ambiguity window D in
 * units of 2^-F. CREXP_TEST_AMBIG (tests only): F1 = 128 (degree 13, error still < 4096 units) with D = 2^62, so that a
 * value within 2^-66 (relative) of a rounding midpoint counts as ambiguous: the inputs that failed the fast path's test
 * (all within ~2E of a midpoint) and ~1e-4 of the others then take the F = 384 path for real, and every result must
 * still be RN(e^x). */
#ifdef CREXP_TEST_AMBIG
#define CREXP__F1 128
#define CREXP__DEG1 13
#define CREXP__D 0x4000000000000000ull
#else
#define CREXP__F1 192
#define CREXP__DEG1 CREXP__DEG192
#define CREXP__D ((uint64_t)CREXP__DUNITS)
#endif
/* 1 <= D <= 2^62: crexp__acc_level compares with D as a 64-bit number (both limb sizes) and needs D < 2^(sh-1) */
typedef char crexp__check_window[(CREXP__D >= 1 && CREXP__D <= 0x4000000000000000ull) ? 1 : -1];

#ifdef CREXP_STATS
/* [0] slow-path calls, [1] accurate path (first level, F = 192), [2] second level F = 384, [3] still ambiguous at F = 384 */
static unsigned long long crexp_stats[4] CREXP__UNUSED;
#define CREXP__STAT(i) (crexp_stats[i]++)
#else
#define CREXP__STAT(i) ((void)0)
#endif

#ifdef CREXP_TEST_HOOKS
/* tests only: the fast path's last double-double s + yl and kd (q = floor(kd / 128)) */
static double crexp__hook[3] CREXP__UNUSED;
#define CREXP__HOOK(s, yl, kd) (crexp__hook[0] = (s), crexp__hook[1] = (yl), crexp__hook[2] = (kd))
#else
#define CREXP__HOOK(s, yl, kd) ((void)0)
#endif
#ifdef CREXP_TEST_FORCE_LEVEL2
#define CREXP__L1_OK(c) ((void)(c), 0) /* tests only: treat every F = 192 result as ambiguous */
#else
#define CREXP__L1_OK(c) (c)
#endif

static inline double crexp__k(double v) { CREXP__KEEP(v); return v; }
#define CREXP__K(e) crexp__k(e)

static inline uint64_t crexp__bits(double v) { uint64_t u; memcpy(&u, &v, 8); return u; }
static inline double crexp__dbl(uint64_t u) { double v; memcpy(&v, &u, 8); return v; }

/* ================================================================== accurate path: unsigned fixed point */
#if defined(__SIZEOF_INT128__) && !defined(CREXP_MP32)
typedef uint64_t crexp__limb;
__extension__ typedef unsigned __int128 crexp__dlimb;
#define CREXP__LB 64
#else
typedef uint32_t crexp__limb;
typedef uint64_t crexp__dlimb;
#define CREXP__LB 32
#endif
#define CREXP__NW (448 / CREXP__LB) /* limbs of the ln2 constant; also >= limbs of any value at F <= 384 */

/* z[0 .. na+nb) = a * b */
static inline void crexp__mp_mul(crexp__limb *z, const crexp__limb *a, int na, const crexp__limb *b, int nb) {
  int i, j;
  for (i = 0; i < na + nb; i++) z[i] = 0;
  for (i = 0; i < na; i++) {
    crexp__dlimb c = 0;
    for (j = 0; j < nb; j++) {
      c += (crexp__dlimb)a[i] * b[j] + z[i + j];
      z[i + j] = (crexp__limb)c;
      c >>= CREXP__LB;
    }
    z[i + nb] = (crexp__limb)c;
  }
}
/* z[0 .. nz) = floor(a / 2^sh), a has na limbs */
static inline void crexp__mp_shr(crexp__limb *z, int nz, const crexp__limb *a, int na, int sh) {
  const int q = sh / CREXP__LB, r = sh % CREXP__LB;
  int i;
  for (i = 0; i < nz; i++) {
    const crexp__limb lo = i + q < na ? a[i + q] : 0, hi = i + q + 1 < na ? a[i + q + 1] : 0;
    z[i] = r ? (crexp__limb)((lo >> r) | (hi << (CREXP__LB - r))) : lo;
  }
}
/* a = floor(a / d), d < 2^31 */
static inline void crexp__mp_divs(crexp__limb *a, int n, uint32_t d) {
  crexp__dlimb rem = 0;
  int i;
  for (i = n - 1; i >= 0; i--) {
    const crexp__dlimb cur = (rem << CREXP__LB) | a[i];
    a[i] = (crexp__limb)(cur / d);
    rem = cur % d;
  }
}
/* z = a - b (n limbs); returns the borrow (1 if a < b) */
static inline int crexp__mp_sub(crexp__limb *z, const crexp__limb *a, const crexp__limb *b, int n) {
  crexp__limb br = 0;
  int i;
  for (i = 0; i < n; i++) {
    const crexp__dlimb t = (crexp__dlimb)a[i] - b[i] - br;
    z[i] = (crexp__limb)t;
    br = (crexp__limb)((t >> CREXP__LB) & 1);
  }
  return (int)br;
}
/* z = a * k (n limbs, no overflow by construction) */
static inline void crexp__mp_muls(crexp__limb *z, const crexp__limb *a, int n, uint32_t k) {
  crexp__dlimb c = 0;
  int i;
  for (i = 0; i < n; i++) {
    c += (crexp__dlimb)a[i] * k;
    z[i] = (crexp__limb)c;
    c >>= CREXP__LB;
  }
}
static inline int crexp__mp_cmp(const crexp__limb *a, const crexp__limb *b, int n) {
  int i;
  for (i = n - 1; i >= 0; i--)
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  return 0;
}
static inline int crexp__mp_bitlen(const crexp__limb *a, int n) {
  int i, b;
  for (i = n - 1; i >= 0; i--)
    if (a[i]) {
      for (b = CREXP__LB - 1; !((a[i] >> b) & 1); b--) {}
      return i * CREXP__LB + b + 1;
    }
  return 0;
}
static inline int crexp__mp_bit(const crexp__limb *a, int n, int pos) {
  return pos / CREXP__LB < n ? (int)((a[pos / CREXP__LB] >> (pos % CREXP__LB)) & 1) : 0;
}

/* One precision level: F fractional bits (multiple of 64, 128 <= F <= 384), Taylor degree deg. Sets *res to the rounded
 * value and returns 1 if the rounding is certain, 0 if e^x is within CREXP__D units of a rounding midpoint. Needs
 * 2^-60 <= |x| and X_UNF <= x <= X_OVF. Error analysis: tools/gen_constants.py ("accurate path") and README.md. */
static inline int crexp__acc_level(double x, int F, int deg, double *res) {
  const int n = F / CREXP__LB + 1;
  crexp__limb W[CREXP__NW], LN2[CREXP__NW], X[CREXP__NW], KL[CREXP__NW], Rr[CREXP__NW], Q[CREXP__NW], T2[2 * CREXP__NW];
  const uint64_t bx = crexp__bits(x);
  const uint64_t M = (bx & 0xfffffffffffffull) | (1ull << 52); /* |x| = M 2^e (x is normal here) */
  const int e = (int)((bx >> 52) & 0x7ff) - 1075;
  int i, k, nb, sh, rb, amb;
  uint64_t m;
  /* LN2 = floor(ln2 2^F) */
  for (i = 0; i < CREXP__NW; i++) {
#if CREXP__LB == 64
    W[i] = (crexp__limb)crexp__ln2w[2 * i] | ((crexp__limb)crexp__ln2w[2 * i + 1] << 32);
#else
    W[i] = crexp__ln2w[i];
#endif
  }
  crexp__mp_shr(LN2, n, W, CREXP__NW, 448 - F);
  /* X = |x| 2^F = M 2^(e + F), exact (e + F >= -112 + 192 > 0): limb i holds bits [i LB - pos, (i + 1) LB - pos) of M */
  {
    const int pos = e + F;
    for (i = 0; i < n; i++) {
      const int sb = i * CREXP__LB - pos;
      X[i] = sb >= 64 || sb <= -CREXP__LB ? 0 : sb >= 0 ? (crexp__limb)(M >> sb) : (crexp__limb)(M << -sb);
    }
  }
  /* k = floor(x / ln2): start from the double estimate, then R = sgn(x) X - k LN2 must be in [0, LN2) */
  {
    const double kf = floor(x * CREXP__INVLN2);
    k = (int)kf;
  }
  for (;;) {
    int borrow;
    if (x >= 0) {
      crexp__mp_muls(KL, LN2, n, (uint32_t)k);
      borrow = crexp__mp_sub(Rr, X, KL, n);
    } else {
      crexp__mp_muls(KL, LN2, n, (uint32_t)(-k));
      borrow = crexp__mp_sub(Rr, KL, X, n);
    }
    if (borrow) { k--; continue; }
    if (crexp__mp_cmp(Rr, LN2, n) >= 0) { k++; continue; }
    break;
  }
  /* Taylor: Q_d+1 = 1, Q_i = 1 + floor(floor(Q_(i+1) R / 2^(F+HALVE)) / i)  ->  Q_1 ~ e^(R 2^-F / 2^HALVE) */
  for (i = 0; i < n; i++) Q[i] = 0;
  Q[F / CREXP__LB] = 1;
  for (i = deg; i >= 1; i--) {
    int c;
    crexp__mp_mul(T2, Q, n, Rr, n);
    crexp__mp_shr(Q, n, T2, 2 * n, F + CREXP__HALVE);
    crexp__mp_divs(Q, n, (uint32_t)i);
    for (c = F / CREXP__LB; c < n && ++Q[c] == 0; c++) {} /* + 1 */
  }
  for (i = 0; i < CREXP__HALVE; i++) { /* square: Q = floor(Q^2 / 2^F) */
    crexp__mp_mul(T2, Q, n, Q, n);
    crexp__mp_shr(Q, n, T2, 2 * n, F);
  }
  /* round Q 2^(k-F) to nearest: keep bits above sh (53 bits, fewer for subnormal results) */
  nb = crexp__mp_bitlen(Q, n);
  sh = nb - 53;
  if (F - 1074 - k > sh) sh = F - 1074 - k;
  /* Defensive, not reached for X_UNF <= x: there k >= -1076 and Q >= 2^F (k = -1076 means r >= 0.68, e^r > 1.9), so
   * sh <= F + 2 <= nb + 1. Kept so that a direct call stays well defined: Q < 2^(sh-2) is below half the smallest
   * subnormal by >= 2^(sh-2) >> D units, i.e. +0. */
  if (sh >= nb + 2) { *res = 0.0; return 1; }
  rb = crexp__mp_bit(Q, n, sh - 1);
  {
    /* w = Q mod 2^(sh-1); ambiguous if |Q mod 2^sh - 2^(sh-1)| <= D. sh >= F - 53 >= 75 > 63, so D <= 2^62 < 2^(sh-1). */
    crexp__limb Wm[CREXP__NW];
    const int q = (sh - 1) / CREXP__LB, r = (sh - 1) % CREXP__LB;
    for (i = 0; i < n; i++) Wm[i] = i < q ? Q[i] : 0;
    if (q < n && r) Wm[q] = Q[q] & (((crexp__limb)1 << r) - 1);
    if (rb) { /* w <= D ? (D is a 64-bit number: one limb, or two 32-bit limbs) */
#if CREXP__LB == 64
      amb = Wm[0] <= CREXP__D;
      for (i = 1; i < n; i++) amb &= Wm[i] == 0;
#else
      amb = ((uint64_t)Wm[0] | ((uint64_t)Wm[1] << 32)) <= CREXP__D;
      for (i = 2; i < n; i++) amb &= Wm[i] == 0;
#endif
    } else { /* w + D >= 2^(sh-1) ? (D enters as the first carry: c < 2^62 + 2^LB fits in a double limb) */
      crexp__dlimb c = (crexp__dlimb)CREXP__D;
      for (i = 0; i < n; i++) { c += Wm[i]; Wm[i] = (crexp__limb)c; c >>= CREXP__LB; }
      amb = crexp__mp_bit(Wm, n, sh - 1);
    }
  }
  {
    crexp__limb Hm[CREXP__NW];
    int E;
    crexp__mp_shr(Hm, n, Q, n, sh);
#if CREXP__LB == 64
    m = Hm[0];
#else
    m = (uint64_t)Hm[0] | ((uint64_t)Hm[1] << 32);
#endif
    m += (uint64_t)rb;
    E = sh + k - F; /* result = m 2^E */
    if (m == (1ull << 53)) { m >>= 1; E++; }
    if (m < (1ull << 52)) *res = crexp__dbl(m); /* subnormal (E == -1074) or zero */
    else if (E + 1075 >= 2047) *res = crexp__dbl(0x7ff0000000000000ull);
    else *res = crexp__dbl(((uint64_t)(E + 1075) << 52) | (m - (1ull << 52)));
  }
  return !amb;
}

static inline CREXP__NOINLINE double crexp__accurate(double x) {
  double r;
  CREXP__STAT(1);
  if (CREXP__L1_OK(crexp__acc_level(x, CREXP__F1, CREXP__DEG1, &r))) return r;
  CREXP__STAT(2);
  if (crexp__acc_level(x, 384, CREXP__DEG384, &r)) return r;
  CREXP__STAT(3); /* never observed: the hardest known input needs 2^-112.3 (README), F = 192 gives 2^-180, F = 384 2^-372 */
  return r;
}

/* NaN test on the bit pattern, read back through a volatile copy: the compiler cannot turn it into a floating-point
 * comparison, which -fno-honor-nans would let it fold to "not NaN" (that build used to return +0 for NaN) */
static inline int crexp__isnan_bits(double x) {
  volatile uint64_t u = crexp__bits(x);
  return (u & 0x7fffffffffffffffull) > 0x7ff0000000000000ull;
}

/* everything the fast path does not settle: specials, 708 < |x|, and failed rounding tests */
static inline CREXP__NOINLINE double crexp__slow(double x) {
  CREXP__STAT(0);
  /* NaN first, without floating-point operations: the quiet NaN with the same sign and payload (= x + x on ARM64 and
   * x86_64, and in JS) */
  if (crexp__isnan_bits(x)) return crexp__dbl(crexp__bits(x) | 0x0008000000000000ull);
  if (x > CREXP__X_OVF) return crexp__dbl(0x7ff0000000000000ull); /* +inf (also for x = +inf) */
  if (x < CREXP__X_UNF) return 0.0;                                 /* +0 (also for x = -inf) */
  /* |x| < 2^-60: RN(e^x) = 1 (true for |x| <= 2^-54). This guards crexp__accurate's precondition (|x| 2^F exact in
   * fixed point); it is not reached from crexp / crexp_d2, whose rounding test always passes there (s = 1, |yl| < 2^-59). */
  if (fabs(x) < CREXP__TINY) return 1.0;
  return crexp__accurate(x);
}

/* ================================================================== fast path, scalar */
/* |x| <= FAST_LIM, decided on the bit pattern (integers order like |x|; NaN and inf are above): no floating-point
 * comparison that -fno-honor-nans could turn around and let NaN into the fast path (seen on x86_64) */
static inline int crexp__fast_range(double x) { return (crexp__bits(x) & 0x7fffffffffffffffull) <= CREXP__FAST_LIM_BITS; }
#if CREXP_FMA
static inline double crexp(double x) {
  CREXP__FP_OFF
  if (CREXP__LIKELY(crexp__fast_range(x))) {
    const double t = CREXP__K(CREXP__FMA(x, CREXP__IL, CREXP__SHIFT)); /* SHIFT + round(x 128/ln2) */
    const double kd = t - CREXP__SHIFT;
    const double rh = CREXP__FMA(-kd, CREXP__L1, x);                   /* exact */
    const double rl = CREXP__K(kd * CREXP__NL2);                        /* |rl| <= 2^-45.26 */
    const double hr = 0.5 * rh;
    const double ph = CREXP__K(CREXP__FMA(hr, rh, rh));                 /* RN(rh + rh^2/2) */
    const double e1 = CREXP__FMA(hr, rh, rh - ph);                      /* its rounding error */
    const double sq = CREXP__K(rh * rh);
    const double pa = CREXP__FMA(rh, CREXP__C4, CREXP__C3), pb = CREXP__FMA(rh, CREXP__C6, CREXP__C5);
    const double g = CREXP__FMA(sq, pb, pa);
    const double pg = CREXP__K(CREXP__K(sq * rh) * g);                  /* rh^3 g */
    const double opr = 1.0 + rl;
    const double c3 = CREXP__K(CREXP__FMA(rl, ph, rl) + e1);
    const double pl = CREXP__FMA(pg, opr, c3);                          /* e^(rh+rl) - 1 = ph + pl */
    const uint64_t tb = crexp__bits(t);
    const unsigned j = (unsigned)(tb & 127);
    const double Th = crexp__T[2 * j], Tl = crexp__T[2 * j + 1];
    const double s = CREXP__K(CREXP__FMA(Th, ph, Th));                  /* RN(Th + Th ph) */
    const double e2 = CREXP__FMA(Th, ph, Th - s);
    const double m3 = CREXP__K(CREXP__FMA(Tl, ph, Tl) + e2);
    const double yl = CREXP__K(CREXP__FMA(Th, pl, m3));                 /* |s + yl - e^x / 2^q| <= 2^-75.73 */
    const double A = CREXP__K(yl + CREXP__E), B = CREXP__K(yl - CREXP__E);
    CREXP__HOOK(s, yl, kd);
    const double U = CREXP__K(s + A), Lo = CREXP__K(s + B);
    if (CREXP__LIKELY(U == Lo)) return crexp__dbl(crexp__bits(U) + ((tb - CREXP__SHIFT_BITS - j) << 45)); /* U 2^q */
  }
  return crexp__slow(x);
}
#else
/* portable path without fma; the same operation sequence as js/crexp.js */
static inline double crexp(double x) {
  CREXP__FP_OFF
  if (CREXP__LIKELY(crexp__fast_range(x))) {
    const double t = CREXP__K(CREXP__K(x * CREXP__IL) + CREXP__SHIFT);
    const double kd = t - CREXP__SHIFT;
    const double r1 = x - CREXP__K(kd * CREXP__L1J);                    /* exact */
    const double p2 = CREXP__K(kd * CREXP__L2J);                        /* exact */
    const double rh = CREXP__K(r1 - p2);                                /* TwoSum(r1, -p2) */
    const double bb = CREXP__K(rh - r1);
    const double rl = CREXP__K(CREXP__K(r1 - CREXP__K(rh - bb)) + CREXP__K(-p2 - bb)) + CREXP__K(kd * CREXP__NL3J);
    const double cs = CREXP__K(CREXP__SPLIT * rh);                      /* Veltkamp split of rh */
    const double rhh = CREXP__K(cs - CREXP__K(cs - rh)), rhl = CREXP__K(rh - rhh);
    const double sq = CREXP__K(rh * rh);                                /* Dekker: rh^2 = sq + sql */
    const double sql = CREXP__K(CREXP__K(CREXP__K(CREXP__K(CREXP__K(rhh * rhh) - sq) + CREXP__K(rhh * rhl)) + CREXP__K(rhl * rhh))
                                + CREXP__K(rhl * rhl));
    const double h = CREXP__K(0.5 * sq);
    const double ph = CREXP__K(rh + h);                                 /* Fast2Sum(rh, h) */
    const double e1 = CREXP__K(CREXP__K(h - CREXP__K(ph - rh)) + CREXP__K(0.5 * sql));
    const double pa = CREXP__K(CREXP__C3 + CREXP__K(rh * CREXP__C4)), pb = CREXP__K(CREXP__C5 + CREXP__K(rh * CREXP__C6));
    const double g = CREXP__K(pa + CREXP__K(sq * pb));
    const double pg = CREXP__K(CREXP__K(sq * rh) * g);
    const double pl = CREXP__K(pg + CREXP__K(CREXP__K(rl + CREXP__K(rl * ph)) + e1));
    const uint64_t tb = crexp__bits(t);
    const unsigned j = (unsigned)(tb & 127);
    const double Th = crexp__T[2 * j], Tl = crexp__T[2 * j + 1];
    const double ct = CREXP__K(CREXP__SPLIT * Th);
    const double thh = CREXP__K(ct - CREXP__K(ct - Th)), thl = CREXP__K(Th - thh);
    const double cp = CREXP__K(CREXP__SPLIT * ph);
    const double phh = CREXP__K(cp - CREXP__K(cp - ph)), phl = CREXP__K(ph - phh);
    const double a = CREXP__K(Th * ph);                                 /* Dekker: Th ph = a + al */
    const double al = CREXP__K(CREXP__K(CREXP__K(CREXP__K(CREXP__K(thh * phh) - a) + CREXP__K(thh * phl)) + CREXP__K(thl * phh))
                               + CREXP__K(thl * phl));
    const double s = CREXP__K(Th + a);                                  /* Fast2Sum(Th, a) */
    const double e2 = CREXP__K(CREXP__K(a - CREXP__K(s - Th)) + al);
    const double yl = CREXP__K(CREXP__K(CREXP__K(Tl + CREXP__K(Tl * ph)) + e2) + CREXP__K(Th * pl));
    const double A = CREXP__K(yl + CREXP__E), B = CREXP__K(yl - CREXP__E);
    CREXP__HOOK(s, yl, kd);
    const double U = CREXP__K(s + A), Lo = CREXP__K(s + B);
    if (CREXP__LIKELY(U == Lo)) return crexp__dbl(crexp__bits(U) + ((tb - CREXP__SHIFT_BITS - j) << 45));
  }
  return crexp__slow(x);
}
#endif

#if CREXP_NEON
/* ================================================================== fast path, NEON (two lanes, same operations as the
 * scalar fma path, so the same bits); lanes that fail go to crexp__slow */
static inline float64x2_t crexp__k2(float64x2_t v) { CREXP__KEEP(v); return v; }

static inline float64x2_t crexp_d2(float64x2_t x) {
  CREXP__FP_OFF
  const float64x2_t t = crexp__k2(vfmaq_f64(vdupq_n_f64(CREXP__SHIFT), x, vdupq_n_f64(CREXP__IL)));
  const float64x2_t kd = vsubq_f64(t, vdupq_n_f64(CREXP__SHIFT));
  const float64x2_t rh = vfmsq_f64(x, kd, vdupq_n_f64(CREXP__L1));
  const float64x2_t rl = crexp__k2(vmulq_f64(kd, vdupq_n_f64(CREXP__NL2)));
  const float64x2_t hr = vmulq_f64(rh, vdupq_n_f64(0.5));
  const float64x2_t ph = crexp__k2(vfmaq_f64(rh, hr, rh));
  const float64x2_t e1 = vfmaq_f64(vsubq_f64(rh, ph), hr, rh);
  const float64x2_t sq = crexp__k2(vmulq_f64(rh, rh));
  const float64x2_t pa = vfmaq_f64(vdupq_n_f64(CREXP__C3), rh, vdupq_n_f64(CREXP__C4));
  const float64x2_t pb = vfmaq_f64(vdupq_n_f64(CREXP__C5), rh, vdupq_n_f64(CREXP__C6));
  const float64x2_t g = vfmaq_f64(pa, sq, pb);
  const float64x2_t pg = crexp__k2(vmulq_f64(crexp__k2(vmulq_f64(sq, rh)), g));
  const float64x2_t opr = vaddq_f64(vdupq_n_f64(1.0), rl);
  const float64x2_t c3 = crexp__k2(vaddq_f64(vfmaq_f64(rl, rl, ph), e1));
  const float64x2_t pl = vfmaq_f64(c3, pg, opr);
  const uint64x2_t tb = vreinterpretq_u64_f64(t);
  const uint64_t j0 = vgetq_lane_u64(tb, 0) & 127, j1 = vgetq_lane_u64(tb, 1) & 127;
  const float64x2_t T0 = vld1q_f64(crexp__T + 2 * j0), T1 = vld1q_f64(crexp__T + 2 * j1);
  const float64x2_t Th = vzip1q_f64(T0, T1), Tl = vzip2q_f64(T0, T1);
  const float64x2_t s = crexp__k2(vfmaq_f64(Th, Th, ph));
  const float64x2_t e2 = vfmaq_f64(vsubq_f64(Th, s), Th, ph);
  const float64x2_t m3 = crexp__k2(vaddq_f64(vfmaq_f64(Tl, Tl, ph), e2));
  const float64x2_t yl = crexp__k2(vfmaq_f64(m3, Th, pl));
  const float64x2_t A = crexp__k2(vaddq_f64(yl, vdupq_n_f64(CREXP__E))), B = crexp__k2(vsubq_f64(yl, vdupq_n_f64(CREXP__E)));
  const float64x2_t U = crexp__k2(vaddq_f64(s, A)), Lo = crexp__k2(vaddq_f64(s, B));
  const uint64x2_t inr = vcleq_u64(vandq_u64(vreinterpretq_u64_f64(x), vdupq_n_u64(0x7fffffffffffffffull)),
                                   vdupq_n_u64(CREXP__FAST_LIM_BITS)); /* |x| <= 708 by the bits, as crexp__fast_range */
  const uint64x2_t ok = vandq_u64(vceqq_f64(U, Lo), inr);
  const uint64x2_t sc = vshlq_n_u64(vandq_u64(vsubq_u64(tb, vdupq_n_u64(CREXP__SHIFT_BITS)), vdupq_n_u64(~(uint64_t)127)), 45);
  float64x2_t res = vreinterpretq_f64_u64(vaddq_u64(vreinterpretq_u64_f64(U), sc));
  if (CREXP__LIKELY(vminvq_u32(vreinterpretq_u32_u64(ok)) != 0)) return res;
  if (!vgetq_lane_u64(ok, 0)) res = vsetq_lane_f64(crexp__slow(vgetq_lane_f64(x, 0)), res, 0);
  if (!vgetq_lane_u64(ok, 1)) res = vsetq_lane_f64(crexp__slow(vgetq_lane_f64(x, 1)), res, 1);
  return res;
}
#endif

/* ================================================================== arrays */
static inline void crexp_array(const double *x, double *y, size_t n) {
  size_t i = 0;
#if CREXP_NEON
  for (; i + 4 <= n; i += 4) {
    const float64x2_t r0 = crexp_d2(vld1q_f64(x + i)), r1 = crexp_d2(vld1q_f64(x + i + 2));
    vst1q_f64(y + i, r0);
    vst1q_f64(y + i + 2, r1);
  }
  for (; i + 2 <= n; i += 2) vst1q_f64(y + i, crexp_d2(vld1q_f64(x + i)));
#endif
  for (; i < n; i++) y[i] = crexp(x[i]);
}

/* number of wrong results on built-in inputs (fast path, accurate path, specials); 0 = this build is sound. NaN results
 * are recognised by their bits (a floating-point y != y may be folded away under -fno-honor-nans), and three NaNs with
 * sign / payload must come back quiet with the same sign and payload (scalar, array, NEON lane 1). */
static inline int crexp_selftest(void) {
  static const uint64_t nans[3] = {0xfff4000000001234ull, 0x7ff0000000000001ull, 0x7fffffffffffffffull};
  int i, bad = 0;
  if (crexp__bits(CREXP__FAST_LIM) != CREXP__FAST_LIM_BITS) bad++;
  for (i = 0; i < 3; i++) {
    volatile uint64_t xb = nans[i]; /* opaque input: test the run-time code, not a compile-time evaluation */
    const double x = crexp__dbl(xb);
    const uint64_t want = nans[i] | 0x0008000000000000ull;
    double ya[1];
    crexp_array(&x, ya, 1);
    if (crexp__bits(crexp(x)) != want || crexp__bits(ya[0]) != want) bad++;
#if CREXP_NEON
    if (vgetq_lane_u64(vreinterpretq_u64_f64(crexp_d2(vcombine_f64(vdup_n_f64(0.5), vdup_n_f64(x)))), 1) != want) bad++;
#endif
  }
  for (i = 0; i < (int)(sizeof(crexp__st_x) / sizeof(crexp__st_x[0])); i++) {
    volatile uint64_t xb = crexp__st_x[i];
    const double x = crexp__dbl(xb);
    const double y = crexp(x);
    double ya[1];
    const uint64_t want = crexp__st_y[i];
    crexp_array(&x, ya, 1);
    if (want == 0x7ff8000000000000ull ? !(crexp__isnan_bits(y) && crexp__isnan_bits(ya[0]))
                                      : (crexp__bits(y) != want || crexp__bits(ya[0]) != want)) bad++;
#if CREXP_NEON
    {
      const float64x2_t v = crexp_d2(vcombine_f64(vdup_n_f64(x), vdup_n_f64(0.5)));
      const double y0 = vgetq_lane_f64(v, 0);
      if (want == 0x7ff8000000000000ull ? !crexp__isnan_bits(y0) : crexp__bits(y0) != want) bad++;
    }
#endif
  }
  return bad;
}

#ifdef __cplusplus
}
#endif
#endif /* CREXP_H */
