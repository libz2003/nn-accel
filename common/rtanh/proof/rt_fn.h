/* rt_fn.h -- the function under proof for the C proof programs: rtanh_d / rtanh_d2 of ../c/rtanh.h (default), or, with
 * -DRT_USE_PROTO, the prototype tanhx_b1_d / tanhx_b1_d2 of tanhx.h (stage K's verified copy) that the library must equal.
 * Also: rt_fpcr_ok() checks that the FP environment is the proofs' model (round to nearest, no flush to zero). */
#ifndef RT_FN_H
#define RT_FN_H
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(RT_USE_PROTO)
#include "tanhx.h"
#define RT_D(x) tanhx_b1_d(x)
#define RT_NAME "tanhx_b1_d (prototype)"
#if RSILU_NEON
#define RT_D2(x) tanhx_b1_d2(x)
#endif
#else
#include "rtanh.h"
#define RT_D(x) rtanh_d(x)
#define RT_NAME "rtanh_d (library)"
#if RSILU_NEON
#define RT_D2(x) rtanh_d2(x)
#endif
#endif

static inline uint64_t rt_bits(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }
static inline uint32_t rt_fbits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static inline float rt_float(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }

/* 1 when the FP control register is in the model: round to nearest (RMode = 0) and FZ = 0 (arm64); 1 elsewhere
 * (other targets: the build scripts only support arm64 macOS; x86 would need MXCSR checks) */
static inline int rt_fpcr_ok(uint64_t *raw) {
#if defined(__aarch64__)
  uint64_t v;
  __asm__ volatile("mrs %0, fpcr" : "=r"(v));
  *raw = v;
  return ((v >> 22) & 3u) == 0 && ((v >> 24) & 1u) == 0;
#else
  *raw = 0;
  return 1;
#endif
}
#endif
