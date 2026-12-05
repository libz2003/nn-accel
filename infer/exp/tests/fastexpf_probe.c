// fastexpf_probe.c -- an object with only the fastexpf entry points: its fused multiply-add instructions are counted by
// fastexpf_parity.py (must equal the count of the same flags plus -ffp-contract=off: no contraction beyond the explicit fma).
#include "../c/fastexpf.h"
float probe_fastexpf(float x) { return fastexpf(x); }
float probe_fastexpf_portable(float x) { return fastexpf_portable(x); }
void probe_fastexpf_array(const float *x, float *y, size_t n) { fastexpf_array(x, y, n); }
#if FASTEXPF_NEON
float32x4_t probe_fastexpf_f4(float32x4_t x) { return fastexpf_f4(x); }
#endif
