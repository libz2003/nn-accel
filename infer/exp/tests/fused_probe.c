// fused_probe.c -- out-of-line copies of the crexp entry points; tests count the fused multiply-add instructions in the
// object file under different -ffp-contract / fast-math-like flags (they must not change: the only fused operations are
// the explicit fma calls).
#include "../c/crexp.h"
double probe_crexp(double x) { return crexp(x); }
void probe_array(const double *x, double *y, size_t n) { crexp_array(x, y, n); }
int probe_selftest(void) { return crexp_selftest(); }
#if CREXP_NEON
float64x2_t probe_d2(float64x2_t x) { return crexp_d2(x); }
#endif
