// c_consts.c — prints the bits of every RTANH_* constant as the compiler parsed it (check_literals.py compares them with rtanh.json).
// usage: c_consts   (one line per constant: NAME HEXBITS)
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#ifdef RTANH_HEADER
#include RTANH_HEADER
#else
#include "../c/rtanh.h"
#endif

static void pr(const char *name, double v) { uint64_t u; memcpy(&u, &v, 8); printf("%s %016" PRIx64 "\n", name, u); }

int main(void) {
  pr("RTANH_C", RTANH_C);
  pr("RTANH_P0", RTANH_P0); pr("RTANH_P1", RTANH_P1); pr("RTANH_P2", RTANH_P2); pr("RTANH_P3", RTANH_P3); pr("RTANH_P4", RTANH_P4);
  pr("RTANH_P5", RTANH_P5); pr("RTANH_P6", RTANH_P6); pr("RTANH_P7", RTANH_P7); pr("RTANH_P8", RTANH_P8); pr("RTANH_P9", RTANH_P9);
  pr("RTANH_Q0", RTANH_Q0); pr("RTANH_Q1", RTANH_Q1); pr("RTANH_Q2", RTANH_Q2); pr("RTANH_Q3", RTANH_Q3); pr("RTANH_Q4", RTANH_Q4);
  pr("RTANH_Q5", RTANH_Q5); pr("RTANH_Q6", RTANH_Q6); pr("RTANH_Q7", RTANH_Q7); pr("RTANH_Q8", RTANH_Q8); pr("RTANH_Q9", RTANH_Q9);
  pr("RTANH_Q10", RTANH_Q10);
  return 0;
}
