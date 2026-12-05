/* qsteps.c -- proof item 6 (enumeration part): every step of the computed Q^ of the canonical evaluation for x in [LO, HI], and
 * the drops of t^ = RT_D(x) at those steps.
 * The argument (proof/README.md, item 6): for 0 < x <= c the computed s^ = fl(x x), P^, Q^ (positive coefficients, Horner with
 * separately rounded operations) and y^ = fl(x P^) are non-decreasing functions of x, and for a fixed Q^ the quotient fl(y^ / Q^)
 * and the clamp are non-decreasing in y^. So between neighbouring doubles x- < x a drop t^(x) < t^(x-) can occur only where
 * Q^(x) > Q^(x-). Because Q^ is non-decreasing, bisection over the bit patterns finds the next step exactly: the smallest double b
 * in (a, HI] with Q^(b) > Q^(a). The program walks from step to step over [LO, HI] and compares t^ at each step with t^ at the
 * double just below it; between steps there is no drop by the argument.
 * Self-checks (code checks, not part of the argument): (1) the program's own canonical evaluation (coefficients from the command
 * line) equals RT_D bit for bit at both doubles of every step; (2) Q^ of the double just below a step equals the previous value,
 * as monotonicity predicts; (3) a brute-force walk over W consecutive doubles centred on the first drop finds exactly the steps and
 * drops that the enumeration finds in the same range, and so does a second walk over W doubles from X1 (a denser region, outside
 * [LO, HI] if wanted: the argument holds for every 0 < x <= c); (4) RT_D(LO) = LO and RT_D of the double below LO is that double
 * (proof item 2 gives t^ = x for |x| <= 2^-30, so with LO = 2^-30 the first drop found here is the first one for x > 0).
 * usage: qsteps LO HI W X1 q0 ... q10 p0 ... p9     (LO, HI, X1 and the coefficients as hexfloat or decimal; W: doubles)
 * -> one JSON line */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "rt_fn.h"

static double QC[11], PC[10];

static double qhat(double x) {
  RSILU_FP_OFF
  const double s = x * x;
  double Q = QC[10] * s; RSILU_KEEP(Q); Q = Q + QC[9];
  for (int k = 8; k >= 0; k--) { Q = Q * s; RSILU_KEEP(Q); Q = Q + QC[k]; }
  return Q;
}

static double that(double x) {  /* the canonical evaluation for 0 < x <= c (no threshold branch needed in [LO, HI]) */
  RSILU_FP_OFF
  const double s = x * x;
  double P = PC[9] * s; RSILU_KEEP(P); P = P + PC[8];
  for (int k = 7; k >= 0; k--) { P = P * s; RSILU_KEEP(P); P = P + PC[k]; }
  double Q = QC[10] * s; RSILU_KEEP(Q); Q = Q + QC[9];
  for (int k = 8; k >= 0; k--) { Q = Q * s; RSILU_KEEP(Q); Q = Q + QC[k]; }
  double y = x * P; RSILU_KEEP(y);
  y = y / Q;
  y = y > 1.0 ? 1.0 : y;
  y = y < -1.0 ? -1.0 : y;
  return y;
}

static double dbl(uint64_t u) { double v; memcpy(&v, &u, 8); return v; }

typedef struct {
  uint64_t steps, drops, drops_1ulp, own_mismatch, below_ne;
  double first_step_x, first_step_q, first_x, first_tprev, first_t, first_qprev, first_q, maxu, maxu_x;
} stats_t;

/* every step of Q^ for x in (lo, hi]: b with Q^(b) > Q^(b - 1 ulp) */
static void enumerate(uint64_t lo, uint64_t hi, stats_t *S) {
  memset(S, 0, sizeof *S);
  uint64_t cur = lo;
  double qcur = qhat(dbl(lo));
  const double qhi = qhat(dbl(hi));
  while (cur < hi && qhi > qcur) {
    uint64_t a = cur, b = hi;  /* Q^(a) <= qcur < Q^(b) */
    while (b - a > 1) {
      const uint64_t m = a + (b - a) / 2;
      if (qhat(dbl(m)) > qcur) b = m; else a = m;
    }
    const double x = dbl(b), xp = dbl(b - 1);
    const double qn = qhat(x), qp = qhat(xp);
    if (qp != qcur) S->below_ne++;
    const double t = RT_D(x), tp = RT_D(xp);
    if (rt_bits(t) != rt_bits(that(x)) || rt_bits(tp) != rt_bits(that(xp))) S->own_mismatch++;
    if (S->steps == 0) { S->first_step_x = x; S->first_step_q = qn; }
    S->steps++;
    if (t < tp) {
      S->drops++;
      const double du = (tp - t) / (tp - nextafter(tp, 0.0));
      if (du <= 1.0) S->drops_1ulp++;
      if (S->first_x == 0) { S->first_x = x; S->first_tprev = tp; S->first_t = t; S->first_qprev = qp; S->first_q = qn; }
      if (du > S->maxu) { S->maxu = du; S->maxu_x = x; }
    }
    qcur = qn;
    cur = b;
  }
}

typedef struct { uint64_t lo, hi, steps, drops, esteps, edrops; } brute_t;

/* self-check (3): the steps of Q^ and the drops of t^ along every double in (lo, hi], and the enumeration over the same range */
static void brute(uint64_t lo, uint64_t hi, brute_t *B) {
  stats_t E;
  enumerate(lo, hi, &E);
  B->lo = lo; B->hi = hi; B->steps = 0; B->drops = 0; B->esteps = E.steps; B->edrops = E.drops;
  double qprev = qhat(dbl(lo)), tprev = RT_D(dbl(lo));
  for (uint64_t u = lo + 1; u <= hi; u++) {
    const double x = dbl(u), q = qhat(x), t = RT_D(x);
    if (q != qprev) B->steps++;
    if (t < tprev) B->drops++;
    qprev = q; tprev = t;
  }
}

static void print_brute(const char *name, const brute_t *B, int comma) {
  printf("\"%s\": {\"doubles\": %llu, \"from\": \"%a\", \"to\": \"%a\", \"q_steps\": %llu, \"drops\": %llu, \"enumerated_q_steps\": %llu, "
         "\"enumerated_drops\": %llu, \"agree\": %s}%s", name, (unsigned long long)(B->hi - B->lo), dbl(B->lo), dbl(B->hi),
         (unsigned long long)B->steps, (unsigned long long)B->drops, (unsigned long long)B->esteps, (unsigned long long)B->edrops,
         B->steps == B->esteps && B->drops == B->edrops ? "true" : "false", comma ? ", " : "");
}

int main(int argc, char **argv) {
  if (argc != 5 + 11 + 10) { fprintf(stderr, "usage: qsteps LO HI W X1 q0 ... q10 p0 ... p9\n"); return 2; }
  uint64_t fp;
  if (!rt_fpcr_ok(&fp)) { fprintf(stderr, "FPCR not in the model\n"); return 2; }
  const double LO = strtod(argv[1], 0), HI = strtod(argv[2], 0);
  const uint64_t W = strtoull(argv[3], 0, 0);
  const double X1 = strtod(argv[4], 0);
  for (int k = 0; k < 11; k++) QC[k] = strtod(argv[5 + k], 0);
  for (int k = 0; k < 10; k++) PC[k] = strtod(argv[16 + k], 0);
  if (!(LO > 0 && HI > LO && W >= 2 && X1 > 0 && X1 < 1)) { fprintf(stderr, "need 0 < LO < HI, W >= 2, 0 < X1 < 1\n"); return 2; }
  for (int k = 0; k < 11; k++) if (!(QC[k] > 0)) { fprintf(stderr, "q%d not positive\n", k); return 2; }
  for (int k = 0; k < 10; k++) if (!(PC[k] > 0)) { fprintf(stderr, "p%d not positive\n", k); return 2; }
  const uint64_t lo = rt_bits(LO), hi = rt_bits(HI);
  const int t_lo_is_x = rt_bits(RT_D(LO)) == lo, t_below_lo_is_x = rt_bits(RT_D(dbl(lo - 1))) == lo - 1;
  stats_t S;
  enumerate(lo, hi, &S);
  /* self-check (3): brute force over W consecutive doubles centred on the first drop (or from LO if there is none), and from X1 */
  uint64_t wlo = S.first_x != 0 ? rt_bits(S.first_x) - W / 2 : lo;
  if (wlo < lo) wlo = lo;
  const uint64_t whi = wlo + W > hi ? hi : wlo + W;
  brute_t B1, B2;
  brute(wlo, whi, &B1);
  brute(rt_bits(X1), rt_bits(X1) + W, &B2);
  printf("{\"fn\": \"%s\", \"lo\": \"%a\", \"hi\": \"%a\", \"lo_dec\": %.17g, \"hi_dec\": %.17g, \"q_steps\": %llu, \"drops\": %llu, "
         "\"drops_of_1_ulp\": %llu, \"max_drop_ulps\": %.6g, \"max_drop_ulps_x\": %.17g, \"first_drop_x\": \"%a\", "
         "\"first_drop_x_dec\": %.17g, "
         "\"first_drop_t_below\": \"%a\", \"first_drop_t\": \"%a\", \"first_drop_q_below\": \"%a\", \"first_drop_q\": \"%a\", "
         "\"q_at_lo\": \"%a\", \"first_q_step_x\": \"%a\", \"first_q_step_x_dec\": %.17g, \"first_q_step_q\": \"%a\", "
         "\"t_equals_x_at_lo\": %s, \"t_equals_x_just_below_lo\": %s, \"own_eval_vs_fn_mismatches\": %llu, "
         "\"q_just_below_step_not_previous_value\": %llu, ",
         RT_NAME, LO, HI, LO, HI, (unsigned long long)S.steps, (unsigned long long)S.drops, (unsigned long long)S.drops_1ulp, S.maxu,
         S.maxu_x, S.first_x, S.first_x, S.first_tprev, S.first_t, S.first_qprev, S.first_q, qhat(LO), S.first_step_x,
         S.first_step_x, S.first_step_q, t_lo_is_x ? "true" : "false",
         t_below_lo_is_x ? "true" : "false", (unsigned long long)S.own_mismatch, (unsigned long long)S.below_ne);
  print_brute("brute_force_at_first_drop", &B1, 1);
  print_brute("brute_force_from_x1", &B2, 0);
  printf("}\n");
  return 0;
}
