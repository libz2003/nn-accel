#!/bin/bash
# run_proofs.sh OUTDIR [--consts FILE] [--proto DIR] [--no-measure]
# Runs proof items 1-6 in order and writes OUTDIR/p1.json ... p6.json (+ logs, the C binaries, the item 5 work files).
# Exit 0 only if items 1, 2 and 5 are proven and item 6's enumeration of the steps of the computed Q passed its self-checks.
#   --consts FILE   constants record (default ../rtanh.json)
#   --proto DIR     prove the prototype tanhx.h in DIR instead of ../c/rtanh.h (C programs only)
#   --no-measure    skip the MPFR measurement over F (needs MPFR_PREFIX; otherwise skipped anyway)
# Environment: PYTHON (default python3; needs gmpy2, mpmath, numpy), RSILU_DIR, MPFR_PREFIX (see build_c.sh).
# CPU only; at most 4 processes at a time. About 1.5-2 minutes on an M5 Pro (the MPFR measurement over F, when MPFR_PREFIX is set,
# is most of it).
set -euo pipefail
HERE="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
OUT="$1"; shift
CONSTS=()
PROTO=()
MEASURE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --consts) CONSTS=(--consts "$2"); shift 2 ;;
    --proto) PROTO=("$2"); shift 2 ;;
    --no-measure) MEASURE=0; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
PY="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${OUT}/bin" "${OUT}/work"
step() { echo "== $1  $(date '+%Y-%m-%d %H:%M:%S')  load $(sysctl -n vm.loadavg 2>/dev/null || uptime)"; }
step build
bash "${HERE}/build_c.sh" "${OUT}/bin" ${PROTO[@]+"${PROTO[@]}"} | tee "${OUT}/build.log"
step p1
"${PY}" -I -B "${HERE}/p1_approx.py" ${CONSTS[@]+"${CONSTS[@]}"} --order 16 --out "${OUT}/p1.json" > "${OUT}/p1.log"
step p2
"${PY}" -I -B "${HERE}/p2_round.py" ${CONSTS[@]+"${CONSTS[@]}"} --out "${OUT}/p2.json" > "${OUT}/p2.log"
step p3
"${PY}" -I -B "${HERE}/p3_sat.py" ${CONSTS[@]+"${CONSTS[@]}"} --out "${OUT}/p3.json" > "${OUT}/p3.log"
MEAS=()
if [ "${MEASURE}" = 1 ] && [ -x "${OUT}/bin/measure_f32" ]; then
  step measure
  : > "${OUT}/measured.jsonl"
  E=(0x31000000 0x35400000 0x39800000 0x3dc00000 0x42000000)
  for k in 0 1 2 3; do
    "${OUT}/bin/measure_f32" "${E[$k]}" "${E[$((k + 1))]}" > "${OUT}/work/measured_${k}.json" &
  done
  wait
  cat "${OUT}"/work/measured_[0-3].json >> "${OUT}/measured.jsonl"
  MEAS=(--measured "${OUT}/measured.jsonl")
fi
step p4
"${PY}" -I -B "${HERE}/p4_total.py" ${CONSTS[@]+"${CONSTS[@]}"} --p1 "${OUT}/p1.json" --p3 "${OUT}/p3.json" ${MEAS[@]+"${MEAS[@]}"} --out "${OUT}/p4.json" > "${OUT}/p4.log"
step p5
"${PY}" -I -B "${HERE}/p5_f32.py" ${CONSTS[@]+"${CONSTS[@]}"} --bin "${OUT}/bin" --p4 "${OUT}/p4.json" --work "${OUT}/work" --out "${OUT}/p5.json" > "${OUT}/p5.log"
step p6
"${PY}" -I -B "${HERE}/p6_mono.py" ${CONSTS[@]+"${CONSTS[@]}"} --bin "${OUT}/bin" --p4 "${OUT}/p4.json" --p5 "${OUT}/p5.json" --out "${OUT}/p6.json" > "${OUT}/p6.log"
step done
"${PY}" -I -B - "${OUT}" <<'EOF'
import json, sys
o = sys.argv[1]
j = {k: json.load(open('%s/%s.json' % (o, k))) for k in ('p1', 'p2', 'p3', 'p4', 'p5', 'p6')}
print('constants sha256 %s (frozen B1: %s)' % (j['p1']['constants']['consts_sha256'], j['p1']['constants']['equals_frozen_b1']))
print('item 1: |e| <= %s proven: %s (sampled max %s)' % (j['p1']['proven_bound_E_approx'], j['p1']['all_proven'], j['p1']['comparison_not_proof']['sampled_max_abs_e']))
print('item 2: rounding <= %s (%s u) proven: %s' % (j['p2']['proven_bound_E_round'], j['p2']['E_round_in_u'], j['p2']['all_proven']))
print('item 3: saturation <= %s; t(c) = %s; jump at c %s' % (j['p3']['E_sat_upper'], j['p3']['t_hat_at_c'], j['p3']['jump_next_c_minus_c']))
w = j['p3']['window_2^20_measured']
print('item 3 (measured): last %d doubles up to c: t = 1 for %d, t = 1 - 2^-53 for %d, other %d; smallest t = 1 - %d 2^-53 (%d times); max rel %.4g' % (
      w['doubles_below_c_incl_c'], w['results_equal_1'], w['results_equal_1_minus_2^-53'], w['results_other'], w['smallest_t_as_k'],
      w['smallest_t_count'], w['max_rel_err_vs_mpfr']))
m = j['p4'].get('measured_not_proof')
print('item 4: TOTAL B = %s (%.3f u, < %.2f ulps)%s' % (j['p4']['TOTAL_BOUND_B'], j['p4']['TOTAL_BOUND_B_in_u'], j['p4']['in_ulps_of_exact_value_at_most'],
      '; measured max rel %.4g at x = %.17g, max %.4g ulps' % (m['max_rel'], m['max_rel_x'], m['max_ulp']) if m else ''))
p5 = j['p5']
print('item 5: patterns %d, decided by bound %d, undecided -> MPFR %d: %s; failures %d; STATEMENT_PROVEN %s' % (
      p5['all_patterns'], p5['finite_nonzero_decided_by_bound'], p5['undecided_sent_to_mpfr'], p5['mpfr_results'], len(p5['failures']), p5['STATEMENT_PROVEN']))
p6 = j['p6']
print('item 6: proven drop < %.2f ulps; windows: %d drops, max %.4g ulps at %.17g; float32 inputs: %s' % (
      p6['proven_max_drop_ulps'], p6['windows']['total_drops'], p6['windows']['max_drop_ulps'], p6['windows']['max_drop_ulps_x'], p6.get('float32_inputs_all')))
qs = p6['q_steps_enumerated']
print('item 6 (enumerated): steps of the computed Q in [%.17g, %.17g]: %d, drops at them %d (max %.4g ulps); first drop for x > 0 at %s; self-checks ok: %s' % (
      qs['lo_dec'], qs['hi_dec'], qs['q_steps'], qs['drops'], qs['max_drop_ulps'], qs['first_drop_for_x_gt_0'], qs['self_checks_ok']))
ok = j['p1']['all_proven'] and j['p2']['all_proven'] and p5['STATEMENT_PROVEN'] and qs['self_checks_ok']
print('ALL PROOFS:', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
EOF
