"""summary.py OUTDIR RUN_OK OUT_JSON -- the numbers of a run_proofs.sh run (OUTDIR/p1.json ... p6.json) in one small JSON without
machine paths, for tests/out/proof.json (tests/run_all.sh calls it). RUN_OK is "true" when run_proofs.sh exited 0.
"passed" = run_proofs.sh exited 0, items 1 and 2 report all_proven, item 5 reports STATEMENT_PROVEN with 0 failures, 0 NaN / inf /
zero / NEON-lane / oddness failures and every negative-control neighbour reported, item 6's enumeration of the steps of the computed Q
passed its self-checks, and every item loaded the frozen B1 constants."""
import json, os, sys

o, run_ok, out = sys.argv[1], sys.argv[2] == "true", sys.argv[3]
j = {}
for k in ("p1", "p2", "p3", "p4", "p5", "p6"):
    p = os.path.join(o, k + ".json")
    j[k] = json.load(open(p)) if os.path.exists(p) else None
S = {"run_proofs_exit_ok": run_ok, "missing_outputs": [k for k, v in j.items() if v is None]}
if not S["missing_outputs"]:
    p1, p2, p3, p4, p5, p6 = (j[k] for k in ("p1", "p2", "p3", "p4", "p5", "p6"))
    S["constants_sha256"] = p1["constants"]["consts_sha256"]
    S["constants_file"] = p1["constants"]["consts_file"]
    S["equals_frozen_b1_every_item"] = all(j[k]["constants"]["equals_frozen_b1"] for k in j)
    S["item1_E_approx_proven"] = p1["proven_bound_E_approx"]
    S["item1_all_proven"] = p1["all_proven"]
    S["item1_sampled_max_not_proof"] = [p1["comparison_not_proof"]["sampled_max_abs_e"], p1["comparison_not_proof"]["at_x"]]
    S["item2_E_round_proven"] = [p2["proven_bound_E_round"], p2["E_round_in_u"]]
    S["item2_tiny_t_equals_x_for_abs_x_le_2^-30"] = p2["tiny_region"]["P_and_Q_exactly_1_for_abs_x_le_2^-30"]
    S["item2_tiny_rel_err_vs_tanh"] = p2["tiny_region"]["rel_err_of_t=x_vs_tanh_upper"]
    S["item2_all_proven"] = p2["all_proven"]
    S["item3_E_sat"] = p3["E_sat_upper"]
    S["item3_t_at_c_and_unclamped"] = [p3["t_hat_at_c"], p3["t_hat_at_c_unclamped"]]
    S["item3_jump_at_c"] = p3["jump_next_c_minus_c"]
    S["item3_window_below_c_measured"] = {k: p3["window"][k] for k in ("doubles_below_c_incl_c", "max_rel_err_vs_mpfr", "clamp_acted_count")}
    w20 = p3["window_2^20_measured"]
    S["item3_window_2^20_below_c_measured"] = {k: w20[k] for k in (
        "doubles_below_c_incl_c", "results_equal_1", "results_equal_1_minus_2^-53", "results_other",
        "count_by_k_for_t_equal_1_minus_k_2^-53", "smallest_t_as_k", "smallest_t_count", "smallest_t_at_x_dec",
        "smallest_t_at_largest_x_dec", "max_rel_err_vs_mpfr", "clamp_acted_count")}
    S["item4_B"] = [p4["TOTAL_BOUND_B"], p4["TOTAL_BOUND_B_in_u"], p4["TOTAL_BOUND_B_hex_up"]]
    S["item4_clamp_cannot_act_for_abs_x_at_most"] = p4["clamp_cannot_act_for_abs_x_at_most"]
    if p4.get("measured_not_proof"):
        m = p4["measured_not_proof"]
        S["item4_measured_not_proof"] = {k: m[k] for k in ("n", "max_rel", "max_rel_x", "max_ulp", "mean_ulp", "share_over_1ulp",
                                                           "bound_over_measured_max_rel")}
    t = p5["totals"]
    S["item5"] = {"patterns": p5["all_patterns"], "decided_by_bound": p5["finite_nonzero_decided_by_bound"],
                  "undecided_sent_to_mpfr": p5["undecided_sent_to_mpfr"], "mpfr_results": p5["mpfr_results"],
                  "failures": len(p5["failures"]), "nan": [t["nan"], t["nan_bad"]], "inf": [t["inf"], t["inf_bad"]],
                  "zero": [t["zero"], t["zero_bad"]], "neon_lane_compares": t["neon_lane_compares"], "neon_mismatch": t["neon_mismatch"],
                  "odd_bad": t["odd_bad"], "abs_t_gt_1": t["abs_t_gt_1"],
                  "sample_patterns": p5["sample"]["patterns"], "sample_mpfr_checked_ok": p5["sample"]["mpfr"]["ok"],
                  "sample_C_vs_python_mismatch": p5["sample"]["C_vs_python_canon_mismatch"],
                  "negative_control": p5["checker_negative_control_neighbour_of_z"], "STATEMENT_PROVEN": p5["STATEMENT_PROVEN"]}
    S["item6"] = {"proven_max_drop_ulps": p6["proven_max_drop_ulps"], "proven_monotone": p6["proven_monotone"],
                  "windows_measured": {k: p6["windows"][k] for k in ("count", "doubles_per_window", "total_drops", "total_z_drops",
                                                                     "max_drop_ulps", "max_drop_ulps_x")},
                  "first_window_with_drops_x0": next((r["x0"] for r in p6["windows"]["rows"] if r["drops"]), None),
                  "float32_inputs_measured": p6.get("float32_inputs_all")}
    qs = p6["q_steps_enumerated"]
    S["item6"]["q_steps_enumerated"] = {k: qs[k] for k in (
        "lo_dec", "hi_dec", "q_at_lo", "first_q_step_x_dec", "q_steps", "drops", "drops_of_1_ulp", "max_drop_ulps", "share_of_steps_with_a_drop", "first_drop_x",
        "first_drop_x_dec", "first_drop_for_x_gt_0", "self_checks_ok")}
    nc = p5["checker_negative_control_neighbour_of_z"]
    S["passed"] = bool(run_ok and S["equals_frozen_b1_every_item"] and p1["all_proven"] and p2["all_proven"] and p5["STATEMENT_PROVEN"]
                       and not p5["failures"] and t["nan_bad"] == 0 and t["inf_bad"] == 0 and t["zero_bad"] == 0
                       and t["neon_mismatch"] == 0 and t["odd_bad"] == 0 and t["abs_t_gt_1"] == 0
                       and nc["tried"] > 0 and nc["reported_FAIL"] == nc["tried"] and qs["self_checks_ok"])
else:
    S["passed"] = False
json.dump(S, open(out, "w"), indent=1)
print(json.dumps({k: S.get(k) for k in ("passed", "item1_E_approx_proven", "item2_E_round_proven", "item4_B")}))
sys.exit(0 if S["passed"] else 1)
