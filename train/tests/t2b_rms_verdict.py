"""Step 2b (RMSNorm; runs/metal-tfm/step2b/d/design_T.md T5.4, T1.6, T2.7; decisions.md S2B-23): the criterion fields of the lanes
from the stored records (CPU; reads JSON only, writes one file). Every criterion of T5.4 is a literal boolean field of "criteria";
information is kept out of every criterion (T1.6: records with "info" true are counted apart in n_info_*; RefCheck's own scores_1e4
cases have their own field refcheck_scores_1e4, S2B-23; T2.7's never-run (arm, group) pairs are a table, never_run_pairs).
Amendment R's information records (registration_2b_add3.md; decisions.md S2B-77, S2B-80, S2B-82) are a table of their own,
info_r_table, with S2B-80's split of every such record that is not ok into "bound only" and "other" (info_r_other, info_r_totals):
reported, no criterion; an "other" record of the lane of record is a STOP for the main session (S2B-80), never a field.
A false field does not stop anything here (T5.5 (B)); a failure of this script itself is a harness failure (T5.3 stage 4).
Inputs:
  --in-dir DIR       the lane's outputs: every t2b_rms_fwd*.json, t2b_rms_bwd*.json and t2b_rms_cpu*.json under DIR (recursive)
  --expect FILE      the expected counts (t/out/expect_2b.json: the dry enumeration, t2b_rms_cpu.py part dry, field "parts")
  --a6 FILE --a6-b FILE   the two a6predict outputs of the CPU stage (T3.2: equal byte for byte)
  --lane-checks FILE the lane's own checks (JSON: hashes_start_eq_end, chunks_equal_expected, census_ok, first_metal_chunk_start
                     as epoch seconds); absent -> those fields false
  --out FILE         verdict_2b.json
Exit convention: T2.4 (j) (rc 0 = output written; an escaping exception: traceback, rc 2)."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback

INFO_GROUPS = ("scores_1e4", "tiny_rows")       # t15_common.INFO_GROUPS (T1.6), repeated so that this script imports no torch
INFO_CELLS = ("lim_Hdh16384",)                  # t15_common.INFO_CELLS (T1.6), repeated
ILL_CONDITIONED = ("offset_1e2", "offset_1e3", "offset_1e4", "outlier", "scores_1e4")   # t15_common.ILL_CONDITIONED, repeated
INFO_R_CELLS = ("rd4096", "rd4096b")            # t2b_rms_fwd.INFO_R_CELLS (amendment R, S2B-77, registration_2b_add3.md), repeated
REFCHECK_INFO_GROUPS = ("scores_1e4",)
RC_CASES = (12, 12, 2, 2)
RC_TAIL_CASES = 2
T15_ARMS = ("default", "tg", "f1reg", "tiled", "split", "min", "alt")
T15_A7_ARMS = T15_ARMS + ("default+nan_fill", "tiled+nan_fill")
T16_A7_ARMS = ("default", "tiled", "mm", "tiled_mm", "default@f", "tiled@f", "default+nan_fill", "tiled+nan_fill")
T16_XT_BWD_ARMS = ("kvar2",)
T15_MUT_VARIANTS = ("fast/nf0", "fast/nf1", "tiled/nf0", "tiled/nf1", "tg/nf0", "f1reg/nf0", "split/nf0")
T16_MUT_VARIANTS = ("default/mm", "default/kernel", "tiled/mm", "tiled/kernel", "recomp/mm", "recomp/kernel")
ONLOAD = "rms_onload_no_gain"
ONLOAD_VARIANTS = ("recomp/kernel",)
N_NOOP = 5
# T2.7 (S2B-21 O-T12): the (arm, group) pairs the pinned grids never ran
NEVER_RUN = {
    "T15": [(a, g) for a in ("f1reg", "split", "min", "alt") for g in ("const_rows", "scale_1e3", "scale_1e-3", "offset_1e2",
                                                                       "offset_1e3", "offset_1e4", "outlier", "nan")]
    + [(a, "zero_rows") for a in T15_ARMS],
    "T16": [(a, g) for a in ("tiled_mm", "kvar", "kvar2", "tiled_kvar", "fpfast", "fpfast_recomp@f")
            for g in ("const_rows", "scale_1e3", "scale_1e-3", "nan")]
    + [(a, g) for a in ("tiled_mm", "kvar2", "tiled_kvar", "fpfast") for g in ("offset_1e2", "offset_1e4")]
    + [(a, g) for a in ("tiled_mm", "kvar", "kvar2", "fpfast") for g in ("offset_1e3", "outlier")]
    + [(a, "zero_rows") for a in ("default", "tiled", "mm", "tiled_mm", "kvar", "kvar2", "tiled_kvar", "default@f", "tiled@f",
                                  "fpfast", "fpfast_recomp@f")]}


def refcheck_row_verdict(ok_check, rep):
    """design_T.md T2.4 (h) (the definition of t2b_rms_bwd.py, applied to the stored report)."""
    g = rep.get("grads") if isinstance(rep.get("grads"), dict) else {}
    cf, cg = list(rep.get("cases") or []), list(g.get("cases") or [])

    def strs(cases, pre):
        return {pre + f"B{c['B']}/{c['group']}/kv={c['kv_only']}/{nm}" for c in cases for nm in c["fails"]}
    jf = [c for c in cf if c["group"] not in REFCHECK_INFO_GROUPS]
    jg = [c for c in cg if c["group"] not in REFCHECK_INFO_GROUPS]
    inf_f = [c for c in cf if c["group"] in REFCHECK_INFO_GROUPS]
    inf_g = [c for c in cg if c["group"] in REFCHECK_INFO_GROUPS]
    residual = [f for f in rep.get("fails", []) if f not in (strs(cf, "") | strs(cg, "grad:"))]
    why = []
    if "refused" in rep:
        why.append("check refused")
    if "grads" not in rep:
        why.append("no gradient report")
    if "refused" in g:
        why.append("check_grads refused")
    if residual:
        why.append(f"fails outside the cases: {residual}")
    why += [f"case failed: B{c['B']}/{c['group']}/kv={c['kv_only']}: {c['fails']}" for c in jf if c["fails"]]
    why += [f"grad case failed: B{c['B']}/{c['group']}/kv={c['kv_only']}: {c['fails']}" for c in jg if c["fails"]]
    if (len(jf), len(jg), len(inf_f), len(inf_g)) != RC_CASES:
        why.append(f"case counts {(len(jf), len(jg), len(inf_f), len(inf_g))}")
    return {"ok": not why, "why": why, "ok_check": bool(ok_check), "residual_fails": residual,
            "n_cases": [len(jf), len(jg), len(inf_f), len(inf_g)],
            "scores_1e4_cases": {"check": inf_f, "check_grads": inf_g},
            "worst_judged": max([c["worst_einf_over_bound"] for c in jf + jg], default=0.0)}


def load_outputs(in_dir):
    outs = {"fwd": [], "bwd": [], "cpu": []}
    for dp, dn, fn in os.walk(in_dir):
        dn.sort()
        for f in sorted(fn):
            for k in outs:
                if f.startswith(f"t2b_rms_{k}") and f.endswith(".json"):
                    p = os.path.join(dp, f)
                    outs[k].append((p, json.load(open(p))))
    return outs


def records(outs, drv, part):
    rs = []
    for p, o in outs[drv]:
        rs += list(((o.get("parts") or {}).get(part) or {}).get("records") or [])
    return rs


def cpu_part(outs, part):
    for p, o in outs["cpu"]:
        r = (o.get("parts") or {}).get(part)
        if r is not None:
            return r
    return None


def info_rule(part, r):
    """The registered information rule (T1.6 (1) and amendment R, S2B-77) from a record's own fields: True iff the record must carry
    "info" true. part: t15_grid, t16_grid, limits_ill, t15_mutation, t16_mutation (no-op records excluded), refcheck."""
    grp, cell = r.get("group"), r.get("case")
    amend_r = cell in INFO_R_CELLS and grp not in ILL_CONDITIONED
    if part in ("t15_grid", "t16_grid"):
        return grp in INFO_GROUPS or amend_r
    if part == "limits_ill":
        return grp in INFO_GROUPS or cell in INFO_CELLS
    if part in ("t15_mutation", "t16_mutation"):
        return amend_r
    return r.get("kind") == "info"                  # refcheck: the information rows of t2b_rms_bwd.py refcheck_plan


SMALL = 256                                     # t15_common.SMALL (the rule's e2 threshold), repeated
# The judged entries' names, as compare writes a failing entry into fails (the bare name; its reasons, if any, follow as items of
# their own): T15 t15_metal_fwd.NAMES = ("y",) + reference.SAVED_NAMES, t15_common.SEG_NAMES, t15_common.EXTRA_CHECKS; T16
# t16_common.GRADS (reference.GRAD_NAMES) + t16_common.INTER. Repeated so that this script imports no torch.
ENTRIES = {"T15": ("y", "mu1", "rs1", "xt1", "qkv", "lse", "o", "xmid", "mu2", "rs2", "xt2", "u", "hid", "qkv_q", "qkv_k", "qkv_v",
                   "xmid_inc", "xmid_row", "y_inc", "y_row"),
           "T16": ("dx", "dln1_w", "dln1_b", "dw_qkv", "db_qkv", "dw_proj", "db_proj", "dln2_w", "dln2_b", "dw1", "db1", "dw2", "db2",
                   "du", "dxmid", "do", "dqkv")}


def records_at(outs, drv, part):
    """[(chunk, index in the chunk's list, record)] of one part: chunk = the directory holding the output file (<in-dir>/metal/<chunk>/)."""
    out = []
    for p, o in outs[drv]:
        for i, r in enumerate(list(((o.get("parts") or {}).get(part) or {}).get("records") or [])):
            out.append((os.path.basename(os.path.dirname(p)), i, r))
    return out


def entry_ratio(m):
    """The judged ratio of one stored metrics entry, as seeds_worst / worst_ratio form it (t15_metal_fwd.py :2047-2049, t16_common.py
    :1231-1233): e_inf / bound_inf, and e2 / bound2 where e2 is judged (not pooled, n >= SMALL); None unless every part is a finite
    number."""
    try:
        rs = [m["einf"] / m["boundinf"]]
        if "n_pooled" not in m and (m.get("n") or 0) >= SMALL and m.get("bound2"):
            rs.append(m["e2"] / m["bound2"])
    except (KeyError, TypeError, ZeroDivisionError):
        return None
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in rs):
        return None
    return max(rs)


def r_split(suite, part, r):
    """S2B-80's split of ONE information record of amendment R (registration_2b_add3.md) from its own fields -> (kind, items): kind
    "ok" (the record is ok: neither), "bound_only" (every failing item is an entry judged by ratio, above 1, with no other reason) or
    "other" (anything else); items = [[item, "bound" | "other", detail]] in the record's own order. suite: "T15" or "T16"; part:
    "grid" or "mutation".
    A mutant's record (mutation part, control false) fails only by an error: caught or not is no failure here (A6 judges must-catch
    pairs only, and no pair of R is must-catch)."""
    items = []

    def add(name, cls, detail=None):
        items.append([name, cls, detail])
    if "error" in r:
        add("error", "other", str(r.get("error"))[:200])
    if part == "mutation" and r.get("control") is not True:
        if not isinstance(r.get("caught"), bool) and "error" not in r:
            add("caught:not_a_bool", "other", r.get("caught"))
        return ("other" if items else "ok"), items
    if part == "grid":                              # A7 (T4 (f)) as the verdict judges it for judged records (below, "A7")
        a7 = r.get("a7")
        if not isinstance(a7, dict):
            add("a7:missing", "other")
        else:
            if a7.get("contract") == "off":
                for t in ("xt1", "xt2", "xt1_bwd", "xt2_bwd"):
                    if isinstance(a7.get(t), list) and int(a7[t][2]) != 0:
                        add("a7:mismatch:" + t, "other", a7[t][2])
            for t in ("rs1", "rs2"):
                if isinstance(a7.get(t), list):
                    mx = a7[t][2]
                    if not (isinstance(mx, (int, float)) and not math.isnan(mx) and mx <= 1.0):
                        add("a7:bound:" + t, "other", mx)
    if r.get("path_bad"):
        add("path_bad", "other", r.get("path_bad"))
    if r.get("unwritten"):
        add("unwritten", "other", r.get("unwritten"))
    if r.get("infer_bit_equal_train") is False:
        add("infer_bit_equal_train:false", "other")
    if r.get("functional_vs_autograd_bits_differ"):
        add("functional_vs_autograd", "other", r.get("functional_vs_autograd_bits_differ"))
    fails = r.get("fails") if isinstance(r.get("fails"), list) else []
    if "fails" in r and not isinstance(r.get("fails"), list):
        add("fails:not_a_list", "other")
    if "n_fails" in r and r.get("n_fails") != len(fails):
        add("fails:truncated", "other", r.get("n_fails"))
    met = r.get("metrics") if isinstance(r.get("metrics"), dict) else None
    bound = set()
    for f in fails:                                 # pass 1: the training compare's entries
        s = str(f)
        if s not in ENTRIES[suite]:
            continue
        if met is not None:                         # grid arms keep their failing entries' metrics: the stored ratio itself
            m = met.get(s)
            if isinstance(m, dict) and m.get("ok") is False and m.get("reasons") == [] and (entry_ratio(m) or 0.0) > 1.0:
                bound.add(s)
        else:                                       # twins / controls keep no metrics: a bare entry with no reason item failed on
            bound.add(s)                            # its ratio (t15_common.py :1180, :1641); "worst" below excludes not-a-number
    for f in fails:                                 # pass 2: every item in the record's order
        s = str(f)
        if s.startswith("infer:"):
            e = s[len("infer:"):]
            m = (met or {}).get(e)
            same = e in bound and isinstance(m, dict) and "n_pooled" not in m and r.get("infer_bit_equal_train") is True
            add(s, "bound" if same else "other")
        else:
            add(s, "bound" if s in bound else "other")
    if met is None and any(c == "bound" for _, c, _ in items):
        w = r.get("worst")
        wr = w[0] if isinstance(w, list) and w and isinstance(w[0], (int, float)) and not isinstance(w[0], bool) else None
        if wr is None or not math.isfinite(wr) or wr < 1.0:
            add("worst", "other", wr)
    if not items:
        if r.get("ok") is True:
            return "ok", []
        add("not_ok:no_item", "other", r.get("ok"))
    return ("bound_only" if all(c == "bound" for _, c, _ in items) else "other"), items


def info_r_report(outs):
    """S2B-77's table of amendment R's information records with S2B-80's split (reported, no criterion): per (suite, part, cell,
    group, arm or variant) records, not_ok, bound_only, other, worst_ratio (grid records and controls), ratio_over_1, mutants,
    caught; the list of "other" records; totals."""
    rows, other = {}, []
    tot = {"records": 0, "not_ok": 0, "bound_only": 0, "other": 0}
    by = {}
    for suite, drv, part in (("T15", "fwd", "grid"), ("T16", "bwd", "grid"), ("T15", "fwd", "mutation"), ("T16", "bwd", "mutation")):
        for chunk, i, r in records_at(outs, drv, part):
            if r.get("info") is not True or r.get("noop") is True or r.get("case") not in INFO_R_CELLS \
                    or r.get("group") in ILL_CONDITIONED:
                continue
            arm = r.get("tuning") if part == "grid" else r.get("variant")
            k = f"{suite}|{part}|{r.get('case')}|{r.get('group')}|{arm}"
            t = rows.setdefault(k, {"suite": suite, "part": part, "cell": r.get("case"), "group": r.get("group"), "arm": arm,
                                    "records": 0, "not_ok": 0, "bound_only": 0, "other": 0, "worst_ratio": None,
                                    "ratio_over_1": 0, "mutants": 0, "caught": 0,
                                    **({"by_mutant": {}} if part == "mutation" else {})})
            b = by.setdefault(f"{suite}|{part}", {"records": 0, "not_ok": 0, "bound_only": 0, "other": 0})
            kind, its = r_split(suite, part, r)
            mutant = part == "mutation" and r.get("control") is not True
            for d in (t, b, tot):
                d["records"] += 1
                d["not_ok"] += kind != "ok"
                d["bound_only"] += kind == "bound_only"
                d["other"] += kind == "other"
            if mutant:
                t["mutants"] += 1
                t["caught"] += r.get("caught") is True
                bm = t["by_mutant"].setdefault(str(r.get("mutation")), [0, 0])     # S2B-84's listing: [mutant records, caught]
                bm[0] += 1
                bm[1] += r.get("caught") is True
            else:
                w = r.get("worst")
                wr = w[0] if isinstance(w, list) and w and isinstance(w[0], (int, float)) and not isinstance(w[0], bool) else None
                if wr is not None:
                    t["worst_ratio"] = wr if t["worst_ratio"] is None or not (wr <= t["worst_ratio"]) else t["worst_ratio"]
                    t["ratio_over_1"] += wr > 1
            if kind == "other":
                other.append({"chunk": chunk, "part": part, "index": i, "suite": suite, "cell": r.get("case"),
                              "group": r.get("group"), "arm": arm, "mutation": r.get("mutation"), "items": its})
    other.sort(key=lambda o: (o["chunk"], o["part"], o["index"]))
    return {"table": [dict(v, key=k, **({"by_mutant": dict(sorted(v["by_mutant"].items()))} if "by_mutant" in v else {}))
                      for k, v in sorted(rows.items())], "other": other,
            "totals": dict(tot, by_part={k: by[k] for k in sorted(by)})}


def judged(rs):
    return [r for r in rs if r.get("info") is not True]


def infos(rs):
    return [r for r in rs if r.get("info") is True]


def lit(v):
    return v is True


def _counts_ok(rs, expect, key):
    e = (expect.get("parts") or {}).get(key) or {}
    return "judged" in e and len(judged(rs)) == e["judged"] and len(infos(rs)) == e.get("info", 0)


def _sum3(rs, field, tensor, i=0):
    return sum(int((r.get(field) or {}).get(tensor, [0, 0, 0])[i]) for r in rs if isinstance((r.get(field) or {}).get(tensor), list))


def verdict(outs, expect, a6a, a6b, a6a_path, a6b_path, lane):
    c = {}
    cpu = {p: cpu_part(outs, p) for p in ("a1", "a2", "a3", "a6v", "export", "t1")}
    c["a1_ok"], c["a2_ok"], c["a3_ok"] = (lit((cpu[k] or {}).get("ok")) for k in ("a1", "a2", "a3"))
    c["a6_validate_ok"] = lit((cpu["a6v"] or {}).get("ok"))
    c["export_refusal_ok"] = lit((cpu["export"] or {}).get("ok"))
    c["t1_cases_unchanged"] = lit((cpu["t1"] or {}).get("ok"))
    g15, g16 = records(outs, "fwd", "grid"), records(outs, "bwd", "grid")
    c["a4_grid_count"] = _counts_ok(g15, expect, "fwd:grid")
    c["a5_grid_count"] = _counts_ok(g16, expect, "bwd:grid")
    c["a4_grid_ok"] = bool(judged(g15)) and all(r.get("ok") is True for r in judged(g15))
    mu_ok = True
    for arm in T15_A7_ARMS:
        rs = [r for r in judged(g15) if r.get("tuning") == arm]
        mu_ok &= _sum3(rs, "mu_exact", "mu1") > 0 and _sum3(rs, "mu_exact", "mu2") > 0
    c["a4_mu_counted"] = bool(mu_ok)
    zr_ok = True
    for arm in T15_ARMS:
        rs = [r for r in judged(g15) if r.get("tuning") == arm and r.get("group") == "zero_rows"]
        zr_ok &= sum(int((r.get("zero_rows_exact") or {}).get("rows", 0)) for r in rs) > 0
        zr_ok &= all(_sum3(rs, "zero_rows_exact", t) > 0 for t in ("mu1", "rs1", "xt1"))
    c["a4_zero_rows_counted"] = bool(zr_ok)
    for crit, drv, part, key in (("a4_limits_ill_ok", "fwd", "limits_ill", "fwd:limits_ill"), ("a4_model_ok", "fwd", "model", "fwd:model"),
                                 ("a4_determinism_ok", "fwd", "determinism", "fwd:determinism"),
                                 ("a4_compile_ok", "fwd", "compile", "fwd:compile"), ("a5_opcheck_ok", "bwd", "opcheck", "bwd:opcheck"),
                                 ("a5_determinism_ok", "bwd", "determinism", "bwd:determinism"),
                                 ("a5_compile_ok", "bwd", "compile", "bwd:compile"), ("a5_t17_ok", "bwd", "model", "bwd:model")):
        rs = records(outs, drv, part)
        c[crit] = bool(judged(rs)) and all(r.get("ok") is True for r in judged(rs)) and _counts_ok(rs, expect, key)
    c["a5_grid_ok"] = bool(judged(g16)) and all(r.get("ok") is True for r in judged(g16))
    # RefCheck (T2.4 (h); S2B-23 reading (a))
    rc = records(outs, "bwd", "refcheck")
    rows = {r.get("row"): r for r in rc}
    rc_ok, rc_mu, rc_scores = True, True, []
    for i in (1, 2, 3, 4):
        r = rows.get(i)
        if r is None or not isinstance(r.get("report"), dict):
            rc_ok = rc_mu = False
            continue
        v = refcheck_row_verdict(r.get("ok_check"), r["report"])
        sv = r.get("tune_check_seed")
        inp = r.get("inputs") or {}
        rc_ok &= v["ok"] and r.get("info") is not True and isinstance(sv, list) and len(sv) == 2 \
            and isinstance(inp.get("sha256"), str) and len(inp["sha256"]) == 64 \
            and isinstance(r.get("dy_sha256"), str) and len(r["dy_sha256"]) == 64
        mu = [e for e in (r["report"].get("mu_exact") or []) if isinstance(e, list) and len(e) == 6 and e[1] not in REFCHECK_INFO_GROUPS]
        rc_mu &= sum(int(e[4]) for e in mu if e[3] == "mu1") > 0 and sum(int(e[4]) for e in mu if e[3] == "mu2") > 0
        for which, cases in v["scores_1e4_cases"].items():
            for cs in cases:
                rc_scores.append({"row": i, "shape": r.get("shape"), "tuning": r.get("tuning"), "call": which, "B": cs.get("B"),
                                  "kv_only": cs.get("kv_only"), "fails": cs.get("fails"), "worst": cs.get("worst_einf_over_bound")})
    r5 = rows.get(5)
    if r5 is None or not isinstance(r5.get("report"), dict):
        rc_ok = False
    else:
        rep = r5["report"]
        inp = r5.get("inputs") or {}
        rc_ok &= r5.get("ok_check") is True and rep.get("ok") is True and "skipped" not in rep \
            and len(rep.get("cases") or []) == RC_TAIL_CASES and isinstance(r5.get("tune_check_long_seed"), list) \
            and isinstance(inp.get("sha256"), str) and len(inp["sha256"]) == 64
    c["a5_refcheck_ok"] = bool(rc_ok) and _counts_ok(rc, expect, "bwd:refcheck")
    c["a5_refcheck_mu_counted"] = bool(rc_mu)
    # A6
    a6_equal = a6a is not None and a6b is not None and open(a6a_path, "rb").read() == open(a6b_path, "rb").read()
    first = (lane or {}).get("first_metal_chunk_start")
    before = a6a is not None and isinstance(first, (int, float)) and max(os.path.getmtime(a6a_path), os.path.getmtime(a6b_path)) < first
    c["a6_set_fixed"] = bool(a6_equal and before)
    c["a6_every_mutant_must_catch"] = lit((a6a or {}).get("every_mutant_has_must_catch"))
    m15, m16 = records(outs, "fwd", "mutation"), records(outs, "bwd", "mutation")
    caught_rows, uncaught = [], []
    for suite, mutant, case, group in (a6a or {}).get("must_catch") or []:
        if suite == "T15":
            vs, rs = T15_MUT_VARIANTS, m15
        else:
            vs, rs = (ONLOAD_VARIANTS if mutant == ONLOAD else T16_MUT_VARIANTS), m16
        for v in vs:
            hit = [r for r in rs if r.get("case_name") == case and r.get("group") == group and r.get("mutation") == mutant
                   and r.get("variant") == v and not r.get("noop") and r.get("info") is not True]
            got = len(hit) == 1 and hit[0].get("caught") is True
            caught_rows.append([suite, mutant, case, group, v, got])
            if not got:
                uncaught.append([suite, mutant, case, group, v])
    c["a6_must_catch_caught"] = bool((a6a or {}).get("must_catch")) and not uncaught
    ctl = [r for r in judged(m15 + m16) if r.get("control") is True]
    c["a6_controls_ok"] = bool(ctl) and all(r.get("ok") is True for r in ctl) and \
        _counts_ok(m15, expect, "fwd:mutation") and len(judged([r for r in m16 if not r.get("noop")])) == \
        ((expect.get("parts") or {}).get("bwd:mutation") or {}).get("judged", -1)
    zr = True
    for v in T15_MUT_VARIANTS:
        rs = [r for r in judged(m15) if r.get("control") is True and r.get("variant") == v and r.get("group") == "zero_rows"]
        zr &= sum(int((r.get("zero_rows_exact") or {}).get("rows", 0)) for r in rs) > 0
        zr &= all(_sum3(rs, "zero_rows_exact", t) > 0 for t in ("mu1", "rs1", "xt1"))
    c["a6_zero_rows_counted"] = bool(zr)
    noop = [r for r in m16 if r.get("noop") is True]
    c["a6_noop_identical"] = len(noop) == N_NOOP and all(r.get("bit_identical") is True for r in noop)
    # A7 (T4 (f))
    a15 = judged(g15) + judged(records(outs, "fwd", "limits_ill"))
    a16 = judged(g16)
    bits, bound = True, True
    for r in a15 + a16:
        a7 = r.get("a7")
        if not isinstance(a7, dict):
            continue
        if a7.get("contract") == "off":
            for t in ("xt1", "xt2", "xt1_bwd", "xt2_bwd"):
                if isinstance(a7.get(t), list):
                    bits &= int(a7[t][2]) == 0
        for t in ("rs1", "rs2"):
            if isinstance(a7.get(t), list):
                mx = a7[t][2]
                bound &= isinstance(mx, (int, float)) and not math.isnan(mx) and mx <= 1.0
    pos = True
    for arm in T15_A7_ARMS:
        rs = [r for r in a15 if r.get("tuning") == arm]
        pos &= _sum3(rs, "a7", "xt1", 1) > 0 and _sum3(rs, "a7", "xt2", 1) > 0
    for arm in T16_A7_ARMS:
        rs = [r for r in a16 if r.get("tuning") == arm]
        pos &= _sum3(rs, "a7", "xt1", 1) > 0 and _sum3(rs, "a7", "xt2", 1) > 0
    for arm in T16_XT_BWD_ARMS:
        rs = [r for r in a16 if r.get("tuning") == arm]
        pos &= _sum3(rs, "a7", "xt1_bwd", 1) > 0 and _sum3(rs, "a7", "xt2_bwd", 1) > 0
    missing_a7 = [[r.get("case_name") or r.get("case"), r.get("group"), r.get("tuning")] for r in
                  judged(g15) + judged(g16) + judged(records(outs, "fwd", "limits_ill")) if not isinstance(r.get("a7"), dict)]
    c["a7_bits"] = bool(bits) and not missing_a7
    c["a7_positions"] = bool(pos)
    c["a7_bound"] = bool(bound) and not missing_a7
    # information kept apart
    E = expect.get("parts") or {}
    m16n = [r for r in m16 if r.get("noop") is not True]
    parts_i = {"t15_grid": (g15, "fwd:grid"), "t16_grid": (g16, "bwd:grid"), "limits_ill": (records(outs, "fwd", "limits_ill"),
               "fwd:limits_ill"), "refcheck": (rc, "bwd:refcheck"), "t15_mutation": (m15, "fwd:mutation"),
               "t16_mutation": (m16n, "bwd:mutation")}
    n_info = {k: len(infos(rs)) for k, (rs, _) in parts_i.items()}
    info_mismatch = [[k, r.get("case_name") or r.get("case") or r.get("row"), r.get("group"), r.get("tuning") or r.get("variant"),
                      r.get("mutation"), r.get("info")] for k, (rs, _) in parts_i.items() for r in rs if (r.get("info") is True)
                     != info_rule(k, r)]
    c["info_separate"] = all(n_info[k] == (E.get(key) or {}).get("info", -1) for k, (_, key) in parts_i.items()) and not info_mismatch
    info_r = info_r_report(outs)                    # amendment R's table with S2B-80's split (S2B-77, S2B-82): reported, no criterion
    envs = [(p, o.get("judging_env"), o.get("judging_env_checked")) for k in outs for p, o in outs[k]]
    c["judging_env_empty"] = bool(envs) and all(e == {} and isinstance(chk, list) and chk for _, e, chk in envs)
    for k in ("hashes_start_eq_end", "chunks_equal_expected", "census_ok"):
        c[k] = lit((lane or {}).get(k))
    # reported, no criterion
    table = []
    for suite, rs in (("T15", g15), ("T16", g16)):
        for arm, grp in NEVER_RUN[suite]:
            sel = [r for r in judged(rs) if r.get("tuning") == arm and r.get("group") == grp]
            ws = [r["worst"][0] for r in sel if isinstance(r.get("worst"), list) and isinstance(r["worst"][0], (int, float))]
            table.append({"suite": suite, "arm": arm, "group": grp, "judged": len(sel),
                          "failing": sum(1 for r in sel if r.get("ok") is not True), "worst_ratio": max(ws) if ws else None})
    return {"criteria": c, "n_info": n_info, "never_run_pairs": table, "refcheck_scores_1e4": rc_scores,
            "a6_catch_table": caught_rows, "a6_uncaught": uncaught, "a7_missing": missing_a7,
            "info_mismatch": info_mismatch, "info_r_table": info_r["table"], "info_r_other": info_r["other"],
            "info_r_totals": info_r["totals"],
            "counts": {"t15_grid": [len(judged(g15)), len(infos(g15))], "t16_grid": [len(judged(g16)), len(infos(g16))],
                       "t15_mutation": [len(judged(m15)), len(infos(m15))], "t16_mutation": [len(judged(m16n)), len(infos(m16n))],
                       "refcheck": [len(judged(rc)), len(infos(rc))]},
            "a6": {"equal_bytes": bool(a6_equal), "before_first_metal_chunk": bool(before),
                   "sha256": [hashlib.sha256(open(p, "rb").read()).hexdigest() if p and os.path.exists(p) else None
                              for p in (a6a_path, a6b_path)]},
            "inputs": {k: [p for p, _ in outs[k]] for k in outs}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--expect", required=True)
    ap.add_argument("--a6", required=True)
    ap.add_argument("--a6-b", required=True)
    ap.add_argument("--lane-checks", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    outs = load_outputs(a.in_dir)
    expect = json.load(open(a.expect))
    if isinstance((expect.get("parts") or {}).get("dry"), dict):      # a t2b_rms_cpu.py output holding part dry: its dry part
        expect = expect["parts"]["dry"]
    a6a = json.load(open(a.a6)) if os.path.exists(a.a6) else None
    a6b = json.load(open(a.a6_b)) if os.path.exists(a.a6_b) else None
    lane = json.load(open(a.lane_checks)) if a.lane_checks and os.path.exists(a.lane_checks) else None
    v = verdict(outs, expect, a6a, a6b, a.a6, a.a6_b, lane)
    v["criteria_all_true"] = all(x is True for x in v["criteria"].values())
    v["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True, default=str)
    n = len(v["criteria"])
    print(f"wrote {a.out} records={n}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(2)
