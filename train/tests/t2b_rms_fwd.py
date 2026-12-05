"""Step 2b (RMSNorm; runs/metal-tfm/step2b/d/design_T.md T2.2, T2.4, T4): the T15 forward parts of A4 on RMS_GRID. Needs MPS
(every python process through runs/metal-tfm/gpulock.py). Each part is a driver that copies the pinned part's loop of
tests/t15_metal_fwd.py (part_grid, part_limits_ill, _model_run / part_model, part_mutation, part_determinism, part_compile) with
RMS_GRID, rms_case_index, the block seeds of design_T.md T1.3 and the arms of T2.1, and calls the suite's own functions for
everything else (reference_set, compare, Pool, run_metal, run_metal_infer, nan_keep, path_check, templates_of, bits_equal,
TC.widen_scan, seeds_worst). Nothing of the pinned suite is edited (S2B-12 C3).

Parts (--part, comma list): grid, limits_ill, model, mutation, determinism, compile.
Records carry the pinned record fields + "info" (registered tables INFO_GROUPS / INFO_CELLS and amendment R's INFO_R_CELLS
(registration_2b_add3.md), never an outcome), "rci", "seed",
"a7" (T4), "mu_exact" and, in group zero_rows, "zero_rows_exact" (T2.4 (k)). Every record of a part is an element of its
"records" list (T2.4 (j) item 5).
Seeds (T1.3): --rms-ci0 N is the block's base (no default); a position (slot, gi) draws with the T16 grid's seed rule
block_seed(N, slot, gi); the grid / mutation / A7 draw of (case, group) is slot rci, gi = the group's index in TC.RMS_GROUPS;
limits_ill slots 11-14; model rows slot 15; fixed-draw parts slot 16 (T1.3 (b)).
Output roots (hard rule 5 of the work orders; decisions.md S2B-38): --out DIR is the output directory; t15_common.OUT and the
t16_common fit root are set under it before any part runs, so a run writes nothing into the repository or into step 2.
Exit and error convention (T2.4 (j); decisions.md S2B-24 P3-1): main() writes its output and returns 0 whatever the verdicts;
an exception that escapes main() prints its traceback and exits 2; a part's exception is caught into {"ok": False, "error",
"tb"} (and printed); every except clause of a copied loop sets the record's top-level "error".
Usage: t2b_rms_fwd.py --rms-ci0 N --out DIR [--part grid,...] [--cases rP_B3,...] [--groups g1,g2] [--tag T]"""

import argparse
import copy
import json
import math
import os
import sys
import time
import traceback

import torch

import t15_common as TC
import t15_api as API
import t15_metal_fwd as FW

sys.path.insert(0, os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402

torch.set_num_threads(4)
R = TC.load_reference()
MPS = FW.MPS

# ---------------------------------------------------------------- the block (design_T.md T1.3)
SEED_CI_OFF = 2000                 # the T16 grid's seed rule (t16_metal_bwd.py part_grid): (SEED_CI_OFF + ci) * SEED_NGI + gi
SEED_NGI = 64
BLOCK_SIZE = 22
SLOT_LIMITS = 11                   # slots 11-14: limits_ill draw k = slot - 11
SLOT_MODEL = 15                    # model rows j = 0..13, generator k: gi = 3 j + k
SLOT_FIXED = 16                    # fixed-draw parts (T1.3 (b))
SLOT_RC_P, SLOT_RC_ODD, SLOT_TAIL = 17, 19, 21
FIXED_GI = {"t15_det": 0, "t15_compile": 4, "t16_opcheck": 8, "t16_det": 12, "t16_block_compile": 17, "t16_model_compile": 22,
            "t16_fit_compile": 25,
            # 2b-I r3b (a gap of the design, listed in handoff_r3b.md): the CPU parts' draws, one sequential generator each, at
            # positions of slot 16 that T1.3 (b) leaves free (inside the block, so inside its census)
            "cpu_a1": 28, "cpu_a2": 29, "cpu_export": 30}
MODEL_GENERATORS = 3               # k = 0 init (torch.manual_seed), 1 rerandomize, 2 inputs (T1.3 slot 15)


def block_seed(ci0, slot, gi):
    """design_T.md T1.3: the draw seed of position gi of slot `slot` of the block based at ci0."""
    if ci0 is None or not (0 <= slot < BLOCK_SIZE and 0 <= gi < SEED_NGI):
        raise ValueError(f"block position out of range: ci0 {ci0}, slot {slot}, gi {gi}")
    return (SEED_CI_OFF + int(ci0) + slot) * SEED_NGI + gi


def model_seeds(ci0, j):
    """The three generator seeds of model row j (slot 15, gi = 3 j + k)."""
    return [block_seed(ci0, SLOT_MODEL, MODEL_GENERATORS * j + k) for k in range(MODEL_GENERATORS)]


def case_name(g, B, kv):
    return f"{g['name']}_B{B}" + ("kv" if kv else "")


def rms_case(name):
    """(g, B, C, K, kv) of an RMS_GRID case name of design_T.md T1.2 (e.g. rB_B17kv)."""
    for g, B, C, K, kv in TC.rms_cases():
        if case_name(g, B, kv) == name:
            return g, B, C, K, kv
    raise KeyError(name)


def is_info(group=None, cell=None):
    """design_T.md T1.6 mechanism (1): a registered table, never an outcome."""
    return (group in TC.INFO_GROUPS) or (cell in TC.INFO_CELLS)


# Amendment R (decisions.md S2B-77; registration_2b_add3.md): on the two d 4096 cells a record of a group outside
# TC.ILL_CONDITIONED (the groups where the Metal-order baseline blocked_seq counts, t15_common.py baseline_counts) is information
# in the parts that judge it by the base groups' bound: the T15 and T16 grids and both mutation parts (open item P-5).
INFO_R_CELLS = ("rd4096", "rd4096b")


def is_info_r(group, cell):
    """Amendment R's registered table (S2B-77), never an outcome: cell rd4096 / rd4096b and a group outside ILL_CONDITIONED."""
    return cell in INFO_R_CELLS and not TC.ill_conditioned(group)


def metal_available():
    return FW.mps_ok()


# ---------------------------------------------------------------- A7 (design_T.md T4; design_R.md R4.2)
A7_U = 2.0 ** -23                  # one ulp relative bound of a normal correctly rounded float32 result (R4.2)
A7_V = 2.5 * A7_U                  # Table 8.2 division (R4.2)
A7_U64 = 2.0 ** -53
A7_X_MIN = 2.0 ** -63              # domain: every x_c is 0 or |x_c| >= 2^-63
A7_S_MAX_LOG2 = 127                # domain: S <= 2^127 / (1 + u)^d
A7_MS_MIN = 2.0 ** -125            # domain: S = 0 or S / d >= 2^-125
F32_TINY = torch.finfo(torch.float32).tiny


def a7_bound(d):
    """B(d) of design_R.md R4.2 (closed form; the values of its table)."""
    rho = math.expm1((d + 1) * math.log1p(A7_U) + math.log1p(A7_V))
    tau = math.expm1((d + 4) * math.log1p(A7_U64))
    up = (1 + A7_U) * (1 - rho) ** -0.5 / (1 - tau) - 1
    lo = 1 - (1 - A7_U) * (1 + rho) ** -0.5 / (1 + tau)
    return max(up, lo)


def _normal_or_zero(t):
    return torch.isfinite(t) & ((t == 0) | (t.abs() >= F32_TINY))


def a7_bits(x, rs, w, b, xt):
    """T4 (c), (d): [n_positions, n_counted, n_mismatch] of xt against fl(fl(x rs) w) (+ b), float32 on the CPU one operation per
    step, compared by int32 view at the positions where every operand and intermediate is finite and not subnormal."""
    xt = xt.detach().cpu().contiguous()
    n = int(xt.numel())
    x = x.detach().cpu().float()
    if x.shape != xt.shape or rs is None or rs.numel() != x.shape[0]:
        return [n, n, n]                  # a mis-shaped tensor counts as compared and mismatching everywhere (fails a7_bits)
    rs = rs.detach().cpu().float().reshape(-1, 1)
    w = w.detach().cpu().float().reshape(1, -1)
    p1 = x * rs
    p2 = p1 * w
    mask = _normal_or_zero(x) & _normal_or_zero(rs).expand_as(x) & _normal_or_zero(w).expand_as(x) & _normal_or_zero(p1) \
        & _normal_or_zero(p2)
    want = p2
    if b is not None:
        b = b.detach().cpu().float().reshape(1, -1)
        want = p2 + b
        mask &= _normal_or_zero(b).expand_as(x) & _normal_or_zero(want)
    bad = (want.contiguous().view(torch.int32) != xt.view(torch.int32)) & mask
    return [n, int(mask.sum()), int(bad.sum())]


def a7_rs(x, rs, eps):
    """T4 (e): [rows, rows_in_domain, max |rs / r64 - 1| / B(d)] with r64 from Metal's own float32 input x in float64."""
    x = x.detach().cpu().float()
    rows = int(x.shape[0]) if x.dim() == 2 else 0
    if rs is None or x.dim() != 2 or rs.numel() != rows:
        return [rows, rows, float("inf")]
    d = int(x.shape[1])
    x64 = x.double()
    S = (x64 * x64).sum(1)
    eps32 = float(torch.tensor(eps, dtype=torch.float64).float())
    fin = torch.isfinite(x64).all(1)
    dom = fin & ((x64 == 0) | (x64.abs() >= A7_X_MIN)).all(1)
    dom &= S <= math.ldexp(1.0, A7_S_MAX_LOG2) / (1 + A7_U) ** d
    dom &= (S == 0) | (S / d >= A7_MS_MIN)
    r64 = (S / d + eps32) ** -0.5
    rs64 = rs.detach().cpu().float().double().reshape(-1)
    ratio = ((rs64 / r64 - 1).abs() / a7_bound(d))[dom]
    if ratio.numel() and not bool(torch.isfinite(ratio).all()):
        mx = float("inf")
    else:
        mx = float(ratio.max()) if ratio.numel() else 0.0
    return [rows, int(dom.sum()), mx]


def _present(t):
    return torch.is_tensor(t) and t.numel() > 0


def a7_forward(x, p, saved, eps, contract):
    """T4 (f) "a7" of one record from the training op's saved tensors: xt1 / xt2 present only where the arm saves x~
    (save.ln_out = save), rs1 / rs2 on every arm."""
    out = {"contract": contract}
    xmid = saved.get("xmid")
    for xt_nm, rs_nm, xin, w_nm, b_nm in (("xt1", "rs1", x, "ln1_w", "ln1_b"), ("xt2", "rs2", xmid, "ln2_w", "ln2_b")):
        rs = saved.get(rs_nm)
        if _present(saved.get(xt_nm)) and torch.is_tensor(xin):
            out[xt_nm] = a7_bits(xin.float(), rs, p[w_nm], p.get(b_nm), saved[xt_nm])
        if _present(rs) and torch.is_tensor(xin):
            out[rs_nm] = a7_rs(xin.float(), rs, eps)
    return out


def a7_backward(x, p, saved, cap):
    """T4 (a): the backward's recomputed x~1 / x~2 (G3 / G1 outputs captured by the run_g1 / run_g3 wrappers) against
    fl(fl(x rs) w) (+ b) with the same run's saved rs1 / rs2 and saved xmid."""
    out = {}
    for xt_nm, key, rs_nm, xin, w_nm, b_nm in (("xt1_bwd", "xt1", "rs1", x, "ln1_w", "ln1_b"),
                                               ("xt2_bwd", "xt2", "rs2", saved.get("xmid"), "ln2_w", "ln2_b")):
        t = cap.get(key)
        if _present(t) and torch.is_tensor(xin):
            out[xt_nm] = a7_bits(xin.float(), saved.get(rs_nm), p[w_nm], p.get(b_nm), t)
    return out


def _p32cpu(p):
    return {k: (v.detach().float().cpu() if v is not None else None) for k, v in p.items()}


def pop_counts(rec, metrics):
    """T2.4 (k): right after the training op's compare, before anything reads metrics."""
    rec["mu_exact"] = metrics.pop("_mu_exact")
    if "_zero_rows_exact" in metrics:
        rec["zero_rows_exact"] = metrics.pop("_zero_rows_exact")


def _err(rec, e, prefix=""):
    rec.update(ok=False, error=prefix + repr(e)[:400], tb=traceback.format_exc()[-1200:])


# ---------------------------------------------------------------- grid (A4; twin of t15f part_grid pin :1363-1518)
T15_ARMS = ("default", "tg", "f1reg", "tiled", "split", "min", "alt")          # design_T.md T2.1 (the charter's seven)
NAN_FILL_ARMS = (("default", {}), ("tiled", {"path": "tiled"}))                 # the grid's nan_fill twins (pin :1490)
NAN_FILL_GROUPS = ("gauss/w1", "wiz/w3")
T15_ACC_GROUPS = tuple(g for g in TC.RMS_GROUPS if g not in ("gauss/w1+dyc", "tiny_rows") and g not in TC.INFO_GROUPS)


def t15_groups(g):
    """The T15 grid groups of a case: every RMS_GROUPS entry but gauss/w1+dyc (T16 only); tiny_rows on eps 2^-126 cells only."""
    return [gr for gr in TC.RMS_GROUPS if gr != "gauss/w1+dyc" and (gr != "tiny_rows" or g["eps"] == TC.RMS_E126)]


def t15_arms(g, C, K):
    named = dict(TC.tunings(g, C, K))
    return [(a, dict(named[a])) for a in T15_ARMS]


def grid_plan(cases_sel=None, groups_sel=None):
    """[(case name, g, B, C, K, kv, rci, [(gi, group, info)], [(arm, ov)])] of the T15 grid (dry enumeration and the part)."""
    out = []
    for g, B, C, K, kv in TC.rms_cases():
        cn = case_name(g, B, kv)
        if cases_sel and cn not in cases_sel:
            continue
        rci = TC.rms_case_index(g, B, C, K, kv)
        groups = [(TC.RMS_GROUPS.index(gr), gr, is_info(gr) or is_info_r(gr, g["name"])) for gr in t15_groups(g)
                  if not groups_sel or gr in groups_sel]
        out.append((cn, g, B, C, K, kv, rci, groups, t15_arms(g, C, K)))
    return out


def part_grid(ci0, cases_sel=None, groups_sel=None):
    M = API.metal()
    API.need(M, "BlockShape", "RunShape", "Tuning", "check", "block_forward")
    recs, ok, templates, same_pairs = [], True, set(), []
    for cn, g, B, C, K, kv, rci, groups, arms in grid_plan(cases_sel, groups_sel):
        eps = g["eps"]
        for gi, gname, info in groups:
            seed = block_seed(ci0, rci, gi)
            x, p, inf_ = TC.draw_input(g, B, C, K, gname, seed)
            refs = {}

            def refs_for(ov, x=x, p=p, gname=gname, seed=seed, refs=refs):
                L = TC.arm_lanes(g, B, C, K, kv, ov)[0]
                if L not in refs:
                    Rf_, base_ = FW.reference_set(g, B, C, K, kv, x, p, gname, lanes=L)
                    refs[L] = (Rf_, base_, FW.Pool(g, B, C, K, kv, gname, seed, lanes=L))
                return refs[L]
            Rf, base, pool = refs_for({})
            keep = FW.nan_keep(inf_, B, C, K, kv)
            ys = {}
            for tname, ov in arms:
                rec = {"case": g["name"], "case_name": cn, "rci": rci, "seed": seed, "B": B, "C": C, "K": K, "kv_only": kv,
                       "group": gname, "tuning": tname, "info": info}
                try:
                    Rf, base, pool = refs_for(ov)
                    rec["blocked_lanes"] = Rf["_lanes"]
                    y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, ov)
                except API.ApiMissing:
                    raise
                except Exception as e:  # noqa: BLE001
                    _err(rec, e)
                    recs.append(rec)
                    ok = False
                    continue
                if not cok:
                    rec.update(ok=False, error=f"check refused: {reason}")
                    recs.append(rec)
                    ok = False
                    continue
                y = y.detach().cpu()
                saved = {k_: (v_.detach().cpu() if torch.is_tensor(v_) else v_) for k_, v_ in saved.items()}
                FW.free_mps()
                try:
                    fails, metrics = FW.compare(y, saved, Rf, base, kv, keep, extra=pool.runner(M, ov))
                    pop_counts(rec, metrics)
                    y_inf = FW.run_metal_infer(M, g, B, C, K, kv, x, p, t).detach().cpu()
                    FW.free_mps()
                    inf_equal = FW.bits_equal(y_inf, y)
                    fi, met_inf = FW.compare(y_inf, {}, Rf, base, kv, keep, extra=pool.runner(M, ov, infer_tuning=t), infer=True)
                    rec["widen_infer"] = TC.widen_scan(met_inf)
                    rec["a7"] = a7_forward(x, _p32cpu(p), saved, eps, "off")
                except API.ApiMissing:
                    raise
                except Exception as e:  # noqa: BLE001
                    _err(rec, e, "compare: ")
                    recs.append(rec)
                    ok = False
                    continue
                rec["infer_bit_equal_train"] = inf_equal
                if not inf_equal:
                    fails.append("infer y != train y")
                fails += [f"infer:{f}" for f in fi]
                pbad, pnotes = FW.path_check(M, g, B, C, K, tname, t, path)
                rec["compared"] = sorted(k for k, v in metrics.items() if isinstance(v, dict))
                rec["pooled"] = sorted(k for k, v in metrics.items() if isinstance(v, dict) and "n_pooled" in v)
                rec["not_compared"] = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
                tpl = FW.templates_of(M, g, B, C, K, t)
                templates |= tpl
                rec["widen"] = TC.widen_scan(metrics)
                rec.update(path=path, fails=fails, path_bad=pbad, path_notes=pnotes, templates=sorted(tpl),
                           metrics={k: v for k, v in metrics.items() if not isinstance(v, dict) or not v.get("ok")},
                           worst_einf_ratio=max([TC.ratio_of(v) for v in metrics.values()
                                                 if isinstance(v, dict) and "einf" in v] or [0]),
                           worst=FW.seeds_worst(metrics))
                if TC.ill_conditioned(gname):
                    rec["local"] = sorted(k for k, v in metrics.items() if isinstance(v, dict) and v.get("local"))
                    rec["e2e_worst_einf_ratio_report"] = max([v["e2e"]["einf_ratio"] for v in metrics.values()
                                                              if isinstance(v, dict) and "e2e" in v] or [0])
                    rec["e2e_worst_judged"] = FW.e2e_worst_judged(metrics)
                if keep is not None:
                    xr = ~keep[1]
                    rec["nan_sample_pattern_equal"] = bool(torch.equal(torch.isnan(y.detach().cpu()[xr]), torch.isnan(Rf["y"][xr])))
                rec["ok"] = not fails and not pbad
                ok &= rec["ok"] or info
                ys[tname] = y.detach().cpu()
                recs.append(rec)
                del y, saved, y_inf
                FW.free_mps()
            if ys:
                keys = sorted(ys)
                same_pairs.append({"case_name": cn, "group": gname,
                                   "pairs": [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:] if torch.equal(ys[a], ys[b])]})
            if inf_.get("nan_sample") is None and gname in NAN_FILL_GROUPS:
                for tname, ov in NAN_FILL_ARMS:
                    rec = {"case": g["name"], "case_name": cn, "rci": rci, "seed": seed, "B": B, "K": K, "kv_only": kv,
                           "group": gname, "tuning": tname + "+nan_fill", "info": info}
                    nf_ov = dict(ov, **{"debug.nan_fill": True})
                    try:
                        Rf, base, pool = refs_for(ov)
                        y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, nf_ov)
                        if not cok:
                            raise RuntimeError(f"check refused: {reason}")
                        y = y.detach().cpu()
                        saved = {k_: (v_.detach().cpu() if torch.is_tensor(v_) else v_) for k_, v_ in saved.items()}
                    except API.ApiMissing:
                        raise
                    except Exception as e:  # noqa: BLE001
                        _err(rec, e)
                        recs.append(rec)
                        ok = False
                        continue
                    unwritten = {}
                    for nm, tt in dict(saved, y=y).items():
                        if torch.is_tensor(tt) and tt.numel():
                            nn_ = int((~torch.isfinite(tt.detach().cpu())).sum())
                            if nn_:
                                unwritten[nm] = nn_
                    try:
                        fails, met_nf = FW.compare(y, saved, Rf, base, kv, extra=pool.runner(M, nf_ov))
                        pop_counts(rec, met_nf)
                        rec["widen"] = TC.widen_scan(met_nf)
                        rec["worst"] = FW.seeds_worst(met_nf)
                        rec["a7"] = a7_forward(x, _p32cpu(p), saved, eps, "off")
                    except Exception as e:  # noqa: BLE001  the pin keeps fails = ["compare: ..."] (:1513-1514); + "error" (T2.4 (j))
                        fails = ["compare: " + repr(e)[:300]]
                        rec.update(error="compare: " + repr(e)[:300], tb=traceback.format_exc()[-1200:])
                    rec.update(path=path, unwritten=unwritten, fails=fails, ok=not unwritten and not fails)
                    ok &= rec["ok"]
                    recs.append(rec)
                    del y, saved
                    FW.free_mps()
            del Rf, base, pool, refs
            FW.free_mps()
    return {"ok": bool(ok), "records": recs, "n": len(recs), "templates": sorted(templates),
            "bitwise_equal_tuning_pairs": same_pairs}


# ---------------------------------------------------------------- limits_ill (twin of t15f part_limits_ill pin :360-401)
LIMITS_GROUPS = ("offset_1e2", "offset_1e4", "outlier", "scores_1e4")
LIMITS_DRAWS = 4
LIMITS_ARMS = (("default", {}), ("tiled", {"path": "tiled"}))
LIMITS_GI_STRIDE = 16              # T1.3: gi = 16 c + RMS_GROUPS index


def limits_cells():
    """c = 0 rd4096, 1 rd4096b, 2 the information cell lim_Hdh16384 (T1.6: rmsnorm, bias off, eps 1e-5, the relu base block of
    the pinned LIMIT_ILL_CONFIGS with H 16, dh 1024; B 2 C 3 K 1) -> [(c, g, B, C, K)]."""
    G = TC.RMS_GRID_BY_NAME
    base = FW.LIMIT_ILL_CONFIGS["lim_Hdh16384"][0]
    lim = TC._rc("lim_Hdh16384", base["d"], base["H"], base["dh"], base["h"], "relu", True, True, 1e-5, False, [(3, 1)], [2])
    out = []
    for c, g in enumerate((G["rd4096"], G["rd4096b"], lim)):
        (C, K), = g["CK"]
        B, = g["Bs"]
        out.append((c, g, B, C, K))
    return out


def limits_plan(cases_sel=None, groups_sel=None):
    out = []
    for c, g, B, C, K in limits_cells():
        if cases_sel and g["name"] not in cases_sel:
            continue
        for grp in LIMITS_GROUPS:
            if groups_sel and grp not in groups_sel:
                continue
            for k in range(LIMITS_DRAWS):
                out.append((c, g, B, C, K, grp, k, SLOT_LIMITS + k, LIMITS_GI_STRIDE * c + TC.RMS_GROUPS.index(grp),
                            is_info(grp, g["name"])))
    return out


def part_limits_ill(ci0, cases_sel=None, groups_sel=None):
    M = API.metal()
    rows, ok = [], True
    for c, g, B, C, K, grp, k, slot, gi, info in limits_plan(cases_sel, groups_sel):
        seed = block_seed(ci0, slot, gi)
        x, p, inf_ = TC.draw_input(g, B, C, K, grp, seed)
        Rf, base = FW.reference_set(g, B, C, K, False, x, p, grp)
        pool = FW.Pool(g, B, C, K, False, grp, seed)
        for tname, ov in LIMITS_ARMS:
            rec = {"case": g["name"], "group": grp, "draw": k, "slot": slot, "gi": gi, "seed": seed, "tuning": tname, "info": info,
                   "rci": None}
            try:
                y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, False, x, p, ov)
                if not cok:
                    rec.update(ok=False, error=f"check refused: {reason}")
                else:
                    y = y.detach().cpu()
                    saved = {k_: (v_.detach().cpu() if torch.is_tensor(v_) else v_) for k_, v_ in saved.items()}
                    fails, metrics = FW.compare(y, saved, Rf, base, False, extra=pool.runner(M, ov))
                    pop_counts(rec, metrics)
                    ie = FW.bits_equal(FW.run_metal_infer(M, g, B, C, K, False, x, p, t), y)
                    rec.update(path=path, fails=fails, infer_bit_equal_train=ie, ok=not fails and ie,
                               worst_einf_ratio=max([TC.ratio_of(v) for v in metrics.values()
                                                     if isinstance(v, dict) and "einf" in v] or [0]),
                               e2e_worst_einf_ratio_report=max([v["e2e"]["einf_ratio"] for v in metrics.values()
                                                                if isinstance(v, dict) and "e2e" in v] or [0]),
                               e2e_worst_judged=FW.e2e_worst_judged(metrics), worst=FW.seeds_worst(metrics),
                               metrics_failed={k_: v for k_, v in metrics.items() if isinstance(v, dict) and v.get("ok") is False},
                               widen=TC.widen_scan(metrics), a7=a7_forward(x, _p32cpu(p), saved, g["eps"], "off"))
                    del y, saved
            except Exception as e:  # noqa: BLE001
                _err(rec, e)
            FW.free_mps()
            rows.append(rec)
            ok &= bool(rec["ok"]) or info
        print(f"limits_ill {g['name']} {grp} draw {k}: " + " ".join(f"{r['tuning']}={r['ok']}" for r in rows[-2:]), flush=True)
    return {"ok": bool(ok), "records": rows, "n": len(rows), "draws": LIMITS_DRAWS}


# ---------------------------------------------------------------- model (twin of t15f _model_run / part_model pin :1836-1904)
# design_T.md T2.2: rows j = 0..5 of slot 15 in this order; the norm passed to every TfmModel; run 0 uses S_j0 / S_j1 / S_j2 in
# place of the pinned 11 / 12 / 13, pooled run s TC.pool_seed(S_jk, s) in place of the pinned offset (T1.3 "Pooled runs")
MODEL_ROWS = [  # (label, RMS_GRID cell, C, K, B, L, model_cfg kwargs, norm_bias)
    ("rP", "rP", 22, 1, 64, 3, {}, False), ("rB", "rB", 14, 1, 64, 3, {"pooled": False}, False),
    ("rodd1", "rodd1", 9, 3, 7, 2, {}, True), ("rP K0", "rP", 22, 0, 9, 2, {}, False),
    ("rB K0", "rB", 14, 0, 9, 2, {"pooled": False}, False), ("r13", "r13", 2, 3, 5, 2, {}, True)]


def _model_run(cfg, B, C, K, cand, s, seeds, nb):
    sd = [S if s == 0 else TC.pool_seed(S, s) for S in seeds]
    torch.manual_seed(sd[0])
    m64 = nt.TfmModel(cfg, block_backend="torch", norm="rmsnorm", norm_bias=nb).double()
    TC.rerandomize(m64, torch.Generator().manual_seed(sd[1]))
    g = torch.Generator().manual_seed(sd[2])
    xc = torch.randn(B, 4 * C, generator=g, dtype=torch.float64).float().double()
    xk = torch.randn(B, K, 4, generator=g, dtype=torch.float64).float().double() if cand else None
    with torch.no_grad():
        ref = R.model_forward(m64, xc, xk)
        mt_cpu = copy.deepcopy(m64).float()
        o_cpu = mt_cpu(xc.float(), None if xk is None else xk.float())
        mt_mps = copy.deepcopy(m64).float().to(MPS)
        o_mps = mt_mps(xc.float().to(MPS), None if xk is None else xk.float().to(MPS))
        mm = nt.TfmModel(cfg, block_backend="metal", norm="rmsnorm", norm_bias=nb)
        mm.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
        mm.to(MPS)
        o_met = mm(xc.float().to(MPS), None if xk is None else xk.float().to(MPS))
    outs = {}
    for k in ("cand", "ctx"):
        t = getattr(o_met, k)
        outs[k] = (ref[k], None if t is None else t.cpu(), getattr(o_cpu, k), None if getattr(o_mps, k) is None else getattr(o_mps, k).cpu())
    used = FW.info_of(mm).get("used")
    del mm, mt_mps, o_mps, o_met
    FW.free_mps()
    return outs, used, ref["ran_blocks"]


def part_model(ci0):
    G = TC.RMS_GRID_BY_NAME
    rows, ok = [], True
    for j, (label, cell, C, K, B, L, kw, nb) in enumerate(MODEL_ROWS):
        seeds = model_seeds(ci0, j)
        rec = {"case": label, "cell": cell, "C": C, "K": K, "B": B, "L": L, "norm_bias": nb, "row": j, "seeds": seeds,
               "info": False}
        try:
            cfg = TC.model_cfg(G[cell], C, layers=L, **kw)
            cand = kw.get("cand", True)
            outs0, used, ran = _model_run(cfg, B, C, K, cand, 0, seeds, nb)
            rec["info_used"] = used
            good, more = True, None
            for k in ("cand", "ctx"):
                r, t, oc, om = outs0[k]
                if (r is None) != (t is None):
                    rec[k] = "presence differs"
                    good = False
                    continue
                if r is None:
                    continue
                if TC.pooled(r.numel()):
                    if more is None:
                        more = [_model_run(cfg, B, C, K, cand, s, seeds, nb)[0] for s in range(1, TC.POOL_SEEDS)]
                    runs = [outs0[k]] + [m[k] for m in more]
                    rr = TC.rule_pooled([q[1] for q in runs], [q[0] for q in runs],
                                        [[("torch_cpu", q[2]), ("torch_mps", q[3])] for q in runs], tensor=k)
                else:
                    rr = TC.rule(t, r, [("torch_cpu", oc), ("torch_mps", om)], tensor=k)
                rec[k] = rr
                good &= rr["ok"]
            if ran:
                good &= used == "metal"
            rec["ran_blocks"] = ran
            rec["widen"] = TC.widen_scan({k: rec[k] for k in ("cand", "ctx") if isinstance(rec.get(k), dict)})
            rec["ok"] = bool(good)
        except Exception as e:  # noqa: BLE001
            _err(rec, e)
        ok &= bool(rec["ok"])
        rows.append(rec)
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- mutation (A6; twin of t15f part_mutation pin :1776-1832)
MUT_CASES = ("rP_B3", "rPb_B3", "rB_B17kv", "rodd1_B7", "r13_B5", "rsm_B3", "rd4096_B2", "rd4096b_B2")   # design_T.md T2.2
MUT_GROUPS = ("gauss/w1", "const_rows", "scale_1e-3", "offset_1e4", "zero_rows")
MUT_FWD_ALWAYS = ("rms_sub_mean", "rms_d_minus_1", "rms_no_eps", "rms_eps_outside")
MUT_VARIANTS = (("fast", False), ("fast", True), ("tiled", False), ("tiled", True), ("tg", False), ("f1reg", False),
                ("split", False))                       # fast / tiled with nan_fill 0 / 1, the three forms with nan_fill 0


def mutants_of(g):
    """The case's 5 forward mutants (K3.3): the 4 unconditional ones + rms_bias_dropped (bias on) / rms_bias_added (bias off)."""
    return list(MUT_FWD_ALWAYS) + (["rms_bias_dropped"] if g.get("norm_bias") else ["rms_bias_added"])


def variant_ov(pth, nf):
    ov = dict(dict(TC.FORM_TUNINGS).get(pth, {}))
    if pth == "tiled":
        ov["path"] = "tiled"
    if nf:
        ov["debug.nan_fill"] = True
    return ov


def variant_name(pth, nf):
    return f"{pth}/nf{int(nf)}"


def mutation_plan(cases_sel=None, groups_sel=None):
    out = []
    for cn in MUT_CASES:
        if cases_sel and cn not in cases_sel:
            continue
        g, B, C, K, kv = rms_case(cn)
        rci = TC.rms_case_index(g, B, C, K, kv)
        for grp in MUT_GROUPS:
            if groups_sel and grp not in groups_sel:
                continue
            out.append((cn, g, B, C, K, kv, rci, grp, TC.RMS_GROUPS.index(grp), [None] + mutants_of(g)))
    return out


def part_mutation(ci0, cases_sel=None, groups_sel=None):
    """Controls (stop_on_fail False: pooled entries judged; ok iff no fail and every element written under nan_fill) and the
    case's mutants (stop_on_fail True, as pinned; caught = fails or unwritten) on every variant, on the grid's draws."""
    M = API.metal()
    rows, ok = [], True
    for cn, g, B, C, K, kv, rci, grp, gi, muts in mutation_plan(cases_sel, groups_sel):
        seed = block_seed(ci0, rci, gi)
        x, p, inf_ = TC.draw_input(g, B, C, K, grp, seed)
        Rf, base = FW.reference_set(g, B, C, K, kv, x, p, grp)
        pool = FW.Pool(g, B, C, K, kv, grp, seed)
        for pth, nf in MUT_VARIANTS:
            for mu in muts:
                ov = variant_ov(pth, nf)
                if mu is not None:
                    ov["debug.mutation"] = mu
                rec = {"case": g["name"], "case_name": cn, "rci": rci, "seed": seed, "group": grp, "path": pth, "nan_fill": nf,
                       "variant": variant_name(pth, nf), "mutation": mu or "control", "control": mu is None,
                       "info": is_info_r(grp, g["name"])}
                try:
                    y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, ov)
                    if not cok:
                        rec.update(error=f"check refused: {reason}")
                        if mu is None:
                            rec["ok"] = False
                        else:
                            rec["caught"] = False
                    else:
                        y = y.detach().cpu()
                        saved = {k_: (v_.detach().cpu() if torch.is_tensor(v_) else v_) for k_, v_ in saved.items()}
                        fails, met_m = FW.compare(y, saved, Rf, base, kv, extra=pool.runner(M, ov), stop_on_fail=mu is not None)
                        pop_counts(rec, met_m)
                        rec["widen"] = TC.widen_scan(met_m)
                        rec["worst"] = FW.seeds_worst(met_m)
                        unwritten = [k for k, v in dict(saved, y=y).items() if torch.is_tensor(v) and v.numel() and nf and
                                     not bool(torch.isfinite(v.detach().cpu()).all())]
                        rec.update(fails=fails[:12], n_fails=len(fails), unwritten=unwritten)
                        if mu is None:
                            rec["ok"] = not fails and not unwritten
                        else:
                            rec["caught"] = bool(fails or unwritten)
                        del y, saved
                except API.ApiMissing:
                    raise
                except Exception as e:  # noqa: BLE001
                    _err(rec, e)
                    rec["caught"] = False if mu is not None else None
                rows.append(rec)
                if mu is None:
                    ok &= bool(rec.get("ok"))
                FW.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- determinism (twin of t15f part_determinism pin :1742-1764)
DET_ROWS = (("rP", 1024, 22, 1, False), ("rB", 1024, 14, 1, True), ("r13", 5, 2, 3, False), ("rd4096b", 2, 3, 1, False))
DET_ARMS = ("default", "tiled", "tg", "f1reg", "split")


def det_arms():
    form = dict(TC.FORM_TUNINGS)
    return [("default", {}), ("tiled", {"path": "tiled"})] + [(a, dict(form[a])) for a in DET_ARMS[2:]]


def part_determinism(ci0):
    M = API.metal()
    rows, ok = [], True
    busy_a = torch.randn(2048, 2048, device=MPS) if FW.mps_ok() else None      # unseeded busy work, as pinned (pin :1745)
    for i, (cell, B, C, K, kv) in enumerate(DET_ROWS):
        g = TC.RMS_GRID_BY_NAME[cell]
        seed = block_seed(ci0, SLOT_FIXED, FIXED_GI["t15_det"] + i)
        gen = torch.Generator().manual_seed(seed)
        shape = TC.shape_dict(g)
        x = TC.gen_x("gauss", B * (C + K), g["d"], gen)
        p = TC.gen_params(shape, 1.0, gen)
        for tname, ov in det_arms():
            rec = {"case": cell, "B": B, "C": C, "K": K, "kv_only": kv, "tuning": tname, "seed": seed, "row": i, "info": False}
            try:
                outs = []
                for r_ in range(3):
                    if r_ == 2:
                        t0 = time.time()
                        while time.time() - t0 < 0.05:
                            busy_a = (busy_a @ busy_a).clamp_(-1, 1)
                        FW.sync()
                    y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, ov)
                    if not cok:
                        raise RuntimeError(f"check refused: {reason}")
                    outs.append([y.detach().cpu()] + [v.detach().cpu() for k, v in sorted(saved.items()) if torch.is_tensor(v)])
                eq = all(len(o) == len(outs[0]) and all(torch.equal(a, b) for a, b in zip(o, outs[0])) for o in outs[1:])
                rec.update(bitwise_equal_3_runs=eq, ok=eq)
            except Exception as e:  # noqa: BLE001
                _err(rec, e)
            rows.append(rec)
            ok &= bool(rec["ok"])
            FW.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- compile (twin of t15f part_compile pin :1710-1738)
COMPILE_ROWS = ("rP_B3", "rPb_B3", "rodd1_B7", "rB_B17kv")


def part_compile(ci0):
    M = API.metal()
    rows, ok = [], True
    for i, cn in enumerate(COMPILE_ROWS):
        g, B, C, K, kv = rms_case(cn)
        seed = block_seed(ci0, SLOT_FIXED, FIXED_GI["t15_compile"] + i)
        rec = {"case": g["name"], "case_name": cn, "B": B, "kv_only": kv, "seed": seed, "row": i, "info": False}
        try:
            gen = torch.Generator().manual_seed(seed)
            shape = TC.shape_dict(g)
            x = TC.gen_x("gauss", B * (C + K), g["d"], gen).float().to(MPS)
            p = FW.to(TC.gen_params(shape, 1.0, gen), torch.float32, MPS)
            s, r = API.block_shape(M, g), API.run_shape(M, B, C, K)
            t = API.tuning(M, s, r)
            keys = [k for k in R.PARAM_NAMES if p[k] is not None]

            def f(x, *ws):
                pp = dict(zip(keys, ws))
                pp.update({k: None for k in R.PARAM_NAMES if k not in pp})
                return API.block_forward(M, x, pp, s, r, t, kv_only=kv)[0]
            torch._dynamo.reset()
            ye = f(x, *[p[k] for k in keys])
            fc = torch.compile(f, fullgraph=True, dynamic=False)
            yc = fc(x, *[p[k] for k in keys])
            yc2 = fc(x, *[p[k] for k in keys])
            FW.sync()
            eq = torch.equal(ye.cpu(), yc.cpu()) and torch.equal(yc.cpu(), yc2.cpu())
            rec.update(bitwise_equal=eq, ok=eq)
        except Exception as e:  # noqa: BLE001
            _err(rec, e)
        rows.append(rec)
        ok &= bool(rec["ok"])
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- main (T2.4 (j))
PARTS = ("grid", "limits_ill", "model", "mutation", "determinism", "compile")
METAL_PARTS = PARTS


def set_roots(out_dir):
    """Hard rule 5 / S2B-38: the test modules' output roots under the driver's output directory (t15_common.OUT; t16_common's
    fit root; nothing else of the suite writes in these parts)."""
    out_dir = os.path.abspath(out_dir)
    TC.OUT = os.path.join(out_dir, "tc_out")
    gc = sys.modules.get("t16_common")
    if gc is not None:
        gc.FIT_ROOT = os.path.join(out_dir, "fit_root")
    return out_dir


def header(a, driver):
    return {"driver": driver, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "rms_ci0": a.rms_ci0, "args": vars(a),
            "loadavg": os.getloadavg(), "parts": {}, **TC.judging_env()}


def n_records(res):
    return sum(len(r.get("records") or []) for r in res["parts"].values() if isinstance(r, dict))


def write_output(res, out_dir, driver, parts, tag):
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["max_rss_GB_self"] = round(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1e9, 3)
    os.makedirs(out_dir, exist_ok=True)
    pth = os.path.join(out_dir, f"{driver}_{'_'.join(parts) or 'none'}{('_' + tag) if tag else ''}.json")
    with open(pth, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"wrote {pth} records={n_records(res)}", flush=True)
    return pth


def run_parts(res, parts, fns, metal_parts):
    for p_ in parts:
        t1 = time.time()
        try:
            if p_ not in fns:
                raise ValueError(f"unknown part {p_}")
            if p_ in metal_parts and not metal_available():
                raise RuntimeError("no MPS (or SKIP_MPS=1): a Metal part cannot run")
            r = fns[p_]()
        except API.ApiMissing as e:
            r = {"ok": False, "needs_impl": str(e)}
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            r = {"ok": False, "error": repr(e)[:800], "tb": traceback.format_exc()[-2000:]}
        r["seconds"] = round(time.time() - t1, 1)
        res["parts"][p_] = r
        print(f"{p_:12s} ok={r.get('ok')} records={len(r.get('records') or [])} ({r['seconds']} s)", flush=True)


def _sel(s):
    return [x for x in (s or "").split(",") if x] or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rms-ci0", type=int, required=True, help="the block's base (design_T.md T1.3); no default")
    ap.add_argument("--out", required=True, help="output directory (the test modules' roots are set under it)")
    ap.add_argument("--part", default=",".join(PARTS))
    ap.add_argument("--cases", default="", help="grid / mutation: RMS case names (rP_B3, ...); limits_ill: cell names")
    ap.add_argument("--groups", default="", help="grid / mutation / limits_ill: only these groups (draws do not depend on it)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out_dir = set_roots(a.out)
    parts = [p_ for p_ in a.part.split(",") if p_]
    cs, gs = _sel(a.cases), _sel(a.groups)
    N = a.rms_ci0
    res = header(a, "t2b_rms_fwd")
    fns = {"grid": lambda: part_grid(N, cs, gs), "limits_ill": lambda: part_limits_ill(N, cs, gs), "model": lambda: part_model(N),
           "mutation": lambda: part_mutation(N, cs, gs), "determinism": lambda: part_determinism(N),
           "compile": lambda: part_compile(N)}
    run_parts(res, parts, fns, METAL_PARTS)
    write_output(res, out_dir, "t2b_rms_fwd", parts, a.tag)
    return 0


def entry(fn):
    """T2.4 (j) item 2 (fix6/cs/scripts/partC_metal.py :73-80): rc 0 means "output written"; an escaping exception -> 2."""
    try:
        sys.exit(fn())
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(2)


if __name__ == "__main__":
    entry(main)
