"""T15f (step 1b, deviation 46): the two additions to the §7 rule (t15_common: ILL_CONDITIONED baselines, small tensors pooled over
POOL_SEEDS runs) -- the false failures they remove, and proof that the rule still catches near-bound bugs. Needs MPS (run it through
runs/metal-tfm/gpulock.py). Does not change any kernel: the new mutations are applied to a correct float32 implementation (the
blocked reference run on MPS) by patching reference.py's functions in this process only, and the gate mutation to Metal's own u.

Parts (--part, comma list):
  recheck  the step-1 false failures on Metal (default + tiled Tuning), judged by the step-1 rule and by the dev46 rule:
           item 38 (grid B, B 1, kv_only, offset_1e4: rs2, 1 element), verifier 38b (a_K60 and a_E63_K0 / scores_1e4: mu2;
           lim_d4096 / offset_1e4: rs2), with the verifier's own inputs (verify/adv_fwd.py CASES, same generator order);
           + report only: every tensor's e∞ / bound pooled over the 8 runs even when n >= SMALL ("diag_pooled_all").
  teeth    near-bound mutations of the blocked float32 reference on MPS, every case x group, both rule versions:
             ln_var16          LN variance x (1 + 16 * 2^-23) in both LNs (r off by ~8 ulp, systematic)
             ln2_var16         the same in LN2 only (on B B 1 kv_only every tensor after LN2 has < 256 elements: pooled path only)
             cand_self_1head   ONE candidate row (the last of the batch) drops its own key on ONE head (the last)
             qswiglu_reorder   qsilu's D = (t*t)*a instead of (t*a)*t (one float32 product reassociated; <= 1 ulp)
           + control: the unmutated candidate (must pass).
           Requirement as fixed BEFORE the first run: ln_var16, ln2_var16 and cand_self_1head caught by dev46 on every case in
           the well-conditioned groups (gauss, const_rows) and on at least one ill-conditioned case; qswiglu_reorder caught by
           the T15c bit rule (part gate) -- the §7 tolerance is not meant to see a 1-ulp reassociation (§7 "门" is a separate
           rule); its §7 verdict is reported only. Outcome of the first run (2026-11-07 20:0x): met, EXCEPT const_rows, where
           ln_var16 / ln2_var16 are missed on 3 / 4 of 7 cases by BOTH rule versions (the CPU baselines' plain two-pass LN is
           far off on constant rows, r = 1/sqrt(eps); a pre-existing width of the step-1 rule, not caused by deviation 46).
           Machine verdict (exit code), therefore: control never caught (both versions) AND no loss (every row step1 catches,
           dev46 catches) AND every case caught in gauss AND >= 1 ill-conditioned case caught per mutation AND part gate ok;
           the const_rows part of the original requirement is reported in "apriori_const_rows" (not silently dropped).
           cand_self_1head has no effect at all in scores_1e4 (saturated softmax: the own key's weight is exp(-1e3..) = 0
           there; checked: o / lse bit-identical), so it is not expected to be caught in that group.
           Every existing T15e mutation is re-checked by t15_metal_fwd.py --part mutation.
  sweep    ln_var_k for k = 0 (control), 1, 2, 4, ..., 4096: the smallest k caught per case / group, step-1 rule vs dev46 rule
           (how much sensitivity the extra baselines of (a) and the pooling of (b) cost).
  gate     qswiglu_reorder against the T15c bit check on Metal's u / hid (P, B, ragged, odd3, X, large; default Tuning; groups
           gauss, gate_special, scale_1e3): mismatches must be > 0 on every case (the correct function: 0, = T15c).
  stagesweep (step 1b round 2, verify R1 / R7) the smallest k caught per stage-scale mutation (qkv / attn / proj / ff1 / ff2
           output x f32(1 + k 2^-23)), every rule version, P3 / B1 / B17 x gauss / offset_1e4 / outlier / scores_1e4.
Step 1b round 2 (deviation 60): versions step1 / dev46 / d1 (the suite's rule); the candidate is the blocked float32 math with
k_block CAND_KB = 16 on MPS (not a baseline), stage-hooked (cand_forward); TEETH_GROUPS adds offset_1e2 and outlier; teeth rows add
the stage-scale mutations at k = STAGE_K, preload_xmid / preload_y, one-draw variants (_run0 / _pool3) and three COMPOSITION
mutations (consumed != saved: comp_o_nb, comp_xt2_nob, comp_ff2_u) that d1 must catch everywhere, in the ill-conditioned groups
by the consuming stage's own check; verdict: teeth_verdict. recheck adds the verifier's round-2 cases (a_K60 runs 7 / 9 / 18,
a_E63_K0 run 6, ragged B9 scores_1e4, lim_d4096 scores_1e4 / outlier).
Round 3 (deviation 68): versions step1 / dev46 / d1l (= round 2's d1, report) / d1 (d1l + every later-stage tensor also judged end
to end); teeth rows add v_s / qk_s (V-only / QK-only columns of qkv); no loss vs dev46 is part of the verdict for every mutated row.
  kmut     KERNEL-side mutations by in-process template patches (ffn_reg, ffn tg, ff2_reg, mm_rows F4, tiled chain): wrongbuf,
           residual x f32(1 + k 2^-23), consumed x~2 x f32(1 + k 2^-23); verdict kmut_verdict (--forms reg,tg,...).
  verdict  aggregate verdict of a suite run's per-case outputs (--verdict-tag TAG): teeth (all 7 cases), stagesweep (3 cases),
           kmut (all forms); a missing file fails; exit code != 0 when not ok (recheck m2).
  lnkmut   fix round 6, F1 teeth gate (M6-16): LayerNorm kernel mutations by in-process template patches (ln_nochan, ln_nomeancorr,
           ln_noshift, ln_var16; ln_kmut_rows) on the design6 emulation's paired draws (+ the grid's fixed draws for ln_nochan), with
           an unmutated control per draw and arm; verdict lnkmut_verdict against the pre-registered --ln-predictions file (fails
           closed without it) + the CPU patch self-check ln_kmut_selfcheck. Options --ln-rows / --ln-cells / --ln-ci (subsets).
Options: --cases name,... (teeth / sweep case names), --tag T.  Output: ../common/tests/out/t15_rule[_<parts>][_<tag>].json"""

import argparse
import contextlib
import json
import os
import sys
import time
import traceback

import torch

import t15_common as TC
import t15_metal_fwd as FW
import t15_api as API

sys.path.insert(0, os.path.join(TC.ROOT, "python"))
from nnx_tfm import model as TM  # noqa: E402

R = FW.R
MPS = FW.MPS
PT = FW.PT                                  # common/tests/lib/portable.py (the Wizard switch, skip records, scrubbed writes)
# the step-1 verifier's adv_fwd.py (CASES, GROUPS, the draw order), a development record of the Wizard project: read through
# WIZARD_ROOT when part recheck runs, never at import (ts3_block_lint imports this module)
VERIFY_REL = "runs/metal-tfm/step1/verify"
VERIFY_NEEDS = ["$WIZARD_ROOT/" + VERIFY_REL + "/adv_fwd.py"]
VERSIONS = TC.RULE_VERSIONS

TEETH_CASES = [("P", 3, 22, 1, False), ("odd1", 7, 9, 3, False), ("ragged", 9, 37, 5, False), ("gate", 64, 13, 8, False),
               ("B", 17, 14, 1, True), ("odd3", 33, 31, 2, False), ("B", 1, 14, 1, True)]
TEETH_GROUPS = ("gauss", "const_rows", "offset_1e2", "offset_1e4", "outlier", "scores_1e4",   # + offset_1e2 / outlier (verify R7)
                "scale_1e-3")                                     # fix round 4 (D2): + scale_1e-3 (appended: other seeds unchanged)
WELL = ("gauss", "const_rows", "scale_1e-3")
SWEEP_K = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096)
# step 1b round 2 (deviation 60): the candidate is the blocked float32 math with k_block CAND_KB on MPS -- NOT one of the
# baselines (blocked CPU / MPS use 8, blocked_seq 1), so the unmutated control is an independent implementation (verify R7)
CAND_KB = 16
STAGE_MUTS = ("qkv_s", "attn_s", "proj_s", "ff1_s", "ff2_s", "v_s", "qk_s")   # one stage's output x f32(1 + k 2^-23)
# v_s / qk_s (round 3, recheck M1): only the V / only the Q and K columns of qkv, saved AND consumed
STAGE_K = 64                                                        # k of the fixed-k teeth rows (the sweep varies it)
STAGE_SWEEP_K = (4, 16, 64, 256, 1024, 4096, 16384, 65536)
STAGE_SWEEP_CASES = ("P3", "B1", "B17")
STAGE_SWEEP_GROUPS = ("gauss", "offset_1e4", "outlier", "scores_1e4")


# ------------------------------------------------------------------------------------------------ mutations (test-side patches)
def _ln_var(k, which):
    """reference.layer_norm with var * f32(1 + k 2^-23) on the LN calls in `which` (1-based call order in one block_forward:
    1 = LN1, 2 = LN2). Fix round 6 (F1): a var_scale wrapper -- the patched call is reference.layer_norm itself with
    var_scale = f32(1 + k 2^-23) in the caller's form (cand_forward: defaults.REF_LN_FORM), so the mutation is the near-bound
    variance scale of the comparators' own LN formulation (the "plain" form gives the fx5 bits)."""
    orig = R.layer_norm
    fac = float(torch.tensor(1.0 + k * 2.0 ** -23, dtype=torch.float32))
    state = {"i": 0}

    def ln(x, w, b, eps, mutation=None, form="plain", var_scale=None, **kw):
        state["i"] += 1
        if (state["i"] - 1) % 2 + 1 not in which or k == 0:
            return orig(x, w, b, eps, mutation, form, var_scale, **kw)
        if var_scale is not None:
            raise ValueError("_ln_var: the call already carries a var_scale")
        return orig(x, w, b, eps, mutation, form, fac, **kw)
    return "layer_norm", ln


def _cand_self_1head():
    """reference._attention where the last candidate row drops its own key on the last head only (o and lse spliced from the
    reference's own cand_no_self result)."""
    orig = R._attention

    def att(qkv, B, C, K, H, dh, E, impl, kv_only, want_probs, mutation, round_f32, lanes=1):   # lanes: deviation 98
        o, lse, probs = orig(qkv, B, C, K, H, dh, E, impl, kv_only, want_probs, mutation, round_f32, lanes=lanes)
        if K == 0:
            return o, lse, probs
        o2, lse2, _ = orig(qkv, B, C, K, H, dh, E, impl, kv_only, False, "cand_no_self", round_f32, lanes=lanes)
        o = o.clone()
        o[-1, (H - 1) * dh:H * dh] = o2[-1, (H - 1) * dh:H * dh]
        if lse is not None:
            lse = lse.clone()
            lse[-1, H - 1] = lse2[-1, H - 1]
        return o, lse, probs
    return "_attention", att


def qswiglu_reorder_f32(u, h):
    """qswiglu_f32_exact with qsilu's D = f32(f32(t * t) * A) instead of f32(f32(t * A) * t); every other op as qsilu.py."""
    QS = TM.qsilu_module()
    a, c = u[..., :h].double(), u[..., h:].double()
    f = lambda t: t.float().double()  # noqa: E731
    xf = f(a)
    t = torch.where(xf < 0, -xf, xf) + 0.0
    t = torch.where(t > QS.TMAX, torch.full_like(t, QS.TMAX), t)
    D = f(t * t)
    D = f(D * QS.A_F32)
    D = f(D + 2.0)
    Rr = f((-t) / D)
    s = f(torch.where(xf < 0, torch.zeros_like(xf), xf) + Rr)
    return f(s * f(c)).to(u.dtype)


def _gate_reorder():
    orig = R.gate

    def gate(kind, u, h, mode="exact", backend="auto", mutation=None):
        if kind == "qswiglu" and mode == "f32":
            return qswiglu_reorder_f32(u.detach().cpu().double(), h).to(device=u.device, dtype=u.dtype)
        return orig(kind, u, h, mode, backend, mutation)
    return "gate", gate


@contextlib.contextmanager
def patched(spec):
    if spec is None:
        yield
        return
    name, fn = spec
    old = getattr(R, name)
    setattr(R, name, fn)
    try:
        yield
    finally:
        setattr(R, name, old)


MUTS = {"ln_var16": lambda: _ln_var(16, (1, 2)), "ln2_var16": lambda: _ln_var(16, (2,)),
        "cand_self_1head": _cand_self_1head, "qswiglu_reorder": _gate_reorder, "control": lambda: None}


def _f32(v):
    return float(torch.tensor(v, dtype=torch.float32))


def cand_forward(x, p, shape, B, C, K, kv, mut=None, k=0, kb=CAND_KB):
    """The blocked float32 block math (reference.block_forward impl="blocked") on MPS, k_block kb, with ONE stage mutation
    (verify R1 / R6 / R7; written after verify2/rule/vlib.cand_forward):
      v_s / qk_s    the V columns / the Q and K columns of qkv only (saved and consumed; round 3, recheck M1)
      qkv_s / proj_s / ff1_s / ff2_s   that stage's matmul output (proj / ff2: before the residual add) x f32(1 + k 2^-23)
      attn_s        the q columns attention sees x f32(1 + k 2^-23) (saved qkv unchanged; = a softmax scale k ulp off)
      preload_xmid / preload_y   the residual preloaded into the accumulator (acc = x + bp, then the kb-chunks) -- §4.2 says
                    "residual added afterwards"
      comp_o_nb     COMPOSITION: proj consumes o of the neighbouring row (row r reads o[r - 1]; a single row: the neighbouring
                    head's columns); the saved o is correct
      comp_xt2_nob  COMPOSITION: ff1 consumes x~2 without the LN2 bias in the last row; the saved x~2 is correct
      comp_ff2_u    COMPOSITION: ff2 reads the wrong buffer, u's first h columns (the pre-activation), instead of hid; saved
                    hid correct
    -> dict of CPU float32 tensors (y + saved names)."""
    s = R.shape_of(shape)
    H, dh, h, E = s["H"], s["dh"], s["h"], s["E"]
    xx = x.float().to(MPS)
    pp = {kk: (v.to(device=MPS, dtype=torch.float32) if v is not None else None) for kk, v in p.items()}
    fac = _f32(1.0 + k * 2.0 ** -23)
    N = B * (C + K)
    lnf = R._DF.REF_LN_FORM        # fix round 6 (F1 / C3): the comparators' LN form (corrected), read from defaults.py
    xt1, mu1, rs1 = R.layer_norm(xx, pp["ln1_w"], pp["ln1_b"], s["eps"], form=lnf)
    qkv = R._linear(xt1, pp["w_qkv"], pp["b_qkv"], kb)
    if mut == "qkv_s":
        qkv = qkv * fac
    if mut == "v_s":
        qkv = qkv.clone()
        qkv[:, 2 * E:] = qkv[:, 2 * E:] * fac
    if mut == "qk_s":
        qkv = qkv.clone()
        qkv[:, :2 * E] = qkv[:, :2 * E] * fac
    if kv:
        zq = torch.zeros(N, qkv.shape[-1], dtype=torch.bool, device=MPS)
        zq[:B * C, :E] = True
        qkv = torch.where(zq, torch.zeros_like(qkv), qkv)
    qa = qkv
    if mut == "attn_s":
        qa = qkv.clone()
        qa[:, :E] = qa[:, :E] * fac
    o, lse, _ = R._attention(qa, B, C, K, H, dh, E, "blocked", kv, False, None, False,
                             lanes=R.default_attn_lanes(dh))      # fix round 5 part C (deviation 98): the comparator's lanes
    xq = xx[B * C:] if kv else xx

    def preload(a, w, b, res):
        acc = res.clone() if b is None else res + b
        for k0 in range(0, a.shape[-1], kb):
            acc = acc + a[:, k0:k0 + kb] @ w[:, k0:k0 + kb].t()
        return acc
    o_used = o
    if mut == "comp_o_nb":        # the neighbouring row's o; with a single row (B 1 kv_only), the neighbouring head's
        o_used = torch.roll(o, 1, 0) if o.shape[0] > 1 else torch.roll(o, dh, 1)
    if mut == "preload_xmid":
        xmid = preload(o_used, pp["w_proj"], pp["b_proj"], xq)
    else:
        pr = R._linear(o_used, pp["w_proj"], pp["b_proj"], kb)
        if mut == "proj_s":
            pr = pr * fac
        xmid = xq + pr
    xt2, mu2, rs2 = R.layer_norm(xmid, pp["ln2_w"], pp["ln2_b"], s["eps"], form=lnf)
    xt2_used = xt2
    if mut == "comp_xt2_nob" and pp["ln2_b"] is not None:
        xt2_used = xt2.clone()
        xt2_used[-1] = xt2_used[-1] - pp["ln2_b"]
    u = R._linear(xt2_used, pp["w1"], pp["b1"], kb)
    if mut == "ff1_s":
        u = u * fac
    hid = R.gate(s["ffn"], u, h, "f32")
    hid_used = u[:, :h].contiguous() if mut == "comp_ff2_u" else hid
    if mut == "preload_y":
        y = preload(hid_used, pp["w2"], pp["b2"], xmid)
    else:
        f2 = R._linear(hid_used, pp["w2"], pp["b2"], kb)
        if mut == "ff2_s":
            f2 = f2 * fac
        y = xmid + f2
    out = {"y": y, "mu1": mu1, "rs1": rs1, "xt1": xt1, "qkv": qkv, "lse": lse, "o": o, "xmid": xmid, "mu2": mu2, "rs2": rs2,
           "xt2": xt2, "u": u, "hid": hid}
    return {kk: (v.detach().cpu() if v is not None else None) for kk, v in out.items()}


FWD_MUTS = STAGE_MUTS + ("preload_xmid", "preload_y", "comp_o_nb", "comp_xt2_nob", "comp_ff2_u")
COMP_MUTS = {"comp_o_nb": "xmid", "comp_xt2_nob": "u", "comp_ff2_u": "y"}   # composition mutation -> the consuming stage


def cand_run(g, B, C, K, kv, x, p, spec, fwd=None):
    """The candidate (cand_forward, k_block CAND_KB, on MPS) with a patched reference function (spec) and / or a stage mutation
    fwd = (mut, k) or None. -> (y, saved) on the CPU."""
    shape = TC.shape_dict(g)
    mut, k = fwd if fwd else (None, 0)
    with patched(spec):
        out = cand_forward(x, p, shape, B, C, K, kv, mut, k)
    return out["y"], {kk: v for kk, v in out.items() if kk in R.SAVED_NAMES}


def judge_candidate(g, B, C, K, kv, grp, x, p, Rf, base, pool, mkspec, fwd=None, draws=None):
    """Every rule version on the candidate made by mkspec() (a fresh patch per run: _ln_var counts calls) with the stage mutation
    fwd = (mut, k). draws: the runs (0 = the case's own input, 1..7 = pooled draws) that carry the mutation (None = all; the
    one-draw variants of verify R4 / R7)."""
    on = (lambda s_: True) if draws is None else (lambda s_: s_ in draws)  # noqa: E731
    y, saved = cand_run(g, B, C, K, kv, x, p, mkspec() if on(0) else None, fwd if on(0) else None)
    cache = {}

    def extra():
        if "v" not in cache:
            cache["v"] = []
            for si, (xs, ps, info, Rs, bs, keep) in enumerate(pool.inputs(), start=1):
                ys, ss = cand_run(g, B, C, K, kv, xs, ps, mkspec() if on(si) else None, fwd if on(si) else None)
                cache["v"].append((ys, ss, Rs, bs, keep))
        return cache["v"]
    res = {}
    for v in VERSIONS:
        fails, metrics = FW.compare(y, saved, Rf, base, kv, extra=extra, group=grp, version=v)
        worst = max(((TC.ratio_of(m), k) for k, m in metrics.items() if isinstance(m, dict) and "einf" in m),
                    default=(0, None))
        res[v] = {"caught": bool(fails), "fails": fails, "worst_einf_ratio": worst, "widen": TC.widen_scan(metrics),
                  "e2_ratios": {k: round(m["e2"] / m["bound2"], 3) for k, m in metrics.items()
                                if isinstance(m, dict) and "n_pooled" not in m and m.get("n", 0) >= TC.SMALL and "e2" in m}}
    return res


def case_inputs(name, B, C, K, kv, grp, ci):
    g = TC.GRID_BY_NAME[name]
    seed = (5000 + ci) * 64 + TEETH_GROUPS.index(grp)
    x, p, info = TC.draw_input(g, B, C, K, grp, seed)
    Rf, base = FW.reference_set(g, B, C, K, kv, x, p, grp)
    return g, x, p, Rf, base, FW.Pool(g, B, C, K, kv, grp, seed)


def part_teeth(case_sel):
    rows = []
    for ci, (name, B, C, K, kv) in enumerate(TEETH_CASES):
        if case_sel and f"{name}{B}" not in case_sel:
            continue
        for grp in TEETH_GROUPS:
            g, x, p, Rf, base, pool = case_inputs(name, B, C, K, kv, grp, ci)
            for mu in TEETH_ROWS:
                if mu == "qswiglu_reorder" and g["ffn"] != "qswiglu":
                    continue
                rec = {"case": f"{name}{B}", "kv": kv, "group": grp, "mutation": mu}
                mk, fwd, draws = teeth_spec(mu)
                try:
                    rec.update(judge_candidate(g, B, C, K, kv, grp, x, p, Rf, base, pool, mk, fwd, draws))
                except Exception as e:  # noqa: BLE001
                    rec["error"] = repr(e)[:300]
                    rec["tb"] = traceback.format_exc()[-600:]
                rows.append(rec)
                print(f"teeth {name}{B} {grp:11s} {mu:16s} " + " ".join(
                    f"{v}={rec.get(v, {}).get('caught')}" for v in VERSIONS), flush=True)
            FW.free_mps()
    return {"rows": rows}


TEETH_ROWS = ("control", "ln_var16", "ln2_var16", "cand_self_1head", "qswiglu_reorder") + tuple(f"{m}{STAGE_K}" for m in STAGE_MUTS) \
    + ("preload_xmid", "preload_y", f"proj_s{STAGE_K}_run0", f"ff1_s{STAGE_K}_run0", f"proj_s{STAGE_K}_pool3") + tuple(COMP_MUTS)


def teeth_spec(mu):
    """-> (mkspec, fwd, draws) of a teeth row name."""
    if mu in MUTS:
        return MUTS[mu], None, None
    draws = None
    base_ = mu
    if mu.endswith("_run0"):
        draws, base_ = {0}, mu[:-len("_run0")]
    elif mu.endswith("_pool3"):
        draws, base_ = {3}, mu[:-len("_pool3")]
    for m in STAGE_MUTS:
        if base_.startswith(m) and base_[len(m):].isdigit():
            return (lambda: None), (m, int(base_[len(m):])), draws
    if base_ in FWD_MUTS:
        return (lambda: None), (base_, 0), draws
    raise KeyError(mu)


def part_stagesweep(case_sel):
    """Verify R1 / R7: per stage-scale mutation, the smallest k of STAGE_SWEEP_K caught, every rule version (P3, B1, B17 x
    gauss + the large-offset / outlier / scores groups)."""
    rows = []
    for ci, (name, B, C, K, kv) in enumerate(TEETH_CASES):
        if f"{name}{B}" not in STAGE_SWEEP_CASES or (case_sel and f"{name}{B}" not in case_sel):
            continue
        for grp in STAGE_SWEEP_GROUPS:
            g, x, p, Rf, base, pool = case_inputs(name, B, C, K, kv, grp, ci)
            for m in STAGE_MUTS:
                thr, by_k = {v: None for v in VERSIONS}, {}
                for k in STAGE_SWEEP_K:
                    r = judge_candidate(g, B, C, K, kv, grp, x, p, Rf, base, pool, lambda: None, (m, k))
                    by_k[k] = {v: [r[v]["caught"], r[v]["fails"]] for v in VERSIONS}
                    for v in VERSIONS:
                        if thr[v] is None and r[v]["caught"]:
                            thr[v] = k
                    if all(thr[v] is not None for v in VERSIONS):
                        break
                rows.append({"case": f"{name}{B}", "group": grp, "mutation": m, "smallest_k_caught": thr, "by_k": by_k})
                print(f"stagesweep {name}{B} {grp:11s} {m:7s} {thr}", flush=True)
            FW.free_mps()
    return {"rows": rows}


def part_sweep(case_sel):
    rows = []
    for ci, (name, B, C, K, kv) in enumerate(TEETH_CASES):
        if case_sel and f"{name}{B}" not in case_sel:
            continue
        for grp in TEETH_GROUPS:
            g, x, p, Rf, base, pool = case_inputs(name, B, C, K, kv, grp, ci)
            res = {}
            for k in SWEEP_K:
                res[k] = judge_candidate(g, B, C, K, kv, grp, x, p, Rf, base, pool, lambda k=k: _ln_var(k, (1, 2)))
            thr = {v: next((k for k in SWEEP_K if res[k][v]["caught"]), None) for v in VERSIONS}
            rows.append({"case": f"{name}{B}", "group": grp, "smallest_k_caught": thr,
                         "control_k0_caught": {v: res[0][v]["caught"] for v in VERSIONS},
                         "by_k": {k: {v: [res[k][v]["caught"], res[k][v]["fails"]] for v in VERSIONS} for k in SWEEP_K}})
            print(f"sweep {name}{B} {grp:11s} smallest k caught {thr}", flush=True)
            FW.free_mps()
    return {"rows": rows}


# ------------------------------------------------------------------------------------------------ gate (T15c bit rule)
def part_gate():
    M = API.metal()
    rows = []
    sel = ["P", "B", "ragged", "odd3", "X", "large"]
    for ci, (g, B, C, K, kv) in enumerate(TC.cases(sel, 64)):
        gen = torch.Generator().manual_seed(7700 + ci)
        shape = TC.shape_dict(g)
        N = B * (C + K)
        for grp in ("gauss", "gate_special", "scale_1e3"):
            x = TC.gen_x("gauss", N, g["d"], gen)
            p = TC.gen_params(shape, 1.0, gen)
            if grp != "gauss":
                x, p, _ = TC.apply_special(grp, x, p, shape, B, C, K, gen)
            y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, {})
            u, hid = saved["u"].detach().cpu().contiguous(), saved["hid"].detach().cpu().contiguous()
            h = g["h"]
            res = {}
            for nm, f in (("correct", TM.qswiglu_f32_exact), ("qswiglu_reorder", qswiglu_reorder_f32)):
                want = f(u.double(), h).float().contiguous()
                tiny = torch.finfo(torch.float32).tiny
                sub = lambda t: (t != 0) & (t.abs() < tiny)  # noqa: E731
                mask = ~(sub(u[:, :h]) | sub(u[:, h:]) | sub(want) | sub(hid))
                eq = (hid.view(torch.int32) == want.view(torch.int32)) | (torch.isnan(hid) & torch.isnan(want))
                res[nm] = int((~eq & mask).sum())
            rows.append({"case": g["name"], "B": B, "group": grp, "elements": int(hid.numel()), "mismatch_correct": res["correct"],
                         "mismatch_reorder": res["qswiglu_reorder"], "caught": res["qswiglu_reorder"] > 0,
                         "ok": res["correct"] == 0 and res["qswiglu_reorder"] > 0})
            del y, saved
            FW.free_mps()
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


# ------------------------------------------------------------------------------------------------ recheck
def _grid_input(name, ci_in_run, group):
    """Re-draw the grid's input of `group` for case index ci_in_run of a `--configs name` grid run (part_grid's draw order)."""
    cs = TC.cases([name])
    g, B, C, K, kv = cs[ci_in_run]
    gen = torch.Generator().manual_seed(1000 + ci_in_run)
    shape = TC.shape_dict(g)
    N = B * (C + K)
    inputs, ii = {}, 0
    for kind, scale in TC.BASE_GROUPS:
        x = TC.gen_x(kind, N, g["d"], gen)
        p = TC.gen_params(shape, scale, gen)
        inputs[f"{kind}/w{scale:g}"] = (x, p, ii)
        ii += 1
    for sp in TC.specials_for_step1(ci_in_run):
        x = TC.gen_x("gauss", N, g["d"], gen)
        p = TC.gen_params(shape, 1.0, gen)
        x, p, info = TC.apply_special(sp, x, p, shape, B, C, K, gen)
        inputs[sp] = (x, p, ii)
        ii += 1
    x, p, ii = inputs[group]
    return g, B, C, K, kv, x, p, (1000 + ci_in_run) * 64 + ii


def _adv_input(case_name, group, limits=False):
    if PT.wizard_root() is None:
        raise PT.WizardError(f"_adv_input needs {VERIFY_NEEDS[0]} (the step-1 verifier): WIZARD_ROOT not set")
    sys.path.insert(0, PT.need(VERIFY_REL))   # WIZARD_ROOT set and the folder missing: WizardError naming it
    import adv_fwd as A  # the verifier's script (read only: CASES, GROUPS, the draw order)
    cases = list(A.CASES)
    groups = list(A.GROUPS)
    if limits:
        cases = [A.C_("lim_d4096", 4096, 2, 32, 64, "qswiglu", 1, 2, 1)]   # = adv_limits.py case 0
        groups = ["gauss", "offset_1e4"]
    gi = [c["name"] for c in cases].index(case_name)
    g = cases[gi]
    B, C, K, kv = g["B"], g["C"], g["K"], g["kv"]
    N = B * (C + K)
    shape = TC.shape_dict(g)
    gen = torch.Generator().manual_seed(4242 + gi)
    for grp in groups:
        x = TC.gen_x("gauss", N, g["d"], gen)
        p = TC.gen_params(shape, 1.0, gen)
        if grp != "gauss":
            x, p, info = TC.apply_special(grp, x, p, shape, B, C, K, gen)
        if grp == group:
            return g, B, C, K, kv, x, p, (4242 + gi) * 64 + groups.index(grp), dict(g["tun"])
    raise KeyError(group)


LIM = dict(name="lim_d4096", d=4096, H=2, dh=32, h=64, ffn="qswiglu", attn_bias=True, ffn_bias=True, eps=1e-5)


def _seed_input(g, B, C, K, kv, group, seed):
    """An input drawn by TC.draw_input(seed) (the verifier's step-1b round-2 cases, verify2/rule d1_metal_check / ragged_scores)."""
    g = TC.GRID_BY_NAME[g] if isinstance(g, str) else g
    x, p, info = TC.draw_input(g, B, C, K, group, seed)
    return g, B, C, K, kv, x, p, seed, {}


def _adv_run(case_name, group, si):
    """Pooled run si of a verifier case (verify2/rule diag_k60_stage2: run si = TC.draw_input(pool_seed(case seed, si)))."""
    g, B, C, K, kv, x, p, seed, tun = _adv_input(case_name, group)
    s2 = TC.pool_seed(seed, si)
    x, p, info = TC.draw_input(g, B, C, K, group, s2)
    return g, B, C, K, kv, x, p, s2, tun


def part_recheck():
    M = API.metal()
    rows = []
    items = [("item 38: grid B, B 1, kv, offset_1e4", lambda: _grid_input("B", 0, "offset_1e4") + ({},), "offset_1e4"),
             ("38b: a_K60 scores_1e4", lambda: _adv_input("a_K60", "scores_1e4"), "scores_1e4"),
             ("38b: a_E63_K0 scores_1e4", lambda: _adv_input("a_E63_K0", "scores_1e4"), "scores_1e4"),
             ("38b: lim_d4096 offset_1e4", lambda: _adv_input("lim_d4096", "offset_1e4", limits=True), "offset_1e4"),
             ("R8: a_K60 scores_1e4 run 7", lambda: _adv_run("a_K60", "scores_1e4", 7), "scores_1e4"),
             ("R8: a_K60 scores_1e4 run 9", lambda: _adv_run("a_K60", "scores_1e4", 9), "scores_1e4"),
             ("R8: a_K60 scores_1e4 run 18", lambda: _adv_run("a_K60", "scores_1e4", 18), "scores_1e4"),
             ("R8: a_E63_K0 scores_1e4 run 6", lambda: _adv_run("a_E63_K0", "scores_1e4", 6), "scores_1e4"),
             ("R5: ragged B9 scores_1e4 seed 5560030", lambda: _seed_input("ragged", 9, 37, 5, False, "scores_1e4", 5_560_030), "scores_1e4"),
             ("R3: lim_d4096 scores_1e4 seed 5567033", lambda: _seed_input(LIM, 1, 2, 1, False, "scores_1e4", 5_567_033), "scores_1e4"),
             ("R3: lim_d4096 outlier seed 5567023", lambda: _seed_input(LIM, 1, 2, 1, False, "outlier", 5_567_023), "outlier")]
    skipped = []
    for label, mk, grp in items:
        if label.startswith(("38b:", "R8:")) and PT.wizard_root() is None:   # these read the verifier's adv_fwd.py
            rows.append({"item": label, **PT.part_skipped(PT.REASONS["wizard"], VERIFY_NEEDS)})
            skipped.append(label)
            print(f"recheck {label:40s} skipped: {PT.REASONS['wizard']}", flush=True)
            continue
        g, B, C, K, kv, x, p, seed, tun = mk()
        Rf, base = FW.reference_set(g, B, C, K, kv, x, p, grp)
        pool = FW.Pool(g, B, C, K, kv, grp, seed)
        for tname, ov in (("default", dict(tun)), ("tiled", dict(tun, path="tiled"))):
            rec = {"item": label, "tuning": tname, "B": B, "C": C, "K": K, "kv": kv}
            try:
                y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, ov)
                y, saved = y.detach().cpu(), {k: v.detach().cpu() for k, v in saved.items() if torch.is_tensor(v)}
                runs = pool.runner(M, ov)
                cache = {}

                def extra():
                    if "v" not in cache:
                        cache["v"] = runs()
                    return cache["v"]
                for v in VERSIONS:
                    fails, metrics = FW.compare(y, saved, Rf, base, kv, extra=extra, group=grp, version=v)
                    rec[v] = {"pass": not fails, "fails": fails, "widen": TC.widen_scan(metrics),
                              "failed": {k: {"einf/bound": round(TC.ratio_of(m), 3), "n": m["n"]}
                                         for k, m in metrics.items() if isinstance(m, dict) and m.get("ok") is False},
                              "worst": max(((round(TC.ratio_of(m), 3), k) for k, m in metrics.items()
                                            if isinstance(m, dict) and "einf" in m), default=None),
                              "e2e_report": {k: round(m["e2e"]["einf_ratio"], 3) for k, m in metrics.items()
                                             if isinstance(m, dict) and "e2e" in m}}
                # report only: every tensor pooled over the 8 runs (also n >= SMALL), dev46 baselines
                diag = {}
                for nm in FW.NAMES:
                    if Rf.get(nm) is None or saved.get(nm) is None and nm != "y":
                        continue
                    T0 = y if nm == "y" else saved[nm]
                    Ts, Rs, Bss = [T0], [Rf[nm]], [FW._base_list(base, nm, None, grp, "dev46")]
                    for T_s, s_s, R_s, b_s, k_s in extra():
                        Ts.append(T_s if nm == "y" else s_s.get(nm))
                        Rs.append(R_s[nm])
                        Bss.append(FW._base_list(b_s, nm, None, grp, "dev46"))
                    rr = TC.rule_pooled(Ts, Rs, Bss)
                    diag[nm] = round(TC.ratio_of(rr), 3)
                rec["diag_pooled_all_einf_over_bound"] = diag
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)[:300]
                rec["tb"] = traceback.format_exc()[-800:]
            rows.append(rec)
            print(f"recheck {label:40s} {tname:8s} " + " ".join(f"{v}:{rec.get(v, {}).get('pass')}/{rec.get(v, {}).get('fails')}"
                                                              for v in VERSIONS), flush=True)
            FW.free_mps()
    return {"rows": rows, "skippedItems": skipped}


# losses that are explained (deviation 60): (case, group, mutation, lost vs version) -> why; filled only from a measured,
# understood loss
EXPLAINED_LOSSES = {
    ("P3", "offset_1e2", "ln_var16", "step1"):
        "a dev46 loss, not a d1 one: rs1 (69 elements) is first stage, judged end to end exactly as under dev46; step1 caught it "
        "at 1.009 of the bound (single run), dev46 and d1 both give 0.938 (rs1 pooled over the 8 runs, deviation 46 (b): the bound "
        "is the largest baseline error of 8 draws). Measured 2026-11-08 02:41 (common/tests/out/t15_rule_teeth_r2_P3.json); offset_1e2 "
        "is a teeth group only since round 2.",
}


def _one_draw(mu):
    return mu.endswith(("_run0", "_pool3"))


def _stage_row(mu):
    base_ = mu[:-len("_run0")] if mu.endswith("_run0") else (mu[:-len("_pool3")] if mu.endswith("_pool3") else mu)
    return any(base_.startswith(m) and base_[len(m):].isdigit() for m in STAGE_MUTS)


def teeth_verdict(rows):
    """Machine verdict of part teeth (rule d1; round 3 = deviation 68):
    - the unmutated control (k_block 16, not a baseline) is never caught by any version;
    - every mutated row (orig near-bound, stage-scale incl. v_s / qk_s, one-draw, preload; not qswiglu_reorder, which is the
      T15c bit rule's): NO LOSS vs dev46 -- every row dev46 catches, d1 catches -- unless listed in EXPLAINED_LOSSES (recheck M1:
      this now covers the stage-scale and one-draw rows, which round 2 only reported);
    - the orig near-bound mutations (ln_var16, ln2_var16, cand_self_1head): no loss vs step1 either (or explained); caught by d1
      on every gauss case; >= 1 ill-conditioned case each;
    - d1 never misses a row d1l (the round-2 rule, a subset of d1's checks) catches (a sanity check of the implementation);
    - composition mutations (consumed != saved): caught by d1 on EVERY row, and in the ill-conditioned groups by the consuming
      stage's own LOCAL check (COMP_MUTS; an "e2e:" fail does not count for that);
    - preload_xmid / preload_y vs step1: reported only (with the k_block 16 candidate step1 catches 0 of 42 rows, so a "no loss
      vs step1" requirement would be vacuous; recheck m3) -- they are in the no-loss-vs-dev46 requirement above.
    Losses vs step1 of the other rows are reported (report_losses_vs_step1)."""
    orig = ("ln_var16", "ln2_var16", "cand_self_1head")
    ctrl = [r for r in rows if r["mutation"] == "control"]
    ok_rows = [r for r in rows if "error" not in r]
    mutated = [r for r in ok_rows if r["mutation"] not in ("control", "qswiglu_reorder")]
    key = lambda r, vs: (r["case"], r["group"], r["mutation"], vs)  # noqa: E731

    def lost(r, vs):
        return r[vs]["caught"] and not r["d1"]["caught"]
    out = {"control_never_caught": all(not r[v]["caught"] for r in ctrl if "error" not in r for v in VERSIONS),
           "loss_vs_dev46": [key(r, "dev46") for r in mutated if lost(r, "dev46") and key(r, "dev46") not in EXPLAINED_LOSSES],
           "orig_loss_vs_step1": [key(r, "step1") for r in ok_rows if r["mutation"] in orig and lost(r, "step1")
                                  and key(r, "step1") not in EXPLAINED_LOSSES],
           "loss_explained": [key(r, vs) + (EXPLAINED_LOSSES[key(r, vs)],) for r in mutated for vs in ("step1", "dev46")
                              if lost(r, vs) and key(r, vs) in EXPLAINED_LOSSES],
           "d1_misses_d1l": [key(r, "d1l") for r in ok_rows if r["d1l"]["caught"] and not r["d1"]["caught"]],
           "preload_loss_vs_step1_report": [(r["case"], r["group"], r["mutation"]) for r in ok_rows
                                            if r["mutation"] in ("preload_xmid", "preload_y") and lost(r, "step1")],
           "gauss_missed": [(r["case"], r["mutation"]) for r in ok_rows if r["group"] == "gauss" and r["mutation"] in orig
                            and not r["d1"]["caught"]],
           "ill_caught_somewhere": {m: any(r["d1"]["caught"] for r in ok_rows if r["mutation"] == m and TC.ill_conditioned(r["group"]))
                                    for m in orig},
           "comp_missed": [(r["case"], r["group"], r["mutation"], r["d1"]["fails"]) for r in ok_rows if r["mutation"] in COMP_MUTS
                           and (not r["d1"]["caught"] or (TC.ill_conditioned(r["group"])
                                                          and not any(f.startswith(COMP_MUTS[r["mutation"]]) for f in r["d1"]["fails"])))],
           "report_losses_vs_step1": [(r["case"], r["group"], r["mutation"]) for r in mutated
                                      if r["mutation"] not in orig and lost(r, "step1")],
           "report_gains_vs_dev46": [(r["case"], r["group"], r["mutation"]) for r in mutated if r["d1"]["caught"]
                                     and not r["dev46"]["caught"]],
           "report_gains_vs_d1l": [(r["case"], r["group"], r["mutation"]) for r in mutated if r["d1"]["caught"]
                                   and not r["d1l"]["caught"]],
           "apriori_const_rows": {m: [r["case"] for r in ok_rows if r["mutation"] == m and r["group"] == "const_rows"
                                      and not r["d1"]["caught"]] for m in orig},
           "errors": [(r["case"], r["group"], r["mutation"]) for r in rows if "error" in r]}
    out["ok"] = bool(out["control_never_caught"] and not out["loss_vs_dev46"] and not out["orig_loss_vs_step1"]
                     and not out["d1_misses_d1l"] and not out["gauss_missed"] and all(out["ill_caught_somewhere"].values())
                     and not out["comp_missed"] and not out["errors"])
    return out


# stagesweep losses vs dev46 that are explained (deviation 68): (case, group, mutation) -> why; filled only from measurements
_FF1_WHY = ("ff1_s scales u (saved and consumed). dev46 catches it at k 4 only through the END-TO-END hid check (gate-amplified "
            "u error); d1 judges hid end to end too, but against the d1 baselines, which include blocked_seq (k_block 1 = Metal's own "
            "accumulation order, verify R2): blocked_seq has the largest e2e hid error of all baselines (B17 outlier e_inf 3.09e-6 vs "
            "1.96e-6 for the largest dev46 baseline; B1 scores_1e4 1.62e-6 vs 1.36e-6, pooled), so the bound is ~1.5x wider: "
            "d1 e2e hid 0.713 / 0.733 of the bound at k 4 vs dev46 1.077 / 1.097; the local u / hid checks see 0.40 / 0.10-0.13 "
            "(the error is u's own scaling, 4 x 2^-23 relative, below 4x the baselines' matmul rounding). Caught by d1 at k 16 "
            "(e2e:u, e2e:hid, u). This is the R2 cost of judging in Metal's order (without blocked_seq the historical false "
            "failures return), one step of the k grid. Measured 2026-11-08 05:2x, step1b/r3/diag_ff1.py -> r3/out/diag_ff1.json.")
EXPLAINED_SWEEP_LOSSES = {("B1", "scores_1e4", "ff1_s"): _FF1_WHY, ("B17", "outlier", "ff1_s"): _FF1_WHY}


def stagesweep_verdict(rows):
    """Part stagesweep (round 3, recheck M1): per (case, group, stage mutation) the smallest k d1 catches must be <= dev46's
    (not caught within STAGE_SWEEP_K = infinity) unless listed in EXPLAINED_SWEEP_LOSSES, and <= d1l's (d1 is a superset)."""
    inf = float("inf")
    th = lambda r, v: inf if r["smallest_k_caught"][v] is None else r["smallest_k_caught"][v]  # noqa: E731
    key = lambda r: (r["case"], r["group"], r["mutation"])  # noqa: E731
    loss = [key(r) + (r["smallest_k_caught"]["dev46"], r["smallest_k_caught"]["d1"]) for r in rows if th(r, "d1") > th(r, "dev46")]
    out = {"loss_vs_dev46": [x for x in loss if x[:3] not in EXPLAINED_SWEEP_LOSSES],
           "loss_explained": [x + (EXPLAINED_SWEEP_LOSSES[x[:3]],) for x in loss if x[:3] in EXPLAINED_SWEEP_LOSSES],
           "d1_later_than_d1l": [key(r) for r in rows if th(r, "d1") > th(r, "d1l")],
           "never_caught_d1": [key(r) for r in rows if r["smallest_k_caught"]["d1"] is None],
           "report_gains_vs_dev46": [key(r) + (r["smallest_k_caught"]["dev46"], r["smallest_k_caught"]["d1"]) for r in rows
                                     if th(r, "d1") < th(r, "dev46")],
           "report_vs_step1_later": [key(r) + (r["smallest_k_caught"]["step1"], r["smallest_k_caught"]["d1"]) for r in rows
                                     if th(r, "d1") > th(r, "step1")]}
    out["ok"] = not out["loss_vs_dev46"] and not out["d1_later_than_d1l"]
    return out


# ------------------------------------------------------------------------------------------------ kmut (round 3, recheck m3)
# KERNEL-side mutations, made in this process only by patching the cached template text (gen._TEMPLATES) of the real kernels;
# plan caches cleared between variants; nothing on disk changes (after recheck/kmut.py). k = f32(1 + k 2^-23) as a literal.
KMUT_KS = (1, 4, 16, 64, 256, 1024, 4096, 16384, 65536)
KMUT_CASES = {"P3": ("P", 3, 22, 1, False), "B17": ("B", 17, 14, 1, True), "odd17": ("odd1", 7, 9, 3, False)}
KMUT_GROUPS = ("gauss", "offset_1e4", "outlier", "scores_1e4")


def kmut_forms():
    """{form: (Tuning overrides, template that must be in the plan, {variant: (template, anchor, new_text(fac_literal))})}.
    Variants: wrongbuf = the fused ff2 residual reads the block input x instead of x_mid; res_s = the residual add uses
    (residual x fac); xt2_s = ff1 consumes x~2 x fac (saved x~2 correct). Saved tensors are what the kernel really wrote."""
    tg = dict(FORM_TUNING("tg"))
    reg_res = "      xk[i * @P@_DT + c] = xm[i * @P@_DT + c];\n"
    reg_xt = ("      nnx_frag_store(xm[i * @P@_DT + c], xt_out, r0i, nrows, NNX_D, c * NNX_MMA, NNX_D, fr, fc, @P@_FSIMD);\n"
              "//@endif\n")
    tg_res = "              y[gi] = xmid[gi] + scr[e];\n"
    tg_xt = "    xt_out[(row0 + r) * NNX_D + c] = xs[r * NNX_DP + c];\n  }\n//@endif\n"
    f4_res = "          acc[i * @P@_CT + j].thread_elements()[e] = rt.thread_elements()[e] + acc[i * @P@_CT + j].thread_elements()[e];\n"
    mm_res = "            y[(row0 + m0 + r) * @P@_NO + n0 + c] = res[(row0 + rp[NNX_RP_ROFF] + m0 + r) * @P@_NO + n0 + c] + scr[e];\n"
    return {
        "reg": ({}, "ffn_reg", {
            "wrongbuf": ("ffn_reg", reg_res, lambda f: "      xk[i * @P@_DT + c] = xr;\n"),
            "res_s": ("ffn_reg", reg_res, lambda f: reg_res + ("      for (uint e = 0; e < 2; ++e) { xk[i * @P@_DT + c].thread_elements()[e] *= %s; }\n" % f)),
            "xt2_s": ("ffn_reg", reg_xt, lambda f: reg_xt + ("      for (uint e = 0; e < 2; ++e) { xm[i * @P@_DT + c].thread_elements()[e] *= %s; }\n" % f))}),
        "tg": (tg, "ffn", {
            "res_s": ("ffn", tg_res, lambda f: "              y[gi] = xmid[gi] * %s + scr[e];\n" % f),
            "xt2_s": ("ffn", tg_xt, lambda f: tg_xt + ("  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                                                       "  for (uint e = tid; e < mrows * NNX_D; e += @P@_NTHR) { const uint r = e / NNX_D, c = e - r * NNX_D; xs[r * NNX_DP + c] *= %s; }\n"
                                                       "  threadgroup_barrier(mem_flags::mem_threadgroup);\n" % f))}),
        "split": (dict(FORM_TUNING("split")), "ff2_reg", {
            "res_s": ("ff2_reg", f4_res, lambda f: f4_res.replace("rt.thread_elements()[e] +", "rt.thread_elements()[e] * %s +" % f))}),
        "split_tgF4": (dict(FORM_TUNING("split_tgF4")), "mm_rows:f4", {
            "res_s": ("mm_rows", mm_res, lambda f: mm_res.replace("+ n0 + c] + scr[e]", "+ n0 + c] * %s + scr[e]" % f))}),
        "tiled": ({"path": "tiled"}, "mm_rows", {
            "res_s": ("mm_rows", mm_res, lambda f: mm_res.replace("+ n0 + c] + scr[e]", "+ n0 + c] * %s + scr[e]" % f))}),
    }


def FORM_TUNING(name):
    return dict(TC.FORM_TUNINGS)[name]


def _f32lit(k):
    return "%.9ef" % _f32(1.0 + k * 2.0 ** -23)


def part_kmut(forms_sel=""):
    from nnx_tfm.metal import gen as G, plan as PL
    M = API.metal()
    forms = kmut_forms()

    def fresh(tpl):
        G._TEMPLATES.pop(tpl, None)
        txt = G.template(tpl)
        PL._PLANS.clear()
        PL._BLOCK_MEMO.clear()
        return txt

    def apply(tpl, old, new):
        txt = fresh(tpl)
        if txt.count(old) != 1:
            raise RuntimeError(f"kmut: {tpl}: patch anchor found {txt.count(old)} times")
        G._TEMPLATES[tpl] = txt.replace(old, new)
        PL._PLANS.clear()
        PL._BLOCK_MEMO.clear()

    def judge(g, B, C, K, kv, grp, x, p, Rf, base, pool, ov, need_tpl):
        y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, ov)
        if not cok:
            return {"error": f"refused {reason}"}
        y, saved = y.detach().cpu(), {k: v.detach().cpu() for k, v in saved.items() if torch.is_tensor(v)}
        tpl = sorted(FW.templates_of(M, g, B, C, K, t))
        if need_tpl not in tpl:
            return {"error": f"template {need_tpl} not used ({tpl})", "templates": tpl}
        runs, cache = pool.runner(M, ov), {}

        def extra():
            if "v" not in cache:
                cache["v"] = runs()
            return cache["v"]
        out = {"templates": tpl, "path": path}
        for v in VERSIONS:
            fails, met_v = FW.compare(y, saved, Rf, base, kv, extra=extra, group=grp, version=v)
            out[v] = {"caught": bool(fails), "fails": fails, "widen": TC.widen_scan(met_v)}     # fix round 5 (E2)
        return out
    rows = []
    for fname, (ov, need_tpl, variants) in forms.items():
        if forms_sel and fname not in forms_sel:
            continue
        for ci, (cn, (name, B, C, K, kv)) in enumerate(KMUT_CASES.items()):
            g = TC.GRID_BY_NAME[name]
            for gi, grp in enumerate(KMUT_GROUPS):
                seed = 8_800_000 + 64 * ci + gi
                x, p, info = TC.draw_input(g, B, C, K, grp, seed)
                Rf, base = FW.reference_set(g, B, C, K, kv, x, p, grp)
                pool = FW.Pool(g, B, C, K, kv, grp, seed)
                for tpl in {v[0] for v in variants.values()}:
                    fresh(tpl)
                ctrl = judge(g, B, C, K, kv, grp, x, p, Rf, base, pool, ov, need_tpl)
                rows.append({"form": fname, "case": cn, "group": grp, "variant": "control", **ctrl})
                for vn, (tpl, old, newf) in variants.items():
                    ks = (0,) if vn == "wrongbuf" else KMUT_KS
                    thr, by_k, err = {v: None for v in VERSIONS}, {}, None
                    for k in ks:
                        try:
                            apply(tpl, old, newf(_f32lit(k)))
                            r = judge(g, B, C, K, kv, grp, x, p, Rf, base, pool, ov, need_tpl)
                        except Exception as e:  # noqa: BLE001
                            r = {"error": repr(e)[:300]}
                        finally:
                            fresh(tpl)
                        if "error" in r:
                            err = r["error"]
                            break
                        by_k[k] = {v: r[v] for v in VERSIONS}
                        for v in VERSIONS:
                            if thr[v] is None and r[v]["caught"]:
                                thr[v] = k
                        if all(thr[v] is not None for v in VERSIONS):
                            break
                    rec = {"form": fname, "case": cn, "group": grp, "variant": vn, "smallest_k_caught": thr,
                           "d1_fails_at_catch": by_k.get(thr["d1"], {}).get("d1", {}).get("fails") if thr["d1"] is not None else None}
                    if err:
                        rec["error"] = err
                    rows.append(rec)
                    print(f"kmut {fname:10s} {cn:5s} {grp:11s} {vn:8s} {thr}", flush=True)
                FW.free_mps()
    return {"rows": rows}


def kmut_verdict(rows):
    """kmut: controls never caught (any version); every variant caught by d1 within KMUT_KS (wrongbuf at once), no later than
    dev46 or step1 (not caught = infinity); no errors (a missing anchor or an unused template is an error)."""
    inf = float("inf")
    th = lambda r, v: inf if r["smallest_k_caught"][v] is None else r["smallest_k_caught"][v]  # noqa: E731
    var = [r for r in rows if r["variant"] != "control" and "error" not in r]
    out = {"control_never_caught": all(not r[v]["caught"] for r in rows if r["variant"] == "control" and "error" not in r
                                       for v in VERSIONS),
           "missed_d1": [(r["form"], r["case"], r["group"], r["variant"]) for r in var if r["smallest_k_caught"]["d1"] is None],
           "later_than": [(r["form"], r["case"], r["group"], r["variant"], vs, r["smallest_k_caught"][vs], r["smallest_k_caught"]["d1"])
                          for r in var for vs in ("step1", "dev46", "d1l") if th(r, "d1") > th(r, vs)],
           "errors": [(r["form"], r["case"], r["group"], r["variant"], r["error"]) for r in rows if "error" in r]}
    out["ok"] = bool(out["control_never_caught"] and not out["missed_d1"] and not out["later_than"] and not out["errors"])
    return out


# ------------------------------------------------------------------------------------------------ LN kmut (fix round 6, F1; M6-16)
# F1's teeth gate: KERNEL-side LayerNorm mutations by in-process template patches (as part kmut: gen._TEMPLATES patched, plan
# caches cleared; nothing on disk changes), each judged by FW.compare in every rule version. Rows (DECISIONS-round6.md F1):
#   ln_nochan      (a) ln_mm / ln_mm_reg without the Chan term: var = sum t^2 / d
#   ln_nomeancorr  (b) ln_mm / ln_mm_reg without 'mu = mu + tsr / float(NNX_D);' (deviation 59)
#   ln_noshift     (c) row_stats with shift = 0 (Welford on raw x; the tiled arm)
#   ln_var16       (d) ln_mm / ln_mm_reg: var x f32(1 + LN_KMUT_VAR_K 2^-23) before the clamp
# Draws: the design6 teeth emulation's draws (paired by design: design6/teeth/scripts/ln_teeth.py CELLS / GROUPS / ci 95000-95007,
# seed (2000 + ci) * 64 + the group's index in LN_KMUT_SEED_GROUPS, pooled runs TC.pool_seed = FW.Pool), plus for ln_nochan the T15
# grid's fixed draws (t15_metal_fwd.part_grid's draw order) of its cells. Arms: LN_KMUT_ARMS (Tuning overrides, the template the
# plan must use). The gate's pre-registered required set is a predictions file (fix6/a3b2/out/ln_kmut_predictions.json, written
# before any MPS run); lnkmut_verdict fails closed without it.
LN_KMUT_CELLS = (("small_d", 3), ("odd2", 5), ("dh3", 6), ("odd1", 7), ("small_d2", 11), ("P", 3), ("d100", 9), ("ragged", 9),
                 ("gate", 64))
LN_KMUT_CI = tuple(range(95000, 95008))
LN_KMUT_SEED_GROUPS = ("gauss/w1", "wiz/w3", "const_rows", "scale_1e3", "scale_1e-3", "offset_1e2", "offset_1e3", "offset_1e4", "outlier")
LN_KMUT_VAR_K = R._DF.LN_KMUT_VAR_K                            # fix round 6 part A6 (M6-54): defaults.py (16, unchanged)
LN_KMUT_MEANCORR_SKIP_D = tuple(R._DF.LN_KMUT_MEANCORR_SKIP_D)  # F1 (b): d where the dropped mean correction is not predicted
#                                                               visible on const_rows; defaults.py ((16, 64), unchanged)
_LN_CLAMP = "    var = (var < 0.0f) ? 0.0f : var;   // not max(): Metal's max drops NaN (probe mathmode); NaN must reach rs\n"


def LN_KMUT_ARMS():
    """{arm: (Tuning overrides, the LN template its plan must use)} (CPU probe fix6/a3b2/out/probe_ln_tpl.json)."""
    return {"default": ({}, "ln_mm"), "f1reg": (FORM_TUNING("f1reg"), "ln_mm_reg"), "tiled": ({"path": "tiled"}, "row_stats")}


def ln_kmut_rows():
    """{row: {"arms": {arm: (template, anchor, replacement)}, "groups", "cells": [(name, B)], "grid_fixed", "emulation"}}."""
    allc = list(LN_KMUT_CELLS)
    var16 = _LN_CLAMP.replace("    var = (var", "    var = var * %s;\n    var = (var" % _f32lit(LN_KMUT_VAR_K), 1)
    mc = "    mu = mu + tsr / float(NNX_D);\n"
    return {
        "ln_nochan": {"arms": {"default": ("ln_mm", "    float var = (simd_sum(q) - tsr * tsr / float(NNX_D)) / float(NNX_D);\n",
                                           "    float var = simd_sum(q) / float(NNX_D);\n"),
                               "f1reg": ("ln_mm_reg", "    float var = (qs - tsr * tsr / float(NNX_D)) / float(NNX_D);\n",
                                         "    float var = qs / float(NNX_D);\n")},
                      "groups": ("offset_1e4",), "cells": [("small_d", 3), ("small_d2", 11)], "grid_fixed": True,
                      "emulation": "mut_no_chan"},
        "ln_nomeancorr": {"arms": {"default": ("ln_mm", mc, ""), "f1reg": ("ln_mm_reg", mc, "")}, "groups": ("const_rows",),
                          "cells": [c for c in allc if TC.GRID_BY_NAME[c[0]]["d"] not in LN_KMUT_MEANCORR_SKIP_D],
                          "grid_fixed": False, "emulation": "mut_no_meancorr"},
        "ln_noshift": {"arms": {"tiled": ("row_stats", "    const float shift = xr[0];\n", "    const float shift = 0.0f;\n")},
                       "groups": ("offset_1e2", "offset_1e3", "offset_1e4"), "cells": allc, "grid_fixed": False,
                       "emulation": "mut_tiled_noshift"},
        "ln_var16": {"arms": {"default": ("ln_mm", _LN_CLAMP, var16), "f1reg": ("ln_mm_reg", _LN_CLAMP, var16)},
                     "groups": ("gauss/w1",), "cells": allc, "grid_fixed": False, "emulation": "mut_var16"},
    }


@contextlib.contextmanager
def ln_tpl_patch(tpl, old, new):
    """Template tpl patched in this process only (old must occur exactly once in the on-disk text, else RuntimeError); plan caches
    cleared on entry and exit; on exit the cached text is dropped, so the next use reloads it from disk."""
    from nnx_tfm.metal import gen as G, plan as PL
    G._TEMPLATES.pop(tpl, None)
    txt = G.template(tpl)
    n = txt.count(old)
    if n != 1:
        G._TEMPLATES.pop(tpl, None)
        raise RuntimeError(f"lnkmut: {tpl}: patch anchor found {n} times")
    G._TEMPLATES[tpl] = txt.replace(old, new)
    PL._PLANS.clear()
    PL._BLOCK_MEMO.clear()
    try:
        yield
    finally:
        G._TEMPLATES.pop(tpl, None)
        PL._PLANS.clear()
        PL._BLOCK_MEMO.clear()


def _grid_fixed_draw(name, B, group):
    """The T15 grid's fixed draw of `group` for grid case (name, B) (t15_metal_fwd.part_grid: generator 1000 + case_index, base
    groups then TC.specials_for(ci)); -> (g, C, K, kv, x, p, info, pool seed (1000 + ci) * 64 + ii)."""
    for g, B_, C, K, kv in TC.cases([name]):
        if B_ != B:
            continue
        ci = TC.case_index(g, B, C, K, kv)
        gen = torch.Generator().manual_seed(1000 + ci)
        shape = TC.shape_dict(g)
        N = B * (C + K)
        ii = 0
        for kind, scale in TC.BASE_GROUPS:
            TC.gen_x(kind, N, g["d"], gen)
            TC.gen_params(shape, scale, gen)
            ii += 1
        for sp in TC.specials_for(ci):
            x = TC.gen_x("gauss", N, g["d"], gen)
            p = TC.gen_params(shape, 1.0, gen)
            x, p, info = TC.apply_special(sp, x, p, shape, B, C, K, gen)
            if sp == group:
                return g, C, K, kv, x, p, info, (1000 + ci) * 64 + ii
            ii += 1
        raise KeyError(f"group {group} is not a special group of grid case {name}{B}")
    raise KeyError(f"no grid case {name}{B}")


def ln_kmut_plan(rows_sel=(), cells_sel=(), ci_sel=()):
    """[(row, cell label, group, src, arm)]: src "ci<ci>" (paired emulation draw) or "grid" (the grid's fixed draw)."""
    out = []
    for rn, r in ln_kmut_rows().items():
        if rows_sel and rn not in rows_sel:
            continue
        for name, B in r["cells"]:
            cl = f"{name}{B}"
            if cells_sel and cl not in cells_sel:
                continue
            for grp in r["groups"]:
                srcs = [f"ci{ci}" for ci in (ci_sel or LN_KMUT_CI)] + (["grid"] if r["grid_fixed"] else [])
                for src in srcs:
                    for arm in r["arms"]:
                        out.append((rn, cl, grp, src, arm))
    return out


def part_lnkmut(rows_sel=(), cells_sel=(), ci_sel=()):
    """F1's LN kmut rows on MPS: per draw (cell, group, src) and arm one unmutated control and every planned mutant, each judged by
    FW.compare in every rule version (the pooled runs with the same Tuning and patch)."""
    M = API.metal()
    spec, arms = ln_kmut_rows(), LN_KMUT_ARMS()
    cells = {f"{n}{B}": (n, B) for n, B in LN_KMUT_CELLS}
    plan = ln_kmut_plan(rows_sel, cells_sel, ci_sel)
    draws = {}
    for rn, cl, grp, src, arm in plan:
        draws.setdefault((cl, grp, src), {}).setdefault(arm, []).append(rn)

    def judge(g, B, C, K, kv, grp, x, p, Rf, base, pool, keep, arm):
        ov, need_tpl = arms[arm]
        y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, ov)
        if not cok:
            return {"error": f"refused {reason}"}
        y, saved = y.detach().cpu(), {k: v.detach().cpu() for k, v in saved.items() if torch.is_tensor(v)}
        tpl = sorted(FW.templates_of(M, g, B, C, K, t))
        if need_tpl not in tpl:
            return {"error": f"template {need_tpl} not used ({tpl})", "templates": tpl}
        runs, cache = pool.runner(M, ov), {}

        def extra():
            if "v" not in cache:
                cache["v"] = runs()
            return cache["v"]
        out = {"templates": tpl, "path": path}
        for v in VERSIONS:
            fails, met_v = FW.compare(y, saved, Rf, base, kv, keep, extra=extra, group=grp, version=v)
            out[v] = {"caught": bool(fails), "fails": fails[:12], "widen": TC.widen_scan(met_v)}
        return out
    rows = []
    for (cl, grp, src), by_arm in draws.items():
        name, B = cells[cl]
        g = TC.GRID_BY_NAME[name]
        if src == "grid":
            g, C, K, kv, x, p, info, pseed = _grid_fixed_draw(name, B, grp)
            seed = None
        else:
            C, K = g["CK"][0]
            kv = False
            seed = (2000 + int(src[2:])) * 64 + LN_KMUT_SEED_GROUPS.index(grp)
            x, p, info = TC.draw_input(g, B, C, K, grp, seed)
            pseed = seed
        Rf, base = FW.reference_set(g, B, C, K, kv, x, p, grp)
        pool = FW.Pool(g, B, C, K, kv, grp, pseed)
        keep = FW.nan_keep(info, B, C, K, kv)
        for arm, rns in by_arm.items():
            key = {"cell": cl, "group": grp, "src": src, "seed": seed, "pool_seed": pseed, "arm": arm}
            try:
                r = judge(g, B, C, K, kv, grp, x, p, Rf, base, pool, keep, arm)
            except Exception as e:  # noqa: BLE001
                r = {"error": repr(e)[:300], "tb": traceback.format_exc()[-600:]}
            rows.append({"row": "control", "variant": "control", **key, **r})
            for rn in rns:
                tpl, old, new = spec[rn]["arms"][arm]
                try:
                    with ln_tpl_patch(tpl, old, new):
                        r = judge(g, B, C, K, kv, grp, x, p, Rf, base, pool, keep, arm)
                except Exception as e:  # noqa: BLE001
                    r = {"error": repr(e)[:300], "tb": traceback.format_exc()[-600:]}
                rows.append({"row": rn, "variant": "mutant", "patched_template": tpl, **key, **r})
                print(f"lnkmut {rn:14s} {cl:10s} {grp:11s} {src:8s} {arm:8s} "
                      + " ".join(f"{v}={r.get(v, {}).get('caught')}" for v in VERSIONS), flush=True)
        FW.free_mps()
    return {"rows": rows, "plan_n": len(plan)}


def lnkmut_verdict(rows, predictions):
    """F1 teeth gate on part_lnkmut rows: controls never caught in any version; no errors; every pre-registered required (row, cell,
    group, src, arm) present and caught by d1; no loss (a mutant row step1 / dev46 / d1l catches is caught by d1). predictions:
    {"required": [[row, cell, group, src, arm], ...]} (the file written before any MPS run); None -> not ok ("predictions_missing")."""
    key = lambda r: (r["row"], r["cell"], r["group"], r["src"], r["arm"])  # noqa: E731
    mut = {key(r): r for r in rows if r.get("variant") == "mutant"}
    out = {"control_never_caught": all(not r[v]["caught"] for r in rows if r.get("variant") == "control" and "error" not in r
                                       for v in VERSIONS),
           "controls_caught": [[r["cell"], r["group"], r["src"], r["arm"], v] for r in rows
                               if r.get("variant") == "control" and "error" not in r for v in VERSIONS if r[v]["caught"]],
           "errors": [[r.get("row"), r["cell"], r["group"], r["src"], r["arm"], r["error"]] for r in rows if "error" in r],
           "loss": [list(k) + [vs] for k, r in mut.items() if "error" not in r for vs in ("step1", "dev46", "d1l")
                    if r[vs]["caught"] and not r["d1"]["caught"]],
           "missing": [], "missed_d1": [], "counts": {}}
    for k, r in mut.items():
        if "error" in r:
            continue
        c = out["counts"].setdefault(f"{k[0]}/{k[4]}/{k[2]}", {"n": 0, **{v: 0 for v in VERSIONS}})
        c["n"] += 1
        for v in VERSIONS:
            c[v] += int(r[v]["caught"])
    if predictions is None:
        out["reason"] = "predictions_missing"
        out["ok"] = False
        return out
    for req in predictions.get("required") or []:
        r = mut.get(tuple(req))
        if r is None:
            out["missing"].append(list(req))
        elif "error" not in r and not r["d1"]["caught"]:
            out["missed_d1"].append(list(req))
    out["n_required"] = len(predictions.get("required") or [])
    out["ok"] = bool(out["n_required"] and out["control_never_caught"] and not out["errors"] and not out["loss"]
                     and not out["missing"] and not out["missed_d1"])
    return out


def ln_kmut_selfcheck(cells_sel=()):
    """CPU-only check of the LN kmut patches (no Metal run, no MPS): per row x arm x cell, (1) the anchor occurs exactly once in
    the on-disk template; (2) the generated source (gen.generate_ex of the arm's Tuning) changes ONLY in the instances of the patched
    template, by exactly the anchor's lines -> the replacement's lines once per instance (a patch in a branch that is not compiled
    changes nothing and fails); (3) after the patch, the template text equals the disk text and the regenerated source equals the
    unpatched one."""
    import difflib
    from nnx_tfm.metal import config as CF, gen as G
    spec, arms = ln_kmut_rows(), LN_KMUT_ARMS()
    tdir = os.path.join(os.path.dirname(G.__file__), "templates")
    res, bad = [], []
    for rn, r in spec.items():
        for arm, (tpl, old, new) in r["arms"].items():
            disk = open(os.path.join(tdir, tpl + ".metal.in")).read()
            for name, B in r["cells"]:
                cl = f"{name}{B}"
                if cells_sel and cl not in cells_sel:
                    continue
                g = TC.GRID_BY_NAME[name]
                C, K = g["CK"][0]
                shape = CF.BlockShape(**TC.shape_dict(g))
                run = CF.RunShape(B=B, C=C, K=K)
                ov = {k: v for k, v in arms[arm][0].items() if not k.startswith("_")}
                t = CF.Tuning.default_for(shape, run, ov)

                def src():
                    ge = G.generate_ex(shape, t, TC.pad8(C + K), c_pad=TC.pad8(C))
                    return ge.source, sum(1 for k in ge.kernels.values() if k.template == tpl)
                G._TEMPLATES.clear()                                   # every template from disk
                s0, nk = src()
                rec = {"row": rn, "arm": arm, "cell": cl, "template": tpl, "anchor_count": disk.count(old), "instances": nk}
                try:
                    with ln_tpl_patch(tpl, old, new):
                        s1, _ = src()
                except Exception as e:  # noqa: BLE001
                    rec["error"] = repr(e)[:200]
                    s1 = s0
                s2, _ = src()                                          # after exit: ln_tpl_patch dropped the patched text
                def ldiff(a, b):
                    rm_, ad_ = [], []
                    for ln in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0):
                        if ln.startswith("---") or ln.startswith("+++") or ln.startswith("@@"):
                            continue
                        (rm_ if ln.startswith("-") else ad_).append(ln[1:])
                    return rm_, ad_
                rm, ad = ldiff(s0, s1)
                w_rm, w_ad = ldiff(old, new)                           # the patch's own line diff, once per instance
                want_rm, want_ad = w_rm * nk, w_ad * nk
                rec.update(removed=len(rm), added=len(ad), diff_exact=sorted(rm) == sorted(want_rm) and sorted(ad) == sorted(want_ad),
                           changed=s0 != s1, restored=(G.template(tpl) == disk and s2 == s0))
                rec["ok"] = bool(rec["anchor_count"] == 1 and nk >= 1 and rec["changed"] and rec["diff_exact"] and rec["restored"]
                                 and "error" not in rec)
                res.append(rec)
                if not rec["ok"]:
                    bad.append(rec)
    G._TEMPLATES.clear()
    return {"ok": not bad and bool(res), "n": len(res), "bad": bad[:10], "rows": res}


def part_verdict(tag):
    """Aggregate verdict over the per-case outputs of one suite run (recheck m2): common/tests/out/t15_rule_teeth_<tag>_<case>.json for
    EVERY TEETH_CASES case, t15_rule_stagesweep_<tag>_<case>.json for every STAGE_SWEEP_CASES case and t15_rule_kmut_<tag>*.json
    (all forms). A missing file fails the verdict."""
    import glob
    res = {"tag": tag, "missing": []}
    teeth, sweep, kmut = [], [], []
    inv = []                         # fix round 6 part A6 (M6-52 (c)): every input output's judging_env header

    def load(f):
        d = json.load(open(f))
        inv.extend(TC.judging_env_invalid(d, os.path.basename(f)))
        return d
    for (name, B, C, K, kv) in TEETH_CASES:
        f = os.path.join(TC.OUT, f"t15_rule_teeth_{tag}_{name}{B}.json")
        if not os.path.exists(f):
            res["missing"].append(os.path.basename(f))
            continue
        teeth += load(f)["parts"]["teeth"]["rows"]
    for c in STAGE_SWEEP_CASES:
        f = os.path.join(TC.OUT, f"t15_rule_stagesweep_{tag}_{c}.json")
        if not os.path.exists(f):
            res["missing"].append(os.path.basename(f))
            continue
        sweep += load(f)["parts"]["stagesweep"]["rows"]
    kf = sorted(glob.glob(os.path.join(TC.OUT, f"t15_rule_kmut_{tag}*.json")))
    for f in kf:
        kmut += load(f)["parts"]["kmut"]["rows"]
    forms_seen = {r["form"] for r in kmut}
    for fm in kmut_forms():
        if fm not in forms_seen:
            res["missing"].append(f"kmut form {fm}")
    res["files"] = {"kmut": [os.path.basename(f) for f in kf]}
    res["teeth"] = teeth_verdict(teeth)
    res["teeth"]["n_rows"] = len(teeth)
    cnt = {}
    for r in teeth:
        if "error" in r:
            continue
        c = cnt.setdefault(r["mutation"], {"rows": 0, **{x: 0 for x in VERSIONS}})
        c["rows"] += 1
        for x in VERSIONS:
            c[x] += bool(r[x]["caught"])
    res["teeth"]["caught_counts"] = cnt
    res["stagesweep"] = stagesweep_verdict(sweep)
    res["stagesweep"]["n_rows"] = len(sweep)
    res["kmut"] = kmut_verdict(kmut)
    res["kmut"]["n_rows"] = len(kmut)
    res["ok"] = bool(not res["missing"] and res["teeth"]["ok"] and res["stagesweep"]["ok"] and res["kmut"]["ok"])
    res["invalid"] = inv             # A6 (M6-52 (c)): an input with a set J / N name or without the header -> INVALID, not ok
    res["validity"] = "INVALID" if inv else "VALID"
    if inv:
        res["ok"] = False
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="recheck,teeth,sweep,gate")
    ap.add_argument("--cases", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--forms", default="", help="part kmut: forms (default all of kmut_forms())")
    ap.add_argument("--verdict-tag", default="", help="part verdict: the suite tag whose per-case outputs are aggregated")
    ap.add_argument("--ln-rows", default="", help="part lnkmut: rows (default all of ln_kmut_rows())")
    ap.add_argument("--ln-cells", default="", help="part lnkmut: cell labels, e.g. small_d3 (default every row's cells)")
    ap.add_argument("--ln-ci", default="", help="part lnkmut: paired draw ci list (default LN_KMUT_CI)")
    ap.add_argument("--ln-predictions", default="", help="part lnkmut: the pre-registered predictions JSON (required set)")
    ap.add_argument("--survey", action="store_true", help="fix round 6 A6 (M6-52 (c)): a survey -- labelled SURVEY, no verdict "
                    "(ok None, exit 4); without it a set judging / numerics environment override makes the run INVALID (exit 5)")
    a = ap.parse_args()
    parts = [q for q in a.part.split(",") if q]
    sel = [c for c in a.cases.split(",") if c]
    hdr = TC.judging_env()           # fix round 6 part A6 (M6-52 (b)): taken at start
    res = {"args": vars(a), **hdr, "parts": {}, "loadavg_start": os.popen("sysctl -n vm.loadavg").read().strip()}
    t0 = time.time()
    for q in parts:
        t1 = time.time()
        r = {"recheck": part_recheck, "teeth": lambda: part_teeth(sel), "sweep": lambda: part_sweep(sel), "gate": part_gate,
             "stagesweep": lambda: part_stagesweep(sel), "kmut": lambda: part_kmut([f for f in a.forms.split(",") if f]),
             "verdict": lambda: part_verdict(a.verdict_tag),
             "lnkmut": lambda: dict(part_lnkmut([x for x in a.ln_rows.split(",") if x], [x for x in a.ln_cells.split(",") if x],
                                                [int(x) for x in a.ln_ci.split(",") if x]),
                                    selfcheck=ln_kmut_selfcheck())}[q]()
        r["seconds"] = round(time.time() - t1, 1)
        res["parts"][q] = r
    res["skippedParts"] = ["parts.recheck." + x for x in (res["parts"].get("recheck") or {}).get("skippedItems", [])]
    ok = True
    if "teeth" in res["parts"]:
        res["parts"]["teeth"]["verdict"] = teeth_verdict(res["parts"]["teeth"]["rows"])
        if not sel:
            ok &= res["parts"]["teeth"]["verdict"]["ok"]
    if "stagesweep" in res["parts"]:
        res["parts"]["stagesweep"]["verdict"] = stagesweep_verdict(res["parts"]["stagesweep"]["rows"])
        if not sel:
            ok &= res["parts"]["stagesweep"]["verdict"]["ok"]
    if "kmut" in res["parts"]:
        res["parts"]["kmut"]["verdict"] = kmut_verdict(res["parts"]["kmut"]["rows"])
        ok &= res["parts"]["kmut"]["verdict"]["ok"]     # every row of a kmut process is complete on its own
    if "verdict" in res["parts"]:
        ok &= res["parts"]["verdict"]["ok"]
    if "lnkmut" in res["parts"]:          # fix round 6, F1 teeth gate (M6-16): fails closed without --ln-predictions
        pred = json.load(open(a.ln_predictions)) if a.ln_predictions else None
        res["parts"]["lnkmut"]["predictions_file"] = a.ln_predictions or None
        res["parts"]["lnkmut"]["verdict"] = lnkmut_verdict(res["parts"]["lnkmut"]["rows"], pred)
        ok &= res["parts"]["lnkmut"]["verdict"]["ok"] and res["parts"]["lnkmut"]["selfcheck"]["ok"]
    if "gate" in res["parts"]:
        ok &= res["parts"]["gate"]["ok"]
    # fix round 6 part A6 (M6-52 (c)), verdict mode: a set J / N name in THIS process or in a verdict input -> INVALID (ok False,
    # exit 5); --survey -> SURVEY, no verdict (ok None, exit 4)
    inv = (TC.judging_env_invalid(hdr, "t15_rule(process)") if hdr["judging_env"] else []) + \
        list((res["parts"].get("verdict") or {}).get("invalid") or [])
    if a.survey:
        res["validity"], res["ok"] = "SURVEY", None
        res["survey_env"] = inv
    elif inv:
        res["validity"], res["invalid"], res["ok"] = "INVALID", inv, False
    else:
        res["validity"], res["ok"] = "VALID", bool(ok)
    res["seconds"] = round(time.time() - t0, 1)
    name = "t15_rule_" + "_".join(parts) + (("_" + a.tag) if a.tag else "")
    PT.write_json(os.path.join(TC.OUT, name + ".json"), res, default=str)   # scrubbed
    print("wrote", name, res["seconds"], "s", "ok=" + str(res["ok"]), "validity=" + res["validity"],
          ("invalid=" + "; ".join(inv)) if (inv and not a.survey) else "")
    if a.survey:
        return 4
    if res["validity"] == "INVALID":
        return 5
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
