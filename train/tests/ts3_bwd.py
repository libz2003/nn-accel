"""Step 3 (runs/metal-tfm/step3/decisions.md S3-1, S3-3 B5 / B6 / B7, S3-24, S3-30 (1), S3-31 to S3-36; design
runs/metal-tfm/step3/d/design_T.md T1.3, T2.1, T2.3, T2.4, T2.5, T2.7, T2.8, T3, T4): the T16 backward driver of the lane (3a-P,
3a-T) and of 3a-I's MPS smoke, with T17's model part, the tuner's RefCheck and the dispatch-level wrapper of B7. Class N (edit
list step3/main/edit_sites_3a_merged.json, site tests/ts3_bwd.py: its field "function" is this file's registered content).
Written by part 3a-I, label r2b. Needs MPS for every part but --dry (every python process through runs/metal-tfm/gpulock.py).
Nothing of the pinned suites is edited, no pinned file gains an option or a parts entry (S2B-12 C3): the judging is the suite's
own (t16_common: reference_set, compare, Pool, draw_case, nan_keep; t16_metal_bwd: metal_candidate, _refs_for, _unwritten,
_relu_conv, make_tuning, tunings_bwd; t2b_rms_bwd: the RMS mutation constants, GCapture, the RefCheck row verdicts, _with_attr,
wrap_inputs; t2b_rms_fwd: block_seed, a7_forward / a7_backward), the record helpers are ts3_common's and ts3_fwd's.

Parts (--part, comma list; design_T.md T2.3 and T2.8):
  grid               the 12 cells, the T16 arms of T2.1 (ts3_common.arms_of over t16_metal_bwd.tunings_bwd: relu auto cells 14
                     arms, lhid 12, the override cells 11; b0 at rd4096; the twins default / tiled / b16 +nan_fill in gauss/w1 and
                     wiz/w3, kind unwritten_only); the dhid arms under the recipe () with the record-level gate check (S3-30 (1))
  limits             t16_metal_bwd part_limits' cases (lim_d4096, lim_h65536, lim_Hdh16384 under both norms, their two groups),
                     arms default, tiled, mm, default@f, and dhid at lim_d4096 under both norms (S3-30 (2)); slot 16
  limits_run_finite  lim_C4096 (layernorm), default / tiled / mm +nan_fill: every gradient finite and written (t16b :583-603)
  mutation           the RMS mutation part: t2b_rms_bwd part_mutation (:258-324) with ONE named change in what it runs (NOOP_PAIR
                     rebound in B2b's own form :228 to (the copy's MUT_CASES entry for rd4096b, MUT_GROUPS[0])) and the named
                     changes of the record form (kind mutation; the five no-op rows kind mutation_noop); its diff registered by
                     3a-I under runs/metal-tfm/step3/t/out/diffs
  mutation_blk       B6's plan as run (B6_PLAN below) under the lane arm of ts3_common.B6_ARM (recipe () in the well-conditioned
                     groups, INTER, the @f arms, in the ill-conditioned ones): the control (kind mutation_control; on an @f arm
                     also the autograd call and functional_vs_autograd_bits_differ, aud4-6) and the five block mutants
  opcheck            ts3_common.OPCHECK (lhid default, bo2 b16): torch.library.opcheck on block_fwd_train, block_fwd_infer,
                     block_bwd (t2b_rms_bwd part_opcheck :331-414's form with the row's arm)
  determinism        ts3_common.DET16 (slot 18 rows 0 to 43): three runs and a nan_fill run bit-equal (t2b_rms_bwd :427-456)
  compile            ts3_common.COMP (slot 18 rows 44 to 53): block forward and backward under torch.compile equal to eager
                     (t2b_rms_bwd block_compile_rows :569-609's form with the row's arm)
  model              T17 on lhid's block (d 64, H 4, dh 16, h 3100, qswiglu), L 2, (B 3, C 5, K 2), layernorm and rmsnorm
                     (bias off): t2b_rms_bwd part_t17's judging (:716-765) with the model's norm; slot 17 gi 32 to 37
  refcheck           the tuner's RefCheck at lhid (layernorm), RunShape(B 512, C 16, K 1), grads=True: rows t_default, t_tiled
                     (check), tail (check_tail_long), and the information rows t_b0, t_blk_drop_one, t_blk_start_each; ONE row
                     per process (--rc-rows NAME; design_T.md T2.3, S3-30 (7)); TUNE_CHECK_SEED / TUNE_CHECK_LONG_SEED set for
                     the call and restored (t2b_rms_bwd._with_attr)
B7 (design_T.md T4): on the B7 scope (ts3_common.b7_expected_sites: grid and limits records on an fp_contract-off arm holding a
blocked site) the forward sites from the saved tensors on the save arms, dhid by debug.dhid (the dhid arms), do from the
functional call's exposed do / dxmid (the @f arms), dx~2 and dx~1 by the dispatch-level wrapper B7DispCapture around the record's
run 0 backward on the @f arms, its route identity checks in b7.route; the fp_contract-fast arms' bits as information.
Seeds, --dry, output roots, refusals and the exit / error convention: as tests/ts3_fwd.py (design_T.md T1.3; work-order rule 5;
step2b design_T.md T2.4 (j)); --rc-rows names the RefCheck rows of this process (default all six).
Usage: ts3_bwd.py --out DIR [--part grid,...] [--cells c1,c2] [--groups g1,g2] [--rc-rows NAME] [--tag T]
                  (--ci0 N | --census-record REC --census-sha SHA --block pilot|lane | --dry)"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
import traceback

import torch

import t15_common as TC
import t15_api as API
import t16_common as GC
import t16_metal_bwd as BW
import t2b_rms_fwd as F2
import t2b_rms_bwd as B2b
import ts3_common as S3
import ts3_fwd as F3

sys.path.insert(0, os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402
import nnx_tfm.metal as MT  # noqa: E402
from nnx_tfm import model as TMm  # noqa: E402
from nnx_tfm.metal import config as CF, defaults as DF, gen as G  # noqa: E402,F401

TU = sys.modules["nnx_tfm.metal.tune"]
torch.set_num_threads(4)
R = GC.R
MPS = GC.MPS
PN = R.PARAM_NAMES
block_seed = F2.block_seed
_err = F2._err
seed_fn_of, pos_seed, cell_dict, json_form = F3.seed_fn_of, F3.pos_seed, F3.cell_dict, F3.json_form
set_plan_expect, finalize, entries_of, failing_entries = F3.set_plan_expect, F3.finalize, F3.entries_of, F3.failing_entries
shape_run, p32cpu, x32cpu, unwritten_dict = F3.shape_run, F3.p32cpu, F3.x32cpu, F3.unwritten_dict

# ---------------------------------------------------------------- B6's plan as run (design_T.md T3.1, R8.2): T16 rows
# (cell, group, B6's block arm) in the order of Wizard/tmp/step3/d/R1/b6run/b6_rows.jsonl (its control rows); 120 rows; the
# canonical JSON of the list has sha256 91429c5fb6a5f4d1952fdfafe83d399af34eabbcc49ba64d5cac030401fc4d61 (checked at import).
B6_PLAN = (
    ('rd4096', 'gauss/w1', 'auto'), ('rd4096', 'gauss/w1+dyc', 'auto'), ('rd4096', 'const_rows', 'auto'),
    ('rd4096', 'scale_1e-3', 'auto'), ('rd4096', 'offset_1e4', 'auto'), ('rd4096', 'zero_rows', 'auto'),
    ('rd4096b', 'gauss/w1', 'auto'), ('rd4096b', 'gauss/w1+dyc', 'auto'), ('rd4096b', 'const_rows', 'auto'),
    ('rd4096b', 'scale_1e-3', 'auto'), ('rd4096b', 'offset_1e4', 'auto'), ('rd4096b', 'zero_rows', 'auto'),
    ('ld4096', 'gauss/w1', 'auto'), ('ld4096', 'gauss/w1+dyc', 'auto'), ('ld4096', 'const_rows', 'auto'),
    ('ld4096', 'scale_1e-3', 'auto'), ('ld4096', 'offset_1e4', 'auto'), ('ld4096b', 'gauss/w1', 'auto'),
    ('ld4096b', 'gauss/w1+dyc', 'auto'), ('ld4096b', 'const_rows', 'auto'), ('ld4096b', 'scale_1e-3', 'auto'),
    ('ld4096b', 'offset_1e4', 'auto'), ('lhid', 'gauss/w1', 'auto'), ('lhid', 'gauss/w1+dyc', 'auto'),
    ('lhid', 'const_rows', 'auto'), ('lhid', 'scale_1e-3', 'auto'), ('lhid', 'offset_1e4', 'auto'),
    ('lhid@rms', 'gauss/w1', 'auto'), ('lhid@rms', 'gauss/w1+dyc', 'auto'), ('lhid@rms', 'const_rows', 'auto'),
    ('lhid@rms', 'scale_1e-3', 'auto'), ('lhid@rms', 'offset_1e4', 'auto'), ('lhid@rms', 'zero_rows', 'auto'),
    ('lhead', 'gauss/w1', 'auto'), ('lhead', 'gauss/w1+dyc', 'auto'), ('lhead', 'const_rows', 'auto'),
    ('lhead', 'scale_1e-3', 'auto'), ('lhead', 'offset_1e4', 'auto'), ('lhead@rms', 'gauss/w1', 'auto'),
    ('lhead@rms', 'gauss/w1+dyc', 'auto'), ('lhead@rms', 'const_rows', 'auto'), ('lhead@rms', 'scale_1e-3', 'auto'),
    ('lhead@rms', 'offset_1e4', 'auto'), ('lhead@rms', 'zero_rows', 'auto'), ('bo1', 'gauss/w1', 'b8'),
    ('bo1', 'gauss/w1', 'b16'), ('bo1', 'gauss/w1', 'b64'), ('bo1', 'gauss/w1+dyc', 'b8'), ('bo1', 'gauss/w1+dyc', 'b16'),
    ('bo1', 'gauss/w1+dyc', 'b64'), ('bo1', 'const_rows', 'b8'), ('bo1', 'const_rows', 'b16'), ('bo1', 'const_rows', 'b64'),
    ('bo1', 'scale_1e-3', 'b8'), ('bo1', 'scale_1e-3', 'b16'), ('bo1', 'scale_1e-3', 'b64'), ('bo1', 'offset_1e4', 'b8'),
    ('bo1', 'offset_1e4', 'b16'), ('bo1', 'offset_1e4', 'b64'), ('bo1@rms', 'gauss/w1', 'b8'),
    ('bo1@rms', 'gauss/w1', 'b16'), ('bo1@rms', 'gauss/w1', 'b64'), ('bo1@rms', 'gauss/w1+dyc', 'b8'),
    ('bo1@rms', 'gauss/w1+dyc', 'b16'), ('bo1@rms', 'gauss/w1+dyc', 'b64'), ('bo1@rms', 'const_rows', 'b8'),
    ('bo1@rms', 'const_rows', 'b16'), ('bo1@rms', 'const_rows', 'b64'), ('bo1@rms', 'scale_1e-3', 'b8'),
    ('bo1@rms', 'scale_1e-3', 'b16'), ('bo1@rms', 'scale_1e-3', 'b64'), ('bo1@rms', 'offset_1e4', 'b8'),
    ('bo1@rms', 'offset_1e4', 'b16'), ('bo1@rms', 'offset_1e4', 'b64'), ('bo1@rms', 'zero_rows', 'b8'),
    ('bo1@rms', 'zero_rows', 'b16'), ('bo1@rms', 'zero_rows', 'b64'), ('bo2', 'gauss/w1', 'b8'), ('bo2', 'gauss/w1', 'b16'),
    ('bo2', 'gauss/w1', 'b64'), ('bo2', 'gauss/w1+dyc', 'b8'), ('bo2', 'gauss/w1+dyc', 'b16'),
    ('bo2', 'gauss/w1+dyc', 'b64'), ('bo2', 'const_rows', 'b8'), ('bo2', 'const_rows', 'b16'), ('bo2', 'const_rows', 'b64'),
    ('bo2', 'scale_1e-3', 'b8'), ('bo2', 'scale_1e-3', 'b16'), ('bo2', 'scale_1e-3', 'b64'), ('bo2', 'offset_1e4', 'b8'),
    ('bo2', 'offset_1e4', 'b16'), ('bo2', 'offset_1e4', 'b64'), ('bo2@rms', 'gauss/w1', 'b8'),
    ('bo2@rms', 'gauss/w1', 'b16'), ('bo2@rms', 'gauss/w1', 'b64'), ('bo2@rms', 'gauss/w1+dyc', 'b8'),
    ('bo2@rms', 'gauss/w1+dyc', 'b16'), ('bo2@rms', 'gauss/w1+dyc', 'b64'), ('bo2@rms', 'const_rows', 'b8'),
    ('bo2@rms', 'const_rows', 'b16'), ('bo2@rms', 'const_rows', 'b64'), ('bo2@rms', 'scale_1e-3', 'b8'),
    ('bo2@rms', 'scale_1e-3', 'b16'), ('bo2@rms', 'scale_1e-3', 'b64'), ('bo2@rms', 'offset_1e4', 'b8'),
    ('bo2@rms', 'offset_1e4', 'b16'), ('bo2@rms', 'offset_1e4', 'b64'), ('bo2@rms', 'zero_rows', 'b8'),
    ('bo2@rms', 'zero_rows', 'b16'), ('bo2@rms', 'zero_rows', 'b64'), ('lim_d4096', 'offset_1e4', 'auto'),
    ('lim_d4096@rms', 'offset_1e4', 'auto'), ('lim_h65536', 'gauss/w1', 'auto'), ('lim_h65536', 'offset_1e4', 'auto'),
    ('lim_h65536@rms', 'gauss/w1', 'auto'), ('lim_h65536@rms', 'offset_1e4', 'auto'), ('lim_Hdh16384', 'gauss/w1', 'auto'),
    ('lim_Hdh16384', 'offset_1e4', 'auto'), ('lim_Hdh16384@rms', 'gauss/w1', 'auto'),
    ('lim_Hdh16384@rms', 'offset_1e4', 'auto'),
)
B6_PLAN_SHA256 = "91429c5fb6a5f4d1952fdfafe83d399af34eabbcc49ba64d5cac030401fc4d61"
if F3._plan_sha(B6_PLAN) != B6_PLAN_SHA256:
    raise RuntimeError("ts3_bwd: B6_PLAN differs from its registered sha256")


# ---------------------------------------------------------------- B7's dispatch-level wrapper (design_T.md T4 (b), verbatim)
B7_CAPTURE_KERNELS = ("nnx_bwd_mm_dxt2", "nnx_bwd_mm_dxt1")


class B7DispCapture:
    """B7's route for dx~2 and dx~1 (S3-3 B7): wraps nnx_tfm.metal.ops._Disp.__call__ (ops.py :80-87) for ONE backward call;
    after each dispatch of a bwd_mm dx~2 / dx~1 kernel it records CPU copies of the kernel's output tensor (args["y"]) and of its
    two inputs (args["a"], args["w"]); it calls the original and returns its result unchanged; nothing else is touched."""
    def __init__(self, OPS):
        self.OPS, self.orig, self.got = OPS, None, {}

    def __enter__(self):
        self.orig = self.OPS._Disp.__call__
        orig, got = self.orig, self.got

        def call(disp, kname, args, threads, group, out):
            r = orig(disp, kname, args, threads, group, out)
            k = disp.e.generated.kernels[kname]
            if k.name in B7_CAPTURE_KERNELS and not disp.stub:
                torch.mps.synchronize()
                got[k.name] = {n: args[n].detach().to("cpu", copy=True) for n in ("a", "w", "y")}
            return r
        self.OPS._Disp.__call__ = call
        return self

    def __exit__(self, *exc):
        self.OPS._Disp.__call__ = self.orig
        return False


CAP = B2b.GCapture()               # the backward x~ capture of A7 (t2b_rms_bwd :44-84), this driver's own instance
XT_BWD_ARMS = B2b.XT_BWD_ARMS      # ("kvar2",): T2.1's arm whose G1 / G3 write x~ (config.g_writes_xt)
DHID_DROP = ("du", "dhid", "_u_bwd")    # S3-30 (1): kept out of what GC.compare reads on the dhid arms (recipe ())


def arm_ov(cell, arm):
    """The override dict of a T16 lane arm at a cell: ts3_common.arms_of over t16_metal_bwd.tunings_bwd (ts3_fwd.arm_ov);
    tiled_kvar2 (T16 determinism only) by t2b_rms_bwd.det_arms (:422-424)."""
    if arm == "tiled_kvar2":
        return copy.deepcopy(dict(dict(B2b.det_arms())["tiled_kvar2"]))
    return F3.arm_ov(cell, "T16", arm, BW)


def contract(ov):
    return B2b._contract(ov)


# ---------------------------------------------------------------- the T16 gate check on the dhid records (design_T.md T2.1)
_GATED_LOADED = []


def gate_check(c, cell):
    """S3-30 (1): relu cells: du equals where(u > 0, dhid, +0) bit for bit at every position, u the u the backward read
    (out["_u_bwd"], ops.DEBUG_DHID), and that u equals the saved u (t16b _relu_conv :845-857); gated cells: du equals Metal's
    gate backward torch.ops.qsilu.qswiglu_bwd(u, dhid) (u the saved u, both on MPS) at every position where the reference is
    zero or not subnormal, NaN equal to NaN (t16b part_gate :809-821)."""
    if cell not in S3.GATED_CELLS:
        return BW._relu_conv(c)
    if not _GATED_LOADED:
        TMm.qsilu_module()
        _GATED_LOADED.append(True)
    u, dh_ = c["u"].to(MPS), c["dhid"].to(MPS)
    ref = torch.ops.qsilu.qswiglu_bwd(u, dh_).cpu()
    du = c["du"]
    tiny = torch.finfo(torch.float32).tiny
    normal = (ref.abs() >= tiny) | (ref == 0)
    eq = (du.contiguous().view(torch.int32) == ref.contiguous().view(torch.int32)) | (torch.isnan(du) & torch.isnan(ref))
    return {"mismatches": int((~eq & normal).sum()), "n": int(du.numel()), "subnormal_positions": int((~normal).sum())}


def gate_failed(gc, cell):
    bad = gc.get("mismatches") != 0 or not gc.get("n")
    if cell not in S3.GATED_CELLS:
        bad = bad or gc.get("u_bwd_equals_saved") is not True
    return bad


# ---------------------------------------------------------------- B7 on a T16 record (design_T.md T4 (a), (b), (f))
def b7_t16(key, c, disp_got, p32, x32, dy32):
    """B7 items of a T16 record: the forward sites from the candidate's saved tensors (the save arms), dhid from debug.dhid
    (input dy, W2), do from the functional call's exposed do (input dxmid, Wproj), dx~2 and dx~1 from the wrapper's captures
    (their inputs captured; the route's identity check: the captured a equals the exposed du / dqkv and the captured w the
    parameter). -> the "b7" field, or None outside the scope (and off the fp_contract-fast arms)."""
    sites = F3.b7_sites_of(key)
    if not sites:
        return None
    cell, arm = key[2], key[4]
    items = F3.b7_forward_items(key, c, p32, x32, sites)
    route, eq = None, []
    for s in sites:
        if s == "dhid":
            items[s] = F3.b7_site_item(cell, arm, s, c["dhid"], dy32, p32["w2"], None)
        elif s == "do":
            items[s] = F3.b7_site_item(cell, arm, s, c["do"], c["dxmid"], p32["w_proj"], None)
        elif s in ("dx2", "dx1"):
            kn, ex, wn = (("nnx_bwd_mm_dxt2", "du", "w1") if s == "dx2" else ("nnx_bwd_mm_dxt1", "dqkv", "w_qkv"))
            got = disp_got.get(kn)
            if got is None:
                raise RuntimeError(f"B7 wrapper: no capture of {kn} (site {s} unreadable)")
            items[s] = F3.b7_site_item(cell, arm, s, got["y"], got["a"], got["w"], None)
            eq.append(S3.b7_route(got["a"], c[ex], got["w"], p32[wn])["inputs_equal"])
    if eq:
        route = {"inputs_equal": bool(all(eq))}
    return json_form(S3.b7_field(items, route))


# ---------------------------------------------------------------- the judged T16 record (grid, limits, B6's controls)
def t16_judged(M, rec, g, B, C, K, kv, x, p, dy, ov, refs, seed, keep, bg, x32, p32, dy32, a7=False):
    """One T16 ratio record (design_T.md T2.3, T2.7): the candidate (functional on the @f arms, else the production autograd
    path), compare by rule g1 with its pooled runs (avail: the INTER names the candidate's compared output holds; on the dhid
    arms du, dhid and _u_bwd kept out, so avail []), the record-level fields of its arm (unwritten on the nan_fill arms,
    functional_vs_autograd_bits_differ on the @f arms, gate_check on the dhid arms), A7 at the RMS cells, B7 on its scope,
    plan_expect / path_check. A refused Tuning or an exception is a harness failure ("error")."""
    key = rec["key"]
    cell, arm = key[2], key[4]
    props = S3.arm_props("T16", arm) or (False, False, False)
    nf, fn, dh = props
    try:
        Rf, base, pool = BW._refs_for(refs, ov, g, B, C, K, kv, x, p, bg, dy, seed)
        rec["blocked_attn"] = list(Rf["_attn"])
        via = "functional" if arm.endswith("@f") else "autograd"
        cf, t, (cok, reason, path) = BW.metal_candidate(M, g, B, C, K, kv, ov, via=via)
        rec["path"] = path
        pc = set_plan_expect(rec, t, ov, *shape_run(M, g, B, C, K))
        if not cok:
            raise RuntimeError(f"check refused: {reason}")
        disp_got = {}
        CAP.arm()
        try:
            if fn:
                with B7DispCapture(OP_MODULE()) as wc:
                    c = cf(x, p, dy)
                disp_got = wc.got
            else:
                c = cf(x, p, dy)
        finally:
            cap = CAP.disarm()
        if a7:
            a7d = F2.a7_forward(x, p32, c, g["eps"], contract(ov))
            if arm in XT_BWD_ARMS:
                a7d.update(F2.a7_backward(x, p32, c, cap))
            rec["a7"] = a7d
        fr = rec.setdefault("fails_record", [])
        if dh:
            c_cmp = {k: v for k, v in c.items() if k not in DHID_DROP}

            def cf_cmp(x_, p_, dy_):
                return {k: v for k, v in cf(x_, p_, dy_).items() if k not in DHID_DROP}
        else:
            c_cmp, cf_cmp = c, cf
        avail = tuple(n for n in GC.INTER if n in c_cmp)
        if nf:
            rec["nan_fill"] = True
            rec["unwritten"] = BW._unwritten(c, Rf)
            if rec["unwritten"]:
                fr.append(f"unwritten elements (nan_fill): {rec['unwritten']}")
        fails, met = GC.compare(c_cmp, Rf, base, bg, keep=keep, extra=pool.runner(cf_cmp), avail=avail)
        for k_ in ("_relu_kinks", "_relu_kinks_pooled", "_relu_kinks_base"):
            if met.get(k_):
                rec[k_[1:]] = met[k_]
        if met.get("_relu_kink_guards"):
            rec["relu_kink_guards"] = [round(k["guard"], 9) for k in met["_relu_kink_guards"]]
        if met.get("_g2conf") is not None:
            rec["g2conf"] = met["_g2conf"]
        ent = entries_of(met)
        rec.update(avail=list(avail), entries=ent, fails_compare=list(fails), widen=TC.widen_scan(met),
                   worst=GC.worst_ratio(met))
        if kv and "dqkv" in avail:
            E = g["H"] * g["dh"]
            dq = c["dqkv"][:B * C, :E]
            if dq.numel() and not bool((dq == 0).all()):
                fr.append("kv_only: context rows' dq not 0")
        if fn:
            ca = BW.metal_candidate(M, g, B, C, K, kv, ov)[0](x, p, dy)
            diff = [k for k in GC.GRADS if ca.get(k) is not None
                    and not (c.get(k) is not None and ca[k].shape == c[k].shape
                             and torch.equal(ca[k].contiguous().view(torch.int32), c[k].contiguous().view(torch.int32)))]
            rec["functional_vs_autograd_bits_differ"] = diff
            if diff:
                fr.append(f"functional != autograd: {diff}")
            del ca
        if dh:
            gc_ = gate_check(c, cell)
            rec["gate_check"] = gc_
            if gate_failed(gc_, cell):
                fr.append(f"gate_check: {gc_}")
        try:
            b7 = b7_t16(key, c, disp_got, p32, x32, dy32)
            if b7 is not None:
                rec["b7"] = b7
        except Exception as e:  # noqa: BLE001  a route that does not work or a site that cannot be read: harness (S3-3 B7)
            _err(rec, e, "b7: ")
        if pc:
            fr.append(f"path_check: {pc}")
        if "error" not in rec:
            rec["ok"] = not fails and not fr and not failing_entries(ent, "T16")
        del c, c_cmp
    except API.ApiMissing:
        raise
    except Exception as e:  # noqa: BLE001
        _err(rec, e)
    GC.free_mps()
    return rec


def OP_MODULE():
    from nnx_tfm.metal import ops as OP
    return OP


def t16_twin(M, rec, g, B, C, K, kv, x, p, dy, ov, x32, p32, dy32, a7=False):
    """A T16 nan_fill twin (kind unwritten_only; t2b_rms_bwd part_grid :199-215's form): judged by unwritten elements alone
    (non-finite elements over GRADS + INTER) and its path check; "a7" at the RMS cells and "b7" on its scope (T2.7)."""
    try:
        cf, t, (cok, reason, path) = BW.metal_candidate(M, g, B, C, K, kv, ov)
        rec["path"] = path
        pc = set_plan_expect(rec, t, ov, *shape_run(M, g, B, C, K))
        if not cok:
            raise RuntimeError(f"check refused: {reason}")
        c = cf(x, p, dy)
        unwritten = {k: int((~torch.isfinite(c[k])).sum()) for k in GC.GRADS + GC.INTER
                     if torch.is_tensor(c.get(k)) and c[k].numel() and not bool(torch.isfinite(c[k]).all())}
        rec["unwritten"] = unwritten
        if a7:
            rec["a7"] = F2.a7_forward(x, p32, c, g["eps"], contract(ov))
        try:
            b7 = b7_t16(rec["key"], c, {}, p32, x32, dy32)
            if b7 is not None:
                rec["b7"] = b7
        except Exception as e:  # noqa: BLE001
            _err(rec, e, "b7: ")
        if "error" not in rec:
            rec["ok"] = not unwritten and not pc
        del c
    except Exception as e:  # noqa: BLE001
        _err(rec, e)
    GC.free_mps()
    return rec


def is_rms(cell):
    return S3.CELL_DIMS[cell][0] == "rmsnorm"


# ---------------------------------------------------------------- grid (design_T.md T2.3; t2b_rms_bwd part_grid :126-220's loop)
def grid_plan(cells_sel=None, groups_sel=None):
    keys = [k for k in F3.registered_part_keys("T16", "grid") if F3._sel_ok(cells_sel, k[2]) and F3._sel_ok(groups_sel, k[3])]
    return F3.group_keys(keys, lambda k: (k[2], k[3]))


def part_grid(ci0, cells_sel=None, groups_sel=None):
    M = BW.metal()
    sf = seed_fn_of(ci0)
    recs, ok = [], True
    CAP.install()
    try:
        for (cell, bg), keys in grid_plan(cells_sel, groups_sel):
            g, (B, C, K) = cell_dict(cell)
            kv = False
            seed = pos_seed(ci0, keys[0])
            x, p, inf_, dy = GC.draw_case(g, B, C, K, kv, bg, seed)
            x32, p32, dy32 = x32cpu(x), p32cpu(p), dy.detach().float().cpu()
            ih = S3.inputs_sha256(x32, p32, dy32)
            refs = {}
            keep = GC.nan_keep(inf_, B, C, K, kv)
            for key in keys:
                arm = key[4]
                ov = arm_ov(cell, arm)
                rec = S3.record_base(key, sf)
                rec.update(inputs_sha256=ih, case=g["name"], B=B, C=C, K=K, kv_only=kv)
                if rec["kind"] == "unwritten_only":
                    t16_twin(M, rec, g, B, C, K, kv, x, p, dy, ov, x32, p32, dy32, a7=is_rms(cell))
                else:
                    rec["fails_record"] = []
                    t16_judged(M, rec, g, B, C, K, kv, x, p, dy, ov, refs, seed, keep, bg, x32, p32, dy32, a7=is_rms(cell))
                recs.append(finalize(rec))
                ok &= bool(rec.get("ok")) or rec["info"] is not None or (rec["suite"], cell, bg) in S3.STATUS_STOP_PAIRS
            del refs
            GC.free_mps()
    finally:
        CAP.uninstall()
    return {"ok": bool(ok), "records": recs, "n": len(recs)}


# ---------------------------------------------------------------- limits (t16_metal_bwd part_limits :572-606's cases; slot 16)
def limits_plan(cells_sel=None, groups_sel=None):
    keys = [k for k in F3.registered_part_keys("T16", "limits") if F3._sel_ok(cells_sel, k[2]) and F3._sel_ok(groups_sel, k[3])]
    return F3.group_keys(keys, lambda k: (k[2], k[3]))


def part_limits(ci0, cells_sel=None, groups_sel=None):
    M = BW.metal()
    sf = seed_fn_of(ci0)
    recs, ok = [], True
    for (cell, bg), keys in limits_plan(cells_sel, groups_sel):
        g, (B, C, K) = cell_dict(cell)
        seed = pos_seed(ci0, keys[0])
        x, p, inf_, dy = GC.draw_case(g, B, C, K, False, bg, seed)
        x32, p32, dy32 = x32cpu(x), p32cpu(p), dy.detach().float().cpu()
        ih = S3.inputs_sha256(x32, p32, dy32)
        refs = {}
        keep = GC.nan_keep(inf_, B, C, K, False)
        for key in keys:
            ov = arm_ov(cell, key[4])
            rec = S3.record_base(key, sf)
            rec.update(inputs_sha256=ih, fails_record=[], case=g["name"], B=B, C=C, K=K)
            t16_judged(M, rec, g, B, C, K, False, x, p, dy, ov, refs, seed, keep, bg, x32, p32, dy32, a7=False)
            recs.append(finalize(rec))
            ok &= bool(rec.get("ok")) or rec["info"] is not None
        del refs
        GC.free_mps()
    return {"ok": bool(ok), "records": recs, "n": len(recs)}


def part_limits_run_finite(ci0, cells_sel=None, groups_sel=None):
    """lim_C4096 (B 1, C 4096, K 0; t16b :583-603): the whole block backward run with nan_fill, every gradient element written
    and finite, dx present (the reference's attention backward is a C^2 loop: no judging)."""
    M = BW.metal()
    sf = seed_fn_of(ci0)
    recs, ok = [], True
    keys = [k for k in F3.registered_part_keys("T16", "limits_run_finite") if F3._sel_ok(cells_sel, k[2])
            and F3._sel_ok(groups_sel, k[3])]
    for (cell, bg), ks in F3.group_keys(keys, lambda k: (k[2], k[3])):
        g, (B, C, K) = cell_dict(cell)
        seed = pos_seed(ci0, ks[0])
        x, p, info, dy = GC.draw_case(g, B, C, K, False, bg, seed)
        ih = S3.inputs_sha256(x32cpu(x), p32cpu(p), dy.detach().float().cpu())
        for key in ks:
            ov = arm_ov(cell, key[4])
            rec = S3.record_base(key, sf)
            rec.update(inputs_sha256=ih, check="run-and-finite", case=g["name"], B=B, C=C, K=K)
            try:
                cf, t, (cok, reason, path) = BW.metal_candidate(M, g, B, C, K, False, ov)
                rec["path"] = path
                pc = set_plan_expect(rec, t, ov, *shape_run(M, g, B, C, K))
                if not cok:
                    raise RuntimeError(f"check refused: {reason}")
                c = cf(x, p, dy)
                bad = {k: int((~torch.isfinite(c[k])).sum()) for k in GC.GRADS if torch.is_tensor(c.get(k)) and c[k].numel()
                       and not bool(torch.isfinite(c[k]).all())}
                rec.update(nonfinite=bad, dx_present=c.get("dx") is not None)
                rec["ok"] = not bad and rec["dx_present"] and not pc
                del c
            except Exception as e:  # noqa: BLE001
                _err(rec, e)
            recs.append(finalize(rec))
            ok &= bool(rec.get("ok"))
            GC.free_mps()
    return {"ok": bool(ok), "records": recs, "n": len(recs)}


# ---------------------------------------------------------------- mutation (the RMS mutation part; B2b part_mutation :258-324)
# design_T.md T2.3: a copy of t2b_rms_bwd.py part_mutation (:258-324) with step 3's cells and positions (MUT_CASES and
# mutation_plan below: the cell rd4096b, the slot rci being its step-3 slot), ONE named change in what it runs (NOOP_PAIR rebound
# in B2b's own form :228 to (the entry of the copy's MUT_CASES for rd4096b, MUT_GROUPS[0]), so that B2b's comparison
# (cn, bg) == NOOP_PAIR at :275 stays verbatim and writes the five no-op rows; decisions.md S3-35) and the named changes of the
# record form (T2.7 kinds mutation and mutation_noop); no other. The diffs against B2b :258-324 and :224-255 are registered by
# 3a-I under runs/metal-tfm/step3/t/out/diffs, every hunk named.
MUT_CASES = ("rd4096b_B2",)                                                      # cells and positions: design_T.md T2.3
MUT_GROUPS = ("gauss/w1", "gauss/w1+dyc", "const_rows", "scale_1e-3", "offset_1e4", "zero_rows")
MUT_BWD = ("rms_bwd_mean_g", "rms_bwd_no_mean_gxh")
ONLOAD = "rms_onload_no_gain"
NOOP_PAIR = (MUT_CASES[0], MUT_GROUPS[0])         # rebound (S3-35, design_T.md T2.3): (rd4096b's case of the copy, gauss/w1)
MUT_PATHS = (("default", {}), ("tiled", {"path": "tiled"}), ("recomp", dict(BW.RECOMP_PATH)))
WGRAD_MODES = ("mm", "kernel")


def onload_applies(pname, wm):
    """None if rms_onload_no_gain acts on (path, wgrad mode) (design_T.md T3.1: recomp with wgrad.mode kernel), else the reason."""
    if pname != "recomp":
        return "save.ln_out = save: the wgrad kernel reads x~, nothing is computed on load"
    if wm != "kernel":
        return "wgrad.mode = mm: x~ is recomputed by G1 / G3 for torch.mm, the wgrad kernel does not run"
    return None


def mutation_plan(cases_sel=None, groups_sel=None):
    out = []
    for cn in MUT_CASES:
        _g, B, C, K, kv = F2.rms_case(cn)
        g = cell_dict(_g["name"])[0]                      # T1.1's cell dict (s3_label), the same values
        if cases_sel and g["s3_label"] not in cases_sel:
            continue
        rci = S3.GRID_CELLS.index(g["s3_label"])          # the cell's step-3 slot (T1.3)
        for bg in MUT_GROUPS:
            if bg == "zero_rows" and g["eps"] == TC.RMS_E126:
                continue
            if groups_sel and bg not in groups_sel:
                continue
            out.append((cn, g, B, C, K, kv, rci, bg, TC.RMS_GROUPS.index(bg)))
    return out


def part_mutation(ci0, cases_sel=None, groups_sel=None):
    M = BW.metal()
    rows, noop = [], {}
    ok = True
    for cn, g, B, C, K, kv, rci, bg, gi in mutation_plan(cases_sel, groups_sel):
        seed = block_seed(ci0, rci, gi)
        x, p, inf_, dy = GC.draw_case(g, B, C, K, kv, bg, seed)
        refs = {}
        Rf, base, pool = BW._refs_for(refs, None, g, B, C, K, kv, x, p, bg, dy, seed)
        for pname, pov in MUT_PATHS:
            for wm in WGRAD_MODES:
                for mu in (None,) + MUT_BWD + (ONLOAD,):
                    why_na = onload_applies(pname, wm) if mu == ONLOAD else None
                    if why_na is not None:
                        k_na = f"{mu}@{pname}/{wm}"
                        # once: the mutated run equals the unmutated one bit for bit (pin :647-660); on the first (case, group) of
                        # the part's table only (design_T.md T2.3), so that the lane's one chunk per case writes 5 in all (2b-I r4a)
                        if k_na not in noop and (cn, bg) == NOOP_PAIR:
                            nrec = dict(S3.record_base(S3.key_of("T16", "mutation_rms", g["s3_label"], bg, f"{pname}/{wm}", mu),
                                                       seed_fn_of(ci0)),
                                        noop=True, path=pname, wgrad=wm, reason=why_na, case=g["name"], case_name=cn,
                                        inputs_sha256=S3.inputs_sha256(x32cpu(x), p32cpu(p), dy.detach().float().cpu()))
                            try:
                                base_ov = dict(pov, **{"wgrad.mode": wm, "debug.nan_fill": True})
                                c0 = BW.metal_candidate(M, g, B, C, K, kv, base_ov)[0](x, p, dy)
                                cf1, t1, _chk1 = BW.metal_candidate(M, g, B, C, K, kv, dict(base_ov, **{"debug.mutation": mu}))
                                set_plan_expect(nrec, t1, dict(base_ov, **{"debug.mutation": mu}), *shape_run(M, g, B, C, K))
                                c1 = cf1(x, p, dy)
                                same = all(torch.equal(c0[k].contiguous().view(torch.int32), c1[k].contiguous().view(torch.int32))
                                           for k in GC.GRADS if torch.is_tensor(c0.get(k)))
                                nrec.update(bit_identical=bool(same), ok=bool(same))
                            except Exception as e:  # noqa: BLE001
                                F2._err(nrec, e)
                                nrec["bit_identical"] = False
                            noop[k_na] = nrec
                            rows.append(nrec)
                            ok &= bool(nrec["ok"])
                        continue
                    rec = dict(S3.record_base(S3.key_of("T16", "mutation_rms", g["s3_label"], bg, f"{pname}/{wm}",
                                                        mu or "control"), seed_fn_of(ci0)),
                               case=g["name"], case_name=cn, rci=rci, mutation=mu or "control", control=mu is None, path=pname,
                               wgrad=wm, variant=f"{pname}/{wm}", fails_record=[],
                               inputs_sha256=S3.inputs_sha256(x32cpu(x), p32cpu(p), dy.detach().float().cpu()))
                    via = "functional" if (BW.STRICT_ILL and GC.ill(bg)) else "autograd"     # verify F3 (2), --strict-ill
                    rec["via"] = via
                    try:
                        rov = dict(pov, **{"wgrad.mode": wm})
                        Rf, base, pool = BW._refs_for(refs, rov, g, B, C, K, kv, x, p, bg, dy, seed)
                        ov = dict(pov, **{"wgrad.mode": wm, "debug.nan_fill": True})
                        if mu is not None:
                            ov["debug.mutation"] = mu
                        cf, t, (cok, reason, path) = BW.metal_candidate(M, g, B, C, K, kv, ov, via=via)
                        pc = set_plan_expect(rec, t, ov, *shape_run(M, g, B, C, K))
                        if not cok:
                            raise RuntimeError(f"check refused: {reason}")
                        c = cf(x, p, dy)
                        avail = tuple(n for n in GC.INTER if n in c)
                        fails, met = GC.compare(c, Rf, base, bg, extra=pool.runner(cf), avail=avail, stop_on_fail=mu is not None)
                        unwritten = BW._unwritten(c, Rf)
                        rec.update(entries=entries_of(met), fails_compare=list(fails), n_fails=len(fails), unwritten=unwritten,
                                   widen=TC.widen_scan(met), worst=GC.worst_ratio(met))
                        if mu is None:
                            rec["ok"] = (not fails and not unwritten and not rec["fails_record"] and not pc
                                         and not failing_entries(rec["entries"], "T16"))
                        else:
                            rec["caught"] = bool(fails)
                            rec["ok"] = rec["caught"]
                    except Exception as e:  # noqa: BLE001
                        F2._err(rec, e)
                        if mu is not None:
                            rec["caught"] = None
                    rows.append(rec)
                    if mu is None:
                        ok &= bool(rec.get("ok"))
        GC.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows), "not_applicable": noop}


# ---------------------------------------------------------------- mutation_blk (B6's plan; design_T.md T2.3, T3.1, T3.3)
def part_mutation_blk(ci0, cells_sel=None, groups_sel=None):
    """B6's T16 records: per (cell, group, block arm) under its lane arm the control (kind mutation_control: a ratio record by
    t16_judged, stop_on_fail False; on an @f arm the autograd call and functional_vs_autograd_bits_differ, aud4-6) and the five
    block mutants (kind mutation, stop_on_fail True as t16_metal_bwd :680; caught = fails or unwritten, design_T.md T2.7), the
    candidate functional on the @f arms, on the lane's draw of the (cell, group)."""
    M = BW.metal()
    sf = seed_fn_of(ci0)
    rows, ok = [], True
    CAP.install()
    try:
        for (cell, bg, barm, la), keys in F3.mutation_blk_plan(B6_PLAN, "T16", cells_sel, groups_sel):
            g, (B, C, K) = cell_dict(cell)
            kv = False
            seed = pos_seed(ci0, keys[0])
            x, p, inf_, dy = GC.draw_case(g, B, C, K, kv, bg, seed)
            x32, p32, dy32 = x32cpu(x), p32cpu(p), dy.detach().float().cpu()
            ih = S3.inputs_sha256(x32, p32, dy32)
            refs = {}
            keep = GC.nan_keep(inf_, B, C, K, kv)
            nf = bool((S3.arm_props("T16", la) or (False,))[0])
            for key in keys:
                mu = key[5]
                ov = arm_ov(cell, la)
                if mu != "control":
                    ov["debug.mutation"] = mu
                rec = S3.record_base(key, sf)
                rec.update(inputs_sha256=ih, fails_record=[], block_arm=barm, case=g["name"])
                if mu == "control":
                    t16_judged(M, rec, g, B, C, K, kv, x, p, dy, ov, refs, seed, keep, bg, x32, p32, dy32, a7=False)
                    ok &= bool(rec.get("ok"))
                else:
                    try:
                        Rf, base, pool = BW._refs_for(refs, ov, g, B, C, K, kv, x, p, bg, dy, seed)
                        via = "functional" if la.endswith("@f") else "autograd"
                        cf, t, (cok, reason, path) = BW.metal_candidate(M, g, B, C, K, kv, ov, via=via)
                        rec["path"] = path
                        set_plan_expect(rec, t, ov, *shape_run(M, g, B, C, K))
                        if not cok:
                            raise RuntimeError(f"check refused: {reason}")
                        c = cf(x, p, dy)
                        avail = tuple(n for n in GC.INTER if n in c)
                        fails, met = GC.compare(c, Rf, base, bg, extra=pool.runner(cf), avail=avail, stop_on_fail=True)
                        unwritten = BW._unwritten(c, Rf) if nf else {}
                        rec.update(avail=list(avail), entries=entries_of(met), fails_compare=list(fails), unwritten=unwritten,
                                   widen=TC.widen_scan(met), worst=GC.worst_ratio(met), caught=bool(fails or unwritten))
                        rec["ok"] = rec["caught"]                 # design_T.md T2.7: the mutants' ok is the caught flag
                        del c
                    except API.ApiMissing:
                        raise
                    except Exception as e:  # noqa: BLE001
                        _err(rec, e)
                        rec["caught"] = False
                rows.append(finalize(rec))
                GC.free_mps()
            del refs
            GC.free_mps()
    finally:
        CAP.uninstall()
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- the fixed rows (design_T.md T2.3, T2.7 kind fixed)
def gen_draw(g, B, C, K, seed):
    """t2b_rms_bwd part_opcheck's draw (:341-344): one generator at the position's seed, gen_x in "gauss", gen_params at 1."""
    gen = torch.Generator().manual_seed(seed)
    x = TC.gen_x("gauss", B * (C + K), g["d"], gen)
    p = TC.gen_params(TC.shape_dict(g), 1.0, gen)
    return x, p


def part_opcheck(ci0):
    """ts3_common.OPCHECK (slot 17 rows 30, 31): t2b_rms_bwd part_opcheck (:331-414) with the row's arm (make_tuning of its
    override dict) and the plan key of that Tuning; opcheck_passed = every opcheck "ok", no saved tensor requiring a gradient,
    the backward ran with saved gradients None; compared = the ops checked."""
    M = BW.metal()
    from nnx_tfm.metal import ops as OP
    sf = seed_fn_of(ci0)
    rows = []
    have_bwd = hasattr(torch.ops.nnx_tfm_metal, "block_bwd")
    for i, (cell, arm) in enumerate(S3.OPCHECK):
        key = S3.fixed_key("T16", "opcheck", i)
        g, (B, C, K) = cell_dict(cell)
        kv = False
        rec = S3.record_base(key, sf)
        try:
            x0, p0 = gen_draw(g, B, C, K, pos_seed(ci0, key))
            rec["inputs_sha256"] = S3.inputs_sha256(x32cpu(x0), p32cpu(p0))
            x = x0.float().to(MPS)
            p = GC.to(p0, torch.float32, MPS)
            s, r = API.block_shape(M, g), API.run_shape(M, B, C, K)
            ov = arm_ov(cell, arm)
            t = BW.make_tuning(M, s, r, ov)
            pc = set_plan_expect(rec, t, ov, s, r)
            key_ = M.plan_key(s, r, t)
            ws = MT.norm_params([p[n] for n in PN], s, x)          # S2B-1 (5): 0-element ln biases with the bias off
            rec["ln_b_numel_in"] = [int(ws[PN.index("ln1_b")].numel()), int(ws[PN.index("ln2_b")].numel())]
            xg = x.clone().requires_grad_(True)
            wg = [w.clone().requires_grad_(True) if w is not None else None for w in ws]
            args = (xg, *wg, B, C, K, key_, kv)
            res = {}
            for opn, a in (("block_fwd_train", args), ("block_fwd_infer", (x, *ws, B, C, K, key_, kv))):
                try:
                    torch.library.opcheck(getattr(torch.ops.nnx_tfm_metal, opn).default, a, test_utils=BW.OPCHECK_UTILS)
                    res[opn] = "ok"
                except Exception as e:  # noqa: BLE001
                    res[opn] = repr(e)[:500]
                    rec["error"] = f"opcheck {opn}: " + repr(e)[:400]
            yo = OP.block_fwd_train(xg, *wg, B, C, K, key_, kv)[0]
            gfn = type(yo.grad_fn).__name__ if yo.grad_fn is not None else None
            rec["autograd_node"] = gfn
            res["autograd_registration (by hand, MPS)"] = "ok" if (gfn and "nnx_tfm_metal_block_fwd_train" in gfn) else f"node {gfn}"
            seen = {}
            orig = OP.block_fwd_train._backward_fn

            def spy(ctx, *grads):
                seen["grads"] = [None if gg is None else tuple(gg.shape) for gg in grads]
                return orig(ctx, *grads)
            OP.block_fwd_train._backward_fn = spy
            try:
                out = OP.block_fwd_train(xg, *wg, B, C, K, key_, kv)
                rec["saved_requires_grad"] = [bool(o.requires_grad) for o in out[1:]]
                try:
                    out[0].backward(torch.randn_like(out[0]))
                    rec["backward"] = "ran"
                except NotImplementedError as e:
                    rec["backward"] = "NotImplementedError: " + str(e)[:120]
                    rec["error"] = "backward: NotImplementedError: " + str(e)[:200]
            finally:
                OP.block_fwd_train._backward_fn = orig
            rec["grads_seen_by_backward"] = seen.get("grads")
            saved_none = seen.get("grads") is not None and all(gg is None for gg in seen["grads"][1:])
            if have_bwd:
                op = torch.ops.nnx_tfm_metal.block_bwd.default
                with torch.no_grad():
                    fo = OP.block_fwd_train(x, *ws, B, C, K, key_, kv)
                vals = dict(zip(("y",) + R.SAVED_NAMES, fo))
                vals.update(dict(zip(PN, ws)), x=x, dy=torch.randn_like(fo[0]), B=B, C=C, K=K, key=key_, kv_only=kv)
                bargs = []
                for arg in op._schema.arguments:
                    if arg.name not in vals:
                        raise API.ApiMissing(f"block_bwd argument {arg.name!r} not matched (B2)")
                    bargs.append(vals[arg.name])
                try:
                    torch.library.opcheck(op, tuple(bargs), test_utils=BW.OPCHECK_UTILS)
                    res["block_bwd"] = "ok"
                except Exception as e:  # noqa: BLE001
                    res["block_bwd"] = repr(e)[:500]
                    rec["error"] = "opcheck block_bwd: " + repr(e)[:400]
            else:
                res["block_bwd"] = "missing (op not registered)"
                rec["error"] = "block_bwd op missing"
            rec["opcheck"] = res
            passed = (all(v == "ok" for v in res.values()) and not any(rec["saved_requires_grad"]) and saved_none
                      and rec.get("backward") == "ran")
            rec.update(opcheck_passed=bool(passed), compared=sorted(res), ok=bool(passed and not pc))
        except API.ApiMissing:
            raise
        except Exception as e:  # noqa: BLE001
            F2._err(rec, e)
        rows.append(finalize(rec))
        GC.free_mps()
    return {"ok": all(r.get("ok") for r in rows), "records": rows, "n": len(rows)}


def part_determinism(ci0):
    """ts3_common.DET16 (slot 18 rows 0 to 43): t2b_rms_bwd part_determinism (:427-456) with the row's arm: runs 1 and 2, run 3
    after other GPU work, run 4 with nan_fill; bits_equal_runs (run 2 = run 1), bits_equal_after_other_work (run 3 = run 1),
    bits_equal_nan_fill (run 4 = run 1) over every tensor of the candidate's output (compared)."""
    M = BW.metal()
    sf = seed_fn_of(ci0)
    rows, ok = [], True
    for i, (cell, arm) in enumerate(S3.DET16):
        key = S3.fixed_key("T16", "determinism", i)
        g, (B, C, K) = cell_dict(cell)
        kv = False
        rec = S3.record_base(key, sf)
        try:
            x, p, info, dy = GC.draw_case(g, B, C, K, kv, "gauss", pos_seed(ci0, key))
            rec["inputs_sha256"] = S3.inputs_sha256(x32cpu(x), p32cpu(p), dy.detach().float().cpu())
            ov = arm_ov(cell, arm)
            cf, t, chk = BW.metal_candidate(M, g, B, C, K, kv, ov)
            pc = set_plan_expect(rec, t, ov, *shape_run(M, g, B, C, K))
            if not chk[0]:
                raise RuntimeError(f"check refused: {chk[1]}")
            cfn = BW.metal_candidate(M, g, B, C, K, kv, dict(ov, **BW.NF))[0]
            outs = []
            for r_ in range(4):
                if r_ == 2:
                    BW.busy(50)
                c = (cfn if r_ == 3 else cf)(x, p, dy)
                outs.append({k: v for k, v in c.items() if torch.is_tensor(v)})
            keys = sorted(outs[0])

            def same(o):
                return sorted(o) == keys and all(F3._beq(o[k], outs[0][k]) for k in keys)
            rec.update(bits_equal_runs=bool(same(outs[1])), bits_equal_after_other_work=bool(same(outs[2])),
                       bits_equal_nan_fill=bool(same(outs[3])), compared=keys)
            rec["ok"] = bool(rec["bits_equal_runs"] and rec["bits_equal_after_other_work"] and rec["bits_equal_nan_fill"]
                             and not pc)
        except Exception as e:  # noqa: BLE001
            F2._err(rec, e)
        rows.append(finalize(rec))
        ok &= bool(rec.get("ok"))
        GC.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


def part_compile(ci0):
    """ts3_common.COMP (slot 18 rows 44 to 53): t2b_rms_bwd block_compile_rows (:569-609) with the row's arm: the block forward
    and backward (sum of y dy) eager, compiled (fullgraph, static) and compiled again; compiled_equals_eager = the gradients
    bit-equal eager / compiled and compiled / repeat, one graph, no graph break; compared = dx and the parameter gradients."""
    from torch._dynamo.utils import counters
    import torch._dynamo.eval_frame as EF
    M = BW.metal()
    sf = seed_fn_of(ci0)
    out, ok = [], True
    for i, (cell, arm) in enumerate(S3.COMP):
        key = S3.fixed_key("T16", "compile", i)
        g, (B, C, K) = cell_dict(cell)
        kv = False
        rec = S3.record_base(key, sf)
        try:
            x, p, info, dy = GC.draw_case(g, B, C, K, kv, "gauss", pos_seed(ci0, key))
            rec["inputs_sha256"] = S3.inputs_sha256(x32cpu(x), p32cpu(p), dy.detach().float().cpu())
            s, r = API.block_shape(M, g), API.run_shape(M, B, C, K)
            ov = arm_ov(cell, arm)
            t = BW.make_tuning(M, s, r, ov)
            pc = set_plan_expect(rec, t, ov, s, r)
            xm, dym = x.float().to(MPS), dy.float().to(MPS)
            pm = {k: (v.float().to(MPS) if v is not None else None) for k, v in p.items()}

            def f(x_, p_, dy_):
                y, _ = M.block_forward(x_, p_, s, r, t, kv_only=kv, saved=True)
                return (y * dy_).sum()
            torch._dynamo.reset()
            gb0 = int(sum(counters["graph_break"].values()))
            fcomp = torch.compile(f, fullgraph=True, dynamic=False)
            res = []
            for fn in (f, fcomp, fcomp):
                xg = xm.clone().requires_grad_(True)
                pg = {k: (v.clone().requires_grad_(True) if v is not None else None) for k, v in pm.items()}
                fn(xg, pg, dym).backward()
                res.append([xg.grad.cpu()] + [pg[n].grad.cpu() for n in PN if pg[n] is not None])
            d1 = [j for j, (a, b) in enumerate(zip(res[0], res[1])) if not F3._beq(a, b)]
            d2 = [j for j, (a, b) in enumerate(zip(res[1], res[2])) if not F3._beq(a, b)]
            graphs = len(EF._debug_get_cache_entry_list(f.__code__))
            gbr = int(sum(counters["graph_break"].values())) - gb0
            eq = not d1 and not d2 and graphs == 1 and gbr == 0
            rec.update(grads_differ_compiled_vs_eager=d1, repeat_differ=d2, graphs=graphs, graph_breaks=gbr,
                       compiled_equals_eager=bool(eq), compared=["dx"] + ["d" + n for n in PN if pm[n] is not None],
                       ok=bool(eq and not pc))
        except Exception as e:  # noqa: BLE001
            F2._err(rec, e)
        out.append(finalize(rec))
        ok &= bool(rec.get("ok"))
        GC.free_mps()
    return {"ok": bool(ok), "records": out, "n": len(out)}


# ---------------------------------------------------------------- T17 (design_T.md T2.3; t2b_rms_bwd part_t17 :716-765's judging)
T17_RUN = S3.T17_RUN                    # (B 3, C 5, K 2), L 2
T17_L = 2


def t17_norm_kw(cell):
    """The model's norm keywords: layernorm (TfmModel's default) at lhid; rmsnorm with the norm bias off at lhid@rms."""
    return {} if S3.CELL_NORMS[cell] == "layernorm" else {"norm": "rmsnorm", "norm_bias": False}


def t17_cfg(cell):
    g, _run = cell_dict(cell)
    return TC.model_cfg(g, T17_RUN[1], layers=T17_L)


def t17_shape(cell):
    """config.BlockShape.from_model of the model T17 builds, built on the meta device (no parameter value drawn; the form of
    step3/z/jdump/scripts/dump_j3.py model_build :343-349)."""
    m = nt.TfmModel(copy.deepcopy(t17_cfg(cell)), device="meta", **t17_norm_kw(cell))
    return CF.BlockShape.from_model(m)


def _sha_t32(h, t):
    if t is None:
        h.update(b"None")
    else:
        h.update(t.detach().cpu().float().contiguous().numpy().astype("<f4", copy=False).tobytes())


def _t17_run(cfg, B, C, K, cand, s, seeds, nkw, hashes=None):
    """t2b_rms_bwd._t17_run (:689-713) with the model's norm keywords nkw; hashes (run 0): one sha256 per generator (the model's
    parameters after init, after rerandomize, the inputs), information (design_T.md T2.7)."""
    sd = [S if s == 0 else TC.pool_seed(S, s) for S in seeds]
    torch.manual_seed(sd[0])
    m64 = nt.TfmModel(cfg, block_backend="torch", **nkw).double()
    if hashes is not None:
        h = hashlib.sha256()
        for _n, v in sorted(m64.state_dict().items()):
            _sha_t32(h, v)
        hashes.append(h.hexdigest())
    TC.rerandomize(m64, torch.Generator().manual_seed(sd[1]))
    if hashes is not None:
        h = hashlib.sha256()
        for _n, v in sorted(m64.state_dict().items()):
            _sha_t32(h, v)
        hashes.append(h.hexdigest())
    g = torch.Generator().manual_seed(sd[2])
    xc = torch.randn(B, 4 * C, generator=g, dtype=torch.float64).float().double()
    xk = None if not cand else torch.randn(B, K, 4, generator=g, dtype=torch.float64).float().double()
    ncand = cfg["outputs"].get("cand", {}).get("n", 1)
    nctx = cfg["outputs"].get("ctx", {}).get("n", 1)
    dyc = torch.randn(B, K, ncand, generator=g, dtype=torch.float64).float().double()
    dyx = torch.randn(B, nctx, generator=g, dtype=torch.float64).float().double()
    if hashes is not None:
        h = hashlib.sha256()
        for v in (xc, xk, dyc, dyx):
            _sha_t32(h, v)
        hashes.append(h.hexdigest())
    o64, g64 = B2b._grads(m64, xc, xk, dyc, dyx)
    mc = copy.deepcopy(m64).float()
    oc, gc_ = B2b._grads(mc, xc.float(), None if xk is None else xk.float(), dyc.float(), dyx.float())
    mm_ = copy.deepcopy(m64).float().to(MPS)
    om, gm = B2b._grads(mm_, xc.float().to(MPS), None if xk is None else xk.float().to(MPS), dyc.float(), dyx.float())
    me = nt.TfmModel(cfg, block_backend="metal", **nkw)
    me.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
    me.to(MPS)
    oe, ge = B2b._grads(me, xc.float().to(MPS), None if xk is None else xk.float().to(MPS), dyc.float(), dyx.float())
    used = me.block_backend_info().get("used")
    del me, mm_
    GC.free_mps()
    return dict(o64, **g64), dict(oe, **ge), [dict(oc, **gc_), dict(om, **gm)], used


def part_t17(ci0):
    """design_T.md T2.3 / T2.7 kind model: Out and every parameter gradient against float64, baselines torch CPU and torch
    MPS, POOL_SEEDS pooled runs (t2b_rms_bwd part_t17's rule); entries = the per-tensor rule dicts, fails_compare = the record's
    fails list (the non-entry items "missing", "present, reference has none", "differs from torch", "block_backend_info used"
    included: no entry explains them, so they read STOP), fails_record [], avail []; path_check of the model's block plan
    (config.BlockShape.from_model, Tuning.default_for at (3, 5, 2), as plan._model_tuning gives a model without metal_tuning)."""
    M = MT
    sf = seed_fn_of(ci0)
    rows, ok = [], True
    B, C, K = T17_RUN
    for cell in S3.T17_CELLS:
        key = S3.t17_key(cell)
        rec = S3.record_base(key, sf)
        rec.update(avail=[], fails_record=[], L=T17_L, B=B, C=C, K=K)
        try:
            shape = t17_shape(cell)
            run = CF.RunShape(B=B, C=C, K=K)
            t = M.Tuning.default_for(shape, run)
            pc = set_plan_expect(rec, t, {}, shape, run)
            cfg = t17_cfg(cell)
            nkw = t17_norm_kw(cell)
            hashes = []
            runs = [_t17_run(cfg, B, C, K, True, s, rec["seeds"], nkw, hashes if s == 0 else None)
                    for s in range(TC.POOL_SEEDS)]
            rec["inputs_sha256"] = hashes
            ref0, c0, b0, used = runs[0]
            ran = any(v is not None and v.numel() for k, v in ref0.items() if k.startswith("out:"))
            nothing = not ran
            rec["info_used"] = used
            fails, worst, wd, entries = [], (0.0, None), {}, {}
            for nm in ref0:
                r = ref0[nm]
                tt = c0.get(nm)
                if r is None:
                    if tt is not None and tt.numel():
                        fails.append(f"{nm}: present, reference has none")
                    continue
                if tt is None:
                    fails.append(f"{nm}: missing")
                    continue
                if TC.pooled(r.numel()):
                    rr = TC.rule_pooled([q[1][nm] for q in runs], [q[0][nm] for q in runs],
                                        [list(zip(("torch_cpu", "torch_mps"), [b[nm] for b in q[2]])) for q in runs], tensor=nm)
                else:
                    rr = TC.rule(tt, r, list(zip(("torch_cpu", "torch_mps"), [b[nm] for b in b0])), tensor=nm)
                entries[nm] = {k: v for k, v in rr.items() if not str(k).startswith("_")}
                wd[nm] = TC.widen_of(rr)
                ratio = TC.ratio_of(rr)
                if ratio > worst[0]:
                    worst = (round(ratio, 4) if ratio != float("inf") else ratio, nm)
                if not rr["ok"]:
                    fails.append(nm)
                    fails.extend(rr["reasons"])
            if nothing:
                for nm in ("out:cand", "out:ctx"):
                    a_, b_ = c0.get(nm), b0[1].get(nm)
                    if (a_ is None) != (b_ is None) or (a_ is not None and not torch.equal(a_, b_)):
                        fails.append(f"{nm}: differs from torch (no block should run)")
            elif used != "metal":
                fails.append(f"block_backend_info used = {used}")
            if pc:
                rec["fails_record"].append(f"path_check: {pc}")
            rec.update(entries=entries, fails_compare=fails, worst=list(worst), no_block=nothing, widen=TC.widen_scan(wd),
                       ok=not fails and not rec["fails_record"])
        except Exception as e:  # noqa: BLE001
            F2._err(rec, e)
        rows.append(finalize(rec))
        ok &= bool(rec.get("ok"))
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- RefCheck (design_T.md T2.3, T2.7 kind refcheck; t2b_rms_bwd
# part_refcheck :885-935's form at lhid (layernorm), RunShape(512, 16, 1), one row per process)
RC_RUN = S3.RC_RUN


def rc_shape_run(M):
    g, _run = cell_dict(S3.RC_CELL)
    return API.block_shape(M, g), CF.RunShape(B=RC_RUN[0], C=RC_RUN[1], K=RC_RUN[2])


def part_refcheck(ci0, rows_sel=None):
    """Rows t_default, t_tiled: check(t) (check_grads inside), judged by t2b_rms_bwd.refcheck_row_verdict without the
    scores_1e4 cases, case counts (12, 12, 2, 2); row tail: check_tail_long(t_default, run) at B 512, judged by its own ok, not
    skipped, 2 cases (tail_row_verdict); the three information rows (t_b0; default + blk_drop_one / blk_start_each with
    nan_fill) report their outcome and decide nothing. TUNE_CHECK_SEED := the seed of (19, 0), TUNE_CHECK_LONG_SEED := the seed
    of (21, 0) (T1.3), each set for the call and restored (_with_attr). inputs_sha256: one sha256 per case RefCheck drew
    (t2b_rms_bwd.wrap_inputs; the seeds of the log never written)."""
    M = MT
    sf = seed_fn_of(ci0)
    shape, run = rc_shape_run(M)
    rows, ok = [], True
    for name in S3.RC_ROWS:
        if rows_sel and name not in rows_sel:
            continue
        key = S3.rc_key(name)
        rec = S3.record_base(key, sf)
        log = []
        try:
            rc = TU.RefCheck(shape, run, grads=True)
            B2b.wrap_inputs(rc, name, log)
            ov = dict(S3.RC_ROW_OVERRIDES[name])
            seed = rec["seeds"][0]
            if name == "tail":
                t = CF.Tuning.default_for(shape, run)
                pc = set_plan_expect(rec, t, ov, shape, run)
                (okc, rep), _sv = B2b._with_attr("TUNE_CHECK_LONG_SEED", seed, lambda: rc.check_tail_long(t, run))
                rep = B2b._jsonable(rep)
                v = B2b.tail_row_verdict(okc, rep)
                if any(str(f).startswith("refused") for f in rep.get("fails", [])):
                    rec["error"] = f"check_tail_long refused: {rep.get('fails')}"        # S2B-26 P4-2: a harness failure
            else:
                t = CF.Tuning.default_for(shape, run, ov)
                pc = set_plan_expect(rec, t, ov, shape, run)
                (okc, rep), _sv = B2b._with_attr("TUNE_CHECK_SEED", seed, lambda: rc.check(t))
                rep = B2b._jsonable(rep)
                v = B2b.refcheck_row_verdict(okc, rep)
                rec["scores_1e4_cases"] = v.get("scores_1e4_cases")
                if name in S3.RC_INFO_ROWS:
                    rec["reports_failure"] = not v["ok"]
                g_ = rep.get("grads") if isinstance(rep.get("grads"), dict) else {}
                if "refused" in rep or "refused" in g_:
                    rec["error"] = f"refused: {rep.get('refused') or g_.get('refused')}"          # S2B-26 P4-2
            rec.update(ok_check=bool(okc), report=rep, verdict=v, inputs_sha256=[e[5] for e in log])
            rec["ok"] = bool(v["ok"] and not pc)
        except Exception as e:  # noqa: BLE001
            F2._err(rec, e)
            rec["inputs_sha256"] = [e_[5] for e_ in log]
        rows.append(finalize(rec))
        if name not in S3.RC_INFO_ROWS:
            ok &= bool(rec.get("ok"))
        GC.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- the dry enumeration (design_T.md T10 round 2; no MPS, no draw)
def dry_specs_bwd(part, cells_sel=None, groups_sel=None, rows_sel=None):
    """[(key, cell, override dict, shape-run maker or None)] of a part, in the run's order, by the parts' own plan functions."""
    out = []
    if part in ("grid", "limits", "limits_run_finite"):
        if part == "grid":
            plan = grid_plan(cells_sel, groups_sel)
        elif part == "limits":
            plan = limits_plan(cells_sel, groups_sel)
        else:
            keys = [k for k in F3.registered_part_keys("T16", part) if F3._sel_ok(cells_sel, k[2])
                    and F3._sel_ok(groups_sel, k[3])]
            plan = F3.group_keys(keys, lambda k: (k[2], k[3]))
        for _b, keys in plan:
            out += [(k, k[2], arm_ov(k[2], k[4]), None) for k in keys]
    elif part == "mutation":
        noop = set()
        for cn, g, B, C, K, kv, rci, bg, gi in mutation_plan(cells_sel, groups_sel):
            for pname, pov in MUT_PATHS:
                for wm in WGRAD_MODES:
                    for mu in (None,) + MUT_BWD + (ONLOAD,):
                        why_na = onload_applies(pname, wm) if mu == ONLOAD else None
                        if why_na is not None:
                            k_na = f"{mu}@{pname}/{wm}"
                            if k_na not in noop and (cn, bg) == NOOP_PAIR:
                                noop.add(k_na)
                                ov = dict(pov, **{"wgrad.mode": wm, "debug.nan_fill": True, "debug.mutation": mu})
                                out.append((S3.key_of("T16", "mutation_rms", g["s3_label"], bg, f"{pname}/{wm}", mu),
                                            g["s3_label"], ov, None))
                            continue
                        ov = dict(pov, **{"wgrad.mode": wm, "debug.nan_fill": True})
                        if mu is not None:
                            ov["debug.mutation"] = mu
                        out.append((S3.key_of("T16", "mutation_rms", g["s3_label"], bg, f"{pname}/{wm}", mu or "control"),
                                    g["s3_label"], ov, None))
    elif part == "mutation_blk":
        for (cell, bg, barm, la), keys in F3.mutation_blk_plan(B6_PLAN, "T16", cells_sel, groups_sel):
            for key in keys:
                ov = arm_ov(cell, la)
                if key[5] != "control":
                    ov["debug.mutation"] = key[5]
                out.append((key, cell, ov, None))
    elif part in ("opcheck", "determinism", "compile"):
        for i, (cell, arm) in enumerate(S3.FIXED_LISTS[("T16", part)]):
            out.append((S3.fixed_key("T16", part, i), cell, arm_ov(cell, arm), None))
    elif part == "model":
        for cell in S3.T17_CELLS:
            out.append((S3.t17_key(cell), cell, {}, "t17"))
    elif part == "refcheck":
        for name in S3.RC_ROWS:
            if rows_sel and name not in rows_sel:
                continue
            out.append((S3.rc_key(name), S3.RC_CELL, dict(S3.RC_ROW_OVERRIDES[name]), "rc"))
    else:
        raise ValueError(f"unknown part {part}")
    return out


def dry_part(specs):
    M = BW.metal()
    recs = []
    for key, cell, ov, form in specs:
        if form == "t17":
            shape = t17_shape(cell)
            run = CF.RunShape(B=T17_RUN[0], C=T17_RUN[1], K=T17_RUN[2])
            recs.append(F3.dry_record(M, key, ov, shape, run, tun=M.Tuning.default_for(shape, run)))
            continue
        if form == "rc":
            shape, run = rc_shape_run(M)
            t = CF.Tuning.default_for(shape, run) if key[4] == "tail" else CF.Tuning.default_for(shape, run, ov)
            recs.append(F3.dry_record(M, key, ov, shape, run, tun=t))
            continue
        g, (B, C, K) = cell_dict(cell)
        shape, run = shape_run(M, g, B, C, K)
        recs.append(F3.dry_record(M, key, ov, shape, run, tun=BW.make_tuning(M, shape, run, ov)))
    return {"ok": all(not r.get("error") for r in recs), "records": recs, "n": len(recs), "dry": True}


# ---------------------------------------------------------------- main (step2b design_T.md T2.4 (j))
PARTS = ("grid", "limits", "limits_run_finite", "mutation", "mutation_blk", "opcheck", "determinism", "compile", "model",
         "refcheck")


def main():
    ap = argparse.ArgumentParser()
    F3.add_common_args(ap, PARTS)
    ap.add_argument("--rc-rows", default="", help="refcheck: only these rows (one per process, design_T.md T2.3)")
    a = ap.parse_args()
    parts, cs, gs, N = F3.check_args(ap, a, PARTS)
    rs = F2._sel(a.rc_rows)
    if rs and [x for x in rs if x not in S3.RC_ROWS]:
        ap.error(f"unknown RefCheck row(s) {[x for x in rs if x not in S3.RC_ROWS]}; known: {list(S3.RC_ROWS)}")
    out_dir = F2.set_roots(a.out)
    B2b.set_suite_defaults()
    res = F3.header(a, "ts3_bwd")
    res.update(rule=GC.RULE + "+strict_ill", kink_rule=GC.KINK_RULE, api=BW.bwd_api_status(), wgrad_modes_run=list(BW.WGRAD_SEL))
    if a.dry:
        fns = {p_: (lambda p_=p_: dry_part(dry_specs_bwd(p_, cs, gs, rs))) for p_ in parts}
    else:
        fns = {"grid": lambda: part_grid(N, cs, gs), "limits": lambda: part_limits(N, cs, gs),
               "limits_run_finite": lambda: part_limits_run_finite(N, cs, gs), "mutation": lambda: part_mutation(N, cs, gs),
               "mutation_blk": lambda: part_mutation_blk(N, cs, gs), "opcheck": lambda: part_opcheck(N),
               "determinism": lambda: part_determinism(N), "compile": lambda: part_compile(N), "model": lambda: part_t17(N),
               "refcheck": lambda: part_refcheck(N, rs)}
    F3.run_parts(res, parts, fns, a.dry)
    res["mps_driver_allocated_max_sampled_GB"] = round(GC.MPS_PEAK[0] / 1e9, 3)
    for pr in res["parts"].values():
        if isinstance(pr, dict) and isinstance(pr.get("records"), list):
            pr["records"] = [json_form(r) for r in pr["records"]]
        if isinstance(pr, dict) and isinstance(pr.get("not_applicable"), dict):
            pr["not_applicable"] = json_form(pr["not_applicable"])
    F2.write_output(res, out_dir, "ts3_bwd" + ("_dry" if a.dry else ""), parts, a.tag)
    return 0


if __name__ == "__main__":
    F2.entry(main)
