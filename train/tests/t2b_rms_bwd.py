"""Step 2b (RMSNorm; runs/metal-tfm/step2b/d/design_T.md T2.3, T2.4, T4): the T16 backward parts and T17's model part of A5 on
RMS_GRID, and the tuner's RefCheck on RMS shapes. Needs MPS (every python process through runs/metal-tfm/gpulock.py). Drivers copy
the pinned loops of tests/t16_metal_bwd.py (part_grid, part_mutation, part_opcheck, part_determinism, part_compile /
block_compile_rows / fit_compile_run) and tests/t17_metal_model.py (_model_run / part_model) with RMS_GRID, the block seeds of
T1.3 and the arms of T2.1; judging by the suite's own GC.reference_set, GC.compare, GC.Pool, metal_candidate, _refs_for,
_unwritten, GC.worst_ratio. Nothing of the pinned suite is edited (S2B-12 C3).

Parts (--part, comma list): grid, mutation, opcheck, determinism, compile, model (T17), refcheck.
--strict-ill and both wgrad modes are the suite defaults (t16_metal_bwd.py pin :1363-1373); set by main.
Seeds, output roots and the exit / error convention: as tests/t2b_rms_fwd.py (T1.3; hard rule 5; T2.4 (j)).
Usage: t2b_rms_bwd.py --rms-ci0 N --out DIR [--part grid,...] [--cases rP_B3,...] [--groups g1,g2] [--tag T]"""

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

sys.path.insert(0, os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402
import nnx_tfm.metal as MT  # noqa: E402
from nnx_tfm.metal import config as CF, defaults as DF  # noqa: E402

TU = sys.modules["nnx_tfm.metal.tune"]
torch.set_num_threads(4)
R = GC.R
MPS = GC.MPS
PN = R.PARAM_NAMES
block_seed = F2.block_seed


# ---------------------------------------------------------------- the backward x~ capture (design_T.md T4 (a))
class GCapture:
    """Wraps nnx_tfm.metal.ops.run_g1 / run_g3 in this process (run_backward calls them by module name); returns the wrapped
    result unchanged and keeps a CPU copy of "xt2" / "xt1" of the first backward after arm()."""

    def __init__(self):
        self.armed, self.got, self.OP = False, {}, None

    def install(self):
        from nnx_tfm.metal import ops as OP
        self.OP, self.g1, self.g3 = OP, OP.run_g1, OP.run_g3
        OP.run_g1, OP.run_g3 = self._w1, self._w3

    def uninstall(self):
        if self.OP is not None:
            self.OP.run_g1, self.OP.run_g3 = self.g1, self.g3
            self.OP = None

    def arm(self):
        self.armed, self.got = True, {}

    def disarm(self):
        self.armed = False
        return self.got

    def _keep(self, r, key):
        if self.armed and key not in self.got and isinstance(r, dict) and torch.is_tensor(r.get(key)):
            self.got[key] = r[key].detach().cpu().clone()

    def _w1(self, *a, **k):
        r = self.g1(*a, **k)
        self._keep(r, "xt2")
        return r

    def _w3(self, *a, **k):
        r = self.g3(*a, **k)
        self._keep(r, "xt1")
        return r


CAP = GCapture()
XT_BWD_ARMS = ("kvar2",)          # T4 (a): among T2.1's arms only kvar2 makes G1 / G3 write x~ (config.g_writes_xt)


def _contract(ov):
    return "fast" if (ov or {}).get("fp_contract") == "fast" else "off"


# ---------------------------------------------------------------- grid (A5; twin of t16b part_grid pin :392-494)
T16_ARMS = ("default", "tiled", "mm", "tiled_mm", "kvar", "kvar2", "tiled_kvar", "default@f", "tiled@f")   # design_T.md T2.1
T16_RELU_ARMS = ("fpfast", "fpfast_recomp@f")          # on relu cells only (T2.1)
T16_CASES = ("rP_B3", "rPb_B3", "rB_B17kv", "rodd1_B7", "rodd1_B7kv", "r13_B5", "rsm_B3", "r7_B4", "rd4096_B2", "rd4096b_B2")
NAN_FILL_TWINS = (("default+nan_fill", {"debug.nan_fill": True}), ("tiled+nan_fill", {"path": "tiled", "debug.nan_fill": True}))


T16_NOT_E126 = ("zero_rows", "wiz/w3")    # groups T16 does not run on eps 2^-126 cells: O-T3 (zero_rows), amendment N (wiz/w3)


def t16_groups(g):
    """Every RMS_GROUPS entry but tiny_rows (T15 only); zero_rows only on cells with eps >= 1e-5 (T1.5 (d), S2B-21 O-T3); wiz/w3
    not on the eps 2^-126 cells either (amendment N, decisions.md S2B-76; registration_2b_add3.md: the same cause as O-T3)."""
    return [gr for gr in TC.RMS_GROUPS if gr != "tiny_rows" and (gr not in T16_NOT_E126 or g["eps"] != TC.RMS_E126)]


def t16_arms(g, C, K):
    named = dict(BW.tunings_bwd(g, C, K, False))      # the override dict of a base group (special=False), T2.1
    names = list(T16_ARMS) + (list(T16_RELU_ARMS) if g["ffn"] == "relu" else [])
    return [(a, dict(named[a])) for a in names]


def grid_plan(cases_sel=None, groups_sel=None):
    out = []
    for cn in T16_CASES:
        if cases_sel and cn not in cases_sel:
            continue
        g, B, C, K, kv = F2.rms_case(cn)
        rci = TC.rms_case_index(g, B, C, K, kv)
        groups = [(TC.RMS_GROUPS.index(gr), gr, F2.is_info(gr) or F2.is_info_r(gr, g["name"])) for gr in t16_groups(g)
                  if not groups_sel or gr in groups_sel]
        out.append((cn, g, B, C, K, kv, rci, groups, t16_arms(g, C, K)))
    return out


def part_grid(ci0, cases_sel=None, groups_sel=None):
    M = BW.metal()
    recs, ok = [], True
    CAP.install()
    try:
        for cn, g, B, C, K, kv, rci, groups, arms in grid_plan(cases_sel, groups_sel):
            eps = g["eps"]
            for gi, bg, info in groups:
                seed = block_seed(ci0, rci, gi)
                x, p, inf_, dy = GC.draw_case(g, B, C, K, kv, bg, seed)
                p32 = F2._p32cpu(p)
                refs = {}
                Rf, base, pool = BW._refs_for(refs, None, g, B, C, K, kv, x, p, bg, dy, seed)
                keep = GC.nan_keep(inf_, B, C, K, kv)
                for tname, ov in arms:
                    rec = {"case": g["name"], "case_name": cn, "B": B, "C": C, "K": K, "kv_only": kv, "group": bg, "tuning": tname,
                           "seed": seed, "rci": rci, "info": info}
                    try:
                        Rf, base, pool = BW._refs_for(refs, ov, g, B, C, K, kv, x, p, bg, dy, seed)
                        rec["blocked_attn"] = list(Rf["_attn"])
                        via = "functional" if tname.endswith("@f") else "autograd"
                        cf, t, (cok, reason, path) = BW.metal_candidate(M, g, B, C, K, kv, ov, via=via)
                        rec["path"] = path
                        if not cok:
                            raise RuntimeError(f"check refused: {reason}")
                        CAP.arm()
                        try:
                            c = cf(x, p, dy)
                        finally:
                            cap = CAP.disarm()
                        a7 = F2.a7_forward(x, p32, c, eps, _contract(ov))
                        if tname in XT_BWD_ARMS:
                            a7.update(F2.a7_backward(x, p32, c, cap))
                        rec["a7"] = a7
                        avail = tuple(n for n in GC.INTER if n in c)
                        if (ov or {}).get("debug.nan_fill"):
                            rec["nan_fill"] = True
                            rec["unwritten"] = BW._unwritten(c, Rf)
                        fails, met = GC.compare(c, Rf, base, bg, keep=keep, extra=pool.runner(cf), avail=avail)
                        if rec.get("unwritten"):
                            fails.append(f"unwritten elements (nan_fill): {rec['unwritten']}")
                        for k_ in ("_relu_kinks", "_relu_kinks_pooled", "_relu_kinks_base"):
                            if met.get(k_):
                                rec[k_[1:]] = met[k_]
                        if met.get("_relu_kink_guards"):
                            rec["relu_kink_guards"] = [round(k["guard"], 9) for k in met["_relu_kink_guards"]]
                        rec["widen"] = TC.widen_scan(met)
                        if met.get("_g2conf") is not None:
                            rec["g2conf"] = met["_g2conf"]
                        rec.update(avail=list(avail), fails=fails, worst=GC.worst_ratio(met),
                                   metrics={k: v for k, v in met.items() if isinstance(v, dict) and (not v.get("ok", True)
                                                                                                      or not v.get("e2e", {}).get("ok", True))})
                        if kv and "dqkv" in avail:
                            E = g["H"] * g["dh"]
                            dq = c["dqkv"][:B * C, :E]
                            if dq.numel() and not bool((dq == 0).all()):
                                fails.append("kv_only: context rows' dq not 0")
                        if tname.endswith("@f"):
                            ca = BW.metal_candidate(M, g, B, C, K, kv, ov)[0](x, p, dy)
                            diff = [k for k in GC.GRADS if ca.get(k) is not None
                                    and not (c.get(k) is not None and ca[k].shape == c[k].shape
                                             and torch.equal(ca[k].contiguous().view(torch.int32), c[k].contiguous().view(torch.int32)))]
                            rec["functional_vs_autograd_bits_differ"] = diff
                            if diff:
                                fails.append(f"functional != autograd: {diff}")
                        rec["ok"] = not fails
                    except API.ApiMissing:
                        raise
                    except Exception as e:  # noqa: BLE001
                        F2._err(rec, e)
                    recs.append(rec)
                    ok &= bool(rec["ok"]) or info
                    GC.free_mps()
                if bg in F2.NAN_FILL_GROUPS:
                    for tname, ov in NAN_FILL_TWINS:
                        rec = {"case": g["name"], "case_name": cn, "B": B, "kv_only": kv, "group": bg, "tuning": tname, "seed": seed,
                               "rci": rci, "info": info}
                        try:
                            cf, t, (cok, reason, path) = BW.metal_candidate(M, g, B, C, K, kv, ov)
                            if not cok:
                                raise RuntimeError(f"check refused: {reason}")
                            c = cf(x, p, dy)
                            unwritten = {k: int((~torch.isfinite(c[k])).sum()) for k in GC.GRADS + GC.INTER
                                         if torch.is_tensor(c.get(k)) and c[k].numel() and not bool(torch.isfinite(c[k]).all())}
                            rec.update(path=path, unwritten=unwritten, ok=not unwritten,
                                       a7=F2.a7_forward(x, p32, c, eps, _contract(ov)))
                        except Exception as e:  # noqa: BLE001
                            F2._err(rec, e)
                        recs.append(rec)
                        ok &= bool(rec["ok"])
                del Rf, base, pool, refs
                GC.free_mps()
    finally:
        CAP.uninstall()
    return {"ok": bool(ok), "records": recs, "n": len(recs)}


# ---------------------------------------------------------------- mutation (A6; twin of t16b part_mutation pin :628-691)
MUT_CASES = ("rP_B3", "rPb_B3", "rB_B17kv", "rodd1_B7", "r13_B5", "rsm_B3", "rd4096b_B2")         # design_T.md T2.3
MUT_GROUPS = ("gauss/w1", "gauss/w1+dyc", "const_rows", "scale_1e-3", "offset_1e4", "zero_rows")
MUT_BWD = ("rms_bwd_mean_g", "rms_bwd_no_mean_gxh")
ONLOAD = "rms_onload_no_gain"
NOOP_PAIR = (MUT_CASES[0], MUT_GROUPS[0])         # design_T.md T2.3: the no-op check's (case, group), "first case x group"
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
        if cases_sel and cn not in cases_sel:
            continue
        g, B, C, K, kv = F2.rms_case(cn)
        rci = TC.rms_case_index(g, B, C, K, kv)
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
                            nrec = {"noop": True, "mutation": mu, "path": pname, "wgrad": wm, "variant": f"{pname}/{wm}",
                                    "reason": why_na, "case": g["name"], "case_name": cn, "group": bg, "seed": seed, "info": False}
                            try:
                                base_ov = dict(pov, **{"wgrad.mode": wm, "debug.nan_fill": True})
                                c0 = BW.metal_candidate(M, g, B, C, K, kv, base_ov)[0](x, p, dy)
                                c1 = BW.metal_candidate(M, g, B, C, K, kv, dict(base_ov, **{"debug.mutation": mu}))[0](x, p, dy)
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
                    rec = {"case": g["name"], "case_name": cn, "rci": rci, "seed": seed, "group": bg, "mutation": mu or "control",
                           "control": mu is None, "path": pname, "wgrad": wm, "variant": f"{pname}/{wm}",
                           "info": F2.is_info_r(bg, g["name"])}
                    via = "functional" if (BW.STRICT_ILL and GC.ill(bg)) else "autograd"     # verify F3 (2), --strict-ill
                    rec["via"] = via
                    try:
                        rov = dict(pov, **{"wgrad.mode": wm})
                        Rf, base, pool = BW._refs_for(refs, rov, g, B, C, K, kv, x, p, bg, dy, seed)
                        ov = dict(pov, **{"wgrad.mode": wm, "debug.nan_fill": True})
                        if mu is not None:
                            ov["debug.mutation"] = mu
                        cf, t, (cok, reason, path) = BW.metal_candidate(M, g, B, C, K, kv, ov, via=via)
                        if not cok:
                            raise RuntimeError(f"check refused: {reason}")
                        c = cf(x, p, dy)
                        avail = tuple(n for n in GC.INTER if n in c)
                        fails, met = GC.compare(c, Rf, base, bg, extra=pool.runner(cf), avail=avail, stop_on_fail=mu is not None)
                        unwritten = BW._unwritten(c, Rf)
                        rec.update(fails=fails[:12], n_fails=len(fails), unwritten=unwritten, widen=TC.widen_scan(met),
                                   worst=GC.worst_ratio(met))
                        if mu is None:
                            rec["ok"] = not fails and not unwritten
                        else:
                            rec["caught"] = bool(fails)
                    except Exception as e:  # noqa: BLE001
                        F2._err(rec, e)
                        if mu is not None:
                            rec["caught"] = None
                    rows.append(rec)
                    if mu is None:
                        ok &= bool(rec.get("ok"))
        GC.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows), "not_applicable": noop}


# ---------------------------------------------------------------- opcheck (twin of t16b part_opcheck pin :701-786)
OPCHECK_ROWS = (("rP", 3, 22, 1, False), ("rPb", 3, 22, 1, False), ("rodd1", 7, 9, 3, False), ("rB", 3, 14, 1, True))


def part_opcheck(ci0):
    M = BW.metal()
    from nnx_tfm.metal import ops as OP
    rows = []
    have_bwd = hasattr(torch.ops.nnx_tfm_metal, "block_bwd")
    for i, (cell, B, C, K, kv) in enumerate(OPCHECK_ROWS):
        g = TC.RMS_GRID_BY_NAME[cell]
        seed = block_seed(ci0, F2.SLOT_FIXED, F2.FIXED_GI["t16_opcheck"] + i)
        rec = {"case": cell, "B": B, "kv_only": kv, "seed": seed, "row": i, "info": False}
        try:
            gen = torch.Generator().manual_seed(seed)
            shape_d = TC.shape_dict(g)
            x = TC.gen_x("gauss", B * (C + K), g["d"], gen).float().to(MPS)
            p = GC.to(TC.gen_params(shape_d, 1.0, gen), torch.float32, MPS)
            s, r = API.block_shape(M, g), API.run_shape(M, B, C, K)
            t = API.tuning(M, s, r)
            key = M.plan_key(s, r, t)
            ws = MT.norm_params([p[n] for n in PN], s, x)          # S2B-1 (5): 0-element ln biases with the bias off
            rec["ln_b_numel_in"] = [int(ws[PN.index("ln1_b")].numel()), int(ws[PN.index("ln2_b")].numel())]
            xg = x.clone().requires_grad_(True)
            wg = [w.clone().requires_grad_(True) if w is not None else None for w in ws]
            args = (xg, *wg, B, C, K, key, kv)
            res = {}
            for opn, a in (("block_fwd_train", args), ("block_fwd_infer", (x, *ws, B, C, K, key, kv))):
                try:
                    torch.library.opcheck(getattr(torch.ops.nnx_tfm_metal, opn).default, a, test_utils=BW.OPCHECK_UTILS)
                    res[opn] = "ok"
                except Exception as e:  # noqa: BLE001  pin :726-727; + the record's "error" (T2.4 (j) item 4)
                    res[opn] = repr(e)[:500]
                    rec["error"] = f"opcheck {opn}: " + repr(e)[:400]
            yo = OP.block_fwd_train(xg, *wg, B, C, K, key, kv)[0]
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
                out = OP.block_fwd_train(xg, *wg, B, C, K, key, kv)
                rec["saved_requires_grad"] = [bool(o.requires_grad) for o in out[1:]]
                try:
                    out[0].backward(torch.randn_like(out[0]))
                    rec["backward"] = "ran"
                except NotImplementedError as e:  # pin :747-751; P4-2: the record's "error" as well
                    rec["backward"] = "NotImplementedError: " + str(e)[:120]
                    rec["error"] = "backward: NotImplementedError: " + str(e)[:200]
            finally:
                OP.block_fwd_train._backward_fn = orig
            rec["grads_seen_by_backward"] = seen.get("grads")
            saved_none = seen.get("grads") is not None and all(gg is None for gg in seen["grads"][1:])
            if have_bwd:
                op = torch.ops.nnx_tfm_metal.block_bwd.default
                with torch.no_grad():
                    fo = OP.block_fwd_train(x, *ws, B, C, K, key, kv)
                vals = dict(zip(("y",) + R.SAVED_NAMES, fo))
                vals.update(dict(zip(PN, ws)), x=x, dy=torch.randn_like(fo[0]), B=B, C=C, K=K, key=key, kv_only=kv)
                bargs = []
                for arg in op._schema.arguments:
                    if arg.name not in vals:
                        raise API.ApiMissing(f"block_bwd argument {arg.name!r} not matched (B2)")
                    bargs.append(vals[arg.name])
                try:
                    torch.library.opcheck(op, tuple(bargs), test_utils=BW.OPCHECK_UTILS)
                    res["block_bwd"] = "ok"
                except Exception as e:  # noqa: BLE001  pin :770-771; + the record's "error"
                    res["block_bwd"] = repr(e)[:500]
                    rec["error"] = "opcheck block_bwd: " + repr(e)[:400]
            else:
                res["block_bwd"] = "missing (op not registered)"
                rec["error"] = "block_bwd op missing"
            rec["opcheck"] = res
            rec["ok"] = (all(v == "ok" for v in res.values()) and not any(rec["saved_requires_grad"]) and saved_none
                         and rec.get("backward") == "ran")
        except API.ApiMissing:
            raise
        except Exception as e:  # noqa: BLE001
            F2._err(rec, e)
        rows.append(rec)
        GC.free_mps()
    return {"ok": all(r["ok"] for r in rows), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- determinism (twin of t16b part_determinism pin :1003-1037)
DET_ROWS = (("rP", 1024, 22, 1, False), ("rB", 1024, 14, 1, True), ("rsm", 3, 4, 2, False), ("rodd1", 7, 9, 3, False),
            ("rd4096", 2, 3, 1, False))


def det_arms():
    return (("default", {}), ("tiled", {"path": "tiled"}), ("mm", {"wgrad.mode": "mm"}), ("kvar", dict(BW.KVAR)),
            ("tiled_kvar2", dict(BW.KVAR2, path="tiled")))


def part_determinism(ci0):
    M = BW.metal()
    rows, ok = [], True
    for i, (cell, B, C, K, kv) in enumerate(DET_ROWS):
        g = TC.RMS_GRID_BY_NAME[cell]
        seed = block_seed(ci0, F2.SLOT_FIXED, F2.FIXED_GI["t16_det"] + i)
        x, p, info, dy = GC.draw_case(g, B, C, K, kv, "gauss", seed)
        for tname, ov in det_arms():
            rec = {"case": cell, "B": B, "kv_only": kv, "tuning": tname, "seed": seed, "row": i, "info": False}
            try:
                cf, t, chk = BW.metal_candidate(M, g, B, C, K, kv, ov)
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
                diff = [k for k in keys for o in outs[1:] if not (k in o and torch.equal(o[k].view(torch.int32) if o[k].dtype == torch.float32 else o[k],
                                                                                         outs[0][k].view(torch.int32) if outs[0][k].dtype == torch.float32 else outs[0][k]))]
                rec.update(bitwise_equal_4_runs_incl_nan_fill=not diff, differing=sorted(set(diff)), compared=keys, ok=not diff)
            except Exception as e:  # noqa: BLE001
                F2._err(rec, e)
            rows.append(rec)
            ok &= bool(rec["ok"])
            GC.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- compile (twin of t16b part_compile / block_compile_rows /
# fit_compile_run pin :1080-1272): block rows, the RMS model under torch.compile (judged by the pinned part's rule, S2B-40), fit
BLOCK_COMPILE_ROWS = (("r13", 5, 2, 3, False, None), ("rodd1", 7, 9, 3, True, None), ("rP", 3, 22, 0, False, None),
                      ("rP", 2, 22, 1, False, {"path": "tiled"}), ("rPb", 3, 22, 1, False, {"wgrad.mode": "mm"}))
MODEL_COMPILE = ("rP", False)      # RMS P L 2, bias off


def _fixed(ci0, part, i=0):
    return block_seed(ci0, F2.SLOT_FIXED, F2.FIXED_GI[part] + i)


def model_compile_row(ci0):
    from torch._dynamo.utils import counters
    import torch._dynamo.eval_frame as EF
    G = TC.RMS_GRID_BY_NAME
    cell, nb = MODEL_COMPILE
    C, K, B, B2 = 22, 3, 64, 37
    seeds = [_fixed(ci0, "t16_model_compile", k) for k in range(3)]
    rec = {"case": f"{cell} L2 (norm_bias {nb})", "steps": [], "baselines": ["torch_cpu_f32", "torch_mps_f32"], "seeds": seeds,
           "info": False}
    ok = True
    keep = {}
    try:
        cfg = TC.model_cfg(G[cell], C, layers=2)
        torch.manual_seed(seeds[0])
        m64 = nt.TfmModel(cfg, norm="rmsnorm", norm_bias=nb).double()
        TC.rerandomize(m64, torch.Generator().manual_seed(seeds[1]))
        me = nt.TfmModel(cfg, block_backend="metal", norm="rmsnorm", norm_bias=nb)
        me.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
        me.to(MPS)
        mc = copy.deepcopy(me)
        mt_cpu = nt.TfmModel(cfg, norm="rmsnorm", norm_bias=nb)
        mt_mps = nt.TfmModel(cfg, block_backend="torch", norm="rmsnorm", norm_bias=nb).to(MPS)
        gen = torch.Generator().manual_seed(seeds[2])

        def step_fn(model, xc, xk, w):
            o = model(xc, xk)
            return (o.cand * w).sum()
        torch._dynamo.reset()
        gb0 = int(sum(counters["graph_break"].values()))
        fc = torch.compile(step_fn, fullgraph=True, dynamic=False)
        with torch._dynamo.config.patch(recompile_limit=1, fail_on_recompile_limit_hit=True):
            for st in range(BW.COMPILE_STEPS):
                if st == 2:
                    with torch.no_grad():
                        xv, kv_ = BW._toy(cfg, B2, C, K, gen)
                        mc(xv.to(MPS), kv_.to(MPS))
                xc, xk = BW._toy(cfg, B, C, K, gen)
                w = torch.randn(B, K, cfg["outputs"]["cand"]["n"], generator=gen)
                for m in (me, mc):
                    m.zero_grad(set_to_none=True)
                le = step_fn(me, xc.to(MPS), xk.to(MPS), w.to(MPS))
                le.backward()
                lc = fc(mc, xc.to(MPS), xk.to(MPS), w.to(MPS))
                lc.backward()
                sd = {k: v.detach().cpu() for k, v in me.state_dict().items()}
                m64.load_state_dict({k: v.double() for k, v in sd.items()})
                mt_cpu.load_state_dict(sd)
                mt_mps.load_state_dict(sd)
                for m in (m64, mt_cpu, mt_mps):
                    m.zero_grad(set_to_none=True)
                step_fn(m64, xc.double(), xk.double(), w.double()).backward()
                step_fn(mt_cpu, xc, xk, w).backward()
                step_fn(mt_mps, xc.to(MPS), xk.to(MPS), w.to(MPS)).backward()
                fails, worst, eqbits, stepw = [], 0.0, 0, {}
                for (n, pe), (_, pc), (_, p6), (_, pb1), (_, pb2) in zip(me.named_parameters(), mc.named_parameters(),
                                                                        m64.named_parameters(), mt_cpu.named_parameters(),
                                                                        mt_mps.named_parameters()):
                    if p6.grad is None:
                        continue
                    ge, gc_ = pe.grad.cpu(), pc.grad.cpu()
                    eqbits += int(torch.equal(ge, gc_))
                    bl = [("torch_cpu", pb1.grad.cpu()), ("torch_mps", pb2.grad.cpu())]
                    if TC.pooled(p6.grad.numel()):
                        keep.setdefault(n, []).append((gc_, p6.grad.clone(), bl))
                        continue
                    rr = TC.rule(gc_, p6.grad, bl, tensor=n)
                    stepw[n] = TC.widen_of(rr)
                    worst = max(worst, TC.ratio_of(rr), TC.ratio_of(rr, "e2", "bound2"))
                    if not rr["ok"]:
                        fails.append(n)
                        fails.extend(rr["reasons"])
                with torch.no_grad():
                    for pe, pc in zip(me.parameters(), mc.parameters()):
                        if pe.grad is not None:
                            pe.add_(pe.grad, alpha=-1e-3)
                            pc.copy_(pe)
                rec["steps"].append({"step": st + 1, "fails": fails, "worst": round(worst, 4),
                                     "params_bit_equal_compiled_vs_eager (report)": eqbits, "widen": TC.widen_scan(stepw)})
                ok &= not fails
        pf, pw, pwd = [], 0.0, {}
        for n, lst in keep.items():
            rr = TC.rule_pooled([a for a, _, _ in lst], [b for _, b, _ in lst], [c for _, _, c in lst], tensor=n)
            pwd[n] = TC.widen_of(rr)
            pw = max(pw, TC.ratio_of(rr))
            if not rr["ok"]:
                pf.append(n)
                pf.extend(rr["reasons"])
        rec["pooled"] = {"n_tensors": len(keep), "fails": pf, "worst": round(pw, 4), "widen": TC.widen_scan(pwd)}
        ok &= not pf
        graphs = len(EF._debug_get_cache_entry_list(step_fn.__code__))
        rec.update(graphs=graphs, recompiles=max(0, graphs - 1), graph_breaks=int(sum(counters["graph_break"].values())) - gb0,
                   used=me.block_backend_info().get("used"))
        ok &= rec["graphs"] == 1 and rec["graph_breaks"] == 0
        rec["ok"] = bool(ok)
    except Exception as e:  # noqa: BLE001
        F2._err(rec, e)
    return rec


def block_compile_rows(ci0):
    from torch._dynamo.utils import counters
    import torch._dynamo.eval_frame as EF
    M = BW.metal()
    out = []
    for i, (cell, B, C, K, kv, ov) in enumerate(BLOCK_COMPILE_ROWS):
        seed = _fixed(ci0, "t16_block_compile", i)
        rec = {"case": f"block compile {cell}{B} C{C} K{K}" + (" kv_only" if kv else ""), "ov": ov, "seed": seed, "row": i,
               "info": False}
        try:
            g = TC.RMS_GRID_BY_NAME[cell]
            x, p, info, dy = GC.draw_case(g, B, C, K, kv, "gauss", seed)
            s, r = API.block_shape(M, g), API.run_shape(M, B, C, K)
            t = BW.make_tuning(M, s, r, ov)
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
            bits = lambda a, b: torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))  # noqa: E731
            d1 = [j for j, (a, b) in enumerate(zip(res[0], res[1])) if not bits(a, b)]
            d2 = [j for j, (a, b) in enumerate(zip(res[1], res[2])) if not bits(a, b)]
            graphs = len(EF._debug_get_cache_entry_list(f.__code__))
            gbr = int(sum(counters["graph_break"].values())) - gb0
            rec.update(grads_differ_compiled_vs_eager=d1, repeat_differ=d2, graphs=graphs, graph_breaks=gbr, n_grads=len(res[0]),
                       ok=not d1 and not d2 and graphs == 1 and gbr == 0)
        except Exception as e:  # noqa: BLE001
            F2._err(rec, e)
        out.append(rec)
        GC.free_mps()
    return out


def fit_compile_run(ci0):
    from nnx_tfm import fit as FT
    import tempfile
    G = TC.RMS_GRID_BY_NAME
    C, K = 22, 3
    seeds = [_fixed(ci0, "t16_fit_compile", k) for k in range(3)]
    rec = {"case": "fit compile=True + validation (rP, norm_bias off)", "seeds": seeds, "info": False}
    try:
        cfg = TC.model_cfg(G["rP"], C, layers=2, n_cand=1)
        gen = torch.Generator().manual_seed(seeds[0])
        n = 64 * 20 + 100
        xc, xk = torch.randn(n, 4 * C, generator=gen), torch.randn(n, K, 4, generator=gen)
        w = torch.randn(4, generator=gen)
        y = ((xk * w).sum(-1) + 0.3 * (xc[:, :4] * w).sum(-1, keepdim=True)).argmax(-1)
        data = {"xc": xc, "xk": xk, "y": y}
        tr_d, va_d = {k: v[100:] for k, v in data.items()}, {k: v[:100] for k, v in data.items()}

        def loss(m, b):
            s = m(b["xc"], b["xk"]).cand[..., 0]
            return FT.cand_softmax_ce(s, b["y"])
        torch.manual_seed(seeds[1])
        m = nt.TfmModel(cfg, block_backend="metal", norm="rmsnorm", norm_bias=False).to(MPS)
        m.metal_prepare(64, C, K, train=True)
        root = GC.FIT_ROOT
        os.makedirs(root, exist_ok=True)
        rd = tempfile.mkdtemp(prefix="t2b_fit_", dir=root)
        tr = FT.Trainer(m, loss, tr_d, va_d, run_dir=os.path.join(rd, "run"),
                        config={"batch_size": 64, "epochs": 1, "compile": True, "log_every": 10, "export": None,
                                "seed": seeds[2]}, device="mps", echo=False)
        tr.fit()
        st = tr.compile_stats()
        info = m.block_backend_info()
        rec.update(compile_stats={k: st[k] for k in ("graphs", "recompiles", "graph_breaks")}, used=info.get("used"),
                   val=tr.val_history[-1]["loss"] if tr.val_history else None, run_dir=rd,
                   ok=st["recompiles"] == 0 and st["graph_breaks"] == 0 and info.get("used") == "metal")
    except Exception as e:  # noqa: BLE001
        F2._err(rec, e)
    return rec


def part_compile(ci0):
    rows = block_compile_rows(ci0)
    rows.append(model_compile_row(ci0))
    rows.append(fit_compile_run(ci0))
    return {"ok": all(r["ok"] for r in rows), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- T17 model (twin of t17 _model_run / part_model pin :83-177)
T17_ROWS = [  # (label, RMS_GRID cell, C, K, B, L, model_cfg kwargs); each bias off, then on: rows j = 6..13 of slot 15 (T2.3 (a))
    ("P_L2", "rP", 22, 1, 64, 2, {}), ("B_L2", "rB", 14, 1, 64, 2, {"pooled": False}),
    ("P_K0_L2", "rP", 22, 0, 9, 2, {}), ("B_K0_L2", "rB", 14, 0, 9, 2, {"pooled": False})]
T17_J0 = len(F2.MODEL_ROWS)        # T15's model rows are j = 0..5


def t17_plan():
    out = []
    for label, cell, C, K, B, L, kw in T17_ROWS:
        for nb in (False, True):
            out.append((T17_J0 + len(out), label, cell, C, K, B, L, kw, nb))
    return out


def _grads(m, xc, xk, dyc, dyx):
    m.zero_grad(set_to_none=True)
    o = m(xc, xk)
    loss = 0
    if o.cand is not None and o.cand.numel():
        loss = loss + (o.cand * dyc.to(o.cand)).sum()
    if o.ctx is not None:
        loss = loss + (o.ctx * dyx.to(o.ctx)).sum()
    if torch.is_tensor(loss) and loss.requires_grad:
        loss.backward()
    outs = {"out:cand": None if o.cand is None else o.cand.detach().cpu(), "out:ctx": None if o.ctx is None else o.ctx.detach().cpu()}
    gr = {f"grad:{n}": (p.grad.detach().cpu() if p.grad is not None else None) for n, p in m.named_parameters()}
    return outs, gr


def _t17_run(cfg, B, C, K, cand, s, seeds, nb):
    sd = [S if s == 0 else TC.pool_seed(S, s) for S in seeds]
    torch.manual_seed(sd[0])
    m64 = nt.TfmModel(cfg, block_backend="torch", norm="rmsnorm", norm_bias=nb).double()
    TC.rerandomize(m64, torch.Generator().manual_seed(sd[1]))
    g = torch.Generator().manual_seed(sd[2])
    xc = torch.randn(B, 4 * C, generator=g, dtype=torch.float64).float().double()
    xk = None if not cand else torch.randn(B, K, 4, generator=g, dtype=torch.float64).float().double()
    ncand = cfg["outputs"].get("cand", {}).get("n", 1)
    nctx = cfg["outputs"].get("ctx", {}).get("n", 1)
    dyc = torch.randn(B, K, ncand, generator=g, dtype=torch.float64).float().double()
    dyx = torch.randn(B, nctx, generator=g, dtype=torch.float64).float().double()
    o64, g64 = _grads(m64, xc, xk, dyc, dyx)
    mc = copy.deepcopy(m64).float()
    oc, gc_ = _grads(mc, xc.float(), None if xk is None else xk.float(), dyc.float(), dyx.float())
    mm_ = copy.deepcopy(m64).float().to(MPS)
    om, gm = _grads(mm_, xc.float().to(MPS), None if xk is None else xk.float().to(MPS), dyc.float(), dyx.float())
    me = nt.TfmModel(cfg, block_backend="metal", norm="rmsnorm", norm_bias=nb)
    me.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
    me.to(MPS)
    oe, ge = _grads(me, xc.float().to(MPS), None if xk is None else xk.float().to(MPS), dyc.float(), dyx.float())
    used = me.block_backend_info().get("used")
    del me, mm_
    GC.free_mps()
    return dict(o64, **g64), dict(oe, **ge), [dict(oc, **gc_), dict(om, **gm)], used


def part_t17(ci0):
    G = TC.RMS_GRID_BY_NAME
    rows, ok = [], True
    for j, label, cell, C, K, B, L, kw, nb in t17_plan():
        seeds = F2.model_seeds(ci0, j)
        rec = {"case": label, "cell": cell, "C": C, "K": K, "B": B, "L": L, "norm_bias": nb, "row": j, "seeds": seeds, "info": False}
        try:
            cfg = TC.model_cfg(G[cell], C, layers=L, **kw)
            cand = kw.get("cand", True)
            runs = [_t17_run(cfg, B, C, K, cand, s, seeds, nb) for s in range(TC.POOL_SEEDS)]
            ref0, c0, b0, used = runs[0]
            ran = any(v is not None and v.numel() for k, v in ref0.items() if k.startswith("out:"))
            nothing = not ran or (cell == "rB" and K == 0)
            rec["info_used"] = used
            fails, worst, wd = [], (0.0, None), {}
            for nm in ref0:
                r = ref0[nm]
                t = c0.get(nm)
                if r is None:
                    if t is not None and t.numel():
                        fails.append(f"{nm}: present, reference has none")
                    continue
                if t is None:
                    fails.append(f"{nm}: missing")
                    continue
                if TC.pooled(r.numel()):
                    rr = TC.rule_pooled([q[1][nm] for q in runs], [q[0][nm] for q in runs],
                                        [list(zip(("torch_cpu", "torch_mps"), [b[nm] for b in q[2]])) for q in runs], tensor=nm)
                else:
                    rr = TC.rule(t, r, list(zip(("torch_cpu", "torch_mps"), [b[nm] for b in b0])), tensor=nm)
                wd[nm] = TC.widen_of(rr)
                ratio = TC.ratio_of(rr)
                if ratio > worst[0]:
                    worst = (round(ratio, 4) if ratio != float("inf") else ratio, nm)
                if not rr["ok"]:
                    fails.append(nm)
                    fails.extend(rr["reasons"])
            if nothing:
                for nm in ("out:cand", "out:ctx"):
                    a, b_ = c0.get(nm), b0[1].get(nm)
                    if (a is None) != (b_ is None) or (a is not None and not torch.equal(a, b_)):
                        fails.append(f"{nm}: differs from torch (no block should run)")
            elif used != "metal":
                fails.append(f"block_backend_info used = {used}")
            rec.update(fails=fails, worst=list(worst), no_block=nothing, ok=not fails, widen=TC.widen_scan(wd))
        except Exception as e:  # noqa: BLE001
            F2._err(rec, e)
        rows.append(rec)
        ok &= bool(rec["ok"])
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- RefCheck (design_T.md T2.3, T2.4 (h); S2B-18 N3, S2B-21 O-T5,
# S2B-23 reading (a), S2B-26 P4-2)
REFCHECK_INFO_GROUPS = ("scores_1e4",)      # S2B-23: information inside a RefCheck row (defaults.TUNE_CHECK_SMALL_GROUPS, pin :225)
RC_CASES = (12, 12, 2, 2)                   # judged cases of check, of check_grads; scores_1e4 cases of check, of check_grads
                                            # (runs B 64 x 2 groups + B 3 x 4 groups, x kv_only False / True; + B 3 scores_1e4 x 2)
RC_RUN = {"rP": (64, 22, 1), "rodd1": (64, 9, 3)}       # the pinned model: t16_tuner_bwd.py part_taillong pin :252-253
RC_TAIL_RUN = (1024, 22, 1)
RC_INFO_ROWS = (("rP", "rms_bias_added"), ("rP", "rms_bwd_no_mean_gxh"), ("rodd1", "rms_bias_dropped"),
                ("rodd1", "rms_bwd_no_mean_gxh"))
RC_TAIL_CASES = 2


def refcheck_row_verdict(ok_check, rep):
    """A RefCheck row (rows 1-4 and the information rows) judged from its report's own cases without the scores_1e4 cases."""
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


def tail_row_verdict(ok_tail, rep):
    """Row 5 (check_tail_long): its own ok, not skipped, RC_TAIL_CASES cases (T2.4 (h))."""
    why = []
    if not ok_tail or not rep.get("ok"):
        why.append("check_tail_long not ok")
    if "skipped" in rep:
        why.append("skipped")
    if len(rep.get("cases") or []) != RC_TAIL_CASES:
        why.append(f"case count {len(rep.get('cases') or [])}")
    return {"ok": not why, "why": why}


def _sha_t(h, t):
    if t is None:
        h.update(b"None")
    else:
        h.update(t.detach().cpu().double().contiguous().numpy().tobytes())


def wrap_inputs(rc, name, log):
    """S2B-21 O-T5: an instance attribute shadowing RefCheck._inputs (tune.py untouched): returns the wrapped call's (x, p)
    unchanged and appends [seed, group, B, C, K, sha256 over the float64 bytes of x and of p[n] for n in PARAM_NAMES]."""
    orig = rc._inputs

    def wrapped(r, gname, scale, seed):
        x, p = orig(r, gname, scale, seed)
        h = hashlib.sha256()
        _sha_t(h, x)
        for n in PN:
            _sha_t(h, p.get(n))
        log.append([int(seed), gname, int(r.B), int(r.C), int(r.K), h.hexdigest()])
        return x, p
    rc._inputs = wrapped
    rc._t2b_name = name


def inputs_field(rc, log, n_before):
    seeds = [e[0] for e in log]
    return {"instance": rc._t2b_name, "n_calls_row": len(log) - n_before, "n_calls_total": len(log),
            "seed_min": min(seeds) if seeds else None, "seed_max": max(seeds) if seeds else None,
            "sha256": hashlib.sha256(json.dumps(log, sort_keys=True).encode()).hexdigest()}


def dy_sha256(rc):
    """sha256 over the float32 bytes of every dy RefCheck holds under a ("grad", ...) key (tune pin :667, :719), keys sorted by
    their repr."""
    h = hashlib.sha256()
    for k in sorted((k for k in rc._ref if isinstance(k, tuple) and k and k[0] == "grad"), key=repr):
        h.update(rc._ref[k][2].detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()


def _with_attr(attr, val, fn):
    """S2B-21 O-T5 (a): the tuner's seed attribute set for the call, the pinned value restored in a finally clause."""
    pinned = getattr(DF, attr)
    setattr(DF, attr, val)
    try:
        return fn(), [pinned, val]
    finally:
        setattr(DF, attr, pinned)


def _jsonable(rep):
    return json.loads(json.dumps(rep, default=str))


def refcheck_plan(ci0):
    """[(row, kind, shape name, tuning name, mutation)] in the registered call order: rows 1-4, row 5, the information rows."""
    rows = [(1, "check", "rP", "default", None), (2, "check", "rP", "tiled", None), (3, "check", "rodd1", "default", None),
            (4, "check", "rodd1", "tiled", None), (5, "tail", "rP", "default", None)]
    rows += [(6 + i, "info", sh, "default", mu) for i, (sh, mu) in enumerate(RC_INFO_ROWS)]
    return rows


def part_refcheck(ci0):
    M = MT
    G = TC.RMS_GRID_BY_NAME
    base_seed = {"rP": block_seed(ci0, F2.SLOT_RC_P, 0), "rodd1": block_seed(ci0, F2.SLOT_RC_ODD, 0)}
    tail_seed = block_seed(ci0, F2.SLOT_TAIL, 0)
    shapes = {nm: API.block_shape(M, G[nm]) for nm in RC_RUN}
    runs = {nm: CF.RunShape(B=b, C=c, K=k) for nm, (b, c, k) in RC_RUN.items()}
    rcs, logs = {}, {}
    for nm in RC_RUN:
        rcs[nm] = TU.RefCheck(shapes[nm], runs[nm], grads=True)
        logs[nm] = []
        wrap_inputs(rcs[nm], nm, logs[nm])
    rows, ok = [], True
    for row, kind, sh, tn, mu in refcheck_plan(ci0):
        rc, log = rcs[sh], logs[sh]
        rec = {"row": row, "kind": kind, "shape": sh, "tuning": tn, "mutation": mu, "info": kind == "info"}
        n0 = len(log)
        try:
            if kind == "tail":
                run_l = CF.RunShape(B=RC_TAIL_RUN[0], C=RC_TAIL_RUN[1], K=RC_TAIL_RUN[2])
                t = CF.Tuning.default_for(shapes[sh], run_l)
                (okt, rep), sv = _with_attr("TUNE_CHECK_LONG_SEED", tail_seed, lambda: rc.check_tail_long(t, run_l))
                rep = _jsonable(rep)
                v = tail_row_verdict(okt, rep)
                rec.update(ok=v["ok"], ok_check=bool(okt), verdict=v, report=rep, tune_check_long_seed=sv)
                if any(str(f).startswith("refused") for f in rep.get("fails", [])):
                    rec["error"] = f"check_tail_long refused: {rep.get('fails')}"        # S2B-26 P4-2: a harness failure
            else:
                ov = {"path": "tiled"} if tn == "tiled" else {}
                if mu is not None:
                    ov = {"debug.mutation": mu, "debug.nan_fill": True}
                t = CF.Tuning.default_for(shapes[sh], runs[sh], ov)
                (okc, rep), sv = _with_attr("TUNE_CHECK_SEED", base_seed[sh], lambda: rc.check(t))
                rep = _jsonable(rep)
                v = refcheck_row_verdict(okc, rep)
                rec.update(ok=v["ok"], ok_check=bool(okc), verdict=v, report=rep, scores_1e4_cases=v["scores_1e4_cases"],
                           tune_check_seed=sv, dy_sha256=dy_sha256(rc))
                if kind == "info":
                    rec["reports_failure"] = not v["ok"]
                g_ = rep.get("grads") if isinstance(rep.get("grads"), dict) else {}
                if "refused" in rep or "refused" in g_:
                    rec["error"] = f"refused: {rep.get('refused') or g_.get('refused')}"          # S2B-26 P4-2
            rec["inputs"] = inputs_field(rc, log, n0)
        except Exception as e:  # noqa: BLE001
            F2._err(rec, e)
            rec["inputs"] = inputs_field(rc, log, n0)
        rows.append(rec)
        if kind != "info":
            ok &= bool(rec["ok"])
        GC.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows), "inputs_logs": logs}


# ---------------------------------------------------------------- main (T2.4 (j))
PARTS = ("grid", "mutation", "opcheck", "determinism", "compile", "model", "refcheck")


def set_suite_defaults():
    """--strict-ill and both wgrad modes, the suite defaults (t16_metal_bwd.py pin :1363-1373)."""
    BW.STRICT_ILL[:] = [True]
    GC.STRICT_LN[:] = [True]
    BW.WGRAD_SEL[:] = list(BW.WGRAD_MODES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rms-ci0", type=int, required=True, help="the block's base (design_T.md T1.3); no default")
    ap.add_argument("--out", required=True, help="output directory (the test modules' roots are set under it)")
    ap.add_argument("--part", default=",".join(PARTS))
    ap.add_argument("--cases", default="", help="grid / mutation: RMS case names (rP_B3, ...)")
    ap.add_argument("--groups", default="", help="grid / mutation: only these groups (draws do not depend on it)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out_dir = F2.set_roots(a.out)
    set_suite_defaults()
    parts = [p_ for p_ in a.part.split(",") if p_]
    cs, gs = F2._sel(a.cases), F2._sel(a.groups)
    N = a.rms_ci0
    res = F2.header(a, "t2b_rms_bwd")
    res.update(rule=GC.RULE + "+strict_ill", kink_rule=GC.KINK_RULE, api=BW.bwd_api_status(), wgrad_modes_run=list(BW.WGRAD_SEL))
    fns = {"grid": lambda: part_grid(N, cs, gs), "mutation": lambda: part_mutation(N, cs, gs), "opcheck": lambda: part_opcheck(N),
           "determinism": lambda: part_determinism(N), "compile": lambda: part_compile(N), "model": lambda: part_t17(N),
           "refcheck": lambda: part_refcheck(N)}
    F2.run_parts(res, parts, fns, PARTS)
    res["mps_driver_allocated_max_sampled_GB"] = round(GC.MPS_PEAK[0] / 1e9, 3)
    F2.write_output(res, out_dir, "t2b_rms_bwd", parts, a.tag)
    return 0


if __name__ == "__main__":
    F2.entry(main)
