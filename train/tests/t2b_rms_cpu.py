"""Step 2b (RMSNorm; runs/metal-tfm/step2b/d/design_T.md T2.5, T3.2, T7 round 3): the CPU parts of the RMS lanes, each a gate of
the lane's CPU stage (SKIP_MPS=1; every python process through runs/metal-tfm/gpulock.py).

Parts (--part, comma list; default the lane's CPU stage a1,a2,a3,a6v,export,t1):
  a1         A1 (design_R.md R5.1-R5.3): rms_norm "plain" in float64 vs torch's F.rms_norm (eps explicit, + b) and an independent
             transcription (math.fsum), <= 1e-12 (t15_reference relmax); the backward vs torch autograd <= 1e-12 where d >= 2
             (d = 1: information, D-R9); mu == +0.0; on R5.3's cells. Model level: t15_reference's parts a, b, d, e on RMS models
             (norm passed) on t15_reference's structures, each with the bias off and on; part c's RMS form (mu1 / mu2 +0 exactly,
             rs vs 1 / sqrt(mean x^2 + eps) <= 1e-12).
  a2         A2 (R5.1): refcheck's (a) and (c) (t16_metal_bwd.py part_refcheck) on REF_CASES' structures as RMS cells (norm_bias
             alternating off / on in list order) + rd4096; rms_norm "simd" / "frag" and rms_backward "simd" / "frag" / "tree" vs
             "plain", max |a - R| / max |R| <= 1e-4 on R5.3's cells (the backward where d >= 2).
  a3         A3: the pinned lint unchanged (py, templates, candidates, runtime, generated, sensitivity) + the RMS part of T2.5 a3.
  a6v        A6 refusals: config.validate both ways + the bias-conditional ones (K3.3's reason texts); reference refusals (R6 (j)).
  export     T2.3's export / load row (5 items; re-based in 1.5.0, step 4 part 4a: RMS models are exported, loaded and rebuilt
             from their config; a keyword load against the file raises E_ARG).
  t1         T2.3's T1 row: tests/t1_cases.py in scratch copies of this tree and of --pin-tree (re-based in 1.5.0, step 4 part 4a):
             both run; the files that differ are exactly index.json, s053 / s226 / s408 (now valid RMS cases) and the files of the
             new cases (the tree's ids minus the pin's); spec/ differs from the pin's in golden/golden.json and schema.json only.
  n1         T7 round 3 (f), the unit of S2B-18 N1 (d/scratch/fix2/scripts/u_block_shape.py's checks) on this tree and on
             --pin-tree, compared (to_dict, compile_key, shape_dict of every GRID cell equal; RMS_GRID cells carry the norm).
  dry        the dry enumeration (no kernel compiled, no draw): RMS_GRID's cases and indices, per (case, arm) validate's answer of
             the rmsnorm shape and of its layernorm twin (as d/scratch/T/scripts/t2_dry_enum.py), and the record counts of every
             part of t2b_rms_fwd.py / t2b_rms_bwd.py from their own plans (the source of t/out/expect_2b.json, T5.3).
  a6predict  T3.2, the registered CPU predictor: the must-catch set of A6 on the lane's draws (or on --plan FILE's items).
Seeds: --rms-ci0 N (no default, T1.3). a1 / a2 / export draw from one sequential generator each, seeded at a position of slot 16
that T1.3 (b) leaves free (t2b_rms_fwd.FIXED_GI; listed in 2b-I's handoff); a3 samples with T2.5's random.Random(2015) (a sampling
seed, not a draw); a6v and t1 draw nothing; a6predict draws the lane's grid draws (slot rci, gi = the group's index).
Output: --out DIR / t2b_rms_cpu_<parts>[_<tag>].json; with --part a6predict alone --out is the FILE (T3.2's command line).
Exit convention: T2.4 (j).
Usage: t2b_rms_cpu.py --rms-ci0 N --out DIR [--part ...] [--pin-tree DIR] [--plan FILE] [--cases ...] [--groups ...] [--tag T]"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback

import torch
import torch.nn.functional as F

import t15_common as TC
import t15_api as API
import t16_common as GC
import t15_metal_fwd as FW
import t2b_rms_fwd as F2
import t2b_rms_bwd as B2

sys.path.insert(0, os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402
import nnx_tfm.metal as MT  # noqa: E402
from nnx_tfm.metal import config as CF  # noqa: E402

torch.set_num_threads(4)
R = TC.load_reference()
F64_GATE = 1e-12                   # t15_reference.py pin :33
EMU_GATE = 1e-6                    # t15_reference.py pin :34
F32_GATE = 1e-4                    # t16_metal_bwd.py part_refcheck pin :1334
NORM_DS = (1, 5, 7, 44, 64, 100, 260, 4096)            # design_R.md R5.3
NORM_EPSS = (1e-5, 1e-3, TC.RMS_E126)
NORM_ROWS = ("gauss", "offset", "zero", "scale")
NORM_OFFSET, NORM_SCALE, NORM_ZERO_EVERY = 1e3, 1e-3, 3
NORM_N, NORM_N_LARGE = 6, 3       # rows per norm-level cell (d 4096: 3), as the prototype (d/scratch/fix1/scripts/r6_rms_check_v2.py)
BWD_MIN_D = 2                      # the backward gates apply where d >= 2 (D-R9)
LN_GAIN_SPREAD, LN_BIAS_SPREAD = 0.3, 0.3


def relmax(a, b):
    """t15_reference.py relmax (pin :37-43)."""
    a, b = a.detach().double(), b.detach().double()
    if a.shape != b.shape:
        return float("inf")
    if a.numel() == 0:
        return 0.0
    return float((a - b).abs().max()) / max(1.0, float(b.abs().max()))


def relref(a, b):
    """refcheck's measure (R5.1): max |a - R| / max |R| (absolute when R is all zero)."""
    a, b = a.detach().double(), b.detach().double()
    if a.shape != b.shape:
        return float("inf")
    if a.numel() == 0:
        return 0.0
    den = float(b.abs().max())
    return float((a - b).abs().max()) / (den if den > 0 else 1.0)


def pos_zero(t):
    return bool((t == 0).all()) and not bool(torch.signbit(t).any())


def cpu_gen(ci0, part):
    return torch.Generator().manual_seed(F2.block_seed(ci0, F2.SLOT_FIXED, F2.FIXED_GI[part]))


def norm_draw(N, d, kind, gen):
    x = torch.randn(N, d, generator=gen, dtype=torch.float64).float().double()
    if kind == "offset":
        x = (NORM_OFFSET + x).float().double()
    elif kind == "zero":
        x[::NORM_ZERO_EVERY] = 0.0
    elif kind == "scale":
        x = (x * NORM_SCALE).float().double()
    w = (1 + LN_GAIN_SPREAD * torch.randn(d, generator=gen, dtype=torch.float64)).float().double()
    b = (LN_BIAS_SPREAD * torch.randn(d, generator=gen, dtype=torch.float64)).float().double()
    return x, w, b


def norm_cells():
    for d in NORM_DS:
        for eps in NORM_EPSS:
            for kind in NORM_ROWS:
                for bias in (True, False):
                    yield d, eps, kind, bias


def indep(x, w, b, eps):
    """design_R.md R5.2: Python floats, math.fsum of the squares, 1 / math.sqrt; no torch reduction."""
    out, rs = [], []
    wl = w.tolist()
    bl = b.tolist() if b is not None else None
    for row in x.tolist():
        ms = math.fsum(v * v for v in row) / len(row)
        r = 1.0 / math.sqrt(ms + eps)
        rs.append(r)
        out.append([(v * r) * wl[c] + (bl[c] if bl is not None else 0.0) for c, v in enumerate(row)])
    return torch.tensor(out, dtype=torch.float64), torch.tensor(rs, dtype=torch.float64)


# ---------------------------------------------------------------- a1
def model_case_rms(name, g, C, K, B, layers, nb, gen, seed, cand=True, pooled=True, ctx_head=False, x_cand_none=False):
    """Twin of t15_reference.model_case (pin :65-176) with the norm passed (S2B-1 (4)); part c in its RMS form."""
    import t15_reference as TR
    torch.manual_seed(seed)
    cfg = TC.model_cfg(g, C, cand=cand, pooled=pooled, ctx_head=ctx_head, layers=layers)
    m = nt.TfmModel(cfg, norm="rmsnorm", norm_bias=nb).double()
    TC.rerandomize(m, gen)
    xc = torch.randn(B, 4 * C, generator=gen, dtype=torch.float64).float().double()
    xk = None if (x_cand_none or not cand) else torch.randn(B, K, 4, generator=gen, dtype=torch.float64).float().double()
    K = 0 if xk is None else K
    res = {"name": name, "norm_bias": nb, "B": B, "C": C, "K": K, "L": layers, "need_pool": m.need_pool,
           "x_cand": None if xk is None else list(xk.shape)}
    hk = TR.Hooks(m)
    with torch.no_grad():
        out_m = m(xc, xk)
    hk.remove()
    with torch.no_grad():
        out_r = R.model_forward(m, xc, xk)
    res["kv_only_last"] = out_r["kv_only_last"]
    res["ran_blocks"] = out_r["ran_blocks"]
    errs = {}
    for k in ("cand", "ctx"):
        a, b = getattr(out_m, k), out_r[k]
        if (a is None) != (b is None):
            errs[f"out.{k}"] = float("inf")
        elif a is not None:
            errs[f"out.{k}"] = relmax(b, a)
    BC = B * C
    E = m.HD
    nf_kv_q = 0.0
    mu_exact = True
    for l, rl in enumerate(out_r["layers"]):
        kv = out_r["kv_only_last"] and l == m.L - 1
        calls = {nm: hk.calls.get((l, nm), []) for nm in ("ln1", "qkv", "proj", "ln2", "ff1", "ff2")}
        ctx_full = not kv
        cand_run = xk is not None
        idx = {}
        for nm in ("ln1", "qkv"):
            idx[nm] = (0, 1 if cand_run else None)
        for nm in ("proj", "ln2", "ff1", "ff2"):
            idx[nm] = ((0 if ctx_full else None), ((1 if ctx_full else 0) if cand_run else None))

        def model_rows(nm, which, part):
            ci, ki = idx[nm]
            pieces = []
            for sel, i in (("ctx", ci), ("cand", ki)):
                if sel not in which or i is None:
                    continue
                inp, out = calls[nm][i]
                t = inp if part == "in" else out
                pieces.append(t.reshape(-1, t.shape[-1]))
            return torch.cat(pieces, 0) if pieces else None
        rows_all = ("ctx", "cand")
        q_which = ("cand",) if kv else rows_all
        if K == 0:
            q_which = ("ctx",)
        comp = {
            "x(in)": (model_rows("ln1", rows_all if K else ("ctx",), "in"), None),
            "xt1": (model_rows("ln1", rows_all if K else ("ctx",), "out"), rl["xt1"]),
            "qkv": (model_rows("qkv", rows_all if K else ("ctx",), "out"), rl["qkv"]),
            "o": (model_rows("proj", q_which, "in"), rl["o"]),
            "xmid": (model_rows("ln2", q_which, "in"), rl["xmid"]),
            "xt2": (model_rows("ln2", q_which, "out"), rl["xt2"]),
            "u": (model_rows("ff1", q_which, "out"), rl["u"]),
            "hid": (model_rows("ff2", q_which, "in"), rl["hid"]),
        }
        ff2o = model_rows("ff2", q_which, "out")
        comp["y"] = (comp["xmid"][0] + ff2o, rl["y"])
        for k, (mv, rv) in comp.items():
            if rv is None:
                continue
            if k == "qkv" and kv:
                e1 = relmax(rv[:BC, E:], mv[:BC, E:])
                e2 = relmax(rv[BC:], mv[BC:])
                nf_kv_q = max(nf_kv_q, float(rv[:BC, :E].abs().max()) if BC * E else 0.0)
                errs[f"L{l}.qkv"] = max(e1, e2)
            else:
                errs[f"L{l}.{k}"] = relmax(rv, mv)
        # c, RMS form: mu1 / mu2 +0 exactly; rs vs 1 / sqrt(mean x^2 + eps)
        x_in = comp["x(in)"][0]
        mu_exact &= pos_zero(rl["mu1"]) and pos_zero(rl["mu2"])
        errs[f"L{l}.rs1(indep)"] = relmax(rl["rs1"], 1.0 / torch.sqrt(x_in.pow(2).mean(-1) + m.eps))
        xm = rl["xmid"]
        errs[f"L{l}.rs2(indep)"] = relmax(rl["rs2"], 1.0 / torch.sqrt(xm.pow(2).mean(-1) + m.eps))
        errs[f"L{l}.lse(naive)"] = TR.naive_lse_err(comp["qkv"][0], rl["lse"], B, C, K, m.H, m.dh, kv, samples=(0, B - 1))
    res["kv_q_cols_max_abs"] = nf_kv_q
    res["mu_pos0"] = bool(mu_exact)
    if out_r["ran_blocks"]:
        res.update(TR.grad_check(m, xc, xk, gen))
    m.emulate_f32 = True
    with torch.no_grad():
        oe = m(xc, xk)
        orr = R.model_forward(m, xc, xk)
    m.emulate_f32 = False
    emu = 0.0
    for k in ("cand", "ctx"):
        a, b = getattr(oe, k), orr[k]
        if a is not None and b is not None and a.numel():
            emu = max(emu, float(((a - b).abs() / (1 + a.abs())).max()))
    res["emu_f32_err"] = emu
    res["errs"] = errs
    res["max_f64_err"] = max([v for v in errs.values()] + [res.get("grad_err", 0.0)])
    res["pass"] = bool(res["max_f64_err"] <= F64_GATE and emu <= EMU_GATE and nf_kv_q == 0.0 and mu_exact)
    return res


def t15r_structures():
    """t15_reference.py main's model cases (pin :378-398), as (name, grid cell, C, K, B, L, kwargs)."""
    G = TC.GRID_BY_NAME
    return [
        ("P L1", G["P"], 22, 1, 3, 1, {}), ("P L2", G["P"], 22, 1, 3, 2, {}), ("P L3", G["P"], 22, 1, 3, 3, {}),
        ("B (kv_only last)", G["B"], 14, 1, 17, 2, {"pooled": False}),
        ("B L1 (kv_only only layer)", G["B"], 14, 1, 5, 1, {"pooled": False}),
        ("odd1", G["odd1"], 9, 3, 7, 2, {}), ("odd1 kv_only", G["odd1"], 9, 3, 7, 2, {"pooled": False}),
        ("odd2 C1K0 pooled", G["odd2"], 1, 0, 5, 2, {}), ("odd2 C1K1", G["odd2"], 1, 1, 5, 2, {}),
        ("odd2 C2K3 kv_only", G["odd2"], 2, 3, 1, 2, {"pooled": False}),
        ("odd3", G["odd3"], 31, 2, 4, 2, {}), ("small_d", G["small_d"], 4, 2, 3, 2, {}), ("small_d2", G["small_d2"], 6, 1, 11, 2, {}),
        ("d100", G["d100"], 17, 3, 9, 2, {}), ("dh3", G["dh3"], 5, 2, 6, 2, {}), ("ragged", G["ragged"], 37, 5, 3, 2, {}),
        ("gate", G["gate"], 13, 8, 4, 2, {}), ("X", G["X"], 48, 8, 4, 2, {}), ("large", G["large"], 128, 8, 2, 1, {}),
        ("bighead128", G["bighead128"], 20, 2, 3, 1, {}), ("bighead1024", G["bighead1024"], 20, 2, 2, 1, {}),
        ("nocand model C22", G["nocand"], 22, 0, 9, 2, {"cand": False}),
        ("nocand model C1", G["nocand"], 1, 0, 9, 2, {"cand": False}),
        ("P x_cand None (pooled: blocks run)", G["P"], 22, 1, 3, 2, {"x_cand_none": True}),
        ("B x_cand None (no pool: no blocks)", G["B"], 14, 1, 3, 2, {"pooled": False, "x_cand_none": True}),
        ("B K=0 (no pool: no blocks)", G["B"], 14, 0, 3, 2, {"pooled": False}),
        ("P K=0 pooled", G["P"], 22, 0, 3, 2, {}),
        ("n128", G["n128"], 120, 8, 2, 1, {}),
        ("P ctx head + pooled", G["P"], 22, 1, 3, 2, {"ctx_head": True}),
        ("B ctx head (pool -> full last layer)", G["B"], 14, 1, 3, 2, {"pooled": False, "ctx_head": True}),
    ]


def part_a1(ci0):
    gen = cpu_gen(ci0, "cpu_a1")
    seed = F2.block_seed(ci0, F2.SLOT_FIXED, F2.FIXED_GI["cpu_a1"])
    rows, fails = [], []
    for d, eps, kind, bias in norm_cells():
        N = NORM_N if d < NORM_DS[-1] else NORM_N_LARGE
        x, w, b = norm_draw(N, d, kind, gen)
        bb = b if bias else None
        xt, mu, r = R.rms_norm(x, w, bb, eps)
        tr = F.rms_norm(x, (d,), w, eps)
        tr = tr if bb is None else tr + bb
        ix, ir = indep(x, w, bb, eps)
        e_t, e_i, e_r = relmax(xt, tr), relmax(xt, ix), relmax(r, ir)
        xr = x.clone().requires_grad_(True)
        wr = w.clone().requires_grad_(True)
        br = bb.clone().requires_grad_(True) if bb is not None else None
        y = F.rms_norm(xr, (d,), wr, eps)
        y = y if br is None else y + br
        dxt = torch.randn(N, d, generator=gen, dtype=torch.float64)
        gr = torch.autograd.grad(y, [xr, wr] + ([br] if br is not None else []), dxt)
        xh = x * r[:, None]
        dx = R.rms_backward(dxt * w, xh, r)
        dw = (dxt * xh).sum(0)
        eb = max(relmax(dx, gr[0]), relmax(dw, gr[1]), relmax(dxt.sum(0), gr[2]) if bb is not None else 0.0)
        row = {"d": d, "eps": eps, "kind": kind, "bias": bias, "vs_torch": e_t, "vs_indep": max(e_i, e_r), "mu_pos0": pos_zero(mu),
               "bwd_vs_autograd": eb, "bwd_gated": d >= BWD_MIN_D}
        rows.append(row)
        good = e_t <= F64_GATE and e_i <= F64_GATE and e_r <= F64_GATE and row["mu_pos0"] and (eb <= F64_GATE or d < BWD_MIN_D)
        if not good:
            fails.append(f"norm {d} {eps} {kind} {bias}: {row}")
    models = []
    for name, g, C, K, B, L, kw in t15r_structures():
        for nb in (False, True):
            r_ = model_case_rms(name, g, C, K, B, L, nb, gen, seed, **kw)
            models.append(r_)
            if not r_["pass"]:
                fails.append(f"model {name} bias {nb}: f64 {r_['max_f64_err']:.3e} emu {r_['emu_f32_err']:.3e} mu {r_['mu_pos0']}")
    info_d1 = [r_ for r_ in rows if not r_["bwd_gated"]]
    return {"ok": not fails, "fails": fails, "n_norm": len(rows), "n_models": len(models), "seed_position": ["slot 16", "cpu_a1"],
            "max": {k: max(r_[k] for r_ in rows) for k in ("vs_torch", "vs_indep")},
            "max_bwd_gated": max(r_["bwd_vs_autograd"] for r_ in rows if r_["bwd_gated"]),
            "info_d1_bwd_max": max([r_["bwd_vs_autograd"] for r_ in info_d1] or [0.0]),
            "max_model_f64": max(r_["max_f64_err"] for r_ in models), "max_model_emu": max(r_["emu_f32_err"] for r_ in models),
            "norm_rows": rows, "model_rows": models}


# ---------------------------------------------------------------- a2
def a2_cases():
    """REF_CASES' structures (t16_metal_bwd.py pin :1302-1304) as RMS cells, norm_bias alternating off / on in list order; + rd4096."""
    out = []
    for i, (name, B, C, K, kv) in enumerate(BW_REF_CASES()):
        g = dict(TC.GRID_BY_NAME[name], name="rms_" + name, norm="rmsnorm")
        if i % 2 == 1:
            g["norm_bias"] = True
        out.append((g, B, C, K, kv))
    g = TC.RMS_GRID_BY_NAME["rd4096"]
    (C, K), = g["CK"]
    out.append((g, g["Bs"][0], C, K, False))
    return out


def BW_REF_CASES():
    import t16_metal_bwd as BW
    return list(BW.REF_CASES)


def part_a2(ci0):
    gen = cpu_gen(ci0, "cpu_a2")
    rows, fails = [], []
    for g, B, C, K, kv in a2_cases():
        shape = TC.shape_dict(g)
        N = B * (C + K)
        x = TC.gen_x("gauss", N, g["d"], gen)
        p = TC.gen_params(shape, 1.0, gen)
        dy = GC.gen_dy(B * K if kv else N, g["d"], "gauss", gen)
        Rf = GC.autograd_set(x, p, shape, B, C, K, kv, dy, "exact", "cpu", torch.float64)
        fw = R.block_forward(x, p, shape, B, C, K, kv_only=kv)
        bb = R.block_backward({k: (v.detach() if torch.is_tensor(v) else v) for k, v in fw.items()}, x, p, shape, B, C, K, dy,
                              kv_only=kv, k_block=None, gate_mode="exact")
        b32 = GC.blocked_set(x, p, shape, B, C, K, kv, dy, 1, "cpu")
        worst64, worst32, bad = 0.0, 0.0, []
        for k in GC.GRADS + GC.INTER + ("dhid",):
            r = Rf.get(k)
            if r is None:
                if bb.get(k) is not None:
                    bad.append(f"{k}: reference has none")
                continue
            sc = float(r.abs().max()) or 1.0
            e64 = float((bb[k] - r).abs().max()) / sc
            e32 = float((b32[k].double() - r).abs().max()) / sc
            worst64, worst32 = max(worst64, e64), max(worst32, e32)
            if e64 > F64_GATE or e32 > F32_GATE:
                bad.append(f"{k}: {e64:.2e} / {e32:.2e}")
        nb = bool(g.get("norm_bias"))
        mu0 = all(pos_zero(t) for t in (fw["mu1"], fw["mu2"], b32["mu1"], b32["mu2"]) if torch.is_tensor(t))
        dlnb_none = nb or (bb.get("dln1_b") is None and bb.get("dln2_b") is None)
        if not mu0:
            bad.append("mu not +0")
        if not dlnb_none:
            bad.append("dln*_b not None with the bias off")
        rows.append({"case": f"{g['name']}{B}", "kv_only": kv, "K": K, "norm_bias": nb, "worst_rel_f64": worst64,
                     "worst_rel_f32": worst32, "bad": bad, "ok": not bad})
        if bad:
            fails.append(f"block {g['name']}{B} kv {kv}: {bad}")
    norm_rows = []
    for d, eps, kind, bias in norm_cells():
        N = NORM_N if d < NORM_DS[-1] else NORM_N_LARGE
        x, w, b = norm_draw(N, d, kind, gen)
        bb_ = b if bias else None
        xt, mu, r = R.rms_norm(x, w, bb_, eps)
        dxt = torch.randn(N, d, generator=gen, dtype=torch.float64)
        dx = R.rms_backward(dxt * w, x * r[:, None], r)
        x32, w32, b32_ = x.float(), w.float(), (bb_.float() if bb_ is not None else None)
        g32 = dxt.float() * w32
        row = {"d": d, "eps": eps, "kind": kind, "bias": bias, "bwd_gated": d >= BWD_MIN_D}
        for form in ("simd", "frag"):
            xt32, mu32, r32 = R.rms_norm(x32, w32, b32_, eps, form=form)
            row[f"fwd_{form}"] = max(relref(xt32, xt), relref(r32, r))
            row[f"mu_{form}"] = pos_zero(mu32)
            row[f"bwd_{form}"] = relref(R.rms_backward(g32, x32 * r32[:, None], r32, form=form), dx)
        row["bwd_tree"] = relref(R.rms_backward(g32, x32 * r.float()[:, None], r.float(), form="tree"), dx)
        good = all(row[f"fwd_{f_}"] <= F32_GATE and row[f"mu_{f_}"] for f_ in ("simd", "frag")) and \
            (d < BWD_MIN_D or all(row[k_] <= F32_GATE for k_ in ("bwd_simd", "bwd_frag", "bwd_tree")))
        row["ok"] = bool(good)
        norm_rows.append(row)
        if not good:
            fails.append(f"norm {d} {eps} {kind} {bias}: {row}")
    gated = [r_ for r_ in norm_rows if r_["bwd_gated"]]
    return {"ok": not fails, "fails": fails, "n_block": len(rows), "n_norm": len(norm_rows), "seed_position": ["slot 16", "cpu_a2"],
            "max_block_f64": max(r_["worst_rel_f64"] for r_ in rows), "max_block_f32": max(r_["worst_rel_f32"] for r_ in rows),
            "max_norm_fwd": max(max(r_["fwd_simd"], r_["fwd_frag"]) for r_ in norm_rows),
            "max_norm_bwd_gated": max(max(r_["bwd_simd"], r_["bwd_frag"], r_["bwd_tree"]) for r_ in gated),
            "block_rows": rows, "norm_rows": norm_rows}


# ---------------------------------------------------------------- a3
A3_N, A3_SEED = 200, 2015          # design_T.md T2.5 a3 (a sampling seed, not a draw)
LINT_N, LINT_SEED = 200, 15        # the pinned lint main's defaults (t15_metal_lint.py pin :580-581)
LNB_NAMES = ("lnb", "lnb1", "lnb2")


def _kernel_sigs(src):
    import t15_metal_lint as LT
    out = []
    for m in LT.KERNEL_RE.finditer(src):
        i = m.end()
        depth, j = 1, i
        while j < len(src) and depth:
            depth += {"(": 1, ")": -1}.get(src[j], 0)
            j += 1
        out.append((m.group(1), src[i:j]))
    return out


def binds_lnb(src):
    import re
    return sorted({k for k, sig in _kernel_sigs(src) for nm in LNB_NAMES if re.search(r"\b" + nm + r"\b", sig)})


def part_a3():
    import t15_metal_lint as LT
    M = API.metal()
    res = {"py": LT.scan_py(), "templates": LT.scan_templates(), "candidates": LT.part_candidates()}
    try:
        res["runtime"] = LT.part_runtime()
    except Exception as e:  # noqa: BLE001  as the pinned main (pin :587-590)
        res["runtime"] = {"ok": False, "error": repr(e)[:600]}
    ex, sha = LT.gate_excerpts()
    res["gate_excerpt_sha256"] = sha
    res["generated"] = LT.part_generated(LINT_N, LINT_SEED, ex)
    res["sensitivity"] = LT.part_sensitivity(ex)
    ok_static = (not res["py"]["violations"] and not res["templates"]["violations"] and res["candidates"]["ok"]
                 and res["runtime"].get("ok", False))
    ok_dyn = all(res[k].get("ok", False) for k in ("generated", "sensitivity"))
    # the RMS part (T2.5 a3): rand_case drawn exactly as part_generated draws it (pin :290-368), norm set without a draw
    rng = random.Random(A3_SEED)
    rms = {"cases": 0, "generated": 0, "literal_violations": [], "binding_violations": [], "const_violations": [],
           "const_differs_from_ln_twin": [], "binds_lnb_with_bias_off": [], "sources_not_pairwise_different": [], "gen_errors": [],
           "fell_back_to_default": 0, "default_rejected": []}
    for i in range(A3_N):
        odd = i % 2 == 0
        g, B, C, K = LT.rand_case(rng, odd)
        nb = i % 2 == 1
        g_rms = dict(g, norm="rmsnorm", **({"norm_bias": True} if nb else {}))
        rms["cases"] += 1
        shape = API.block_shape(M, g_rms)
        run = API.run_shape(M, B, C, K)
        ok, t, ov, tries = False, None, {}, 0
        while not ok and tries < LT.RESAMPLE:
            tries += 1
            try:
                t, ov = LT.random_tuning(M, rng, shape, run)
            except API.ApiMissing:
                raise
            except Exception:  # noqa: BLE001
                continue
            ok, why = API.validate(M, shape, run, t)
        if not ok:
            rms["fell_back_to_default"] += 1
            t, ov = API.tuning(M, shape, run), {}
            ok, why = API.validate(M, shape, run, t)
            if not ok:
                rms["default_rejected"].append({"case": i, "shape": g_rms, "reason": str(why)[:200]})
                continue
        n_max = TC.pad8(C + K)
        tag = {"case": i, "shape": g_rms, "C": C, "K": K}
        try:
            srcs = {"layernorm": API.generate(API.block_shape(M, g), t, n_max),
                    "rms_off": API.generate(API.block_shape(M, dict(g, norm="rmsnorm")), t, n_max),
                    "rms_on": API.generate(API.block_shape(M, dict(g, norm="rmsnorm", norm_bias=True)), t, n_max)}
        except API.ApiMissing:
            raise
        except Exception as e:  # noqa: BLE001
            rms["gen_errors"].append(dict(tag, error=repr(e)[:300]))
            continue
        rms["generated"] += 1
        for key in ("rms_off", "rms_on"):
            src = srcs[key]
            bad, _ = LT.literal_violations(src, ex)
            if bad:
                rms["literal_violations"].append(dict(tag, form=key, first=bad[:5], count=len(bad)))
            for kk in LT.kernels(src):
                b_ = kk["buffers"]
                if len(b_) > 31 or any(x > 30 for x in b_) or len(set(b_)) != len(b_):
                    rms["binding_violations"].append(dict(tag, form=key, kernel=kk["name"], buffers=b_))
            cs = LT.constants(src)
            E = g["H"] * g["dh"]
            F1 = (1 if g["ffn"] == "relu" else 2) * g["h"]
            expect = {"NNX_D": g["d"], "NNX_H": g["H"], "NNX_DH": g["dh"], "NNX_E": E, "NNX_F1": F1, "NNX_DP": TC.pad8(g["d"]),
                      "NNX_EP": TC.pad8(E), "NNX_HP": TC.pad8(g["h"])}
            for k, v in expect.items():
                if k in cs and cs[k] != v:
                    rms["const_violations"].append(dict(tag, form=key, symbol=k, got=cs[k], want=v))
            if src.count("constant constexpr") and not cs:
                rms["const_violations"].append(dict(tag, form=key, symbol="*", got="constant block not parsed"))
            for k in cs:
                if not k.startswith("NNX_"):
                    rms["const_violations"].append(dict(tag, form=key, symbol=k, got="no NNX_ prefix"))
            if cs != LT.constants(srcs["layernorm"]):
                rms["const_differs_from_ln_twin"].append(dict(tag, form=key))
        lnb = binds_lnb(srcs["rms_off"])
        if lnb:
            rms["binds_lnb_with_bias_off"].append(dict(tag, kernels=lnb))
        rms["info_n_bias_on_sources_binding_lnb"] = rms.get("info_n_bias_on_sources_binding_lnb", 0) + bool(binds_lnb(srcs["rms_on"]))
        if len({srcs[k] for k in srcs}) != 3:
            rms["sources_not_pairwise_different"].append(tag)
    rms["ok"] = bool(rms["generated"] == A3_N and not rms["gen_errors"] and not rms["default_rejected"]
                     and not rms["literal_violations"] and not rms["binding_violations"] and not rms["const_violations"]
                     and not rms["const_differs_from_ln_twin"] and not rms["binds_lnb_with_bias_off"]
                     and not rms["sources_not_pairwise_different"])
    res["rms"] = rms
    res["lint_pass"] = bool(ok_static and ok_dyn)
    res["py_files_scanned"] = list(res["py"]["files"])
    res["ok"] = bool(res["lint_pass"] and rms["ok"])
    return res


# ---------------------------------------------------------------- a6v
LN_ONLY_REASON = "debug.mutation {m!r} is a LayerNorm mutation; norm = 'rmsnorm'"           # design_K.md K3.3
RMS_ONLY_REASON = "debug.mutation {m!r} is an RMSNorm mutation; norm = 'layernorm'"
BIAS_ON_REASON = "debug.mutation {m!r} needs norm_bias on"
BIAS_OFF_REASON = "debug.mutation {m!r} needs norm_bias off"


def _zeros_params(shape):
    s = R.shape_of(shape)
    d, E, F1, h = s["d"], s["E"], s["F1"], s["h"]
    z = torch.zeros
    p = {"ln1_w": z(d), "ln1_b": z(d), "w_qkv": z(3 * E, d), "b_qkv": z(3 * E), "w_proj": z(d, E), "b_proj": z(d),
         "ln2_w": z(d), "ln2_b": z(d), "w1": z(F1, d), "b1": z(F1), "w2": z(d, h), "b2": z(d)}
    if not s["attn_bias"]:
        p["b_qkv"] = p["b_proj"] = None
    if not s["ffn_bias"]:
        p["b1"] = p["b2"] = None
    if s.get("norm") == "rmsnorm" and not s.get("norm_bias"):
        p["ln1_b"] = p["ln2_b"] = None
    return {k: (v.double() if v is not None else None) for k, v in p.items()}


def _raises(fn, exc=ValueError):
    try:
        fn()
        return False
    except exc:
        return True


def part_a6v():
    M = API.metal()
    G = TC.RMS_GRID_BY_NAME
    B, C, K = 3, 22, 1
    shapes = {"rms_off": API.block_shape(M, G["rP"]), "rms_on": API.block_shape(M, G["rPb"]),
              "layernorm": API.block_shape(M, TC.GRID_BY_NAME["P"])}
    run = API.run_shape(M, B, C, K)
    rows, fails = [], []

    def one(sh, m, want):
        t = CF.Tuning.default_for(shapes[sh], run)
        t = API.tuning(M, shapes[sh], run, {"debug.mutation": m}) if m else t
        ok, why, _ = CF.validate(shapes[sh], run, t)
        good = (ok is False) and (why == want)
        rows.append({"shape": sh, "mutation": m, "ok": ok, "reason": why, "want": want, "good": bool(good)})
        if not good:
            fails.append(f"{sh} {m}: got ({ok}, {why!r}), want (False, {want!r})")
    for sh in ("rms_off", "rms_on"):
        for m in CF.NORM_LN_ONLY_MUTATIONS:
            one(sh, m, LN_ONLY_REASON.format(m=m))
    for m in CF.NORM_RMS_MUTATIONS:
        one("layernorm", m, RMS_ONLY_REASON.format(m=m))
    for m in CF.NORM_RMS_BIAS_ON_MUTATIONS:
        one("rms_off", m, BIAS_ON_REASON.format(m=m))
    for m in CF.NORM_RMS_BIAS_OFF_MUTATIONS:
        one("rms_on", m, BIAS_OFF_REASON.format(m=m))
    # the accepted side: every RMS name valid under rmsnorm with the right bias, every LayerNorm-only name under layernorm
    acc = []
    for m in CF.NORM_RMS_MUTATIONS:
        sh = "rms_on" if m in CF.NORM_RMS_BIAS_ON_MUTATIONS else "rms_off"
        t = API.tuning(M, shapes[sh], run, {"debug.mutation": m})
        why = CF.norm_mutation_reason(shapes[sh], t)
        acc.append({"shape": sh, "mutation": m, "norm_mutation_reason": why})
        if why is not None:
            fails.append(f"{sh} {m}: refused ({why})")
    # the reference refuses the same combinations (design_R.md R6 (j)); zero inputs, no draw
    ref = {}
    sh_off, sh_on, sh_ln = TC.shape_dict(G["rP"]), TC.shape_dict(G["rPb"]), TC.shape_dict(TC.GRID_BY_NAME["P"])
    N = B * (C + K)
    d = sh_off["d"]
    x = torch.zeros(N, d, dtype=torch.float64)
    p_off, p_on, p_ln = _zeros_params(sh_off), _zeros_params(sh_on), _zeros_params(sh_ln)
    for m in R._LN_ONLY_FWD:
        ref[f"fwd {m} under rmsnorm"] = _raises(lambda m=m: R.block_forward(x, p_off, sh_off, B, C, K, mutation=m))
    for m in R.RMS_MUTATIONS:
        ref[f"fwd {m} under layernorm"] = _raises(lambda m=m: R.block_forward(x, p_ln, sh_ln, B, C, K, rms_mutation=m))
    ref["fwd rms_bias_dropped with the bias off"] = _raises(lambda: R.block_forward(x, p_off, sh_off, B, C, K,
                                                                                    rms_mutation="rms_bias_dropped"))
    ref["fwd rms_bias_added with the bias on"] = _raises(lambda: R.block_forward(x, p_on, sh_on, B, C, K,
                                                                                 rms_mutation="rms_bias_added"))
    x32, p32 = x.float(), {k: (v.float() if v is not None else None) for k, v in p_off.items()}
    fw = R.block_forward(x32, p32, sh_off, B, C, K, impl="blocked", k_block=8)
    dy = torch.zeros(N, d)
    for m in R._LN_ONLY_BWD:
        ref[f"bwd {m} under rmsnorm"] = _raises(lambda m=m: R.block_backward(fw, x32, p32, sh_off, B, C, K, dy, mutation=m))
    p32l = {k: (v.float() if v is not None else None) for k, v in p_ln.items()}
    fwl = R.block_forward(x32, p32l, sh_ln, B, C, K, impl="blocked", k_block=8)
    for m in R.RMS_BWD_MUTATIONS:
        ref[f"bwd {m} under layernorm"] = _raises(lambda m=m: R.block_backward(fwl, x32, p32l, sh_ln, B, C, K, dy, rms_mutation=m))
    for k, v in ref.items():
        if not v:
            fails.append(f"reference does not refuse: {k}")
    return {"ok": not fails, "fails": fails, "validate_rows": rows, "accepted": acc, "reference_refusals": ref,
            "n_validate": len(rows), "n_reference": len(ref)}


# ---------------------------------------------------------------- export (design_T.md T2.3's export / load row)
def _outcome(fn):
    try:
        v = fn()
        return {"raised": None, "value": v}
    except Exception as e:  # noqa: BLE001
        return {"raised": type(e).__name__, "code": getattr(e, "code", None), "path": getattr(e, "path", None), "msg": str(e)[:240]}


def _is_nnx(o, code, path=None):
    return o["raised"] == "NnxError" and o["code"] == code and (path is None or o["path"] == path)


def part_export(ci0, out_dir):
    from nnx_tfm import fit as FT
    sys.path.insert(0, os.path.join(TC.ROOT, "..", "common", "tests"))
    import t1_cases as T1
    gen = cpu_gen(ci0, "cpu_export")
    seed = F2.block_seed(ci0, F2.SLOT_FIXED, F2.FIXED_GI["cpu_export"])
    cfg = TC.model_cfg(TC.GRID_BY_NAME["P"], 22, layers=2)
    wd = os.path.join(out_dir, "export_files")
    os.makedirs(wd, exist_ok=True)
    items = {}
    models = {}
    for nb in (False, True):
        torch.manual_seed(seed)
        m = nt.TfmModel(copy.deepcopy(cfg), norm="rmsnorm", norm_bias=nb)
        TC.rerandomize(m, gen)
        models[nb] = m
    # (1) export written (1.5.0, step 4 part 4a; was refused at "norm"): the file reads back with the canonical norm block and the
    # tensor table of spec.layout_of
    from nnx_tfm import io as NIO, spec as NS
    from nnx_tfm.model import RMSNorm as _RMS
    eps = cfg["norm"]["eps"]

    def export_written(m, nb):
        jp1 = os.path.join(wd, f"rms_{int(nb)}.json")
        nt.export(m, jp1)
        c1, t1, _ = NIO.read_model(jp1)
        return {"files": sorted(f for f in os.listdir(wd) if f.startswith(f"rms_{int(nb)}.")), "norm": c1["norm"],
                "names_equal_layout": list(t1) == [t["name"] for t in NS.layout_of(c1)["tensors"]]}
    o1 = {f"bias_{nb}": _outcome(lambda m=m, nb=nb: export_written(m, nb)) for nb, m in models.items()}
    items["1_export_written"] = {"outcomes": o1, "ok": all(
        o1[f"bias_{nb}"]["raised"] is None and o1[f"bias_{nb}"]["value"]["files"] == [f"rms_{int(nb)}.bin", f"rms_{int(nb)}.json"]
        and o1[f"bias_{nb}"]["value"]["norm"] == dict({"kind": "rmsnorm", "eps": eps}, **({"bias": True} if nb else {}))
        and o1[f"bias_{nb}"]["value"]["names_equal_layout"] is True for nb in models)}

    # (2) Trainer.export writes the RMS model (1.5.0; was skipped): the method on an object carrying the attributes it reads
    # (fit.py Trainer.export); the export loads as RMS with this model's state
    class _Tr:
        pass

    def trainer_export(tr, m, nb):
        info = FT.Trainer.export(tr)
        ml = nt.load(info["json"])
        mods = [b.ln1 for b in ml.blocks] + [b.ln2 for b in ml.blocks] + [ml.lnf]
        sd, sdl = m.state_dict(), ml.state_dict()
        return {"json_exists": os.path.isfile(info["json"]), "weights": info["weights"],
                "rms_modules": all(type(x) is _RMS and (x.bias is not None) == nb for x in mods),
                "state_equal": sd.keys() == sdl.keys() and all(torch.equal(sd[k].cpu(), sdl[k].cpu()) for k in sd)}
    o2 = {}
    for nb, m in models.items():
        tr = _Tr()
        tr.cfg = type("cfg", (), {"export": "last", "export_name": None})()
        tr.model = m
        tr.run_dir = os.path.join(wd, f"tr_{int(nb)}")
        tr.t, tr.best, tr._log = 0, None, (lambda s: None)
        o2[f"bias_{nb}"] = _outcome(lambda tr=tr, m=m, nb=nb: trainer_export(tr, m, nb))
    items["2_trainer_export"] = {"outcomes": o2, "ok": all(o2[f"bias_{nb}"]["raised"] is None and o2[f"bias_{nb}"]["value"]
                                                           == {"json_exists": True, "weights": "last", "rms_modules": True,
                                                               "state_equal": True} for nb in models)}
    # (3) TfmModel(rms.config) without the keyword builds the RMS model (1.5.0; was refused with E_SCHEMA)
    def rebuild(m, nb):
        mr = nt.TfmModel(copy.deepcopy(m.config))
        mods = [b.ln1 for b in mr.blocks] + [b.ln2 for b in mr.blocks] + [mr.lnf]
        return all(type(x) is _RMS and (x.bias is not None) == nb for x in mods)
    o3 = {f"bias_{nb}": _outcome(lambda m=m, nb=nb: rebuild(m, nb)) for nb, m in models.items()}
    items["3_rebuild"] = {"outcomes": o3, "ok": all(o3[f"bias_{nb}"]["raised"] is None and o3[f"bias_{nb}"]["value"] is True
                                                    for nb in models)}
    # (4) a LayerNorm file: load with norm="rmsnorm" raises E_ARG at "norm" (1.5.0: the file is the truth; was E_UNSUPPORTED); the
    # default load builds the LayerNorm model, equal weights
    torch.manual_seed(seed)
    mln = nt.TfmModel(copy.deepcopy(cfg))
    TC.rerandomize(mln, gen)
    jp = os.path.join(wd, "ln_model_v1.json")
    nt.export(mln, jp, overwrite=True)
    o4 = {f"rmsnorm_bias_{nb}": _outcome(lambda nb=nb: type(nt.load(jp, norm="rmsnorm", norm_bias=nb).blocks[0].ln1).__name__)
          for nb in (None, False, True)}

    def load_default():
        m = nt.load(jp)
        return [type(m.blocks[0].ln1).__name__, all(torch.equal(m.state_dict()[k], v) for k, v in mln.state_dict().items())]
    o4["default"] = _outcome(load_default)
    items["4_load"] = {"outcomes": o4, "ok": all(_is_nnx(o4[f"rmsnorm_bias_{nb}"], "E_ARG", "norm") for nb in (None, False, True))
                       and o4["default"]["raised"] is None and o4["default"]["value"] == ["LayerNorm", True]}
    # (5) model_from_config of the tiny MLP config of t1_cases.py
    mlp = T1.base_configs()["mlp"]
    o5 = {"norm_rmsnorm": _outcome(lambda: type(nt.model_from_config(copy.deepcopy(mlp), norm="rmsnorm")).__name__),
          "norm_bias_false": _outcome(lambda: type(nt.model_from_config(copy.deepcopy(mlp), norm_bias=False)).__name__),
          "default": _outcome(lambda: type(nt.model_from_config(copy.deepcopy(mlp))).__name__)}
    items["5_model_from_config_mlp"] = {"outcomes": o5, "ok": o5["norm_rmsnorm"]["raised"] == "ValueError"
                                        and o5["norm_bias_false"]["raised"] == "ValueError"
                                        and o5["default"]["raised"] is None and o5["default"]["value"] == "MlpModel"}
    return {"ok": all(v["ok"] for v in items.values()) and len(items) == 5, "items": items, "seed_position": ["slot 16", "cpu_export"]}


# ---------------------------------------------------------------- t1 and n1 (subprocesses on scratch copies)
def _sha_tree(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(x for x in dn if x != "__pycache__")
        for f in sorted(fn):
            p = os.path.join(dp, f)
            out[os.path.relpath(p, root)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def _sub(args, cwd, log):
    with open(log, "w") as fh:
        r = subprocess.run([sys.executable, "-B"] + args, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return r.returncode


def part_t1(out_dir, pin_tree):
    if not pin_tree:
        raise ValueError("part t1 needs --pin-tree")
    res = {"trees": {}}
    for label, tree in (("tree", TC.ROOT), ("pin", os.path.abspath(pin_tree))):
        sc = os.path.join(out_dir, "t1_scratch", label)
        if os.path.exists(sc):
            raise FileExistsError(f"{sc} exists (a run writes a fresh scratch copy)")
        dst = os.path.join(sc, "tfm")
        ign = shutil.ignore_patterns("__pycache__")
        shutil.copytree(os.path.join(tree, "python"), os.path.join(dst, "python"), ignore=ign)
        shutil.copytree(os.path.join(tree, "spec"), os.path.join(dst, "spec"), ignore=ign)
        os.makedirs(os.path.join(dst, "tests"))
        shutil.copy2(os.path.join(tree, "tests", "t1_cases.py"), os.path.join(dst, "tests", "t1_cases.py"))
        rs = os.path.join(os.path.dirname(tree), "rsilu")
        if os.path.isdir(rs):
            shutil.copytree(rs, os.path.join(sc, "rsilu"), ignore=ign)
        rc = _sub([os.path.join(dst, "tests", "t1_cases.py")], sc, os.path.join(out_dir, f"t1_{label}.log"))
        cases = _sha_tree(os.path.join(dst, "tests", "cases")) if os.path.isdir(os.path.join(dst, "tests", "cases")) else {}
        res["trees"][label] = {"tree": tree, "rc": rc, "n_files": len(cases),
                               "listing_sha256": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
                               "_cases": cases}
    a, b = res["trees"]["tree"].pop("_cases"), res["trees"]["pin"].pop("_cases")
    # 1.5.0 (step 4 part 4b, design_4b.md 5.4): the version bump rewrites the producer text "nnx-tfm <VERSION>" of every case file
    # that t1_cases.py writes through io.write_model; a file whose bytes differ from the pin's in exactly that text is "producer
    # only" (files_producer_only); the other differences are compared with 4a's expected list below
    with open(os.path.join(TC.ROOT, "python", "nnx_tfm", "spec.py")) as fh:
        tv = re.search(r'^VERSION = "([0-9.]+)"', fh.read(), re.M).group(1)
    cdir = {lab: os.path.join(out_dir, "t1_scratch", lab, "tfm", "tests", "cases") for lab in ("tree", "pin")}
    prod_only = []
    for k in sorted(k for k in set(a) & set(b) if a[k] != b[k]):
        with open(os.path.join(cdir["tree"], k), "rb") as fh:
            tb = fh.read()
        with open(os.path.join(cdir["pin"], k), "rb") as fh:
            pb = fh.read()
        if tb.replace(b"nnx-tfm " + tv.encode(), b"nnx-tfm 1.4.0") == pb:
            prod_only.append(k)
    res["tree_version"] = tv
    res["files_producer_only"] = prod_only
    res["files_differ"] = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and k not in prod_only)
    spec_t, spec_p = _sha_tree(os.path.join(TC.ROOT, "spec")), _sha_tree(os.path.join(os.path.abspath(pin_tree), "spec"))
    res["spec_differ"] = sorted(k for k in set(spec_t) | set(spec_p) if spec_t.get(k) != spec_p.get(k))
    # 1.5.0 (step 4 part 4a): the expected differences: index.json, the three slots that became valid RMS cases, and the files of
    # the new cases (the tree's ids minus the pin's: their case files and the new .bin files named after them)
    ids = {}
    for label in ("tree", "pin"):
        try:
            with open(os.path.join(out_dir, "t1_scratch", label, "tfm", "tests", "cases", "index.json")) as fh:
                ids[label] = {e["id"]: e["file"] for e in json.load(fh)}
        except (OSError, ValueError, KeyError, TypeError):
            ids[label] = {}
    new_ids = sorted(set(ids["tree"]) - set(ids["pin"]))
    new_files = {ids["tree"][i] for i in new_ids} | {k for k in a if k not in b and k.endswith(".bin") and k[:-4] in new_ids}
    res["new_cases"] = len(new_ids)
    res["files_differ_expected"] = sorted({"index.json", "s053.json", "s226.json", "s408.json"} | new_files)
    res["spec_differ_expected"] = ["golden/golden.json", "schema.json"]
    # 1.5.0 (design_4b.md 5.4): after the bump every pin case file stamped "nnx-tfm 1.4.0" (but the names of the list above) differs
    # in its producer only; with the tree at 1.4.0 none does. The stamp is matched without its closing quote: the case h012
    # ("unterminated", E_FORMAT) is a stamped file cut off right after the version
    stamped = []
    for k in sorted(b):
        with open(os.path.join(cdir["pin"], k), "rb") as fh:
            if b'"producer": "nnx-tfm 1.4.0' in fh.read():
                stamped.append(k)
    res["files_producer_only_expected"] = (sorted(set(stamped) - set(res["files_differ_expected"])) if tv != "1.4.0" else [])
    res["ok"] = bool(res["trees"]["tree"]["rc"] == 0 and res["trees"]["pin"]["rc"] == 0 and a and b and new_ids
                     and set(ids["pin"]) <= set(ids["tree"]) and res["files_differ"] == res["files_differ_expected"]
                     and res["spec_differ"] == res["spec_differ_expected"]
                     and res["files_producer_only"] == res["files_producer_only_expected"])
    return res


N1_CODE = r'''
import dataclasses, json, os, sys
tree, out = sys.argv[1:3]
sys.path[:0] = [os.path.join(tree, "python"), os.path.join(tree, "tests")]
import nnx_tfm.metal as M
import t15_api as API
import t15_common as TC
assert os.path.abspath(M.__file__).startswith(os.path.abspath(tree)), M.__file__
PIN8 = ("d", "H", "dh", "h", "ffn", "attn_bias", "ffn_bias", "eps")
res = {"grid": [], "rms": [], "ok": True}
for g in TC.GRID:
    s = API.block_shape(M, g)
    ref = M.BlockShape(**{k: g[k] for k in PIN8})
    row = {"name": g["name"], "to_dict": s.to_dict(), "repr_fields": [f.name for f in dataclasses.fields(s)],
           "eq_8key_ctor": s == ref, "shape_dict": TC.shape_dict(g), "compile_key": getattr(s, "compile_key", lambda: None)()
           if callable(getattr(s, "compile_key", None)) else None}
    res["ok"] &= row["eq_8key_ctor"] and list(row["to_dict"]) == list(PIN8) and list(row["shape_dict"]) == list(PIN8)
    res["grid"].append(row)
for g in getattr(TC, "RMS_GRID", []):
    s = API.block_shape(M, g)
    on = g.get("norm_bias") is True
    td, sd = s.to_dict(), TC.shape_dict(g)
    ok = (s.norm == "rmsnorm" and s.norm_bias is on and td.get("norm") == "rmsnorm" and ("norm_bias" in td) == on
          and sd.get("norm") == "rmsnorm" and ("norm_bias" in sd) == on and M.BlockShape.from_dict(td) == s
          and all(td[k] == g[k] for k in PIN8) and s.validate() is None)
    res["rms"].append({"name": g["name"], "norm": s.norm, "norm_bias": s.norm_bias, "to_dict": td, "shape_dict": sd, "ok": ok})
    res["ok"] &= ok
json.dump(res, open(out, "w"), indent=1, default=str)
'''


def part_n1(out_dir, pin_tree):
    """T7 round 3 (f): d/scratch/fix2/scripts/u_block_shape.py's checks (N1_CODE, the same statements) on both trees, compared."""
    if not pin_tree:
        raise ValueError("part n1 needs --pin-tree")
    outs = {}
    for label, tree in (("tree", TC.ROOT), ("pin", os.path.abspath(pin_tree))):
        op = os.path.join(out_dir, f"n1_{label}.json")
        rc = _sub(["-c", N1_CODE, tree, op], out_dir, os.path.join(out_dir, f"n1_{label}.log"))
        outs[label] = json.load(open(op)) if rc == 0 else {"ok": False, "grid": [], "rms": [], "rc": rc}
    t, p = outs["tree"], outs["pin"]
    K = ("to_dict", "compile_key", "shape_dict")
    tg, pg = {r["name"]: r for r in t["grid"]}, {r["name"]: r for r in p["grid"]}
    diff = sorted(n for n in tg if n in pg and any(tg[n][k] != pg[n][k] for k in K))
    res = {"tree_ok": t["ok"] is True, "pin_ok": p["ok"] is True, "grid_names_equal": sorted(tg) == sorted(pg), "n_grid": len(tg),
           "grid_differ": diff, "grid_equal": not diff and sorted(tg) == sorted(pg) and len(tg) > 0,
           "rms_count": len(t["rms"]) == len(TC.RMS_GRID) and len(p["rms"]) == 0,
           "rms_rows": [[r["name"], r["norm"], r["norm_bias"], r["ok"]] for r in t["rms"]]}
    res["ok"] = all(res[k] is True for k in ("tree_ok", "pin_ok", "grid_names_equal", "grid_equal", "rms_count"))
    return res


# ---------------------------------------------------------------- dry (no kernel compiled, no draw)
def _shape_of(M, g, norm=True):
    kw = dict(d=g["d"], H=g["H"], dh=g["dh"], h=g["h"], ffn=g["ffn"], attn_bias=g["attn_bias"], ffn_bias=g["ffn_bias"], eps=g["eps"])
    if norm:
        return API.block_shape(M, g)
    return M.BlockShape(**kw)


def _chk(M, g, B, C, K, ov, mk):
    out = {}
    for norm in (True, False):
        s, r = _shape_of(M, g, norm), API.run_shape(M, B, C, K)
        try:
            t = mk(M, s, r, ov)
            ok, reason, path = API.check(M, s, r, t)
            out["rms" if norm else "ln"] = [bool(ok), None if ok else str(reason)[:200]]
        except Exception as e:  # noqa: BLE001
            out["rms" if norm else "ln"] = [False, "raised " + repr(e)[:200]]
    return out


def part_dry(cases_sel=None, groups_sel=None):
    import t16_metal_bwd as BW
    M = API.metal()
    res = {"cases": [], "t15_grid": {}, "t16_grid": {}, "refused": [], "counts": {}, "parts": {}}
    for i, (g, B, C, K, kv) in enumerate(TC.rms_cases()):
        res["cases"].append([TC.rms_case_index(g, B, C, K, kv), F2.case_name(g, B, kv), g["name"], B, C, K, kv])
    n15 = nf15 = 0
    for cn, g, B, C, K, kv, rci, groups, arms in F2.grid_plan(cases_sel, groups_sel):
        av = {}
        for a, ov in arms:
            v = _chk(M, g, B, C, K, ov, FW.make_tuning)
            av[a] = v
            if not v["rms"][0] or v["rms"] != v["ln"]:
                res["refused"].append(["T15", cn, a, v])
        ok_arms = [a for a in av if av[a]["rms"][0]]
        acc = [gr for _, gr, inf in groups if not inf]
        inf_g = [gr for _, gr, inf in groups if inf]          # add3: the twins of an information group are information
        nfill = 2 * sum(1 for gr in acc if gr in F2.NAN_FILL_GROUPS)
        j, f_ = len(acc) * len(ok_arms) + nfill, len(inf_g) * len(ok_arms) + 2 * sum(1 for gr in inf_g if gr in F2.NAN_FILL_GROUPS)
        res["t15_grid"][cn] = {"arms": av, "groups": [gr for _, gr, _ in groups], "records_judged": j, "records_info": f_}
        n15, nf15 = n15 + j, nf15 + f_
    n16 = nf16 = 0
    for cn, g, B, C, K, kv, rci, groups, arms in B2.grid_plan(cases_sel, groups_sel):
        av = {}
        for a, ov in arms:
            v = _chk(M, g, B, C, K, ov, BW.make_tuning)
            av[a] = v
            if not v["rms"][0] or v["rms"] != v["ln"]:
                res["refused"].append(["T16", cn, a, v])
        ok_arms = [a for a in av if av[a]["rms"][0]]
        acc = [gr for _, gr, inf in groups if not inf]
        inf_g = [gr for _, gr, inf in groups if inf]          # add3: the twins of an information group are information
        nfill = 2 * sum(1 for gr in acc if gr in F2.NAN_FILL_GROUPS)
        j, f_ = len(acc) * len(ok_arms) + nfill, len(inf_g) * len(ok_arms) + 2 * sum(1 for gr in inf_g if gr in F2.NAN_FILL_GROUPS)
        res["t16_grid"][cn] = {"arms": av, "groups": [gr for _, gr, _ in groups], "records_judged": j, "records_info": f_}
        n16, nf16 = n16 + j, nf16 + f_
    res["counts"] = {"t15_grid_judged": n15, "t15_grid_info": nf15, "t16_grid_judged": n16, "t16_grid_info": nf16,
                     "n_cases": len(res["cases"])}
    P = res["parts"]
    lp = F2.limits_plan(cases_sel, groups_sel)
    P["fwd:limits_ill"] = {"judged": sum(len(F2.LIMITS_ARMS) for it in lp if not it[-1]),
                           "info": sum(len(F2.LIMITS_ARMS) for it in lp if it[-1])}
    P["fwd:model"] = {"judged": len(F2.MODEL_ROWS), "info": 0}
    mp = F2.mutation_plan(cases_sel, groups_sel)
    P["fwd:mutation"] = {"judged": sum(len(F2.MUT_VARIANTS) * len(it[-1]) for it in mp if not F2.is_info_r(it[7], it[1]["name"])),
                         "info": sum(len(F2.MUT_VARIANTS) * len(it[-1]) for it in mp if F2.is_info_r(it[7], it[1]["name"])),
                         "controls": len(mp) * len(F2.MUT_VARIANTS), "per_case": {}}
    for it in mp:
        P["fwd:mutation"]["per_case"][it[0]] = P["fwd:mutation"]["per_case"].get(it[0], 0) + len(F2.MUT_VARIANTS) * len(it[-1])
    P["fwd:determinism"] = {"judged": len(F2.DET_ROWS) * len(F2.DET_ARMS), "info": 0}
    P["fwd:compile"] = {"judged": len(F2.COMPILE_ROWS), "info": 0}
    P["fwd:grid"] = {"judged": n15, "info": nf15, "per_case": {cn: [v["records_judged"], v["records_info"]]
                                                               for cn, v in res["t15_grid"].items()}}
    P["bwd:grid"] = {"judged": n16, "info": nf16, "per_case": {cn: [v["records_judged"], v["records_info"]]
                                                               for cn, v in res["t16_grid"].items()}}
    bp = B2.mutation_plan(cases_sel, groups_sel)
    per_pair = len(B2.MUT_PATHS) * len(B2.WGRAD_MODES) * (1 + len(B2.MUT_BWD)) + \
        sum(1 for pn, _ in B2.MUT_PATHS for wm in B2.WGRAD_MODES if B2.onload_applies(pn, wm) is None)
    n_noop = sum(1 for pn, _ in B2.MUT_PATHS for wm in B2.WGRAD_MODES if B2.onload_applies(pn, wm) is not None) if bp else 0
    n_bp_info = sum(1 for it in bp if F2.is_info_r(it[7], it[1]["name"]))       # add3: amendment R's pairs
    P["bwd:mutation"] = {"judged": (len(bp) - n_bp_info) * per_pair, "noop": n_noop, "info": n_bp_info * per_pair, "pairs": len(bp),
                         "per_pair": per_pair,
                         "controls": len(bp) * len(B2.MUT_PATHS) * len(B2.WGRAD_MODES)}
    P["bwd:opcheck"] = {"judged": len(B2.OPCHECK_ROWS), "info": 0}
    P["bwd:determinism"] = {"judged": len(B2.DET_ROWS) * len(B2.det_arms()), "info": 0}
    P["bwd:compile"] = {"judged": len(B2.BLOCK_COMPILE_ROWS) + 2, "info": 0}
    P["bwd:model"] = {"judged": len(B2.t17_plan()), "info": 0}
    P["bwd:refcheck"] = {"judged": sum(1 for r in B2.refcheck_plan(None) if r[1] != "info"),
                         "info": sum(1 for r in B2.refcheck_plan(None) if r[1] == "info")}
    res["ok"] = not res["refused"]
    return res


# ---------------------------------------------------------------- a6predict (design_T.md T3.2)
MUST = 37.5                        # S2B-3 A6: WIDEN_K 30 x 1.25
CAND_KB = 16                       # t15_rule CAND_KB pin :83, t16c CAND_KB pin :100


def t15_cand(g, B, C, K, kv, mu):
    shape = TC.shape_dict(g)

    def run(x, p):
        x32 = x.float()
        p32 = {k: (v.float() if v is not None else None) for k, v in p.items()}
        fw = R.block_forward(x32, p32, shape, B, C, K, kv_only=kv, impl="blocked", k_block=CAND_KB, rms_mutation=mu)
        return fw["y"], {k: fw[k] for k in R.SAVED_NAMES if fw.get(k) is not None}      # mu kept (compare_rms checks it)
    return run


def t16_cand(g, B, C, K, kv, mu, functional):
    shape = TC.shape_dict(g)

    def run(x, p, dy):
        x32 = x.float()
        p32 = {k: (v.float() if v is not None else None) for k, v in p.items()}
        fw = R.block_forward(x32, p32, shape, B, C, K, kv_only=kv, impl="blocked", k_block=CAND_KB)
        fwb = dict(fw)
        if mu == "rms_onload_no_gain":                # the recompute path: no saved x~ (save.ln_out = recompute)
            fwb["xt1"] = fwb["xt2"] = x32.new_empty(0)
        gr = R.block_backward(fwb, x32, p32, shape, B, C, K, dy.float(), kv_only=kv, rms_mutation=mu)
        out = {k: v for k, v in fw.items() if k in R.SAVED_NAMES and v is not None}
        out["y"] = fw["y"]
        out.update({k: v for k, v in gr.items() if v is not None})
        out.pop("dhid", None)
        if not functional:
            for n in GC.INTER:
                out.pop(n, None)                      # the autograd recipe: avail = ()
        return out
    return run


def before_drop(met, suite):
    """S2B-21 O-T13 (a): bound_before_drop's two components in place of bound2 / boundinf wherever set (T15: the entry and its
    e2e "judged" dict; T16: the entry and its "e2e" dict). -> (metrics copy, number of dicts replaced)."""
    n = [0]

    def fix(m):
        if isinstance(m, dict) and m.get("bound_before_drop"):
            n[0] += 1
            b2, bi = m["bound_before_drop"]
            return dict(m, bound2=b2, boundinf=bi)
        return m
    out = {}
    for k, v in met.items():
        if not isinstance(v, dict):
            out[k] = v
            continue
        v2 = fix(v)
        if suite == "T15" and isinstance(v.get("e2e"), dict) and isinstance(v["e2e"].get("judged"), dict):
            v2 = dict(v2, e2e=dict(v["e2e"], judged=fix(v["e2e"]["judged"])))
        elif suite == "T16" and isinstance(v.get("e2e"), dict):
            v2 = dict(v2, e2e=fix(v["e2e"]))
        out[k] = v2
    return out, n[0]


def _sha_inputs(*ts):
    h = hashlib.sha256()
    for t in ts:
        if isinstance(t, dict):
            for k in R.PARAM_NAMES:
                v = t.get(k)
                h.update(b"None" if v is None else v.detach().double().contiguous().numpy().tobytes())
        else:
            h.update(t.detach().double().contiguous().numpy().tobytes())
    return h.hexdigest()


def a6_plan(ci0, cases_sel=None, groups_sel=None):
    """The mutation parts' tables (T2.2, T2.3; acceptance groups only) on the lane's block: items {suite, case, cell dict, group,
    seed, mutants}."""
    items = []
    for cn, g, B, C, K, kv, rci, grp, gi, muts in F2.mutation_plan(cases_sel, groups_sel):
        items.append({"suite": "T15", "case": cn, "g": g, "BCKkv": [B, C, K, kv], "group": grp,
                      "seed": F2.block_seed(ci0, rci, gi), "mutants": [m for m in muts if m is not None],
                      "info": F2.is_info_r(grp, g["name"])})
    for cn, g, B, C, K, kv, rci, bg, gi in B2.mutation_plan(cases_sel, groups_sel):
        items.append({"suite": "T16", "case": cn, "g": g, "BCKkv": [B, C, K, kv], "group": bg,
                      "seed": F2.block_seed(ci0, rci, gi), "mutants": list(B2.MUT_BWD) + [B2.ONLOAD],
                      "info": F2.is_info_r(bg, g["name"])})
    return items


def plan_from_file(path):
    """A plan of d/scratch/T/scripts/a6_plan_dev.py's format (gate (d) of T7 round 3: the dev block, T3.4's plan)."""
    P = json.load(open(path))
    items = []
    for it in P["items"]:
        g = dict(P["cells"][it["cell"]])
        if not g.get("norm_bias"):
            g.pop("norm_bias", None)                  # cell dicts carry norm_bias only when on (S2B-1 (1))
        B, C, K, kv = g["case"]
        items.append({"suite": it["suite"], "case": it["cell"], "g": g, "BCKkv": [B, C, K, kv], "group": it["group"],
                      "seed": it["seed"], "mutants": list(it["mutants"])})
    return items


def part_a6predict(ci0, plan_items, tree_hash):
    GC.STRICT_LN[:] = [True]                          # the suite default under which the Metal mutation part judges (--strict-ill)
    rows, problems, inputs_sha, s41 = [], [], {}, {"rs1_entries_outside_large_offset": 0, "torch_cpu_kept": 0,
                                                    "torch_cpu_not_kept": 0, "torch_cpu_status": {}, "single_source": 0}
    for it in plan_items:
        suite, cn, g, grp, seed = it["suite"], it["case"], it["g"], it["group"], it["seed"]
        B, C, K, kv = it["BCKkv"]
        ill = TC.ill_conditioned(grp)
        if suite == "T15":
            x, p, info = TC.draw_input(g, B, C, K, grp, seed)
            Rf, base = FW.reference_set(g, B, C, K, kv, x, p, grp)
            pool = FW.Pool(g, B, C, K, kv, grp, seed)
            keep = FW.nan_keep(info, B, C, K, kv)
            inputs_sha[f"T15|{cn}|{grp}"] = _sha_inputs(x, p)
        else:
            x, p, info, dy = GC.draw_case(g, B, C, K, kv, grp, seed)
            Rf, base = GC.reference_set(g, B, C, K, kv, x, p, grp, dy)
            pool = GC.Pool(g, B, C, K, kv, grp, seed)
            keep = GC.nan_keep(info, B, C, K, kv)
            inputs_sha[f"T16|{cn}|{grp}"] = _sha_inputs(x, p, dy)
        for mu in [None] + list(it["mutants"]):
            r = {"suite": suite, "case": cn, "group": grp, "seed": seed, "mutant": mu or "control", "info": it.get("info") is True}
            try:
                if suite == "T15":
                    cf = t15_cand(g, B, C, K, kv, mu)
                    y, saved = cf(x, p)

                    def extra(cf=cf):
                        return [(*cf(x_, p_), Rf_, base_, keep_) for x_, p_, info_, Rf_, base_, keep_ in pool.inputs()]
                    fails, met = FW.compare(y, saved, Rf, base, kv, keep, extra=extra)
                    r["mu_exact"] = met.pop("_mu_exact", None)
                    r["zero_rows_exact"] = met.pop("_zero_rows_exact", None)
                    w_after = FW.seeds_worst(met)
                    met_bd, n_bd = before_drop(met, "T15")
                    w = FW.seeds_worst(met_bd)
                    if grp not in TC.LARGE_OFFSET and isinstance(met.get("rs1"), dict):
                        st = ((Rf.get("_torch_ln_stats") or {}).get("torch_cpu") or {}).get("xt1")
                        s41["rs1_entries_outside_large_offset"] += 1
                        s41["torch_cpu_kept" if st == "kept" else "torch_cpu_not_kept"] += 1
                        s41["torch_cpu_status"][str(st)] = s41["torch_cpu_status"].get(str(st), 0) + 1
                        s41["single_source"] += bool(met["rs1"].get("single_source"))
                else:
                    cf = t16_cand(g, B, C, K, kv, mu, functional=ill)
                    c = cf(x, p, dy)
                    avail = GC.INTER if ill else ()
                    fails, met = GC.compare(c, Rf, base, grp, keep=keep, extra=pool.runner(cf), avail=avail)
                    w_after = GC.worst_ratio(met)
                    met_bd, n_bd = before_drop(met, "T16")
                    w = GC.worst_ratio(met_bd)
                r.update(ratio=w[0], entry=w[1], ratio_after_drop=w_after[0], entry_after_drop=w_after[1], n_before_drop=n_bd,
                         fails=fails[:8], ok=not fails,
                         per_entry={k: TC.ratio_of(v) for k, v in sorted(met.items()) if isinstance(v, dict) and "einf" in v})
                if mu is not None:
                    r["must_catch"] = bool(r["ratio"] >= MUST) and not r["info"]       # T1.6 (3); add3: never an info pair
            except Exception as e:  # noqa: BLE001
                r.update(error=repr(e)[:400], tb=traceback.format_exc()[-1500:])
                problems.append(f"{suite} {cn} {grp} {mu}: {repr(e)[:200]}")
            rows.append(r)
            print(f"a6predict {suite} {cn:10s} {grp:12s} {str(mu):22s} ratio {r.get('ratio')} {r.get('entry')} ok {r.get('ok')}",
                  flush=True)
    mutants = sorted({r["mutant"] for r in rows if r["mutant"] != "control"})
    must = sorted([r["suite"], r["mutant"], r["case"], r["group"]] for r in rows if r.get("must_catch"))
    per_mut = {m: sum(1 for r in rows if r["mutant"] == m and r.get("must_catch")) for m in mutants}
    ctl = [r for r in rows if r["mutant"] == "control"]
    return {"ok": not problems and bool(rows), "rows": rows, "must_catch": must, "must_catch_per_mutant": per_mut,
            "every_mutant_has_must_catch": bool(mutants) and all(v > 0 for v in per_mut.values()),
            "controls_ok_cpu": all(r.get("ok") for r in ctl), "n_rows": len(rows), "n_controls": len(ctl),
            "must_catch_threshold": MUST, "inputs_sha256": inputs_sha, "tree_hashes": tree_hash, "problems": problems,
            "info_s2b41": s41}


def tree_listing_sha():
    """sha256 of the listing (relative path, sha256) of this tree's python/ and tests/*.py at the run's start."""
    lst = {}
    for sub in ("python",):
        for k, v in _sha_tree(os.path.join(TC.ROOT, sub)).items():
            lst[os.path.join(sub, k)] = v
    for f in sorted(os.listdir(os.path.join(TC.ROOT, "tests"))):
        if f.endswith(".py"):
            lst[os.path.join("tests", f)] = hashlib.sha256(open(os.path.join(TC.ROOT, "tests", f), "rb").read()).hexdigest()
    return {"n_files": len(lst), "sha256": hashlib.sha256(json.dumps(lst, sort_keys=True).encode()).hexdigest()}


# ---------------------------------------------------------------- main (T2.4 (j))
PARTS = ("a1", "a2", "a3", "a6v", "export", "t1", "n1", "dry", "a6predict")
LANE_CPU_PARTS = ("a1", "a2", "a3", "a6v", "export", "t1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rms-ci0", type=int, required=True, help="the block's base (design_T.md T1.3); no default")
    ap.add_argument("--out", required=True, help="output directory (the test modules' roots are set under it); with --part "
                    "a6predict alone the output FILE of design_T.md T3.2 (roots set under its directory)")
    ap.add_argument("--part", default=",".join(LANE_CPU_PARTS))
    ap.add_argument("--pin-tree", default="", help="t1 / n1: the unedited tree to compare with")
    ap.add_argument("--plan", default="", help="a6predict: a plan file (a6_plan_dev.py's format) instead of the lane's tables")
    ap.add_argument("--cases", default="")
    ap.add_argument("--groups", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if os.environ.get("SKIP_MPS") != "1":
        ap.error("t2b_rms_cpu.py runs on the CPU only: SKIP_MPS=1 (design_T.md T2.5)")
    parts = [p_ for p_ in a.part.split(",") if p_]
    a6_alone = parts == ["a6predict"]
    out_dir = F2.set_roots(os.path.dirname(os.path.abspath(a.out)) if a6_alone else a.out)
    cs, gs = F2._sel(a.cases), F2._sel(a.groups)
    N = a.rms_ci0
    res = F2.header(a, "t2b_rms_cpu")
    th = tree_listing_sha()
    res["tree_hashes_start"] = th
    fns = {"a1": lambda: part_a1(N), "a2": lambda: part_a2(N), "a3": part_a3, "a6v": part_a6v,
           "export": lambda: part_export(N, out_dir), "t1": lambda: part_t1(out_dir, a.pin_tree),
           "n1": lambda: part_n1(out_dir, a.pin_tree), "dry": lambda: part_dry(cs, gs),
           "a6predict": lambda: part_a6predict(N, plan_from_file(a.plan) if a.plan else a6_plan(N, cs, gs), th)}
    F2.run_parts(res, parts, fns, ())
    if a6_alone:      # T3.2: --out FILE holds the predictor's result alone, deterministic (no time field): two runs equal byte for byte
        r6 = {k: v for k, v in res["parts"]["a6predict"].items() if k != "seconds"}
        with open(a.out, "w") as f:
            json.dump(r6, f, indent=1, sort_keys=True, default=str)
        print(f"wrote {a.out} records={len(r6.get('rows') or [])}", flush=True)
        return 0
    F2.write_output(res, out_dir, "t2b_rms_cpu", parts, a.tag)
    return 0


if __name__ == "__main__":
    F2.entry(main)
