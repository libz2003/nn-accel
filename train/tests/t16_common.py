"""Shared parts of the T16 / T17 tests (DESIGN-metal.md §5, §7, §8.3): the gradient rule (step 2), its float64 references and
float32 baselines, the stage-local backward references, the backward candidates (Metal, mock) and the pooled runs.

THE GRADIENT RULE ("g1"; runs/metal-tfm/step2/tests/rule.md, deviation item of step 2) = the forward rule "d1" of t15_common
(deviations 46, 60, 68) carried over to the gradients, nothing loosened:
  tensors   dx and the 12 parameter gradients (GRADS; an absent bias has none), plus the backward stage outputs the candidate
            exposes (INTER: du, dxmid, do of G1, dqkv of G2; judged when present).
  loss      <y, dy> (y.backward(dy)), never sum(): dy random gaussian ("gauss") or with a large common component ("common":
            DY_COMMON + N(0, 1) on every element).
  R         float64 autograd through reference.block_forward(impl "exact") (checked against the explicit float64 backward to
            ~1e-15, step2/tests/val_reference.json).
  baselines torch CPU float32 and torch MPS float32 (autograd through reference.block_forward(impl "torch"); MPS not in the
            large-offset groups, §7), blocked CPU = baseline 3 = reference.block_forward(impl "blocked", k_block 8) followed by
            reference.block_backward (Metal's order: k_block 1, Metal's row blocks, the two-level colsum tree, the segmented
            weight-gradient order). In TC.ILL_CONDITIONED also blocked MPS (the same on MPS, deviation 46 (a)) and blocked_seq
            (forward k_block 1 + the same backward, deviation 60 (a)). Which counts where: TC.baseline_counts(group, name, impl).
  bound     FACTOR 4 x the worst counting baseline's error + 2^-22 (e2) / 2^-20 (e∞); n >= 256: e2 AND e∞ on the run;
            n < 256: e∞ pooled over POOL_SEEDS = 8 runs (own input + 7 fresh draws of x, the parameters AND dy; TC.pool_seed).
  ill-conditioned groups (TC.ILL_CONDITIONED): every tensor judged stage-locally AND end to end (fail names "<t>" and
            "e2e:<t>"). Stage-local = against the float64 backward math applied to that implementation's OWN float32 stage inputs
            (bwd_local): its saved forward tensors (u, xmid, mu2 / rs2, xt2, hid, o, qkv, mu1 / rs1, xt1; mu / rs: its own when it
            has them, else the exact statistics of its own xmid / x) and its own upstream gradients du / dxmid / do / dqkv where
            the CANDIDATE exposes them (`avail`); a stage whose upstream gradient the candidate does not expose is chained in
            float64 from the nearest exposed one (dy at the latest). Every baseline is judged by the same recipe (same avail).
            The attention stage's reference recomputes P exactly from qkv_i (lse / o of the implementation are not used).
Other groups: end to end only (dev46 = d1 there).
Fix round 4 (main session 2026-11-09 ~03:30; deviations 91-96): relu derivative 1 only where u > 0 for every implementation and R
(D1); the rule fails closed ("unjudged:<t>:...": non-finite bound, or R non-finite where every counting baseline is finite; the
float64 R has stable gate derivatives, D3); torch_mps does not count in TC.MPS_LN_UNFIT (scale_1e-3, const_rows) and every judged
tensor has the baseline-unfit guard (TC.unfit_guard, D2); the NNX_T16_KINK_POOLED switch is gone (D4); with per-baseline
references the candidate's errors are normalised by R_orig's scale (D5).
Fix round 5 (main session 2026-11-09 ~07:00): E1 FTZ-aware reference (R_ftz per run when an input / parameter is a float32
subnormal; every implementation against the closer of its R and R_ftz, TC.rule Rftz= / rule_pooled Rftzs=); E2 the widening guard
(TC.widen_guard, K = 30; replaces D2's guard); E3 the exclusion table (TC.EXCLUSIONS via counts(kind, avail)); E4 the
positional stage-local fail-closed check (TC.errors_nxp / local_unjudged).
Fix round 5 part C (main session 2026-11-09 ~11:15, decision E3-c (a+), deviation 97): the blocked baselines (blocked_cpu,
blocked_seq, blocked_mps) model Metal's DEFAULT G2 formulation (reference.attn_backward: dh_dot dh sums in Metal's resolved lane order -- deviation 98, lanes 1 = index order -- renorm, dsum)
and take the arm's Tuning values of bwd_attn.renorm / bwd_attn.dsum (attn_opts; reference_set(..., attn=) / Pool(..., attn=)):
an arm that overrides them is judged against blocked baselines with the same values (t16_metal_bwd.part_grid / part_mutation)."""

import math
import os
import sys

import torch

import t15_common as TC

R = TC.load_reference()
MPS = torch.device("mps")
# verify F7 (step 2 fix): verifiers can redirect the T16 / T17 outputs and the fit run directories (default: common/tests/out and,
# since 2026-12-04, train/tmp/t16-fit inside the repository, ignored by git; before, a folder of the Wizard project's step-2 records)
TC.OUT = os.environ.get("NNX_T16_OUT", TC.OUT)
FIT_ROOT = os.environ.get("NNX_T16_FIT_ROOT", os.path.join(TC.ROOT, "tmp", "t16-fit"))
# verify N6: the largest torch.mps.driver_allocated_memory() sampled at free_mps() calls (recorded in the outputs as
# mps_driver_allocated_max_sampled_GB since fix round 2, R6; not a peak)
MPS_PEAK = [0]
GRADS = R.GRAD_NAMES                                   # dx, dln1_w, dln1_b, dw_qkv, db_qkv, dw_proj, db_proj, dln2_w, ...
INTER = ("du", "dxmid", "do", "dqkv")
QROW = ("du", "dxmid", "do")                           # query-row tensors (B*K rows in a kv_only layer)
DY_KINDS = ("gauss", "common")
DY_COMMON = 1.0e3
RULE = "g1"
KINK_RULE = "73e-v2"                                  # relu kinks: every implementation against its own branch (fix round 3)
KB_BLOCKED = 8                                         # the forward of blocked_cpu / blocked_mps (as t15's reference_set)
ATTN_KNOBS = ("bwd_attn.renorm", "bwd_attn.dsum", "bwd_attn.sum_block") + TC.LANE_KNOBS   # what the blocked baselines follow


def attn_opts(ov=None, g=None, B=None, C=None, K=None, kv=False, group=None):
    """The blocked baselines' attention numerics for an arm's Tuning overrides ov (dotted names; None / {} = the defaults):
    {"attn_renorm": bwd_attn.renorm, "attn_dsum": bwd_attn.dsum, "attn_sum_block": bwd_attn.sum_block (morder_cpu's G2 only),
    "fwd_lanes" / "attn_lanes": the forward / backward attention dot lanes (TC.arm_lanes of the case g, B, C, K, kv; None when no
    case is given = reference.default_attn_lanes)}, each the arm's value if it sets it, else the defaults (defaults.DEFAULTS /
    the defaults.py Tuning; read, not hard-coded). Fix round 5 part C, E3-c (a+) item 4; lanes: deviation 98.
    Fix round 6, F11 (C7): "wgrad_mode" = defaults.REF_WGRAD_OF_ARM[the arm's wgrad.mode] (else DEFAULTS["wgrad.mode"]), the weight-
    gradient mode of blocked_mps ONLY (reference_set; blocked_cpu / blocked_seq / morder_cpu / the shadow chain stay on
    defaults.REF_WGRAD_MODE); group: the input group when known -- outside TC.ILL_CONDITIONED no blocked_mps is built, so the mode
    is REF_WGRAD_MODE there (the arm then shares the default comparators, attn_key)."""
    D_ = R._DF.DEFAULTS
    ov = ov or {}
    fl = bl = None
    if g is not None:
        fl, bl = TC.arm_lanes(g, B, C, K, kv, ov)
    wm = R._DF.REF_WGRAD_OF_ARM[ov.get("wgrad.mode", D_["wgrad.mode"])]
    if group is not None and not ill(group):
        wm = R._DF.REF_WGRAD_MODE
    return {"attn_renorm": ov.get("bwd_attn.renorm", D_["bwd_attn.renorm"]), "attn_dsum": ov.get("bwd_attn.dsum", D_["bwd_attn.dsum"]),
            "attn_sum_block": ov.get("bwd_attn.sum_block", D_["bwd_attn.sum_block"]), "fwd_lanes": fl, "attn_lanes": bl,
            "wgrad_mode": wm}


def attn_key(attn):
    """Hashable key of an attn_opts dict (None = the defaults): (renorm, dsum, forward lanes, backward lanes, sum_block), plus
    ("wgrad", mode) only when blocked_mps's weight-gradient mode is not defaults.REF_WGRAD_MODE (fix round 6, F11: the kernel arms'
    key and records are unchanged)."""
    a = attn_opts() if attn is None else attn
    k = (bool(a["attn_renorm"]), str(a["attn_dsum"]), a.get("fwd_lanes"), a.get("attn_lanes"), a.get("attn_sum_block"))
    wm = a.get("wgrad_mode") or R._DF.REF_WGRAD_MODE
    return k if wm == R._DF.REF_WGRAD_MODE else k + (("wgrad", wm),)
CAND_KB = 16                                           # the mock candidate's forward (not a baseline: independent control)


def mps_ok():
    return os.environ.get("SKIP_MPS") != "1" and torch.backends.mps.is_available()


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def free_mps():
    sync()
    if torch.backends.mps.is_available():
        try:
            MPS_PEAK[0] = max(MPS_PEAK[0], int(torch.mps.driver_allocated_memory()))
        except Exception:  # noqa: BLE001
            pass
        torch.mps.empty_cache()


def to(p, dtype, device):
    return {k: (v.to(device=device, dtype=dtype) if v is not None else None) for k, v in p.items()}


def split_group(bgroup):
    """'offset_1e4' -> ('offset_1e4', 'gauss'); 'gauss/w1+dyc' -> ('gauss/w1', 'common')."""
    if bgroup.endswith("+dyc"):
        return bgroup[:-4], "common"
    return bgroup, "gauss"


def ill(bgroup):
    return TC.ill_conditioned(split_group(bgroup)[0])


def gen_dy(rows, d, kind, gen):
    z = torch.randn(rows, d, generator=gen, dtype=torch.float64)
    if kind == "common":
        z = z + DY_COMMON
    return z.float().double()


def dy_gen(seed):
    return torch.Generator().manual_seed(int(seed) * 7 + 3)


def draw_case(g, B, C, K, kv, bgroup, seed):
    """Fresh (x, p, info, dy) for one run of a case (TC.draw_input + dy from its own generator)."""
    grp, kind = split_group(bgroup)
    x, p, info = TC.draw_input(g, B, C, K, grp, seed)
    rows = B * K if kv else B * (C + K)
    return x, p, info, gen_dy(rows, g["d"], kind, dy_gen(seed))


def nan_keep(info, B, C, K, kv):
    b = info.get("nan_sample")
    if b is None:
        return None
    N = B * (C + K)
    xr, qr = TC.sample_rows(b, B, C, K, kv)
    xm = torch.ones(N, dtype=torch.bool)
    xm[xr] = False
    qm = torch.ones(B * K if kv else N, dtype=torch.bool)
    qm[qr] = False
    return xm, qm


def rows_for(nm, keep):
    if keep is None:
        return None
    if nm in ("dx", "dqkv"):
        return keep[0]
    if nm in QROW:
        return keep[1]
    return None                          # parameter gradients: whole tensor (NaN classes compared by TC.errors)


def _sel(t, rows):
    return t if rows is None else t[rows]


def _cpu(t):
    return t.detach().cpu() if torch.is_tensor(t) else t


# ------------------------------------------------------------------------------------------------ references and baselines
def autograd_set(x, p, shape, B, C, K, kv, dy, impl, device, dtype, kink=None):
    """Autograd through reference.block_forward(impl) ("exact" in float64 = R; "torch" in float32 = the torch baselines) with
    y.backward(dy). -> dict: the forward tensors (SAVED names, detached, CPU), GRADS and INTER (CPU).
    kink (relu only; see kink_consistent): (mask [rows of u, h] bool, positive [same] bool): at the masked elements the relu
    derivative is taken as 1 where positive else 0 (instead of from this run's own u), i.e. du = dhid there or 0."""
    xr = x.to(device=device, dtype=dtype).clone().requires_grad_(True)
    pr = {k: (v.to(device=device, dtype=dtype).clone().requires_grad_(True) if v is not None else None) for k, v in p.items()}
    with torch.enable_grad():
        fw = R.block_forward(xr, pr, shape, B, C, K, kv_only=kv, impl=impl)
        for nm in ("u", "xmid", "o", "qkv", "hid"):
            fw[nm].retain_grad()
        if kink is not None:
            km, kpos = (t.to(device) for t in kink)
            hold = {}

            def _hid_hook(g):
                hold["dhid"] = g
                return g

            def _u_hook(g):
                g = g.clone()
                g[km] = torch.where(kpos[km], hold["dhid"][km], torch.zeros_like(g[km]))
                return g
            fw["hid"].register_hook(_hid_hook)
            fw["u"].register_hook(_u_hook)
        fw["y"].backward(dy.to(device=device, dtype=dtype))
    out = {k: _cpu(v) for k, v in fw.items() if k in R.SAVED_NAMES and v is not None}
    out["y"] = _cpu(fw["y"])
    out["dx"] = _cpu(xr.grad)
    for n in R.PARAM_NAMES:
        out["d" + n] = _cpu(pr[n].grad) if pr[n] is not None else None
    out.update(du=_cpu(fw["u"].grad), dxmid=_cpu(fw["xmid"].grad), do=_cpu(fw["o"].grad), dqkv=_cpu(fw["qkv"].grad),
               dhid=_cpu(fw["hid"].grad))
    if impl == "torch":
        # torch's own LN statistics (what its LN backward uses): torch.native_layer_norm on the same float32 input and device
        # returns (out, mean, rstd); kept only when out is bit-identical to the forward's x~ (= the same computation)
        eps = R.shape_of(shape)["eps"]
        d = x.shape[1]
        for xin, xt_nm, mu_nm, rs_nm, w, b in ((xr, "xt1", "mu1", "rs1", pr["ln1_w"], pr["ln1_b"]),
                                               (fw["xmid"], "xt2", "mu2", "rs2", pr["ln2_w"], pr["ln2_b"])):
            with torch.no_grad():
                o_, m_, r_ = torch.native_layer_norm(xin.detach(), (d,), None if w is None else w.detach(),
                                                     None if b is None else b.detach(), eps)
            if torch.equal(_cpu(o_), out[xt_nm]):
                out[mu_nm], out[rs_nm] = _cpu(m_).reshape(-1), _cpu(r_).reshape(-1)
            else:
                out.setdefault("_notes", []).append(f"{xt_nm}: native_layer_norm not bit-identical, exact stats used")
    if impl == "torch" and R.shape_of(shape).get("norm") == "rmsnorm":     # step 2b (design_R.md S10): torch's own RMS rstd
        # torch._fused_rms_norm on the same float32 input and device -> (out, rstd); rs1 / rs2 kept only when out (+ b) is
        # bit-identical to the forward's x~; no rstd from the op (MPS, decisions.md S2B-41) or not bit-identical: no statistic,
        # a named note (never a derived value); nothing for mu (S5). A LayerNorm statistic the block above could keep only if
        # native_layer_norm's out equalled the RMS x~ bit for bit is no RMS statistic: dropped first.
        for k_ in ("mu1", "rs1", "mu2", "rs2"):
            out.pop(k_, None)
        eps_r = R.shape_of(shape)["eps"]
        for xin, xt_nm, rs_nm, w, b in ((xr, "xt1", "rs1", pr["ln1_w"], pr["ln1_b"]),
                                        (fw["xmid"], "xt2", "rs2", pr["ln2_w"], pr["ln2_b"])):
            with torch.no_grad():
                o_, r_ = torch._fused_rms_norm(xin.detach(), [x.shape[1]], None if w is None else w.detach(), eps_r)
                if b is not None:
                    o_ = o_ + b.detach()
            if r_ is None:
                out.setdefault("_notes", []).append(f"{xt_nm}: {TC.TORCH_RMS_NO_RSTD}: _fused_rms_norm gave no rstd, no statistic")
            elif not torch.is_tensor(r_) or r_.numel() != xin.shape[0]:
                out.setdefault("_notes", []).append(f"{xt_nm}: {TC.TORCH_RMS_RSTD_SHAPE}: no statistic")
            elif torch.equal(_cpu(o_), out[xt_nm]):
                out[rs_nm] = _cpu(r_).reshape(-1)
            else:
                out.setdefault("_notes", []).append(f"{xt_nm}: _fused_rms_norm not bit-identical, no statistic")
    return out


R_CHUNK_ROWS = 4096       # the float64 R is computed in blocks of whole samples of at most this many rows (X B512: 2.7 GB peak)


def autograd_set_chunked(x, p, shape, B, C, K, kv, dy, kink=None):
    """R (float64 autograd, impl exact) in blocks of whole samples: row-wise gradients placed back, parameter gradients summed in
    float64 (exact to float64 rounding). Only the gradients (GRADS, INTER) are returned (R's forward tensors are never read)."""
    N = B * (C + K)
    nb = max(1, R_CHUNK_ROWS // (C + K))
    if nb >= B:
        return autograd_set(x, p, shape, B, C, K, kv, dy, "exact", "cpu", torch.float64, kink=kink)
    out = {}
    for b0 in range(0, B, nb):
        b1 = min(B, b0 + nb)
        ix = torch.cat([torch.arange(b0 * C, b1 * C), torch.arange(B * C + b0 * K, B * C + b1 * K)])
        iq = torch.arange(b0 * K, b1 * K) if kv else ix
        ksub = None if kink is None else tuple(t[iq] for t in kink)       # u has the query rows (iq)
        sub = autograd_set(x[ix], p, shape, b1 - b0, C, K, kv, dy[iq], "exact", "cpu", torch.float64, kink=ksub)
        for nm in GRADS + INTER:
            t = sub.get(nm)
            if t is None:
                out.setdefault(nm, None)
                continue
            if nm in ("dx", "dqkv"):
                out.setdefault(nm, torch.zeros((N,) + tuple(t.shape[1:]), dtype=t.dtype))[ix] = t
            elif nm in QROW:
                out.setdefault(nm, torch.zeros((dy.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype))[iq] = t
            else:
                out[nm] = t if out.get(nm) is None else out[nm] + t
        del sub
    return out


def blocked_set(x, p, shape, B, C, K, kv, dy, kb_fwd, device, mutation=None, near=None, fwd_lanes=None, attn_sum_block=None,
                ln_form=None, **bw):
    """Forward reference.block_forward(impl "blocked", k_block kb_fwd, attn_lanes fwd_lanes) + reference.block_backward (Metal
    order) in float32 on device. -> dict like autograd_set (CPU). bw: block_backward's keywords (row blocks; attn_renorm /
    attn_dsum / attn_lanes / attn_g2, see attn_opts; absent -> the defaults). attn_sum_block: used by morder_set only. ln_form
    (fix round 6, F5 shadow (c)): the forward's LayerNorm form (None = block_forward's default for impl "blocked")."""
    x32 = x.to(device=device, dtype=torch.float32)
    p32 = to(p, torch.float32, device)
    fw = R.block_forward(x32, p32, shape, B, C, K, kv_only=kv, impl="blocked", k_block=kb_fwd, attn_lanes=fwd_lanes,
                         ln_form=ln_form)
    gr = R.block_backward(fw, x32, p32, shape, B, C, K, dy.to(device=device, dtype=torch.float32), kv_only=kv,
                          mutation=mutation, near=near, **bw)
    out = {k: _cpu(v) for k, v in fw.items() if k in R.SAVED_NAMES and v is not None}
    out["y"] = _cpu(fw["y"])
    out.update({k: _cpu(v) for k, v in gr.items()})
    return out


def morder_set(x, p, shape, B, C, K, kv, dy, att):
    """The morder_cpu baseline (fix round 5 part C, decision 6' (a), deviation 99): blocked_cpu (forward k_block KB_BLOCKED at the
    arm's forward lanes, the same G1 / G3) with G2 = the attention unit test's INDEPENDENT Metal-order emulator
    t16_attn_bwd_unit.metal_order_dqkv at the arm's backward lanes, renorm, dsum and sum_block (att = attn_opts of the arm)."""
    import t16_attn_bwd_unit as AU          # lazy: AU imports t15_common only (no MPS work at import)
    gH = {"H": shape["H"], "dh": shape["dh"]}
    sb = att.get("attn_sum_block")
    sb = R._DF.DEFAULTS["bwd_attn.sum_block"] if sb is None else sb

    def g2(qkv, lse, o, do, B_, C_, K_, H, dh, kv_only=False, mutation=None, near=None, renorm=None, dsum=None, lanes=None):
        if mutation is not None or near is not None:
            raise ValueError("morder_cpu: no mutations")
        rn = R._DF.DEFAULTS["bwd_attn.renorm"] if renorm is None else renorm
        ds = R._DF.DEFAULTS["bwd_attn.dsum"] if dsum is None else dsum
        ln = R.default_attn_lanes(dh, backward=True) if lanes is None else lanes
        return AU.metal_order_dqkv(qkv, lse, o, do, gH, B_, C_, K_, kv_only, ln, rn, ds, sb=sb)
    a = {k: v for k, v in att.items() if k != "attn_sum_block"}
    a["wgrad_mode"] = R._DF.REF_WGRAD_MODE          # fix round 6, F11: only blocked_mps follows the arm's wgrad.mode
    return blocked_set(x, p, shape, B, C, K, kv, dy, KB_BLOCKED, "cpu", attn_g2=g2, **a)


# ------------------------------------------------------------------------------------------------ G2 conformance (fix round 6, F9)
G2CONF_ENV_JUDGED = "NNX_G2CONF_JUDGED"
G2CONF_ENV_TAU = "NNX_G2CONF_TAU"
G2CONF_INPUTS = ("qkv", "lse", "o", "do", "dqkv")


def g2conf_cfg():
    """(judged, tau): defaults.G2_CONF_JUDGED / G2_CONF_TAU, overridden by the env G2CONF_ENV_JUDGED ("0" / "1") and
    G2CONF_ENV_TAU (a float). Judged with tau None fails closed (compare)."""
    j = os.environ.get(G2CONF_ENV_JUDGED)
    if j is None or j == "":
        judged = bool(R._DF.G2_CONF_JUDGED)
    elif j in ("0", "1"):
        judged = j == "1"
    else:
        raise ValueError(f"{G2CONF_ENV_JUDGED}={j!r}: '0' or '1'")
    t = os.environ.get(G2CONF_ENV_TAU)
    tau = R._DF.G2_CONF_TAU if (t is None or t == "") else float(t)
    return judged, tau


def g2conf_of(c, attn, inp):
    """F9: the G2 conformance of ONE run of an implementation c (dict with qkv, lse, o, do, dqkv): max|c's dqkv - E| / max|E|,
    E = t16_attn_bwd_unit.metal_order_dqkv on c's OWN qkv / lse / o / do at the arm's backward lanes / renorm / dsum / sum_block
    (attn = the run's attn_key, Rf["_attn"]; lanes None -> reference.default_attn_lanes, sum_block None -> the default). One
    max-based normalisation. -> {"value", "num", "den", "n_diff", "n"} or {"value": None, "missing": [names]}. A non-finite
    difference gives value NaN (never a pass)."""
    import t16_attn_bwd_unit as AU          # lazy, as morder_set
    miss = [n for n in G2CONF_INPUTS if not _have(c.get(n))]
    if miss or attn is None:
        return {"value": None, "missing": miss + ([] if attn is not None else ["_attn"])}
    s = R.shape_of(inp["shape"])
    renorm, dsum, _fl, bl, sb = attn[:5]
    bl = R.default_attn_lanes(s["dh"], backward=True) if bl is None else bl
    sb = R._DF.DEFAULTS["bwd_attn.sum_block"] if sb is None else sb
    f32 = lambda t: _cpu(t).float().contiguous()  # noqa: E731
    emu = AU.metal_order_dqkv(f32(c["qkv"]), f32(c["lse"]), f32(c["o"]), f32(c["do"]), {"H": s["H"], "dh": s["dh"]}, inp["B"],
                              inp["C"], inp["K"], inp["kv"], int(bl), bool(renorm), str(dsum), sb=sb)
    d = f32(c["dqkv"])
    if d.shape != emu.shape:
        return {"value": None, "missing": [f"dqkv shape {tuple(d.shape)} vs {tuple(emu.shape)}"]}
    diff = (d.double() - emu.double()).abs()
    num = float(diff.max()) if diff.numel() else 0.0
    if not bool(torch.isfinite(diff).all()):
        num = float("nan")
    den = float(emu.double().abs().max()) if emu.numel() else 0.0
    val = num / den if den > 0 else (0.0 if num == 0 else float("nan") if num != num else float("inf"))
    return {"value": val, "num": num, "den": den, "n_diff": int((d != emu).sum()), "n": int(d.numel())}


def g2conf_summary(items, attn, dqkv_bound=None):
    """F9: the record field of the runs a local dqkv judge used (run 0, + the pooled runs when dqkv is pooled): value = max num /
    max den (one max-based normalisation over the runs), the per-run values, the cfg (judged, tau) and -> (field, reasons).
    Fix round 6 part A6 (main-decisions.md M6-51 (a), the inputs of D6' gate (b'); a recording fix): aligned with "runs", "nums"
    and "dens" = each run's g2conf_of num / den (None for a missing run), and "dqkv_bound" = the bound the record's LOCAL dqkv
    judge used ({"boundinf", "bound2", "pooled", "n_runs"}; None when that judge did not run), passed by _g2conf_finish."""
    judged, tau = g2conf_cfg()
    miss = [it.get("missing") for it in items if it.get("value") is None]
    nums = [it["num"] for it in items if it.get("value") is not None]
    dens = [it["den"] for it in items if it.get("value") is not None]
    val = None
    if not miss and nums:
        num = TC._fmax(nums)
        den = max(dens)
        val = num / den if den > 0 else (0.0 if num == 0 else float("inf"))
    f = {"value": val, "runs": [it.get("value") for it in items], "n_runs": len(items), "missing": miss, "judged": judged,
         "tau": tau, "attn": list(attn) if attn is not None else None,
         "nums": [it.get("num") if it.get("value") is not None else None for it in items],
         "dens": [it.get("den") if it.get("value") is not None else None for it in items],
         "dqkv_bound": dqkv_bound}
    reasons = []
    if judged:
        if val is None:
            reasons.append(f"unjudged:g2conf:missing:{miss}")
        elif tau is None:
            reasons.append("unjudged:g2conf:tau_unset")
        elif not (val <= tau):
            reasons.append(f"g2conf:{val:.4g}>tau:{tau:.4g}")
    f["reasons"] = reasons
    return f, reasons


def reference_set(g, B, C, K, kv, x, p, bgroup, dy, attn=None):
    """-> (Rf, base): Rf = float64 R gradients (+ '_in': the run's inputs), base = the float32 baselines that can count in this
    group (each tagged _impl, _group). attn: attn_opts of the arm (None = the defaults): the blocked baselines' G2 renorm / dsum
    (fix round 5 part C, E3-c (a+) item 4); Rf["_attn"] records the key. Memory: R keeps only its gradients; in the ill-conditioned groups each baseline's
    stage-local items are computed for every exposure set (AVAIL_SETS) right after it is built, and its forward tensors are then
    dropped (large names keep only their errors; pooled names their tensors)."""
    if g.get("norm") == "rmsnorm":      # step 2b (design_T.md T2.4): an RMS_GRID cell -> the RMS twin (design_R.md R3)
        return reference_set_rms(g, B, C, K, kv, x, p, bgroup, dy, attn=attn)
    grp, _ = split_group(bgroup)
    shape = TC.shape_dict(g)
    illg = TC.ill_conditioned(grp)
    Rf = autograd_set_chunked(x, p, shape, B, C, K, kv, dy)
    for k in R.SAVED_NAMES + ("y", "dhid"):
        Rf.pop(k, None)
    Rf["_in"] = {"x": x, "p": p, "shape": shape, "B": B, "C": C, "K": K, "kv": kv, "dy": dy}
    att = attn_opts(None, g, B, C, K, kv) if attn is None else dict(attn)
    Rf["_attn"] = attn_key(att)
    # fix round 6, F11 (C7): blocked_mps follows the arm's weight-gradient mode (att["wgrad_mode"]); every CPU chain stays on
    # defaults.REF_WGRAD_MODE (att_c); blocked_set passes the numerics on to block_backward
    att_mps = {k: v for k, v in att.items() if k != "attn_sum_block"}
    att_mps["wgrad_mode"] = att.get("wgrad_mode") or R._DF.REF_WGRAD_MODE
    att_c = dict(att_mps, wgrad_mode=R._DF.REF_WGRAD_MODE)
    fz = TC.ftz_inputs(x, p, dy)     # fix round 5 (E1): R_ftz once per run when a float32 input / parameter is subnormal
    if fz is not None:
        Rz = autograd_set_chunked(fz["x"], fz["p"], shape, B, C, K, kv, fz["dy"])
        Rf["_ftz"] = {nm: Rz.get(nm) for nm in GRADS + INTER}
        Rf["_ftz_info"] = {"n": fz["n"], "where": fz["where"]}
        del Rz
    kref = kink_ref(x, p, shape, B, C, K, kv)          # relu only (deviation 73 e-v2): u_R and the run's guard, once per run
    if kref is not None:
        Rf["_kref"] = kref
    base = []

    def add(d_, impl, into=None):
        d_["_impl"], d_["_group"] = impl, grp
        if kref is not None:
            # deviation 73 e-v2 (main session 2026-11-08 ~21:55): this baseline is measured against the float64 reference that
            # follows ITS OWN relu branch at ITS OWN ambiguous elements (R_b); stored as b' = b - (R_b - R_orig) in float64
            # ('_kfix', only the tensors R_b changes), so errors(b', R_orig) = errors(b, R_b) with R_orig's normalisation
            km, ki = kink_branch(d_.get("u"), kref)
            if ki is not None:
                Rf.setdefault("_kinks_base", []).append(dict(ki, impl=impl))
            if km is not None:
                Rb = autograd_set_chunked(x, p, shape, B, C, K, kv, dy, kink=km)
                fix = {}
                for nm in GRADS + INTER:
                    if not torch.is_tensor(d_.get(nm)) or Rb.get(nm) is None or Rf.get(nm) is None:
                        continue
                    dd = Rb[nm] - Rf[nm]
                    dd = torch.where(torch.isfinite(dd), dd, torch.zeros_like(dd))
                    if bool((dd != 0).any()):
                        fix[nm] = _f64(d_[nm]) - dd
                d_["_kfix"] = fix
                del Rb
        if illg:
            for av in AVAIL_SETS:
                names = judged_names(Rf, av)
                _local_cached(d_, Rf["_in"], av, names, small_names_of(Rf) & set(names))
        for k in R.SAVED_NAMES + ("y", "dhid"):
            d_.pop(k, None)
        if into is None:
            base.append(d_)
        else:
            into[impl] = d_
    add(autograd_set(x, p, shape, B, C, K, kv, dy, "torch", "cpu", torch.float32), "torch_cpu")
    add(blocked_set(x, p, shape, B, C, K, kv, dy, KB_BLOCKED, "cpu", **att_c), "blocked_cpu")
    if mps_ok():
        if grp not in TC.LARGE_OFFSET and grp not in TC.MPS_LN_UNFIT:     # fix round 4, D2: torch_mps never counts there
            add(autograd_set(x, p, shape, B, C, K, kv, dy, "torch", MPS, torch.float32), "torch_mps")
        if illg:
            add(blocked_set(x, p, shape, B, C, K, kv, dy, KB_BLOCKED, MPS, **att_mps), "blocked_mps")
        free_mps()
    if illg:
        add(blocked_set(x, p, shape, B, C, K, kv, dy, 1, "cpu", **att_c), "blocked_seq")
    if grp in TC.MORDER_GROUPS:     # fix round 5 part C, 6' (a) (deviation 99): the Metal-order emulator as G2, outside blocked_*
        add(morder_set(x, p, shape, B, C, K, kv, dy, att), "morder_cpu")
    # fix round 6, F5 shadow (c): in LARGE_OFFSET the guard-only Welford-form blocked chain (blocked_cpu with LN form
    # TC.SHADOW_LN_FORM, the same backward and attention numerics), measured exactly like a baseline (add: 73 e-v2 branch, stage-local
    # items) but kept in Rf["_shadows"] (no baseline list sees it; TC.shadow_for decides where it is passed as a shadow)
    Rf["_shadows"] = {}
    if TC.shadow_for("T16", grp, "dx") == TC.SHADOW_WELFORD:
        add(blocked_set(x, p, shape, B, C, K, kv, dy, KB_BLOCKED, "cpu", ln_form=TC.SHADOW_LN_FORM, **att_c), TC.SHADOW_WELFORD,
            into=Rf["_shadows"])
    return Rf, base


def reference_set_rms(g, B, C, K, kv, x, p, bgroup, dy, attn=None):
    """reference_set under rmsnorm (reference_set dispatches here; design_T.md T2.4, design_R.md R3): the pinned body with one
    setting: S3, the LARGE_OFFSET shadow welford_cpu is blocked_cpu's chain with the norm form TC.SHADOW_RMS_FORM (the RMS
    register form; same backward and attention numerics). Unchanged: S4 / S12 torch_mps's exclusion, S11 the exclusions, S14
    STRICT_LN, S16 the blocked chains' default RMS forms (block_forward / block_backward), S10 through autograd_set's own lines."""
    grp, _ = split_group(bgroup)
    shape = TC.shape_dict(g)
    illg = TC.ill_conditioned(grp)
    Rf = autograd_set_chunked(x, p, shape, B, C, K, kv, dy)
    for k in R.SAVED_NAMES + ("y", "dhid"):
        Rf.pop(k, None)
    Rf["_in"] = {"x": x, "p": p, "shape": shape, "B": B, "C": C, "K": K, "kv": kv, "dy": dy}
    att = attn_opts(None, g, B, C, K, kv) if attn is None else dict(attn)
    Rf["_attn"] = attn_key(att)
    att_mps = {k: v for k, v in att.items() if k != "attn_sum_block"}
    att_mps["wgrad_mode"] = att.get("wgrad_mode") or R._DF.REF_WGRAD_MODE
    att_c = dict(att_mps, wgrad_mode=R._DF.REF_WGRAD_MODE)
    fz = TC.ftz_inputs(x, p, dy)     # fix round 5 (E1): R_ftz once per run when a float32 input / parameter is subnormal
    if fz is not None:
        Rz = autograd_set_chunked(fz["x"], fz["p"], shape, B, C, K, kv, fz["dy"])
        Rf["_ftz"] = {nm: Rz.get(nm) for nm in GRADS + INTER}
        Rf["_ftz_info"] = {"n": fz["n"], "where": fz["where"]}
        del Rz
    kref = kink_ref(x, p, shape, B, C, K, kv)          # relu only (deviation 73 e-v2): u_R and the run's guard, once per run
    if kref is not None:
        Rf["_kref"] = kref
    base = []

    def add(d_, impl, into=None):
        d_["_impl"], d_["_group"] = impl, grp
        if kref is not None:
            km, ki = kink_branch(d_.get("u"), kref)
            if ki is not None:
                Rf.setdefault("_kinks_base", []).append(dict(ki, impl=impl))
            if km is not None:
                Rb = autograd_set_chunked(x, p, shape, B, C, K, kv, dy, kink=km)
                fix = {}
                for nm in GRADS + INTER:
                    if not torch.is_tensor(d_.get(nm)) or Rb.get(nm) is None or Rf.get(nm) is None:
                        continue
                    dd = Rb[nm] - Rf[nm]
                    dd = torch.where(torch.isfinite(dd), dd, torch.zeros_like(dd))
                    if bool((dd != 0).any()):
                        fix[nm] = _f64(d_[nm]) - dd
                d_["_kfix"] = fix
                del Rb
        if illg:
            for av in AVAIL_SETS:
                names = judged_names(Rf, av)
                _local_cached(d_, Rf["_in"], av, names, small_names_of(Rf) & set(names))
        for k in R.SAVED_NAMES + ("y", "dhid"):
            d_.pop(k, None)
        if into is None:
            base.append(d_)
        else:
            into[impl] = d_
    add(autograd_set(x, p, shape, B, C, K, kv, dy, "torch", "cpu", torch.float32), "torch_cpu")
    add(blocked_set(x, p, shape, B, C, K, kv, dy, KB_BLOCKED, "cpu", **att_c), "blocked_cpu")
    if mps_ok():
        if grp not in TC.LARGE_OFFSET and grp not in TC.MPS_LN_UNFIT:     # fix round 4, D2: torch_mps never counts there
            add(autograd_set(x, p, shape, B, C, K, kv, dy, "torch", MPS, torch.float32), "torch_mps")
        if illg:
            add(blocked_set(x, p, shape, B, C, K, kv, dy, KB_BLOCKED, MPS, **att_mps), "blocked_mps")
        free_mps()
    if illg:
        add(blocked_set(x, p, shape, B, C, K, kv, dy, 1, "cpu", **att_c), "blocked_seq")
    if grp in TC.MORDER_GROUPS:     # fix round 5 part C, 6' (a) (deviation 99): the Metal-order emulator as G2, outside blocked_*
        add(morder_set(x, p, shape, B, C, K, kv, dy, att), "morder_cpu")
    Rf["_shadows"] = {}
    if TC.shadow_for("T16", grp, "dx") == TC.SHADOW_WELFORD:     # S3: the welford_cpu shadow in the RMS register form
        add(blocked_set(x, p, shape, B, C, K, kv, dy, KB_BLOCKED, "cpu", ln_form=TC.SHADOW_RMS_FORM, **att_c), TC.SHADOW_WELFORD,
            into=Rf["_shadows"])
    return Rf, base


# verify F3 (1) (step 2 fix; a main-session decision, so behind a switch, default OFF = the rule as decided): in the large-offset
# groups torch CPU's own float32 LN backward is so inaccurate that it sets the bound of dx / dxmid / dln*_w / dln*_b (a 2^-9
# relative error in G3's LN1-backward part passes). STRICT_LN non-empty (t16_metal_bwd --strict-ill) drops torch_cpu as a
# COUNTING baseline for those LN-backward outputs there, mirroring §7's exclusion of torch-MPS LN for the forward.
STRICT_LN = []
LN_BWD_OUT = ("dx", "dxmid", "dln1_w", "dln1_b", "dln2_w", "dln2_b")


def counts(bgroup, nm, impl, kind="e2e", avail=None):
    """kind / avail (fix round 5, E3): the entry's kind ("e2e" / "local") and the candidate's exposure set (TC.EXCLUSIONS)."""
    grp = split_group(bgroup)[0]
    if STRICT_LN and impl == "torch_cpu" and grp in TC.LARGE_OFFSET and nm in LN_BWD_OUT:
        return False
    return TC.baseline_counts(grp, nm, impl, "d1", kind=kind, avail=avail)


# ------------------------------------------------------------------------------------------------ stage-local references
def _f64(t):
    return t.detach().cpu().to(torch.float64)


def _have(t):
    return t is not None and torch.is_tensor(t) and t.numel() > 0


def bwd_local(get, inp, avail, names=None):
    """{name: (T, R_local)} (float64 CPU, all rows) for the gradients of ONE implementation: the float64 backward math applied to
    its own float32 stage inputs (module doc). get(nm) -> its tensor or None (SAVED names, GRADS, INTER). avail: the INTER names
    taken from the implementation (the candidate's exposure; the same set for every baseline). A tensor whose own stage input is
    missing gets (None, None). relu (fix round 4, decision D1 "统一成0"): ONE derivative convention for every implementation,
    relu'(u) = 1 where u > 0, else 0 (u = +-0, u < 0, NaN), from its own u (= Metal nnx_relu_der, torch.relu, reference.gate's
    autograd since fix round 4); fix round 3's per-implementation form (relu_ge) is gone."""
    if inp["shape"].get("norm") == "rmsnorm":       # step 2b (design_R.md S9): the RMS backward math
        return bwd_local_rms(get, inp, avail, names)
    s = R.shape_of(inp["shape"])
    H, dh, h, E, eps, kind = s["H"], s["dh"], s["h"], s["E"], s["eps"], s["ffn"]
    B, C, K, kv = inp["B"], inp["C"], inp["K"], inp["kv"]
    BC = B * C
    x64 = _f64(inp["x"])
    dy = _f64(inp["dy"])
    p64 = {k: (_f64(v) if v is not None else None) for k, v in inp["p"].items()}
    want = (lambda n: True) if names is None else (lambda n: n in names)
    out = {}
    rsum = lambda t: t.sum(-1)  # noqa: E731

    def put(nm, ref):
        if want(nm):
            t = get(nm)
            out[nm] = (None, None) if t is None or ref is None else (_f64(t), ref)

    def stats(xin, mu_nm, rs_nm):
        m, r = get(mu_nm), get(rs_nm)
        if _have(m) and _have(r):
            return _f64(m), _f64(r)
        _, m, r = R.layer_norm(xin, None, None, eps)
        return m, r

    def given(nm, ref):
        t = get(nm)
        return _f64(t) if (nm in avail and _have(t)) else ref
    xm = get("xmid")
    u = get("u")
    if not (_have(xm) and _have(u)):
        for nm in GRADS + INTER:
            if want(nm):
                out[nm] = (None, None)
        return out
    xm = _f64(xm)
    mu2, rs2 = stats(xm, "mu2", "rs2")
    xhat2 = (xm - mu2[:, None]) * rs2[:, None]
    dhid = dy @ p64["w2"]
    if kind == "relu":                                        # D1: where(u > 0, dhid, 0) (= gate_backward "exact" and "f32")
        u64 = _f64(u)
        du_ref = torch.where(u64 > 0, dhid, torch.zeros_like(dhid))
    else:
        du_ref = R.gate_backward(kind, _f64(u), dhid, h, mode="exact")
    put("du", du_ref)
    du_in = given("du", du_ref)
    dxt2 = du_in @ p64["w1"]
    g2 = dxt2 * p64["ln2_w"] if p64["ln2_w"] is not None else dxt2
    dxmid_ref = dy + R.ln_backward(g2, xhat2, rs2, row_sum=rsum)
    put("dxmid", dxmid_ref)
    dxmid_in = given("dxmid", dxmid_ref)
    do_ref = dxmid_in @ p64["w_proj"]
    put("do", do_ref)
    do_in = given("do", do_ref)
    hid = get("hid")
    hid = _f64(hid) if _have(hid) else R.gate(kind, _f64(u).float(), h, "f32").double()
    xt2 = get("xt2")
    if _have(xt2):
        xt2 = _f64(xt2)
    else:                                                     # rebuilt in float32 like TC._chain (save.ln_out = recompute)
        m32, r32 = (_f64(get("mu2")).float(), _f64(get("rs2")).float()) if _have(get("mu2")) else (mu2.float(), rs2.float())
        v = (xm.float() - m32[:, None]) * r32[:, None]
        v = v * p64["ln2_w"].float() if p64["ln2_w"] is not None else v
        xt2 = (v + p64["ln2_b"].float() if p64["ln2_b"] is not None else v).double()
    put("dw2", dy.t() @ hid)
    put("db2", dy.sum(0) if p64["b2"] is not None else None)
    put("dw1", du_in.t() @ xt2)
    put("db1", du_in.sum(0) if p64["b1"] is not None else None)
    put("dln2_w", (dxt2 * xhat2).sum(0) if p64["ln2_w"] is not None else None)
    put("dln2_b", dxt2.sum(0) if p64["ln2_b"] is not None else None)
    o = get("o")
    put("dw_proj", (dxmid_in.t() @ _f64(o)) if _have(o) else None)
    put("db_proj", dxmid_in.sum(0) if p64["b_proj"] is not None else None)
    qkv = get("qkv")
    if not _have(qkv):
        for nm in ("dqkv", "dx", "dw_qkv", "db_qkv", "dln1_w", "dln1_b"):
            if want(nm):
                out[nm] = (None, None)
        return out
    q64 = _f64(qkv).clone().requires_grad_(True)
    with torch.enable_grad():
        o_ex, lse_ex, _ = R._attention(q64, B, C, K, H, dh, E, "exact", kv, False, None, False)
        (dqkv_ref,) = torch.autograd.grad(o_ex, q64, do_in)
    put("dqkv", dqkv_ref.detach())
    dqkv_in = given("dqkv", dqkv_ref.detach())
    dxt1 = dqkv_in @ p64["w_qkv"]
    mu1, rs1 = stats(x64, "mu1", "rs1")
    xhat1 = (x64 - mu1[:, None]) * rs1[:, None]
    g1 = dxt1 * p64["ln1_w"] if p64["ln1_w"] is not None else dxt1
    lp = R.ln_backward(g1, xhat1, rs1, row_sum=rsum)
    put("dx", torch.cat([lp[:BC], dxmid_in + lp[BC:]], dim=0) if kv else dxmid_in + lp)
    xt1 = get("xt1")
    if _have(xt1):
        xt1 = _f64(xt1)
    else:
        m32, r32 = (_f64(get("mu1")).float(), _f64(get("rs1")).float()) if _have(get("mu1")) else (mu1.float(), rs1.float())
        v = (x64.float() - m32[:, None]) * r32[:, None]
        v = v * p64["ln1_w"].float() if p64["ln1_w"] is not None else v
        xt1 = (v + p64["ln1_b"].float() if p64["ln1_b"] is not None else v).double()
    put("dw_qkv", dqkv_in.t() @ xt1)
    put("db_qkv", dqkv_in.sum(0) if p64["b_qkv"] is not None else None)
    put("dln1_w", (dxt1 * xhat1).sum(0) if p64["ln1_w"] is not None else None)
    put("dln1_b", dxt1.sum(0) if p64["ln1_b"] is not None else None)
    return out


def bwd_local_rms(get, inp, avail, names=None):
    """bwd_local under rmsnorm (bwd_local dispatches here; design_R.md S9): the same stages and exposure rules with the RMS math:
    stats() takes the implementation's own rs (mu is not needed) else the float64 r of its own stage input (reference.rms_norm
    "plain"); x^ = x r; the LN backward is reference.rms_backward form "plain" (torch's row sums, as the pin's row_sum); x~ rebuilt
    as fl(fl(x rs) w) (+ b) (S8) when not saved; dln*_b put None when the bias is off (the pin's lines unchanged)."""
    s = R.shape_of(inp["shape"])
    H, dh, h, E, eps, kind = s["H"], s["dh"], s["h"], s["E"], s["eps"], s["ffn"]
    B, C, K, kv = inp["B"], inp["C"], inp["K"], inp["kv"]
    BC = B * C
    x64 = _f64(inp["x"])
    dy = _f64(inp["dy"])
    p64 = {k: (_f64(v) if v is not None else None) for k, v in inp["p"].items()}
    want = (lambda n: True) if names is None else (lambda n: n in names)
    out = {}

    def put(nm, ref):
        if want(nm):
            t = get(nm)
            out[nm] = (None, None) if t is None or ref is None else (_f64(t), ref)

    def stats(xin, rs_nm):
        r = get(rs_nm)
        if _have(r):
            return _f64(r)
        _, _, r = R.rms_norm(xin, None, None, eps, form="plain")
        return r

    def given(nm, ref):
        t = get(nm)
        return _f64(t) if (nm in avail and _have(t)) else ref
    xm = get("xmid")
    u = get("u")
    if not (_have(xm) and _have(u)):
        for nm in GRADS + INTER:
            if want(nm):
                out[nm] = (None, None)
        return out
    xm = _f64(xm)
    rs2 = stats(xm, "rs2")
    xhat2 = xm * rs2[:, None]
    dhid = dy @ p64["w2"]
    if kind == "relu":                                        # D1: where(u > 0, dhid, 0) (= gate_backward "exact" and "f32")
        u64 = _f64(u)
        du_ref = torch.where(u64 > 0, dhid, torch.zeros_like(dhid))
    else:
        du_ref = R.gate_backward(kind, _f64(u), dhid, h, mode="exact")
    put("du", du_ref)
    du_in = given("du", du_ref)
    dxt2 = du_in @ p64["w1"]
    g2 = dxt2 * p64["ln2_w"] if p64["ln2_w"] is not None else dxt2
    dxmid_ref = dy + R.rms_backward(g2, xhat2, rs2, form="plain")
    put("dxmid", dxmid_ref)
    dxmid_in = given("dxmid", dxmid_ref)
    do_ref = dxmid_in @ p64["w_proj"]
    put("do", do_ref)
    do_in = given("do", do_ref)
    hid = get("hid")
    hid = _f64(hid) if _have(hid) else R.gate(kind, _f64(u).float(), h, "f32").double()
    xt2 = get("xt2")
    if _have(xt2):
        xt2 = _f64(xt2)
    else:                                                     # rebuilt in float32 like TC._chain_rms (save.ln_out = recompute)
        r32 = _f64(get("rs2")).float() if _have(get("rs2")) else rs2.float()
        v = xm.float() * r32[:, None]
        v = v * p64["ln2_w"].float() if p64["ln2_w"] is not None else v
        xt2 = (v + p64["ln2_b"].float() if p64["ln2_b"] is not None else v).double()
    put("dw2", dy.t() @ hid)
    put("db2", dy.sum(0) if p64["b2"] is not None else None)
    put("dw1", du_in.t() @ xt2)
    put("db1", du_in.sum(0) if p64["b1"] is not None else None)
    put("dln2_w", (dxt2 * xhat2).sum(0) if p64["ln2_w"] is not None else None)
    put("dln2_b", dxt2.sum(0) if p64["ln2_b"] is not None else None)
    o = get("o")
    put("dw_proj", (dxmid_in.t() @ _f64(o)) if _have(o) else None)
    put("db_proj", dxmid_in.sum(0) if p64["b_proj"] is not None else None)
    qkv = get("qkv")
    if not _have(qkv):
        for nm in ("dqkv", "dx", "dw_qkv", "db_qkv", "dln1_w", "dln1_b"):
            if want(nm):
                out[nm] = (None, None)
        return out
    q64 = _f64(qkv).clone().requires_grad_(True)
    with torch.enable_grad():
        o_ex, lse_ex, _ = R._attention(q64, B, C, K, H, dh, E, "exact", kv, False, None, False)
        (dqkv_ref,) = torch.autograd.grad(o_ex, q64, do_in)
    put("dqkv", dqkv_ref.detach())
    dqkv_in = given("dqkv", dqkv_ref.detach())
    dxt1 = dqkv_in @ p64["w_qkv"]
    rs1 = stats(x64, "rs1")
    xhat1 = x64 * rs1[:, None]
    g1 = dxt1 * p64["ln1_w"] if p64["ln1_w"] is not None else dxt1
    lp = R.rms_backward(g1, xhat1, rs1, form="plain")
    put("dx", torch.cat([lp[:BC], dxmid_in + lp[BC:]], dim=0) if kv else dxmid_in + lp)
    xt1 = get("xt1")
    if _have(xt1):
        xt1 = _f64(xt1)
    else:
        r32 = _f64(get("rs1")).float() if _have(get("rs1")) else rs1.float()
        v = x64.float() * r32[:, None]
        v = v * p64["ln1_w"].float() if p64["ln1_w"] is not None else v
        xt1 = (v + p64["ln1_b"].float() if p64["ln1_b"] is not None else v).double()
    put("dw_qkv", dqkv_in.t() @ xt1)
    put("db_qkv", dqkv_in.sum(0) if p64["b_qkv"] is not None else None)
    put("dln1_w", (dxt1 * xhat1).sum(0) if p64["ln1_w"] is not None else None)
    put("dln1_b", dxt1.sum(0) if p64["ln1_b"] is not None else None)
    return out


# ------------------------------------------------------------------------------------------------ the rule
def judged_names(Rf, avail):
    return [n for n in GRADS if Rf.get(n) is not None] + [n for n in INTER if n in avail and Rf.get(n) is not None]


def _bval(b, nm):
    """A baseline's tensor as the rule measures it: its branch-corrected float64 b' (deviation 73 e-v2, '_kfix') where it has
    ambiguous relu sign flips of its own, else its own float32 result."""
    fx = b.get("_kfix")
    return fx[nm] if fx and nm in fx else b[nm]


def _blist(base, nm, rows, bgroup):
    """The counting baselines of nm (end-to-end entries; each against R_orig: _bval), as (impl, tensor, raw) triples: raw = its
    own float32 result, measured against R_ftz (fix round 5, E1; = tensor unless 73 e-v2 corrected it)."""
    return [(b["_impl"], _sel(_bval(b, nm), rows), _sel(b[nm], rows)) for b in base
            if b.get(nm) is not None and counts(bgroup, nm, b["_impl"], "e2e")]


def _ftz_of(R0, nm, rows):
    """R_ftz of entry nm (rows selected) of a run, or None (fix round 5, E1)."""
    z = R0.get("_ftz")
    return None if z is None or z.get(nm) is None else _sel(z[nm], rows)


AVAIL_SETS = ((), ("du",), INTER)        # the exposure sets a candidate can have (autograd / debug.dhid / functional)


def _reduce_local(items, small_names):
    """Memory (X B512: 31 GB before): keep (T, R_local) only for the small (pooled) names; large names -> their errors."""
    out = {}
    for nm, (T, Rl) in items.items():
        if T is None:
            out[nm] = (None, None)
        elif nm in small_names:
            out[nm] = (T, Rl)
        else:
            out[nm] = ("err", TC.errors_nxp(T, Rl))    # (e2, einf, nx, pos): D3 / fix round 5 E4 (positional)
    return out


def _local_cached(b, inp, avail, names, small_names=()):
    key = ("_g1local", tuple(sorted(avail)), tuple(sorted(names)), tuple(sorted(small_names)))
    c = b.setdefault("_cache", {})
    if key not in c:
        c[key] = _reduce_local(bwd_local(lambda n: b.get(n), inp, avail, names), small_names)
    return c[key]


def _lerr(item):
    """(e2, einf, nx, pos) of a reduced local item (TC.errors_nxp; fix round 5, E4)."""
    T, Rl = item
    if isinstance(T, str):
        return Rl
    return TC.errors_nxp(T, Rl)


def small_names_of(Rf):
    return {nm for nm in GRADS + INTER if Rf.get(nm) is not None and TC.pooled(Rf[nm].numel())}


def shrink_run(Rf, base, cand, bgroup, keep):
    """A pooled run (1..7) keeps only what compare reads from it: the small (n < SMALL) tensors, and in the ill-conditioned groups
    their stage-local items ('_plocal'; for the baselines per AVAIL_SETS). Not done for runs with a NaN-row selection."""
    if keep is not None:
        return
    sm = small_names_of(Rf)
    if cand is not None and "_kink" not in cand:
        # (fix round 4, D4: the NNX_T16_KINK_POOLED switch of fix round 2 is removed; this always runs)
        # fix round 2 (R1 study, odd1_7kv offset_1e4 ci 22058): the relu-kink rule (deviation 73 e) needs the candidate's u, which
        # the lines below delete; it was therefore never applied in pooled runs 1..7 (run 0 only). Apply it here, keep its result.
        kr, ki = kink_consistent(cand, Rf)
        cand["_kink"] = ({nm: kr[nm] for nm in GRADS + INTER if nm in sm and nm in kr} if (ki and ki.get("ambiguous")) else None,
                         ki)
    if ill(bgroup) and cand is not None and "_g2conf" not in cand and "dqkv" in sm and "dqkv" in cand:
        cand["_g2conf"] = g2conf_of(cand, Rf.get("_attn"), Rf["_in"])      # fix round 6, F9 (pooled local dqkv)
    if ill(bgroup):
        if cand is not None and "_plocal" not in cand:
            av = tuple(n for n in INTER if n in cand)
            cand["_plocal"] = bwd_local(lambda n: cand.get(n), Rf["_in"], av, sorted(sm))
    for d_ in [Rf] + list(base) + list((Rf.get("_shadows") or {}).values()) + ([cand] if cand is not None else []):
        for k in [k for k in d_ if not k.startswith("_") and k not in sm]:
            del d_[k]
        if d_.get("_kfix"):                      # deviation 73 e-v2: a baseline's branch-corrected tensors, small names only
            d_["_kfix"] = {k: v for k, v in d_["_kfix"].items() if k in sm}
        if d_.get("_ftz"):                       # fix round 5 (E1): R_ftz, small names only
            d_["_ftz"] = {k: v for k, v in d_["_ftz"].items() if k in sm}


# ------------------------------------------------------------------------------------------------ relu kinks (step 2 integration)
# Deviation 73 e, replaced by 73 e-v2 (main session 2026-11-08 ~21:55): "every implementation against the float64 reference that
# follows ITS OWN branch at ITS OWN ambiguous elements". relu' is discontinuous at u = 0, so where an implementation's float32
# forward u and R's float64 u have opposite signs, R's gradient there (dhid or 0) is not a limit that implementation can approach:
# one such element costs the whole |dhid| in du and everything downstream (seen: T16a bighead512 B8 offset_1e3, u_R = -1.9e-6,
# Metal u = +4.7e-7, du error 0.196 there and <= 5.1e-7 elsewhere). Per run (run 0 and each pooled run 1..7):
#   R_orig = the float64 reference with float64 branches; guard = FACTOR x e_inf(torch-CPU float32 u - u_R) + EINF_ABS (absolute
#   max difference, the forward rule's own scale; the same guard for every implementation of that run);
#   for every implementation I (the candidate and every baseline): A_I = elements where I's relu branch differs from R's AND
#   |u_R| <= guard; R_I = R_orig with the relu derivative at A_I taken from I's branch (recomputed in float64,
#   autograd_set(kink=...)); a flip farther from 0 than the guard is adjusted for nobody (it stays an error). I's branch = the
#   relu derivative its backward uses: since fix round 4 (decision D1, user "统一成0", 2026-11-09) ONE convention for every
#   implementation AND for R: D(u) = u > 0 (derivative 1 where u > 0; 0 at u = +-0, u < 0, NaN), so a flip = D_I != D_R.
#   (Fix round 3 had a per-implementation convention at u = +-0 exactly: 1 for the torch baselines and R, which differentiated
#   through torch.where(u < 0, 0, u); reference.gate's relu now has derivative 0 there, so that distinction is gone.)
#   Candidate error = |T_cand - R_cand| (compare: kink_consistent); baseline error = |T_b - R_b| (reference_set stores
#   b' = b - (R_b - R_orig), compare measures b' against R_orig: TC.rule(..., Rb=) / TC.rule_pooled(..., Rbs=)); both normalised
#   by R_orig's scale (fix round 4, D5).
#   Bound = FACTOR x max_b(baseline error) + floors, per tensor, as before; a baseline never inherits the candidate's kink jump
#   (as coded under 73 e it did: recheck 2, finding K1). Stage-local judging (bwd_local) takes the relu derivative (the same
#   convention) from each implementation's own u (no guard there: the stage-local recipe takes the implementation's u as given).
#   A CONSISTENT forward + backward sign flip with |u_R| <= guard (u_I and du_I on the same side) is accepted by design; T15's
#   check of u (the forward rule) bounds how far u_I may be from u_R (recheck 3 T4).


def kink_ref(x, p, shape, B, C, K, kv):
    """relu only: {'uR': float64 u of R_orig (CPU), 'guard': FACTOR x e_inf(torch-CPU float32 u - u_R) + EINF_ABS} of one run
    (the forward of the torch-CPU baseline, computed without autograd as 73 e did), else None."""
    if shape.get("ffn") != "relu":
        return None
    with torch.no_grad():
        uR = R.block_forward(x.to(torch.float64), to(p, torch.float64, "cpu"), shape, B, C, K, kv_only=kv, impl="exact")["u"]
        ub = R.block_forward(x.to(torch.float32), to(p, torch.float32, "cpu"), shape, B, C, K, kv_only=kv, impl="torch")["u"]
    uR = uR.detach().cpu().double()
    eb = (ub.detach().cpu().double() - uR).abs()
    eb = float(eb[torch.isfinite(eb)].max()) if bool(torch.isfinite(eb).any()) else 0.0
    return {"uR": uR, "guard": TC.FACTOR * eb + TC.EINF_ABS}


def kink_branch(u, kref):
    """(kink or None, info or None) of ONE implementation's forward u against a run's kink_ref. Its branch = the relu derivative
    of the one convention (fix round 4, D1): D_I = u > 0, D_R = u_R > 0; a flip = D_I != D_R (finite elements). info {flips,
    ambiguous, guard, max |u_R| at flips, u_zero_at_flips} when there are flips; kink = (A_I mask, D_I) for autograd_set(kink=)
    when some flip is ambiguous (|u_R| <= guard)."""
    if kref is None or u is None or not torch.is_tensor(u) or not u.numel():
        return None, None
    uR, guard = kref["uR"], kref["guard"]
    ud = _cpu(u).double()
    if ud.shape != uR.shape:
        return None, None
    fin = torch.isfinite(uR) & torch.isfinite(ud)
    dI = ud > 0
    flip = fin & (dI != (uR > 0))
    if not bool(flip.any()):
        return None, None
    amb = flip & (uR.abs() <= guard)
    info = {"flips": int(flip.sum()), "ambiguous": int(amb.sum()), "guard": guard,
            "max_abs_uR_at_flips": float(uR[flip].abs().max()), "u_zero_at_flips": int((ud[flip] == 0).sum()),
            "uR_zero_at_flips": int((uR[flip] == 0).sum())}
    return ((amb, dI) if bool(amb.any()) else None), info


def kink_consistent(cand, Rf):
    """The candidate's R_cand (deviation 73 e-v2, module comment above): R_orig with the relu derivative at the candidate's own
    ambiguous elements taken from its sign, recomputed in float64. Only R_cand changes; the baselines keep their own R_b (their
    b' in '_kfix', measured against R_orig). -> (Rf or the recomputed Rf', info dict or None)."""
    inp = Rf.get("_in")
    if inp is None or inp["shape"].get("ffn") != "relu":
        return Rf, None
    x, p, shape, B, C, K, kv, dy = (inp[k] for k in ("x", "p", "shape", "B", "C", "K", "kv", "dy"))
    kref = Rf.get("_kref") or kink_ref(x, p, shape, B, C, K, kv)
    km, info = kink_branch(cand.get("u"), kref)
    if km is None:
        return Rf, info
    R2 = autograd_set_chunked(x, p, shape, B, C, K, kv, dy, kink=km)
    out = dict(Rf)
    for nm in GRADS + INTER:
        if nm in out and nm in R2:
            out[nm] = R2[nm]
    return out, info


def _kink_rf(c_s, Rf_s):
    """(R of a pooled run made kink-consistent with the candidate, kink info): from shrink_run's stored result when the run was
    shrunk (the candidate's u is gone then), else kink_consistent."""
    k = c_s.get("_kink")
    if k is None:
        return kink_consistent(c_s, Rf_s)
    kr, ki = k
    return (dict(Rf_s, **kr) if kr else Rf_s), ki


def _slist(R0, nm, rows, bgroup):
    """Fix round 6, F5: None (no shadow class) or [(shadow impl, its b' (73 e-v2) of nm or None = missing, its raw)] (e2e)."""
    s = TC.shadow_for("T16", split_group(bgroup)[0], nm)
    if s is None:
        return None
    d_ = (R0.get("_shadows") or {}).get(s)
    if d_ is None or d_.get(nm) is None:
        return [(s, None)]
    return [(s, _sel(_bval(d_, nm), rows), _sel(d_[nm], rows))]


def _slocal(R0, nm, inp, avail, names, sm, bgroup):
    """F5: None or [(shadow impl, its stage-local item of nm (_local_cached; precomputed in reference_set) or None = missing)]."""
    s = TC.shadow_for("T16", split_group(bgroup)[0], nm)
    if s is None:
        return None
    d_ = (R0.get("_shadows") or {}).get(s)
    if d_ is None:
        return [(s, None)]
    it = _local_cached(d_, inp, avail, names, sm)
    return [(s, it[nm] if it.get(nm, (None,))[0] is not None else None)]


def compare(cand, Rf, base, bgroup, keep=None, extra=None, avail=(), stop_on_fail=False, e2e_judged=True):
    """The gradient rule on one candidate run. cand: dict with GRADS (+ INTER in avail, + SAVED names for the local recipe).
    extra(): -> the POOL_SEEDS - 1 further runs [(cand_s, Rf_s, base_s, keep_s)] (called once, only when a judged tensor has
    n < SMALL). Returns (fails, metrics). relu (deviation 73 e-v2): the candidate is measured against R_cand (kink_consistent),
    every baseline against its own R_b (b' against R_orig = the Rf passed in)."""
    R0 = Rf                                                     # R_orig: the baselines' reference (their b', _bval)
    Rf, kinfo = kink_consistent(cand, R0)                       # R_cand: the candidate's
    d1 = ill(bgroup)
    names = judged_names(Rf, avail)
    fails, metrics = [], {}
    _kink_log(metrics, R0, 0)
    small, lsmall, esmall = [], [], []
    for nm in names:
        r, t = Rf[nm], cand.get(nm)
        rows = rows_for(nm, keep)
        if t is None or (torch.is_tensor(t) and t.shape != r.shape):
            fails.append(f"{nm}: missing / shape {None if t is None else tuple(t.shape)} vs {tuple(r.shape)}")
            continue
        rsel, tsel, rbsel = _sel(r, rows), _sel(_cpu(t), rows), _sel(R0[nm], rows)
        is_small = TC.pooled(rsel.numel())
        if d1:
            metrics[nm] = {"e2e": {}}
            if e2e_judged:
                if is_small:
                    esmall.append(nm)
                else:
                    rr = TC.rule(tsel, rsel, _blist(base, nm, rows, bgroup), Rb=rbsel, tensor="e2e:" + nm,
                                 Rftz=_ftz_of(R0, nm, rows), group=bgroup, shadows=_slist(R0, nm, rows, bgroup))
                    metrics[nm]["e2e"] = {k: rr[k] for k in RULE_KEYS}
                    if not rr["ok"]:
                        fails.append("e2e:" + nm)
                        fails.extend(rr["reasons"])
            (lsmall if is_small else []).append(nm)
            continue
        if is_small:
            small.append(nm)
            continue
        rr = TC.rule(tsel, rsel, _blist(base, nm, rows, bgroup), Rb=rbsel, tensor=nm, Rftz=_ftz_of(R0, nm, rows),
                     group=bgroup, shadows=_slist(R0, nm, rows, bgroup))
        metrics[nm] = {k: rr[k] for k in RULE_KEYS}
        if not rr["ok"]:
            fails.append(nm)
            fails.extend(rr["reasons"])
    citems = None
    if d1:
        inp = Rf["_in"]
        if keep is not None:
            raise ValueError("stage-local judging with a NaN-row selection is not supported (no ill-conditioned NaN group)")
        sm = small_names_of(Rf) & set(names)
        if R0.get("_ftz") is not None:          # fix round 5 (E1): no subnormal inputs in the ill groups; fail closed
            fails.append(f"unjudged:local:ftz_local:{R0['_ftz_info']}")
        citems = _reduce_local(bwd_local(lambda n: cand.get(n), inp, avail, names), sm)
        bitems = [(b["_impl"], _local_cached(b, inp, avail, names, sm)) for b in base]
        for nm in names:
            if nm in lsmall or nm not in metrics:
                continue
            it0 = citems.get(nm, (None, None))
            if it0[0] is None:
                fails.append(f"{nm}: local input missing")
                continue
            bl = [(impl, _lerr(it[nm])) for impl, it in bitems if counts(bgroup, nm, impl, "local", avail)
                  and it.get(nm, (None,))[0] is not None]
            sl_ = _slocal(R0, nm, inp, avail, names, sm, bgroup)     # fix round 6, F5
            if sl_ is not None:
                sl_ = [(s_, None if it_ is None else _lerr(it_)) for s_, it_ in sl_]
            j = TC.judge_local(_lerr(it0), bl, nm, group=bgroup, shadows=sl_)   # D3 + round 5: E4, E2, M4; round 6: F5
            ok = j["ok"]
            metrics[nm].update(ok=bool(ok), e2=j["e2"], einf=j["einf"], bound2=j["bound2"], boundinf=j["boundinf"],
                               n=int(Rf[nm].numel()), local=True, reasons=j["reasons"], **TC.widen_of(j))
            if not ok:
                fails.append(nm)
                fails.extend(j["reasons"])
    g2items = None
    if d1 and "dqkv" in names:                  # fix round 6, F9: wherever the local dqkv judge runs (run 0 here)
        g2items = [g2conf_of(cand, R0.get("_attn"), Rf["_in"])]
    pools = small + lsmall + esmall
    if pools and stop_on_fail and fails:
        for nm in set(pools):
            metrics.setdefault(nm, {})["note"] = "pooled runs skipped (stop_on_fail)"
        _g2conf_finish(metrics, fails, g2items, R0)
        return fails, metrics
    if pools:
        if extra is None:
            raise ValueError(f"tensors {pools} have < {TC.SMALL} elements and need {TC.POOL_SEEDS} runs (extra=)")
        runs, pk = [], []
        for i, (c_s, Rf_s, base_s, keep_s) in enumerate(extra()):
            Rk, ki = _kink_rf(c_s, Rf_s)
            runs.append((c_s, Rk, base_s, keep_s, Rf_s))
            if ki is not None:
                pk.append(dict(ki, run=i + 1))
            _kink_log(metrics, Rf_s, i + 1)
        if pk:
            metrics["_relu_kinks_pooled"] = pk
        allruns = [(cand, Rf, base, keep, R0)] + list(runs)
        if g2items is not None and "dqkv" in lsmall:      # F9: the pooled local dqkv judge's runs
            for (c_s, _rc, _b, _k, R0_s) in runs:
                g2items.append(c_s["_g2conf"] if "_g2conf" in c_s else g2conf_of(c_s, R0_s.get("_attn"), R0_s["_in"]))
        for nm in small + esmall:
            Ts, Rs, Rbs, Bss, Rzs, Sss = [], [], [], [], [], []
            for (c_s, Rc_s, base_s, keep_s, R0_s) in allruns:
                rows = rows_for(nm, keep_s)
                t_s = c_s.get(nm)
                Ts.append(None if t_s is None else _sel(_cpu(t_s), rows))
                Rs.append(_sel(Rc_s[nm], rows))                  # the candidate's R_cand,s
                Rbs.append(_sel(R0_s[nm], rows))                 # R_orig,s (each baseline's b' = its R_b,s branch)
                Bss.append(_blist(base_s, nm, rows, bgroup))
                Rzs.append(_ftz_of(R0_s, nm, rows))              # fix round 5 (E1): R_ftz,s or None
                Sss.append(_slist(R0_s, nm, rows, bgroup))       # fix round 6, F5
            rr = TC.rule_pooled(Ts, Rs, Bss, Rbs=Rbs, tensor=("e2e:" if nm in esmall else "") + nm,
                                Rftzs=Rzs if any(z is not None for z in Rzs) else None, group=bgroup,
                                shadows=None if Sss[0] is None else Sss)
            m = {k: rr[k] for k in RULE_KEYS + ("n_pooled",)}
            if nm in esmall:
                metrics[nm]["e2e"] = m
                if not rr["ok"]:
                    fails.append("e2e:" + nm)
                    fails.extend(rr["reasons"])
            else:
                metrics[nm] = m
                if not rr["ok"]:
                    fails.append(nm)
                    fails.extend(rr["reasons"])
        if lsmall:
            cand_l = {nm: [] for nm in lsmall}
            bas_l = {nm: {} for nm in lsmall}
            sh_l = {nm: {} for nm in lsmall if TC.shadow_for("T16", split_group(bgroup)[0], nm) is not None}   # F5
            for i, (c_s, Rf_s, base_s, keep_s, r0_s) in enumerate(allruns):
                if i == 0:
                    ci = citems
                elif "_plocal" in c_s:
                    ci = c_s["_plocal"]
                else:
                    ci = bwd_local(lambda n, c_s=c_s: c_s.get(n), Rf_s["_in"], avail, lsmall)
                for nm in lsmall:
                    rows = rows_for(nm, keep_s)
                    T, Rl = ci.get(nm, (None, None))
                    cand_l[nm].append((None, None) if T is None else (_sel(T, rows), _sel(Rl, rows)))
                for b in base_s:
                    it = _local_cached(b, Rf_s["_in"], avail, names, small_names_of(Rf) & set(names))   # precomputed in reference_set
                    for nm in lsmall:
                        if counts(bgroup, nm, b["_impl"], "local", avail) and it.get(nm, (None,))[0] is not None:
                            rows = rows_for(nm, keep_s)
                            bas_l[nm].setdefault(b["_impl"], []).append((_sel(it[nm][0], rows), _sel(it[nm][1], rows)))
                for nm in sh_l:                                  # fix round 6, F5: the shadow's own pooled local items
                    s_ = TC.shadow_for("T16", split_group(bgroup)[0], nm)
                    d_ = (r0_s.get("_shadows") or {}).get(s_)
                    sh_l[nm].setdefault(s_, [])
                    if d_ is not None:
                        it = _local_cached(d_, Rf_s["_in"], avail, names, small_names_of(Rf) & set(names))
                        if it.get(nm, (None,))[0] is not None:
                            rows = rows_for(nm, keep_s)
                            sh_l[nm][s_].append((_sel(it[nm][0], rows), _sel(it[nm][1], rows)))
            for nm in lsmall:
                bb = {k: v for k, v in bas_l[nm].items() if len(v) == TC.POOL_SEEDS}
                rr = TC.rule_pooled_local(cand_l[nm], bb, tensor=nm, group=bgroup, shadows=sh_l.get(nm))
                metrics.setdefault(nm, {}).update({k: rr[k] for k in RULE_KEYS + ("n_pooled",)}, local=True, baselines=sorted(bb))
                if not rr["ok"]:
                    fails.append(nm)
                    fails.extend(rr["reasons"])
    if kinfo is not None:
        metrics["_relu_kinks"] = kinfo
    _g2conf_finish(metrics, fails, g2items, R0)
    return fails, metrics


def _g2conf_finish(metrics, fails, items, R0):
    """F9: metrics["_g2conf"] (record field) and, in judged mode only, its reasons appended to fails. Fix round 6 part A6
    (M6-51 (a)): the ONE place every record builder that stores "g2conf" goes through (compare): the local dqkv judge's bound
    (metrics["dqkv"] with local True: judge_local's, or rule_pooled_local's over TC.POOL_SEEDS runs) is recorded in the field
    as "dqkv_bound", bit-equal to metrics["dqkv"]["boundinf"] / ["bound2"]; None when that judge did not run (e.g. stop_on_fail
    before the pooled runs, a missing local input)."""
    if items is None:
        return
    m = metrics.get("dqkv") or {}
    db = None
    if m.get("local") and "boundinf" in m:
        pooled = "n_pooled" in m
        db = {"boundinf": m["boundinf"], "bound2": m.get("bound2"), "pooled": pooled, "n_runs": TC.POOL_SEEDS if pooled else 1}
    f, reasons = g2conf_summary(items, R0.get("_attn"), dqkv_bound=db)
    metrics["_g2conf"] = f
    fails.extend(reasons)


def _kink_log(metrics, R0_s, run):
    """Deviation 73 e-v2 log (relu): the run's guard and every baseline's own flips / ambiguous elements in that run."""
    kref = R0_s.get("_kref")
    if kref is None:
        return
    metrics.setdefault("_relu_kink_guards", []).append({"run": run, "guard": kref["guard"]})
    for k in R0_s.get("_kinks_base") or []:
        metrics.setdefault("_relu_kinks_base", []).append(dict(k, run=run))


RULE_KEYS = ("ok", "e2", "einf", "bound2", "boundinf", "n", "reasons", "widen", "widen_max", "single_source", "ftz_ref",
             "dropped", "bound_before_drop", "shadow")   # fix round 5 part D (M4): dropped torch baselines; round 6 F5: shadow


def worst_ratio(metrics):
    """(largest e∞ / bound or e2 / bound over the judged entries, local and e2e, its name). Fix round 4 (D3): an unjudged entry
    or a non-finite / not-a-number ratio is reported as inf (name "unjudged:<t>" for an unjudged one), never skipped."""
    best = (0.0, None)
    for k, v in metrics.items():
        if not isinstance(v, dict):
            continue
        for tag, m in (("", v), ("e2e:", v.get("e2e") or {})):
            if not m or "einf" not in m or "boundinf" not in m:
                continue
            r = TC.ratio_of(m)
            if "n_pooled" not in m and m.get("n", 0) >= TC.SMALL and "bound2" in m:
                r = max(r, TC.ratio_of(m, "e2", "bound2"))
            unj = any(str(x).startswith("unjudged:") for x in (m.get("reasons") or []))
            if r > best[0] or (r == best[0] == float("inf") and unj):
                best = (r, ("unjudged:" if unj else "") + tag + k)
    return [round(best[0], 4) if best[0] != float("inf") else float("inf"), best[1]]


# ------------------------------------------------------------------------------------------------ pooled runs
class Pool:
    """The POOL_SEEDS - 1 further runs of a case (fresh x, parameters and dy for the same group; TC.pool_seed), references and
    baselines built lazily and kept."""

    def __init__(self, g, B, C, K, kv, bgroup, case_seed, attn=None):
        self.g, self.B, self.C, self.K, self.kv, self.bgroup, self.case_seed = g, B, C, K, kv, bgroup, case_seed
        self.attn = attn          # fix round 5 part C (E3-c (a+) item 4): the arm's attn_opts for the blocked baselines
        self._inp = None

    def inputs(self):
        if self._inp is None:
            self._inp = []
            for s in range(1, TC.POOL_SEEDS):
                x, p, info, dy = draw_case(self.g, self.B, self.C, self.K, self.kv, self.bgroup, TC.pool_seed(self.case_seed, s))
                Rf, base = reference_set(self.g, self.B, self.C, self.K, self.kv, x, p, self.bgroup, dy, attn=self.attn)
                keep = nan_keep(info, self.B, self.C, self.K, self.kv)
                shrink_run(Rf, base, None, self.bgroup, keep)
                self._inp.append((x, p, info, dy, Rf, base, keep))
        return self._inp

    def runner(self, cand_fn):
        """cand_fn(x, p, dy) -> candidate dict (CPU). -> extra() for compare (cached)."""
        cache = {}

        def run():
            if "v" not in cache:
                cache["v"] = []
                for (x, p, info, dy, Rf, base, keep) in self.inputs():
                    c = dict(cand_fn(x, p, dy))
                    shrink_run(Rf, base, c, self.bgroup, keep)
                    cache["v"].append((c, Rf, base, keep))
            return cache["v"]
        return run


# ------------------------------------------------------------------------------------------------ mock candidate (validation)
def mock_candidate(g, B, C, K, kv, mutation=None, near=None, expose=True, device="cpu", **bw):
    """A correct float32 backward that is not a baseline: blocked forward with k_block CAND_KB + reference.block_backward (Metal's
    order) with optional contract mutation / near-bound scale; expose: also return INTER (du, dxmid, do, dqkv)."""
    shape = TC.shape_dict(g)

    def run(x, p, dy):
        out = dict(_mock_cached(x, p, dy, shape, B, C, K, kv, device, mutation, near, tuple(sorted(bw.items()))))
        if not expose:
            for n in INTER + ("dhid",):
                out.pop(n, None)
        return out
    return run


_MOCK_FWD, _MOCK_OUT = {}, {}


def _mock_cached(x, p, dy, shape, B, C, K, kv, device, mutation, near, bw):
    """The mock's forward (independent of the backward mutation) and its outputs, cached per input object (the callers keep
    x / p / dy alive for the whole case: run 0 and the Pool's runs)."""
    kin = (id(x), id(p), id(dy), B, C, K, kv, str(device))
    if kin not in _MOCK_FWD:
        if len(_MOCK_FWD) > 64:
            _MOCK_FWD.clear()
            _MOCK_OUT.clear()
        x32, p32 = x.to(device=device, dtype=torch.float32), to(p, torch.float32, device)
        _MOCK_FWD[kin] = (x32, p32, R.block_forward(x32, p32, shape, B, C, K, kv_only=kv, impl="blocked", k_block=CAND_KB))
    key = kin + (mutation, near, bw)
    if key not in _MOCK_OUT:
        x32, p32, fw = _MOCK_FWD[kin]
        gr = R.block_backward(fw, x32, p32, shape, B, C, K, dy.to(device=device, dtype=torch.float32), kv_only=kv,
                              mutation=mutation, near=near, **dict(bw))
        out = {k: _cpu(v) for k, v in fw.items() if k in R.SAVED_NAMES and v is not None}
        out["y"] = _cpu(fw["y"])
        out.update({k: _cpu(v) for k, v in gr.items()})
        _MOCK_OUT[key] = out
    return _MOCK_OUT[key]


def mock_cache_clear(keep_control=False):
    """keep_control: drop only the mutated outputs (the forwards and the unmutated outputs stay)."""
    if keep_control:
        for k in [k for k in _MOCK_OUT if k[-3] is not None or k[-2] is not None]:
            del _MOCK_OUT[k]
        return
    _MOCK_FWD.clear()
    _MOCK_OUT.clear()
