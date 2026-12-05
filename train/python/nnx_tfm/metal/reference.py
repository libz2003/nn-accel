"""Functional reference of one nnx-tfm transformer block, and of the model forward through the blocks (DESIGN-metal.md §7).

Written from DESIGN-metal.md §4 (forward), §4.6 (kv_only / K = 0), §6 (gates) and DESIGN.md §5.2, independently of the Metal code
(gen.py, the templates, ops.py). Pure torch ops, so autograd through impl="exact" gives the reference gradients too (step 2).

Row layout (§4.1): X [N, d], N = B * (C + K); context rows first (sample b, token t -> row b*C + t), then the candidate rows
(sample b, candidate j -> row B*C + b*K + j). Attention (ctx-full, §4.3): a context query sees the C context keys of its sample;
a candidate query sees those C keys and itself (candidates never see each other). K = 0: no candidate rows.

kv_only (the last-layer shortcut, §4.6): LN1 and qkv on all N rows, the Q columns of the context rows are 0; attention, proj,
LN2, FFN only on the candidate rows, and every tensor saved only for candidate rows is compact [N_c, .] (N_c = B * K):
lse, o, xmid, mu2, rs2, xt2, u, hid, y.

impl:
  "exact"    explicit math in the dtype of the inputs (float64 -> the reference R of §7): two-pass LN variance, F.linear, softmax
             via logsumexp; returns mu / rs / lse too.
  "blocked"  the float32 baseline 3 of §7: the same math with the Metal summation pattern: bias preloaded into the accumulator,
             the reduction dimension in k_block chunks (in increasing k), the residual added afterwards; online softmax over the keys
             in key order (m starts at the first key's score, §4.3); the gates in their float32 forms (§6). Every dh dot product of
             the attention (the scores incl. a candidate's own-key score) goes through ONE helper, dh_dot (fix round 5 part C,
             decision E3-c (a+), deviation 97), the helper G2's attn_backward uses for its scores, dP and D, so lse, the recomputed
             scores, dP and D are mutually consistent on the CPU and on MPS. dh_dot's order is Metal's (§4.3 / §3.3; deviation
             98): lane l of L lanes adds the products of elements l, l + L, l + 2L, ... from a zero accumulator, then the
             simd_shuffle_xor butterfly; L = block_forward's attn_lanes (None -> the defaults.py Tuning's resolved attn.lanes,
             default_attn_lanes); L = 1 is index order.
  "torch"    the PyTorch ops of model.py's path (F.layer_norm, F.linear, torch.softmax, model._ffn_act with the given backend): the
             baselines 1 (MPS float32) and 2 (CPU float32). mu, rs, lse are None (PyTorch does not give them, §7).
gate_mode (rswiglu / qswiglu; ignored for relu / swiglu):
  "exact"    the real-number gate in the input dtype (the library's eager double backend = model.double())
  "f32"      the float32 gate bit for bit (model.qswiglu_f32_exact / rswiglu_f32_exact, §6.1) = what the Metal block must give
  "torch"    the library gate with rsilu_backend (model.py's float32 training path)
  default: "f32" for impl="blocked" or round_f32, "torch" for impl="torch", else "exact".
round_f32: round every float32 storage point (LN outputs, qkv, o, residual sums, hid, y) like model.emulate_f32.
mutation: one of MUTATIONS, a deliberate error (T15e: the tolerance rule must catch each one; see mutation_note()).
"""

import math
import types

import torch
import torch.nn.functional as F

from nnx_tfm import model as _TM
from nnx_tfm.metal import defaults as _DF
from nnx_tfm.metal import rms_defaults as _RD     # step 2b (S2B-12 C1): the RMS forms' defaults

__all__ = ["PARAM_NAMES", "SAVED_NAMES", "FFN_KINDS", "MUTATIONS", "block_forward", "model_forward", "params_from_block",
           "shape_of", "layer_norm", "gate", "rows_of", "mutation_note",
           # step 2 (backward additions)
           "BWD_MUTATIONS", "GRAD_NAMES", "INTER_GRAD_NAMES", "bwd_mutation_note", "tree_sum", "group_partials",
           "colsum_two_level", "colsum_metal", "wgrad_seq", "seq_sum", "dh_dot", "default_attn_lanes", "ln_backward", "gate_backward", "attn_backward",
           "block_backward"]

PARAM_NAMES = ("ln1_w", "ln1_b", "w_qkv", "b_qkv", "w_proj", "b_proj", "ln2_w", "ln2_b", "w1", "b1", "w2", "b2")
SAVED_NAMES = ("mu1", "rs1", "xt1", "qkv", "lse", "o", "xmid", "mu2", "rs2", "xt2", "u", "hid")   # §5.4 order (lse | P)
FFN_KINDS = ("relu", "swiglu", "rswiglu", "qswiglu")
MUTATIONS = ("cand_no_self", "cand_sees_cands", "var_unbiased", "no_eps", "var_e_x2", "swap_ac", "skip_last_row_group",
             "pad_nonzero")
_MUTATION_NOTES = {
    "cand_no_self": "a candidate query does not see its own key",
    "cand_sees_cands": "a candidate query sees every candidate of its sample (not only itself)",
    "var_unbiased": "LN variance divided by d - 1",
    "no_eps": "LN without eps",
    "var_e_x2": "LN variance as E[x^2] - mu^2 (one pass); must fail on the large-offset input group",
    "swap_ac": "gate halves a and c swapped",
    "skip_last_row_group": "the last row group (rows >= row_block * (ceil(N / row_block) - 1)) of every row kernel not written "
                           "(the reference writes 0 there)",
    "pad_nonzero": "padding columns left non-zero: Metal only (the reference has no padding; this is a no-op here)",
}


def mutation_note(name):
    return _MUTATION_NOTES[name]


def _get(shape, k, default=None):
    if isinstance(shape, dict):
        return shape.get(k, default)
    return getattr(shape, k, default)


def shape_of(shape):
    """BlockShape-like (object or dict with d, H, dh, h, ffn, eps; attn_bias / ffn_bias optional) -> plain dict with E, g, F1."""
    s = {k: _get(shape, k) for k in ("d", "H", "dh", "h", "ffn", "eps", "attn_bias", "ffn_bias")}
    if s["ffn"] not in FFN_KINDS:
        raise ValueError(f"ffn {s['ffn']!r} not one of {FFN_KINDS}")
    s["E"] = s["H"] * s["dh"]
    s["g"] = 1 if s["ffn"] == "relu" else 2
    s["F1"] = s["g"] * s["h"]
    nk, nb = _norm_of(shape)                     # step 2b: the norm kind; keys only off the default (a default shape's dict as today)
    if nk != NORM_KINDS[0]:
        s["norm"], s["norm_bias"] = nk, nb
    return s


def shape_from_model(model):
    nk, nb = _norm_of(model)                     # step 2b (S2B-1 (4)): the model's attributes are the truth
    if nk != NORM_KINDS[0]:
        return {"d": model.d, "H": model.H, "dh": model.dh, "h": model.h, "ffn": model.ffn_kind, "eps": model.eps,
                "attn_bias": model.blocks[0].qkv.bias is not None if len(model.blocks) else None,
                "ffn_bias": model.blocks[0].ff1.bias is not None if len(model.blocks) else None, "norm": nk, "norm_bias": nb}
    return {"d": model.d, "H": model.H, "dh": model.dh, "h": model.h, "ffn": model.ffn_kind, "eps": model.eps,
            "attn_bias": model.blocks[0].qkv.bias is not None if len(model.blocks) else None,
            "ffn_bias": model.blocks[0].ff1.bias is not None if len(model.blocks) else None}


def params_from_block(blk):
    """model._Block -> {name: tensor or None} in PARAM_NAMES (the module's own parameters: autograd reaches them)."""
    return {"ln1_w": blk.ln1.weight, "ln1_b": blk.ln1.bias, "w_qkv": blk.qkv.weight, "b_qkv": blk.qkv.bias,
            "w_proj": blk.proj.weight, "b_proj": blk.proj.bias, "ln2_w": blk.ln2.weight, "ln2_b": blk.ln2.bias,
            "w1": blk.ff1.weight, "b1": blk.ff1.bias, "w2": blk.ff2.weight, "b2": blk.ff2.bias}


def rows_of(B, C, K, kv_only=False):
    """(N, N_c, query rows): the rows of X whose attention / FFN outputs exist (all N, or the candidate rows for kv_only)."""
    N, Nc = B * (C + K), B * K
    return N, Nc, (torch.arange(B * C, N) if kv_only else torch.arange(N))


def _R(t, on):
    return t.float().to(t.dtype) if on else t


def layer_norm(x, w, b, eps, mutation=None, form="plain", var_scale=None, *, lanes=None, butterfly=None, rsqrt=None):
    """LN of the rows of x [R, d] (§4.2). Returns (xt, mu, r), xt = (x - mu) * r * w + b. form (fix round 6, F1 / C3; explicit
    only, the default stays "plain"; defaults.REF_LN_FORMS):
      "plain"          two-pass: mu = sum(x)/d, var = sum((x - mu)^2)/d clamped >= 0, r = 1/sqrt(var + eps), torch row sums and
                       torch.rsqrt (unchanged since step 1: the float64 R and every explicit caller keep their bits);
      "corrected"      ln_mm.metal.in :66-100 (_ln_corrected): Metal's lane-strided sums + simd_sum, the corrected mean and the
                       Chan-corrected variance;
      "welford_shift"  row_stats.metal.in :26-67 (_ln_welford_shift): per-lane Welford on x - x[0], Chan merge.
    mutation: var_unbiased / no_eps / var_e_x2 (the templates' MUT_VAR_D_MINUS_1 / MUT_NO_EPS / MUT_NAIVE_VAR branches in the
    corrected and welford_shift forms). var_scale: var *= var_scale before the clamp (a test-side near-bound LN mutation,
    t15_rule._ln_var). lanes / butterfly / rsqrt (corrected / welford_shift only; None = defaults.REF_LN_LANES / REF_LN_BUTTERFLY /
    REF_LN_RSQRT): the row-sum lanes, the simd_sum order, the float32 rsqrt rounding. In float32 every step is a float32 operation."""
    if form not in _DF.REF_LN_FORMS:
        raise ValueError(f"layer_norm: form {form!r} not one of {_DF.REF_LN_FORMS}")
    if form != "plain":
        return _ln_metal(x, w, b, eps, mutation, form, var_scale, lanes, butterfly, rsqrt)
    if lanes is not None or butterfly is not None or rsqrt is not None:
        raise ValueError("layer_norm: lanes / butterfly / rsqrt apply to the corrected / welford_shift forms only")
    d = x.shape[-1]
    mu = x.sum(-1) / d
    xc = x - mu[:, None]
    if mutation == "var_e_x2":
        var = (x * x).sum(-1) / d - mu * mu
    else:
        var = (xc * xc).sum(-1) / (d - 1 if mutation == "var_unbiased" else d)
    if var_scale is not None:
        var = var * var_scale
    var = torch.clamp(var, min=0)
    r = torch.rsqrt(var if mutation == "no_eps" else var + eps)
    xt = xc * r[:, None]
    if w is not None:
        xt = xt * w
    if b is not None:
        xt = xt + b
    return xt, mu, r


def _ln_lane_sums(v, lanes):
    """[R, d] -> [R, lanes]: lane l adds v[:, l], v[:, l + L], v[:, l + 2L], ... one element at a time from a +0 accumulator (the
    templates' `for (c = lane; c < NNX_D; c += NNX_SIMD) s += xr[c]`); a lane with no element left adds nothing."""
    acc = v.new_zeros(v.shape[0], lanes)
    for lo in range(0, v.shape[-1], lanes):
        w = min(lanes, v.shape[-1] - lo)
        acc = acc + v[:, lo:lo + lanes] if w == lanes else torch.cat([acc[:, :w] + v[:, lo:lo + w], acc[:, w:]], dim=-1)
    return acc


def _ln_check_lanes(lanes):
    if not isinstance(lanes, int) or isinstance(lanes, bool) or lanes < 1 or lanes & (lanes - 1):
        raise ValueError(f"layer_norm: lanes must be a power of two >= 1, got {lanes!r}")


def _ln_simd_sum(v, order):
    """simd_sum over the last dim (the lanes) of v [R, L] -> [R] in the modelled order (defaults.REF_LN_BUTTERFLIES): xor_desc /
    xor_asc = the butterfly v_l = v_l + v_(l xor off) with off = L/2 .. 1 / 1 .. L/2 (every lane ends with the same value; lane
    0's is returned), seq = lane 0 + lane 1 + ... in lane order."""
    L = v.shape[-1]
    if order not in _DF.REF_LN_BUTTERFLIES:
        raise ValueError(f"layer_norm: butterfly {order!r} not one of {_DF.REF_LN_BUTTERFLIES}")
    if order == "seq":
        acc = v[:, 0]
        for l in range(1, L):
            acc = acc + v[:, l]
        return acc
    offs = []
    off = L // 2
    while off > 0:
        offs.append(off)
        off //= 2
    if order == "xor_asc":
        offs.reverse()
    ix = torch.arange(L, device=v.device)
    for off in offs:
        v = v + v[:, ix ^ off]
    return v[:, 0]


def _rsqrt_f32_cr(v):
    """Correctly rounded float32 rsqrt of a float32 CPU tensor: float64 rsqrt rounded to float32; a result within
    defaults.REF_LN_TIE_REL (relative) of a float32 midpoint is decided exactly (1/sqrt(v) > m  <=>  m^2 v < 1, rationals)."""
    r64 = torch.rsqrt(v.double())
    y = r64.float()
    y64 = y.double()
    up = r64 > y64
    nb = torch.nextafter(y, torch.where(up, torch.full_like(y, math.inf), torch.full_like(y, -math.inf)))
    mid = (y64 + nb.double()) / 2                                     # exact (two float32 values, 25-bit significand)
    near = torch.isfinite(r64) & (r64 > 0) & torch.isfinite(nb) & ((r64 - mid).abs() <= _DF.REF_LN_TIE_REL * r64)
    if bool(near.any()):
        from fractions import Fraction
        y = y.clone()
        flat_v, flat_y, flat_nb, flat_m = v.reshape(-1), y.view(-1), nb.reshape(-1), mid.reshape(-1)
        for i in torch.nonzero(near.reshape(-1)).reshape(-1).tolist():
            m = Fraction(float(flat_m[i]))
            above = m * m * Fraction(float(flat_v[i])) < 1                  # the true value lies above the midpoint
            lo, hi = sorted((float(flat_y[i]), float(flat_nb[i])))
            if m * m * Fraction(float(flat_v[i])) == 1:                      # an exact tie (not reachable for float32 inputs)
                pick = lo if (torch.tensor(lo, dtype=torch.float32).view(torch.int32) & 1) == 0 else hi
            else:
                pick = hi if above else lo
            flat_y[i] = pick
    return y


def _ln_rsqrt(a, mode):
    """rsqrt of the corrected / welford_shift forms. float32: mode "f64_round" = correctly rounded (_rsqrt_f32_cr), "torch" =
    torch.rsqrt; on a device without float64 (MPS) defaults.REF_LN_RSQRT_NOF64 decides: "device" = torch.rsqrt on the device
    (its rounding is NOT verified until fix round 6 F3), "cpu" = mode on the CPU, moved back. Other dtypes: torch.rsqrt."""
    if mode not in _DF.REF_LN_RSQRTS:
        raise ValueError(f"layer_norm: rsqrt {mode!r} not one of {_DF.REF_LN_RSQRTS}")
    if a.dtype != torch.float32 or mode == "torch":
        return torch.rsqrt(a)
    if a.device.type == "mps":
        nof = _DF.REF_LN_RSQRT_NOF64
        if nof not in _DF.REF_LN_RSQRT_NOF64S:
            raise ValueError(f"defaults.REF_LN_RSQRT_NOF64 {nof!r} not one of {_DF.REF_LN_RSQRT_NOF64S}")
        if nof == "device":
            return torch.rsqrt(a)
        return _rsqrt_f32_cr(a.detach().cpu()).to(a.device)
    return _rsqrt_f32_cr(a)


def _ln_metal(x, w, b, eps, mutation, form, var_scale, lanes, butterfly, rsqrt):
    """The corrected (ln_mm.metal.in :66-100) and welford_shift (row_stats.metal.in :26-67) forms, operation for operation (the
    generated code has fp_contract off: no FMA). Divisions by float(d) as in the templates; d - 1 for var_unbiased."""
    L = _DF.REF_LN_LANES if lanes is None else lanes
    order = _DF.REF_LN_BUTTERFLY if butterfly is None else butterfly
    rmode = _DF.REF_LN_RSQRT if rsqrt is None else rsqrt
    _ln_check_lanes(L)
    d = x.shape[-1]
    ssum = lambda t: _ln_simd_sum(_ln_lane_sums(t, L), order)  # noqa: E731
    mu = ssum(x) / d
    if mutation == "var_e_x2":                         # MUT_NAIVE_VAR (both templates): no Chan term, no mean correction
        var = ssum(x * x) / d - mu * mu
    elif form == "corrected":
        t = x - mu[:, None]
        q = ssum(t * t)
        tsr = ssum(t)
        mu = mu + tsr / d                                  # corrected mean (deviation 59)
        var = (q - tsr * tsr / d) / (d - 1 if mutation == "var_unbiased" else d)
    else:                                                   # welford_shift
        m2 = _ln_welford_m2(x, L)
        mu = mu + ssum(x - mu[:, None]) / d                 # corrected mean (row_stats.metal.in :50-54)
        var = m2 / (d - 1 if mutation == "var_unbiased" else d)
    if var_scale is not None:
        var = var * var_scale
    var = torch.where(var < 0, torch.zeros_like(var), var)    # (var < 0) ? 0 : var -- NaN passes (the templates' comment)
    r = _ln_rsqrt(var if mutation == "no_eps" else var + eps, rmode)
    xt = (x - mu[:, None]) * r[:, None]
    if w is not None:
        xt = xt * w
    if b is not None:
        xt = xt + b
    return xt, mu, r


def _ln_welford_m2(x, L):
    """row_stats.metal.in :28-47: per lane (count, mean, M2) with Welford's update over its columns of v = x - x[0] (cnt += 1;
    dl = v - mean; mean += dl / cnt; m2 += dl * (v - mean)), then Chan's merge in the template's explicit butterfly
    (defaults.REF_LN_WELFORD_MERGE): n = cnt + cb; if n > 0: dl = mb - mean, f = cb / n, mean += dl * f,
    m2 = m2 + qb + dl * dl * cnt * f; cnt = n (every lane, as on the GPU). -> lane 0's M2 [R]."""
    v = x - x[:, :1]
    R_, d = v.shape
    cnt, mean, m2 = v.new_zeros(R_, L), v.new_zeros(R_, L), v.new_zeros(R_, L)
    for lo in range(0, d, L):
        w = min(L, d - lo)
        vv = v[:, lo:lo + w]
        c1 = cnt[:, :w] + 1
        dl = vv - mean[:, :w]
        mn = mean[:, :w] + dl / c1
        q1 = m2[:, :w] + dl * (vv - mn)
        cnt, mean, m2 = (torch.cat([a, o[:, w:]], dim=-1) for a, o in ((c1, cnt), (mn, mean), (q1, m2)))
    order = _DF.REF_LN_WELFORD_MERGE
    if order not in ("xor_desc", "xor_asc"):
        raise ValueError(f"defaults.REF_LN_WELFORD_MERGE {order!r}: xor_desc or xor_asc")
    offs = []
    off = L // 2
    while off > 0:
        offs.append(off)
        off //= 2
    if order == "xor_asc":
        offs.reverse()
    ix = torch.arange(L, device=x.device)
    for off in offs:
        cb, mb, qb = cnt[:, ix ^ off], mean[:, ix ^ off], m2[:, ix ^ off]
        n = cnt + cb
        dl = mb - mean
        f = cb / n
        pos = n > 0
        mean = torch.where(pos, mean + dl * f, mean)
        m2 = torch.where(pos, m2 + qb + dl * dl * cnt * f, m2)
        cnt = n
    return m2[:, 0]


# ================================================================================================ RMSNorm (step 2b, additions only)
# runs/metal-tfm/step2b/decisions.md S2B-1 (2): ms = mean of x^2 over the d features; r = rsqrt(ms + eps); x~ = (x r) w (+ b when the
# bias is on; bias off skips the add). Backward on g = dx~ w, x^ = x r: m2 = mean(g x^); dx = r (g - x^ m2) (no mean(g) term).
# mu: +0.0 in every row (the saved mu slots; S2B-1 (6)). Forms: rms_defaults.REF_RMS_FORMS / REF_RMS_BWD_FORMS (comment there; the
# Metal orders of d/design_K.md K7.1). The LayerNorm functions above are not used for the arithmetic; the helpers _ln_lane_sums,
# _ln_simd_sum and _ln_rsqrt (the simdgroup / rsqrt hardware model) are called unchanged.
NORM_KINDS = ("layernorm", "rmsnorm")                                   # = config.NORM_KINDS = model.NORM_KINDS (unit-checked)
RMS_MUTATIONS = ("rms_sub_mean", "rms_d_minus_1", "rms_no_eps", "rms_eps_outside", "rms_bias_dropped", "rms_bias_added")
RMS_BWD_MUTATIONS = ("rms_bwd_mean_g", "rms_bwd_no_mean_gxh", "rms_onload_no_gain")
_RMS_MUTATION_NOTES = {
    "rms_sub_mean": "the row mean subtracted as LayerNorm does (ms of x - m, x~ from x - m; mu holds m)",
    "rms_d_minus_1": "ms divided by d - 1",
    "rms_no_eps": "r = rsqrt(ms), no eps",
    "rms_eps_outside": "r = 1 / (sqrt(ms) + eps)",
    "rms_bias_dropped": "bias on: x~ without + b (forward)",
    "rms_bias_added": "bias off: x~ + 1 in every column (the registered all-ones vector; forward)",
    "rms_bwd_mean_g": "backward with LayerNorm's mean(g) term: r ((g - mean(g)) - x^ m2)",
    "rms_bwd_no_mean_gxh": "backward without the x^ mean(g x^) term (m2 = 0)",
    "rms_onload_no_gain": "the recomputed x~ of the weight gradients without the gain: x r (+ b)",
}
_LN_ONLY_FWD = ("var_unbiased", "no_eps", "var_e_x2")                    # MUTATIONS entries that act in LayerNorm only
_LN_ONLY_BWD = ("ln_bwd_no_mean_gx", "ln_bwd_no_mean_g")                # BWD_MUTATIONS entries that act in LayerNorm only


def rms_mutation_note(name):
    return _RMS_MUTATION_NOTES[name]


def _norm_of(shape):
    """(kind, bias) of a BlockShape-like object, a shape dict or a TfmModel: kind absent / None -> "layernorm"; bias absent / None
    -> the kind's default (layernorm on, rmsnorm off). Refused: an unknown kind, a non-bool bias, layernorm without bias."""
    kind = _get(shape, "norm")
    kind = NORM_KINDS[0] if kind is None else kind
    if kind not in NORM_KINDS:
        raise ValueError(f"norm {kind!r} not one of {NORM_KINDS}")
    bias = _get(shape, "norm_bias")
    bias = (kind == NORM_KINDS[0]) if bias is None else bias
    if not isinstance(bias, bool):
        raise ValueError(f"norm_bias {bias!r} must be a bool (None: the kind's default)")
    if kind == NORM_KINDS[0] and not bias:
        raise ValueError("norm: layernorm without bias is not built (step 2b, S2B-1 (1))")
    return kind, bias


def _rms_of(s):
    """shape_of's dict -> is the norm RMSNorm?"""
    return s.get("norm") == NORM_KINDS[1]


def _rms_check(s, p, mutation, rms_mutation, ln_only, rms_names):
    """Step 2b: the mutation / bias consistency of one block_forward / block_backward call (fails closed, as validate refuses)."""
    if not _rms_of(s):
        if rms_mutation is not None:
            raise ValueError(f"rms_mutation {rms_mutation!r} needs norm 'rmsnorm'")
        return
    if mutation in ln_only:
        raise ValueError(f"mutation {mutation!r} is a LayerNorm mutation; norm = 'rmsnorm'")
    if rms_mutation is not None and rms_mutation not in rms_names:
        raise ValueError(f"unknown rms_mutation {rms_mutation!r} (one of {rms_names})")
    for n in ("ln1_b", "ln2_b"):
        if (p.get(n) is not None) != s["norm_bias"]:
            raise ValueError(f"rmsnorm with norm_bias {s['norm_bias']}: {n} must be {'a tensor' if s['norm_bias'] else 'None'}")
    if rms_mutation == "rms_bias_dropped" and not s["norm_bias"]:
        raise ValueError("rms_mutation 'rms_bias_dropped' needs norm_bias on")
    if rms_mutation == "rms_bias_added" and s["norm_bias"]:
        raise ValueError("rms_mutation 'rms_bias_added' needs norm_bias off")


def _rms_frag_pairs(v, init_zero):
    """[R, d] -> [R, DT, J]: per REF_RMS_TILE-wide column tile c and pair lane j (columns c T + 2 j, c T + 2 j + 1; columns >= d
    count +0.0): the forward's nnx_frag_pair a + b (init_zero False) or the backward's s = +0, s += p0, s += p1 (init_zero True)."""
    T = _RD.REF_RMS_TILE
    R_, d = v.shape
    DT = -(-d // T)
    pad = v.new_zeros(R_, DT * T)
    pad[:, :d] = v
    t3 = pad.reshape(R_, DT, T // 2, 2)
    a, b = t3[..., 0], t3[..., 1]
    if init_zero:
        a = torch.zeros_like(a) + a
    return a + b


def _rms_frag_reduce(p):
    """[R, DT, J] -> [R]: nnx_tree_sum over the tiles (strides 1, 2, 4, ...; p[c] += p[c + st] for c a multiple of 2 st with
    c + st < DT), then nnx_frag_rowsum over the J pair lanes (v += v(j xor 1), then v += v(j xor 2), ...); lane 0's value."""
    DT = p.shape[1]
    vals = [p[:, c] for c in range(DT)]
    st = 1
    while st < DT:
        for c in range(0, DT - st, 2 * st):
            vals[c] = vals[c] + vals[c + st]
        st *= 2
    v = vals[0]
    J = v.shape[-1]
    ix = torch.arange(J, device=v.device)
    off = 1
    while off < J:
        v = v + v[:, ix ^ off]
        off *= 2
    return v[:, 0]


def _rms_rowsum(v, form, lanes, butterfly, bwd=False):
    """Row sums of v [R, d] in the form's order (plain: torch's sum; tree: tree_sum; simd: lanes + simd_sum; frag: K7.1)."""
    if form == "plain":
        return v.sum(-1)
    if form == "tree":
        return tree_sum(v, -1)
    if form == "simd":
        L = _DF.REF_LN_LANES if lanes is None else lanes
        _ln_check_lanes(L)
        return _ln_simd_sum(_ln_lane_sums(v, L), _DF.REF_LN_BUTTERFLY if butterfly is None else butterfly)
    return _rms_frag_reduce(_rms_frag_pairs(v, bwd))


def rms_norm(x, w, b, eps, mutation=None, form="plain", *, lanes=None, butterfly=None, rsqrt=None):
    """RMSNorm of the rows of x [R, d] (step 2b, S2B-1 (2)) -> (xt, mu, r): r = rsqrt(sum(x^2) / d + eps), xt = (x r) w, + b when b
    is not None; mu = +0.0 per row (the saved mu slot). form: rms_defaults.REF_RMS_FORMS ("plain" = the float64 R's math; "simd" /
    "frag" = the kernels' float32 orders, d/design_K.md K7.1: eps rounded to x's dtype once, the division by float(d), rsqrt by
    _ln_rsqrt with rsqrt (None = defaults.REF_LN_RSQRT)). lanes / butterfly: the simd form's (None = REF_LN_LANES / REF_LN_BUTTERFLY).
    mutation: one of RMS_MUTATIONS (the forward ones; the kernels' MUT_RMS_* definitions, d/design_K.md K3.1). Every step is one
    operation in x's dtype."""
    if form not in _RD.REF_RMS_FORMS:
        raise ValueError(f"rms_norm: form {form!r} not one of {_RD.REF_RMS_FORMS}")
    if form == "plain" and (lanes is not None or butterfly is not None or rsqrt is not None):
        raise ValueError("rms_norm: lanes / butterfly / rsqrt apply to the simd / frag forms only")
    if form == "frag" and (lanes is not None or butterfly is not None):
        raise ValueError("rms_norm: lanes / butterfly apply to the simd form only")
    if mutation is not None and mutation not in RMS_MUTATIONS:
        raise ValueError(f"rms_norm: unknown mutation {mutation!r}")
    if mutation == "rms_bias_dropped" and b is None:
        raise ValueError("rms_norm: rms_bias_dropped needs a bias")
    if mutation == "rms_bias_added" and b is not None:
        raise ValueError("rms_norm: rms_bias_added needs no bias")
    d = x.shape[-1]
    mu = x.new_zeros(x.shape[0])
    t = x
    if mutation == "rms_sub_mean":
        mu = _rms_rowsum(x, form, lanes, butterfly) / d
        t = x - mu[:, None]
    ms = _rms_rowsum(t * t, form, lanes, butterfly) / (d - 1 if mutation == "rms_d_minus_1" else d)
    if form == "plain":
        e = eps
        rsq = torch.rsqrt
    else:
        e = torch.tensor(eps, dtype=torch.float64).to(dtype=x.dtype, device=x.device)
        rm = _DF.REF_LN_RSQRT if rsqrt is None else rsqrt
        rsq = lambda a: _ln_rsqrt(a, rm)  # noqa: E731
    if mutation == "rms_no_eps":
        r = rsq(ms)
    elif mutation == "rms_eps_outside":
        r = 1 / (torch.sqrt(ms) + e)
    else:
        r = rsq(ms + e)
    xt = t * r[:, None]
    if w is not None:
        xt = xt * w
    if b is not None and mutation != "rms_bias_dropped":
        xt = xt + b
    if mutation == "rms_bias_added":
        xt = xt + 1
    return xt, mu, r


def rms_backward(g, xhat, r, mutation=None, form="plain", *, lanes=None, butterfly=None):
    """RMSNorm backward (S2B-1 (2)) on g = dx~ * w and x^ = x r [R, d], r [R]: r (g - x^ m2), m2 = rowsum(g x^) / d, the row sums in
    form rms_defaults.REF_RMS_BWD_FORMS ("plain" torch, "tree" tree_sum, "simd" ln_bwd_rows, "frag" bwd_ffn / bwd_qkv). mutation:
    rms_bwd_mean_g (LayerNorm's extra term: r ((g - m1) - x^ m2), m1 = rowsum(g) / d) or rms_bwd_no_mean_gxh (m2 = 0); the
    weight-gradient mutation rms_onload_no_gain lives in block_backward."""
    if form not in _RD.REF_RMS_BWD_FORMS:
        raise ValueError(f"rms_backward: form {form!r} not one of {_RD.REF_RMS_BWD_FORMS}")
    if form != "simd" and (lanes is not None or butterfly is not None):
        raise ValueError("rms_backward: lanes / butterfly apply to the simd form only")
    if mutation not in (None, "rms_bwd_mean_g", "rms_bwd_no_mean_gxh"):
        raise ValueError(f"rms_backward: mutation {mutation!r}")
    d = g.shape[-1]
    m2 = _rms_rowsum(g * xhat, form, lanes, butterfly, bwd=True) / d
    if mutation == "rms_bwd_no_mean_gxh":
        m2 = torch.zeros_like(m2)
    if mutation == "rms_bwd_mean_g":
        m1 = _rms_rowsum(g, form, lanes, butterfly, bwd=True) / d
        return r[:, None] * ((g - m1[:, None]) - xhat * m2[:, None])
    return r[:, None] * (g - xhat * m2[:, None])


_SEQ_CHUNK = _DF.REF_SEQ_CHUNK      # elements per numpy block in _linear_seq


def _linear_seq(a, w, b):
    """k_block = 1 on CPU float32, fast: acc = bias (or 0), then acc = f32(acc + f32(a_k w_k)) for k = 0, 1, ... in order -- the
    same roundings as the k_block = 1 loop below (bit-identical, tested in step 1b round 2), via numpy's add.accumulate (a
    sequential float32 scan; np.add.reduce would sum pairwise), in row chunks."""
    import numpy as np
    A = a.detach().numpy()
    W = w.detach().numpy()
    R_, k = A.shape
    nout = W.shape[0]
    out = np.empty((R_, nout), dtype=np.float32)
    b0 = np.zeros(nout, dtype=np.float32) if b is None else b.detach().numpy().astype(np.float32)
    step = max(1, _SEQ_CHUNK // max(1, nout * (k + 1)))
    for r0 in range(0, R_, step):
        blk = np.empty((min(step, R_ - r0), nout, k + 1), dtype=np.float32)
        blk[:, :, 0] = b0
        np.multiply(A[r0:r0 + step, None, :], W[None, :, :], out=blk[:, :, 1:])
        out[r0:r0 + step] = np.add.accumulate(blk, axis=2, dtype=np.float32)[:, :, -1]
    return torch.from_numpy(out)


def _linear(a, w, b, k_block=None):
    """a [R, k] @ w[out, k]^T + b. k_block: the Metal order (accumulator = bias, then the k chunks in increasing k)."""
    if not k_block:
        return F.linear(a, w, b)
    if k_block == 1 and a.device.type == "cpu" and a.dtype == torch.float32 and w.dtype == torch.float32 \
            and not (a.requires_grad or w.requires_grad or (b is not None and b.requires_grad)):
        return _linear_seq(a, w, b)
    k = a.shape[-1]
    acc = a.new_zeros(a.shape[0], w.shape[0]) if b is None else b.expand(a.shape[0], w.shape[0]).clone()
    for k0 in range(0, k, k_block):
        acc = acc + a[:, k0:k0 + k_block] @ w[:, k0:k0 + k_block].t()
    return acc


def _relu(u):
    """relu forward of DESIGN.md §5.2 (values unchanged since step 1: u < 0 -> +0; u >= 0 incl. -0 -> u, so -0 stays -0; NaN -> NaN)
    with ONE derivative convention (step 2 fix round 4, decision D1 "统一成0", 2026-11-09): relu'(u) = 1 where u > 0, 0 at
    u = +-0, u < 0 and NaN (= Metal nnx_relu_der, torch.relu's threshold_backward, model.py). Only the u > 0 branch carries
    autograd; the u == +-0 / NaN branch passes u's value detached (bit-identical forward, derivative 0)."""
    return torch.where(u > 0, u, torch.where(u < 0, torch.zeros_like(u), u.detach()))


class _SwiGLU64(torch.autograd.Function):
    """swiglu gate with the forward of §6.3 exactly as before (a / (1 + exp(-a)) * c, the same ops in the same order) and a stable
    analytic derivative (fix round 4, decision D3): autograd through the forward gives NaN once exp(-a) overflows (a <~ -710 in
    float64: a * inf / inf^2), so the float64 reference R had NaN gradients in gate_special (u up to +-1e7). Here
    s = 1 / (1 + exp(-a)), silu'(a) = s (1 + a (1 - s)) (finite for every finite a), with the limits silu'(+inf) = 1,
    silu'(-inf) = 0; NaN -> NaN. dc = g * silu(a) (the forward's own silu value)."""

    @staticmethod
    def forward(a, c):
        return a / (1 + torch.exp(-a)) * c

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, g):
        a, c = ctx.saved_tensors
        s = 1 / (1 + torch.exp(-a))
        ds = s * (1 + a * (1 - s))
        ds = torch.where(a == math.inf, torch.ones_like(ds), torch.where(a == -math.inf, torch.zeros_like(ds), ds))
        sil = a / (1 + torch.exp(-a))
        return g * c * ds, g * sil


def gate(kind, u, h, mode="exact", backend="auto", mutation=None):
    """The FFN activation on u [R, F1] -> hid [R, h] (§6). mode: see the module doc. Derivatives (fix round 4, D1 / D3): relu
    1 where u > 0 else 0 (_relu); swiglu "exact" through _SwiGLU64 (stable); qswiglu / rswiglu "exact" through the libraries'
    eager autograd.Function (analytic backward, t = min(|a|, 1e6): finite for finite a, checked at extreme inputs)."""
    if mutation == "swap_ac" and kind != "relu":
        u = torch.cat([u[:, h:], u[:, :h]], dim=-1)
    if kind == "relu":
        return _relu(u)                                            # NaN passes, -0 stays -0 (DESIGN.md §5.2); relu'(0) = 0
    if kind == "swiglu":
        a, c = u[:, :h], u[:, h:]
        if mode == "torch":
            return F.silu(a) * c
        return _SwiGLU64.apply(a, c)                                 # §6.3: a / (1 + exp(-a)), then * c (values unchanged)
    if kind == "qswiglu":
        _TM.qsilu_module()
        if mode == "f32":   # computed in float64 on the CPU (MPS has no float64), returned on u's device
            return _TM.qswiglu_f32_exact(u.detach().cpu().double(), h).to(device=u.device, dtype=u.dtype)
        return _TM._QS.qswiglu(u, backend="eager" if mode == "exact" else backend)
    _TM.rsilu_module()
    if mode == "f32":
        return _TM.rswiglu_f32_exact(u.detach().cpu().double(), h).to(device=u.device, dtype=u.dtype)
    return _TM._RS.rswiglu(u, backend="eager" if mode == "exact" else backend)


def _heads(t, b, n, H, dh):  # [b*n, H*dh] -> [b, H, n, dh]
    return t.reshape(b, n, H, dh).transpose(1, 2)


def _unheads(t):  # [b, H, n, dh] -> [b*n, H*dh]
    b, H, n, dh = t.shape
    return t.transpose(1, 2).reshape(b * n, H * dh)


def dh_dot(a, b, lanes=1):
    """sum over the last dim of a * b (broadcast over the other dims) in the attention kernels' order (fix round 5 part C, E3-c
    (a+) item 1: THE dh-dot helper of the blocked attention forward and of attn_backward; deviation 98: lanes). Separate multiply
    and add (no FMA), every accumulator starts at zero. lanes 1: one product added at a time in index order (bit for bit
    seq_sum(a * b, -1)). lanes L (a power of two): lane l adds the products of elements e = i L + l, i = 0, 1, ... (e < dh; a lane
    with no element left adds nothing), then the xor butterfly: for off = L / 2, L / 4, ..., 1: v_l = v_l + v_(l xor off); the
    result is lane 0's value (DESIGN-metal.md §4.3 / §3.3: per-lane slices of q / acc, simd_shuffle_xor)."""
    if a.shape[-1] != b.shape[-1]:
        raise ValueError(f"dh_dot: last dims {a.shape[-1]} != {b.shape[-1]}")
    if not isinstance(lanes, int) or isinstance(lanes, bool) or lanes < 1 or lanes & (lanes - 1):
        raise ValueError(f"dh_dot: lanes must be a power of two >= 1, got {lanes!r}")
    shape = torch.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    dt = torch.promote_types(a.dtype, b.dtype)
    n = a.shape[-1]
    if lanes == 1:
        acc = torch.zeros(shape, dtype=dt, device=a.device)
        for e in range(n):
            acc = acc + a[..., e] * b[..., e]
        return acc
    v = torch.zeros(shape + (lanes,), dtype=dt, device=a.device)
    for lo in range(0, n, lanes):
        w = min(lanes, n - lo)
        pr = a[..., lo:lo + w] * b[..., lo:lo + w]
        v = v + pr if w == lanes else torch.cat([v[..., :w] + pr, v[..., w:]], dim=-1)
    ix = torch.arange(lanes, device=a.device)
    off = lanes // 2
    while off > 0:
        v = v + v[..., ix ^ off]
        off //= 2
    return v[..., 0]


def default_attn_lanes(dh, backward=False):
    """The attention dot lanes of the defaults.py Tuning for head size dh (fix round 5 part C, deviation 98): attn.lanes, or for
    the backward bwd_attn.lanes; 0 = auto = config.attn_lanes (the smallest power of two meeting the attn.regs budget, §3.3; the
    backward's 0 = the forward's resolved lanes, attn_bwd.AttnBwdTuning.from_tuning). Read through config.Tuning() (defaults.py),
    not hard-coded; an arm's own lanes come from its Tuning (t16_common.attn_opts / t15_metal_fwd.arm_lanes)."""
    from nnx_tfm.metal import config as CF          # lazy: config is not needed by impl "exact" / "torch"
    return int(CF.attn_lanes(CF.Tuning(), types.SimpleNamespace(dh=dh), backward=backward))


def _scores_vs(qq, kk, lanes=1):
    """dh_dot of every query row of qq [b, H, nq, dh] with every key row of kk [b, H, nk, dh] -> [b, H, nq, nk] (no scale)."""
    return dh_dot(qq[:, :, :, None, :], kk[:, :, None, :, :], lanes)


def _online(scores, values):
    """Online softmax over keys in list order (§4.3): scores [..., j] list of [...] tensors, values list of [..., dh].
    m starts at the first score, z = 1, acc = v_0; then m' = max(m, s), z = z e^(m - m') + e^(s - m'), acc likewise."""
    m, z, acc = scores[0], torch.ones_like(scores[0]), values[0]
    for s, v in zip(scores[1:], values[1:]):
        m2 = torch.maximum(m, s)
        al, be = torch.exp(m - m2), torch.exp(s - m2)
        z = z * al + be
        acc = acc * al[..., None] + be[..., None] * v
        m = m2
    return acc / z[..., None], m + torch.log(z)


def _attention(qkv, B, C, K, H, dh, E, impl, kv_only, want_probs, mutation, round_f32, lanes=1):
    """-> o [rows, E], lse [rows, H] (None for impl torch), probs [B, H, n, n] or None. lanes: impl "blocked"'s dh_dot lanes
    (block_forward passes its attn_lanes; 1 = index order)."""
    BC = B * C
    q, k, v = qkv.split(E, dim=-1)
    scale = 1.0 / math.sqrt(dh)
    if qkv.dtype != torch.float64:
        scale = torch.tensor(scale, dtype=torch.float32).item()        # §3.1: scale is a float32 constant
    qc, kc, vc = (_heads(t[:BC], B, C, H, dh) for t in (q, k, v))           # [B, H, C, dh]
    qk, kk, vk = (_heads(t[BC:], B, K, H, dh) for t in (q, k, v))           # [B, H, K, dh]
    probs = None
    n = C + K
    if want_probs and impl == "blocked":
        raise ValueError("want_probs: impl 'exact' or 'torch' only")
    if want_probs:
        probs = qkv.new_zeros(B, H, n, n)
    outs, lses = [], []
    # context queries
    if not kv_only:
        if impl == "blocked":
            S_ = _scores_vs(qc, kc, lanes) * scale                                # dh_dot (E3-c item 1)
            sc = [S_[..., j] for j in range(C)]
            oc, lc = _online(sc, [vc[:, :, j:j + 1].expand_as(qc) for j in range(C)])
        else:
            s = (qc @ kc.transpose(-1, -2)) * scale
            if impl == "torch":
                p = torch.softmax(s, dim=-1)
                lc = None
            else:
                lc = torch.logsumexp(s, dim=-1)
                p = torch.exp(s - lc[..., None])
            oc = p @ vc
            if want_probs:
                probs[:, :, :C, :C] = p
        outs.append(_unheads(oc))
        lses.append(None if lc is None else lc.permute(0, 2, 1).reshape(BC, H))
    # candidate queries
    if K > 0:
        if mutation == "cand_sees_cands":
            if impl == "blocked":
                s_self = _scores_vs(qk, kk, lanes) * scale                   # [B, H, K, K] (dh_dot)
            else:
                s_self = (qk @ kk.transpose(-1, -2)) * scale                 # [B, H, K, K]
            v_self = vk
        else:
            if impl == "blocked":
                s_self = dh_dot(qk, kk, lanes)[..., None] * scale            # [B, H, K, 1] (dh_dot: the own-key score)
            else:
                s_self = (qk * kk).sum(-1, keepdim=True) * scale             # [B, H, K, 1]
            v_self = None
        if impl == "blocked":
            S_ = _scores_vs(qk, kc, lanes) * scale                            # dh_dot (E3-c item 1)
            sc = [S_[..., j] for j in range(C)]
            vl = [vc[:, :, j:j + 1].expand_as(qk) for j in range(C)]
            if mutation == "cand_sees_cands":
                sc += [s_self[..., j] for j in range(K)]
                vl += [vk[:, :, j:j + 1].expand_as(qk) for j in range(K)]
            elif mutation != "cand_no_self":
                sc.append(s_self[..., 0])
                vl.append(vk)
            ok, lk = _online(sc, vl)
        else:
            s_ctx = (qk @ kc.transpose(-1, -2)) * scale                      # [B, H, K, C]
            s = s_ctx if mutation == "cand_no_self" else torch.cat([s_ctx, s_self], dim=-1)
            if impl == "torch":
                p = torch.softmax(s, dim=-1)
                lk = None
            else:
                lk = torch.logsumexp(s, dim=-1)
                p = torch.exp(s - lk[..., None])
            ok = p[..., :C] @ vc
            if mutation == "cand_sees_cands":
                ok = ok + p[..., C:] @ v_self
            elif mutation != "cand_no_self":
                ok = ok + p[..., C:] * vk
            if want_probs:
                probs[:, :, C:, :C] = p[..., :C]
                if mutation == "cand_sees_cands":
                    probs[:, :, C:, C:] = p[..., C:]
                elif mutation != "cand_no_self":
                    probs[:, :, C:, C:] = torch.diag_embed(p[..., C])
        outs.append(_unheads(ok))
        lses.append(None if lk is None else lk.permute(0, 2, 1).reshape(B * K, H))
    o = torch.cat(outs, dim=0) if outs else qkv.new_zeros(0, E)
    lse = None if (not lses or lses[0] is None) else torch.cat(lses, dim=0)
    return _R(o, round_f32), lse, probs


def block_forward(x, p, shape, B, C, K, kv_only=False, impl="exact", gate_mode=None, backend="auto", round_f32=False,
                  k_block=None, row_block=None, want_probs=False, mutation=None, attn_lanes=None, ln_form=None, rms_mutation=None):
    """One block on X [N, d] (layout in the module doc). p: {PARAM_NAMES: tensor or None}. Returns a dict with
    y, mu1, rs1, xt1, qkv, lse, o, xmid, mu2, rs2, xt2, u, hid (+ probs if want_probs; + rows: the query-row indices into X).
    kv_only needs K > 0. mu / rs / lse are None for impl "torch". attn_lanes (impl "blocked" only; deviation 98): the attention
    dot lanes (None -> default_attn_lanes(dh), the defaults.py Tuning's). ln_form (fix round 6, F1 / C3): layer_norm's form for
    LN1 and LN2; None -> defaults.REF_LN_FORM ("corrected") for impl "blocked", "plain" for impl "exact"; impl "torch" takes
    none (F.layer_norm)."""
    s = shape_of(shape)
    d, H, dh, h, E = s["d"], s["H"], s["dh"], s["h"], s["E"]
    N, Nc, qrows = rows_of(B, C, K, kv_only)
    if x.shape != (N, d):
        raise ValueError(f"x has shape {tuple(x.shape)}, expected ({N}, {d}) for B={B}, C={C}, K={K}")
    if C < 1:
        raise ValueError("C >= 1 (schema)")
    if kv_only and K == 0:
        raise ValueError("kv_only needs candidates (K > 0)")
    if mutation is not None and mutation not in MUTATIONS:
        raise ValueError(f"unknown mutation {mutation!r}")
    if gate_mode is None:
        gate_mode = "torch" if impl == "torch" else ("f32" if impl == "blocked" or round_f32 else "exact")
    kb = k_block if impl == "blocked" else None
    lnmut = mutation if mutation in ("var_unbiased", "no_eps", "var_e_x2") else None
    if impl == "torch" and ln_form is not None:
        raise ValueError("ln_form: impl 'exact' or 'blocked' only")
    lnf = (_DF.REF_LN_FORM if impl == "blocked" else "plain") if ln_form is None else ln_form
    rms = _rms_of(s)                                                    # step 2b (S2B-1 (2)): RMSNorm for LN1 and LN2
    _rms_check(s, p, mutation, rms_mutation, _LN_ONLY_FWD, RMS_MUTATIONS)
    if rms and impl == "torch" and rms_mutation is not None:
        raise ValueError("rms_mutation: impl 'exact' or 'blocked' only")
    rmsf = (_RD.REF_RMS_FORM if impl == "blocked" else "plain") if ln_form is None else ln_form

    def ln(t, w, b):
        if rms:
            if impl == "torch":
                yt = F.rms_norm(t, (d,), w, s["eps"])
                return (yt if b is None else yt + b), None, None
            return rms_norm(t, w, b, s["eps"], rms_mutation, form=rmsf)
        if impl == "torch":
            return F.layer_norm(t, (d,), w, b, s["eps"]), None, None
        return layer_norm(t, w, b, s["eps"], lnmut, form=lnf)

    def skip_rows(t):
        if mutation != "skip_last_row_group" or t is None or not row_block or t.shape[0] == 0:
            return t
        last = row_block * ((t.shape[0] - 1) // row_block)
        keep = (torch.arange(t.shape[0], device=t.device) < last).reshape(-1, *([1] * (t.dim() - 1)))
        return torch.where(keep, t, torch.zeros_like(t))

    xt1, mu1, rs1 = ln(x, p["ln1_w"], p["ln1_b"])
    xt1 = _R(xt1, round_f32)
    qkv = _linear(xt1, p["w_qkv"], p["b_qkv"], kb)
    if kv_only:
        zero_q = torch.zeros(N, qkv.shape[-1], dtype=torch.bool, device=qkv.device)
        zero_q[:B * C, :E] = True
        qkv = torch.where(zero_q, torch.zeros_like(qkv), qkv)
    qkv = skip_rows(_R(qkv, round_f32))
    lanes = 1
    if impl == "blocked":
        lanes = default_attn_lanes(dh) if attn_lanes is None else attn_lanes
    o, lse, probs = _attention(qkv, B, C, K, H, dh, E, impl, kv_only, want_probs, mutation, round_f32, lanes=lanes)
    xq = x[B * C:] if kv_only else x
    xmid = _R(xq + _linear(o, p["w_proj"], p["b_proj"], kb), round_f32)
    xmid = skip_rows(xmid)
    xt2, mu2, rs2 = ln(xmid, p["ln2_w"], p["ln2_b"])
    xt2 = _R(xt2, round_f32)
    u = skip_rows(_linear(xt2, p["w1"], p["b1"], kb))
    hid = skip_rows(_R(gate(s["ffn"], u, h, gate_mode, backend, mutation), round_f32))
    y = skip_rows(_R(xmid + _linear(hid, p["w2"], p["b2"], kb), round_f32))
    return {"y": y, "mu1": mu1, "rs1": rs1, "xt1": skip_rows(xt1), "qkv": qkv, "lse": lse, "o": o, "xmid": xmid,
            "mu2": mu2, "rs2": rs2, "xt2": xt2, "u": u, "hid": hid, "probs": probs, "rows": qrows}


def _layer_norm_any(t, ln, impl, round_f32):
    if isinstance(ln, _TM.RMSNorm):                                     # step 2b: the model's final norm is RMSNorm
        if impl == "torch":
            yt = F.rms_norm(t, ln.normalized_shape, ln.weight, ln.eps)
            return _R(yt if ln.bias is None else yt + ln.bias, round_f32)
        return _R(rms_norm(t.reshape(-1, t.shape[-1]), ln.weight, ln.bias, ln.eps)[0].reshape(t.shape), round_f32)
    if impl == "torch":
        return _R(F.layer_norm(t, ln.normalized_shape, ln.weight, ln.bias, ln.eps), round_f32)
    return _R(layer_norm(t.reshape(-1, t.shape[-1]), ln.weight, ln.bias, ln.eps)[0].reshape(t.shape), round_f32)


def model_forward(model, x_ctx, x_cand=None, impl="exact", gate_mode=None, backend=None, round_f32=None, k_block=None,
                  block_fn=None, keep_layers=True):
    """TfmModel forward through the functional blocks (§4.1, §4.6). Token embedding (model._tokens) is the model's own code;
    the blocks are block_forward (or block_fn(x, params, layer, B, C, K, kv_only) -> dict with 'y', e.g. a Metal block);
    lnf, pooling and heads follow model.py. Returns dict(cand, ctx, layers=[block dicts], kv_only_last, ran_blocks).
    round_f32 defaults to model.emulate_f32; backend to model.rsilu_backend."""
    if round_f32 is None:
        round_f32 = model.emulate_f32
    if backend is None:
        backend = model.rsilu_backend
    R = lambda t: _R(t, round_f32)  # noqa: E731
    xc = x_ctx[..., :model.ctx_dim]
    B, C, d = xc.shape[0], model.C, model.d
    use_cand = model.has_cand and x_cand is not None
    K = x_cand.shape[1] if use_cand else 0
    out = {"cand": None, "ctx": None, "layers": [], "kv_only_last": False, "ran_blocks": False}
    if K == 0 and not model.need_pool:
        if use_cand:
            out["cand"] = x_cand.new_zeros(B, 0, model.n_cand)
        return out
    ctx = model._tokens("ctx", xc, model.type_ctx).reshape(B * C, d)
    parts = [ctx]
    if K:
        cand = model._tokens("cand", x_cand[..., :model.cand_dim], model.type_cand)[..., 0, :].reshape(B * K, d)
        parts.append(cand)
    X = torch.cat(parts, dim=0)
    kv_last = (not model.need_pool) and K > 0
    out["kv_only_last"], out["ran_blocks"] = kv_last, True
    for l, blk in enumerate(model.blocks):
        kv = kv_last and l == model.L - 1
        p = params_from_block(blk)
        if block_fn is not None:
            r = block_fn(X, p, l, B, C, K, kv)
        else:
            r = block_forward(X, p, shape_from_model(model), B, C, K, kv_only=kv, impl=impl, gate_mode=gate_mode,
                              backend=backend, round_f32=round_f32, k_block=k_block)
        if keep_layers:
            out["layers"].append(r)
        X = r["y"]
    if kv_last:
        Yc, Yk = None, X                                             # [N_c, d]
    else:
        Yc, Yk = X[:B * C], X[B * C:]
    if model.need_pool:
        m = R(_layer_norm_any(Yc.reshape(B, C, d), model.lnf, impl, round_f32).mean(dim=-2))
        if model.n_ctx:
            out["ctx"] = R(F.linear(m, model.head_ctx.weight, model.head_ctx.bias))
        upool = F.linear(m, model.head_cand_pool, model.head_cand.bias) if model.pooled else None
    if use_cand:
        hk = _layer_norm_any(Yk.reshape(B, K, d), model.lnf, impl, round_f32)
        if model.pooled:
            out["cand"] = R(F.linear(hk, model.head_cand.weight) + upool[..., None, :])
        else:
            out["cand"] = R(F.linear(hk, model.head_cand.weight, model.head_cand.bias))
    return out


# ================================================================================================ backward (step 2, additions only)
# The float32 baseline 3 of §7 for the gradients: the block backward of §5 written as explicit math in Metal's accumulation order,
# from the forward tensors of block_forward (impl "blocked") -- written from DESIGN-metal.md §5 / §6.1 and the step-2 contract,
# independently of the Metal kernels. Above this line only the blocked attention's dh dot products changed in step 2 (fix round 5
# part C: dh_dot in Metal's resolved lane order, deviations 97 / 98; lanes 1 = index order); impl "exact" / "torch" are unchanged.
#   input-gradient matmuls (G1: dhid = dy W2, dx~2 = du W1, do = dx_mid Wproj; G3: dx~1 = dqkv Wqkv): the k loop in increasing
#     k from a zero accumulator, one product added at a time (k_block 1, _mm; bit-identical to _linear_seq, refcheck);
#   LN backward (§5.1): g = dx~ * gamma, x^ = (x - mu) * r with the SAVED mu, r; m1 = sum(g) / d, m2 = sum(g * x^) / d (row sums
#     as fixed-shape pairwise trees, tree_sum); out = r * ((g - m1) - x^ * m2); dx_mid = dy + out; dx = dx_mid + out (G3);
#   gate backward (§6.1): da = (g * c) * s', dc = g * s, float32 forms of the libraries (qsilu / rsilu _ref32, numpy float32);
#     swiglu: silu' = sig * (1 + a * (1 - sig)); relu: g where a > 0;
#   attention backward (§5.1 G2; fix round 5 part C, decision E3-c (a+), deviation 97: Metal's DEFAULT formulation): every dh dot
#     product (the scores incl. the own-key score, dP_ij = dO_i . v_j, dO . v_own, D's dO . O) through dh_dot in Metal's resolved
#     lane order (deviation 98; lanes 1 = index order; the blocked forward's order too); E_ij = exp(s_ij - lse_i) with the saved lse; renorm (default
#     defaults.DEFAULTS["bwd_attn.renorm"]): P_ij = E_ij * (1 / Z_i), Z_i = the sum of E_ij over the row's keys in key order
#     (context keys, then the candidate's own key), else P = E; dsum (default DEFAULTS["bwd_attn.dsum"]): "o" D_i = dO_i . O_i,
#     "p" D_i = (sum_j E_ij dP_ij, same key order) * (1 / Z_i) with renorm (no division without renorm); dS = P (dP - D); phase A:
#     dQ_i += (scale * dS_ij) * k_j over the keys in order (context keys, then the candidate's own key; own-key dK / dV there);
#     phase B: dV_j += P_ij * dO_i, dK_j += (scale * dS_ij) * q_i over the queries that see context key j in order (context
#     queries, then the sample's candidates); kv_only: only candidate queries, the context rows' dQ = 0 (§4.6);
#   weight gradients (§5.2 grouped kernel order): rows in segments of wgrad_rows, inside a segment one product added at a time in
#     row order, then a pairwise tree over the segments (wgrad_seq);
#   1-D gradients (§5.3): per row group of M rows (G1: bwd_ffn.rows, G3: bwd_qkv.rows) a fixed-shape pairwise tree, then the
#     two-level colsum: chunks of `chunk` partials pairwise, then the chunk results pairwise (colsum_two_level).
# mutation / near: the step-2 contract mutations (BWD_MUTATIONS) as hooks for the teeth checks; near = (name, k) scales the
# mutation's term by f32(1 + k 2^-23) instead of dropping it (k = 0: unchanged).
BWD_MUTATIONS = ("bwd_no_D", "ln_bwd_no_mean_gx", "ln_bwd_no_mean_g", "gate_bwd_swap_ac", "colsum_drop_last",
                 "bwd_drop_last_rowgroup", "attn_bwd_no_cand_q", "attn_bwd_no_self_dk")
_BWD_MUTATION_NOTES = {
    "bwd_no_D": "G2 drops D_i (dS = P dP)  | near: D_i x s",
    "ln_bwd_no_mean_gx": "LN backward (LN1 and LN2) drops the x^ mean(g x^) term  | near: mean(g x^) x s",
    "ln_bwd_no_mean_g": "LN backward (LN1 and LN2) drops the mean(g) term  | near: mean(g) x s",
    "gate_bwd_swap_ac": "gate backward writes da to the c half and dc to the a half  | near: da x s",
    "colsum_drop_last": "the last row-group partial of every 1-D gradient is dropped  | near: that partial x s",
    "bwd_drop_last_rowgroup": "the last row group of G1 (du, dx_mid, do, its 1-D partials) and of G3 (dx, its partials) is skipped "
                              "(0)  | near: those rows x s",
    "attn_bwd_no_cand_q": "phase B skips the candidate queries (context dK / dV only from context queries)  | near: their terms x s",
    "attn_bwd_no_self_dk": "the candidate's own-key dK is dropped (dV kept)  | near: that dK x s",
}
GRAD_NAMES = ("dx",) + tuple("d" + n for n in PARAM_NAMES)       # dx, dln1_w, dln1_b, dw_qkv, db_qkv, ..., dw2, db2
INTER_GRAD_NAMES = ("dhid", "du", "dxmid", "do", "dqkv")          # the stage outputs inside the backward (G1: dhid, du, dxmid, do; G2)


def bwd_mutation_note(name):
    return _BWD_MUTATION_NOTES[name]


def _cdiv(a, b):
    return (a + b - 1) // b


def tree_sum(t, dim=0):
    """Fixed-shape pairwise sum along dim (the shape depends only on the length): adjacent pairs level by level, an odd count gets
    a zero appended. Length 0 -> zeros."""
    t = t.movedim(dim, 0)
    if t.shape[0] == 0:
        return t.new_zeros(t.shape[1:])
    while t.shape[0] > 1:
        if t.shape[0] % 2:
            t = torch.cat([t, torch.zeros_like(t[:1])], dim=0)
        t = t[0::2] + t[1::2]
    return t[0]


def _pad_rows(t, n):
    if t.shape[0] == n:
        return t
    return torch.cat([t, t.new_zeros((n - t.shape[0],) + tuple(t.shape[1:]))], dim=0)


def group_partials(t, M):
    """[R, cols] -> [ceil(R / M), cols]: each group of M rows summed by a fixed-shape pairwise tree (rows past R are 0)."""
    R_ = t.shape[0]
    G = max(1, _cdiv(R_, M))
    t3 = _pad_rows(t, G * M).reshape((G, M) + tuple(t.shape[1:]))
    return tree_sum(t3, 1)


def colsum_two_level(parts, chunk, mutation=None, scale=None):
    """§5.3 second stage: partials [G, cols] -> [cols]: chunks of `chunk` partials pairwise, then the chunk results pairwise.
    mutation colsum_drop_last: the last partial dropped; scale (near): the last partial times scale."""
    if mutation == "colsum_drop_last" or scale is not None:
        last = torch.zeros_like(parts[-1:]) if scale is None else parts[-1:] * scale
        parts = torch.cat([parts[:-1], last], dim=0)
    G = parts.shape[0]
    Gc = max(1, _cdiv(G, chunk))
    p3 = _pad_rows(parts, Gc * chunk).reshape((Gc, chunk) + tuple(parts.shape[1:]))
    return tree_sum(tree_sum(p3, 1), 0)


def colsum_metal(t, M, chunk, mutation=None, scale=None):
    """A 1-D gradient: column sums of t [R, cols] in Metal's order (group partials of M rows, then colsum_two_level)."""
    return colsum_two_level(group_partials(t, M), chunk, mutation, scale)


def wgrad_seq(A, Bm, rows):
    """A^T Bm for A [N, o], Bm [N, i] in the grouped weight-gradient kernel's order: segments of `rows` rows, inside a segment one
    product added at a time in row order (from 0), then a pairwise tree over the segments."""
    N, o, i = A.shape[0], A.shape[1], Bm.shape[1]
    if N == 0:
        return A.new_zeros(o, i)
    S = _cdiv(N, rows)
    A3 = _pad_rows(A, S * rows).reshape(S, rows, o)
    B3 = _pad_rows(Bm, S * rows).reshape(S, rows, i)
    acc = A.new_zeros(S, o, i)
    for r in range(min(rows, N)):
        acc = acc + A3[:, r, :, None] * B3[:, r, None, :]
    return tree_sum(acc, 0)


def _mm(a, w, k_block):
    """a [R, k] @ w [k, out] with the k loop of _linear (accumulator 0, k_block chunks in increasing k). k_block 1: one product
    added at a time (a separate multiply and add per step, no FMA; the same roundings as _linear's k_block 1 loop)."""
    if k_block == 1:
        acc = a.new_zeros(a.shape[0], w.shape[1])
        for j in range(a.shape[1]):
            acc = acc + a[:, j:j + 1] * w[j]
        return acc
    return _linear(a, w.t().contiguous(), None, k_block)


def seq_sum(t, dim=-1):
    """Sum along dim one element at a time in index order (a register accumulator)."""
    t = t.movedim(dim, 0)
    acc = torch.zeros_like(t[0])
    for j in range(t.shape[0]):
        acc = acc + t[j]
    return acc


def ln_backward(g, xhat, r, mutation=None, near=None, row_sum=None):
    """LN backward (§5.1) on g = dx~ * gamma: r * ((g - m1) - x^ * m2), m1 = sum(g) / d, m2 = sum(g x^) / d (row_sum: the row-sum
    function, default the fixed-shape pairwise tree). mutation ln_bwd_no_mean_g / ln_bwd_no_mean_gx drop m1 / m2; near =
    (name, scale) scales that term."""
    d = g.shape[-1]
    rs_ = row_sum or (lambda t: tree_sum(t, -1))
    m1 = rs_(g) / d
    m2 = rs_(g * xhat) / d
    if mutation == "ln_bwd_no_mean_g":
        m1 = torch.zeros_like(m1)
    if mutation == "ln_bwd_no_mean_gx":
        m2 = torch.zeros_like(m2)
    if near is not None and near[0] == "ln_bwd_no_mean_g":
        m1 = m1 * near[1]
    if near is not None and near[0] == "ln_bwd_no_mean_gx":
        m2 = m2 * near[1]
    return r[:, None] * ((g - m1[:, None]) - xhat * m2[:, None])


def gate_backward(kind, u, g, h, mode="f32", mutation=None, near=None):
    """du [R, F1] from u [R, F1] and dhid g [R, h] (§6). mode "f32": the float32 forms (qsilu / rsilu _ref32 in numpy float32:
    s = val(a), s' = deriv(a); da = (g * c) * s', dc = g * s); "exact": autograd through gate(kind, ..., "exact") in u's dtype."""
    if mode == "exact":
        uu = u.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            hid = gate(kind, uu, h, "exact")
            (du,) = torch.autograd.grad(hid, uu, g)
        return du.detach()
    if kind == "relu":
        return torch.where(u > 0, g, torch.zeros_like(g))
    a, c = u[:, :h], u[:, h:]
    if kind == "swiglu":
        sig = 1 / (1 + torch.exp(-a))
        s = a / (1 + torch.exp(-a))
        ds = sig * (1 + a * (1 - sig))
        da, dc = (g * c) * ds, g * s
    else:
        import numpy as np
        mod = _TM.qsilu_module() if kind == "qswiglu" else _TM.rsilu_module()
        val = mod.qsilu_ref_f32 if kind == "qswiglu" else mod.rsilu_ref_f32
        der = mod.qsilu_ref_deriv_f32 if kind == "qswiglu" else mod.rsilu_ref_deriv_f32
        an = a.detach().cpu().float().numpy()
        cn = c.detach().cpu().float().numpy()
        gn = g.detach().cpu().float().numpy()
        with np.errstate(all="ignore"):
            s, ds = val(an), der(an)
            da_n, dc_n = (gn * cn).astype(np.float32) * ds, (gn * s).astype(np.float32)
        da = torch.from_numpy(np.ascontiguousarray(da_n, dtype=np.float32)).to(u.device)
        dc = torch.from_numpy(np.ascontiguousarray(dc_n, dtype=np.float32)).to(u.device)
    if near is not None and near[0] == "gate_bwd_swap_ac":
        da = da * near[1]
    if mutation == "gate_bwd_swap_ac":
        return torch.cat([dc, da], dim=-1)
    return torch.cat([da, dc], dim=-1)


def attn_backward(qkv, lse, o, do, B, C, K, H, dh, kv_only=False, mutation=None, near=None, renorm=None, dsum=None,
                  lanes=None):
    """G2 (§5.1) in Metal's order and Metal's default formulation -> dqkv [N, 3E] (layout of qkv). lse / o / do have the query
    rows (all N, or the B*K candidate rows for kv_only). Phases 0 / A / B as in the module notes above; float ops in the input
    dtype. renorm / dsum: the bwd_attn.renorm / bwd_attn.dsum knobs (None -> defaults.DEFAULTS; an arm that overrides them gets
    the matching comparator, t16_common.attn_opts). lanes: dh_dot's lanes for every dh dot product (deviation 98; None ->
    default_attn_lanes(dh, backward=True) = the defaults.py Tuning's bwd_attn.lanes, 0 = the forward's)."""
    renorm = _DF.DEFAULTS["bwd_attn.renorm"] if renorm is None else renorm
    dsum = _DF.DEFAULTS["bwd_attn.dsum"] if dsum is None else dsum
    lanes = default_attn_lanes(dh, backward=True) if lanes is None else lanes
    if not isinstance(renorm, bool):
        raise ValueError(f"attn_backward: renorm must be a bool, got {renorm!r}")
    if dsum not in _DF.CHOICES["bwd_attn.dsum"]:
        raise ValueError(f"attn_backward: dsum {dsum!r} not in {_DF.CHOICES['bwd_attn.dsum']}")
    E = H * dh
    BC = B * C
    N = BC + B * K
    scale = 1.0 / math.sqrt(dh)
    if qkv.dtype != torch.float64:
        scale = torch.tensor(scale, dtype=torch.float32).item()
    sn = near[1] if near is not None else None
    q, k, v = qkv.split(E, dim=-1)
    qc, kc, vc = (_heads(t[:BC], B, C, H, dh) for t in (q, k, v))          # [B, H, C, dh]
    qk, kk, vk = (_heads(t[BC:], B, K, H, dh) for t in (q, k, v))          # [B, H, K, dh]
    nctx = 0 if kv_only else C

    def split_rows(t, width):   # query-row tensor -> (context part [B, H, C, width], candidate part [B, H, K, width])
        if kv_only:
            return None, _heads(t, B, K, H, width)
        return _heads(t[:BC], B, C, H, width), _heads(t[BC:], B, K, H, width)
    oc, ok_ = split_rows(o, dh)
    dc_, dk_ = split_rows(do, dh)
    lc, lk = split_rows(lse, 1)
    lc = None if lc is None else lc[..., 0]
    lk = lk[..., 0]

    def block(qq, dO, O, L, own):
        """One query block [B, H, nq, .] -> (P [.., nq, C], dS [.., nq, C], own-key (P_self, dS_self) or None). own: the
        candidates' own keys (kk, vk), seen last."""
        Ex = torch.exp(_scores_vs(qq, kc, lanes) * scale - L[..., None])      # E_ij over the context keys (key order)
        dP = _scores_vs(dO, vc, lanes)                                       # dP_ij = dO_i . v_j
        Es = dPs = rz = None
        if own is not None:
            Es = torch.exp(dh_dot(qq, own[0], lanes) * scale - L)             # the own key's E and dP
            dPs = dh_dot(dO, own[1], lanes)
        if renorm:
            Z = seq_sum(Ex, -1)                                              # key order: context keys ...
            if own is not None:
                Z = Z + Es                                                   # ... then the own key
            rz = 1.0 / Z
        if dsum == "o":
            D = dh_dot(dO, O, lanes)                                          # lanes 1: = seq_sum(dO * O, -1) bit for bit
        else:
            D = seq_sum(Ex * dP, -1)
            if own is not None:
                D = D + Es * dPs
            if renorm:
                D = D * rz
        if mutation == "bwd_no_D":
            D = torch.zeros_like(D)
        if near is not None and near[0] == "bwd_no_D":
            D = D * sn
        P = Ex * rz[..., None] if renorm else Ex
        dS = P * (dP - D[..., None])
        if own is None:
            return P, dS, None
        Ps = Es * rz if renorm else Es
        return P, dS, (Ps, Ps * (dPs - D))
    dq_c = dk_c = dv_c = None
    if nctx:
        Pc, dSc, _ = block(qc, dc_, oc, lc, None)
        dq_c = torch.zeros_like(qc)
        for j in range(C):                                               # phase A, context queries
            dq_c = dq_c + (scale * dSc[..., j])[..., None] * kc[:, :, j:j + 1]
    dq_k = torch.zeros_like(qk)
    dk_self = torch.zeros_like(kk)
    dv_self = torch.zeros_like(vk)
    if K > 0:
        Pk, dSk, (P_self, dS_self) = block(qk, dk_, ok_, lk, (kk, vk))
        for j in range(C):                                               # phase A, candidate queries: context keys ...
            dq_k = dq_k + (scale * dSk[..., j])[..., None] * kc[:, :, j:j + 1]
        dq_k = dq_k + (scale * dS_self)[..., None] * kk                  # ... then the own key
        dk_self = (scale * dS_self)[..., None] * qk
        if mutation == "attn_bwd_no_self_dk":
            dk_self = torch.zeros_like(dk_self)
        if near is not None and near[0] == "attn_bwd_no_self_dk":
            dk_self = dk_self * sn
        dv_self = P_self[..., None] * dk_
    # phase B: context key j over the queries that see it, in order (context queries, then the candidates)
    dk_c = torch.zeros_like(kc)
    dv_c = torch.zeros_like(vc)
    for j in range(C):
        dkj = torch.zeros_like(kc[:, :, 0])
        dvj = torch.zeros_like(vc[:, :, 0])
        for i in range(nctx):
            dvj = dvj + Pc[:, :, i, j][..., None] * dc_[:, :, i]
            dkj = dkj + (scale * dSc[:, :, i, j])[..., None] * qc[:, :, i]
        if mutation != "attn_bwd_no_cand_q":
            for i in range(K):
                tv = Pk[:, :, i, j][..., None] * dk_[:, :, i]
                tk = (scale * dSk[:, :, i, j])[..., None] * qk[:, :, i]
                if near is not None and near[0] == "attn_bwd_no_cand_q":
                    tv, tk = tv * sn, tk * sn
                dvj = dvj + tv
                dkj = dkj + tk
        dk_c[:, :, j] = dkj
        dv_c[:, :, j] = dvj
    dq_ctx = torch.zeros(BC, E, dtype=qkv.dtype, device=qkv.device) if dq_c is None else _unheads(dq_c)
    dq = torch.cat([dq_ctx, _unheads(dq_k)], dim=0)
    dk = torch.cat([_unheads(dk_c), _unheads(dk_self)], dim=0)
    dv = torch.cat([_unheads(dv_c), _unheads(dv_self)], dim=0)
    out = torch.cat([dq, dk, dv], dim=-1)
    if out.shape[0] != N:
        raise ValueError("attn_backward: row count")
    return out


def block_backward(fw, x, p, shape, B, C, K, dy, kv_only=False, row_g1=None, row_g3=None, wgrad_rows=None, chunk=None,
                   k_block=1, mutation=None, near=None, gate_mode="f32", attn_renorm=None, attn_dsum=None, attn_lanes=None,
                   attn_g2=None, wgrad_mode=None, rms_mutation=None):
    """The block backward of §5 in Metal's order (module notes above) from the forward dict fw of block_forward (impl "blocked":
    mu1, rs1, xt1, qkv, lse, o, xmid, mu2, rs2, xt2, u, hid), the block input x [N, d], params p and dy (y's rows: N, or B*K
    for kv_only). Row blocks default to the Tuning defaults (bwd_ffn.rows, bwd_qkv.rows, wgrad.rows, colsum.chunk).
    -> dict: GRAD_NAMES (dx and the 12 parameter gradients; None for an absent bias) + INTER_GRAD_NAMES (dhid, du, dxmid, do,
    dqkv). near = (mutation name, k): that mutation's term scaled by f32(1 + k 2^-23). attn_renorm / attn_dsum / attn_lanes: G2's
    bwd_attn.renorm / bwd_attn.dsum / lanes (None -> the defaults; attn_backward). attn_g2 (TEST HOOK, fix round 5 part C 6' (a),
    deviation 99): a callable with attn_backward's signature used as G2 instead (t16_common's morder_cpu baseline).
    wgrad_mode (fix round 6, F11 / C7): the four weight gradients dw2, dw1, dw_proj, dw_qkv: "seq" (None -> defaults.REF_WGRAD_MODE)
    = wgrad_seq in the grouped wgrad kernel's order, "mm" = torch.mm(A^T, B) on the tensors' device (ops.py wgrad.mode "mm", the
    reference arm; t16_common's blocked_mps follows the arm's wgrad.mode, defaults.REF_WGRAD_OF_ARM). The 1-D sums are unchanged."""
    if mutation is not None and mutation not in BWD_MUTATIONS:
        raise ValueError(f"unknown backward mutation {mutation!r}")
    wgm = _DF.REF_WGRAD_MODE if wgrad_mode is None else wgrad_mode
    if wgm not in _DF.REF_WGRAD_MODES:
        raise ValueError(f"block_backward: wgrad_mode {wgm!r} not in {_DF.REF_WGRAD_MODES}")

    def wgrad(A, Bm):
        """A^T Bm: wgrad_seq (mode "seq") or torch.mm (mode "mm", ops.py's arm: torch.mm(A.t(), Bm))."""
        return torch.mm(A.t(), Bm) if wgm == "mm" else wgrad_seq(A, Bm, WR)
    s = shape_of(shape)
    rms = _rms_of(s)                                                    # step 2b: the RMSNorm backward (S2B-1 (2))
    _rms_check(s, p, mutation, rms_mutation, _LN_ONLY_BWD, RMS_BWD_MUTATIONS)
    if rms and near is not None and near[0] in _LN_ONLY_BWD:
        raise ValueError(f"near {near[0]!r} is a LayerNorm term; norm = 'rmsnorm'")
    rbm = rms_mutation if rms_mutation in ("rms_bwd_mean_g", "rms_bwd_no_mean_gxh") else None
    d, H, dh, h = s["d"], s["H"], s["dh"], s["h"]
    D_ = _DF.DEFAULTS
    M1 = row_g1 or D_["bwd_ffn.rows"]
    M3 = row_g3 or D_["bwd_qkv.rows"]
    WR = wgrad_rows or D_["wgrad.rows"]
    CH = chunk or D_["colsum.chunk"]
    nr = None
    if near is not None:
        eps32 = torch.finfo(torch.float32).eps
        sc = torch.tensor(1.0 + near[1] * eps32, dtype=torch.float64).float().to(x.dtype).item()
        nr = (near[0], sc)
    BC = B * C
    xq = x[BC:] if kv_only else x

    def last_group(R_, M):
        m = torch.zeros(R_, dtype=torch.bool, device=x.device)
        if R_:
            m[M * ((R_ - 1) // M):] = True
        return m[:, None]

    def rowgroup(t, M):
        if t is None or t.shape[0] == 0:
            return t
        if mutation == "bwd_drop_last_rowgroup":
            return torch.where(last_group(t.shape[0], M), torch.zeros_like(t), t)
        if nr is not None and nr[0] == "bwd_drop_last_rowgroup":
            return torch.where(last_group(t.shape[0], M), t * nr[1], t)
        return t

    def csum(t, M, skip_group=True):
        """1-D gradient of t's columns; under bwd_drop_last_rowgroup the skipped group contributes nothing (skip_group)."""
        if skip_group and mutation == "bwd_drop_last_rowgroup":
            t = torch.where(last_group(t.shape[0], M), torch.zeros_like(t), t)
        cmut = mutation if mutation == "colsum_drop_last" else None
        csc = nr[1] if (nr is not None and nr[0] == "colsum_drop_last") else None
        return colsum_metal(t, M, CH, cmut, csc)
    lnm = mutation if mutation in ("ln_bwd_no_mean_g", "ln_bwd_no_mean_gx") else None
    lnn = nr if (nr is not None and nr[0] in ("ln_bwd_no_mean_g", "ln_bwd_no_mean_gx")) else None
    gm = mutation if mutation == "gate_bwd_swap_ac" else None
    gn = nr if (nr is not None and nr[0] == "gate_bwd_swap_ac") else None
    hid = fw.get("hid")
    if hid is None or hid.numel() == 0:
        hid = gate(s["ffn"], fw["u"], h, "f32")
    # ---- G1 (the query rows: N, or B*K for kv_only)
    dhid = _mm(dy, p["w2"], k_block)
    du = rowgroup(gate_backward(s["ffn"], fw["u"], dhid, h, gate_mode, gm, gn), M1)
    dxt2 = _mm(du, p["w1"], k_block)
    xhat2 = (fw["xmid"] - fw["mu2"][:, None]) * fw["rs2"][:, None]
    if rms:
        xhat2 = fw["xmid"] * fw["rs2"][:, None]                         # x^ = x r: mu is not read (S2B-1 (6))
    g2 = dxt2 * p["ln2_w"] if p["ln2_w"] is not None else dxt2
    dxmid = rowgroup(dy + ln_backward(g2, xhat2, fw["rs2"], lnm, lnn), M1)
    if rms:
        dxmid = rowgroup(dy + rms_backward(g2, xhat2, fw["rs2"], rbm, form=_RD.REF_RMS_BWD_FORM), M1)
    do = rowgroup(_mm(dxmid, p["w_proj"], k_block), M1)
    out = {"dhid": dhid, "du": du, "dxmid": dxmid, "do": do}
    out["db2"] = csum(dy, M1) if p["b2"] is not None else None
    out["db1"] = csum(du, M1) if p["b1"] is not None else None
    out["dln2_w"] = csum(dxt2 * xhat2, M1) if p["ln2_w"] is not None else None
    out["dln2_b"] = csum(dxt2, M1) if p["ln2_b"] is not None else None
    out["db_proj"] = csum(dxmid, M1) if p["b_proj"] is not None else None
    xt2 = fw.get("xt2")
    if xt2 is None or xt2.numel() == 0:
        xt2 = xhat2 * p["ln2_w"] if p["ln2_w"] is not None else xhat2
        if p["ln2_b"] is not None:
            xt2 = xt2 + p["ln2_b"]
    if rms and rms_mutation == "rms_onload_no_gain" and (fw.get("xt2") is None or fw["xt2"].numel() == 0):
        xt2 = xhat2 if p["ln2_b"] is None else xhat2 + p["ln2_b"]
    out["dw2"] = wgrad(dy, hid)
    out["dw1"] = wgrad(du, xt2)
    out["dw_proj"] = wgrad(dxmid, fw["o"])
    # ---- G2
    g2 = attn_backward if attn_g2 is None else attn_g2
    dqkv = g2(fw["qkv"], fw["lse"], fw["o"], do, B, C, K, H, dh, kv_only, mutation, nr, renorm=attn_renorm, dsum=attn_dsum,
              lanes=attn_lanes)
    out["dqkv"] = dqkv
    # ---- G3 (all N rows)
    dxt1 = _mm(dqkv, p["w_qkv"], k_block)
    xhat1 = (x - fw["mu1"][:, None]) * fw["rs1"][:, None]
    if rms:
        xhat1 = x * fw["rs1"][:, None]
    g1 = dxt1 * p["ln1_w"] if p["ln1_w"] is not None else dxt1
    lp = ln_backward(g1, xhat1, fw["rs1"], lnm, lnn)
    if rms:
        lp = rms_backward(g1, xhat1, fw["rs1"], rbm, form=_RD.REF_RMS_BWD_FORM)
    if kv_only:
        dx = torch.cat([lp[:BC], dxmid + lp[BC:]], dim=0)
    else:
        dx = dxmid + lp
    out["dx"] = rowgroup(dx, M3)
    out["db_qkv"] = csum(dqkv, M3) if p["b_qkv"] is not None else None
    out["dln1_w"] = csum(dxt1 * xhat1, M3) if p["ln1_w"] is not None else None
    out["dln1_b"] = csum(dxt1, M3) if p["ln1_b"] is not None else None
    xt1 = fw.get("xt1")
    if xt1 is None or xt1.numel() == 0:
        xt1 = xhat1 * p["ln1_w"] if p["ln1_w"] is not None else xhat1
        if p["ln1_b"] is not None:
            xt1 = xt1 + p["ln1_b"]
    if rms and rms_mutation == "rms_onload_no_gain" and (fw.get("xt1") is None or fw["xt1"].numel() == 0):
        xt1 = xhat1 if p["ln1_b"] is None else xhat1 + p["ln1_b"]
    out["dw_qkv"] = wgrad(dqkv, xt1)
    return out


__all__ += ["NORM_KINDS", "RMS_MUTATIONS", "RMS_BWD_MUTATIONS", "rms_norm", "rms_backward", "rms_mutation_note"]   # step 2b


# ================================================================ step 3: Metal's matrix-multiply sums, emulated exactly
# runs/metal-tfm/step3/decisions.md S3-1 (9); design: runs/metal-tfm/step3/d/design_R.md R1. NEW functions only: nothing above
# this line changes (block_forward, block_backward, _linear, _mm, blocked_seq's k_block 1 and every baseline stay as they were;
# the texts that call blocked_seq or k_block 1 "Metal's order" describe a block length of 0 only, without the fused rounding).
# The eight sites of the tiled path (design_K.md K12.1): forward qkv, proj, ff1 (both gate halves), ff2 (mm_rows.metal.in);
# backward dhid, dx~2, do, dx~1 (bwd_mm.metal.in). The chain: acc := start value (the bias, or +0), then for k = 0 .. pad8(K) - 1
# in increasing k acc := fma(a_k, w_k, acc), ONE float32 rounding per product (the padded columns k >= K are +0 products). The
# blocked form with block length b: r_1 = the chain over [0, b) from the start value, r_j = the chain over [(j - 1) b, j b) from
# +0 (the last block may be shorter and holds the padded columns), S = r_1, then S := fl(S + r_j) for j = 2, 3, ... in order.
from nnx_tfm.metal import hw as _HW          # noqa: E402  step 3: the tile edge MMA (the py lint allows no literal above 2 here)
from nnx_tfm.metal import limits as _LIM     # noqa: E402  step 3: the defaults of mm_block, mm_block_thr, mm_block_auto (S3-1 (7))

MM_SITES = ("qkv", "proj", "ff1", "ff2", "dhid", "dx2", "do", "dx1")
MM_FWD_SITES = ("qkv", "proj", "ff1", "ff2")
MM_AUTO = "auto"
BLOCK_MM_MUTATIONS = ("blk_drop_one", "blk_start_each", "blk_overlap", "blk_none", "blk_drop_last")    # = config.BLOCK_MUTATION_NAMES
MM_WRONG = ("half_b", "double_b", "start_last", "pairwise")          # B7's wrong emulations (teeth; design_R.md R5)


def mm_pad8(K):
    """pad8(K): K rounded up to a multiple of the tile edge (the kernels' KP)."""
    t = _HW.MMA
    return -(-int(K) // t) * t


def mm_site_lengths(shape):
    """{site: contraction length K} (= config.block_site_lengths): qkv d, proj E, ff1 d, ff2 h, dhid d, dx~2 F1 = g h, do d,
    dx~1 3 E."""
    s = shape_of(shape)
    return {"qkv": s["d"], "proj": s["E"], "ff1": s["d"], "ff2": s["h"], "dhid": s["d"], "dx2": s["F1"], "do": s["d"],
            "dx1": _HW.N_QKV * s["E"]}


def mm_site_block(K, mm_block=None, mm_block_thr=None, mm_block_auto=None):
    """The resolved block length of a site with contraction length K, as config.site_block resolves it (S3-1 (3)): the three
    values (None -> limits.py's defaults); a number -> itself (0 = the one chain); "auto" -> mm_block_auto where K > mm_block_thr,
    else 0. Refuses what config.block_values_reason refuses."""
    b = _LIM.MM_BLOCK_DEFAULT if mm_block is None else mm_block
    thr = _LIM.MM_BLOCK_THR_DEFAULT if mm_block_thr is None else mm_block_thr
    ba = _LIM.MM_BLOCK_AUTO_DEFAULT if mm_block_auto is None else mm_block_auto
    ok_int = (lambda v: isinstance(v, int) and not isinstance(v, bool))
    if not (b == MM_AUTO or (ok_int(b) and b >= 0 and b % _HW.MMA == 0)):
        raise ValueError(f"mm_block {b!r}: {MM_AUTO!r}, 0 or a positive multiple of {_HW.MMA}")
    if not (ok_int(thr) and thr >= 0):
        raise ValueError(f"mm_block_thr {thr!r}: an int >= 0")
    if not (ok_int(ba) and ba >= _HW.MMA and ba % _HW.MMA == 0):
        raise ValueError(f"mm_block_auto {ba!r}: a positive multiple of {_HW.MMA}")
    if b == MM_AUTO:
        return ba if K > thr else 0
    return b


def mm_resolve(shape, mm_block=None, mm_block_thr=None, mm_block_auto=None):
    """{site: [K, b]} of a shape: every site's contraction length and resolved block length (b = 0: the chain)."""
    Ks = mm_site_lengths(shape)
    return {st: [Ks[st], mm_site_block(Ks[st], mm_block, mm_block_thr, mm_block_auto)] for st in MM_SITES}


def mm_blocks(KP, b, mutation=None):
    """The blocks [(lo, hi)] of k = 0 .. KP - 1 for block length b (b = 0 or b >= KP: one block); the column ranges of the
    mutants blk_overlap (block 2 starts one tile early) and blk_none (block 1 ends one tile early) where there are >= 2 blocks."""
    if not b or b >= KP:
        return [(0, KP)]
    out = [(lo, min(lo + b, KP)) for lo in range(0, KP, b)]
    t = _HW.MMA
    if mutation == "blk_overlap":
        out[1] = (out[1][0] - t, out[1][1])
    elif mutation == "blk_none":
        out[0] = (out[0][0], out[0][1] - t)
    return out


def _mm_chain_np(A, W, acc, lo, hi):
    """The chain over columns [lo, hi) on numpy arrays: A [..., R, KP] and W [..., KP, O] float64 holding float32 values, acc
    [..., R, O] float64 holding float32 values (updated and returned). One step: p = a_k w_k (exact in float64: 24 + 24 bits);
    (s, e) = TwoSum(acc, p) (s = RN64(acc + p), s + e = acc + p exactly); s rounded to odd at 53 bits (s if e = 0 or s's last bit
    is 1, else the float64 neighbour of s on e's side); then RN32. Round to odd at p >= q + 2 bits followed by RN at q bits is
    the correctly rounded RN at q bits (53 >= 24 + 2), so every step is fl32(a_k w_k + acc) with ONE rounding: the fma."""
    import numpy as np
    big = np.float64(np.inf)
    for k in range(lo, hi):
        p = A[..., :, k, None] * W[..., None, k, :]
        s = acc + p
        bb = s - acc
        e = (acc - (s - bb)) + (p - bb)
        even = (s.view(np.int64) & 1) == 0
        need = (e != 0) & even
        if need.any():
            s = np.where(need, np.nextafter(s, np.where(e > 0, big, -big)), s)
        acc = s.astype(np.float32).astype(np.float64)
    return acc


def mm_site(a, wt, start=None, b=0, mutation=None, wrong=None, fwd=False):
    """One matrix-multiply site in Metal's order, on the CPU, exactly: a [R, K] float32, wt [K, O] float32 (the weight with k
    first: w.t() for a forward site's w [O, K], the backward's w [k, out] itself), start [O] float32 (the bias tile) or None (+0)
    -> float32 [R, O] (S, before the epilogue). b = 0: the chain; b > 0 (a multiple of 8): the blocked form (b >= pad8(K): one
    block, equal to the chain bit for bit). mutation: one of BLOCK_MM_MUTATIONS (the kernel flags' reference twins, design_K.md
    K8; only where b > 0 and there are >= 2 blocks; blk_start_each only with fwd, the mm_rows sites). wrong: one of MM_WRONG
    (B7's wrong emulations): "half_b" / "double_b" the blocked form with b / 2 / 2 b, "start_last" r_1 from +0 and the start
    value added after the last block, "pairwise" the block results summed pairwise (adjacent pairs level by level, an odd last
    one carried up)."""
    import numpy as np
    if a.dtype != torch.float32 or wt.dtype != torch.float32 or (start is not None and start.dtype != torch.float32):
        raise ValueError("mm_site: float32 operands only")
    if mutation is not None and mutation not in BLOCK_MM_MUTATIONS:
        raise ValueError(f"mm_site: unknown mutation {mutation!r}")
    if wrong is not None and wrong not in MM_WRONG:
        raise ValueError(f"mm_site: unknown wrong form {wrong!r}")
    R_, K_ = a.shape
    O_ = wt.shape[1]
    if wt.shape[0] != K_:
        raise ValueError(f"mm_site: a {tuple(a.shape)} and wt {tuple(wt.shape)} do not chain")
    KP = mm_pad8(K_)
    A = np.zeros((R_, KP), dtype=np.float64)
    W = np.zeros((KP, O_), dtype=np.float64)
    A[:, :K_] = a.detach().cpu().numpy().astype(np.float64)
    W[:K_, :] = wt.detach().cpu().numpy().astype(np.float64)
    st = np.zeros((O_,), dtype=np.float64) if start is None else start.detach().cpu().numpy().astype(np.float64)
    zero = np.zeros((R_, O_), dtype=np.float64)
    first = np.broadcast_to(st, (R_, O_)).copy()
    if wrong == "start_last":
        first = zero.copy()
    bb_ = b
    if b and wrong == "half_b":
        bb_ = b // 2
    elif b and wrong == "double_b":
        bb_ = b + b
    if bb_ % _HW.MMA:
        raise ValueError(f"mm_site: block length {bb_} is not a multiple of {_HW.MMA}")
    mut = mutation if (b and not (mutation == "blk_start_each" and not fwd)) else None
    blocks = mm_blocks(KP, bb_, mut)
    if not b:
        blocks = [(0, KP)]
    rs = []
    for j, (lo, hi) in enumerate(blocks):
        init = first if (j == 0 or mut == "blk_start_each") else zero
        rs.append(_mm_chain_np(A, W, init.copy(), lo, hi).astype(np.float32))
    keep = list(range(len(rs)))
    if len(rs) > 1 and mut == "blk_drop_one":
        keep = [j for j in keep if j != 1]
    if len(rs) > 1 and mut == "blk_drop_last":
        keep = [j for j in keep if j != len(rs) - 1]
    if wrong == "pairwise" and len(rs) > 1:
        lvl = [rs[j] for j in keep]
        while len(lvl) > 1:
            nxt = [np.add(lvl[i], lvl[i + 1], dtype=np.float32) for i in range(0, len(lvl) - 1, 2)]
            if len(lvl) % 2:
                nxt.append(lvl[-1])
            lvl = nxt
        S = lvl[0]
    else:
        S = rs[keep[0]]
        for j in keep[1:]:
            S = np.add(S, rs[j], dtype=np.float32)
    if wrong == "start_last" and start is not None:
        S = np.add(S, st.astype(np.float32)[None, :], dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(S, dtype=np.float32))


def block_forward_mm(x, p, shape, B, C, K, kv_only=False, mm_block=None, mm_block_thr=None, mm_block_auto=None, attn_lanes=None,
                     ln_form=None, mm_mutation=None, site_fn=None):
    """The block forward in Metal's default order for a shape (S3-1 (9)): block_forward(impl "blocked", gate "f32") with its four
    matrix multiplies replaced by mm_site at each site's resolved block length (mm_resolve: the chain at K <= mm_block_thr, the
    blocked form with mm_block_auto above, under "auto"; an override number at every site). float32 x and p. The norms are
    block_forward's blocked forms (REF_LN_FORM / REF_RMS_FORM; ln_form overrides as there), the attention _attention "blocked"
    at attn_lanes (None -> default_attn_lanes(dh)), the gate gate(.., "f32"); the residual adds fl(x + S) as block_forward.
    mm_mutation: one of BLOCK_MM_MUTATIONS at every site with b > 0 (blk_start_each at the forward sites; the kernels' flags).
    site_fn (TEST HOOK): site_fn(site, a, w, bias) -> the site's output in place of mm_site (w as block_forward passes it to
    _linear). -> block_forward's dict (probs None) + "mm": mm_resolve's table."""
    s = shape_of(shape)
    d, H, dh, h, E = s["d"], s["H"], s["dh"], s["h"], s["E"]
    N, Nc, qrows = rows_of(B, C, K, kv_only)
    if x.shape != (N, d):
        raise ValueError(f"x has shape {tuple(x.shape)}, expected ({N}, {d}) for B={B}, C={C}, K={K}")
    if C < 1:
        raise ValueError("C >= 1 (schema)")
    if kv_only and K == 0:
        raise ValueError("kv_only needs candidates (K > 0)")
    if mm_mutation is not None and mm_mutation not in BLOCK_MM_MUTATIONS:
        raise ValueError(f"unknown blocked-sum mutation {mm_mutation!r}")
    rms = _rms_of(s)
    _rms_check(s, p, None, None, _LN_ONLY_FWD, RMS_MUTATIONS)
    lnf = _DF.REF_LN_FORM if ln_form is None else ln_form
    rmsf = _RD.REF_RMS_FORM if ln_form is None else ln_form
    res = mm_resolve(s, mm_block, mm_block_thr, mm_block_auto)

    def ln(t, w, b):
        if rms:
            return rms_norm(t, w, b, s["eps"], None, form=rmsf)
        return layer_norm(t, w, b, s["eps"], None, form=lnf)

    def mm(site, a, w, bias):
        if site_fn is not None:
            return site_fn(site, a, w, bias)
        bs = res[site][1]
        return mm_site(a, w.t(), bias, bs, mutation=mm_mutation if bs else None, fwd=True)

    xt1, mu1, rs1 = ln(x, p["ln1_w"], p["ln1_b"])
    qkv = mm("qkv", xt1, p["w_qkv"], p["b_qkv"])
    if kv_only:
        zero_q = torch.zeros(N, qkv.shape[-1], dtype=torch.bool, device=qkv.device)
        zero_q[:B * C, :E] = True
        qkv = torch.where(zero_q, torch.zeros_like(qkv), qkv)
    lanes = default_attn_lanes(dh) if attn_lanes is None else attn_lanes
    o, lse, probs = _attention(qkv, B, C, K, H, dh, E, "blocked", kv_only, False, None, False, lanes=lanes)
    xq = x[B * C:] if kv_only else x
    xmid = xq + mm("proj", o, p["w_proj"], p["b_proj"])
    xt2, mu2, rs2 = ln(xmid, p["ln2_w"], p["ln2_b"])
    u = mm("ff1", xt2, p["w1"], p["b1"])
    hid = gate(s["ffn"], u, h, "f32", "auto", None)
    y = xmid + mm("ff2", hid, p["w2"], p["b2"])
    return {"y": y, "mu1": mu1, "rs1": rs1, "xt1": xt1, "qkv": qkv, "lse": lse, "o": o, "xmid": xmid,
            "mu2": mu2, "rs2": rs2, "xt2": xt2, "u": u, "hid": hid, "probs": probs, "rows": qrows, "mm": res}


def block_backward_mm(fw, x, p, shape, B, C, K, dy, kv_only=False, row_g1=None, row_g3=None, wgrad_rows=None, chunk=None,
                      gate_mode="f32", attn_renorm=None, attn_dsum=None, attn_lanes=None, attn_g2=None, wgrad_mode=None,
                      mm_block=None, mm_block_thr=None, mm_block_auto=None, mm_mutation=None, site_fn=None):
    """The block backward in Metal's default order for a shape (S3-1 (9)): block_backward without its mutation / near /
    rms_mutation hooks, with its four input-gradient matrix multiplies (dhid = dy W2, dx~2 = du W1, do = dxmid Wproj, dx~1 = dqkv
    Wqkv) replaced by mm_site from +0 at each site's resolved block length (as block_forward_mm). Every other line is
    block_backward's arithmetic (G2 attn_backward, colsum_metal, wgrad seq / mm, the norm backward forms). mm_mutation: one of
    BLOCK_MM_MUTATIONS at every backward site with b > 0 (blk_start_each has no backward flag: a no-op here). site_fn (TEST
    HOOK): site_fn(site, a, w) -> the site's output in place of mm_site (w as block_backward passes it to _mm). -> block_backward's
    dict + "mm"."""
    if mm_mutation is not None and mm_mutation not in BLOCK_MM_MUTATIONS:
        raise ValueError(f"unknown blocked-sum mutation {mm_mutation!r}")
    wgm = _DF.REF_WGRAD_MODE if wgrad_mode is None else wgrad_mode
    if wgm not in _DF.REF_WGRAD_MODES:
        raise ValueError(f"block_backward_mm: wgrad_mode {wgm!r} not in {_DF.REF_WGRAD_MODES}")
    s = shape_of(shape)
    rms = _rms_of(s)
    _rms_check(s, p, None, None, _LN_ONLY_BWD, RMS_BWD_MUTATIONS)
    d, H, dh, h = s["d"], s["H"], s["dh"], s["h"]
    res = mm_resolve(s, mm_block, mm_block_thr, mm_block_auto)
    D_ = _DF.DEFAULTS
    M1 = row_g1 or D_["bwd_ffn.rows"]
    M3 = row_g3 or D_["bwd_qkv.rows"]
    WR = wgrad_rows or D_["wgrad.rows"]
    CH = chunk or D_["colsum.chunk"]
    BC = B * C

    def mm(site, a, w):
        if site_fn is not None:
            return site_fn(site, a, w)
        bs = res[site][1]
        return mm_site(a, w, None, bs, mutation=mm_mutation if bs else None, fwd=False)

    def wgrad(A, Bm):
        return torch.mm(A.t(), Bm) if wgm == "mm" else wgrad_seq(A, Bm, WR)

    def csum(t, M):
        return colsum_metal(t, M, CH, None, None)

    hid = fw.get("hid")
    if hid is None or hid.numel() == 0:
        hid = gate(s["ffn"], fw["u"], h, "f32")
    # ---- G1 (the query rows: N, or B*K for kv_only)
    dhid = mm("dhid", dy, p["w2"])
    du = gate_backward(s["ffn"], fw["u"], dhid, h, gate_mode, None, None)
    dxt2 = mm("dx2", du, p["w1"])
    if rms:
        xhat2 = fw["xmid"] * fw["rs2"][:, None]
    else:
        xhat2 = (fw["xmid"] - fw["mu2"][:, None]) * fw["rs2"][:, None]
    g2 = dxt2 * p["ln2_w"] if p["ln2_w"] is not None else dxt2
    if rms:
        dxmid = dy + rms_backward(g2, xhat2, fw["rs2"], None, form=_RD.REF_RMS_BWD_FORM)
    else:
        dxmid = dy + ln_backward(g2, xhat2, fw["rs2"], None, None)
    do = mm("do", dxmid, p["w_proj"])
    out = {"dhid": dhid, "du": du, "dxmid": dxmid, "do": do}
    out["db2"] = csum(dy, M1) if p["b2"] is not None else None
    out["db1"] = csum(du, M1) if p["b1"] is not None else None
    out["dln2_w"] = csum(dxt2 * xhat2, M1) if p["ln2_w"] is not None else None
    out["dln2_b"] = csum(dxt2, M1) if p["ln2_b"] is not None else None
    out["db_proj"] = csum(dxmid, M1) if p["b_proj"] is not None else None
    xt2 = fw.get("xt2")
    if xt2 is None or xt2.numel() == 0:
        xt2 = xhat2 * p["ln2_w"] if p["ln2_w"] is not None else xhat2
        if p["ln2_b"] is not None:
            xt2 = xt2 + p["ln2_b"]
    out["dw2"] = wgrad(dy, hid)
    out["dw1"] = wgrad(du, xt2)
    out["dw_proj"] = wgrad(dxmid, fw["o"])
    # ---- G2
    g2f = attn_backward if attn_g2 is None else attn_g2
    dqkv = g2f(fw["qkv"], fw["lse"], fw["o"], do, B, C, K, H, dh, kv_only, None, None, renorm=attn_renorm, dsum=attn_dsum,
               lanes=attn_lanes)
    out["dqkv"] = dqkv
    # ---- G3 (all N rows)
    dxt1 = mm("dx1", dqkv, p["w_qkv"])
    if rms:
        xhat1 = x * fw["rs1"][:, None]
    else:
        xhat1 = (x - fw["mu1"][:, None]) * fw["rs1"][:, None]
    g1 = dxt1 * p["ln1_w"] if p["ln1_w"] is not None else dxt1
    if rms:
        lp = rms_backward(g1, xhat1, fw["rs1"], None, form=_RD.REF_RMS_BWD_FORM)
    else:
        lp = ln_backward(g1, xhat1, fw["rs1"], None, None)
    if kv_only:
        dx = torch.cat([lp[:BC], dxmid + lp[BC:]], dim=0)
    else:
        dx = dxmid + lp
    out["dx"] = dx
    out["db_qkv"] = csum(dqkv, M3) if p["b_qkv"] is not None else None
    out["dln1_w"] = csum(dxt1 * xhat1, M3) if p["ln1_w"] is not None else None
    out["dln1_b"] = csum(dxt1, M3) if p["ln1_b"] is not None else None
    xt1 = fw.get("xt1")
    if xt1 is None or xt1.numel() == 0:
        xt1 = xhat1 * p["ln1_w"] if p["ln1_w"] is not None else xhat1
        if p["ln1_b"] is not None:
            xt1 = xt1 + p["ln1_b"]
    out["dw_qkv"] = wgrad(dqkv, xt1)
    out["mm"] = res
    return out


__all__ += ["MM_SITES", "MM_FWD_SITES", "MM_AUTO", "BLOCK_MM_MUTATIONS", "MM_WRONG", "mm_pad8", "mm_site_lengths", "mm_site_block",
            "mm_resolve", "mm_blocks", "mm_site", "block_forward_mm", "block_backward_mm"]   # step 3
