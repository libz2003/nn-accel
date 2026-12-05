"""Shared parts of the T15 tests (DESIGN-metal.md §7, §8): the §8.2 config grid, the four Tuning settings, input groups,
the §7 tolerance rule, the §3.3 threadgroup-memory formulas, model configs for the reference validation.

Written from DESIGN-metal.md only (not from the Metal implementation). Numbers live here freely (tests are not linted)."""

import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.path.join(ROOT, "python") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "python"))
OUT = os.path.join(ROOT, "..", "common", "tests", "out")


def load_reference():
    """nnx_tfm.metal.reference; if the metal package does not import yet, load the file directly (it uses absolute imports)."""
    try:
        from nnx_tfm.metal import reference as R
        return R
    except Exception:
        import importlib.util
        p = os.path.join(ROOT, "python", "nnx_tfm", "metal", "reference.py")
        spec = importlib.util.spec_from_file_location("nnx_tfm_metal_reference_standalone", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m


def pad8(x):
    return (x + 7) // 8 * 8


# ------------------------------------------------------------------------------------------------ §8.2 config grid
def _c(name, d, H, dh, h, ffn, attn_bias=True, ffn_bias=True, eps=1e-5, CK=((22, 1),), Bs=(3,), kv_only=False, lanes=(),
       force_tiled_extra=False, pooled=True):
    return dict(name=name, d=d, H=H, dh=dh, h=h, ffn=ffn, attn_bias=attn_bias, ffn_bias=ffn_bias, eps=eps, CK=list(CK), Bs=list(Bs),
                kv_only=kv_only, lanes=list(lanes), force_tiled_extra=force_tiled_extra, pooled=pooled)


GRID = [
    _c("P", 64, 8, 8, 85, "qswiglu", CK=[(22, 1)], Bs=[1, 3, 1024]),
    _c("B", 64, 8, 8, 85, "qswiglu", CK=[(14, 1)], Bs=[1, 17, 1024], kv_only=True, pooled=False),
    _c("odd1", 44, 5, 12, 85, "relu", attn_bias=False, ffn_bias=False, CK=[(9, 3)], Bs=[7]),
    _c("odd2", 16, 1, 4, 7, "swiglu", attn_bias=False, ffn_bias=True, CK=[(1, 0), (1, 1), (2, 3)], Bs=[1, 5]),
    _c("odd3", 72, 6, 16, 96, "qswiglu", attn_bias=True, ffn_bias=False, eps=1e-3, CK=[(31, 2)], Bs=[33]),
    _c("small_d", 5, 1, 5, 3, "swiglu", CK=[(4, 2)], Bs=[3]),
    _c("small_d2", 20, 3, 5, 37, "qswiglu", CK=[(6, 1)], Bs=[11], lanes=[2, 4]),
    _c("d100", 100, 4, 12, 85, "rswiglu", CK=[(17, 3)], Bs=[9], lanes=[8], force_tiled_extra=True),
    _c("dh3", 24, 4, 3, 30, "relu", CK=[(5, 2)], Bs=[6], lanes=[2]),
    _c("ragged", 260, 4, 13, 333, "qswiglu", CK=[(37, 5)], Bs=[9], force_tiled_extra=True),
    _c("gate", 96, 3, 32, 129, "rswiglu", CK=[(13, 8)], Bs=[64]),
    _c("X", 128, 8, 16, 256, "qswiglu", CK=[(48, 8)], Bs=[16, 512]),
    _c("large", 256, 8, 32, 1024, "qswiglu", CK=[(128, 8)], Bs=[4, 16]),
    _c("bighead64", 64, 1, 64, 85, "relu", CK=[(20, 2)], Bs=[8]),
    _c("bighead128", 64, 2, 128, 85, "relu", CK=[(20, 2)], Bs=[8]),
    _c("bighead256", 64, 1, 256, 85, "relu", CK=[(20, 2)], Bs=[8]),
    _c("bighead512", 64, 1, 512, 85, "relu", CK=[(20, 2)], Bs=[8]),
    _c("bighead1024", 64, 1, 1024, 85, "relu", CK=[(20, 2)], Bs=[8]),
    _c("nocand", 64, 8, 8, 85, "qswiglu", CK=[(1, 0), (22, 0), (127, 0)], Bs=[9]),
    _c("n128", 64, 8, 8, 85, "qswiglu", CK=[(120, 8)], Bs=[8]),
]
GRID_BY_NAME = {g["name"]: g for g in GRID}
# extra kv_only coverage (the spec's B group is the kv_only one; odd1 adds K = 3 compact rows without biases)
KV_ONLY_EXTRA = ("odd1",)


def cases(names=None, max_B=None):
    """-> list of (cfg, B, C, K, kv_only) for the grid."""
    out = []
    for g in GRID:
        if names and g["name"] not in names:
            continue
        for C, K in g["CK"]:
            for B in g["Bs"]:
                if max_B and B > max_B:
                    continue
                kvs = [False]
                if K > 0 and (g["kv_only"] or g["name"] in KV_ONLY_EXTRA):
                    kvs = [True] if g["kv_only"] else [False, True]
                for kv in kvs:
                    out.append((g, B, C, K, kv))
    return out


def shape_dict(g):
    if g.get("norm") == "rmsnorm":      # step 2b (design_T.md T2.4): + norm, and norm_bias only when on (S2B-1 (1))
        s = dict({k: g[k] for k in ("d", "H", "dh", "h", "ffn", "attn_bias", "ffn_bias", "eps")}, norm="rmsnorm")
        if g.get("norm_bias") is True:
            s["norm_bias"] = True
        return s
    return {k: g[k] for k in ("d", "H", "dh", "h", "ffn", "attn_bias", "ffn_bias", "eps")}


LANE_KNOBS = ("attn.lanes", "attn.regs", "bwd_attn.lanes", "bwd_attn.regs")


def arm_lanes(g, B, C, K, kv, ov=None):
    """(forward, backward) attention dot lanes of an arm (fix round 5 part C, deviation 98: the blocked baselines' dh_dot follows
    them): config.Tuning.default_for(shape, run, the arm's LANE_KNOBS overrides) -> config.attn_lanes (forward; backward = the
    bwd_attn lanes, 0 = the forward's). The other overrides cannot change the lanes (default_for never re-fits attn.regs /
    bwd_attn.regs or the lanes fields, config.py)."""
    from nnx_tfm.metal import config as CF          # lazy (sys.path set above)
    shape = CF.BlockShape(**shape_dict(g))
    run = CF.RunShape(B=B, C=C, K=K, kv_only=kv)
    t = CF.Tuning.default_for(shape, run, {k: v for k, v in (ov or {}).items() if k in LANE_KNOBS})
    return int(CF.attn_lanes(t, shape)), int(CF.attn_lanes(t, shape, backward=True))


# ------------------------------------------------------------------------------------------------ the four Tuning settings (§8.2)
ROW_PREFIXES = ("ln_mm", "ffn", "ff2", "bwd_ffn", "bwd_qkv", "mm_rows")


def lanes_max(n, S=1, Hg=1, threads_max=1024, lanes_cap=32):
    np_ = pad8(n)
    L = lanes_cap
    while L > 1 and S * np_ * Hg * L > threads_max:
        L //= 2
    return L


def tunings(g, C, K):
    """[(name, overrides)]: default, min, alt, tiled (+ lanes variants, + nothing else). Overrides use the dotted names of §3.2."""
    n = C + K
    mn = {}
    for p in ROW_PREFIXES:
        mn.update({f"{p}.rows": 8, f"{p}.cols": 8, f"{p}.kc": 8, f"{p}.sg": 1, f"{p}.stage_w": False})
    mn.update({"ffn.fuse_ff2": False, "ln_mm.col_split": 1, "attn.samples": 1, "attn.heads": 1, "attn.lanes": lanes_max(n),
               "attn_stream.kblock": 8, "attn_stream.qblock": 8, "attn_stream.heads": 1, "row_stats.rows": 8, "row_stats.sg": 1})
    alt = {f"{p}.rows": 64 for p in ROW_PREFIXES if p != "mm_rows"}   # mm_rows (the tiled fallback) keeps its default
    alt.update({"attn.samples": 4, "attn.lanes": 2, "bwd_attn.stage": "all"})
    # step 1b round 2 (verify C2): min / alt are built through Tuning.default_for(overrides) ("_fit": the given fields fixed, the
    # rest re-fitted), so they stay on a fast form where one fits; and the kernel FORMS default_for / the tuner can select get
    # their own settings: tg = every threadgroup form; f1reg = the register F1; split = F3 + F4 unfused (register F4 where it
    # fits); split_tgF4 = unfused with the threadgroup F4 (nnx_ff2_res on mm_rows).
    fit = {"_fit": True}
    out = [("default", {}), ("min", dict(mn, **fit)), ("alt", dict(alt, **fit)), ("tiled", {"path": "tiled"})]
    out += FORM_TUNINGS
    for L in g["lanes"]:
        out.append((f"lanes{L}", {"attn.lanes": L}))
    return out


FORM_TUNINGS = [("tg", {"ln_mm.reg_form": False, "ffn.reg_form": False, "ff2.reg_form": False, "_fit": True}),
                ("f1reg", {"ln_mm.reg_form": True, "_fit": True}),
                ("split", {"ffn.fuse_ff2": False, "_fit": True}),
                ("split_tgF4", {"ffn.fuse_ff2": False, "ff2.reg_form": False, "_fit": True})]
FORM_NAMES = tuple(n for n, _ in FORM_TUNINGS)
# every template a forward plan can use; part grid / part coverage must generate each at least once ("mm_rows:f4" = the
# threadgroup F4 nnx_ff2_res on the mm_rows template)
FWD_TEMPLATES = ("ln_mm", "ln_mm_reg", "ffn", "ffn_reg", "ff2_reg", "mm_rows:f4", "mm_rows", "row_stats", "attn_fwd",
                 "attn_stream_fwd")


# ------------------------------------------------------------------------------------------------ §3.3 formulas (independent copy)
def fast_kernel_usage(shape, C, K, t):
    """§3.3 threadgroup floats + accumulator blocks + threads for the fast forward kernels, from a flat tuning dict t (dotted
    names). Returns {kernel: dict(floats, acc, threads)}; the caller compares with the implementation's path / pipeline numbers."""
    d, H, dh, h, ffn = shape["d"], shape["H"], shape["dh"], shape["h"], shape["ffn"]
    g = 1 if ffn == "relu" else 2
    ge = g
    dp, hp, Cp, np_ = pad8(d), pad8(h), pad8(C), pad8(C + K)

    def row(p):
        return t[f"{p}.rows"], t[f"{p}.cols"], t[f"{p}.kc"], t[f"{p}.sg"], (1 if t[f"{p}.stage_w"] else 0)

    out = {}
    M, Nt, kc, sg, st = row("ln_mm")
    arr = [M * dp, Nt * kc * st, sg * 64, 2 * M]
    out["ln_mm"] = dict(floats=sum(arr), arrays=arr, acc=math.ceil((M // 8) * (Nt // 8) / sg), threads=32 * sg)
    if t.get("ln_mm.reg_form"):
        out["ln_mm"] = reg_usage("ln_mm", shape, t)
    S, Hg, lanes = t["attn.samples"], min(t["attn.heads"], H), t["attn.lanes"]
    arr = [S * 2 * Cp * Hg * dh, (S * np_ * Hg * dh if t.get("attn.acc") == "tg" else 0)]
    out["attn_fwd"] = dict(floats=sum(arr), arrays=arr, acc=0, threads=S * np_ * Hg * lanes)
    M, Nt, kc, sg, st = row("ffn")
    if t["ffn.fuse_ff2"]:
        arr = [M * dp, max(M * kc, M * hp), g * Nt * kc * st, sg * 64 * ge, 2 * M]
    else:
        arr = [M * dp, M * kc, g * Nt * kc * st, sg * 64 * ge, 2 * M]
    out["ffn"] = dict(floats=sum(arr), arrays=arr, acc=math.ceil((M // 8) * (Nt // 8) * ge / sg), threads=32 * sg)
    if t.get("ffn.reg_form"):
        out["ffn"] = reg_usage("ffn", shape, t)
    if not t["ffn.fuse_ff2"]:
        M, Nt, kc, sg, st = row("ff2")
        arr = [M * kc, Nt * kc * st, sg * 64]
        out["ff2_res"] = dict(floats=sum(arr), arrays=arr, acc=math.ceil((M // 8) * (Nt // 8) / sg), threads=32 * sg)
        if t.get("ff2.reg_form"):
            out["ff2_res"] = reg_usage("ff2", shape, t)
    return out


def reg_need(kernel, shape, rows, cols, sg, fuse=True):
    """The register-form fragment budget (deviation 61, independent copy written from the deviation text, not from config.py):
    8x8 fragments live per lane, with RA = rows / (8 sg) row tiles per simdgroup, CT = cols / 8 column tiles per pass,
    DT = pad8(d) / 8, HT = pad8(h) / 8, g = 2 for the gated FFNs (1 for relu):
      ln_mm (F1):  RA*DT (x~) + RA*CT (accumulators) + 1 (W^T tile)
      ffn (F3):    max(proj: RA*DT + RA + 1,
                       ff1:  RA*DT + keep + g*RA*CT + 1,
                       ff2:  keep + RA*CT + 1 (fused only)),  keep = RA*HT + RA*DT when fused (hid and x_mid stay), else 0
      ff2 (F4):    RA*CT + RA + 1
    None when rows is not a multiple of 8 sg."""
    if rows % (8 * sg):
        return None
    ra, ct = rows // (8 * sg), cols // 8
    dt, ht = pad8(shape["d"]) // 8, pad8(shape["h"]) // 8
    g = 1 if shape["ffn"] == "relu" else 2
    if kernel == "ln_mm":
        return ra * dt + ra * ct + 1
    if kernel == "ff2":
        return ra * ct + ra + 1
    keep = (ra * ht + ra * dt) if fuse else 0
    return max(ra * dt + ra + 1, ra * dt + keep + g * ra * ct + 1, (keep + ra * ct + 1) if fuse else 0)


def reg_usage(kernel, shape, t):
    """Register form of kernel (ln_mm / ffn / ff2): no threadgroup memory at all; fits iff rows % (8 sg) == 0, 32 sg <= 1024
    threads and reg_need <= <kernel>.reg_tiles (deviation 61)."""
    rows, cols, sg = t[f"{kernel}.rows"], t[f"{kernel}.cols"], t[f"{kernel}.sg"]
    need = reg_need(kernel, shape, rows, cols, sg, bool(t.get("ffn.fuse_ff2", True)))
    budget = t[f"{kernel}.reg_tiles"]
    fits = need is not None and need <= budget and 32 * sg <= 1024
    return dict(form="reg", floats=0, arrays=[], acc=0, threads=32 * sg, need=need, budget=budget, fits=bool(fits))


def aligned_bytes(arrays, align=16):
    """Bytes of threadgroup arrays as Metal reports them: each non-empty float array rounded up to 16 bytes (§3.3)."""
    return sum((4 * n + align - 1) // align * align for n in arrays if n > 0)


def default_lanes(dh, regs, factor=2, cap=32):
    """§3.3: the smallest power of two lanes with factor * ceil(dh / lanes) <= regs (cap 32)."""
    L = 1
    while L < cap and factor * math.ceil(dh / L) > regs:
        L *= 2
    return L


# ------------------------------------------------------------------------------------------------ inputs (§8.2)
def gen_params(shape, scale, gen, dtype=torch.float64):
    """PyTorch default init (U(+-1/sqrt(in))) times scale for the linear layers; LN gain 1 + 0.3 N, LN bias 0.3 N (not the
    trivial 1 / 0, so gain / bias mix-ups show). Returns {PARAM_NAME: tensor or None} (float64 values that are float32)."""
    d, E, h = shape["d"], shape["H"] * shape["dh"], shape["h"]
    g = 1 if shape["ffn"] == "relu" else 2

    def U(o, i, n_out=None):
        b = 1.0 / math.sqrt(i)
        return ((torch.rand(o, i, generator=gen, dtype=torch.float64) * 2 - 1) * b * scale).float().double(), \
            ((torch.rand(o, generator=gen, dtype=torch.float64) * 2 - 1) * b * scale).float().double()

    p = {}
    p["ln1_w"] = (1 + 0.3 * torch.randn(d, generator=gen, dtype=torch.float64)).float().double()
    p["ln1_b"] = (0.3 * torch.randn(d, generator=gen, dtype=torch.float64)).float().double()
    p["ln2_w"] = (1 + 0.3 * torch.randn(d, generator=gen, dtype=torch.float64)).float().double()
    p["ln2_b"] = (0.3 * torch.randn(d, generator=gen, dtype=torch.float64)).float().double()
    p["w_qkv"], p["b_qkv"] = U(3 * E, d)
    p["w_proj"], p["b_proj"] = U(d, E)
    p["w1"], p["b1"] = U(g * h, d)
    p["w2"], p["b2"] = U(d, h)
    if not shape["attn_bias"]:
        p["b_qkv"] = p["b_proj"] = None
    if not shape["ffn_bias"]:
        p["b1"] = p["b2"] = None
    if shape.get("norm") == "rmsnorm" and shape.get("norm_bias") is not True:   # step 2b (S18): no RMS bias; drawn above (I7)
        p["ln1_b"] = p["ln2_b"] = None
    return {k: (v.to(dtype) if v is not None else None) for k, v in p.items()}


def gen_x(kind, N, d, gen):
    if kind == "gauss":
        return torch.randn(N, d, generator=gen, dtype=torch.float64).float().double()
    # "wiz": sparse 0/1 embedding (like Wizard inputs) through a random projection
    din = 3 * d
    z = (torch.rand(N, din, generator=gen, dtype=torch.float64) < 0.15).double()
    P = torch.randn(din, d, generator=gen, dtype=torch.float64) / math.sqrt(0.15 * din)
    return (z @ P).float().double()


BASE_GROUPS = (("gauss", 1.0), ("wiz", 3.0))
SPECIAL_GROUPS = ("const_rows", "scale_1e3", "scale_1e-3", "offset_1e2", "offset_1e3", "offset_1e4", "outlier", "scores_1e4",
                  "gate_special", "nan")
LARGE_OFFSET = ("offset_1e2", "offset_1e3", "offset_1e4", "outlier")   # §7: no torch-MPS baseline (deviation 46: + blocked MPS)


def specials_for_step1(cfg_index, k=4):
    """The step-1 / dev46 choice (kept to re-draw old cases, t15_rule recheck): 4 special groups per case index WITHIN one grid
    invocation, rotating; offset_1e4 always."""
    rest = [s for s in SPECIAL_GROUPS if s != "offset_1e4"]
    pick = ["offset_1e4"] + [rest[(cfg_index * (k - 1) + i) % len(rest)] for i in range(k - 1)]
    return pick


def specials_for(stable_index, k_other=2):
    """Special groups of one grid case (deviation 60, verify R5): every ILL_CONDITIONED group on every case, plus k_other of the
    other special groups rotating by a STABLE case index (case_index: the position in the full grid, independent of how the
    grid is split into processes)."""
    other = [s for s in SPECIAL_GROUPS if s not in ILL_CONDITIONED]
    return list(ILL_CONDITIONED) + [other[(stable_index * k_other + i) % len(other)] for i in range(k_other)]


def case_index(g, B, C, K, kv):
    """Stable index of a grid case: its position in cases() over the whole grid."""
    for i, (g2, B2, C2, K2, kv2) in enumerate(cases()):
        if g2["name"] == g["name"] and (B2, C2, K2, kv2) == (B, C, K, kv):
            return i
    raise KeyError((g["name"], B, C, K, kv))


def apply_special(group, x, p, shape, B, C, K, gen):
    """-> (x, p, info). x [N, d] float64 (float32 values), p params; info: dict(nan_sample=b or None, large_offset=bool)."""
    if group in RMS_EXTRA_GROUPS:       # step 2b (design_T.md T1.5 (b)): the RMS_GRID groups zero_rows / tiny_rows
        return apply_special_rms(group, x, p, shape, B, C, K, gen)
    x, p = x.clone(), {k: (v.clone() if v is not None else None) for k, v in p.items()}
    info = {"nan_sample": None, "large_offset": group in LARGE_OFFSET, "group": group}
    N, d = x.shape
    E, h = shape["H"] * shape["dh"], shape["h"]
    if group == "const_rows":
        idx = torch.arange(0, N, 3)
        x[idx] = torch.randn(len(idx), 1, generator=gen, dtype=torch.float64).float().double().expand(-1, d)
    elif group == "scale_1e3":
        x = (x * 1e3).float().double()
    elif group == "scale_1e-3":
        x = (x * 1e-3).float().double()
    elif group.startswith("offset_"):
        c = float(group.split("_")[1])
        x = (c + torch.randn(N, d, generator=gen, dtype=torch.float64)).float().double()
    elif group == "outlier":
        j = int(torch.randint(0, d, (1,), generator=gen))
        rows = torch.arange(0, N, 2)
        x[rows, j] = 1e4
    elif group == "scores_1e4":
        # scale the q and k rows (and biases) so the attention scores reach about +-1e4
        f = 100.0
        p["w_qkv"][:2 * E] = (p["w_qkv"][:2 * E] * f).float().double()
        if p["b_qkv"] is not None:
            p["b_qkv"][:2 * E] = (p["b_qkv"][:2 * E] * f).float().double()
    elif group == "gate_special":
        # fix round 5 (E1 a): rounded to float32 like every other input (1e-40 is not a float32 value; float32(1e-40) =
        # 9.99994610e-41, a float32 subnormal), so R and the baselines see the same values; -0.0 keeps its sign
        vals = [float(torch.tensor(v, dtype=torch.float32)) for v in (0.0, -0.0, 1e7, -1e7, 1e-40, -1e-40, 3e6, -3e6)]
        g = 1 if shape["ffn"] == "relu" else 2
        if p["b1"] is not None:
            cols = list(range(min(len(vals), g * h)))
            for i, j in enumerate(cols):
                p["w1"][j] = 0.0
                p["b1"][j] = vals[i]
            if g == 2:   # also the c column of the first pairs, so +-1e7 a meets a large c
                for i in range(min(len(vals), h)):
                    if h + i < g * h:
                        p["w1"][h + i] = 0.0
                        p["b1"][h + i] = vals[(i + 2) % len(vals)]
        else:
            x = x.clone()
            x[:, 0] = 1e7   # without ff1 bias: one huge input column (LN bounds it; still a gate-range stress)
    elif group == "nan":
        b = B // 2
        x[b * C, 0] = float("nan")
        info["nan_sample"] = b
    else:
        raise ValueError(group)
    return x, p, info


def sample_rows(b, B, C, K, kv_only=False):
    """Row indices of sample b in X (all rows), and in the query-row tensors (all rows, or the compact candidate rows)."""
    ctx = list(range(b * C, b * C + C))
    cand = list(range(B * C + b * K, B * C + b * K + K))
    xr = torch.tensor(ctx + cand, dtype=torch.long)
    if kv_only:
        qr = torch.tensor(list(range(b * K, b * K + K)), dtype=torch.long)
    else:
        qr = xr
    return xr, qr


# ------------------------------------------------------------------------------------------------ §7 errors and the rule
E2_ABS = 2.0 ** -22
EINF_ABS = 2.0 ** -20
FACTOR = 4.0
SMALL = 256


ERR_CHUNK = 1 << 18     # errors(): tensors above this many elements are measured in flat blocks (errors_acc; D4 memory, round 2;
                        # round 3, recheck m4: 2^20 -> 2^18)


def errors(T, Rf):
    """(e2, einf) of T against the float64 reference Rf (both moved to CPU float64). Non-finite T where Rf is finite -> inf.
    Above ERR_CHUNK elements the same quantities are accumulated over flat blocks (errors_acc / errors_final: identical checks,
    float64 sums in another order, ~1e-14 relative), so no full-size float64 temporaries are made."""
    return errors_nx(T, Rf)[:2]


def errors_nx(T, Rf):
    """errors() + nx: the number of positions where Rf is not finite and T has the same class there (NaN vs +-inf), i.e. the
    positions errors() leaves out of e2 / einf (fix round 4, D3: callers judging an implementation against its own local
    reference use nx to fail closed; see local_unjudged)."""
    if T.shape != Rf.shape:
        return float("inf"), float("inf"), 0
    if T.numel() > ERR_CHUNK:
        Tf, Rff = T.detach().to("cpu").reshape(-1), Rf.detach().to("cpu").reshape(-1)
        acc = {}
        for i in range(0, Tf.numel(), ERR_CHUNK):
            errors_acc(acc, Tf[i:i + ERR_CHUNK], Rff[i:i + ERR_CHUNK])
        return errors_final(acc) + (int(acc.get("nx", 0)),)
    T = T.detach().to("cpu", torch.float64)
    Rf = Rf.detach().to("cpu", torch.float64)
    if T.numel() == 0:
        return 0.0, 0.0, 0
    fin = torch.isfinite(Rf)
    if not torch.equal(torch.isfinite(T)[fin], torch.ones_like(fin[fin])):
        return float("inf"), float("inf"), 0
    nx = 0
    if not bool(fin.all()):
        # positions where R is not finite must have the same class (NaN vs +-inf) in T
        nf = ~fin
        same = (torch.isnan(T[nf]) == torch.isnan(Rf[nf])) & ((T[nf] == Rf[nf]) | torch.isnan(Rf[nf]))
        if not bool(same.all()):
            return float("inf"), float("inf"), 0
        nx = int(nf.sum())
        T, Rf = T[fin], Rf[fin]
        if T.numel() == 0:
            return 0.0, 0.0, nx
    diff = T - Rf
    nr = float(torch.linalg.vector_norm(Rf))
    e2 = float(torch.linalg.vector_norm(diff)) / (nr if nr > 0 else 1.0)
    rms = float(torch.sqrt((Rf * Rf).mean()))
    einf = float(diff.abs().max()) / (rms if rms > 0 else 1.0)
    return e2, einf, nx


def errors_acc(acc, T, Rf):
    """Chunked errors() (step 1b round 2, D4 memory): accumulate one row block of T against Rf into acc (a dict, start {}).
    errors_final(acc) gives errors() of the concatenated blocks up to float64 summation order (the same finite / class checks per
    block; any block that errors() would call inf makes the whole result inf). acc["nx"]: errors_nx's count (fix round 4)."""
    T = T.detach().to("cpu", torch.float64)
    Rf = Rf.detach().to("cpu", torch.float64)
    acc.setdefault("d2", 0.0), acc.setdefault("r2", 0.0), acc.setdefault("n", 0), acc.setdefault("dmax", 0.0)
    acc.setdefault("nx", 0)
    if acc.get("inf"):
        return acc
    if T.shape != Rf.shape:
        acc["inf"] = True
        return acc
    if T.numel() == 0:
        return acc
    fin = torch.isfinite(Rf)
    if not torch.equal(torch.isfinite(T)[fin], torch.ones_like(fin[fin])):
        acc["inf"] = True
        return acc
    if not bool(fin.all()):
        nf = ~fin
        same = (torch.isnan(T[nf]) == torch.isnan(Rf[nf])) & ((T[nf] == Rf[nf]) | torch.isnan(Rf[nf]))
        if not bool(same.all()):
            acc["inf"] = True
            return acc
        acc["nx"] += int(nf.sum())
        T, Rf = T[fin], Rf[fin]
        if T.numel() == 0:
            return acc
    diff = T - Rf
    acc["d2"] += float((diff * diff).sum())
    acc["r2"] += float((Rf * Rf).sum())
    acc["n"] += int(Rf.numel())
    acc["dmax"] = max(acc["dmax"], float(diff.abs().max()))
    return acc


def nonfinite_pos(T, Rf, off=0):
    """Fix round 5 (E4): (flat positions where Rf is not finite, flat positions where T is not finite), int64, + off."""
    T, Rf = T.detach().to("cpu"), Rf.detach().to("cpu")
    return (torch.nonzero(~torch.isfinite(Rf).reshape(-1)).reshape(-1) + off,
            torch.nonzero(~torch.isfinite(T).reshape(-1)).reshape(-1) + off)


def errors_nxp(T, Rf):
    """errors_nx + positions (fix round 5, E4): (e2, einf, nx, (R non-finite positions, T non-finite positions))."""
    e2, einf, nx = errors_nx(T, Rf)
    return e2, einf, nx, (nonfinite_pos(T, Rf) if T.shape == Rf.shape else None)


def errors_acc_pos(acc, T, Rf):
    """errors_acc + the E4 positions (flat, offset by the elements of the earlier blocks: every implementation is chunked the
    same way, so the positions agree between implementations); errors_pos(acc) returns them."""
    off = acc.get("off", 0)
    if T.shape == Rf.shape:
        a, b = nonfinite_pos(T, Rf, off)
        acc.setdefault("rnf", []).append(a)
        acc.setdefault("tnf", []).append(b)
    else:
        acc["pos_bad"] = True
    acc["off"] = off + Rf.numel()
    return errors_acc(acc, T, Rf)


def errors_pos(acc):
    if acc.get("pos_bad"):
        return None
    cat = lambda v: torch.cat(v) if v else torch.zeros(0, dtype=torch.long)  # noqa: E731
    return cat(acc.get("rnf", [])), cat(acc.get("tnf", []))


def errors_final(acc):
    if acc.get("inf"):
        return float("inf"), float("inf")
    if not acc.get("n"):
        return 0.0, 0.0
    nr = math.sqrt(acc["r2"])
    rms = math.sqrt(acc["r2"] / acc["n"])
    return math.sqrt(acc["d2"]) / (nr if nr > 0 else 1.0), acc["dmax"] / (rms if rms > 0 else 1.0)


# ---------------------------------------------------------------- step 2 fix round 4 (main session 2026-11-09 ~03:30)
# D2 (recheck 3 F1 / T1): torch's MPS LayerNorm is wrong when a row's variance is tiny or zero (~17 % e∞ on x~ at std 1e-3,
# recheck3/teeth/out/mps_ln_scale.txt), the same reason as §7's large-offset exclusion: torch_mps does not count as a baseline
# (forward T15 and backward T16) in MPS_LN_UNFIT. Plus a fail-closed "baseline unfit" guard in EVERY group: for each counting
# baseline b of a judged tensor, ratio_b = e∞(b) / (max e∞ of the counting CPU baselines (torch_cpu / blocked_cpu / blocked_seq,
# as present) + EINF_ABS); ratio_b > UNFIT_K (or not a number) fails the record with reason
# "baseline_unfit:<baseline>:<tensor>:<ratio>" (never a silent exclusion). UNFIT_K from the survey (deviation 92).
# [The CPU-denominator guard and UNFIT_K = 1000 are SUPERSEDED by fix round 5's widening guard (E2, widen_guard below); the
# torch_mps exclusion MPS_LN_UNFIT stays.]
# D3 (recheck 3 T2): the rule fails closed: a tensor whose bound (bound2 or boundinf) is not finite, or whose reference is not
# finite at an element where every counting baseline is finite, FAILS as "unjudged:<reason>".
# D5 (recheck 3 F8): with per-baseline references (73 e-v2, Rb / Rbs given and different from the candidate's R_c), the
# candidate's errors are normalised by R_orig's scale too: |T_c - R_c| <= FACTOR max_b |T_b - R_b| + floors x scale(R_orig).
MPS_LN_UNFIT = ("scale_1e-3", "const_rows")
CPU_BASELINES = ("torch_cpu", "blocked_cpu", "blocked_seq")

# ---------------------------------------------------------------- step 2 fix round 5 (main session 2026-11-09 ~07:00)
# E2 (replaces D2's CPU-denominator guard and its K = 1000; recheck 4 R4-1 / T4-6 / R4-2 / R4-7): the WIDENING guard. For every
# judged entry (e2e, pooled, stage-local) and each X in {each counting baseline} U {family "blocked_*" = blocked_cpu +
# blocked_seq + blocked_mps, family "*_mps" = torch_mps + blocked_mps} with at least one counting member:
#   widen_X = bound(all counting baselines) / bound(the counting baselines outside X), both exactly as the rule computes its
#   bound (FACTOR x max + the absolute floor; e∞, and e2 too where the entry judges e2: the larger of the two ratios).
# widen_X > WIDEN_K or not a number -> the entry FAILS with "baseline_widens:<X>:<entry>:<widen>". No counting baseline outside
# X: widen_X undefined -> the entry is single-source for X (coverage field "single_source", not a failure). A baseline without
# a name fails closed ("unjudged:<t>:unnamed_baseline"); an entry with no counting baseline at all fails closed
# ("unjudged:<t>:no_baseline"). K = 30 = 3 x the largest widening (10.14) recheck 4's fresh survey found in the base groups
# (recheck4/teeth/out/analysis.txt "setter gap exact": 6782 T16 + 1854 T15 fresh records).
WIDEN_K = 30.0
WIDEN_K_ENV = "NNX_WIDEN_K"      # survey runs only (fix5/scripts): e.g. "inf" records every widening without failing
WIDEN_SURVEY_ENV = "NNX_WIDEN_SURVEY"   # survey runs only: "1" -> widen_scan also keeps every entry's {X: widen} ("all")
FAMILIES = {"blocked_*": ("blocked_cpu", "blocked_seq", "blocked_mps"), "*_mps": ("torch_mps", "blocked_mps")}
# Fix round 5 part D, decision M4 (main session 2026-11-09 ~20:35; deviation item of part D): torch_cpu and torch_mps are the
# independent third-party formulation. In the ILL_CONDITIONED groups only (the caller passes the entry's input group), when
# torch_cpu alone or torch_mps alone widens an entry's bound by more than K (K < widen < inf), that baseline is DROPPED for the
# entry (not trusted there) and the entry is judged against the bound of the remaining counting baselines (e2 and e∞ bounds both
# recomputed without it), instead of failing: the larger of the two is dropped first, the guard is recomputed on the remaining
# set, and the other one is dropped only if it then also widens by > K. The unchanged guard then runs on the remaining baselines
# and families (with torch_mps dropped, the *_mps family reduces to blocked_mps). Recorded per entry: "dropped" [[X, entry,
# widen], ...] and "bound_before_drop" [bound2, boundinf] of the full set. Still fail-closed: a NaN or infinite widening is never
# dropped (it fails); a widening > K by any other baseline (blocked_cpu, blocked_seq, blocked_mps, morder_cpu) or family
# (blocked_*, *_mps with torch_mps kept) fails; nothing is ever dropped in a base group (group None or not ill-conditioned: the
# E2 guard unchanged); no counting baseline left after the drops -> "unjudged:<t>:no_baseline_after_drop". A drop can only
# tighten a bound (the remaining set is a subset), never loosen it.
TORCH_DROPPABLE = ("torch_cpu", "torch_mps")


def widen_k():
    v = os.environ.get(WIDEN_K_ENV)
    return float(v) if v else WIDEN_K


# ---------------------------------------------------------------- step 2 fix round 6 part A6 (main-decisions.md M6-52)
# Environment overrides (CheckA CK-2): the judging (J) and numerics (N) names are defaults.JUDGING_ENV_J / JUDGING_ENV_N; every
# suite output records the SET ones in its header (judging_env), verdict mode calls such an output INVALID (judging_env_invalid;
# step2/tests/summarize.py carries a standalone copy of the same check, unit-checked equal), the fx6 runners refuse to start.
def judging_env(environ=None):
    """M6-52 (b): the header fields of this process: {"judging_env": {name: value} of every SET (present in the environment, any
    value) J / N name, "judging_env_checked": [the J + N names]}. Taken at main() start by t15_metal_fwd, t16_metal_bwd,
    t15_rule, t16_attn_bwd_unit and fix6/scripts/d6_check.py."""
    DF = load_reference()._DF
    env = os.environ if environ is None else environ
    names = list(DF.JUDGING_ENV_J) + list(DF.JUDGING_ENV_N)
    return {"judging_env": {n: env[n] for n in names if n in env}, "judging_env_checked": names}


def judging_env_invalid(doc, where):
    """M6-52 (c), verdict mode: the INVALID reasons of ONE output (or header) dict -- no "judging_env" field, a
    "judging_env_checked" that lacks a current J / N name, or any entry of judging_env (each named with its value and class)."""
    DF = load_reference()._DF
    cls = dict([(n, "J") for n in DF.JUDGING_ENV_J] + [(n, "N") for n in DF.JUDGING_ENV_N])
    if not isinstance(doc, dict) or not isinstance(doc.get("judging_env"), dict):
        return [f"INVALID:{where}:no judging_env field"]
    out = []
    chk = doc.get("judging_env_checked")
    miss = [n for n in cls if not isinstance(chk, list) or n not in chk]
    if miss:
        out.append(f"INVALID:{where}:judging_env_checked lacks {miss}")
    for n, v in sorted(doc["judging_env"].items()):
        out.append(f"INVALID:{where}:{n}={v!r} ({cls.get(n, '?')})")
    return out


def _named(baselines):
    """baselines: tensors (unnamed: fail closed in the rule), (impl, tensor) or (impl, tensor, raw tensor) -> [(impl or None,
    tensor, raw)], None tensors dropped. raw (fix round 5, E1): the baseline's own float32 result when `tensor` is its
    branch-corrected b' (73 e-v2 '_kfix'); measured against R_ftz (raw = tensor otherwise)."""
    out = []
    for b in baselines:
        if isinstance(b, tuple):
            if b[1] is not None:
                out.append((b[0], b[1], b[2] if len(b) > 2 and b[2] is not None else b[1]))
        elif b is not None:
            out.append((None, b, b))
    return out


def _fmax(vals):
    """max of floats with NaN -> inf (a not-a-number error never lowers a bound)."""
    m = 0.0
    for v in vals:
        v = float(v)
        if v != v:
            return float("inf")
        m = max(m, v)
    return m


def _combine_w(w, w2):
    """The larger of the e∞ ratio w and the e2 ratio w2 (E2 / F5 / F14: "the larger of the two ratios"), NOT-A-NUMBER-DOMINANT:
    a NaN in either stays NaN (fix round 6 part A6, main-decisions.md M6-53: before, a NaN e∞ ratio -- a non-finite e∞ with a
    finite e2 -- was replaced by a finite e2 ratio, so the widening could pass). With e∞ and e2 both finite, or both non-finite
    (errors_nx / errors_final return them non-finite together), the result equals the old line
    "w = w2 if (w2 != w2 or not (w2 <= w)) else w" bit for bit."""
    return w2 if (w == w and (w2 != w2 or not (w2 <= w))) else w


def _finite_err(v):
    return v is not None and math.isfinite(float(v))


def _widen_scan_set(errs, e2_judged):
    """E2: {X: widen_X} and the single-source Xs over ONE set of counting baselines errs [(impl, e2, einf)]."""
    widen, single = {}, []
    impls = [i for i, _, _ in errs]
    Xs = [(i, (i,)) for i in dict.fromkeys(impls)]
    Xs += [(f, mem) for f, mem in FAMILIES.items() if any(i in mem for i in impls)]
    binf_all = FACTOR * _fmax(e for _, _, e in errs) + EINF_ABS
    b2_all = FACTOR * _fmax(e for _, e, _ in errs) + E2_ABS
    for X, mem in Xs:
        out = [(e2, ei) for i, e2, ei in errs if i not in mem]
        if not out:
            single.append(X)
            continue
        binf_o = FACTOR * _fmax(ei for _, ei in out) + EINF_ABS
        w = binf_all / binf_o if binf_o == binf_o else float("nan")
        if e2_judged:
            b2_o = FACTOR * _fmax(e2 for e2, _ in out) + E2_ABS
            w2 = b2_all / b2_o
            w = _combine_w(w, w2)
        widen[X] = w
    return widen, single


def _shadows_widen(kept, present, e2_judged):
    """F5: bound(counting kept set) / bound(shadows), both as the rule computes a bound (FACTOR x max + the absolute floor; e∞, and
    e2 too where the entry judges e2: the larger of the two ratios), as _widen_scan_set computes widen_X. present: the PRESENT
    shadows [(impl, e2, einf)]; bound(shadows) = FACTOR x max over them (fix round 6 A5b-2, M6-36 (b) / M6-43; one shadow = F5's
    original). Fail-closed: a shadow bound that is not finite (any present shadow's error NaN / inf: it cannot vouch for
    anything) gives NaN (-> fails), never 0. Fix round 6 part A6 (M6-53, M6-43 as written): a present shadow with a non-finite
    e∞, or a non-finite e2 where e2 is judged, makes the widening NaN BEFORE any ratio is combined (before, a NaN e∞ ratio was
    replaced by a finite e2 ratio)."""
    if any(not _finite_err(ei) or (e2_judged and not _finite_err(e2)) for _, e2, ei in present):
        return float("nan")
    binf_all = FACTOR * _fmax(e for _, _, e in kept) + EINF_ABS
    binf_s = FACTOR * _fmax(ei for _, _, ei in present) + EINF_ABS
    w = binf_all / binf_s if math.isfinite(binf_s) else float("nan")
    if e2_judged:
        b2_all = FACTOR * _fmax(e2 for _, e2, _ in kept) + E2_ABS
        b2_s = FACTOR * _fmax(e2 for _, e2, _ in present) + E2_ABS
        w2 = b2_all / b2_s if math.isfinite(b2_s) else float("nan")
        w = _combine_w(w, w2)
    return w


def _shadow_widen(kept, s_e2, s_einf, e2_judged):
    """F5: bound(counting kept set) / bound(ONE shadow) (= _shadows_widen with that shadow alone)."""
    return _shadows_widen(kept, [(None, s_e2, s_einf)], e2_judged)


def shadow_check(kept, single, shadows, tensor, e2_judged, K, mode=None):
    """F5 (fix round 6): the guard-only shadow comparators of ONE judged entry. kept: the counting baselines [(impl, e2, einf)]
    the rule's bound uses (after any M4 drop); single: the X for which that set is single-source; shadows: None (the entry has no
    shadow class) or [(shadow impl, e2, einf)] with e2 = einf = None for a shadow whose tensor is missing. -> (reasons, field):
    field None without shadows, else {"widen": {shadow: bound(kept) / bound(that shadow)} (each present shadow alone,
    information), "widen_all": bound(kept) / bound(all present shadows) (the judged ratio; None when none is present), "errs":
    {shadow: [e2, einf]} (present), "judged": [X, ...] (the single-source X judged against the shadows), "missing": [[X, shadow],
    ...], "lnstat_missing": [shadow, ...] (SHADOW_LISTED_MISSING shadows missing: listed, counted, not a fail), "would_fail":
    [[X, shadows, w], ...] (report mode only), "mode"}. For every single-source X: widen_all > K or not a number ->
    "baseline_widens_vs_shadow:<X>:<entry>:<w>"; a missing fail-closed shadow (F5's (a)-(c), (e)) -> "unjudged:<entry>:
    shadow_missing:<X>:<shadow>"; class (d) (torch_*_lnstat, M6-36 (d) / M6-43): a missing one is listed only, but when NONE of
    the entry's torch-statistics shadows is present -> "unjudged:<entry>:shadow_missing:<X>:<their names joined by '+'>". mode
    "report" (SHADOW_MODE_ENV, the B2 survey; F6 report-only entries, M6-36 (e)): the same fields, no reason. A shadow never
    enters the bound."""
    if shadows is None:
        return [], None
    mode = shadow_mode() if mode is None else mode
    if mode not in SHADOW_MODES:
        raise ValueError(f"shadow mode {mode!r}: one of {SHADOW_MODES}")
    sh = list(shadows) if shadows else [("none", None, None)]
    present = [(s, e2s, eis) for s, e2s, eis in sh if eis is not None]
    field = {"widen": {}, "widen_all": None, "errs": {}, "judged": [], "missing": [], "lnstat_missing": [], "would_fail": [],
             "mode": mode}
    for s, e2s, eis in present:
        field["widen"][s] = _shadows_widen(kept, [(s, e2s, eis)], e2_judged)
        field["errs"][s] = [e2s, eis]
    if present:
        field["widen_all"] = _shadows_widen(kept, present, e2_judged)
    hard_missing = [s for s, _, eis in sh if eis is None and s not in SHADOW_LISTED_MISSING]
    lnstat = [s for s, _, _ in sh if s in SHADOW_LISTED_MISSING]
    field["lnstat_missing"] = [s for s, _, eis in sh if eis is None and s in SHADOW_LISTED_MISSING]
    lnstat_none = bool(lnstat) and len(field["lnstat_missing"]) == len(lnstat)
    names = "+".join(s for s, _, _ in present)
    reasons = []
    for X in single:
        field["judged"].append(X)
        miss = hard_missing + (["+".join(lnstat)] if lnstat_none else [])
        for s in miss:
            field["missing"].append([X, s])
            if mode == "fail":
                reasons.append(f"unjudged:{tensor}:shadow_missing:{X}:{s}")
        if not present:
            continue
        w = field["widen_all"]
        if not (w <= K):
            if mode == "fail":
                reasons.append(f"baseline_widens_vs_shadow:{X}:{tensor}:{w:.4g}")
            else:
                field["would_fail"].append([X, names, w])
    return reasons, field


# ---------------------------------------------------------------- F14 (step 2 fix round 6 part A5b-3; main-decisions.md M6-41 as
# amended by M6-47; knobs defaults.F14_*): the PAIRED reference of the widening guard on the stage-local attention entries (o, lse)
# of the ill-conditioned groups, T15, rules d1 / d1l. Cause (A5a-3 / A5b-0 C1 / A5b-0b K1; M6-35, M6-47 (e)): on these entries a
# chain's local error is dominated by luck per (qkv, algorithm) pair (the float32 rounding of the scaled scores at |s| ~ 1e3-1e4
# in near-tie rows), so the leave-one-out reference of the guard -- often a single implementation -- is lucky on ~0.5 % of draws
# and a blocked family of ordinary error is flagged (selection; symmetric tails). The paired item P_m = torch's attention (the
# torch_cpu baseline's code path) on member m's OWN float32 qkv, judged against m's own local reference, is a second, mostly
# independent reference: a fire now needs the rest AND every P_m to be lucky together, while a genuinely loose attention algorithm
# of X still stands out against P_m on the same inputs.
# Rule (on widen_guard's FINAL scan only, after M4's drop loop, on the kept set; f14_guard applies it to widen_guard's result, so
# widen_guard's signature stays A5b-2's for the in-process wrappers of the evidence / unit scripts): for every X of the final widen with X not in
# TORCH_DROPPABLE and w_X > WIDEN_K (the constant 30, never the environment K: the B2 survey runs with K = inf and records w_paired
# too), REF = the kept counting baselines outside X + every P_m (m in X and kept; every kind of the F14_PAIRED list);
# w_paired = bound(kept) / bound(REF), bounds as the rule computes them (FACTOR x max + floors; e∞, and e2 where the entry judges
# e2: the larger ratio, as _widen_scan_set). The reason (if any) is "baseline_widens:<X>:<entry>:<w_paired>" iff not (w_paired <=
# K), K = the guard's (environment) K. A non-finite error of any present P_m makes w_paired NaN (fails). A P_m that cannot be
# computed (the member has no qkv) is listed as missing and left out of REF (REF only shrinks: never a pass). widen[X] keeps the
# pre-F14 w; the entry's field "paired" records every computed X: {"w", "w_paired", "triggered", "members", "P": {m: {kind: {e2,
# einf, D}}}, "missing"}, and "guard_ref_paired" lists "guard_ref_paired:<X>:<entry>:<w>:<w_paired>" for every triggered X with
# w_paired <= WIDEN_K ("F14-resolved"; a field, never a reason). P_m never enters a bound or a ratio test; bound2 / boundinf are
# never changed. Lazy (F14_LAZY): P_m is computed only for triggered X (off: for every non-torch X, recorded; same verdicts).
F14_PAIRED_ENV = "NNX_F14_PAIRED"     # override of defaults.F14_PAIRED: comma list of F14_KINDS, or "fallback" (= F14_FALLBACK)
F14_LAZY_ENV = "NNX_F14_LAZY"         # override of defaults.F14_LAZY: "0" / "1"
F14_RESOLVED = "guard_ref_paired"


def f14_cfg():
    """The F14 knobs (defaults.F14_*, env overrides F14_PAIRED_ENV / F14_LAZY_ENV): dict(suites, groups, entries, kinds, lazy)."""
    DF = load_reference()._DF
    v = os.environ.get(F14_PAIRED_ENV)
    kinds = tuple(DF.F14_PAIRED) if not v else (tuple(DF.F14_FALLBACK) if v == "fallback" else tuple(x for x in v.split(",") if x))
    if not kinds or any(k not in DF.F14_KINDS for k in kinds) or len(set(kinds)) != len(kinds):
        raise ValueError(f"F14 paired kinds {kinds!r}: distinct names from {DF.F14_KINDS}")
    lz = os.environ.get(F14_LAZY_ENV)
    if lz not in (None, "", "0", "1"):
        raise ValueError(f"{F14_LAZY_ENV}={lz!r}: '0' or '1'")
    return {"suites": tuple(DF.F14_SUITES), "groups": tuple(DF.F14_GROUPS), "entries": tuple(DF.F14_ENTRIES), "kinds": kinds,
            "lazy": bool(DF.F14_LAZY) if lz in (None, "") else lz == "1"}


def f14_scope(suite, group, tensor, version="d1", kind="local"):
    """Is entry (suite, input group, tensor, rule version, kind) in F14's scope? Stage-local entries only (kind "local")."""
    c = f14_cfg()
    return (kind == "local" and version in D1_VERSIONS and suite in c["suites"] and group in c["groups"]
            and tensor in c["entries"])


def _f14_widen(kept, ref, P, e2_judged):
    """w_paired = bound(kept) / bound(ref) as _widen_scan_set computes widen_X (e∞, and e2 when judged: the larger); NaN when any
    present paired item's error (e∞; e2 too when judged) is not finite (M6-41 / M6-12 extended)."""
    if any(not math.isfinite(ei) or (e2_judged and not math.isfinite(e2)) for e2, ei in P):
        return float("nan")
    binf_all = FACTOR * _fmax(ei for _, _, ei in kept) + EINF_ABS
    binf_r = FACTOR * _fmax(ei for _, ei in ref) + EINF_ABS
    w = binf_all / binf_r if binf_r == binf_r else float("nan")
    if e2_judged:
        b2_all = FACTOR * _fmax(e2 for _, e2, _ in kept) + E2_ABS
        b2_r = FACTOR * _fmax(e2 for e2, _ in ref) + E2_ABS
        w2 = b2_all / b2_r
        w = _combine_w(w, w2)              # A6 (M6-53): a NaN e∞ ratio (a non-finite REF baseline e∞) is never masked
    return w


def f14_scan(kept, widen, tensor, e2_judged, group, paired):
    """F14 on the FINAL scan of one entry. kept: the kept counting baselines [(impl, e2, einf)]; widen: their final {X: w}; paired:
    callable m -> None (missing) or [(kind, e2, einf, info dict or None)] (the paired items of member m, measured as the rule
    measures m). -> ({X: w_paired} of the TRIGGERED X (these decide the reason), field). Never for X in TORCH_DROPPABLE."""
    c = f14_cfg()
    if group not in c["groups"] or tensor not in c["entries"]:
        raise ValueError(f"F14 paired items passed out of scope: group {group!r}, entry {tensor!r}")
    impls = list(dict.fromkeys(i for i, _, _ in kept))
    field = {"trigger_k": WIDEN_K, "kinds": list(c["kinds"]), "lazy": c["lazy"], "X": {}, F14_RESOLVED: []}
    cache, out = {}, {}
    for X, w in widen.items():
        if X in TORCH_DROPPABLE:
            continue
        trig = w > WIDEN_K                               # NaN: not triggered (the pre-F14 reason stands)
        if not trig and c["lazy"]:
            continue
        mem = FAMILIES.get(X, (X,))
        members = [i for i in impls if i in mem]
        rest = [(e2, ei) for i, e2, ei in kept if i not in mem]
        P, info, missing = [], {}, []
        for m in members:
            if m not in cache:
                cache[m] = paired(m)
            if cache[m] is None:
                missing.append(m)
                continue
            for kind, e2, ei, inf_ in cache[m]:
                P.append((float(e2), float(ei)))
                info.setdefault(m, {})[kind] = dict({"e2": float(e2), "einf": float(ei)}, **(inf_ or {}))
        wp = _f14_widen(kept, rest + P, P, e2_judged)
        field["X"][X] = {"w": w, "w_paired": wp, "triggered": bool(trig), "members": members, "P": info, "missing": missing}
        if trig:
            out[X] = wp
            if wp <= WIDEN_K:
                field[F14_RESOLVED].append(f"{F14_RESOLVED}:{X}:{tensor}:{w:.4g}:{wp:.4g}")
    return out, (field if field["X"] else None)


def f14_class(w, w_paired, k=WIDEN_K):
    """M6-47 (a): the survey / summarize class of an F14-scope widening: None (w <= k), "F14-resolved" (w > k, w_paired <= k),
    "blocked" (w > k and w_paired > k or NaN)."""
    if not (w > k):
        return None
    return "F14-resolved" if w_paired is not None and w_paired <= k else "blocked"


def _f14_score_calls(q32, B, C, K, H, dh, E, kv, kind, dtype=torch.float32):
    """The scaled attention scores of one paired kind on float32 qkv q32, per call: [("ctx", s [B, H, C, C])] unless kv_only, then
    [("cand", s [B, H, K, C + 1])] (context keys, then the own key) when K > 0. dtype float64: the exact scores of the same values
    (the D reference). "torch" = reference._attention impl "torch"'s score ops ((q @ k^T) * scale; own key (q * k).sum * scale);
    "v2" = (q * scale) @ k^T; "v3" = float32 products summed in reversed head-dim order, then * scale."""
    R = load_reference()
    x = q32.detach().to("cpu", dtype)
    q, k, v = x.split(E, dim=-1)
    BC = B * C
    sc = 1.0 / math.sqrt(dh) if dtype == torch.float64 else torch.tensor(1.0 / math.sqrt(dh), dtype=torch.float32).item()
    kind = "torch" if dtype == torch.float64 else kind
    qc, kc = R._heads(q[:BC], B, C, H, dh), R._heads(k[:BC], B, C, H, dh)
    qk, kk = R._heads(q[BC:], B, K, H, dh), R._heads(k[BC:], B, K, H, dh)

    def mat(a, b_):                      # [.., n, dh] x [.., m, dh] -> [.., n, m]
        if kind == "torch":
            return (a @ b_.transpose(-1, -2)) * sc
        if kind == "v2":
            return (a * sc) @ b_.transpose(-1, -2)
        acc = a[..., :, None, dh - 1] * b_[..., None, :, dh - 1]
        for d_ in range(dh - 2, -1, -1):
            acc = acc + a[..., :, None, d_] * b_[..., None, :, d_]
        return acc * sc

    def own(a, b_):                      # [.., n, dh] x [.., n, dh] -> [.., n, 1]
        if kind == "torch":
            return (a * b_).sum(-1, keepdim=True) * sc
        if kind == "v2":
            return ((a * sc) * b_).sum(-1, keepdim=True)
        acc = a[..., dh - 1] * b_[..., dh - 1]
        for d_ in range(dh - 2, -1, -1):
            acc = acc + a[..., d_] * b_[..., d_]
        return (acc * sc)[..., None]
    out = []
    if not kv:
        out.append(("ctx", mat(qc, kc)))
    if K > 0:
        out.append(("cand", torch.cat([mat(qk, kc), own(qk, kk)], dim=-1)))
    return out


def f14_attention(qkv, B, C, K, H, dh, E, kv, kind):
    """F14's paired item P on float32 qkv (CPU): -> (o float32 [rows, E], lse float32 [rows, H]). "torch": o = reference._attention
    impl "torch" (the torch_cpu baseline's attention code path, bit for bit), lse = impl "exact" on the same float32 qkv (= F5 (b)'s
    torch lse shadow computation); "v2" / "v3": their scores (_f14_score_calls), then torch's float32 softmax and P.V and own-key
    handling as impl "torch"; lse = float32 logsumexp of their scaled scores."""
    R = load_reference()
    q32 = qkv.detach().to("cpu", torch.float32)
    if kind == "torch":
        o, _, _ = R._attention(q32, B, C, K, H, dh, E, "torch", kv, False, None, False)
        _, lse, _ = R._attention(q32, B, C, K, H, dh, E, "exact", kv, False, None, False)
        return o, lse
    if kind not in ("v2", "v3"):
        raise ValueError(f"F14 kind {kind!r}")
    _, _, v = q32.split(E, dim=-1)
    BC = B * C
    vc, vk = R._heads(v[:BC], B, C, H, dh), R._heads(v[BC:], B, K, H, dh)
    outs, lses = [], []
    for call, s in _f14_score_calls(q32, B, C, K, H, dh, E, kv, kind):
        p = torch.softmax(s, dim=-1)
        lse = torch.logsumexp(s, dim=-1)
        if call == "ctx":
            outs.append(R._unheads(p @ vc))
            lses.append(lse.permute(0, 2, 1).reshape(BC, H))
        else:
            outs.append(R._unheads(p[..., :C] @ vc + p[..., C:] * vk))
            lses.append(lse.permute(0, 2, 1).reshape(B * K, H))
    return torch.cat(outs, dim=0), torch.cat(lses, dim=0)


def f14_D(qkv, B, C, K, H, dh, E, kv, kind, row, head):
    """A5a-3's D (information, M6-47 (e)) of paired kind `kind` on float32 qkv at o / lse row `row` (rows as reference._attention
    orders them: context rows b * C + i unless kv_only, then candidate rows) and head `head`: the float32 scaled scores of that
    query vs the float64 scores of the same qkv; top-2 keys by the float64 score; ulp = 2^(floor(log2 max|s32|) - 23); D = (d1 - d2)
    / ulp (d = s32 - s64 at those keys); soft = gap / ulp > 16 and exp(-gap) >= 2^-24 (A6, M6-54: defaults.F14_D_SOFT_GAP_ULP /
    F14_D_SOFT_MIN_P). -> dict or None (fewer than 2 keys)."""
    DF = load_reference()._DF
    calls = dict(_f14_score_calls(qkv, B, C, K, H, dh, E, kv, kind))
    exact = dict(_f14_score_calls(qkv, B, C, K, H, dh, E, kv, kind, dtype=torch.float64))
    r = int(row)
    if not kv and r < B * C:
        call, b, i = "ctx", r // C, r % C
    else:
        r2 = r - (0 if kv else B * C)
        call, b, i = "cand", r2 // K, r2 % K
    s32, s64 = calls[call][b, head, i].to(torch.float64), exact[call][b, head, i]
    if s64.numel() < 2:
        return None
    srt, idx = torch.sort(s64, descending=True)
    gap = float(srt[0] - srt[1])
    m = float(s32.abs().max())
    ulp = 2.0 ** (math.floor(math.log2(m)) - 23) if m > 0 else 2.0 ** -149
    ds = s32 - s64
    D = float(ds[idx[0]] - ds[idx[1]]) / ulp
    return {"row": r, "head": int(head), "call": call, "D_ulp": D, "gap_ulp": gap / ulp,
            "soft": bool(gap / ulp > DF.F14_D_SOFT_GAP_ULP and math.exp(-gap) >= DF.F14_D_SOFT_MIN_P)}


def widen_guard(errs, tensor, e2_judged, group=None, shadows=None):
    """errs [(impl, e2, einf)] of the counting baselines of ONE judged entry (as the rule measured them) -> dict(reasons,
    widen {X: widen_X}, widen_max [w, X], single_source [X], keep [indices into errs still counting], dropped [[X, entry,
    widen]], shadow). See the E2 comment above; group (fix round 5 part D, M4): the entry's input group -- in ILL_CONDITIONED groups a
    torch baseline that alone widens by > K is dropped (keep / dropped), see the M4 comment above. shadows (fix round 6, F5):
    None, or the entry's guard-only shadows [(impl, e2, einf)] (e2 = einf = None: missing) -> shadow_check on the kept set.
    The signature is unchanged since A5b-2 (in-process wrappers of the evidence / unit scripts keep working); F14's paired
    reference (fix round 6 A5b-3) acts on this function's FINAL scan through f14_guard (judge_local)."""
    reasons = []
    none = dict(widen={}, widen_max=[None, None], single_source=[], keep=list(range(len(errs))), dropped=[], shadow=None)
    if any(i is None for i, _, _ in errs):
        reasons.append(f"unjudged:{tensor}:unnamed_baseline")
        return dict(none, reasons=reasons)
    if not errs:
        reasons.append(f"unjudged:{tensor}:no_baseline")
        return dict(none, reasons=reasons)
    K = widen_k()
    keep, dropped = list(range(len(errs))), []
    if group is not None and group in ILL_CONDITIONED:
        while True:
            cur = [errs[k] for k in keep]
            widen, _ = _widen_scan_set(cur, e2_judged)
            cand = [(widen[t], t) for t in TORCH_DROPPABLE if t in widen and K < widen[t] < float("inf")]
            if not cand:
                break
            w, t = max(cand)
            dropped.append([t, tensor, w])
            keep = [k for k in keep if errs[k][0] != t]
            if not keep:
                break
    if not keep:
        reasons.append(f"unjudged:{tensor}:no_baseline_after_drop")
        return dict(none, reasons=reasons, keep=[], dropped=dropped)
    widen, single = _widen_scan_set([errs[k] for k in keep], e2_judged)
    for X, w in widen.items():
        if not (w <= K):
            reasons.append(f"baseline_widens:{X}:{tensor}:{w:.4g}")
    wm = [None, None]
    for X, w in widen.items():
        if wm[0] is None or not (w <= wm[0]):
            wm = [w, X]
    sreasons, sfield = shadow_check([errs[k] for k in keep], single, shadows, tensor, e2_judged, K)   # F5 (fix round 6)
    reasons += sreasons
    return dict(reasons=reasons, widen=widen, widen_max=wm, single_source=single, keep=keep, dropped=dropped, shadow=sfield)


def f14_guard(wg, errs, tensor, e2_judged, group=None, paired=None):
    """F14 (fix round 6 A5b-3) on widen_guard's FINAL scan: wg = widen_guard(errs, tensor, e2_judged, group, ...) of ONE F14-scope
    entry (its widen / keep are the final scan's, after M4's drop loop); paired = f14_scan's callable or None (-> wg unchanged).
    The final scan's baseline_widens reasons (widen_guard emits them first, one per X with not (w <= K), in widen order, before the
    shadow reasons; checked) are re-derived with every triggered X judged by its w_paired; everything else of wg is unchanged.
    Result: wg, or a copy with these reasons and key "paired" (f14_scan's field) when anything was computed."""
    if paired is None or not wg.get("widen"):
        return wg
    K = widen_k()
    wpd, pfield = f14_scan([errs[k] for k in wg["keep"]], wg["widen"], tensor, e2_judged, group, paired)
    if pfield is None:
        return wg
    old = [f"baseline_widens:{X}:{tensor}:{w:.4g}" for X, w in wg["widen"].items() if not (w <= K)]
    if wg["reasons"][:len(old)] != old:
        raise AssertionError(f"f14_guard: widen_guard's final-scan reasons not where expected: {wg['reasons'][:len(old)]} / {old}")
    new = [f"baseline_widens:{X}:{tensor}:{wpd.get(X, w):.4g}" for X, w in wg["widen"].items() if not (wpd.get(X, w) <= K)]
    return dict(wg, reasons=new + wg["reasons"][len(old):], paired=pfield)


def guard_entry(errs, tensor, e2_judged, group=None, shadows=None, sh_mode=None):
    """widen_guard for rule() / rule_pooled() (fix round 6 part A5b-2, M6-36 (e)): sh_mode None -> widen_guard unchanged (the
    shadows judged in shadow_mode(), the environment's mode); sh_mode "report" (an F6 report-only entry) -> the guard without
    shadows, then the shadow field from shadow_check in mode "report" on the same kept set (ratio reported, would_fail stored, never
    a reason). widen_guard's signature is unchanged (in-process wrappers of the evidence scripts keep working)."""
    if sh_mode is None or shadows is None:
        return widen_guard(errs, tensor, e2_judged, group, shadows=shadows)
    wg = widen_guard(errs, tensor, e2_judged, group, shadows=None)
    if errs and not any(i is None for i, _, _ in errs) and wg["keep"]:
        _, wg["shadow"] = shadow_check([errs[k] for k in wg["keep"]], wg["single_source"], shadows, tensor, e2_judged, widen_k(),
                                       mode=sh_mode)
    return wg


# E1 (FTZ-aware reference; spec §7 allows flushing float32 subnormals): when any float32 input or parameter value of a run is
# subnormal (0 < |v| < 2^-126), R_ftz = the float64 reference on the same inputs with every such value replaced by a zero of the
# same sign (once per run, like the kink reference; in this suite only gate_special's b1 has such values). Each implementation
# (the candidate and every counting baseline) is measured, per judged entry (e2e / pooled), against whichever of its R (R_c / its
# R_b of 73 e-v2) and R_ftz is closer to it in e∞ (tie -> R), normalised by R_orig = R (D5). An entry that would need both a
# kink correction (its R differs from R_orig there) and R_ftz fails closed ("unjudged:<t>:kink_and_ftz"). Recorded per entry:
# "ftz_ref" = the implementations that used R_ftz ("candidate" for the candidate). Stage-local entries (ill groups only): the
# implementation's own saved float32 inputs already carry its flush; no ill group has subnormal values in this suite, and a
# stage-local judgement of a run that has them fails closed (callers: "unjudged:<t>:ftz_local").
F32_TINY = 2.0 ** -126


def subnormal_count(*ts):
    """Number of float32-subnormal values (0 < |v| < 2^-126) in the given tensors (float64 holding float32 values; None ok)."""
    n = 0
    for t in ts:
        if torch.is_tensor(t) and t.numel():
            a = t.detach().to("cpu").abs()
            n += int(((a > 0) & (a < F32_TINY)).sum())
    return n


def ftz_flush(t):
    """t with every float32-subnormal value replaced by a zero of the same sign (None stays None)."""
    if t is None:
        return None
    a = t.abs()
    return torch.where((a > 0) & (a < F32_TINY), torch.copysign(torch.zeros_like(t), t), t)


def ftz_inputs(x, p, dy=None):
    """-> None when no value of x / p / dy is a float32 subnormal, else dict(x, p, dy (flushed), n = how many, where = names)."""
    named = [("x", x), ("dy", dy)] + [(k, v) for k, v in p.items()]
    where = {k: subnormal_count(v) for k, v in named if v is not None}
    where = {k: n for k, n in where.items() if n}
    if not where:
        return None
    return dict(x=ftz_flush(x), p={k: ftz_flush(v) for k, v in p.items()}, dy=ftz_flush(dy), n=sum(where.values()),
                where=where)


def _finite_mask_all(ts, shape):
    m = torch.ones(shape, dtype=torch.bool)
    for t in ts:
        if t is None or tuple(t.shape) != tuple(shape):
            continue
        m &= torch.isfinite(t.detach().to("cpu"))
    return m


def unjudged(Rs_, bts, b2, binf, tensor):
    """D3: reasons the rule cannot judge a tensor (fails closed). Rs_: the references used (candidate's, baselines'); bts: the
    counting baseline tensors (shaped like the references)."""
    out = []
    if not (math.isfinite(binf) and math.isfinite(b2)):
        out.append(f"unjudged:{tensor}:bound_nonfinite")
    for k, Rr in enumerate(Rs_):
        if Rr is None or not Rr.numel():
            continue
        nf = ~torch.isfinite(Rr.detach().to("cpu"))
        if bool(nf.any()):
            n = int((nf & _finite_mask_all(bts, Rr.shape)).sum())
            if n:
                out.append(f"unjudged:{tensor}:R{'' if k == 0 else 'b'}_nonfinite_where_baselines_finite:{n}")
    return out


def _shift_to(T, Rc, Ro):
    """D5: T - (Rc - Ro) in float64 (where Rc - Ro is finite), so errors(_shift_to(T, Rc, Ro), Ro) = |T - Rc| / scale(Ro)."""
    dd = Rc.detach().to("cpu", torch.float64) - Ro.detach().to("cpu", torch.float64)
    dd = torch.where(torch.isfinite(dd), dd, torch.zeros_like(dd))
    return T.detach().to("cpu", torch.float64) - dd


def _same(a, b):
    return a is b or (a.shape == b.shape and torch.equal(a.detach().to("cpu", torch.float64), b.detach().to("cpu", torch.float64)))


def _ftz_pick(e_R, T_alt, Ro, kinked, who, tensor, used, reasons):
    """E1: (errors to use) for one implementation: e_R (against its own R) or errors(T_alt, Ro) (= against R_ftz) when strictly
    closer in e∞; with a kink correction on this entry -> fail closed."""
    if T_alt is None:
        return e_R
    e_F = errors(T_alt, Ro)
    if e_F[1] < e_R[1]:
        used.append(who)
        if kinked:
            reasons.append(f"unjudged:{tensor}:kink_and_ftz:{who}")
        return e_F
    return e_R


def _shadow_errs(shadows, Ro, Rftz, useF, kinked, tensor, reasons):
    """F5: [(impl, e2, einf)] of the shadows of one entry, each measured as rule() measures a baseline (against Ro; E1: the closer
    of its R and R_ftz, a kink-corrected one with R_ftz fails closed as for a baseline); a None tensor -> (impl, None, None)
    (missing). shadows: [(impl, tensor) | (impl, tensor, raw)] or None."""
    if shadows is None:
        return None
    out = []
    for s in shadows:
        name, st = s[0], s[1]
        if st is None:
            out.append((name, None, None))
            continue
        raw = s[2] if len(s) > 2 and s[2] is not None else st
        e = errors(st, Ro)
        if useF and raw.shape == Ro.shape:
            eF = errors(_shift_to(raw, Rftz, Ro), Ro)
            if eF[1] < e[1]:
                e = eF
                if kinked and raw is not st and not _same(raw, st):
                    reasons.append(f"unjudged:{tensor}:kink_and_ftz:{name}")
        out.append((name, e[0], e[1]))
    return out


def rule(T, Rf, baselines, Rb=None, tensor="?", Rftz=None, group=None, shadows=None, sh_mode=None):
    """§7 pass rule on ONE run. baselines: (impl, tensor) pairs or (impl, tensor, raw) triples (fix round 5: an unnamed tensor
    fails closed). Returns dict(ok, e2, einf, e2b, einfb, bound2, boundinf, n, reasons, widen, widen_max, single_source,
    ftz_ref). Since deviation 46 this is the rule for tensors with n >= SMALL; a tensor with n < SMALL is judged by rule_pooled
    over POOL_SEEDS runs (rule() alone on a small tensor is the step-1 rule, kept for reports).
    Rb (deviation 73 e-v2; t16_common only): R_orig, the reference the BASELINES are measured against when it is not the
    candidate's (the candidate keeps Rf = R_cand); None = Rf. D5: the candidate's error normalised by Rb's scale when Rb
    differs. D3: "unjudged:..." reasons fail the tensor. Fix round 5: E2 widening guard ("baseline_widens:..."), E1 Rftz =
    R_ftz of this entry (None: the run has no subnormal value): every implementation against the closer of its R and R_ftz.
    group (part D, M4): the entry's input group (torch-baseline drop in ILL_CONDITIONED groups; None = no drop).
    shadows (fix round 6, F5): None or the entry's guard-only shadows [(impl, tensor[, raw])] (tensor None = missing), measured
    like a baseline, never in the bound (widen_guard / shadow_check; result field "shadow"). sh_mode (A5b-2, M6-36 (e)):
    "report" for an F6 report-only entry (shadow ratio reported, no reason), None = the environment's."""
    Ro = Rf if Rb is None else Rb
    kinked_c = Rb is not None and Rb is not Rf and Rb.shape == Rf.shape and T.shape == Rf.shape and not torch.equal(Rb, Rf)
    if kinked_c:
        e2, einf = errors(_shift_to(T, Rf, Ro), Ro)                  # D5: |T - R_c| / scale(R_orig)
    else:
        e2, einf = errors(T, Rf)
    useF = Rftz is not None and Rftz.shape == Ro.shape and T.shape == Ro.shape
    used, reasons = [], []
    e2, einf = _ftz_pick((e2, einf), _shift_to(T, Rftz, Ro) if useF else None, Ro, kinked_c, "candidate", tensor, used,
                         reasons)
    nb = _named(baselines)
    bs = []
    for i, b, raw in nb:
        eb = errors(b, Ro)
        alt = _shift_to(raw, Rftz, Ro) if (useF and raw.shape == Ro.shape) else None
        bs.append(_ftz_pick(eb, alt, Ro, alt is not None and raw is not b and not _same(raw, b), i, tensor, used, reasons))
    n = Rf.numel()
    sh = _shadow_errs(shadows, Ro, Rftz, useF, Rb is not None, tensor, reasons)          # F5 (fix round 6)
    wg = guard_entry([(i, e[0], e[1]) for (i, _, _), e in zip(nb, bs)], tensor, n >= SMALL, group, shadows=sh,
                     sh_mode=sh_mode)
    kp = wg["keep"]                                                 # M4: the counting baselines not dropped
    e2b = _fmax(bs[k][0] for k in kp)
    einfb = _fmax(bs[k][1] for k in kp)
    b2 = FACTOR * e2b + E2_ABS
    binf = FACTOR * einfb + EINF_ABS
    refs = [Rf] + ([Ro] if Ro is not Rf else []) + ([Rftz] if used else [])
    reasons += unjudged(refs, [nb[k][1] for k in kp], b2, binf, tensor)
    reasons += wg["reasons"]
    ok = not reasons and einf <= binf and (n < SMALL or e2 <= b2)
    return dict(ok=bool(ok), e2=e2, einf=einf, e2b=e2b, einfb=einfb, bound2=b2, boundinf=binf, n=int(n), reasons=reasons,
                widen=wg["widen"], widen_max=wg["widen_max"], single_source=wg["single_source"], ftz_ref=used,
                shadow=wg["shadow"], **_drop_fields(wg, bs))


def _drop_fields(wg, bs, e2_index=0, einf_index=1):
    """M4: {"dropped": [[X, entry, widen], ...], "bound_before_drop": [bound2, boundinf] of the full set or None (nothing
    dropped)} (both keys always present)."""
    if not wg["dropped"]:
        return {"dropped": [], "bound_before_drop": None}
    return {"dropped": wg["dropped"], "bound_before_drop": [FACTOR * _fmax(b[e2_index] for b in bs) + E2_ABS,
                                                           FACTOR * _fmax(b[einf_index] for b in bs) + EINF_ABS]}


# ---------------------------------------------------------------- deviation 46 (step 1b): the two additions to the §7 rule
# The factor 4, the absolute terms 2^-22 / 2^-20 and SMALL = 256 are unchanged. Two things change, and nothing else:
#
# (a) Baselines in the ill-conditioned input groups. ILL_CONDITIONED = the §8.2 large-offset groups (offset_1e2, offset_1e3,
#     offset_1e4, outlier: |mu| >> sigma, so the float32 rounding of x and of x_mid = x + proj is amplified by the LN
#     cancellation) and scores_1e4 (attention scores ~ +-1e4: near-tie softmax rows amplify the rounding of qkv). In these groups
#     the blocked float32 reference run on MPS ("blocked_mps": reference.py impl="blocked", pure torch elementwise / matmul ops,
#     NOT torch's LayerNorm) is a baseline for EVERY tensor, next to the CPU float32 baselines (torch CPU, blocked CPU). Torch on
#     MPS stays excluded in the large-offset groups (§7: MPS's own LayerNorm), and stays a baseline in scores_1e4.
#     Every other group: unchanged (blocked_mps counts only for mu / rs / lse, which PyTorch does not give).
# (b) Small tensors over seeds. A tensor with n < SMALL elements in one run (n after the NaN-sample row selection) is judged over
#     POOL_SEEDS = 8 runs of the same case (config, B, C, K, kv_only, input group, Tuning): run 0 = the case's own input,
#     runs 1..7 = fresh draws of x AND the parameters for the same group (pool_seed()). The candidate, the float64 reference
#     and each baseline implementation are flattened and concatenated over the 8 runs; the e∞ part of the rule is applied to the
#     concatenation (e∞ normalised by the rms of the concatenated reference; e∞b = max over the baseline implementations of their
#     concatenation's e∞). As before, small tensors are judged on e∞ only. One run's unlucky rounding of 1-20 elements then
#     cannot decide alone, while a systematic error (a bug) shows in every run and still fails. Tensors with n >= SMALL keep the
#     per-run rule on run 0 exactly as in step 1 (e2 AND e∞).
# A small tensor judged without its 8 runs is an error (rule_pooled raises), never a silent single-run pass.
ILL_CONDITIONED = LARGE_OFFSET + ("scores_1e4",)
POOL_SEEDS = 8
POOL_SEED_BASE = 7_340_033
MU_R_LSE = ("mu1", "rs1", "mu2", "rs2", "lse")
BASELINE_IMPLS = ("torch_cpu", "blocked_cpu", "torch_mps", "blocked_mps", "blocked_seq", "morder_cpu")
# fix round 5 part C, decision 6' (a) (main session 2026-11-09 ~19:35; deviation 99): "morder_cpu" = blocked_cpu with G2 = the
# attention unit test's independent Metal-order emulator (t16_attn_bwd_unit.metal_order_dqkv at the arm's lanes / renorm / dsum /
# sum_block; t16_common.morder_set), a NAMED backward baseline OUTSIDE the blocked_* family, counting (rule d1) only in
# MORDER_GROUPS: the groups where part C showed that the blocked family's excess over torch is Metal's own formulation (the
# emulator's whole-block errors within [1/3, 3] of the family's on the widened entries; fix5/handoff-c.md). The E2 guard covers it
# like every baseline.
MORDER_GROUPS = ("scores_1e4",)
RULE_VERSIONS = ("step1", "dev46", "d1l", "d1")
# "d1l" = rule d1 as of step 1b round 2 (stage-local only, e2e report only), kept for before / after reports; "d1" = the
# suite's rule (round 3, deviation 68: d1l + every later-stage tensor ALSO judged end to end with the d1 baselines)
D1_VERSIONS = ("d1l", "d1")
D1_E2E_JUDGED = ("d1",)

# ---------------------------------------------------------------- step 2 fix round 6 (main session 2026-11-10 ~06:50;
# runs/metal-tfm/step2/fix6/main-decisions.md C1 / C6 and DECISIONS-round6.md F4 / F5 / F6). Every round-6 source and judge is
# limited to rules d1 / d1l (C5 / F7): step1 / dev46 keep their historical comparator sets.
# F4 (C6): the torch baselines' OWN LayerNorm statistics. torch.native_layer_norm(x) and native_layer_norm(the chain's own xmid),
# computed in the T15 HARNESS (t15_metal_fwd.reference_set, torch_ln_stats below; never in reference.block_forward impl "torch",
# so tune.py's RefCheck is unaffected) on the chain's device, kept only where native_layer_norm's out is bit-identical to that
# chain's xt1 / xt2 (else noted, t16_common.autograd_set's pattern). They count for mu1 / rs1 / mu2 / rs2 only in d1 / d1l, outside
# LARGE_OFFSET (scope, not an EXCLUSIONS row: inside it rs1 widenings of 124-7000 would cost measured teeth through M4), and only
# where that torch baseline counts for xt1 (mu1 / rs1) / xt2 (mu2 / rs2) of the same group and kind (D2's MPS_LN_UNFIT and §7's
# large-offset torch_mps rule unchanged). torch lse never counts (it is F5's shadow (b)); derived statistics are not used.
TORCH_IMPLS = ("torch_cpu", "torch_mps")
TORCH_LN_STATS = {"mu1": "xt1", "rs1": "xt1", "mu2": "xt2", "rs2": "xt2"}
# Fix round 6 part A5b-2 (main-decisions.md M6-30 / M6-31 / M6-36 / M6-43 / M6-48): F4's counting is split. The torch statistics
# COUNT only for TORCH_LN_STATS_COUNTING (mu1 / rs1: M6-31 passed, r4 <= 3); for TORCH_LN_STATS_SHADOW (mu2 / rs2) they never count
# (M6-30: on mu2 / rs2 torch's statistics are native_layer_norm of torch's OWN xmid, input-dominated -- torch's xmid lies 3-4x
# farther from exact than the blocked chains' -- so counting them imported torch's upstream error into the LN2 statistics bounds
# (CPU r4 mu2 4.013 / rs2 3.583 > 3, A4b-2) and removed LN2 teeth: a4b/f4/handoff-f4.md (ii)(b)); they are F5-mechanism guard-only
# shadows instead (SHADOW_LNSTAT below). 'torch_ln_stats' stays in the records on all four entries.
TORCH_LN_STATS_COUNTING = ("mu1", "rs1")
TORCH_LN_STATS_SHADOW = ("mu2", "rs2")
# Fix round 6 part B1b (main-decisions.md M6-61): torch_mps statistics leave the mu1 / rs1 counting sets too and become the
# guard-only shadow torch_mps_lnstat there (M6-30's mechanism and scope, class (d) below). Cause (B2 STOP 1, b1/out/b2/
# diag_mpsln2.json): MPS's own native_layer_norm loses rstd accuracy on offset rows (27.3 ulps on a d = 5 row with |mean| / std
# 3.9; torch_cpu 1.66, the corrected form 0.34), the D2 / MPS_LN_UNFIT mechanism, and at small d such rows occur by chance in a
# base group (torch_mps widened rs1 by 12.74 on T15 small_d gauss/w1; r4 3.0003 on a fixed draw). torch_cpu statistics keep
# counting on mu1 / rs1 (M6-31 passed). TORCH_LN_STATS_COUNTING_IMPLS: the torch chains whose statistics may count on
# TORCH_LN_STATS_COUNTING; TORCH_LN_STATS_SHADOW_OF: per torch chain, the entries where its statistics are a shadow (class (d)).
TORCH_LN_STATS_COUNTING_IMPLS = ("torch_cpu",)
TORCH_LN_STATS_SHADOW_OF = {"torch_cpu": ("mu2", "rs2"), "torch_mps": ("mu1", "rs1", "mu2", "rs2")}
# F6 (C1): in E2E_REPORT_GROUPS only, under d1 (the rule that judges later stages end to end), the later-stage end-to-end entries
# (LATER_STAGES except E2E_KEEP_JUDGED; the extra checks have no end-to-end entry) are REPORT-ONLY: ratio, would-be bound and widen
# fields are kept ("e2e"/"report_only"), no fail reason and no guard reason. e2e lse stays judged and guarded; stage-local
# judging is unchanged. NEW-SEG: in SEG_GROUPS under d1 / d1l, qkv is ALSO judged as qkv_q / qkv_k / qkv_v (column thirds [0:E],
# [E:2E], [2E:3E]; each normalised by its own R-segment rms; the same counting baselines as qkv, FACTOR, floors, pooled when
# n < SMALL; kv_only: the Q segment covers the candidate rows only, the context Q rows being checked = 0 already).
E2E_REPORT_GROUPS = ("scores_1e4",)
E2E_KEEP_JUDGED = ("lse",)
SEG_GROUPS = ("scores_1e4",)
SEG_NAMES = ("qkv_q", "qkv_k", "qkv_v")
# F5: guard-only SHADOW comparators (impl names baseline_counts never counts). When an entry's counting set is single-source on X,
# widen_X = bound(counting) / bound(shadow) (shadow_check); > K or not a number -> "baseline_widens_vs_shadow:<X>:<entry>:<w>"; a
# missing shadow -> "unjudged:<entry>:shadow_missing:<X>:<shadow>". A shadow never enters a bound. Classes (shadow_for):
#   (a) T15 mu1 / rs1 / mu2 / rs2 (first stage, local, e2e) in LARGE_OFFSET: SHADOW_WELFORD = the blocked_cpu chain (k_block 8, the
#       arm's lanes) with reference.layer_norm form SHADOW_LN_FORM ("welford_shift" = row_stats.metal.in);
#   (b) T15 lse in every group: SHADOW_TORCH_LSE = float32 torch.logsumexp of torch_cpu's own scaled scores (reference._attention
#       impl "exact" on torch_cpu's float32 qkv: the same score ops as impl "torch", then logsumexp in float32);
#   (c) T16 entries in LARGE_OFFSET: SHADOW_WELFORD = blocked_cpu's chain (forward with SHADOW_LN_FORM + the same block_backward,
#       the arm's attention numerics), measured like a baseline (73 e-v2 branch, stage-local recipe); it judges exactly the entries
#       that are single-source there (the census: summarize.py, fix6/a2 unit).
#   (d) [fix round 6 part A5b-2, M6-30 / M6-36 / M6-43 / M6-48] T15 mu2 / rs2 (local, e2e, pooled), d1 / d1l, OUTSIDE LARGE_OFFSET:
#       the torch statistics as shadows, one name per torch chain (SHADOW_LNSTAT): torch_cpu_lnstat wherever torch_cpu's chain is
#       computed (every group outside LARGE_OFFSET, explicitly including const_rows, where torch_cpu no longer counts for xt2 under
#       design II (e)); torch_mps_lnstat the same, additionally outside MPS_LN_UNFIT, wherever the torch_mps chain is computed (on
#       MPS; exactly where F4 counted torch_mps for xt2). The shadow value is the chain's native_layer_norm mean / rstd as kept by
#       torch_ln_stats; a statistic F4's bit-identity rule does not keep is a MISSING torch-statistics shadow: listed on the entry
#       (shadow field "lnstat_missing") and counted (summarize.py), NOT a fail (M6-36 (d)); but a judged mu2 / rs2 entry with NO
#       torch-statistics shadow present fails "unjudged:<t>:shadow_missing:<X>:<names>" (M6-43; only inside this scope, so never in
#       LARGE_OFFSET, which keeps (a)). On F6 report-only entries the shadow ratio is reported, never a fail or reason (M6-36 (e):
#       the caller judges such an entry in shadow mode "report"; would_fail stored). [B1b, M6-61] torch_mps_lnstat is in the same
#       way also the shadow of mu1 / rs1 (TORCH_LN_STATS_SHADOW_OF), where torch_cpu's statistics keep counting; on mu1 / rs1 it is
#       the only torch-statistics shadow, so a judged single-source mu1 / rs1 entry without it fails
#       "unjudged:<t>:shadow_missing:<X>:torch_mps_lnstat".
#   (e) [A5b-2, M6-37 / M6-42 / M6-46 design II, T15 only] group in TORCH_CHAIN_SHADOW_GROUPS (const_rows), entries LN2_PATH_T15
#       (xt2, u, hid, y): torch_cpu leaves the counting sets (baseline_counts) and SHADOW_TORCH_CHAIN = torch_cpu's own chain is
#       the guard-only shadow, fail-closed like (a)-(c). Cause (A5a-2, a5a/s3/handoff-a5a-s3.md): const_rows' constant x rows make
#       LN2 input rows c + proj(o) with |mean| / std up to 41.9; torch_cpu's float32 LN2 there (centered, no Chan correction) is
#       unfit on these large-offset LN2 rows (the reason F4 keeps torch statistics out of LARGE_OFFSET and MPS_LN_UNFIT keeps
#       torch_mps out of const_rows). Chosen by the pre-registered teeth + null experiments A5b-1 / A5b-1b (T15: design II; T16:
#       design I = torch_cpu keeps counting, the M6-22 class "const_rows LN2", fix6/scripts/delta_ln2_test.py). mu2 / rs2 carry
#       torch_cpu_lnstat only there (M6-42 / M6-48: one shadow name per tensor).
# Several shadows on one entry (M6-36 (b) / M6-43): bound(shadows) = FACTOR x max over the PRESENT shadows (same floors); a
# non-finite error of any present shadow makes the widening NaN (fails). Reason text unchanged: "<X>" = the counting family.
# Rollout (F5): d1 / d1l only; fail-closed by default (what fx6 runs); SHADOW_MODE_ENV = "report" -> the same fields without reasons
# (the B2 survey only).
SHADOW_WELFORD = "welford_cpu"
SHADOW_TORCH_LSE = "torchlse_cpu"
SHADOW_LNSTAT = {"torch_cpu": "torch_cpu_lnstat", "torch_mps": "torch_mps_lnstat"}     # (d): torch chain -> shadow name
SHADOW_TORCH_CHAIN = "torch_cpu_shadow"                                                  # (e)
SHADOW_IMPLS = (SHADOW_WELFORD, SHADOW_TORCH_LSE) + tuple(SHADOW_LNSTAT.values()) + (SHADOW_TORCH_CHAIN,)
SHADOW_LISTED_MISSING = tuple(SHADOW_LNSTAT.values())     # (d): missing -> listed / counted; none present -> fail (M6-43)
SHADOW_LN_FORM = "welford_shift"
SHADOW_T15_WELFORD = ("mu1", "rs1", "mu2", "rs2")
TORCH_CHAIN_SHADOW_GROUPS = ("const_rows",)               # (e) design II groups (T15)
LN2_PATH_T15 = ("xt2", "u", "hid", "y")                   # (e) T15 entries computed from LN2's output (mu2 / rs2: (d) instead)
SHADOW_MODE_ENV = "NNX_SHADOW_MODE"
SHADOW_MODES = ("fail", "report")


def shadow_mode():
    """F5: "fail" (default: fail-closed, fx6) or "report" (NNX_SHADOW_MODE=report: the B2 survey); anything else raises."""
    v = os.environ.get(SHADOW_MODE_ENV) or "fail"
    if v not in SHADOW_MODES:
        raise ValueError(f"{SHADOW_MODE_ENV}={v!r}: one of {SHADOW_MODES}")
    return v


def shadows_for(suite, group, tensor, version="d1", chains=TORCH_IMPLS):
    """F5 (+ A5b-2 classes (d) / (e)): the shadow impls of an entry, a tuple (empty: the entry has no shadow class). suite "T15" /
    "T16", input group, tensor or SAVED / gradient name (an extra check: its base name), rule version. chains: the torch chains
    computed for the run (class (d) only: torch_*_lnstat is in scope only where its chain is computed; default = both, i.e. the
    scope by rule alone)."""
    if version not in D1_VERSIONS:
        return ()
    if suite == "T15":
        if tensor == "lse":
            return (SHADOW_TORCH_LSE,)
        if tensor in SHADOW_T15_WELFORD and group in LARGE_OFFSET:
            return (SHADOW_WELFORD,)
        if tensor in TORCH_LN_STATS:                              # (d): outside LARGE_OFFSET (the branch above took it);
            return tuple(SHADOW_LNSTAT[c] for c in TORCH_IMPLS if c in chains   # B1b (M6-61): torch_mps also on mu1 / rs1
                         and tensor in TORCH_LN_STATS_SHADOW_OF[c] and (c != "torch_mps" or group not in MPS_LN_UNFIT))
        if group in TORCH_CHAIN_SHADOW_GROUPS and tensor in LN2_PATH_T15:     # (e) design II
            return (SHADOW_TORCH_CHAIN,)
        return ()
    if suite == "T16":
        return (SHADOW_WELFORD,) if group in LARGE_OFFSET else ()
    raise ValueError(suite)


def shadow_for(suite, group, tensor, version="d1"):
    """F5: the FIRST shadow impl of an entry or None (single-shadow callers: T16 has at most one shadow per entry; T15 callers use
    shadows_for)."""
    s = shadows_for(suite, group, tensor, version)
    return s[0] if s else None


def e2e_report_only(group, name, version):
    """F6: is the end-to-end entry of later-stage tensor `name` report-only (no fail / guard reason)?"""
    return version in D1_E2E_JUDGED and group in E2E_REPORT_GROUPS and name in LATER_STAGES and name not in E2E_KEEP_JUDGED


def seg_judged(group, version):
    """F6 NEW-SEG: is qkv also judged as SEG_NAMES in this group / rule version?"""
    return version in D1_VERSIONS and group in SEG_GROUPS


def seg_cols(name, E):
    """The column slice of qkv segment `name` (SEG_NAMES order Q, K, V)."""
    i = SEG_NAMES.index(name)
    return slice(i * E, (i + 1) * E)


def _bits_equal(a, b):
    """Bit-for-bit equality of two float32 tensors (int32 views: NaN rows compare by bits too)."""
    if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = a.detach().to("cpu").contiguous(), b.detach().to("cpu").contiguous()
    if a.dtype == torch.float32:
        return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))
    return bool(torch.equal(a, b))


def torch_ln_stats(x, fw, p, eps):
    """F4: the torch chain fw's own LayerNorm statistics. x: the chain's input, fw: reference.block_forward(impl "torch") on x, p:
    its parameters (all on the chain's device, float32). torch.native_layer_norm on (x, ln1) and on (fw["xmid"], ln2), same device.
    -> (stats, info): stats {mu1, rs1, mu2, rs2} (1-d, the chain's device) for each LN whose native out is bit-identical to the
    chain's xt1 / xt2; info {"xt1": "kept" | "not_bit_identical" | "absent", "xt2": ...}."""
    stats, info = {}, {}
    d = x.shape[1]
    for xin, xt_nm, mu_nm, rs_nm, w, b in ((x, "xt1", "mu1", "rs1", p.get("ln1_w"), p.get("ln1_b")),
                                           (fw.get("xmid"), "xt2", "mu2", "rs2", p.get("ln2_w"), p.get("ln2_b"))):
        if xin is None or fw.get(xt_nm) is None:
            info[xt_nm] = "absent"
            continue
        with torch.no_grad():
            o_, m_, r_ = torch.native_layer_norm(xin.detach(), (d,), None if w is None else w.detach(),
                                                 None if b is None else b.detach(), eps)
        if _bits_equal(o_, fw[xt_nm]):
            stats[mu_nm], stats[rs_nm] = m_.reshape(-1), r_.reshape(-1)
            info[xt_nm] = "kept"
        else:
            info[xt_nm] = "not_bit_identical"
    return stats, info


def ill_conditioned(group):
    """group: an input-group name as T15 uses them ("gauss/w1", "wiz/w3" or a SPECIAL_GROUPS name)."""
    return group in ILL_CONDITIONED


# ---------------------------------------------------------------- fix round 5 (E3): the explicit exclusion table
# ONE table: rows (group, baseline, kind, tensors, condition, cause). kind: "e2e" (end-to-end entries incl. pooled), "local"
# (stage-local entries) or "both". condition: None, or "avail_without_dxmid" (T16: the candidate's exposure set -- the local
# recipe -- does not take dxmid from the implementation; a caller that passes no avail never matches such a row). A row is added
# only for a SPECIAL group where the baseline (or family) widened a bound by > 10 in fix round 5's K = inf fresh survey AND the
# cause is algorithmic and specific to that group and baseline (fix5/handoff-a.md, deviation item of fix round 5). Never a base
# group, never the last counting baseline of an entry (an entry left with no baseline fails closed: widen_guard "no_baseline").
# MPS_LN_UNFIT (D2), LARGE_OFFSET's torch-MPS exclusion (§7) and t16_common.STRICT_LN stay in effect as before (not folded).
# The rows below come from fix round 5's first survey (K = inf; fix5/out/sv1_analysis.{txt,json}: every (group, X, entry) with
# widening > 10) and the cause analyses named in each cause text. A row's baseline may be a family name (FAMILIES): every member.
_C_CONST = ("const_rows: the blocked reference's float32 LayerNorm mean x.sum(-1) / d of a constant row is not exact (its "
            "summation order; CPU: unless d in {16, 64}, recheck4/teeth/out/ln_const_cpu.txt; MPS: shape-dependent, also d = 16 at "
            "N = 1, fix5/out/ln_const_mps.txt and diag_const_odd2.json), so x - mu != 0 and r = rsqrt(var + eps) ~ 316 amplifies it "
            "into x~1 and everything downstream; R, torch_cpu and Metal give x - mu = 0 exactly")
# Row 3 (scores_1e4 / blocked_mps / both: dx dln1_w dln1_b dqkv dw_qkv; cause: torch's MPS Tensor.sum order over the dh products vs
# G2's index-order D) was DROPPED in fix round 5 part D (decision E3-c item 5; deviation item of part D): after E3-c (a+) /
# lanes (deviations 97 / 98; one dh_dot helper on MPS too) blocked_mps is at the CPU level in every one of 205 scores_1e4 draws
# re-measured on MPS with the row removed (fix5/d/scripts/row3.py -> fix5/d/out/row3_summary.json: every grid config's fixed
# suite draw + 4 fresh draws, P B1 ci 81900, odd2 ci 80300-80302, bighead256 / small_d ci 83000-83001, 27 T16 seeds-part draws):
# its own widening <= 3.76 on every judged entry (the table's row threshold is 10; part C's base-group spread of any X: 4.07),
# and the CPU mock candidate passes all of them.
_C_OFFSET = ("large-offset groups: torch_cpu's float32 LN backward error in its own dxmid (the F3 / STRICT_LN cause, LN2 backward "
             "at |mu| >> sigma) enters every tensor it computes from that dxmid; on arms whose local recipe does not take dxmid "
             "from the implementation (avail without dxmid) the stage-local references of dw_proj / db_proj / dw_qkv / db_qkv "
             "use the float64 dxmid, so torch_cpu's dxmid error shows as a local error there (recheck 4 T4-5)")
_T15_LN_DOWN = ("xt1", "qkv", "o", "xmid", "xt2", "u", "hid", "y")
_T16_ALL = ("du", "dxmid", "do", "dqkv", "dx", "dln1_w", "dln1_b", "dln2_w", "dln2_b", "dw1", "db1", "dw2", "dw_proj",
            "db_proj", "dw_qkv", "db_qkv")
# Fix round 6 part A5b-2 (M6-46): the T16 entries on the LN2 path = every judged T16 entry (GRADS + INTER) except db2 (= csum(dy),
# reference.py block_backward :1063, LN2-independent) = _T16_ALL; the scope of the M6-22 class "const_rows LN2" (design I in T16:
# fix6/scripts/delta_ln2_test.py).
LN2_PATH_T16 = _T16_ALL
# Row 1 (const_rows / blocked_cpu / e2e: _T15_LN_DOWN + _T16_ALL; cause _C_CONST) was REMOVED in fix round 6 part A5b-2 (F2;
# main-decisions.md M6-42 / M6-46): F1's 'corrected' LN form makes the blocked chains exact on constant rows (x~ == ln_b), and F2's
# row-1 criterion was met in A4's K = inf re-measure (blocked_cpu / blocked_* own widening max 2.46 <= 10, T15 and T16, fixed + 4
# fresh draws per config). F2 teeth-gate premise per suite after the removal: T16 const_rows entries are double-source again
# (torch_cpu + blocked_cpu; design I, M6-46); T15 const_rows LN2-path entries (xt2 / u / hid / y) have ONE counting source
# (blocked_cpu) guarded by the torch_cpu_shadow (design II, shadow class (e)), mu2 / rs2 by torch_cpu_lnstat (class (d)), and the
# entries before LN2 (xt1 / qkv / o / xmid; mu1 / rs1 with F4's torch statistics) are double-source (torch_cpu + blocked_cpu).
# Row 2 (const_rows / blocked_mps / e2e: lse, mu2, rs2; cause _C_CONST) was REMOVED in fix round 6 part B1b (F2; main-decisions.md
# M6-64 (a)): F2's row-2 criterion was met on MPS in B2 (b1/out/b2/b2_an2.json "row2": blocked_mps / *_mps / blocked_* own widening on
# const_rows e2e lse / mu2 / rs2 max 1.603 over 1332 values, fixed + fresh ci 99000-99001, every arm; blocked_mps x~1 == ln1_b on the
# constant rows in 74 / 74 checks). T15 const_rows e2e lse / mu2 / rs2 are counted by blocked_cpu + blocked_mps again.
EXCLUSIONS = tuple((g_, "torch_cpu", "local", ("dw_proj", "db_proj", "dw_qkv", "db_qkv"), "avail_without_dxmid", _C_OFFSET)
                   for g_ in ("offset_1e2", "offset_1e3", "offset_1e4"))


def excluded(group, tensor, impl, kind="e2e", avail=None):
    """The cause when the table excludes baseline impl for this entry, else None."""
    for g_, b_, k_, ts_, cond, cause in EXCLUSIONS:
        if g_ != group or impl not in FAMILIES.get(b_, (b_,)) or tensor not in ts_ or (k_ != "both" and k_ != kind):
            continue
        if cond == "avail_without_dxmid" and (avail is None or "dxmid" in avail):
            continue
        return cause
    return None


def baseline_counts(group, tensor, impl, version="d1", kind="e2e", avail=None):
    """Does baseline implementation impl count for tensor `tensor` (y or a SAVED name; a T16 gradient / stage output) in input
    group `group`? version "step1" = the rule as checked at the step-1 checkpoint (for before / after reports), "dev46" = the
    deviation-46 rule, "d1" / "d1l" = the suite's rule. kind / avail (fix round 5, E3): the entry's kind ("e2e" / "local") and,
    for T16, the candidate's exposure set; the EXCLUSIONS table applies to rule "d1" / "d1l" only. Fix round 6: a shadow impl
    (SHADOW_IMPLS, F5) never counts; F4: torch_cpu / torch_mps count for mu1 / rs1 / mu2 / rs2 only in d1 / d1l, outside
    LARGE_OFFSET, and only where the same baseline counts for xt1 / xt2 (same group, kind, avail). Fix round 6 part A5b-2: F4
    counts only for TORCH_LN_STATS_COUNTING (mu1 / rs1); on mu2 / rs2 the torch statistics never count (M6-30: shadows, class (d));
    design II (M6-46): torch_cpu does not count for LN2_PATH_T15 in TORCH_CHAIN_SHADOW_GROUPS under d1 / d1l (shadow class (e)).
    T16 judges none of the LN2_PATH_T15 names (GRADS + INTER only), so its counting sets are unchanged."""
    if impl in SHADOW_IMPLS and version in RULE_VERSIONS:
        return False
    if impl not in BASELINE_IMPLS or version not in RULE_VERSIONS:
        raise ValueError((impl, version))
    if (impl == "torch_cpu" and version in D1_VERSIONS and group in TORCH_CHAIN_SHADOW_GROUPS
            and tensor in LN2_PATH_T15):                     # A5b-2, design II (M6-46): torch_cpu is shadow class (e) there
        return False
    if version in D1_VERSIONS and excluded(group, tensor, impl, kind, avail) is not None:
        return False
    if impl in TORCH_IMPLS and tensor in TORCH_LN_STATS:      # F4 (fix round 6, C6)
        if version not in D1_VERSIONS or group in LARGE_OFFSET or tensor not in TORCH_LN_STATS_COUNTING:   # A5b-2: M6-30
            return False
        if impl not in TORCH_LN_STATS_COUNTING_IMPLS:        # B1b (M6-61): torch_mps statistics count nowhere (shadow (d))
            return False
        return baseline_counts(group, TORCH_LN_STATS[tensor], impl, version, kind, avail)
    large = group in LARGE_OFFSET
    if impl == "blocked_seq":    # deviation 60 (verify R2): baseline 3 in Metal's order, ill-conditioned groups, rule d1 only
        return version in D1_VERSIONS and ill_conditioned(group)
    if impl == "morder_cpu":     # fix round 5 part C, 6' (a) (deviation 99): rule d1 only, MORDER_GROUPS only
        return version in D1_VERSIONS and group in MORDER_GROUPS
    if impl in ("torch_cpu", "blocked_cpu"):
        return True
    if impl == "torch_mps":     # fix round 4, D2: nor in MPS_LN_UNFIT (MPS's own LayerNorm at tiny / zero row variance)
        return not large and not (version != "step1" and group in MPS_LN_UNFIT)
    # blocked_mps
    if version in ("dev46",) + D1_VERSIONS and ill_conditioned(group):
        return True
    return (not large) and tensor in MU_R_LSE


def pooled(n, version="d1"):
    """Is a tensor with n elements (one run) judged over POOL_SEEDS runs?"""
    return version in ("dev46",) + D1_VERSIONS and n < SMALL


def pool_seed(case_seed, s):
    """Generator seed of pooled run s (1..POOL_SEEDS-1) of the case whose own inputs were drawn from case_seed."""
    return POOL_SEED_BASE + 1009 * int(case_seed) + int(s)


def draw_input(g, B, C, K, group, seed):
    """Fresh inputs for one pooled run: group "gauss/w1" / "wiz/w3" (base groups: gen_x(kind) + gen_params(scale)) or a
    SPECIAL_GROUPS name (gauss x + weights x1, then apply_special). Returns (x, p, info) like the grid."""
    gen = torch.Generator().manual_seed(int(seed))
    shape = shape_dict(g)
    N = B * (C + K)
    if "/" in group:
        kind, w = group.split("/")
        x = gen_x(kind, N, g["d"], gen)
        p = gen_params(shape, float(w[1:]), gen)
        return x, p, {"nan_sample": None, "large_offset": False, "group": group}
    x = gen_x("gauss", N, g["d"], gen)
    p = gen_params(shape, 1.0, gen)
    if group == "gauss":
        return x, p, {"nan_sample": None, "large_offset": False, "group": group}
    return apply_special(group, x, p, shape, B, C, K, gen)


def _flat_cat(ts):
    return torch.cat([t.detach().to("cpu", torch.float64).reshape(-1) for t in ts])


def _shadow_errs_pooled(Sss, Ros, Rfo, Rs, Rftzs, useF, tensor, reasons):
    """F5: [(impl, e2, einf)] of the shadows of one pooled entry: per run [(impl, tensor[, raw])] (the same impls in the same order
    in every run), each shadow's runs concatenated and measured as rule_pooled measures a baseline (E1 included); a shadow whose
    tensor is missing in any run -> (impl, None, None)."""
    if Sss is None:
        return None
    S = len(Ros)
    if len(Sss) != S:
        raise ValueError("rule_pooled: shadows need one list per run")
    names = [s[0] for s in Sss[0]]
    if any([s[0] for s in run] != names for run in Sss):
        raise ValueError("rule_pooled: the shadow implementations differ between runs")
    out = []
    for j, name in enumerate(names):
        ts = [Sss[s][j][1] for s in range(S)]
        if any(t is None for t in ts):
            out.append((name, None, None))
            continue
        raws = [Sss[s][j][2] if len(Sss[s][j]) > 2 and Sss[s][j][2] is not None else ts[s] for s in range(S)]
        e = errors(_flat_cat(ts), Rfo)
        if useF:
            alt = _flat_cat([_shift_to(raws[s], Rftzs[s], Ros[s]) if Rftzs[s] is not None else ts[s] for s in range(S)])
            eF = errors(alt, Rfo)
            if eF[1] < e[1]:
                e = eF
                if any(Rftzs[s] is not None and raws[s] is not ts[s] and not _same(raws[s], ts[s]) for s in range(S)):
                    reasons.append(f"unjudged:{tensor}:kink_and_ftz:{name}")
        out.append((name, e[0], e[1]))
    return out


def rule_pooled(Ts, Rs, Bss, Rbs=None, tensor="?", Rftzs=None, group=None, shadows=None, sh_mode=None):
    """Deviation 46 (b): the e∞ part of the §7 rule on the concatenation of POOL_SEEDS runs.
    Ts: candidate tensor per run; Rs: float64 reference per run; Bss: per run, the list of baseline entries (the same baseline
    implementations in the same order in every run; (impl, tensor) or (impl, tensor, raw) as rule()). Returns dict like rule()
    (+ seeds, n_pooled).
    Rbs (deviation 73 e-v2; t16_common only): per run, R_orig (the BASELINES' reference) when it is not the candidate's; None =
    Rs. Fix round 4: D5, D3. Fix round 5: E2 widening guard; Rftzs (E1): per run R_ftz of this entry or None (no subnormal value
    in that run); each implementation picks, for the whole entry, the closer (e∞ on the concatenation) of its own references and
    the concatenation that takes R_ftz in the runs that have one. group (part D, M4): as rule(). shadows (fix round 6, F5): None
    or per run [(impl, tensor[, raw])] (tensor None = missing in that run), concatenated like a baseline, never in the bound.
    sh_mode (A5b-2, M6-36 (e)): as rule()."""
    S = len(Ts)
    if S != POOL_SEEDS or len(Rs) != S or len(Bss) != S:
        raise ValueError(f"rule_pooled needs {POOL_SEEDS} runs, got {len(Ts)} / {len(Rs)} / {len(Bss)}")
    Bss = [_named(b) for b in Bss]
    nb = len(Bss[0])
    if any(len(b) != nb for b in Bss) or any([i for i, _, _ in b] != [i for i, _, _ in Bss[0]] for b in Bss):
        raise ValueError("rule_pooled: the baseline implementations differ between runs")
    n = Rs[0].numel()
    empty = dict(widen={}, widen_max=[None, None], single_source=[], ftz_ref=[], dropped=[], bound_before_drop=None,
                 shadow=None)
    if any(T is None for T in Ts) or any(T.shape != R.shape for T, R in zip(Ts, Rs)):
        return dict(ok=False, e2=float("inf"), einf=float("inf"), e2b=0.0, einfb=0.0, bound2=0.0, boundinf=0.0, n=int(n),
                    seeds=S, n_pooled=int(sum(R.numel() for R in Rs)), pooled=True, error="missing / mis-shaped run",
                    reasons=[f"unjudged:{tensor}:missing_run"], **empty)
    if Rbs is not None and (len(Rbs) != S or any(Rb.shape != R.shape for Rb, R in zip(Rbs, Rs))):
        raise ValueError("rule_pooled: Rbs must have one reference per run, shaped like Rs")
    Ros = Rs if Rbs is None else Rbs
    if Rftzs is not None and (len(Rftzs) != S or any(F_ is not None and F_.shape != R.shape for F_, R in zip(Rftzs, Ros))):
        raise ValueError("rule_pooled: Rftzs must have one entry (tensor or None) per run, shaped like Rs")
    useF = Rftzs is not None and any(F_ is not None for F_ in Rftzs)
    T, Rf, Rfo = _flat_cat(Ts), _flat_cat(Rs), _flat_cat(Ros)
    kinked_c = Rbs is not None and not torch.equal(Rfo, Rf)
    if kinked_c:
        e2, einf = errors(_shift_to(T, Rf, Rfo), Rfo)                 # D5
    else:
        e2, einf = errors(T, Rf)
    used, reasons = [], []
    if useF:
        alt = _flat_cat([_shift_to(Ts[s], Rftzs[s] if Rftzs[s] is not None else Rs[s], Ros[s]) for s in range(S)])
        kink_f = any(Rftzs[s] is not None and not torch.equal(Rs[s], Ros[s]) for s in range(S))
        e2, einf = _ftz_pick((e2, einf), alt, Rfo, kink_f, "candidate", tensor, used, reasons)
    cats, bs = [], []
    for j in range(nb):
        impl = Bss[0][j][0]
        cat = _flat_cat([Bss[s][j][1] for s in range(S)])
        cats.append((impl, cat))
        eb = errors(cat, Rfo)
        if useF:
            alt = _flat_cat([_shift_to(Bss[s][j][2], Rftzs[s], Ros[s]) if Rftzs[s] is not None else Bss[s][j][1]
                             for s in range(S)])
            kink_f = any(Rftzs[s] is not None and Bss[s][j][2] is not Bss[s][j][1] and not _same(Bss[s][j][2], Bss[s][j][1])
                         for s in range(S))
            eb = _ftz_pick(eb, alt, Rfo, kink_f, impl, tensor, used, reasons)
        bs.append(eb)
    sh = _shadow_errs_pooled(shadows, Ros, Rfo, Rs, Rftzs, useF, tensor, reasons)          # F5 (fix round 6)
    wg = guard_entry([(i, e[0], e[1]) for (i, _), e in zip(cats, bs)], tensor, False, group, shadows=sh,
                     sh_mode=sh_mode)
    kp = wg["keep"]                                                 # M4
    e2b = _fmax(bs[k][0] for k in kp)
    einfb = _fmax(bs[k][1] for k in kp)
    b2 = FACTOR * e2b + E2_ABS
    binf = FACTOR * einfb + EINF_ABS
    refs = [Rf] + ([Rfo] if Rbs is not None else [])
    if used:
        refs.append(_flat_cat([Rftzs[s] if Rftzs[s] is not None else Ros[s] for s in range(S)]))
    reasons += unjudged(refs, [cats[k][1] for k in kp], b2, binf, tensor)
    reasons += wg["reasons"]
    ok = not reasons and einf <= binf
    return dict(ok=bool(ok), e2=e2, einf=einf, e2b=e2b, einfb=einfb, bound2=b2, boundinf=binf, n=int(n), seeds=S,
                n_pooled=int(Rf.numel()), pooled=True, reasons=reasons, widen=wg["widen"], widen_max=wg["widen_max"],
                single_source=wg["single_source"], ftz_ref=used, shadow=wg["shadow"], **_drop_fields(wg, bs))


def model_cfg(g, C, cand=True, pooled=True, ctx_head=False, layers=2, n_cand=2, n_ctx=3):
    """An nnx-tfm 'tfm' config with block structure g (d, H, dh, h, ffn, biases, eps), C context tokens (each its own 4 input
    columns through projection a) and an optional candidate token (projection c)."""
    cfg = {"format": "nnx-tfm", "version": 1, "kind": "tfm", "name": "t15", "d": g["d"], "layers": layers,
           "attention": {"heads": g["H"], "headDim": g["dh"], "bias": g["attn_bias"], "mask": "ctx-full"},
           "ffn": {"kind": g["ffn"], "hidden": g["h"], "bias": g["ffn_bias"]}, "norm": {"kind": "layernorm", "eps": g["eps"]},
           "typeEmbedding": True, "inputs": {"ctx": 4 * C}, "projections": [{"name": "a", "in": 4}],
           "tokens": {"ctx": [{"name": f"t{i}", "parts": [{"proj": "a", "cols": [[4 * i, 4 * i + 4]]}]} for i in range(C)]},
           "outputs": {}}
    if cand:
        cfg["inputs"]["cand"] = 4
        cfg["projections"].append({"name": "c", "in": 4})
        cfg["tokens"]["cand"] = {"name": "cand", "parts": [{"proj": "c", "cols": [[0, 4]]}]}
        cfg["outputs"]["cand"] = {"n": n_cand, "pooled": pooled}
    if ctx_head or not cand:
        cfg["outputs"]["ctx"] = {"n": n_ctx}
    return cfg


def rerandomize(model, gen, scale=1.0):
    """Every parameter re-drawn (float32 values): LN gains 1 + 0.3 N, biases / type vectors 0.5 N, matrices N(0, 1/in) * scale."""
    with torch.no_grad():
        for name, p in model.tensor_dict().items():
            if name.endswith(("ln1.weight", "ln2.weight", "lnf.weight")):
                v = 1 + 0.3 * torch.randn(p.shape, generator=gen, dtype=torch.float64)
            elif name.endswith(".bias") or name.startswith("type_emb"):
                v = 0.5 * torch.randn(p.shape, generator=gen, dtype=torch.float64)
            else:
                v = torch.randn(p.shape, generator=gen, dtype=torch.float64) * scale / math.sqrt(p.shape[-1])
            p.copy_(v.float().to(p.dtype))



# ---------------------------------------------------------------- deviation 60 (step 1b round 2, main-session decision D1 + verify
# R1 / R2 / R3 / R6): rule version "d1" = dev46 plus, in the ILL_CONDITIONED groups only,
# (1) baseline 3 in Metal's accumulation order: "blocked_seq" = reference.block_forward(impl="blocked", k_block=1) on the CPU (one
#     product added at a time in increasing k, like Metal's MMA chain; the k_block 8 baselines add 8-term chunk products and are
#     ~1.6-3x more accurate than Metal / torch, verify R2). It counts for every tensor (first stage end to end, later stages
#     locally); other groups: unchanged (it does not count, it is not computed).
# (2) stage-local judging (D1): the first stage (FIRST_STAGE: mu1, rs1, xt1, qkv; its input x is exact) is judged end to end as
#     before. Every later tensor T of an implementation i (the candidate, and each counting baseline) is judged against the float64
#     math of its stage applied to i's OWN float32 inputs of that stage (local_pairs): o, lse <- qkv_i; xmid <- o_i (+ x);
#     mu2, rs2, xt2 <- xmid_i; u <- xt2_i; hid <- u_i; y <- hid_i (+ xmid_i). e_i = errors(T_i, R_local(i)); the bound is
#     FACTOR * max over the counting baselines of e_b + the same absolute floors; n < SMALL: pooled over POOL_SEEDS runs, each
#     implementation's runs concatenated against its own local references. The factor 4 and the 2^-22 / 2^-20 floors unchanged.
# (3) two extra local checks on the residual stages (verify R1; without them D1 loses proj / ff2 / preload errors in the
#     offset / outlier groups, where the global-rms e∞ of xmid / y is dominated by the offset):
#       xmid_inc / y_inc  the increment (xmid_i - x, y_i - xmid_i, exact in float64) against the float64 proj(o_i) / ff2(hid_i);
#       xmid_row / y_row  the row-scaled tensor (T - m) * r against (R_local - m) * r, m / r = float64 LayerNorm statistics
#                         (mean, 1/sqrt(var + eps)) of the local reference row (= what the next LayerNorm sees).
#     They count for the same baselines as xmid / y.
# In those groups the end-to-end ratios of every tensor stay in the metrics ("e2e"). Inference-only ops (no saved
# tensors) are judged by the grid's infer == train bit test there, not by a local rule.
# (4) round 3 (deviation 68, recheck M1): local judging alone loses first-stage sensitivity (an error in qkv is then seen only by
#     qkv's own global-rms check; e.g. V-column errors in scores_1e4, where the x100 q / k columns set qkv's rms). Rule "d1" now
#     ALSO judges every later-stage tensor end to end against the d1 baselines (incl. blocked_seq; n < SMALL pooled over the
#     POOL_SEEDS runs; fail name "e2e:<tensor>"). Factor 4 and floors unchanged. "d1l" = the round-2 rule (local only), kept
#     for before / after reports. Inference y: still the infer == train bit test (the training y is judged both ways).
FIRST_STAGE = ("mu1", "rs1", "xt1", "qkv")
# D1 local references are computed in blocks of whole batch elements of at most this many rows (memory: X B 512 peaked at
# 4.05-4.14 GB with one float64 pass over all 28672 rows; step 1b round 2, D4)
LOCAL_CHUNK_ROWS = 1024     # round 3 (recheck m4): 4096 -> 1024 (with ERR_CHUNK 2^18: X B512 scores_1e4 3.62 -> 3.31e9 B, probe)
LATER_STAGES = ("lse", "o", "xmid", "mu2", "rs2", "xt2", "u", "hid", "y")
EXTRA_CHECKS = {"xmid_inc": "xmid", "xmid_row": "xmid", "y_inc": "y", "y_row": "y"}


def local_judged(group, name, version="d1"):
    """Is tensor `name` (a SAVED name, y or an EXTRA_CHECKS name) judged stage-locally?"""
    return version in D1_VERSIONS and ill_conditioned(group) and name not in FIRST_STAGE


def _chain(get, nm, s, p32, R):
    """i's float32 tensor nm; when the implementation did not save it (save.* = recompute), the float32 value it consumed,
    recomputed from its own saved neighbours (xt2 from xmid, mu2, rs2; hid from u), else None."""
    if s.get("norm") == "rmsnorm":      # step 2b (design_R.md S8): the RMS recompute of xt2 (no mu)
        return _chain_rms(get, nm, s, p32, R)
    t = get(nm)
    if t is not None and (not torch.is_tensor(t) or t.numel() or nm in ("lse",)):
        return t
    if nm == "xt2":
        xm, m, r = get("xmid"), get("mu2"), get("rs2")
        if xm is None or m is None or r is None or not xm.numel():
            return None
        xm = xm.detach().cpu().float()
        v = (xm - m.detach().cpu().float()[:, None]) * r.detach().cpu().float()[:, None]
        if p32["ln2_w"] is not None:
            v = v * p32["ln2_w"]
        if p32["ln2_b"] is not None:
            v = v + p32["ln2_b"]
        return v
    if nm == "hid":
        u = get("u")
        if u is None or not u.numel():
            return None
        return R.gate(s["ffn"], u.detach().cpu().float(), s["h"], "f32")
    return None


def local_pairs(get, inp, names=None):
    """D1: yields (name, T, R_local) for the later stages + EXTRA_CHECKS of ONE implementation, float64 CPU tensors (all rows; the
    caller selects rows). get(nm) -> the implementation's float32 tensor or None. inp: dict(x, p, shape, B, C, K, kv) of the run
    (x / p float64 holding float32 values). names: restrict to these names (None = all). A stage whose own float32 input is not
    available yields (name, None, None) (the caller then judges it end to end)."""
    if inp["shape"].get("norm") == "rmsnorm":       # step 2b (design_R.md S6, S7): LN2's stage references by rms_norm
        yield from local_pairs_rms(get, inp, names)
        return
    R = load_reference()
    s = R.shape_of(inp["shape"])
    H, dh, h, E, eps = s["H"], s["dh"], s["h"], s["E"], s["eps"]
    B, C, K, kv = inp["B"], inp["C"], inp["K"], inp["kv"]
    want = (lambda nm: True) if names is None else (lambda nm: nm in names)
    x64 = inp["x"].detach().cpu().to(torch.float64)
    p64 = {k: (v.detach().cpu().to(torch.float64) if v is not None else None) for k, v in inp["p"].items()}
    p32 = {k: (v.float() if v is not None else None) for k, v in p64.items()}
    xq = x64[B * C:] if kv else x64
    f64 = lambda t: t.detach().cpu().to(torch.float64)  # noqa: E731
    lin = lambda a, w, b: torch.nn.functional.linear(a, w, b)  # noqa: E731
    qkv = get("qkv")
    if want("o") or want("lse"):
        if qkv is None or not qkv.numel():
            for nm in ("o", "lse"):
                if want(nm):
                    yield nm, None, None
        else:
            o, lse, _ = R._attention(f64(qkv), B, C, K, H, dh, E, "exact", kv, False, None, False)
            for nm, ref in (("o", o), ("lse", lse)):
                t = get(nm)
                if want(nm) and t is not None and t.dim() != 4:
                    yield nm, f64(t), ref
            del o, lse
    o_i, xm_i = get("o"), get("xmid")
    if any(want(n) for n in ("xmid", "xmid_inc", "xmid_row")):
        if o_i is None or xm_i is None or not o_i.numel():
            for nm in ("xmid", "xmid_inc", "xmid_row"):
                if want(nm):
                    yield nm, None, None
        else:
            pr = lin(f64(o_i), p64["w_proj"], p64["b_proj"])
            ref = xq + pr
            T = f64(xm_i)
            if want("xmid"):
                yield "xmid", T, ref
            if want("xmid_inc"):
                yield "xmid_inc", T - xq, pr
            if want("xmid_row"):
                _, m, r = R.layer_norm(ref, None, None, eps)
                yield "xmid_row", (T - m[:, None]) * r[:, None], (ref - m[:, None]) * r[:, None]
            del pr, ref, T
    if any(want(n) for n in ("mu2", "rs2", "xt2")) and xm_i is not None and xm_i.numel():
        xt2, mu2, rs2 = R.layer_norm(f64(xm_i), p64["ln2_w"], p64["ln2_b"], eps)
        for nm, ref in (("mu2", mu2), ("rs2", rs2), ("xt2", xt2)):
            t = get(nm)
            if want(nm) and t is not None and t.numel():
                yield nm, f64(t), ref
        del xt2, mu2, rs2
    if want("u"):
        a = _chain(get, "xt2", s, p32, R)
        t = get("u")
        if t is not None and t.numel():
            yield ("u", f64(t), lin(f64(a), p64["w1"], p64["b1"])) if a is not None else ("u", None, None)
    if want("hid"):
        u = get("u")
        t = get("hid")
        if t is not None and t.numel():
            yield ("hid", f64(t), R.gate(s["ffn"], f64(u), h, "exact")) if (u is not None and u.numel()) else ("hid", None, None)
    if any(want(n) for n in ("y", "y_inc", "y_row")):
        hd = _chain(get, "hid", s, p32, R)
        yy = get("y")
        if hd is None or xm_i is None or yy is None or not xm_i.numel():
            for nm in ("y", "y_inc", "y_row"):
                if want(nm):
                    yield nm, None, None
        else:
            f2 = lin(f64(hd), p64["w2"], p64["b2"])
            ref = f64(xm_i) + f2
            T = f64(yy)
            if want("y"):
                yield "y", T, ref
            if want("y_inc"):
                yield "y_inc", T - f64(xm_i), f2
            if want("y_row"):
                _, m, r = R.layer_norm(ref, None, None, eps)
                yield "y_row", (T - m[:, None]) * r[:, None], (ref - m[:, None]) * r[:, None]
            del f2, ref, T


def local_unjudged(cand_err, base_errs, b2, binf, tensor):
    """D3 for stage-local judging (each implementation against its own float64 local reference): fails closed when the bound is
    not finite. Fix round 5 (E4, recheck 4 R4-8; replaces fix round 4's count comparison): POSITIONAL -- fails closed when the
    candidate's local reference is not finite at an element where every counting baseline's tensor is finite (no counting
    baseline: at any such element). cand_err / base_errs[i][1]: (e2, einf, nx, pos) with pos = (R non-finite positions, T
    non-finite positions) (errors_nxp / errors_pos; the same flat positions for every implementation); a missing pos with
    nx > 0 fails closed."""
    out = []
    if not (math.isfinite(binf) and math.isfinite(b2)):
        out.append(f"unjudged:{tensor}:bound_nonfinite")
    nx = cand_err[2] if len(cand_err) > 2 else 0
    pos = cand_err[3] if len(cand_err) > 3 else None
    if pos is not None and pos[0].numel():
        rnf = pos[0]
        covered = torch.ones(rnf.numel(), dtype=torch.bool) if base_errs else torch.zeros(rnf.numel(), dtype=torch.bool)
        for _, be in base_errs:
            bp = be[3] if len(be) > 3 else None
            if bp is None:                  # no positions: it cannot be shown that this baseline is non-finite there
                covered[:] = False
                break
            covered &= torch.isin(rnf, bp[1])
        n_bad = int((~covered).sum())
        if n_bad:
            out.append(f"unjudged:{tensor}:R_local_nonfinite_where_baselines_finite:{n_bad}")
    elif nx and pos is None:
        out.append(f"unjudged:{tensor}:R_local_nonfinite_no_positions:{nx}")
    return out


def judge_local(cand_err, base_errs, tensor, n_small=False, group=None, shadows=None, paired=None):
    """A stage-local judgement from errors: cand_err (e2, einf, nx, pos); base_errs [(impl, (e2, einf, nx, pos))] of the
    counting baselines. -> dict(ok, e2, einf, e2b, einfb, bound2, boundinf, reasons, widen, widen_max, single_source) (e2 not
    judged when n_small). Fix round 5: E4 positional fail-closed check, E2 widening guard; part D, M4: group = the entry's
    input group (torch-baseline drop in ILL_CONDITIONED groups). The positional check uses EVERY counting baseline (a dropped
    one too: fewer baselines would cover more positions, i.e. loosen it). shadows (fix round 6, F5): None or [(impl, (e2, einf,
    ...) or None)] -- each shadow's local errors against its OWN local reference (None = missing); never in the bound or in the
    positional check. paired (fix round 6 A5b-3, F14): None or the paired-item callable of f14_scan (F14-scope entries only;
    never in the bound or the positional check); result key "paired" when f14_scan computed anything."""
    e2, einf = cand_err[0], cand_err[1]
    sh = None if shadows is None else [(i, None, None) if e is None else (i, e[0], e[1]) for i, e in shadows]
    errs = [(i, e[0], e[1]) for i, e in base_errs]
    wg = f14_guard(widen_guard(errs, tensor, not n_small, group, shadows=sh), errs, tensor, not n_small, group, paired)   # A5b-3: F14
    kp = wg["keep"]
    e2b = _fmax(base_errs[k][1][0] for k in kp)
    einfb = _fmax(base_errs[k][1][1] for k in kp)
    b2, binf = FACTOR * e2b + E2_ABS, FACTOR * einfb + EINF_ABS
    reasons = local_unjudged(cand_err, base_errs, b2, binf, tensor)
    reasons += wg["reasons"]
    ok = not reasons and einf <= binf and (n_small or e2 <= b2)
    return dict(ok=bool(ok), e2=e2, einf=einf, e2b=e2b, einfb=einfb, bound2=b2, boundinf=binf, reasons=reasons,
                widen=wg["widen"], widen_max=wg["widen_max"], single_source=wg["single_source"], ftz_ref=[],
                shadow=wg["shadow"], **_drop_fields(wg, [e for _, e in base_errs]),
                **({"paired": wg["paired"]} if wg.get("paired") is not None else {}))


def rule_pooled_local(cand, bases, tensor="?", group=None, shadows=None, paired=None):
    """D1 pooled rule (n < SMALL): cand = [(T, R_local)] over POOL_SEEDS runs; bases = {impl: [(T, R_local)] over the runs}. Each
    implementation's runs are concatenated against its OWN local references; e∞ part of the §7 rule as rule_pooled. Fix round 4:
    D3; fix round 5: E4 (positions on the concatenations) and E2 (judge_local). shadows (fix round 6, F5): None or {impl: [(T,
    R_local)] over the runs}; a shadow with fewer than POOL_SEEDS runs or a None item is missing (never a pass). paired (fix round 6
    A5b-3, F14): None or f14_scan's callable, whose items for a member are its paired runs concatenated against each run's own
    local reference (the caller builds them, as the bases here)."""
    S = len(cand)
    if S != POOL_SEEDS or any(len(v) != S for v in bases.values()):
        raise ValueError(f"rule_pooled_local needs {POOL_SEEDS} runs, got {S} / {[len(v) for v in bases.values()]}")
    n = cand[0][1].numel() if cand[0][1] is not None else 0
    if any(T is None or R_ is None or T.shape != R_.shape for T, R_ in cand):
        return dict(ok=False, e2=float("inf"), einf=float("inf"), e2b=0.0, einfb=0.0, bound2=0.0, boundinf=0.0, n=int(n),
                    seeds=S, n_pooled=0, pooled=True, error="missing / mis-shaped run",
                    reasons=[f"unjudged:{tensor}:missing_run"], widen={}, widen_max=[None, None], single_source=[], ftz_ref=[],
                    dropped=[], bound_before_drop=None, shadow=None)
    ce = errors_nxp(_flat_cat([t for t, _ in cand]), _flat_cat([r for _, r in cand]))
    be = [(impl, errors_nxp(_flat_cat([t for t, _ in v]), _flat_cat([r for _, r in v]))) for impl, v in bases.items()]
    se = None
    if shadows is not None:
        se = []
        for impl, v in (shadows.items() if shadows else [("none", [])]):
            ok_v = len(v) == S and all(t is not None and r is not None and t.shape == r.shape for t, r in v)
            se.append((impl, errors_nxp(_flat_cat([t for t, _ in v]), _flat_cat([r for _, r in v])) if ok_v else None))
    j = judge_local(ce, be, tensor, n_small=True, group=group, shadows=se, paired=paired)
    return dict(j, n=int(n), seeds=S, n_pooled=int(sum(r.numel() for _, r in cand)), pooled=True, local=True)


def ratio_of(m, e="einf", b="boundinf"):
    """e / bound of a metrics entry for the worst-ratio reports (fix round 4, D3): inf for an unjudged entry or a non-finite /
    not-a-number ratio (never skipped as NaN)."""
    if any(str(r).startswith("unjudged:") for r in (m.get("reasons") or [])):
        return float("inf")
    try:
        r = m[e] / m[b] if m[b] else (0.0 if m[e] == 0 else float("inf"))
    except (KeyError, TypeError, ZeroDivisionError):
        return 0.0
    return r if r == r else float("inf")


def widen_scan(metrics, path=""):
    """Fix round 5 (E2): the guard's record-level fields over every judged entry inside a compare's metrics (nested):
    {"max": [largest widen, its X, entry], "entries": {entry: [largest widen, X]}, "single_source": {entry: [X, ...]},
    "ftz_ref": {entry: [implementations that used R_ftz]}, "dropped": [[X, entry path, widen], ...] (part D, M4), "shadow":
    {entry: shadow field} (fix round 6, F5; entries with a shadow class), "torch_ln_stats": {impl: {"xt1": status, "xt2":
    status}} (fix round 6, F4; the run's torch statistics, from the first entry that carries them), and (fix round 6 A5b-3, F14;
    only when some entry computed paired items) "paired": {entry: f14_scan field}} (stored in every record that judges anything)."""
    out = {"max": [None, None, None], "entries": {}, "single_source": {}, "ftz_ref": {}, "dropped": [], "shadow": {},
           "torch_ln_stats": None}
    survey = os.environ.get(WIDEN_SURVEY_ENV) == "1"
    if survey:
        out["all"] = {}

    def walk(v, where):
        if not isinstance(v, dict):
            return
        if survey and isinstance(v.get("widen"), dict) and v["widen"]:
            out["all"][where] = dict(v["widen"])
        wm = v.get("widen_max")
        if isinstance(wm, list) and len(wm) == 2 and wm[0] is not None:
            out["entries"][where] = wm
            m = out["max"][0]
            if m is None or not (wm[0] <= m):
                out["max"] = [wm[0], wm[1], where]
        if v.get("single_source"):
            out["single_source"][where] = list(v["single_source"])
        if v.get("ftz_ref"):
            out["ftz_ref"][where] = list(v["ftz_ref"])
        if isinstance(v.get("dropped"), list):
            out["dropped"] += [[d[0], where, d[2]] for d in v["dropped"]]
        if isinstance(v.get("shadow"), dict):
            out["shadow"][where] = v["shadow"]
        if isinstance(v.get("torch_ln_stats"), dict) and out["torch_ln_stats"] is None:
            out["torch_ln_stats"] = v["torch_ln_stats"]
        if isinstance(v.get("paired"), dict):              # fix round 6 A5b-3 (F14)
            out.setdefault("paired", {})[where] = v["paired"]
        for k, x in v.items():
            if k not in ("widen", "widen_max", "single_source", "ftz_ref", "dropped", "shadow", "torch_ln_stats", "paired") \
                    and isinstance(x, dict):
                walk(x, f"{where}/{k}" if where else str(k))
    walk(metrics, path)
    return out


def widen_of(rr):
    """The guard fields of one rule result (for callers that keep their own entry dicts); F14's "paired" only when present."""
    out = {k: rr.get(k) for k in ("widen", "widen_max", "single_source", "ftz_ref", "dropped", "bound_before_drop", "shadow")}
    if rr.get("paired") is not None:
        out["paired"] = rr["paired"]
    return out


# ---------------------------------------------------------------- step 2b (RMSNorm; runs/metal-tfm/step2b/d/design_T.md T1)
RMS_E126 = math.ldexp(1.0, -126)


def _rc(name, d, H, dh, h, ffn, ab, fb, eps, nb, CK, Bs, kv=False):
    """An RMS_GRID cell: _c's dict + norm, and norm_bias only when it is on (S2B-1 (1): nothing is emitted for a field at its
    kind's default). Every RMS harness function reads g.get("norm") and g.get("norm_bias", False)."""
    g = dict(_c(name, d, H, dh, h, ffn, attn_bias=ab, ffn_bias=fb, eps=eps, CK=CK, Bs=Bs, kv_only=kv), norm="rmsnorm")
    if nb:
        g["norm_bias"] = True
    return g


def _rms_grid():
    """RMS_GRID's cells (design_T.md T1.2), built by one listed pure call (class M's right-hand-side rule, S2B-19)."""
    return [
        _rc("rP", 64, 8, 8, 85, "qswiglu", True, True, 1e-5, False, [(22, 1)], [1, 3]),
        _rc("rPb", 64, 8, 8, 85, "qswiglu", True, True, 1e-5, True, [(22, 1)], [3]),
        _rc("rB", 64, 8, 8, 85, "qswiglu", True, True, 1e-3, False, [(14, 1)], [17], kv=True),
        _rc("rodd1", 44, 5, 12, 85, "relu", False, False, 1e-3, True, [(9, 3)], [7]),
        _rc("r13", 13, 1, 4, 7, "swiglu", False, True, 1e-5, True, [(2, 3)], [5]),
        _rc("rsm", 5, 1, 5, 3, "relu", True, True, RMS_E126, False, [(4, 2)], [3]),
        _rc("r7", 7, 1, 7, 5, "qswiglu", True, False, RMS_E126, True, [(3, 1)], [4]),
        _rc("rd4096", 4096, 1, 64, 64, "relu", True, True, 1e-5, False, [(3, 1)], [2]),
        _rc("rd4096b", 4096, 1, 64, 64, "relu", True, True, 1e-3, True, [(3, 1)], [2]),
    ]


def _by_name(cells):
    """{name: cell} of a cell list (a new dict; the cells are not copied)."""
    return {g["name"]: g for g in cells}


RMS_GRID = _rms_grid()
RMS_GRID_BY_NAME = _by_name(RMS_GRID)
RMS_KV_EXTRA = ("rodd1",)          # as KV_ONLY_EXTRA (pin :68): rodd1 also runs kv_only


def rms_cases(names=None, max_B=None):
    """-> [(cell, B, C, K, kv_only)] of RMS_GRID, cases()'s order rule (pin :71-86) over RMS_GRID."""
    out = []
    for g in RMS_GRID:
        if names and g["name"] not in names:
            continue
        for C, K in g["CK"]:
            for B in g["Bs"]:
                if max_B and B > max_B:
                    continue
                kvs = [False]
                if K > 0 and (g["kv_only"] or g["name"] in RMS_KV_EXTRA):
                    kvs = [True] if g["kv_only"] else [False, True]
                for kv in kvs:
                    out.append((g, B, C, K, kv))
    return out


def rms_case_index(g, B, C, K, kv):
    """RMS_GRID's own stable case index (its position in rms_cases() over the whole RMS_GRID); never case_index (pin :297)."""
    for i, (g2, B2, C2, K2, kv2) in enumerate(rms_cases()):
        if g2["name"] == g["name"] and (B2, C2, K2, kv2) == (B, C, K, kv):
            return i
    raise KeyError((g["name"], B, C, K, kv))


RMS_GROUPS = ("gauss/w1", "wiz/w3", "gauss/w1+dyc", "const_rows", "scale_1e3", "scale_1e-3", "offset_1e2", "offset_1e3", "offset_1e4",
              "outlier", "nan", "zero_rows", "scores_1e4", "tiny_rows")
INFO_GROUPS = ("scores_1e4", "tiny_rows")
INFO_CELLS = ("lim_Hdh16384",)
SHADOW_RMS_FORM = "frag"
RMS_EXTRA_GROUPS = ("zero_rows", "tiny_rows")
RMS_TINY_SCALE = math.ldexp(1.0, -70)          # tiny_rows: |x| ~ 2^-70, x^2 ~ 2^-140 (float32 subnormal), x itself normal


def apply_special_rms(group, x, p, shape, B, C, K, gen):
    """Step 2b groups of RMS_GRID only (refused for a layernorm shape). zero_rows: rows 0, 3, 6, ... of x set to exactly zero, +0.0
    in the even columns and -0.0 in the odd ones (both zeros reach the kernels); tiny_rows (information): rows 1, 4, 7, ... scaled by
    RMS_TINY_SCALE. No generator draw beyond the base draw (the stream of the base x / p is the specials' own, draw_input)."""
    if shape.get("norm") != "rmsnorm":
        raise ValueError(f"group {group!r} exists for RMS_GRID (norm rmsnorm) only")
    x, p = x.clone(), {k: (v.clone() if v is not None else None) for k, v in p.items()}
    N, d = x.shape
    if group == "zero_rows":
        idx = torch.arange(0, N, 3)
        x[idx] = 0.0
        if d > 1:
            x[idx, 1::2] = -0.0
    elif group == "tiny_rows":
        idx = torch.arange(1, N, 3)
        x[idx] = (x[idx] * RMS_TINY_SCALE).float().double()
    else:
        raise ValueError(group)
    return x, p, {"nan_sample": None, "large_offset": False, "group": group}


# design_R.md S1 / decisions.md S2B-41: the named statuses of a torch chain's RMS statistic that is NOT kept (no statistic, never a
# derived value, never an exception): "not_bit_identical" (F4's rule, as torch_ln_stats), TORCH_RMS_NO_RSTD (torch._fused_rms_norm
# returned no rstd on the chain's device: torch 2.13 on MPS), TORCH_RMS_RSTD_SHAPE (an rstd without one value per row)
TORCH_RMS_NO_RSTD = "no_rstd"
TORCH_RMS_RSTD_SHAPE = "rstd_misshaped"


def torch_rms_stats(x, fw, p, eps):
    """design_R.md S1 (the RMS twin of torch_ln_stats, F4's rule): the torch chain fw's own RMSNorm statistics. x: the chain's
    input, fw: reference.block_forward(impl "torch") on x, p: its parameters (all on the chain's device, float32).
    torch._fused_rms_norm on (x, ln1) and on (fw["xmid"], ln2), same device, + b when the bias is on. -> (stats, info): stats
    {rs1, rs2} (1-d, the chain's device; no mu, S5) for each norm whose out (+ b) is bit-identical to the chain's xt1 / xt2; info
    {"xt1": "kept" | "not_bit_identical" | TORCH_RMS_NO_RSTD | TORCH_RMS_RSTD_SHAPE | "absent", "xt2": ...}."""
    stats, info = {}, {}
    d = x.shape[1]
    for xin, xt_nm, rs_nm, w, b in ((x, "xt1", "rs1", p.get("ln1_w"), p.get("ln1_b")),
                                    (fw.get("xmid"), "xt2", "rs2", p.get("ln2_w"), p.get("ln2_b"))):
        if xin is None or fw.get(xt_nm) is None:
            info[xt_nm] = "absent"
            continue
        with torch.no_grad():
            o_, r_ = torch._fused_rms_norm(xin.detach(), [d], None if w is None else w.detach(), eps)
            if b is not None:
                o_ = o_ + b.detach()
        if r_ is None:
            info[xt_nm] = TORCH_RMS_NO_RSTD
        elif not torch.is_tensor(r_) or r_.numel() != xin.shape[0]:
            info[xt_nm] = TORCH_RMS_RSTD_SHAPE
        elif _bits_equal(o_, fw[xt_nm]):
            stats[rs_nm] = r_.reshape(-1)
            info[xt_nm] = "kept"
        else:
            info[xt_nm] = "not_bit_identical"
    return stats, info


# design_T.md T2.4 (k), code of record: the exact checks (S5 mu exact, T1.5 (d) zero rows) with counts (S2B-24 P3-3)
RMS_MU_NAMES = ("mu1", "mu2")
RMS_ZERO_RS1_BITS = {1e-05: 1134435624, 0.001: 1107098482, 1.1754943508222875e-38: 1593835520}   # T1.5 (c): RN(rsqrt(eps32))


def zero_rows_expect(x, p, shape):
    """T1.5 (c)'s registered values at the zero rows of LN1's input: rows 0, 3, 6, ... of the run's own x (T1.5 (b)); every one
    must be exactly +-0 in float32, else ValueError (a harness defect, T2.4 (j))."""
    x32 = x.float()
    rows = torch.arange(0, x32.shape[0], 3)
    if bool((x32[rows].contiguous().view(torch.int32) & 0x7FFFFFFF).any()):
        raise ValueError("zero_rows: a selected row of x is not exactly zero")
    rs_bits = RMS_ZERO_RS1_BITS[shape["eps"]]
    rs32 = torch.tensor([rs_bits], dtype=torch.int32).view(torch.float32)
    xt = (x32[rows] * rs32) * p["ln1_w"].float()               # CPU float32, one operation per step (as T4 (d))
    if p.get("ln1_b") is not None:
        xt = xt + p["ln1_b"].float()
    return {"n": int(x32.shape[0]), "rows": rows, "rs1_bits": int(rs_bits), "xt1_bits": xt.contiguous().view(torch.int32)}


def mu_exact_counts(saveds):
    """S5 over the saved dicts of run 0 and of the pooled runs examined: per mu name [elements checked, elements whose int32 view
    is not 0, runs without the tensor]."""
    out = {"runs": len(saveds)}
    for nm in RMS_MU_NAMES:
        n = bad = miss = 0
        for sv in saveds:
            t = sv.get(nm)
            if t is None:
                miss += 1
                continue
            v = t.detach().cpu().contiguous().view(torch.int32)
            n += v.numel()
            bad += int((v != 0).sum())
        out[nm] = [n, bad, miss]
    return out


def zero_rows_counts(pairs):
    """T1.5 (d) over [(saved, Rf["_zero_rows"])] of run 0 and the pooled runs examined: zero rows checked, and per tensor
    [positions compared, mismatches, positions missing (tensor absent or of another shape)]."""
    out = {"runs": len(pairs), "rows": 0, "mu1": [0, 0, 0], "rs1": [0, 0, 0], "xt1": [0, 0, 0]}
    for sv, z in pairs:
        rows = z["rows"]
        k = int(rows.numel())
        out["rows"] += k
        exp = {"mu1": torch.zeros(k, dtype=torch.int32), "rs1": torch.full((k,), z["rs1_bits"], dtype=torch.int32),
               "xt1": z["xt1_bits"]}
        for nm, e in exp.items():
            t = sv.get(nm)
            if t is None or t.shape[0] != z["n"] or tuple(t.shape[1:]) != tuple(e.shape[1:]):
                out[nm][2] += e.numel()
                continue
            got = t.detach().cpu().contiguous()[rows].view(torch.int32)
            out[nm][0] += e.numel()
            out[nm][1] += int((got != e).sum())
    return out


def _chain_rms(get, nm, s, p32, R):
    """_chain under rmsnorm (design_R.md S8; _chain dispatches here): i's float32 tensor nm; when the implementation did not save
    it, the float32 value it consumed, recomputed from its own saved neighbours: xt2 = fl(fl(xmid rs2) w), then fl(. + b) when the
    bias is on (mu2 is not read; the kernels' backward x~ recompute, design_K.md K7.1); hid from u as _chain; else None."""
    t = get(nm)
    if t is not None and (not torch.is_tensor(t) or t.numel() or nm in ("lse",)):
        return t
    if nm == "xt2":
        xm, r = get("xmid"), get("rs2")
        if xm is None or r is None or not xm.numel():
            return None
        xm = xm.detach().cpu().float()
        v = xm * r.detach().cpu().float()[:, None]
        if p32["ln2_w"] is not None:
            v = v * p32["ln2_w"]
        if p32["ln2_b"] is not None:
            v = v + p32["ln2_b"]
        return v
    if nm == "hid":
        u = get("u")
        if u is None or not u.numel():
            return None
        return R.gate(s["ffn"], u.detach().cpu().float(), s["h"], "f32")
    return None


def local_pairs_rms(get, inp, names=None):
    """local_pairs under rmsnorm (local_pairs dispatches here; design_R.md S6, S7): the same stages and EXTRA_CHECKS, except that
    LN2's stage references are reference.rms_norm "plain" on f64(xmid_i) (rs2, xt2; mu2 is not yielded: S5, the exact check) and
    xt2 is recomputed by _chain_rms (S8). xmid_row / y_row keep the float64 LayerNorm statistics of the local reference row (S6)."""
    R = load_reference()
    s = R.shape_of(inp["shape"])
    H, dh, h, E, eps = s["H"], s["dh"], s["h"], s["E"], s["eps"]
    B, C, K, kv = inp["B"], inp["C"], inp["K"], inp["kv"]
    want = (lambda nm: True) if names is None else (lambda nm: nm in names)
    x64 = inp["x"].detach().cpu().to(torch.float64)
    p64 = {k: (v.detach().cpu().to(torch.float64) if v is not None else None) for k, v in inp["p"].items()}
    p32 = {k: (v.float() if v is not None else None) for k, v in p64.items()}
    xq = x64[B * C:] if kv else x64
    f64 = lambda t: t.detach().cpu().to(torch.float64)  # noqa: E731
    lin = lambda a, w, b: torch.nn.functional.linear(a, w, b)  # noqa: E731
    qkv = get("qkv")
    if want("o") or want("lse"):
        if qkv is None or not qkv.numel():
            for nm in ("o", "lse"):
                if want(nm):
                    yield nm, None, None
        else:
            o, lse, _ = R._attention(f64(qkv), B, C, K, H, dh, E, "exact", kv, False, None, False)
            for nm, ref in (("o", o), ("lse", lse)):
                t = get(nm)
                if want(nm) and t is not None and t.dim() != 4:
                    yield nm, f64(t), ref
            del o, lse
    o_i, xm_i = get("o"), get("xmid")
    if any(want(n) for n in ("xmid", "xmid_inc", "xmid_row")):
        if o_i is None or xm_i is None or not o_i.numel():
            for nm in ("xmid", "xmid_inc", "xmid_row"):
                if want(nm):
                    yield nm, None, None
        else:
            pr = lin(f64(o_i), p64["w_proj"], p64["b_proj"])
            ref = xq + pr
            T = f64(xm_i)
            if want("xmid"):
                yield "xmid", T, ref
            if want("xmid_inc"):
                yield "xmid_inc", T - xq, pr
            if want("xmid_row"):
                _, m, r = R.layer_norm(ref, None, None, eps)
                yield "xmid_row", (T - m[:, None]) * r[:, None], (ref - m[:, None]) * r[:, None]
            del pr, ref, T
    if any(want(n) for n in ("rs2", "xt2")) and xm_i is not None and xm_i.numel():
        xt2, _, rs2 = R.rms_norm(f64(xm_i), p64["ln2_w"], p64["ln2_b"], eps, form="plain")
        for nm, ref in (("rs2", rs2), ("xt2", xt2)):
            t = get(nm)
            if want(nm) and t is not None and t.numel():
                yield nm, f64(t), ref
        del xt2, rs2
    if want("u"):
        a = _chain_rms(get, "xt2", s, p32, R)
        t = get("u")
        if t is not None and t.numel():
            yield ("u", f64(t), lin(f64(a), p64["w1"], p64["b1"])) if a is not None else ("u", None, None)
    if want("hid"):
        u = get("u")
        t = get("hid")
        if t is not None and t.numel():
            yield ("hid", f64(t), R.gate(s["ffn"], f64(u), h, "exact")) if (u is not None and u.numel()) else ("hid", None, None)
    if any(want(n) for n in ("y", "y_inc", "y_row")):
        hd = _chain_rms(get, "hid", s, p32, R)
        yy = get("y")
        if hd is None or xm_i is None or yy is None or not xm_i.numel():
            for nm in ("y", "y_inc", "y_row"):
                if want(nm):
                    yield nm, None, None
        else:
            f2 = lin(f64(hd), p64["w2"], p64["b2"])
            ref = f64(xm_i) + f2
            T = f64(yy)
            if want("y"):
                yield "y", T, ref
            if want("y_inc"):
                yield "y_inc", T - f64(xm_i), f2
            if want("y_row"):
                _, m, r = R.layer_norm(ref, None, None, eps)
                yield "y_row", (T - m[:, None]) * r[:, None], (ref - m[:, None]) * r[:, None]
            del f2, ref, T
