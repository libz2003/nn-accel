"""Metal source generation for the block (DESIGN-metal.md §3.7, §6.1).

generate(shape, tuning, n_max) -> str: one source per (BlockShape compile part, Tuning, n_max):
    #include / using / #pragma METAL fp contract(off|fast)
    // NNX_CONST_BEGIN ... // NNX_CONST_END       the constant block: every size and tuning value, NNX_ prefixed
    // NNX_GATE_BEGIN <kind> sha256=<hex> ... // NNX_GATE_END   (qswiglu / rswiglu only) the gate helpers, verbatim from
                                                 qsilu.py / rsilu.py _METAL_SRC
    gates.metal.in helpers (relu / silu)
    the kernel instances (templates/*.metal.in with @P@ = instance prefix, @K@ = kernel name, @B@ = binding number,
    //@if FLAG / //@else / //@endif sections; FLAG may be !FLAG or FLAG && FLAG)
generate_ex(...) -> Generated: the source plus a manifest (constants with their origin, kernels with bindings, flags,
threadgroup arrays and threads) for the planner and the lint test.

Forward kernels (step 1): F1 ln_mm | row_stats + mm_rows(LN on load); F2 attn_fwd | attn_stream_fwd; F3 ffn (fused ff2, or
+ F4 ff2_res / mm_rows) | the tiled FFN chain mm_rows(proj + residual), row_stats, mm_rows(LN on load + ff1 + gate),
mm_rows(ff2 + residual); the stub kernel (debug.stub, §9.3).
Backward kernels (step 2): G1 bwd_ffn | bwd_mm + ln_bwd_rows chain; G2 (attn_bwd.py); G3 bwd_qkv | bwd_mm + ln_bwd_rows; colsum
level 1 / 2 (colsum.mode two_dispatch, or wgrad.mode mm); the grouped weight-gradient kernel nnx_wgrad + nnx_wgrad_red
(wgrad.mode kernel; template wgrad.metal.in, runtime array wi = WI_NAMES).
"""

import dataclasses
import hashlib
import os
import re

from . import config as CF
from . import hw
from . import limits as LM

ZERO, ONE, TWO = 0, 1, 2
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(HERE, "templates")
GEN_VERSION = "nnx-metal-gen-1"

# the runtime-parameter array (constant long* rp): names in order; index = position (§3.7)
RP_NAMES = ("N", "SEGA", "GA", "KV", "B", "C", "K", "ROFF", "NQB", "R0", "W0", "Q0", "R1", "W1", "Q1")
# R0 / W0 / Q0, R1 / W1 / Q1 (step 2, colsum): rows, columns and chunk count of the two partial-sum segments of one dispatch
# the wgrad kernel's runtime array (constant long* wi, step 2): RC = rows of the G1 sub-problems (N, or B*K kv_only), N = rows of
# dWqkv, RWC / RWN = rows per segment, SC / SN = segment counts, R_s / Q_s = rows and chunk count of the 1-D partial-sum
# segment s (colsum.mode = in_wgrad; 0 when absent)
WI_NAMES = ("RC", "N", "RWC", "RWN", "SC", "SN", "R0", "Q0", "R1", "Q1", "R2", "Q2", "R3", "Q3", "R4", "Q4")
WG_MAX_SEGS = sum(ONE for n in WI_NAMES if n[ZERO] == "R" and n[ONE:].isdigit())     # 1-D segments the wi array describes

# debug.mutation names (T15e) -> template flag. The spec's names (reference.MUTATIONS) and the step-1 part-1 names (aliases).
MUTATIONS = {
    "cand_no_self": "MUT_CAND_NO_SELF",
    "cand_sees_cands": "MUT_CAND_SEES_CANDS",
    "var_unbiased": "MUT_VAR_D_MINUS_1",
    "no_eps": "MUT_NO_EPS",
    "var_e_x2": "MUT_NAIVE_VAR",
    "swap_ac": "MUT_SWAP_AC",
    "skip_last_row_group": "MUT_SKIP_LAST_GROUP",
    "pad_nonzero": "MUT_PAD_NONZERO",
    "var_d_minus_1": "MUT_VAR_D_MINUS_1",
    "naive_var": "MUT_NAIVE_VAR",
    "skip_last_group": "MUT_SKIP_LAST_GROUP",
    # step 2 (backward; T16f). The kernels of this module implement the LN / gate / colsum / row-group ones; bwd_no_D,
    # attn_bwd_no_cand_q and attn_bwd_no_self_dk live in the attention-backward kernels (attn_bwd.py), which read
    # tuning.debug.mutation themselves (their flags are not used by the templates here).
    "ln_bwd_no_mean_gx": "MUT_LN_BWD_NO_MEAN_GX",
    "ln_bwd_no_mean_g": "MUT_LN_BWD_NO_MEAN_G",
    "gate_bwd_swap_ac": "MUT_GATE_BWD_SWAP_AC",
    "colsum_drop_last": "MUT_COLSUM_DROP_LAST",
    "bwd_drop_last_rowgroup": "MUT_BWD_SKIP_LAST",
    "bwd_no_D": "MUT_ATTN_BWD_NO_D",
    "attn_bwd_no_cand_q": "MUT_ATTN_BWD_NO_CAND_Q",
    "attn_bwd_no_self_dk": "MUT_ATTN_BWD_NO_SELF_DK",
    # fix round 2 (recheck R2, mutation m2): the wgrad kernel's on-load x~ (BM == 1: save.ln_out = recompute and
    # wgrad.ln_on_load) as (x r - mu r) lnw + lnb instead of ((x - mu) r) lnw + lnb (algebraically equal; cancels at a
    # large offset). Acts only with wgrad.mode = kernel and that on-load path (a no-op elsewhere; T16f path "recomp").
    "ln_onload_cancel": "MUT_LN_ONLOAD_CANCEL",
    # step 2 fix round 4 (decision D1, the teeth of T16c's relu-convention check): the relu backward with derivative 1 at
    # u >= 0 (u = +-0 included) instead of u > 0 (gates.metal.in, GRELU nnx_gate_bwd). A test-only contract mutation like the
    # others: with debug.mutation unset the generated source is unchanged.
    "relu_der_ge": "MUT_RELU_DER_GE",
    # step 2b (RMSNorm, decisions S2B-3 A6): the RMS mutations (config.NORM_RMS_MUTATIONS). Their flags occur only inside the
    # templates' RMS branches; validate refuses them under layernorm and the LayerNorm ones (config.NORM_LN_ONLY_MUTATIONS)
    # under rmsnorm.
    "rms_sub_mean": "MUT_RMS_SUB_MEAN",
    "rms_d_minus_1": "MUT_RMS_D_MINUS_1",
    "rms_no_eps": "MUT_RMS_NO_EPS",
    "rms_eps_outside": "MUT_RMS_EPS_OUT",
    "rms_bias_dropped": "MUT_RMS_BIAS_DROP",
    "rms_bias_added": "MUT_RMS_BIAS_ADD",
    "rms_bwd_mean_g": "MUT_RMS_BWD_MEAN_G",
    "rms_bwd_no_mean_gxh": "MUT_RMS_BWD_NO_MEAN_GX",
    "rms_onload_no_gain": "MUT_RMS_ONLOAD_NO_GAIN",
}
# step 3 (runs/metal-tfm/step3/decisions.md S3-3 B6): the blocked sum's mutants (names = config.BLOCK_MUTATION_NAMES). A new
# dict: MUTATIONS above is unchanged. Their flags reach only the instances with a blocked site (_block_flags) and occur only
# inside the BLK branches of mm_rows.metal.in / bwd_mm.metal.in; validate refuses them on a plan without a blocked site.
BLOCK_MUTATIONS = {
    "blk_drop_one": "MUT_BLK_DROP_ONE",          # r_2 (the first block chained from +0) is not added to S
    "blk_start_each": "MUT_BLK_START_EACH",      # every block's chain starts from the start value (mm_rows: the bias tile)
    "blk_overlap": "MUT_BLK_OVERLAP",            # block 1's last 8 columns also start block 2 (one tile in two blocks)
    "blk_none": "MUT_BLK_NONE",                  # block 1's last 8 columns enter no block (block 1 ends one tile early)
    "blk_drop_last": "MUT_BLK_DROP_LAST",        # the last block (j >= 2) is not added to S
}

_TEMPLATES = {}


def template(name):
    """The text of templates/<name>.metal.in (cached)."""
    if name not in _TEMPLATES:
        with open(os.path.join(TEMPLATE_DIR, name + ".metal.in"), encoding="utf-8") as f:
            _TEMPLATES[name] = f.read()
    return _TEMPLATES[name]


def templates_sha256():
    """sha256 over gen.py and every template (part of the tuning-cache key, §3.8)."""
    h = hashlib.sha256()
    with open(os.path.abspath(__file__), "rb") as f:
        h.update(f.read())
    for fn in sorted(os.listdir(TEMPLATE_DIR)):
        if fn.endswith(".metal.in"):
            h.update(fn.encode())
            with open(os.path.join(TEMPLATE_DIR, fn), "rb") as f:
                h.update(f.read())
    return h.hexdigest()


# ================================================================ gate extraction (§6.1)
_GATE_MARKS = {
    "qswiglu": ("qsilu", "constant float QA", "#define QS_KERNELS"),
    "rswiglu": ("rsilu", "constant float N1", "#define RS_KERNELS"),
}


def gate_section(kind):
    """(text, sha256) of the gate helpers taken verbatim from qsilu.py / rsilu.py's _METAL_SRC (from the constant line to the
    kernel macro, exclusive), or (None, None) for relu / swiglu. Raises if the markers are not found."""
    if kind not in _GATE_MARKS:
        return None, None
    from .. import model as MD
    mod = MD.qsilu_module() if kind == "qswiglu" else MD.rsilu_module()
    src = mod._METAL_SRC
    _, begin, end = _GATE_MARKS[kind]
    i, j = src.find(begin), src.find(end)
    if i < ZERO or j < ZERO or j < i:
        raise RuntimeError(f"gate extraction: markers {begin!r} .. {end!r} not found in {mod.__name__}._METAL_SRC")
    text = src[i:j]
    return text, hashlib.sha256(text.encode()).hexdigest()


# ================================================================ template instantiation
_IF = re.compile(r"^\s*//@(if|else|endif)\b\s*(.*)$")


def _cond(expr, flags):
    out = True
    for part in expr.split("&&"):
        p = part.strip()
        neg = p.startswith("!")
        name = p[ONE:].strip() if neg else p
        v = bool(flags.get(name, False))
        out = out and (not v if neg else v)
    return out


def instantiate(text, prefix, kname, flags):
    """Template text -> (code, binding names in order). @P@ -> prefix, @K@ -> kernel name, @B@ -> 0, 1, 2, ... in order."""
    out, stack = [], []
    for line in text.splitlines():
        m = _IF.match(line)
        if m:
            kw, expr = m.group(ONE), m.group(TWO)
            if kw == "if":
                parent = all(s[ZERO] for s in stack)
                stack.append([parent and _cond(expr, flags), parent and not _cond(expr, flags)])
            elif kw == "else":
                stack[-ONE][ZERO] = stack[-ONE][ONE]
            else:
                stack.pop()
            continue
        if stack and not all(s[ZERO] for s in stack):
            continue
        out.append(line)
    if stack:
        raise ValueError("template: unbalanced //@if")
    code = "\n".join(out) + "\n"
    code = code.replace("@P@", prefix).replace("@K@", kname)
    parts = code.split("@B@")
    res = [parts[ZERO]]
    for k, p in enumerate(parts[ONE:]):
        res.append(str(k))
        res.append(p)
    code = "".join(res)
    names = re.findall(r"([A-Za-z_][A-Za-z_0-9]*)\s*\[\[buffer\([0-9]+\)\]\]", code)
    if len(names) != len(parts) - ONE:
        raise ValueError(f"template {kname}: @B@ placeholders that are not parameter bindings")
    return code, names


# ================================================================ the kernels of a plan
@dataclasses.dataclass
class KernelInfo:
    name: str
    template: str
    prefix: str
    flags: dict
    bindings: list = dataclasses.field(default_factory=list)
    tg_arrays: list = dataclasses.field(default_factory=list)   # [(name, floats)] as the template declares them (§3.3)
    threads: int = ZERO                                            # threads per threadgroup
    role: str = ""                                                 # f1_fast / f1_mm / row_stats / f2 / f3 / f4 / proj / ff1 / ff2 / stub
    variant: str = ""                                              # tr / inf / ""
    consts: dict = dataclasses.field(default_factory=dict)        # instance constants (name without prefix -> value)
    origins: dict = dataclasses.field(default_factory=dict)       # instance constant -> origin string (lint, §8.1)
    group: str = ""                                                # the Tuning group of its tiles


@dataclasses.dataclass
class Generated:
    source: str
    sha256: str
    kernels: dict
    constants: list          # [dict(name, ctype, value, origin)]
    gate: tuple              # (kind, text, sha256) or (kind, None, None)
    flags: dict              # {"paths": {...}, "path_f1": ...}


def _mut_flags(tun):
    m = tun.debug.mutation
    if not m:
        return {}
    if m in BLOCK_MUTATIONS:                     # step 3: a blocked-sum mutant reaches the blocked instances only (_block_flags)
        return {}
    if m not in MUTATIONS:
        raise ValueError(f"debug.mutation {m!r} is not implemented; known: {sorted(MUTATIONS)}")
    return {MUTATIONS[m]: True}


def _norm_flags(shape):
    """Step 2b (S2B-2): the template flags of the norm kind; {} for layernorm, so no default flag dict or source changes.
    RMS = rmsnorm; NOLNB = rmsnorm without bias (no kernel binds or reads lnb / lnb1 / lnb2)."""
    if not CF.is_rms(shape):
        return {}
    return {"RMS": True, "NOLNB": not shape.norm_bias}


# step 3 (decisions S3-1 (2), (5), S3-3 B6): a blocked instance's flags, its tiles, the origin of its constant <prefix>_BLK
_BLK_ORIGIN = "derived: config.site_block (tuning.mm_block, mm_block_thr, mm_block_auto; the site's contraction length K)"


def _block_flags(tun):
    """The flags of an instance with a blocked site: BLK, and a blocked-sum mutant's flag (BLOCK_MUTATIONS) when it is set."""
    m = tun.debug.mutation
    return {"BLK": True, **({BLOCK_MUTATIONS[m]: True} if m in BLOCK_MUTATIONS else {})}


def _blocked_tiles(t, name):
    """The tiles config.block_row_tiles / block_bwd_tiles derived for a blocked instance; None (no tiles hold the second
    accumulator set) raises as an unfit Tuning does (validate refuses such a plan first: config.block_fit)."""
    if t is None:
        raise ValueError(f"{name}: no tiles of the shared fields hold the blocked sum's second accumulator set")
    return t


def _row_consts(t, grp, K, NO, QC, kname, noname, g=ONE):
    """Instance constants of a row kernel (ln_mm / mm_rows / ffn) with tiles t (Tuning group grp), reduction K, outputs NO."""
    tr, tc = t.rows // hw.MMA, t.cols // hw.MMA
    grid = CF.sg_grid(t.sg, tr, tc)
    if grid is None:
        raise ValueError(f"{grp}: sg {t.sg} does not tile {tr} x {tc}")
    sgr, sgc, ra, ca = grid
    c = {"M": t.rows, "NT": t.cols, "KC": t.kc, "SG": t.sg, "NTHR": t.sg * hw.SIMD, "K": K, "KP": CF.pad(K), "NO": NO,
         "NB": CF.cdiv(NO, t.cols), "SGC": sgc, "RA": ra, "CA": ca, "QC": QC, "DIRECT": True, "STAGE": bool(t.stage_w),
         "G": g, "GE": g}
    o = {"M": f"tuning.{grp}.rows", "NT": f"tuning.{grp}.cols", "KC": f"tuning.{grp}.kc", "SG": f"tuning.{grp}.sg",
         "STAGE": f"tuning.{grp}.stage_w", "NTHR": f"derived: tuning.{grp}.sg * hw.SIMD",
         "K": f"{kname} (reduction length)", "KP": "derived: pad8(K)", "NO": f"{noname} (output columns)",
         "NB": "derived: ceil(NO / NT) column blocks", "SGC": "derived: config.sg_grid(sg, M / 8, NT / 8)",
         "RA": "derived: config.sg_grid(sg, M / 8, NT / 8)", "CA": "derived: config.sg_grid(sg, M / 8, NT / 8)",
         "QC": "derived: E (q columns zeroed in a kv_only context row)" if QC else "derived: 0 (no q columns)",
         "DIRECT": "derived: interior tiles stored straight to device memory",
         "G": "derived: gate columns per output (shape.ffn: 2 gated, 1 relu / no gate)",
         "GE": "derived: epilogue tiles per output tile (= G)"}
    return c, o


def _mm_rows(name, prefix, grp, t, shape, run_k, K, NO, kname, noname, flags, role, variant="", g=ONE, QC=ZERO):
    # step 3 (decisions S3-1 (2)-(5)): the instance's resolved block length (0 = the one chain); the thread-group F4 (grp ff2)
    # never gets one. A blocked instance: the BLK flag, its own tiles (config.block_row_tiles), the constant <prefix>_BLK.
    blk = CF.site_block(TUN_CTX[ZERO], K) if grp == "mm_rows" else ZERO
    if blk:
        t = _blocked_tiles(CF.block_row_tiles(t, g, TUN_CTX[ZERO]), name)
        flags = dict(flags, **_block_flags(TUN_CTX[ZERO]))
    c, o = _row_consts(t, grp, K, NO, QC, kname, noname, g)
    if blk:
        c["BLK"], o["BLK"] = blk, _BLK_ORIGIN
        if t.cols != TUN_CTX[ZERO].mm_rows.cols:
            o["NT"] = "derived: config.block_row_tiles (a blocked instance: tuning.mm_rows.cols shrunk to hold the second set)"
    if grp == "mm_rows":
        arrs = CF.kernel_arrays("mm_rows", shape, run_k, TUN_CTX[ZERO],
                                {"g": g, "ln_on_load": bool(flags.get("LNL")), "stage_w": bool(t.stage_w)})
    else:   # F4 ff2_res: the mm_rows template with the ff2 tiles
        arrs = CF.kernel_arrays(grp, shape, run_k, TUN_CTX[ZERO])
    if blk:
        arrs = CF.kernel_arrays("mm_rows", shape, run_k, dataclasses.replace(TUN_CTX[ZERO], mm_rows=t),
                                {"g": g, "ln_on_load": bool(flags.get("LNL")), "stage_w": bool(t.stage_w)})
    return KernelInfo(name=name, template="mm_rows", prefix=prefix, flags=dict(flags, STAGE=bool(t.stage_w)), tg_arrays=arrs,
                      threads=c["NTHR"], role=role, variant=variant, consts=c, origins=o, group=grp)


def _f4(shape, tun, run_k, fl4):
    """F4 ff2 + residual (fast path): the mm_rows template with the ff2 tiles, or (ff2.reg_form) the register form ff2_reg."""
    t = tun.ff2
    if not t.reg_form:
        return _mm_rows("nnx_ff2_res", "NNX_F4", "ff2", t, shape, run_k, shape.h, shape.d, "shape.h", "shape.d", fl4, "f4")
    ra, ct = CF.reg_layout(t)
    c = {"M": t.rows, "SG": t.sg, "NTHR": t.sg * hw.SIMD, "RA": ra, "RS": ra * hw.MMA, "CT": ct, "K": shape.h,
         "KT": shape.hp // hw.MMA, "NO": shape.d, "NB": CF.cdiv(shape.d, t.cols), "FSIMD": tun.frag_store == "simd"}
    o = {"M": "tuning.ff2.rows", "SG": "tuning.ff2.sg", "NTHR": "derived: tuning.ff2.sg * hw.SIMD",
         "RA": "derived: ff2.rows / (8 ff2.sg) row tiles per simdgroup", "RS": "derived: 8 RA rows per simdgroup",
         "CT": "derived: tuning.ff2.cols / 8 column tiles per block", "K": "shape.h (reduction length)",
         "KT": "derived: pad8(h) / 8", "NO": "shape.d (output columns)", "NB": "derived: ceil(d / ff2.cols) column blocks",
         "FSIMD": "tuning.frag_store (simd: simdgroup_store; pk2: packed_float2 per lane)"}
    return KernelInfo(name="nnx_ff2_res", template="ff2_reg", prefix="NNX_F4R", flags=dict(fl4), tg_arrays=[],
                      threads=c["NTHR"], role="f4", consts=c, origins=o, group="ff2")


def _row_stats(shape, tun, mut):
    rs = tun.row_stats
    c = {"ROWS": rs.rows, "SG": rs.sg, "NTHR": rs.sg * hw.SIMD, "K": shape.d}
    o = {"ROWS": "tuning.row_stats.rows", "SG": "tuning.row_stats.sg", "NTHR": "derived: tuning.row_stats.sg * hw.SIMD",
         "K": "shape.d (row length)"}
    return KernelInfo(name="nnx_row_stats", template="row_stats", prefix="NNX_RS", flags=dict(mut), tg_arrays=[],
                      threads=c["NTHR"], role="row_stats", consts=c, origins=o, group="row_stats")


TUN_CTX = [None]   # the Tuning of the kernel set being built (kernel_arrays needs it; set by kernel_set)


def kernel_set(shape, n_max, c_pad, tun, paths):
    """The kernel instances of one source for the forward paths `paths` ({kernel: fast|tiled}, config.paths)."""
    TUN_CTX[ZERO] = tun
    mut = _mut_flags(tun)
    mut = {**mut, **_norm_flags(shape)}          # step 2b: the norm kind's flags reach every kernel's flags (S2B-2)
    run_k = CF.RunShape(B=ONE, C=c_pad, K=ZERO, n_max=max(n_max, c_pad))
    xt = tun.save.ln_out == "save"
    sh = tun.save.hid == "save"
    ks = []
    have_rs = False
    # ---- F1: LN1 + qkv
    base1 = {"BIAS": shape.attn_bias, **mut}
    if paths["ln_mm"] == "fast" and tun.ln_mm.reg_form:
        t = tun.ln_mm
        ra, ct = CF.reg_layout(t)
        c = {"M": t.rows, "SG": t.sg, "NTHR": t.sg * hw.SIMD, "RA": ra, "RS": ra * hw.MMA, "DT": shape.dp // hw.MMA, "CT": ct,
             "NO": shape.n_qkv, "NB": CF.cdiv(shape.n_qkv, t.cols), "QC": shape.E, "CS": t.col_split,
             "FSIMD": tun.frag_store == "simd"}
        o = {"M": "tuning.ln_mm.rows", "SG": "tuning.ln_mm.sg", "NTHR": "derived: tuning.ln_mm.sg * hw.SIMD",
             "RA": "derived: ln_mm.rows / (8 ln_mm.sg) row tiles per simdgroup", "RS": "derived: 8 RA rows per simdgroup",
             "DT": "derived: pad8(d) / 8", "CT": "derived: tuning.ln_mm.cols / 8 column tiles per pass",
             "NO": "derived: 3 * E (output columns)", "NB": "derived: ceil(NO / ln_mm.cols) column blocks",
             "QC": "derived: E (q columns zeroed in a kv_only context row)", "CS": "tuning.ln_mm.col_split",
             "FSIMD": "tuning.frag_store (simd: simdgroup_store; pk2: packed_float2 per lane)"}
        for var, fl in (("tr", {"STATS": True, "XT": xt}), ("inf", {"STATS": False, "XT": False})):
            ks.append(KernelInfo(name=f"nnx_ln_mm_{var}", template="ln_mm_reg", prefix="NNX_LNR", flags={**base1, **fl},
                                 tg_arrays=[], threads=c["NTHR"], role="f1_fast", variant=var, consts=c, origins=o,
                                 group="ln_mm"))
    elif paths["ln_mm"] == "fast":
        c, o = _row_consts(tun.ln_mm, "ln_mm", shape.d, shape.n_qkv, shape.E, "shape.d", "derived: 3 * E")
        c["CS"], o["CS"] = tun.ln_mm.col_split, "tuning.ln_mm.col_split"
        for var, fl in (("tr", {"STATS": True, "XT": xt}), ("inf", {"STATS": False, "XT": False})):
            ks.append(KernelInfo(name=f"nnx_ln_mm_{var}", template="ln_mm", prefix="NNX_LNMM",
                                 flags={**base1, **fl, "STAGE": bool(tun.ln_mm.stage_w)},
                                 tg_arrays=CF.kernel_arrays("ln_mm", shape, run_k, tun), threads=c["NTHR"], role="f1_fast",
                                 variant=var, consts=c, origins=o, group="ln_mm"))
    else:
        ks.append(_row_stats(shape, tun, mut))
        have_rs = True
        for var, fl in (("tr", {"XT": xt}), ("inf", {"XT": False})):
            ks.append(_mm_rows(f"nnx_mm_rows_qkv_{var}", "NNX_MMQ", "mm_rows", tun.mm_rows, shape, run_k, shape.d,
                               shape.n_qkv, "shape.d", "derived: 3 * E", {**base1, **fl, "LNL": True}, "f1_mm", var,
                               QC=shape.E))
    # ---- F2: attention
    if paths["attn_fwd"] == "fast":
        a = tun.attn
        lanes = CF.attn_lanes(tun, shape)
        Hg = min(a.heads, shape.H)
        npd = CF.pad(n_max)
        c = {"S": a.samples, "HG": Hg, "LANES": lanes, "DHL": CF.cdiv(shape.dh, lanes), "NP": npd, "CP": CF.pad(c_pad),
             "NTHR": a.samples * npd * Hg * lanes}
        o = {"S": "tuning.attn.samples", "HG": "tuning.attn.heads (at most H)", "LANES": "tuning.attn.lanes (0: from attn.regs)",
             "DHL": "derived: ceil(dh / lanes)", "NP": "derived: pad8(run.n_max)", "CP": "derived: pad8(run.C) (planned C)",
             "NTHR": "derived: S * NP * HG * LANES"}
        acc_tg = CF.attn_acc(tun, shape, False) == "tg"
        for var, fl in (("tr", {"LSE": True}), ("inf", {"LSE": False})):
            ks.append(KernelInfo(name=f"nnx_attn_fwd_{var}", template="attn_fwd", prefix="NNX_ATT",
                                 flags={**mut, **fl, "ACCTG": acc_tg},
                                 tg_arrays=CF.kernel_arrays("attn_fwd", shape, run_k, tun), threads=c["NTHR"], role="f2",
                                 variant=var, consts=c, origins=o, group="attn"))
    else:
        st = tun.attn_stream
        sc = CF.stream_cfg(shape, tun)
        c = {"QB": st.qblock, "HS": sc["Hs"], "KB": st.kblock, "LANES": sc["lanes"], "DHL": sc["dhl"], "NTHR": sc["threads"]}
        o = {"QB": "tuning.attn_stream.qblock", "HS": "tuning.attn_stream.heads (at most H)", "KB": "tuning.attn_stream.kblock",
             "LANES": "tuning.attn.lanes (0: from attn.regs)", "DHL": "derived: ceil(dh / lanes)",
             "NTHR": "derived: QB * HS * LANES"}
        for var, fl in (("tr", {"LSE": True}), ("inf", {"LSE": False})):
            ks.append(KernelInfo(name=f"nnx_attn_stream_fwd_{var}", template="attn_stream_fwd", prefix="NNX_ATS",
                                 flags={**mut, **fl, "ACCTG": sc["acc_tg"], "KVST": sc["kv_staged"]},
                                 tg_arrays=CF.kernel_arrays("attn_stream", shape, run_k, tun), threads=c["NTHR"], role="f2s",
                                 variant=var, consts=c, origins=o, group="attn_stream"))
    # ---- F3 (+ F4): proj + residual + LN2 + ff1 + gate (+ ff2 + residual)
    g = shape.g
    if paths["ffn"] == "fast" and tun.ffn.reg_form:
        t = tun.ffn
        fuse = bool(t.fuse_ff2)
        ra, ct = CF.ffn_reg_layout(shape, t)
        dt, ht = shape.dp // hw.MMA, shape.hp // hw.MMA
        c = {"M": t.rows, "SG": t.sg, "NTHR": t.sg * hw.SIMD, "RA": ra, "RS": ra * hw.MMA, "DT": dt, "ET": shape.Ep // hw.MMA,
             "HT": ht, "CT": ct, "NBH": CF.cdiv(ht, ct), "NBD": CF.cdiv(dt, ct), "FUSE": fuse,
             "FSIMD": tun.frag_store == "simd"}
        o = {"M": "tuning.ffn.rows", "SG": "tuning.ffn.sg", "NTHR": "derived: tuning.ffn.sg * hw.SIMD",
             "RA": "derived: ffn.rows / (8 ffn.sg) row tiles per simdgroup", "RS": "derived: 8 RA rows per simdgroup",
             "DT": "derived: pad8(d) / 8", "ET": "derived: pad8(E) / 8", "HT": "derived: pad8(h) / 8",
             "CT": "derived: tuning.ffn.cols / 8 column tiles per pass", "NBH": "derived: ceil(HT / CT)",
             "NBD": "derived: ceil(DT / CT)", "FUSE": "tuning.ffn.fuse_ff2",
             "FSIMD": "tuning.frag_store (simd: simdgroup_store; pk2: packed_float2 per lane)"}
        base3 = {**mut, "BIASA": shape.attn_bias, "BIASF": shape.ffn_bias, "GATED": shape.gated, "FUSE": fuse}
        for var, fl in (("tr", {"STATS": True, "XT": xt, "UOUT": True, "HOUT": sh or not fuse}),
                        ("inf", {"STATS": False, "XT": False, "UOUT": False, "HOUT": not fuse})):
            ks.append(KernelInfo(name=f"nnx_ffn_{var}", template="ffn_reg", prefix="NNX_FFR", flags={**base3, **fl},
                                 tg_arrays=[], threads=c["NTHR"], role="f3", variant=var, consts=c, origins=o, group="ffn"))
        if not fuse:
            fl4 = {**mut, "BIAS": shape.ffn_bias, "RES": True}
            if paths["ff2"] == "fast":
                ks.append(_f4(shape, tun, run_k, fl4))
            else:
                ks.append(_mm_rows("nnx_mm_rows_ff2", "NNX_MMY", "mm_rows", tun.mm_rows, shape, run_k, shape.h, shape.d,
                                   "shape.h", "shape.d", fl4, "ff2"))
    elif paths["ffn"] == "fast":
        t = tun.ffn
        fuse = bool(t.fuse_ff2)
        c, o = _row_consts(t, "ffn", shape.d, shape.d, ZERO, "shape.d", "shape.d", g)
        c.update(NBD=CF.cdiv(shape.d, t.cols), NBH=CF.cdiv(shape.h, t.cols), EP=shape.Ep, AH=CF.ffn_ah(shape, tun))
        o.update(NBD="derived: ceil(d / NT) column blocks (proj, ff2)", NBH="derived: ceil(h / NT) gate column-pair blocks",
                 EP="derived: pad8(E) (proj reduction)", AH="derived: config.ffn_ah (max(M kc, M hp) fused, M kc unfused)",
                 FUSE="tuning.ffn.fuse_ff2")
        c["FUSE"] = fuse
        base3 = {**mut, "BIASA": shape.attn_bias, "BIASF": shape.ffn_bias, "GATED": shape.gated, "FUSE": fuse,
                 "STAGE": bool(t.stage_w)}
        for var, fl in (("tr", {"STATS": True, "XT": xt, "UOUT": True, "HOUT": sh or not fuse}),
                        ("inf", {"STATS": False, "XT": False, "UOUT": False, "HOUT": not fuse})):
            ks.append(KernelInfo(name=f"nnx_ffn_{var}", template="ffn", prefix="NNX_FFN", flags={**base3, **fl},
                                 tg_arrays=CF.kernel_arrays("ffn", shape, run_k, tun), threads=c["NTHR"], role="f3",
                                 variant=var, consts=c, origins=o, group="ffn"))
        if not fuse:
            fl4 = {**mut, "BIAS": shape.ffn_bias, "RES": True}
            if paths["ff2"] == "fast":
                ks.append(_f4(shape, tun, run_k, fl4))
            else:
                ks.append(_mm_rows("nnx_mm_rows_ff2", "NNX_MMY", "mm_rows", tun.mm_rows, shape, run_k, shape.h, shape.d,
                                   "shape.h", "shape.d", fl4, "ff2"))
    else:
        tm = tun.mm_rows
        ks.append(_mm_rows("nnx_mm_rows_proj", "NNX_MMP", "mm_rows", tm, shape, run_k, shape.E, shape.d, "derived: E",
                           "shape.d", {**mut, "BIAS": shape.attn_bias, "RES": True}, "proj"))
        if not have_rs:
            ks.append(_row_stats(shape, tun, mut))
        for var, fl in (("tr", {"XT": xt, "UOUT": True}), ("inf", {"XT": False, "UOUT": False})):
            ks.append(_mm_rows(f"nnx_mm_rows_ff1_{var}", "NNX_MMU", "mm_rows", tm, shape, run_k, shape.d, shape.h, "shape.d",
                               "shape.h (gate column pairs)",
                               {**mut, **fl, "BIAS": shape.ffn_bias, "LNL": True, "GATE": True, "GATED": shape.gated,
                                "HOUT": True}, "ff1", var, g=g))
        ks.append(_mm_rows("nnx_mm_rows_ff2", "NNX_MMY", "mm_rows", tm, shape, run_k, shape.h, shape.d, "shape.h", "shape.d",
                           {**mut, "BIAS": shape.ffn_bias, "RES": True}, "ff2"))
    ks += bwd_kernel_set(shape, tun, paths, mut)
    ks += attn_bwd_kernel_set(shape, tun, paths, run_k)
    if tun.debug.stub:
        ks.append(KernelInfo(name="nnx_stub", template="stub", prefix="NNX_STUB", flags={}, tg_arrays=[], threads=ONE,
                             role="stub"))
    TUN_CTX[ZERO] = None
    return ks


# ================================================================ step 2: the backward kernels (G1, G3, tiled chain, colsum)
def attn_bwd_kernel_set(shape, tun, paths, run_k):
    """G2 (step-2 integration): the attention backward's kernels (attn_bwd.kernel_set: fast nnx_bwd_attn | tiled
    nnx_attn_stream_bwd_a + _b) for paths["bwd_attn"], with the AttnBwdTuning of this Tuning (config.bwd_attn_tuning: lanes 0 =
    the forward's lanes) and its own mutation flags (bwd_no_D, attn_bwd_no_cand_q, attn_bwd_no_self_dk)."""
    if "bwd_attn" not in paths:
        return []
    from . import attn_bwd as AB
    mut, _, _ = AB._debug(tun.debug)
    return AB.kernel_set(shape, run_k, CF.bwd_attn_tuning(tun, shape), paths["bwd_attn"], mut)


def _reg_consts(t, grp):
    """Common instance constants of a step-2 register-form kernel with tiles t (Tuning group grp)."""
    ra = t.rows // (hw.MMA * t.sg)
    c = {"M": t.rows, "SG": t.sg, "NTHR": t.sg * hw.SIMD, "RA": ra, "RS": ra * hw.MMA, "CT": t.cols // hw.MMA}
    o = {"M": f"tuning.{grp}.rows", "SG": f"tuning.{grp}.sg", "NTHR": f"derived: tuning.{grp}.sg * hw.SIMD",
         "RA": f"derived: {grp}.rows / (8 {grp}.sg) row tiles per simdgroup", "RS": "derived: 8 RA rows per simdgroup",
         "CT": f"derived: tuning.{grp}.cols / 8 column tiles per pass"}
    return c, o


def _bwd_mm(name, prefix, shape, tun, K, NO, kname, noname, flags, role):
    t = tun.bwd_mm
    # step 3 (decisions S3-1 (2)-(5)): the instance's resolved block length (0 = the one chain); a blocked instance: the BLK flag,
    # its own tiles (config.block_bwd_tiles), the constant <prefix>_BLK
    blk = CF.site_block(tun, K)
    if blk:
        t = _blocked_tiles(CF.block_bwd_tiles(t, shape, tun), name)
        flags = dict(flags, **_block_flags(tun))
    c, o = _reg_consts(t, "bwd_mm")
    c.update(K=K, KT=CF.pad(K) // hw.MMA, NO=NO, NB=CF.cdiv(NO, t.cols), FSIMD=tun.frag_store == "simd")
    o.update(K=f"{kname} (reduction length)", KT="derived: pad8(K) / 8", NO=f"{noname} (output columns)",
             NB="derived: ceil(NO / bwd_mm.cols) column blocks",
             FSIMD="tuning.frag_store (simd: simdgroup_store; pk2: packed_float2 per lane)")
    if blk:
        c["BLK"], o["BLK"] = blk, _BLK_ORIGIN
        if t.cols != tun.bwd_mm.cols:
            o["CT"] = "derived: config.block_bwd_tiles (a blocked instance: tuning.bwd_mm.cols shrunk to hold the second set) / 8"
    return KernelInfo(name=name, template="bwd_mm", prefix=prefix, flags=dict(flags), tg_arrays=[], threads=c["NTHR"], role=role,
                      consts=c, origins=o, group="bwd_mm")


def _ln_bwd(name, prefix, shape, tun, flags, osum, role):
    lb = tun.ln_bwd
    pw = (TWO + ONE if osum else TWO) * shape.d
    c = {"ROWS": lb.rows, "SG": lb.sg, "NTHR": lb.sg * hw.SIMD, "K": shape.d, "PW": pw}
    o = {"ROWS": "tuning.ln_bwd.rows", "SG": "tuning.ln_bwd.sg", "NTHR": "derived: tuning.ln_bwd.sg * hw.SIMD",
         "K": "shape.d (row length)", "PW": "derived: partial-row columns (2 d, or 3 d with the output sum)"}
    return KernelInfo(name=name, template="ln_bwd_rows", prefix=prefix, flags=dict(flags, OSUM=osum),
                      tg_arrays=[("st", TWO * TWO * lb.rows)], threads=c["NTHR"], role=role, consts=c, origins=o, group="ln_bwd")


def one_d_widths(shape, paths):
    """Column widths of the 1-D partial-sum segments the backward produces, in order (G1, then G3): fast G1 one row of
    config.bwd_pw (db2 | db1 | dlnw2 | dlnb2 | dbproj); tiled G1 dy (d), du (F1), ln_bwd_rows (dlnw2 | dlnb2 | dbproj); fast G3
    one row (dbqkv | dlnw1 | dlnb1); tiled G3 dqkv (3E), ln_bwd_rows (dlnw1 | dlnb1). The concatenation is always
    [db2 d | db1 F1 | dlnw2 d | dlnb2 d | dbproj d | dbqkv 3E | dlnw1 d | dlnb1 d]."""
    d = shape.d
    w = [CF.bwd_pw("bwd_ffn", shape)] if paths.get("bwd_ffn") == "fast" else [d, shape.F1, (TWO + ONE) * d]
    w += [CF.bwd_pw("bwd_qkv", shape)] if paths.get("bwd_qkv") == "fast" else [shape.n_qkv, TWO * d]
    return w


def _wgrad_kernels(shape, tun, paths, mut):
    """The grouped weight-gradient kernel (wgrad.mode = kernel, §5.2): nnx_wgrad (W1: partial blocks + (in_wgrad) colsum
    level 1) and nnx_wgrad_red (W2: the pairwise reduction of the blocks + (in_wgrad) colsum level 2), one prefix."""
    w = tun.wgrad
    ks, sgo, sgi, ra, ca = CF.wgrad_layout(w)
    sub = CF.wgrad_subproblems(shape, tun)
    cs = CF.colsum_in_wgrad(tun)
    widths = one_d_widths(shape, paths) if cs else []
    if len(widths) > WG_MAX_SEGS:
        raise ValueError(f"wgrad: {len(widths)} 1-D segments > {WG_MAX_SEGS}")
    d, F1, E3 = shape.d, shape.F1, shape.n_qkv
    c = {"TO": w.tile_o, "TI": w.tile_i, "SG": w.sg, "NTHR": w.sg * hw.SIMD, "KS": ks, "SGO": sgo, "SGI": sgi, "RA": ra,
         "CA": ca, "FSIMD": tun.frag_store == "simd", "CH": tun.colsum.chunk, "RTHR": w.red_threads}
    o = {"TO": "tuning.wgrad.tile_o", "TI": "tuning.wgrad.tile_i", "SG": "tuning.wgrad.sg",
         "NTHR": "derived: tuning.wgrad.sg * hw.SIMD", "KS": "tuning.wgrad.ksplit",
         "SGO": "derived: config.wgrad_layout (simdgroups along o)", "SGI": "derived: config.wgrad_layout (simdgroups along i)",
         "RA": "derived: config.wgrad_layout (o tiles per simdgroup)", "CA": "derived: config.wgrad_layout (i tiles per simdgroup)",
         "FSIMD": "tuning.frag_store (simd: simdgroup_store; pk2: packed_float2 per lane)",
         "CH": "tuning.colsum.chunk (partial rows per level-1 thread)", "RTHR": "tuning.wgrad.red_threads"}
    for j, p in enumerate(sub):
        ni = CF.cdiv(p["IE"], w.tile_i)
        c.update({f"O{j}": p["O"], f"I{j}": p["I"], f"IE{j}": p["IE"], f"BM{j}": p["bm"], f"ONE{j}": p["ones"], f"NI{j}": ni,
                  f"NOI{j}": CF.cdiv(p["O"], w.tile_o) * ni, f"OIE{j}": p["O"] * p["IE"]})
        o.update({f"O{j}": f"derived: rows of {p['name']} (shape)", f"I{j}": f"derived: columns of {p['name']} (shape)",
                  f"IE{j}": "derived: I + 1 with the ones column (tuning.wgrad.bias = ones and the bias exists)",
                  f"BM{j}": "derived: B-operand mode (0 load, 1 LN on load, 2 gate on load; save.*, wgrad.*_on_load)",
                  f"ONE{j}": "derived: tuning.wgrad.bias = ones and the bias exists", f"NI{j}": "derived: ceil(IE / tile_i)",
                  f"NOI{j}": "derived: ceil(O / tile_o) * NI output tiles", f"OIE{j}": "derived: O * IE (one partial block)"})
    for q in range(WG_MAX_SEGS):
        c[f"CW{q}"] = widths[q] if q < len(widths) else ZERO
        o[f"CW{q}"] = "derived: width of 1-D partial-sum segment (gen.one_d_widths; 0 absent)"
    c["CWT"] = sum(widths)
    o["CWT"] = "derived: total 1-D columns (4 d + F1 + 3 E + 2 d with colsum.mode = in_wgrad, else 0)"
    offs = {"OB1": d, "OG2": d + F1, "OBE2": TWO * d + F1, "OBP": (TWO + ONE) * d + F1, "OBQ": (TWO + TWO) * d + F1}
    offs.update(OG1=offs["OBQ"] + E3, OBE1=offs["OBQ"] + E3 + d)
    for k_, v in offs.items():
        c[k_] = v
        o[k_] = "derived: 1-D column offset in [db2 | db1 | dlnw2 | dlnb2 | dbproj | dbqkv | dlnw1 | dlnb1]"
    segf = {f"SEG{q}": cs and q < len(widths) for q in range(ONE, WG_MAX_SEGS)}
    fl1 = {**mut, "LN2": sub[ONE]["bm"] == CF.WG_LN, "LN1": sub[TWO + ONE]["bm"] == CF.WG_LN, "KRED": ks > ONE, "CS": cs,
           **segf}
    fl2 = {**mut, "RED": True, "CS": cs, **segf}
    for j, p in enumerate(sub):
        fl2[f"ONE{j}"] = p["ones"]
        fl2[f"BO{j}"] = p["bias"] and (p["ones"] or cs)
        fl2[f"CSB{j}"] = p["bias"] and cs and not p["ones"]
    k1 = KernelInfo(name="nnx_wgrad", template="wgrad", prefix="NNX_WG", flags=fl1,
                    tg_arrays=CF.kernel_arrays("wgrad", shape, None, tun), threads=c["NTHR"], role="wgrad1", consts=c,
                    origins=o, group="wgrad")
    k2 = KernelInfo(name="nnx_wgrad_red", template="wgrad", prefix="NNX_WG", flags=fl2, tg_arrays=[], threads=w.red_threads,
                    role="wgrad2", consts=c, origins=o, group="wgrad")
    return [k1, k2]


def bwd_kernel_set(shape, tun, paths, mut):
    """The step-2 backward kernels: G1 (bwd_ffn register form | tiled: bwd_mm dhid + gate backward, bwd_mm dx~2, ln_bwd_rows LN2,
    bwd_mm do), G3 (bwd_qkv register form | tiled: bwd_mm dx~1, ln_bwd_rows LN1), colsum level 1 / 2. Flags: XT / HOUT = write
    x~ / hid for the torch.mm weight gradients when save.ln_out / save.hid = recompute (§4.4); DHID = debug.dhid (§6.1)."""
    ks = []
    xt = CF.g_writes_xt(tun)
    hout = CF.g_writes_hid(tun)
    dhid = bool(tun.debug.dhid)
    gate = {"GATED": shape.gated}
    fs = tun.frag_store == "simd"
    # ---- G1
    if paths.get("bwd_ffn") == "fast":
        t = tun.bwd_ffn
        c, o = _reg_consts(t, "bwd_ffn")
        dt, ht, et = shape.dp // hw.MMA, shape.hp // hw.MMA, shape.Ep // hw.MMA
        d, F1 = shape.d, shape.F1
        c.update(DT=dt, HT=ht, ET=et, NBH=CF.cdiv(ht, c["CT"]), NBE=CF.cdiv(et, c["CT"]), PW=CF.bwd_pw("bwd_ffn", shape),
                 OB2=ZERO, OB1=d, OG2=d + F1, OBE2=TWO * d + F1, OBP=(TWO + ONE) * d + F1, KC=t.kc, GG=shape.g,
                 WSA=shape.g * t.cols * t.kc, FSIMD=fs)
        o.update(DT="derived: pad8(d) / 8", HT="derived: pad8(h) / 8", ET="derived: pad8(E) / 8",
                 NBH="derived: ceil(HT / CT) hidden passes", NBE="derived: ceil(ET / CT) do passes",
                 PW="derived: config.bwd_pw (4 d + F1)", OB2="derived: partial-row offset of db2 (0)",
                 OB1="derived: partial-row offset of db1 (d)", OG2="derived: partial-row offset of dlnw2 (d + F1)",
                 OBE2="derived: partial-row offset of dlnb2 (2 d + F1)", OBP="derived: partial-row offset of dbproj (3 d + F1)",
                 KC="tuning.bwd_ffn.kc (staged chunk)", GG="derived: gate halves g (shape.ffn)",
                 WSA="derived: g * bwd_ffn.cols * bwd_ffn.kc (staged weight floats)",
                 FSIMD="tuning.frag_store (simd: simdgroup_store; pk2: packed_float2 per lane)")
        fl = {**mut, **gate, "XT": xt, "HOUT": hout, "DHID": dhid, "PSTG": bool(t.psum_tg), "STAGE": bool(t.stage_w)}
        ks.append(KernelInfo(name="nnx_bwd_ffn", template="bwd_ffn", prefix="NNX_G1", flags=fl,
                             tg_arrays=CF.kernel_arrays("bwd_ffn", shape, None, tun), threads=c["NTHR"], role="g1", consts=c,
                             origins=o, group="bwd_ffn"))
    else:
        ks.append(_bwd_mm("nnx_bwd_mm_dhid", "NNX_BMH", shape, tun, shape.d, shape.h, "shape.d", "shape.h",
                          {**mut, **gate, "GBWD": True, "HOUT": hout, "DHID": dhid}, "g1_dhid"))
        ks.append(_bwd_mm("nnx_bwd_mm_dxt2", "NNX_BMX", shape, tun, shape.F1, shape.d, "derived: F1", "shape.d", dict(mut),
                          "g1_dxt2"))
        ks.append(_ln_bwd("nnx_ln_bwd_2", "NNX_LB2", shape, tun, {**mut, "XT": xt, "RES": True}, True, "g1_ln2"))
        ks.append(_bwd_mm("nnx_bwd_mm_do", "NNX_BMO", shape, tun, shape.d, shape.E, "shape.d", "derived: E", dict(mut),
                          "g1_do"))
    # ---- G3
    if paths.get("bwd_qkv") == "fast":
        t = tun.bwd_qkv
        c, o = _reg_consts(t, "bwd_qkv")
        kt = CF.pad(shape.n_qkv) // hw.MMA
        c.update(DT=shape.dp // hw.MMA, KT=kt, KTP=CF.pad(shape.n_qkv), KC=t.kc, PW=CF.bwd_pw("bwd_qkv", shape), OBQ=ZERO,
                 OG1=shape.n_qkv, OBE1=shape.n_qkv + shape.d, FSIMD=fs)
        o.update(DT="derived: pad8(d) / 8", KT="derived: pad8(3 E) / 8 reduction tiles", KTP="derived: pad8(3 E)",
                 KC="tuning.bwd_qkv.kc (staged chunk of Wqkv rows)", PW="derived: config.bwd_pw (3 E + 2 d)",
                 OBQ="derived: partial-row offset of dbqkv (0)", OG1="derived: partial-row offset of dlnw1 (3 E)",
                 OBE1="derived: partial-row offset of dlnb1 (3 E + d)",
                 FSIMD="tuning.frag_store (simd: simdgroup_store; pk2: packed_float2 per lane)")
        fl = {**mut, "XT": xt, "PSTG": bool(t.psum_tg), "STAGE": bool(t.stage_w)}
        ks.append(KernelInfo(name="nnx_bwd_qkv", template="bwd_qkv", prefix="NNX_G3", flags=fl,
                             tg_arrays=CF.kernel_arrays("bwd_qkv", shape, None, tun), threads=c["NTHR"], role="g3", consts=c,
                             origins=o, group="bwd_qkv"))
    else:
        ks.append(_bwd_mm("nnx_bwd_mm_dxt1", "NNX_BMQ", shape, tun, shape.n_qkv, shape.d, "derived: 3 E", "shape.d", dict(mut),
                          "g3_dxt1"))
        ks.append(_ln_bwd("nnx_ln_bwd_1", "NNX_LB1", shape, tun, {**mut, "XT": xt, "RES": True}, False, "g3_ln1"))
    # ---- colsum (two levels, two dispatches: colsum.mode = two_dispatch; in_wgrad: inside the wgrad kernel's two dispatches)
    cs = tun.colsum
    if not CF.colsum_in_wgrad(tun):
        c = {"CH": cs.chunk, "NTHR": cs.threads}
        o = {"CH": "tuning.colsum.chunk (partial rows per level-1 thread)", "NTHR": "tuning.colsum.threads"}
        ks.append(KernelInfo(name="nnx_colsum1", template="colsum", prefix="NNX_CS", flags={**mut, "SEG2": True}, tg_arrays=[],
                             threads=cs.threads, role="colsum1", consts=c, origins=o, group="colsum"))
        ks.append(KernelInfo(name="nnx_colsum2", template="colsum", prefix="NNX_CS", flags={"L2": True}, tg_arrays=[],
                             threads=cs.threads, role="colsum2", consts=c, origins=o, group="colsum"))
    # ---- the grouped weight-gradient kernel (wgrad.mode = kernel)
    if tun.wgrad.mode == "kernel":
        ks += _wgrad_kernels(shape, tun, paths, mut)
    return ks


def _cline(name, v):
    if isinstance(v, bool):
        return f"constant constexpr bool {name} = {'true' if v else 'false'};", "bool"
    if isinstance(v, float):
        return f"constant constexpr float {name} = {repr(CF.f32(v))}f;", "float"
    return f"constant constexpr uint {name} = {int(v)}u;", "uint"


def _constants(shape, n_max, tun, kernels):
    out = []

    def add(name, v, origin):
        line, ct = _cline(name, v)
        out.append({"name": name, "ctype": ct, "value": v, "origin": origin, "line": line})

    add("NNX_MMA", hw.MMA, "hw.MMA")
    add("NNX_MMA_E", hw.MMA_ELEMS, "hw.MMA_ELEMS")
    add("NNX_SIMD", hw.SIMD, "hw.SIMD")
    add("NNX_D", shape.d, "shape.d")
    add("NNX_DP", shape.dp, "derived: pad8(shape.d)")
    add("NNX_H", shape.H, "shape.H")
    add("NNX_DH", shape.dh, "shape.dh")
    add("NNX_E", shape.E, "derived: shape.H * shape.dh")
    add("NNX_HID", shape.h, "shape.h")
    add("NNX_HP", shape.hp, "derived: pad8(shape.h)")
    add("NNX_FF1", shape.F1, "derived: g * shape.h")
    add("NNX_NQKV", shape.n_qkv, "derived: 3 * E")
    add("NNX_NMAX", n_max, "run.n_max")
    add("NNX_SCALE", shape.scale, "derived: float32(1 / sqrt(shape.dh))")
    add("NNX_SUM_STACK", LM.SUM_STACK, "limits.SUM_STACK (pairwise-sum stack depth of colsum)")
    for i, nm in enumerate(RP_NAMES):
        add(f"NNX_RP_{nm}", i, "calling convention: index into the runtime-parameter array (gen.RP_NAMES)")
    if any(k.template == "wgrad" for k in kernels):
        for i, nm in enumerate(WI_NAMES):
            add(f"NNX_WI_{nm}", i, "calling convention: index into the wgrad kernel's runtime array (gen.WI_NAMES)")
    seen = set()
    for k in kernels:
        if k.prefix in seen:
            continue
        seen.add(k.prefix)
        for cn, v in k.consts.items():
            add(f"{k.prefix}_{cn}", v, k.origins.get(cn, "derived"))
    return out


def _gate_flags(shape):
    return {"GQ": shape.ffn == "qswiglu", "GR": shape.ffn == "rswiglu", "GSILU": shape.ffn == "swiglu", "GRELU": shape.ffn == "relu"}


def generate_ex(shape, tuning, n_max, path_f1=None, c_pad=None, paths=None):
    """-> Generated. c_pad: pad8 of the planned C (sizes F2's context K / V array; default n_max). paths: the per-kernel paths
    (default: config.paths for C = c_pad); path_f1 overrides paths['ln_mm'] (part-1 callers)."""
    tun = tuning
    c_pad = CF.pad(c_pad if c_pad else n_max)
    if paths is None:
        run = CF.RunShape(B=ONE, C=c_pad, K=ZERO, n_max=max(n_max, c_pad))
        paths = CF.paths(shape, run, tun)[ZERO]
    paths = dict(paths)
    if path_f1 is not None:
        paths["ln_mm"] = path_f1
    kernels = kernel_set(shape, n_max, c_pad, tun, paths)
    consts = _constants(shape, n_max, tun, kernels)
    gkind = shape.ffn
    gtext, gsha = gate_section(gkind)
    lines = [f"// nnx_tfm Metal block, generated by nnx_tfm/metal/gen.py ({GEN_VERSION}); do not edit",
             "#include <metal_stdlib>", "using namespace metal;", f"#pragma METAL fp contract({tun.fp_contract})",
             "// NNX_CONST_BEGIN"]
    lines += [c["line"] for c in consts]
    lines.append("// NNX_CONST_END")
    if gtext is not None:
        lines.append(f"// NNX_GATE_BEGIN {gkind} sha256={gsha}")
        lines.append(gtext + "// NNX_GATE_END")     # verbatim (with its trailing newlines), so the excerpt is a substring
    lines.append(instantiate(template("gates"), "NNX_GATE", "nnx_gate", {**_gate_flags(shape), **_mut_flags(tun)})[ZERO].rstrip("\n"))
    lines.append(template("mm_common").rstrip("\n"))
    for k in kernels:
        code, names = instantiate(template(k.template), k.prefix, k.name, k.flags)
        k.bindings = names
        lines.append(code.rstrip("\n"))
    src = "\n".join(lines) + "\n"
    return Generated(source=src, sha256=hashlib.sha256(src.encode()).hexdigest(), kernels={k.name: k for k in kernels},
                     constants=consts, gate=(gkind, gtext, gsha), flags={"path_f1": paths["ln_mm"], "paths": paths,
                                                                        "c_pad": c_pad})


def frag_probe_source():
    """Source of the fragment-layout probe kernel nnx_frag_probe (templates/frag_probe.metal.in, verify C7): the hardware
    constants, mm_common's helpers and the probe."""
    lines = [f"// nnx_tfm Metal fragment-layout probe, generated by nnx_tfm/metal/gen.py ({GEN_VERSION}); do not edit",
             "#include <metal_stdlib>", "using namespace metal;", "// NNX_CONST_BEGIN"]
    for nm, v, origin in (("NNX_MMA", hw.MMA, "hw.MMA"), ("NNX_MMA_E", hw.MMA_ELEMS, "hw.MMA_ELEMS"), ("NNX_SIMD", hw.SIMD, "hw.SIMD"),
                          ("NNX_SUM_STACK", LM.SUM_STACK, "limits.SUM_STACK")):
        lines.append(_cline(nm, v)[ZERO])
    lines.append("// NNX_CONST_END")
    lines.append(template("mm_common").rstrip("\n"))
    code, _ = instantiate(template("frag_probe"), "NNX_FP", "nnx_frag_probe", {})
    lines.append(code.rstrip("\n"))
    return "\n".join(lines) + "\n"


def generate(shape, tuning, n_max, c_pad=None):
    """generate(shape, tuning, n_max) -> Metal source text (§3.7)."""
    return generate_ex(shape, tuning, n_max, c_pad=c_pad).source


def bindings_reason(generated):
    """None if every kernel of a Generated has <= hw.MAX_BINDINGS buffer bindings (§3.3), else the reason (uses the bindings
    generate_ex already found: KernelInfo.bindings)."""
    for k in generated.kernels.values():
        if len(k.bindings) > hw.MAX_BINDINGS:
            return f"{k.name}: {len(k.bindings)} buffer bindings > {hw.MAX_BINDINGS}"
    return None


_BIND_MEMO = {}


def check_bindings(shape, run, tun, paths):
    """None if every generated kernel has <= hw.MAX_BINDINGS buffer bindings (§3.3), else the reason. Memoized by
    (shape, n_max, pad8(C), Tuning, paths)."""
    mk = (shape, run.n_max, run.Cp, tun, tuple(sorted(paths.items())))
    if mk in _BIND_MEMO:
        return _BIND_MEMO[mk]
    why = None
    for k in kernel_set(shape, run.n_max, run.Cp, tun, paths):
        _, names = instantiate(template(k.template), k.prefix, k.name, k.flags)
        if len(names) > hw.MAX_BINDINGS:
            why = f"{k.name}: {len(names)} buffer bindings > {hw.MAX_BINDINGS}"
            break
    _BIND_MEMO[mk] = why
    return why


def key_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:LM.KEY_HASH_CHARS]
