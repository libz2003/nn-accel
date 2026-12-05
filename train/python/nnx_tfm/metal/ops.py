"""Custom ops of the Metal block (DESIGN-metal.md §2.4), namespace nnx_tfm_metal:

    block_fwd_train(x, ln1_w, ln1_b, w_qkv, b_qkv?, w_proj, b_proj?, ln2_w, ln2_b, w1, b1?, w2, b2?, B, C, K, key, kv_only)
        -> (y, mu1, rs1, xt1, qkv, lse, o, xmid, mu2, rs2, xt2, u, hid)      (§5.4 order; xt1 / xt2 / hid are 0-element
                                                                                tensors when save.* = recompute)
    block_fwd_infer(same inputs) -> y                                        (writes no saved tensors)

Rows: x is [N, d] = context rows (b*C + t) then candidate rows (B*C + b*K + j) (§4.1). In a kv_only layer (§4.6) y and the
candidate-only saved tensors (lse, o, xmid, mu2, rs2, xt2, u, hid) have B*K rows; mu1, rs1, xt1, qkv have N rows.
    block_bwd(dy, x, *saved, ln1_w, ln1_b, w_qkv, b_qkv?, w_proj, b_proj?, ln2_w, ln2_b, w1, b1?, w2, b2?, B, C, K, key, kv_only)
        -> (dx, dln1_w, dln1_b, dw_qkv, db_qkv, dw_proj, db_proj, dln2_w, dln2_b, dw1, db1, dw2, db2)     (§2.4; 0-element
                                                                                    bias gradients for absent biases)
The fakes use only x.shape, the weights' shapes, the ints and the save flags / H parsed from the key (§2.4).
Backward (step 2): block_fwd_train's autograd (register_autograd) saves x, the weights and the saved outputs, marks the saved
outputs non-differentiable (no materialized grads) and calls block_bwd: G1 bwd_ffn (register form) | tiled (bwd_mm dhid + gate
backward, bwd_mm dx~2, ln_bwd_rows, bwd_mm do); G2 = attn_backward (attn_bwd.py's kernels from the plan's source: the fast
nnx_bwd_attn or the streaming PHA + PHB); G3 bwd_qkv | tiled (bwd_mm dx~1, ln_bwd_rows); the weight gradients by
the grouped wgrad kernel (wgrad.mode = "kernel", the default since step 2-wgrad: nnx_wgrad + nnx_wgrad_red; with colsum.mode =
"in_wgrad" the two-level 1-D sums run inside those two dispatches) or by torch.mm (wgrad.mode = "mm", the reference arm; the 1-D
gradients then by the two colsum dispatches).

Step 1: the whole forward runs on Metal kernels (gen.py): F1 ln_mm | row_stats + mm_rows; F2 attn_fwd | attn_stream_fwd;
F3 ffn (+ F4) | the tiled FFN chain. debug.stub replaces every dispatch by the one-thread stub kernel (§9.3).
"""

import torch

from .. import spec as S  # noqa: F401
from . import config as CF
from . import hw
from . import plan as PL

ZERO, ONE, TWO = 0, 1, 2
NS = "nnx_tfm_metal"
SAVED = ("mu1", "rs1", "xt1", "qkv", "lse", "o", "xmid", "mu2", "rs2", "xt2", "u", "hid")
INPUTS = ("x", "ln1_w", "ln1_b", "w_qkv", "b_qkv", "w_proj", "b_proj", "ln2_w", "ln2_b", "w1", "b1", "w2", "b2")
OPTIONAL = ("b_qkv", "b_proj", "b1", "b2")
WEIGHTS = INPUTS[ONE:]

_ARGS = ", ".join([f"Tensor{'?' if n in OPTIONAL else ''} {n}" for n in INPUTS] + ["int B", "int C", "int K", "str key",
                                                                                     "bool kv_only"])
SCHEMA_TRAIN = f"({_ARGS}) -> ({', '.join(['Tensor'] * (len(SAVED) + ONE))})"
SCHEMA_INFER = f"({_ARGS}) -> Tensor"


def _empty0(x):
    return x.new_empty(ZERO)


def _alloc(e, shape_, like):
    if e.tuning.debug.nan_fill:
        return torch.full(shape_, float("nan"), device=like.device, dtype=like.dtype)
    return torch.empty(shape_, device=like.device, dtype=like.dtype)


def _rp(N, B, C, K, kv_only, M, roff=ZERO, nqb=ZERO, seg=True, **extra):
    """The runtime-parameter list (gen.RP_NAMES) and the number of row groups of M rows. seg: the kv_only row split of F1
    (context rows, then candidate rows, §4.6); other kernels run over N rows in one segment. extra: R0 / W0 / Q0 / R1 / W1 / Q1
    (colsum segments; default 0)."""
    sega = B * C if (kv_only and seg) else N
    ga = CF.cdiv(sega, M)
    groups = ga + CF.cdiv(N - sega, M)
    vals = {"N": N, "SEGA": sega, "GA": ga, "KV": int(bool(kv_only)), "B": B, "C": C, "K": K, "ROFF": roff, "NQB": nqb,
            "R0": ZERO, "W0": ZERO, "Q0": ZERO, "R1": ZERO, "W1": ZERO, "Q1": ZERO}
    vals.update(extra)
    from .gen import RP_NAMES
    return [vals[n] for n in RP_NAMES], groups


class _Disp:
    """Dispatches kernels of a plan entry; with debug.stub every dispatch is the one-thread stub kernel on the dispatch's first
    output (same dispatch count, same allocations, §9.3)."""

    def __init__(self, e):
        self.e = e
        self.lib = PL.library(e)
        self.stub = bool(e.tuning.debug.stub)
        self.count = ZERO

    def __call__(self, kname, args, threads, group, out):
        self.count += ONE
        if self.stub:
            getattr(self.lib, "nnx_stub")(out, threads=[ONE], group_size=[ONE])
            return
        k = self.e.generated.kernels[kname]
        getattr(self.lib, k.name)(*[args[n] for n in k.bindings], threads=threads, group_size=group)


def run_f1(e, x, ln_w, ln_b, w, b, B, C, K, kv_only, train, disp=None):
    """F1 on the GPU: -> (mu1, rs1, xt1, qkv). mu1 / rs1 / xt1 are 0-element when not train (or xt1 when save.ln_out =
    recompute)."""
    s, tun = e.shape, e.tuning
    N = x.shape[ZERO]
    qkv = _alloc(e, (N, s.n_qkv), x)
    want_xt = train and tun.save.ln_out == "save"
    mu = _alloc(e, (N,), x) if train else _empty0(x)
    rs = _alloc(e, (N,), x) if train else _empty0(x)
    xt = _alloc(e, (N, s.d), x) if want_xt else _empty0(x)
    if N == ZERO:
        return mu, rs, xt, qkv
    disp = disp or _Disp(e)
    var = "tr" if train else "inf"
    eps = float(s.eps)
    if e.paths["ln_mm"] == "fast":
        k = e.generated.kernels[f"nnx_ln_mm_{var}"]
        rp, groups = _rp(N, B, C, K, kv_only, k.consts["M"])
        args = {"x": x, "lnw": ln_w, "lnb": ln_b, "w": w, "bias": b, "mu_out": mu, "rs_out": rs, "xt_out": xt, "y": qkv,
                "rp": rp, "eps": eps}
        disp(k.name, args, [groups * k.threads, k.consts["CS"]], [k.threads, ONE], qkv)
    else:
        ks = e.generated.kernels["nnx_row_stats"]
        mu_t, rs_t = (mu, rs) if train else (_alloc(e, (N,), x), _alloc(e, (N,), x))
        rp, _ = _rp(N, B, C, K, kv_only, ks.consts["ROWS"])
        disp(ks.name, {"x": x, "mu_out": mu_t, "rs_out": rs_t, "rp": rp, "eps": eps},
             [CF.cdiv(N, ks.consts["ROWS"]) * ks.threads], [ks.threads], mu_t)
        km = e.generated.kernels[f"nnx_mm_rows_qkv_{var}"]
        rp, groups = _rp(N, B, C, K, kv_only, km.consts["M"])
        args = {"x": x, "mu": mu_t, "rs": rs_t, "lnw": ln_w, "lnb": ln_b, "w": w, "bias": b, "xt_out": xt, "y": qkv, "rp": rp}
        disp(km.name, args, [groups * km.threads, km.consts["NB"]], [km.threads, ONE], qkv)
    return mu, rs, xt, qkv


def run_f2(e, qkv, B, C, K, kv_only, train, disp):
    """F2 (§4.3): -> (o [rows, E], lse [rows, H] or 0-element when not train); rows = N, or B*K when kv_only."""
    s = e.shape
    N = B * (C + K)
    rows = B * K if kv_only else N
    o = _alloc(e, (rows, s.E), qkv)
    lse = _alloc(e, (rows, s.H), qkv) if train else _empty0(qkv)
    var = "tr" if train else "inf"
    if e.paths["attn_fwd"] == "fast":
        k = e.generated.kernels[f"nnx_attn_fwd_{var}"]
        rp, _ = _rp(N, B, C, K, kv_only, ONE)
        gx, gy = CF.cdiv(B, k.consts["S"]), CF.cdiv(s.H, k.consts["HG"])
    else:
        k = e.generated.kernels[f"nnx_attn_stream_fwd_{var}"]
        nq = K if kv_only else C + K
        nqb = CF.cdiv(nq, k.consts["QB"])
        rp, _ = _rp(N, B, C, K, kv_only, ONE, nqb=nqb)
        gx, gy = B * nqb, CF.cdiv(s.H, k.consts["HS"])
    disp(k.name, {"qkv": qkv, "o": o, "lse": lse, "rp": rp}, [gx * k.threads, gy], [k.threads, ONE], o)
    return o, lse


def run_f3(e, x, o, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, kv_only, train, disp):
    """F3 (+ F4), or the tiled FFN chain: -> dict(xmid, mu2, rs2, xt2, u, hid, y) (0-element where not produced)."""
    s, tun = e.shape, e.tuning
    rows = o.shape[ZERO]
    roff = B * C if kv_only else ZERO
    N = rows
    eps = float(s.eps)
    var = "tr" if train else "inf"
    fuse = bool(tun.ffn.fuse_ff2) and e.paths["ffn"] == "fast"
    keep_hid = train and tun.save.hid == "save"
    xmid = _alloc(e, (rows, s.d), x)                                     # saved in training; the residual of y always
    mu2 = _alloc(e, (rows,), x) if train else _empty0(x)
    rs2 = _alloc(e, (rows,), x) if train else _empty0(x)
    xt2 = _alloc(e, (rows, s.d), x) if (train and tun.save.ln_out == "save") else _empty0(x)
    u = _alloc(e, (rows, s.F1), x) if train else _empty0(x)
    hid = _alloc(e, (rows, s.h), x) if (keep_hid or not fuse) else _empty0(x)
    y = _alloc(e, (rows, s.d), x)
    if e.paths["ffn"] == "fast":
        k = e.generated.kernels[f"nnx_ffn_{var}"]
        rp, groups = _rp(N, B, C, K, False, k.consts["M"], roff=roff, seg=False)
        args = {"x": x, "o": o, "wp": w_proj, "bp": b_proj, "lnw": ln2_w, "lnb": ln2_b, "w1": w1, "b1": b1, "w2": w2, "b2": b2,
                "xmid": xmid, "mu_out": mu2, "rs_out": rs2, "xt_out": xt2, "u": u, "hid": hid, "y": y, "rp": rp, "eps": eps}
        disp(k.name, args, [groups * k.threads], [k.threads], y if fuse else xmid)
        if not fuse:
            k4 = e.generated.kernels["nnx_ff2_res" if e.paths["ff2"] == "fast" else "nnx_mm_rows_ff2"]
            rp, groups = _rp(N, B, C, K, False, k4.consts["M"], seg=False)
            disp(k4.name, {"x": hid, "w": w2, "bias": b2, "res": xmid, "y": y, "rp": rp},
                 [groups * k4.threads, k4.consts["NB"]], [k4.threads, ONE], y)
    else:
        kp = e.generated.kernels["nnx_mm_rows_proj"]
        rp, groups = _rp(N, B, C, K, False, kp.consts["M"], roff=roff, seg=False)
        disp(kp.name, {"x": o, "w": w_proj, "bias": b_proj, "res": x, "y": xmid, "rp": rp},
             [groups * kp.threads, kp.consts["NB"]], [kp.threads, ONE], xmid)
        ks = e.generated.kernels["nnx_row_stats"]
        mu_t, rs_t = (mu2, rs2) if train else (_alloc(e, (rows,), x), _alloc(e, (rows,), x))
        rp, _ = _rp(N, B, C, K, False, ks.consts["ROWS"], seg=False)
        disp(ks.name, {"x": xmid, "mu_out": mu_t, "rs_out": rs_t, "rp": rp, "eps": eps},
             [CF.cdiv(N, ks.consts["ROWS"]) * ks.threads], [ks.threads], mu_t)
        k1 = e.generated.kernels[f"nnx_mm_rows_ff1_{var}"]
        rp, groups = _rp(N, B, C, K, False, k1.consts["M"], seg=False)
        disp(k1.name, {"x": xmid, "mu": mu_t, "rs": rs_t, "lnw": ln2_w, "lnb": ln2_b, "w": w1, "bias": b1, "xt_out": xt2,
                       "u": u, "hid": hid, "rp": rp}, [groups * k1.threads, k1.consts["NB"]], [k1.threads, ONE], hid)
        k2 = e.generated.kernels["nnx_mm_rows_ff2"]
        rp, groups = _rp(N, B, C, K, False, k2.consts["M"], seg=False)
        disp(k2.name, {"x": hid, "w": w2, "bias": b2, "res": xmid, "y": y, "rp": rp},
             [groups * k2.threads, k2.consts["NB"]], [k2.threads, ONE], y)
    if not keep_hid:
        hid = _empty0(x)
    return {"xmid": xmid, "mu2": mu2, "rs2": rs2, "xt2": xt2, "u": u, "hid": hid, "y": y}


def run_block(e, train, x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, kv_only):
    """The whole block forward on the GPU (§4.2): F1, F2, F3 (+ F4) or their tiled versions. -> (y, saved dict) or y."""
    if C > e.c_pad or C + K > e.n_max:
        raise ValueError(f"nnx_tfm metal: C = {C}, C + K = {C + K} outside the plan (pad8(C) = {e.c_pad}, n_max = {e.n_max})")
    if kv_only and K == ZERO:
        raise ValueError("nnx_tfm metal: kv_only needs K > 0 (§4.6)")
    disp = _Disp(e)
    mu1, rs1, xt1, qkv = run_f1(e, x, ln1_w, ln1_b, w_qkv, b_qkv, B, C, K, kv_only, train, disp)
    o, lse = run_f2(e, qkv, B, C, K, kv_only, train, disp)
    r = run_f3(e, x, o, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, kv_only, train, disp)
    if not train:
        return r["y"]
    return r["y"], {"mu1": mu1, "rs1": rs1, "xt1": xt1, "qkv": qkv, "lse": lse, "o": o, "xmid": r["xmid"], "mu2": r["mu2"],
                    "rs2": r["rs2"], "xt2": r["xt2"], "u": r["u"], "hid": r["hid"]}


def dispatches(e, train=True):
    """Kernel dispatches of one block forward for plan entry e (§4.2: 3 fast, 4 unfused; tiled paths more)."""
    n = TWO if e.paths["ln_mm"] == "tiled" else ONE
    n += ONE
    if e.paths["ffn"] == "fast":
        n += ONE if e.tuning.ffn.fuse_ff2 else TWO
    else:
        n += TWO * TWO
    return n


def norm_bias_check(s, ln1_b, ln2_b):
    """Step 2b (S2B-1 (5)): under rmsnorm, ln1_b / ln2_b are 0-element tensors with the bias off and d-element ones with it on
    (no kernel binds lnb with the bias off); layernorm is not checked here (today's behaviour)."""
    if not CF.is_rms(s):
        return
    want = s.d if s.norm_bias else ZERO
    for nm, t in (("ln1_b", ln1_b), ("ln2_b", ln2_b)):
        if t is None or t.numel() != want:
            raise ValueError(f"nnx_tfm metal: rmsnorm with norm_bias {s.norm_bias}: {nm} must be a tensor of {want} elements")


def _forward(train, x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only):
    e = PL.entry(key)
    norm_bias_check(e.shape, ln1_b, ln2_b)       # step 2b
    c = [t.contiguous() if t is not None else None
         for t in (x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2)]
    r = run_block(e, train, *c, B, C, K, kv_only)
    if not train:
        return r
    y, sv = r
    return (y,) + tuple(sv[n] for n in SAVED)


def _fake(train, x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only):
    fl = PL.parse_key(key)
    N, d = x.shape[ZERO], x.shape[ONE]
    rows = B * K if kv_only else N
    y = x.new_empty((rows, d))
    if not train:
        return y
    E3, F1, h, H = w_qkv.shape[ZERO], w1.shape[ZERO], w2.shape[ONE], fl["H"]
    E = E3 // hw.N_QKV
    lo, sh = fl["lo"] == "save", fl["hid"] == "save"
    return (y, x.new_empty((N,)), x.new_empty((N,)), x.new_empty((N, d)) if lo else x.new_empty(ZERO), x.new_empty((N, E3)),
            x.new_empty((rows, H)), x.new_empty((rows, E)), x.new_empty((rows, d)), x.new_empty((rows,)), x.new_empty((rows,)),
            x.new_empty((rows, d)) if lo else x.new_empty(ZERO), x.new_empty((rows, F1)),
            x.new_empty((rows, h)) if sh else x.new_empty(ZERO))


def _train_impl(x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only):
    return _forward(True, x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only)


def _infer_impl(x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only):
    return _forward(False, x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only)


block_fwd_train = torch.library.custom_op(f"{NS}::block_fwd_train", _train_impl, mutates_args=(), device_types="mps",
                                          schema=SCHEMA_TRAIN)
block_fwd_infer = torch.library.custom_op(f"{NS}::block_fwd_infer", _infer_impl, mutates_args=(), device_types="mps",
                                          schema=SCHEMA_INFER)


@block_fwd_train.register_fake
def _(x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only):
    return _fake(True, x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only)


@block_fwd_infer.register_fake
def _(x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only):
    return _fake(False, x, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only)


# ================================================================ backward (step 2, DESIGN-metal.md §2.4, §5)
GRADS = ("dx", "dln1_w", "dln1_b", "dw_qkv", "db_qkv", "dw_proj", "db_proj", "dln2_w", "dln2_b", "dw1", "db1", "dw2", "db2")
_BWD_ARGS = ", ".join(["Tensor dy", "Tensor x"] + [f"Tensor {n}" for n in SAVED]
                      + [f"Tensor{'?' if n in OPTIONAL else ''} {n}" for n in WEIGHTS]
                      + ["int B", "int C", "int K", "str key", "bool kv_only"])
SCHEMA_BWD = f"({_BWD_ARGS}) -> ({', '.join(['Tensor'] * len(GRADS))})"


def _alloc0(e, n, like):
    """A 1-D work buffer of at least one element (kernels bind it even when it is logically empty)."""
    return _alloc(e, (max(n, ONE),), like)


def colsum(e, segs, disp):
    """Two-level fixed-shape column sums (§5.3) of up to two segments [(p [R, W] (contiguous), R, W), ...] in one level-1 and
    one level-2 dispatch -> 1-D tensor [W0 + W1] (segment 0's columns, then segment 1's)."""
    k1 = e.generated.kernels["nnx_colsum1"]
    k2 = e.generated.kernels["nnx_colsum2"]
    ch, nthr = k1.consts["CH"], k1.threads
    (p0, r0, w0) = segs[ZERO]
    (p1, r1, w1) = segs[ONE] if len(segs) > ONE else (p0, ZERO, ZERO)
    q0, q1 = CF.cdiv(r0, ch), CF.cdiv(r1, ch)
    n1 = q0 * w0 + q1 * w1
    l1 = _alloc0(e, n1, p0)
    out = _alloc0(e, w0 + w1, p0)
    rp, _ = _rp(ZERO, ZERO, ZERO, ZERO, False, ONE, R0=r0, W0=w0, Q0=q0, R1=r1, W1=w1, Q1=q1)
    if n1:
        disp(k1.name, {"p0": p0, "p1": p1, "l1": l1, "rp": rp}, [CF.cdiv(n1, nthr) * nthr], [nthr], l1)
    if w0 + w1:
        disp(k2.name, {"l1": l1, "out": out, "rp": rp}, [CF.cdiv(w0 + w1, nthr) * nthr], [nthr], out)
    return out[:w0 + w1]


def run_g1(e, dy, u, xmid, mu2, rs2, ln2_w, ln2_b, w2, w1, w_proj, B, C, K, disp):
    """G1 (§5.1) on the rows of dy (N, or the B*K candidate rows of a kv_only layer): -> dict(du, dxm, do, xt2 (recompute), hid
    (recompute), dhid (debug.dhid), segs = [(partials, R, W, [(grad name, offset, length), ...]), ...])."""
    s, tun = e.shape, e.tuning
    rows = dy.shape[ZERO]
    d, F1, h, E = s.d, s.F1, s.h, s.E
    xt = CF.g_writes_xt(tun)
    hout = CF.g_writes_hid(tun)
    du = _alloc(e, (rows, F1), dy)
    dxm = _alloc(e, (rows, d), dy)
    do = _alloc(e, (rows, E), dy)
    xt2 = _alloc(e, (rows, d), dy) if xt else None
    hid = _alloc(e, (rows, h), dy) if hout else None
    dhid = _alloc(e, (rows, h), dy) if tun.debug.dhid else None
    out = {"du": du, "dxm": dxm, "do": do, "xt2": xt2, "hid": hid, "dhid": dhid}
    if e.paths["bwd_ffn"] == "fast":
        k = e.generated.kernels["nnx_bwd_ffn"]
        M, RS = k.consts["M"], k.consts["RS"]
        R = CF.cdiv(rows, M) if tun.bwd_ffn.psum_tg else CF.cdiv(rows, RS)
        pw = k.consts["PW"]
        part = _alloc(e, (max(R, ONE), pw), dy)
        out["segs"] = [(part, R, pw, [("db2", ZERO, d), ("db1", d, F1), ("dln2_w", d + F1, d), ("dln2_b", TWO * d + F1, d),
                                       ("db_proj", (TWO + ONE) * d + F1, d)])]
        if rows:
            rp, groups = _rp(rows, B, C, K, False, M, seg=False)
            args = {"dy": dy, "u": u, "xmid": xmid, "mu": mu2, "rs": rs2, "lnw": ln2_w, "lnb": ln2_b, "w2": w2, "w1": w1,
                    "wp": w_proj, "du": du, "dxm": dxm, "dout": do, "part": part, "xt_out": xt2, "hid": hid, "dhid": dhid,
                    "rp": rp}
            disp(k.name, args, [groups * k.threads], [k.threads], du)
        return out
    # tiled chain: dhid + gate backward, dx~2, LN2 backward, do (§3.4)
    kh = e.generated.kernels["nnx_bwd_mm_dhid"]
    kx = e.generated.kernels["nnx_bwd_mm_dxt2"]
    kl = e.generated.kernels["nnx_ln_bwd_2"]
    ko = e.generated.kernels["nnx_bwd_mm_do"]
    lrows = kl.consts["ROWS"]
    R = CF.cdiv(rows, lrows)
    part = _alloc(e, (max(R, ONE), kl.consts["PW"]), dy)
    out["segs"] = [(dy, rows, d, [("db2", ZERO, d)]), (du, rows, F1, [("db1", ZERO, F1)]),
                   (part, R, kl.consts["PW"], [("dln2_w", ZERO, d), ("dln2_b", d, d), ("db_proj", TWO * d, d)])]
    if not rows:
        return out
    dxt2 = _alloc(e, (rows, d), dy)
    rp, groups = _rp(rows, B, C, K, False, kh.consts["M"], seg=False)
    disp(kh.name, {"a": dy, "w": w2, "u": u, "du": du, "hid": hid, "dhid": dhid, "rp": rp},
         [groups * kh.threads, kh.consts["NB"]], [kh.threads, ONE], du)
    rp, groups = _rp(rows, B, C, K, False, kx.consts["M"], seg=False)
    disp(kx.name, {"a": du, "w": w1, "y": dxt2, "rp": rp}, [groups * kx.threads, kx.consts["NB"]], [kx.threads, ONE], dxt2)
    rp, _ = _rp(rows, B, C, K, False, lrows, seg=False)
    disp(kl.name, {"xin": xmid, "mu": mu2, "rs": rs2, "lnw": ln2_w, "lnb": ln2_b, "dxt": dxt2, "res": dy, "dxo": dxm,
                   "part": part, "xt_out": xt2, "rp": rp}, [R * kl.threads], [kl.threads], dxm)
    rp, groups = _rp(rows, B, C, K, False, ko.consts["M"], seg=False)
    disp(ko.name, {"a": dxm, "w": w_proj, "y": do, "rp": rp}, [groups * ko.threads, ko.consts["NB"]], [ko.threads, ONE], do)
    return out


def run_g3(e, dqkv, x, mu1, rs1, ln1_w, ln1_b, w_qkv, dxm, B, C, K, kv_only, disp):
    """G3 (§5.1) on all N rows: -> dict(dx, xt1 (recompute), segs). Residual: dx_mid of row - ROFF where row >= ROFF (§4.6)."""
    s, tun = e.shape, e.tuning
    N = x.shape[ZERO]
    d = s.d
    roff = B * C if kv_only else ZERO
    xt = CF.g_writes_xt(tun)
    dx = _alloc(e, (N, d), x)
    xt1 = _alloc(e, (N, d), x) if xt else None
    out = {"dx": dx, "xt1": xt1}
    if e.paths["bwd_qkv"] == "fast":
        k = e.generated.kernels["nnx_bwd_qkv"]
        M, RS = k.consts["M"], k.consts["RS"]
        R = CF.cdiv(N, M) if tun.bwd_qkv.psum_tg else CF.cdiv(N, RS)
        pw = k.consts["PW"]
        part = _alloc(e, (max(R, ONE), pw), x)
        out["segs"] = [(part, R, pw, [("db_qkv", ZERO, s.n_qkv), ("dln1_w", s.n_qkv, d), ("dln1_b", s.n_qkv + d, d)])]
        rp, groups = _rp(N, B, C, K, False, M, roff=roff, seg=False)
        args = {"dqkv": dqkv, "x": x, "mu": mu1, "rs": rs1, "lnw": ln1_w, "lnb": ln1_b, "wq": w_qkv, "dxm": dxm, "dxo": dx,
                "part": part, "xt_out": xt1, "rp": rp}
        disp(k.name, args, [groups * k.threads], [k.threads], dx)
        return out
    kq = e.generated.kernels["nnx_bwd_mm_dxt1"]
    kl = e.generated.kernels["nnx_ln_bwd_1"]
    lrows = kl.consts["ROWS"]
    R = CF.cdiv(N, lrows)
    part = _alloc(e, (max(R, ONE), kl.consts["PW"]), x)
    out["segs"] = [(dqkv, N, s.n_qkv, [("db_qkv", ZERO, s.n_qkv)]),
                   (part, R, kl.consts["PW"], [("dln1_w", ZERO, d), ("dln1_b", d, d)])]
    dxt1 = _alloc(e, (N, d), x)
    rp, groups = _rp(N, B, C, K, False, kq.consts["M"], seg=False)
    disp(kq.name, {"a": dqkv, "w": w_qkv, "y": dxt1, "rp": rp}, [groups * kq.threads, kq.consts["NB"]], [kq.threads, ONE], dxt1)
    rp, _ = _rp(N, B, C, K, False, lrows, roff=roff, seg=False)
    disp(kl.name, {"xin": x, "mu": mu1, "rs": rs1, "lnw": ln1_w, "lnb": ln1_b, "dxt": dxt1, "res": dxm, "dxo": dx, "part": part,
                   "xt_out": xt1, "rp": rp}, [R * kl.threads], [kl.threads], dx)
    return out


def attn_backward(e, qkv, lse, o, do, B, C, K, kv_only, disp):
    """G2 (§5.1): dqkv [N, 3E] (contiguous, float32, every element written) from qkv [N, 3E], lse [rows, H], o / do [rows, E]
    (rows = N, or B*K in a kv_only layer), by the attention-backward kernels of this plan's source (gen.attn_bwd_kernel_set:
    the fast nnx_bwd_attn, or the streaming nnx_attn_stream_bwd_a + _b), dispatched through disp (debug.stub, counts)."""
    from . import attn_bwd as AB
    rs = CF.RunShape(B=B, C=C, K=K, n_max=e.n_max, kv_only=kv_only)
    AB.check_inputs(qkv, lse, o, do, e.shape, rs)
    dqkv = _alloc(e, (rs.N, e.shape.n_qkv), qkv)
    if rs.N == ZERO:
        return dqkv
    path = e.paths["bwd_attn"]

    def rp_of(nqb):
        return _rp(rs.N, B, C, K, kv_only, ONE, nqb=nqb, seg=False)[ZERO]
    AB.launch(disp, e.generated.kernels, path, qkv, lse, o, do, e.shape, rs, dqkv, rp_of=rp_of,
              nan_fill=bool(e.tuning.debug.nan_fill))
    return dqkv


def weight_grads_mm(dy, hid, du, xt2, dxm, o, dqkv, xt1):
    """wgrad.mode = "mm" (§5.2, the reference arm): dW2 = dy^T hid, dW1 = du^T x~2, dWproj = dx_mid^T o (G1 rows: N, or the
    B*K candidate rows of a kv_only layer), dWqkv = dqkv^T x~1 (all N rows), by torch.mm on the saved / recomputed tensors."""
    return (torch.mm(dy.t(), hid), torch.mm(du.t(), xt2), torch.mm(dxm.t(), o), torch.mm(dqkv.t(), xt1))


def wgrad_segments(R, rows, segmax):
    """(rows per segment, segment count) of the wgrad kernel for R rows: segments of `rows` rows, lengthened (to a multiple of
    8) when more than segmax segments would be needed; (rows, 0) for R = 0."""
    if R <= ZERO:
        return rows, ZERO
    n = CF.cdiv(R, rows)
    if n <= segmax:
        return rows, n
    rw = CF.pad(CF.cdiv(R, segmax))
    return rw, CF.cdiv(R, rw)


def run_wgrad(e, dy, du, dxm, dqkv, o, x, sv, w, hid, xt2, xt1, segs, disp):
    """wgrad.mode = kernel (§5.2): the grouped weight-gradient kernel, two dispatches (nnx_wgrad: partial blocks of the four
    sub-problems + (colsum.mode = in_wgrad) colsum level 1 of the 1-D partial-sum segments `segs`; nnx_wgrad_red: the pairwise
    reduction + colsum level 2). B operands: hid / x~2 / x~1 as given, or (config.wgrad_subproblems bm) computed on load from
    u / x_mid, mu2, r2 / x, mu1, r1. -> {grad name: tensor} for dw2, dw1, dw_proj, dw_qkv, the biases it produces (ones column,
    or the colsum with in_wgrad) and (in_wgrad) dln1_w, dln1_b, dln2_w, dln2_b."""
    s, tun = e.shape, e.tuning
    k1 = e.generated.kernels["nnx_wgrad"]
    k2 = e.generated.kernels["nnx_wgrad_red"]
    c = k1.consts
    sub = CF.wgrad_subproblems(s, tun)
    rc, N = dy.shape[ZERO], dqkv.shape[ZERO]
    segmax = CF.wgrad_segmax(s, tun)
    rwc, sc = wgrad_segments(rc, tun.wgrad.rows, segmax)
    rwn, sn = wgrad_segments(N, tun.wgrad.rows, segmax)
    cs = CF.colsum_in_wgrad(tun)
    from .gen import WI_NAMES, WG_MAX_SEGS
    wi = {"RC": rc, "N": N, "RWC": rwc, "RWN": rwn, "SC": sc, "SN": sn}
    for q in range(WG_MAX_SEGS):
        wi[f"R{q}"], wi[f"Q{q}"] = ZERO, ZERO
    l1n = ZERO
    if cs:
        for q, (p_, r_, wd, _) in enumerate(segs):
            if wd != c[f"CW{q}"]:
                raise RuntimeError(f"nnx_tfm metal: 1-D segment {q} has {wd} columns, the kernel expects {c[f'CW{q}']}")
            wi[f"R{q}"], wi[f"Q{q}"] = r_, CF.cdiv(r_, c["CH"])
            l1n += wi[f"Q{q}"] * wd
    wl = [wi[n] for n in WI_NAMES]
    npart = sum((sn if j == len(sub) - ONE else sc) * p["O"] * p["IE"] for j, p in enumerate(sub))
    part = _alloc0(e, npart, dy)
    l1 = _alloc0(e, l1n, dy) if cs else None
    nmm = sc * sum(c[f"NOI{j}"] for j in range(len(sub) - ONE)) + sn * c[f"NOI{len(sub) - ONE}"]
    ntg = nmm + (CF.cdiv(l1n, k1.threads) if cs else ZERO)
    b0 = sv["u"] if sub[ZERO]["bm"] == CF.WG_GATE else hid
    lnl = sub[ONE]["bm"] == CF.WG_LN
    args = {"a0": dy, "a1": du, "a2": dxm, "a3": dqkv, "b0": b0, "b1": sv["xmid"] if lnl else xt2, "mu2": sv["mu2"],
            "rs2": sv["rs2"], "lnw2": w["ln2_w"], "lnb2": w["ln2_b"], "b2": o, "b3": x if lnl else xt1, "mu1": sv["mu1"],
            "rs1": sv["rs1"], "lnw1": w["ln1_w"], "lnb1": w["ln1_b"], "part": part, "l1": l1, "wi": wl}
    if cs:
        for q, (p_, _, _, _) in enumerate(segs):
            args[f"p{q}"] = p_
    if ntg:
        disp(k1.name, args, [ntg * k1.threads], [k1.threads], part)
    out = {p["name"]: _alloc(e, (p["O"], p["I"]), dy) for p in sub}
    bias_names = ("db2", "db1", "db_proj", "db_qkv")
    for j, p in enumerate(sub):
        if p["bias"] and (p["ones"] or cs):
            out[bias_names[j]] = _alloc(e, (p["O"],), dy)
    if cs:
        for nm in ("dln2_w", "dln2_b", "dln1_w", "dln1_b"):
            out[nm] = _alloc(e, (s.d,), dy)
    nthr2 = sum(p["O"] * p["I"] for p in sub) + sum(p["O"] for p in sub if p["ones"]) + (c["CWT"] if cs else ZERO)
    a2 = {"part": part, "l1": l1, "dw0": out["dw2"], "dw1": out["dw1"], "dw2": out["dw_proj"], "dw3": out["dw_qkv"],
          "db0": out.get("db2"), "db1": out.get("db1"), "db2": out.get("db_proj"), "db3": out.get("db_qkv"),
          "dlnw2": out.get("dln2_w"), "dlnb2": out.get("dln2_b"), "dlnw1": out.get("dln1_w"), "dlnb1": out.get("dln1_b"),
          "wi": wl}
    if nthr2:
        disp(k2.name, a2, [CF.cdiv(nthr2, k2.threads) * k2.threads], [k2.threads], out["dw2"])
    return out


def run_backward(e, dy, x, sv, w, B, C, K, kv_only):
    """The whole block backward: G1, G2 (hook), G3, colsum, weight gradients. sv: {SAVED: tensor}; w: {WEIGHTS: tensor or None}.
    -> {GRADS: tensor} (the bias gradients of absent biases are 0-element)."""
    if kv_only and K == ZERO:
        raise ValueError("nnx_tfm metal: kv_only needs K > 0 (§4.6)")
    lay_ok, lay_why = PL.frag_layout_ok()
    if not lay_ok:      # G1 / G3 / bwd_mm read 8x8 fragments through the probed lane layout (plan.frag_layout_ok, verify C7)
        raise S.NnxError("E_UNSUPPORTED", "block_backend", f"backward: simdgroup fragment layout differs ({lay_why})")
    s, tun = e.shape, e.tuning
    disp = _Disp(e)
    g1 = run_g1(e, dy, sv["u"], sv["xmid"], sv["mu2"], sv["rs2"], w["ln2_w"], w["ln2_b"], w["w2"], w["w1"], w["w_proj"], B, C,
                K, disp)
    dqkv = attn_backward(e, sv["qkv"], sv["lse"], sv["o"], g1["do"], B, C, K, kv_only, disp)
    g3 = run_g3(e, dqkv, x, sv["mu1"], sv["rs1"], w["ln1_w"], w["ln1_b"], w["w_qkv"], g1["dxm"], B, C, K, kv_only, disp)
    segs = g1["segs"] + g3["segs"]
    one = {}
    kern = tun.wgrad.mode == "kernel"
    if not CF.colsum_in_wgrad(tun):
        for i in range(ZERO, len(segs), TWO):
            pair = segs[i:i + TWO]
            out = colsum(e, [(p, r, wd) for p, r, wd, _ in pair], disp)
            base = ZERO
            for p, r, wd, names in pair:
                for nm, off, ln in names:
                    one[nm] = out[base + off:base + off + ln]
                base += wd
    hid = sv["hid"] if tun.save.hid == "save" else g1["hid"]
    xt2 = sv["xt2"] if tun.save.ln_out == "save" else g1["xt2"]
    xt1 = sv["xt1"] if tun.save.ln_out == "save" else g3["xt1"]
    if kern:
        wg = run_wgrad(e, dy, g1["du"], g1["dxm"], dqkv, sv["o"], x, sv, w, hid, xt2, xt1, segs, disp)
        dw2, dw1, dwp, dwq = wg["dw2"], wg["dw1"], wg["dw_proj"], wg["dw_qkv"]
        one.update({k: v for k, v in wg.items() if not k.startswith("dw")})
    else:
        dw2, dw1, dwp, dwq = weight_grads_mm(dy, hid, g1["du"], xt2, g1["dxm"], sv["o"], dqkv, xt1)
    out = {"dx": g3["dx"], "dln1_w": one["dln1_w"], "dln1_b": one["dln1_b"], "dw_qkv": dwq, "dw_proj": dwp,
           "dln2_w": one["dln2_w"], "dln2_b": one["dln2_b"], "dw1": dw1, "dw2": dw2}
    if CF.rms_no_bias(s):      # step 2b (S2B-1 (5)): fresh 0-element bias gradients; the routed sums (dlnb columns) are dropped
        out["dln1_b"], out["dln2_b"] = _empty0(x), _empty0(x)
    for nm, src in (("db_qkv", "b_qkv"), ("db_proj", "b_proj"), ("db1", "b1"), ("db2", "b2")):
        out[nm] = one[nm] if w[src] is not None else _empty0(x)
    if tun.debug.dhid:
        out["_dhid"] = {"dhid": g1["dhid"], "du": g1["du"], "u": sv["u"]}
    out["_inter"] = {"du": g1["du"], "dxmid": g1["dxm"], "do": g1["do"], "dqkv": dqkv, "dhid": g1["dhid"]}
    out["_dispatches"] = disp.count
    return out


# debug.dhid (T16c): {"dhid", "du", "u"} of the latest backward of each plan key (G1 writes dhid; tests read them here)
DEBUG_DHID = {}


def _bwd_impl(dy, x, mu1, rs1, xt1, qkv, lse, o, xmid, mu2, rs2, xt2, u, hid, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w,
              ln2_b, w1, b1, w2, b2, B, C, K, key, kv_only):
    e = PL.entry(key)
    sv = dict(zip(SAVED, (mu1, rs1, xt1, qkv, lse, o, xmid, mu2, rs2, xt2, u, hid)))
    ws = dict(zip(WEIGHTS, (ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2)))
    sv = {k: v.contiguous() for k, v in sv.items()}
    ws = {k: (v.contiguous() if v is not None else None) for k, v in ws.items()}
    r = run_backward(e, dy.contiguous(), x.contiguous(), sv, ws, B, C, K, kv_only)
    if "_dhid" in r:
        DEBUG_DHID[key] = r["_dhid"]
    # outputs must not alias each other or the inputs (custom_op rule): the 1-D gradients are views of one colsum buffer
    return tuple(r[n].clone() if r[n].dim() == ONE and r[n].numel() and r[n]._base is not None else r[n] for n in GRADS)


block_bwd = torch.library.custom_op(f"{NS}::block_bwd", _bwd_impl, mutates_args=(), device_types="mps", schema=SCHEMA_BWD)


@block_bwd.register_fake
def _(dy, x, mu1, rs1, xt1, qkv, lse, o, xmid, mu2, rs2, xt2, u, hid, ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b,
      w1, b1, w2, b2, B, C, K, key, kv_only):
    def like(t):
        return x.new_empty(t.shape) if t is not None else x.new_empty(ZERO)
    return (like(x), like(ln1_w), like(ln1_b), like(w_qkv), like(b_qkv), like(w_proj), like(b_proj), like(ln2_w), like(ln2_b),
            like(w1), like(b1), like(w2), like(b2))


def _setup(ctx, inputs, output):
    """§2.4: save x, the 12 weights and the saved outputs; the saved outputs are non-differentiable; no materialized grads."""
    x = inputs[ZERO]
    weights = inputs[ONE:ONE + len(WEIGHTS)]
    B, C, K, key, kv_only = inputs[ONE + len(WEIGHTS):]
    ctx.mark_non_differentiable(*output[ONE:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, *weights, *output[ONE:])
    ctx.nnx = (B, C, K, key, bool(kv_only), tuple(w is None for w in weights))


def _backward(ctx, dy, *gsaved):
    """§2.4: dy may be None (y unused: every gradient is 0 -> None); the gradients of the saved outputs are ignored (they are
    non-differentiable). Returns a gradient for x and each of the 12 weights (None for an absent bias), None for the ints."""
    B, C, K, key, kv_only, absent = ctx.nnx
    n_none = len(INPUTS) + TWO + TWO + ONE     # every input + B, C, K, key, kv_only
    if dy is None:
        return (None,) * n_none
    st = ctx.saved_tensors
    x = st[ZERO]
    weights = st[ONE:ONE + len(WEIGHTS)]
    saved = st[ONE + len(WEIGHTS):]
    g = block_bwd(dy, x, *saved, *weights, B, C, K, key, kv_only)
    gx, gw = g[ZERO], list(g[ONE:])
    gw = [None if a else t for a, t in zip(absent, gw)]
    return (gx, *gw, None, None, None, None, None)


block_fwd_train.register_autograd(_backward, setup_context=_setup)


def needs_train(x, params):
    """Use block_fwd_train when grad mode is on and an input needs a gradient (§2.4)."""
    return torch.is_grad_enabled() and (x.requires_grad or any(p is not None and p.requires_grad for p in params))


def call(key, x, params, B, C, K, kv_only, train):
    """params: the 12 tensors of WEIGHTS order (biases may be None). -> y, or the 13-tuple when train."""
    op = block_fwd_train if train else block_fwd_infer
    return op(x, *params, B, C, K, key, bool(kv_only))
