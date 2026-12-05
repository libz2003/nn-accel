"""PyTorch modules for nnx-tfm models (DESIGN.md §1, §5.6, §6.1): TfmModel (context tokens + optional candidate tokens) and
MlpModel, plus export / load / param_groups.

The math is the one of DESIGN.md §5.2 (same tokens, attention rule, FFN, pooling and heads). In float32 training the sum order,
fusion and TF32 follow PyTorch. Two test modes:
  model.double()                      float64 reference: no float32 rounding anywhere; the rswiglu / qswiglu gates are RSiLU /
                                      QSiLU in double, s(a) * c (the real-number function; the spec's gates are float32 versions)
  model.double(); model.emulate_f32 = True
                                      float64, and every value the spec stores as float32 (§5.1) is rounded to float32 there
                                      (tok, LN outputs, qkv, attention output, FFN hidden, residuals, lnf outputs, pool, outputs),
                                      and the rswiglu / qswiglu gate is the spec's float32 gate exactly (rswiglu_f32_exact /
                                      qsilu.py's qswiglu_f32_exact: a' = f32(a), c' = f32(c), every operation of rsilu_f /
                                      qsilu_f and the product rounded to float32): then it differs from the JS / C results only
                                      through the order of double sums.
Default FFN (spec/schema.json, since 1.2.0): qswiglu, the QSiLU gate of ../rsilu/python/qsilu.py (imported by file path as module
'qsilu'); rswiglu uses ../rsilu/python/rsilu.py (module 'rsilu'). Training (float32) uses those libraries' float32 backends (metal
on MPS, eager on CPU and under torch.compile): the gate of §5.2 on the float32 ff1 outputs, up to the backends' own notes (Metal
flushes float32 subnormals; inductor may fuse mul + add under torch.compile). The qswiglu training gate (CPU eager, float32) is
the gate the Wizard RT02 transformer was trained with, bit for bit (tests/t11_qswiglu.js part a). rsilu_backend= selects the
backend of either library ("auto", "metal", "eager", "naive").
MLP activations: relu (the default), rsilu (rsilu.py's RSiLU) and, since 1.4.0, qsilu (qsilu.py's QSiLU). The spec computes both
in double (rsilu_d / qsilu_d, the canonical double versions) and stores the result as float32; so the float64 modes above use the
library function on float64 tensors (eager / naive on CPU: the canonical double result, bit for bit), and emulate_f32 rounds it
to float32 afterwards. Training in float32 uses the float32 backends (the float32 function: close to, not equal to, the spec).
"""

import collections
import functools
import importlib.util
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import io as IO
from . import spec as S
from .spec import NnxError

__all__ = ["TfmModel", "MlpModel", "export", "load", "param_groups", "model_from_config", "rsilu_module", "qsilu_module", "Out",
           "rswiglu_f32_exact", "qswiglu_f32_exact"]
__all__ += ["RMSNorm", "NORM_KINDS"]          # step 2b

_HERE = os.path.dirname(os.path.abspath(__file__))
_RSILU_PY = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "rsilu", "python", "rsilu.py"))
_QSILU_PY = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "rsilu", "python", "qsilu.py"))

Out = collections.namedtuple("Out", ["cand", "ctx"])


_RS = None  # the checked rsilu module (set by rsilu_module(); the forward passes only read this global: torch.compile friendly)
_QS = None  # the checked qsilu module (set by qsilu_module(); the same)


def _import_by_path(name, path):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        keep = sys.dont_write_bytecode  # ../rsilu is a read-only dependency: no __pycache__ there (review R7)
        sys.dont_write_bytecode = True
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules[name]
            raise
        finally:
            sys.dont_write_bytecode = keep
    return mod


def rsilu_module():
    """The rsilu library (../rsilu/python/rsilu.py) as module 'rsilu' (reuses an already imported one), with its
    coefficients checked against the rswiglu definition (DESIGN.md §2.7). Models that use RSiLU call it when built."""
    global _RS
    if _RS is None:
        mod = _import_by_path("rsilu", _RSILU_PY)
        IO.check_rsilu_coeffs(mod.N_COEF, mod.D_COEF, mod.TMAX)
        _RS = mod
    return _RS


def qsilu_module():
    """The QSiLU part of the rsilu library (../rsilu/python/qsilu.py) as module 'qsilu' (reuses an already imported one), with its
    constant checked against the qswiglu definition (DESIGN.md §2.7, 1.2.0: a and its float32 rounding, the guard). Models that
    use QSiLU (ffn.kind qswiglu, the default; the MLP act qsilu, 1.4.0) call it when built."""
    global _QS
    if _QS is None:
        mod = _import_by_path("qsilu", _QSILU_PY)
        IO.check_qsilu_consts(mod.A, mod.TMAX)
        if IO.f32hex(mod.A_F32) != IO.QSILU_A_F32_HEX or mod.A_F32 != float(np.float32(mod.A)):
            raise NnxError("E_UNSUPPORTED", "", "qsilu.py A_F32 differs from the qswiglu definition (DESIGN.md §2.7)")
        _QS = mod
    return _QS


def qswiglu_f32_exact(u, h):
    """The qswiglu gate of DESIGN.md §5.2 (4) (since 1.2.0) on a float64 tensor u = [a | c] (last dim 2h), bit for bit:
    a' = f32(a), c' = f32(c); hid = qsilu_f(a') * c' with every operation in float32 (a' = f32(QSILU_A) = 0x1.b4dd08p+0, the
    canonical order of qsilu.h). This is qsilu.py's qswiglu_f32_exact (computed in float64 with a float32 rounding after every
    op). Returns u's dtype (float32 values)."""
    return _QS.qswiglu_f32_exact(u[..., :h], u[..., h:])


def _f32(t):
    """float64 tensor -> the same values rounded to float32 (nearest even), as float64."""
    return t.float().double()


def rswiglu_f32_exact(u, h):
    """The rswiglu gate of DESIGN.md §5.2 (4) (since 1.1.0) on a float64 tensor u = [a | c] (last dim 2h), bit for bit:
    a' = f32(a), c' = f32(c); hid = rsilu_f(a') * c' with every operation in float32 (float32 coefficients, the canonical Horner
    order of rsilu.h, t = min(|a'|, 1e6), y = (a' < 0 ? 0 : a') + R). Computed in float64 with a float32 rounding after every
    + - * /: for two float32 operands that equals the float32 operation (53 >= 2 * 24 + 2), independent of how PyTorch's float32
    kernels evaluate. Returns u's dtype (float32 values). The coefficients are the rsilu library's doubles rounded to float32
    (checked against the 9 float32 hex values of §2.7 by io.check_rsilu_coeffs when the module is loaded)."""
    a, c = _f32(u[..., :h]), _f32(u[..., h:])
    n = [_f32(torch.tensor(v, dtype=torch.float64)).item() for v in _RS.N_COEF]
    d = [_f32(torch.tensor(v, dtype=torch.float64)).item() for v in _RS.D_COEF]
    t = torch.where(a < 0, -a, a) + 0.0                      # |a'| (+0 for -0; NaN stays NaN)
    t = torch.where(t > 1e6, torch.full_like(t, 1e6), t)      # the guard (NaN > 1e6 is false: NaN stays)
    N = _f32(_f32(t * n[2]) + n[1])
    N = _f32(_f32(N * t) + n[0])
    D = _f32(_f32(t * d[5]) + d[4])
    for k in (3, 2, 1, 0):
        D = _f32(_f32(D * t) + d[k])
    R = _f32(_f32(-t * N) / D)
    y = _f32(torch.where(a < 0, torch.zeros_like(a), a) + R)
    return _f32(y * c).to(u.dtype)


def _ffn_act(kind, u, h, backend, exact_f32=False):
    if kind == "relu":
        return torch.relu(u)
    if kind == "swiglu":
        return F.silu(u[..., :h]) * u[..., h:]
    if kind == "qswiglu":
        if exact_f32:
            return qswiglu_f32_exact(u, h)
        return _QS.qswiglu(u, backend=backend)
    if kind == "rswiglu":
        if exact_f32:
            return rswiglu_f32_exact(u, h)
        return _RS.rswiglu(u, backend=backend)
    raise NnxError("E_VALUE", "ffn.kind", f"unknown FFN kind {kind!r}")


# ---------------------------------------------------------------- step 2b: RMSNorm (runs/metal-tfm/step2b/decisions.md S2B-1 (1), (2), (4))
NORM_KINDS = ("layernorm", "rmsnorm")           # = metal.config.NORM_KINDS = metal.reference.NORM_KINDS (unit-checked)
NORM_BIAS_DEFAULT = {"layernorm": True, "rmsnorm": False}


class RMSNorm(nn.Module):
    """The block / final norm of a TfmModel built with norm="rmsnorm": y = (x r) * weight, + bias when the bias is on, r = rsqrt(
    mean(x^2) + eps) over the last dim (torch's rms_norm with eps passed explicitly; S2B-1 (2)). weight starts at 1, bias at 0
    (no random draw: the generator stream is the LayerNorm model's). Its extra state (get_extra_state) is the int64 tensor
    [NORM_KINDS.index("rmsnorm"), bias on]: a strict load_state_dict of a LayerNorm module's state (no such key) fails with a missing
    key, an RMS state into a LayerNorm module with an unexpected key, a state of the other bias setting in set_extra_state, which
    compares VALUES in any dtype (state dicts copied with {k: v.float()} or v.double(), as the tests do, load)."""

    def __init__(self, d, eps, bias, device=None, dtype=None):
        super().__init__()
        self.normalized_shape = (int(d),)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(d), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.zeros(int(d), device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        y = F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
        return y if self.bias is None else y + self.bias

    def get_extra_state(self):
        return torch.tensor([NORM_KINDS.index("rmsnorm"), int(self.bias is not None)], dtype=torch.int64)

    def set_extra_state(self, state):
        want = self.get_extra_state()
        ok = torch.is_tensor(state) and not state.is_complex() and tuple(state.shape) == tuple(want.shape)
        if ok:                                   # values, any real dtype: [1, 0] / [1, 1] exactly (float copies included)
            ok = torch.equal(state.detach().to("cpu", torch.float64), want.to(torch.float64))
        if not ok:
            raise RuntimeError(f"RMSNorm.load_state_dict: state {state!r} is not this module's {want.tolist()} ([rmsnorm, bias "
                               f"{'on' if self.bias is not None else 'off'}]); a state of another norm kind or bias setting is refused")

    def extra_repr(self):
        return f"{self.normalized_shape}, eps={self.eps}, bias={self.bias is not None}"


def _norm_args(norm, norm_bias):
    """TfmModel's norm / norm_bias keywords -> (kind, bias) in the canonical form (bias None -> the kind's default). Refused
    (ValueError): an unknown kind, a non-bool bias, layernorm without bias (not built, S2B-1 (1))."""
    if norm not in NORM_KINDS:
        raise ValueError(f"norm must be one of {NORM_KINDS}, got {norm!r}")
    if norm_bias is None:
        norm_bias = NORM_BIAS_DEFAULT[norm]
    if not isinstance(norm_bias, bool):
        raise ValueError(f"norm_bias must be a bool or None, got {norm_bias!r}")
    if norm == NORM_KINDS[0] and not norm_bias:
        raise ValueError("norm: layernorm without bias is not built (step 2b, S2B-1 (1))")
    return norm, norm_bias


def _norm_config_in(cfg, norm, norm_bias):
    """The config a non-default-norm TfmModel validates (spec v1 has no RMSNorm, S2B-1 (4)): cfg's norm block without "kind" /
    "bias", so spec v1 fills kind "layernorm" and checks eps. Accepted norm blocks: absent, kind "layernorm" without "bias" (a
    v1 config; the keyword gives the kind), or this model's own (kind and bias equal to the keywords: an RMS model's config).
    Anything else is refused (ValueError)."""
    if not isinstance(cfg, dict) or not isinstance(cfg.get("norm"), dict):
        return cfg                                   # validate_arch decides (a missing norm block gets the defaults)
    nb = cfg["norm"]
    kind = nb.get("kind", NORM_KINDS[0])
    if kind == norm:
        if nb.get("bias") is not norm_bias:
            raise ValueError(f"config norm block {nb!r} does not match norm={norm!r}, norm_bias={norm_bias!r}")
    elif kind != NORM_KINDS[0] or "bias" in nb:
        raise ValueError(f"config norm block {nb!r} does not match norm={norm!r}, norm_bias={norm_bias!r}")
    return dict(cfg, norm={k: v for k, v in nb.items() if k not in ("kind", "bias")})


def _norm_config_out(c, norm, norm_bias):
    """model.config of a non-default-norm model: the canonical v1 config with norm = {"kind", "eps", "bias"} (spec v1 refuses it:
    a rebuild without the keyword, export and every validating consumer fail loudly; S2B-1 (4))."""
    return dict(c, norm={"kind": norm, "eps": c["norm"]["eps"], "bias": norm_bias})


def _rms_params_of(params_of, model, blk):
    """model._forward_metal's params_of under a non-default norm: the 12 tensors, None RMS biases -> 0-element (S2B-1 (5))."""
    from .metal import norm_params
    return norm_params(params_of(blk), model, blk.ln1.weight)


class _Block(nn.Module):
    def __init__(self, d, H, dh, attn_bias, ffn_kind, h, ffn_bias, eps, dropout, attn_dropout, backend, device, dtype):
        super().__init__()
        kw = dict(device=device, dtype=dtype)
        g = S.ffn_gate(ffn_kind)
        self.ln1 = nn.LayerNorm(d, eps=eps, **kw)
        self.qkv = nn.Linear(d, 3 * H * dh, bias=attn_bias, **kw)
        self.proj = nn.Linear(H * dh, d, bias=attn_bias, **kw)
        self.ln2 = nn.LayerNorm(d, eps=eps, **kw)
        self.ff1 = nn.Linear(d, g * h, bias=ffn_bias, **kw)
        self.ff2 = nn.Linear(h, d, bias=ffn_bias, **kw)
        self.drop = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.H, self.dh, self.h, self.ffn_kind, self.backend = H, dh, h, ffn_kind, backend


class TfmModel(nn.Module):
    """config: an nnx-tfm config of kind 'tfm' (dict / JSON text; 'weights' optional and ignored).
    forward(x_ctx [B, >=ctxDim], x_cand [B, K, >=candDim] or None) -> Out(cand=[B, K, nCand] or None, ctx=[B, nCtx] or None)."""

    def __init__(self, config, dropout=0.0, attn_dropout=0.0, rsilu_backend="auto", device=None, dtype=None,
                 block_backend="torch", metal_tuning=None, norm="layernorm", norm_bias=None):
        super().__init__()
        cfg = S._to_object(config) if isinstance(config, (str, bytes, bytearray)) else config
        norm, norm_bias = _norm_args(norm, norm_bias)          # step 2b (S2B-1 (4)): the norm comes as keywords, outside spec v1
        if norm != NORM_KINDS[0]:
            cfg = _norm_config_in(cfg, norm, norm_bias)
        c, _ = IO.validate_arch(cfg)
        if c["kind"] != "tfm":
            raise NnxError("E_STATE", "kind", "TfmModel needs kind 'tfm'")
        self.config = c
        if norm != NORM_KINDS[0]:
            self.config = c = _norm_config_out(c, norm, norm_bias)
        self.norm, self.norm_bias = norm, norm_bias            # the attributes are the truth (BlockShape.from_model, reference)
        A = c["attention"]
        d, H, dh = c["d"], A["heads"], A["headDim"]
        self.d, self.H, self.dh, self.HD, self.L = d, H, dh, H * dh, c["layers"]
        self.C = len(c["tokens"]["ctx"])
        self.ffn_kind, self.h = c["ffn"]["kind"], c["ffn"]["hidden"]
        self.eps = c["norm"]["eps"]
        self.has_cand = "cand" in c["tokens"]
        self.pooled = self.has_cand and c["outputs"]["cand"]["pooled"]
        self.n_cand = c["outputs"]["cand"]["n"] if self.has_cand else 0
        self.n_ctx = c["outputs"]["ctx"]["n"] if "ctx" in c["outputs"] else 0
        self.need_pool = self.pooled or self.n_ctx > 0
        self.ctx_dim = c["inputs"]["ctx"]
        self.cand_dim = c["inputs"].get("cand", 0)
        self.rsilu_backend = rsilu_backend
        if self.ffn_kind == "rswiglu":
            rsilu_module()
        elif self.ffn_kind == "qswiglu":
            qsilu_module()
        self.emulate_f32 = False
        kw = dict(device=device, dtype=dtype)
        self.proj = nn.ModuleList([nn.Linear(p["in"], d, bias=p["bias"], **kw) for p in c["projections"]])
        pidx = {p["name"]: i for i, p in enumerate(c["projections"])}
        if c["typeEmbedding"]:
            self.type_ctx = nn.Parameter(torch.randn(self.C, d, **kw) * 0.02)
            self.type_cand = nn.Parameter(torch.randn(1, d, **kw) * 0.02) if self.has_cand else None
        else:
            self.type_ctx = self.type_cand = None
        self.blocks = nn.ModuleList([_Block(d, H, dh, A["bias"], self.ffn_kind, self.h, c["ffn"]["bias"], self.eps, dropout, attn_dropout,
                                            rsilu_backend, device, dtype) for _ in range(self.L)])
        self.lnf = nn.LayerNorm(d, eps=self.eps, **kw)
        if norm != NORM_KINDS[0]:                              # step 2b: the RMS modules take the LayerNorms' places (same order)
            for blk in self.blocks:
                blk.ln1 = RMSNorm(d, self.eps, norm_bias, **kw)
                blk.ln2 = RMSNorm(d, self.eps, norm_bias, **kw)
            self.lnf = RMSNorm(d, self.eps, norm_bias, **kw)
        if self.has_cand:
            self.head_cand = nn.Linear(d, self.n_cand, **kw)
            if self.pooled:
                bound = 1.0 / math.sqrt(d)
                self.head_cand_pool = nn.Parameter(torch.empty(self.n_cand, d, **kw).uniform_(-bound, bound))
            else:
                self.head_cand_pool = None
        if self.n_ctx:
            self.head_ctx = nn.Linear(d, self.n_ctx, **kw)
        self._plans = {}
        self._make_plan("ctx", c["tokens"]["ctx"], pidx)
        if self.has_cand:
            self._make_plan("cand", [c["tokens"]["cand"]], pidx)
        # Metal block (DESIGN-metal.md §2.1): "torch" (default: forward() is unchanged), "metal" (raise E_UNSUPPORTED when it
        # cannot run), "auto" (fall back to PyTorch, reason in block_backend_info()). Only plain data lives on the model: the
        # token of its registered configuration (nnx_tfm.metal.plan); NNX_METAL_TUNING / NNX_METAL_DISABLE are read once here.
        if block_backend not in ("torch", "metal", "auto"):
            raise ValueError(f"block_backend must be 'torch', 'metal' or 'auto', got {block_backend!r}")
        self.block_backend = block_backend
        self.metal_tuning = metal_tuning
        self._metal_token = None
        if block_backend != "torch":
            from . import metal as MT
            from .metal import plan as MTP
            self._metal_token = MTP.register_model(MT.BlockShape.from_model(self), block_backend, metal_tuning, rsilu_backend)

    # gather plans: per projection, the column indices of every part that uses it and where its output goes (token, part)
    def _make_plan(self, which, toks, pidx):
        kmax = max(1, max(len(t["parts"]) for t in toks))
        has = torch.zeros(len(toks), kmax, dtype=torch.bool)
        per = collections.defaultdict(list)
        for t, tok in enumerate(toks):
            for k, pt in enumerate(tok["parts"]):
                cols = [j for a, b in pt["cols"] for j in range(a, b)]
                per[pidx[pt["proj"]]].append((t, k, cols))
                has[t, k] = True
        plan = []
        for pi in sorted(per):
            items = per[pi]
            name = f"_plan_{which}_{pi}"
            self.register_buffer(name + "_cols", torch.tensor([it[2] for it in items], dtype=torch.long), persistent=False)
            self.register_buffer(name + "_tok", torch.tensor([it[0] for it in items], dtype=torch.long), persistent=False)
            self.register_buffer(name + "_part", torch.tensor([it[1] for it in items], dtype=torch.long), persistent=False)
            plan.append((pi, name))
        self.register_buffer(f"_has_{which}", has, persistent=False)
        self._plans[which] = (plan, len(toks), kmax)

    def _R(self, t):
        return t.float().to(t.dtype) if self.emulate_f32 else t

    def _tokens(self, which, x, types):
        """x [..., >=dim] -> tokens [..., n, d] (§5.2 (2): part 0 + type, then each further part, rounded after each step)."""
        plan, n, kmax = self._plans[which]
        lead = x.shape[:-1]
        X = x.reshape(-1, x.shape[-1])
        P = X.new_zeros(X.shape[0], n, kmax, self.d)
        for pi, name in plan:
            cols, ti, ki = getattr(self, name + "_cols"), getattr(self, name + "_tok"), getattr(self, name + "_part")
            lin = self.proj[pi]
            P = P.index_put((torch.arange(X.shape[0], device=X.device)[:, None], ti[None, :], ki[None, :]),
                            F.linear(X[:, cols], lin.weight, lin.bias))
        has = getattr(self, f"_has_{which}")
        tok = P[:, :, 0]
        if types is not None:
            tok = tok + types
        tok = self._R(tok)
        for k in range(1, kmax):
            tok = torch.where(has[:, k, None], self._R(tok + P[:, :, k]), tok)
        return tok.reshape(*lead, n, self.d)

    def _ffn(self, blk, x):
        hid = self._R(_ffn_act(self.ffn_kind, blk.ff1(self._R(blk.ln2(x))), self.h, self.rsilu_backend,
                               exact_f32=self.emulate_f32 and self.ffn_kind in ("rswiglu", "qswiglu")))
        return self._R(x + blk.drop(blk.ff2(hid)))

    def _heads(self, t):  # [B, n, HD] -> [B, H, n, dh]
        return t.reshape(*t.shape[:-1], self.H, self.dh).transpose(-3, -2)

    def context_cache(self, x_ctx):
        """x_ctx [B, >=ctxDim] -> dict(k=[L x [B, H, C, dh]], v=..., m=[B, d] or None, u=[B, nCand] or None, ctx=[B, nCtx] or None)."""
        R = self._R
        x = x_ctx[..., :self.ctx_dim]
        ctx = self._tokens("ctx", x, self.type_ctx)
        ks, vs = [], []
        scale = 1.0 / math.sqrt(self.dh)
        HD = self.HD
        for l, blk in enumerate(self.blocks):
            qkv = R(blk.qkv(R(blk.ln1(ctx))))
            q, k, v = (self._heads(t) for t in qkv.split(HD, dim=-1))
            ks.append(k)
            vs.append(v)
            if l == self.L - 1 and not self.need_pool:
                break
            a = blk.attn_drop(torch.softmax((q @ k.transpose(-1, -2)) * scale, dim=-1))
            o = R((a @ v).transpose(-3, -2).reshape(*ctx.shape[:-1], HD))
            ctx = R(ctx + blk.drop(blk.proj(o)))
            ctx = self._ffn(blk, ctx)
        out = {"k": ks, "v": vs, "m": None, "u": None, "ctx": None}
        if self.need_pool:
            m = R(R(self.lnf(ctx)).mean(dim=-2))
            out["m"] = m
            if self.n_ctx:
                out["ctx"] = R(self.head_ctx(m))
            if self.pooled:
                out["u"] = F.linear(m, self.head_cand_pool, self.head_cand.bias)
        return out

    def cand_from_cache(self, cache, x_cand):
        """x_cand [B, K, >=candDim] -> [B, K, nCand]."""
        if not self.has_cand:
            raise NnxError("E_STATE", "", "this model has no candidate head")
        R = self._R
        x = x_cand[..., :self.cand_dim]
        c = self._tokens("cand", x, self.type_cand)[..., 0, :]  # [B, K, d]
        scale = 1.0 / math.sqrt(self.dh)
        HD = self.HD
        for l, blk in enumerate(self.blocks):
            qkv = R(blk.qkv(R(blk.ln1(c))))
            q, k, v = (self._heads(t) for t in qkv.split(HD, dim=-1))  # [B, H, K, dh]
            Kc, Vc = cache["k"][l], cache["v"][l]                       # [B, H, C, dh]
            s_ctx = (q @ Kc.transpose(-1, -2)) * scale                   # [B, H, K, C]
            s_self = (q * k).sum(dim=-1, keepdim=True) * scale           # [B, H, K, 1]
            a = blk.attn_drop(torch.softmax(torch.cat([s_ctx, s_self], dim=-1), dim=-1))
            o = a[..., :-1] @ Vc + a[..., -1:] * v
            o = R(o.transpose(-3, -2).reshape(*c.shape[:-1], HD))
            c = R(c + blk.drop(blk.proj(o)))
            c = self._ffn(blk, c)
        h = R(self.lnf(c))
        if self.pooled:
            return R(F.linear(h, self.head_cand.weight) + cache["u"][..., None, :])
        return R(self.head_cand(h))

    def forward(self, x_ctx, x_cand=None):
        if self._metal_token is not None:
            return self._forward_metal(x_ctx, x_cand)
        cache = self.context_cache(x_ctx)
        y = self.cand_from_cache(cache, x_cand) if (self.has_cand and x_cand is not None) else None
        return Out(cand=y, ctx=cache["ctx"])

    # ---------------------------------------------------------------- Metal block (DESIGN-metal.md §2, §4.1, §4.6)
    def _metal_state(self, x_ctx):
        p = self.lnf.weight
        dtype = "emulate_f32" if self.emulate_f32 else str(p.dtype)
        dropout = self.training and any(b.drop.p > 0 or b.attn_drop.p > 0 for b in self.blocks)
        return p.device.type, dtype, dropout

    def _forward_metal(self, x_ctx, x_cand):
        from .metal import plan as MTP, ops as MTO, params_of
        if self.norm != NORM_KINDS[0]:                         # step 2b (S2B-1 (5)): None RMS biases -> 0-element op arguments
            params_of = functools.partial(_rms_params_of, params_of, self)
        want_cand = self.has_cand and x_cand is not None
        B = x_ctx.shape[0]
        K = x_cand.shape[1] if want_cand else 0
        if not self.need_pool and K == 0:   # nothing to output: no block runs (§4.6)
            y = x_ctx.new_zeros((B, 0, self.n_cand)) if want_cand else None
            return Out(cand=y, ctx=None)
        device, dtype, dropout = self._metal_state(x_ctx)
        train = torch.is_grad_enabled() and (x_ctx.requires_grad or (want_cand and x_cand.requires_grad)
                                             or any(p.requires_grad for p in self.blocks.parameters()))
        functorch = False
        if not torch.compiler.is_compiling():
            fw = getattr(getattr(torch._C, "_functorch", None), "is_functorch_wrapped_tensor", None)
            functorch = bool(fw is not None and (fw(x_ctx) or (want_cand and fw(x_cand))))
        key = MTP.plan_model(self._metal_token, B, self.C, K, train, device, dtype, dropout, functorch)
        if not key:
            cache = self.context_cache(x_ctx)
            y = self.cand_from_cache(cache, x_cand) if want_cand else None
            return Out(cand=y, ctx=cache["ctx"])
        R = self._R
        d, C = self.d, self.C
        ctx = self._tokens("ctx", x_ctx[..., :self.ctx_dim], self.type_ctx)          # [B, C, d]
        rows = [ctx.reshape(B * C, d)]
        if K:
            cand = self._tokens("cand", x_cand[..., :self.cand_dim], self.type_cand)[..., 0, :]   # [B, K, d]
            rows.append(cand.reshape(B * K, d))
        X = torch.cat(rows, dim=0) if len(rows) > 1 else rows[0].contiguous()
        kv_last = (not self.need_pool) and K > 0
        for l, blk in enumerate(self.blocks):
            out = MTO.call(key, X, params_of(blk), B, C, K, kv_last and l == self.L - 1, train)
            X = out[0] if train else out
        if kv_last:
            ctx_h, cand_h = None, X.view(B, K, d)
        else:
            ctx_h, cand_h = X[:B * C].view(B, C, d), X[B * C:].view(B, K, d)
        out_ctx, u = None, None
        if self.need_pool:
            m = R(R(self.lnf(ctx_h)).mean(dim=-2))
            if self.n_ctx:
                out_ctx = R(self.head_ctx(m))
            if self.pooled:
                u = F.linear(m, self.head_cand_pool, self.head_cand.bias)
        y = None
        if want_cand:
            h = R(self.lnf(cand_h))
            y = R(F.linear(h, self.head_cand.weight) + u[..., None, :]) if self.pooled else R(self.head_cand(h))
        return Out(cand=y, ctx=out_ctx)

    def metal_prepare(self, B, C=None, K=0, train=True):
        """Plan (and, with metal_tuning="tune", tune) the Metal block for batch shape (B, C, K) eagerly, before torch.compile
        traces the model (DESIGN-metal.md §2.3). Returns the plan key ("" = the PyTorch path); None for block_backend 'torch'."""
        if self._metal_token is None:
            return None
        from .metal import plan as MTP
        p = self.lnf.weight
        dtype = "emulate_f32" if self.emulate_f32 else str(p.dtype)
        return MTP.prepare_model(self._metal_token, B, self.C if C is None else C, K, train, p.device.type, dtype)

    def block_backend_info(self):
        """The latest planning decision (DESIGN-metal.md §2.1): requested / used / reason / shape / tuning / path / source_sha256
        / env ..."""
        if self._metal_token is None:
            return {"requested": "torch", "used": "torch", "reason": None}
        from .metal import plan as MTP
        return MTP.model_info(self._metal_token)

    def tensor_dict(self):
        """name (DESIGN.md §2.6) -> tensor, in the canonical order."""
        c = self.config
        m = {}
        for i, p in enumerate(c["projections"]):
            m[f"proj.{p['name']}.weight"] = self.proj[i].weight
            if p["bias"]:
                m[f"proj.{p['name']}.bias"] = self.proj[i].bias
        if self.type_ctx is not None:
            m["type_emb.ctx"] = self.type_ctx
            if self.type_cand is not None:
                m["type_emb.cand"] = self.type_cand
        for l, blk in enumerate(self.blocks):
            b = f"blocks.{l}."
            for nm, mod in (("ln1", blk.ln1), ("attn.qkv", blk.qkv), ("attn.proj", blk.proj), ("ln2", blk.ln2), ("ffn.ff1", blk.ff1), ("ffn.ff2", blk.ff2)):
                m[b + nm + ".weight"] = mod.weight
                if mod.bias is not None:
                    m[b + nm + ".bias"] = mod.bias
        m["lnf.weight"], m["lnf.bias"] = self.lnf.weight, self.lnf.bias
        if self.has_cand:
            m["head.cand.weight"] = self.head_cand.weight
            if self.pooled:
                m["head.cand.pool_weight"] = self.head_cand_pool
            m["head.cand.bias"] = self.head_cand.bias
        if self.n_ctx:
            m["head.ctx.weight"], m["head.ctx.bias"] = self.head_ctx.weight, self.head_ctx.bias
        if self.norm != NORM_KINDS[0]:                         # step 2b (S2B-1 (4)): the own layout, outside the spec
            return self._rms_tensor_dict(m)
        lay = S.layout_of(dict(self.config, weights=IO.arch_placeholder_weights()))
        order = [t["name"] for t in lay["tensors"]]
        assert sorted(order) == sorted(m), (sorted(set(order) ^ set(m)))
        return collections.OrderedDict((n, m[n]) for n in order)

    def _rms_tensor_dict(self, m):
        """Step 2b: the tensor layout of a non-default-norm model (not in spec v1; spec step 4): spec v1's canonical order and
        shapes with every absent norm bias (blocks.<l>.ln1.bias, blocks.<l>.ln2.bias, lnf.bias when norm_bias is off) left out."""
        v1 = dict(self.config, norm={"kind": NORM_KINDS[0], "eps": self.config["norm"]["eps"]}, weights=IO.arch_placeholder_weights())
        m = {n: t for n, t in m.items() if t is not None}
        order = [t["name"] for t in S.layout_of(v1)["tensors"] if t["name"] in m]
        assert sorted(order) == sorted(m), (sorted(set(order) ^ set(m)))
        return collections.OrderedDict((n, m[n]) for n in order)

    def load_tensors(self, tensors):
        td = self.tensor_dict()
        with torch.no_grad():
            for n, p in td.items():
                v = torch.as_tensor(np.asarray(tensors[n], dtype=np.float32)).reshape(p.shape)
                p.copy_(v.to(device=p.device, dtype=p.dtype))
        return self


class MlpModel(nn.Module):
    """config of kind 'mlp': x [..., >=inputs] -> [..., n]; hidden activation relu, rsilu or qsilu (1.4.0)."""

    def __init__(self, config, rsilu_backend="auto", device=None, dtype=None):
        super().__init__()
        cfg = S._to_object(config) if isinstance(config, (str, bytes, bytearray)) else config
        c, _ = IO.validate_arch(cfg)
        if c["kind"] != "mlp":
            raise NnxError("E_STATE", "kind", "MlpModel needs kind 'mlp'")
        self.config = c
        self.dims = [c["inputs"]["x"]] + list(c["hidden"]) + [c["outputs"]["n"]]
        self.act = c["act"]
        self.rsilu_backend = rsilu_backend
        if self.act == "rsilu":
            rsilu_module()
        elif self.act == "qsilu":
            qsilu_module()
        self.emulate_f32 = False
        self.layers = nn.ModuleList([nn.Linear(self.dims[l], self.dims[l + 1], bias=c["bias"], device=device, dtype=dtype)
                                     for l in range(len(self.dims) - 1)])

    def _R(self, t):
        return t.float().to(t.dtype) if self.emulate_f32 else t

    def forward(self, x):
        h = x[..., :self.dims[0]]
        for l, lin in enumerate(self.layers):
            s = lin(h)
            if l + 1 < len(self.layers):
                s = self.activation(s)
            h = self._R(s)
        return h

    def activation(self, s):
        """The hidden layers' activation: relu, rsilu (rsilu.py) or qsilu (qsilu.py, 1.4.0) with the model's rsilu_backend.
        On float64 CPU tensors (eager / naive / auto) rsilu and qsilu give the canonical double results (= C rsilu_d / qsilu_d)."""
        if self.act == "relu":
            return torch.relu(s)
        if self.act == "rsilu":
            return _RS.rsilu(s, backend=self.rsilu_backend)
        if self.act == "qsilu":
            return _QS.qsilu(s, backend=self.rsilu_backend)
        raise NnxError("E_VALUE", "act", f"unknown MLP activation {self.act!r}")

    def tensor_dict(self):
        m = collections.OrderedDict()
        for l, lin in enumerate(self.layers):
            m[f"mlp.{l}.weight"] = lin.weight
            if lin.bias is not None:
                m[f"mlp.{l}.bias"] = lin.bias
        return m

    def load_tensors(self, tensors):
        with torch.no_grad():
            for n, p in self.tensor_dict().items():
                p.copy_(torch.as_tensor(np.asarray(tensors[n], dtype=np.float32)).reshape(p.shape).to(device=p.device, dtype=p.dtype))
        return self


def model_from_config(config, **kw):
    cfg = S._to_object(config) if isinstance(config, (str, bytes, bytearray)) else config
    kind = cfg.get("kind") if isinstance(cfg, dict) else None
    if kind == "mlp" and (kw.get("norm") not in (None, NORM_KINDS[0]) or kw.get("norm_bias") not in (None, True)):
        raise ValueError(f"model_from_config: an mlp config has no norm (norm={kw.get('norm')!r}, norm_bias={kw.get('norm_bias')!r})")
    return MlpModel(cfg, **{k: v for k, v in kw.items() if k in ("rsilu_backend", "device", "dtype")}) if kind == "mlp" else TfmModel(cfg, **kw)


def export(model, json_path, meta=None, app=None, name=None, embed=False, overwrite=False):
    """Write the model (float32 values of its parameters) as json_path + .bin (or embedded base64). Reads the files back and checks
    them bit for bit. Returns dict(json, bin, sha256, modelId, params, bytes)."""
    if getattr(model, "norm", NORM_KINDS[0]) != NORM_KINDS[0]:      # step 2b (S2B-1 (4)): format version 1 has no RMSNorm
        raise NnxError("E_UNSUPPORTED", "norm", f"export: norm {model.norm!r} is not in format version 1 (spec step 4)")
    cfg = dict(model.config)
    if name is not None:
        cfg["name"] = name
    if meta is not None:
        cfg["meta"] = meta
    if app is not None:
        cfg["app"] = app
    tensors = {}
    for n, p in model.tensor_dict().items():
        a = p.detach().to("cpu")
        if a.dtype != torch.float32:
            a32 = a.float()
            if not torch.equal(a32.to(a.dtype), a):
                raise ValueError(f"export: parameter {n} has values that are not float32 (round the model to float32 first)")
            a = a32
        tensors[n] = a.numpy()
    return IO.write_model(cfg, tensors, json_path, embed=embed, overwrite=overwrite)


def load(json_path, device="cpu", dtype=None, **kw):
    """Model file -> TfmModel / MlpModel with its weights (eval mode). No pickle: JSON + raw float32 only."""
    if kw.get("norm", NORM_KINDS[0]) != NORM_KINDS[0]:            # step 2b (S2B-1 (4)): format version 1 has no RMSNorm
        raise NnxError("E_UNSUPPORTED", "norm", f"load: norm {kw['norm']!r} is not in format version 1 (spec step 4)")
    c, tensors, info = IO.read_model(json_path)
    m = model_from_config(c, device=device, dtype=dtype, **kw)
    m.load_tensors(tensors)
    m.eval()
    m.file_info = info
    return m


def param_groups(model, weight_decay, scope="matrix"):
    """AdamW parameter groups: parameters with ndim >= 2 (weights, type vectors, pool_weight) decay, 1-D ones do not."""
    if scope != "matrix":
        raise ValueError("scope: only 'matrix'")
    dec, nodec, seen = [], [], set()
    for p in model.parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        seen.add(id(p))
        (dec if p.ndim >= 2 else nodec).append(p)
    return [{"params": dec, "weight_decay": weight_decay}, {"params": nodec, "weight_decay": 0.0}]
