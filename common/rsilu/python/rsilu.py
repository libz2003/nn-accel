"""rsilu.py — RSiLU for PyTorch (single file: copy it into a project and `import rsilu`). torch >= 2.4; the metal backend
needs torch.mps.compile_shader (torch >= 2.6); tested on torch 2.13 only.

    RSiLU(x) = max(x, 0) + R(|x|),   R(t) = -t * N(t) / D(t)
    N(t) = 1 + n1 t + n2 t^2,   D(t) = 2 + d1 t + d2 t^2 + d3 t^3 + d4 t^4 + d5 t^5

A rational approximation of SiLU that minimizes the C^1 norm ||e||_inf + ||e'||_inf:
|RSiLU - SiLU| <= 2.6182e-4 and |RSiLU' - SiLU'| <= 2.2946e-4; RSiLU(0) = 0, RSiLU'(0) = 1/2.
Coefficients: ../coeffs.json (source record in ../provenance/). The same function is in ../c/rsilu.h and ../js/rsilu.js
(bit-identical to each other; rsilu_ref / rsilu_ref_f32 below are the same canonical double / float32 computations).

Functions
    rsilu(x, backend="auto")            elementwise RSiLU
    rswiglu(u, backend="auto")          u = [a | b] along the last dim (even size) -> rsilu(a) * b
    rswiglu(a, b, backend="auto")       the same gate with a, b as two tensors of the same shape
    rsilu_ref(x), rsilu_ref_deriv(x)    float64 numpy reference (canonical op order)
    rsilu_ref_f32(x), rsilu_ref_deriv_f32(x)   float32 numpy reference (same order, every op in float32)
Modules
    RSiLU(backend), RSwiGLU(backend) (gate only, input [..., 2h] -> [..., h]), RSwiGLUFFN(d, h, bias=True, backend)
Inputs must be floating point (TypeError otherwise).

Backends (all give RSiLU'(0) = 1/2)
    "metal"  two fused Metal kernels per function (forward; backward recomputes from the saved input), MPS only,
             float32, float16 and bfloat16 (Metal 3.1+); half types are computed in float32 inside the kernel.
             Registered as torch custom ops (rsilu::*) with autograd and vmap rules, so it works inside torch.compile
             (no graph breaks; opaque to inductor) and under torch.func.vmap; torch.func.grad / jacrev raise (torch's
             custom-op autograd does not support them; "auto" uses "eager" there). First-order only.
             float32 forward = rsilu_ref_f32 = C rsilu_f = JS rsiluF32 bit for bit, except float32 denormal inputs/outputs
             (the GPU flushes them to zero).
    "eager"  torch.autograd.Function with the analytic backward; any device / dtype; torch.func works. Under
             torch.compile dynamo inlines it and inductor fuses forward and backward with the surrounding ops (no graph
             breaks): the best choice inside a compiled model. float16 / bfloat16 are computed in float32 (D(t) overflows
             half precision at |x| > ~23).
    "naive"  plain torch ops, autograd differentiates them (a reference; double backward works). t = |x| is written as
             where(x < 0, -x, x) + 0.0 so that autograd's slope at x = 0 gives the true 1/2; under torch.compile this
             makes it ~2x slower than "eager" (tests/out/bench_mps.json).
    "auto"   while torch.compile is tracing or inside torch.func transforms: "eager"; else "metal" for MPS tensors it has
             kernels for; else "eager" (on MPS with a one-time warning: eager there issues ~20 small kernels per call).
Double backward: "naive" and "eager" (gradgradcheck passes in float64); "metal" is first-order only.
CUDA: "eager" / "naive" are plain torch ops and should work, but were not tested (no CUDA machine).

Canonical evaluation order (all backends use it; float64 on CPU: eager/naive == rsilu_ref bit for bit; float32 on CPU
and MPS: eager/naive/metal forward == rsilu_ref_f32 bit for bit; under torch.compile inductor may fuse mul+add):
    t = min(|x|, 1e6); N = (n2 t + n1) t + 1; D = ((((d5 t + d4) t + d3) t + d2) t + d1) t + 2 (separate mul/add);
    R = (-t N) / D; y = (x < 0 ? 0 : x) + R
Derivative: R'(t) = -q - t (N' - q D') / D with q = N / D; RSiLU'(x) = 1 + R'(t) if x > 0 else -R'(t).
Inf/NaN: NaN -> NaN, +inf -> +inf, -inf -> R(1e6) = -7.06e-13 (the 1e6 guard; SiLU(-inf) would be -0).
"""

import threading
import warnings

import torch
import torch.nn as nn

__all__ = ["rsilu", "rswiglu", "rsilu_ref", "rsilu_ref_deriv", "rsilu_ref_f32", "rsilu_ref_deriv_f32",
           "RSiLU", "RSwiGLU", "RSwiGLUFFN", "N_COEF", "D_COEF", "TMAX", "MAX_ABS_ERR", "MAX_ABS_DERIV_ERR",
           "metal_available", "metal_bf16_available"]

# ---------------------------------------------------------------- coefficients (exact doubles; repr strings)
N_REPR = ["1.0", "-0.16012941218618046", "0.006209027452172914"]
D_REPR = ["2.0", "0.6900671524446602", "0.31241229911831614", "0.14417665035299349", "-0.009610808819943344", "0.008789452745718808"]
N_COEF = [float(s) for s in N_REPR]
D_COEF = [float(s) for s in D_REPR]
_, N1, N2 = N_COEF
_, D1, D2, D3, D4, D5 = D_COEF
DN1 = 2.0 * N2                                   # N'(t) = N1 + DN1 t
DD1, DD2, DD3, DD4 = 2.0 * D2, 3.0 * D3, 4.0 * D4, 5.0 * D5   # D'(t) = D1 + DD1 t + DD2 t^2 + DD3 t^3 + DD4 t^4
TMAX = 1e6
MAX_ABS_ERR = 2.618179459650547e-4
MAX_ABS_DERIV_ERR = 2.2945815156092842e-4
_HALF = (torch.float16, torch.bfloat16)


# ---------------------------------------------------------------- float64 numpy reference
def rsilu_ref(x):
    """Canonical RSiLU in float64 numpy (separate ufuncs = separately rounded ops; equals C rsilu_d / JS rsilu bit for bit)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        t = np.abs(x)
        t = np.where(t > TMAX, TMAX, t)
        N = N2 * t + N1
        N = N * t + 1.0
        D = D5 * t + D4
        D = D * t + D3
        D = D * t + D2
        D = D * t + D1
        D = D * t + 2.0
        R = (-t * N) / D
        return np.where(x < 0, 0.0, x) + R


def rsilu_ref_deriv(x):
    """Canonical RSiLU'(x) in float64 numpy (equals C rsilu_d_deriv / JS rsiluDeriv bit for bit); 1/2 at x = 0."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        t = np.abs(x)
        t = np.where(t > TMAX, TMAX, t)
        N = N2 * t + N1
        N = N * t + 1.0
        D = D5 * t + D4
        D = D * t + D3
        D = D * t + D2
        D = D * t + D1
        D = D * t + 2.0
        Np = DN1 * t + N1
        Dp = DD4 * t + DD3
        Dp = Dp * t + DD2
        Dp = Dp * t + DD1
        Dp = Dp * t + D1
        q = N / D
        Rp = -q - (t * (Np - q * Dp)) / D
        return np.where(x > 0, 1.0 + Rp, -Rp)


def _ref32(x, deriv):
    import numpy as np
    f = np.float32
    x = np.asarray(x, dtype=f)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        t = np.abs(x)
        t = np.where(t > f(TMAX), f(TMAX), t)
        N = f(N2) * t + f(N1)
        N = N * t + f(1.0)
        D = f(D5) * t + f(D4)
        D = D * t + f(D3)
        D = D * t + f(D2)
        D = D * t + f(D1)
        D = D * t + f(2.0)
        if not deriv:
            return (np.where(x < 0, f(0.0), x) + (-t * N) / D).astype(f)
        Np = f(DN1) * t + f(N1)
        Dp = f(DD4) * t + f(DD3)
        Dp = Dp * t + f(DD2)
        Dp = Dp * t + f(DD1)
        Dp = Dp * t + f(D1)
        q = N / D
        Rp = -q - (t * (Np - q * Dp)) / D
        return np.where(x > 0, f(1.0) + Rp, -Rp).astype(f)


def rsilu_ref_f32(x):
    """Canonical float32 RSiLU in numpy (every op in float32, float32-rounded coefficients). Equals C rsilu_f / JS rsiluF32
    bit for bit, and the float32 forward of every backend here (metal: except float32 denormals, flushed on the GPU)."""
    return _ref32(x, False)


def rsilu_ref_deriv_f32(x):
    """Canonical float32 RSiLU'(x) (the order of rsilu_ref_deriv, every op in float32): what the float32 "eager" backward
    and the metal backward compute (no C/JS counterpart)."""
    return _ref32(x, True)


# ---------------------------------------------------------------- plain torch ops ("naive", and the eager forward)
def _t(x):
    """t = min(|x|, 1e6). Written as where(x < 0, -x, x) + 0.0 instead of abs(x): the same value (the + 0.0 turns -0 into
    +0, like fabs), but autograd's slope at x = +-0 is then 1 (the x branch) instead of abs'(0) = 0, so "naive" gets the
    true RSiLU'(0) = 1 + R'(0) = 1/2. clamp_max keeps NaN."""
    return (torch.where(x < 0, -x, x) + 0.0).clamp_max(TMAX)


def _plain(x):
    t = _t(x)
    N = t * N2 + N1
    N = N * t + 1.0
    D = t * D5 + D4
    D = D * t + D3
    D = D * t + D2
    D = D * t + D1
    D = D * t + 2.0
    return torch.where(x < 0, 0.0, x) + (-t * N) / D


def _plain_deriv(x, want_s=False):
    """(RSiLU'(x), RSiLU(x) or None); the value uses exactly the forward's ops (so it equals _plain(x))."""
    t = _t(x)
    N = t * N2 + N1
    N = N * t + 1.0
    D = t * D5 + D4
    D = D * t + D3
    D = D * t + D2
    D = D * t + D1
    D = D * t + 2.0
    Np = t * DN1 + N1
    Dp = t * DD4 + DD3
    Dp = Dp * t + DD2
    Dp = Dp * t + DD1
    Dp = Dp * t + D1
    q = N / D
    Rp = -q - (t * (Np - q * Dp)) / D
    s = torch.where(x < 0, 0.0, x) + (-t * N) / D if want_s else None
    return torch.where(x > 0, 1.0 + Rp, -Rp), s


def _up(x):
    return x.float() if x.dtype in _HALF else x


def _naive_rsilu(x):
    if x.dtype in _HALF:
        return _plain(x.float()).to(x.dtype)
    return _plain(x)


# ---------------------------------------------------------------- "eager": autograd.Function, analytic backward
class _RSiLUFn(torch.autograd.Function):
    generate_vmap_rule = True        # torch.func.vmap / grad / jacrev work (forward and backward are plain torch ops)

    @staticmethod
    def forward(x):
        return _plain(_up(x)).to(x.dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        ds, _ = _plain_deriv(_up(x))
        return (_up(g) * ds).to(x.dtype)


class _RSwiGLUFn(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(a, b):
        return (_plain(_up(a)) * _up(b)).to(a.dtype)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        ds, s = _plain_deriv(_up(a), want_s=ctx.needs_input_grad[1])
        g32 = _up(g)
        ga = (g32 * _up(b) * ds).to(a.dtype) if ctx.needs_input_grad[0] else None
        gb = (g32 * s).to(b.dtype) if ctx.needs_input_grad[1] else None
        return ga, gb


# ---------------------------------------------------------------- "metal": fused kernels (MPS)
def _f32lit(x):
    import struct
    v = struct.unpack("<f", struct.pack("<f", x))[0]
    return repr(v) + "f"


_METAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;
// No mul+add contraction: with it the float32 forward differs from C rsilu_f / JS rsiluF32 in about a quarter of all inputs; without it
// the forward equals them bit for bit (except float32 denormals, which the GPU flushes to zero). Division is IEEE-exact.
#pragma METAL fp contract(off)
constant float N1 = %(N1)s, N2 = %(N2)s;
constant float D1 = %(D1)s, D2 = %(D2)s, D3 = %(D3)s, D4 = %(D4)s, D5 = %(D5)s;
constant float DN1 = %(DN1)s, DD1 = %(DD1)s, DD2 = %(DD2)s, DD3 = %(DD3)s, DD4 = %(DD4)s;
constant float TMAX = 1e6f;

// value and (optionally) derivative of RSiLU at x, all in float32, canonical op order
static inline float rs_t(float x) { float t = fabs(x); return t > TMAX ? TMAX : t; }
static inline float rs_val(float x) {
  float t = rs_t(x);
  float N = N2 * t + N1; N = N * t + 1.0f;
  float D = D5 * t + D4; D = D * t + D3; D = D * t + D2; D = D * t + D1; D = D * t + 2.0f;
  float R = (-t * N) / D;
  return (x < 0.0f ? 0.0f : x) + R;
}
static inline float rs_der(float x, thread float &s) {
  float t = rs_t(x);
  float N = N2 * t + N1; N = N * t + 1.0f;
  float D = D5 * t + D4; D = D * t + D3; D = D * t + D2; D = D * t + D1; D = D * t + 2.0f;
  float Np = DN1 * t + N1;
  float Dp = DD4 * t + DD3; Dp = Dp * t + DD2; Dp = Dp * t + DD1; Dp = Dp * t + D1;
  float q = N / D;
  float Rp = -q - (t * (Np - q * Dp)) / D;
  s = (x < 0.0f ? 0.0f : x) + (-t * N) / D;
  return x > 0.0f ? 1.0f + Rp : -Rp;
}

#define RS_KERNELS(T, SUF)                                                                                         \
kernel void rsilu_fwd_##SUF(device T* y [[buffer(0)]], device const T* x [[buffer(1)]],                         \
                            uint i [[thread_position_in_grid]]) {                                              \
  y[i] = T(rs_val(float(x[i])));                                                                               \
}                                                                                                              \
kernel void rsilu_bwd_##SUF(device T* gx [[buffer(0)]], device const T* x [[buffer(1)]],                        \
                            device const T* g [[buffer(2)]], uint i [[thread_position_in_grid]]) {             \
  float s; float ds = rs_der(float(x[i]), s);                                                                  \
  gx[i] = T(float(g[i]) * ds);                                                                                 \
}                                                                                                              \
kernel void rswiglu_fwd_##SUF(device T* hid [[buffer(0)]], device const T* u [[buffer(1)]],                     \
                              constant uint& H [[buffer(2)]], uint i [[thread_position_in_grid]]) {           \
  uint row = i / H, j = i - row * H, ia = row * 2u * H + j;                                                    \
  hid[i] = T(rs_val(float(u[ia])) * float(u[ia + H]));                                                         \
}                                                                                                              \
kernel void rswiglu_bwd_##SUF(device T* gu [[buffer(0)]], device const T* u [[buffer(1)]],                      \
                              device const T* g [[buffer(2)]], constant uint& H [[buffer(3)]],                 \
                              uint i [[thread_position_in_grid]]) {                                            \
  uint row = i / H, j = i - row * H, ia = row * 2u * H + j;                                                    \
  float a = float(u[ia]), b = float(u[ia + H]), gg = float(g[i]);                                              \
  float s; float ds = rs_der(a, s);                                                                            \
  gu[ia] = T(gg * b * ds);                                                                                     \
  gu[ia + H] = T(gg * s);                                                                                      \
}                                                                                                              \
kernel void rswiglu_ab_fwd_##SUF(device T* hid [[buffer(0)]], device const T* a [[buffer(1)]],                    \
                               device const T* b [[buffer(2)]], uint i [[thread_position_in_grid]]) {          \
  hid[i] = T(rs_val(float(a[i])) * float(b[i]));                                                               \
}                                                                                                              \
kernel void rswiglu_ab_bwd_##SUF(device T* ga [[buffer(0)]], device T* gb [[buffer(1)]],                          \
                               device const T* a [[buffer(2)]], device const T* b [[buffer(3)]],               \
                               device const T* g [[buffer(4)]], uint i [[thread_position_in_grid]]) {          \
  float gg = float(g[i]);                                                                                      \
  float s; float ds = rs_der(float(a[i]), s);                                                                  \
  ga[i] = T(gg * float(b[i]) * ds);                                                                            \
  gb[i] = T(gg * s);                                                                                           \
}

RS_KERNELS(float, float)
RS_KERNELS(half, half)
""" % dict(N1=_f32lit(N1), N2=_f32lit(N2), D1=_f32lit(D1), D2=_f32lit(D2), D3=_f32lit(D3), D4=_f32lit(D4), D5=_f32lit(D5),
           DN1=_f32lit(DN1), DD1=_f32lit(DD1), DD2=_f32lit(DD2), DD3=_f32lit(DD3), DD4=_f32lit(DD4))
_METAL_SRC_BF16 = "\nRS_KERNELS(bfloat, bfloat)\n"   # bfloat needs Metal 3.1 (macOS 14+); without it bf16 uses "eager"

_METAL_DTYPES = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}
_lib = []
_lib_lock = threading.Lock()


def _metal_lib():
    """The compiled kernels (compiled once, thread-safe). Tries float/half/bfloat, falls back to float/half."""
    if not _lib:
        with _lib_lock:
            if not _lib:
                try:
                    lib, bf16 = torch.mps.compile_shader(_METAL_SRC + _METAL_SRC_BF16), True
                except Exception:  # noqa: BLE001  (old Metal: no bfloat)
                    lib, bf16 = torch.mps.compile_shader(_METAL_SRC), False
                _lib.append((lib, bf16))
    return _lib[0][0]


def metal_bf16_available():
    """True if the metal backend has bfloat16 kernels (Metal 3.1+). Compiles the kernels on first call."""
    if not metal_available():
        return False
    _metal_lib()
    return _lib[0][1]


_avail = []


def metal_available():
    """True if the MPS backend and torch.mps.compile_shader (torch >= 2.6) are usable."""
    if not _avail:
        _avail.append(_metal_available())
    return _avail[0]


def _metal_available():
    return (hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")
            and hasattr(torch.library, "custom_op"))


def _kname(base, t):
    return f"{base}_{_METAL_DTYPES[t.dtype]}"


def _check_metal(*ts):
    for t in ts:
        if t.device.type != "mps":
            raise ValueError(f"rsilu backend 'metal' needs MPS tensors, got {t.device}")
        if t.dtype not in _METAL_DTYPES or (t.dtype == torch.bfloat16 and not metal_bf16_available()):
            raise TypeError(f"rsilu backend 'metal' supports float32/float16 (and bfloat16 on Metal 3.1+), got {t.dtype} "
                            "(use backend='eager')")
        if t.numel() >= 2 ** 31:
            raise ValueError("rsilu backend 'metal': tensor too large for 32-bit indexing")


def _c(t):
    """Contiguous tensor for the kernels (which index the buffer as a flat contiguous array)."""
    return t.contiguous()


@torch.library.custom_op("rsilu::rsilu_fwd", mutates_args=(), device_types="mps")
def _op_rsilu_fwd(x: torch.Tensor) -> torch.Tensor:
    x = _c(x)
    y = torch.empty_like(x)
    if x.numel():
        getattr(_metal_lib(), _kname("rsilu_fwd", x))(y, x, threads=[x.numel()])
    return y


@_op_rsilu_fwd.register_fake
def _(x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("rsilu::rsilu_bwd", mutates_args=(), device_types="mps")
def _op_rsilu_bwd(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    x, g = _c(x), _c(g.to(x.dtype))
    gx = torch.empty_like(x)
    if x.numel():
        getattr(_metal_lib(), _kname("rsilu_bwd", x))(gx, x, g, threads=[x.numel()])
    return gx


@_op_rsilu_bwd.register_fake
def _(x, g):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _rsilu_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _rsilu_bwd(ctx, g):
    (x,) = ctx.saved_tensors
    return _op_rsilu_bwd(x, g)


_op_rsilu_fwd.register_autograd(_rsilu_bwd, setup_context=_rsilu_setup)


@torch.library.custom_op("rsilu::rswiglu_fwd", mutates_args=(), device_types="mps")
def _op_rswiglu_fwd(u: torch.Tensor) -> torch.Tensor:
    u = _c(u)
    H = u.shape[-1] // 2
    hid = torch.empty(u.shape[:-1] + (H,), device=u.device, dtype=u.dtype)
    if hid.numel():
        getattr(_metal_lib(), _kname("rswiglu_fwd", u))(hid, u, H, threads=[hid.numel()])
    return hid


@_op_rswiglu_fwd.register_fake
def _(u):
    return u.new_empty(u.shape[:-1] + (u.shape[-1] // 2,))


@torch.library.custom_op("rsilu::rswiglu_bwd", mutates_args=(), device_types="mps")
def _op_rswiglu_bwd(u: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    u, g = _c(u), _c(g.to(u.dtype))
    H = u.shape[-1] // 2
    gu = torch.empty_like(u)
    if g.numel():
        getattr(_metal_lib(), _kname("rswiglu_bwd", u))(gu, u, g, H, threads=[g.numel()])
    return gu


@_op_rswiglu_bwd.register_fake
def _(u, g):
    return torch.empty_like(u, memory_format=torch.contiguous_format)


def _rswiglu_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _rswiglu_bwd(ctx, g):
    (u,) = ctx.saved_tensors
    return _op_rswiglu_bwd(u, g)


_op_rswiglu_fwd.register_autograd(_rswiglu_bwd, setup_context=_rswiglu_setup)


@torch.library.custom_op("rsilu::rswiglu_ab_fwd", mutates_args=(), device_types="mps")
def _op_rswiglu_ab_fwd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = _c(a), _c(b)
    hid = torch.empty_like(a)
    if a.numel():
        getattr(_metal_lib(), _kname("rswiglu_ab_fwd", a))(hid, a, b, threads=[a.numel()])
    return hid


@_op_rswiglu_ab_fwd.register_fake
def _(a, b):
    return torch.empty_like(a, memory_format=torch.contiguous_format)


@torch.library.custom_op("rsilu::rswiglu_ab_bwd", mutates_args=(), device_types="mps")
def _op_rswiglu_ab_bwd(a: torch.Tensor, b: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a, b, g = _c(a), _c(b), _c(g.to(a.dtype))
    ga, gb = torch.empty_like(a), torch.empty_like(b)
    if a.numel():
        getattr(_metal_lib(), _kname("rswiglu_ab_bwd", a))(ga, gb, a, b, g, threads=[a.numel()])
    return ga, gb


@_op_rswiglu_ab_bwd.register_fake
def _(a, b, g):
    return torch.empty_like(a, memory_format=torch.contiguous_format), torch.empty_like(b, memory_format=torch.contiguous_format)


def _rswiglu_ab_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1])


def _rswiglu_ab_bwd(ctx, g):
    a, b = ctx.saved_tensors
    return _op_rswiglu_ab_bwd(a, b, g)


_op_rswiglu_ab_fwd.register_autograd(_rswiglu_ab_bwd, setup_context=_rswiglu_ab_setup)


def _vmap_rule(op, n_out):
    """torch.func.vmap rule for the (elementwise or last-dim) metal ops: put the batch dim first, broadcast unbatched args."""
    def rule(info, in_dims, *args):
        B = info.batch_size
        args = [a.movedim(d, 0) if d is not None else a.unsqueeze(0).expand((B,) + tuple(a.shape)) for a, d in zip(args, in_dims)]
        return op(*args), ((0,) * n_out if n_out > 1 else 0)
    return rule


if hasattr(_op_rsilu_fwd, "register_vmap"):
    for _op, _n in ((_op_rsilu_fwd, 1), (_op_rsilu_bwd, 1), (_op_rswiglu_fwd, 1), (_op_rswiglu_bwd, 1),
                    (_op_rswiglu_ab_fwd, 1), (_op_rswiglu_ab_bwd, 2)):
        _op.register_vmap(_vmap_rule(_op, _n))


# ---------------------------------------------------------------- dispatch
_BACKENDS = ("auto", "metal", "eager", "naive")


def _compiling():
    try:
        return torch.compiler.is_compiling()
    except AttributeError:  # very old torch
        return False


def _in_functorch(ts):
    """True inside torch.func transforms (vmap / grad / jacrev ...): their tensors are functorch wrappers."""
    try:
        f = torch._C._functorch.is_functorch_wrapped_tensor
    except AttributeError:
        return False
    return any(f(t) for t in ts)


_warned = set()


def _pick(backend, *ts):
    for t in ts:
        if not t.is_floating_point():
            raise TypeError(f"rsilu needs floating-point tensors, got {t.dtype}")
    if backend not in _BACKENDS:
        raise ValueError(f"unknown rsilu backend {backend!r}; one of {_BACKENDS}")
    if backend != "auto":
        return backend
    if _compiling():
        return "eager"   # dynamo inlines the autograd.Function; inductor fuses its forward and analytic backward
    t = ts[0]
    if t.device.type != "mps" or _in_functorch(ts):   # torch.func: the custom ops' autograd does not support grad transforms
        return "eager"
    if (t.dtype in _METAL_DTYPES and all(s.dtype == t.dtype for s in ts) and metal_available()
            and (t.dtype != torch.bfloat16 or metal_bf16_available())):
        return "metal"
    key = (t.dtype, tuple(s.dtype for s in ts))
    if key not in _warned:
        _warned.add(key)
        warnings.warn(f"rsilu: no metal kernel for {[str(s.dtype) for s in ts]} here (metal_available()={metal_available()}); "
                      "using the much slower 'eager' backend on MPS", stacklevel=3)
    return "eager"


def rsilu(x, backend="auto"):
    """RSiLU(x) elementwise. backend: "auto" | "metal" | "eager" | "naive" (see module doc)."""
    be = _pick(backend, x)
    if be == "metal":
        _check_metal(x)
        return _op_rsilu_fwd(x)
    if be == "eager":
        return _RSiLUFn.apply(x)
    return _naive_rsilu(x)


def rswiglu(a, b=None, backend="auto"):
    """SwiGLU gate with RSiLU, rsilu(a) * b. Two ways to call it:
        rswiglu(u)      u = [a | b] along the last dim (even size), e.g. ff1's fused output -> shape [..., size/2]
        rswiglu(a, b)   a, b two tensors of the same shape
    backend may be passed by keyword, or positionally after the tensors: rswiglu(u, "metal"), rswiglu(a, b, "metal").
    (With metal, non-contiguous a, b are copied first: if they are the two halves of one tensor u, rswiglu(u) avoids
    the copies.)"""
    if isinstance(b, str):                       # rswiglu(u, "metal")
        if backend != "auto":
            raise TypeError("rswiglu: backend given twice")
        b, backend = None, b
    if b is None:
        u = a
        if u.dim() == 0 or u.shape[-1] % 2:
            raise ValueError(f"rswiglu needs an even last dim, got shape {tuple(u.shape)}")
        be = _pick(backend, u)
        if be == "metal":
            _check_metal(u)
            return _op_rswiglu_fwd(u)
        a, b = u.chunk(2, dim=-1)
        if be == "eager":
            return _RSwiGLUFn.apply(a, b)
        return _naive_rsilu(a) * b
    if a.shape != b.shape:
        raise ValueError(f"rswiglu(a, b) needs a and b of the same shape, got {tuple(a.shape)} and {tuple(b.shape)}")
    be = _pick(backend, a, b)
    if be == "metal":
        _check_metal(a, b)
        if a.dtype != b.dtype:
            raise TypeError("rswiglu(a, b) metal: a and b must have the same dtype")
        return _op_rswiglu_ab_fwd(a, b)
    if be == "eager":
        return _RSwiGLUFn.apply(a, b)
    return _naive_rsilu(a) * b


# ---------------------------------------------------------------- modules
class RSiLU(nn.Module):
    def __init__(self, backend="auto"):
        super().__init__()
        self.backend = backend

    def forward(self, x):
        return rsilu(x, self.backend)

    def extra_repr(self):
        return f"backend={self.backend!r}"


class RSwiGLU(nn.Module):
    """Gate only: [..., 2h] -> [..., h] (first half a, second half b)."""

    def __init__(self, backend="auto"):
        super().__init__()
        self.backend = backend

    def forward(self, u):
        return rswiglu(u, backend=self.backend)

    def extra_repr(self):
        return f"backend={self.backend!r}"


class RSwiGLUFFN(nn.Module):
    """Linear(d, 2h) -> RSwiGLU gate -> Linear(h, d). ff1 rows 0..h-1 feed a, rows h..2h-1 feed b."""

    def __init__(self, d, h, bias=True, backend="auto", device=None, dtype=None):
        super().__init__()
        self.ff1 = nn.Linear(d, 2 * h, bias=bias, device=device, dtype=dtype)
        self.ff2 = nn.Linear(h, d, bias=bias, device=device, dtype=dtype)
        self.gate = RSwiGLU(backend)

    def forward(self, x):
        return self.ff2(self.gate(self.ff1(x)))
