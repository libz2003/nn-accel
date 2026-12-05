"""qsilu.py — QSiLU (the "0/2" rational SiLU) for PyTorch (single file: copy it into a project and `import qsilu`; it does not need
rsilu.py). torch >= 2.4; the metal backend needs torch.mps.compile_shader (torch >= 2.6); tested on torch 2.13 only.

    QSiLU(x) = max(x, 0) + R(|x|),   R(t) = -t / (2 + a t^2),   a = 1.7064976694215805
             = x / (2 + a x^2) for x < 0,   x - x / (2 + a x^2) for x >= 0

The C^1-norm optimal a for this one-parameter form: |QSiLU - SiLU| <= 0.0802 and |QSiLU' - SiLU'| <= 0.0512; QSiLU(0) = 0,
QSiLU'(0) = 1/2. It is the gate the Wizard RT02 transformer was trained with (QSwiGLU: QSiLU(a) * b); on that net it gave the same
validation NLL as exact SwiGLU (../README.md). Constant: ../qsilu.json (source record ../provenance/fit02.json). The same function is
in ../c/qsilu.h and ../js/qsilu.js (bit-identical to each other; qsilu_ref / qsilu_ref_f32 below are the same canonical double /
float32 computations, and qsilu_f32_exact / qswiglu_f32_exact the same float32 computation on float64 torch tensors).

Functions
    qsilu(x, backend="auto")            elementwise QSiLU
    qswiglu(u, backend="auto")          u = [a | b] along the last dim (even size) -> qsilu(a) * b
    qswiglu(a, b, backend="auto")       the same gate with a, b as two tensors of the same shape
    qsilu_ref(x), qsilu_ref_deriv(x)    float64 numpy reference (canonical op order)
    qsilu_ref_f32(x), qsilu_ref_deriv_f32(x)   float32 numpy reference (same order, every op in float32)
    qsilu_f32_exact(x)                  float32 storage-point emulation in torch: the canonical float32 QSiLU of f32(x), computed in
                                        float64 with a float32 rounding after every op; returns x's dtype (values are float32 numbers)
    qswiglu_f32_exact(u) / (a, b)       the float32 gate the same way: f32(qsilu_f32(f32(a)) * f32(b)) (= C qswiglu_f_gate,
                                        JS qswigluGateF32), for exact-parity tests of float64 "emulate float32" models
Modules
    QSiLU(backend), QSwiGLU(backend) (gate only, input [..., 2h] -> [..., h]), QSwiGLUFFN(d, h, bias=True, backend)
Inputs must be floating point (TypeError otherwise).

Backends (all give QSiLU'(0) = 1/2) — the same design as rsilu.py:
    "metal"  fused Metal kernels (forward; backward recomputes from the saved input), MPS only, float32, float16 and bfloat16
             (Metal 3.1+); half types are computed in float32 inside the kernel. Registered as torch custom ops (qsilu::*) with
             autograd and vmap rules (works inside torch.compile, opaque to inductor); torch.func.grad / jacrev raise ("auto" uses
             "eager" there). First-order only. float32 forward = qsilu_ref_f32 = C qsilu_f = JS qsiluF32 bit for bit, except float32
             denormal inputs/outputs (the GPU flushes them to zero).
    "eager"  torch.autograd.Function with the analytic backward; any device / dtype; torch.func works; under torch.compile inductor
             fuses it with the surrounding ops. float16 / bfloat16 are computed in float32 (a t^2 overflows half at |x| > ~196).
    "naive"  plain torch ops, autograd differentiates them (a reference; double backward works). t = |x| is written as
             where(x < 0, -x, x) + 0.0 so that autograd's slope at x = 0 gives the true 1/2.
    "auto"   while torch.compile is tracing or inside torch.func transforms: "eager"; else "metal" for MPS tensors it has
             kernels for; else "eager".
CUDA: "eager" / "naive" are plain torch ops and should work, but were not tested (no CUDA machine).

Canonical evaluation order (all backends; float64 on CPU: eager/naive == qsilu_ref bit for bit; float32 on CPU and MPS:
eager/naive/metal forward == qsilu_ref_f32 bit for bit; under torch.compile inductor may fuse mul+add):
    t = min(|x|, 1e6); D = (a t) t + 2 (a*t first; separate mul and add); R = (-t) / D; y = (x < 0 ? 0 : x) + R
    (the RT02 training code wrote D = t*a + 0.0; D = D*t + 2: the same bits, since t*a >= +0 makes the + 0.0 exact)
Derivative: u = (a t) t; D = u + 2; R'(t) = -((2 - u) / (D D)); QSiLU'(x) = 1 + R'(t) if x > 0 else -R'(t).
Inf/NaN: NaN -> NaN, +inf -> +inf, -inf -> R(1e6) = -5.86e-7 (the 1e6 guard; SiLU(-inf) would be -0).
"""

import threading
import warnings

import torch
import torch.nn as nn

__all__ = ["qsilu", "qswiglu", "qsilu_ref", "qsilu_ref_deriv", "qsilu_ref_f32", "qsilu_ref_deriv_f32", "qsilu_f32_exact",
           "qswiglu_f32_exact", "QSiLU", "QSwiGLU", "QSwiGLUFFN", "A", "A_REPR", "A_F32", "TMAX", "MAX_ABS_ERR",
           "MAX_ABS_DERIV_ERR", "metal_available", "metal_bf16_available"]

# ---------------------------------------------------------------- constant (exact double; repr string, see ../qsilu.json)
A_REPR = "1.7064976694215805"            # 0x1.b4dd0800ddac2p+0
A = float(A_REPR)
A_F32 = 1.7064976692199707               # float32(A) = 0x1.b4dd08p+0 (checked below)
TMAX = 1e6
MAX_ABS_ERR = 0.0802420882442086
MAX_ABS_DERIV_ERR = 0.05120704164351833
_HALF = (torch.float16, torch.bfloat16)


def _f32_value(v):
    import struct
    return struct.unpack("<f", struct.pack("<f", v))[0]


assert A.hex() == "0x1.b4dd0800ddac2p+0" and _f32_value(A) == A_F32 and A_F32.hex() == "0x1.b4dd080000000p+0"


# ---------------------------------------------------------------- float64 / float32 numpy references
def qsilu_ref(x):
    """Canonical QSiLU in float64 numpy (separate ufuncs = separately rounded ops; equals C qsilu_d / JS qsilu bit for bit)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        t = np.abs(x)
        t = np.where(t > TMAX, TMAX, t)
        D = A * t
        D = D * t
        D = D + 2.0
        return np.where(x < 0, 0.0, x) + (-t) / D


def qsilu_ref_deriv(x):
    """Canonical QSiLU'(x) in float64 numpy (equals C qsilu_d_deriv / JS qsiluDeriv bit for bit); 1/2 at x = 0."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        t = np.abs(x)
        t = np.where(t > TMAX, TMAX, t)
        u = A * t
        u = u * t
        D = u + 2.0
        q = D * D
        Rp = -((2.0 - u) / q)
        return np.where(x > 0, 1.0 + Rp, -Rp)


def _ref32(x, deriv):
    import numpy as np
    f = np.float32
    x = np.asarray(x, dtype=f)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore", under="ignore"):
        t = np.abs(x)
        t = np.where(t > f(TMAX), f(TMAX), t)
        u = f(A) * t
        u = u * t
        D = u + f(2.0)
        if not deriv:
            return (np.where(x < 0, f(0.0), x) + (-t) / D).astype(f)
        q = D * D
        Rp = -((f(2.0) - u) / q)
        return np.where(x > 0, f(1.0) + Rp, -Rp).astype(f)


def qsilu_ref_f32(x):
    """Canonical float32 QSiLU in numpy (every op in float32, a rounded to float32). Equals C qsilu_f / JS qsiluF32 bit for bit,
    and the float32 forward of every backend here (metal: except float32 denormals, flushed on the GPU)."""
    return _ref32(x, False)


def qsilu_ref_deriv_f32(x):
    """Canonical float32 QSiLU'(x) (the order of qsilu_ref_deriv, every op in float32): what the float32 "eager" backward and the
    metal backward compute (no C/JS counterpart)."""
    return _ref32(x, True)


# ---------------------------------------------------------------- float32 storage-point emulation (torch, float64 arithmetic)
def _f32(t):
    """float64 tensor -> the same values rounded to float32 (nearest even, overflow to +-inf), as float64."""
    return t.float().double()


def qsilu_f32_exact(x):
    """The canonical float32 QSiLU of f32(x), bit for bit, computed in float64 with a float32 rounding after every + - * /.
    For two float32 operands that equals the float32 operation (53 >= 2 * 24 + 2: double rounding is innocuous), so the result
    does not depend on how PyTorch's float32 kernels evaluate. Returns x's dtype (float32 values)."""
    if not x.is_floating_point():
        raise TypeError(f"qsilu_f32_exact needs a floating-point tensor, got {x.dtype}")
    xf = _f32(x.double())
    t = torch.where(xf < 0, -xf, xf) + 0.0                         # |x'| (+0 for -0; NaN stays NaN)
    t = torch.where(t > TMAX, torch.full_like(t, TMAX), t)          # the guard (NaN > 1e6 is false: NaN stays)
    D = _f32(t * A_F32)
    D = _f32(D * t)
    D = _f32(D + 2.0)
    R = _f32((-t) / D)
    return _f32(torch.where(xf < 0, torch.zeros_like(xf), xf) + R).to(x.dtype)


def qswiglu_f32_exact(a, b=None):
    """The float32 QSwiGLU gate bit for bit: h = f32(qsilu_f32(f32(a)) * f32(b)) (= C qswiglu_f_gate / qswiglu_ff_gate, JS
    qswigluGateF32), computed in float64 like qsilu_f32_exact. Call as qswiglu_f32_exact(u) with u = [a | b] along the last dim, or
    qswiglu_f32_exact(a, b). Returns the input's dtype (float32 values). This is the gate of a float64 model that emulates the
    float32 storage points (cf. tfm's rswiglu_f32_exact, ../../DESIGN.md §5.6)."""
    if b is None:
        u = a
        if u.dim() == 0 or u.shape[-1] % 2:
            raise ValueError(f"qswiglu_f32_exact needs an even last dim, got shape {tuple(u.shape)}")
        a, b = u.chunk(2, dim=-1)
    elif a.shape != b.shape:
        raise ValueError(f"qswiglu_f32_exact(a, b) needs a and b of the same shape, got {tuple(a.shape)} and {tuple(b.shape)}")
    if not (a.is_floating_point() and b.is_floating_point()):
        raise TypeError("qswiglu_f32_exact needs floating-point tensors")
    s = qsilu_f32_exact(a.double()).double()
    return _f32(s * _f32(b.double())).to(a.dtype)


# ---------------------------------------------------------------- plain torch ops ("naive", and the eager forward)
def _t(x):
    """t = min(|x|, 1e6). Written as where(x < 0, -x, x) + 0.0 instead of abs(x): the same value (the + 0.0 turns -0 into
    +0, like fabs), but autograd's slope at x = +-0 is then 1 (the x branch) instead of abs'(0) = 0, so "naive" gets the
    true QSiLU'(0) = 1 + R'(0) = 1/2. clamp_max keeps NaN."""
    return (torch.where(x < 0, -x, x) + 0.0).clamp_max(TMAX)


def _plain(x):
    t = _t(x)
    D = t * A
    D = D * t
    D = D + 2.0
    return torch.where(x < 0, 0.0, x) + (-t) / D


def _plain_deriv(x, want_s=False):
    """(QSiLU'(x), QSiLU(x) or None); the value uses exactly the forward's ops (so it equals _plain(x))."""
    t = _t(x)
    u = t * A
    u = u * t
    D = u + 2.0
    q = D * D
    Rp = -((2.0 - u) / q)
    s = torch.where(x < 0, 0.0, x) + (-t) / D if want_s else None
    return torch.where(x > 0, 1.0 + Rp, -Rp), s


def _up(x):
    return x.float() if x.dtype in _HALF else x


def _naive_qsilu(x):
    if x.dtype in _HALF:
        return _plain(x.float()).to(x.dtype)
    return _plain(x)


# ---------------------------------------------------------------- "eager": autograd.Function, analytic backward
class _QSiLUFn(torch.autograd.Function):
    generate_vmap_rule = True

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


class _QSwiGLUFn(torch.autograd.Function):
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
    return repr(_f32_value(x)) + "f"


_METAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;
// No mul+add contraction (D = (a t) t + 2 and 2 - (a t) t must round the product first), so the float32 forward equals C qsilu_f /
// JS qsiluF32 bit for bit (except float32 denormals, which the GPU flushes to zero).
#pragma METAL fp contract(off)
constant float QA = %(A)s;
constant float TMAX = 1e6f;

static inline float qs_t(float x) { float t = fabs(x); return t > TMAX ? TMAX : t; }
static inline float qs_val(float x) {
  float t = qs_t(x);
  float D = QA * t; D = D * t; D = D + 2.0f;
  float R = (-t) / D;
  return (x < 0.0f ? 0.0f : x) + R;
}
static inline float qs_der(float x, thread float &s) {
  float t = qs_t(x);
  float u = QA * t; u = u * t;
  float D = u + 2.0f;
  float q = D * D;
  float Rp = -((2.0f - u) / q);
  s = (x < 0.0f ? 0.0f : x) + (-t) / D;
  return x > 0.0f ? 1.0f + Rp : -Rp;
}

#define QS_KERNELS(T, SUF)                                                                                         \
kernel void qsilu_fwd_##SUF(device T* y [[buffer(0)]], device const T* x [[buffer(1)]],                         \
                            uint i [[thread_position_in_grid]]) {                                              \
  y[i] = T(qs_val(float(x[i])));                                                                               \
}                                                                                                              \
kernel void qsilu_bwd_##SUF(device T* gx [[buffer(0)]], device const T* x [[buffer(1)]],                        \
                            device const T* g [[buffer(2)]], uint i [[thread_position_in_grid]]) {             \
  float s; float ds = qs_der(float(x[i]), s);                                                                  \
  gx[i] = T(float(g[i]) * ds);                                                                                 \
}                                                                                                              \
kernel void qswiglu_fwd_##SUF(device T* hid [[buffer(0)]], device const T* u [[buffer(1)]],                     \
                              constant uint& H [[buffer(2)]], uint i [[thread_position_in_grid]]) {           \
  uint row = i / H, j = i - row * H, ia = row * 2u * H + j;                                                    \
  hid[i] = T(qs_val(float(u[ia])) * float(u[ia + H]));                                                         \
}                                                                                                              \
kernel void qswiglu_bwd_##SUF(device T* gu [[buffer(0)]], device const T* u [[buffer(1)]],                      \
                              device const T* g [[buffer(2)]], constant uint& H [[buffer(3)]],                 \
                              uint i [[thread_position_in_grid]]) {                                            \
  uint row = i / H, j = i - row * H, ia = row * 2u * H + j;                                                    \
  float a = float(u[ia]), b = float(u[ia + H]), gg = float(g[i]);                                              \
  float s; float ds = qs_der(a, s);                                                                            \
  gu[ia] = T(gg * b * ds);                                                                                     \
  gu[ia + H] = T(gg * s);                                                                                      \
}                                                                                                              \
kernel void qswiglu_ab_fwd_##SUF(device T* hid [[buffer(0)]], device const T* a [[buffer(1)]],                  \
                               device const T* b [[buffer(2)]], uint i [[thread_position_in_grid]]) {          \
  hid[i] = T(qs_val(float(a[i])) * float(b[i]));                                                               \
}                                                                                                              \
kernel void qswiglu_ab_bwd_##SUF(device T* ga [[buffer(0)]], device T* gb [[buffer(1)]],                        \
                               device const T* a [[buffer(2)]], device const T* b [[buffer(3)]],               \
                               device const T* g [[buffer(4)]], uint i [[thread_position_in_grid]]) {          \
  float gg = float(g[i]);                                                                                      \
  float s; float ds = qs_der(float(a[i]), s);                                                                  \
  ga[i] = T(gg * float(b[i]) * ds);                                                                            \
  gb[i] = T(gg * s);                                                                                           \
}

QS_KERNELS(float, float)
QS_KERNELS(half, half)
""" % dict(A=_f32lit(A))
_METAL_SRC_BF16 = "\nQS_KERNELS(bfloat, bfloat)\n"   # bfloat needs Metal 3.1 (macOS 14+); without it bf16 uses "eager"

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
        _avail.append(hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")
                      and hasattr(torch.library, "custom_op"))
    return _avail[0]


def _kname(base, t):
    return f"{base}_{_METAL_DTYPES[t.dtype]}"


def _check_metal(*ts):
    for t in ts:
        if t.device.type != "mps":
            raise ValueError(f"qsilu backend 'metal' needs MPS tensors, got {t.device}")
        if t.dtype not in _METAL_DTYPES or (t.dtype == torch.bfloat16 and not metal_bf16_available()):
            raise TypeError(f"qsilu backend 'metal' supports float32/float16 (and bfloat16 on Metal 3.1+), got {t.dtype} "
                            "(use backend='eager')")
        if t.numel() >= 2 ** 31:
            raise ValueError("qsilu backend 'metal': tensor too large for 32-bit indexing")


def _c(t):
    return t.contiguous()


@torch.library.custom_op("qsilu::qsilu_fwd", mutates_args=(), device_types="mps")
def _op_qsilu_fwd(x: torch.Tensor) -> torch.Tensor:
    x = _c(x)
    y = torch.empty_like(x)
    if x.numel():
        getattr(_metal_lib(), _kname("qsilu_fwd", x))(y, x, threads=[x.numel()])
    return y


@_op_qsilu_fwd.register_fake
def _(x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("qsilu::qsilu_bwd", mutates_args=(), device_types="mps")
def _op_qsilu_bwd(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    x, g = _c(x), _c(g.to(x.dtype))
    gx = torch.empty_like(x)
    if x.numel():
        getattr(_metal_lib(), _kname("qsilu_bwd", x))(gx, x, g, threads=[x.numel()])
    return gx


@_op_qsilu_bwd.register_fake
def _(x, g):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _qsilu_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _qsilu_bwd(ctx, g):
    (x,) = ctx.saved_tensors
    return _op_qsilu_bwd(x, g)


_op_qsilu_fwd.register_autograd(_qsilu_bwd, setup_context=_qsilu_setup)


@torch.library.custom_op("qsilu::qswiglu_fwd", mutates_args=(), device_types="mps")
def _op_qswiglu_fwd(u: torch.Tensor) -> torch.Tensor:
    u = _c(u)
    H = u.shape[-1] // 2
    hid = torch.empty(u.shape[:-1] + (H,), device=u.device, dtype=u.dtype)
    if hid.numel():
        getattr(_metal_lib(), _kname("qswiglu_fwd", u))(hid, u, H, threads=[hid.numel()])
    return hid


@_op_qswiglu_fwd.register_fake
def _(u):
    return u.new_empty(u.shape[:-1] + (u.shape[-1] // 2,))


@torch.library.custom_op("qsilu::qswiglu_bwd", mutates_args=(), device_types="mps")
def _op_qswiglu_bwd(u: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    u, g = _c(u), _c(g.to(u.dtype))
    H = u.shape[-1] // 2
    gu = torch.empty_like(u)
    if g.numel():
        getattr(_metal_lib(), _kname("qswiglu_bwd", u))(gu, u, g, H, threads=[g.numel()])
    return gu


@_op_qswiglu_bwd.register_fake
def _(u, g):
    return torch.empty_like(u, memory_format=torch.contiguous_format)


def _qswiglu_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _qswiglu_bwd(ctx, g):
    (u,) = ctx.saved_tensors
    return _op_qswiglu_bwd(u, g)


_op_qswiglu_fwd.register_autograd(_qswiglu_bwd, setup_context=_qswiglu_setup)


@torch.library.custom_op("qsilu::qswiglu_ab_fwd", mutates_args=(), device_types="mps")
def _op_qswiglu_ab_fwd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = _c(a), _c(b)
    hid = torch.empty_like(a)
    if a.numel():
        getattr(_metal_lib(), _kname("qswiglu_ab_fwd", a))(hid, a, b, threads=[a.numel()])
    return hid


@_op_qswiglu_ab_fwd.register_fake
def _(a, b):
    return torch.empty_like(a, memory_format=torch.contiguous_format)


@torch.library.custom_op("qsilu::qswiglu_ab_bwd", mutates_args=(), device_types="mps")
def _op_qswiglu_ab_bwd(a: torch.Tensor, b: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a, b, g = _c(a), _c(b), _c(g.to(a.dtype))
    ga, gb = torch.empty_like(a), torch.empty_like(b)
    if a.numel():
        getattr(_metal_lib(), _kname("qswiglu_ab_bwd", a))(ga, gb, a, b, g, threads=[a.numel()])
    return ga, gb


@_op_qswiglu_ab_bwd.register_fake
def _(a, b, g):
    return torch.empty_like(a, memory_format=torch.contiguous_format), torch.empty_like(b, memory_format=torch.contiguous_format)


def _qswiglu_ab_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1])


def _qswiglu_ab_bwd(ctx, g):
    a, b = ctx.saved_tensors
    return _op_qswiglu_ab_bwd(a, b, g)


_op_qswiglu_ab_fwd.register_autograd(_qswiglu_ab_bwd, setup_context=_qswiglu_ab_setup)


def _vmap_rule(op, n_out):
    """torch.func.vmap rule for the (elementwise or last-dim) metal ops: put the batch dim first, broadcast unbatched args."""
    def rule(info, in_dims, *args):
        B = info.batch_size
        args = [a.movedim(d, 0) if d is not None else a.unsqueeze(0).expand((B,) + tuple(a.shape)) for a, d in zip(args, in_dims)]
        return op(*args), ((0,) * n_out if n_out > 1 else 0)
    return rule


if hasattr(_op_qsilu_fwd, "register_vmap"):
    for _op, _n in ((_op_qsilu_fwd, 1), (_op_qsilu_bwd, 1), (_op_qswiglu_fwd, 1), (_op_qswiglu_bwd, 1),
                    (_op_qswiglu_ab_fwd, 1), (_op_qswiglu_ab_bwd, 2)):
        _op.register_vmap(_vmap_rule(_op, _n))


# ---------------------------------------------------------------- dispatch
_BACKENDS = ("auto", "metal", "eager", "naive")


def _compiling():
    try:
        return torch.compiler.is_compiling()
    except AttributeError:  # very old torch
        return False


def _in_functorch(ts):
    try:
        f = torch._C._functorch.is_functorch_wrapped_tensor
    except AttributeError:
        return False
    return any(f(t) for t in ts)


_warned = set()


def _pick(backend, *ts):
    for t in ts:
        if not t.is_floating_point():
            raise TypeError(f"qsilu needs floating-point tensors, got {t.dtype}")
    if backend not in _BACKENDS:
        raise ValueError(f"unknown qsilu backend {backend!r}; one of {_BACKENDS}")
    if backend != "auto":
        return backend
    if _compiling():
        return "eager"
    t = ts[0]
    if t.device.type != "mps" or _in_functorch(ts):
        return "eager"
    if (t.dtype in _METAL_DTYPES and all(s.dtype == t.dtype for s in ts) and metal_available()
            and (t.dtype != torch.bfloat16 or metal_bf16_available())):
        return "metal"
    key = (t.dtype, tuple(s.dtype for s in ts))
    if key not in _warned:
        _warned.add(key)
        warnings.warn(f"qsilu: no metal kernel for {[str(s.dtype) for s in ts]} here (metal_available()={metal_available()}); "
                      "using the much slower 'eager' backend on MPS", stacklevel=3)
    return "eager"


def qsilu(x, backend="auto"):
    """QSiLU(x) elementwise. backend: "auto" | "metal" | "eager" | "naive" (see module doc)."""
    be = _pick(backend, x)
    if be == "metal":
        _check_metal(x)
        return _op_qsilu_fwd(x)
    if be == "eager":
        return _QSiLUFn.apply(x)
    return _naive_qsilu(x)


def qswiglu(a, b=None, backend="auto"):
    """SwiGLU gate with QSiLU, qsilu(a) * b. Two ways to call it:
        qswiglu(u)      u = [a | b] along the last dim (even size), e.g. ff1's fused output -> shape [..., size/2]
        qswiglu(a, b)   a, b two tensors of the same shape
    backend may be passed by keyword, or positionally after the tensors: qswiglu(u, "metal"), qswiglu(a, b, "metal")."""
    if isinstance(b, str):                       # qswiglu(u, "metal")
        if backend != "auto":
            raise TypeError("qswiglu: backend given twice")
        b, backend = None, b
    if b is None:
        u = a
        if u.dim() == 0 or u.shape[-1] % 2:
            raise ValueError(f"qswiglu needs an even last dim, got shape {tuple(u.shape)}")
        be = _pick(backend, u)
        if be == "metal":
            _check_metal(u)
            return _op_qswiglu_fwd(u)
        a, b = u.chunk(2, dim=-1)
        if be == "eager":
            return _QSwiGLUFn.apply(a, b)
        return _naive_qsilu(a) * b
    if a.shape != b.shape:
        raise ValueError(f"qswiglu(a, b) needs a and b of the same shape, got {tuple(a.shape)} and {tuple(b.shape)}")
    be = _pick(backend, a, b)
    if be == "metal":
        _check_metal(a, b)
        if a.dtype != b.dtype:
            raise TypeError("qswiglu(a, b) metal: a and b must have the same dtype")
        return _op_qswiglu_ab_fwd(a, b)
    if be == "eager":
        return _QSwiGLUFn.apply(a, b)
    return _naive_qsilu(a) * b


# ---------------------------------------------------------------- modules
class QSiLU(nn.Module):
    def __init__(self, backend="auto"):
        super().__init__()
        self.backend = backend

    def forward(self, x):
        return qsilu(x, self.backend)

    def extra_repr(self):
        return f"backend={self.backend!r}"


class QSwiGLU(nn.Module):
    """Gate only: [..., 2h] -> [..., h] (first half a, second half b)."""

    def __init__(self, backend="auto"):
        super().__init__()
        self.backend = backend

    def forward(self, u):
        return qswiglu(u, backend=self.backend)

    def extra_repr(self):
        return f"backend={self.backend!r}"


class QSwiGLUFFN(nn.Module):
    """Linear(d, 2h) -> QSwiGLU gate -> Linear(h, d). ff1 rows 0..h-1 feed a, rows h..2h-1 feed b (the RT02 layout)."""

    def __init__(self, d, h, bias=True, backend="auto", device=None, dtype=None):
        super().__init__()
        self.ff1 = nn.Linear(d, 2 * h, bias=bias, device=device, dtype=dtype)
        self.ff2 = nn.Linear(h, d, bias=bias, device=device, dtype=dtype)
        self.gate = QSwiGLU(backend)

    def forward(self, x):
        return self.ff2(self.gate(self.ff1(x)))
