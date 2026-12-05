"""rtanh.py — RTanh, the rational tanh of the MLP activation "tanh", for numpy and PyTorch (single file; the module itself needs only
the Python standard library: numpy and torch are imported by the functions that use them).

    RTanh(x) = x P(s) / Q(s),  s = x^2,  P(s) = 1 + p1 s + ... + p9 s^9,  Q(s) = 1 + q1 s + ... + q10 s^10   for |x| <= c = 19.0625
             = +-1 (the sign of x) for |x| > c;  the result clamped to [-1, 1]

The (9,10) minimax relative rational fit of tanh on [0, 19.0625] (../rtanh.json, ../tools/remez.py). The double function in the
canonical order below is the definition of the MLP act "tanh"; it is not libm's / torch's tanh and not correctly rounded (a few ulps,
see ../README.md and ../proof/). The same function is ../c/rtanh.h and ../js/rtanh.js, bit for bit.

FLOAT32 TRAINING USES torch.tanh, NOT THIS MODULE. A float32 model trains with torch.tanh (CPU, MPS, torch.compile; no library
code). Its activations differ from the inference function's float32 store z = f32(RTanh(x)) by one float32 step on about 0.56 % of
float32 inputs (the design's re-measurement, stage K, torch CPU: 1,584,334 of the 285,212,672 float32 in [2^-29, 32); torch.tanh
float32 is not correctly rounded, z is: ../proof/ item 5), a training/inference difference of the same kind as float32 arithmetic
itself. This module is for the exact modes: a float64 model (model.double()) and the float32 emulation of a float64 model
(emulate_f32), whose MLP activation must be the inference function bit for bit: rtanh_torch below (float64 torch ops in the forward;
the backward is the explicit grad * (1 - t*t), see rtanh_torch).

Functions
    rtanh_ref(x)           float64 numpy reference in the canonical order (separate ufuncs = separately rounded ops); equals
                           C rtanh_d / JS rtanh bit for bit (tests/run_parity.sh)
    rtanh_ref_store_f(x)   float32(rtanh_ref(x)): the MLP's stored activation z (= C rtanh_d_store_f / JS rtanhStoreF32)
    rtanh_torch(x)         RTanh of a float64 torch tensor in plain torch ops; eager on CPU it equals rtanh_ref bit for bit (other
                           devices with float64: untested). Backward: an explicit grad * (1 - t*t), t = the forward result (the
                           formula torch.tanh's backward uses; a function of the forward bits only; never negative because
                           |t| <= 1; exactly 0 wherever t = +-1: beyond the threshold, at +-inf, where the clamp acts, and where
                           the rounded quotient y / Q itself is +-1 without the clamp; NaN for a NaN
                           input). It is NOT autograd through the Horner chain: the exact rational's derivative R' has a large
                           relative error where tanh' is tiny (about 100 % in (17, c]) and is negative at some points near c
                           (../README.md). The backward
                           is written in differentiable torch ops, so double backward works; torch.func.grad works too.
                           Under torch.compile inductor may fuse a multiply and an add into an fma: bit-identity is promised for
                           eager mode only. float32 / half input: TypeError (float32 training uses torch.tanh).
    check_consts(...)      raise RTanhConstantsError unless the constants are the RTanh definition (for io / model to call)
Constants
    C, P (p0..p9), Q (q0..q10): the exact doubles; C_REPR / P_REPR / Q_REPR (Python repr strings), C_HEX / P_HEX / Q_HEX
    (float.hex strings); checked against each other at import.

Canonical evaluation order (double; every op one IEEE double operation, no fma, a true division):
    a = |x|; if a > c: return -1 if x < 0 else 1          (NaN > c is false: NaN goes on and stays NaN)
    s = x*x
    P = p9*s; P = P + p8; P = P*s; P = P + p7; ...; P = P*s; P = P + p0
    Q = q10*s; Q = Q + q9; Q = Q*s; Q = Q + q8; ...; Q = Q*s; Q = Q + q0
    y = x*P; y = y / Q; y = 1 if y > 1 else y; y = -1 if y < -1 else y
Special values: RTanh(+-0) = +-0, NaN -> NaN, +-inf -> +-1, |x| <= 2^-30 (subnormal x included) -> x exactly (../proof/ item 2).
Monotone for |x| <= 2^-30 (the result is x); above that not monotone in double: the first drop is at |x| = 2.6178217030016602e-08
(enumerated, ../proof/ item 6), drops of up to 13 ulp measured along consecutive doubles (../README.md); the float32 store z is
monotone on float32 inputs (../proof/ item 5).
"""

import json
import os

__all__ = ["rtanh_ref", "rtanh_ref_store_f", "rtanh_torch", "check_consts", "RTanhConstantsError", "C", "P", "Q", "C_REPR",
           "P_REPR", "Q_REPR", "C_HEX", "P_HEX", "Q_HEX", "RTANH_JSON"]

# BEGIN GENERATED constants: tools/make_rtanh.py from ../rtanh.json (do not edit; make_rtanh.py --check verifies)
C_REPR = '19.0625'
C_HEX = '0x1.3100000000000p+4'
P_REPR = (
    '1.0',
    '0.15268355069483414',
    '0.006107007498212229',
    '9.869771646332588e-05',
    '7.59538229562879e-07',
    '2.959095880512105e-09',
    '5.81317316683105e-12',
    '5.371416647256026e-15',
    '1.9624829919124216e-18',
    '1.8190152712297814e-22',
)
P_HEX = (
    '0x1.0000000000000p+0',
    '0x1.38b22746f8c5ap-3',
    '0x1.903a957b3316bp-8',
    '0x1.9df7ddb8ba369p-14',
    '0x1.97c623af441c4p-21',
    '0x1.96b1ee35ac003p-29',
    '0x1.9910d16a8a3fcp-38',
    '0x1.830d25f0c6915p-48',
    '0x1.219c82e035bc8p-59',
    '0x1.b7cf978146a78p-73',
)
Q_REPR = (
    '1.0',
    '0.48601688402816745',
    '0.03477930217426812',
    '0.0008578012057175972',
    '9.447077502766665e-06',
    '5.155968429957515e-08',
    '1.4324804895775072e-10',
    '1.956498067082803e-13',
    '1.1732931057274038e-16',
    '2.3611014141765093e-20',
    '6.737970004736697e-25',
)
Q_HEX = (
    '0x1.0000000000000p+0',
    '0x1.f1ae68f8d1b82p-2',
    '0x1.1ce97bad515f9p-5',
    '0x1.c1bc21000ddddp-11',
    '0x1.3cfdc7202667ap-17',
    '0x1.bae4f1dff70bfp-25',
    '0x1.3b017b845d1aap-33',
    '0x1.b8906f4ca2032p-43',
    '0x1.0e8b001e5df56p-53',
    '0x1.bdffdbc633912p-66',
    '0x1.a10f6581b3021p-81',
)
# END GENERATED constants

C = float(C_REPR)
P = tuple(float(v) for v in P_REPR)
Q = tuple(float(v) for v in Q_REPR)
RTANH_JSON = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtanh.json"))

assert len(P) == 10 and len(Q) == 11 and P[0] == 1.0 and Q[0] == 1.0, "rtanh.py: P must be p0..p9 and Q q0..q10 with p0 = q0 = 1"
assert C.hex() == C_HEX and [v.hex() for v in P] == list(P_HEX) and [v.hex() for v in Q] == list(Q_HEX), \
    "rtanh.py: the repr and hex forms of the constants differ"


class RTanhConstantsError(ValueError):
    """The constants are not the RTanh definition (a changed rtanh.json, rtanh.py or a value a caller passed)."""


def check_consts(c=None, p=None, q=None, json_path=None):
    """Raise RTanhConstantsError unless (1) this module's C, P, Q, (2) the given c, p, q (when not None; e.g. the values a model
    object holds) and (3) rtanh.json (json_path, default ../rtanh.json next to this file; json_path=False skips it) are all the same
    exact doubles, bit for bit (compared by float.hex). Returns None. Cheap (reads one small file)."""
    want = (C.hex(), [v.hex() for v in P], [v.hex() for v in Q])

    def same(what, c_, p_, q_):
        try:
            got = (float(c_).hex(), [float(v).hex() for v in p_], [float(v).hex() for v in q_])
        except (TypeError, ValueError) as e:
            raise RTanhConstantsError(f"rtanh constants ({what}) unreadable: {e}") from None
        for name, g, w in (("c", got[0], want[0]), ("p", got[1], want[1]), ("q", got[2], want[2])):
            if g != w:
                raise RTanhConstantsError(f"rtanh constant {name} ({what}) differs from the RTanh definition: {g} != {w}")

    if not (C.hex() == C_HEX and [v.hex() for v in P] == list(P_HEX) and [v.hex() for v in Q] == list(Q_HEX)
            and repr(C) == C_REPR and [repr(v) for v in P] == list(P_REPR) and [repr(v) for v in Q] == list(Q_REPR)):
        raise RTanhConstantsError("rtanh.py: its constants are not consistent (repr / hex / values)")
    if c is not None or p is not None or q is not None:
        same("given", C if c is None else c, P if p is None else p, Q if q is None else q)
    if json_path is not False:
        path = RTANH_JSON if json_path is None else json_path
        try:
            with open(path, "rb") as f:
                j = json.loads(f.read().decode("utf-8"))
        except (OSError, ValueError) as e:
            raise RTanhConstantsError(f"rtanh.json not readable ({path}): {e}") from None
        same("rtanh.json values", j.get("c"), j.get("p", []), j.get("q", []))
        same("rtanh.json hexfloat", float.fromhex(j.get("c_hexfloat", "nan")), [float.fromhex(v) for v in j.get("p_hexfloat", [])],
             [float.fromhex(v) for v in j.get("q_hexfloat", [])])
        hb = [bytes.fromhex(h) for h in [j.get("c_hex", "")] + list(j.get("p_hex", [])) + list(j.get("q_hex", []))]
        if any(len(b) != 8 for b in hb):
            raise RTanhConstantsError("rtanh.json: c_hex / p_hex / q_hex must be 16 hex digits each")
        import struct
        v = [struct.unpack(">d", b)[0] for b in hb]
        same("rtanh.json bits", v[0], v[1:11], v[11:])


# ---------------------------------------------------------------- float64 numpy reference
def rtanh_ref(x):
    """Canonical RTanh in float64 numpy (separate ufuncs = separately rounded ops); equals C rtanh_d / JS rtanh bit for bit."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(all="ignore"):
        s = x * x
        Pv = P[9] * s
        Pv = Pv + P[8]
        for k in range(7, -1, -1):
            Pv = Pv * s
            Pv = Pv + P[k]
        Qv = Q[10] * s
        Qv = Qv + Q[9]
        for k in range(8, -1, -1):
            Qv = Qv * s
            Qv = Qv + Q[k]
        y = x * Pv
        y = y / Qv
        y = np.where(y > 1.0, 1.0, y)
        y = np.where(y < -1.0, -1.0, y)
        return np.where(np.abs(x) > C, np.where(x < 0, -1.0, 1.0), y)


def rtanh_ref_store_f(x):
    """float32(rtanh_ref(x)) (round to nearest even): the MLP's stored activation; = C rtanh_d_store_f / JS rtanhStoreF32."""
    import numpy as np
    return rtanh_ref(x).astype(np.float32)


# ---------------------------------------------------------------- torch, float64, plain ops; backward grad * (1 - t*t)
def _rtanh_forward_torch(x):
    """The canonical order in float64 torch ops (no autograd recording needed: called inside the autograd.Function's forward).
    The argument is clamped to [-c, c] first: exact for |x| <= c (clamp returns x itself, also -0); for |x| > c and +-inf the
    discarded branch stays finite. NaN stays NaN (clamp and the compares propagate it)."""
    import torch
    one = torch.ones((), dtype=x.dtype, device=x.device)
    xc = torch.clamp(x, -C, C)
    s = xc * xc
    Pv = s * P[9]
    Pv = Pv + P[8]
    for k in range(7, -1, -1):
        Pv = Pv * s
        Pv = Pv + P[k]
    Qv = s * Q[10]
    Qv = Qv + Q[9]
    for k in range(8, -1, -1):
        Qv = Qv * s
        Qv = Qv + Q[k]
    y = xc * Pv
    y = y / Qv
    y = torch.where(y > one, one, y)
    y = torch.where(y < -one, -one, y)
    return torch.where(x.abs() > C, torch.where(x < 0, -one, one), y)


_RTANH_FUNCTION = None


def _rtanh_function():
    """The torch.autograd.Function (built on first use, so that importing this module needs no torch)."""
    global _RTANH_FUNCTION
    if _RTANH_FUNCTION is None:
        import torch

        class RTanhFunction(torch.autograd.Function):
            """forward: RTanh in the canonical order; backward: grad * (1 - t*t) with t the forward result (saved output)."""

            @staticmethod
            def forward(x):
                return _rtanh_forward_torch(x)

            @staticmethod
            def setup_context(ctx, inputs, output):
                ctx.save_for_backward(output)

            @staticmethod
            def backward(ctx, grad):
                t, = ctx.saved_tensors
                # differentiable torch ops on the saved output: double backward gives grad * (-2 t) * (1 - t*t)
                return grad * (1.0 - t * t)

        _RTANH_FUNCTION = RTanhFunction
    return _RTANH_FUNCTION


def rtanh_torch(x):
    """RTanh of a float64 tensor (any shape and device with float64 support). Eager on CPU: rtanh_ref bit for bit.
    Backward (E1 of the implementation brief): grad * (1 - t*t), t = the forward result, the formula of torch.tanh's backward:
    a function of the forward bits only, never negative (|t| <= 1), exactly 0 where t = +-1 (beyond c, at +-inf, where the clamp
    acts, and where the rounded quotient y / Q itself is +-1 without the clamp), NaN for a NaN input. Not autograd through the
    Horner chain. Double backward and torch.func.grad work."""
    import torch
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"rtanh_torch needs a torch tensor, got {type(x).__name__}")
    if x.dtype != torch.float64:
        raise TypeError(f"rtanh_torch needs float64 (got {x.dtype}); float32 training uses torch.tanh (see the module doc)")
    return _rtanh_function().apply(x)
