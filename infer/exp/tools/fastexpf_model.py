"""Exact reference model of fastexpf (c/fastexpf.h, js/fastexpf.js): the same operation sequence, every float32 operation
done in exact rational arithmetic (fractions.Fraction) and rounded once to float32 by integer arithmetic (round to
nearest, ties to even, with float32 subnormals and overflow). Shares no code with the C or JS versions, so equality with
them on many inputs (tests/fastexpf_pyref.py) checks both the arithmetic and the operation sequence.

    model_bits(u32, K) -> u32     fastexpf on the float32 with bit pattern u32 (NaN -> the same NaN with the quiet bit set);
                                  half_up=True: n = floor(t + 1/2) instead of ties to even (only to find the inputs where
                                  the tie rule matters: tools/fastexpf_constants.py)
    rn32(Fraction) -> float       RN to float32 (returns a Python float holding the float32 value, or +-inf)
    fma32(a, b, c), mul32, add32  float32 operations on float32 values (Python floats)

Constants are read from the arguments (tools/fastexpf_constants.py passes them), so this file holds no numbers of its own
besides the algorithm's structure (clamp to [-110, 89], |n| <= 125 split, n1 = floor(n / 2)).
"""
import math
import struct
from fractions import Fraction as Q

INF = float("inf")


def f32(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def bits32(f):
    return struct.unpack("<I", struct.pack("<f", f))[0]


def pow2(e):
    return Q(1 << e) if e >= 0 else Q(1, 1 << -e)


def rn32(v):
    """exact rational v -> nearest float32 (ties to even), as a Python float; overflow -> +-inf; zero -> +0.0"""
    if v == 0:
        return 0.0
    s = -1 if v < 0 else 1
    a = abs(v)
    e = a.numerator.bit_length() - a.denominator.bit_length()  # floor(log2 a) is e or e - 1
    if pow2(e) > a:
        e -= 1
    assert pow2(e) <= a < pow2(e + 1)
    e = max(e, -126)  # float32 subnormals: quantum 2^-149
    quantum = pow2(e - 23)
    M = round(a / quantum)  # Fraction.__round__: half to even
    r = M * quantum
    if r >= pow2(128):
        return s * INF
    return s * float(r)  # exact: r has <= 24 significant bits and is within the double range


def mul32(a, b):
    return rn32(Q(a) * Q(b))


def add32(a, b):
    return rn32(Q(a) + Q(b))


def fma32(a, b, c):
    return rn32(Q(a) * Q(b) + Q(c))


def model(x, K, half_up=False):
    """fastexpf(x) for a float32 value x (Python float), constants K (dict of Python floats holding float32 values)"""
    if math.isnan(x):
        raise ValueError("NaN: use model_bits")
    x = max(-110.0, min(89.0, x))  # clamp (also +-inf)
    t = mul32(x, K["LOG2E"])
    n = math.floor(Q(t) + Q(1, 2)) if half_up else round(Q(t))  # nearest integer, ties to even
    assert -159 <= n <= 128
    r = fma32(-n, K["LN2HI"], x)
    r = fma32(-n, K["LN2LO"], r)
    q = fma32(K["C6"], r, K["C5"])
    q = fma32(q, r, K["C4"])
    q = fma32(q, r, K["C3"])
    q = fma32(q, r, K["C2"])
    r2 = mul32(r, r)
    p = add32(1.0, fma32(r2, q, r))
    assert 0.7 < p < 1.42
    if -125 <= n <= 125:
        y = Q(p) * pow2(n)  # normal, exact
        return float(y)
    n1 = n // 2  # floor
    n2 = n - n1
    return mul32(mul32(p, float(pow2(n1))), float(pow2(n2)))


def model_bits(u, K, half_up=False):
    x = f32(u)
    if math.isnan(x):
        return (u | 0x00400000) & 0xFFFFFFFF
    return bits32(model(x, K, half_up))
