"""Reference RN(e^x) for binary64 with mpmath (used by gen_constants.py and the tests).

exp_rn_bits(x, prec=300) -> bits of the double nearest to e^x (ties to even; never happen for x != 0), including
subnormal results, +0 underflow and +inf overflow. The prec-bit mpmath value (mpf_exp, round to nearest) is within a
few units of its last place of e^x; the rounding is taken only if the approximation is more than 8 such units away from
the binary64 rounding midpoint, otherwise it is recomputed with 4x the precision (never needed in practice: the hardest
binary64 exp inputs are ~2^-120 away from a midpoint, relative).

midpoint_distance(x, prec=300) -> (bits, d) where d = |e^x - nearest binary64 midpoint| / ulp, as an mpf. A value
d ~ 2^-m means m - 1 identical bits after the round bit.
"""
import math
import struct

from mpmath.libmp import from_float, mpf_exp, normalize

INF_BITS = 0x7FF0000000000000
NAN_BITS = 0x7FF8000000000000


def _bits(f):
    return int.from_bytes(struct.pack("<d", f), "little")


def _round(man, exp, slack):
    """round the positive value man * 2^exp to binary64 (RN, ties to even); returns (bits, rem, half, s) or None if
    the value is within `slack` units (of 2^exp) of a midpoint"""
    bc = man.bit_length()
    E = exp + bc - 1                       # floor(log2 v)
    if E >= 1024:
        return INF_BITS, 0, 1, 0
    ulpexp = max(E - 52, -1074)
    s = ulpexp - exp
    if s <= 0:                             # exactly representable (only e^0 = 1)
        n = man << (-s)
        rem, half = 0, 1
        up = False
    else:
        n = man >> s
        rem = man & ((1 << s) - 1)
        half = 1 << (s - 1)
        if abs(rem - half) <= slack:
            return None
        up = rem > half
    if up:
        n += 1
    if n == 1 << 53:
        n >>= 1
        ulpexp += 1
    if ulpexp > 1023 - 52:
        return INF_BITS, rem, half, s
    if n < (1 << 52):                      # subnormal (ulpexp == -1074) or zero
        return n, rem, half, s
    return ((ulpexp + 52 + 1023) << 52) | (n - (1 << 52)), rem, half, s


def exp_rn_bits(x, prec=300):
    if x != x:
        return NAN_BITS
    if x == math.inf:
        return INF_BITS
    if x == -math.inf:
        return 0
    if x == 0:
        return _bits(1.0)
    if x > 710:
        return INF_BITS
    if x < -746:
        return 0
    while True:
        sign, man, exp, bc = mpf_exp(from_float(x), prec, "n")
        r = _round(man, exp, 8)
        if r is not None:
            return r[0]
        prec *= 4


def midpoint_distance(x, prec=300):
    """(bits, d): d = distance of e^x to the nearest binary64 rounding midpoint in ulps (normal results only)"""
    from mpmath import mpf, ldexp
    sign, man, exp, bc = mpf_exp(from_float(x), prec, "n")
    r = _round(man, exp, -1)
    bits, rem, half, s = r
    if s <= 0:
        return bits, mpf(0.5)
    return bits, ldexp(mpf(abs(rem - half)), -s)


def to_float(bits):
    return struct.unpack("<d", int(bits).to_bytes(8, "little"))[0]
