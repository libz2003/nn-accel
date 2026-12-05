# canon.py -- the canonical double evaluation of rtanh in plain Python floats (CPython evaluates every float operation
# separately in IEEE binary64 with round to nearest: no contraction is possible), for the few points the proofs look at.
# The library's C / JS / numpy / torch functions are tested bit-equal to this order by the library's own tests.
import math


def rtanh_canon(x, p, q, c, clamp=True):
    """p, q: coefficient lists (constant term first) as floats; c: the threshold"""
    if x != x:
        return x
    a = abs(x)
    if a > c:
        return -1.0 if x < 0 else 1.0
    s = x * x
    P = p[-1] * s
    P = P + p[-2]
    for k in range(len(p) - 3, -1, -1):
        P = P * s
        P = P + p[k]
    Q = q[-1] * s
    Q = Q + q[-2]
    for k in range(len(q) - 3, -1, -1):
        Q = Q * s
        Q = Q + q[k]
    y = x * P
    y = y / Q
    if clamp:
        y = 1.0 if y > 1.0 else y
        y = -1.0 if y < -1.0 else y
    return y


def ulp(v):
    """the ulp of a finite double v (spacing above |v| within its binade)"""
    v = abs(v)
    if v == 0:
        return 5e-324
    m, e = math.frexp(v)           # v = m 2^e, 0.5 <= m < 1
    return max(math.ldexp(1.0, e - 53), 5e-324)
