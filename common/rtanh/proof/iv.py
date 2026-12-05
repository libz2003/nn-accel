# iv.py -- interval arithmetic and truncated Taylor series with interval coefficients, on MPFR (gmpy2) with directed
# rounding. Rigour rests on MPFR's correct rounding: every lower end is computed with rounding toward -inf, every upper
# end toward +inf, so each interval operation encloses the exact result for every choice of exact operands in its inputs.
# Never apply a Python operator (-x, abs(x), x + y, ...) to an mpfr here: those round to nearest in the default context.
# Only +, -, *, / and tanh of an interval are used; tanh is increasing, so [tanh_down(lo), tanh_up(hi)] encloses it.
import gmpy2
from gmpy2 import mpfr

PREC = 192
DN = gmpy2.context(precision=PREC, round=gmpy2.RoundDown)
UP = gmpy2.context(precision=PREC, round=gmpy2.RoundUp)


def set_prec(p):
    global PREC, DN, UP
    PREC = p
    DN = gmpy2.context(precision=p, round=gmpy2.RoundDown)
    UP = gmpy2.context(precision=p, round=gmpy2.RoundUp)


def exact(v):
    """a thin interval from a double or an integer (exact at PREC >= 64 bits)"""
    m = mpfr(v, PREC)
    assert m == v
    return (m, m)


def frac(fr):
    """an enclosure of a rational number (a fractions.Fraction or gmpy2.mpq)"""
    return (DN.div(mpfr(fr.numerator, PREC), mpfr(fr.denominator, PREC)), UP.div(mpfr(fr.numerator, PREC), mpfr(fr.denominator, PREC)))


def add(a, b):
    return (DN.add(a[0], b[0]), UP.add(a[1], b[1]))


def sub(a, b):
    return (DN.sub(a[0], b[1]), UP.sub(a[1], b[0]))


def neg(a):
    # through the directed contexts: a Python unary minus would round to the DEFAULT context's precision (53 bits)
    return (DN.sub(0, a[1]), UP.sub(0, a[0]))


def mul(a, b):
    a0, a1 = a
    b0, b1 = b
    if a0 >= 0 and b0 >= 0:
        return (DN.mul(a0, b0), UP.mul(a1, b1))
    if a1 <= 0 and b1 <= 0:
        return (DN.mul(a1, b1), UP.mul(a0, b0))
    if a0 >= 0 and b1 <= 0:
        return (DN.mul(a1, b0), UP.mul(a0, b1))
    if a1 <= 0 and b0 >= 0:
        return (DN.mul(a0, b1), UP.mul(a1, b0))
    lo = min(DN.mul(a0, b0), DN.mul(a0, b1), DN.mul(a1, b0), DN.mul(a1, b1))
    hi = max(UP.mul(a0, b0), UP.mul(a0, b1), UP.mul(a1, b0), UP.mul(a1, b1))
    return (lo, hi)


def sqr(a):
    a0, a1 = a
    if a0 >= 0:
        return (DN.mul(a0, a0), UP.mul(a1, a1))
    if a1 <= 0:
        return (DN.mul(a1, a1), UP.mul(a0, a0))
    m = max(UP.sub(0, a0), a1)      # -a0 through the upward context (a Python unary minus would round to 53 bits)
    return (mpfr(0), UP.mul(m, m))


def div(a, b):
    b0, b1 = b
    if b0 <= 0 <= b1:
        raise ZeroDivisionError('interval divisor contains 0')
    a0, a1 = a
    q = [DN.div(a0, b0), DN.div(a0, b1), DN.div(a1, b0), DN.div(a1, b1)]
    r = [UP.div(a0, b0), UP.div(a0, b1), UP.div(a1, b0), UP.div(a1, b1)]
    return (min(q), max(r))


def divint(a, k):
    """a / k for a positive integer k"""
    return (DN.div(a[0], k), UP.div(a[1], k))


def mulint(a, k):
    return (DN.mul(a[0], k), UP.mul(a[1], k))


def tanh(a):
    return (DN.tanh(a[0]), UP.tanh(a[1]))


def absmax(a):
    """an upper bound of |v| over the interval (never Python abs(): it rounds to the default context)"""
    lo = UP.sub(0, a[0])
    hi = UP.add(a[1], 0)
    return max(lo, hi)


def zero():
    return (mpfr(0), mpfr(0))


# ---- truncated Taylor series in u: lists of intervals, coefficient k = f^(k)(x0) / k!  (length n + 1)

def s_const(a, n):
    return [a] + [zero() for _ in range(n)]


def s_mul(A, B):
    n = len(A) - 1
    out = []
    for k in range(n + 1):
        acc = zero()
        for j in range(k + 1):
            if (A[j][0] == 0 and A[j][1] == 0) or (B[k - j][0] == 0 and B[k - j][1] == 0):
                continue
            acc = add(acc, mul(A[j], B[k - j]))
        out.append(acc)
    return out


def s_div(A, B):
    """A / B with B[0] not containing 0: C_k = (A_k - sum_{j=1..k} B_j C_{k-j}) / B_0"""
    n = len(A) - 1
    C = []
    for k in range(n + 1):
        acc = A[k]
        for j in range(1, k + 1):
            if B[j][0] == 0 and B[j][1] == 0:
                continue
            acc = sub(acc, mul(B[j], C[k - j]))
        C.append(div(acc, B[0]))
    return C


def s_tanh(x0, n):
    """Taylor coefficients of tanh(x0 + u) for x0 in the interval x0 (enclosures valid for every point of x0):
    T' = 1 - T^2  =>  (k+1) T_{k+1} = [k == 0] - sum_{j=0..k} T_j T_{k-j}"""
    T = [tanh(x0)]
    for k in range(n):
        acc = zero()
        for j in range((k + 1) // 2):           # pairs j < k - j
            acc = add(acc, mul(T[j], T[k - j]))
        acc = mulint(acc, 2)
        if k % 2 == 0:
            acc = add(acc, sqr(T[k // 2]))
        num = sub((mpfr(1), mpfr(1)), acc) if k == 0 else neg(acc)
        T.append(divint(num, k + 1))
    return T
