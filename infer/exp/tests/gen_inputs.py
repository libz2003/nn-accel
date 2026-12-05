"""Test inputs for crexp (deterministic, seeded). Writes tests/build/inputs.bin (float64, little endian) and
tests/build/cats.txt ("name start count" per line). About 23.6 million inputs:

  special          +-0, +-inf, NaNs (quiet, signalling, payloads, negative), extremes, every integer in [-750, 712],
                   powers of two, thresholds and their neighbours
  random_bits      2.0e6 uniformly random 64-bit patterns over the finite doubles
  uniform_full     4.0e6 uniform in [-746, 710]
  tiny             2.0e6 with |x| log-uniform in [2^-1074, 2^-20], random sign
  tiny_midpoint    0.3e6 x = (2m+1) 2^-53, -(2m+1) 2^-54 and neighbours: 1 + x (or 1 - |x|) is (next to) a rounding
                   midpoint, e^x is within x^2/2 of it (needs the accurate path)
  thresholds       1.0e6 around overflow, underflow to 0, the subnormal boundary, the fast-path limit +-708, X_OVF, X_UNF:
                   consecutive doubles and random points nearby
  subnormal_out    1.0e6 uniform in [-745.14, -708.39] (subnormal results)
  softmax_uniform  10.0e6 uniform in [-50, 0]
  softmax_logits   1.0e6 x = z_i - max_j z_j for groups of 64 Gaussian logits (sigma 1 .. 8)
  softmax_small    1.0e6 -|x|, |x| log-uniform in [2^-30, 50], and uniform in [-1, 0]
  reduction_edges  1.0e6 next to (n + 1/2) ln2/128 (kd rounding flips) and next to n ln2/128 (r ~ 0)
  decimals         0.2e6 x = k / 1000
"""
import math
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "build")
os.makedirs(B, exist_ok=True)
rng = np.random.default_rng(20261103)
LN2_128 = math.log(2) / 128


def f64(bits):
    return np.array(bits, dtype=np.uint64).view(np.float64)


def neighbours(t, k):
    """k consecutive doubles below and above t (and t)"""
    b = np.frombuffer(struct.pack("<d", t), dtype=np.int64)[0]
    return np.arange(b - k, b + k + 1, dtype=np.int64).view(np.float64)  # (for t < 0 larger bits = more negative)


cats = []


def add(name, arr):
    arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    cats.append((name, arr))


# ---- special
sp = [0.0, -0.0, math.inf, -math.inf, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, math.log(2), -math.log(2),
      1.7976931348623157e308, -1.7976931348623157e308, 2.2250738585072014e-308, -2.2250738585072014e-308,
      5e-324, -5e-324, 709.782712893384, 709.7827128933841, -745.1332191019412, -745.1332191019411,
      708.0, -708.0, 709.79, -745.14, 709.0, -708.3964185322641, 1e-300, -1e-300, 1e300, -1e300]
sp += [float(k) for k in range(-750, 713)]
sp += [math.ldexp(1.0, e) for e in range(-1074, 1024)] + [-math.ldexp(1.0, e) for e in range(-1074, 1024)]
nan_bits = [0x7FF8000000000000, 0xFFF8000000000000, 0x7FF0000000000001, 0xFFF0000000000001, 0x7FF4000000000000,
            0x7FFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0x7FF8000000000123, 0x7FF0000000ABCDEF]
spa = np.concatenate([np.array(sp, dtype=np.float64), f64(nan_bits)])
for t in (709.782712893384, -745.1332191019412, 708.0, -708.0, 709.79, -745.14, -708.3964185322641):
    spa = np.concatenate([spa, neighbours(t, 64)])
add("special", spa)

# ---- random bit patterns over the finite doubles
rb = rng.integers(0, 2 ** 64, size=2_200_000, dtype=np.uint64)
rb = rb[(rb & np.uint64(0x7FF0000000000000)) != np.uint64(0x7FF0000000000000)][:2_000_000]
assert len(rb) == 2_000_000
add("random_bits", rb.view(np.float64))

add("uniform_full", rng.uniform(-746.0, 710.0, 4_000_000))

u = rng.uniform(-1074.0, -20.0, 2_000_000)
tiny = np.exp2(u) * rng.choice([-1.0, 1.0], 2_000_000)
tiny = np.where(tiny == 0, 5e-324, tiny)
add("tiny", tiny)

m = np.arange(50_000, dtype=np.float64)
tm = [(2 * m + 1) * 2.0 ** -53, -(2 * m + 1) * 2.0 ** -54]
tm = np.concatenate(tm)
tm = np.concatenate([tm, np.nextafter(tm, np.inf), np.nextafter(tm, -np.inf)])
add("tiny_midpoint", tm)

th = []
for t in (709.782712893384, -745.1332191019412, -708.3964185322641, 708.0, -708.0, 709.79, -745.14,
          -744.4400719213812, -743.7469247408213, 709.0):   # -1074 ln2, -1073 ln2: e^x near 2^-1074, 2^-1073
    th.append(neighbours(t, 20_000))
    th.append(t + rng.uniform(-1e-3, 1e-3, 60_000))
add("thresholds", np.concatenate(th))

add("subnormal_out", rng.uniform(-745.14, -708.39, 1_000_000))

add("softmax_uniform", rng.uniform(-50.0, 0.0, 10_000_000))

g = []
n_groups = 1_000_000 // 64
sig = rng.uniform(1.0, 8.0, n_groups)
z = rng.standard_normal((n_groups, 64)) * sig[:, None]
add("softmax_logits", (z - z.max(axis=1, keepdims=True)).ravel())

sm = np.concatenate([-np.exp2(rng.uniform(-30.0, math.log2(50.0), 500_000)), rng.uniform(-1.0, 0.0, 500_000)])
add("softmax_small", sm)

n = rng.integers(-130_000, 130_000, 500_000).astype(np.float64)
half = (n + 0.5) * LN2_128
off = rng.integers(-3, 4, 500_000)
re1 = half.view(np.int64) + np.where(half >= 0, off, -off)
n2 = rng.integers(-130_000, 130_000, 500_000).astype(np.float64)
whole = n2 * LN2_128
off2 = rng.integers(-3, 4, 500_000)
re2 = whole.view(np.int64) + np.where(whole >= 0, off2, -off2)
add("reduction_edges", np.concatenate([re1.view(np.float64), re2.view(np.float64)]))

add("decimals", rng.integers(-708_000, 709_000, 200_000) / 1000.0)

allx = np.concatenate([a for _, a in cats])
allx.astype("<f8").tofile(os.path.join(B, "inputs.bin"))
with open(os.path.join(B, "cats.txt"), "w") as f:
    s = 0
    for name, a in cats:
        f.write(f"{name} {s} {len(a)}\n")
        s += len(a)
print(f"inputs: {len(allx)} in {len(cats)} categories")
