"""QSiLU parity inputs: tests/build/q_inputs.bin = int64 n, n doubles x, n doubles b (gate second input). Deterministic (seed 20261104).
Same families as gen_inputs.py (RSiLU), with the QSiLU error maxima and two kinds of float32-rounding-midpoint inputs."""
import json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import qsilu  # noqa: E402  (numpy reference only)
C = json.load(open(os.path.join(HERE, "..", "qsilu.json"), encoding="utf-8"))
rng = np.random.default_rng(20261104)


def f64(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


edge = [0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308, -2.2250738585072014e-308, 2.225073858507201e-308,
        1e-300, -1e-300, 1e-200, -1e-200, 1e-160, -1e-160, 1e-155, -1e-155, 1e-30, -1e-30, 1e-20, -1e-20, 1e-10, -1e-10, 1e-8, -1e-8,
        1.401298464324817e-45, -1.401298464324817e-45, 2.802596928649634e-45, -2.802596928649634e-45, 1.1754943508222875e-38,
        -1.1754943508222875e-38, 1.1754942106924411e-38, -1.1754942106924411e-38, 1e-40, -1e-40, 1e-22, -1e-22, 1e-23, -1e-23,
        3.4028234663852886e38, -3.4028234663852886e38, 3.4028235677973366e38, -3.4028235677973366e38,  # float max, first value rounding to float inf
        3.4028235677973362e38, -3.4028235677973362e38,  # the largest double that rounds to float max
        1e300, -1e300, 1.7976931348623157e308, -1.7976931348623157e308, 1e20, -1e20, 1e10, -1e10, 1e7, -1e7,
        float("inf"), float("-inf"), float("nan"), -float("nan"), f64(0x7FF0000000000001), f64(0xFFF8000000000123), f64(0x7FF4000000000000),
        1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 100.0, -100.0, 50.0, -50.0, 88.7, -88.7, 700.0, -700.0, 745.2, -745.2,
        np.sqrt(2 / C["a"]), -np.sqrt(2 / C["a"])]   # a t^2 = 2: where QSiLU' crosses 0 for x < 0 (2 - u = 0)
# around the guard 1e6 (double neighbours, float neighbours, relative steps)
g = 1e6
for s in (1, -1):
    edge += [s * g, s * np.nextafter(g, 0), s * np.nextafter(g, np.inf)]
    gf = np.float32(g)
    edge += [s * float(np.nextafter(gf, np.float32(0))), s * float(np.nextafter(gf, np.float32(np.inf)))]
    edge += [s * g * (1 + k * 1e-12) for k in range(-50, 51)]
    edge += [s * g * (1 + k * 1e-7) for k in range(-50, 51)]
# the fit's error maxima, the dip, both signs, with neighbours
eb = C["error_bounds"]
for t in (eb["value_err_at_abs_x"], eb["deriv_err_at_abs_x"], -eb["min_at_x"]):
    for s in (1, -1):
        edge += [s * t * (1 + k * 1e-9) for k in range(-20, 21)]
# near 0 (a t^2 underflows / is tiny)
for k in range(1, 200):
    edge += [k * 1e-9, -k * 1e-9, k * 1e-6, -k * 1e-6, k * 1e-160, -k * 1e-160]
edge = np.array(edge, dtype=np.float64)

parts = [edge]
for sc in (1e-6, 1e-3, 0.1, 1.0, 3.0, 10.0, 100.0, 1e4, 1e6):
    parts.append(rng.standard_normal(100_000) * sc)
parts.append(rng.uniform(-30, 30, 200_000))
parts.append(rng.uniform(-2e6, 2e6, 50_000))
# float-representable values (the float path without input rounding), including float denormals
parts.append(rng.standard_normal(50_000).astype(np.float32).astype(np.float64))
parts.append((rng.standard_normal(10_000) * 1e-40).astype(np.float32).astype(np.float64))
# random float32 bit patterns (every exponent, incl. denormals, inf, nan)
with np.errstate(invalid="ignore"):   # signalling NaN patterns
    parts.append(rng.integers(0, 2 ** 32, 60_000, dtype=np.uint64).astype(np.uint32).view(np.float32).astype(np.float64))
# log-uniform magnitudes over the whole double range
parts.append(np.sign(rng.standard_normal(40_000)) * 10.0 ** rng.uniform(-320, 308, 40_000))


def f32_mid(y):
    f = y.astype(np.float32)
    g = np.where(f.astype(np.float64) < y, np.nextafter(f, np.float32(np.inf)), np.nextafter(f, np.float32(-np.inf)))
    return (f.astype(np.float64) + g.astype(np.float64)) / 2


# (1) x such that qsilu_d(x) is within a few double ulps of a float32 midpoint (Newton, then +-3 ulp walks in x): these expose a
#     1-ulp double difference in the outputs that are stored as float (d_store_f, gate_d)
x0 = np.concatenate([rng.uniform(-30, 30, 20_000), rng.standard_normal(10_000) * 3])
with np.errstate(all="ignore"):
    m = f32_mid(qsilu.qsilu_ref(x0))
    for _ in range(3):
        x0 = x0 + (m - qsilu.qsilu_ref(x0)) / qsilu.qsilu_ref_deriv(x0)
    x0 = x0[np.isfinite(x0) & (np.abs(qsilu.qsilu_ref_deriv(x0)) > 1e-3)]
up, dn = x0.copy(), x0.copy()
fam = [x0]
for k in range(3):
    up = np.nextafter(up, np.inf); dn = np.nextafter(dn, -np.inf); fam += [up.copy(), dn.copy()]
x_storef = np.concatenate(fam)
parts.append(x_storef)
# (2) gate: a random, b such that qsilu_d(a) * b is within a few ulps of a float32 midpoint (b walks +-3 ulps)
a0 = np.concatenate([rng.uniform(-12, 12, 20_000), rng.standard_normal(10_000) * 3])
s0 = qsilu.qsilu_ref(a0)
keep = np.abs(s0) > 1e-6
a0, s0 = a0[keep], s0[keep]
b0 = rng.standard_normal(a0.size) * 2
b0 = f32_mid(s0 * b0) / s0
fa, fb = [a0], [b0]
up, dn = b0.copy(), b0.copy()
for k in range(3):
    up = np.nextafter(up, np.inf); dn = np.nextafter(dn, -np.inf); fa += [a0, a0]; fb += [up.copy(), dn.copy()]
x_gate, b_gate = np.concatenate(fa), np.concatenate(fb)
# (3) the input conversion double -> float32 (C (float)x / vcvt, JS Math.fround, torch .float()): x exactly halfway between two
#     float32 values (ties-to-even) and +-1 double ulp around it, over many exponents incl. the float32 subnormal range
fx = (rng.standard_normal(20_000) * 10.0 ** rng.uniform(-44, 38, 20_000)).astype(np.float32)
fx = fx[np.isfinite(fx)]
mid = (fx.astype(np.float64) + np.nextafter(fx, np.float32(np.inf)).astype(np.float64)) / 2
mid = mid[np.isfinite(mid)]
x_tie = np.concatenate([mid, np.nextafter(mid, np.inf), np.nextafter(mid, -np.inf)])
parts.append(x_tie)
parts.append(x_gate)
x = np.concatenate(parts)
n = x.size
b = rng.standard_normal(n)
b[: edge.size] = rng.standard_normal(edge.size) * 3
b[n - x_gate.size:] = b_gate
idx_gate0 = n - x_gate.size
# b in the tie block: float32 ties too (moderate magnitudes, so the product is finite)
bf = (rng.standard_normal(x_tie.size) * 10.0 ** rng.uniform(-3, 3, x_tie.size)).astype(np.float32)
bmid = (bf.astype(np.float64) + np.nextafter(bf, np.float32(np.inf)).astype(np.float64)) / 2
b[idx_gate0 - x_tie.size: idx_gate0] = bmid + rng.integers(-1, 2, bmid.size) * np.spacing(bmid)
idx_gate0 -= x_tie.size
idx = rng.choice(idx_gate0, 500, replace=False)
b[idx[:100]] = 0.0; b[idx[100:200]] = -0.0; b[idx[200:250]] = np.inf; b[idx[250:300]] = -np.inf; b[idx[300:350]] = np.nan
b[idx[350:400]] = 1e30; b[idx[400:450]] = 1e-40; b[idx[450:]] = 3.5e38
os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
with open(os.path.join(HERE, "build", "q_inputs.bin"), "wb") as f:
    f.write(struct.pack("<q", n)); f.write(x.astype("<f8").tobytes()); f.write(b.astype("<f8").tobytes())
print(json.dumps({"n": int(n), "n_edge": int(edge.size), "n_near_f32_midpoint_value": int(x_storef.size),
                  "n_near_f32_midpoint_gate": int(x_gate.size), "n_f32_ties_input_conversion": int(x_tie.size), "n_nan_x": int(np.isnan(x).sum()), "n_inf_x": int(np.isinf(x).sum())}))
