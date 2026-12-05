"""Parity inputs: tests/build/inputs.bin = int64 n, n doubles x, n doubles b (gate second input). Deterministic (seed 20261103)."""
import json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import rsilu  # noqa: E402  (numpy reference only)
C = json.load(open(os.path.join(HERE, "..", "coeffs.json")))
rng = np.random.default_rng(20261103)

def f64(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]

edge = [0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308, -2.2250738585072014e-308, 2.225073858507201e-308,
        1e-300, -1e-300, 1e-200, -1e-200, 1e-30, -1e-30, 1e-20, -1e-20, 1e-10, -1e-10, 1e-8, -1e-8,
        1.401298464324817e-45, -1.401298464324817e-45, 1.1754943508222875e-38, -1.1754943508222875e-38, 1e-40, -1e-40,
        3.4028234663852886e38, -3.4028234663852886e38, 3.4028235677973366e38, -3.4028235677973366e38,  # float max, first value rounding to float inf
        1e300, -1e300, 1.7976931348623157e308, -1.7976931348623157e308, 1e20, -1e20, 1e10, -1e10, 1e7, -1e7,
        float("inf"), float("-inf"), float("nan"), -float("nan"), f64(0x7FF0000000000001), f64(0xFFF8000000000123), f64(0x7FF4000000000000),
        1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 100.0, -100.0, 50.0, -50.0, 88.7, -88.7, 700.0, -700.0, 745.2, -745.2]
# around the guard 1e6 (double neighbours, float neighbours, relative steps)
g = 1e6
for s in (1, -1):
    edge += [s * g, s * np.nextafter(g, 0), s * np.nextafter(g, np.inf)]
    gf = np.float32(g)
    edge += [s * float(np.nextafter(gf, np.float32(0))), s * float(np.nextafter(gf, np.float32(np.inf)))]
    edge += [s * g * (1 + k * 1e-12) for k in range(-50, 51)]
    edge += [s * g * (1 + k * 1e-7) for k in range(-50, 51)]
# the fit's error maxima (t > 0), both signs, with neighbours
for t in C["error_bounds"]["active_t"]:
    for s in (1, -1):
        edge += [s * t * (1 + k * 1e-9) for k in range(-20, 21)]
# near 0
for k in range(1, 200):
    edge += [k * 1e-9, -k * 1e-9, k * 1e-6, -k * 1e-6]
edge = np.array(edge, dtype=np.float64)

parts = [edge]
for sc in (1e-6, 1e-3, 0.1, 1.0, 3.0, 10.0, 100.0, 1e4, 1e6):
    parts.append(rng.standard_normal(100_000) * sc)
parts.append(rng.uniform(-30, 30, 200_000))
parts.append(rng.uniform(-2e6, 2e6, 50_000))
# float-representable values (exercise the float path without input rounding), including float denormals
parts.append(rng.standard_normal(50_000).astype(np.float32).astype(np.float64))
parts.append((rng.standard_normal(10_000) * 1e-40).astype(np.float32).astype(np.float64))
# log-uniform magnitudes over the whole double range
parts.append(np.sign(rng.standard_normal(40_000)) * 10.0 ** rng.uniform(-320, 308, 40_000))
# Near float32 rounding boundaries: the outputs that are stored as float (d_store_f, gate_d) hide a 1-ulp double
# difference unless the double result sits next to a float32 rounding midpoint. (1) x such that rsilu_d(x) is within a
# few double ulps of a float32 midpoint (Newton on the reference, then +-3 ulp walks in x).
def f32_mid(y):
    f = y.astype(np.float32)
    g = np.where(f.astype(np.float64) < y, np.nextafter(f, np.float32(np.inf)), np.nextafter(f, np.float32(-np.inf)))
    return (f.astype(np.float64) + g.astype(np.float64)) / 2


x0 = np.concatenate([rng.uniform(-30, 30, 20_000), rng.standard_normal(10_000) * 3])
with np.errstate(all="ignore"):
    m = f32_mid(rsilu.rsilu_ref(x0))
    for _ in range(3):
        x0 = x0 + (m - rsilu.rsilu_ref(x0)) / rsilu.rsilu_ref_deriv(x0)
x0 = x0[np.isfinite(x0) & (np.abs(rsilu.rsilu_ref_deriv(x0)) > 1e-3)]
up, dn = x0.copy(), x0.copy()
fam = [x0]
for k in range(3):
    up = np.nextafter(up, np.inf); dn = np.nextafter(dn, -np.inf); fam += [up.copy(), dn.copy()]
x_storef = np.concatenate(fam)
parts.append(x_storef)
# (2) gate: a random, b such that rsilu_d(a) * b is within a few ulps of a float32 midpoint (b walks +-3 ulps)
a0 = np.concatenate([rng.uniform(-12, 12, 20_000), rng.standard_normal(10_000) * 3])
s0 = rsilu.rsilu_ref(a0)
keep = np.abs(s0) > 1e-6
a0, s0 = a0[keep], s0[keep]
b0 = rng.standard_normal(a0.size) * 2
b0 = f32_mid(s0 * b0) / s0
fa, fb = [a0], [b0]
up, dn = b0.copy(), b0.copy()
for k in range(3):
    up = np.nextafter(up, np.inf); dn = np.nextafter(dn, -np.inf); fa += [a0, a0]; fb += [up.copy(), dn.copy()]
x_gate, b_gate = np.concatenate(fa), np.concatenate(fb)
parts.append(x_gate)
x = np.concatenate(parts)
n = x.size
b = rng.standard_normal(n)
b[: edge.size] = rng.standard_normal(edge.size) * 3
b[n - x_gate.size:] = b_gate
idx_gate0 = n - x_gate.size
# some special b values
idx = rng.choice(idx_gate0, 400, replace=False)
b[idx[:100]] = 0.0; b[idx[100:200]] = -0.0; b[idx[200:250]] = np.inf; b[idx[250:300]] = -np.inf; b[idx[300:350]] = np.nan; b[idx[350:]] = 1e30
os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
with open(os.path.join(HERE, "build", "inputs.bin"), "wb") as f:
    f.write(struct.pack("<q", n)); f.write(x.astype("<f8").tobytes()); f.write(b.astype("<f8").tobytes())
print(json.dumps({"n": int(n), "n_edge": int(edge.size), "n_near_f32_midpoint_value": int(x_storef.size),
                  "n_near_f32_midpoint_gate": int(x_gate.size), "n_nan_x": int(np.isnan(x).sum()), "n_inf_x": int(np.isinf(x).sum())}))
