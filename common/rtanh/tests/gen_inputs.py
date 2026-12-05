"""RTanh parity inputs: tests/build/inputs.bin = int64 n, then n little-endian doubles; tests/build/inputs.json = the parts and counts.
Deterministic (numpy default_rng, this file's own fixed generator constant). About 16.4M inputs:
  random (10.0M): 5M uniform [-40, 40]; 1.5M normal sd 3; 1M uniform [-1, 1]; 0.5M uniform [-2^-7, 2^-7]; 1M log-uniform magnitudes
          2^-1074 .. 2^1024 with random sign; 0.5M random 64-bit patterns (any bit pattern, so NaNs too;
          +-inf is almost surely not drawn: it is in the specials part); 0.5M uniform in
          [17, 19.0625] with random sign (where the double function is flat; the clamp acts in the upper part of it);
  windows: +-1000 consecutive doubles around 13 points, both signs (52,026): c = 19.0625; 17.75 and 17.8352 (in the region where
          x P/Q reaches or exceeds 1 and the clamp acts; it cannot act for |x| <= 17.0808, proof item 4); 15.68677 (the largest
          measured error, where the double function drops); atanh(1 - 2^-25) (the float32 rounding boundary of the store); the double
          saturation point 0x1.30fc1931f09cap+4; 0.5, 1, 2; 2^-26 and 2^-27 (near where the computed Q leaves 1: it is exactly 1
          below x = 1.5114e-8, proof item 6; P and Q are exactly 1 for |x| <= 2^-30, item 2); 2^-511 (s = x*x at the least normal)
          and 2^-537 (s at the least subnormal);
  specials (4,232): +-0, subnormals, +-least normal, +-max, +-inf, 8 NaN patterns, +-2^k for every k in [-1074, 1023], float32 limits;
  float32 slice (6,291,456): every float32 in [12, 16) (4,194,304, positive) and every float32 in [1, 1.25) negated (2,097,152)."""
import json, os, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(seed=20261126_11)


def f64(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


parts, names = [], []


def add(name, a):
    parts.append(np.asarray(a, dtype=np.float64)); names.append(name)


add("uniform [-40, 40]", rng.uniform(-40.0, 40.0, 5_000_000))
add("normal sd 3", rng.normal(0.0, 3.0, 1_500_000))
add("uniform [-1, 1]", rng.uniform(-1.0, 1.0, 1_000_000))
add("uniform [-2^-7, 2^-7]", rng.uniform(-2.0 ** -7, 2.0 ** -7, 500_000))
u = rng.uniform(-1074.0, 1024.0, 1_000_000)
with np.errstate(over="ignore", under="ignore"):
    lg = np.exp2(u)
lg = np.where(np.isinf(lg), np.finfo(np.float64).max, lg)
add("log-uniform magnitudes 2^-1074..2^1024, random sign", lg * np.where(rng.integers(0, 2, lg.size) == 1, -1.0, 1.0))
add("random 64-bit patterns", rng.integers(0, 2 ** 64, 500_000, dtype=np.uint64, endpoint=False).view(np.float64))
v = rng.uniform(17.0, 19.0625, 500_000)
add("uniform [17, 19.0625], random sign", v * np.where(rng.integers(0, 2, v.size) == 1, -1.0, 1.0))

WIN = {"c 19.0625": 19.0625, "17.75": 17.75, "17.8352": 17.8352, "15.68677": 15.68677,
       "atanh(1-2^-25)": 0.5 * np.log(2.0 ** 26 - 1.0), "RN53 saturation 0x1.30fc1931f09cap+4": float.fromhex("0x1.30fc1931f09cap+4"),
       "0.5": 0.5, "1": 1.0, "2": 2.0, "2^-26": 2.0 ** -26, "2^-27": 2.0 ** -27, "2^-511": 2.0 ** -511, "2^-537": 2.0 ** -537}
w = []
for c in WIN.values():
    b = np.array([c]).view(np.int64)[0]
    run = (np.arange(-1000, 1001, dtype=np.int64) + b).view(np.float64)
    w.append(run); w.append(-run)
add("windows +-1000 ulps x 13 points, both signs", np.concatenate(w))

sp = [0.0, -0.0, 5e-324, -5e-324, 1e-310, -1e-310, 2.225073858507201e-308, -2.225073858507201e-308, 2.2250738585072014e-308,
      -2.2250738585072014e-308, 1.7976931348623157e308, -1.7976931348623157e308, np.inf, -np.inf,
      3.4028234663852886e38, -3.4028234663852886e38, 1.401298464324817e-45, -1.401298464324817e-45, 1.1754943508222875e-38,
      -1.1754943508222875e-38, 1.1754942106924411e-38, -1.1754942106924411e-38, 19.0625, -19.0625, 1e300, -1e300, 1e-300, -1e-300]
nan_bits = [0x7FF8000000000000, 0xFFF8000000000000, 0x7FF0000000000001, 0xFFF0000000000001, 0x7FF4000000000000,
            0x7FFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0x7FF8000000000123]
p2 = np.ldexp(1.0, np.arange(-1074, 1024))
add("specials (+-0, subnormals, limits, inf, NaN patterns, +-2^k)",
    np.concatenate([np.array(sp), np.array(nan_bits, dtype=np.uint64).view(np.float64), p2, -p2]))

lo, hi = int(np.float32(12.0).view(np.uint32)), int(np.float32(16.0).view(np.uint32))
add("every float32 in [12, 16)", np.arange(lo, hi, dtype=np.uint32).view(np.float32).astype(np.float64))
lo, hi = int(np.float32(1.0).view(np.uint32)), int(np.float32(1.25).view(np.uint32))
add("every float32 in [1, 1.25), negated", -np.arange(lo, hi, dtype=np.uint32).view(np.float32).astype(np.float64))

x = np.concatenate(parts).astype("<f8")
n = x.size
os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
with open(os.path.join(HERE, "build", "inputs.bin"), "wb") as f:
    f.write(struct.pack("<q", n))
    f.write(x.tobytes())
info = {"n": int(n), "parts": [[nm, int(p.size)] for nm, p in zip(names, parts)], "windows": {k: float(v).hex() for k, v in WIN.items()},
        "n_random": int(sum(p.size for p in parts[:7])), "n_nan": int(np.isnan(x).sum()), "n_inf": int(np.isinf(x).sum()),
        "n_zero": int((x == 0).sum())}
json.dump(info, open(os.path.join(HERE, "build", "inputs.json"), "w"), indent=1)
print(json.dumps(info))
