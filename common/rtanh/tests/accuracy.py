"""RTanh accuracy against MPFR (gmpy2). Measured is the C function itself (c_eval.c built as a shared library with the production flags
-O3 -mcpu=native -ffp-contract=off: rtanh_d_array, NEON pairs + scalar tail), and every chunk is first checked bit for bit against the
numpy reference rtanh_ref.
  accuracy.py                 the input set of the design's re-measurement kinds (stage K's S1: the same parts and sizes except
                              the special values, 4,215 here and 4,221 in S1; 17,052,239 doubles; this file's own
                              generator constant) -> tests/out/accuracy.json
  accuracy.py --f32 LO HI     every float32 with bits in [LO, HI) as a double input (e.g. 0x31000000 0x42000000 = every float32 in
                              [2^-29, 32), 285,212,672 values, about 2 minutes on an M5 Pro) -> tests/out/accuracy_f32.json
  --workers K                 worker processes (default 3)
Reference: tanh at 128 bits, kept as hi + lo (hi = RN53(tanh x) unless lo is exactly half an ulp: then recomputed at 600 bits; a float32
midpoint with lo = 0 recomputed at 2300 bits). ulp = the ulp of the exact value's binade (subnormal floor 2^-1074). RN24 = the correctly
rounded float32 of tanh x (midpoint-safe). Per input part and per |x| region: n, max error in ulp (and where), mean ulp, count
t != RN53(tanh x), max relative error (and where), count z = f32(t) != RN24(tanh x) and how many of those have t = RN53(tanh x) (a
double rounding at a float32 midpoint), max |z - tanh x| in float32 ulp. Default mode also: oddness (t(-x) = -t(x) bit for bit), |t| <= 1,
NaN in = NaN out, and the drops of t on 2,000,000 consecutive doubles from 15.6866 (the double function is not monotone there)."""
import ctypes, json, os, subprocess, sys, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
B = os.path.join(HERE, "build")
LIB = os.path.join(B, "libc_eval.dylib")
sys.path.insert(0, os.path.join(ROOT, "python"))
EDGES = [0.0, 2.0 ** -28, 2.0 ** -8, 0.5, 1.0, 3.0, 0.5 * np.log(2.0 ** 26 - 1.0), 15.0, 17.75, 19.0625]
BNAME = ["[0,2^-28)", "[2^-28,2^-8)", "[2^-8,0.5)", "[0.5,1)", "[1,3)", "[3,9.0109)", "[9.0109,15)", "[15,17.75)", "[17.75,19.0625]",
         "(19.0625,inf]", "NaN"]
PNAME = ["uniform [-40,40]", "log-uniform 2^-1074..2^1024", "normal sd 3", "uniform [-1,1]", "uniform [-2^-7,2^-7]",
         "random 64-bit patterns", "random float32 in [2^-30,64), random sign", "thresholds +-1000 ulps, both signs", "specials",
         "float32 range"]
CH = 1 << 18
_lib = None


def inputs():
    rng = np.random.default_rng(seed=3_2026_1126)
    P = [rng.uniform(-40.0, 40.0, 10_000_000)]
    with np.errstate(over="ignore", under="ignore"):
        lg = np.exp2(rng.uniform(-1074.0, 1024.0, 2_000_000))
    lg = np.where(np.isinf(lg), np.finfo(np.float64).max, lg)
    P.append(lg * np.where(rng.integers(0, 2, lg.size) == 1, -1.0, 1.0))
    P.append(rng.normal(0.0, 3.0, 1_500_000))
    P.append(rng.uniform(-1.0, 1.0, 1_000_000))
    P.append(rng.uniform(-2.0 ** -7, 2.0 ** -7, 500_000))
    P.append(rng.integers(0, 2 ** 64, 1_000_000, dtype=np.uint64).view(np.float64))
    lo32, hi32 = int(np.float32(2.0 ** -30).view(np.uint32)), int(np.float32(64.0).view(np.uint32))
    f = rng.integers(lo32, hi32, 1_000_000, dtype=np.uint32).view(np.float32).astype(np.float64)
    P.append(f * np.where(rng.integers(0, 2, f.size) == 1, -1.0, 1.0))
    TH = [2.0 ** -28, 2.0 ** -25, 2.0 ** -8, 0.5, 1.0, 3.0, 5.25, 0.5 * np.log(2.0 ** 26 - 1.0), 10.0625,
          float.fromhex("0x1.30fc1931f09cap+4"), 19.0625, 22.0]
    th = []
    for c in TH:
        b = np.array([c]).view(np.int64)[0]
        run = (np.arange(-1000, 1001, dtype=np.int64) + b).view(np.float64)
        th += [run, -run]
    P.append(np.concatenate(th))
    sp = np.array([0.0, -0.0, 5e-324, -5e-324, 2.225073858507201e-308, -2.225073858507201e-308, 2.2250738585072014e-308,
                   -2.2250738585072014e-308, 1.7976931348623157e308, -1.7976931348623157e308, np.inf, -np.inf, 1e-310, -1e-310,
                   3.4028234663852886e38, 1.401298464324817e-45, 1.1754943508222875e-38, np.nan, -np.nan])
    p2 = np.ldexp(1.0, np.arange(-1074, 1024))
    P.append(np.concatenate([sp, p2, -p2]))
    x = np.concatenate(P).astype("<f8")
    part = np.concatenate([np.full(p.size, i, dtype=np.uint8) for i, p in enumerate(P)])
    return x, part


def rn24(hi, lo):
    """RN24(hi + lo): the float32 nearest to the exact value; if hi is exactly a float32 midpoint, lo decides. Also the midpoint mask."""
    with np.errstate(over="ignore", invalid="ignore"):
        z0 = hi.astype(np.float32); z0d = z0.astype(np.float64)
        z1 = np.nextafter(z0, np.where(hi > z0d, np.float32(np.inf), np.float32(-np.inf)))
        mid = np.isfinite(hi) & (hi != z0d) & (hi == (z0d + z1.astype(np.float64)) * 0.5)
        zr = z0.copy()
        if mid.any():
            zr[mid] = np.nextafter(hi[mid], np.where(lo[mid] > 0, np.inf, -np.inf)).astype(np.float32)
    return zr, mid


def refs(x):
    import gmpy2
    tanh, mpfr = gmpy2.tanh, gmpy2.mpfr
    ys = [tanh(mpfr(v)) for v in x.tolist()]
    hi = np.array([float(y) for y in ys], dtype=np.float64)
    lo = np.array([float(y - h) for y, h in zip(ys, hi.tolist())], dtype=np.float64)
    e = np.frexp(hi)[1]
    with np.errstate(invalid="ignore"):
        amb = np.isfinite(hi) & (lo != 0) & (np.abs(lo) == np.ldexp(1.0, np.maximum(e - 54, -1075)))
    nredo = int(amb.sum())
    if nredo:
        with gmpy2.local_context(gmpy2.context(), precision=600):
            for i in np.flatnonzero(amb):
                y = tanh(mpfr(float(x[i]))); h = float(y); hi[i] = h; lo[i] = float(y - h)
    _, mid = rn24(hi, lo)
    redo = mid & (lo == 0)
    if redo.any():
        with gmpy2.local_context(gmpy2.context(), precision=2300):
            for i in np.flatnonzero(redo):
                y = tanh(mpfr(float(x[i]))); h = float(y); hi[i] = h; dd = y - h
                lo[i] = float(dd) if float(dd) != 0 else (5e-324 if dd > 0 else -5e-324 if dd < 0 else 0.0)
        nredo += int(redo.sum())
    return hi, lo, nredo


def region(x):
    a = np.abs(x)
    br = np.searchsorted(EDGES, a, side="right") - 1        # EDGES[k] <= |x| < EDGES[k+1]; the last region is closed at 19.0625
    b = np.where(a == 19.0625, 8, np.where(a > 19.0625, 9, np.clip(br, 0, 8)))
    return np.where(np.isnan(x), 10, b)


def init():
    global _lib
    import gmpy2
    gmpy2.set_context(gmpy2.context(precision=128))
    _lib = ctypes.CDLL(LIB)
    _lib.c_eval_array.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]


def c_eval(x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.empty_like(x)
    _lib.c_eval_array(x.ctypes.data, y.ctypes.data, x.size)
    return y


def work(task):
    import rtanh
    kind, a, b = task[:3]
    if kind == "s1":
        x = np.fromfile(task[3], dtype="<f8", count=b - a, offset=8 * a)
        part = np.fromfile(task[4], dtype=np.uint8, count=b - a, offset=a).astype(np.int64)
    else:
        x = np.arange(a, b, dtype=np.uint64).astype(np.uint32).view(np.float32).astype(np.float64)
        part = np.full(x.size, 9, dtype=np.int64)
    t = c_eval(x)
    r = rtanh.rtanh_ref(x)
    nt, nr = np.isnan(t), np.isnan(r)
    ne_ref = int((nt != nr).sum() + (t.view(np.uint64)[~nt & ~nr] != r.view(np.uint64)[~nt & ~nr]).sum())
    hi, lo, nredo = refs(x)
    fin = ~np.isnan(x)
    m, E = np.frexp(hi)
    below = (np.abs(m) == 0.5) & (lo != 0) & (np.sign(lo) == -np.sign(hi))
    ulp = np.ldexp(1.0, np.maximum(E - 53 - below, -1074))
    ulp32 = np.ldexp(1.0, np.maximum(E - 24 - below, -149))
    zr, _ = rn24(hi, lo)
    with np.errstate(all="ignore"):
        dd = (t - hi) - lo
        err = np.where(fin, np.abs(dd) / ulp, 0.0)
        rel = np.where(fin & (hi != 0), np.abs(dd) / np.abs(hi), 0.0)
        notcr = fin & (t.view(np.uint64) != hi.view(np.uint64))
        z = t.astype(np.float32)
        zerr = np.where(fin, np.abs((z.astype(np.float64) - hi) - lo) / ulp32, 0.0)
        zne = fin & (z.view(np.uint32) != zr.view(np.uint32))
    out = {}
    for kd, key in (("part", part), ("region", region(x))):
        for k in np.unique(key):
            s = key == k
            es, rs, xs = err[s], rel[s], x[s]
            ia, ir = int(np.argmax(es)), int(np.argmax(rs))
            out[(kd, int(k))] = [int(s.sum()), float(es[ia]), float(xs[ia]), float(es.sum()), int(notcr[s].sum()), float(rs[ir]),
                                 float(xs[ir]), int(zne[s].sum()), int((zne & ~notcr)[s].sum()), float(zerr[s].max())]
    zx = x[zne][:20].tolist()
    return out, nredo, ne_ref, x.size, zx


def merge(acc, st):
    for k, s in st.items():
        if k not in acc:
            acc[k] = list(s); continue
        A = acc[k]
        if s[1] > A[1]: A[1], A[2] = s[1], s[2]
        if s[5] > A[5]: A[5], A[6] = s[5], s[6]
        A[0] += s[0]; A[3] += s[3]; A[4] += s[4]; A[7] += s[7]; A[8] += s[8]; A[9] = max(A[9], s[9])


FIELDS = ["n", "max_ulp", "max_ulp_at_x", "sum_ulp", "not_RN53", "max_rel", "max_rel_at_x", "z_ne_RN24", "z_ne_RN24_with_t_RN53",
          "max_z_err_f32ulp"]


def row(v):
    d = dict(zip(FIELDS, v))
    d["mean_ulp"] = d.pop("sum_ulp") / d["n"] if d["n"] else 0.0
    d["max_ulp_at_x"] = float(d["max_ulp_at_x"]).hex() + f" ({d['max_ulp_at_x']:.17g})"
    d["max_rel_at_x"] = float(d["max_rel_at_x"]).hex() + f" ({d['max_rel_at_x']:.17g})"
    return d


def main():
    a = sys.argv[1:]
    workers = 3
    if "--workers" in a:
        i = a.index("--workers"); workers = int(a[i + 1]); del a[i:i + 2]
    f32 = None
    if "--f32" in a:
        i = a.index("--f32"); f32 = (int(a[i + 1], 0), int(a[i + 2], 0)); del a[i:i + 3]
    t0 = time.time()
    os.makedirs(B, exist_ok=True)
    subprocess.run(["clang", "-std=c11", "-O3", "-mcpu=native", "-ffp-contract=off", "-fno-fast-math", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", "-o", LIB, os.path.join(HERE, "c_eval.c"), "-lm"], check=True)
    init()
    res = {"mode": "f32 range" if f32 else "s1 kinds", "c_build": "-O3 -mcpu=native -ffp-contract=off (rtanh_d_array)",
           "c_info_neon10_barrier1": _lib.c_eval_info()}
    if f32:
        tasks = [("f32", s, min(s + CH, f32[1])) for s in range(f32[0], f32[1], CH)]
        res["range_bits"] = [hex(f32[0]), hex(f32[1])]
    else:
        x, part = inputs()
        xin, pin = os.path.join(B, "acc_x.f64"), os.path.join(B, "acc_part.u8")
        x.tofile(xin); part.tofile(pin)
        tasks = [("s1", s, min(s + CH, x.size), xin, pin) for s in range(0, x.size, CH)]
    acc, nredo, neref, n, zx = {}, 0, 0, 0, []
    with mp.get_context("spawn").Pool(workers, initializer=init) as pool:
        for st, nr, ne, m, zz in pool.imap_unordered(work, tasks):
            merge(acc, st); nredo += nr; neref += ne; n += m; zx += zz[:max(0, 20 - len(zx))]
    tot = {}
    for k, v in acc.items():
        if k[0] == "part":
            merge(tot, {"all": v})
    res.update({"n": n, "c_ne_numpy_ref": neref, "references_recomputed_at_higher_precision": nredo, "all": row(tot["all"]),
                "by_region": {BNAME[k[1]]: row(v) for k, v in sorted(acc.items()) if k[0] == "region"},
                "by_part": {PNAME[k[1]]: row(v) for k, v in sorted(acc.items()) if k[0] == "part"},
                "first_z_ne_RN24_inputs": [float(v).hex() for v in zx]})
    if not f32:
        fin = np.isfinite(x)
        tn = c_eval(-x[fin])
        res["odd_bitwise_failures"] = int((tn.view(np.uint64) != (-c_eval(x[fin])).view(np.uint64)).sum())
        t = c_eval(x)
        res["abs_t_gt_1"] = int((np.abs(t) > 1).sum())
        res["nan_in_ne_nan_out"] = int((np.isnan(t) != np.isnan(x)).sum())
        b0 = np.array([15.6866]).view(np.int64)[0]
        xs = (b0 + np.arange(2_000_000, dtype=np.int64)).view(np.float64)
        ts = c_eval(xs)
        dt = np.diff(ts)
        dn = dt < 0
        res["consecutive_doubles_from_15.6866"] = {"n": int(xs.size), "x_last": float(xs[-1]), "drops": int(dn.sum()),
                                                   "max_drop_ulp": float((-dt[dn] / np.spacing(ts[:-1][dn])).max()) if dn.any() else 0.0,
                                                   "z_drops (float32 store)": int((np.diff(ts.astype(np.float32)) < 0).sum())}
        res["passed"] = (neref == 0 and res["odd_bitwise_failures"] == 0 and res["abs_t_gt_1"] == 0 and res["nan_in_ne_nan_out"] == 0
                         and res["all"]["max_ulp"] < 16 and res["by_part"][PNAME[6]]["z_ne_RN24"] == 0)
        res["pass_rule"] = ("C = numpy reference bit for bit; odd; |t| <= 1; NaN <-> NaN; max error < 16 ulp (a sanity bound; the proven bound "
                            "is in proof/); 0 z != RN24 on the random float32 inputs (the statement for every float32 input is proof/'s). "
                            "z != RN24 on other inputs is reported, not required: it happens for doubles near atanh(1 - 2^-25), where "
                            "RN53(tanh x) is itself the float32 midpoint 1 - 2^-25 or within the function's error of it")
    else:
        res["passed"] = neref == 0 and res["all"]["z_ne_RN24"] == 0 and res["all"]["max_ulp"] < 16
        res["pass_rule"] = "C = numpy reference bit for bit; z = RN24(tanh x) for every input of the range; max error < 16 ulp"
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    PT.write_json(os.path.join(HERE, "out", "accuracy_f32.json" if f32 else "accuracy.json"), res)
    print(json.dumps({"passed": res["passed"], "n": n, "all": res["all"], "seconds": res["seconds"]}))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
