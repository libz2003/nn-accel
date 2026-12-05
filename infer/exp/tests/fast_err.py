"""Error of the fast path alone: for records (x, s, yl, kd) from fast_err.c, v = e^x / 2^q (q = floor(kd/128), mpmath
200 bits) and err = s + yl - v. Reports the largest |err| (absolute: the quantity the proof bounds, v in [0.997, 2)),
the largest |err| in ulps of e^x and relative to e^x, against the proven bound (constants.json), and how many results
RN(s + yl) would be wrong without the rounding test.
usage: fast_err.py name1=records1.bin [name2=records2.bin ...]   -> tests/out/fast_error.json
Exit status: 0 only if passed, 1 otherwise."""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))


def work(args):
    import math
    import mpmath as mp
    from refexp import exp_rn_bits
    import struct
    path, lo, hi = args
    r = np.fromfile(path, dtype="<f8", count=4 * (hi - lo), offset=32 * lo).reshape(-1, 4)
    mp.mp.prec = 200
    mabs = mp.mpf(0); mulp = mp.mpf(0); mrel = mp.mpf(0); wrong = 0; arg = None
    for x, s, yl, kd in r.tolist():
        q = math.floor(kd / 128)
        v = mp.ldexp(mp.exp(mp.mpf(x)), -q)
        err = abs(mp.mpf(s) + mp.mpf(yl) - v)
        e2 = int(mp.floor(mp.log(v, 2)))
        ulp = mp.ldexp(1, e2 - 52)
        if err > mabs:
            mabs = err; arg = x
        mulp = max(mulp, err / ulp)
        mrel = max(mrel, err / v)
        y = math.ldexp(s + yl, q) if -1022 <= q <= 1023 else None
        if y is not None and int.from_bytes(struct.pack("<d", y), "little") != exp_rn_bits(x):
            wrong += 1
    return float(mabs), float(mulp), float(mrel), wrong, len(r), arg


def main():
    C = json.load(open(os.path.join(ROOT, "constants.json")))
    out = {"note": "v = e^x / 2^q in [0.997, 2); err = s + yl - v; bound = proven |err| bound (tools/gen_constants.py)", "E": C["E_ABS"]}
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        n = os.path.getsize(path) // 32
        jobs = [(path, lo, min(n, lo + 50_000)) for lo in range(0, n, 50_000)]
        res = []
        with get_context("spawn").Pool(int(os.environ.get("REF_WORKERS", "8")), initializer=os.nice, initargs=(10,)) as pool:
            res = list(pool.imap_unordered(work, jobs))
        mabs = max(r[0] for r in res)
        variant = "fma" if "fma" in name and "nofma" not in name else "nofma"
        bound = C["fast_bound"][variant]["total_abs"]
        out[name] = {
            "records": sum(r[4] for r in res), "max_abs_err": mabs, "log2_max_abs_err": float(np.log2(mabs)),
            "argmax_x": next(r[5] for r in res if r[0] == mabs),
            "max_err_ulps": max(r[1] for r in res), "max_rel_err": max(r[2] for r in res),
            "proven_bound_abs": bound, "log2_proven_bound": float(np.log2(bound)), "within_bound": bool(mabs <= bound),
            "rn_of_s_plus_yl_wrong_without_test": sum(r[3] for r in res),
        }
        print(name, json.dumps(out[name]))
    out["passed"] = all(v["within_bound"] for k, v in out.items() if isinstance(v, dict))
    PT.write_json(os.path.join(HERE, "out", "fast_error.json"), out)
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
