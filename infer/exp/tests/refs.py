"""Reference results for an input file: RN(e^x) with mpmath at 300 bits (tools/refexp.py, exact rounding including
subnormals), and independently with MPFR through gmpy2 (precision 53, emin -1073, emax 1024, subnormalize: binary64).
usage: refs.py inputs.bin  -> inputs.bin.ref (mpmath bits), inputs.bin.mpfr (MPFR bits), inputs.bin.refinfo.json
Cached: skipped when the outputs exist and inputs.bin.refinfo.json has the same sha256 of the inputs.
Workers: REF_WORKERS (default 8), run under nice."""
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))


def work(args):
    path, lo, hi = args
    import struct
    import gmpy2
    from refexp import exp_rn_bits
    x = np.fromfile(path, dtype="<f8", count=hi - lo, offset=8 * lo)
    ctx = gmpy2.context(precision=53, emin=-1073, emax=1024, subnormalize=True, round=gmpy2.RoundToNearest)
    gmpy2.set_context(ctx)
    a = np.empty(hi - lo, dtype=np.uint64)
    b = np.empty(hi - lo, dtype=np.uint64)
    for i, v in enumerate(x.tolist()):
        a[i] = exp_rn_bits(v, 300)
        if v != v:
            b[i] = 0x7FF8000000000000
        else:
            y = float(gmpy2.exp(gmpy2.mpfr(v)))
            b[i] = int.from_bytes(struct.pack("<d", y), "little")
    return lo, a, b


def main():
    path = os.path.abspath(sys.argv[1])
    info_p = path + ".refinfo.json"
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if os.path.exists(info_p) and os.path.exists(path + ".ref") and os.path.exists(path + ".mpfr"):
        if json.load(open(info_p)).get("sha256") == sha:
            print("refs: cached", os.path.basename(path))
            return
    n = os.path.getsize(path) // 8
    W = int(os.environ.get("REF_WORKERS", "8"))
    chunk = 100_000
    jobs = [(path, lo, min(n, lo + chunk)) for lo in range(0, n, chunk)]
    ref = np.empty(n, dtype=np.uint64)
    mp = np.empty(n, dtype=np.uint64)
    t0 = time.time()
    with get_context("spawn").Pool(W, initializer=os.nice, initargs=(10,)) as pool:
        for lo, a, b in pool.imap_unordered(work, jobs):
            ref[lo:lo + len(a)] = a
            mp[lo:lo + len(b)] = b
    ref.astype("<u8").tofile(path + ".ref")
    mp.astype("<u8").tofile(path + ".mpfr")
    info = {"sha256": sha, "n": n, "seconds": round(time.time() - t0, 1), "workers": W,
            "mpmath_vs_mpfr_differences": int(np.count_nonzero(ref != mp)),
            "method": "mpmath mpf_exp at 300 bits, exact binary64 rounding (tools/refexp.py); MPFR via gmpy2 for comparison"}
    json.dump(info, open(info_p, "w"), indent=1)
    print("refs:", json.dumps(info))


if __name__ == "__main__":
    main()
