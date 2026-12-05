"""Hard-to-round inputs: CORE-MATH's list for binary64 exp (tests/data/core-math/exp.wc.xz, MIT licence, see
tests/data/core-math/SOURCE.md). Parses it into tests/build/hard.bin (one category per section of the file), computes
references (refs.py: mpmath 300 bits + MPFR), measures for every input how close e^x is to a binary64 rounding midpoint
(mpmath, tools/refexp.midpoint_distance), runs the given C check binaries and the JS check on it, and writes
tests/out/hard_cases.json.
usage: hard_cases.py C_CHECK_BINARY [C_CHECK_BINARY ...]
Exit status: 0 only if passed, 1 otherwise."""
import json
import lzma
import math
import os
import re
import subprocess
import sys
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
ROOT = os.path.dirname(HERE)
B = os.path.join(HERE, "build")
O = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(ROOT, "tools"))
SPECIAL = {"+snan": 0x7FF4000000000000, "-snan": 0xFFF4000000000000, "+nan": 0x7FF8000000000000, "-nan": 0xFFF8000000000000}


def parse():
    """sections of the file: a run of comment lines starts a section, named after its first line"""
    lines = lzma.open(os.path.join(HERE, "data", "core-math", "exp.wc.xz"), "rt").read().splitlines()
    k = next(i for i, l in enumerate(lines) if l.strip() == "# SOFTWARE.")  # end of the licence header
    sections, cur, name, named = [], [], "start", False
    for line in lines[k + 1:]:
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if cur:
                sections.append((name, cur))
                cur = []
            if not named:
                name = re.sub(r"[^a-z0-9]+", "_", line[1:].strip().lower())[:48].strip("_")
                named = True
            continue
        named = False
        if line in SPECIAL:
            v = np.array([SPECIAL[line]], dtype=np.uint64).view(np.float64)[0]
        elif "0x" in line:
            v = float.fromhex(line)
        else:
            v = float(line)
        cur.append(float(v))
    if cur:
        sections.append((name, cur))
    merged = {}
    for nm, vals in sections:
        merged.setdefault(nm, []).extend(vals)
    return list(merged.items())


def dist_work(args):
    from refexp import midpoint_distance
    path, lo, hi = args
    x = np.fromfile(path, dtype="<f8", count=hi - lo, offset=8 * lo)
    out = np.full(hi - lo, np.nan)
    for i, v in enumerate(x.tolist()):
        if v != v or v in (math.inf, -math.inf) or v == 0 or v > 709.79 or v < -745.14:
            continue
        _, d = midpoint_distance(v, 400)
        out[i] = float(-np.log2(float(d))) if d > 0 else np.inf
    return lo, out


def main():
    os.makedirs(B, exist_ok=True)
    os.makedirs(O, exist_ok=True)
    secs = parse()
    xs = np.concatenate([np.array(v, dtype=np.float64) for _, v in secs])
    path = os.path.join(B, "hard.bin")
    xs.astype("<f8").tofile(path)
    with open(os.path.join(B, "hard_cats.txt"), "w") as f:
        s = 0
        for nm, v in secs:
            f.write(f"{nm} {s} {len(v)}\n")
            s += len(v)
    subprocess.run([sys.executable, "-B", os.path.join(HERE, "refs.py"), path], check=True)
    refinfo = json.load(open(path + ".refinfo.json"))
    n = len(xs)
    jobs = [(path, lo, min(n, lo + 50_000)) for lo in range(0, n, 50_000)]
    dist = np.empty(n)
    with get_context("spawn").Pool(int(os.environ.get("REF_WORKERS", "8")), initializer=os.nice, initargs=(10,)) as pool:
        for lo, a in pool.imap_unordered(dist_work, jobs):
            dist[lo:lo + len(a)] = a
    # -log2(d), d = |e^x - midpoint| / ulp; identical bits after the round bit = -log2(d) - 1
    fin = np.isfinite(dist)
    k = int(np.argmax(np.where(fin, dist, -1)))
    ident = dist - 1
    hist = {f">={b}": int(np.count_nonzero(fin & (ident >= b))) for b in (20, 30, 40, 45, 50, 55, 60, 62, 64)}
    res = {
        "source": "CORE-MATH src/binary64/exp/exp.wc (see tests/data/core-math/SOURCE.md)",
        "n_inputs": n, "n_unique": int(len(np.unique(xs.view(np.uint64)))), "sections": {nm: len(v) for nm, v in secs},
        "refs": refinfo,
        "midpoint_distance": {
            "note": "d = |e^x - nearest binary64 rounding midpoint| / ulp(e^x) (mpmath, 400 bits); identical bits after the round bit = -log2(d) - 1",
            "hardest_x": float(xs[k]), "hardest_x_hex": float(xs[k]).hex(), "hardest_minus_log2_d": float(dist[k]),
            "hardest_identical_bits_after_round_bit": float(ident[k]),
            "required_relative_accuracy_log2": -float(dist[k]) - 53,
            "inputs_with_identical_bits": hist,
        },
        "checks": {},
    }
    ok = refinfo["mpmath_vs_mpfr_differences"] == 0
    for b in sys.argv[1:]:
        r = subprocess.run(["nice", "-n", "10", b, path, path + ".ref", os.path.join(B, "hard_cats.txt"), "1"], capture_output=True, text=True, check=True)
        d = json.loads(r.stdout)
        res["checks"][os.path.basename(b)] = d
        ok = ok and d["passed"]
    r = subprocess.run(["nice", "-n", "10", "node", os.path.join(HERE, "js_check.js"), path, path + ".ref", os.path.join(B, "hard_cats.txt"), "1"],
                       capture_output=True, text=True, check=True)
    d = json.loads(r.stdout)
    res["checks"]["js"] = d
    ok = ok and d["passed"]
    res["passed"] = bool(ok)
    PT.write_json(os.path.join(O, "hard_cases.json"), res)
    md = res["midpoint_distance"]
    print(f"hard_cases: {n} inputs, hardest x = {md['hardest_x_hex']} with {md['hardest_identical_bits_after_round_bit']:.1f} identical bits "
          f"after the round bit; passed = {res['passed']}")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
