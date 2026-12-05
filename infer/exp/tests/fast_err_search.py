"""Directed search for the fast path's largest error (review 2026-11-03, F1): runs tests/fast_err_search.c (built by
run_all.sh as tests/build/fast_err_search_{fma,nofma}) in parallel workers, merges the records each worker kept (its
largest |err|), recomputes their error with mpmath (200 bits: v = e^x / 2^q exactly, err = s + yl - v) and writes
tests/out/fast_error_search.json. Passes when no error exceeds the proven bound (constants.json) and the C reference
agrees with mpmath to 1e-4 E on every kept record.

Runs (fixed seeds, so the numbers are reproducible):
  narrow: j in [120, 127], |r| in [0.999, 1] RMAX   8 workers x 2^SEARCH_LOG2 samples per variant (fma, no fma)
  wide:   j in [96, 127],  |r| in [0.995, 1] RMAX   2 workers x 2^(SEARCH_LOG2 - 2) per variant (for comparison)
  all:    every j, r uniform                         2 workers x 2^(SEARCH_LOG2 - 2) per variant (for comparison)
Also re-measures PINNED inputs (the largest errors found so far, including the stage-3 review's) through
tests/build/fast_err_{fma,nofma} (fast_err.c) + mpmath, so they are checked on every run whatever the search finds.
Environment: SEARCH_LOG2 (default 30: 1.7e10 narrow samples in all), SEARCH_WORKERS (default 8), all under nice -n 10.
Exit status: 0 only if passed, 1 otherwise."""
import json
import math
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import mpmath as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
ROOT = os.path.dirname(HERE)
B = os.path.join(HERE, "build")
O = os.path.join(HERE, "out")
LG = int(os.environ.get("SEARCH_LOG2", "30"))
WORKERS = int(os.environ.get("SEARCH_WORKERS", "8"))
PINNED = {  # input (hex) -> where it came from
    "-0x1.6ca4e73dbbecdp+7": "stage-3 review, fma: 0.9212 E (review/out_errc.jsonl)",
    "0x1.5bf3a6a973df2p+8": "stage-3 review, no fma: 0.8998 E (review/out_errc.jsonl)",
    "-0x1.4ecc579279cadp+8": "this search (SEARCH_LOG2=30), fma narrow: 0.9184 E",
    "0x1.f25d5cfb2699ap+8": "this search (SEARCH_LOG2=30), no fma narrow: 0.9032 E",
}
RUNS = [  # (name, mode, j0, w, log2 samples, seeds)
    ("narrow", "edge", 120, 0.001, LG, list(range(1, 9))),
    ("wide", "edge", 96, 0.005, LG - 2, [101, 102]),
    ("all", "all", 0, 1.0, LG - 2, [201, 202]),
]


def run_worker(args):
    variant, name, mode, j0, w, lg, seed = args
    out = os.path.join(B, f"fes_{variant}_{name}_{seed}.bin")
    cmd = ["nice", "-n", "10", os.path.join(B, f"fast_err_search_{variant}"), str(seed), str(lg), mode, out, "2048", str(j0), str(w)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return variant, name, json.loads(r.stdout), out


def mp_err(x, s, yl, kd):
    q = math.floor(kd / 128)
    v = mp.ldexp(mp.exp(mp.mpf(x)), -q)
    return mp.mpf(s) + mp.mpf(yl) - v


def main():
    C = json.load(open(os.path.join(ROOT, "constants.json")))
    E = C["E_ABS"]
    mp.mp.prec = 200
    jobs = [(v, name, mode, j0, w, lg, seed) for v in ("fma", "nofma") for (name, mode, j0, w, lg, seeds) in RUNS for seed in seeds]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        res = list(ex.map(run_worker, jobs))
    out = {"note": "err = s + yl - e^x/2^q of the fast path (absolute, the quantity the proof bounds); E = rounding-test bound; "
                   "max over the records each worker kept (its 2048 largest |err| by the C double-double reference), recomputed with mpmath",
           "E": E, "search_log2": LG, "runs": {}, "variants": {}}
    passed = True
    for v in ("fma", "nofma"):
        bound = C["fast_bound"][v]["total_abs"]
        V = {"proven_bound_abs": bound, "log2_proven_bound": math.log2(bound), "proven_bound_over_E": bound / E, "runs": {}}
        for (name, mode, j0, w, lg, seeds) in RUNS:
            rows = [r for r in res if r[0] == v and r[1] == name]
            recs = np.concatenate([np.fromfile(r[3], dtype="<f8").reshape(-1, 5) for r in rows])
            worst = None
            agree = 0.0
            for x, s, yl, kd, ec in recs.tolist():
                e = mp_err(x, s, yl, kd)
                eE = float(e / E)
                agree = max(agree, abs(eE - ec))
                if worst is None or abs(eE) > abs(worst[1]):
                    worst = (x, eE)
            for r in rows:
                os.remove(r[3])
            samples = sum(r[2]["samples"] for r in rows)
            fast = sum(r[2]["fast"] for r in rows)
            mx = abs(worst[1])
            R = {"mode": mode, "j_range": [j0, 127] if mode == "edge" else [0, 127], "r_over_RMAX": [1 - w, 1] if mode == "edge" else [-1, 1],
                 "workers": len(rows), "seeds": seeds, "samples": samples, "fast_path_samples": fast, "kept_records_checked": int(len(recs)),
                 "max_abs_err_over_E": mx, "max_abs_err": mx * E, "log2_max_abs_err": math.log2(mx * E), "argmax_x": float.hex(worst[0]),
                 "err_sign_at_max": "+" if worst[1] > 0 else "-",
                 "count_ge_0.85E": sum(r[2]["count_ge_0.85E"] for r in rows), "count_ge_0.90E": sum(r[2]["count_ge_0.90E"] for r in rows),
                 "max_abs_c_minus_mpmath_over_E": agree, "within_bound": mx * E <= bound}
            R["margin_bound_over_max"] = bound / R["max_abs_err"] - 1
            passed &= R["within_bound"] and agree <= 1e-4
            V["runs"][name] = R
            print(v, name, json.dumps({k: R[k] for k in ("samples", "max_abs_err_over_E", "log2_max_abs_err", "argmax_x", "max_abs_c_minus_mpmath_over_E")}), flush=True)
        best = max(V["runs"], key=lambda k: V["runs"][k]["max_abs_err_over_E"])
        V["max_found_over_E"] = V["runs"][best]["max_abs_err_over_E"]
        V["max_found_from"] = f"search {best}: {V['runs'][best]['argmax_x']}"
        V["slack_E_minus_bound_minus_test"] = (E - bound - C["fast_bound"][v]["test_slack"]) / E
        out["variants"][v] = V
    # pinned inputs: both variants, through fast_err.c (records x, s, yl, kd)
    pin = np.array([float.fromhex(h) for h in PINNED], dtype="<f8")
    pin_in = os.path.join(B, "fes_pinned_in.bin")
    pin.tofile(pin_in)
    out["pinned"] = {}
    for v in ("fma", "nofma"):
        pout = os.path.join(B, f"fes_pinned_{v}.bin")
        subprocess.run([os.path.join(B, f"fast_err_{v}"), pin_in, "1", pout], check=True, capture_output=True)
        for x, s, yl, kd in np.fromfile(pout, dtype="<f8").reshape(-1, 4).tolist():
            eE = float(mp_err(x, s, yl, kd) / E)
            h = float.hex(x)
            out["pinned"].setdefault(h, {"source": PINNED.get(h, "")})[v] = eE
            if abs(eE) * E > C["fast_bound"][v]["total_abs"]:
                passed = False
            if abs(eE) > out["variants"][v]["max_found_over_E"]:
                out["variants"][v]["max_found_over_E"] = abs(eE)
                out["variants"][v]["max_found_from"] = "pinned " + h
        os.remove(pout)
    os.remove(pin_in)
    for v, V in out["variants"].items():
        V["log2_max_found"] = math.log2(V["max_found_over_E"] * E)
        V["bound_above_max_found"] = V["proven_bound_abs"] / (V["max_found_over_E"] * E) - 1
    out["total_samples"] = sum(r["samples"] for V in out["variants"].values() for r in V["runs"].values())
    out["passed"] = bool(passed)
    PT.write_json(os.path.join(O, "fast_error_search.json"), out)
    print(json.dumps({"total_samples": out["total_samples"], "passed": out["passed"],
                      "max_found_over_E": {v: out["variants"][v]["max_found_over_E"] for v in out["variants"]}}))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
