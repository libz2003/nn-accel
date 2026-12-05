"""constants.json, the generated block of c/crexp.h and of js/crexp.js are what tools/gen_constants.py produces now (it
recomputes the table, the Remez polynomial, every error bound and the self-test values from mpmath). Writes
tests/out/generated.json.
Exit status: 0 only if passed, 1 otherwise."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
ROOT = os.path.dirname(HERE)
r = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "tools", "gen_constants.py"), "--check"], capture_output=True, text=True)
last = r.stdout.strip().splitlines()[-1]
d = json.loads(last)
C = json.load(open(os.path.join(ROOT, "constants.json")))
d["E_ABS"] = C["E_ABS"]
d["fast_bound_log2"] = {k: v["log2_total"] for k, v in C["fast_bound"].items()}
d["poly_error_log2"] = C["poly"]["log2_eps_poly"]
d["E_covers_bounds"] = all(v["total_abs"] + v["test_slack"] <= C["E_ABS"] for v in C["fast_bound"].values())
d["passed"] = bool(d["in_sync"] and d["E_covers_bounds"] and r.returncode == 0)
PT.write_json(os.path.join(HERE, "out", "generated.json"), d)
print(json.dumps(d))
sys.exit(0 if d["passed"] else 1)
