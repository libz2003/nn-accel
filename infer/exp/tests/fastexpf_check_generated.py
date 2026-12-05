"""fastexpf_constants.json and the generated blocks of c/fastexpf.h and js/fastexpf.js are what
tools/fastexpf_constants.py produces now (constants checked against mpmath, the minimax fit rerun, the self-test results
recomputed with the exact model). Writes tests/out/fastexpf_generated.json.
Exit status: 0 only if passed, 1 otherwise."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
ROOT = os.path.dirname(HERE)
r = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "tools", "fastexpf_constants.py"), "--check"], capture_output=True, text=True)
d = json.loads(r.stdout.strip().splitlines()[-1])
d["passed"] = bool(d["in_sync"] and d["checks_passed"] and d["refit_equal"] is True and r.returncode == 0)
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "fastexpf_generated.json"), d)
print(json.dumps(d))
sys.exit(0 if d["passed"] else 1)
