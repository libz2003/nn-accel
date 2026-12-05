"""C fastexpf against the exact Python model (tools/fastexpf_model.py: the same operation sequence in exact rational
arithmetic, every float32 rounding done with integers; shares no code with C or JS). Inputs, all taken from the dump of
fastexpf_check (in.bin / out.bin: inputs and C scalar results):
  - the selftest vectors and specials (the first entries of the dump),
  - every tie of n = rint(t) in [-110, 89] (fastexpf_constants.json "ties_all", 299 inputs),
  - +-64 bit patterns around each edge centre of the dump (ctr[] in fastexpf_check.c, read from the source),
  - every STRIDE-th entry of the rest of the dump.
Every explicitly listed input must be found in the dump.
usage: fastexpf_pyref.py in.bin out.bin [stride]   -> tests/out/fastexpf_pyref.json
Exit status: 0 only if passed, 1 otherwise."""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (results are written scrubbed: common/tests/lib/portable.py)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from fastexpf_model import model_bits  # noqa: E402

CJ = json.load(open(os.path.join(HERE, "..", "fastexpf_constants.json")))
K = {k: float.fromhex(v["hex"]) for k, v in CJ["constants"].items()}
inp, outp = sys.argv[1], sys.argv[2]
stride = int(sys.argv[3]) if len(sys.argv) > 3 else 700
X = np.fromfile(inp, dtype="<u4")
Y = np.fromfile(outp, dtype="<u4")
assert len(X) == len(Y)
n = len(X)

# the dump starts with the selftest vectors and the 18 specials of dump() in fastexpf_check.c
src = open(os.path.join(HERE, "fastexpf_check.c")).read()
n_head = len(CJ["selftest"]) + len(re.search(r"static const uint32_t sp\[\] = \{([^}]*)\}", src).group(1).split(","))
centres = [int(v.strip().rstrip("u"), 16) for v in re.search(r"static const uint32_t ctr\[\] = \{([^}]*)\}", src).group(1).split(",")]
assert len(centres) >= 10
ties = [int(v, 16) for v in CJ["ties_all"]]
win = sorted({(c + d) & 0xFFFFFFFF for c in centres for d in range(-64, 65)})
want = np.array(sorted(set(ties) | set(win)), dtype=np.uint32)
pos = np.nonzero(np.isin(X, want))[0]
found = set(int(v) for v in np.unique(X[pos]))
missing = [int(v) for v in want if int(v) not in found]
# one position per explicit input (the first), the head, and the strided rest
first = {}
for i in pos.tolist():
    first.setdefault(int(X[i]), i)
idx = sorted(set(range(min(n_head, n))) | set(first.values()) | set(range(n_head, n, stride)))
bad = []
for i in idx:
    if model_bits(int(X[i]), K) != int(Y[i]):
        bad.append(f"0x{int(X[i]):08x}")
res = {"checked": len(idx), "head": n_head, "ties": len(ties), "edge_centres": len(centres), "edge_window": 64,
       "explicit_missing_from_dump": len(missing), "stride": stride, "mismatches": len(bad), "examples": bad[:5],
       "passed": len(bad) == 0 and not missing and len(ties) == 299 and len(idx) > 20000}
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "fastexpf_pyref.json"), res)
print(json.dumps(res))
sys.exit(0 if res["passed"] else 1)
