"""T22 (audit of 2026-12-03, finding 5): io.write_model with overwrite=False checks every target before it writes anything, so a
refused call leaves the folder as it was (before, it wrote the new .bin and then refused the existing .json). CPU only, no torch,
about a second. A small MLP (3-4-2) is written once as the "old" model; then a write of other weights to the same name with
overwrite=False must raise FileExistsError and leave the folder byte for byte unchanged (the same names, bytes and mtimes; no
.tmp file):
  emb_to_ext   old: embedded demo.json; new: external weights (demo.json + demo.bin)   (the audit's case: failed before the fix)
  ext_to_emb   old: demo.json + demo.bin; new: embedded
  ext_to_ext   old: demo.json + demo.bin; new: external
  bin_only     only a demo.bin (no demo.json); new: external
Controls: an embedded write next to a demo.bin alone is not refused (the .bin is not a target) and leaves that .bin as it was;
overwrite=True over each old state writes and reads back the new weights.
Usage: python -B tests/t22_write_model.py  -> ../common/tests/out/t22_write_model.json (tmp/t22 is removed when the test passes)
"""

import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "python"))
from nnx_tfm import io as IO  # noqa: E402

TMP = os.path.join(ROOT, "tmp", "t22")
OUT = os.path.join(HERE, "..", "..", "common", "tests", "out", "t22_write_model.json")
CFG = {"format": "nnx-tfm", "version": 1, "kind": "mlp", "name": "demo", "act": "relu", "inputs": {"x": 3}, "hidden": [4],
       "outputs": {"n": 2}}


def tensors(v):
    return {"mlp.0.weight": np.full((4, 3), v, np.float32), "mlp.0.bias": np.full(4, v, np.float32),
            "mlp.1.weight": np.full((2, 4), v, np.float32), "mlp.1.bias": np.full(2, v, np.float32)}


def state(d):
    """name -> (bytes, mtime_ns) of every file in d."""
    out = {}
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        with open(p, "rb") as fh:
            out[f] = (fh.read(), os.stat(p).st_mtime_ns)
    return out


def weights_of(jp):
    _, t, _ = IO.read_model(jp)
    return sorted(set(t["mlp.0.weight"].reshape(-1).tolist()))


def old_state(d, kind):
    jp = os.path.join(d, "demo.json")
    if kind == "embedded":
        IO.write_model(CFG, tensors(1.0), jp, embed=True)
    else:
        IO.write_model(CFG, tensors(1.0), jp)
        if kind == "bin_only":
            os.replace(jp, os.path.join(d, "other.json"))   # keep only demo.bin under the target name
    return jp


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    res = {"refused": {}, "controls": {}}
    for case, (old, embed) in {"emb_to_ext": ("embedded", False), "ext_to_emb": ("external", True), "ext_to_ext": ("external", False),
                               "bin_only": ("bin_only", False)}.items():
        d = os.path.join(TMP, case)
        os.makedirs(d)
        jp = old_state(d, old)
        before = state(d)
        try:
            IO.write_model(CFG, tensors(2.0), jp, embed=embed)
            err = None
        except FileExistsError as e:
            err = str(e)
        after = state(d)
        r = {"raised": err is not None, "unchanged": after == before, "files": sorted(after)}
        if after != before:
            r["changed"] = sorted(f for f in set(before) | set(after) if before.get(f) != after.get(f))
        r["ok"] = r["raised"] and r["unchanged"]
        res["refused"][case] = r
        # control: overwrite=True writes the new weights (the refusal above is about overwrite only)
        if old != "bin_only":
            IO.write_model(CFG, tensors(2.0), jp, embed=embed, overwrite=True)
            res["controls"][case + "_overwrite"] = {"ok": weights_of(jp) == [2.0]}
    # control: an embedded write next to a demo.bin alone is not refused, and that .bin stays as it was
    d = os.path.join(TMP, "emb_next_to_bin")
    os.makedirs(d)
    jp = old_state(d, "bin_only")
    b0 = state(d)["demo.bin"]
    IO.write_model(CFG, tensors(2.0), jp, embed=True)
    res["controls"]["emb_next_to_bin"] = {"ok": weights_of(jp) == [2.0] and state(d)["demo.bin"] == b0}
    res["pass"] = all(r["ok"] for r in res["refused"].values()) and all(r["ok"] for r in res["controls"].values())
    PT.write_json(OUT, res)   # scrubbed: an error text could name a path
    print(json.dumps(res))
    if res["pass"]:
        shutil.rmtree(TMP, ignore_errors=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
