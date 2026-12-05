"""T4f (DESIGN.md §8): the SwiGLU A/B nets (SG-bid, SG-play; src/ai.js cannot run them), converted to nnx-tfm, on real positions:
  JS (tests/lib/run-js.js) vs this library's PyTorch (float64 + float32 storage points)     gate 1e-6 * (1 + |y|)
  JS vs the original training code in float64 (runs/v5-tfm-full/swiglu/lib, read-only)       gate 1e-4 * (1 + |y|)
Needs the Wizard project: without WIZARD_ROOT the whole test is skipped (skip record, exit 77; common/tests/lib/portable.py).
Usage: python -B tests/t4f_swiglu.py -> tests/out/t4f_swiglu.json"""
import copy
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "..", "train", "python"))
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import wizard as W  # noqa: E402

torch.set_grad_enabled(False)
torch.set_num_threads(2)
TMP = os.path.join(ROOT, "tmp", "t4f")
NETS = {"bid": "runs/v5-tfm-full/swiglu/nets/tfm-bid4-SG-bid.json", "play": "runs/v5-tfm-full/swiglu/nets/tfm-optB-SG-play.json"}


def err(y, r):
    return float(np.max(np.abs(y - r) / (1 + np.abs(r)))) if y.shape == r.shape else float("inf")


def main():
    if PT.wizard_root() is None:
        PT.skip_test("t4f_swiglu", PT.REASONS["wizard"], ["$WIZARD_ROOT/src/ai.js", "$WIZARD_ROOT/src/engine.js", "$WIZARD_ROOT/" + NETS["bid"],
                                                          "$WIZARD_ROOT/" + NETS["play"], "$WIZARD_ROOT/runs/v5-tfm-full/swiglu/lib"])
    src = [PT.need(NETS[k]) for k in ("bid", "play")]
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    rep = W.convert_files(src, TMP, at="none", names=["sgbid", "sgplay"])
    assert all(r["ok"] for r in rep), rep
    subprocess.run(["node", os.path.join(HERE, "lib", "sg-inputs.js"), TMP], check=True)
    ks = json.load(open(os.path.join(TMP, "sg-inputs.json")))
    job = {"items": [{"model": os.path.join(TMP, f"sg{k}.json"), "in": os.path.join(TMP, f"sg{k}.in.f32"), "out": os.path.join(TMP, f"sg{k}.js.f32"),
                      "contexts": len(ks[k]["k"]), "k": ks[k]["k"]} for k in ("bid", "play")]}
    json.dump(job, open(os.path.join(TMP, "job.json"), "w"))
    subprocess.run(["node", os.path.join(HERE, "lib", "run-js.js"), os.path.join(TMP, "job.json")], check=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    # sg_orig.py takes the root as an argument (it does not import portable.py: sg_boot.check() counts the imported modules)
    orig = subprocess.run([sys.executable, "-B", os.path.join(HERE, "lib", "sg_orig.py"), PT.wizard_root(), TMP], env=env, capture_output=True, text=True)
    res = {"converted": [{k: r[k] for k in ("file", "params", "modelId")} for r in rep]}
    for k in ("bid", "play"):
        m = nt.load(os.path.join(TMP, f"sg{k}.json"))
        m64 = copy.deepcopy(m).double()
        m64.emulate_f32 = True
        X = np.fromfile(os.path.join(TMP, f"sg{k}.in.f32"), dtype="<f4")
        ys, p = [], 0
        for kk in ks[k]["k"]:
            xc = X[p:p + m.ctx_dim][None]
            p += m.ctx_dim
            xk = X[p:p + kk * m.cand_dim].reshape(1, kk, m.cand_dim)
            p += kk * m.cand_dim
            ys.append(m64(torch.from_numpy(xc).double(), torch.from_numpy(xk).double()).cand.numpy().reshape(-1))
        ours = np.concatenate(ys)
        js = np.fromfile(os.path.join(TMP, f"sg{k}.js.f32"), dtype="<f4").astype(np.float64)
        r = {"rows": int(sum(ks[k]["k"])), "outputs": int(js.size), "jsVsTorchEmu": err(js, ours),
             "jsVsTorchEmuBitIdentical": bool(np.array_equal(js.astype(np.float32), ours.astype(np.float32)))}
        f64 = os.path.join(TMP, f"sg{k}.orig.f64")
        if orig.returncode == 0 and os.path.exists(f64):
            o = np.fromfile(f64, dtype="<f8")
            r["jsVsOriginalF64"] = err(js, o)
            r["torchEmuVsOriginalF64"] = err(ours, o)
        res[k] = r
    # the original's comparison is required: a failed sg_orig.py run, or a missing .orig.f64 file, fails the test; its error text is scrubbed before the cut
    res["original"] = json.load(open(os.path.join(TMP, "sg_orig.json"))) if orig.returncode == 0 else {"error": PT.scrub(orig.stderr)[-800:]}
    res["pass"] = all(res[k]["jsVsTorchEmu"] <= 1e-6 and "jsVsOriginalF64" in res[k] and res[k]["jsVsOriginalF64"] <= 1e-4 for k in ("bid", "play")) and orig.returncode == 0
    PT.write_json(os.path.join(HERE, "out", "t4f_swiglu.json"), res)
    print(json.dumps(res))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
