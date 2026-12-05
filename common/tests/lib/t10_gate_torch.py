"""PyTorch side of tests/t10_gate.js (DESIGN.md §8 T10, 1.1.0: the float32 rswiglu gate).

  python -B t10_gate_torch.py gate in.f64 out.f32
      in: a[n], c[n] (float64). out: four float32 arrays of n: a', c' and hid of the float32-storage-point mode's gate
      (nnx_tfm.model.rswiglu_f32_exact on u = [a | c]), then hid of the float32 training path on CPU (the rsilu library's
      "eager" backend on the float32 tensor f32(u): what TfmModel trains with on the CPU and under torch.compile).
  python -B t10_gate_torch.py reexport dir
      the 1.1.0 guard and the re-export path in Python: an rswiglu file with meta.producer "nnx-tfm 1.0.0" is refused (E_UNSUPPORTED),
      read_model(..., allow_old_rswiglu=True) reads it, write_model writes it again with meta.producer "nnx-tfm 1.1.0" (same
      modelId), and that file reads normally. Writes dir/old.json, dir/new.json (+ .bin); prints a JSON summary.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import portable as PT  # noqa: E402  (scrub: the same roots as tests/t10_gate.js, which starts this script with its environment)
sys.path.insert(0, os.path.join(ROOT, "..", "train", "python"))
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import io as IO  # noqa: E402
from nnx_tfm import model as M  # noqa: E402

torch.set_num_threads(2)


def gate(inp, out):
    raw = np.fromfile(inp, dtype="<f8")
    n = raw.size // 2
    a, c = torch.from_numpy(raw[:n].copy()), torch.from_numpy(raw[n:].copy())
    M.rsilu_module()
    u = torch.stack([a, c], dim=-1)                               # h = 1: the gate is elementwise
    with torch.no_grad():
        hid = M.rswiglu_f32_exact(u, 1)[..., 0]
        g = u.float()
        tr = M._RS.rswiglu(g, backend="eager")[..., 0]            # float32 training path (CPU)
    res = np.concatenate([g[:, 0].numpy(), g[:, 1].numpy(), hid.float().numpy(), tr.numpy()]).astype("<f4")
    res.tofile(out)
    print(json.dumps({"n": n, "torch": torch.__version__}))


def reexport(d):
    os.makedirs(d, exist_ok=True)
    g = json.load(open(os.path.join(ROOT, "spec", "golden", "golden.json"), encoding="utf-8"))
    cfg = next(c["model"] for c in g["cases"] if c["model"].get("ffn", {}).get("kind") == "rswiglu")
    cfg = json.loads(json.dumps(cfg))
    cfg["meta"] = {"producer": "nnx-tfm 1.0.0", "note": "made by tests/lib/t10_gate_torch.py"}
    old = os.path.join(d, "old.json")
    with open(old, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    r = {}
    try:
        IO.read_model(old)
        r["oldRefused"] = None
    except nt.NnxError as e:
        r["oldRefused"] = e.code
        r["oldPath"] = e.path
        r["oldMessage"] = PT.scrub(str(e))[:240]  # stored by the caller: scrubbed before the cut (a cut inside a path would hide it)
    c, t, info = IO.read_model(old, allow_old_rswiglu=True)
    new = os.path.join(d, "new.json")
    c2 = dict(c)
    del c2["weights"]
    i2 = IO.write_model(c2, t, new, overwrite=True)
    c3, t3, i3 = IO.read_model(new)
    r["newProducer"] = c3["meta"].get("producer")
    r["metaKept"] = c3["meta"].get("note") == cfg["meta"]["note"]
    r["sameModelId"] = i3["modelId"] == info["modelId"] == i2["modelId"]
    r["sameTensors"] = all(np.array_equal(t[k].view(np.uint32), t3[k].view(np.uint32)) for k in t)
    m = nt.load(new)
    r["torchLoads"] = type(m).__name__
    r["pass"] = (r["oldRefused"] == "E_UNSUPPORTED" and r["newProducer"] == "nnx-tfm " + nt.__version__ and r["metaKept"] and r["sameModelId"]
                 and r["sameTensors"])
    print(json.dumps(r))


if __name__ == "__main__":
    if sys.argv[1] == "gate":
        gate(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "reexport":
        reexport(sys.argv[2])
    else:
        sys.exit("usage: t10_gate_torch.py gate in.f64 out.f32 | reexport dir")
