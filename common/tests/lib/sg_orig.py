"""The original SwiGLU A/B training code (runs/v5-tfm-full/swiglu/lib, imported read-only through its sg_boot) in float64.
Usage: python -B sg_orig.py WIZARD_ROOT OUTDIR. Reads OUTDIR/sgbid.orig.f32 (rows of 153) and sgplay.orig.f32 (rows of 470),
writes OUTDIR/sgbid.orig.f64 (rows of 21) and sgplay.orig.f64 (rows of 126), and OUTDIR/sg_orig.json (status)."""
import json
import os
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into runs/
root, out = sys.argv[1], sys.argv[2]
lib = os.path.join(root, "runs", "v5-tfm-full", "swiglu", "lib")
sys.path.insert(0, lib)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import sg_boot  # noqa: E402

sg_boot.boot()
import bid3_model  # noqa: E402
import optC_model  # noqa: E402

torch.set_grad_enabled(False)
status = {}
net, _ = bid3_model.load_json_bid3(os.path.join(root, "runs/v5-tfm-full/swiglu/nets/tfm-bid4-SG-bid.json"))
X = np.fromfile(os.path.join(out, "sgbid.orig.f32"), dtype="<f4").reshape(-1, 153)
net = net.double().eval()  # .double() converts the float buffers (masks) too
Y = net(torch.from_numpy(X).double()).numpy()
Y.astype("<f8").tofile(os.path.join(out, "sgbid.orig.f64"))
status["bid"] = {"rows": int(X.shape[0]), "nout": int(Y.shape[1])}
net2, kind = optC_model.load_any_C(os.path.join(root, "runs/v5-tfm-full/swiglu/nets/tfm-optB-SG-play.json"))
net2 = net2.double().eval()
X2 = np.fromfile(os.path.join(out, "sgplay.orig.f32"), dtype="<f4").reshape(-1, 470)
Y2 = net2(torch.from_numpy(X2).double()).numpy()
Y2.astype("<f8").tofile(os.path.join(out, "sgplay.orig.f64"))
status["play"] = {"rows": int(X2.shape[0]), "nout": int(Y2.shape[1]), "kind": kind}
status["sg_boot_check"] = list(map(str, sg_boot.check()))
json.dump(status, open(os.path.join(out, "sg_orig.json"), "w"))
print(json.dumps(status))
