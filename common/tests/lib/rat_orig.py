"""The original rational-gate A/B training code in float64 (runs/v5-tfm-full/<tree>/lib, read-only through rat_import.py; eager gate,
nothing compiled), for t4g_ratglu.py. Mode 'net': run an export on rows of 470 = [x[0:462] | F]. Mode 'gate': the training gate
GATE_EAGER[form] in float32 on pairs (a, c) (the arithmetic training ran), for comparison with tfm's float32 gates.
Usage: python -B rat_orig.py WIZARD_ROOT TREE net EXPORT IN.f32 OUT.f64 STATUS.json
       python -B rat_orig.py WIZARD_ROOT TREE gate PAIRS.f32 OUTDIR STATUS.json      (PAIRS: rows [a, c]; OUTDIR/<form>.f32 per form)
WIZARD_ROOT: the caller passes the root of common/tests/lib/portable.py (the environment variable only). This file does not
import portable.py itself: the trees' boot.check() counts the imported modules under the Wizard root (bootCheck), so the
imports stay as they were. A missing tree is an error naming the path (exit status 1)."""
import json
import os
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into runs/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rat_import  # noqa: E402

root, tree, mode = sys.argv[1], sys.argv[2], sys.argv[3]
bg = rat_import.boot(root, tree)
if bg is None:  # a required input is missing (WIZARD_ROOT is set): an error, never a skip
    msg = f"WIZARD_ROOT is set but $WIZARD_ROOT/runs/v5-tfm-full/{tree}/lib or $WIZARD_ROOT/runs/v5-tfm-full/{tree}/tmp/inductor is missing"
    json.dump({"error": msg}, open(sys.argv[-1], "w"))
    sys.exit(msg)
boot, gate = bg
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)
torch.set_num_threads(2)
status = {"tree": tree, "forms": sorted(gate.FORMS), "a02": gate.FORMS["0/2"]["d"][2] if "0/2" in gate.FORMS else None}
if mode == "net":
    import optC_model  # noqa: E402

    export, fin, fout = sys.argv[4:7]
    net, kind = optC_model.load_any_C(os.path.join(root, export))
    net = net.double().eval()  # .double() converts the float buffers too
    X = np.fromfile(fin, dtype="<f4").reshape(-1, 470)
    Y = net(torch.from_numpy(X).double()).numpy()
    Y.astype("<f8").tofile(fout)
    status.update(rows=int(X.shape[0]), nout=int(Y.shape[1]), kind=kind, act=net.blocks[0].act)
else:
    pairs, outdir = sys.argv[4:6]
    P = torch.from_numpy(np.fromfile(pairs, dtype="<f4").reshape(-1, 2).copy())
    u = torch.cat([P[:, :1], P[:, 1:]], dim=1)  # [a | c] with h = 1: gate_u chunks the last dim in halves
    for form in sorted(gate.FORMS):
        y = gate.GATE_EAGER[form](u).reshape(-1)
        assert y.dtype == torch.float32
        y.numpy().astype("<f4").tofile(os.path.join(outdir, form.replace("/", "") + ".f32"))
    status["pairs"] = int(P.shape[0])
status["calls"] = dict(gate._calls)  # compiled must stay 0
status["bootCheck"] = list(map(str, boot.check()))
json.dump(status, open(sys.argv[-1], "w"))
print(json.dumps(status))
