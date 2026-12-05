"""PyTorch side of tests/t14_qsilu.js (DESIGN.md §8 T14, 1.4.0: the MLP activation qsilu).

  python -B t14_torch.py act in.f64 out.bin
      in: x[n] (float64, as hidden-layer sums). out: four float64 arrays of n, then four float32 arrays of n:
        auto, eager, naive   MlpModel.activation of a qsilu MLP (the training module's code) on the float64 tensor, rsilu_backend
                             "auto" / "eager" / "naive" (CPU): the spec's double QSiLU (= C qsilu_d, JS qsilu.js qsilu)
        ref                  qsilu.py's numpy reference qsilu_ref (float64)
        emuZ                 the storage-point emulation: an MlpModel in float64 with emulate_f32 = True stores the activation of a
                             hidden layer as f32 (the spec's z = f32(qsilu(s)))
        f32eager, f32naive   the float32 training path on the CPU: MlpModel.activation on f32(x) in float32 (eager / naive)
        f32ref               qsilu.py's float32 numpy reference qsilu_ref_f32(f32(x)) (the float32 QSiLU, = JS qsiluF32)
      Prints a JSON line (torch version, the backend "auto" picks).
  python -B t14_torch.py models list.json
      list.json = {"items": [{"model": m.json, "in": rows.f32, "K": rows, "out": base}], "tmp": dir}. Per model: nt.load in float64
      with emulate_f32 (base.emu.f32: model.py's own forward, torch's matmul order), the same weights and MlpModel.activation in the
      canonical order of §5.2 (6) (base.ord.f32: s = b; s = s + W[:, j] * x[j] for j = 0, 1, ... in float64, then activation /
      f32 rounding), and the float32 model (base.f32.f32). Also: read_model gives act "qsilu", and export of the loaded model writes
      the same weights (sha256, modelId) as the file. Prints a JSON summary.
  python -B t14_torch.py train
      a qsilu MLP trained in float32 on the CPU: 40 AdamW steps lower the loss by > 20 %, gradients finite, eager = naive backward (float64);
      MPS (unless SKIP_MPS=1): forward and one step close to the CPU; torch.compile(fullgraph=True) forward = eager (unless
      SKIP_COMPILE=1).
  python -B t14_torch.py neg qsilu.json relu.json tmpdir
      negative controls: io.check_qsilu_consts refuses a +-1 ulp, a in float32, the guard 1e7; read_model of a qsilu MLP fails
      (E_UNSUPPORTED) with rsilu/qsilu.json replaced by a copy whose a differs (a relu MLP still reads); qsilu_module() refuses a
      copy of qsilu.py whose A is 1 ulp off (E_UNSUPPORTED), so MlpModel(act qsilu) cannot be built with it.
  python -B t14_torch.py spec
      spec.MLP_ACTS / DEFAULT_MLP_ACT / nt.MLP_ACTS / __version__, and what write_model writes (act, meta.producer).
"""
import copy
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import portable as PT  # noqa: E402  (scrub: the same roots as tests/t14_qsilu.js, which starts this script with its environment)
sys.path.insert(0, os.path.join(ROOT, "..", "train", "python"))
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import io as IO  # noqa: E402
from nnx_tfm import model as M  # noqa: E402
from nnx_tfm import spec as S  # noqa: E402

torch.set_num_threads(2)


def qmlp(nin=3, hidden=(2,), n=1, dtype=torch.float64, backend="auto"):
    cfg = {"format": "nnx-tfm", "version": 1, "kind": "mlp", "inputs": {"x": nin}, "hidden": list(hidden), "act": "qsilu", "outputs": {"n": n}}
    return M.MlpModel(cfg, rsilu_backend=backend, dtype=dtype)


def cmd_act(inp, out):
    x = np.fromfile(inp, dtype="<f8")
    t = torch.from_numpy(x.copy())
    res64 = []
    for be in ("auto", "eager", "naive"):
        with torch.no_grad():
            res64.append(qmlp(backend=be).activation(t).numpy())
    QS = M.qsilu_module()
    res64.append(QS.qsilu_ref(x))
    # the emulation: a 1-input MLP whose hidden sums are the given values is not needed: _R(activation(s)) is what forward does
    em = qmlp()
    em.emulate_f32 = True
    with torch.no_grad():
        emuZ = em._R(em.activation(t)).numpy().astype(np.float32)
    x32 = torch.from_numpy(x.astype(np.float32))
    res32 = [emuZ]
    for be in ("eager", "naive"):
        with torch.no_grad():
            res32.append(qmlp(backend=be, dtype=torch.float32).activation(x32).numpy())
    res32.append(QS.qsilu_ref_f32(x.astype(np.float32)))
    with open(out, "wb") as f:
        for a in res64:
            f.write(np.asarray(a, dtype="<f8").tobytes())
        for a in res32:
            f.write(np.asarray(a, dtype="<f4").tobytes())
    print(json.dumps({"n": int(x.size), "torch": torch.__version__, "autoBackendF64Cpu": QS._pick("auto", t) if hasattr(QS, "_pick") else None}))


def ordered_forward(m, X):
    """§5.2 (6) in the canonical order: s = b (or +0); s = s + W[i][j] * x[j] for j = 0 .. nin-1 (float64; the products of
    float32 values are exact), then the model's own activation, f32 storage of the hidden values and the outputs."""
    h = X.to(torch.float64)
    L = len(m.layers)
    for l, lin in enumerate(m.layers):
        W = lin.weight.detach().to(torch.float64)
        s = (lin.bias.detach().to(torch.float64).unsqueeze(0).expand(h.shape[0], -1).clone() if lin.bias is not None
             else torch.zeros(h.shape[0], W.shape[0], dtype=torch.float64))
        for j in range(W.shape[1]):
            s = s + W[:, j].unsqueeze(0) * h[:, j:j + 1]
        if l + 1 < L:
            s = m.activation(s)
        h = s.to(torch.float32).to(torch.float64)
    return h.to(torch.float32)


def cmd_models(lst):
    J = json.load(open(lst))
    out = {"models": 0, "actQsilu": 0, "roundTripSame": 0, "errors": []}
    for it in J["items"]:
        try:
            c, tensors, info = nt.read_model(it["model"])
            if c["act"] == "qsilu":
                out["actQsilu"] += 1
            X = torch.from_numpy(np.fromfile(it["in"], dtype="<f4").reshape(it["K"], c["inputs"]["x"]).copy())
            m64 = M.load(it["model"], dtype=torch.float64)
            m64.emulate_f32 = True
            with torch.no_grad():
                emu = m64(X.to(torch.float64)).to(torch.float32).numpy()
                ordv = ordered_forward(m64, X).numpy()
            m32 = M.load(it["model"])
            with torch.no_grad():
                f32 = m32(X).numpy()
            emu.astype("<f4").tofile(it["out"] + ".emu.f32")
            ordv.astype("<f4").tofile(it["out"] + ".ord.f32")
            f32.astype("<f4").tofile(it["out"] + ".f32.f32")
            p = os.path.join(J["tmp"], "rt-" + os.path.basename(it["model"]))
            r = M.export(m32, p, name=c.get("name"), overwrite=True)
            if r["sha256"] == info["sha256"] and r["modelId"] == info["modelId"]:
                out["roundTripSame"] += 1
            for f in (p, p[:-5] + ".bin"):
                if os.path.exists(f):
                    os.remove(f)
            out["models"] += 1
        except Exception as e:  # noqa: BLE001
            out["errors"].append(PT.scrub(f"{it['model']}: {e!r}")[:300])  # stored by the caller: scrubbed before the cut
    print(json.dumps(out))


def cmd_train():
    res = {}
    torch.manual_seed(5)
    m = qmlp(60, (48, 32), 7, dtype=torch.float32)
    X = (torch.rand(256, 60) < 0.2).float()
    Y = torch.randn(256, 7)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    losses = []
    for _ in range(40):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(m(X), Y)
        loss.backward()
        losses.append(float(loss.detach()))
        opt.step()
    res["loss0"], res["loss40"] = losses[0], losses[-1]
    res["gradsFinite"] = all(bool(torch.isfinite(p.grad).all()) for p in m.parameters())
    # float64: the eager backend's analytic backward = autograd through the naive ops
    x = torch.randn(4096, dtype=torch.float64) * 4
    gs = []
    for be in ("eager", "naive"):
        xx = x.clone().requires_grad_(True)
        qmlp(backend=be).activation(xx).sum().backward()
        gs.append(xx.grad)
    res["eagerVsNaiveGradMax"] = float((gs[0] - gs[1]).abs().max())
    xz = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    qmlp(backend="eager").activation(xz).sum().backward()
    res["gradAtZero"] = xz.grad.tolist()
    if os.environ.get("SKIP_MPS") or not torch.backends.mps.is_available():
        res["mps"] = "skipped"
    else:
        mc = qmlp(60, (48, 32), 7, dtype=torch.float32)
        mm = copy.deepcopy(mc).to("mps")
        with torch.no_grad():
            a = mc(X)
            b = mm(X.to("mps")).cpu()
        oc, om = torch.optim.SGD(mc.parameters(), lr=0.1), torch.optim.SGD(mm.parameters(), lr=0.1)
        for mod, o, dev in ((mc, oc, "cpu"), (mm, om, "mps")):
            o.zero_grad()
            torch.nn.functional.mse_loss(mod(X.to(dev)), Y.to(dev)).backward()
            o.step()
        dp = max(float((p.detach() - q.detach().cpu()).abs().max()) for p, q in zip(mc.parameters(), mm.parameters()))
        res["mps"] = {"forwardMaxDiff": float((a - b).abs().max()), "afterStepParamMaxDiff": dp}
    if os.environ.get("SKIP_COMPILE"):
        res["compile"] = "skipped"
    else:
        mc = qmlp(60, (48, 32), 7, dtype=torch.float32)
        cm = torch.compile(mc, fullgraph=True)
        with torch.no_grad():
            a, b = mc(X), cm(X)
        res["compile"] = {"maxDiff": float((a - b).abs().max())}
    res["pass"] = (res["loss40"] < 0.8 * res["loss0"] and res["gradsFinite"] and res["eagerVsNaiveGradMax"] <= 1e-12 and res["gradAtZero"] == [0.5, 0.5, 0.5]
                   and (res["mps"] == "skipped" or (res["mps"]["forwardMaxDiff"] < 1e-4 and res["mps"]["afterStepParamMaxDiff"] < 1e-4))
                   and (res["compile"] == "skipped" or res["compile"]["maxDiff"] < 1e-5))
    print(json.dumps(res))


def f64_ulp(v, k):
    b = struct.unpack("<Q", struct.pack("<d", v))[0] + k
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def code_of(f):
    try:
        f()
        return "ok"
    except nt.NnxError as e:
        return e.code
    except Exception as e:  # noqa: BLE001
        return "other: " + PT.scrub(repr(e))[:120]


def cmd_neg(qf, rf, tmp):
    os.makedirs(tmp, exist_ok=True)
    a = M.qsilu_module().A
    res = {"constAPlus": code_of(lambda: IO.check_qsilu_consts(f64_ulp(a, 1), 1e6)), "constAMinus": code_of(lambda: IO.check_qsilu_consts(f64_ulp(a, -1), 1e6)),
           "constAF32": code_of(lambda: IO.check_qsilu_consts(float(np.float32(a)), 1e6)), "constGuard": code_of(lambda: IO.check_qsilu_consts(a, 1e7)),
           "constOk": code_of(lambda: IO.check_qsilu_consts(a, 1e6))}
    # read_model with a qsilu.json whose a differs
    j = json.load(open(IO.QSILU_JSON))
    j["a_hex"] = "3ffb4dd0800ddac3"
    bad = os.path.join(tmp, "qsilu-bad.json")
    json.dump(j, open(bad, "w"))
    keep = IO.QSILU_JSON
    IO.QSILU_JSON = bad
    try:
        res["readQsiluBadJson"] = code_of(lambda: nt.read_model(qf))
        res["readReluBadJson"] = code_of(lambda: nt.read_model(rf))
    finally:
        IO.QSILU_JSON = keep
    res["readQsiluGood"] = code_of(lambda: nt.read_model(qf))
    # qsilu_module with a qsilu.py whose A is 1 ulp off (a fresh interpreter: the module is imported by path once per process)
    src = open(M._QSILU_PY, encoding="utf-8").read()
    a1 = f64_ulp(a, 1)
    src2 = src.replace('A_REPR = "1.7064976694215805"', f'A_REPR = "{a1!r}"').replace('A.hex() == "0x1.b4dd0800ddac2p+0"', f'A.hex() == "{a1.hex()}"')
    assert src2 != src and src2.count(repr(a1)) == 1
    pq = os.path.join(tmp, "qsilu.py")
    open(pq, "w", encoding="utf-8").write(src2)
    code = ("import json, sys\nsys.dont_write_bytecode = True\nsys.path.insert(0, sys.argv[1])\nfrom nnx_tfm import model as M\nimport nnx_tfm as nt\n"
            "M._QSILU_PY = sys.argv[2]\n"
            "cfg = {'format': 'nnx-tfm', 'version': 1, 'kind': 'mlp', 'inputs': {'x': 3}, 'hidden': [2], 'act': 'qsilu', 'outputs': {'n': 1}}\n"
            "try:\n    M.MlpModel(cfg); print(json.dumps({'code': 'ok'}))\n"
            "except nt.NnxError as e:\n    print(json.dumps({'code': e.code, 'msg': str(e)}))\n")
    p = subprocess.run([sys.executable, "-B", "-c", code, os.path.join(ROOT, "..", "train", "python"), pq], capture_output=True, text=True)
    res["qsiluModuleBad"] = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {"error": PT.scrub(p.stderr)[-300:]}
    if "msg" in res["qsiluModuleBad"]:  # the child prints its message whole: scrubbed, then cut
        res["qsiluModuleBad"]["msg"] = PT.scrub(res["qsiluModuleBad"]["msg"])[:160]
    res["pass"] = (all(res[k] == "E_UNSUPPORTED" for k in ("constAPlus", "constAMinus", "constAF32", "constGuard", "readQsiluBadJson"))
                   and res["constOk"] == "ok" and res["readReluBadJson"] == "ok" and res["readQsiluGood"] == "ok"
                   and res["qsiluModuleBad"].get("code") == "E_UNSUPPORTED")
    print(json.dumps(res))


def cmd_spec(tmp):
    os.makedirs(tmp, exist_ok=True)
    res = {"specActs": list(S.MLP_ACTS), "specDefault": S.DEFAULT_MLP_ACT, "pkgActs": list(nt.MLP_ACTS), "pkgDefault": nt.DEFAULT_MLP_ACT,
           "version": nt.__version__}
    cfg = {"format": "nnx-tfm", "version": 1, "kind": "mlp", "inputs": {"x": 3}, "hidden": [2], "outputs": {"n": 1}}
    t = {"mlp.0.weight": np.ones((2, 3), np.float32), "mlp.0.bias": np.zeros(2, np.float32), "mlp.1.weight": np.ones((1, 2), np.float32), "mlp.1.bias": np.zeros(1, np.float32)}
    p = os.path.join(tmp, "noact.json")
    IO.write_model(cfg, t, p, overwrite=True)
    j = json.load(open(p))
    res["writeNoAct"] = {"act": j["act"], "producer": j.get("meta", {}).get("producer")}
    q = dict(cfg, act="qsilu")
    p2 = os.path.join(tmp, "qact.json")
    IO.write_model(q, t, p2, overwrite=True)
    j2 = json.load(open(p2))
    res["writeQsilu"] = {"act": j2["act"], "producer": j2.get("meta", {}).get("producer")}
    print(json.dumps(res))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "act":
        cmd_act(a[1], a[2])
    elif a[0] == "models":
        cmd_models(a[1])
    elif a[0] == "train":
        cmd_train()
    elif a[0] == "neg":
        cmd_neg(a[1], a[2], a[3])
    elif a[0] == "spec":
        cmd_spec(a[1])
    else:
        raise SystemExit("usage: t14_torch.py act|models|train|neg|spec ...")
