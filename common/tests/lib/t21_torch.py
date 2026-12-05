"""PyTorch side of tests/t21_tanh.js (DESIGN.md §8 T21, 1.6.0: the MLP activation tanh = the rtanh library's RTanh).

  python -B t21_torch.py act in.f64 out.bin
      in: x[n] (float64, as hidden-layer sums). out: two float64 arrays of n, then three float32 arrays of n:
        act64     MlpModel.activation of a tanh MLP in float64 (the training module's code: rtanh.py's rtanh_torch)
        ref       rtanh.py's numpy reference rtanh_ref
        emuZ      the storage-point emulation: a float64 tanh MlpModel with emulate_f32 = True stores _R(activation(s)) (the
                  spec's z = f32(RTanh(s)))
        refStore  rtanh.py's rtanh_ref_store_f
        act32     MlpModel.activation of a float32 tanh MLP on f32(x) (the float32 training path)
      Compared here (counts in the JSON line): act32 = torch.tanh(f32(x)) bit for bit (the float32 path is torch.tanh); the
      backward of act64 with the upstream gradient g = 0.5 + (i mod 13) / 8 equals numpy's g * (1 - t * t) bit for bit (t = ref;
      NaN = NaN); how many act32 values differ from refStore (the float32 training path against the spec's z: information).
  python -B t21_torch.py models list.json
      list.json = {"items": [{"model": m.json, "in": rows.f32, "K": rows, "out": base}], "tmp": dir}. Per model: nt.load in float64
      with emulate_f32 (base.emu.f32: model.py's own forward, torch's matmul order), the same weights with MlpModel.activation
      in the canonical order of §5.2 (6) (base.ord.f32), and the float32 model (base.f32.f32). Also: read_model gives act "tanh",
      and export of the loaded model writes the same weights (sha256, modelId) as the file. Prints a JSON summary.
  python -B t21_torch.py train
      a tanh MLP trained in float32 on the CPU: 40 AdamW steps lower the loss by > 20 %, gradients finite; float64: gradcheck and
      gradgradcheck of a small tanh MlpModel (inputs away from the clamp and the threshold); torch.compile(fullgraph=True) forward
      of a float32 model within 1e-5 of eager (unless SKIP_COMPILE=1; the number of float64 outputs whose bits differ between a
      compiled and an eager float64 model is reported, not checked: rtanh.py promises bit identity in eager mode only); MPS
      skipped with SKIP_MPS=1 (forward and one step close to the CPU otherwise).
  python -B t21_torch.py neg tanh.json relu.json tmpdir
      negative controls: io.check_rtanh_consts refuses c +-1 ulp, p9 +1 ulp, q10 +1 ulp, q1 in float32 and a missing q10, accepts
      the library's own constants; read_model of a tanh MLP fails (E_UNSUPPORTED) with io.RTANH_JSON pointing at a copy whose
      q_hex[10] is 1 ulp off (a relu MLP still reads), and so does write_model of that tanh MLP with verify=False, writing
      nothing (its .json and .bin hold a sentinel before the call and still do after it; with the library's rtanh.json the same
      call overwrites them); rtanh_module() refuses a copy of rtanh.py whose q10 is 1 ulp off (a fresh
      interpreter; E_UNSUPPORTED), so MlpModel(act tanh) cannot be built with it.
  python -B t21_torch.py spec tmpdir
      spec.MLP_ACTS / DEFAULT_MLP_ACT / nt.MLP_ACTS / __version__, and what write_model writes (act, meta.producer).
  python -B t21_torch.py rewrite list.json
      list.json = {"items": [[in.json, out.json]]}: each model read with read_model and written again with write_model (this
      library: meta.producer "nnx-tfm <its version>"). Prints a JSON summary.
  python -B t21_torch.py dump TRAIN_PYTHON list.json
      with the nnx_tfm package of TRAIN_PYTHON (another tree's train/python: the before / after part): list.json = {"items":
      [{"model": m.json, "in": rows.f32, "K": rows, "out": base}]}; per model read_model (one sha256 over the tensors in name order),
      the float32 model, the float64 model and the float64 model with emulate_f32 on the rows (base.d32.f32, base.d64.f64,
      base.demu.f32). Prints a JSON summary (version, per model: act, producer, tensors sha256, error code if refused).
"""
import copy
import hashlib
import json
import os
import struct
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import portable as PT  # noqa: E402  (scrub: the same roots as tests/t21_tanh.js, which starts this script with its environment)
_ARGS = sys.argv[1:]
# "dump" imports nnx_tfm from the given train/python (the 1.5.1 tree of the before / after part); everything else from this tree
sys.path.insert(0, _ARGS[1] if _ARGS and _ARGS[0] == "dump" else os.path.join(ROOT, "..", "train", "python"))
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import io as IO  # noqa: E402
from nnx_tfm import model as M  # noqa: E402
from nnx_tfm import spec as S  # noqa: E402

torch.set_num_threads(2)


def tmlp(nin=3, hidden=(2,), n=1, dtype=torch.float64):
    cfg = {"format": "nnx-tfm", "version": 1, "kind": "mlp", "inputs": {"x": nin}, "hidden": list(hidden), "act": "tanh", "outputs": {"n": n}}
    return M.MlpModel(cfg, dtype=dtype)


def bits_diff(a, b):
    """Positions where two arrays differ bit for bit (NaN = NaN, whatever the payload)."""
    a, b = np.asarray(a), np.asarray(b)
    u = np.uint64 if a.dtype == np.float64 else np.uint32
    d = a.view(u) != b.view(u)
    return int(np.count_nonzero(d & ~(np.isnan(a) & np.isnan(b))))


def cmd_act(inp, out):
    x = np.fromfile(inp, dtype="<f8")
    n = x.size
    RT = M.rtanh_module()
    m64 = tmlp()
    t = torch.from_numpy(x.copy())
    with torch.no_grad():
        act64 = m64.activation(t).numpy()
    ref = RT.rtanh_ref(x)
    em = tmlp()
    em.emulate_f32 = True
    with torch.no_grad():
        emuZ = em._R(em.activation(t)).numpy().astype(np.float32)
    refStore = RT.rtanh_ref_store_f(x)
    x32 = torch.from_numpy(x.astype(np.float32))
    with torch.no_grad():
        act32 = tmlp(dtype=torch.float32).activation(x32).numpy()
        tt32 = torch.tanh(x32).numpy()
    # backward of the float64 activation: g * (1 - t * t), t the forward result (rtanh.py's explicit backward)
    g = 0.5 + (np.arange(n) % 13) / 8.0
    xx = torch.from_numpy(x.copy()).requires_grad_(True)
    m64.activation(xx).backward(torch.from_numpy(g))
    with np.errstate(all="ignore"):
        want = g * (1.0 - ref * ref)
    res = {"n": int(n), "torch": torch.__version__, "act32VsTorchTanh": bits_diff(act32, tt32), "bwdVsNumpy": bits_diff(xx.grad.numpy(), want),
           "act32DiffersFromSpecZ": bits_diff(act32, refStore), "act32Finite": int(np.count_nonzero(np.isfinite(act32)))}
    with open(out, "wb") as f:
        for a in (act64, ref):
            f.write(np.asarray(a, dtype="<f8").tobytes())
        for a in (emuZ, refStore, act32):
            f.write(np.asarray(a, dtype="<f4").tobytes())
    print(json.dumps(res))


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
    out = {"models": 0, "actTanh": 0, "roundTripSame": 0, "errors": []}
    for it in J["items"]:
        try:
            c, tensors, info = nt.read_model(it["model"])
            if c["act"] == "tanh":
                out["actTanh"] += 1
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
            out["models"] += 1
        except Exception as e:  # noqa: BLE001
            out["errors"].append(PT.scrub(f"{it['model']}: {e!r}")[:300])  # stored by the caller: scrubbed before the cut
    print(json.dumps(out))


def cmd_train():
    res = {}
    torch.manual_seed(21)
    m = tmlp(60, (48, 32), 7, dtype=torch.float32)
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
    # float64: gradcheck / gradgradcheck through the model (rtanh_torch's explicit backward g * (1 - t * t), differentiable)
    md = tmlp(5, (4,), 2, dtype=torch.float64)
    xg = (torch.rand(3, 5, dtype=torch.float64) - 0.5).requires_grad_(True)
    res["gradcheck"] = bool(torch.autograd.gradcheck(md, (xg,), eps=1e-6, atol=1e-6))
    res["gradgradcheck"] = bool(torch.autograd.gradgradcheck(md, (xg,), eps=1e-6, atol=1e-6))
    if os.environ.get("SKIP_MPS") or not torch.backends.mps.is_available():
        res["mps"] = "skipped"
    else:
        mc = tmlp(60, (48, 32), 7, dtype=torch.float32)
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
        mc = tmlp(60, (48, 32), 7, dtype=torch.float32)
        cm = torch.compile(mc, fullgraph=True)
        md = tmlp(60, (48, 32), 7, dtype=torch.float64)
        cd = torch.compile(md, fullgraph=True)
        Xd = X.to(torch.float64) * 8 - 2
        with torch.no_grad():
            a, b = mc(X), cm(X)
            ad, bd = md(Xd), cd(Xd)
        res["compile"] = {"maxDiff": float((a - b).abs().max()), "f64BitsDiffer": bits_diff(ad.numpy(), bd.numpy())}
    res["pass"] = (res["loss40"] < 0.8 * res["loss0"] and res["gradsFinite"] and res["gradcheck"] and res["gradgradcheck"]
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


def cmd_neg(tf, rf, tmp):
    os.makedirs(tmp, exist_ok=True)
    RT = M.rtanh_module()
    c, p, q = RT.C, list(RT.P), list(RT.Q)
    chk = IO.check_rtanh_consts
    res = {"constOk": code_of(lambda: chk(c, p, q)), "constCPlus": code_of(lambda: chk(f64_ulp(c, 1), p, q)),
           "constCMinus": code_of(lambda: chk(f64_ulp(c, -1), p, q)),
           "constP9Plus": code_of(lambda: chk(c, p[:9] + [f64_ulp(p[9], 1)], q)),
           "constQ10Plus": code_of(lambda: chk(c, p, q[:10] + [f64_ulp(q[10], 1)])),
           "constQ1F32": code_of(lambda: chk(c, p, q[:1] + [float(np.float32(q[1]))] + q[2:])),
           "constQ10Missing": code_of(lambda: chk(c, p, q[:10])), "jsonOk": code_of(lambda: chk())}
    # read_model and write_model (verify=False) with an rtanh.json whose q_hex[10] differs by 1 ulp
    ct, tt, _ = nt.read_model(tf)
    ct = dict(ct)
    wj = os.path.join(tmp, "write-tanh.json")
    wb = wj[:-5] + ".bin"

    def sentinel():
        for f_ in (wj, wb):
            with open(f_, "wb") as fo_:
                fo_.write(b"sentinel")

    def unwritten():
        return all(open(f_, "rb").read() == b"sentinel" for f_ in (wj, wb))
    j = json.load(open(IO.RTANH_JSON))
    j["q_hex"][10] = "%016x" % (int(j["q_hex"][10], 16) + 1)
    bad = os.path.join(tmp, "rtanh-bad.json")
    json.dump(j, open(bad, "w"))
    keep = IO.RTANH_JSON
    IO.RTANH_JSON = bad
    try:
        res["readTanhBadJson"] = code_of(lambda: nt.read_model(tf))
        res["readReluBadJson"] = code_of(lambda: nt.read_model(rf))
        sentinel()
        res["writeTanhBadJson"] = code_of(lambda: IO.write_model(ct, tt, wj, overwrite=True, verify=False))
        res["writeTanhBadJsonWroteNothing"] = unwritten()
    finally:
        IO.RTANH_JSON = keep
    res["readTanhGood"] = code_of(lambda: nt.read_model(tf))
    sentinel()
    res["writeTanhGood"] = code_of(lambda: IO.write_model(ct, tt, wj, overwrite=True, verify=False))
    res["writeTanhGoodWrote"] = not unwritten()
    # rtanh_module with an rtanh.py whose q10 is 1 ulp off (repr and hex forms both, so the module itself imports; rtanh.json
    # one folder above it, as the library's own check_consts reads ../rtanh.json); a fresh interpreter: the module is imported
    # by path once per process
    src = open(M._RTANH_PY, encoding="utf-8").read()
    q10 = q[10]
    q1 = f64_ulp(q10, 1)
    a, b = f"'{q10!r}'", f"'{q1!r}'"
    ah, bh = f"'{q10.hex()}'", f"'{q1.hex()}'"
    src2 = src.replace(a, b).replace(ah, bh)
    assert src2 != src and src2.count(b) == 1 and src2.count(bh) == 1, "rtanh.py q10 patch: anchors not found once"
    os.makedirs(os.path.join(tmp, "python"), exist_ok=True)
    pq = os.path.join(tmp, "python", "rtanh.py")
    open(pq, "w", encoding="utf-8").write(src2)
    with open(IO.RTANH_JSON, "rb") as fi, open(os.path.join(tmp, "rtanh.json"), "wb") as fo:
        fo.write(fi.read())
    code = ("import json, sys\nsys.dont_write_bytecode = True\nsys.path.insert(0, sys.argv[1])\nfrom nnx_tfm import model as M\nimport nnx_tfm as nt\n"
            "M._RTANH_PY = sys.argv[2]\n"
            "cfg = {'format': 'nnx-tfm', 'version': 1, 'kind': 'mlp', 'inputs': {'x': 3}, 'hidden': [2], 'act': 'tanh', 'outputs': {'n': 1}}\n"
            "try:\n    M.MlpModel(cfg); print(json.dumps({'code': 'ok'}))\n"
            "except nt.NnxError as e:\n    print(json.dumps({'code': e.code, 'msg': str(e)}))\n")
    p_ = subprocess.run([sys.executable, "-B", "-c", code, os.path.join(ROOT, "..", "train", "python"), pq], capture_output=True, text=True)
    res["rtanhModuleBad"] = json.loads(p_.stdout.strip().splitlines()[-1]) if p_.returncode == 0 else {"error": PT.scrub(p_.stderr)[-300:]}
    if "msg" in res["rtanhModuleBad"]:  # the child prints its message whole: scrubbed, then cut
        res["rtanhModuleBad"]["msg"] = PT.scrub(res["rtanhModuleBad"]["msg"])[:160]
    res["pass"] = (all(res[k] == "E_UNSUPPORTED" for k in ("constCPlus", "constCMinus", "constP9Plus", "constQ10Plus", "constQ1F32",
                                                          "constQ10Missing", "readTanhBadJson"))
                   and res["constOk"] == "ok" and res["jsonOk"] == "ok" and res["readReluBadJson"] == "ok" and res["readTanhGood"] == "ok"
                   and res["writeTanhBadJson"] == "E_UNSUPPORTED" and res["writeTanhBadJsonWroteNothing"] is True
                   and res["writeTanhGood"] == "ok" and res["writeTanhGoodWrote"] is True
                   and res["rtanhModuleBad"].get("code") == "E_UNSUPPORTED")
    print(json.dumps(res))


def cmd_spec(tmp):
    os.makedirs(tmp, exist_ok=True)
    res = {"specActs": list(S.MLP_ACTS), "specDefault": S.DEFAULT_MLP_ACT, "pkgActs": list(nt.MLP_ACTS), "pkgDefault": nt.DEFAULT_MLP_ACT,
           "version": nt.__version__, "specVersion": S.VERSION}
    cfg = {"format": "nnx-tfm", "version": 1, "kind": "mlp", "inputs": {"x": 3}, "hidden": [2], "act": "tanh", "outputs": {"n": 1}}
    t = {"mlp.0.weight": np.ones((2, 3), np.float32), "mlp.0.bias": np.zeros(2, np.float32), "mlp.1.weight": np.ones((1, 2), np.float32), "mlp.1.bias": np.zeros(1, np.float32)}
    p = os.path.join(tmp, "tact.json")
    IO.write_model(cfg, t, p, overwrite=True)
    j = json.load(open(p))
    res["writeTanh"] = {"act": j["act"], "producer": j.get("meta", {}).get("producer")}
    print(json.dumps(res))


def cmd_rewrite(lst):
    J = json.load(open(lst))
    out = {"files": 0, "producers": [], "errors": []}
    for src, dst in J["items"]:
        try:
            c, tensors, _ = IO.read_model(src)
            c = dict(c)
            c.pop("meta", None)
            IO.write_model(c, tensors, dst, overwrite=True)
            out["files"] += 1
            pr = json.load(open(dst)).get("meta", {}).get("producer")
            if pr not in out["producers"]:
                out["producers"].append(pr)
        except Exception as e:  # noqa: BLE001
            out["errors"].append(PT.scrub(f"{src}: {e!r}")[:300])
    print(json.dumps(out))


def cmd_dump(lst):
    J = json.load(open(lst))
    out = {"version": nt.__version__, "models": []}
    for it in J["items"]:
        r = {"model": os.path.basename(it["model"])}
        try:
            c, tensors, info = nt.read_model(it["model"])
            r["act"] = c.get("act")
            r["producer"] = (c.get("meta") or {}).get("producer")
            h = hashlib.sha256()
            for k in sorted(tensors):
                h.update(k.encode() + b"\0" + np.ascontiguousarray(tensors[k], dtype="<f4").tobytes())
            r["tensorsSha256"] = h.hexdigest()
            X = torch.from_numpy(np.fromfile(it["in"], dtype="<f4").reshape(it["K"], c["inputs"]["x"]).copy())
            m32 = M.MlpModel(c).load_tensors(tensors)
            m64 = M.MlpModel(c, dtype=torch.float64).load_tensors(tensors)
            with torch.no_grad():
                d32 = m32(X).numpy()
                d64 = m64(X.to(torch.float64)).numpy()
                m64.emulate_f32 = True
                demu = m64(X.to(torch.float64)).to(torch.float32).numpy()
            d32.astype("<f4").tofile(it["out"] + ".d32.f32")
            d64.astype("<f8").tofile(it["out"] + ".d64.f64")
            demu.astype("<f4").tofile(it["out"] + ".demu.f32")
        except nt.NnxError as e:
            r["code"], r["path"] = e.code, e.path
        except Exception as e:  # noqa: BLE001
            r["code"] = "other: " + PT.scrub(repr(e))[:200]
        out["models"].append(r)
    print(json.dumps(out))


if __name__ == "__main__":
    a = _ARGS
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
    elif a[0] == "rewrite":
        cmd_rewrite(a[1])
    elif a[0] == "dump":
        cmd_dump(a[2])
    else:
        raise SystemExit("usage: t21_torch.py act|models|train|neg|spec|rewrite|dump ...")
