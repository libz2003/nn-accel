"""PyTorch side of tests/t11_qswiglu.js (DESIGN.md §8 T11, 1.2.0: the qswiglu FFN, the default).

  python -B t11_torch.py gate in.f64 out.f32
      in: a[n], c[n] (float64). out: six float32 arrays of n (five without WIZARD_ROOT: no rt02): a', c' (= f32(u)), then hid of
        emu    the float32-storage-point mode's gate (nnx_tfm.model.qswiglu_f32_exact on u = [a | c], float64 arithmetic)
        eager  the float32 training path on the CPU: qsilu.qswiglu(f32(u), backend="eager") (what TfmModel trains with on the CPU
               and, as plain torch ops, under torch.compile)
        naive  qsilu.qswiglu(f32(u), backend="naive")
        rt02   the gate the Wizard RT02 transformer was trained with: S_EAGER['0/2'] of runs/v5-tfm-full/ratglu02/lib/rq_gate.py
               under WIZARD_ROOT (read only: its _load_02 / _make_s / _make_gate and constants are taken from the file's source and
               run here, without the module's import-time side effects), gate_u(f32(u)) = s(a) * b in float32 on the CPU.
               Needs the Wizard project: without WIZARD_ROOT it is left out and "rt02" is a part-skip record (portable.py);
               with WIZARD_ROOT set the file is required.
      Prints a JSON line: the RT02 source (sha256, a, the d it built), torch version.
  python -B t11_torch.py default list.json
      list.json = {"pairs": [{"a": explicit.json, "b": file without ffn.kind (or ffn), "in": inputs.f32, "contexts": n, "k": K}], "dir": d}.
      Python's side of T11 d: spec.DEFAULT_FFN_KIND / FFN_KINDS / nt.DEFAULT_FFN_KIND, what write_model writes for a config
      without ffn.kind (the file text has "kind": "qswiglu"), and per pair: read_model gives the same canonical config (ffn.kind
      qswiglu) and modelId, and the float64-emulation and float32 TfmModels give bit-identical outputs for a and b. Also the
      negative checks of io.check_qsilu_consts (a +-1 ulp, a rounded to float32, another guard: E_UNSUPPORTED).
"""
import ast
import hashlib
import json
import math
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "..", "train", "python"))
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import io as IO  # noqa: E402
from nnx_tfm import model as M  # noqa: E402
from nnx_tfm import spec as S  # noqa: E402

torch.set_num_threads(2)
RQ_REL = "runs/v5-tfm-full/ratglu02/lib/rq_gate.py"  # relative to the Wizard root


def rt02_gate():
    """S_EAGER['0/2'] / GATE_EAGER['0/2'] of rq_gate.py, built from the file's own source: the constants and functions FORMS['0/2']
    = _load_02() and S_EAGER = {f: _make_s(c['n'], c['d'])} need (the file's other top-level code: temp dirs, env, compile, is
    not run). Checks that the file still defines S_EAGER, GATE_EAGER and FORMS['0/2'] this way."""
    RQ_GATE = PT.need(RQ_REL)
    src = open(RQ_GATE, encoding="utf-8").read()
    tree = ast.parse(src)
    names = {"LIB", "RATGLU", "FULL", "ROOT", "FIT_02", "FIT_02_KEY", "TMAX", "TASK_02_A", "TASK_02_A_HEX"}
    funcs = {"_f64_hex_bits", "_load_02", "_make_s", "_make_gate"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in funcs:
            body.append(node)
    got = {n.targets[0].id for n in body if isinstance(n, ast.Assign)} | {n.name for n in body if isinstance(n, ast.FunctionDef)}
    assert got == names | funcs, sorted((names | funcs) - got)
    for want in ('S_EAGER = {f: _make_s(c["n"], c["d"]) for f, c in FORMS.items()}', 'GATE_EAGER = {f: _make_gate(S_EAGER[f]) for f in FORMS}',
                 '"0/2": _load_02()'):
        assert want in src, want
    ns = {"__file__": RQ_GATE, "json": json, "os": os, "torch": torch}
    exec(compile(ast.Module(body=body, type_ignores=[]), RQ_GATE, "exec"), ns)  # noqa: S102  (the RT02 code, read only)
    f02 = ns["_load_02"]()
    s = ns["_make_s"](f02["n"], f02["d"])
    return ns["_make_gate"](s), {"sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(), "a": f02["d"][-1], "aHex": float(f02["d"][-1]).hex(),
                                 "n": list(f02["n"]), "d": list(f02["d"]), "source": f02["source"]}


def gate(inp, out):
    raw = np.fromfile(inp, dtype="<f8")
    n = raw.size // 2
    a, c = torch.from_numpy(raw[:n].copy()), torch.from_numpy(raw[n:].copy())
    Q = M.qsilu_module()
    wiz = PT.wizard_root() is not None
    g_rt, info = rt02_gate() if wiz else (None, PT.part_skipped(PT.REASONS["wizard"], ["$WIZARD_ROOT/" + RQ_REL]))
    u = torch.cat([a[:, None], c[:, None]], dim=-1)               # h = 1: the gate is elementwise; u = [a | c]
    with torch.no_grad():
        emu = M.qswiglu_f32_exact(u, 1)[..., 0]
        g = u.float()
        eager = Q.qswiglu(g, backend="eager")[..., 0]
        naive = Q.qswiglu(g, backend="naive")[..., 0]
        rt = [g_rt(g)[..., 0].numpy()] if wiz else []
    res = np.concatenate([g[:, 0].numpy(), g[:, 1].numpy(), emu.float().numpy(), eager.numpy(), naive.numpy()] + rt).astype("<f4")
    res.tofile(out)
    print(json.dumps({"n": n, "torch": torch.__version__, "rt02": info, "qsiluA": Q.A, "rt02ASameBits": info["aHex"] == float(Q.A).hex() if wiz else None}))


def _bits(t):
    return t.detach().cpu().float().numpy().view(np.uint32)


def _outputs(m, X, contexts, k, double):
    """context head and candidate outputs for `contexts` contexts of the flat input X (k candidates each), as one float32 array."""
    p, outs = 0, []
    dt = torch.float64 if double else torch.float32
    with torch.no_grad():
        for _ in range(contexts):
            xc = torch.from_numpy(X[p:p + m.ctx_dim].copy()).to(dt)[None]
            p += m.ctx_dim
            xk = None
            if m.has_cand and k:
                xk = torch.from_numpy(X[p:p + k * m.cand_dim].copy()).to(dt).reshape(1, k, m.cand_dim)
                p += k * m.cand_dim
            o = m(xc, xk)
            if o.ctx is not None:
                outs.append(o.ctx.reshape(-1))
            if o.cand is not None:
                outs.append(o.cand.reshape(-1))
    return torch.cat(outs) if outs else torch.zeros(0)


def default(lst):
    L = json.load(open(lst, encoding="utf-8"))
    r = {"specDefault": S.DEFAULT_FFN_KIND, "packageDefault": nt.DEFAULT_FFN_KIND, "ffnKinds": list(S.FFN_KINDS)}
    schema = json.load(open(os.path.join(ROOT, "spec", "schema.json"), encoding="utf-8"))
    kf = next(f for f in next(f for f in schema["tfm"]["fields"] if f["key"] == "ffn")["fields"] if f["key"] == "kind")
    r["schemaDefault"] = kf["default"]
    r["schemaEnum"] = kf["enum"]
    # what write_model writes for a config without ffn.kind (and without ffn)
    first = next(p for p in L["pairs"] if p["b"].endswith(".noffn.json"))  # a model whose ffn.hidden and ffn.bias are the defaults
    c0, t0, _ = IO.read_model(first["a"])
    for tag, drop in (("noKind", "kind"), ("noFfn", None)):
        cfg = json.loads(json.dumps(c0))
        del cfg["weights"]
        cfg.pop("meta", None)
        if drop:
            del cfg["ffn"][drop]
        else:
            del cfg["ffn"]
        p = os.path.join(L["dir"], f"py-write-{tag}.json")
        info = IO.write_model(cfg, t0, p, overwrite=True)
        txt = json.loads(open(p, encoding="utf-8").read())
        r[f"writeModel_{tag}"] = {"ffn": txt.get("ffn"), "producer": txt.get("meta", {}).get("producer"), "modelIdSame": info["modelId"] == IO.read_model(first["a"])[2]["modelId"]}
    pairs = []
    for pr in L["pairs"]:
        ca, ta, ia = IO.read_model(pr["a"])
        cb, tb, ib = IO.read_model(pr["b"])
        X = np.fromfile(pr["in"], dtype="<f4")
        res = {"a": os.path.basename(pr["a"]), "b": os.path.basename(pr["b"]), "kindA": ca["ffn"]["kind"], "kindB": cb["ffn"]["kind"],
               "canonSame": S.value_dump({k: v for k, v in ca.items() if k != "weights"}) == S.value_dump({k: v for k, v in cb.items() if k != "weights"}),
               "modelIdSame": ia["modelId"] == ib["modelId"]}
        for mode in ("f32", "emu"):
            ys = []
            for f in (pr["a"], pr["b"]):
                m = nt.load(f)
                if mode == "emu":
                    m.double()
                    m.emulate_f32 = True
                ys.append(_outputs(m, X, pr["contexts"], pr["k"], mode == "emu"))
            res[mode] = {"values": int(ys[0].numel()), "differ": int(np.sum(_bits(ys[0]) != _bits(ys[1]))), "kindModel": m.ffn_kind}
        pairs.append(res)
    r["pairs"] = pairs
    # io.check_qsilu_consts: the definition only
    neg = {}
    a = M.qsilu_module().A
    up = struct.unpack("<d", struct.pack("<q", struct.unpack("<q", struct.pack("<d", a))[0] + 1))[0]
    for name, (aa, tm) in {"a+1ulp": (up, 1e6), "a-1ulp": (math.nextafter(a, 0.0), 1e6), "aFloat32": (float(np.float32(a)), 1e6), "guard1e5": (a, 1e5),
                           "control": (a, 1e6)}.items():
        try:
            IO.check_qsilu_consts(aa, tm)
            neg[name] = "ok"
        except nt.NnxError as e:
            neg[name] = e.code
    r["checkQsiluConsts"] = neg
    r["pass"] = (r["specDefault"] == r["packageDefault"] == r["schemaDefault"] == "qswiglu" and r["ffnKinds"] == r["schemaEnum"]
                 and all(r[f"writeModel_{t}"]["ffn"] is not None and r[f"writeModel_{t}"]["ffn"].get("kind") == "qswiglu" and r[f"writeModel_{t}"]["modelIdSame"]
                         for t in ("noKind", "noFfn"))
                 and all(p["kindA"] == p["kindB"] == "qswiglu" and p["canonSame"] and p["modelIdSame"] and p["f32"]["differ"] == 0 and p["emu"]["differ"] == 0
                         and p["f32"]["values"] > 0 and p["emu"]["kindModel"] == "qswiglu" for p in pairs) and len(pairs) > 0
                 and neg == {"a+1ulp": "E_UNSUPPORTED", "a-1ulp": "E_UNSUPPORTED", "aFloat32": "E_UNSUPPORTED", "guard1e5": "E_UNSUPPORTED", "control": "ok"})
    print(json.dumps(r))


if __name__ == "__main__":
    if sys.argv[1] == "gate":
        gate(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "default":
        default(sys.argv[2])
    else:
        sys.exit("usage: t11_torch.py gate in.f64 out.f32 | default list.json")
