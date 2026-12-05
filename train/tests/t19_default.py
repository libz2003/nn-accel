"""T19 (1.5.0, step 4 part 4b: the default block backend; runs/metal-tfm/step4/decisions.md S4-3 B1, B3, S4-9; design
runs/metal-tfm/step4/b/design_4b.md items 2.2, 2.3, 4.6). CPU only: no tensor goes to "mps"; the parts that import the planner set
nnx_tfm.metal.plan._AVAIL[:] = [False] before any planning (no MPS query).
  b1     (B1) for LayerNorm, RMSNorm bias off and on x shapes pooled / kv / ctx x float32 / float64: a model built without
         block_backend (the default) and one named "torch", from the same draws, have equal state dicts (RMS extra state
         included), bit-equal outputs and gradients; block_backend_info() of the default reads {requested "default", default
         "auto", used "torch", reason "device: cpu"}, of "torch" {requested "torch", used "torch", reason None};
         metal_prepare -> None, no token; copies (copy.deepcopy, torch.save + torch.load of the whole model through a BytesIO with
         weights_only=True inside torch.serialization.safe_globals(SAFE_GLOBALS), a deep copy moved .to("cpu")) have no token
         and the same outputs; float32: model_from_config has no token, export -> load gives a default model with the same
         outputs. At the end of the child: no warning at all was recorded and no nnx_tfm.metal module was imported. Per norm
         (FIX1): building, .double(), a deep copy, a whole save / load, block_backend_info and metal_prepare leave the global
         RNG state exactly as the same steps on a model named "torch" do.
  b1t    the per-norm table: DEFAULT_BLOCK_BACKEND["layernorm"] = "torch" set before any model: a LayerNorm default model reads
         default "torch" (reason None), an RMS one still "auto"; outputs equal a "torch" model's; no warning; no metal module.
  named  a named "auto" warns once per reason ("metal unavailable") and gives the "torch" model's outputs; a named "metal"
         raises NnxError E_UNSUPPORTED at "block_backend"; a default model in the same process: no token, no warning.
  plan   the unit of plan.py's hunk: register_model under "default", "auto", "metal" (three distinct tokens) and
         plan_model_eager: "default" -> "" without a warning (info requested "default", used "torch", reason "metal
         unavailable"); "auto" -> "" with exactly one warning (none on a second identical call); "metal" -> E_UNSUPPORTED.
  fit    (B3's CPU part; design 4.6) fit 1.2.0's record on the CPU with a stand-in Metal arm (FakeMetal: a "torch" TfmModel
         inside, block_backend_info() / metal_prepare of its own): f1 a PyTorch and a Metal arm at one seed differ in exactly
         block_backend_used / tuning_sha256; f2 two PyTorch arms of different seeds: no difference; f3 a resume across backends
         without metal_shape raises SettingsMismatch after the first forward, before backward and update (f3_same: the same
         backend resumes); f4 with metal_shape: refused in the constructor; f5 metal_shape whose prepared backend differs from
         the first forward's: FitError; f6 an MlpModel records ("n/a", None); f7 a default TfmModel ("torch", None) and no
         nnx_tfm.metal module; f8 the tuner's cache (run_dir/metal-tune.json, the caller's own configure kept, no file
         written); f9 FIT_VERSION (1.3.0 since the 2026-12-03 audit), the field list, metal_shape through to_dict / from_dict, a bad one refused.
         FIX1: f3 and f5 call fit() a second time on the same Trainer: it refuses again, t unchanged; f10 the record is
         never read again after a validation (a stand-in whose info is a token shared with its EMA copy, re-planned by an
         eval forward: results.json, ckpt-last.pt and best.pt keep the first training forward's values); f11 metal_shape is
         run-only (with the same backend, a resume that adds it and one that drops it both finish); f12 a first forward
         that ran no block (info "used" None) records ("n/a", None); f13 a checkpoint saved before any forward (stop_at 0)
         records (None, None) and resumes with and without metal_shape.
  mech   (FIX1) the default's registration with model.py's device test FAKED (TfmModel.parameters yields stand-ins whose
         device is "mps"; every tensor stays on the CPU; the fragment-layout probe is a counting stub; plan._AVAIL [True], so
         a forward plans on the real device "cpu" and falls back): no registration before an _apply ("not registered:",
         "model.to"); an _apply registers under "default" and runs the probe once (O-3); a second _apply keeps the token;
         deepcopy / copy / a whole save-load keep it although NNX_METAL_TUNING changed in between (O-17); forward, backward,
         eval and torch.compile(fullgraph) call no _default_sync and register nothing; a move off MPS drops the token, back
         on MPS the same token; NNX_METAL_DISABLE=1 and no Metal: registered, no probe; a malformed NNX_METAL_TUNING raises
         json's JSONDecodeError at registration (O-6) and the info's reason names it ("not registered: the registration
         raised JSONDecodeError", "model.to"); the next _default_sync drops that reason (a move off MPS, a deep copy made off
         MPS: RC-1); a model saved whole and loaded in a FRESH process (weights_only=True) registers there under "default";
         no nnx warning.
  extra  (S4-22 (4)) RMSNorm.set_extra_state (step 2b's code) with states on the CPU, bias off and on: the right state as
         int64, float32 and float64 is taken; refused with "RMSNorm.load_state_dict": the other bias setting (int64 and
         float32), the other norm kind, a wrong shape, a complex tensor, a non-tensor; a whole RMS model's state loads
         strictly as it is and as float64, and with one extra state of the other bias setting it is refused.
Each part runs in a fresh child process (python -I -B this file --child PART --json FILE); scratch under tmp/t19 (removed and
re-created at the start). Usage: python -B tests/t19_default.py [--part b1,b1t,named,plan,fit,mech,extra]
-> ../common/tests/out/t19_default.json (exit 0 pass, 1 fail)."""

import argparse
import copy
import io
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402
ROOT = os.path.dirname(HERE)
TMP = os.path.join(ROOT, "tmp", "t19")
OUT = os.path.join(HERE, "..", "..", "common", "tests", "out", "t19_default.json")
PARTS = ("b1", "b1t", "named", "plan", "fit", "mech", "extra")
CHILD_TIMEOUT_S = 300
_S_INIT = 190419     # the init draws (the same for the default and the "torch" model of a pair)
_S_DATA = 190423     # the inputs and the loss weights
B_TEST, K_TEST = 4, 3
NORMS = (("layernorm", {"eps": 1e-5}), ("rmsnorm", {"kind": "rmsnorm", "eps": 1e-5}),
         ("rmsnorm_bias", {"kind": "rmsnorm", "eps": 1e-5, "bias": True}))
SHAPES = ("pooled", "kv", "ctx")
INFO_DEFAULT_CPU = {"requested": "default", "default": "auto", "used": "torch", "reason": "device: cpu"}
INFO_TORCH = {"requested": "torch", "used": "torch", "reason": None}


def toy_cfg(norm, shape):
    """d 16, 2 layers, 2 heads x 8, qswiglu hidden 24, 5 context tokens of 3 columns each through one projection, type
    embedding; pooled: a candidate token of 3 columns, pooled candidate head n 2; kv: the candidate not pooled + a context
    head n 3; ctx: no candidate, a context head n 3."""
    cfg = {"format": "nnx-tfm", "version": 1, "kind": "tfm", "name": f"t19-{shape}", "d": 16, "layers": 2,
           "attention": {"heads": 2, "headDim": 8}, "ffn": {"kind": "qswiglu", "hidden": 24}, "inputs": {"ctx": 15},
           "projections": [{"name": "a", "in": 3}],
           "tokens": {"ctx": [{"name": f"t{i}", "parts": [{"proj": "a", "cols": [[3 * i, 3 * i + 3]]}]} for i in range(5)]},
           "outputs": {}, "typeEmbedding": True, "norm": copy.deepcopy(norm)}
    if shape != "ctx":
        cfg["inputs"]["cand"] = 3
        cfg["projections"].append({"name": "c", "in": 3})
        cfg["tokens"]["cand"] = {"name": "cand", "parts": [{"proj": "c", "cols": [[0, 3]]}]}
        cfg["outputs"]["cand"] = {"n": 2, "pooled": shape == "pooled"}
    if shape != "pooled":
        cfg["outputs"]["ctx"] = {"n": 3}
    return cfg


# ------------------------------------------------------------------------------------------------ child helpers
def _child_imports():
    sys.path.insert(0, os.path.join(ROOT, "python"))
    import torch
    import nnx_tfm as nt
    torch.set_num_threads(2)
    return torch, nt


def _metal_modules():
    return sorted(k for k in sys.modules if k == "nnx_tfm.metal" or k.startswith("nnx_tfm.metal."))


def _nnx_warnings(rec):
    return [str(w.message) for w in rec]


def _inputs(torch, shape, dtype):
    g = torch.Generator().manual_seed(_S_DATA)
    xc = torch.randn(B_TEST, 15, generator=g, dtype=torch.float64).to(dtype)
    xk = None if shape == "ctx" else torch.randn(B_TEST, K_TEST, 3, generator=g, dtype=torch.float64).to(dtype)
    return xc, xk, g


def _same(torch, a, b):
    if a is None or b is None:
        return a is None and b is None
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))


def _outs(torch, m, xc, xk):
    with torch.no_grad():
        o = m(xc, xk)
    return o.cand, o.ctx


def _same_outs(torch, oa, ob):
    return _same(torch, oa[0], ob[0]) and _same(torch, oa[1], ob[1])


def _safe_globals(torch):
    from nnx_tfm import model as NM
    return [NM.TfmModel, NM._Block, NM.RMSNorm, torch.nn.ModuleList, torch.nn.Dropout, torch.nn.Linear, torch.nn.LayerNorm]


def _whole_copy(torch, m):
    """torch.save of the whole model -> torch.load(weights_only=True) inside safe_globals (the project's rule; S4-16 (3))."""
    buf = io.BytesIO()
    torch.save(m, buf)
    buf.seek(0)
    with torch.serialization.safe_globals(_safe_globals(torch)):
        return torch.load(buf, weights_only=True)


def _pair(torch, nt, cfg, dtype, **kw):
    torch.manual_seed(_S_INIT)
    a = nt.TfmModel(copy.deepcopy(cfg), **kw)                     # the default: no block_backend keyword
    torch.manual_seed(_S_INIT)
    b = nt.TfmModel(copy.deepcopy(cfg), block_backend="torch", **kw)
    if dtype == torch.float64:
        a, b = a.double(), b.double()                              # exercises TfmModel._apply
    return a, b


def _rng_after(torch, nt, cfg, **kw):
    """FIX1 (V2-3): build, .double(), a deep copy, a whole save / load, block_backend_info, metal_prepare, the copy moved
    .to("cpu"); returns the global RNG state after them (the default must leave it as a model named "torch" does)."""
    m = nt.TfmModel(copy.deepcopy(cfg), **kw).double()
    c = copy.deepcopy(m)
    w = _whole_copy(torch, m)
    m.block_backend_info()
    w.block_backend_info()
    m.metal_prepare(B_TEST, None, K_TEST)
    c.to("cpu")
    return torch.get_rng_state()


# ------------------------------------------------------------------------------------------------ part b1
def part_b1(tmp):
    import warnings
    torch, nt = _child_imports()
    rows = []
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for nname, norm in NORMS:
            for shape in SHAPES:
                cfg = toy_cfg(norm, shape)
                for dtype in (torch.float32, torch.float64):
                    r = {"norm": nname, "shape": shape, "dtype": str(dtype)}
                    a, b = _pair(torch, nt, cfg, dtype)
                    sa, sb = a.state_dict(), b.state_dict()
                    r["state_equal"] = list(sa) == list(sb) and all(_same(torch, sa[k], sb[k]) for k in sa)
                    r["extra_state_keys"] = sum(1 for k in sa if k.endswith("_extra_state"))
                    xc, xk, g = _inputs(torch, shape, dtype)
                    oa, ob = a(xc, xk), b(xc, xk)
                    r["outputs_equal"] = _same(torch, oa.cand, ob.cand) and _same(torch, oa.ctx, ob.ctx)
                    la = lb = 0
                    for ya, yb in zip(oa, ob):
                        if ya is not None:
                            w = torch.randn(ya.shape, generator=g, dtype=torch.float64).to(dtype)
                            la = la + (ya * w).sum()
                            lb = lb + (yb * w).sum()
                    la.backward()
                    lb.backward()
                    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
                    r["grads_equal"] = list(pa) == list(pb) and all(_same(torch, pa[k].grad, pb[k].grad) for k in pa)
                    r["info_default"] = a.block_backend_info()
                    r["info_torch"] = b.block_backend_info()
                    r["info_ok"] = r["info_default"] == INFO_DEFAULT_CPU and r["info_torch"] == INFO_TORCH
                    r["prepare_none"] = a.metal_prepare(B_TEST, None, K_TEST) is None and a._metal_token is None
                    ref = _outs(torch, a, xc, xk)
                    cps = {"deepcopy": copy.deepcopy(a), "whole_save_load": _whole_copy(torch, a),
                           "deepcopy_to_cpu": copy.deepcopy(a).to("cpu")}
                    r["copies"] = {n: {"token_none": c._metal_token is None, "block_backend_none": c.block_backend is None,
                                       "outputs_equal": _same_outs(torch, _outs(torch, c, xc, xk), ref)} for n, c in cps.items()}
                    r["copies_ok"] = all(all(v.values()) for v in r["copies"].values())
                    if dtype == torch.float32:
                        mf = nt.model_from_config(copy.deepcopy(cfg))
                        jp = os.path.join(tmp, f"{nname}_{shape}.json")
                        nt.export(a, jp)
                        ml = nt.load(jp)
                        a.eval()
                        r["export_load"] = {"mfc_token_none": mf._metal_token is None and mf.block_backend is None,
                                            "load_default": ml.block_backend is None and ml._metal_token is None,
                                            "load_outputs_equal": _same_outs(torch, _outs(torch, ml, xc, xk),
                                                                              _outs(torch, a, xc, xk))}
                        r["export_load_ok"] = all(r["export_load"].values())
                    r["ok"] = bool(r["state_equal"] and r["outputs_equal"] and r["grads_equal"] and r["info_ok"]
                                   and r["prepare_none"] and r["copies_ok"] and r.get("export_load_ok", True))
                    rows.append(r)
        rng = {}
        for nname, norm in NORMS:                  # FIX1 (V2-3): the default draws nothing more from the global RNG than "torch"
            cfg = toy_cfg(norm, "pooled")
            st0 = torch.get_rng_state()
            s_default = _rng_after(torch, nt, cfg)
            torch.set_rng_state(st0)
            s_torch = _rng_after(torch, nt, cfg, block_backend="torch")
            rng[nname] = bool(torch.equal(s_default, s_torch))
        warns = _nnx_warnings(rec)
    metal = _metal_modules()
    rms_extra = [r["extra_state_keys"] for r in rows if r["norm"] != "layernorm"]
    ok = (all(r["ok"] for r in rows) and len(rows) == 18 and not warns and metal == []
          and all(n > 0 for n in rms_extra) and len(rng) == len(NORMS) and all(rng.values()))
    return {"ok": ok, "rows": rows, "cases": len(rows), "failed": [r for r in rows if not r["ok"]][:3], "warnings": warns,
            "metal_modules": metal, "rng_same_as_torch": rng}


# ------------------------------------------------------------------------------------------------ part b1t
def part_b1t(tmp):
    import warnings
    torch, nt = _child_imports()
    from nnx_tfm import model as NM
    NM.DEFAULT_BLOCK_BACKEND["layernorm"] = "torch"              # the per-norm table: one entry reverted on its own
    rows = []
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for nname, norm in NORMS[:2]:
            cfg = toy_cfg(norm, "pooled")
            a, b = _pair(torch, nt, cfg, torch.float32)
            xc, xk, _ = _inputs(torch, "pooled", torch.float32)
            want = ({"requested": "default", "default": "torch", "used": "torch", "reason": None} if nname == "layernorm"
                    else INFO_DEFAULT_CPU)
            c = copy.deepcopy(a)
            r = {"norm": nname, "info": a.block_backend_info(), "info_ok": a.block_backend_info() == want,
                 "outputs_equal": _same_outs(torch, _outs(torch, a, xc, xk), _outs(torch, b, xc, xk)),
                 "token_none": a._metal_token is None and c._metal_token is None and a.metal_prepare(B_TEST, None, K_TEST) is None,
                 "copy_info_ok": c.block_backend_info() == want}
            r["ok"] = bool(r["info_ok"] and r["outputs_equal"] and r["token_none"] and r["copy_info_ok"])
            rows.append(r)
        warns = _nnx_warnings(rec)
    metal = _metal_modules()
    ok = all(r["ok"] for r in rows) and len(rows) == 2 and not warns and metal == []
    return {"ok": ok, "rows": rows, "warnings": warns, "metal_modules": metal, "table": dict(NM.DEFAULT_BLOCK_BACKEND)}


# ------------------------------------------------------------------------------------------------ part named
def part_named(tmp):
    import warnings
    torch, nt = _child_imports()
    from nnx_tfm.metal import plan as MTP
    MTP._AVAIL[:] = [False]                                        # no MPS query: "metal unavailable" stands for "device: cpu"
    from nnx_tfm.spec import NnxError
    cfg = toy_cfg(NORMS[0][1], "pooled")
    out = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        torch.manual_seed(_S_INIT)
        ma = nt.TfmModel(copy.deepcopy(cfg), block_backend="auto")
        torch.manual_seed(_S_INIT)
        mt = nt.TfmModel(copy.deepcopy(cfg), block_backend="torch")
        xc, xk, _ = _inputs(torch, "pooled", torch.float32)
        n0 = len(rec)
        ya = _outs(torch, ma, xc, xk)
        w1 = _nnx_warnings(rec[n0:])
        n1 = len(rec)
        _outs(torch, ma, xc[:3], xk[:3])                           # another B: the same reason, no new warning
        w2 = _nnx_warnings(rec[n1:])
        info = ma.block_backend_info()
        out["auto"] = {"first_forward_warnings": w1, "second_forward_warnings": w2,
                       "outputs_equal_torch": _same_outs(torch, ya, _outs(torch, mt, xc, xk)),
                       "info": {k: info.get(k) for k in ("requested", "used", "reason")}}
        out["auto"]["ok"] = (w1 == ["nnx_tfm: block_backend 'auto' uses the PyTorch block (metal unavailable)"] and w2 == []
                             and out["auto"]["outputs_equal_torch"]
                             and out["auto"]["info"] == {"requested": "auto", "used": "torch", "reason": "metal unavailable"})
        mm = nt.TfmModel(copy.deepcopy(cfg), block_backend="metal")
        try:
            _outs(torch, mm, xc, xk)
            err = None
        except NnxError as e:
            err = {"code": e.code, "path": e.path}
        out["metal"] = {"error": err, "ok": err == {"code": "E_UNSUPPORTED", "path": "block_backend"}}
        n2 = len(rec)
        md = nt.TfmModel(copy.deepcopy(cfg))
        _outs(torch, md, xc, xk)
        out["default"] = {"token_none": md._metal_token is None, "warnings": _nnx_warnings(rec[n2:]),
                          "info": md.block_backend_info()}
        out["default"]["ok"] = (out["default"]["token_none"] and out["default"]["warnings"] == []
                                and out["default"]["info"] == INFO_DEFAULT_CPU)
    out["ok"] = all(out[k]["ok"] for k in ("auto", "metal", "default"))
    return out


# ------------------------------------------------------------------------------------------------ part plan
def part_plan(tmp):
    import warnings
    torch, nt = _child_imports()
    from nnx_tfm import metal as MT
    from nnx_tfm.metal import plan as MTP
    from nnx_tfm.spec import NnxError
    MTP._AVAIL[:] = [False]
    m = nt.TfmModel(toy_cfg(NORMS[0][1], "pooled"))
    shape = MT.BlockShape.from_model(m)
    out = {"tokens": {}}
    args = (B_TEST, m.C, K_TEST, False, "cpu", "torch.float32", False, False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for req in ("default", "auto", "metal"):
            tok = MTP.register_model(shape, req, None, "auto")
            out["tokens"][req] = tok
            n0 = len(rec)
            try:
                k1 = MTP.plan_model_eager(tok, *args)
                e1 = None
            except NnxError as e:
                k1, e1 = None, {"code": e.code, "path": e.path}
            w1 = _nnx_warnings(rec[n0:])
            n1 = len(rec)
            try:
                k2 = MTP.plan_model_eager(tok, *args)
                e2 = None
            except NnxError as e:
                k2, e2 = None, {"code": e.code, "path": e.path}
            w2 = _nnx_warnings(rec[n1:])
            info = MTP.model_info(tok)
            out[req] = {"key": [k1, k2], "error": [e1, e2], "warnings": [w1, w2],
                        "info": {k: info.get(k) for k in ("requested", "used", "reason")}}
    d, a, mt = out["default"], out["auto"], out["metal"]
    d["ok"] = (d["key"] == ["", ""] and d["warnings"] == [[], []] and d["error"] == [None, None]
               and d["info"] == {"requested": "default", "used": "torch", "reason": "metal unavailable"})
    a["ok"] = (a["key"] == ["", ""] and len(a["warnings"][0]) == 1 and a["warnings"][1] == []
               and a["info"] == {"requested": "auto", "used": "torch", "reason": "metal unavailable"})
    mt["ok"] = mt["error"] == [{"code": "E_UNSUPPORTED", "path": "block_backend"}] * 2 and mt["warnings"] == [[], []]
    out["tokens_distinct"] = len(set(out["tokens"].values())) == 3
    out["ok"] = bool(d["ok"] and a["ok"] and mt["ok"] and out["tokens_distinct"])
    return out


# ------------------------------------------------------------------------------------------------ part fit (B3's CPU part)
FIT_B, FIT_K, FIT_ROWS = 64, 5, 192          # 3 steps of batch 64 (one epoch), pooled candidates K 5
FAKE_SHA = "ab" * 32                          # a fixed 64-hex Tuning sha256 of the stand-in Metal arm


def _fit_data(torch):
    g = torch.Generator().manual_seed(_S_DATA)
    xc = torch.randn(FIT_ROWS, 15, generator=g)
    xk = torch.randn(FIT_ROWS, FIT_K, 3, generator=g)
    w = torch.randn(3, generator=g)
    y = ((xk * w).sum(-1) + 0.5 * xc[:, :3].matmul(w)[:, None]).argmax(-1)
    return {"xc": xc, "xk": xk, "y": y}


def _fit_loss(m, b):
    from nnx_tfm import fit as F
    s = m(b["xc"], b["xk"]).cand[..., 0]
    return F.cand_softmax_ce(s, b["y"])


def _fake_metal_cls(torch, nt):
    class FakeMetal(torch.nn.Module):
        """A stand-in for a Metal arm on the CPU: the PyTorch block inside, the backend fit reads from block_backend_info()."""

        def __init__(self, cfg, used, sha, after_forward=None):
            super().__init__()
            self.m = nt.TfmModel(copy.deepcopy(cfg), block_backend="torch")
            self.used, self.sha, self.after_forward = used, sha, after_forward
            self.prepared = []

        def forward(self, xc, xk=None):
            out = self.m(xc, xk)
            if self.after_forward is not None:
                self.used, self.sha = self.after_forward
                self.after_forward = None
            return out

        def block_backend_info(self):
            return {"requested": "metal", "used": self.used, "reason": None, "tuning_sha256": self.sha}

        def metal_prepare(self, B, C=None, K=0, train=True):
            self.prepared.append((B, C, K, train))
            return "fake-key"
    return FakeMetal


_SHARED_INFO = {}                             # FIX1 (V3-3): token -> (used, tuning_sha256), shared by a stand-in and its copies
OTHER_SHA = "cd" * 32                         # what an eval forward of the shared stand-in plans (another Tuning)


def _shared_fake_cls(torch, nt):
    class SharedFake(torch.nn.Module):
        """FIX1 (V3-3): a stand-in whose backend info is a token shared with its deep copies (as a registered model's plan
        token is, e.g. with fit's EMA copy): a training forward plans ("metal", FAKE_SHA), an eval forward re-plans the same
        token ("metal", OTHER_SHA)."""
        EVALS = [0]

        def __init__(self, cfg, tok):
            super().__init__()
            self.m = nt.TfmModel(copy.deepcopy(cfg), block_backend="torch")
            self.tok = tok
            _SHARED_INFO[tok] = (None, None)

        def forward(self, xc, xk=None):
            out = self.m(xc, xk)
            if self.training:
                _SHARED_INFO[self.tok] = ("metal", FAKE_SHA)
            else:
                _SHARED_INFO[self.tok] = ("metal", OTHER_SHA)
                SharedFake.EVALS[0] += 1
            return out

        def block_backend_info(self):
            used, sha = _SHARED_INFO[self.tok]
            return {"requested": "default", "used": used, "reason": None, "tuning_sha256": sha}
    return SharedFake


def part_fit(tmp):
    torch, nt = _child_imports()
    from nnx_tfm import fit as F
    FakeMetal = _fake_metal_cls(torch, nt)
    cfg = toy_cfg(NORMS[0][1], "pooled")
    data = _fit_data(torch)
    out = {}

    def conf(**kw):
        d = dict(batch_size=FIT_B, epochs=1, lr=1e-3, log_every=1, export=None, fused=True, compile=False)
        d.update(kw)
        return F.FitConfig(**d)

    def trainer(name, model, resume=False, **kw):
        return F.Trainer(model, _fit_loss, data, None, run_dir=os.path.join(tmp, name), config=conf(**kw), device="cpu",
                         resume=resume, echo=False)

    def fake(used, sha, seed=_S_INIT, **kw):
        torch.manual_seed(seed)
        return FakeMetal(cfg, used, sha, **kw)

    def res_of(name):
        return os.path.join(tmp, name, "results.json")

    def raised(fn, exc):
        """(error text for the checks, its stored copy: scrubbed before the cut), or (None, None)"""
        try:
            fn()
            return None, None
        except exc as e:
            return type(e).__name__ + ": " + str(e)[:200], type(e).__name__ + ": " + PT.scrub(str(e))[:200]

    # f1: a PyTorch arm and a Metal arm (stand-ins) at one seed differ in exactly the two backend fields
    rT = trainer("f1_T", fake("torch", None)).fit()
    rM = trainer("f1_M", fake("metal", FAKE_SHA)).fit()
    d1 = F.settings_diff(res_of("f1_T"), res_of("f1_M"))
    out["f1"] = {"diff": {k: list(v) for k, v in d1.items()},
                 "ok": sorted(d1) == ["block_backend_used", "tuning_sha256"]
                 and (rM["settings"]["block_backend_used"], rM["settings"]["tuning_sha256"]) == ("metal", FAKE_SHA)
                 and (rT["settings"]["block_backend_used"], rT["settings"]["tuning_sha256"]) == ("torch", None)}
    # f2: two PyTorch arms (TfmModel named "torch") with different init draws and FitConfig.seed: equal settings
    torch.manual_seed(_S_INIT)
    m_a = nt.TfmModel(copy.deepcopy(cfg), block_backend="torch")
    torch.manual_seed(_S_INIT + 1)
    m_b = nt.TfmModel(copy.deepcopy(cfg), block_backend="torch")
    ra = trainer("f2_a", m_a, seed=1).fit()
    trainer("f2_b", m_b, seed=2).fit()
    d2 = F.settings_diff(res_of("f2_a"), res_of("f2_b"))
    out["f2"] = {"diff": {k: list(v) for k, v in d2.items()}, "settings_backend": [ra["settings"]["block_backend_used"],
                                                                                   ra["settings"]["tuning_sha256"]]}
    out["f2"]["ok"] = d2 == {} and out["f2"]["settings_backend"] == ["torch", None]
    # f3: resume across backends without metal_shape: refused after the first forward, before backward and update
    trainer("f3", fake("torch", None)).fit(stop_at=2)
    ck = torch.load(os.path.join(tmp, "f3", "ckpt-last.pt"), map_location="cpu", weights_only=True)
    trM = trainer("f3", fake("metal", FAKE_SHA), resume=True)
    init_ok = trM.t == 2 and trM.settings["block_backend_used"] == "torch"       # the checkpoint's two values adopted
    e3, e3_rec = raised(trM.fit, F.SettingsMismatch)
    e3b, e3b_rec = raised(trM.fit, F.SettingsMismatch)        # FIX1 (V3-1): a second fit() on the same Trainer refuses again
    sd = trM.model.state_dict()
    steps = [v["step"] for v in trM.opt.state_dict()["state"].values()]
    steps_ck = [v["step"] for v in ck["opt"]["state"].values()]
    out["f3"] = {"error": e3_rec, "error_again": e3b_rec, "t_after": trM.t, "init_ok": init_ok,
                 "params_equal_ckpt": list(sd) == list(ck["model"]) and all(torch.equal(sd[k], ck["model"][k]) for k in sd),
                 "opt_steps_equal_ckpt": len(steps) == len(steps_ck) > 0 and all(torch.equal(a, b) for a, b in zip(steps, steps_ck)),
                 "phase_idle": F._PHASE[0] == "idle"}
    out["f3"]["ok"] = bool(e3 is not None and "block backends" in e3 and trM.t == 2 and init_ok
                           and e3b is not None and "block backends" in e3b
                           and out["f3"]["params_equal_ckpt"] and out["f3"]["opt_steps_equal_ckpt"] and out["f3"]["phase_idle"])
    trM.close()
    # f3_same (the control of f3): the same backend resumes and finishes
    trainer("f3s", fake("torch", None)).fit(stop_at=2)
    trS = trainer("f3s", fake("torch", None), resume=True)
    rS = trS.fit()
    out["f3_same"] = {"steps": rS["steps"], "status": rS["status"],
                      "backend": [rS["settings"]["block_backend_used"], rS["settings"]["tuning_sha256"]]}
    out["f3_same"]["ok"] = rS["steps"] == 3 and rS["status"] == "done" and out["f3_same"]["backend"] == ["torch", None]
    # f4: the same with metal_shape given to the resuming Trainer: refused in its constructor, after metal_prepare
    trainer("f4", fake("torch", None)).fit(stop_at=2)
    m4 = fake("metal", FAKE_SHA)
    e4, e4_rec = raised(lambda: trainer("f4", m4, resume=True, metal_shape=(5, FIT_K)), F.SettingsMismatch)
    out["f4"] = {"error": e4_rec, "prepared": [list(p) for p in m4.prepared]}
    out["f4"]["ok"] = bool(e4 is not None and "block_backend_used" in e4 and m4.prepared == [(FIT_B, 5, FIT_K, True)])
    # f5: metal_shape given and the first training forward runs another backend than prepared: FitError at the first step
    m5 = fake("metal", FAKE_SHA, after_forward=("torch", None))
    tr5 = trainer("f5", m5, metal_shape=(5, FIT_K))
    rec5 = (tr5.settings["block_backend_used"], tr5.settings["tuning_sha256"])
    try:
        tr5.fit()
        e5 = e5_rec = None
    except F.SettingsMismatch as e:
        e5 = "SettingsMismatch (wrong class): " + str(e)[:120]
        e5_rec = "SettingsMismatch (wrong class): " + PT.scrub(str(e))[:120]
    except F.FitError as e:
        e5 = "FitError: " + str(e)[:200]
        e5_rec = "FitError: " + PT.scrub(str(e))[:200]
    e5b, e5b_rec = raised(tr5.fit, F.FitError)                # FIX1 (V3-1): a second fit() on the same Trainer refuses again
    out["f5"] = {"error": e5_rec, "error_again": e5b_rec, "record_at_init": list(rec5), "t_after": tr5.t}
    out["f5"]["ok"] = bool(e5 is not None and e5.startswith("FitError: metal_shape") and rec5 == ("metal", FAKE_SHA)
                           and e5b is not None and e5b.startswith("FitError: metal_shape")
                           and tr5.t == 0 and m5.prepared == [(FIT_B, 5, FIT_K, True)])
    tr5.close()
    # f6: a module without block_backend_info (MlpModel): ("n/a", None) right after __init__
    mlp = nt.MlpModel({"format": "nnx-tfm", "version": 1, "kind": "mlp", "name": "t19mlp", "act": "relu", "inputs": {"x": 15},
                       "hidden": [8], "outputs": {"n": 5}})
    tr6 = F.Trainer(mlp, lambda m, b: F.cross_entropy(m(b["xc"]), b["y"]), data, None, run_dir=os.path.join(tmp, "f6"),
                    config=conf(), device="cpu", echo=False)
    out["f6"] = {"backend": [tr6.settings["block_backend_used"], tr6.settings["tuning_sha256"]]}
    out["f6"]["ok"] = out["f6"]["backend"] == ["n/a", None]
    tr6.close()
    # f7: a default TfmModel on the CPU: ("torch", None); fit imported nothing of nnx_tfm.metal (f1 .. f7 import none)
    torch.manual_seed(_S_INIT)
    r7 = trainer("f7", nt.TfmModel(copy.deepcopy(cfg))).fit()
    metal7 = _metal_modules()
    out["f7"] = {"backend": [r7["settings"]["block_backend_used"], r7["settings"]["tuning_sha256"]], "metal_modules": metal7,
                 "metal_rec": r7.get("metal", "absent")}
    out["f7"]["ok"] = out["f7"]["backend"] == ["torch", None] and metal7 == [] and r7.get("metal", "absent") is None
    # f8: the tuner's cache for metal_tuning "cached" / "tune" (imports the tune module on the CPU; nothing plans)
    import importlib
    TU = importlib.import_module("nnx_tfm.metal.tune")
    prev = TU.configure()
    TU.configure(**prev)
    try:
        def tmodel():
            return nt.TfmModel(copy.deepcopy(cfg), block_backend="torch", metal_tuning="cached")
        tr8 = trainer("f8_i", tmodel())
        p_i = os.path.join(tmp, "f8_i", "metal-tune.json")
        c_i = dict(TU._CONF)
        i = {"cache": c_i["cache"] == p_i, "source": (tr8.metal_rec or {}).get("source"), "no_file": not os.path.exists(p_i)}
        i["ok"] = i["cache"] and i["source"] == "run dir" and i["no_file"]
        tr8.close()
        tr8b = trainer("f8_iii", tmodel())
        p_iii = os.path.join(tmp, "f8_iii", "metal-tune.json")
        iii = {"cache": TU._CONF["cache"] == p_iii, "source": (tr8b.metal_rec or {}).get("source")}
        iii["ok"] = iii["cache"] and iii["source"] == "run dir"
        tr8b.close()
        caller = os.path.join(tmp, "caller.json")
        TU.configure(cache=caller, budget_s=7)
        tr8c = trainer("f8_ii", tmodel())
        ii = {"cache": TU._CONF["cache"] == caller, "budget_s": TU._CONF["budget_s"], "source": (tr8c.metal_rec or {}).get("source"),
              "results_metal": tr8c.results("probe").get("metal")}
        ii["ok"] = ii["cache"] and ii["budget_s"] == 7 and ii["source"] == "caller's tune.configure"
        tr8c.close()
        out["f8"] = {"i": i, "ii": ii, "iii": iii, "ok": i["ok"] and ii["ok"] and iii["ok"]}
    finally:
        TU.configure(**prev)
    # f9: the version, the field list, metal_shape through to_dict / from_dict, a bad metal_shape refused
    ms = F.FitConfig(metal_shape=(22, 1)).to_dict()
    ms["metal_shape"] = list(ms["metal_shape"])
    bad, bad_rec = raised(lambda: trainer("f9_bad", nt.TfmModel(copy.deepcopy(cfg), block_backend="torch"), metal_shape=(0, 1)), F.FitError)
    out["f9"] = {"fit_version": F.FIT_VERSION, "compared_tail": list(F.SETTINGS_COMPARED[-2:]),
                 "from_dict": list(F.FitConfig.from_dict(ms).metal_shape), "bad_refused": bad_rec,
                 "run_only": "metal_shape" in F._RUN_ONLY}
    out["f9"]["ok"] = (F.FIT_VERSION == "1.3.0" and F.SETTINGS_COMPARED[-2:] == ("block_backend_used", "tuning_sha256")
                       and F.FitConfig.from_dict(ms).metal_shape == (22, 1) and bad is not None and "metal_shape" in bad
                       and out["f9"]["run_only"])
    # f10 (FIX1, V3-3; F-5): the record is read once, after the first training forward, never after a validation
    SF = _shared_fake_cls(torch, nt)
    tr10 = F.Trainer(SF(cfg, "f10"), _fit_loss, data, data, run_dir=os.path.join(tmp, "f10"),
                     config=conf(val_every=1, ema_decay=0.9), device="cpu", echo=False)
    r10 = tr10.fit()
    recs10 = {"results": F.load_settings(res_of("f10")), "ckpt": F.load_settings(os.path.join(tmp, "f10", "ckpt-last.pt")),
              "best": F.load_settings(os.path.join(tmp, "f10", "best.pt"))}
    out["f10"] = {"records": {k: [v.get("block_backend_used"), v.get("tuning_sha256")] for k, v in recs10.items()},
                  "validations": len(tr10.val_history), "val_which": tr10.val_which, "eval_forwards": SF.EVALS[0],
                  "status": r10["status"]}
    out["f10"]["ok"] = (all(v == ["metal", FAKE_SHA] for v in out["f10"]["records"].values()) and len(tr10.val_history) == 3
                        and tr10.val_which == "ema" and SF.EVALS[0] > 0 and r10["status"] == "done")
    tr10.close()

    def finished(r, mx, prepared):
        return {"status": r["status"], "steps": r["steps"], "prepared": [list(p) for p in mx],
                "backend": [r["settings"]["block_backend_used"], r["settings"]["tuning_sha256"]],
                "ok": bool(r["status"] == "done" and r["steps"] == 3 and [tuple(p) for p in mx] == prepared
                           and [r["settings"]["block_backend_used"], r["settings"]["tuning_sha256"]] == ["metal", FAKE_SHA])}
    once = [(FIT_B, 5, FIT_K, True)]
    # f11 (FIX1, V3-4; O-7): metal_shape is run-only: the same backend, a resume that adds it and one that drops it, both finish
    out["f11"] = {}
    for name, kw0, kw1 in (("adds", {}, {"metal_shape": (5, FIT_K)}), ("drops", {"metal_shape": (5, FIT_K)}, {})):
        m0, m1 = fake("metal", FAKE_SHA), fake("metal", FAKE_SHA)
        try:
            trainer("f11_" + name, m0, **kw0).fit(stop_at=2)
            out["f11"][name] = finished(trainer("f11_" + name, m1, resume=True, **kw1).fit(), m0.prepared + m1.prepared, once)
        except F.FitError as e:
            out["f11"][name] = {"error": type(e).__name__ + ": " + PT.scrub(str(e))[:200], "ok": False}
    out["f11"]["ok"] = out["f11"]["adds"]["ok"] and out["f11"]["drops"]["ok"]
    # f12 (FIX1, V3-5; design 4.1 (c)): a first training forward that ran no block (info "used" None) records ("n/a", None)
    r12 = trainer("f12", fake(None, None)).fit()
    out["f12"] = {"backend": [r12["settings"]["block_backend_used"], r12["settings"]["tuning_sha256"]], "status": r12["status"]}
    out["f12"]["ok"] = out["f12"]["backend"] == ["n/a", None] and r12["status"] == "done"
    # f13 (FIX1, V3-6): a checkpoint saved before any forward (stop_at 0) records (None, None): resumed with metal_shape and
    # without, both finish with the backend of their own first forward
    out["f13"] = {}
    for name, kw, prep in (("with_metal_shape", {"metal_shape": (5, FIT_K)}, once), ("without", {}, [])):
        trainer("f13_" + name, fake("metal", FAKE_SHA)).fit(stop_at=0)
        ckr = F.load_settings(os.path.join(tmp, "f13_" + name, "ckpt-last.pt"))
        mx = fake("metal", FAKE_SHA)
        try:
            rec = finished(trainer("f13_" + name, mx, resume=True, **kw).fit(), mx.prepared, prep)
        except F.FitError as e:
            rec = {"error": type(e).__name__ + ": " + PT.scrub(str(e))[:200], "ok": False}
        rec["ckpt_record"] = [ckr.get("block_backend_used"), ckr.get("tuning_sha256")]
        rec["ok"] = bool(rec["ok"] and rec["ckpt_record"] == [None, None])
        out["f13"][name] = rec
    out["f13"]["ok"] = all(out["f13"][n]["ok"] for n in ("with_metal_shape", "without"))
    out["ok"] = all(out[k]["ok"] for k in ("f1", "f2", "f3", "f3_same", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
                                           "f13"))
    return out


# ------------------------------------------------------------------------------------------------ part mech (FIX1)
MECH_TUNING_OTHER = '{"ln_mm": {"reg_form": false}}'     # a valid NNX_METAL_TUNING other than the empty one


def _mech_install(NM, MTP):
    """FIX1 (V2-1, V2-2, V2-4): model.py's device test FAKED (while st["fake"] is on, TfmModel.parameters yields stand-ins
    whose device.type is "mps"; the tensors stay on the CPU), the fragment-layout probe a counting stub (the real one launches
    an MPS kernel), plan._AVAIL [True]; register_model and TfmModel._default_sync counted. In a child process only."""
    import types
    st = {"fake": False, "frag": [], "reg": [], "sync": []}
    MTP._AVAIL[:] = [True]
    MTP.frag_layout_ok = lambda: (st["frag"].append(1), (True, ""))[1]
    orig_reg, orig_params, orig_sync = MTP.register_model, NM.TfmModel.parameters, NM.TfmModel._default_sync
    on_mps = types.SimpleNamespace(device=types.SimpleNamespace(type="mps"))

    def reg(shape, req, tun, rs):
        tok = orig_reg(shape, req, tun, rs)
        st["reg"].append(req)
        return tok

    def params(self, recurse=True):
        for p in orig_params(self, recurse):
            yield on_mps if st["fake"] else p

    def sync(self):
        st["sync"].append(1)
        return orig_sync(self)
    MTP.register_model = reg
    NM.TfmModel.parameters = params
    NM.TfmModel._default_sync = sync
    return st


def _set_env(**kv):
    for k, v in kv.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def part_mech(tmp):
    import warnings
    torch, nt = _child_imports()
    from nnx_tfm import model as NM
    from nnx_tfm.metal import plan as MTP
    st = _mech_install(NM, MTP)
    cfg = toy_cfg(NORMS[0][1], "pooled")
    _set_env(NNX_METAL_TUNING=None, NNX_METAL_DISABLE=None)

    def n():
        return {"reg": len(st["reg"]), "frag": len(st["frag"]), "sync": len(st["sync"])}

    def info4(m):
        i = m.block_backend_info()
        return {k: i.get(k) for k in ("requested", "default", "used", "reason")}
    c = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m = nt.TfmModel(copy.deepcopy(cfg))
        c["construct_cpu"] = {"token_none": m._metal_token is None, **n()}
        c["construct_cpu"]["ok"] = m._metal_token is None and n()["reg"] == 0 and n()["frag"] == 0
        st["fake"] = True                                   # every parameter "on MPS", no _apply yet (S4-9 (7))
        why = str(info4(m)["reason"] or "")
        c["no_apply"] = {"token_none": m._metal_token is None, "reason": why,
                         "ok": m._metal_token is None and why.startswith("not registered:") and "model.to" in why
                         and n()["reg"] == 0}
        m.to("cpu")                                         # an _apply: the default registers here (eagerly) and probes (O-3)
        tok1 = m._metal_token
        live = MTP.model_info(tok1) if tok1 else {}
        c["register"] = {"token_set": tok1 is not None, "reg": list(st["reg"]), "probes": len(st["frag"]), "info": info4(m),
                         "plan_requested": live.get("requested")}
        c["register"]["ok"] = bool(tok1 is not None and st["reg"] == ["default"] and len(st["frag"]) == 1
                                   and live.get("requested") == "default" and info4(m)["requested"] == "default"
                                   and info4(m)["default"] == "auto")
        b = n()
        m.float()
        c["second_apply"] = {"same_token": m._metal_token == tok1,
                             "ok": m._metal_token == tok1 and n()["reg"] == b["reg"] and n()["frag"] == b["frag"]}
        _set_env(NNX_METAL_TUNING=MECH_TUNING_OTHER)        # O-17: a copy keeps the token, the environment is not read again
        b = n()
        cps = {"deepcopy": copy.deepcopy(m), "copy": copy.copy(m), "whole_save_load": _whole_copy(torch, m)}
        same = {k: v._metal_token == tok1 for k, v in cps.items()}
        c["copies"] = {"same_token": same, "registrations": n()["reg"] - b["reg"],
                       "ok": all(same.values()) and n()["reg"] == b["reg"]}
        _set_env(NNX_METAL_TUNING=None)
        b = n()                                             # forward, backward, eval, compile: nothing registers (S4-3 (a))
        xc, xk = torch.randn(B_TEST, 15, requires_grad=True), torch.randn(B_TEST, K_TEST, 3)
        m(xc, xk).cand.sum().backward()
        m.eval()
        with torch.no_grad():
            ye = m(xc.detach(), xk).cand
        torch._dynamo.reset()
        try:
            yc = torch.compile(m, backend="eager", fullgraph=True, dynamic=False)(xc.detach(), xk).cand
            comp = {"ok": True, "equal_eager": bool(torch.equal(yc, ye))}
        except Exception as e:  # noqa: BLE001
            comp = {"ok": False, "error": f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"}
        m.train()
        c["forward"] = {"calls_during": {k: n()[k] - b[k] for k in b}, "compile": comp, "info": info4(m)}
        c["forward"]["ok"] = bool(c["forward"]["calls_during"] == {"reg": 0, "frag": 0, "sync": 0}
                                  and comp.get("equal_eager") is True and info4(m)["used"] == "torch"
                                  and info4(m)["reason"] == "device: cpu" and info4(m)["requested"] == "default")
        st["fake"] = False                                  # off MPS: no token; back: the same token
        m.to("cpu")
        c["off"] = {"token_none": m._metal_token is None, "info": info4(m)}
        c["off"]["ok"] = m._metal_token is None and info4(m)["reason"] == "device: cpu"
        st["fake"] = True
        m.to("cpu")
        c["back"] = {"same_token": m._metal_token == tok1, "ok": m._metal_token == tok1}
        _set_env(NNX_METAL_DISABLE="1")                     # V2-1: registered, but no probe (as a named "auto")
        b = n()
        md = nt.TfmModel(copy.deepcopy(cfg))                # every parameter "on MPS" at construction: registered in __init__
        dis = MTP.model_info(md._metal_token)["env"]["NNX_METAL_DISABLE"] if md._metal_token else None
        c["disable"] = {"token_set": md._metal_token is not None, "env_disable": dis, "registrations": n()["reg"] - b["reg"],
                        "probes": n()["frag"] - b["frag"]}
        c["disable"]["ok"] = bool(md._metal_token is not None and dis is True and n()["reg"] - b["reg"] == 1
                                  and n()["frag"] == b["frag"])
        _set_env(NNX_METAL_DISABLE=None)
        MTP._AVAIL[:] = [False]                             # no Metal: registered, no probe
        b = n()
        mu = nt.TfmModel(copy.deepcopy(cfg))
        c["unavailable"] = {"token_set": mu._metal_token is not None, "registrations": n()["reg"] - b["reg"],
                            "probes": n()["frag"] - b["frag"]}
        c["unavailable"]["ok"] = mu._metal_token is not None and n()["reg"] - b["reg"] == 1 and n()["frag"] == b["frag"]
        MTP._AVAIL[:] = [True]
        st["fake"] = False                                  # O-6 and V2-2: a malformed NNX_METAL_TUNING raises at registration
        mb = nt.TfmModel(copy.deepcopy(cfg))
        _set_env(NNX_METAL_TUNING="{bad")
        st["fake"] = True
        reg0 = n()["reg"]                                   # RC1D-1: register_model returns nothing until the variable is fixed
        try:
            mb.to("cpu")
            err = None
        except Exception as e:  # noqa: BLE001
            err = type(e).__name__
        why = str(info4(mb)["reason"] or "")
        tok_err = mb._metal_token
        st["fake"] = False                                  # RC-1 (ii): a deep copy made off MPS after the raise drops the reason
        mc = copy.deepcopy(mb)
        st["fake"] = True
        why_copy = str(info4(mc)["reason"] or "")
        why_src_copy = str(info4(mb)["reason"] or "")       # RC1D-2: the copy dropped its own reason, not mb's
        st["fake"] = False                                  # RC-1 (i): off MPS before the fix gives "device: cpu"; "on MPS" again
        mb.to("cpu")                                        # with no _apply, the stored reason is gone (S4-9 (7)'s reason)
        why_off_raise = info4(mb)["reason"]
        st["fake"] = True
        why_mps_raise = str(info4(mb)["reason"] or "")
        reg_before_fix = n()["reg"] - reg0
        _set_env(NNX_METAL_TUNING=None)
        mb.to("cpu")                                        # fixed, moved again: registered, the stored reason gone
        why_fixed, tok_fixed = str(info4(mb)["reason"] or ""), mb._metal_token
        reg_after_fix = n()["reg"] - reg0
        st["fake"] = False
        mb.to("cpu")
        why_off = info4(mb)["reason"]
        st["fake"] = True                                   # RC-1 (b): "on MPS" again with no _apply: the stored reason is gone
        why_again = str(info4(mb)["reason"] or "")
        st["fake"] = False
        not_moved = "not registered: every parameter is on MPS but the model was not moved as a whole"     # S4-9 (7)
        raised = "not registered: the registration raised JSONDecodeError"
        c["bad_env"] = {"raised": err, "token_none": tok_err is None, "reason": why, "reason_copy_off": why_copy,
                        "reason_src_after_copy": why_src_copy, "reason_off_after_raise": why_off_raise,
                        "reason_mps_after_raise": why_mps_raise, "registrations_before_fix": reg_before_fix,
                        "token_after_fix": tok_fixed is not None, "reason_after_fix": why_fixed,
                        "registrations_after_fix": reg_after_fix, "reason_off": why_off, "reason_mps_again": why_again}
        c["bad_env"]["ok"] = bool(err == "JSONDecodeError"             # RC-1 (a): the registration's own error (O-6)
                                  and tok_err is None and reg_before_fix == 0 and reg_after_fix == 1       # RC1D-1
                                  and why.startswith(raised)                                               # RC-1 (iii)
                                  and "model.to" in why and why_copy.startswith(not_moved)
                                  and why_src_copy.startswith(raised)                                      # RC1D-2
                                  and why_off_raise == "device: cpu" and why_mps_raise.startswith(not_moved)
                                  and tok_fixed is not None and not why_fixed.startswith("not registered")
                                  and why_off == "device: cpu" and why_again.startswith(not_moved))
        st["fake"] = True                                   # S4-3 (c): loaded whole in a FRESH process: registered there
        m.to("cpu")
        pt = os.path.join(tmp, "mech_default.pt")
        torch.save(m, pt)
        jf = os.path.join(tmp, "mech_fresh.json")
        try:
            pr = subprocess.run([sys.executable, "-I", "-B", os.path.abspath(__file__), "--child", "mech_fresh", "--json", jf],
                                env=dict(os.environ, T19_MECH_PT=pt, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True,
                                timeout=CHILD_TIMEOUT_S)
            with open(jf) as fh:
                fr = json.load(fh)
            fr["rc"] = pr.returncode
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            fr = {"ok": False, "error": f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"}
        c["fresh_load"] = fr
        c["fresh_load"]["ok"] = bool(fr.get("ok")) and fr.get("rc") == 0
        warns = _nnx_warnings(rec)
    nnx = [w for w in warns if w.startswith("nnx_tfm")]
    return {"ok": all(v["ok"] for v in c.values()) and not nnx, "cases": c, "nnx_warnings": nnx, "other_warnings": len(warns) - len(nnx)}


def part_mech_fresh(tmp):
    """Helper of part mech (not a part): a fresh process loads the whole default model with the device test faked."""
    torch, nt = _child_imports()
    from nnx_tfm import model as NM
    from nnx_tfm.metal import plan as MTP
    st = _mech_install(NM, MTP)
    st["fake"] = True
    with torch.serialization.safe_globals(_safe_globals(torch)):
        m = torch.load(os.environ["T19_MECH_PT"], weights_only=True)
    tok = m._metal_token
    r = {"reg": list(st["reg"]), "token_set": tok is not None, "registered_here": bool(tok and MTP.model_info(tok)),
         "probes": len(st["frag"]), "info_requested": m.block_backend_info().get("requested")}
    r["ok"] = bool(r["reg"] == ["default"] and r["token_set"] and r["registered_here"] and r["probes"] == 1
                   and r["info_requested"] == "default")
    return r


def _err(fn):
    """(error text for the checks, its stored copy: scrubbed before the cut), or (None, None)"""
    try:
        fn()
        return None, None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:200]}", f"{type(e).__name__}: {PT.scrub(str(e))[:200]}"


def part_extra(tmp):
    """S4-22 (4): RMSNorm.set_extra_state (step 2b's code) with states on the CPU; run_all's only caller of it."""
    torch, nt = _child_imports()
    from nnx_tfm import model as NM
    refused_prefix = "RuntimeError: RMSNorm.load_state_dict"
    out = {}
    for name, norm in NORMS[1:]:                            # rmsnorm, rmsnorm_bias
        rn = NM.RMSNorm(8, 1e-5, bool(norm.get("bias", False)))
        want = rn.get_extra_state()
        other_bias = want.clone()
        other_bias[1] = 1 - other_bias[1]
        other_kind = want.clone()
        other_kind[0] = NM.NORM_KINDS.index("layernorm")
        taken = {"int64": want.clone(), "float32": want.to(torch.float32), "float64": want.to(torch.float64)}
        refused = {"other_bias_int64": other_bias, "other_bias_float32": other_bias.to(torch.float32),
                   "other_kind": other_kind, "wrong_shape": torch.cat([want, want[:1]]),
                   "complex": want.to(torch.complex64), "non_tensor": want.tolist()}
        taken_e = {k: _err(lambda s=s: rn.set_extra_state(s)) for k, s in taken.items()}
        refused_e = {k: _err(lambda s=s: rn.set_extra_state(s)) for k, s in refused.items()}
        r = {"want": want.tolist(), "taken": {k: v[1] for k, v in taken_e.items()},
             "refused": {k: v[1] for k, v in refused_e.items()}}   # the stored copies; the checks below read the raw texts (v[0])
        cfg = toy_cfg(norm, "pooled")
        sd = nt.TfmModel(copy.deepcopy(cfg), block_backend="torch").state_dict()
        keys = sorted(k for k in sd if k.endswith("_extra_state"))
        bad = dict(sd)
        if keys:
            bad[keys[0]] = other_bias
        r["extra_keys"] = len(keys)
        whole_e = {"as_is": _err(lambda: nt.TfmModel(copy.deepcopy(cfg), block_backend="torch").load_state_dict(sd)),
                   "float64": _err(lambda: nt.TfmModel(copy.deepcopy(cfg), block_backend="torch").load_state_dict(
                       {k: v.to(torch.float64) for k, v in sd.items()})),
                   "other_bias": _err(lambda: nt.TfmModel(copy.deepcopy(cfg), block_backend="torch").load_state_dict(bad))}
        r["whole"] = {k: v[1] for k, v in whole_e.items()}
        r["ok"] = bool(all(v[0] is None for v in taken_e.values())
                       and all(str(v[0] or "").startswith(refused_prefix) for v in refused_e.values())
                       and keys and whole_e["as_is"][0] is None and whole_e["float64"][0] is None
                       and str(whole_e["other_bias"][0] or "").startswith(refused_prefix))
        out[name] = r
    out["ok"] = all(out[n]["ok"] for n, _ in NORMS[1:])
    return out


CHILD = {"b1": part_b1, "b1t": part_b1t, "named": part_named, "plan": part_plan, "fit": part_fit, "mech": part_mech,
         "mech_fresh": part_mech_fresh, "extra": part_extra}


def child(part, json_path):
    tmp = os.path.join(os.path.dirname(json_path), part)
    os.makedirs(tmp, exist_ok=True)
    t0 = time.time()
    try:
        rec = CHILD[part](tmp)
    except Exception:  # noqa: BLE001
        import traceback
        rec = {"ok": False, "error": PT.scrub(traceback.format_exc())[-2000:]}   # scrubbed before the cut
    import torch
    rec["seconds"] = round(time.time() - t0, 1)
    rec["torch"] = torch.__version__
    with open(json_path, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    return 0 if rec.get("ok") else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default=",".join(PARTS))
    ap.add_argument("--child", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.child:
        return child(a.child, a.json)
    parts = [p for p in a.part.split(",") if p]
    bad = [p for p in parts if p not in PARTS]
    if bad:
        ap.error(f"unknown part(s) {bad}; known: {list(PARTS)}")
    t0 = time.time()
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    res = {"parts": {}}
    for p in parts:
        jp = os.path.join(TMP, p + ".json")
        try:
            pr = subprocess.run([sys.executable, "-I", "-B", os.path.abspath(__file__), "--child", p, "--json", jp], env=env,
                                capture_output=True, text=True, timeout=CHILD_TIMEOUT_S)
            rc, tail = pr.returncode, PT.scrub(pr.stderr or "")[-1500:]   # the child's stderr, scrubbed before the cut
        except subprocess.TimeoutExpired:
            rc, tail = None, f"timeout {CHILD_TIMEOUT_S} s"
        try:
            with open(jp) as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            rec = {"ok": False, "error": "no child result", "stderr": tail}
        rec["rc"] = rc
        rec["ok"] = bool(rec.get("ok")) and rc == 0
        res["parts"][p] = rec
        res.setdefault("torch", rec.get("torch"))
        print(p, json.dumps({"ok": rec["ok"], "seconds": rec.get("seconds")}), flush=True)
    res["pass"] = all(r["ok"] for r in res["parts"].values()) and len(res["parts"]) == len(parts) > 0
    res["seconds"] = round(time.time() - t0, 1)
    PT.write_json(OUT, res, default=str)   # paths the library records (part fit's tune_cache) are scrubbed here
    print(json.dumps({"pass": res["pass"], "parts": {k: v["ok"] for k, v in res["parts"].items()}, "seconds": res["seconds"]}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
