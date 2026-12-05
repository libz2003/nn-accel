"""T19M (1.5.0, step 4 part 4b: the default block backend on MPS; runs/metal-tfm/step4/decisions.md S4-3 B2, B3, S4-9 (5),
(7), S4-16 (3); design runs/metal-tfm/step4/b/design_4b.md item 7.1). Run by the main session only (MPS); outside run_all (O-15).
The model: --cfg FILE (an nnx-tfm "tfm" config in JSON with a pooled candidate head; the input widths, the number of context
tokens C and the head's outputs are read from it) and --k N (candidates per row at run time); metal_shape = (C, k). Without
--cfg: the in-repository P block (t15_common grid P at C 22, layers 3, a pooled head of 126 outputs). LayerNorm = the config's
own norm block (it must be a LayerNorm); RMSNorm = the same config with its norm block {"kind": "rmsnorm", "eps": 1e-5}.
Loss: fit.cross_entropy(model(xc, xk).cand[:, 0, :], y); data: one seeded draw of 1024 rows; batch 1024.
  fit_ln, fit_rms  (B2's core) three arms, each in a fresh process, from one init (built on the CPU, named "torch"): A the
                   default, B the default with FitConfig.metal_shape = (C, k), C named "auto"; fit's Trainer with device mps and
                   compile on, one step. Pass: graphs 1 and no graph break, used "metal", the settings record ("metal", a 64-hex
                   tuning_sha256) in A, B, C; requested "default" in A and B, "auto" in C; loss(A) == loss(C) and loss(B) ==
                   loss(C) bit for bit; no nnx warning in A or B.
  compile2         per norm: a default model on MPS, eval, torch.compile with default settings, called at B 64 and B 37; the
                   compiled and the eager outputs each within T15's sec. 7 rule (TC.rule against the float64 reference, baselines
                   torch CPU / MPS float32); used "metal".
  saveload         per norm: a default model on MPS saved whole (torch.save) in one process, loaded in a FRESH process with
                   torch.load(weights_only=True) inside torch.serialization.safe_globals(SAFE_GLOBALS) (the project's rule, S4-16
                   (3)); its output equals the saved one bit for bit, used "metal", requested "default", and nnx_tfm.metal.plan
                   was not imported before the load (the load registered it).
  dropout          per norm: dropout 0.1 in training: the default falls back without an nnx warning (used "torch", reason
                   "dropout..."); the same named "auto" gives exactly one nnx warning.
  named            per norm: block_backend="torch" on MPS: info {requested "torch", used "torch", reason None}, no token.
  move             per norm: the default on MPS (token, used "metal"); .to("cpu"): no token, info "device: cpu", the CPU outputs
                   of a "torch" model with its state dict bit for bit; .to("mps") again: the same token, used "metal"; a deep copy
                   keeps the token although NNX_METAL_TUNING changed in between (O-17; FIX1); the fragment-layout probe has
                   run right after the first registering move, before any forward (O-3; FIX1). S4-9 (7): a default model whose
                   parameters all reached MPS without a whole-model move (load_state_dict(assign=True); sub-modules moved one
                   by one) has no token, and block_backend_info() gives a
                   reason that starts "not registered:" and names model.to (the information call only, no forward).
  state_mps        (S4-21 (2)) LayerNorm and RMSNorm with the bias off and on, models named "torch": a state dict moved whole
                   to MPS, and the same state saved and read back with torch.load(map_location="mps", weights_only=True), each
                   loads strictly into a fresh model on the CPU and on MPS (the loaded state equal to the source bit for bit,
                   the CPU outputs too); RMSNorm: its extra state as float32 on MPS loads, and three wrong extra states on
                   MPS are refused ("RMSNorm.load_state_dict"): the other bias setting as int64 and as float32, the other
                   norm kind (S4-22 (5)); no nnx warning.
  settings         (B3's MPS part) LayerNorm, fit_ln's init and data, 2 steps (epochs 2): settings_diff of a "torch" and a
                   default arm is exactly {block_backend_used, tuning_sha256} with ("torch", None) / ("metal", 64-hex); a
                   "torch" run stopped at step 1, resumed with a default model: SettingsMismatch from fit(); resumed with a
                   default model and metal_shape: SettingsMismatch from the constructor.
Every part runs its model work in fresh child processes (python -B this file --child NAME ...; timeout 900 s); the parent stays
on the CPU. Warnings are recorded around every model action; an nnx warning is one whose text starts with "nnx_tfm".
Usage: python -B tests/t19_default_mps.py --out DIR [--part fit_ln,fit_rms,compile2,saveload,dropout,named,move,state_mps,
       settings] [--cfg FILE --k N]
DIR is refused inside the repository; this run's files go to DIR/run-<time>/, the result to DIR/t19_default_mps.json
{"pass", "parts", "seconds", "torch", "model", "run_dir"}. Exit 0 pass, 1 fail, 77 skipped (SKIP_MPS set or no MPS device;
writes the skip record {"test", "skipped": true, "pass": null, "reason", "needs", "made"} there; since 2026-12-04, before: exit
2 and {"skipped": ...}), 3 refused (bad arguments, DIR inside the repository, a config without a pooled candidate head)."""

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                  # train/
REPO = os.path.dirname(ROOT)                  # the repository (nn-accel)
sys.path.insert(0, os.path.join(REPO, "common", "tests", "lib"))
import portable as PT  # noqa: E402  (the skip record)
OUT_NAME = "t19_default_mps.json"
PARTS = ("fit_ln", "fit_rms", "compile2", "saveload", "dropout", "named", "move", "state_mps", "settings")
NORMS = ("ln", "rms")
RMS_NORM = {"kind": "rmsnorm", "eps": 1e-5}
CHILD_TIMEOUT_S = 900
N_ROWS, BATCH = 1024, 1024
_S_INIT = 523117          # the init draws of a model (the same for every arm of a part)
_S_DATA = 523121          # the training rows
_S_X = 523127             # the inputs of the forward-only parts
HEX64 = re.compile(r"[0-9a-f]{64}")


class _Parser(argparse.ArgumentParser):
    def error(self, message):            # exit 3 (refused), not argparse's 2
        self.print_usage(sys.stderr)
        sys.stderr.write(f"REFUSED: {message}\n")
        sys.exit(3)


class Refused(Exception):
    pass


# ------------------------------------------------------------------------------------------------ the model and its data
def model_spec(cfg_file, k):
    """(cfg, geometry, source record). Refuses (Refused) a config without a pooled candidate head or k < 1."""
    if k < 1:
        raise Refused(f"--k must be >= 1, got {k}")
    if cfg_file:
        p = os.path.abspath(cfg_file)
        with open(p, "rb") as fh:
            raw = fh.read()
        cfg = json.loads(raw)
        src = {"cfg": p, "cfg_sha256": hashlib.sha256(raw).hexdigest()}
    else:
        sys.path.insert(0, HERE)
        import t15_common as TC
        cfg = TC.model_cfg(TC.GRID_BY_NAME["P"], 22, layers=3, n_cand=126)
        src = {"cfg": "in-repository P block (t15_common grid P, C 22, layers 3, a pooled head of 126 outputs)"}
    if not isinstance(cfg, dict) or cfg.get("kind") != "tfm":
        raise Refused("the config is not an nnx-tfm 'tfm' config")
    head = (cfg.get("outputs") or {}).get("cand")
    toks = cfg.get("tokens") or {}
    ins = cfg.get("inputs") or {}
    if not (isinstance(head, dict) and head.get("pooled") is True and "cand" in toks and "ctx" in ins and "cand" in ins
            and isinstance(toks.get("ctx"), list) and toks["ctx"]):
        raise Refused("the config needs a pooled candidate head, a candidate token and context tokens")
    kind = (cfg.get("norm") or {}).get("kind", "layernorm")
    if kind != "layernorm":
        raise Refused(f"the config's own norm block must be a LayerNorm (its RMSNorm twin is made here), got {kind!r}")
    geo = {"C": len(toks["ctx"]), "K": int(k), "ctx_w": int(ins["ctx"]), "cand_w": int(ins["cand"]), "n_out": int(head["n"])}
    src.update(geo=geo, metal_shape=[geo["C"], geo["K"]], d=cfg.get("d"), layers=cfg.get("layers"))
    return cfg, geo, src


def norm_cfg(cfg, norm):
    c = copy.deepcopy(cfg)
    if norm == "rms":
        c["norm"] = dict(RMS_NORM)
    return c


def make_data(torch, geo, n=N_ROWS):
    g = torch.Generator().manual_seed(_S_DATA)
    xc = torch.randn(n, geo["ctx_w"], generator=g)
    xk = torch.randn(n, geo["K"], geo["cand_w"], generator=g)
    y = torch.randint(0, geo["n_out"], (n,), generator=g)
    return {"xc": xc, "xk": xk, "y": y}


def make_x(torch, geo, B, g):
    return torch.randn(B, geo["ctx_w"], generator=g), torch.randn(B, geo["K"], geo["cand_w"], generator=g)


def loss_fn(model, b):
    from nnx_tfm import fit as F
    return F.cross_entropy(model(b["xc"], b["xk"]).cand[:, 0, :], b["y"])


def safe_globals(torch):
    """The classes a whole pickled TfmModel needs under torch.load(weights_only=True) (S4-16 (3); the list of t19_default.py)."""
    from nnx_tfm import model as NM
    return [NM.TfmModel, NM._Block, NM.RMSNorm, torch.nn.ModuleList, torch.nn.Dropout, torch.nn.Linear, torch.nn.LayerNorm]


# ------------------------------------------------------------------------------------------------ child helpers
def _child_imports():
    for p in (HERE, os.path.join(ROOT, "python")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    import nnx_tfm as nt
    return torch, nt


def _nnx(rec, n0=0):
    return [str(w.message) for w in rec[n0:] if str(w.message).startswith("nnx_tfm")]


def _all_warnings(rec):
    return [f"{w.category.__name__}: {PT.scrub(str(w.message))[:200]}" for w in rec]   # scrubbed before the cut


def _params_sha(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _same(torch, a, b):
    if a is None or b is None:
        return a is None and b is None
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))


def _train_step(torch, m, xc, xk, g):
    out = m(xc, xk)
    w = torch.randn(out.cand.shape, generator=g).to(out.cand.device)
    (out.cand * w).sum().backward()
    return out


def _info3(info):
    return {k: info.get(k) for k in ("requested", "used", "reason")}


def _init_path(run, norm):
    return os.path.join(run, f"fit_{norm}", "init.pt")


def make_init(torch, nt, cfg, geo, run, norm):
    """The init of a fit part: a model named "torch" built on the CPU after a seed, its state dict and the rows (weights_only
    loadable). Written by the parent (CPU only)."""
    p = _init_path(run, norm)
    if os.path.exists(p):
        return p
    os.makedirs(os.path.dirname(p), exist_ok=True)
    torch.manual_seed(_S_INIT)
    m = nt.TfmModel(norm_cfg(cfg, norm), block_backend="torch")
    torch.save({"state": m.state_dict(), **make_data(torch, geo)}, p)
    return p


# ------------------------------------------------------------------------------------------------ children
def child_fit_arm(a, cfg, geo):
    import warnings
    torch, nt = _child_imports()
    from nnx_tfm import fit as F
    init = torch.load(_init_path(a.run, a.norm), weights_only=True)
    data = {k: init[k] for k in ("xc", "xk", "y")}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        c = norm_cfg(cfg, a.norm)
        m = nt.TfmModel(c, block_backend="auto") if a.arm == "C" else nt.TfmModel(c)
        m.load_state_dict(init["state"])
        kw = {"metal_shape": (geo["C"], geo["K"])} if a.arm == "B" else {}
        fc = F.FitConfig(batch_size=BATCH, epochs=1, lr=1e-3, weight_decay=0.05, ema_decay=0.99, compile=True, log_every=1,
                         export=None, **kw)
        tr = F.Trainer(m, loss_fn, data, None, run_dir=os.path.join(a.run, f"fit_{a.norm}", a.arm), config=fc, device="mps",
                       echo=False)
        res = tr.fit()
        info = tr.model.block_backend_info()
        tr.close()
    comp = res.get("compile") or {}
    loss = res["history"][0]["loss"] if res.get("history") else None
    return {"loss_hex": float(loss).hex() if loss is not None else None, "steps": res.get("steps"),
            "graphs": comp.get("graphs"), "graph_breaks": comp.get("graph_breaks"),
            "settings": [res["settings"].get("block_backend_used"), res["settings"].get("tuning_sha256")],
            "info": _info3(info), "nnx_warnings": _nnx(rec), "warnings": _all_warnings(rec),
            "params_sha256": _params_sha(tr.model), "metal_rec": res.get("metal"), "ok": True}


def child_compile2(a, cfg, geo):
    import warnings
    torch, nt = _child_imports()
    import torch._dynamo.utils as DU
    import t15_common as TC
    R = TC.load_reference()
    out = {}
    for norm in NORMS:
        c = norm_cfg(cfg, norm)
        rows = []
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            torch.manual_seed(_S_INIT)
            m = nt.TfmModel(copy.deepcopy(c)).to("mps").eval()
            fc = torch.compile(m)
            sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
            m64 = nt.TfmModel(copy.deepcopy(c), block_backend="torch").double().eval()
            m64.load_state_dict({k: v.double() if v.is_floating_point() else v for k, v in sd.items()})
            mc = nt.TfmModel(copy.deepcopy(c), block_backend="torch").eval()
            mc.load_state_dict(sd)
            mm = nt.TfmModel(copy.deepcopy(c), block_backend="torch").to("mps").eval()
            mm.load_state_dict(sd)
            g = torch.Generator().manual_seed(_S_X)
            gb0 = int(sum(DU.counters["graph_break"].values()))
            ug0 = int(DU.counters["stats"].get("unique_graphs", 0))
            for B in (64, 37):
                xc, xk = make_x(torch, geo, B, g)
                xcm, xkm = xc.to("mps"), xk.to("mps")
                with torch.no_grad():
                    yc = fc(xcm, xkm)
                    used_c = m.block_backend_info().get("used")
                    ye = m(xcm, xkm)
                    info_e = m.block_backend_info()
                    ref = R.model_forward(m64, xc.double(), xk.double())
                    oc = mc(xc, xk)
                    om = mm(xcm, xkm)
                base = [("torch_cpu", oc.cand), ("torch_mps", om.cand.cpu())]
                rc = TC.rule(yc.cand.cpu(), ref["cand"], base, tensor="cand")
                re_ = TC.rule(ye.cand.cpu(), ref["cand"], base, tensor="cand")
                r = {"B": B, "compiled_rule_ok": rc["ok"], "eager_rule_ok": re_["ok"], "used": info_e.get("used"),
                     "requested": info_e.get("requested"), "used_after_compiled_call": used_c,
                     "max_abs_compiled_vs_eager": float((yc.cand.cpu() - ye.cand.cpu()).abs().max()),
                     "rule_compiled": {k: rc[k] for k in ("e2", "einf", "bound2", "boundinf", "reasons")},
                     "rule_eager": {k: re_[k] for k in ("e2", "einf", "bound2", "boundinf", "reasons")}}
                r["ok"] = bool(r["compiled_rule_ok"] and r["eager_rule_ok"] and r["used"] == "metal")
                rows.append(r)
            dyn = {"graph_breaks": int(sum(DU.counters["graph_break"].values())) - gb0,
                   "unique_graphs": int(DU.counters["stats"].get("unique_graphs", 0)) - ug0}
        out[norm] = {"rows": rows, "dynamo": dyn, "nnx_warnings": _nnx(rec), "ok": len(rows) == 2 and all(r["ok"] for r in rows)}
    out["ok"] = all(out[n]["ok"] for n in NORMS)
    return out


def _saveload_paths(run, norm):
    d = os.path.join(run, "saveload")
    return os.path.join(d, f"saveload_{norm}.pt"), os.path.join(d, f"saveload_{norm}_io.pt")


def child_save(a, cfg, geo):
    import warnings
    torch, nt = _child_imports()
    pm, pio = _saveload_paths(a.run, a.norm)
    os.makedirs(os.path.dirname(pm), exist_ok=True)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        torch.manual_seed(_S_INIT)
        m = nt.TfmModel(norm_cfg(cfg, a.norm)).to("mps").eval()
        g = torch.Generator().manual_seed(_S_X)
        xc, xk = make_x(torch, geo, 64, g)
        with torch.no_grad():
            y = m(xc.to("mps"), xk.to("mps"))
        info = m.block_backend_info()
        torch.save(m, pm)
        torch.save({"xc": xc, "xk": xk, "y": y.cand.cpu()}, pio)
    return {"info": _info3(info), "nnx_warnings": _nnx(rec), "ok": info.get("used") == "metal"}


def child_load(a, cfg, geo):
    import warnings
    torch, nt = _child_imports()
    pm, pio = _saveload_paths(a.run, a.norm)
    plan_before = "nnx_tfm.metal.plan" in sys.modules
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with torch.serialization.safe_globals(safe_globals(torch)):
            m = torch.load(pm, weights_only=True)          # no map_location: MPS as saved
        m.eval()
        io_ = torch.load(pio, weights_only=True)
        dev = sorted({p.device.type for p in m.parameters()})
        with torch.no_grad():
            y = m(io_["xc"].to("mps"), io_["xk"].to("mps"))
        info = m.block_backend_info()
    r = {"plan_before_load": plan_before, "devices": dev, "outputs_equal": _same(torch, y.cand.cpu(), io_["y"]),
         "info": _info3(info), "block_backend": m.block_backend, "nnx_warnings": _nnx(rec)}
    r["ok"] = bool(not plan_before and r["outputs_equal"] and info.get("used") == "metal"
                   and info.get("requested") == "default")
    return r


def child_dropout(a, cfg, geo):
    import warnings
    torch, nt = _child_imports()
    out = {}
    for norm in NORMS:
        c = norm_cfg(cfg, norm)
        g = torch.Generator().manual_seed(_S_X)
        xc, xk = make_x(torch, geo, 64, g)
        xcm, xkm = xc.to("mps"), xk.to("mps")
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            torch.manual_seed(_S_INIT)
            m = nt.TfmModel(copy.deepcopy(c), dropout=0.1).to("mps").train()
            _train_step(torch, m, xcm, xkm, g)
            w_def = _nnx(rec)
            info = m.block_backend_info()
            n1 = len(rec)
            torch.manual_seed(_S_INIT)
            ma = nt.TfmModel(copy.deepcopy(c), dropout=0.1, block_backend="auto").to("mps").train()
            _train_step(torch, ma, xcm, xkm, g)
            w_auto = _nnx(rec, n1)
        r = {"default_nnx_warnings": w_def, "info": _info3(info), "auto_nnx_warnings": w_auto}
        r["ok"] = bool(w_def == [] and info.get("used") == "torch" and str(info.get("reason") or "").startswith("dropout")
                       and len(w_auto) == 1)
        out[norm] = r
    out["ok"] = all(out[n]["ok"] for n in NORMS)
    return out


def child_named(a, cfg, geo):
    import warnings
    torch, nt = _child_imports()
    out = {}
    for norm in NORMS:
        g = torch.Generator().manual_seed(_S_X)
        xc, xk = make_x(torch, geo, 64, g)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            torch.manual_seed(_S_INIT)
            m = nt.TfmModel(norm_cfg(cfg, norm), block_backend="torch").to("mps").train()
            _train_step(torch, m, xc.to("mps"), xk.to("mps"), g)
            info = m.block_backend_info()
        r = {"info": info, "token_none": m._metal_token is None, "nnx_warnings": _nnx(rec)}
        r["ok"] = bool(info == {"requested": "torch", "used": "torch", "reason": None} and r["token_none"])
        out[norm] = r
    out["ok"] = all(out[n]["ok"] for n in NORMS)
    return out


def child_move(a, cfg, geo):
    import warnings
    torch, nt = _child_imports()
    out = {}
    want_cpu = {"requested": "default", "default": "auto", "used": "torch", "reason": "device: cpu"}
    for norm in NORMS:
        c = norm_cfg(cfg, norm)
        g = torch.Generator().manual_seed(_S_X)
        xc, xk = make_x(torch, geo, 64, g)
        r = {}
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            torch.manual_seed(_S_INIT)
            m = nt.TfmModel(copy.deepcopy(c)).to("mps").train()
            r["probe_at_registration"] = bool(sys.modules["nnx_tfm.metal.plan"]._FRAG)   # FIX1 (V2-4; O-3): before any forward
            _train_step(torch, m, xc.to("mps"), xk.to("mps"), g)
            tok1 = m._metal_token
            r["mps_first"] = {"token_set": tok1 is not None, "info": _info3(m.block_backend_info())}
            m.to("cpu")
            info_cpu = m.block_backend_info()
            mt = nt.TfmModel(copy.deepcopy(c), block_backend="torch")
            mt.load_state_dict(m.state_dict())
            m.eval()
            mt.eval()
            with torch.no_grad():
                same = _same(torch, m(xc, xk).cand, mt(xc, xk).cand)
            r["cpu"] = {"token_none": m._metal_token is None, "info": info_cpu, "info_ok": info_cpu == want_cpu,
                        "outputs_equal_torch": same}
            m.to("mps")
            tok2 = m._metal_token
            with torch.no_grad():
                m(xc.to("mps"), xk.to("mps"))
            r["mps_again"] = {"same_token": tok2 == tok1, "info": _info3(m.block_backend_info())}
            env_prev = os.environ.get("NNX_METAL_TUNING")      # FIX1 (V2-4; O-17): a copy keeps the token (no new reading)
            os.environ["NNX_METAL_TUNING"] = '{"ln_mm": {"reg_form": false}}'
            try:
                r["deepcopy_same_token"] = copy.deepcopy(m)._metal_token == tok1
            finally:
                if env_prev is None:
                    os.environ.pop("NNX_METAL_TUNING", None)
                else:
                    os.environ["NNX_METAL_TUNING"] = env_prev
            # S4-9 (7): every parameter on MPS without a whole-model move -> no token, "not registered: ... model.to ..."
            nr = {}
            mp = nt.TfmModel(copy.deepcopy(c))
            mp.load_state_dict({k: v.to("mps") for k, v in mp.state_dict().items()}, assign=True)
            mq = nt.TfmModel(copy.deepcopy(c))
            for ch in mq.children():
                ch.to("mps")
            for name, p in list(mq.named_parameters(recurse=False)):
                setattr(mq, name, torch.nn.Parameter(p.detach().to("mps"), requires_grad=p.requires_grad))
            for route, mx in (("load_state_dict_assign", mp), ("parts_one_by_one", mq)):
                info = mx.block_backend_info()
                why = str(info.get("reason") or "")
                nr[route] = {"devices": sorted({p.device.type for p in mx.parameters()}), "token_none": mx._metal_token is None,
                             "info": info}
                nr[route]["ok"] = bool(nr[route]["devices"] == ["mps"] and nr[route]["token_none"]
                                       and info.get("requested") == "default" and info.get("used") == "torch"
                                       and why.startswith("not registered:") and "model.to" in why)
            r["not_registered"] = nr
        r["nnx_warnings"] = _nnx(rec)
        r["ok"] = bool(r["mps_first"]["token_set"] and r["mps_first"]["info"]["used"] == "metal"
                       and r["cpu"]["token_none"] and r["cpu"]["info_ok"] and r["cpu"]["outputs_equal_torch"]
                       and r["mps_again"]["same_token"] and r["mps_again"]["info"]["used"] == "metal"
                       and r["deepcopy_same_token"] and all(v["ok"] for v in nr.values()) and r["probe_at_registration"])
        out[norm] = r
    out["ok"] = all(out[n]["ok"] for n in NORMS)
    return out


def _load_err(m, sd):
    try:
        m.load_state_dict(sd)                     # strict
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:300]}"


def child_state_mps(a, cfg, geo):
    """S4-21 (2): a state dict that sits on MPS loads, RMSNorm's extra state included; RMSNorm refuses an extra state of the other
    bias setting on MPS. Models named "torch": the load alone is under test."""
    import io
    import warnings
    torch, nt = _child_imports()
    out = {}
    rms = norm_cfg(cfg, "rms")
    variants = (("ln", norm_cfg(cfg, "ln")), ("rms", rms), ("rms_bias", dict(rms, norm=dict(RMS_NORM, bias=True))))
    for name, c in variants:
        g = torch.Generator().manual_seed(_S_X)
        xc, xk = make_x(torch, geo, 16, g)
        r = {}
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            torch.manual_seed(_S_INIT)
            m = nt.TfmModel(copy.deepcopy(c), block_backend="torch").eval()
            sd = m.state_dict()
            extra = sorted(k for k in sd if k.endswith("_extra_state"))
            buf = io.BytesIO()
            torch.save(sd, buf)
            buf.seek(0)
            sources = {"moved": {k: v.to("mps") for k, v in sd.items()},
                       "map_location": torch.load(buf, map_location="mps", weights_only=True)}
            r["extra_keys"] = len(extra)
            r["extra_on_mps"] = all(src[k].device.type == "mps" for src in sources.values() for k in extra)
            sha0 = _params_sha(m)
            loads = {}
            for s, src in sources.items():
                for dev in ("cpu", "mps"):
                    mx = nt.TfmModel(copy.deepcopy(c), block_backend="torch").to(dev).eval()
                    e = _load_err(mx, src)
                    ld = {"error": e, "state_equal": e is None and _params_sha(mx) == sha0}
                    if e is None and dev == "cpu":
                        with torch.no_grad():
                            ld["outputs_equal"] = _same(torch, mx(xc, xk).cand, m(xc, xk).cand)
                    loads[f"{s}_{dev}"] = ld
            r["loads"] = loads
            ok = all(v["error"] is None and v["state_equal"] and v.get("outputs_equal", True) for v in loads.values())
            if name == "ln":
                ok = ok and not extra                   # LayerNorm keeps no extra state
            elif not extra:
                ok = False
            else:
                f32 = dict(sources["moved"])
                for k in extra:
                    f32[k] = sd[k].to(torch.float32).to("mps")
                from nnx_tfm import model as NM
                other = sd[extra[0]].clone()
                other[1] = 1 - other[1]
                kind = sd[extra[0]].clone()
                kind[0] = NM.NORM_KINDS.index("layernorm")
                wrong = {"other_bias": other.to("mps"), "other_bias_float32": other.to(torch.float32).to("mps"),
                         "other_kind": kind.to("mps")}                                  # S4-22 (5): three wrong states
                r["float32_extra_error"] = _load_err(nt.TfmModel(copy.deepcopy(c), block_backend="torch"), f32)
                r["refused"] = {}
                for t, v in wrong.items():
                    bad = dict(sources["moved"])
                    bad[extra[0]] = v
                    r["refused"][t] = _load_err(nt.TfmModel(copy.deepcopy(c), block_backend="torch"), bad)
                ok = bool(ok and r["extra_on_mps"] and r["float32_extra_error"] is None
                          and all(str(e or "").startswith("RuntimeError: RMSNorm.load_state_dict")
                                  for e in r["refused"].values()))
        r["nnx_warnings"] = _nnx(rec)
        r["ok"] = bool(ok and not r["nnx_warnings"])
        out[name] = r
    out["ok"] = all(out[n]["ok"] for n, _ in variants)
    return out


def child_settings(a, cfg, geo):
    import warnings
    torch, nt = _child_imports()
    from nnx_tfm import fit as F
    init = torch.load(_init_path(a.run, "ln"), weights_only=True)
    data = {k: init[k] for k in ("xc", "xk", "y")}
    c = norm_cfg(cfg, "ln")
    base = os.path.join(a.run, "settings")

    def model(kind):
        m = nt.TfmModel(copy.deepcopy(c), block_backend="torch") if kind == "torch" else nt.TfmModel(copy.deepcopy(c))
        m.load_state_dict(init["state"])
        return m

    def trainer(name, kind, resume=False, **kw):
        fc = F.FitConfig(batch_size=BATCH, epochs=2, lr=1e-3, weight_decay=0.05, ema_decay=0.99, compile=True, log_every=1,
                         export=None, **kw)
        return F.Trainer(model(kind), loss_fn, data, None, run_dir=os.path.join(base, name), config=fc, device="mps",
                         resume=resume, echo=False)

    def raised(fn, exc):
        try:
            fn()
            return None
        except exc as e:
            return type(e).__name__ + ": " + str(e)[:300]

    out = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        tT = trainer("T", "torch")
        rT = tT.fit()
        tT.close()
        tM = trainer("M", "default")
        rM = tM.fit()
        tM.close()
        d = F.settings_diff(os.path.join(base, "T", "results.json"), os.path.join(base, "M", "results.json"))
        bT = [rT["settings"]["block_backend_used"], rT["settings"]["tuning_sha256"]]
        bM = [rM["settings"]["block_backend_used"], rM["settings"]["tuning_sha256"]]
        out["diff"] = {"keys": sorted(d), "T": bT, "M": bM, "steps": [rT["steps"], rM["steps"]]}
        out["diff"]["ok"] = bool(sorted(d) == ["block_backend_used", "tuning_sha256"] and bT == ["torch", None]
                                 and bM[0] == "metal" and isinstance(bM[1], str) and HEX64.fullmatch(bM[1]) is not None)
        t2 = trainer("T2", "torch")
        t2.fit(stop_at=1)
        t2.close()
        tr = trainer("T2", "default", resume=True)
        e1 = raised(tr.fit, F.SettingsMismatch)
        out["resume_fit"] = {"error": e1, "t_after": tr.t, "ok": bool(e1 is not None and tr.t == 1)}
        tr.close()
        e2 = raised(lambda: trainer("T2", "default", resume=True, metal_shape=(geo["C"], geo["K"])), F.SettingsMismatch)
        out["resume_ctor"] = {"error": e2, "ok": e2 is not None}
    out["nnx_warnings"] = _nnx(rec)
    out["ok"] = bool(out["diff"]["ok"] and out["resume_fit"]["ok"] and out["resume_ctor"]["ok"])
    return out


CHILD = {"fit_arm": child_fit_arm, "compile2": child_compile2, "save": child_save, "load": child_load,
         "dropout": child_dropout, "named": child_named, "move": child_move, "state_mps": child_state_mps,
         "settings": child_settings}


def child_main(a):
    cfg, geo, _ = model_spec(a.cfg, a.k)
    t0 = time.time()
    try:
        rec = CHILD[a.child](a, cfg, geo)
    except Exception:  # noqa: BLE001
        import traceback
        rec = {"ok": False, "error": PT.scrub(traceback.format_exc())[-3000:]}   # scrubbed before the cut
    import torch
    rec["seconds"] = round(time.time() - t0, 1)
    rec["torch"] = torch.__version__
    with open(a.json, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    return 0 if rec.get("ok") else 1


# ------------------------------------------------------------------------------------------------ parent
def run_child(a, run, name, norm="", arm=""):
    tag = "_".join(x for x in (name, norm, arm) if x)
    jp = os.path.join(run, "children", tag + ".json")
    cmd = [sys.executable, "-B", os.path.abspath(__file__), "--child", name, "--out", a.out, "--run", run, "--json", jp,
           "--k", str(a.k)]
    if a.cfg:
        cmd += ["--cfg", os.path.abspath(a.cfg)]
    if norm:
        cmd += ["--norm", norm]
    if arm:
        cmd += ["--arm", arm]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    t0 = time.time()
    try:
        pr = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=CHILD_TIMEOUT_S)
        rc, tail = pr.returncode, PT.scrub(pr.stderr or "")[-2000:]   # the child's stderr, scrubbed before the cut
    except subprocess.TimeoutExpired:
        rc, tail = None, f"timeout {CHILD_TIMEOUT_S} s"
    try:
        with open(jp) as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        rec = {"ok": False, "error": "no child result"}
    rec["rc"] = rc
    if rc != 0:
        rec["stderr_tail"] = tail
    rec["ok"] = bool(rec.get("ok")) and rc == 0
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def part_fit(a, run, norm):
    arms = {arm: run_child(a, run, "fit_arm", norm, arm) for arm in ("A", "B", "C")}
    chk = {}
    for arm, r in arms.items():
        s = r.get("settings") or [None, None]
        chk[arm] = bool(r["ok"] and r.get("graphs") == 1 and r.get("graph_breaks") == 0
                        and (r.get("info") or {}).get("used") == "metal" and s[0] == "metal"
                        and isinstance(s[1], str) and HEX64.fullmatch(s[1]) is not None
                        and (r.get("info") or {}).get("requested") == ("auto" if arm == "C" else "default"))
    lc = arms["C"].get("loss_hex")
    loss_eq = {"A_eq_C": lc is not None and arms["A"].get("loss_hex") == lc, "B_eq_C": lc is not None and arms["B"].get("loss_hex") == lc}
    warn_ok = all(arms[x].get("nnx_warnings") == [] for x in ("A", "B"))
    info = {"params_sha256_equal": len({arms[x].get("params_sha256") for x in arms}) == 1,
            "B_prepared": (arms["B"].get("metal_rec") or {}).get("prepared")}
    ok = all(chk.values()) and all(loss_eq.values()) and warn_ok
    return {"ok": ok, "arms": arms, "arm_checks": chk, "loss_equal": loss_eq, "no_nnx_warning_A_B": warn_ok, "information": info}


def part_saveload(a, run):
    out = {}
    for norm in NORMS:
        s = run_child(a, run, "save", norm)
        ld = run_child(a, run, "load", norm) if s["ok"] else {"ok": False, "error": "save failed"}
        out[norm] = {"save": s, "load": ld, "ok": bool(s["ok"] and ld["ok"])}
    out["ok"] = all(out[n]["ok"] for n in NORMS)
    return out


def main():
    ap = _Parser()
    ap.add_argument("--out", required=True, help="output folder (refused inside the repository)")
    ap.add_argument("--part", default=",".join(PARTS))
    ap.add_argument("--cfg", default=None, help="a model config in JSON with a pooled candidate head (default: the P block)")
    ap.add_argument("--k", type=int, default=1, help="candidates per row at run time (metal_shape = (C, k))")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--run", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--json", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--norm", default="", choices=("",) + NORMS, help=argparse.SUPPRESS)
    ap.add_argument("--arm", default="", choices=("", "A", "B", "C"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        if a.child not in CHILD or not a.run or not a.json:
            ap.error("a child needs a known --child, --run and --json")
        return child_main(a)
    a.out = os.path.abspath(a.out)
    real, repo = os.path.realpath(a.out), os.path.realpath(REPO)
    if real == repo or real.startswith(repo + os.sep):
        ap.error(f"--out {a.out} is inside the repository {REPO}")
    parts = [p for p in a.part.split(",") if p]
    bad = [p for p in parts if p not in PARTS]
    if bad or not parts:
        ap.error(f"unknown or no part(s) {bad}; known: {list(PARTS)}")
    try:
        cfg, geo, src = model_spec(a.cfg, a.k)
    except (Refused, OSError, ValueError) as e:
        ap.error(f"model config: {e}")
    os.makedirs(a.out, exist_ok=True)
    res_path = os.path.join(a.out, OUT_NAME)
    if os.environ.get("SKIP_MPS"):
        PT.skip_test("t19_default_mps", PT.REASONS["skipMps"], [], res_path)       # record + exit 77
    import torch
    if not torch.backends.mps.is_available():
        PT.skip_test("t19_default_mps", PT.REASONS["noMps"], [], res_path)
    sys.path.insert(0, os.path.join(ROOT, "python"))
    import nnx_tfm as nt
    t0 = time.time()
    run = os.path.join(a.out, "run-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(os.path.join(run, "children"))
    res = {"parts": {}, "model": src, "run_dir": run, "torch": torch.__version__}
    for p in parts:
        tp = time.time()
        if p in ("fit_ln", "fit_rms", "settings"):
            norm = "rms" if p == "fit_rms" else "ln"
            make_init(torch, nt, cfg, geo, run, norm)          # on the CPU
        if p == "fit_ln":
            r = part_fit(a, run, "ln")
        elif p == "fit_rms":
            r = part_fit(a, run, "rms")
        elif p == "saveload":
            r = part_saveload(a, run)
        else:
            r = run_child(a, run, p)
        r["part_seconds"] = round(time.time() - tp, 1)
        res["parts"][p] = r
        print(p, json.dumps({"ok": r["ok"], "seconds": r["part_seconds"]}), flush=True)
    res["pass"] = len(res["parts"]) == len(parts) > 0 and all(r["ok"] for r in res["parts"].values())
    res["seconds"] = round(time.time() - t0, 1)
    with open(res_path, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps({"pass": res["pass"], "parts": {k: v["ok"] for k, v in res["parts"].items()}, "seconds": res["seconds"]}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
