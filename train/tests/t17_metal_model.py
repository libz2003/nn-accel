"""T17 (DESIGN-metal.md §2.5, §7, §8.3): the Metal block at model level. Needs MPS (run each process through
runs/metal-tfm/gpulock.py).

Parts (--part, comma list):
  model       T17a: the same weights in TfmModel(block_backend="metal") and the torch path; Out.cand, Out.ctx and EVERY parameter
              gradient (loss = <Out.cand, dy_c> + <Out.ctx, dy_x>, dy gaussian; never sum()) against the float64 model
              (model.double(), torch path) with the §7 rule (baselines: the torch path in float32 on CPU and on MPS; a tensor with
              < 256 elements judged on e∞ pooled over 8 runs: weights, inputs and dy redrawn). Configs P (pooled), B (not pooled
              -> kv_only last layer), no candidates (ctx head), not pooled + ctx head (last layer full), odd1; L = 1, 2, 3 for P
              and B; plus x_cand=None and a K = 0 x_cand on B (nothing to output: no block runs, outputs = torch's) and K = 0 on
              P (pooling: every layer full, no candidate rows). block_backend_info()['used'] == 'metal' wherever blocks ran.
  fallback    T17b: every §2.5 reason on the TRAINING path (grad enabled, backward run): "auto" falls back with the right reason
              in block_backend_info() and its gradients are the torch path's (bit-identical to a torch model), "metal" raises
              NnxError E_UNSUPPORTED: metal unavailable (NNX_METAL_DISABLE at construction), device (CPU), dtype (half), dropout,
              attn_dropout, functorch (torch.func.grad), limits (metal_prepare with a batch beyond the max buffer). "mask" and
              "compile failed" cannot be produced by a valid configuration (only ctx-full exists; a compile failure is a bug):
              reported as not constructible.
  fit         T17c: fit.Trainer, P structure (C 22, K 3, L 2, pooled cand head), B 256, 300 steps per arm (25600 rows x 3
              epochs), same init, same data, ema_decay 0.99, export on (best: the EMA / export deepcopies both run), validation
              every 100 steps. --arms: torch_eager, torch_compiled (the calibration pair, same process), metal (eager; the
              compiled Metal arm is T16e). The metal arm also checks the first step's gradients (§7 rule vs float64, torch CPU /
              MPS baselines) and that block_backend_info()['used'] == 'metal'. A tensor whose float64 gradient is below
              ZERO_GRAD x the total float64 norm has an exact gradient of 0 (the candidate softmax is shift-invariant:
              lnf.bias, head_cand.bias, head_cand_pool); its reference is rounding noise, so it is judged by Metal's absolute
              error < ZERO_GRAD x the total norm instead of the §7 rule (2026-12-03 audit: B2's -log_softmax made the torch MPS
              baseline's noise on them 44-98 x the CPU one's, which the rule's widening guard fails; as t9_common.grad_check).
  frozen      T17d (nn-accel audit 2026-12-03): frozen parameters (requires_grad_(False)) and the operator choice of §2.4. Each
              case runs T17a's four models (float64 torch path = reference; float32 torch path on CPU / MPS = baselines; the
              Metal model) with the same parameters frozen and judges Out.cand, Out.ctx and every gradient present (parameters;
              the inputs when they require grad) by the §7 rule (pooled as in T17a); every trainable parameter (and input) must
              have a gradient and every frozen one none; block_backend_info(): used == 'metal' and train == the expected
              choice. Cases (L 2): every block frozen with the projections, type embeddings, lnf and heads trainable on P
              ("metal" and the default backend, train() and eval()), B (kv_only), no candidates and RMSNorm (rP); only the
              projections / only the type embeddings trainable; one block frozen (each of the two; and block 0 with the
              projections and type embeddings) -> the training op; lnf and heads only, everything frozen -> the inference op;
              everything frozen and the inputs requiring grad -> the training op; every block frozen under no_grad -> the
              inference op. Plus fit.Trainer with the default backend and every block frozen (T17c's task, its first 64 rows,
              B 16, 4 steps, validation at the end), eager and compiled (metal_shape): finishes, block_backend_used 'metal',
              blocks unchanged bit for bit, every other group moved, compiled: 1 graph, no graph break. --cases selects rows
              (the labels, fit_eager, fit_compiled). Before the fix the cases with trainable projections or type embeddings
              and frozen blocks raised at backward ("no autograd formula" for block_fwd_infer).
  fitverdict  (CPU) T17c's verdict over the fit outputs of a suite run (--fit-tag TAG): both loss curves decrease (first log
              point > last; validation first > last), final validation loss relative difference metal vs torch eager
              <= max(2 %, 3 x calibration), calibration = |eager - compiled| / eager. The settings record's block_backend_used /
              tuning_sha256 (step 4): torch arms ('torch', None), the Metal arm ('metal', its Tuning's sha256); settings_diff of
              the Metal and the eager arm is exactly those two keys.
Output: ../common/tests/out/t17_metal_model_<parts>[_<tag>].json. Exit 0 pass, 1 fail, 3 needs-impl."""

import argparse
import contextlib
import copy
import glob
import json
import math
import os
import re
import sys
import time
import traceback

import torch

import t15_common as TC
import t16_common as GC
import t15_api as API

sys.path.insert(0, os.path.join(TC.HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (scrubbed result writes, skip records)
sys.path.insert(0, os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import fit as F  # noqa: E402

torch.set_num_threads(4)
MPS = GC.MPS
NEEDS_IMPL = []
FIT_ROOT = os.environ.get("NNX_T16_FIT_ROOT", os.path.join(TC.ROOT, "tmp", "t16-fit"))   # verify F7: overridable (t16_common's default)


def out_path(parts, tag):
    return os.path.join(TC.OUT, f"t17_metal_model_{'_'.join(parts)}{('_' + tag) if tag else ''}.json")


def info_of(m):
    return m.block_backend_info()


def _note_impl(e):
    if "NotImplementedError" in repr(e) or "step 2" in repr(e):
        NEEDS_IMPL.append("backward not implemented")


# ------------------------------------------------------------------------------------------------ T17a
def _grads(m, xc, xk, dyc, dyx):
    m.zero_grad(set_to_none=True)
    o = m(xc, xk)
    loss = 0
    if o.cand is not None and o.cand.numel():
        loss = loss + (o.cand * dyc.to(o.cand)).sum()
    if o.ctx is not None:
        loss = loss + (o.ctx * dyx.to(o.ctx)).sum()
    if torch.is_tensor(loss) and loss.requires_grad:
        loss.backward()
    outs = {"out:cand": None if o.cand is None else o.cand.detach().cpu(), "out:ctx": None if o.ctx is None else o.ctx.detach().cpu()}
    gr = {f"grad:{n}": (p.grad.detach().cpu() if p.grad is not None else None) for n, p in m.named_parameters()}
    return outs, gr


def _model_run(cfg, B, C, K, cand, s, xk_none=False):
    off = 0 if s == 0 else TC.pool_seed(17, s)
    torch.manual_seed(21 + off)
    m64 = nt.TfmModel(cfg, block_backend="torch").double()
    TC.rerandomize(m64, torch.Generator().manual_seed(22 + off))
    g = torch.Generator().manual_seed(23 + off)
    xc = torch.randn(B, 4 * C, generator=g, dtype=torch.float64).float().double()
    xk = None if (not cand or xk_none) else torch.randn(B, K, 4, generator=g, dtype=torch.float64).float().double()
    ncand = cfg["outputs"].get("cand", {}).get("n", 1)
    nctx = cfg["outputs"].get("ctx", {}).get("n", 1)
    dyc = torch.randn(B, K, ncand, generator=g, dtype=torch.float64).float().double()
    dyx = torch.randn(B, nctx, generator=g, dtype=torch.float64).float().double()
    o64, g64 = _grads(m64, xc, xk, dyc, dyx)
    mc = copy.deepcopy(m64).float()
    oc, gc_ = _grads(mc, xc.float(), None if xk is None else xk.float(), dyc.float(), dyx.float())
    mm_ = copy.deepcopy(m64).float().to(MPS)
    om, gm = _grads(mm_, xc.float().to(MPS), None if xk is None else xk.float().to(MPS), dyc.float(), dyx.float())
    me = nt.TfmModel(cfg, block_backend="metal")
    me.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
    me.to(MPS)
    oe, ge = _grads(me, xc.float().to(MPS), None if xk is None else xk.float().to(MPS), dyc.float(), dyx.float())
    used = info_of(me).get("used")
    del me, mm_
    GC.free_mps()
    ref, cand_, base = dict(o64, **g64), dict(oe, **ge), [dict(oc, **gc_), dict(om, **gm)]
    return ref, cand_, base, used


MODEL_CASES = [  # (label, grid config, C, K, B, L, model_cfg kwargs, xk_none)
    ("P_L1", "P", 22, 1, 64, 1, {}, False), ("P_L2", "P", 22, 1, 64, 2, {}, False), ("P_L3", "P", 22, 1, 64, 3, {}, False),
    ("B_L1", "B", 14, 1, 64, 1, {"pooled": False}, False), ("B_L2", "B", 14, 1, 64, 2, {"pooled": False}, False),
    ("B_L3", "B", 14, 1, 64, 3, {"pooled": False}, False),
    ("nocand_L2", "nocand", 22, 0, 9, 2, {"cand": False}, False),
    ("notpooled_ctx_L2", "B", 14, 2, 9, 2, {"pooled": False, "ctx_head": True}, False),
    ("odd1_L2", "odd1", 9, 3, 7, 2, {}, False),
    ("P_K0_L2", "P", 22, 0, 9, 2, {}, False),
    ("B_K0_L2", "B", 14, 0, 9, 2, {"pooled": False}, False),
    ("B_xcandNone_L2", "B", 14, 0, 9, 2, {"pooled": False}, True),
]


def part_model(sel=""):
    G = TC.GRID_BY_NAME
    rows, ok = [], True
    for label, gname, C, K, B, L, kw, xk_none in MODEL_CASES:
        if sel and label not in sel.split(","):
            continue
        cfg = TC.model_cfg(G[gname], C, layers=L, **kw)
        cand = kw.get("cand", True)
        rec = {"case": label, "C": C, "K": K, "B": B, "L": L}
        try:
            runs = [_model_run(cfg, B, C, K, cand, s, xk_none) for s in range(TC.POOL_SEEDS)]
            ref0, c0, b0, used = runs[0]
            ran = any(v is not None and v.numel() for k, v in ref0.items() if k.startswith("out:"))
            nothing = not ran or (gname == "B" and K == 0)
            rec["info_used"] = used
            fails, worst, wd = [], (0.0, None), {}
            for nm in ref0:
                r = ref0[nm]
                t = c0.get(nm)
                if r is None:
                    if t is not None and t.numel():
                        fails.append(f"{nm}: present, reference has none")
                    continue
                if t is None:
                    fails.append(f"{nm}: missing")
                    continue
                # fix round 4: baselines named (torch_cpu = the CPU float32 model, torch_mps = the MPS one; D2 guard), D3 reasons
                if TC.pooled(r.numel()):
                    rr = TC.rule_pooled([q[1][nm] for q in runs], [q[0][nm] for q in runs],
                                        [list(zip(("torch_cpu", "torch_mps"), [b[nm] for b in q[2]])) for q in runs], tensor=nm)
                else:
                    rr = TC.rule(t, r, list(zip(("torch_cpu", "torch_mps"), [b[nm] for b in b0])), tensor=nm)
                wd[nm] = TC.widen_of(rr)                          # fix round 5 (E2)
                ratio = TC.ratio_of(rr)
                if ratio > worst[0]:
                    worst = (round(ratio, 4) if ratio != float("inf") else ratio, nm)
                if not rr["ok"]:
                    fails.append(nm)
                    fails.extend(rr["reasons"])
            if nothing:     # no block runs (§4.6): the outputs must equal the torch path's bit for bit
                for nm in ("out:cand", "out:ctx"):
                    a, b_ = c0.get(nm), b0[1].get(nm)
                    if (a is None) != (b_ is None) or (a is not None and not torch.equal(a, b_)):
                        fails.append(f"{nm}: differs from torch (no block should run)")
            elif used != "metal":
                fails.append(f"block_backend_info used = {used}")
            rec.update(fails=fails, worst=list(worst), no_block=nothing, ok=not fails, widen=TC.widen_scan(wd))
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, error=repr(e)[:500], tb=traceback.format_exc()[-1000:])
            _note_impl(e)
        rows.append(rec)
        ok &= bool(rec["ok"])
    return {"ok": bool(ok), "rows": rows}


# ------------------------------------------------------------------------------------------------ T17b
def _train_run(dev, dt, xc, xk, dropout=False):
    def run(m):
        m.to(dev, dt)
        m.train(True)
        with torch.enable_grad():
            o = m(xc.to(dev, dt), xk.to(dev, dt))
            (o.cand * torch.ones_like(o.cand).normal_(generator=None)).sum().backward()
    return run


def _fallback_case(name, mk, run, word, rows, compare_torch=True, metal_raises=True):
    rec = {"case": name}
    try:
        m = mk("auto")
        torch.manual_seed(0)
        run(m)
        inf = info_of(m)
        rec.update(auto_used=inf.get("used"), auto_reason=inf.get("reason"))
        ok_auto = inf.get("used") == "torch" and word in str(inf.get("reason", "")).lower()
        if compare_torch:      # the fallback's gradients are the torch path's
            mt = mk("torch")
            mt.load_state_dict(m.state_dict())
            torch.manual_seed(0)
            m.zero_grad(set_to_none=True)
            run(m)
            torch.manual_seed(0)
            run(mt)
            same = all((a.grad is None and b.grad is None) or (a.grad is not None and b.grad is not None and torch.equal(a.grad.cpu(), b.grad.cpu()))
                       for a, b in zip(m.parameters(), mt.parameters()))
            rec["grads_equal_torch_model"] = same
            ok_auto = ok_auto and same
    except Exception as e:  # noqa: BLE001
        ok_auto = False
        rec["auto_error"] = repr(e)[:300]
    try:
        mm = mk("metal")
        run(mm)
        raised = "no error"
    except nt.NnxError as e:
        raised = getattr(e, "code", "") or str(e)
    except Exception as e:  # noqa: BLE001
        raised = f"other: {e!r}"[:300]
    rec["metal_raises"] = raised
    if metal_raises:
        rec["ok"] = bool(ok_auto and "E_UNSUPPORTED" in str(raised))
    else:                      # DESIGN-metal.md §2.1: NNX_METAL_DISABLE=1 equals "torch" -- "metal" does not raise, it uses torch
        used = info_of(mm).get("used") if raised == "no error" else None
        rec["metal_used"] = used
        rec["ok"] = bool(ok_auto and raised == "no error" and used == "torch")
    rows.append(rec)


def part_fallback():
    G = TC.GRID_BY_NAME
    cfg = TC.model_cfg(G["P"], 22, layers=2)
    g = torch.Generator().manual_seed(3)
    xc, xk = torch.randn(4, 88, generator=g), torch.randn(4, 1, 4, generator=g)
    rows = []

    def mk_seed(be, **kw):
        torch.manual_seed(4)
        return nt.TfmModel(cfg, block_backend=be, **kw)
    _fallback_case("training on CPU tensors -> device", lambda be: mk_seed(be), _train_run("cpu", torch.float32, xc, xk), "device", rows)
    if GC.mps_ok():
        _fallback_case("training in half on mps -> dtype", lambda be: mk_seed(be), _train_run("mps", torch.float16, xc, xk), "dtype", rows)
        _fallback_case("dropout 0.1 training -> dropout", lambda be: mk_seed(be, dropout=0.1), _train_run("mps", torch.float32, xc, xk),
                       "dropout", rows, compare_torch=False)
        _fallback_case("attn_dropout 0.1 training -> dropout", lambda be: mk_seed(be, attn_dropout=0.1),
                       _train_run("mps", torch.float32, xc, xk), "dropout", rows, compare_torch=False)
        # NNX_METAL_DISABLE at construction
        old = os.environ.get("NNX_METAL_DISABLE")
        try:
            os.environ["NNX_METAL_DISABLE"] = "1"
            _fallback_case("NNX_METAL_DISABLE -> metal unavailable", lambda be: mk_seed(be), _train_run("mps", torch.float32, xc, xk),
                           "unavailable", rows, metal_raises=False)
        finally:
            if old is None:
                os.environ.pop("NNX_METAL_DISABLE", None)
            else:
                os.environ["NNX_METAL_DISABLE"] = old
        # functorch (eager)
        rec = {"case": "torch.func.grad -> functorch"}
        try:
            m = mk_seed("auto").to(MPS)
            torch.func.grad(lambda p: torch.func.functional_call(m, p, (xc.to(MPS), xk.to(MPS))).cand.pow(2).mean())(dict(m.named_parameters()))
            inf = info_of(m)
            rec.update(auto_used=inf.get("used"), auto_reason=inf.get("reason"))
            ok_a = inf.get("used") == "torch" and "functorch" in str(inf.get("reason", "")).lower()
        except Exception as e:  # noqa: BLE001
            ok_a = False
            rec["auto_error"] = repr(e)[:300]
        try:
            mm = mk_seed("metal").to(MPS)
            torch.func.grad(lambda p: torch.func.functional_call(mm, p, (xc.to(MPS), xk.to(MPS))).cand.pow(2).mean())(dict(mm.named_parameters()))
            r = "no error"
        except nt.NnxError as e:
            r = getattr(e, "code", "") or str(e)
        except Exception as e:  # noqa: BLE001
            r = f"other: {e!r}"[:200]
        rec.update(metal_raises=r, ok=bool(ok_a and "E_UNSUPPORTED" in str(r)))
        rows.append(rec)
        # limits: a training plan for a batch beyond the max buffer (metal_prepare plans without allocating)
        rec = {"case": "metal_prepare(B beyond the max buffer, train) -> limits"}
        try:
            maxb = API.max_buffer_bytes()[1]
            E = G["P"]["H"] * G["P"]["dh"]
            Bbig = int(maxb // (4 * 23 * 3 * E)) + 1024
            m = mk_seed("auto").to(MPS)
            key = m.metal_prepare(Bbig, 22, 1, train=True)
            inf = info_of(m)
            rec.update(B=Bbig, auto_key=key, auto_used=inf.get("used"), auto_reason=inf.get("reason"))
            ok_a = (not key) and "limits" in str(inf.get("reason", "")).lower()
            try:
                mk_seed("metal").to(MPS).metal_prepare(Bbig, 22, 1, train=True)
                r = "no error"
            except nt.NnxError as e:
                r = getattr(e, "code", "") or str(e)
            rec.update(metal_raises=r, ok=bool(ok_a and "E_UNSUPPORTED" in str(r)))
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, error=repr(e)[:300])
        rows.append(rec)
        # working Metal training: used == metal, gradients present
        rec = {"case": "training on mps float32 -> metal"}
        try:
            m = mk_seed("metal")
            _train_run("mps", torch.float32, xc, xk)(m)
            inf = info_of(m)
            rec.update(used=inf.get("used"), ok=inf.get("used") == "metal" and all(p.grad is not None for p in m.parameters()))
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, error=repr(e)[:300])
            _note_impl(e)
        rows.append(rec)
    rows.append({"case": "mask", "not_constructible": "only ctx-full exists (the reason is reserved for v2 causal, §2.5)", "ok": True})
    rows.append({"case": "compile failed", "not_constructible": "a compile failure is a bug (§2.5); no valid configuration produces it",
                 "ok": True})
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


# ------------------------------------------------------------------------------------------------ T17c
FIT_C, FIT_K, FIT_B, FIT_L = 22, 3, 256, 2
FIT_ROWS, FIT_EPOCHS, FIT_VAL = 256 * 100, 3, 2048


def fit_data():
    g = torch.Generator().manual_seed(171)
    n = FIT_ROWS + FIT_VAL
    xc = torch.randn(n, 4 * FIT_C, generator=g)
    xk = torch.randn(n, FIT_K, 4, generator=g)
    w = torch.randn(4, generator=g)
    wc = torch.randn(4 * FIT_C, generator=g) / (4 * FIT_C) ** 0.5
    y = ((xk * w).sum(-1) + 0.5 * (xc @ wc)[:, None]).argmax(-1)
    d = {"xc": xc, "xk": xk, "y": y}
    return {k: v[FIT_VAL:] for k, v in d.items()}, {k: v[:FIT_VAL] for k, v in d.items()}


def fit_loss(m, b):
    s = m(b["xc"], b["xk"]).cand[..., 0]
    loss = F.cand_softmax_ce(s, b["y"])
    return loss, {"acc": (s.argmax(-1) == b["y"]).float().mean()}


def fit_model(be):
    cfg = TC.model_cfg(TC.GRID_BY_NAME["P"], FIT_C, layers=FIT_L, n_cand=1)
    torch.manual_seed(1717)
    m = nt.TfmModel(cfg, block_backend=be)
    return m, cfg


ZERO_GRAD = 1e-6  # first_step_check: a tensor whose float64 gradient norm is below this x the total has an exact gradient of 0


def first_step_check(tr_d):
    """The first batch's gradients: Metal vs the float64 model, §7 rule (torch CPU / MPS float32 baselines), single run (report:
    n < 256 tensors judged on e∞ of this run only -- a smoke check, T16a / T17a are the equivalence tests). A tensor whose
    float64 gradient norm is below ZERO_GRAD x the total float64 norm (exact gradient 0, the reference is rounding noise) is
    judged by Metal's absolute error < ZERO_GRAD x the total norm instead (2026-12-03 audit, B2; as t9_common.grad_check)."""
    m64 = fit_model("torch")[0].double()
    b = {k: v[:FIT_B] for k, v in tr_d.items()}

    def grads(m, dev, dt):
        m = m.to(dev, dt)
        m.zero_grad(set_to_none=True)
        bb = {k: (v.to(dev, dt) if v.is_floating_point() else v.to(dev)) for k, v in b.items()}
        fit_loss(m, bb)[0].backward()
        return {n: p.grad.detach().cpu() for n, p in m.named_parameters()}
    g64 = grads(m64, "cpu", torch.float64)
    gc_ = grads(copy.deepcopy(m64).float(), "cpu", torch.float32)
    gm = grads(copy.deepcopy(m64).float(), MPS, torch.float32)
    me = fit_model("metal")[0]
    me.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
    ge = grads(me, MPS, torch.float32)
    fails, worst, wd = [], 0.0, {}
    total = float(torch.cat([g.reshape(-1) for g in g64.values()]).norm())
    zero = {}
    for n in g64:
        if float(g64[n].norm()) < ZERO_GRAD * total:  # exact gradient 0: absolute bound (2026-12-03 audit, B2)
            zero[n] = float((ge[n].double() - g64[n]).norm()) / total
            if not zero[n] < ZERO_GRAD:
                fails.extend([n, f"zero_grad_abs:{n}:{zero[n]:.3g}"])
            continue
        rr = TC.rule(ge[n], g64[n], [("torch_cpu", gc_[n]), ("torch_mps", gm[n])], tensor=n)    # fix round 4: named, D3
        wd[n] = TC.widen_of(rr)                                       # fix round 5 (E2)
        worst = max(worst, TC.ratio_of(rr))
        if not rr["ok"]:
            fails.append(n)
            fails.extend(rr["reasons"])
    return {"fails": fails, "worst": round(worst, 4), "used": info_of(me).get("used"), "widen": TC.widen_scan(wd),
            "zero_grad_abs_rel": zero}


def part_fit(arms, tag):
    tr_d, va_d = fit_data()
    rows = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for arm in arms:
        rec = {"arm": arm}
        t0 = time.time()
        try:
            if arm == "metal":
                rec["first_step"] = fs = first_step_check(tr_d)
                rec["first_step_ok"] = not fs["fails"] and fs["used"] == "metal"
            be = "metal" if arm == "metal" else "torch"
            m, cfg = fit_model(be)
            if be == "metal":
                m = m.to(MPS)
                m.metal_prepare(FIT_B, FIT_C, FIT_K, train=True)
            rd = os.path.join(FIT_ROOT, f"{tag or 'run'}_{stamp}", arm)
            conf = {"batch_size": FIT_B, "epochs": FIT_EPOCHS, "lr": 2e-3, "ema_decay": 0.99, "compile": arm == "torch_compiled",
                    "log_every": 50, "val_every": 100, "export": "best", "seed": 5}
            tr = F.Trainer(m, fit_loss, tr_d, va_d, run_dir=rd, config=conf, device="mps", echo=False)
            res = tr.fit()
            tr.close()
            hist = [h["loss"] for h in res["history"] if h.get("loss") is not None]
            val = [v["loss"] for v in res["validation"]]
            rec.update(run_dir=rd, steps=res["steps"], train_loss_first=hist[0] if hist else None, train_loss_last=hist[-1] if hist else None,
                       val=val, val_final=val[-1] if val else None, skipped=res["skipped"], compile=res["compile"],
                       export=bool(res.get("export")), ms_per_step_median=res.get("ms_per_step_median"),
                       used=(info_of(m).get("used") if be == "metal" else "torch"), settings=res["settings"], ok=True)
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, error=repr(e)[:500], tb=traceback.format_exc()[-1500:])
            _note_impl(e)
        rec["seconds"] = round(time.time() - t0, 1)
        rows.append(rec)
        GC.free_mps()
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


# ------------------------------------------------------------------------------------------------ T17d
def _group(n):
    """Parameter name -> its freezing group: proj, type, blocks.<l>, lnf, head (head_cand, head_cand_pool, head_ctx)."""
    if n.startswith("blocks."):
        return "blocks." + n.split(".")[1]
    for g in ("proj", "type", "lnf"):
        if n.startswith(g):
            return g
    return "head"


def _freeze(m, keep):
    """requires_grad_(False) on every parameter outside keep ("blocks" keeps every block)."""
    for n, p in m.named_parameters():
        g = _group(n)
        p.requires_grad_(g in keep or (g.startswith("blocks.") and "blocks" in keep))
    return m


def _frozen_grads(m, xc, xk, dyc, dyx, x_grad, no_grad):
    """_grads with the inputs as leaves (x_grad: they require grad; their gradients are reported as grad:x_ctx / grad:x_cand) and
    the forward under no_grad when asked."""
    xc = xc.detach().requires_grad_(x_grad)
    xk = None if xk is None else xk.detach().requires_grad_(x_grad)
    with torch.no_grad() if no_grad else contextlib.nullcontext():
        outs, gr = _grads(m, xc, xk, dyc, dyx)
    if x_grad:
        gr["grad:x_ctx"] = None if xc.grad is None else xc.grad.detach().cpu()
        gr["grad:x_cand"] = None if xk is None or xk.grad is None else xk.grad.detach().cpu()
    return outs, gr


def _frozen_run(cfg, B, C, K, s, mkw, keep, mode, x_grad, no_grad, backend):
    """One pooled run of a T17d case: _model_run's four models (float64 torch path = the reference; float32 torch path on CPU
    and on MPS = the baselines; the Metal model, block_backend `backend`, None = the default) with the same parameters frozen,
    train() or eval(). -> (reference, Metal, baselines, block_backend_info of the Metal model)."""
    off = 0 if s == 0 else TC.pool_seed(174, s)
    torch.manual_seed(41 + off)
    m64 = nt.TfmModel(cfg, block_backend="torch", **mkw).double()
    TC.rerandomize(m64, torch.Generator().manual_seed(42 + off))
    g = torch.Generator().manual_seed(43 + off)
    xc = torch.randn(B, 4 * C, generator=g, dtype=torch.float64).float().double()
    xk = torch.randn(B, K, 4, generator=g, dtype=torch.float64).float().double() if "cand" in cfg["outputs"] else None
    ncand = cfg["outputs"].get("cand", {}).get("n", 1)
    nctx = cfg["outputs"].get("ctx", {}).get("n", 1)
    dyc = torch.randn(B, K, ncand, generator=g, dtype=torch.float64).float().double()
    dyx = torch.randn(B, nctx, generator=g, dtype=torch.float64).float().double()

    def prep(m):
        _freeze(m, keep)
        return m.train(mode == "train")

    def f32(t, dev="cpu"):
        return None if t is None else t.float().to(dev)
    o64, g64 = _frozen_grads(prep(m64), xc, xk, dyc, dyx, x_grad, no_grad)
    oc, gc_ = _frozen_grads(prep(copy.deepcopy(m64).float()), f32(xc), f32(xk), dyc.float(), dyx.float(), x_grad, no_grad)
    mm_ = prep(copy.deepcopy(m64).float().to(MPS))
    om, gm = _frozen_grads(mm_, f32(xc, MPS), f32(xk, MPS), dyc.float(), dyx.float(), x_grad, no_grad)
    me = nt.TfmModel(cfg, block_backend=backend, **mkw)
    me.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
    me = prep(me.to(MPS))
    oe, ge = _frozen_grads(me, f32(xc, MPS), f32(xk, MPS), dyc.float(), dyx.float(), x_grad, no_grad)
    inf = info_of(me)
    del me, mm_
    GC.free_mps()
    return dict(o64, **g64), dict(oe, **ge), [dict(oc, **gc_), dict(om, **gm)], inf


TRAINABLE = ("proj", "type", "lnf", "head")     # every parameter outside the blocks
FROZEN_CASES = [  # (label, grid config, C, K, B, model_cfg kwargs, TfmModel kwargs, keep, mode, x_grad, no_grad, block_backend)
    ("P_blocks", "P", 22, 1, 64, {}, {}, TRAINABLE, "train", False, False, "metal"),
    ("P_blocks_default", "P", 22, 1, 64, {}, {}, TRAINABLE, "train", False, False, None),
    ("P_blocks_eval", "P", 22, 1, 64, {}, {}, TRAINABLE, "eval", False, False, "metal"),
    ("B_blocks", "B", 14, 1, 64, {"pooled": False}, {}, TRAINABLE, "train", False, False, "metal"),
    ("nocand_blocks", "nocand", 22, 0, 9, {"cand": False}, {}, TRAINABLE, "train", False, False, "metal"),
    ("rP_blocks", "rP", 22, 1, 64, {}, {"norm": "rmsnorm"}, TRAINABLE, "train", False, False, "metal"),
    ("P_proj_only", "P", 22, 1, 64, {}, {}, ("proj",), "train", False, False, "metal"),
    ("P_type_only", "P", 22, 1, 64, {}, {}, ("type",), "train", False, False, "metal"),
    ("P_block0", "P", 22, 1, 64, {}, {}, TRAINABLE + ("blocks.1",), "train", False, False, "metal"),
    ("P_block1", "P", 22, 1, 64, {}, {}, TRAINABLE + ("blocks.0",), "train", False, False, "metal"),
    ("P_block0_proj_type", "P", 22, 1, 64, {}, {}, ("blocks.1", "lnf", "head"), "train", False, False, "metal"),
    ("P_heads_only", "P", 22, 1, 64, {}, {}, ("lnf", "head"), "train", False, False, "metal"),
    ("P_all", "P", 22, 1, 64, {}, {}, (), "train", False, False, "metal"),
    ("P_all_input_grad", "P", 22, 1, 64, {}, {}, (), "train", True, False, "metal"),
    ("P_blocks_no_grad", "P", 22, 1, 64, {}, {}, TRAINABLE, "train", False, True, "metal"),
]


def _frozen_model_rows(sel):
    G = dict(TC.GRID_BY_NAME, **TC.RMS_GRID_BY_NAME)
    rows = []
    for label, gname, C, K, B, kw, mkw, keep, mode, x_grad, no_grad, backend in FROZEN_CASES:
        if sel and label not in sel.split(","):
            continue
        cfg = TC.model_cfg(G[gname], C, layers=2, **kw)
        up = bool(set(keep) & {"proj", "type"}) or any(k.startswith("blocks") for k in keep)
        want_train = (up or x_grad) and not no_grad
        rec = {"case": label, "C": C, "K": K, "B": B, "keep": list(keep), "mode": mode, "x_grad": x_grad, "no_grad": no_grad,
               "block_backend": backend, "want_train": want_train}
        try:
            runs = [_frozen_run(cfg, B, C, K, s, mkw, keep, mode, x_grad, no_grad, backend) for s in range(TC.POOL_SEEDS)]
            ref0, c0, b0, _ = runs[0]
            fails, worst, wd = [], (0.0, None), {}
            for nm in ref0:
                r, t = ref0[nm], c0.get(nm)
                if r is None:
                    if t is not None and t.numel():
                        fails.append(f"{nm}: present, reference has none")
                    continue
                if t is None:
                    fails.append(f"{nm}: missing")
                    continue
                if TC.pooled(r.numel()):
                    rr = TC.rule_pooled([q[1][nm] for q in runs], [q[0][nm] for q in runs],
                                        [list(zip(("torch_cpu", "torch_mps"), [b[nm] for b in q[2]])) for q in runs], tensor=nm)
                else:
                    rr = TC.rule(t, r, list(zip(("torch_cpu", "torch_mps"), [b[nm] for b in b0])), tensor=nm)
                wd[nm] = TC.widen_of(rr)
                ratio = TC.ratio_of(rr)
                if ratio > worst[0]:
                    worst = (round(ratio, 4) if ratio != float("inf") else ratio, nm)
                if not rr["ok"]:
                    fails.append(nm)
                    fails.extend(rr["reasons"])
            # every trainable parameter (and a grad-requiring input) has a gradient, every frozen one none
            want = {f"grad:{n}" for n, p in _freeze(nt.TfmModel(cfg, block_backend="torch", **mkw), keep).named_parameters()
                    if p.requires_grad and not no_grad}
            if x_grad:
                want |= {"grad:x_ctx"} | ({"grad:x_cand"} if K else set())
            have = {nm for nm, v in c0.items() if nm.startswith("grad:") and v is not None}
            if have != want:
                fails.append(f"gradients present {sorted(have - want)} / missing {sorted(want - have)}")
            infos = [q[3] for q in runs]
            rec.update(info_used=sorted({i.get("used") for i in infos}), info_train=sorted({bool(i.get("train")) for i in infos}))
            if rec["info_used"] != ["metal"]:
                fails.append(f"block_backend_info used = {rec['info_used']}")
            if rec["info_train"] != [want_train]:
                fails.append(f"block_backend_info train = {rec['info_train']}, expected {want_train}")
            rec.update(fails=fails, worst=list(worst), ok=not fails, widen=TC.widen_scan(wd))
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, error=repr(e)[:500], tb=traceback.format_exc()[-1000:])
        rows.append(rec)
    return rows


FROZEN_FIT_ROWS, FROZEN_FIT_B, FROZEN_FIT_VAL = 64, 16, 32


def _frozen_fit(arm, tag):
    """fit.Trainer on the T17c task (its first rows) with the default block backend and every block frozen: 4 steps, validation
    at the end (eval, no_grad). arm "eager" (planned at the first step) or "compiled" (metal_shape, compile=True)."""
    rec = {"case": f"fit_{arm}"}
    t0 = time.time()
    try:
        tr_d, va_d = fit_data()
        tr_d = {k: v[:FROZEN_FIT_ROWS] for k, v in tr_d.items()}
        va_d = {k: v[:FROZEN_FIT_VAL] for k, v in va_d.items()}
        cfg = TC.model_cfg(TC.GRID_BY_NAME["P"], FIT_C, layers=FIT_L, n_cand=1)
        torch.manual_seed(1718)
        m = _freeze(nt.TfmModel(cfg, block_backend=None), TRAINABLE)
        init = {n: p.detach().clone() for n, p in m.named_parameters()}
        rd = os.path.join(FIT_ROOT, f"{tag or 'run'}_{time.strftime('%Y%m%d-%H%M%S')}", f"frozen_{arm}")
        conf = {"batch_size": FROZEN_FIT_B, "epochs": 1, "lr": 1e-2, "log_every": 1, "export": None, "seed": 5,
                "compile": arm == "compiled", **({"metal_shape": [FIT_C, FIT_K]} if arm == "compiled" else {})}
        tr = F.Trainer(m, fit_loss, tr_d, va_d, run_dir=rd, config=conf, device="mps", echo=False)
        res = tr.fit()
        tr.close()
        moved = {}
        for n, p in m.named_parameters():
            g = _group(n).split(".")[0]
            moved[g] = max(moved.get(g, 0.0), float((p.detach().cpu() - init[n]).abs().max()))
        loss = [h["loss"] for h in res["history"] if h.get("loss") is not None]
        st = res["compile"] or {}
        rec.update(run_dir=rd, steps=res["steps"], skipped=res["skipped"], loss=loss, val=[v["loss"] for v in res["validation"]],
                   moved=moved, used=res["settings"].get("block_backend_used"), compile=st)
        fails = []
        if res["steps"] != FROZEN_FIT_ROWS // FROZEN_FIT_B or res["skipped"]:
            fails.append(f"steps {res['steps']}, skipped {res['skipped']}")
        if rec["used"] != "metal":
            fails.append(f"block_backend_used = {rec['used']}")
        if moved.get("blocks") != 0.0:
            fails.append(f"a frozen block parameter changed by {moved.get('blocks')}")
        if not all(moved.get(g, 0.0) > 0 for g in TRAINABLE):
            fails.append(f"a trainable group did not change: {moved}")
        if not loss or not all(math.isfinite(v) for v in loss + rec["val"]):
            fails.append("missing or non-finite loss")
        if arm == "compiled" and (st.get("graphs") != 1 or st.get("graph_breaks")):
            fails.append(f"compile: {st}")
        rec.update(fails=fails, ok=not fails)
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=repr(e)[:500], tb=traceback.format_exc()[-1500:])
    rec["seconds"] = round(time.time() - t0, 1)
    GC.free_mps()
    return rec


def part_frozen(sel, tag):
    rows = _frozen_model_rows(sel)
    for arm in ("eager", "compiled"):
        if not sel or f"fit_{arm}" in sel.split(","):
            rows.append(_frozen_fit(arm, tag))
    return {"ok": bool(rows) and all(r["ok"] for r in rows), "rows": rows}


def part_fitverdict(fit_tag):
    arms = {}
    for pth in sorted(glob.glob(os.path.join(TC.OUT, f"t17_metal_model_fit_{fit_tag}_*.json"))):
        for r in json.load(open(pth))["parts"].get("fit", {}).get("rows", []):
            arms[r["arm"]] = r
    need = ("torch_eager", "torch_compiled", "metal")
    miss = [a for a in need if a not in arms or not arms[a].get("ok")]
    if miss:
        if any("NotImplemented" in str(arms.get(a, {}).get("error", "")) for a in miss):
            NEEDS_IMPL.append("backward not implemented")
        return {"ok": False, "missing_or_failed_arms": miss, "arms": arms}
    e, c, mt = arms["torch_eager"], arms["torch_compiled"], arms["metal"]
    calib = abs(e["val_final"] - c["val_final"]) / e["val_final"]
    diff = abs(mt["val_final"] - e["val_final"]) / e["val_final"]
    limit = max(0.02, 3 * calib)
    dec = {a: (arms[a]["train_loss_first"] > arms[a]["train_loss_last"] and arms[a]["val"][0] > arms[a]["val"][-1]) for a in need}
    # step 4 (fit 1.2.0): the settings record's block backend fields (torch arms: ("torch", None); the Metal arm: ("metal", its
    # Tuning's sha256)); settings_diff of the Metal and the eager arm is exactly those two keys
    st_e, st_c, st_m = (arms[a].get("settings") or {} for a in need)
    sr = {"eager": (st_e.get("block_backend_used"), st_e.get("tuning_sha256")) == ("torch", None),
          "compiled": (st_c.get("block_backend_used"), st_c.get("tuning_sha256")) == ("torch", None),
          "metal": st_m.get("block_backend_used") == "metal" and re.fullmatch("[0-9a-f]{64}", st_m.get("tuning_sha256") or "") is not None,
          "diff": sorted(F.settings_diff({"settings": st_m}, {"settings": st_e})) == ["block_backend_used", "tuning_sha256"]}
    ok = diff <= limit and all(dec.values()) and mt.get("first_step_ok") and mt.get("used") == "metal" and mt["steps"] == 300
    ok = ok and all(sr.values())
    return {"ok": bool(ok), "calibration_rel": calib, "metal_vs_eager_rel": diff, "limit": limit, "decreasing": dec,
            "first_step": mt.get("first_step"), "steps": {a: arms[a]["steps"] for a in need},
            "settings_record_block_backend": sr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="model")
    ap.add_argument("--cases", default="")
    ap.add_argument("--arms", default="torch_eager,torch_compiled,metal")
    ap.add_argument("--fit-tag", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    parts = [x for x in a.part.split(",") if x]
    # fix round 6 part B1 (CheckA2 CK2-1, M6-52 (b)): the header's judging_env, taken at start
    res = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "loadavg": os.getloadavg(), "parts": {},
           **TC.judging_env()}
    if any(p_ != "fitverdict" for p_ in parts) and not GC.mps_ok():   # part records; only fitverdict runs
        why = PT.REASONS["skipMps"] if os.environ.get("SKIP_MPS") == "1" else PT.REASONS["noMps"]
        res["parts"].update({p_: PT.part_skipped(why, []) for p_ in parts if p_ != "fitverdict"})
        parts = [p_ for p_ in parts if p_ == "fitverdict"]
    res["skippedParts"] = ["parts." + p_ for p_ in PT.skipped_parts(res["parts"])]
    ok = True
    for p_ in parts:
        t0 = time.time()
        try:
            if p_ == "model":
                r = part_model(a.cases)
            elif p_ == "fallback":
                r = part_fallback()
            elif p_ == "fit":
                r = part_fit([x for x in a.arms.split(",") if x], a.tag)
            elif p_ == "fitverdict":
                r = part_fitverdict(a.fit_tag)
            elif p_ == "frozen":
                r = part_frozen(a.cases, a.tag)
            else:
                raise ValueError(p_)
        except API.ApiMissing as e:
            r = {"ok": False, "needs_impl": str(e)}
            NEEDS_IMPL.append(str(e))
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": repr(e)[:600], "tb": traceback.format_exc()[-2000:]}
        r["seconds"] = round(time.time() - t0, 1)
        res["parts"][p_] = r
        ok &= bool(r.get("ok"))
        print(f"{p_}: ok={r.get('ok')} ({r['seconds']} s)", flush=True)
    res["needs_impl"] = sorted(set(NEEDS_IMPL))
    res["ok"] = bool(ok)
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    pth = out_path(parts or ["none"], a.tag)
    PT.write_json(pth, res, default=str)   # scrubbed
    print("wrote", pth, "ok=", ok, "needs_impl=", res["needs_impl"])
    if ok:
        return 0
    return 3 if res["needs_impl"] else 1


if __name__ == "__main__":
    sys.exit(main())
