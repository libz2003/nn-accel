"""T9 (CPU part): the training loop train/python/nnx_tfm/fit.py (DESIGN-fit.md). Writes tests/out/t9_fit_cpu.json.
  s1       fused AdamW on the CPU (torch 2.13 has it): only _fused_adam called; still fused after save -> resume in a NEW process
           (flags, state['step'] on the parameter's device as float32, implementation call counts); control: a plain
           load_state_dict of a non-fused checkpoint into a fused AdamW falls back (and the counter sees it), fix_after_load repairs it;
           resuming with fused=False from a fused checkpoint is refused
  ema      masked foreach EMA == e.mul_(d).add_(p, alpha=1 - d) bit for bit (300 steps), ok = False leaves it unchanged; lerp_ differs
  sched    onecycle == torch.optim.lr_scheduler.OneCycleLR (lr and beta1, every step, ==); cosine / constant warmup sanity
  sync     host reads by phase (Python level): 0 inside steps; exactly one tolist per log point and per validation; fused=False:
           one guard read per step (documented)
  nan      NaN / Inf in a batch and in a gradient (eager and compiled; and check_grads=False with grad_clip, review F3): parameters,
           exp_avg, exp_avg_sq, step, EMA unchanged on that step, training continues, skipped counts reported
  resume   uninterrupted vs stop mid-epoch + resume in a new process (dropout on; the resume changes val_every / ckpt_every, which
           are run-only): parameters, optimizer state, EMA, lr, beta1 and the data order bit for bit; also with compile + dropout +
           NaN rows (skipped steps before and after the stop; review F5) and two uninterrupted runs (determinism floor); resuming
           with another CPU thread count or fused=False is refused, a thread change during a run is a FitError (review F1)
  config   loud FitErrors (not ZeroDivisionError / AttributeError) for a zero-length onecycle phase (F6), numpy data, val_every 0,
           ckpt_every < 1, grad_clip 0, lr 0 (F7)
  compile  gradient of the compiled fwd + loss vs a float64 reference, against eager's (relu, swiglu, rswiglu, qswiglu TfmModel; MlpModel relu /
           rsilu / qsilu / tanh); 1 graph, no graph breaks; a new batch shape is a loud error; refusals (TORCH_LOGS, TORCH_COMPILE_DEBUG,
           TORCHDYNAMO_DISABLE, suppress_errors); cache dir right although torch._dynamo was imported first; every compiling
           trainer of the process has its cache in its own run dir, an explicit compile_cache_dir wins (review F2); no compile
           workers; no compile files in system temp dirs
  e2e      a tiny synthetic task learns (val loss below a stated threshold); export -> infer/js/tfm.js equals PyTorch (T3's emu gate 1e-6)
  settings check_same_settings / CLI refuse different settings (compile, CPU thread count)
  users    train/tests/lib/t9_common.other_gpu_users() (T9 bench / mps record it; the bench marks its numbers noisy when it is not
           empty) skips this process and its ancestors and keeps the others: a checker child under a wrapper with
           runs/metal-tfm/gpulock.py's process shape calls it; neither the wrapper nor this test may be listed, the checker's own
           sleeper child must be (since 2026-11-26, 1.5.1 final check B2-8)
  The parts of the 2026-12-03 audit (DESIGN-fit.md section 10):
  export   B1: export='best' exports best.pt only when it is this run's best record, with no best this run's last weights; a best.pt
           newer than the resumed checkpoint without a new best -> FitError and a resume log line (the train verifier's cases A, B, C,
           E and controls D, F, G, H)
  arch     B3: resume refuses another architecture with the same tensors (activation, FFN gate, heads x headDim, norm eps, token
           wiring; a wrapped MlpModel; a plain nn.Sequential's ReLU -> Tanh or an added submodule: the class per module path, second
           round of the 2026-12-03 fixes) naming the field; dropout alone is logged, not refused; an identical model resumes (also a plain one, and
           one trained with EMA and compile); an old checkpoint resumes with a log line
  loss     B2: cand_softmax_ce at common score offsets up to 1e8 = torch cross_entropy and float64; the documented inf / nan rows
  valterms B4: validation with ignored labels at val_batch_size 4 / 2 / 1 / 3: row-weighted without n_terms, one value with it
  (B2 also changed part compile's grad_check: a parameter whose exact gradient is 0 gets an absolute bound instead of the relative one)
Usage: python -B tests/t9_fit_cpu.py   (CPU only; heavy parts under nice by run_all.sh)"""

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import portable as PT  # noqa: E402  (first: its scrub roots are the TMPDIR before any compile_env changes it)
sys.path.insert(0, os.path.join(HERE, "..", "..", "train", "tests", "lib"))
import torch  # noqa: E402
import torch._dynamo  # noqa: E402,F401  (on purpose before any compile_env: it sets TORCHINDUCTOR_CACHE_DIR to torch's default)
import numpy as np  # noqa: E402
import t9_common as C  # noqa: E402

F, nt = C.F, C.nt
torch.set_num_threads(2)
TMP = os.path.join(C.TMP, "cpu")
CACHE_AFTER_DYNAMO_IMPORT = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
from torch._inductor.runtime.cache_dir_utils import default_cache_dir as _dcd  # noqa: E402
DEFAULT_CACHE_AT_START = _dcd()  # torch's default (system temp dir) before any compile_env changed TMPDIR
RES = {}
CHECKS = []


def check(name, ok, **info):
    CHECKS.append({"name": name, "ok": bool(ok), **info})
    print(("ok    " if ok else "FAIL  ") + name + ("  " + json.dumps(info, default=str)[:400] if info else ""), flush=True)
    return ok


def worker(spec):
    p = subprocess.run([C.PY, "-B", os.path.join(HERE, "..", "..", "train", "tests", "lib", "t9_worker.py"), json.dumps(spec)], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    if p.returncode != 0:
        raise RuntimeError(f"worker failed: {PT.scrub(p.stderr)[-2000:]}")  # scrubbed before the cut
    return json.loads(p.stdout.strip().splitlines()[-1])


def toy_trainer(name, **kw):
    rd = os.path.join(TMP, name)
    shutil.rmtree(rd, ignore_errors=True)
    torch.manual_seed(0)
    ffn = kw.pop("ffn", None)  # None: the library default (spec/schema.json; qswiglu since 1.2.0)
    model = kw.pop("model", None) or nt.TfmModel(C.toy_cfg(ffn), dropout=kw.pop("dropout", 0.0), block_backend="torch")
    data = kw.pop("data", None) or C.split(C.toy_data(2048 + 256), 256)
    loss_fn = kw.pop("loss_fn", C.loss_cand)
    dev = kw.pop("device", "cpu")
    cfg = dict(batch_size=128, epochs=1, lr=3e-3, weight_decay=0.05, schedule="onecycle", log_every=1000, export=None)
    cfg.update(kw)
    return F.Trainer(model, loss_fn, data[0], data[1], run_dir=rd, config=F.FitConfig(**cfg), device=dev, echo=False)


# ------------------------------------------------------------------------------------------------ s1
def part_s1():
    tr = toy_trainer("s1", epochs=2)
    r = tr.fit()
    g = r["adam_calls"]
    check("s1 cpu: fused AdamW, only _fused_adam called", tr.impl_expected == "fused" and g["fused"] == r["steps"] * len(tr.opt.param_groups)
          and g["foreach"] == 0 and g["forloop"] == 0, calls=g, steps=r["steps"], groups=len(tr.opt.param_groups))
    # control: the load_state_dict trap and its repair
    torch.manual_seed(0)
    m = nt.TfmModel(C.toy_cfg())
    opt_plain = torch.optim.AdamW(nt.param_groups(m, 0.05), lr=1e-3)  # not fused
    x = C.toy_data(64)
    C.loss_cand(m, x)[0].backward()
    opt_plain.step()
    sd = opt_plain.state_dict()
    opt_f = torch.optim.AdamW(nt.param_groups(m, 0.05), lr=1e-3, fused=True)
    opt_f.load_state_dict(sd)
    before = F.expected_impl(opt_f)
    F._install_impl_counters()
    cnt = {k: 0 for k in F._IMPLS}
    F._COUNT_INTO[0] = cnt
    opt_f.step()
    F._COUNT_INTO[0] = None
    F.fix_after_load(opt_f, True)
    after = F.expected_impl(opt_f)
    cnt2 = {k: 0 for k in F._IMPLS}
    F._COUNT_INTO[0] = cnt2
    opt_f.step()
    F._COUNT_INTO[0] = None
    sdev = {(str(st["step"].device), str(st["step"].dtype)) for st in opt_f.state.values()}
    check("s1 control: load_state_dict of a non-fused checkpoint falls back (counter sees it); fix_after_load repairs",
          before != "fused" and cnt["fused"] == 0 and sum(cnt.values()) == 2 and after == "fused" and cnt2["fused"] == 2
          and sdev == {("cpu", "torch.float32")}, impl_before_fix=before, calls_before_fix=cnt, impl_after_fix=after, calls_after_fix=cnt2)
    return {"calls": g}


# ------------------------------------------------------------------------------------------------ ema
def part_ema():
    tr = toy_trainer("ema", ema_decay=0.993)
    gen = torch.Generator().manual_seed(4)
    ref = [p.detach().clone() for p in tr.ema_params]
    lerp = [p.detach().clone() for p in tr.ema_params]
    d = tr.cfg.ema_decay
    bad = lerp_bad = 0
    tt, ff = torch.ones((), dtype=torch.bool), torch.zeros((), dtype=torch.bool)
    with torch.no_grad():
        for i in range(300):
            for p in tr.params:
                p.add_(torch.randn(p.shape, generator=gen) * 0.1)
            for e, p in zip(ref, tr.params):
                e.mul_(d).add_(p, alpha=1 - d)
            for e, p in zip(lerp, tr.params):
                e.lerp_(p, 1 - d)
            if i % 3 == 2:  # a skipped step: EMA must not move
                snap = [e.clone() for e in tr.ema_params]
                tr._ema_update(ff)
                bad += sum(not torch.equal(a, b) for a, b in zip(snap, tr.ema_params))
                tr._ema_update(tt)
            elif i % 3 == 1:
                tr._ema_update(None)
            else:
                tr._ema_update(tt)
            bad += sum(not torch.equal(a, b) for a, b in zip(ref, tr.ema_params))
            lerp_bad += sum(not torch.equal(a, b) for a, b in zip(ref, lerp))
    check("ema cpu: masked / plain foreach EMA == e.mul_(d).add_(p, alpha=1-d) bit for bit (300 steps); ok=False leaves it unchanged",
          bad == 0, tensor_mismatches=bad, lerp_tensor_mismatches=lerp_bad)
    return {"mismatch": bad, "lerp_mismatch_tensor_steps": lerp_bad}


# ------------------------------------------------------------------------------------------------ sched
def part_sched():
    warnings.filterwarnings("ignore")
    worst = 0
    cases = 0
    for total, pct, lr in ((1000, 0.3, 3e-3), (37, 0.25, 1e-2), (5, 0.3, 1e-3), (1600, 0.1, 5e-4)):
        cfg = F.FitConfig(schedule="onecycle", lr=lr, pct_start=pct)
        S = F.Schedule(cfg, total)
        p = torch.nn.Parameter(torch.zeros(3))
        opt = torch.optim.AdamW([p], lr=lr)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=pct)
        for t in range(total):
            lr_t, b1 = S.at(t)
            g = opt.param_groups[0]
            if lr_t != g["lr"] or b1 != g["betas"][0]:
                worst += 1
            cases += 1
            opt.step()
            sch.step()
    c = F.FitConfig(schedule="cosine", lr=1e-2, warmup_steps=10, min_lr_ratio=0.1)
    S = F.Schedule(c, 100)
    lrs = [S.at(t)[0] for t in range(100)]
    cos_ok = (abs(lrs[9] - 1e-2) < 1e-15 and abs(lrs[0] - 1e-3) < 1e-15 and all(a >= b - 1e-15 for a, b in zip(lrs[9:], lrs[10:]))
              and abs(lrs[-1] - 1e-3) < 2e-5 and lrs[-1] >= 1e-3)
    S2 = F.Schedule(F.FitConfig(schedule="constant", lr=2e-3, warmup_steps=4), 50)
    con_ok = [S2.at(t)[0] for t in range(6)] == [5e-4, 1e-3, 1.5e-3, 2e-3, 2e-3, 2e-3]
    check("sched: onecycle == torch OneCycleLR (lr and beta1, ==); cosine / constant warmup", worst == 0 and cos_ok and con_ok,
          steps_compared=cases, mismatches=worst, cosine_ok=cos_ok, constant_ok=con_ok)
    return {"onecycle_steps_compared": cases, "mismatches": worst}


# ------------------------------------------------------------------------------------------------ sync
def part_sync():
    out = {}
    for fused in (True, False):
        tr = toy_trainer(f"sync-f{int(fused)}", epochs=2, log_every=5, ema_decay=0.9, grad_clip=1.0, fused=fused)
        with C.SyncCounter() as sc:
            r = tr.fit()
        ph = sc.by_phase()
        n_log, n_val = len(r["history"]), len(r["validation"])
        step_calls = sc.total("step")
        log_tolist = ph.get("log", {}).get("tolist@cpu", 0)
        val_tolist = ph.get("val", {}).get("tolist@cpu", 0)
        guard = sc.total("guard-sync")
        unfused = ph.get("opt-unfused", {})
        out[f"fused={fused}"] = {"by_phase": ph, "log_points": n_log, "validations": n_val, "steps": r["steps"]}
        if fused:
            check("sync cpu fused: 0 host reads inside steps; one tolist per log point and per validation", step_calls == 0 and guard == 0
                  and log_tolist == n_log and sum(ph.get("log", {}).values()) == n_log and val_tolist == n_val,
                  step_calls=step_calls, log_points=n_log, log_reads=ph.get("log"), validations=n_val, val_reads=ph.get("val"))
        else:
            check("sync cpu fused=False: the NaN guard reads once per step (documented); the for-loop AdamW reads its CPU step "
                  "counters (CPU tensors only); nothing else inside steps",
                  step_calls == 0 and guard == r["steps"] and all(k.endswith("@cpu") for k in unfused), step_calls=step_calls, guard_reads=guard,
                  steps=r["steps"], forloop_reads=unfused, impl=tr.impl_expected, calls=r["adam_calls"])
    return out


# ------------------------------------------------------------------------------------------------ nan
def nan_case(dev, comp, tag, tmp_root, check_grads=True):
    global TMP
    keep = TMP
    TMP = tmp_root
    data = C.split(C.toy_data(2048 + 256), 256)
    tr = toy_trainer(f"nan-{tag}", data=data, epochs=1, batch_size=64, ema_decay=0.9, grad_clip=1.0, compile=comp, device=dev,
                     check_grads=check_grads)
    TMP = keep
    flag = [None]
    p0 = tr.params[3]

    def hook(p):
        if flag[0] is not None:
            p.grad.view(-1)[0] = flag[0]
    p0.register_post_accumulate_grad_hook(hook)
    plan = {4: ("batch", float("nan")), 9: ("batch", float("inf")), 13: ("grad", float("nan")), 17: ("grad", float("-inf"))}
    tr.model.train()
    tr._t_log = time.perf_counter()
    rep = []
    unchanged_all = True
    moved_after = True
    for s in range(24):
        inj = plan.get(s)
        restore = None
        if inj:
            order = tr.batcher.order(tr.epoch)
            row = int(order[tr.pos * tr.batcher.bs])
            if inj[0] == "batch":
                restore = (row, float(data[0]["xc"][row, 1]))
                data[0]["xc"][row, 1] = inj[1]
            else:
                flag[0] = inj[1]
            snap = C.trainer_dump(tr)
        prev = C.trainer_dump(tr) if (s - 1) in plan else None
        tr._train_step()
        if inj:
            flag[0] = None
            if restore:
                data[0]["xc"][restore[0], 1] = restore[1]
            after = C.trainer_dump(tr)
            dd = C.dump_diff(snap, after)
            unchanged_all &= dd.get("differ", 1) == 0
            rep.append({"step": s, "inject": f"{inj[0]} {inj[1]}", "changed_tensors": dd.get("differ")})
        if prev is not None:
            dd = C.dump_diff(prev, C.trainer_dump(tr))
            moved_after &= dd.get("differ", 0) > 0
    rec = tr._log_point("test")
    fin = C.finite_all(C.trainer_dump(tr))
    ok = unchanged_all and moved_after and rec["skipped"] == 4 and C.math_ok(rec["loss"]) and fin
    return ok, {"injections": rep, "skipped_reported": rec["skipped"], "loss_after": rec["loss"], "all_finite": fin,
                "next_step_trains": moved_after, "compile": tr.compile_stats() and {k: tr.compile_stats()[k] for k in ("graphs", "graph_breaks")}}


def part_nan():
    out = {}
    for comp in (False, True):
        ok, info = nan_case("cpu", comp, f"cpu-c{int(comp)}", TMP)
        out[f"compile={comp}"] = info
        check(f"nan cpu compile={comp}: params, exp_avg, exp_avg_sq, step, EMA unchanged on NaN / Inf batch and gradient steps; training continues",
              ok, **info)
    ok, info = nan_case("cpu", False, "cpu-nocheck-clip", TMP, check_grads=False)
    out["check_grads=False, grad_clip=1"] = info
    check("nan cpu check_grads=False + grad_clip (review F3): a NaN / Inf gradient with a finite loss is still skipped (the clip norm "
          "guards); nothing changes on that step, training continues, all finite", ok, **info)
    return out


# ------------------------------------------------------------------------------------------------ resume
def resume_case(tag, comp, dropout, nan_rows=(), resume_extra=None, device="cpu"):
    """U = uninterrupted, S = stop at step 29, R = resume of S in a new process (resume_extra: run-only config changes)."""
    base = os.path.join(TMP, f"resume-{tag}")
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base)
    sp = dict(device=device, compile=comp, dropout=dropout, epochs=3, nan_rows=list(nan_rows))
    U = worker(dict(sp, run_dir=os.path.join(base, "U"), dump=os.path.join(base, "U.pt")))
    S = worker(dict(sp, run_dir=os.path.join(base, "R"), dump=os.path.join(base, "S.pt"), stop_at=29))
    R = worker(dict(sp, **(resume_extra or {}), run_dir=os.path.join(base, "R"), dump=os.path.join(base, "R.pt"), resume=True))
    du, ds, dr = (torch.load(os.path.join(base, f"{x}.pt"), weights_only=True) for x in "USR")
    diff = C.dump_diff(du["state"], dr["state"])
    order_ok = du["order"] == ds["order"] + dr["order"]
    skips_ok = du["skipped"] == dr["skipped"] and (not nan_rows or 0 < ds["skipped"] < dr["skipped"])
    ok = (diff.get("differ") == 0 and order_ok and du["lr"] == dr["lr"] and du["b1"] == dr["b1"] and du["t"] == dr["t"]
          and S["status"] == "stopped" and R["t_start"] == 29 and R["status"] == "done" and skips_ok)
    return ok, {"diff": diff, "order_equal": order_ok, "batches": len(du["order"]), "lr": [du["lr"], dr["lr"]], "b1": [du["b1"], dr["b1"]],
                "stop_at": 29, "t": du["t"], "skipped": {"uninterrupted": du["skipped"], "at_stop": ds["skipped"], "resumed_end": dr["skipped"]},
                "nan_rows": list(nan_rows), "resume_changes": resume_extra, "resumed": R}


def part_resume():
    out = {}
    ok, info = resume_case("eager", False, 0.1, resume_extra={"val_every": 5, "ckpt_every": 11})
    R = info["resumed"]
    groups = len(R["groups_after_load"])
    check("resume cpu (dropout 0.1, EMA, onecycle, clip; resume changes val_every / ckpt_every): uninterrupted == stop at 29 + resume "
          "in a new process, bit for bit", ok, **{k: v for k, v in info.items() if k != "resumed"})
    check("s1 cpu new process: after resume still fused (flags, state['step'] cpu float32, only _fused_adam calls)",
          all(g == {"fused": True, "foreach": None} for g in R["groups_after_load"]) and R["steps_after_load"] == [["cpu", "torch.float32"]]
          and R["impl_calls_this_process"]["fused"] == (R["t_end"] - R["t_start"]) * groups and R["impl_calls_this_process"]["forloop"] == 0
          and R["impl_calls_this_process"]["foreach"] == 0 and R["defaults_fused"] is True,
          groups=R["groups_after_load"], step_placement=R["steps_after_load"], calls=R["impl_calls_this_process"])
    out["eager"] = {k: v for k, v in info.items() if k != "resumed"}
    out["s1_new_process"] = R
    ok2, info2 = resume_case("compile", True, 0.1, nan_rows=(3, 700, 1500))
    out["compile"] = {k: v for k, v in info2.items() if k != "resumed"}
    check("resume cpu with compile + dropout 0.1 + NaN rows (skips before and after the stop): bit for bit, same skip counts", ok2,
          **out["compile"])
    base = os.path.join(TMP, "resume-eager")
    U2 = worker(dict(device="cpu", dropout=0.1, epochs=3, run_dir=os.path.join(base, "U2"), dump=os.path.join(base, "U2.pt")))  # noqa: F841
    d2 = C.dump_diff(torch.load(os.path.join(base, "U.pt"), weights_only=True)["state"], torch.load(os.path.join(base, "U2.pt"), weights_only=True)["state"])
    out["two_uninterrupted"] = d2
    check("determinism floor cpu: two uninterrupted runs bit for bit", d2.get("differ") == 0, diff=d2)
    # resuming with other speed settings is refused
    try:
        torch.manual_seed(0)
        F.Trainer(nt.TfmModel(C.toy_cfg()), C.loss_cand, C.split(C.toy_data(2048 + 256), 256)[0], run_dir=os.path.join(base, "R"),
                  config=F.FitConfig(batch_size=128, epochs=3, seed=5, lr=3e-3, weight_decay=0.05, schedule="onecycle", ema_decay=0.9,
                                     grad_clip=1.0, log_every=7, fused=False, export=None), device="cpu", resume=True, echo=False)
        refused = False
    except F.SettingsMismatch as e:
        refused = "fused" in str(e)
    check("resume with fused=False from a fused checkpoint is refused (SettingsMismatch)", refused)
    # another CPU thread count (review F1): refused on resume; a change during a run is a FitError at the next log point
    torch.set_num_threads(1)
    try:
        torch.manual_seed(0)
        F.Trainer(nt.TfmModel(C.toy_cfg()), C.loss_cand, C.split(C.toy_data(2048 + 256), 256)[0], run_dir=os.path.join(base, "R"),
                  config=F.FitConfig(batch_size=128, epochs=3, seed=5, lr=3e-3, weight_decay=0.05, schedule="onecycle", ema_decay=0.9,
                                     grad_clip=1.0, log_every=7, export=None), device="cpu", resume=True, echo=False)
        thr_refused = None
    except F.SettingsMismatch as e:
        thr_refused = str(e)[:200]
    finally:
        torch.set_num_threads(2)
    tr = toy_trainer("threads-change", log_every=4)
    tr.model.train()
    tr._t_log = time.perf_counter()
    for _ in range(4):
        tr._train_step()
    torch.set_num_threads(3)
    try:
        tr._log_point("test")
        mid = None
    except F.FitError as e:
        mid = str(e)[:200]
    finally:
        torch.set_num_threads(2)
    check("resume with another CPU thread count is refused (SettingsMismatch on cpu_threads); a thread change during a run is a FitError",
          thr_refused is not None and "cpu_threads" in thr_refused and mid is not None and "num_threads" in mid,
          resume_error=thr_refused, mid_run_error=mid, settings_threads=tr.settings["cpu_threads"])
    out["threads"] = {"resume_error": thr_refused, "mid_run_error": mid}
    return out


# ------------------------------------------------------------------------------------------------ compile
def part_compile():
    out = {}
    b = C.toy_data(96, seed=9)
    rows = {}
    trs = []
    for kind in ("relu", "swiglu", "rswiglu", "qswiglu"):  # trs[2] (rswiglu) is used below
        mk = lambda kind=kind: toy_trainer(f"compile-{kind}", ffn=kind, compile=True)  # noqa: E731
        g, tr = C.grad_check(mk, None, C.loss_cand, b, "cpu")
        rows[f"tfm-{kind}"] = g
        trs.append(tr)
    bm = C.mlp_data(96, seed=9)
    for act in ("relu", "rsilu", "qsilu", "tanh"):  # qsilu: the MLP activation of 1.4.0; tanh: of 1.6.0 (float32: torch.tanh)
        def mk(act=act):
            torch.manual_seed(0)
            return toy_trainer(f"compile-mlp-{act}", model=nt.MlpModel(C.mlp_cfg(act)), data=C.split(C.mlp_data(2048), 256), loss_fn=C.loss_mlp, compile=True)
        g, tr = C.grad_check(mk, None, C.loss_mlp, bm, "cpu")
        rows[f"mlp-{act}"] = g
        trs.append(tr)
    out["grad"] = rows
    gok = all(r["ok"] and r["compile"]["graphs"] == 1 and r["compile"]["graph_breaks"] == 0 for r in rows.values())
    check("compile cpu: fullgraph for relu / swiglu / rswiglu / qswiglu TfmModel and MlpModel (relu, rsilu, qsilu, tanh); 1 graph, no breaks; "
          "gradient vs float64 as good as eager", gok, **{k: {kk: (round(v[kk], 10) if isinstance(v[kk], float) else v[kk])
                                                           for kk in ("ok", "grad_rel_total_compiled", "grad_rel_total_eager", "params_over")}
                                                       for k, v in rows.items()})
    # a new batch shape: loud error, no second graph
    tr = trs[2]
    bb = {k: v[:50] for k, v in b.items()}
    try:
        tr._call_fwd(bb)
        err = err_rec = None
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:160]}"
        err_rec = f"{type(e).__name__}: {PT.scrub(str(e))[:160]}"  # the stored copy: scrubbed, then cut; the check reads err
    st = tr.compile_stats()
    check("compile cpu: a new batch shape is a loud error (recompile limit 1 + fail_on_recompile_limit_hit)", err is not None
          and ("RecompileLimit" in err or "recompile" in err.lower()) and st["graphs"] == 1, error=err_rec, graphs=st["graphs"])
    out["new_shape_error"] = err_rec
    # cache dir: torch._dynamo was imported first (it set TORCHINDUCTOR_CACHE_DIR to torch's default)
    from torch._inductor.runtime.cache_dir_utils import cache_dir
    import torch._inductor.config as IC
    want = os.environ["TORCHINDUCTOR_CACHE_DIR"]  # set by the last compiling trainer (each trainer sets its own, review F2)
    first = CACHE_AFTER_DYNAMO_IMPORT
    check("compile cpu: inductor cache in the run dir although torch._dynamo was imported first; TMPDIR in the run dir; 1 compile thread",
          (first is None or os.path.abspath(first) == os.path.abspath(DEFAULT_CACHE_AT_START)) and os.path.realpath(cache_dir()) == os.path.realpath(want)
          and os.path.realpath(want).startswith(os.path.realpath(TMP) + os.sep) and want.endswith("inductor-cache")
          and os.environ["TMPDIR"].startswith(os.path.join(TMP, "compile-")) and os.environ["TORCHINDUCTOR_COMPILE_THREADS"] == "1"
          and IC.compile_threads == 1 and os.path.isdir(want) and len(os.listdir(want)) > 0,
          after_dynamo_import=first, cache_dir=cache_dir(), tmpdir=os.environ["TMPDIR"])
    per = {}
    for tr_ in trs:
        env = tr_.compile_rec["env"]
        own = os.path.join(tr_.run_dir, "inductor-cache")
        per[os.path.basename(tr_.run_dir)] = {"env": env["TORCHINDUCTOR_CACHE_DIR"] == own, "source": env["cache_source"],
                                               "files": sum(len(f) for _, _, f in os.walk(own))}
    ex_dir = os.path.join(TMP, "explicit-cache")
    tr_x = toy_trainer("compile-explicit", compile=True, compile_cache_dir=ex_dir)
    ex = tr_x.compile_rec["env"]
    check("compile cpu (review F2): every compiling trainer of the process has its cache in its own run dir (env + files); an explicit "
          "compile_cache_dir wins over the variable an earlier trainer set",
          all(v["env"] and v["files"] > 0 and v["source"] == "run dir" for v in per.values()) and ex["TORCHINDUCTOR_CACHE_DIR"] == ex_dir
          and ex["cache_source"].startswith("explicit") and os.environ["TORCHINDUCTOR_CACHE_DIR"] == ex_dir, trainers=per, explicit=ex)
    out["cache_dirs"] = {"trainers": per, "explicit": ex}
    ch = C.child_processes()
    check("compile cpu: no compile worker subprocesses", not ch, children=ch)
    # refusals
    refused = {}
    for var, val in (("TORCH_LOGS", "recompiles"), ("TORCH_COMPILE_DEBUG", "1"), ("TORCH_COMPILE_DEBUG_DIR", os.path.join(TMP, "dbg")),
                     ("TORCH_TRACE", os.path.join(TMP, "trace")), ("TORCHDYNAMO_DISABLE", "1")):
        os.environ[var] = val
        try:
            toy_trainer(f"refuse-{var}", compile=True)
            refused[var] = False
        except F.FitError:
            refused[var] = True
        finally:
            del os.environ[var]
    torch._dynamo.config.suppress_errors = True
    try:
        toy_trainer("refuse-suppress", compile=True)
        refused["suppress_errors"] = False
    except F.FitError:
        refused["suppress_errors"] = True
    finally:
        torch._dynamo.config.suppress_errors = False
    check("compile: refuses TORCH_LOGS, TORCH_COMPILE_DEBUG(_DIR), TORCH_TRACE, TORCHDYNAMO_DISABLE, suppress_errors", all(refused.values()), **refused)
    return out


# ------------------------------------------------------------------------------------------------ e2e + export -> JS
def run_js(model_json, X_ctx, X_cand, out):
    flat = []
    ks = []
    for i in range(X_ctx.shape[0]):
        flat.append(X_ctx[i].reshape(-1))
        if X_cand is not None:
            flat.append(X_cand[i].reshape(-1))
            ks.append(int(X_cand.shape[1]))
    np.concatenate(flat).astype("<f4").tofile(out + ".in")
    job = {"items": [{"model": model_json, "in": out + ".in", "out": out, "contexts": int(X_ctx.shape[0]), "k": ks or None}]}
    json.dump(job, open(out + ".job.json", "w"))
    subprocess.run(["node", os.path.join(HERE, "lib", "run-js.js"), out + ".job.json"], check=True)
    meta = json.load(open(out + ".json"))
    if "error" in meta:
        raise RuntimeError(meta["error"])
    return np.fromfile(out, dtype="<f4").astype(np.float64)


def emu_ref(model, xc, xk):
    m = copy.deepcopy(model).double()
    m.emulate_f32 = True
    m.eval()
    with torch.no_grad():
        if xk is None:
            return m(torch.from_numpy(xc).double()).numpy().reshape(-1)
        return m(torch.from_numpy(xc).double(), torch.from_numpy(xk).double()).cand.numpy().reshape(-1)


def part_e2e():
    THR = 0.30
    data = C.toy_data(8192 + 1024, seed=3)
    tr = toy_trainer("e2e", data=C.split(data, 1024), epochs=6, lr=5e-3, ema_decay=0.98, grad_clip=1.0, log_every=64, export="best",
                     export_name="toy-e2e")
    r = tr.fit()
    v0 = math.log(5)
    best = r["best"]["metric"]
    check(f"e2e cpu: toy task learns (best val loss < {THR}; chance = ln 5 = {v0:.3f})", best < THR, best_val_loss=best,
          val=[(v["step"], round(v["loss"], 4), round(v.get("acc", 0), 4)) for v in r["validation"]], skipped=r["skipped"])
    exp = r["export"]
    m = nt.load(exp["json"])
    rng = np.random.default_rng(7)
    xc = rng.normal(size=(24, 12)).astype(np.float32)
    xk = rng.normal(size=(24, 5, 4)).astype(np.float32)
    y_js = run_js(exp["json"], xc, xk, os.path.join(TMP, "e2e", "js.out"))
    y_emu = emu_ref(m, xc, xk)
    with torch.no_grad():
        y32 = m(torch.from_numpy(xc), torch.from_numpy(xk)).cand.numpy().reshape(-1).astype(np.float64)
    e_emu = float(np.max(np.abs(y_js - y_emu) / (1 + np.abs(y_emu))))
    e_32 = float(np.max(np.abs(y_js - y32) / (1 + np.abs(y32))))
    # the exported weights are the best checkpoint's (EMA here): compare with best.pt
    bp = torch.load(os.path.join(tr.run_dir, "best.pt"), weights_only=True)
    same_w = all(torch.equal(bp["model"][k].float(), v) for k, v in m.state_dict().items() if k in bp["model"])
    # MLP: export -> JS too
    torch.manual_seed(0)
    trm = toy_trainer("e2e-mlp", model=nt.MlpModel(C.mlp_cfg("rsilu")), data=C.split(C.mlp_data(4096), 512), loss_fn=C.loss_mlp, epochs=3,
                      lr=5e-3, export="last", export_name="mlp-e2e")
    rm = trm.fit()
    mm = nt.load(rm["export"]["json"])
    xm = rng.normal(size=(16, 12)).astype(np.float32)
    ym_js = run_js(rm["export"]["json"], xm, None, os.path.join(TMP, "e2e-mlp", "js.out"))
    ym_emu = emu_ref(mm, xm, None)
    e_mlp = float(np.max(np.abs(ym_js - ym_emu) / (1 + np.abs(ym_emu))))
    check("e2e: export -> infer/js/tfm.js == float32-storage-point PyTorch (T3 emu gate 1e-6 * (1 + |y|)); exported = best.pt weights",
          e_emu <= 1e-6 and e_mlp <= 1e-6 and same_w, tfm_emu_err=e_emu, tfm_f32_err=e_32, mlp_emu_err=e_mlp, outputs=int(y_js.size + ym_js.size),
          exported_weights=exp["weights"], modelId=exp["modelId"])
    return {"threshold": THR, "best_val_loss": best, "chance": v0, "js_emu_err": e_emu, "js_f32_err": e_32, "mlp_js_emu_err": e_mlp,
            "export": exp, "ms_per_step_median": r["ms_per_step_median"]}


# ------------------------------------------------------------------------------------------------ config errors
def part_config():
    errs, recs = {}, {}  # recs: the stored copies, scrubbed before the cut; the check reads errs

    def expect(name, fn):
        try:
            fn()
            errs[name] = recs[name] = "no error"
        except F.FitError as e:
            errs[name] = "FitError: " + str(e)[:120]
            recs[name] = "FitError: " + PT.scrub(str(e))[:120]
        except Exception as e:  # noqa: BLE001
            errs[name] = f"{type(e).__name__}: {str(e)[:120]}"
            recs[name] = f"{type(e).__name__}: {PT.scrub(str(e))[:120]}"
    d640 = C.split(C.toy_data(640 + 64), 64)
    expect("onecycle pct_start 0.1 x 10 steps (zero-length phase)", lambda: toy_trainer("cfg-onecycle", data=d640, batch_size=64, pct_start=0.1))
    expect("onecycle pct_start 1.0", lambda: toy_trainer("cfg-onecycle1", pct_start=1.0))
    nd = C.split(C.toy_data(1024 + 128), 128)
    nd = ({"xc": nd[0]["xc"].numpy(), "xk": nd[0]["xk"], "y": nd[0]["y"]}, nd[1])
    expect("numpy array in the data", lambda: toy_trainer("cfg-numpy", data=nd))
    expect("val_every 0", lambda: toy_trainer("cfg-ve0", val_every=0))
    expect("ckpt_every -1", lambda: toy_trainer("cfg-ce", ckpt_every=-1))
    expect("grad_clip 0", lambda: toy_trainer("cfg-gc0", grad_clip=0.0))
    expect("lr 0", lambda: toy_trainer("cfg-lr0", lr=0.0))
    check("config: zero-length onecycle phase, numpy data, val_every 0, ckpt_every -1, grad_clip 0, lr 0 -> FitError (reviews F6, F7)",
          all(v.startswith("FitError") for v in errs.values()), **recs)
    return recs


# ------------------------------------------------------------------------------------------------ settings
def part_settings():
    a = os.path.join(TMP, "s1", "results.json")
    b = os.path.join(TMP, "e2e", "results.json")
    c = os.path.join(TMP, "compile-relu")
    rc = json.load(open(a))
    rc["settings"]["compile"] = True
    os.makedirs(c, exist_ok=True)
    cpath = os.path.join(c, "results-fake.json")
    json.dump(rc, open(cpath, "w"))
    same = F.check_same_settings(a, b)
    try:
        F.check_same_settings(a, cpath)
        refused = False
    except F.SettingsMismatch:
        refused = True
    env = dict(os.environ, PYTHONPATH=os.path.join(C.ROOT, "python"), PYTHONDONTWRITEBYTECODE="1")
    p1 = subprocess.run([C.PY, "-B", "-m", "nnx_tfm.fit", "same-settings", a, b], capture_output=True, text=True, env=env)
    p2 = subprocess.run([C.PY, "-B", "-m", "nnx_tfm.fit", "same-settings", a, cpath], capture_output=True, text=True, env=env)
    rt = json.load(open(a))
    rt["settings"]["cpu_threads"] = 4
    tpath = os.path.join(c, "results-threads4.json")
    json.dump(rt, open(tpath, "w"))
    try:
        F.check_same_settings(a, tpath)
        thr_refused = False
    except F.SettingsMismatch as e:
        thr_refused = "cpu_threads" in str(e)
    ck = F.load_settings(os.path.join(TMP, "s1", "ckpt-last.pt"))
    check("settings: same runs pass, compile on vs off refused (function and CLI), another CPU thread count refused; checkpoints "
          "carry the settings",
          same and refused and thr_refused and p1.returncode == 0 and p2.returncode == 1 and ck == rc["settings"] | {"compile": False}
          and rc["settings"]["cpu_threads"] == 2,
          cli_same=p1.stdout.strip()[:200], cli_diff=p2.stdout.strip()[:200])


# ------------------------------------------------------------------------------------------------ export (2026-12-03 audit, B1)
class Crash(Exception):
    pass


def b1_loss(st):
    """Training: mean(output) of C.small_mlp_cfg() (d/dw = d/db = 1: Adam lr 1e-3 moves both by about -1e-3 per step); raises Crash
    in training call st['crash'] (counted in st['n']). Validation rows (key 't'): (weight - st['vt'])^2, or mean(output)."""
    def loss_fn(m, b):
        if "t" in b:
            y = m(b["x"])
            return (m.layers[0].weight.reshape(()) - st["vt"]) ** 2 + 0 * y.sum() if st["vt"] is not None else y.mean()
        st["n"] += 1
        if st["crash"] is not None and st["n"] == st["crash"]:
            raise Crash(f"simulated crash in training step {st['n']}")
        return m(b["x"]).mean()
    return loss_fn


def b1_data(n, val=False, nan=False):
    x = torch.ones(n, 1) * (float("nan") if nan else 1.0)
    return {"x": x, "t": torch.zeros(n)} if val else {"x": x}


def b1_run(rd, init, train_rows, val, st, resume=False, **kw):
    """One Trainer.fit in rd: returns (trainer, results or the exception it raised)."""
    cfg = dict(batch_size=1, epochs=1, lr=1e-3, log_every=1000, export="best", export_name="m")
    cfg.update(kw)
    tr = F.Trainer(F_mlp(init), b1_loss(st), b1_data(train_rows), val, run_dir=rd, config=F.FitConfig(**cfg), device="cpu",
                   resume=resume, echo=False)
    try:
        r = tr.fit()
    except (Crash, F.FitError) as e:
        r = e
    F._PHASE[0] = "idle"  # a crash inside a step leaves the phase "step" behind
    tr.close()
    return tr, r


def F_mlp(init):
    return C.filled(nt.MlpModel(C.small_mlp_cfg()), init)


def b1_exported(tr, r):
    """(export record, exported weights == this trainer's final weights, == best.pt's weights)"""
    m = nt.load(r["export"]["json"])
    live = {k: v.detach().cpu() for k, v in tr.model.state_dict().items()}
    bp = os.path.join(tr.run_dir, "best.pt")
    bw = torch.load(bp, weights_only=True)["model"] if os.path.exists(bp) else None
    sd = m.state_dict()
    return (r["export"]["weights"], all(torch.equal(sd[k], live[k]) for k in sd),
            bw is not None and all(torch.equal(sd[k], bw[k]) for k in sd), [round(float(v), 6) for v in sd.values()])


def b1_log(rd):
    with open(os.path.join(rd, "log.txt")) as f:
        return f.read()


def part_export():
    """B1: export='best' exports best.pt only when it is this run's best record; with no best, this run's last weights. The train
    verifier's cases A, B, C (a best.pt left by an earlier attempt that crashed before its first checkpoint; this run has no best)
    and E (best.pt written after the checkpoint a run resumed from; no new best after the resume), controls D (finite validation),
    F (export='last'), G (E's deterministic replay rewrites best.pt) and H (G from a checkpoint without the 'arch' record)."""
    base = os.path.join(TMP, "export")
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base)
    res, ok = {}, True
    for tag, resume, val, export in (("A", True, None, "best"), ("B", False, None, "best"), ("C", True, b1_data(2, val=True, nan=True), "best"),
                                     ("D", True, b1_data(2, val=True), "best"), ("F", True, None, "last")):
        rd = os.path.join(base, tag)
        st = {"n": 0, "crash": 2, "vt": None}
        _, r1 = b1_run(rd, 1.0, 4, b1_data(2, val=True), st, val_every=1)  # validates after step 1 (best.pt), crashes in step 2
        files1 = sorted(os.listdir(rd))
        st = {"n": 0, "crash": None, "vt": None}
        tr, r = b1_run(rd, 2.0, 3, val, st, resume=resume, export=export)
        if isinstance(r, Exception):
            res[tag] = {"error": f"{type(r).__name__}: {PT.scrub(str(r))[:200]}"}
            ok = False
            continue
        src, eq_live, eq_best, w = b1_exported(tr, r)
        want = {"A": "last (no validation: no best)", "B": "last (no validation: no best)", "C": "last (no validation: no best)",
                "D": "best (model at step 3)", "F": "last"}[tag]
        good = isinstance(r1, Crash) and files1 == ["best.pt", "log.txt"] and src == want and eq_live and (eq_best if tag == "D" else True)
        ok &= good
        res[tag] = {"ok": good, "export": src, "exported_eq_trained": eq_live, "exported": w}
    for tag in ("E", "G", "H"):
        rd = os.path.join(base, tag)
        st = {"n": 0, "crash": 7, "vt": 0.9945}
        b1_run(rd, 1.0, 8, b1_data(1, val=True), st, val_every=2, ckpt_every=4)  # vals at 2, 4, 6 improve; ckpt at 4; crash in 7
        ck = os.path.join(rd, "ckpt-last.pt")
        rec = (torch.load(ck, weights_only=True)["best"]["step"], torch.load(os.path.join(rd, "best.pt"), weights_only=True)["step"])
        if tag == "H":  # the checkpoint as a fit without the 'arch' record wrote it
            d = torch.load(ck, weights_only=True)
            d.pop("arch", None)
            torch.save(d, ck)
        st = {"n": 0, "crash": None, "vt": 0.9945}
        # E: val_every None (run-only) -> the end validation at step 8 does not beat step 4; G, H: the same val_every replays step 6
        tr, r = b1_run(rd, 5.0, 8, b1_data(1, val=True), st, resume=True, val_every=None if tag == "E" else 2, ckpt_every=4)
        log = b1_log(rd)
        noted = "best.pt holds" in log and "not this checkpoint's best" in log
        if tag == "E":
            good = (rec == (4, 6) and isinstance(r, F.FitError) and "export='last'" in str(r) and noted and tr.best["step"] == 4
                    and not os.path.exists(os.path.join(rd, "export")))
            res[tag] = {"ok": good, "ckpt_best_step, best.pt_step": rec, "error": f"{type(r).__name__}: {PT.scrub(str(r))[:220]}",
                        "resume_log_line": noted}
        else:
            if isinstance(r, Exception):
                res[tag] = {"error": f"{type(r).__name__}: {PT.scrub(str(r))[:200]}"}
                ok = False
                continue
            src, _, eq_best, w = b1_exported(tr, r)
            unchecked = "architecture not checked" in log
            good = (rec == (4, 6) and src == "best (model at step 6)" and eq_best and noted and tr.resumed_from["t"] == 4
                    and unchecked == (tag == "H"))
            res[tag] = {"ok": good, "export": src, "exported_eq_best_pt": eq_best, "exported": w, "resume_log_line": noted,
                        "arch_not_checked_line": unchecked}
        ok &= good
    check("export (2026-12-03 audit, B1): with no best in this run (a best.pt left by a crashed attempt; resume and fresh start; NaN "
          "validations) the trained weights are exported as 'last (no validation: no best)'; best.pt newer than the resumed checkpoint and no "
          "new best -> FitError naming export='last' and a resume log line; controls: finite validation, export='last', the deterministic "
          "replay and an old checkpoint export the right weights", ok, **res)
    return res


# ------------------------------------------------------------------------------------------------ arch (2026-12-03 audit, B3)
def b3_tfm(dropout=0.0, ffn="qswiglu", heads=2, eps=None, swap_cols=False, d=16):
    cfg = C.toy_cfg(ffn, d=d, heads=heads)
    if eps is not None:
        cfg["norm"] = {"eps": eps}
    if swap_cols:  # token 0 reads columns 4..8 and token 1 columns 0..4: same tensors, other wiring
        t = cfg["tokens"]["ctx"]
        t[0]["parts"][0]["cols"], t[1]["parts"][0]["cols"] = [[4, 8]], [[0, 4]]
    torch.manual_seed(0)
    return nt.TfmModel(cfg, dropout=dropout, block_backend="torch")


def b3_case(rd, kind, make_a, make_b, before_save=None, strip=False, fit_extra=None):
    """A: one update and a checkpoint (fit(stop_at=1)); B: a Trainer with make_b() resumes it. -> (error or None, log.txt)
    fit_extra: more FitConfig fields for both (e.g. ema_decay, compile)."""
    shutil.rmtree(rd, ignore_errors=True)
    if kind == "mlp":
        loss, data = (lambda m, b: m(b["x"]).mean()), {"x": torch.ones(4, 1)}
    else:
        g = torch.Generator().manual_seed(3)
        loss, data = (lambda m, b: m(b["xc"], b["xk"]).cand[..., 0].mean()), {"xc": torch.randn(8, 12, generator=g),
                                                                              "xk": torch.randn(8, 5, 4, generator=g)}
    cfg = F.FitConfig(batch_size=2, epochs=1, lr=1e-3, log_every=1000, export=None, **(fit_extra or {}))
    a = make_a()
    ta = F.Trainer(a, loss, data, run_dir=rd, config=cfg, device="cpu", echo=False)
    if before_save:
        before_save(a)
    ta.fit(stop_at=1)
    ta.close()
    if strip:  # the checkpoint as a fit without the 'arch' record wrote it
        ck = os.path.join(rd, "ckpt-last.pt")
        d = torch.load(ck, weights_only=True)
        d.pop("arch", None)
        torch.save(d, ck)
    err = None
    try:
        F.Trainer(make_b(), loss, data, run_dir=rd, config=cfg, device="cpu", resume=True, echo=False).close()
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    return err, b1_log(rd)


def part_arch():
    """B3: resume refuses a model whose architecture differs from the checkpoint's although the tensor names and shapes agree (the
    train verifier's table, a wrapped MlpModel; a plain nn.Sequential ReLU -> Tanh and a submodule added, by the class per module
    path), names the differing fields (for a class: the path and both classes); a dropout change alone is allowed and logged; an
    identical model resumes (also a plain one, and a TfmModel trained with EMA and compile: the record is the caller's model's); a
    checkpoint without the 'arch' record (older fit) resumes with a log line."""
    base = os.path.join(TMP, "arch")
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base)
    mlp = lambda act, v: C.filled(nt.MlpModel(C.small_mlp_cfg(act, hidden=(1,), bias=False)), v)  # noqa: E731
    plain = lambda *mods: torch.nn.Sequential(torch.nn.Linear(1, 1), *mods)  # noqa: E731  (no nnx-tfm module in it)
    refused = (  # (name, kind, A, B, a field the message must name, or a tuple of texts it must contain)
        ("mlp-relu-to-tanh", "mlp", lambda: mlp("relu", 1.0), lambda: mlp("tanh", 3.0), "config[''].act"),
        ("mlp-relu-to-rsilu", "mlp", lambda: mlp("relu", 1.0), lambda: mlp("rsilu", 3.0), "config[''].act"),
        ("mlp-relu-to-qsilu", "mlp", lambda: mlp("relu", 1.0), lambda: mlp("qsilu", 3.0), "config[''].act"),
        ("tfm-qswiglu-to-swiglu", "tfm", b3_tfm, lambda: b3_tfm(ffn="swiglu"), "config[''].ffn"),
        ("tfm-qswiglu-to-rswiglu", "tfm", b3_tfm, lambda: b3_tfm(ffn="rswiglu"), "config[''].ffn"),
        ("tfm-heads2-to-heads4", "tfm", b3_tfm, lambda: b3_tfm(heads=4), "config[''].attention"),
        ("tfm-eps-1e-5-to-1e-2", "tfm", b3_tfm, lambda: b3_tfm(eps=1e-2), "config[''].norm"),
        ("tfm-token-cols-swapped", "tfm", b3_tfm, lambda: b3_tfm(swap_cols=True), "config[''].tokens"),
        ("control-tfm-qswiglu-to-relu", "tfm", b3_tfm, lambda: b3_tfm(ffn="relu"), "config[''].ffn"),
        ("control-tfm-d16-to-d8", "tfm", b3_tfm, lambda: b3_tfm(d=8), "config[''].d"),
        ("wrapped-mlp-relu-to-tanh", "mlp", lambda: C.Wrap("relu"), lambda: C.Wrap("tanh"), "config['net'].act"),
        ("plain-sequential-relu-to-tanh", "mlp", lambda: plain(torch.nn.ReLU()), lambda: plain(torch.nn.Tanh()),
         ("\"modules['1']\": ('ReLU', 'Tanh')",)),
        ("plain-sequential-submodule-added", "mlp", lambda: plain(torch.nn.ReLU()), lambda: plain(torch.nn.ReLU(), torch.nn.Identity()),
         ("\"modules['2']\": (None, 'Identity')",)))
    res, ok = {}, True
    for name, kind, ma, mb, field in refused:
        err, _ = b3_case(os.path.join(base, name), kind, ma, mb)
        good = err is not None and err.startswith("FitError: resume into another model") and \
            all(f in err for f in (field if isinstance(field, tuple) else (field,)))
        ok &= good
        res[name] = {"refused": good, "error": err and PT.scrub(err)[:240]}
    accepted = (  # (name, kind, A, B, before_save, strip, the log line wanted (or None: neither note)[, more FitConfig fields])
        ("tfm-dropout-0-to-0.5", "tfm", b3_tfm, lambda: b3_tfm(dropout=0.5), None, False, "dropout changed on resume"),
        ("wrapped-runtime-dropout-0.5-to-0.1", "mlp", lambda: C.Wrap("relu"), lambda: C.Wrap("relu"), lambda m: setattr(m.drop, "p", 0.1),
         False, "dropout changed on resume"),
        ("tfm-identical-dropout-0.1", "tfm", lambda: b3_tfm(dropout=0.1), lambda: b3_tfm(dropout=0.1), None, False, None),
        ("old-checkpoint-without-arch", "tfm", b3_tfm, b3_tfm, None, True, "architecture not checked"),
        ("plain-sequential-identical", "mlp", lambda: plain(torch.nn.ReLU()), lambda: plain(torch.nn.ReLU()), None, False, None),
        ("tfm-identical-ema-compile", "tfm", b3_tfm, b3_tfm, None, False, None, {"ema_decay": 0.9, "compile": True}))
    for name, kind, ma, mb, bs, strip, line, *extra in accepted:
        err, log = b3_case(os.path.join(base, name), kind, ma, mb, before_save=bs, strip=strip, fit_extra=extra[0] if extra else None)
        notes = [s for s in ("dropout changed on resume", "architecture not checked") if s in log]
        good = err is None and notes == ([line] if line else [])
        ok &= good
        res[name] = {"accepted": err is None, "error": err and PT.scrub(err)[:240], "log_notes": notes}
    check("arch (2026-12-03 audit, B3): resume refuses another architecture with the same tensors (MLP act relu -> tanh / rsilu / qsilu, "
          "TfmModel ffn qswiglu -> swiglu / rswiglu, heads 2 -> 4, norm eps, token wiring; an MlpModel inside a wrapper; a plain "
          "nn.Sequential ReLU -> Tanh, a submodule added) naming the field; a dropout change alone resumes with a log line; an "
          "identical model resumes (plain; with EMA and compile); a checkpoint without the record resumes with a log line", ok, **res)
    return res


# ------------------------------------------------------------------------------------------------ loss (2026-12-03 audit, B2)
def part_loss(dev="cpu"):
    """B2: cand_softmax_ce at large common score offsets (1e4, 1e8, -1e8; K = 2 rows and masked K = 8 rows) equals torch's
    cross_entropy and a float64 reference (loss and gradient); the documented special rows keep their values (masked-out target:
    inf; no real candidate: nan; gradients)."""
    g = torch.Generator().manual_seed(11)
    k2 = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-0.3, 0.2]])
    k8 = torch.randn(16, 8, generator=g)
    y2, y8 = torch.tensor([0, 0, 1, 1]), torch.randint(0, 8, (16,), generator=g)
    m8 = torch.rand(16, 8, generator=g) < 0.7
    m8[torch.arange(16), y8] = True
    worst, rows, ok = {}, {}, True
    for tag, base, y, mask in (("k2", k2, y2, None), ("k8-masked", k8, y8, m8)):
        for c in (0.0, 1e4, 1e8, -1e8):
            s = (base + c).float()  # the float32 inputs; the references see the same values
            md = None if mask is None else mask.to(dev)
            s1 = s.clone().to(dev).requires_grad_(True)  # own leaves (s.to("cpu") would be s itself)
            l1 = F.cand_softmax_ce(s1, y.to(dev), md)
            l1.backward()
            s2 = s.clone().to(dev).requires_grad_(True)
            sm = s2 if mask is None else s2.masked_fill(~md, float("-inf"))
            l2 = torch.nn.functional.cross_entropy(sm, y.to(dev))
            l2.backward()
            s64 = s.double() if mask is None else s.double().masked_fill(~mask, float("-inf"))
            p64 = torch.softmax(s64, -1)
            l64 = float(-torch.log_softmax(s64, -1).gather(-1, y[:, None]).mean())
            g64 = (p64 - torch.nn.functional.one_hot(y, s.shape[1]).double()) / s.shape[0]
            B = s.shape[0]
            l1, l2 = float(l1.detach()), float(l2.detach())
            e = {"loss_vs_torch": abs(l1 - l2), "loss_vs_f64": abs(l1 - l64),
                 "grad_vs_torch": float((s1.grad.cpu() - s2.grad.cpu()).abs().max()),
                 "grad_vs_f64": float((s1.grad.cpu().double() - g64).abs().max())}
            good = (e["loss_vs_torch"] <= 1e-6 * (1 + abs(l64)) and e["loss_vs_f64"] <= 1e-6 * (1 + abs(l64))
                    and e["grad_vs_torch"] <= 1e-6 / B and e["grad_vs_f64"] <= 1e-6 / B)
            ok &= good
            worst[f"{tag} offset {c:g}"] = {"ok": good, "loss": l1, "loss_f64": l64, **{k: float(f"{v:.3g}") for k, v in e.items()}}
    inf, nan = float("inf"), float("nan")
    special = (  # (name, scores, target, mask, loss, gradient (None: not checked))
        ("masked-out target", [[0.0, 0.0, 1.0]], [0], [[False, True, True]], inf, [[0.0, 0.2689414, 0.7310586]]),
        ("no real candidate", [[0.0, 0.0, 1.0]], [0], [[False, False, False]], nan, [[0.0, 0.0, 0.0]]),
        ("target score -inf", [[-inf, 0.0]], [0], None, inf, None),
        ("batch ok + masked-out target", [[0.0, 1.0], [0.0, 1.0]], [0, 0], [[True, True], [False, True]], inf, None),
        ("batch ok + no real candidate", [[0.0, 1.0], [0.0, 1.0]], [0, 0], [[True, True], [False, False]], nan, None),
        ("batch masked-out target + no real candidate", [[0.0, 1.0], [0.0, 1.0]], [0, 0], [[False, True], [False, False]], nan, None))
    for name, sc, y, mk, want_l, want_g in special:
        s = torch.tensor(sc, device=dev, requires_grad=True)
        loss = F.cand_softmax_ce(s, torch.tensor(y, device=dev), None if mk is None else torch.tensor(mk, device=dev))
        loss.backward()
        lv = float(loss.detach())
        gv = s.grad.cpu()
        lgood = (math.isnan(lv) and math.isnan(want_l)) or lv == want_l
        ggood = want_g is None or (bool(torch.isfinite(gv).all()) and float((gv - torch.tensor(want_g)).abs().max()) <= 1e-6)
        ok &= lgood and ggood
        rows[name] = {"ok": lgood and ggood, "loss": lv, "grad": [[round(float(v), 7) for v in r] for r in gv]}
    check(f"loss {dev} (2026-12-03 audit, B2): cand_softmax_ce at common score offsets 0, 1e4, 1e8, -1e8 (K 2; K 8 masked) = torch "
          "cross_entropy and float64 (loss 1e-6 (1 + |l|), gradient 1e-6 / B); the special rows keep inf / nan and their gradients", ok,
          offsets=worst, special=rows)
    return {"offsets": worst, "special": rows}


# ------------------------------------------------------------------------------------------------ valterms (2026-12-03 audit, B4)
def b4_loss(terms):
    def loss_fn(m, b):
        logits = m(b["x"])
        lab = b["y"] != -100
        if not terms:
            return F.cross_entropy(logits, b["y"])
        loss, n = F.cross_entropy(logits, b["y"], return_terms=True)
        return loss, {"n_terms": n, "acc": ((logits.argmax(-1) == b["y"]) & lab).sum().float() / n}  # a per-term metric
    return loss_fn


def part_valterms(dev="cpu"):
    """B4: the validation loss with ignored labels. logits [10, 0] on 4 rows, labels [1, -100, 0, 0], val_batch_size 4, 2, 1, 3:
    without n_terms the row-weighted values (as documented: 3.33338, 5.00005, nan, 3.75005), with n_terms (cross_entropy(...,
    return_terms=True)) one value, the mean over the 3 labelled rows, and the per-term metric acc 2/3, n_terms 3; all labels ignored:
    nan, n_terms 0, no best; one tolist per validation."""
    data = {"x": torch.zeros(4, 1), "y": torch.tensor([1, -100, 0, 0])}
    lsm = torch.log_softmax(torch.tensor([10.0, 0.0], dtype=torch.float64), -1)
    term = {1: -float(lsm[1]), 0: -float(lsm[0])}
    exact = (term[1] + 2 * term[0]) / 3
    base = os.path.join(TMP, f"valterms-{dev}")
    shutil.rmtree(base, ignore_errors=True)
    out, ok = {"exact": exact}, True

    def validate(terms, vbs, d, tag):
        cfg = F.FitConfig(batch_size=vbs, epochs=1, lr=1e-3, val_batch_size=vbs, export=None)
        tr = F.Trainer(C.Bias([10.0, 0.0]), b4_loss(terms), d, d, run_dir=os.path.join(base, tag), config=cfg, device=dev, echo=False)
        with C.SyncCounter() as sc:
            r = tr.validate()
        tr.close()  # the tolist reads of the validation, as part sync counts them (writing best.pt copies weights to the CPU: not counted)
        return r, tr.best, sc.by_phase().get("val", {}).get(f"tolist@{dev}", 0)
    for vbs in (4, 2, 1, 3):
        ys = data["y"].tolist()
        rw = 0.0  # the row-weighted value: each batch's mean over its labelled rows x its rows / all rows (nan from an all-ignored batch)
        for i in range(0, 4, vbs):
            lab = [term[v] for v in ys[i:i + vbs] if v != -100]
            rw += (sum(lab) / len(lab) if lab else math.nan) * len(ys[i:i + vbs]) / 4
        r0, _, reads0 = validate(False, vbs, data, f"rows-{vbs}")
        try:
            r1, _, reads1 = validate(True, vbs, data, f"terms-{vbs}")
        except Exception as e:  # noqa: BLE001
            F._PHASE[0] = "idle"
            r1, reads1 = {"error": f"{type(e).__name__}: {PT.scrub(str(e))[:160]}"}, None
        g0 = (math.isnan(rw) and math.isnan(r0["loss"])) or abs(r0["loss"] - rw) <= 1e-6 * (1 + abs(rw))
        g1 = ("loss" in r1 and abs(r1["loss"] - exact) <= 1e-6 * (1 + exact) and abs(r1["acc"] - 2 / 3) <= 1e-6 and r1["n_terms"] == 3.0
              and reads1 == 1)
        ok &= g0 and g1
        out[f"val_batch_{vbs}"] = {"ok": g0 and g1, "rows": {"loss": r0["loss"], "expected_row_weighted": rw, "host_reads": reads0},
                                   "n_terms": {k: r1.get(k) for k in ("loss", "acc", "n_terms", "error") if k in r1} | {"host_reads": reads1}}
    vals = [out[f"val_batch_{v}"]["n_terms"].get("loss") for v in (4, 2, 1, 3)]
    one = all(v is not None for v in vals) and max(vals) - min(vals) <= 1e-6 * exact
    try:
        rn, best, _ = validate(True, 2, {"x": torch.zeros(4, 1), "y": torch.full((4,), -100)}, "all-ignored")
        none = {"loss": rn["loss"], "n_terms": rn["n_terms"], "best": best, "best_pt": os.path.exists(os.path.join(base, "all-ignored", "best.pt"))}
        gn = math.isnan(rn["loss"]) and rn["n_terms"] == 0.0 and best["step"] is None and not none["best_pt"]
    except Exception as e:  # noqa: BLE001
        none, gn = {"error": f"{type(e).__name__}: {PT.scrub(str(e))[:160]}"}, False
    ok &= one and gn
    out["one_value_with_n_terms"], out["all_ignored"] = one, none
    check(f"valterms {dev} (2026-12-03 audit, B4): validation with ignored labels at val_batch_size 4 / 2 / 1 / 3: without n_terms "
          "the documented row-weighted values; with n_terms one value (= the mean over the labelled targets), a per-term metric and "
          "n_terms right, one tolist per validation; all labels ignored: nan, n_terms 0, no best", ok, **out)
    return out


# part users: the wrapper has runs/metal-tfm/gpulock.py's process shape (Popen(argv, start_new_session=True), wait, exit with the
# child's code); the checker child imports t9_common from argv[1], starts a sleeper (argv[2]) and prints other_gpu_users()
USERS_WRAPPER = """import subprocess
import sys
sys.exit(subprocess.Popen(sys.argv[1:], start_new_session=True).wait())
"""
USERS_CHILD = """import json, os, subprocess, sys, time
sys.path.insert(0, sys.argv[1])
import t9_common
s = subprocess.Popen([sys.executable, "-I", "-B", sys.argv[2]])
try:
    time.sleep(0.3)
    users = t9_common.other_gpu_users()
finally:
    s.kill()
    s.wait()
print(json.dumps({"me": os.getpid(), "parent": os.getppid(), "sleeper": s.pid, "users": users}))
"""


def part_users():
    d = os.path.join(TMP, "users")
    os.makedirs(d, exist_ok=True)
    # the sleeper's file name holds "python", so it is listed whatever the interpreter's path is called
    wrapper, sleeper = os.path.join(d, "wrapper.py"), os.path.join(d, "python_sleeper.py")
    with open(wrapper, "w") as f:
        f.write(USERS_WRAPPER)
    with open(sleeper, "w") as f:
        f.write("import time\ntime.sleep(30)\n")
    lib = os.path.abspath(os.path.join(HERE, "..", "..", "train", "tests", "lib"))
    p = subprocess.run([C.PY, "-B", wrapper, C.PY, "-I", "-B", "-c", USERS_CHILD, lib, sleeper], capture_output=True, text=True,
                       timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    if p.returncode != 0:
        raise RuntimeError(f"users checker failed (rc {p.returncode}): {PT.scrub(p.stderr)[-2000:]}")
    r = json.loads(p.stdout.strip().splitlines()[-1])
    listed = {u["pid"]: u for u in r["users"]}
    wrapper_pid, me = r["parent"], os.getpid()
    s = listed.get(r["sleeper"])
    ok = (wrapper_pid != me and wrapper_pid not in listed and me not in listed and r["me"] not in listed and s is not None
          and sorted(s) == ["cmd", "etime", "pcpu", "pid", "stat"])
    # the other processes' entries go into the tracked result only when the check fails (they differ from run to run); "cmd"
    # holds only the program and the script basename (t9_common.short_cmd)
    check("users: other_gpu_users() skips this process and its ancestors (a wrapper with gpulock's process shape, this test) and "
          "keeps its descendants (the checker's sleeper), entries {pid, stat, pcpu, etime, cmd}", ok,
          wrapper_listed=wrapper_pid in listed, self_listed=me in listed, checker_listed=r["me"] in listed, sleeper_listed=s is not None,
          **({} if ok else {"listed": [u["cmd"][:100] for u in r["users"]][:8]}))
    return {"wrapper_listed": wrapper_pid in listed, "self_listed": me in listed, "sleeper_listed": s is not None}


def main():
    t0 = time.time()
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    roots = C.sys_tmp_roots()
    before = C.snap_tmp(roots)
    time.sleep(1.1)
    for name, fn in (("s1", part_s1), ("ema", part_ema), ("sched", part_sched), ("sync", part_sync), ("nan", part_nan),
                     ("resume", part_resume), ("compile", part_compile), ("config", part_config), ("e2e", part_e2e), ("settings", part_settings),
                     ("users", part_users), ("export", part_export), ("arch", part_arch), ("loss", part_loss), ("valterms", part_valterms)):
        t = time.time()
        try:
            RES[name] = fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{name}: raised {type(e).__name__}: {e}", False)
        RES.setdefault("seconds", {})[name] = round(time.time() - t, 1)
    after = C.snap_tmp(roots)
    tc = C.tmp_changes(before, after)
    check("no compile files in system temp dirs ($TMPDIR, DARWIN_USER_TEMP_DIR, /tmp) during the whole test", not tc["torchy"],
          **({"cause": C.TMP_CAUSE} if tc["torchy"] else {}), roots=roots, torchy=tc["torchy"], counts=tc["counts"], kmp=len(tc["kmp"]),
          note="com.apple.* entries are system framework caches (MPSGraph) that every MPS process on this machine updates; not gated")
    RES["tmp"] = tc
    RES["checks"] = CHECKS
    RES["torch"] = str(torch.__version__)
    RES["seconds_total"] = round(time.time() - t0, 1)
    RES["pass"] = all(c["ok"] for c in CHECKS)
    # paths in the record (run dirs, the inductor cache, error texts) are scrubbed here, after every check has used them
    PT.write_json(os.path.join(HERE, "out", "t9_fit_cpu.json"), F._jsonable(RES), default=str)
    print(json.dumps({"pass": RES["pass"], "checks": len(CHECKS), "failed": [c["name"] for c in CHECKS if not c["ok"]],
                      "seconds": RES["seconds_total"]}))
    return 0 if RES["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
