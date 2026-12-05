"""T9 (MPS part): the training loop python/nnx_tfm/fit.py on MPS. Writes ../common/tests/out/t9_fit_mps.json. Short: about 2-3 minutes of MPS.
  s1       fused AdamW on MPS (only _fused_adam called); still fused after save -> resume in a NEW process (flags, state['step']
           on mps as float32, call counts)
  sync     host reads by phase: 0 inside steps (any device), exactly one tolist per log point / validation; run-ahead: with
           ~150 ms of GPU work queued, 5 training steps return on the host before that work is done (no hidden sync in C++ ops);
           the logged ms/step covers the GPU work still queued at the log point (interval ends after the sync; review F4)
  hostbuf  control: a host buffer overwritten right after its non_blocking copy shows up on the device (the hazard is real);
           the trainer holds its host batches until the copy's event is done: dropping the caller's reference and refilling
           freed memory right after the copy leaves the device data intact; the control without the hold (info)
  nan      NaN / Inf in a batch and in a gradient, eager and compiled: parameters, optimizer state, EMA unchanged on that step
  resume   uninterrupted vs stop + resume in a new process (dropout on, EMA, onecycle, clip): bit for bit if MPS allows (measured);
           two uninterrupted runs = the determinism floor
  compile  fullgraph on MPS for relu / rswiglu / qswiglu TfmModel and rsilu / qsilu / tanh MlpModels; gradients vs a float64 CPU reference as good as eager
  loss     t9_fit_cpu's part loss on MPS: cand_softmax_ce at large common score offsets = torch cross_entropy and float64; the special
           rows (2026-12-03 audit, B2)
  valterms t9_fit_cpu's part valterms on MPS: the validation loss with ignored labels, without and with n_terms (2026-12-03 audit, B4)
Usage: python -B tests/t9_fit_mps.py   (SKIP_MPS set or no MPS device: writes the skip record and exits 77)"""

import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "lib"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "tests"))
import torch  # noqa: E402
import t9_common as C  # noqa: E402
import t9_fit_cpu as T  # noqa: E402  (reuses its parts with device mps)

F, nt = C.F, C.nt
torch.set_num_threads(2)
TMP = os.path.join(C.TMP, "mps")
T.TMP = TMP
RES, CHECKS = {}, T.CHECKS
check = T.check


def busy_fn():
    A = torch.randn(2048, 2048, device="mps")

    def busy(n):
        x = A
        for _ in range(n):
            x = (x @ A) * 1e-3
        return x
    torch.mps.synchronize()
    t = time.perf_counter()
    busy(40)
    torch.mps.synchronize()
    return busy, (time.perf_counter() - t) * 1e3


def part_s1_resume():
    base = os.path.join(TMP, "resume")
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base)
    sp = dict(device="mps", dropout=0.1, epochs=3)
    U = T.worker(dict(sp, run_dir=os.path.join(base, "U"), dump=os.path.join(base, "U.pt")))
    S = T.worker(dict(sp, run_dir=os.path.join(base, "R"), dump=os.path.join(base, "S.pt"), stop_at=29))
    R = T.worker(dict(sp, run_dir=os.path.join(base, "R"), dump=os.path.join(base, "R.pt"), resume=True))
    U2 = T.worker(dict(sp, run_dir=os.path.join(base, "U2"), dump=os.path.join(base, "U2.pt")))  # noqa: F841
    du, ds, dr, du2 = (torch.load(os.path.join(base, f"{x}.pt"), weights_only=True) for x in ("U", "S", "R", "U2"))
    groups = len(R["groups_after_load"])
    check("s1 mps: fused AdamW, only _fused_adam called (uninterrupted run)", U["impl_calls_this_process"]["fused"] == U["t_end"] * groups
          and U["impl_calls_this_process"]["forloop"] == 0 and U["impl_calls_this_process"]["foreach"] == 0, calls=U["impl_calls_this_process"])
    check("s1 mps new process: after resume still fused (flags, state['step'] on mps float32, only _fused_adam calls)",
          all(g == {"fused": True, "foreach": None} for g in R["groups_after_load"]) and R["steps_after_load"] == [["mps:0", "torch.float32"]]
          and R["impl_calls_this_process"]["fused"] == (R["t_end"] - R["t_start"]) * groups and R["impl_calls_this_process"]["forloop"] == 0
          and R["impl_calls_this_process"]["foreach"] == 0, groups=R["groups_after_load"], step_placement=R["steps_after_load"],
          calls=R["impl_calls_this_process"])
    d = C.dump_diff(du["state"], dr["state"])
    d2 = C.dump_diff(du["state"], du2["state"])
    order_ok = du["order"] == ds["order"] + dr["order"]
    bitwise = d.get("differ") == 0
    floor_bitwise = d2.get("differ") == 0
    # gate: data order, lr, beta1 exact; the states bit for bit when two uninterrupted MPS runs are (else: no larger than that floor)
    ok = (order_ok and du["lr"] == dr["lr"] and du["b1"] == dr["b1"] and du["t"] == dr["t"] and S["status"] == "stopped"
          and (bitwise if floor_bitwise else d.get("maxAbs", 1) <= 10 * max(d2.get("maxAbs", 0), 1e-7)))
    check("resume mps (dropout 0.1, EMA, onecycle, clip): uninterrupted vs stop at 29 + resume in a new process", ok, bitwise=bitwise, diff=d,
          two_uninterrupted=d2, order_equal=order_ok, lr=[du["lr"], dr["lr"]])
    return {"resume_diff": d, "two_uninterrupted": d2, "bitwise": bitwise, "floor_bitwise": floor_bitwise, "order_equal": order_ok,
            "s1_new_process": R}


def part_sync():
    tr = T.toy_trainer("sync", device="mps", epochs=2, log_every=5, ema_decay=0.9, grad_clip=1.0)
    with C.SyncCounter() as sc:
        r = tr.fit()
    ph = sc.by_phase()
    n_log, n_val = len(r["history"]), len(r["validation"])
    step_calls = sc.total("step")
    check("sync mps: 0 host reads / waits inside steps; one tolist per log point and per validation; no hold waits",
          step_calls == 0 and ph.get("log", {}) == {"tolist@mps": n_log} and ph.get("val", {}).get("tolist@mps", 0) == n_val
          and sc.total("guard-sync") == 0 and r["hold_waits"] == 0,
          step_calls=step_calls, log=ph.get("log"), val=ph.get("val"), log_points=n_log, validations=n_val, hold_waits=r["hold_waits"])
    # run-ahead: no hidden sync inside C++ ops either
    tr2 = T.toy_trainer("runahead", device="mps", data=C.split(C.toy_data(8192 + 256), 256), batch_size=256, ema_decay=0.99, grad_clip=1.0)
    tr2.model.train()
    tr2._t_log = time.perf_counter()
    for _ in range(5):
        tr2._train_step()
    busy, busy_ms = busy_fn()
    trials = []
    for _ in range(3):
        torch.mps.synchronize()
        busy(40)
        t = time.perf_counter()
        for _ in range(5):
            tr2._train_step()
        host = (time.perf_counter() - t) * 1e3
        held = len(tr2._held)
        torch.mps.synchronize()
        trials.append({"host_ms_5_steps": round(host, 1), "until_done_ms": round((time.perf_counter() - t) * 1e3, 1), "held_after_issue": held})
    tr2._log_point("test")
    ok = all(x["host_ms_5_steps"] < 0.8 * busy_ms and x["until_done_ms"] > x["host_ms_5_steps"] for x in trials)
    check("sync mps run-ahead: 5 steps return on the host while ~busy GPU work is still queued (no hidden sync)", ok,
          busy_ms=round(busy_ms, 1), trials=trials)
    # ms/step of a log interval: wall time up to the END of the log point's sync (review F4: it used to stop before the sync)
    timing = []
    for _ in range(2):
        torch.mps.synchronize()
        t0 = time.perf_counter()
        tr2._t_log = t0
        busy(40)
        for _ in range(5):
            tr2._train_step()
        rec = tr2._log_point("timing")
        wall = (time.perf_counter() - t0) * 1e3
        iv = rec["ms_per_step"] * rec["steps"]
        timing.append({"interval_ms": round(iv, 1), "wall_ms": round(wall, 1), "ratio": round(iv / wall, 4)})
    ok_t = all(x["interval_ms"] >= 0.8 * busy_ms and 0.9 * x["wall_ms"] <= x["interval_ms"] <= x["wall_ms"] for x in timing)
    check("sync mps ms/step: a log interval's time includes the queued GPU work (>= 0.8 x busy, 0.9-1.0 x the wall time to the end "
          "of the log point)", ok_t, busy_ms=round(busy_ms, 1), timing=timing)
    return {"by_phase": ph, "log_points": n_log, "validations": n_val, "runahead": {"busy_ms": busy_ms, "trials": trials}, "ms_timing": timing}


def part_hostbuf():
    busy, busy_ms = busy_fn()
    shape = (1024, 470)
    # (a) control: overwrite right after the copy
    vis = 0
    for _ in range(5):
        h = torch.full(shape, 1.0)
        busy(40)
        d = h.to("mps", non_blocking=True)
        h.fill_(2.0)
        vis += int(float(d.sum()) != shape[0] * shape[1])
    # (b) the trainer's path: hold until the event is done; drop the caller's reference, refill freed memory
    tr = T.toy_trainer("hostbuf", device="mps")
    bad_b, held_seen = 0, 0
    for i in range(5):
        hb = {"a": torch.full(shape, float(i + 1)), "b": torch.arange(shape[0] * 3, dtype=torch.float32).reshape(shape[0], 3) + i}
        want = {k: v.clone() for k, v in hb.items()}
        busy(40)
        db = tr._to_device(hb)
        held_seen += int(any(x[1] is hb for x in tr._held))
        del hb
        junk = [torch.full(shape, 7.0) for _ in range(32)] + [torch.full((shape[0], 3), 7.0) for _ in range(32)]
        torch.mps.synchronize()
        bad_b += int(not all(torch.equal(db[k].cpu(), want[k]) for k in want))
        del junk
    tr._held.clear()
    # (c) control without the hold
    bad_c = 0
    for i in range(5):
        hb = torch.full(shape, float(i + 1))
        busy(40)
        d = hb.to("mps", non_blocking=True)
        del hb
        junk = [torch.full(shape, 7.0) for _ in range(32)]
        torch.mps.synchronize()
        bad_c += int(not torch.equal(d.cpu(), torch.full(shape, float(i + 1))))
        del junk
    check("hostbuf mps: overwriting a host buffer right after its non_blocking copy reaches the device (control: hazard is real); "
          "the trainer's held batches arrive intact after dropping the reference and refilling memory", vis >= 3 and bad_b == 0 and held_seen == 5,
          overwrite_visible=f"{vis}/5", trainer_corrupted=f"{bad_b}/5", held_right_after_copy=f"{held_seen}/5",
          no_hold_control_corrupted=f"{bad_c}/5 (info: depends on the allocator reusing the memory; at 0/5 trainer_corrupted=0 alone "
          "does not prove the hold -- the structural part is held_right_after_copy)", busy_ms=round(busy_ms, 1))
    return {"overwrite_visible": vis, "trainer_corrupted": bad_b, "held": held_seen, "no_hold_corrupted": bad_c}


def part_nan():
    out = {}
    for comp in (False, True):
        ok, info = T.nan_case("mps", comp, f"mps-c{int(comp)}", TMP)
        out[f"compile={comp}"] = info
        check(f"nan mps compile={comp}: params, exp_avg, exp_avg_sq, step, EMA unchanged on NaN / Inf batch and gradient steps; training continues",
              ok, **info)
    return out


def part_compile():
    b = C.toy_data(96, seed=9)
    rows = {}
    for kind in ("relu", "rswiglu", "qswiglu"):
        mk = lambda kind=kind: T.toy_trainer(f"compile-{kind}", ffn=kind, compile=True, device="mps")  # noqa: E731
        g, _ = C.grad_check(mk, None, C.loss_cand, b, "mps")
        rows[f"tfm-{kind}"] = g

    for act in ("rsilu", "qsilu", "tanh"):  # qsilu: the MLP activation of 1.4.0; tanh: of 1.6.0 (float32: torch.tanh)
        def mk(act=act):
            torch.manual_seed(0)
            return T.toy_trainer(f"compile-mlp-{act}", model=nt.MlpModel(C.mlp_cfg(act)), data=C.split(C.mlp_data(2048), 256), loss_fn=C.loss_mlp,
                                 compile=True, device="mps")
        g, _ = C.grad_check(mk, None, C.loss_mlp, C.mlp_data(96, seed=9), "mps")
        rows[f"mlp-{act}"] = g
    ok = all(r["ok"] and r["compile"]["graphs"] == 1 and r["compile"]["graph_breaks"] == 0 for r in rows.values())
    check("compile mps: fullgraph relu / rswiglu / qswiglu TfmModel and rsilu / qsilu / tanh MlpModel; 1 graph; gradient vs float64 (CPU) as good as eager", ok,
          **{k: {kk: (round(v[kk], 10) if isinstance(v[kk], float) else v[kk]) for kk in
                 ("ok", "grad_rel_total_compiled", "grad_rel_total_eager", "grad_rel_max_compiled", "grad_rel_max_eager", "params_over")}
             for k, v in rows.items()})
    ch = C.child_processes()
    check("compile mps: no compile worker subprocesses", not ch, children=ch)
    return rows


def main():
    out = os.path.join(HERE, "..", "..", "common", "tests", "out", "t9_fit_mps.json")
    if os.environ.get("SKIP_MPS"):
        PT.skip_test("t9_fit_mps", PT.REASONS["skipMps"], [], out)
    if not torch.backends.mps.is_available():
        PT.skip_test("t9_fit_mps", PT.REASONS["noMps"], [], out)
    t0 = time.time()
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    roots = C.sys_tmp_roots()
    before = C.snap_tmp(roots)
    time.sleep(1.1)
    for name, fn in (("s1_resume", part_s1_resume), ("sync", part_sync), ("hostbuf", part_hostbuf), ("nan", part_nan), ("compile", part_compile),
                     ("loss", lambda: T.part_loss("mps")), ("valterms", lambda: T.part_valterms("mps"))):
        t = time.time()
        try:
            RES[name] = fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{name}: raised {type(e).__name__}: {e}", False)
        RES.setdefault("seconds", {})[name] = round(time.time() - t, 1)
    tc = C.tmp_changes(before, C.snap_tmp(roots))
    check("mps: no compile files in system temp dirs during the test", not tc["torchy"],
          **({"cause": C.TMP_CAUSE} if tc["torchy"] else {}), torchy=tc["torchy"],
          system_frameworks=tc["system_frameworks"], counts=tc["counts"])
    RES["tmp"] = tc
    RES["checks"] = CHECKS
    RES["other_gpu_users"] = C.other_gpu_users()
    RES["seconds_total"] = round(time.time() - t0, 1)
    RES["pass"] = all(c["ok"] for c in CHECKS)
    PT.write_json(out, F._jsonable(RES), default=str)   # scrubbed when written, after every check
    print(json.dumps({"pass": RES["pass"], "checks": len(CHECKS), "failed": [c["name"] for c in CHECKS if not c["ok"]], "seconds": RES["seconds_total"]}))
    return 0 if RES["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
