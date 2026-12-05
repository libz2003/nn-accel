"""T9 helper: one training run in its own process (for the new-process checks: S1 still fused after save -> load, exact resume).
Usage: python -B tests/lib/t9_worker.py '<json spec>'
spec: {device, compile, fused, run_dir, resume, stop_at, dump, dropout, epochs, ema, threads, nan_rows, val_every, ckpt_every}
  nan_rows: training rows whose xc[:, 1] is set to NaN (each gives a skipped step per epoch)
Builds the toy model (seed 0) and data deterministically, runs Trainer.fit(stop_at), saves a dump (weights_only-loadable) and prints
one JSON line: the AdamW flags and state['step'] placement right after construction / resume, implementation calls, steps."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t9_common as C  # noqa: E402
import torch  # noqa: E402

spec = json.loads(sys.argv[1])
torch.set_num_threads(int(spec.get("threads", 2)))
dev = spec["device"]
torch.manual_seed(0)
model = C.nt.TfmModel(C.toy_cfg(spec.get("ffn")), dropout=spec.get("dropout", 0.0), attn_dropout=spec.get("dropout", 0.0), block_backend="torch")
train, val = C.split(C.toy_data(spec.get("rows", 2048 + 256)), 256)
for r in spec.get("nan_rows", []):
    train["xc"][r, 1] = float("nan")
cfg = C.F.FitConfig(batch_size=spec.get("batch", 128), epochs=spec.get("epochs", 3), seed=5, lr=3e-3, weight_decay=0.05, schedule="onecycle",
                    ema_decay=spec.get("ema", 0.9), grad_clip=1.0, log_every=7, fused=spec.get("fused", True), compile=spec.get("compile", False),
                    export=None, val_every=spec.get("val_every"), ckpt_every=spec.get("ckpt_every"))
tr = C.F.Trainer(model, C.loss_cand, train, val, run_dir=spec["run_dir"], config=cfg, device=dev, resume=spec.get("resume", False), echo=False)
tr.record_order = True
groups = [{"fused": g.get("fused"), "foreach": g.get("foreach")} for g in tr.opt.param_groups]
steps = [(str(st["step"].device), str(st["step"].dtype)) for g in tr.opt.param_groups for p in g["params"] for st in [tr.opt.state.get(p, {})] if "step" in st]
calls0 = dict(tr.impl_calls_total)
t0 = tr.t
res = tr.fit(stop_at=spec.get("stop_at"))
steps_after = sorted({(str(st["step"].device), str(st["step"].dtype)) for g in tr.opt.param_groups for p in g["params"]
                      for st in [tr.opt.state.get(p, {})] if "step" in st})
calls = {k: tr.impl_calls_total[k] - calls0[k] for k in calls0}
dump = {"state": C.trainer_dump(tr), "order": [list(o[:2]) + list(o[2]) for o in tr.order_log], "lr": tr._last_lr,
        "b1": tr.opt.param_groups[0]["betas"][0], "t": tr.t, "epoch": tr.epoch, "pos": tr.pos, "skipped": tr.skipped_total}
torch.save(dump, spec["dump"])
print(json.dumps({"t_start": t0, "t_end": tr.t, "status": res["status"], "groups_after_load": groups, "steps_after_load": sorted(set(steps)),
                  "steps_after_train": steps_after, "impl_expected": tr.impl_expected, "impl_calls_this_process": calls,
                  "opt_steps_groups": len(tr.opt.param_groups), "defaults_fused": tr.opt.defaults.get("fused"),
                  "resumed_from": tr.resumed_from, "settings": tr.settings}))
