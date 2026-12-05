"""T9 speed (report only, no gate): a short in-process paired bench on MPS. Writes ../common/tests/out/t9_fit_bench.json.
Model: N-C1F-sized TfmModel (d 64, 8 heads, 3 layers, rswiglu FFN h 85, 22 context tokens from the N-C1F token layout, 8 candidate
tokens, 126 outputs, pooled); synthetic uint8 inputs (converted on the device, like the Wizard learners), batch 1024.
Arms (same init, same batches):
  base     the old Wizard loop: torch.optim.AdamW default (a per-tensor for loop on MPS), blocking .to(device), float(loss) every step
  S1+S3    fit.Trainer, fused=True, compile=False (the default; includes the NaN guard's grad norm)
  S1+S3+S4 fit.Trainer, fused=True, compile=True
Rounds of one block (BLOCK steps) per arm, the order rotated every round, a sync before and after every block; ms/step per block;
per-round ratios, median and a bootstrap 95% CI over rounds. At most ~3 minutes of MPS. Other python / torch processes at measurement
time are listed (not this process and its ancestors, e.g. the runs/metal-tfm/gpulock.py wrapper: t9_common.other_gpu_users); if there
are any the numbers are marked noisy.
Usage: python -B tests/t9_fit_bench.py [--rounds 40] [--block 20] [--budget 120]   (SKIP_BENCH set, SKIP_MPS set or no MPS device:
writes the skip record and exits 77)"""

import argparse
import json
import os
import random
import shutil
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "lib"))
import torch  # noqa: E402
import t9_common as C  # noqa: E402

F, nt = C.F, C.nt
TMP = os.path.join(C.TMP, "bench")
K = 8


def nc1f_cfg():
    sizes = [("hand0", 13), ("played0", 13), ("trick0", 13), ("wj", 20), ("table", 51), ("self", 19), ("opp1", 14), ("overall", 7),
             ("trickState", 73)]
    toks = [("hand", "hand0", 4), ("played", "played0", 4), ("trick", "trick0", 4), ("wj", "wj", 1), ("table", "table", 1),
            ("self", "self", 1), ("opp", "opp1", 5), ("overall", "overall", 1), ("trickState", "trickState", 1)]
    width = dict(sizes)
    ctx, col = [], 0
    for base, proj, n in toks:
        for i in range(n):
            ctx.append({"name": f"{base}{i}", "parts": [{"proj": proj, "cols": [[col, col + width[proj]]]}]})
            col += width[proj]
    return {"format": "nnx-tfm", "version": 1, "kind": "tfm", "name": "nc1f-size", "d": 64, "layers": 3, "attention": {"heads": 8},
            "ffn": {"kind": "rswiglu", "hidden": 85}, "inputs": {"ctx": col, "cand": 74},
            "projections": [{"name": n, "in": w} for n, w in sizes] + [{"name": "cand", "in": 66}, {"name": "fz", "in": 8, "bias": False}],
            "tokens": {"ctx": ctx, "cand": {"name": "cand", "parts": [{"proj": "cand", "cols": [[0, 66]]}, {"proj": "fz", "cols": [[66, 74]]}]}},
            "outputs": {"cand": {"n": 126, "pooled": True}}}


def make_data(n, cfg, seed=0):
    g = torch.Generator().manual_seed(seed)
    xc = (torch.rand(n, cfg["inputs"]["ctx"], generator=g) < 0.25).to(torch.uint8)
    xk = (torch.rand(n, K, 74, generator=g) < 0.25).to(torch.uint8)
    nk = torch.randint(2, K + 1, (n,), generator=g)
    mask = torch.arange(K)[None, :] < nk[:, None]
    y = (torch.rand(n, generator=g) * nk).long()
    z = torch.randint(0, 21, (n,), generator=g)
    return {"xc": xc, "xk": xk, "mask": mask, "y": y, "z": z}


def loss_fn(m, b):
    out = m(b["xc"].float(), b["xk"].float()).cand
    l1 = F.cand_softmax_ce(out[..., 0], b["y"], b["mask"])
    l2 = F.cross_entropy(out[:, 0, 1:22], b["z"])
    return l1 + l2, {"cand_ce": l1.detach()}


class Base:
    """The old loop (what the Wizard learners did before step 0)."""

    def __init__(self, model, data, bs):
        self.m = model.to("mps").train()
        self.opt = torch.optim.AdamW(nt.param_groups(self.m, 0.05), lr=1e-3)
        self.b = F.Batcher(data, bs, seed=0)
        self.order, self.pos, self.losses = self.b.order(0), 0, []

    def step(self):
        if self.pos == self.b.n_batches:
            self.pos = 0
        hb, _ = self.b.batch(self.order, self.pos)
        self.pos += 1
        db = {k: v.to("mps") for k, v in hb.items()}
        loss = loss_fn(self.m, db)[0]
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.losses.append(float(loss.detach()))


class Arm:
    def __init__(self, model, data, bs, compile, name):
        rd = os.path.join(TMP, name)
        shutil.rmtree(rd, ignore_errors=True)
        self.tr = F.Trainer(model, loss_fn, data, run_dir=rd, device="mps", echo=False,
                            config=F.FitConfig(batch_size=bs, epochs=1000, lr=1e-3, weight_decay=0.05, log_every=10 ** 9, compile=compile, export=None))
        self.tr.model.train()
        self.tr._t_log = time.perf_counter()

    def step(self):
        tr = self.tr
        if tr.pos == tr.spe:
            tr.epoch += 1
            tr.pos = 0
        tr._train_step()


def boot_ci(x, reps=4000, seed=1):
    r = random.Random(seed)
    meds = sorted(statistics.median(r.choice(x) for _ in x) for _ in range(reps))
    return [meds[int(0.025 * reps)], meds[int(0.975 * reps) - 1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--budget", type=float, default=120.0, help="seconds of timed rounds (MPS) at most")
    a = ap.parse_args()
    out = os.path.join(HERE, "..", "..", "common", "tests", "out", "t9_fit_bench.json")
    if os.environ.get("SKIP_BENCH"):
        PT.skip_test("t9_fit_bench", PT.REASONS["skipBench"], [], out)
    if os.environ.get("SKIP_MPS"):
        PT.skip_test("t9_fit_bench", PT.REASONS["skipMps"], [], out)
    if not torch.backends.mps.is_available():
        PT.skip_test("t9_fit_bench", PT.REASONS["noMps"], [], out)
    torch.set_num_threads(2)
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    users0 = C.other_gpu_users()
    t_start = time.time()
    cfg = nc1f_cfg()
    data = make_data(16 * 1024, cfg)
    torch.manual_seed(0)
    m0 = nt.TfmModel(cfg, block_backend="torch")
    params = sum(p.numel() for p in m0.parameters())
    import copy
    arms = {"base": Base(copy.deepcopy(m0), data, 1024), "S1+S3": Arm(copy.deepcopy(m0), data, 1024, False, "s13"),
            "S1+S3+S4": Arm(copy.deepcopy(m0), data, 1024, True, "s134")}
    names = list(arms)
    # warmup (compile happens here; not timed into the rounds)
    tw = {}
    for n in names:
        torch.mps.synchronize()
        t = time.perf_counter()
        for _ in range(5):
            arms[n].step()
        torch.mps.synchronize()
        tw[n] = round(time.perf_counter() - t, 2)
    ms = {n: [] for n in names}
    t_rounds = time.time()
    rounds = 0
    for r in range(a.rounds):
        order = names[r % 3:] + names[:r % 3]
        for n in order:
            torch.mps.synchronize()
            t = time.perf_counter()
            for _ in range(a.block):
                arms[n].step()
            torch.mps.synchronize()
            ms[n].append((time.perf_counter() - t) * 1000 / a.block)
        rounds += 1
        if time.time() - t_rounds > a.budget:
            break
    for n in names[1:]:
        arms[n].tr._log_point("bench")  # checks the AdamW implementation counts (fused only) and the compile graphs
    users1 = C.other_gpu_users()
    res = {"model": {"params": params, "d": 64, "heads": 8, "layers": 3, "ffn": "rswiglu h85", "ctx_tokens": len(cfg["tokens"]["ctx"]),
                     "cand_tokens": K, "batch": 1024}, "rounds": rounds, "block": a.block, "warmup_s": tw,
           "ms_per_step_median": {n: statistics.median(v) for n, v in ms.items()}, "ms_per_step": ms}
    ratios = {}
    for x, y in (("base", "S1+S3"), ("base", "S1+S3+S4"), ("S1+S3", "S1+S3+S4")):
        rr = [p / q for p, q in zip(ms[x], ms[y])]
        ratios[f"{x} / {y}"] = {"median": statistics.median(rr), "ci95": boot_ci(rr)}
    res["speedup"] = ratios
    res["compile"] = arms["S1+S3+S4"].tr.compile_stats()
    res["adam"] = {n: arms[n].tr.impl_calls_total for n in names[1:]}
    res["base_adam_impl"] = F.expected_impl(arms["base"].opt)
    res["other_gpu_users"] = {"start": users0, "end": users1}
    res["noisy"] = bool(users0 or users1)
    res["seconds"] = round(time.time() - t_start, 1)
    res["pass"] = True  # report only
    PT.write_json(out, F._jsonable(res))   # scrubbed when written
    print(json.dumps({"ms_per_step_median": res["ms_per_step_median"], "speedup": ratios, "rounds": rounds, "noisy": res["noisy"],
                      "other_gpu_users": len(users0), "seconds": res["seconds"], "compile_first_call_s": res["compile"]["first_call_s"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
