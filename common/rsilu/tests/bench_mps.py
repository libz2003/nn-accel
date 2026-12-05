"""(f) Short MPS benchmark (informative; MPS is shared with other jobs): gate forward + backward on u = [1024, 23, 170] float32.
Arms: F.silu(a) * b, rswiglu metal / eager / naive, gate-only torch.compile of naive, of the eager autograd.Function and of
the SiLU gate; bfloat16: rswiglu metal and F.silu gate.
Interleaved rounds; ms per call (fwd + bwd), median over rounds. Writes tests/out/bench_mps.json."""
import json, os, statistics, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import rsilu  # noqa: E402

dev = "mps"
torch.manual_seed(0)
u = (torch.randn(1024, 23, 170, device=dev) * 2).requires_grad_()
g = torch.randn(1024, 23, 85, device=dev)


def silu_gate(u):
    a, b = u.chunk(2, dim=-1)
    return F.silu(a) * b


naive_gate = lambda u: rsilu.rswiglu(u, "naive")


def old_naive_gate(u):   # the naive backend before the 1/2-at-0 fix (t = abs(x)), for the compile-speed comparison
    a, b = u.chunk(2, dim=-1)
    t = a.abs().clamp_max(rsilu.TMAX)
    N = t * rsilu.N2 + rsilu.N1; N = N * t + 1.0
    D = t * rsilu.D5 + rsilu.D4; D = D * t + rsilu.D3; D = D * t + rsilu.D2; D = D * t + rsilu.D1; D = D * t + 2.0
    return (torch.where(a < 0, 0.0, a) + (-t * N) / D) * b
ARMS = {
    "silu_eager (F.silu(a)*b)": silu_gate,
    "rswiglu_metal": lambda u: rsilu.rswiglu(u, "metal"),
    "rswiglu_eager": lambda u: rsilu.rswiglu(u, "eager"),
    "rswiglu_naive": naive_gate,
    "rswiglu_naive_gate_compiled": torch.compile(naive_gate, dynamic=False),
    "silu_gate_compiled": torch.compile(silu_gate, dynamic=False),
    "rswiglu_naive_abs_t_gate_compiled (old naive: t = abs(x), grad 1 at 0)": torch.compile(old_naive_gate, dynamic=False),
    "rswiglu_eager_fn_gate_compiled": torch.compile(lambda u: rsilu.rswiglu(u, "eager"), dynamic=False),
}
if rsilu.metal_bf16_available():   # bf16 arms: their own input (same values rounded to bf16)
    ub = u.detach().bfloat16().requires_grad_(); gb_ = g.bfloat16()
    ARMS["rswiglu_metal_bf16"] = ("bf16", lambda v: rsilu.rswiglu(v, "metal"))
    ARMS["silu_eager_bf16"] = ("bf16", silu_gate)
ROUNDS, ITERS = int(os.environ.get("ROUNDS", 8)), int(os.environ.get("ITERS", 15))


def once(fn):
    if isinstance(fn, tuple):
        h = fn[1](ub)
        (gu,) = torch.autograd.grad(h, ub, gb_)
        return gu
    h = fn(u)
    (gu,) = torch.autograd.grad(h, u, g)
    return gu


t_start = time.time()
for fn in ARMS.values():  # warm-up (+ compile)
    for _ in range(3):
        once(fn)
torch.mps.synchronize()
times = {k: [] for k in ARMS}
for r in range(ROUNDS):
    order = list(ARMS) if r % 2 == 0 else list(reversed(ARMS))
    for k in order:
        fn = ARMS[k]
        once(fn); torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(ITERS):
            once(fn)
        torch.mps.synchronize()
        times[k].append((time.perf_counter() - t0) / ITERS * 1e3)
base = statistics.median(times["silu_eager (F.silu(a)*b)"])
out = {"shape_u": [1024, 23, 170], "dtype": "float32", "rounds": ROUNDS, "iters_per_round": ITERS,
       "ms_per_fwd_bwd": {k: {"median": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3),
                              "vs_silu_eager": round(statistics.median(v) / base, 3)} for k, v in times.items()},
       "wall_seconds": round(time.time() - t_start, 1), "torch": torch.__version__,
       "note": "MPS shared with running trainings during the measurement; informative only"}
json.dump(out, open(os.path.join(HERE, "out", "bench_mps.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
