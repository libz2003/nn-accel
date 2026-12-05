"""QSiLU PyTorch gate benchmark (informative; run only on a quiet machine with the GPU otherwise idle; not niced).
usage: q_bench_torch.py mps|cpu   → tests/out/q_bench_torch_<dev>.json

Gate h = g(a) * b on u = [1024, 23, 170] float32 (the RT02 shape; a, b = the two halves), two modes per arm: forward only
(torch.no_grad) and forward + backward (autograd.grad of h·g w.r.t. u). Arms: exact F.silu(a) * b, qswiglu and rswiglu (RSiLU)
with each backend that runs on the device (metal: MPS only; eager; naive), gate-only torch.compile of the F.silu gate and of the
eager / naive QSiLU gates and the eager RSiLU gate; on MPS also bfloat16 (metal gates and the F.silu gate). Interleaved rounds
(order alternates); ms per call, median / min / max over rounds; the 1-minute load average before and after."""
import json, os, statistics, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import qsilu  # noqa: E402
import rsilu  # noqa: E402

dev = sys.argv[1] if len(sys.argv) > 1 else "mps"
assert dev in ("mps", "cpu"), "usage: q_bench_torch.py mps|cpu"
torch.manual_seed(0)
u = (torch.randn(1024, 23, 170) * 2).to(dev).requires_grad_()
g = torch.randn(1024, 23, 85).to(dev)
sync = torch.mps.synchronize if dev == "mps" else (lambda: None)


def silu_gate(u):
    a, b = u.chunk(2, dim=-1)
    return F.silu(a) * b


q_eager = lambda u: qsilu.qswiglu(u, "eager")  # noqa: E731
q_naive = lambda u: qsilu.qswiglu(u, "naive")  # noqa: E731
r_eager = lambda u: rsilu.rswiglu(u, "eager")  # noqa: E731
ARMS = {"[exact] F.silu(a)*b": silu_gate}
if dev == "mps":
    ARMS["qswiglu metal"] = lambda u: qsilu.qswiglu(u, "metal")
ARMS["qswiglu eager"] = q_eager
ARMS["qswiglu naive"] = q_naive
if dev == "mps":
    ARMS["[rsilu] rswiglu metal"] = lambda u: rsilu.rswiglu(u, "metal")
ARMS["[rsilu] rswiglu eager"] = r_eager
ARMS["[exact] F.silu gate, torch.compile"] = torch.compile(silu_gate, dynamic=False)
ARMS["qswiglu eager, torch.compile"] = torch.compile(q_eager, dynamic=False)
ARMS["qswiglu naive, torch.compile"] = torch.compile(q_naive, dynamic=False)
ARMS["[rsilu] rswiglu eager, torch.compile"] = torch.compile(r_eager, dynamic=False)
if dev == "mps" and qsilu.metal_bf16_available():
    ub = u.detach().bfloat16().requires_grad_(); gb_ = g.bfloat16()
    ARMS["bf16 qswiglu metal"] = ("bf16", lambda v: qsilu.qswiglu(v, "metal"))
    ARMS["bf16 [rsilu] rswiglu metal"] = ("bf16", lambda v: rsilu.rswiglu(v, "metal"))
    ARMS["bf16 [exact] F.silu(a)*b"] = ("bf16", silu_gate)
ROUNDS = int(os.environ.get("ROUNDS", 9))
ITERS = int(os.environ.get("ITERS", 15 if dev == "mps" else 5))


def once(fn, mode):
    x, gg = (ub, gb_) if isinstance(fn, tuple) else (u, g)
    f = fn[1] if isinstance(fn, tuple) else fn
    if mode == "fwd":
        with torch.no_grad():
            return f(x)
    h = f(x)
    (gu,) = torch.autograd.grad(h, x, gg)
    return gu


load0 = os.getloadavg()[0]
t_start = time.time()
MODES = ("fwd", "fwd_bwd")
for fn in ARMS.values():
    for m in MODES:
        for _ in range(3):
            once(fn, m)
sync()
times = {(k, m): [] for k in ARMS for m in MODES}
keys = list(times)
for r in range(ROUNDS):
    for k, m in (keys if r % 2 == 0 else list(reversed(keys))):
        fn = ARMS[k]
        once(fn, m); sync()
        t0 = time.perf_counter()
        for _ in range(ITERS):
            once(fn, m)
        sync()
        times[(k, m)].append((time.perf_counter() - t0) / ITERS * 1e3)
res = {}
for m in MODES:
    base = statistics.median(times[("[exact] F.silu(a)*b", m)])
    res[m] = {k: {"median": round(statistics.median(times[(k, m)]), 3), "min": round(min(times[(k, m)]), 3),
                  "max": round(max(times[(k, m)]), 3), "vs_exact_eager": round(statistics.median(times[(k, m)]) / base, 3)}
              for k in ARMS}
out = {"date": time.strftime("%Y-%m-%d %H:%M %Z"), "device": dev, "shape_u": [1024, 23, 170], "dtype": "float32 (bf16 rows: bfloat16)",
       "rounds": ROUNDS, "iters_per_round": ITERS, "torch": torch.__version__,
       "cpu_threads": torch.get_num_threads() if dev == "cpu" else None,
       "load1_before_after": [round(load0, 2), round(os.getloadavg()[0], 2)],
       "ms_per_call": res, "wall_seconds": round(time.time() - t_start, 1)}
json.dump(out, open(os.path.join(HERE, "out", f"q_bench_torch_{dev}.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
