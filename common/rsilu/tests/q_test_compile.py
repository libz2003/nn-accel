"""QSiLU torch.compile: a small model with QSwiGLUFFN compiles with no graph breaks (fullgraph=True + dynamo.explain) and matches
the uncompiled model, forward and parameter grads. CPU: naive, auto, eager; MPS: naive, auto, eager, metal (custom op).
Writes tests/out/q_compile.json. Set TMPDIR / TORCHINDUCTOR_CACHE_DIR to a local dir before running (run_all.sh does).
With SKIP_MPS set or without an MPS device the MPS cases are skip records, listed in "skippedParts" (dotted for compiled_zero).
Exit status: 0 only if passed, 1 otherwise."""
import os, sys, time
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import qsilu  # noqa: E402

R = {}
MPS_SKIP = (PT.REASONS["skipMps"] if os.environ.get("SKIP_MPS") else
            None if torch.backends.mps.is_available() else PT.REASONS["noMps"])  # None = run the MPS cases


def make(backend, dev):
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 32), qsilu.QSwiGLUFFN(32, 40, backend=backend), nn.LayerNorm(32), nn.Linear(32, 4)).to(dev)


def run(m, x):
    for p in m.parameters():
        p.grad = None
    y = m(x)
    y.square().mean().backward()
    return y.detach().cpu(), [p.grad.detach().cpu() for p in m.parameters()]


cases = [("cpu", "naive"), ("cpu", "auto"), ("cpu", "eager"), ("mps", "naive"), ("mps", "auto"), ("mps", "eager"), ("mps", "metal")]
for dev, be in cases:
    name = f"{dev}_{be}"
    if dev == "mps" and MPS_SKIP:
        R[name] = PT.part_skipped(MPS_SKIP, [])
        print(name, R[name])
        continue
    t0 = time.time()
    try:
        torch._dynamo.reset()
        x = torch.randn(64, 7, 16, device=dev)
        m_ref = make(be, dev)
        y0, g0 = run(m_ref, x)
        ex = torch._dynamo.explain(make(be, dev))(x)
        mc = torch.compile(make(be, dev), fullgraph=True)
        y1, g1 = run(mc, x)
        y2, g2 = run(mc, x)  # second call: cached graph
        dy = (y1 - y0).abs().max().item()
        dg = max((a - b).abs().max().item() for a, b in zip(g1, g0))
        code = "".join(g.code for g in ex.graphs)
        has_op = "qsilu.qswiglu_fwd" in code
        ok = ex.graph_break_count == 0 and dy < 1e-4 and dg < 1e-4 and torch.equal(y1, y2) and (has_op == (be == "metal"))
        R[name] = {"passed": ok, "graph_breaks": ex.graph_break_count, "graphs": ex.graph_count, "fullgraph_compiled": True,
                   "qsilu_custom_op_in_graph": has_op,
                   "fwd_max_abs_diff_vs_uncompiled": dy, "grad_max_abs_diff_vs_uncompiled": dg, "seconds": round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        R[name] = {"passed": False, "error": f"{type(e).__name__}: {PT.scrub(str(e))[:400]}", "seconds": round(time.time() - t0, 1)}
    print(name, R[name])

# what "auto" resolves to inside a compiled region vs outside
seen = {}
def probe(x):
    seen["inside"] = qsilu._pick("auto", x)
    return x + 1
torch._dynamo.reset()
torch.compile(probe, fullgraph=True)(torch.randn(3))
seen["outside_cpu"] = qsilu._pick("auto", torch.randn(3))
R["auto_resolution"] = {"passed": seen["inside"] == "eager" and seen["outside_cpu"] == "eager", **seen}
# QSiLU'(+-0) = 1/2 and QSiLU(-0) = -0 compiled as uncompiled (the naive backend's where(x < 0, -x, x) + 0.0 survives inductor)
zres = {}
for dev in ("cpu", "mps"):
    for be in ("naive", "auto", "eager"):
        if dev == "mps" and MPS_SKIP:
            zres[f"{dev}_{be}"] = PT.part_skipped(MPS_SKIP, [])
            continue
        torch._dynamo.reset()
        f = torch.compile(lambda t: qsilu.qsilu(t, be) * 1.0, fullgraph=True)
        x = torch.tensor([0.0, -0.0, 1.0, -2.0], device=dev, requires_grad=True)
        y = f(x); y.sum().backward()
        yl, gl = y.detach().cpu().tolist(), x.grad.cpu().tolist()
        zres[f"{dev}_{be}"] = {"y_at_pm0": [repr(v) for v in yl[:2]], "grad_at_pm0": gl[:2],
                               "ok": gl[:2] == [0.5, 0.5] and repr(yl[0]) == "0.0" and repr(yl[1]) == "-0.0"}
R["compiled_zero"] = {"passed": all(v["ok"] for v in zres.values() if not PT.is_part_skipped(v)), **zres}
print("compiled_zero", R["compiled_zero"])
R["skippedParts"] = PT.skipped_parts(R) + ["compiled_zero." + k for k in PT.skipped_parts(zres)]
R["passed"] = all(v["passed"] for k, v in R.items() if k != "skippedParts" and not PT.is_part_skipped(v))
R["torch"] = torch.__version__
PT.write_json(os.path.join(HERE, "out", "q_compile.json"), R)
print("ALL PASSED" if R["passed"] else "SOME FAILED")
sys.exit(0 if R["passed"] else 1)
