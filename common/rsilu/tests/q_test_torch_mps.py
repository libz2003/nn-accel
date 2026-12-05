"""QSiLU on PyTorch MPS: metal vs eager vs float64 reference (forward, backward, realistic and odd shapes); float32 bit for bit vs the
canonical float32 (= C qsilu_f = JS qsiluF32) and vs the CPU eager result; auto -> metal; non-contiguous / offset / empty / NaN-Inf /
float16 / bfloat16; first-call thread race; torch.func. Writes tests/out/q_torch_mps.json. Short (a few seconds of MPS).
Exit status: 0 only if passed, 1 otherwise, 77 = skipped (SKIP_MPS or no MPS device: a skip record in its out file)."""
import os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import qsilu  # noqa: E402

# run alone with SKIP_MPS or without an MPS device: the skip record (run_all.sh does not call this test then), exit 77
if os.environ.get("SKIP_MPS") or not torch.backends.mps.is_available():
    PT.skip_test("q_torch_mps", PT.REASONS["skipMps" if os.environ.get("SKIP_MPS") else "noMps"], [], os.path.join(HERE, "out", "q_torch_mps.json"))
dev = "mps"
torch.manual_seed(0)
R = {}
t0 = time.time()


def check(name, ok, **info):
    R[name] = {"passed": bool(ok), **info}
    print(("PASS " if ok else "FAIL ") + name, info)


def ref_val(x64):
    return torch.from_numpy(qsilu.qsilu_ref(x64.numpy()))


def ref_der(x64):
    return torch.from_numpy(qsilu.qsilu_ref_deriv(x64.numpy()))


def err(m, ref, rtol=1e-6):
    """max |m - ref| / (rtol |ref| + atol), atol = 1e-6 * max|ref|."""
    m = m.detach().cpu().double(); atol = 1e-6 * ref.abs().max().item()
    e = (m - ref).abs()
    big = ref.abs() > 1e-3
    return {"max_abs": e.max().item(), "max_scaled": (e / (rtol * ref.abs() + atol)).max().item(),
            "max_rel_where_|ref|>1e-3": (e[big] / ref.abs()[big]).max().item() if big.any() else 0.0}


def gate_case(shape, backend, fn="qswiglu"):
    u = torch.randn(shape) * 2.5
    g = torch.randn(shape[:-1] + (shape[-1] // 2,))
    H = shape[-1] // 2
    u64, g64 = u.double(), g.double()
    a64, b64 = u64[..., :H], u64[..., H:]
    s = ref_val(a64); ds = ref_der(a64)
    h_ref, ga_ref, gb_ref = s * b64, g64 * b64 * ds, g64 * s
    um = u.to(dev).requires_grad_()
    if fn == "qswiglu":
        h = qsilu.qswiglu(um, backend)
        h.backward(g.to(dev))
        ga, gb = um.grad[..., :H], um.grad[..., H:]
    else:
        a, b = u[..., :H].contiguous().to(dev).requires_grad_(), u[..., H:].contiguous().to(dev).requires_grad_()
        h = qsilu.qswiglu(a, b, backend)
        h.backward(g.to(dev))
        ga, gb = a.grad, b.grad
    torch.mps.synchronize()
    return h, ga, gb, h_ref, ga_ref, gb_ref


# 1. gate on realistic + odd shapes: metal and eager vs float64 reference
TOL = 1.0
for shape in [(1024, 23, 170), (7, 13, 34), (3, 2), (1, 1, 1, 6), (5, 1022)]:
    for fn in ("qswiglu", "qswiglu_ab"):
        res, outs = {}, {}
        for be in ("metal", "eager"):
            torch.manual_seed(1)
            h, ga, gb, h_ref, ga_ref, gb_ref = gate_case(shape, be, fn)
            outs[be] = (h.detach().cpu(), ga.detach().cpu(), gb.detach().cpu())
            res[be] = {"fwd": err(h, h_ref), "grad_a": err(ga, ga_ref), "grad_b": err(gb, gb_ref)}
        mve = {k: (outs["metal"][i] - outs["eager"][i]).abs().max().item() for i, k in enumerate(("fwd", "grad_a", "grad_b"))}
        ok = all(r["max_scaled"] <= TOL for be in res for r in res[be].values())
        check(f"gate_{fn}_{'x'.join(map(str, shape))}", ok, **res, metal_minus_eager_max_abs=mve)

# 2. qsilu elementwise
for shape in [(1024, 23, 85), (1001,), (3, 7, 5)]:
    torch.manual_seed(2)
    x = torch.randn(shape) * 4
    x[..., 0] = 0.0
    g = torch.randn(shape)
    s, ds = ref_val(x.double()), ref_der(x.double())
    res = {}
    for be in ("metal", "eager"):
        xm = x.to(dev).requires_grad_(); y = qsilu.qsilu(xm, be); y.backward(g.to(dev)); torch.mps.synchronize()
        res[be] = {"fwd": err(y, s), "grad": err(xm.grad, g.double() * ds), "grad_at_0": xm.grad.cpu()[..., 0].div(g[..., 0]).unique().tolist()[:3]}
    ok = all(res[be][k]["max_scaled"] <= TOL for be in res for k in ("fwd", "grad")) and all(res[be]["grad_at_0"] == [0.5] for be in res)
    check(f"qsilu_{'x'.join(map(str, shape))}", ok, **res)

# 3. auto selects metal
x = torch.randn(100, 32, device=dev)
same = torch.equal(qsilu.qsilu(x), qsilu.qsilu(x, "metal"))
check("auto_selects_metal", qsilu._pick("auto", x) == "metal" and qsilu._pick("auto", x.half()) == "metal" and same
      and qsilu._pick("auto", x.cpu().double()) == "eager" and qsilu._pick("auto", x.bfloat16()) == ("metal" if qsilu.metal_bf16_available() else "eager"),
      f32=qsilu._pick("auto", x), f16=qsilu._pick("auto", x.half()), bf16=qsilu._pick("auto", x.bfloat16()), same_result=same)

# 4. non-contiguous, storage offset, empty
u = torch.randn(40, 64, device=dev)
ut = torch.randn(64, 40, device=dev).t()
ok1 = torch.equal(qsilu.qswiglu(ut, "metal"), qsilu.qswiglu(ut.contiguous(), "metal"))
xo = torch.randn(1000, device=dev)[7:]
ok2 = torch.equal(qsilu.qsilu(xo, "metal"), qsilu.qsilu(xo.clone(), "metal"))
a, b = u.chunk(2, -1)
ok3 = torch.equal(qsilu.qswiglu(a, b, "metal"), qsilu.qswiglu(u, "metal"))
ut2 = ut.detach().clone().requires_grad_(); h = qsilu.qswiglu(ut2.t().contiguous().t(), "metal"); h.sum().backward()
ok4 = ut2.grad is not None and ut2.grad.shape == ut2.shape
oke = True
for shp in [(0,), (3, 0, 4), (0, 6)]:
    e = torch.empty(shp, device=dev, requires_grad=True); y = qsilu.qsilu(e, "metal"); y.sum().backward()
    oke &= y.shape == e.shape and e.grad.shape == e.shape
    e2 = torch.empty(shp, device=dev, requires_grad=True); h = qsilu.qswiglu(e2, "metal"); h.sum().backward()
    oke &= h.shape == shp[:-1] + (shp[-1] // 2,) and e2.grad.shape == e2.shape
check("noncontig_offset_empty", ok1 and ok2 and ok3 and ok4 and oke, transposed_u=ok1, offset_view=ok2, chunks_qswiglu_ab=ok3, grad_noncontig=ok4, empty=oke)

# 5. NaN / Inf / signed zero (metal)
x = torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0, 0.0, 1e7, -1e7], device=dev, requires_grad=True)
y = qsilu.qsilu(x, "metal"); y.sum().backward()
yv, gv = y.detach().cpu().tolist(), x.grad.cpu().tolist()
m_inf = float(qsilu.qsilu_ref_f32(np.array([-np.inf], np.float32))[0])
ok = (np.isnan(yv[0]) and yv[1] == float("inf") and yv[2] == m_inf and str(yv[3]) == "-0.0" and str(yv[4]) == "0.0"
      and np.isnan(gv[0]) and gv[3] == 0.5 and gv[4] == 0.5)
check("metal_nan_inf_zero", ok, inputs=["nan", "inf", "-inf", "-0", "0", "1e7", "-1e7"], y=[repr(v) for v in yv], grad=[repr(v) for v in gv])

# 6. integer tensors are refused
msgs = {}
for be in ("metal", "auto", "eager"):
    try:
        qsilu.qsilu(torch.arange(-3, 4, device=dev, dtype=torch.int32), be); msgs[be] = "no error"
    except TypeError as e:
        msgs[be] = str(e)
check("int_refused", all(m != "no error" for m in msgs.values()), **msgs)

# 7. float32 bit for bit == canonical float32 (qsilu_ref_f32 = C qsilu_f = JS qsiluF32) and == the CPU eager result: metal and MPS
#    eager, forward and backward. Allowed exceptions: float32 denormal input or output (the GPU flushes denormals to zero).
FMIN = np.float32(1.1754943508222875e-38)
rng = np.random.default_rng(7)
xs = np.concatenate([np.array([0.0, -0.0, 1e-45, -1e-45, 1e-40, -1e-40, 1.2e-38, -1.2e-38, 3.4e38, -3.4e38, 1e6, -1e6, 1.0000001e6, -1.0000001e6,
                               np.inf, -np.inf, np.nan], np.float32),
                     rng.integers(0, 2 ** 32, 300_000, dtype=np.uint64).astype(np.uint32).view(np.float32),   # all bit patterns
                     (rng.standard_normal(400_000) * 4).astype(np.float32), rng.uniform(-40, 40, 200_000).astype(np.float32),
                     rng.uniform(-2e6, 2e6, 50_000).astype(np.float32)])
gs = (rng.standard_normal(xs.size)).astype(np.float32)
with np.errstate(all="ignore"):
    yr = qsilu.qsilu_ref_f32(xs)
    dr = (gs * qsilu.qsilu_ref_deriv_f32(xs)).astype(np.float32)
den_x = (np.abs(xs) < FMIN) & (xs != 0)
xc = torch.from_numpy(xs).clone().requires_grad_()
ycpu = qsilu.qsilu(xc, "eager"); ycpu.backward(torch.from_numpy(gs))
ycpu, gcpu = ycpu.detach().numpy(), xc.grad.numpy()


def mism(y, ref):
    na, nb = np.isnan(y), np.isnan(ref)
    bad = (na != nb) | (~na & (y.view(np.uint32) != ref.view(np.uint32)))
    den = den_x | ((np.abs(ref) < FMIN) & (ref != 0))
    return int(bad.sum()), int((bad & ~den).sum())


res = {"cpu_eager_vs_ref_fwd": mism(ycpu, yr)[0], "cpu_eager_vs_ref_bwd": mism(gcpu, dr)[0]}
xm, gm = torch.from_numpy(xs).to(dev), torch.from_numpy(gs).to(dev)
for be in ("metal", "eager"):
    xx = xm.clone().requires_grad_()
    y = qsilu.qsilu(xx, be); y.backward(gm); torch.mps.synchronize()
    yn, gn = y.detach().cpu().numpy(), xx.grad.cpu().numpy()
    tot, nonden = mism(yn, yr)
    gtot, gnonden = mism(gn, dr)
    ctot, cnonden = mism(yn, ycpu)
    res[be] = {"fwd_mismatches": tot, "fwd_mismatches_not_denormal": nonden, "bwd_mismatches": gtot, "bwd_mismatches_not_denormal": gnonden,
               "fwd_vs_cpu_eager_mismatches_not_denormal": cnonden, "bwd_vs_cpu_eager_mismatches_not_denormal": mism(gn, gcpu)[1]}
H = 85
u = (rng.standard_normal((2048, 2 * H)) * 3).astype(np.float32)
hr = (qsilu.qsilu_ref_f32(u[:, :H]) * u[:, H:]).astype(np.float32)
hm = qsilu.qswiglu(torch.from_numpy(u).to(dev), "metal").cpu().numpy()
hab = qsilu.qswiglu(torch.from_numpy(u[:, :H].copy()).to(dev), torch.from_numpy(u[:, H:].copy()).to(dev), "metal").cpu().numpy()
hem = qsilu.qswiglu_f32_exact(torch.from_numpy(u).double()).float().numpy()
res["qswiglu_metal_fwd_mismatches"] = int((hm.view(np.uint32) != hr.view(np.uint32)).sum())
res["qswiglu_ab_metal_fwd_mismatches"] = int((hab.view(np.uint32) != hr.view(np.uint32)).sum())
res["qswiglu_metal_vs_f32_exact_emulation_mismatches"] = int((hm.view(np.uint32) != hem.view(np.uint32)).sum())
check("float32_bitwise_eq_canonical_and_cpu", all(res[be][k] == 0 for be in ("metal", "eager") for k in res[be] if k.endswith("not_denormal"))
      and res["cpu_eager_vs_ref_fwd"] == 0 and res["cpu_eager_vs_ref_bwd"] == 0
      and res["qswiglu_metal_fwd_mismatches"] == 0 and res["qswiglu_ab_metal_fwd_mismatches"] == 0
      and res["qswiglu_metal_vs_f32_exact_emulation_mismatches"] == 0, n=int(xs.size), **res,
      note="fwd vs qsilu_ref_f32 (= C qsilu_f = JS qsiluF32) and vs CPU eager; bwd (g * QSiLU') vs fround(g * qsilu_ref_deriv_f32) and vs "
           "CPU eager; only float32 denormal inputs/outputs may differ (GPU flush to zero)")

# 8. float16 / bfloat16 metal forward == canonical float32 rounded once
xs16 = (rng.standard_normal(200_000) * 4).astype(np.float32)
hres = {}
for dt in (torch.float16, torch.bfloat16):
    xh = torch.from_numpy(xs16).to(dt)
    ref = torch.from_numpy(qsilu.qsilu_ref_f32(xh.float().numpy())).to(dt)
    if dt == torch.bfloat16 and not qsilu.metal_bf16_available():
        hres[str(dt)] = "no bfloat kernels (Metal < 3.1)"; continue
    xm16 = xh.to(dev).requires_grad_()
    y = qsilu.qsilu(xm16, "metal"); y.sum().backward()
    refd = torch.from_numpy(qsilu.qsilu_ref_deriv(xh.double().numpy()))
    hres[str(dt)] = {"fwd_bitwise_eq_rounded_canonical_f32": bool(torch.equal(y.cpu(), ref)), "fwd_mismatches": int((y.cpu() != ref).sum()),
                     "grad_max_abs_err_vs_f64": (xm16.grad.cpu().double() - refd).abs().max().item(), "dtype": str(y.dtype)}
check("half_types_metal", all(isinstance(v, str) or (v["fwd_bitwise_eq_rounded_canonical_f32"] and v["grad_max_abs_err_vs_f64"] < 1e-2) for v in hres.values()),
      bf16_kernels=qsilu.metal_bf16_available(), **hres)

# 9. first metal call from 6 threads at once compiles the kernels once
import threading  # noqa: E402
calls = []
orig = torch.mps.compile_shader


def counting(src):
    calls.append(1); return orig(src)


torch.mps.compile_shader = counting
qsilu._lib.clear()
xt = torch.randn(64, device=dev)
outs = [None] * 6


def worker(k):
    outs[k] = qsilu.qsilu(xt, "metal")


ths = [threading.Thread(target=worker, args=(k,)) for k in range(6)]
[t.start() for t in ths]; [t.join() for t in ths]
torch.mps.synchronize()
torch.mps.compile_shader = orig
check("thread_race_first_call", len(qsilu._lib) == 1 and sum(calls) <= 2 and all(torch.equal(o, outs[0]) for o in outs),
      compile_calls=sum(calls), libs=len(qsilu._lib))

# 10. torch.func on MPS: auto -> eager inside transforms; metal: vmap rules, torch.func.grad raises (documented)
import torch.func as tf  # noqa: E402
fres = {}
xv = torch.randn(4, 5, device=dev) * 3
refd = torch.from_numpy(qsilu.qsilu_ref_deriv(xv.cpu().double().numpy())).float()
A, B = torch.randn(3, 6, device=dev), torch.randn(6, device=dev)
uv = torch.randn(3, 2, 10, device=dev)
try:
    be = "auto"
    g = tf.vmap(tf.vmap(tf.grad(lambda t: qsilu.qsilu(t, be))))(xv).cpu()
    j = tf.jacrev(lambda t: qsilu.qsilu(t, be))(xv[0]).cpu()
    gu = tf.vmap(tf.grad(lambda q: qsilu.qswiglu(q, be).sum()))(uv)
    gu_ref = torch.func.grad(lambda q: qsilu.qswiglu(q, "eager").sum())(uv)
    fres["auto"] = {"grad_max_err": (g - refd).abs().max().item(), "jac_diag_err": (j.diagonal() - refd[0]).abs().max().item(),
                    "qswiglu_vmap_grad_err": (gu - gu_ref).abs().max().item(), "grad_at_0": tf.grad(lambda t: qsilu.qsilu(t, be))(torch.zeros((), device=dev)).item()}
    fres["auto"]["ok"] = (fres["auto"]["grad_max_err"] < 1e-6 and fres["auto"]["jac_diag_err"] < 1e-6 and fres["auto"]["qswiglu_vmap_grad_err"] < 1e-5
                          and fres["auto"]["grad_at_0"] == 0.5)
except Exception as e:  # noqa: BLE001
    fres["auto"] = {"ok": False, "error": f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"}
try:
    be = "metal"
    v = tf.vmap(lambda t: qsilu.qsilu(t, be), in_dims=1, out_dims=1)(xv)
    hv = tf.vmap(lambda p: qsilu.qswiglu(p, B, be))(A)
    hu = tf.vmap(lambda q: qsilu.qswiglu(q, be), in_dims=1)(uv)
    fres["metal_vmap"] = {"vmap_eq": bool(torch.equal(v, qsilu.qsilu(xv, "metal"))),
                          "qswiglu_ab_vmap_unbatched_b": bool(torch.equal(hv, qsilu.qswiglu(A, B.expand(3, 6).contiguous(), "metal"))),
                          "qswiglu_vmap_dim1": bool(torch.equal(hu, qsilu.qswiglu(uv.transpose(0, 1).contiguous(), "metal")))}
    fres["metal_vmap"]["ok"] = all(fres["metal_vmap"].values())
except Exception as e:  # noqa: BLE001
    fres["metal_vmap"] = {"ok": False, "error": f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"}
try:
    tf.grad(lambda t: qsilu.qsilu(t, "metal").sum())(xv); fres["metal_grad_informative"] = "works"
except Exception as e:  # noqa: BLE001
    fres["metal_grad_informative"] = f"raises {type(e).__name__} (documented; use auto/eager under torch.func.grad)"
check("torch_func_mps", fres["auto"]["ok"] and fres["metal_vmap"]["ok"], **fres)

R["passed"] = all(v["passed"] for v in R.values() if isinstance(v, dict))
R["mps_seconds"] = time.time() - t0
R["torch"] = torch.__version__
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "q_torch_mps.json"), R, default=str)
print("ALL PASSED" if R["passed"] else "SOME FAILED", f"{R['mps_seconds']:.1f}s")
sys.exit(0 if R["passed"] else 1)
