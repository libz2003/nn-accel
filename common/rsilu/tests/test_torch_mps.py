"""(d) PyTorch on MPS: metal vs eager vs float64 reference, forward and backward, realistic and odd shapes; auto -> metal;
non-contiguous / offset / empty / NaN-Inf / float16. Writes tests/out/torch_mps.json. Short (a few seconds of MPS).
Exit status: 0 only if passed, 1 otherwise, 77 = skipped (SKIP_MPS or no MPS device: a skip record in its out file)."""
import os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import rsilu  # noqa: E402

# run alone with SKIP_MPS or without an MPS device: the skip record (run_all.sh does not call this test then), exit 77
if os.environ.get("SKIP_MPS") or not torch.backends.mps.is_available():
    PT.skip_test("torch_mps", PT.REASONS["skipMps" if os.environ.get("SKIP_MPS") else "noMps"], [], os.path.join(HERE, "out", "torch_mps.json"))
dev = "mps"
torch.manual_seed(0)
R = {}
t0 = time.time()


def check(name, ok, **info):
    R[name] = {"passed": bool(ok), **info}
    print(("PASS " if ok else "FAIL ") + name, info)


def ref_val(x64):
    return torch.from_numpy(rsilu.rsilu_ref(x64.numpy()))


def ref_der(x64):
    return torch.from_numpy(rsilu.rsilu_ref_deriv(x64.numpy()))


def err(m, ref, rtol=1e-6):
    """max |m - ref| / (|ref| + atol), atol = 1e-6 * max|ref| (values crossing 0 have no meaningful relative error)."""
    m = m.detach().cpu().double(); atol = 1e-6 * ref.abs().max().item()
    e = (m - ref).abs()
    big = ref.abs() > 1e-3
    return {"max_abs": e.max().item(), "max_scaled": (e / (rtol * ref.abs() + atol)).max().item(),
            "max_rel_where_|ref|>1e-3": (e[big] / ref.abs()[big]).max().item() if big.any() else 0.0}


def gate_case(shape, backend, fn="rswiglu"):
    u = torch.randn(shape) * 2.5
    g = torch.randn(shape[:-1] + (shape[-1] // 2,))
    H = shape[-1] // 2
    u64, g64 = u.double(), g.double()
    a64, b64 = u64[..., :H], u64[..., H:]
    s = ref_val(a64); ds = ref_der(a64)
    h_ref, ga_ref, gb_ref = s * b64, g64 * b64 * ds, g64 * s
    um = u.to(dev).requires_grad_()
    if fn == "rswiglu":
        h = rsilu.rswiglu(um, backend)
        h.backward(g.to(dev))
        ga, gb = um.grad[..., :H], um.grad[..., H:]
    else:
        a, b = u[..., :H].contiguous().to(dev).requires_grad_(), u[..., H:].contiguous().to(dev).requires_grad_()
        h = rsilu.rswiglu(a, b, backend)
        h.backward(g.to(dev))
        ga, gb = a.grad, b.grad
    torch.mps.synchronize()
    return h, ga, gb, h_ref, ga_ref, gb_ref


# 1. gate on realistic + odd shapes: metal and eager vs float64 reference; metal vs eager
TOL = 1.0   # max_scaled <= 1  <=>  |err| <= 1e-6 |ref| + 1e-6 max|ref|
for shape in [(1024, 23, 170), (7, 13, 34), (3, 2), (1, 1, 1, 6), (5, 1022)]:
    for fn in ("rswiglu", "rswiglu_ab"):
        res = {}
        outs = {}
        for be in ("metal", "eager"):
            torch.manual_seed(1)
            h, ga, gb, h_ref, ga_ref, gb_ref = gate_case(shape, be, fn)
            outs[be] = (h.detach().cpu(), ga.detach().cpu(), gb.detach().cpu())
            res[be] = {"fwd": err(h, h_ref), "grad_a": err(ga, ga_ref), "grad_b": err(gb, gb_ref)}
        mve = {k: (outs["metal"][i] - outs["eager"][i]).abs().max().item() for i, k in enumerate(("fwd", "grad_a", "grad_b"))}
        ok = all(r["max_scaled"] <= TOL for be in res for r in res[be].values())
        check(f"gate_{fn}_{'x'.join(map(str, shape))}", ok, **res, metal_minus_eager_max_abs=mve)

# 2. rsilu elementwise
for shape in [(1024, 23, 85), (1001,), (3, 7, 5)]:
    torch.manual_seed(2)
    x = torch.randn(shape) * 4
    x[..., 0] = 0.0
    g = torch.randn(shape)
    s, ds = ref_val(x.double()), ref_der(x.double())
    res = {}
    for be in ("metal", "eager"):
        xm = x.to(dev).requires_grad_(); y = rsilu.rsilu(xm, be); y.backward(g.to(dev)); torch.mps.synchronize()
        res[be] = {"fwd": err(y, s), "grad": err(xm.grad, g.double() * ds), "grad_at_0": xm.grad.cpu()[..., 0].div(g[..., 0]).unique().tolist()[:3]}
    ok = all(res[be][k]["max_scaled"] <= TOL for be in res for k in ("fwd", "grad"))
    check(f"rsilu_{'x'.join(map(str, shape))}", ok, **res)

# 3. auto selects metal (and gives the metal result)
x = torch.randn(100, 32, device=dev)
same = torch.equal(rsilu.rsilu(x), rsilu.rsilu(x, "metal"))
check("auto_selects_metal", rsilu._pick("auto", x) == "metal" and rsilu._pick("auto", x.half()) == "metal" and same
      and rsilu._pick("auto", x.cpu().double()) == "eager" and rsilu._pick("auto", x.bfloat16()) == ("metal" if rsilu.metal_bf16_available() else "eager"),
      f32=rsilu._pick("auto", x), f16=rsilu._pick("auto", x.half()), bf16=rsilu._pick("auto", x.bfloat16()), same_result=same)

# 4. non-contiguous, storage offset, empty
u = torch.randn(40, 64, device=dev)
ut = torch.randn(64, 40, device=dev).t()
ok1 = torch.equal(rsilu.rswiglu(ut, "metal"), rsilu.rswiglu(ut.contiguous(), "metal"))
xo = torch.randn(1000, device=dev)[7:]
ok2 = torch.equal(rsilu.rsilu(xo, "metal"), rsilu.rsilu(xo.clone(), "metal"))
a, b = u.chunk(2, -1)
ok3 = torch.equal(rsilu.rswiglu(a, b, "metal"), rsilu.rswiglu(u, "metal"))
ag, bg = a.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()
ut2 = ut.detach().clone().requires_grad_(); h = rsilu.rswiglu(ut2.t().contiguous().t(), "metal"); h.sum().backward()
ok4 = ut2.grad is not None and ut2.grad.shape == ut2.shape
oke = True
for shp in [(0,), (3, 0, 4), (0, 6)]:
    e = torch.empty(shp, device=dev, requires_grad=True); y = rsilu.rsilu(e, "metal"); y.sum().backward()
    oke &= y.shape == e.shape and e.grad.shape == e.shape
    e2 = torch.empty(shp, device=dev, requires_grad=True); h = rsilu.rswiglu(e2, "metal"); h.sum().backward()
    oke &= h.shape == shp[:-1] + (shp[-1] // 2,) and e2.grad.shape == e2.shape
check("noncontig_offset_empty", ok1 and ok2 and ok3 and ok4 and oke, transposed_u=ok1, offset_view=ok2, chunks_rswiglu_ab=ok3, grad_noncontig=ok4, empty=oke)

# 5. NaN / Inf / signed zero, values and grads (metal)
x = torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0, 0.0, 1e7, -1e7], device=dev, requires_grad=True)
y = rsilu.rsilu(x, "metal"); y.sum().backward()
yv, gv = y.detach().cpu().tolist(), x.grad.cpu().tolist()
ok = (np.isnan(yv[0]) and yv[1] == float("inf") and abs(yv[2] + 7.064e-13) < 1e-15 and str(yv[3]) == "-0.0" and str(yv[4]) == "0.0"
      and np.isnan(gv[0]) and gv[3] == 0.5 and gv[4] == 0.5)
check("metal_nan_inf_zero", ok, inputs=["nan", "inf", "-inf", "-0", "0", "1e7", "-1e7"], y=[repr(v) for v in yv], grad=[repr(v) for v in gv])

# 6. float16 metal vs float64 reference (rounded to half)
x = torch.randn(1024, 23, 170) * 3
xh = x.half()
um = xh.to(dev).requires_grad_(); h = rsilu.rswiglu(um, "metal"); g = torch.randn(1024, 23, 85).half(); h.backward(g.to(dev))
u64 = xh.double(); a64, b64 = u64[..., :85], u64[..., 85:]
s, ds = ref_val(a64), ref_der(a64)
href = (s * b64)
e_f = ((h.detach().cpu().double() - href).abs() / (href.abs() + 1e-3)).max().item()
ga_ref = g.double() * b64 * ds
e_g = ((um.grad.cpu()[..., :85].double() - ga_ref).abs() / (ga_ref.abs() + 1e-3)).max().item()
he = rsilu.rswiglu(xh.to(dev), "eager")
diff_eager = (h.detach() - he).abs().max().item()
check("float16_metal", e_f < 2e-3 and e_g < 2e-3 and h.dtype == torch.float16, fwd_max_rel=e_f, grad_a_max_rel=e_g,
      metal_minus_eager_max_abs=diff_eager, note="relative to |ref| + 1e-3; half has 11 significant bits (2^-11 = 4.9e-4)")

# 7. integer tensors are refused loudly (all backends)
msgs = {}
for be in ("metal", "auto", "eager"):
    try:
        rsilu.rsilu(torch.arange(-3, 4, device=dev, dtype=torch.int32), be); msgs[be] = "no error"
    except TypeError as e:
        msgs[be] = str(e)
check("int_refused", all(m != "no error" for m in msgs.values()), **msgs)

# 8. float32 forward bit for bit == canonical float32 (rsilu_ref_f32 = C rsilu_f = JS rsiluF32): metal and MPS eager.
#    Allowed exceptions: float32 denormal input or output (the GPU flushes denormals to zero).
FMIN = np.float32(1.1754943508222875e-38)
rng = np.random.default_rng(7)
xs = np.concatenate([np.array([0.0, -0.0, 1e-45, -1e-45, 1e-40, -1e-40, 1.2e-38, -1.2e-38, 3.4e38, -3.4e38, 1e6, -1e6, 1.0000001e6, -1.0000001e6,
                               np.inf, -np.inf, np.nan], np.float32),
                     rng.integers(0, 2 ** 32, 300_000, dtype=np.uint64).astype(np.uint32).view(np.float32),   # all bit patterns
                     (rng.standard_normal(400_000) * 4).astype(np.float32), rng.uniform(-40, 40, 200_000).astype(np.float32),
                     rng.uniform(-2e6, 2e6, 50_000).astype(np.float32)])
gs = (rng.standard_normal(xs.size)).astype(np.float32)
yr = rsilu.rsilu_ref_f32(xs)
with np.errstate(all="ignore"):
    dr = (gs * rsilu.rsilu_ref_deriv_f32(xs)).astype(np.float32)
den_x = (np.abs(xs) < FMIN) & (xs != 0)


def mism(y, ref, extra_den):
    na, nb = np.isnan(y), np.isnan(ref)
    bad = (na != nb) | (~na & (y.view(np.uint32) != ref.view(np.uint32)))
    den = den_x | ((np.abs(ref) < FMIN) & (ref != 0)) | extra_den
    return int(bad.sum()), int((bad & ~den).sum())


res = {}
xm, gm = torch.from_numpy(xs).to(dev), torch.from_numpy(gs).to(dev)
for be in ("metal", "eager"):
    xx = xm.clone().requires_grad_()
    y = rsilu.rsilu(xx, be); y.backward(gm); torch.mps.synchronize()
    tot, nonden = mism(y.detach().cpu().numpy(), yr, False)
    gtot, gnonden = mism(xx.grad.cpu().numpy(), dr, False)
    res[be] = {"fwd_mismatches": tot, "fwd_mismatches_not_denormal": nonden, "bwd_mismatches": gtot, "bwd_mismatches_not_denormal": gnonden}
# gate: rswiglu metal forward == fround(rsilu_ref_f32(a) * b)
H = 85
u = (rng.standard_normal((2048, 2 * H)) * 3).astype(np.float32)
hr = (rsilu.rsilu_ref_f32(u[:, :H]) * u[:, H:]).astype(np.float32)
hm = rsilu.rswiglu(torch.from_numpy(u).to(dev), "metal").cpu().numpy()
res["rswiglu_metal_fwd_mismatches"] = int((hm.view(np.uint32) != hr.view(np.uint32)).sum())
check("float32_bitwise_eq_canonical", all(res[be][k] == 0 for be in ("metal", "eager") for k in ("fwd_mismatches_not_denormal", "bwd_mismatches_not_denormal"))
      and res["rswiglu_metal_fwd_mismatches"] == 0, n=int(xs.size), **res,
      note="fwd vs rsilu_ref_f32 (= C rsilu_f = JS rsiluF32), bwd (g * RSiLU') vs fround(g * rsilu_ref_deriv_f32); "
           "only float32 denormal inputs/outputs may differ (GPU flush to zero)")

# 9. float16 / bfloat16 metal forward == canonical float32 rounded once (half computed in float32 in the kernel)
xs16 = (rng.standard_normal(200_000) * 4).astype(np.float32)
hres = {}
for dt in (torch.float16, torch.bfloat16):
    xh = torch.from_numpy(xs16).to(dt)
    ref = torch.from_numpy(rsilu.rsilu_ref_f32(xh.float().numpy())).to(dt)
    if dt == torch.bfloat16 and not rsilu.metal_bf16_available():
        hres[str(dt)] = "no bfloat kernels (Metal < 3.1)"; continue
    xm16 = xh.to(dev).requires_grad_()
    y = rsilu.rsilu(xm16, "metal"); y.sum().backward()
    refd = torch.from_numpy(rsilu.rsilu_ref_deriv(xh.double().numpy()))
    hres[str(dt)] = {"fwd_bitwise_eq_rounded_canonical_f32": bool(torch.equal(y.cpu(), ref)),
                     "fwd_mismatches": int((y.cpu() != ref).sum()),
                     "grad_max_abs_err_vs_f64": (xm16.grad.cpu().double() - refd).abs().max().item(), "dtype": str(y.dtype)}
check("half_types_metal", all(isinstance(v, str) or (v["fwd_bitwise_eq_rounded_canonical_f32"] and v["grad_max_abs_err_vs_f64"] < 1e-2) for v in hres.values()),
      bf16_kernels=rsilu.metal_bf16_available(), **hres)

# 10. first metal call from 6 threads at once compiles the kernels once
import threading
calls = []
orig = torch.mps.compile_shader
def counting(src):
    calls.append(1); return orig(src)
torch.mps.compile_shader = counting
rsilu._lib.clear()
xt = torch.randn(64, device=dev)
outs = [None] * 6
def worker(k):
    outs[k] = rsilu.rsilu(xt, "metal")
ths = [threading.Thread(target=worker, args=(k,)) for k in range(6)]
[t.start() for t in ths]; [t.join() for t in ths]
torch.mps.synchronize()
torch.mps.compile_shader = orig
check("thread_race_first_call", len(rsilu._lib) == 1 and sum(calls) <= 2 and all(torch.equal(o, outs[0]) for o in outs),
      compile_calls=sum(calls), libs=len(rsilu._lib), note="<= 2 calls: one try with bfloat, one fallback without (only on Metal < 3.1)")

# 11. torch.func on MPS. auto: inside transforms it picks eager (grad / vmap / jacrev all work). metal: vmap rules
#     (forward), torch.func.grad raises (torch's custom-op autograd has no functorch support).
import torch.func as tf
fres = {}
xv = torch.randn(4, 5, device=dev) * 3
refd = torch.from_numpy(rsilu.rsilu_ref_deriv(xv.cpu().double().numpy())).float()
A, B = torch.randn(3, 6, device=dev), torch.randn(6, device=dev)
uv = torch.randn(3, 2, 10, device=dev)
try:
    be = "auto"
    g = tf.vmap(tf.vmap(tf.grad(lambda t: rsilu.rsilu(t, be))))(xv).cpu()
    j = tf.jacrev(lambda t: rsilu.rsilu(t, be))(xv[0]).cpu()
    gu = tf.vmap(tf.grad(lambda q: rsilu.rswiglu(q, be).sum()))(uv)
    gu_ref = torch.func.grad(lambda q: rsilu.rswiglu(q, "eager").sum())(uv)
    fres["auto"] = {"grad_max_err": (g - refd).abs().max().item(), "jac_diag_err": (j.diagonal() - refd[0]).abs().max().item(),
                    "rswiglu_vmap_grad_err": (gu - gu_ref).abs().max().item(), "grad_at_0": tf.grad(lambda t: rsilu.rsilu(t, be))(torch.zeros((), device=dev)).item()}
    fres["auto"]["ok"] = (fres["auto"]["grad_max_err"] < 1e-6 and fres["auto"]["jac_diag_err"] < 1e-6 and fres["auto"]["rswiglu_vmap_grad_err"] < 1e-5
                          and fres["auto"]["grad_at_0"] == 0.5)
except Exception as e:  # noqa: BLE001
    fres["auto"] = {"ok": False, "error": f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"}
try:
    be = "metal"
    v = tf.vmap(lambda t: rsilu.rsilu(t, be), in_dims=1, out_dims=1)(xv)
    hv = tf.vmap(lambda p: rsilu.rswiglu(p, B, be))(A)
    hu = tf.vmap(lambda q: rsilu.rswiglu(q, be), in_dims=1)(uv)
    fres["metal_vmap"] = {"vmap_eq": bool(torch.equal(v, rsilu.rsilu(xv, "metal"))),
                          "rswiglu_ab_vmap_unbatched_b": bool(torch.equal(hv, rsilu.rswiglu(A, B.expand(3, 6).contiguous(), "metal"))),
                          "rswiglu_vmap_dim1": bool(torch.equal(hu, rsilu.rswiglu(uv.transpose(0, 1).contiguous(), "metal")))}
    fres["metal_vmap"]["ok"] = all(fres["metal_vmap"].values())
except Exception as e:  # noqa: BLE001
    fres["metal_vmap"] = {"ok": False, "error": f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"}
try:
    tf.grad(lambda t: rsilu.rsilu(t, "metal").sum())(xv); fres["metal_grad_informative"] = "works"
except Exception as e:  # noqa: BLE001
    fres["metal_grad_informative"] = f"raises {type(e).__name__} (documented; use auto/eager under torch.func.grad)"
check("torch_func_mps", fres["auto"]["ok"] and fres["metal_vmap"]["ok"], **fres)

R["passed"] = all(v["passed"] for v in R.values() if isinstance(v, dict))
R["mps_seconds"] = time.time() - t0
R["torch"] = torch.__version__
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "torch_mps.json"), R, default=str)
print("ALL PASSED" if R["passed"] else "SOME FAILED", f"{R['mps_seconds']:.1f}s")
sys.exit(0 if R["passed"] else 1)
