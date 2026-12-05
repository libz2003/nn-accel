"""QSiLU on PyTorch CPU: gradcheck / gradgradcheck (float64), eager vs naive vs numpy reference (bitwise), float32 forward and
backward vs the float32 references, the float32 storage-point emulation (qsilu_f32_exact / qswiglu_f32_exact), qswiglu grads,
modules, non-contiguous, empty, NaN/Inf, half, errors, torch.func. Writes tests/out/q_torch_cpu.json.
Exit status: 0 only if passed, 1 otherwise."""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import qsilu  # noqa: E402

np.seterr(over="ignore", invalid="ignore")   # casts of +-1e300 etc. to float32 overflow to +-inf on purpose
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("Q_TORCH_THREADS", "2")))
R = {}


def check(name, ok, **info):
    R[name] = {"passed": bool(ok), **info}
    print(("PASS " if ok else "FAIL ") + name, {k: v for k, v in info.items() if not isinstance(v, list)})


def bits_equal(a, b):
    a = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
    b = b.detach().cpu().numpy() if torch.is_tensor(b) else np.asarray(b)
    if a.dtype != b.dtype:
        return False
    na, nb = np.isnan(a), np.isnan(b)
    u = np.uint64 if a.itemsize == 8 else np.uint32
    return bool(np.array_equal(na, nb) and np.array_equal(a[~na].view(u), b[~nb].view(u)))


def edge64():
    v = [0.0, -0.0, 5e-324, -5e-324, 1e-300, -1e-300, 1e-160, -1e-160, 1e-8, -1e-8, 1.0, -1.0, 5.62035, -5.62035, 0.9673, -0.9673,
         1.08259, -1.08259, 1e6, -1e6, 1e6 * (1 + 1e-12), -1e6 * (1 + 1e-12), 1e300, -1e300, float("inf"), float("-inf"), float("nan")]
    return torch.cat([torch.tensor(v, dtype=torch.float64), torch.randn(20000, dtype=torch.float64) * 5,
                      torch.empty(20000, dtype=torch.float64).uniform_(-40, 40)])


# 1. gradcheck (float64), points away from 0
def pts(*shape):
    x = torch.randn(*shape, dtype=torch.float64) * 3
    return torch.where(x.abs() < 1e-3, torch.full_like(x, 0.5), x)


for be in ("eager", "naive"):
    x = pts(7, 6).requires_grad_()
    ok1 = torch.autograd.gradcheck(lambda t: qsilu.qsilu(t, be), (x,))
    u = pts(5, 3, 8).requires_grad_()
    ok2 = torch.autograd.gradcheck(lambda t: qsilu.qswiglu(t, be), (u,))
    a, b = pts(4, 9).requires_grad_(), pts(4, 9).requires_grad_()
    ok3 = torch.autograd.gradcheck(lambda p, q: qsilu.qswiglu(p, q, be), (a, b))
    try:
        ok4 = torch.autograd.gradgradcheck(lambda t: qsilu.qsilu(t, be), (x,))
        ok5 = torch.autograd.gradgradcheck(lambda p, q: qsilu.qswiglu(p, q, be), (a, b))
    except Exception as e:  # noqa: BLE001
        ok4 = ok5 = False
        print("gradgradcheck error", be, e)
    check(f"gradcheck_{be}", ok1 and ok2 and ok3 and ok4 and ok5, qsilu=ok1, qswiglu=ok2, qswiglu_ab=ok3, gradgradcheck_qsilu=ok4,
          gradgradcheck_qswiglu_ab=ok5)
# gradcheck across the whole working range incl. near 0 (where the slope is continuous: 1/2 from both sides)
xs = torch.cat([torch.linspace(-30, 30, 61, dtype=torch.float64), torch.tensor([1e-4, -1e-4, 2e-3, -2e-3, 1e5, -1e5], dtype=torch.float64)])
xs = xs[xs != 0].clone().requires_grad_()
check("gradcheck_eager_wide_range", torch.autograd.gradcheck(lambda t: qsilu.qsilu(t, "eager"), (xs,)))

# 2. forward bitwise: eager == naive == numpy reference (float64)
x = edge64()
ye, yn = qsilu.qsilu(x, "eager"), qsilu.qsilu(x, "naive")
yr = qsilu.qsilu_ref(x.numpy())
check("forward_f64_eager_eq_naive_bitwise", bits_equal(ye, yn))
check("forward_f64_eager_eq_numpy_ref_bitwise", bits_equal(ye, yr), note="incl. +-0, denormals, +-1e300, +-inf, nan, 1e6 guard")

# 3. backward: eager == canonical derivative bitwise; eager vs naive equal up to rounding; 1/2 at +-0
x = edge64()
x = x[torch.isfinite(x)]
x = torch.cat([x, torch.tensor([0.0, -0.0], dtype=torch.float64)])
xe = x.clone().requires_grad_(); qsilu.qsilu(xe, "eager").sum().backward()
xn = x.clone().requires_grad_(); qsilu.qsilu(xn, "naive").sum().backward()
check("backward_f64_eager_eq_numpy_ref_deriv_bitwise", bits_equal(xe.grad, qsilu.qsilu_ref_deriv(x.numpy())))
z = x == 0
diff = (xe.grad - xn.grad)[~z].abs()
check("backward_f64_eager_vs_naive_nonzero_x", diff.max().item() < 1e-12, max_abs_diff=diff.max().item())
check("backward_at_zero", bool((xe.grad[z] == 0.5).all()) and bool((xn.grad[z] == 0.5).all()),
      eager_at_0=xe.grad[z].tolist(), naive_at_0=xn.grad[z].tolist(), inputs=["+0", "-0"])
# the derivative against a central difference of the canonical function (independent of the analytic formula)
xc = np.concatenate([np.linspace(-30, 30, 6001), [1e-6, -1e-6, 1e-3, -1e-3]])
h = 1e-6
fd = (qsilu.qsilu_ref(xc + h) - qsilu.qsilu_ref(xc - h)) / (2 * h)
check("deriv_vs_central_difference", float(np.abs(fd - qsilu.qsilu_ref_deriv(xc)).max()) < 1e-8,
      max_abs_diff=float(np.abs(fd - qsilu.qsilu_ref_deriv(xc)).max()))

# 4. float32: eager / naive forward == qsilu_ref_f32 (= C qsilu_f = JS qsiluF32) bitwise; eager backward == qsilu_ref_deriv_f32;
#    vs float64 reference within float32 rounding
x64 = torch.cat([torch.randn(200000, dtype=torch.float64) * 4, torch.empty(50000, dtype=torch.float64).uniform_(-60, 60)])
x32 = x64.float()
x32s = torch.cat([x32, torch.tensor([0.0, -0.0, 1e-45, -1e-45, 1e-40, -1e-40, 1.2e-38, -1.2e-38, 3.4e38, -3.4e38, 1e6, -1e6,
                                     float("inf"), float("-inf"), float("nan")]), torch.randn(5000) * 1e-39,
                  torch.from_numpy(np.random.default_rng(3).integers(0, 2 ** 32, 100_000, dtype=np.uint64).astype(np.uint32).view(np.float32))])
ref32 = torch.from_numpy(qsilu.qsilu_ref_f32(x32s.numpy()))
ok_f = {be: bits_equal(qsilu.qsilu(x32s, be), ref32) for be in ("eager", "naive")}
xg = x32s.clone().requires_grad_(); qsilu.qsilu(xg, "eager").sum().backward()
with np.errstate(all="ignore"):
    ok_d = bits_equal(xg.grad, torch.from_numpy(qsilu.qsilu_ref_deriv_f32(x32s.numpy())))
check("float32_forward_eq_canonical_f32_bitwise", all(ok_f.values()) and ok_d, **ok_f, eager_backward_eq_qsilu_ref_deriv_f32=ok_d,
      n=int(x32s.numel()), note="incl. 100,000 random float32 bit patterns; qsilu_ref_f32 = C qsilu_f = JS qsiluF32 (tests/out/q_parity.json)")
ref = torch.from_numpy(qsilu.qsilu_ref(x32.double().numpy()))
refd = torch.from_numpy(qsilu.qsilu_ref_deriv(x32.double().numpy()))
xx = x32.clone().requires_grad_(); y = qsilu.qsilu(xx, "eager"); y.sum().backward()
evr = ((y.double() - ref).abs() / ref.abs().clamp_min(1e-2)).max().item()
edr = (xx.grad.double() - refd).abs().max().item()
check("float32_vs_f64_ref", evr < 2e-6 and edr < 2e-6, max_rel_err_value=evr, max_abs_err_deriv=edr, note="relative to max(|y|, 1e-2)")

# 5. float32 storage-point emulation: qsilu_f32_exact / qswiglu_f32_exact on float64 tensors == the float32 computation bit for bit
xa = torch.cat([x64, torch.tensor([0.0, -0.0, 1e-45, -1e-45, 3.4028235677973366e38, -3.4028235677973366e38, 1e300, -1e300, float("inf"),
                                   float("-inf"), float("nan"), 1e6, -1e6], dtype=torch.float64)])
xb = torch.randn(xa.numel(), dtype=torch.float64) * 2
em = qsilu.qsilu_f32_exact(xa)
ok1 = em.dtype == torch.float64 and bits_equal(em.float(), torch.from_numpy(qsilu.qsilu_ref_f32(xa.numpy().astype(np.float32))))
hg = qsilu.qswiglu_f32_exact(xa, xb)
hr = (qsilu.qsilu_ref_f32(xa.numpy().astype(np.float32)) * xb.numpy().astype(np.float32)).astype(np.float32)
ok2 = bits_equal(hg.float(), hr)
u = torch.stack([xa, xb], 0).t().contiguous()                    # [n, 2] = [a | b] with h = 1
ok3 = bits_equal(qsilu.qswiglu_f32_exact(u).reshape(-1).float(), hr)
ok4 = bits_equal(qsilu.qswiglu_f32_exact(xa.float(), xb.float()), torch.from_numpy(hr)) and qsilu.qswiglu_f32_exact(xa.float(), xb.float()).dtype == torch.float32
ok5 = bits_equal(qsilu.qswiglu(xa.float(), xb.float(), "eager"), torch.from_numpy(hr))
check("f32_exact_emulation_bitwise", ok1 and ok2 and ok3 and ok4 and ok5, qsilu_f32_exact=ok1, qswiglu_f32_exact_ab=ok2, qswiglu_f32_exact_u=ok3,
      float32_in=ok4, eager_float32_gate_eq_emulation=ok5, n=int(xa.numel()))

# 6. qswiglu grads for a and b (float64): eager vs naive; only-a / only-b requires_grad; qswiglu(u) == qswiglu(a, b)
a, b = torch.randn(64, 33, dtype=torch.float64) * 3, torch.randn(64, 33, dtype=torch.float64)
g = torch.randn(64, 33, dtype=torch.float64)
outs = {}
for be in ("eager", "naive"):
    aa, bb = a.clone().requires_grad_(), b.clone().requires_grad_()
    hh = qsilu.qswiglu(aa, bb, be); (hh * g).sum().backward()
    outs[be] = (hh.detach(), aa.grad, bb.grad)
da = (outs["eager"][1] - outs["naive"][1]).abs().max().item()
check("qswiglu_ab_grads_eager_vs_naive", bits_equal(outs["eager"][0], outs["naive"][0]) and da < 1e-12 and bits_equal(outs["eager"][2], outs["naive"][2]),
      grad_a_max_abs_diff=da)
aa = a.clone().requires_grad_(); hh = qsilu.qswiglu(aa, b, "eager"); (hh * g).sum().backward(); ok_a = bits_equal(aa.grad, outs["eager"][1])
bb = b.clone().requires_grad_(); hh = qsilu.qswiglu(a, bb, "eager"); (hh * g).sum().backward(); ok_b = bits_equal(bb.grad, outs["eager"][2])
check("qswiglu_ab_partial_requires_grad", ok_a and ok_b, only_a=ok_a, only_b=ok_b)
u = torch.cat([a, b], -1).requires_grad_()
hh = qsilu.qswiglu(u, "eager"); (hh * g).sum().backward()
check("qswiglu_u_eq_qswiglu_ab", bits_equal(hh, outs["eager"][0]) and bits_equal(u.grad[:, :33], outs["eager"][1]) and bits_equal(u.grad[:, 33:], outs["eager"][2]))

# 7. modules
x = torch.randn(3, 5, 7)
check("module_QSiLU", bits_equal(qsilu.QSiLU("eager")(x), qsilu.QSiLU("naive")(x)), repr=repr(qsilu.QSiLU("eager")))
torch.manual_seed(1); f1 = qsilu.QSwiGLUFFN(16, 24, backend="eager")
torch.manual_seed(1); f2 = qsilu.QSwiGLUFFN(16, 24, backend="naive")
x = torch.randn(8, 5, 16)
y1, y2 = f1(x), f2(x)
y1.square().sum().backward(); y2.square().sum().backward()
gd = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(f1.parameters(), f2.parameters()))
check("module_QSwiGLUFFN", y1.shape == (8, 5, 16) and bits_equal(y1, y2) and gd < 1e-5, param_grad_max_abs_diff=gd,
      ff1=list(f1.ff1.weight.shape), ff2=list(f1.ff2.weight.shape))
check("module_QSwiGLU", qsilu.QSwiGLU("eager")(torch.randn(2, 10)).shape == (2, 5))

# 8. non-contiguous, empty
xc = torch.randn(40, 30, dtype=torch.float64)
ok = all(bits_equal(qsilu.qsilu(xc.t(), be), qsilu.qsilu(xc.t().contiguous(), be)) for be in ("eager", "naive"))
ut = torch.randn(20, 12, dtype=torch.float64).t()
ok2 = bits_equal(qsilu.qswiglu(ut, "eager"), qsilu.qswiglu(ut.contiguous(), "eager"))
ok3 = bits_equal(qsilu.qsilu(xc[:, ::3], "eager"), qsilu.qsilu(xc[:, ::3].contiguous(), "eager"))
check("non_contiguous", ok and ok2 and ok3, transposed=ok, u_transposed=ok2, strided=ok3)
ok = True
for shp in [(0,), (3, 0, 4), (0, 6)]:
    for be in ("eager", "naive", "auto"):
        e = torch.empty(shp, requires_grad=True)
        y = qsilu.qsilu(e, be); y.sum().backward()
        ok &= y.shape == e.shape and e.grad.shape == e.shape
        if shp[-1] % 2 == 0:
            e2 = torch.empty(shp, requires_grad=True); hh = qsilu.qswiglu(e2, be); hh.sum().backward()
            ok &= hh.shape == shp[:-1] + (shp[-1] // 2,)
check("empty_tensors", ok)

# 9. NaN / Inf / signed zero
x = torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0, 0.0], dtype=torch.float64)
res = {}
for be in ("eager", "naive"):
    xx = x.clone().requires_grad_(); y = qsilu.qsilu(xx, be); y.sum().backward()
    res[be] = {"y": [repr(v) for v in y.tolist()], "grad": [repr(v) for v in xx.grad.tolist()]}
m_inf = repr(float(qsilu.qsilu_ref(-np.inf)))
ok = all(np.isnan(float(res[be]["y"][0])) and res[be]["y"][1] == "inf" and res[be]["y"][2] == m_inf and res[be]["y"][3] == "-0.0"
         and res[be]["y"][4] == "0.0" and res[be]["grad"][3:] == ["0.5", "0.5"] for be in res) and np.isnan(float(res["eager"]["grad"][0]))
check("nan_inf", ok, inputs=["nan", "inf", "-inf", "-0.0", "0.0"], eager=res["eager"], naive=res["naive"], minus_inf_value=m_inf,
      note="nan -> nan, inf -> inf, -inf -> R(1e6) = -5.86e-7, -0 -> -0; eager grad nan at nan (naive: autograd's where/clamp give a number)")

# 10. half precision on CPU (computed in float32)
x = torch.cat([torch.randn(5000) * 4, torch.tensor([30.0, -30.0, 100.0, -100.0, 300.0, -300.0, 60000.0, -60000.0])])
out = {}
for dt in (torch.float16, torch.bfloat16):
    for be in ("eager", "naive"):
        xh = x.to(dt).requires_grad_(); y = qsilu.qsilu(xh, be); y.float().sum().backward()
        ref = torch.from_numpy(qsilu.qsilu_ref_f32(xh.detach().float().numpy())).to(dt).float()
        out[f"{dt}_{be}"] = {"finite": bool(torch.isfinite(y).all()), "y_eq_rounded_f32_ref": bool((y.float() == ref).all()), "dtype_ok": y.dtype == dt}
check("half_dtypes_cpu", all(v["finite"] and v["dtype_ok"] and v["y_eq_rounded_f32_ref"] for v in out.values()), **out,
      note="half / bf16 computed in float32 (a t^2 would overflow half at |x| > ~196), then rounded once")

# 11. errors / calling forms / auto
errs = {}
for name, fn in [("odd_last_dim", lambda: qsilu.qswiglu(torch.randn(3, 5))), ("metal_on_cpu", lambda: qsilu.qsilu(torch.randn(3), "metal")),
                 ("bad_backend", lambda: qsilu.qsilu(torch.randn(3), "fast")), ("shape_mismatch", lambda: qsilu.qswiglu(torch.randn(3), torch.randn(4))),
                 ("int_eager", lambda: qsilu.qsilu(torch.arange(-3, 4), "eager")), ("int_auto", lambda: qsilu.qsilu(torch.arange(-3, 4))),
                 ("bool_qswiglu", lambda: qsilu.qswiglu(torch.ones(2, 4, dtype=torch.bool))),
                 ("backend_twice", lambda: qsilu.qswiglu(torch.randn(4), "eager", backend="naive")),
                 ("f32_exact_int", lambda: qsilu.qsilu_f32_exact(torch.arange(3))),
                 ("f32_exact_odd", lambda: qsilu.qswiglu_f32_exact(torch.randn(3, 5)))]:
    try:
        fn(); errs[name] = "no error"
    except (ValueError, TypeError) as e:
        errs[name] = f"{type(e).__name__}: {e}"
check("errors", all(v != "no error" for v in errs.values()), **errs)
u = torch.randn(4, 10, dtype=torch.float64) * 3; a, b = u[:, :5], u[:, 5:]
r = qsilu.qswiglu(u, backend="eager")
forms = {"u": qsilu.qswiglu(u), "u_pos": qsilu.qswiglu(u, "eager"), "u_naive_kw": qsilu.qswiglu(u, backend="naive"),
         "ab": qsilu.qswiglu(a, b), "ab_pos": qsilu.qswiglu(a, b, "eager"), "ab_kw": qsilu.qswiglu(a, b, backend="naive")}
check("qswiglu_call_forms", all(bits_equal(v, r) for v in forms.values()), **{k: bits_equal(v, r) for k, v in forms.items()})
check("auto_cpu_is_eager", qsilu._pick("auto", torch.randn(2)) == "eager")

# 12. torch.func: grad, vmap, jacrev
import torch.func as tf  # noqa: E402
xs = torch.randn(6, dtype=torch.float64) * 3
refd = torch.from_numpy(qsilu.qsilu_ref_deriv(xs.numpy()))
fres = {}
for be in ("eager", "naive", "auto"):
    try:
        gg = tf.vmap(tf.grad(lambda t: qsilu.qsilu(t, be)))(xs)
        j = tf.jacrev(lambda t: qsilu.qsilu(t, be))(xs)
        v = tf.vmap(lambda t: qsilu.qsilu(t, be))(xs.view(3, 2))
        Am, Bm = torch.randn(4, 5, dtype=torch.float64), torch.randn(4, 5, dtype=torch.float64)
        ga = tf.vmap(tf.grad(lambda p, q: qsilu.qswiglu(p, q, be).sum()))(Am, Bm)
        ga_ref = torch.from_numpy(qsilu.qsilu_ref_deriv(Am.numpy())) * Bm
        fres[be] = {"grad_vs_ref": (gg - refd).abs().max().item(), "jac_offdiag": (j - torch.diag(j.diagonal())).abs().max().item(),
                    "vmap_eq": bits_equal(v.reshape(-1), qsilu.qsilu(xs, be)), "qswiglu_ab_grad_vs_ref": (ga - ga_ref).abs().max().item()}
        fres[be]["ok"] = fres[be]["grad_vs_ref"] < 1e-15 and fres[be]["jac_offdiag"] == 0 and fres[be]["vmap_eq"] and fres[be]["qswiglu_ab_grad_vs_ref"] < 1e-14
    except Exception as e:  # noqa: BLE001
        fres[be] = {"ok": False, "error": f"{type(e).__name__}: {PT.scrub(str(e))[:200]}"}
check("torch_func", all(v["ok"] for v in fres.values()), **fres)

R["passed"] = all(v["passed"] for v in R.values() if isinstance(v, dict))
R["torch"] = torch.__version__
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "q_torch_cpu.json"), R, default=str)
print("ALL PASSED" if R["passed"] else "SOME FAILED")
sys.exit(0 if R["passed"] else 1)
