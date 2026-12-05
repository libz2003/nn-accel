"""(c) PyTorch on CPU: gradcheck, eager vs naive vs numpy reference, rswiglu grads, modules, non-contiguous, empty, NaN/Inf, half.
Writes tests/out/torch_cpu.json.
Exit status: 0 only if passed, 1 otherwise."""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import rsilu  # noqa: E402

torch.manual_seed(0)
R = {}


def check(name, ok, **info):
    R[name] = {"passed": bool(ok), **info}
    print(("PASS " if ok else "FAIL ") + name, {k: v for k, v in info.items() if not isinstance(v, list)})


def bits_equal(a, b):
    a, b = a.detach().cpu().double().numpy(), b.detach().cpu().double().numpy() if torch.is_tensor(b) else b
    na, nb = np.isnan(a), np.isnan(b)
    return bool(np.array_equal(na, nb) and np.array_equal(a[~na].view(np.uint64), b[~nb].view(np.uint64)))


def edge64():
    v = [0.0, -0.0, 5e-324, -5e-324, 1e-300, -1e-300, 1e-8, -1e-8, 1.0, -1.0, 10.6096, -10.6096, 26.6287, -26.6287,
         1e6, -1e6, 1e6 * (1 + 1e-12), -1e6 * (1 + 1e-12), 1e300, -1e300, float("inf"), float("-inf"), float("nan")]
    return torch.cat([torch.tensor(v, dtype=torch.float64), torch.randn(20000, dtype=torch.float64) * 5,
                      torch.empty(20000, dtype=torch.float64).uniform_(-40, 40)])


# 1. gradcheck (float64), points away from 0
def pts(*shape):
    x = torch.randn(*shape, dtype=torch.float64) * 3
    return torch.where(x.abs() < 1e-3, torch.full_like(x, 0.5), x)

for be in ("eager", "naive"):
    x = pts(7, 6).requires_grad_()
    ok1 = torch.autograd.gradcheck(lambda t: rsilu.rsilu(t, be), (x,))
    u = pts(5, 3, 8).requires_grad_()
    ok2 = torch.autograd.gradcheck(lambda t: rsilu.rswiglu(t, be), (u,))
    a, b = pts(4, 9).requires_grad_(), pts(4, 9).requires_grad_()
    ok3 = torch.autograd.gradcheck(lambda p, q: rsilu.rswiglu(p, q, be), (a, b))
    try:
        ok4 = torch.autograd.gradgradcheck(lambda t: rsilu.rsilu(t, be), (x,))
        gg = "ok" if ok4 else "failed"
    except Exception as e:  # noqa: BLE001
        ok4, gg = False, f"{type(e).__name__}: {PT.scrub(str(e))[:120]}"
    check(f"gradcheck_{be}", ok1 and ok2 and ok3, rsilu=ok1, rswiglu=ok2, rswiglu_ab=ok3, gradgradcheck_rsilu_informative=gg)

# 2. forward bitwise: eager == naive == numpy reference (float64)
x = edge64()
ye, yn = rsilu.rsilu(x, "eager"), rsilu.rsilu(x, "naive")
yr = rsilu.rsilu_ref(x.numpy())
check("forward_f64_eager_eq_naive_bitwise", bits_equal(ye, yn))
check("forward_f64_eager_eq_numpy_ref_bitwise", bits_equal(ye, yr), note="incl. +-0, denormals, +-1e300, +-inf, nan, 1e6 guard")

# 3. backward: eager == canonical derivative bitwise; eager vs naive equal up to rounding except at x == 0
x = edge64()
x = x[torch.isfinite(x)]
x = torch.cat([x, torch.tensor([0.0, -0.0], dtype=torch.float64)])
xe = x.clone().requires_grad_(); rsilu.rsilu(xe, "eager").sum().backward()
xn = x.clone().requires_grad_(); rsilu.rsilu(xn, "naive").sum().backward()
ref_d = rsilu.rsilu_ref_deriv(x.numpy())
check("backward_f64_eager_eq_numpy_ref_deriv_bitwise", bits_equal(xe.grad, ref_d))
z = x == 0
diff = (xe.grad - xn.grad)[~z].abs()
rel = (diff / xe.grad[~z].abs().clamp_min(1e-300)).max().item()
check("backward_f64_eager_vs_naive_nonzero_x", diff.max().item() < 1e-12, max_abs_diff=diff.max().item(), max_rel_diff=rel)
check("backward_at_zero", bool((xe.grad[z] == 0.5).all()) and bool((xn.grad[z] == 0.5).all()),
      eager_at_0=xe.grad[z].tolist(), naive_at_0=xn.grad[z].tolist(), inputs=["+0", "-0"],
      note="both give the true 1/2 (naive: t = where(x < 0, -x, x) + 0.0 has autograd slope 1 at 0)")

# 4. float32 eager/naive vs float64 reference
x64 = torch.cat([torch.randn(200000, dtype=torch.float64) * 4, torch.empty(50000, dtype=torch.float64).uniform_(-60, 60)])
x32 = x64.float()
ref = torch.from_numpy(rsilu.rsilu_ref(x32.double().numpy()))
refd = torch.from_numpy(rsilu.rsilu_ref_deriv(x32.double().numpy()))
for be in ("eager", "naive"):
    xx = x32.clone().requires_grad_(); y = rsilu.rsilu(xx, be); y.sum().backward()
    ev = ((y.double() - ref).abs() / ref.abs().clamp_min(1e-2)).max().item()
    ed = ((xx.grad.double() - refd).abs()).max().item()
    check(f"float32_{be}_vs_f64_ref", ev < 2e-6 and ed < 2e-6, max_rel_err_value=ev, max_abs_err_deriv=ed,
          note="relative to max(|y|, 1e-2)")
check("float32_eager_eq_naive_forward_bitwise", bits_equal(rsilu.rsilu(x32, "eager"), rsilu.rsilu(x32, "naive")))
# float32 forward == canonical float32 (= C rsilu_f / JS rsiluF32) bit for bit, incl. specials and float denormals
x32s = torch.cat([x32, torch.tensor([0.0, -0.0, 1e-45, -1e-45, 1e-40, -1e-40, 1.2e-38, -1.2e-38, 3.4e38, -3.4e38, 1e6, -1e6,
                                     float("inf"), float("-inf"), float("nan")]), (torch.randn(5000) * 1e-39)])
ref32 = torch.from_numpy(rsilu.rsilu_ref_f32(x32s.numpy()))
ok_f = {be: bits_equal(rsilu.rsilu(x32s, be), ref32) for be in ("eager", "naive")}
xg = x32s.clone().requires_grad_(); rsilu.rsilu(xg, "eager").sum().backward()
ok_d = bits_equal(xg.grad, torch.from_numpy(rsilu.rsilu_ref_deriv_f32(x32s.numpy())))
check("float32_forward_eq_canonical_f32_bitwise", all(ok_f.values()) and ok_d, **ok_f, eager_backward_eq_rsilu_ref_deriv_f32=ok_d,
      n=int(x32s.numel()), note="rsilu_ref_f32 = C rsilu_f = JS rsiluF32 (tests/out/parity.json)")

# 5. rswiglu grads for a and b (float64): eager vs naive; only-a / only-b requires_grad; rswiglu(u) == rswiglu_ab(chunks)
a, b = torch.randn(64, 33, dtype=torch.float64) * 3, torch.randn(64, 33, dtype=torch.float64)
g = torch.randn(64, 33, dtype=torch.float64)
outs = {}
for be in ("eager", "naive"):
    aa, bb = a.clone().requires_grad_(), b.clone().requires_grad_()
    h = rsilu.rswiglu(aa, bb, be); (h * g).sum().backward()
    outs[be] = (h.detach(), aa.grad, bb.grad)
da = (outs["eager"][1] - outs["naive"][1]).abs().max().item()
check("rswiglu_ab_grads_eager_vs_naive", bits_equal(outs["eager"][0], outs["naive"][0]) and da < 1e-12 and bits_equal(outs["eager"][2], outs["naive"][2]),
      fwd_bitwise=bits_equal(outs["eager"][0], outs["naive"][0]), grad_a_max_abs_diff=da, grad_b_bitwise=bits_equal(outs["eager"][2], outs["naive"][2]))
aa = a.clone().requires_grad_(); h = rsilu.rswiglu(aa, b, "eager"); (h * g).sum().backward(); ok_a = bits_equal(aa.grad, outs["eager"][1])
bb = b.clone().requires_grad_(); h = rsilu.rswiglu(a, bb, "eager"); (h * g).sum().backward(); ok_b = bits_equal(bb.grad, outs["eager"][2])
check("rswiglu_ab_partial_requires_grad", ok_a and ok_b, only_a=ok_a, only_b=ok_b)
u = torch.cat([a, b], -1).requires_grad_()
h = rsilu.rswiglu(u, "eager"); (h * g).sum().backward()
check("rswiglu_u_eq_rswiglu_ab", bits_equal(h, outs["eager"][0]) and bits_equal(u.grad[:, :33], outs["eager"][1]) and bits_equal(u.grad[:, 33:], outs["eager"][2]))

# 6. modules
m1, m2 = rsilu.RSiLU("eager"), rsilu.RSiLU("naive")
x = torch.randn(3, 5, 7)
check("module_RSiLU", bits_equal(m1(x), m2(x)), repr=repr(m1))
torch.manual_seed(1); f1 = rsilu.RSwiGLUFFN(16, 24, backend="eager")
torch.manual_seed(1); f2 = rsilu.RSwiGLUFFN(16, 24, backend="naive")
x = torch.randn(8, 5, 16)
y1, y2 = f1(x), f2(x)
y1.square().sum().backward(); y2.square().sum().backward()
gd = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(f1.parameters(), f2.parameters()))
check("module_RSwiGLUFFN", y1.shape == (8, 5, 16) and bits_equal(y1, y2) and gd < 1e-5, shape=list(y1.shape), param_grad_max_abs_diff=gd,
      n_params=sum(p.numel() for p in f1.parameters()), ff1=list(f1.ff1.weight.shape), ff2=list(f1.ff2.weight.shape))
g1 = rsilu.RSwiGLU("eager")
check("module_RSwiGLU", g1(torch.randn(2, 10)).shape == (2, 5))

# 7. non-contiguous inputs
xc = torch.randn(40, 30, dtype=torch.float64)
xt = xc.t()
ok = all(bits_equal(rsilu.rsilu(xt, be), rsilu.rsilu(xt.contiguous(), be)) for be in ("eager", "naive"))
uc = torch.randn(12, 20, dtype=torch.float64); ut = torch.randn(20, 12, dtype=torch.float64).t()  # non-contiguous u
ok2 = bits_equal(rsilu.rswiglu(ut, "eager"), rsilu.rswiglu(ut.contiguous(), "eager"))
xs = xc[:, ::3].clone().requires_grad_(False)
xs = xc[:, ::3]
xg = xs.detach().clone().requires_grad_()
ok3 = bits_equal(rsilu.rsilu(xc[:, ::3], "eager"), rsilu.rsilu(xc[:, ::3].contiguous(), "eager"))
check("non_contiguous", ok and ok2 and ok3, transposed=ok, u_transposed=ok2, strided=ok3)

# 8. empty tensors
ok = True
for shp in [(0,), (3, 0, 4), (0, 6)]:
    for be in ("eager", "naive", "auto"):
        e = torch.empty(shp, requires_grad=True)
        y = rsilu.rsilu(e, be); y.sum().backward()
        ok &= y.shape == e.shape and e.grad.shape == e.shape
        if shp[-1] % 2 == 0:
            e2 = torch.empty(shp, requires_grad=True); h = rsilu.rswiglu(e2, be); h.sum().backward()
            ok &= h.shape == shp[:-1] + (shp[-1] // 2,)
check("empty_tensors", ok)

# 9. NaN / Inf
x = torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0, 0.0], dtype=torch.float64)
res = {}
for be in ("eager", "naive"):
    xx = x.clone().requires_grad_(); y = rsilu.rsilu(xx, be); y.sum().backward()
    res[be] = {"y": [repr(v) for v in y.tolist()], "grad": [repr(v) for v in xx.grad.tolist()]}
ok = all(np.isnan(float(res[be]["y"][0])) and res[be]["y"][1] == "inf" and abs(float(res[be]["y"][2]) + 7.064e-13) < 1e-15 and res[be]["y"][3] == "-0.0"
         and res[be]["y"][4] == "0.0" and res[be]["grad"][3:] == ["0.5", "0.5"] for be in res) and np.isnan(float(res["eager"]["grad"][0]))
check("nan_inf", ok, inputs=["nan", "inf", "-inf", "-0.0", "0.0"], eager=res["eager"], naive=res["naive"],
      note="values: nan -> nan, inf -> inf, -inf -> R(1e6) = -7.06e-13, -0 -> -0 (both backends). eager grad: nan at nan; "
           "naive grad at nan is autograd's 1 (where/clamp masks), not nan; both give 1/2 at +-0")

# 10. half precision on CPU (computed in float32 inside eager / naive)
x = torch.cat([torch.randn(5000) * 4, torch.tensor([30.0, -30.0, 100.0, -100.0, 60000.0, -60000.0])])
out = {}
for dt in (torch.float16, torch.bfloat16):
    for be in ("eager", "naive"):
        xh = x.to(dt).requires_grad_(); y = rsilu.rsilu(xh, be); y.float().sum().backward()
        ref = torch.from_numpy(rsilu.rsilu_ref(xh.detach().double().numpy())).to(dt).float()
        refd = torch.from_numpy(rsilu.rsilu_ref_deriv(xh.detach().double().numpy())).to(dt).float()
        out[f"{dt}_{be}"] = {"finite": bool(torch.isfinite(y).all()), "y_eq_rounded_ref": bool((y.float() == ref).all()),
                             "grad_max_abs_diff_vs_rounded_ref": (xh.grad.float() - refd).abs().max().item(), "dtype_ok": y.dtype == dt}
ok = all(v["finite"] and v["dtype_ok"] and v["grad_max_abs_diff_vs_rounded_ref"] < 1e-2 for v in out.values())
check("half_dtypes_cpu", ok, **{k: v for k, v in out.items()})

# 11. errors / auto
errs = {}
for name, fn in [("odd_last_dim", lambda: rsilu.rswiglu(torch.randn(3, 5))), ("metal_on_cpu", lambda: rsilu.rsilu(torch.randn(3), "metal")),
                 ("bad_backend", lambda: rsilu.rsilu(torch.randn(3), "fast")), ("shape_mismatch", lambda: rsilu.rswiglu(torch.randn(3), torch.randn(4))),
                 ("int_eager", lambda: rsilu.rsilu(torch.arange(-3, 4), "eager")), ("int_auto", lambda: rsilu.rsilu(torch.arange(-3, 4))),
                 ("int_naive", lambda: rsilu.rsilu(torch.arange(-3, 4), "naive")), ("bool_rswiglu", lambda: rsilu.rswiglu(torch.ones(2, 4, dtype=torch.bool))),
                 ("int_rswiglu_ab_b", lambda: rsilu.rswiglu(torch.randn(3), torch.arange(3))),
                 ("backend_twice", lambda: rsilu.rswiglu(torch.randn(4), "eager", backend="naive"))]:
    try:
        fn(); errs[name] = "no error"
    except (ValueError, TypeError) as e:
        errs[name] = f"{type(e).__name__}: {e}"
check("errors", all(v != "no error" for v in errs.values()), **errs)

# 11b. calling forms of rswiglu: (u), (u, "be"), (u, backend=), (a, b), (a, b, "be"), (a, b, backend=) give the same bits
u = torch.randn(4, 10, dtype=torch.float64) * 3; a, b = u[:, :5], u[:, 5:]
r = rsilu.rswiglu(u, backend="eager")
forms = {"u": rsilu.rswiglu(u), "u_pos": rsilu.rswiglu(u, "eager"), "u_naive_kw": rsilu.rswiglu(u, backend="naive"),
         "ab": rsilu.rswiglu(a, b), "ab_pos": rsilu.rswiglu(a, b, "eager"), "ab_kw": rsilu.rswiglu(a, b, backend="naive")}
check("rswiglu_call_forms", all(bits_equal(v, r) for v in forms.values()), **{k: bits_equal(v, r) for k, v in forms.items()})
check("auto_cpu_is_eager", rsilu._pick("auto", torch.randn(2)) == "eager")

# 12. torch.func: grad, vmap, jacrev (eager uses setup_context + generate_vmap_rule)
import torch.func as tf
xs = torch.randn(6, dtype=torch.float64) * 3
refd = torch.from_numpy(rsilu.rsilu_ref_deriv(xs.numpy()))
fres = {}
for be in ("eager", "naive", "auto"):
    try:
        g = tf.vmap(tf.grad(lambda t: rsilu.rsilu(t, be)))(xs)
        j = tf.jacrev(lambda t: rsilu.rsilu(t, be))(xs)
        v = tf.vmap(lambda t: rsilu.rsilu(t, be))(xs.view(3, 2))
        A, B = torch.randn(4, 5, dtype=torch.float64), torch.randn(4, 5, dtype=torch.float64)
        ga = tf.vmap(tf.grad(lambda p, q: rsilu.rswiglu(p, q, be).sum()))(A, B)
        ga_ref = torch.from_numpy(rsilu.rsilu_ref_deriv(A.numpy())) * B
        ju = tf.jacrev(lambda u: rsilu.rswiglu(u, be))(torch.randn(6, dtype=torch.float64))
        fres[be] = {"grad_vs_ref": (g - refd).abs().max().item(), "jac_offdiag": (j - torch.diag(j.diagonal())).abs().max().item(),
                    "vmap_eq": bits_equal(v.reshape(-1), rsilu.rsilu(xs, be)), "rswiglu_ab_grad_vs_ref": (ga - ga_ref).abs().max().item(),
                    "rswiglu_jac_shape": list(ju.shape)}
        fres[be]["ok"] = fres[be]["grad_vs_ref"] < 1e-15 and fres[be]["jac_offdiag"] == 0 and fres[be]["vmap_eq"] and fres[be]["rswiglu_ab_grad_vs_ref"] < 1e-14 and ju.shape == (3, 6)
    except Exception as e:  # noqa: BLE001
        fres[be] = {"ok": False, "error": f"{type(e).__name__}: {PT.scrub(str(e))[:200]}"}
check("torch_func", all(v["ok"] for v in fres.values()), **fres)

R["passed"] = all(v["passed"] for v in R.values() if isinstance(v, dict))
R["torch"] = torch.__version__
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "torch_cpu.json"), R, default=str)
print("ALL PASSED" if R["passed"] else "SOME FAILED")
sys.exit(0 if R["passed"] else 1)
