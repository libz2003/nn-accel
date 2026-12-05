"""RTanh in PyTorch (python/rtanh.py rtanh_torch, float64, CPU, eager): autograd and edge cases. (The forward is compared bit for bit with
C / JS / numpy on all parity inputs by compare_parity.py.) Checks:
  - forward = rtanh_ref bit for bit on shapes 0-d, 2-d, non-contiguous, empty, and on 1M random doubles plus the specials;
  - the backward is grad * (1 - t*t) with t the forward result (brief E1), bit for bit against numpy on 1M random doubles with a random
    upstream gradient (compare_parity.py checks it on every parity input too); never negative for grad > 0;
  - torch.autograd.gradcheck and gradgradcheck (float64, finite differences) at 2,000 points in |x| <= 17 (away from the threshold c
    and from the clamp, which cannot act for |x| <= 17.0808 by proof item 4; the smallest |x| with output +-1 among the parity
    inputs is 17.734, tests/out/parity.json);
  - the gradient vs sech(x)^2 = 1 / cosh(x)^2 (float64) on 400,001 points in [-19.0625, 19.0625]: max absolute difference (pass bound
    1e-13) and max relative difference for |x| <= 4 (measured; 1 - t*t has an absolute error of up to about 1.5e-15 (measured,
    tests/out/torch.json) from t's error, which is large relative to sech^2 further out);
  - the gradient is exactly 0 for |x| > c, at +-inf and wherever the clamp acts (x P/Q > 1 before it); never NaN for non-NaN x;
  - torch.func.grad agrees with autograd; a NaN input gives a NaN value and a NaN gradient (as torch.tanh);
  - TypeError for float32 / float16 / bfloat16 / integer tensors and non-tensors (float32 training uses torch.tanh).
Writes tests/out/torch.json."""
import math, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import rtanh  # noqa: E402

torch.set_num_threads(int(os.environ.get("RTANH_TORCH_THREADS", "2")))
rng = np.random.default_rng(seed=4_2026_1126)
res = {}


def same_bits(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = np.isnan(a), np.isnan(b)
    return bool(a.shape == b.shape and np.array_equal(na, nb) and np.array_equal(a.view(np.uint64)[~na], b.view(np.uint64)[~nb]))


# forward on shapes and random inputs
x = np.concatenate([rng.uniform(-40, 40, 600_000), rng.normal(0, 3, 300_000), rng.uniform(-2, 2, 100_000),
                    [0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, -5e-324, 19.0625, -19.0625, 1e300]])
tx = torch.from_numpy(x)
with torch.no_grad():
    res["forward_1M_eq_ref"] = same_bits(rtanh.rtanh_torch(tx).numpy(), rtanh.rtanh_ref(x))
    m = tx[:600].reshape(20, 30)
    res["forward_2d_eq_ref"] = same_bits(rtanh.rtanh_torch(m).numpy(), rtanh.rtanh_ref(m.numpy()))
    nc = m.t()
    res["forward_noncontiguous_eq_ref"] = (not nc.is_contiguous()) and same_bits(rtanh.rtanh_torch(nc).numpy(), rtanh.rtanh_ref(nc.numpy()))
    z = torch.tensor(-0.0, dtype=torch.float64)
    res["forward_0d_minus0"] = math.copysign(1.0, float(rtanh.rtanh_torch(z))) == -1.0 and rtanh.rtanh_torch(z).shape == ()
    res["forward_empty"] = rtanh.rtanh_torch(torch.empty(0, 3, dtype=torch.float64)).shape == (0, 3)

# the backward formula, bit for bit: g * (1 - t*t)
xr = torch.from_numpy(x).clone().requires_grad_()
gr = rng.uniform(-3.0, 3.0, x.size)
yr = rtanh.rtanh_torch(xr)
yr.backward(torch.from_numpy(gr))
tr = yr.detach().numpy()
with np.errstate(all="ignore"):
    res["backward_eq_g*(1-t*t)_1M_bitwise"] = same_bits(xr.grad.numpy(), gr * (1.0 - tr * tr))
res["backward_never_negative_for_g>0"] = not bool(((xr.grad.numpy() < 0) & (gr > 0)).any())

# gradcheck / gradgradcheck
pts = torch.from_numpy(rng.uniform(-17.0, 17.0, 2000)).requires_grad_()
res["gradcheck"] = bool(torch.autograd.gradcheck(rtanh.rtanh_torch, (pts,), eps=1e-6, atol=1e-7, rtol=1e-5, fast_mode=False))
res["gradgradcheck"] = bool(torch.autograd.gradgradcheck(rtanh.rtanh_torch, (pts[:400].detach().clone().requires_grad_(),),
                                                         eps=1e-6, atol=1e-6, rtol=1e-4))

# gradient vs 1 - tanh^2
g = torch.linspace(-19.0625, 19.0625, 400_001, dtype=torch.float64).requires_grad_()
rtanh.rtanh_torch(g).sum().backward()
ref = 1.0 / torch.cosh(g.detach()) ** 2
dg = (g.grad - ref).abs()
res["grad_vs_sech2_max_abs"] = float(dg.max())
res["grad_vs_sech2_max_abs_at_x"] = float(g.detach()[int(dg.argmax())])
with np.errstate(all="ignore"):
    rel = (dg / ref).numpy()
inside = (g.detach().abs() <= 4.0).numpy()
res["grad_vs_sech2_max_rel_|x|<=4"] = float(np.nanmax(rel[inside]))
res["grad_vs_sech2_ok (abs <= 1e-13)"] = res["grad_vs_sech2_max_abs"] <= 1e-13

# exact zeros of the gradient where the result is +-1 by the threshold or the clamp
xs = torch.tensor([19.0625, -19.0625, 19.062500000000004, -19.5, 25.0, -1e300, np.inf, -np.inf], dtype=torch.float64, requires_grad=True)
rtanh.rtanh_torch(xs).sum().backward()
res["grad_zero_beyond_c_and_inf"] = bool((xs.grad == 0).all())
xx = torch.from_numpy(rng.uniform(17.0, 19.0625, 400_000))
xxs = torch.cat([xx, -xx])
xg = xxs.clone().requires_grad_()
y = rtanh.rtanh_torch(xg)
y.sum().backward()
# clamp active: the unclamped value exceeds 1 in magnitude (computed with the same ops as the library, no clamp)
with np.errstate(all="ignore"):
    xn = xxs.numpy()
    s = xn * xn
    Pn = rtanh.P[9] * s; Pn = Pn + rtanh.P[8]
    for k in range(7, -1, -1):
        Pn = Pn * s; Pn = Pn + rtanh.P[k]
    Qn = rtanh.Q[10] * s; Qn = Qn + rtanh.Q[9]
    for k in range(8, -1, -1):
        Qn = Qn * s; Qn = Qn + rtanh.Q[k]
    rawn = (xn * Pn) / Qn
act = np.abs(rawn) > 1.0
res["clamp_active_points_of_800k_in_17<=|x|<=c"] = int(act.sum())
res["grad_zero_where_clamp_acts"] = bool((xg.grad.numpy()[act] == 0).all()) and int(act.sum()) > 0
res["grad_nonzero_where_clamp_inactive_and_|x|<=17.5"] = bool((xg.grad.numpy()[(~act) & (np.abs(xn) <= 17.5)] > 0).all())
fin = torch.from_numpy(np.concatenate([rng.uniform(-1e3, 1e3, 100_000), [0.0, -0.0, 5e-324, np.inf, -np.inf, 1e308]])).requires_grad_()
rtanh.rtanh_torch(fin).sum().backward()
res["grad_never_nan_for_non_nan_x"] = not bool(torch.isnan(fin.grad).any())
# torch.func.grad, NaN
try:
    from torch.func import grad as fgrad
    xv = torch.tensor(0.731, dtype=torch.float64)
    xa = xv.clone().requires_grad_()
    rtanh.rtanh_torch(xa).backward()
    res["torch_func_grad_eq_autograd"] = float(fgrad(rtanh.rtanh_torch)(xv)) == float(xa.grad)
except ImportError:
    res["torch_func_grad_eq_autograd"] = "not available"
xnan = torch.tensor([float("nan")], dtype=torch.float64, requires_grad=True)
yn = rtanh.rtanh_torch(xnan)
yn.sum().backward()
res["nan_value"] = bool(torch.isnan(yn).all())
res["nan_input_grad_is_nan"] = bool(torch.isnan(xnan.grad).all())
# dtype refusals
ref_ok = {}
for nm, t in (("float32", torch.zeros(3)), ("float16", torch.zeros(3, dtype=torch.float16)), ("bfloat16", torch.zeros(3, dtype=torch.bfloat16)),
              ("int64", torch.zeros(3, dtype=torch.int64)), ("numpy array", np.zeros(3)), ("python float", 1.0)):
    try:
        rtanh.rtanh_torch(t)
        ref_ok[nm] = False
    except TypeError:
        ref_ok[nm] = True
res["typeerror_for_non_float64"] = ref_ok
bools = {k: v for k, v in res.items() if isinstance(v, bool)}
res["passed"] = all(bools.values()) and all(ref_ok.values()) and res["torch_func_grad_eq_autograd"] in (True, "not available")
res["torch"] = torch.__version__
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
PT.write_json(os.path.join(HERE, "out", "torch.json"), res)
print("torch:", "passed" if res["passed"] else {k: v for k, v in bools.items() if not v}, {k: res[k] for k in ("grad_vs_sech2_max_abs", "grad_vs_sech2_max_rel_|x|<=4")})
sys.exit(0 if res["passed"] else 1)
