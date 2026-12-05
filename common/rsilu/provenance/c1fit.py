"""有理 2/5 的 C¹ 最优拟合（2026-11-03，用户：“如果训练推理用同一个rational SiLU，我们应该让导数也尽量一致。也就是说，应该找一个rational
f in C^1(-infty, 0] such that f(0) = 0, f'(0) = -1/2 that minimizes C^1 distance with SiLU. 你这样拟合一下”）。

形式同 minimax25：silu(x) ≈ max(x, 0) + R(|x|)，R(t) = −t·N(t)/D(t)，N = 1 + n1 t + n2 t²，D = 2 + d1 t + … + d5 t⁵（t = |x|）。
R(0) = 0、R′(0) = −1/2 是写死的（t 方向；x 方向就是 f′(0) = +1/2），所以拼起来在 0 点 C¹，导数等于 SiLU′(0)。
e(t) = R(t) − g(t)，g(t) = SiLU(−t)；x > 0 一侧的误差（值和导数）大小和 t = x 时一样，所以整条实轴上的 C¹ 距离 = t ≥ 0 上的。
目标：
  SUM（主）：‖e‖∞ + ‖e′‖∞（标准 C¹ 范数）；MAX：max(‖e‖∞, ‖e′‖∞)。
做法：(1) torch float64，从 minimax25 出发，用 p-范数（q = 8 … 2048）光滑逼近 + LBFGS；
(2) 找活动点（|e| 或 |e′| 的局部最大值达到最大的那些），在活动集上用牛顿法解 “值 = ±水平、对 t 的导数 = 0”，把水平做成精确相等；
(3) Kolmogorov / KKT 检验：解 Σ λ_i σ_i ∇_p e_{k_i}(t_i) = 0（每个通道 Σλ = 1），λ 全 > 0 ⇒ 一阶（局部）最优；
(4) 细网格 + mpmath 50 位复核、D 在 [0, ∞) 上没有根、尾部。只用 CPU。输出 c1fit.json。"""
import json
import os
import sys
import numpy as np
import torch
import mpmath as mp

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
H = os.path.dirname(os.path.abspath(__file__))
M0 = json.load(open(os.path.join(H, '..', 'minimax', 'minimax25.json')))
P0 = np.array(M0['n'][1:] + M0['d'][1:])
M, K = 2, 5
T = torch.cat([torch.linspace(0, 20, 200001), torch.linspace(20, 100, 16001)[1:]])


def parts(t, p):
    n, d = p[:M], p[M:]
    N = 1 + sum(n[i] * t ** (i + 1) for i in range(M))
    dN = sum((i + 1) * n[i] * t ** i for i in range(M))
    D = 2 + sum(d[j] * t ** (j + 1) for j in range(K))
    dD = sum((j + 1) * d[j] * t ** j for j in range(K))
    return N, dN, D, dD


def errs(t, p):
    N, dN, D, dD = parts(t, p)
    R = -t * N / D
    dR = -N / D - t * (dN * D - N * dD) / D ** 2
    q = torch.exp(-t)
    sp, sm = 1 / (1 + q), q / (1 + q)       # σ(t), σ(−t)
    g = -t * sm
    dg = -sm + t * sp * sm
    return R - g, dR - dg


def qnorm(v, q):
    a = v.abs()
    m = a.max().detach()
    return m * ((a / m) ** q).mean() ** (1.0 / q)


def smooth_fit(p0, mode):
    p = torch.tensor(p0, requires_grad=True)
    for q in [8, 16, 32, 64, 128, 256, 512, 1024, 2048]:
        opt = torch.optim.LBFGS([p], lr=1, max_iter=400, tolerance_grad=1e-14, tolerance_change=1e-16, history_size=50,
                                line_search_fn='strong_wolfe')
        def closure():
            opt.zero_grad()
            e0, e1 = errs(T, p)
            L = qnorm(e0, q) + qnorm(e1, q) if mode == 'sum' else qnorm(torch.cat([e0, e1]), q)
            L.backward()
            return L
        opt.step(closure)
    return p.detach().numpy()


def local_max(v):
    a = np.abs(v)
    i = np.where((a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:]))[0] + 1
    return i


def refine(tt, k, p, it=60):  # 局部最大 |e_k| 的位置（黄金分割，用连续函数）
    pt = torch.tensor(p)
    f = lambda t: abs(float(errs(torch.tensor([t]), pt)[k][0]))
    a, b = max(tt - 2e-3, 0.0), tt + 2e-3
    r = (np.sqrt(5) - 1) / 2
    x1, x2 = b - r * (b - a), a + r * (b - a)
    f1, f2 = f(x1), f(x2)
    for _ in range(it):
        if f1 > f2:
            b, x2, f2 = x2, x1, f1; x1 = b - r * (b - a); f1 = f(x1)
        else:
            a, x1, f1 = x1, x2, f2; x2 = a + r * (b - a); f2 = f(x2)
    return (a + b) / 2


def active_set(p, mode, nact):
    pt = torch.tensor(p)
    e0, e1 = [x.numpy() for x in errs(T, pt)]
    Tn = T.numpy()
    cand = []
    for k, v in ((0, e0), (1, e1)):
        for i in local_max(v):
            t = refine(Tn[i], k, p)
            val = float(errs(torch.tensor([t]), pt)[k][0])
            cand.append((k, t, val))
    lev = {k: max(abs(c[2]) for c in cand if c[0] == k) for k in (0, 1)}
    if mode == 'sum':
        sc = sorted(cand, key=lambda c: -abs(c[2]) / lev[c[0]])
    else:
        L = max(lev.values())
        sc = sorted(cand, key=lambda c: -abs(c[2]) / L)
    return sorted(sc[:nact], key=lambda c: (c[0], c[1])), sc


def grad_p(t, k, p):
    pt = torch.tensor(p, requires_grad=True)
    v = errs(torch.tensor([t]), pt)[k][0]
    (g,) = torch.autograd.grad(v, pt)
    return g.numpy()


def dt_e(t, k, p, h=1e-6):
    pt = torch.tensor(p)
    f = lambda x: float(errs(torch.tensor([x]), pt)[k][0])
    return (f(t + h) - f(t - h)) / (2 * h)


def newton(p, act, mode, iters=60):
    """活动集上解：e_k(t_i) = σ_i·L_k，∂_t e_k(t_i) = 0。未知数 p(7)、水平（sum：s0,s1；max：E）、t_i。"""
    m = len(act)
    sig = np.array([np.sign(a[2]) for a in act])
    ks = [a[0] for a in act]
    ts = np.array([a[1] for a in act])
    if mode == 'sum':
        levs = [max(abs(a[2]) for a in act if a[0] == 0), max(abs(a[2]) for a in act if a[0] == 1)]
    else:
        levs = [max(abs(a[2]) for a in act)]
    x = np.r_[p, levs, ts]
    nl = len(levs)
    for it in range(iters):
        pp, L, tt = x[:7], x[7:7 + nl], x[7 + nl:]
        F = []
        for i in range(m):
            lv = L[ks[i]] if mode == 'sum' else L[0]
            F.append(float(errs(torch.tensor([tt[i]]), torch.tensor(pp))[ks[i]][0]) - sig[i] * lv)
        for i in range(m):
            F.append(dt_e(tt[i], ks[i], pp))
        F = np.array(F)
        J = np.zeros((2 * m, len(x)))
        eps = 1e-7
        for j in range(len(x)):
            xp = x.copy(); xp[j] += eps * max(1, abs(x[j]))
            pp2, L2, tt2 = xp[:7], xp[7:7 + nl], xp[7 + nl:]
            F2 = []
            for i in range(m):
                lv = L2[ks[i]] if mode == 'sum' else L2[0]
                F2.append(float(errs(torch.tensor([tt2[i]]), torch.tensor(pp2))[ks[i]][0]) - sig[i] * lv)
            for i in range(m):
                F2.append(dt_e(tt2[i], ks[i], pp2))
            J[:, j] = (np.array(F2) - F) / (eps * max(1, abs(x[j])))
        if J.shape[0] != J.shape[1]:
            raise SystemExit(f'活动点个数 {m} 不对：方程 {J.shape[0]}、未知数 {J.shape[1]}')
        dx = np.linalg.solve(J, -F)
        x = x + dx
        if np.abs(F).max() < 1e-15 and np.abs(dx).max() < 1e-12:
            break
    return x[:7], x[7:7 + nl], x[7 + nl:], np.abs(F).max()


def kkt(p, act_t, act_k, sig, mode):
    G = np.stack([sig[i] * grad_p(act_t[i], act_k[i], p) for i in range(len(act_t))], 1)  # 7 × m
    if mode == 'sum':
        rows = [np.r_[[1.0 if k == 0 else 0.0 for k in act_k]], np.r_[[1.0 if k == 1 else 0.0 for k in act_k]]]
    else:
        rows = [np.ones(len(act_t))]
    A = np.vstack([G] + rows)
    b = np.r_[np.zeros(7), np.ones(len(rows))]
    lam, *_ = np.linalg.lstsq(A, b, rcond=None)
    return lam, float(np.abs(A @ lam - b).max())


def report(p):
    pt = torch.tensor(p)
    e0, e1 = [x.numpy() for x in errs(T, pt)]
    tail = torch.logspace(2, 6, 4001)
    t0, t1 = [x.abs().max().item() for x in errs(tail, pt)]
    roots = np.roots(np.r_[p[M:][::-1], 2.0])
    real_nonneg = [float(r.real) for r in roots if abs(r.imag) < 1e-9 and r.real >= 0]
    return dict(val=float(np.abs(e0).max()), der=float(np.abs(e1).max()), tail_val=t0, tail_der=t1, D_real_nonneg_roots=real_nonneg)


out = dict(made='2026-11-03, main session; runs/swiglu-approx/c1fit/c1fit.py', start='minimax25 (value-only minimax 2/5)')
out['value_minimax'] = dict(n=[1.0] + list(P0[:M]), d=[2.0] + list(P0[M:]), **report(P0))
print('只拟合值的 minimax 2/5：', out['value_minimax'])
for mode, nact in (('sum', 9), ('max', 8)):
    ps = smooth_fit(P0, mode)
    rs = report(ps)
    print(f'[{mode}] 光滑逼近（q=2048）：值 {rs["val"]:.6e}，导数 {rs["der"]:.6e}')
    act, allc = active_set(ps, mode, nact)
    print(f'[{mode}] 候选（按相对水平排序，前 12 个）：', [(c[0], round(c[1], 4), f'{c[2]:+.4e}') for c in allc[:12]])
    pN, levs, ts, res = newton(ps, act, mode)
    rN = report(pN)
    act_k = [a[0] for a in act]
    sig = np.array([np.sign(a[2]) for a in act])
    lam, kres = kkt(pN, ts, act_k, sig, mode)
    # 细网格上的真实最大值要等于水平（活动集选对了）
    ok_level = (abs(rN['val'] - (levs[0] if mode == 'sum' else max(rN['val'], rN['der']))) < 1e-9 * rN['val'] or mode == 'max')
    print(f'[{mode}] 牛顿：残差 {res:.1e}；水平 {levs}；细网格 值 {rN["val"]:.10e}、导数 {rN["der"]:.10e}；'
          f'乘子 {np.round(lam, 4).tolist()}（残差 {kres:.1e}，全 > 0：{bool((lam > 0).all())}）')
    # mpmath 50 位复核活动点
    mp.mp.dps = 50
    P = [mp.mpf(repr(float(v))) for v in pN]
    def e_mp(t, k):
        t = mp.mpf(t)
        N = 1 + P[0] * t + P[1] * t ** 2
        dN = P[0] + 2 * P[1] * t
        D = 2 + sum(P[M + j] * t ** (j + 1) for j in range(K))
        dD = sum((j + 1) * P[M + j] * t ** j for j in range(K))
        sp, sm = 1 / (1 + mp.e ** (-t)), 1 / (1 + mp.e ** t)
        if k == 0:
            return -t * N / D + t * sm
        return -N / D - t * (dN * D - N * dD) / D ** 2 - (-sm + t * sp * sm)
    chk = [(int(k), float(t), float(e_mp(t, k))) for k, t in zip(act_k, ts)]
    out[mode] = dict(n=[1.0] + [float(v) for v in pN[:M]], d=[2.0] + [float(v) for v in pN[M:]],
                     n_repr=['1.0'] + [repr(float(v)) for v in pN[:M]], d_repr=['2.0'] + [repr(float(v)) for v in pN[M:]],
                     levels=[float(v) for v in levs], active=[dict(channel=('value' if k == 0 else 'derivative'), t=float(t), err_mpmath50=v)
                                                               for k, t, v in chk],
                     multipliers=[float(v) for v in lam], multipliers_all_positive=bool((lam > 0).all()), kkt_residual=kres,
                     newton_residual=float(res), smooth_q2048=rs, **rN)
    print(f'[{mode}] 活动点（mpmath 50 位）：', [(c[0], round(c[1], 4), f'{c[2]:+.6e}') for c in chk])
json.dump(out, open(os.path.join(H, 'c1fit.json'), 'w'), indent=1)
print('wrote', os.path.join(H, 'c1fit.json'))
