"""C¹ 拟合的 SUM 版（‖e‖∞ + ‖e′‖∞）补做：c1fit.py 里 9 个活动点的牛顿解有一个乘子是负的（−0.16），说明活动集选错了。
光滑逼近（q = 2048）显示活动点和 MAX 版一样是 8 个（值 3 个、导数 5 个）。8 个点时“等高”解是一族（多 1 个自由度），
SUM 最优在这一族里：固定比值 r = s1/s0，在 8 个点上用牛顿法解等高（p、s0、t_i 共 16 个未知数、16 个方程），
再在 r 上做黄金分割，求 min s0(r)·(1 + r)。最后验 KKT：Σλ_i σ_i ∇_p e_{k_i}(t_i) = 0，值通道 Σλ = 1、导数通道 Σλ = 1（9 个方程 8 个未知数，
相容 ⇒ 残差 ≈ 0），λ 全 > 0 ⇒ 一阶（局部）最优；并核对细网格上两个通道的最大值正好等于 s0、s1（没有别的点超过）。"""
import json
import os
import numpy as np
import torch
import importlib.util

H = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('c1', os.path.join(H, 'c1fit.py'))
src = open(os.path.join(H, 'c1fit.py')).read().split("out = dict(made=")[0]   # 只要函数定义，不重跑主流程
c1 = {'__file__': os.path.join(H, 'c1fit.py'), '__name__': 'c1fit_defs'}
exec(compile(src, 'c1fit.py', 'exec'), c1)
errs, report, grad_p, dt_e, T = c1['errs'], c1['report'], c1['grad_p'], c1['dt_e'], c1['T']
J = json.load(open(os.path.join(H, 'c1fit.json')))
pmax = np.array(J['max']['n'][1:] + J['max']['d'][1:])
act = [(0 if a['channel'] == 'value' else 1, a['t'], a['err_mpmath50']) for a in J['max']['active']]
ks = [a[0] for a in act]
sig = np.array([np.sign(a[2]) for a in act])


def F_of(x, r):
    pp, s0, tt = x[:7], x[7], x[8:]
    F = []
    for i in range(8):
        lv = s0 if ks[i] == 0 else r * s0
        F.append(float(errs(torch.tensor([tt[i]]), torch.tensor(pp))[ks[i]][0]) - sig[i] * lv)
    for i in range(8):
        F.append(dt_e(tt[i], ks[i], pp))
    return np.array(F)


def solve_r(r, x0, iters=40):
    x = x0.copy()
    for _ in range(iters):
        F = F_of(x, r)
        Jm = np.zeros((16, 16))
        for j in range(16):
            h = 1e-7 * max(1, abs(x[j]))
            xp = x.copy(); xp[j] += h
            Jm[:, j] = (F_of(xp, r) - F) / h
        dx = np.linalg.solve(Jm, -F)
        x = x + dx
        if np.abs(F).max() < 1e-15 and np.abs(dx).max() < 1e-13:
            break
    return x, float(np.abs(F_of(x, r)).max())


x0 = np.r_[pmax, J['max']['levels'][0], [a[1] for a in act]]
cache = {}
def h(r):
    if r not in cache:
        start = cache[min(cache, key=lambda q: abs(q - r))][1] if cache else x0
        x, res = solve_r(r, start)
        cache[r] = ((1 + r) * x[7], x, res)
    return cache[r][0]

a, b = 0.55, 1.05
g = (np.sqrt(5) - 1) / 2
c, d = b - g * (b - a), a + g * (b - a)
hc, hd = h(c), h(d)
for _ in range(45):
    if hc < hd:
        b, d, hd = d, c, hc; c = b - g * (b - a); hc = h(c)
    else:
        a, c, hc = c, d, hd; d = a + g * (b - a); hd = h(d)
r = (a + b) / 2
h(r)
S, x, res = cache[r]
p, s0, ts = x[:7], x[7], x[8:]
rep = report(p)
G = np.stack([sig[i] * grad_p(ts[i], ks[i], p) for i in range(8)], 1)
A = np.vstack([G, [1.0 if k == 0 else 0.0 for k in ks], [1.0 if k == 1 else 0.0 for k in ks]])
lam, *_ = np.linalg.lstsq(A, np.r_[np.zeros(7), 1.0, 1.0], rcond=None)
kres = float(np.abs(A @ lam - np.r_[np.zeros(7), 1.0, 1.0]).max())
print(f'r* = s1/s0 = {r:.6f}；s0（值）{s0:.10e}、s1（导数）{r * s0:.10e}、和 {S:.10e}；牛顿残差 {res:.1e}')
print(f'细网格：值 {rep["val"]:.10e}、导数 {rep["der"]:.10e}（应等于 s0、s1）；乘子 {np.round(lam, 4).tolist()}，KKT 残差 {kres:.1e}，全 > 0：{bool((lam > 0).all())}')
print('D 在 [0,∞) 上的实根：', rep['D_real_nonneg_roots'], '；尾部 值/导数', f'{rep["tail_val"]:.1e} / {rep["tail_der"]:.1e}')
J['sum_failed_9pt'] = J.pop('sum')
J['sum'] = dict(n=[1.0] + [float(v) for v in p[:2]], d=[2.0] + [float(v) for v in p[2:]],
                n_repr=['1.0'] + [repr(float(v)) for v in p[:2]], d_repr=['2.0'] + [repr(float(v)) for v in p[2:]],
                ratio=float(r), levels=[float(s0), float(r * s0)], sum=float(S), active_t=[float(t) for t in ts],
                active_channel=['value' if k == 0 else 'derivative' for k in ks], multipliers=[float(v) for v in lam],
                multipliers_all_positive=bool((lam > 0).all()), kkt_residual=kres, newton_residual=res, **rep)
J['sum_note'] = '9 点活动集的牛顿解乘子有负的（活动集选错），见 sum_failed_9pt；正确的 SUM 解在 8 点等高族里按 r 做黄金分割（c1fit_sum.py）。'
json.dump(J, open(os.path.join(H, 'c1fit.json'), 'w'), indent=1)
print('updated c1fit.json')
