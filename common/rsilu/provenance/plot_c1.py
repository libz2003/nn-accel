"""C¹ 拟合的图（2026-11-03，用户：“对，最后画一下图片和导数图片”）：函数、导数、两种误差。系数来自 c1fit.json。"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

H = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(H, 'c1fit.json')))
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Hiragino Sans GB', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
FITS = [('value_minimax', '只拟合值的 minimax 2/5', '#999999', '--'),
        ('sum', 'C¹ 最优 2/5（‖e‖+‖e′‖）', '#d1495b', '-'),
        ('max', 'C¹ 最优 2/5（max(‖e‖,‖e′‖)）', '#2a9d8f', ':')]


def coefs(k):
    return np.array(J[k]['n'], dtype=float), np.array(J[k]['d'], dtype=float)


def RdR(t, n, d):
    N, D = np.polyval(n[::-1], t), np.polyval(d[::-1], t)
    dN = np.polyval((n[1:] * np.arange(1, len(n)))[::-1], t)
    dD = np.polyval((d[1:] * np.arange(1, len(d)))[::-1], t)
    return -t * N / D, -N / D - t * (dN * D - N * dD) / D ** 2


def s_and_ds(x, n, d):
    t = np.abs(x)
    R, dR = RdR(t, n, d)
    s = np.maximum(x, 0) + R
    ds = np.where(x > 0, 1 + dR, -dR)
    return s, ds


def silu(x):
    sg = 1 / (1 + np.exp(-x))
    return x * sg, sg * (1 + x * (1 - sg))


fig, ax = plt.subplots(2, 2, figsize=(13, 10))
(a1, a2), (a3, a4) = ax
x = np.linspace(-8, 8, 8001)
f, df = silu(x)
n, d = coefs('sum')
s, ds = s_and_ds(x, n, d)
# (a) 函数
a1.plot(x, f, color='#1f5fa8', lw=3.2, alpha=0.5, label='SiLU')
a1.plot(x, s, color='#d1495b', lw=1.3, label='C¹ 最优 2/5（‖e‖+‖e′‖）')
a1.set_xlim(-8, 8); a1.set_ylim(-1, 8.2); a1.axhline(0, color='k', lw=0.5); a1.axvline(0, color='k', lw=0.5)
a1.set_title('函数：SiLU 和 C¹ 最优有理 2/5', fontsize=12.5); a1.legend(loc='lower right', fontsize=10)
i1 = inset_axes(a1, width='48%', height='48%', loc='upper left', borderpad=2.2, bbox_to_anchor=(0.05, 0, 1, 1), bbox_transform=a1.transAxes)
xi = np.linspace(-6, 0.5, 2001)
i1.plot(xi, silu(xi)[0], color='#1f5fa8', lw=3.2, alpha=0.5); i1.plot(xi, s_and_ds(xi, n, d)[0], color='#d1495b', lw=1.2)
i1.set_xlim(-6, 0.5); i1.set_ylim(-0.32, 0.12); i1.axhline(0, color='k', lw=0.4); i1.tick_params(labelsize=8)
i1.set_title('放大：x < 0 的鼓包', fontsize=9.5)
# (b) 导数
a2.plot(x, df, color='#1f5fa8', lw=3.2, alpha=0.5, label="SiLU′")
a2.plot(x, ds, color='#d1495b', lw=1.3, label="C¹ 最优 2/5 的导数")
a2.axhline(0, color='k', lw=0.5); a2.axhline(1, color='k', lw=0.4, ls=':'); a2.axvline(0, color='k', lw=0.5)
a2.set_xlim(-8, 8); a2.set_ylim(-0.25, 1.25)
a2.set_title('导数：SiLU′ 和有理 2/5 的导数（0 点两边都是 1/2，C¹ 连续）', fontsize=12.5); a2.legend(loc='upper left', fontsize=10)
a2.annotate('最低 −0.0998（x = −2.40）', xy=(-2.40, -0.0998), xytext=(-7.6, -0.2), fontsize=9, arrowprops=dict(arrowstyle='->', lw=0.7))
a2.annotate('最高 1.0998（x = 2.40）', xy=(2.40, 1.0998), xytext=(3.4, 1.17), fontsize=9, arrowprops=dict(arrowstyle='->', lw=0.7))
# (c)(d) 误差（对 |x|，对数刻度）
t = np.logspace(-2, 2, 20001)
q = np.exp(-t); sp, sm = 1 / (1 + q), q / (1 + q)
g, dg = -t * sm, -sm + t * sp * sm
for k, lab, col, ls in FITS:
    n_, d_ = coefs(k)
    R, dR = RdR(t, n_, d_)
    a3.semilogx(t, (R - g) * 1e4, color=col, ls=ls, lw=1.5, label=f'{lab}：最大 {J[k]["val"]:.2e}')
    a4.semilogx(t, (dR - dg) * 1e4, color=col, ls=ls, lw=1.5, label=f'{lab}：最大 {J[k]["der"]:.2e}')
for a_, ttl in ((a3, '值的误差：有理 − SiLU'), (a4, '导数的误差：有理′ − SiLU′')):
    a_.axhline(0, color='k', lw=0.5); a_.set_xlim(1e-2, 1e2)
    a_.set_xlabel('|x|（对数刻度；值的误差对 x 是偶函数，导数的误差在 x 和 −x 处只差正负号）')
    a_.set_ylabel(r'误差（$\times 10^{-4}$）'); a_.set_title(ttl, fontsize=12.5); a_.legend(loc='lower left', fontsize=9)
a3.set_ylim(-3.2, 3.2); a4.set_ylim(-9, 9)
fig.tight_layout()
out = os.path.join(H, 'c1fit-plots.png')
fig.savefig(out, dpi=140)
print('wrote', out)
