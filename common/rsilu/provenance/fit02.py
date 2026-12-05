# 2026-11-04：用户：“如果我们用的rational function是 x / (2 + a x^2), 我想让你拟合最佳的a”
# 约定同 RSiLU：s(x) = max(x,0) + R(|x|)，R(t) = −t / (2 + a t²)（N = 1，D = 2 + a t²）。e = s − SiLU（偶函数，只看 t = |x| ≥ 0；两侧 |e|、|e′| 相同）。
# 判据：C¹ 和范数 ‖e‖∞ + ‖e′‖∞（RSiLU、c1fit13 用的），另给只看值 ‖e‖∞ 的最优。对照：多一个一次项 D = 2 + b t + a t²。
import json, numpy as np

def grid(n0, n1):
    return np.concatenate([np.linspace(0, 40, n0), np.linspace(40, 4000, n1)[1:]])
TC, TF = grid(8001, 2001), grid(800001, 40001)

def parts(T):
    sig = 0.5 * (1 + np.tanh(-T / 2))      # σ(−t)
    return -T * sig, sig - T * sig * (1 - sig)   # SiLU(−t)，SiLU′(−t)
PC, PF = parts(TC), parts(TF)

def err(a, b=0.0, fine=False):
    T, (G, DG) = (TF, PF) if fine else (TC, PC)
    D = 2 + b * T + a * T * T
    R = -T / D
    dR = -(D - T * (b + 2 * a * T)) / D**2
    e = R - G                 # 值误差
    de = -dR - DG             # x = −t 处导数误差（x = +t 处是相反数）
    return float(np.max(np.abs(e))), float(np.max(np.abs(de))), e, de, T

def golden(f, lo, hi, it=80):
    g = (np.sqrt(5) - 1) / 2; c, d = hi - g * (hi - lo), lo + g * (hi - lo); fc, fd = f(c), f(d)
    for _ in range(it):
        if fc < fd: hi, d, fd = d, c, fc; c = hi - g * (hi - lo); fc = f(c)
        else: lo, c, fc = c, d, fd; d = lo + g * (hi - lo); fd = f(d)
    return (lo + hi) / 2

def nm(f, x0, it=400, step=0.1):
    x0 = np.array(x0, float); n = len(x0)
    P = [x0] + [x0 + np.eye(n)[i] * step * max(abs(x0[i]), 0.2) for i in range(n)]; V = [f(p) for p in P]
    for _ in range(it):
        o = np.argsort(V); P = [P[i] for i in o]; V = [V[i] for i in o]
        c = np.mean(P[:-1], 0); xr = c + (c - P[-1]); fr = f(xr)
        if fr < V[0]:
            xe = c + 2 * (c - P[-1]); fe = f(xe); P[-1], V[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < V[-2]: P[-1], V[-1] = xr, fr
        else:
            xc = c + 0.5 * (P[-1] - c); fc = f(xc)
            if fc < V[-1]: P[-1], V[-1] = xc, fc
            else: P = [P[0]] + [P[0] + 0.5 * (p - P[0]) for p in P[1:]]; V = [V[0]] + [f(p) for p in P[1:]]
    i = int(np.argmin(V)); return P[i], V[i]

out = {}
A = np.linspace(0.005, 20.0, 8000)
c1 = np.array([sum(err(a)[:2]) for a in A]); c0 = np.array([err(a)[0] for a in A])
i1, i0 = c1.argmin(), c0.argmin()
a_c1 = golden(lambda a: sum(err(a, fine=True)[:2]), A[max(0, i1 - 3)], A[min(len(A) - 1, i1 + 3)])
a_c0 = golden(lambda a: err(a, fine=True)[0], A[max(0, i0 - 3)], A[min(len(A) - 1, i0 + 3)])
for name, a in [('x/(2+a x²)：C¹ 和范数最优', a_c1), ('x/(2+a x²)：只看值最优', a_c0)]:
    e0, e1, e, de, T = err(a, fine=True)
    out[name] = dict(a=a, b=0.0, e=e0, de=e1, c1=e0 + e1, e_at=float(T[np.abs(e).argmax()]), de_at=float(T[np.abs(de).argmax()]))
best = None
for x0 in ([a_c1, 0.5], [0.3, 1.0], [0.2, 0.8], [0.5, 1.2]):
    ok = lambda z: z[0] > 0 and z[1] > -2 * np.sqrt(2 * z[0])
    p, v = nm(lambda z: sum(err(z[0], z[1])[:2]) if ok(z) else 9.0, x0)
    p, v = nm(lambda z: sum(err(z[0], z[1], fine=True)[:2]) if ok(z) else 9.0, p, it=120, step=0.01)
    if best is None or v < best[1]: best = (p, v)
a2, b2 = map(float, best[0]); e0, e1, e, de, T = err(a2, b2, fine=True)
out['x/(2+b x+a x²)：C¹ 和范数最优'] = dict(a=a2, b=b2, e=e0, de=e1, c1=e0 + e1, e_at=float(T[np.abs(e).argmax()]), de_at=float(T[np.abs(de).argmax()]))

def s_of_x(x, a, b=0.0):
    t = np.abs(x); return np.maximum(x, 0) - t / (2 + b * t + a * t * t)
X = np.linspace(-10, 0, 1000001)
for k in out:
    a, b = out[k]['a'], out[k]['b']
    y = s_of_x(X, a, b); i = y.argmin(); h = 1e-3
    out[k].update(dip=float(y[i]), dip_at=float(X[i]),
                  f_m3=float(s_of_x(np.array([-3.0]), a, b)[0]), f_m6=float(s_of_x(np.array([-6.0]), a, b)[0]), f_m20=float(s_of_x(np.array([-20.0]), a, b)[0]),
                  curv0=float((s_of_x(np.array([h]), a, b)[0] + s_of_x(np.array([-h]), a, b)[0]) / h**2))
sig = lambda x: 1 / (1 + np.exp(-x))
out['参照 SiLU'] = dict(dip=-0.2784645, dip_at=-1.2784645, f_m3=float(-3 * sig(-3)), f_m6=float(-6 * sig(-6)), f_m20=float(-20 * sig(-20)), curv0=0.5)
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open('fit02.json', 'w'), ensure_ascii=False, indent=1)
