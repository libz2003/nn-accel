"""T15 reference validation (DESIGN-metal.md §7), CPU only, no GPU: nnx_tfm/metal/reference.py against model.py's PyTorch path.

  a  model level, float64: reference model_forward vs model.double() forward (Out.cand, Out.ctx) on the §8.2 structures (small B),
     L = 1, 2, 3 for P; kv_only (B group), K = 0 with and without pooling, x_cand=None, no-candidate models.
  b  every intermediate of every layer (xt1, qkv, o, xmid, xt2, u, hid, y; ctx and candidate rows; kv_only: K, V columns of the
     context rows, Q columns must be exactly 0 in the reference) vs forward hooks on model.double()'s modules.
  c  mu, rs (vs mean / biased var of the layer input) and lse (vs a naive per-row loop over the visible keys built from the
     model's own qkv) -- independent of both.
  d  autograd: gradients of every block parameter through the reference vs through model.double() (float64).
  e  emulate_f32: reference round_f32 + f32 gate vs model.double() with emulate_f32 = True.
  f  the float32 impls ("blocked" = baseline 3, "torch" CPU = baseline 2) vs R per tensor (reported: the size of e^b).
  g  mutation pre-check: each MUTATIONS entry applied to the float32 blocked reference must fail the §7 rule (baselines: the
     unmutated blocked and torch CPU float32) on its input group -- shows the rule and the input groups can catch it. Tensors
     with < 256 elements are judged over 8 runs (deviation 46 b; consulted only when no larger tensor already failed).
Gates: a, b, d <= 1e-12 relative (float64 rounding); c <= 1e-12; e <= 1e-6 * (1 + |y|) (as t3's emu gate); g every mutation caught.
Usage: python -B tests/t15_reference.py  -> ../common/tests/out/t15_reference.json"""

import copy
import json
import math
import sys
import time

import torch

import t15_common as TC

sys.path.insert(0, TC.os.path.join(TC.HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, TC.os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402

torch.set_num_threads(4)
R = TC.load_reference()
F64_GATE = 1e-12
EMU_GATE = 1e-6


def relmax(a, b):
    a, b = a.detach().double(), b.detach().double()
    if a.shape != b.shape:
        return float("inf")
    if a.numel() == 0:
        return 0.0
    return float((a - b).abs().max()) / max(1.0, float(b.abs().max()))


class Hooks:
    def __init__(self, model):
        self.calls = {}
        self.h = []
        for l, blk in enumerate(model.blocks):
            for nm in ("ln1", "qkv", "proj", "ln2", "ff1", "ff2"):
                mod = getattr(blk, nm)
                self.h.append(mod.register_forward_hook(self._mk(l, nm)))

    def _mk(self, l, nm):
        def f(mod, inp, out):
            self.calls.setdefault((l, nm), []).append((inp[0].detach(), out.detach()))
        return f

    def remove(self):
        for h in self.h:
            h.remove()


def model_case(name, g, C, K, B, layers, cand=True, pooled=True, ctx_head=False, x_cand_none=False, seed=0):
    torch.manual_seed(seed)
    cfg = TC.model_cfg(g, C, cand=cand, pooled=pooled, ctx_head=ctx_head, layers=layers)
    m = nt.TfmModel(cfg).double()
    gen = torch.Generator().manual_seed(seed + 1)
    TC.rerandomize(m, gen)
    xc = torch.randn(B, 4 * C, generator=gen, dtype=torch.float64).float().double()
    xk = None if (x_cand_none or not cand) else torch.randn(B, K, 4, generator=gen, dtype=torch.float64).float().double()
    K = 0 if xk is None else K
    res = {"name": name, "B": B, "C": C, "K": K, "L": layers, "need_pool": m.need_pool, "x_cand": None if xk is None else list(xk.shape)}
    # a + b: forward with hooks
    hk = Hooks(m)
    with torch.no_grad():
        out_m = m(xc, xk)
    hk.remove()
    with torch.no_grad():
        out_r = R.model_forward(m, xc, xk)
    res["kv_only_last"] = out_r["kv_only_last"]
    res["ran_blocks"] = out_r["ran_blocks"]
    errs = {}
    for k in ("cand", "ctx"):
        a, b = getattr(out_m, k), out_r[k]
        if (a is None) != (b is None):
            errs[f"out.{k}"] = float("inf")
        elif a is not None:
            errs[f"out.{k}"] = relmax(b, a)
    # b: intermediates
    BC = B * C
    E = m.HD
    inter = {}
    nf_kv_q = 0.0
    for l, rl in enumerate(out_r["layers"]):
        kv = out_r["kv_only_last"] and l == m.L - 1
        calls = {nm: hk.calls.get((l, nm), []) for nm in ("ln1", "qkv", "proj", "ln2", "ff1", "ff2")}
        ctx_full = not kv
        cand_run = xk is not None
        # (ctx call index, cand call index) per module
        idx = {}
        for nm in ("ln1", "qkv"):
            idx[nm] = (0, 1 if cand_run else None)
        for nm in ("proj", "ln2", "ff1", "ff2"):
            idx[nm] = ((0 if ctx_full else None), ((1 if ctx_full else 0) if cand_run else None))

        def model_rows(nm, which, part):
            ci, ki = idx[nm]
            pieces = []
            for sel, i in (("ctx", ci), ("cand", ki)):
                if sel not in which or i is None:
                    continue
                inp, out = calls[nm][i]
                t = inp if part == "in" else out
                pieces.append(t.reshape(-1, t.shape[-1]))
            return torch.cat(pieces, 0) if pieces else None

        rows_all = ("ctx", "cand")
        q_which = ("cand",) if kv else rows_all
        if K == 0:
            q_which = ("ctx",)
        comp = {
            "x(in)": (model_rows("ln1", rows_all if K else ("ctx",), "in"), None),
            "xt1": (model_rows("ln1", rows_all if K else ("ctx",), "out"), rl["xt1"]),
            "qkv": (model_rows("qkv", rows_all if K else ("ctx",), "out"), rl["qkv"]),
            "o": (model_rows("proj", q_which, "in"), rl["o"]),
            "xmid": (model_rows("ln2", q_which, "in"), rl["xmid"]),
            "xt2": (model_rows("ln2", q_which, "out"), rl["xt2"]),
            "u": (model_rows("ff1", q_which, "out"), rl["u"]),
            "hid": (model_rows("ff2", q_which, "in"), rl["hid"]),
        }
        ff2o = model_rows("ff2", q_which, "out")
        comp["y"] = (comp["xmid"][0] + ff2o, rl["y"])
        for k, (mv, rv) in comp.items():
            if rv is None:
                continue
            if k == "qkv" and kv:
                # context rows: K, V columns vs the model; Q columns must be exactly 0 in the reference
                e1 = relmax(rv[:BC, E:], mv[:BC, E:])
                e2 = relmax(rv[BC:], mv[BC:])
                nf_kv_q = max(nf_kv_q, float(rv[:BC, :E].abs().max()) if BC * E else 0.0)
                inter[f"L{l}.qkv"] = max(e1, e2)
            else:
                inter[f"L{l}.{k}"] = relmax(rv, mv)
        # c: mu / rs / lse independent checks
        x_in = comp["x(in)"][0]
        mu = x_in.mean(-1)
        var = x_in.var(-1, unbiased=False)
        inter[f"L{l}.mu1(indep)"] = relmax(rl["mu1"], mu)
        inter[f"L{l}.rs1(indep)"] = relmax(rl["rs1"], 1.0 / torch.sqrt(var + m.eps))
        xm = rl["xmid"]
        inter[f"L{l}.mu2(indep)"] = relmax(rl["mu2"], xm.mean(-1))
        inter[f"L{l}.rs2(indep)"] = relmax(rl["rs2"], 1.0 / torch.sqrt(xm.var(-1, unbiased=False) + m.eps))
        inter[f"L{l}.lse(naive)"] = naive_lse_err(comp["qkv"][0], rl["lse"], B, C, K, m.H, m.dh, kv, samples=(0, B - 1))
    errs.update(inter)
    res["kv_q_cols_max_abs"] = nf_kv_q
    # d: gradients
    if out_r["ran_blocks"]:
        res.update(grad_check(m, xc, xk, gen))
    # e: emulate f32
    m.emulate_f32 = True
    with torch.no_grad():
        oe = m(xc, xk)
        orr = R.model_forward(m, xc, xk)
    m.emulate_f32 = False
    emu = 0.0
    for k in ("cand", "ctx"):
        a, b = getattr(oe, k), orr[k]
        if a is not None and b is not None and a.numel():
            emu = max(emu, float(((a - b).abs() / (1 + a.abs())).max()))
    res["emu_f32_err"] = emu
    res["errs"] = errs
    res["max_f64_err"] = max([v for v in errs.values()] + [res.get("grad_err", 0.0)])
    res["pass"] = bool(res["max_f64_err"] <= F64_GATE and emu <= EMU_GATE and nf_kv_q == 0.0)
    return res


def naive_lse_err(qkv, lse, B, C, K, H, dh, kv, samples):
    """lse of every query row of the given samples by a plain Python loop over the visible keys (model's qkv, float64)."""
    E = H * dh
    sc = 1.0 / math.sqrt(dh)
    BC = B * C
    worst = 0.0
    for b in samples:
        rows = [] if kv else [(b * C + t, list(range(b * C, b * C + C)), None) for t in range(C)]
        rows += [(BC + b * K + j, list(range(b * C, b * C + C)), BC + b * K + j) for j in range(K)]
        for r, keys, self_row in rows:
            for hd in range(H):
                q = qkv[r, hd * dh:(hd + 1) * dh]
                ss = [float((q * qkv[k, E + hd * dh:E + (hd + 1) * dh]).sum()) * sc for k in keys]
                if self_row is not None:
                    ss.append(float((q * qkv[self_row, E + hd * dh:E + (hd + 1) * dh]).sum()) * sc)
                mx = max(ss)
                ref = mx + math.log(sum(math.exp(s - mx) for s in ss))
                rr = (r - BC) if kv else r
                worst = max(worst, abs(float(lse[rr, hd]) - ref) / max(1.0, abs(ref)))
    return worst


def grad_check(m, xc, xk, gen):
    out = m(xc, xk)
    wc = torch.randn(out.cand.shape, generator=gen, dtype=torch.float64) if out.cand is not None else None
    wx = torch.randn(out.ctx.shape, generator=gen, dtype=torch.float64) if out.ctx is not None else None

    def loss(o):
        s = 0.0
        if wc is not None and o["cand"] is not None:
            s = s + (o["cand"] * wc).sum()
        if wx is not None and o["ctx"] is not None:
            s = s + (o["ctx"] * wx).sum()
        return s

    params = [p for blk in m.blocks for p in blk.parameters()]
    if not torch.is_tensor(loss({"cand": out.cand, "ctx": out.ctx})):
        return {"grad_err": 0.0, "grad_tensors": 0, "grad_note": "no output to differentiate"}
    gm = torch.autograd.grad(loss({"cand": out.cand, "ctx": out.ctx}), params, allow_unused=True)
    gr = torch.autograd.grad(loss(R.model_forward(m, xc, xk)), params, allow_unused=True)
    worst = 0.0
    for a, b in zip(gm, gr):
        if (a is None) != (b is None):
            worst = float("inf")
        elif a is not None:
            worst = max(worst, relmax(b, a))
    return {"grad_err": worst, "grad_tensors": len(params)}


# ------------------------------------------------------------------------------------------------ f and g (block level)
def to32(p):
    return {k: (v.float() if v is not None else None) for k, v in p.items()}


def block_errs(g, B, C, K, kv, groups=("gauss",), seed=0):
    shape = TC.shape_dict(g)
    gen = torch.Generator().manual_seed(seed)
    N = B * (C + K)
    out = {}
    for grp in groups:
        x = TC.gen_x("gauss", N, g["d"], gen)
        p = TC.gen_params(shape, 1.0, gen)
        if grp != "gauss":
            x, p, _ = TC.apply_special(grp, x, p, shape, B, C, K, gen)
        Rf = R.block_forward(x, p, shape, B, C, K, kv_only=kv)
        bl = R.block_forward(x.float(), to32(p), shape, B, C, K, kv_only=kv, impl="blocked", k_block=8)
        tc = R.block_forward(x.float(), to32(p), shape, B, C, K, kv_only=kv, impl="torch")
        res = {}
        for nm in ("y",) + R.SAVED_NAMES:
            if Rf[nm] is None:
                continue
            res[nm] = {"blocked": TC.errors(bl[nm], Rf[nm]), "torch_cpu": TC.errors(tc[nm], Rf[nm]) if tc[nm] is not None else None}
        out[grp] = res
        out[grp + ":_inputs"] = (x, p, Rf, bl, tc)
    return out


def _cpu_base(grp, nm, bl, tc):
    """Fix round 5 (E2 / E3, recheck 4 R4-1): the CPU float32 baselines of tensor nm, NAMED (blocked_cpu = bl, torch_cpu = tc)
    and filtered by TC.baseline_counts (the exclusion table applies here too)."""
    out = [("blocked_cpu", bl[nm])] + ([("torch_cpu", tc[nm])] if tc[nm] is not None else [])
    return [(i, t) for i, t in out if TC.baseline_counts(grp, nm, i)]


MUT_CASES = [  # (grid name, B, C, K, kv_only)
    ("P", 3, 22, 1, False), ("odd1", 7, 9, 3, False), ("odd3", 33, 31, 2, False), ("ragged", 9, 37, 5, False),
    ("B", 17, 14, 1, True), ("small_d", 3, 4, 2, False),
]
MUT_GROUPS = ("gauss", "const_rows", "offset_1e4")
MUT_REQUIRED_GROUP = {"var_e_x2": "offset_1e4"}


def _judge(name, B, C, K, kv, grp, nm, T0, Rf0, base0, more_fn, cand_fn):
    """§7 + deviation 46 (b) on one tensor: n >= SMALL -> rule on this run; n < SMALL -> rule_pooled over POOL_SEEDS runs.
    more_fn() -> the further runs' block_errs inputs (x, p, Rf, bl, tc); cand_fn(x, p) -> the candidate's tensors of a run.
    (CPU only: the baselines are the CPU float32 ones, blocked and torch; no blocked-MPS, which only adds baselines.)"""
    if not TC.pooled(Rf0[nm].numel()):
        return TC.rule(T0[nm], Rf0[nm], base0, group=grp)            # part D, M4: the group passed
    Ts, Rs, Bss = [T0[nm]], [Rf0[nm]], [base0]
    for x, p, Rf, bl, tc in more_fn():
        T = cand_fn(x, p)
        Ts.append(T[nm])
        Rs.append(Rf[nm])
        Bss.append(_cpu_base(grp, nm, bl, tc))
    return TC.rule_pooled(Ts, Rs, Bss, group=grp)


def _more(name, B, C, K, kv, grp, seed):
    cache = {}

    def f():
        if "v" not in cache:
            cache["v"] = [block_errs(TC.GRID_BY_NAME[name], B, C, K, kv, groups=(grp,), seed=TC.pool_seed(seed, s))[grp + ":_inputs"]
                          for s in range(1, TC.POOL_SEEDS)]
        return cache["v"]
    return f


def mutation_check():
    rows = []
    summary = {}
    for name, B, C, K, kv in MUT_CASES:
        g = TC.GRID_BY_NAME[name]
        shape = TC.shape_dict(g)
        be = block_errs(g, B, C, K, kv, groups=MUT_GROUPS, seed=7)
        for gi, grp in enumerate(MUT_GROUPS):
            x, p, Rf, bl, tc = be[grp + ":_inputs"]
            more = _more(name, B, C, K, kv, grp, 7 * 64 + gi)
            for mu in R.MUTATIONS:
                if mu == "pad_nonzero":
                    continue
                if mu == "swap_ac" and g["ffn"] == "relu":
                    continue
                if mu in ("cand_sees_cands",) and K < 2:
                    continue
                if mu in ("cand_no_self", "cand_sees_cands") and K == 0:
                    continue

                def cand(x_, p_, mu=mu):
                    return R.block_forward(x_.float(), to32(p_), shape, B, C, K, kv_only=kv, impl="blocked", k_block=8,
                                           row_block=32, mutation=mu)
                T = cand(x, p)
                failed, small = [], []
                for nm in ("y",) + R.SAVED_NAMES:
                    if Rf[nm] is None:
                        continue
                    if TC.pooled(Rf[nm].numel()):
                        small.append(nm)
                        continue
                    base = _cpu_base(grp, nm, bl, tc)   # CPU baselines 2, 3 (named; table: fix round 5)
                    if not TC.rule(T[nm], Rf[nm], base, group=grp)["ok"]:
                        failed.append(nm)
                if not failed:   # the pooled small tensors decide only when no large tensor failed (deviation 46 b)
                    for nm in small:
                        base = _cpu_base(grp, nm, bl, tc)
                        if not _judge(name, B, C, K, kv, grp, nm, T, Rf, base, more, cand)["ok"]:
                            failed.append(nm)
                rows.append({"case": name, "B": B, "kv_only": kv, "group": grp, "mutation": mu, "caught": bool(failed),
                             "failed_tensors": failed})
                key = mu
                need = MUT_REQUIRED_GROUP.get(mu)
                if need is None or grp == need:
                    summary.setdefault(key, []).append(bool(failed))
    caught = {k: (all(v) if k in MUT_REQUIRED_GROUP else any(v)) for k, v in summary.items()}
    per_case_all = {k: all(v) for k, v in summary.items()}
    return rows, caught, per_case_all


def unmutated_rule_check():
    """The unmutated blocked float32 reference must itself pass the rule against the other baselines (sanity: no false alarm).
    Small tensors over POOL_SEEDS runs (deviation 46 b)."""
    out = []
    for name, B, C, K, kv in MUT_CASES:
        g = TC.GRID_BY_NAME[name]
        be = block_errs(g, B, C, K, kv, groups=MUT_GROUPS, seed=11)
        for gi, grp in enumerate(MUT_GROUPS):
            x, p, Rf, bl, tc = be[grp + ":_inputs"]
            more = _more(name, B, C, K, kv, grp, 11 * 64 + gi)
            bad = []
            for nm in ("y",) + R.SAVED_NAMES:
                if Rf[nm] is None or tc[nm] is None:
                    continue
                if TC.pooled(Rf[nm].numel()):
                    runs = more()
                    rr = TC.rule_pooled([bl[nm]] + [q[3][nm] for q in runs], [Rf[nm]] + [q[2][nm] for q in runs],
                                        [[("torch_cpu", tc[nm])]] + [[("torch_cpu", q[4][nm])] for q in runs], group=grp)
                else:
                    rr = TC.rule(bl[nm], Rf[nm], [("torch_cpu", tc[nm])], group=grp)
                if not rr["ok"]:
                    bad.append({"t": nm, "einf": rr["einf"], "boundinf": rr["boundinf"], "e2": rr["e2"], "bound2": rr["bound2"]})
            out.append({"case": name, "group": grp, "blocked_vs_torch_rule_fails": bad})
    return out


def main():
    t0 = time.time()
    # fix round 6 part B1 (CheckA2 CK2-1, M6-52 (b)): the header's judging_env, taken at start
    res = {"model": [], "f32": {}, "notes": [], **TC.judging_env()}
    G = TC.GRID_BY_NAME
    mc = [
        ("P L1", G["P"], 22, 1, 3, 1, {}), ("P L2", G["P"], 22, 1, 3, 2, {}), ("P L3", G["P"], 22, 1, 3, 3, {}),
        ("B (kv_only last)", G["B"], 14, 1, 17, 2, {"pooled": False}),
        ("B L1 (kv_only only layer)", G["B"], 14, 1, 5, 1, {"pooled": False}),
        ("odd1", G["odd1"], 9, 3, 7, 2, {}), ("odd1 kv_only", G["odd1"], 9, 3, 7, 2, {"pooled": False}),
        ("odd2 C1K0 pooled", G["odd2"], 1, 0, 5, 2, {}), ("odd2 C1K1", G["odd2"], 1, 1, 5, 2, {}),
        ("odd2 C2K3 kv_only", G["odd2"], 2, 3, 1, 2, {"pooled": False}),
        ("odd3", G["odd3"], 31, 2, 4, 2, {}), ("small_d", G["small_d"], 4, 2, 3, 2, {}), ("small_d2", G["small_d2"], 6, 1, 11, 2, {}),
        ("d100", G["d100"], 17, 3, 9, 2, {}), ("dh3", G["dh3"], 5, 2, 6, 2, {}), ("ragged", G["ragged"], 37, 5, 3, 2, {}),
        ("gate", G["gate"], 13, 8, 4, 2, {}), ("X", G["X"], 48, 8, 4, 2, {}), ("large", G["large"], 128, 8, 2, 1, {}),
        ("bighead128", G["bighead128"], 20, 2, 3, 1, {}), ("bighead1024", G["bighead1024"], 20, 2, 2, 1, {}),
        ("nocand model C22", G["nocand"], 22, 0, 9, 2, {"cand": False}),
        ("nocand model C1", G["nocand"], 1, 0, 9, 2, {"cand": False}),
        ("P x_cand None (pooled: blocks run)", G["P"], 22, 1, 3, 2, {"x_cand_none": True}),
        ("B x_cand None (no pool: no blocks)", G["B"], 14, 1, 3, 2, {"pooled": False, "x_cand_none": True}),
        ("B K=0 (no pool: no blocks)", G["B"], 14, 0, 3, 2, {"pooled": False}),
        ("P K=0 pooled", G["P"], 22, 0, 3, 2, {}),
        ("n128", G["n128"], 120, 8, 2, 1, {}),
        ("P ctx head + pooled", G["P"], 22, 1, 3, 2, {"ctx_head": True}),
        ("B ctx head (pool -> full last layer)", G["B"], 14, 1, 3, 2, {"pooled": False, "ctx_head": True}),
    ]
    for i, (nm, g, C, K, B, L, kw) in enumerate(mc):
        r = model_case(nm, g, C, K, B, L, seed=100 + i, **kw)
        res["model"].append(r)
        print(f"{nm:40s} pass={r['pass']} f64={r['max_f64_err']:.2e} emu={r['emu_f32_err']:.2e} kv_last={r['kv_only_last']} "
              f"blocks={r['ran_blocks']}", flush=True)
    # f: float32 baselines vs R (reported)
    for name, B, C, K, kv in [("P", 64, 22, 1, False), ("B", 64, 14, 1, True), ("X", 16, 48, 8, False), ("ragged", 9, 37, 5, False)]:
        be = block_errs(TC.GRID_BY_NAME[name], B, C, K, kv, groups=("gauss", "offset_1e4", "scores_1e4"), seed=3)
        res["f32"][f"{name} B{B}"] = {grp: {t: {"blocked(e2,einf)": v["blocked"], "torch_cpu(e2,einf)": v["torch_cpu"]}
                                            for t, v in be[grp].items()} for grp in ("gauss", "offset_1e4", "scores_1e4")}
    # g: mutations
    rows, caught, per_case = mutation_check()
    res["mutation_rows"] = rows
    res["mutation_caught"] = caught
    res["mutation_caught_every_case"] = per_case
    res["unmutated_blocked_vs_torch"] = unmutated_rule_check()
    ok_model = all(r["pass"] for r in res["model"])
    ok_mut = all(caught.values()) and len(caught) == len(R.MUTATIONS) - 1
    res["pass"] = bool(ok_model and ok_mut)
    res["summary"] = {"model_cases": len(res["model"]), "model_pass": ok_model,
                      "max_f64_err": max(r["max_f64_err"] for r in res["model"]),
                      "max_grad_err": max(r.get("grad_err", 0.0) for r in res["model"]),
                      "max_emu_err": max(r["emu_f32_err"] for r in res["model"]), "mutations_caught": caught,
                      "seconds": round(time.time() - t0, 1)}
    PT.write_json(TC.os.path.join(TC.OUT, "t15_reference.json"), res, default=str)   # scrubbed
    print(json.dumps(res["summary"], indent=1))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
