"""T16 (step 2-attn) unit test of the attention backward kernels (DESIGN-metal.md §5.1 G2, §3.4 attn_stream_bwd, §4.3, §4.6, §7):
nnx_tfm.metal.attn_bwd.run(qkv, lse, o, dO, shape, run, tuning, debug) -> dqkv, on its own (the stage-local unit; T16a judges the
whole block backward end to end after the integration). Needs MPS (run it through runs/metal-tfm/gpulock.py).

Inputs per case (config, B, C, K, kv_only) and input group:
  qkv32  = float32(LN1(x) W_qkv^T + b) computed in float64 from the group's x / parameters (t15_common.draw_input; kv_only: the
           context rows' Q columns 0, §4.6); dO32 Gaussian [rows, E] (group dO_common: + a large per-column common part)
  o, lse = --fwd metal (default): the Metal forward F2 (ops.run_f2 of the default forward plan) on qkv32, what the real
           backward receives; --fwd blocked (stress, report): reference._attention(impl="blocked") float32 on the CPU, whose
           scores are summed in torch's order, not the kernels' (so D = dO . O is less consistent with the backward's P)
  R      = float64 autograd through reference._attention(qkv32, impl="exact") with dO32 (the §7 reference)
Baselines (float32, from qkv32 / dO32; which count: t15_common.baseline_counts(group, "dqkv", impl), rule "d1"):
  torch_cpu / torch_mps     autograd through reference._attention(impl="torch") on the CPU / MPS
  blocked_cpu / blocked_mps fix round 6, F8 (C4; E3-c (a+) as in T16): o, lse = reference._attention(impl="blocked", lanes = the
                            forward's lanes = fwd_lanes(), what the candidate's F2 is fed by) and dqkv = reference.attn_backward(qkv,
                            lse, o, dO, lanes = the Tuning's backward lanes (lanes_eff), renorm / dsum = the Tuning's), in float32
                            on the CPU / MPS, built per Tuning and cached per (run, impl, fwd lanes, bwd lanes, renorm, dsum)
                            (tuning_bases; C <= BLOCKED_C_MAX[impl]: fix round 6 B1b, M6-63, defaults.ATTN_BLOCKED_C_MAX =
                            blocked_cpu no cap, blocked_mps 512; --blocked-c-max). Until round 5: autograd through the blocked
                            online softmax.
  morder_cpu                fix round 6, F8 (M3 / 6' (a) applied; amends E3-c item 4): the unit's Metal-order EMULATOR (until
                            round 5 the blocked_seq slot): the forward F2 and the attention backward in Metal's formulation AND
                            summation order, emulated in float32 on the CPU (metal_order_fwd with the default forward's lanes -> o,
                            lse; metal_order_dqkv: every dot product per lane in element order then the xor butterfly of the
                            Tuning's lanes, keys / queries in kernel order, renorm / dsum / sum_block as the Tuning; no FMA); a
                            named baseline OUTSIDE the blocked_* family, counting only in TC.MORDER_GROUPS (scores_1e4)
  rep:hand / rep:torch      report only (fix round 6, F8 / O11): per judged tensor the widening of the kept counting set by the
                            hand-written comparators {blocked_*, morder_cpu} / by the torch pair, as the E2 guard computes a family
                            (record field "rep"; never a verdict)
Judged tensors (§7 rule, factor 4, floors 2^-22 / 2^-20; n < 256 pooled over TC.POOL_SEEDS runs): dq (query rows: all, or the
candidate rows when kv_only), dk, dv, the candidate rows of dqkv (K > 0) and dqkv; plus exact checks: kv_only context-row dq == 0,
every element written (debug nan_fill), path cross-check (an independent copy of the §3.3 G2 fit rule), forced tiled -> tiled.

Parts (--part, comma list; default grid,mut,det,nan,tgmem; contract is run on its own, fix round 6 F9):
  grid    the cases x Tuning settings (default, min, alt, tiled, tiled_alt, tiled_odd, lanes variants) x input groups
  mut     each attention-backward mutation (bwd_no_D, attn_bwd_no_cand_q, attn_bwd_no_self_dk) must fail the grid rule on every
          mutation case, on the fast path and on path = tiled
  det     two runs bit-identical; again after ~50 ms of other GPU work; default / tiled / tiled_alt
  nan     a NaN in one sample's qkv: the other samples' dqkv rows bit-identical to the clean run, all finite
  tgmem   every compiled kernel: static_thread_group_memory_length == its arrays (16-byte aligned) and, on the fast path, == the
          §3.3 G2 formula (independent copy); threads <= the pipeline's max_threads_per_threadgroup
  contract fix round 6, F9: G2 conformance g2conf = max|Metal dqkv - E| / max|E|, E = metal_order_dqkv on Metal's OWN inputs (qkv,
          the Metal F2's o / lse, dO) at the arm's lanes / renorm / dsum / sum_block, for every case x group x Tuning (also the
          report-only arms); report-only unless defaults.G2_CONF_JUDGED (t16_common.g2conf_cfg; tau None fails closed). --gate:
          the mutation gate (GATE_VARIANTS: legal overrides renorm off / dsum p against the DEFAULT emulator; in-process template
          patches GATE_PATCHES, kmut-style, nothing on disk: P unnormalised in phase B, D without 1 / Z (dsum p arm), own key
          unnormalised, Z without own key, against the arm's emulator), with each mutant's CPU-emulated effect (the emulator's
          mirror, metal_order_dqkv mut=) and a self-check (patched Metal vs its mirror); gate_verdict(rows, tau) (fix round 6 M6-10:
          + the signal per (variant, path) = lower median g2conf over observable rows, S_min, margin_ok, untestable pairs). Seeds:
          --seed-base (default the grid's CASE_SEED_BASE; the tau calibration uses defaults.G2_CONF_CALIB_SEED_BASE, disjoint)
Options: --configs P,B,... --max-b N --min-b N --groups g1,g2 --tunings t1,t2 --tag T; contract: --gate, --gate-draws N,
--gate-min-observable N, --seed-base S.
Output ../common/tests/out/t16_attn_bwd_unit[_<tag>].json. Exit 0 pass, 1 fail."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback

import torch

import t15_common as TC

sys.path.insert(0, os.path.join(TC.HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (scrubbed result writes, skip records)
sys.path.insert(0, os.path.join(TC.ROOT, "python"))
from nnx_tfm.metal import attn_bwd as AB  # noqa: E402
from nnx_tfm.metal import config as CF  # noqa: E402

R = TC.load_reference()
DEV = "mps"
# Fix round 6 part B1b (main-decisions.md M6-63): the blocked baselines' C cap is a per-implementation knob, defaults.ATTN_BLOCKED_C_MAX
# (None = no cap); override --blocked-c-max "impl=N|none,...". Until B1b one cap (512, set for the pre-F8 autograd chain) for both,
# which with F8's morder scope (scores_1e4 only) left every case with C > 512 without a hand-written counting source elsewhere.
BLOCKED_C_MAX = dict(R._DF.ATTN_BLOCKED_C_MAX)


def parse_c_max(spec):
    """--blocked-c-max "impl=N|none,...": defaults.ATTN_BLOCKED_C_MAX with the named implementations overridden (N int >= 1)."""
    out = dict(R._DF.ATTN_BLOCKED_C_MAX)
    for part in [x for x in spec.split(",") if x]:
        if "=" not in part:
            raise ValueError(f"--blocked-c-max {part!r}: impl=N|none")
        impl, v = part.split("=", 1)
        if impl not in out:
            raise ValueError(f"--blocked-c-max: {impl!r} not in {sorted(out)}")
        if v.lower() == "none":
            out[impl] = None
        elif v.isdigit() and int(v) >= 1:
            out[impl] = int(v)
        else:
            raise ValueError(f"--blocked-c-max {part!r}: N must be an integer >= 1 or 'none'")
    return out


def blocked_c_capped(impl, C):
    """Is the blocked baseline impl skipped at context length C (BLOCKED_C_MAX[impl] not None and C above it)?"""
    cap = BLOCKED_C_MAX.get(impl)
    return cap is not None and C > cap
BASE_GROUPS = ("gauss/w1", "wiz/w3")
ILL_GROUPS = ("scores_1e4", "offset_1e4")
EXTRA_GROUPS = ("dO_common",)
DO_COMMON = 16.0
IMPLS = ("torch_cpu", "blocked_cpu", "torch_mps", "blocked_mps", "morder_cpu")      # fix round 6, F8: morder_cpu = the emulator
REP_FAMILIES = {"rep:hand": ("blocked_cpu", "blocked_seq", "blocked_mps", "morder_cpu"), "rep:torch": ("torch_cpu", "torch_mps")}
CASE_SEED_BASE = 16_000_000
CASE_SEED_MOD = 10_000_000

EXTRA = [TC._c("bigC", 32, 2, 16, 8, "relu", CK=[(512, 4)], Bs=[2]),
         TC._c("limC", 16, 1, 8, 8, "relu", CK=[(4096, 2)], Bs=[1]),
         TC._c("Hbig", 32, 33, 4, 8, "relu", CK=[(5, 2)], Bs=[3])]
CFGS = {g["name"]: g for g in TC.GRID + EXTRA}
BIG = ("limC",)
MUT_CASES = [("P", 3, 22, 1, False), ("odd1", 7, 9, 3, False), ("B", 17, 14, 1, True), ("odd2", 5, 2, 3, False)]


def shapes(g, B, C, K, kv):
    shape = CF.BlockShape(d=g["d"], H=g["H"], dh=g["dh"], h=g["h"], ffn=g["ffn"], attn_bias=g["attn_bias"],
                          ffn_bias=g["ffn_bias"], eps=g["eps"])
    return shape, CF.RunShape(B=B, C=C, K=K, kv_only=kv)


def case_seed(name, B, C, K, kv, group, base=CASE_SEED_BASE, extra=""):
    """base: CASE_SEED_BASE (the grid) or e.g. defaults.G2_CONF_CALIB_SEED_BASE (contract calibration, disjoint); extra: a suffix
    of the hashed string (contract gate draws "#i"; empty = the grid's seed, unchanged)."""
    s = f"{name}|{B}|{C}|{K}|{kv}|{group}" + extra
    return base + int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % CASE_SEED_MOD


# ------------------------------------------------------------------------------------------------ inputs and implementations
def make_input(g, B, C, K, kv, group, seed):
    """-> dict(qkv32 [N,3E] cpu f32, dO32 [rows,E] cpu f32)."""
    base = "gauss/w1" if group == "dO_common" else group
    x, p, _ = TC.draw_input(g, B, C, K, base, seed)
    xt, _, _ = R.layer_norm(x, p["ln1_w"], p["ln1_b"], g["eps"])
    qkv = torch.nn.functional.linear(xt, p["w_qkv"], p["b_qkv"]).float()
    E = g["H"] * g["dh"]
    if kv:
        qkv[:B * C, :E] = 0.0
    gen = torch.Generator().manual_seed(int(seed) + 1)
    rows = B * K if kv else B * (C + K)
    dO = torch.randn(rows, E, generator=gen, dtype=torch.float64)
    if group == "dO_common":
        dO = dO + DO_COMMON * torch.randn(1, E, generator=gen, dtype=torch.float64)
    return {"qkv": qkv.contiguous(), "dO": dO.float().contiguous()}


def att(qkv, g, B, C, K, kv, impl):
    return R._attention(qkv, B, C, K, g["H"], g["dh"], g["H"] * g["dh"], impl, kv, False, None, False)


def grad_of(qkv, dO, g, B, C, K, kv, impl, dtype, dev):
    q = qkv.to(dev, dtype).clone().requires_grad_(True)
    o, lse, _ = att(q, g, B, C, K, kv, impl)
    gq, = torch.autograd.grad(o, q, dO.to(dev, dtype))
    return gq.detach().cpu(), (o.detach().cpu(), lse.detach().cpu() if lse is not None else None)


_FWD = {}


def metal_fwd(g, B, C, K, kv, qkv_mps):
    """o, lse from the Metal F2 of the default forward plan (what the real backward receives)."""
    from nnx_tfm.metal import ops as OP
    from nnx_tfm.metal import plan as PL
    shape, run = shapes(g, B, C, K, kv)
    e, why = PL.plan_block(shape, run, None)
    if e is None:
        raise RuntimeError(f"forward plan refused: {why}")
    return OP.run_f2(e, qkv_mps, B, C, K, kv, True, OP._Disp(e))


FWD_SRC = ["metal"]


def fwd_inputs(qkv, qm, g, B, C, K, kv):
    """The candidate's o, lse: FWD_SRC "metal" = the Metal F2 of the default forward plan, "blocked" = reference._attention
    impl="blocked" in float32 on the CPU (online softmax in key order, Metal's formulation; independent of the forward code that
    is edited in parallel in step 2)."""
    if FWD_SRC[0] == "metal":
        return metal_fwd(g, B, C, K, kv, qm)
    ob, lb, _ = att(qkv, g, B, C, K, kv, "blocked")
    return ob.to(DEV), lb.to(DEV)


def impls_for(inp, g, B, C, K, kv, group, metal=True):
    """{impl: float32 dqkv on cpu} for the Tuning-independent baselines that count in this group (torch_cpu / torch_mps) + the
    reference R and Metal's o / lse; the per-Tuning baselines (fix round 6, F8) get their inputs here and are built by tuning_bases:
    "_blk_in" = (qkv, dO, [blocked_cpu / blocked_mps that count]), "_morder_in" = the emulated F2's (qkv, lse, o, dO) for
    morder_cpu. metal False (CPU units): no MPS work (no torch_mps, no Metal F2)."""
    qkv, dO = inp["qkv"], inp["dO"]
    out = {}
    out["R"], (o64, l64) = grad_of(qkv, dO, g, B, C, K, kv, "exact", torch.float64, "cpu")
    blk = []
    for impl in IMPLS:
        if not TC.baseline_counts(group, "dqkv", impl):
            continue
        if impl in ("blocked_cpu", "blocked_mps") and blocked_c_capped(impl, C):     # B1b: per-implementation cap (M6-63)
            continue
        if impl == "torch_cpu":
            out[impl] = grad_of(qkv, dO, g, B, C, K, kv, "torch", torch.float32, "cpu")[0]
        elif impl == "torch_mps":
            if metal:
                out[impl] = grad_of(qkv, dO, g, B, C, K, kv, "torch", torch.float32, DEV)[0]
        elif impl in ("blocked_cpu", "blocked_mps"):
            if metal or impl == "blocked_cpu":
                blk.append(impl)
        else:
            # morder_cpu: Metal's order end to end: the emulated F2 (the default forward's lanes) feeds the emulated backward (made
            # per Tuning: it depends on the Tuning's lanes / renorm / dsum / sum_block)
            ob, lb = metal_order_fwd(qkv, g, B, C, K, kv, fwd_lanes(g, B, C, K, kv))
            out["_morder_in"] = (qkv, lb, ob, dO)
    out["_blk_in"] = (qkv, dO, blk)
    if not metal:
        return out
    qm = qkv.to(DEV)
    o, lse = fwd_inputs(qkv, qm, g, B, C, K, kv)
    out["_in"] = (qm, lse, o, dO.to(DEV))
    out["_fwd_err"] = (float((o.cpu().double() - o64).abs().max()), float((lse.cpu().double() - l64).abs().max()))
    return out


def blocked_chain(qkv, dO, g, B, C, K, kv, dev, fl, bl, renorm, dsum, fwd_cache=None):
    """Fix round 6, F8 (E3-c (a+) as in T16): float32 o, lse = reference._attention(impl "blocked", lanes fl) on dev, then
    reference.attn_backward(qkv, lse, o, dO, lanes bl, renorm, dsum) on dev -> dqkv (cpu). fwd_cache: dict for the forward per
    (dev, fl)."""
    H, dh = g["H"], g["dh"]
    E = H * dh
    fk = (str(dev), int(fl))
    if fwd_cache is None or fk not in fwd_cache:
        q = qkv.to(dev, torch.float32)
        ob, lb, _ = R._attention(q, B, C, K, H, dh, E, "blocked", kv, False, None, False, lanes=int(fl))
        if fwd_cache is not None:
            fwd_cache[fk] = (q, ob, lb)
    else:
        q, ob, lb = fwd_cache[fk]
    dq = R.attn_backward(q, lb, ob, dO.to(dev, torch.float32), B, C, K, H, dh, kv_only=kv, renorm=bool(renorm), dsum=str(dsum),
                         lanes=int(bl))
    return dq.detach().cpu()


def tuning_bases(runs, g, B, C, K, kv, run, t, shape, cache):
    """Per pooled run the {impl: dqkv} baselines of ONE Tuning t (fix round 6, F8): the Tuning-independent ones of impls_for +
    blocked_cpu / blocked_mps (blocked_chain at fwd_lanes() and t's lanes_eff / renorm / dsum) + morder_cpu (metal_order_dqkv at
    t's lanes_eff / renorm / dsum / sum_block). cache: per grid_case dict, keyed by (run, impl, fwd lanes, bwd lanes, renorm, dsum
    [, sum_block]): every Tuning gets the comparator of its own numerics."""
    lanes_t = int(t.lanes_eff(shape))
    fl = int(fwd_lanes(g, B, C, K, kv))
    bases = []
    for si, r in enumerate(runs):
        b = {k: v for k, v in r.items() if k in IMPLS}
        qkv, dO, blk = r["_blk_in"]
        fc = cache.setdefault(("_fwd", si), {})
        for impl in blk:
            dev = "cpu" if impl == "blocked_cpu" else DEV
            ck = (si, impl, fl, lanes_t, bool(t.renorm), str(t.dsum))
            if ck not in cache:
                cache[ck] = blocked_chain(qkv, dO, g, B, C, K, kv, dev, fl, lanes_t, t.renorm, t.dsum, fwd_cache=fc)
            b[impl] = cache[ck]
        if "_morder_in" in r:
            sbc = AB.sum_block_const(run, t)
            ck = (si, "morder_cpu", fl, lanes_t, bool(t.renorm), str(t.dsum), sbc)
            if ck not in cache:
                cache[ck] = metal_order_dqkv(*r["_morder_in"], g, B, C, K, kv, lanes_t, t.renorm, t.dsum, sbc)
            b["morder_cpu"] = cache[ck]
        bases.append(b)
    return bases


def _lane_dot(a, b, L):
    """sum_e a[..., e] b[..., e] in the kernels' order: lane l adds e = i L + l for i = 0, 1, ... (float32, mul then add), then
    the simd_shuffle_xor butterfly (off = L / 2 .. 1: v_l = v_l + v_(l ^ off)); -> lane 0's value [...]."""
    dh = a.shape[-1]
    dhl = -(-dh // L)
    pad = dhl * L - dh
    if pad:
        a = torch.nn.functional.pad(a, (0, pad))
        b = torch.nn.functional.pad(b, (0, pad))
    a = a.reshape(*a.shape[:-1], dhl, L)
    b = b.reshape(*b.shape[:-1], dhl, L)
    v = torch.zeros(a.shape[:-2] + (L,), dtype=torch.float32)
    for i in range(dhl):
        v = v + a[..., i, :] * b[..., i, :]
    off = L // 2
    idx = torch.arange(L)
    while off > 0:
        v = v + v[..., idx ^ off]
        off //= 2
    return v[..., 0]


def metal_order_fwd(qkv, g, B, C, K, kv, lanes):
    """The forward F2's arithmetic emulated in float32 on the CPU (§4.3: scores per lane in element order + xor butterfly, x scale;
    online softmax from the first key's score in key order, a candidate's own key last; o = acc / z, lse = m + log z).
    -> (o [rows, E], lse [rows, H]) as F2 writes them (kv_only: candidate rows only)."""
    H, dh = g["H"], g["dh"]
    E = H * dh
    BC = B * C
    sc = torch.tensor(1.0 / math.sqrt(dh), dtype=torch.float32)
    f = lambda t, n: t.reshape(B, n, H, dh)  # noqa: E731
    q, k, v = qkv[:, :E], qkv[:, E:2 * E], qkv[:, 2 * E:]
    kc, vc = f(k[:BC], C), f(v[:BC], C)
    os_, ls_ = [], []
    groups = [] if kv else [(f(q[:BC], C), None)]
    if K > 0:
        groups.append((f(q[BC:], K), (f(k[BC:], K), f(v[BC:], K))))
    for qq, selfkv in groups:
        keys = [(kc[:, j:j + 1], vc[:, j:j + 1]) for j in range(C)] + ([selfkv] if selfkv is not None else [])
        m = _lane_dot(qq, keys[0][0], lanes) * sc
        z = torch.ones_like(m)
        acc = keys[0][1].expand_as(qq).clone()
        for kj, vj in keys[1:]:
            s_ = _lane_dot(qq, kj, lanes) * sc
            mn = torch.maximum(m, s_)
            al, be = torch.exp(m - mn), torch.exp(s_ - mn)
            z = z * al + be
            acc = acc * al[..., None] + be[..., None] * vj
            m = mn
        os_.append((acc / z[..., None]).reshape(-1, E))
        ls_.append((m + torch.log(z)).reshape(-1, H))
    return torch.cat(os_), torch.cat(ls_)


def fwd_lanes(g, B, C, K, kv):
    """The default forward plan's attention lanes (config.attn_lanes of Tuning.default_for; F2 fast and stream use the same)."""
    shape, run = shapes(g, B, C, K, kv)
    return CF.attn_lanes(CF.Tuning.default_for(shape, run), shape)


class _Sum2:
    """The kernels' two-level sum: terms go into a partial; every sb terms the partial is added to the total and reset."""

    def __init__(self, like, sb):
        self.tot, self.part, self.sb, self.n = torch.zeros_like(like), torch.zeros_like(like), sb, 0

    def add(self, x):
        self.part = self.part + x
        self.n += 1
        if self.n == self.sb:
            self.tot, self.part, self.n = self.tot + self.part, torch.zeros_like(self.part), 0

    def total(self):
        return self.tot + self.part


EMU_MUTS = ("pb_unnorm", "d_p_noz", "own_unnorm", "z_no_own")


def metal_order_dqkv(qkv, lse, o, dO, g, B, C, K, kv, lanes, renorm, dsum="o", sb=None, mut=None):
    """The fast / tiled kernels' arithmetic emulated in float32 on the CPU (same formulas, same order of every sum): the
    morder_cpu baseline (fix round 6, F8; the blocked_seq slot until round 5) and the F9 conformance reference. qkv [N, 3E],
    lse [rows, H], o / dO [rows, E] float32 CPU. mut (fix round 6, F9 gate; None = the kernels' formulation): the CPU mirror of
    one GATE_PATCHES template patch -- "pb_unnorm" phase B's P without the 1 / Z factor (dV and dK of context keys), "d_p_noz"
    dsum p's D without 1 / Z, "own_unnorm" the own key's dK / dV without 1 / Z, "z_no_own" Z without the own key's term."""
    if mut is not None and mut not in EMU_MUTS:
        raise ValueError(f"metal_order_dqkv: mut {mut!r} not in {EMU_MUTS}")
    H, dh = g["H"], g["dh"]
    E = H * dh
    BC = B * C
    sc = torch.tensor(1.0 / math.sqrt(dh), dtype=torch.float32)
    f = lambda t, n: t.reshape(B, n, H, dh)  # noqa: E731
    q, k, v = qkv[:, :E], qkv[:, E:2 * E], qkv[:, 2 * E:]
    kc, vc = f(k[:BC], C), f(v[:BC], C)                              # [B, C, H, dh]
    qrows = [] if kv else [("ctx", f(q[:BC], C), f(dO[:BC], C), f(o[:BC], C), lse[:BC].reshape(B, C, H))]
    off = 0 if kv else BC
    if K > 0:
        qrows.append(("cand", f(q[BC:], K), f(dO[off:], K), f(o[off:], K), lse[off:].reshape(B, K, H)))
    dq = torch.zeros(B * (C + K), E)
    dkk = torch.zeros(B * (C + K), E)
    dvv = torch.zeros(B * (C + K), E)
    staged = []      # per query block: (qq, gg, ll, D, rz) [B, nq, H, ...]
    for kind, qq, gg, oo, ll in qrows:
        D = _lane_dot(gg, oo, lanes)
        if dsum == "p":
            zs2, dc2 = _Sum2(ll, sb), _Sum2(ll, sb)
            keys = [(kc[:, j:j + 1], vc[:, j:j + 1]) for j in range(C)]
            if kind == "cand":
                keys.append((f(k[BC:], K), f(v[BC:], K)))
            for kj, vj in keys:
                p = torch.exp(_lane_dot(qq, kj, lanes) * sc - ll)
                zs2.add(p)
                dc2.add(p * _lane_dot(gg, vj, lanes))
            zs, dc = zs2.total(), dc2.total()
            D = dc * (1.0 / zs) if (renorm and mut != "d_p_noz") else dc
        acc2, zs2 = _Sum2(qq, sb), _Sum2(ll, sb)
        for j in range(C):
            sd = _lane_dot(qq, kc[:, j:j + 1], lanes)
            pd = _lane_dot(gg, vc[:, j:j + 1], lanes)
            p = torch.exp(sd * sc - ll)
            ds = p * (pd - D)
            zs2.add(p)
            acc2.add(ds[..., None] * kc[:, j:j + 1])
        acc, zs = acc2.total(), zs2.total()
        if kind == "cand":
            ks, vs = f(k[BC:], K), f(v[BC:], K)
            sd = _lane_dot(qq, ks, lanes)
            pd = _lane_dot(gg, vs, lanes)
            ps = torch.exp(sd * sc - ll)
            dss = ps * (pd - D)
            if mut != "z_no_own":
                zs = zs + ps
            acc = acc + dss[..., None] * ks
        rz = (1.0 / zs) if renorm else torch.ones_like(zs)
        dqb = sc * (acc * rz[..., None])
        if kind == "cand":
            rzo = torch.ones_like(rz) if mut == "own_unnorm" else rz
            dkk[BC:] = (sc * ((dss * rzo)[..., None] * qq)).reshape(-1, E)
            dvv[BC:] = ((ps * rzo)[..., None] * gg).reshape(-1, E)
            dq[BC:] = dqb.reshape(-1, E)
        else:
            dq[:BC] = dqb.reshape(-1, E)
        staged.append((qq, gg, ll, D, rz))
    dk2, dv2 = _Sum2(kc, sb), _Sum2(vc, sb)
    for qq, gg, ll, D, rz in staged:
        for i in range(qq.shape[1]):
            sd = _lane_dot(qq[:, i:i + 1], kc, lanes)                    # [B, C, H]
            pd = _lane_dot(gg[:, i:i + 1], vc, lanes)
            p = torch.exp(sd * sc - ll[:, i:i + 1])
            if mut != "pb_unnorm":
                p = p * rz[:, i:i + 1]
            dsv = p * (pd - D[:, i:i + 1])
            dv2.add(p[..., None] * gg[:, i:i + 1])
            dk2.add(dsv[..., None] * qq[:, i:i + 1])
    dk, dv = dk2.total(), dv2.total()
    dkk[:BC] = (sc * dk).reshape(-1, E)
    dvv[:BC] = dv.reshape(-1, E)
    return torch.cat([dq, dkk, dvv], dim=1)


def parts_of(t, B, C, K, kv, E):
    BC = B * C
    out = {"dq": t[BC:, :E] if kv else t[:, :E], "dk": t[:, E:2 * E], "dv": t[:, 2 * E:], "dqkv": t}
    if K > 0:
        out["cand"] = t[BC:]
    return out


# ------------------------------------------------------------------------------------------------ Tuning settings
def tunings_for(g, shape, run, names=None):
    n = run.n
    mn = {"samples": 1, "heads": 1, "lanes": TC.lanes_max(n), "stream_qblock": 8, "stream_kblock": 8, "stream_kgroup": 8,
          "stream_qstage": 8, "stream_heads": 1}
    out = [("default", None), ("min", mn), ("alt", {"samples": 4, "lanes": 2, "stage": "all"}), ("tiled", {"path": "tiled"}),
           ("tiled_alt", {"path": "tiled", "stream_acc": "tg", "stream_stage": False, "stream_qblock": 64, "stream_kgroup": 16}),
           ("tiled_odd", {"path": "tiled", "stream_kblock": 5, "stream_qstage": 3, "stream_qblock": 7, "stream_kgroup": 6,
                          "stream_heads": 3, "stream_acc": "tg"})]
    for L in g["lanes"]:
        out.append((f"lanes{L}", {"lanes": L}))
        out.append((f"tiled_lanes{L}", {"path": "tiled", "lanes": L}))
    out.append(("seqsum", {"sum_block": 0}))
    report_only = [("norenorm", {"renorm": False}), ("tiled_norenorm", {"path": "tiled", "renorm": False}),
                   ("dsum_p", {"dsum": "p"}), ("tiled_dsum_p", {"path": "tiled", "dsum": "p"}),
                   ("alt_dsum_p", {"samples": 4, "lanes": 2, "stage": "all", "dsum": "p"})]
    if names == "all":            # fix round 6, F9 contract: every arm, the report-only ones too
        out = out + report_only
    elif names:
        out = [x for x in out + report_only if x[0] in names]
    res = []
    for nm, over in out:
        t = AB.AttnBwdTuning.default_for(shape, run, over)
        res.append((nm, over, t))
    return res


def spec_fast_fits(shape, run, t):
    """Independent copy of the §3.3 G2 fit (fast path) for the path cross-check."""
    Hg = min(t.heads, shape.H)
    lanes = t.lanes
    if not lanes:
        lanes = 1
        while lanes < 32 and 4 * math.ceil(shape.dh / lanes) > t.regs:
            lanes *= 2
    npd, cp = TC.pad8(run.n_max), TC.pad8(run.C)
    nst = 3 if t.renorm else 2      # staged per (query, head): lse, D (§3.3) + 1 / Z with bwd_attn.renorm (attn.md deviation)
    if t.stage == "per_phase":
        fl = t.samples * max(2 * cp * Hg * shape.dh, 2 * npd * Hg * shape.dh + nst * npd * Hg)
    else:
        fl = t.samples * (4 * npd * Hg * shape.dh + nst * npd * Hg)
    thr = t.samples * npd * Hg * lanes
    ok = thr <= 1024 and TC.aligned_bytes([fl]) <= t.tg_mem_bytes and 4 * math.ceil(shape.dh / lanes) <= t.regs
    return ok, fl


# ------------------------------------------------------------------------------------------------ judging
def judge(cands, refs, bases, B, C, K, kv, E, group=None):
    """cands / refs: per pooled run the candidate / reference dqkv; bases: per run {impl: dqkv}. -> {tensor: rule dict}.
    group (fix round 5 part D, M4): the input group (torch-baseline drop in TC.ILL_CONDITIONED groups)."""
    out = {}
    names = list(parts_of(refs[0], B, C, K, kv, E).keys())
    impls = sorted(bases[0].keys())
    for nm in names:
        Rs = [parts_of(r, B, C, K, kv, E)[nm] for r in refs]
        Ts = [parts_of(c, B, C, K, kv, E)[nm] for c in cands]
        Bss = [[(i, parts_of(b[i], B, C, K, kv, E)[nm]) for i in impls] for b in bases]     # fix round 4: named (D2 guard)
        n = Rs[0].numel()
        if n < TC.SMALL:
            if len(Ts) != TC.POOL_SEEDS:
                raise RuntimeError(f"{nm}: {n} elements but {len(Ts)} pooled runs")
            r = TC.rule_pooled(Ts, Rs, Bss, tensor=nm, group=group)
            errs = [(i, *TC.errors(TC._flat_cat([dict(b)[i] for b in Bss]), TC._flat_cat(Rs))) for i in impls]
        else:
            r = TC.rule(Ts[0], Rs[0], Bss[0], tensor=nm, group=group)
            errs = [(i, *TC.errors(dict(Bss[0])[i], Rs[0])) for i in impls]
        r["baselines"] = impls
        dropped = {d[0] for d in (r.get("dropped") or [])}
        r["rep"] = rep_widen([e for e in errs if e[0] not in dropped], n >= TC.SMALL)
        out[nm] = r
    return out


def rep_widen(errs, e2_judged):
    """Fix round 6, F8 (report only, after fix5/d/scripts/sv_wrap.py): {X: bound(kept counting set) / bound(the kept set outside
    X)} for X in REP_FAMILIES with at least one member and one non-member, computed exactly as TC.widen_guard computes a family
    widening (FACTOR x max + floor; e_inf, and e2 where the entry judges e2: the larger). errs [(impl, e2, einf)] = the counting
    baselines the rule kept (after any M4 drop). Never a verdict."""
    out = {}
    impls = [i for i, _, _ in errs]
    if not errs:
        return out
    binf_all = TC.FACTOR * TC._fmax(e for _, _, e in errs) + TC.EINF_ABS
    b2_all = TC.FACTOR * TC._fmax(e for _, e, _ in errs) + TC.E2_ABS
    for X, mem in REP_FAMILIES.items():
        if not any(i in mem for i in impls):
            continue
        o = [(e2, ei) for i, e2, ei in errs if i not in mem]
        if not o:
            continue
        bo = TC.FACTOR * TC._fmax(ei for _, ei in o) + TC.EINF_ABS
        w = binf_all / bo if bo == bo else float("nan")
        if e2_judged:
            w2 = b2_all / (TC.FACTOR * TC._fmax(e2 for e2, _ in o) + TC.E2_ABS)
            w = TC._combine_w(w, w2)        # fix round 6 part A6 (M6-53): a NaN e_inf ratio is never masked by the e2 ratio
        out[X] = w
    return out


def rep_max(rule):
    """Record-level report-only field: {X: [largest widening, tensor]} over the judged tensors' "rep"."""
    out = {}
    for nm, r in rule.items():
        for X, w in (r.get("rep") or {}).items():
            if X not in out or not (w <= out[X][0]):
                out[X] = [w, nm]
    return out


def run_metal(inp_dev, shape, run, t, debug=None):
    qm, lse, o, dO = inp_dev
    out = AB.run(qm, lse, o, dO, shape, run, t, debug)
    torch.mps.synchronize()
    return out


def grid_case(g, B, C, K, kv, groups, tun_names, mutation=None, results=None):
    """All Tuning settings x groups of one case. Returns list of records."""
    shape, run = shapes(g, B, C, K, kv)
    E = shape.E
    recs = []
    tuns = tunings_for(g, shape, run, tun_names)
    for group in groups:
        seed = case_seed(g["name"], B, C, K, kv, group)
        inp0 = make_input(g, B, C, K, kv, group, seed)
        sizes = [(B * K if kv else run.N) * E, run.N * E, run.N * 3 * E] + ([B * K * 3 * E] if K > 0 else [])
        small = min(sizes) < TC.SMALL
        seeds = [seed] + ([TC.pool_seed(seed, s) for s in range(1, TC.POOL_SEEDS)] if small else [])
        runs = []
        for si, sd in enumerate(seeds):
            inp = inp0 if si == 0 else make_input(g, B, C, K, kv, group, sd)
            runs.append(impls_for(inp, g, B, C, K, kv, group))
        refs = [r["R"] for r in runs]
        prev = {}
        base_cache = {}         # fix round 6, F8: the per-Tuning comparators (tuning_bases)
        for tname, over, t in tuns:
            rec = {"cfg": g["name"], "B": B, "C": C, "K": K, "kv": kv, "group": group, "tuning": tname, "over": over,
                   "mutation": mutation, "pooled": small, "fwd_err_o_lse": runs[0]["_fwd_err"],
                   "fwd": FWD_SRC[0]}
            try:
                path, note = t.choose_path(shape, run)
                rec["path"], rec["path_note"] = path, note
                if path is None and tname != "default":
                    rec.update(ok=True, skipped=f"setting does not fit: {note}")
                    recs.append(rec)
                    if results is not None:
                        results.append(rec)
                    print(f"  {g['name']} B{B} {group} {tname}: skipped ({note})", flush=True)
                    continue
                fits, fl = spec_fast_fits(shape, run, t)
                rec["checks"] = {}
                if t.path == "tiled":
                    rec["checks"]["forced_tiled"] = path == "tiled"
                elif t.path == "auto":
                    rec["checks"]["path_crosscheck"] = (path == "fast") == fits
                bases = tuning_bases(runs, g, B, C, K, kv, run, t, shape, base_cache)
                rec["comparator_numerics"] = {"fwd_lanes": int(fwd_lanes(g, B, C, K, kv)), "bwd_lanes": int(t.lanes_eff(shape)),
                                              "renorm": bool(t.renorm), "dsum": str(t.dsum),
                                              "sum_block": int(AB.sum_block_const(run, t)), "impls": sorted(bases[0])}
                cands = []
                for si, r in enumerate(runs):
                    dbg = {"mutation": mutation or "", "nan_fill": si == 0}
                    c = run_metal(r["_in"], shape, run, t, dbg).cpu()
                    if si == 0:
                        rec["checks"]["all_written"] = bool(torch.isfinite(c).all()) or not bool(torch.isfinite(r["R"]).all())
                        if kv:
                            rec["checks"]["kv_dq_zero"] = bool((c[:B * C, :E] == 0).all())
                    cands.append(c)
                rec["rule"] = judge(cands, refs, bases, B, C, K, kv, E, group=group)
                rec["widen"] = TC.widen_scan(rec["rule"])           # fix round 5 (E2): the widening guard's fields
                rec["rep"] = rep_max(rec["rule"])                   # fix round 6, F8: report only
                rec["worst"] = max(max(TC.ratio_of(v), TC.ratio_of(v, "e2", "bound2") if not v.get("pooled") and
                                       v["n"] >= TC.SMALL else 0.0) for v in rec["rule"].values())
                key = "fast" if path == "fast" else "tiled"
                bits = cands[0].view(torch.int32)
                rec["bitwise_equal_to"] = [k for k, v in prev.items() if torch.equal(v, bits)]
                prev[f"{tname}:{key}"] = bits
                rec["ok_rule"] = all(v["ok"] for v in rec["rule"].values())
                rec["ok_checks"] = all(rec["checks"].values())
                rec["ok"] = rec["ok_rule"] and rec["ok_checks"]
            except Exception as ex:  # noqa: BLE001
                rec["ok"] = False
                rec["error"] = f"{type(ex).__name__}: {ex}"
                rec["trace"] = traceback.format_exc()[-1500:]
            recs.append(rec)
            if results is not None:
                results.append(rec)
            fails = [k for k, v in rec.get("rule", {}).items() if not v["ok"]]
            print(f"  {g['name']} B{B} C{C} K{K} kv{int(kv)} {group:10s} {tname:12s} {rec.get('path')!s:5s} "
                  f"ok={rec['ok']} worst={rec.get('worst', float('nan')):.3f} fails={fails} "
                  f"{rec.get('error', '')}{'' if rec.get('ok_checks', True) else ' checks=' + str(rec.get('checks'))}",
                  flush=True)
        del runs
    return recs


def grid_cases(cfg_names, max_b, min_b):
    out = []
    for name in cfg_names:
        g = CFGS[name]
        for C, K in g["CK"]:
            for B in g["Bs"]:
                if (max_b and B > max_b) or (min_b and B < min_b):
                    continue
                kvs = [True] if g["kv_only"] else ([False, True] if (g["name"] in TC.KV_ONLY_EXTRA and K > 0) else [False])
                for kv in kvs:
                    out.append((g, B, C, K, kv))
    return out


# ------------------------------------------------------------------------------------------------ parts
def part_grid(args, out):
    recs = []
    for g, B, C, K, kv in grid_cases(args.configs, args.max_b, args.min_b):
        big = B >= 512 or g["name"] in BIG
        groups = args.groups or (list(BASE_GROUPS[:1]) + list(ILL_GROUPS) if big else
                                 list(BASE_GROUPS) + list(ILL_GROUPS) + list(EXTRA_GROUPS))
        tn = args.tunings or (["default", "tiled", "alt"] if big else None)
        grid_case(g, B, C, K, kv, groups, tn, results=recs)
    out["grid"] = {"records": recs, "n": len(recs), "fails": sum(not r["ok"] for r in recs),
                   "worst": max([r.get("worst", 0.0) for r in recs], default=0.0),
                   "paths": sorted({(r["cfg"], r["tuning"], r.get("path")) for r in recs})}
    return out["grid"]["fails"] == 0


def part_mut(args, out):
    recs = []
    ok = True
    for mname in AB.MUTATIONS:
        for path in ("default", "tiled"):
            for name, B, C, K, kv in MUT_CASES:
                g = CFGS[name]
                rs = grid_case(g, B, C, K, kv, ["gauss/w1", "scores_1e4"], [path], mutation=mname)
                # required: caught in the gauss group on every case; scores_1e4 reported (attn_bwd_no_self_dk is invisible there:
                # with one-hot softmax rows the candidate's own-key dK is ~0 or its dS cancels to ~0 in exact math as well)
                caught = not rs[0]["ok"]
                caught_ill = not rs[1]["ok"]
                ok = ok and caught
                recs.append({"mutation": mname, "tuning": path, "cfg": name, "B": B, "C": C, "K": K, "kv": kv,
                             "caught": caught, "caught_scores_1e4": caught_ill, "path": rs[0].get("path"),
                             "failed": {r["group"]: [k for k, v in r.get("rule", {}).items() if not v["ok"]] for r in rs},
                             "worst": {r["group"]: r.get("worst") for r in rs}})
                print(f"MUT {mname} {path} {name} B{B} caught={caught} (scores_1e4: {caught_ill})", flush=True)
    out["mut"] = {"records": recs, "all_caught": ok}
    return ok


def _other_gpu_work(ms=50):
    a = torch.randn(1024, 1024, device=DEV)
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1000 < ms:
        a = (a @ a).tanh()
        torch.mps.synchronize()


def part_det(args, out):
    recs = []
    ok = True
    for name, B, C, K, kv in [("P", 3, 22, 1, False), ("odd1", 7, 9, 3, True), ("X", 16, 48, 8, False),
                              ("large", 4, 128, 8, False), ("P", 1024, 22, 1, False), ("bigC", 2, 512, 4, False)]:
        g = CFGS[name]
        shape, run = shapes(g, B, C, K, kv)
        inp = make_input(g, B, C, K, kv, "gauss/w1", case_seed(name, B, C, K, kv, "det"))
        qm = inp["qkv"].to(DEV)
        o, lse = fwd_inputs(inp["qkv"], qm, g, B, C, K, kv)
        dev_in = (qm, lse, o, inp["dO"].to(DEV))
        for tname, over, t in tunings_for(g, shape, run, ["default", "tiled", "tiled_alt"]):
            a = run_metal(dev_in, shape, run, t).cpu().view(torch.int32)
            b = run_metal(dev_in, shape, run, t).cpu().view(torch.int32)
            _other_gpu_work()
            c = run_metal(dev_in, shape, run, t).cpu().view(torch.int32)
            r = {"cfg": name, "B": B, "kv": kv, "tuning": tname, "path": t.choose_path(shape, run)[0],
                 "repeat_equal": torch.equal(a, b), "after_other_work_equal": torch.equal(a, c)}
            ok = ok and r["repeat_equal"] and r["after_other_work_equal"]
            recs.append(r)
            print(f"DET {r}", flush=True)
    out["det"] = {"records": recs, "ok": ok}
    return ok


def part_nan(args, out):
    recs = []
    ok = True
    for name, B, C, K, kv in [("P", 3, 22, 1, False), ("odd1", 7, 9, 3, False), ("B", 17, 14, 1, True)]:
        g = CFGS[name]
        shape, run = shapes(g, B, C, K, kv)
        inp = make_input(g, B, C, K, kv, "gauss/w1", case_seed(name, B, C, K, kv, "nan"))
        qm = inp["qkv"].to(DEV)
        o, lse = fwd_inputs(inp["qkv"], qm, g, B, C, K, kv)
        bad = B // 2
        q2 = inp["qkv"].clone()
        q2[bad * C, shape.E] = float("nan")             # a context key of sample `bad`
        qm2 = q2.to(DEV)
        o2, lse2 = fwd_inputs(q2, qm2, g, B, C, K, kv)
        for tname, over, t in tunings_for(g, shape, run, ["default", "tiled"]):
            a = run_metal((qm, lse, o, inp["dO"].to(DEV)), shape, run, t).cpu()
            b = run_metal((qm2, lse2, o2, inp["dO"].to(DEV)), shape, run, t).cpu()
            xr, _ = TC.sample_rows(bad, B, C, K, kv)
            keep = torch.ones(run.N, dtype=torch.bool)
            keep[xr] = False
            same = torch.equal(a[keep].view(torch.int32), b[keep].view(torch.int32))
            fin = bool(torch.isfinite(b[keep]).all())
            hit = bool(torch.isnan(b[~keep]).any())
            r = {"cfg": name, "B": B, "kv": kv, "tuning": tname, "others_bit_equal": same, "others_finite": fin,
                 "nan_sample_has_nan": hit}
            ok = ok and same and fin and hit
            recs.append(r)
            print(f"NAN {r}", flush=True)
    out["nan"] = {"records": recs, "ok": ok}
    return ok


def part_tgmem(args, out):
    recs = []
    ok = True
    for g, B, C, K, kv in grid_cases(args.configs, args.max_b, args.min_b):
        shape, run = shapes(g, B, C, K, kv)
        for tname, over, t in tunings_for(g, shape, run, None):
            e, why = AB.plan(shape, run, t)
            if e is None:
                bad = tname == "default"
                recs.append({"cfg": g["name"], "tuning": tname, "error" if bad else "skipped": why, "ok": not bad})
                ok = ok and not bad
                continue
            AB.library(e)
            for kn, p in e.pipeline.items():
                # the per-array 16-byte rounding (hw.TG_ARRAY_ALIGN, config._arrays_bytes) is an upper bound: Metal reports the
                # SUM of the arrays rounded up to 16 B (measured here with odd array sizes: e.g. 600 + 420 B -> 1024, not 1040)
                raw = sum(4 * n for _, n in e.kernels[kn].tg_arrays)
                st = p["static_thread_group_memory_length"]
                good = st == TC.aligned_bytes([raw // 4]) and st <= p["formula_bytes"] and \
                    p["threads"] <= p["max_threads_per_threadgroup"]
                if e.path == "fast":
                    _, fl = spec_fast_fits(shape, run, t)
                    good = good and p["static_thread_group_memory_length"] == TC.aligned_bytes([fl])
                ok = ok and good
                recs.append({"cfg": g["name"], "B": B, "C": C, "K": K, "tuning": tname, "kernel": kn, "ok": good, **p})
    out["tgmem"] = {"records": recs, "ok": ok, "n": len(recs)}
    print(f"TGMEM n={len(recs)} ok={ok}", flush=True)
    return ok


def part_renorm(args, out):
    """Report only: bwd_attn.renorm False (P = exp(s - lse) as §5.1) against the default (renormalised), same cases."""
    recs = []
    for name, B, C, K, kv in [("P", 1, 22, 1, False), ("P", 3, 22, 1, False), ("odd2", 1, 2, 3, False), ("X", 16, 48, 8, False),
                              ("gate", 64, 13, 8, False), ("B", 17, 14, 1, True)]:
        grid_case(CFGS[name], B, C, K, kv, ["gauss/w1", "wiz/w3", "scores_1e4"],
                  ["default", "norenorm", "tiled", "tiled_norenorm"], results=recs)
    summ = {}
    for r in recs:
        k = f"{r['cfg']} B{r['B']} {r['group']}"
        summ.setdefault(k, {})[r["tuning"]] = {"worst": r.get("worst"), "ok": r["ok"]}
    out["renorm"] = {"records": recs, "summary": summ}
    return True


# ------------------------------------------------------------------------------------------------ contract (fix round 6, F9)
# The mutation gate's in-process template patches (kmut-style, t15_rule.part_kmut: gen._TEMPLATES patched, plan cache cleared;
# nothing on disk changes). {variant: {template name: (anchor, replacement)}}; every anchor must occur exactly once (else the
# gate row is an error, never a silent no-op). Each has a CPU mirror (metal_order_dqkv mut=variant).
GATE_PATCHES = {
    "pb_unnorm": {AB.TEMPLATE_FAST: ("\n    const float p = precise::exp(sd * NNX_SCALE - ls[qi * @P@_HG + hd]) * rzs[qi * @P@_HG + hd];\n",
                                     "\n    const float p = precise::exp(sd * NNX_SCALE - ls[qi * @P@_HG + hd]);\n"),
                  AB.TEMPLATE_STREAM: ("\n        const float p = precise::exp(sd * NNX_SCALE - lq) * rq;\n",
                                       "\n        const float p = precise::exp(sd * NNX_SCALE - lq);\n")},
    "d_p_noz": {AB.TEMPLATE_FAST: ("\n      dv0 = dc * (1.0f / zs);\n", "\n      dv0 = dc;\n"),
                AB.TEMPLATE_STREAM: ("\n    dv0 = dc * (1.0f / zs);\n", "\n    dv0 = dc;\n")},
    "own_unnorm": {AB.TEMPLATE_FAST: ("\n      const float pn = p_s * rz, dsn = ds_s * rz;\n", "\n      const float pn = p_s, dsn = ds_s;\n"),
                   AB.TEMPLATE_STREAM: ("\n    const float pn = p_s * rz, dsn = ds_s * rz;\n", "\n    const float pn = p_s, dsn = ds_s;\n")},
    "z_no_own": {AB.TEMPLATE_FAST: ("\n      zs += p_s;\n", "\n"), AB.TEMPLATE_STREAM: ("\n    zs += p_s;\n", "\n")},
}
# {variant: (AttnBwdTuning overrides of the mutant, template patch or None, reference emulator: "default" = the default Tuning's
# numerics (the decided reference of the legal overrides), "arm" = the mutant's own Tuning's numerics without the patch)}
GATE_VARIANTS = {"renorm_off": ({"renorm": False}, None, "default"), "dsum_p": ({"dsum": "p"}, None, "default"),
                 "pb_unnorm": ({}, "pb_unnorm", "arm"), "d_p_noz": ({"dsum": "p"}, "d_p_noz", "arm"),
                 "own_unnorm": ({}, "own_unnorm", "arm"), "z_no_own": ({}, "z_no_own", "arm")}
GATE_PATHS = (("default", {}), ("tiled", {"path": "tiled"}))
GATE_CASES = [("P", 3, 22, 1, False), ("odd1", 7, 9, 3, False), ("B", 17, 14, 1, True), ("odd2", 5, 2, 3, False),
              ("bighead64", 8, 20, 2, False), ("small_d", 3, 4, 2, False)]
GATE_GROUPS = ("scores_1e4", "gauss/w1")
CONTRACT_GROUPS = BASE_GROUPS + ILL_GROUPS + EXTRA_GROUPS


class patched_template:
    """Context manager: template `name` patched in this process (anchor must occur exactly once), attn_bwd's plan cache cleared on
    entry and exit, the template reloaded from disk on exit."""

    def __init__(self, name, anchor, new):
        self.name, self.anchor, self.new = name, anchor, new

    def __enter__(self):
        from nnx_tfm.metal import gen as G
        G._TEMPLATES.pop(self.name, None)
        txt = G.template(self.name)
        n = txt.count(self.anchor)
        if n != 1:
            raise RuntimeError(f"gate patch: {self.name}: anchor found {n} times")
        G._TEMPLATES[self.name] = txt.replace(self.anchor, self.new)
        AB._PLANS.clear()
        return self

    def __exit__(self, *exc):
        from nnx_tfm.metal import gen as G
        G._TEMPLATES.pop(self.name, None)
        AB._PLANS.clear()
        return False


def conf(a, e):
    """F9's one max-based normalisation: max|a - e| / max|e| (float64; a non-finite difference -> NaN, never a pass)."""
    d = (a.double() - e.double()).abs()
    num = float(d.max()) if d.numel() else 0.0
    if not bool(torch.isfinite(d).all()):
        return float("nan")
    den = float(e.double().abs().max()) if e.numel() else 0.0
    return num / den if den > 0 else (0.0 if num == 0 else float("inf"))


def emulator(inp_cpu, g, B, C, K, kv, run, t, shape, mut=None):
    """metal_order_dqkv on the given CPU inputs (qkv, lse, o, dO) at Tuning t's lanes_eff / renorm / dsum / sum_block."""
    return metal_order_dqkv(*inp_cpu, g, B, C, K, kv, int(t.lanes_eff(shape)), t.renorm, t.dsum, AB.sum_block_const(run, t), mut=mut)


def _conf_cfg():
    import t16_common as GC          # lazy: GC imports MPS helpers only (no MPS work at import)
    return GC.g2conf_cfg()


def contract_rows(g, B, C, K, kv, group, seed, tun_names=None, gate=False):
    """One draw: per Tuning the g2conf of Metal (on the Metal F2's o / lse) against its own emulator (+ against the default
    emulator, information); with gate, every GATE_VARIANTS x GATE_PATHS mutant: g2conf vs its reference emulator, the CPU-emulated
    effect (mirror vs reference) and the self-check (Metal mutant vs its mirror)."""
    shape, run = shapes(g, B, C, K, kv)
    inp = make_input(g, B, C, K, kv, group, seed)
    qm = inp["qkv"].to(DEV)
    o, lse = fwd_inputs(inp["qkv"], qm, g, B, C, K, kv)
    dev_in = (qm, lse, o, inp["dO"].to(DEV))
    cpu_in = (inp["qkv"], lse.cpu().float(), o.cpu().float(), inp["dO"])
    judged, tau = _conf_cfg()
    t0 = AB.AttnBwdTuning.default_for(shape, run, None)
    emu0 = emulator(cpu_in, g, B, C, K, kv, run, t0, shape)
    base = {"cfg": g["name"], "B": B, "C": C, "K": K, "kv": kv, "group": group, "seed": seed}
    rows = []
    for tname, over, t in tunings_for(g, shape, run, tun_names):
        rec = dict(base, kind="arm", tuning=tname, over=over)
        try:
            path, note = t.choose_path(shape, run)
            if path is None:
                rec.update(ok=True, skipped=f"setting does not fit: {note}")
                rows.append(rec)
                continue
            d = run_metal(dev_in, shape, run, t).cpu()
            e = emulator(cpu_in, g, B, C, K, kv, run, t, shape)
            v = conf(d, e)
            rec.update(path=path, g2conf=v, g2conf_vs_default=conf(d, emu0), bits_equal=bool(torch.equal(d, e)),
                       n_diff=int((d != e).sum()), judged=judged, tau=tau)
            reasons = []
            if judged:
                reasons = ["unjudged:g2conf:tau_unset"] if tau is None else ([] if v <= tau else [f"g2conf:{v:.4g}>tau:{tau:.4g}"])
            rec.update(reasons=reasons, ok=not reasons)
        except Exception as ex:  # noqa: BLE001
            rec.update(ok=False, error=f"{type(ex).__name__}: {ex}", trace=traceback.format_exc()[-1200:])
        rows.append(rec)
    if not gate:
        return rows
    for vname, (vov, patch, refkind) in GATE_VARIANTS.items():
        for pname, pov in GATE_PATHS:
            rec = dict(base, kind="gate", variant=vname, gate_path=pname, ref=refkind)
            try:
                tm = AB.AttnBwdTuning.default_for(shape, run, dict(pov, **vov))
                path, note = tm.choose_path(shape, run)
                if path is None:
                    rec.update(skipped=f"setting does not fit: {note}")
                    rows.append(rec)
                    continue
                tref = AB.AttnBwdTuning.default_for(shape, run, dict(pov)) if refkind == "default" else tm
                eref = emulator(cpu_in, g, B, C, K, kv, run, tref, shape)
                emir = emulator(cpu_in, g, B, C, K, kv, run, tm, shape, mut=patch)
                if patch is None:
                    d = run_metal(dev_in, shape, run, tm).cpu()
                else:
                    tpl = AB.TEMPLATE_FAST if path == "fast" else AB.TEMPLATE_STREAM
                    anchor, new = GATE_PATCHES[patch][tpl]
                    with patched_template(tpl, anchor, new):
                        e_, _ = AB.plan(shape, run, tm)
                        rec["patched_sha256"] = e_.sha256
                        d = run_metal(dev_in, shape, run, tm).cpu()
                    e2_, _ = AB.plan(shape, run, tm)
                    rec["unpatched_sha256"] = e2_.sha256
                    rec["patch_changed_source"] = rec["patched_sha256"] != rec["unpatched_sha256"]
                rec.update(path=path, g2conf=conf(d, eref), effect_cpu=conf(emir, eref), selfcheck=conf(d, emir))
            except Exception as ex:  # noqa: BLE001
                rec.update(error=f"{type(ex).__name__}: {ex}", trace=traceback.format_exc()[-1200:])
            rows.append(rec)
    return rows


# M6-10 (main session 2026-11-10 ~08:10, pre-registered before any round-6 MPS run): the "smallest mutation signal" of F9's 10x
# margin. GATE_MIN_OBSERVABLE: the observable rows a (variant, path) needs, else it is untestable and the gate fails (override:
# gate_verdict(min_observable=) / --gate-min-observable). Fix round 6 part A6 (M6-54): the value is defaults.G2_CONF_MIN_OBSERVABLE
# (4, unchanged); this module name stays for the scripts that read it.
GATE_MIN_OBSERVABLE = R._DF.G2_CONF_MIN_OBSERVABLE


def _fin_or_inf(v):
    """A signal value: non-finite (NaN / +-inf) -> +inf (M6-10: a non-finite Metal-mutant g2conf is the strongest signal)."""
    return v if (v is not None and math.isfinite(v)) else float("inf")


def _lower_median(v):
    """The median used for the signal (pre-registered, M6-10): the LOWER median v[(n - 1) // 2] of the sorted values (for even n
    the smaller of the two middle values: never above the mean-of-middle median, so the margin check is never looser)."""
    v = sorted(v)
    return v[(len(v) - 1) // 2] if v else None


def _quant(v):
    v = sorted(v)
    if not v:
        return None
    return {"n": len(v), "min": v[0], "median": _lower_median(v), "p90": v[min(len(v) - 1, int(0.9 * len(v)))], "max": v[-1]}


def gate_observable(r):
    """M6-10: a gate row is observable iff its CPU-emulated effect (mirror vs reference emulator, conf) is not bit-identical, i.e.
    non-zero, or non-finite (NaN / inf). A row without an effect value (skipped / errored) is not observable."""
    e = r.get("effect_cpu")
    return e is not None and not (e == 0.0)


def gate_verdict(rows, tau, min_observable=None, expected=None):
    """F9 gate on contract rows (kind "arm" = unmutated controls, kind "gate" = mutants) for a frozen tau.
    Teeth (C2 (ii), as coded since part A3): per (variant, path) the gate draws = rows whose CPU-emulated effect >
    defaults.G2_CONF_GATE_EFFECT x tau (a non-finite effect counts); caught = g2conf > tau (NaN caught); ok iff caught on >=
    G2_CONF_GATE_CATCH of them and there is at least one; controls: no arm row with g2conf > tau; every patch changed the source; no
    row errored.
    Signal (C2 (i), M6-10): observable rows = gate_observable; signal of a (variant, path) = the lower median of its Metal-mutant
    g2conf over its observable rows (non-finite = +inf); < min_observable (GATE_MIN_OBSERVABLE) observable rows -> untestable;
    S_min = the smallest signal over all (variant, path); margin_ok = tau <= S_min / defaults.G2_CONF_TAU_MARGIN. expected: the
    (variant, path) keys that must be present (default every GATE_VARIANTS x GATE_PATHS pair; a missing pair is untestable).
    ok = teeth ok AND no untestable pair (margin_ok is reported next to it: the C2 enablement needs both, main session at B6).
    Information (M6-10): the row-level minimum over observable rows, per-group quantiles, selfcheck maxima, the g2conf maxima per
    PATH of the unmutated arms. tau None -> ok False ("tau_unset"); the signal part is still computed (it does not use tau)."""
    DF = R._DF
    mo = GATE_MIN_OBSERVABLE if min_observable is None else int(min_observable)
    exp = [f"{v}@{p}" for v in GATE_VARIANTS for p, _ in GATE_PATHS] if expected is None else list(expected)
    res = {"tau": tau, "per": {}, "controls_caught": [], "errors": [], "ok": False}
    # ---- signal (independent of tau)
    sig = {}
    for r in rows:
        if r.get("kind") != "gate" or r.get("error") or r.get("g2conf") is None:
            continue
        k = f"{r['variant']}@{r['gate_path']}"
        s = sig.setdefault(k, {"n_rows": 0, "n_observable": 0, "values": [], "rows_min": None, "by_group": {}})
        s["n_rows"] += 1
        if not gate_observable(r):
            continue
        v = _fin_or_inf(r["g2conf"])
        s["n_observable"] += 1
        s["values"].append(v)
        s["by_group"].setdefault(r.get("group"), []).append(v)
        if s["rows_min"] is None or v < s["rows_min"]["g2conf"]:
            s["rows_min"] = {"g2conf": v, **{kk: r.get(kk) for kk in ("cfg", "B", "group", "seed", "effect_cpu")}}
    per_sig, untestable = {}, []
    for k in sorted(set(exp) | set(sig)):
        s = sig.get(k, {"n_rows": 0, "n_observable": 0, "values": [], "rows_min": None, "by_group": {}})
        unt = s["n_observable"] < mo
        if unt:
            untestable.append(k)
        per_sig[k] = {"n_rows": s["n_rows"], "n_observable": s["n_observable"], "untestable": unt,
                      "signal": None if unt else _lower_median(s["values"]), "row_min": s["rows_min"],
                      "group_q": {g: _quant(v) for g, v in s["by_group"].items()}}
    sigs = [(p["signal"], k) for k, p in per_sig.items() if p["signal"] is not None]
    s_min, s_key = min(sigs) if sigs else (None, None)
    allv = [(p["row_min"]["g2conf"], k) for k, p in per_sig.items() if p["row_min"] is not None]
    allg = {}
    for p in per_sig.values():
        for g, q in p["group_q"].items():
            if q is not None:
                allg.setdefault(g, []).append(q["min"])
    margin = float(DF.G2_CONF_TAU_MARGIN)
    res["signal"] = {"per_pair": per_sig, "min_observable": mo, "expected_pairs": exp, "untestable": untestable, "S_min": s_min,
                     "S_min_pair": s_key, "margin": margin, "tau_max": None if s_min is None else s_min / margin,
                     "margin_ok": bool(tau is not None and s_min is not None and not untestable and tau <= s_min / margin),
                     "median_rule": "lower median v[(n - 1) // 2] over observable rows; non-finite g2conf = +inf"}
    # ---- information (M6-10)
    arm_max = {}
    for r in rows:
        if r.get("kind") == "arm" and r.get("g2conf") is not None:
            pth = str(r.get("path"))
            v = _fin_or_inf(r["g2conf"])
            if pth not in arm_max or v > arm_max[pth]["g2conf"]:
                arm_max[pth] = {"g2conf": v, **{kk: r.get(kk) for kk in ("cfg", "B", "group", "tuning", "seed")}}
    res["info"] = {"row_min_observable": min(allv) if allv else None, "per_group_min_over_pairs": {g: min(v) for g, v in allg.items()},
                   "arm_g2conf_max_per_path": arm_max}
    if tau is None:
        res["reason"] = "tau_unset"
    for r in rows:
        if r.get("error"):
            res["errors"].append({k: r.get(k) for k in ("cfg", "B", "group", "kind", "tuning", "variant", "gate_path", "error")})
        if tau is not None and r.get("kind") == "arm" and r.get("g2conf") is not None and not (r["g2conf"] <= tau):
            res["controls_caught"].append({k: r.get(k) for k in ("cfg", "B", "group", "tuning", "g2conf")})
    ok = not res["controls_caught"] and not res["errors"]
    sc_all = 0.0
    for r in rows:
        if r.get("kind") != "gate" or r.get("g2conf") is None:
            continue
        k = f"{r['variant']}@{r['gate_path']}"
        p = res["per"].setdefault(k, {"n": 0, "gate_draws": 0, "caught": 0, "signals": [], "gate_signals": [],
                                      "patch_unchanged": 0, "selfcheck_max": 0.0})
        p["n"] += 1
        p["signals"].append(r["g2conf"])
        if r.get("patch_changed_source") is False:
            p["patch_unchanged"] += 1
        sc = r.get("selfcheck")
        if sc is not None and not (sc <= p["selfcheck_max"]):
            p["selfcheck_max"] = sc
        if sc is not None and not (sc <= sc_all):
            sc_all = sc
        if tau is not None and not (r["effect_cpu"] <= DF.G2_CONF_GATE_EFFECT * tau):   # a NaN / inf effect is a visible mutant
            p["gate_draws"] += 1
            p["gate_signals"].append(r["g2conf"])
            p["caught"] += int(not (r["g2conf"] <= tau))
    res["info"]["selfcheck_max"] = sc_all
    for k, p in res["per"].items():
        def q(v):
            v = sorted(v)
            return {"min": v[0], "median": v[(len(v) - 1) // 2], "max": v[-1]} if v else None
        p["signal_q"], p["gate_signal_q"] = q(p.pop("signals")), q(p.pop("gate_signals"))
        p["share"] = p["caught"] / p["gate_draws"] if p["gate_draws"] else None
        p["ok"] = bool(p["gate_draws"]) and p["share"] >= DF.G2_CONF_GATE_CATCH and not p["patch_unchanged"]
        ok = ok and p["ok"]
    res["teeth_ok"] = bool(tau is not None and ok and res["per"])
    res["ok"] = bool(res["teeth_ok"] and not untestable)
    res["enable_c2_i_ii"] = bool(res["ok"] and res["signal"]["margin_ok"])
    return res


def part_contract(args, out):
    """F9: g2conf of every case x group x Tuning (args.configs / groups / tunings; seeds case_seed(base = args.seed_base)) and,
    with --gate, the mutation gate on GATE_CASES x GATE_GROUPS x args.gate_draws draws. Report-only unless G2_CONF_JUDGED."""
    rows = []
    base = args.seed_base
    groups = args.groups or list(CONTRACT_GROUPS)
    for g, B, C, K, kv in grid_cases(args.configs, args.max_b, args.min_b):
        for group in groups:
            rows += contract_rows(g, B, C, K, kv, group, case_seed(g["name"], B, C, K, kv, group, base=base),
                                  args.tunings or "all")
            print(f"CONTRACT {g['name']} B{B} C{C} K{K} kv{int(kv)} {group}: "
                  f"max g2conf {max([r.get('g2conf') or 0.0 for r in rows[-40:]], default=0.0):.3g}", flush=True)
    if args.gate:
        for name, B, C, K, kv in GATE_CASES:
            g = CFGS[name]
            for group in (args.groups or list(GATE_GROUPS)):
                for i in range(args.gate_draws):
                    sd = case_seed(name, B, C, K, kv, group, base=base, extra=f"#gate{i}")
                    rows += contract_rows(g, B, C, K, kv, group, sd, ["default", "tiled"], gate=True)
                    print(f"GATE {name} B{B} {group} draw {i} done", flush=True)
    judged, tau = _conf_cfg()
    arm = [r for r in rows if r.get("kind") == "arm"]
    ok = all(r.get("ok", False) for r in arm) and not any(r.get("error") for r in rows)
    amax = [_fin_or_inf(r["g2conf"]) for r in arm if r.get("g2conf") is not None]
    gv = gate_verdict(rows, tau, min_observable=args.gate_min_observable) if args.gate else None
    # reporting (M6-10): the calibration maximum (F9: tau = G2_CONF_TAU_MARGIN x the largest value on the disjoint calibration
    # draws, frozen by part B3 -- information here, nothing is frozen by this part) and the gate's signal / margin / teeth fields
    out["contract"] = {"rows": rows, "n": len(rows), "seed_base": base, "judged": judged, "tau": tau,
                       "max_g2conf": max([r["g2conf"] for r in arm if r.get("g2conf") is not None], default=None),
                       "max_g2conf_nonfinite_as_inf": max(amax, default=None),
                       "tau_from_this_run": (R._DF.G2_CONF_TAU_MARGIN * max(amax)) if amax else None,
                       "arm_g2conf_max_per_path": gate_verdict(arm, None)["info"]["arm_g2conf_max_per_path"] if arm else {},
                       "gate_verdict": gv, "gate_ok": None if gv is None else gv["ok"],
                       "gate_enable_c2_i_ii": None if gv is None else gv["enable_c2_i_ii"], "ok": ok}
    if gv is not None:
        sg = gv["signal"]
        print(f"GATE VERDICT tau {tau} ok={gv['ok']} teeth_ok={gv['teeth_ok']} S_min {sg['S_min']} ({sg['S_min_pair']}) "
              f"tau_max {sg['tau_max']} margin_ok={sg['margin_ok']} untestable {sg['untestable']}", flush=True)
    return ok


PARTS = {"contract": part_contract, "renorm": part_renorm, "grid": part_grid, "mut": part_mut, "det": part_det, "nan": part_nan, "tgmem": part_tgmem}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="grid,mut,det,nan,tgmem")
    ap.add_argument("--configs", default=",".join(g["name"] for g in TC.GRID if g["name"] not in ("large",)) + ",large,bigC,Hbig")
    ap.add_argument("--max-b", type=int, default=0)
    ap.add_argument("--min-b", type=int, default=0)
    ap.add_argument("--groups", default="")
    ap.add_argument("--tunings", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fwd", default="metal", choices=("blocked", "metal"))
    ap.add_argument("--gate", action="store_true", help="contract: also the F9 mutation gate")
    ap.add_argument("--gate-draws", type=int, default=R._DF.G2_CONF_GATE_DRAWS, help="contract --gate: draws per GATE_CASES x group")
    ap.add_argument("--gate-min-observable", type=int, default=GATE_MIN_OBSERVABLE,
                    help="contract --gate: observable rows a (variant, path) needs (M6-10; else untestable -> the gate fails)")
    ap.add_argument("--seed-base", type=int, default=CASE_SEED_BASE,
                    help="contract: case_seed base (calibration: defaults.G2_CONF_CALIB_SEED_BASE)")
    ap.add_argument("--blocked-c-max", default="", help="override defaults.ATTN_BLOCKED_C_MAX: impl=N|none,... (M6-63)")
    a = ap.parse_args()
    if a.blocked_c_max:
        BLOCKED_C_MAX.clear()
        BLOCKED_C_MAX.update(parse_c_max(a.blocked_c_max))
    a.configs = [c for c in a.configs.split(",") if c]
    a.groups = [x for x in a.groups.split(",") if x]
    a.tunings = [x for x in a.tunings.split(",") if x]
    FWD_SRC[0] = a.fwd
    out = {"argv": sys.argv[1:], "start": time.strftime("%Y-%m-%d %H:%M:%S"), "load": os.getloadavg(),
           "torch": torch.__version__, **TC.judging_env(),       # fix round 6 part A6 (M6-52 (b)): the header's judging_env
           "blocked_c_max": dict(BLOCKED_C_MAX)}                 # B1b (M6-63): the cap in force (default or --blocked-c-max)
    ok = True
    t0 = time.time()
    for p in a.part.split(","):
        res = PARTS[p](a, out)
        out[f"ok_{p}"] = res
        ok = ok and res
    out["ok"] = ok
    out["seconds"] = time.time() - t0
    out["load_end"] = os.getloadavg()
    fn = os.path.join(TC.OUT, f"t16_attn_bwd_unit{'_' + a.tag if a.tag else ''}.json")
    PT.write_json(fn, out, default=str)   # scrubbed
    print(f"ok={ok} seconds={out['seconds']:.1f} wrote {fn}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
