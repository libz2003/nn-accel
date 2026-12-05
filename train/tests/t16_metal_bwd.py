"""T16 (DESIGN-metal.md §5, §7, §8.3), the Metal block backward: gradient rule teeth, T16a-f. Needs MPS for everything but
--part teeth's candidate (run each process through runs/metal-tfm/gpulock.py). The gradient rule is t16_common's ("g1").

Parts (--part, comma list):
  teeth     the rule's teeth BEFORE the kernels exist (CPU candidate = t16_common.mock_candidate: blocked forward k_block 16 +
            reference.block_backward, not a baseline): per TEETH case x group (TC teeth groups + gauss+dyc) x recipe (expose =
            the candidate exposes du / dxmid / do / dqkv; coarse = it does not, the Metal autograd path) the control (must pass)
            and every contract mutation (must fail unless it changes no output bit = no-op, listed); plus the near-bound
            variants (the mutation's term x f32(1 + k 2^-23)): the smallest k in SWEEP_K caught (bisection, assumes monotone;
            every evaluated k recorded).
  grid      T16a: dx + the 12 parameter gradients (+ exposed stage outputs) on the §8.2 grid (TC.cases) x groups (gauss/w1,
            wiz/w3, gauss/w1+dyc [dy with a large common component], TC.specials_for(ci): every ILL_CONDITIONED group + 2
            rotating) x Tuning (default = wgrad kernel, mm, min, alt, tiled, kvar / kvar2 / tiled_kvar = wgrad kernel variants;
            specials: default, mm, tiled); NaN group: other
            samples' dx within the rule, NaN classes as the reference; debug.nan_fill run (default / tiled): every gradient
            element written. --candidate mock runs the harness on the mock (one Tuning).
  mutation  T16f: every contract mutation (debug.mutation) must make T16a fail on some case, on the default and the tiled path,
            each wgrad.mode (MUT_CASES x MUT_GROUPS). --candidate mock: the reference mutations (harness check).
  opcheck   T16b: torch.library.opcheck (all default tests incl. test_aot_dispatch_dynamic) on block_fwd_train, block_fwd_infer,
            block_bwd for P, odd1, ragged, large; saved outputs requires_grad False; the backward receives None for every saved
            output (the registered backward is wrapped in this process).
  gate      T16c: G1's du == qsilu's Metal qswiglu_bwd(u, dhid) bit for bit (debug.dhid), every non-subnormal position; fix
            round 4 (D1): relu du == where(u > 0, dhid, +0) bit for bit at every position from Metal's own u / dhid (exact zeros,
            NaN u), default and tiled path; contract mutation relu_der_ge (derivative 1 at u >= 0) caught (part_gate_relu).
  determinism T16d: forward + every gradient bit-identical over two runs and after ~50 ms of other GPU work (default, tiled,
            wgrad kernel); mmrepro: torch.mm bit-reproducibility of the four §5.2 weight-gradient shapes per config (reported).
  compile   T16e: L = 2 TfmModel (metal) under torch.compile(fullgraph=True, dynamic=False), recompile limit 1 (fit's
            settings): 3 steps, an eager no_grad call at another B between steps 2 and 3; 1 graph, 0 graph breaks, 0
            recompiles; gradients within the rule of the eager Metal model's (baseline) against the float64 model; plus a
            fit.Trainer compile=True short run with validation: 0 recompiles, 0 graph breaks.
  verdict   aggregate verdict of the teeth outputs of a suite run (--verdict-tag TAG): every TEETH case present, controls never
            caught, every non-no-op mutation caught everywhere, near-bound smallest k found for every (mutation, group) in
            at least one case; exit != 0 when not ok.
API (B1-B4, assumed until the core interface lands; reconcile here): B1 the backward is reached by autograd through
nnx_tfm.metal.block_forward(saved=True) (block_fwd_train's register_autograd -> block_bwd); B2 torch.ops.nnx_tfm_metal.block_bwd
exists, its arguments are matched by schema name (dy, x, the §5.4 saved names, the 12 weight names, B, C, K, key, kv_only);
B3 (seen 2026-11-08 06:4x) nnx_tfm.metal.block_backward(dy, x, params, saved, shape, run, tuning, kv_only) -> dict GRADS + du,
dxmid, do, dqkv, dhid (grid Tunings "@f": the expose recipe, bit-checked against autograd); with debug.dhid the latest backward
of a plan key also leaves {dhid, du, u} in nnx_tfm.metal.ops.DEBUG_DHID[key] (the autograd path then exposes du); B4 Tuning fields wgrad.mode (mm | kernel), debug.mutation (contract names), debug.dhid.
Output: ../common/tests/out/t16_metal_bwd_<parts>[_<tag>].json. Exit 0 pass, 1 fail, 3 needs-impl (the backward API is missing)."""

import argparse
import copy
import inspect
import json
import os
import sys
import time
import traceback

import torch

import t15_common as TC
import t16_common as GC
import t15_api as API

sys.path.insert(0, os.path.join(TC.HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (scrubbed result writes, skip records)
sys.path.insert(0, os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402

torch.set_num_threads(4)
R = GC.R
MPS = GC.MPS
NEEDS_IMPL = []

TEETH_CASES = [("P", 3, 22, 1, False), ("odd1", 7, 9, 3, False), ("ragged", 9, 37, 5, False), ("gate", 64, 13, 8, False),
               ("B", 17, 14, 1, True), ("odd3", 33, 31, 2, False), ("B", 1, 14, 1, True)]
# fix round 4 (D2): + scale_1e-3 (torch_mps no longer counts there or in const_rows; the teeth and the mutation part cover every
# group whose baselines changed); appended, so the seeds of the other groups are unchanged
TEETH_GROUPS = ("gauss", "gauss+dyc", "const_rows", "offset_1e2", "offset_1e4", "outlier", "scores_1e4", "scale_1e-3")
WELL = ("gauss", "gauss+dyc", "const_rows", "scale_1e-3")
SWEEP_K = (1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304)
RECIPES = ("expose", "coarse")
MUT_CASES = [("P", 3, 22, 1, False), ("odd1", 7, 9, 3, False), ("ragged", 9, 37, 5, False), ("B", 17, 14, 1, True),
             ("odd3", 33, 31, 2, False)]
MUT_GROUPS = ("gauss", "const_rows", "offset_1e4", "scale_1e-3")        # fix round 4 (D2): + scale_1e-3 (appended)
WGRAD_MODES = ("mm", "kernel")
# --wgrad-modes: the weight-gradient modes this run covers (default both). Step 2-wgrad: the grouped wgrad kernel is built and is
# the default (wgrad.mode = kernel, colsum.mode = in_wgrad); the torch.mm reference arm is {"wgrad.mode": "mm"}. Every arm of a
# mode not run is listed in the output ("wgrad_modes_not_run"), never counted as passed.
WGRAD_SEL = list(WGRAD_MODES)
DEFAULT_WGRAD_MODE = "kernel"
# kernel variants beyond the defaults (step 2-wgrad): x~ / hid computed on load (save.* = recompute) + ksplit 1 (direct fragment
# stores) + tiles 16 x 24 + short, lengthened segments (rows 64, at most 3 segments), 1-D sums inside the kernel; and G1 / G3
# writing x~ / hid for the kernel (on-load off) + the colsum dispatches + simdgroup stores. (wgrad.bias = ones is refused by
# validate: deviation 74 c; the w3 suite's gate64 +dyc kvar record with ones is why.)
KVAR = {"save.ln_out": "recompute", "save.hid": "recompute", "wgrad.ksplit": 1, "wgrad.sg": 2,
        "wgrad.tile_o": 16, "wgrad.tile_i": 24, "wgrad.rows": 64, "wgrad.segs": 3, "_fit": True}
KVAR2 = {"save.ln_out": "recompute", "save.hid": "recompute", "wgrad.ln_on_load": False, "wgrad.hid_on_load": False,
         "colsum.mode": "two_dispatch", "frag_store": "simd", "_fit": True}


def _wgrad_arm_ok(ov):
    """False for an arm (Tuning override dict) whose wgrad.mode is outside WGRAD_SEL."""
    return ov.get("wgrad.mode", DEFAULT_WGRAD_MODE) in WGRAD_SEL


def out_path(parts, tag):
    return os.path.join(TC.OUT, f"t16_metal_bwd_{'_'.join(parts)}{('_' + tag) if tag else ''}.json")


# ------------------------------------------------------------------------------------------------ Metal candidate (B1-B4)
def metal():
    M = API.metal()
    API.need(M, "BlockShape", "RunShape", "Tuning", "check", "block_forward")
    return M


def make_tuning(M, shape, run, ov):
    ov = dict(ov or {})
    if ov.pop("_fit", False):
        return M.Tuning.default_for(shape, run, overrides=ov)
    return API.tuning(M, shape, run, ov)


def metal_candidate(M, g, B, C, K, kv, ov, via="autograd"):
    """-> (cand_fn(x, p, dy) -> dict (CPU: y, the saved tensors, GRADS, exposed INTER / dhid), tuning, (ok, reason, path)).
    via "autograd": the production path (block_fwd_train's autograd -> block_bwd; B1); "functional": nnx_tfm.metal.
    block_backward(dy, x, params, saved, shape, run, tuning, kv_only) (B3), which also returns du, dxmid, do, dqkv (the
    expose recipe) -- the same code as the op (core part), checked bit for bit against the autograd path by part grid."""
    shape = API.block_shape(M, g)
    run = API.run_shape(M, B, C, K)
    t = make_tuning(M, shape, run, ov)
    chk = API.check(M, shape, run, t)
    want_dhid = bool(API.tuning_dict(t).get("debug.dhid"))
    key = M.plan_key(shape, run, t) if (want_dhid and chk[0]) else None

    def cand(x, p, dy):
        xm = x.float().to(MPS).requires_grad_(True)
        pm = {k: (v.float().to(MPS).requires_grad_(True) if v is not None else None) for k, v in p.items()}
        dym = dy.float().to(MPS)
        out = {}
        if via == "functional":
            with torch.no_grad():
                pd = {k: (v.detach() if v is not None else None) for k, v in pm.items()}
                y, saved = API.block_forward(M, xm.detach(), pd, shape, run, t, kv_only=kv)
                r = M.block_backward(dym, xm.detach(), pd, saved, shape, run, t, kv_only=kv)
            out.update({k: GC._cpu(v) for k, v in r.items() if k in GC.GRADS + GC.INTER + ("dhid",) and v is not None})
            out["y"] = GC._cpu(y)
            out.update({k: GC._cpu(v) for k, v in saved.items() if torch.is_tensor(v)})
            GC.sync()
            return out
        with torch.enable_grad():     # B1: autograd through the training op (block_fwd_train -> block_bwd)
            y, saved = API.block_forward(M, xm, pm, shape, run, t, kv_only=kv)
            y.backward(dym)
        out["dx"] = GC._cpu(xm.grad)
        for n in R.PARAM_NAMES:
            out["d" + n] = GC._cpu(pm[n].grad) if pm[n] is not None else None
        if want_dhid:                 # B3: debug.dhid -> ops.DEBUG_DHID[key] = {dhid, du, u} of the latest backward
            from nnx_tfm.metal import ops as OP
            dd = OP.DEBUG_DHID.get(key)
            if dd is None:
                raise API.ApiMissing("debug.dhid: ops.DEBUG_DHID has no entry for the plan key")
            out["dhid"], out["du"], out["_u_bwd"] = GC._cpu(dd["dhid"]), GC._cpu(dd["du"]), GC._cpu(dd["u"])
        out["y"] = GC._cpu(y)
        out.update({k: GC._cpu(v) for k, v in saved.items() if torch.is_tensor(v)})
        GC.sync()
        return out
    return cand, t, chk


def bwd_api_status():
    """Which backward interface exists now (reported in every output)."""
    st = {}
    try:
        M = API.metal()
        st["block_backward"] = hasattr(M, "block_backward")
    except API.ApiMissing as e:
        return {"error": str(e)}
    try:
        from nnx_tfm.metal import ops as _OP  # noqa: F401  (registers the ops)
    except Exception as e:  # noqa: BLE001
        st["ops_import"] = repr(e)[:200]
    st["op_block_bwd"] = hasattr(torch.ops.nnx_tfm_metal, "block_bwd")
    try:
        from nnx_tfm.metal import ops as OP
        src = inspect.getsource(OP._backward)
        st["ops_backward_raises_not_implemented"] = "NotImplementedError" in src
        st["placeholder_in_ops"] = "PLACEHOLDER" in inspect.getsource(OP)
    except Exception as e:  # noqa: BLE001
        st["ops_error"] = repr(e)[:200]
    return st


# ------------------------------------------------------------------------------------------------ teeth (CPU candidate)
def _bits_same(a, b):
    keys = [k for k in GC.GRADS + GC.INTER if a.get(k) is not None]
    return all(b.get(k) is not None and torch.equal(a[k], b[k]) for k in keys)


def _effect(a, b):
    """Largest max|a - b| / rms(b) over the gradients and stage outputs (the size of a mutation's effect)."""
    e = 0.0
    for k in GC.GRADS + GC.INTER:
        if a.get(k) is None or b.get(k) is None:
            continue
        r = float(b[k].double().pow(2).mean().sqrt()) or 1.0
        d = (a[k].double() - b[k].double()).abs()
        d = d[torch.isfinite(d)]
        if d.numel():
            e = max(e, float(d.max()) / r)
    return e


def teeth_case(name, B, C, K, kv, groups, ci):
    g = TC.GRID_BY_NAME[name]
    gated = g["ffn"] != "relu"
    rows = []
    for gi, bg in enumerate(groups):
        seed = (6000 + ci) * 64 + gi
        t0 = time.time()
        x, p, info, dy = GC.draw_case(g, B, C, K, kv, bg, seed)
        Rf, base = GC.reference_set(g, B, C, K, kv, x, p, bg, dy)
        pool = GC.Pool(g, B, C, K, kv, bg, seed)
        def judge(recipe, mut=None, near=None, stop=True):
            cf = GC.mock_candidate(g, B, C, K, kv, mutation=mut, near=near, expose=recipe == "expose")
            c = cf(x, p, dy)
            avail = tuple(n for n in GC.INTER if n in c)
            fails, met = GC.compare(c, Rf, base, bg, extra=pool.runner(cf), avail=avail, stop_on_fail=stop)
            return c, fails, met
        c0 = {}
        for recipe in RECIPES:
            c0[recipe], f0, m0 = judge(recipe, None, stop=False)
            rows.append({"case": f"{name}{B}", "group": bg, "recipe": recipe, "mutation": "control", "caught": bool(f0),
                         "fails": f0[:8], "worst": GC.worst_ratio(m0), "widen": TC.widen_scan(m0)})
        for mu in R.BWD_MUTATIONS:      # mutation outer, recipe inner: the candidate outputs are shared, then dropped
            for recipe in RECIPES:
                if mu == "gate_bwd_swap_ac" and not gated:
                    rows.append({"case": f"{name}{B}", "group": bg, "recipe": recipe, "mutation": mu, "na": "relu (no c half)"})
                    continue
                c1, f1, m1 = judge(recipe, mu)
                rec = {"case": f"{name}{B}", "group": bg, "recipe": recipe, "mutation": mu, "caught": bool(f1),
                       "noop": _bits_same(c1, c0[recipe]), "effect": _effect(c1, c0[recipe]), "fails": f1[:6],
                       "worst": GC.worst_ratio(m1), "widen": TC.widen_scan(m1)}
                # near-bound: smallest k of SWEEP_K caught, by bisection (assumes monotone in k; every evaluated k recorded)
                cache = {}

                def caught_at(k):
                    if k not in cache:
                        cache[k] = bool(judge(recipe, None, (mu, k))[1])
                    return cache[k]
                if not caught_at(SWEEP_K[-1]):
                    rec["near_k"] = None
                else:
                    lo, hi = -1, len(SWEEP_K) - 1
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        if caught_at(SWEEP_K[mid]):
                            hi = mid
                        else:
                            lo = mid
                    rec["near_k"] = SWEEP_K[hi]
                rec["near_evaluated"] = {str(k): v for k, v in sorted(cache.items())}
                rows.append(rec)
            GC.mock_cache_clear(keep_control=True)
        rows.append({"case": f"{name}{B}", "group": bg, "seconds": round(time.time() - t0, 1), "timing": True})
        del Rf, base, pool
        GC.mock_cache_clear()
        GC.free_mps()
    return rows


def part_teeth(case_sel, groups_sel):
    torch.set_num_threads(1)          # the mock's small CPU ops: 1 thread is faster (step2/tests: ragged9 gauss 25 s -> 17 s)
    rows = []
    groups = [gname for gname in TEETH_GROUPS if not groups_sel or gname in groups_sel]
    for ci, (name, B, C, K, kv) in enumerate(TEETH_CASES):
        if case_sel and f"{name}{B}" not in case_sel:
            continue
        rows += teeth_case(name, B, C, K, kv, groups, ci)
    return {"ok": teeth_verdict(rows, partial=True)["ok"], "rows": rows, "verdict": teeth_verdict(rows, partial=True)}


def teeth_verdict(rows, partial=False):
    """Controls never caught; every mutation that changes an output bit caught; the near-bound k found per (mutation, group,
    recipe) in at least one case (partial=True: no completeness checks)."""
    bad = []
    rr = [r for r in rows if not r.get("timing") and "na" not in r]
    ill_missed = []
    for r in rr:
        if r["mutation"] == "control" and r["caught"]:
            bad.append(f"control caught: {r['case']} {r['group']} {r['recipe']} {r['fails']}")
        if r["mutation"] != "control" and not r["caught"] and not r.get("noop"):
            if r["group"] in WELL:
                bad.append(f"missed: {r['mutation']} {r['case']} {r['group']} {r['recipe']}")
            else:
                ill_missed.append(f"{r['mutation']} {r['case']} {r['group']} {r['recipe']} effect {r.get('effect', 0):.2e}")
    # ill-conditioned groups (as T15f): each mutation caught in >= 1 case per (group, recipe); single misses are listed
    for mu in R.BWD_MUTATIONS:
        for gname in sorted({r["group"] for r in rr if r["group"] not in WELL}):
            for rc in RECIPES:
                sub = [r for r in rr if r["mutation"] == mu and r["group"] == gname and r["recipe"] == rc and not r.get("noop")]
                if sub and not any(r["caught"] for r in sub) and not partial:
                    bad.append(f"never caught in an ill-conditioned group: {mu} {gname} {rc}")
    noops = sorted({(r["mutation"], r["case"], r["group"]) for r in rr if r.get("noop")})
    if not partial:
        cases = {f"{n}{B}" for n, B, *_ in TEETH_CASES}
        have = {r["case"] for r in rr}
        if cases - have:
            bad.append(f"missing cases {sorted(cases - have)}")
        for mu in R.BWD_MUTATIONS:
            for gname in TEETH_GROUPS:
                for rc in RECIPES:
                    ks = [r.get("near_k") for r in rr if r["mutation"] == mu and r["group"] == gname and r["recipe"] == rc]
                    if ks and not any(k is not None for k in ks):
                        bad.append(f"near-bound never caught: {mu} {gname} {rc}")
    # smallest k per (mutation, group, recipe): min over cases and max over cases
    table = {}
    for r in rr:
        if r["mutation"] == "control":
            continue
        key = f"{r['mutation']}|{r['group']}|{r['recipe']}"
        table.setdefault(key, []).append(r.get("near_k"))
    summ = {k: {"min": min([x for x in v if x is not None], default=None),
                "max": (None if any(x is None for x in v) else max(v)), "per_case": v} for k, v in table.items()}
    return {"ok": not bad, "bad": bad, "noops": noops, "ill_missed": ill_missed, "near_k": summ}


# ------------------------------------------------------------------------------------------------ grid (T16a)
# step 2 fix (verify F1): outputs come from torch.empty, and the MPS caching allocator can hand back a block that still holds the
# previous correct run's values, so a skipped write is invisible without debug.nan_fill. Every arm except ONE production arm per
# path (default, tiled) runs with debug.nan_fill (NaN-filled outputs and work buffers) and the every-element-written check
# (_unwritten: a non-finite gradient element where R is finite). The default / tiled production arms keep the plain allocation
# (their nan_fill twins are the "+nan_fill" records).
NF = {"debug.nan_fill": True}
# verify F6: fp_contract = fast (accepted by validate for relu / swiglu, frozen for the tuner), alone and with save.* = recompute
FPFAST_FFN = ("relu", "swiglu")


# fix round 2 (recheck R2): in the ill-conditioned special groups (GC.ill) also the non-production arms min and alt and one
# save.* = recompute + on-load arm (kvar; tiled_kvar in ILL_TILED_KVAR_GROUPS), all with nan_fill (F1), and fpfast_recomp@f for
# one relu and one swiglu grid config (ILL_FPFAST_CASES). The large-B chunks of run_t16.sh select their arms with --tunings.
ILL_TILED_KVAR_GROUPS = ("offset_1e3", "outlier")
ILL_FPFAST_CASES = ("odd1", "odd2")      # relu, swiglu


def tunings_bwd(g, C, K, special, group=None):
    ts = [("default", {}), ("mm", dict(NF, **{"wgrad.mode": "mm"})), ("tiled", {"path": "tiled"}),
          ("dhid", dict(NF, **{"debug.dhid": True})),   # debug.dhid exposes G1's du (judged as a stage output, stage-locally in ill groups)
          ("default@f", dict(NF)), ("tiled@f", dict(NF, path="tiled"))]   # B3 functional block_backward: du, dxmid, do, dqkv judged too
    if not special:
        named = dict(TC.tunings(g, C, K))
        ts += [("min", dict(named["min"], **NF)), ("alt", dict(named["alt"], **NF)),
               ("tiled_mm", dict(NF, **{"path": "tiled", "wgrad.mode": "mm"})),
               ("kvar", dict(KVAR, **NF)), ("kvar2", dict(KVAR2, **NF)), ("tiled_kvar", dict(KVAR, path="tiled", **NF))]
        if g["ffn"] in FPFAST_FFN:
            ts += [("fpfast", dict(NF, fp_contract="fast")),
                   ("fpfast_recomp@f", dict(NF, fp_contract="fast", _fit=True, **{"save.ln_out": "recompute", "save.hid": "recompute"}))]
    elif group is not None and GC.ill(group):
        named = dict(TC.tunings(g, C, K))
        ts += [("min", dict(named["min"], **NF)), ("alt", dict(named["alt"], **NF))]
        if GC.split_group(group)[0] in ILL_TILED_KVAR_GROUPS:
            ts += [("tiled_kvar", dict(KVAR, path="tiled", **NF))]
        else:
            ts += [("kvar", dict(KVAR, **NF))]
        if g["name"] in ILL_FPFAST_CASES and g["ffn"] in FPFAST_FFN:
            ts += [("fpfast_recomp@f", dict(NF, fp_contract="fast", _fit=True, **{"save.ln_out": "recompute",
                                                                                "save.hid": "recompute"}))]
    if STRICT_ILL and special:    # F3 (suite default since fix round 2): every arm also judged with the expose recipe (@f)
        ts += [("mm@f", dict(NF, **{"wgrad.mode": "mm"}))]
    return [t_ for t_ in ts if _wgrad_arm_ok(t_[1])]


STRICT_ILL = []          # F3 (suite default since fix round 2; --no-strict-ill = the old rule): t16_common.STRICT_LN, tunings_bwd


def _unwritten(c, Rf):
    """{name: count} of non-finite candidate elements where R is finite (debug.nan_fill arms: an element never written)."""
    out = {}
    for k in GC.GRADS + GC.INTER:
        t, r = c.get(k), Rf.get(k)
        if not torch.is_tensor(t) or not torch.is_tensor(r) or t.shape != r.shape or not t.numel():
            continue
        n = int((~torch.isfinite(t) & torch.isfinite(r)).sum())
        if n:
            out[k] = n
    return out


def _refs_for(cache, ov, g, B, C, K, kv, x, p, bg, dy, seed):
    """Fix round 5 part C (E3-c (a+) item 4): (Rf, base, pool) whose blocked baselines follow the arm's bwd_attn.renorm /
    bwd_attn.dsum, and (deviation 98) its forward / backward attention dot lanes (GC.attn_opts(ov, case): the override, else the
    default); built once per key and kept in cache. Fix round 6, F11 (C7): blocked_mps also follows the arm's wgrad.mode in the
    ill-conditioned groups (GC.attn_opts group=bg; the kernel arms' key is unchanged)."""
    a = GC.attn_opts(ov, g, B, C, K, kv, group=bg)
    k = GC.attn_key(a)
    if k not in cache:
        Rf, base = GC.reference_set(g, B, C, K, kv, x, p, bg, dy, attn=a)
        cache[k] = (Rf, base, GC.Pool(g, B, C, K, kv, bg, seed, attn=a))
    return cache[k]


def part_grid(names, max_b, min_b, groups_sel, candidate, tunings_sel, cases_override=None, groups_of=None, arms_of=None):
    """cases_override [(g, B, C, K, kv, ci)], groups_of(ci) -> group list, arms_of(g, C, K, special) -> arms: part limits."""
    M = metal() if candidate == "metal" else None
    recs, ok = [], True
    gsel = [x for x in groups_sel.split(",") if x]
    cl = cases_override if cases_override is not None else [c_ + (TC.case_index(*c_),) for c_ in TC.cases(names, max_b)]
    for g, B, C, K, kv, ci in cl:
        if min_b and B < min_b:
            continue
        groups = groups_of(ci) if groups_of else ["gauss/w1", "wiz/w3", "gauss/w1+dyc"] + TC.specials_for(ci)
        for gi, bg in enumerate(groups):       # gi: the index in the FULL group list (seeds stable under --groups)
            if gsel and not (bg in gsel or bg.split("/")[0] in gsel):
                continue
            seed = (2000 + ci) * 64 + gi
            x, p, info, dy = GC.draw_case(g, B, C, K, kv, bg, seed)    # base groups "gauss/w1", "wiz/w3": TC.draw_input
            refs = {}                  # fix round 5 part C (E3-c item 4): per bwd_attn.renorm / dsum of the arm; default first
            Rf, base, pool = _refs_for(refs, None, g, B, C, K, kv, x, p, bg, dy, seed)
            keep = GC.nan_keep(info, B, C, K, kv)
            special = "/" not in bg
            if candidate != "metal":
                tl = [("mock", None)]
            else:
                tl = arms_of(g, C, K, special) if arms_of else tunings_bwd(g, C, K, special, bg)
            if tunings_sel:
                tl = [t for t in tl if t[0] in tunings_sel.split(",")]
            for tname, ov in tl:
                rec = {"case": g["name"], "B": B, "C": C, "K": K, "kv_only": kv, "group": bg, "tuning": tname, "seed": seed,
                       "ci": ci}         # fix round 5: the draw's seed / case index in every record
                try:
                    Rf, base, pool = _refs_for(refs, ov, g, B, C, K, kv, x, p, bg, dy, seed)
                    rec["blocked_attn"] = list(Rf["_attn"])     # part C: (renorm, dsum, fwd lanes, bwd lanes, sum_block)
                    if candidate == "metal":
                        via = "functional" if tname.endswith("@f") else "autograd"
                        cf, t, (cok, reason, path) = metal_candidate(M, g, B, C, K, kv, ov, via=via)
                        rec["path"] = path
                        if not cok:
                            raise RuntimeError(f"check refused: {reason}")
                    else:
                        cf = GC.mock_candidate(g, B, C, K, kv, expose=False)
                    c = cf(x, p, dy)
                    avail = tuple(n for n in GC.INTER if n in c)
                    if (ov or {}).get("debug.nan_fill"):          # verify F1: every element written
                        rec["nan_fill"] = True
                        rec["unwritten"] = _unwritten(c, Rf)
                    fails, met = GC.compare(c, Rf, base, bg, keep=keep, extra=pool.runner(cf), avail=avail)
                    if rec.get("unwritten"):
                        fails.append(f"unwritten elements (nan_fill): {rec['unwritten']}")
                    if met.get("_relu_kinks"):
                        rec["relu_kinks"] = met["_relu_kinks"]       # deviation 73: relu sign flips at the kink (t16_common)
                    if met.get("_relu_kinks_pooled"):                 # fix round 2: the same in pooled runs 1..7
                        rec["relu_kinks_pooled"] = met["_relu_kinks_pooled"]
                    if met.get("_relu_kinks_base"):                   # fix round 3 (73 e-v2): the baselines' own flips per run
                        rec["relu_kinks_base"] = met["_relu_kinks_base"]
                    if met.get("_relu_kink_guards"):                  # fix round 3 (73 e-v2): the guard of every judged run
                        rec["relu_kink_guards"] = [round(k["guard"], 9) for k in met["_relu_kink_guards"]]
                    rec["widen"] = TC.widen_scan(met)                   # fix round 5 (E2): the widening guard's fields
                    if met.get("_g2conf") is not None:                # fix round 6, F9: G2 conformance (local dqkv judged)
                        rec["g2conf"] = met["_g2conf"]
                    rec.update(avail=list(avail), fails=fails, worst=GC.worst_ratio(met),
                               metrics={k: v for k, v in met.items() if isinstance(v, dict) and (not v.get("ok", True)
                                                                                                  or not v.get("e2e", {}).get("ok", True))})
                    if kv and "dqkv" in avail:
                        E = g["H"] * g["dh"]
                        dq = c["dqkv"][:B * C, :E]
                        if dq.numel() and not bool((dq == 0).all()):
                            fails.append("kv_only: context rows' dq not 0")
                    if candidate == "metal" and tname.endswith("@f"):   # functional == the autograd path, bit for bit
                        ca = metal_candidate(M, g, B, C, K, kv, ov)[0](x, p, dy)
                        diff = [k for k in GC.GRADS if ca.get(k) is not None
                                and not (c.get(k) is not None and ca[k].shape == c[k].shape
                                         and torch.equal(ca[k].contiguous().view(torch.int32), c[k].contiguous().view(torch.int32)))]
                        rec["functional_vs_autograd_bits_differ"] = diff
                        if diff:
                            fails.append(f"functional != autograd: {diff}")
                    rec["ok"] = not fails
                except API.ApiMissing:
                    raise
                except Exception as e:  # noqa: BLE001
                    rec.update(ok=False, error=repr(e)[:400], tb=traceback.format_exc()[-1200:])
                recs.append(rec)
                ok &= bool(rec["ok"])
                GC.free_mps()
                if candidate == "metal" and rec.get("error") and "NotImplementedError" in rec["error"]:
                    NEEDS_IMPL.append("backward not implemented")
            # nan_fill: every gradient element written (base groups, default / tiled)
            if candidate == "metal" and bg in ("gauss/w1", "wiz/w3"):
                for tname, ov in (("default+nan_fill", {"debug.nan_fill": True}), ("tiled+nan_fill", {"path": "tiled", "debug.nan_fill": True})):
                    if tunings_sel and tname.split("+")[0] not in tunings_sel.split(","):
                        continue
                    rec = {"case": g["name"], "B": B, "kv_only": kv, "group": bg, "tuning": tname}
                    try:
                        cf, t, (cok, reason, path) = metal_candidate(M, g, B, C, K, kv, ov)
                        c = cf(x, p, dy)
                        unwritten = {k: int((~torch.isfinite(c[k])).sum()) for k in GC.GRADS + GC.INTER
                                     if torch.is_tensor(c.get(k)) and c[k].numel() and not bool(torch.isfinite(c[k]).all())}
                        rec.update(unwritten=unwritten, ok=not unwritten)
                    except Exception as e:  # noqa: BLE001
                        rec.update(ok=False, error=repr(e)[:400])
                    recs.append(rec)
                    ok &= bool(rec["ok"])
            del Rf, base, pool, refs
            GC.free_mps()
    return {"ok": bool(ok), "records": recs, "n": len(recs)}


# ------------------------------------------------------------------------------------------------ seeds (T16a, fix round 2 R1)
# Main-session decision 2026-11-08 ~18:55, applied after the R1 study classified the ill-conditioned excess as a random tail
# (runs/metal-tfm/step2/fix2/study, deviation 80): the spec configs' ill-conditioned cells over SEED_N fresh seeds each, the
# production arms (default, tiled) and their expose runs (@f), judged by rule "g1q" per arm and cell: the share of records
# failing rule g1 <= G1Q_RATE, the largest g1 ratio <= G1Q_MAX, the median <= G1Q_MEDIAN. A record failing for any other
# reason (unwritten elements, functional != autograd, kv_only dq, an error) fails the part outright. Only these cells use g1q;
# every fixed-seed T16a record stays judged by g1 per draw. Seeds: seed = (2000 + ci) * 64 + gi, ci = SEED_CI0[cell] + i
# (disjoint from TC.case_index, the recheck's 6100 / 7000 and the study's 20000-22063), gi = the index in SEED_GROUPS.
SEED_CELLS = {"B17kv": ("B", 17, 14, 1, True), "P3": ("P", 3, 22, 1, False), "odd1_7kv": ("odd1", 7, 9, 3, True)}
SEED_GROUPS = ("offset_1e4", "scores_1e4", "outlier")
SEED_CI0 = {"B17kv": 30000, "P3": 31000, "odd1_7kv": 32000}
SEED_N = 32
SEED_ARMS = ("default", "tiled", "default@f", "tiled@f")
G1Q_RATE, G1Q_MAX, G1Q_MEDIAN = 0.05, 2.0, 0.5


def _ratio_only(fails):
    """True iff every fail entry is a rule-g1 tensor name ("<t>" / "e2e:<t>"), i.e. the record failed on its ratio alone."""
    names = set(GC.GRADS) | set(GC.INTER)
    return all((f[len("e2e:"):] if f.startswith("e2e:") else f) in names for f in fails)


def part_seeds(cells_sel, groups_sel, n):
    cells, recs, ok = {}, [], True
    for cname, (gname, B, C, K, kv) in SEED_CELLS.items():
        if cells_sel and cname not in cells_sel:
            continue
        g = TC.GRID_BY_NAME[gname]
        for grp in SEED_GROUPS:
            if groups_sel and grp not in groups_sel:
                continue
            cl = [(g, B, C, K, kv, SEED_CI0[cname] + i) for i in range(n)]
            r = part_grid(None, None, None, grp, "metal", "", cases_override=cl, groups_of=lambda ci: list(SEED_GROUPS),
                          arms_of=lambda g_, C_, K_, sp: [t for t in tunings_bwd(g_, C_, K_, True) if t[0] in SEED_ARMS])
            per = {}
            for x in r["records"]:
                per.setdefault(x["tuning"], []).append(x)
                recs.append(x)
            out = {}
            for arm in SEED_ARMS:
                xs = per.get(arm, [])
                hard = [x for x in xs if not x.get("ok") and (x.get("error") or not _ratio_only(x.get("fails") or []))]
                w = sorted(x["worst"][0] for x in xs if isinstance(x.get("worst"), list))
                nf = sum(1 for x in xs if not x.get("ok"))
                med = (w[(len(w) - 1) // 2] + w[len(w) // 2]) / 2 if w else None
                s = {"n": len(xs), "failures": nf, "rate": nf / len(xs) if xs else None, "median": med,
                     "max": w[-1] if w else None, "hard_fails": [{k: x.get(k) for k in ("group", "tuning", "fails", "error")}
                                                              for x in hard][:8],
                     "failing": [x["worst"] for x in xs if not x.get("ok")][:16]}
                s["ok"] = bool(xs) and len(xs) == n and not hard and s["rate"] <= G1Q_RATE and s["max"] <= G1Q_MAX \
                    and med <= G1Q_MEDIAN
                ok &= s["ok"]
                out[arm] = s
            cells[f"{cname}/{grp}"] = out
    return {"ok": bool(ok) and bool(cells), "rule": "g1q", "g1q": {"rate": G1Q_RATE, "max": G1Q_MAX, "median": G1Q_MEDIAN},
            "n_seeds": n, "cells": cells, "records": recs}


# ------------------------------------------------------------------------------------------------ limits (T16a, verify F2)
# step 2 fix (verify F2): "large sizes keep running on Metal" in the backward: T15's at-limit shapes (t15_metal_fwd
# LIMIT_ILL_CONFIGS, relu base block d 64 H 1 dh 64 h 64), B 2 C 3 K 1, groups gauss/w1 + an ill-conditioned group, arms default
# / tiled (production) and mm / default@f with nan_fill, judged by rule g1. lim_C4096 (B 1, C 4096, K 0): the reference's
# blocked attention backward is a C^2 Python loop, so it is a run-and-finite check of the whole block backward (default /
# tiled, nan_fill: every gradient element written and finite); its G2 numerics are the attention unit suite's limC case.
LIM_BASE = dict(d=64, H=1, dh=64, h=64, ffn="relu", attn_bias=True, ffn_bias=True, eps=1e-5)
LIM_CASES = {"lim_d4096": (dict(d=4096, H=1, dh=64, h=64), 2, 3, 1, ("gauss/w1", "offset_1e4")),
             "lim_h65536": (dict(d=64, H=1, dh=64, h=65536), 2, 3, 1, ("gauss/w1", "offset_1e4")),
             "lim_Hdh16384": (dict(d=64, H=16, dh=1024, h=64), 2, 3, 1, ("gauss/w1", "scores_1e4"))}
LIM_RUN_FINITE = {"lim_C4096": (dict(d=64, H=1, dh=64, h=64), 1, 4096, 0)}


def _lim_arms(g, C, K, special):
    return [("default", {}), ("tiled", {"path": "tiled"}), ("mm", dict(NF, **{"wgrad.mode": "mm"})), ("default@f", dict(NF))]


def part_limits(names):
    cl, groups = [], {}
    for i, (nm, (ov_g, B, C, K, grps)) in enumerate(LIM_CASES.items()):
        if names and nm not in names:
            continue
        g = dict(LIM_BASE, name=nm, **ov_g)
        cl.append((g, B, C, K, False, 3000 + i))
        groups[3000 + i] = list(grps)
    r = part_grid(None, None, None, "", "metal", "", cases_override=cl, groups_of=lambda ci: groups[ci], arms_of=_lim_arms) \
        if cl else {"ok": True, "records": [], "n": 0}
    M = metal()
    for nm, (ov_g, B, C, K) in LIM_RUN_FINITE.items():
        if names and nm not in names:
            continue
        g = dict(LIM_BASE, name=nm, **ov_g)
        x, p, info, dy = GC.draw_case(g, B, C, K, False, "gauss/w1", 3999)
        for tname, ov in (("default+nan_fill", dict(NF)), ("tiled+nan_fill", dict(NF, path="tiled")),
                          ("mm+nan_fill", dict(NF, **{"wgrad.mode": "mm"}))):
            rec = {"case": nm, "B": B, "C": C, "K": K, "group": "gauss/w1", "tuning": tname, "check": "run-and-finite"}
            try:
                cf, t, (cok, reason, path) = metal_candidate(M, g, B, C, K, False, ov)
                rec["path"] = path
                if not cok:
                    raise RuntimeError(f"check refused: {reason}")
                c = cf(x, p, dy)
                bad = {k: int((~torch.isfinite(c[k])).sum()) for k in GC.GRADS if torch.is_tensor(c.get(k)) and c[k].numel()
                       and not bool(torch.isfinite(c[k]).all())}
                rec.update(nonfinite=bad, ok=not bad and c.get("dx") is not None)
            except Exception as e:  # noqa: BLE001
                rec.update(ok=False, error=repr(e)[:400])
            r["records"].append(rec)
            r["ok"] = bool(r["ok"]) and bool(rec["ok"])
            GC.free_mps()
    r["n"] = len(r["records"])
    return r


# ------------------------------------------------------------------------------------------------ mutation (T16f)
# fix round 2 (recheck R2): T16f also runs the save.* = recompute path with the on-load x~ / hid (RECOMP_PATH: the wgrad kernel
# computes them while loading; wgrad.mode mm: G1 / G3 recompute them), and the Metal-only contract mutation ln_onload_cancel
# (gen.MUTATIONS; the recheck's m2). A (mutation, path, wgrad mode) where a mutation has no code to act on is listed with its
# reason and must leave every output bit unchanged (checked once, first case x group); every other combination must be caught.
RECOMP_PATH = {"save.ln_out": "recompute", "save.hid": "recompute", "_fit": True}
METAL_MUTATIONS = ("ln_onload_cancel",)


def mutation_applies(mu, pname, wm):
    """-> None if mutation mu acts on path pname with wgrad.mode wm, else the reason it cannot (a no-op there)."""
    if mu == "ln_onload_cancel":
        if pname != "recomp":
            return "save.ln_out = save: the wgrad kernel reads x~, nothing is computed on load"
        if wm != "kernel":
            return "wgrad.mode = mm: x~ is recomputed by G1 / G3 for torch.mm, the wgrad kernel does not run"
    return None


def part_mutation(candidate, paths_sel):
    M = metal() if candidate == "metal" else None
    rows = []
    noop = {}
    paths = [("default", {}), ("tiled", {"path": "tiled"}), ("recomp", dict(RECOMP_PATH))]
    if paths_sel:
        paths = [p_ for p_ in paths if p_[0] in paths_sel.split(",")]
    for ci, (name, B, C, K, kv) in enumerate(MUT_CASES):
        g = TC.GRID_BY_NAME[name]
        for gi, bg in enumerate(MUT_GROUPS):
            seed = (7000 + ci) * 64 + gi
            x, p, info, dy = GC.draw_case(g, B, C, K, kv, bg, seed)
            refs = {}                  # fix round 5 part C (E3-c item 4): per bwd_attn.renorm / dsum of the path; default first
            Rf, base, pool = _refs_for(refs, None, g, B, C, K, kv, x, p, bg, dy, seed)
            for mu in tuple(R.BWD_MUTATIONS) + (METAL_MUTATIONS if candidate == "metal" else ()):
                if mu == "gate_bwd_swap_ac" and g["ffn"] == "relu":
                    continue
                for pname, pov in (paths if candidate == "metal" else [("mock", None)]):
                    for wm in (WGRAD_SEL if candidate == "metal" else ("-",)):
                        why_na = mutation_applies(mu, pname, wm) if candidate == "metal" else None
                        if why_na is not None:
                            k_na = f"{mu}@{pname}/{wm}"
                            if k_na not in noop:        # once: the mutated run must equal the unmutated one bit for bit
                                try:
                                    base_ov = dict(pov, **{"wgrad.mode": wm, "debug.nan_fill": True})
                                    c0 = metal_candidate(M, g, B, C, K, kv, base_ov)[0](x, p, dy)
                                    c1 = metal_candidate(M, g, B, C, K, kv, dict(base_ov, **{"debug.mutation": mu}))[0](x, p, dy)
                                    same = all(torch.equal(c0[k].contiguous().view(torch.int32), c1[k].contiguous().view(torch.int32))
                                               for k in GC.GRADS if torch.is_tensor(c0.get(k)))
                                    noop[k_na] = {"reason": why_na, "case": f"{name}{B}", "group": bg, "bit_identical": bool(same)}
                                except Exception as e:  # noqa: BLE001
                                    noop[k_na] = {"reason": why_na, "bit_identical": False, "error": repr(e)[:300]}
                            continue
                        rec = {"case": f"{name}{B}", "group": bg, "mutation": mu, "path": pname, "wgrad": wm}
                        via = "functional" if (STRICT_ILL and GC.ill(bg)) else "autograd"     # verify F3 (2), --strict-ill
                        try:
                            # fix round 6, M6-13 (F11 completed): the comparators follow the arm's wgrad.mode as on the judged path
                            # (part_grid passes the arm's full override to _refs_for); the mock has no wgrad arm
                            rov = dict(pov, **{"wgrad.mode": wm}) if candidate == "metal" else pov
                            Rf, base, pool = _refs_for(refs, rov, g, B, C, K, kv, x, p, bg, dy, seed)
                            if candidate == "metal":
                                # verify F1: nan_fill, so a skipped write shows as NaN instead of the previous run's values
                                cf, t, (cok, reason, path) = metal_candidate(M, g, B, C, K, kv, dict(pov, **{"debug.mutation": mu,
                                                                                                            "wgrad.mode": wm,
                                                                                                            "debug.nan_fill": True}),
                                                                             via=via)
                                if not cok:
                                    raise RuntimeError(f"check refused: {reason}")
                            else:
                                cf = GC.mock_candidate(g, B, C, K, kv, mutation=mu, expose=False)
                            c = cf(x, p, dy)
                            avail = tuple(n for n in GC.INTER if n in c)
                            fails, met = GC.compare(c, Rf, base, bg, extra=pool.runner(cf), avail=avail, stop_on_fail=True)
                            rec.update(caught=bool(fails), fails=fails[:6], unwritten=_unwritten(c, Rf), widen=TC.widen_scan(met))
                        except Exception as e:  # noqa: BLE001
                            rec.update(caught=None, error=repr(e)[:300])
                        rows.append(rec)
            GC.free_mps()
    caught = {}
    for r in rows:
        key = f"{r['mutation']}@{r['path']}/{r['wgrad']}"
        caught[key] = caught.get(key, False) or bool(r.get("caught"))
    return {"ok": all(caught.values()) and bool(caught) and all(v.get("bit_identical") for v in noop.values()),
            "caught": caught, "not_applicable": noop, "rows": rows}


# ------------------------------------------------------------------------------------------------ opcheck (T16b)
# every default opcheck test except test_autograd_registration (NYI for MPS in torch 2.13; replaced by the by-hand check)
OPCHECK_UTILS = tuple(u for u in torch.library._OPCHECK_DEFAULT_UTILS if u != "test_autograd_registration")
OPCHECK_CASES = [("P", 3, 22, 1, False), ("odd1", 7, 9, 3, False), ("ragged", 3, 37, 5, False), ("large", 2, 128, 8, False),
                 ("B", 3, 14, 1, True)]


def part_opcheck():
    M = metal()
    from nnx_tfm.metal import ops as OP
    rows = []
    have_bwd = hasattr(torch.ops.nnx_tfm_metal, "block_bwd")
    for name, B, C, K, kv in OPCHECK_CASES:
        g = TC.GRID_BY_NAME[name]
        gen = torch.Generator().manual_seed(41)
        shape_d = TC.shape_dict(g)
        x = TC.gen_x("gauss", B * (C + K), g["d"], gen).float().to(MPS)
        p = GC.to(TC.gen_params(shape_d, 1.0, gen), torch.float32, MPS)
        s, r = API.block_shape(M, g), API.run_shape(M, B, C, K)
        t = API.tuning(M, s, r)
        key = M.plan_key(s, r, t)
        ws = [p[n] for n in R.PARAM_NAMES]
        rec = {"case": name, "B": B, "kv_only": kv}
        try:
            xg = x.clone().requires_grad_(True)
            wg = [w.clone().requires_grad_(True) if w is not None else None for w in ws]
            args = (xg, *wg, B, C, K, key, kv)
            res = {}
            for opn, a in (("block_fwd_train", args), ("block_fwd_infer", (x, *ws, B, C, K, key, kv))):
                try:
                    torch.library.opcheck(getattr(torch.ops.nnx_tfm_metal, opn).default, a, test_utils=OPCHECK_UTILS)
                    res[opn] = "ok"
                except Exception as e:  # noqa: BLE001
                    res[opn] = repr(e)[:500]
            # test_autograd_registration raises NotImplementedError for MPS tensors in torch 2.13 ("NYI devices other than
            # CPU/CUDA/XPU"); its substance checked by hand: the output of the train op on requires-grad inputs carries the
            # op's own generated autograd node (not the autograd fallback), and its backward runs (below)
            yo = OP.block_fwd_train(xg, *wg, B, C, K, key, kv)[0]
            gfn = type(yo.grad_fn).__name__ if yo.grad_fn is not None else None
            rec["autograd_node"] = gfn
            res["autograd_registration (by hand, MPS)"] = "ok" if (gfn and "nnx_tfm_metal_block_fwd_train" in gfn) else f"node {gfn}"
            # saved outputs: requires_grad False; the backward gets None for each of them
            seen = {}
            orig = OP.block_fwd_train._backward_fn

            def spy(ctx, *grads):
                seen["grads"] = [None if gg is None else tuple(gg.shape) for gg in grads]
                return orig(ctx, *grads)
            OP.block_fwd_train._backward_fn = spy
            try:
                out = OP.block_fwd_train(xg, *wg, B, C, K, key, kv)
                rec["saved_requires_grad"] = [bool(o.requires_grad) for o in out[1:]]
                try:
                    out[0].backward(torch.randn_like(out[0]))
                    rec["backward"] = "ran"
                except NotImplementedError as e:
                    rec["backward"] = "NotImplementedError: " + str(e)[:120]
                    NEEDS_IMPL.append("backward not implemented")
            finally:
                OP.block_fwd_train._backward_fn = orig
            rec["grads_seen_by_backward"] = seen.get("grads")
            saved_none = seen.get("grads") is not None and all(gg is None for gg in seen["grads"][1:])
            if have_bwd:
                op = torch.ops.nnx_tfm_metal.block_bwd.default
                with torch.no_grad():
                    fo = OP.block_fwd_train(x, *ws, B, C, K, key, kv)
                vals = dict(zip(("y",) + R.SAVED_NAMES, fo))
                vals.update(dict(zip(R.PARAM_NAMES, ws)), x=x, dy=torch.randn_like(fo[0]), B=B, C=C, K=K, key=key, kv_only=kv)
                bargs = []
                for arg in op._schema.arguments:
                    if arg.name not in vals:
                        raise API.ApiMissing(f"block_bwd argument {arg.name!r} not matched (B2)")
                    bargs.append(vals[arg.name])
                try:
                    torch.library.opcheck(op, tuple(bargs), test_utils=OPCHECK_UTILS)
                    res["block_bwd"] = "ok"
                except Exception as e:  # noqa: BLE001
                    res["block_bwd"] = repr(e)[:500]
            else:
                res["block_bwd"] = "missing (op not registered)"
                NEEDS_IMPL.append("block_bwd op missing")
            rec["opcheck"] = res
            rec["ok"] = (all(v == "ok" for v in res.values()) and not any(rec["saved_requires_grad"]) and saved_none
                         and rec.get("backward") == "ran")
        except API.ApiMissing:
            raise
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, error=repr(e)[:500], tb=traceback.format_exc()[-800:])
        rows.append(rec)
        GC.free_mps()
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


# ------------------------------------------------------------------------------------------------ gate (T16c)
GATE_CASES = [("P", 3, 22, 1, False), ("B", 17, 14, 1, True), ("ragged", 9, 37, 5, False), ("odd3", 33, 31, 2, False),
              ("X", 16, 48, 8, False), ("gate", 64, 13, 8, False)]


def part_gate():
    M = metal()
    rows = []
    TM = nt.model if hasattr(nt, "model") else None
    from nnx_tfm import model as TMm
    for name, B, C, K, kv in GATE_CASES:
        g = TC.GRID_BY_NAME[name]
        if g["ffn"] not in ("qswiglu", "rswiglu"):
            continue
        for bg in ("gauss", "gate_special", "scale_1e3"):
            x, p, info, dy = GC.draw_case(g, B, C, K, kv, bg, 91)
            rec = {"case": f"{name}{B}", "group": bg}
            try:
                cf, t, chk = metal_candidate(M, g, B, C, K, kv, {"debug.dhid": True})
                c = cf(x, p, dy)
                if c.get("dhid") is None or c.get("du") is None:
                    raise API.ApiMissing("debug.dhid gave no dhid / du")
                u, dh_ = c["u"].to(MPS), c["dhid"].to(MPS)
                if g["ffn"] == "qswiglu":
                    TMm.qsilu_module()
                    ref = torch.ops.qsilu.qswiglu_bwd(u, dh_).cpu()
                else:
                    TMm.rsilu_module()
                    ref = torch.ops.rsilu.rswiglu_bwd(u, dh_).cpu()
                du = c["du"]
                tiny = torch.finfo(torch.float32).tiny
                normal = (ref.abs() >= tiny) | (ref == 0)
                eq = (du.view(torch.int32) == ref.view(torch.int32)) | (torch.isnan(du) & torch.isnan(ref))
                mism = int((~eq & normal).sum())
                rec.update(mismatches=mism, n=int(du.numel()), subnormal_positions=int((~normal).sum()), ok=mism == 0)
            except API.ApiMissing:
                raise
            except Exception as e:  # noqa: BLE001
                rec.update(ok=False, error=repr(e)[:400])
            rows.append(rec)
    del TM
    relu = part_gate_relu(M)
    return {"ok": bool(rows) and all(r["ok"] for r in rows) and relu["ok"], "rows": rows, "relu": relu}


# fix round 4 (decision D1, user "统一成0", 2026-11-09): ONE relu derivative convention, relu'(u) = 1 where u > 0, 0 at u = +-0,
# u < 0 and NaN. Direct check of the kernel's convention (recheck 3 T4): Metal's backward du must equal where(u > 0, dhid, +0)
# BIT-EXACTLY, from Metal's OWN u (the u its backward read, ops.DEBUG_DHID) and dhid (debug.dhid), at every position (exact
# zeros: gate_special; NaN u: the nan group's NaN sample; ordinary draws), on the default and the tiled path. Teeth: the
# test-only contract mutation relu_der_ge (gen.MUTATIONS; derivative 1 at u >= 0) must be caught by this check wherever Metal's
# u has an exact zero with dhid != 0 (and in gate_special of every case); whether the gradient rule alone catches it is reported
# (rule_caught; report only).
RELU_GATE_CASES = [("odd1", 7, 9, 3, False), ("odd1", 7, 9, 3, True), ("dh3", 6, 5, 2, False), ("bighead128", 8, 20, 2, False)]
RELU_GATE_GROUPS = ("gauss", "gate_special", "nan", "offset_1e4")
RELU_GATE_PATHS = (("default", {}), ("tiled", {"path": "tiled"}))
RELU_MUT = "relu_der_ge"


def _relu_conv(c):
    """{mismatches, n, u_zero, u_negzero, u_nan, u_subnormal, zero_with_dhid, u_bwd_equals_saved} of one debug.dhid run."""
    u, dh_, du = c["_u_bwd"].float(), c["dhid"].float(), c["du"].float()
    ref = torch.where(u > 0, dh_, torch.zeros_like(dh_))
    eq = (du.contiguous().view(torch.int32) == ref.contiguous().view(torch.int32)) | (torch.isnan(du) & torch.isnan(ref))
    tiny = torch.finfo(torch.float32).tiny
    us = c.get("u")
    same_u = bool(us is not None and us.shape == u.shape and torch.equal(us.contiguous().view(torch.int32),
                                                                         u.contiguous().view(torch.int32)))
    return {"mismatches": int((~eq).sum()), "n": int(du.numel()), "u_zero": int((u == 0).sum()),
            "u_negzero": int(((u == 0) & torch.signbit(u)).sum()), "u_nan": int(torch.isnan(u).sum()),
            "u_subnormal": int(((u != 0) & (u.abs() < tiny)).sum()),
            "zero_with_dhid": int(((u == 0) & (dh_ != 0)).sum()), "u_bwd_equals_saved": same_u}


RELU_DIRECT_CASES = [("odd1", 7, 9, 3, False), ("odd1", 7, 9, 3, True), ("dh3", 6, 5, 2, False), ("bighead128", 8, 20, 2, False)]


def _relu_direct(M, g, B, C, K, kv, x, p, dy, ov):
    """Fix round 5 (E5, recheck 4 R4-9): the kernel convention at u = -0, +0 and NaN fed DIRECTLY. Metal's forward runs, then its
    saved u is changed at chosen elements (row r, columns 0 / 1 / 2 of every third row: exact -0.0, +0.0, NaN) and the functional
    backward (nnx_tfm.metal.block_backward; the same G1 kernel as the op) runs on it with debug.dhid. du must equal
    where(u > 0, dhid, +0) bit for bit at every element, u = the modified u (also checked to be the u the backward read,
    ops.DEBUG_DHID)."""
    from nnx_tfm.metal import ops as OP
    shape, run = API.block_shape(M, g), API.run_shape(M, B, C, K)
    t = make_tuning(M, shape, run, dict(ov, **{"debug.dhid": True}))
    chk = API.check(M, shape, run, t)
    if not chk[0]:
        raise RuntimeError(f"check refused: {chk[1]}")
    key = M.plan_key(shape, run, t)
    xm, dym = x.float().to(MPS), dy.float().to(MPS)
    pd = {k: (v.float().to(MPS) if v is not None else None) for k, v in p.items()}
    with torch.no_grad():
        y, saved = API.block_forward(M, xm, pd, shape, run, t, kv_only=kv)
        u = saved["u"].clone()
        rr_ = torch.arange(0, u.shape[0], 3, device=u.device)
        if u.shape[1] >= 3:
            u[rr_, 0] = -0.0
            u[rr_, 1] = 0.0
            u[rr_, 2] = float("nan")
        sv = dict(saved, u=u)
        r = M.block_backward(dym, xm, pd, sv, shape, run, t, kv_only=kv)
    GC.sync()
    dd = OP.DEBUG_DHID.get(key)
    if dd is None or r.get("du") is None:
        raise API.ApiMissing("debug.dhid: no du / dhid from the functional backward")
    uu, dh_, du = GC._cpu(u).float(), GC._cpu(dd["dhid"]).float(), GC._cpu(r["du"]).float()
    ref = torch.where(uu > 0, dh_, torch.zeros_like(dh_))
    eq = (du.contiguous().view(torch.int32) == ref.contiguous().view(torch.int32)) | (torch.isnan(du) & torch.isnan(ref))
    ub = GC._cpu(dd["u"]).float()
    return {"mismatches": int((~eq).sum()), "n": int(du.numel()), "u_negzero": int(((uu == 0) & torch.signbit(uu)).sum()),
            "u_poszero": int(((uu == 0) & ~torch.signbit(uu)).sum()), "u_nan": int(torch.isnan(uu).sum()),
            "fed_with_dhid_nonzero": int((((uu == 0) | torch.isnan(uu)) & (dh_ != 0)).sum()),
            "u_bwd_is_fed_u": bool(torch.equal(ub.contiguous().view(torch.int32), uu.contiguous().view(torch.int32))),
            "du_at_negzero_all_pos0": bool(((du[(uu == 0) & torch.signbit(uu)] == 0) & ~torch.signbit(du[(uu == 0) &
                                                                                                      torch.signbit(uu)])).all())}


def part_gate_relu(M):
    rows = []
    for ci, (name, B, C, K, kv) in enumerate(RELU_GATE_CASES):
        g = TC.GRID_BY_NAME[name]
        for gi, bg in enumerate(RELU_GATE_GROUPS):
            seed = (8100 + ci) * 64 + gi
            x, p, info, dy = GC.draw_case(g, B, C, K, kv, bg, seed)
            keep = GC.nan_keep(info, B, C, K, kv)
            Rf = base = pool = None
            refs = {}
            for pname, pov in RELU_GATE_PATHS:
                for mu in (None, RELU_MUT):
                    rec = {"case": f"{name}{B}{'kv' if kv else ''}", "group": bg, "path": pname, "mutation": mu or "none"}
                    try:
                        ov = dict(pov, **{"debug.dhid": True})
                        if mu:
                            ov["debug.mutation"] = mu
                        cf, t, chk = metal_candidate(M, g, B, C, K, kv, ov)
                        if not chk[0]:
                            raise RuntimeError(f"check refused: {chk[1]}")
                        c = cf(x, p, dy)
                        if c.get("dhid") is None or c.get("du") is None or c.get("_u_bwd") is None:
                            raise API.ApiMissing("debug.dhid gave no dhid / du / u")
                        rec.update(_relu_conv(c))
                        if mu is None:
                            rec["ok"] = rec["mismatches"] == 0 and rec["u_bwd_equals_saved"]
                        else:
                            rec["caught"] = rec["mismatches"] > 0
                            rec["applies"] = rec["zero_with_dhid"] > 0      # an exact zero with dhid != 0: something to act on
                            rec["ok"] = rec["caught"] if rec["applies"] else rec["mismatches"] == 0
                            # report only: does the gradient rule (g1, 73 e-v2, F3 strict) alone catch the mutated run?
                            Rf, base, pool = _refs_for(refs, ov, g, B, C, K, kv, x, p, bg, dy, seed)   # part C (E3-c 4)
                            c2 = {k: v for k, v in c.items() if k != "_u_bwd"}
                            avail = tuple(n for n in GC.INTER if n in c2)
                            cf2 = metal_candidate(M, g, B, C, K, kv, ov)[0]
                            fails, met = GC.compare(c2, Rf, base, bg, keep=keep, extra=pool.runner(cf2), avail=avail)
                            rec.update(rule_caught=bool(fails), rule_fails=fails[:6], rule_worst=GC.worst_ratio(met),
                                       widen=TC.widen_scan(met))
                    except API.ApiMissing:
                        raise
                    except Exception as e:  # noqa: BLE001
                        rec.update(ok=False, error=repr(e)[:400], tb=traceback.format_exc()[-800:])
                    rows.append(rec)
                    GC.free_mps()
            del Rf, base, pool
            GC.free_mps()
    # fix round 5 (E5): -0 / +0 / NaN fed directly to the backward (Metal's own u never holds -0 in the draws above)
    direct = []
    for ci, (name, B, C, K, kv) in enumerate(RELU_DIRECT_CASES):
        g = TC.GRID_BY_NAME[name]
        x, p, info, dy = GC.draw_case(g, B, C, K, kv, "gauss", (8200 + ci) * 64)
        for pname, pov in RELU_GATE_PATHS:
            for mu in (None, RELU_MUT):
                rec = {"case": f"{name}{B}{'kv' if kv else ''}", "path": pname, "mutation": mu or "none", "direct_u": True}
                try:
                    rec.update(_relu_direct(M, g, B, C, K, kv, x, p, dy, dict(pov, **({"debug.mutation": mu} if mu else {}))))
                    fed = rec["u_negzero"] > 0 and rec["u_poszero"] > 0 and rec["u_nan"] > 0 and rec["u_bwd_is_fed_u"]
                    rec["ok"] = fed and ((rec["mismatches"] == 0 and rec["du_at_negzero_all_pos0"]) if mu is None
                                         else rec["mismatches"] > 0)
                except API.ApiMissing:
                    raise
                except Exception as e:  # noqa: BLE001
                    rec.update(ok=False, error=repr(e)[:400], tb=traceback.format_exc()[-800:])
                direct.append(rec)
                GC.free_mps()
    unm = [r for r in rows if r["mutation"] == "none"]
    mut = [r for r in rows if r["mutation"] != "none"]
    gs_caught = {}
    for r in mut:
        if r["group"] == "gate_special" and r.get("applies"):
            k = (r["case"], r["path"])
            gs_caught[k] = gs_caught.get(k, False) or bool(r.get("caught"))
    verdict = {"unmutated_bit_exact": all(r.get("ok") for r in unm) and bool(unm),
               "mutation_caught_where_it_applies": all(r.get("ok") for r in mut) and bool(mut),
               "mutation_caught_in_gate_special_where_it_applies": bool(gs_caught) and all(gs_caught.values()),
               "gate_special_cases_with_exact_zero": sorted(f"{a}/{b}" for a, b in gs_caught),
               "exact_zero_u_seen": sum(r.get("u_zero", 0) for r in unm), "nan_u_seen": sum(r.get("u_nan", 0) for r in unm),
               "rule_alone_caught": {f"{r['case']}/{r['group']}/{r['path']}": r.get("rule_caught") for r in mut}}
    verdict["direct_u_bit_exact_at_neg0_pos0_nan"] = all(r.get("ok") for r in direct if r["mutation"] == "none") and bool(direct)
    verdict["direct_u_mutation_caught"] = all(r.get("ok") for r in direct if r["mutation"] != "none") and bool(direct)
    ok = verdict["unmutated_bit_exact"] and verdict["mutation_caught_where_it_applies"] and \
        verdict["mutation_caught_in_gate_special_where_it_applies"] and verdict["exact_zero_u_seen"] > 0 and \
        verdict["nan_u_seen"] > 0 and verdict["direct_u_bit_exact_at_neg0_pos0_nan"] and verdict["direct_u_mutation_caught"]
    return {"ok": bool(ok), "verdict": verdict, "rows": rows, "direct": direct}


# ------------------------------------------------------------------------------------------------ determinism (T16d)
DET_CASES = [("P", 1024, 22, 1, False), ("B", 1024, 14, 1, True), ("ragged", 9, 37, 5, False), ("X", 16, 48, 8, False),
             ("odd1", 7, 9, 3, False)]


def busy(ms=50):
    a = torch.randn(2048, 2048, device=MPS)
    t0 = time.time()
    while time.time() - t0 < ms / 1000:
        a = (a @ a).clamp_(-1, 1)
    GC.sync()


def part_determinism(names):
    M = metal()
    rows, ok = [], True
    for ci, (name, B, C, K, kv) in enumerate(DET_CASES):
        if names and name not in names:
            continue
        g = TC.GRID_BY_NAME[name]
        x, p, info, dy = GC.draw_case(g, B, C, K, kv, "gauss", 500 + ci)
        for tname, ov in (("default", {}), ("tiled", {"path": "tiled"}), ("mm", {"wgrad.mode": "mm"}), ("kvar", dict(KVAR)),
                          ("tiled_kvar2", dict(KVAR2, path="tiled"))):
            if not _wgrad_arm_ok(ov):
                continue
            rec = {"case": name, "B": B, "kv_only": kv, "tuning": tname}
            try:
                cf, t, chk = metal_candidate(M, g, B, C, K, kv, ov)
                # verify F1: a 4th run with debug.nan_fill (NaN-filled outputs): stale-buffer agreement cannot pass as determinism
                cfn = metal_candidate(M, g, B, C, K, kv, dict(ov, **NF))[0]
                outs = []
                for i in range(4):
                    if i == 2:
                        busy(50)
                    c = (cfn if i == 3 else cf)(x, p, dy)
                    outs.append({k: v for k, v in c.items() if torch.is_tensor(v)})
                keys = sorted(outs[0])
                diff = [k for k in keys for o in outs[1:] if not (k in o and torch.equal(o[k].view(torch.int32) if o[k].dtype == torch.float32 else o[k],
                                                                                         outs[0][k].view(torch.int32) if outs[0][k].dtype == torch.float32 else outs[0][k]))]
                rec.update(bitwise_equal_4_runs_incl_nan_fill=not diff, differing=sorted(set(diff)), compared=keys, ok=not diff)
            except Exception as e:  # noqa: BLE001
                rec.update(ok=False, error=repr(e)[:400])
                if "NotImplementedError" in repr(e):
                    NEEDS_IMPL.append("backward not implemented")
            rows.append(rec)
            ok &= bool(rec["ok"])
            GC.free_mps()
    return {"ok": bool(ok), "rows": rows}


MM_CASES = [("P", 1024, 22, 1, False), ("B", 1024, 14, 1, True), ("X", 512, 48, 8, False), ("odd1", 7, 9, 3, False)]


def part_mmrepro():
    """torch.mm bit-reproducibility of the four §5.2 weight-gradient products (row ranges of §4.6), 4 runs with ~50 ms of
    other GPU work between runs 3 and 4 (report: deviation / design §5.2 says mm mode is deterministic only for measured
    shapes)."""
    rows = []
    for name, B, C, K, kv in MM_CASES:
        g = TC.GRID_BY_NAME[name]
        d, E, h = g["d"], g["H"] * g["dh"], g["h"]
        F1 = (1 if g["ffn"] == "relu" else 2) * h
        N, Nc = B * (C + K), B * K if kv else B * (C + K)
        gen = torch.Generator().manual_seed(77)
        shp = {"dW2 = dy^T hid": (Nc, d, h), "dW1 = du^T xt2": (Nc, F1, d), "dWproj = dxmid^T o": (Nc, d, E),
               "dWqkv = dqkv^T xt1": (N, 3 * E, d)}
        for nm, (n, a, b) in shp.items():
            A = torch.randn(n, a, generator=gen).to(MPS)
            Bm = torch.randn(n, b, generator=gen).to(MPS)
            res = []
            for i in range(4):
                if i == 3:
                    busy(50)
                res.append(torch.mm(A.t(), Bm).cpu())
            eq = all(torch.equal(r.view(torch.int32), res[0].view(torch.int32)) for r in res[1:])
            rows.append({"case": f"{name}{B}", "product": nm, "shape": [a, n, b], "bit_identical_4_runs": eq})
        GC.free_mps()
    return {"ok": True, "report_only": True, "rows": rows}


# ------------------------------------------------------------------------------------------------ compile (T16e)
def _toy(cfg, B, C, K, gen):
    xc = torch.randn(B, 4 * C, generator=gen)
    xk = torch.randn(B, K, 4, generator=gen)
    return xc, xk


COMPILE_STEPS = 8          # verify F5: = TC.POOL_SEEDS, so the small parameter gradients are judged pooled over the 8 steps


def part_compile():
    """T16e, model level: compiled Metal vs float64, baselines the torch-backend model in float32 on the CPU and on MPS (rule g1:
    n >= SMALL per step; smaller tensors pooled over the COMPILE_STEPS steps); the eager Metal model's bit-equality is reported
    only (inductor compiles the non-block parts, so model-level gradients are not expected bit-equal; verify F5). Block level:
    block_compile_rows (the custom ops alone, gradients bit-equal compiled vs eager and on repeat)."""
    from torch._dynamo.utils import counters
    import torch._dynamo.eval_frame as EF
    G = TC.GRID_BY_NAME
    rows = []
    C, K, B, B2 = 22, 3, 64, 37
    cfg = TC.model_cfg(G["P"], C, layers=2)
    torch.manual_seed(5)
    m64 = nt.TfmModel(cfg).double()
    TC.rerandomize(m64, torch.Generator().manual_seed(6))
    me = nt.TfmModel(cfg, block_backend="metal")
    me.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
    me.to(MPS)
    mc = copy.deepcopy(me)
    mt_cpu = nt.TfmModel(cfg)                    # torch backend, float32: the baselines (CPU and MPS)
    mt_mps = nt.TfmModel(cfg, block_backend="torch").to(MPS)
    gen = torch.Generator().manual_seed(7)

    def step_fn(model, xc, xk, w):
        o = model(xc, xk)
        return (o.cand * w).sum()
    torch._dynamo.reset()
    gb0 = int(sum(counters["graph_break"].values()))
    fc = torch.compile(step_fn, fullgraph=True, dynamic=False)
    rec = {"case": "P L2", "steps": [], "baselines": ["torch_cpu_f32", "torch_mps_f32"]}
    ok = True
    keep = {}                                    # name -> list over steps of (compiled grad, R grad, [baseline grads])
    try:
        with torch._dynamo.config.patch(recompile_limit=1, fail_on_recompile_limit_hit=True):
            for st in range(COMPILE_STEPS):
                if st == 2:      # an eager no_grad call at another B (like the last validation batch)
                    with torch.no_grad():
                        xv, kv_ = _toy(cfg, B2, C, K, gen)
                        mc(xv.to(MPS), kv_.to(MPS))
                xc, xk = _toy(cfg, B, C, K, gen)
                w = torch.randn(B, K, cfg["outputs"]["cand"]["n"], generator=gen)
                for m in (me, mc):
                    m.zero_grad(set_to_none=True)
                le = step_fn(me, xc.to(MPS), xk.to(MPS), w.to(MPS))
                le.backward()
                lc = fc(mc, xc.to(MPS), xk.to(MPS), w.to(MPS))
                lc.backward()
                sd = {k: v.detach().cpu() for k, v in me.state_dict().items()}
                m64.load_state_dict({k: v.double() for k, v in sd.items()})
                mt_cpu.load_state_dict(sd)
                mt_mps.load_state_dict(sd)
                for m in (m64, mt_cpu, mt_mps):
                    m.zero_grad(set_to_none=True)
                step_fn(m64, xc.double(), xk.double(), w.double()).backward()
                step_fn(mt_cpu, xc, xk, w).backward()
                step_fn(mt_mps, xc.to(MPS), xk.to(MPS), w.to(MPS)).backward()
                fails, worst, eqbits, stepw = [], 0.0, 0, {}
                for (n, pe), (_, pc), (_, p6), (_, pb1), (_, pb2) in zip(me.named_parameters(), mc.named_parameters(),
                                                                        m64.named_parameters(), mt_cpu.named_parameters(),
                                                                        mt_mps.named_parameters()):
                    if p6.grad is None:
                        continue
                    ge, gc_ = pe.grad.cpu(), pc.grad.cpu()
                    eqbits += int(torch.equal(ge, gc_))
                    bl = [("torch_cpu", pb1.grad.cpu()), ("torch_mps", pb2.grad.cpu())]      # fix round 4: named (D2 guard)
                    if TC.pooled(p6.grad.numel()):
                        keep.setdefault(n, []).append((gc_, p6.grad.clone(), bl))
                        continue
                    rr = TC.rule(gc_, p6.grad, bl, tensor=n)
                    stepw[n] = TC.widen_of(rr)                        # fix round 5 (E2)
                    worst = max(worst, TC.ratio_of(rr), TC.ratio_of(rr, "e2", "bound2"))
                    if not rr["ok"]:
                        fails.append(n)
                        fails.extend(rr["reasons"])
                with torch.no_grad():   # the same update on both (eager grads), weights stay identical
                    for pe, pc in zip(me.parameters(), mc.parameters()):
                        if pe.grad is not None:
                            pe.add_(pe.grad, alpha=-1e-3)
                            pc.copy_(pe)
                rec["steps"].append({"step": st + 1, "fails": fails, "worst": round(worst, 4),
                                     "params_bit_equal_compiled_vs_eager (report)": eqbits, "widen": TC.widen_scan(stepw)})
                ok &= not fails
        pf, pw, pwd = [], 0.0, {}
        for n, lst in keep.items():
            rr = TC.rule_pooled([a for a, _, _ in lst], [b for _, b, _ in lst], [c for _, _, c in lst], tensor=n)
            pwd[n] = TC.widen_of(rr)                                  # fix round 5 (E2)
            pw = max(pw, TC.ratio_of(rr))
            if not rr["ok"]:
                pf.append(n)
                pf.extend(rr["reasons"])
        rec["pooled"] = {"n_tensors": len(keep), "fails": pf, "worst": round(pw, 4), "widen": TC.widen_scan(pwd)}
        ok &= not pf
        graphs = len(EF._debug_get_cache_entry_list(step_fn.__code__))
        rec.update(graphs=graphs, recompiles=max(0, graphs - 1), graph_breaks=int(sum(counters["graph_break"].values())) - gb0)
        ok &= rec["graphs"] == 1 and rec["graph_breaks"] == 0
    except Exception as e:  # noqa: BLE001
        rec.update(error=repr(e)[:600], tb=traceback.format_exc()[-1500:])
        ok = False
        if "NotImplementedError" in repr(e):
            NEEDS_IMPL.append("backward not implemented")
    rec["ok"] = bool(ok)
    rows.append(rec)
    rows += block_compile_rows()
    rows.append(fit_compile_run())
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


# verify F5: the custom ops alone under torch.compile(fullgraph): every gradient bit-equal compiled vs eager and on repeat;
# structures: H*dh != d (odd2), kv_only without biases (odd1), K = 0 (nocand), tiled path (ragged), wgrad mm (P)
BLOCK_COMPILE_CASES = [("odd2", 5, 2, 3, False, None), ("odd1", 7, 9, 3, True, None), ("nocand", 3, 22, 0, False, None),
                       ("ragged", 2, 37, 5, False, {"path": "tiled"}), ("P", 3, 22, 1, False, {"wgrad.mode": "mm"})]


def block_compile_rows():
    from torch._dynamo.utils import counters
    import torch._dynamo.eval_frame as EF
    M = metal()
    out = []
    for name, B, C, K, kv, ov in BLOCK_COMPILE_CASES:
        rec = {"case": f"block compile {name}{B} C{C} K{K}" + (" kv_only" if kv else ""), "ov": ov}
        try:
            g = TC.GRID_BY_NAME[name]
            x, p, info, dy = GC.draw_case(g, B, C, K, kv, "gauss", 4243)
            s, r = API.block_shape(M, g), API.run_shape(M, B, C, K)
            t = make_tuning(M, s, r, ov)
            xm, dym = x.float().to(MPS), dy.float().to(MPS)
            pm = {k: (v.float().to(MPS) if v is not None else None) for k, v in p.items()}

            def f(x_, p_, dy_):
                y, _ = M.block_forward(x_, p_, s, r, t, kv_only=kv, saved=True)
                return (y * dy_).sum()
            torch._dynamo.reset()
            gb0 = int(sum(counters["graph_break"].values()))
            fcomp = torch.compile(f, fullgraph=True, dynamic=False)
            res = []
            for fn in (f, fcomp, fcomp):
                xg = xm.clone().requires_grad_(True)
                pg = {k: (v.clone().requires_grad_(True) if v is not None else None) for k, v in pm.items()}
                fn(xg, pg, dym).backward()
                res.append([xg.grad.cpu()] + [pg[n].grad.cpu() for n in R.PARAM_NAMES if pg[n] is not None])
            bits = lambda a, b: torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))  # noqa: E731
            d1 = [i for i, (a, b) in enumerate(zip(res[0], res[1])) if not bits(a, b)]
            d2 = [i for i, (a, b) in enumerate(zip(res[1], res[2])) if not bits(a, b)]
            graphs = len(EF._debug_get_cache_entry_list(f.__code__))
            gbr = int(sum(counters["graph_break"].values())) - gb0
            rec.update(grads_differ_compiled_vs_eager=d1, repeat_differ=d2, graphs=graphs, graph_breaks=gbr, n_grads=len(res[0]),
                       ok=not d1 and not d2 and graphs == 1 and gbr == 0)
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, error=repr(e)[:500], tb=traceback.format_exc()[-1200:])
        out.append(rec)
        GC.free_mps()
    return out


def fit_compile_run():
    """fit.Trainer compile=True short run with validation (Metal model, P structure, L 2): 0 recompiles, 0 graph breaks."""
    from nnx_tfm import fit as F
    import tempfile
    G = TC.GRID_BY_NAME
    C, K = 22, 3
    cfg = TC.model_cfg(G["P"], C, layers=2, n_cand=1)
    gen = torch.Generator().manual_seed(9)
    n = 64 * 20 + 100
    xc, xk = torch.randn(n, 4 * C, generator=gen), torch.randn(n, K, 4, generator=gen)
    w = torch.randn(4, generator=gen)
    y = ((xk * w).sum(-1) + 0.3 * (xc[:, :4] * w).sum(-1, keepdim=True)).argmax(-1)
    data = {"xc": xc, "xk": xk, "y": y}
    tr_d, va_d = {k: v[100:] for k, v in data.items()}, {k: v[:100] for k, v in data.items()}

    def loss(m, b):
        s = m(b["xc"], b["xk"]).cand[..., 0]
        return F.cand_softmax_ce(s, b["y"])
    rec = {"case": "fit compile=True + validation"}
    try:
        torch.manual_seed(3)
        m = nt.TfmModel(cfg, block_backend="metal").to(MPS)
        m.metal_prepare(64, C, K, train=True)
        root = GC.FIT_ROOT
        os.makedirs(root, exist_ok=True)
        rd = tempfile.mkdtemp(prefix="t16e_", dir=root)
        tr = F.Trainer(m, loss, tr_d, va_d, run_dir=os.path.join(rd, "run"),
                       config={"batch_size": 64, "epochs": 1, "compile": True, "log_every": 10, "export": None}, device="mps",
                       echo=False)
        tr.fit()
        st = tr.compile_stats()
        info = m.block_backend_info()
        rec.update(compile_stats={k: st[k] for k in ("graphs", "recompiles", "graph_breaks")}, used=info.get("used"),
                   val=tr.val_history[-1]["loss"] if tr.val_history else None, run_dir=rd,
                   ok=st["recompiles"] == 0 and st["graph_breaks"] == 0 and info.get("used") == "metal")
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=repr(e)[:600], tb=traceback.format_exc()[-1200:])
        if "NotImplementedError" in repr(e) or "backward" in repr(e):
            NEEDS_IMPL.append("backward not implemented")
    return rec


# ------------------------------------------------------------------------------------------------ verdict
def part_verdict(tag):
    import glob
    rows, missing, inv = [], [], []
    for name, B, C, K, kv in TEETH_CASES:
        fs = sorted(glob.glob(out_path(["teeth"], f"{tag}_{name}{B}").replace(".json", "_*.json")))
        got = set()
        for pth in fs:
            d_ = json.load(open(pth))
            inv += TC.judging_env_invalid(d_, os.path.basename(pth))      # fix round 6 part A6 (M6-52 (c))
            rr = [r for r in d_["parts"]["teeth"]["rows"] if r.get("case") == f"{name}{B}"]
            rows += rr
            got |= {r["group"] for r in rr}
        if set(TEETH_GROUPS) - got:
            missing.append(f"{name}{B}: groups {sorted(set(TEETH_GROUPS) - got)}")
    v = teeth_verdict(rows)
    if missing:
        v["bad"] = v["bad"] + [f"missing {m}" for m in missing]
        v["ok"] = False
    v["invalid"] = inv               # A6 (M6-52 (c)): an input with a set J / N name or without the header -> INVALID, not ok
    v["validity"] = "INVALID" if inv else "VALID"
    if inv:
        v["ok"] = False
    return v


# ------------------------------------------------------------------------------------------------ refcheck (CPU)
REF_CASES = [("P", 3, 22, 1, False), ("odd1", 7, 9, 3, False), ("odd1", 7, 9, 3, True), ("B", 5, 14, 1, True),
             ("odd2", 5, 1, 0, False), ("odd2", 5, 2, 3, False), ("small_d", 3, 4, 2, False), ("gate", 4, 13, 8, False),
             ("dh3", 6, 5, 2, False), ("ragged", 2, 37, 5, False), ("d100", 2, 17, 3, False), ("nocand", 3, 22, 0, False)]


def part_refcheck():
    """reference.block_backward validated: (a) in float64 (explicit math, k_block None, gate exact) == autograd through
    block_forward(impl exact) to <= 1e-12 relative (max-norm) for every gradient and stage output, kv_only and K = 0 included,
    every ffn kind; (b) _mm k_block 1 bit-identical to _linear_seq; (c) float32 blocked backward vs float64: relative max error
    <= 1e-4 (sanity only, the rule judges precision)."""
    rows = []
    for name, B, C, K, kv in REF_CASES:
        g = TC.GRID_BY_NAME[name]
        shape = TC.shape_dict(g)
        x, p, info, dy = GC.draw_case(g, B, C, K, kv, "gauss", 11)
        Rf = GC.autograd_set(x, p, shape, B, C, K, kv, dy, "exact", "cpu", torch.float64)
        fw = R.block_forward(x, p, shape, B, C, K, kv_only=kv)
        bb = R.block_backward({k: (v.detach() if torch.is_tensor(v) else v) for k, v in fw.items()}, x, p, shape, B, C, K, dy,
                              kv_only=kv, k_block=None, gate_mode="exact")
        worst64, worst32 = 0.0, 0.0
        b32 = GC.blocked_set(x, p, shape, B, C, K, kv, dy, 1, "cpu")
        bad = []
        for k in GC.GRADS + GC.INTER + ("dhid",):
            r = Rf.get(k)
            if r is None:
                if bb.get(k) is not None:
                    bad.append(f"{k}: reference has none")
                continue
            sc = float(r.abs().max()) or 1.0
            e64 = float((bb[k] - r).abs().max()) / sc
            e32 = float((b32[k].double() - r).abs().max()) / sc
            worst64, worst32 = max(worst64, e64), max(worst32, e32)
            if e64 > 1e-12 or e32 > 1e-4:
                bad.append(f"{k}: {e64:.2e} / {e32:.2e}")
        rows.append({"case": f"{name}{B}", "kv_only": kv, "K": K, "worst_rel_f64": worst64, "worst_rel_f32": worst32, "bad": bad,
                     "ok": not bad})
    gen = torch.Generator().manual_seed(1)
    for (n, k, o) in [(378, 666, 260), (69, 64, 85), (1000, 192, 64), (5, 3, 7)]:
        a, w = torch.randn(n, k, generator=gen), torch.randn(k, o, generator=gen)
        eq = torch.equal(R._mm(a, w, 1).view(torch.int32), R._linear_seq(a, w.t().contiguous(), None).view(torch.int32))
        rows.append({"case": f"_mm k_block 1 vs _linear_seq {n}x{k}x{o}", "ok": bool(eq)})
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


PARTS = ("refcheck", "teeth", "grid", "limits", "seeds", "mutation", "opcheck", "gate", "determinism", "mmrepro", "compile", "verdict")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="teeth")
    ap.add_argument("--cases", default="", help="teeth: case names (P3, odd17, ...)")
    ap.add_argument("--groups", default="", help="teeth / grid: only these groups (comma list)")
    ap.add_argument("--configs", default="", help="grid / determinism: grid config names")
    ap.add_argument("--max-b", type=int, default=0)
    ap.add_argument("--min-b", type=int, default=0)
    ap.add_argument("--candidate", default="metal", choices=("metal", "mock"))
    ap.add_argument("--tunings", default="")
    ap.add_argument("--paths", default="", help="mutation: default,tiled")
    ap.add_argument("--verdict-tag", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-seeds", type=int, default=SEED_N, help="seeds: draws per cell (>= SEED_N for the suite)")
    ap.add_argument("--wgrad-modes", default=",".join(WGRAD_MODES), help="grid / mutation / determinism: wgrad.mode arms to run")
    ap.add_argument("--strict-ill", dest="strict_ill", action="store_true", default=True,
                    help="F3, the suite default since fix round 2 (main session 2026-11-08): no torch-CPU baseline for the "
                         "LN-backward outputs in the large-offset groups (t16_common.STRICT_LN) + the expose recipe for every "
                         "arm / T16f in ill groups")
    ap.add_argument("--no-strict-ill", dest="strict_ill", action="store_false",
                    help="the rule before F3 (for comparison only)")
    a = ap.parse_args()
    if a.strict_ill:
        STRICT_ILL[:] = [True]
        GC.STRICT_LN[:] = [True]
    WGRAD_SEL[:] = [m for m in a.wgrad_modes.split(",") if m]
    if any(m not in WGRAD_MODES for m in WGRAD_SEL):
        raise SystemExit(f"--wgrad-modes: {WGRAD_SEL} not within {WGRAD_MODES}")
    parts = [x for x in a.part.split(",") if x]
    res = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": GC.RULE + ("+strict_ill" if a.strict_ill else ""),
           "kink_rule": GC.KINK_RULE, "loadavg": os.getloadavg(), "parts": {},
           "candidate": a.candidate, "api": bwd_api_status(), "wgrad_modes_run": list(WGRAD_SEL),
           "wgrad_modes_not_run": [m for m in WGRAD_MODES if m not in WGRAD_SEL],
           **TC.judging_env()}          # fix round 6 part A6 (M6-52 (b)): the header's judging_env, taken at start
    cpu_ok = ("teeth", "verdict", "refcheck") + (("grid", "mutation") if a.candidate == "mock" else ())
    if any(p_ not in cpu_ok for p_ in parts) and not GC.mps_ok():   # part records; only the CPU parts run
        why = PT.REASONS["skipMps"] if os.environ.get("SKIP_MPS") == "1" else PT.REASONS["noMps"]
        res["parts"].update({p_: PT.part_skipped(why, []) for p_ in parts if p_ not in cpu_ok})
        parts = [p_ for p_ in parts if p_ in cpu_ok]
    res["skippedParts"] = ["parts." + p_ for p_ in PT.skipped_parts(res["parts"])]
    ok = True
    for p_ in parts:
        t0 = time.time()
        try:
            if p_ == "refcheck":
                r = part_refcheck()
            elif p_ == "teeth":
                r = part_teeth([x for x in a.cases.split(",") if x], [x for x in a.groups.split(",") if x])
            elif p_ == "grid":
                r = part_grid([x for x in a.configs.split(",") if x] or None, a.max_b or None, a.min_b or None, a.groups,
                              a.candidate, a.tunings)
            elif p_ == "mutation":
                r = part_mutation(a.candidate, a.paths)
            elif p_ == "seeds":
                r = part_seeds([x for x in a.cases.split(",") if x], [x for x in a.groups.split(",") if x], a.n_seeds)
            elif p_ == "limits":
                r = part_limits([x for x in a.configs.split(",") if x])
            elif p_ == "opcheck":
                r = part_opcheck()
            elif p_ == "gate":
                r = part_gate()
            elif p_ == "determinism":
                r = part_determinism([x for x in a.configs.split(",") if x])
            elif p_ == "mmrepro":
                r = part_mmrepro()
            elif p_ == "compile":
                r = part_compile()
            elif p_ == "verdict":
                r = part_verdict(a.verdict_tag or a.tag)
            else:
                raise ValueError(p_)
        except API.ApiMissing as e:
            r = {"ok": False, "needs_impl": str(e)}
            NEEDS_IMPL.append(str(e))
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": repr(e)[:600], "tb": traceback.format_exc()[-2000:]}
        r["seconds"] = round(time.time() - t0, 1)
        res["parts"][p_] = r
        ok &= bool(r.get("ok"))
        print(f"{p_}: ok={r.get('ok')} ({r['seconds']} s)" + (f" needs_impl={r['needs_impl']}" if r.get("needs_impl") else ""),
              flush=True)
    res["needs_impl"] = sorted(set(NEEDS_IMPL))
    # R6 (fix round 2): the largest value of torch.mps.driver_allocated_memory() sampled at free_mps() calls (not a peak)
    res["mps_driver_allocated_max_sampled_GB"] = round(GC.MPS_PEAK[0] / 1e9, 3)
    res["max_rss_GB_self"] = round(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1e9, 3)
    res["ok"] = bool(ok)
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    pth = out_path(parts or ["none"], a.tag)
    PT.write_json(pth, res, default=str)   # scrubbed
    print("wrote", pth, "ok=", ok, "needs_impl=", res["needs_impl"])
    if ok:
        return 0
    return 3 if res["needs_impl"] else 1


if __name__ == "__main__":
    sys.exit(main())
