"""T15f tuner (step 1b, DESIGN-metal.md §3.8): the auto-tuner of nnx_tfm.metal.tune. (t15_rule.py also calls itself "T15f"; this
file is the tuner's part.) Needs MPS for every part except noise / spill / cache (run it through runs/metal-tfm/gpulock.py).

Parts (--part, comma list; default all):
  noise    noise_win on synthetic timings: a win needs >= TUNE_WIN in EVERY one of >= TUNE_CONFIRM measurements
  spill    SpillTracker on synthetic timings: a step > TUNE_SPILL x the next smaller one is dropped, with every point larger than
           it along one tile axis (other axes equal), in any recording order; exactly TUNE_SPILL x is not a spill; other points
           are untouched
  cache    store -> lookup through a JSON file (memory cleared) gives the same Tuning; the key separates shape, RunShape class
           (C, K, n_max, B bucket), hardware id, library sha and train / infer; an entry that no longer passes config.check is
           ignored; configure() supplies the path for callers that pass none (the model entry); a corrupt file reads as empty
  winner   tune() on P (B 64) with a synthetic timer that makes (a) a debug.mutation candidate (cand_no_self, wrong outputs) and
           (b) a correct candidate look faster: (a) must be rejected by the reference check, (b) accepted; the spill rule must
           drop the synthetic spill line (ln_mm.sg 1, rows >= 16 at 2.5x) without timing all of it; the accepted Tuning is
           re-checked independently with this test suite's own §7 rule (t15_metal_fwd: reference_set / compare / Pool, groups
           gauss/w1, wiz/w3, offset_1e4, B 3 and 17, kv_only when K > 0, train + infer)
  budget   real timing, P dims with B 64: elapsed <= budget_s + the longest single step (a step starts only if its estimate
           fits; the first screen / confirm has no estimate), every candidate after the budget ran out is "not timed (budget)"
  limits   every Tuning produced here (and every entry of --caches files): config.check ok, check_values ok, each forward kernel
           on its planned path fits (reg_fit / row_kernel_fit / kernel_fast_fit / tiled_fit), compiled pipelines within
           threads and threadgroup memory (hw.py and the Tuning's own budget), acc_max <= limits.ACC_MAX_HARD
  model    TfmModel(block_backend="metal", metal_tuning="tune") + tune.configure(cache=..., budget_s=...): metal_prepare tunes
           (info tuning_source "tuned") and writes the file; a new model with metal_tuning="cached" (tune memory cleared) reads
           it ("cache") and runs Metal with the same Tuning; outputs match the torch model within the §7 rule (baseline:
           torch CPU float32)
  recheck  every entry of the --caches files (the step-1b tuner runs): the independent grid-style recheck as in "winner"
  aa       (step 1b round 2, verify T1) real timing: P's default plan against itself through the tuner's own measurement and
           noise rule (A/A threshold, TUNE_CONFIRM confirmations), stage sets f3 and f1+f2+f3: 0 false wins of 8 trials
Round 2 also: noise covers the A/A threshold; cache covers crafted entries with frozen fields (debug.* / save.* / fp_contract /
tg_mem_bytes / acc_max) and a file newer than memory; budget runs 25 s and 5 s; model checks train / infer entries and the B
bucket; recheck adds const_rows / scores_1e4, infer == train bits and a bit-identical second run.
Usage: python -B tests/t15_tuner.py [--part ...] [--caches a.json,b.json] [--tag T] -> ../common/tests/out/t15_tuner[_T].json"""

import argparse
import json
import os
import resource
import sys
import tempfile
import time
import traceback

import torch

import t15_common as TC

sys.path.insert(0, os.path.join(TC.HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (scrubbed result writes, skip records)
sys.path.insert(0, os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import metal as M  # noqa: E402
from nnx_tfm.metal import config as CF, defaults as DF, hw, limits as LM, plan as PL  # noqa: E402

T = sys.modules["nnx_tfm.metal.tune"]
G = TC.GRID_BY_NAME
PARTS = ("noise", "spill", "cache", "winner", "budget", "limits", "model", "recheck", "aa")
PRODUCED = []          # (label, shape, run, Tuning) for the limits part


def shape_of(g):
    return M.BlockShape(d=g["d"], H=g["H"], dh=g["dh"], h=g["h"], ffn=g["ffn"], attn_bias=g["attn_bias"],
                        ffn_bias=g["ffn_bias"], eps=g["eps"])


# ------------------------------------------------------------------------------------------------ noise
def part_noise():
    w = DF.TUNE_WIN
    n = DF.TUNE_CONFIRM
    cases = [("all 6% faster", [(0.94, 1.0)] * n, True),
             ("exactly TUNE_WIN in all", [(1.0 - w, 1.0)] * n, True),
             ("one 4% faster", [(0.94, 1.0)] * (n - 1) + [(0.96, 1.0)], False),
             ("one slower", [(0.80, 1.0)] * (n - 1) + [(1.02, 1.0)], False),
             ("only one measurement", [(0.5, 1.0)], False),
             ("one fewer than TUNE_CONFIRM", [(0.5, 1.0)] * (n - 1), False),
             ("noisy best: 6% in ratio", [(0.94 * 1.3, 1.3), (0.94 * 0.7, 0.7)] + [(0.94, 1.0)] * (n - 2), True),
             ("equal", [(1.0, 1.0)] * n, False),
             ("last loses", [(0.9, 1.0)] * (n - 1) + [(0.99, 1.0)], False)]
    rows = [{"case": c, "want": want, "got": T.noise_win(p)} for c, p, want in cases]
    # verify T1: the A/A-based threshold
    quiet = [1.0, 1.01, 0.99, 1.0, 1.005, 0.995]
    loud = [0.86, 1.13, 0.95, 1.05, 0.90, 1.22]
    rq, rl = T.required_win(quiet), T.required_win(loud)
    rows.append({"case": "quiet A/A: required win = TUNE_WIN", "want": True, "got": abs(rq - w) < 1e-12})
    hw_ = T.aa_halfwidth(loud)
    rows.append({"case": "loud A/A: required win = TUNE_AA_MULT x IQR half-width", "want": True,
                 "got": abs(rl - DF.TUNE_AA_MULT * hw_) < 1e-12 and rl > w, "required": rl})
    rows.append({"case": "6% wins vs a loud A/A threshold: lost", "want": False, "got": T.noise_win([(0.94, 1.0)] * n, win=rl)})
    for r in rows:
        r["ok"] = r["want"] == r["got"]
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "TUNE_WIN": w, "TUNE_CONFIRM": n}


def part_aa(trials=8):
    """Verify T1 on real timing (GPU): the default plan of P (B 1024) against ITSELF through the tuner's own measurement and
    noise rule (required win from TUNE_AA_PAIRS A/A measurements, then TUNE_CONFIRM confirmations per trial), per stage set
    f3 and f1+f2+f3: the number of trials that pass as a "win" (false wins) must be 0 of `trials`."""
    g = G["P"]
    shape = shape_of(g)
    run = M.RunShape(B=1024, C=22, K=1)
    tun = CF.Tuning.default_for(shape, run)
    e, why = PL.plan_block(shape, run, tun, tuning_source="t15f aa")
    meas = T.GpuMeasure(shape, run, True)
    rows = []
    for stages in (("f3",), ("f1", "f2", "f3")):
        aa = []
        for _ in range(DF.TUNE_AA_PAIRS):
            a, b = meas.compare(e, e, stages, DF.TUNE_REPS)
            aa.append(a / b)
        win = T.required_win(aa)
        wins, ratios = 0, []
        for _ in range(trials):
            pairs = []
            for _ in range(DF.TUNE_CONFIRM):
                pairs.append(meas.compare(e, e, stages, DF.TUNE_REPS))
                if not T.noise_win(pairs[-1:], win=win, need=1):
                    break
            ratios.append([a / b for a, b in pairs])
            wins += bool(T.noise_win(pairs, win=win))
        old = sum(1 for rs in ratios for r_ in rs if r_ <= 1 - DF.TUNE_WIN)
        rows.append({"stages": list(stages), "aa_ratios": aa, "required_win": win, "false_wins": wins, "trials": trials,
                     "single_measurements_below_old_threshold": old, "n_measurements": sum(len(r_) for r_ in ratios),
                     "ratios": ratios, "ok": wins == 0})
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "load": os.getloadavg()}


# ------------------------------------------------------------------------------------------------ spill
def part_spill():
    rows = []
    S = DF.TUNE_SPILL

    def tr_with(order, times):
        tr = T.SpillTracker(("rows", "cols"))
        for p in order:
            tr.record(p, times[(p["rows"], p["cols"], p["sg"])])
        return tr
    pts = [{"rows": r, "cols": c, "sg": g} for r in (8, 16, 32, 64) for c in (16, 32) for g in (1, 2)]
    times = {(p["rows"], p["cols"], p["sg"]): 1.0 for p in pts}
    # line (cols 16, sg 1): 8 -> 1.0, 16 -> 0.9, 32 -> 2.0 (> 2 x 0.9: spill), 64 -> 1.0 (blocked anyway)
    times[(16, 16, 1)], times[(32, 16, 1)], times[(64, 16, 1)] = 0.9, 2.0, 1.0
    # line (cols 16, sg 2): 32 -> exactly S x 16's time: not a spill
    times[(16, 16, 2)], times[(32, 16, 2)] = 1.0, S * 1.0
    # cols axis: (rows 8, sg 2): cols 16 -> 1.0, cols 32 -> 2.5: spill along cols
    times[(8, 32, 2)] = 2.5
    # dropped: the two spilled points and every point larger than one of them along one tile axis (other axes equal):
    # (32, 16, 1) -> rows 64 (64, 16, 1), cols 32 (32, 32, 1); (8, 32, 2) -> rows 16 / 32 / 64 at cols 32, sg 2
    for name, order in (("ascending", pts), ("descending", list(reversed(pts))),
                        ("interleaved", pts[::2] + pts[1::2])):
        tr = tr_with(order, times)
        want_blocked = {(32, 16, 1), (64, 16, 1), (32, 32, 1), (8, 32, 2), (16, 32, 2), (32, 32, 2), (64, 32, 2)}
        got = {(p["rows"], p["cols"], p["sg"]) for p in pts if tr.blocked(p)}
        rows.append({"order": name, "blocked": sorted(got), "want": sorted(want_blocked), "ok": got == want_blocked})
    # blocking before timing: once 16 -> 32 spilled, 64 is blocked without a time
    tr = T.SpillTracker(("rows",))
    tr.record({"rows": 16, "cols": 16}, 1.0)
    tr.record({"rows": 32, "cols": 16}, 2.01)
    b64 = tr.blocked({"rows": 64, "cols": 16})
    b64_other = tr.blocked({"rows": 64, "cols": 32})
    rows.append({"case": "64 blocked untimed, other line free", "blocked_64": bool(b64), "blocked_other": bool(b64_other),
                 "ok": bool(b64) and not b64_other})
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "TUNE_SPILL": S}


# ------------------------------------------------------------------------------------------------ cache
def part_cache():
    rows = []
    g = G["P"]
    shape = shape_of(g)
    run = M.RunShape(B=1000, C=22, K=1)
    tun = CF.Tuning.default_for(shape, run).override({"ln_mm.rows": 16, "ffn.cols": 8})
    d = tempfile.mkdtemp(prefix="t15f_cache_")
    path = os.path.join(d, "metal-tune.json")
    T._MEM.clear()
    T.store(shape, run, tun, {"note": "t15f"}, cache=path)
    T._MEM.clear()
    got = T.lookup(shape, run, cache=path)
    rows.append({"case": "round trip through the file", "ok": got == tun, "lookup": dict(T.LAST_LOOKUP)})
    T._MEM.clear()
    rows.append({"case": "same B bucket (1000 -> 1024) hits", "ok": T.lookup(shape, M.RunShape(B=600, C=22, K=1), cache=path) == tun})
    for nm, sh2, run2, tr in (("other B bucket", shape, M.RunShape(B=1500, C=22, K=1), True),
                              ("other C", shape, M.RunShape(B=1000, C=21, K=1), True),
                              ("other K", shape, M.RunShape(B=1000, C=22, K=2), True),
                              ("other shape (h)", M.BlockShape(d=64, H=8, dh=8, h=86, ffn="qswiglu"), run, True),
                              ("infer instead of train", shape, run, False)):
        T._MEM.clear()
        rows.append({"case": nm + " misses", "ok": T.lookup(sh2, run2, cache=path, train=tr) is None})
    # library sha / hardware id are part of the key
    for attr, nm in (("_LIB", "library sha"), ("_HW", "hardware id")):
        T._MEM.clear()
        lst = getattr(T, attr)
        old = list(lst)
        lst[:] = ["something-else"]
        miss = T.lookup(shape, run, cache=path) is None
        lst[:] = old
        rows.append({"case": f"other {nm} misses", "ok": miss})
    kf = json.loads(T.cache_key(shape, run))
    rows.append({"case": "key fields", "ok": set(kf) >= {"hardware", "library_sha256", "shape", "run", "train", "torch", "macos"}
                 and kf["run"] == {"C": 22, "K": 1, "n_max": 24, "B_bucket": 1024}, "key": kf})
    # an entry that no longer validates is ignored
    with open(path) as f:
        dd = json.load(f)
    k = T.cache_key(shape, run)
    dd[k]["tuning"]["ln_mm.rows"] = 12      # not a multiple of 8
    with open(path, "w") as f:
        json.dump(dd, f)
    T._MEM.clear()
    bad = T.lookup(shape, run, cache=path)
    rows.append({"case": "invalid entry ignored", "ok": bad is None and T.LAST_LOOKUP.get("used") is False,
                 "lookup": dict(T.LAST_LOOKUP)})
    # verify T3: a crafted entry with a field the tuner never sets (debug.stub / debug.mutation / save.* / acc_max ...) is rejected,
    # and store() refuses such a Tuning
    for fld, val in (("debug.stub", True), ("debug.mutation", "cand_no_self"), ("debug.nan_fill", True), ("save.hid", "recompute"),
                     ("fp_contract", "fast"), ("acc_max", 8)):
        T.store(shape, run, tun, {"note": "t15f"}, cache=path)
        with open(path) as f:
            dd = json.load(f)
        dd[k]["tuning"][fld] = val
        with open(path, "w") as f:
            json.dump(dd, f)
        T._MEM.clear()
        got_ = T.lookup(shape, run, cache=path)
        try:
            T.store(shape, run, tun.override({fld: val}), {"note": "t15f crafted"}, cache=os.path.join(d, "crafted.json"))
            refused = False
        except ValueError:
            refused = True
        rows.append({"case": f"crafted entry {fld}={val!r} rejected; store refuses it", "ok": got_ is None and refused,
                     "lookup": dict(T.LAST_LOOKUP)})
    # verify T7: a newer file wins over this process's memory
    T.store(shape, run, tun, {"note": "t15f"}, cache=path)
    tun2 = CF.Tuning.default_for(shape, run).override({"ln_mm.rows": 8})
    with open(path) as f:
        dd = json.load(f)
    dd[k]["tuning"] = tun2.to_flat()
    time.sleep(0.01)
    with open(path, "w") as f:
        json.dump(dd, f)
    rows.append({"case": "a file changed after the memory entry wins", "ok": T.lookup(shape, run, cache=path) == tun2})
    # configure() supplies the path
    T.store(shape, run, tun, {"note": "t15f"}, cache=path)
    T._MEM.clear()
    prev = T.configure(cache=path)
    try:
        rows.append({"case": "configure() path used when cache=None", "ok": T.lookup(shape, run) == tun})
    finally:
        T.configure(**prev)
    T._MEM.clear()
    rows.append({"case": "no path, empty memory: miss", "ok": T.lookup(shape, run) is None})
    with open(path, "w") as f:
        f.write("{not json")
    rows.append({"case": "corrupt file reads as empty", "ok": T.lookup(shape, run, cache=path) is None})
    T._MEM.clear()
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "dir": d}


# ------------------------------------------------------------------------------------------------ independent recheck
def independent_recheck(g, C, K, tun, Bs=(3, 17), groups=("gauss/w1", "wiz/w3", "offset_1e4", "const_rows", "scores_1e4"), seed=4242):
    """The tuned Tuning through t15_metal_fwd's own §7 machinery (reference_set / run_metal / compare / Pool, rule d1), plus
    (verify C4) the inference y bit-equal to the training y and a second training run bit-identical. -> (ok, rows)."""
    import t15_metal_fwd as F
    ov = tun.to_flat()
    rows, ok = [], True
    for B in Bs:
        kvs = (False, True) if K else (False,)
        for kv in kvs:
            for gi, gname in enumerate(groups):
                cs = seed + 97 * B + 13 * gi + (5 if kv else 0)
                x, p, info = TC.draw_input(g, B, C, K, gname, cs)
                L = TC.arm_lanes(g, B, C, K, kv, ov)[0]       # fix round 5 part C (deviation 98): the tuned Tuning's lanes
                Rf, base = F.reference_set(g, B, C, K, kv, x, p, gname, lanes=L)
                pool = F.Pool(g, B, C, K, kv, gname, cs, lanes=L)
                y, saved, t, (cok, reason, path) = F.run_metal(F.API.metal(), g, B, C, K, kv, x, p, ov)
                rec = {"B": B, "kv_only": kv, "group": gname}
                if not cok:
                    rec.update(ok=False, error=f"check refused: {reason}")
                else:
                    same = t.to_flat() == tun.to_flat()
                    fails, metrics = F.compare(y, saved, Rf, base, kv, extra=pool.runner(F.API.metal(), ov), group=gname)
                    y_inf = F.run_metal_infer(F.API.metal(), g, B, C, K, kv, x, p, t)
                    fi, _ = F.compare(y_inf, {}, Rf, base, kv, extra=pool.runner(F.API.metal(), ov, infer_tuning=t),
                                      group=gname)
                    fails += [f"infer:{f}" for f in fi]
                    if not F.bits_equal(y_inf, y):
                        fails.append("infer y != train y")
                    y2, saved2, _, _ = F.run_metal(F.API.metal(), g, B, C, K, kv, x, p, ov)
                    if not (F.bits_equal(y2, y) and all(F.bits_equal(saved2[k_], v_) for k_, v_ in saved.items()
                                                        if torch.is_tensor(v_))):
                        fails.append("second run not bit-identical")
                    del y2, saved2
                    if not same:
                        fails.append("the planned Tuning differs from the tuned one")
                    rec.update(ok=not fails, fails=fails, path=path,
                               worst_einf_ratio=max([v["einf"] / v["boundinf"] for v in metrics.values()
                                                     if isinstance(v, dict) and "einf" in v] or [0]))
                    del y, saved, y_inf
                    F.free_mps()
                ok &= rec["ok"]
                rows.append(rec)
    return ok, rows


# ------------------------------------------------------------------------------------------------ winner
class Synth:
    """Synthetic timer: compare(e_c, e_b, ...) -> (f(e_c.tuning), f(e_b.tuning))."""

    def __init__(self, f):
        self.f = f
        self.calls = 0

    def compare(self, e_c, e_b, stages, reps, abort=None):
        self.calls += 1
        return self.f(e_c.tuning), self.f(e_b.tuning)


def part_winner():
    g = G["P"]
    shape = shape_of(g)
    run = M.RunShape(B=64, C=22, K=1)
    base = CF.Tuning.default_for(shape, run)
    good_ov = {"attn.heads": base.attn.heads // 2}
    mut_ov = {"debug.mutation": "cand_no_self"}

    def f(t):
        if t.debug.mutation == "cand_no_self":
            return 0.6
        if not t.ln_mm.reg_form and t.ln_mm.sg == 1 and t.ln_mm.rows == 8 and t.ln_mm.cols >= 32:
            return 2.5                                   # a synthetic spill along cols (16 -> 32) on the line rows 8, sg 1
        if t.attn.heads == good_ov["attn.heads"] and t.attn.samples == base.attn.samples:
            return 0.8
        return 1.0
    syn = Synth(f)
    d = tempfile.mkdtemp(prefix="t15f_winner_")
    cache = os.path.join(d, "metal-tune.json")
    t0 = time.time()
    best = T.tune(shape, run, budget_s=90, cache=cache, _measure=syn, _extra={"f2": [mut_ov, good_ov]})
    rec = T.last_record(shape, run)
    PRODUCED.append(("winner", shape, run, best))
    acc = rec["accepted"]
    rej = rec["rejected"]
    rows = []
    rows.append({"case": "mutated candidate rejected by the reference check",
                 "ok": any(r["fields"].get("debug.mutation") == "cand_no_self" and r["check"]["fails"] for r in rej)
                 and best.debug.mutation == "",
                 "rejected": [{"fields": r["fields"], "fails": r["check"].get("fails")} for r in rej]})
    rows.append({"case": "correct faster candidate accepted", "ok": best.attn.heads == good_ov["attn.heads"],
                 "accepted": [{k: a[k] for k in ("coord", "variant", "fields", "ratios")} for a in acc]})
    sp = [c for c in rec["candidates"] if c["variant"] == "f1_tg" and c["fields"].get("ln_mm.sg") == 1
          and c["fields"].get("ln_mm.rows") == 8 and c["fields"].get("ln_mm.cols", 0) >= 32]
    dropped = [c for c in sp if c.get("verdict") == "dropped"]
    untimed = [c for c in dropped if "screen" not in c]
    bad = [c for c in sp if c.get("verdict") not in ("dropped", "not timed (budget)", "invalid")]
    rows.append({"case": "spill line dropped (some without timing), none a finalist", "ok": bool(dropped) and bool(untimed) and not bad,
                 "n_line": len(sp), "n_dropped": len(dropped), "n_untimed": len(untimed),
                 "verdicts": [(c["fields"], c.get("verdict"), c.get("why")) for c in sp]})
    ok_ind, ind = independent_recheck(g, 22, 1, best)
    rows.append({"case": "accepted Tuning passes the independent §7 recheck", "ok": ok_ind, "rows": ind})
    rows.append({"case": "every accepted winner was reference-checked", "ok": all(
        c.get("check", {}).get("ok") for c in rec["candidates"] if c.get("verdict") == "accepted")})
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "seconds_tune": round(time.time() - t0, 1),
            "verdict_counts": rec["verdict_counts"], "synthetic_calls": syn.calls,
            "check_default": rec.get("check_default")}


# ------------------------------------------------------------------------------------------------ budget
def part_budget(budget_s=25.0, small_s=5.0):
    """Both budgets (verify T6: also one far below the default's reference check): elapsed <= budget + the longest step."""
    a = _budget_one(budget_s)
    b = _budget_one(small_s)
    return {"ok": a["ok"] and b["ok"], "budget": a, "small_budget": b}


def _budget_one(budget_s):
    g = G["P"]
    shape = shape_of(g)
    run = M.RunShape(B=64, C=22, K=1)
    t0 = time.perf_counter()
    best = T.tune(shape, run, budget_s=budget_s, cache=None)
    wall = time.perf_counter() - t0
    rec = T.last_record(shape, run)
    PRODUCED.append(("budget", shape, run, best))
    max_step = max([v["max_s"] for v in rec["steps"].values()] or [0.0])
    after = [c for c in rec["candidates"] if c.get("verdict") == "not timed (budget)"]
    ok = wall <= budget_s + max_step + 0.5 and rec["elapsed_s"] <= budget_s + max_step
    return {"ok": bool(ok), "budget_s": budget_s, "wall_s": wall, "elapsed_s": rec["elapsed_s"], "max_step_s": max_step,
            "steps": rec["steps"], "not_timed": len(after), "verdict_counts": rec["verdict_counts"],
            "accepted": [{k: a[k] for k in ("coord", "variant", "fields", "ratios")} for a in rec["accepted"]],
            "load": os.getloadavg()}


# ------------------------------------------------------------------------------------------------ limits
def limits_of(label, shape, run, tun):
    probs = []
    ok, why, _ = CF.check(shape, run, tun)
    if not ok:
        probs.append(f"config.check: {why}")
    w = tun.check_values()
    if w:
        probs.append(f"check_values: {w}")
    if tun.acc_max > LM.ACC_MAX_HARD:
        probs.append(f"acc_max {tun.acc_max} > {LM.ACC_MAX_HARD}")
    pth, _ = CF.paths(shape, run, tun)
    for k in CF.KERNELS_FWD:
        if pth[k] == "fast":
            if k == "ff2" and tun.ffn.fuse_ff2:
                continue
            why = CF.kernel_fast_fit(k, shape, run, tun)
        else:
            why = CF.tiled_fit(k, shape, run, tun)
        if why:
            probs.append(f"{k} ({pth[k]}): {why}")
    for pre in ("ln_mm", "ffn", "ff2"):
        t = getattr(tun, pre)
        if t.reg_form and pth.get(pre) == "fast" and not (pre == "ff2" and tun.ffn.fuse_ff2):
            need = T.reg_need(pre, shape, t)
            if need is None or need > t.reg_tiles:
                probs.append(f"{pre}: reg layout needs {need} fragments > reg_tiles {t.reg_tiles}")
    e, why = PL.plan_block(shape, run, tun)
    if e is None:
        probs.append(f"plan: {why}")
    else:
        if not e.pipeline:
            w = PL.compile_check(e)
            if w:
                probs.append(w)
        for name, p in e.pipeline.items():
            if p["static_thread_group_memory_length"] > min(hw.TG_MEM_BYTES, tun.tg_mem_bytes):
                probs.append(f"{name}: tg memory {p['static_thread_group_memory_length']} B over budget")
            if p["threads"] > p["max_threads_per_threadgroup"]:
                probs.append(f"{name}: {p['threads']} threads > pipeline max {p['max_threads_per_threadgroup']}")
    return {"label": label, "ok": not probs, "problems": probs, "paths": pth}


def load_caches(paths):
    out = []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        for k, rec in d.items():
            kf = json.loads(k)
            s = kf["shape"]
            shape = M.BlockShape(**s)
            run = M.RunShape(B=kf["run"]["B_bucket"], C=kf["run"]["C"], K=kf["run"]["K"], n_max=kf["run"]["n_max"])
            tun = CF.Tuning.from_flat(rec["tuning"])
            out.append((os.path.basename(p), shape, run, tun, rec))
    return out


def part_limits(caches):
    rows = [limits_of(lb, s, r, t) for lb, s, r, t in PRODUCED]
    for lb, s, r, t, _ in load_caches(caches):
        rows.append(limits_of(lb, s, r, t))
    return {"ok": bool(rows) and all(r["ok"] for r in rows), "rows": rows, "n": len(rows)}


# ------------------------------------------------------------------------------------------------ model
def part_model():
    g = G["P"]
    C, K, B = 22, 1, 64
    cfg = TC.model_cfg(g, C, layers=2)
    d = tempfile.mkdtemp(prefix="t15f_model_")
    cache = os.path.join(d, "metal-tune.json")
    prev = T.configure(cache=cache, budget_s=20)
    rows = []
    T._MEM.clear()                       # earlier parts tuned the same (shape, run class) in this process
    try:
        torch.manual_seed(5)
        m_t = nt.TfmModel(cfg, block_backend="torch").to("mps").eval()
        TC.rerandomize(m_t, torch.Generator().manual_seed(6))
        m1 = nt.TfmModel(cfg, block_backend="metal", metal_tuning="tune").to("mps").eval()
        m1.load_state_dict(m_t.state_dict())
        t0 = time.time()
        key1 = m1.metal_prepare(B, C, K, train=False)
        i1 = m1.block_backend_info()
        rows.append({"case": "tune model: metal_prepare tunes and writes the file", "ok": bool(key1) and i1.get("tuning_source") == "tuned"
                     and os.path.exists(cache), "tuning_source": i1.get("tuning_source"), "seconds": round(time.time() - t0, 1)})
        tun1 = CF.Tuning.from_flat(i1["tuning"])
        T._MEM.clear()
        m2 = nt.TfmModel(cfg, block_backend="metal", metal_tuning="cached").to("mps").eval()
        m2.load_state_dict(m_t.state_dict())
        gen = torch.Generator().manual_seed(7)
        xc = torch.randn(B, 4 * C, generator=gen).to("mps")
        xk = torch.randn(B, K, 4, generator=gen).to("mps")
        with torch.no_grad():
            o2 = m2(xc, xk)
            ot = m_t(xc, xk)
            oc = nt.TfmModel(cfg).eval()
            oc.load_state_dict({k: v.cpu() for k, v in m_t.state_dict().items()})
            ocpu = oc(xc.cpu(), xk.cpu())
            m64 = nt.TfmModel(cfg).double().eval()
            m64.load_state_dict({k: v.cpu().double() for k, v in m_t.state_dict().items()})
            R = TC.load_reference()
            ref = R.model_forward(m64, xc.cpu().double(), xk.cpu().double())
        i2 = m2.block_backend_info()
        rows.append({"case": "cached model reads the file", "ok": i2.get("used") == "metal" and i2.get("tuning_source") == "cache"
                     and CF.Tuning.from_flat(i2["tuning"]) == tun1, "tuning_source": i2.get("tuning_source"),
                     "used": i2.get("used")})
        rr = TC.rule(o2.cand.cpu(), ref["cand"], [("torch_cpu", ocpu.cand), ("torch_mps", ot.cand.cpu())], tensor="cand")
        # fix round 5 (E2, recheck 4 R4-1 / T4-6): baselines named (an unnamed baseline now fails closed)
        rows.append({"case": "cached model output within the §7 rule (baselines torch CPU / MPS f32)", "ok": rr["ok"],
                     "rule": rr})
        PRODUCED.append(("model", M.BlockShape.from_model(m1), M.RunShape(B=B, C=C, K=K), tun1))
        # verify T4: the inference model uses the inference entry (train=False), never a training-only entry; T5: another B
        # bucket is not served by the prepared Tuning of this one
        shape = M.BlockShape.from_model(m1)
        run = M.RunShape(B=B, C=C, K=K)
        tun_inf = CF.Tuning.default_for(shape, run).override({"ln_mm.rows": 16})
        tun_tr = CF.Tuning.default_for(shape, run).override({"ln_mm.rows": 8})
        for nm, entries, want in (("inference-only entry used by an inference model", [(False, tun_inf)], tun_inf),
                                  ("training-only entry not used by an inference model", [(True, tun_tr)], None)):
            cdir = os.path.join(d, nm.split()[0] + ".json")
            T._MEM.clear()
            for tr, tt in entries:
                T.store(shape, run, tt, {"note": "t15f model"}, cache=cdir, train=tr)
            T._MEM.clear()
            T.configure(cache=cdir, budget_s=20)
            m3 = nt.TfmModel(cfg, block_backend="metal", metal_tuning="cached").to("mps").eval()
            m3.load_state_dict(m_t.state_dict())
            with torch.no_grad():
                m3(xc, xk)
            i3 = m3.block_backend_info()
            used = CF.Tuning.from_flat(i3["tuning"])
            good = (i3.get("tuning_source") == "cache" and used == want) if want is not None else \
                (i3.get("tuning_source", "").startswith("default") and used != tun_tr)
            rows.append({"case": nm, "ok": bool(good), "tuning_source": i3.get("tuning_source")})
        T._MEM.clear()
        T.configure(cache=os.path.join(d, "bucket.json"), budget_s=20)
        T.store(shape, run, tun_inf, {"note": "t15f bucket"}, train=False)
        T._MEM.clear()
        m4 = nt.TfmModel(cfg, block_backend="metal", metal_tuning="tune").to("mps").eval()
        m4.load_state_dict(m_t.state_dict())
        m4.metal_prepare(B, C, K, train=False)
        with torch.no_grad():
            m4(xc[:8], xk[:8])
        i4 = m4.block_backend_info()
        rows.append({"case": "prepared at B 64 does not serve B 8 (other bucket)", "ok": i4.get("tuning_source") != "cache"
                     or CF.Tuning.from_flat(i4["tuning"]) != tun_inf, "tuning_source": i4.get("tuning_source")})
    finally:
        T.configure(**prev)
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


# ------------------------------------------------------------------------------------------------ recheck
def part_recheck(caches):
    rows, ok = [], True
    by_shape = {(g["d"], g["H"], g["dh"], g["h"], g["ffn"]): g for g in TC.GRID}
    for lb, shape, run, tun, rec in load_caches(caches):
        g = by_shape.get((shape.d, shape.H, shape.dh, shape.h, shape.ffn))
        if g is None:
            g = {"name": "custom", "d": shape.d, "H": shape.H, "dh": shape.dh, "h": shape.h, "ffn": shape.ffn,
                 "attn_bias": shape.attn_bias, "ffn_bias": shape.ffn_bias, "eps": shape.eps}
        good, rr = independent_recheck(g, run.C, run.K, tun, Bs=(3,))
        rows.append({"cache": lb, "config": rec.get("timings", {}).get("config"), "C": run.C, "K": run.K, "ok": good,
                     "tuned_vs_default": rec.get("timings", {}).get("tuned_vs_default"), "rows": rr})
        ok &= good
    return {"ok": bool(ok) and bool(rows), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default=",".join(PARTS))
    ap.add_argument("--caches", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    parts = [p for p in a.part.split(",") if p]
    caches = [c for c in a.caches.split(",") if c]
    # fix round 6 part B1 (CheckA2 CK2-1, M6-52 (b)): the header's judging_env, taken at start
    res = {"parts": {}, "args": vars(a), "load_start": os.getloadavg(), **TC.judging_env()}
    t0 = time.time()
    for p in parts:
        t1 = time.time()
        try:
            if p == "noise":
                r = part_noise()
            elif p == "spill":
                r = part_spill()
            elif p == "cache":
                r = part_cache()
            elif p == "winner":
                r = part_winner()
            elif p == "budget":
                r = part_budget()
            elif p == "aa":
                r = part_aa()
            elif p == "limits":
                r = part_limits(caches)
            elif p == "model":
                r = part_model()
            elif p == "recheck":
                if not caches:
                    r = {"ok": True, "skipped": "no --caches given"}
                else:
                    r = part_recheck(caches)
            else:
                raise SystemExit(f"unknown part {p}")
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": PT.scrub(repr(e))[:800], "tb": PT.scrub(traceback.format_exc())[-2000:]}   # scrubbed, then cut
        r["seconds"] = round(time.time() - t1, 1)
        res["parts"][p] = r
        print(f"{p:8s} ok={r.get('ok')} ({r['seconds']} s)", flush=True)
    res["pass"] = all(r.get("ok") for r in res["parts"].values())
    res["seconds"] = round(time.time() - t0, 1)
    res["load_end"] = os.getloadavg()
    res["max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, 2)
    suffix = ("_" + a.tag) if a.tag else ""
    PT.write_json(os.path.join(TC.OUT, f"t15_tuner{suffix}.json"), res, default=str)   # scrubbed
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
