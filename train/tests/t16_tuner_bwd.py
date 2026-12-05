"""T16g (step 2-wgrad, DESIGN-metal.md §3.8): the tuner's coverage of the backward. Parts (--part, comma list; default all):
  coverage  (CPU) every Tuning field of the backward groups (bwd_ffn, bwd_qkv, bwd_mm, bwd_attn, ln_bwd, colsum, wgrad) is an
            axis of a backward coordinate (tune.VARIANTS g1 / g2 / g3 / wg: main or secondary, incl. the rows_sg / sg_ks pairs), or
            a fit-only budget the tuner sets itself (*.reg_tiles, wgrad.acc), or frozen numerics (TUNE_FROZEN_FIELDS); every axis
            value list is the BWD_CANDIDATES / TUNE_GRID list of that field; a training tune has the backward stages / coords
  cache     (CPU) the key separates train ("mode": "fwd+bwd") from infer ("fwd"); a stored training entry is found again
  winner    (GPU) tune() on P (B 64) with a synthetic timer that makes (a) a backward mutation candidate (debug.mutation
            colsum_drop_last, wrong 1-D gradients) and (b) a correct wgrad candidate (tile_i 16) look faster, as extra phase-A
            candidates of coordinate wg: (a) must be rejected by the gradient check, (b) accepted; a synthetic spill line in
            coordinate g1 (bwd_ffn rows 32, sg 4, cols >= 16 at 2.5x) must be dropped without timing all of it; the accepted
            Tuning is re-checked with the test suite's own gradient rule (t16_metal_bwd grid compare, P B 3 / 17, gauss/w1,
            offset_1e4, scores_1e4)
  recheck   (GPU) every entry of the --caches files (the step-2 tuner runs on P / B / X): config.check ok, and the independent
            gradient-rule recheck as in winner (on the entry's shape at B 3 / 17)
Usage: python -B tests/t16_tuner_bwd.py [--part ...] [--caches a.json,...] [--tag T] -> ../common/tests/out/t16_tuner_bwd[_T].json"""
import argparse
import json
import os
import sys
import tempfile
import time
import traceback

import torch

import t15_common as TC
import t16_common as GC

sys.path.insert(0, os.path.join(TC.HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (scrubbed result writes, skip records)
sys.path.insert(0, os.path.join(TC.ROOT, "python"))
from nnx_tfm import metal as M  # noqa: E402
from nnx_tfm.metal import config as CF, defaults as DF  # noqa: E402

T = sys.modules["nnx_tfm.metal.tune"]
G = TC.GRID_BY_NAME
PARTS = ("coverage", "cache", "winner", "loo", "taillong", "recheck")
BWD_GROUPS = ("bwd_ffn", "bwd_qkv", "bwd_mm", "bwd_attn", "ln_bwd", "colsum", "wgrad")
FIT_ONLY = (".reg_tiles", "wgrad.acc")


def shape_of(g):
    return M.BlockShape(d=g["d"], H=g["H"], dh=g["dh"], h=g["h"], ffn=g["ffn"], attn_bias=g["attn_bias"],
                        ffn_bias=g["ffn_bias"], eps=g["eps"])


def part_coverage():
    axes = {}
    for c in T.COORDS_BWD:
        for v in T.VARIANTS[c]:
            for a, vals in list(v.main) + list(v.sec):
                axes.setdefault(a, []).append((c, v.name, tuple(vals)))
            for f in v.base:
                axes.setdefault(f, []).append((c, v.name, ("base",)))
    covered = set()
    for a in axes:
        for suf, parts in ((".rows_sg", ("rows", "sg")), (".sg_ks", ("sg", "ksplit"))):
            if a.endswith(suf):
                covered |= {f"{a[:-len(suf)]}.{p}" for p in parts}
        covered.add(a)
    fields = [k for k in DF.DEFAULTS if k.split(".")[0] in BWD_GROUPS]
    missing, kinds = [], {}
    for k in fields:
        if k in covered:
            kinds[k] = "axis"
        elif k.endswith(FIT_ONLY):
            kinds[k] = "fit-only budget (set by the tuner)"
        elif k in DF.TUNE_FROZEN_FIELDS:
            kinds[k] = "frozen numerics"
        else:
            missing.append(k)
    bad_vals = []
    for a, uses in axes.items():
        for c, vn, vals in uses:
            if vals == ("base",):
                continue
            want = DF.BWD_CANDIDATES.get(a, DF.TUNE_GRID.get(a))
            if a.endswith(".sg_ks"):
                want = T.WGRAD_SG_KS
            if want is not None and tuple(want) != vals:
                bad_vals.append({"axis": a, "variant": vn, "values": vals, "candidates": want})
    shape = shape_of(G["P"])
    run = M.RunShape(B=64, C=22, K=1)
    flags = {"stages_bwd": list(T.STAGES_BWD), "coords_bwd": list(T.COORDS_BWD),
             "measured": {c: list(T.MEASURED[c]) for c in T.COORDS_BWD}}
    # verify N4 (step 2 fix): an axis is not a real search axis when it has one candidate value, or when it acts only together
    # with a frozen field (wgrad.ln_on_load / hid_on_load act only with save.* = recompute; save.* is frozen for the tuner)
    for k in fields:
        if kinds.get(k) != "axis":
            continue
        vals = DF.BWD_CANDIDATES.get(k, DF.TUNE_GRID.get(k))
        if k in FROZEN_WITH_SAVE:
            kinds[k] = "axis, but dead: acts only with save.* = recompute (frozen for the tuner)"
        elif vals is not None and len(tuple(vals)) < 2:
            kinds[k] = "axis with a single candidate value (not searched)"
    real = sorted(k for k, v in kinds.items() if v == "axis")
    ok = not missing and not bad_vals and all(c in T.VARIANTS for c in T.COORDS_BWD)
    return {"ok": ok, "fields": len(fields), "missing": missing, "bad_axis_values": bad_vals, "kinds": kinds,
            "n_real_axes": len(real), "not_real_axes": {k: v for k, v in kinds.items() if v != "axis"}, **flags}


FROZEN_WITH_SAVE = ("wgrad.ln_on_load", "wgrad.hid_on_load")


def part_cache():
    shape = shape_of(G["P"])
    run = M.RunShape(B=64, C=22, K=1)
    kt, ki = T.key_fields(shape, run, True), T.key_fields(shape, run, False)
    d = tempfile.mkdtemp(prefix="t16g_cache_")
    path = os.path.join(d, "c.json")
    t = CF.Tuning.default_for(shape, run, {"wgrad.tile_i": 16})
    T.store(shape, run, t, {"note": "t16g"}, cache=path, train=True)
    T._MEM.clear()
    got_t = T.lookup(shape, run, cache=path, train=True)
    got_i = T.lookup(shape, run, cache=path, train=False)
    rows = [{"case": "train key mode fwd+bwd, infer fwd", "ok": kt.get("mode") == "fwd+bwd" and ki.get("mode") == "fwd"},
            {"case": "train / infer keys differ", "ok": T.cache_key(shape, run, True) != T.cache_key(shape, run, False)},
            {"case": "stored training entry found, same Tuning", "ok": got_t is not None and got_t == t},
            {"case": "no inference entry", "ok": got_i is None}]
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


class Synth:
    def __init__(self, f):
        self.f = f
        self.calls = 0

    def compare(self, e_c, e_b, stages, reps, abort=None):
        self.calls += 1
        return self.f(e_c.tuning), self.f(e_b.tuning)


def grad_recheck(g, C, K, tun, Bs=(3, 17), groups=("gauss/w1", "offset_1e4", "scores_1e4"), seed=5151):
    """The test suite's gradient rule (t16_metal_bwd metal_candidate + t16_common compare) on a Tuning given as a full flat dict."""
    import t16_metal_bwd as TB
    flat = tun.to_flat()
    rows, ok = [], True
    for B in Bs:
        for gi, bg in enumerate(groups):
            x, p, info, dy = GC.draw_case(g, B, C, K, False, bg, seed + 64 * B + gi)
            att = GC.attn_opts(flat, g, B, C, K, False)   # fix round 5 part C (E3-c (a+) item 4, dev 98): renorm / dsum / lanes
            Rf, base = GC.reference_set(g, B, C, K, False, x, p, bg, dy, attn=att)
            pool = GC.Pool(g, B, C, K, False, bg, seed + 64 * B + gi, attn=att)
            cf, t, chk = TB.metal_candidate(M, g, B, C, K, False, flat)
            if not chk[0]:
                rows.append({"B": B, "group": bg, "ok": False, "refused": chk[1]})
                ok = False
                continue
            c = cf(x, p, dy)
            fails, met = GC.compare(c, Rf, base, bg, keep=GC.nan_keep(info, B, C, K, False), extra=pool.runner(cf), avail=())
            rows.append({"B": B, "group": bg, "ok": not fails, "fails": fails[:6], "worst": GC.worst_ratio(met)})
            ok &= not fails
            GC.free_mps()
    return ok, rows


def part_winner():
    g = G["P"]
    shape = shape_of(g)
    run = M.RunShape(B=64, C=22, K=1)
    base = CF.Tuning.default_for(shape, run)
    good_ov = {"wgrad.tile_i": 16}
    mut_ov = {"debug.mutation": "colsum_drop_last"}

    def f(t):
        if t.debug.mutation == "colsum_drop_last":
            return 0.6
        if t.bwd_ffn.sg == 4 and t.bwd_ffn.rows == 32 and t.bwd_ffn.cols >= 16 and T.CF.paths(shape, run, t)[0]["bwd_ffn"] == "fast":
            return 2.5
        if t.wgrad.tile_i == 16 and t.wgrad.mode == "kernel":
            return 0.8
        return 1.0
    syn = Synth(f)
    d = tempfile.mkdtemp(prefix="t16g_winner_")
    cache = os.path.join(d, "metal-tune.json")
    t0 = time.time()
    best = T.tune(shape, run, budget_s=200, cache=cache, _measure=syn, _extra={"wg": [mut_ov, good_ov]})
    rec = T.last_record(shape, run)
    rows = []
    rej = rec["rejected"]
    rows.append({"case": "backward mutation candidate rejected by the gradient check",
                 "ok": any(r["fields"].get("debug.mutation") == "colsum_drop_last" and r["check"].get("fails") for r in rej)
                 and best.debug.mutation == "",
                 "rejected": [{"fields": r["fields"], "fails": (r["check"].get("fails") or [])[:4]} for r in rej]})
    rows.append({"case": "correct faster wgrad candidate accepted", "ok": best.wgrad.tile_i == 16,
                 "accepted": [{k: a[k] for k in ("coord", "variant", "fields", "ratios")} for a in rec["accepted"]]})
    sp = [c for c in rec["candidates"] if c["variant"] == "g1_reg" and c["fields"].get("bwd_ffn.sg") == 4
          and c["fields"].get("bwd_ffn.rows") == 32 and c["fields"].get("bwd_ffn.cols", 0) >= 16]
    dropped = [c for c in sp if c.get("verdict") == "dropped"]
    untimed = [c for c in dropped if "screen" not in c]
    badsp = [c for c in sp if c.get("verdict") not in ("dropped", "not timed (budget)", "invalid")]
    rows.append({"case": "backward spill line dropped (some without timing), none a finalist",
                 "ok": bool(dropped) and bool(untimed) and not badsp, "n_line": len(sp), "n_dropped": len(dropped),
                 "n_untimed": len(untimed), "verdicts": [(c["fields"], c.get("verdict"), c.get("why")) for c in sp][:12]})
    rows.append({"case": "every accepted winner passed the forward + gradient check", "ok": all(
        c.get("check", {}).get("ok") for c in rec["candidates"] if c.get("verdict") == "accepted")})
    rows.append({"case": "the default's check covered gradients", "ok": bool(rec.get("check_default", {}).get("ok"))})
    ok_ind, ind = grad_recheck(g, 22, 1, best)
    rows.append({"case": "accepted Tuning passes the independent gradient-rule recheck", "ok": ok_ind, "rows": ind})
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "seconds_tune": round(time.time() - t0, 1),
            "verdict_counts": rec["verdict_counts"], "synthetic_calls": syn.calls, "tuned_vs_default": rec.get("tuned_vs_default")}


class _RecCheck:
    """A recording check (verify N1): passes everything except the simulated coupled combination (bwd_ffn.psum_tg False
    without attn.samples 1), notes every Tuning it saw."""

    def __init__(self):
        self.seen = []

    def check(self, tun):
        bad = (not tun.bwd_ffn.psum_tg) and tun.attn.samples != 1
        self.seen.append({"sha": tun.sha256(), "would_fail": bad})
        return (not bad), {"fails": ["simulated: B without A"] if bad else [], "worst_einf_over_bound": 0.0, "seconds": 0.0}


def part_loo():
    """Verify N1 (step 2 fix): A = attn.samples 1 (f2) and B = bwd_ffn.psum_tg False (g1) both win (synthetic timer: B alone
    0.5, A alone 0.7); the check accepts A and A + B but would reject B alone; leave-one-out reverts A (no gain once B is in).
    Before the fix, B alone was stored without ever being checked. Now: the stored Tuning must have passed the check (here:
    the default, after the final check rejects B alone), and the record says so (final_check)."""
    g = G["P"]
    shape = shape_of(g)
    run = M.RunShape(B=64, C=22, K=1)
    A, B_ = {"attn.samples": 1}, {"bwd_ffn.psum_tg": False}

    def f(t):
        if not t.bwd_ffn.psum_tg:
            return 0.5
        if t.attn.samples == 1:
            return 0.7
        return 1.0
    syn, chk = Synth(f), _RecCheck()
    cache = os.path.join(tempfile.mkdtemp(prefix="t16g_loo_"), "metal-tune.json")
    best = T.tune(shape, run, budget_s=60, cache=cache, train=True, _measure=syn, _check=chk, _extra={"f2": [A], "g1": [B_]})
    rec = T.last_record(shape, run)
    passed = {x["sha"] for x in chk.seen if not x["would_fail"]}
    T._MEM.clear()
    hit = T.lookup(shape, run, cache=cache, train=True)
    rows = [{"case": "both changes accepted", "ok": len(rec["accepted"]) >= 2,
             "accepted": [a["fields"] for a in rec["accepted"]]},
            {"case": "leave-one-out reverted A", "ok": any(not x.get("kept", True) for x in rec.get("leave_one_out", []))},
            {"case": "stored Tuning passed the check", "ok": best.sha256() in passed, "final_check": rec.get("final_check")},
            {"case": "stored == returned", "ok": hit is not None and hit.sha256() == best.sha256()}]
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "n_checked": len(chk.seen)}


def part_taillong():
    """Verify N5 (step 2 fix): RefCheck.check_tail_long at P B 1024 (segments of 1472 rows) passes for the default and for a
    long-segment wgrad layout (segs 2), and fails for the colsum_drop_last / bwd_drop_last_rowgroup mutations. Fix round 2
    (R5): + taillong_served (an entry served above its tuned B; the memory-capped check and the runtime fallback)."""
    g = G["P"]
    shape = shape_of(g)
    run = M.RunShape(B=1024, C=22, K=1)
    rc = T.RefCheck(shape, M.RunShape(B=64, C=22, K=1), grads=True)
    rows = []
    for nm, ov, want in (("default", {}, True), ("segs2", {"wgrad.segs": 2}, True),
                         ("mut colsum_drop_last", {"debug.mutation": "colsum_drop_last", "debug.nan_fill": True}, False),
                         ("mut bwd_drop_last_rowgroup", {"debug.mutation": "bwd_drop_last_rowgroup", "debug.nan_fill": True}, False)):
        t = CF.Tuning.default_for(shape, run, ov)
        ok, rep = rc.check_tail_long(t, run)
        rows.append({"case": nm, "ok": ok == want, "check_ok": ok, "fails": rep.get("fails", [])[:6],
                     "worst": rep.get("worst_einf_over_bound"), "rows_per_segment": rep.get("rows_per_segment"),
                     "seconds": round(rep.get("seconds") or 0.0, 1)})
        GC.free_mps()
    rows += taillong_served()
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


class _PassTail:
    """Fix round 2 (R5): a check that accepts every Tuning (synthetic tune) but runs the REAL long-segment tail check."""

    def __init__(self, shape, run):
        self.rc = T.RefCheck(shape, run, grads=True)
        self.run_c = self.rc.run_c
        self.tail = []

    def check(self, tun):
        return True, {"fails": [], "worst_einf_over_bound": 0.0, "seconds": 0.0}

    def check_tail_long(self, tun, run):
        ok, rep = self.rc.check_tail_long(tun, run)
        self.tail.append({"B": rep.get("B"), "ok": ok, "max_rows_per_segment": rep.get("max_rows_per_segment"),
                          "B_choice": rep.get("B_choice")})
        return ok, rep


def taillong_served():
    """Fix round 2 (recheck R5) + fix round 3 (recheck 2, R5a): a cache entry serves its whole B bucket. P tuned at B 600 (bucket
    1024) with a synthetic timer that makes wgrad.tile_i 16 win:
    (a) memory cap default -> the tail check runs at B 1024 (bucket top); tune() returns the tuned Tuning and the entry serves
        B 600 and 1000 (above its tuned B);
    (b) cap set so only B 300 fits -> the check runs at B 300 (capped) and covers fewer rows than B 600 needs: R5a, tune()
        RETURNS (and stores) the default, the record logs final_check.tail_run_uncovered and a warning; lookups give the default;
    (c) cap set so B 700 fits -> the check runs at B 700 (capped, covers B 600): tune() returns the tuned Tuning; lookup at B 600
        is served, at B 1000 it falls back to the default with a logged reason (LAST_LOOKUP tail_guard, warning), as does a
        model-prepared tuned Tuning (plan._model_tuning) at B 1000.
    R5a assert in every case: the Tuning tune() returns is the default, or its rows per wgrad segment at the tuned B are within
    the entry's tail_rows_checked."""
    import warnings
    g = G["P"]
    shape = shape_of(g)
    rows = []

    def f(t):
        return 0.8 if (t.wgrad.tile_i == 16 and t.wgrad.mode == "kernel") else 1.0
    for case, cap_B in (("cap default", None), ("cap fits B 300", 300), ("cap fits B 700", 700)):
        run = M.RunShape(B=600, C=22, K=1)
        dflt = CF.Tuning.default_for(shape, run)
        d = tempfile.mkdtemp(prefix="t16g_tailserve_")
        cache = os.path.join(d, "metal-tune.json")
        cap = None if cap_B is None else T.tail_check_bytes(shape, cap_B, 22, 1) / DF.GIB_BYTES * 1.0001
        prev = T.configure(cache=None, budget_s=None, tail_check_gb=cap)
        try:
            chk = _PassTail(shape, run)
            T._MEM.clear()
            best = T.tune(shape, run, budget_s=30, cache=cache, train=True, _measure=Synth(f), _check=chk,
                          _extra={"wg": [{"wgrad.tile_i": 16}]})
            rec = T.last_record(shape, run)
            fc = (rec.get("final_check") or {}).get("tail_long") or {}
            got = {}
            for Bq in (600, 1000):
                T._MEM.clear()
                with warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter("always")
                    hit = T.lookup(shape, M.RunShape(B=Bq, C=22, K=1), cache=cache, train=True)
                got[Bq] = {"hit": hit is not None and hit == best, "lookup": dict(T.LAST_LOOKUP),
                           "warned": any("tail guard" in str(w.message) for w in wl),
                           "rows_needed": T.tail_rows(shape, M.RunShape(B=Bq, C=22, K=1), best)}
        finally:
            T.configure(**prev)
        tuned = best.wgrad.tile_i == 16
        is_default = best == dflt
        trc = rec.get("tail_rows_checked")
        # R5a: tune()'s RETURN VALUE is the default or covered at the tuned B
        covered = is_default or (isinstance(trc, int) and T.tail_rows(shape, run, best) <= trc)
        r = {"case": f"served above tuned B: {case}", "tuned_vs_default": rec.get("tuned_vs_default"),
             "returned": "default" if is_default else "tuned", "returned_covered_R5a": covered,
             "tail_run_uncovered": (rec.get("final_check") or {}).get("tail_run_uncovered"),
             "tail_checks": chk.tail, "tail_long": {k: fc.get(k) for k in ("ok", "B", "B_choice", "max_rows_per_segment")},
             "tail_rows_checked": trc, "rows_needed_at_tuned_B": T.tail_rows(shape, run, best), "warnings": rec.get("warnings"),
             "lookups": got}
        if cap_B is None:
            r["ok"] = (covered and tuned and fc.get("ok") is True and fc.get("B") == 1024 and trc
                       == T.tail_rows(shape, M.RunShape(B=1024, C=22, K=1), best) and got[600]["hit"] and got[1000]["hit"])
        elif cap_B == 300:
            # R5a: the capped check (B 300) does not cover B 600 -> tune() returns and stores the default, logged
            un = r["tail_run_uncovered"] or {}
            r["ok"] = (covered and is_default and fc.get("ok") is True and fc.get("B") == cap_B
                       and (fc.get("B_choice") or {}).get("capped") is True and un.get("fell_back", {}).get("wgrad.tile_i") == 16
                       and un.get("run_B_fits_cap") is False and any("default Tuning is returned" in w for w in rec.get("warnings") or [])
                       and all(v["hit"] and not v["lookup"].get("tail_guard") for v in got.values()))
        else:
            r["ok"] = (covered and tuned and fc.get("ok") is True and fc.get("B") == cap_B
                       and (fc.get("B_choice") or {}).get("capped") is True and not r["tail_run_uncovered"]
                       and got[600]["hit"] and not got[1000]["hit"] and got[1000]["lookup"].get("tail_guard")
                       and got[1000]["warned"])
            # the model path: a prepared tuned Tuning for a run beyond the checked rows -> the default, reason in the source
            from nnx_tfm.metal import plan as PLN
            T._MEM.clear()
            T.lookup(shape, run, cache=cache, train=True)          # loads the entry into memory (served at B 600)

            class _MC:
                tuning_req = "tune"
                env_tuning = None
                prepared = {PLN._prepared_key(run, True): (best, "tuned")}
            T._MEM[T.cache_key(shape, run, True)] = json.load(open(cache))[T.cache_key(shape, run, True)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tun_m, src_m = PLN._model_tuning(_MC(), shape, M.RunShape(B=1000, C=22, K=1), allow_tune=False, train=True)
            r["model_prepared"] = {"source": src_m, "is_default": tun_m == CF.Tuning.default_for(shape, M.RunShape(B=1000, C=22, K=1))}
            r["ok"] = r["ok"] and r["model_prepared"]["is_default"] and "tail guard" in src_m
        r["ok"] = bool(r["ok"])
        rows.append(r)
        T._MEM.clear()
        GC.free_mps()
    return rows


def part_recheck(caches):
    rows, ok = [], True
    for path in caches:
        d = json.load(open(path))
        for k, ent in d.items():
            kf = ent["key_fields"]
            sd = kf["shape"]
            shape = M.BlockShape.from_dict(sd) if isinstance(sd, dict) else None
            run_c = kf["run"]
            g = dict(d=shape.d, H=shape.H, dh=shape.dh, h=shape.h, ffn=shape.ffn, attn_bias=shape.attn_bias,
                     ffn_bias=shape.ffn_bias, eps=shape.eps, name=f"cache:{os.path.basename(path)}")
            tun = CF.Tuning.from_flat(ent["tuning"], base=CF.Tuning.default_for(shape, M.RunShape(B=run_c["B_bucket"],
                                                                                                  C=run_c["C"], K=run_c["K"])))
            chk = M.check(shape, M.RunShape(B=run_c["B_bucket"], C=run_c["C"], K=run_c["K"]), tun)
            r = {"cache": path, "C": run_c["C"], "K": run_c["K"], "mode": kf.get("mode"), "check_ok": chk[0]}
            if chk[0] and kf.get("train"):
                ok_r, rr = grad_recheck(g, run_c["C"], run_c["K"], tun)
                r.update(recheck_ok=ok_r, recheck=rr)
                ok &= ok_r
            ok &= bool(chk[0])
            rows.append(r)
    return {"ok": ok and bool(rows), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default=",".join(PARTS))
    ap.add_argument("--caches", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    parts = [p for p in a.part.split(",") if p]
    # fix round 6 part B1 (CheckA2 CK2-1, M6-52 (b)): the header's judging_env, taken at start
    res = {"started": time.strftime("%F %T"), "loadavg": list(os.getloadavg()), "parts": {},
           **TC.judging_env()}
    for p in parts:
        t0 = time.time()
        try:
            if p == "coverage":
                r = part_coverage()
            elif p == "cache":
                r = part_cache()
            elif p == "winner":
                r = part_winner()
            elif p == "loo":
                r = part_loo()
            elif p == "taillong":
                r = part_taillong()
            elif p == "recheck":
                r = part_recheck([c for c in a.caches.split(",") if c])
            else:
                raise SystemExit(f"unknown part {p}")
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": repr(e)[:500], "tb": traceback.format_exc()[-2000:]}
        r["seconds"] = round(time.time() - t0, 1)
        res["parts"][p] = r
        print(f"{p}: ok={r['ok']} ({r['seconds']} s)", flush=True)
    res["ok"] = all(r["ok"] for r in res["parts"].values())
    res["finished"] = time.strftime("%F %T")
    out = os.path.join(TC.OUT, f"t16_tuner_bwd{('_' + a.tag) if a.tag else ''}.json")
    PT.write_json(out, res, default=str)   # scrubbed
    print("wrote", out, "ok=", res["ok"])
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
