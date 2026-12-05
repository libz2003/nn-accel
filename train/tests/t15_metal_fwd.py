"""T15b-e (DESIGN-metal.md §7, §8.2, §8.3), forward only, plus the step-1 fallback / limits checks. Needs MPS (run it through
a GPU lock wrapper while another training job shares the GPU). The API it assumes is in t15_api.py (one place to reconcile).

Parts (--part, comma list; default all):
  torchdefault  (step 4) the default on the CPU and "torch" named on every device are bit-identical to model.py of 1.4.0-metal
                (whose default is "torch"; common/tests/ref/1.4.0-metal, pinned by the sha256 of its text): params at
                construction, outputs float32 / float64 on CPU, float32 on MPS ("torch" named), CPU float32 gradients; on MPS
                the default equals 1.4.0-metal's named "auto"
                (Metal, the same plan; block_backend_info used "metal"); on the CPU the default's info reads requested "default"
                -- the CPU checks do not need the Metal code
  fallback      §2.5 reasons at model level: CPU tensors (device), half (dtype), dropout in training, NNX_METAL_DISABLE at
                construction (and changing it afterwards has no effect), functorch (torch.func.grad); "auto" falls back with the
                reason in block_backend_info(), "metal" raises NnxError E_UNSUPPORTED; eval with dropout > 0 uses Metal
  limits        M.check on both sides of every §3.5 limit: DESIGN.md §2.2 ranges (d, heads, headDim, H*dh, hidden, C) and the
                max buffer length (just inside: ok, check only; just outside: reason "limits")
  grid          T15b: the §8.2 grid x 4 Tuning settings (+ lanes variants) x 2 base input groups (gauss / weights x1, wizard-like
                / weights x3), plus 4 special groups per config (default + tiled Tuning): y and every saved tensor vs the float64
                reference with the §7 rule + deviation 46 (t15_common: baselines torch CPU f32, blocked CPU f32, torch MPS f32 [not
                in the large-offset groups], blocked MPS f32 [mu / rs / lse; every tensor in TC.ILL_CONDITIONED]; a tensor with
                < 256 elements is judged on e∞ pooled over TC.POOL_SEEDS = 8 runs of the case, Pool); kv_only Q columns exactly 0; NaN isolation (other samples within the rule, all finite);
                path cross-check against an independent copy of the §3.3 formulas (a kernel the formulas say does not fit must
                not be "fast"; path=tiled must give tiled forward kernels); debug.nan_fill run: every output element written;
                bitwise-equal tunings counted (report only)
  tgmem         T15b: every generated kernel's pipeline static_thread_group_memory_length vs the §3.3 formula (fast F1-F4:
                reported == the formula's arrays each rounded up to 16 bytes, exactly; the tiled kernels: reported == the
                implementation's own per-array sizes, gen.KernelInfo.tg_arrays, 16-byte aligned)
  gate          T15c: hid == qswiglu_f32_exact(u) / rswiglu_f32_exact(u) bit for bit at every non-subnormal position
  compile       T15d: torch.compile(fullgraph=True) around block_forward == eager, bit for bit
  determinism   §7: two runs bit-identical; again after ~50 ms of other GPU work; default and tiled Tuning
  mutation      T15e: every debug.mutation must make the T15b checks fail (rule or nan_fill) on some case, on the default
                (fast) Tuning and again on path = tiled; var_e_x2 on the large-offset group
  model         model-level forward (block_backend="metal") vs the float64 reference model_forward, §7 rule on Out (an output with
                < 256 elements pooled over 8 runs, deviation 46)
  coverage      (CPU, step 1b round 2, verify C2) every grid case x Tuning setting planned + generated: every forward template
                (TC.FWD_TEMPLATES, incl. the threadgroup F3 / F4 and the register F1) generated at least once, each form setting
                produces its form
  limits_ill    (verify R3) the at-limit shapes (d 4096, h 65536, H*dh 16384, C 4096) in offset_1e2 / offset_1e4 / outlier /
                scores_1e4, --limit-seeds seeds (each with its 8-run pool), default + tiled, rule d1; infer == train bits
  constsweep    (verify C1) const_rows on d 20 / 36 / 100 x --limit-seeds seeds, default / f1reg / tg / tiled
  seeds         (fix round 5 part C, decision E6 (b); mirrors t16_metal_bwd part seeds) the ill-conditioned cells SEED_CELLS x
                SEED_GROUPS over --n-seeds fresh draws each (default SEED_N = 32), the special-group arms SEED_ARMS, judged by rule
                "g1q" per arm and cell: failing share <= G1Q_RATE, largest worst-ratio <= G1Q_MAX, median <= G1Q_MEDIAN; a record
                failing for any other reason (an error, a guard / unjudged reason, infer != train bits, kv_only Q not 0) fails
                the part. Every fixed-seed record of the other parts stays judged by d1 per draw.
Rule (step 1b round 2, deviation 60): "d1" = deviation 46 + in TC.ILL_CONDITIONED the Metal-order baseline blocked_seq and
stage-local judging of every tensor after the first stage (+ xmid / y increment and row-scaled checks); since round 3 (deviation 68)
those tensors are ALSO judged end to end with the d1 baselines (fail name "e2e:<tensor>"); "d1l" = the round-2 rule (e2e report only).
Grid (round 2): seeds and special groups keyed on the stable case index (TC.case_index); every ILL_CONDITIONED group on every case
+ 2 rotating others (default / tiled / tg Tuning); the base groups also run the kernel-form settings (TC.FORM_TUNINGS); min / alt
are fitted through default_for; tgmem / path_check have a register-form branch (deviation 61).
Options: --configs P,B,... (grid names), --max-b N (skip larger B), --min-b N (skip smaller B), --inputs base|special|gauss|wiz,
         --groups g1,g2 (only these input groups; D4 split), --limit-seeds N, --quick (base groups only, default + tiled Tuning),
         --tag T (output file name suffix, for split grid runs).
Output: ../common/tests/out/t15_metal_fwd[_<parts>].json. Exit 0 pass, 1 fail, 3 = the implementation's API is missing (needs-impl)."""

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
import traceback
import types

import torch

import t15_common as TC
import t15_api as API
import t15_metal_lint as L

sys.path.insert(0, os.path.join(TC.HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402
import ref_files as RF  # noqa: E402
sys.path.insert(0, os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import model as TM  # noqa: E402

torch.set_num_threads(4)
R = TC.load_reference()
MPS = torch.device("mps")
NAMES = ("y",) + R.SAVED_NAMES
FWD_KERNELS = ("ln_mm", "attn_fwd", "ffn", "ff2_res")


def mps_ok():
    return os.environ.get("SKIP_MPS") != "1" and torch.backends.mps.is_available()


def mps_skip_reason():
    """The skip reason of a check that mps_ok() leaves out."""
    return PT.REASONS["skipMps"] if os.environ.get("SKIP_MPS") == "1" else PT.REASONS["noMps"]


def to(p, dtype, device):
    return {k: (v.to(device=device, dtype=dtype) if v is not None else None) for k, v in p.items()}


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


# ------------------------------------------------------------------------------------------------ torchdefault
# step 4 (part 4b, design 3.4 (a)): the comparison model is model.py of 1.4.0-metal (the last 1.4.0 state of the Metal work;
# its default is "torch"), pinned by the sha256 of its text, not the current model.py. Since 2026-12-04 the file is read from
# common/tests/ref/1.4.0-metal (ref_files checks it against MANIFEST.tsv and this pin).
PINNED_MODEL_REF = "1.4.0-metal"
PINNED_MODEL_PATH = "tfm/python/nnx_tfm/model.py"            # its path in that version's tree
PINNED_MODEL_SHA256 = "2a0d59a9f957ca02982d96fb0700fb5caf5fde3b35a941019b80cad82819bdd3"


def pinned_model_module():
    raw = RF.ref_bytes("T15", PINNED_MODEL_REF, PINNED_MODEL_PATH, PINNED_MODEL_SHA256)
    src = raw.decode("utf-8")
    got = hashlib.sha256(src.encode()).hexdigest()
    if got != PINNED_MODEL_SHA256:
        raise RuntimeError(f"pinned model.py: sha256 of {PINNED_MODEL_REF}/{PINNED_MODEL_PATH} is {got}, not {PINNED_MODEL_SHA256}")
    mod = types.ModuleType("nnx_tfm._t15_model_1_4_0_metal")
    mod.__package__ = "nnx_tfm"
    mod.__file__ = os.path.join(TC.ROOT, "python", "nnx_tfm", "model.py")   # its own ../rsilu paths no longer resolve: set below
    exec(compile(src, f"{PINNED_MODEL_REF}:model.py", "exec"), mod.__dict__)
    mod._RSILU_PY, mod._QSILU_PY = TM._RSILU_PY, TM._QSILU_PY  # the split: the pinned file's own ../rsilu no longer exists
    return mod


def part_torchdefault():
    H = pinned_model_module()
    G = TC.GRID_BY_NAME
    out, ok = [], True
    for name, C, K, B, kw in (("P", 22, 1, 5, {}), ("B", 14, 1, 5, {"pooled": False}), ("odd1", 9, 3, 4, {}), ("gate", 13, 8, 3, {}),
                              ("nocand", 22, 0, 4, {"cand": False})):
        cfg = TC.model_cfg(G[name], C, layers=2, **kw)
        for variant in ("default", "explicit_torch"):
            torch.manual_seed(5)
            mh = H.TfmModel(copy.deepcopy(cfg))
            torch.manual_seed(5)
            try:
                mn = nt.TfmModel(copy.deepcopy(cfg)) if variant == "default" else nt.TfmModel(copy.deepcopy(cfg), block_backend="torch")
            except TypeError as e:
                out.append({"case": name, "variant": variant, "needs-impl": f"TfmModel(block_backend=...): {e}"[:200]})
                continue
            # step 4: on MPS the default runs Metal; its reference there is 1.4.0-metal's named "auto" with mh's weights (built only
            # when MPS is usable; never run on the CPU)
            mha = None
            if variant == "default" and mps_ok():
                mha = H.TfmModel(copy.deepcopy(cfg), block_backend="auto")
                mha.load_state_dict(mh.state_dict())
            same_params = all(torch.equal(a, b) for a, b in zip(mh.state_dict().values(), mn.state_dict().values())) and \
                len(mh.state_dict()) == len(mn.state_dict())
            g = torch.Generator().manual_seed(9)
            xc = torch.randn(B, 4 * C, generator=g)
            xk = torch.randn(B, K, 4, generator=g) if kw.get("cand", True) else None
            rec = {"case": name, "variant": variant, "params_equal": same_params}
            for dev, dt in (("cpu", torch.float32), ("cpu", torch.float64)) + ((("mps", torch.float32),) if mps_ok() else ()):
                ref = mha if (dev == "mps" and variant == "default") else mh
                a, b = copy.deepcopy(ref).to(dev, dt), copy.deepcopy(mn).to(dev, dt)
                with torch.no_grad():
                    oa, ob = a(xc.to(dev, dt), None if xk is None else xk.to(dev, dt)), b(xc.to(dev, dt), None if xk is None else xk.to(dev, dt))
                eq = all((u is None and v is None) or (u is not None and v is not None and torch.equal(u.cpu(), v.cpu())) for u, v in zip(oa, ob))
                rec[f"out_equal_{dev}_{str(dt)[6:]}"] = eq
                if dev == "mps" and variant == "default":
                    rec["default_used_mps"] = b.block_backend_info().get("used") == "metal"
            # CPU float32 gradients
            a, b = copy.deepcopy(mh), copy.deepcopy(mn)
            for m in (a, b):
                o = m(xc, xk)
                s = sum((t * torch.linspace(-1, 1, t.numel()).reshape(t.shape)).sum() for t in o if t is not None)
                s.backward()
            rec["grads_equal_cpu"] = all((p.grad is None and q.grad is None) or torch.equal(p.grad, q.grad) for p, q in zip(a.parameters(), b.parameters()))
            if variant == "default":
                rec["info_cpu"] = mn.block_backend_info() == {"requested": "default", "default": "auto", "used": "torch", "reason": "device: cpu"}
            rec["ok"] = all(v for k, v in rec.items() if k not in ("case", "variant"))
            ok &= rec["ok"]
            out.append(rec)
    r = {"ok": bool(ok), "cases": out}
    if not mps_ok():                 # the MPS checks (out_equal_mps_float32, default_used_mps) were left out: a part skip
        r["mps"] = PT.part_skipped(mps_skip_reason(), [])
    return r


# ------------------------------------------------------------------------------------------------ fallback
def info_of(m):
    f = getattr(m, "block_backend_info", None)
    if f is None:
        raise API.ApiMissing("TfmModel.block_backend_info")
    return f()


def _expect_fallback(name, mk, run, reason_word, rows):
    try:
        m = mk("auto")
    except TypeError as e:
        raise API.ApiMissing(f"TfmModel(block_backend=...): {e}")
    run(m)
    inf = info_of(m)
    ok_auto = inf.get("used") == "torch" and reason_word in str(inf.get("reason", "")).lower()
    raised = None
    try:
        mm = mk("metal")
        run(mm)
        raised = "no error"
    except nt.NnxError as e:
        raised = getattr(e, "code", "") or str(e)
    except Exception as e:  # noqa: BLE001
        raised = f"other: {e!r}"[:200]
    ok_metal = "E_UNSUPPORTED" in str(raised)
    rows.append({"case": name, "auto_used": inf.get("used"), "auto_reason": inf.get("reason"), "metal_raises": raised,
                 "ok": bool(ok_auto and ok_metal)})


def part_fallback():
    G = TC.GRID_BY_NAME
    cfg = TC.model_cfg(G["P"], 22, layers=2)
    g = torch.Generator().manual_seed(3)
    xc, xk = torch.randn(4, 88, generator=g), torch.randn(4, 1, 4, generator=g)
    rows = []

    def fwd(dev, dt, train=False):
        def run(m):
            m.to(dev, dt)
            m.train(train)
            with torch.set_grad_enabled(train):
                m(xc.to(dev, dt), xk.to(dev, dt))
        return run

    _expect_fallback("cpu tensors -> device", lambda be: nt.TfmModel(cfg, block_backend=be), fwd("cpu", torch.float32), "device", rows)
    if mps_ok():
        _expect_fallback("half on mps -> dtype", lambda be: nt.TfmModel(cfg, block_backend=be), fwd("mps", torch.float16), "dtype", rows)
        _expect_fallback("dropout 0.1 training -> dropout", lambda be: nt.TfmModel(cfg, block_backend=be, dropout=0.1),
                         fwd("mps", torch.float32, train=True), "dropout", rows)
        _expect_fallback("attn_dropout 0.1 training -> dropout", lambda be: nt.TfmModel(cfg, block_backend=be, attn_dropout=0.1),
                         fwd("mps", torch.float32, train=True), "dropout", rows)
        # a training forward (grad enabled, parameters require grad): in step 1 it fell back ("backward" reason, verifier m5);
        # since step 2 the Metal backward exists, so Metal is used and a backward through it runs (step-2 integration,
        # deviation 73; the gradients themselves are T16 / T17's)
        m = nt.TfmModel(cfg, block_backend="auto").to("mps", torch.float32)
        m.train(True)
        with torch.enable_grad():
            out_ = m(xc.to("mps", torch.float32), xk.to("mps", torch.float32))
        inf = info_of(m)
        bwd_ok = None
        try:
            ten = out_ if torch.is_tensor(out_) else next(v for v in (getattr(out_, "cand", None), getattr(out_, "ctx", None))
                                                         if torch.is_tensor(v))
            ten.float().sum().backward()
            bwd_ok = all(q.grad is not None for q in m.parameters() if q.requires_grad)
        except Exception as e:  # noqa: BLE001
            bwd_ok = repr(e)[:200]
        rows.append({"case": "training forward with grad -> metal (backward since step 2)", "auto_used": inf.get("used"),
                     "auto_reason": inf.get("reason"), "backward_ran_all_grads": bwd_ok,
                     "ok": inf.get("used") == "metal" and bwd_ok is True})
        # eval with dropout > 0: Metal is used
        m = nt.TfmModel(cfg, block_backend="auto", dropout=0.1)
        fwd("mps", torch.float32, train=False)(m)
        inf = info_of(m)
        rows.append({"case": "dropout 0.1 eval -> metal", "auto_used": inf.get("used"), "auto_reason": inf.get("reason"),
                     "ok": inf.get("used") == "metal"})
        # NNX_METAL_DISABLE at construction; changing it afterwards has no effect
        old = os.environ.get("NNX_METAL_DISABLE")
        try:
            os.environ["NNX_METAL_DISABLE"] = "1"
            m = nt.TfmModel(cfg, block_backend="auto")
            os.environ.pop("NNX_METAL_DISABLE")
            fwd("mps", torch.float32)(m)
            inf = info_of(m)
            ok1 = inf.get("used") == "torch" and "unavailable" in str(inf.get("reason", "")).lower()
            m2 = nt.TfmModel(cfg, block_backend="auto")
            os.environ["NNX_METAL_DISABLE"] = "1"
            fwd("mps", torch.float32)(m2)
            inf2 = info_of(m2)
            ok2 = inf2.get("used") == "metal"
        finally:
            if old is None:
                os.environ.pop("NNX_METAL_DISABLE", None)
            else:
                os.environ["NNX_METAL_DISABLE"] = old
        rows.append({"case": "NNX_METAL_DISABLE read once at construction", "set_at_construction": inf, "set_after": inf2.get("used"),
                     "ok": bool(ok1 and ok2)})
        # functorch
        m = nt.TfmModel(cfg, block_backend="auto").to(MPS)
        params = dict(m.named_parameters())

        def loss(p):
            o = torch.func.functional_call(m, p, (xc.to(MPS), xk.to(MPS)))
            return o.cand.sum()
        torch.func.grad(loss)(params)
        inf = info_of(m)
        rows.append({"case": "torch.func.grad -> functorch", "auto_used": inf.get("used"), "auto_reason": inf.get("reason"),
                     "ok": inf.get("used") == "torch" and "functorch" in str(inf.get("reason", "")).lower()})
        mm = nt.TfmModel(cfg, block_backend="metal").to(MPS)
        try:
            torch.func.grad(lambda p: torch.func.functional_call(mm, p, (xc.to(MPS), xk.to(MPS))).cand.sum())(dict(mm.named_parameters()))
            r = "no error"
        except nt.NnxError as e:
            r = getattr(e, "code", "") or str(e)
        except Exception as e:  # noqa: BLE001
            r = f"other: {e!r}"[:200]
        rows.append({"case": "torch.func.grad with 'metal' raises", "raised": r, "ok": "E_UNSUPPORTED" in str(r)})
        # a working Metal model: info fields
        m = nt.TfmModel(cfg, block_backend="metal")
        fwd("mps", torch.float32)(m)
        inf = info_of(m)
        need = ("requested", "used", "reason", "path", "tuning")
        rows.append({"case": "info fields", "info_keys": sorted(inf), "ok": all(k in inf for k in need) and inf.get("used") == "metal"})
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


# ------------------------------------------------------------------------------------------------ limits
def part_limits():
    M = API.metal()
    rows = []
    base = dict(d=64, H=1, dh=64, h=64, ffn="relu", attn_bias=True, ffn_bias=True, eps=1e-5)

    def chk(name, g, B, C, K, want_ok, word=None, run_it=False):
        try:
            s = API.block_shape(M, g)
            r = API.run_shape(M, B, C, K)
            ok, reason, path = API.check(M, s, r, API.tuning(M, s, r))
        except API.ApiMissing:
            raise
        except Exception as e:  # noqa: BLE001  a constructor that refuses the shape is acceptable for "outside" cases
            ok, reason = False, f"raised {e!r}"[:300]
        good = (ok == want_ok) and (want_ok or word is None or word in str(reason).lower() or "limit" in str(reason).lower())
        row = {"case": name, "ok_reported": ok, "reason": reason, "want_ok": want_ok}
        if run_it and ok:     # §3.5: at the limit, also run Metal (these fit well inside 4 GB) and apply the §7 rule
            row["run"] = run_at_limit(M, dict(g, name=name), B, C, K)
            good = good and row["run"]["ok"]
        row["ok"] = bool(good)
        rows.append(row)

    for fld, at, over in (("d", 4096, 4097), ("H", 256, 257), ("dh", 1024, 1025), ("h", 65536, 65537)):
        g_at = dict(base, **{fld: at})
        g_over = dict(base, **{fld: over})
        if fld == "H":
            g_at["dh"] = g_over["dh"] = 64   # 256 * 64 = 16384 = the H*dh limit
        chk(f"{fld}={at} (at limit)", g_at, 2, 3, 1, True, run_it=True)
        chk(f"{fld}={over} (over)", g_over, 1, 1, 0, False, fld.lower())
    chk("H*dh=16384 (at)", dict(base, H=16, dh=1024), 2, 3, 1, True, run_it=True)
    chk("H*dh=16385 (over)", dict(base, H=29, dh=565), 1, 1, 0, False)
    chk("C=4096 (at)", base, 1, 4096, 0, True, run_it=True)
    chk("C=4097 (over)", base, 1, 4097, 0, False, "c")
    try:
        nm, mb = API.max_buffer_bytes()
        g = dict(base, d=256, H=8, dh=32, h=1024, ffn="qswiglu")
        n = 23
        widest = max(3 * 256, 2 * 1024, 256, 1024)   # floats per row of the widest per-row tensor (u: 2h)
        B_in = int(mb // (4 * n * widest)) - 1
        chk(f"largest tensor just inside {nm}={mb} (B={B_in})", g, B_in, 22, 1, True)
        chk(f"largest tensor just over {nm} (B={2 * B_in + 2})", g, 2 * B_in + 2, 22, 1, False, "limit")
    except API.ApiMissing as e:
        rows.append({"case": "max buffer", "needs-impl": str(e), "ok": False})
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


def run_at_limit(M, g, B, C, K):
    """One at-limit configuration on Metal (default Tuning, then path = tiled): y + saved vs the float64 reference, §7 rule
    (baselines: torch MPS, torch CPU, blocked CPU (+ blocked MPS for mu / r / lse)), inference y bit-equal to training y."""
    gen = torch.Generator().manual_seed(4242)
    shape = TC.shape_dict(g)
    N = B * (C + K)
    x = TC.gen_x("gauss", N, g["d"], gen)
    p = TC.gen_params(shape, 1.0, gen)
    Rf, base = reference_set(g, B, C, K, False, x, p, "gauss")
    pool = Pool(g, B, C, K, False, "gauss", 4242)
    out = {"B": B, "C": C, "K": K, "tunings": {}}
    ok = True
    for tname, ov in (("default", {}), ("tiled", {"path": "tiled"})):
        try:
            y, saved, t, (cok, reason, path) = run_metal(M, g, B, C, K, False, x, p, ov)
            if not cok:
                out["tunings"][tname] = {"ok": False, "error": f"check refused: {reason}"}
                ok = False
                continue
            fails, metrics = compare(y, saved, Rf, base, False, extra=pool.runner(M, ov))
            y_inf = run_metal_infer(M, g, B, C, K, False, x, p, t)
            ie = bits_equal(y_inf, y)
            del y, saved, y_inf
            free_mps()
            r = {"path": path, "fails": fails, "infer_bit_equal_train": ie, "widen": TC.widen_scan(metrics),
                 "worst_einf_ratio": max([TC.ratio_of(v) for v in metrics.values() if isinstance(v, dict)] or [0]),
                 "metrics_failed": {k: v for k, v in metrics.items() if isinstance(v, dict) and not v["ok"]}}
            r["ok"] = not fails and ie
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": repr(e)[:400]}
        out["tunings"][tname] = r
        ok &= r["ok"]
    out["ok"] = bool(ok)
    return out


LIMIT_ILL_CONFIGS = {   # verify R3: the at-limit shapes of part limits (same base block), B 2 C 3 K 1 / B 1 C 4096 K 0
    "lim_d4096": (dict(d=4096, H=1, dh=64, h=64), 2, 3, 1), "lim_h65536": (dict(d=64, H=1, dh=64, h=65536), 2, 3, 1),
    "lim_Hdh16384": (dict(d=64, H=16, dh=1024, h=64), 2, 3, 1), "lim_C4096": (dict(d=64, H=1, dh=64, h=64), 1, 4096, 0)}
LIMIT_ILL_GROUPS = ("offset_1e2", "offset_1e4", "outlier", "scores_1e4")


def part_limits_ill(names=None, groups_sel="", seeds=8):
    """Verify R3: the at-limit shapes in the ill-conditioned groups (rule d1), `seeds` case seeds each (every case with its
    POOL_SEEDS-run pool), default and tiled Tuning; infer == train bits."""
    M = API.metal()
    base_g = dict(d=64, H=1, dh=64, h=64, ffn="relu", attn_bias=True, ffn_bias=True, eps=1e-5)
    gsel = [x for x in groups_sel.split(",") if x] or list(LIMIT_ILL_GROUPS)
    rows, ok = [], True
    for nm, (ov_g, B, C, K) in LIMIT_ILL_CONFIGS.items():
        if names and nm not in names:
            continue
        g = dict(base_g, name=nm, **ov_g)
        for grp in gsel:
            for si in range(seeds):
                seed = 5_567_000 + 1000 * list(LIMIT_ILL_CONFIGS).index(nm) + 10 * LIMIT_ILL_GROUPS.index(grp) + si
                x, p, info = TC.draw_input(g, B, C, K, grp, seed)
                Rf, base = reference_set(g, B, C, K, False, x, p, grp)
                pool = Pool(g, B, C, K, False, grp, seed)
                for tname, ov in (("default", {}), ("tiled", {"path": "tiled"})):
                    rec = {"case": nm, "group": grp, "seed": seed, "tuning": tname}
                    try:
                        y, saved, t, (cok, reason, path) = run_metal(M, g, B, C, K, False, x, p, ov)
                        if not cok:
                            rec.update(ok=False, error=f"check refused: {reason}")
                        else:
                            fails, metrics = compare(y, saved, Rf, base, False, extra=pool.runner(M, ov))
                            ie = bits_equal(run_metal_infer(M, g, B, C, K, False, x, p, t), y)
                            rec.update(path=path, fails=fails, infer_bit_equal_train=ie, ok=not fails and ie,
                                       worst_einf_ratio=max([TC.ratio_of(v) for v in metrics.values()
                                                             if isinstance(v, dict) and "einf" in v] or [0]),
                                       e2e_worst_einf_ratio_report=max([v["e2e"]["einf_ratio"] for v in metrics.values()
                                                                        if isinstance(v, dict) and "e2e" in v] or [0]),
                                       e2e_worst_judged=e2e_worst_judged(metrics),
                                       metrics_failed={k: v for k, v in metrics.items() if isinstance(v, dict) and v.get("ok") is False},
                                       widen=TC.widen_scan(metrics))
                        del y, saved
                    except Exception as e:  # noqa: BLE001
                        rec.update(ok=False, error=repr(e)[:400], tb=traceback.format_exc()[-800:])
                    free_mps()
                    rows.append(rec)
                    ok &= bool(rec["ok"])
                print(f"limits_ill {nm} {grp} seed {si}: " + " ".join(f"{r['tuning']}={r['ok']}" for r in rows[-2:]), flush=True)
    return {"ok": bool(ok), "rows": rows, "seeds": seeds}


CONST_SWEEP = [("d20", 20, 3, 5, 37), ("d36", 36, 5, 7, 50), ("d100", 100, 4, 12, 85)]


def part_constsweep(seeds=8):
    """Verify C1: const_rows on d in {20, 36, 100} x `seeds` seeds (C 1, K 0, B 5, qswiglu; pooled rule), for the default,
    the register F1, every-threadgroup and tiled settings; infer == train bits."""
    M = API.metal()
    rows, ok = [], True
    for nm, d, H, dh, h in CONST_SWEEP:
        g = TC._c("cs_" + nm, d, H, dh, h, "qswiglu")
        for si in range(seeds):
            seed = 9_100_000 + 1000 * d + si
            x, p, info = TC.draw_input(g, 5, 1, 0, "const_rows", seed)
            Rf, base = reference_set(g, 5, 1, 0, False, x, p, "const_rows")
            pool = Pool(g, 5, 1, 0, False, "const_rows", seed)
            for tname, ov in (("default", {}), ("f1reg", dict(TC.FORM_TUNINGS)["f1reg"]), ("tg", dict(TC.FORM_TUNINGS)["tg"]),
                              ("tiled", {"path": "tiled"})):
                rec = {"case": nm, "seed": seed, "tuning": tname}
                try:
                    y, saved, t, (cok, reason, path) = run_metal(M, g, 5, 1, 0, False, x, p, ov)
                    fails, metrics = compare(y, saved, Rf, base, False, extra=pool.runner(M, ov))
                    ie = bits_equal(run_metal_infer(M, g, 5, 1, 0, False, x, p, t), y)
                    rec.update(path=path, templates=sorted(templates_of(M, g, 5, 1, 0, t)), fails=fails, infer_bit_equal_train=ie,
                               ok=not fails and ie, worst_einf_ratio=max([TC.ratio_of(v) for v in metrics.values()
                                                                          if isinstance(v, dict) and "einf" in v] or [0]),
                               widen=TC.widen_scan(metrics))            # fix round 5 (E2)
                except Exception as e:  # noqa: BLE001
                    rec.update(ok=False, error=repr(e)[:400])
                rows.append(rec)
                ok &= bool(rec["ok"])
            free_mps()
    return {"ok": bool(ok), "rows": rows, "max_worst": max(r.get("worst_einf_ratio", 0) for r in rows)}


# ------------------------------------------------------------------------------------------------ grid helpers
def reference_set(g, B, C, K, kv, x, p, group, lanes=None):
    """-> (Rf, base). Rf: the float64 reference; base: the float32 baselines as dicts, each tagged "_impl" (TC.BASELINE_IMPLS)
    and "_group"; which of them count for which tensor is TC.baseline_counts (§7 + deviation 46). Computed: torch CPU, blocked CPU;
    on MPS: torch (not in the large-offset groups, where it never counts) and blocked (always: mu / rs / lse everywhere, every
    tensor in TC.ILL_CONDITIONED). group: the input-group name (a bool from an older caller = large_offset, treated as
    offset_1e4 / gauss). lanes (fix round 5 part C, deviation 98): the blocked baselines' attention dot lanes = the arm's forward
    lanes (TC.arm_lanes; None = reference.default_attn_lanes, the defaults.py Tuning's); Rf["_lanes"] records it."""
    if g.get("norm") == "rmsnorm":      # step 2b (design_T.md T2.4): an RMS_GRID cell -> the RMS twin (design_R.md R3)
        return reference_set_rms(g, B, C, K, kv, x, p, group, lanes=lanes)
    if isinstance(group, bool):
        group = "offset_1e4" if group else "gauss"
    shape = TC.shape_dict(g)
    eps = R.shape_of(shape)["eps"]
    Rf = R.block_forward(x, p, shape, B, C, K, kv_only=kv)
    x32, p32 = x.float(), to(p, torch.float32, "cpu")
    lnst = {}            # fix round 6, F4 (C6): the torch baselines' own LN statistics (TC.torch_ln_stats; status per impl)

    def torch_chain(xd, pd, impl):
        fw = R.block_forward(xd, pd, shape, B, C, K, kv_only=kv, impl="torch")
        st, lnst[impl] = TC.torch_ln_stats(xd, fw, pd, eps)
        fw.update(st)
        return fw
    tcpu = torch_chain(x32, p32, "torch_cpu")
    base = [dict(tcpu, _impl="torch_cpu"),
            dict(R.block_forward(x32, p32, shape, B, C, K, kv_only=kv, impl="blocked", k_block=8, attn_lanes=lanes),
                 _impl="blocked_cpu")]
    if mps_ok():
        xm, pm = x32.to(MPS), to(p, torch.float32, MPS)
        if group not in TC.LARGE_OFFSET and group not in TC.MPS_LN_UNFIT:    # fix round 4, D2: never counts there
            base.append(dict(_cpu(torch_chain(xm, pm, "torch_mps")), _impl="torch_mps"))
        base.append(dict(_cpu(R.block_forward(xm, pm, shape, B, C, K, kv_only=kv, impl="blocked", k_block=8, attn_lanes=lanes)),
                         _impl="blocked_mps"))
        del xm, pm
        free_mps()
    if TC.ill_conditioned(group):     # deviation 60 (verify R2): baseline 3 in Metal's accumulation order (k_block 1), CPU
        base.append(dict(R.block_forward(x32, p32, shape, B, C, K, kv_only=kv, impl="blocked", k_block=1, attn_lanes=lanes),
                         _impl="blocked_seq"))
    for b in base:
        b["_group"] = group
        for k in ("probs", "rows"):
            b.pop(k, None)
    # fix round 6, F5: the guard-only shadows (never in base: no baseline list sees them), Rf["_shadows"] {impl: dict}:
    # (b) torch lse = float32 logsumexp of torch_cpu's own scaled scores (impl "exact" on its float32 qkv: impl "torch"'s score
    # ops, then torch.logsumexp; every group), with torch_cpu's qkv for the stage-local reference; (a) in LARGE_OFFSET the
    # blocked_cpu chain with LN form TC.SHADOW_LN_FORM (mu / rs, first stage, local and e2e)
    s_ = R.shape_of(shape)
    _, lse_t, _ = R._attention(tcpu["qkv"], B, C, K, s_["H"], s_["dh"], s_["E"], "exact", kv, False, None, False)
    shadows = {TC.SHADOW_TORCH_LSE: {"lse": lse_t, "qkv": tcpu["qkv"], "_impl": TC.SHADOW_TORCH_LSE, "_group": group}}
    if group in TC.LARGE_OFFSET:
        sw = R.block_forward(x32, p32, shape, B, C, K, kv_only=kv, impl="blocked", k_block=8, attn_lanes=lanes,
                             ln_form=TC.SHADOW_LN_FORM)
        for k in ("probs", "rows"):
            sw.pop(k, None)
        shadows[TC.SHADOW_WELFORD] = dict(sw, _impl=TC.SHADOW_WELFORD, _group=group)
    # fix round 6 part A5b-2 (M6-30 / M6-36 / M6-48): class (d) outside LARGE_OFFSET: each computed torch chain (its own chain +
    # its kept native LN statistics; mu2 / rs2 absent where F4's bit-identity rule did not keep them = a MISSING torch-statistics
    # shadow) as torch_*_lnstat, in scope per TC.shadows_for (torch_mps_lnstat not in MPS_LN_UNFIT); class (e), design II
    # (M6-46): in TC.TORCH_CHAIN_SHADOW_GROUPS torch_cpu's chain as TC.SHADOW_TORCH_CHAIN (fail-closed). Shallow copies: the
    # baselines' own dicts (and their caches) are not shared with the shadows.
    byimpl = {b["_impl"]: b for b in base}
    for c_, sname in TC.SHADOW_LNSTAT.items():
        if c_ in byimpl and sname in TC.shadows_for("T15", group, TC.TORCH_LN_STATS_SHADOW[0], "d1", chains=(c_,)):
            shadows[sname] = dict(byimpl[c_], _impl=sname, _group=group)
    if group in TC.TORCH_CHAIN_SHADOW_GROUPS:
        shadows[TC.SHADOW_TORCH_CHAIN] = dict(byimpl["torch_cpu"], _impl=TC.SHADOW_TORCH_CHAIN, _group=group)
    Rf["_shadows"] = shadows
    Rf["_torch_ln_stats"] = lnst
    Rf["_in"] = {"x": x, "p": p, "shape": shape, "B": B, "C": C, "K": K, "kv": kv}   # D1: the run's inputs (local references)
    Rf["_lanes"] = R.default_attn_lanes(shape["dh"]) if lanes is None else lanes
    fz = TC.ftz_inputs(x, p)       # fix round 5 (E1): R_ftz once per run when a float32 input / parameter is subnormal
    if fz is not None:
        Rf["_ftz"] = {k: v for k, v in R.block_forward(fz["x"], fz["p"], shape, B, C, K, kv_only=kv).items()
                      if torch.is_tensor(v) and k in NAMES}
        Rf["_ftz_info"] = {"n": fz["n"], "where": fz["where"]}
    return Rf, base


def reference_set_rms(g, B, C, K, kv, x, p, group, lanes=None):
    """reference_set under rmsnorm (reference_set dispatches here; design_T.md T2.4, design_R.md R3): the pinned body with three
    settings and two keys. S1: the torch chains' own statistics by TC.torch_rms_stats (rs1 / rs2 of torch._fused_rms_norm, kept
    only where its out (+ b) is bit-identical to the chain's xt1 / xt2; a chain whose op gives no rstd has none, decisions.md
    S2B-41); S3: the LARGE_OFFSET shadow welford_cpu is the blocked_cpu chain with the norm form TC.SHADOW_RMS_FORM; S4 / S12:
    torch_mps's exclusion as pinned (the pin's condition verbatim); S16: the blocked chains use block_forward's RMS default form.
    Rf["_norm"] = "rmsnorm" (compare's dispatch key); in group zero_rows Rf["_zero_rows"] = TC.zero_rows_expect of the run's own
    x, p (T1.5 (c); every pooled run's Rf too: Pool.inputs builds them through reference_set)."""
    if isinstance(group, bool):
        group = "offset_1e4" if group else "gauss"
    shape = TC.shape_dict(g)
    eps = R.shape_of(shape)["eps"]
    Rf = R.block_forward(x, p, shape, B, C, K, kv_only=kv)
    x32, p32 = x.float(), to(p, torch.float32, "cpu")
    lnst = {}            # S1 / S23: the torch chains' own RMS statistics (TC.torch_rms_stats; status per impl)

    def torch_chain(xd, pd, impl):
        fw = R.block_forward(xd, pd, shape, B, C, K, kv_only=kv, impl="torch")
        st, lnst[impl] = TC.torch_rms_stats(xd, fw, pd, eps)
        fw.update(st)
        return fw
    tcpu = torch_chain(x32, p32, "torch_cpu")
    base = [dict(tcpu, _impl="torch_cpu"),
            dict(R.block_forward(x32, p32, shape, B, C, K, kv_only=kv, impl="blocked", k_block=8, attn_lanes=lanes),
                 _impl="blocked_cpu")]
    if mps_ok():
        xm, pm = x32.to(MPS), to(p, torch.float32, MPS)
        if group not in TC.LARGE_OFFSET and group not in TC.MPS_LN_UNFIT:    # fix round 4, D2: never counts there
            base.append(dict(_cpu(torch_chain(xm, pm, "torch_mps")), _impl="torch_mps"))
        base.append(dict(_cpu(R.block_forward(xm, pm, shape, B, C, K, kv_only=kv, impl="blocked", k_block=8, attn_lanes=lanes)),
                         _impl="blocked_mps"))
        del xm, pm
        free_mps()
    if TC.ill_conditioned(group):     # deviation 60 (verify R2): baseline 3 in Metal's accumulation order (k_block 1), CPU
        base.append(dict(R.block_forward(x32, p32, shape, B, C, K, kv_only=kv, impl="blocked", k_block=1, attn_lanes=lanes),
                         _impl="blocked_seq"))
    for b in base:
        b["_group"] = group
        for k in ("probs", "rows"):
            b.pop(k, None)
    s_ = R.shape_of(shape)
    _, lse_t, _ = R._attention(tcpu["qkv"], B, C, K, s_["H"], s_["dh"], s_["E"], "exact", kv, False, None, False)
    shadows = {TC.SHADOW_TORCH_LSE: {"lse": lse_t, "qkv": tcpu["qkv"], "_impl": TC.SHADOW_TORCH_LSE, "_group": group}}
    if group in TC.LARGE_OFFSET:      # S3: the welford_cpu shadow in the RMS register form (design_R.md R7.2)
        sw = R.block_forward(x32, p32, shape, B, C, K, kv_only=kv, impl="blocked", k_block=8, attn_lanes=lanes,
                             ln_form=TC.SHADOW_RMS_FORM)
        for k in ("probs", "rows"):
            sw.pop(k, None)
        shadows[TC.SHADOW_WELFORD] = dict(sw, _impl=TC.SHADOW_WELFORD, _group=group)
    byimpl = {b["_impl"]: b for b in base}
    for c_, sname in TC.SHADOW_LNSTAT.items():
        if c_ in byimpl and sname in TC.shadows_for("T15", group, TC.TORCH_LN_STATS_SHADOW[0], "d1", chains=(c_,)):
            shadows[sname] = dict(byimpl[c_], _impl=sname, _group=group)
    if group in TC.TORCH_CHAIN_SHADOW_GROUPS:
        shadows[TC.SHADOW_TORCH_CHAIN] = dict(byimpl["torch_cpu"], _impl=TC.SHADOW_TORCH_CHAIN, _group=group)
    Rf["_shadows"] = shadows
    Rf["_torch_ln_stats"] = lnst
    Rf["_in"] = {"x": x, "p": p, "shape": shape, "B": B, "C": C, "K": K, "kv": kv}   # D1: the run's inputs (local references)
    Rf["_lanes"] = R.default_attn_lanes(shape["dh"]) if lanes is None else lanes
    fz = TC.ftz_inputs(x, p)       # fix round 5 (E1): R_ftz once per run when a float32 input / parameter is subnormal
    if fz is not None:
        Rf["_ftz"] = {k: v for k, v in R.block_forward(fz["x"], fz["p"], shape, B, C, K, kv_only=kv).items()
                      if torch.is_tensor(v) and k in NAMES}
        Rf["_ftz_info"] = {"n": fz["n"], "where": fz["where"]}
    Rf["_norm"] = "rmsnorm"
    if group == "zero_rows":          # T1.5 (c) / (d): the registered zero-row values of this run's own x, p
        Rf["_zero_rows"] = TC.zero_rows_expect(x, p, shape)
    return Rf, base


def _cpu(d):
    """The MPS baseline tensors moved to the CPU at once (keeps the GPU-side memory of the grid process small)."""
    return {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in d.items()}


def free_mps():
    sync()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _select(t, rows):
    return t if rows is None else t[rows]


def _base_list(base, nm, rows, group, version):
    """The counting baselines of nm as (impl, tensor) pairs (named: fix round 5's widening guard needs the names)."""
    return [(b["_impl"], _select(b[nm].detach().cpu(), rows)) for b in base
            if b.get(nm) is not None and TC.baseline_counts(group, nm, b["_impl"], version, kind="e2e")]


def _rows_for(nm, keep):
    if keep is None:
        return None
    return keep[0] if nm in ("mu1", "rs1", "xt1", "qkv") else keep[1]


def e2e_worst_judged(metrics):
    """Deviation 68: the largest judged end-to-end ratio (max of e∞ / bound and, for n >= SMALL single runs, e2 / bound) and its
    tensor, over the later-stage tensors of one compare() (0 when nothing was judged end to end)."""
    best = (0.0, None)
    for k, v in metrics.items():
        j = v.get("e2e", {}).get("judged") if isinstance(v, dict) else None
        if not j or j.get("ok") is None:
            continue
        r = TC.ratio_of(j)
        if "n_pooled" not in j and j.get("n", 0) >= TC.SMALL:
            r = max(r, TC.ratio_of(j, "e2", "bound2"))
        if r > best[0]:
            best = (r, k)
    return [round(best[0], 4), best[1]]


_RK = ("ok", "e2", "einf", "bound2", "boundinf", "n", "reasons", "widen", "widen_max", "single_source", "ftz_ref", "dropped",
       "bound_before_drop", "shadow")          # fix round 5 part D (M4): dropped torch baselines; fix round 6 (F5): shadow
_RKP = _RK + ("n_pooled",)


def _ftz_sel(Rf, nm, rows):
    """Fix round 5 (E1): R_ftz of tensor nm of a run (rows selected), or None (the run has no float32-subnormal value)."""
    z = Rf.get("_ftz")
    return None if z is None or z.get(nm) is None else _select(z[nm], rows)


def _e2e_report(t, rsel, base, nm, rows, group, version, Rf=None):
    rr = TC.rule(t, rsel, _base_list(base, nm, rows, group, version), tensor=nm,
                 Rftz=None if Rf is None else _ftz_sel(Rf, nm, rows), group=group)
    return {"einf_ratio": TC.ratio_of(rr), "e2_ratio": TC.ratio_of(rr, "e2", "bound2") if rr["n"] >= TC.SMALL else None,
            "n": rr["n"], "single_run": True}


def _local_items(get, inp, keep, names, small_n):
    """D1: {name: ("large", (e2, einf)) | ("small", (T, R_local)) | ("missing", None)} for one implementation of one run. Rows
    selected like the e2e rule (keep); 'small' by the reference tensor's n (small_n: name -> bool). Large runs (no NaN-row
    selection, nothing pooled) are computed in blocks of whole batch elements (_local_items_chunked; D4 memory)."""
    if keep is None and not any(small_n.get(nm) for nm in names):
        ch = _local_items_chunked(get, inp, names)
        if ch is not None:
            return ch
    return _local_items_once(get, inp, keep, names, small_n)


def _local_items_chunked(get, inp, names):
    """The 'large' D1 items over row blocks of at most TC.LOCAL_CHUNK_ROWS rows (whole batch elements: every local stage is
    row-wise or, for attention, per batch element), errors accumulated with TC.errors_acc. None when one block would do, or when
    a saved tensor does not have the expected rows (e.g. probs saved for lse): then the caller computes it in one pass."""
    B, C, K, kv = inp["B"], inp["C"], inp["K"], inp["kv"]
    per = C + K
    nb = max(1, TC.LOCAL_CHUNK_ROWS // max(1, per))
    if nb >= B:
        return None
    nq = B * K if kv else B * per
    for nm in NAMES:
        t = get(nm)
        if torch.is_tensor(t) and t.numel():
            want_rows = B * per if nm in TC.FIRST_STAGE else nq
            if t.dim() == 0 or t.shape[0] != want_rows:
                return None
    acc, missing = {}, set()
    for b0 in range(0, B, nb):
        b1 = min(B, b0 + nb)
        full = torch.cat([torch.arange(b0 * C, b1 * C), torch.arange(B * C + b0 * K, B * C + b1 * K)])
        qrows = torch.arange(b0 * K, b1 * K) if kv else full

        def sub(nm, full=full, qrows=qrows):
            t = get(nm)
            if not torch.is_tensor(t) or not t.numel():
                return t
            return t[full] if nm in TC.FIRST_STAGE else t[qrows]
        inp_s = dict(inp, x=inp["x"][full], B=b1 - b0)
        for nm, T, Rl in TC.local_pairs(sub, inp_s, names):
            if T is None:
                missing.add(nm)
                continue
            TC.errors_acc_pos(acc.setdefault(nm, {}), T, Rl)       # fix round 5 (E4): + positions
    out = {}
    for nm in names:
        if nm in missing:
            out[nm] = ("missing", None)
        elif nm in acc:
            out[nm] = ("large", TC.errors_final(acc[nm]) + (int(acc[nm].get("nx", 0)), TC.errors_pos(acc[nm])))   # E4
    return out


def _local_items_once(get, inp, keep, names, small_n):
    out = {}
    for nm, T, Rl in TC.local_pairs(get, inp, names):
        if T is None:
            out[nm] = ("missing", None)
            continue
        base_nm = TC.EXTRA_CHECKS.get(nm, nm)
        rows = _rows_for(base_nm, keep)
        T, Rl = _select(T, rows), _select(Rl, rows)
        out[nm] = ("small", (T, Rl)) if small_n[nm] else ("large", TC.errors_nxp(T, Rl))   # (e2, einf, nx, pos): E4
    return out


def _local_base(b, inp, keep, names, small_n, group):
    """Cached D1 items of one baseline implementation (they do not depend on the candidate)."""
    key = ("_d1", tuple(sorted(names)), None if keep is None else (int(keep[0].sum()), int(keep[1].sum())))
    c = b.get("_d1cache")
    if c is None:
        c = b["_d1cache"] = {}
    if key not in c:
        want = [nm for nm in names if TC.baseline_counts(group, TC.EXTRA_CHECKS.get(nm, nm), b["_impl"], "d1", kind="local")]
        c[key] = _local_items(lambda nm: b.get(nm), inp, keep, want, small_n)
    return c[key]


def _f14_member_items(b, inp, keep, names, small_n):
    """F14 (fix round 6 A5b-3, M6-41 / M6-47): member b's paired items {kind: {name: _local_items item}} for the F14 kinds
    (TC.f14_cfg), each kind's P = TC.f14_attention on b's OWN float32 qkv, measured with _local_items against b's own local
    reference (the same row selection / chunking / E4 positions as b's own items); None when b has no qkv. Cached in the baseline's
    dict (P per kind; items per kind, names, keep and small flags), like _local_base."""
    qkv = b.get("qkv")
    if not torch.is_tensor(qkv) or not qkv.numel():
        return None
    s_ = R.shape_of(inp["shape"])
    c = b.setdefault("_f14cache", {})
    nms = tuple(sorted(names))
    kk = None if keep is None else (int(keep[0].sum()), int(keep[1].sum()))
    res = {}
    for kind in TC.f14_cfg()["kinds"]:
        if ("P", kind) not in c:
            c[("P", kind)] = TC.f14_attention(qkv, inp["B"], inp["C"], inp["K"], s_["H"], s_["dh"], s_["E"], inp["kv"], kind)
        key = ("items", kind, nms, kk, tuple(bool(small_n.get(n)) for n in nms))
        if key not in c:
            o, lse = c[("P", kind)]
            P = {"qkv": qkv, "o": o, "lse": lse}
            c[key] = _local_items(lambda n, P=P: P.get(n), inp, keep, list(nms), small_n)
        res[kind] = c[key]
    return res


def _orig_row(keep, nm, r):
    """Row r of an entry's selected rows -> the row in the full tensor (keep: None, a bool mask or an index tensor)."""
    rows = _rows_for(nm, keep)
    if rows is None:
        return int(r)
    idx = torch.nonzero(rows).reshape(-1) if rows.dtype == torch.bool else rows.reshape(-1)
    return int(idx[int(r)])


def _f14_argmax_large(Pt, qkv, inp, keep, nm):
    """F14 D information: (row, column) of the largest |P - R_local| of a large entry (o / lse) over the selected rows, the float64
    local reference computed per block of whole batch elements (any blocking: argmax only). -> (row in the full tensor, col)."""
    B, C, K, kv = inp["B"], inp["C"], inp["K"], inp["kv"]
    s_ = R.shape_of(inp["shape"])
    H, dh, E = s_["H"], s_["dh"], s_["E"]
    rows = _rows_for(nm, keep)
    mask = None
    if rows is not None:
        mask = torch.zeros(Pt.shape[0], dtype=torch.bool)
        mask[rows] = True
    nb = max(1, TC.LOCAL_CHUNK_ROWS // max(1, C + K))
    best = (-1.0, 0, 0)
    q64 = qkv.detach().to("cpu", torch.float64)
    for b0 in range(0, B, nb):
        b1 = min(B, b0 + nb)
        blk = torch.cat([q64[b0 * C:b1 * C], q64[B * C + b0 * K:B * C + b1 * K]])
        o_r, l_r, _ = R._attention(blk, b1 - b0, C, K, H, dh, E, "exact", kv, False, None, False)
        Rb = o_r if nm == "o" else l_r
        g = ([] if kv else list(range(b0 * C, b1 * C))) + [(0 if kv else B * C) + j for j in range(b0 * K, b1 * K)]
        g = torch.tensor(g, dtype=torch.long)
        d = (Pt.detach().to("cpu", torch.float64)[g] - Rb).abs()
        d = torch.where(torch.isfinite(Rb), torch.nan_to_num(d, nan=float("inf")), torch.full_like(d, -1.0))
        if mask is not None:
            d[~mask[g]] = -1.0
        if not d.numel():
            continue
        v, i = d.reshape(-1).max(0)
        if float(v) > best[0]:
            best = (float(v), int(g[int(i) // d.shape[1]]), int(i) % d.shape[1])
    return best[1], best[2]


def _f14_D(b, inp, kind, nm, row, col):
    s_ = R.shape_of(inp["shape"])
    head = col // s_["dh"] if nm == "o" else col
    return TC.f14_D(b["qkv"], inp["B"], inp["C"], inp["K"], s_["H"], s_["dh"], s_["E"], inp["kv"], kind, row, head)


def _f14_provider(base, inp, keep, names, small_n, nm):
    """F14 paired-item callable (TC.f14_scan) of the large stage-local entry nm of one run: m -> None (no such baseline / no qkv)
    or [(kind, e2, einf, {"D": ...})] -- P_m's errors from the same machinery as m's own local item; D (A5a-3's, information) at
    P_m's largest error."""
    by = {b["_impl"]: b for b in base}

    def prov(m):
        b = by.get(m)
        it = None if b is None else _f14_member_items(b, inp, keep, names, small_n)
        if it is None:
            return None
        out = []
        for kind, items in it.items():
            k_, v_ = items.get(nm, ("missing", None))
            if k_ != "large":
                return None
            o_, lse_ = b["_f14cache"][("P", kind)]
            row, col = _f14_argmax_large(o_ if nm == "o" else lse_, b["qkv"], inp, keep, nm)
            out.append((kind, v_[0], v_[1], {"D": _f14_D(b, inp, kind, nm, row, col)}))
        return out
    return prov


def _f14_provider_pooled(runs_b, nm):
    """F14 paired-item callable of a POOLED stage-local entry nm (TC.POOL_SEEDS runs): runs_b = [(base_s, inp_s, keep_s)] per run
    (run 0 first); m's paired runs concatenated against each run's own local reference, as rule_pooled_local concatenates the
    baselines (TC.errors_nxp on the flat concatenations); a run without m / its qkv -> missing (None)."""
    def prov(m):
        per = {}
        for s, (base_s, inp_s, keep_s) in enumerate(runs_b):
            b = next((bb for bb in base_s if bb["_impl"] == m), None)
            it = None if b is None else _f14_member_items(b, inp_s, keep_s, [nm], {nm: True})
            if it is None:
                return None
            for kind, items in it.items():
                k_, v_ = items.get(nm, ("missing", None))
                if k_ != "small":
                    return None
                per.setdefault(kind, []).append((v_[0], v_[1], b, inp_s, keep_s))
        out = []
        for kind, lst in per.items():
            e = TC.errors_nxp(TC._flat_cat([t for t, _, _, _, _ in lst]), TC._flat_cat([r for _, r, _, _, _ in lst]))
            best = (-1.0, None)
            for s, (t, r, b, inp_s, keep_s) in enumerate(lst):
                d = (t.detach().to("cpu", torch.float64) - r).abs()
                d = torch.where(torch.isfinite(r), torch.nan_to_num(d, nan=float("inf")), torch.full_like(d, -1.0))
                if d.numel():
                    v, i = d.reshape(-1).max(0)
                    if float(v) > best[0]:
                        best = (float(v), (s, b, inp_s, keep_s, int(i) // d.shape[1], int(i) % d.shape[1]))
            D = None
            if best[1] is not None:
                s, b, inp_s, keep_s, r_sel, col = best[1]
                D = _f14_D(b, inp_s, kind, nm, _orig_row(keep_s, nm, r_sel), col)
                if D is not None:
                    D["run"] = s
            out.append((kind, e[0], e[1], {"D": D}))
        return out
    return prov


def _shadow_chains(Rf):
    """A5b-2: the torch chains computed for this run (reference_set's per-impl torch_ln_stats status keys); an Rf without that
    record -> both (the scope by rule alone: a torch-statistics shadow that is then absent is missing, never silently dropped)."""
    st = Rf.get("_torch_ln_stats")
    return tuple(st) if isinstance(st, dict) else TC.TORCH_IMPLS


def _shadow_names(Rf, nm, group, version):
    """The entry's shadow impls (TC.shadows_for; an extra check by its base name), in scope for this run's torch chains."""
    return TC.shadows_for("T15", group, TC.EXTRA_CHECKS.get(nm, nm), version, chains=_shadow_chains(Rf))


def _shadow_list(Rf, nm, rows, group, version):
    """Fix round 6, F5: None (entry nm has no shadow class under this rule version) or [(shadow impl, its tensor of nm, rows
    selected, or None = missing)] from Rf["_shadows"] (reference_set); A5b-2: several shadows per entry (M6-36 (b))."""
    ss = _shadow_names(Rf, nm, group, version)
    if not ss:
        return None
    out = []
    for s in ss:
        d = (Rf.get("_shadows") or {}).get(s)
        t = None if d is None else d.get(nm)
        out.append((s, None if t is None else _select(t.detach().cpu(), rows)))
    return out


def _shadow_local_items(Rf, inp, keep, names, small_n, group, version):
    """F5: {name: [(shadow impl, ("large" | "small" | "missing", value)), ...]} for the stage-local names with a shadow class:
    each shadow's D1 items against its OWN local references (cached in the shadow's dict, like _local_base); A5b-2: every shadow
    of the entry, in shadows_for's order."""
    out = {}
    by = {}
    for nm in names:
        for s in _shadow_names(Rf, nm, group, version):
            by.setdefault(s, []).append(nm)
            out.setdefault(nm, [])
    for s, nms in by.items():
        d = (Rf.get("_shadows") or {}).get(s)
        if d is None:
            for nm in nms:
                out[nm].append((s, ("missing", None)))
            continue
        key = ("_d1s", tuple(sorted(nms)), None if keep is None else (int(keep[0].sum()), int(keep[1].sum())))
        c = d.setdefault("_d1cache", {})
        if key not in c:
            c[key] = _local_items(lambda n, d=d: d.get(n), inp, keep, nms, small_n)
        for nm in nms:
            out[nm].append((s, c[key].get(nm, ("missing", None))))
    for nm in out:            # shadows_for's order (by is filled in name order, so restore the per-entry order)
        order = list(_shadow_names(Rf, nm, group, version))
        out[nm].sort(key=lambda it: order.index(it[0]))
    return out


def _pool_common(Bss, nm):
    """F4: pooled runs must list the same baselines; a torch baseline whose statistics were not bit-identical in some run (so it
    has no mu / rs there) is left out of that pooled entry in every run (a subset: the bound can only tighten), with a note.
    Any other mismatch is left to rule_pooled (it raises)."""
    names = [[b[0] for b in run] for run in Bss]
    if all(n == names[0] for n in names) or nm not in TC.TORCH_LN_STATS:
        return Bss, None
    common = [i for i in names[0] if all(i in n for n in names)]
    diff = sorted({i for n in names for i in n} - set(common))
    if any(i not in TC.TORCH_IMPLS for i in diff):
        return Bss, None
    return [[b for b in run if b[0] in common] for run in Bss], f"F4: {diff} without bit-identical statistics in some run"


def _seg_rows(nm, rows, Rf, kv):
    """NEW-SEG rows of segment nm: qkv's rows (keep[0] or all); kv_only Q segment: candidate rows only (context Q = 0 is checked
    separately)."""
    if not (kv and nm == TC.SEG_NAMES[0]):
        return rows
    N = Rf["qkv"].shape[0]
    BC = N - Rf["y"].shape[0]
    m = torch.ones(N, dtype=torch.bool) if rows is None else rows.clone()
    m[:BC] = False
    return m


def _seg_sel(t, nm, rows, E):
    return _select(t.detach().cpu(), rows)[:, TC.seg_cols(nm, E)]


def _would_fail(rr):
    """F6 report-only entry: would it fail if judged? (not ok, or -- A5b-2, M6-36 (e) -- its shadow check, run in mode "report",
    stored a would_fail item)."""
    return (not rr["ok"]) or bool((rr.get("shadow") or {}).get("would_fail"))


def compare(T, saved, Rf, base, kv, keep=None, extra=None, group=None, version="d1", stop_on_fail=False, infer=False):
    """§7 rule (+ deviation 46, + deviation 60 = rule "d1") for y + every saved tensor. keep: (xrow mask, qrow mask) or None.
    group: the input group (default: the one reference_set tagged). extra: callable -> the POOL_SEEDS - 1 further runs
    [(T, saved, Rf, base, keep)] of the same case (Pool.runner); called once, only when some judged tensor has n < SMALL.
    stop_on_fail: skip the pooled runs when a large tensor already failed (the verdict "fail" is then fixed; used by the mutation
    part). version: TC.RULE_VERSIONS ("step1" / "dev46" kept for before / after reports). infer: T is the inference op's y (no
    saved tensors). In the ILL_CONDITIONED groups under "d1" every tensor after the first stage (+ the extra checks xmid_inc /
    xmid_row / y_inc / y_row) is judged stage-locally (TC.local_pairs); the e2e ratios are kept as "e2e" (report only); the
    inference y is not judged by a rule there (infer == train bits, grid). Returns (fails, metrics).
    Fix round 6 (d1 / d1l only): F4 torch statistics (TC.baseline_counts; entries mu1 / rs1 / mu2 / rs2 carry "torch_ln_stats");
    F5 shadows (TC.shadows_for: every judging path gets the entry's shadows, several per entry since A5b-2; field "shadow"; on a
    report-only entry the shadows run in mode "report", M6-36 (e)); F6 in TC.E2E_REPORT_GROUPS the
    later-stage e2e entries except TC.E2E_KEEP_JUDGED are report-only ("e2e"/"report_only" with would_fail; no reason); NEW-SEG
    entries qkv_q / qkv_k / qkv_v in TC.SEG_GROUPS (fail names = the segment names). Fix round 6 part A5b-3 (F14, TC.f14_scope):
    the stage-local o / lse entries (single run and pooled) pass the paired-item callables (_f14_provider / _f14_provider_pooled:
    torch's attention on each member's own qkv against its own local reference) to the guard; field "paired" on such an entry
    when anything was computed (TC.f14_scan)."""
    if Rf.get("_norm") == "rmsnorm" and not Rf.get("_rms_inner"):    # step 2b (design_T.md T2.4 (k)): the RMS twin, on copies
        return compare_rms(T, saved, Rf, base, kv, keep=keep, extra=extra, group=group, version=version,
                           stop_on_fail=stop_on_fail, infer=infer)
    if group is None:
        group = base[0]["_group"] if base else "gauss"
    d1 = version in TC.D1_VERSIONS and TC.ill_conditioned(group)
    e2e_judged = d1 and version in TC.D1_E2E_JUDGED    # round 3 (deviation 68): later stages ALSO judged end to end
    fails, metrics, small, esmall, ssmall = [], {}, [], [], []
    got = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in saved.items()}
    got["y"] = T.detach().cpu()
    local_names = []
    for nm in NAMES:
        r = Rf.get(nm)
        t = got.get(nm)
        if r is None:
            continue
        if t is None or (torch.is_tensor(t) and t.numel() == 0 and r.numel() > 0):
            metrics[nm] = "not saved"
            continue
        if nm == "lse" and t.dim() == 4:
            metrics[nm] = "P saved (probs): compared separately"
            continue
        rows = _rows_for(nm, keep)
        rsel = _select(r, rows)
        tsel = _select(t.detach().cpu(), rows)
        if d1 and nm not in TC.FIRST_STAGE:
            rep = _e2e_report(tsel, rsel, base, nm, rows, group, version, Rf)
            if infer:
                metrics[nm] = {"ok": True, "report_only": "D1: inference y judged by infer == train bits", "e2e": rep,
                               "einf": 0.0, "boundinf": 1.0, "n": rep["n"]}
                continue
            local_names.append(nm)
            metrics[nm] = {"e2e": rep}
            if e2e_judged:
                # deviation 68 (recheck M1): the same tensor end to end against the d1 baselines (incl. blocked_seq), factor 4 and
                # floors; n < SMALL pooled over the POOL_SEEDS runs (below). Fail name "e2e:<name>" (never the local name).
                # Fix round 6, F6: report-only in TC.E2E_REPORT_GROUPS (except TC.E2E_KEEP_JUDGED): no fail / guard reason.
                if TC.pooled(rsel.numel(), version):
                    esmall.append(nm)
                else:
                    ro_ = TC.e2e_report_only(group, nm, version)
                    rr = TC.rule(tsel, rsel, _base_list(base, nm, rows, group, version), tensor="e2e:" + nm,
                                 Rftz=_ftz_sel(Rf, nm, rows), group=group, shadows=_shadow_list(Rf, nm, rows, group, version),
                                 sh_mode="report" if ro_ else None)     # A5b-2, M6-36 (e): report-only -> shadow reported only
                    if ro_:
                        rep["report_only"] = dict({k: rr[k] for k in _RK}, would_fail=_would_fail(rr))
                    else:
                        rep["judged"] = {k: rr[k] for k in _RK}
                        if not rr["ok"]:
                            fails.append("e2e:" + nm)
                            fails.extend(rr["reasons"])
            continue
        if TC.pooled(rsel.numel(), version):
            small.append(nm)
            continue
        rr = TC.rule(tsel, rsel, _base_list(base, nm, rows, group, version), tensor=nm, Rftz=_ftz_sel(Rf, nm, rows),
                     group=group, shadows=_shadow_list(Rf, nm, rows, group, version))
        metrics[nm] = {k: rr[k] for k in _RK}
        if not rr["ok"]:
            fails.append(nm)
            fails.extend(rr["reasons"])
    # ---- fix round 6, F6 NEW-SEG: qkv also judged per column third (run 0 now; pooled segments collected)
    segE = None
    if TC.seg_judged(group, version) and (isinstance(metrics.get("qkv"), dict) or "qkv" in small) and Rf.get("qkv") is not None:
        segE = Rf["qkv"].shape[1] // 3
        rows_q = _rows_for("qkv", keep)
        for sn in TC.SEG_NAMES:
            rs_ = _seg_rows(sn, rows_q, Rf, kv)
            rsel = _seg_sel(Rf["qkv"], sn, rs_, segE)
            if TC.pooled(rsel.numel(), version):
                ssmall.append(sn)
                continue
            fz = _ftz_sel(Rf, "qkv", rs_)
            rr = TC.rule(_seg_sel(got["qkv"], sn, rs_, segE), rsel,
                         [(i, b_[:, TC.seg_cols(sn, segE)]) for i, b_ in _base_list(base, "qkv", rs_, group, version)],
                         tensor=sn, Rftz=None if fz is None else fz[:, TC.seg_cols(sn, segE)], group=group)
            metrics[sn] = {k: rr[k] for k in _RK}
            if not rr["ok"]:
                fails.append(sn)
                fails.extend(rr["reasons"])
    # ---- D1 local judging (run 0 now; pooled names collected)
    lsmall = []
    sh_items = {}
    f14n = []
    if local_names:
        if "_in" not in Rf:
            raise ValueError("D1: Rf has no '_in' (inputs); build it with reference_set")
        inp = Rf["_in"]
        names = list(local_names) + [e for e, b in TC.EXTRA_CHECKS.items() if b in local_names]
        small_n = {nm: TC.pooled(_select(Rf[TC.EXTRA_CHECKS.get(nm, nm)], _rows_for(TC.EXTRA_CHECKS.get(nm, nm), keep)).numel(),
                                 version) for nm in names}
        if Rf.get("_ftz") is not None:          # fix round 5 (E1): no subnormal inputs in the ill groups; fail closed
            fails.append(f"unjudged:local:ftz_local:{Rf.get('_ftz_info')}")
        citems = _local_items(lambda nm: got.get(nm), inp, keep, names, small_n)
        bitems = [(b["_impl"], _local_base(b, inp, keep, names, small_n, group)) for b in base]
        sh_items = _shadow_local_items(Rf, inp, keep, names, small_n, group, version)     # F5
        f14n = [n_ for n_ in names if TC.f14_scope("T15", group, n_, version)]       # A5b-3 (F14): paired-reference entries
        for nm in names:
            kind, val = citems.get(nm, ("missing", None))
            entry = metrics.get(nm) if nm in metrics else {}
            if kind == "missing":
                # the stage's own input is not available: judged end to end (never left unjudged)
                bn = TC.EXTRA_CHECKS.get(nm, nm)
                if nm in TC.EXTRA_CHECKS:
                    continue
                rows = _rows_for(nm, keep)
                rr = TC.rule(_select(got[nm].detach().cpu(), rows), _select(Rf[nm], rows), _base_list(base, nm, rows, group, version),
                             tensor=nm, Rftz=_ftz_sel(Rf, nm, rows), group=group,
                             shadows=_shadow_list(Rf, nm, rows, group, version))
                entry.update({k: rr[k] for k in _RK}, local=False,
                             note="D1: stage input not available, judged end to end")
                metrics[nm] = entry
                if not rr["ok"]:
                    fails.append(nm)
                    fails.extend(rr["reasons"])
                continue
            if kind == "small":
                lsmall.append(nm)
                metrics[nm] = entry
                continue
            bl = [(i, it[nm][1]) for i, it in bitems if it.get(nm, ("missing",))[0] == "large"]
            shl = None
            if nm in sh_items:          # A5b-2: every shadow of the entry (M6-36 (b))
                shl = [(s_, sv if sk == "large" else None) for s_, (sk, sv) in sh_items[nm]]
            prov = _f14_provider(base, inp, keep, [n_ for n_ in f14n if not small_n[n_]], small_n, nm) if nm in f14n else None
            j = TC.judge_local(val, bl, nm, group=group, shadows=shl,
                               paired=prov)    # fix round 4: D3 + D2 guard; part D: M4; round 6: F5, A5b-3: F14
            n = int(_select(Rf[TC.EXTRA_CHECKS.get(nm, nm)], _rows_for(TC.EXTRA_CHECKS.get(nm, nm), keep)).numel())
            ok = j["ok"]
            entry.update(ok=bool(ok), e2=j["e2"], einf=j["einf"], bound2=j["bound2"], boundinf=j["boundinf"], n=n, local=True,
                         baselines=[i for i, _ in bl], reasons=j["reasons"], **TC.widen_of(j))
            metrics[nm] = entry
            if not ok:
                fails.append(nm)
                fails.extend(j["reasons"])
    need_runs = (small or lsmall or esmall or ssmall) and not (stop_on_fail and fails)
    if (small or lsmall or esmall or ssmall) and not need_runs:
        for nm in small + lsmall + ssmall:
            metrics.setdefault(nm, {}).update(ok=None, einf=0.0, boundinf=1.0, n=0, note="pooled runs skipped (stop_on_fail)")
        for nm in esmall:
            key_ = "report_only" if TC.e2e_report_only(group, nm, version) else "judged"
            metrics[nm]["e2e"][key_] = {"ok": None, "note": "pooled runs skipped (stop_on_fail)"}
    if need_runs:
        if extra is None:
            raise ValueError(f"deviation 46: tensors {small + lsmall + esmall + ssmall} have < {TC.SMALL} elements and need "
                             f"{TC.POOL_SEEDS} runs (extra=)")
        runs = extra()
        for nm in esmall:     # deviation 68: pooled end-to-end check of a later-stage tensor (d1 baselines)
            rows = _rows_for(nm, keep)
            Ts, Rs, Bss = [_select(got[nm].detach().cpu(), rows)], [_select(Rf[nm], rows)], [_base_list(base, nm, rows, group, version)]
            Rzs = [_ftz_sel(Rf, nm, rows)]
            Sss = [_shadow_list(Rf, nm, rows, group, version)]
            for (T_s, saved_s, Rf_s, base_s, keep_s) in runs:
                rows_s = _rows_for(nm, keep_s)
                t_s = T_s if nm == "y" else saved_s.get(nm)
                Ts.append(None if t_s is None else _select(t_s.detach().cpu(), rows_s))
                Rs.append(_select(Rf_s[nm], rows_s))
                Bss.append(_base_list(base_s, nm, rows_s, group, version))
                Rzs.append(_ftz_sel(Rf_s, nm, rows_s))
                Sss.append(_shadow_list(Rf_s, nm, rows_s, group, version))
            Bss, pnote = _pool_common(Bss, nm)
            ro_ = TC.e2e_report_only(group, nm, version)
            rr = TC.rule_pooled(Ts, Rs, Bss, tensor="e2e:" + nm, Rftzs=Rzs if any(z is not None for z in Rzs) else None,
                                group=group, shadows=None if Sss[0] is None else Sss,
                                sh_mode="report" if ro_ else None)     # A5b-2, M6-36 (e)
            m_ = {k: rr[k] for k in _RKP}
            if pnote:
                m_["note_f4"] = pnote
            if ro_:      # fix round 6, F6
                metrics[nm]["e2e"]["report_only"] = dict(m_, would_fail=_would_fail(rr))
                continue
            metrics[nm]["e2e"]["judged"] = m_
            if not rr["ok"]:
                fails.append("e2e:" + nm)
                fails.extend(rr["reasons"])
        for nm in small:
            rows = _rows_for(nm, keep)
            Ts, Rs, Bss = [_select(got[nm].detach().cpu(), rows)], [_select(Rf[nm], rows)], [_base_list(base, nm, rows, group, version)]
            Rzs = [_ftz_sel(Rf, nm, rows)]
            Sss = [_shadow_list(Rf, nm, rows, group, version)]
            for (T_s, saved_s, Rf_s, base_s, keep_s) in runs:
                rows_s = _rows_for(nm, keep_s)
                t_s = T_s if nm == "y" else saved_s.get(nm)
                Ts.append(None if t_s is None else _select(t_s.detach().cpu(), rows_s))
                Rs.append(_select(Rf_s[nm], rows_s))
                Bss.append(_base_list(base_s, nm, rows_s, group, version))
                Rzs.append(_ftz_sel(Rf_s, nm, rows_s))
                Sss.append(_shadow_list(Rf_s, nm, rows_s, group, version))
            Bss, pnote = _pool_common(Bss, nm)
            rr = TC.rule_pooled(Ts, Rs, Bss, tensor=nm, Rftzs=Rzs if any(z is not None for z in Rzs) else None, group=group,
                                shadows=None if Sss[0] is None else Sss)
            metrics[nm] = {k: rr[k] for k in _RKP}
            if pnote:
                metrics[nm]["note_f4"] = pnote
            if not rr["ok"]:
                fails.append(nm)
                fails.extend(rr["reasons"])
        for sn in ssmall:     # fix round 6, F6 NEW-SEG: a pooled segment (each run's own qkv rows, the same columns)
            rows0 = _seg_rows(sn, _rows_for("qkv", keep), Rf, kv)
            sl = TC.seg_cols(sn, segE)
            Ts, Rs = [_seg_sel(got["qkv"], sn, rows0, segE)], [_seg_sel(Rf["qkv"], sn, rows0, segE)]
            Bss = [[(i, b_[:, sl]) for i, b_ in _base_list(base, "qkv", rows0, group, version)]]
            fz = _ftz_sel(Rf, "qkv", rows0)
            Rzs = [None if fz is None else fz[:, sl]]
            for (T_s, saved_s, Rf_s, base_s, keep_s) in runs:
                rows_s = _seg_rows(sn, _rows_for("qkv", keep_s), Rf_s, kv)
                t_s = saved_s.get("qkv")
                Ts.append(None if t_s is None or not t_s.numel() else _seg_sel(t_s, sn, rows_s, segE))
                Rs.append(_seg_sel(Rf_s["qkv"], sn, rows_s, segE))
                Bss.append([(i, b_[:, sl]) for i, b_ in _base_list(base_s, "qkv", rows_s, group, version)])
                fz = _ftz_sel(Rf_s, "qkv", rows_s)
                Rzs.append(None if fz is None else fz[:, sl])
            rr = TC.rule_pooled(Ts, Rs, Bss, tensor=sn, Rftzs=Rzs if any(z is not None for z in Rzs) else None, group=group)
            metrics[sn] = {k: rr[k] for k in _RKP}
            if not rr["ok"]:
                fails.append(sn)
                fails.extend(rr["reasons"])
        if lsmall:
            cand = {nm: [citems[nm][1]] for nm in lsmall}
            bas = {nm: {} for nm in lsmall}
            shs = {nm: {} for nm in lsmall if nm in sh_items}         # F5: the shadows' pooled local items (A5b-2: several)
            for nm in shs:
                for s_, (sk, sv) in sh_items[nm]:
                    shs[nm].setdefault(s_, []).append(sv if sk == "small" else (None, None))
            for impl, it in bitems:
                for nm in lsmall:
                    if it.get(nm, ("missing",))[0] == "small":
                        bas[nm].setdefault(impl, []).append(it[nm][1])
            for (T_s, saved_s, Rf_s, base_s, keep_s) in runs:
                got_s = dict(saved_s)
                got_s["y"] = T_s
                small_s = {nm: True for nm in lsmall}
                ci_s = _local_items(lambda nm: got_s.get(nm), Rf_s["_in"], keep_s, lsmall, small_s)
                for nm in lsmall:
                    kind, val = ci_s.get(nm, ("missing", None))
                    cand[nm].append(val if kind == "small" else (None, None))
                for b in base_s:
                    it = _local_base(b, Rf_s["_in"], keep_s, lsmall, small_s, group)
                    for nm in lsmall:
                        if it.get(nm, ("missing",))[0] == "small":
                            bas[nm].setdefault(b["_impl"], []).append(it[nm][1])
                if shs:
                    si_s = _shadow_local_items(Rf_s, Rf_s["_in"], keep_s, list(shs), small_s, group, version)
                    for nm in shs:
                        got_ = dict(si_s.get(nm, []))
                        for s_ in shs[nm]:       # run 0's shadows; one absent in this run -> missing there (never a pass)
                            sk, sv = got_.get(s_, ("missing", None))
                            shs[nm][s_].append(sv if sk == "small" else (None, None))
            runs_b = [(base, inp, keep)] + [(base_s, Rf_s["_in"], keep_s) for (_, _, Rf_s, base_s, keep_s) in runs]   # F14
            for nm in lsmall:
                bb = {k: v for k, v in bas[nm].items() if len(v) == TC.POOL_SEEDS}
                sb = None
                if nm in shs:
                    sb = {k: [it for it in v if it[0] is not None] for k, v in shs[nm].items()}
                prov = _f14_provider_pooled(runs_b, nm) if nm in f14n else None          # A5b-3 (F14)
                rr = TC.rule_pooled_local(cand[nm], bb, tensor=nm, group=group, shadows=sb, paired=prov)
                metrics[nm].update({k: rr[k] for k in _RKP},
                                   local=True, baselines=sorted(bb),
                                   **({"paired": rr["paired"]} if rr.get("paired") is not None else {}))
                if not rr["ok"]:
                    fails.append(nm)
                    fails.extend(rr["reasons"])
    if kv and "qkv" in got and got["qkv"] is not None and got["qkv"].numel():
        BC = Rf["qkv"].shape[0] - (Rf["y"].shape[0])
        E = Rf["o"].shape[1]
        q = got["qkv"][:BC, :E]
        if q.numel() and not bool((q.detach().cpu() == 0).all()):
            fails.append("kv_only Q columns not 0")
    if version in TC.D1_VERSIONS and Rf.get("_torch_ln_stats") is not None:     # fix round 6, F4: per-run status, recorded
        for nm in TC.TORCH_LN_STATS:
            if isinstance(metrics.get(nm), dict):
                metrics[nm]["torch_ln_stats"] = Rf["_torch_ln_stats"]
    return fails, metrics


def compare_rms(T, saved, Rf, base, kv, keep=None, extra=None, group=None, version="d1", stop_on_fail=False, infer=False):
    """compare on copies without mu1 / mu2 (S5); then, on the training op, the mu exact check (S23) and in zero_rows the zero-row
    exact check (T1.5 (d)) of run 0 and of every pooled run the inner compare asked for, counted in metrics["_mu_exact"] /
    metrics["_zero_rows_exact"] (the caller pops both). Rf, saved, the runs extra returns and every dict in them stay unchanged.
    (design_T.md T2.4 (k), code of record; compare dispatches here when Rf["_norm"] is "rmsnorm" and the copy's flag _rms_inner
    is not set.)"""
    def strip(d):
        return {k: v for k, v in d.items() if k not in TC.RMS_MU_NAMES + ("_zero_rows",)}
    seen = []

    def extra_c():
        runs = extra()
        seen.extend(runs)
        return [(T_s, strip(sv_s), dict(strip(Rf_s), _rms_inner=True), b_s, k_s) for (T_s, sv_s, Rf_s, b_s, k_s) in runs]
    g_ = group if group is not None else (base[0]["_group"] if base else "gauss")
    if (g_ == "zero_rows") != (Rf.get("_zero_rows") is not None):
        raise ValueError(f"compare_rms: group {g_!r} and the zero-row expectation disagree")
    fails, metrics = compare(T, strip(saved), dict(strip(Rf), _rms_inner=True), base, kv, keep=keep,
                             extra=None if extra is None else extra_c, group=group, version=version,
                             stop_on_fail=stop_on_fail, infer=infer)
    if infer:
        return fails, metrics
    runs = [(saved, Rf)] + [(sv_s, Rf_s) for (_, sv_s, Rf_s, _, _) in seen]
    mu = TC.mu_exact_counts([sv for sv, _ in runs])
    fails = fails + [f"{nm}:not_pos0:{mu[nm][1]}" for nm in TC.RMS_MU_NAMES if mu[nm][1]] \
        + [f"{nm}:missing:{mu[nm][2]}" for nm in TC.RMS_MU_NAMES if mu[nm][2]]
    metrics["_mu_exact"] = mu
    if Rf.get("_zero_rows") is not None:
        zr = TC.zero_rows_counts([(sv, R_["_zero_rows"]) for sv, R_ in runs])
        fails += [f"zero_rows:exact:{nm}:{zr[nm][1] + zr[nm][2]}" for nm in ("mu1", "rs1", "xt1") if zr[nm][1] + zr[nm][2]]
        metrics["_zero_rows_exact"] = zr
    return fails, metrics


def needs_pool(Rf, keep=None, version="d1"):
    """Does any compared tensor of this case have n < SMALL (deviation 46 b)?"""
    for nm in NAMES:
        r = Rf.get(nm)
        if r is not None and TC.pooled(_select(r, _rows_for(nm, keep)).numel(), version):
            return True
    return False


class Pool:
    """Deviation 46 (b): the POOL_SEEDS - 1 further runs of one case (same config, B, C, K, kv_only, input group): inputs drawn
    with TC.draw_input(seed = TC.pool_seed(case_seed, s)), references + baselines, all made lazily on first use and kept."""

    def __init__(self, g, B, C, K, kv, group, case_seed, lanes=None):
        self.g, self.B, self.C, self.K, self.kv, self.group, self.case_seed = g, B, C, K, kv, group, case_seed
        self.lanes = lanes        # fix round 5 part C (deviation 98): the blocked baselines' lanes (reference_set)
        self._inp = None

    def inputs(self):
        if self._inp is None:
            self._inp = []
            for s in range(1, TC.POOL_SEEDS):
                x, p, info = TC.draw_input(self.g, self.B, self.C, self.K, self.group, TC.pool_seed(self.case_seed, s))
                Rf, base = reference_set(self.g, self.B, self.C, self.K, self.kv, x, p, self.group, lanes=self.lanes)
                self._inp.append((x, p, info, Rf, base, nan_keep(info, self.B, self.C, self.K, self.kv)))
        return self._inp

    def runner(self, M, ov, infer_tuning=None):
        """-> callable for compare(extra=): runs Metal with Tuning overrides ov on every further run (infer_tuning: the inference
        op with that Tuning instead, y only)."""
        def run():
            out = []
            for x, p, info, Rf, base, keep in self.inputs():
                if infer_tuning is not None:
                    y, saved = run_metal_infer(M, self.g, self.B, self.C, self.K, self.kv, x, p, infer_tuning), {}
                else:
                    y, saved, t, (cok, reason, path) = run_metal(M, self.g, self.B, self.C, self.K, self.kv, x, p, ov)
                    if not cok:
                        raise RuntimeError(f"pooled run refused by check: {reason}")
                out.append((y.detach().cpu(), {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in saved.items()},
                            Rf, base, keep))
                del y, saved
            free_mps()
            return out
        return run


def path_check(M, g, B, C, K, tname, t, path):
    """Independent §3.3 fit (threadgroup forms) / deviation-61 fit (register forms) vs the implementation's path choice, and for
    the default Tuning the fallback order register fused -> register split -> threadgroup -> tiled (D3)."""
    td = API.tuning_dict(t)
    notes, bad = [], []
    if td.get("attn.lanes") in (None, "auto", 0):
        td["attn.lanes"] = TC.default_lanes(g["dh"], td.get("attn.regs", 32))
    try:
        use = TC.fast_kernel_usage(TC.shape_dict(g), C, K, td)
    except KeyError as e:
        return [], [f"formula needs tuning field {e}"]
    budget = td.get("tg_mem_bytes", 32768) // 4
    accmax = td.get("acc_max", 16)
    for k, u in use.items():
        if u.get("form") == "reg":
            fits = u["fits"]
            why = f"register form needs {u['need']} fragments (budget {u['budget']}), {u['threads']} threads"
        else:
            fits = u["floats"] <= budget and u["acc"] <= accmax and u["threads"] <= 1024
            why = f"formula {u} exceeds budget {budget} / acc_max {accmax} / 1024 threads"
        pk = API.path_of(path, k)
        if pk is None:
            notes.append(f"{k}: no path entry")
            continue
        if td.get("path") == "tiled" and pk != "tiled":
            bad.append(f"{k}: path=tiled but {pk}")
        if not fits and pk == "fast":
            bad.append(f"{k}: {why}, but path fast")
        if fits and pk == "tiled" and td.get("path") == "auto" and not td.get("path_by_kernel"):
            notes.append(f"{k}: fits by formula ({u.get('form', 'tg')}) but tiled")
    if tname == "default":
        bad += fallback_order_check(g, C, K, td, path)
    return bad, notes


def _reg_space(kernel, d0, fuse_opts):
    """Register layouts default_for may try for `kernel` from the defaults d0 (flat): rows / cols from the shrink lists up to the
    default, sg = default / defaults.SHRINK_REG_SG_DIVS (the documented shrink space, deviation 61)."""
    from nnx_tfm.metal import defaults as DF
    rows = [r for r in DF.SHRINK_ROWS if r <= d0[f"{kernel}.rows"]] or [d0[f"{kernel}.rows"]]
    cols = [c for c in DF.SHRINK_COLS if c <= d0[f"{kernel}.cols"]] or [d0[f"{kernel}.cols"]]
    sgs = [d0[f"{kernel}.sg"] // q for q in DF.SHRINK_REG_SG_DIVS if d0[f"{kernel}.sg"] // q >= 1]
    return [(r, c, sg, fu) for fu in fuse_opts for sg in sgs for r in rows for c in cols]


def fallback_order_check(g, C, K, td, path):
    """D3: with the default Tuning, a register form that fits anywhere in the shrink space must be chosen before the next form:
    F3 register fused -> register split (+ F4) -> threadgroup -> tiled; F1 / F4 register -> threadgroup -> tiled (only where the
    defaults ask for the register form)."""
    from nnx_tfm.metal import defaults as DF
    d0 = dict(DF.DEFAULTS)
    shape = TC.shape_dict(g)
    bad = []

    def any_fit(kernel, fuse):
        for r, c, sg, fu in _reg_space(kernel, d0, [fuse]):
            n = TC.reg_need(kernel, shape, r, c, sg, fu)
            if n is not None and n <= d0[f"{kernel}.reg_tiles"] and 32 * sg <= 1024:
                return (r, c, sg)
        return None
    if d0.get("ffn.reg_form"):
        f_fused, f_split = any_fit("ffn", True), any_fit("ffn", False)
        chosen = ("reg_fused" if td["ffn.reg_form"] and td["ffn.fuse_ff2"] else "reg_split" if td["ffn.reg_form"]
                  else "tg") if API.path_of(path, "ffn") == "fast" else "tiled"
        want = "reg_fused" if f_fused else "reg_split" if f_split else None
        if want and chosen != want:
            bad.append(f"ffn order: {want} fits ({f_fused or f_split}) but {chosen} chosen")
        if not want and chosen.startswith("reg"):
            bad.append(f"ffn order: no register layout fits but {chosen} chosen")
    for kernel, pk in (("ln_mm", "ln_mm"), ("ff2", "ff2_res")):
        if not d0.get(f"{kernel}.reg_form"):
            continue
        if kernel == "ff2" and td["ffn.fuse_ff2"]:
            continue
        fit = any_fit(kernel, True)
        p_ = API.path_of(path, pk)
        chosen = ("reg" if td[f"{kernel}.reg_form"] else "tg") if p_ == "fast" else "tiled"
        if fit and chosen != "reg":
            bad.append(f"{kernel} order: register layout {fit} fits but {chosen} chosen")
        if not fit and chosen == "reg":
            bad.append(f"{kernel} order: no register layout fits but reg chosen")
    return bad


def make_tuning(M, shape, run, ov):
    """A grid Tuning: ov laid over default_for (step 1 / §8.2), or with ov["_fit"] (verify C2) Tuning.default_for(shape, run,
    overrides=ov) (the given fields fixed, the rest re-fitted)."""
    ov = dict(ov or {})
    if ov.pop("_fit", False):
        return M.Tuning.default_for(shape, run, overrides=ov)
    return API.tuning(M, shape, run, ov)


def run_metal(M, g, B, C, K, kv, x, p, ov):
    shape = API.block_shape(M, g)
    run = API.run_shape(M, B, C, K)
    t = make_tuning(M, shape, run, ov)
    ok, reason, path = API.check(M, shape, run, t)
    if not ok:
        return None, None, t, (ok, reason, path)
    y, saved = API.block_forward(M, x.float().to(MPS), to(p, torch.float32, MPS), shape, run, t, kv_only=kv)
    sync()
    return y, saved, t, (ok, reason, path)


def bits_equal(a, b):
    """Bit-for-bit equal float32 tensors (NaN payloads included)."""
    a, b = a.detach().cpu().contiguous(), b.detach().cpu().contiguous()
    return a.shape == b.shape and bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))


def run_metal_infer(M, g, B, C, K, kv, x, p, t):
    """The inference op (block_fwd_infer: the *_inf kernels, no saved tensors) with the same Tuning."""
    shape = API.block_shape(M, g)
    run = API.run_shape(M, B, C, K)
    y = M.block_forward(x.float().to(MPS), to(p, torch.float32, MPS), shape, run, t, kv_only=kv, saved=False)
    sync()
    return y


def nan_keep(info, B, C, K, kv):
    b = info.get("nan_sample")
    if b is None:
        return None
    N = B * (C + K)
    xr, qr = TC.sample_rows(b, B, C, K, kv)
    xm = torch.ones(N, dtype=torch.bool)
    xm[xr] = False
    nq = B * K if kv else N
    qm = torch.ones(nq, dtype=torch.bool)
    qm[qr] = False
    return xm, qm


SPECIAL_TUNINGS = ("default", "tiled", "tg")


def templates_of(M, g, B, C, K, t):
    """The templates of the forward kernels a Tuning generates ("mm_rows:f4" = the threadgroup F4)."""
    from nnx_tfm.metal import gen as G
    ge = G.generate_ex(API.block_shape(M, g), t, TC.pad8(C + K), c_pad=TC.pad8(C))
    out = set()
    for k in ge.kernels.values():
        if k.template == "mm_rows" and k.role == "f4":
            out.add("mm_rows:f4")
        elif k.template != "stub":
            out.add(k.template)
    return out


def part_grid(names, max_b, quick, min_b=None, inputs_sel="", groups_sel="", tunings_sel=""):
    """groups_sel: comma list of input-group names to run (all groups are still drawn, same random stream; D4 split)."""
    M = API.metal()
    API.need(M, "BlockShape", "RunShape", "Tuning", "check", "block_forward")
    recs, ok = [], True
    gsel = [x for x in groups_sel.split(",") if x]
    templates = set()
    for g, B, C, K, kv in TC.cases(names, max_b):
        if min_b and B < min_b:
            continue
        ci = TC.case_index(g, B, C, K, kv)       # stable over grid splits (verify R5): seed and special groups
        gen = torch.Generator().manual_seed(1000 + ci)
        shape = TC.shape_dict(g)
        N = B * (C + K)
        groups = [(k, s) for k, s in TC.BASE_GROUPS]
        specials = [] if quick else TC.specials_for(ci)
        tus = TC.tunings(g, C, K)
        if quick:
            tus = [t for t in tus if t[0] in ("default", "tiled")]
        if g["force_tiled_extra"] and not quick:
            tus.append(("tiled_again_seed", {"path": "tiled"}))
        inputs = []
        for kind, scale in groups:
            x = TC.gen_x(kind, N, g["d"], gen)
            p = TC.gen_params(shape, scale, gen)
            inputs.append((f"{kind}/w{scale:g}", x, p, {"nan_sample": None, "large_offset": False}, tus))
        for sp in specials:
            x = TC.gen_x("gauss", N, g["d"], gen)
            p = TC.gen_params(shape, 1.0, gen)
            x, p, info = TC.apply_special(sp, x, p, shape, B, C, K, gen)
            inputs.append((sp, x, p, info, [t for t in tus if t[0] in SPECIAL_TUNINGS]))
        inputs = [inp + (ii,) for ii, inp in enumerate(inputs)]
        if inputs_sel:      # all inputs are drawn (same random stream as a full run); only the selected ones run
            inputs = [i for i in inputs if (inputs_sel == "special" and "/" not in i[0])
                      or (inputs_sel != "special" and "/" in i[0] and inputs_sel in ("base", i[0].split("/")[0]))]
        if gsel:
            inputs = [i for i in inputs if i[0] in gsel or i[0].split("/")[0] in gsel]
        if tunings_sel:     # D4: only these Tuning settings (nan_fill runs only with "default" / "tiled" selected)
            tsel = tunings_sel.split(",")
            inputs = [i[:4] + ([t for t in i[4] if t[0] in tsel],) + i[5:] for i in inputs]
        for gname, x, p, info, tl, ii in inputs:
            refs = {}             # fix round 5 part C (deviation 98): (Rf, base, pool) per forward lanes of the arms; default first

            def refs_for(ov, x=x, p=p, gname=gname, ii=ii, refs=refs):
                L = TC.arm_lanes(g, B, C, K, kv, ov)[0]
                if L not in refs:
                    Rf_, base_ = reference_set(g, B, C, K, kv, x, p, gname, lanes=L)
                    refs[L] = (Rf_, base_, Pool(g, B, C, K, kv, gname, (1000 + ci) * 64 + ii, lanes=L))
                return refs[L]
            Rf, base, pool = refs_for({})
            keep = nan_keep(info, B, C, K, kv)
            ys = {}
            for tname, ov in tl:
                rec = {"case": g["name"], "B": B, "C": C, "K": K, "kv_only": kv, "group": gname, "tuning": tname}
                try:
                    Rf, base, pool = refs_for(ov)
                    rec["blocked_lanes"] = Rf["_lanes"]
                    y, saved, t, (cok, reason, path) = run_metal(M, g, B, C, K, kv, x, p, ov)
                except API.ApiMissing:
                    raise
                except Exception as e:  # noqa: BLE001
                    rec.update(ok=False, error=repr(e)[:400], tb=traceback.format_exc()[-800:])
                    recs.append(rec)
                    ok = False
                    continue
                if not cok:
                    rec.update(ok=False, error=f"check refused: {reason}")
                    recs.append(rec)
                    ok = False
                    continue
                # D4: move the outputs to the CPU at once and free the MPS copies (X B 512: ~0.2 GB per copy)
                y = y.detach().cpu()
                saved = {k_: (v_.detach().cpu() if torch.is_tensor(v_) else v_) for k_, v_ in saved.items()}
                free_mps()
                try:
                    fails, metrics = compare(y, saved, Rf, base, kv, keep, extra=pool.runner(M, ov))
                    # the inference variant (m6): bit-identical y to the training variant, and the §7 rule on its own (D1: in the
                    # ill-conditioned groups the bit test alone; the e2e ratio is reported)
                    y_inf = run_metal_infer(M, g, B, C, K, kv, x, p, t).detach().cpu()
                    free_mps()
                    inf_equal = bits_equal(y_inf, y)
                    fi, met_inf = compare(y_inf, {}, Rf, base, kv, keep, extra=pool.runner(M, ov, infer_tuning=t), infer=True)
                    rec["widen_infer"] = TC.widen_scan(met_inf)         # fix round 5 (E2): the inference y's judgement
                except API.ApiMissing:
                    raise
                except Exception as e:  # noqa: BLE001  (a refused / failing pooled run, deviation 46)
                    rec.update(ok=False, error="compare: " + repr(e)[:400], tb=traceback.format_exc()[-800:])
                    recs.append(rec)
                    ok = False
                    continue
                rec["infer_bit_equal_train"] = inf_equal
                if not inf_equal:
                    fails.append("infer y != train y")
                fails += [f"infer:{f}" for f in fi]
                pbad, pnotes = path_check(M, g, B, C, K, tname, t, path)
                rec["compared"] = sorted(k for k, v in metrics.items() if isinstance(v, dict))
                rec["pooled"] = sorted(k for k, v in metrics.items() if isinstance(v, dict) and "n_pooled" in v)
                rec["not_compared"] = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
                tpl = templates_of(M, g, B, C, K, t)
                templates |= tpl
                rec["widen"] = TC.widen_scan(metrics)                   # fix round 5 (E2): the widening guard's fields
                rec.update(path=path, fails=fails, path_bad=pbad, path_notes=pnotes, templates=sorted(tpl),
                           metrics={k: v for k, v in metrics.items() if not isinstance(v, dict) or not v.get("ok")},
                           worst_einf_ratio=max([TC.ratio_of(v) for v in metrics.values()
                                                 if isinstance(v, dict) and "einf" in v] or [0]))
                if TC.ill_conditioned(gname):
                    rec["local"] = sorted(k for k, v in metrics.items() if isinstance(v, dict) and v.get("local"))
                    rec["e2e_worst_einf_ratio_report"] = max([v["e2e"]["einf_ratio"] for v in metrics.values()
                                                              if isinstance(v, dict) and "e2e" in v] or [0])
                    rec["e2e_worst_judged"] = e2e_worst_judged(metrics)
                if keep is not None:   # the NaN sample: report whether the NaN pattern equals the reference's
                    xr = ~keep[1]
                    rec["nan_sample_pattern_equal"] = bool(torch.equal(torch.isnan(y.detach().cpu()[xr]), torch.isnan(Rf["y"][xr])))
                rec["ok"] = not fails and not pbad
                ok &= rec["ok"]
                ys[tname] = y.detach().cpu()
                recs.append(rec)
                del y, saved, y_inf
                free_mps()
            if ys:
                keys = sorted(ys)
                same = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:] if torch.equal(ys[a], ys[b])]
                recs.append({"case": g["name"], "B": B, "group": gname, "bitwise_equal_tuning_pairs": same, "ok": True,
                             "report_only": True})
            # nan_fill: every element written (finite inputs only)
            if info.get("nan_sample") is None and gname.startswith(("gauss", "wiz")):
                if True:
                    for tname, ov in (("default", {}), ("tiled", {"path": "tiled"})):
                        if tunings_sel and tname not in tunings_sel.split(","):
                            continue
                        rec = {"case": g["name"], "B": B, "K": K, "kv_only": kv, "group": gname, "tuning": tname + "+nan_fill"}
                        try:
                            y, saved, t, (cok, reason, path) = run_metal(M, g, B, C, K, kv, x, p, dict(ov, **{"debug.nan_fill": True}))
                        except API.ApiMissing:
                            raise
                        except Exception as e:  # noqa: BLE001
                            rec.update(ok=False, error=repr(e)[:400])
                            recs.append(rec)
                            ok = False
                            continue
                        unwritten = {}
                        for nm, tt in dict(saved, y=y).items():
                            if torch.is_tensor(tt) and tt.numel():
                                nn_ = int((~torch.isfinite(tt.detach().cpu())).sum())
                                if nn_:
                                    unwritten[nm] = nn_
                        nf_ov = dict(ov, **{"debug.nan_fill": True})
                        try:
                            fails, met_nf = compare(y, saved, Rf, base, kv, extra=pool.runner(M, nf_ov))
                            rec["widen"] = TC.widen_scan(met_nf)        # fix round 5 (E2): stored in every judging record
                        except Exception as e:  # noqa: BLE001
                            fails = ["compare: " + repr(e)[:300]]
                        rec.update(unwritten=unwritten, fails=fails, ok=not unwritten and not fails)
                        ok &= rec["ok"]
                        recs.append(rec)
    return {"ok": bool(ok), "records": recs, "n": len(recs), "templates": sorted(templates)}


# ------------------------------------------------------------------------------------------------ coverage (verify C2)
def part_coverage():
    """CPU only: every grid case x Tuning setting is planned and generated (no kernel runs); every template of TC.FWD_TEMPLATES
    must be generated at least once, and each FORM setting must actually produce its form somewhere."""
    M = API.metal()
    seen, by_form, rows = {}, {f: set() for f in TC.FORM_NAMES + ("min", "alt", "default", "tiled")}, []
    for g, B, C, K, kv in TC.cases():
        for tname, ov in TC.tunings(g, C, K):
            s_, r_ = API.block_shape(M, g), API.run_shape(M, B, C, K)
            t = make_tuning(M, s_, r_, ov)
            cok, reason, path = API.check(M, s_, r_, t)
            if not cok:
                rows.append({"case": g["name"], "B": B, "tuning": tname, "refused": str(reason)[:200]})
                continue
            tpl = templates_of(M, g, B, C, K, t)
            for x in tpl:
                seen.setdefault(x, []).append(f"{g['name']}/{B}/{tname}")
            if tname in by_form:
                by_form[tname] |= tpl
            rows.append({"case": g["name"], "B": B, "tuning": tname, "templates": sorted(tpl)})
    want_form = {"tg": {"ln_mm", "ffn"}, "f1reg": {"ln_mm_reg"}, "split_tgF4": {"mm_rows:f4"}, "split": {"ff2_reg"}}
    missing = [x for x in TC.FWD_TEMPLATES if x not in seen]
    form_missing = {f: sorted(w - by_form[f]) for f, w in want_form.items() if w - by_form[f]}
    alt_tiled_ffn = sum(1 for r in rows if r.get("tuning") == "alt" and "ffn" not in r.get("templates", [])
                        and "ffn_reg" not in r.get("templates", []))
    return {"ok": not missing and not form_missing, "missing_templates": missing, "form_missing": form_missing,
            "first_seen": {k: v[:3] for k, v in seen.items()}, "count": {k: len(v) for k, v in seen.items()},
            "alt_ffn_tiled_cases": alt_tiled_ffn, "rows": rows}


# ------------------------------------------------------------------------------------------------ tgmem
def part_tgmem(names):
    M = API.metal()
    rows, ok = [], True
    for g, B, C, K, kv in TC.cases(names or ["P", "B", "odd1", "ragged", "X", "large", "small_d", "bighead1024"], 64):
        for tname, ov in TC.tunings(g, C, K):
            shape = API.block_shape(M, g)
            run = API.run_shape(M, B, C, K)
            t = make_tuning(M, shape, run, ov)
            cok, reason, path = API.check(M, shape, run, t)
            if not cok:
                continue
            src = API.generate(shape, t, TC.pad8(C + K), C=C)
            lib = torch.mps.compile_shader(src)
            td = API.tuning_dict(t)
            if td.get("attn.lanes") in (None, "auto", 0):
                td["attn.lanes"] = TC.default_lanes(g["dh"], td.get("attn.regs", 32))
            use = TC.fast_kernel_usage(TC.shape_dict(g), C, K, td)
            for kk in L.kernels(src):
                name = kk["name"]
                base = name[4:] if name.startswith("nnx_") else name
                rep = getattr(getattr(lib, name), "static_thread_group_memory_length", None)
                tmpl = next((k for k in sorted(use, key=len, reverse=True) if base == k or base.startswith(k + "_")), None)
                row = {"case": g["name"], "tuning": tname, "kernel": name, "reported_bytes": rep}
                if tmpl and API.path_of(path, tmpl) == "fast" and use[tmpl].get("form") == "reg":
                    # D3: a register-form kernel declares no threadgroup memory at all: the pipeline reports exactly 0 B AND the
                    # generated kernel body (and the helpers it calls) declares no threadgroup array / pointer
                    decl = threadgroup_decls(src, name)
                    row.update(form="reg", want_bytes=0, body_threadgroup_decls=decl, ok=(rep == 0 and not decl))
                    ok &= row["ok"]
                elif tmpl and API.path_of(path, tmpl) == "fast" and not base.startswith(("bwd_", "attn_stream")):
                    # exact (m6): the pipeline number == the §3.3 arrays, each rounded up to 16 bytes
                    want = TC.aligned_bytes(use[tmpl]["arrays"])
                    row.update(formula_bytes=want, formula_floats=use[tmpl]["floats"], ok=rep == want)
                    ok &= row["ok"]
                else:
                    # tiled kernels (§3.4: mm_rows, row_stats, attn_stream_fwd): the implementation's own §3.3 / §3.4 arrays
                    # (gen.KernelInfo.tg_arrays, 16-byte aligned per array) must equal the pipeline's number exactly
                    want = impl_tg_bytes(shape, t, C, K, name)
                    if want is None:
                        row.update(ok=True, report_only=True)
                    else:
                        row.update(impl_formula_bytes=want, ok=rep == want)
                        ok &= row["ok"]
                rows.append(row)
    return {"ok": bool(ok), "rows": rows}


_TG_DECL = re.compile(r"\bthreadgroup\s+(?:const\s+)?[A-Za-z_][A-Za-z_0-9:<>]*\s*\*?\s*[A-Za-z_][A-Za-z_0-9]*\s*(?:\[|=|;|,|\))")
_FN_DEF = re.compile(r"(?m)^[ \t]*(?:template\s*<[^<>]*>\s*)?(?:static\s+)?(?:inline\s+)?[A-Za-z_][A-Za-z_0-9:<>]*\s+"
                     r"([A-Za-z_][A-Za-z_0-9]*)\s*\(")
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def _body(src, start):
    """The text from start to the end of the brace block that follows it."""
    j = src.index("{", start)
    depth, k = 0, j
    while k < len(src):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        k += 1
        if depth == 0:
            break
    return src[start:k]


def threadgroup_decls(src, kname):
    """Threadgroup declarations (arrays, pointers, parameters) in kernel kname's signature + body and in every function of the
    source it calls (transitively), comments stripped. [] = none."""
    src = _COMMENT.sub(" ", src)
    m = re.search(r"\bkernel\s+void\s+" + re.escape(kname) + r"\s*\(", src)
    if m is None:
        return [f"kernel {kname} not found in the source"]
    fns = {}
    for fm in _FN_DEF.finditer(src):
        nm = fm.group(1)
        if nm in ("if", "for", "while", "switch", "return") or nm in fns:
            continue
        try:
            body = _body(src, fm.start())
        except ValueError:
            continue
        if ";" in src[fm.end():src.index("{", fm.start())]:   # a prototype / call, not a definition
            continue
        fns[nm] = body
    seen, todo, out = set(), [_body(src, m.start())], []
    while todo:
        b = todo.pop()
        out += [x.group(0) for x in _TG_DECL.finditer(b)]
        for nm in re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)\s*(?:<[^<>()]*>)?\s*\(", b):
            if nm in fns and nm not in seen and nm != kname:
                seen.add(nm)
                todo.append(fns[nm])
    return out


def impl_tg_bytes(shape, t, C, K, kname):
    try:
        from nnx_tfm.metal import gen as G, config as CF
        ge = G.generate_ex(shape, t, TC.pad8(C + K), c_pad=TC.pad8(C))
        k = ge.kernels.get(kname)
        if k is None:
            return None
        return CF._arrays_bytes(k.tg_arrays) if k.tg_arrays else 0
    except (ImportError, AttributeError, TypeError):
        return None


# ------------------------------------------------------------------------------------------------ gate (T15c)
def part_gate(names):
    M = API.metal()
    TM.qsilu_module()
    TM.rsilu_module()
    rows, ok = [], True
    sel = names or [g["name"] for g in TC.GRID if g["ffn"] in ("qswiglu", "rswiglu")]
    for ci, (g, B, C, K, kv) in enumerate(TC.cases(sel, 64)):
        if g["ffn"] not in ("qswiglu", "rswiglu"):
            continue
        gen = torch.Generator().manual_seed(77 + ci)
        shape = TC.shape_dict(g)
        N = B * (C + K)
        for grp in ("gauss", "gate_special", "scale_1e3"):
            x = TC.gen_x("gauss", N, g["d"], gen)
            p = TC.gen_params(shape, 1.0, gen)
            if grp != "gauss":
                x, p, _ = TC.apply_special(grp, x, p, shape, B, C, K, gen)
            for tname, ov in tuple([("default", {}), ("tiled", {"path": "tiled"})] + TC.FORM_TUNINGS):
                y, saved, t, (cok, reason, path) = run_metal(M, g, B, C, K, kv, x, p, ov)
                u, hid = saved.get("u"), saved.get("hid")
                if u is None or hid is None or hid.numel() == 0:
                    rows.append({"case": g["name"], "group": grp, "tuning": tname, "ok": False, "error": "u / hid not saved"})
                    ok = False
                    continue
                u, hid = u.detach().cpu().contiguous(), hid.detach().cpu().contiguous()
                h = g["h"]
                f = TM.qswiglu_f32_exact if g["ffn"] == "qswiglu" else TM.rswiglu_f32_exact
                want = f(u.double(), h).float()
                tiny = torch.finfo(torch.float32).tiny
                sub = lambda t: (t != 0) & (t.abs() < tiny)  # noqa: E731
                mask = ~(sub(u[:, :h]) | sub(u[:, h:]) | sub(want) | sub(hid))
                eq = (hid.view(torch.int32) == want.contiguous().view(torch.int32)) | (torch.isnan(hid) & torch.isnan(want))
                n_bad = int((~eq & mask).sum())
                rows.append({"case": g["name"], "B": B, "group": grp, "tuning": tname, "elements": int(mask.sum()), "mismatch": n_bad,
                             "subnormal_positions_skipped": int((~mask).sum()), "ok": n_bad == 0})
                ok &= n_bad == 0
    # fp_contract = fast breaks the gate bits (verifier m2: 749 / 13685 mismatches on P); planning must refuse it for the
    # gated kinds whose bits T15c checks, so it can never reach a kernel
    for name in ("P", "gate"):
        g = TC.GRID_BY_NAME[name]
        C, K = g["CK"][0]
        s_, r_ = API.block_shape(M, g), API.run_shape(M, 3, C, K)
        cok, reason, _ = API.check(M, s_, r_, API.tuning(M, s_, r_, {"fp_contract": "fast"}))
        good = (not cok) and "fp_contract" in str(reason)
        rows.append({"case": name, "tuning": "fp_contract=fast", "check_ok": cok, "reason": reason, "ok": bool(good)})
        ok &= good
    return {"ok": bool(ok), "rows": rows}


# ------------------------------------------------------------------------------------------------ compile (T15d)
def part_compile(names):
    M = API.metal()
    rows, ok = [], True
    for ci, (g, B, C, K, kv) in enumerate(TC.cases(names or ["P", "B", "odd1", "ragged"], 64)):
        gen = torch.Generator().manual_seed(300 + ci)
        shape = TC.shape_dict(g)
        x = TC.gen_x("gauss", B * (C + K), g["d"], gen).float().to(MPS)
        p = to(TC.gen_params(shape, 1.0, gen), torch.float32, MPS)
        s, r = API.block_shape(M, g), API.run_shape(M, B, C, K)
        t = API.tuning(M, s, r)
        keys = [k for k in R.PARAM_NAMES if p[k] is not None]

        def f(x, *ws):
            pp = dict(zip(keys, ws))
            pp.update({k: None for k in R.PARAM_NAMES if k not in pp})
            return API.block_forward(M, x, pp, s, r, t, kv_only=kv)[0]
        torch._dynamo.reset()
        ye = f(x, *[p[k] for k in keys])
        try:
            fc = torch.compile(f, fullgraph=True, dynamic=False)
            yc = fc(x, *[p[k] for k in keys])
            yc2 = fc(x, *[p[k] for k in keys])
            sync()
            eq = torch.equal(ye.cpu(), yc.cpu()) and torch.equal(yc.cpu(), yc2.cpu())
            rows.append({"case": g["name"], "B": B, "kv_only": kv, "bitwise_equal": eq, "ok": eq})
        except Exception as e:  # noqa: BLE001
            rows.append({"case": g["name"], "B": B, "kv_only": kv, "error": repr(e)[:600], "ok": False})
        ok &= rows[-1]["ok"]
    return {"ok": bool(ok), "rows": rows}


# ------------------------------------------------------------------------------------------------ determinism
def part_determinism(names):
    M = API.metal()
    rows, ok = [], True
    busy_a = torch.randn(2048, 2048, device=MPS) if mps_ok() else None
    for ci, (g, B, C, K, kv) in enumerate(TC.cases(names or ["P", "B", "ragged", "X"], 1024)):
        gen = torch.Generator().manual_seed(500 + ci)
        shape = TC.shape_dict(g)
        x = TC.gen_x("gauss", B * (C + K), g["d"], gen)
        p = TC.gen_params(shape, 1.0, gen)
        for tname, ov in tuple([("default", {}), ("tiled", {"path": "tiled"})] + TC.FORM_TUNINGS):
            outs = []
            for i in range(3):
                if i == 2:
                    t0 = time.time()
                    while time.time() - t0 < 0.05:
                        busy_a = (busy_a @ busy_a).clamp_(-1, 1)
                    sync()
                y, saved, *_ = run_metal(M, g, B, C, K, kv, x, p, ov)
                outs.append([y.detach().cpu()] + [v.detach().cpu() for k, v in sorted(saved.items()) if torch.is_tensor(v)])
            eq = all(len(o) == len(outs[0]) and all(torch.equal(a, b) for a, b in zip(o, outs[0])) for o in outs[1:])
            rows.append({"case": g["name"], "B": B, "kv_only": kv, "tuning": tname, "bitwise_equal_3_runs": eq, "ok": eq})
            ok &= eq
    return {"ok": bool(ok), "rows": rows}


# ------------------------------------------------------------------------------------------------ mutation (T15e)
MUT_CASES = [("P", 3, 22, 1, False), ("odd1", 7, 9, 3, False), ("ragged", 9, 37, 5, False), ("gate", 64, 13, 8, False),
             ("B", 17, 14, 1, True), ("odd3", 33, 31, 2, False)]
MUT_GROUPS = ("gauss", "const_rows", "offset_1e4", "scale_1e-3")        # fix round 4 (D2): + scale_1e-3 (appended)


MUT_FORM_CASES = ("P", "odd1", "ragged", "gate")


def part_mutation(paths=("fast", "tiled") + TC.FORM_NAMES, sel=""):
    """T15e on the default Tuning (fast path where it fits), on path = tiled and (verify C2) on each kernel-form setting of
    TC.FORM_TUNINGS (cases MUT_FORM_CASES, nan_fill off): every mutation must be caught on each path / form (the forms carry the
    same mutation switches, so they are held to the same rule)."""
    M = API.metal()
    rows = []
    if sel:                       # --mut-paths: a subset of the paths / forms (split into processes)
        paths = tuple(p for p in paths if p in sel.split(","))
    caught = {(m, pth): False for m in R.MUTATIONS for pth in paths}
    caught_offset = {pth: False for pth in paths}
    form_ov = dict(TC.FORM_TUNINGS)
    for ci, (name, B, C, K, kv) in enumerate(MUT_CASES):
        g = TC.GRID_BY_NAME[name]
        shape = TC.shape_dict(g)
        gen = torch.Generator().manual_seed(900 + ci)
        N = B * (C + K)
        for grp in MUT_GROUPS:
            x = TC.gen_x("gauss", N, g["d"], gen)
            p = TC.gen_params(shape, 1.0, gen)
            info = {"large_offset": False}
            if grp != "gauss":
                x, p, info = TC.apply_special(grp, x, p, shape, B, C, K, gen)
            Rf, base = reference_set(g, B, C, K, kv, x, p, grp)
            pool = Pool(g, B, C, K, kv, grp, (900 + ci) * 64 + MUT_GROUPS.index(grp))
            for pth in paths:
                if pth in form_ov and name not in MUT_FORM_CASES:
                    continue
                for mu in R.MUTATIONS:
                    for nf in ((False,) if pth in form_ov else (False, True)):
                        ov = dict(form_ov.get(pth, {}), **{"debug.mutation": mu})
                        if pth == "tiled":
                            ov["path"] = "tiled"
                        if nf:
                            ov["debug.nan_fill"] = True
                        rec = {"case": name, "group": grp, "path": pth, "mutation": mu, "nan_fill": nf}
                        try:
                            y, saved, t, (cok, reason, path) = run_metal(M, g, B, C, K, kv, x, p, ov)
                            if not cok:
                                rec.update(caught=False, error=f"check refused: {reason}")
                            else:
                                fails, met_m = compare(y, saved, Rf, base, kv, extra=pool.runner(M, ov), stop_on_fail=True)
                                rec["widen"] = TC.widen_scan(met_m)     # fix round 5 (E2)
                                unwritten = [k for k, v in dict(saved, y=y).items() if torch.is_tensor(v) and v.numel() and nf and
                                             not bool(torch.isfinite(v.detach().cpu()).all())]
                                rec.update(caught=bool(fails or unwritten), fails=fails, unwritten=unwritten)
                        except API.ApiMissing:
                            raise
                        except Exception as e:  # noqa: BLE001
                            rec.update(caught=False, error=repr(e)[:300])
                        rows.append(rec)
                        if rec["caught"]:
                            caught[(mu, pth)] = True
                            if mu == "var_e_x2" and grp == "offset_1e4":
                                caught_offset[pth] = True
    ok = all(caught.values()) and all(caught_offset.values())
    return {"ok": bool(ok), "caught": {f"{m}@{pth}": v for (m, pth), v in caught.items()},
            "var_e_x2_caught_on_offset_group": caught_offset, "rows": rows}


# ------------------------------------------------------------------------------------------------ model level
def _model_run(cfg, B, C, K, cand, s):
    """One model-level run (seed index s; s = 0 = the step-1 seeds 11 / 12 / 13): float64 reference, CPU / MPS float32 torch
    model outputs, the Metal model's outputs and its block_backend_info()['used']."""
    off = 0 if s == 0 else TC.pool_seed(13, s)
    torch.manual_seed(11 + off)
    m64 = nt.TfmModel(cfg, block_backend="torch").double()
    TC.rerandomize(m64, torch.Generator().manual_seed(12 + off))
    g = torch.Generator().manual_seed(13 + off)
    xc = torch.randn(B, 4 * C, generator=g, dtype=torch.float64).float().double()
    xk = torch.randn(B, K, 4, generator=g, dtype=torch.float64).float().double() if cand else None
    with torch.no_grad():
        ref = R.model_forward(m64, xc, xk)
        mt_cpu = copy.deepcopy(m64).float()
        o_cpu = mt_cpu(xc.float(), None if xk is None else xk.float())
        mt_mps = copy.deepcopy(m64).float().to(MPS)
        o_mps = mt_mps(xc.float().to(MPS), None if xk is None else xk.float().to(MPS))
        mm = nt.TfmModel(cfg, block_backend="metal")
        mm.load_state_dict({k: v.float() for k, v in m64.state_dict().items()})
        mm.to(MPS)
        o_met = mm(xc.float().to(MPS), None if xk is None else xk.float().to(MPS))
    outs = {}
    for k in ("cand", "ctx"):
        t = getattr(o_met, k)
        outs[k] = (ref[k], None if t is None else t.cpu(), getattr(o_cpu, k), None if getattr(o_mps, k) is None else getattr(o_mps, k).cpu())
    used = info_of(mm).get("used")
    del mm, mt_mps, o_mps, o_met
    free_mps()
    return outs, used, ref["ran_blocks"]


def part_model():
    """Out.cand / Out.ctx of the Metal model vs the float64 reference model_forward, §7 rule (baselines: torch CPU, torch MPS);
    an output with < SMALL elements is judged over POOL_SEEDS runs (weights and inputs redrawn; deviation 46 b)."""
    G = TC.GRID_BY_NAME
    rows, ok = [], True
    for name, C, K, B, L, kw in (("P", 22, 1, 64, 3, {}), ("B", 14, 1, 64, 3, {"pooled": False}), ("odd1", 9, 3, 7, 2, {}),
                                 ("nocand", 22, 0, 9, 2, {"cand": False}), ("P", 22, 0, 9, 2, {}), ("B", 14, 0, 9, 2, {"pooled": False}),
                                 ("ragged", 37, 5, 9, 2, {})):
        cfg = TC.model_cfg(G[name], C, layers=L, **kw)
        cand = kw.get("cand", True)
        outs0, used, ran = _model_run(cfg, B, C, K, cand, 0)
        rec = {"case": name, "C": C, "K": K, "B": B, "L": L, "info_used": used}
        good = True
        more = None
        for k in ("cand", "ctx"):
            r, t, oc, om = outs0[k]
            if (r is None) != (t is None):
                rec[k] = "presence differs"
                good = False
                continue
            if r is None:
                continue
            if TC.pooled(r.numel()):
                if more is None:
                    more = [_model_run(cfg, B, C, K, cand, s)[0] for s in range(1, TC.POOL_SEEDS)]
                runs = [outs0[k]] + [m[k] for m in more]
                rr = TC.rule_pooled([q[1] for q in runs], [q[0] for q in runs],
                                    [[("torch_cpu", q[2]), ("torch_mps", q[3])] for q in runs], tensor=k)   # fix round 4: named
            else:
                rr = TC.rule(t, r, [("torch_cpu", oc), ("torch_mps", om)], tensor=k)
            rec[k] = rr
            good &= rr["ok"]
        if ran:
            good &= used == "metal"
        rec["widen"] = TC.widen_scan({k: rec[k] for k in ("cand", "ctx") if isinstance(rec.get(k), dict)})   # fix round 5
        rec["ok"] = bool(good)
        ok &= good
        rows.append(rec)
    return {"ok": bool(ok), "rows": rows}


# ------------------------------------------------------------------------------------------------ seeds (fix round 5 part C, E6 (b))
# Main-session decision E6 (b) (2026-11-09 ~07:00): a T15 seeds part mirroring T16's (t16_metal_bwd SEED_* / part_seeds). Cells =
# T16's SEED_CELLS (B17kv, P3, odd1_7kv) + P B1, dh3 B6, odd1 B7, small_d B3 (P B3 = T16's P3); groups offset_1e4, scores_1e4,
# outlier; SEED_N = 32 draws per cell and group; arms = SPECIAL_TUNINGS (the arms the T15 grid runs in special groups). Rule "g1q"
# per arm and cell (cell/group), the T16 values: failing share <= 0.05, max worst-ratio <= 2.0, median <= 0.5; the worst ratio of
# a record = the largest judged ratio of its compare (e∞ / bound; e2 / bound2 for an unpooled n >= SMALL entry; stage-local and
# e2e entries). A record failing for any reason other than its ratios fails the part (hard). Change NO T15 rule (E6 (c)).
# Seeds: seed = (3000 + ci) * 64 + gi, gi = the index in SEED_GROUPS, ci = SEED_CI0[cell] + i (i < n): ci 33000-39031, i.e. case
# seeds 2,304,000 - 2,689,986, disjoint from T15's grid (generator 1000 + case_index, pools (1000 + ci) * 64 + ii), part A's /
# recheck 4's fresh draws (ci >= 70000), T16's seeds part ((2000 + ci) * 64, ci 30000-32031 -> 2,048,000 - 2,177,986), the R1
# study (20000-22063), rechecks 1-3 (6100 / 7000 / 42000-42163 / 50000-58063), t15_rule (5000 + ci) * 64 / 8.8e6 / 7700 + ci,
# limits_ill 5_567_000+, constsweep 9_100_000+; pooled runs TC.pool_seed = POOL_SEED_BASE + 1009 * seed + s are then disjoint too.
SEED_CELLS = {"B17kv": ("B", 17, 14, 1, True), "P3": ("P", 3, 22, 1, False), "odd1_7kv": ("odd1", 7, 9, 3, True),
              "P1": ("P", 1, 22, 1, False), "dh3_6": ("dh3", 6, 5, 2, False), "odd1_7": ("odd1", 7, 9, 3, False),
              "small_d3": ("small_d", 3, 4, 2, False)}
SEED_GROUPS = ("offset_1e4", "scores_1e4", "outlier")
SEED_CI0 = {"B17kv": 33000, "P3": 34000, "odd1_7kv": 35000, "P1": 36000, "dh3_6": 37000, "odd1_7": 38000, "small_d3": 39000}
SEED_N = 32
SEED_ARMS = SPECIAL_TUNINGS
G1Q_RATE, G1Q_MAX, G1Q_MEDIAN = 0.05, 2.0, 0.5


def seeds_worst(metrics):
    """[largest judged ratio, its entry] of one compare (local and e2e judged entries; e2 for unpooled n >= SMALL entries)."""
    best = (0.0, None)
    for k, v in metrics.items():
        if not isinstance(v, dict):
            continue
        for tag, m in (("", v), ("e2e:", (v.get("e2e") or {}).get("judged") or {})):
            if not m or "einf" not in m or "boundinf" not in m or m.get("ok") is None:
                continue
            r = TC.ratio_of(m)
            if "n_pooled" not in m and (m.get("n") or 0) >= TC.SMALL and m.get("bound2"):
                r = max(r, TC.ratio_of(m, "e2", "bound2"))
            if not (r <= best[0]):
                best = (r, tag + k)
    return [best[0], best[1]]


def seeds_ratio_only(fails, metrics):
    """True iff every fail entry is a judged entry's name ("<t>" / "e2e:<t>" with <t> a key of metrics), i.e. the record failed on
    its ratios alone (guard / unjudged reasons and every other check are hard fails)."""
    return all(isinstance(metrics.get(f[len("e2e:"):] if f.startswith("e2e:") else f), dict) for f in fails)


def _metal_seed_runner(M):
    def run(g, B, C, K, kv, x, p, ov):
        y, saved, t, (cok, reason, path) = run_metal(M, g, B, C, K, kv, x, p, ov)
        if not cok:
            raise RuntimeError(f"check refused: {reason}")
        y = y.detach().cpu()
        saved = {k_: (v_.detach().cpu() if torch.is_tensor(v_) else v_) for k_, v_ in saved.items()}
        y_inf = run_metal_infer(M, g, B, C, K, kv, x, p, t).detach().cpu()
        free_mps()
        return y, saved, path, y_inf
    return run


def part_seeds(cells_sel="", groups_sel="", n=SEED_N, runner=None, arms=None):
    """runner(g, B, C, K, kv, x, p, ov) -> (y, saved, path, y_infer) on the CPU (default: Metal train + inference op); a CPU
    runner (dry run of the bookkeeping) may be passed. arms: (name, ov) list (default: SEED_ARMS from TC.tunings)."""
    if runner is None:
        M = API.metal()
        API.need(M, "BlockShape", "RunShape", "Tuning", "check", "block_forward")
        runner = _metal_seed_runner(M)
    cells, recs, ok = {}, [], True
    csel = [c for c in cells_sel.split(",") if c]
    gsel = [x for x in groups_sel.split(",") if x]
    for cname, (gname, B, C, K, kv) in SEED_CELLS.items():
        if csel and cname not in csel:
            continue
        g = TC.GRID_BY_NAME[gname]
        tl = arms if arms is not None else [t for t in TC.tunings(g, C, K) if t[0] in SEED_ARMS]
        for gi, grp in enumerate(SEED_GROUPS):
            if gsel and grp not in gsel:
                continue
            per = {}
            for i in range(n):
                ci = SEED_CI0[cname] + i
                seed = (3000 + ci) * 64 + gi
                x, p, info = TC.draw_input(g, B, C, K, grp, seed)
                keep = nan_keep(info, B, C, K, kv)
                refs = {}       # fix round 5 part D (check C5c-5): (Rf, base, pool) per forward lanes of the arm, as part_grid

                def refs_for(ov, x=x, p=p, refs=refs, seed=seed):
                    L = TC.arm_lanes(g, B, C, K, kv, ov)[0]
                    if L not in refs:
                        Rf_, base_ = reference_set(g, B, C, K, kv, x, p, grp, lanes=L)
                        refs[L] = (Rf_, base_, Pool(g, B, C, K, kv, grp, seed, lanes=L))
                    return refs[L]
                for tname, ov in tl:
                    rec = {"cell": cname, "case": gname, "B": B, "C": C, "K": K, "kv_only": kv, "group": grp, "tuning": tname,
                           "seed": seed, "ci": ci}
                    try:
                        Rf, base, pool = refs_for(ov)
                        rec["blocked_lanes"] = Rf["_lanes"]
                        y, saved, path, y_inf = runner(g, B, C, K, kv, x, p, ov)

                        def extra(ov=ov, pool=pool):
                            out = []
                            for x_, p_, info_, Rf_, base_, keep_ in pool.inputs():
                                y_, s_, _, _ = runner(g, B, C, K, kv, x_, p_, ov)
                                out.append((y_, s_, Rf_, base_, keep_))
                            return out
                        fails, met = compare(y, saved, Rf, base, kv, keep, extra=extra)
                        hard = [] if seeds_ratio_only(fails, met) else [f for f in fails if not isinstance(
                            met.get(f[len("e2e:"):] if f.startswith("e2e:") else f), dict)]
                        if not bits_equal(y_inf, y):
                            hard.append("infer y != train y")
                        rec.update(path=path, fails=fails[:12], hard=hard, worst=seeds_worst(met), widen=TC.widen_scan(met),
                                   ok=not fails and not hard)
                    except API.ApiMissing:
                        raise
                    except Exception as e:  # noqa: BLE001
                        rec.update(ok=False, hard=["error"], error=repr(e)[:400], tb=traceback.format_exc()[-1000:])
                    per.setdefault(tname, []).append(rec)
                    recs.append(rec)
                del refs
            out = {}
            for tname, _ in tl:
                xs = per.get(tname, [])
                hard = [x for x in xs if x.get("hard")]
                w = sorted(x["worst"][0] for x in xs if isinstance(x.get("worst"), list))
                nf = sum(1 for x in xs if not x.get("ok"))
                med = (w[(len(w) - 1) // 2] + w[len(w) // 2]) / 2 if w else None
                s_ = {"n": len(xs), "failures": nf, "rate": nf / len(xs) if xs else None, "median": med,
                      "max": w[-1] if w else None,
                      "hard_fails": [{k: x.get(k) for k in ("group", "tuning", "ci", "hard", "fails", "error")} for x in hard][:8],
                      "failing": [[x["ci"], x.get("worst")] for x in xs if not x.get("ok")][:16]}
                s_["ok"] = bool(xs) and len(xs) == n and not hard and s_["rate"] <= G1Q_RATE and s_["max"] <= G1Q_MAX \
                    and med <= G1Q_MEDIAN
                ok &= s_["ok"]
                out[tname] = s_
            cells[f"{cname}/{grp}"] = out
    return {"ok": bool(ok) and bool(cells), "rule": "g1q", "g1q": {"rate": G1Q_RATE, "max": G1Q_MAX, "median": G1Q_MEDIAN},
            "n_seeds": n, "seed_ci0": SEED_CI0, "cells": cells, "records": recs}


PARTS = ("torchdefault", "fallback", "limits", "grid", "tgmem", "gate", "compile", "determinism", "mutation", "model", "coverage",
         "limits_ill", "constsweep", "seeds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default=",".join(PARTS))
    ap.add_argument("--configs", default="")
    ap.add_argument("--max-b", type=int, default=0)
    ap.add_argument("--min-b", type=int, default=0, help="skip smaller B (split a config's grid by B to stay under 4 GB)")
    ap.add_argument("--inputs", default="", choices=("", "base", "special", "gauss", "wiz"),
                    help="only the base input groups / only the special groups (split a large config to stay under 4 GB)")
    ap.add_argument("--groups", default="", help="only these input groups (comma list; all are drawn, same random stream) -- D4 "
                    "split / limits_ill groups")
    ap.add_argument("--limit-seeds", type=int, default=8, help="limits_ill / constsweep seeds")
    ap.add_argument("--tunings", default="", help="grid: only these Tuning settings (comma list; D4 split)")
    ap.add_argument("--mut-paths", default="", help="mutation: only these paths / forms (fast, tiled, tg, f1reg, split, split_tgF4)")
    ap.add_argument("--n-seeds", type=int, default=SEED_N, help="seeds: draws per cell and group (>= SEED_N for the suite)")
    ap.add_argument("--seed-cells", default="", help="seeds: only these cells (comma list of SEED_CELLS names)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="", help="appended to the output file name (split grid runs)")
    a = ap.parse_args()
    parts = [p for p in a.part.split(",") if p]
    names = [c for c in a.configs.split(",") if c] or None
    t0 = time.time()
    res = {"parts": {}, "needs_impl": [], "args": vars(a), **TC.judging_env()}   # fix round 6 part A6 (M6-52 (b)): header
    res["ref"] = PINNED_MODEL_REF                    # the old version part torchdefault compares with
    for p in parts:
        if p not in ("torchdefault", "coverage") and not mps_ok():
            res["parts"][p] = PT.part_skipped(mps_skip_reason(), [])
            continue
        t1 = time.time()
        try:
            if p == "torchdefault":
                r = part_torchdefault()
            elif p == "fallback":
                r = part_fallback()
            elif p == "limits":
                r = part_limits()
            elif p == "grid":
                r = part_grid(names, a.max_b or None, a.quick, a.min_b or None, a.inputs, a.groups, a.tunings)
            elif p == "tgmem":
                r = part_tgmem(names)
            elif p == "gate":
                r = part_gate(names)
            elif p == "compile":
                r = part_compile(names)
            elif p == "determinism":
                r = part_determinism(names)
            elif p == "mutation":
                r = part_mutation(sel=a.mut_paths)
            elif p == "model":
                r = part_model()
            elif p == "coverage":
                r = part_coverage()
            elif p == "limits_ill":
                r = part_limits_ill(names, a.groups, a.limit_seeds)
            elif p == "constsweep":
                r = part_constsweep(a.limit_seeds)
            elif p == "seeds":
                r = part_seeds(a.seed_cells, a.groups, a.n_seeds)
            else:
                raise SystemExit(f"unknown part {p}")
        except API.ApiMissing as e:
            r = {"needs-impl": str(e)}
            res["needs_impl"].append(p)
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": repr(e)[:800], "tb": traceback.format_exc()[-1500:]}
        r["seconds"] = round(time.time() - t1, 1)
        res["parts"][p] = r
        print(f"{p:13s} ok={r.get('ok')} {('needs-impl: ' + r['needs-impl']) if 'needs-impl' in r else ''} ({r['seconds']} s)", flush=True)
    done = [r for r in res["parts"].values() if "skipped" not in r and "needs-impl" not in r]
    res["skippedParts"] = ["parts." + p for p in PT.skipped_parts(res["parts"])] + \
        ["parts." + p + "." + q for p, r in res["parts"].items() if isinstance(r, dict) for q in PT.skipped_parts(r)]
    res["pass"] = bool(all(r.get("ok") for r in done) and not res["needs_impl"])
    res["seconds"] = round(time.time() - t0, 1)
    suffix = "" if parts == list(PARTS) else "_" + "_".join(parts)
    if a.tag:
        suffix += "_" + a.tag
    PT.write_json(os.path.join(TC.OUT, f"t15_metal_fwd{suffix}.json"), res, default=str)   # scrubbed
    if not all(r.get("ok") for r in done):
        return 1
    return 3 if res["needs_impl"] else 0


if __name__ == "__main__":
    sys.exit(main())
