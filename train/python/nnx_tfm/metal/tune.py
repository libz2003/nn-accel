"""Auto-tuning and the tuning cache (DESIGN-metal.md §3.8). Eager only (metal_prepare or a direct call), never in forward.

Step 1b: every forward kernel is tuned. The block forward has three stages, timed separately (F1 = LN1 + qkv, F2 = attention,
F3 = proj + LN2 + FFN (+ F4)); a candidate is timed on the stages whose generated kernels it changes, against the current best,
on the same inputs. Coordinate descent over the stage coordinates f1, f2, f3, f4 (F4 only while F3 is split), TUNE_ROUNDS
rounds. Per coordinate:
  variants  each stage has forms / paths (VARIANTS): F1 threadgroup / register / tiled (row_stats + mm_rows); F2 fast /
            streaming; F3 register fused / register split (F3 + F4) / threadgroup fused / threadgroup split / tiled chain; F4
            register / threadgroup / tiled (mm_rows).
  phase A   the joint grid of each variant's main axes (defaults.TUNE_GRID), variants interleaved round-robin, nearest to the
            current best first; one screening measurement each (TUNE_SCREEN_REPS samples, interleaved with the best).
  phase B   the current best variant's secondary axes, one axis at a time.
  pruning   before timing: the §3.3 formulas, accumulator / thread / binding limits and the path the variant needs (config.check
            via plan.plan_block), a compile (failure = invalid), and the generated stage kernels (a candidate that generates the
            same kernels as one already seen is skipped).
  spill     (SpillTracker) along a tile axis, a step whose time is > TUNE_SPILL x the next smaller step's is dropped, with every
            point larger than it along one tile axis (other axes equal; a larger tile in any tile dimension needs more registers).
  noise     (noise_win) the best TUNE_FINALISTS screened candidates are measured TUNE_CONFIRM more times (TUNE_REPS samples each,
            interleaved with the best); a candidate wins only if it is >= TUNE_WIN faster in every one.
  check     (RefCheck) a winner is accepted only if its forward (train: y + every saved tensor; infer: y; kv_only too when K > 0)
            passes the §7 rule (+ deviation 46 (b)) against the CPU float64 reference on B <= TUNE_CHECK_B, with the float32
            baselines on the same batch. Rejected winners are recorded.
  budget    budget_s covers everything (setup, references, timing, checks): a step is started only if its estimated time fits.
Cache: JSON at a caller-given path (or the path set by configure(); None = this process's memory only), keyed by hardware id,
macOS, torch, nnx_tfm, the library sha (generator, templates, config / ops / hw / limits code), BlockShape (compile part), the
RunShape class (C, K, n_max, B bucket = next power of two) and train / infer. The value is the Tuning and the timing record.
"""

import dataclasses
import hashlib
import itertools
import json
import math
import os
import platform
import statistics
import subprocess
import time

import torch

from .. import spec as S
from . import config as CF
from . import defaults as DF
from . import gen
from . import hw
from . import limits as LM

ZERO, ONE, TWO = 0, 1, 2
STAGES = ("f1", "f2", "f3")
COORDS = ("f1", "f2", "f3", "f4")
# step 2-wgrad: a training tune also times and tunes the backward: stages b1 = G1 (bwd_ffn or its tiled chain), b2 = G2
# (bwd_attn fast / streaming), b3 = G3 (bwd_qkv or its tiled chain), bw = the tail (1-D sums + weight gradients: the wgrad kernel
# with colsum.mode in_wgrad / two_dispatch, or colsum + torch.mm); coordinates g1, g2, g3, wg
STAGES_BWD = ("b1", "b2", "b3", "bw")
COORDS_BWD = ("g1", "g2", "g3", "wg")
GRAD_NAMES = ("dx", "dln1_w", "dln1_b", "dw_qkv", "db_qkv", "dw_proj", "db_proj", "dln2_w", "dln2_b", "dw1", "db1", "dw2", "db2")
_MEM = {}
_HW = []
_LIB = []
_CONF = {"cache": None, "budget_s": None, "tail_check_gb": None}
LIB_FILES = ("gen.py", "config.py", "ops.py", "hw.py", "limits.py")   # step 1: the hashed files (now: every *.py of the package)


# ================================================================ configuration, keys, cache
def configure(cache=None, budget_s=None, tail_check_gb=None):
    """Process-wide defaults for callers that pass no cache / budget (the model entry metal_tuning="tune" / "cached" goes
    through plan._model_tuning, which passes neither): cache = JSON file path, budget_s = seconds, tail_check_gb = the memory
    cap of the long-segment tail check (None = defaults.TUNE_CHECK_LONG_MAX_GB). Returns the previous values."""
    prev = dict(_CONF)
    _CONF["cache"], _CONF["budget_s"], _CONF["tail_check_gb"] = cache, budget_s, tail_check_gb
    _forget_model_plans()
    return prev


def _forget_model_plans():
    """A model's planning memo must not outlive a change of the cache path or contents (plan.forget_model_plans)."""
    from . import plan as _plan
    _plan.forget_model_plans()


def hardware_id():
    """GPU model and core count (ioreg AGXAccelerator), else the CPU brand string, else the machine type."""
    if not _HW:
        hid = ""
        try:
            out = subprocess.run(["ioreg", "-rc", "AGXAccelerator", "-d1"], capture_output=True, text=True, check=False).stdout
            kv = {}
            for line in out.splitlines():
                if "=" in line:
                    k, v = line.split("=", ONE)
                    kv[k.strip().strip('"')] = v.strip().strip('"')
            if kv.get("model"):
                hid = f"{kv['model']} gpu-cores={kv.get('gpu-core-count', '?')}"
        except OSError:
            pass
        if not hid:
            try:
                hid = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                     check=False).stdout.strip()
            except OSError:
                hid = ""
        _HW.append(hid or platform.machine())
    return _HW[ZERO]


def library_sha256():
    """sha256 over the generator and templates (gen.templates_sha256), EVERY .py file of the metal package (what a Tuning compiles
    to, how it is dispatched, the defaults, the acceptance rule and the reference: verify T7), and the gate helper text that
    gen.gate_section copies from model.py's qsilu / rsilu modules. A change in any of them invalidates the cache entries."""
    if not _LIB:
        h = hashlib.sha256(gen.templates_sha256().encode())
        here = os.path.dirname(os.path.abspath(__file__))
        for fn in sorted(f for f in os.listdir(here) if f.endswith(".py")):
            with open(os.path.join(here, fn), "rb") as f:
                h.update(fn.encode())
                h.update(f.read())
        for kind in ("qswiglu", "rswiglu"):
            try:
                _, gsha = gen.gate_section(kind)
            except Exception as ex:  # noqa: BLE001  (no gate module: part of the key as such)
                gsha = f"unavailable: {type(ex).__name__}"
            h.update(f"{kind}:{gsha}".encode())
        _LIB.append(h.hexdigest())
    return _LIB[ZERO]


def b_bucket(B):
    p = ONE
    while p < B:
        p *= TWO
    return p


def tail_check_bytes(shape, B, C, K):
    """Fix round 2 (recheck R5): estimated extra memory (bytes) of RefCheck.check_tail_long at batch B (defaults TAIL_EST_*)."""
    s, c = shape, DF.TAIL_EST_COLS
    cols = c["d"] * s.d + c["E"] * s.E + c["F1"] * s.F1 + c["h"] * s.h + c["H"] * s.H + c["one"]
    pair = max(s.d + s.h, s.F1 + s.d, s.d + s.E, TWO * s.E + s.E + s.d)
    row = hw.FLOAT_BYTES * (cols + DF.TAIL_EST_X64_FLOATS * s.d + DF.TAIL_EST_PAIR_FLOATS * pair)
    return DF.TAIL_EST_CACHED * B * (C + K) * row


def tail_check_B(shape, run):
    """(B, info) of the long-segment tail check for a tune at run: the top of run's B bucket when tail_check_bytes fits the cap
    (configure tail_check_gb, else defaults.TUNE_CHECK_LONG_MAX_GB), else the largest B that fits (at least 1)."""
    cap_gb = _CONF.get("tail_check_gb")
    cap_gb = DF.TUNE_CHECK_LONG_MAX_GB if cap_gb is None else float(cap_gb)
    cap = cap_gb * DF.GIB_BYTES
    top = b_bucket(run.B)
    per_b = tail_check_bytes(shape, ONE, run.C, run.K)
    B = top if tail_check_bytes(shape, top, run.C, run.K) <= cap else max(ONE, min(top, int(cap // max(per_b, ONE))))
    return B, {"bucket_top": top, "cap_GB": cap_gb, "est_GB": tail_check_bytes(shape, B, run.C, run.K) / DF.GIB_BYTES,
               "est_GB_bucket_top": tail_check_bytes(shape, top, run.C, run.K) / DF.GIB_BYTES, "capped": B < top}


def tail_rows(shape, run, tun):
    """The longest wgrad-kernel segment (rows) of a backward at run with tun (ops.wgrad_segments over the candidate rows B K
    and all rows N; the longer one)."""
    from . import ops as OP
    segmax = CF.wgrad_segmax(shape, tun)
    return max(OP.wgrad_segments(run.N, tun.wgrad.rows, segmax)[ZERO], OP.wgrad_segments(run.B * run.K, tun.wgrad.rows, segmax)[ZERO])


_TAIL_WARNED = set()


def tail_guard_why(shape, run, tun, rows_checked, train=True):
    """Fix round 2 (recheck R5): None when a tuned Tuning may serve run, else the fallback reason (the run's longest wgrad
    segment is longer than any its tune checked). Only training entries with wgrad.mode = kernel and a recorded
    tail_rows_checked are guarded; the default itself is never replaced. The reason is warned once per (shape, rows)."""
    if not train or not isinstance(rows_checked, int) or isinstance(rows_checked, bool) or tun.wgrad.mode != "kernel":
        return None
    if tun == CF.Tuning.default_for(shape, run):
        return None
    need = tail_rows(shape, run, tun)
    if need <= rows_checked:
        return None
    why = (f"tail guard: rows per wgrad segment {need} at B {run.B} > {rows_checked} covered by the tune's checks; the "
           "default Tuning is used")
    k = (shape, need, rows_checked)
    if k not in _TAIL_WARNED:
        _TAIL_WARNED.add(k)
        import warnings
        warnings.warn(f"nnx_tfm metal: {why}", stacklevel=TWO + ONE)
    return why


def entry_rows_checked(shape, run, train=True):
    """tail_rows_checked of the in-memory entry of (shape, run class, train), or None."""
    hit = _MEM.get(cache_key(shape, run, train))
    tim = hit.get("timings") if hit else None
    return tim.get("tail_rows_checked") if isinstance(tim, dict) else None


def run_class(run):
    return {"C": run.C, "K": run.K, "n_max": run.n_max, "B_bucket": b_bucket(run.B)}


def key_fields(shape, run, train=True):
    """mode (step 2-wgrad): what the entry's tuning covered: "fwd+bwd" (a training tune: forward and backward kernels) or "fwd"
    (inference)."""
    return {"hardware": hardware_id(), "macos": platform.mac_ver()[ZERO], "torch": torch.__version__, "nnx_tfm": S.VERSION,
            "library_sha256": library_sha256(), "shape": shape.compile_key(), "run": run_class(run), "train": bool(train),
            "mode": "fwd+bwd" if train else "fwd"}


def cache_key(shape, run, train=True):
    return json.dumps(key_fields(shape, run, train), sort_keys=True, separators=(",", ":"))


def _cache_path(cache):
    return cache if cache is not None else _CONF["cache"]


def _load(path):
    if path and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}
    return {}


LAST_LOOKUP = {}


def frozen_violations(flat):
    """Fields of a cached flat Tuning that the tuner never sets but that differ from the defaults (TUNE_FROZEN_*): [] = fine."""
    bad = []
    for k, v in flat.items():
        if k in CF.BLOCK_FIELDS and v != CF.BLOCK_DEFAULTS[k]:     # step 3 (S3-1 (8)): numerics, never tuned (frozen)
            bad.append(f"{k}={v!r}")
        if k.startswith(DF.TUNE_FROZEN_PREFIXES) or k in DF.TUNE_FROZEN_FIELDS:
            if k in DF.DEFAULTS and v != DF.DEFAULTS[k]:
                bad.append(f"{k}={v!r}")
    return bad


def _file_mtime(path):
    try:
        return os.stat(path).st_mtime_ns if path else None
    except OSError:
        return None


def lookup(shape, run, cache=None, train=True):
    """The cached Tuning for (shape, run, train) or None. cache: a JSON file path (None = the configure() path, else this
    process's memory only). An entry whose Tuning no longer passes config.check for (shape, run) is ignored (LAST_LOOKUP says
    why)."""
    k = cache_key(shape, run, train)
    path = _cache_path(cache)
    hit = _MEM.get(k)
    src = "memory"
    if hit is not None and path and hit.get("_file_mtime") != _file_mtime(path):
        hit = None                           # the file changed since this entry was read / stored: the file wins (verify T7)
    if hit is None:
        hit = _load(path).get(k)
        src = "file"
        if hit is not None:
            hit = dict(hit, _file_mtime=_file_mtime(path))
    LAST_LOOKUP.clear()
    if hit is None:
        LAST_LOOKUP.update(found=False)
        return None
    bad = frozen_violations(hit.get("tuning", {}))
    if bad:
        LAST_LOOKUP.update(found=True, used=False, why=f"entry sets fields the tuner never tunes: {bad}")
        return None
    try:
        tun = CF.Tuning.from_flat(hit["tuning"], base=CF.Tuning.default_for(shape, run))
    except (KeyError, TypeError, ValueError) as ex:
        LAST_LOOKUP.update(found=True, used=False, why=f"unreadable entry: {ex}")
        return None
    ok, why, _ = CF.check(shape, run, tun)
    if not ok:
        LAST_LOOKUP.update(found=True, used=False, why=why)
        return None
    _MEM[k] = hit
    tim = hit.get("timings")
    why = tail_guard_why(shape, run, tun, tim.get("tail_rows_checked") if isinstance(tim, dict) else None, train)
    if why is not None:
        LAST_LOOKUP.update(found=True, used=False, why=why, tail_guard=True)
        return None
    LAST_LOOKUP.update(found=True, used=True, source=src)
    return tun


def store(shape, run, tun, timings, cache=None, train=True):
    """Write the entry (memory, and the JSON file when a path is given). The file's read-modify-write runs under an exclusive
    fcntl lock on <path>.lock, so concurrent tuners do not lose entries (verify T7). Refuses a Tuning with frozen fields changed."""
    bad = frozen_violations(tun.to_flat())
    if bad:
        raise ValueError(f"tune.store: the Tuning sets fields the tuner never tunes: {bad}")
    k = cache_key(shape, run, train)
    rec = {"tuning": tun.to_flat(), "timings": timings, "key_fields": key_fields(shape, run, train)}
    path = _cache_path(cache)
    if path:
        import fcntl
        with open(path + ".lock", "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                d = _load(path)
                d[k] = rec
                tmp = f"{path}.tmp{os.getpid()}"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(d, f, indent=ONE, sort_keys=True, default=str)
                os.replace(tmp, path)
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
    _MEM[k] = dict(rec, _file_mtime=_file_mtime(path))
    _forget_model_plans()


# ================================================================ the noise and spill rules (pure; T15f tests them)
def aa_halfwidth(ratios):
    """Half the interquartile range of A/A ratios (the current best timed against itself)."""
    if not ratios:
        return float(ZERO)
    q = sorted(ratios)
    n = len(q)

    def at(f):
        i = f * (n - ONE)
        lo = int(math.floor(i))
        hi = min(lo + ONE, n - ONE)
        return q[lo] + (q[hi] - q[lo]) * (i - lo)
    return (at(DF.TUNE_AA_Q[ONE]) - at(DF.TUNE_AA_Q[ZERO])) / TWO


def required_win(aa_ratios):
    """The win a candidate needs in every confirmation: max(TUNE_WIN, TUNE_AA_MULT x the A/A IQR half-width) (verify T1)."""
    return max(DF.TUNE_WIN, DF.TUNE_AA_MULT * aa_halfwidth(aa_ratios))


def noise_win(pairs, win=None, need=None):
    """pairs: [(t_candidate, t_best), ...] from independent interleaved measurements. True iff there are >= need (TUNE_CONFIRM)
    of them and the candidate is >= win (TUNE_WIN, or the A/A-based required_win) faster in every one."""
    win = DF.TUNE_WIN if win is None else win
    need = DF.TUNE_CONFIRM if need is None else need
    return len(pairs) >= need and all(tc <= tb * (ONE - win) for tc, tb in pairs)


class SpillTracker:
    """The spill rule: points are dicts (axis -> value); the tile axes are those listed. Points that differ only in one tile
    axis form a line along it. When a point's time (any consistent measure, e.g. the ratio to the current best) is > TUNE_SPILL x
    the time of the next smaller recorded value on its line, it is spilled: it, and every point larger than it along one of its
    tile lines, is dropped (blocked() returns the reason) and need not be timed. Order of recording does not matter."""

    def __init__(self, tile_axes, spill=None):
        self.axes = tuple(tile_axes)
        self.spill = DF.TUNE_SPILL if spill is None else spill
        self.t = {}
        self.spilled = {}

    @staticmethod
    def _key(p):
        return tuple(sorted((k, json.dumps(v)) for k, v in p.items()))

    def _line(self, p, a):
        return a, tuple(sorted((k, json.dumps(v)) for k, v in p.items() if k != a))

    def _on_line(self, p, a):
        ln = self._line(p, a)
        out = []
        for kk, (pp, t) in self.t.items():
            if a in pp and self._line(pp, a) == ln:
                out.append((pp[a], pp, t))
        return sorted(out, key=lambda r: r[ZERO])

    def record(self, p, t):
        """Record the time of p; returns the list of points newly marked spilled."""
        self.t[self._key(p)] = (dict(p), float(t))
        new = []
        for a in self.axes:
            if a not in p:
                continue
            line = self._on_line(p, a)
            for (v0, p0, t0), (v1, p1, t1) in zip(line, line[ONE:]):
                k1 = self._key(p1)
                if t1 > self.spill * t0 and k1 not in self.spilled:
                    self.spilled[k1] = f"spill: {a} {v0} -> {v1} costs {t1 / t0:.2f}x (> {self.spill}x)"
                    new.append(p1)
        return new

    def blocked(self, p):
        """None, or why p is dropped (it, or a smaller value on one of its tile lines, spilled)."""
        k = self._key(p)
        if k in self.spilled:
            return self.spilled[k]
        for a in self.axes:
            if a not in p:
                continue
            for v, pp, _ in self._on_line(p, a):
                kk = self._key(pp)
                if kk in self.spilled and _le(v, p[a]):
                    return f"{self.spilled[kk]} (and every larger {a})"
        return None


def _le(a, b):
    try:
        return a <= b
    except TypeError:
        return False


# ================================================================ the §7 rule (library copy; tests/t15_common.py is the test's own)
def _errors(T, Rf):
    T = T.detach().to("cpu", torch.float64).reshape(-ONE)
    Rf = Rf.detach().to("cpu", torch.float64).reshape(-ONE)
    if T.shape != Rf.shape:
        return float("inf"), float("inf")
    if T.numel() == ZERO:
        return float(ZERO), float(ZERO)
    fin = torch.isfinite(Rf)
    if not bool(torch.isfinite(T)[fin].all()):
        return float("inf"), float("inf")
    if not bool(fin.all()):
        nf = ~fin
        same = (torch.isnan(T[nf]) == torch.isnan(Rf[nf])) & ((T[nf] == Rf[nf]) | torch.isnan(Rf[nf]))
        if not bool(same.all()):
            return float("inf"), float("inf")
        T, Rf = T[fin], Rf[fin]
        if T.numel() == ZERO:
            return float(ZERO), float(ZERO)
    diff = T - Rf
    nr = float(torch.linalg.vector_norm(Rf))
    e2 = float(torch.linalg.vector_norm(diff)) / (nr if nr > ZERO else ONE)
    rms = float(torch.sqrt((Rf * Rf).mean()))
    einf = float(diff.abs().max()) / (rms if rms > ZERO else ONE)
    return e2, einf


def rule(T, Rf, baselines, pooled=False):
    """§7 on one tensor (T, Rf, baselines: tensors, or for pooled lists of the per-run tensors, concatenated). Returns dict(ok,
    e2, einf, bound2, boundinf, n)."""
    if pooled:
        T = torch.cat([t.detach().to("cpu", torch.float64).reshape(-ONE) for t in T])
        Rf = torch.cat([t.detach().to("cpu", torch.float64).reshape(-ONE) for t in Rf])
        baselines = [torch.cat([t.detach().to("cpu", torch.float64).reshape(-ONE) for t in b]) for b in baselines]
    e2, einf = _errors(T, Rf)
    bs = [_errors(b, Rf) for b in baselines]
    e2b = max([b[ZERO] for b in bs], default=float(ZERO))
    einfb = max([b[ONE] for b in bs], default=float(ZERO))
    b2 = DF.RULE_FACTOR * e2b + DF.RULE_E2_ABS
    binf = DF.RULE_FACTOR * einfb + DF.RULE_EINF_ABS
    ok = einf <= binf and (pooled or e2 <= b2)
    return {"ok": bool(ok), "e2": e2, "einf": einf, "bound2": b2, "boundinf": binf, "pooled": bool(pooled)}


MU_R_LSE = ("mu1", "rs1", "mu2", "rs2", "lse")


class RefCheck:
    """The tuner's correctness check (§3.8): Metal with a given Tuning vs the CPU float64 reference (reference.py impl exact),
    training forward (y + every saved tensor) and inference forward (y), kv_only False (and True when K > 0), on two batches:
    B_c = min(B, TUNE_CHECK_B) with TUNE_CHECK_GROUPS, and B_s = min(B, TUNE_CHECK_B_SMALL) (odd: partial last row tiles /
    sample groups) with TUNE_CHECK_SMALL_GROUPS (gauss, const_rows, offset_1e2, offset_1e4, scores_1e4). Baselines on the same
    batch: torch CPU, blocked CPU, torch MPS (not in the offset groups), blocked MPS (mu / rs / lse; every tensor in
    TUNE_CHECK_ILL), blocked k_block 1 CPU (TUNE_CHECK_ILL only). Tensors with fewer than RULE_SMALL elements are judged on e_inf
    over RULE_POOL_RUNS runs (fresh inputs per run). Also required (verify C4): the inference y bit-equal to the training y, and a
    second training run bit-identical (y + saved). References are computed once and kept."""
    NAMES = ("y", "mu1", "rs1", "xt1", "qkv", "lse", "o", "xmid", "mu2", "rs2", "xt2", "u", "hid")

    def __init__(self, shape, run, grads=False):
        from . import reference as R
        self.R = R
        self.shape = shape
        self.grads = bool(grads)          # step 2-wgrad: also the gradient check (check_grads) of a training tune
        self.runs = [(CF.RunShape(B=min(run.B, DF.TUNE_CHECK_B), C=run.C, K=run.K, n_max=run.n_max), DF.TUNE_CHECK_GROUPS)]
        bs = min(run.B, DF.TUNE_CHECK_B_SMALL)
        if bs != self.runs[ZERO][ZERO].B:
            self.runs.append((CF.RunShape(B=bs, C=run.C, K=run.K, n_max=run.n_max), DF.TUNE_CHECK_SMALL_GROUPS))
        else:
            self.runs = [(self.runs[ZERO][ZERO], DF.TUNE_CHECK_GROUPS + tuple(g for g in DF.TUNE_CHECK_SMALL_GROUPS
                                                                              if g not in DF.TUNE_CHECK_GROUPS))]
        self.run_c = self.runs[ZERO][ZERO]
        self.kvs = (False, True) if run.K else (False,)
        self._ref = {}
        self.seconds = float(ZERO)

    def _inputs(self, r, gname, scale, seed):
        g = torch.Generator().manual_seed(int(seed))
        s = self.shape
        f64 = torch.float64

        def q(t):
            return t.float().double()

        def U(o, i):
            b = ONE / math.sqrt(i)
            return q((torch.rand(o, i, generator=g, dtype=f64) * TWO - ONE) * b * scale), \
                q((torch.rand(o, generator=g, dtype=f64) * TWO - ONE) * b * scale)
        sp = DF.TUNE_CHECK_LN_SPREAD
        p = {"ln1_w": q(ONE + sp * torch.randn(s.d, generator=g, dtype=f64)), "ln1_b": q(sp * torch.randn(s.d, generator=g, dtype=f64)),
             "ln2_w": q(ONE + sp * torch.randn(s.d, generator=g, dtype=f64)), "ln2_b": q(sp * torch.randn(s.d, generator=g, dtype=f64))}
        p["w_qkv"], p["b_qkv"] = U(s.n_qkv, s.d)
        p["w_proj"], p["b_proj"] = U(s.d, s.E)
        p["w1"], p["b1"] = U(s.F1, s.d)
        p["w2"], p["b2"] = U(s.d, s.h)
        if not s.attn_bias:
            p["b_qkv"] = p["b_proj"] = None
        if not s.ffn_bias:
            p["b1"] = p["b2"] = None
        x = q(torch.randn(r.N, s.d, generator=g, dtype=f64))
        if gname == "const_rows":
            idx = torch.arange(ZERO, r.N, DF.TUNE_CHECK_CONST_EVERY)
            x[idx] = q(torch.randn(len(idx), ONE, generator=g, dtype=f64)).expand(-ONE, s.d)
        elif gname.startswith("offset_"):
            x = q(float(gname.split("_")[ONE]) + x)
        elif gname == "scores_1e4":
            p["w_qkv"][:TWO * s.E] = q(p["w_qkv"][:TWO * s.E] * DF.TUNE_CHECK_SCORES_F)
            if p["b_qkv"] is not None:
                p["b_qkv"][:TWO * s.E] = q(p["b_qkv"][:TWO * s.E] * DF.TUNE_CHECK_SCORES_F)
        if CF.rms_no_bias(s):                           # step 2b (S18): RMSNorm without bias: no ln biases (drawn above: I7)
            p["ln1_b"] = p["ln2_b"] = None
        return x, p

    def _attn_of(self, tun):
        """Fix round 5 part D (decision M5; as the test suite's per-arm comparators, E3-c item 4 / deviation 98): the blocked
        baselines' attention numerics follow the CANDIDATE Tuning tun: (forward dot lanes = config.attn_lanes, backward dot lanes
        = its bwd_attn lanes, bwd_attn.renorm, bwd_attn.dsum), never the defaults when tun overrides them."""
        bt = CF.bwd_attn_tuning(tun, self.shape)
        return (int(CF.attn_lanes(tun, self.shape)), int(CF.attn_lanes(tun, self.shape, backward=True)), bool(bt.renorm),
                str(bt.dsum))

    def _case(self, bi, gi, kv, seed_i, ak):
        """(x32 mps, params32 mps list, Rf, baselines) of batch bi, group gi, kv_only kv, run seed_i (cached); ak = _attn_of(the
        candidate Tuning): the blocked baselines use its forward lanes (cached per lanes; Rf and the torch baselines once)."""
        k = (bi, gi, kv, seed_i)
        if k not in self._ref:
            t0 = time.perf_counter()
            R, s = self.R, self.shape
            r, groups = self.runs[bi]
            gname, scale = groups[gi]
            x, p = self._inputs(r, gname, scale, DF.TUNE_CHECK_SEED + seed_i + gi * DF.RULE_POOL_RUNS + bi * DF.RULE_POOL_RUNS ** TWO)
            Rf = R.block_forward(x, p, s, r.B, r.C, r.K, kv_only=kv)
            x32 = x.float()
            p32 = {n: (v.float() if v is not None else None) for n, v in p.items()}
            xm = x32.to("mps")
            pm = {n: (v.to("mps") if v is not None else None) for n, v in p32.items()}
            ill = gname in DF.TUNE_CHECK_ILL
            tb = {"torch_cpu": R.block_forward(x32, p32, s, r.B, r.C, r.K, kv_only=kv, impl="torch")}
            # fix round 6, F12 (C9): torch_mps is no baseline in the offset groups (§7) nor in defaults.MPS_LN_UNFIT (D2: MPS's own
            # LayerNorm is unfit at tiny / zero row variance), the groups the test suites exclude it from
            if not gname.startswith("offset_") and gname not in DF.MPS_LN_UNFIT:
                tb["torch_mps"] = R.block_forward(xm, pm, s, r.B, r.C, r.K, kv_only=kv, impl="torch")
            tb = {nm: {kk: (v.detach().cpu() if torch.is_tensor(v) else v) for kk, v in b.items()} for nm, b in tb.items()}
            from . import PARAM_NAMES
            plist = [pm[n] for n in PARAM_NAMES]
            from . import norm_params                   # step 2b (S18, design_T.md T2.4): None RMS biases -> 0-element op arguments
            plist = norm_params(plist, s, xm)
            self._ref[k] = (xm, plist, {kk: (v.detach() if torch.is_tensor(v) else v) for kk, v in Rf.items()}, tb, ill, x32, p32,
                            pm)
            self.seconds += time.perf_counter() - t0
        xm, plist, Rf, tb, ill, x32, p32, pm = self._ref[k]
        kb = k + ("blocked", ak[ZERO])
        if kb not in self._ref:
            t0 = time.perf_counter()
            R, s = self.R, self.shape
            r = self.runs[bi][ZERO]
            fl = ak[ZERO]
            bb = {"blocked_cpu": R.block_forward(x32, p32, s, r.B, r.C, r.K, kv_only=kv, impl="blocked", k_block=hw.MMA,
                                                 attn_lanes=fl),
                  "blocked_mps": R.block_forward(xm, pm, s, r.B, r.C, r.K, kv_only=kv, impl="blocked", k_block=hw.MMA,
                                                 attn_lanes=fl)}
            if ill:
                bb["blocked_seq"] = R.block_forward(x32, p32, s, r.B, r.C, r.K, kv_only=kv, impl="blocked", k_block=ONE,
                                                    attn_lanes=fl)
            self._ref[kb] = {nm: {kk: (v.detach().cpu() if torch.is_tensor(v) else v) for kk, v in b.items()}
                             for nm, b in bb.items()}
            self.seconds += time.perf_counter() - t0
        bb = self._ref[kb]
        order = ("torch_cpu", "blocked_cpu", "torch_mps", "blocked_mps", "blocked_seq")     # the order before M5
        base = [(nm, tb[nm] if nm in tb else bb[nm]) for nm in order if nm in tb or nm in bb]
        return xm, plist, Rf, base, ill

    def _metal(self, e, bi, gi, kv, seed_i, ak, again=False):
        from . import ops as OP
        xm, plist, _, _, _ = self._case(bi, gi, kv, seed_i, ak)
        r = self.runs[bi][ZERO]
        with torch.no_grad():
            out = OP.call(e.key, xm, plist, r.B, r.C, r.K, kv, True)
            y_inf = OP.call(e.key, xm, plist, r.B, r.C, r.K, kv, False)
            out2 = OP.call(e.key, xm, plist, r.B, r.C, r.K, kv, True) if again else None
        got = dict(zip(self.NAMES, [t.detach().cpu() for t in out]))
        got["y_inf"] = y_inf.detach().cpu()
        if again:
            got["_again"] = [t.detach().cpu() for t in out2]
        return got

    @staticmethod
    def _bases(base, nm, ill):
        rn = "y" if nm == "y_inf" else nm
        return [b[rn] for impl, b in base if b.get(rn) is not None and (impl != "blocked_mps" or ill or rn in MU_R_LSE)]

    @staticmethod
    def _bits(a, b):
        a, b = a.contiguous(), b.contiguous()
        return a.shape == b.shape and bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))

    def check(self, tun):
        """-> (ok, report). report: per (batch, group, kv) the verdict per tensor, the worst einf / bound ratio, failures."""
        from . import plan as PL
        t0 = time.perf_counter()
        rep = {"B": [r.B for r, _ in self.runs], "cases": [], "fails": [], "worst_einf_over_bound": float(ZERO)}
        ak = self._attn_of(tun)                                     # M5: the candidate's attention numerics
        rep["blocked_attn"] = list(ak)
        for bi, (run_c, groups) in enumerate(self.runs):
            e, why = PL.plan_block(self.shape, run_c, tun, tuning_source="tuner")
            if e is None:
                return False, {"refused": why, "B": run_c.B}
            for gi, (gname, _) in enumerate(groups):
                for kv in self.kvs:
                    got0 = self._metal(e, bi, gi, kv, ZERO, ak, again=True)
                    _, _, Rf0, base0, ill = self._case(bi, gi, kv, ZERO, ak)
                    small, verdict = [], {}
                    for nm in self.NAMES + ("y_inf",):
                        if self.shape.norm == "rmsnorm" and nm in ("mu1", "mu2"):   # step 2b (S19, T2.4 (h)): mu exact, counted
                            t_ = got0.get(nm)
                            n_, bad_ = (ZERO, None) if t_ is None else (
                                t_.numel(), int((t_.contiguous().view(torch.int32) != ZERO).sum()))
                            verdict[nm] = {"ok": t_ is not None and bad_ == ZERO, "exact": True, "n": n_, "mismatch": bad_}
                            rep.setdefault("mu_exact", []).append([run_c.B, gname, kv, nm, n_, bad_])
                            continue
                        rn = "y" if nm == "y_inf" else nm
                        r = Rf0.get(rn)
                        t = got0.get(nm)
                        if r is None or t is None or t.numel() == ZERO:
                            continue
                        if r.numel() < DF.RULE_SMALL:
                            small.append(nm)
                            continue
                        verdict[nm] = rule(t, r, self._bases(base0, nm, ill))
                    if small:
                        runs = [(got0, Rf0, base0)]
                        for si in range(ONE, DF.RULE_POOL_RUNS):
                            _, _, Rf_s, base_s, _ = self._case(bi, gi, kv, si, ak)
                            runs.append((self._metal(e, bi, gi, kv, si, ak), Rf_s, base_s))
                        for nm in small:
                            rn = "y" if nm == "y_inf" else nm
                            Ts = [g_[nm] for g_, _, _ in runs]
                            Rs = [R_[rn] for _, R_, _ in runs]
                            bl = [self._bases(b_, nm, ill) for _, _, b_ in runs]
                            nb = min(len(b) for b in bl)
                            verdict[nm] = rule(Ts, Rs, [[b[j] for b in bl] for j in range(nb)], pooled=True)
                    if kv and got0.get("qkv") is not None:
                        BC = run_c.B * run_c.C
                        if not bool((got0["qkv"][:BC, :self.shape.E] == ZERO).all()):
                            verdict["kv_only_q_zero"] = {"ok": False}
                    verdict["infer_bits_equal_train"] = {"ok": self._bits(got0["y_inf"], got0["y"])}
                    first = [got0[nm] for nm in self.NAMES]
                    verdict["second_run_bits_equal"] = {"ok": len(first) == len(got0["_again"]) and
                                                        all(self._bits(a, b) for a, b in zip(first, got0["_again"]))}
                    fails = [nm for nm, v in verdict.items() if not v["ok"]]
                    worst = max([v["einf"] / v["boundinf"] for v in verdict.values() if "einf" in v], default=float(ZERO))
                    rep["cases"].append({"B": run_c.B, "group": gname, "kv_only": kv, "fails": fails,
                                         "worst_einf_over_bound": worst, "pooled": small})
                    rep["fails"] += [f"B{run_c.B}/{gname}/kv={kv}/{nm}" for nm in fails]
                    rep["worst_einf_over_bound"] = max(rep["worst_einf_over_bound"], worst)
        if self.grads:
            okg, repg = self.check_grads(tun)
            rep["grads"] = repg
            rep["fails"] += [f"grad:{f_}" for f_ in repg.get("fails", [])] or ([] if okg else ["grad: " + str(repg.get("refused"))])
            rep["worst_einf_over_bound"] = max(rep["worst_einf_over_bound"], repg.get("worst_einf_over_bound", float(ZERO)))
        rep["seconds"] = time.perf_counter() - t0
        return not rep["fails"], rep

    # ---- step 2-wgrad: the gradient check (the end-to-end part of the test suite's gradient rule g1, deviation 69)
    def _gcase(self, bi, gi, kv, seed_i, ak):
        """(x32 mps, params32 mps list, dy mps, R gradients (float64 autograd through reference.block_forward exact), float32
        baselines' gradients) of batch bi, group gi, kv_only kv, run seed_i (cached). Baselines: torch CPU (autograd through
        impl torch), blocked CPU (forward k_block 8 + reference.block_backward in Metal's order), torch MPS (not in the offset
        groups nor in defaults.MPS_LN_UNFIT, fix round 6 M6-14), blocked MPS and blocked k_block 1 CPU (TUNE_CHECK_ILL only), as
        rule g1's end-to-end judgment. ak (fix round 5 part D, M5) = _attn_of(the candidate Tuning): the blocked baselines'
        forward lanes and G2 lanes / renorm / dsum (the blocked ones are cached per ak, R and the torch baselines once)."""
        k = ("grad", bi, gi, kv, seed_i, tuple(ak))
        if k not in self._ref:
            t0 = time.perf_counter()
            R, s = self.R, self.shape
            r, groups = self.runs[bi]
            gname, scale = groups[gi]
            seed = DF.TUNE_CHECK_SEED + seed_i + gi * DF.RULE_POOL_RUNS + bi * DF.RULE_POOL_RUNS ** TWO
            x, p = self._inputs(r, gname, scale, seed)
            g = torch.Generator().manual_seed(int(seed) + ONE)
            rows = r.B * r.K if kv else r.N
            dy = torch.randn(rows, s.d, generator=g, dtype=torch.float64).float().double()
            from . import PARAM_NAMES
            names = ["dx"] + ["d" + n for n in PARAM_NAMES]

            def auto(dev, dt, impl, **kw):
                xr = x.to(device=dev, dtype=dt).clone().requires_grad_(True)
                pr = {n: (v.to(device=dev, dtype=dt).clone().requires_grad_(True) if v is not None else None) for n, v in p.items()}
                with torch.enable_grad():
                    fw = R.block_forward(xr, pr, s, r.B, r.C, r.K, kv_only=kv, impl=impl, **kw)
                    fw["y"].backward(dy.to(device=dev, dtype=dt))
                out = {"dx": xr.grad}
                out.update({"d" + n: (pr[n].grad if pr[n] is not None else None) for n in PARAM_NAMES})
                return {n: (v.detach().cpu() if v is not None else None) for n, v in out.items()}

            def blocked(dev, kb):
                x32 = x.to(device=dev, dtype=torch.float32)
                p32 = {n: (v.to(device=dev, dtype=torch.float32) if v is not None else None) for n, v in p.items()}
                with torch.no_grad():
                    fw = R.block_forward(x32, p32, s, r.B, r.C, r.K, kv_only=kv, impl="blocked", k_block=kb,
                                         attn_lanes=ak[ZERO])
                    gr = R.block_backward(fw, x32, p32, s, r.B, r.C, r.K, dy.to(device=dev, dtype=torch.float32), kv_only=kv,
                                          attn_lanes=ak[ONE], attn_renorm=ak[TWO], attn_dsum=ak[TWO + ONE])
                return {n: (gr[n].detach().cpu() if gr.get(n) is not None else None) for n in names}
            kt = ("grad_torch", bi, gi, kv, seed_i)               # M5: R and the torch baselines do not depend on ak
            if kt not in self._ref:
                tb = {"R": auto("cpu", torch.float64, "exact"), "torch_cpu": auto("cpu", torch.float32, "torch")}
                # fix round 6, M6-14 (F12 completed, as _case): torch_mps is no gradient baseline in the offset groups nor in
                # defaults.MPS_LN_UNFIT (D2; the T16 suite excludes it there too)
                if not gname.startswith("offset_") and gname not in DF.MPS_LN_UNFIT:
                    tb["torch_mps"] = auto("mps", torch.float32, "torch")
                self._ref[kt] = tb
            tb = self._ref[kt]
            Rf = tb["R"]
            ill = gname in DF.TUNE_CHECK_ILL
            base = [("torch_cpu", tb["torch_cpu"]), ("blocked_cpu", blocked("cpu", hw.MMA))]
            if "torch_mps" in tb:
                base.append(("torch_mps", tb["torch_mps"]))
            if ill:
                base.append(("blocked_mps", blocked("mps", hw.MMA)))
                base.append(("blocked_seq", blocked("cpu", ONE)))
            xm = x.float().to("mps")
            plist = [p[n].float().to("mps") if p[n] is not None else None for n in PARAM_NAMES]
            from . import norm_params                   # step 2b (S18, design_T.md T2.4): None RMS biases -> 0-element op arguments
            plist = norm_params(plist, s, xm)
            self._ref[k] = (xm, plist, dy.float().to("mps"), Rf, base)
            self.seconds += time.perf_counter() - t0
        return self._ref[k]

    def _metal_grads(self, e, bi, gi, kv, seed_i, ak):
        """Metal's gradients through the production path (block_fwd_train's autograd -> block_bwd)."""
        from . import ops as OP
        from . import PARAM_NAMES
        xm, plist, dym, _, _ = self._gcase(bi, gi, kv, seed_i, ak)
        r = self.runs[bi][ZERO]
        xr = xm.clone().requires_grad_(True)
        pr = [t.clone().requires_grad_(True) if t is not None else None for t in plist]
        with torch.enable_grad():
            y = OP.call(e.key, xr, pr, r.B, r.C, r.K, kv, True)[ZERO]
            leaves = [xr] + [t for t in pr if t is not None]
            gs = torch.autograd.grad(y, leaves, dym)
        out, it = {"dx": gs[ZERO].detach().cpu()}, iter(gs[ONE:])
        for n, t in zip(PARAM_NAMES, pr):
            out["d" + n] = next(it).detach().cpu() if t is not None else None
        return out

    def check_grads(self, tun):
        """-> (ok, report): dx and the 12 parameter gradients of the Metal training op with this Tuning vs R, the §7 rule (factor
        RULE_FACTOR, floors, pooled e_inf over RULE_POOL_RUNS runs for tensors under RULE_SMALL elements) against the baselines
        of _gcase, on the forward check's batches / groups / kv_only cases; plus a second backward bit-identical."""
        from . import plan as PL
        t0 = time.perf_counter()
        rep = {"cases": [], "fails": [], "worst_einf_over_bound": float(ZERO)}
        ak = self._attn_of(tun)                                     # M5: the candidate's attention numerics
        rep["blocked_attn"] = list(ak)
        for bi, (run_c, groups) in enumerate(self.runs):
            e, why = PL.plan_block(self.shape, run_c, tun, tuning_source="tuner")
            if e is None:
                return False, {"refused": why, "B": run_c.B, "fails": [f"refused: {why}"]}
            for gi, (gname, _) in enumerate(groups):
                for kv in self.kvs:
                    got0 = self._metal_grads(e, bi, gi, kv, ZERO, ak)
                    again = self._metal_grads(e, bi, gi, kv, ZERO, ak)
                    _, _, _, Rf0, base0 = self._gcase(bi, gi, kv, ZERO, ak)
                    verdict, small = {}, []
                    for nm in GRAD_NAMES:
                        rr, t = Rf0.get(nm), got0.get(nm)
                        if rr is None or t is None:
                            continue
                        if rr.numel() < DF.RULE_SMALL:
                            small.append(nm)
                            continue
                        verdict[nm] = rule(t, rr, [b[nm] for _, b in base0 if b.get(nm) is not None])
                    if small:
                        runs = [(got0, Rf0, base0)]
                        for si in range(ONE, DF.RULE_POOL_RUNS):
                            _, _, _, Rf_s, base_s = self._gcase(bi, gi, kv, si, ak)
                            runs.append((self._metal_grads(e, bi, gi, kv, si, ak), Rf_s, base_s))
                        for nm in small:
                            nb = min(len(b_) for _, _, b_ in runs)
                            verdict[nm] = rule([g_[nm] for g_, _, _ in runs], [R_[nm] for _, R_, _ in runs],
                                               [[b_[j][ONE][nm] for _, _, b_ in runs] for j in range(nb)], pooled=True)
                    verdict["second_backward_bits_equal"] = {"ok": all(
                        self._bits(got0[nm], again[nm]) for nm in GRAD_NAMES if got0.get(nm) is not None)}
                    fails = [nm for nm, v in verdict.items() if not v["ok"]]
                    worst = max([v["einf"] / v["boundinf"] for v in verdict.values() if "einf" in v], default=float(ZERO))
                    rep["cases"].append({"B": run_c.B, "group": gname, "kv_only": kv, "fails": fails,
                                         "worst_einf_over_bound": worst, "pooled": small})
                    rep["fails"] += [f"B{run_c.B}/{gname}/kv={kv}/{nm}" for nm in fails]
                    rep["worst_einf_over_bound"] = max(rep["worst_einf_over_bound"], worst)
        rep["seconds"] = time.perf_counter() - t0
        return not rep["fails"], rep

    def check_tail_long(self, tun, run):
        """Verify N5 (step 2 fix) + fix round 2 (R5): the weight-gradient tail at B_l = tail_check_B(shape, run) (the top of
        run's B bucket when it fits the memory cap, else the largest B that does), where the wgrad kernel's segments are long (rows per segment grow with B once the segment cap is hit; the B <= TUNE_CHECK_B checks
        never see them). Stage-local (rule g1's local recipe): Metal's dW2, dW1, dWproj, dWqkv and the bias sums db2, db1, db_proj,
        db_qkv from one forward + backward at B_l vs the float64 products / column sums of Metal's OWN float32 inputs (dy, du,
        dx_mid, dqkv, hid, x~2, o, x~1); baselines torch CPU float32 and torch MPS float32 of the same products; the §7 rule
        (RULE_FACTOR, floors; tensors under RULE_SMALL elements pooled over RULE_POOL_RUNS runs); kv_only False (and True when
        K > 0). save.* = recompute (never set by the tuner) is not covered (skipped, recorded). -> (ok, report)."""
        from . import ops as OP
        from . import plan as PL
        from . import PARAM_NAMES
        t0 = time.perf_counter()
        Bl, binfo = tail_check_B(self.shape, run)
        rl = CF.RunShape(B=Bl, C=run.C, K=run.K, n_max=run.n_max)
        rep = {"B": Bl, "B_choice": binfo, "fails": [], "worst_einf_over_bound": float(ZERO), "cases": []}
        if tun.save.hid != "save" or tun.save.ln_out != "save":
            rep.update(ok=True, skipped="save.* = recompute: the tail's B operands are computed on load (not covered)")
            return True, rep
        e, why = PL.plan_block(self.shape, rl, tun, tuning_source="tuner")
        if e is None:
            rep.update(ok=False, fails=[f"refused: {why}"])
            return False, rep
        segmax = CF.wgrad_segmax(self.shape, tun)
        rep["rows_per_segment"] = {"candidate_rows": list(OP.wgrad_segments(rl.B * rl.K, tun.wgrad.rows, segmax)),
                                   "all_rows": list(OP.wgrad_segments(rl.N, tun.wgrad.rows, segmax))}
        rep["max_rows_per_segment"] = tail_rows(self.shape, rl, tun)
        s = self.shape
        prods = (("dw2", "dy", "hid"), ("dw1", "du", "xt2"), ("dw_proj", "dxmid", "o"), ("dw_qkv", "dqkv", "xt1"))
        sums = (("db2", "dy", "b2"), ("db1", "du", "b1"), ("db_proj", "dxmid", "b_proj"), ("db_qkv", "dqkv", "b_qkv"))
        for kv in ((False, True) if rl.K else (False,)):
            runs = []
            for si in range(DF.RULE_POOL_RUNS):
                x, p = self._inputs(rl, "gauss_w1", float(ONE), DF.TUNE_CHECK_LONG_SEED + si)
                g = torch.Generator().manual_seed(DF.TUNE_CHECK_LONG_SEED + DF.RULE_POOL_RUNS + si)
                rows = rl.B * rl.K if kv else rl.N
                dy = torch.randn(rows, s.d, generator=g, dtype=torch.float64).float().to("mps")
                xm = x.float().to("mps")
                plist = [p[n].float().to("mps") if p[n] is not None else None for n in PARAM_NAMES]
                from . import norm_params               # step 2b (S18, design_T.md T2.4): None RMS biases -> 0-element op arguments
                plist = norm_params(plist, s, xm)
                with torch.no_grad():
                    fo = OP.call(e.key, xm, plist, rl.B, rl.C, rl.K, kv, True)
                    sv = {n: t.contiguous() for n, t in zip(OP.SAVED, fo[ONE:])}
                    w = dict(zip(OP.WEIGHTS, plist))
                    r = OP.run_backward(e, dy.contiguous(), xm.contiguous(), sv, w, rl.B, rl.C, rl.K, kv)
                ins = {"dy": dy, "du": r["_inter"]["du"], "dxmid": r["_inter"]["dxmid"], "dqkv": r["_inter"]["dqkv"],
                       "hid": sv["hid"], "xt2": sv["xt2"], "o": sv["o"], "xt1": sv["xt1"]}
                one = {}
                for nm, a, b in prods:
                    A, Bm = ins[a], ins[b]
                    one[nm] = (r[nm].detach().cpu(), (A.cpu().double().t() @ Bm.cpu().double()),
                               [torch.mm(A.cpu().t(), Bm.cpu()), torch.mm(A.t(), Bm).cpu()])
                for nm, a, pn in sums:
                    if p[pn] is None:
                        continue
                    A = ins[a]
                    one[nm] = (r[nm].detach().cpu(), A.cpu().double().sum(ZERO), [A.cpu().sum(ZERO), A.sum(ZERO).cpu()])
                runs.append(one)
                torch.mps.synchronize()
            verdict = {}
            for nm in runs[ZERO]:
                n = runs[ZERO][nm][ONE].numel()
                if n >= DF.RULE_SMALL:
                    T_, R_, bl = runs[ZERO][nm]
                    verdict[nm] = rule(T_, R_, bl)
                else:
                    verdict[nm] = rule([o[nm][ZERO] for o in runs], [o[nm][ONE] for o in runs],
                                       [[o[nm][TWO][j] for o in runs] for j in range(TWO)], pooled=True)
            fails = [nm for nm, v in verdict.items() if not v["ok"]]
            worst = max([v["einf"] / v["boundinf"] for v in verdict.values() if "einf" in v], default=float(ZERO))
            rep["cases"].append({"kv_only": kv, "fails": fails, "worst_einf_over_bound": worst})
            rep["fails"] += [f"tail_long/B{Bl}/kv={kv}/{nm}" for nm in fails]
            rep["worst_einf_over_bound"] = max(rep["worst_einf_over_bound"], worst)
        rep["seconds"] = time.perf_counter() - t0
        rep["ok"] = not rep["fails"]
        return rep["ok"], rep


# ================================================================ timing
class GpuMeasure:
    """Interleaved timing of the block's stages on fixed inputs (x, weights, and the default plan's qkv / o as F2 / F3 inputs).
    compare(e_c, e_b, stages, reps) -> (median time of e_c, median time of e_b); each sample = n calls between two synchronize()
    (n chosen once per stage set so that a sample takes about TUNE_SAMPLE_S), the arm order alternating every sample."""

    def __init__(self, shape, run, train=True, seed=ZERO):
        from . import ops as OP
        from . import plan as PL
        from . import PARAM_NAMES
        self.OP, self.run, self.train = OP, run, bool(train)
        g = torch.Generator().manual_seed(int(seed))
        s = shape
        dev = "mps"
        x = torch.randn(run.N, s.d, generator=g)
        p = {"ln1_w": ONE + torch.randn(s.d, generator=g) / math.sqrt(s.d), "ln1_b": torch.randn(s.d, generator=g) / math.sqrt(s.d),
             "ln2_w": ONE + torch.randn(s.d, generator=g) / math.sqrt(s.d), "ln2_b": torch.randn(s.d, generator=g) / math.sqrt(s.d),
             "w_qkv": torch.randn(s.n_qkv, s.d, generator=g) / math.sqrt(s.d),
             "b_qkv": torch.randn(s.n_qkv, generator=g) if s.attn_bias else None,
             "w_proj": torch.randn(s.d, s.E, generator=g) / math.sqrt(s.E),
             "b_proj": torch.randn(s.d, generator=g) if s.attn_bias else None,
             "w1": torch.randn(s.F1, s.d, generator=g) / math.sqrt(s.d), "b1": torch.randn(s.F1, generator=g) if s.ffn_bias else None,
             "w2": torch.randn(s.d, s.h, generator=g) / math.sqrt(s.h), "b2": torch.randn(s.d, generator=g) if s.ffn_bias else None}
        self.x = x.to(dev)
        self.ps = [p[n].to(dev) if p[n] is not None else None for n in PARAM_NAMES]
        self.w = dict(zip(OP.WEIGHTS, self.ps))
        e0, why = PL.plan_block(shape, run, None)
        if e0 is None:
            raise RuntimeError(f"nnx_tfm metal tune: the default Tuning does not plan: {why}")
        self.e0 = e0
        B, C, K = run.B, run.C, run.K
        with torch.no_grad():
            d0 = OP._Disp(e0)
            _, _, _, self.qkv0 = OP.run_f1(e0, self.x, *self.ps[:TWO * TWO], B, C, K, False, True, d0)
            self.o0, _ = OP.run_f2(e0, self.qkv0, B, C, K, False, True, d0)
        torch.mps.synchronize()
        self.inner = {}
        self.bw = None
        self._tail_ctx = {}
        self.seed = int(seed)

    def _bwd_setup(self):
        """Fixed backward inputs (step 2-wgrad), from the default plan: its training forward's saved tensors (save.* is frozen in
        the tuner, so every candidate takes the same saved tensors), dy, G1's do / dx_mid, G2's dqkv."""
        if self.bw is not None:
            return self.bw
        OP, r, e0, w = self.OP, self.run, self.e0, self.w
        B, C, K = r.B, r.C, r.K
        g = torch.Generator().manual_seed(self.seed + ONE)
        with torch.no_grad():
            _, sv = OP.run_block(e0, True, self.x, *self.ps, B, C, K, False)
            dy = torch.randn(r.N, e0.shape.d, generator=g).to(self.x.device)
            d0 = OP._Disp(e0)
            g1 = OP.run_g1(e0, dy, sv["u"], sv["xmid"], sv["mu2"], sv["rs2"], w["ln2_w"], w["ln2_b"], w["w2"], w["w1"], w["w_proj"],
                           B, C, K, d0)
            dq = OP.attn_backward(e0, sv["qkv"], sv["lse"], sv["o"], g1["do"], B, C, K, False, d0)
        torch.mps.synchronize()
        self.bw = {"sv": sv, "dy": dy, "do": g1["do"], "dxm": g1["dxm"], "dq": dq}
        return self.bw

    def _tail(self, e, disp):
        """The bw stage of plan e: its own G1 / G3 outputs (1-D partial-sum segments in e's layout, computed once per plan, the
        last few plans kept) -> colsum (two dispatches unless in the wgrad kernel) + the weight gradients (wgrad kernel or mm)."""
        OP, r, w = self.OP, self.run, self.w
        B, C, K = r.B, r.C, r.K
        bw = self._bwd_setup()
        sv, dy = bw["sv"], bw["dy"]
        ctx = self._tail_ctx.get(e.key)
        if ctx is None:
            with torch.no_grad():
                g1 = OP.run_g1(e, dy, sv["u"], sv["xmid"], sv["mu2"], sv["rs2"], w["ln2_w"], w["ln2_b"], w["w2"], w["w1"],
                               w["w_proj"], B, C, K, disp)
                g3 = OP.run_g3(e, bw["dq"], self.x, sv["mu1"], sv["rs1"], w["ln1_w"], w["ln1_b"], w["w_qkv"], g1["dxm"], B, C, K,
                               False, disp)
            while len(self._tail_ctx) >= TWO + TWO:
                self._tail_ctx.pop(next(iter(self._tail_ctx)))
            ctx = self._tail_ctx[e.key] = (g1, g3)
        g1, g3 = ctx
        tun = e.tuning
        segs = g1["segs"] + g3["segs"]
        if not CF.colsum_in_wgrad(tun):
            for i in range(ZERO, len(segs), TWO):
                OP.colsum(e, [(p_, r_, wd) for p_, r_, wd, _ in segs[i:i + TWO]], disp)
        hid = sv["hid"] if tun.save.hid == "save" else g1["hid"]
        xt2 = sv["xt2"] if tun.save.ln_out == "save" else g1["xt2"]
        xt1 = sv["xt1"] if tun.save.ln_out == "save" else g3["xt1"]
        if tun.wgrad.mode == "kernel":
            OP.run_wgrad(e, dy, g1["du"], g1["dxm"], bw["dq"], sv["o"], self.x, sv, w, hid, xt2, xt1, segs, disp)
        else:
            OP.weight_grads_mm(dy, hid, g1["du"], xt2, g1["dxm"], sv["o"], bw["dq"], xt1)

    def runner(self, e, stages):
        OP, r, tr = self.OP, self.run, self.train
        disp = OP._Disp(e)
        ps, x, w = self.ps, self.x, self.w
        B, C, K = r.B, r.C, r.K
        nf1 = TWO * TWO
        bw = self._bwd_setup() if any(st in STAGES_BWD for st in stages) else None
        if "bw" in stages:
            self._tail(e, disp)            # the plan's G1 / G3 outputs, outside the timed calls

        def f():
            if "f1" in stages:
                OP.run_f1(e, x, *ps[:nf1], B, C, K, False, tr, disp)
            if "f2" in stages:
                OP.run_f2(e, self.qkv0, B, C, K, False, tr, disp)
            if "f3" in stages:
                OP.run_f3(e, x, self.o0, *ps[nf1:], B, C, K, False, tr, disp)
            if bw is not None:
                sv = bw["sv"]
                if "b1" in stages:
                    OP.run_g1(e, bw["dy"], sv["u"], sv["xmid"], sv["mu2"], sv["rs2"], w["ln2_w"], w["ln2_b"], w["w2"], w["w1"],
                              w["w_proj"], B, C, K, disp)
                if "b2" in stages:
                    OP.attn_backward(e, sv["qkv"], sv["lse"], sv["o"], bw["do"], B, C, K, False, disp)
                if "b3" in stages:
                    OP.run_g3(e, bw["dq"], x, sv["mu1"], sv["rs1"], w["ln1_w"], w["ln1_b"], w["w_qkv"], bw["dxm"], B, C, K, False,
                              disp)
                if "bw" in stages:
                    self._tail(e, disp)
        return f

    def _calls_per_sample(self, f, stages):
        k = tuple(stages)
        if k not in self.inner:
            torch.mps.synchronize()
            t0 = time.perf_counter()
            f()
            torch.mps.synchronize()
            t1 = time.perf_counter() - t0
            self.inner[k] = max(ONE, min(DF.TUNE_INNER_MAX, int(math.ceil(DF.TUNE_SAMPLE_S / max(t1, DF.TUNE_SAMPLE_S /
                                                                                                  DF.TUNE_INNER_MAX)))))
        return self.inner[k]

    def compare(self, e_c, e_b, stages, reps, abort=None):
        """-> (t_c, t_b): t_b = the median of e_b's samples, t_c = t_b x the median of the per-pair ratios (sample i of e_c over
        the adjacent sample i of e_b), so t_c / t_b is robust to slow drifts of the clock or the load. abort: stop after
        TUNE_ABORT_AFTER pairs when the median pair ratio already exceeds it (a clear loser; screening only)."""
        fc, fb = self.runner(e_c, stages), self.runner(e_b, stages)
        with torch.no_grad():
            torch.mps.synchronize()
            t0, k = time.perf_counter(), ZERO
            while k < DF.TUNE_WARMUP or time.perf_counter() - t0 < DF.TUNE_WARMUP_S:
                fc()
                fb()
                torch.mps.synchronize()
                k += ONE
            n = self._calls_per_sample(fb, stages)
            ts = ([], [])
            for i in range(reps):
                order = ((ZERO, fc), (ONE, fb)) if i % TWO == ZERO else ((ONE, fb), (ZERO, fc))
                for j, f in order:
                    torch.mps.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(n):
                        f()
                    torch.mps.synchronize()
                    ts[j].append((time.perf_counter() - t0) / n)
                if abort is not None and i + ONE >= DF.TUNE_ABORT_AFTER and \
                        statistics.median([a / b for a, b in zip(*ts)]) > abort:
                    break
        tb = statistics.median(ts[ONE])
        return tb * statistics.median([a / b for a, b in zip(*ts)]), tb


# ================================================================ the search space
def _g(name):
    return DF.TUNE_GRID[name]


def _row_axes(pre):
    return [(f"{pre}.rows", _g("rows")), (f"{pre}.sg", _g("sg")), (f"{pre}.cols", _g("cols"))]


def _reg_axes(pre):
    return [(f"{pre}.rows_sg", _g("reg.rows_sg")), (f"{pre}.cols", _g(f"{pre}.cols@reg"))]


_TILED_SEC = [("mm_rows.kc", "kc"), ("mm_rows.stage_w", "stage_w"), ("row_stats.rows", "row_stats.rows"),
              ("row_stats.sg", "row_stats.sg")]


def _sec(pairs):
    return [(f, _g(gname)) for f, gname in pairs]


@dataclasses.dataclass(frozen=True)
class Var:
    """One form / path of a stage: base = flat fields that select the form, paths = {kernel: path} it needs, main = joint
    phase-A axes [(axis, values)], sec = one-at-a-time phase-B axes, tile = the tile axes of the spill rule (flat field names).
    A "<pre>.rows_sg" axis value is a (rows, sg) pair."""
    name: str
    base: dict
    paths: dict
    main: list
    sec: list
    tile: tuple


VARIANTS = {
    "f1": [
        Var("f1_tg", {"ln_mm.reg_form": False}, {"ln_mm": "fast"}, _row_axes("ln_mm"),
            _sec([("ln_mm.kc", "kc"), ("ln_mm.stage_w", "stage_w"), ("ln_mm.col_split", "col_split")]),
            ("ln_mm.rows", "ln_mm.cols")),
        Var("f1_reg", {"ln_mm.reg_form": True}, {"ln_mm": "fast"}, _reg_axes("ln_mm"),
            _sec([("ln_mm.col_split", "col_split"), ("frag_store", "frag_store")]), ("ln_mm.rows", "ln_mm.cols")),
        Var("f1_tiled", {}, {"ln_mm": "tiled"}, _row_axes("mm_rows"), _sec(_TILED_SEC), ("mm_rows.rows", "mm_rows.cols")),
    ],
    "f2": [
        Var("f2_fast", {}, {"attn_fwd": "fast"}, [("attn.samples", _g("attn.samples")), ("attn.heads", _g("attn.heads"))],
            _sec([("attn.regs", "attn.regs"), ("attn.lanes", "attn.lanes"), ("attn.acc", "attn.acc")]),
            ("attn.samples", "attn.heads")),
        Var("f2_stream", {}, {"attn_fwd": "tiled"},
            [("attn_stream.kblock", _g("attn_stream.kblock")), ("attn_stream.qblock", _g("attn_stream.qblock")),
             ("attn_stream.heads", _g("attn_stream.heads"))],
            _sec([("attn.regs", "attn.regs"), ("attn.lanes", "attn.lanes"), ("attn.acc", "attn.acc")]),
            ("attn_stream.kblock", "attn_stream.qblock", "attn_stream.heads")),
    ],
    "f3": [
        Var("f3_reg_fused", {"ffn.reg_form": True, "ffn.fuse_ff2": True}, {"ffn": "fast"}, _reg_axes("ffn"),
            _sec([("frag_store", "frag_store")]), ("ffn.rows", "ffn.cols")),
        Var("f3_reg_split", {"ffn.reg_form": True, "ffn.fuse_ff2": False}, {"ffn": "fast"}, _reg_axes("ffn"),
            _sec([("frag_store", "frag_store")]), ("ffn.rows", "ffn.cols")),
        Var("f3_tg_fused", {"ffn.reg_form": False, "ffn.fuse_ff2": True}, {"ffn": "fast"}, _row_axes("ffn"),
            _sec([("ffn.kc", "kc"), ("ffn.stage_w", "stage_w")]), ("ffn.rows", "ffn.cols")),
        Var("f3_tg_split", {"ffn.reg_form": False, "ffn.fuse_ff2": False}, {"ffn": "fast"}, _row_axes("ffn"),
            _sec([("ffn.kc", "kc"), ("ffn.stage_w", "stage_w")]), ("ffn.rows", "ffn.cols")),
        Var("f3_tiled", {}, {"ffn": "tiled"}, _row_axes("mm_rows"), _sec(_TILED_SEC), ("mm_rows.rows", "mm_rows.cols")),
    ],
    "f4": [
        Var("f4_reg", {"ff2.reg_form": True}, {"ff2": "fast"}, _reg_axes("ff2"), _sec([("frag_store", "frag_store")]),
            ("ff2.rows", "ff2.cols")),
        Var("f4_tg", {"ff2.reg_form": False}, {"ff2": "fast"}, _row_axes("ff2"),
            _sec([("ff2.kc", "kc"), ("ff2.stage_w", "stage_w")]), ("ff2.rows", "ff2.cols")),
        Var("f4_tiled", {}, {"ff2": "tiled"}, _row_axes("mm_rows"), _sec([("mm_rows.kc", "kc"), ("mm_rows.stage_w", "stage_w")]),
            ("mm_rows.rows", "mm_rows.cols")),
    ],
}
# ---- step 2-wgrad: the backward coordinates (BWD_CANDIDATES are the values; bwd_attn.renorm / dsum are frozen numerics, one
# value each, so they are not axes). wgrad.acc and the backward reg_tiles only gate the fit: _auto_reg_tiles gives a layout the
# smallest listed budget that holds it. wgrad.ln_on_load / hid_on_load act only with save.* = recompute (frozen to the default
# in the tuner): their candidates generate the same kernels and are skipped as such.
def _bc(name):
    return DF.BWD_CANDIDATES[name]


def _bsec(names):
    return [(n, _g(n) if n in DF.TUNE_GRID else _bc(n)) for n in names]


# (sg, ksplit) pairs of the wgrad kernel: every BWD_CANDIDATES sg with every ksplit that divides it
WGRAD_SG_KS = tuple((sg, ks) for sg in _bc("wgrad.sg") for ks in _bc("wgrad.ksplit") if sg % ks == ZERO)
_WG_SEC = _bsec(("wgrad.segs", "wgrad.rows", "wgrad.red_threads", "wgrad.bias", "colsum.mode", "colsum.chunk", "colsum.threads",
                 "wgrad.ln_on_load", "wgrad.hid_on_load", "wgrad.part_mb", "frag_store"))
_G2_FAST_SEC = _bsec(("bwd_attn.lanes", "bwd_attn.regs", "bwd_attn.stage", "bwd_attn.sum_block"))
_G2_STREAM_SEC = _bsec(("bwd_attn.stream_qstage", "bwd_attn.stream_heads", "bwd_attn.stream_stage", "bwd_attn.stream_acc",
                        "bwd_attn.lanes", "bwd_attn.regs", "bwd_attn.sum_block"))
_BMM_MAIN = [("bwd_mm.rows_sg", _bc("bwd_mm.rows_sg")), ("bwd_mm.cols", _bc("bwd_mm.cols"))]
_LNB_SEC = _bsec(("ln_bwd.rows", "ln_bwd.sg"))
VARIANTS.update({
    "g1": [
        Var("g1_reg", {}, {"bwd_ffn": "fast"}, [("bwd_ffn.rows_sg", _bc("bwd_ffn.rows_sg")), ("bwd_ffn.cols", _bc("bwd_ffn.cols"))],
            _bsec(("bwd_ffn.stage_w", "bwd_ffn.kc", "bwd_ffn.psum_tg", "frag_store")), ("bwd_ffn.rows", "bwd_ffn.cols")),
        Var("g1_tiled", {}, {"bwd_ffn": "tiled"}, _BMM_MAIN, _LNB_SEC, ("bwd_mm.rows", "bwd_mm.cols")),
    ],
    "g2": [
        Var("g2_fast", {}, {"bwd_attn": "fast"}, [("bwd_attn.samples", _bc("bwd_attn.samples")),
                                                    ("bwd_attn.heads", _bc("bwd_attn.heads"))], _G2_FAST_SEC,
            ("bwd_attn.samples", "bwd_attn.heads")),
        Var("g2_stream", {}, {"bwd_attn": "tiled"}, [("bwd_attn.stream_qblock", _bc("bwd_attn.stream_qblock")),
                                                       ("bwd_attn.stream_kblock", _bc("bwd_attn.stream_kblock")),
                                                       ("bwd_attn.stream_kgroup", _bc("bwd_attn.stream_kgroup"))],
            _G2_STREAM_SEC, ("bwd_attn.stream_qblock", "bwd_attn.stream_kblock", "bwd_attn.stream_kgroup")),
    ],
    "g3": [
        Var("g3_reg", {}, {"bwd_qkv": "fast"}, [("bwd_qkv.rows_sg", _bc("bwd_qkv.rows_sg")), ("bwd_qkv.cols", _bc("bwd_qkv.cols"))],
            _bsec(("bwd_qkv.stage_w", "bwd_qkv.kc", "bwd_qkv.psum_tg", "frag_store")), ("bwd_qkv.rows", "bwd_qkv.cols")),
        Var("g3_tiled", {}, {"bwd_qkv": "tiled"}, _BMM_MAIN, _LNB_SEC, ("bwd_mm.rows", "bwd_mm.cols")),
    ],
    "wg": [
        Var("wg_kernel", {"wgrad.mode": "kernel"}, {}, [("wgrad.tile_o", _bc("wgrad.tile_o")), ("wgrad.tile_i", _bc("wgrad.tile_i")),
                                                        ("wgrad.sg_ks", WGRAD_SG_KS)], _WG_SEC, ("wgrad.tile_o", "wgrad.tile_i")),
        Var("wg_mm", {"wgrad.mode": "mm"}, {}, [("colsum.chunk", _bc("colsum.chunk")), ("colsum.threads", _bc("colsum.threads"))],
            [], ()),
    ],
})
MEASURED = {"f1": ("f1",), "f2": ("f2",), "f3": ("f3",), "f4": ("f3",), "g1": ("b1", "bw"), "g2": ("b2",), "g3": ("b3", "bw"),
            "wg": ("bw",)}
PATH_KERNEL = {"f1": "ln_mm", "f2": "attn_fwd", "f3": "ffn", "f4": "ff2", "g1": "bwd_ffn", "g2": "bwd_attn", "g3": "bwd_qkv"}
REG_KERNELS = ("ln_mm", "ffn", "ff2")
BWD_REG_KERNELS = ("bwd_ffn", "bwd_qkv", "bwd_mm")


def _point_fields(point):
    """Expand a point (axis -> value) into flat Tuning fields ("<pre>.rows_sg" -> rows and sg)."""
    out = {}
    for a, v in point.items():
        if a.endswith(".rows_sg"):
            pre = a[:-len(".rows_sg")]
            out[f"{pre}.rows"], out[f"{pre}.sg"] = v[ZERO], v[ONE]
        elif a.endswith(".sg_ks"):             # step 2-wgrad: (sg, ksplit) of the wgrad kernel
            pre = a[:-len(".sg_ks")]
            out[f"{pre}.sg"], out[f"{pre}.ksplit"] = v[ZERO], v[ONE]
        else:
            out[a] = v
    return out


def _spill_point(point):
    return _point_fields(point)


def reg_need(kernel, shape, t):
    """8x8 fragments per lane that a register layout needs (config.reg_need, the single copy), or None when rows is not a
    multiple of 8 sg."""
    return CF.reg_need(kernel, shape, t)


def _auto_reg_tiles(tun, shape, pres):
    """reg_tiles gates the fit only (no code change): give each register-form kernel in pres whose layout needs more fragments
    than its reg_tiles the smallest listed budget (TUNE_GRID "<kernel>.reg_tiles") that holds it. -> (Tuning, None) or
    (None, why) when the layout needs more than the largest listed budget."""
    kw = {}
    for pre in REG_KERNELS:
        t = getattr(tun, pre)
        if pre not in pres or not t.reg_form:
            continue
        need = reg_need(pre, shape, t)
        if need is None or need <= t.reg_tiles:
            continue
        fits = [v for v in _g(f"{pre}.reg_tiles") if v >= need]
        if not fits:
            return None, f"{pre} (reg): needs {need} fragments > the largest listed reg_tiles {max(_g(pre + '.reg_tiles'))}"
        kw[f"{pre}.reg_tiles"] = min(fits)
    # step 2-wgrad: the backward register forms' reg_tiles and the wgrad kernel's accumulator budget, the same way
    for pre in BWD_REG_KERNELS:
        if pre not in pres:
            continue
        t = getattr(tun, pre)
        need = CF.bwd_reg_need(pre, shape, t)
        if need is None or need <= t.reg_tiles:
            continue
        fits = [v for v in _bc(f"{pre}.reg_tiles") if v >= need]
        if not fits:
            return None, f"{pre}: needs {need} fragments > the largest listed reg_tiles {max(_bc(pre + '.reg_tiles'))}"
        kw[f"{pre}.reg_tiles"] = min(fits)
    if "wgrad" in pres:
        lay = CF.wgrad_layout(tun.wgrad)
        if lay is not None and lay[-TWO] * lay[-ONE] > tun.wgrad.acc:
            need = lay[-TWO] * lay[-ONE]
            fits = [v for v in _bc("wgrad.acc") if v >= need]
            if not fits:
                return None, f"wgrad: {need} accumulator tiles > the largest listed wgrad.acc {max(_bc('wgrad.acc'))}"
            kw["wgrad.acc"] = min(fits)
    return (tun.override(kw) if kw else tun), None


def _with_paths(tun, want):
    pbk = dict(tun.path_by_kernel)
    for k, p in want.items():
        if p == "tiled":
            pbk[k] = "tiled"
        else:
            pbk.pop(k, None)
    return pbk


def _variant_of(coord, tun, paths):
    """The variant the Tuning / paths are in (None if none matches)."""
    for v in VARIANTS[coord]:
        if all(paths.get(k) == p for k, p in v.paths.items()) and all(tun.get(f) == val for f, val in v.base.items()):
            return v
    return None


def _coord_active(coord, tun, paths):
    if coord == "f4":
        return paths["ffn"] == "fast" and not tun.ffn.fuse_ff2
    return True


# step 2-wgrad: Tuning fields the bw stage's dispatch code reads at run time (not in the generated source): part of the bw stage
# signature, so a candidate that changes only them is still timed
BW_RUNTIME_FIELDS = ("wgrad.mode", "wgrad.rows", "wgrad.segs", "wgrad.part_mb", "colsum.mode")


def _dist(fields, tun):
    d = float(ZERO)
    for f, v in fields.items():
        cur = tun.get(f)
        if cur == v:
            continue
        d += ONE
        if isinstance(v, int) and not isinstance(v, bool) and isinstance(cur, int) and v > ZERO and cur > ZERO:
            d += abs(math.log2(v / cur))
    return d


def _stage_kernels(e, stage, train):
    var = "tr" if train else "inf"
    p = e.paths
    if stage == "f1":
        return [f"nnx_ln_mm_{var}"] if p["ln_mm"] == "fast" else ["nnx_row_stats", f"nnx_mm_rows_qkv_{var}"]
    if stage == "f2":
        return [f"nnx_attn_fwd_{var}"] if p["attn_fwd"] == "fast" else [f"nnx_attn_stream_fwd_{var}"]
    if stage == "b1":
        return ["nnx_bwd_ffn"] if p["bwd_ffn"] == "fast" else ["nnx_bwd_mm_dhid", "nnx_bwd_mm_dxt2", "nnx_ln_bwd_2", "nnx_bwd_mm_do"]
    if stage == "b2":
        from . import attn_bwd as AB
        return [AB.K_FAST] if p["bwd_attn"] == "fast" else [AB.K_STREAM_A, AB.K_STREAM_B]
    if stage == "b3":
        return ["nnx_bwd_qkv"] if p["bwd_qkv"] == "fast" else ["nnx_bwd_mm_dxt1", "nnx_ln_bwd_1"]
    if stage == "bw":       # the tail; its 1-D partial-sum inputs come from G1 / G3 (their kernels are part of its signature)
        ks = [n for n in ("nnx_colsum1", "nnx_colsum2", "nnx_wgrad", "nnx_wgrad_red") if n in e.generated.kernels]
        return ks + _stage_kernels(e, "b1", train) + _stage_kernels(e, "b3", train)
    if p["ffn"] == "fast":
        if e.tuning.ffn.fuse_ff2:
            return [f"nnx_ffn_{var}"]
        return [f"nnx_ffn_{var}", "nnx_ff2_res" if p["ff2"] == "fast" else "nnx_mm_rows_ff2"]
    return ["nnx_mm_rows_proj", "nnx_row_stats", f"nnx_mm_rows_ff1_{var}", "nnx_mm_rows_ff2"]


def stage_signature(e, stage, train=True):
    ks = e.generated.kernels
    parts = []
    if stage == "bw":
        parts.append([[f, str(e.tuning.get(f))] for f in BW_RUNTIME_FIELDS])
    for n in _stage_kernels(e, stage, train):
        k = ks[n]
        parts.append([n, k.template, k.prefix, sorted((a, str(b)) for a, b in k.flags.items()),
                      sorted((a, str(b)) for a, b in k.consts.items()), k.threads, [list(map(str, a)) for a in k.tg_arrays]])
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _fields_of_variant(v, point):
    return {**v.base, **_point_fields(point)}


# ================================================================ the tuner
class _Budget:
    def __init__(self, budget_s):
        self.t0 = time.perf_counter()
        self.end = self.t0 + budget_s
        self.est = {}

    def left(self):
        return self.end - time.perf_counter()

    def fits(self, kind, stop=None):
        """Is there time for one more step of this kind before min(stop, the end)? (its estimate = the longest such step so
        far)"""
        end = self.end if stop is None else min(stop, self.end)
        return time.perf_counter() + self.est.get(kind, float(ZERO)) <= end

    def took(self, kind, s):
        self.est[kind] = max(self.est.get(kind, float(ZERO)), s)


class _Tuner:
    def __init__(self, shape, run, budget_s, train, measure, check, extra):
        from . import plan as PL
        self.PL, self.shape, self.run, self.train = PL, shape, run, bool(train)
        self.bud = _Budget(budget_s)
        self.default = CF.Tuning.default_for(shape, run)
        e_def, why = PL.plan_block(shape, run, self.default, tuning_source="default")
        if e_def is None:
            raise RuntimeError(f"nnx_tfm metal tune: the default Tuning does not plan for this shape: {why}")
        self.best, self.e, self.e_default = self.default, e_def, e_def
        self.stages = STAGES + (STAGES_BWD if self.train else ())
        self.coords = COORDS + (COORDS_BWD if self.train else ())
        self.meas = measure if measure is not None else GpuMeasure(shape, run, train)
        self.chk = check if check is not None else RefCheck(shape, run, grads=self.train)
        self.extra = extra or {}
        self.checked_default = None
        self.checked_ok = set()          # sha256 of every Tuning that passed self.check (verify N1: only these may be stored)
        self.rec = {"budget_s": budget_s, "train": self.train, "check_B": [min(run.B, DF.TUNE_CHECK_B),
                                                                          min(run.B, DF.TUNE_CHECK_B_SMALL)], "candidates": [],
                    "accepted": [], "rejected": [], "rounds": DF.TUNE_ROUNDS, "default_tuning_sha256": self.default.sha256(),
                    "default_paths": dict(e_def.paths), "setup_s": time.perf_counter() - self.bud.t0, "steps": {}}

    # ---- helpers
    def sigs(self, e):
        return tuple(stage_signature(e, s, self.train) for s in self.stages)

    def changed_stages(self, e, e_ref):
        return tuple(s for s in self.stages if stage_signature(e, s, self.train) != stage_signature(e_ref, s, self.train))

    def candidate(self, v, point, best):
        """(Tuning or None, why, fields) of variant v at point, on top of best."""
        fields = _fields_of_variant(v, point)
        fields["path_by_kernel"] = _with_paths(best, v.paths)
        try:
            tun = best.override(fields)
        except (TypeError, ValueError) as ex:
            return None, f"invalid: {ex}", fields
        pres = {f.split(".")[ZERO] for f in fields if "." in f}
        tun, why = _auto_reg_tiles(tun, self.shape, pres)
        if tun is None:
            return None, why, fields
        ok, why, info = CF.validate(self.shape, self.run, tun)          # cheap prefilter (CPU, no generation): §3.3, limits
        if not ok:
            return None, why, fields
        bad = [k for k, p in v.paths.items() if info["path"].get(k) != p]
        if bad:
            k = bad[ZERO]
            return None, f"path: {k} would be {info['path'].get(k)} ({info['path_notes'].get(k, '')})", fields
        return tun, None, fields

    def check(self, tun):
        if self.checked_default is None:
            okd, repd = self.chk.check(self.default)
            self.checked_default = okd
            self.rec["check_default"] = {"ok": okd, "fails": repd.get("fails"),
                                         "worst_einf_over_bound": repd.get("worst_einf_over_bound"),
                                         "seconds": repd.get("seconds")}
            if okd:
                self.checked_ok.add(self.default.sha256())
            if tun is self.default:
                return okd, repd
        ok, rep = self.chk.check(tun)
        if ok:
            self.checked_ok.add(tun.sha256())
        return ok, rep

    def ensure_checked(self):
        """Verify N1 (step 2 fix): leave-one-out and _minimize can produce a Tuning (best minus one accepted change, or with
        no-effect fields put back) that the check never saw as a whole. The Tuning about to be stored must itself have passed
        self.check: if it has not, it is checked now (budget or not); if it fails, the default is returned instead (record
        final_check). Then (verify N5) a training tune with the wgrad kernel at B > TUNE_CHECK_B also checks the weight-gradient
        tail at the tuned batch (its long segments, RefCheck.check_tail_long); a failure there also returns the default."""
        info = {"sha256": self.best.sha256()}
        if self.best.sha256() in self.checked_ok:
            info["checked"] = "passed earlier"
        else:
            t0 = time.perf_counter()
            ok, rep = self.chk.check(self.best)
            self.step("check", time.perf_counter() - t0)
            info.update(checked="now", ok=ok, fails=list(rep.get("fails") or rep.get("refused") or []),
                        worst_einf_over_bound=rep.get("worst_einf_over_bound"))
            if ok:
                self.checked_ok.add(self.best.sha256())
            else:
                info["fell_back"] = {k: v for k, v in self.best.to_flat().items() if v != self.default.to_flat()[k]}
                self.best, self.e = self.default, self.e_default
        long_fn = getattr(self.chk, "check_tail_long", None)
        # fix round 2 (R5): the entry serves the whole B bucket; the regular checks cover segments up to rows_reg (at their B)
        rc = getattr(self.chk, "run_c", None)
        b_reg = rc.B if rc is not None else min(self.run.B, DF.TUNE_CHECK_B)
        r_reg = CF.RunShape(B=b_reg, C=self.run.C, K=self.run.K, n_max=self.run.n_max)
        r_top = CF.RunShape(B=b_bucket(self.run.B), C=self.run.C, K=self.run.K, n_max=self.run.n_max)
        kern = self.best.wgrad.mode == "kernel"
        rows_reg = tail_rows(self.shape, r_reg, self.best) if kern else None
        longer = kern and tail_rows(self.shape, r_top, self.best) > rows_reg
        if self.train and kern:
            self.rec["tail_rows_checked"] = rows_reg
        if (self.train and long_fn is not None and (self.run.B > DF.TUNE_CHECK_B or longer)
                and self.best.wgrad.mode == "kernel"):
            t0 = time.perf_counter()
            okl, repl = long_fn(self.best, self.run)
            self.step("check", time.perf_counter() - t0)
            info["tail_long"] = {k: repl.get(k) for k in ("ok", "B", "B_choice", "fails", "worst_einf_over_bound",
                                                          "rows_per_segment", "max_rows_per_segment", "skipped", "seconds")}
            if okl and isinstance(repl.get("max_rows_per_segment"), int):
                self.rec["tail_rows_checked"] = max(rows_reg, repl["max_rows_per_segment"])
            if not okl and self.best.sha256() != self.default.sha256():
                info["tail_long"]["fell_back"] = {k: v for k, v in self.best.to_flat().items() if v != self.default.to_flat()[k]}
                self.best, self.e = self.default, self.e_default
                okd, repd = long_fn(self.best, self.run)
                info["tail_long_default"] = {k: repd.get(k) for k in ("ok", "B", "fails", "worst_einf_over_bound",
                                                                    "max_rows_per_segment")}
                self.rec["tail_rows_checked"] = tail_rows(self.shape, r_reg, self.best)
                if okd and isinstance(repd.get("max_rows_per_segment"), int):
                    self.rec["tail_rows_checked"] = max(self.rec["tail_rows_checked"], repd["max_rows_per_segment"])
            if not info.get("tail_long_default", info["tail_long"]).get("ok", True):
                self.rec.setdefault("warnings", []).append("the default fails the long-segment tail check at the tuned B")
            if (repl.get("B_choice") or {}).get("capped"):
                self.rec.setdefault("warnings", []).append(
                    f"tail check at B {repl.get('B')} < bucket top {repl['B_choice'].get('bucket_top')} (memory cap): runs with "
                    f"segments longer than {self.rec.get('tail_rows_checked')} rows use the default")
            # fix round 3 (recheck 2, R5a): the Tuning returned for run itself must be covered by a check. When the (memory-capped)
            # tail check did not reach run's own longest segment, tune() returns the default (logged). Re-checking at run.B
            # instead cannot help: tail_check_B already picks the largest B that fits the cap (>= run.B whenever run.B fits)
            # and tail_rows grows with B, so an uncovered run.B never fits the cap.
            need = tail_rows(self.shape, self.run, self.best) if self.best.wgrad.mode == "kernel" else None
            chk_rows = self.rec.get("tail_rows_checked")
            if (need is not None and isinstance(chk_rows, int) and need > chk_rows and not repl.get("skipped")
                    and self.best.sha256() != self.default.sha256()):
                info["tail_run_uncovered"] = {
                    "rows_needed_at_run_B": need, "tail_rows_checked": chk_rows, "run_B": self.run.B, "check_B": repl.get("B"),
                    "run_B_fits_cap": tail_check_bytes(self.shape, self.run.B, self.run.C, self.run.K) / DF.GIB_BYTES
                    <= ((repl.get("B_choice") or {}).get("cap_GB") or DF.TUNE_CHECK_LONG_MAX_GB),
                    "fell_back": {k: v for k, v in self.best.to_flat().items() if v != self.default.to_flat()[k]}}
                self.best, self.e = self.default, self.e_default
                self.rec["tail_rows_checked"] = tail_rows(self.shape, r_reg, self.best) if self.best.wgrad.mode == "kernel" \
                    else None
                self.rec.setdefault("warnings", []).append(
                    f"tail check at B {repl.get('B')} covers {chk_rows} rows per wgrad segment < {need} at the tuned B "
                    f"{self.run.B}: the default Tuning is returned and stored")
        self.rec["final_check"] = info

    def step(self, kind, s):
        self.bud.took(kind, s)
        st = self.rec["steps"].setdefault(kind, {"n": ZERO, "s": float(ZERO), "max_s": float(ZERO)})
        st["n"] += ONE
        st["s"] += s
        st["max_s"] = max(st["max_s"], s)

    # ---- one phase: screen the candidates in order, then confirm the finalists
    def phase(self, coord, rnd, phase, cands, t_stop):
        """cands: [(variant, point, Tuning or None, why, fields)] in screening order."""
        bud, rec = self.bud, self.rec
        best_e = self.e
        seen = {self.sigs(best_e)}
        trackers = {}
        screened = []
        for v, point, tun, why, fields in cands:
            r = {"coord": coord, "round": rnd, "phase": phase, "variant": v.name,
                 "fields": {k: x for k, x in fields.items() if k != "path_by_kernel"}}
            rec["candidates"].append(r)
            if tun is None:
                r["verdict"], r["why"] = "invalid", why
                continue
            if not bud.fits("screen", t_stop):
                r["verdict"] = "not timed (budget)"
                continue
            tr = trackers.setdefault(v.name, SpillTracker(v.tile))
            sp = _spill_point(point)
            blk = tr.blocked(sp)
            if blk:
                r["verdict"], r["why"] = "dropped", blk
                continue
            t_start = time.perf_counter()
            e, why = self.PL.plan_block(self.shape, self.run, tun, tuning_source="tuner", compile_now=False)
            if e is None:
                r["verdict"], r["why"] = "invalid", why
                continue
            bad = [k for k, p in v.paths.items() if e.paths.get(k) != p]
            if bad:
                k = bad[ZERO]
                r["verdict"], r["why"] = "invalid", f"path: {k} would be {e.paths.get(k)} ({e.path_notes.get(k, '')})"
                continue
            sig = self.sigs(e)
            if sig in seen:
                r["verdict"] = "skipped: same kernels as the best or an earlier candidate"
                continue
            seen.add(sig)
            if not e.pipeline:
                tcomp = time.perf_counter()
                why = self.PL.compile_check(e)
                r["compile_s"] = time.perf_counter() - tcomp
                if why:
                    r["verdict"], r["why"] = "invalid", why
                    continue
            stages = self.changed_stages(e, best_e)
            tc, tb = self.meas.compare(e, best_e, stages, DF.TUNE_SCREEN_REPS, abort=DF.TUNE_ABORT)
            ratio = tc / tb
            r.update(stages=list(stages), screen={"t_cand_s": tc, "t_best_s": tb, "ratio": ratio}, verdict="screened")
            screened.append((r, e, point, v, ratio))
            if tr.record(sp, ratio):                 # a new spill: drop it and every larger step already screened on its lines
                for rr, _, pt, vv, _ in screened:
                    if vv.name == v.name and rr["verdict"] == "screened":
                        why = tr.blocked(_spill_point(pt))
                        if why:
                            rr["verdict"], rr["why"] = "dropped", why
            r["step_s"] = time.perf_counter() - t_start
            self.step("screen", r["step_s"])
        fin = sorted([x for x in screened if x[ZERO]["verdict"] == "screened" and x[-ONE] < DF.TUNE_SCREEN_KEEP],
                     key=lambda x: x[-ONE])[:DF.TUNE_FINALISTS]
        for r, e, point, v, ratio in fin:
            if not bud.fits("confirm", self.guard_stop()):
                r["verdict"] = "finalist, not confirmed (budget)"
                continue
            t_start = time.perf_counter()
            best_e = self.e
            stages = self.changed_stages(e, best_e)
            if not stages:
                r["verdict"] = "finalist, same kernels as the new best"
                continue
            win = self.win_for(stages, best_e)
            pairs = []
            for _ in range(DF.TUNE_CONFIRM):
                pairs.append(self.meas.compare(e, best_e, stages, DF.TUNE_REPS))
                if not noise_win(pairs[-ONE:], win=win, need=ONE):
                    break
            r["confirm"] = [{"t_cand_s": a, "t_best_s": b, "ratio": a / b} for a, b in pairs]
            r["required_win"] = win
            self.step("confirm", time.perf_counter() - t_start)
            if not noise_win(pairs, win=win):
                r["verdict"] = "finalist, lost (noise rule)"
                continue
            if not bud.fits("check", self.guard_stop()):
                r["verdict"] = "winner, not checked (budget): not accepted"
                continue
            t_start = time.perf_counter()
            ok, rep = self.check(e.tuning)
            self.step("check", time.perf_counter() - t_start)
            r["check"] = {"ok": ok, "fails": rep.get("fails", rep.get("refused")),
                          "worst_einf_over_bound": rep.get("worst_einf_over_bound")}
            if not ok:
                r["verdict"] = "winner, rejected (reference check)"
                rec["rejected"].append({"coord": coord, "round": rnd, "variant": v.name, "fields": r["fields"], "check": rep})
                continue
            r["verdict"] = "accepted"
            self.best, self.e = e.tuning, e
            rec["accepted"].append({"coord": coord, "round": rnd, "phase": phase, "variant": v.name, "fields": r["fields"],
                                    "ratios": [p["ratio"] for p in r["confirm"]], "stages": list(stages),
                                    "check_worst_einf_over_bound": rep.get("worst_einf_over_bound")})

    def minimize(self):
        _minimize(self)

    def guard_stop(self):
        """Confirm / check steps must leave TUNE_GUARD_SHARE of the budget for the final guard (verify T6)."""
        return self.bud.end - DF.TUNE_GUARD_SHARE * self.rec["budget_s"]

    def win_for(self, stages, best_e):
        """The required win for this stage set: A/A of the current best against itself (TUNE_AA_PAIRS measurements, once per
        (stage set, best kernels)); verify T1."""
        k = (tuple(stages), self.sigs(best_e))
        aa = self.rec.setdefault("aa", {})
        ks = "+".join(stages) + "@" + hashlib.sha256(repr(k[ONE]).encode()).hexdigest()[:LM.KEY_HASH_CHARS]
        if ks not in aa:
            t0 = time.perf_counter()
            ratios = []
            for _ in range(DF.TUNE_AA_PAIRS):
                a, b = self.meas.compare(best_e, best_e, stages, DF.TUNE_REPS)
                ratios.append(a / b)
            aa[ks] = {"ratios": ratios, "halfwidth": aa_halfwidth(ratios), "required_win": required_win(ratios),
                      "loadavg": list(os.getloadavg()), "seconds": time.perf_counter() - t0}
            if aa[ks]["halfwidth"] > DF.TUNE_WIN:
                self.rec.setdefault("warnings", []).append(
                    f"A/A spread of {ks.split('@')[ZERO]} (IQR half-width {aa[ks]['halfwidth']:.3f}) > TUNE_WIN {DF.TUNE_WIN}: "
                    f"timing too noisy, wins need {aa[ks]['required_win']:.3f}")
            self.step("aa", aa[ks]["seconds"])
        return aa[ks]["required_win"]

    def leave_one_out(self):
        """Verify T1: each accepted change (latest first) must still pay on the whole layer: the final Tuning vs the same with that
        change's fields put back to the default, TUNE_CONFIRM measurements; a change gaining < TUNE_LOO_WIN in any of them is
        reverted."""
        out = []
        dflat = self.default.to_flat()
        for acc in reversed(list(self.rec["accepted"])):
            if not self.bud.fits("guard"):
                out.append({"fields": acc["fields"], "skipped": "budget"})
                continue
            fields = {k: dflat[k] for k in acc["fields"] if k in dflat and self.best.get(k) != dflat[k]}
            if not fields:
                continue
            t0 = time.perf_counter()
            try:
                t_wo = self.best.override(fields)
            except (TypeError, ValueError) as ex:
                out.append({"fields": acc["fields"], "skipped": f"invalid without it: {ex}"})
                continue
            e_wo, why = self.PL.plan_block(self.shape, self.run, t_wo, tuning_source="tuner")
            if e_wo is None or self.sigs(e_wo) == self.sigs(self.e):
                out.append({"fields": acc["fields"], "skipped": why or "same kernels without it"})
                continue
            pairs = [self.meas.compare(self.e, e_wo, self.stages, DF.TUNE_REPS) for _ in range(DF.TUNE_CONFIRM)]
            keep = noise_win(pairs, win=DF.TUNE_LOO_WIN)
            out.append({"fields": acc["fields"], "ratios": [a / b for a, b in pairs], "kept": keep})
            self.step("guard", time.perf_counter() - t0)
            if not keep:
                self.best, self.e = t_wo, e_wo
        self.rec["leave_one_out"] = out

    def final_guard(self):
        """The stage timings run one stage back to back; the block runs F1 -> F2 -> F3. Before the tuned Tuning is kept, it is
        timed against the default on the whole layer forward (all three stages, TUNE_CONFIRM independent measurements of
        TUNE_REPS sample pairs); it is kept only if it is not slower in every one, else the default is returned (record:
        final_guard). Measured on P (step 1b): an F2 change accepted at 0.78 / 0.79 by the stage timing under run3 load was
        0.98-1.34 later, alone and in the block."""
        if self.sigs(self.e) == self.sigs(self.tuner_default_entry()):
            self.rec["final_guard"] = {"skipped": "same kernels as the default"}
            return
        self.leave_one_out()
        if self.sigs(self.e) == self.sigs(self.tuner_default_entry()):
            self.rec["final_guard"] = {"skipped": "every accepted change reverted by leave-one-out"}
            self.best, self.e = self.default, self.e_default
            return
        if not self.bud.fits("guard"):
            self.rec["final_guard"] = {"skipped": "budget: the guard did not fit, the default is kept"}
            self.best, self.e = self.default, self.e_default
            return
        t0 = time.perf_counter()
        pairs = [self.meas.compare(self.e, self.e_default, self.stages, DF.TUNE_REPS) for _ in range(DF.TUNE_CONFIRM)]
        self.step("guard", time.perf_counter() - t0)
        keep = all(tc <= tb for tc, tb in pairs)
        self.rec["final_guard"] = {"ratios": [a / b for a, b in pairs], "kept": keep}
        if not keep:
            self.rec["final_guard"]["discarded_tuned_vs_default"] = {
                k: v for k, v in self.best.to_flat().items() if v != self.default.to_flat()[k]}
            self.best, self.e = self.default, self.e_default

    def tuner_default_entry(self):
        return self.e_default

    # ---- one coordinate
    def coord(self, coord, rnd, slot):
        t0 = time.perf_counter()
        best = self.best
        per_v = []
        for xo in self.extra.get(coord, []):         # test hook: extra phase-A candidates (flat overrides of the best)
            try:
                t_ = best.override(xo)
                v = _variant_of(coord, t_, CF.paths(self.shape, self.run, t_)[ZERO]) or VARIANTS[coord][ZERO]
                per_v.append([(dataclasses.replace(v, base={}, paths={}), {"extra": json.dumps(xo, sort_keys=True)}, t_, None,
                               dict(xo))])
            except (TypeError, ValueError) as ex:
                v = VARIANTS[coord][ZERO]
                per_v.append([(v, {"extra": json.dumps(xo, sort_keys=True)}, None, f"invalid: {ex}", dict(xo))])
        for v in VARIANTS[coord]:
            names = [a for a, _ in v.main]
            pts = [dict(zip(names, vals)) for vals in itertools.product(*[vs for _, vs in v.main])]
            pts.sort(key=lambda p_: _dist(_point_fields(p_), best) + (ZERO if _fields_match(v.base, best) else ONE))
            per_v.append([(v, p_) + self.candidate(v, p_, best) for p_ in pts])
        order = [c for grp in itertools.zip_longest(*per_v) for c in grp if c is not None]
        # phase A stops at TUNE_PHASE_A_SHARE of the slot, or later when phase B (its candidates at the screening estimate, plus
        # the finalists at the confirming estimate) needs less than the rest
        v = _variant_of(coord, best, self.e.paths)
        n_b = sum(len(vs) for _, vs in v.sec) if v is not None else ZERO
        need_b = n_b * self.bud.est.get("screen", float(ZERO)) + DF.TUNE_FINALISTS * self.bud.est.get("confirm", float(ZERO))
        self.phase(coord, rnd, "A", order, t0 + max(slot * DF.TUNE_PHASE_A_SHARE, slot - need_b))
        best = self.best
        v = _variant_of(coord, best, self.e.paths)
        if v is None:
            return
        vb = dataclasses.replace(v, base={})
        cands = []
        for f, vals in v.sec:
            for val in vals:
                if best.get(f) != val:
                    cands.append((vb, {f: val}) + self.candidate(vb, {f: val}, best))
        self.phase(coord, rnd, "B", cands, t0 + slot)

    def run_all(self):
        # the default's reference check first: it computes the references (cached) and gives the check-time estimate, so
        # no later step starts without an estimate of its kind except the very first screen / confirm
        t_start = time.perf_counter()
        self.check(self.default)
        self.step("check", time.perf_counter() - t_start)
        self.rec["loadavg_start"] = list(os.getloadavg())
        if self.bud.left() <= DF.TUNE_GUARD_SHARE * self.rec["budget_s"]:     # verify T6: the default check used the budget
            self.rec["budget_note"] = "the default's reference check used the budget: no candidate timed, the default returned"
            return self._finish()
        plan_ = [(rnd, c) for rnd in range(DF.TUNE_ROUNDS) for c in self.coords]
        for i, (rnd, c) in enumerate(plan_):
            if not _coord_active(c, self.best, self.e.paths):
                continue
            # the time left is shared by the remaining coordinates in proportion to the size of their search spaces
            w = sum(coord_weight(c2) for _, c2 in plan_[i:] if _coord_active(c2, self.best, self.e.paths))
            left = self.bud.left() - DF.TUNE_GUARD_SHARE * self.rec["budget_s"]
            self.coord(c, rnd, max(left, float(ZERO)) * coord_weight(c) / max(w, ONE))
        self.minimize()
        self.final_guard()
        self.ensure_checked()
        return self._finish()

    def _finish(self):
        ok, why, _ = CF.check(self.shape, self.run, self.best)
        if not ok:                               # cannot happen (every accepted Tuning was planned); never store a bad one
            raise RuntimeError(f"nnx_tfm metal tune: the tuned Tuning fails config.check: {why}")
        rec = self.rec
        rec["elapsed_s"] = time.perf_counter() - self.bud.t0
        rec["check_reference_s"] = getattr(self.chk, "seconds", None)
        dflat = self.default.to_flat()
        rec["tuned_vs_default"] = {k: [dflat[k], v] for k, v in self.best.to_flat().items() if v != dflat[k]}
        rec["paths"] = dict(self.e.paths)
        counts = {}
        for r in rec["candidates"]:
            counts[r.get("verdict", "?")] = counts.get(r.get("verdict", "?"), ZERO) + ONE
        rec["verdict_counts"] = counts
        # verify N3: per coordinate, how much of its candidate list was timed (a "no winner" claim needs this next to it)
        cov = {}
        for r in rec["candidates"]:
            c = cov.setdefault(r["coord"], {"total": ZERO, "timed": ZERO, "not_timed_budget": ZERO, "invalid_or_skipped": ZERO})
            c["total"] += ONE
            v = r.get("verdict", "")
            if "screen" in r:
                c["timed"] += ONE
            elif "budget" in v:
                c["not_timed_budget"] += ONE
            else:
                c["invalid_or_skipped"] += ONE
        rec["coverage"] = cov
        short = {k: v["not_timed_budget"] for k, v in cov.items() if v["not_timed_budget"]}
        if short:
            rec.setdefault("warnings", []).append(
                f"budget {rec['budget_s']} s: candidates not timed per coordinate {short}; 'no winner' there is not a full search")
        return self.best


def _minimize(tuner):
    """Put back the default of every changed field that does not change the generated kernels of the final Tuning (e.g. mm_rows
    fields accepted while F4 was tiled, after F4 went back to the register form)."""
    PL, best, e = tuner.PL, tuner.best, tuner.e
    sig = tuner.sigs(e)
    dflat = tuner.default.to_flat()
    reverted = []
    for k, v in best.to_flat().items():
        if v == dflat[k]:
            continue
        t = best.override({k: dflat[k]})
        ok, _, _ = CF.validate(tuner.shape, tuner.run, t)
        if not ok:
            continue
        e2, _ = PL.plan_block(tuner.shape, tuner.run, t, tuning_source="tuner", compile_now=False)
        if e2 is not None and e2.paths == e.paths and tuner.sigs(e2) == sig:
            best = t
            reverted.append(k)
    if reverted:
        e2, why = PL.plan_block(tuner.shape, tuner.run, best, tuning_source="tuner")
        if e2 is not None and (e2.pipeline or PL.compile_check(e2) is None):
            tuner.best, tuner.e = best, e2
            tuner.rec["reverted_no_effect"] = reverted


def coord_weight(coord):
    """Size of a coordinate's search space: the joint main grids of its variants plus its secondary values."""
    n = ZERO
    for v in VARIANTS[coord]:
        n += math.prod(len(vs) for _, vs in v.main) + sum(len(vs) for _, vs in v.sec)
    return n


def _fields_match(base, tun):
    return all(tun.get(f) == v for f, v in base.items())


def tune(shape, run, budget_s=None, cache=None, train=True, _measure=None, _check=None, _extra=None):
    """Tune every forward kernel for (shape, run) within budget_s seconds (None = configure()'s value, else
    defaults.TUNE_BUDGET_S); store (cache: JSON path; None = configure()'s path, else memory only) and return the Tuning. MPS,
    eager only. train: time the training kernels (saved outputs) or the inference kernels. Test hooks: _measure (an object with
    compare(e_c, e_b, stages, reps) -> (t_c, t_b)), _check (an object with check(tuning) -> (ok, report)), _extra ({coord:
    [flat override dicts]}: extra phase-A candidates of that coordinate, screened first)."""
    if torch.compiler.is_compiling():
        raise RuntimeError("nnx_tfm metal: tune() must not be called while torch.compile is tracing")
    if budget_s is None:
        budget_s = _CONF["budget_s"] if _CONF["budget_s"] is not None else (DF.TUNE_BUDGET_TRAIN_S if train
                                                                          else DF.TUNE_BUDGET_S)
    tn = _Tuner(shape, run, budget_s, train, _measure, _check, _extra)
    best = tn.run_all()
    store(shape, run, best, tn.rec, cache, train)
    return best


def last_record(shape, run, train=True):
    """The timing record stored with the latest tune() of (shape, run, train) in this process (or None)."""
    hit = _MEM.get(cache_key(shape, run, train))
    return hit["timings"] if hit else None
