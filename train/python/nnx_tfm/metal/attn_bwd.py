"""Attention backward of the Metal block (DESIGN-metal.md §5.1 G2, §3.4 attn_stream_bwd, §4.3, §4.6): dqkv from (qkv, lse, o, dO).

    run(qkv, lse, o, dO, shape, run, tuning=None, debug=None) -> dqkv [N, 3E]

  qkv [N, 3E]          the forward's saved qkv (kv_only: the context rows' Q columns are 0, §4.6)
  lse [rows, H]        the forward's saved log-sum-exp (rows = N, or N_c = B * K in a kv_only layer)
  o, dO [rows, E]      the forward's saved attention output and its incoming gradient
  shape                config.BlockShape (H, dh are used; E = H * dh, scale = float32(1 / sqrt(dh)))
  run                  config.RunShape (B, C, K, n_max, kv_only)
  tuning               AttnBwdTuning, a dict / JSON of AttnBwdTuning fields (applied first, default_for re-fits the rest), a
                       config.Tuning (AttnBwdTuning.from_tuning), or None (AttnBwdTuning.default_for(shape, run))
  debug                None, a mutation name (str), config.Debug / any object with .mutation (and .nan_fill), or a dict with
                       "mutation" / "nan_fill"
Every dqkv element is written exactly once (kv_only: the context rows' dq columns are written 0). Deterministic: fixed loop orders,
no atomics, fixed simd_shuffle_xor butterflies; the result depends only on (inputs, AttnBwdTuning, the plan's n_max / pad8(C)).

Paths (AttnBwdTuning.choose_path):
  fast   one dispatch, templates/bwd_attn.metal.in: one threadgroup = S samples x Hg heads; phase 0 D, phase A dQ (+ a candidate's
         own-key dK, dV), phase B dK, dV of the context keys (§5.1). Needs S * pad8(n_max) * Hg * lanes <= 1024 threads, the §3.3
         per_phase / all threadgroup formula within tg_mem_bytes, and 4 * ceil(dh / lanes) <= regs (register accumulators).
  tiled  two dispatches, templates/attn_stream_bwd.metal.in: PHA (phase 0 + A; writes D to a [rows, H] scratch buffer) over
         query blocks, PHB (phase B) over context-key blocks; keys / queries stream through threadgroup memory in blocks; no
         limit on n, H, dh beyond the buffer length (§3.5).
Numbers: only 0, 1, 2 here (the T15a lint scans every metal/*.py); every default / candidate comes from defaults.py
(DEFAULTS / TUNE_GRID / CHOICES "bwd_attn.<field>" when the integration adds them there, else derived from the existing
"bwd_attn.*", "attn_stream.*", "attn.*" entries) or hw.py / limits.py.
"""

import dataclasses
import hashlib
import json
import threading
import time
from dataclasses import dataclass, fields

import torch

from . import config as CF
from . import defaults as DF
from . import gen
from . import hw
from . import limits as LM

ZERO, ONE, TWO = 0, 1, 2
PER_DH = TWO * TWO                 # live floats per dh / lanes in G2 (phase B: k, v, dk, dv; §3.3)
GEN_VERSION = "nnx-metal-attn-bwd-1"
TEMPLATE_FAST = "bwd_attn"
TEMPLATE_STREAM = "attn_stream_bwd"
K_FAST, K_STREAM_A, K_STREAM_B = "nnx_bwd_attn", "nnx_attn_stream_bwd_a", "nnx_attn_stream_bwd_b"

# debug.mutation names that live in these kernels (shared contract, T16f) -> template flag
MUTATIONS = {"bwd_no_D": "MUT_BWD_NO_D", "attn_bwd_no_cand_q": "MUT_NO_CAND_Q", "attn_bwd_no_self_dk": "MUT_NO_SELF_DK"}
# contract / forward mutations that live in other kernels: a no-op here (the integrated backward passes one debug.mutation)
OTHER_MUTATIONS = ("ln_bwd_no_mean_gx", "ln_bwd_no_mean_g", "gate_bwd_swap_ac", "colsum_drop_last", "bwd_drop_last_rowgroup")


def _df(name, fallback):
    return DF.DEFAULTS.get(f"bwd_attn.{name}", fallback)


def _grid(name, fallback):
    """The tuner's values: defaults.BWD_CANDIDATES["bwd_attn.<name>"] (step-2 integration), else TUNE_GRID, else fallback."""
    nm = f"bwd_attn.{name}"
    return tuple(DF.BWD_CANDIDATES.get(nm, DF.TUNE_GRID.get(nm, fallback)))


# ================================================================ the knobs
# field -> default. The fast-path fields are the §3.2 bwd_attn.* fields; the streaming fields default to the forward's
# attn_stream.* values (§3.2: "tiled streaming attention, forward and backward share"); the backward has its own fields because
# its two stream kernels have other per-thread roles (PHA: query rows, PHB: context keys).
DEFAULTS = {
    "path": _df("path", DF.DEFAULTS["path"]),                          # auto / fast / tiled (Tuning.path / path_by_kernel)
    # step 2 (measured, bench.py / attn.md): S 1 beats S 2 on P / B (0.256 / 0.060 vs 0.287 / 0.071 ms) and ties on X; regs 2 x the
    # forward's attn.regs makes the auto lanes equal to the forward's auto lanes (lanes_for(dh, 2 regs, 4) = lanes_for(dh, regs,
    # 2)), so the backward's scores are bit-identical to the forward's (consistent P, lse, O) and X runs at lanes 1 (1.107 vs
    # 1.192 ms). Both values live in defaults.py since the integration (bwd_attn.samples 1, bwd_attn.regs 64).
    "samples": DF.DEFAULTS["bwd_attn.samples"],                        # S: samples per threadgroup (fast)
    "heads": DF.DEFAULTS["bwd_attn.heads"],                            # Hg: heads per threadgroup (fast)
    "lanes": DF.DEFAULTS["bwd_attn.lanes"],                            # lanes per (row, head); 0 = smallest power of two that
    #                                                                    meets regs (fast and stream)
    "regs": DF.DEFAULTS["bwd_attn.regs"],                              # live-float budget per thread (§3.3: 4 ceil(dh / lanes))
    "stage": DF.DEFAULTS["bwd_attn.stage"],                            # per_phase / all (fast: phase-B area over / beside K, V)
    "renorm": _df("renorm", True),                                     # P = exp(s - lse) / Z (Z = sum over the row; True) or
    #                                                                    exp(s - lse) as §5.1 (False); deviation: see attn.md
    "sum_block": _df("sum_block", DF.DEFAULTS["attn_stream.kblock"]),   # terms per partial of the long sums (keys / queries,
    #                                                                    Z, D): two-level sums; 0 = one sequential sum
    "dsum": _df("dsum", "o"),                                          # D = dO . O (o, §5.1, one pass over the keys) or
    #                                                                    sum_j P_j dO . v_j (p: consistent with this P; 2 passes)
    "stream_qblock": _df("stream_qblock", DF.DEFAULTS["attn_stream.qblock"]),   # PHA: query rows per threadgroup
    "stream_kblock": _df("stream_kblock", DF.DEFAULTS["attn_stream.kblock"]),   # PHA: context keys per staged block
    "stream_kgroup": _df("stream_kgroup", DF.DEFAULTS["attn_stream.qblock"]),   # PHB: context keys per threadgroup
    "stream_qstage": _df("stream_qstage", DF.DEFAULTS["attn_stream.kblock"]),   # PHB: queries per staged block
    "stream_heads": _df("stream_heads", DF.DEFAULTS["attn_stream.heads"]),      # heads per threadgroup (PHA and PHB)
    "stream_stage": _df("stream_stage", True),                         # stage blocks in threadgroup memory (else device reads;
    #                                                                    also off when the blocks do not fit tg_mem_bytes)
    "stream_acc": _df("stream_acc", DF.DEFAULTS["attn.acc"]),          # reg / tg: accumulators (PHA dq, PHB dk / dv)
    "tg_mem_bytes": DF.DEFAULTS["tg_mem_bytes"],                       # threadgroup-memory budget (Tuning.tg_mem_bytes)
}
# field -> the values the tuner tries
CANDIDATES = {
    "path": _grid("path", DF.CHOICES["path"]),
    "samples": _grid("samples", DF.TUNE_GRID["attn.samples"]),
    "heads": _grid("heads", DF.TUNE_GRID["attn.heads"]),
    "lanes": _grid("lanes", DF.TUNE_GRID["attn.lanes"]),
    "regs": _grid("regs", DF.TUNE_GRID["attn.regs"]),
    "stage": _grid("stage", DF.CHOICES["bwd_attn.stage"]),
    "renorm": _grid("renorm", (True,)),        # numerics, not speed: the tuner keeps the default (False only by override)
    "dsum": _grid("dsum", ("o",)),             # numerics (p costs a second pass over the keys): not tuned
    "sum_block": _grid("sum_block", DF.TUNE_GRID["attn_stream.kblock"]),
    "stream_qblock": _grid("stream_qblock", DF.TUNE_GRID["attn_stream.qblock"]),
    "stream_kblock": _grid("stream_kblock", DF.TUNE_GRID["attn_stream.kblock"]),
    "stream_kgroup": _grid("stream_kgroup", DF.TUNE_GRID["attn_stream.qblock"]),
    "stream_qstage": _grid("stream_qstage", DF.TUNE_GRID["attn_stream.kblock"]),
    "stream_heads": _grid("stream_heads", DF.TUNE_GRID["attn_stream.heads"]),
    "stream_stage": _grid("stream_stage", (True, False)),
    "stream_acc": _grid("stream_acc", DF.CHOICES["attn.acc"]),
}
DSUM_CHOICES = ("o", "p")
CHOICES = {"path": DF.CHOICES["path"], "stage": DF.CHOICES["bwd_attn.stage"], "stream_acc": DF.CHOICES["attn.acc"],
           "dsum": DSUM_CHOICES}
# the tuner's axes per path (fields that change nothing on the other path are not timed there)
TUNE_AXES = {"fast": ("samples", "heads", "lanes", "regs", "stage"),
             "tiled": ("stream_qblock", "stream_kblock", "stream_kgroup", "stream_qstage", "stream_heads", "stream_stage",
                       "stream_acc", "lanes", "regs")}


@dataclass(frozen=True)
class AttnBwdTuning:
    """Every design choice of the attention backward (fast G2 and the streaming PHA / PHB), compile-time; frozen, hashable,
    JSON-serialisable. Defaults: DEFAULTS; tuner values: CANDIDATES."""
    path: str = DEFAULTS["path"]
    samples: int = DEFAULTS["samples"]
    heads: int = DEFAULTS["heads"]
    lanes: int = DEFAULTS["lanes"]
    regs: int = DEFAULTS["regs"]
    stage: str = DEFAULTS["stage"]
    renorm: bool = DEFAULTS["renorm"]
    dsum: str = DEFAULTS["dsum"]
    sum_block: int = DEFAULTS["sum_block"]
    stream_qblock: int = DEFAULTS["stream_qblock"]
    stream_kblock: int = DEFAULTS["stream_kblock"]
    stream_kgroup: int = DEFAULTS["stream_kgroup"]
    stream_qstage: int = DEFAULTS["stream_qstage"]
    stream_heads: int = DEFAULTS["stream_heads"]
    stream_stage: bool = DEFAULTS["stream_stage"]
    stream_acc: str = DEFAULTS["stream_acc"]
    tg_mem_bytes: int = DEFAULTS["tg_mem_bytes"]

    # ---- serialisation
    @staticmethod
    def field_names():
        return tuple(f.name for f in fields(AttnBwdTuning))

    def to_flat(self):
        return dataclasses.asdict(self)

    def to_json(self):
        return json.dumps(self.to_flat(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_flat(cls, flat, base=None):
        """From {"samples": 1, ...} (also accepts "bwd_attn.samples" names); unknown names raise ValueError."""
        base = base if base is not None else cls()
        if isinstance(flat, (str, bytes)):
            flat = json.loads(flat)
        kw = {}
        for k, v in flat.items():
            k2 = k.split(".", ONE)[ONE] if k.startswith("bwd_attn.") else k
            if k2 not in cls.field_names():
                raise ValueError(f"unknown AttnBwdTuning field {k!r}; known: {cls.field_names()}")
            kw[k2] = v
        return dataclasses.replace(base, **kw)

    def override(self, over):
        if over is None:
            return self
        if isinstance(over, AttnBwdTuning):
            return over
        return AttnBwdTuning.from_flat(over, base=self)

    def sha256(self):
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    @classmethod
    def from_tuning(cls, tun, shape=None):
        """From a config.Tuning: every bwd_attn.* field 1:1; path from path_by_kernel["bwd_attn"] or path; tg_mem_bytes.
        shape given and bwd_attn.lanes = 0: lanes = the FORWARD's resolved lanes (config.attn_lanes), and regs raised to at least
        4 ceil(dh / lanes), so the backward sums every score exactly like F2 / attn_stream_fwd (bit-identical s, hence P, lse
        and O consistent; attn.md)."""
        a = tun.bwd_attn
        p = dict(tun.path_by_kernel).get("bwd_attn", tun.path)
        lanes, regs = a.lanes, a.regs
        if shape is not None and not lanes:
            lanes = CF.attn_lanes(tun, shape)
            regs = max(regs, PER_DH * CF.cdiv(shape.dh, lanes))
        return cls(path=p, samples=a.samples, heads=a.heads, lanes=lanes, regs=regs, stage=a.stage, renorm=a.renorm,
                   dsum=a.dsum, sum_block=a.sum_block, stream_qblock=a.stream_qblock, stream_kblock=a.stream_kblock,
                   stream_kgroup=a.stream_kgroup, stream_qstage=a.stream_qstage, stream_heads=a.stream_heads,
                   stream_stage=a.stream_stage, stream_acc=a.stream_acc, tg_mem_bytes=tun.tg_mem_bytes)

    # ---- checks (CPU only)
    def check_values(self):
        """None, or why a field value is illegal (independent of the shape)."""
        for k, ch in CHOICES.items():
            if getattr(self, k) not in ch:
                return f"bwd_attn: {k} = {getattr(self, k)!r} not one of {ch}"
        for k in ("samples", "heads", "regs", "stream_qblock", "stream_kblock", "stream_kgroup", "stream_qstage",
                  "stream_heads", "tg_mem_bytes", "lanes", "sum_block"):
            v = getattr(self, k)
            if not isinstance(v, int) or isinstance(v, bool):
                return f"bwd_attn: {k} = {v!r} must be an int"
        for k in ("stream_stage", "renorm"):
            if not isinstance(getattr(self, k), bool):
                return f"bwd_attn: {k} = {getattr(self, k)!r} must be a bool"
        for k in ("samples", "heads", "stream_qblock", "stream_kblock", "stream_kgroup", "stream_qstage", "stream_heads"):
            if getattr(self, k) < ONE:
                return f"bwd_attn: {k} = {getattr(self, k)} must be >= 1"
        if self.sum_block < ZERO:
            return f"bwd_attn: sum_block = {self.sum_block} must be >= 0 (0: one sequential sum)"
        if self.regs < PER_DH:
            return f"bwd_attn: regs = {self.regs} must be >= {PER_DH}"
        if self.lanes and (self.lanes > LM.ATTN_LANES_MAX or self.lanes & (self.lanes - ONE)):
            return f"bwd_attn: lanes = {self.lanes} must be 0 (auto) or a power of two <= {LM.ATTN_LANES_MAX}"
        if not ONE <= self.tg_mem_bytes <= hw.TG_MEM_BYTES:
            return f"bwd_attn: tg_mem_bytes = {self.tg_mem_bytes} outside 1..{hw.TG_MEM_BYTES} (hw.py)"
        return None

    def lanes_eff(self, shape):
        """Lanes per (row, head): the field, or (0 = auto) the smallest power of two with 4 ceil(dh / lanes) <= regs (§3.3)."""
        return self.lanes or CF.lanes_for(shape.dh, self.regs, PER_DH)[ZERO]

    def fast_cfg(self, shape, run):
        """The fast kernel's layout: heads per group, lanes, threads, the per-sample phase area (floats) and its phase-B offset."""
        hg = min(self.heads, shape.H)
        lanes = self.lanes_eff(shape)
        npd, cp = CF.pad(run.n_max), CF.pad(run.C)
        a_area = TWO * cp * hg * shape.dh
        b_area = TWO * npd * hg * shape.dh + (TWO + int(self.renorm)) * npd * hg      # q, dO; lse, D (, 1 / Z)
        if self.stage == "per_phase":
            phs, phb = max(a_area, b_area), ZERO
        else:
            phb = TWO * npd * hg * shape.dh           # §3.3 "all": S (4 np Hg dh + 2 np Hg)
            phs = phb + b_area
        return {"Hg": hg, "lanes": lanes, "dhl": CF.cdiv(shape.dh, lanes), "np": npd, "cp": cp, "phs": phs, "phb": phb,
                "threads": self.samples * npd * hg * lanes, "arrays": [("ph", self.samples * phs)]}

    def stream_cfg(self, shape):
        """The streaming kernels' layout (PHA, PHB): heads, lanes, threads, arrays. Derived budget rule (as the forward's
        config.stream_cfg): accumulators go to threadgroup memory when stream_acc = tg or 4 ceil(dh / lanes) > regs, unless the
        accumulator array alone exceeds tg_mem_bytes; blocks are staged when stream_stage and (blocks + accumulators) fit."""
        hs = min(self.stream_heads, shape.H)
        lanes = self.lanes_eff(shape)
        dhl = CF.cdiv(shape.dh, lanes)
        want_tg = self.stream_acc == "tg" or PER_DH * dhl > self.regs
        out = {"Hs": hs, "lanes": lanes, "dhl": dhl}
        for ph, nthr_rows, blk, acc_f, blk_f in (
                ("a", self.stream_qblock, self.stream_kblock, self.stream_qblock * hs * shape.dh,
                 TWO * self.stream_kblock * hs * shape.dh),
                ("b", self.stream_kgroup, self.stream_qstage, TWO * self.stream_kgroup * hs * shape.dh,
                 TWO * self.stream_qstage * hs * shape.dh + (TWO + int(self.renorm)) * self.stream_qstage * hs)):
            acc_tg = want_tg and CF._arrays_bytes([("acc", acc_f)]) <= self.tg_mem_bytes
            stg = self.stream_stage and CF._arrays_bytes([("blk", blk_f), ("acc", acc_f if acc_tg else ZERO)]) \
                <= self.tg_mem_bytes
            out[ph] = {"threads": nthr_rows * hs * lanes, "acc_tg": acc_tg, "stg": stg, "blk": blk_f, "acc": acc_f,
                       "arrays": [(n_, f_) for n_, f_ in (("blk", blk_f if stg else ZERO), ("acc", acc_f if acc_tg else ZERO))
                                  if f_]}
        return out

    def fast_fit(self, shape, run):
        """None if the fast G2 kernel fits (threads, threadgroup budget, register budget), else the reason (§3.3)."""
        c = self.fast_cfg(shape, run)
        if c["threads"] > hw.MAX_THREADS:
            return f"bwd_attn: {c['threads']} threads (S {self.samples} x np {c['np']} x Hg {c['Hg']} x lanes {c['lanes']}) " \
                   f"> {hw.MAX_THREADS}"
        b = CF._arrays_bytes(c["arrays"])
        if b > self.tg_mem_bytes:
            return f"bwd_attn: threadgroup memory {b} B > budget {self.tg_mem_bytes} B"
        if PER_DH * c["dhl"] > self.regs:
            return f"bwd_attn: {PER_DH} x ceil(dh {shape.dh} / lanes {c['lanes']}) = {PER_DH * c['dhl']} live floats > " \
                   f"regs {self.regs}"
        return None

    def stream_fit(self, shape, run):
        """None if the streaming kernels fit (threads; the memory always fits: see stream_cfg), else the reason."""
        c = self.stream_cfg(shape)
        for ph, nm in (("a", "stream_qblock"), ("b", "stream_kgroup")):
            if c[ph]["threads"] > hw.MAX_THREADS:
                return f"attn_stream_bwd: {c[ph]['threads']} threads ({nm} x stream_heads x lanes) > {hw.MAX_THREADS}"
            b = CF._arrays_bytes(c[ph]["arrays"])
            if b > self.tg_mem_bytes:
                return f"attn_stream_bwd: threadgroup memory {b} B > budget {self.tg_mem_bytes} B"
        return None

    def limits(self, shape, run):
        """None, or the 'limits' reason (§3.5): shape / run ranges, the largest buffers vs hw.MAX_BUFFER_BYTES."""
        for why in (shape.validate(), run.validate(), self.check_values()):
            if why:
                return why
        rows = run.N_c if run.kv_only else run.N
        for nm, n_el in (("qkv / dqkv", run.N * shape.n_qkv), ("o / dO", rows * shape.E), ("lse / D", rows * shape.H)):
            if n_el * hw.FLOAT_BYTES > hw.MAX_BUFFER_BYTES:
                return f"limits: tensor {nm} needs {n_el * hw.FLOAT_BYTES} B > max buffer {hw.MAX_BUFFER_BYTES} B (hw.py)"
        return None

    def choose_path(self, shape, run):
        """(path, note): 'fast' when path is auto / fast and the fast kernel fits, else 'tiled' (note = why). (None, reason)
        when nothing fits (a Tuning error: e.g. stream threads > 1024)."""
        why = self.limits(shape, run)
        if why:
            return None, why
        fast_why = self.fast_fit(shape, run)
        if self.path != "tiled" and fast_why is None:
            return "fast", ""
        note = "forced" if self.path == "tiled" else fast_why
        sw = self.stream_fit(shape, run)
        if sw:
            return None, f"bwd_attn needs the tiled path ({note}) but {sw}"
        return "tiled", note

    @classmethod
    def default_for(cls, shape, run, overrides=None):
        """The defaults adjusted to the shape: fast path: Hg = min(heads, H), then shrink samples, then heads, until it fits
        (lanes stay 0 = auto); stream: shrink stream_heads, then stream_qblock / stream_kgroup, until the threads fit. Fields
        given in overrides (applied first) are not changed."""
        if isinstance(overrides, AttnBwdTuning):
            return overrides
        if isinstance(overrides, (str, bytes)):
            overrides = json.loads(overrides)
        t = cls()
        fixed = frozenset()
        if overrides:
            t = cls.from_flat(overrides, base=t)
            fixed = frozenset(k.split(".", ONE)[ONE] if k.startswith("bwd_attn.") else k for k in overrides)
        if "heads" not in fixed:
            t = dataclasses.replace(t, heads=min(t.heads, shape.H))
        if t.limits(shape, run) is None:
            while t.fast_fit(shape, run) is not None:
                if t.samples > ONE and "samples" not in fixed:
                    t = dataclasses.replace(t, samples=max(ONE, t.samples // TWO))
                elif t.heads > ONE and "heads" not in fixed:
                    t = dataclasses.replace(t, heads=max(ONE, t.heads // TWO))
                else:
                    break
        if "stream_heads" not in fixed:
            t = dataclasses.replace(t, stream_heads=min(t.stream_heads, shape.H))
        while t.stream_fit(shape, run) is not None:
            c = t.stream_cfg(shape)
            if t.stream_heads > ONE and "stream_heads" not in fixed:
                t = dataclasses.replace(t, stream_heads=max(ONE, t.stream_heads // TWO))
            elif c["a"]["threads"] > hw.MAX_THREADS and t.stream_qblock > ONE and "stream_qblock" not in fixed:
                t = dataclasses.replace(t, stream_qblock=max(ONE, t.stream_qblock // TWO))
            elif c["b"]["threads"] > hw.MAX_THREADS and t.stream_kgroup > ONE and "stream_kgroup" not in fixed:
                t = dataclasses.replace(t, stream_kgroup=max(ONE, t.stream_kgroup // TWO))
            else:
                break
        return t


def resolve(shape, run, tuning):
    """None -> default_for; dict / JSON -> default_for with overrides; config.Tuning -> from_tuning(tuning, shape) (lanes 0 = the
    forward's lanes); AttnBwdTuning -> as is."""
    if isinstance(tuning, AttnBwdTuning):
        return tuning
    if isinstance(tuning, CF.Tuning):
        return AttnBwdTuning.from_tuning(tuning, shape)
    return AttnBwdTuning.default_for(shape, run, overrides=tuning)


def _debug(debug):
    """-> (mutation flags dict, mutation name, nan_fill)."""
    if debug is None:
        m, nf = "", False
    elif isinstance(debug, str):
        m, nf = debug, False
    elif isinstance(debug, dict):
        m, nf = debug.get("mutation", "") or "", bool(debug.get("nan_fill", False))
    else:
        m, nf = getattr(debug, "mutation", "") or "", bool(getattr(debug, "nan_fill", False))
    if m in MUTATIONS:
        return {MUTATIONS[m]: True}, m, nf
    if m in gen.BLOCK_MUTATIONS:              # step 3 (S3-3 B6): the blocked sum's mutants act in mm_rows / bwd_mm only
        return {}, "", nf
    if not m or m in OTHER_MUTATIONS or m in gen.MUTATIONS:
        return {}, "", nf
    if m not in MUTATIONS:
        raise ValueError(f"debug.mutation {m!r} unknown; attention-backward mutations: {sorted(MUTATIONS)}")
    return {MUTATIONS[m]: True}, m, nf


# ================================================================ source generation
def sum_block_const(run, t):
    """The SB constant: sum_block, or (0 = sequential) n_max + 1, more terms than any of these sums has (keys <= C <= n_max,
    queries <= n <= n_max), so the partial is added to the total only once, at the end (= the sequential sum, bit for bit)."""
    return t.sum_block if t.sum_block else run.n_max + ONE


def kernel_set(shape, run, t, path, mut):
    """The kernel instances (gen.KernelInfo) of one attention-backward source."""
    ks = []
    sb = sum_block_const(run, t)
    sb_o = "tuning.bwd_attn.sum_block (0: derived n_max + 1 = one sequential sum)"
    if path == "fast":
        c = t.fast_cfg(shape, run)
        consts = {"S": t.samples, "HG": c["Hg"], "LANES": c["lanes"], "DHL": c["dhl"], "NP": c["np"], "CP": c["cp"],
                  "NTHR": c["threads"], "PHS": c["phs"], "PHB": c["phb"], "ALL": t.stage == "all", "SB": sb}
        orig = {"S": "tuning.bwd_attn.samples", "HG": "tuning.bwd_attn.heads (at most H)",
                "LANES": "tuning.bwd_attn.lanes (0: from bwd_attn.regs)", "DHL": "derived: ceil(dh / lanes)",
                "NP": "derived: pad8(run.n_max)", "CP": "derived: pad8(run.C) (planned C)",
                "NTHR": "derived: S * NP * HG * LANES",
                "PHS": "derived: per-sample phase area (§3.3 bwd_attn per_phase / all)",
                "PHB": "derived: phase-B offset in the per-sample area (0 per_phase, 2 NP HG dh all)",
                "ALL": "tuning.bwd_attn.stage == all", "SB": sb_o}
        ks.append(gen.KernelInfo(name=K_FAST, template=TEMPLATE_FAST, prefix="NNX_BWA",
                                 flags=dict(mut, ALL=t.stage == "all", RENORM=t.renorm, DSUMP=t.dsum == "p"),
                                 tg_arrays=c["arrays"], threads=c["threads"], role="g2", consts=consts, origins=orig,
                                 group="bwd_attn"))
        return ks
    c = t.stream_cfg(shape)
    ca, cb = c["a"], c["b"]
    consts_a = {"QB": t.stream_qblock, "HS": c["Hs"], "KB": t.stream_kblock, "LANES": c["lanes"], "DHL": c["dhl"],
                "NTHR": ca["threads"], "NKV": ca["blk"], "SB": sb}
    orig_a = {"QB": "tuning.bwd_attn.stream_qblock", "HS": "tuning.bwd_attn.stream_heads (at most H)",
              "KB": "tuning.bwd_attn.stream_kblock", "LANES": "tuning.bwd_attn.lanes (0: from bwd_attn.regs)",
              "DHL": "derived: ceil(dh / lanes)", "NTHR": "derived: QB * HS * LANES", "NKV": "derived: 2 KB HS dh",
              "SB": sb_o}
    ks.append(gen.KernelInfo(name=K_STREAM_A, template=TEMPLATE_STREAM, prefix="NNX_BSA",
                             flags=dict(mut, PHA=True, STG=ca["stg"], ACCTG=ca["acc_tg"], RENORM=t.renorm,
                                        DSUMP=t.dsum == "p"),
                             tg_arrays=ca["arrays"],
                             threads=ca["threads"], role="g2s_a", consts=consts_a, origins=orig_a, group="bwd_attn"))
    consts_b = {"KG": t.stream_kgroup, "HS": c["Hs"], "QS": t.stream_qstage, "LANES": c["lanes"], "DHL": c["dhl"],
                "NTHR": cb["threads"], "NQS": cb["blk"], "SB": sb}
    orig_b = {"KG": "tuning.bwd_attn.stream_kgroup", "HS": "tuning.bwd_attn.stream_heads (at most H)",
              "QS": "tuning.bwd_attn.stream_qstage", "LANES": "tuning.bwd_attn.lanes (0: from bwd_attn.regs)",
              "DHL": "derived: ceil(dh / lanes)", "NTHR": "derived: KG * HS * LANES", "NQS": "derived: 2 QS HS dh + (2 + renorm) QS HS",
              "SB": sb_o}
    ks.append(gen.KernelInfo(name=K_STREAM_B, template=TEMPLATE_STREAM, prefix="NNX_BSB",
                             flags=dict(mut, PHA=False, STG=cb["stg"], ACCTG=cb["acc_tg"], RENORM=t.renorm),
                             tg_arrays=cb["arrays"],
                             threads=cb["threads"], role="g2s_b", consts=consts_b, origins=orig_b, group="bwd_attn"))
    return ks


@dataclasses.dataclass
class AttnBwdPlan:
    key: str
    shape: CF.BlockShape
    n_max: int
    c_pad: int
    tuning: AttnBwdTuning
    path: str
    path_note: str
    mutation: str
    source: str
    sha256: str
    kernels: dict
    compile_s: float = 0.0
    pipeline: dict = dataclasses.field(default_factory=dict)


def generate(shape, run, t, path=None, mut=None):
    """-> (source, {name: KernelInfo}): '#pragma METAL fp contract' + the NNX_ constant block (gen's global constants and
    calling convention + these instances' constants) + the kernel instances."""
    mut = mut or {}
    if path is None:
        path, why = t.choose_path(shape, run)
        if path is None:
            raise ValueError(why)
    ks = kernel_set(shape, run, t, path, mut)
    consts = gen._constants(shape, run.n_max, None, ks)
    lines = [f"// nnx_tfm Metal attention backward, generated by nnx_tfm/metal/attn_bwd.py ({GEN_VERSION}); do not edit",
             "#include <metal_stdlib>", "using namespace metal;", f"#pragma METAL fp contract({DF.DEFAULTS['fp_contract']})",
             "// NNX_CONST_BEGIN"]
    lines += [c["line"] for c in consts]
    lines.append("// NNX_CONST_END")
    for k in ks:
        code, names = gen.instantiate(gen.template(k.template), k.prefix, k.name, k.flags)
        k.bindings = names
        if len(names) > hw.MAX_BINDINGS:
            raise ValueError(f"{k.name}: {len(names)} buffer bindings > {hw.MAX_BINDINGS}")
        lines.append(code.rstrip("\n"))
    src = "\n".join(lines) + "\n"
    return src, {k.name: k for k in ks}


# ================================================================ plan / library caches (pattern of plan.py)
_LIBS = {}
_PLANS = {}
_LOCK = threading.RLock()


def plan(shape, run, t, mutation_flags=None, mutation=""):
    """(AttnBwdPlan, None) or (None, reason). Cached by (shape compile part, n_max, pad8(C), AttnBwdTuning, mutation)."""
    mut = mutation_flags or {}
    path, why = t.choose_path(shape, run)
    if path is None:
        return None, why
    body = json.dumps({"shape": shape.compile_key(), "n_max": run.n_max, "c_pad": run.Cp, "tuning": t.to_flat(),
                       "mutation": mutation, "path": path, "gen": GEN_VERSION}, sort_keys=True, separators=(",", ":"))
    key = "nnxab1|" + hashlib.sha256(body.encode()).hexdigest()[:LM.KEY_HASH_CHARS]
    e = _PLANS.get(key)
    if e is None:
        src, ks = generate(shape, run, t, path, mut)
        e = AttnBwdPlan(key=key, shape=shape, n_max=run.n_max, c_pad=run.Cp, tuning=t, path=path, path_note=why,
                        mutation=mutation, source=src, sha256=hashlib.sha256(src.encode()).hexdigest(), kernels=ks)
        with _LOCK:
            _PLANS.setdefault(key, e)
            e = _PLANS[key]
    return e, None


def library(e):
    """The compiled library of a plan (cached by source sha256; compiled lazily, thread-safe), and its pipeline properties."""
    lib = _LIBS.get(e.sha256)
    if lib is None:
        with _LOCK:
            lib = _LIBS.get(e.sha256)
            if lib is None:
                t0 = time.perf_counter()
                lib = torch.mps.compile_shader(e.source)
                e.compile_s = time.perf_counter() - t0
                _LIBS[e.sha256] = lib
    if not e.pipeline:
        for name, k in e.kernels.items():
            kk = getattr(lib, name)
            e.pipeline[name] = {"max_threads_per_threadgroup": int(kk.max_threads_per_threadgroup),
                                "thread_execution_width": int(kk.thread_execution_width),
                                "static_thread_group_memory_length": int(kk.static_thread_group_memory_length),
                                "formula_bytes": CF._arrays_bytes(k.tg_arrays), "threads": k.threads,
                                "bindings": len(k.bindings)}
    return lib


def _rp(run, nqb=ZERO):
    vals = {"N": run.N, "SEGA": run.N, "GA": ZERO, "KV": int(bool(run.kv_only)), "B": run.B, "C": run.C, "K": run.K,
            "ROFF": ZERO, "NQB": nqb}
    return [vals.get(n, ZERO) for n in gen.RP_NAMES]      # names other kernels add (gen.RP_NAMES grows): 0


def info(shape, run, tuning=None, debug=None):
    """CPU only: the chosen path, its note, the resolved AttnBwdTuning and the kernels' threads / threadgroup arrays."""
    t = resolve(shape, run, tuning)
    path, why = t.choose_path(shape, run)
    out = {"path": path, "path_note": why, "tuning": t.to_flat()}
    if path is not None:
        mut, _, _ = _debug(debug)
        out["kernels"] = {k.name: {"threads": k.threads, "tg_arrays": k.tg_arrays, "consts": k.consts}
                          for k in kernel_set(shape, run, t, path, mut)}
    return out


def dispatches(path):
    return ONE if path == "fast" else TWO


def check_inputs(qkv, lse, o, dO, shape, rs):
    """ValueError unless qkv [N, 3E], lse [rows, H], o / dO [rows, E] (rows = N, or B K when kv_only) are float32 on MPS."""
    N, E, H = rs.N, shape.E, shape.H
    rows = rs.N_c if rs.kv_only else N
    for nm, ten, want in (("qkv", qkv, (N, shape.n_qkv)), ("lse", lse, (rows, H)), ("o", o, (rows, E)), ("dO", dO, (rows, E))):
        if tuple(ten.shape) != want:
            raise ValueError(f"attention backward: {nm} has shape {tuple(ten.shape)}, expected {want}")
        if ten.dtype != torch.float32 or ten.device.type != "mps":
            raise ValueError(f"attention backward: {nm} must be float32 on mps ({ten.dtype}, {ten.device})")


def launch(call, kernels, path, qkv, lse, o, dO, shape, rs, dqkv, rp_of=None, nan_fill=False):
    """Dispatch the attention backward's kernels of one source (fast: nnx_bwd_attn; tiled: PHA then PHB) into dqkv.
    call(kernel_name, args {binding: tensor / list}, threads, group, out) dispatches one kernel (AttnBwdPlan's library here;
    ops._Disp in the block backward). kernels: {name: gen.KernelInfo}. rp_of(nqb) -> the runtime-parameter list (default _rp).
    nan_fill (debug.nan_fill; fix round 2, recheck R3): the streaming path's scratch buffer dbuf (D, then 1 / Z) is NaN-filled
    instead of torch.empty, like every other backward buffer (ops._alloc), so a skipped store shows as NaN."""
    rp_of = rp_of or (lambda nqb: _rp(rs, nqb))
    H = shape.H
    rows = rs.N_c if rs.kv_only else rs.N
    if path == "fast":
        k = kernels[K_FAST]
        gx, gy = CF.cdiv(rs.B, k.consts["S"]), CF.cdiv(H, k.consts["HG"])
        args = {"qkv": qkv, "lse": lse, "o": o, "dout": dO, "dqkv": dqkv, "rp": rp_of(ZERO)}
        call(k.name, args, [gx * k.threads, gy], [k.threads, ONE], dqkv)
        return
    if nan_fill:
        dbuf = torch.full((TWO * rows, H), float("nan"), device=qkv.device, dtype=qkv.dtype)     # D, then 1 / Z
    else:
        dbuf = torch.empty((TWO * rows, H), device=qkv.device, dtype=qkv.dtype)     # D, then 1 / Z
    ka, kb = kernels[K_STREAM_A], kernels[K_STREAM_B]
    nq = rs.K if rs.kv_only else rs.n
    nqb = CF.cdiv(nq, ka.consts["QB"])
    args = {"qkv": qkv, "lse": lse, "o": o, "dout": dO, "dbuf": dbuf, "dqkv": dqkv, "rp": rp_of(nqb)}
    call(ka.name, args, [rs.B * nqb * ka.threads, CF.cdiv(H, ka.consts["HS"])], [ka.threads, ONE], dbuf)
    nkb = CF.cdiv(rs.C, kb.consts["KG"])
    args["rp"] = rp_of(nkb)
    call(kb.name, args, [rs.B * nkb * kb.threads, CF.cdiv(H, kb.consts["HS"])], [kb.threads, ONE], dqkv)


def run(qkv, lse, o, dO, shape, run, tuning=None, debug=None):
    """dqkv [N, 3E] of the ctx-full attention with candidates (module doc), from this module's own library (the standalone
    entry: unit tests, benchmarks; the block backward dispatches the same kernels from the block's source, ops.attn_backward).
    Raises ValueError on bad shapes / a Tuning that does not fit, RuntimeError when the source does not compile."""
    rs = run
    t = resolve(shape, rs, tuning)
    mut, mname, nan_fill = _debug(debug)
    e, why = plan(shape, rs, t, mut, mname)
    if e is None:
        raise ValueError(f"nnx_tfm metal attention backward: {why}")
    if rs.C > e.c_pad or rs.n > e.n_max:
        raise ValueError(f"attention backward: C = {rs.C}, C + K = {rs.n} outside the plan (pad8(C) {e.c_pad}, n_max {e.n_max})")
    check_inputs(qkv, lse, o, dO, shape, rs)
    qkv, lse, o, dO = (x.contiguous() for x in (qkv, lse, o, dO))
    if nan_fill:
        dqkv = torch.full((rs.N, shape.n_qkv), float("nan"), device=qkv.device, dtype=qkv.dtype)
    else:
        dqkv = torch.empty((rs.N, shape.n_qkv), device=qkv.device, dtype=qkv.dtype)
    lib = library(e)

    def call(kname, args, threads, group, out):
        k = e.kernels[kname]
        getattr(lib, kname)(*[args[nm] for nm in k.bindings], threads=threads, group_size=group)
    launch(call, e.kernels, e.path, qkv, lse, o, dO, shape, rs, dqkv, nan_fill=nan_fill)
    return dqkv


# ================================================================ a torch float32 implementation of the same math
def torch_dqkv(qkv, lse, o, dO, shape, run, renorm=DEFAULTS["renorm"], dsum=DEFAULTS["dsum"]):
    """dqkv by the same formulas in torch (any device / dtype): D = sum dO O, P = exp(s - lse) (renorm: / its row sum),
    dS = P (dO V^T - D),
    dQ = scale dS K, dK = scale dS^T Q, dV = P^T dO, with the ctx-full mask (§4.3) and kv_only (§4.6). Used as a test baseline
    (in Metal's formulation; a debugging stand-in for the kernels)."""
    B, C, K, kvo = run.B, run.C, run.K, run.kv_only
    H, dh, E = shape.H, shape.dh, shape.E
    BC = B * C
    sc = shape.scale if qkv.dtype == torch.float32 else ONE / float(dh) ** (ONE / TWO)
    q, k, v = qkv.split(E, dim=-ONE)

    def hd(t, n_):
        return t.reshape(B, n_, H, dh).transpose(ONE, TWO)

    def un(t):
        return t.transpose(ONE, TWO).reshape(-ONE, E)

    qc, kc, vc = hd(q[:BC], C), hd(k[:BC], C), hd(v[:BC], C)
    qk, kk, vk = hd(q[BC:], K), hd(k[BC:], K), hd(v[BC:], K)
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    dkc, dvc = torch.zeros_like(kc), torch.zeros_like(vc)
    if not kvo:
        g, oo = hd(dO[:BC], C), hd(o[:BC], C)
        Dd = (g * oo).sum(-ONE)
        lq = lse[:BC].reshape(B, C, H).transpose(ONE, TWO)
        s = (qc @ kc.transpose(-ONE, -TWO)) * sc
        p = torch.exp(s - lq[..., None])
        if renorm:
            p = p / p.sum(-ONE, keepdim=True)
        dp = g @ vc.transpose(-ONE, -TWO)
        if dsum == "p":
            Dd = (p * dp).sum(-ONE)
        ds = p * (dp - Dd[..., None])
        dq[:BC] = un((ds @ kc) * sc)
        dkc = dkc + (ds.transpose(-ONE, -TWO) @ qc) * sc
        dvc = dvc + p.transpose(-ONE, -TWO) @ g
    if K > ZERO:
        off = ZERO if kvo else BC
        g, oo = hd(dO[off:], K), hd(o[off:], K)
        Dd = (g * oo).sum(-ONE)
        lq = lse[off:].reshape(B, K, H).transpose(ONE, TWO)
        s = (qk @ kc.transpose(-ONE, -TWO)) * sc
        p = torch.exp(s - lq[..., None])
        s_self = (qk * kk).sum(-ONE) * sc
        p_self = torch.exp(s_self - lq)
        if renorm:
            z = p.sum(-ONE) + p_self
            p, p_self = p / z[..., None], p_self / z
        dp = g @ vc.transpose(-ONE, -TWO)
        dp_self = (g * vk).sum(-ONE)
        if dsum == "p":
            Dd = (p * dp).sum(-ONE) + p_self * dp_self
        ds = p * (dp - Dd[..., None])
        ds_self = p_self * (dp_self - Dd)
        dq[BC:] = un((ds @ kc + ds_self[..., None] * kk) * sc)
        dk[BC:] = un(ds_self[..., None] * qk * sc)
        dv[BC:] = un(p_self[..., None] * g)
        dkc = dkc + (ds.transpose(-ONE, -TWO) @ qk) * sc
        dvc = dvc + p.transpose(-ONE, -TWO) @ g
    dk[:BC] = un(dkc)
    dv[:BC] = un(dvc)
    return torch.cat([dq, dk, dv], dim=-ONE)
