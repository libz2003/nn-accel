"""Configuration objects of the Metal block (DESIGN-metal.md §3): BlockShape (structure), RunShape (B, C, K, n_max, kv_only) and
Tuning (every tunable value), all frozen, hashable and JSON-serialisable; the §3.3 threadgroup-usage formulas, the binding budget,
path selection and Tuning.default_for.

No numbers live here (§3 rule, T15a): hardware constants come from hw.py, defaults and grids from defaults.py, hard limits from
limits.py, the DESIGN.md §2.2 ranges from spec/schema.json.
"""

import dataclasses
import json
import math
import struct
from dataclasses import dataclass, field, fields

from .. import spec as S
from . import defaults as DF
from . import hw
from . import limits as LM

ZERO, ONE, TWO = 0, 1, 2


def pad(x, m=hw.MMA):
    """pad8(x) = ceil(x / 8) * 8 (or to a multiple of m)."""
    return -(-x // m) * m


def cdiv(a, b):
    return -(-a // b)


def f32(v):
    """The float32 value of a Python float (as a Python float)."""
    return struct.unpack("<f", struct.pack("<f", v))[ZERO]


def _schema_range(kind_fields, path):
    fs = kind_fields
    f = None
    for k in path.split("."):
        f = next(x for x in fs if x["key"] == k)
        fs = f.get("fields", [])
    return f


_TF = S.SCHEMA["tfm"]["fields"]
RANGE = {
    "d": _schema_range(_TF, "d")["max"],
    "heads": _schema_range(_TF, "attention.heads")["max"],
    "headDim": _schema_range(_TF, "attention.headDim")["max"],
    "hidden": _schema_range(_TF, "ffn.hidden")["max"],
    "headsTimesHeadDim": S.LIM["headsTimesHeadDim"],
    "ctx": _schema_range(_TF, "tokens.ctx")["maxItems"],
}
EPS_DEFAULT = _schema_range(_TF, "norm.eps")["default"]
FFN_KINDS = tuple(S.FFN_KINDS)
# step 2b (RMSNorm, decisions S2B-1 (1)): the block's norm kind (one kind for LN1, LN2 and the model's final norm) and the
# per-kind default of its bias switch; layernorm (spec v1, today's kernels) is the default and always has its bias
NORM_KINDS = ("layernorm", "rmsnorm")
NORM_BIAS_DEFAULT = {"layernorm": True, "rmsnorm": False}
# debug.mutation names that exist for one norm kind only (S2B-3 A6): validate refuses them under the other kind; gen.MUTATIONS
# maps them to their template flags (the RMS flags occur only inside the templates' RMS branches)
NORM_LN_ONLY_MUTATIONS = ("var_unbiased", "no_eps", "var_e_x2", "var_d_minus_1", "naive_var", "ln_bwd_no_mean_gx",
                          "ln_bwd_no_mean_g", "ln_onload_cancel")
NORM_RMS_MUTATIONS = ("rms_sub_mean", "rms_d_minus_1", "rms_no_eps", "rms_eps_outside", "rms_bias_dropped", "rms_bias_added",
                      "rms_bwd_mean_g", "rms_bwd_no_mean_gxh", "rms_onload_no_gain")
NORM_RMS_BIAS_ON_MUTATIONS = ("rms_bias_dropped",)      # acts only with norm_bias on
NORM_RMS_BIAS_OFF_MUTATIONS = ("rms_bias_added",)       # acts only with norm_bias off


def _norm_trim(d):
    """Step 2b (S2B-1 (1)): a BlockShape dict without norm / norm_bias where they hold their kind's default, so a default shape
    gives today's dict (and with it today's compile_key, plan keys and model tokens)."""
    kind = d["norm"]
    if kind in NORM_BIAS_DEFAULT and d["norm_bias"] is NORM_BIAS_DEFAULT[kind]:
        del d["norm_bias"]
    if kind == NORM_KINDS[ZERO]:
        del d["norm"]
    return d


# ================================================================ BlockShape
@dataclass(frozen=True)
class BlockShape:
    """Structure of one transformer block (§3.1): compile-time except eps (a runtime float32 scalar)."""
    d: int
    H: int
    dh: int
    h: int
    ffn: str = "qswiglu"
    attn_bias: bool = True
    ffn_bias: bool = True
    eps: float = EPS_DEFAULT
    norm: str = NORM_KINDS[ZERO]        # step 2b: "layernorm" (the default) or "rmsnorm" (S2B-1 (1))
    norm_bias: bool = None              # step 2b: None = the kind's default (NORM_BIAS_DEFAULT), resolved by __post_init__

    def __post_init__(self):
        """Step 2b: the canonical form (S2B-1 (1)): norm_bias None -> its kind's default (an unknown kind keeps None; validate
        refuses it)."""
        if self.norm_bias is None and self.norm in NORM_BIAS_DEFAULT:
            object.__setattr__(self, "norm_bias", NORM_BIAS_DEFAULT[self.norm])

    # derived
    @property
    def E(self):
        return self.H * self.dh

    @property
    def g(self):
        return S.ffn_gate(self.ffn)

    @property
    def F1(self):
        return self.g * self.h

    @property
    def gated(self):
        return self.g == TWO

    @property
    def scale(self):
        """1 / sqrt(dh) as float32."""
        return f32(ONE / math.sqrt(self.dh))

    @property
    def dp(self):
        return pad(self.d)

    @property
    def Ep(self):
        return pad(self.E)

    @property
    def hp(self):
        return pad(self.h)

    @property
    def n_qkv(self):
        return hw.N_QKV * self.E

    @classmethod
    def from_model(cls, model):
        return cls(d=model.d, H=model.H, dh=model.dh, h=model.h, ffn=model.ffn_kind,
                   attn_bias=bool(model.config["attention"]["bias"]), ffn_bias=bool(model.config["ffn"]["bias"]),
                   eps=float(model.eps), norm=model.norm, norm_bias=model.norm_bias)

    def to_dict(self):
        return _norm_trim(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d):
        return cls(**d)

    def compile_key(self):
        """The compile-time part (eps excluded: it is a runtime scalar)."""
        d = self.to_dict()
        del d["eps"]
        return d

    def validate(self):
        """None if this structure is in the DESIGN.md §2.2 ranges, else a reason string."""
        for nm, v, lo, hi in (("d", self.d, ONE, RANGE["d"]), ("heads", self.H, ONE, RANGE["heads"]),
                              ("headDim", self.dh, ONE, RANGE["headDim"]), ("ffn.hidden", self.h, ONE, RANGE["hidden"])):
            if not isinstance(v, int) or isinstance(v, bool) or v < lo or v > hi:
                return f"limits: {nm} = {v!r} outside [{lo}, {hi}] (DESIGN.md §2.2)"
        if self.E > RANGE["headsTimesHeadDim"]:
            return f"limits: heads * headDim = {self.E} > {RANGE['headsTimesHeadDim']} (DESIGN.md §2.2)"
        if self.ffn not in FFN_KINDS:
            return f"ffn kind {self.ffn!r} not one of {FFN_KINDS}"
        if not (self.eps > ZERO and math.isfinite(self.eps)):
            return f"eps = {self.eps!r} must be a positive finite number"
        if self.norm not in NORM_KINDS:
            return f"norm kind {self.norm!r} not one of {NORM_KINDS}"
        if not isinstance(self.norm_bias, bool):
            return f"norm_bias = {self.norm_bias!r} must be a bool (None: the kind's default)"
        if self.norm == NORM_KINDS[ZERO] and not self.norm_bias:
            return "norm: layernorm without bias is not built (step 2b, S2B-1 (1))"
        return None


def is_rms(shape):
    """Step 2b: the block's norm is RMSNorm (shape: a BlockShape, or any object with norm / norm_bias, e.g. a TfmModel)."""
    return shape.norm == NORM_KINDS[ONE]


def rms_no_bias(shape):
    """Step 2b (S2B-1 (5)): RMSNorm without bias: no kernel binds lnb; the op takes 0-element ln1_b / ln2_b and returns 0-element
    bias gradients."""
    return is_rms(shape) and not shape.norm_bias


def norm_mutation_reason(shape, tun):
    """Step 2b (S2B-3 A6): None, or why tuning.debug.mutation does not exist for this norm kind / bias."""
    m = tun.debug.mutation
    if not m:
        return None
    if is_rms(shape):
        if m in NORM_LN_ONLY_MUTATIONS:
            return f"debug.mutation {m!r} is a LayerNorm mutation; norm = {shape.norm!r}"
        if m in NORM_RMS_BIAS_ON_MUTATIONS and not shape.norm_bias:
            return f"debug.mutation {m!r} needs norm_bias on"
        if m in NORM_RMS_BIAS_OFF_MUTATIONS and shape.norm_bias:
            return f"debug.mutation {m!r} needs norm_bias off"
        return None
    if m in NORM_RMS_MUTATIONS:
        return f"debug.mutation {m!r} is an RMSNorm mutation; norm = {shape.norm!r}"
    return None


# ================================================================ RunShape
@dataclass(frozen=True)
class RunShape:
    """B, C, K are runtime values (§3.1); n_max is compile-time (threadgroup arrays are sized by it; default pad8(C + K))."""
    B: int
    C: int
    K: int = ZERO
    n_max: int = ZERO       # 0 = pad8(C + K)
    kv_only: bool = False

    def __post_init__(self):
        if not self.n_max:
            object.__setattr__(self, "n_max", pad(self.C + self.K))

    @property
    def n(self):
        return self.C + self.K

    @property
    def N(self):
        return self.B * self.n

    @property
    def N_c(self):
        return self.B * self.K

    @property
    def Cp(self):
        return pad(self.C)

    @property
    def np(self):
        return pad(self.n)

    def to_dict(self):
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)

    def validate(self):
        for nm, v, lo in (("B", self.B, ONE), ("C", self.C, ONE), ("K", self.K, ZERO)):
            if not isinstance(v, int) or isinstance(v, bool) or v < lo:
                return f"run shape: {nm} = {v!r} must be an int >= {lo}"
        if self.C > RANGE["ctx"]:
            return f"limits: C = {self.C} > {RANGE['ctx']} context tokens (DESIGN.md §2.2)"
        if self.n > self.n_max:
            return f"run shape: C + K = {self.n} > n_max = {self.n_max}"
        if self.kv_only and self.K == ZERO:
            return "run shape: kv_only needs K > 0"
        return None


# ================================================================ Tuning
def _fieldnames(cls):
    return tuple(f.name for f in fields(cls))


@dataclass(frozen=True)
class RowTiles:
    rows: int
    cols: int
    kc: int
    sg: int
    stage_w: bool


@dataclass(frozen=True)
class LnMm(RowTiles):
    col_split: int = ONE
    reg_form: bool = DF.DEFAULTS["ln_mm.reg_form"]
    reg_tiles: int = DF.DEFAULTS["ln_mm.reg_tiles"]


@dataclass(frozen=True)
class Ffn(RowTiles):
    fuse_ff2: bool = True
    reg_form: bool = DF.DEFAULTS["ffn.reg_form"]
    reg_tiles: int = DF.DEFAULTS["ffn.reg_tiles"]


@dataclass(frozen=True)
class Ff2(RowTiles):
    reg_form: bool = DF.DEFAULTS["ff2.reg_form"]
    reg_tiles: int = DF.DEFAULTS["ff2.reg_tiles"]


@dataclass(frozen=True)
class BwdRows(RowTiles):
    """G1 / G3 (bwd_ffn / bwd_qkv) register forms (step 2): RowTiles + the fragment budget and the partial-sum mode."""
    reg_tiles: int = DF.DEFAULTS["bwd_ffn.reg_tiles"]
    psum_tg: bool = DF.DEFAULTS["bwd_ffn.psum_tg"]


@dataclass(frozen=True)
class BwdMm:
    """The tiled backward path's register-form matmul (template bwd_mm, step 2)."""
    rows: int
    cols: int
    sg: int
    reg_tiles: int


@dataclass(frozen=True)
class Wgrad:
    """The grouped weight-gradient kernel (step 2, §5.2; template wgrad.metal.in). rows: rows per segment (at least; more when
    the segment count would exceed the cap, wgrad_segmax); tile_o x tile_i: output tile per threadgroup; sg simdgroups as a
    ksplit x (o x i) grid (k slices added by a pairwise tree in threadgroup memory); acc: accumulator-tile budget per simdgroup;
    ln_on_load / hid_on_load: with save.ln_out / save.hid = recompute, x~ / hid computed while loading the B operand (False: G1 /
    G3 write them, as in mm mode); bias: "ones" = the bias gradients from a ones column of B, "psum" = from G1 / G3's partial
    sums (colsum); segs / part_mb: the segment-count cap (and the partial-buffer budget in MiB); red_threads: threads per
    threadgroup of the reduction dispatch; mode: mm (torch.mm, the reference arm) | kernel."""
    rows: int
    tile_o: int
    tile_i: int
    sg: int
    acc: int
    ln_on_load: bool
    mode: str
    ksplit: int = DF.DEFAULTS["wgrad.ksplit"]
    hid_on_load: bool = DF.DEFAULTS["wgrad.hid_on_load"]
    bias: str = DF.DEFAULTS["wgrad.bias"]
    segs: int = DF.DEFAULTS["wgrad.segs"]
    part_mb: int = DF.DEFAULTS["wgrad.part_mb"]
    red_threads: int = DF.DEFAULTS["wgrad.red_threads"]


@dataclass(frozen=True)
class Attn:
    samples: int
    heads: int
    regs: int
    lanes: int
    acc: str


@dataclass(frozen=True)
class AttnStream:
    kblock: int
    qblock: int
    heads: int


@dataclass(frozen=True)
class BwdAttn:
    """The attention backward (step 2; attn_bwd.AttnBwdTuning.from_tuning maps these 1:1, plus path / tg_mem_bytes from the
    Tuning)."""
    samples: int
    heads: int
    lanes: int
    regs: int
    stage: str
    renorm: bool
    dsum: str
    sum_block: int
    stream_qblock: int
    stream_kblock: int
    stream_kgroup: int
    stream_qstage: int
    stream_heads: int
    stream_stage: bool
    stream_acc: str


@dataclass(frozen=True)
class RowsSg:
    rows: int
    sg: int


@dataclass(frozen=True)
class Colsum:
    chunk: int
    threads: int
    mode: str


@dataclass(frozen=True)
class Save:
    ln_out: str
    hid: str
    attn: str


@dataclass(frozen=True)
class Debug:
    nan_fill: bool
    mutation: str
    dhid: bool
    stub: bool


_GROUPS = {"ln_mm": LnMm, "ffn": Ffn, "ff2": Ff2, "bwd_ffn": BwdRows, "bwd_qkv": BwdRows, "mm_rows": RowTiles,
           "bwd_mm": BwdMm,
           "wgrad": Wgrad, "attn": Attn, "attn_stream": AttnStream, "bwd_attn": BwdAttn, "row_stats": RowsSg, "ln_bwd": RowsSg,
           "colsum": Colsum, "save": Save, "debug": Debug}
_SCALARS = ("path", "path_by_kernel", "fp_contract", "tg_mem_bytes", "acc_max", "frag_store")


def _group_default(name):
    cls = _GROUPS[name]
    return cls(**{f: DF.DEFAULTS[f"{name}.{f}"] for f in _fieldnames(cls)})


@dataclass(frozen=True)
class Tuning:
    """Every tunable value (§3.2), compile-time. Field access: t.ln_mm.rows; flat names: "ln_mm.rows". Frozen and hashable
    (path_by_kernel is stored as a sorted tuple of (kernel, path) pairs; to_flat() gives it back as a dict)."""
    ln_mm: LnMm = field(default_factory=lambda: _group_default("ln_mm"))
    ffn: Ffn = field(default_factory=lambda: _group_default("ffn"))
    ff2: Ff2 = field(default_factory=lambda: _group_default("ff2"))
    bwd_ffn: BwdRows = field(default_factory=lambda: _group_default("bwd_ffn"))
    bwd_qkv: BwdRows = field(default_factory=lambda: _group_default("bwd_qkv"))
    mm_rows: RowTiles = field(default_factory=lambda: _group_default("mm_rows"))
    bwd_mm: BwdMm = field(default_factory=lambda: _group_default("bwd_mm"))
    wgrad: Wgrad = field(default_factory=lambda: _group_default("wgrad"))
    attn: Attn = field(default_factory=lambda: _group_default("attn"))
    attn_stream: AttnStream = field(default_factory=lambda: _group_default("attn_stream"))
    bwd_attn: BwdAttn = field(default_factory=lambda: _group_default("bwd_attn"))
    path: str = DF.DEFAULTS["path"]
    path_by_kernel: tuple = ()
    row_stats: RowsSg = field(default_factory=lambda: _group_default("row_stats"))
    ln_bwd: RowsSg = field(default_factory=lambda: _group_default("ln_bwd"))
    colsum: Colsum = field(default_factory=lambda: _group_default("colsum"))
    save: Save = field(default_factory=lambda: _group_default("save"))
    fp_contract: str = DF.DEFAULTS["fp_contract"]
    tg_mem_bytes: int = DF.DEFAULTS["tg_mem_bytes"]
    acc_max: int = DF.DEFAULTS["acc_max"]
    frag_store: str = DF.DEFAULTS["frag_store"]
    debug: Debug = field(default_factory=lambda: _group_default("debug"))
    # step 3 (runs/metal-tfm/step3/decisions.md S3-1 (3), (7)): the blocked sum of the tiled path's matrix multiplies (BLOCK_FIELDS):
    # mm_block "auto" | 0 | a multiple of 8, mm_block_thr = K_thr, mm_block_auto = b_auto; defaults in limits.py. Not in
    # field_names(); in to_flat() / to_dict() only when not at the default, so plan keys and Tuning hashes stay as they were.
    mm_block: object = LM.MM_BLOCK_DEFAULT
    mm_block_thr: int = LM.MM_BLOCK_THR_DEFAULT
    mm_block_auto: int = LM.MM_BLOCK_AUTO_DEFAULT

    def to_dict(self):
        """Step 3 (S3-1 (7)): dataclasses.asdict(self) without the BLOCK_FIELDS that hold their defaults (the fields' key order;
        at the defaults the dictionary the tests read through dataclasses.asdict before step 3)."""
        d = dataclasses.asdict(self)
        shown = block_flat(self)
        for n in BLOCK_FIELDS:
            if n not in shown:
                del d[n]
        return d

    def __post_init__(self):
        pbk = self.path_by_kernel
        if isinstance(pbk, dict):
            pbk = tuple(sorted(pbk.items()))
        object.__setattr__(self, "path_by_kernel", tuple(tuple(p) for p in pbk))

    # ---- flat dotted names
    @staticmethod
    def field_names():
        """Every flat field name, in a fixed order."""
        out = []
        for f in fields(Tuning):
            if f.name in BLOCK_FIELDS:       # step 3 (S3-1 (7), S3-8 C0-8): never a flat field name; to_flat shows them when set
                continue
            if f.name in _GROUPS:
                out += [f"{f.name}.{g}" for g in _fieldnames(_GROUPS[f.name])]
            else:
                out.append(f.name)
        return tuple(out)

    def get(self, name):
        if "." in name:
            grp, f = name.split(".", ONE)
            return getattr(getattr(self, grp), f)
        v = getattr(self, name)
        return dict(v) if name == "path_by_kernel" else v

    def to_flat(self):
        return {**{n: self.get(n) for n in Tuning.field_names()}, **block_flat(self)}

    def to_json(self):
        return json.dumps(self.to_flat(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_flat(cls, flat, base=None):
        """A Tuning from a flat {"ln_mm.rows": 16, ...} or nested {"ln_mm": {"rows": 16}} dict, on top of base (default: the
        P defaults). Unknown names raise ValueError."""
        base = base if base is not None else cls()
        flat = _flatten(flat)
        known = set(cls.field_names())
        known |= set(BLOCK_FIELDS)               # step 3 (S3-1 (7)): settable by name, though not in field_names()
        bad = sorted(set(flat) - known)
        if bad:
            raise ValueError(f"unknown Tuning field(s) {bad}; known: {sorted(known)}")
        groups = {}
        top = {}
        for k, v in flat.items():
            if "." in k:
                g, f = k.split(".", ONE)
                groups.setdefault(g, {})[f] = v
            else:
                top[k] = v
        kw = {}
        for g, upd in groups.items():
            kw[g] = dataclasses.replace(getattr(base, g), **upd)
        kw.update(top)
        return dataclasses.replace(base, **kw)

    def override(self, over):
        """A copy with the given fields changed (dict, JSON text, or Tuning: a Tuning replaces everything)."""
        if over is None:
            return self
        if isinstance(over, Tuning):
            return over
        if isinstance(over, (str, bytes)):
            over = json.loads(over)
        return Tuning.from_flat(over, base=self)

    @classmethod
    def from_json(cls, text):
        return cls.from_flat(json.loads(text))

    # ---- validation (no device needed)
    def check_values(self):
        """None, or the reason why a field value is illegal (independent of the shape)."""
        flat = self.to_flat()
        for k, ch in DF.CHOICES.items():
            if flat[k] not in ch:
                return f"tuning: {k} = {flat[k]!r} not one of {ch}"
        for k, v in flat.items():
            if k in BLOCK_FIELDS:                # step 3: not in defaults.py's table; checked by block_values_reason below
                continue
            if k in DF.CHOICES or k in ("path_by_kernel", "debug.mutation"):
                continue
            if isinstance(DF.DEFAULTS[k], bool):
                if not isinstance(v, bool):
                    return f"tuning: {k} = {v!r} must be a bool"
            elif isinstance(DF.DEFAULTS[k], int):
                if not isinstance(v, int) or isinstance(v, bool):
                    return f"tuning: {k} = {v!r} must be an int"
        for kern, p in self.path_by_kernel:
            if kern not in DF.PATH_KERNELS or p not in DF.PATH_VALUES:
                return f"tuning: path_by_kernel {kern!r}: {p!r} (kernels {DF.PATH_KERNELS}, paths {DF.PATH_VALUES})"
        for pre in DF.ROW_KERNELS:
            t = getattr(self, pre)
            for nm in ("rows", "cols", "kc"):
                v = getattr(t, nm)
                if v < hw.MMA or v % hw.MMA:
                    return f"tuning: {pre}.{nm} = {v} must be a multiple of {hw.MMA}, >= {hw.MMA}"
            if t.rows > LM.ROW_TILE_MAX:
                return f"tuning: {pre}.rows = {t.rows} > {LM.ROW_TILE_MAX}"
            if not ONE <= t.sg <= hw.MAX_SG:
                return f"tuning: {pre}.sg = {t.sg} outside 1..{hw.MAX_SG}"
        if self.ln_mm.col_split < ONE:
            return f"tuning: ln_mm.col_split = {self.ln_mm.col_split} must be >= 1"
        for pre in ("row_stats", "ln_bwd"):
            t = getattr(self, pre)
            if t.rows < hw.MMA or t.rows % hw.MMA:
                return f"tuning: {pre}.rows = {t.rows} must be a multiple of {hw.MMA}"
            if not ONE <= t.sg <= hw.MAX_SG:
                return f"tuning: {pre}.sg = {t.sg} outside 1..{hw.MAX_SG}"
        if not ONE <= self.acc_max <= LM.ACC_MAX_HARD:
            return f"tuning: acc_max = {self.acc_max} outside 1..{LM.ACC_MAX_HARD} (limits.py)"
        if not ONE <= self.tg_mem_bytes <= hw.TG_MEM_BYTES:
            return f"tuning: tg_mem_bytes = {self.tg_mem_bytes} outside 1..{hw.TG_MEM_BYTES} (hw.py)"
        t = self.attn
        if t.samples < ONE or t.heads < ONE or t.regs < TWO * TWO:
            return f"tuning: attn samples / heads must be >= 1, regs >= {TWO * TWO}"
        if t.lanes and (t.lanes > LM.ATTN_LANES_MAX or t.lanes & (t.lanes - ONE)):
            return f"tuning: attn.lanes = {t.lanes} must be 0 (auto) or a power of two <= {LM.ATTN_LANES_MAX}"
        why = bwd_attn_tuning(self).check_values()      # step 2: the attention backward's own checks (attn_bwd.py)
        if why:
            return f"tuning: {why}"
        st = self.attn_stream
        if st.kblock % hw.MMA or st.qblock % hw.MMA or st.kblock < hw.MMA or st.qblock < hw.MMA or st.heads < ONE:
            return "tuning: attn_stream.kblock / qblock must be multiples of 8, heads >= 1"
        bm = self.bwd_mm
        if bm.rows < hw.MMA or bm.rows % hw.MMA or bm.cols < hw.MMA or bm.cols % hw.MMA or bm.rows > LM.ROW_TILE_MAX:
            return f"tuning: bwd_mm.rows / cols must be multiples of {hw.MMA} (rows <= {LM.ROW_TILE_MAX})"
        if not ONE <= bm.sg <= hw.MAX_SG or bm.reg_tiles < ONE:
            return f"tuning: bwd_mm.sg outside 1..{hw.MAX_SG} or bwd_mm.reg_tiles < 1"
        for pre in DF.BWD_ROW_KERNELS:
            if getattr(self, pre).reg_tiles < ONE:
                return f"tuning: {pre}.reg_tiles must be >= 1"
        cs = self.colsum
        if cs.chunk < ONE or cs.threads % hw.SIMD or not hw.SIMD <= cs.threads <= hw.MAX_THREADS:
            return f"tuning: colsum.chunk >= 1, colsum.threads a multiple of {hw.SIMD} <= {hw.MAX_THREADS}"
        w = self.wgrad
        if w.acc < ONE or w.acc > LM.ACC_MAX_TUNER or w.rows < hw.MMA or w.rows % hw.MMA or w.tile_o % hw.MMA \
                or w.tile_i % hw.MMA or w.tile_o < hw.MMA or w.tile_i < hw.MMA or not ONE <= w.sg <= hw.MAX_SG:
            return (f"tuning: wgrad fields out of range (acc 1..{LM.ACC_MAX_TUNER}, rows / tile_o / tile_i multiples of "
                    f"{hw.MMA}, sg 1..{hw.MAX_SG})")
        if w.ksplit < ONE or w.sg % w.ksplit or w.segs < ONE or w.part_mb < ONE or w.red_threads % hw.SIMD \
                or not hw.SIMD <= w.red_threads <= hw.MAX_THREADS:
            return (f"tuning: wgrad.ksplit must divide wgrad.sg, segs / part_mb >= 1, red_threads a multiple of {hw.SIMD} "
                    f"<= {hw.MAX_THREADS}")
        for pre in ("ffn", "ln_mm", "ff2"):
            if getattr(self, pre).reg_tiles < ONE:
                return f"tuning: {pre}.reg_tiles = {getattr(self, pre).reg_tiles} must be >= 1"
        if self.frag_store not in DF.CHOICES["frag_store"]:
            return f"tuning: frag_store = {self.frag_store!r} not one of {DF.CHOICES['frag_store']}"
        if not isinstance(self.debug.mutation, str):
            return "tuning: debug.mutation must be a string"
        why = block_values_reason(self)          # step 3 (S3-1 (3)): mm_block, mm_block_thr, mm_block_auto
        if why:
            return why
        return None

    def validate(self, shape, run):
        """§3.2 Tuning.validate(shape, run) -> (ok, reason): CPU only (no compile): field values, limits, per-kernel paths,
        threadgroup budgets and buffer bindings. Same answer as check(shape, run, self)[:2]."""
        ok, why, _ = check(shape, run, self)
        return ok, why

    # ---- defaults for a shape
    @classmethod
    def default_for(cls, shape, run=None, overrides=None):
        """The defaults (§3.2) adjusted to the shape: each row kernel keeps its default tiles if its fast path fits the budget,
        accumulator and thread limits, else shrinks M, then Nt, then kc (then sg so the simdgroups tile the block); F3 prefers
        the fused form only while its row tile keeps >= defaults.FUSE_MIN_ROWS rows (else the unfused F3 + F4); the attention
        groups shrink samples, then heads, to fit. attn.lanes / bwd_attn.lanes stay 0 (= auto: derived from the final regs
        wherever they are used, config.attn_lanes).
        overrides (dict / JSON text): applied FIRST; the fit helpers then adjust only the fields the caller did not set, under
        the caller's budgets (tg_mem_bytes, acc_max, regs). Derived (re-fitted) fields: <row kernel>.rows / cols / kc / sg,
        ffn.fuse_ff2, attn.samples / heads, bwd_attn.samples / heads, attn_stream.heads / qblock / kblock."""
        if isinstance(overrides, Tuning):
            return overrides
        if isinstance(overrides, (str, bytes)):
            overrides = json.loads(overrides)
        t = cls()
        fixed = frozenset()
        if overrides:
            flat = _flatten(overrides)
            t = cls.from_flat(flat, base=t)
            fixed = frozenset(flat)
        run = run or RunShape(B=ONE, C=ONE, K=ZERO)
        kw = {}
        for pre in DF.ROW_KERNELS:
            if pre in DF.BWD_ROW_KERNELS:
                kw[pre] = _fit_bwd(pre, getattr(t, pre), shape, run, t, fixed)
            else:
                kw[pre] = _fit_rows(pre, getattr(t, pre), shape, run, t, fixed)
        kw["bwd_mm"] = _fit_bwd_mm(t.bwd_mm, shape, run, t, fixed)
        kw["wgrad"] = _fit_wgrad(t.wgrad, shape, run, t, fixed)
        t = dataclasses.replace(t, **kw)
        t = dataclasses.replace(t, attn=_fit_attn(t.attn, shape, run, t, False, fixed))
        t = dataclasses.replace(t, bwd_attn=_fit_bwd_attn(t.bwd_attn, shape, run, t, fixed))
        t = dataclasses.replace(t, attn_stream=_fit_stream(t.attn_stream, shape, t, fixed))
        return t

    def sha256(self):
        import hashlib
        return hashlib.sha256(self.to_json().encode()).hexdigest()


def _flatten(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k in _GROUPS:
            out.update(_flatten(v, pre + k + "."))
        else:
            out[pre + k] = v
    return out


# ================================================================ §3.3 usage formulas (floats), accumulators, threads
def _arrays_bytes(arrays):
    """Bytes of threadgroup arrays as static_thread_group_memory_length counts them: each array rounded up to 16 B."""
    return sum(pad(n * hw.FLOAT_BYTES, hw.TG_ARRAY_ALIGN) for _, n in arrays if n > ZERO)


def lanes_for(dh, regs, per_dh):
    """Smallest power of two lanes with per_dh * ceil(dh / lanes) <= regs (F2: per_dh 2 (q, acc); G2: 4), capped at 32.
    Returns (lanes, fits_in_registers)."""
    lanes = ONE
    while lanes < LM.ATTN_LANES_MAX and per_dh * cdiv(dh, lanes) > regs:
        lanes *= TWO
    return lanes, per_dh * cdiv(dh, lanes) <= regs


def sg_grid(sg, tr, tc):
    """Simdgroups as an sgr x sgc grid over a tr x tc grid of 8x8 tiles: sgr = gcd(sg, tr), sgc = sg / sgr.
    Returns (sgr, sgc, ra, ca) or None when sgc does not divide tc."""
    sgr = math.gcd(sg, tr)
    sgc = sg // sgr
    if tc % sgc:
        return None
    return sgr, sgc, tr // sgr, tc // sgc


def kernel_arrays(kernel, shape, run, tun, inst=None):
    """The threadgroup arrays (name, floats) of a kernel's fast path (or of the tiled helpers), §3.3 / §3.4.
    kernel: ln_mm, attn_fwd, ffn, ff2, bwd_ffn, bwd_attn, bwd_qkv, mm_rows, row_stats, attn_stream.
    inst: for mm_rows, dict(g=1|2 (gate epilogue columns), ln_on_load=bool, stage_w=bool)."""
    s, r = shape, run
    mma_e = hw.MMA_ELEMS
    if kernel in ("ln_mm", "ffn", "ff2", "bwd_ffn", "bwd_qkv", "mm_rows"):
        t = getattr(tun, kernel)
        M, Nt, kc, sg, st = t.rows, t.cols, t.kc, t.sg, t.stage_w
    if kernel == "ln_mm" and t.reg_form:   # the register form (ln_mm_reg.metal.in) declares no threadgroup array
        return []
    if kernel == "ln_mm":   # train and infer variants alike: the LN reads mu / r back from st (so the array is always there)
        return [("xs", M * s.dp), ("ws", Nt * kc if st else ZERO), ("sc", sg * mma_e), ("st", TWO * M)]
    if kernel == "ffn":
        g, ge = s.g, (TWO if s.gated else ONE)
        if t.reg_form:     # the register form (ffn_reg.metal.in) declares no threadgroup array
            return []
        return [("xs", M * s.dp), ("ah", ffn_ah(s, tun)), ("ws", g * Nt * kc if st else ZERO), ("sc", sg * mma_e * ge),
                ("st", TWO * M)]
    if kernel == "ff2" and t.reg_form:   # the register form (ff2_reg.metal.in) declares no threadgroup array
        return []
    if kernel == "ff2":
        return [("as", M * kc), ("ws", Nt * kc if st else ZERO), ("sc", sg * mma_e)]
    if kernel == "bwd_ffn":     # register form (step 2): the partial-sum rows of the simdgroups, the staged weight chunk
        return [("ps", sg * bwd_pw("bwd_ffn", s) if t.psum_tg else ZERO), ("wsa", s.g * Nt * kc if st else ZERO)]
    if kernel == "bwd_qkv":
        return [("ps", sg * bwd_pw("bwd_qkv", s) if t.psum_tg else ZERO), ("wsa", kc * s.dp if st else ZERO)]
    if kernel in ("bwd_mm", "colsum", "wgrad_red"):
        return []
    if kernel == "wgrad":         # step 2: the k-slice reduction area (ksplit > 1)
        w = tun.wgrad
        return [("red", w.ksplit * w.tile_o * w.tile_i if w.ksplit > ONE else ZERO)]
    if kernel == "ln_bwd_rows":
        return [("st", TWO * TWO * tun.ln_bwd.rows)]
    if kernel == "mm_rows":
        inst = inst or {}
        g = inst.get("g", ONE)
        ge = g
        stg = inst.get("stage_w", st)
        a = [("as", M * kc), ("ws", g * Nt * kc if stg else ZERO), ("sc", sg * mma_e * ge)]
        if inst.get("ln_on_load", False):
            a.append(("st", TWO * M))
        return a
    if kernel == "row_stats":
        return []
    if kernel == "attn_fwd":
        a = tun.attn
        Hg = min(a.heads, s.H)
        arr = [("kv", a.samples * TWO * r.Cp * Hg * s.dh)]
        if attn_acc(tun, shape, False) == "tg":
            arr.append(("acc", a.samples * pad(r.n_max) * Hg * s.dh))
        return arr
    if kernel == "bwd_attn":       # step 2: the fast G2 kernel's arrays (attn_bwd.AttnBwdTuning.fast_cfg, the single copy)
        return list(bwd_attn_tuning(tun, s).fast_cfg(s, r)["arrays"])
    if kernel in ("attn_stream_bwd_a", "attn_stream_bwd_b"):      # the tiled PHA / PHB (attn_bwd.AttnBwdTuning.stream_cfg)
        return list(bwd_attn_tuning(tun, s).stream_cfg(s)[kernel[-ONE]]["arrays"])
    if kernel == "attn_stream":
        sc_ = stream_cfg(shape, tun)
        return [("kv", sc_["kv"] if sc_["kv_staged"] else ZERO), ("acc", sc_["acc"] if sc_["acc_tg"] else ZERO)]
    raise ValueError(f"unknown kernel {kernel!r}")


def reg_layout(t):
    """A register form (ffn.reg_form / ln_mm.reg_form): (RA row tiles per simdgroup, CT column tiles per pass) or None when rows is
    not a multiple of 8 * sg."""
    rs = hw.MMA * t.sg
    if t.rows % rs:
        return None
    return t.rows // rs, t.cols // hw.MMA


def ln_mm_reg_tiles(shape, t):
    """8x8 fragments live per lane in the register F1 form: x~ (RA x DT) + accumulators (RA x CT) + one W^T tile."""
    ra, ct = reg_layout(t)
    return ra * (shape.dp // hw.MMA) + ra * ct + ONE


def bwd_pw(kernel, shape):
    """Columns of one 1-D partial-sum row: G1 [db2 d | db1 F1 | dlnw2 d | dlnb2 d | dbproj d], G3 [dbqkv 3E | dlnw1 d | dlnb1 d]."""
    if kernel == "bwd_ffn":
        return TWO * TWO * shape.d + shape.F1
    return shape.n_qkv + TWO * shape.d


def colsum_in_wgrad(tun):
    """The 1-D column sums run inside the wgrad kernel's two dispatches: colsum.mode = in_wgrad AND wgrad.mode = kernel. With
    wgrad.mode = mm there is no wgrad kernel, so in_wgrad means the two colsum dispatches (as two_dispatch)."""
    return tun.colsum.mode == "in_wgrad" and tun.wgrad.mode == "kernel"


def g_writes_xt(tun):
    """G1 / G3 write x~2 / x~1 in the backward: save.ln_out = recompute, unless the wgrad kernel computes x~ on load (§4.4)."""
    return tun.save.ln_out == "recompute" and not (tun.wgrad.mode == "kernel" and tun.wgrad.ln_on_load)


def g_writes_hid(tun):
    """G1 writes hid in the backward: save.hid = recompute, unless the wgrad kernel computes hid from u on load (§4.4)."""
    return tun.save.hid == "recompute" and not (tun.wgrad.mode == "kernel" and tun.wgrad.hid_on_load)


# B-operand modes of the wgrad kernel's sub-problems (template parameter BM): plain load, LN on load, gate of u on load
WG_PLAIN, WG_LN, WG_GATE = ZERO, ONE, TWO


def wgrad_subproblems(shape, tun):
    """The four sub-problems of the wgrad kernel (§5.2) in table order: [dict(name, O, I, IE, bm, ones, bias)]:
    dW2 = dy^T hid [d, h], dW1 = du^T x~2 [F1, d], dWproj = dx_mid^T o [d, E], dWqkv = dqkv^T x~1 [3E, d]. ones: a ones column
    of B gives the bias gradient (wgrad.bias = ones and the bias exists); IE = I + ones."""
    s, w = shape, tun.wgrad
    lnl = tun.save.ln_out == "recompute" and w.ln_on_load
    hol = tun.save.hid == "recompute" and w.hid_on_load
    out = []
    for name, O, I, bm, bias in (("dw2", s.d, s.h, WG_GATE if hol else WG_PLAIN, s.ffn_bias),
                                 ("dw1", s.F1, s.d, WG_LN if lnl else WG_PLAIN, s.ffn_bias),
                                 ("dw_proj", s.d, s.E, WG_PLAIN, s.attn_bias),
                                 ("dw_qkv", s.n_qkv, s.d, WG_LN if lnl else WG_PLAIN, s.attn_bias)):
        ones = w.bias == "ones" and bool(bias)
        out.append({"name": name, "O": O, "I": I, "IE": I + (ONE if ones else ZERO), "bm": bm, "ones": ones, "bias": bool(bias)})
    return out


def wgrad_layout(w):
    """(ksplit, sgo, sgi, ra, ca) of a Wgrad: the sg / ksplit simdgroups of one k slice as an sgo x sgi grid over the
    tile_o / 8 x tile_i / 8 output tiles (sg_grid), ra x ca accumulator tiles each; None when they do not tile it."""
    if w.ksplit < ONE or w.sg % w.ksplit:
        return None
    g = sg_grid(w.sg // w.ksplit, w.tile_o // hw.MMA, w.tile_i // hw.MMA)
    if g is None:
        return None
    return (w.ksplit,) + g


def wgrad_segmax(shape, tun):
    """The segment-count cap of the wgrad kernel: min(wgrad.segs, the partial-buffer budget wgrad.part_mb / bytes per segment),
    at least 1 (ops.wgrad_segments then lengthens the segments)."""
    w = tun.wgrad
    oie = sum(p["O"] * p["IE"] for p in wgrad_subproblems(shape, tun))
    cap = max(ONE, (w.part_mb * DF.MIB_BYTES) // max(ONE, oie * hw.FLOAT_BYTES))
    return max(ONE, min(w.segs, cap))


def wgrad_fit(shape, run, tun, w=None):
    """None if the wgrad kernel with fields w fits (simdgroup grid, threads, accumulator budget wgrad.acc, threadgroup memory),
    else the reason."""
    w = w or tun.wgrad
    if w.sg * hw.SIMD > hw.MAX_THREADS:
        return f"wgrad: {w.sg * hw.SIMD} threads > {hw.MAX_THREADS}"
    lay = wgrad_layout(w)
    if lay is None:
        return (f"wgrad: sg {w.sg} / ksplit {w.ksplit} simdgroups do not tile the {w.tile_o // hw.MMA} x "
                f"{w.tile_i // hw.MMA} output tiles")
    ks, sgo, sgi, ra, ca = lay
    if ra * ca > w.acc:
        return f"wgrad: {ra * ca} accumulator tiles per simdgroup > wgrad.acc {w.acc}"
    b = kernel_tg_bytes("wgrad", shape, run, dataclasses.replace(tun, wgrad=w))
    if b > tun.tg_mem_bytes:
        return f"wgrad: threadgroup memory {b} B > budget {tun.tg_mem_bytes} B"
    return None


def _fit_wgrad(w, shape, run, tun, fixed=frozenset()):
    """default_for helper for wgrad: ksplit (given, then 1) -> tile_i (SHRINK_COLS) -> tile_o (SHRINK_COLS) -> sg divisors
    (SHRINK_REG_SG_DIVS); the given value first; the first fitting layout wins (w unchanged if nothing fits: validate reports it
    when wgrad.mode = kernel)."""
    def cands(f, shrink):
        v = getattr(w, f)
        if f"wgrad.{f}" in fixed:
            return [v]
        return [v] + [x for x in shrink if x < v]
    kss = [w.ksplit] if "wgrad.ksplit" in fixed else list(dict.fromkeys([w.ksplit, ONE]))
    sgs = [w.sg] if "wgrad.sg" in fixed else [w.sg // q for q in DF.SHRINK_REG_SG_DIVS if w.sg // q >= ONE]
    for sg in sgs:
        for ks in kss:
            for ti in cands("tile_i", DF.SHRINK_COLS):
                for to in cands("tile_o", DF.SHRINK_COLS):
                    cand = dataclasses.replace(w, sg=sg, ksplit=ks, tile_i=ti, tile_o=to)
                    if wgrad_fit(shape, run, tun, cand) is None:
                        return cand
    return w


def bwd_reg_need(kernel, shape, t):
    """8x8 fragments one lane holds in the step-2 register forms (None when rows is not a multiple of 8 sg):
    bwd_ffn 2 RA DT (dy, dx~2 / dx_mid) + 2 RA CT (dhid / du halves) + 3 (a W tile, the u a / c tiles);
    bwd_qkv RA DT (dx~1) + RA CT (dqkv A tiles) + 2; bwd_mm RA CT (accumulators) + RA (A tiles) + 4 (W tile, u a / c, gate
    temporaries)."""
    rs = hw.MMA * t.sg
    if t.rows % rs:
        return None
    ra = t.rows // rs
    ct = t.cols // hw.MMA
    dt = shape.dp // hw.MMA
    if kernel == "bwd_ffn":
        return TWO * ra * dt + TWO * ra * ct + TWO + ONE
    if kernel == "bwd_qkv":
        return ra * dt + ra * ct + TWO
    return ra * ct + ra + TWO * TWO


def bwd_fit(kernel, shape, run, tun, t=None):
    """None if the step-2 register form of bwd_ffn / bwd_qkv (or bwd_mm) with tiles t fits (rows a multiple of 8 sg, threads,
    fragments <= reg_tiles, threadgroup memory <= tg_mem_bytes, kc a multiple of 8), else the reason."""
    t = t or getattr(tun, kernel)
    if t.sg * hw.SIMD > hw.MAX_THREADS:
        return f"{kernel}: {t.sg * hw.SIMD} threads > {hw.MAX_THREADS}"
    n = bwd_reg_need(kernel, shape, t)
    if n is None:
        return f"{kernel}: rows {t.rows} not a multiple of {hw.MMA} x sg {t.sg}"
    if n > t.reg_tiles:
        return f"{kernel}: {n} register fragments per lane > {kernel}.reg_tiles {t.reg_tiles}"
    if kernel in DF.BWD_ROW_KERNELS:
        tun2 = dataclasses.replace(tun, **{kernel: t})
        b = kernel_tg_bytes(kernel, shape, run, tun2)
        if b > tun.tg_mem_bytes:
            return f"{kernel}: threadgroup memory {b} B > budget {tun.tg_mem_bytes} B"
    return None


def _fit_bwd(pre, t, shape, run, tun, fixed=frozenset()):
    """default_for helper for bwd_ffn / bwd_qkv (register forms): search (outermost first) psum_tg (as given, then False when not
    fixed) -> sg (SHRINK_REG_SG_DIVS) -> stage_w (kept only at the given sg, else False, unless fixed) -> rows (SHRINK_ROWS) ->
    cols (SHRINK_COLS) -> kc (SHRINK_KC_BWD, only with stage_w); the given value is always the first candidate; the first
    fitting layout wins. Nothing fits: t unchanged (the kernel then takes the tiled path)."""
    def cands(f, shrink):          # the given value first, then the smaller shrink steps
        v = getattr(t, f)
        if f"{pre}.{f}" in fixed:
            return [v]
        return [v] + [x for x in shrink if x < v]
    pss = [t.psum_tg] if f"{pre}.psum_tg" in fixed else ([True, False] if t.psum_tg else [False])
    sgs = [t.sg] if f"{pre}.sg" in fixed else [t.sg // q for q in DF.SHRINK_REG_SG_DIVS if t.sg // q >= ONE]
    stage_fixed = f"{pre}.stage_w" in fixed
    for ps in pss:
        for sg in sgs:
            # staging pays only while the given number of simdgroups shares the staged tiles (measured, step2/core: P sg 8
            # staged 0.40 ms vs 0.47 unstaged; X sg 4 staged 3.11 ms vs 1.44 unstaged): a shrunk sg drops staging unless fixed
            stages = [t.stage_w] if (stage_fixed or not t.stage_w) else ([True, False] if sg == t.sg else [False])
            for st in stages:
                kcs = cands("kc", DF.SHRINK_KC_BWD) if st else [t.kc]
                for m in cands("rows", DF.SHRINK_ROWS):
                    for nt in cands("cols", DF.SHRINK_COLS):
                        for kc in kcs:
                            cand = dataclasses.replace(t, rows=m, cols=nt, sg=sg, kc=kc, psum_tg=ps, stage_w=st)
                            if bwd_fit(pre, shape, run, tun, cand) is None:
                                return cand
    return t


def _fit_bwd_mm(t, shape, run, tun, fixed=frozenset()):
    """default_for helper for bwd_mm: sg (SHRINK_REG_SG_DIVS) -> rows -> cols until bwd_fit passes; t unchanged if nothing
    fits (validate then reports it)."""
    def cands(f, shrink):          # the given value first, then the smaller shrink steps
        v = getattr(t, f)
        if f"bwd_mm.{f}" in fixed:
            return [v]
        return [v] + [x for x in shrink if x < v]
    sgs = [t.sg] if "bwd_mm.sg" in fixed else [t.sg // q for q in DF.SHRINK_REG_SG_DIVS if t.sg // q >= ONE]
    for sg in sgs:
        for m in cands("rows", DF.SHRINK_ROWS):
            for nt in cands("cols", DF.SHRINK_COLS):
                cand = dataclasses.replace(t, rows=m, cols=nt, sg=sg)
                if bwd_fit("bwd_mm", shape, run, tun, cand) is None:
                    return cand
    return t


def reg_need(kernel, shape, t):
    """8x8 fragments per lane that the register layout t of `kernel` (ffn / ln_mm / ff2) needs (deviation 61), or None when rows
    is not a multiple of 8 sg. The single copy of the formulas (tune.reg_need calls it, verify C6)."""
    if reg_layout(t) is None:
        return None
    if kernel == "ffn":
        return ffn_reg_tiles(shape, t)
    if kernel == "ln_mm":
        return ln_mm_reg_tiles(shape, t)
    ra, ct = reg_layout(t)                  # ff2: accumulators + A tiles + one W^T tile
    return ra * ct + ra + ONE


def reg_fit(kernel, shape, t):
    """None if the register form of `kernel` (ffn, ln_mm or ff2) fits (rows a multiple of 8 sg, threads, the fragment budget
    <kernel>.reg_tiles), else the reason."""
    if t.sg * hw.SIMD > hw.MAX_THREADS:
        return f"{kernel}: {t.sg * hw.SIMD} threads > {hw.MAX_THREADS}"
    if reg_layout(t) is None:
        return f"{kernel} (reg): rows {t.rows} not a multiple of {hw.MMA} x sg {t.sg}"
    n = reg_need(kernel, shape, t)
    if n > t.reg_tiles:
        return f"{kernel} (reg): {n} register fragments per lane > {kernel}.reg_tiles {t.reg_tiles}"
    return None


def ffn_reg_layout(shape, t):
    """The register F3 form (ffn.reg_form): (RA row tiles per simdgroup, CT column tiles per pass) or None when ffn.rows is not
    a multiple of 8 * ffn.sg."""
    return reg_layout(t)


def ffn_reg_tiles(shape, t):
    """8x8 fragments live per lane at the widest phase of the register F3 form: proj (x_mid tiles + A + B), ff1 (x~2 + kept hid
    and x_mid when fused + g accumulator sets + B), ff2 (hid + x_mid + accumulators + B)."""
    ra, ct = reg_layout(t)
    dt, ht = shape.dp // hw.MMA, shape.hp // hw.MMA
    keep = (ra * ht + ra * dt) if t.fuse_ff2 else ZERO     # fused: hid and x_mid (the ff2 residual) stay in registers
    proj = ra * dt + ra + ONE
    ff1 = ra * dt + keep + shape.g * ra * ct + ONE
    ff2 = (keep + ra * ct + ONE) if t.fuse_ff2 else ZERO
    return max(proj, ff1, ff2)


def ffn_reg_fit(shape, t):
    """None if the register F3 form fits (rows a multiple of 8 sg, threads, the fragment budget ffn.reg_tiles), else why."""
    return reg_fit("ffn", shape, t)


def ffn_ah(shape, tun):
    """Floats of F3's A / hid array: the o chunk (M x kc), and with fuse_ff2 the whole hid row block (M x hp) (§3.3)."""
    t = tun.ffn
    return max(t.rows * t.kc, t.rows * shape.hp) if t.fuse_ff2 else t.rows * t.kc


def attn_lanes(tun, shape, backward=False):
    """Lanes per (query, head): the Tuning value, or (0 = auto) the smallest power of two meeting the regs budget (§3.3).
    backward: the attention backward's lanes (bwd_attn.lanes, 0 = the forward's lanes; attn_bwd.AttnBwdTuning.from_tuning)."""
    if backward:
        return bwd_attn_tuning(tun, shape).lanes_eff(shape)
    a = tun.attn
    return a.lanes or lanes_for(shape.dh, a.regs, TWO)[ZERO]


def bwd_attn_tuning(tun, shape=None):
    """The attention backward's AttnBwdTuning of a Tuning (attn_bwd.AttnBwdTuning.from_tuning: the bwd_attn.* fields, path from
    path_by_kernel["bwd_attn"] / path, tg_mem_bytes; with shape, lanes 0 = the forward's resolved lanes)."""
    from . import attn_bwd as AB
    return AB.AttnBwdTuning.from_tuning(tun, shape)


def stream_cfg(shape, tun):
    """The streaming attention kernel's layout (§3.4): heads per group, lanes, threads, the K / V block array and the accumulator
    array (attn.acc = tg). Budget rule (derived, not a Tuning field): when the accumulator array alone exceeds tg_mem_bytes the
    accumulators stay in registers; when K / V + accumulators exceed it, keys are read straight from device memory (no staging)."""
    st = tun.attn_stream
    Hs = min(st.heads, shape.H)
    lanes = attn_lanes(tun, shape)
    kv = TWO * st.kblock * Hs * shape.dh
    acc = st.qblock * Hs * shape.dh
    acc_tg = attn_acc(tun, shape, False) == "tg" and _arrays_bytes([("acc", acc)]) <= tun.tg_mem_bytes
    kv_staged = _arrays_bytes([("kv", kv), ("acc", acc if acc_tg else ZERO)]) <= tun.tg_mem_bytes
    return {"Hs": Hs, "lanes": lanes, "dhl": cdiv(shape.dh, lanes), "threads": st.qblock * Hs * lanes, "kv": kv, "acc": acc,
            "acc_tg": acc_tg, "kv_staged": kv_staged}


def attn_acc(tun, shape, backward=False):
    """'reg' or 'tg' of the forward attention: tg when the Tuning asks for it or when lanes = 32 still exceeds the regs budget
    (§3.3). (The attention backward decides its own accumulators: attn_bwd.AttnBwdTuning.stream_cfg; the fast G2 has only
    register accumulators.)"""
    if backward:
        raise ValueError("attn_acc: the attention backward's accumulators are attn_bwd.AttnBwdTuning.stream_cfg's")
    a = tun.attn
    lanes = a.lanes or lanes_for(shape.dh, a.regs, TWO)[ZERO]
    if TWO * cdiv(shape.dh, lanes) > a.regs:
        return "tg"
    return a.acc


def kernel_floats(kernel, shape, run, tun, inst=None):
    return sum(n for _, n in kernel_arrays(kernel, shape, run, tun, inst))


def kernel_tg_bytes(kernel, shape, run, tun, inst=None):
    return _arrays_bytes(kernel_arrays(kernel, shape, run, tun, inst))


def row_kernel_fit(kernel, shape, run, tun, t=None, inst=None):
    """None if the row kernel `kernel` with tiles t (default: tun.<kernel>) fits budget / accumulators / threads / sg tiling,
    else the reason."""
    t = t or getattr(tun, kernel)
    if kernel in ("ffn", "ln_mm", "ff2") and t.reg_form:
        return reg_fit(kernel, shape, t)
    tun2 = dataclasses.replace(tun, **{kernel: t}) if kernel in _GROUPS else tun
    ge = TWO if (kernel == "ffn" and shape.gated) or (inst or {}).get("g", ONE) == TWO else ONE
    tr, tc = t.rows // hw.MMA, t.cols // hw.MMA
    grid = sg_grid(t.sg, tr, tc)
    if grid is None:
        return f"{kernel}: sg = {t.sg} does not tile {tr} x {tc} tiles of 8x8"
    acc = grid[TWO] * grid[TWO + ONE] * ge
    if acc > tun.acc_max:
        return f"{kernel}: {acc} accumulator tiles per simdgroup > acc_max {tun.acc_max}"
    nthr = t.sg * hw.SIMD
    if nthr > hw.MAX_THREADS:
        return f"{kernel}: {nthr} threads > {hw.MAX_THREADS}"
    b = kernel_tg_bytes(kernel, shape, run, tun2, inst)
    if b > tun.tg_mem_bytes:
        return f"{kernel}: threadgroup memory {b} B > budget {tun.tg_mem_bytes} B"
    return None


def _fit_rows(pre, t, shape, run, tun, fixed=frozenset()):
    """default_for helper: shrink M, then Nt, then kc, adapting sg, until the fast path (or, for mm_rows, the tiled kernel)
    fits; fields in `fixed` (flat names the caller set) are not changed. F3 (ffn): the fused form while its fitted row tile
    has >= defaults.FUSE_MIN_ROWS rows; otherwise the unfused F3 (+ F4) when it fits (a fused tile with few rows re-reads all
    FFN weights per row group, measured 0.35 TFLOP/s on X at M 8); otherwise the small fused tile. Nothing fits: t unchanged
    (the kernel then takes the tiled path)."""
    inst = {"g": shape.g, "ln_on_load": True} if pre == "mm_rows" else None
    if pre in ("ffn", "ln_mm", "ff2") and t.reg_form:
        got = _fit_reg(pre, t, shape, fixed)
        if got is not None or f"{pre}.reg_form" in fixed:
            return got if got is not None else t
        t = dataclasses.replace(t, reg_form=False)      # the register form does not fit: the threadgroup form (below)
    if pre == "ffn" and t.fuse_ff2 and f"{pre}.fuse_ff2" not in fixed:
        fused = _fit_rows_grid(pre, t, shape, run, tun, inst, fixed)
        if fused is not None and fused.rows >= DF.FUSE_MIN_ROWS:
            return fused
        unfused = _fit_rows_grid(pre, dataclasses.replace(t, fuse_ff2=False), shape, run, tun, inst, fixed)
        got = unfused if unfused is not None else fused
        return got if got is not None else t
    got = _fit_rows_grid(pre, t, shape, run, tun, inst, fixed)
    return got if got is not None else t


def _fit_rows_grid(pre, t, shape, run, tun, inst, fixed=frozenset()):
    def cands(f, shrink):
        v = getattr(t, f)
        if f"{pre}.{f}" in fixed:
            return [v]
        return [x for x in shrink if x <= v] or [v]
    rows_c = cands("rows", DF.SHRINK_ROWS)
    cols_c = cands("cols", DF.SHRINK_COLS)
    kc_c = cands("kc", DF.SHRINK_KC)
    sg_fixed = f"{pre}.sg" in fixed
    for kc in kc_c:
        for nt in cols_c:
            for m in rows_c:
                sg = t.sg
                while sg >= ONE:
                    cand = dataclasses.replace(t, rows=m, cols=nt, kc=kc, sg=sg)
                    if row_kernel_fit(pre, shape, run, tun, cand, inst) is None:
                        return cand
                    if sg_fixed:
                        break
                    sg //= TWO
    return None


def _fit_reg(pre, t, shape, fixed=frozenset()):
    """default_for helper for a register form (ffn / ln_mm / ff2): search order (outermost first) fused (ffn: True, then False
    when fuse_ff2 is not fixed) -> sg (defaults.SHRINK_REG_SG_DIVS: sg, sg / 2, sg / 4) -> rows (SHRINK_ROWS, <= the Tuning's)
    -> cols (SHRINK_COLS, <= the Tuning's; innermost, so cols shrink first); the first layout whose fragment need fits
    <kernel>.reg_tiles wins. None if nothing fits. (Verify C6: the order was documented as rows, cols, sg.)"""
    def cands(f, shrink):
        v = getattr(t, f)
        if f"{pre}.{f}" in fixed:
            return [v]
        return [x for x in shrink if x <= v] or [v]
    if pre == "ffn":
        fuses = [t.fuse_ff2] if "ffn.fuse_ff2" in fixed else ([True, False] if t.fuse_ff2 else [False])
    else:
        fuses = [None]
    sgs = [t.sg] if f"{pre}.sg" in fixed else [t.sg // q for q in DF.SHRINK_REG_SG_DIVS if t.sg // q >= ONE]
    for fu in fuses:
        for sg in sgs:
            for m in cands("rows", DF.SHRINK_ROWS):
                for nt in cands("cols", DF.SHRINK_COLS):
                    kw = {"rows": m, "cols": nt, "sg": sg}
                    if fu is not None:
                        kw["fuse_ff2"] = fu
                    cand = dataclasses.replace(t, **kw)
                    if reg_fit(pre, shape, cand) is None:
                        return cand
    return None


def _fit_stream(st, shape, tun, fixed=frozenset()):
    """default_for helper for attn_stream: shrink heads, then qblock, until the threads fit (the memory always fits: §3.4
    stream_cfg falls back to registers / unstaged keys); then shrink kblock while the K / V block is not staged. Fields in
    `fixed` are not changed."""
    while True:
        t2 = dataclasses.replace(tun, attn_stream=st)
        c = stream_cfg(shape, t2)
        if c["threads"] <= hw.MAX_THREADS:
            break
        if st.heads > ONE and "attn_stream.heads" not in fixed:
            st = dataclasses.replace(st, heads=max(ONE, st.heads // TWO))
        elif st.qblock > hw.MMA and "attn_stream.qblock" not in fixed:
            st = dataclasses.replace(st, qblock=max(hw.MMA, st.qblock // TWO // hw.MMA * hw.MMA))
        else:
            break
    while not stream_cfg(shape, dataclasses.replace(tun, attn_stream=st))["kv_staged"] and st.kblock > hw.MMA \
            and "attn_stream.kblock" not in fixed:
        st = dataclasses.replace(st, kblock=max(hw.MMA, st.kblock // TWO // hw.MMA * hw.MMA))
    return st


def _fit_bwd_attn(a, shape, run, tun, fixed=frozenset()):
    """default_for helper for bwd_attn (step 2; the rule of attn_bwd.AttnBwdTuning.default_for on the Tuning's fields): heads
    capped at H, then shrink samples, then heads, until the fast G2 fits; stream_heads capped at H, then shrink stream_heads,
    then stream_qblock (PHA threads) / stream_kgroup (PHB threads), until the tiled kernels fit. Fields in `fixed` are not
    changed; lanes stay as given (0 = the forward's lanes)."""
    def ab(a_):
        return bwd_attn_tuning(dataclasses.replace(tun, bwd_attn=a_), shape)
    if "bwd_attn.heads" not in fixed:
        a = dataclasses.replace(a, heads=min(a.heads, shape.H))
    if "bwd_attn.stream_heads" not in fixed:
        a = dataclasses.replace(a, stream_heads=min(a.stream_heads, shape.H))
    if ab(a).limits(shape, run) is not None:
        return a
    while ab(a).fast_fit(shape, run) is not None:
        if a.samples > ONE and "bwd_attn.samples" not in fixed:
            a = dataclasses.replace(a, samples=max(ONE, a.samples // TWO))
        elif a.heads > ONE and "bwd_attn.heads" not in fixed:
            a = dataclasses.replace(a, heads=max(ONE, a.heads // TWO))
        else:
            break
    while ab(a).stream_fit(shape, run) is not None:
        c = ab(a).stream_cfg(shape)
        if a.stream_heads > ONE and "bwd_attn.stream_heads" not in fixed:
            a = dataclasses.replace(a, stream_heads=max(ONE, a.stream_heads // TWO))
        elif c["a"]["threads"] > hw.MAX_THREADS and a.stream_qblock > ONE and "bwd_attn.stream_qblock" not in fixed:
            a = dataclasses.replace(a, stream_qblock=max(ONE, a.stream_qblock // TWO))
        elif c["b"]["threads"] > hw.MAX_THREADS and a.stream_kgroup > ONE and "bwd_attn.stream_kgroup" not in fixed:
            a = dataclasses.replace(a, stream_kgroup=max(ONE, a.stream_kgroup // TWO))
        else:
            break
    return a


def _fit_attn(a, shape, run, tun, backward=False, fixed=frozenset()):
    """default_for helper for attn (the forward F2): shrink samples, then heads, until the fast kernel fits. The lanes field is
    kept as given (0 = auto, resolved from the final regs by config.attn_lanes wherever it is used, §3.3); fields in `fixed`
    are not changed. (bwd_attn: _fit_bwd_attn.)"""
    if backward:
        return _fit_bwd_attn(a, shape, run, tun, fixed)
    lanes = a.lanes or lanes_for(shape.dh, a.regs, TWO)[ZERO]
    if "attn.heads" not in fixed:
        a = dataclasses.replace(a, heads=min(a.heads, shape.H))
    while True:
        t2 = dataclasses.replace(tun, attn=a)
        thr = a.samples * pad(run.n_max) * min(a.heads, shape.H) * lanes
        if kernel_tg_bytes("attn_fwd", shape, run, t2) <= tun.tg_mem_bytes and thr <= hw.MAX_THREADS:
            return a
        if a.samples > ONE and "attn.samples" not in fixed:
            a = dataclasses.replace(a, samples=max(ONE, a.samples // TWO))
        elif a.heads > ONE and "attn.heads" not in fixed:
            a = dataclasses.replace(a, heads=max(ONE, a.heads // TWO))
        else:
            return a


# ================================================================ paths and full validation
KERNELS_FWD = ("ln_mm", "attn_fwd", "ffn", "ff2")
KERNELS_BWD = ("bwd_ffn", "bwd_attn", "bwd_qkv")


def kernel_fast_fit(kernel, shape, run, tun):
    """None if the fast path of `kernel` fits (§3.3), else the reason."""
    if kernel in DF.BWD_ROW_KERNELS:
        return bwd_fit(kernel, shape, run, tun)
    if kernel in ("ln_mm", "ffn", "ff2"):
        if kernel == "ff2" and tun.ffn.fuse_ff2:
            return None
        return row_kernel_fit(kernel, shape, run, tun)
    if kernel == "bwd_attn":      # step 2: attn_bwd.AttnBwdTuning.fast_fit (threads, threadgroup memory, register budget)
        return bwd_attn_tuning(tun, shape).fast_fit(shape, run)
    if kernel == "attn_fwd":
        a = tun.attn
        lanes = attn_lanes(tun, shape)
        Hg = min(a.heads, shape.H)
        thr = a.samples * pad(run.n_max) * Hg * lanes
        if thr > hw.MAX_THREADS:
            return f"{kernel}: {thr} threads > {hw.MAX_THREADS}"
        b = kernel_tg_bytes(kernel, shape, run, tun)
        if b > tun.tg_mem_bytes:
            return f"{kernel}: threadgroup memory {b} B > budget {tun.tg_mem_bytes} B"
        return None
    raise ValueError(kernel)


def tiled_fit(kernel, shape, run, tun):
    """None if the tiled replacement of `kernel` fits, else the reason (the Tuning must then change)."""
    why = block_fit(kernel, shape, run, tun)        # step 3 (S3-1 (5)): a blocked instance's own tiles and its second set
    if why:
        return why
    if kernel in ("ln_mm", "ff2"):
        return row_kernel_fit("mm_rows", shape, run, tun, inst={"g": ONE, "ln_on_load": kernel == "ln_mm"})
    if kernel == "ffn":
        return row_kernel_fit("mm_rows", shape, run, tun, inst={"g": shape.g, "ln_on_load": True})
    if kernel in DF.BWD_ROW_KERNELS:     # step 2: bwd_mm matmuls + ln_bwd_rows
        why = bwd_fit("bwd_mm", shape, run, tun)
        if why:
            return why
        lb = tun.ln_bwd
        if lb.sg * hw.SIMD > hw.MAX_THREADS:
            return f"ln_bwd_rows: {lb.sg * hw.SIMD} threads > {hw.MAX_THREADS}"
        if lb.rows > LM.LN_BWD_ROWS_MAX:
            return f"ln_bwd_rows: ln_bwd.rows {lb.rows} > {LM.LN_BWD_ROWS_MAX} (per-thread partial-sum arrays, limits.py)"
        b = kernel_tg_bytes("ln_bwd_rows", shape, run, tun)
        if b > tun.tg_mem_bytes:
            return f"ln_bwd_rows: threadgroup memory {b} B > budget {tun.tg_mem_bytes} B"
        return None
    if kernel == "bwd_attn":      # step 2: the streaming PHA / PHB (attn_bwd.AttnBwdTuning.stream_fit)
        return bwd_attn_tuning(tun, shape).stream_fit(shape, run)
    if kernel == "attn_fwd":
        c = stream_cfg(shape, tun)
        if c["threads"] > hw.MAX_THREADS:
            return f"attn_stream: {c['threads']} threads (qblock x heads x lanes) > {hw.MAX_THREADS}"
        b = kernel_tg_bytes("attn_stream", shape, run, tun)
        if b > tun.tg_mem_bytes:
            return f"attn_stream: threadgroup memory {b} B > budget {tun.tg_mem_bytes} B"
        return None
    raise ValueError(kernel)


def paths(shape, run, tun):
    """{kernel: 'fast' | 'tiled'} for every kernel, plus notes {kernel: why it is tiled}."""
    want = dict(tun.path_by_kernel)
    out, notes = {}, {}
    for k in KERNELS_FWD + KERNELS_BWD:
        p = want.get(k, tun.path)
        why = kernel_fast_fit(k, shape, run, tun)
        if why is None:
            why = block_path_reason(k, shape, tun)      # step 3 (S3-1 (4)): a kernel with a blocked site runs tiled
        if p == "tiled":
            out[k] = "tiled"
            notes[k] = "forced"
        elif why is None:
            out[k] = "fast"
        else:
            out[k] = "tiled"
            notes[k] = why
    # ff2 follows the FFN: inside F3 when fused, part of the tiled FFN chain when F3 is tiled (§3.4); F4 only when F3 is fast
    # and not fused
    if out["ffn"] == "tiled":
        out["ff2"], notes["ff2"] = "tiled", "part of the tiled FFN chain (ffn is tiled)"
    elif tun.ffn.fuse_ff2:
        out["ff2"], notes["ff2"] = "fast", "fused into ffn (F3)"
    return out, notes


def tensor_bytes(shape, run, tun):
    """Largest device tensors of one layer (name -> bytes), for the max-buffer limit (§3.5)."""
    s, r = shape, run
    N = r.N
    fb = hw.FLOAT_BYTES
    out = {"x": N * s.d * fb, "qkv": N * s.n_qkv * fb, "o": N * s.E * fb, "u": N * s.F1 * fb, "hid": N * s.h * fb,
           "lse": N * s.H * fb}
    if tun.save.attn == "probs":
        out["probs"] = r.B * s.H * r.n * r.n * fb
    # step 2: the backward's largest buffers (du = u, dqkv = qkv in size) and the 1-D partial-sum rows (G1 / G3: one row per
    # threadgroup (psum_tg) or per simdgroup; the tiled path: per ln_bwd.rows rows)
    for k in DF.BWD_ROW_KERNELS:
        t = getattr(tun, k)
        per = t.rows if t.psum_tg else hw.MMA * max(ONE, t.rows // (hw.MMA * t.sg))
        per = min(per, tun.ln_bwd.rows)
        out[f"partials_{k}"] = cdiv(N, per) * bwd_pw(k, s) * fb
    if tun.wgrad.mode == "kernel":    # the wgrad kernel's partial blocks (at most wgrad_segmax segments of every sub-problem)
        out["wgrad_partials"] = wgrad_segmax(s, tun) * sum(p["O"] * p["IE"] for p in wgrad_subproblems(s, tun)) * fb
    return out


# step 2: what is implemented of the enumerated backward choices (the others are refused by validate with a reason)
IMPL_COLSUM_MODES = ("two_dispatch", "in_wgrad")      # in_wgrad: with wgrad.mode = kernel (check_values)
IMPL_WGRAD_MODES = ("mm", "kernel")
# wgrad.bias: "ones" (§5.2's ones column) is generated and was measured, but refused (step 2-wgrad, deviation 74 c): less accurate
# than the rule allows (sequential sums over a whole segment) and slower than "psum"
IMPL_WGRAD_BIAS = ("psum",)
KERNELS_RUN = KERNELS_FWD + KERNELS_BWD      # step 2 integrated: G1, G2 (attn_bwd.py kernels in gen's source), G3


def validate(shape, run, tun, kernels=KERNELS_RUN):
    """(ok, reason, info): the full check of §2.5 items 7 (limits) and the Tuning (§3.2): shape ranges, Tuning values,
    the max-buffer limit, per-kernel paths and that each chosen path fits. info = dict(path=..., path_notes=...)."""
    for why in (shape.validate(), run.validate(), tun.check_values()):
        if why:
            return False, why, {}
    why = norm_mutation_reason(shape, tun)        # step 2b (S2B-3 A6)
    if why:
        return False, why, {}
    for nm, b in tensor_bytes(shape, run, tun).items():
        if b > hw.MAX_BUFFER_BYTES:
            return False, f"limits: tensor {nm} needs {b} B > max buffer {hw.MAX_BUFFER_BYTES} B (hw.py)", {}
    if shape.ffn in DF.GATE_EXACT_KINDS and tun.fp_contract not in DF.FP_CONTRACT_GATE_EXACT:
        return False, (f"tuning: fp_contract = {tun.fp_contract!r} breaks the §6.1 gate bit-exactness of {shape.ffn} "
                       f"(allowed: {DF.FP_CONTRACT_GATE_EXACT})"), {}
    if tun.colsum.mode not in IMPL_COLSUM_MODES:
        return False, f"unsupported: colsum.mode = {tun.colsum.mode!r} is not implemented (implemented: {IMPL_COLSUM_MODES})", {}
    if tun.wgrad.mode not in IMPL_WGRAD_MODES:
        return False, f"unsupported: wgrad.mode = {tun.wgrad.mode!r} is not implemented (implemented: {IMPL_WGRAD_MODES})", {}
    if tun.wgrad.mode == "kernel":
        why = wgrad_fit(shape, run, tun)
        if why:
            return False, f"tuning: {why}", {}
        if tun.wgrad.bias not in IMPL_WGRAD_BIAS:
            return False, (f"unsupported: wgrad.bias = {tun.wgrad.bias!r} (the ones column sums a bias over each row segment in MMA "
                           f"order, sequentially: fails the §7 rule, T16 gate B64 +dyc db1 at 1.09x the bound; and 0.1 ms slower "
                           f"on P); implemented: {IMPL_WGRAD_BIAS}"), {}
    pth, notes = paths(shape, run, tun)
    why = block_mutation_reason(shape, tun, pth)      # step 3 (S3-1 (9), S3-3 B6)
    if why:
        return False, why, {"path": pth, "path_notes": notes}
    for k, p in pth.items():
        # the kernels that run (forward, G1, G2, G3) must have a fitting tiled replacement
        if p == "tiled" and k in kernels:
            why = tiled_fit(k, shape, run, tun)
            if why:
                return False, f"tuning: {k} needs the tiled path but {why}", {"path": pth, "path_notes": notes}
    rs = tun.row_stats
    if rs.sg * hw.SIMD > hw.MAX_THREADS:
        return False, "tuning: row_stats.sg too large", {}
    return True, None, {"path": pth, "path_notes": notes}


def check(shape, run, tuning=None):
    """M.check(shape, run, tuning) -> (ok, reason, path). tuning None = Tuning.default_for(shape, run); a dict overrides it."""
    tun = resolve_tuning(shape, run, tuning)
    ok, why, info = validate(shape, run, tun)
    if ok:
        from . import gen
        why = gen.check_bindings(shape, run, tun, info["path"])
        if why:
            return False, why, info.get("path", {})
    return ok, why, info.get("path", {})


def resolve_tuning(shape, run, tuning):
    """None -> default_for; dict / JSON text -> default_for with the overrides applied first (the fit helpers re-derive only
    the fields not given, under the given budgets); Tuning -> as is."""
    if isinstance(tuning, Tuning):
        return tuning
    return Tuning.default_for(shape, run, overrides=tuning)


# ================================================================ step 3: the blocked sum of the tiled path's matrix multiplies
# runs/metal-tfm/step3/decisions.md S3-1 (2)-(9); design: runs/metal-tfm/step3/d/design_K.md. One block length b for the eight
# matrix-multiply sites of the tiled path (mm_rows.metal.in: qkv, proj, ff1 with its gate, ff2; bwd_mm.metal.in: dhid, dx~2, do,
# dx~1). b = 0: the one chain (today's source). b > 0: consecutive blocks of b columns of k = 0 .. pad8(K) - 1, the block sums
# added in increasing k. The fast forms are not touched: a kernel with a blocked site runs on the tiled path.
BLOCK_AUTO = "auto"
BLOCK_FIELDS = ("mm_block", "mm_block_thr", "mm_block_auto")
BLOCK_DEFAULTS = {"mm_block": LM.MM_BLOCK_DEFAULT, "mm_block_thr": LM.MM_BLOCK_THR_DEFAULT, "mm_block_auto": LM.MM_BLOCK_AUTO_DEFAULT}
# the sites, their contraction lengths and the kernels (config.paths' keys) whose path holds them
BLOCK_SITES = ("qkv", "proj", "ff1", "ff2", "dhid", "dx2", "do", "dx1")
BLOCK_FWD_SITES = ("qkv", "proj", "ff1", "ff2")         # mm_rows.metal.in; start value = the bias tile (or +0 without bias)
BLOCK_KERNEL_SITES = {"ln_mm": ("qkv",), "ffn": ("proj", "ff1", "ff2"), "ff2": ("ff2",), "bwd_ffn": ("dhid", "dx2", "do"),
                      "bwd_qkv": ("dx1",), "attn_fwd": (), "bwd_attn": ()}
# the blocked sum's debug.mutation names (S3-3 B6; gen.BLOCK_MUTATIONS maps them to template flags)
BLOCK_MUTATION_NAMES = ("blk_drop_one", "blk_start_each", "blk_overlap", "blk_none", "blk_drop_last")
BLOCK_BIAS_MUTATIONS = ("blk_start_each",)               # acts only on a blocked forward site with its bias on


def block_flat(tun):
    """The BLOCK_FIELDS of a Tuning that are not at their defaults ({} at the defaults), in BLOCK_FIELDS' order."""
    return {n: getattr(tun, n) for n in BLOCK_FIELDS if getattr(tun, n) != BLOCK_DEFAULTS[n]}


def _block_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def block_values_reason(tun):
    """None, or why mm_block / mm_block_thr / mm_block_auto hold an illegal value (S3-1 (3))."""
    b = tun.mm_block
    if not (b == BLOCK_AUTO or (_block_int(b) and b >= ZERO and b % hw.MMA == ZERO)):
        return f"tuning: mm_block = {b!r} must be {BLOCK_AUTO!r}, 0 or a positive multiple of {hw.MMA}"
    if not (_block_int(tun.mm_block_thr) and tun.mm_block_thr >= ZERO):
        return f"tuning: mm_block_thr = {tun.mm_block_thr!r} must be an int >= 0"
    a = tun.mm_block_auto
    if not (_block_int(a) and a >= hw.MMA and a % hw.MMA == ZERO):
        return f"tuning: mm_block_auto = {a!r} must be a positive multiple of {hw.MMA}"
    return None


def block_site_lengths(shape):
    """{site: contraction length K}: qkv d, proj E, ff1 d, ff2 h, dhid d, dx~2 F1 = g h, do d, dx~1 3 E."""
    return {"qkv": shape.d, "proj": shape.E, "ff1": shape.d, "ff2": shape.h, "dhid": shape.d, "dx2": shape.F1, "do": shape.d,
            "dx1": shape.n_qkv}


def site_block(tun, K):
    """The resolved block length of a site with contraction length K (S3-1 (3)): mm_block when it is a number (0 = the one
    chain); "auto": mm_block_auto where K > mm_block_thr, else 0."""
    if tun.mm_block == BLOCK_AUTO:
        return tun.mm_block_auto if K > tun.mm_block_thr else ZERO
    return tun.mm_block


def block_path_sites(kernel, tun):
    """The sites of a kernel's FAST form that decide its path (S3-1 (4)): ffn holds ff2 only when fused, ff2 only when not."""
    fused = bool(tun.ffn.fuse_ff2)
    if kernel == "ffn":
        return ("proj", "ff1") + (("ff2",) if fused else ())
    if kernel == "ff2":
        return () if fused else ("ff2",)
    return BLOCK_KERNEL_SITES[kernel]


def block_path_reason(kernel, shape, tun):
    """None, or the path note of a kernel whose fast form holds a site with a block length > 0 (it then runs tiled)."""
    K = block_site_lengths(shape)
    hit = [s for s in block_path_sites(kernel, tun) if site_block(tun, K[s])]
    if not hit:
        return None
    sites = ", ".join(f"{s} K {K[s]} block {site_block(tun, K[s])}" for s in hit)
    return f"blocked sum ({sites}; mm_block {tun.mm_block!r}, mm_block_thr {tun.mm_block_thr}): the tiled path"


def blocked_instances(pth):
    """The tiled path's matrix-multiply instances (sites) that the kernel set of paths pth holds (gen.kernel_set)."""
    out = []
    if pth.get("ln_mm") == "tiled":
        out += ["qkv"]
    if pth.get("ffn") == "tiled":
        out += ["proj", "ff1", "ff2"]
    elif pth.get("ff2") == "tiled":
        out += ["ff2"]
    if pth.get("bwd_ffn") == "tiled":
        out += ["dhid", "dx2", "do"]
    if pth.get("bwd_qkv") == "tiled":
        out += ["dx1"]
    return out


def blocked_sites(shape, tun, pth):
    """[(site, K, b)] of the instances of paths pth whose resolved block length b is > 0."""
    K = block_site_lengths(shape)
    return [(s, K[s], site_block(tun, K[s])) for s in blocked_instances(pth) if site_block(tun, K[s])]


def block_row_tiles(t, g, tun):
    """The tiles of a blocked mm_rows instance (S3-1 (5), the registered rule): the shared mm_rows tiles t when the second
    accumulator set fits (2 RA CA g <= acc_max: S beside r_j, per gate half when g = 2), else the first smaller cols of
    defaults.SHRINK_COLS (rows, kc, sg, stage_w kept) whose simdgroup grid tiles the block and whose two sets fit; None if none."""
    for nt in [t.cols] + [x for x in DF.SHRINK_COLS if x < t.cols]:
        grid = sg_grid(t.sg, t.rows // hw.MMA, nt // hw.MMA)
        if grid is not None and TWO * grid[TWO] * grid[TWO + ONE] * g <= tun.acc_max:
            return t if nt == t.cols else dataclasses.replace(t, cols=nt)
    return None


def block_bwd_tiles(t, shape, tun):
    """The tiles of a blocked bwd_mm instance (S3-1 (5), the registered rule): the shared bwd_mm tiles t when the register need
    with the second set (bwd_reg_need + RA CT) fits bwd_mm.reg_tiles, else the first smaller cols of defaults.SHRINK_COLS (rows,
    sg kept) where it fits; None if none."""
    for nt in [t.cols] + [x for x in DF.SHRINK_COLS if x < t.cols]:
        c = dataclasses.replace(t, cols=nt)
        n = bwd_reg_need("bwd_mm", shape, c)
        if n is not None and n + (c.rows // (hw.MMA * c.sg)) * (nt // hw.MMA) <= c.reg_tiles:
            return t if nt == t.cols else c
    return None


def block_fit(kernel, shape, run, tun):
    """None, or why a blocked instance of the tiled replacement of `kernel` cannot run (S3-1 (5)): its own tiles (block_row_tiles /
    block_bwd_tiles) must exist and fit as the shared tiles must (row_kernel_fit / bwd_fit), the second set counted."""
    K = block_site_lengths(shape)
    tiled = {"ln_mm": ("qkv",), "ffn": ("proj", "ff1", "ff2"), "ff2": ("ff2",)}.get(kernel, BLOCK_KERNEL_SITES.get(kernel, ()))
    for s in tiled:
        if not site_block(tun, K[s]):
            continue
        if s in BLOCK_FWD_SITES:
            g = shape.g if s == "ff1" else ONE
            t = block_row_tiles(tun.mm_rows, g, tun)
            if t is None:
                return f"mm_rows ({s}, blocked): no cols of {DF.SHRINK_COLS} hold the second accumulator set within acc_max {tun.acc_max}"
            why = row_kernel_fit("mm_rows", shape, run, dataclasses.replace(tun, mm_rows=t),
                                 inst={"g": g, "ln_on_load": s in ("qkv", "ff1")})
        else:
            t = block_bwd_tiles(tun.bwd_mm, shape, tun)
            if t is None:
                return f"bwd_mm ({s}, blocked): no cols of {DF.SHRINK_COLS} hold the second set within bwd_mm.reg_tiles"
            why = bwd_fit("bwd_mm", shape, run, dataclasses.replace(tun, bwd_mm=t), t)
        if why:
            return f"{why} ({s}, blocked)"
    return None


def block_mutation_reason(shape, tun, pth):
    """Step 3 (S3-1 (9), S3-3 B6): None, or why tuning.debug.mutation is refused for this plan: a blocked-sum mutant on a plan
    without a blocked site (blk_start_each: without a blocked forward site with its bias on); pad_nonzero on a plan with one."""
    m = tun.debug.mutation
    sites = blocked_sites(shape, tun, pth)
    if m in BLOCK_MUTATION_NAMES:
        if not sites:
            return f"debug.mutation {m!r} acts only on a blocked sum; this plan has no blocked site"
        bias = {"qkv": shape.attn_bias, "proj": shape.attn_bias, "ff1": shape.ffn_bias, "ff2": shape.ffn_bias}
        if m in BLOCK_BIAS_MUTATIONS and not any(bias.get(s, False) for s, _, _ in sites):
            return f"debug.mutation {m!r} needs a blocked forward site with its bias on"
    if m == "pad_nonzero" and sites:
        return "debug.mutation 'pad_nonzero' is not defined on a plan with a blocked site (step 3)"
    return None
