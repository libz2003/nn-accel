"""Planning (eager, outside the trace) and the module-level caches (DESIGN-metal.md §2.3, §3.7).

- plan_block(shape, run, tuning, ...) -> PlanEntry: every check (§2.5), the Tuning, the source (gen.py), its compiled library
  (compiled here once, eagerly, so a compile error is found while planning), the per-kernel paths and the info dict.
- The plan key is a constant string: "nnxm1|<sha16>|lo=<save.ln_out>|hid=<save.hid>|att=<save.attn>|H=<heads>". The fake
  implementations of the ops read only the save flags and H from it (parse_key).
- plan_model(token, B, C, K, train, device, dtype, dropout, functorch) is wrapped in torch._dynamo.assume_constant_result: dynamo
  calls it once while tracing and burns the returned key (or "" = use the PyTorch path) into the graph as a constant.
- Caches: _LIBS (source sha256 -> library), _PLANS (key -> PlanEntry), _MODELS (model token -> model config), _INFO
  (token -> info of the latest plan), and the planning memos _BLOCK_MEMO / _MODEL_MEMO (plan once per shape, a dict lookup
  after that, §2.3). Models hold only plain data (their token string), so copy.deepcopy(model) works.
"""

import dataclasses
import hashlib
import json
import os
import platform
import threading
import time
import warnings

import torch

from .. import spec as S
from ..spec import NnxError
from . import config as CF
from . import gen
from . import hw
from . import limits as LM

ZERO, ONE, TWO = 0, 1, 2
KEY_VERSION = "nnxm1"

_LIBS = {}
_PLANS = {}
_BLOCK_MEMO = {}       # (shape, run, tuning request, compile_now) -> (key or None, reason or None)
_MODEL_MEMO = {}       # (token, B, C, K, train, device, dtype, dropout, functorch, allow_tune) -> (key, info snapshot)
_MODELS = {}
_INFO = {}
_WARNED = set()
_LOCK = threading.RLock()
_AVAIL = []


def available():
    """MPS + torch.mps.compile_shader + torch.library.custom_op are all there."""
    if not _AVAIL:
        _AVAIL.append(bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                           and hasattr(torch.mps, "compile_shader") and hasattr(torch.library, "custom_op")))
    return _AVAIL[ZERO]


@dataclasses.dataclass
class PlanEntry:
    key: str
    shape: CF.BlockShape
    n_max: int
    tuning: CF.Tuning
    paths: dict
    c_pad: int
    path_notes: dict
    generated: gen.Generated
    tuning_source: str = "default"
    compile_s: float = 0.0
    pipeline: dict = dataclasses.field(default_factory=dict)

    @property
    def source_sha256(self):
        return self.generated.sha256


def make_key(shape, tun, n_max, c_pad):
    """c_pad = pad8(C): F2's context K / V threadgroup array is sized by it (compile time, deviations.md)."""
    body = json.dumps({"shape": shape.to_dict(), "tuning": tun.to_flat(), "n_max": n_max, "c_pad": c_pad, "gen": gen.GEN_VERSION},
                      sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256(body.encode()).hexdigest()[:LM.KEY_HASH_CHARS]
    return f"{KEY_VERSION}|{h}|lo={tun.save.ln_out}|hid={tun.save.hid}|att={tun.save.attn}|H={shape.H}"


def parse_key(key):
    """{'lo': 'save'|'recompute', 'hid': ..., 'att': 'lse'|'probs', 'H': int} from a plan key (no cache lookup)."""
    parts = key.split("|")
    out = {}
    for p in parts[TWO:]:
        k, v = p.split("=", ONE)
        out[k] = int(v) if k == "H" else v
    return out


def entry(key):
    e = _PLANS.get(key)
    if e is None:
        raise NnxError("E_STATE", "", f"nnx_tfm metal: no plan for key {key!r} in this process (plan it first)")
    return e


# ================================================================ compile
def library(e):
    """The compiled library of a plan entry (cached by source sha256; compiled lazily, thread-safe)."""
    lib = _LIBS.get(e.generated.sha256)
    if lib is None:
        with _LOCK:
            lib = _LIBS.get(e.generated.sha256)
            if lib is None:
                t0 = time.perf_counter()
                lib = torch.mps.compile_shader(e.generated.source)
                e.compile_s = time.perf_counter() - t0
                _LIBS[e.generated.sha256] = lib
    return lib


def _pipeline_props(e, lib):
    out = {}
    for name, k in e.generated.kernels.items():
        kk = getattr(lib, name)
        tgb = int(kk.static_thread_group_memory_length)
        want = CF._arrays_bytes(k.tg_arrays)
        out[name] = {"max_threads_per_threadgroup": int(kk.max_threads_per_threadgroup),
                     "thread_execution_width": int(kk.thread_execution_width),
                     "static_thread_group_memory_length": tgb, "formula_bytes": want, "threads": k.threads,
                     "bindings": len(k.bindings)}
    return out


def compile_check(e):
    """Compile (eagerly) and read the pipeline properties. Returns None or the 'compile failed' reason."""
    try:
        lib = library(e)
        e.pipeline = _pipeline_props(e, lib)
    except Exception as ex:  # noqa: BLE001
        first = str(ex).strip().splitlines()
        return "compile failed: " + (first[ZERO] if first else repr(ex))
    for name, p in e.pipeline.items():
        if p["max_threads_per_threadgroup"] < p["threads"]:
            return (f"compile failed: pipeline {name} allows {p['max_threads_per_threadgroup']} threads per threadgroup, "
                    f"needs {p['threads']}")
        if p["static_thread_group_memory_length"] > hw.TG_MEM_BYTES:
            return f"compile failed: pipeline {name} uses {p['static_thread_group_memory_length']} B threadgroup memory"
    return None


# ================================================================ plan one block configuration
def _treq_key(tuning):
    """A hashable stand-in for a tuning request (None / Tuning / dict / JSON text)."""
    if tuning is None or isinstance(tuning, CF.Tuning):
        return tuning
    if isinstance(tuning, (str, bytes)):
        tuning = json.loads(tuning)
    return ("flat", json.dumps(CF._flatten(tuning), sort_keys=True, default=str))


def plan_block(shape, run, tuning=None, tuning_source=None, compile_now=True):
    """(PlanEntry or None, reason or None). run.n_max sets the compile-time n bound. tuning: Tuning (as is), dict / JSON (applied
    first, default_for re-fits the rest), None (default_for). Memoized by (shape, run, tuning request) (§2.3: plan once per
    shape, a dict lookup after that); the memo also holds refusals."""
    mk = (shape, run, _treq_key(tuning), bool(compile_now))
    hit = _BLOCK_MEMO.get(mk)
    if hit is not None:
        key, why = hit
        return (_PLANS[key], None) if key is not None else (None, why)
    e, why = _plan_block(shape, run, tuning, tuning_source, compile_now)
    with _LOCK:
        _BLOCK_MEMO[mk] = (e.key if e is not None else None, why)
    return e, why


_FRAG = []
REG_FORM_FIELDS = ("ln_mm.reg_form", "ffn.reg_form", "ff2.reg_form")


def frag_layout_ok():
    """Verify C7: the register forms (ln_mm / ffn / ff2 .reg_form) read LayerNorm statistics through an assumed lane layout of
    simdgroup_float8x8::thread_elements() (measured on the M5 Pro, the layout MLX uses). Once per process a probe kernel
    (gen.frag_probe_source) loads a known tile and reports what each lane holds; True iff it matches nnx_frag_row / col. When it
    does not (another GPU family), plan_block turns the register forms off (the threadgroup forms do not depend on it)."""
    if not _FRAG:
        ok, why = False, ""
        try:
            lib = torch.mps.compile_shader(gen.frag_probe_source())
            n = hw.MMA * hw.MMA
            m = torch.arange(n, dtype=torch.float32, device="mps")
            per = hw.MMA // TWO
            out = torch.full((hw.SIMD * per,), -ONE, dtype=torch.float32, device="mps")
            lib.nnx_frag_probe(m, out, threads=[hw.SIMD], group_size=[hw.SIMD])
            torch.mps.synchronize()
            o = out.cpu().view(hw.SIMD, per).tolist()
            bad = [ln for ln, (r, c, v0, v1) in enumerate(o)
                   if v0 != r * hw.MMA + c or v1 != r * hw.MMA + c + ONE]
            cover = {(int(r), int(c) + e) for r, c, _, _ in o for e in (ZERO, ONE)}
            ok = not bad and len(cover) == n
            why = "" if ok else f"lanes {bad[:TWO + TWO]} differ, {len(cover)} of {n} elements covered"
        except Exception as ex:  # noqa: BLE001
            why = f"probe failed: {type(ex).__name__}: {ex}"
        _FRAG.append((ok, why))
    return _FRAG[ZERO]


def _plan_block(shape, run, tuning, tuning_source, compile_now):
    if not available():
        return None, "metal unavailable"
    tun = CF.resolve_tuning(shape, run, tuning)
    if any(tun.get(f) for f in REG_FORM_FIELDS):
        lay_ok, lay_why = frag_layout_ok()
        if not lay_ok:                   # verify C7: never run a register form on a GPU whose fragment layout differs
            warnings.warn(f"nnx_tfm metal: register forms off ({lay_why})", stacklevel=TWO)
            tun = tun.override({f: False for f in REG_FORM_FIELDS})
    ok, why, pinfo = CF.validate(shape, run, tun)
    if not ok:
        return None, why
    if tun.save.attn == "probs":
        return None, "unsupported: save.attn = probs is not implemented yet (step 2)"
    key = make_key(shape, tun, run.n_max, run.Cp)
    e = _PLANS.get(key)
    if e is None:
        try:
            g = gen.generate_ex(shape, tun, run.n_max, c_pad=run.Cp, paths=pinfo["path"])
        except ValueError as ex:
            return None, f"tuning: {ex}"
        why = gen.bindings_reason(g)          # the bindings counted once, from the generated kernels (KernelInfo.bindings)
        if why:
            return None, why
        e = PlanEntry(key=key, shape=shape, n_max=run.n_max, c_pad=run.Cp, tuning=tun, paths=pinfo["path"],
                      path_notes=pinfo["path_notes"],
                      generated=g, tuning_source=tuning_source or ("default" if tuning is None else "given"))
        if compile_now:
            why = compile_check(e)
            if why:
                return None, why
        _PLANS[key] = e
    return e, None


def impl_paths(e):
    """{kernel: 'fast' | 'tiled'} for the kernels that run (ff2: see path_notes, fused into ffn / part of the tiled FFN chain /
    F4; bwd_ffn / bwd_qkv: the step-2 register form or the tiled chain; bwd_attn: the fast G2 or the streaming PHA + PHB)."""
    return {k: p for k, p in e.paths.items() if k in CF.KERNELS_RUN}


def _env_info():
    return {"torch": torch.__version__, "macos": platform.mac_ver()[ZERO], "machine": platform.machine(),
            "nnx_tfm": S.VERSION}


def entry_info(e, run, train):
    return {"shape": e.shape.to_dict(), "run": run.to_dict(), "train": train, "tuning": e.tuning.to_flat(),
            "tuning_sha256": e.tuning.sha256(), "tuning_source": e.tuning_source, "path": impl_paths(e),
            "planned_path": dict(e.paths), "path_notes": dict(e.path_notes), "source_sha256": e.generated.sha256,
            "key": e.key, "gate_sha256": e.generated.gate[TWO], "compile_s": e.compile_s, "pipeline": e.pipeline}


# ================================================================ models
@dataclasses.dataclass
class ModelCfg:
    shape: CF.BlockShape
    requested: str                 # torch / metal / auto
    tuning_req: object             # None / dict / Tuning / "cached" / "tune"
    env_tuning: dict
    env_disable: bool
    rsilu_backend: str
    prepared: dict = dataclasses.field(default_factory=dict)   # (C, K, n_max, B bucket, train) -> (Tuning, source) (verify T4/T5)


def register_model(shape, requested, tuning_req, rsilu_backend):
    """Read the environment once (§2.1), register the model's configuration; returns its token (a plain string)."""
    env_t = os.environ.get("NNX_METAL_TUNING", "")
    env_tuning = json.loads(env_t) if env_t.strip() else {}
    env_disable = os.environ.get("NNX_METAL_DISABLE", "") not in ("", "0")
    treq = tuning_req
    if isinstance(treq, CF.Tuning):
        treq_key = treq.to_flat()
    elif isinstance(treq, (str, bytes)) and treq not in ("cached", "tune"):
        treq = json.loads(treq)
        treq_key = treq
    else:
        treq_key = treq
    body = json.dumps({"shape": shape.to_dict(), "req": requested, "tun": treq_key, "env": env_tuning, "dis": env_disable,
                       "rs": rsilu_backend}, sort_keys=True, default=str)
    token = "m" + hashlib.sha256(body.encode()).hexdigest()[:LM.KEY_HASH_CHARS]
    with _LOCK:
        if token not in _MODELS:
            _MODELS[token] = ModelCfg(shape=shape, requested=requested, tuning_req=treq, env_tuning=env_tuning,
                                      env_disable=env_disable, rsilu_backend=rsilu_backend)
            _INFO[token] = {"requested": requested, "used": None, "reason": "not planned yet",
                            "env": {"NNX_METAL_TUNING": env_tuning, "NNX_METAL_DISABLE": env_disable}}
    return token


def _prepared_key(run, train):
    from .tune import b_bucket
    return (run.C, run.K, run.n_max, b_bucket(run.B), bool(train))


def _model_tuning(mc, shape, run, allow_tune, train=False):
    """The Tuning of one model forward: prepared (metal_prepare of this (C, K, n_max, B bucket, train)), else the cache entry of
    (shape, run, train) (metal_tuning "cached" / "tune"), else tuned now (allow_tune), else the default. train selects the
    training- or inference-kernel entry (verify T4: the model entry always looked up the training entry)."""
    from .tune import lookup as tlookup, tune as ttune
    req = mc.tuning_req
    src = "default"
    base = CF.Tuning.default_for(shape, run)
    pk = _prepared_key(run, train)
    from .tune import LAST_LOOKUP as TLL, tail_guard_why, entry_rows_checked
    if pk in mc.prepared:
        base, src = mc.prepared[pk]
        # fix round 2 (R5): a prepared tuned / cached Tuning serves its whole B bucket only up to the segments its tune checked
        why = tail_guard_why(shape, run, base, entry_rows_checked(shape, run, bool(train)), bool(train)) \
            if src in ("cache", "tuned") else None
        if why is not None:
            base, src = CF.Tuning.default_for(shape, run), f"default ({why})"
    elif req in ("cached", "tune"):
        hit = tlookup(shape, run, train=bool(train))
        if hit is not None:
            base, src = hit, "cache"
        elif TLL.get("tail_guard"):     # fix round 2 (R5): never re-tune for this; the default, reason logged
            src = f"default ({TLL.get('why')})"
        elif req == "tune" and allow_tune:
            base, src = ttune(shape, run, train=bool(train)), "tuned"
        else:
            src = "default (not prepared)" if req == "tune" else "default (no cache entry)"
    if isinstance(req, CF.Tuning):
        tun, src = req, "given"
        if mc.env_tuning:
            tun, src = tun.override(mc.env_tuning), src + " + NNX_METAL_TUNING"
        return tun, src
    over = {}
    if isinstance(req, dict):
        over.update(CF._flatten(req))
        src += " + overrides"
    if mc.env_tuning:
        over.update(CF._flatten(mc.env_tuning))
        src += " + NNX_METAL_TUNING"
    if not over:
        return base, src
    if src.startswith("default"):        # overrides first, then default_for re-fits only the fields not given (§3.2)
        return CF.Tuning.default_for(shape, run, overrides=over), src
    return base.override(over), src      # a cached / tuned Tuning: the overrides on top, as given


def _warn_once(token, reason):
    k = (token, reason.split(":")[ZERO])
    if k not in _WARNED:
        _WARNED.add(k)
        warnings.warn(f"nnx_tfm: block_backend 'auto' uses the PyTorch block ({reason})", stacklevel=TWO + TWO)


def plan_model_eager(token, B, C, K, train, device, dtype, dropout, functorch, allow_tune=False):
    """The planner behind plan_model / metal_prepare. Returns the key, or "" for the PyTorch path."""
    mc = _MODELS.get(token)
    if mc is None:
        raise NnxError("E_STATE", "", f"nnx_tfm metal: model token {token!r} not registered in this process")
    info = _INFO[token]
    mk = (token, B, C, K, bool(train), device, dtype, bool(dropout), bool(functorch), bool(allow_tune))
    hit = _MODEL_MEMO.get(mk)
    if hit is not None:                  # planned before: refresh the info, same decision (§2.3: a dict lookup)
        key, snap = hit
        with _LOCK:
            info.clear()
            info.update(snap)
        return _decide(token, mc, key, snap["reason"])
    why = None
    if mc.env_disable:
        why = "metal unavailable: NNX_METAL_DISABLE is set"
    elif not available():
        why = "metal unavailable"
    elif device != "mps":
        why = f"device: {device}"
    elif dtype != "torch.float32":
        why = f"dtype: {dtype}"
    elif dropout:
        why = "dropout: dropout or attn_dropout > 0 in training mode"
    elif functorch:
        why = "functorch: inside a torch.func transform"
    elif train and not frag_layout_ok()[ZERO]:
        # step 2: every backward row kernel (bwd_ffn, bwd_qkv, bwd_mm) reads 8x8 fragments through the probed lane layout
        why = f"unsupported: the backward kernels need the probed simdgroup fragment layout ({frag_layout_ok()[ONE]})"
    e = None
    run = None
    if why is None:
        shape = mc.shape
        run = CF.RunShape(B=B, C=C, K=K)
        tun, src = _model_tuning(mc, shape, run, allow_tune, train)
        e, why = plan_block(shape, run, tun, tuning_source=src)
    with _LOCK:
        info.clear()
        info.update({"requested": mc.requested, "env": {"NNX_METAL_TUNING": mc.env_tuning, "NNX_METAL_DISABLE": mc.env_disable},
                     "rsilu_backend": mc.rsilu_backend, "rsilu_backend_in_block": "not used (the gates are in the fused kernels)"})
        if e is not None:
            info.update(entry_info(e, run, train))
            info["tuning_source"] = src          # this request's source (a PlanEntry keeps the source of its first planning)
            info["used"], info["reason"] = "metal", None
        else:
            info["used"], info["reason"] = "torch", why
        key = e.key if e is not None else ""
        _MODEL_MEMO[mk] = (key, dict(info))
    return _decide(token, mc, key, why)


def forget_model_plans():
    """Drop the per-model planning memo (_MODEL_MEMO). tune.configure / tune.store call it: model tokens are hashes of the model
    configuration, so two models with the same configuration share memo entries, and a plan made before the cache path or the
    cache contents changed would otherwise be served again (found by T15f model, step 1b round 2). Prepared Tunings
    (metal_prepare) and block plans stay; a graph that torch.compile already traced keeps the key it traced."""
    with _LOCK:
        _MODEL_MEMO.clear()


def _decide(token, mc, key, why):
    if not key:
        if mc.requested == "metal" and not mc.env_disable:     # NNX_METAL_DISABLE=1 means "torch" (§2.1): no error
            raise NnxError("E_UNSUPPORTED", "block_backend", why)
        if mc.requested != "default":          # step 4 (S4-3 (b)): the default never warns
            _warn_once(token, why)
        return ""
    return key


@torch._dynamo.assume_constant_result
def plan_model(token, B, C, K, train, device, dtype, dropout, functorch):
    """plan_model_eager under dynamo: called once while tracing, its result (a str) is a graph constant (§2.3)."""
    return plan_model_eager(token, B, C, K, train, device, dtype, dropout, functorch)


def model_info(token):
    return json.loads(json.dumps(_INFO.get(token, {}), default=str))


def prepare_model(token, B, C, K, train, device, dtype):
    """metal_prepare: plan (and tune when the model asked for "tune") eagerly."""
    mc = _MODELS[token]
    run = CF.RunShape(B=B, C=C, K=K)
    with _LOCK:                          # a new prepared Tuning changes the plans of this model: forget its memo entries
        for k in [k for k in _MODEL_MEMO if k[ZERO] == token]:
            del _MODEL_MEMO[k]
    pk = _prepared_key(run, train)
    if mc.tuning_req == "tune" and pk not in mc.prepared:
        from .tune import lookup as tlookup, tune as ttune
        from .tune import LAST_LOOKUP as TLL
        hit = tlookup(mc.shape, run, train=bool(train))
        if hit is not None:
            mc.prepared[pk] = (hit, "cache")
        elif TLL.get("tail_guard"):     # fix round 2 (R5): the entry exists but does not cover this B: default, no re-tune
            mc.prepared[pk] = (CF.Tuning.default_for(mc.shape, run), f"default ({TLL.get('why')})")
        else:
            mc.prepared[pk] = (ttune(mc.shape, run, train=bool(train)), "tuned")
    return plan_model_eager(token, B, C, K, train, device, dtype, False, False, allow_tune=True)


def dump_source(key, path):
    """Write the generated Metal source of a plan key to path."""
    e = entry(key)
    with open(path, "w", encoding="utf-8") as f:
        f.write(e.generated.source)
    return path
