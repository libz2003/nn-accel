"""PyTorch modules for nnx-tfm models (DESIGN.md §1, §5.6, §6.1): TfmModel (context tokens + optional candidate tokens) and
MlpModel, plus export / load / param_groups.

The math is the one of DESIGN.md §5.2 (same tokens, attention rule, FFN, pooling and heads). In float32 training the sum order,
fusion and TF32 follow PyTorch. Two test modes:
  model.double()                      float64 reference: no float32 rounding anywhere; the rswiglu / qswiglu gates are RSiLU /
                                      QSiLU in double, s(a) * c (the real-number function; the spec's gates are float32 versions)
  model.double(); model.emulate_f32 = True
                                      float64, and every value the spec stores as float32 (§5.1) is rounded to float32 there
                                      (tok, LN outputs, qkv, attention output, FFN hidden, residuals, lnf outputs, pool, outputs),
                                      and the rswiglu / qswiglu gate is the spec's float32 gate exactly (rswiglu_f32_exact /
                                      qsilu.py's qswiglu_f32_exact: a' = f32(a), c' = f32(c), every operation of rsilu_f /
                                      qsilu_f and the product rounded to float32): then it differs from the JS / C results only
                                      through the order of double sums.
Default FFN (common/spec/schema.json, since 1.2.0): qswiglu, the QSiLU gate of ../common/rsilu/python/qsilu.py (imported by file path as module
'qsilu'); rswiglu uses ../common/rsilu/python/rsilu.py (module 'rsilu'). Training (float32) uses those libraries' float32 backends (metal
on MPS, eager on CPU and under torch.compile): the gate of §5.2 on the float32 ff1 outputs, up to the backends' own notes (Metal
flushes float32 subnormals; inductor may fuse mul + add under torch.compile). The qswiglu training gate (CPU eager, float32) is
the gate the Wizard RT02 transformer was trained with, bit for bit (common/tests/t11_qswiglu.js part a). rsilu_backend= selects the
backend of either library ("auto", "metal", "eager", "naive").
MLP activations: relu (the default), rsilu (rsilu.py's RSiLU) and, since 1.4.0, qsilu (qsilu.py's QSiLU). The spec computes both
in double (rsilu_d / qsilu_d, the canonical double versions) and stores the result as float32; so the float64 modes above use the
library function on float64 tensors (eager / naive on CPU: the canonical double result, bit for bit), and emulate_f32 rounds it
to float32 afterwards. Training in float32 uses the float32 backends (the float32 function: close to, not equal to, the spec).
Since 1.6.0 also tanh: the spec's act "tanh" is RTanh, the rational double function of ../common/rtanh/python/rtanh.py (imported
by file path as module 'rtanh'), not libm's or torch's tanh. A float64 tensor (model.double(), emulate_f32) goes through the
library's rtanh_torch (float64 torch ops; eager on the CPU the canonical double result, bit for bit; its backward is
grad * (1 - t*t) with t the forward result); a tensor of any other dtype goes through torch.tanh (float32 training on the CPU
and on MPS, torch.compile; close to, not equal to, the spec's float32 store).
"""

import collections
import functools
import importlib.util
import math
import os
import sys
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import io as IO
from . import spec as S
from .spec import NnxError

__all__ = ["TfmModel", "MlpModel", "export", "load", "param_groups", "model_from_config", "rsilu_module", "qsilu_module", "Out",
           "rswiglu_f32_exact", "qswiglu_f32_exact"]
__all__ += ["rtanh_module"]                # the MLP act tanh
__all__ += ["RMSNorm", "NORM_KINDS"]          # step 2b
__all__ += ["DEFAULT_BLOCK_BACKEND"]       # step 4

_HERE = os.path.dirname(os.path.abspath(__file__))
_RSILU_PY = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "common", "rsilu", "python", "rsilu.py"))
_QSILU_PY = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "common", "rsilu", "python", "qsilu.py"))
_RTANH_PY = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "common", "rtanh", "python", "rtanh.py"))
# rtanh_module()'s probe values: +-0, two tiny values, magnitudes from 0.5 to 17.5 (both signs), c = 19.0625 and minus the
# double above c, 1e300, +-inf
_RTANH_PROBES = (0.0, -0.0, 1e-300, 2.5e-8, 0.5, -1.25, 3.0, 9.0109, -15.7, 17.5, 19.0625, -19.062500000000004, 1e300,
                 float("inf"), float("-inf"))

Out = collections.namedtuple("Out", ["cand", "ctx"])


# The gate state survives a reload of this module (2026-11-26, library still 1.5.1). It lives in a holder dict on the
# package, nnx_tfm._model_gate_state (_G), because both kinds of reload execute this file again in the same module dict:
# importlib.reload keeps the dict's names, IPython's %autoreload (its superreload) clears the dict first. Each name below
# is set from the holder only when the dict does not have it (the first execution, or after a clear), so a plain reload
# writes none of them and cannot overwrite a module that another thread publishes meanwhile; the loaders and the at-fork
# hook write through to the holder. Gate models built before a reload keep working (their forwards read _QS / _RS /
# _TS), a reload while another thread holds the lock keeps that lock, and the at-fork hook is registered once per module
# dict. A
# second import of this file under a new module object (its sys.modules entry removed first) shares the holder and
# registers its own hook; in a forked child all hooks end on one new lock. Not kept: the holder itself when the package's
# own dict is cleared (a superreload of nnx_tfm; see _load_gate). Before 2026-11-26 a reload set _QS / _RS back to None,
# and since the lock came in (1.5.1, 2026-11-25) each reload also made a new lock and registered one more hook.
_PKG = sys.modules[__name__.rpartition(".")[0]]   # the package nnx_tfm (a superreload keeps __name__)
_G = vars(_PKG).get("_model_gate_state")
if _G is None:
    _G = {"rs": None, "qs": None, "ts": None, "lock": threading.RLock(), "loading": {}, "hooks": set(), "child_pid": None}
    _PKG._model_gate_state = _G
# The slot of the third library, rtanh (the MLP act tanh): a holder made in this process by a version of this file that had
# no such slot (one executed before a reload brought this version in) gets it here, empty; its other entries stay.
_G.setdefault("ts", None)
# _RS: the checked rsilu module (set by rsilu_module(); the forward passes only read this global: torch.compile friendly);
# _QS: the checked qsilu module (set by qsilu_module(); the same); _TS: the checked rtanh module (set by rtanh_module(); the
# same).
if "_RS" not in globals():
    _RS = _G["rs"]
if "_QS" not in globals():
    _QS = _G["qs"]
if "_TS" not in globals():
    _TS = _G["ts"]
# One lock for the gate libraries rsilu and qsilu (1.5.1) and rtanh (1.6.0): the first load of any of them runs under it,
# so a library file executes once (again only after an execution raised, and afresh in a child forked while another
# thread was executing it), no other thread sees or publishes a half-executed module (except where a half module stays in
# sys.modules: the cases of _load_gate's "Not covered" list; a later load then gets it), and one loader at a time saves
# and restores sys.dont_write_bytecode. An RLock: a load by the executing thread itself (a signal handler, trace or profile
# function or finalizer during that execution) gets in instead of deadlocking, and raises NnxError E_STATE (see
# _import_by_path; 2026-11-26: up to then it got the half-executed module and could publish it for every thread). Once set,
# _RS / _QS / _TS keep their module object, and the loaders' fast path reads them without the lock.
if "_GATE_LOCK" not in globals():
    _GATE_LOCK = _G["lock"]
# The library executions in flight (2026-11-26): name -> (module, the sys.dont_write_bytecode to restore, the ident of the
# executing thread), written by _import_by_path under _GATE_LOCK before the file executes and removed at the start of its
# finally clause (before the flag is restored), also when it raises: the re-entry guard and the at-fork repair read it. One
# asynchronous exception (KeyboardInterrupt)
# during the execution cannot leave a stale record. On CPython 3.14.7 without a trace, profile or sys.monitoring callback
# written in Python, a second one inside the cleanup can leave a half module in sys.modules but no stale record; a stale
# record needs such a callback on this frame, and then every later load of that library in the process raises E_STATE.
if "_LOADING" not in globals():
    _LOADING = _G["loading"]


def _new_gate_lock_after_fork():
    """Run in a forked child by the at-fork hook (_after_fork_in_child). The child gets a new, free _GATE_LOCK (1.5.1), so a
    fork while another thread holds the lock never leaves the child waiting for a thread it does not have; the first hook
    to run in the child makes it (keyed by the child's pid in the holder) and every other copy of this module reuses it, so
    all copies end on one lock (2026-11-26). A library that another thread of the parent was executing (a _LOADING record
    owned by a thread other than the forking one) is half executed in the child: its sys.modules entry is removed, so the
    child's first load executes the file afresh, and sys.dont_write_bytecode gets back the value it had before the
    outermost such execution (2026-11-26; before that the half module stayed (mostly unusable: an error at load or at
    the first forward), and the child kept the flag True). An execution owned by the forking thread itself (a fork from
    its own trace function) goes on in the child as in the parent, so its record stays."""
    global _GATE_LOCK
    pid = os.getpid()
    if _G["child_pid"] != pid:
        _G["lock"], _G["child_pid"] = threading.RLock(), pid
    _GATE_LOCK = _G["lock"]
    me, keeps = threading.get_ident(), []
    for name, (mod, keep, owner) in list(_LOADING.items()):   # insertion order: the outermost execution first
        if owner == me:
            continue
        if sys.modules.get(name) is mod:
            del sys.modules[name]
        del _LOADING[name]
        keeps.append(keep)
    if keeps:
        sys.dont_write_bytecode = keeps[0]


def _after_fork_in_child():
    """The function registered with os.register_at_fork(after_in_child=...). It looks _new_gate_lock_after_fork up by name
    at each fork, so after a reload the current definition runs (a registered function cannot be unregistered)."""
    _new_gate_lock_after_fork()


# Once per module dict: a reload (plain or superreload) keeps the dict object, a second import makes a new one. The
# registered function keeps its dict alive, so a registered id is never reused by another dict.
if id(globals()) not in _G["hooks"] and hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
    _G["hooks"].add(id(globals()))


def _import_by_path(name, path):
    """The file path imported as module name, or the module already in sys.modules[name] (whatever put it there). Called only
    by rsilu_module() / qsilu_module() / rtanh_module() (1.6.0) under _GATE_LOCK (1.5.1): within nnx_tfm the file executes
    once per process (again only after an execution raised, and afresh in a child forked while another thread was executing
    it), and the save / restore of sys.dont_write_bytecode around it is never interleaved with
    another library's. Imports of 'rsilu' / 'qsilu' / 'rtanh' by other code are outside the lock. On failure only the entry this
    call put into sys.modules is removed. A load of a library by the thread that is executing it (a signal handler, trace
    or profile function or finalizer during that execution; the RLock lets it in) raises NnxError E_STATE instead of
    returning the half-executed module (2026-11-26); a load of another library from there is a normal first load. The
    _LOADING record is written before the sys.modules entry and the flag, and removed at the start of the finally clause
    (before the flag is restored), also when it raises, so a fork from
    another thread at any point of the execution finds it (_new_gate_lock_after_fork). The record dict is held in a local:
    a superreload of this module by another thread during the execution clears the module's names, and the cleanup must
    still remove the record (a stale one would make every later load raise E_STATE)."""
    loading = _LOADING
    if name in loading:
        raise NnxError("E_STATE", "", f"gate library {name!r} loaded again by the thread that is executing it (a signal "
                       "handler, trace or profile function or finalizer during that execution); load the gate before "
                       "such code runs")
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        keep = sys.dont_write_bytecode  # ../common/rsilu, ../common/rtanh: read-only, no __pycache__ there (review R7)
        try:
            loading[name] = (mod, keep, threading.get_ident())
            sys.modules[name] = mod
            sys.dont_write_bytecode = True
            spec.loader.exec_module(mod)
        except BaseException:
            if sys.modules.get(name) is mod:
                del sys.modules[name]
            raise
        finally:
            try:
                loading.pop(name, None)
            finally:
                sys.dont_write_bytecode = keep
    return mod


def rsilu_module():
    """The rsilu library (../common/rsilu/python/rsilu.py) as module 'rsilu' (reuses an already imported one), with its
    coefficients checked against the rswiglu definition (DESIGN.md §2.7). Models that use RSiLU call it when built and, from
    1.5.1, when unpickled (_load_gate). The first load holds _GATE_LOCK (1.5.1): threads that build or unpickle gate models at
    once wait for one complete, checked module; afterwards a call only reads _RS. A forked child gets a new lock and
    executes afresh a library that another thread was executing at the fork (see _new_gate_lock_after_fork)."""
    global _RS
    if _RS is None:
        with _GATE_LOCK:
            if _RS is None:
                mod = _import_by_path("rsilu", _RSILU_PY)
                IO.check_rsilu_coeffs(mod.N_COEF, mod.D_COEF, mod.TMAX)
                _RS = _G["rs"] = mod
    return _RS


def qsilu_module():
    """The QSiLU part of the rsilu library (../common/rsilu/python/qsilu.py) as module 'qsilu' (reuses an already imported one), with its
    constant checked against the qswiglu definition (DESIGN.md §2.7, 1.2.0: a and its float32 rounding, the guard). Models that
    use QSiLU (ffn.kind qswiglu, the default; the MLP act qsilu, 1.4.0) call it when built and, from 1.5.1, when unpickled
    (_load_gate). The first load holds _GATE_LOCK (1.5.1): threads that build or unpickle gate models at once wait for one
    complete, checked module; afterwards a call only reads _QS. A forked child gets a new lock and executes afresh a library
    that another thread was executing at the fork (see _new_gate_lock_after_fork)."""
    global _QS
    if _QS is None:
        with _GATE_LOCK:
            if _QS is None:
                mod = _import_by_path("qsilu", _QSILU_PY)
                IO.check_qsilu_consts(mod.A, mod.TMAX)
                if IO.f32hex(mod.A_F32) != IO.QSILU_A_F32_HEX or mod.A_F32 != float(np.float32(mod.A)):
                    raise NnxError("E_UNSUPPORTED", "", "qsilu.py A_F32 differs from the qswiglu definition (DESIGN.md §2.7)")
                _QS = _G["qs"] = mod
    return _QS


def rtanh_module():
    """The rtanh library (../common/rtanh/python/rtanh.py) as module 'rtanh' (reuses an already imported one), checked
    against the tanh definition (DESIGN.md §2.7, 1.6.0): its constants c, p0..p9, q0..q10 against io's hex literals
    (io.check_rtanh_consts), then the library's own check_consts (its constants, the forms they are written in and
    ../common/rtanh/rtanh.json, bit for bit), and it must have rtanh_torch, whose result on _RTANH_PROBES must equal rtanh_ref's
    bit for bit (this eager call also builds its autograd.Function class before any forward, so that a compiled float64
    forward only calls it). Models with the MLP act tanh call it when built and when unpickled (_load_gate); their forward
    uses the module only for float64 tensors (MlpModel.activation). The first load
    holds _GATE_LOCK, as for rsilu and qsilu: threads that build or unpickle tanh models at once wait for one complete,
    checked module; afterwards a call only reads _TS. A forked child gets a new lock and executes afresh a library that
    another thread was executing at the fork (see _new_gate_lock_after_fork)."""
    global _TS
    if _TS is None:
        with _GATE_LOCK:
            if _TS is None:
                mod = _import_by_path("rtanh", _RTANH_PY)
                IO.check_rtanh_consts(mod.C, mod.P, mod.Q)
                try:
                    mod.check_consts()
                except ValueError as e:                     # rtanh.RTanhConstantsError is a ValueError
                    raise NnxError("E_UNSUPPORTED", "", f"rtanh.py: {e} (DESIGN.md §2.7)") from None
                if not callable(getattr(mod, "rtanh_torch", None)):
                    raise NnxError("E_UNSUPPORTED", "", "rtanh.py has no rtanh_torch")
                # one eager call before the module is published: rtanh_torch builds its autograd.Function class on its
                # first call, which torch.compile(fullgraph=True) cannot trace; the forward then only calls it. The probe
                # values must equal the library's numpy reference bit for bit.
                pr = np.array(_RTANH_PROBES, dtype=np.float64)
                got = mod.rtanh_torch(torch.from_numpy(pr.copy())).numpy()
                if got.view(np.uint64).tolist() != np.asarray(mod.rtanh_ref(pr), dtype=np.float64).view(np.uint64).tolist():
                    raise NnxError("E_UNSUPPORTED", "", "rtanh.py: rtanh_torch differs from rtanh_ref on the probe values")
                _TS = _G["ts"] = mod
    return _TS


def _load_gate(kind):
    """The gate library that an FFN kind (TfmModel) or an MLP act (MlpModel) needs, loaded and checked: rswiglu / rsilu ->
    rsilu_module(), qswiglu / qsilu -> qsilu_module(), tanh (the MLP act, 1.6.0) -> rtanh_module() (in every dtype: a float32
    model can be made float64 later); nothing for relu / swiglu. The forward passes only read _RS / _QS / _TS
    (torch.compile fullgraph), so every route that makes a model calls this: the constructors, and __setstate__ for the routes
    that skip them (torch.load of a whole model, pickle, copy.deepcopy / copy.copy, a spawned process; 1.5.1). A missing or
    broken library raises here, at build or load time, never at the first forward; with several threads at once too (the
    first load holds _GATE_LOCK, 1.5.1). A load by the thread that is executing the library (a signal handler, trace or
    profile function or finalizer during that execution) raises NnxError E_STATE; raised out of a signal handler or trace
    function it also fails the outer load, and the next load starts afresh (2026-11-26). A child forked while another thread
    was executing the library executes it afresh at its first load (2026-11-26). Not covered: a library module that other
    code put into sys.modules; a superreload of nnx_tfm.model while another thread's first load is executing the library
    (that load can raise NameError, the module's names being cleared meanwhile, and leave sys.dont_write_bytecode True;
    its record is still removed, so the next load works); asynchronous exceptions (KeyboardInterrupt) delivered inside
    _import_by_path's cleanup (its except and finally clauses) when two come microseconds apart, when one comes after the
    library's own execution raised, or when one comes while a trace, profile or sys.monitoring callback written in Python
    (a debugger, a coverage tool, the profile module) runs on that frame: a half module can stay in sys.modules, a stale
    _LOADING record can make every later load of that library raise E_STATE, or sys.dont_write_bytecode can stay True
    (which of these depends on the case); a fork by another thread inside _import_by_path's
    cleanup, after the record is removed and before the flag is restored: the child keeps sys.dont_write_bytecode True (it
    writes no bytecode; the module is complete, or already out of sys.modules when the execution raised); in a child
    forked by the executing thread itself (from its own trace function), any thread that loads that library before that
    execution ends gets the same E_STATE; and a reload of the package nnx_tfm itself that clears
    the package's namespace (IPython's superreload of nnx_tfm/__init__.py): the holder _model_gate_state is lost. The
    model module keeps working with the state it has; its next execution (a reload of nnx_tfm.model) starts a new holder
    and registers one more at-fork hook, and after a superreload of it _QS / _RS / _TS are None until the next load and the
    lock is new, as every reload of 1.5.1's first version did. A reload of nnx_tfm.model alone keeps the state."""
    if kind in ("rswiglu", "rsilu"):
        rsilu_module()
    elif kind in ("qswiglu", "qsilu"):
        qsilu_module()
    elif kind == "tanh":
        rtanh_module()


def qswiglu_f32_exact(u, h):
    """The qswiglu gate of DESIGN.md §5.2 (4) (since 1.2.0) on a float64 tensor u = [a | c] (last dim 2h), bit for bit:
    a' = f32(a), c' = f32(c); hid = qsilu_f(a') * c' with every operation in float32 (a' = f32(QSILU_A) = 0x1.b4dd08p+0, the
    canonical order of qsilu.h). This is qsilu.py's qswiglu_f32_exact (computed in float64 with a float32 rounding after every
    op). Returns u's dtype (float32 values). Loads the qsilu library first (qsilu_module(); 1.5.1: callable in a process where no
    model was built; inside torch.compile(fullgraph=True) only once the library is loaded: the first load takes _GATE_LOCK,
    which dynamo does not trace); the forward passes call _qswiglu_f32_exact, which only reads _QS."""
    qsilu_module()
    return _qswiglu_f32_exact(u, h)


def _qswiglu_f32_exact(u, h):
    """qswiglu_f32_exact without the load (the emulate_f32 forward; _QS is set when the model is built or unpickled)."""
    return _QS.qswiglu_f32_exact(u[..., :h], u[..., h:])


def _f32(t):
    """float64 tensor -> the same values rounded to float32 (nearest even), as float64."""
    return t.float().double()


def rswiglu_f32_exact(u, h):
    """The rswiglu gate of DESIGN.md §5.2 (4) (since 1.1.0) on a float64 tensor u = [a | c] (last dim 2h), bit for bit:
    a' = f32(a), c' = f32(c); hid = rsilu_f(a') * c' with every operation in float32 (float32 coefficients, the canonical Horner
    order of rsilu.h, t = min(|a'|, 1e6), y = (a' < 0 ? 0 : a') + R). Computed in float64 with a float32 rounding after every
    + - * /: for two float32 operands that equals the float32 operation (53 >= 2 * 24 + 2), independent of how PyTorch's float32
    kernels evaluate. Returns u's dtype (float32 values). The coefficients are the rsilu library's doubles rounded to float32
    (checked against the 9 float32 hex values of §2.7 by io.check_rsilu_coeffs when the module is loaded). Loads the rsilu
    library first (rsilu_module(); 1.5.1: callable in a process where no model was built; inside torch.compile(fullgraph=True)
    only once the library is loaded: the first load takes _GATE_LOCK, which dynamo does not trace); the forward passes call
    _rswiglu_f32_exact, which only reads _RS."""
    rsilu_module()
    return _rswiglu_f32_exact(u, h)


def _rswiglu_f32_exact(u, h):
    """rswiglu_f32_exact without the load (the emulate_f32 forward; _RS is set when the model is built or unpickled)."""
    a, c = _f32(u[..., :h]), _f32(u[..., h:])
    n = [_f32(torch.tensor(v, dtype=torch.float64)).item() for v in _RS.N_COEF]
    d = [_f32(torch.tensor(v, dtype=torch.float64)).item() for v in _RS.D_COEF]
    t = torch.where(a < 0, -a, a) + 0.0                      # |a'| (+0 for -0; NaN stays NaN)
    t = torch.where(t > 1e6, torch.full_like(t, 1e6), t)      # the guard (NaN > 1e6 is false: NaN stays)
    N = _f32(_f32(t * n[2]) + n[1])
    N = _f32(_f32(N * t) + n[0])
    D = _f32(_f32(t * d[5]) + d[4])
    for k in (3, 2, 1, 0):
        D = _f32(_f32(D * t) + d[k])
    R = _f32(_f32(-t * N) / D)
    y = _f32(torch.where(a < 0, torch.zeros_like(a), a) + R)
    return _f32(y * c).to(u.dtype)


def _ffn_act(kind, u, h, backend, exact_f32=False):
    if kind == "relu":
        return torch.relu(u)
    if kind == "swiglu":
        return F.silu(u[..., :h]) * u[..., h:]
    if kind == "qswiglu":
        if exact_f32:
            return _qswiglu_f32_exact(u, h)
        return _QS.qswiglu(u, backend=backend)
    if kind == "rswiglu":
        if exact_f32:
            return _rswiglu_f32_exact(u, h)
        return _RS.rswiglu(u, backend=backend)
    raise NnxError("E_VALUE", "ffn.kind", f"unknown FFN kind {kind!r}")


# ---------------------------------------------------------------- step 2b: RMSNorm (runs/metal-tfm/step2b/decisions.md S2B-1 (1), (2), (4))
NORM_KINDS = S.NORM_KINDS                       # = metal.config.NORM_KINDS = metal.reference.NORM_KINDS (unit-checked)
NORM_BIAS_DEFAULT = dict(S.NORM_BIAS_DEFAULT)   # {"layernorm": True, "rmsnorm": False} (1.5.0: from common/spec/schema.json's norm.bias)
# step 4 (runs/metal-tfm/step4/decisions.md S4-3, S4-1): block_backend not given = this table's entry for the model's
# norm. "auto": Metal when every parameter is on MPS (registered there, silent fallback, reason in
# block_backend_info()); "torch": 1.4.0's default. One entry can be reverted on its own (the training A/B, S4-4).
DEFAULT_BLOCK_BACKEND = {"layernorm": "auto", "rmsnorm": "auto"}
assert set(DEFAULT_BLOCK_BACKEND) == set(NORM_KINDS) and set(DEFAULT_BLOCK_BACKEND.values()) <= {"auto", "torch"}


class RMSNorm(nn.Module):
    """The block / final norm of a TfmModel whose norm.kind is rmsnorm (the config, or 1.4.0's keyword route
    norm="rmsnorm"): y = (x r) * weight, + bias when the bias is on, r = rsqrt(
    mean(x^2) + eps) over the last dim (torch's rms_norm with eps passed explicitly; S2B-1 (2)). weight starts at 1, bias at 0
    (no random draw: the generator stream is the LayerNorm model's). Its extra state (get_extra_state) is the int64 tensor
    [NORM_KINDS.index("rmsnorm"), bias on]: a strict load_state_dict of a LayerNorm module's state (no such key) fails with a missing
    key, an RMS state into a LayerNorm module with an unexpected key, a state of the other bias setting in set_extra_state, which
    compares VALUES in any dtype (state dicts copied with {k: v.float()} or v.double(), as the tests do, load)."""

    def __init__(self, d, eps, bias, device=None, dtype=None):
        super().__init__()
        self.normalized_shape = (int(d),)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(d), device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.zeros(int(d), device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        y = F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
        return y if self.bias is None else y + self.bias

    def get_extra_state(self):
        return torch.tensor([NORM_KINDS.index("rmsnorm"), int(self.bias is not None)], dtype=torch.int64)

    def set_extra_state(self, state):
        want = self.get_extra_state()
        ok = torch.is_tensor(state) and not state.is_complex() and tuple(state.shape) == tuple(want.shape)
        if ok:                                   # values, any real dtype: [1, 0] / [1, 1] exactly (float copies included)
            # device first, then dtype: torch 2.13's one-step .to("cpu", torch.float64) of an int64 MPS tensor returns the
            # integer's bits (1 -> 5e-324), and of a float32 MPS tensor raises (step 4, decisions S4-21 (1))
            ok = torch.equal(state.detach().to("cpu").to(torch.float64), want.to(torch.float64))
        if not ok:
            raise RuntimeError(f"RMSNorm.load_state_dict: state {state!r} is not this module's {want.tolist()} ([rmsnorm, bias "
                               f"{'on' if self.bias is not None else 'off'}]); a state of another norm kind or bias setting is refused")

    def extra_repr(self):
        return f"{self.normalized_shape}, eps={self.eps}, bias={self.bias is not None}"


def _norm_resolve(cfg, norm, norm_bias):
    """TfmModel's config and its norm / norm_bias keywords -> (the config to validate, legacy_bias). From 1.5.0 the config's norm
    block decides (S4-2); the keywords stay and must agree with it (ValueError otherwise). One route of 1.4.0 is kept (rule B,
    S4-8 (1)): a norm block that states nothing, or nothing but kind "layernorm" (no "bias"), yields to norm="rmsnorm"; then
    legacy_bias is the resolved bias (model.config keeps 1.4.0's form {kind, eps, bias}), else None."""
    if norm is not None and norm not in NORM_KINDS:
        raise ValueError(f"norm must be one of {NORM_KINDS} or None, got {norm!r}")
    if norm_bias is not None and not isinstance(norm_bias, bool):
        raise ValueError(f"norm_bias must be a bool or None, got {norm_bias!r}")
    if norm is None and norm_bias is None:
        return cfg, None                             # the config decides
    if not isinstance(cfg, dict) or ("norm" in cfg and not isinstance(cfg["norm"], dict)):
        return cfg, None                             # validate_arch reports the error
    nb = cfg.get("norm", {})
    if ("kind" in nb and nb["kind"] not in NORM_KINDS) or ("bias" in nb and not isinstance(nb["bias"], bool)):
        return cfg, None                             # validate_arch reports the error
    if norm == "rmsnorm" and nb.get("kind", NORM_KINDS[0]) == NORM_KINDS[0] and "bias" not in nb:
        bias = NORM_BIAS_DEFAULT["rmsnorm"] if norm_bias is None else norm_bias      # 1.4.0's keyword route (legacy)
        return dict(cfg, norm=dict(nb, kind="rmsnorm", **({"bias": True} if bias else {}))), bias
    kind = nb.get("kind", S.DEFAULT_NORM_KIND)
    bias = nb["bias"] if "bias" in nb else NORM_BIAS_DEFAULT[kind]
    if norm is not None and norm != kind:
        raise ValueError(f"norm={norm!r} contradicts the config's norm block {nb!r} (kind {kind!r})")
    if norm_bias is not None and norm_bias is not bias:
        if kind == NORM_KINDS[0] and not norm_bias:
            raise ValueError("norm: layernorm without bias is not built (step 2b, S2B-1 (1))")
        raise ValueError(f"norm_bias={norm_bias!r} contradicts the config's norm block {nb!r} (bias {bias})")
    return cfg, None


def _rms_params_of(params_of, model, blk):
    """model._forward_metal's params_of under a non-default norm: the 12 tensors, None RMS biases -> 0-element (S2B-1 (5))."""
    from .metal import norm_params
    return norm_params(params_of(blk), model, blk.ln1.weight)


class _Block(nn.Module):
    def __init__(self, d, H, dh, attn_bias, ffn_kind, h, ffn_bias, eps, dropout, attn_dropout, backend, device, dtype):
        super().__init__()
        kw = dict(device=device, dtype=dtype)
        g = S.ffn_gate(ffn_kind)
        self.ln1 = nn.LayerNorm(d, eps=eps, **kw)
        self.qkv = nn.Linear(d, 3 * H * dh, bias=attn_bias, **kw)
        self.proj = nn.Linear(H * dh, d, bias=attn_bias, **kw)
        self.ln2 = nn.LayerNorm(d, eps=eps, **kw)
        self.ff1 = nn.Linear(d, g * h, bias=ffn_bias, **kw)
        self.ff2 = nn.Linear(h, d, bias=ffn_bias, **kw)
        self.drop = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.H, self.dh, self.h, self.ffn_kind, self.backend = H, dh, h, ffn_kind, backend


class TfmModel(nn.Module):
    """config: an nnx-tfm config of kind 'tfm' (dict / JSON text; 'weights' optional and ignored).
    forward(x_ctx [B, >=ctxDim], x_cand [B, K, >=candDim] or None) -> Out(cand=[B, K, nCand] or None, ctx=[B, nCtx] or None).
    block_backend: None (not given) = DEFAULT_BLOCK_BACKEND[norm] ("auto": Metal on MPS, silent); "torch" | "metal" |
    "auto" named as in 1.4.0 (DESIGN-metal.md sec. 2.1)."""

    def __init__(self, config, dropout=0.0, attn_dropout=0.0, rsilu_backend="auto", device=None, dtype=None,
                 block_backend=None, metal_tuning=None, norm=None, norm_bias=None):
        super().__init__()
        cfg = S._to_object(config) if isinstance(config, (str, bytes, bytearray)) else config
        cfg, legacy_bias = _norm_resolve(cfg, norm, norm_bias)  # 1.5.0: the config's norm block decides (S4-2, S4-8 (1))
        c, _ = IO.validate_arch(cfg)
        if c["kind"] != "tfm":
            raise NnxError("E_STATE", "kind", "TfmModel needs kind 'tfm'")
        self.config = c                                        # canonical, norm block included
        if legacy_bias is not None:   # 1.4.0's keyword route: model.config keeps 1.4.0's form (S4-5 C1 (ii), J3; S4-8 (1))
            # not canonical: identity_text / model_id take io.validate_arch(model.config)[0] or the exported file's config
            self.config = c = dict(c, norm={"kind": "rmsnorm", "eps": c["norm"]["eps"], "bias": legacy_bias})
        self.norm, self.norm_bias = c["norm"]["kind"], S.norm_bias(c)   # the attributes stay the truth for metal/
        A = c["attention"]
        d, H, dh = c["d"], A["heads"], A["headDim"]
        self.d, self.H, self.dh, self.HD, self.L = d, H, dh, H * dh, c["layers"]
        self.C = len(c["tokens"]["ctx"])
        self.ffn_kind, self.h = c["ffn"]["kind"], c["ffn"]["hidden"]
        self.eps = c["norm"]["eps"]
        self.has_cand = "cand" in c["tokens"]
        self.pooled = self.has_cand and c["outputs"]["cand"]["pooled"]
        self.n_cand = c["outputs"]["cand"]["n"] if self.has_cand else 0
        self.n_ctx = c["outputs"]["ctx"]["n"] if "ctx" in c["outputs"] else 0
        self.need_pool = self.pooled or self.n_ctx > 0
        self.ctx_dim = c["inputs"]["ctx"]
        self.cand_dim = c["inputs"].get("cand", 0)
        self.rsilu_backend = rsilu_backend
        _load_gate(self.ffn_kind)
        self.emulate_f32 = False
        kw = dict(device=device, dtype=dtype)
        self.proj = nn.ModuleList([nn.Linear(p["in"], d, bias=p["bias"], **kw) for p in c["projections"]])
        pidx = {p["name"]: i for i, p in enumerate(c["projections"])}
        if c["typeEmbedding"]:
            self.type_ctx = nn.Parameter(torch.randn(self.C, d, **kw) * 0.02)
            self.type_cand = nn.Parameter(torch.randn(1, d, **kw) * 0.02) if self.has_cand else None
        else:
            self.type_ctx = self.type_cand = None
        self.blocks = nn.ModuleList([_Block(d, H, dh, A["bias"], self.ffn_kind, self.h, c["ffn"]["bias"], self.eps, dropout, attn_dropout,
                                            rsilu_backend, device, dtype) for _ in range(self.L)])
        self.lnf = nn.LayerNorm(d, eps=self.eps, **kw)
        if self.norm != NORM_KINDS[0]:                         # step 2b: the RMS modules take the LayerNorms' places (same order)
            for blk in self.blocks:
                blk.ln1 = RMSNorm(d, self.eps, self.norm_bias, **kw)
                blk.ln2 = RMSNorm(d, self.eps, self.norm_bias, **kw)
            self.lnf = RMSNorm(d, self.eps, self.norm_bias, **kw)
        if self.has_cand:
            self.head_cand = nn.Linear(d, self.n_cand, **kw)
            if self.pooled:
                bound = 1.0 / math.sqrt(d)
                self.head_cand_pool = nn.Parameter(torch.empty(self.n_cand, d, **kw).uniform_(-bound, bound))
            else:
                self.head_cand_pool = None
        if self.n_ctx:
            self.head_ctx = nn.Linear(d, self.n_ctx, **kw)
        self._plans = {}
        self._make_plan("ctx", c["tokens"]["ctx"], pidx)
        if self.has_cand:
            self._make_plan("cand", [c["tokens"]["cand"]], pidx)
        # Metal block (DESIGN-metal.md sec. 2.1; step 4 S4-3): block_backend None (not given) = the default
        # DEFAULT_BLOCK_BACKEND[norm]; its "auto" registers when every parameter is on MPS (here, in _apply, in
        # __setstate__), never warns, and keeps the reason of a fallback in block_backend_info() (requested "default").
        # Named: "torch" (forward() unchanged), "metal" (raise E_UNSUPPORTED when it cannot run), "auto" (fall back, one
        # warning per reason): registered here on every device, as in 1.4.0. Only plain data lives on the model (the token
        # string); NNX_METAL_TUNING / NNX_METAL_DISABLE are read at registration.
        if block_backend is not None and block_backend not in ("torch", "metal", "auto"):
            raise ValueError(f"block_backend must be None (the default), 'torch', 'metal' or 'auto', got {block_backend!r}")
        self.block_backend = block_backend
        self.metal_tuning = metal_tuning
        self._metal_token = None
        if block_backend is None:
            self._default_sync()
        elif block_backend != "torch":
            from . import metal as MT
            from .metal import plan as MTP
            self._metal_token = MTP.register_model(MT.BlockShape.from_model(self), block_backend, metal_tuning, rsilu_backend)

    # ---------------------------------------------------------------- step 4: the default follows the parameters (S4-3)
    def _default_sync(self):
        """Step 4 (S4-3 (a), (c)): registered iff block_backend is the default (None), this norm's DEFAULT_BLOCK_BACKEND
        entry is "auto" and EVERY parameter is on MPS; otherwise no token (the PyTorch block; nothing of nnx_tfm.metal
        imported). A token registered in this process is kept (a deep copy, a second .to("mps")); one from another process
        (unpickled) is registered again from the model's stored arguments. Called at the end of __init__, by _apply and by
        __setstate__; never inside forward (fit compiles with fullgraph)."""
        if getattr(self, "block_backend", "torch") is not None:
            return
        self._metal_unregistered = None          # the reason of a registration that raised (block_backend_info); cleared here
        if DEFAULT_BLOCK_BACKEND[self.norm] != "auto" or {p.device.type for p in self.parameters()} != {"mps"}:
            self._metal_token = None
            return
        tok = getattr(self, "_metal_token", None)
        live = sys.modules.get(__package__ + ".metal.plan")
        if tok is not None and live is not None and live.model_info(tok):     # registered in this process: kept
            return
        self._metal_token = None
        from . import metal as MT
        from .metal import plan as MTP
        try:
            self._metal_token = MTP.register_model(MT.BlockShape.from_model(self), "default", self.metal_tuning,
                                                   self.rsilu_backend)
        except Exception as ex:   # e.g. a malformed NNX_METAL_TUNING (O-6): it raises here; the reason stays for the info
            self._metal_unregistered = (f"not registered: the registration raised {type(ex).__name__}: {ex} (NNX_METAL_TUNING /"
                                        " NNX_METAL_DISABLE are read at registration); fix it, then move the model once with"
                                        " model.to(\"mps\")")
            raise
        # the fragment-layout probe once per process, here (eager), not inside a traced forward; only where the registration can
        # plan Metal (as a named "auto": none under NNX_METAL_DISABLE, none without Metal)
        if MTP.available() and not MTP.model_info(self._metal_token)["env"]["NNX_METAL_DISABLE"]:
            MTP.frag_layout_ok()

    def _apply(self, fn, recurse=True):
        """nn.Module._apply (model.to / .cpu / .float / .half / .to_empty / share_memory ...); then the default's
        registration follows the parameters' device (step 4, S4-3 (a))."""
        out = super()._apply(fn, recurse)
        self._default_sync()
        return out

    def __setstate__(self, state):
        """Unpickling (torch.load of a whole model, pickle, a spawned process) and copy.deepcopy / copy.copy (all end in
        __setstate__, never in __init__): the FFN's gate library is loaded as the constructor does (1.5.1; in a new process
        the PyTorch path needs it: on CPU, with block_backend "torch", and where the Metal block falls back); a default
        model registers again (step 4, S4-3 (c)); a named "auto" / "metal" keeps 1.4.0's behaviour (its token as stored:
        E_STATE at forward in a new process, DESIGN-metal.md sec. 2.1)."""
        super().__setstate__(state)
        _load_gate(self.ffn_kind)
        self._default_sync()

    # gather plans: per projection, the column indices of every part that uses it and where its output goes (token, part)
    def _make_plan(self, which, toks, pidx):
        kmax = max(1, max(len(t["parts"]) for t in toks))
        has = torch.zeros(len(toks), kmax, dtype=torch.bool)
        per = collections.defaultdict(list)
        for t, tok in enumerate(toks):
            for k, pt in enumerate(tok["parts"]):
                cols = [j for a, b in pt["cols"] for j in range(a, b)]
                per[pidx[pt["proj"]]].append((t, k, cols))
                has[t, k] = True
        plan = []
        for pi in sorted(per):
            items = per[pi]
            name = f"_plan_{which}_{pi}"
            self.register_buffer(name + "_cols", torch.tensor([it[2] for it in items], dtype=torch.long), persistent=False)
            self.register_buffer(name + "_tok", torch.tensor([it[0] for it in items], dtype=torch.long), persistent=False)
            self.register_buffer(name + "_part", torch.tensor([it[1] for it in items], dtype=torch.long), persistent=False)
            plan.append((pi, name))
        self.register_buffer(f"_has_{which}", has, persistent=False)
        self._plans[which] = (plan, len(toks), kmax)

    def _R(self, t):
        return t.float().to(t.dtype) if self.emulate_f32 else t

    def _tokens(self, which, x, types):
        """x [..., >=dim] -> tokens [..., n, d] (§5.2 (2): part 0 + type, then each further part, rounded after each step)."""
        plan, n, kmax = self._plans[which]
        lead = x.shape[:-1]
        X = x.reshape(-1, x.shape[-1])
        P = X.new_zeros(X.shape[0], n, kmax, self.d)
        for pi, name in plan:
            cols, ti, ki = getattr(self, name + "_cols"), getattr(self, name + "_tok"), getattr(self, name + "_part")
            lin = self.proj[pi]
            P = P.index_put((torch.arange(X.shape[0], device=X.device)[:, None], ti[None, :], ki[None, :]),
                            F.linear(X[:, cols], lin.weight, lin.bias))
        has = getattr(self, f"_has_{which}")
        tok = P[:, :, 0]
        if types is not None:
            tok = tok + types
        tok = self._R(tok)
        for k in range(1, kmax):
            tok = torch.where(has[:, k, None], self._R(tok + P[:, :, k]), tok)
        return tok.reshape(*lead, n, self.d)

    def _ffn(self, blk, x):
        hid = self._R(_ffn_act(self.ffn_kind, blk.ff1(self._R(blk.ln2(x))), self.h, self.rsilu_backend,
                               exact_f32=self.emulate_f32 and self.ffn_kind in ("rswiglu", "qswiglu")))
        return self._R(x + blk.drop(blk.ff2(hid)))

    def _heads(self, t):  # [B, n, HD] -> [B, H, n, dh]
        return t.reshape(*t.shape[:-1], self.H, self.dh).transpose(-3, -2)

    def context_cache(self, x_ctx):
        """x_ctx [B, >=ctxDim] -> dict(k=[L x [B, H, C, dh]], v=..., m=[B, d] or None, u=[B, nCand] or None, ctx=[B, nCtx] or None)."""
        R = self._R
        x = x_ctx[..., :self.ctx_dim]
        ctx = self._tokens("ctx", x, self.type_ctx)
        ks, vs = [], []
        scale = 1.0 / math.sqrt(self.dh)
        HD = self.HD
        for l, blk in enumerate(self.blocks):
            qkv = R(blk.qkv(R(blk.ln1(ctx))))
            q, k, v = (self._heads(t) for t in qkv.split(HD, dim=-1))
            ks.append(k)
            vs.append(v)
            if l == self.L - 1 and not self.need_pool:
                break
            a = blk.attn_drop(torch.softmax((q @ k.transpose(-1, -2)) * scale, dim=-1))
            o = R((a @ v).transpose(-3, -2).reshape(*ctx.shape[:-1], HD))
            ctx = R(ctx + blk.drop(blk.proj(o)))
            ctx = self._ffn(blk, ctx)
        out = {"k": ks, "v": vs, "m": None, "u": None, "ctx": None}
        if self.need_pool:
            m = R(R(self.lnf(ctx)).mean(dim=-2))
            out["m"] = m
            if self.n_ctx:
                out["ctx"] = R(self.head_ctx(m))
            if self.pooled:
                out["u"] = F.linear(m, self.head_cand_pool, self.head_cand.bias)
        return out

    def cand_from_cache(self, cache, x_cand):
        """x_cand [B, K, >=candDim] -> [B, K, nCand]."""
        if not self.has_cand:
            raise NnxError("E_STATE", "", "this model has no candidate head")
        R = self._R
        x = x_cand[..., :self.cand_dim]
        c = self._tokens("cand", x, self.type_cand)[..., 0, :]  # [B, K, d]
        scale = 1.0 / math.sqrt(self.dh)
        HD = self.HD
        for l, blk in enumerate(self.blocks):
            qkv = R(blk.qkv(R(blk.ln1(c))))
            q, k, v = (self._heads(t) for t in qkv.split(HD, dim=-1))  # [B, H, K, dh]
            Kc, Vc = cache["k"][l], cache["v"][l]                       # [B, H, C, dh]
            s_ctx = (q @ Kc.transpose(-1, -2)) * scale                   # [B, H, K, C]
            s_self = (q * k).sum(dim=-1, keepdim=True) * scale           # [B, H, K, 1]
            a = blk.attn_drop(torch.softmax(torch.cat([s_ctx, s_self], dim=-1), dim=-1))
            o = a[..., :-1] @ Vc + a[..., -1:] * v
            o = R(o.transpose(-3, -2).reshape(*c.shape[:-1], HD))
            c = R(c + blk.drop(blk.proj(o)))
            c = self._ffn(blk, c)
        h = R(self.lnf(c))
        if self.pooled:
            return R(F.linear(h, self.head_cand.weight) + cache["u"][..., None, :])
        return R(self.head_cand(h))

    def forward(self, x_ctx, x_cand=None):
        if self._metal_token is not None:
            return self._forward_metal(x_ctx, x_cand)
        cache = self.context_cache(x_ctx)
        y = self.cand_from_cache(cache, x_cand) if (self.has_cand and x_cand is not None) else None
        return Out(cand=y, ctx=cache["ctx"])

    # ---------------------------------------------------------------- Metal block (DESIGN-metal.md §2, §4.1, §4.6)
    def _metal_state(self, x_ctx):
        p = self.lnf.weight
        dtype = "emulate_f32" if self.emulate_f32 else str(p.dtype)
        dropout = self.training and any(b.drop.p > 0 or b.attn_drop.p > 0 for b in self.blocks)
        return p.device.type, dtype, dropout

    def _forward_metal(self, x_ctx, x_cand):
        from .metal import plan as MTP, ops as MTO, params_of
        if self.norm != NORM_KINDS[0]:                         # step 2b (S2B-1 (5)): None RMS biases -> 0-element op arguments
            params_of = functools.partial(_rms_params_of, params_of, self)
        want_cand = self.has_cand and x_cand is not None
        B = x_ctx.shape[0]
        K = x_cand.shape[1] if want_cand else 0
        if not self.need_pool and K == 0:   # nothing to output: no block runs (§4.6)
            y = x_ctx.new_zeros((B, 0, self.n_cand)) if want_cand else None
            return Out(cand=y, ctx=None)
        device, dtype, dropout = self._metal_state(x_ctx)
        # the training op (only block_fwd_train has a backward, DESIGN-metal.md §2.4) when grad mode is on and the tensor entering
        # the blocks (X below) or a block parameter needs a gradient. X is made from the inputs by the projections and the type
        # embeddings (_tokens), so their parameters count too (every block frozen, projections trained: T17d). The terms after
        # is_grad_enabled() run only with grad mode on (under no_grad nothing more is evaluated than before). Over-approximation
        # (more saved tensors, never a wrong result): a trainable projection or type_cand used only by candidate tokens at K = 0.
        train = torch.is_grad_enabled() and (x_ctx.requires_grad or (want_cand and x_cand.requires_grad)
                                             or any(p.requires_grad for p in self.blocks.parameters())
                                             or any(p.requires_grad for p in self.proj.parameters())
                                             or any(t is not None and t.requires_grad for t in (self.type_ctx, self.type_cand)))
        functorch = False
        if not torch.compiler.is_compiling():
            fw = getattr(getattr(torch._C, "_functorch", None), "is_functorch_wrapped_tensor", None)
            functorch = bool(fw is not None and (fw(x_ctx) or (want_cand and fw(x_cand))))
        key = MTP.plan_model(self._metal_token, B, self.C, K, train, device, dtype, dropout, functorch)
        if not key:
            cache = self.context_cache(x_ctx)
            y = self.cand_from_cache(cache, x_cand) if want_cand else None
            return Out(cand=y, ctx=cache["ctx"])
        R = self._R
        d, C = self.d, self.C
        ctx = self._tokens("ctx", x_ctx[..., :self.ctx_dim], self.type_ctx)          # [B, C, d]
        rows = [ctx.reshape(B * C, d)]
        if K:
            cand = self._tokens("cand", x_cand[..., :self.cand_dim], self.type_cand)[..., 0, :]   # [B, K, d]
            rows.append(cand.reshape(B * K, d))
        X = torch.cat(rows, dim=0) if len(rows) > 1 else rows[0].contiguous()
        kv_last = (not self.need_pool) and K > 0
        for l, blk in enumerate(self.blocks):
            out = MTO.call(key, X, params_of(blk), B, C, K, kv_last and l == self.L - 1, train)
            X = out[0] if train else out
        if kv_last:
            ctx_h, cand_h = None, X.view(B, K, d)
        else:
            ctx_h, cand_h = X[:B * C].view(B, C, d), X[B * C:].view(B, K, d)
        out_ctx, u = None, None
        if self.need_pool:
            m = R(R(self.lnf(ctx_h)).mean(dim=-2))
            if self.n_ctx:
                out_ctx = R(self.head_ctx(m))
            if self.pooled:
                u = F.linear(m, self.head_cand_pool, self.head_cand.bias)
        y = None
        if want_cand:
            h = R(self.lnf(cand_h))
            y = R(F.linear(h, self.head_cand.weight) + u[..., None, :]) if self.pooled else R(self.head_cand(h))
        return Out(cand=y, ctx=out_ctx)

    def metal_prepare(self, B, C=None, K=0, train=True):
        """Plan (and, with metal_tuning="tune", tune) the Metal block for batch shape (B, C, K) eagerly, before torch.compile
        traces the model (DESIGN-metal.md §2.3). Returns the plan key ("" = the PyTorch path); None when no Metal configuration is
        registered (block_backend 'torch'; the default off MPS)."""
        if self._metal_token is None:
            return None
        from .metal import plan as MTP
        p = self.lnf.weight
        dtype = "emulate_f32" if self.emulate_f32 else str(p.dtype)
        return MTP.prepare_model(self._metal_token, B, self.C if C is None else C, K, train, p.device.type, dtype)

    def block_backend_info(self):
        """The latest planning decision (DESIGN-metal.md §2.1): requested / used / reason / shape / tuning / path / source_sha256
        / env ... A default model (block_backend not given) reads requested "default" and carries "default" = its table entry;
        while it is not registered (off MPS, or the entry "torch"): used "torch", reason "device: <type>" (None for the entry
        "torch"; "not registered: ..." when every parameter is on MPS but the model was not moved as a whole, S4-9 (7), or when
        its registration raised, e.g. on a malformed NNX_METAL_TUNING, O-6)."""
        tok = self._metal_token
        if tok is None:
            if self.block_backend is None:
                entry = DEFAULT_BLOCK_BACKEND[self.norm]
                devs = sorted({p.device.type for p in self.parameters()})
                where = devs[0] if len(devs) == 1 else "mixed (" + ", ".join(devs) + ")"
                if entry == "torch":
                    why = None
                elif where == "mps" and getattr(self, "_metal_unregistered", None):   # its registration raised
                    why = self._metal_unregistered
                elif where == "mps":      # parameters moved part by part (or assigned): never seen by model._apply
                    why = ("not registered: every parameter is on MPS but the model was not moved as a whole; move it once "
                           "with model.to(\"mps\")")
                else:
                    why = "device: " + where
                return {"requested": "default", "default": entry, "used": "torch", "reason": why}
            return {"requested": "torch", "used": "torch", "reason": None}
        from .metal import plan as MTP
        info = MTP.model_info(tok)
        if self.block_backend is None:
            info["default"] = DEFAULT_BLOCK_BACKEND[self.norm]
        return info

    def tensor_dict(self):
        """name (DESIGN.md §2.6) -> tensor, in the canonical order."""
        c = self.config
        m = {}
        for i, p in enumerate(c["projections"]):
            m[f"proj.{p['name']}.weight"] = self.proj[i].weight
            if p["bias"]:
                m[f"proj.{p['name']}.bias"] = self.proj[i].bias
        if self.type_ctx is not None:
            m["type_emb.ctx"] = self.type_ctx
            if self.type_cand is not None:
                m["type_emb.cand"] = self.type_cand
        for l, blk in enumerate(self.blocks):
            b = f"blocks.{l}."
            for nm, mod in (("ln1", blk.ln1), ("attn.qkv", blk.qkv), ("attn.proj", blk.proj), ("ln2", blk.ln2), ("ffn.ff1", blk.ff1), ("ffn.ff2", blk.ff2)):
                m[b + nm + ".weight"] = mod.weight
                if mod.bias is not None:
                    m[b + nm + ".bias"] = mod.bias
        m["lnf.weight"] = self.lnf.weight
        if self.lnf.bias is not None:
            m["lnf.bias"] = self.lnf.bias
        if self.has_cand:
            m["head.cand.weight"] = self.head_cand.weight
            if self.pooled:
                m["head.cand.pool_weight"] = self.head_cand_pool
            m["head.cand.bias"] = self.head_cand.bias
        if self.n_ctx:
            m["head.ctx.weight"], m["head.ctx.bias"] = self.head_ctx.weight, self.head_ctx.bias
        lay = S.layout_of(dict(self.config, weights=IO.arch_placeholder_weights()))
        order = [t["name"] for t in lay["tensors"]]
        assert sorted(order) == sorted(m), (sorted(set(order) ^ set(m)))
        return collections.OrderedDict((n, m[n]) for n in order)

    def load_tensors(self, tensors):
        td = self.tensor_dict()
        with torch.no_grad():
            for n, p in td.items():
                v = torch.as_tensor(np.asarray(tensors[n], dtype=np.float32)).reshape(p.shape)
                p.copy_(v.to(device=p.device, dtype=p.dtype))
        return self


class MlpModel(nn.Module):
    """config of kind 'mlp': x [..., >=inputs] -> [..., n]; hidden activation relu, rsilu, qsilu (1.4.0) or tanh (1.6.0)."""

    def __init__(self, config, rsilu_backend="auto", device=None, dtype=None):
        super().__init__()
        cfg = S._to_object(config) if isinstance(config, (str, bytes, bytearray)) else config
        c, _ = IO.validate_arch(cfg)
        if c["kind"] != "mlp":
            raise NnxError("E_STATE", "kind", "MlpModel needs kind 'mlp'")
        self.config = c
        self.dims = [c["inputs"]["x"]] + list(c["hidden"]) + [c["outputs"]["n"]]
        self.act = c["act"]
        self.rsilu_backend = rsilu_backend
        _load_gate(self.act)
        self.emulate_f32 = False
        self.layers = nn.ModuleList([nn.Linear(self.dims[l], self.dims[l + 1], bias=c["bias"], device=device, dtype=dtype)
                                     for l in range(len(self.dims) - 1)])

    def __setstate__(self, state):
        """Unpickling (torch.load of a whole model, pickle, a spawned process) and copy.deepcopy / copy.copy (all end in
        __setstate__, never in __init__): the activation's gate library is loaded as the constructor does (1.5.1; activation
        only reads _RS / _QS / _TS, on every device)."""
        super().__setstate__(state)
        _load_gate(self.act)

    def _R(self, t):
        return t.float().to(t.dtype) if self.emulate_f32 else t

    def forward(self, x):
        h = x[..., :self.dims[0]]
        for l, lin in enumerate(self.layers):
            s = lin(h)
            if l + 1 < len(self.layers):
                s = self.activation(s)
            h = self._R(s)
        return h

    def activation(self, s):
        """The hidden layers' activation: relu, rsilu (rsilu.py) or qsilu (qsilu.py, 1.4.0) with the model's rsilu_backend,
        or tanh (1.6.0). On float64 CPU tensors (eager / naive / auto) rsilu and qsilu give the canonical double results (= C
        rsilu_d / qsilu_d). tanh: a float64 tensor goes through rtanh.py's rtanh_torch (on the CPU in eager mode the canonical
        double RTanh, = C rtanh_d; backward grad * (1 - t*t)); any other dtype through torch.tanh (rsilu_backend is not used)."""
        if self.act == "relu":
            return torch.relu(s)
        if self.act == "tanh":
            return _TS.rtanh_torch(s) if s.dtype == torch.float64 else torch.tanh(s)
        if self.act == "rsilu":
            return _RS.rsilu(s, backend=self.rsilu_backend)
        if self.act == "qsilu":
            return _QS.qsilu(s, backend=self.rsilu_backend)
        raise NnxError("E_VALUE", "act", f"unknown MLP activation {self.act!r}")

    def tensor_dict(self):
        m = collections.OrderedDict()
        for l, lin in enumerate(self.layers):
            m[f"mlp.{l}.weight"] = lin.weight
            if lin.bias is not None:
                m[f"mlp.{l}.bias"] = lin.bias
        return m

    def load_tensors(self, tensors):
        with torch.no_grad():
            for n, p in self.tensor_dict().items():
                p.copy_(torch.as_tensor(np.asarray(tensors[n], dtype=np.float32)).reshape(p.shape).to(device=p.device, dtype=p.dtype))
        return self


def model_from_config(config, **kw):
    cfg = S._to_object(config) if isinstance(config, (str, bytes, bytearray)) else config
    kind = cfg.get("kind") if isinstance(cfg, dict) else None
    if kind == "mlp" and (kw.get("norm") not in (None, NORM_KINDS[0]) or kw.get("norm_bias") not in (None, True)):
        raise ValueError(f"model_from_config: an mlp config has no norm (norm={kw.get('norm')!r}, norm_bias={kw.get('norm_bias')!r})")
    return MlpModel(cfg, **{k: v for k, v in kw.items() if k in ("rsilu_backend", "device", "dtype")}) if kind == "mlp" else TfmModel(cfg, **kw)


def export(model, json_path, meta=None, app=None, name=None, embed=False, overwrite=False):
    """Write the model (float32 values of its parameters) as json_path + .bin (or embedded base64). Reads the files back and checks
    them bit for bit. Returns dict(json, bin, sha256, modelId, params, bytes)."""
    cfg = dict(model.config)
    if name is not None:
        cfg["name"] = name
    if meta is not None:
        cfg["meta"] = meta
    if app is not None:
        cfg["app"] = app
    tensors = {}
    for n, p in model.tensor_dict().items():
        a = p.detach().to("cpu")
        if a.dtype != torch.float32:
            a32 = a.float()
            if not torch.equal(a32.to(a.dtype), a):
                raise ValueError(f"export: parameter {n} has values that are not float32 (round the model to float32 first)")
            a = a32
        tensors[n] = a.numpy()
    return IO.write_model(cfg, tensors, json_path, embed=embed, overwrite=overwrite)


def load(json_path, device="cpu", dtype=None, **kw):
    """Model file -> TfmModel / MlpModel with its weights (eval mode). No pickle: JSON + raw float32 only."""
    c, tensors, info = IO.read_model(json_path)
    if c["kind"] == "tfm":                                         # 1.5.0: the file is the truth; load is strict (no keyword route)
        if kw.get("norm") is not None and kw["norm"] != c["norm"]["kind"]:
            raise NnxError("E_ARG", "norm", f"load: norm={kw['norm']!r} contradicts the file's norm.kind {c['norm']['kind']!r}")
        if kw.get("norm_bias") is not None and kw["norm_bias"] is not S.norm_bias(c):
            raise NnxError("E_ARG", "norm_bias", f"load: norm_bias={kw['norm_bias']!r} contradicts the file's norm "
                           f"(bias {S.norm_bias(c)})")
    m = model_from_config(c, device=device, dtype=dtype, **kw)
    m.load_tensors(tensors)
    m.eval()
    m.file_info = info
    return m


def param_groups(model, weight_decay, scope="matrix"):
    """AdamW parameter groups: parameters with ndim >= 2 (weights, type vectors, pool_weight) decay, 1-D ones do not."""
    if scope != "matrix":
        raise ValueError("scope: only 'matrix'")
    dec, nodec, seen = [], [], set()
    for p in model.parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        seen.add(id(p))
        (dec if p.ndim >= 2 else nodec).append(p)
    return [{"params": dec, "weight_decay": weight_decay}, {"params": nodec, "weight_decay": 0.0}]
