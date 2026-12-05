"""T20 (1.5.1: models unpickled in a new process; items D1 to D5 of the unpublished 1.5.1 plan). Every route that makes a model
without its constructor ends in __setstate__; from 1.5.1 TfmModel.__setstate__ and MlpModel.__setstate__ load the gate library
(model._load_gate) as the constructors do, and the public qswiglu_f32_exact / rswiglu_f32_exact load theirs. In 1.5.0 a
qswiglu / rswiglu TfmModel (CPU; MPS with block_backend "torch" or where the default Metal block falls back), an rsilu / qsilu
MlpModel (every device) and the public exact helpers failed in a process where no constructor had run (_QS / _RS None).
The MLP act tanh (1.6.0) has the third gate library, ../common/rtanh/python/rtanh.py (module 'rtanh', model._TS, loaded by
model.rtanh_module()): every part below but named (a TfmModel case) has a tanh group. Every loading child first asserts
that it is fresh: no module 'qsilu' / 'rsilu' / 'rtanh' imported, and after importing nnx_tfm model._QS, model._RS and
model._TS None. Whole-model loads use torch.load(weights_only=True) inside torch.serialization.safe_globals(SAFE_NAMES: the classes of t19_default.py's list plus MlpModel; every global the file needs
must be on it, torch.serialization.get_unsafe_globals_in_checkpoint); weights_only=False is a route of its own. "bits" = same
dtype, shape and raw bytes.
  make     (child A) the grid, seeded, on the CPU: TfmModel ffn relu / swiglu / qswiglu / rswiglu x norm layernorm / rmsnorm,
           and qswiglu with rmsnorm bias on, each in float32 and in float64 + emulate_f32 (the exact float32 gates); MlpModel act
           relu / rsilu / qsilu / tanh, float32 and emulate_f32 (block_backend None named); a qswiglu layernorm and an rswiglu
           rmsnorm TfmModel named block_backend "torch", float32 (the "torchbb" cases: a named backend skips the default's
           re-registration, its gate must load all the same); 28 models (the init seed of a case is its index in
           SEED_ORDER: the 26 cases of 1.5.1 sorted by name, then mlp-tanh and mlp-tanh-emu). One TfmModel named
           block_backend "auto" (plan._AVAIL [False]: no MPS query). Saves each whole (torch.save) and as pickle.dumps bytes,
           with its inputs and outputs; and the public helpers' outputs on random inputs and on the edge values 0, -0, float32
           subnormal, tiny, large (past float32 and the 1e6 guard), +-inf and nan, as the reference made in another process
           (also rtanh_module().rtanh_torch on the same float64 inputs).
  routes   one fresh child per route and group (groups: nogate = relu / swiglu TfmModels and the relu MlpModel; tfm_q, tfm_r =
           the qswiglu, rswiglu TfmModels; mlp_q, mlp_r, mlp_t = the qsilu, rsilu, tanh MlpModels; so one class's load can
           never hide another's): load_wo, load (weights_only=False), pickle (pickle.loads), deepcopy and copy
           (copy.deepcopy / copy.copy of a loaded model after model._QS / _RS / _TS are set back to None, as in a process
           where nothing loaded the gate; only the copy runs), spawn (the models, in a child whose gates are loaded, passed as multiprocessing "spawn" Process
           arguments: a grandchild that records at import that it is fresh unpickles them through ForkingPickler and returns
           the output bytes). load_wo, load and pickle set model._QS / _RS / _TS back to None before each case's load (the
           modules stay imported), so every model shows its own load, not the case's before it (spawn: per group). Each
           case: after the load (and before any forward) the gate its kind needs is set and the others are not (nogate:
           none, after the forward too); outputs bit-equal to child A's; and (D2, C2; not spawn) the forward makes no
           call of qsilu_module, rsilu_module, rtanh_module, _load_gate or _import_by_path (wrapped with counters after the
           fresh check;
           the emulate_f32 forward must call the private _qswiglu_f32_exact / _rswiglu_f32_exact, not the public loaders).
  compile  (C2) a fresh child wraps qsilu_module, rsilu_module, rtanh_module, _load_gate and _import_by_path with counters,
           then one model at a time (a qswiglu and an rswiglu TfmModel, a qsilu, an rsilu and a tanh MlpModel, float32, and
           the tanh MlpModel in float64 + emulate_f32 (rtanh_torch); before each load model._QS / _RS / _TS are set back to
           None, the modules stay imported) unpickles it and runs a torch.compile(fullgraph=True,
           dynamic=False) forward, then an eager one (bit-equal to A's): 0 loader calls in both (the load itself calls them),
           1 graph, 0 breaks; then the same models
           are CONSTRUCTED in this child (after every unpickled forward, so a constructor cannot hide the defect), given the
           unpickled state and compiled the same way: the compiled outputs are bit-equal. Inductor cache and TMPDIR under
           tmp/t20/compile, one compile thread. SKIP_COMPILE=1: skipped (recorded).
  error    model._QSILU_PY / _RSILU_PY / _RTANH_PY pointed at missing files in a fresh child: torch.load of a qswiglu /
           rswiglu TfmModel and of a qsilu / rsilu / tanh MlpModel raises at load, with the type the constructor raises under
           the same setting; a relu TfmModel and a relu MlpModel still load and give A's bits, no gate module imported. Then
           "broken": the paths point at copies of ../common/rsilu/python/qsilu.py and rsilu.py with the line "TMAX = 1e6" made
           "TMAX = 1e5", and of ../common/rtanh/python/rtanh.py with q10 one ulp up in its repr and its hexfloat line
           (each imports fine and fails the constant check): the same five loads raise NnxError E_UNSUPPORTED at load, the
           same message as the constructor's (model._QS / _RS / _TS None and the three modules popped from sys.modules before
           each). "brokenjson": an unchanged rtanh.py next to a copy of rtanh.json with q10 one ulp up: the tanh MlpModel's
           load raises E_UNSUPPORTED from the library's own check (its message names rtanh.json), as the constructor does.
  named    (D3, 1.4.0's documented behaviour, DESIGN-metal.md sec. 2.1) the named "auto" model loaded in a fresh child keeps
           its token, its gate is loaded by the load (D1: every backend), and its forward raises NnxError E_STATE (not
           registered in this process).
  helpers  (D2) a fresh child calls the public model.qswiglu_f32_exact and then rswiglu_f32_exact directly, no model built:
           the first loads only qsilu (_RS still None), the second rsilu, then model.rtanh_module().rtanh_torch loads rtanh;
           outputs bit-equal to child A's; then (unless SKIP_COMPILE) the three under torch.compile(fullgraph=True, backend
           "eager"): 1 graph, 0 breaks, bit-equal (the loaders' fast path only reads _QS / _RS / _TS; a lock taken on every
           call would break the graph).
  threads  (1.5.1, plan D7: the first gate load holds model._GATE_LOCK, one RLock for all gate libraries; 2026-11-26: the
           reload-safe state, the re-entry guard and the at-fork repair) seven fresh children, CPU only, made deterministic
           by holds: a trace function (threading.settrace, or sys.settrace in the thread itself) holds an execution of
           qsilu.py / rsilu.py at its first line ("start") and at its "_METAL_SRC = " line ("mid": after the constants and
           the reference functions, before the Metal source, the custom ops and the public qsilu / qswiglu, rsilu /
           rswiglu); forkmid also at its "_BACKENDS = " line ("late": after the custom ops and the register_vmap rules) and
           at the module body's last statement ("end"); rtanh.py's holds (HOLD_PREFIXES): start, mid = its
           "_RTANH_FUNCTION = " line (after the constants, the numpy reference and the torch forward), late = its
           "def _rtanh_function(" line, end = its last statement, "def rtanh_torch("; an audit hook counts the executions (it
           only observes); sys.dont_write_bytecode is the sentinel 7 in race, flag, reentry, forkmid and forkself. Each of
           flag, reentry, forkmid and forkself also runs its case for rtanh.py (record "tanh" / "rtanh"; a library is made
           fresh, model's global None and its module popped, before each of its runs).
           race: 10 threads behind a Barrier pickle.loads tfm-qswiglu-layernorm, mlp-qsilu, tfm-rswiglu-rmsnorm, mlp-rsilu
           and mlp-tanh (two threads each, both holds 50 ms) and run their forwards: no exception in any thread, outputs
           bit-equal to child A's, each library executed exactly once, model._QS is sys.modules["qsilu"], model._RS is
           sys.modules["rsilu"] and model._TS is sys.modules["rtanh"], a further qsilu_module() / rsilu_module() /
           rtanh_module() returns the same objects, the flag 7 again (without the lock the other threads see the
           half-executed module: AttributeError at load, or at the forward).
           flag: thread A runs qsilu_module() (hold at its first line: 50 ms, then until B executes, at most 1 s); once A
           executes, thread B runs rsilu_module() (hold 150 ms, then until A's call has returned, at most 1 s): both return
           complete modules, one execution each, the flag 7 at the end (with no lock or one lock per library B saves A's
           True and restores it last: True); then the same with A rtanh_module() and B qsilu_module(), and with A
           qsilu_module() and B rtanh_module(). fork: a thread holds model._GATE_LOCK while the main thread os.fork()s; the
           grandchild finds its lock free (acquire(blocking=False); os.register_at_fork gave it a new one) and
           qsilu_module() and rtanh_module() under signal.alarm(20) return complete modules (exit 0); the child releases its
           thread, waits
           at most 60 s for the grandchild (then kills it: fail) and still has its own lock. A DeprecationWarning about
           fork() with threads is recorded, not failed (in every fork below too; each grandchild reports through a pipe,
           leaves with os._exit and is waited for at most 60 s).
           reload (the gate state survives a reload of nnx_tfm.model): midload: thread A's qsilu.py execution is held at
           "mid" while the main thread runs importlib.reload(model) and a superreload (IPython's %autoreload: the module's
           namespace cleared except __name__ and __loader__, then importlib.reload); _GATE_LOCK is still A's lock, thread
           B's qsilu_module() still waits after 0.3 s and, once A is released, returns A's module (one execution). plain
           and super: pickle.loads tfm-qswiglu-layernorm, mlp-rsilu and mlp-tanh, then two importlib.reload / two
           superreloads: _QS, _RS, _TS and _GATE_LOCK are the same objects, the old models' forwards and those of models
           unpickled afterwards are bit-equal to child A's, no library executes again. oldholder: the holder and the module
           dict made as a model.py without the rtanh slot leaves them (the holder's "ts" and the dict's _TS, rtanh_module,
           _RTANH_PY, _RTANH_PROBES removed), then importlib.reload(model): the holder gets "ts" None, _TS is None, _QS, _RS,
           the lock and the holder are the same objects; pickle.loads of mlp-tanh is bit-equal to child A's and sets _TS to
           the rtanh module imported before (no execution). copies: a second import of nnx_tfm.model under a new
           module object (its sys.modules entry removed) shares _QS, _RS, _TS and the lock; a thread holds that lock while the
           main thread forks; in the grandchild each copy's at-fork hook ran once (counted through
           _new_gate_lock_after_fork, which the hook looks up by name), both copies have one new, free lock, and their loaders
           return the shared modules.
           reentry: the main thread's own trace function calls qsilu_module() at "mid" of its execution: NnxError E_STATE
           ("loaded again by the thread that is executing it") with _QS still None; catch (the trace function swallows
           it): the outer load returns the complete module, one execution; propagate (it raises): the outer load raises
           E_STATE, no 'qsilu' in sys.modules, _QS None, a load afterwards executes afresh and is complete (2 executions);
           both: the flag 7, no _LOADING record left.
           forkmid: for each of start, mid, late, end: thread A's qsilu.py execution is held there while the main thread
           forks; the grandchild pickle.loads mlp-qsilu (its forward bit-equal to child A's), its _QS is
           sys.modules["qsilu"] and complete, the flag 7, no _LOADING record; then A is released and completes (model._QS
           and sys.modules["qsilu"] are A's module, the flag 7); before the next hold _QS is set back to None and 'qsilu'
           popped (4 executions in the child).
           forkself: the executing thread itself forks from its own trace function at "mid": in the grandchild the
           execution goes on (same thread ident), the load returns the complete module, which is model._QS and
           sys.modules["qsilu"], one execution, no _LOADING record, the flag 7, mlp-qsilu unpickled there is bit-equal to
           child A's; the child's own load is complete too.
  mps      only when SKIP_MPS is unset and MPS is available (else recorded as skipped): a make child on MPS (qswiglu /
           rswiglu x layernorm / rmsnorm TfmModels, float32: the default moved .to("mps") runs the Metal block, saved whole on
           the CPU and while on MPS, a "torch" twin; qsilu / rsilu / tanh MlpModels; a qswiglu model with dropout 0.1), then
           fresh children one after another (default, saved, torch and mlp one per gate: 11 in all): default (CPU file ->
           .to("mps"), Metal), saved (the file saved on MPS), torch (the twin on MPS), mlp (MlpModels on MPS),
           fallback_dropout (the default in train mode: the Metal block falls back for dropout; bit-equal to a "torch" twin
           built afterwards in the same child under the same seed) and fallback_disable (NNX_METAL_DISABLE=1, eval: bit-equal
           to the twin's output from the make child). model._QS / _RS / _TS set back to None before each load; gate set after
           the load; outputs bit-equal.
Every child runs as python -I -B this file --child NAME --json FILE; scratch under tmp/t20 (removed and re-created at the
start). Usage: python -B tests/t20_unpickle.py [--part make,routes,compile,error,named,helpers,threads,mps] (make always runs)
[--workers N, default T20_WORKERS or 4: CPU children at a time] -> ../common/tests/out/t20_unpickle.json (exit 0 pass, 1 fail)."""

import argparse
import concurrent.futures
import copy
import importlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402  (stdlib only: skip records and the scrubbed result write)
ROOT = os.path.dirname(HERE)
TMP = os.path.join(ROOT, "tmp", "t20")
DATA = os.path.join(TMP, "data")
DATA_MPS = os.path.join(TMP, "data_mps")
OUT = os.path.join(HERE, "..", "..", "common", "tests", "out", "t20_unpickle.json")
PARTS = ("make", "routes", "compile", "error", "named", "helpers", "threads", "mps")
ROUTES = ("load_wo", "load", "pickle", "deepcopy", "copy", "spawn")
GROUPS = ("nogate", "tfm_q", "tfm_r", "mlp_q", "mlp_r", "mlp_t")
GATE_OF = {"nogate": None, "tfm_q": "QS", "tfm_r": "RS", "mlp_q": "QS", "mlp_r": "RS", "mlp_t": "TS"}
MPS_CHILDREN = ("default.tfm_q", "default.tfm_r", "saved.tfm_q", "saved.tfm_r", "torch.tfm_q", "torch.tfm_r", "mlp.mlp_q",
                "mlp.mlp_r", "mlp.mlp_t", "fallback_dropout", "fallback_disable")
LIBS = ("qsilu", "rsilu", "rtanh")    # the gate libraries' module names (rtanh: the MLP act tanh)
CHILD_TIMEOUT_S = 300
SPAWN_TIMEOUT_S = 120
THREADS_CHILDREN = ("race", "flag", "fork", "reload", "reentry", "forkmid", "forkself")
THREAD_CASES = ("tfm-qswiglu-layernorm", "mlp-qsilu", "tfm-rswiglu-rmsnorm", "mlp-rsilu", "mlp-tanh")
HOLD_POINTS = ("start", "mid", "late", "end")   # _hold_trace's points; only forkmid holds at all four
# the lines of the holds "mid" and "late" in each library file (_hold_lines): qsilu.py / rsilu.py: the Metal source and the
# backend table; rtanh.py: after the numpy reference and the torch forward, before the autograd.Function factory and before
# rtanh_torch (its last statement, the hold "end")
HOLD_PREFIXES = {"qsilu.py": ("_METAL_SRC = ", "_BACKENDS = "), "rsilu.py": ("_METAL_SRC = ", "_BACKENDS = "),
                 "rtanh.py": ("_RTANH_FUNCTION = ", "def _rtanh_function(")}
RELOAD_WAIT_S = 0.3         # threads.reload: thread B's qsilu_module() must still wait after this long
THREAD_N = 10               # threads.race: threads behind one Barrier, thread i unpickles THREAD_CASES[i % 5]
THREAD_HOLD_S = 0.05        # a hold in an execution of qsilu.py / rsilu.py (threads.flag: B's is 3 times this)
THREAD_EVENT_S = 1.0        # threads.flag: the longest a hold waits for the other thread's event
THREAD_JOIN_S = 60
FORK_ALARM_S = 20           # threads.fork: the grandchild's signal.alarm around its gate load
FORK_WAIT_S = 60            # threads.fork: the child's bounded wait for its grandchild
# Resolved from these strings on purpose (_safe_objects): t19_site_lint's ref rule counts a bare reference to the class
# TfmModel as a site and would need a row in t19_sites.tsv, which plan D5 rules out. These objects only go into
# torch.serialization.safe_globals and are never called (every model T20 builds goes through build() or a named site).
SAFE_NAMES = ("nnx_tfm.model.TfmModel", "nnx_tfm.model._Block", "nnx_tfm.model.RMSNorm", "nnx_tfm.model.MlpModel",
              "torch.nn.modules.container.ModuleList", "torch.nn.modules.dropout.Dropout", "torch.nn.modules.linear.Linear",
              "torch.nn.modules.normalization.LayerNorm")
NAMED = "tfm-qswiglu-layernorm-named_auto"
FALLBACK = "tfm-qswiglu-layernorm-dropout"
_S_MODEL = 200000     # + the case's index: the init draws
_S_DATA = 200011      # the inputs
_S_HELPERS = 200017   # the helpers' random inputs
_S_DROPOUT = 200023   # the dropout draws of fallback_dropout

# a grandchild of route spawn: whether a gate module (or nnx_tfm.model at all) was imported before its arguments were
# unpickled (multiprocessing's spawn runs the main module as __mp_main__ before it unpickles the Process object)
_SPAWN_FRESH = None
if __name__ == "__mp_main__":
    _SPAWN_FRESH = sorted(k for k in ("qsilu", "rsilu", "rtanh", "nnx_tfm.model") if k in sys.modules)


# ------------------------------------------------------------------------------------------------ cases
def tfm_cfg(ffn, norm, bias=None):
    """d 16, 2 layers, 2 heads, 3 context tokens of 4 columns (projection a), a candidate token of 4 columns (projection c),
    pooled candidate head n 2 and a context head n 3."""
    nb = {"kind": norm}
    if bias is not None:
        nb["bias"] = bias
    return {"format": "nnx-tfm", "version": 1, "kind": "tfm", "name": "t20", "d": 16, "layers": 2, "attention": {"heads": 2},
            "ffn": {"kind": ffn}, "norm": nb, "inputs": {"ctx": 12, "cand": 4},
            "projections": [{"name": "a", "in": 4}, {"name": "c", "in": 4}],
            "tokens": {"ctx": [{"name": f"t{i}", "parts": [{"proj": "a", "cols": [[4 * i, 4 * i + 4]]}]} for i in range(3)],
                       "cand": {"name": "cand", "parts": [{"proj": "c", "cols": [[0, 4]]}]}},
            "outputs": {"cand": {"n": 2, "pooled": True}, "ctx": {"n": 3}}}


def mlp_cfg(act):
    return {"format": "nnx-tfm", "version": 1, "kind": "mlp", "name": "t20mlp", "act": act, "inputs": {"x": 12},
            "hidden": [24, 16], "outputs": {"n": 5}}


def _cases():
    c = {}
    tg = {"relu": "nogate", "swiglu": "nogate", "qswiglu": "tfm_q", "rswiglu": "tfm_r"}
    for norm in ("layernorm", "rmsnorm"):
        for ffn in ("relu", "swiglu", "qswiglu", "rswiglu"):
            for emu in (False, True):
                c[f"tfm-{ffn}-{norm}" + ("-emu" if emu else "")] = dict(kind="tfm", cfg=tfm_cfg(ffn, norm), emulate=emu,
                                                                        group=tg[ffn])
    for emu in (False, True):
        c["tfm-qswiglu-rmsnorm_bias" + ("-emu" if emu else "")] = dict(kind="tfm", cfg=tfm_cfg("qswiglu", "rmsnorm", True),
                                                                       emulate=emu, group="tfm_q")
    # a named block_backend "torch": __setstate__ must load the gate for a named backend too (on CPU here, so
    # SKIP_MPS=1 runs see it; the mps part's torch children check it on MPS)
    c["tfm-qswiglu-layernorm-torchbb"] = dict(kind="tfm", cfg=tfm_cfg("qswiglu", "layernorm"), emulate=False, group="tfm_q",
                                              bb="torch")
    c["tfm-rswiglu-rmsnorm-torchbb"] = dict(kind="tfm", cfg=tfm_cfg("rswiglu", "rmsnorm"), emulate=False, group="tfm_r",
                                            bb="torch")
    mg = {"relu": "nogate", "rsilu": "mlp_r", "qsilu": "mlp_q", "tanh": "mlp_t"}
    for act in ("relu", "rsilu", "qsilu", "tanh"):
        for emu in (False, True):
            c[f"mlp-{act}" + ("-emu" if emu else "")] = dict(kind="mlp", cfg=mlp_cfg(act), emulate=emu, group=mg[act])
    return c


CASES = _cases()
# a case's init seed is _S_MODEL + its index here: the 26 cases of 1.5.1 sorted by name, then the tanh cases, so the older
# cases keep their seeds (and models)
SEED_ORDER = sorted(n for n in CASES if not n.startswith("mlp-tanh")) + sorted(n for n in CASES if n.startswith("mlp-tanh"))
MPS_CASES = {"tfm-qswiglu-layernorm": "tfm_q", "tfm-qswiglu-rmsnorm": "tfm_q", "tfm-rswiglu-layernorm": "tfm_r",
             "tfm-rswiglu-rmsnorm": "tfm_r", "mlp-qsilu": "mlp_q", "mlp-rsilu": "mlp_r", "mlp-tanh": "mlp_t"}


def build(nt, name, device=None, block_backend=None, dropout=0.0):
    """The case's model, seeded by its index; eval mode; emulate_f32 cases in float64 with emulate_f32 on. block_backend
    None takes the case's own ("bb": the torchbb cases' "torch"; else None, the default)."""
    import torch
    c = CASES[name]
    torch.manual_seed(_S_MODEL + SEED_ORDER.index(name))
    if block_backend is None:
        block_backend = c.get("bb")
    if c["kind"] == "tfm":
        m = nt.TfmModel(copy.deepcopy(c["cfg"]), dropout=dropout, device=device, block_backend=block_backend)
    else:
        m = nt.MlpModel(copy.deepcopy(c["cfg"]), device=device)
    m.eval()
    if c["emulate"]:
        m.double()
        m.emulate_f32 = True
    return m


def inputs(torch, kind, dtype):
    g = torch.Generator().manual_seed(_S_DATA)
    if kind == "tfm":
        return (torch.randn(5, 12, generator=g, dtype=torch.float64).to(dtype),
                torch.randn(5, 4, 4, generator=g, dtype=torch.float64).to(dtype))
    return (torch.randn(7, 12, generator=g, dtype=torch.float64).to(dtype),)


def outs(torch, m, kind, xs):
    """Forward (no grad) -> {name: CPU tensor}."""
    with torch.no_grad():
        y = m(*xs)
    if kind == "tfm":
        return {"cand": y.cand.detach().cpu(), "ctx": y.ctx.detach().cpu()}
    return {"y": y.detach().cpu()}


def bits(t):
    t = t.detach().cpu().contiguous()
    return str(t.dtype), tuple(t.shape), t.numpy().tobytes()


def same_bits(got, want):
    """{name: tensor} twice -> True when the names agree and every tensor has the same dtype, shape and raw bytes."""
    return set(got) == set(want) and all(bits(got[k]) == bits(want[k]) for k in want)


def gates(M):
    return {"QS": M._QS is not None, "RS": M._RS is not None, "TS": M._TS is not None}


def gates_ok(g, gate):
    """After a load: the gate the group needs is set, the others are not (nogate: none)."""
    return g == {"QS": gate == "QS", "RS": gate == "RS", "TS": gate == "TS"}


def _reset_gates(M):
    """model's three gate globals back to None (the modules stay imported)."""
    M._QS = M._RS = M._TS = None


def _err(fn):
    """(error text for the checks, its stored copy: scrubbed before the cut), or (None, None)"""
    try:
        fn()
        return None, None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:300]}", f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"


def _tb(e):
    import traceback
    tb = traceback.extract_tb(e.__traceback__)
    return [f"{os.path.basename(fr.filename)}:{fr.lineno} {fr.name}" for fr in tb if "/python/nnx_tfm/" in fr.filename
            or "/rsilu/" in fr.filename or "/rtanh/" in fr.filename][-3:]


# ------------------------------------------------------------------------------------------------ child helpers
def _plain_imports():
    sys.path.insert(0, os.path.join(ROOT, "python"))
    import torch
    import nnx_tfm as nt
    torch.set_num_threads(1)
    return torch, nt


def _fresh():
    """A loading child's first step: no gate module imported before nnx_tfm, and none after (model._QS / _RS / _TS None)."""
    before = sorted(k for k in LIBS if k in sys.modules)
    torch, nt = _plain_imports()
    from nnx_tfm import model as M
    st = {"modules_before": before, "modules_after": sorted(k for k in LIBS if k in sys.modules), "gates": gates(M)}
    if st["modules_before"] or st["modules_after"] or any(st["gates"].values()):
        raise AssertionError(f"not a fresh process: {st}")
    return torch, nt, M


LOADERS = ("qsilu_module", "rsilu_module", "rtanh_module", "_load_gate", "_import_by_path")


def _wrap_loaders(M):
    """Wrap model's four loader functions with a call counter (the forwards and the public helpers reach them through
    model's globals, so the wrappers see every call). Returns (calls: the names in call order, wrapped: the names found)."""
    calls, wrapped = [], []
    for fname in LOADERS:
        orig = getattr(M, fname, None)
        if orig is None:
            continue

        def w(*a, _o=orig, _n=fname, **k):
            calls.append(_n)
            return _o(*a, **k)
        setattr(M, fname, w)
        wrapped.append(fname)
    return calls, wrapped


def _safe_objects():
    """The SAFE_NAMES objects, resolved by name (importing nnx_tfm.model loads no gate)."""
    objs = []
    for full in SAFE_NAMES:
        mod, _, attr = full.rpartition(".")
        objs.append(getattr(importlib.import_module(mod), attr))
    return objs


def load_wo(torch, fn):
    """torch.load(weights_only=True) inside safe_globals (the project's rule for tests, S4-16 (3))."""
    extra = sorted(set(torch.serialization.get_unsafe_globals_in_checkpoint(fn)) - set(SAFE_NAMES))
    if extra:
        raise AssertionError(f"{os.path.basename(fn)} needs globals outside SAFE_NAMES: {extra}")
    with torch.serialization.safe_globals(_safe_objects()):
        return torch.load(fn, weights_only=True)


def _ref(torch, name, data=DATA):
    return torch.load(os.path.join(data, name + ".ref.pt"), weights_only=True)


# ------------------------------------------------------------------------------------------------ part make
def part_make(tmp):
    import math
    torch, nt = _plain_imports()
    from nnx_tfm import model as M
    os.makedirs(DATA, exist_ok=True)
    made = []
    for name, c in CASES.items():
        m = build(nt, name)
        dtype = torch.float64 if c["emulate"] else torch.float32
        xs = inputs(torch, c["kind"], dtype)
        ref = outs(torch, m, c["kind"], xs)
        torch.save(m, os.path.join(DATA, name + ".pt"))
        with open(os.path.join(DATA, name + ".pkl"), "wb") as fh:
            fh.write(pickle.dumps(m))
        torch.save({"xs": xs, "ref": ref}, os.path.join(DATA, name + ".ref.pt"))
        made.append(name)
    from nnx_tfm.metal import plan as MTP
    MTP._AVAIL[:] = [False]                                       # no MPS query
    torch.manual_seed(_S_MODEL - 1)
    named = nt.TfmModel(tfm_cfg("qswiglu", "layernorm"), block_backend="auto").eval()
    torch.save(named, os.path.join(DATA, NAMED + ".pt"))
    torch.save({"xs": inputs(torch, "tfm", torch.float32)}, os.path.join(DATA, NAMED + ".ref.pt"))
    # the public exact helpers' reference (D2): random pairs and every pair of edge values
    edge = [0.0, -0.0, 1e-45, -1e-45, 1e-40, -1e-40, 1.1754943508222875e-38, 1e-300, -1e-300, 0.5, -0.5, 1.0, -3.0, 20.0,
            -20.0, 999999.9, 1e6, -1e6, 1e7, -1e7, 3.4e38, -3.4e38, 1e39, -1e39, 1e300, math.inf, -math.inf, math.nan]
    e = torch.tensor(edge, dtype=torch.float64)
    a, cc = torch.meshgrid(e, e, indexing="ij")
    u1 = torch.stack([a.reshape(-1), cc.reshape(-1)], dim=-1)                  # [N, 2], h = 1
    g = torch.Generator().manual_seed(_S_HELPERS)
    u2 = torch.randn(64, 16, generator=g, dtype=torch.float64) * torch.pow(10.0, torch.randint(-8, 9, (64, 16), generator=g)
                                                                           .to(torch.float64))   # h = 8
    hr = {"u1": u1, "u2": u2, "q1": M.qswiglu_f32_exact(u1, 1), "r1": M.rswiglu_f32_exact(u1, 1),
          "q2": M.qswiglu_f32_exact(u2, 8), "r2": M.rswiglu_f32_exact(u2, 8),
          "t1": M.rtanh_module().rtanh_torch(u1), "t2": M.rtanh_module().rtanh_torch(u2)}   # the MLP act tanh in float64
    torch.save(hr, os.path.join(DATA, "helpers.ref.pt"))
    bb = {n: build(nt, n).block_backend for n in CASES if CASES[n].get("bb")}   # the torchbb cases really name "torch"
    return {"ok": len(made) == len(CASES) == 28 and bb == {n: "torch" for n in bb} and len(bb) == 2, "cases": made,
            "named_bb": bb, "named": NAMED, "helpers_pairs": int(u1.shape[0] + u2.numel() // 2),
            "version": nt.__version__}


# ------------------------------------------------------------------------------------------------ part routes
def _spawn_target(models, kinds, xss, q):
    """The spawn grandchild: its arguments were unpickled (ForkingPickler) before this runs; gates read before any forward."""
    try:
        import torch
        M = sys.modules["nnx_tfm.model"]
        res = {"fresh_at_import": _SPAWN_FRESH, "after_unpickle": gates(M), "outs": []}
        for m, kind, xs in zip(models, kinds, xss):
            res["outs"].append({k: bits(v) for k, v in outs(torch, m, kind, xs).items()})
        res["after_forward"] = gates(M)
        q.put(res)
    except Exception as e:  # noqa: BLE001
        q.put({"error": f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", "frames": _tb(e)})


def _route_spawn(torch, nt, M, names, gate):
    import multiprocessing as mp
    models, kinds, xss, refs = [], [], [], []
    for n in names:
        models.append(load_wo(torch, os.path.join(DATA, n + ".pt")))
        R = _ref(torch, n)
        kinds.append(CASES[n]["kind"])
        xss.append(R["xs"])
        refs.append(R["ref"])
    nt.qsilu_module()                     # the parent has its gates loaded (as any process that built a model has)
    nt.rsilu_module()
    nt.rtanh_module()
    parent_ok = all(same_bits(outs(torch, m, k, xs), r) for m, k, xs, r in zip(models, kinds, xss, refs))
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_spawn_target, args=(models, kinds, xss, q))
    p.start()
    try:
        r = q.get(timeout=SPAWN_TIMEOUT_S)
    finally:
        p.join(60)
    res = {"parent_ok": parent_ok, "exitcode": p.exitcode}
    if "error" in r:
        res.update(ok=False, error=r["error"], frames=r["frames"])
        return res
    rows = {}
    for n, o, ref in zip(names, r["outs"], refs):
        rows[n] = {"ok": set(o) == set(ref) and all(o[k] == bits(ref[k]) for k in ref)}
    res.update(fresh_at_import=r["fresh_at_import"], after_unpickle=r["after_unpickle"], after_forward=r["after_forward"],
               cases=rows)
    res["ok"] = bool(parent_ok and p.exitcode == 0 and r["fresh_at_import"] == [] and gates_ok(r["after_unpickle"], gate)
                     and gates_ok(r["after_forward"], gate) and rows and all(v["ok"] for v in rows.values()))
    return res


def part_route(tmp, route, group):
    torch, nt, M = _fresh()
    names = [n for n, c in CASES.items() if c["group"] == group]
    gate = GATE_OF[group]
    if route == "spawn":
        return _route_spawn(torch, nt, M, names, gate)
    calls, wrapped = _wrap_loaders(M)
    rows = {}
    for n in names:
        c = CASES[n]
        fn = os.path.join(DATA, n + ".pt")
        R = _ref(torch, n)
        if route in ("load_wo", "load", "pickle"):
            _reset_gates(M)               # each model shows its own load (the modules stay imported), not the case's before
        r = {"before": gates(M)}
        try:
            if route == "load_wo":
                m = load_wo(torch, fn)
            elif route == "load":
                m = torch.load(fn, weights_only=False)
            elif route == "pickle":
                with open(os.path.join(DATA, n + ".pkl"), "rb") as fh:
                    m = pickle.loads(fh.read())
            elif route in ("deepcopy", "copy"):
                src = load_wo(torch, fn)
                _reset_gates(M)           # as in a process where nothing loaded the gate (the modules stay imported)
                r["reset"] = gates(M)
                m = copy.deepcopy(src) if route == "deepcopy" else copy.copy(src)
                del src
            else:
                raise ValueError(f"unknown route {route!r}")
            r["after_load"] = gates(M)
            c0 = len(calls)
            r["bits"] = same_bits(outs(torch, m, c["kind"], R["xs"]), R["ref"])
            r["forward_loader_calls"] = calls[c0:]                     # D2 / C2: none inside a forward
            r["after_forward"] = gates(M)
            r["ok"] = bool(r["bits"] and gates_ok(r["after_load"], gate) and gates_ok(r["after_forward"], gate)
                           and r["forward_loader_calls"] == [])
        except Exception as e:  # noqa: BLE001
            r.update(ok=False, error=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", frames=_tb(e))
        rows[n] = r
    return {"ok": bool(rows) and all(v["ok"] for v in rows.values()) and len(wrapped) == len(LOADERS), "cases": rows,
            "wrapped": wrapped}


# ------------------------------------------------------------------------------------------------ part compile
COMPILE_CASES = ("tfm-qswiglu-layernorm", "tfm-rswiglu-rmsnorm", "mlp-qsilu", "mlp-rsilu", "mlp-tanh", "mlp-tanh-emu")


def part_compile(tmp):
    # a guard for a direct --child run only: main() never starts this child under SKIP_COMPILE (it records the part skip)
    if os.environ.get("SKIP_COMPILE"):
        return {"ok": True, "skipped": "SKIP_COMPILE"}
    torch, nt, M = _fresh()
    import torch._dynamo
    from torch._dynamo.utils import counters
    calls, wrapped = _wrap_loaders(M)
    rows, compiled, loaded = {}, {}, {}
    for n in COMPILE_CASES:
        c, R = CASES[n], _ref(torch, n)
        r = {}
        try:
            # one model at a time, each loaded with the gates set back to None (as in a process where nothing loaded them;
            # the modules stay imported): an earlier case cannot have set the gate for this one
            _reset_gates(M)
            m = loaded[n] = load_wo(torch, os.path.join(DATA, n + ".pt"))
            r["after_load"] = gates(M)
            torch._dynamo.reset()
            counters.clear()
            c1 = len(calls)
            # the compiled forward first, with the gates as the load left them
            compiled[n] = outs(torch, torch.compile(m, fullgraph=True, dynamic=False), c["kind"], R["xs"])
            r["compiled_loader_calls"] = calls[c1:]
            r["graphs"] = int(counters["stats"].get("unique_graphs", 0))
            r["breaks"] = int(sum(counters["graph_break"].values()))
            c0 = len(calls)
            r["eager_bits"] = same_bits(outs(torch, m, c["kind"], R["xs"]), R["ref"])
            r["eager_loader_calls"] = calls[c0:]
        except Exception as e:  # noqa: BLE001
            r.update(error=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", frames=_tb(e))
        rows[n] = r
    # the reference: the same models CONSTRUCTED here (only now, so a constructor cannot have loaded a gate for the forwards
    # above), with the unpickled state, compiled the same way
    for n in COMPILE_CASES:
        c, R, r = CASES[n], _ref(torch, n), rows[n]
        if n not in compiled:
            r["ok"] = False
            continue
        try:
            if c["kind"] == "tfm":
                f = nt.TfmModel(copy.deepcopy(c["cfg"]), block_backend=None)
            else:
                f = nt.MlpModel(copy.deepcopy(c["cfg"]))
            if c["emulate"]:                                       # mlp-tanh-emu: float64, emulate_f32 (rtanh_torch)
                f.double()
                f.emulate_f32 = True
            f.load_state_dict(loaded[n].state_dict())
            f.eval()
            torch._dynamo.reset()
            r["compiled_bits_vs_constructed"] = same_bits(compiled[n], outs(torch, torch.compile(f, fullgraph=True, dynamic=False),
                                                                             c["kind"], R["xs"]))
        except Exception as e:  # noqa: BLE001
            r.update(error_constructed=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}")
        r["ok"] = bool(r.get("eager_bits") and r.get("eager_loader_calls") == [] and r.get("compiled_loader_calls") == []
                       and r.get("graphs") == 1 and r.get("breaks") == 0 and r.get("compiled_bits_vs_constructed"))
    return {"ok": all(v["ok"] for v in rows.values()), "cases": rows, "wrapped": wrapped,
            "cache": os.environ.get("TORCHINDUCTOR_CACHE_DIR"), "compile_threads": os.environ.get("TORCHINDUCTOR_COMPILE_THREADS")}


# ------------------------------------------------------------------------------------------------ part error
def part_error(tmp):
    torch, nt, M = _fresh()
    M._QSILU_PY = os.path.join(tmp, "missing", "qsilu.py")
    M._RSILU_PY = os.path.join(tmp, "missing", "rsilu.py")
    M._RTANH_PY = os.path.join(tmp, "missing", "rtanh.py")
    rows = {}
    for n in ("tfm-qswiglu-layernorm", "tfm-rswiglu-layernorm", "mlp-qsilu", "mlp-rsilu", "mlp-tanh"):
        ld, ld_rec = _err(lambda: load_wo(torch, os.path.join(DATA, n + ".pt")))
        co, co_rec = _err(lambda: build(nt, n))                  # the constructor under the same missing library
        r = {"load": ld_rec, "constructor": co_rec}              # the stored copies; the check reads the raw texts
        r["ok"] = bool(ld and co and ld.split(":")[0] == co.split(":")[0])
        rows[n] = r
    for n in ("tfm-relu-layernorm", "mlp-relu"):
        R = _ref(torch, n)
        r = {}
        try:
            r["bits"] = same_bits(outs(torch, load_wo(torch, os.path.join(DATA, n + ".pt")), CASES[n]["kind"], R["xs"]), R["ref"])
        except Exception as e:  # noqa: BLE001
            r.update(bits=False, error=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}")
        r["gates"] = gates(M)
        r["modules"] = sorted(k for k in LIBS if k in sys.modules)
        r["ok"] = bool(r["bits"] and gates_ok(r["gates"], None) and r["modules"] == [])
        rows[n] = r
    # broken: a library that imports but fails the constant check: refused at load, as by the constructor
    import re
    from nnx_tfm.spec import NnxError
    bdir = os.path.join(tmp, "broken")
    os.makedirs(bdir, exist_ok=True)
    src_dir = os.path.join(os.path.dirname(ROOT), "common", "rsilu", "python")
    made = {}
    for lib in ("qsilu", "rsilu"):
        with open(os.path.join(src_dir, lib + ".py"), encoding="utf-8") as fh:
            text = fh.read()
        text, k = re.subn(r"^TMAX = 1e6$", "TMAX = 1e5", text, flags=re.M)
        made[lib] = k
        with open(os.path.join(bdir, lib + ".py"), "w", encoding="utf-8") as fh:
            fh.write(text)
    # rtanh.py: q10 one ulp up, in its repr and its hexfloat line (the module's own repr / hex assertion still holds: it
    # imports and fails io.check_rtanh_consts)
    import math
    with open(os.path.join(os.path.dirname(ROOT), "common", "rtanh", "rtanh.json"), encoding="utf-8") as fh:
        tj = json.load(fh)
    q10, q10b = tj["q"][10], math.nextafter(tj["q"][10], math.inf)
    with open(os.path.join(os.path.dirname(ROOT), "common", "rtanh", "python", "rtanh.py"), encoding="utf-8") as fh:
        text = fh.read()
    text, k1 = re.subn(r"^    '" + re.escape(repr(q10)) + r"',$", "    '" + repr(q10b) + "',", text, flags=re.M)
    text, k2 = re.subn(r"^    '" + re.escape(tj["q_hexfloat"][10]) + r"',$", "    '" + q10b.hex() + "',", text, flags=re.M)
    made["rtanh"] = k1 + k2
    with open(os.path.join(bdir, "rtanh.py"), "w", encoding="utf-8") as fh:
        fh.write(text)
    M._QSILU_PY = os.path.join(bdir, "qsilu.py")
    M._RSILU_PY = os.path.join(bdir, "rsilu.py")
    M._RTANH_PY = os.path.join(bdir, "rtanh.py")

    def _nnx(fn):
        """(stored copy: scrubbed before the cut; code; the raw text for the checks), or three None"""
        for lib in LIBS:
            sys.modules.pop(lib, None)
        _reset_gates(M)
        try:
            fn()
            return None, None, None
        except NnxError as e:
            return PT.scrub(str(e))[:300], e.code, str(e)[:300]
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", None, f"{type(e).__name__}: {str(e)[:300]}"
    for n in ("tfm-qswiglu-layernorm", "tfm-rswiglu-layernorm", "mlp-qsilu", "mlp-rsilu", "mlp-tanh"):
        r = {"edited_lines": made}
        r["load"], r["load_code"], ld = _nnx(lambda: load_wo(torch, os.path.join(DATA, n + ".pt")))
        r["gates_after_load"] = gates(M)
        r["constructor"], r["constructor_code"], co = _nnx(lambda: build(nt, n))
        r["ok"] = bool(made == {"qsilu": 1, "rsilu": 1, "rtanh": 2} and r["load_code"] == "E_UNSUPPORTED"
                       and r["constructor_code"] == "E_UNSUPPORTED" and ld == co
                       and gates_ok(r["gates_after_load"], None))
        rows["broken:" + n] = r
    # brokenjson: rtanh.py itself unchanged, but the rtanh.json next to it (the library's own check_consts reads
    # ../rtanh.json) has q10 one ulp up: refused at load by that check, as by the constructor
    jdir = os.path.join(tmp, "brokenjson")
    os.makedirs(os.path.join(jdir, "python"), exist_ok=True)
    with open(os.path.join(os.path.dirname(ROOT), "common", "rtanh", "python", "rtanh.py"), encoding="utf-8") as fh:
        text = fh.read()
    with open(os.path.join(jdir, "python", "rtanh.py"), "w", encoding="utf-8") as fh:
        fh.write(text)
    tj["q"][10] = q10b
    with open(os.path.join(jdir, "rtanh.json"), "w", encoding="utf-8") as fh:
        json.dump(tj, fh)
    M._RTANH_PY = os.path.join(jdir, "python", "rtanh.py")
    n = "mlp-tanh"
    r = {}
    r["load"], r["load_code"], ld = _nnx(lambda: load_wo(torch, os.path.join(DATA, n + ".pt")))
    r["gates_after_load"] = gates(M)
    r["constructor"], r["constructor_code"], co = _nnx(lambda: build(nt, n))
    r["ok"] = bool(r["load_code"] == "E_UNSUPPORTED" and r["constructor_code"] == "E_UNSUPPORTED"
                   and ld == co and "rtanh.json" in (ld or "") and gates_ok(r["gates_after_load"], None))
    rows["brokenjson:" + n] = r
    return {"ok": all(v["ok"] for v in rows.values()), "cases": rows}


# ------------------------------------------------------------------------------------------------ part named
def part_named(tmp):
    torch, nt, M = _fresh()
    from nnx_tfm.metal import plan as MTP
    MTP._AVAIL[:] = [False]                                       # no MPS query
    from nnx_tfm.spec import NnxError
    m = load_wo(torch, os.path.join(DATA, NAMED + ".pt"))
    r = {"block_backend": m.block_backend, "token_kept": m._metal_token is not None, "after_load": gates(M)}
    raw = None                    # the raw text for the check; r["raised"] is its stored copy, scrubbed before the cut
    try:
        outs(torch, m, "tfm", _ref(torch, NAMED)["xs"])
        r["raised"] = None
    except NnxError as e:
        r["raised"], r["code"], raw = PT.scrub(str(e))[:300], e.code, str(e)[:300]
    except Exception as e:  # noqa: BLE001
        r["raised"], r["code"], raw = f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", None, f"{type(e).__name__}: {str(e)[:300]}"
    r["ok"] = bool(r["block_backend"] == "auto" and r["token_kept"] and gates_ok(r["after_load"], "QS")
                   and r.get("code") == "E_STATE"
                   and "not registered in this process" in (raw or ""))
    return r


# ------------------------------------------------------------------------------------------------ part helpers
def part_helpers(tmp):
    torch, nt, M = _fresh()
    R = torch.load(os.path.join(DATA, "helpers.ref.pt"), weights_only=True)
    r = {}
    try:
        q1 = M.qswiglu_f32_exact(R["u1"], 1)                     # no model built in this process
        r["after_qswiglu"] = gates(M)
        q2 = M.qswiglu_f32_exact(R["u2"], 8)
        r1 = M.rswiglu_f32_exact(R["u1"], 1)
        r["after_rswiglu"] = gates(M)
        r2 = M.rswiglu_f32_exact(R["u2"], 8)
        t1 = M.rtanh_module().rtanh_torch(R["u1"])                # the tanh library's float64 function, no model built
        r["after_rtanh"] = gates(M)
        t2 = M.rtanh_module().rtanh_torch(R["u2"])
        r["bits"] = {"q1": bits(q1) == bits(R["q1"]), "q2": bits(q2) == bits(R["q2"]), "r1": bits(r1) == bits(R["r1"]),
                     "r2": bits(r2) == bits(R["r2"]), "t1": bits(t1) == bits(R["t1"]), "t2": bits(t2) == bits(R["t2"])}
        r["pairs"] = int(R["u1"].shape[0] + R["u2"].numel() // 2)
        r["nan_outputs"] = {"q1": int(torch.isnan(q1).sum()), "r1": int(torch.isnan(r1).sum()), "t1": int(torch.isnan(t1).sum())}
        # 1.5.1 (plan D7): the loaders' fast path is one global read, no lock: with both gates loaded the public helpers
        # trace under torch.compile(fullgraph) in one graph (a lock taken on every call is a context manager dynamo rejects)
        if os.environ.get("SKIP_COMPILE"):     # a skipped sub-part (main lists it as "parts.helpers.compiled"); ok counts the rest
            r["compiled"], compiled_ok = PT.part_skipped(PT.REASONS["skipCompile"], []), True
        else:
            import torch._dynamo
            from torch._dynamo.utils import counters
            r["compiled"] = {}
            for nm, f, want in (("q2", M.qswiglu_f32_exact, q2), ("r2", M.rswiglu_f32_exact, r2), ("t2", None, t2)):
                torch._dynamo.reset()
                counters.clear()
                c = r["compiled"][nm] = {}
                # t2: the tanh library through its loader's fast path (rtanh_module() only reads _TS once loaded)
                fn = (lambda u: M.rtanh_module().rtanh_torch(u)) if f is None else (lambda u, f=f: f(u, 8))
                try:
                    got = torch.compile(fn, fullgraph=True, dynamic=False, backend="eager")(R["u2"])
                    c["bits"] = bits(got) == bits(want)
                except Exception as e:  # noqa: BLE001
                    c.update(bits=False, error=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}")
                c["graphs"] = int(counters["stats"].get("unique_graphs", 0))
                c["breaks"] = int(sum(counters["graph_break"].values()))
            torch._dynamo.reset()
            compiled_ok = all(v["bits"] and v["graphs"] == 1 and v["breaks"] == 0 for v in r["compiled"].values())
        r["ok"] = bool(all(r["bits"].values()) and r["after_qswiglu"] == {"QS": True, "RS": False, "TS": False}
                       and r["after_rswiglu"] == {"QS": True, "RS": True, "TS": False}
                       and r["after_rtanh"] == {"QS": True, "RS": True, "TS": True} and compiled_ok)
    except Exception as e:  # noqa: BLE001
        r.update(ok=False, error=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", frames=_tb(e))
    return r


# ------------------------------------------------------------------------------------------------ part threads
LIB_GLOBAL = {"qsilu": "_QS", "rsilu": "_RS", "rtanh": "_TS"}                       # model's global of each library
LIB_PATH = {"qsilu": "_QSILU_PY", "rsilu": "_RSILU_PY", "rtanh": "_RTANH_PY"}         # model's file path of each library
LIB_LOADER = {"qsilu": "qsilu_module", "rsilu": "rsilu_module", "rtanh": "rtanh_module"}
LIB_LAST = {"qsilu": ("qswiglu_f32_exact", "qswiglu", "QSwiGLUFFN"), "rsilu": ("rswiglu",), "rtanh": ("rtanh_ref", "rtanh_torch")}
LIB_CASE = {"qsilu": "mlp-qsilu", "rsilu": "mlp-rsilu", "rtanh": "mlp-tanh"}           # an MLP case that needs the library


def _lib_complete(lib, mod):
    """A module of the library whose execution finished (the names defined after its hold "mid"; rtanh_torch is rtanh.py's
    last statement, QSwiGLUFFN qsilu.py's)."""
    return mod is not None and all(hasattr(mod, a) for a in LIB_LAST[lib])


def _lib_reset(M, lib):
    """A fresh execution for the next load of lib: model's global None and the module popped from sys.modules."""
    setattr(M, LIB_GLOBAL[lib], None)
    sys.modules.pop(lib, None)


def _count_lib_execs(M):
    """An audit hook (it only observes) counting the executions of qsilu.py's, rsilu.py's and rtanh.py's module code. Returns
    (libs: {basename: path}, execs: {basename: count})."""
    libs = {os.path.basename(M._QSILU_PY): M._QSILU_PY, os.path.basename(M._RSILU_PY): M._RSILU_PY,
            os.path.basename(M._RTANH_PY): M._RTANH_PY}
    execs = dict.fromkeys(libs, 0)

    def audit(event, args):
        if event == "exec" and args and getattr(args[0], "co_name", None) == "<module>":
            b = os.path.basename(getattr(args[0], "co_filename", "") or "")
            if b in execs:
                execs[b] += 1
    sys.addaudithook(audit)
    return libs, execs


def _hold_lines(path):
    """A library file's hold lines for _hold_trace: mid and late = the lines that start with its HOLD_PREFIXES (qsilu.py,
    rsilu.py: mid = the "_METAL_SRC = " line, late = the "_BACKENDS = " line, after the custom ops and the register_vmap rules;
    rtanh.py: mid = the "_RTANH_FUNCTION = " line, late = the "def _rtanh_function(" line), end = the module body's last
    statement (its first decorator if it has any)."""
    import ast
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    lines = src.splitlines()
    pre = HOLD_PREFIXES[os.path.basename(path)]
    at = {w: next(i for i, ln in enumerate(lines, 1) if ln.startswith(p)) for w, p in (("mid", pre[0]), ("late", pre[1]))}
    last = ast.parse(src).body[-1]
    at["end"] = min([last.lineno] + [d.lineno for d in getattr(last, "decorator_list", [])])
    return at


def _hold_trace(libs, holds, points=("start", "mid")):
    """A trace function (threading.settrace / sys.settrace): every execution of a library file (a basename in libs) calls
    holds[basename]("start") at its first line and holds[basename]("mid") at its mid line of _hold_lines (qsilu.py, rsilu.py:
    after the constants and the reference functions, before the Metal source, the custom ops and the public qsilu / qswiglu,
    rsilu / rswiglu; rtanh.py: after the constants, the numpy reference and the torch forward, before rtanh_torch); with
    "late" / "end" in points also at the other lines of _hold_lines (2026-11-26, threads.forkmid): a deterministic
    stand-in for a slow first import, the file stays half executed while the hold lasts."""
    at = {b: _hold_lines(p) for b, p in libs.items()}
    done = {}                                                     # frame -> the holds it has had

    def local(frame, event, arg):
        if event == "line":
            b = os.path.basename(frame.f_code.co_filename)
            d = done.setdefault(frame, set())
            where = "start" if not d else next((w for w in points if w != "start" and w not in d
                                                and frame.f_lineno == at[b][w]), None)
            if where:
                d.add(where)
                if where in points:
                    holds[b](where)
        return local

    def trace(frame, event, arg):
        if event == "call" and frame.f_code.co_name == "<module>" and os.path.basename(frame.f_code.co_filename) in libs:
            return local
        return None
    return trace


def part_threads_race(tmp):
    """threads.race: THREAD_N threads behind a Barrier pickle.loads the five gate models of THREAD_CASES (two threads each)
    and run their forwards, every library execution held THREAD_HOLD_S at "start" and at "mid"; sys.dont_write_bytecode is
    the sentinel 7 meanwhile."""
    import threading
    torch, nt, M = _fresh()
    libs, execs = _count_lib_execs(M)
    blobs, refs = {}, {}
    for n in THREAD_CASES:
        with open(os.path.join(DATA, n + ".pkl"), "rb") as fh:
            blobs[n] = fh.read()
        refs[n] = _ref(torch, n)
    holds = dict.fromkeys(libs, lambda where: time.sleep(THREAD_HOLD_S))
    bar = threading.Barrier(THREAD_N)
    rows = [{"case": THREAD_CASES[i % len(THREAD_CASES)]} for i in range(THREAD_N)]

    def work(i):
        r = rows[i]
        try:
            bar.wait(THREAD_JOIN_S)
            m = pickle.loads(blobs[r["case"]])
            r["loaded"] = True
            r["bits"] = same_bits(outs(torch, m, CASES[r["case"]]["kind"], refs[r["case"]]["xs"]), refs[r["case"]]["ref"])
        except Exception as e:  # noqa: BLE001
            r["error"] = f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
            r["frames"] = _tb(e)
    keep = sys.dont_write_bytecode
    sys.dont_write_bytecode = 7          # truthy (no bytecode is written); a mixed-up save / restore leaves True or False
    threading.settrace(_hold_trace(libs, holds))
    try:
        ts = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(THREAD_N)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(THREAD_JOIN_S)
    finally:
        threading.settrace(None)
        flag, sys.dont_write_bytecode = sys.dont_write_bytecode, keep
    r = {"threads": rows, "hung": sum(t.is_alive() for t in ts), "execs": dict(execs), "flag_after": repr(flag)}
    qs, rs, ts = M._QS, M._RS, M._TS
    r["QS_is_module"] = qs is not None and qs is sys.modules.get("qsilu")
    r["RS_is_module"] = rs is not None and rs is sys.modules.get("rsilu")
    r["TS_is_module"] = ts is not None and ts is sys.modules.get("rtanh")
    try:
        r["again_same"] = M.qsilu_module() is qs and M.rsilu_module() is rs and M.rtanh_module() is ts
    except Exception as e:  # noqa: BLE001
        r["again_same"], r["again_error"] = False, f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
    r["errors"] = sum("error" in x for x in rows)
    r["ok"] = bool(r["hung"] == 0 and r["errors"] == 0 and all(x.get("bits") for x in rows) and len(execs) == 3
                   and all(v == 1 for v in execs.values()) and r["QS_is_module"] and r["RS_is_module"] and r["TS_is_module"]
                   and r["again_same"] and type(flag) is int and flag == 7)
    return r


def _flag_round(M, execs, a_lib, b_lib):
    """One round of threads.flag: thread A calls the loader of a_lib, thread B (once A executes) that of b_lib; both
    libraries are fresh. Returns the round's record (execs: the executions of the two files during the round)."""
    import threading
    qb, rb = os.path.basename(getattr(M, LIB_PATH[a_lib])), os.path.basename(getattr(M, LIB_PATH[b_lib]))
    a_in, b_in, a_done = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def hold_a(where):
        if where == "start":
            a_in.set()
            time.sleep(THREAD_HOLD_S)
            seen["b_in_while_a_executes"] = b_in.wait(THREAD_EVENT_S)

    def hold_b(where):
        if where == "start":
            b_in.set()
            time.sleep(3 * THREAD_HOLD_S)
            seen["a_done_while_b_executes"] = a_done.wait(THREAD_EVENT_S)
    res = {}

    def run(key, fn, done=None):
        try:
            res[key] = fn()
        except Exception as e:  # noqa: BLE001
            res[key + "_error"] = f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
        finally:
            if done is not None:
                done.set()
    e0 = dict(execs)
    keep = sys.dont_write_bytecode
    sys.dont_write_bytecode = 7
    threading.settrace(_hold_trace({qb: getattr(M, LIB_PATH[a_lib]), rb: getattr(M, LIB_PATH[b_lib])},
                                   {qb: hold_a, rb: hold_b}))
    try:
        ta = threading.Thread(target=run, args=("a", getattr(M, LIB_LOADER[a_lib]), a_done), daemon=True)
        tb = threading.Thread(target=run, args=("b", getattr(M, LIB_LOADER[b_lib])), daemon=True)
        ta.start()
        a_started = a_in.wait(THREAD_JOIN_S)
        tb.start()
        ta.join(THREAD_JOIN_S)
        tb.join(THREAD_JOIN_S)
    finally:
        threading.settrace(None)
        flag, sys.dont_write_bytecode = sys.dont_write_bytecode, keep
    ex = {b: execs[b] - e0[b] for b in (qb, rb)}
    r = {"libs": [a_lib, b_lib], "a_started": a_started, "hung": int(ta.is_alive()) + int(tb.is_alive()), "execs": ex,
         "flag_after": repr(flag), "errors": {k: v for k, v in res.items() if k.endswith("_error")}, **seen}
    r["a_complete"] = res.get("a") is not None and res["a"] is getattr(M, LIB_GLOBAL[a_lib]) \
        and res["a"] is sys.modules.get(a_lib) and _lib_complete(a_lib, res["a"])
    r["b_complete"] = res.get("b") is not None and res["b"] is getattr(M, LIB_GLOBAL[b_lib]) \
        and res["b"] is sys.modules.get(b_lib) and _lib_complete(b_lib, res["b"])
    r["ok"] = bool(a_started and r["hung"] == 0 and not r["errors"] and r["a_complete"] and r["b_complete"]
                   and all(v == 1 for v in ex.values()) and type(flag) is int and flag == 7)
    return r


def part_threads_flag(tmp):
    """threads.flag: thread A calls qsilu_module(); its execution of qsilu.py sets the event a_in at "start", holds
    THREAD_HOLD_S and then waits (at most THREAD_EVENT_S) for b_in. Once a_in is set, thread B calls rsilu_module(); its
    execution of rsilu.py sets b_in at "start", holds 3 * THREAD_HOLD_S and then waits (at most THREAD_EVENT_S) until A's
    qsilu_module() has returned. Without one lock for both libraries B saves A's True and restores it last (True); with it B
    cannot start while A executes (A's wait for b_in times out) and the flag ends as the sentinel 7. The same two rounds
    with the tanh library (record "tanh"): A rtanh_module() and B qsilu_module(), then A qsilu_module() and B
    rtanh_module(), each library fresh (model's global None, its module popped) before its round."""
    torch, nt, M = _fresh()
    libs, execs = _count_lib_execs(M)
    r = _flag_round(M, execs, "qsilu", "rsilu")
    t = {}
    for a_lib, b_lib in (("rtanh", "qsilu"), ("qsilu", "rtanh")):
        _lib_reset(M, a_lib)
        _lib_reset(M, b_lib)
        t[f"{a_lib}-{b_lib}"] = _flag_round(M, execs, a_lib, b_lib)
    t["ok"] = all(v["ok"] for v in t.values())
    r["tanh"] = t
    r["ok"] = bool(r["ok"] and t["ok"])
    return r


def part_threads_fork(tmp):
    """threads.fork: a thread takes model._GATE_LOCK and keeps it; the main thread os.fork()s. The grandchild: its
    _GATE_LOCK is free (acquire(blocking=False)), then qsilu_module() and rtanh_module() under signal.alarm(FORK_ALARM_S)
    give complete modules; it reports through a pipe and leaves with os._exit(0 / 1). The child releases its thread and waits
    for the grandchild at most FORK_WAIT_S (then kills it: fail); its own _GATE_LOCK is still the one it had before the fork. A
    DeprecationWarning about fork() in a multi-threaded process is recorded, not failed."""
    import signal
    import threading
    import warnings
    torch, nt, M = _fresh()
    lock0 = M._GATE_LOCK
    held, release = threading.Event(), threading.Event()

    def holder():
        with M._GATE_LOCK:
            held.set()
            release.wait(THREAD_JOIN_S)
    th = threading.Thread(target=holder, daemon=True)
    th.start()
    r = {"held": held.wait(THREAD_JOIN_S)}
    rfd, wfd = os.pipe()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        pid = os.fork()
        if pid == 0:                                              # the grandchild: report, then os._exit, never return
            code, g = 1, {}
            try:
                os.close(rfd)
                g["new_lock"] = M._GATE_LOCK.acquire(blocking=False)
                if g["new_lock"]:
                    M._GATE_LOCK.release()
                    signal.alarm(FORK_ALARM_S)
                    mod = M.qsilu_module()
                    tmod = M.rtanh_module()
                    signal.alarm(0)
                    g["complete"] = (hasattr(mod, "qswiglu_f32_exact") and hasattr(mod, "qswiglu")   # qswiglu: after "mid"
                                     and mod is M._QS and mod is sys.modules.get("qsilu"))
                    g["complete_rtanh"] = _lib_complete("rtanh", tmod) and tmod is M._TS and tmod is sys.modules.get("rtanh")
                code = 0 if g.get("new_lock") and g.get("complete") and g.get("complete_rtanh") else 1
            except BaseException as e:  # noqa: BLE001
                g["error"] = f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
            finally:
                try:
                    os.write(wfd, json.dumps(g).encode())
                finally:
                    os._exit(code)
    os.close(wfd)
    r["fork_warnings"] = [f"{w.category.__name__}: {str(w.message)[:200]}" for w in wl]
    r["parent_lock_kept"] = M._GATE_LOCK is lock0
    release.set()
    th.join(THREAD_JOIN_S)
    status, t0 = None, time.time()
    while time.time() - t0 < FORK_WAIT_S:
        p, st = os.waitpid(pid, os.WNOHANG)
        if p:
            status = st
            break
        time.sleep(0.02)
    r["grandchild_seconds"] = round(time.time() - t0, 2)
    if status is None:                                            # our own grandchild: stop it
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        r["timeout"] = True
    else:
        r["exit"] = os.waitstatus_to_exitcode(status)
    chunks = []
    while True:
        b = os.read(rfd, 65536)
        if not b:
            break
        chunks.append(b)
    os.close(rfd)
    try:
        r["grandchild"] = json.loads(b"".join(chunks).decode() or "null")
    except ValueError:
        r["grandchild"] = None
    g = r["grandchild"] or {}
    r["ok"] = bool(r["held"] and r["parent_lock_kept"] and status is not None and r.get("exit") == 0
                   and g.get("new_lock") is True and g.get("complete") is True and g.get("complete_rtanh") is True)
    return r


def _q_complete(mod):
    """A qsilu module whose execution finished (QSwiGLUFFN is its last statement)."""
    return mod is not None and all(hasattr(mod, a) for a in ("qswiglu_f32_exact", "qswiglu", "QSwiGLUFFN"))


def _superreload(mod):
    """IPython's %autoreload (extensions/autoreload.py, superreload): the module's namespace is cleared except __name__
    and __loader__, then importlib.reload executes the file again in the same dict (on failure the old dict is put
    back). The patching of old classes and functions that IPython does afterwards is left out: it does not touch the
    module's state."""
    old = mod.__dict__.copy()
    mod.__dict__.clear()
    mod.__dict__["__name__"] = old["__name__"]
    mod.__dict__["__loader__"] = old["__loader__"]
    try:
        return importlib.reload(mod)
    except BaseException:
        mod.__dict__.update(old)
        raise


def _wait_grandchild(pid, rfd):
    """The caller's side of a fork: wait at most FORK_WAIT_S for the grandchild pid (then kill it), read its JSON report
    from rfd. Returns {"exit" or "timeout", "grandchild_seconds", "grandchild": the report or None}."""
    import signal
    r, status, t0 = {}, None, time.time()
    while time.time() - t0 < FORK_WAIT_S:
        p, st = os.waitpid(pid, os.WNOHANG)
        if p:
            status = st
            break
        time.sleep(0.02)
    r["grandchild_seconds"] = round(time.time() - t0, 2)
    if status is None:                                            # our own grandchild: stop it
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        r["timeout"] = True
    else:
        r["exit"] = os.waitstatus_to_exitcode(status)
    chunks = []
    while True:
        b = os.read(rfd, 65536)
        if not b:
            break
        chunks.append(b)
    os.close(rfd)
    try:
        r["grandchild"] = json.loads(b"".join(chunks).decode() or "null")
    except ValueError:
        r["grandchild"] = None
    return r


def _grandchild_exit(wfd, g, ok):
    """The grandchild's end: write the report g, then os._exit(0 if ok else 1); never returns."""
    try:
        os.write(wfd, json.dumps(g, default=str).encode())
    finally:
        os._exit(0 if ok else 1)


def _fork_report(check):
    """os.fork(); the grandchild runs check(g) (it fills the report g and returns True when its asserts hold) under
    signal.alarm(FORK_ALARM_S) and leaves through _grandchild_exit; the caller gets _wait_grandchild's result plus the
    fork warnings (recorded, not failed) and ok = exit 0."""
    import signal
    import warnings
    rfd, wfd = os.pipe()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        pid = os.fork()
        if pid == 0:
            g, ok = {}, False
            try:
                os.close(rfd)
                signal.alarm(FORK_ALARM_S)
                ok = bool(check(g))
                signal.alarm(0)
            except BaseException as e:  # noqa: BLE001
                g["error"] = f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
            finally:
                _grandchild_exit(wfd, g, ok)
    os.close(wfd)
    r = _wait_grandchild(pid, rfd)
    r["fork_warnings"] = [f"{w.category.__name__}: {str(w.message)[:200]}" for w in wl]
    r["ok"] = r.get("exit") == 0 and isinstance(r["grandchild"], dict)
    return r


def _count_hook(Mod):
    """Wrap Mod._new_gate_lock_after_fork with a call counter (the at-fork hook looks the name up in the module's dict at
    each fork, so the wrapper sees every run of every hook registered for this module dict). Returns the counter list."""
    calls, orig = [], Mod._new_gate_lock_after_fork

    def counting():
        calls.append(1)
        return orig()
    Mod._new_gate_lock_after_fork = counting
    return calls


def part_threads_reload(tmp):
    """threads.reload: the gate state survives importlib.reload(model) and IPython's superreload (sub-cases midload, plain,
    super), a holder without the rtanh slot (as 1.5.1's model.py makes it) gets the slot at a reload and keeps the rest
    (oldholder), the at-fork hook stays one per module dict, and a second import of nnx_tfm.model shares the state and ends
    on the same new lock as the first in a forked child (copies)."""
    import threading
    torch, nt, M = _fresh()
    libs, execs = _count_lib_execs(M)
    qb = os.path.basename(M._QSILU_PY)
    r = {}
    # midload: a reload while thread A executes qsilu.py (held at "mid") keeps A's lock: B waits for A's module
    hit, go, res = threading.Event(), threading.Event(), {}

    def hold(where):
        if where == "mid":
            hit.set()
            go.wait(THREAD_JOIN_S)

    def run(key, fn, trace=None):
        if trace is not None:
            sys.settrace(trace)
        try:
            res[key] = fn()
        except Exception as e:  # noqa: BLE001
            res[key + "_error"] = f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
        finally:
            sys.settrace(None)
    lock0 = M._GATE_LOCK
    ta = threading.Thread(target=run, args=("a", M.qsilu_module, _hold_trace({qb: M._QSILU_PY}, {qb: hold})), daemon=True)
    ta.start()
    mid = {"hit": hit.wait(THREAD_JOIN_S)}
    try:
        importlib.reload(M)
        _superreload(M)
        mid["lock_same"] = M._GATE_LOCK is lock0
        tb = threading.Thread(target=run, args=("b", M.qsilu_module), daemon=True)
        tb.start()
        tb.join(RELOAD_WAIT_S)
        mid["b_waited"] = tb.is_alive()
    finally:
        go.set()
    ta.join(THREAD_JOIN_S)
    tb.join(THREAD_JOIN_S)
    mid["hung"] = int(ta.is_alive()) + int(tb.is_alive())
    mid["errors"] = {k: v for k, v in res.items() if k.endswith("_error")}
    mid["a_complete"] = _q_complete(res.get("a"))
    mid["b_is_a"] = res.get("b") is not None and res.get("b") is res.get("a")
    mid["QS_is_module"] = M._QS is not None and M._QS is res.get("a") and M._QS is sys.modules.get("qsilu")
    mid["execs"] = dict(execs)
    mid["ok"] = bool(mid["hit"] and mid["lock_same"] and mid["b_waited"] and not mid["hung"] and not mid["errors"]
                     and mid["a_complete"] and mid["b_is_a"] and mid["QS_is_module"] and execs[qb] == 1)
    r["midload"] = mid
    # plain / super: models made before the reloads keep working, the state objects stay
    names = ("tfm-qswiglu-layernorm", "mlp-rsilu", "mlp-tanh")
    blobs, refs = {}, {}
    for n in names:
        with open(os.path.join(DATA, n + ".pkl"), "rb") as fh:
            blobs[n] = fh.read()
        refs[n] = _ref(torch, n)
    def all_bits(ms):
        return all(same_bits(outs(torch, ms[n], CASES[n]["kind"], refs[n]["xs"]), refs[n]["ref"]) for n in names)
    old = {n: pickle.loads(blobs[n]) for n in names}
    before = all_bits(old)
    qs, rs, ts, lock = M._QS, M._RS, M._TS, M._GATE_LOCK
    e0 = dict(execs)
    for sub, fn in (("plain", importlib.reload), ("super", _superreload)):
        row = {"before_bits": before}
        try:
            for _ in range(2):
                fn(M)
            row.update(module_same=sys.modules.get("nnx_tfm.model") is M, QS_same=M._QS is qs, RS_same=M._RS is rs,
                       TS_same=M._TS is ts, lock_same=M._GATE_LOCK is lock)
            row["old_bits"] = all_bits(old)
            row["new_bits"] = all_bits({n: pickle.loads(blobs[n]) for n in names})
        except Exception as e:  # noqa: BLE001
            row.update(error=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", frames=_tb(e))
        row["execs"] = dict(execs)
        row["ok"] = bool(row["before_bits"] and "error" not in row and row["module_same"] and row["QS_same"]
                         and row["RS_same"] and row["TS_same"] and row["lock_same"] and row["old_bits"] and row["new_bits"]
                         and execs == e0)
        r[sub] = row
    # oldholder: the holder and the module dict as a model.py without the rtanh slot leaves them (no "ts" in the holder; no
    # _TS, rtanh_module, _RTANH_PY, _RTANH_PROBES in the dict), then importlib.reload: the slot is added (None), _QS, _RS,
    # the lock and the holder stay; unpickling mlp-tanh loads the library (the module already imported: no execution) and
    # its forward is bit-equal to child A's
    od = {}
    try:
        H = nt._model_gate_state
        H.pop("ts", None)
        for k in ("_TS", "rtanh_module", "_RTANH_PY", "_RTANH_PROBES"):
            M.__dict__.pop(k, None)
        od["prepared"] = "ts" not in H and not hasattr(M, "_TS")
        importlib.reload(M)
        od.update(slot_added="ts" in H and H["ts"] is None, TS_none=M._TS is None, QS_same=M._QS is qs, RS_same=M._RS is rs,
                  lock_same=M._GATE_LOCK is lock, holder_same=nt._model_gate_state is H and M._G is H)
        n = "mlp-tanh"
        od["bits"] = same_bits(outs(torch, pickle.loads(blobs[n]), CASES[n]["kind"], refs[n]["xs"]), refs[n]["ref"])
        od["TS_reused"] = M._TS is ts and H["ts"] is ts
    except Exception as e:  # noqa: BLE001
        od.update(error=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", frames=_tb(e))
    od["execs"] = dict(execs)
    od["ok"] = bool("error" not in od and od["prepared"] and od["slot_added"] and od["TS_none"] and od["QS_same"]
                    and od["RS_same"] and od["lock_same"] and od["holder_same"] and od["bits"] and od["TS_reused"]
                    and execs == e0)
    r["oldholder"] = od
    # copies: a second import under a new module object; a thread holds the shared lock while the main thread forks
    cp = {}
    try:
        del sys.modules["nnx_tfm.model"]
        M2 = importlib.import_module("nnx_tfm.model")
        cp.update(new_object=M2 is not M, QS_shared=M2._QS is M._QS is qs, RS_shared=M2._RS is M._RS is rs,
                  TS_shared=M2._TS is M._TS is ts, lock_shared=M2._GATE_LOCK is M._GATE_LOCK)
        calls1, calls2 = _count_hook(M), _count_hook(M2)
        lockp = M._GATE_LOCK
        held, release = threading.Event(), threading.Event()

        def holder():
            with lockp:
                held.set()
                release.wait(THREAD_JOIN_S)
        th = threading.Thread(target=holder, daemon=True)
        th.start()
        cp["held"] = held.wait(THREAD_JOIN_S)

        def check(g):
            g.update(hooks_first=len(calls1), hooks_second=len(calls2), one_lock=M._GATE_LOCK is M2._GATE_LOCK,
                     new_lock=M._GATE_LOCK is not lockp and M2._GATE_LOCK is not lockp)
            g["free"] = M._GATE_LOCK.acquire(blocking=False)
            if g["free"]:
                M._GATE_LOCK.release()
            g["load_same"] = M2.qsilu_module() is qs and M.rsilu_module() is rs and M2.rtanh_module() is ts
            return (g["hooks_first"] == 1 and g["hooks_second"] == 1 and g["one_lock"] and g["new_lock"] and g["free"]
                    and g["load_same"])
        try:
            cp["fork"] = _fork_report(check)
        finally:
            release.set()
            th.join(THREAD_JOIN_S)
        cp["parent_lock_kept"] = M._GATE_LOCK is lockp and M2._GATE_LOCK is lockp
    except Exception as e:  # noqa: BLE001
        cp.update(error=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", frames=_tb(e))
    cp["ok"] = bool("error" not in cp and cp["new_object"] and cp["QS_shared"] and cp["RS_shared"] and cp["TS_shared"]
                    and cp["lock_shared"] and cp["held"] and cp["fork"]["ok"] and cp["parent_lock_kept"])
    r["copies"] = cp
    r["ok"] = all(r[k]["ok"] for k in ("midload", "plain", "super", "oldholder", "copies"))
    return r


def _lib_state(M, lib):
    g = getattr(M, LIB_GLOBAL[lib])
    return None if g is None else "complete" if _lib_complete(lib, g) else "half"


def _reentry_lib(M, execs, lib):
    """threads.reentry for one library (sub-cases catch and propagate); the library is fresh before each sub-case."""
    from nnx_tfm.spec import NnxError
    path = getattr(M, LIB_PATH[lib])
    qb, G = os.path.basename(path), LIB_GLOBAL[lib][1:]
    r = {}
    for sub in ("catch", "propagate"):
        if sub == "propagate" or getattr(M, LIB_GLOBAL[lib]) is not None:   # a fresh execution for this sub-case
            _lib_reset(M, lib)
        row, inner, e0 = {}, {}, execs[qb]
        raw = {}                  # the raw inner message for the check; inner["message"] is its stored copy

        def hold(where, sub=sub, inner=inner, raw=raw):
            if where != "mid":
                return
            try:
                m = getattr(M, LIB_LOADER[lib])()
                inner["got"] = "complete" if _lib_complete(lib, m) else "half"
            except NnxError as e:
                inner.update(got="NnxError:" + str(e.code), message=PT.scrub(str(e))[:300])
                raw["message"] = str(e)[:300]
                if sub == "propagate":
                    raise
            except Exception as e:  # noqa: BLE001
                inner["got"] = f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
            finally:
                inner[G + "_after_inner"] = _lib_state(M, lib)
        keep = sys.dont_write_bytecode
        sys.dont_write_bytecode = 7
        sys.settrace(_hold_trace({qb: path}, {qb: hold}))
        try:
            got = getattr(M, LIB_LOADER[lib])()
            row["outer"] = "complete" if _lib_complete(lib, got) and got is getattr(M, LIB_GLOBAL[lib]) else "other"
        except NnxError as e:
            row["outer"] = "NnxError:" + str(e.code)
        except Exception as e:  # noqa: BLE001
            row["outer"] = f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
        finally:
            sys.settrace(None)
            flag, sys.dont_write_bytecode = sys.dont_write_bytecode, keep
        row.update(inner=inner, flag_after=repr(flag), **{G + "_after_outer": _lib_state(M, lib)},
                   in_sys_modules=lib in sys.modules, loading_empty=not getattr(M, "_LOADING", {}))
        try:
            again = getattr(M, LIB_LOADER[lib])()
            row["retry_complete"] = (_lib_complete(lib, again) and again is getattr(M, LIB_GLOBAL[lib])
                                     and again is sys.modules.get(lib))
        except Exception as e:  # noqa: BLE001
            row["retry_complete"], row["retry_error"] = False, f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
        row["execs"] = execs[qb] - e0
        ok = (inner.get("got") == "NnxError:E_STATE" and "loaded again by the thread that is executing it"
              in raw.get("message", "") and inner.get(G + "_after_inner") is None and type(flag) is int and flag == 7
              and row["loading_empty"] and row["retry_complete"])
        if sub == "catch":
            ok = ok and row["outer"] == "complete" and row["execs"] == 1
        else:
            ok = (ok and row["outer"] == "NnxError:E_STATE" and row[G + "_after_outer"] is None and not row["in_sys_modules"]
                  and row["execs"] == 2)
        row["ok"] = bool(ok)
        r[sub] = row
    r["ok"] = r["catch"]["ok"] and r["propagate"]["ok"]
    return r


def part_threads_reentry(tmp):
    """threads.reentry: the executing thread's own trace function loads qsilu again at "mid" of qsilu.py's execution; it
    gets NnxError E_STATE. catch: the trace function swallows it, the outer load completes; propagate: the error fails the
    outer load, and the next load executes the file afresh. The same for rtanh.py (record "rtanh")."""
    torch, nt, M = _fresh()
    libs, execs = _count_lib_execs(M)
    r = _reentry_lib(M, execs, "qsilu")
    r["rtanh"] = _reentry_lib(M, execs, "rtanh")
    r["ok"] = bool(r["ok"] and r["rtanh"]["ok"])
    return r


def _forkmid_lib(torch, M, execs, lib):
    """threads.forkmid for one library: its execution held at each of HOLD_POINTS in turn while the main thread forks."""
    import threading
    path = getattr(M, LIB_PATH[lib])
    qb = os.path.basename(path)
    n = LIB_CASE[lib]
    with open(os.path.join(DATA, n + ".pkl"), "rb") as fh:
        blob = fh.read()
    R = _ref(torch, n)
    r = {}
    for i, point in enumerate(HOLD_POINTS):
        if i or getattr(M, LIB_GLOBAL[lib]) is not None:        # a fresh execution for the next hold
            _lib_reset(M, lib)
        hit, go, res, e0 = threading.Event(), threading.Event(), {}, execs[qb]

        def hold(where, point=point, hit=hit, go=go):
            if where == point:
                hit.set()
                go.wait(THREAD_JOIN_S)

        def a(hold=hold, res=res):
            sys.settrace(_hold_trace({qb: path}, {qb: hold}, HOLD_POINTS))
            try:
                res["a"] = getattr(M, LIB_LOADER[lib])()
            except Exception as e:  # noqa: BLE001
                res["a_error"] = f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
            finally:
                sys.settrace(None)

        def check(g):
            g.update(flag_at_fork=repr(sys.dont_write_bytecode), **{lib + "_at_fork": lib in sys.modules},
                     loading_at_fork=sorted(getattr(M, "_LOADING", {})))
            m = pickle.loads(blob)
            g["bits"] = same_bits(outs(torch, m, CASES[n]["kind"], R["xs"]), R["ref"])
            mod = getattr(M, LIB_GLOBAL[lib])
            g["complete"] = _lib_complete(lib, mod) and mod is sys.modules.get(lib)
            g["flag"] = repr(sys.dont_write_bytecode)
            g["loading_empty"] = not getattr(M, "_LOADING", {})
            return (g["bits"] and g["complete"] and type(sys.dont_write_bytecode) is int and sys.dont_write_bytecode == 7
                    and g["loading_empty"])
        keep = sys.dont_write_bytecode
        sys.dont_write_bytecode = 7
        row = {}
        ta = threading.Thread(target=a, daemon=True)
        try:
            ta.start()
            row["hit"] = hit.wait(THREAD_JOIN_S)
            row["fork"] = _fork_report(check) if row["hit"] else {"ok": False}
        finally:
            go.set()
            ta.join(THREAD_JOIN_S)
            flag, sys.dont_write_bytecode = sys.dont_write_bytecode, keep
        row.update(hung=int(ta.is_alive()), a_error=res.get("a_error"), flag_after=repr(flag), execs=execs[qb] - e0)
        got = res.get("a")
        row["a_complete"] = _lib_complete(lib, got) and got is getattr(M, LIB_GLOBAL[lib]) and got is sys.modules.get(lib)
        row["ok"] = bool(row["hit"] and row["fork"]["ok"] and not row["hung"] and row["a_complete"] and type(flag) is int
                         and flag == 7 and row["execs"] == 1)
        r[point] = row
    r["ok"] = all(r[p]["ok"] for p in HOLD_POINTS)
    return r


def part_threads_forkmid(tmp):
    """threads.forkmid: thread A's execution of qsilu.py is held at start, mid, late and end in turn while the main thread
    forks; the grandchild executes the library afresh at its first load (the at-fork repair) and its model runs. The same
    for rtanh.py with mlp-tanh (record "rtanh")."""
    torch, nt, M = _fresh()
    libs, execs = _count_lib_execs(M)
    r = _forkmid_lib(torch, M, execs, "qsilu")
    r["rtanh"] = _forkmid_lib(torch, M, execs, "rtanh")
    r["ok"] = bool(r["ok"] and r["rtanh"]["ok"])
    return r


def _forkself_lib(torch, M, execs, lib):
    """threads.forkself for one library (fresh before the call): the executing thread forks from its own trace function at
    "mid"."""
    import signal
    import threading
    import warnings
    if getattr(M, LIB_GLOBAL[lib]) is not None or lib in sys.modules:
        _lib_reset(M, lib)
    path = getattr(M, LIB_PATH[lib])
    qb, G = os.path.basename(path), LIB_GLOBAL[lib][1:]
    n = LIB_CASE[lib]
    with open(os.path.join(DATA, n + ".pkl"), "rb") as fh:
        blob = fh.read()
    R = _ref(torch, n)
    st = {"pid": None}
    e0 = execs[qb]
    rfd, wfd = os.pipe()

    def hold(where):
        if where == "mid" and st["pid"] is None:
            st["ident"] = threading.get_ident()
            st["pid"] = os.fork()                                 # 0 in the grandchild
    keep = sys.dont_write_bytecode
    sys.dont_write_bytecode = 7
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        sys.settrace(_hold_trace({qb: path}, {qb: hold}))
        try:
            got, err = getattr(M, LIB_LOADER[lib])(), None
        except BaseException as e:  # noqa: BLE001
            got, err = None, f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
        finally:
            sys.settrace(None)
    if st["pid"] == 0:                                            # the grandchild: report, then os._exit, never return
        g, ok = {}, False
        try:
            os.close(rfd)
            signal.alarm(FORK_ALARM_S)
            g.update(error_in_load=err, got_complete=_lib_complete(lib, got), same_ident=threading.get_ident() == st["ident"],
                     **{G + "_is_sys_modules": (got is not None and got is getattr(M, LIB_GLOBAL[lib])
                                                and got is sys.modules.get(lib))},
                     loading_empty=not getattr(M, "_LOADING", {}), flag=repr(sys.dont_write_bytecode), execs=execs[qb] - e0)
            flag_ok = type(sys.dont_write_bytecode) is int and sys.dont_write_bytecode == 7
            m = pickle.loads(blob)
            g["bits"] = same_bits(outs(torch, m, CASES[n]["kind"], R["xs"]), R["ref"])
            g[G + "_kept"] = getattr(M, LIB_GLOBAL[lib]) is got
            signal.alarm(0)
            ok = bool(err is None and g["got_complete"] and g["same_ident"] and g[G + "_is_sys_modules"] and g["loading_empty"]
                      and flag_ok and g["execs"] == 1 and g["bits"] and g[G + "_kept"])
        except BaseException as e:  # noqa: BLE001
            g["error"] = f"{type(e).__name__}: {PT.scrub(str(e))[:300]}"
        finally:
            _grandchild_exit(wfd, g, ok)
    os.close(wfd)
    flag, sys.dont_write_bytecode = sys.dont_write_bytecode, keep
    r = {"forked": bool(st["pid"]), "error": err, "flag_after": repr(flag), "execs": execs[qb] - e0,
         "fork_warnings": [f"{w.category.__name__}: {PT.scrub(str(w.message))[:200]}" for w in wl]}
    r["complete"] = _lib_complete(lib, got) and got is getattr(M, LIB_GLOBAL[lib]) and got is sys.modules.get(lib)
    if st["pid"]:
        r.update(_wait_grandchild(st["pid"], rfd))
    else:
        os.close(rfd)
    r["ok"] = bool(r["forked"] and err is None and r["complete"] and type(flag) is int and flag == 7 and r["execs"] == 1
                   and r.get("exit") == 0 and isinstance(r.get("grandchild"), dict))
    return r


def part_threads_forkself(tmp):
    """threads.forkself: the thread that executes qsilu.py forks from its own trace function at "mid"; the execution goes
    on in the grandchild as in the child (the at-fork repair leaves an execution of the forking thread alone). The same
    for rtanh.py with mlp-tanh (record "rtanh")."""
    torch, nt, M = _fresh()
    libs, execs = _count_lib_execs(M)
    r = _forkself_lib(torch, M, execs, "qsilu")
    r["rtanh"] = _forkself_lib(torch, M, execs, "rtanh")
    r["ok"] = bool(r["ok"] and r["rtanh"]["ok"])
    return r


# ------------------------------------------------------------------------------------------------ part mps
def part_mps_make(tmp):
    torch, nt = _plain_imports()
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return {"ok": True, "skipped": "MPS not available"}    # a signal to main(), which records the part skip "no MPS device"
    os.makedirs(DATA_MPS, exist_ok=True)
    info = {}
    for n, group in MPS_CASES.items():
        c = CASES[n]
        xs = inputs(torch, c["kind"], torch.float32)
        xm = tuple(x.to("mps") for x in xs)
        m = build(nt, n)
        torch.save(m, os.path.join(DATA_MPS, n + ".pt"))                         # whole, on the CPU
        ref = {"xs": xs}
        if c["kind"] == "tfm":
            t = nt.TfmModel(copy.deepcopy(c["cfg"]), block_backend="torch")
            t.load_state_dict(m.state_dict())
            t.eval()
            torch.save(t, os.path.join(DATA_MPS, n + ".torchbb.pt"))
            m.to("mps")
            ref["metal"] = outs(torch, m, "tfm", xm)
            info[n] = {k: v for k, v in m.block_backend_info().items() if k in ("requested", "used", "reason")}
            torch.save(m, os.path.join(DATA_MPS, n + ".mps.pt"))                 # whole, while on MPS
            t.to("mps")
            ref["torch"] = outs(torch, t, "tfm", xm)
        else:
            m.to("mps")
            ref["mlp"] = outs(torch, m, "mlp", xm)
        torch.save(ref, os.path.join(DATA_MPS, n + ".ref.pt"))
    m = build(nt, "tfm-qswiglu-layernorm", dropout=0.1)
    torch.save(m, os.path.join(DATA_MPS, FALLBACK + ".pt"))
    t = nt.TfmModel(tfm_cfg("qswiglu", "layernorm"), dropout=0.1, block_backend="torch")
    t.load_state_dict(m.state_dict())
    t.eval()
    xs = inputs(torch, "tfm", torch.float32)
    t.to("mps")
    torch.save({"xs": xs, "torch_eval": outs(torch, t, "tfm", tuple(x.to("mps") for x in xs))},
               os.path.join(DATA_MPS, FALLBACK + ".ref.pt"))
    ok = all(v["used"] == "metal" for v in info.values()) and len(info) == 4
    return {"ok": bool(ok), "block": info}


def part_mps(tmp, which):
    torch, nt, M = _fresh()
    if which in ("fallback_dropout", "fallback_disable"):
        return _mps_fallback(torch, nt, M, which)
    route, group = which.split(".")
    gate = GATE_OF[group]
    rows = {}
    for n in [k for k, g in MPS_CASES.items() if g == group]:
        R = _ref(torch, n, DATA_MPS)
        xm = tuple(x.to("mps") for x in R["xs"])
        _reset_gates(M)                   # each model shows its own load (the modules stay imported)
        r = {}
        try:
            if route == "default":
                m = load_wo(torch, os.path.join(DATA_MPS, n + ".pt"))
                want = R["metal"]
            elif route == "saved":
                m = load_wo(torch, os.path.join(DATA_MPS, n + ".mps.pt"))
                want = R["metal"]
            elif route == "torch":
                m = load_wo(torch, os.path.join(DATA_MPS, n + ".torchbb.pt"))
                want = R["torch"]
            elif route == "mlp":
                m = load_wo(torch, os.path.join(DATA_MPS, n + ".pt"))
                want = R["mlp"]
            else:
                raise ValueError(f"unknown MPS route {route!r}")
            r["after_load"] = gates(M)
            m.to("mps")
            r["bits"] = same_bits(outs(torch, m, CASES[n]["kind"], xm), want)
            if hasattr(m, "block_backend_info"):
                r["block"] = {k: v for k, v in m.block_backend_info().items() if k in ("requested", "used", "reason")}
            want_used = {"default": "metal", "saved": "metal", "torch": "torch"}.get(route)
            r["ok"] = bool(r["bits"] and gates_ok(r["after_load"], gate)
                           and (want_used is None or r["block"]["used"] == want_used))
        except Exception as e:  # noqa: BLE001
            r.update(ok=False, error=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", frames=_tb(e))
        rows[n] = r
    return {"ok": bool(rows) and all(v["ok"] for v in rows.values()), "cases": rows}


def _mps_fallback(torch, nt, M, which):
    R = _ref(torch, FALLBACK, DATA_MPS)
    xm = tuple(x.to("mps") for x in R["xs"])
    r = {"env_disable": os.environ.get("NNX_METAL_DISABLE")}
    try:
        m = load_wo(torch, os.path.join(DATA_MPS, FALLBACK + ".pt"))
        r["after_load"] = gates(M)
        m.to("mps")
        if which == "fallback_disable":
            m.eval()
            got = outs(torch, m, "tfm", xm)
            r["block"] = {k: v for k, v in m.block_backend_info().items() if k in ("requested", "used", "reason")}
            r["bits"] = same_bits(got, R["torch_eval"])
            want_reason = "NNX_METAL_DISABLE"
        else:
            m.train()
            torch.manual_seed(_S_DROPOUT)
            got = outs(torch, m, "tfm", xm)
            r["block"] = {k: v for k, v in m.block_backend_info().items() if k in ("requested", "used", "reason")}
            # the twin is built only now (its constructor loads the gate: after the unpickled model's forward)
            t = nt.TfmModel(tfm_cfg("qswiglu", "layernorm"), dropout=0.1, block_backend="torch")
            t.load_state_dict(m.state_dict())
            t.to("mps")
            t.train()
            torch.manual_seed(_S_DROPOUT)
            r["bits"] = same_bits(got, outs(torch, t, "tfm", xm))
            want_reason = "dropout"
        r["ok"] = bool(r["bits"] and gates_ok(r["after_load"], "QS") and r["block"]["used"] == "torch"
                       and want_reason in str(r["block"]["reason"]))
    except Exception as e:  # noqa: BLE001
        r.update(ok=False, error=f"{type(e).__name__}: {PT.scrub(str(e))[:300]}", frames=_tb(e))
    return r


# ------------------------------------------------------------------------------------------------ driver
def run_child(name):
    if name == "make":
        return part_make
    if name in ("compile", "error", "named", "helpers"):
        return {"compile": part_compile, "error": part_error, "named": part_named, "helpers": part_helpers}[name]
    if name in tuple("threads." + w for w in THREADS_CHILDREN):
        return {"threads.race": part_threads_race, "threads.flag": part_threads_flag, "threads.fork": part_threads_fork,
                "threads.reload": part_threads_reload, "threads.reentry": part_threads_reentry,
                "threads.forkmid": part_threads_forkmid, "threads.forkself": part_threads_forkself}[name]
    if name == "mps.make":
        return part_mps_make
    kind, _, rest = name.partition(".")
    if kind == "routes":
        route, group = rest.split(".")
        return lambda tmp: part_route(tmp, route, group)
    if kind == "mps":
        return lambda tmp: part_mps(tmp, rest)
    raise ValueError(f"unknown child {name!r}")


def child(name, json_path):
    tmp = os.path.join(os.path.dirname(json_path), name)
    os.makedirs(tmp, exist_ok=True)
    t0 = time.time()
    try:
        rec = run_child(name)(tmp)
    except Exception:  # noqa: BLE001
        import traceback
        rec = {"ok": False, "error": PT.scrub(traceback.format_exc())[-2000:]}   # scrubbed before the cut
    import torch
    rec["seconds"] = round(time.time() - t0, 1)
    rec["torch"] = torch.__version__
    with open(json_path, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    return 0 if rec.get("ok") else 1


def _spawn_child(name, extra_env=None):
    jp = os.path.join(TMP, name + ".json")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **(extra_env or {}))
    try:
        pr = subprocess.run([sys.executable, "-I", "-B", os.path.abspath(__file__), "--child", name, "--json", jp], env=env,
                            capture_output=True, text=True, timeout=CHILD_TIMEOUT_S)
        rc, tail = pr.returncode, PT.scrub(pr.stderr or "")[-1500:]   # the child's stderr, scrubbed before the cut
    except subprocess.TimeoutExpired:
        rc, tail = None, f"timeout {CHILD_TIMEOUT_S} s"
    try:
        with open(jp) as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        rec = {"ok": False, "error": "no child result", "stderr": tail}
    rec["rc"] = rc
    rec["ok"] = bool(rec.get("ok")) and rc == 0
    return rec


def _group(recs):
    return {"ok": bool(recs) and all(r["ok"] for r in recs.values()), "children": recs,
            "seconds": round(sum(r.get("seconds") or 0 for r in recs.values()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default=",".join(PARTS))
    ap.add_argument("--child", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("T20_WORKERS", "4")))
    a = ap.parse_args()
    if a.child:
        return child(a.child, a.json)
    parts = [p for p in a.part.split(",") if p]
    bad = [p for p in parts if p not in PARTS]
    if bad:
        ap.error(f"unknown part(s) {bad}; known: {list(PARTS)}")
    t0 = time.time()
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(DATA)
    res = {"parts": {}}
    mk = _spawn_child("make")
    res["parts"]["make"] = mk
    res["version"], res["torch"] = mk.get("version"), mk.get("torch")
    print("make", json.dumps({"ok": mk["ok"], "seconds": mk.get("seconds")}), flush=True)
    jobs = []
    if "routes" in parts:
        jobs += [f"routes.{r}.{g}" for r in ROUTES for g in GROUPS]
    if "threads" in parts:
        jobs += ["threads." + w for w in THREADS_CHILDREN]
    for p in ("compile", "error", "named", "helpers"):
        if p in parts:
            if p == "compile" and os.environ.get("SKIP_COMPILE"):
                res["parts"]["compile"] = PT.part_skipped(PT.REASONS["skipCompile"], [])
                continue
            jobs.append(p)
    cenv = {"TORCHINDUCTOR_CACHE_DIR": os.path.join(TMP, "compile", "cache"), "TMPDIR": os.path.join(TMP, "compile", "tmp"),
            "TORCHINDUCTOR_COMPILE_THREADS": "1"}
    for k in ("TORCHINDUCTOR_CACHE_DIR", "TMPDIR"):
        os.makedirs(cenv[k], exist_ok=True)
    recs = {}
    if mk["ok"]:
        # the compile child first: it is the longest
        jobs.sort(key=lambda j: j != "compile")
        with concurrent.futures.ThreadPoolExecutor(max(1, a.workers)) as ex:
            futs = {ex.submit(_spawn_child, j, cenv if j == "compile" else None): j for j in jobs}
            for f in concurrent.futures.as_completed(futs):
                recs[futs[f]] = f.result()
    else:
        recs = {j: {"ok": False, "error": "make failed"} for j in jobs}
    if "routes" in parts:
        res["parts"]["routes"] = _group({k: recs[k] for k in sorted(recs) if k.startswith("routes.")})
        failed = sorted(f"{k[len('routes.'):]}:{n}" for k, r in recs.items() if k.startswith("routes.")
                        for n, v in (r.get("cases") or {}).items() if not v.get("ok"))
        res["parts"]["routes"]["failed_cases"] = failed
    for p in ("compile", "error", "named", "helpers"):
        if p in recs:
            res["parts"][p] = recs[p]
    if "threads" in parts:
        res["parts"]["threads"] = _group({k: recs[k] for k in sorted(recs) if k.startswith("threads.")})
    if "mps" in parts:
        if os.environ.get("SKIP_MPS"):
            res["parts"]["mps"] = PT.part_skipped(PT.REASONS["skipMps"], [])
        else:
            mm = _spawn_child("mps.make")
            if mm.get("skipped") and mm.get("ok"):          # the make child found no MPS device (part_mps_make)
                res["parts"]["mps"] = PT.part_skipped(PT.REASONS["noMps"], [])
            else:
                mr = {"mps.make": mm}
                if mm["ok"]:
                    for w in MPS_CHILDREN:                         # one at a time (the GPU)
                        mr["mps." + w] = _spawn_child("mps." + w, {"NNX_METAL_DISABLE": "1"} if w == "fallback_disable" else None)
                else:
                    mr.update({"mps." + w: {"ok": False, "error": "mps.make failed"} for w in MPS_CHILDREN})
                res["parts"]["mps"] = _group(mr)
    for p, r in res["parts"].items():
        if p != "make":
            print(p, json.dumps({"ok": r.get("ok"), "seconds": r.get("seconds"), "skipped": r.get("skipped")}), flush=True)
    # skipped parts (skip records: pass None, no "ok") neither pass nor fail; the pass counts the parts that ran
    res["skippedParts"] = ["parts." + p for p in PT.skipped_parts(res["parts"])] + \
        (["parts.helpers.compiled"] if PT.is_part_skipped((res["parts"].get("helpers") or {}).get("compiled")) else [])
    res["pass"] = bool(all(r.get("ok") is True or PT.is_part_skipped(r) for r in res["parts"].values())
                       and all(p in res["parts"] for p in parts))
    res["seconds"] = round(time.time() - t0, 1)
    PT.write_json(OUT, res, default=str)   # error texts and cache paths are scrubbed here, after the checks
    print(json.dumps({"pass": res["pass"], "parts": {k: v.get("ok") for k, v in res["parts"].items()},
                      "skippedParts": res["skippedParts"], "seconds": res["seconds"]}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
