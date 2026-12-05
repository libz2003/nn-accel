"""A generic PyTorch training loop for nnx_tfm models (TfmModel, MlpModel; any nn.Module works). See ../../DESIGN-fit.md.

The three speed measures of the Wizard "step 0" work (runs/train-speed/PLAN-step0.md, runs/v5-tfm-full/step0sw/):
  S1  fused AdamW, ON by default (fused=True; MPS needs it explicitly, torch's default there is a per-tensor for loop).
      After a resume the param-group flags are reset (fused=True, foreach=None) and every state['step'] is moved to the
      parameter's device as float32 (load_state_dict brings back the saved flags; a wrong combination silently falls back
      to the for loop). The calls of torch.optim.adam's _fused_adam / _multi_tensor_adam / _single_tensor_adam are counted
      per trainer and checked at every log point: a different implementation than the expected one is a loud error.
  S3  no host sync inside a training step, always on: non_blocking host->device copies (the host tensors are held until an
      event says the copy is done: MPS copies straight from pageable host memory), loss / metrics / counters accumulate on the
      device and are read once per log interval, NaN / Inf guard through the 0-dim found_inf tensor that fused AdamW honours
      (update skipped, step count undone), EMA masked by it, grad-norm clipping without a sync.
  S4  torch.compile of the training forward + loss, OFF by default (compile=True): fullgraph=True, dynamic=False, fixed batch
      shapes, a second graph is a loud error (recompile_limit 1 + fail_on_recompile_limit_hit while calling it), inductor cache
      and TMPDIR inside the run directory, TORCHINDUCTOR_COMPILE_THREADS=1, evaluation stays eager.
Step 4 (fit 1.2.0): FitConfig.metal_shape = (C, K) -> metal_prepare before compile; settings gain block_backend_used /
tuning_sha256 (compared: A/B arms and resumes); the tuner's cache of metal_tuning 'cached' / 'tune' is run_dir/metal-tune.json
(DESIGN-metal.md 2.6).
The 2026-12-03 audit (fit 1.3.0, DESIGN-fit.md section 10): export='best' exports best.pt only when it is this run's best
record (no best: this run's last weights); checkpoints record the architecture ('arch') and a resume into another one is
refused; cand_softmax_ce as -log_softmax (exact at large score offsets); validation weights by an optional metric 'n_terms'.

Usage:
    from nnx_tfm import fit as F
    tr = F.Trainer(model, loss_fn, train_data, val_data, run_dir="runs/x", config=F.FitConfig(batch_size=1024, epochs=10, lr=3e-3,
                   weight_decay=0.05, schedule="onecycle", ema_decay=0.999))
    res = tr.fit()                    # results dict (also run_dir/results.json); run_dir/log.txt is the readable log
    F.check_same_settings("a/results.json", "b/results.json")     # A/B arms: refuses (SettingsMismatch) unless the speed settings match
    python -B -m nnx_tfm.fit same-settings a/results.json b/results.json

loss_fn(model, batch) -> loss (0-dim tensor) or (loss, {name: 0-dim tensor}); batch has the structure of the data (a tensor, a
tuple / list of tensors, or a dict of tensors), already on the device. It runs in train mode (compiled when compile=True) for
training and in eval mode under no_grad (always eager) for validation. Standard losses: cand_softmax_ce, cross_entropy.
Validation weights: without a metric 'n_terms', each batch's loss and metrics are weighted by its row count and divided by the
total row count, which is exact for a mean over rows (cand_softmax_ce, cross_entropy without ignored labels). A loss whose mean
has another denominator (cross_entropy with ignored labels: the labelled targets) returns that denominator as the metric 'n_terms'
(0-dim tensor; cross_entropy(..., return_terms=True) gives it): validation then weights the loss and EVERY other metric of a batch
by its n_terms and divides by the total n_terms (a per-row metric such as row accuracy is then weighted by terms, not rows); a
batch with n_terms 0 adds nothing (its nan mean is not summed); the result's 'n_terms' is the total (nan loss when it is 0). The
training log is not reweighted: every metric, n_terms too, is a mean over the logged steps.
"""

import collections
import copy
import dataclasses
import functools
import importlib
import json
import math
import os
import platform
import sys
import tempfile
import time
import types

import torch

FIT_VERSION = "1.3.0"
CKPT_FORMAT = "nnx-fit-ckpt"
RESULTS_FORMAT = "nnx-fit-results"
# settings that must be equal between two runs that are compared (A/B arms) or between a checkpoint and the run resuming it
# cpu_threads: torch.get_num_threads() when the device is the CPU (the intra-op thread count changes the reduction order and so
# the CPU trajectory; review F1), None on other devices (there the host only gathers batches, which is exact)
# block_backend_used / tuning_sha256 (step 4, DESIGN-metal.md 2.6): the block backend the first training forward ran
# ("metal" | "torch" | "n/a") and the sha256 of its Tuning (None but for "metal")
SETTINGS_COMPARED = ("fused", "compile", "device", "dtype", "cpu_threads", "torch", "python", "nnx_tfm", "fit",
                     "block_backend_used", "tuning_sha256")
BACKEND_KEYS = ("block_backend_used", "tuning_sha256")
METAL_TUNE_FILE = "metal-tune.json"     # the tuner's cache under run_dir (metal_tuning "cached" / "tune"; step 4)
_DEBUG_ENV = ("TORCH_COMPILE_DEBUG", "TORCH_COMPILE_DEBUG_DIR", "TORCH_LOGS", "TORCH_TRACE")

# What the trainer is doing right now ("step" inside a training step, else "idle" / "log" / "val" / "ckpt"). Tests read it to
# check that no host sync happens inside steps.
_PHASE = ["idle"]


class FitError(RuntimeError):
    pass


class SettingsMismatch(FitError):
    pass


# ---------------------------------------------------------------------------------------------------------------- config

@dataclasses.dataclass
class FitConfig:
    batch_size: int = 1024
    epochs: int = 1
    seed: int = 0                       # data order (and nothing else: the model's init is the caller's)
    lr: float = 1e-3                    # peak / constant learning rate (onecycle: max_lr)
    weight_decay: float = 0.0           # AdamW, matrices only (nnx_tfm.model.param_groups, scope 'matrix')
    betas: tuple = (0.9, 0.999)         # onecycle with cycle_momentum overrides beta1 every step
    eps: float = 1e-8
    schedule: str = "constant"          # constant | cosine | onecycle
    warmup_steps: int = 0               # constant / cosine: linear warmup lr * (t + 1) / warmup_steps
    min_lr_ratio: float = 0.0           # cosine: final lr = lr * min_lr_ratio
    pct_start: float = 0.3              # onecycle (torch.optim.lr_scheduler.OneCycleLR defaults, anneal 'cos', two phases)
    div_factor: float = 25.0
    final_div_factor: float = 1e4
    base_momentum: float = 0.85
    max_momentum: float = 0.95
    cycle_momentum: bool = True
    ema_decay: float = None             # None = no EMA; else EMA <- d * EMA + (1 - d) * params after every applied update
    grad_clip: float = None             # max total L2 norm of the gradients (None = no clipping)
    check_grads: bool = True            # NaN / Inf guard also looks at the gradient norm (False: only the loss, unless grad_clip
                                        # is set: then the norm is computed anyway and always guards)
    max_skips: int = None               # more skipped steps than this (checked at log points) -> FitError
    fused: bool = True                  # S1
    compile: bool = False               # S4
    log_every: int = 100
    val_every: int = None               # None = after every epoch; k = every k steps (and at the end)
    val_batch_size: int = None          # None = batch_size
    val_on: str = "auto"                # model | ema | auto (= ema when ema_decay is set)
    val_metric: str = "loss"            # 'loss' or a metric name returned by loss_fn
    val_mode: str = "min"               # min | max
    ckpt_every: int = None              # None = after every epoch; k = every k steps too
    export: str = "best"                # best | ema | last | None (nnx_tfm.export; models with tensor_dict only)
    export_name: str = None
    hold_cap: int = 64                  # host batches kept alive for in-flight copies; above it the oldest copy is waited for
    compile_cache_dir: str = None       # None = <run_dir>/inductor-cache
    compile_tmp_dir: str = None         # None = <run_dir>/tmp
    metal_shape: tuple = None           # (C, K) of every training batch: the Trainer calls
                                        # model.metal_prepare(batch_size, C, K, train=True) before compile (step 4,
                                        # DESIGN-metal.md 2.6); None: the block backend is planned (and recorded) at
                                        # the first training forward

    def to_dict(self):
        d = dataclasses.asdict(self)
        d["betas"] = list(self.betas)
        return d

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in dataclasses.fields(cls)}
        bad = sorted(set(d) - names)
        if bad:
            raise FitError(f"FitConfig: unknown fields {bad}")
        d = dict(d)
        if "betas" in d:
            d["betas"] = tuple(d["betas"])
        if d.get("metal_shape") is not None:
            d["metal_shape"] = tuple(d["metal_shape"])
        return cls(**d)


# fields that do not change the training trajectory (a resume may change them)
# (validation runs eager in eval mode under no_grad and draws no random numbers; checkpoints only read: review F7)
_RUN_ONLY = ("log_every", "max_skips", "export", "export_name", "hold_cap", "compile_cache_dir", "compile_tmp_dir", "val_every",
             "ckpt_every", "metal_shape")


def _check_config(c):
    if c.batch_size < 1 or c.epochs < 1:
        raise FitError("batch_size and epochs must be >= 1")
    if c.schedule not in ("constant", "cosine", "onecycle"):
        raise FitError(f"schedule {c.schedule!r}: constant | cosine | onecycle")
    if c.val_on not in ("auto", "model", "ema"):
        raise FitError("val_on: auto | model | ema")
    if c.val_on == "ema" and c.ema_decay is None:
        raise FitError("val_on='ema' needs ema_decay")
    if c.val_mode not in ("min", "max"):
        raise FitError("val_mode: min | max")
    if c.export not in (None, "best", "ema", "last"):
        raise FitError("export: best | ema | last | None")
    if c.export == "ema" and c.ema_decay is None:
        raise FitError("export='ema' needs ema_decay")
    if c.ema_decay is not None and not (0.0 <= c.ema_decay < 1.0):
        raise FitError("ema_decay must be in [0, 1)")
    if c.log_every < 1:
        raise FitError("log_every must be >= 1")
    if c.hold_cap < 1:
        raise FitError("hold_cap must be >= 1")
    if c.schedule == "onecycle" and (not isinstance(c.pct_start, float) or not 0.0 <= c.pct_start <= 1.0):
        raise FitError("pct_start must be a float in [0, 1]")
    if not (isinstance(c.lr, (int, float)) and c.lr > 0):
        raise FitError(f"lr must be > 0, got {c.lr!r}")
    if c.grad_clip is not None and not c.grad_clip > 0:
        raise FitError(f"grad_clip must be None or > 0, got {c.grad_clip!r} (0 would zero every gradient)")
    for name in ("val_every", "ckpt_every", "max_skips", "val_batch_size"):
        v = getattr(c, name)
        lo = 0 if name == "max_skips" else 1
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < lo):
            raise FitError(f"{name} must be None or an int >= {lo}, got {v!r}")
    if not isinstance(c.warmup_steps, int) or c.warmup_steps < 0:
        raise FitError("warmup_steps must be an int >= 0")
    if c.metal_shape is not None:
        ms = c.metal_shape
        if (not isinstance(ms, (tuple, list)) or len(ms) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in ms) or ms[0] < 1 or ms[1] < 0):
            raise FitError(f"metal_shape must be None or (C, K) with ints C >= 1, K >= 0, got {ms!r}")


# ---------------------------------------------------------------------------------------------------------------- schedules

def _cos_anneal(start, end, pct):  # = torch.optim.lr_scheduler.OneCycleLR._annealing_cos
    cos_out = math.cos(math.pi * pct) + 1
    return end + (start - end) / 2.0 * cos_out


class Schedule:
    """lr (and beta1 for onecycle with cycle_momentum) as a pure function of t = the number of training batches before this one
    (skipped batches count: a skipped step does not shift the schedule). Resume needs only t."""

    def __init__(self, cfg, total_steps):
        self.c, self.total = cfg, int(total_steps)
        if cfg.schedule == "onecycle":  # OneCycleLR divides by the phase lengths: a zero-length phase is a ZeroDivisionError there
            end1 = float(cfg.pct_start * self.total) - 1
            if end1 == 0 or (self.total - 1) - end1 == 0:
                raise FitError(f"onecycle: pct_start {cfg.pct_start} x {self.total} total steps gives a phase of length 0 "
                               f"(warmup phase = pct_start x steps - 1 = {end1:g}); pick pct_start so that pct_start x steps is not 1 "
                               "and pct_start < 1, or use more steps")

    def at(self, t):
        c = self.c
        if c.schedule == "onecycle":  # the arithmetic of OneCycleLR.get_lr (two phases, cos), so the floats are the same
            max_lr = c.lr
            initial = max_lr / c.div_factor
            min_lr = initial / c.final_div_factor
            phases = [(float(c.pct_start * self.total) - 1, initial, max_lr, c.max_momentum, c.base_momentum),
                      (self.total - 1, max_lr, min_lr, c.base_momentum, c.max_momentum)]
            start = 0.0
            for i, (end, sl, el, sm, em) in enumerate(phases):
                if t <= end or i == len(phases) - 1:
                    pct = (t - start) / (end - start)
                    return _cos_anneal(sl, el, pct), (_cos_anneal(sm, em, pct) if c.cycle_momentum else None)
                start = end
        w = c.warmup_steps
        if w > 0 and t < w:
            return c.lr * (t + 1) / w, None
        if c.schedule == "constant":
            return c.lr, None
        p = (t - w) / max(1, self.total - w)
        lo = c.lr * c.min_lr_ratio
        return lo + (c.lr - lo) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))), None


# ---------------------------------------------------------------------------------------------------------------- losses

def cand_softmax_ce(scores, target, mask=None):
    """Softmax over candidates. scores [B, K] (e.g. model(x_ctx, x_cand).cand[..., 0]), target [B] (index of the right candidate),
    mask [B, K] bool (True = real candidate; padding rows excluded) or None. Mean over B. A row whose target is masked out or
    that has no real candidate gives inf / nan: the NaN guard skips that step. Computed as -log_softmax(s)[target]: a common
    offset of a row's scores cancels exactly (logsumexp(s) - s[target], used before, lost the loss and the gradient at large
    offsets, e.g. 0 instead of ln 2 for the scores [1e8, 1e8])."""
    s = scores.float()
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return -torch.log_softmax(s, dim=-1).gather(-1, target.long().unsqueeze(-1)).squeeze(-1).mean()


def cross_entropy(logits, target, ignore_index=-100, return_terms=False):
    """Plain softmax cross-entropy over the last dim: logits [..., n], target [...] (class index). Mean over the targets that are
    not ignore_index. return_terms=True: returns (loss, n_terms), n_terms = the number of those targets (0-dim float32 tensor on
    the targets' device, no host sync); a loss_fn returns it as the metric 'n_terms' so that validation weights each batch by it
    (the module docstring): `loss, n = F.cross_entropy(y, t, return_terms=True); return loss, {"n_terms": n}`. Without it, a
    validation set with ignored labels gets a loss that depends on val_batch_size (and nan from a batch whose labels are all
    ignored)."""
    t = target.reshape(-1).long()
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), t, ignore_index=ignore_index)
    return (loss, (t != ignore_index).sum().float()) if return_terms else loss


# ---------------------------------------------------------------------------------------------------------------- data

def _tmap(fn, b):
    if torch.is_tensor(b):
        return fn(b)
    if isinstance(b, dict):
        return {k: fn(v) for k, v in b.items()}
    if isinstance(b, (tuple, list)):
        return type(b)(fn(v) for v in b)
    raise FitError(f"data must be a tensor, a tuple / list of tensors or a dict of tensors, not {type(b).__name__}")


def _leaves(b):
    if torch.is_tensor(b):
        return [b]
    return list(b.values()) if isinstance(b, dict) else list(b)


def _mix_seed(seed, epoch):
    return (int(seed) * 0x9E3779B1 + int(epoch) * 0x85EBCA77 + 0x2545F491) % (1 << 62)


class Batcher:
    """In-RAM batches over CPU tensors (first dim = rows). The order of epoch e is randperm(N) from a generator seeded with
    (seed, e) only, so a resume finds it again from (epoch, position)."""

    def __init__(self, data, batch_size, shuffle=True, seed=0, drop_last=True):
        ls = _leaves(data)
        if not ls:
            raise FitError("empty data")
        for t in ls:
            if not torch.is_tensor(t):
                raise FitError(f"data must be torch tensors (a tensor, a tuple / list or a dict of them), got {type(t).__name__}"
                               " (numpy arrays: torch.from_numpy)")
        n = int(ls[0].shape[0])
        for t in ls:
            if t.device.type != "cpu":
                raise FitError("data tensors must be on the CPU (the trainer copies batches to the device)")
            if int(t.shape[0]) != n:
                raise FitError("all data tensors need the same first dim")
        self.data, self.n, self.bs, self.shuffle, self.seed, self.drop_last = data, n, int(batch_size), shuffle, seed, drop_last
        self.n_batches = n // self.bs if drop_last else -(-n // self.bs)
        if self.n_batches < 1:
            raise FitError(f"{n} rows give no batch of {self.bs} (drop_last)")

    def order(self, epoch):
        if not self.shuffle:
            return torch.arange(self.n)
        g = torch.Generator().manual_seed(_mix_seed(self.seed, epoch))
        return torch.randperm(self.n, generator=g)

    def batch(self, order, i):
        idx = order[i * self.bs:(i + 1) * self.bs]
        return _tmap(lambda t: t.index_select(0, idx), self.data), idx


# ---------------------------------------------------------------------------------------------------------------- AdamW implementation counting

_IMPLS = {"fused": "_fused_adam", "foreach": "_multi_tensor_adam", "forloop": "_single_tensor_adam"}
_COUNT_INTO = [None]
_GLOBAL_CALLS = {k: 0 for k in _IMPLS}


def _install_impl_counters():
    """Wrap the three implementation functions of torch.optim.adam (once per process; AdamW calls adam() of that module, which
    looks them up at call time). Each call is counted globally and into the dict of the trainer whose step is running."""
    import torch.optim.adam as A
    if getattr(A, "_nnx_fit_counted", False):
        return
    for k, n in _IMPLS.items():
        orig = getattr(A, n)

        @functools.wraps(orig)
        def wrap(*a, _k=k, _orig=orig, **kw):
            _GLOBAL_CALLS[_k] += 1
            c = _COUNT_INTO[0]
            if c is not None:
                c[_k] += 1
            return _orig(*a, **kw)
        wrap._nnx_fit_orig = orig
        setattr(A, n, wrap)
    A._nnx_fit_counted = True


def expected_impl(opt):
    """Which implementation AdamW.step will use (the selection of torch.optim.adam.adam)."""
    g = opt.param_groups[0]
    if g.get("fused"):
        return "fused"
    if g.get("foreach") is None:
        from torch.optim.optimizer import _default_to_fused_or_foreach
        ps = [p for gg in opt.param_groups for p in gg["params"]]
        _, fe = _default_to_fused_or_foreach(ps, False, use_fused=False)
        return "foreach" if fe else "forloop"
    return "foreach" if g["foreach"] else "forloop"


def fix_after_load(opt, fused):
    """After opt.load_state_dict: the flags come from the code, not from the checkpoint (S1 resume fix of the Wizard learner):
    fused=True / foreach=None (or fused=None / foreach=None) in defaults and every group; state['step'] float32 on the
    parameter's device (fused) or on the CPU (not fused)."""
    fu = True if fused else None
    opt.defaults["fused"], opt.defaults["foreach"] = fu, None
    for g in opt.param_groups:
        g["fused"], g["foreach"] = fu, None
        for p in g["params"]:
            st = opt.state.get(p)
            if st and torch.is_tensor(st.get("step")):
                st["step"] = st["step"].to(device=p.device if fused else "cpu", dtype=torch.float32)


# ---------------------------------------------------------------------------------------------------------------- compile environment

_ORIG_TMP = os.path.realpath(tempfile.gettempdir())  # the system temp dir when this module was imported (compile_env changes TMPDIR)


def _is_system_tmp(path):
    p = os.path.realpath(path)
    roots = {"/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp", _ORIG_TMP}
    try:
        import subprocess
        r = subprocess.run(["getconf", "DARWIN_USER_TEMP_DIR"], capture_output=True, text=True).stdout.strip()
        if r:
            roots.add(os.path.realpath(r))
    except OSError:
        pass
    return any(p == r or p.startswith(r.rstrip("/") + "/") for r in roots)


_CACHE_SET_BY_FIT = set()  # TORCHINDUCTOR_CACHE_DIR values this module set (a later trainer must not take them for the caller's)


def compile_env(cache_dir, tmp_dir, explicit_cache=False):
    """Before the first compile: inductor cache and TMPDIR inside the run (never the system temp dir), one compile thread,
    no debug output. Returns a record of what was set. Raises FitError on settings that would make compile silent or write
    debug files elsewhere.
    Cache dir: explicit_cache (FitConfig.compile_cache_dir given) -> cache_dir; else a TORCHINDUCTOR_CACHE_DIR the caller set
    (not torch's default, not in a system temp dir, not set by an earlier trainer of this process) is kept; else cache_dir
    (= <run_dir>/inductor-cache). When the directory changes, inductor's path caches are cleared (torch's own
    temporary_cache_dir does the same), so the files go to the new directory (review F2)."""
    if os.environ.get("TORCHDYNAMO_DISABLE", "0") not in ("", "0"):
        raise FitError(f"compile=True but TORCHDYNAMO_DISABLE={os.environ['TORCHDYNAMO_DISABLE']} (torch.compile would silently not compile)")
    dbg = {k: os.environ[k] for k in _DEBUG_ENV if os.environ.get(k)}
    if dbg:
        raise FitError(f"compile=True but compile debug variables are set {dbg} (they write debug output outside the run)")
    if _is_system_tmp(cache_dir) or _is_system_tmp(tmp_dir):
        raise FitError(f"compile cache {cache_dir} / tmp {tmp_dir} must not be in a system temp dir")
    from torch._inductor.runtime.cache_dir_utils import default_cache_dir
    before = {k: os.environ.get(k) for k in ("TORCHINDUCTOR_CACHE_DIR", "TMPDIR", "TORCHINDUCTOR_COMPILE_THREADS")}
    cur = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    # import torch._dynamo (and inductor's cache_dir()) set TORCHINDUCTOR_CACHE_DIR to torch's default (in the system temp
    # dir): that counts as "not set", and so does a value an earlier trainer of this process set.
    if explicit_cache:
        target, source = os.path.abspath(cache_dir), "explicit (FitConfig.compile_cache_dir)"
    elif (cur is None or os.path.abspath(cur) == os.path.abspath(default_cache_dir()) or _is_system_tmp(cur)
          or os.path.abspath(cur) in _CACHE_SET_BY_FIT):
        target, source = os.path.abspath(cache_dir), "run dir"
    else:
        target, source = os.path.abspath(cur), "caller's TORCHINDUCTOR_CACHE_DIR"
    if cur is None or os.path.abspath(cur) != target:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = target
        from torch._inductor.utils import clear_caches
        clear_caches()  # e.g. CacheBase.get_local_cache_path is functools.cache'd with the old directory
    if source != "caller's TORCHINDUCTOR_CACHE_DIR":
        _CACHE_SET_BY_FIT.add(target)
    os.makedirs(target, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)
    os.environ["TMPDIR"] = os.path.abspath(tmp_dir) + os.sep
    tempfile.tempdir = None
    if os.path.realpath(tempfile.gettempdir()) != os.path.realpath(tmp_dir):
        raise FitError(f"TMPDIR did not take effect: {tempfile.gettempdir()}")
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    import torch._inductor.config as IC
    IC.compile_threads = 1  # the config read the environment when it was imported
    import torch._dynamo
    if torch._dynamo.config.suppress_errors or torch._dynamo.config.disable:
        raise FitError("compile=True but torch._dynamo.config.suppress_errors / disable is on (errors would fall back to eager)")
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    return dict(TORCHINDUCTOR_CACHE_DIR=os.environ["TORCHINDUCTOR_CACHE_DIR"], cache_source=source, TMPDIR=os.environ["TMPDIR"],
                TORCHINDUCTOR_COMPILE_THREADS="1", before=before)


_FWD_SERIAL = [0]


def _fresh_fwd(loss_fn, model):
    """fwd(batch) = loss_fn(model, batch) with its own code object (dynamo keeps its compiled graphs per code object, so every
    trainer gets its own cache and its own graph count)."""
    def fwd(batch):
        return loss_fn(model, batch)
    _FWD_SERIAL[0] += 1
    name = f"nnx_fit_fwd_{os.getpid()}_{_FWD_SERIAL[0]}"
    code = fwd.__code__.replace(co_name=name, co_qualname=name)
    return types.FunctionType(code, fwd.__globals__, name, None, fwd.__closure__)


# ---------------------------------------------------------------------------------------------------------------- helpers

def _resolve_device(device):
    if device in (None, "auto"):
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    d = torch.device(device)
    if d.type == "mps":
        if not torch.backends.mps.is_available():
            raise FitError("device mps is not available (no silent fallback to the CPU)")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("", "0"):
            raise FitError("PYTORCH_ENABLE_MPS_FALLBACK is set: ops could silently run on the CPU (with host syncs)")
    return d


def _fused_supported(dev):
    from torch.utils._foreach_utils import _get_fused_kernels_supported_devices
    return dev.type in _get_fused_kernels_supported_devices()


def _cpu_sd(sd):
    return collections.OrderedDict((k, v.detach().to("cpu").clone()) for k, v in sd.items())


def _arch_of(model):
    """What the state_dict's names and shapes do not say (the checkpoint's 'arch', compared on resume): the model's class, the
    class of every submodule ({module path: class name}: a plain nn.ReLU -> nn.Tanh, or a submodule without parameters added or
    removed, keeps the tensors), the nnx-tfm architecture of every nnx-tfm module in it, the model itself or a submodule of a
    wrapper ({module path: canonical config without name / meta / app}; None when there is none) and the p of every nn.Dropout.
    The activation, the FFN gate, the heads x headDim split, the norm eps and the token wiring live only in the config. Taken from
    the caller's model (fit compiles the loss function, not the model; the EMA copy is a deepcopy of it): the same model gives the
    same record at every save and resume. Not recorded: what forward() does with its modules, and the constructor arguments of a
    plain module that are not tensors (nn.LeakyReLU's slope, nn.MultiheadAttention's num_heads: same class, same tensors)."""
    from . import io as IO
    nets = {}
    for path, mod in model.named_modules():
        cfg = getattr(mod, "config", None)
        if isinstance(cfg, dict) and cfg.get("kind") in ("tfm", "mlp"):
            nets[path] = _jsonable({k: v for k, v in IO.validate_arch(cfg)[0].items() if k not in ("name", "meta", "app")})
    return {"class": type(model).__qualname__, "modules": {path: type(mod).__qualname__ for path, mod in model.named_modules()},
            "config": nets or None, "dropout": [float(mod.p) for mod in model.modules() if isinstance(mod, torch.nn.Dropout)]}


def _arch_diff(a, b):
    """{field: (checkpoint's, this model's)} for the class, the submodules' classes (per module path; None where the path is
    missing) and the nnx-tfm configs (per module path and top-level field)."""
    d = {"class": (a.get("class"), b.get("class"))} if a.get("class") != b.get("class") else {}
    am, bm = a.get("modules") or {}, b.get("modules") or {}
    d.update({f"modules[{p!r}]": (am.get(p), bm.get(p)) for p in sorted(set(am) | set(bm)) if p and am.get(p) != bm.get(p)})
    ac, bc = a.get("config") or {}, b.get("config") or {}
    for p in sorted(set(ac) | set(bc)):
        x, y = ac.get(p), bc.get(p)
        if x is None or y is None:
            d[f"config[{p!r}]"] = (x, y)
        else:
            d.update({f"config[{p!r}].{k}": (x.get(k), y.get(k)) for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)})
    return d


def _opt_sd_cpu(sd):
    st = {k: {kk: (vv.detach().to("cpu").clone() if torch.is_tensor(vv) else vv) for kk, vv in v.items()} for k, v in sd["state"].items()}
    return {"state": st, "param_groups": copy.deepcopy(sd["param_groups"])}


def _rng_state(dev):
    r = {"cpu": torch.get_rng_state()}
    if dev.type == "mps":
        r["mps"] = torch.mps.get_rng_state()
    elif dev.type == "cuda":
        r["cuda"] = torch.cuda.get_rng_state(dev)
    return r


def _set_rng_state(dev, r):
    torch.set_rng_state(r["cpu"])
    if dev.type == "mps" and "mps" in r:
        torch.mps.set_rng_state(r["mps"])
    elif dev.type == "cuda" and "cuda" in r:
        torch.cuda.set_rng_state(r["cuda"], dev)


def _new_event(dev):
    if dev.type == "mps":
        return torch.mps.Event()
    if dev.type == "cuda":
        return torch.cuda.Event()
    return None


def _jsonable(x):
    if isinstance(x, float) and not math.isfinite(x):
        return repr(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _atomic_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(_jsonable(obj), f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def settings_record(fused, compile, device, dtype, backend=None):
    """The settings two compared runs must share (SETTINGS_COMPARED). backend: (block_backend_used, tuning_sha256), or None
    while not known (step 4: until the first training forward when FitConfig.metal_shape is None)."""
    import nnx_tfm
    dt = torch.device(device).type
    used, sha = backend if backend is not None else (None, None)
    return {"fused": bool(fused), "compile": bool(compile), "device": dt, "dtype": str(dtype).replace("torch.", ""),
            "cpu_threads": torch.get_num_threads() if dt == "cpu" else None,
            "torch": str(torch.__version__), "python": platform.python_version(), "nnx_tfm": nnx_tfm.__version__, "fit": FIT_VERSION,
            "block_backend_used": used, "tuning_sha256": sha}


def _backend_of(model):
    """(block_backend_used, tuning_sha256) of a model now (step 4): "n/a" without block_backend_info or when its latest
    planning ran no block; else its latest planning decision ("metal" with the Tuning's sha256, or "torch")."""
    f = getattr(model, "block_backend_info", None)
    if f is None:
        return "n/a", None
    info = f()
    used = info.get("used")
    if used == "metal":
        return "metal", info.get("tuning_sha256")
    return ("torch", None) if used == "torch" else ("n/a", None)


# tuner cache paths this module set (a later trainer must not take them for the caller's)
_TUNE_CACHE_SET_BY_FIT = set()


def tune_cache_env(path):
    """Step 4 (DESIGN-metal.md 2.6, 10.4 (4)): the tuner's cache for metal_tuning "cached" / "tune" is <run_dir>/
    metal-tune.json unless the caller configured one (nnx_tfm.metal.tune.configure; not one an earlier trainer set); the
    library itself writes no cache. The tuner module is imported by its dotted name: the package attribute nnx_tfm.metal.tune
    is a FUNCTION (metal/__init__.py), so `from .metal import tune` would not give the module. Returns a record
    {tune_cache, source}."""
    TU = importlib.import_module(".metal.tune", __package__)
    prev = TU.configure(cache=path)           # sets cache, budget_s, tail_check_gb; returns the previous three
    if prev["cache"] is not None and prev["cache"] not in _TUNE_CACHE_SET_BY_FIT:
        TU.configure(**prev)                  # the caller's own configuration stays as it was
        return {"tune_cache": prev["cache"], "source": "caller's tune.configure"}
    TU.configure(cache=path, budget_s=prev["budget_s"], tail_check_gb=prev["tail_check_gb"])
    _TUNE_CACHE_SET_BY_FIT.add(path)
    return {"tune_cache": path, "source": "run dir"}


def load_settings(src):
    """settings of a results.json / checkpoint (.pt, weights_only) / dict that has 'settings'."""
    if isinstance(src, dict):
        return src["settings"] if "settings" in src else src
    if str(src).endswith(".pt"):
        return torch.load(src, map_location="cpu", weights_only=True)["settings"]
    with open(src) as f:
        return json.load(f)["settings"]


def settings_diff(a, b):
    a, b = load_settings(a), load_settings(b)
    return {k: (a.get(k), b.get(k)) for k in SETTINGS_COMPARED if a.get(k) != b.get(k)}


def check_same_settings(a, b):
    """A/B arms must share the speed settings (fused, compile), the device, dtype, the CPU thread count (CPU runs) and the
    versions: raises SettingsMismatch otherwise."""
    d = settings_diff(a, b)
    if d:
        raise SettingsMismatch("runs differ in settings " + ", ".join(f"{k}: {x!r} vs {y!r}" for k, (x, y) in d.items())
                               + " (compiled / fused and plain runs differ by rounding: compare only runs with the same settings)")
    return True


# ---------------------------------------------------------------------------------------------------------------- trainer

class Trainer:
    """model: nn.Module (float32; moved to the device). loss_fn(model, batch) -> loss or (loss, {name: 0-dim tensor}).
    train_data / val_data: CPU tensor, tuple / list or dict of CPU tensors (same first dim). run_dir: where log.txt, results.json,
    ckpt-last.pt, best.pt, export/ and (compile) inductor-cache/, tmp/ go. resume=True continues from run_dir/ckpt-last.pt when
    it exists. config: FitConfig or dict."""

    def __init__(self, model, loss_fn, train_data, val_data=None, *, run_dir, config=None, device="auto", resume=False, echo=True):
        self.cfg = config if isinstance(config, FitConfig) else FitConfig.from_dict(config or {})
        c = self.cfg
        _check_config(c)
        self.dev = _resolve_device(device)
        self.run_dir = os.path.abspath(run_dir)
        self.echo = echo
        last = os.path.join(self.run_dir, "ckpt-last.pt")
        if not resume and (os.path.exists(last) or os.path.exists(os.path.join(self.run_dir, "results.json"))):
            raise FitError(f"{self.run_dir} already has a run (ckpt-last.pt / results.json): pass resume=True or use a new run_dir")
        os.makedirs(self.run_dir, exist_ok=True)
        self.model = model.to(self.dev)
        # step 4 (DESIGN-metal.md 2.6): the tuner's cache under run_dir, metal_prepare before compile, the backend record
        self.metal_rec = None
        mt = getattr(self.model, "metal_tuning", None)
        if isinstance(mt, str) and mt in ("cached", "tune"):
            self.metal_rec = tune_cache_env(os.path.join(self.run_dir, METAL_TUNE_FILE))
        self._backend, self._backend_checked, self._backend_expect = None, False, None
        if not hasattr(self.model, "block_backend_info"):
            self._backend, self._backend_checked = ("n/a", None), True
        elif c.metal_shape is not None and hasattr(self.model, "metal_prepare"):
            key = self.model.metal_prepare(c.batch_size, int(c.metal_shape[0]), int(c.metal_shape[1]), train=True)
            self.metal_rec = dict(self.metal_rec or {}, prepared={"B": c.batch_size, "C": int(c.metal_shape[0]),
                                                                  "K": int(c.metal_shape[1]), "key": key})
            self._backend = _backend_of(self.model)
        self.loss_fn = loss_fn
        allp, seen = [], set()
        for p in self.model.parameters():  # unique parameters (shared ones once), in module order
            if id(p) not in seen:
                seen.add(id(p))
                allp.append(p)
        self._train_idx = [i for i, p in enumerate(allp) if p.requires_grad]
        ps = [allp[i] for i in self._train_idx]
        if not ps:
            raise FitError("the model has no trainable parameters")
        self.params = ps
        self.dtype = ps[0].dtype
        self.batcher = Batcher(train_data, c.batch_size, shuffle=True, seed=c.seed, drop_last=True)
        self.val_batcher = (Batcher(val_data, c.val_batch_size or c.batch_size, shuffle=False, drop_last=False)
                            if val_data is not None else None)
        self.spe = self.batcher.n_batches
        self.total = c.epochs * self.spe
        self.sched = Schedule(c, self.total)
        # S1: fused AdamW
        if c.fused and not _fused_supported(self.dev):
            raise FitError(f"fused AdamW is not supported on {self.dev.type}: pass fused=False")
        from .model import param_groups
        groups = [g for g in param_groups(self.model, c.weight_decay) if g["params"]]
        lr0, _ = self.sched.at(0)
        self.opt = torch.optim.AdamW(groups, lr=lr0, betas=tuple(c.betas), eps=c.eps, fused=True if c.fused else None)
        self.fused = bool(c.fused)
        _install_impl_counters()
        self.impl_expected = expected_impl(self.opt)
        if self.fused and self.impl_expected != "fused":
            raise FitError(f"AdamW would use {self.impl_expected}, not fused")
        self.impl_calls = {k: 0 for k in _IMPLS}       # since the last log point
        self.impl_calls_total = {k: 0 for k in _IMPLS}
        # EMA
        self.ema = None
        if c.ema_decay is not None:
            self.ema = copy.deepcopy(self.model).eval()
            for p in self.ema.parameters():
                p.requires_grad_(False)
            ep, seen = [], set()
            for p in self.ema.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    ep.append(p)
            if len(ep) != len(allp) or any(a.shape != b.shape for a, b in zip(ep, allp)):
                raise FitError("EMA copy has a different parameter list")
            self.ema_params = [ep[i] for i in self._train_idx]  # frozen parameters are not averaged (they do not change)
        self.val_which = ("ema" if self.ema is not None else "model") if c.val_on == "auto" else c.val_on
        # S4: compile
        self.settings = settings_record(c.fused, c.compile, self.dev, self.dtype, self._backend)
        self.compile_rec = None
        self._fwd = functools.partial(self.loss_fn, self.model)
        if c.compile:
            env = compile_env(c.compile_cache_dir or os.path.join(self.run_dir, "inductor-cache"),
                              c.compile_tmp_dir or os.path.join(self.run_dir, "tmp"), explicit_cache=c.compile_cache_dir is not None)
            import torch._dynamo.eval_frame as EF
            from torch._dynamo.utils import counters
            self._EF, self._counters = EF, counters
            fresh = _fresh_fwd(self.loss_fn, self.model)
            self._fwd_code = fresh.__code__
            self._fwd = torch.compile(fresh, fullgraph=True, dynamic=False)
            self._gb0 = int(sum(counters["graph_break"].values()))
            self._ug0 = int(counters["stats"].get("unique_graphs", 0))
            self.compile_rec = dict(target="training forward + loss: loss_fn(model, batch)", fullgraph=True, dynamic=False,
                                    recompile_limit_per_call=1, fail_on_recompile_limit_hit=True, env=env, first_call_s={}, shapes=[],
                                    eval="eager")
        # state
        self.t = 0
        self.epoch = 0
        self.pos = 0
        self.skipped_total = 0
        self.updates_total = 0
        self.hold_waits = 0
        self.history, self.val_history = [], []
        self.best = {"metric": None, "step": None, "which": self.val_which}
        self._held = collections.deque()
        self._metric_names = None
        self._acc = None
        self._interval_steps = 0
        self._opt_steps = 0             # optimizer.step calls since the last log point
        self._zero = torch.zeros((), device=self.dev)
        self._t_log = None
        self._order = None
        self._order_epoch = None
        self.order_log = []            # (epoch, pos, first 4 indices) of every batch when record_order is set (tests)
        self.record_order = False
        self._log_f = open(os.path.join(self.run_dir, "log.txt"), "a")
        self.resumed_from = None
        if resume and os.path.exists(last):
            self._load(last)
        else:
            self._log(f"[fit {FIT_VERSION}] start {time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()}; settings {json.dumps(self.settings)}; "
                      f"config {json.dumps(_jsonable(c.to_dict()))}; {self.spe} steps/epoch, {self.total} steps; AdamW {self.impl_expected}; "
                      f"params {sum(p.numel() for p in self.params)}")
            if self.compile_rec:
                self._log(f"  compile on: {json.dumps(self.compile_rec['env'])}")
            if self.metal_rec is not None:
                self._log(f"  metal: {json.dumps(self.metal_rec)}")

    # ---------------------------------------------------------------- logging
    def _log(self, s):
        self._log_f.write(s + "\n")
        self._log_f.flush()
        if self.echo:
            print(s, flush=True)

    # ---------------------------------------------------------------- the step (S3: no host sync in here)
    def _hold(self, hb):
        ev = _new_event(self.dev)
        if ev is None:
            self._held.append((None, hb))
            return
        ev.record()
        self._held.append((ev, hb))
        while self._held and self._held[0][0].query():
            self._held.popleft()
        while len(self._held) > self.cfg.hold_cap:  # back pressure: the GPU is far behind; wait for the oldest copy
            self._held.popleft()[0].synchronize()
            self.hold_waits += 1

    def _to_device(self, hb):
        if self.dev.type == "cpu":
            return hb
        db = _tmap(lambda t: t.to(self.dev, non_blocking=True), hb)
        self._hold(hb)  # MPS copies read the host memory when the GPU gets there: keep it alive until the event says done
        return db

    def _split(self, out):
        if torch.is_tensor(out):
            loss, mets = out, {}
        elif isinstance(out, (tuple, list)) and len(out) == 2 and torch.is_tensor(out[0]) and isinstance(out[1], dict):
            loss, mets = out
        else:
            raise FitError("loss_fn must return a 0-dim tensor or (loss, {name: 0-dim tensor})")
        if self._metric_names is None:
            if loss.dim() != 0 or any((not torch.is_tensor(v)) or v.dim() != 0 for v in mets.values()):
                raise FitError("loss and metrics must be 0-dim tensors")
            if "loss" in mets or "grad_norm" in mets:
                raise FitError("metric names 'loss' / 'grad_norm' are reserved")
            self._metric_names = list(mets)
            self._acc = torch.zeros(len(self._metric_names) + 4, device=self.dev, dtype=torch.float32)
        elif list(mets) != self._metric_names:
            raise FitError(f"loss_fn returned metrics {list(mets)}, first step had {self._metric_names}")
        return loss, [mets[k] for k in self._metric_names]

    def _call_fwd(self, db):
        if self.compile_rec is None:
            return self._fwd(db)
        import torch._dynamo
        shape = [list(t.shape) for t in _leaves(db)]
        first = shape not in self.compile_rec["shapes"]
        t0 = time.perf_counter()
        with torch._dynamo.config.patch(recompile_limit=1, fail_on_recompile_limit_hit=True):
            out = self._fwd(db)
        if first:  # host time of the first call = compile time (no sync needed: compiling happens on the host)
            self.compile_rec["shapes"].append(shape)
            self.compile_rec["first_call_s"][str(len(self.compile_rec["shapes"]) - 1)] = round(time.perf_counter() - t0, 3)
            st = self.compile_stats()
            if st["graphs"] != 1 or st["graph_breaks"]:
                raise FitError(f"compile: expected 1 graph and no graph breaks, got {st}")
        return out

    def _check_backend(self):
        """Step 4 (DESIGN-fit.md): read once, after the first training forward and before its backward / update. Not known
        before (metal_shape None): recorded now; a resumed run's record must equal it (else SettingsMismatch). Known
        (metal_shape given): must equal what was prepared (else FitError). Host-side only (no device sync)."""
        now = _backend_of(self.model)
        if self._backend is None:
            if self._backend_expect is not None and now != self._backend_expect:
                _PHASE[0] = "idle"      # the failed step leaves no "step" phase behind (T9's sync counter reads it)
                raise SettingsMismatch(f"resume across block backends: the checkpoint ran {self._backend_expect}, "
                                       f"this run runs {now}: refused (the trajectory would change)")
            self._backend = now
            self.settings["block_backend_used"], self.settings["tuning_sha256"] = now
            self._log(f"  block backend: {now[0]} (tuning sha256 {now[1]})")
        elif now != self._backend:
            _PHASE[0] = "idle"
            raise FitError(f"metal_shape {self.cfg.metal_shape}: metal_prepare gave {self._backend}, the first training "
                           f"forward ran {now} (the training batches have another (C, K)?)")
        self._backend_checked = True    # only once both checks passed: a fit() called again after a refusal refuses again

    def compile_stats(self):
        if self.compile_rec is None:
            return None
        graphs = len(self._EF._debug_get_cache_entry_list(self._fwd_code))
        return dict(graphs=graphs, recompiles=max(0, graphs - 1),
                    graph_breaks=int(sum(self._counters["graph_break"].values())) - self._gb0,
                    unique_graphs=int(self._counters["stats"].get("unique_graphs", 0)) - self._ug0,
                    shapes=self.compile_rec["shapes"], first_call_s=self.compile_rec["first_call_s"])

    def _ema_update(self, ok):
        d = self.cfg.ema_decay
        with torch.no_grad():
            if ok is None:
                torch._foreach_mul_(self.ema_params, d)
                torch._foreach_add_(self.ema_params, self.params, alpha=1 - d)
            else:  # same arithmetic as e.mul_(d).add_(p, alpha=1 - d) (bit for bit), then kept only where ok
                T = torch._foreach_mul(self.ema_params, d)
                torch._foreach_add_(T, self.params, alpha=1 - d)
                torch._foreach_copy_(self.ema_params, [torch.where(ok, n, e) for n, e in zip(T, self.ema_params)])

    def _train_step(self):
        """One batch. No host sync (S3): every value stays on the device until the next log point."""
        _PHASE[0] = "step"
        c = self.cfg
        if self._order_epoch != self.epoch:
            self._order, self._order_epoch = self.batcher.order(self.epoch), self.epoch
        hb, idx = self.batcher.batch(self._order, self.pos)
        if self.record_order:
            self.order_log.append((self.epoch, self.pos, idx[:4].tolist()))  # CPU index tensor: no device sync
        db = self._to_device(hb)
        out = self._call_fwd(db)
        if not self._backend_checked:   # step 4: the first training forward of this process decides the backend record
            self._check_backend()
        loss, mets = self._split(out)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in self.params if p.grad is not None]
        gn = None
        if (c.check_grads or c.grad_clip is not None) and grads:
            gn = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        ok = torch.isfinite(loss.detach())
        if gn is not None:  # computed for check_grads or for grad_clip: a NaN / Inf norm would turn every clipped gradient into NaN
            ok = ok & torch.isfinite(gn)
        if c.grad_clip is not None and gn is not None:
            coef = torch.clamp(c.grad_clip / (gn + 1e-6), max=1.0)
            torch._foreach_mul_(grads, coef)
        lr, b1 = self.sched.at(self.t)
        for g in self.opt.param_groups:
            g["lr"] = lr
            if b1 is not None:
                g["betas"] = (b1, g["betas"][1])
        if self.fused:
            self.opt.found_inf = (~ok).to(torch.float32)  # fused AdamW: 1 -> no update, step count undone
            _COUNT_INTO[0] = self.impl_calls
            try:
                self.opt.step()
            finally:
                _COUNT_INTO[0] = None
            self._opt_steps += 1
            if self.ema is not None:
                self._ema_update(ok)
        else:  # not fused: found_inf is not supported by the other implementations -> one host read per step (documented)
            _PHASE[0] = "guard-sync"
            good = bool(ok)
            _PHASE[0] = "step"
            if good:
                _COUNT_INTO[0] = self.impl_calls
                _PHASE[0] = "opt-unfused"  # the for-loop implementation reads its CPU step counters (CPU-only reads, no device sync)
                try:
                    self.opt.step()
                finally:
                    _COUNT_INTO[0] = None
                    _PHASE[0] = "step"
                if self.ema is not None:
                    self._ema_update(None)
                self._opt_steps += 1
            else:
                self.opt.zero_grad(set_to_none=True)
        k = len(self._metric_names)
        okf = ok.to(torch.float32)
        vals = torch.stack([loss.detach().float()] + [m.detach().float() for m in mets]
                           + [gn.detach().float() if gn is not None else self._zero])
        self._acc[:k + 2].add_(torch.where(ok, vals, self._zero))
        self._acc[k + 2].add_(okf)
        self._acc[k + 3].add_(1.0 - okf)
        self.t += 1
        self.pos += 1
        self._interval_steps += 1
        self._last_lr, self._last_b1 = lr, b1
        _PHASE[0] = "idle"

    # ---------------------------------------------------------------- log points
    def _log_point(self, why="log"):
        """Read the accumulated values once (one host sync), check the AdamW implementation, the compile graphs and max_skips."""
        if self._interval_steps == 0:
            return None
        _PHASE[0] = "log"
        vals = self._acc.tolist()  # the one sync of this log point
        now = time.perf_counter()  # after the sync: the interval includes the GPU work still queued at the log point (review F4)
        self._held.clear()  # everything queued before the sync is done, the copies too
        self._acc.zero_()
        k = len(self._metric_names)
        n_ok, n_skip = int(round(vals[k + 2])), int(round(vals[k + 3]))
        steps = self._interval_steps
        rec = {"step": self.t, "epoch": self.epoch + (self.pos / self.spe), "steps": steps, "skipped": n_skip,
               "loss": vals[0] / n_ok if n_ok else None,
               **{m: (vals[1 + i] / n_ok if n_ok else None) for i, m in enumerate(self._metric_names)},
               "grad_norm": (vals[k + 1] / n_ok if n_ok and (self.cfg.check_grads or self.cfg.grad_clip is not None) else None),
               "lr": self._last_lr, "beta1": self._last_b1 if self._last_b1 is not None else self.opt.param_groups[0]["betas"][0],
               "ms_per_step": (now - self._t_log) * 1000 / steps if self._t_log is not None else None, "why": why}
        self.skipped_total += n_skip
        self.updates_total += n_ok
        if n_ok + n_skip != steps:
            raise FitError(f"step counters do not add up: {n_ok} + {n_skip} != {steps}")
        c = dict(self.impl_calls)
        want = self._opt_steps * len(self.opt.param_groups)  # AdamW.step calls the implementation once per param group
        if c[self.impl_expected] != want or sum(c.values()) != want:
            raise FitError(f"AdamW implementation calls {c} in {self._opt_steps} optimizer steps x {len(self.opt.param_groups)} groups: "
                           f"expected only {self.impl_expected} ({want}) -- silent fallback?")
        self._opt_steps = 0
        for kk in c:
            self.impl_calls_total[kk] += c[kk]
            self.impl_calls[kk] = 0
        rec["adam_calls"] = c
        thr = self.settings.get("cpu_threads")
        if thr is not None and torch.get_num_threads() != thr:
            raise FitError(f"torch.get_num_threads() changed from {thr} to {torch.get_num_threads()} during the run "
                           "(the CPU trajectory depends on it)")
        if self.compile_rec is not None:
            st = self.compile_stats()
            rec["graphs"] = st["graphs"]
            if st["graphs"] != len(st["shapes"]) or st["graph_breaks"]:
                raise FitError(f"compile: {st['graphs']} graphs for {len(st['shapes'])} batch shapes, {st['graph_breaks']} graph breaks")
        self.history.append(rec)
        self._interval_steps = 0
        self._t_log = now  # ms/step = wall time from one log sync to the next (validation and checkpoints reset it: not counted)
        ms = f"{rec['ms_per_step']:.2f} ms/step" if rec["ms_per_step"] is not None else "first interval"
        mtxt = " ".join(f"{m} {rec[m]:.5g}" for m in self._metric_names if rec[m] is not None)
        self._log(f"step {self.t}/{self.total} ep {rec['epoch']:.3f} | loss {rec['loss'] if rec['loss'] is None else format(rec['loss'], '.6g')} "
                  f"{mtxt} | skipped {n_skip} (total {self.skipped_total}) | lr {rec['lr']:.4g} b1 {rec['beta1']:.4g} | "
                  f"grad_norm {'-' if rec['grad_norm'] is None else format(rec['grad_norm'], '.4g')} | {ms}")
        _PHASE[0] = "idle"
        if self.cfg.max_skips is not None and self.skipped_total > self.cfg.max_skips:
            self._write_results("failed")
            raise FitError(f"{self.skipped_total} skipped steps > max_skips {self.cfg.max_skips}")
        return rec

    # ---------------------------------------------------------------- validation (eager, eval mode)
    @torch.no_grad()
    def validate(self):
        if self.val_batcher is None:
            return None
        _PHASE[0] = "val"
        m = self.ema if self.val_which == "ema" else self.model
        was = m.training
        m.eval()
        order = self.val_batcher.order(0)
        acc, rows, names = None, 0, None
        for i in range(self.val_batcher.n_batches):
            hb, _ = self.val_batcher.batch(order, i)
            db = self._to_device(hb)
            out = self.loss_fn(m, db)
            loss, mets = (out, {}) if torch.is_tensor(out) else out
            if names is None:
                names = list(mets)
                acc = torch.zeros(len(names) + 1, device=self.dev, dtype=torch.float32)
                wn = [k for k in names if k != "n_terms"] if "n_terms" in names else None  # weighted by n_terms (module docstring)
            n = int(_leaves(hb)[0].shape[0])
            if wn is None:
                acc.add_(torch.stack([loss.float()] + [mets[k].float() for k in names]) * n)
            else:  # weight = the loss's own denominator; a batch without terms (its mean is nan) adds nothing
                w = mets["n_terms"].float()
                x = torch.stack([loss.float()] + [mets[k].float() for k in wn])
                acc.add_(torch.cat([torch.where(w > 0, x * w, torch.zeros_like(x)), w.reshape(1)]))
            rows += n
        vals = acc.tolist()  # one sync
        self._held.clear()
        if was:
            m.train()
        res = {"step": self.t, "epoch": self.epoch + self.pos / self.spe, "which": self.val_which, "rows": rows}
        if wn is None:
            res.update({"loss": vals[0] / rows, **{k: vals[1 + i] / rows for i, k in enumerate(names)}})
        else:
            W = vals[-1]
            res.update({"loss": vals[0] / W if W > 0 else math.nan,
                        **{k: (vals[1 + i] / W if W > 0 else math.nan) for i, k in enumerate(wn)}, "n_terms": W})
        self.val_history.append(res)
        v = res.get(self.cfg.val_metric)
        if v is None:
            raise FitError(f"val_metric {self.cfg.val_metric!r} is not among {['loss'] + names}")
        b = self.best["metric"]
        better = math.isfinite(v) and (b is None or (v < b if self.cfg.val_mode == "min" else v > b))
        if better:
            self.best = {"metric": v, "step": self.t, "which": self.val_which}
            self._save_best(m)
        self._log(f"  val @ {self.t} ({self.val_which}, {rows} rows): " + " ".join(f"{k} {res[k]:.6g}" for k in ["loss"] + names)
                  + (" *best*" if better else ""))
        self._t_log = time.perf_counter()  # validation time is not counted into the next interval's ms/step
        _PHASE[0] = "idle"
        return res

    # ---------------------------------------------------------------- checkpoints
    def _save_best(self, m):
        p = os.path.join(self.run_dir, "best.pt")
        torch.save({"format": CKPT_FORMAT + "-best", "model": _cpu_sd(m.state_dict()), "step": self.t, "metric": self.best["metric"],
                    "which": self.val_which, "settings": self.settings}, p + ".tmp")
        os.replace(p + ".tmp", p)

    def state(self):
        """The full training state (CPU tensors and plain values; torch.load(..., weights_only=True) reads it)."""
        return {"format": CKPT_FORMAT, "version": 1, "settings": self.settings, "config": _jsonable(self.cfg.to_dict()),
                "arch": _arch_of(self.model),  # compared on resume (_load): the architecture the tensors do not show
                "model": _cpu_sd(self.model.state_dict()), "ema": _cpu_sd(self.ema.state_dict()) if self.ema is not None else None,
                "opt": _opt_sd_cpu(self.opt.state_dict()), "t": self.t, "epoch": self.epoch, "pos": self.pos,
                "rng": _rng_state(self.dev), "counters": {"skipped": self.skipped_total, "updates": self.updates_total,
                                                          "hold_waits": self.hold_waits, "adam_calls": dict(self.impl_calls_total)},
                "best": dict(self.best), "history": _jsonable(self.history), "val_history": _jsonable(self.val_history),
                "metric_names": self._metric_names}

    def save(self, why="ckpt"):
        self._log_point("before-" + why)
        _PHASE[0] = "ckpt"
        p = os.path.join(self.run_dir, "ckpt-last.pt")
        torch.save(self.state(), p + ".tmp")
        os.replace(p + ".tmp", p)
        self._t_log = time.perf_counter()
        _PHASE[0] = "idle"

    def _load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("format") != CKPT_FORMAT or ck.get("version") != 1:
            raise FitError(f"{path}: not an {CKPT_FORMAT} v1 checkpoint")
        d = settings_diff(ck["settings"], self.settings)
        got = tuple(ck["settings"].get(k) for k in BACKEND_KEYS)
        # step 4: not known before the first forward (metal_shape None): checked there. A checkpoint saved before any forward
        # (fit(stop_at=0)) records (None, None): nothing to compare; the prepared values or the first forward decide.
        if self._backend is None or got[0] is None:
            for k in BACKEND_KEYS:
                d.pop(k, None)
            if self._backend is None and got[0] is not None:
                self._backend_expect = got
                self.settings["block_backend_used"], self.settings["tuning_sha256"] = got
        if d:
            raise SettingsMismatch(f"resume with different settings {d}: refused (the trajectory would change)")
        a = {k: v for k, v in ck["config"].items() if k not in _RUN_ONLY}
        b = {k: v for k, v in _jsonable(self.cfg.to_dict()).items() if k not in _RUN_ONLY}
        if a != b:
            raise FitError(f"resume with a different config: {sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))}")
        notes = []
        if "arch" not in ck:  # written by a fit without the 'arch' record: checked by tensor names and shapes only, as then
            notes.append("  architecture not checked: the checkpoint has no 'arch' record (written by an older fit); only the "
                         "tensor names and shapes are compared")
        else:
            a, b = ck["arch"], _arch_of(self.model)
            d = _arch_diff(a, b)
            if d:
                if a.get("dropout") != b.get("dropout"):
                    d["dropout"] = (a.get("dropout"), b.get("dropout"))
                raise FitError(f"resume into another model (checkpoint vs this model) {d}: refused (same tensors, other function)")
            if a.get("dropout") != b.get("dropout"):  # allowed (a run may change its dropout): the trajectory changes from here
                notes.append(f"  dropout changed on resume: checkpoint {a.get('dropout')}, this model {b.get('dropout')} (allowed)")
        self.model.load_state_dict(ck["model"])
        if self.ema is not None:
            self.ema.load_state_dict(ck["ema"])
        self.opt.load_state_dict(ck["opt"])
        fix_after_load(self.opt, self.fused)
        if expected_impl(self.opt) != self.impl_expected:
            raise FitError("AdamW implementation changed after load_state_dict")
        self.t, self.epoch, self.pos = int(ck["t"]), int(ck["epoch"]), int(ck["pos"])
        _set_rng_state(self.dev, ck["rng"])
        co = ck["counters"]
        self.skipped_total, self.updates_total, self.hold_waits = int(co["skipped"]), int(co["updates"]), int(co["hold_waits"])
        self.impl_calls_total = {k: int(co["adam_calls"].get(k, 0)) for k in _IMPLS}
        self.best = dict(ck["best"])
        self.history, self.val_history = list(ck["history"]), list(ck["val_history"])
        if ck.get("metric_names") is not None:
            self._metric_names = list(ck["metric_names"])
            self._acc = torch.zeros(len(self._metric_names) + 4, device=self.dev, dtype=torch.float32)
        bp = os.path.join(self.run_dir, "best.pt")
        if os.path.exists(bp):  # e.g. written after this checkpoint (a crash between the two) or by another attempt in run_dir
            bk = torch.load(bp, map_location="cpu", weights_only=True)
            got = {k: bk.get(k) for k in ("step", "metric", "which")}
            if (got["step"], got["metric"], got["which"]) != (self.best["step"], self.best["metric"], self.best["which"]):
                notes.append(f"  best.pt holds {got}, the checkpoint's best record is {self.best}: not this checkpoint's best; a new "
                             "best of this run replaces it, else export='best' never exports it (no best: the last weights; else "
                             "FitError, export='last' exports this run's weights)")
        self.resumed_from = {"path": path, "t": self.t}
        self._log(f"[fit {FIT_VERSION}] resume {time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()} from {path} at step {self.t} "
                  f"(epoch {self.epoch}, pos {self.pos}); settings {json.dumps(self.settings)}")
        for s in notes:
            self._log(s)

    # ---------------------------------------------------------------- export / results
    def export(self):
        which = self.cfg.export
        if which is None:
            return None
        if not hasattr(self.model, "tensor_dict") or not hasattr(self.model, "config"):
            return {"skipped": "the model has no tensor_dict / config (not an nnx_tfm model)"}
        from .model import export as nt_export
        m = copy.deepcopy(self.model).to("cpu").eval()
        src = which
        if which == "best":
            if self.best["step"] is None:  # no best in this run: a best.pt in run_dir is another attempt's, never exported
                src = "last (no validation: no best)"
            else:  # best.pt only when it is this run's best record (it can be newer than the checkpoint a run resumed from)
                bp = os.path.join(self.run_dir, "best.pt")
                bk = torch.load(bp, map_location="cpu", weights_only=True) if os.path.exists(bp) else None
                got = None if bk is None else (bk.get("step"), bk.get("metric"), bk.get("which"))
                if got != (self.best["step"], self.best["metric"], self.best["which"]):
                    raise FitError(f"export='best': the best record is {self.best} but {bp} holds "
                                   f"{'nothing' if got is None else dict(zip(('step', 'metric', 'which'), got))} (written after the "
                                   "checkpoint this run resumed from?): not exported; export='last' exports this run's weights")
                m.load_state_dict(bk["model"])
                src = f"best ({self.best['which']} at step {self.best['step']})"
        elif which == "ema":
            m.load_state_dict(_cpu_sd(self.ema.state_dict()))
        name = self.cfg.export_name or os.path.basename(self.run_dir.rstrip(os.sep)) or "model"
        os.makedirs(os.path.join(self.run_dir, "export"), exist_ok=True)
        info = nt_export(m, os.path.join(self.run_dir, "export", name + ".json"), name=name, overwrite=True,
                         meta={"fit": {"version": FIT_VERSION, "weights": src, "step": self.t,
                                       "best": _jsonable(self.best) if which == "best" else None}})
        info = {k: v for k, v in info.items()}
        info["weights"] = src
        self._log(f"  export {src} -> {info['json']} (modelId {info['modelId']})")
        return info

    def results(self, status):
        ms = sorted(h["ms_per_step"] for h in self.history if h.get("ms_per_step") is not None)
        return {"format": RESULTS_FORMAT, "version": 1, "status": status, "settings": self.settings,
                "info": {"threads": torch.get_num_threads(), "platform": platform.platform(), "machine": platform.machine(),
                         "pid": os.getpid(), "resumed_from": self.resumed_from},
                "config": self.cfg.to_dict(), "steps": self.t, "total_steps": self.total, "steps_per_epoch": self.spe,
                "updates": self.updates_total, "skipped": self.skipped_total, "hold_waits": self.hold_waits,
                "adam_impl": self.impl_expected, "adam_calls": self.impl_calls_total, "best": self.best,
                "compile": self.compile_stats(), "metal": self.metal_rec, "history": self.history, "validation": self.val_history,
                "ms_per_step_median": ms[len(ms) // 2] if ms else None, "export": getattr(self, "export_info", None)}

    def _write_results(self, status):
        r = self.results(status)
        _atomic_json(os.path.join(self.run_dir, "results.json"), r)
        return r

    # ---------------------------------------------------------------- the loop
    def fit(self, stop_at=None):
        """Train to the end (or until step stop_at: then save ckpt-last.pt and return, status 'stopped'). Returns the results."""
        c = self.cfg
        self.model.train()
        self._t_log = time.perf_counter()
        self._interval_steps = 0
        while self.t < self.total:
            if stop_at is not None and self.t >= stop_at:
                self.save("stop")
                self._log(f"  stopped at step {self.t} (stop_at)")
                return self._write_results("stopped")
            self._train_step()
            if self.t % c.log_every == 0:
                self._log_point()
            if c.val_every and self.t % c.val_every == 0:
                self._log_point("before-val")
                self.validate()
            if self.pos == self.spe:  # end of an epoch
                self.epoch += 1
                self.pos = 0
                if c.val_every is None:
                    self._log_point("before-val")
                    self.validate()
                self.save("epoch")
            elif c.ckpt_every and self.t % c.ckpt_every == 0:
                self.save("every")
        self._log_point("end")
        if self.val_batcher is not None and (not self.val_history or self.val_history[-1]["step"] != self.t):
            self.validate()
        self.save("end")
        self.export_info = self.export()
        self._log(f"  done: {self.t} steps, {self.skipped_total} skipped, best {self.best}")
        return self._write_results("done")

    def close(self):
        self._log_f.close()


# ---------------------------------------------------------------------------------------------------------------- CLI

def _main(argv):
    if len(argv) == 3 and argv[0] == "same-settings":
        d = settings_diff(argv[1], argv[2])
        if d:
            print("DIFFERENT settings: " + ", ".join(f"{k}: {x!r} vs {y!r}" for k, (x, y) in d.items()))
            return 1
        print("same settings: " + json.dumps({k: load_settings(argv[1]).get(k) for k in SETTINGS_COMPARED}))
        return 0
    print("usage: python -B -m nnx_tfm.fit same-settings A B   (A, B: results.json or ckpt .pt)")
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
