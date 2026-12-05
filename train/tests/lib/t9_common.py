"""Shared pieces of the T9 tests (training loop, python/nnx_tfm/fit.py): toy models and data, the host-sync counter, state dumps.
Imported by common/tests/t9_fit_cpu.py, tests/t9_fit_mps.py, tests/t9_fit_bench.py and tests/lib/t9_worker.py (subprocess for the new-process checks)."""

import collections
import copy
import glob
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
ROOT = os.path.dirname(TESTS)
sys.path.insert(0, os.path.join(ROOT, "python"))

import torch  # noqa: E402
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import fit as F  # noqa: E402

PY = sys.executable
TMP = os.path.join(ROOT, "tmp", "t9")


def toy_cfg(ffn=None, d=16, layers=1, heads=2, n_out=1):
    """3 context tokens (shared projection) + one candidate token per candidate; pooled candidate head. ffn: the FFN kind (default:
    the library default nt.DEFAULT_FFN_KIND, read from common/spec/schema.json: qswiglu since 1.2.0, rswiglu before)."""
    ffn = ffn or nt.DEFAULT_FFN_KIND
    return {"format": "nnx-tfm", "version": 1, "kind": "tfm", "name": "toy", "d": d, "layers": layers, "attention": {"heads": heads},
            "ffn": {"kind": ffn}, "inputs": {"ctx": 12, "cand": 4},
            "projections": [{"name": "a", "in": 4}, {"name": "c", "in": 4}],
            "tokens": {"ctx": [{"name": f"t{i}", "parts": [{"proj": "a", "cols": [[4 * i, 4 * i + 4]]}]} for i in range(3)],
                       "cand": {"name": "cand", "parts": [{"proj": "c", "cols": [[0, 4]]}]}},
            "outputs": {"cand": {"n": n_out, "pooled": True}}}


def mlp_cfg(act="relu"):
    return {"format": "nnx-tfm", "version": 1, "kind": "mlp", "name": "toymlp", "act": act, "inputs": {"x": 12}, "hidden": [24, 16],
            "outputs": {"n": 5}}


def toy_data(n=4096, k=5, seed=1):
    """Pick the candidate with the largest hidden score (learnable: a linear function of the candidate and context inputs)."""
    g = torch.Generator().manual_seed(seed)
    xc = torch.randn(n, 12, generator=g)
    xk = torch.randn(n, k, 4, generator=g)
    w = torch.randn(4, generator=g)
    score = (xk * w).sum(-1) + 0.5 * (xc[:, :4] * w).sum(-1, keepdim=True)
    return {"xc": xc, "xk": xk, "y": score.argmax(-1)}


def mlp_data(n=2048, seed=2):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 12, generator=g)
    y = (x[:, :5] * 2 + 0.3 * x[:, 5:10]).argmax(-1)
    return {"x": x, "y": y}


def loss_cand(m, b):
    s = m(b["xc"], b["xk"]).cand[..., 0]
    loss = F.cand_softmax_ce(s, b["y"])
    return loss, {"acc": (s.argmax(-1) == b["y"]).float().mean()}


def loss_mlp(m, b):
    return F.cross_entropy(m(b["x"]), b["y"])


def split(data, n_val):
    return {k: v[n_val:] for k, v in data.items()}, {k: v[:n_val] for k, v in data.items()}


# ------------------------------------------------------------------------------------------------ tiny models of the 2026-12-03 audit parts

def small_mlp_cfg(act="relu", hidden=(), bias=True):
    """1 input -> hidden -> 1 output (t9_fit_cpu parts export and arch)."""
    return {"format": "nnx-tfm", "version": 1, "kind": "mlp", "name": "small", "act": act, "inputs": {"x": 1}, "hidden": list(hidden),
            "outputs": {"n": 1}, "bias": bias}


def filled(m, v):
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(v)
    return m


class Bias(torch.nn.Module):
    """logits = a trainable bias row for every input row (the input only gives the row count; t9_fit_cpu part valterms)."""

    def __init__(self, b):
        super().__init__()
        self.b = torch.nn.Parameter(torch.tensor(b, dtype=torch.float32))

    def forward(self, x):
        return self.b.expand(x.shape[0], -1)


class Wrap(torch.nn.Module):
    """A plain nn.Module holding an MlpModel as a submodule (no config at the top; t9_fit_cpu part arch)."""

    def __init__(self, act, p=0.5):
        super().__init__()
        self.net = nt.MlpModel(small_mlp_cfg(act, hidden=(1,), bias=False))
        self.drop = torch.nn.Dropout(p)

    def forward(self, x):
        return self.net(self.drop(x))


# ------------------------------------------------------------------------------------------------ host-sync counter

class SyncCounter:
    """Counts the calls that read device values on the host (or wait for the device), by trainer phase (fit._PHASE).
    Python-level only: a sync inside a C++ op is not seen (the run-ahead timing check covers that on MPS)."""
    TENSOR = ("item", "__float__", "__int__", "__bool__", "__index__", "tolist", "cpu", "numpy")

    def __init__(self):
        self.counts = collections.Counter()
        self.orig = {}

    def _rec(self, name, t):
        dev = t.device.type if torch.is_tensor(t) else "-"
        self.counts[(F._PHASE[0], name, dev)] += 1

    def __enter__(self):
        self.own = {n for n in self.TENSOR + ("to",) if n in torch.Tensor.__dict__}
        for n in self.TENSOR:
            o = getattr(torch.Tensor, n)
            self.orig[n] = o

            def w(self_t, *a, _n=n, _o=o, **kw):
                SC._rec(_n, self_t)
                return _o(self_t, *a, **kw)
            setattr(torch.Tensor, n, w)
        o_to = torch.Tensor.to
        self.orig["to"] = o_to

        def w_to(self_t, *a, **kw):
            dst = kw.get("device")
            for x in a:
                if isinstance(x, (str, torch.device)):
                    dst = x
                    break
            if dst is not None and torch.device(dst).type == "cpu" and self_t.device.type != "cpu":
                SC._rec("to_cpu", self_t)
            return o_to(self_t, *a, **kw)
        torch.Tensor.to = w_to
        if hasattr(torch, "mps"):
            self.orig["mps_sync"] = torch.mps.synchronize

            def w_ms(*a, **kw):
                SC._rec("mps.synchronize", None)
                return self.orig["mps_sync"](*a, **kw)
            torch.mps.synchronize = w_ms
            self.orig["ev_sync"] = torch.mps.Event.synchronize

            def w_es(ev):
                SC._rec("Event.synchronize", None)
                return self.orig["ev_sync"](ev)
            torch.mps.Event.synchronize = w_es
        global SC
        SC = self
        return self

    def __exit__(self, *a):
        for n in self.TENSOR + ("to",):
            if n in self.own:
                setattr(torch.Tensor, n, self.orig[n])
            else:
                delattr(torch.Tensor, n)
        if "mps_sync" in self.orig:
            torch.mps.synchronize = self.orig["mps_sync"]
            torch.mps.Event.synchronize = self.orig["ev_sync"]

    def by_phase(self):
        out = collections.defaultdict(dict)
        for (ph, n, dev), c in sorted(self.counts.items()):
            out[ph][f"{n}@{dev}"] = c
        return dict(out)

    def total(self, phase, device_only=False):
        return sum(c for (ph, n, dev), c in self.counts.items() if ph == phase and (not device_only or dev not in ("cpu",)))


SC = None


# ------------------------------------------------------------------------------------------------ state dumps

def opt_tensors(opt):
    out = collections.OrderedDict()
    for gi, g in enumerate(opt.param_groups):
        for pi, p in enumerate(g["params"]):
            st = opt.state.get(p, {})
            for k in ("exp_avg", "exp_avg_sq", "step"):
                if k in st:
                    out[f"g{gi}.p{pi}.{k}"] = st[k].detach().to("cpu").clone()
    return out


def trainer_dump(tr):
    """Everything that determines the rest of the trajectory, on the CPU."""
    d = collections.OrderedDict()
    for k, v in tr.model.state_dict().items():
        d["model." + k] = v.detach().to("cpu").clone()
    if tr.ema is not None:
        for k, v in tr.ema.state_dict().items():
            d["ema." + k] = v.detach().to("cpu").clone()
    for k, v in opt_tensors(tr.opt).items():
        d["opt." + k] = v
    return d


def dump_diff(a, b):
    """-> (number of differing tensors, max abs diff, names)"""
    if list(a) != list(b):
        return {"keys_differ": sorted(set(a) ^ set(b))[:10]}
    bad, mx = [], 0.0
    for k in a:
        if not torch.equal(a[k], b[k]):
            bad.append(k)
            mx = max(mx, float((a[k].double() - b[k].double()).abs().max()))
    return {"tensors": len(a), "differ": len(bad), "maxAbs": mx, "names": bad[:8]}


# ------------------------------------------------------------------------------------------------ temp-dir snapshot, children

def sys_tmp_roots():
    roots = ["/tmp", "/private/tmp", "/var/tmp"]
    r = subprocess.run(["getconf", "DARWIN_USER_TEMP_DIR"], capture_output=True, text=True).stdout.strip()
    if r:
        roots.append(r)
    t = os.environ.get("TMPDIR")
    if t:
        roots.append(t)
    out = []
    for x in roots:
        x = os.path.realpath(x)
        if x not in out and os.path.isdir(x):
            out.append(x)
    return out


def snap_tmp(roots):
    """{path: newest mtime below it} for the top-level entries of each root (no entry is excluded; tmp_changes() decides what
    a result records)."""
    s = {}
    for r in roots:
        for p in glob.glob(os.path.join(r, "*")) + glob.glob(os.path.join(r, ".*")):
            try:
                m = os.path.getmtime(p)
                if os.path.isdir(p) and not os.path.islink(p):
                    for dp, dn, fs in os.walk(p):
                        for f in fs + dn:
                            try:
                                m = max(m, os.path.getmtime(os.path.join(dp, f)))
                            except OSError:
                                pass
                        if dp.count(os.sep) - p.count(os.sep) > 3:
                            dn[:] = []
            except OSError:
                continue
            s[p] = m
    return s


TORCHY = ("torch", "inductor", "triton", "dynamo", "clang", "fxgraph", "aotautograd")  # + names starting with cc / tmp (step0sw's rule)
# added to the failure of the temp-folder checks (T9 cpu, mps): such names in the shared folders can also come from another program
TMP_CAUSE = ("another program can also make tmp* or cc* entries in these shared temp folders while the test runs; "
             "a rerun on a quiet machine decides")


def tmp_changes(before, after):
    """New or changed entries. 'torchy' = names that compile output would have (gate); '__KMP_REGISTERED_LIB_<pid>' (OpenMP,
    every torch process, removed at exit) is listed separately. Recorded: the count of each class ("counts"; "other" = changed
    entries in none of the three classes) and the basenames of the torchy, kmp and com.apple entries only: the names other
    programs leave in the shared temp folders never reach a result file (2026-12-04, public version)."""
    ch = sorted(p for p in after if p not in before or after[p] > before[p])
    kmp = [p for p in ch if os.path.basename(p).startswith("__KMP_REGISTERED_LIB")]
    rest = [p for p in ch if p not in kmp]
    torchy = [p for p in rest if any(s in os.path.basename(p).lower() for s in TORCHY) or os.path.basename(p).lower().startswith(("cc", "tmp"))]
    apple = [p for p in rest if os.path.basename(p).startswith("com.apple.")]  # system frameworks (MPSGraph caches of every MPS process)
    other = [p for p in rest if p not in torchy and p not in apple]
    names = lambda ps: [os.path.basename(p) for p in ps]  # noqa: E731
    return {"counts": {"changed": len(rest), "torchy": len(torchy), "kmp": len(kmp), "system_frameworks": len(apple),
                       "other": len(other)},
            "torchy": names(torchy), "kmp": names(kmp), "system_frameworks": names(apple)}


def short_cmd(cmd):
    """A command line as "<program> <script>": the basename of the program and of its first *.py argument (or "-c" / "-m <module>"),
    never the other arguments or folders (other programs' command lines stay out of the result files)."""
    toks = cmd.split()
    if not toks:
        return ""
    out = [os.path.basename(toks[0])]
    for i, t in enumerate(toks[1:], 1):
        if t.endswith(".py"):
            out.append(os.path.basename(t))
            break
        if t == "-c":
            out.append("-c")
            break
        if t == "-m" and i + 1 < len(toks):
            out += ["-m", toks[i + 1]]
            break
    return " ".join(out)


def child_processes(pid=None):
    """The direct children of pid (default: this process), each as "<pid> <ppid> <program> <script>" (short_cmd)."""
    pid = pid or os.getpid()
    p = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,command="], capture_output=True, text=True)
    me = p.args  # noqa: F841
    out = []
    for line in p.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and parts[1] == str(pid):
            if "ps -A -o" in (parts[2] if len(parts) > 2 else ""):
                continue
            out.append(" ".join(parts[:2] + [short_cmd(parts[2] if len(parts) > 2 else "")]).strip())
    return out


def _ancestors(parent, pid):
    """The ancestors of pid in a ps snapshot parent = {pid: ppid}: its parent, grandparent, ... (pid 1 and 0 excluded; stops on a
    cycle)."""
    out, p = set(), parent.get(pid)
    while p is not None and p > 1 and p not in out:
        out.add(p)
        p = parent.get(p)
    return out


def other_gpu_users():
    """Other python processes (torch users) and their CPU share at measurement time; the GPU itself cannot be queried. Not "other"
    (since 2026-11-26, 1.5.1 final check B2-8): this process and its ancestors, which wait for it (run_all.sh's bash, the
    runs/metal-tfm/gpulock.py wrapper and whatever started it); its descendants and every other process are listed. One ps snapshot
    gives both the parent map and the rows. A python ancestor that itself used the GPU would not be counted either (run_all.sh and
    gpulock never are one). Checked by common/tests/t9_fit_cpu.py, part users. The selection reads the whole command line;
    the entry's "cmd" holds only short_cmd() of it (program and script basename)."""
    p = subprocess.run(["ps", "-axo", "pid=,ppid=,stat=,pcpu=,etime=,command="], capture_output=True, text=True)
    rows, parent = [], {}
    for line in p.stdout.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        parent[pid] = ppid
        rows.append((pid, parts))
    me = os.getpid()
    skip = _ancestors(parent, me) | {me}
    out = []
    for pid, parts in rows:
        cmd = parts[5]
        if pid in skip or "ps -axo" in cmd:
            continue
        if "python" in cmd.lower() and ("torch" in cmd or "learner" in cmd or "train" in cmd or ".py" in cmd):
            if "pylance" in cmd or "python-env-tools" in cmd:
                continue
            out.append({"pid": pid, "stat": parts[2], "pcpu": float(parts[3]), "etime": parts[4], "cmd": short_cmd(cmd)})
    return out


def rel_err(a, b):
    nb = float(b.norm())
    return float((a - b).norm()) / nb if nb > 0 else float((a - b).norm())


def grads_of(model, fn, batch):
    model.zero_grad(set_to_none=True)
    out = fn(batch)
    loss = out[0] if isinstance(out, tuple) else out
    loss.backward()
    return float(loss.detach()), [(n, p.grad.detach().to("cpu").clone().double()) for n, p in model.named_parameters() if p.grad is not None]


ZERO_GRAD = 1e-6  # grad_check: a parameter whose float64 gradient norm is below this x the total has an exact gradient of 0


def grad_check(make_trainer_fn, model, loss_fn, batch_cpu, dev):
    """Compiled fwd + loss (the trainer's own compiled function) vs eager float32 vs a float64 CPU reference (the method of
    runs/v5-tfm-full/step0sw/tests/gradcheck.py). Criteria: total |g - g64| / |g64| of compiled <= 2 x eager's (+1e-7), every
    parameter <= max(3 x eager's, 1e-5), loss relative error < 1e-6 both. Exempt from the per-parameter relative criterion: a
    parameter whose float64 gradient is below ZERO_GRAD x the total float64 gradient norm, i.e. whose exact gradient is 0 (the
    candidate softmax is shift-invariant: head_cand.bias, lnf.bias, head_cand_pool of the pooled toy model; their reference is
    rounding noise, as cand_softmax_ce computes in float32, so the relative error is noise over noise); for it the compiled
    gradient's absolute error must be below ZERO_GRAD x the total norm instead (2026-12-03 audit, B2)."""
    tr = make_trainer_fn()
    bd = {k: v.to(dev) for k, v in batch_cpu.items()}
    lc, gc = grads_of(tr.model, tr._call_fwd, bd)
    le, ge = grads_of(tr.model, lambda b: loss_fn(tr.model, b), bd)
    m64 = copy.deepcopy(tr.model).to("cpu").double()
    b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in batch_cpu.items()}
    l64, g64 = grads_of(m64, lambda b: loss_fn(m64, b), b64)
    names = [n for n, _ in g64]
    G64, GE, GC = dict(g64), dict(ge), dict(gc)
    tot = lambda G: torch.cat([G[n].flatten() for n in names])  # noqa: E731
    te, tc = rel_err(tot(GE), tot(G64)), rel_err(tot(GC), tot(G64))
    ee = {n: rel_err(GE[n], G64[n]) for n in names}
    ec = {n: rel_err(GC[n], G64[n]) for n in names}
    floor = ZERO_GRAD * float(tot(G64).norm())
    zero = [n for n in names if float(G64[n].norm()) < floor]
    over = [n for n in names if (float((GC[n] - G64[n]).norm()) >= floor if n in zero else ec[n] > max(3 * ee[n], 1e-5))]
    ok = tc <= 2 * te + 1e-7 and not over and abs(lc - l64) / abs(l64) < 1e-6 and abs(le - l64) / abs(l64) < 1e-6
    return {"ok": ok, "grad_rel_total_compiled": tc, "grad_rel_total_eager": te, "grad_rel_max_compiled": max(ec.values()),
            "grad_rel_max_eager": max(ee.values()), "params_over": over, "params_zero_grad": zero,
            "loss_rel_compiled": abs(lc - l64) / abs(l64),
            "loss_rel_eager": abs(le - l64) / abs(l64), "compile": tr.compile_stats()}, tr


def finite_all(d):
    return all(bool(torch.isfinite(v).all()) for v in d.values() if v.is_floating_point())


def math_ok(x):
    return x is not None and math.isfinite(x)
