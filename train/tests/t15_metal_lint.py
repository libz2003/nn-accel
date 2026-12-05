"""T15a (DESIGN-metal.md §3, §8.1): the "no hard-coded sizes or tuning values" rules, CPU only (no kernel is compiled or run).

  py         every metal/**/*.py except hw.py, defaults.py, limits.py: AST scan of ast.Constant int / float values (bools, None,
             strings skipped; Python 3.14 has no ast.Num); only 0, 1, 2 allowed.
  templates  metal/templates/*.metal.in through a small C lexer (comments, strings and @placeholders@ skipped; identifiers such
             as simdgroup_float8x8 are one token): integer literals only 0, 1, 2; floating literals only 0.0f, 1.0f.
  gate       the gate excerpt of qsilu.py (from "constant float QA" to "#define QS_KERNELS") / rsilu.py (from "constant float N1"
             to "#define RS_KERNELS"), freshly cut from their _METAL_SRC, appears verbatim in every generated qswiglu / rswiglu
             source, and in no relu / swiglu source; the other gate's excerpt never appears. sha256 of each excerpt reported.
  generated  200 random (BlockShape, RunShape, Tuning), half with d / dh / h / C+K not multiples of 8:
               - generate() works whenever Tuning.validate() accepts the combination (rejections counted)
               - after removing the NNX_ constant block and the gate excerpt: no integer literal >= 3 except the buffer binding
                 numbers in [[buffer(n)]]; other float literals reported
               - every kernel: <= 31 buffer bindings, indices 0..30, no duplicate index
               - constant-block symbols all start with NNX_; the obvious ones (NNX_D, NNX_H, NNX_DH, NNX_E, NNX_F1, NNX_DP, NNX_EP,
                 NNX_HP) equal their fields when present
  sensitivity  on 6 base cases (P, ragged, odd1 x path auto / tiled): every shape / n_max / Tuning field is perturbed to other
             values; (a) every NNX_ constant must change under some perturbation or equal a hw.py constant (else it is a
             hard-coded number); (b) every Tuning field must change the generated source for some perturbation (forward fields:
             failure; backward-only fields, step 2: reported).
Parts that need the implementation report "needs-impl" (missing API) instead of failing.
Usage: python -B tests/t15_metal_lint.py [--n 200] [--seed 15]  -> ../common/tests/out/t15_metal_lint.json
Exit 0 pass, 1 fail, 3 = the implementation-dependent parts could not run yet (py / templates still checked)."""

import argparse
import ast
import glob
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import time

import t15_common as TC
import t15_api as API

sys.path.insert(0, os.path.join(TC.HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402

METAL = os.path.join(TC.ROOT, "python", "nnx_tfm", "metal")
RSILU = os.path.normpath(os.path.join(TC.ROOT, "..", "common", "rsilu", "python"))
NUMBER_FILES = ("hw.py", "defaults.py", "limits.py")
OK_INTS = (0, 1, 2)

# ------------------------------------------------------------------------------------------------ py
def scan_py():
    out = {"files": [], "violations": []}
    for p in sorted(glob.glob(os.path.join(METAL, "**", "*.py"), recursive=True)):
        rel = os.path.relpath(p, METAL)
        if os.path.basename(p) in NUMBER_FILES or "__pycache__" in rel:
            continue
        out["files"].append(rel)
        try:
            tree = ast.parse(open(p, encoding="utf-8").read(), filename=p)
        except SyntaxError as e:
            out["violations"].append({"file": rel, "line": e.lineno, "value": "SyntaxError"})
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float, complex)):
                if not (isinstance(node.value, (int, float)) and node.value in OK_INTS):
                    out["violations"].append({"file": rel, "line": node.lineno, "value": repr(node.value)})
    return out


# ------------------------------------------------------------------------------------------------ C lexer
_TOK = re.compile(r"""
    (?P<ws>\s+)
  | (?P<lc>//[^\n]*)
  | (?P<bc>/\*.*?\*/)
  | (?P<str>"(?:\\.|[^"\\])*")
  | (?P<chr>'(?:\\.|[^'\\])*')
  | (?P<ph>@[A-Za-z0-9_.:]*@)
  | (?P<inc>\#\s*include\s*<[^>]*>)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<num>(?:0[xX][0-9a-fA-F']+|(?:[0-9][0-9']*\.[0-9']*|\.[0-9][0-9']*|[0-9][0-9']*)(?:[eEpP][+-]?[0-9]+)?)[uUlLfFhH]*)
  | (?P<op>.)
""", re.S | re.X)


def lex(src):
    """-> list of (kind, text, line) for identifiers and numbers (and ops), comments / strings / placeholders dropped."""
    out, line = [], 1
    for m in _TOK.finditer(src):
        k = m.lastgroup
        t = m.group()
        if k in ("id", "num", "op"):
            out.append((k, t, line))
        line += t.count("\n")
    return out


def num_value(t):
    s = t.replace("'", "")
    core = s.rstrip("uUlLfFhH")
    if core.lower().startswith("0x"):
        return int(core, 16), False
    if any(c in core for c in ".eEpP"):
        return float(core), True
    return int(core, 10), False


def scan_template_text(src, allow_float=("0.0f", "1.0f")):
    bad = []
    for k, t, line in lex(src):
        if k != "num":
            continue
        v, isf = num_value(t)
        if isf:
            if t not in allow_float:
                bad.append({"line": line, "literal": t})
        elif v not in OK_INTS:
            bad.append({"line": line, "literal": t})
    return bad


def scan_templates():
    out = {"files": [], "violations": []}
    for p in sorted(glob.glob(os.path.join(METAL, "templates", "*.metal.in"))):
        rel = os.path.relpath(p, METAL)
        out["files"].append(rel)
        for b in scan_template_text(open(p, encoding="utf-8").read()):
            out["violations"].append(dict(b, file=rel))
    return out


# ------------------------------------------------------------------------------------------------ gate excerpts
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    keep = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(m)
    finally:
        sys.dont_write_bytecode = keep
    return m


def gate_excerpts():
    q = sys.modules.get("qsilu") or _load("t15_qsilu", os.path.join(RSILU, "qsilu.py"))
    r = sys.modules.get("rsilu") or _load("t15_rsilu", os.path.join(RSILU, "rsilu.py"))

    def cut(src, a, b):
        i, j = src.find(a), src.find(b)
        if i < 0 or j < 0 or j < i:
            raise RuntimeError(f"gate excerpt markers {a!r} / {b!r} not found")
        return src[i:j]

    ex = {"qswiglu": cut(q._METAL_SRC, "constant float QA", "#define QS_KERNELS"),
          "rswiglu": cut(r._METAL_SRC, "constant float N1", "#define RS_KERNELS")}
    return ex, {k: hashlib.sha256(v.encode()).hexdigest() for k, v in ex.items()}


# ------------------------------------------------------------------------------------------------ generated source
CONST_RE = re.compile(r"^\s*constant\s+constexpr\s+[A-Za-z_][A-Za-z0-9_ ]*?\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);", re.M)
KERNEL_RE = re.compile(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
BUF_RE = re.compile(r"\[\[\s*buffer\s*\(\s*([0-9]+)\s*\)\s*\]\]")


def constants(src):
    out = {}
    for m in CONST_RE.finditer(src):
        v = m.group(2).strip()
        try:
            val = num_value(v)[0] if re.fullmatch(r"[-+]?[0-9.xXa-fA-FeEpP+'-]+[uUlLfFhH]*", v) else v
            if isinstance(val, str) and v.startswith("-"):
                val = -num_value(v[1:])[0]
        except ValueError:
            val = v
        out[m.group(1)] = val
    return out


def strip_consts_and_gate(src, excerpts):
    for e in excerpts.values():
        src = src.replace(e, "")
    return CONST_RE.sub("", src)


def kernels(src):
    out = []
    for m in KERNEL_RE.finditer(src):
        i = m.end()
        depth, j = 1, i
        while j < len(src) and depth:
            depth += {"(": 1, ")": -1}.get(src[j], 0)
            j += 1
        sig = src[i:j]
        idx = [int(b) for b in BUF_RE.findall(sig)]
        out.append({"name": m.group(1), "buffers": idx})
    return out


def literal_violations(src, excerpts):
    body = strip_consts_and_gate(src, excerpts)
    body = BUF_RE.sub("[[buffer(0)]]", body)
    bad, floats = [], []
    for k, t, line in lex(body):
        if k != "num":
            continue
        v, isf = num_value(t)
        if isf:
            if t not in ("0.0f", "1.0f"):
                floats.append(t)
        elif v >= 3:
            bad.append({"line": line, "literal": t})
    return bad, sorted(set(floats))


def rand_case(rng, odd):
    def pick(lo, hi, mult8):
        v = rng.randint(lo, hi)
        if mult8:
            return max(8, v // 8 * 8)
        if v % 8 == 0:
            v += rng.choice((1, -1)) if v > 1 else 1
        return v

    d = pick(4, 300, not odd)
    H = rng.randint(1, 8)
    dh = pick(2, 64, not odd)
    h = pick(3, 400, not odd)
    ffn = rng.choice(("relu", "swiglu", "rswiglu", "qswiglu"))
    C = rng.randint(1, 64)
    K = rng.randint(0, 8)
    if not odd and (C + K) % 8:
        C += 8 - (C + K) % 8
    g = dict(d=d, H=H, dh=dh, h=h, ffn=ffn, attn_bias=rng.random() < 0.5, ffn_bias=rng.random() < 0.5, eps=rng.choice((1e-5, 1e-3)))
    return g, rng.choice((1, 3, 17, 64)), C, K


GRID_ALTS = {"rows": [8, 16, 32, 64], "cols": [8, 16, 32, 64], "kc": [8, 16, 32], "sg": [1, 2, 4, 8], "samples": [1, 2, 4],
             "heads": [1, 2, 4, 8], "regs": [8, 16, 32, 64], "lanes": [1, 2, 4, 8, 16, 32], "kblock": [8, 16, 32, 64],
             "qblock": [8, 16, 32, 64], "chunk": [4, 16, 32], "threads": [128, 256, 512], "col_split": [1, 2],
             "acc": ["reg", "tg", 8, 16, 24], "stage": ["per_phase", "all"], "path": ["auto", "fast", "tiled"],
             "mode": ["two_dispatch", "last_group", "in_wgrad", "mm", "kernel"], "ln_out": ["save", "recompute"],
             "hid": ["save", "recompute"], "attn": ["lse", "probs"], "fp_contract": ["off", "fast"],
             "tg_mem_bytes": [4096, 8192, 16384, 32768], "acc_max": [1, 4, 8, 16, 20],
             "reg_tiles": [8, 16, 24, 48, 96]}   # step 1b: the register-form fragment budget (ln_mm / ffn.reg_tiles)
POLICY_FIELDS = ("acc_max", "tg_mem_bytes", "path", "path_by_kernel")
# step 2 integration: the backward kernels (G1 bwd_ffn, G2 bwd_attn / attn_stream_bwd, G3 bwd_qkv, the tiled bwd_mm / ln_bwd_rows
# chain, colsum) are in the generated source, so their fields must change it like the forward's. Still exempt (reported): the
# fields whose other values are not implemented yet and are refused by validate with a reason: wgrad.* (wgrad.mode = kernel,
# the grouped weight-gradient kernel, is not built; wgrad.mode = mm uses torch.mm), colsum.mode (last_group / in_wgrad), and
# save.attn (probs; deviation 34).
BACKWARD_PREFIXES = ("save.attn", "wgrad.bias")      # wgrad.bias = ones: refused by validate (deviation 74 c)
# step 2-wgrad: the grouped weight-gradient kernel exists (wgrad.mode = kernel, the default), so wgrad.* and colsum.mode must
# change the source like any field, except the fields the dispatch code turns into RUNTIME parameters of the kernel (the wi
# array: rows per segment and segment count, ops.wgrad_segments / config.wgrad_segmax); they are reported, not failed.
RUNTIME_FIELDS = ("wgrad.rows", "wgrad.segs", "wgrad.part_mb")
# fields that only gate a fit (no generated code of their own): a value too small for the layout is refused by validate with no
# fallback form (step 2: bwd_mm.reg_tiles; the forward's reg_tiles fall back to the threadgroup forms instead). A perturbation
# that changes validate's answer counts as "used".
FIT_ONLY_SUFFIXES = (".reg_tiles", "wgrad.acc")      # step 2-wgrad: wgrad.acc = the accumulator budget of the wgrad layout


def alternatives(key, v):
    last = key.split(".")[-1]
    if isinstance(v, bool):
        return [not v]
    if last in GRID_ALTS:
        return [a for a in GRID_ALTS[last] if a != v and type(a) is type(v)] or [a for a in GRID_ALTS[last] if a != v]
    if key.endswith("path_by_kernel"):
        return [{"ln_mm": "tiled"}, {"ffn": "tiled"}, {"attn_fwd": "tiled"}]
    if isinstance(v, int):
        return [a for a in (max(1, v // 2), v * 2) if a != v]
    if isinstance(v, float):
        return [v / 2, v * 2]
    return []


def random_tuning(M, rng, shape, run):
    base = API.tuning(M, shape, run)
    d = API.tuning_dict(base)
    ov = {}
    for k, v in d.items():
        if k.startswith("debug") or rng.random() < 0.85:
            continue
        alts = alternatives(k, v)
        if alts:
            ov[k] = rng.choice(alts)
    if rng.random() < 0.25:
        ov["path"] = "tiled"
    return API.tuning(M, shape, run, ov), ov


RESAMPLE = 12


def part_generated(n, seed, excerpts):
    M = API.metal()
    API.need(M, "BlockShape", "RunShape", "Tuning")
    rng = random.Random(seed)
    res = {"cases": 0, "generated": 0, "rejected_by_validate": 0, "gen_errors": [], "literal_violations": [], "float_literals": set(),
           "binding_violations": [], "const_violations": [], "gate_violations": [], "max_bindings": 0, "kernels_seen": set()}
    for i in range(n):
        odd = i % 2 == 0
        g, B, C, K = rand_case(rng, odd)
        res["cases"] += 1
        shape = API.block_shape(M, g)
        run = API.run_shape(M, B, C, K)
        # step 2 fix (verify N9): ~94 fields at 15 % each made 147 / 200 samples invalid (fallback to the default Tuning), so the
        # random half barely covered the backward. A rejected sample is now redrawn (same shape) up to RESAMPLE times; only
        # then the default is used. Counted: rejected draws, samples that needed a redraw, samples that fell back.
        ok, t, ov, tries = False, None, {}, 0
        while not ok and tries < RESAMPLE:
            tries += 1
            try:
                t, ov = random_tuning(M, rng, shape, run)
            except API.ApiMissing:
                raise
            except Exception:  # noqa: BLE001  an invalid override combination may be refused at construction
                res["rejected_by_validate"] += 1
                continue
            ok, why = API.validate(M, shape, run, t)
            if not ok:
                res["rejected_by_validate"] += 1
        res["redrawn"] = res.get("redrawn", 0) + (tries > 1)
        if not ok:
            res["fell_back_to_default"] = res.get("fell_back_to_default", 0) + 1
            t, ov = API.tuning(M, shape, run), {}       # fall back to the default Tuning for this shape
            ok, why = API.validate(M, shape, run, t)
            if not ok:
                res.setdefault("default_rejected", []).append({"shape": g, "B": B, "C": C, "K": K, "reason": PT.scrub(str(why))[:200]})
                continue
        n_max = TC.pad8(C + K)
        try:
            src = API.generate(shape, t, n_max)
        except API.ApiMissing:
            raise
        except Exception as e:  # noqa: BLE001
            res["gen_errors"].append({"case": g, "B": B, "C": C, "K": K, "overrides": ov, "error": PT.scrub(repr(e))[:300]})
            continue
        res["generated"] += 1
        tag = {"case": i, "shape": g, "C": C, "K": K}
        bad, fl = literal_violations(src, excerpts)
        if bad:
            res["literal_violations"].append(dict(tag, first=bad[:5], count=len(bad)))
        res["float_literals"].update(fl)
        for kk in kernels(src):
            res["kernels_seen"].add(re.sub(r"^nnx_", "", kk["name"]))
            b = kk["buffers"]
            res["max_bindings"] = max(res["max_bindings"], len(b))
            if len(b) > 31 or any(x > 30 for x in b) or len(set(b)) != len(b):
                res["binding_violations"].append(dict(tag, kernel=kk["name"], buffers=b))
        cs = constants(src)
        E = g["H"] * g["dh"]
        F1 = (1 if g["ffn"] == "relu" else 2) * g["h"]
        expect = {"NNX_D": g["d"], "NNX_H": g["H"], "NNX_DH": g["dh"], "NNX_E": E, "NNX_F1": F1, "NNX_DP": TC.pad8(g["d"]),
                  "NNX_EP": TC.pad8(E), "NNX_HP": TC.pad8(g["h"])}
        for k, v in expect.items():
            if k in cs and cs[k] != v:
                res["const_violations"].append(dict(tag, symbol=k, got=cs[k], want=v))
        if src.count("constant constexpr") and not cs:
            res["const_violations"].append(dict(tag, symbol="*", got="constant block not parsed"))
        for k in cs:
            if not k.startswith("NNX_"):
                res["const_violations"].append(dict(tag, symbol=k, got="no NNX_ prefix"))
        for kind, e in excerpts.items():
            has = e in src
            want = g["ffn"] == kind
            if has != want:
                res["gate_violations"].append(dict(tag, ffn=g["ffn"], excerpt=kind, present=has))
    res["float_literals"] = sorted(res["float_literals"])
    res["kernels_seen"] = sorted(res["kernels_seen"])
    res["ok"] = bool(res["generated"] > 0 and not res["gen_errors"] and not res["literal_violations"] and not res["binding_violations"]
                     and not res["const_violations"] and not res["gate_violations"])
    return res


def part_sensitivity(excerpts):
    M = API.metal()
    hwc = API.hw_constants()
    # step 2 (integration): limits.py holds implementation limits next to hw.py's hardware constants (both may hold numbers,
    # §3.1); a constant equal to one of them (e.g. NNX_SUM_STACK = limits.SUM_STACK) is explained the same way
    lmc = limits_constants()
    hw_vals = set(hwc.values()) | set(lmc.values())
    G = TC.GRID_BY_NAME
    bases = []
    for name, B, C, K in (("P", 3, 22, 1), ("ragged", 9, 37, 5), ("odd1", 7, 9, 3)):
        for path in ("auto", "tiled"):
            bases.append((name, G[name], B, C, K, {} if path == "auto" else {"path": "tiled"}))
    # ff2.* only reach the source when F3 is fast and NOT fused (F4 ff2_res, §4.2); from the fused default a one-field
    # perturbation cannot show them, so two more bases start from fuse_ff2 = false (integration fix, step 1).
    for name, B, C, K in (("P", 3, 22, 1), ("odd1", 7, 9, 3)):
        bases.append((name, G[name], B, C, K, {"ffn.fuse_ff2": False}))
    # step 2 (integration): the backward register forms' staged chunk (kc) acts only when staged, so bases with bwd_qkv staged
    # and bwd_ffn unstaged (the defaults are the other way round); bwd_attn.regs acts only with explicit lanes (lanes 0 = the
    # forward's lanes, regs raised to their need: attn_bwd.from_tuning), so a base with bwd_attn.lanes 2 (fast and tiled). The
    # tiled bases above cover bwd_mm.* / ln_bwd.* / bwd_attn.stream_*.
    for name, B, C, K, extra in (("P", 3, 22, 1, {"bwd_qkv.stage_w": True, "bwd_ffn.stage_w": False}),
                                 ("odd1", 7, 9, 3, {"bwd_qkv.stage_w": True, "bwd_ffn.stage_w": False}),
                                 ("P", 3, 22, 1, {"bwd_attn.lanes": 2}),
                                 ("P", 3, 22, 1, {"bwd_attn.lanes": 2, "path": "tiled"}),
                                 # step 2-wgrad: wgrad.ln_on_load / hid_on_load act only with save.* = recompute
                                 ("P", 3, 22, 1, {"save.ln_out": "recompute", "save.hid": "recompute"}),
                                 ("odd1", 7, 9, 3, {"save.ln_out": "recompute", "save.hid": "recompute", "path": "tiled"}),
                                 # colsum.threads acts only with the colsum dispatches (two_dispatch); the default wgrad layout
                                 # (sg 8, ksplit 4, 16 accumulators) has no fitting one-field sg change, ksplit 1 has
                                 ("P", 3, 22, 1, {"colsum.mode": "two_dispatch", "wgrad.ksplit": 1, "wgrad.tile_o": 32})):
        bases.append((name, G[name], B, C, K, extra))
    # step 1b (test rules): the step-1b register forms (a bool switch <kernel>.reg_form, earlier named .regs, for ln_mm /
    # ffn / ff2) -- their fields (reg_tiles) act only with the form on, the staged form's (kc, stage_w) only with it off; so two
    # more bases start from every such switch flipped from its default (found by name, so a renamed switch is still covered).
    g0 = G["P"]
    d0 = API.tuning_dict(API.tuning(M, API.block_shape(M, g0), API.run_shape(M, 3, 22, 1)))
    flip = {k: (not v) for k, v in d0.items() if isinstance(v, bool) and k.split(".")[0] in ("ln_mm", "ffn", "ff2")
            and k.split(".")[-1] in ("reg_form", "regs")}
    if flip:   # (the unfused F3 + F4 too: ff2.* only reach the source unfused, item 37)
        for name, B, C, K, extra in (("P", 3, 22, 1, {}), ("odd1", 7, 9, 3, {}), ("P", 3, 22, 1, {"ffn.fuse_ff2": False})):
            bases.append((name, G[name], B, C, K, dict(flip, **extra)))
    const_changed = {}
    const_seen = {}
    field_used = {}
    field_tried = {}
    errors = []
    for name, g, B, C, K, ov0 in bases:
        shape = API.block_shape(M, g)
        run = API.run_shape(M, B, C, K)
        t0 = API.tuning(M, shape, run, ov0)
        n_max = TC.pad8(C + K)
        src0 = API.generate(shape, t0, n_max)
        cs0 = constants(src0)
        for k, v in cs0.items():
            const_seen.setdefault(k, set()).add(repr(v))

        def note(src, label):
            cs = constants(src)
            for k in set(cs) | set(cs0):
                if cs.get(k) != cs0.get(k):
                    const_changed.setdefault(k, set()).add(label)
        # shape perturbations
        for fld, alts in (("d", [g["d"] + 1, g["d"] + 8]), ("H", [g["H"] + 1]), ("dh", [g["dh"] + 1, g["dh"] + 8]),
                          ("h", [g["h"] + 1, g["h"] + 8]), ("attn_bias", [not g["attn_bias"]]), ("ffn_bias", [not g["ffn_bias"]])):
            for a in alts:
                g2 = dict(g, **{fld: a})
                try:
                    s2 = API.block_shape(M, g2)
                    src = API.generate(s2, API.tuning(M, s2, API.run_shape(M, B, C, K), ov0), n_max)
                    note(src, f"shape.{fld}")
                except Exception as e:  # noqa: BLE001
                    errors.append(PT.scrub(f"{name} shape.{fld}={a}: {e!r}")[:200])
        for nm2 in (n_max + 8, n_max + 16):
            try:
                note(API.generate(shape, t0, nm2), "run.n_max")
            except Exception as e:  # noqa: BLE001
                errors.append(PT.scrub(f"{name} n_max={nm2}: {e!r}")[:200])
        # tuning perturbations
        chk0 = API.check(M, shape, run, t0)
        for k, v in API.tuning_dict(t0).items():
            if k.startswith("debug"):
                continue
            for a in alternatives(k, v)[:4]:
                field_tried[k] = field_tried.get(k, 0) + 1
                try:
                    t2 = API.tuning(M, shape, run, dict(ov0, **{k: a}))
                    chk2 = API.check(M, shape, run, t2)
                    if k in POLICY_FIELDS and (chk2[0] != chk0[0] or chk2[2] != chk0[2]):
                        field_used[k] = True       # a budget / path field acts through the path choice
                    if k.endswith(FIT_ONLY_SUFFIXES) and chk2[0] != chk0[0]:
                        field_used[k] = True       # a fit-only budget acts through validate's answer (FIT_ONLY_SUFFIXES)
                    if not chk2[0]:
                        continue
                    src = API.generate(shape, t2, n_max)
                except Exception as e:  # noqa: BLE001
                    errors.append(PT.scrub(f"{name} {k}={a!r}: {e!r}")[:200])
                    continue
                note(src, f"tuning.{k}")
                if src != src0:
                    field_used[k] = True
    # NNX_RP_* (gen.RP_NAMES) and, step 2-wgrad, NNX_WI_* (gen.WI_NAMES: the wgrad kernel's runtime array): calling-convention
    # slot indices, each family distinct small integers
    rp_slots, unexplained = [], []
    for fam in ("NNX_RP_", "NNX_WI_"):
        sl = sorted(k for k in const_seen if k.startswith(fam) and k not in const_changed)
        rp_slots += sl
        slot_vals = [int(v) for k in sl for v in const_seen[k] if v.lstrip("-").isdigit()]
        if len(set(slot_vals)) != len(slot_vals) or any(v < 0 or v >= max(1, len(sl)) * 4 for v in slot_vals):
            unexplained += [f"{fam}* slot indices not distinct small integers: {dict((k, sorted(const_seen[k])) for k in sl)}"]
    unexplained += sorted(k for k in const_seen if k not in const_changed and not any(_eq(v, hw_vals) for v in const_seen[k])
                          and k not in rp_slots)
    unused = sorted(k for k in field_tried if not field_used.get(k))
    unused_fwd = [k for k in unused if not k.startswith(BACKWARD_PREFIXES) and k not in RUNTIME_FIELDS]
    return {"bases": len(bases), "constants": len(const_seen), "constants_unexplained": unexplained,
            "run_param_slot_constants (exempt: indices into the NNX_RP array, §3.7)": rp_slots,
            "tuning_fields": len(field_tried), "tuning_fields_unused_forward": unused_fwd,
            "tuning_fields_unused_backward_only (step 2, reported)": [k for k in unused if k.startswith(BACKWARD_PREFIXES)],
            "tuning_fields_runtime_only (step 2-wgrad, reported: wi runtime parameters)": [k for k in unused if k in RUNTIME_FIELDS],
            "hw_constants": hwc, "limits_constants": lmc, "errors": errors[:40], "error_count": len(errors),
            "ok": bool(not unexplained and not unused_fwd)}


def limits_constants():
    """The numeric constants of metal/limits.py (loaded from its file; no device needed)."""
    m = _load("t15_limits", os.path.join(METAL, "limits.py"))
    return {k: v for k, v in vars(m).items() if not k.startswith("_") and isinstance(v, (int, float)) and not isinstance(v, bool)}


def _eq(vrepr, hw_vals):
    for h in hw_vals:
        if vrepr in (repr(h), repr(int(h)) if float(h).is_integer() else None):
            return True
    return False


# step 2 (integration): the backward knobs' place in the tuner. Every field of these Tuning groups needs an entry in
# defaults.BWD_CANDIDATES (directly, or via the "<group>.rows_sg" pairs for rows / sg) holding its default, except the fields
# whose other values are not implemented (refused by validate: BACKWARD_PREFIXES).
BWD_TUNED_GROUPS = ("bwd_ffn", "bwd_qkv", "bwd_mm", "bwd_attn", "ln_bwd", "colsum", "wgrad")


def part_runtime():
    """Verify N9 (step 2 fix): every RUNTIME_FIELD (no generated code of its own) must change the wgrad kernel's runtime layout
    (ops.wgrad_segments rows per segment / segment count, config.wgrad_segmax) for some run shape: P at B 64 / 1024 / 8192 and
    X at B 512, each field set to its other candidates (defaults.BWD_CANDIDATES) and halved / doubled."""
    import importlib
    sys.path.insert(0, os.path.join(TC.ROOT, "python"))
    CF = importlib.import_module("nnx_tfm.metal.config")
    OP = importlib.import_module("nnx_tfm.metal.ops")
    DF = importlib.import_module("nnx_tfm.metal.defaults")
    M = API.metal()
    shapes = [(TC.GRID_BY_NAME["P"], (64, 1024, 8192), 22, 1), (TC.GRID_BY_NAME["X"], (512,), 48, 8)]
    out, ok = {}, True
    for fld in RUNTIME_FIELDS:
        acts = []
        for g, Bs, C, K in shapes:
            shape = API.block_shape(M, g)
            for B in Bs:
                run = API.run_shape(M, B, C, K)
                t0 = API.tuning(M, shape, run)
                v0 = API.tuning_dict(t0)[fld]
                alts = sorted({a for a in list(DF.BWD_CANDIDATES.get(fld, ())) + [max(1, v0 // 2), v0 * 2, max(1, v0 // 64), 1]
                               if a != v0})

                def lay(t):
                    sm = CF.wgrad_segmax(shape, t)
                    N = B * (C + K)
                    return (sm, OP.wgrad_segments(B * K, t.wgrad.rows, sm), OP.wgrad_segments(N, t.wgrad.rows, sm))
                l0 = lay(t0)
                for a in alts:
                    try:
                        t1 = API.tuning(M, shape, run, {fld: a})
                    except Exception:  # noqa: BLE001
                        continue
                    if lay(t1) != l0:
                        acts.append(f"{g['name']} B{B}: {v0} -> {a}")
                        break
        out[fld] = acts[:4]
        ok &= bool(acts)
    return {"fields": out, "never_acting": [k for k, v in out.items() if not v], "ok": bool(ok)}


def part_candidates():
    DF = _load("t15_defaults", os.path.join(METAL, "defaults.py"))
    cand = DF.BWD_CANDIDATES
    fields = [k for k in DF.DEFAULTS if k.split(".")[0] in BWD_TUNED_GROUPS and not k.startswith(BACKWARD_PREFIXES)]
    missing, not_default, unknown = [], [], []
    for k in fields:
        grp, f = k.split(".", 1)
        dv = DF.DEFAULTS[k]
        if k in cand:
            if dv not in cand[k]:
                not_default.append({"field": k, "default": dv, "candidates": list(cand[k])})
        elif f in ("rows", "sg") and f"{grp}.rows_sg" in cand:
            pairs = cand[f"{grp}.rows_sg"]
            if (DF.DEFAULTS[f"{grp}.rows"], DF.DEFAULTS[f"{grp}.sg"]) not in pairs:
                not_default.append({"field": f"{grp}.rows_sg", "default": [DF.DEFAULTS[f"{grp}.rows"], DF.DEFAULTS[f"{grp}.sg"]],
                                    "candidates": [list(x) for x in pairs]})
        else:
            missing.append(k)
    for k in cand:
        if k not in DF.DEFAULTS and not (k.endswith(".rows_sg") and f"{k[:-len('.rows_sg')]}.rows" in DF.DEFAULTS):
            unknown.append(k)
    return {"fields": len(fields), "missing": missing, "default_not_a_candidate": not_default, "unknown_keys": unknown,
            "ok": not missing and not not_default and not unknown}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=15)
    a = ap.parse_args()
    t0 = time.time()
    # fix round 6 part B1 (CheckA2 CK2-1, M6-52 (b)): the header's judging_env, taken at start
    hdr = TC.judging_env()
    res = {"py": scan_py(), "templates": scan_templates(), "candidates": part_candidates(), **hdr}
    try:
        res["runtime"] = part_runtime()
    except Exception as e:  # noqa: BLE001
        res["runtime"] = {"ok": False, "error": PT.scrub(repr(e))[:600]}   # scrubbed before the cut
    ex, sha = gate_excerpts()
    res["gate_excerpt_sha256"] = sha
    res["gate_excerpt_literals_skipped"] = True
    needs = []
    for nm, fn in (("generated", lambda: part_generated(a.n, a.seed, ex)), ("sensitivity", lambda: part_sensitivity(ex))):
        try:
            res[nm] = fn()
        except API.ApiMissing as e:
            res[nm] = {"needs-impl": str(e)}
            needs.append(nm)
        except Exception as e:  # noqa: BLE001
            res[nm] = {"error": PT.scrub(repr(e))[:800], "ok": False}
    ok_static = (not res["py"]["violations"] and not res["templates"]["violations"] and res["candidates"]["ok"]
                 and res["runtime"].get("ok", False))
    ok_dyn = all(res[k].get("ok", False) for k in ("generated", "sensitivity") if k not in needs)
    res["pass"] = bool(ok_static and ok_dyn and not needs)
    res["needs_impl"] = needs
    res["seconds"] = round(time.time() - t0, 1)
    PT.write_json(os.path.join(TC.OUT, "t15_metal_lint.json"), res, default=str)   # scrubbed
    short = {"py_files": len(res["py"]["files"]), "py_violations": len(res["py"]["violations"]),
             "template_files": len(res["templates"]["files"]), "template_violations": len(res["templates"]["violations"]),
             "generated": {k: (v if not isinstance(v, list) else len(v)) for k, v in res["generated"].items()},
             "sensitivity": {k: v for k, v in res["sensitivity"].items() if k not in ("hw_constants", "errors")},
             "candidates": res["candidates"], "runtime": res["runtime"], "needs_impl": needs, "pass": res["pass"]}
    print(json.dumps(short, indent=1, default=str))
    if not ok_static or not ok_dyn:
        return 1
    return 3 if needs else 0


if __name__ == "__main__":
    sys.exit(main())
