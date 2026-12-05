"""T19 site lint (step 4 part 4b, B5; runs/metal-tfm/step4/decisions.md S4-3 B5, S4-9 (6); design_4b.md item 3.3). CPU only,
stdlib only (ast, json, os, hashlib): nothing is imported from the files it reads except common/tests/lib/portable.py (stdlib
only; since 2026-12-04 it writes the result with machine paths scrubbed), nothing is run.

Every construction site of a model -- a call of TfmModel / model_from_config (as a name, as a name bound to them by
`from nnx_tfm[.model] import TfmModel|model_from_config as X`, or as an attribute of anything) or of nnx_tfm's load (a name
bound by `from nnx_tfm[.model] import load [as X]`; X.load with X bound to nnx_tfm / nnx_tfm.model by an import, by
importlib.import_module or by `X = <helper>.nt`, or X an attribute chain that reaches them, such as C.nt or nnx_tfm.model)
-- in tests/*.py, tests/lib/*.py and tools/*.py of common/, infer/ and train/ (files sorted, not recursive) must either name block_backend (a keyword
block_backend, any value, None included; or TfmModel with 7 or more positional arguments) or stand on the list
train/tests/t19_sites.tsv, which was written whole before part 4b's edits (its sha256 is recorded outside the repository).
A site's key: (file relative to the repository, scope = the dotted names of the enclosing classes / functions or "<module>", callee,
ordinal = 1-based among the sites of that callee in that scope, in source order); the line is information only, so an edit
above a site does not move its key.
Wrappers: a site in a function f that forwards f's own **kwargs and does not name block_backend is a forwarding site; when the
list holds it with class "wrapper", every call of f is a site itself (callee "<module>.f"): f(...) in f's own file, A.f(...)
where A is bound by `import <f's module> as A`, g(...) where g is bound by `from <f's module> import f [as g]`; again for
wrappers of wrappers. A site with **X that is not such a forwarding site must be named or listed like any other. A
forwarding site that a file-level row covers is a wrapper too (its calls in other files must be named or listed).
References: TfmModel / model_from_config (or a name an import binds to them) used other than as the function of a call (a value, getattr(x, "TfmModel")) is a
finding of kind ref: it must be listed with class "ref" (its ordinal counts the refs of that name in that scope).
The list: "#" comment lines, one header line file/scope/callee/ordinal/line/class/reason (tab-separated), then one row per site
that does not name block_backend; classes cpu, mlp, wrapper, oldmodel, default, ref; the reason is required. A file-level row
(scope, callee, ordinal and line "*", class default) covers every unnamed site and every ref of its file (a test of the
default as a whole) and is allowed only for train/tests/t19_default.py and train/tests/t19_default_mps.py (S4-9 (6)); it never counts as
stale (its counts show whether the file is present).
Fails (exit 1) on: an unlisted site that does not name block_backend (UNLISTED); a row that matches no site (STALE) or matches
a site that names block_backend (LISTED BUT NAMED); a malformed row (MALFORMED: column count, class, empty reason, ordinal or
line, duplicate key, a file-level row elsewhere or of another class); a wrapper row on a site that forwards no **kwargs of its
function (WRAPPER NOT FORWARDING); a forwarding site listed with a class other than wrapper (FORWARDING NOT WRAPPER: its
callers would escape); an unlisted ref (UNLISTED REF). Never edits the list.
Usage: PY -B tests/t19_site_lint.py [--root DIR] [--list FILE] [--out FILE]; defaults: root = the repository that holds this
script, list = <root>/train/tests/t19_sites.tsv, out = <root>/common/tests/out/t19_site_lint.json. Exit 0 pass, 1 fail."""

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402

CALLEES = ("TfmModel", "model_from_config")
NT_MODS = ("nnx_tfm", "nnx_tfm.model")
CLASSES = ("cpu", "mlp", "wrapper", "oldmodel", "default", "ref")
FILE_ROW_FILES = ("train/tests/t19_default.py", "train/tests/t19_default_mps.py")
HEADER = ["file", "scope", "callee", "ordinal", "line", "class", "reason"]
DIRS = ("common/tests", "infer/tests", "train/tests", "common/tests/lib", "infer/tests/lib", "train/tests/lib", "common/tools", "infer/tools", "train/tools")


# ------------------------------------------------------------------------------------------------ AST
def aliases(tree):
    """Names bound to nnx_tfm / nnx_tfm.model (or to their load) in a file."""
    al = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name in NT_MODS:
                    al[a.asname or a.name] = a.name
                if a.asname is None and a.name.split(".")[0] == "nnx_tfm":   # `import nnx_tfm.model` binds the name nnx_tfm
                    al["nnx_tfm"] = "nnx_tfm"
        elif isinstance(n, ast.ImportFrom) and n.module:
            for a in n.names:
                full = n.module + "." + a.name
                if full in NT_MODS or n.module in NT_MODS:
                    al[a.asname or a.name] = full
        elif isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
            f = n.value.func
            if isinstance(f, ast.Attribute) and f.attr == "import_module" and n.value.args:
                a0 = n.value.args[0]
                if isinstance(a0, ast.Constant) and a0.value in NT_MODS:
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            al[t.id] = a0.value
        elif isinstance(n, ast.Assign):
            # X = C.nt  /  F, nt = C.F, C.nt  (a helper module's nnx_tfm, the project's alias "nt")
            pairs = []
            for t in n.targets:
                if isinstance(t, ast.Name):
                    pairs.append((t, n.value))
                elif isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple) and len(t.elts) == len(n.value.elts):
                    pairs.extend(zip(t.elts, n.value.elts))
            for t, v in pairs:
                if isinstance(t, ast.Name) and isinstance(v, ast.Attribute) and v.attr == "nt":
                    al[t.id] = "nnx_tfm"
    al.setdefault("nt", "nnx_tfm")
    return al


def resolve(node, al):
    """The dotted nnx_tfm name an expression stands for, or None: a name bound by an import (aliases()), X.nt (a helper
    module's nnx_tfm, the project's alias), or an attribute of such a name (nnx_tfm.model)."""
    if isinstance(node, ast.Name):
        return al.get(node.id)
    if isinstance(node, ast.Attribute):
        if node.attr == "nt":
            return "nnx_tfm"
        base = resolve(node.value, al)
        return base + "." + node.attr if base else None
    return None


def bound_callee(name, al, which):
    """The callee (one of which) that a name stands for when `from nnx_tfm[.model] import <callee> [as name]` binds it."""
    mod, _, last = al.get(name, "").rpartition(".")
    return last if mod in NT_MODS and last in which else None


def callee_of(call, al):
    f = call.func
    if isinstance(f, ast.Name):
        if f.id in CALLEES:
            return f.id
        return bound_callee(f.id, al, CALLEES + ("load",))
    if isinstance(f, ast.Attribute):
        if f.attr in CALLEES:
            return f.attr
        if f.attr == "load" and resolve(f.value, al) in NT_MODS:
            return "load"
    return None


def module_names(rel):
    """The names a test file is imported by (tests/ and tests/lib/ are on sys.path; tools/ likewise)."""
    stem = os.path.splitext(os.path.basename(rel))[0]
    names = {stem}
    if rel.startswith(("common/tests/lib/", "infer/tests/lib/", "train/tests/lib/")):
        names.add("lib." + stem)
    return names


class FileScan(ast.NodeVisitor):
    """One file: its direct sites, every call (for wrapper calls), its refs, its import bindings."""

    def __init__(self, rel, src, tree):
        self.rel, self.src, self.al = rel, src, aliases(tree)
        self.stack, self.count, self.rcount = [], {}, {}
        self.sites, self.calls, self.refs = [], [], []
        self.call_funcs = set()
        self.mod_alias = {}     # A -> module name   (import M as A / import M)
        self.from_alias = {}    # g -> (module, f)   (from M import f as g)
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    self.mod_alias[a.asname or a.name] = a.name
            elif isinstance(n, ast.ImportFrom) and n.module:
                for a in n.names:
                    self.from_alias[a.asname or a.name] = (n.module, a.name)

    def scope(self):
        return ".".join(s.name for s in self.stack) or "<module>"

    def func(self):
        return next((s for s in reversed(self.stack) if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))), None)

    def visit_FunctionDef(self, n):
        self.stack.append(n)
        self.generic_visit(n)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def _common(self, n):
        kws = [k.arg for k in n.keywords if k.arg]
        star = [ast.unparse(k.value) for k in n.keywords if k.arg is None]
        fn = self.func()
        own = fn.args.kwarg.arg if (fn is not None and fn.args.kwarg) else None
        forwarding = bool(own and own in star)
        text = " ".join((ast.get_source_segment(self.src, n) or "").split())[:160]
        return kws, star, fn, forwarding, text

    def visit_Call(self, n):
        c = callee_of(n, self.al)
        sc = self.scope()
        if c:
            self.call_funcs.add(id(n.func))
            k = (sc, c)
            self.count[k] = self.count.get(k, 0) + 1
            kws, star, fn, forwarding, text = self._common(n)
            named = "block_backend" in kws or (c == "TfmModel" and len(n.args) >= 7)
            self.sites.append({"file": self.rel, "line": n.lineno, "scope": sc, "callee": c, "ordinal": self.count[k],
                               "named": bool(named), "star": star, "forwarding": forwarding and not named,
                               "func": fn.name if fn is not None else None, "text": text, "kind": "site"})
        else:
            f = n.func
            # getattr(x, "TfmModel") is a reference
            if isinstance(f, ast.Name) and f.id == "getattr" and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) \
                    and n.args[1].value in CALLEES:
                self._ref(n, n.args[1].value)
            kws, star, fn, forwarding, text = self._common(n)
            self.calls.append({"node": n, "scope": sc, "kws": kws, "star": star, "forwarding": forwarding,
                               "func": fn.name if fn is not None else None, "text": text, "line": n.lineno,
                               "pos": len(n.args)})
        self.generic_visit(n)

    def _ref(self, n, name):
        sc = self.scope()
        k = (sc, name)
        self.rcount[k] = self.rcount.get(k, 0) + 1
        self.refs.append({"file": self.rel, "line": n.lineno, "scope": sc, "callee": name, "ordinal": self.rcount[k],
                          "text": " ".join((ast.get_source_segment(self.src, n) or "").split())[:160], "kind": "ref"})

    def visit_Name(self, n):
        name = n.id if n.id in CALLEES else bound_callee(n.id, self.al, CALLEES)
        if name and isinstance(n.ctx, ast.Load) and id(n) not in self.call_funcs:
            self._ref(n, name)

    def visit_Attribute(self, n):
        if n.attr in CALLEES and isinstance(n.ctx, ast.Load) and id(n) not in self.call_funcs:
            self._ref(n, n.attr)
        self.generic_visit(n)


def scan(root):
    scans, errors = [], []
    for d in DIRS:
        full = os.path.join(root, d)
        if not os.path.isdir(full):
            continue
        for f in sorted(os.listdir(full)):
            if not f.endswith(".py") or not os.path.isfile(os.path.join(full, f)):
                continue
            rel = d + "/" + f
            try:
                src = open(os.path.join(full, f), encoding="utf-8").read()
                tree = ast.parse(src, rel)
            except (OSError, SyntaxError, ValueError) as e:
                errors.append({"kind": "UNREADABLE", "file": rel, "error": PT.scrub(repr(e))[:300]})   # scrubbed before the cut
                continue
            fs = FileScan(rel, src, tree)
            fs.visit(tree)
            scans.append(fs)
    return scans, errors


def wrapper_calls(scans, wrappers, done):
    """Calls of the wrapper functions not yet expanded: {(file, func) of the wrapper: (module names)} -> new sites."""
    out = []
    for wfile, wfunc in sorted(set(wrappers) - done):
        mods = module_names(wfile)
        callee = os.path.splitext(os.path.basename(wfile))[0] + "." + wfunc
        for fs in scans:
            for c in fs.calls:
                f = c["node"].func
                hit = False
                if isinstance(f, ast.Name):
                    if fs.rel == wfile and f.id == wfunc and f.id not in fs.from_alias:
                        hit = True
                    elif f.id in fs.from_alias and fs.from_alias[f.id][0] in mods and fs.from_alias[f.id][1] == wfunc:
                        hit = True
                elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.attr == wfunc:
                    if fs.mod_alias.get(f.value.id) in mods:
                        hit = True
                if hit:
                    out.append((fs, c, callee))
    return out


# ------------------------------------------------------------------------------------------------ the list
def read_list(path):
    rows, fails = [], []
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    header_seen = False
    for i, ln in enumerate(lines, 1):
        if not ln.strip() or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if not header_seen:
            header_seen = True
            if cols != HEADER:
                fails.append({"kind": "MALFORMED", "list_line": i, "why": "header is not " + "/".join(HEADER)})
            continue
        if len(cols) != 7:
            fails.append({"kind": "MALFORMED", "list_line": i, "why": f"{len(cols)} columns, not 7"})
            continue
        r = dict(zip(HEADER, cols))
        r["list_line"] = i
        why = []
        file_row = r["scope"] == "*" or r["callee"] == "*" or r["ordinal"] == "*"
        if file_row:
            if not (r["scope"] == r["callee"] == r["ordinal"] == r["line"] == "*"):
                why.append("a file-level row needs scope, callee, ordinal and line '*'")
            if r["file"] not in FILE_ROW_FILES:
                why.append("a file-level row is allowed only for " + " and ".join(FILE_ROW_FILES))
            if r["class"] != "default":
                why.append("a file-level row has class default")
        else:
            if not re.fullmatch(r"[1-9][0-9]*", r["ordinal"]):
                why.append("ordinal is not a positive integer")
            if not re.fullmatch(r"[1-9][0-9]*", r["line"]):
                why.append("line is not a positive integer")
            if not (r["callee"] in CALLEES + ("load",) or re.fullmatch(r"[A-Za-z_][\w.]*\.[A-Za-z_]\w*", r["callee"])):
                why.append("unknown callee")
            if not r["scope"]:
                why.append("empty scope")
        if r["class"] not in CLASSES:
            why.append("unknown class")
        if not r["reason"].strip():
            why.append("empty reason")
        if not r["file"]:
            why.append("empty file")
        if why:
            fails.append({"kind": "MALFORMED", "list_line": i, "why": "; ".join(why)})
            continue
        r["file_row"] = file_row
        rows.append(r)
    if not header_seen:
        fails.append({"kind": "MALFORMED", "list_line": 0, "why": "no header line"})
    seen = {}
    for r in rows:
        k = (r["file"], r["scope"], r["callee"], r["ordinal"], r["class"] == "ref")
        if k in seen:
            fails.append({"kind": "MALFORMED", "list_line": r["list_line"], "why": f"duplicate key of list line {seen[k]}"})
        else:
            seen[k] = r["list_line"]
    return rows, fails


# ------------------------------------------------------------------------------------------------ the lint
def lint(root, list_path):
    scans, failures = scan(root)
    rows, lf = read_list(list_path)
    failures += lf
    key = lambda s: (s["file"], s["scope"], s["callee"], str(s["ordinal"]))  # noqa: E731
    site_rows = {(r["file"], r["scope"], r["callee"], r["ordinal"]): r for r in rows if not r["file_row"] and r["class"] != "ref"}
    ref_rows = {(r["file"], r["scope"], r["callee"], r["ordinal"]): r for r in rows if not r["file_row"] and r["class"] == "ref"}
    file_rows = {r["file"]: r for r in rows if r["file_row"]}
    sites = [s for fs in scans for s in fs.sites]
    refs = [s for fs in scans for s in fs.refs]
    # wrappers: forwarding sites the list holds with class "wrapper"; their calls become sites (again for wrappers of wrappers)
    done, wrappers = set(), set()
    pending = list(sites)
    while True:
        for s in pending:
            r = site_rows.get(key(s))
            if s["forwarding"] and s["func"] and ((r is not None and r["class"] == "wrapper")
                                                  or (r is None and s["file"] in file_rows)):
                wrappers.add((s["file"], s["func"]))
        new = wrapper_calls(scans, wrappers, done)
        done |= wrappers
        if not new:
            break
        pending = []
        cnt = {}
        for fs, c, callee in new:
            k = (fs.rel, c["scope"], callee)
            cnt[k] = cnt.get(k, 0) + 1
            s = {"file": fs.rel, "line": c["line"], "scope": c["scope"], "callee": callee, "ordinal": cnt[k],
                 "named": "block_backend" in c["kws"], "star": c["star"], "forwarding": c["forwarding"] and "block_backend" not in c["kws"],
                 "func": c["func"], "text": c["text"], "kind": "wrapper_call"}
            pending.append(s)
        sites += pending
    matched = set()
    out_sites = []
    for s in sites:
        r = site_rows.get(key(s))
        cls = None
        if r is not None:
            matched.add(key(s))
            if s["named"]:
                failures.append({"kind": "LISTED BUT NAMED", "file": s["file"], "line": s["line"], "scope": s["scope"],
                                 "callee": s["callee"], "ordinal": s["ordinal"], "list_line": r["list_line"]})
            else:
                cls = r["class"]
                if cls == "wrapper" and not s["forwarding"]:
                    failures.append({"kind": "WRAPPER NOT FORWARDING", "file": s["file"], "line": s["line"], "scope": s["scope"],
                                     "callee": s["callee"], "ordinal": s["ordinal"], "list_line": r["list_line"]})
                elif cls != "wrapper" and s["forwarding"]:
                    failures.append({"kind": "FORWARDING NOT WRAPPER", "file": s["file"], "line": s["line"], "scope": s["scope"],
                                     "callee": s["callee"], "ordinal": s["ordinal"], "list_line": r["list_line"]})
        elif not s["named"]:
            if s["file"] in file_rows:
                cls = "default"
            else:
                failures.append({"kind": "UNLISTED", "file": s["file"], "line": s["line"], "scope": s["scope"], "callee": s["callee"],
                                 "ordinal": s["ordinal"]})
        out_sites.append({"file": s["file"], "line": s["line"], "scope": s["scope"], "callee": s["callee"], "ordinal": s["ordinal"],
                          "named": s["named"], "star": s["star"], "class": cls, "kind": s["kind"]})
    for s in refs:
        r = ref_rows.get(key(s))
        cls = "ref" if r is not None else ("default" if s["file"] in file_rows else None)
        if cls is None:
            failures.append({"kind": "UNLISTED REF", "file": s["file"], "line": s["line"], "scope": s["scope"], "callee": s["callee"],
                             "ordinal": s["ordinal"]})
        elif r is not None:
            matched.add(("ref",) + key(s))
        out_sites.append({"file": s["file"], "line": s["line"], "scope": s["scope"], "callee": s["callee"], "ordinal": s["ordinal"],
                          "named": False, "star": [], "class": cls, "kind": "ref"})
    for k, r in sorted(site_rows.items()):
        if k not in matched:
            failures.append({"kind": "STALE", "list_line": r["list_line"], "row": [r[h] for h in HEADER[:6]]})
    for k, r in sorted(ref_rows.items()):
        if ("ref",) + k not in matched:
            failures.append({"kind": "STALE", "list_line": r["list_line"], "row": [r[h] for h in HEADER[:6]]})
    by_class = {}
    for s in out_sites:
        by_class[str(s["class"])] = by_class.get(str(s["class"]), 0) + 1
    counts = {"files": len(scans), "sites": sum(1 for s in out_sites if s["kind"] != "ref"),
              "named": sum(1 for s in out_sites if s["named"]), "wrapper_calls": sum(1 for s in out_sites if s["kind"] == "wrapper_call"),
              "refs": len(refs), "by_class": by_class, "list_rows": len(rows),
              "file_rows": {f: {"present": os.path.isfile(os.path.join(root, f)),
                                "unnamed_sites": sum(1 for s in out_sites if s["file"] == f and not s["named"] and s["kind"] != "ref"),
                                "refs": sum(1 for s in out_sites if s["file"] == f and s["kind"] == "ref")} for f in file_rows},
              "failures": {}}
    for f in failures:
        counts["failures"][f["kind"]] = counts["failures"].get(f["kind"], 0) + 1
    return out_sites, failures, counts


def main():
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=here)
    ap.add_argument("--list", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    lp = a.list or os.path.join(root, "train", "tests", "t19_sites.tsv")
    op = a.out or os.path.join(root, "common", "tests", "out", "t19_site_lint.json")
    t0 = time.time()
    sites, failures, counts = lint(root, lp)
    res = {"pass": not failures, "root": root, "list": lp, "list_sha256": hashlib.sha256(open(lp, "rb").read()).hexdigest(),
           "counts": counts, "failures": failures, "sites": sites, "seconds": round(time.time() - t0, 2)}
    PT.write_json(op, res)   # root and list become repository-relative (scrub at the write)
    print(json.dumps({"t19_site_lint": "pass" if res["pass"] else "FAIL", "sites": counts["sites"], "named": counts["named"],
                      "listed_rows": counts["list_rows"], "failures": counts["failures"]}))
    for f in failures:
        print(" ", f["kind"], json.dumps({k: v for k, v in f.items() if k != "kind"}), file=sys.stderr)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
