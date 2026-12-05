"""T4h (audit of 2026-12-03, row 1 "Wizard import"): the converter runs no program it was not told to trust. A .js net file is a
program (node's require runs it, and its exported function, with this process's rights): it is read only with trust_js=True
(CLI --trust-js; the node tool tools/dump-wizard-net.js itself needs --trust-js); any other name is refused and never run.
CPU only, no torch, no Wizard files: everything is written in tmp/t4h (removed when the test passes), about 2 seconds.
Files (each route gets its own copy and its own marker file; every program appends a line to the marker when it runs):
  evil.js      a program: top level appends "evil.js top", its exported function appends "evil.js call" and returns a valid MLP net
  upper.JSON, noext, payload.mjs, other.cjs   programs under names require would run as JS (an ESM one for .mjs)
  fake.node    not a library (require would dlopen a .node file)
  alias.js     a symbolic link named .js to noext (require would load the real file by its own extension)
  data.json    a valid MLP net as data (control: converts without the opt-in)
Routes, without the opt-in: convert_files, the CLI (exit status 2), the node tool alone, convert_checkpoint with evil.js as the
structure export (refused before the checkpoint is read): every program file refused (report ok False, refused True; the reason
names the opt-in), the marker never written, nothing written for a refused file; data.json converts. With the opt-in
(trust_js=True, --trust-js, the tool's --trust-js): evil.js converts and the marker holds exactly "evil.js top" and "evil.js call";
every other program name, alias.js included, is still refused and never run.
Usage: python -B tests/t4h_trust_js.py  -> ../common/tests/out/t4h_trust_js.json
"""

import base64
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "python"))
from nnx_tfm import wizard as W  # noqa: E402

TMP = os.path.join(ROOT, "tmp", "t4h")
OUT = os.path.join(HERE, "..", "..", "common", "tests", "out", "t4h_trust_js.json")
PROGRAMS = ["evil.js", "upper.JSON", "noext", "payload.mjs", "other.cjs", "fake.node", "alias.js"]
ALL = PROGRAMS + ["data.json"]
SPEC = {"dims": [2, 3, 1], "data": base64.b64encode(np.linspace(-1, 1, 13, dtype="<f4").tobytes()).decode()}


def make(route):
    """-> (src dir, marker path) with the files above; the marker does not exist yet."""
    d = os.path.join(TMP, route)
    src = os.path.join(d, "src")
    os.makedirs(src)
    mk = os.path.join(d, "marker.txt")
    m = json.dumps(mk)
    put = lambda name, text: open(os.path.join(src, name), "w").write(text)  # noqa: E731
    put("evil.js", f"const fs = require('fs');\nfs.appendFileSync({m}, 'evil.js top\\n');\n"
                   f"module.exports = function () {{ fs.appendFileSync({m}, 'evil.js call\\n'); return {json.dumps(SPEC)}; }};\n")
    for name in ("upper.JSON", "noext", "other.cjs"):
        put(name, f"require('fs').appendFileSync({m}, '{name} ran\\n');\nmodule.exports = {json.dumps(SPEC)};\n")
    put("payload.mjs", f"import {{ appendFileSync }} from 'node:fs';\nappendFileSync({m}, 'payload.mjs ran\\n');\nexport default {json.dumps(SPEC)};\n")
    put("fake.node", "not a library\n")
    os.symlink("noext", os.path.join(src, "alias.js"))
    put("data.json", json.dumps(SPEC))
    return src, mk


def marker(mk):
    return open(mk).read().splitlines() if os.path.exists(mk) else []


def by_name(rep):
    return {os.path.basename(r["file"]): r for r in rep}


def judge(rep, trusted, out_dir):
    """rep: name -> report dict. -> dict of checks."""
    want_ok = {"data.json", "evil.js"} if trusted else {"data.json"}
    c = {"okAsExpected": all(bool(rep[n].get("ok")) == (n in want_ok) for n in ALL),
         "refusedFlagged": all(rep[n].get("refused") is True for n in ALL if n not in want_ok),
         "reasonNamesOptIn": all(("trust_js=True" in rep[n].get("reason", "")) for n in ALL if n not in want_ok and n.endswith(".js") and n != "alias.js")}
    if out_dir is not None:  # nothing written for a refused file
        written = sorted(os.listdir(out_dir)) if os.path.exists(out_dir) else []
        c["onlyConvertedWritten"] = sorted(f for f in written if f.endswith(".json")) == sorted(rep[n]["name"] + ".json" for n in want_ok)
    return c


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    res = {"node": subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip(), "routes": {}}
    names = [n.replace(".", "-") for n in ALL]
    for trusted in (False, True):
        tag = "trusted" if trusted else "default"
        # convert_files
        src, mk = make("api-" + tag)
        od = os.path.join(TMP, "api-" + tag, "out")
        rep = by_name(W.convert_files([os.path.join(src, n) for n in ALL], od, at="none", names=names, trust_js=trusted))
        r = judge(rep, trusted, od)
        r["marker"] = marker(mk)
        res["routes"]["convert_files-" + tag] = r
        # CLI
        src, mk = make("cli-" + tag)
        od = os.path.join(TMP, "cli-" + tag, "out")
        rp = os.path.join(TMP, "cli-" + tag, "report.json")
        p = subprocess.run([sys.executable, "-B", "-m", "nnx_tfm.wizard"] + (["--trust-js"] if trusted else []) + ["--out", od, "--report", rp, "--at", "none"]
                           + [os.path.join(src, n) for n in ALL], cwd=os.path.join(ROOT, "python"), env=env, capture_output=True, text=True)
        rep = by_name(json.load(open(rp))) if os.path.exists(rp) else {}
        r = judge(rep, trusted, od) if rep else {"report": False}
        r.update(exit=p.returncode, exitAsExpected=p.returncode == 2, refusedLines=sum(ln.startswith("refused: ") for ln in p.stderr.splitlines()),
                 marker=marker(mk))
        r["refusedLinesAsExpected"] = r["refusedLines"] == len(PROGRAMS) - (1 if trusted else 0)
        res["routes"]["cli-" + tag] = r
        # the node tool alone
        src, mk = make("tool-" + tag)
        p = subprocess.run(["node", W.DUMP_JS] + (["--trust-js"] if trusted else []) + [os.path.join(src, n) for n in ALL], capture_output=True, text=True)
        lines = {os.path.basename(j["file"]): j for j in (json.loads(ln) for ln in p.stdout.splitlines() if ln)}
        want = {"data.json", "evil.js"} if trusted else {"data.json"}
        r = {"exit": p.returncode, "lines": len(lines),
             "specAsExpected": all(("spec" in lines.get(n, {})) == (n in want) for n in ALL),
             "refusedFlagged": all(lines.get(n, {}).get("refused") is True for n in ALL if n not in want),
             "marker": marker(mk)}
        r["ok"] = p.returncode == 0 and r["lines"] == len(ALL) and r["specAsExpected"] and r["refusedFlagged"]
        res["routes"]["tool-" + tag] = r
    # convert_checkpoint, no opt-in: the structure export evil.js is refused before the checkpoint (which does not exist) is read
    src, mk = make("checkpoint-default")
    a = W.convert_checkpoint(os.path.join(TMP, "checkpoint-default", "none.pt"), os.path.join(src, "evil.js"), os.path.join(TMP, "checkpoint-default", "out"), name="ck", at="none")
    res["routes"]["convert_checkpoint-default"] = {"ok": a["ok"], "refused": a.get("refused") is True, "reasonNamesOptIn": "trust_js=True" in a.get("reason", ""),
                                                  "marker": marker(mk)}
    # verdicts: without the opt-in the marker is never written; with it, exactly evil.js's two lines (never another program's)
    report_keys = {"convert_files": ("okAsExpected", "refusedFlagged", "reasonNamesOptIn", "onlyConvertedWritten"),
                   "cli": ("okAsExpected", "refusedFlagged", "reasonNamesOptIn", "onlyConvertedWritten", "exitAsExpected", "refusedLinesAsExpected"),
                   "tool": ("ok",), "convert_checkpoint": ("refused", "reasonNamesOptIn")}
    checks = {}
    for k, r in res["routes"].items():
        route, tag = k.rsplit("-", 1)
        checks[k] = {"marker": r["marker"] == (["evil.js top", "evil.js call"] if tag == "trusted" else []),
                     "report": all(r.get(x) is True for x in report_keys[route]) and (route != "convert_checkpoint" or r["ok"] is False)}
    res["checks"] = checks
    res["pass"] = all(c["marker"] and c["report"] for c in checks.values())
    PT.write_json(OUT, res)   # scrubbed: a report could name a path
    print(json.dumps({"pass": res["pass"], "checks": checks}))
    if res["pass"]:
        shutil.rmtree(TMP, ignore_errors=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
