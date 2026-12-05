"""Checks the summary step of run_all.sh (its python heredoc) on fake output folders in tmp/, and run_all.sh itself on a fake test
folder whose tests are stubs; runs no real test, a few seconds.
Summary step: each scenario must give the expected exit status and all_passed: all pass; a test wrote passed=false; a test of this
run left only an old output file ("stale": it died before writing), a cut-short one ("unreadable output") or none ("not run"); a
test exited non-zero after writing passed=true (it crashed at the end); ONLY_FASTEXPF=1 with kept crexp results that pass / that
fail, and with a stale fastexpf result; run_bench.py exited non-zero (a required input is missing: key bench_c).
Skips (exit 0, all_passed true, listed under "skipped" as skip records): a fdlibm column that a benchmark of this run recorded as
skipped (one of an older run is not listed), the benchmarks with SKIP_BENCH=1.
Whole script (a copy of run_all.sh next to stubs that write their output file and exit as told, a stub clang on PATH; SKIP_BENCH=1):
every test step that exits 1 with passed=false, crashes without writing its output, or crashes after writing passed=true must still
end in "summary written, exit 1", and a crash that makes a later step that is not a test fail (fastexpf_sweep builds the
fastexpf_check that the dumps run) in "summary written, exit status not 0"; all passing in exit 0.
Prints one JSON line; exit status 0 only if every scenario is as expected.
Usage: python -B tests/summary_check.py [--runner path/to/run_all.sh]   (default: the run_all.sh next to this file)"""
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ("generated", "parity", "js_global", "nan_controls", "hard_cases", "fast_error", "fast_error_search", "fastexpf_generated",
         "fastexpf_sweep", "fastexpf_fma", "fastexpf_js", "fastexpf_js_all", "fastexpf_pyref", "fastexpf_parity")
# the steps of run_all.sh: file -> the output it writes (None: no output, a step that is not a test)
STEPS = {"check_generated.py": "generated", "gen_inputs.py": None, "refs.py": None, "run_parity.py": "parity",
         "js_global_check.js": "js_global", "nan_controls.py": "nan_controls", "hard_cases.py": "hard_cases", "fast_err.py": "fast_error",
         "fast_err_search.py": "fast_error_search", "fastexpf_check_generated.py": "fastexpf_generated", "fastexpf_sweep.py": "fastexpf_sweep",
         "fastexpf_js_check.js": "fastexpf_js", "fastexpf_js_all.js": "fastexpf_js_all", "fastexpf_pyref.py": "fastexpf_pyref",
         "fastexpf_parity.py": "fastexpf_parity"}
# the benchmarks (no verdict) that SKIP_BENCH=1 leaves out: those of crexp (not run with ONLY_FASTEXPF=1) and those of fastexpf
BENCH = ["bench_c", "accurate_rate", "other_exp", "bench_gate", "bench_js"]
FBENCH = ["fastexpf_bench_c", "fastexpf_bench_js"]
STUB = '''import json, os, sys
T = os.path.dirname(os.path.abspath(__file__))
def main(name, stdout=False):  # what the test of this name does, from $STUBS: pass (default), fail, crash (no output), crash_after
    mode = json.loads(os.environ.get("STUBS", "{}")).get(name, "pass")
    if mode == "crash":
        sys.exit(3)
    if name == "fastexpf_sweep":  # the real one builds build/fastexpf_check, which the dumps of run_all.sh run
        p = os.path.join(T, "build", "fastexpf_check")
        open(p, "w").write("#!/bin/bash\\nexit 0\\n")
        os.chmod(p, 0o755)
    if name:
        d = json.dumps({"passed": mode != "fail"})
        if stdout:
            print(d)
        else:
            os.makedirs(os.path.join(T, "out"), exist_ok=True)
            open(os.path.join(T, "out", name + ".json"), "w").write(d)
    sys.exit({"pass": 0, "fail": 1, "crash_after": 3}[mode])
if __name__ == "__main__":
    main(sys.argv[1], "--stdout" in sys.argv)
'''
# clang on PATH for the fake folder: writes a stub executable at -o (fastexpf_fma_check prints its result; the others do nothing)
CLANG = '''#!/bin/bash
o=""; while [ $# -gt 0 ]; do if [ "$1" = -o ]; then o="$2"; shift; fi; shift; done
if [ "$(basename "$o")" = fastexpf_fma_check ]; then
  printf '#!/bin/bash\\nexec "${PY}" -B %s/stub.py fastexpf_fma --stdout\\n' "$(dirname "$(dirname "$o")")" > "$o"
else
  printf '#!/bin/bash\\nexit 0\\n' > "$o"
fi
chmod +x "$o"
'''


def scenario(tmp, code, only, files, exits="", extra=None, skip_bench=False):
    """files: name -> (passed, age) with age "new" (written by this run) or "old" (an hour before it), or name -> "torn" (a cut-short
    file, written by this run); absent = no file. exits: run_all.sh's FAILED ("name=status ..."). extra: name -> (content, age), other
    output files (the benchmarks). skip_bench: SKIP_BENCH=1 (else unset)."""
    o = tempfile.mkdtemp(dir=tmp)
    start = int(time.time())
    for f, v in list(files.items()) + list((extra or {}).items()):
        p = os.path.join(o, f + ".json")
        if v == "torn":
            open(p, "w").write('{"passed": tr')
            continue
        content, age = (v[0], v[1]) if f in (extra or {}) else ({"passed": v[0]}, v[1])
        json.dump(content, open(p, "w"))
        t = start if age == "new" else start - 3600
        os.utime(p, (t, t))
    env = dict(os.environ)
    env.pop("SKIP_BENCH", None)
    if skip_bench:
        env["SKIP_BENCH"] = "1"
    r = subprocess.run([sys.executable, "-B", "-", o, "1" if only else "0", str(start), exits], input=code, text=True, capture_output=True,
                       env=env)
    s = json.load(open(os.path.join(o, "summary.json"))) if os.path.exists(os.path.join(o, "summary.json")) else {}
    return r.returncode, s


def runner(tmp, script, stubs):
    """runs a copy of run_all.sh in a fresh fake exp folder whose tests are stubs; returns (exit status, summary or None)."""
    root = tempfile.mkdtemp(dir=tmp)
    t, b = os.path.join(root, "tests"), os.path.join(root, "bin")
    os.makedirs(t)
    os.makedirs(b)
    shutil.copy(script, os.path.join(t, "run_all.sh"))
    open(os.path.join(t, "stub.py"), "w").write(STUB)
    open(os.path.join(b, "clang"), "w").write(CLANG)
    os.chmod(os.path.join(b, "clang"), 0o755)
    for f, name in STEPS.items():
        p = os.path.join(t, f)
        if f.endswith(".py"):
            open(p, "w").write("import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport stub\nstub.main(%r)\n" % name)
        else:
            open(p, "w").write("const r = require('child_process').spawnSync(process.env.PY, ['-B', __dirname + '/stub.py', %s], "
                               "{ stdio: 'inherit' });\nprocess.exitCode = r.status;\n" % json.dumps(name))
    env = dict(os.environ, PY=sys.executable, SKIP_BENCH="1", STUBS=json.dumps(stubs), THREADS="1", PATH=b + os.pathsep + os.environ["PATH"])
    env.pop("ONLY_FASTEXPF", None)
    r = subprocess.run(["bash", os.path.join(t, "run_all.sh")], env=env, capture_output=True, text=True)
    p = os.path.join(t, "out", "summary.json")
    return r.returncode, (json.load(open(p)) if os.path.exists(p) else None)


def main():
    script = sys.argv[sys.argv.index("--runner") + 1] if "--runner" in sys.argv else os.path.join(HERE, "run_all.sh")
    code = re.search(r"<<'PYEOF'\n(.*?\n)PYEOF\n", open(script, encoding="utf-8").read(), re.S).group(1)
    tmp = os.path.join(HERE, "..", "tmp")
    os.makedirs(tmp, exist_ok=True)
    new = {f: (True, "new") for f in NAMES}
    kept = {f: ((True, "old") if not f.startswith("fastexpf") else (True, "new")) for f in NAMES}
    cases = {  # name: (only, files, FAILED, expected exit status, expected all_passed, (name, expected value) or None)
        "all_pass": (False, new, "", 0, True, None),
        "failed": (False, dict(new, fastexpf_js_all=(False, "new")), "fastexpf_js_all=1", 1, False, ("fastexpf_js_all", False)),
        "stale": (False, dict(new, fastexpf_pyref=(True, "old")), "", 1, False, ("fastexpf_pyref", "stale (not written by this run)")),
        "missing": (False, {f: v for f, v in new.items() if f != "nan_controls"}, "nan_controls=3", 1, False, ("nan_controls", "not run")),
        "torn_output": (False, dict(new, fastexpf_fma="torn"), "fastexpf_fma=3", 1, False, ("fastexpf_fma", "unreadable output")),
        "exit_after_pass": (False, new, "hard_cases=3", 1, False, ("hard_cases", "exit 3 (its output says passed)")),
        "bench_failed": (False, new, "bench_c=1", 1, False, ("bench_c", "exit 1 (run_bench.py: see its error above)")),
        "only_kept_pass": (True, kept, "", 0, True, ("generated", "kept (not rerun): passed=True")),
        "only_kept_fail": (True, dict(kept, generated=(False, "old")), "", 1, False, ("generated", "kept (not rerun): passed=False")),
        "only_stale": (True, dict(kept, fastexpf_parity=(True, "old")), "", 1, False, ("fastexpf_parity", "stale (not written by this run)")),
    }
    # what the summary lists as skipped (never a failure; skip records): a part that a benchmark of this run recorded as skipped (the
    # fdlibm column without WIZARD_ROOT; not one of an older run), and with SKIP_BENCH=1 the benchmarks (ONLY_FASTEXPF=1: the fastexpf ones)
    fd = {"fdlibm_port": {"skipped": "WIZARD_ROOT not set", "needs": ["$WIZARD_ROOT/runs/native-fwd/src/fdlibm_exp.h"], "pass": None},
          "skippedParts": ["fdlibm_port"]}
    skips = {  # name: (only, files, extra files, SKIP_BENCH, expected "skipped": key -> reason)
        "skip_nothing": (False, new, {"bench_c": ({"skippedParts": []}, "new")}, False, {}),
        "skip_fdlibm": (False, new, {"bench_c": (fd, "new"), "other_exp": (fd, "new")}, False,
                        {"bench_c.fdlibm_port": "WIZARD_ROOT not set", "other_exp.fdlibm_port": "WIZARD_ROOT not set"}),
        "skip_fdlibm_older_run": (False, new, {"bench_c": (fd, "old")}, False, {}),
        "skip_bench": (False, new, {}, True, {f: "SKIP_BENCH" for f in BENCH + FBENCH}),
        "skip_bench_only_fastexpf": (True, kept, {}, True, {f: "SKIP_BENCH" for f in FBENCH}),
    }
    # the whole script with stub tests: name -> (stubs, expected exit status (None: not 0), (name, expected value) or None)
    runs = {
        "run_all_pass": ({}, 0, ("skippedParts", BENCH + FBENCH)),  # SKIP_BENCH=1
        "run_fail_exit_1": ({"hard_cases": "fail"}, 1, ("hard_cases", False)),
        "run_crash_no_output": ({"parity": "crash"}, 1, ("parity", "not run")),
        "run_crash_after_pass": ({"fastexpf_pyref": "crash_after"}, 1, ("fastexpf_pyref", "exit 3 (its output says passed)")),
        "run_crash_cut_output": ({"fastexpf_fma": "crash"}, 1, ("fastexpf_fma", "unreadable output")),
        "run_crash_stops_script": ({"fastexpf_sweep": "crash"}, None, ("fastexpf_js", "not run")),
    }
    with tempfile.TemporaryDirectory(dir=tmp) as t:
        res = {}
        for k, (only, files, exits, rc, ap, val) in cases.items():
            got_rc, s = scenario(t, code, only, files, exits)
            ok = got_rc == rc and s.get("all_passed") is ap and (val is None or s.get(val[0]) == val[1])
            res[k] = {"ok": ok, "exit": got_rc, "all_passed": s.get("all_passed")} if not ok else True
        for k, (only, files, extra, sb, want) in skips.items():
            got_rc, s = scenario(t, code, only, files, extra=extra, skip_bench=sb)
            sk = s.get("skipped") or {}
            ok = got_rc == 0 and s.get("all_passed") is True and s.get("skippedParts") == list(want) and \
                all(isinstance(v, dict) and v.get("pass", 0) is None and isinstance(v.get("needs"), list) for v in sk.values()) and \
                {n: v.get("skipped") for n, v in sk.items()} == want
            res[k] = True if ok else {"exit": got_rc, "all_passed": s.get("all_passed"), "skipped": sk}
        for k, (stubs, rc, val) in runs.items():
            got_rc, s = runner(t, script, stubs)
            ok = ((got_rc == rc) if rc is not None else got_rc != 0) and s is not None and s.get("all_passed") is (rc == 0) and \
                (val is None or s.get(val[0]) == val[1])
            res[k] = True if ok else {"exit": got_rc, "summary": s is not None, "value": val and s and s.get(val[0])}
    res["pass"] = all(v is True for v in res.values())
    print(json.dumps(res))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
