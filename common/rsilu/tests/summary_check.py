"""Checks the summary step of run_all.sh (its python heredoc) on fake output folders in ../tmp, and run_all.sh itself on a fake
test folder whose tests are stubs; runs no real test, a few seconds.
Summary step: each scenario must give the expected exit status (this_run_passed): all pass; a test wrote passed=false; a test run now
left only an old output file ("stale": it died before writing) or none ("no output"), or a cut-short one ("unreadable output"); a
test exited non-zero after writing passed=true (it crashed at the end); without MPS an old failed MPS result does not count; with
ONLY=rsilu / ONLY=qsilu old or missing results of the other function do not count; skipped parts (skip records listed in
"skippedParts", also nested) do not fail the run and appear in "skipped" with their reason, as do the MPS tests not run and the
benchmarks.
Whole script (a copy of run_all.sh next to stubs that write their output file and exit as told, and a copy of
common/tests/lib/portable.py; SKIP_BENCH=1, no MPS): every test step that exits 1 with passed=false, crashes without writing its
output, or crashes after writing passed=true must still end in "summary written, exit 1" (and all passing in exit 0); SKIP_MPS=1
names its reason.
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
LIB = os.path.join(HERE, "..", "..", "tests", "lib")  # portable.py (skip reasons, scrubbed writes)
sys.path.insert(0, LIB)
import portable as PT  # noqa: E402
R = ("literals", "parity", "js_global", "accuracy", "torch_cpu", "torch_mps", "compile")
NAMES = R + tuple("q_" + f for f in R)
# the test steps of run_all.sh: file -> the output it writes
STEPS = {"check_literals.py": "literals", "run_parity.sh": "parity", "js_global_check.js": "js_global", "accuracy.py": "accuracy",
         "test_torch_cpu.py": "torch_cpu", "test_torch_mps.py": "torch_mps", "test_compile.py": "compile"}
STEPS.update({"q_" + k: "q_" + v for k, v in STEPS.items()})
STUB = '''import json, os, sys
def main(name):  # what the test of this name does, from $STUBS: pass (default), fail, crash (no output), crash_after (passed, exit 3)
    mode = json.loads(os.environ.get("STUBS", "{}")).get(name, "pass")
    if mode == "crash":
        sys.exit(3)
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"), exist_ok=True)
    json.dump({"passed": mode != "fail"}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", name + ".json"), "w"))
    sys.exit({"pass": 0, "fail": 1, "crash_after": 3}[mode])
if __name__ == "__main__":
    main(sys.argv[1])
'''


def scenario(tmp, code, only, mps, files, exits=""):
    """files: name -> (passed, age) or (passed, age, more fields) with age "new" (written by this run) or "old" (an hour before
    it), or name -> "torn" (a cut-short file, written by this run); absent = no file. exits: run_all.sh's FAILED ("name=status ...").
    Without MPS the reason is "no MPS device"; the benchmarks are skipped (SKIP_BENCH)."""
    o = tempfile.mkdtemp(dir=tmp)
    start = int(time.time())
    for f, v in files.items():
        p = os.path.join(o, f + ".json")
        if v == "torn":
            open(p, "w").write('{"passed": tr')
            continue
        passed, age = v[:2]
        json.dump(dict({"passed": passed}, **(v[2] if len(v) > 2 else {})), open(p, "w"))
        t = start if age == "new" else start - 3600
        os.utime(p, (t, t))
    r = subprocess.run([sys.executable, "-B", "-", o, only, str(start), "1" if mps else "0", exits, "" if mps else "noMps",
                        "skipBench", LIB], input=code, text=True, capture_output=True)
    s = json.load(open(os.path.join(o, "summary.json"))) if os.path.exists(os.path.join(o, "summary.json")) else {}
    return r.returncode, s


def runner(tmp, script, stubs, env_more=None):
    """runs a copy of run_all.sh in a fresh fake component folder whose tests are stubs (next to it, ../tests/lib holds a copy of
    portable.py, as in the repository); returns (exit status, summary or None)."""
    top = tempfile.mkdtemp(dir=tmp)
    t = os.path.join(top, "rsilu", "tests")
    os.makedirs(t)
    os.makedirs(os.path.join(top, "tests", "lib"))
    shutil.copy(os.path.join(LIB, "portable.py"), os.path.join(top, "tests", "lib", "portable.py"))
    shutil.copy(script, os.path.join(t, "run_all.sh"))
    open(os.path.join(t, "stub.py"), "w").write(STUB)
    py = os.path.join(t, "py")  # answers run_all.sh's MPS probe (no MPS) without torch; anything else runs this python
    open(py, "w").write('#!/bin/bash\nif [ "$1" = -c ]; then echo 0; exit 0; fi\nexec %s "$@"\n' % sys.executable)
    for f, name in STEPS.items():
        p = os.path.join(t, f)
        if f.endswith(".py"):
            open(p, "w").write("import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport stub\nstub.main(%r)\n" % name)
        elif f.endswith(".js"):
            open(p, "w").write("const r = require('child_process').spawnSync(process.env.PY, ['-B', __dirname + '/stub.py', %s], "
                               "{ stdio: 'inherit' });\nprocess.exitCode = r.status;\n" % json.dumps(name))
        else:
            open(p, "w").write('#!/bin/bash\nexec "${PY}" -B "$(dirname "$0")/stub.py" %s\n' % name)
    for p in (py, os.path.join(t, "run_parity.sh"), os.path.join(t, "q_run_parity.sh")):
        os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
    env = dict(os.environ, PY=py, SKIP_BENCH="1", STUBS=json.dumps(stubs))
    for k in ("ONLY", "SKIP_MPS"):
        env.pop(k, None)
    env.update(env_more or {})
    r = subprocess.run(["bash", os.path.join(t, "run_all.sh")], env=env, capture_output=True, text=True)
    p = os.path.join(t, "out", "summary.json")
    return r.returncode, (json.load(open(p)) if os.path.exists(p) else None)


def main():
    script = sys.argv[sys.argv.index("--runner") + 1] if "--runner" in sys.argv else os.path.join(HERE, "run_all.sh")
    code = re.search(r"<<'PYEOF'\n(.*?\n)PYEOF\n", open(script, encoding="utf-8").read(), re.S).group(1)
    tmp = os.path.join(HERE, "..", "tmp")
    os.makedirs(tmp, exist_ok=True)
    new = {f: (True, "new") for f in NAMES}
    old_mps = dict(new, torch_mps=(False, "old"), q_torch_mps=(True, "old"))
    skip_w = PT.part_skipped(PT.REASONS["wizard"], ["$WIZARD_ROOT/runs/v5-tfm-full/ratglu02/lib/rq_gate.py"])
    skip_m = PT.part_skipped(PT.REASONS["skipMps"], [])
    cases = {  # name: (ONLY, MPS, files, FAILED, expected exit status, (name, expected value) or None)
        "all_pass": ("", True, new, "", 0, None),
        "failed": ("", True, dict(new, q_parity=(False, "new")), "q_parity=1", 1, ("q_parity", False)),
        "stale": ("", True, dict(new, accuracy=(True, "old")), "", 1, ("accuracy", "stale (not written by this run)")),
        "no_output": ("", True, {f: v for f, v in new.items() if f != "q_accuracy"}, "q_accuracy=3", 1, ("q_accuracy", "no output")),
        "torn_output": ("", True, dict(new, compile="torn"), "compile=3", 1, ("compile", "unreadable output")),
        "exit_after_pass": ("", True, new, "js_global=3", 1, ("js_global", "exit 3 (its output says passed)")),
        "stale_mps": ("", True, dict(new, torch_mps=(True, "old")), "", 1, ("torch_mps", "stale (not written by this run)")),
        "no_mps_old_mps": ("", False, old_mps, "", 0, ("torch_mps", False)),
        "no_mps_missing_mps": ("", False, {f: v for f, v in new.items() if not f.endswith("torch_mps")}, "", 0, ("torch_mps", "not run")),
        "only_rsilu": ("rsilu", True, dict(new, **{f: (False, "old") for f in NAMES if f.startswith("q_")}), "", 0, ("q_literals", False)),
        "only_rsilu_q_missing": ("rsilu", True, {f: v for f, v in new.items() if not f.startswith("q_")}, "", 0, ("q_literals", "not run")),
        "only_rsilu_stale": ("rsilu", True, dict(new, compile=(True, "old")), "", 1, ("compile", "stale (not written by this run)")),
        "only_qsilu": ("qsilu", True, dict(new, literals=(False, "old")), "", 0, ("literals", False)),
        "only_qsilu_stale": ("qsilu", True, dict(new, q_compile=(True, "old")), "", 1, ("q_compile", "stale (not written by this run)")),
        "skipped_parts": ("", True, dict(new, q_literals=(True, "new", {"training_source_rq_gate": skip_w, "skippedParts": ["training_source_rq_gate"]}),
                                         compile=(True, "new", {"mps_metal": skip_m, "compiled_zero": {"passed": True, "mps_naive": skip_m},
                                                                "skippedParts": ["mps_metal", "compiled_zero.mps_naive"]})), "", 0,
                          ("skipped", {"compile.mps_metal": "SKIP_MPS", "compile.compiled_zero.mps_naive": "SKIP_MPS",
                                       "q_literals.training_source_rq_gate": "WIZARD_ROOT not set", "benchmarks": "SKIP_BENCH"})),
        "skipped_part_without_record": ("", True, dict(new, compile=(True, "new", {"skippedParts": ["mps_auto"]})), "", 0,
                                        ("skipped", {"compile.mps_auto": "unknown (no skip record)", "benchmarks": "SKIP_BENCH"})),
        "skipped_parts_old_output": ("", True, dict(new, q_literals=(True, "old", {"training_source_rq_gate": skip_w,
                                                                                    "skippedParts": ["training_source_rq_gate"]})),
                                     "", 1, ("skipped", {"benchmarks": "SKIP_BENCH"})),
        "no_mps_skipped": ("", False, {f: v for f, v in new.items() if not f.endswith("torch_mps")}, "", 0,
                           ("skipped", {"torch_mps": "no MPS device", "q_torch_mps": "no MPS device", "benchmarks": "SKIP_BENCH"})),
        "only_qsilu_no_mps_skipped": ("qsilu", False, new, "", 0, ("skipped", {"q_torch_mps": "no MPS device", "benchmarks": "SKIP_BENCH"})),
    }
    # the whole script with stub tests: name -> (stubs, expected exit status, (name, expected value) or None, more environment)
    runs = {
        "run_all_pass": ({}, 0, ("skipped", {"torch_mps": "no MPS device", "q_torch_mps": "no MPS device", "benchmarks": "SKIP_BENCH"}), None),
        "run_fail_exit_1": ({"literals": "fail"}, 1, ("literals", False), None),
        "run_crash_no_output": ({"parity": "crash"}, 1, ("parity", "no output"), None),
        "run_crash_after_pass": ({"q_torch_cpu": "crash_after"}, 1, ("q_torch_cpu", "exit 3 (its output says passed)"), None),
        "run_skip_mps": ({}, 0, ("skipped", {"torch_mps": "SKIP_MPS", "q_torch_mps": "SKIP_MPS", "benchmarks": "SKIP_BENCH"}), {"SKIP_MPS": "1"}),
    }
    with tempfile.TemporaryDirectory(dir=tmp) as t:
        res = {}
        for k, (only, mps, files, exits, rc, val) in cases.items():
            got_rc, s = scenario(t, code, only, mps, files, exits)
            ok = got_rc == rc and s.get("this_run_passed") is (rc == 0) and (val is None or s.get(val[0]) == val[1])
            res[k] = True if ok else {"exit": got_rc, "this_run_passed": s.get("this_run_passed"), "value": val and s.get(val[0])}
        for k, (stubs, rc, val, env_more) in runs.items():
            got_rc, s = runner(t, script, stubs, env_more)
            ok = got_rc == rc and s is not None and s.get("this_run_passed") is (rc == 0) and (val is None or s.get(val[0]) == val[1])
            res[k] = True if ok else {"exit": got_rc, "summary": s is not None, "value": val and s and s.get(val[0])}
    res["pass"] = all(v is True for v in res.values())
    print(json.dumps(res))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
