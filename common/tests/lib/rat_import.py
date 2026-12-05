"""Read-only import of the rational-gate A/B training code (runs/v5-tfm-full/ratglu/lib or ratglu02/lib) for t4g_ratglu.py.

The trees' gate modules (rt_gate.py / rq_gate.py) set TMPDIR to <tree>/tmp at import and call tempfile.gettempdir(), which creates
and deletes a probe file there (a write into runs/). Here gettempdir is replaced by a function that only returns TMPDIR while the
modules load, then TMPDIR, tempfile.tempdir and gettempdir are restored. The trees' os.makedirs(<tree>/tmp/inductor, exist_ok=True)
writes nothing when the directory exists; boot() refuses (returns None) when it does not. Nothing is compiled: callers use the
eager gate functions (GATE_EAGER / set_mode("eager")), so the inductor cache is never touched. No bytecode (sys.dont_write_bytecode).
"""
import os
import sys
import tempfile

sys.dont_write_bytecode = True
TREES = {"ratglu": ("rt_boot", "rt_gate"), "ratglu02": ("rq_boot", "rq_gate")}


def boot(root, tree):
    """-> (boot module, gate module) of the tree, its isolation finder installed; None if the tree or its tmp/inductor is missing."""
    lib = os.path.join(root, "runs", "v5-tfm-full", tree, "lib")
    if not os.path.isdir(os.path.join(root, "runs", "v5-tfm-full", tree, "tmp", "inductor")) or not os.path.isdir(lib):
        return None
    import torch  # noqa: F401  (loaded before TMPDIR is redirected)
    bname, gname = TREES[tree]
    sys.path.insert(0, lib)
    saved = (os.environ.get("TMPDIR"), tempfile.tempdir, tempfile.gettempdir)
    tempfile.gettempdir = lambda: os.environ["TMPDIR"]
    try:
        b = __import__(bname)
        b.boot()
        g = __import__(gname)
    finally:
        tempfile.gettempdir = saved[2]
        if saved[0] is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = saved[0]
        tempfile.tempdir = saved[1]
    g.set_mode("eager")
    return b, g
