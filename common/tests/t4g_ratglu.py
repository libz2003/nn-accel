"""T4g (DESIGN.md §8): the rational-gate A/B nets of runs/v5-tfm-full (read-only) through the converter (DESIGN.md §3.2).
  a. gates: the training gates (ratglu/lib rt_gate.py, ratglu02/lib rq_gate.py; GATE_EAGER in float32, the arithmetic training
     ran) vs tfm's float32 gates (model.py qswiglu_f32_exact / rswiglu_f32_exact = C = JS, T10 / T11) on ~1M pairs (a, c):
     0/2 == qswiglu and 2/5 == rswiglu bit for bit (both trees); 1/3 matches neither; 0/2 != rswiglu, 2/5 != qswiglu (controls).
     gate-seeds/lib/rq_gate.py (the RQ-s1 / RQ-s2 run): its gate code is the ratglu02 text (static check, no import).
  b. conversion: RT02 -> qswiglu, RT25 -> rswiglu, RT13 refused; checkpoints (tfm-best.pt + the run's export) give the export's
     binary and modelId; a '_orig_mod.'-prefixed state_dict too; a checkpoint whose results.json act differs from the export's gate
     is refused; without results.json, log.txt's first-line TFM_ACT is checked (RT02's checkpoint with a swiglu / ratglu02 / two-act /
     no-act log.txt: refused / accepted / refused / accepted, not cross-checked), and meta.converted.gateCheck records the check;
     26 broken "rat" objects / shapes are refused (a +-1 ulp, other form, op order, keys, 10**400, ...). gate-seeds: the dry-run
     export + checkpoint (must convert, same binary) and the live run's checkpoints (report only: they change while training).
  c. outputs on real positions (tests/lib/sg-inputs.js, SG-play's inputs): JS vs this library's PyTorch storage-point emulation
     (float64 + float32 storage points) <= 1e-6 (1 + |y|), with the count of outputs that are not bit-identical; JS vs the original
     training code in float64 (tests/lib/rat_orig.py) <= 1e-4 (1 + |y|). Negative controls: RT02 written as rswiglu and RT25 as
     qswiglu must fail the 1e-4 check against their own original forward.
  (C = JS with traces on the converted RT02 / RT25: t4b_c_wizard.js part f, and part b through the net list.)
Needs the Wizard project: without WIZARD_ROOT the whole test is skipped (skip record, exit 77; common/tests/lib/portable.py). With it
set, every input named here is required (missing = the part fails, naming the path), except the live gate-seeds checkpoints
(report only) and the watched folders of runsUntouched (only those present are watched; "dirs" counts them).
Usage: PYTHONDONTWRITEBYTECODE=1 python -B tests/t4g_ratglu.py -> tests/out/t4g_ratglu.json"""
import copy
import json
import os
import re
import shutil
import struct
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "..", "train", "python"))
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import io as IO  # noqa: E402
from nnx_tfm import model as M  # noqa: E402
from nnx_tfm import wizard as W  # noqa: E402

torch.set_grad_enabled(False)
torch.set_num_threads(2)
TMP = os.path.join(ROOT, "tmp", "t4g")
R = "runs/v5-tfm-full/"
RT02, RT25, RT13 = R + "ratglu02/nets/tfm-optB-RT02-play.json", R + "ratglu/nets/tfm-optB-RT25-play.json", R + "ratglu/nets/tfm-optB-RT13-play.json"
SGP = R + "swiglu/nets/tfm-optB-SG-play.json"
CK = {"rt02": (R + "ratglu02/RT02-play/tfm-best.pt", RT02), "rt25": (R + "ratglu/RT25-play/tfm-best.pt", RT25),
      "rt13": (R + "ratglu/RT13-play/tfm-best.pt", RT13), "sgplay": (R + "swiglu/SG-play/tfm-best.pt", SGP)}
GS = R + "gate-seeds/"
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
P = PT.need  # a required Wizard input (relative to WIZARD_ROOT) -> its absolute path; missing = PT.WizardError naming the path


def Q(rel):
    """An optional path under the Wizard root (the watched folders, the live gate-seeds checkpoints): no existence check."""
    return os.path.join(PT.wizard_root(), rel)


def err(y, r):
    return float(np.max(np.abs(y - r) / (1 + np.abs(r)))) if y.shape == r.shape else float("inf")


def bits_diff(x, y):
    """float32 arrays -> number of positions whose bits differ (two NaNs count as equal)."""
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    d = x.view(np.uint32) != y.view(np.uint32)
    return int(np.sum(d & ~(np.isnan(x) & np.isnan(y))))


def ulp(v, k):
    b = struct.unpack("<q", struct.pack("<d", v))[0]
    return struct.unpack("<d", struct.pack("<q", b + k))[0]


def watch():
    """mtimes of the read-only run directories the test reads (must not change; gate-seeds: only lib/, its run writes the rest)."""
    out = {}
    for d in ("ratglu", "ratglu/lib", "ratglu/tmp", "ratglu/tmp/inductor", "ratglu/nets", "ratglu/RT25-play", "ratglu/RT13-play", "ratglu02",
              "ratglu02/lib", "ratglu02/lib/__pycache__", "ratglu02/tmp", "ratglu02/tmp/inductor", "ratglu02/nets", "ratglu02/RT02-play",
              "swiglu/SG-play", "gate-seeds/lib"):
        f = Q(R + d)
        if os.path.isdir(f):
            out[d] = os.stat(f).st_mtime_ns
    return out


# ------------------------------------------------------------------ a. gates
def gate_pairs():
    rng = np.random.default_rng(20261105)
    bits = rng.integers(0, 2 ** 32, 300_000, dtype=np.uint64).astype(np.uint32).view(np.float32)
    spec = np.float32([0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1e6, -1e6, np.nextafter(np.float32(1e6), np.float32(2e6)), -2e6, 1e30, -1e30, 3.4e38, -3.4e38,
                       np.inf, -np.inf, np.nan, 1e-40, -1e-40, 1e-45, -1e-45, 1.17549435e-38, -1.17549435e-38, -1.0826, -5.62, 0.9673, -0.9673])
    a = np.concatenate([bits, (rng.standard_normal(400_000) * 4).astype(np.float32), (rng.standard_normal(200_000) * 40).astype(np.float32),
                        np.linspace(-30, 30, 100_001, dtype=np.float32), np.repeat(spec, 7)])
    c = (rng.standard_normal(a.size) * 2).astype(np.float32)
    c[: spec.size * 7 : 5] = 0.0
    c[-spec.size:] = np.float32(np.resize([0.0, -0.0, np.inf, 1.0, -3.0], spec.size))
    return np.stack([a, c], 1).astype(np.float32)


def part_a():
    res = {}
    os.makedirs(os.path.join(TMP, "gate"), exist_ok=True)
    pairs = gate_pairs()
    pf = os.path.join(TMP, "gate", "pairs.f32")
    pairs.tofile(pf)
    with np.errstate(invalid="ignore"):  # NaN inputs among the random bit patterns
        u = torch.from_numpy(pairs.astype(np.float64))
    M.qsilu_module()
    M.rsilu_module()
    tfm = {"qswiglu": M.qswiglu_f32_exact(u, 1).numpy().reshape(-1).astype(np.float32),
           "rswiglu": M.rswiglu_f32_exact(u, 1).numpy().reshape(-1).astype(np.float32)}
    res["pairs"] = int(pairs.shape[0])
    ok = True
    for tree in ("ratglu", "ratglu02"):
        od = os.path.join(TMP, "gate", tree)
        os.makedirs(od, exist_ok=True)
        st = os.path.join(od, "status.json")
        p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "lib", "rat_orig.py"), PT.wizard_root(), tree, "gate", pf, od, st], env=ENV,
                           capture_output=True, text=True)
        if p.returncode != 0:
            res[tree] = {"error": PT.scrub(p.stderr or p.stdout)[-600:]}  # scrubbed before the cut (a cut inside a path would hide it)
            ok = False
            continue
        s = json.load(open(st))
        r = {"forms": s["forms"], "compiledCalls": s["calls"]["compiled"], "bootCheck": s["bootCheck"]}
        for form in s["forms"]:
            y = np.fromfile(os.path.join(od, form.replace("/", "") + ".f32"), dtype="<f4")
            r[form] = {k: bits_diff(y, v) for k, v in tfm.items()}
        res[tree] = r
        ok &= r["compiledCalls"] == 0
        ok &= all(r[f]["qswiglu"] == 0 for f in s["forms"] if f == "0/2") and all(r[f]["rswiglu"] == 0 for f in s["forms"] if f == "2/5")
        ok &= all(r[f]["rswiglu"] > 0 for f in s["forms"] if f == "0/2") and all(r[f]["qswiglu"] > 0 for f in s["forms"] if f == "2/5")
        ok &= all(r[f]["qswiglu"] > 0 and r[f]["rswiglu"] > 0 for f in s["forms"] if f == "1/3")
        ok &= "2/5" in s["forms"] and (tree == "ratglu" or "0/2" in s["forms"])
    st = os.path.join(TMP, "gate", "ratglu02", "status.json")
    a02 = json.load(open(st)).get("a02") if os.path.exists(st) else None
    res["a02"] = {"training": a02, "trainingHex": S_f64hex(a02) if a02 is not None else None, "tfmHex": IO.QSILU_A_HEX}
    ok &= a02 is not None and S_f64hex(a02) == IO.QSILU_A_HEX
    # gate-seeds (the RQ-s1 / RQ-s2 run): the same gate code as ratglu02 (static text check: importing it would create its tmp dirs);
    # both files are required (a missing one fails part a, naming the path)
    gsf, rqf = P(GS + "lib/rq_gate.py"), P(R + "ratglu02/lib/rq_gate.py")

    def blocks(src):
        out = {}
        for name in ("_load_02", "_load_25", "_load_13", "_make_s", "_make_gate", "export_spec", "check_spec"):
            m = re.search(r"^def %s\(.*?(?=^\S|\Z)" % name, src, re.M | re.S)
            out[name] = m.group(0) if m else None
        for name in ("TASK_02_A", "TASK_02_A_HEX", "TMAX", "FORMS", "OP_ORDER_02", "OP_ORDER", "S_EAGER", "GATE_EAGER"):
            m = re.search(r"^%s = .*?(?=^\S)" % name, src, re.M | re.S)
            out[name] = m.group(0) if m else None
        return out
    a, b = blocks(open(gsf, encoding="utf-8").read()), blocks(open(rqf, encoding="utf-8").read())
    same = {k: a[k] is not None and a[k] == b[k] for k in a}
    res["gateSeedsStatic"] = {"same": same, "pass": all(same.values())}
    ok &= res["gateSeedsStatic"]["pass"]
    res["pass"] = bool(ok)
    return res


def S_f64hex(v):
    return struct.pack(">d", float(v)).hex()


# ------------------------------------------------------------------ b. conversion
def spec_of(rel):
    s = W.load_sources([P(rel)])[0]
    assert "spec" in s, s
    return s["spec"]


def mutants(rt02, rt25):
    a = rt02["rat"]["d"][2]
    out = []

    def m(name, base, fn):
        s = copy.deepcopy({k: v for k, v in base.items() if k != "weights"})
        s["weights"] = base["weights"]  # shared, not modified
        fn(s)
        out.append((name, s))

    def setd(s, v):
        s["rat"]["d"][2] = v
        s["rat"]["dHex"][2] = float(v).hex()
    m("form 2/5 with the 0/2 coefficients", rt02, lambda s: s["rat"].update(form="2/5"))
    m("form 1/3 with the 0/2 coefficients", rt02, lambda s: s["rat"].update(form="1/3"))
    m("form 0/3", rt02, lambda s: s["rat"].update(form="0/3"))
    m("form is a list", rt02, lambda s: s["rat"].update(form=["0/2"]))
    m("a + 1 ulp", rt02, lambda s: setd(s, ulp(a, 1)))
    m("a - 1 ulp", rt02, lambda s: setd(s, ulp(a, -1)))
    m("a rounded to float32", rt02, lambda s: setd(s, float(np.float32(a))))
    m("n = [1, 0]", rt02, lambda s: s["rat"].update(n=[1.0, 0.0], nHex=["0x1.0000000000000p+0", "0x0.0p+0"]))
    m("d with a cubic term 0", rt02, lambda s: s["rat"].update(d=s["rat"]["d"] + [0.0], dHex=s["rat"]["dHex"] + ["0x0.0p+0"]))
    m("d[1] = -0.0", rt02, lambda s: (s["rat"]["d"].__setitem__(1, -0.0), s["rat"]["dHex"].__setitem__(1, "-0x0.0p+0")))
    m("dHex says a + 1 ulp", rt02, lambda s: s["rat"]["dHex"].__setitem__(2, ulp(a, 1).hex()))
    m("nHex not hex", rt02, lambda s: s["rat"].update(nHex=["one"]))
    m("tmax 1e5", rt02, lambda s: s["rat"].update(tmax=1e5))
    m("0/2 with the Horner op order", rt02, lambda s: s["rat"].update(opOrder=list(W.RAT_OP_ORDER_HORNER)))
    m("op order step changed", rt02, lambda s: s["rat"]["opOrder"].__setitem__(2, "D = fma(t, a*t, 2)"))
    m("extra rat key", rt02, lambda s: s["rat"].update(extra=1))
    m("rat without source", rt02, lambda s: s["rat"].pop("source"))
    m("act swiglu", rt02, lambda s: s.update(act="swiglu"))
    m("no rat", rt02, lambda s: s.pop("rat"))
    m("rat is a string", rt02, lambda s: s.update(rat="0/2"))
    m("no optC (bid3 shape)", rt02, lambda s: s.pop("optC"))
    m("2/5 with d1 + 1 ulp", rt25, lambda s: (s["rat"]["d"].__setitem__(1, ulp(s["rat"]["d"][1], 1)), s["rat"]["dHex"].__setitem__(1, ulp(s["rat"]["d"][1], 0).hex())))
    m("2/5 with the 0/2 op order", rt25, lambda s: s["rat"].update(opOrder=list(W.RAT_OP_ORDER_02)))
    m("swiglu type with a rat key", rt02, lambda s: s.update(type="tfm-exp-swiglu", act="swiglu"))
    m("n = [10**400] (outside the double range)", rt02, lambda s: s["rat"].update(n=[10 ** 400]))
    m("tmax = 10**400", rt02, lambda s: s["rat"].update(tmax=10 ** 400))
    return out


def part_b():
    res = {"exports": {}, "checkpoints": {}, "refusedCheckpoints": {}, "mutants": {}, "gateSeeds": {}}
    od = os.path.join(TMP, "conv")
    os.makedirs(od, exist_ok=True)
    ok = True
    rep = W.convert_files([P(RT02), P(RT25), P(RT13)], od, at="none", names=["rt02", "rt25", "rt13"])
    for k, r in zip(("rt02", "rt25", "rt13"), rep):
        e = {"ok": r["ok"], "reason": r.get("reason")}
        if r["ok"]:
            c = json.load(open(r["out"]))
            e.update(ffnKind=c["ffn"]["kind"], hidden=c["ffn"]["hidden"], params=r["params"], modelId=r["modelId"], sha256=r["sha256"], rat=c["app"]["wizard"].get("rat"))
        res["exports"][k] = e
    ok &= res["exports"]["rt02"].get("ffnKind") == "qswiglu" and res["exports"]["rt25"].get("ffnKind") == "rswiglu"
    ok &= not res["exports"]["rt13"]["ok"] and "1/3" in (res["exports"]["rt13"]["reason"] or "")
    for k in ("rt02", "rt25"):
        pt, like = CK[k]
        a = W.convert_checkpoint(P(pt), P(like), od, name=f"ck-{k}", at="none")
        x = res["exports"][k]
        res["checkpoints"][k] = {"ok": a["ok"], "gateCheck": a.get("gateCheck"), "sameBinary": a.get("sha256") == x.get("sha256"),
                                 "sameModelId": a.get("modelId") == x.get("modelId"), "reason": a.get("reason")}
        ok &= a["ok"] and res["checkpoints"][k]["sameBinary"] and res["checkpoints"][k]["sameModelId"] and "= the export" in (a.get("gateCheck") or "")
    # a torch.compile'd module's state_dict: keys '_orig_mod.<name>' (no results.json next to it: gate from the export)
    cd = os.path.join(TMP, "compiled")
    os.makedirs(cd, exist_ok=True)
    sd = torch.load(P(CK["rt02"][0]), map_location="cpu", weights_only=True)
    torch.save({"_orig_mod." + k: v for k, v in sd.items()}, os.path.join(cd, "tfm-best.pt"))
    a = W.convert_checkpoint(os.path.join(cd, "tfm-best.pt"), P(RT02), od, name="ck-compiled", at="none")
    res["checkpoints"]["compiledPrefix"] = {"ok": a["ok"], "gateCheck": a.get("gateCheck"), "sameBinary": a.get("sha256") == res["exports"]["rt02"].get("sha256"),
                                            "sameModelId": a.get("modelId") == res["exports"]["rt02"].get("modelId"), "reason": a.get("reason")}
    ok &= a["ok"] and res["checkpoints"]["compiledPrefix"]["sameBinary"] and res["checkpoints"]["compiledPrefix"]["sameModelId"]
    # mid-training layout (no results.json): the act on log.txt's first line is checked (RT02's checkpoint, copied)
    res["logChecks"] = {}
    for tag, line, accept in (("swiglu", "[x] start; switches TFM_ACT=swiglu TFM_D=64\n", False),
                              ("ratglu02", "[x] start; switches TFM_ACT=ratglu02 TFM_D=64\n", True),
                              ("two acts", "TFM_ACT=ratglu02 TFM_ACT=swiglu\n", False),
                              ("no act", "[x] start\n", True)):
        ld = os.path.join(TMP, "ck-log", tag.replace(" ", "-"))
        os.makedirs(ld, exist_ok=True)
        shutil.copyfile(P(CK["rt02"][0]), os.path.join(ld, "tfm-best.pt"))
        with open(os.path.join(ld, "log.txt"), "w", encoding="utf-8") as f:
            f.write(line + "later line TFM_ACT=relu (ignored: only the first line counts)\n")
        a = W.convert_checkpoint(os.path.join(ld, "tfm-best.pt"), P(RT02), od, name="ck-log", at="none", force=True)
        meta = json.load(open(a["out"]))["meta"]["converted"] if a["ok"] else {}
        e = {"ok": a["ok"], "expected": accept, "gateCheck": a.get("gateCheck"), "reason": a.get("reason"),
             "metaGateCheck": meta.get("gateCheck"), "sameBinary": a.get("sha256") == res["exports"]["rt02"].get("sha256")}
        res["logChecks"][tag] = e
        ok &= a["ok"] == accept and (not accept or (e["sameBinary"] and e["metaGateCheck"] == a["gateCheck"]))
        ok &= tag != "ratglu02" or "log.txt TFM_ACT 'ratglu02' = the export" in (a.get("gateCheck") or "")
        ok &= tag != "no act" or "not cross-checked" in (a.get("gateCheck") or "")
    for name, pt, like in (("rt02 checkpoint + SG-play export", CK["rt02"][0], SGP), ("SG-play checkpoint + rt02 export", CK["sgplay"][0], RT02),
                           ("rt25 checkpoint + rt02 export", CK["rt25"][0], RT02), ("rt02 checkpoint + rt25 export", CK["rt02"][0], RT25),
                           ("rt13 checkpoint + its export", CK["rt13"][0], RT13)):
        a = W.convert_checkpoint(P(pt), P(like), od, name="refused", at="none")
        res["refusedCheckpoints"][name] = {"refused": not a["ok"], "reason": a.get("reason")}
        ok &= not a["ok"]
    # broken rat objects / shapes
    rt02, rt25 = spec_of(RT02), spec_of(RT25)
    for s in (rt02, rt25):
        W.convert_spec(s)  # the unmodified exports convert (so each mutant changes one thing of a convertible spec)
    for name, s in mutants(rt02, rt25):
        try:
            W.convert_spec(s)
            res["mutants"][name] = {"refused": False}
        except W.Unsupported as e:
            res["mutants"][name] = {"refused": True, "reason": PT.scrub(str(e))[:160]}
    ok &= all(v["refused"] for v in res["mutants"].values())
    # gate-seeds (RQ-s1 / RQ-s2 = the ratglu02 recipe + torch.compile on the forward and loss): dry-run outputs (export + checkpoint
    # + results.json, the layout of the real run) must convert (both files required); the live run's checkpoints are reported only
    dry = GS + "dryrun/launch5/"
    dexp, dck = P(dry + "nets/tfm-optB-RQ-s1.json"), P(dry + "RQ-s1/tfm-best.pt")
    x = W.convert_files([dexp], od, at="none", names=["gs-dry-export"])[0]
    a = W.convert_checkpoint(dck, dexp, od, name="gs-dry-ck", at="none")
    c = json.load(open(x["out"])) if x["ok"] else {}
    res["gateSeeds"]["dryrun"] = {"exportOk": x["ok"], "ffnKind": c.get("ffn", {}).get("kind"), "checkpointOk": a["ok"], "gateCheck": a.get("gateCheck"),
                                  "sameBinary": a.get("sha256") == x.get("sha256"), "sameModelId": a.get("modelId") == x.get("modelId")}
    ok &= x["ok"] and a["ok"] and res["gateSeeds"]["dryrun"]["sameBinary"] and res["gateSeeds"]["dryrun"]["ffnKind"] == "qswiglu"
    live = {}
    for arm in ("RQ-s1", "RQ-s2"):
        exp = GS + f"nets/tfm-optB-{arm}.json"
        like = exp if os.path.exists(Q(exp)) else RT02
        for f in ("init.pt", "tfm-best.pt"):
            pt = GS + f"{arm}/{f}"
            if not os.path.exists(Q(pt)):  # report only: whatever the live run has written so far
                continue
            try:
                a = W.convert_checkpoint(P(pt), P(like), od, name=f"gs-{arm}-{f[:-3]}", at="none", force=True)
                live[f"{arm}/{f}"] = {"structure": like, "ok": a["ok"], "gateCheck": a.get("gateCheck"), "reason": a.get("reason")}
            except Exception as e:  # noqa: BLE001  (a checkpoint being rewritten by the running training)
                live[f"{arm}/{f}"] = {"structure": like, "ok": False, "error": PT.scrub(str(e))[:200]}
    res["gateSeeds"]["live"] = live or {"none": "no gate-seeds RQ checkpoints yet"}
    res["pass"] = bool(ok)
    return res


# ------------------------------------------------------------------ c. outputs on real positions
def part_c():
    res = {}
    cdir = os.path.join(TMP, "conv")
    od = os.path.join(TMP, "run")
    os.makedirs(od, exist_ok=True)
    subprocess.run(["node", os.path.join(HERE, "lib", "sg-inputs.js"), od], check=True, capture_output=True)
    ks = json.load(open(os.path.join(od, "sg-inputs.json")))["play"]["k"]
    # negative controls: the same weights with the other rational gate
    models = {"rt02": os.path.join(cdir, "rt02.json"), "rt25": os.path.join(cdir, "rt25.json")}
    for k, other in (("rt02", "rswiglu"), ("rt25", "qswiglu")):
        c, tensors, _ = IO.read_model(models[k])
        c = copy.deepcopy(c)
        c["ffn"]["kind"] = other
        c["name"] = k + "-as-" + other
        c.pop("weights", None)
        IO.write_model(c, tensors, os.path.join(od, f"{k}x.json"), overwrite=True)
        models[k + "x"] = os.path.join(od, f"{k}x.json")
    xin = os.path.join(od, "sgplay.in.f32")
    job = {"items": [{"model": f, "in": xin, "out": os.path.join(od, f"{k}.js.f32"), "contexts": len(ks), "k": ks} for k, f in models.items()]}
    json.dump(job, open(os.path.join(od, "job.json"), "w"))
    subprocess.run(["node", os.path.join(HERE, "lib", "run-js.js"), os.path.join(od, "job.json")], check=True)
    orig = {}
    for k, tree, exp in (("rt02", "ratglu02", RT02), ("rt25", "ratglu", RT25)):
        st = os.path.join(od, f"{k}.orig.json")
        p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "lib", "rat_orig.py"), PT.wizard_root(), tree, "net", exp, os.path.join(od, "sgplay.orig.f32"),
                            os.path.join(od, f"{k}.orig.f64"), st], env=ENV, capture_output=True, text=True)
        orig[k] = json.load(open(st)) if p.returncode == 0 else {"error": PT.scrub(p.stderr or p.stdout)[-800:]}
    res["original"] = orig
    X = np.fromfile(xin, dtype="<f4")
    ok = True
    for k, f in models.items():
        meta = json.load(open(os.path.join(od, f"{k}.js.f32.json")))
        if "error" in meta:
            res[k] = {"jsError": dict(meta["error"], message=PT.scrub(meta["error"]["message"])[:300])}  # run-js.js passes it whole
            ok = False
            continue
        m = nt.load(f)
        m64 = copy.deepcopy(m).double()
        m64.emulate_f32 = True
        ys, p = [], 0
        for kk in ks:
            xc = X[p:p + m.ctx_dim][None]
            p += m.ctx_dim
            xk = X[p:p + kk * m.cand_dim].reshape(1, kk, m.cand_dim)
            p += kk * m.cand_dim
            ys.append(m64(torch.from_numpy(xc).double(), torch.from_numpy(xk).double()).cand.numpy().reshape(-1))
        ours = np.concatenate(ys)
        js = np.fromfile(os.path.join(od, f"{k}.js.f32"), dtype="<f4").astype(np.float64)
        r = {"ffnKind": json.load(open(f))["ffn"]["kind"], "decisions": len(ks), "rows": int(sum(ks)), "outputs": int(js.size), "jsVsTorchEmu": err(js, ours),
             "jsVsTorchEmuNotBitIdentical": bits_diff(js.astype(np.float32), ours.astype(np.float32))}
        base = k[:4]
        f64 = os.path.join(od, f"{base}.orig.f64")
        if "error" not in orig[base] and os.path.exists(f64):
            o = np.fromfile(f64, dtype="<f8")
            r["jsVsOriginalF64"] = err(js, o)
            r["torchEmuVsOriginalF64"] = err(ours, o)
        res[k] = r
    for k in ("rt02", "rt25"):
        ok &= "error" not in orig[k] and orig[k].get("calls", {}).get("compiled") == 0
        ok &= res.get(k, {}).get("jsVsTorchEmu", 1) <= 1e-6 and res.get(k, {}).get("jsVsOriginalF64", 1) <= 1e-4
        neg = res.get(k + "x", {})
        neg["caught"] = neg.get("jsVsOriginalF64", 0) > 1e-4
        ok &= neg["caught"]
    ok &= orig.get("rt02", {}).get("act") == "ratglu02" and orig.get("rt25", {}).get("act") == "ratglu25"
    res["pass"] = bool(ok)
    return res


def main():
    if PT.wizard_root() is None:
        PT.skip_test("t4g_ratglu", PT.REASONS["wizard"], ["$WIZARD_ROOT/src/ai.js", "$WIZARD_ROOT/src/engine.js", "$WIZARD_ROOT/" + R + "ratglu",
                                                          "$WIZARD_ROOT/" + R + "ratglu02", "$WIZARD_ROOT/" + R + "gate-seeds", "$WIZARD_ROOT/" + SGP])
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    before = watch()
    res = {"version": nt.__version__}
    for name, fn in (("a", part_a), ("b", part_b), ("c", part_c)):
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            res[name] = {"pass": False, "error": PT.scrub(traceback.format_exc())[-1500:]}
    after = watch()
    res["runsUntouched"] = {"dirs": len(before), "changed": sorted(k for k in before if after.get(k) != before[k])}
    res["pass"] = all(res[k]["pass"] for k in ("a", "b", "c")) and not res["runsUntouched"]["changed"]
    PT.write_json(os.path.join(HERE, "out", "t4g_ratglu.json"), res)
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) and "pass" in v else v) for k, v in res.items()}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
