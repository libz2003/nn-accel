"""T4c: the converter's checkpoint path (torch.load weights_only=True). For training checkpoints whose export exists, converting
(checkpoint + the export as structure) must give the same binary (sha256) and modelId as converting the export itself.
Needs the Wizard project: without WIZARD_ROOT the whole test is skipped (skip record, exit 77; common/tests/lib/portable.py). With it
set, all four pairs are required: a missing file fails the test, naming the path.
Usage: python -B tests/t4c_checkpoint.py -> ../common/tests/out/t4c_checkpoint.json"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "python"))
from nnx_tfm import wizard as W  # noqa: E402

PAIRS = [("runs/v5-tfm-full/swiglu/SG-play/tfm-best.pt", "runs/v5-tfm-full/swiglu/nets/tfm-optB-SG-play.json"),
         ("runs/v5-tfm-full/swiglu/SG-bid/best.pt", "runs/v5-tfm-full/swiglu/nets/tfm-bid4-SG-bid.json"),
         ("runs/v5-tfm-full/nextplay/N-C1F/tfm-best.pt", "runs/v5-tfm-full/nextjs/nets/N-C1F.js"),
         ("runs/v5-tfm-full/nextplay/N-A6/tfm-best.pt", "runs/v5-tfm-full/nextjs/nets/N-A6.js")]


def main():
    if PT.wizard_root() is None:
        PT.skip_test("t4c_checkpoint", PT.REASONS["wizard"], ["$WIZARD_ROOT/" + f for pair in PAIRS for f in pair])
    tmp = os.path.join(ROOT, "tmp", "t4c")
    shutil.rmtree(tmp, ignore_errors=True)
    res = {"pairs": []}
    for i, (pt, like) in enumerate(PAIRS):
        try:
            ptp, likep = PT.need(pt), PT.need(like)
        except PT.WizardError as e:  # a required input is missing: recorded, and the test fails
            res["pairs"].append({"checkpoint": pt, "export": like, "ok": False, "error": str(e)})
            continue
        a = W.convert_checkpoint(ptp, likep, tmp, name=f"ckpt{i}", at="none", trust_js=True)
        b = W.convert_files([likep], tmp, at="none", names=[f"export{i}"], trust_js=True)[0]
        res["pairs"].append({"checkpoint": pt, "export": like, "ok": a["ok"] and b["ok"], "reason": a.get("reason"),
                             "sameBinary": a.get("sha256") == b.get("sha256"), "sameModelId": a.get("modelId") == b.get("modelId")})
    res["pass"] = len(res["pairs"]) == len(PAIRS) and all(p["ok"] and p.get("sameBinary") and p.get("sameModelId") for p in res["pairs"])
    PT.write_json(os.path.join(PT.OUT, "t4c_checkpoint.json"), res)
    print(json.dumps(res))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
