"""T1 (DESIGN.md §8, review F5): Python and JS read every case of tests/cases/ (made by t1_cases.py) and must agree with each other
and with the expected result: same accept / reject, same error code; for valid cases the same canonical config compared by value
(numbers by bit pattern) and the same modelId. Also: the schema embedded in infer/js/tfm.js equals spec/schema.json.
Usage: python -B tests/t1_validate.py -> tests/out/t1_validate.json"""
import collections
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "..", "train", "python"))
from nnx_tfm import io as IO  # noqa: E402
from nnx_tfm import spec as S  # noqa: E402

CASES = os.path.join(HERE, "cases")


def py_result(path):
    try:
        c, _, info = IO.read_model(path)
        return {"result": "ok", "dump": S.value_dump(c), "modelId": info["modelId"]}
    except S.NnxError as e:
        return {"result": e.code, "path": e.path}
    except OSError as e:
        return {"result": "IO", "message": str(e)[:120]}


def main():
    idx = json.load(open(os.path.join(CASES, "index.json"), encoding="utf-8"))
    js = {r["id"]: r for r in json.loads(subprocess.run(["node", os.path.join(HERE, "lib", "t1-js.js"), CASES], capture_output=True, check=True).stdout)}
    bad, paths_differ = [], 0
    by_code = collections.Counter()
    for c in idx:
        p = py_result(os.path.join(CASES, c["file"]))
        j = js[c["id"]]
        by_code[c["expect"]] += 1
        ok = p["result"] == c["expect"] and j["result"] == c["expect"]
        if ok and c["expect"] == "ok":
            ok = p["dump"] == j["dump"] and p["modelId"] == j["modelId"]
        if ok and c["expect"] != "ok" and p.get("path") != j.get("path"):
            paths_differ += 1
        if not ok:
            bad.append({"id": c["id"], "what": c["what"], "expect": c["expect"], "python": p["result"], "js": j["result"],
                        "pyPath": p.get("path"), "jsPath": j.get("path"), "dumpsEqual": p.get("dump") == j.get("dump")})
    emb = subprocess.run(["node", os.path.join(ROOT, "..", "infer", "tools", "embed-schema.js"), "--check"], capture_output=True, text=True)
    res = {"cases": len(idx), "valid": by_code["ok"], "invalid": len(idx) - by_code["ok"], "byExpected": dict(sorted(by_code.items())),
           "mismatches": len(bad), "errorPathsDiffer": paths_differ, "embeddedSchemaEqual": emb.returncode == 0, "bad": bad[:40]}
    res["pass"] = not bad and emb.returncode == 0 and res["valid"] >= 40 and res["invalid"] >= 150
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "out", "t1_validate.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "bad"}))
    for b in bad[:15]:
        print("  ", json.dumps(b, ensure_ascii=False))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
