"""Generate the T1 cases (DESIGN.md §8 T1, review F5) into tests/cases/: valid models (non-canonical spellings included) and
invalid ones that each break exactly one rule. Many invalid cases are generated from spec/schema.json (wrong type, below / above
range, missing, unknown key, bad enum value, reserved value / key for every field of the base configs); the rest are hand-written
for §2.5 layers 0, 1, 3 and §4.3 (1.4.0: the MLP act qsilu, valid and misspelled; 1.5.0: norm.kind rmsnorm and norm.bias: the
three slots "kind: unsupported rmsnorm" became valid RMS-bias-on cases with the LayerNorm tensors, new RMS bases, their schema
mutations and hand cases after all others; 1.6.0: the MLP act tanh, a valid file, "Tanh" / "TANH" as act and "tanh" as ffn.kind,
after all others). tests/cases/index.json: [{id, file, expect: "ok" | error code, what}].
Deterministic: running it again writes the same files. Usage: python -B tests/t1_cases.py"""
import copy
import hashlib
import json
import os
import re
import shutil
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "..", "train", "python"))
from nnx_tfm import io as IO  # noqa: E402
from nnx_tfm import spec as S  # noqa: E402

OUT = os.path.join(HERE, "cases")
B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
CASES = []


def base_configs():
    """Small architectures (no weights) covering the valid-case boundaries."""
    P = lambda name, n, bias=True: {"name": name, "in": n, "bias": bias}  # noqa: E731
    tok = lambda name, *parts: {"name": name, "parts": [{"proj": p, "cols": c} for p, c in parts]}  # noqa: E731
    H = {"format": "nnx-tfm", "version": 1}
    kv = dict(H, kind="tfm", name="tiny-kv", d=4, layers=1, attention={"heads": 2}, ffn={"kind": "relu"}, inputs={"ctx": 10, "cand": 3},
              projections=[P("a", 3), P("b", 4), P("c", 3)],
              tokens={"ctx": [tok("t0", ("a", [[0, 3]])), tok("t1", ("a", [[3, 6]])), tok("t2", ("b", [[6, 10]]))], "cand": tok("k", ("c", [[0, 3]]))},
              outputs={"cand": {"n": 5}})
    # ffn written out (1.2.0): "pooled" was the rswiglu-by-default base of 1.1.0; its cases (and files) stay the same
    pooled = dict(H, kind="tfm", name="tiny-pooled", d=6, layers=2, attention={"heads": 3}, ffn={"kind": "rswiglu"}, inputs={"ctx": 8, "cand": 5},
                  projections=[P("x", 5), P("y", 3), P("z", 2, False)],
                  tokens={"ctx": [tok("u", ("x", [[0, 2], [5, 8]])), tok("v", ("y", [[2, 5]]), ("z", [[0, 2]])), tok("w")],
                          "cand": tok("cand", ("x", [[0, 5]]), ("z", [[3, 5]]))},
                  outputs={"cand": {"n": 3, "pooled": True}, "ctx": {"n": 2}}, meta={"note": "défaut rswiglu", "list": [1, 2.5, None]},
                  app={"wizard": {"slot": "play"}})
    ctxonly = dict(H, kind="tfm", name="tiny-ctx", d=5, layers=1, attention={"heads": 1, "headDim": 3, "bias": False},
                   ffn={"kind": "swiglu", "hidden": 7, "bias": False}, norm={"eps": 0.001}, typeEmbedding=False, inputs={"ctx": 6},
                   projections=[P("p", 6, False)], tokens={"ctx": [tok("only", ("p", [[0, 6]]))]}, outputs={"ctx": {"n": 4}})
    d1 = dict(H, kind="tfm", name="d1", d=1, layers=1, attention={"heads": 1}, ffn={"kind": "rswiglu", "hidden": 1}, inputs={"ctx": 2, "cand": 1},
              projections=[P("q", 1)], tokens={"ctx": [tok("c0", ("q", [[1, 2]]))], "cand": tok("c1", ("q", [[0, 1]]))}, outputs={"cand": {"n": 1}})
    mlp = dict(H, kind="mlp", name="tiny-mlp", inputs={"x": 7}, hidden=[5, 3], outputs={"n": 2})
    mlp0 = dict(H, kind="mlp", name="mlp-empty", inputs={"x": 3}, hidden=[], act="rsilu", bias=False, outputs={"n": 1})
    return {"kv": kv, "pooled": pooled, "ctx": ctxonly, "d1": d1, "mlp": mlp, "mlp0": mlp0}


def tensors_for(cfg, seed):
    c, lay = IO.validate_arch(cfg)
    rng = np.random.default_rng(seed)
    return {t["name"]: rng.normal(size=t["shape"]).astype(np.float32) for t in lay["tensors"]}


def write_valid(name, cfg, seed, embed=False):
    """Canonical files through io.write_model. Returns (json path, canonical config object, bin bytes or None)."""
    jp = os.path.join(OUT, name + ".json")
    IO.write_model(cfg, tensors_for(cfg, seed), jp, embed=embed, overwrite=True)
    obj = json.loads(open(jp, encoding="utf-8").read())
    blob = None if embed else open(jp[:-5] + ".bin", "rb").read()
    if blob is not None:
        BASE_BLOBS[obj["weights"]["file"]] = blob
    return jp, obj, blob


def add(id_, expect, what, obj=None, text=None, raw=None, blob=None, binname=None):
    """Write case id_: JSON from obj (json.dumps), text (str) or raw (bytes); blob = its .bin (named after obj.weights.file)."""
    f = f"{id_}.json"
    p = os.path.join(OUT, f)
    if raw is None:
        if text is None:
            text = json.dumps(obj, ensure_ascii=False)
        raw = text.encode("utf-8")
    with open(p, "wb") as fh:
        fh.write(raw)
    if blob is not None:
        bn = binname
        if bn is None and isinstance(obj, dict) and isinstance(obj.get("weights"), dict):
            bn = obj["weights"].get("file")
        if isinstance(bn, str) and re.fullmatch(r"[a-z0-9-]+\.bin", bn) and BASE_BLOBS.get(bn) != blob:
            with open(os.path.join(OUT, bn), "wb") as fh:
                fh.write(blob)
    CASES.append({"id": id_, "file": f, "expect": expect, "what": what})


BASE_BIN = re.compile(r"^v-[a-z0-9]+\.bin$")
BASE_BLOBS = {}


def renamed(obj, blob, id_):
    """Copy of a case object whose weights.file points at its own copy of the binary (only if weights.file is still a base
    case's name: a mutated file name stays as the mutation made it)."""
    o = copy.deepcopy(obj)
    w = o.get("weights") if isinstance(o, dict) else None
    if isinstance(w, dict) and isinstance(w.get("file"), str) and BASE_BIN.match(w["file"]) and BASE_BLOBS.get(w["file"]) != blob:
        w["file"] = f"{id_}.bin"  # its own (changed) binary; unchanged binaries are shared with the base case
    return o


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- schema-driven mutations
def wrong_value(f):
    t = f.get("type") or S.SCHEMA["defs"][f["ref"]]["type"]
    return {"int": "64", "number": "1e-5", "bool": 1, "string": 5, "array": {"a": 1}, "intpair": [1, 2, 3], "object": [1]}[t]


def schema_mutations(base_id, obj, blob):
    """For every field present (or applicable) in obj: wrong type, ranges, missing, unknown key, enum, reserved."""
    kind = obj["kind"]
    out = []

    def visit(spec, node, path):
        spec = S._resolve(spec) if "ref" in spec else spec
        if spec["type"] == "object" and not spec.get("open"):
            out.append(("unknown key", path + [("__set__", "bogusKey")], 1, "E_SCHEMA"))
            for r in spec.get("reserved", []):
                out.append((f"reserved key {r}", path + [("__set__", r)], {}, "E_UNSUPPORTED"))
            for fld in spec["fields"]:
                k = fld["key"]
                fs = S._resolve(fld)
                if path == [] and k in ("format", "version", "kind"):
                    continue
                if k in node:
                    if fs["type"] != "any":
                        out.append((f"{k}: wrong type", path + [k], wrong_value(fs), "E_SCHEMA"))
                    if fld.get("required"):
                        out.append((f"{k}: missing", path + [("__del__", k)], None, "E_SCHEMA"))
                    if fs["type"] == "int":
                        out.append((f"{k}: 64.5", path + [k], 64.5, "E_SCHEMA"))
                        out.append((f"{k}: true", path + [k], True, "E_SCHEMA"))
                        if "min" in fs:
                            out.append((f"{k}: below min", path + [k], fs["min"] - 1, "E_VALUE"))
                        if "max" in fs:
                            out.append((f"{k}: above max", path + [k], fs["max"] + 1, "E_VALUE"))
                        if "enum" in fs:
                            out.append((f"{k}: not in enum", path + [k], 32, fs.get("otherwise", "E_VALUE")))
                    if fs["type"] == "number":
                        out.append((f"{k}: zero", path + [k], 0, "E_VALUE"))
                        out.append((f"{k}: negative", path + [k], -1e-5, "E_VALUE"))
                        out.append((f"{k}: true", path + [k], True, "E_SCHEMA"))
                        if "min" in fs:
                            out.append((f"{k}: below min", path + [k], fs["min"] / 2, "E_VALUE"))
                            out.append((f"{k}: smallest double", path + [k], 5e-324, "E_VALUE"))
                    if fs["type"] == "string" and "enum" in fs:
                        out.append((f"{k}: unknown value", path + [k], "nonsense", fs.get("otherwise", "E_VALUE")))
                        if path == ["norm"] and k == "kind" and node.get("kind") == "layernorm":
                            # 1.5.0: the slot of 1.4.0's "kind: unsupported rmsnorm" (ids kept): the LayerNorm table IS the
                            # RMS-bias-on table, so the file is valid (LayerNorm nodes only: an RMS base has no such case)
                            out.append(("kind: rmsnorm with bias on and the LayerNorm tensors (1.5.0; E_UNSUPPORTED before)",
                                        path + [("__rmson__", "kind")], None, "ok"))
                        for u in fs.get("unsupported", []):
                            out.append((f"{k}: unsupported {u}", path + [k], u, "E_UNSUPPORTED"))
                    if fs["type"] == "string" and "pattern" in fs:
                        out.append((f"{k}: breaks pattern", path + [k], "9 bad/../name", "E_SCHEMA"))
                    if fs["type"] == "array":
                        if fs.get("minItems", 0) > 0:
                            out.append((f"{k}: empty", path + [k], [], "E_VALUE"))
                    if fs["type"] in ("object", "array"):
                        if fs["type"] == "object":
                            visit(fs, node[k], path + [k])
                        elif isinstance(node[k], list) and node[k] and "items" in fs:
                            it = S._resolve(fs["items"])
                            if it["type"] == "object":
                                visit(it, node[k][0], path + [k, 0])
                            elif it["type"] == "intpair":
                                out.append((f"{k}[0]: not a pair", path + [k, 0], [1], "E_SCHEMA"))
                                out.append((f"{k}[0]: float", path + [k, 0], [0.5, 2], "E_SCHEMA"))
                            elif it["type"] == "int":
                                out.append((f"{k}[0]: string", path + [k, 0], "3", "E_SCHEMA"))
                                if "min" in it:
                                    out.append((f"{k}[0]: below min", path + [k, 0], it["min"] - 1, "E_VALUE"))
    visit(S.SCHEMA[kind], obj, [])
    res = []
    for what, path, val, code in out:
        o = copy.deepcopy(obj)
        node = o
        for p in path[:-1]:
            node = node[p]
        last = path[-1]
        if isinstance(last, tuple) and last[0] == "__del__":
            del node[last[1]]
        elif isinstance(last, tuple) and last[0] == "__set__":
            node[last[1]] = val
        elif isinstance(last, tuple) and last[0] == "__rmson__":
            node["kind"] = "rmsnorm"
            node["bias"] = True
        else:
            node[last] = val
        res.append((what + " @ " + ".".join(str(x[1] if isinstance(x, tuple) else x) for x in path), o, code))
    return res


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    B = base_configs()
    # ---- valid
    base = {}
    for i, (k, cfg) in enumerate(B.items()):
        jp, obj, blob = write_valid(f"v-{k}", cfg, 100 + i)
        CASES.append({"id": f"v-{k}", "file": f"v-{k}.json", "expect": "ok", "what": "canonical " + k})
        base[k] = (obj, blob)
    for k in ("kv", "mlp0"):
        write_valid(f"v-{k}-b64", B[k], 7, embed=True)
        CASES.append({"id": f"v-{k}-b64", "file": f"v-{k}-b64.json", "expect": "ok", "what": "embedded base64 " + k})
    obj, blob = base["kv"]
    vid = 0

    def valid(what, o, b=None):
        nonlocal vid
        vid += 1
        i = f"v{vid:02d}"
        o = renamed(o, b, i) if b is not None else o
        add(i, "ok", what, obj=o, blob=b)
    # non-canonical spellings of the same model
    o = copy.deepcopy(obj)
    o["d"] = 4.0
    o["layers"] = 1.0
    o["outputs"]["cand"]["n"] = 5.0
    valid("integers written as 4.0", o, blob)
    o = copy.deepcopy(obj)
    for k in ("ffn", "norm", "typeEmbedding"):
        pass
    del o["norm"]
    del o["typeEmbedding"]
    o["attention"] = {"heads": 2}
    o["outputs"]["cand"] = {"n": 5}
    valid("defaults left out", o, blob)
    o = {k: obj[k] for k in reversed(list(obj))}
    valid("keys in reverse order", o, blob)
    o = copy.deepcopy(obj)
    o["norm"]["eps"] = 1e-5
    valid("eps exactly 1e-05", o, blob)
    o = copy.deepcopy(obj)
    o["meta"] = {"deep": [[[[[[[[[[1]]]]]]]]]], "unicode": "\u4e2d\u6587 \u2028 \ud83d\ude00", "big": 1e300, "neg0": -0.0, "lone": "\ud800"}
    vid += 1
    add(f"v{vid:02d}", "ok", "meta with unicode, big numbers, lone surrogate escape", text=json.dumps(renamed(o, blob, f"v{vid:02d}")), blob=blob,
        binname=f"v{vid:02d}.bin")
    o = copy.deepcopy(obj)
    o["meta"] = json.loads("[" * 63 + "]" * 63)
    valid("nesting depth exactly 64", o, blob)
    o = copy.deepcopy(obj)
    o["app"] = {"x": {"1": 2, "a": [True, False, None]}}
    o["name"] = ""
    valid("app object, empty name", o, blob)
    txt = json.dumps(obj, indent=3)
    add("v-ws", "ok", "whitespace / newlines", text="\n  " + txt + "\n\t ", blob=blob, binname=obj["weights"]["file"])
    # review R4, R5, R6: numbers all three readers must see alike (Python: no int() digit limit, -0 is the double -0; JS: own
    # "__proto__" keys), and the eps bound (>= 2^-126, the smallest normal float32)
    o = renamed(copy.deepcopy(obj), blob, "v-r4")
    o["meta"] = {"big": "@BIG@", "small": "@SMALL@"}
    add("v-r4", "ok", "meta: 5000-digit integer (+inf as a double) and its negative", blob=blob,
        text=json.dumps(o).replace('"@BIG@"', "1" + "0" * 4999).replace('"@SMALL@"', "-1" + "0" * 4999))
    o = renamed(copy.deepcopy(obj), blob, "v-r5a")
    o["meta"] = {"z": "@Z@", "list": [0, "@Z@"]}
    add("v-r5a", "ok", "meta: integer literal -0 (the double -0)", blob=blob, text=json.dumps(o).replace('"@Z@"', "-0"))
    o = renamed(copy.deepcopy(obj), blob, "v-r5b")
    o["meta"] = {"__proto__": {"a": 1}, "b": 2}
    o["app"] = {"__proto__": 5, "constructor": {"x": 1}}
    add("v-r5b", "ok", "meta / app with the keys __proto__ and constructor", obj=o, blob=blob)
    o = renamed(copy.deepcopy(obj), blob, "v-r6")
    o["norm"]["eps"] = 2.0 ** -126
    add("v-r6", "ok", "eps = 2^-126 (the smallest allowed)", obj=o, blob=blob)
    vvalid = [("v-pooled", base["pooled"]), ("v-ctx", base["ctx"]), ("v-d1", base["d1"]), ("v-mlp", base["mlp"]), ("v-mlp0", base["mlp0"])]
    for k, (ob, bl) in vvalid:
        o = copy.deepcopy(ob)
        o["version"] = 1.0
        valid(f"{k} with version 1.0", o, bl)
        valid(f"{k} keys in reverse order", {kk: ob[kk] for kk in reversed(list(ob))}, bl)
        o = copy.deepcopy(ob)
        del o["name"]
        o["meta"] = {"k": k}
        valid(f"{k} without name, with meta", o, bl)
    # more valid structures (boundaries)
    extra = []
    c = copy.deepcopy(B["kv"]); c["attention"] = {"heads": 2, "headDim": 3}; c["name"] = "hdne"; extra.append(("H*dh != d", c))  # noqa: E702
    c = copy.deepcopy(B["kv"]); c["ffn"] = {"kind": "rswiglu", "hidden": 5}; c["name"] = "rsw5"; extra.append(("rswiglu odd hidden", c))  # noqa: E702
    c = copy.deepcopy(B["kv"]); c["tokens"]["ctx"] = c["tokens"]["ctx"][:1]; c["projections"] = [c["projections"][0], c["projections"][2]]; c["name"] = "c1"; extra.append(("C = 1", c))  # noqa: E702,E501
    c = copy.deepcopy(B["kv"]); c["attention"]["bias"] = False; c["ffn"]["bias"] = False; c["projections"] = [dict(p, bias=False) for p in c["projections"]]; c["name"] = "nobias"; extra.append(("no biases", c))  # noqa: E702,E501
    c = copy.deepcopy(B["pooled"]); c["typeEmbedding"] = True; c["name"] = "pooled2"; extra.append(("token without parts + both heads", c))  # noqa: E702
    c = copy.deepcopy(B["mlp"]); c["hidden"] = [1, 1]; c["act"] = "rsilu"; c["name"] = "mlp11"; extra.append(("MLP widths 1", c))  # noqa: E702
    c = copy.deepcopy(B["kv"]); c["layers"] = 3; c["attention"] = {"heads": 4, "headDim": 1}; c["name"] = "L3"; extra.append(("3 layers, dh 1", c))  # noqa: E702
    c = copy.deepcopy(B["kv"]); c["inputs"]["ctx"] = 50; c["name"] = "wide"; extra.append(("input wider than read", c))  # noqa: E702
    c = copy.deepcopy(B["kv"]); c["norm"] = {"eps": 0.1}; c["ffn"] = {"kind": "swiglu"}; c["name"] = "sw"; extra.append(("swiglu default hidden, eps 0.1", c))  # noqa: E702
    for i, (what, c) in enumerate(extra):
        jp, ob, bl = write_valid(f"v-x{i}", c, 300 + i)
        CASES.append({"id": f"v-x{i}", "file": f"v-x{i}.json", "expect": "ok", "what": what})
    # ---- invalid: schema-driven
    n = 0
    for k in ("kv", "pooled", "ctx", "mlp"):
        ob, bl = base[k]
        for what, o, code in schema_mutations(k, ob, bl):
            n += 1
            i = f"s{n:03d}"
            add(i, code, f"{k}: {what}", obj=renamed(o, bl, i), blob=bl)
    # ---- invalid: hand-written
    h = 0

    def bad(code, what, o=None, text=None, raw=None, b=None):
        nonlocal h
        h += 1
        i = f"h{h:03d}"
        if o is not None and b is not None:
            o = renamed(o, b, i)
        add(i, code, what, obj=o, text=text, raw=raw, blob=b, binname=(o["weights"].get("file") if o is not None and isinstance(o.get("weights"), dict) else None))
    good = json.dumps(renamed(obj, blob, "zz"), ensure_ascii=False)
    # layer 0: text
    bad("E_FORMAT", "BOM", raw=b"\xef\xbb\xbf" + good.encode())
    bad("E_FORMAT", "invalid UTF-8 in a string", raw=good.encode().replace(b'"tiny-kv"', b'"tiny-\xff\xfe"'))
    bad("E_FORMAT", "overlong UTF-8", raw=good.encode().replace(b'"tiny-kv"', b'"tiny-\xc0\xaf"'))
    bad("E_FORMAT", "NaN literal", text=good.replace('"eps": 1e-05', '"eps": NaN'))
    bad("E_FORMAT", "Infinity literal", text=good.replace('"eps": 1e-05', '"eps": Infinity'))
    bad("E_FORMAT", "duplicate top-level key", text=good.replace('"d": 4,', '"d": 4, "d": 4,'))
    bad("E_FORMAT", "duplicate key in meta", text=good[:-1] + ', "meta": {"a": 1, "a": 2}}')
    bad("E_FORMAT", "duplicate key, escaped spelling", text=good.replace('"d": 4,', '"d": 4, "\\u0064": 4,'))
    deep = "[" * 64 + "]" * 64
    bad("E_FORMAT", "nesting depth 65 (meta)", text=good[:-1] + ', "meta": ' + deep + '}')
    bad("E_FORMAT", "trailing garbage", text=good + " x")
    bad("E_FORMAT", "two objects", text=good + good)
    bad("E_FORMAT", "unterminated", text=good[:-3])
    bad("E_FORMAT", "raw control character in a string", text=good.replace('"tiny-kv"', '"tiny\x01kv"'))
    bad("E_FORMAT", "single quotes", text=good.replace('"tiny-kv"', "'tiny-kv'"))
    bad("E_FORMAT", "trailing comma", text=good[:-1] + ",}")
    bad("E_FORMAT", "leading zero number", text=good.replace('"d": 4', '"d": 04'))
    bad("E_FORMAT", "empty file", text="")
    # layer 1: head
    o = copy.deepcopy(obj); o["format"] = "nnx"; bad("E_FORMAT", "format wrong", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); del o["format"]; bad("E_FORMAT", "format missing", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["format"] = 1; bad("E_FORMAT", "format not a string", o, b=blob)  # noqa: E702
    bad("E_FORMAT", "top level is an array", text="[1, 2]")
    bad("E_FORMAT", "top level is a string", text='"nnx-tfm"')
    bad("E_FORMAT", "top level null", text="null")
    bad("E_SCHEMA", "version 1e400", text=good.replace('"version": 1,', '"version": 1e400,'))
    for v, code in (("1", "E_SCHEMA"), (1.5, "E_SCHEMA"), (True, "E_SCHEMA"), (2, "E_VERSION"), (0, "E_VERSION"), (None, "E_SCHEMA")):
        o = copy.deepcopy(obj); o["version"] = v; bad(code, f"version {v!r}", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); del o["version"]; bad("E_SCHEMA", "version missing", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["kind"] = "transformer"; bad("E_SCHEMA", "kind unknown", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); del o["kind"]; bad("E_SCHEMA", "kind missing", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["kind"] = 1; bad("E_SCHEMA", "kind not a string", o, b=blob)  # noqa: E702
    # numbers: 1e400 in an integer field, huge integer literal
    bad("E_SCHEMA", "d = 1e400", text=good.replace('"d": 4', '"d": 1e400'))
    bad("E_SCHEMA", "d = 400-digit integer literal (= Infinity as a double)", text=good.replace('"d": 4', '"d": 1' + "0" * 400))
    bad("E_VALUE", "d = 10^20 (an integer, out of range)", text=good.replace('"d": 4', '"d": 100000000000000000000'))
    bad("E_VALUE", "eps = 1e400 (Infinity)", text=good.replace('"eps": 1e-05', '"eps": 1e400'))
    bad("E_SCHEMA", "d = 5000-digit integer literal (Python reads it without the int() digit limit: Infinity)", text=good.replace('"d": 4', '"d": 1' + "0" * 4999))
    bad("E_VALUE", "d = -0 (an integer literal, below the minimum)", text=good.replace('"d": 4', '"d": -0'))
    bad("E_VALUE", "eps = 2^-127 (below 2^-126)", text=good.replace('"eps": 1e-05', '"eps": 5.877471754111438e-39'))
    bad("E_VALUE", "eps = 1e-300", text=good.replace('"eps": 1e-05', '"eps": 1e-300'))
    bad("E_VALUE", "eps = 2.4703282292062328e-324 (rounds to 5e-324)", text=good.replace('"eps": 1e-05', '"eps": 2.4703282292062328e-324'))
    # layer 3: cross-field rules
    o = copy.deepcopy(obj); o["projections"][1]["name"] = "a"; bad("E_SCHEMA", "duplicate projection name", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["tokens"]["ctx"][1]["name"] = "t0"; bad("E_SCHEMA", "duplicate token name", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["tokens"]["cand"]["name"] = "t2"; bad("E_SCHEMA", "candidate token name equals a context token's", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["tokens"]["ctx"][0]["parts"][0]["proj"] = "nope"; bad("E_SCHEMA", "part refers to no projection", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["attention"] = {"heads": 3}; bad("E_SCHEMA", "headDim missing, d % heads != 0", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); del o["inputs"]["cand"]; bad("E_SCHEMA", "inputs.cand missing with a candidate token", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); del o["outputs"]["cand"]; bad("E_SCHEMA", "outputs.cand missing with a candidate token", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); del o["tokens"]["cand"]; bad("E_SCHEMA", "tokens.cand missing, inputs.cand / outputs.cand present", o, b=blob)  # noqa: E702
    oc, bc = base["ctx"]
    o = copy.deepcopy(oc); o["outputs"] = {}; bad("E_SCHEMA", "context-only model without outputs.ctx", o, b=bc)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["base64"] = ""; bad("E_SCHEMA", "weights.file and weights.base64", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); del o["weights"]["file"]; bad("E_SCHEMA", "neither weights.file nor weights.base64", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["attention"] = {"heads": 256, "headDim": 65}; bad("E_VALUE", "heads * headDim > 16384", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["tokens"]["ctx"][0]["parts"][0]["cols"] = [[-1, 2]]; bad("E_VALUE", "cols a < 0", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["tokens"]["ctx"][0]["parts"][0]["cols"] = [[3, 3]]; bad("E_VALUE", "cols a == b", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["tokens"]["ctx"][0]["parts"][0]["cols"] = [[3, 0]]; bad("E_VALUE", "cols a > b", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["tokens"]["ctx"][2]["parts"][0]["cols"] = [[7, 11]]; bad("E_VALUE", "cols b > inputs.ctx", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["tokens"]["cand"]["parts"][0]["cols"] = [[1, 4]]; bad("E_VALUE", "candidate cols b > inputs.cand", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["tokens"]["ctx"][0]["parts"][0]["cols"] = [[0, 2]]; bad("E_VALUE", "cols width != projection in", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["tokens"]["ctx"][0]["parts"][0]["cols"] = [[0, 1], [1, 2], [2, 4]]; bad("E_VALUE", "multi-range width != in", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["projections"].append({"name": "dead", "in": 2, "bias": True}); bad("E_VALUE", "projection never used", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["typeEmbedding"] = False; o["tokens"]["ctx"][0]["parts"] = []; bad("E_VALUE", "token without parts, no typeEmbedding", o, b=blob)  # noqa: E702,E501
    o = copy.deepcopy(obj); o["tokens"]["cand"]["parts"] = []; o["projections"] = o["projections"][:2]; bad("E_VALUE", "candidate token without parts", o, b=blob)  # noqa: E702,E501
    o = copy.deepcopy(obj); o["d"] = 4096; o["layers"] = 256; o["attention"] = {"heads": 64}; bad("E_VALUE", "more than 2^28 parameters", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["d"] = 16; o["attention"] = {"heads": 256, "headDim": 64}; o["layers"] = 16  # noqa: E702
    ctxs = [{"name": f"n{i}", "parts": [{"proj": "a", "cols": [[0, 3]]}]} for i in range(600)] + o["tokens"]["ctx"][1:]
    o["tokens"]["ctx"] = ctxs
    bad("E_VALUE", "KV cache > 2^30 bytes", o, b=blob)
    o = copy.deepcopy(obj); o["d"] = 1024; o["layers"] = 20; o["attention"] = {"heads": 16}; del o["weights"]["file"]; o["weights"]["base64"] = ""  # noqa: E702
    bad("E_VALUE", "embedded base64 for a model over 256 MiB", o)
    # §4.3 weights
    for k, v, code in (("dtype", "f16", "E_UNSUPPORTED"), ("endian", "big", "E_UNSUPPORTED"), ("align", 32, "E_UNSUPPORTED"), ("file", "a/b.bin", "E_SCHEMA"),
                       ("file", "..x.bin", "E_SCHEMA"), ("file", "", "E_SCHEMA"), ("file", "名.bin", "E_SCHEMA"), ("sha256", "A" * 64, "E_SCHEMA"), ("sha256", "0" * 63, "E_SCHEMA"),
                       ("bytes", "x", "E_SCHEMA")):
        o = copy.deepcopy(obj); o["weights"][k] = v  # noqa: E702
        bad(code, f"weights.{k} = {v!r}", o, b=blob if k != "file" else None)
        if k == "file":
            CASES[-1]["note"] = "no binary written"
    T = obj["weights"]["tensors"]
    o = copy.deepcopy(obj); o["weights"]["tensors"][0]["name"] = "proj.zz.weight"; bad("E_SHAPE", "tensor name", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["tensors"][0]["shape"] = [3, 4]; bad("E_SHAPE", "tensor shape", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["tensors"][1]["offset"] += 64; bad("E_SHAPE", "tensor offset", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["tensors"].pop(); bad("E_SHAPE", "a tensor missing", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["tensors"][0], o["weights"]["tensors"][1] = T[1], T[0]; bad("E_SHAPE", "tensors out of order", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["tensors"].append(dict(T[-1], name="extra")); bad("E_SHAPE", "an extra tensor", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["bytes"] += 64; bad("E_SHAPE", "bytes wrong", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["tensors"][0]["shape"] = "4x3"; bad("E_SCHEMA", "tensor shape not an array", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["tensors"][0]["offset"] = "0"; bad("E_SCHEMA", "tensor offset a string", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["tensors"][0]["name"] = 3; bad("E_SCHEMA", "tensor name a number", o, b=blob)  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["tensors"][0]["bogus"] = 1; bad("E_SCHEMA", "tensor entry unknown key", o, b=blob)  # noqa: E702
    bad("E_FORMAT", "binary truncated", copy.deepcopy(obj), b=blob[:-4])
    bad("E_FORMAT", "binary one byte longer", copy.deepcopy(obj), b=blob + b"\0")
    t0 = obj["weights"]["tensors"]
    end0 = t0[0]["offset"] + 4 * int(np.prod(t0[0]["shape"]))
    padded = bytearray(blob); padded[end0] = 1  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["sha256"] = sha(bytes(padded)); bad("E_FORMAT", "padding byte not 0", o, b=bytes(padded))  # noqa: E702
    o = copy.deepcopy(obj); o["weights"]["sha256"] = "0" * 64; bad("E_CHECKSUM", "sha256 wrong", o, b=blob)  # noqa: E702
    for v, nm in ((float("nan"), "NaN"), (float("inf"), "Inf"), (float("-inf"), "-Inf")):
        nb = bytearray(blob); nb[0:4] = struct.pack("<f", v)  # noqa: E702
        o = copy.deepcopy(obj); o["weights"]["sha256"] = sha(bytes(nb)); bad("E_NONFINITE", f"{nm} weight", o, b=bytes(nb))  # noqa: E702
    # base64
    ob64 = json.loads(open(os.path.join(OUT, "v-kv-b64.json"), encoding="utf-8").read())
    s64 = ob64["weights"]["base64"]
    ob64p = next(o for o in (json.loads(open(os.path.join(OUT, f), encoding="utf-8").read()) for f in ("v-kv-b64.json", "v-mlp0-b64.json"))
                 if o["weights"]["base64"].endswith("="))
    sp = ob64p["weights"]["base64"]
    q = len(sp) - len(sp.rstrip("=")) + 1  # the last data character: it carries 4 (==) or 2 (=) zero bits
    o = copy.deepcopy(ob64p)
    o["weights"]["base64"] = sp[:-q] + B64[B64.index(sp[-q]) | 1] + sp[len(sp) - q + 1:]
    bad("E_FORMAT", "base64 nonzero trailing bits", o)
    for what, s2 in (("illegal character", s64[:10] + "*" + s64[11:]), ("length not a multiple of 4", s64[:-1]), ("whitespace", s64[:8] + "\n" + s64[8:]),
                     ("padding in the middle", s64[:4] + "====" + s64[8:]),
                     ("url-safe alphabet", s64.replace("+", "-").replace("/", "_") if ("+" in s64 or "/" in s64) else s64[:5] + "-" + s64[6:])):
        o = copy.deepcopy(ob64); o["weights"]["base64"] = s2; bad("E_FORMAT", f"base64 {what}", o)  # noqa: E702
    # 1.1.0 (DESIGN.md §2.7): rswiglu files of nnx-tfm < 1.1.0 (the double gate) are refused by all three loaders: meta.producer
    # "nnx-tfm X.Y.Z" < 1.1.0, or meta.fit without meta.producer (fit.py's exports before 1.1.0); everything else is accepted
    gid = 0

    def guard(expect, what, k, meta):
        nonlocal gid
        gid += 1
        i = f"g{gid:02d}"
        ob, bl = base[k]
        o = renamed(copy.deepcopy(ob), bl, i)
        o["meta"] = meta
        add(i, expect, f"{k}: {what}", obj=o, blob=bl)
    U = "E_UNSUPPORTED"
    guard(U, "rswiglu, meta.producer nnx-tfm 1.0.0", "pooled", {"producer": "nnx-tfm 1.0.0"})
    guard(U, "rswiglu, meta.producer nnx-tfm 1.0.9 (with a suffix)", "pooled", {"note": 1, "producer": "nnx-tfm 1.0.9 (python)"})
    guard(U, "rswiglu, meta.producer nnx-tfm 0.12.3", "pooled", {"producer": "nnx-tfm 0.12.3"})
    guard(U, "rswiglu, meta.producer nnx-tfm 1.0.0-rc1", "d1", {"producer": "nnx-tfm 1.0.0-rc1"})
    guard(U, "rswiglu, meta.fit without meta.producer (fit.py before 1.1.0)", "pooled", {"fit": {"version": "1.1.0", "step": 10}})
    guard(U, "rswiglu (hidden 1), meta.fit without meta.producer", "d1", {"fit": {}})
    guard("ok", "rswiglu, meta.producer nnx-tfm 1.1.0", "pooled", {"producer": "nnx-tfm 1.1.0"})
    guard("ok", "rswiglu, meta.producer nnx-tfm 1.10.0", "pooled", {"producer": "nnx-tfm 1.10.0"})
    guard("ok", "rswiglu, meta.producer nnx-tfm 2.0.0", "pooled", {"producer": "nnx-tfm 2.0.0"})
    guard("ok", "rswiglu, meta.producer nnx-tfm 1.1.0 and meta.fit", "pooled", {"producer": "nnx-tfm 1.1.0", "fit": {"version": "1.1.0"}})
    guard("ok", "rswiglu, meta.producer not of the form X.Y.Z (nnx-tfm 1.0)", "pooled", {"producer": "nnx-tfm 1.0"})
    guard("ok", "rswiglu, meta.producer with a 10-digit part", "pooled", {"producer": "nnx-tfm 1.0.0000000001"})
    guard("ok", "rswiglu, meta.producer of another tool", "pooled", {"producer": "other 1.0.0"})
    guard("ok", "rswiglu, meta.producer a number", "pooled", {"producer": 100, "fit": {}})
    guard("ok", "rswiglu, meta.fit not an object", "pooled", {"fit": "x"})
    guard("ok", "rswiglu, meta not an object", "pooled", ["nnx-tfm 1.0.0", {"fit": {}}])
    guard("ok", "relu, meta.producer nnx-tfm 1.0.0 (only rswiglu changed)", "kv", {"producer": "nnx-tfm 1.0.0"})
    guard("ok", "swiglu, meta.fit without meta.producer", "ctx", {"fit": {}})
    guard("ok", "MLP rsilu, meta.producer nnx-tfm 1.0.0 (the MLP's rsilu is unchanged)", "mlp0", {"producer": "nnx-tfm 1.0.0"})
    # 1.2.0 (DESIGN.md §2.7): ffn.kind "qswiglu", the default; a file without ffn.kind (or without ffn) is a qswiglu model
    qc = copy.deepcopy(B["pooled"])
    qc["ffn"] = {"kind": "qswiglu"}
    qc["name"] = "tiny-q"
    jp, qobj, qbl = write_valid("v-q", qc, 400)
    assert qobj["ffn"] == {"kind": "qswiglu", "hidden": 8, "bias": True}, qobj["ffn"]  # write_model writes the kind explicitly
    CASES.append({"id": "v-q", "file": "v-q.json", "expect": "ok", "what": "canonical qswiglu (pooled structure)"})
    qid = 0

    def qcase(expect, what, o, b=qbl):
        nonlocal qid
        qid += 1
        i = f"q{qid:02d}"
        add(i, expect, what, obj=renamed(o, b, i) if b is not None else o, blob=b)
    o = copy.deepcopy(qobj); del o["ffn"]["kind"]; qcase("ok", "qswiglu file without ffn.kind (the default)", o)  # noqa: E702
    o = copy.deepcopy(qobj); del o["ffn"]; qcase("ok", "qswiglu file without ffn (all defaults)", o)  # noqa: E702
    o = copy.deepcopy(qobj); o["meta"] = {"producer": "nnx-tfm 1.0.0"}; qcase("ok", "qswiglu, meta.producer nnx-tfm 1.0.0 (the 1.1.0 guard is rswiglu only)", o)  # noqa: E702
    o = copy.deepcopy(qobj); o["meta"] = {"fit": {}}; qcase("ok", "qswiglu, meta.fit without meta.producer", o)  # noqa: E702
    o = copy.deepcopy(qobj); o["meta"] = {"producer": "nnx-tfm 1.1.0"}; del o["ffn"]["kind"]; qcase("ok", "no ffn.kind, meta.producer nnx-tfm 1.1.0: read as qswiglu (DESIGN.md §2.7)", o)  # noqa: E702,E501
    o = copy.deepcopy(qobj); o["ffn"]["kind"] = "QSwiGLU"; qcase("E_VALUE", "ffn.kind QSwiGLU (names are case-sensitive)", o)  # noqa: E702
    o = copy.deepcopy(qobj); o["ffn"]["kind"] = "qsilu"; qcase("E_VALUE", "ffn.kind qsilu (the activation, not an FFN kind)", o)  # noqa: E702
    o = copy.deepcopy(qobj); o["ffn"]["kind"] = "qswiglu "; qcase("E_VALUE", "ffn.kind with a trailing space", o)  # noqa: E702
    o = copy.deepcopy(qobj); o["ffn"]["hidden"] = 9; qcase("E_SHAPE", "qswiglu, hidden 9 with the tensors of hidden 8", o)  # noqa: E702
    mo, mb = base["mlp0"]
    # 1.4.0: act qsilu is an MLP activation (it was E_VALUE in 1.2.0 / 1.3.0)
    o = copy.deepcopy(mo); o["act"] = "qsilu"; qcase("ok", "MLP act qsilu (1.4.0; E_VALUE before)", o, mb)  # noqa: E702
    qd = copy.deepcopy(B["d1"]); qd["ffn"] = {"kind": "qswiglu", "hidden": 1}; qd["name"] = "d1q"
    write_valid("v-d1q", qd, 401)
    CASES.append({"id": "v-d1q", "file": "v-d1q.json", "expect": "ok", "what": "qswiglu, d = 1, hidden 1"})
    qk = copy.deepcopy(B["kv"]); qk["ffn"] = {"kind": "qswiglu", "hidden": 13}; qk["name"] = "kvq13"
    write_valid("v-kvq", qk, 402, embed=True)
    CASES.append({"id": "v-kvq", "file": "v-kvq.json", "expect": "ok", "what": "qswiglu hidden 13, embedded base64"})
    # 1.4.0: the MLP activation qsilu (cases after all others: the ids and files above stay)
    o = copy.deepcopy(mo); o["act"] = "QSiLU"; qcase("E_VALUE", "MLP act QSiLU (names are case-sensitive)", o, mb)  # noqa: E702
    o = copy.deepcopy(mo); o["act"] = "qswiglu"; qcase("E_VALUE", "MLP act qswiglu (an FFN kind, not an MLP activation)", o, mb)  # noqa: E702
    mq = copy.deepcopy(B["mlp"]); mq["hidden"] = [5, 3]; mq["act"] = "qsilu"; mq["name"] = "mlpq"
    write_valid("v-mq", mq, 403)
    CASES.append({"id": "v-mq", "file": "v-mq.json", "expect": "ok", "what": "canonical MLP with act qsilu (1.4.0)"})
    # 1.5.0: norm.kind rmsnorm and norm.bias (cases after all others: the ids and files above stay)
    rk = copy.deepcopy(B["kv"]); rk["norm"] = {"kind": "rmsnorm"}; rk["name"] = "tiny-rms"  # noqa: E702
    jp, robj, rbl = write_valid("v-rms", rk, 874760)
    CASES.append({"id": "v-rms", "file": "v-rms.json", "expect": "ok", "what": "canonical rmsnorm without bias (kv structure)"})
    rp = copy.deepcopy(B["pooled"]); rp["norm"] = {"kind": "rmsnorm", "bias": True}; rp["name"] = "tiny-rmsb"  # noqa: E702
    jp, rbobj, rbbl = write_valid("v-rmsb", rp, 605094)
    assert rbobj["norm"] == {"kind": "rmsnorm", "eps": 1e-05, "bias": True}, rbobj["norm"]
    CASES.append({"id": "v-rmsb", "file": "v-rmsb.json", "expect": "ok", "what": "canonical rmsnorm with bias (pooled structure)"})
    rc = copy.deepcopy(B["ctx"]); rc["norm"] = {"kind": "rmsnorm", "bias": False, "eps": 0.001}; rc["name"] = "tiny-rms-ctx"  # noqa: E702
    jp, rcobj, _ = write_valid("v-rms-ctx", rc, 881483)
    assert rcobj["norm"] == {"kind": "rmsnorm", "eps": 0.001}, rcobj["norm"]  # bias false is the default: not written
    CASES.append({"id": "v-rms-ctx", "file": "v-rms-ctx.json", "expect": "ok", "what": "rmsnorm, bias false given, eps 0.001 (context-only structure)"})
    rd = copy.deepcopy(B["d1"]); rd["norm"] = {"kind": "rmsnorm"}; rd["name"] = "d1-rms"  # noqa: E702
    write_valid("v-rms-d1", rd, 804035)
    CASES.append({"id": "v-rms-d1", "file": "v-rms-d1.json", "expect": "ok", "what": "rmsnorm without bias, d = 1"})
    re64 = copy.deepcopy(B["kv"]); re64["norm"] = {"kind": "rmsnorm", "bias": True}; re64["name"] = "tiny-rmsb64"  # noqa: E702
    write_valid("v-rmsb-b64", re64, 445428, embed=True)
    CASES.append({"id": "v-rmsb-b64", "file": "v-rmsb-b64.json", "expect": "ok", "what": "rmsnorm with bias, embedded base64 (kv structure)"})
    n = 0
    for k, (ob, bl) in (("rms", (robj, rbl)), ("rmsb", (rbobj, rbbl))):
        for what, o, code in schema_mutations(k, ob, bl):
            n += 1
            i = f"rs{n:03d}"
            add(i, code, f"{k}: {what}", obj=renamed(o, bl, i), blob=bl)
    nid = 0

    def ncase(expect, what, o, b):
        nonlocal nid
        nid += 1
        i = f"n{nid:02d}"
        add(i, expect, what, obj=renamed(o, b, i), blob=b)
    o = copy.deepcopy(obj); o["norm"]["bias"] = True; ncase("ok", "layernorm with bias true written out (the default; canonical without bias)", o, blob)  # noqa: E702
    o = copy.deepcopy(obj); o["norm"]["bias"] = False; ncase("E_UNSUPPORTED", "layernorm with bias false (not built)", o, blob)  # noqa: E702
    o = copy.deepcopy(obj); del o["norm"]["kind"]; o["norm"]["bias"] = True; ncase("ok", "norm {bias: true} without kind (layernorm, the default)", o, blob)  # noqa: E702,E501
    o = copy.deepcopy(obj); del o["norm"]["kind"]; o["norm"]["bias"] = False; ncase("E_UNSUPPORTED", "norm {bias: false} without kind (layernorm without bias)", o, blob)  # noqa: E702,E501
    o = copy.deepcopy(robj); o["norm"]["bias"] = False; ncase("ok", "rmsnorm with bias false written out (the default)", o, rbl)  # noqa: E702
    o = copy.deepcopy(robj); o["norm"]["bias"] = "true"; ncase("E_SCHEMA", "rmsnorm bias as a string", o, rbl)  # noqa: E702
    o = copy.deepcopy(robj); o["norm"]["bias"] = None; ncase("E_SCHEMA", "rmsnorm bias null", o, rbl)  # noqa: E702
    o = copy.deepcopy(robj); o["norm"]["kind"] = "RMSNorm"; ncase("E_VALUE", "norm.kind RMSNorm (names are case-sensitive)", o, rbl)  # noqa: E702
    o = copy.deepcopy(robj); o["norm"]["kind"] = "rms"; ncase("E_VALUE", "norm.kind rms", o, rbl)  # noqa: E702
    o = copy.deepcopy(robj); o["norm"]["kind"] = "rmsnorm "; ncase("E_VALUE", "norm.kind 'rmsnorm ' (trailing space)", o, rbl)  # noqa: E702
    o = copy.deepcopy(obj); o["norm"]["kind"] = "rmsnorm"; ncase("E_SHAPE", "rmsnorm without bias and the LayerNorm tensors", o, blob)  # noqa: E702
    o = copy.deepcopy(robj); o["norm"]["bias"] = True; ncase("E_SHAPE", "rmsnorm with bias and the bias-off tensors", o, rbl)  # noqa: E702
    o = copy.deepcopy(robj); o["norm"]["gain"] = 1.0; ncase("E_SCHEMA", "norm.gain (unknown key) in an rmsnorm block", o, rbl)  # noqa: E702
    o = copy.deepcopy(robj); o["norm"]["eps"] = 0; o["norm"]["bias"] = "x"; ncase("E_VALUE", "rmsnorm, eps 0 and bias 'x' (eps is walked before bias)", o, rbl)  # noqa: E702,E501
    o = copy.deepcopy(robj); o["norm"]["eps"] = 2.0 ** -126; ncase("ok", "rmsnorm, eps 2^-126", o, rbl)  # noqa: E702
    o = copy.deepcopy(robj); o["norm"]["eps"] = 2.0 ** -127; ncase("E_VALUE", "rmsnorm, eps 2^-127", o, rbl)  # noqa: E702
    o = copy.deepcopy(obj); o["norm"]["bias"] = False; o["projections"][1]["name"] = "a"; ncase("E_SCHEMA", "layernorm bias false and a duplicate projection name (layer 3 step 7 first)", o, blob)  # noqa: E702,E501
    o = copy.deepcopy(obj); o["norm"]["bias"] = False; o["ffn"]["kind"] = "nonsense"; ncase("E_VALUE", "layernorm bias false and ffn.kind nonsense (layer 2 first)", o, blob)  # noqa: E702,E501
    # 1.6.0: the MLP activation tanh (cases after all others: the ids and files above stay)
    mt = copy.deepcopy(B["mlp"]); mt["act"] = "tanh"; mt["name"] = "mlpt"  # noqa: E702
    jp, tobj, tbl = write_valid("v-mt", mt, 160601)
    assert tobj["act"] == "tanh", tobj["act"]
    CASES.append({"id": "v-mt", "file": "v-mt.json", "expect": "ok", "what": "canonical MLP with act tanh (1.6.0; E_VALUE before)"})
    tid = 0

    def tcase(expect, what, o, b):
        nonlocal tid
        tid += 1
        i = f"t{tid:02d}"
        add(i, expect, what, obj=renamed(o, b, i), blob=b)
    o = copy.deepcopy(tobj); o["act"] = "Tanh"; tcase("E_VALUE", "MLP act Tanh (names are case-sensitive)", o, tbl)  # noqa: E702
    o = copy.deepcopy(tobj); o["act"] = "TANH"; tcase("E_VALUE", "MLP act TANH (names are case-sensitive)", o, tbl)  # noqa: E702
    o = copy.deepcopy(qobj); o["ffn"]["kind"] = "tanh"; tcase("E_VALUE", "ffn.kind tanh (an MLP activation, not an FFN kind)", o, qbl)  # noqa: E702
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump(CASES, f, indent=0, ensure_ascii=False)
    nv = sum(1 for c in CASES if c["expect"] == "ok")
    print(json.dumps({"valid": nv, "invalid": len(CASES) - nv, "codes": sorted({c["expect"] for c in CASES})}))


if __name__ == "__main__":
    main()
