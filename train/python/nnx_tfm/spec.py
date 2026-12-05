"""nnx-tfm format v1: strict parsing, validation (DESIGN.md §2.5), canonical form, tensor layout (§2.6, §4.1), modelId (§4.4).

No torch here (the converter and the tests use this module without torch). Field tables come from ../../../common/spec/schema.json,
the same file infer/js/tfm.js embeds. Error codes and the check order are the same as in infer/js/tfm.js (common/tests/t1 checks it).
"""

import copy
import hashlib
import json
import math
import os
import re
import struct

__all__ = ["NnxError", "SCHEMA", "parse_bytes", "parse_text", "validate", "validate_object", "layout_of", "identity_text",
           "model_id", "value_dump", "b64decode_strict", "b64encode", "f64hex", "ffn_gate", "DEFAULT_FFN_KIND", "FFN_KINDS",
           "MLP_ACTS", "DEFAULT_MLP_ACT", "NORM_KINDS", "DEFAULT_NORM_KIND", "NORM_BIAS_DEFAULT", "norm_bias"]

_HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA_PATH = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "common", "spec", "schema.json"))
with open(SCHEMA_PATH, "rb") as _f:
    SCHEMA = json.loads(_f.read().decode("utf-8"))
LIM = SCHEMA["limits"]
VERSION = "1.7.0"  # the library version (nnx_tfm.__version__, infer/js/tfm.js VERSION, C NNX_VERSION_STRING); written into meta.producer


def _ffn_kind_field():
    ffn = next(f for f in SCHEMA["tfm"]["fields"] if f["key"] == "ffn")
    return next(f for f in ffn["fields"] if f["key"] == "kind")


# the FFN kinds and the default of ffn.kind, read from the schema (the one place that states them; 1.2.0: qswiglu)
FFN_KINDS = tuple(_ffn_kind_field()["enum"])
DEFAULT_FFN_KIND = _ffn_kind_field()["default"]
# the MLP activations and the default of act, from the schema too (1.4.0: qsilu added; 1.6.0: tanh; the default stays relu)
MLP_ACTS = tuple(next(f for f in SCHEMA["mlp"]["fields"] if f["key"] == "act")["enum"])
DEFAULT_MLP_ACT = next(f for f in SCHEMA["mlp"]["fields"] if f["key"] == "act")["default"]


def _norm_field(key):
    norm = next(f for f in SCHEMA["tfm"]["fields"] if f["key"] == "norm")
    return next(f for f in norm["fields"] if f["key"] == key)


# the norm kinds, the default kind and the kind-dependent default of norm.bias, from the schema too (1.5.0: rmsnorm, norm.bias)
NORM_KINDS = tuple(_norm_field("kind")["enum"])                    # ("layernorm", "rmsnorm") since 1.5.0
DEFAULT_NORM_KIND = _norm_field("kind")["default"]
NORM_BIAS_DEFAULT = dict(_norm_field("bias")["defaultByKind"])     # {"layernorm": True, "rmsnorm": False}
NORM_BIAS_UNSUPPORTED = {k: tuple(v) for k, v in _norm_field("bias").get("unsupportedByKind", {}).items()}


def norm_bias(c):
    """canonical tfm config -> whether its norm has a bias (the key, else the kind's default)."""
    return c["norm"].get("bias", NORM_BIAS_DEFAULT[c["norm"]["kind"]])
PAT = {k: re.compile(v) for k, v in SCHEMA["patterns"].items()}


class NnxError(Exception):
    """code: 'E_FORMAT', 'E_VERSION', 'E_SCHEMA', 'E_VALUE', 'E_SHAPE', 'E_CHECKSUM', 'E_NONFINITE', 'E_UNSUPPORTED', 'E_ARG', 'E_STATE'."""

    def __init__(self, code, path, message):
        super().__init__(f"{code}{' at ' + path if path else ''}: {message}")
        self.code = code
        self.path = path or ""


def _fail(code, path, msg):
    raise NnxError(code, path, msg)


def _join(p, k):
    return f"{p}.{k}" if p else k


# ---------------------------------------------------------------- text level (§2.5 layer 0)
class _Dup(Exception):
    pass


def _pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise _Dup(k)
        d[k] = v
    return d


def _bad_constant(name):
    raise ValueError(f"{name} is not JSON")


def _parse_int(s):
    """JSON integer literal -> the value every reader sees (§2.1; review R4, R5). Python's int() refuses more than 4300 digits
    (E_FORMAT, while JS and C read +-inf), and '-0' would become the integer 0 (JS and C read the double -0). So: '-0' is -0.0,
    literals of more than 4000 characters are floats (float() has no digit limit and rounds correctly: +-inf here), the rest
    stay exact ints (compared as doubles by _as_double)."""
    if s == "-0":
        return -0.0
    if len(s) > 4000:
        return float(s)
    return int(s)


def _depth_ok(v, limit):
    """Iterative nesting depth check (arrays and objects, outermost = 1)."""
    stack = [(v, 1)]
    while stack:
        x, d = stack.pop()
        if isinstance(x, (dict, list)):
            if d > limit:
                return False
            it = x.values() if isinstance(x, dict) else x
            for y in it:
                if isinstance(y, (dict, list)):
                    stack.append((y, d + 1))
    return True


def parse_text(text):
    """JSON text (str) -> object, with the layer-0 rules. Raises NnxError('E_FORMAT')."""
    if len(text) > LIM["jsonBytes"] or (len(text) > LIM["jsonBytes"] // 3 and len(text.encode("utf-8", "surrogatepass")) > LIM["jsonBytes"]):
        _fail("E_FORMAT", "", "JSON text larger than 512 MiB")
    if text.startswith("﻿"):
        _fail("E_FORMAT", "", "byte order mark at the start")
    try:
        obj = json.loads(text, object_pairs_hook=_pairs, parse_constant=_bad_constant, parse_int=_parse_int)
    except _Dup as e:
        _fail("E_FORMAT", "", f"duplicate key {e.args[0]!r}")
    except RecursionError:
        _fail("E_FORMAT", "", f"nesting deeper than {LIM['jsonDepth']}")
    except (ValueError, TypeError) as e:
        _fail("E_FORMAT", "", f"not JSON ({str(e)[:80]})")
    if not _depth_ok(obj, LIM["jsonDepth"]):
        _fail("E_FORMAT", "", f"nesting deeper than {LIM['jsonDepth']}")
    return obj


def parse_bytes(b):
    """UTF-8 bytes -> object (BOM, invalid UTF-8, size: E_FORMAT)."""
    b = bytes(b)
    if len(b) > LIM["jsonBytes"]:
        _fail("E_FORMAT", "", "JSON text larger than 512 MiB")
    if b[:3] == b"\xef\xbb\xbf":
        _fail("E_FORMAT", "", "byte order mark at the start")
    try:
        text = b.decode("utf-8", "strict")
    except UnicodeDecodeError:
        _fail("E_FORMAT", "", "not valid UTF-8")
    return parse_text(text)


def _to_object(config):
    if isinstance(config, (bytes, bytearray, memoryview)):
        return parse_bytes(config)
    if isinstance(config, str):
        return parse_text(config)
    if isinstance(config, (dict, list)):
        if not _depth_ok(config, LIM["jsonDepth"]):
            _fail("E_FORMAT", "", f"nesting deeper than {LIM['jsonDepth']}")
        return config
    _fail("E_FORMAT", "", "config must be a dict, JSON text or UTF-8 bytes")


# ---------------------------------------------------------------- numbers: JSON numbers are doubles (§2.1)
def _as_double(v):
    """JSON number -> the double every reader sees (ints that overflow a double become +-inf, as in JS and C)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if isinstance(v, int):
        try:
            return float(v)
        except OverflowError:
            return math.inf if v > 0 else -math.inf
    return v


def _int_val(v):
    f = _as_double(v)
    if f is None or not math.isfinite(f) or f != math.floor(f):
        return None
    return int(f)


# ---------------------------------------------------------------- schema walk (§2.5 layers 1, 2)
def _resolve(f):
    if "ref" not in f:
        return f
    base = SCHEMA["defs"][f["ref"]]
    out = dict(base)
    for k, v in f.items():
        if k != "ref":
            out[k] = v
    out["type"] = base["type"]
    return out


def _walk_value(f, v, path):
    t = f["type"]
    if t == "int":
        iv = _int_val(v)
        if iv is None:
            _fail("E_SCHEMA", path, f"must be an integer, is {v!r}")
        if "enum" in f and iv not in f["enum"]:
            _fail(f.get("otherwise", "E_VALUE"), path, f"must be one of {f['enum']}, is {iv}")
        if ("min" in f and iv < f["min"]) or ("max" in f and iv > f["max"]):
            _fail("E_VALUE", path, f"must be in {f.get('min')}..{f.get('max')}, is {iv}")
        return iv
    if t == "number":
        fv = _as_double(v)
        if fv is None:
            _fail("E_SCHEMA", path, f"must be a number, is {v!r}")
        if f.get("positive") and not (fv > 0 and fv < math.inf):
            _fail("E_VALUE", path, f"must be a finite positive number, is {fv}")
        if "min" in f and fv < f["min"]:
            _fail("E_VALUE", path, f"must be >= {f['min']!r}, is {fv!r}")
        return fv
    if t == "bool":
        if v is not True and v is not False:
            _fail("E_SCHEMA", path, f"must be true or false, is {v!r}")
        return v
    if t == "string":
        if not isinstance(v, str):
            _fail("E_SCHEMA", path, f"must be a string, is {v!r}")
        if "pattern" in f and not PAT[f["pattern"]].fullmatch(v):
            _fail("E_SCHEMA", path, f"{v!r} does not match the {f['pattern']} pattern")
        if "enum" in f and v not in f["enum"]:
            if v in f.get("unsupported", []):
                _fail("E_UNSUPPORTED", path, f"{v!r} is not supported in v1")
            _fail(f.get("otherwise", "E_VALUE"), path, f"must be one of {f['enum']}, is {v!r}")
        return v
    if t == "array":
        if not isinstance(v, list):
            _fail("E_SCHEMA", path, "must be an array")
        if ("minItems" in f and len(v) < f["minItems"]) or ("maxItems" in f and len(v) > f["maxItems"]):
            _fail("E_VALUE", path, f"must have {f.get('minItems', 0)}..{f.get('maxItems')} items, has {len(v)}")
        it = _resolve(f["items"])
        return [_walk_value(it, x, f"{path}[{i}]") for i, x in enumerate(v)]
    if t == "intpair":
        if not isinstance(v, list) or len(v) != 2:
            _fail("E_SCHEMA", path, f"must be an integer pair [a, b], is {v!r}")
        a, b = _int_val(v[0]), _int_val(v[1])
        if a is None or b is None:
            _fail("E_SCHEMA", path, f"must be an integer pair [a, b], is {v!r}")
        return [a, b]
    if t == "object":
        return _walk_object(f, v, path)
    if t == "any":
        return copy.deepcopy(v)
    raise RuntimeError("schema: unknown type " + t)


def _walk_object(f, obj, path):
    if not isinstance(obj, dict):
        _fail("E_SCHEMA", path, "must be an object")
    if f.get("open"):
        return copy.deepcopy(obj)
    for k in f.get("reserved", []):
        if k in obj:
            _fail("E_UNSUPPORTED", _join(path, k), "reserved for a later version")
    known = {x["key"] for x in f["fields"]}
    for k in obj:
        if k not in known:
            _fail("E_SCHEMA", _join(path, k), "unknown key")
    out = {}
    for fld in f["fields"]:
        fs = _resolve(fld)
        p = _join(path, fld["key"])
        if fld["key"] not in obj:
            if fld.get("required"):
                _fail("E_SCHEMA", p, "missing")
            if "default" in fld:
                out[fld["key"]] = _walk_object(fs, copy.deepcopy(fld["default"]), p) if fs["type"] == "object" else copy.deepcopy(fld["default"])
            continue
        out[fld["key"]] = _walk_value(fs, obj[fld["key"]], p)
    return out


def _reorder(f, v):
    f = _resolve(f)
    if f["type"] == "object" and not f.get("open") and isinstance(v, dict):
        return {fld["key"]: _reorder(fld, v[fld["key"]]) for fld in f["fields"] if fld["key"] in v}
    if f["type"] == "array" and isinstance(v, list):
        return [_reorder(f["items"], x) for x in v]
    return v


# ---------------------------------------------------------------- cross-field rules (§2.5 layer 3)
def ffn_gate(kind):
    return 1 if kind == "relu" else 2


def _finish_tfm(c):
    pnames = {}
    for i, p in enumerate(c["projections"]):
        if p["name"] in pnames:
            _fail("E_SCHEMA", f"projections[{i}].name", f"duplicate projection name {p['name']}")
        pnames[p["name"]] = i
    toks = [(t, f"tokens.ctx[{i}]") for i, t in enumerate(c["tokens"]["ctx"])]
    if "cand" in c["tokens"]:
        toks.append((c["tokens"]["cand"], "tokens.cand"))
    tnames = set()
    for t, p in toks:
        if t["name"] in tnames:
            _fail("E_SCHEMA", p + ".name", f"duplicate token name {t['name']}")
        tnames.add(t["name"])
    for t, p in toks:
        for k, pt in enumerate(t["parts"]):
            if pt["proj"] not in pnames:
                _fail("E_SCHEMA", f"{p}.parts[{k}].proj", f"no projection named {pt['proj']}")
    A = c["attention"]
    if "headDim" not in A:
        if c["d"] % A["heads"] != 0:
            _fail("E_SCHEMA", "attention.headDim", "required when d is not a multiple of heads")
        A["headDim"] = c["d"] // A["heads"]
    has_t, has_o, has_i = "cand" in c["tokens"], "cand" in c["outputs"], "cand" in c["inputs"]
    if has_t != has_o or has_t != has_i:
        _fail("E_SCHEMA", ("inputs.cand" if has_o else "outputs.cand") if has_t else "tokens.cand",
              "tokens.cand, outputs.cand and inputs.cand must all be present or all absent")
    if not has_t and "ctx" not in c["outputs"]:
        _fail("E_SCHEMA", "outputs.ctx", "a model without candidates needs outputs.ctx")
    if ("file" in c["weights"]) == ("base64" in c["weights"]):
        _fail("E_SCHEMA", "weights", "exactly one of weights.file and weights.base64")
    if A["heads"] * A["headDim"] > LIM["headsTimesHeadDim"]:
        _fail("E_VALUE", "attention.headDim", f"heads * headDim = {A['heads'] * A['headDim']} > {LIM['headsTimesHeadDim']}")
    if "hidden" not in c["ffn"]:
        c["ffn"]["hidden"] = 2 * c["d"] if c["ffn"]["kind"] == "relu" else (4 * c["d"] + 1) // 3
    used = [False] * len(c["projections"])
    for t, p in toks:
        dim = c["inputs"]["cand"] if p == "tokens.cand" else c["inputs"]["ctx"]
        for k, pt in enumerate(t["parts"]):
            w = 0
            for r, (a, b) in enumerate(pt["cols"]):
                if a < 0 or a >= b or b > dim:
                    _fail("E_VALUE", f"{p}.parts[{k}].cols[{r}]", f"[{a}, {b}] must have 0 <= a < b <= {dim}")
                w += b - a
            pi = pnames[pt["proj"]]
            if w != c["projections"][pi]["in"]:
                _fail("E_VALUE", f"{p}.parts[{k}].cols", f"width {w} != projection {pt['proj']}.in = {c['projections'][pi]['in']}")
            used[pi] = True
    for i, p in enumerate(c["projections"]):
        if not used[i]:
            _fail("E_VALUE", f"projections[{i}]", f"projection {p['name']} is never used")
    for t, p in toks:
        if not t["parts"] and p == "tokens.cand":
            _fail("E_VALUE", p + ".parts", "the candidate token needs at least one part")
        if not t["parts"] and not c["typeEmbedding"]:
            _fail("E_VALUE", p + ".parts", "a token without parts needs typeEmbedding")
    N = c["norm"]                                                     # 15 (1.5.0): norm.bias
    if "bias" in N:
        if any(N["bias"] is u for u in NORM_BIAS_UNSUPPORTED.get(N["kind"], ())):
            _fail("E_UNSUPPORTED", "norm.bias", f"{N['kind']} with bias {N['bias']} is not supported")
        if N["bias"] is NORM_BIAS_DEFAULT[N["kind"]]:
            del N["bias"]


def _finish_mlp(c):
    if ("file" in c["weights"]) == ("base64" in c["weights"]):
        _fail("E_SCHEMA", "weights", "exactly one of weights.file and weights.base64")


# ---------------------------------------------------------------- tensor table (§2.6, §4.1)
def layout_of(c):
    """Canonical config -> dict(tensors=[{name, shape, offset, numel}], bytes, params, cacheBytes)."""
    T = []

    def add(name, shape):
        T.append({"name": name, "shape": list(shape)})

    if c["kind"] == "tfm":
        d, A = c["d"], c["attention"]
        HD = A["heads"] * A["headDim"]
        g, h = ffn_gate(c["ffn"]["kind"]), c["ffn"]["hidden"]
        nb = norm_bias(c)  # 1.5.0: <norm>.bias exists iff the norm has a bias (layernorm: always)
        for p in c["projections"]:
            add(f"proj.{p['name']}.weight", [d, p["in"]])
            if p["bias"]:
                add(f"proj.{p['name']}.bias", [d])
        if c["typeEmbedding"]:
            add("type_emb.ctx", [len(c["tokens"]["ctx"]), d])
            if "cand" in c["tokens"]:
                add("type_emb.cand", [1, d])
        for l in range(c["layers"]):
            b = f"blocks.{l}."
            add(b + "ln1.weight", [d])
            if nb:
                add(b + "ln1.bias", [d])
            add(b + "attn.qkv.weight", [3 * HD, d])
            if A["bias"]:
                add(b + "attn.qkv.bias", [3 * HD])
            add(b + "attn.proj.weight", [d, HD])
            if A["bias"]:
                add(b + "attn.proj.bias", [d])
            add(b + "ln2.weight", [d])
            if nb:
                add(b + "ln2.bias", [d])
            add(b + "ffn.ff1.weight", [g * h, d])
            if c["ffn"]["bias"]:
                add(b + "ffn.ff1.bias", [g * h])
            add(b + "ffn.ff2.weight", [d, h])
            if c["ffn"]["bias"]:
                add(b + "ffn.ff2.bias", [d])
        add("lnf.weight", [d])
        if nb:
            add("lnf.bias", [d])
        if "cand" in c["outputs"]:
            n = c["outputs"]["cand"]["n"]
            add("head.cand.weight", [n, d])
            if c["outputs"]["cand"]["pooled"]:
                add("head.cand.pool_weight", [n, d])
            add("head.cand.bias", [n])
        if "ctx" in c["outputs"]:
            add("head.ctx.weight", [c["outputs"]["ctx"]["n"], d])
            add("head.ctx.bias", [c["outputs"]["ctx"]["n"]])
    else:
        dims = [c["inputs"]["x"]] + list(c["hidden"]) + [c["outputs"]["n"]]
        for l in range(len(dims) - 1):
            add(f"mlp.{l}.weight", [dims[l + 1], dims[l]])
            if c["bias"]:
                add(f"mlp.{l}.bias", [dims[l + 1]])
    off = params = 0
    for t in T:
        t["numel"] = math.prod(t["shape"])
        t["offset"] = off
        off = -(-(off + 4 * t["numel"]) // 64) * 64
        params += t["numel"]
    cache = 0
    if c["kind"] == "tfm" and "cand" in c["tokens"]:
        A = c["attention"]
        cache = 32 + (8 * c["outputs"]["cand"]["n"] if c["outputs"]["cand"]["pooled"] else 0) + \
            c["layers"] * 2 * len(c["tokens"]["ctx"]) * A["heads"] * A["headDim"] * 4
    return {"tensors": T, "bytes": off, "params": params, "cacheBytes": cache}


def _check_limits(c, lay):
    if lay["params"] > LIM["params"]:
        _fail("E_VALUE", "", f"{lay['params']} parameters > {LIM['params']}")
    if lay["cacheBytes"] > LIM["cacheBytes"]:
        _fail("E_VALUE", "", f"KV cache {lay['cacheBytes']} bytes > {LIM['cacheBytes']}")
    if "base64" in c["weights"] and lay["bytes"] > LIM["base64Bytes"]:
        _fail("E_VALUE", "weights.base64", f"embedded weights {lay['bytes']} bytes > {LIM['base64Bytes']}")


def validate_object(obj):
    """Layers 1..3 on a parsed object -> (canonical config, layout)."""
    if not isinstance(obj, dict):
        _fail("E_FORMAT", "", "not a JSON object")
    if obj.get("format") != SCHEMA["format"] or not isinstance(obj.get("format"), str):
        _fail("E_FORMAT", "format", f"must be {SCHEMA['format']!r}")
    if "version" not in obj:
        _fail("E_SCHEMA", "version", "missing")
    ver = _int_val(obj["version"])
    if ver is None:
        _fail("E_SCHEMA", "version", "must be an integer")
    if ver != SCHEMA["version"]:
        _fail("E_VERSION", "version", f"format version {ver} (this reader knows {SCHEMA['version']})")
    if "kind" not in obj:
        _fail("E_SCHEMA", "kind", "missing")
    if not isinstance(obj["kind"], str) or obj["kind"] not in SCHEMA["kinds"]:
        _fail("E_SCHEMA", "kind", f"unknown kind {obj['kind']!r}")
    spec = SCHEMA[obj["kind"]]
    c = _walk_object(spec, obj, "")
    if c["kind"] == "tfm":
        _finish_tfm(c)
    else:
        _finish_mlp(c)
    lay = layout_of(c)
    _check_limits(c, lay)
    return _reorder(spec, c), lay


def validate(config):
    """dict / JSON text / bytes -> canonical config (defaults filled, schema key order). Raises NnxError."""
    return validate_object(_to_object(config))[0]


# ---------------------------------------------------------------- identity / modelId (§4.4)
def f64hex(v):
    return struct.pack(">d", float(v)).hex()


def identity_text(c):
    def ser(v, path):
        if path == "norm.eps":
            return json.dumps("f64:" + f64hex(v))
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            raise ValueError("identity: non-integer number at " + path)
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, list):
            return "[" + ",".join(ser(x, path + "[]") for x in v) + "]"
        return "{" + ",".join(json.dumps(k) + ":" + ser(x, f"{path}.{k}" if path else k) for k, x in v.items()) + "}"

    o = {k: v for k, v in c.items() if k not in ("name", "meta", "app", "weights")}
    return ser(o, "")


def model_id(c, bin_sha256):
    return hashlib.sha256((identity_text(c) + "\n" + bin_sha256).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- value dump (cross-language comparisons)
def _utf16_key(s):
    return s.encode("utf-16-be", "surrogatepass")


def value_dump(v):
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return "#" + f64hex(_as_double(v))
    if isinstance(v, str):
        out = ['"']
        u = v.encode("utf-16-be", "surrogatepass")
        for i in range(0, len(u), 2):
            c = (u[i] << 8) | u[i + 1]
            out.append(chr(c) if 0x20 <= c <= 0x7e and c not in (0x22, 0x5c) else "\\u%04x" % c)
        out.append('"')
        return "".join(out)
    if isinstance(v, list):
        return "[" + ",".join(value_dump(x) for x in v) + "]"
    keys = sorted(v.keys(), key=_utf16_key)
    return "{" + ",".join(value_dump(k) + ":" + value_dump(v[k]) for k in keys) + "}"


# ---------------------------------------------------------------- strict base64 (§4.2)
_B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def b64encode(b):
    import base64
    return base64.b64encode(bytes(b)).decode("ascii")


def b64decode_strict(s, path="weights.base64"):
    import base64
    import binascii
    if len(s) % 4 != 0 or not PAT["base64"].fullmatch(s):
        _fail("E_FORMAT", path, "not strict base64 (alphabet / padding / length)")
    try:
        b = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError):
        _fail("E_FORMAT", path, "not strict base64")
    if base64.b64encode(b).decode("ascii") != s:
        _fail("E_FORMAT", path, "base64: nonzero trailing bits")
    return b
