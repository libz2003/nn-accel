"""Reading and writing nnx-tfm model files (DESIGN.md §4): one JSON + one little-endian float32 binary (or base64 inside the JSON).

write_model is the only code that writes model files (the PyTorch exporter and the Wizard converter both use it).
No torch here.
"""

import hashlib
import json
import os
import re
import struct
import sys

import numpy as np

from . import spec as S
from .spec import NnxError

__all__ = ["write_model", "read_model", "dump_json", "arch_placeholder_weights", "validate_arch", "load_config", "check_rsilu_coeffs",
           "check_qsilu_consts", "check_old_rswiglu", "PRODUCER"]
__all__ += ["check_rtanh_consts"]          # the MLP act tanh

_HERE = os.path.dirname(os.path.abspath(__file__))
RSILU_COEFFS_JSON = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "common", "rsilu", "coeffs.json"))
# DESIGN.md §2.7: the rswiglu / rsilu definition (n0..n2, d0..d5, guard_tmax)
RSILU_N_HEX = ["3ff0000000000000", "bfc47f1ede3bd217", "3f796ea31d8d831e"]
RSILU_D_HEX = ["4000000000000000", "3fe61507b57965ae", "3fd3fe9027e534a2", "3fc27461670e749e", "bf83aed4ec8ee0f6", "3f82003460bda4e7"]
RSILU_TMAX = 1e6
# the float32 roundings of the 9 coefficients: what the rswiglu gate uses since 1.1.0 (DESIGN.md §2.7)
RSILU_N_F32_HEX = ["3f800000", "be23f8f7", "3bcb7519"]
RSILU_D_F32_HEX = ["40000000", "3f30a83e", "3e9ff481", "3e13a30b", "bc1d76a7", "3c1001a3"]
QSILU_JSON = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "common", "rsilu", "qsilu.json"))
# DESIGN.md §2.7 (1.2.0): the qswiglu definition: a (double), its float32 rounding (what the gate uses), guard_tmax
QSILU_A_HEX = "3ffb4dd0800ddac2"
QSILU_A_F32_HEX = "3fda6e84"
QSILU_TMAX = 1e6
RTANH_JSON = os.path.normpath(os.path.join(_HERE, "..", "..", "..", "common", "rtanh", "rtanh.json"))
# DESIGN.md §2.7 (1.6.0): the MLP act tanh = RTanh of ../common/rtanh: the threshold c and the coefficients p0..p9, q0..q10
# as double bits (= rtanh.json's c_hex, p_hex, q_hex)
RTANH_C_HEX = "4033100000000000"
RTANH_P_HEX = ["3ff0000000000000", "3fc38b22746f8c5a", "3f7903a957b3316b", "3f19df7ddb8ba369", "3ea97c623af441c4",
               "3e296b1ee35ac003", "3d99910d16a8a3fc", "3cf830d25f0c6915", "3c4219c82e035bc8", "3b6b7cf978146a78"]
RTANH_Q_HEX = ["3ff0000000000000", "3fdf1ae68f8d1b82", "3fa1ce97bad515f9", "3f4c1bc21000dddd", "3ee3cfdc7202667a",
               "3e6bae4f1dff70bf", "3de3b017b845d1aa", "3d4b8906f4ca2032", "3ca0e8b001e5df56", "3bdbdffdbc633912",
               "3aea10f6581b3021"]
PRODUCER = "nnx-tfm " + S.VERSION  # meta.producer of every file write_model writes (since 1.1.0)


def f32hex(v):
    """float32 rounding of the double v (nearest even) -> 8 hex digits."""
    return struct.pack(">f", v).hex()


def check_rsilu_coeffs(n=None, d=None, tmax=None):
    """E_UNSUPPORTED unless the given coefficients (default: ../common/rsilu/coeffs.json) are the rswiglu / rsilu definition: the 9
    doubles (the MLP's rsilu) and their float32 roundings (the rswiglu gate, since 1.1.0; the float32 emulation in model.py
    rounds exactly these doubles), and the guard t > 1e6."""
    if n is None:
        with open(RSILU_COEFFS_JSON, "rb") as f:
            j = json.loads(f.read().decode("utf-8"))
        n, d, tmax = j["n"], j["d"], j.get("guard_tmax")
        if [h.lower() for h in j.get("n_f32_hex", [])] != RSILU_N_F32_HEX or [h.lower() for h in j.get("d_f32_hex", [])] != RSILU_D_F32_HEX:
            raise NnxError("E_UNSUPPORTED", "", "rsilu coeffs.json float32 coefficients differ from the rswiglu definition (DESIGN.md §2.7)")
    ok = (len(n) == 3 and len(d) == 6 and [S.f64hex(v) for v in n] == RSILU_N_HEX and [S.f64hex(v) for v in d] == RSILU_D_HEX
          and [f32hex(v) for v in n] == RSILU_N_F32_HEX and [f32hex(v) for v in d] == RSILU_D_F32_HEX and tmax == RSILU_TMAX)
    if not ok:
        raise NnxError("E_UNSUPPORTED", "", "rsilu coefficients differ from the rswiglu definition (DESIGN.md §2.7)")


def check_qsilu_consts(a=None, tmax=None):
    """E_UNSUPPORTED unless the given constant (default: ../common/rsilu/qsilu.json) is the qswiglu definition (DESIGN.md §2.7, 1.2.0):
    a with the double bits 3ffb4dd0800ddac2 and the float32 rounding 3fda6e84 (what the float32 gate and the emulation in
    model.py use), N = 1, D = 2 + 0 t + a t^2, and the guard t > 1e6. 1.4.0: also checked for an MLP with act qsilu (the double
    QSiLU uses a and the guard)."""
    if a is None:
        with open(QSILU_JSON, "rb") as f:
            j = json.loads(f.read().decode("utf-8"))
        a, tmax = j["a"], j.get("guard_tmax")
        if (str(j.get("a_hex", "")).lower() != QSILU_A_HEX or str(j.get("a_f32_hex", "")).lower() != QSILU_A_F32_HEX or j.get("n") != [1.0]
                or [S.f64hex(v) for v in j.get("d", [])] != ["4000000000000000", "0000000000000000", QSILU_A_HEX]):
            raise NnxError("E_UNSUPPORTED", "", "rsilu qsilu.json differs from the qswiglu definition (DESIGN.md §2.7)")
    if not (isinstance(a, float) and S.f64hex(a) == QSILU_A_HEX and f32hex(a) == QSILU_A_F32_HEX and tmax == QSILU_TMAX):
        raise NnxError("E_UNSUPPORTED", "", "qsilu constant differs from the qswiglu definition (DESIGN.md §2.7)")


def check_rtanh_consts(c=None, p=None, q=None):
    """E_UNSUPPORTED unless the given constants (default: ../common/rtanh/rtanh.json) are the definition of the MLP act tanh
    (DESIGN.md §2.7, 1.6.0): c, p0..p9 and q0..q10 with the double bits RTANH_C_HEX, RTANH_P_HEX, RTANH_Q_HEX. From the file:
    its c_hex / p_hex / q_hex, the values c / p / q and the hexfloat strings c_hexfloat / p_hexfloat / q_hexfloat must all be
    these bits; a missing or unreadable file is E_UNSUPPORTED too. Given values (rtanh_module() passes the library module's
    C, P, Q) must be floats with these bits."""
    def bits_ok(c_, p_, q_):
        try:
            return (isinstance(c_, float) and S.f64hex(c_) == RTANH_C_HEX and len(p_) == len(RTANH_P_HEX)
                    and len(q_) == len(RTANH_Q_HEX) and all(isinstance(v, float) for v in list(p_) + list(q_))
                    and [S.f64hex(v) for v in p_] == RTANH_P_HEX and [S.f64hex(v) for v in q_] == RTANH_Q_HEX)
        except (TypeError, ValueError, struct.error):
            return False
    if c is None and p is None and q is None:
        try:
            with open(RTANH_JSON, "rb") as f:
                j = json.loads(f.read().decode("utf-8"))
            hexes = (str(j["c_hex"]).lower(), [str(h).lower() for h in j["p_hex"]], [str(h).lower() for h in j["q_hex"]])
            hexfloat = (float.fromhex(j["c_hexfloat"]), [float.fromhex(h) for h in j["p_hexfloat"]],
                        [float.fromhex(h) for h in j["q_hexfloat"]])
            values = (j["c"], j["p"], j["q"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise NnxError("E_UNSUPPORTED", "", f"rtanh.json ({RTANH_JSON}) not readable as the tanh definition: "
                           f"{type(e).__name__}: {e}") from None
        if hexes != (RTANH_C_HEX, RTANH_P_HEX, RTANH_Q_HEX) or not bits_ok(*hexfloat) or not bits_ok(*values):
            raise NnxError("E_UNSUPPORTED", "", "rtanh.json differs from the tanh definition (DESIGN.md §2.7)")
        return
    if not bits_ok(c, p, q):
        raise NnxError("E_UNSUPPORTED", "", "rtanh constants differ from the tanh definition (DESIGN.md §2.7)")


_PRODUCER_RE = re.compile(r"nnx-tfm ([0-9]{1,9})\.([0-9]{1,9})\.([0-9]{1,9})(?![0-9])")


def check_old_rswiglu(c):
    """DESIGN.md §2.7 (1.1.0): E_UNSUPPORTED for an rswiglu model written by nnx-tfm < 1.1.0 (computed with the double gate):
    meta.producer "nnx-tfm X.Y.Z..." with X.Y.Z < 1.1.0, or meta.fit without meta.producer (fit.py's exports before 1.1.0)."""
    if c["kind"] != "tfm" or c["ffn"]["kind"] != "rswiglu" or not isinstance(c.get("meta"), dict):
        return
    meta = c["meta"]

    def msg(who):
        return (f"rswiglu became the float32 gate in nnx-tfm 1.1.0; this file was {who} (double gate): re-export it with "
                "nnx-tfm >= 1.1.0 (DESIGN.md §2.7)")
    if "producer" not in meta:
        if isinstance(meta.get("fit"), dict):
            raise NnxError("E_UNSUPPORTED", "meta.fit", msg("exported by fit.py before 1.1.0"))
        return
    p = meta["producer"]
    m = _PRODUCER_RE.match(p) if isinstance(p, str) else None
    if m is None:
        return
    v = tuple(int(x) for x in m.groups())
    if v >= (1, 1, 0):
        return
    raise NnxError("E_UNSUPPORTED", "meta.producer", msg("written by nnx-tfm %d.%d.%d" % v))


def _stamp_producer(c):
    """meta.producer = PRODUCER (first key) when meta is absent or an object; any other meta value is left as it is."""
    if "meta" not in c:
        c["meta"] = {"producer": PRODUCER}
    elif isinstance(c["meta"], dict):
        c["meta"] = {"producer": PRODUCER, **{k: v for k, v in c["meta"].items() if k != "producer"}}


def arch_placeholder_weights():
    return {"dtype": "f32", "endian": "little", "align": 64, "file": "model.bin", "bytes": 0, "sha256": "0" * 64, "tensors": []}


def load_config(obj_or_path):
    """An architecture config (dict, JSON text, or path of a .json file; 'weights' optional) -> canonical config without weights."""
    if isinstance(obj_or_path, str) and not obj_or_path.lstrip().startswith("{") and os.path.exists(obj_or_path):
        with open(obj_or_path, "rb") as f:
            obj_or_path = S.parse_bytes(f.read())
    elif isinstance(obj_or_path, (str, bytes, bytearray)):
        obj_or_path = S._to_object(obj_or_path)
    return validate_arch(obj_or_path)[0]


def validate_arch(config):
    """A config without (or with any) weights -> (canonical config without 'weights', layout). For building models."""
    obj = dict(config)
    obj["weights"] = arch_placeholder_weights()
    c, lay = S.validate_object(obj)
    del c["weights"]
    return c, lay


# ---------------------------------------------------------------- deterministic JSON text
def _dump(v, ind, level, width):
    one = json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(", ", ": "))
    if len(one) + ind * level <= width or not isinstance(v, (dict, list)) or not v:
        return one
    pad = " " * (ind * (level + 1))
    if isinstance(v, dict):
        items = [pad + json.dumps(k, ensure_ascii=False) + ": " + _dump(x, ind, level + 1, width) for k, x in v.items()]
        return "{\n" + ",\n".join(items) + "\n" + " " * (ind * level) + "}"
    items = [pad + _dump(x, ind, level + 1, width) for x in v]
    return "[\n" + ",\n".join(items) + "\n" + " " * (ind * level) + "]"


def dump_json(c, width=120):
    """Canonical config -> JSON text (UTF-8 str): fixed key order (the dict's), short values on one line, no NaN."""
    return _dump(c, 1, 0, width) + "\n"


# ---------------------------------------------------------------- write
def _as_f32(name, v, numel, shape):
    a = np.asarray(v)
    if a.dtype != np.float32:
        if a.dtype.kind != "f":
            raise ValueError(f"tensor {name}: not floating point ({a.dtype})")
        a32 = a.astype(np.float32)
        if a.dtype in (np.float64,) and not np.array_equal(a32.astype(a.dtype), a, equal_nan=True):
            raise ValueError(f"tensor {name}: values are not float32-representable (round them first)")
        a = a32
    if a.size != numel:
        raise ValueError(f"tensor {name}: {a.size} values, expected {numel} (shape {shape})")
    if a.ndim > 1 and list(a.shape) != list(shape):
        raise ValueError(f"tensor {name}: shape {list(a.shape)}, expected {shape}")
    if not np.all(np.isfinite(a)):
        raise NnxError("E_NONFINITE", f"weights.tensors.{name}", "NaN or Inf in the weights")
    return np.ascontiguousarray(a.reshape(-1)).astype("<f4", copy=False)


def build_bin(c, lay, tensors):
    """tensors: mapping name -> array (float32 values; any shape with the right size). -> bytes."""
    names = [t["name"] for t in lay["tensors"]]
    extra = set(tensors) - set(names)
    if extra:
        raise ValueError(f"unexpected tensors {sorted(extra)[:5]}")
    buf = bytearray(lay["bytes"])
    for t in lay["tensors"]:
        if t["name"] not in tensors:
            raise ValueError(f"missing tensor {t['name']}")
        a = _as_f32(t["name"], tensors[t["name"]], t["numel"], t["shape"])
        buf[t["offset"]:t["offset"] + 4 * t["numel"]] = a.tobytes()
    return bytes(buf)


def _atomic_write(path, data, overwrite):
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists (pass overwrite=True)")
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def write_model(config, tensors, json_path, embed=False, overwrite=False, verify=True):
    """Write json_path (+ the .bin next to it, unless embed). config: architecture (any 'weights' is replaced).
    Returns dict(json, bin, sha256, modelId, params, bytes). verify: read the files back and compare bit for bit.
    meta.producer is set to "nnx-tfm <version>" (meta absent or an object; DESIGN.md §2.7): the writer is this library, so a
    re-export of an old file (read_model(..., allow_old_rswiglu=True)) gets the current producer. An MLP with act tanh (1.6.0):
    check_rtanh_consts() runs before anything is written, also with verify=False (the rsilu and qsilu constants are checked
    only by verify's read-back, read_model).
    overwrite=False: every target (the .json, and the .bin unless embed) is checked before anything is written, so a refused call
    (FileExistsError) leaves the folder as it was. Each file is replaced atomically, the pair is not: an overwrite interrupted
    between the .bin and the .json leaves the old .json next to the new .bin, which every reader refuses (E_CHECKSUM) unless its
    verification is off."""
    if not json_path.endswith(".json"):
        raise ValueError("json_path must end with .json")
    c, lay = validate_arch(config)
    if c["kind"] == "mlp" and c["act"] == "tanh":
        check_rtanh_consts()
    _stamp_producer(c)
    blob = build_bin(c, lay, tensors)
    sha = hashlib.sha256(blob).hexdigest()
    w = {"dtype": "f32", "endian": "little", "align": 64}
    bin_path = None
    if embed:
        w["base64"] = S.b64encode(blob)
    else:
        bin_path = json_path[:-5] + ".bin"
        w["file"] = os.path.basename(bin_path)
    w.update(bytes=lay["bytes"], sha256=sha, tensors=[{"name": t["name"], "shape": t["shape"], "offset": t["offset"]} for t in lay["tensors"]])
    full = dict(c)
    full["weights"] = w
    canon, lay2 = S.validate_object(full)          # the canonical form, key order of the schema
    text = dump_json(canon)
    if S.validate(text.encode("utf-8")) != canon:  # what readers will see
        raise RuntimeError("write_model: JSON text does not read back to the canonical config")
    if not overwrite:  # refuse before anything is written (not after the .bin: a new .bin next to an old .json)
        for p in ([bin_path] if bin_path is not None else []) + [json_path]:
            if os.path.exists(p):
                raise FileExistsError(f"{p} exists (pass overwrite=True)")
    if bin_path is not None:
        _atomic_write(bin_path, blob, overwrite)
    _atomic_write(json_path, text.encode("utf-8"), overwrite)
    info = {"json": json_path, "bin": bin_path, "sha256": sha, "modelId": S.model_id(canon, sha), "params": lay["params"], "bytes": lay["bytes"]}
    if verify:
        c3, t3, i3 = read_model(json_path)
        if S.value_dump(c3) != S.value_dump(canon) or i3["modelId"] != info["modelId"]:
            raise RuntimeError("write_model: config read back differs")
        for t in lay["tensors"]:
            a = _as_f32(t["name"], tensors[t["name"]], t["numel"], t["shape"])
            if t3[t["name"]].reshape(-1).tobytes() != a.tobytes():
                raise RuntimeError(f"write_model: tensor {t['name']} read back differs")
    return info


# ---------------------------------------------------------------- read (§4.3)
def read_model(json_path, verify=True, bin_bytes=None, allow_old_rswiglu=False):
    """-> (canonical config, {name: np.float32 array of the tensor's shape}, info). All checks of §2.5 and §4.3.
    allow_old_rswiglu=True skips the 1.1.0 guard (an rswiglu file of nnx-tfm < 1.1.0, §2.7): only for re-exporting such a file
    (write_model stamps the current producer); the double-gate results of the old file are not reproduced by this version."""
    with open(json_path, "rb") as f:
        obj = S.parse_bytes(f.read())
    c, lay = S.validate_object(obj)
    return check_weights(c, lay, bin_bytes if bin_bytes is not None else _read_bin(c, json_path), verify, allow_old_rswiglu)


def _read_bin(c, json_path):
    if "base64" in c["weights"]:
        return None
    with open(os.path.join(os.path.dirname(os.path.abspath(json_path)), c["weights"]["file"]), "rb") as f:
        return f.read()


def check_weights(c, lay, blob, verify=True, allow_old_rswiglu=False):
    tt = c["weights"]["tensors"]
    if len(tt) != len(lay["tensors"]):
        raise NnxError("E_SHAPE", "weights.tensors", f"{len(tt)} tensors, the config implies {len(lay['tensors'])}")
    for i, (a, b) in enumerate(zip(tt, lay["tensors"])):
        if a["name"] != b["name"] or a["offset"] != b["offset"] or list(a["shape"]) != b["shape"]:
            raise NnxError("E_SHAPE", f"weights.tensors[{i}]", f"{a} != expected name {b['name']} shape {b['shape']} offset {b['offset']}")
    if c["weights"]["bytes"] != lay["bytes"]:
        raise NnxError("E_SHAPE", "weights.bytes", f"{c['weights']['bytes']} != {lay['bytes']}")
    if "base64" in c["weights"]:
        if blob is not None:
            raise NnxError("E_ARG", "weights", "the config embeds its weights (weights.base64)")
        blob = S.b64decode_strict(c["weights"]["base64"], "weights.base64")
    elif blob is None:
        raise NnxError("E_ARG", "weights", f"need the bytes of {c['weights']['file']}")
    blob = bytes(blob)
    if len(blob) != lay["bytes"]:
        raise NnxError("E_FORMAT", "weights", f"binary has {len(blob)} bytes, expected {lay['bytes']}")
    sha = hashlib.sha256(blob).hexdigest()
    if verify and sha != c["weights"]["sha256"]:
        raise NnxError("E_CHECKSUM", "weights.sha256", f"sha256 {sha} != {c['weights']['sha256']}")
    end = 0
    T = lay["tensors"]
    for i in range(len(T) + 1):
        nxt = T[i]["offset"] if i < len(T) else lay["bytes"]
        if any(blob[end:nxt]):
            raise NnxError("E_FORMAT", "weights", f"padding bytes in [{end}, {nxt}) are not 0")
        if i < len(T):
            end = T[i]["offset"] + 4 * T[i]["numel"]
    if sys.byteorder != "little":
        raise NnxError("E_UNSUPPORTED", "", "big-endian machine")
    tensors = {}
    for t in T:
        a = np.frombuffer(blob, dtype="<f4", count=t["numel"], offset=t["offset"]).astype(np.float32)
        if not np.all(np.isfinite(a)):
            k = int(np.nonzero(~np.isfinite(a))[0][0])
            raise NnxError("E_NONFINITE", f"weights.tensors.{t['name']}", f"element {k} is {a[k]}")
        tensors[t["name"]] = a.reshape(t["shape"])
    if not allow_old_rswiglu:
        check_old_rswiglu(c)
    uses_rsilu = c["ffn"]["kind"] == "rswiglu" if c["kind"] == "tfm" else c["act"] == "rsilu"
    if uses_rsilu:
        check_rsilu_coeffs()
    if (c["kind"] == "tfm" and c["ffn"]["kind"] == "qswiglu") or (c["kind"] == "mlp" and c["act"] == "qsilu"):  # MLP qsilu: 1.4.0
        check_qsilu_consts()
    if c["kind"] == "mlp" and c["act"] == "tanh":                                                             # 1.6.0
        check_rtanh_consts()
    info = {"sha256": sha, "modelId": S.model_id(c, sha), "params": lay["params"], "bytes": lay["bytes"], "layout": lay}
    return c, tensors, info
