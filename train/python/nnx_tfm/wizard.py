"""Wizard net files -> nnx-tfm model files (DESIGN.md §3). Read-only on the sources.

Accepts (DESIGN.md §3.2, review F12):
  type 'tfm'              everything src/ai.js tfmLoad reads: kv and mean-pooled nets, readout ctxmean, fz, concatenated segments
                          (773-dim history nets), playGap, gapNs, gapSeats, J3 (playCond3: the whole 567-row output layer)
  type 'tfm-exp-swiglu'   the SwiGLU A/B exports (SG-bid: bid3 style kv; SG-play: optC style, readout cand / ctxmean, fz 0 / 1)
  type 'tfm-exp-ratglu'   the rational-gate A/B exports (optC style only, act 'ratglu', a "rat" object; DESIGN.md §3.2): form '0/2'
                          (RT02, the QSiLU constant a bit for bit) -> ffn.kind 'qswiglu'; form '2/5' (RT25, the RSiLU coefficients bit for
                          bit) -> 'rswiglu'. Both training gates are the tfm float32 gates bit for bit (common/tests/t4g_ratglu.py part a).
                          Form '1/3' (RT13), any other form, constant or op order: Unsupported
  MLP (no type)           dims + base64 data, f32 or f16 (f16 widened exactly to f32, as ai.js halfToFloat)
Everything else raises Unsupported (other 'tfm-exp' exports: convert them with runs/v5-tfm-full/nextjs/make-net-js-next.js first).

Mapping (DESIGN.md §3.1): each segment -> a token with one part; the last segment of a kv net -> the candidate token (columns
renumbered from 0 in the candidate stream, + an 'fz' part over the F columns); segments with bit-identical (W, b) share one
projection (tie groups); weights.type -> type_emb.ctx / type_emb.cand; readout ctxmean -> outputs.cand.pooled (outW's first d
columns -> head.cand.weight, last d -> head.cand.pool_weight); mean-pooled nets -> outputs.ctx. App-specific facts (candidate
stream layout, fz ids, gapNs, playCond3, ...) go to app.wizard.

Training checkpoints (convert_checkpoint; CLI --checkpoint X.pt EXPORT): weights from the .pt (torch.load weights_only), structure
and FFN gate from an export of the same architecture (a checkpoint has no gate); the act recorded next to the .pt (results.json
config.act, the first line's TFM_ACT=... of log.txt) must agree with the export's gate (meta.converted.gateCheck says what was
checked). A uniform '_orig_mod.' key prefix (a torch.compile'd module's state_dict) is stripped.

.json files are parsed as data. .js files are programs: node runs them (tools/dump-wizard-net.js --trust-js: require, then the
exported function if there is one), with this process's rights, so they are read only with trust_js=True (CLI --trust-js): pass
it for net files you made yourself, never for files from others (convert those to .json first on a machine where running them
is safe). Any other name (.JSON, no extension, .node, .mjs, ...) is refused, never run. A refused file is reported (ok False,
refused True, the reason says how to opt in; CLI exit status 2) and nothing is written for it. CLI:
  python -m nnx_tfm.wizard FILE... --out DIR [--trust-js] [--force] [--report FILE] [--at TIME|none]
  python -m nnx_tfm.wizard --checkpoint X.pt EXPORT --out DIR [--trust-js] [--name NAME] [--force] [--at TIME|none]
"""

import argparse
import base64
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np

from . import io as IO
from . import spec as S

__all__ = ["Unsupported", "load_sources", "convert_spec", "convert_files", "convert_checkpoint", "spec_from_checkpoint", "rat_ffn_kind", "out_name",
           "WIZARD_ROOT"]

_HERE = os.path.dirname(os.path.abspath(__file__))
TFM_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))
WIZARD_ROOT = os.environ.get("WIZARD_ROOT") or os.path.normpath(os.path.join(TFM_ROOT, "..", "..", ".."))
DUMP_JS = os.path.join(TFM_ROOT, "tools", "dump-wizard-net.js")
NAME_RE = re.compile(S.SCHEMA["patterns"]["name"])


class Unsupported(Exception):
    pass


# ---------------------------------------------------------------- reading sources
def _unpack(v):
    if isinstance(v, dict):
        if set(v) == {"f64"}:
            return np.frombuffer(base64.b64decode(v["f64"]), dtype="<f8").copy()
        return {k: _unpack(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_unpack(x) for x in v]
    return v


REFUSED_NAME = ("refused, not run: not a .json or .js net file (only .json, read as data, and .js, a program read only with "
                "trust_js=True / CLI --trust-js, are accepted)")
REFUSED_JS = ("refused, not run: a .js net file is a program that node would run with this process's rights: pass trust_js=True "
              "(CLI --trust-js) only for net files you made yourself; convert others to .json where running them is safe")


def load_sources(files, node="node", trust_js=False):
    """-> list of dict(file, sha256, spec) or dict(file, error[, refused=True]). .json is read here as data; .js through node
    (tools/dump-wizard-net.js --trust-js, batched), only with trust_js=True: node RUNS the file. A .js file without trust_js and
    any other name (.JSON, no extension, .mjs, .node, ...) are refused (refused=True) and never run."""
    out = {}
    js = [f for f in files if f.endswith(".js")] if trust_js else []
    for f in files:
        if not f.endswith(".json") and not f.endswith(".js"):
            out[f] = {"file": f, "error": REFUSED_NAME, "refused": True}
        elif f.endswith(".js") and not trust_js:
            out[f] = {"file": f, "error": REFUSED_JS, "refused": True}
        elif f.endswith(".json"):
            try:
                raw = open(f, "rb").read()
                out[f] = {"file": f, "sha256": hashlib.sha256(raw).hexdigest(), "spec": json.loads(raw.decode("utf-8"))}
            except Exception as e:  # noqa: BLE001
                out[f] = {"file": f, "error": str(e)[:300]}
    for i in range(0, len(js), 64):
        chunk = js[i:i + 64]
        r = subprocess.run([node, DUMP_JS, "--trust-js"] + chunk, capture_output=True, check=False)
        lines = [ln for ln in r.stdout.decode("utf-8").split("\n") if ln]
        if r.returncode != 0 or len(lines) != len(chunk):
            raise RuntimeError(f"dump-wizard-net.js failed ({r.returncode}): {r.stderr.decode()[:500]}")
        for f, ln in zip(chunk, lines):
            j = json.loads(ln)
            if "spec" in j:
                j["spec"] = _unpack(j["spec"])
            j["file"] = f
            out[f] = j
    return [out[f] for f in files]


# ---------------------------------------------------------------- helpers
def _f32(v, n, what):
    a = np.asarray(v, dtype=np.float64)
    if a.ndim != 1 or a.size != n:
        raise Unsupported(f"{what}: {a.size} values, expected {n}")
    with np.errstate(over="ignore", invalid="ignore"):
        b = a.astype(np.float32)  # round to nearest even, as Float32Array.from
    if not np.all(np.isfinite(b)):
        raise Unsupported(f"{what}: NaN / Inf (or out of float32 range) in the weights (the format refuses non-finite weights)")
    return b


def _pos_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _uniq_name(want, used, fallback):
    n = want if isinstance(want, str) and NAME_RE.fullmatch(want) else fallback
    base, k = n, 2
    while n in used:
        n = f"{base}_{k}"
        k += 1
    used.add(n)
    return n


def _slot(din):
    return {153: "bid", 95: "trump", 462: "play", 473: "play", 773: "play"}.get(din)


def _rel(f):
    a = os.path.abspath(f)
    try:
        r = os.path.relpath(a, WIZARD_ROOT)
        return r if not r.startswith("..") else a
    except ValueError:
        return a


def out_name(f):
    """Output base name for a source path: the path relative to the Wizard root, '/' -> '__', other characters -> '_'."""
    r = _rel(f)
    r = re.sub(r"\.json$", "-json", re.sub(r"\.js$", "", r))
    return re.sub(r"[^A-Za-z0-9._+=@,~-]", "_", r.replace(os.sep, "__"))[-200:]


# ---------------------------------------------------------------- MLP
MLP_KEYS = {"dims", "dtype", "data", "gapNs", "gapSeats"}


def _convert_mlp(spec):
    extra = set(spec) - MLP_KEYS
    if extra:
        raise Unsupported(f"MLP net with unknown keys {sorted(extra)}")
    dims = spec.get("dims")
    if not (isinstance(dims, list) and len(dims) >= 2 and all(_pos_int(v) for v in dims)):
        raise Unsupported(f"MLP dims {dims!r}")
    dtype = spec.get("dtype", "f32")
    if dtype not in ("f32", "f16"):
        raise Unsupported(f"MLP dtype {dtype!r}")
    if not isinstance(spec.get("data"), str):
        raise Unsupported("MLP without base64 data")
    try:
        raw = base64.b64decode(spec["data"], validate=True)
    except Exception as e:  # noqa: BLE001
        raise Unsupported(f"MLP data is not base64 ({e})")
    if dtype == "f16":
        if len(raw) % 2:
            raise Unsupported("f16 data has an odd number of bytes")
        allw = np.frombuffer(raw, dtype="<f2").astype(np.float32)  # exact (every half is a float32)
    else:
        if len(raw) % 4:
            raise Unsupported("f32 data length is not a multiple of 4")
        allw = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    need = sum(dims[l] * dims[l + 1] + dims[l + 1] for l in range(len(dims) - 1))
    if allw.size != need:
        raise Unsupported(f"MLP weights: {allw.size} values, dims imply {need}")
    if not np.all(np.isfinite(allw)):
        raise Unsupported("MLP weights contain NaN / Inf (the format refuses non-finite weights)")
    tensors, k = {}, 0
    for l in range(len(dims) - 1):
        nin, nout = dims[l], dims[l + 1]
        tensors[f"mlp.{l}.weight"] = allw[k:k + nin * nout].reshape(nout, nin)
        k += nin * nout
        tensors[f"mlp.{l}.bias"] = allw[k:k + nout]
        k += nout
    cfg = {"format": "nnx-tfm", "version": 1, "kind": "mlp", "inputs": {"x": dims[0]}, "hidden": dims[1:-1], "act": "relu", "bias": True,
           "outputs": {"n": dims[-1]}}
    app = {"net": "mlp", "dtype": dtype, "slot": _slot(dims[0]), "dims": dims, "cond": dims[-1] % 441 == 0}
    for k2 in ("gapNs", "gapSeats"):
        if k2 in spec:
            app[k2] = spec[k2]
    return cfg, tensors, app


# ---------------------------------------------------------------- transformers
TFM_KEYS = {"type", "dims", "d", "heads", "ff", "layers", "act", "norm", "eps", "segments", "segmentNames", "kv", "pool", "readout", "fz",
            "playGap", "gapNs", "gapSeats", "playCond3", "params", "meta", "weights", "inputLayout"}
SG_OPTC_KEYS = {"type", "dims", "d", "heads", "ff", "layers", "act", "norm", "eps", "segments", "segmentNames", "pool", "mask", "registers",
                "pause", "cand", "optC", "params", "meta", "weights"}
SG_BID_KEYS = {"type", "dims", "d", "heads", "ff", "layers", "act", "norm", "eps", "segments", "segmentNames", "kv", "pool", "params", "meta",
               "weights"}


# ---------------------------------------------------------------- rational gates ('tfm-exp-ratglu', DESIGN.md §3.2)
# The "rat" object of the gate A/B exports (runs/v5-tfm-full/ratglu*/lib rq_gate.export_spec / rt_gate): R(t) = -t N(t) / D(t),
# s(x) = (x < 0 ? 0 : x) + R(min(|x|, tmax)), gate = s(a) * b. A form converts only to the tfm FFN kind whose float32 gate is the
# training gate bit for bit; the coefficients must be that kind's definition bit for bit (io.py's hex constants, DESIGN.md §2.7),
# and the op order the one those exports state (the order the bit-identity was checked for).
RAT_KEYS = {"form", "n", "d", "nHex", "dHex", "tmax", "opOrder", "source"}
RAT_OP_ORDER_HORNER = ["t = where(x < 0, -x, x) + 0.0; t = min(t, 1e6)",
                       "N = t*n_k + n_(k-1); N = N*t + n_(k-2); ...; N = N*t + 1   (separate mul and add, never fma)",
                       "D = t*d_m + d_(m-1); D = D*t + d_(m-2); ...; D = D*t + 2",
                       "R = (-t * N) / D   (one IEEE division)",
                       "y = (x < 0 ? 0 : x) + R;  gate = y(a) * b, (a, b) = ff1(h) split in halves"]
RAT_OP_ORDER_02 = ["t = where(x < 0, -x, x) + 0.0; t = min(t, 1e6)",
                   "N = 1 (form 0/2: no numerator polynomial; numerator = -t exactly)",
                   "D = t*a + 0.0; D = D*t + 2   (d = [2, 0, a]; separate mul and add, never fma; equals (a*t)*t + 2 bit for bit)",
                   "R = (-t) / D   (one IEEE division)",
                   "y = (x < 0 ? 0 : x) + R;  gate = y(a) * b, (a, b) = ff1(h) split in halves"]
# form -> (ffn.kind, n as f64 hex, d as f64 hex, op order)
RAT_FORMS = {"0/2": ("qswiglu", ["3ff0000000000000"], ["4000000000000000", "0000000000000000", IO.QSILU_A_HEX], RAT_OP_ORDER_02),
             "2/5": ("rswiglu", IO.RSILU_N_HEX, IO.RSILU_D_HEX, RAT_OP_ORDER_HORNER)}
RAT_NO_KIND = {"1/3": "RT13: N = 1 + n1 t, D of degree 3"}


def rat_ffn_kind(rat):
    """The "rat" object of a 'tfm-exp-ratglu' export -> the tfm ffn.kind with the same float32 gate ('qswiglu' for form 0/2,
    'rswiglu' for 2/5). Unsupported for any other form, a coefficient that differs from that kind's definition in any bit, the
    wrong guard, decimal / hex that disagree, another op order or other keys."""
    if not isinstance(rat, dict):
        raise Unsupported(f"rat: {type(rat).__name__}, expected an object")
    form = rat.get("form")
    if not isinstance(form, str):
        raise Unsupported(f"rat.form {form!r}: expected a string")
    if form in RAT_NO_KIND:
        raise Unsupported(f"rat form {form!r} ({RAT_NO_KIND[form]}): tfm has no FFN kind with this gate (only 0/2 -> qswiglu, 2/5 -> rswiglu)")
    if form not in RAT_FORMS:
        raise Unsupported(f"rat form {form!r}: only 0/2 (-> qswiglu) and 2/5 (-> rswiglu) convert")
    kind, nh, dh, order = RAT_FORMS[form]
    if set(rat) != RAT_KEYS:
        raise Unsupported(f"rat keys {sorted(rat)} (expected {sorted(RAT_KEYS)})")

    def hexes(v, what):
        if not (isinstance(v, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)):
            raise Unsupported(f"rat.{what} {v!r}: expected a list of numbers")
        try:
            return [S.f64hex(x) for x in v]
        except OverflowError:
            raise Unsupported(f"rat.{what}: a number outside the double range")

    def fromhex(v, what):
        try:
            if not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
                raise ValueError
            return [S.f64hex(float.fromhex(x)) for x in v]
        except (ValueError, OverflowError):
            raise Unsupported(f"rat.{what} {v!r}: expected a list of hex floats")
    if hexes(rat["n"], "n") != nh or hexes(rat["d"], "d") != dh:
        raise Unsupported(f"rat {form}: n {rat['n']!r}, d {rat['d']!r} differ from the {kind} definition (DESIGN.md §2.7) in some bit")
    if fromhex(rat["nHex"], "nHex") != nh or fromhex(rat["dHex"], "dHex") != dh:
        raise Unsupported(f"rat {form}: nHex / dHex {rat['nHex']!r} / {rat['dHex']!r} differ from the {kind} definition")
    t = rat["tmax"]
    try:
        tok = isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) == 1e6
    except OverflowError:
        tok = False
    if not tok:
        raise Unsupported(f"rat.tmax {repr(t)[:40]} (the {kind} guard is 1e6)")
    if rat["opOrder"] != order:
        raise Unsupported(f"rat {form}: opOrder differs from the order the {kind} bit-identity was checked for: {rat['opOrder']!r}")
    return kind


def _seg_cols(s, t):
    if isinstance(s, list) and len(s) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in s):
        if not (0 <= s[0] < s[1]):
            raise Unsupported(f"segment {t} {s!r}")
        return [[s[0], s[1]]]
    if isinstance(s, list) and len(s) >= 2 and all(isinstance(r, list) and len(r) == 2 and all(isinstance(v, int) for v in r) and 0 <= r[0] < r[1] for r in s):
        return [[r[0], r[1]] for r in s]
    raise Unsupported(f"segment {t} {s!r} is neither [a, b] nor a list of >= 2 ranges")


def _convert_tfm(spec, ffn_kind):
    """ffn_kind: 'relu' (type 'tfm'), 'swiglu' ('tfm-exp-swiglu'), 'qswiglu' / 'rswiglu' ('tfm-exp-ratglu', from rat_ffn_kind)."""
    typ = spec.get("type")
    exp = ffn_kind != "relu"   # the A/B export shapes (optC, or the bid3 kv shape for swiglu)
    ratglu = ffn_kind in ("qswiglu", "rswiglu")
    optc = None
    if exp:
        if "optC" in spec:
            keys = SG_OPTC_KEYS
            optc = spec["optC"]
        elif ratglu:
            raise Unsupported(f"{typ} without optC (the bid3 kv shape): no such export exists, not converted")
        else:
            keys = SG_BID_KEYS
        if ratglu:
            keys = keys | {"rat"}
    else:
        keys = TFM_KEYS
    extra = set(spec) - keys
    if extra:
        raise Unsupported(f"{typ} net with keys v1 does not convert: {sorted(extra)}")
    act = spec.get("act")
    want_act = {"relu": "relu", "swiglu": "swiglu"}.get(ffn_kind, "ratglu")
    if act != want_act or spec.get("norm") != "pre":
        raise Unsupported(f"act {act!r} / norm {spec.get('norm')!r} (v1 converts relu 'tfm', swiglu 'tfm-exp-swiglu' and ratglu "
                          f"'tfm-exp-ratglu', pre-LN)")
    eps = spec.get("eps")
    if not (isinstance(eps, (int, float)) and not isinstance(eps, bool) and 0 < eps < float("inf")):
        raise Unsupported(f"eps {eps!r}")
    d, H, ff, L = spec.get("d"), spec.get("heads"), spec.get("ff"), spec.get("layers")
    if not all(_pos_int(v) for v in (d, H, ff, L)) or d % H:
        raise Unsupported(f"d {d}, heads {H}, ff {ff}, layers {L}")
    dims = spec.get("dims")
    if not (isinstance(dims, list) and len(dims) == 2 and all(_pos_int(v) for v in dims)):
        raise Unsupported(f"dims {dims!r}")
    segs = spec.get("segments")
    if not isinstance(segs, list) or len(segs) < 1:
        raise Unsupported("no segments")
    T = len(segs)
    cols = [_seg_cols(s, t) for t, s in enumerate(segs)]
    # kv / readout / fz
    fz = None
    if optc is not None:
        if spec.get("pool") != "cand" or spec.get("mask") != list(range(1, L + 1)) or spec.get("registers") != 0 or spec.get("pause") != 0 \
                or spec.get("cand") != "one":
            raise Unsupported("optC export that is not the kv shape (mask all layers, pool cand, registers 0, pause 0, cand one)")
        if not isinstance(optc, dict) or optc.get("readout") not in ("cand", "ctxmean") or optc.get("fz") not in (0, 1):
            raise Unsupported(f"optC {optc!r} (v1: readout cand / ctxmean, fz 0 / 1)")
        if optc.get("ctxTokens") != T - 1:
            raise Unsupported(f"optC.ctxTokens {optc.get('ctxTokens')} != {T - 1}")
        kv, readout = True, optc["readout"]
        if optc["fz"]:
            fz = {"n": len(optc["fIds"]), "ids": optc["fIds"], "deriveIndex": optc["deriveIndex"], "deriveVersion": optc["deriveVersion"],
                  "deriveSha1": optc.get("deriveSha1")}
    else:
        kv = spec.get("kv") is True
        if "kv" in spec and spec["kv"] is not True:
            raise Unsupported(f"kv {spec['kv']!r}")
        if spec.get("pool") != ("cand" if kv else "mean"):
            raise Unsupported(f"pool {spec.get('pool')!r} with kv {kv}")
        readout = spec.get("readout", "cand" if kv else "mean")
        if readout not in (("cand", "ctxmean") if kv else ("mean",)):
            raise Unsupported(f"readout {readout!r} (kv {kv})")
        if "fz" in spec:
            z = spec["fz"]
            if not kv or not isinstance(z, dict) or not _pos_int(z.get("n")):
                raise Unsupported(f"fz {z!r}")
            fz = {"n": z["n"], "ids": z.get("ids"), "deriveIndex": z.get("deriveIndex"), "deriveVersion": z.get("deriveVersion"),
                  "deriveSha1": z.get("deriveSha1")}
    if kv and T < 2:
        raise Unsupported("kv net with a single segment")
    w = spec.get("weights")
    if not isinstance(w, dict) or not isinstance(w.get("seg"), list) or len(w["seg"]) != T or not isinstance(w.get("blocks"), list) or len(w["blocks"]) != L:
        raise Unsupported("weights: seg / blocks missing or wrong length")
    wkeys = {"seg", "blocks", "type", "lnfg", "lnfb", "outW", "outb"} | ({"fzW"} if fz else set())
    if set(w) != wkeys:
        raise Unsupported(f"weights keys {sorted(w)} (expected {sorted(wkeys)})")
    nout = dims[1]
    C = T - 1 if kv else T
    widths = [sum(b - a for a, b in cc) for cc in cols]
    segW = [(_f32(w["seg"][t]["W"], d * widths[t], f"seg[{t}].W"), _f32(w["seg"][t]["b"], d, f"seg[{t}].b")) for t in range(T)]
    if kv and len(cols[T - 1]) != 1:
        raise Unsupported("kv net whose candidate segment is not a single range")
    # projections (dedupe bit-identical (W, b): tie groups)
    names = spec.get("segmentNames") if isinstance(spec.get("segmentNames"), list) and len(spec.get("segmentNames")) == T else [None] * T
    groups, key2p = [], {}
    pused = set()
    seg_proj = []
    for t in range(T):
        key = segW[t][0].tobytes() + b"|" + segW[t][1].tobytes()
        if key not in key2p:
            key2p[key] = len(groups)
            groups.append({"name": _uniq_name(names[t], pused, f"p{t}"), "in": widths[t], "W": segW[t][0], "b": segW[t][1], "segs": []})
        groups[key2p[key]]["segs"].append(t)
        seg_proj.append(key2p[key])
    projections = [{"name": g["name"], "in": g["in"], "bias": True} for g in groups]
    tensors = {}
    for g in groups:
        tensors[f"proj.{g['name']}.weight"] = g["W"].reshape(d, g["in"])
        tensors[f"proj.{g['name']}.bias"] = g["b"]
    if fz:
        fzname = _uniq_name("fz", pused, "fz")
        projections.append({"name": fzname, "in": fz["n"], "bias": False})
        tensors[f"proj.{fzname}.weight"] = _f32(w["fzW"], d * fz["n"], "fzW").reshape(d, fz["n"])
    tused = set()
    ctx_tokens = [{"name": _uniq_name(names[t], tused, f"t{t}"), "parts": [{"proj": groups[seg_proj[t]]["name"], "cols": cols[t]}]} for t in range(C)]
    ctx_dim = max(b for t in range(C) for _, b in cols[t])
    cfg = {"format": "nnx-tfm", "version": 1, "kind": "tfm", "d": d, "layers": L,
           "attention": {"heads": H, "headDim": d // H, "bias": True, "mask": "ctx-full"},
           "ffn": {"kind": ffn_kind, "hidden": ff, "bias": True},
           "norm": {"kind": "layernorm", "eps": float(eps)}, "typeEmbedding": True,
           "inputs": {"ctx": ctx_dim}, "projections": projections, "tokens": {"ctx": ctx_tokens}, "outputs": {}}
    typ_all = _f32(w["type"], T * d, "type").reshape(T, d)
    tensors["type_emb.ctx"] = typ_all[:C]
    app = {"net": typ, "slot": _slot(dims[0]), "dims": dims, "kv": kv, "readout": readout, "loader": "loadJ3" if "playCond3" in spec else "loadNet",
           "ctxInput": {"from": "x", "cols": [0, ctx_dim]}}
    if kv:
        (a, b), = cols[T - 1]
        parts = [{"proj": groups[seg_proj[T - 1]]["name"], "cols": [[0, b - a]]}]
        pack = [{"from": "x", "cols": [a, b]}]
        if fz:
            parts.append({"proj": fzname, "cols": [[b - a, b - a + fz["n"]]]})
            pack.append({"from": "F", "n": fz["n"]})
            app["fz"] = fz
        cfg["tokens"]["cand"] = {"name": _uniq_name(names[T - 1], tused, "cand"), "parts": parts}
        cfg["inputs"]["cand"] = (b - a) + (fz["n"] if fz else 0)
        cfg["outputs"]["cand"] = {"n": nout, "pooled": readout == "ctxmean"}
        tensors["type_emb.cand"] = typ_all[C:C + 1]
        app["candPack"] = pack
    else:
        cfg["outputs"]["ctx"] = {"n": nout}
    g = 1 if ffn_kind == "relu" else 2
    for l, B in enumerate(w["blocks"]):
        if not isinstance(B, dict) or set(B) != {"ln1g", "ln1b", "qkvW", "qkvb", "projW", "projb", "ln2g", "ln2b", "ff1W", "ff1b", "ff2W", "ff2b"}:
            raise Unsupported(f"blocks[{l}] keys")
        p = f"blocks.{l}."
        tensors[p + "ln1.weight"] = _f32(B["ln1g"], d, f"blocks[{l}].ln1g")
        tensors[p + "ln1.bias"] = _f32(B["ln1b"], d, f"blocks[{l}].ln1b")
        tensors[p + "attn.qkv.weight"] = _f32(B["qkvW"], 3 * d * d, f"blocks[{l}].qkvW").reshape(3 * d, d)
        tensors[p + "attn.qkv.bias"] = _f32(B["qkvb"], 3 * d, f"blocks[{l}].qkvb")
        tensors[p + "attn.proj.weight"] = _f32(B["projW"], d * d, f"blocks[{l}].projW").reshape(d, d)
        tensors[p + "attn.proj.bias"] = _f32(B["projb"], d, f"blocks[{l}].projb")
        tensors[p + "ln2.weight"] = _f32(B["ln2g"], d, f"blocks[{l}].ln2g")
        tensors[p + "ln2.bias"] = _f32(B["ln2b"], d, f"blocks[{l}].ln2b")
        tensors[p + "ffn.ff1.weight"] = _f32(B["ff1W"], g * ff * d, f"blocks[{l}].ff1W").reshape(g * ff, d)
        tensors[p + "ffn.ff1.bias"] = _f32(B["ff1b"], g * ff, f"blocks[{l}].ff1b")
        tensors[p + "ffn.ff2.weight"] = _f32(B["ff2W"], d * ff, f"blocks[{l}].ff2W").reshape(d, ff)
        tensors[p + "ffn.ff2.bias"] = _f32(B["ff2b"], d, f"blocks[{l}].ff2b")
    tensors["lnf.weight"] = _f32(w["lnfg"], d, "lnfg")
    tensors["lnf.bias"] = _f32(w["lnfb"], d, "lnfb")
    ncol = 2 * d if readout == "ctxmean" else d
    outW = _f32(w["outW"], nout * ncol, "outW").reshape(nout, ncol)
    outb = _f32(w["outb"], nout, "outb")
    if kv:
        tensors["head.cand.weight"] = np.ascontiguousarray(outW[:, :d])
        if readout == "ctxmean":
            tensors["head.cand.pool_weight"] = np.ascontiguousarray(outW[:, d:])
        tensors["head.cand.bias"] = outb
    else:
        tensors["head.ctx.weight"] = outW
        tensors["head.ctx.bias"] = outb
    for k in ("playGap", "gapNs", "gapSeats", "playCond3", "inputLayout"):
        if k in spec:
            app[k] = spec[k]
    if isinstance(spec.get("segmentNames"), list):
        app["segmentNames"] = spec["segmentNames"]
    app["tieGroups"] = [[names[t] if names[t] is not None else t for t in grp["segs"]] for grp in groups if len(grp["segs"]) > 1]
    if ratglu:
        app["rat"] = {k: spec["rat"][k] for k in ("form", "nHex", "dHex", "tmax")}
    return cfg, tensors, app


def _clean(v):
    """JSON-safe copy of a source meta (non-finite floats -> None, numpy arrays -> lists)."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return [_clean(float(x)) for x in v]
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def convert_spec(spec):
    """Wizard net object -> (config without weights, tensors, app.wizard dict). Raises Unsupported."""
    if not isinstance(spec, dict):
        raise Unsupported("not a net object")
    typ = spec.get("type")
    if typ is None:
        return _convert_mlp(spec)
    if typ == "tfm":
        return _convert_tfm(spec, "relu")
    if typ == "tfm-exp-swiglu":
        return _convert_tfm(spec, "swiglu")
    if typ == "tfm-exp-ratglu":
        if spec.get("act") != "ratglu":
            raise Unsupported(f"type 'tfm-exp-ratglu' with act {spec.get('act')!r} (expected 'ratglu')")
        if "rat" not in spec:
            raise Unsupported("type 'tfm-exp-ratglu' without a rat object (form and coefficients)")
        return _convert_tfm(spec, rat_ffn_kind(spec["rat"]))
    if typ == "tfm-exp":
        raise Unsupported("type 'tfm-exp' (training export): convert it with runs/v5-tfm-full/nextjs/make-net-js-next.js first")
    raise Unsupported(f"unknown net type {typ!r}")


def spec_from_checkpoint(pt_path, like_spec, prefix=""):
    """A training checkpoint of the runs/v5-tfm-full transformer family (state_dict keys typ, seg.<t>.weight / bias,
    blocks.<l>.{ln1,qkv,proj,ln2,ff1,ff2}.{weight,bias}, lnf.*, out.*, fz.weight) -> a Wizard net object with the structure of
    like_spec (an export of the same architecture: checkpoints carry no structure) and the checkpoint's weights. Loaded with
    torch.load(..., weights_only=True). prefix: strip it from the keys (e.g. 'module.'); without one, a prefix '_orig_mod.' on every
    key (the state_dict of a torch.compile'd module) is stripped. Raises Unsupported on any mismatch."""
    import torch
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict):
        raise Unsupported(f"{pt_path}: not a state_dict")
    if not prefix and sd and all(isinstance(k, str) and k.startswith(COMPILED_PREFIX) for k in sd):
        prefix = COMPILED_PREFIX
    if prefix:
        sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    sd = {k: v for k, v in sd.items() if hasattr(v, "detach")}
    used = set()

    def get(k):
        if k not in sd:
            raise Unsupported(f"checkpoint has no {k}")
        used.add(k)
        t = sd[k].detach().cpu()
        if t.dtype != torch.float32:
            raise Unsupported(f"checkpoint {k} is {t.dtype}, not float32")
        return t.numpy().astype(np.float64).reshape(-1)

    T, L = len(like_spec["segments"]), like_spec["layers"]
    w = {"seg": [{"W": get(f"seg.{t}.weight"), "b": get(f"seg.{t}.bias")} for t in range(T)], "type": get("typ"), "blocks": []}
    for l in range(L):
        b = f"blocks.{l}."
        w["blocks"].append({"ln1g": get(b + "ln1.weight"), "ln1b": get(b + "ln1.bias"), "qkvW": get(b + "qkv.weight"), "qkvb": get(b + "qkv.bias"),
                            "projW": get(b + "proj.weight"), "projb": get(b + "proj.bias"), "ln2g": get(b + "ln2.weight"), "ln2b": get(b + "ln2.bias"),
                            "ff1W": get(b + "ff1.weight"), "ff1b": get(b + "ff1.bias"), "ff2W": get(b + "ff2.weight"), "ff2b": get(b + "ff2.bias")})
    w["lnfg"], w["lnfb"] = get("lnf.weight"), get("lnf.bias")
    w["outW"], w["outb"] = get("out.weight"), get("out.bias")
    if "fzW" in like_spec.get("weights", {}) or "fz.weight" in sd:
        w["fzW"] = get("fz.weight")
    rest = sorted(set(sd) - used)
    if rest:
        raise Unsupported(f"checkpoint keys v1 does not convert: {rest[:6]}")
    spec = {k: v for k, v in like_spec.items() if k != "weights"}
    spec["weights"] = w
    return spec


COMPILED_PREFIX = "_orig_mod."
# results.json config.act of the runs/v5-tfm-full training scripts -> the export type / rat form with that FFN gate
_ACT_OF_EXPORT = {"tfm": "relu", "tfm-exp-swiglu": "swiglu"}
_ACT_OF_RAT_FORM = {"0/2": "ratglu02", "2/5": "ratglu25", "1/3": "ratglu13"}


def export_act(spec):
    """The training act (results.json config.act) an export's FFN gate corresponds to, or None if unknown."""
    if not isinstance(spec, dict):
        return None
    t = spec.get("type")
    if t == "tfm-exp-ratglu":
        form = spec["rat"].get("form") if isinstance(spec.get("rat"), dict) else None
        return _ACT_OF_RAT_FORM.get(form) if isinstance(form, str) else None
    return _ACT_OF_EXPORT.get(t) if isinstance(t, str) else None


_LOG_ACT_RE = re.compile(r"(?<![A-Za-z0-9_])TFM_ACT=([A-Za-z0-9_.-]+)")


def checkpoint_gate_check(pt_path, like_spec):
    """A checkpoint holds no FFN gate: the structure export decides it. The runs/v5-tfm-full training scripts record the act
    twice next to the .pt: results.json config.act (written at the end of a run) and 'TFM_ACT=<act>' on the first line of log.txt
    (written at the start, so mid-training checkpoints have it too). Each of the two that is present must be the export's gate,
    else Unsupported (e.g. an RT02 checkpoint with the SwiGLU twin's export would silently become swiglu). -> a short status text."""
    d = os.path.dirname(os.path.abspath(pt_path))
    want = export_act(like_spec)
    found = []
    rj = os.path.join(d, "results.json")
    if os.path.exists(rj):
        try:
            with open(rj, "rb") as f:
                res = json.loads(f.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            raise Unsupported(f"results.json next to the checkpoint is unreadable ({str(e)[:120]})")
        cfg = res.get("config") if isinstance(res, dict) else None
        act = cfg.get("act") if isinstance(cfg, dict) else None
        if isinstance(act, str):
            found.append(("results.json", "act", act))
    lg = os.path.join(d, "log.txt")
    if os.path.exists(lg):
        try:
            with open(lg, "rb") as f:
                line = f.readline(1 << 16).decode("utf-8", errors="replace")
        except OSError as e:
            raise Unsupported(f"log.txt next to the checkpoint is unreadable ({str(e)[:120]})")
        acts = sorted(set(_LOG_ACT_RE.findall(line)))
        if len(acts) > 1:
            raise Unsupported(f"log.txt next to the checkpoint names several acts {acts!r} on its first line")
        if acts:
            found.append(("log.txt", "TFM_ACT", acts[0]))
    if not found:
        return "no results.json config.act and no log.txt TFM_ACT next to the checkpoint: gate taken from the export, not cross-checked"
    for src, key, act in found:
        if act != want:
            raise Unsupported(f"the checkpoint was trained with act {act!r} ({src}) but the structure export's gate is {want!r} "
                              f"(type {like_spec.get('type')!r}): use an export of the same run")
    return "; ".join(f"{src} {key} {act!r} = the export's gate" for src, key, act in found)


def _source_error(src):
    if src.get("refused"):
        return {"ok": False, "reason": src["error"], "refused": True}
    return {"ok": False, "reason": "cannot read: " + src["error"]}


def convert_files(files, out_dir, force=False, at=None, names=None, trust_js=False):
    """Convert files; write out_dir/<name>.json + .bin. -> list of report dicts (one per file; a refused source: ok False,
    refused True). trust_js: see load_sources."""
    os.makedirs(out_dir, exist_ok=True)
    when = at if at is not None else datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    rep = []
    for i, src in enumerate(load_sources(files, trust_js=trust_js)):
        f = src["file"]
        name = names[i] if names else out_name(f)
        r = {"file": _rel(f), "name": name}
        if "error" in src:
            r.update(_source_error(src))
            rep.append(r)
            continue
        spec = src["spec"]
        try:
            cfg, tensors, app = convert_spec(spec)
        except Unsupported as e:
            r.update(ok=False, reason=str(e), type=spec.get("type") if isinstance(spec, dict) else None)
            rep.append(r)
            continue
        cfg["name"] = name
        conv = {"from": _rel(f), "sha256": src["sha256"], "by": f"nnx_tfm.wizard {S.VERSION}"}
        if when != "none":
            conv["at"] = when
        meta = {"converted": conv}
        if isinstance(spec.get("meta"), dict):
            meta["source"] = _clean(spec["meta"])
        cfg["meta"] = meta
        cfg["app"] = {"wizard": app}
        jp = os.path.join(out_dir, name + ".json")
        if os.path.exists(jp) and not force:
            r.update(ok=True, skipped="exists", out=jp)
            rep.append(r)
            continue
        info = IO.write_model(cfg, tensors, jp, overwrite=force)
        pu = spec.get("meta", {}).get("params_unique") if isinstance(spec.get("meta"), dict) else None
        r.update(ok=True, out=jp, kind=cfg["kind"], params=info["params"], modelId=info["modelId"], sha256=info["sha256"],
                 paramsUniqueSource=pu, net=app.get("net"), slot=app.get("slot"))
        rep.append(r)
    return rep


def convert_checkpoint(pt_path, like_file, out_dir, name=None, force=False, at=None, trust_js=False):
    """Training checkpoint + an export of the same architecture -> out_dir/<name>.json + .bin. -> report dict (a refused export:
    ok False, refused True). trust_js: see load_sources (the export is read like a source)."""
    os.makedirs(out_dir, exist_ok=True)
    src = load_sources([like_file], trust_js=trust_js)[0]
    name = name or out_name(pt_path)
    r = {"file": _rel(pt_path), "like": _rel(like_file), "name": name}
    if "error" in src:
        r.update(_source_error(src))
        return r
    try:
        r["gateCheck"] = checkpoint_gate_check(pt_path, src["spec"])
        spec = spec_from_checkpoint(pt_path, src["spec"])
        cfg, tensors, app = convert_spec(spec)
    except Unsupported as e:
        r.update(ok=False, reason=str(e))
        return r
    raw = open(pt_path, "rb").read()
    when = at if at is not None else datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    conv = {"from": _rel(pt_path), "sha256": hashlib.sha256(raw).hexdigest(), "structureFrom": _rel(like_file), "structureSha256": src["sha256"],
            "by": f"nnx_tfm.wizard {S.VERSION} (checkpoint, weights_only)", "gateCheck": r["gateCheck"]}
    if when != "none":
        conv["at"] = when
    cfg["name"] = name
    cfg["meta"] = {"converted": conv}
    cfg["app"] = {"wizard": app}
    jp = os.path.join(out_dir, name + ".json")
    info = IO.write_model(cfg, tensors, jp, overwrite=force)
    r.update(ok=True, out=jp, params=info["params"], modelId=info["modelId"], sha256=info["sha256"])
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description="Wizard nets -> nnx-tfm (DESIGN.md §3)")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    ap.add_argument("--report", help="write the JSON report here")
    ap.add_argument("--at", default=None, help="timestamp for meta.converted.at ('none' = leave it out)")
    ap.add_argument("--checkpoint", help="convert this training checkpoint (.pt, weights_only) instead; files = one export of the same architecture")
    ap.add_argument("--name", help="output name (with --checkpoint)")
    ap.add_argument("--trust-js", action="store_true", help="read .js net files: node RUNS them with your rights (only your own files)")
    a = ap.parse_args(argv)
    if a.checkpoint:
        if len(a.files) != 1:
            ap.error("--checkpoint needs exactly one file: an export of the same architecture (--like)")
        r = convert_checkpoint(a.checkpoint, a.files[0], a.out, name=a.name, force=a.force, at=a.at, trust_js=a.trust_js)
        print(json.dumps(r, ensure_ascii=False))
        return 0 if r["ok"] else 2
    rep = convert_files(a.files, a.out, force=a.force, at=a.at, trust_js=a.trust_js)
    bad = [r for r in rep if not r["ok"]]
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)
    for r in bad:
        print(f"{'refused' if r.get('refused') else 'unsupported'}: {r['file']}: {r['reason']}", file=sys.stderr)
    print(json.dumps({"files": len(rep), "converted": len(rep) - len(bad), "unsupported": len(bad),
                      "refused": sum(1 for r in bad if r.get("refused"))}))
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
