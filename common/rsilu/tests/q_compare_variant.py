"""QSiLU parity, one C build: read its outputs (the raw stream of q_c_parity, from stdin), compare every output kind with the JS outputs
bit for bit, write a small JSON. Also the shared definitions (output kinds, loader, comparison) for q_compare_parity.py.
usage: q_c_parity <q_inputs.bin> /dev/stdout | q_compare_variant.py <q_inputs.bin> <q_js.bin> <name> <out.json>"""
import json, struct, sys
import numpy as np

C_KINDS = [("d_scalar", 8), ("d2_lane0", 8), ("d2_lane1", 8), ("d_array", 8), ("d_store_f", 4), ("deriv", 8), ("f_scalar", 4),
           ("f4_lane0", 4), ("f4_lane1", 4), ("f4_lane2", 4), ("f4_lane3", 4), ("f_array", 4), ("gate_d", 4), ("gate_f", 4), ("gate_ff", 4),
           ("f_array_inplace", 4), ("d_array_inplace", 8), ("gate_ff_inplace", 4)]
JS_KINDS = [("d", 8), ("d_array", 8), ("store_f", 4), ("deriv", 8), ("f", 4), ("f_array", 4), ("gate_d", 4), ("gate_f", 4), ("f_array_default", 4)]
C_TO_JS = {"d_scalar": "d", "d2_lane0": "d", "d2_lane1": "d", "d_array": "d", "d_array_inplace": "d", "d_store_f": "store_f",
           "deriv": "deriv", "f_scalar": "f", "f4_lane0": "f", "f4_lane1": "f", "f4_lane2": "f", "f4_lane3": "f", "f_array": "f",
           "f_array_inplace": "f", "gate_d": "gate_d", "gate_f": "gate_f", "gate_ff": "gate_f", "gate_ff_inplace": "gate_f"}


def split(raw, kinds, n, what):
    out, off = {}, 0
    for k, sz in kinds:
        out[k] = np.frombuffer(raw, dtype="<f8" if sz == 8 else "<f4", count=n, offset=off)
        off += sz * n
    if off != len(raw):
        raise SystemExit(f"{what}: {len(raw)} bytes, expected {off}")
    return out


def load(path, kinds, n):
    return split(open(path, "rb").read(), kinds, n, path)


def n_inputs(path):
    with open(path, "rb") as f:
        return struct.unpack("<q", f.read(8))[0]


def cmp(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype, (a.dtype, b.dtype)
    na, nb = np.isnan(a), np.isnan(b)
    ib = a.view(np.uint64 if a.itemsize == 8 else np.uint32)
    jb = b.view(np.uint64 if b.itemsize == 8 else np.uint32)
    bad = (na != nb) | (~na & (ib != jb))
    idx = np.flatnonzero(bad)[:5]
    return {"n": int(a.size), "non_nan": int((~na).sum()), "nan_both": int((na & nb).sum()), "mismatches": int(bad.sum()),
            "examples": [[int(i), float(a[i]), float(b[i])] for i in idx]}


if __name__ == "__main__":
    inp, jsp, name, outp = sys.argv[1:5]
    n = n_inputs(inp)
    js = load(jsp, JS_KINDS, n)
    c = split(sys.stdin.buffer.read(), C_KINDS, n, f"C build {name} (stdin)")
    r = {k: cmp(c[k], js[C_TO_JS[k]]) for k, _ in C_KINDS}
    json.dump(r, open(outp, "w"), indent=1)
    print(name, {k: v["mismatches"] for k, v in r.items() if v["mismatches"]} or "0 mismatches")
