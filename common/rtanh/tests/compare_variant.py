"""RTanh parity, one C build: read its output stream (c_parity, from stdin, kind after kind), compare every kind with the JS outputs bit
for bit, write a small JSON. Also the shared definitions (output kinds, loader, comparison) for compare_parity.py.
usage: c_parity <inputs.bin> /dev/stdout | compare_variant.py <inputs.bin> <js.bin> <name> <out.json>
Comparison rule: non-NaN outputs bit for bit (the sign of zero included); NaN compared as a class (any NaN = any NaN)."""
import json, struct, sys
import numpy as np

C_KINDS = [("d_scalar", 8), ("d2_lane0", 8), ("d2_lane1", 8), ("d_array", 8), ("d_store_f", 4), ("d_array_inplace", 8),
           ("d_store_f_whole", 4)]
JS_KINDS = [("d", 8), ("d_array", 8), ("store_f", 4), ("d_array_default", 8), ("store_f_default", 4), ("d_mjs", 8), ("store_f_mjs", 4)]
C_TO_JS = {"d_scalar": "d", "d2_lane0": "d", "d2_lane1": "d", "d_array": "d", "d_array_inplace": "d", "d_store_f": "store_f",
           "d_store_f_whole": "store_f"}


def load(path, kinds, n):
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    out, off = {}, 0
    for k, sz in kinds:
        out[k] = np.frombuffer(raw, dtype="<f8" if sz == 8 else "<f4", count=n, offset=off)
        off += sz * n
    if off != raw.size:
        raise SystemExit(f"{path}: {raw.size} bytes, expected {off}")
    return out


def n_inputs(path):
    with open(path, "rb") as f:
        return struct.unpack("<q", f.read(8))[0]


def cmp(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    na, nb = np.isnan(a), np.isnan(b)
    ib = a.view(np.uint64 if a.itemsize == 8 else np.uint32)
    jb = b.view(np.uint64 if b.itemsize == 8 else np.uint32)
    bad = (na != nb) | (~na & (ib != jb))
    idx = np.flatnonzero(bad)[:5]
    return {"n": int(a.size), "non_nan": int((~na).sum()), "nan_both": int((na & nb).sum()), "mismatches": int(bad.sum()),
            "examples": [[int(i), float(a[i]).hex(), float(b[i]).hex()] for i in idx]}


def read_exact(f, nbytes, what):
    b = f.read(nbytes)
    if len(b) != nbytes:
        raise SystemExit(f"{what}: stream ended after {len(b)} of {nbytes} bytes")
    return b


if __name__ == "__main__":
    inp, jsp, name, outp = sys.argv[1:5]
    n = n_inputs(inp)
    js = load(jsp, JS_KINDS, n)
    r = {}
    for k, sz in C_KINDS:
        c = np.frombuffer(read_exact(sys.stdin.buffer, sz * n, f"C build {name}, kind {k}"), dtype="<f8" if sz == 8 else "<f4")
        r[k] = cmp(c, js[C_TO_JS[k]])
    if sys.stdin.buffer.read(1):
        raise SystemExit(f"C build {name}: more output than expected")
    json.dump(r, open(outp, "w"), indent=1)
    print(name, {k: v["mismatches"] for k, v in r.items() if v["mismatches"]} or "0 mismatches")
