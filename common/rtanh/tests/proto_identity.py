"""python/rtanh.py against the prototype's tanhx_ref.py (variant b1) bit for bit (NaN as a class): the numpy reference rtanh_ref vs
tanhx_ref.ref(x, 'b1'), the float32 store, and the torch float64 function rtanh_torch vs tanhx_ref.torch_tanhx(x, 'b1') (eager, CPU).
On a file of doubles or on every float32 in a bit range, in chunks of 4M.
usage: proto_identity.py <prototype dir> file IN.f64 | <prototype dir> f32 LOBITS HIBITS      -> one JSON line of counts"""
import importlib.util, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import rtanh  # noqa: E402

spec = importlib.util.spec_from_file_location("tanhx_ref_proto", os.path.join(os.path.abspath(sys.argv[1]), "tanhx_ref.py"))
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
torch.set_num_threads(int(os.environ.get("RTANH_TORCH_THREADS", "2")))
CH = 1 << 22


def ne(a, b):
    a, b = np.asarray(a), np.asarray(b)
    na, nb = np.isnan(a), np.isnan(b)
    u = np.uint64 if a.itemsize == 8 else np.uint32
    return int((na != nb).sum() + (a.view(u)[~na & ~nb] != b.view(u)[~na & ~nb]).sum())


def chunks():
    if sys.argv[2] == "file":
        n = os.path.getsize(sys.argv[3]) // 8
        for s in range(0, n, CH):
            yield np.fromfile(sys.argv[3], dtype="<f8", count=min(CH, n - s), offset=8 * s)
    else:
        lo, hi = int(sys.argv[3], 0), int(sys.argv[4], 0)
        for s in range(lo, hi, CH):
            yield np.arange(s, min(s + CH, hi), dtype=np.uint64).astype(np.uint32).view(np.float32).astype(np.float64)


r = {"n": 0, "diff_numpy": 0, "diff_numpy_store_f": 0, "diff_torch_f64": 0, "nan_outputs": 0}
with torch.no_grad():
    for x in chunks():
        a = rtanh.rtanh_ref(x)
        b = T.ref(x, "b1")
        r["diff_numpy"] += ne(a, b)
        r["diff_numpy_store_f"] += ne(rtanh.rtanh_ref_store_f(x), b.astype(np.float32))
        tx = torch.from_numpy(x)
        r["diff_torch_f64"] += ne(rtanh.rtanh_torch(tx).numpy(), T.torch_tanhx(tx, "b1").numpy())
        r["nan_outputs"] += int(np.isnan(a).sum())
        r["n"] += x.size
print(json.dumps(r))
