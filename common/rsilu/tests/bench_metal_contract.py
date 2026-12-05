"""Short MPS check that turning off mul+add contraction in the Metal kernels (#pragma METAL fp contract(off)) costs no speed:
the library's kernels vs the same source without the pragma (contraction allowed), gate forward + backward on
u = [1024, 23, 170] float32, interleaved rounds, median ms. Writes tests/out/bench_metal_contract.json. Informative."""
import json, os, statistics, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import rsilu  # noqa: E402

dev = "mps"
PRAGMA = "#pragma METAL fp contract(off)\n"
assert PRAGMA in rsilu._METAL_SRC
libs = {"contract_off (library)": torch.mps.compile_shader(rsilu._METAL_SRC),
        "contract_allowed (before fix)": torch.mps.compile_shader(rsilu._METAL_SRC.replace(PRAGMA, ""))}
torch.manual_seed(0)
u = torch.randn(1024, 23, 170, device=dev) * 2
g = torch.randn(1024, 23, 85, device=dev)
H = 85
hid, gu = torch.empty(1024, 23, 85, device=dev), torch.empty_like(u)


def once(lib):
    lib.rswiglu_fwd_float(hid, u, H, threads=[hid.numel()])
    lib.rswiglu_bwd_float(gu, u, g, H, threads=[hid.numel()])


for lib in libs.values():
    for _ in range(5):
        once(lib)
torch.mps.synchronize()
T = {k: [] for k in libs}
t0 = time.time()
for r in range(10):
    for k in (list(libs) if r % 2 == 0 else list(reversed(libs))):
        torch.mps.synchronize(); s = time.perf_counter()
        for _ in range(30):
            once(libs[k])
        torch.mps.synchronize(); T[k].append((time.perf_counter() - s) / 30 * 1e3)
out = {"ms_per_fwd_plus_bwd_kernel_pair": {k: {"median": round(statistics.median(v), 4), "min": round(min(v), 4), "max": round(max(v), 4)} for k, v in T.items()},
       "shape_u": [1024, 23, 170], "rounds": 10, "iters": 30, "wall_seconds": round(time.time() - t0, 1),
       "note": "kernels only (no autograd); MPS shared with running trainings"}
json.dump(out, open(os.path.join(HERE, "out", "bench_metal_contract.json"), "w"), indent=1)
print(json.dumps(out))
