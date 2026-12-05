"""Hardware constants of the Metal block (DESIGN-metal.md §3: one of the three files that may hold numbers).

Measured on the development machine (Apple M5 Pro, 20-core GPU, Metal 4, macOS 26, torch 2.13) on 2026-11-07:
- MAX_BUFFER_BYTES: MTLDevice.maxBufferLength via runs/metal-tfm/step1/smoke/hwinfo.swift (41747087360 B = 38.9 GiB).
- TG_MEM_BYTES / MAX_THREADS: MTLDevice.maxThreadgroupMemoryLength / maxThreadsPerThreadgroup (same probe; review B too).
- MAX_BINDINGS: [[buffer(31)]] fails to compile ("must be between 0 and 30"), review B probe.
Other Apple GPUs may differ: these are the limits the generator plans against (an override is a later step's job).
"""

MMA = 8                     # simdgroup matrix edge (simdgroup_float8x8)
MMA_ELEMS = MMA * MMA       # elements of one 8x8 tile (the per-simdgroup scratch tile)
SIMD = 32                   # SIMD width (threads per simdgroup)
TG_MEM_BYTES = 32768        # threadgroup memory per threadgroup
FLOAT_BYTES = 4             # float32
TG_ARRAY_ALIGN = 16         # threadgroup arrays are rounded up to this many bytes in static_thread_group_memory_length
MAX_THREADS = 1024          # threads per threadgroup
MAX_SG = MAX_THREADS // SIMD
MAX_BINDINGS = 31           # buffer bindings per kernel (indices 0..30)
MAX_BUFFER_BYTES = 41747087360

# structural constants of the block (not tunable; kept here so the other modules hold no numbers)
N_QKV = 3                   # q, k, v
INT_BYTES = 8               # one runtime parameter (Python int -> int64 in compile_shader)
