"""Hard limits of the Metal block (DESIGN-metal.md §3.2, §3.5; one of the three files that may hold numbers)."""

ACC_MAX_HARD = 20           # Tuning.acc_max may be 1..ACC_MAX_HARD (review B: 32 accumulator tiles/simdgroup fall off a cliff)
ACC_MAX_TUNER = 24          # the tuner may probe up to this (§3.8)
ATTN_LANES_MAX = 32         # lanes per (query, head): simd_shuffle_xor sums within one simdgroup
ROW_TILE_MAX = 1024         # rows (M) of one row-kernel threadgroup: at most MAX_THREADS (a sanity bound for validation)
KEY_HASH_CHARS = 16         # hex chars of sha256 in a plan key
SRC_HASH_CHARS = 64         # full sha256 hex
# DESIGN.md §2.2 ranges (d, heads, headDim, H*dh, h, number of ctx tokens) are read from spec/schema.json, not repeated here.
SUM_STACK = 40              # depth of the pairwise (binary-counter) sum stack in colsum (templates: nnx_pairwise): counts < 2^40
LN_BWD_ROWS_MAX = 64        # ln_bwd.rows: each thread of ln_bwd_rows keeps 2-3 arrays of this many floats (registers)
# step 3 (runs/metal-tfm/step3/decisions.md S3-1 (3), (6), (7)): the defaults of the three Tuning fields of the blocked sum of the
# tiled path's matrix multiplies (config.BLOCK_FIELDS; hidden from Tuning.field_names / to_flat / to_dict at these values).
MM_BLOCK_DEFAULT = "auto"   # Tuning.mm_block: "auto" | 0 (the one chain, today's kernels) | a multiple of 8 (every site blocked)
MM_BLOCK_THR_DEFAULT = 3072 # Tuning.mm_block_thr = K_thr: "auto" blocks a site whose contraction length K exceeds it
MM_BLOCK_AUTO_DEFAULT = 64  # Tuning.mm_block_auto = b_auto: the block length "auto" gives such a site (64: decisions.md S3-20)
