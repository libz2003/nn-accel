"""Tuning defaults, the tuner's grid and timing counts (DESIGN-metal.md §3.2, §3.8; one of the three files that may hold numbers).

DEFAULTS is the flat dotted-name table of every Tuning field with its default. These are the "P defaults" of §3.2; for other
configurations Tuning.default_for() keeps them where they fit and otherwise shrinks M, then Nt, then kc (§3.2, §3.3).
"""

ROW_KERNELS = ("ln_mm", "ffn", "ff2", "bwd_ffn", "bwd_qkv", "mm_rows")   # prefixes with rows / cols / kc / sg / stage_w

DEFAULTS = {
    # F1: LN1 + qkv (fast path)
    # step 1b: cols 64 -> 32, sg 4 -> 2, stage_w True -> False (measured: step1b/perf/perf.md; was the step-1 "best tried")
    "ln_mm.rows": 32, "ln_mm.cols": 32, "ln_mm.kc": 32, "ln_mm.sg": 2, "ln_mm.stage_w": False, "ln_mm.col_split": 1,
    # step 1b: the F1 form (False: ln_mm.metal.in; True: rows in register fragments, ln_mm_reg.metal.in) and its fragment budget
    "ln_mm.reg_form": False, "ln_mm.reg_tiles": 48,
    # F3: proj + LN2 + ff1 + gate (+ ff2)
    # step 1b: cols 32 -> 16 (the register form's column tiles per pass), stage_w True -> False (the threadgroup form, used only
    # when the register form does not fit)
    "ffn.rows": 32, "ffn.cols": 16, "ffn.kc": 32, "ffn.sg": 4, "ffn.stage_w": False, "ffn.fuse_ff2": True,
    # step 1b: the F3 form (False: threadgroup row block, ffn.metal.in; True: each simdgroup keeps its rows in register
    # fragments, ffn_reg.metal.in) and the register form's budget (8x8 fragments live per lane at the widest phase,
    # config.ffn_reg_tiles); ffn.cols = its column tiles per pass x 8; ffn.kc / ffn.stage_w are not used by the register form
    "ffn.reg_form": True, "ffn.reg_tiles": 48,
    # F4: ff2 + residual (when not fused)
    "ff2.rows": 32, "ff2.cols": 64, "ff2.kc": 32, "ff2.sg": 4, "ff2.stage_w": True,
    # step 1b: the F4 form (True: rows in register fragments, ff2_reg.metal.in) and its fragment budget
    "ff2.reg_form": True, "ff2.reg_tiles": 48,
    # G1, G3 (step 2): register forms (templates bwd_ffn / bwd_qkv). rows = 8 RA sg rows per threadgroup (RA row tiles per
    # simdgroup), cols = 8 x the column tiles per pass (G1: hidden tiles of a dhid pass and E tiles of a do pass; G3: dqkv
    # reduction tiles loaded per step), stage_w = the weight tiles of the current chunk staged in threadgroup memory and shared
    # by the simdgroups (False: straight from device memory, as the forward register forms), kc = the staged chunk (G1: rows of
    # W2 / Wproj and columns of W1 per stage; G3: rows of Wqkv), reg_tiles = the 8x8 fragments one lane may hold (config.reg_need),
    # psum_tg = the 1-D partial sums reduced over the threadgroup's simdgroups in threadgroup memory (one partial row per
    # threadgroup; False: one partial row per simdgroup, no threadgroup memory). Defaults: see BWD_CANDIDATES below.
    # bwd_ffn measured (runs/metal-tfm/step2/core/sweep_G1_r2.json, P B 1024, dev numbers): rows 64 / sg 8 / cols 8 / staged
    # kc 64 0.40 ms vs 0.52 for rows 32 / sg 4 / cols 16 / unstaged; bwd_qkv: the unstaged rows 32 / sg 4 / cols 16 was best
    # (sweep_G3_r1.json; staging 1.4-2x slower); colsum.chunk 32 (sweep_CS_r1.json, 0.90x of chunk 16)
    "bwd_ffn.rows": 64, "bwd_ffn.cols": 8, "bwd_ffn.kc": 64, "bwd_ffn.sg": 8, "bwd_ffn.stage_w": True,
    "bwd_ffn.reg_tiles": 48, "bwd_ffn.psum_tg": True,
    "bwd_qkv.rows": 32, "bwd_qkv.cols": 16, "bwd_qkv.kc": 32, "bwd_qkv.sg": 4, "bwd_qkv.stage_w": False,
    "bwd_qkv.reg_tiles": 48, "bwd_qkv.psum_tg": True,
    # the tiled backward path's matmul y = A W (W not transposed; register form, template bwd_mm): rows per threadgroup (8 RA sg),
    # cols = 8 x column tiles per threadgroup (grid y = column blocks), sg, fragment budget
    "bwd_mm.rows": 32, "bwd_mm.cols": 32, "bwd_mm.sg": 4, "bwd_mm.reg_tiles": 48,
    # the tiled path's general matmul (§3.4)
    "mm_rows.rows": 32, "mm_rows.cols": 64, "mm_rows.kc": 32, "mm_rows.sg": 4, "mm_rows.stage_w": True,
    # grouped weight-gradient kernel (step 2, §5.2; template wgrad.metal.in, config.Wgrad): rows per segment (at least), output
    # tile tile_o x tile_i per threadgroup, sg simdgroups as a ksplit x (o x i) grid, acc = accumulator tiles per simdgroup
    # (budget), ln_on_load / hid_on_load (with save.* = recompute: x~ / hid computed while loading B), bias ("psum": from G1 /
    # G3's partial sums; "ones": a ones column of B), segs / part_mb (segment cap; partial-buffer budget, MiB), red_threads
    # (threads per threadgroup of the reduction dispatch)
    # Measured (runs/metal-tfm/step2/wgrad/logs/sweep_*_{1..5}.json, dev numbers, P / B 1024, X 512; "tail" = colsum + weight
    # gradients): tile 64 x 32, sg 8, ksplit 4 (2 simdgroups x 16 accumulator tiles per k slice), segs 16: P 0.397 ms vs 0.504 for
    # colsum + 4 torch.mm, B 0.285 vs 0.407, X 1.618 vs 1.618 (equal); the step-2 first guess (32 x 32, sg 4, ksplit 1, segs 64)
    # was 0.571 on P. mode kernel and colsum.mode in_wgrad by these measurements (§3.2: "第 2 步按测量定").
    "wgrad.rows": 512, "wgrad.tile_o": 64, "wgrad.tile_i": 32, "wgrad.sg": 8, "wgrad.acc": 16, "wgrad.ln_on_load": True,
    "wgrad.mode": "kernel", "wgrad.ksplit": 4, "wgrad.hid_on_load": True, "wgrad.bias": "psum", "wgrad.segs": 16,
    "wgrad.part_mb": 256, "wgrad.red_threads": 256,
    # attention (fast), streaming attention (tiled), attention backward
    "attn.samples": 2, "attn.heads": 8, "attn.regs": 32, "attn.lanes": 0, "attn.acc": "reg",
    "attn_stream.kblock": 32, "attn_stream.qblock": 32, "attn_stream.heads": 4,
    # attention backward (step 2, attn_bwd.py; fast G2 = template bwd_attn, tiled = attn_stream_bwd PHA + PHB). samples 2 -> 1 and
    # regs 32 -> 64 measured by the attention-backward agent (runs/metal-tfm/step2/attn/attn.md: S 1 0.256 / 0.060 ms vs S 2
    # 0.287 / 0.071 on P / B; regs = 2 x attn.regs makes the auto lanes the forward's, so the recomputed scores equal F2's bit
    # for bit). lanes 0 = the forward's resolved lanes (attn_bwd.AttnBwdTuning.from_tuning). renorm: P = exp(s - lse) / Z
    # (deviation 70); dsum: D = dO . O ("o", §5.1) or from this pass's P ("p"); sum_block: terms per partial of the long sums
    # (0 = one sequential sum); stream_*: the tiled kernels' blocks (PHA query rows / key block; PHB key group / query stage;
    # heads per threadgroup; staging in threadgroup memory; accumulators reg / tg)
    "bwd_attn.samples": 1, "bwd_attn.heads": 8, "bwd_attn.lanes": 0, "bwd_attn.regs": 64, "bwd_attn.stage": "per_phase",
    "bwd_attn.renorm": True, "bwd_attn.dsum": "o", "bwd_attn.sum_block": 32,
    "bwd_attn.stream_qblock": 32, "bwd_attn.stream_kblock": 32, "bwd_attn.stream_kgroup": 32, "bwd_attn.stream_qstage": 32,
    "bwd_attn.stream_heads": 4, "bwd_attn.stream_stage": True, "bwd_attn.stream_acc": "reg",
    # step 1b: how the register forms store a full 8x8 tile to device memory: "pk2" = each lane writes its two elements as one
    # packed_float2, "simd" = simdgroup_store
    "frag_store": "pk2",
    # paths
    "path": "auto", "path_by_kernel": {},
    # tiled helpers, 1-D gradient sums
    "row_stats.rows": 8, "row_stats.sg": 4,
    "ln_bwd.rows": 8, "ln_bwd.sg": 4,
    "colsum.chunk": 32, "colsum.threads": 256, "colsum.mode": "in_wgrad",
    # what the forward saves
    "save.ln_out": "save", "save.hid": "save", "save.attn": "lse",
    # code generation, budgets
    "fp_contract": "off", "tg_mem_bytes": 32768, "acc_max": 16,
    # debug switches (tests only; not tuned)
    "debug.nan_fill": False, "debug.mutation": "", "debug.dhid": False,
    # the stub-block arm (§9.3): every forward dispatch replaced by a one-thread stub kernel (same allocations, same dispatch
    # count, almost no GPU work; outputs are NOT computed)
    "debug.stub": False,
}
# attn.lanes / bwd_attn.lanes 0 = "the smallest power of two that meets the regs budget" (§3.3)

MIB_BYTES = 1 << 20         # the unit of wgrad.part_mb

# legal values of the enumerated fields
CHOICES = {
    "attn.acc": ("reg", "tg"),
    "bwd_attn.stage": ("per_phase", "all"),
    "bwd_attn.dsum": ("o", "p"),
    "bwd_attn.stream_acc": ("reg", "tg"),
    "path": ("auto", "fast", "tiled"),
    "colsum.mode": ("two_dispatch", "last_group", "in_wgrad"),
    "save.ln_out": ("save", "recompute"),
    "save.hid": ("save", "recompute"),
    "save.attn": ("lse", "probs"),
    "wgrad.mode": ("mm", "kernel"),
    "wgrad.bias": ("psum", "ones"),
    "fp_contract": ("off", "fast"),
    "frag_store": ("pk2", "simd"),
}
PATH_KERNELS = ("ln_mm", "attn_fwd", "ffn", "ff2", "bwd_ffn", "bwd_attn", "bwd_qkv")   # keys of path_by_kernel
PATH_VALUES = ("fast", "tiled")

# shrink order of default_for() for a row kernel that does not fit: M first, then Nt, then kc (§3.2), then sg
SHRINK_ROWS = (64, 32, 16, 8)
SHRINK_COLS = (64, 32, 16, 8)
SHRINK_KC = (32, 16, 8)
SHRINK_KC_BWD = (64, 32, 16, 8)     # step 2: staged chunk of the backward register forms (bwd_ffn / bwd_qkv .kc)
# default_for keeps F3 fused only while the fused row tile has at least this many rows (a fused tile re-reads all FFN weights
# per row group; X at M 8 measured 0.35 TFLOP/s fused); below it, the unfused F3 + F4 is the default when it fits
FUSE_MIN_ROWS = 32
# register forms (ffn / ln_mm / ff2 .reg_form): simdgroup counts default_for tries, as divisors of the Tuning's sg (sg, sg / 2,
# sg / 4); deviation 61 (verify C6: was an inline list in config._fit_reg)
SHRINK_REG_SG_DIVS = (1, 2, 4)
# fp_contract values that keep the §6.1 gate bit-exact for the gated kinds that T15c checks (fast measured: 749 / 13685
# mismatches of hid against qswiglu_f32_exact on P B 7, verify/out/adv_misc.json)
FP_CONTRACT_GATE_EXACT = ("off",)
GATE_EXACT_KINDS = ("qswiglu", "rswiglu")

# ================================================================ the tuner (§3.8; step 1b: every forward kernel)
# TUNE_GRID: the values the tuner tries. Generic row-kernel axes ("rows", "sg", "cols", "kc", "stage_w", "col_split",
# "fuse_ff2") apply to the threadgroup forms of ln_mm / ffn / ff2 and to mm_rows; "<kernel>.<field>" entries are specific.
# Merged from the step-1b perf agent's PERF_CANDIDATES (register forms, frag_store; runs/metal-tfm/step1b/perf/perf.md):
# - "reg.rows_sg": (rows, sg) pairs of a register form (rows a multiple of 8 sg; RA = rows / (8 sg) = 1 or 2 row tiles per
#   simdgroup); "<kernel>.cols@reg": its column tiles per pass x 8.
# - "<kernel>.reg_tiles": the fragment budgets. reg_tiles changes no generated code (it only gates the fit), so the tuner does
#   not time it: a register layout gets the smallest listed budget that holds its fragments; a layout that needs more than the
#   largest listed value is not tried (the spill rule then drops the larger tiles that do spill).
# - "<kernel>.reg_form", "ffn.fuse_ff2@reg" (both values) are covered by the tuner's variants (tune.py VARIANTS).
TUNE_GRID = {
    "rows": (8, 16, 32, 64), "sg": (1, 2, 4, 8), "cols": (16, 32, 64), "kc": (8, 16, 32), "stage_w": (True, False),
    "col_split": (1, 2), "fuse_ff2": (True, False),
    "row_stats.rows": (8, 16, 32), "row_stats.sg": (1, 2, 4),
    "reg.rows_sg": ((8, 1), (16, 2), (32, 4), (64, 8), (16, 1), (32, 2), (64, 4)),
    "ln_mm.cols@reg": (16, 32, 64), "ffn.cols@reg": (8, 16, 32), "ff2.cols@reg": (32, 64, 128),
    "ln_mm.reg_tiles": (32, 48, 64), "ffn.reg_tiles": (32, 48, 64, 80), "ff2.reg_tiles": (32, 48, 64),
    "frag_store": ("pk2", "simd"),
    "attn.samples": (1, 2, 4), "attn.heads": (1, 2, 4, 8), "attn.regs": (16, 32, 64), "attn.lanes": (0, 2, 4, 8, 16),
    "attn.acc": ("reg", "tg"),
    "attn_stream.kblock": (16, 32, 64), "attn_stream.qblock": (8, 16, 32, 64), "attn_stream.heads": (1, 2, 4, 8),
}
TUNE_WARMUP = 3             # calls of each arm before a measurement (at least; and at least TUNE_WARMUP_S of alternating calls)
TUNE_WARMUP_S = 0.05        # the GPU clocks down while a candidate compiles (~0.3 s): the first ~15-20 ms after idle are slow
TUNE_REPS = 20              # samples per arm in one confirming measurement
TUNE_SCREEN_REPS = 7        # samples per arm in the screening measurement (one, interleaved with the current best)
TUNE_SAMPLE_S = 0.008       # one sample = enough calls between two synchronize() to take about this long (one call is too short)
TUNE_INNER_MAX = 64         # at most this many calls per sample
TUNE_ROUNDS = 2             # coordinate-descent rounds over the stages
TUNE_WIN = 0.05             # a candidate wins only if >= 5 % faster than the current best in TUNE_CONFIRM independent measurements
TUNE_CONFIRM = 3            # step 1b round 2 (verify T1): 3 (was 2)
# noise control (verify T1, deviation 62): before a stage set is first confirmed, TUNE_AA_PAIRS measurements of the current best
# against ITSELF (TUNE_REPS sample pairs each) give its A/A spread; a win then needs max(TUNE_WIN, TUNE_AA_MULT x the A/A IQR
# half-width) in every confirmation. The final guard reverts each accepted change whose leave-one-out gain on the whole layer is
# below TUNE_LOO_WIN in either of TUNE_CONFIRM measurements, then keeps the bundle only if it is not slower than the default.
TUNE_AA_PAIRS = 6
TUNE_AA_MULT = 2.0
TUNE_AA_Q = (0.25, 0.75)    # the A/A interquartile range
TUNE_LOO_WIN = 0.025
TUNE_SCREEN_KEEP = 0.975    # a screened candidate becomes a finalist only if its screening ratio (cand / best) is below this
TUNE_FINALISTS = 3          # finalists per phase (best screening ratios first)
TUNE_ABORT = 1.5            # screening stops after TUNE_ABORT_AFTER pairs when the candidate is already this much slower
TUNE_ABORT_AFTER = 2
TUNE_SPILL = 2.0            # one tile step up and > 2x the time: register spill, drop this step and the larger ones
TUNE_PHASE_A_SHARE = 0.7    # share of a stage's time slot for the joint main-axis phase (the rest: one-axis-at-a-time phase)
TUNE_BUDGET_S = 120
# step 2 fix (verify N3): a training tune also covers the backward coordinates g1 / g2 / g3 / wg; P needed 140 s for full
# coverage, X left 541 candidates untimed at 270 s. The training default budget (no explicit budget_s, no configure()):
TUNE_BUDGET_TRAIN_S = 300
TUNE_GUARD_SHARE = 0.05     # share of the budget kept for the final guard (tuned vs default on the whole layer forward)
# ================================================================ BWD_CANDIDATES (step 2: the backward kernels' tuner grid)
# The values the tuner (step 3) tries for every step-2 knob; the defaults above are the first measured choice (runs/metal-tfm/
# step2/core/core.md). Register forms: (rows, sg) pairs with rows a multiple of 8 sg (RA = rows / (8 sg) row tiles per simdgroup).
BWD_CANDIDATES = {
    "bwd_ffn.rows_sg": ((8, 1), (16, 2), (32, 4), (64, 8), (16, 1), (32, 2), (64, 4)),
    "bwd_ffn.cols": (8, 16, 32), "bwd_ffn.stage_w": (False, True), "bwd_ffn.kc": (8, 16, 32, 64),
    "bwd_ffn.reg_tiles": (32, 48, 64, 80), "bwd_ffn.psum_tg": (True, False),
    "bwd_qkv.rows_sg": ((8, 1), (16, 2), (32, 4), (64, 8), (16, 1), (32, 2), (64, 4)),
    "bwd_qkv.cols": (8, 16, 32), "bwd_qkv.stage_w": (False, True), "bwd_qkv.kc": (8, 16, 32, 64),
    "bwd_qkv.reg_tiles": (32, 48, 64), "bwd_qkv.psum_tg": (True, False),
    "bwd_mm.rows_sg": ((8, 1), (16, 2), (32, 4), (64, 8), (32, 2), (64, 4)), "bwd_mm.cols": (16, 32, 64),
    "bwd_mm.reg_tiles": (32, 48, 64),
    "ln_bwd.rows": (8, 16, 32), "ln_bwd.sg": (1, 2, 4, 8),
    "colsum.chunk": (8, 16, 32, 64), "colsum.threads": (64, 128, 256, 512),
    "save.ln_out": ("save", "recompute"), "save.hid": ("save", "recompute"),     # memory / traffic trade (§4.4); frozen in the cache
    # attention backward (attn_bwd.TUNE_AXES: fast samples / heads / lanes / regs / stage; tiled the stream_* fields + lanes /
    # regs). renorm and dsum are numerics, not speed: one value each (the default; the other only by override)
    "bwd_attn.samples": (1, 2, 4), "bwd_attn.heads": (1, 2, 4, 8), "bwd_attn.lanes": (0, 2, 4, 8, 16),
    "bwd_attn.regs": (16, 32, 64), "bwd_attn.stage": ("per_phase", "all"), "bwd_attn.sum_block": (16, 32, 64),
    "bwd_attn.renorm": (True,), "bwd_attn.dsum": ("o",),
    "bwd_attn.stream_qblock": (8, 16, 32, 64), "bwd_attn.stream_kblock": (16, 32, 64), "bwd_attn.stream_kgroup": (8, 16, 32, 64),
    "bwd_attn.stream_qstage": (16, 32, 64), "bwd_attn.stream_heads": (1, 2, 4, 8), "bwd_attn.stream_stage": (True, False),
    "bwd_attn.stream_acc": ("reg", "tg"),
    # step 2-wgrad: the grouped weight-gradient kernel and the 1-D sums' mode. wgrad.acc gates the fit only (the tuner gives a
    # layout the smallest listed budget that holds it, as reg_tiles); part_mb is a memory budget (one value)
    "wgrad.mode": ("kernel", "mm"), "colsum.mode": ("in_wgrad", "two_dispatch"),
    "wgrad.tile_o": (16, 32, 64), "wgrad.tile_i": (16, 32, 64), "wgrad.sg": (1, 2, 4, 8), "wgrad.ksplit": (1, 2, 4, 8),
    "wgrad.acc": (16, 20, 24), "wgrad.rows": (256, 512, 1024), "wgrad.segs": (8, 16, 32, 64), "wgrad.part_mb": (256,),
    "wgrad.red_threads": (128, 256, 512), "wgrad.ln_on_load": (True, False), "wgrad.hid_on_load": (True, False),
    "wgrad.bias": ("psum",),          # "ones" is refused by validate (deviation 74 c)
}
# backward fields default_for re-fits (shrink order of the register forms as the forward's: sg divisors, rows, cols; then psum_tg
# off; nothing fits -> the tiled path)
BWD_ROW_KERNELS = ("bwd_ffn", "bwd_qkv")

# the correctness check of every accepted winner (§3.8, §7): Metal vs the CPU float64 reference on B <= TUNE_CHECK_B (same C,
# K), with the float32 baselines on the same batch; input groups (name, weight scale): gaussian x, PyTorch-default weights x
# scale, LN gains 1 + spread N(0, 1), LN biases spread N(0, 1); seeds TUNE_CHECK_SEED + run (run 0..RULE_POOL_RUNS - 1)
TUNE_CHECK_B = 64
TUNE_CHECK_GROUPS = (("gauss_w1", 1.0), ("gauss_w3", 3.0))
# step 1b round 2 (verify T2 / C4, deviation 62): a second, small batch TUNE_CHECK_B_SMALL (odd: partial last row tiles and
# sample groups) with the special groups the tests found form bugs on; ill-conditioned groups get the deviation-46 / 60
# baselines (blocked MPS for every tensor, + blocked k_block 1 on the CPU; no torch MPS in the offset groups). Every check also
# requires the inference y == the training y bit for bit and a second training run bit-identical.
TUNE_CHECK_B_SMALL = 3
TUNE_CHECK_SMALL_GROUPS = (("gauss_w1", 1.0), ("const_rows", 1.0), ("offset_1e2", 1.0), ("offset_1e4", 1.0), ("scores_1e4", 1.0))
TUNE_CHECK_ILL = ("offset_1e2", "offset_1e4", "scores_1e4")
TUNE_CHECK_CONST_EVERY = 3        # const_rows: every 3rd row constant (= tests/t15_common apply_special)
TUNE_CHECK_SCORES_F = 100.0       # scores_1e4: the q and k rows of w_qkv / b_qkv x 100
# tuning-cache integrity (verify T3, deviation 62): fields the tuner never sets; a cache entry whose value differs from the
# default is rejected by lookup() and refused by store() (a debug.stub / debug.mutation entry would run wrong kernels)
TUNE_FROZEN_PREFIXES = ("debug.", "save.")
TUNE_FROZEN_FIELDS = ("fp_contract", "tg_mem_bytes", "acc_max", "bwd_attn.renorm", "bwd_attn.dsum")   # step 2: numerics of G2
TUNE_CHECK_LN_SPREAD = 0.3
TUNE_CHECK_SEED = 3_080_000
# step 2 fix (verify N5) + fix round 2 (recheck R5): the weight-gradient tail is also checked stage-locally at long segments
# (rows per segment grow with B once the segment cap is reached). A cache entry serves every B of its bucket (tune.b_bucket),
# so the check runs at the bucket's TOP B when its estimated extra memory (tune.tail_check_bytes) is at most
# TUNE_CHECK_LONG_MAX_GB (override: tune.configure(tail_check_gb=...)), else at the largest B that fits. The longest wgrad
# segment (rows) the checks covered is stored in the entry (tail_rows_checked); lookup() and a model's prepared Tuning fall back
# to the default (reason logged) for a run whose segments are longer.
TUNE_CHECK_LONG_MAX_GB = 4.0
GIB_BYTES = 1 << 30
# tail_check_bytes (an estimate; T16g taillong records the measured process memory next to it): float32 columns per row on
# MPS (x, the saved forward tensors, dy and the backward intermediates: d, E, F1, h, H multiples + small stats), the CPU float64
# x, the largest product's operand copies (float64 + float32) and a factor for the allocators' cached blocks
TAIL_EST_COLS = {"d": 8, "E": 8, "F1": 2, "h": 1, "H": 2, "one": 8}
TAIL_EST_X64_FLOATS = 2
TAIL_EST_PAIR_FLOATS = 3
TAIL_EST_CACHED = 2
TUNE_CHECK_LONG_SEED = 3_090_000
# the §7 rule (DESIGN-metal.md §7 + deviation 46 (b)): e_inf <= RULE_FACTOR e_inf_b + RULE_EINF_ABS and (n >= RULE_SMALL)
# e_2 <= RULE_FACTOR e_2_b + RULE_E2_ABS; a tensor with n < RULE_SMALL elements is judged on e_inf over RULE_POOL_RUNS runs
RULE_FACTOR = 4.0
RULE_E2_ABS = 2.0 ** -22
RULE_EINF_ABS = 2.0 ** -20
RULE_SMALL = 256
RULE_POOL_RUNS = 8
# reference.py _linear_seq (the Metal-order k_block = 1 baseline, deviation 60 (a)): float32 elements per numpy block (memory cap)
REF_SEQ_CHUNK = 1 << 24
# reference.layer_norm formulation (step 2 fix round 6, F1 / C3; DESIGN-metal.md §4.2, §7). Forms:
#   "plain"          two-pass LN with torch row sums (unchanged since step 1): the float64 R and every explicit caller (the
#                    signature default);
#   "corrected"      templates/ln_mm.metal.in :66-100 (= ffn.metal.in's LN2): lane-strided row sums over REF_LN_LANES lanes, the
#                    simd_sum reduction in REF_LN_BUTTERFLY order, mu0 = S / d, t = x - mu0, mu = mu0 + sum(t) / d (deviation 59),
#                    var = (sum t^2 - (sum t)^2 / d) / d (Chan term, deviation 35), (var < 0 ? 0 : var), r = rsqrt(var + eps);
#   "welford_shift"  templates/row_stats.metal.in :26-67 (tiled path): per-lane Welford on x - x[0], Chan merge in the template's
#                    explicit shuffle order REF_LN_WELFORD_MERGE, mean as "corrected", var = M2 / d.
# REF_LN_FORM: the form reference.block_forward uses for impl "blocked" (every counting float32 blocked comparator: blocked_cpu,
# blocked_seq, blocked_mps, morder_cpu's forward, the T16 mock, tune.RefCheck, t15_rule.cand_forward); ONE form for every arm (C3).
REF_LN_FORMS = ("plain", "corrected", "welford_shift")
REF_LN_FORM = "corrected"
REF_LN_LANES = 32                   # lanes of the row sums: the simdgroup width (= hw.SIMD = the templates' NNX_SIMD)
REF_LN_BUTTERFLIES = ("xor_desc", "xor_asc", "seq")
REF_LN_BUTTERFLY = "xor_desc"       # simd_sum order modelled: xor_desc (v_l += v_(l xor off), off = L/2 .. 1), xor_asc (off = 1 .. L/2),
                                    # seq (lane 0 + lane 1 + ... in lane order); the hardware order is probed by F3 (not known)
REF_LN_WELFORD_MERGE = "xor_desc"   # row_stats.metal.in :37: for (off = NNX_SIMD / 2; off > 0; off /= 2) (explicit in the template)
# float32 rsqrt of the corrected / welford_shift forms ("plain" keeps torch.rsqrt): "f64_round" = float64 rsqrt rounded to float32,
# results within REF_LN_TIE_REL (relative) of a float32 midpoint resolved exactly (= correctly rounded); "torch" = torch.rsqrt.
REF_LN_RSQRTS = ("f64_round", "torch")
REF_LN_RSQRT = "f64_round"
REF_LN_TIE_REL = 2.0 ** -45
# on a device without float64 (MPS): "device" = torch.rsqrt on the device, "cpu" = the REF_LN_RSQRT value computed on the CPU and
# moved back. Fix round 6 part B3b (main-decisions.md M6-66): "cpu", so blocked_mps's rsqrt is the documented corrected form's (C3:
# the templates' precise::rsqrt, correctly rounded on Metal). F3 (fix6/b1/handoff-b1.md, fix6/b1/out/b1_lnconf_an.json): Metal's
# mu / rs / x~ are bit-equal to transcriptions with a correctly rounded rsqrt on every row (simd 16470, frag 16470, tiled 10980);
# MPS torch.rsqrt is correctly rounded on only 73.7 % of 1.31M inputs (max 1 ulp off; fix6/b1/out/b1_lnconf.json mps_rounding).
# With "device" blocked_mps differed from blocked_cpu only through rsqrt (fix6/b3/out/run3/diag_bmps_rs.json: "cpu" -> mu1 / rs1 /
# xt1 bit-identical on all 64 runs of 8 draws; "device" -> rs1 differs on every run), widening rs1 bounds by 7-9 % (B3 LN kmut).
REF_LN_RSQRT_NOF64S = ("device", "cpu")
REF_LN_RSQRT_NOF64 = "cpu"

# ---------------------------------------------------------------- step 2 fix round 6, part A3 (main session 2026-11-10 ~06:50;
# runs/metal-tfm/step2/fix6/main-decisions.md C2 / C4 / C7 / C9, DECISIONS-round6.md F8-F12)
# F11 (C7): reference.block_backward's weight-gradient mode: "seq" = wgrad_seq (the grouped wgrad kernel's order; blocked_cpu /
# blocked_seq / morder_cpu always), "mm" = torch.mm(A^T, B) on the tensors' device (ops.py wgrad.mode "mm", the reference arm).
# REF_WGRAD_OF_ARM: the reference mode blocked_mps uses for an arm's Tuning wgrad.mode (fidelity principle E3-c / M5).
REF_WGRAD_MODES = ("seq", "mm")
REF_WGRAD_MODE = "seq"
REF_WGRAD_OF_ARM = {"kernel": "seq", "mm": "mm"}
# F12 (C9) / D2: the input groups where MPS's own LayerNorm is unfit (tiny / zero row variance), shared by the tests (t15_common
# MPS_LN_UNFIT must equal it; checked by fix6/a3 unit) and tune.py RefCheck (torch_mps is skipped there, as in the offset groups)
MPS_LN_UNFIT = ("scale_1e-3", "const_rows")
# F9: G2 conformance 'g2conf' = max|Metal dqkv - emulator dqkv| / max|emulator dqkv| (the emulator = t16_attn_bwd_unit.
# metal_order_dqkv on Metal's own qkv / lse / o / dO at the arm's lanes / renorm / dsum / sum_block). Report-only until part B3
# freezes G2_CONF_TAU (10 x the largest value on the disjoint calibration draws) and shows the >= 10x margin; judged mode with
# G2_CONF_TAU None fails closed. Overrides: env NNX_G2CONF_JUDGED ("0" / "1"), NNX_G2CONF_TAU (a float) (t16_common.g2conf_cfg).
G2_CONF_JUDGED = False
G2_CONF_TAU = None
G2_CONF_TAU_MARGIN = 10.0          # tau = this x the largest calibration value; the gate needs tau <= smallest signal / this
G2_CONF_GATE_EFFECT = 10.0         # gate draws: the mutant's CPU-emulated effect > this x tau
G2_CONF_GATE_CATCH = 0.8           # ... caught (g2conf > tau) on at least this share of them
G2_CONF_CALIB_SEED_BASE = 97_000_000   # attention-unit contract calibration draws: this + sha256 % 10^7 (grid: 16_000_000 + ...)
# F10: D6 / D6' (fix6/scripts/d6_check.py). D6: a fixed-seed scores_1e4 record failing without kinks at worst ratio <= D6_RATIO_MAX
# -> its exact cell (case, B, C, K, kv, arm) on D6_N fresh seeds ci D6_CI0 .. D6_CI0 + D6_N - 1 under g1q. D6' (C2, conditional):
# a T16 scores_1e4 record whose failing entries are only in D6P_ENTRIES (local dqkv; e2e entries of G2 and downstream) is the
# random tail iff gates (a)-(d) pass; (c) needs >= D6P_N_PERTURB seeded +-1-ulp perturbations of blocked_cpu's qkv
# (D6P_FLIP_SHARE of the elements, generator seed D6P_PERTURB_SEED0 + i, pooled run s: + D6P_PERTURB_RUN_STRIDE * s).
# D6P_ENABLED False: D6' refuses to run (the main session enables it at B6 with an explicit flag).
D6_CI0 = 60000
D6_N = 32
D6_RATIO_MAX = 2.0
D6_GROUP = "scores_1e4"
D6P_ENABLED = False
# D6P_ENTRIES (M6-11, main session 2026-11-10 ~08:10): local dqkv and the e2e entries of G2 and downstream ONLY; the LOCAL G3
# entries (dx, dln1_w, dln1_b, dw_qkv, db_qkv) are not D6' entries (their comparators take Metal's own dqkv as input, so G2 chaos
# cannot cause them): a record failing one of them goes through D6 or is a finding
D6P_ENTRIES = ("dqkv", "e2e:dqkv", "e2e:dx", "e2e:dln1_w", "e2e:dln1_b", "e2e:dw_qkv", "e2e:db_qkv")
D6P_N_PERTURB = 128
D6P_FLIP_SHARE = 0.5
D6P_PERTURB_SEED0 = 61_000_000
D6P_PERTURB_RUN_STRIDE = 1_000_003
G2_CONF_GATE_DRAWS = 4             # attention-unit contract --gate: draws per gate case x group (override: --gate-draws)
D6P_SIGN_UP_SHARE = 0.5            # D6' (c): the share of the flipped elements moved up (+1 ulp); the rest move down
# F14 (step 2 fix round 6 part A5b-3; runs/metal-tfm/step2/fix6/main-decisions.md M6-41 as amended by M6-47): the PAIRED reference
# of the T15 widening guard on the stage-local attention entries of the ill-conditioned groups (test-side only; tests/t15_common
# f14_cfg reads these, env overrides NNX_F14_PAIRED / NNX_F14_LAZY). When the widening w_X of a counting chain or family X (never a
# TORCH_DROPPABLE baseline) exceeds the guard's constant K (t15_common.WIDEN_K, never the environment K), every member m of X gets
# paired items P_m = the F14_PAIRED algorithms run on m's OWN float32 qkv, each judged against m's own local reference; the guard
# fires iff bound(kept set) / bound(kept set outside X + every P_m) > K. P_m never enters a bound.
# F14_SUITES / F14_GROUPS / F14_ENTRIES: the scope (F14_GROUPS = t15_common.ILL_CONDITIONED, unit-checked).
# F14_PAIRED: the algorithms (F14_KINDS): "torch" = reference._attention impl "torch" (the torch_cpu baseline's attention code
# path) for o; "v2" = q x scale32 in float32, then torch's score matmul; "v3" = float32 dot products in reversed head-dim order,
# then x scale32; v2 / v3 continue with torch's float32 softmax and P.V and own-key handling as impl "torch". lse of "torch" = F5
# (b)'s torch lse shadow computation (impl "exact" on the float32 qkv); lse of v2 / v3 = float32 logsumexp of their scaled scores.
# F14_FALLBACK: the pre-registered fallback list (M6-41 / M6-47 (d)), used only by an explicit override after acceptance (5) failed
# with F14_PAIRED. F14_LAZY: compute P_m only for triggered X (False: for every non-torch X of an in-scope entry, recorded; the
# verdicts are the same, unit-checked).
F14_SUITES = ("T15",)
F14_GROUPS = ("offset_1e2", "offset_1e3", "offset_1e4", "outlier", "scores_1e4")
F14_ENTRIES = ("o", "lse")
F14_KINDS = ("torch", "v2", "v3")
F14_PAIRED = ("torch",)
F14_FALLBACK = ("torch", "v2", "v3")
F14_LAZY = True
# Step 2 fix round 6 part A6 (runs/metal-tfm/step2/fix6/main-decisions.md M6-54, binding knobs; values unchanged from the literals
# they replace). D6P_BPRIME_FRACTION: D6' gate (b') (M6-11), tau x max|emulator dqkv| <= this x the record's local dqkv bound_inf
# (fix6/scripts/d6_check.py, was its BPRIME_FRACTION; test override classify(bprime_fraction=)). G2_CONF_MIN_OBSERVABLE: the F9
# gate's observable rows a (variant, path) needs, else untestable (M6-10; tests/t16_attn_bwd_unit, was GATE_MIN_OBSERVABLE;
# overrides gate_verdict(min_observable=) / --gate-min-observable). LN_KMUT_VAR_K: the F1 LN kmut row (d) scale f32(1 + k 2^-23)
# and LN_KMUT_MEANCORR_SKIP_D: the d where row (b) is not predicted visible on const_rows (M6-16; tests/t15_rule). F14_D_SOFT_*:
# the "soft" flag of F14's D information (M6-47 (e); tests/t15_common.f14_D): top-2 score gap > F14_D_SOFT_GAP_ULP ulp and
# exp(-gap) >= F14_D_SOFT_MIN_P.
D6P_BPRIME_FRACTION = 0.1
G2_CONF_MIN_OBSERVABLE = 4
LN_KMUT_VAR_K = 16
LN_KMUT_MEANCORR_SKIP_D = (16, 64)
F14_D_SOFT_GAP_ULP = 16
F14_D_SOFT_MIN_P = 2.0 ** -24
# Fix round 6 part B1 (CheckA2 CK2-5, M6-54; values unchanged): the M6-46 explained class "const_rows LN2" (T16 design I;
# runs/metal-tfm/step2/fix6/scripts/delta_ln2_test.py, read-only copy in step2/tests/summarize.py): a torch_cpu widening above
# DLN2_W_NEEDS_CLASS at K = inf needs the class; m1 the LN2 offset of torch's worst dxmid row >= DLN2_M1_OFFSET_MIN; m2_full
# torch_cpu_mln2's e_inf <= DLN2_M2_FACTOR x the max other counting baseline; dln2_w test <= DLN2_DLN2W_FACTOR x blocked_cpu's.
DLN2_W_NEEDS_CLASS = 10.0
DLN2_M1_OFFSET_MIN = 10.0
DLN2_M2_FACTOR = 2.0
DLN2_DLN2W_FACTOR = 2.0
# Fix round 6 part B1b (main-decisions.md M6-63): the attention unit's (tests/t16_attn_bwd_unit.py) C cap of the blocked baselines,
# per implementation (None = no cap; override: the unit's --blocked-c-max). blocked_cpu (F8's chain) counts at every C, so every
# case with C > 512 keeps a hand-written counting source that shares the kernels' formulation (F2's double-source premise; B2 limC
# offset_1e4 alt had torch_cpu alone and failed 1.041 with Metal = the emulator); blocked_mps keeps the cap of the pre-F8 autograd
# chain (device diversity is not part of the premise). Cost at the grid's largest C (limC C 4096), every pooled run (B1b probe 2):
# 139-141 s per comparator key per pooled run on average (140-143 s on run 0), T_full 1.93 h, peak RSS 1.22 GiB
# (fix6/b1b/out/m63/probe2_summary.json; probe 1, probe_summary.json, timed run 0 only and is superseded: CheckB1 CKB1-6).
ATTN_BLOCKED_C_MAX = {"blocked_cpu": None, "blocked_mps": 512}
# M6-52: environment overrides of the judging / comparator code. J = changes a verdict, bound, guard, shadow, F14, g2conf or the
# survey mode (tests/t15_common, tests/t16_common); N = changes Metal or comparator numerics (plan.py). Every suite output
# records the SET names ("judging_env" {name: value} + "judging_env_checked"; set = present in the environment, any value);
# verdict mode (step2/tests/summarize.py, tests/t15_rule, fix6/scripts/d6_check.py) calls an output with a set name INVALID; the
# fx6 runners refuse to start when one is set (step2/tests/run_t16.sh --judging-env-check). JUDGING_ENV_RUNNER: class O
# (operational), but refused at runner start as well (a leaked SKIP_MPS=1 makes every MPS part of a chunk "skipped" and the chunk
# report ok over its CPU parts only).
JUDGING_ENV_J = ("NNX_WIDEN_K", "NNX_SHADOW_MODE", "NNX_WIDEN_SURVEY", "NNX_F14_PAIRED", "NNX_F14_LAZY", "NNX_G2CONF_JUDGED",
                 "NNX_G2CONF_TAU")
JUDGING_ENV_N = ("NNX_METAL_TUNING", "NNX_METAL_DISABLE")
JUDGING_ENV_RUNNER = ("SKIP_MPS",)
