"""Step 2b (RMSNorm; runs/metal-tfm/step2b/decisions.md S2B-1 (2) / (3), S2B-12 C1): the defaults of reference.rms_norm /
reference.rms_backward. defaults.py is not edited in step 2b (S2B-12 C1: every chunk's sidecar needs it byte-equal to the pin);
the py lint allows no number literal above 2 outside hw.py / defaults.py / limits.py, so the tile edge is hw's name.

Forward forms (reference.rms_norm): "plain" = torch row sums and torch.rsqrt (the float64 R, impl "exact", every explicit caller;
the signature default); "simd" = the threadgroup (ln_mm / ffn) and tiled (row_stats + mm_rows) kernels' order: REF_LN_LANES
lane-strided sums of fl(x x) from +0, simd_sum in REF_LN_BUTTERFLY order, / d, + eps (float32), rsqrt as REF_LN_RSQRT /
REF_LN_RSQRT_NOF64 (defaults.py); "frag" = the register kernels' order (ln_mm_reg / ffn_reg): per REF_RMS_TILE-wide column tile
the lane's column pair, nnx_tree_sum over the tiles, then the REF_RMS_TILE / 2 lanes of the row (xor 1, then xor 2 in pair-lane
numbering). REF_RMS_FORM: the form reference.block_forward uses for impl "blocked" (every blocked comparator, both norms, every
arm: C3's one-form principle); the tests' shadow form is the other Metal form. Backward forms (reference.rms_backward): "plain"
(torch row sums), "tree" (reference.tree_sum, the row-sum convention of ln_backward in block_backward), "simd" (ln_bwd_rows),
"frag" (bwd_ffn / bwd_qkv: per lane and tile fl(fl(+0 + p0) + p1), nnx_tree_sum, the 4-lane rowsum); REF_RMS_BWD_FORM:
block_backward's. Every name is a module attribute (configurable as the defaults.py names are)."""

from nnx_tfm.metal import hw as _HW

REF_RMS_FORMS = ("plain", "simd", "frag")
REF_RMS_FORM = "simd"
REF_RMS_BWD_FORMS = ("plain", "tree", "simd", "frag")
REF_RMS_BWD_FORM = "tree"
REF_RMS_TILE = _HW.MMA              # the register forms' tile edge (simdgroup_float8x8)
