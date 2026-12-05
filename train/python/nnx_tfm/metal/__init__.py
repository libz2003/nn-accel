"""nnx_tfm.metal: the fused Metal transformer block (DESIGN-metal.md). Step 1: configuration, planning, generation, the custom ops
(forward only) and every forward kernel: F1 ln_mm (LN1 + qkv), F2 attn_fwd (ctx-full attention with candidates), F3 ffn (proj +
residual + LN2 + ff1 + gate (+ ff2 + residual)), F4 ff2_res, and the tiled path (row_stats, mm_rows, attn_stream_fwd) for sizes
beyond the on-chip fast path; debug.stub (the §9.3 stub arm). The backward is step 2.

    available()                                   MPS + compile_shader + custom_op
    BlockShape(d, H, dh, h, ffn, attn_bias, ffn_bias, eps), BlockShape.from_model(model)
    RunShape(B, C, K=0, n_max=0 (= pad8(C + K)), kv_only=False)
    Tuning(...), Tuning.default_for(shape, run), Tuning.from_flat({"ln_mm.rows": 16, ...}), t.override(dict), t.to_flat()
    check(shape, run, tuning=None) -> (ok, reason, path)
    tune(shape, run, budget_s=120, cache=None) -> Tuning      (eager only; tune_lookup(shape, run, cache) -> Tuning | None)
    block_forward(x, params, shape, run, tuning=None, kv_only=False, saved=False) -> y | (y, {name: tensor})
    block_backward(dy, x, params, saved, shape, run, tuning=None, kv_only=None) -> {GRAD_NAMES..., du, dxmid, do, dqkv, dhid}
                                                               (step 2: the same kernels as the autograd path, eager, for tests)
    plan_key(shape, run, tuning=None) -> key                   (eager planning of the functional entry)
    dump_source(key, path)
"""

from . import config, defaults, gen, hw, limits  # noqa: F401
from .config import BlockShape, RunShape, Tuning, check  # noqa: F401
from .plan import available, dump_source  # noqa: F401
from .tune import tune as _tune_impl, lookup as tune_lookup  # noqa: F401  (loads the module first; the function below then
#                                                               takes the name M.tune; the module is sys.modules["nnx_tfm.metal.tune"])

__all__ = ["available", "BlockShape", "RunShape", "Tuning", "check", "tune", "block_forward", "block_backward", "plan_key",
           "dump_source", "tune_lookup", "params_of", "PARAM_NAMES", "SAVED_NAMES", "GRAD_NAMES"]

PARAM_NAMES = ("ln1_w", "ln1_b", "w_qkv", "b_qkv", "w_proj", "b_proj", "ln2_w", "ln2_b", "w1", "b1", "w2", "b2")
SAVED_NAMES = ("mu1", "rs1", "xt1", "qkv", "lse", "o", "xmid", "mu2", "rs2", "xt2", "u", "hid")
GRAD_NAMES = ("dx",) + tuple("d" + n for n in PARAM_NAMES)


def tune(shape, run, budget_s=None, cache=None, train=True):
    """Auto-tune (eager only, §3.8) -> Tuning. cache: JSON file path (None = memory only). budget_s None: configure()'s value,
    else defaults.TUNE_BUDGET_TRAIN_S (train) / TUNE_BUDGET_S (inference)."""
    return _tune_impl(shape, run, budget_s, cache, train=train)


def params_of(block):
    """The 12 tensors of one block in PARAM_NAMES order (None for absent biases), from a dict or a model block (_Block)."""
    if isinstance(block, dict):
        return [block.get(n) for n in PARAM_NAMES]
    b = block
    return [b.ln1.weight, b.ln1.bias, b.qkv.weight, b.qkv.bias, b.proj.weight, b.proj.bias, b.ln2.weight, b.ln2.bias,
            b.ff1.weight, b.ff1.bias, b.ff2.weight, b.ff2.bias]


def norm_params(ps, shape, like):
    """Step 2b (S2B-1 (5)): the PARAM_NAMES list for the op. Under rmsnorm without bias a None ln1_b / ln2_b becomes a 0-element
    tensor (like.new_empty(0)); every other entry, and the whole list under layernorm or with the bias on, is returned as given
    (a missing LayerNorm bias stays refused by the op's schema; a non-empty RMS bias with the bias off is refused by
    ops.norm_bias_check). shape: anything with norm / norm_bias (a BlockShape; a TfmModel's attributes)."""
    if not config.rms_no_bias(shape):
        return ps
    return [like.new_empty(0) if (n in ("ln1_b", "ln2_b") and t is None) else t for n, t in zip(PARAM_NAMES, ps)]


def plan_key(shape, run, tuning=None):
    """Plan (eagerly: checks, tuning, source, compile) the functional entry; -> key. Raises NnxError E_UNSUPPORTED."""
    from ..spec import NnxError
    from . import plan as PL
    e, why = PL.plan_block(shape, run, tuning)
    if e is None:
        raise NnxError("E_UNSUPPORTED", "block_backend", why)
    return e.key


def _plan_key_traced(shape, run, tuning):
    return plan_key(shape, run, tuning)


try:   # under torch.compile the planning runs once at trace time and its key becomes a graph constant (§2.3)
    import torch as _torch
    _plan_key_traced = _torch._dynamo.assume_constant_result(_plan_key_traced)
except (ImportError, AttributeError):  # pragma: no cover
    pass


def block_forward(x, params, shape, run, tuning=None, kv_only=None, saved=False):
    """One block on rows x [N, d] (context rows of B samples, then their candidate rows; N = B * (C + K)).
    params: dict with PARAM_NAMES (biases may be missing / None) or a model block. kv_only: default run.kv_only.
    saved=False -> y (block_fwd_infer); saved=True -> (y, {SAVED_NAMES: tensor}) via block_fwd_train.
    In a kv_only layer y and the candidate-only saved tensors have B * K rows (§4.6)."""
    import torch
    from ..spec import NnxError
    from . import ops as OP
    kv = run.kv_only if kv_only is None else bool(kv_only)
    if x.device.type != "mps":
        raise NnxError("E_UNSUPPORTED", "block_backend", f"device: {x.device}")
    if x.dtype != torch.float32:
        raise NnxError("E_UNSUPPORTED", "block_backend", f"dtype: {x.dtype}")
    if x.shape[0] != run.N or x.shape[1] != shape.d:
        raise ValueError(f"block_forward: x has shape {tuple(x.shape)}, run / shape say [{run.N}, {shape.d}]")
    key = _plan_key_traced(shape, run, tuning)
    ps = params_of(params)
    ps = norm_params(ps, shape, x)                 # step 2b (S2B-1 (5))
    if saved:
        out = OP.block_fwd_train(x, *ps, run.B, run.C, run.K, key, kv)
        return out[0], dict(zip(SAVED_NAMES, out[1:]))
    return OP.block_fwd_infer(x, *ps, run.B, run.C, run.K, key, kv)


def block_backward(dy, x, params, saved, shape, run, tuning=None, kv_only=None):
    """The block backward as a function (tests; the autograd path calls the same code through ops.block_bwd): dy [rows, d]
    (rows = N, or B*K in a kv_only layer), the block input x, params (dict / model block), saved = the dict block_forward(...,
    saved=True) returned. -> dict: GRAD_NAMES (dx, dln1_w, ..., db2; None for an absent bias) and the stage outputs du, dxmid,
    do, dqkv, and dhid (None unless tuning debug.dhid)."""
    from . import ops as OP
    from . import plan as PL
    kv = run.kv_only if kv_only is None else bool(kv_only)
    key = _plan_key_traced(shape, run, tuning)
    e = PL.entry(key)
    ps = params_of(params)
    ps = norm_params(ps, shape, x)                 # step 2b (S2B-1 (5))
    w = {n: (t.contiguous() if t is not None else None) for n, t in zip(OP.WEIGHTS, ps)}
    OP.norm_bias_check(e.shape, w["ln1_b"], w["ln2_b"])        # step 2b
    sv = {n: saved[n].contiguous() for n in SAVED_NAMES}
    r = OP.run_backward(e, dy.contiguous(), x.contiguous(), sv, w, run.B, run.C, run.K, kv)
    if "_dhid" in r:
        OP.DEBUG_DHID[key] = r["_dhid"]
    out = {}
    for g, n in zip(GRAD_NAMES, OP.GRADS):
        t = r[n]
        absent = g[1:] in PARAM_NAMES and w[g[1:]] is None
        out[g] = None if absent else t
    if config.rms_no_bias(shape):                  # step 2b (S2B-1 (5)): no RMS bias -> None, as the reference returns
        out["dln1_b"] = out["dln2_b"] = None
    out.update(r["_inter"])
    return out
