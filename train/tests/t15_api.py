"""The one place where the T15 tests touch the Metal block's API (DESIGN-metal.md §2, §3, §10.1). Written from the spec only,
before the implementation existed; where the spec leaves a detail open, the choice below is an ASSUMPTION (marked "assumed"),
listed here so the integrator can reconcile it in this file alone:

  A1  nnx_tfm.metal exports BlockShape, RunShape, Tuning, check, block_forward, available (§2.1, §10.1); gen.generate (§3.7).
  A2  BlockShape(d=, H=, dh=, h=, ffn=, attn_bias=, ffn_bias=, eps=) keyword construction; RunShape(B=, C=, K=[, n_max=]).
  A3  Tuning.default_for(shape, run) -> Tuning; overrides with dotted names {"ln_mm.rows": 8, "path": "tiled", ...} (the
      NNX_METAL_TUNING spelling of §2.1) applied by the first that exists of: tuning.override(d), .with_overrides(d), .replace(d),
      .updated(d), .merge(d), Tuning.from_dict({**tuning.to_dict(), **d}) (flat or nested dicts). Read back with to_dict()
      or dataclasses.asdict (flattened to dotted names).
  A4  Debug switches are Tuning overrides: "debug.nan_fill": True (§4.6, §8.3), "debug.mutation": <name> (T15e) with the names
      reference.MUTATIONS (cand_no_self, cand_sees_cands, var_unbiased, no_eps, var_e_x2, swap_ac, skip_last_row_group,
      pad_nonzero).
  A5  check(shape, run, tuning) -> (ok, reason, path) with path a dict kernel -> "fast" | "tiled"; kernel keys = the template /
      Tuning prefix names: ln_mm, attn_fwd (or attn), ffn, ff2_res (or ff2), ...
  A6  block_forward(x, params, shape, run, tuning, kv_only=False) -> (y, saved). x [N, d] float32 on MPS in the §4.1 row layout;
      params a dict with the op argument names ln1_w, ln1_b, w_qkv, b_qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2 (None
      for an absent bias); saved = the §5.4 list (mu1, rs1, xt1, qkv, lse|P, o, xmid, mu2, rs2, xt2, u, hid) as a tuple / list
      or a dict with those names (0-element tensors for the ones not saved). It runs the train variant (saved written) when
      called under torch.no_grad() too. Seen in the implementation (2026-11-07): block_forward(..., saved=False); this file
      passes saved=True when the signature has it; a bare tensor result is taken as y only.
  A7  gen.generate(shape, tuning, n_max) -> str (§3.7). The constant block lines are "constant constexpr <type> NNX_<NAME> =
      <value>;". Kernel functions are "kernel void <name>(...)" and their names start with (an optional "nnx_" and) the
      template name (ln_mm, attn_fwd, ffn, ff2_res, mm_rows, row_stats, attn_stream_fwd, ...).
  A8  Tuning.validate(shape, run) (CPU only, no compile) raises or returns a falsy / (False, reason) value for invalid combos.
  A9  TfmModel(cfg, block_backend=, metal_tuning=), model.metal_prepare(B, C, K, train=False), model.block_backend_info() -> dict
      with "requested", "used", "reason", "path", "tuning" (§2.1). Env NNX_METAL_DISABLE read at construction.
  A10 hw.py has module-level numeric constants (one of them the max buffer length; its name contains "buf").
"""

import dataclasses
import importlib
import inspect
import json

import torch

SAVED_NAMES = ("mu1", "rs1", "xt1", "qkv", "lse", "o", "xmid", "mu2", "rs2", "xt2", "u", "hid")


VALIDATE_FALLBACK = []


class ApiMissing(Exception):
    pass


def metal():
    try:
        return importlib.import_module("nnx_tfm.metal")
    except Exception as e:  # noqa: BLE001
        raise ApiMissing(f"import nnx_tfm.metal failed: {e!r}")


def need(M, *names):
    miss = [n for n in names if not hasattr(M, n)]
    if miss:
        raise ApiMissing(f"nnx_tfm.metal lacks {miss}")


def gen_module():
    try:
        return importlib.import_module("nnx_tfm.metal.gen")
    except Exception as e:  # noqa: BLE001
        raise ApiMissing(f"import nnx_tfm.metal.gen failed: {e!r}")


def hw_module():
    try:
        return importlib.import_module("nnx_tfm.metal.hw")
    except Exception as e:  # noqa: BLE001
        raise ApiMissing(f"import nnx_tfm.metal.hw failed: {e!r}")


def hw_constants():
    hw = hw_module()
    return {k: v for k, v in vars(hw).items() if not k.startswith("_") and isinstance(v, (int, float)) and not isinstance(v, bool)}


def max_buffer_bytes():
    for k, v in hw_constants().items():
        if "BUF" in k.upper() and ("MAX" in k.upper() or "LEN" in k.upper()):
            return k, v
    raise ApiMissing("hw.py: no max-buffer-length constant found (a name with MAX/LEN and BUF)")


def block_shape(M, g):
    need(M, "BlockShape")
    if g.get("norm") == "rmsnorm":      # step 2b (S2B-18 N1): an RMS_GRID cell; norm, and norm_bias only when on (S2B-1 (1))
        kw = {"norm_bias": True} if g.get("norm_bias") is True else {}
        return M.BlockShape(d=g["d"], H=g["H"], dh=g["dh"], h=g["h"], ffn=g["ffn"], attn_bias=g["attn_bias"],
                            ffn_bias=g["ffn_bias"], eps=g["eps"], norm="rmsnorm", **kw)
    return M.BlockShape(d=g["d"], H=g["H"], dh=g["dh"], h=g["h"], ffn=g["ffn"], attn_bias=g["attn_bias"], ffn_bias=g["ffn_bias"],
                        eps=g["eps"])


def run_shape(M, B, C, K, n_max=None):
    need(M, "RunShape")
    kw = dict(B=B, C=C, K=K)
    if n_max is not None:
        kw["n_max"] = n_max
    return M.RunShape(**kw)


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and k not in ("path_by_kernel",) and not key.endswith("path_by_kernel"):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def nest(d):
    out = {}
    for k, v in d.items():
        cur = out
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return out


def tuning_dict(t):
    if hasattr(t, "to_dict"):
        return flat(t.to_dict())
    if dataclasses.is_dataclass(t):
        return flat(dataclasses.asdict(t))
    if isinstance(t, dict):
        return flat(t)
    raise ApiMissing("Tuning: no to_dict() / dataclass")


def tuning(M, shape, run, overrides=None):
    need(M, "Tuning")
    base = M.Tuning.default_for(shape, run)
    if not overrides:
        return base
    errs = []
    for meth in ("override", "with_overrides", "replace", "updated", "merge"):
        f = getattr(base, meth, None)
        if callable(f):
            try:
                return f(dict(overrides))
            except TypeError as e:
                errs.append(f"{meth}: {e}")
    if hasattr(M.Tuning, "from_dict"):
        d = tuning_dict(base)
        d.update(overrides)
        for form in (d, nest(d)):
            try:
                return M.Tuning.from_dict(form)
            except (TypeError, KeyError) as e:
                errs.append(f"from_dict: {e}")
    raise ApiMissing(f"Tuning: no way to apply overrides {list(overrides)[:4]}...: {errs[:3]}")


def validate(M, shape, run, t):
    """A8 -> (ok, reason)."""
    f = getattr(t, "validate", None)
    if f is None:   # §3.2 names Tuning.validate(shape, run); without it fall back to M.check (may compile: GPU lock)
        VALIDATE_FALLBACK.append("Tuning.validate missing: used M.check")
        ok, reason, _ = check(M, shape, run, t)
        return ok, reason
    try:
        r = f(shape, run)
    except Exception as e:  # noqa: BLE001
        return False, repr(e)
    if isinstance(r, tuple):
        return bool(r[0]), (r[1] if len(r) > 1 else None)
    if r is None or r is True:
        return True, None
    if isinstance(r, str):
        return False, r
    return bool(r), None


def check(M, shape, run, t):
    """A5 -> (ok, reason, path dict)."""
    need(M, "check")
    r = M.check(shape, run, t)
    ok, reason, path = (tuple(r) + (None, None, None))[:3]
    if isinstance(path, str):
        try:
            path = json.loads(path)
        except ValueError:
            path = {"*": path}
    return bool(ok), reason, (path or {})


def path_of(path, kernel):
    alias = {"attn_fwd": ("attn_fwd", "attn", "F2"), "ln_mm": ("ln_mm", "F1"), "ffn": ("ffn", "F3"), "ff2_res": ("ff2_res", "ff2", "F4")}
    for k in alias.get(kernel, (kernel,)):
        if k in path:
            return path[k]
    return None


def norm_saved(saved):
    if saved is None:
        return {}
    if isinstance(saved, dict):
        out = dict(saved)
        if "P" in out and "lse" not in out:
            out["lse"] = out["P"]
        return out
    saved = list(saved)
    if len(saved) != len(SAVED_NAMES):
        raise ApiMissing(f"block_forward: saved has {len(saved)} entries, expected {len(SAVED_NAMES)} (§5.4)")
    return dict(zip(SAVED_NAMES, saved))


def block_forward(M, x, params, shape, run, t, kv_only=False):
    """A6 -> (y, saved dict)."""
    need(M, "block_forward")
    kw = {"kv_only": kv_only}
    try:
        if "saved" in inspect.signature(M.block_forward).parameters:   # the implementation's switch (seen 2026-11-07)
            kw["saved"] = True
    except (TypeError, ValueError):
        pass
    r = M.block_forward(x, params, shape, run, t, **kw)
    if torch.is_tensor(r):
        return r, {}
    if isinstance(r, dict):
        y = r.get("y")
        return y, norm_saved({k: v for k, v in r.items() if k != "y"})
    r = tuple(r)
    if len(r) == 2:
        return r[0], norm_saved(r[1])
    return r[0], norm_saved(r[1:])


def generate(shape, t, n_max, C=None):
    """A7. C (optional): the run's context length; when gen.generate takes c_pad (implementation deviation 20: F2's context
    K / V array is sized by pad8(C), a plan-time value), pass pad8(C) so the source equals the one the op compiles."""
    G = gen_module()
    if not hasattr(G, "generate"):
        raise ApiMissing("gen.generate")
    if C is not None:
        try:
            if "c_pad" in inspect.signature(G.generate).parameters:
                return G.generate(shape, t, n_max, c_pad=(C + 7) // 8 * 8)
        except (TypeError, ValueError):
            pass
    return G.generate(shape, t, n_max)


def model(cfg, **kw):
    import nnx_tfm as nt
    return nt.TfmModel(cfg, **kw)
