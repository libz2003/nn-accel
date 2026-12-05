"""UNUSED since step 1 part 2 (every forward kernel is on Metal; nothing imports this module; to be deleted).
INTERIM torch bridge (step 1, part 1 only): the parts of the block after F1 (attention F2, proj + LN2 + FFN F3, ff2 F4) in
plain PyTorch ops, run inside the opaque custom ops so that block_fwd_infer / block_fwd_train have their final signature and
outputs (DESIGN-metal.md §2.4, §5.4) while only F1 is a Metal kernel. Part 2 of step 1 replaces each piece by its kernel; then
this module goes away. It follows the math of §4.3 / §4.6 (ctx-full attention with candidates, kv_only compaction).
"""

import torch
import torch.nn.functional as F

ZERO, ONE, TWO = 0, 1, 2


def _gate(kind, u, h):
    from .. import model as MD
    be = "metal" if u.device.type == "mps" else "eager"
    if kind == "relu":
        return torch.relu(u)
    if kind == "swiglu":
        return F.silu(u[:, :h]) * u[:, h:]
    if kind == "qswiglu":
        return MD.qsilu_module().qswiglu(u, backend=be)
    if kind == "rswiglu":
        return MD.rsilu_module().rswiglu(u, backend=be)
    raise ValueError(kind)


def attention(shape, qkv, B, C, K, kv_only):
    """ctx-full attention (§4.3) on qkv [N, 3E] -> (o [rows, E], lse [rows, H]); rows = N, or B*K when kv_only."""
    E, H, dh = shape.E, shape.H, shape.dh
    BC = B * C
    q, k, v = qkv.split(E, dim=ONE)
    kc = k[:BC].reshape(B, C, H, dh).transpose(ONE, TWO)
    vc = v[:BC].reshape(B, C, H, dh).transpose(ONE, TWO)
    sc = shape.scale
    os_, ls = [], []
    if not kv_only:
        qc = q[:BC].reshape(B, C, H, dh).transpose(ONE, TWO)
        s = (qc @ kc.transpose(-ONE, -TWO)) * sc
        ls.append(torch.logsumexp(s, dim=-ONE).transpose(ONE, TWO).reshape(BC, H))
        os_.append((torch.softmax(s, dim=-ONE) @ vc).transpose(ONE, TWO).reshape(BC, E))
    if K:
        qd = q[BC:].reshape(B, K, H, dh).transpose(ONE, TWO)
        kd = k[BC:].reshape(B, K, H, dh).transpose(ONE, TWO)
        vd = v[BC:].reshape(B, K, H, dh).transpose(ONE, TWO)
        s = torch.cat([(qd @ kc.transpose(-ONE, -TWO)) * sc, (qd * kd).sum(dim=-ONE, keepdim=True) * sc], dim=-ONE)
        ls.append(torch.logsumexp(s, dim=-ONE).transpose(ONE, TWO).reshape(B * K, H))
        p = torch.softmax(s, dim=-ONE)
        o = p[..., :C] @ vc + p[..., C:] * vd
        os_.append(o.transpose(ONE, TWO).reshape(B * K, E))
    return torch.cat(os_, dim=ZERO), torch.cat(ls, dim=ZERO)


def rest(shape, tun, x, qkv, w_proj, b_proj, ln2_w, ln2_b, w1, b1, w2, b2, B, C, K, kv_only):
    """-> dict(lse, o, xmid, mu2, rs2, xt2, u, hid, y) of the rows the layer outputs (N, or the B*K candidate rows)."""
    o, lse = attention(shape, qkv, B, C, K, kv_only)
    xr = x[B * C:] if kv_only else x
    xmid = xr + F.linear(o, w_proj, b_proj)
    mu2 = xmid.mean(dim=-ONE)
    dlt = xmid - mu2[:, None]
    rs2 = torch.rsqrt((dlt * dlt).mean(dim=-ONE) + shape.eps)
    xt2 = dlt * rs2[:, None] * ln2_w + ln2_b
    u = F.linear(xt2, w1, b1)
    hid = _gate(shape.ffn, u, shape.h)
    y = xmid + F.linear(hid, w2, b2)
    return {"lse": lse, "o": o, "xmid": xmid, "mu2": mu2, "rs2": rs2, "xt2": xt2, "u": u, "hid": hid, "y": y}
