"""T3 (DESIGN.md §8, review F2): PyTorch vs JS on random structures, and the PyTorch side's own checks.

For each random structure (tools/gen-random.js, seed fixed; 1.2.0: plus --nq qswiglu structures, seed 5, after them): build the PyTorch model, re-draw every parameter (LN gain 1 + N(0, 0.3^2),
biases and type vectors N(0, 0.5^2), matrices N(0, 1/in)), export, run the file in JS (tests/lib/run-js.js), compare:
  emu   float64 PyTorch with float32 rounding at every float32 storage point (model.emulate_f32)   gate 1e-6 * (1 + |y|), and
        emuOutputsNotBitIdentical (float32 outputs differing from JS) is reported, not a pass condition: the gate itself is
        exact (T10 a holds it bit for bit), but torch's float64 matmul / sum order (BLAS blocking, threads) may differ from the
        canonical order and so, rarely, flip a float32 rounding (DESIGN.md §5.6)
  f64   plain float64 PyTorch                                                                       gate 1e-4 * (1 + |y|)  (smoke)
  f32   float32 PyTorch (CPU)                                                                       gate 1e-3 * (1 + |y|)  (smoke)
  mps   float32 on MPS, a few structures                                                            gate 2e-3 * (1 + |y|)
and the JS identity text (DESIGN.md §4.4: every computation-relevant config value, eps by bit pattern) == the model's.
Semantic negative controls (exporter mapping errors, written by the same io.write_model): ln1 <-> ln2, eps as float32, eps / 10,
head.cand.weight <-> pool_weight, context type vectors shuffled. Each must be caught (outputs beyond the emu gate, or identity mismatch).
PyTorch alone: export -> load bit for bit; export twice -> identical bytes; cached path == masked full-sequence transformer (float64,
<= 1e-12); torch.compile(fullgraph=True) smoke (every FFN kind); one AdamW step lowers the loss; MPS: one training step with
rswiglu and with qswiglu (the default) vs CPU. Reviews R6 / R7: eps = 2^-126 (the smallest valid) keeps float32 LayerNorm finite on
constant rows (CPU, MPS), 2^-127 is refused; loading rsilu (and qsilu, 1.2.0) writes no bytecode into rsilu.
1.5.0: --nr RMSNorm structures (gen-random.js --norms rmsnorm, FFN kinds relu, swiglu, rswiglu: no qswiglu, so the count of
qswiglu structures stays --nq; bias on or off), after the qswiglu ones, built by model_from_config without keywords (the config's
norm block decides): the same gates. RMS negative controls (res["rmsNegativeControls"]): rms_as_ln (an RMS model's file written as
LayerNorm: zero norm biases when its bias is off) and ln_as_rms (a LayerNorm model written as rmsnorm with bias), each caught by
outputs (a control file that JS refuses or fails on counts apart as jsErrors and fails the test; rms_as_ln 3 per bias state).
The negative controls above use LayerNorm models only. MPS: also 4 RMS structures (2 per bias state).
Usage: python -B tests/t3_torch.py [--n 120] [--seed 3] [--nq 40] [--nr N]   (env SKIP_MPS=1, SKIP_COMPILE=1). Writes tests/out/t3_torch.json.
"""

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "..", "train", "python"))
import nnx_tfm as nt  # noqa: E402
from nnx_tfm import io as IO  # noqa: E402
from nnx_tfm import spec as S  # noqa: E402

torch.set_num_threads(2)
TMP = os.path.join(ROOT, "tmp", "t3")
GATE = {"emu": 1e-6, "f64": 1e-4, "f32": 1e-3, "mps": 2e-3}


def rerandomize(model, gen):
    """F2a: every parameter different and away from the default init (so a mapping error changes the outputs)."""
    with torch.no_grad():
        for name, p in model.tensor_dict().items():
            if name.endswith(("ln1.weight", "ln2.weight", "lnf.weight")):
                v = 1 + 0.3 * torch.randn(p.shape, generator=gen, dtype=torch.float64)
            elif name.endswith(".bias") or name.startswith("type_emb"):
                v = 0.5 * torch.randn(p.shape, generator=gen, dtype=torch.float64)
            else:
                v = torch.randn(p.shape, generator=gen, dtype=torch.float64) / math.sqrt(p.shape[-1])
            p.copy_(v.float().to(p.dtype))


def make_inputs(rng, model, kind):
    """-> (flat float32 input for run-js, list of (x_ctx [1, ctxDim], x_cand [1, k, candDim] or None) or MLP X [n, nIn], ks)."""
    def feat(shape, gauss):
        if gauss:
            return rng.normal(size=shape).astype(np.float32)
        u = rng.random(size=shape)
        x = np.where(u < 0.55, 0.0, np.where(u < 0.8, 1.0, np.where(u < 0.83, -0.0, rng.normal(size=shape))))
        return x.astype(np.float32)
    if kind == "mlp":
        X = np.concatenate([feat((3, model.dims[0]), False), feat((3, model.dims[0]), True)])
        return X.reshape(-1), X, None
    ks, items, flat = [], [], []
    for i, k in enumerate([1, 2, 7, 9]):
        g = i % 2 == 1
        xc = feat((1, model.ctx_dim), g)
        xk = feat((1, k, model.cand_dim), not g) if model.has_cand else None
        items.append((xc, xk))
        ks.append(k if model.has_cand else 0)
        flat.append(xc.reshape(-1))
        if xk is not None:
            flat.append(xk.reshape(-1))
    return np.concatenate(flat), items, ks


@torch.no_grad()
def ref_outputs(model, items, kind, dtype, emulate, device="cpu"):
    m = copy.deepcopy(model).to(device=device, dtype=dtype)
    m.emulate_f32 = emulate
    m.eval()
    if kind == "mlp":
        return m(torch.from_numpy(items).to(device=device, dtype=dtype)).cpu().double().numpy().reshape(-1)
    ys = []
    for xc, xk in items:
        out = m(torch.from_numpy(xc).to(device=device, dtype=dtype), torch.from_numpy(xk).to(device=device, dtype=dtype) if xk is not None else None)
        if out.ctx is not None:
            ys.append(out.ctx.cpu().double().numpy().reshape(-1))
        if out.cand is not None:
            ys.append(out.cand.cpu().double().numpy().reshape(-1))
    return np.concatenate(ys)


def err(y, r):
    if y.shape != r.shape:
        return float("inf")
    return float(np.max(np.abs(y - r) / (1 + np.abs(r)))) if y.size else 0.0


def run_js(items):
    job = os.path.join(TMP, f"job-{len(items)}-{time.time_ns()}.json")
    with open(job, "w") as f:
        json.dump({"items": items}, f)
    subprocess.run(["node", os.path.join(HERE, "lib", "run-js.js"), job], check=True)
    out = []
    for it in items:
        meta = json.load(open(it["out"] + ".json"))
        y = None if "error" in meta else np.fromfile(it["out"], dtype="<f4").astype(np.float64)
        out.append((y, meta))
    return out


@torch.no_grad()
def masked_full(model, xc, xk):
    """Reference: the whole sequence [ctx tokens; candidate tokens] through the blocks with the ctx-full mask (float64)."""
    m = model
    ctx = m._tokens("ctx", xc[..., :m.ctx_dim], m.type_ctx)
    cand = m._tokens("cand", xk[..., :m.cand_dim], m.type_cand)[..., 0, :]
    C, K = ctx.shape[-2], cand.shape[-2]
    x = torch.cat([ctx, cand], dim=-2)
    T = C + K
    allow = torch.zeros(T, T, dtype=torch.bool)
    allow[:, :C] = True
    allow[torch.arange(C, T), torch.arange(C, T)] = True
    scale = 1.0 / math.sqrt(m.dh)
    for blk in m.blocks:
        q, k, v = (m._heads(t) for t in blk.qkv(blk.ln1(x)).split(m.HD, dim=-1))
        s = (q @ k.transpose(-1, -2)) * scale
        s = s.masked_fill(~allow, float("-inf"))
        o = (torch.softmax(s, dim=-1) @ v).transpose(-3, -2).reshape(*x.shape[:-1], m.HD)
        x = x + blk.proj(o)
        x = m._ffn(blk, x)
    hf = m.lnf(x)
    mm = hf[..., :C, :].mean(dim=-2)
    y = torch.nn.functional.linear(hf[..., C:, :], m.head_cand.weight, m.head_cand.bias)
    if m.pooled:
        y = y + torch.nn.functional.linear(mm, m.head_cand_pool)[..., None, :]
    return y


def corrupt(kind, cfg, tensors, model):
    """-> (cfg, tensors) as a buggy exporter would write them, or None if the structure does not allow this control."""
    c = copy.deepcopy(cfg)
    t = dict(tensors)
    if c["kind"] == "tfm" and c["d"] == 1:
        return None  # d = 1: every LayerNorm output is its bias, the model ignores its inputs (no control can show)
    if kind == "swap_ln12":
        if "blocks.0.ln1.weight" not in t:
            return None
        for s in ("weight", "bias"):
            t[f"blocks.0.ln1.{s}"], t[f"blocks.0.ln2.{s}"] = t[f"blocks.0.ln2.{s}"], t[f"blocks.0.ln1.{s}"]
    elif kind == "eps_f32":
        if c["kind"] != "tfm" or float(np.float32(c["norm"]["eps"])) == c["norm"]["eps"]:
            return None
        c["norm"]["eps"] = float(np.float32(c["norm"]["eps"]))
    elif kind == "eps_div10":
        if c["kind"] != "tfm" or c["norm"]["eps"] < 1e-3:
            return None
        c["norm"]["eps"] = c["norm"]["eps"] / 10
    elif kind == "swap_heads":
        if "head.cand.pool_weight" not in t:
            return None
        t["head.cand.weight"], t["head.cand.pool_weight"] = t["head.cand.pool_weight"], t["head.cand.weight"]
    elif kind == "shuffle_type":
        if "type_emb.ctx" not in t or t["type_emb.ctx"].shape[0] < 2:
            return None
        a = t["type_emb.ctx"]
        t["type_emb.ctx"] = np.roll(a, 1, axis=0)
    return c, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--nq", type=int, default=40)
    ap.add_argument("--nr", type=int, default=40)   # 1.5.0: RMSNorm structures
    a = ap.parse_args()
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    t0 = time.time()
    cfgs = json.loads(subprocess.run(["node", os.path.join(ROOT, "tools", "gen-random.js"), "--configs", str(a.n), "--seed", str(a.seed)],
                                     capture_output=True, check=True).stdout)
    if a.nq:  # 1.2.0: qswiglu structures (after the 1.1.0 ones, which keep their weights and inputs)
        cfgs += json.loads(subprocess.run(["node", os.path.join(ROOT, "tools", "gen-random.js"), "--configs", str(a.nq), "--seed", "5", "--mlp-share", "0",
                                           "--ffn-kinds", "qswiglu"], capture_output=True, check=True).stdout)
    if a.nr:  # 1.5.0: RMSNorm structures (after the qswiglu ones; no qswiglu among them: qswigluStructures == nq stays)
        cfgs += json.loads(subprocess.run(["node", os.path.join(ROOT, "tools", "gen-random.js"), "--configs", str(a.nr), "--seed", "706717",
                                           "--mlp-share", "0", "--ffn-kinds", "relu,swiglu,rswiglu", "--norms", "rmsnorm"],
                                          capture_output=True, check=True).stdout)
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    models, items, refs = [], [], []
    for i, c in enumerate(cfgs):
        torch.manual_seed(1000 + i)
        m = nt.model_from_config(c, block_backend="torch")
        rerandomize(m, gen)
        kind = "mlp" if isinstance(m, nt.MlpModel) else "tfm"
        jp = os.path.join(TMP, f"m{i}.json")
        nt.export(m, jp)
        flat, inp, ks = make_inputs(rng, m, kind)
        inf = os.path.join(TMP, f"m{i}.in.f32")
        flat.astype("<f4").tofile(inf)
        items.append({"model": jp, "in": inf, "out": os.path.join(TMP, f"m{i}.out.f32"), "contexts": 6 if kind == "mlp" else 4, "k": ks})
        refs.append({"emu": ref_outputs(m, inp, kind, torch.float64, True), "f64": ref_outputs(m, inp, kind, torch.float64, False),
                     "f32": ref_outputs(m, inp, kind, torch.float32, False)})
        models.append((m, kind, inp, ks, flat))
    js = run_js(items)
    worst = {k: 0.0 for k in ("emu", "f64", "f32")}
    fails, ident_bad, per = [], 0, []
    nflip = 0
    for i, ((y, meta), r) in enumerate(zip(js, refs)):
        if y is None:
            # run-js.js passes its message whole: scrubbed, then cut (a cut inside a path would hide it from the scrub at the write)
            fails.append({"i": i, "js_error": dict(meta["error"], message=PT.scrub(meta["error"]["message"])[:300])})
            continue
        m = models[i][0]
        ident_py = S.identity_text(dict(m.config))
        if meta["identity"] != ident_py:
            ident_bad += 1
        e = {k: err(y, r[k]) for k in worst}
        nflip += int(np.sum(y.astype(np.float32).view(np.uint32) != r["emu"].astype(np.float32).view(np.uint32)))
        for k in worst:
            worst[k] = max(worst[k], e[k])
            if e[k] > GATE[k]:
                fails.append({"i": i, "which": k, "err": e[k]})
        per.append({"i": i, "kind": models[i][1], **{k: e[k] for k in e}})
    total_out = sum(len(r["emu"]) for r in refs)
    res = {"structures": len(cfgs), "tfm": sum(1 for m in models if m[1] == "tfm"), "mlp": sum(1 for m in models if m[1] == "mlp"),
           "qswigluStructures": sum(1 for m in models if m[1] == "tfm" and m[0].ffn_kind == "qswiglu"),
           "rmsStructures": sum(1 for m in models if m[1] == "tfm" and m[0].norm == "rmsnorm"),
           "rmsBias": {"off": sum(1 for m in models if m[1] == "tfm" and m[0].norm == "rmsnorm" and not m[0].norm_bias),
                       "on": sum(1 for m in models if m[1] == "tfm" and m[0].norm == "rmsnorm" and m[0].norm_bias)},
           "outputs": total_out, "maxErr": worst, "gates": GATE, "identityMismatch": ident_bad,
           "emuOutputsNotBitIdentical": nflip, "failures": fails[:20]}
    # ---- negative controls
    ctl_items, ctl_meta = [], []
    for kind in ("swap_ln12", "eps_f32", "eps_div10", "swap_heads", "shuffle_type"):
        used = 0
        for i, (m, mk, inp, ks, flat) in enumerate(models):
            if used >= 6:
                break
            if mk == "tfm" and m.norm != "layernorm":   # 1.5.0: these controls are LayerNorm's (RMS ones below)
                continue
            cfg = dict(m.config)
            tens = {n: p.detach().cpu().numpy() for n, p in m.tensor_dict().items()}
            cc = corrupt(kind, cfg, tens, m)
            if cc is None:
                continue
            jp = os.path.join(TMP, f"ctl-{kind}-{i}.json")
            IO.write_model(cc[0], cc[1], jp)
            ctl_items.append(dict(items[i], model=jp, out=os.path.join(TMP, f"ctl-{kind}-{i}.out.f32")))
            ctl_meta.append((kind, i))
            used += 1
    ctl = {}
    for (kind, i), (y, meta) in zip(ctl_meta, run_js(ctl_items)):
        m = models[i][0]
        e = err(y, refs[i]["emu"]) if y is not None else float("inf")
        id_bad = y is not None and meta["identity"] != S.identity_text(dict(m.config))
        caught_out, caught_id = e > GATE["emu"], id_bad
        d = ctl.setdefault(kind, {"cases": 0, "caught": 0, "byOutputs": 0, "byIdentity": 0, "minErr": None})
        d["cases"] += 1
        d["caught"] += int(caught_out or caught_id)
        d["byOutputs"] += int(caught_out)
        d["byIdentity"] += int(caught_id)
        d["minErr"] = e if d["minErr"] is None else min(d["minErr"], e)
    res["negativeControls"] = ctl
    # ---- 1.5.0: RMS negative controls, each must be caught by outputs (err vs the emu reference > GATE["emu"]): rms_as_ln (an RMS
    # model's file written with norm {kind layernorm, eps}; bias off: zero biases for ln1, ln2, lnf) and ln_as_rms (a LayerNorm
    # model's file written as norm {kind rmsnorm, bias true}: the same tensor table); d = 1 left out (as corrupt() does)
    r_items, r_meta = [], []
    picks = {("rms_as_ln", False): 0, ("rms_as_ln", True): 0, ("ln_as_rms", True): 0}
    for i, (m, mk, inp, ks, flat) in enumerate(models):
        if mk != "tfm" or m.d == 1:
            continue
        kind = "rms_as_ln" if m.norm == "rmsnorm" else "ln_as_rms"
        key = (kind, bool(m.norm_bias))
        if key not in picks or picks[key] >= 3:
            continue
        cfg = dict(m.config)
        tens = {n: p.detach().cpu().numpy() for n, p in m.tensor_dict().items()}
        if kind == "rms_as_ln":
            cfg["norm"] = {"kind": "layernorm", "eps": m.config["norm"]["eps"]}
            if not m.norm_bias:
                for n in [f"blocks.{l}.{w}.bias" for l in range(m.L) for w in ("ln1", "ln2")] + ["lnf.bias"]:
                    tens[n] = np.zeros(m.d, dtype=np.float32)
        else:
            cfg["norm"] = {"kind": "rmsnorm", "eps": m.config["norm"]["eps"], "bias": True}
        jp = os.path.join(TMP, f"rctl-{kind}-{i}.json")
        IO.write_model(cfg, tens, jp)
        r_items.append(dict(items[i], model=jp, out=os.path.join(TMP, f"rctl-{kind}-{i}.out.f32")))
        r_meta.append((kind, i, bool(m.norm_bias)))
        picks[key] += 1
    rctl = {}
    for (kind, i, nb), (y, meta) in zip(r_meta, run_js(r_items) if r_items else []):
        d = rctl.setdefault(kind, {"cases": 0, "byOutputs": 0, "jsErrors": 0, "byOutputsByBias": {}, "minErr": None})
        d["cases"] += 1
        if y is None:  # FIX1 (V3-2): a refused or failed control file is no catch by outputs (design 7.5)
            d["jsErrors"] += 1
            continue
        e = err(y, refs[i]["emu"])
        d["byOutputs"] += int(e > GATE["emu"])
        d["byOutputsByBias"][str(nb).lower()] = d["byOutputsByBias"].get(str(nb).lower(), 0) + int(e > GATE["emu"])
        d["minErr"] = e if d["minErr"] is None else min(d["minErr"], e)
    res["rmsNegativeControls"] = rctl
    # ---- PyTorch alone
    own = {}
    m0 = next(m for m, k, *_ in models if k == "tfm" and m.has_cand and m.pooled)
    a1, a2 = os.path.join(TMP, "twice-a.json"), os.path.join(TMP, "twice-b.json")
    nt.export(m0, a1, name="same")
    nt.export(m0, a2, name="same")
    own["exportTwiceSameBin"] = open(a1[:-5] + ".bin", "rb").read() == open(a2[:-5] + ".bin", "rb").read()
    j1 = json.load(open(a1)); j2 = json.load(open(a2))
    j1["weights"].pop("file"); j2["weights"].pop("file")
    own["exportTwiceSameJson"] = j1 == j2
    ml = nt.load(a1)
    own["exportLoadBitwise"] = all(torch.equal(p, q) for p, q in zip(m0.tensor_dict().values(), ml.tensor_dict().values()))
    worst_cache = 0.0
    torch.set_grad_enabled(False)
    for m, mk, inp, ks, flat in models:
        if mk != "tfm" or not m.has_cand:
            continue
        md = copy.deepcopy(m).double().eval()
        for xc, xk in inp:
            if xk is None:
                continue
            a_ = md(torch.from_numpy(xc).double(), torch.from_numpy(xk).double()).cand
            b_ = masked_full(md, torch.from_numpy(xc).double(), torch.from_numpy(xk).double())
            worst_cache = max(worst_cache, float(((a_ - b_).abs() / (1 + b_.abs())).max()))
    own["cacheVsMaskedFullMaxErr"] = worst_cache
    own["cacheVsMaskedFullOk"] = worst_cache <= 1e-12
    # AdamW smoke
    torch.set_grad_enabled(True)
    torch.manual_seed(0)
    mt = nt.model_from_config(dict(m0.config))
    opt = torch.optim.AdamW(nt.param_groups(mt, 0.05), lr=1e-3)
    xc = torch.randn(16, mt.ctx_dim)
    xk = torch.randn(16, 3, mt.cand_dim)
    tgt = torch.randn(16, 3, mt.n_cand)
    l0 = None
    for _ in range(5):
        loss = ((mt(xc, xk).cand - tgt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        l0 = loss.item() if l0 is None else l0
    own["adamwLossDown"] = ((mt(xc, xk).cand - tgt) ** 2).mean().item() < l0
    # a check left out (SKIP_COMPILE, SKIP_MPS, no MPS device) is a part record {"skipped": reason, "needs", "pass": null}
    mps_why = PT.REASONS["skipMps"] if os.environ.get("SKIP_MPS") else None if torch.backends.mps.is_available() else PT.REASONS["noMps"]
    if os.environ.get("SKIP_COMPILE"):
        own["compile"] = PT.part_skipped(PT.REASONS["skipCompile"], [])
    else:
        own["compile"] = {}
        for kind in S.FFN_KINDS:  # torch.compile(fullgraph=True) for every FFN kind (of the schema), forward and backward
            try:
                cc = copy.deepcopy(dict(m0.config))
                cc["ffn"] = {"kind": kind}
                torch.manual_seed(1)
                mc = nt.model_from_config(cc)
                f = torch.compile(mc, fullgraph=True)
                yc = f(xc[:4], xk[:4]).cand
                yc.square().mean().backward()
                g1 = [p.grad.clone() for p in mc.parameters()]
                mc.zero_grad()
                ye = mc(xc[:4], xk[:4]).cand
                ye.square().mean().backward()
                gerr = max(float((a - p.grad).abs().max()) for a, p in zip(g1, mc.parameters()))
                own["compile"][kind] = {"maxErr": float((yc - ye).abs().max()), "gradMaxErr": gerr}
            except Exception as e:  # noqa: BLE001
                own["compile"][kind] = {"error": PT.scrub(str(e))[:300]}
        own["compileOk"] = all("error" not in v and v["maxErr"] < 1e-4 and v["gradMaxErr"] < 1e-4 for v in own["compile"].values())
    res["pytorch"] = own
    # ---- MPS (brief)
    if mps_why:
        res["mps"] = PT.part_skipped(mps_why, [])
    else:
        mw, n = 0.0, 0
        for i, (m, mk, inp, ks, flat) in enumerate(models):
            if mk != "tfm" or n >= 5:
                continue
            y = js[i][0]
            r = ref_outputs(m, inp, mk, torch.float32, False, device="mps")
            mw = max(mw, err(y, r))
            n += 1
        res["mps"] = {"structures": n, "maxErr": mw, "ok": mw <= GATE["mps"]}
        # 1.5.0: the first 4 RMS structures, 2 per bias state (torch's MPS rms_norm)
        rw, rn = 0.0, {False: 0, True: 0}
        for i, (m, mk, inp, ks, flat) in enumerate(models):
            if mk != "tfm" or m.norm != "rmsnorm" or rn[bool(m.norm_bias)] >= 2:
                continue
            rw = max(rw, err(js[i][0], ref_outputs(m, inp, mk, torch.float32, False, device="mps")))
            rn[bool(m.norm_bias)] += 1
        res["mps"]["rmsStructures"], res["mps"]["rmsMaxErr"] = rn[False] + rn[True], rw
        res["mps"]["ok"] = res["mps"]["ok"] and rw <= GATE["mps"] and rn[False] + rn[True] == (4 if a.nr else 0)
        # one training step on MPS with rswiglu and with the default FFN (qswiglu since 1.2.0; the rsilu library's Metal kernels) vs
        # the same step on CPU
        torch.set_grad_enabled(True)
        for kind in ("rswiglu", nt.DEFAULT_FFN_KIND):
            cc = copy.deepcopy(dict(m0.config))
            cc["ffn"] = {"kind": kind}
            torch.manual_seed(2)
            mc = nt.model_from_config(cc, block_backend="torch")
            mm = copy.deepcopy(mc).to("mps")
            for mod, dev in ((mc, "cpu"), (mm, "mps")):
                y = mod(xc[:8].to(dev), xk[:8].to(dev)).cand
                ((y - tgt[:8].to(dev)) ** 2).mean().backward()
            gerr = max(float((a.grad - b.grad.cpu()).abs().max() / (1e-6 + a.grad.abs().max())) for a, b in zip(mc.parameters(), mm.parameters()))
            res["mps"][f"{kind}TrainStepGradRelErr"] = gerr
            res["mps"]["ok"] = res["mps"]["ok"] and gerr < 1e-3
    # ---- review R6: eps >= 2^-126 (the smallest normal float32; smaller is invalid on all three sides, T1) keeps the float32
    # LayerNorm of constant rows (d = 1: variance 0) finite on CPU and MPS; 1e-300 or 5e-324 became 0 in float32 there (NaN)
    epsr = {}
    cfg1 = {"format": "nnx-tfm", "version": 1, "kind": "tfm", "d": 1, "layers": 1, "attention": {"heads": 1}, "norm": {"eps": 2.0 ** -126},
            "inputs": {"ctx": 2, "cand": 1}, "projections": [{"name": "p", "in": 1}],
            "tokens": {"ctx": [{"name": "a", "parts": [{"proj": "p", "cols": [[0, 1]]}]}, {"name": "b", "parts": [{"proj": "p", "cols": [[1, 2]]}]}],
                       "cand": {"name": "c", "parts": [{"proj": "p", "cols": [[0, 1]]}]}},
            "outputs": {"cand": {"n": 2, "pooled": True}}}
    torch.manual_seed(3)
    m1 = nt.TfmModel(cfg1, block_backend="torch")
    x1, k1 = torch.randn(4, 2), torch.randn(4, 3, 1)
    with torch.no_grad():
        epsr["cpuFloat32Finite"] = bool(torch.isfinite(m1(x1, k1).cand).all())
        if mps_why:
            epsr["mpsFloat32Finite"] = PT.part_skipped(mps_why, [])
        else:
            mm1 = copy.deepcopy(m1).to("mps")
            epsr["mpsFloat32Finite"] = bool(torch.isfinite(mm1(x1.to("mps"), k1.to("mps")).cand).all().cpu())
    try:
        nt.TfmModel(dict(cfg1, norm={"eps": 2.0 ** -127}))
        epsr["below2pow126Rejected"] = False
    except S.NnxError as e:
        epsr["below2pow126Rejected"] = e.code == "E_VALUE"
    res["epsBound"] = epsr
    # ---- review R7: building an rswiglu model loads rsilu/python/rsilu.py without writing bytecode next to it (a read-only
    # dependency). A fresh interpreter (bytecode writing on) loads a copy of rsilu.py in tmp/t3/r7; control: a plain import does write
    r7dir = os.path.join(TMP, "r7")
    code = (
        "import importlib.util, json, os, shutil, sys\n"
        "sys.dont_write_bytecode = True\n"
        f"sys.path.insert(0, {os.path.join(ROOT, '..', 'train', 'python')!r})\n"
        "import nnx_tfm.model as M\n"
        f"d = {r7dir!r}\n"
        "shutil.rmtree(d, ignore_errors=True); os.makedirs(os.path.join(d, 'a')); os.makedirs(os.path.join(d, 'b'))\n"
        "shutil.copy(M._RSILU_PY, os.path.join(d, 'a', 'rsilu.py')); shutil.copy(M._RSILU_PY, os.path.join(d, 'b', 'rsilu.py'))\n"
        "M._RSILU_PY = os.path.join(d, 'a', 'rsilu.py'); M._RS = None; sys.modules.pop('rsilu', None)\n"
        "sys.dont_write_bytecode = False\n"
        "M.rsilu_module()\n"
        "flag = sys.dont_write_bytecode\n"
        "spec = importlib.util.spec_from_file_location('rsilu_ctl', os.path.join(d, 'b', 'rsilu.py'))\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "print(json.dumps({'pycacheWritten': os.path.exists(os.path.join(d, 'a', '__pycache__')), 'flagRestored': flag is False,\n"
        "                  'controlPycacheWritten': os.path.exists(os.path.join(d, 'b', '__pycache__'))}))\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    pr = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    try:
        res["rsiluNoBytecode"] = json.loads(pr.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        res["rsiluNoBytecode"] = {"error": PT.scrub(pr.stderr)[-400:]}
    shutil.rmtree(r7dir, ignore_errors=True)
    rb = res["rsiluNoBytecode"]
    # the same for rsilu/python/qsilu.py (1.2.0: qsilu_module)
    qcode = (code.replace("rsilu.py", "qsilu.py").replace("M._RSILU_PY", "M._QSILU_PY").replace("M._RS = None", "M._QS = None")
             .replace("sys.modules.pop('rsilu', None)", "sys.modules.pop('qsilu', None)").replace("M.rsilu_module()", "M.qsilu_module()")
             .replace("'rsilu_ctl'", "'qsilu_ctl'"))
    pr = subprocess.run([sys.executable, "-c", qcode], capture_output=True, text=True, env=env)
    try:
        res["qsiluNoBytecode"] = json.loads(pr.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        res["qsiluNoBytecode"] = {"error": PT.scrub(pr.stderr)[-400:]}
    shutil.rmtree(r7dir, ignore_errors=True)
    qb = res["qsiluNoBytecode"]
    res["seconds"] = round(time.time() - t0, 1)
    # the parts left out, as dotted names; pass counts only the parts that ran
    res["skippedParts"] = [k for k, v in (("pytorch.compile", own["compile"]), ("mps", res["mps"]),
                                          ("epsBound.mpsFloat32Finite", epsr["mpsFloat32Finite"])) if PT.is_part_skipped(v)]
    ran = lambda v, ok: PT.is_part_skipped(v) or ok  # noqa: E731
    ok = (not fails and ident_bad == 0 and all(v["caught"] == v["cases"] and v["cases"] > 0 for v in ctl.values()) and len(ctl) == 5
          and own["exportTwiceSameBin"] and own["exportTwiceSameJson"] and own["exportLoadBitwise"] and own["cacheVsMaskedFullOk"]
          and own["adamwLossDown"] and ran(own["compile"], own.get("compileOk")) and ran(res["mps"], res["mps"].get("ok"))
          and epsr["cpuFloat32Finite"] and ran(epsr["mpsFloat32Finite"], epsr["mpsFloat32Finite"] is True) and epsr["below2pow126Rejected"]
          and rb.get("pycacheWritten") is False and rb.get("flagRestored") is True and rb.get("controlPycacheWritten") is True
          and qb.get("pycacheWritten") is False and qb.get("flagRestored") is True and qb.get("controlPycacheWritten") is True
          and res["qswigluStructures"] == a.nq
          and res["rmsStructures"] == a.nr
          and (a.nr == 0 or (len(rctl) == 2 and all(v["byOutputs"] == v["cases"] and v["cases"] >= 3 and v["jsErrors"] == 0
                                                    for v in rctl.values())
                             and all(rctl["rms_as_ln"]["byOutputsByBias"].get(b, 0) >= 3 for b in ("false", "true")))))
    res["pass"] = bool(ok)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    PT.write_json(os.path.join(HERE, "out", "t3_torch.json"), res)  # error texts (tracebacks) can hold paths: scrubbed
    print(json.dumps({k: res[k] for k in ("structures", "outputs", "maxErr", "identityMismatch", "emuOutputsNotBitIdentical", "pass")}))
    print(json.dumps(res["negativeControls"]))
    print(json.dumps(res["pytorch"]), json.dumps(res.get("mps")))
    print(json.dumps({"epsBound": res["epsBound"], "rsiluNoBytecode": res["rsiluNoBytecode"], "qsiluNoBytecode": res["qsiluNoBytecode"]}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
