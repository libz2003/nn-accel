"""T18, Python part (1.5.0, step 4 part 4a: RMSNorm in the file format; DESIGN.md §2.2, §2.5 step 15, §5.2 (3b)). CPU only.
  a7     For RMSNorm with bias off and on (common/tests/t1_cases.py's pooled base with norm {kind rmsnorm[, bias true]}): model_from_config
         without keywords builds the RMS model (every ln1 / ln2 / lnf an RMSNorm, the bias as the config says); rerandomized;
         export -> load gives RMSNorm modules, the state (extra state included) and the float32 CPU outputs of 3 input sets
         bit-equal; the written norm block is canonical (no "bias" when off). Keywords that contradict the config raise (ValueError;
         load: NnxError E_ARG at "norm" / "norm_bias", also for a LayerNorm file loaded with norm="rmsnorm"); agreeing keywords
         build. 1.4.0's keyword route (a norm block that states nothing, or nothing but kind layernorm, with norm="rmsnorm") builds
         the same modules and parameters (same draws) and keeps 1.4.0's model.config form {kind, eps, bias} (S4-8 (1)); its
         export is the canonical file (information: that config's identity text equals the file's only after io.validate_arch). A LayerNorm model: export -> load bit-equal, model.config's norm {kind layernorm, eps}.
  fit    A Trainer (CPU, 2 steps, export "last") of an RMS model (bias off and on) writes an export that loads as RMS.
  canon  spec.validate of norm blocks (DESIGN.md §2.5 step 15 and the order of the error checks): the canonical blocks and the
         errors (code, path); identity texts: a value equal to the kind's default leaves no trace, the kind separates the ids.
Usage: python -B tests/t18_rms_py.py  -> ../common/tests/out/t18_rms_py.json
"""

import copy
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "..", "common", "tests"))
sys.path.insert(0, os.path.join(HERE, "lib"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402

import torch  # noqa: E402

import nnx_tfm as nt  # noqa: E402
from nnx_tfm import io as IO  # noqa: E402
from nnx_tfm import spec as S  # noqa: E402
from nnx_tfm import fit as FT  # noqa: E402
from nnx_tfm.model import RMSNorm  # noqa: E402
import t1_cases as T1  # noqa: E402
import t9_common as C9  # noqa: E402

torch.set_num_threads(2)
TMP = os.path.join(ROOT, "tmp", "t18py")


def rerandomize(model, gen):
    """common/tests/t3_torch.py's scheme: norm gains 1 + N(0, 0.3^2), biases and type vectors N(0, 0.5^2), matrices N(0, 1/in)."""
    with torch.no_grad():
        for name, p in model.tensor_dict().items():
            if name.endswith(("ln1.weight", "ln2.weight", "lnf.weight")):
                v = 1 + 0.3 * torch.randn(p.shape, generator=gen, dtype=torch.float64)
            elif name.endswith(".bias") or name.startswith("type_emb"):
                v = 0.5 * torch.randn(p.shape, generator=gen, dtype=torch.float64)
            else:
                v = torch.randn(p.shape, generator=gen, dtype=torch.float64) / math.sqrt(p.shape[-1])
            p.copy_(v.float().to(p.dtype))


def norms_of(m):
    return [b.ln1 for b in m.blocks] + [b.ln2 for b in m.blocks] + [m.lnf]


def rms_ok(m, nb):
    return all(type(x) is RMSNorm and (x.bias is not None) == nb for x in norms_of(m))


def state_equal(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return list(sa) == list(sb) and all(torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa)


def outputs_equal(a, b, gen):
    a.eval()
    b.eval()
    ok = True
    with torch.no_grad():
        for B in (1, 3, 5):
            xc = torch.randn(B, a.ctx_dim, generator=gen)
            xk = torch.randn(B, 4, a.cand_dim, generator=gen) if a.has_cand else None
            ya, yb = a(xc, xk), b(xc, xk)
            for f in ("cand", "ctx"):
                u, v = getattr(ya, f), getattr(yb, f)
                ok &= (u is None) == (v is None) and (u is None or (u.dtype == torch.float32 and torch.equal(u, v)))
    return bool(ok)


def raises(fn, exc, code=None, path=None):
    try:
        fn()
    except exc as e:
        return code is None or (getattr(e, "code", None) == code and (path is None or getattr(e, "path", None) == path))
    except Exception:  # noqa: BLE001
        return False
    return False


def builds(fn):
    try:
        fn()
        return True
    except Exception:  # noqa: BLE001
        return False


def part_a7():
    res = {"rms": {}}
    base = T1.base_configs()["pooled"]
    gen = torch.Generator().manual_seed(976625)
    gin = torch.Generator().manual_seed(454576)
    eps = S.validate_object(dict(copy.deepcopy(base), weights=IO.arch_placeholder_weights()))[0]["norm"]["eps"]
    ln_file = None
    # the LayerNorm model (and its file, for the load-keyword row below)
    mln = nt.model_from_config(copy.deepcopy(base))
    rerandomize(mln, gen)
    ln_file = os.path.join(TMP, "ln.json")
    nt.export(mln, ln_file)
    lnl = nt.load(ln_file)
    with open(ln_file, encoding="utf-8") as fh:
        ln_norm_written = json.load(fh)["norm"]
    res["layernorm"] = {
        "configNorm": mln.config["norm"], "loadedConfigNorm": lnl.config["norm"], "writtenNorm": ln_norm_written,
        "ok": (mln.config["norm"] == {"kind": "layernorm", "eps": eps} and lnl.config["norm"] == mln.config["norm"]
               and ln_norm_written == {"kind": "layernorm", "eps": eps} and type(lnl.lnf) is torch.nn.LayerNorm
               and state_equal(mln, lnl) and outputs_equal(mln, lnl, gin))}
    for nb in (False, True):
        cfg = copy.deepcopy(base)
        cfg["norm"] = {"kind": "rmsnorm", **({"bias": True} if nb else {})}
        want_norm = dict({"kind": "rmsnorm", "eps": eps}, **({"bias": True} if nb else {}))
        r = {}
        m = nt.model_from_config(copy.deepcopy(cfg))
        r["builtRms"] = rms_ok(m, nb) and m.norm == "rmsnorm" and m.norm_bias is nb and m.config["norm"] == want_norm
        rerandomize(m, gen)
        jp = os.path.join(TMP, f"rms_{int(nb)}.json")
        nt.export(m, jp)
        with open(jp, encoding="utf-8") as fh:
            written = json.load(fh)["norm"]
        r["writtenNorm"] = written
        r["writtenCanonical"] = written == want_norm and ("bias" in written) == nb
        ml = nt.load(jp)
        r["loadedRms"] = rms_ok(ml, nb) and ml.config["norm"] == want_norm
        r["stateEqual"] = state_equal(m, ml)
        r["outputsEqual"] = outputs_equal(m, ml, gin)
        # keywords that contradict the config raise; agreeing ones build (S4-2, S4-8 (1))
        r["kwContradict"] = {
            "norm_layernorm": raises(lambda: nt.TfmModel(copy.deepcopy(cfg), norm="layernorm"), ValueError),
            "norm_bias_other": raises(lambda: nt.TfmModel(copy.deepcopy(cfg), norm_bias=not nb), ValueError),
            "mfc_norm_layernorm": raises(lambda: nt.model_from_config(copy.deepcopy(cfg), norm="layernorm"), ValueError),
        }
        r["kwAgree"] = builds(lambda: nt.TfmModel(copy.deepcopy(cfg), norm="rmsnorm", norm_bias=nb)) and builds(
            lambda: nt.TfmModel(copy.deepcopy(cfg), norm_bias=nb))
        r["loadKw"] = {
            "norm_layernorm": raises(lambda: nt.load(jp, norm="layernorm"), S.NnxError, "E_ARG", "norm"),
            "norm_bias_other": raises(lambda: nt.load(jp, norm_bias=not nb), S.NnxError, "E_ARG", "norm_bias"),
            "agree": builds(lambda: nt.load(jp, norm="rmsnorm", norm_bias=nb)),
        }
        # 1.4.0's keyword route (S4-8 (1)): the same modules and draws; model.config keeps 1.4.0's form; the export is canonical
        legacy = {}
        for label, lcfg in (("absent", {k: v for k, v in copy.deepcopy(base).items() if k != "norm"}),
                            ("layernorm", dict(copy.deepcopy(base), norm={"kind": "layernorm"})),
                            ("layernorm_eps", dict(copy.deepcopy(base), norm={"kind": "layernorm", "eps": eps}))):
            torch.manual_seed(381262)
            ma = nt.TfmModel(copy.deepcopy(lcfg), norm="rmsnorm", norm_bias=nb)
            torch.manual_seed(381262)
            mb = nt.TfmModel(copy.deepcopy(cfg))
            lj = os.path.join(TMP, f"legacy_{label}_{int(nb)}.json")
            nt.export(ma, lj)
            with open(lj, encoding="utf-8") as fh:
                lfile = json.load(fh)
            lw = lfile["norm"]
            mr = nt.TfmModel(copy.deepcopy(ma.config))           # a rebuild from the 1.4.0-form config, no keyword
            # information (V3-3): this route's model.config is 1.4.0's form, not canonical; its identity text is that of the
            # exported file only through io.validate_arch (DESIGN.md §4.4 defines the identity on the canonical config)
            fid = S.identity_text(S.validate(lfile))
            legacy[label] = {"configNorm": ma.config["norm"],
                             "identityAsIsEqualsFile": S.identity_text(dict(ma.config)) == fid,
                             "identityViaValidateEqualsFile": S.identity_text(IO.validate_arch(copy.deepcopy(ma.config))[0]) == fid,
                             "ok": bool(
                rms_ok(ma, nb) and ma.config["norm"] == {"kind": "rmsnorm", "eps": eps, "bias": nb} and state_equal(ma, mb)
                and lw == want_norm and rms_ok(mr, nb) and mr.config["norm"] == want_norm)}
        r["legacy"] = legacy
        r["ok"] = bool(r["builtRms"] and r["writtenCanonical"] and r["loadedRms"] and r["stateEqual"] and r["outputsEqual"]
                       and all(r["kwContradict"].values()) and r["kwAgree"] and all(r["loadKw"].values())
                       and all(v["ok"] for v in legacy.values()))
        res["rms"][f"bias_{nb}"] = r
    # the rows of design_4a.md 5.2's table that raise (keyword vs config), and a LayerNorm file loaded with norm="rmsnorm"
    nob = {k: v for k, v in copy.deepcopy(base).items() if k != "norm"}
    res["table"] = {
        "absent_norm_bias_false": raises(lambda: nt.TfmModel(copy.deepcopy(nob), norm_bias=False), ValueError),
        "ln_bias_true_norm_rmsnorm": raises(lambda: nt.TfmModel(dict(copy.deepcopy(nob), norm={"kind": "layernorm", "bias": True}),
                                                                norm="rmsnorm"), ValueError),
        "bias_true_no_kind_norm_rmsnorm": raises(lambda: nt.TfmModel(dict(copy.deepcopy(nob), norm={"bias": True}), norm="rmsnorm"),
                                                 ValueError),
        "rms_norm_bias_true": raises(lambda: nt.TfmModel(dict(copy.deepcopy(nob), norm={"kind": "rmsnorm"}), norm_bias=True), ValueError),
        "rmsb_norm_bias_false": raises(lambda: nt.TfmModel(dict(copy.deepcopy(nob), norm={"kind": "rmsnorm", "bias": True}),
                                                           norm_bias=False), ValueError),
        "rms_norm_layernorm": raises(lambda: nt.TfmModel(dict(copy.deepcopy(nob), norm={"kind": "rmsnorm"}), norm="layernorm"), ValueError),
        "groupnorm": raises(lambda: nt.TfmModel(dict(copy.deepcopy(nob), norm={"kind": "groupnorm"})), S.NnxError, "E_VALUE", "norm.kind"),
        "norm_unknown": raises(lambda: nt.TfmModel(copy.deepcopy(nob), norm="groupnorm"), ValueError),
        "norm_bias_not_bool": raises(lambda: nt.TfmModel(copy.deepcopy(nob), norm_bias=1), ValueError),
        "ln_file_load_norm_rmsnorm": raises(lambda: nt.load(ln_file, norm="rmsnorm"), S.NnxError, "E_ARG", "norm"),
        "ln_file_load_norm_bias_false": raises(lambda: nt.load(ln_file, norm_bias=False), S.NnxError, "E_ARG", "norm_bias"),
    }
    res["pass"] = bool(res["layernorm"]["ok"] and all(v["ok"] for v in res["rms"].values()) and all(res["table"].values()))
    return res


def part_fit():
    res = {}
    for nb in (False, True):
        cfg = C9.toy_cfg(d=8)
        cfg["norm"] = {"kind": "rmsnorm", **({"bias": True} if nb else {})}
        torch.manual_seed(431579)
        m = nt.TfmModel(cfg)
        data = C9.toy_data(128)
        rd = os.path.join(TMP, f"fit_{int(nb)}")
        tr = FT.Trainer(m, C9.loss_cand, data, run_dir=rd, device="cpu", echo=False,
                        config=FT.FitConfig(batch_size=64, epochs=1, export="last", log_every=1))
        tr.fit()
        info = tr.export_info or {}
        r = {"steps": tr.t, "export": {k: info.get(k) for k in ("weights", "modelId")}}
        try:
            ml = nt.load(info["json"])
            r["loadedRms"] = rms_ok(ml, nb)
            r["stateEqual"] = state_equal(tr.model.to("cpu"), ml)
        except Exception as e:  # noqa: BLE001
            r["error"] = f"{type(e).__name__}: {PT.scrub(str(e))[:200]}"  # scrubbed before the cut
        r["ok"] = bool(r["steps"] == 2 and info.get("weights") == "last" and r.get("loadedRms") and r.get("stateEqual"))
        res[f"bias_{nb}"] = r
    res["pass"] = all(v["ok"] for v in res.values())
    return res


def part_canon():
    base = T1.base_configs()["kv"]
    e5, e3 = 1e-05, 0.001

    def canon(norm):
        cfg = copy.deepcopy(base)
        if norm is not None:
            cfg["norm"] = norm
        try:
            c = S.validate_object(dict(cfg, weights=IO.arch_placeholder_weights()))[0]
            return {"norm": c["norm"], "identity": S.identity_text(c)}
        except S.NnxError as e:
            return {"error": [e.code, e.path]}
    L = {"kind": "layernorm", "eps": e5}
    R = {"kind": "rmsnorm", "eps": e5}
    RB = {"kind": "rmsnorm", "eps": e5, "bias": True}
    rows = [  # (norm block written, expected canonical block or [code, path])
        (None, L), ({}, L), ({"eps": e3}, {"kind": "layernorm", "eps": e3}), ({"kind": "layernorm"}, L),
        ({"kind": "layernorm", "bias": True}, L), ({"bias": True}, L),
        ({"kind": "layernorm", "bias": False}, ["E_UNSUPPORTED", "norm.bias"]), ({"bias": False}, ["E_UNSUPPORTED", "norm.bias"]),
        ({"kind": "rmsnorm"}, R), ({"kind": "rmsnorm", "bias": False}, R), ({"kind": "rmsnorm", "bias": True}, RB),
        ({"kind": "rmsnorm", "eps": e3, "bias": True}, {"kind": "rmsnorm", "eps": e3, "bias": True}),
        ({"kind": "rmsnorm", "eps": 2.0 ** -126}, {"kind": "rmsnorm", "eps": 2.0 ** -126}),
        ({"kind": "groupnorm"}, ["E_VALUE", "norm.kind"]), ({"kind": "RMSNorm"}, ["E_VALUE", "norm.kind"]),
        ({"kind": 1}, ["E_SCHEMA", "norm.kind"]), ({"kind": "rmsnorm", "bias": "true"}, ["E_SCHEMA", "norm.bias"]),
        ({"kind": "rmsnorm", "bias": None}, ["E_SCHEMA", "norm.bias"]), ({"kind": "rmsnorm", "bias": 1}, ["E_SCHEMA", "norm.bias"]),
        ({"kind": "rmsnorm", "gain": 1}, ["E_SCHEMA", "norm.gain"]), ({"kind": "rmsnorm", "eps": 0, "bias": "x"}, ["E_VALUE", "norm.eps"]),
        ({"kind": "rmsnorm", "eps": 2.0 ** -127}, ["E_VALUE", "norm.eps"]), (5, ["E_SCHEMA", "norm"]),
    ]
    out, bad = [], 0
    for written, want in rows:
        got = canon(written)
        ok = got.get("error") == want if isinstance(want, list) else got.get("norm") == want
        bad += not ok
        out.append({"written": written, "want": want, "got": got.get("error", got.get("norm")), "ok": ok})
    idl, idlb = canon(None)["identity"], canon({"kind": "layernorm", "bias": True})["identity"]
    idr, idrf, idrb = canon({"kind": "rmsnorm"})["identity"], canon({"kind": "rmsnorm", "bias": False})["identity"], canon(
        {"kind": "rmsnorm", "bias": True})["identity"]
    ident = {
        "layernormBiasTrueSameIdentity": idl == idlb,
        "rmsBiasFalseSameIdentity": idr == idrf,
        "kindSeparates": idl != idr and idr != idrb,
        "layernormNoBias": '"norm":{"kind":"layernorm","eps":"f64:' in idl and '"bias"' not in idl.split('"norm":')[1].split("}")[0],
        "rmsBiasOnText": '"norm":{"kind":"rmsnorm","eps":"f64:' in idrb and idrb.split('"norm":')[1].split("}")[0].endswith(',"bias":true'),
        "rmsBiasOffText": '"bias"' not in idr.split('"norm":')[1].split("}")[0],
    }
    return {"rows": out, "bad": bad, "identity": ident, "pass": bad == 0 and len(rows) >= 16 and all(ident.values())}


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    res = {"version": nt.__version__}
    for name, fn in (("a7", part_a7), ("fit", part_fit), ("canon", part_canon)):
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            res[name] = {"pass": False, "error": PT.scrub(traceback.format_exc())[-1500:]}  # scrubbed before the cut
        print(name, json.dumps({"pass": res[name].get("pass")}), flush=True)
    res["pass"] = all(res[k].get("pass") is True for k in ("a7", "fit", "canon"))
    PT.write_json(os.path.join(HERE, "..", "..", "common", "tests", "out", "t18_rms_py.json"), res, default=str)   # scrubbed
    if res["pass"]:
        shutil.rmtree(TMP, ignore_errors=True)
    print(json.dumps({"pass": res["pass"]}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
