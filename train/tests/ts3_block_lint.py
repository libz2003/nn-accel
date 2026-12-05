"""Step 3 (runs/metal-tfm/step3/decisions.md S3-1 (2)-(9), S3-3 B3; design runs/metal-tfm/step3/d/design_K.md K3, K4, K8, K11):
the lint of the blocked sum of the tiled path's matrix multiplies. CPU only: nothing is compiled or run, nothing is drawn; the
pinned lint (t15_metal_lint.py) is not edited and runs unchanged beside this file.

  structure   templates mm_rows / bwd_mm instantiated with BLK off equal the template text with every BLK branch removed, line
              for line, for every flag set the generator gives (S3-1 (2): the default branch is never edited); every directive
              that names BLK or MUT_BLK_* stands in mm_rows.metal.in or bwd_mm.metal.in only; no BLK line repeats or splits a kmut
              or lnkmut anchor (t15_rule.kmut_forms, ln_kmut_rows).
  fields      Tuning.field_names() holds none of config.BLOCK_FIELDS; to_flat / to_dict / tests' tuning_dict hold them only off
              their defaults; from_flat / override accept them; validate refuses illegal values; the plan key changes with each
              field off its default and not at it.
  sensitivity every new field changes the generated source where it acts and nowhere else: mm_block (16 vs auto at P),
              mm_block_thr (below a site's K under auto), mm_block_auto (at a blocked site); mm_block 0 and every field under
              mm_block 0 leave the source of a shape below K_thr unchanged.
  constants   <prefix>_BLK is emitted exactly for the instances with a resolved block length > 0, with that value; never for b 0.
  f4          the thread-group F4 (nnx_ff2_res from mm_rows.metal.in) never carries BLK or a MUT_BLK flag, and its text is byte
              for byte the text it has with mm_block 0, on every case of this file where it is generated.
  literals    on every blocked source: the pinned lint's literal, binding and constant-prefix rules (its own functions).
  mutants     every name of gen.BLOCK_MUTATIONS changes the blocked instances' text and no other kernel's; validate refuses
              each on a plan without a blocked site (blk_start_each also without a blocked forward site with its bias on)
              and pad_nonzero on a plan with one.
Usage: python -B tests/ts3_block_lint.py --out FILE.json   (exit 0 pass, 1 fail)"""

import argparse
import json
import os
import re
import sys
import time

import t15_common as TC
import t15_api as API
import t15_metal_lint as LINT
import t15_rule as RULE

sys.path.insert(0, os.path.join(TC.HERE, "..", "..", "common", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(TC.ROOT, "python"))
from nnx_tfm.metal import config as CF, gen as G, plan as PL  # noqa: E402

TPLS = ("mm_rows", "bwd_mm")
BLK_DIRECTIVE = re.compile(r"^\s*//@(if|else|endif)\b.*\b(BLK|MUT_BLK_[A-Z_]+)\b")


def _shape(g, **kw):
    return CF.BlockShape(**{k: g[k] for k in ("d", "H", "dh", "h", "ffn", "attn_bias", "ffn_bias", "eps")}, **kw)


def _gen(shape, B, C, K, ov=None):
    run = CF.RunShape(B=B, C=C, K=K)
    tun = CF.resolve_tuning(shape, run, ov)
    ok, why, info = CF.validate(shape, run, tun)
    if not ok:
        return None, tun, why, run
    return G.generate_ex(shape, tun, run.n_max, c_pad=run.Cp, paths=info["path"]), tun, None, run


def _ktext(gen, name):
    """A kernel instance's own code (its template instantiated with its prefix, name and flags) and its prefix's constants."""
    k = gen.kernels.get(name)
    if k is None:
        return None
    code, _ = G.instantiate(G.template(k.template), k.prefix, k.name, k.flags)
    return code + json.dumps(k.consts, sort_keys=True)


def strip_blk(text):
    """The template text with every BLK branch removed: //@if BLK ... //@endif dropped, //@if !BLK X //@else Y //@endif -> X."""
    out, stack = [], []
    for line in text.splitlines():
        m = G._IF.match(line)
        if m and m.group(1) == "if" and m.group(2).strip() in ("BLK", "!BLK"):
            stack.append(["blk_on" if m.group(2).strip() == "BLK" else "blk_off", 0])
            continue
        if m and stack and stack[-1][1] == 0 and m.group(1) == "else":
            stack[-1][0] = "blk_on" if stack[-1][0] == "blk_off" else "blk_off"
            continue
        if m and stack and m.group(1) == "if":
            stack[-1][1] += 1
        if m and stack and m.group(1) == "endif":
            if stack[-1][1] == 0:
                stack.pop()
                continue
            stack[-1][1] -= 1
        if any(s[0] == "blk_on" for s in stack):
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def part_structure():
    res = {"checks": [], "ok": True}
    for tpl in TPLS:
        txt = G.template(tpl)
        base = strip_blk(txt)
        n = 0
        for (sh, B, C, K, ov) in CASES:
            gen, tun, why, run = _gen(sh, B, C, K, ov)
            if gen is None:
                continue
            for k in gen.kernels.values():
                if k.template != tpl or k.flags.get("BLK"):
                    continue
                a, _ = G.instantiate(txt, k.prefix, k.name, k.flags)
                b_, _ = G.instantiate(base, k.prefix, k.name, k.flags)
                n += 1
                if a != b_:
                    res["checks"].append({"template": tpl, "kernel": k.name, "equal_without_blk": False})
                    res["ok"] = False
        res["checks"].append({"template": tpl, "instances_compared": n})
    # BLK directives only in the two tiled templates
    for fn in sorted(os.listdir(G.TEMPLATE_DIR)):
        if not fn.endswith(".metal.in"):
            continue
        hits = [i + 1 for i, ln in enumerate(open(os.path.join(G.TEMPLATE_DIR, fn)).read().splitlines()) if BLK_DIRECTIVE.match(ln)]
        if hits and fn[:-len(".metal.in")] not in TPLS:
            res["checks"].append({"template": fn, "blk_directive_lines": hits})
            res["ok"] = False
    # no BLK line repeats or splits an anchor; the anchors match once in the templates
    anchors = []
    for form, (_, _, variants) in RULE.kmut_forms().items():
        for vn, (tpl, old, _) in variants.items():
            anchors.append(("kmut", form, vn, tpl, old))
    for rn, row in RULE.ln_kmut_rows().items():
        for arm, (tpl, old, _) in row["arms"].items():
            anchors.append(("lnkmut", rn, arm, tpl, old))
    for kind, a1, a2, tpl, old in anchors:
        cnt = G.template(tpl).count(old)
        if cnt != 1:
            res["checks"].append({"anchor": [kind, a1, a2, tpl], "count": cnt})
            res["ok"] = False
        if tpl in TPLS:
            blines = blk_branch_lines(G.template(tpl))
            for ln in old.splitlines():
                if ln.strip() and ln in blines:
                    res["checks"].append({"anchor": [kind, a1, a2, tpl], "line_repeated_in_blk_branch": ln})
                    res["ok"] = False
    res["anchors"] = len(anchors)
    return res


def blk_branch_lines(text):
    """The lines of a template that stand in a branch taken only with BLK on."""
    keep = strip_blk(text).splitlines()
    out, used = set(), {}
    for ln in text.splitlines():
        used[ln] = used.get(ln, 0) + 1
    base = {}
    for ln in keep:
        base[ln] = base.get(ln, 0) + 1
    for ln, c in used.items():
        if c > base.get(ln, 0) and not G._IF.match(ln):
            out.add(ln)
    return out


def part_fields():
    res = {"ok": True, "checks": {}}
    fn = CF.Tuning.field_names()
    t = CF.Tuning()
    chk = res["checks"]
    chk["field_names_without_block_fields"] = not any(n in fn for n in CF.BLOCK_FIELDS)
    chk["to_flat_hides_defaults"] = not any(n in t.to_flat() for n in CF.BLOCK_FIELDS)
    chk["to_dict_hides_defaults"] = not any(n in t.to_dict() for n in CF.BLOCK_FIELDS)
    chk["tuning_dict_hides_defaults"] = not any(n in API.tuning_dict(t) for n in CF.BLOCK_FIELDS)
    chk["to_flat_key_order_is_field_names"] = list(t.to_flat()) == list(fn)
    for n, v in (("mm_block", 16), ("mm_block", 0), ("mm_block_thr", 100), ("mm_block_auto", 128)):
        t2 = t.override({n: v})
        chk[f"override_{n}_{v}_shown"] = (t2.to_flat().get(n) == v and t2.to_dict().get(n) == v
                                          and API.tuning_dict(t2).get(n) == v and CF.Tuning.from_json(t2.to_json()) == t2)
        chk[f"override_{n}_{v}_sha_differs"] = t2.sha256() != t.sha256()
        chk[f"override_{n}_{v}_back_to_default_equal"] = t2.override({n: CF.BLOCK_DEFAULTS[n]}) == t \
            and t2.override({n: CF.BLOCK_DEFAULTS[n]}).sha256() == t.sha256()
    for n, v in (("mm_block", 12), ("mm_block", -8), ("mm_block", "x"), ("mm_block", True), ("mm_block_thr", -1),
                 ("mm_block_thr", 3.5), ("mm_block_auto", 0), ("mm_block_auto", 20)):
        chk[f"refused_{n}_{v!r}"] = t.override({n: v}).check_values() is not None
    g = TC.GRID_BY_NAME["P"]
    sh = _shape(g)
    run = CF.RunShape(B=3, C=22, K=1)
    t0 = CF.resolve_tuning(sh, run, None)
    k0 = PL.make_key(sh, t0, run.n_max, run.Cp)
    for n, v in (("mm_block", 0), ("mm_block_thr", 100), ("mm_block_auto", 128)):
        t2 = t0.override({n: v})
        chk[f"plan_key_changes_{n}"] = PL.make_key(sh, t2, run.n_max, run.Cp) != k0
        chk[f"plan_key_back_{n}"] = PL.make_key(sh, t2.override({n: CF.BLOCK_DEFAULTS[n]}), run.n_max, run.Cp) == k0
    res["ok"] = all(chk.values())
    return res


def part_sensitivity():
    res = {"ok": True, "checks": {}}
    chk = res["checks"]
    P = _shape(TC.GRID_BY_NAME["P"])
    s0 = _gen(P, 3, 22, 1)[0].source
    chk["P_mm_block_0_equal"] = _gen(P, 3, 22, 1, {"mm_block": 0})[0].source == s0
    chk["P_mm_block_16_changes"] = _gen(P, 3, 22, 1, {"mm_block": 16})[0].source != s0
    chk["P_thr_above_every_K_equal"] = _gen(P, 3, 22, 1, {"mm_block_thr": 4096})[0].source == s0
    chk["P_thr_below_a_K_changes"] = _gen(P, 3, 22, 1, {"mm_block_thr": 100})[0].source != s0
    chk["P_auto_len_without_blocked_site_equal"] = _gen(P, 3, 22, 1, {"mm_block_auto": 128})[0].source == s0
    s1 = _gen(P, 3, 22, 1, {"mm_block_thr": 100})[0].source
    chk["P_auto_len_at_blocked_site_changes"] = _gen(P, 3, 22, 1, {"mm_block_thr": 100, "mm_block_auto": 128})[0].source != s1
    chk["P_b0_ignores_thr_and_len"] = _gen(P, 3, 22, 1, {"mm_block": 0, "mm_block_thr": 8, "mm_block_auto": 8})[0].source == s0
    res["ok"] = all(chk.values())
    return res


def part_constants_f4_literals():
    res = {"ok": True, "rows": []}
    ex, _ = LINT.gate_excerpts()
    for (sh, B, C, K, ov) in CASES:
        gen, tun, why, run = _gen(sh, B, C, K, ov)
        row = {"shape": sh.to_dict(), "overrides": ov, "B": B, "C": C, "K": K}
        if gen is None:
            row["refused"] = why
            res["rows"].append(row)
            continue
        Ks = CF.block_site_lengths(sh)
        consts = LINT.constants(gen.source)
        bad = []
        for k in gen.kernels.values():
            if k.template not in TPLS:
                continue
            want = CF.site_block(tun, k.consts["K"]) if k.name != "nnx_ff2_res" else 0
            have = consts.get(f"{k.prefix}_BLK", 0)
            if have != want or bool(k.flags.get("BLK")) != bool(want):
                bad.append({"kernel": k.name, "want": want, "const": have, "flag": bool(k.flags.get("BLK"))})
            if k.name == "nnx_ff2_res":
                g0 = G.generate_ex(sh, tun.override({"mm_block": 0}), run.n_max, c_pad=run.Cp,
                                   paths=CF.validate(sh, run, tun.override({"mm_block": 0}))[2]["path"])
                if any(f == "BLK" or f.startswith("MUT_BLK") for f in k.flags) or \
                        _ktext(gen, k.name) != _ktext(g0, k.name):
                    bad.append({"kernel": k.name, "f4_carries_flag_or_differs": True})
                row["f4_seen"] = True
        lit, _ = LINT.literal_violations(gen.source, ex)
        bnd = [kk for kk in LINT.kernels(gen.source) if len(kk["buffers"]) > 31 or len(set(kk["buffers"])) != len(kk["buffers"])]
        pre = [c for c in consts if not c.startswith("NNX_")]
        row.update(blocked=[s for s, _, _ in CF.blocked_sites(sh, tun, CF.validate(sh, run, tun)[2]["path"])], bad=bad,
                   literal_violations=lit[:5], binding_violations=bnd, const_prefix_violations=pre, sites_K=Ks)
        if bad or lit or bnd or pre:
            res["ok"] = False
        res["rows"].append(row)
    res["f4_cases"] = sum(1 for r in res["rows"] if r.get("f4_seen"))
    res["blocked_cases"] = sum(1 for r in res["rows"] if r.get("blocked"))
    res["ok"] = res["ok"] and res["f4_cases"] > 0 and res["blocked_cases"] > 0
    return res


def part_mutants():
    res = {"ok": True, "rows": []}
    P = _shape(TC.GRID_BY_NAME["P"])
    for m in G.BLOCK_MUTATIONS:
        g0, t0, _, run = _gen(P, 3, 22, 1, {"mm_block": 16})
        g1, t1, why, _ = _gen(P, 3, 22, 1, {"mm_block": 16, "debug.mutation": m})
        row = {"mutation": m, "flag": G.BLOCK_MUTATIONS[m]}
        if g1 is None:
            row["refused_on_blocked_plan"] = why
            res["ok"] = False
        else:
            changed = sorted(n for n in g0.kernels if _ktext(g0, n) != _ktext(g1, n))
            blocked = sorted(n for n, k in g0.kernels.items() if k.flags.get("BLK"))
            act = sorted(n for n in blocked if n in changed)
            row.update(changed=changed, blocked=blocked)
            if m == "blk_start_each":
                ok = set(changed) <= set(blocked) and changed and all(g0.kernels[n].template == "mm_rows" for n in changed)
            else:
                ok = set(changed) == set(blocked)
            row["ok"] = bool(ok) and bool(act)
            res["ok"] &= row["ok"]
        _, _, why0, _ = _gen(P, 3, 22, 1, {"debug.mutation": m})
        row["refused_without_blocked_site"] = why0
        res["ok"] &= why0 is not None
        res["rows"].append(row)
    # blk_start_each: refused when no blocked forward site has its bias on (P without biases, only forward sites blocked by thr)
    nb = CF.BlockShape(d=64, H=8, dh=8, h=85, ffn="qswiglu", attn_bias=False, ffn_bias=False)
    _, _, why_nb, _ = _gen(nb, 3, 22, 1, {"mm_block": 16, "debug.mutation": "blk_start_each"})
    res["start_each_without_bias_refused"] = why_nb
    _, _, why_pad, _ = _gen(P, 3, 22, 1, {"mm_block": 16, "debug.mutation": "pad_nonzero"})
    res["pad_nonzero_on_blocked_plan_refused"] = why_pad
    _, _, why_pad0, _ = _gen(P, 3, 22, 1, {"debug.mutation": "pad_nonzero"})
    res["pad_nonzero_without_blocked_site_accepted"] = why_pad0 is None
    res["names_equal_config"] = sorted(G.BLOCK_MUTATIONS) == sorted(CF.BLOCK_MUTATION_NAMES)
    res["mutations_dict_disjoint"] = not set(G.BLOCK_MUTATIONS) & set(G.MUTATIONS)
    res["ok"] = bool(res["ok"] and why_nb is not None and why_pad is not None and why_pad0 is None
                     and res["names_equal_config"] and res["mutations_dict_disjoint"])
    return res


def _cases():
    G_ = TC.GRID_BY_NAME
    P, odd1, gate = _shape(G_["P"]), _shape(G_["odd1"]), _shape(G_["gate"])
    lhid = CF.BlockShape(d=64, H=4, dh=16, h=3100, ffn="qswiglu")
    lhead = CF.BlockShape(d=64, H=97, dh=32, h=64, ffn="relu")
    ld = CF.BlockShape(d=4096, H=1, dh=64, h=64, ffn="relu")
    f4 = {"ffn.fuse_ff2": False, "ffn.reg_form": False, "ff2.reg_form": False}
    out = []
    for sh, B, C, K in ((P, 3, 22, 1), (odd1, 7, 9, 3), (gate, 5, 13, 8)):
        for ov in (None, {"path": "tiled"}, {"mm_block": 0}, {"mm_block": 8}, {"mm_block": 16}, {"mm_block": 64},
                   {"mm_block_thr": 100}, {"mm_block_thr": 100, **f4}, f4, {"mm_block": 16, **f4}):
            out.append((sh, B, C, K, ov))
    for sh in (P.__class__(**{**P.to_dict(), "norm": "rmsnorm"}), odd1.__class__(**{**odd1.to_dict(), "norm": "rmsnorm", "norm_bias": True})):
        for ov in (None, {"mm_block": 16}, {"mm_block_thr": 100, **f4}):
            out.append((sh, 3, 9, 2, ov))
    for sh, B, C, K in ((lhid, 3, 5, 2), (lhead, 3, 5, 2), (ld, 2, 3, 1)):
        for ov in (None, {"path": "tiled"}, {"mm_block": 0}, f4):
            out.append((sh, B, C, K, ov))
    return out


CASES = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    CASES.extend(_cases())
    res = {"cases": len(CASES)}
    for nm, fn in (("structure", part_structure), ("fields", part_fields), ("sensitivity", part_sensitivity),
                   ("constants_f4_literals", part_constants_f4_literals), ("mutants", part_mutants)):
        try:
            res[nm] = fn()
        except Exception as e:  # noqa: BLE001
            res[nm] = {"ok": False, "error": PT.scrub(repr(e))[:800]}   # scrubbed before the cut
    res["pass"] = all(res[k].get("ok", False) for k in ("structure", "fields", "sensitivity", "constants_f4_literals", "mutants"))
    res["seconds"] = round(time.time() - t0, 1)
    PT.write_json(a.out, res, default=str)   # scrubbed
    print(json.dumps({k: (v.get("ok") if isinstance(v, dict) else v) for k, v in res.items()}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
