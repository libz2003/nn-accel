"""Step 3 (runs/metal-tfm/step3/decisions.md S3-1, S3-3 B4 / B6 / B7, S3-30 to S3-36; design runs/metal-tfm/step3/d/design_T.md
T1.3, T2.1, T2.2, T2.4, T2.5, T2.7, T2.8, T3, T4): the T15 forward driver of the lane (3a-P, 3a-T) and of 3a-I's MPS smoke.
Class N (edit list step3/main/edit_sites_3a_merged.json, site tests/ts3_fwd.py: its field "function" is this file's registered
content). Written by part 3a-I, label r2b. Needs MPS for every part but --dry (every python process through
runs/metal-tfm/gpulock.py). Nothing of the pinned suites is edited and no pinned file gains an option or a parts entry (S2B-12
C3): this driver calls the suites' own functions (t15_metal_fwd: reference_set, compare, Pool, run_metal, run_metal_infer,
nan_keep, bits_equal, seeds_worst, make_tuning; t15_common: draw_input, gen_x, gen_params, arm_lanes, widen_scan;
t2b_rms_fwd: block_seed, pop_counts, a7_forward, variant_ov, mutants_of, the RMS mutation constants) and ts3_common's tables.

Parts (--part, comma list; design_T.md T2.2 and T2.8):
  grid          the 12 cells of S3_GRID, the arms of T2.1 (ts3_common.arms_of) on every T15 group of the cell (scores_1e4 and the
                b0 arm: the registered information table), the nan_fill twins in gauss/w1 and wiz/w3; one draw per (cell, group)
  limits        the at-limit runs (t15_metal_fwd run_at_limit's judging) on the 11 cells of S3_LIMITS, arms default / tiled, the
                lane's draw in gauss/w1 (slot 16)
  limits_ill    t2b_rms_fwd part_limits_ill's form on ts3_common.LIMITS_ILL_CELLS, 4 draws (slots 12 to 15), arms default / tiled
  mutation      the RMS mutation part: t2b_rms_fwd part_mutation (:582-632) with exactly the named changes of design_T.md T2.2
                (cells rd4096, rd4096b and positions; the record form of T2.7 kind mutation); its diff is registered by 3a-I
                under runs/metal-tfm/step3/t/out/diffs
  mutation_blk  B6's plan as run (B6_PLAN below; design_T.md T3.1) under the lane arm of ts3_common.B6_ARM: the control (kind
                mutation_control, a ratio record) and the five block mutants (kind mutation, stop_on_fail as t15_metal_fwd :1925)
  determinism   ts3_common.DET15 (slot 17 rows 0 to 19): three runs bit-equal, the third after other GPU work
  compile       ts3_common.COMP (slot 17 rows 20 to 29): the training op under torch.compile equal to eager
  tgmem         ts3_common.TGMEM (no draw): every generated mm_rows / bwd_mm instance's pipeline threadgroup memory equals its own
                gen.KernelInfo.tg_arrays, each array rounded up to 16 bytes (t15_metal_fwd part_tgmem's tiled-kernel rule)
Every record carries the form of design_T.md T2.7 for its kind (ts3_common.record_base: suite, kind, part, cell, group, arm,
key, positions, seeds, info; plan_expect and path_check by ts3_common.plan_expect_of on the Tuning of the run; inputs_sha256 by
ts3_common.inputs_sha256); every T15 ratio record (grid, limits, limits_ill, B6's controls) the inference op judged and
infer_bit_equal_train, gate_bits at the gated cells (grid, limits, limits_ill), mu_exact / zero_rows_exact at the RMS cells
(t2b_rms_fwd pop_counts), "a7" at the RMS cells (t2b_rms_fwd a7_forward; a criterion at rd4096 / rd4096b only), and "b7" on the
B7 scope (ts3_common.b7_expected_sites; design_T.md T4 (a), (c), (f)).

Seeds (design_T.md T1.3): the base of the block is --ci0 N (step 2b's form) or read at run time from the block's census record
(--census-record REC --census-sha SHA --block NAME; the checks of b2_predict.dev_base, step3/d/scripts/R1/b2_predict.py :54-66,
with the block size 22); never printed. A position (slot, gi) draws with t2b_rms_fwd.block_seed (the T16 grid's seed rule).
--dry: no MPS, no draw, no base: every record of the selected parts is enumerated with its key, its record_base fields (no
"seeds"), the override dict it runs, plan_expect and path_check on the CPU (config.validate and gen.generate_ex of the record's
own Tuning), and written as the part's records with "dry": true (the dry enumeration of design_T.md T10 round 2).
Output roots (work-order rule 5; decisions.md S2B-38): --out DIR is the output directory; t15_common.OUT and the t16_common fit
root are set under it (t2b_rms_fwd.set_roots) before any part runs; --out may not lie inside the repository, nor, when a base is
given (the records then hold seeds), under runs/metal-tfm ($WIZARD_ROOT/runs/metal-tfm since 2026-12-04: a run with a base is
refused when WIZARD_ROOT is not set).
Exit and error convention (step2b design_T.md T2.4 (j); decisions.md S2B-24 P3-1; design_T.md T2.7): main() writes its output
and returns 0 whatever the verdicts and prints "wrote <path> records=<n>"; an exception that escapes main() prints its
traceback and exits 2 (t2b_rms_fwd.entry); an argument refusal exits through argparse with 2; a part's exception is caught into
{"ok": False, "error", "tb"} and printed; every caught exception of a record sets the record's "error" (with "tb").
Usage: ts3_fwd.py --out DIR [--part grid,...] [--cells c1,c2] [--groups g1,g2] [--tag T]
                  (--ci0 N | --census-record REC --census-sha SHA --block pilot|lane | --dry)"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
import traceback

import torch

import t15_common as TC
import t15_api as API
import t15_metal_fwd as FW
import t2b_rms_fwd as F2
import ts3_common as S3

sys.path.insert(0, os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402,F401
from nnx_tfm import model as TM  # noqa: E402
from nnx_tfm.metal import config as CF, gen as G  # noqa: E402

torch.set_num_threads(4)
R = TC.load_reference()
MPS = FW.MPS
block_seed = F2.block_seed                 # design_T.md T1.3: the drivers' own function (t2b_rms_fwd.py :61-65)
pop_counts = F2.pop_counts
_err = F2._err
rms_case = F2.rms_case                     # t2b_rms_fwd.py :77-82 (the RMS mutation part's plan reads it)
BLOCK_SIZE = F2.BLOCK_SIZE                 # 22 relative indices per block (T1.3)
PT = FW.PT                                 # common/tests/lib/portable.py: the Wizard switch (WIZARD_ROOT only)


def runs_root():
    """$WIZARD_ROOT/runs/metal-tfm (the step records, which never hold seeds; work-order rule 7), or None when WIZARD_ROOT is
    not set (then a run with a base is refused: main)."""
    w = PT.wizard_root()
    return os.path.join(w, "runs", "metal-tfm") if w else None


B6_MUTANTS = ("control", "blk_drop_one", "blk_start_each", "blk_overlap", "blk_none", "blk_drop_last")   # b6_rows.jsonl order

# ---------------------------------------------------------------- B6's plan as run (design_T.md T3.1, R8.2): T15 rows
# (cell, group, B6's block arm) in the order of Wizard/tmp/step3/d/R1/b6run/b6_rows.jsonl (its control rows); 100 rows; the
# canonical JSON of the list (json.dumps(list of lists, separators=(",", ":"))) has sha256
# f2cc69922668f45d739328f3ba60cd0f7dbb59588c938cdf87ff995bc69de94c (checked at import).
B6_PLAN = (
    ('rd4096', 'gauss/w1', 'auto'), ('rd4096', 'const_rows', 'auto'), ('rd4096', 'scale_1e-3', 'auto'),
    ('rd4096', 'offset_1e4', 'auto'), ('rd4096', 'zero_rows', 'auto'), ('rd4096b', 'gauss/w1', 'auto'),
    ('rd4096b', 'const_rows', 'auto'), ('rd4096b', 'scale_1e-3', 'auto'), ('rd4096b', 'offset_1e4', 'auto'),
    ('rd4096b', 'zero_rows', 'auto'), ('ld4096', 'gauss/w1', 'auto'), ('ld4096', 'const_rows', 'auto'),
    ('ld4096', 'scale_1e-3', 'auto'), ('ld4096', 'offset_1e4', 'auto'), ('ld4096b', 'gauss/w1', 'auto'),
    ('ld4096b', 'const_rows', 'auto'), ('ld4096b', 'scale_1e-3', 'auto'), ('ld4096b', 'offset_1e4', 'auto'),
    ('lhid', 'gauss/w1', 'auto'), ('lhid', 'const_rows', 'auto'), ('lhid', 'scale_1e-3', 'auto'),
    ('lhid', 'offset_1e4', 'auto'), ('lhid@rms', 'gauss/w1', 'auto'), ('lhid@rms', 'const_rows', 'auto'),
    ('lhid@rms', 'scale_1e-3', 'auto'), ('lhid@rms', 'offset_1e4', 'auto'), ('lhid@rms', 'zero_rows', 'auto'),
    ('lhead', 'gauss/w1', 'auto'), ('lhead', 'const_rows', 'auto'), ('lhead', 'scale_1e-3', 'auto'),
    ('lhead', 'offset_1e4', 'auto'), ('lhead@rms', 'gauss/w1', 'auto'), ('lhead@rms', 'const_rows', 'auto'),
    ('lhead@rms', 'scale_1e-3', 'auto'), ('lhead@rms', 'offset_1e4', 'auto'), ('lhead@rms', 'zero_rows', 'auto'),
    ('bo1', 'gauss/w1', 'b8'), ('bo1', 'gauss/w1', 'b16'), ('bo1', 'gauss/w1', 'b64'), ('bo1', 'const_rows', 'b8'),
    ('bo1', 'const_rows', 'b16'), ('bo1', 'const_rows', 'b64'), ('bo1', 'scale_1e-3', 'b8'), ('bo1', 'scale_1e-3', 'b16'),
    ('bo1', 'scale_1e-3', 'b64'), ('bo1', 'offset_1e4', 'b8'), ('bo1', 'offset_1e4', 'b16'), ('bo1', 'offset_1e4', 'b64'),
    ('bo1@rms', 'gauss/w1', 'b8'), ('bo1@rms', 'gauss/w1', 'b16'), ('bo1@rms', 'gauss/w1', 'b64'),
    ('bo1@rms', 'const_rows', 'b8'), ('bo1@rms', 'const_rows', 'b16'), ('bo1@rms', 'const_rows', 'b64'),
    ('bo1@rms', 'scale_1e-3', 'b8'), ('bo1@rms', 'scale_1e-3', 'b16'), ('bo1@rms', 'scale_1e-3', 'b64'),
    ('bo1@rms', 'offset_1e4', 'b8'), ('bo1@rms', 'offset_1e4', 'b16'), ('bo1@rms', 'offset_1e4', 'b64'),
    ('bo1@rms', 'zero_rows', 'b8'), ('bo1@rms', 'zero_rows', 'b16'), ('bo1@rms', 'zero_rows', 'b64'),
    ('bo2', 'gauss/w1', 'b8'), ('bo2', 'gauss/w1', 'b16'), ('bo2', 'gauss/w1', 'b64'), ('bo2', 'const_rows', 'b8'),
    ('bo2', 'const_rows', 'b16'), ('bo2', 'const_rows', 'b64'), ('bo2', 'scale_1e-3', 'b8'), ('bo2', 'scale_1e-3', 'b16'),
    ('bo2', 'scale_1e-3', 'b64'), ('bo2', 'offset_1e4', 'b8'), ('bo2', 'offset_1e4', 'b16'), ('bo2', 'offset_1e4', 'b64'),
    ('bo2@rms', 'gauss/w1', 'b8'), ('bo2@rms', 'gauss/w1', 'b16'), ('bo2@rms', 'gauss/w1', 'b64'),
    ('bo2@rms', 'const_rows', 'b8'), ('bo2@rms', 'const_rows', 'b16'), ('bo2@rms', 'const_rows', 'b64'),
    ('bo2@rms', 'scale_1e-3', 'b8'), ('bo2@rms', 'scale_1e-3', 'b16'), ('bo2@rms', 'scale_1e-3', 'b64'),
    ('bo2@rms', 'offset_1e4', 'b8'), ('bo2@rms', 'offset_1e4', 'b16'), ('bo2@rms', 'offset_1e4', 'b64'),
    ('bo2@rms', 'zero_rows', 'b8'), ('bo2@rms', 'zero_rows', 'b16'), ('bo2@rms', 'zero_rows', 'b64'),
    ('lim_d4096', 'offset_1e4', 'auto'), ('lim_d4096@rms', 'offset_1e4', 'auto'), ('lim_h65536', 'gauss/w1', 'auto'),
    ('lim_h65536', 'offset_1e4', 'auto'), ('lim_h65536@rms', 'gauss/w1', 'auto'), ('lim_h65536@rms', 'offset_1e4', 'auto'),
    ('lim_Hdh16384', 'gauss/w1', 'auto'), ('lim_Hdh16384', 'offset_1e4', 'auto'), ('lim_Hdh16384@rms', 'gauss/w1', 'auto'),
    ('lim_Hdh16384@rms', 'offset_1e4', 'auto'),
)
B6_PLAN_SHA256 = "f2cc69922668f45d739328f3ba60cd0f7dbb59588c938cdf87ff995bc69de94c"


def _plan_sha(plan):
    return hashlib.sha256(json.dumps([list(r) for r in plan], separators=(",", ":")).encode()).hexdigest()


if _plan_sha(B6_PLAN) != B6_PLAN_SHA256:
    raise RuntimeError("ts3_fwd: B6_PLAN differs from its registered sha256")


# ---------------------------------------------------------------- cells, arms, positions (design_T.md T1, T2.1, T1.3)
CELLT = {n: (fl, norm, tuple(run), kind) for n, fl, norm, run, kind in S3.lane_table()}


def cell_dict(label):
    """(T1.1's cell dict, (B, C, K)) of a step-3 cell label (S3_GRID or S3_LIMITS)."""
    if label in S3.S3_GRID_BY_LABEL:
        g, run, _kind = S3.S3_GRID_BY_LABEL[label]
    else:
        g, run = S3.S3_LIMITS_BY_LABEL[label]
    return g, tuple(run)


_ARMS = {}


def arm_ov(cell, suite, arm, BW=None):
    """The override dict of a lane arm at a cell (design_T.md T2.1: ts3_common.arms_of over tests/t15_common.tunings,
    FORM_TUNINGS and, for T16, tests/t16_metal_bwd.tunings_bwd), on the cell dict form of the registered override table
    (runs/metal-tfm/step3/i/r2a/scripts/build_overrides.py arm_ov); a copy."""
    k = (cell, suite)
    if k not in _ARMS:
        fl, norm, (B, C, K), kind = CELLT[cell]
        g = dict(fl, name=cell, attn_bias=True, ffn_bias=True, lanes=[])
        _ARMS[k] = S3.arms_of(TC, BW, cell, g, C, K, kind, suite)
    return copy.deepcopy(dict(_ARMS[k][arm]))


def seed_fn_of(ci0):
    """The seed of a position (slot, gi) of the block based at ci0 (T1.3); None without a base (the dry enumeration)."""
    if ci0 is None:
        return None
    return lambda slot, gi: block_seed(ci0, slot, gi)


def pos_seed(ci0, key):
    """The seed of a single-draw key's position (layout_of(key)[0])."""
    slot, gi = S3.layout_of(list(key))[0]
    return block_seed(ci0, slot, gi)


def _sel_ok(sel, v):
    return not sel or v in sel


def registered_part_keys(suite, part):
    """The registered record list of the grid and limit parts (ts3_common.enumerate_records over ts3_common.cells(), the
    prototype of record t_tables.py, design_T.md T2.6) for one (suite, part), as keys [suite, part, cell, group, arm, draw]."""
    return [list(r) for r in S3.enumerate_records(S3.cells()) if r[0] == suite and r[1] == part]


def group_keys(keys, by):
    """Keys grouped by by(key), the groups in their first appearance's order, the keys in theirs."""
    out, order = {}, []
    for k in keys:
        b = by(k)
        if b not in out:
            out[b] = []
            order.append(b)
        out[b].append(k)
    return [(b, out[b]) for b in order]


# ---------------------------------------------------------------- record helpers (design_T.md T2.5, T2.7)
def json_form(v):
    return json.loads(json.dumps(v, default=str))


def shape_run(M, g, B, C, K):
    return API.block_shape(M, g), API.run_shape(M, B, C, K)


def set_plan_expect(rec, tun, ov, shape, run):
    """plan_expect and path_check of a record (ts3_common.plan_facts / plan_expect_of) from the Tuning of the run; a refused
    plan gives the facts {"refused": why}, so path_check reports the difference (fail closed). -> path_check."""
    facts, why = S3.plan_facts(CF, G, shape, run, tun)
    if facts is None:
        rec["plan_refused"] = why
        facts = {"refused": why}
    pe, pc = S3.plan_expect_of(rec, tun, json_form(ov), facts)
    rec["plan_expect"], rec["path_check"] = pe, pc
    return pc


def p32cpu(p):
    return F2._p32cpu(p)


def x32cpu(x):
    return x.detach().float().cpu()


def path_tie(rec):
    """PC-3 (decisions.md S3-37 (4), S3-39 (4), S3-40 (4)): the tie of plan_expect.facts to the run (design_T.md T2.5: the
    facts are ts3_common.plan_facts of the run's own Tuning, shape and run, tied to the run by its path). The run's own path is
    the third element step 2b's FW.run_metal / BW.metal_candidate return beside the Tuning (t15_api.check's path dict, the
    info["path"] of config.validate), stored as the record's "path"; it is compared with plan_expect.facts["paths"] at the
    five kernels of ts3_common.MM_KERNELS. Compared only: a "path" that is a dict, and facts that hold "paths" (facts
    {"refused": ...} are path_check's, as before). The RMS mutation parts' rows (a string path, the variant's name; never
    through finalize) and the record kinds that hold no path dict are outside the tie. -> None (equal, or nothing to compare)
    or the problem text, naming both values (finalize makes it a harness error of the record, T8.5 (A))."""
    path = rec.get("path")
    pe = rec.get("plan_expect")
    facts = pe.get("facts") if isinstance(pe, dict) else None
    if not isinstance(path, dict) or not isinstance(facts, dict) or "paths" not in facts:
        return None
    fp = facts["paths"]
    run_paths = json_form({k: path.get(k) for k in S3.MM_KERNELS})
    fact_paths = json_form({k: fp.get(k) for k in S3.MM_KERNELS}) if isinstance(fp, dict) else fp
    if run_paths == fact_paths:
        return None
    return f"path tie (PC-3): the run's path at MM_KERNELS {run_paths} differs from plan_expect.facts paths {fact_paths}"


def finalize(rec):
    """design_T.md T2.7 / T8.3: a record of a run (not a harness failure) lacking a registered field gets "error" (a harness
    failure: the record form is the driver's). Then the path tie (path_tie, PC-3): a difference is a harness error of the
    record, appended to its "error" (an "error" already there is kept); nothing else is written. JSON form of every value."""
    if not any(rec.get(h) for h in ("error", "tb", "needs_impl")):
        miss = S3.missing_fields(rec)
        if miss:
            rec["error"] = f"record form: registered fields missing {miss}"
    tie = path_tie(rec)
    if tie:
        rec["error"] = f"{rec['error']}; {tie}" if rec.get("error") else tie
    return rec


def unwritten_dict(tensors):
    """{name: count of non-finite elements} over the given tensors (debug.nan_fill arms; design_T.md T2.2, T2.7)."""
    out = {}
    for nm, tt in tensors.items():
        if torch.is_tensor(tt) and tt.numel():
            n_ = int((~torch.isfinite(tt.detach().cpu())).sum())
            if n_:
                out[nm] = n_
    return out


def entries_of(metrics):
    """design_T.md T2.7 "entries": the WHOLE metrics dict compare returned, without the keys that begin with "_"."""
    return {k: v for k, v in metrics.items() if not str(k).startswith("_")}


def failing_entries(entries, suite):
    """The judged entries with ok False (the local entry, and the judged e2e entry: T15 m["e2e"]["judged"], T16 m["e2e"])."""
    out = []
    for nm, m in entries.items():
        if not isinstance(m, dict):
            continue
        if m.get("ok") is False:
            out.append(nm)
        e = m.get("e2e")
        if isinstance(e, dict):
            j = e.get("judged") if suite == "T15" else e
            if isinstance(j, dict) and j.get("ok") is False:
                out.append("e2e:" + nm)
    return out


# ---------------------------------------------------------------- the T15 gate check (design_T.md T2.2; t15f part_gate :1793-1803)
_GATE_LOADED = []


def gate_bits(saved, h):
    """hid against qsilu's qswiglu_f32_exact(u in float64, h) rounded to float32, bit for bit where neither half of u, nor the
    reference, nor hid is subnormal, NaN equal to NaN (the gated cells are qswiglu). -> {"mismatches", "elements",
    "subnormal_positions_skipped"}."""
    if not _GATE_LOADED:
        TM.qsilu_module()
        _GATE_LOADED.append(True)
    u, hid = saved.get("u"), saved.get("hid")
    if not torch.is_tensor(u) or not torch.is_tensor(hid) or hid.numel() == 0:
        return {"mismatches": None, "elements": 0, "subnormal_positions_skipped": 0, "error": "u / hid not saved"}
    u, hid = u.detach().cpu().contiguous(), hid.detach().cpu().contiguous()
    want = TM.qswiglu_f32_exact(u.double(), h).float()
    tiny = torch.finfo(torch.float32).tiny

    def sub(t):
        return (t != 0) & (t.abs() < tiny)
    mask = ~(sub(u[:, :h]) | sub(u[:, h:]) | sub(want) | sub(hid))
    eq = (hid.view(torch.int32) == want.contiguous().view(torch.int32)) | (torch.isnan(hid) & torch.isnan(want))
    n_bad = int((~eq & mask).sum())
    return {"mismatches": n_bad, "elements": int(mask.sum()), "subnormal_positions_skipped": int((~mask).sum())}


# ---------------------------------------------------------------- B7 (design_T.md T4 (a), (c), (e), (f), (h))
FWD_SOURCES = {          # site: (Metal's output, the site's input a, weight name (w [O, K]: wt = w.t()), bias name, residual)
    "qkv": ("qkv", "xt1", "w_qkv", "b_qkv", None),
    "proj": ("xmid", "o", "w_proj", "b_proj", "x"),
    "ff1": ("u", "xt2", "w1", "b1", None),
    "ff2": ("y", "hid", "w2", "b2", "xmid"),
}


def b7_sites_of(key):
    """The sites of a record's B7 item: ts3_common.b7_expected_sites(key) (the scope of record); on the fp_contract-fast arms
    (information, T4 (d)) the sites their arm would expose with b > 0 (fpfast: the forward sites; fpfast_recomp@f: do)."""
    sites = S3.b7_expected_sites(list(key))
    if sites or key[4] not in S3.FP_FAST_ARMS or key[1] not in S3.B7_SCOPE_PARTS or (key[1] == "limits_ill" and key[5] != 0):
        return tuple(sites)
    cell = key[2]
    cand = S3.FWD_SITES if key[4] == "fpfast" else ("do",)
    return tuple(s for s in cand if S3.resolve(S3.SITE_KS[cell][s], "auto") > 0)


def b7_site_item(cell, arm, site, metal, a, wt, start, res=None):
    """One B7 item: (entry [n_positions, n_counted, n_mismatch, b, n_blocks], wrong {form: n}) with b by the rule (resolve on
    the arm's block arm) and the row's wrong forms (ts3_common.b7_forms)."""
    barm = S3.block_arm(arm)
    b = S3.resolve(S3.SITE_KS[cell][site], barm)
    forms = S3.b7_forms(cell, barm, site)
    return S3.b7_site(metal.detach().float().cpu().contiguous(), a.detach().float().cpu().contiguous(),
                      wt.detach().float().cpu().contiguous(), None if start is None else start.detach().float().cpu(),
                      b, forms, None if res is None else res.detach().float().cpu())


def b7_forward_items(key, got, p32, x32, sites):
    """The forward sites of a record from the training op's saved tensors (T4 (a)): qkv from xt1, proj's composite x_mid =
    fl(x + S) from o, ff1's u from xt2, ff2's composite y = fl(x_mid + S) from hid. got: y and the saved tensors (CPU)."""
    out = {}
    cell, arm = key[2], key[4]
    for s in sites:
        if s not in FWD_SOURCES:
            continue
        o_nm, a_nm, w_nm, b_nm, r_nm = FWD_SOURCES[s]
        res = None if r_nm is None else (x32 if r_nm == "x" else got[r_nm])
        out[s] = b7_site_item(cell, arm, s, got[o_nm], got[a_nm], p32[w_nm].t(), p32.get(b_nm), res)
    return out


# ---------------------------------------------------------------- the judged T15 record (grid, limits, limits_ill, B6 controls)
def t15_judged(M, rec, g, B, C, K, kv, x, p, ov, Rf, base, pool, keep, x32, p32, infer=True, gate=False, a7=False, b7=True):
    """Run one T15 ratio record (design_T.md T2.2, T2.7): the training op with its pooled runs judged by compare (rule d1), the
    inference op judged and bit-equal to training, the record-level fields, plan_expect / path_check, B7 on its scope. Sets
    the record's fields; a refused Tuning or an exception is a harness failure ("error")."""
    key = rec["key"]
    try:
        y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, ov)
        shape, run = shape_run(M, g, B, C, K)
        pc = set_plan_expect(rec, t, ov, shape, run)
        rec["path"] = path
        if not cok:
            rec.update(ok=False, error=f"check refused: {reason}")
            return rec
        y = y.detach().cpu()
        saved = {k_: (v_.detach().cpu() if torch.is_tensor(v_) else v_) for k_, v_ in saved.items()}
        FW.free_mps()
        fails, metrics = FW.compare(y, saved, Rf, base, kv, keep, extra=pool.runner(M, ov))
        if "_mu_exact" in metrics:
            pop_counts(rec, metrics)
        fr = rec.setdefault("fails_record", [])
        if infer:
            y_inf = FW.run_metal_infer(M, g, B, C, K, kv, x, p, t).detach().cpu()
            FW.free_mps()
            inf_equal = FW.bits_equal(y_inf, y)
            fi, met_inf = FW.compare(y_inf, {}, Rf, base, kv, keep, extra=pool.runner(M, ov, infer_tuning=t), infer=True)
            rec["widen_infer"] = TC.widen_scan(met_inf)
            rec["infer_bit_equal_train"] = bool(inf_equal)
            if not inf_equal:
                fr.append("infer y != train y")
            fr += [f"infer:{f}" for f in fi]
            del y_inf
        if (ov or {}).get("debug.nan_fill"):
            rec["unwritten"] = unwritten_dict(dict(saved, y=y))
            if rec["unwritten"]:
                fr.append(f"unwritten elements (nan_fill): {rec['unwritten']}")
        ent = entries_of(metrics)
        rec.update(entries=ent, fails_compare=list(fails), widen=TC.widen_scan(metrics), worst=FW.seeds_worst(metrics))
        if keep is not None:
            xr = ~keep[1]
            rec["nan_sample_pattern_equal"] = bool(torch.equal(torch.isnan(y[xr]), torch.isnan(Rf["y"][xr])))
        if gate:
            gb = gate_bits(saved, g["h"])
            rec["gate_bits"] = gb
            if gb.get("mismatches") != 0 or not gb.get("elements"):
                fr.append(f"gate_bits: {gb}")
        if a7:
            rec["a7"] = F2.a7_forward(x, p32, saved, g["eps"], "off")
        sites = b7_sites_of(key) if b7 else ()
        if sites:
            try:
                items = b7_forward_items(key, dict(saved, y=y), p32, x32, sites)
                rec["b7"] = json_form(S3.b7_field(items))
            except Exception as e:  # noqa: BLE001  a site that cannot be read is a harness failure (S3-3 B7)
                _err(rec, e, "b7: ")
        if pc:
            fr.append(f"path_check: {pc}")
        rec["ok"] = not fails and not fr and not failing_entries(ent, "T15")
        del y, saved
    except API.ApiMissing:
        raise
    except Exception as e:  # noqa: BLE001
        _err(rec, e)
    FW.free_mps()
    return rec


def refs_for_of(g, B, C, K, kv, x, p, gname, seed):
    """t2b_rms_fwd part_grid's refs_for (:262-267): (Rf, base, pool) per forward lanes of the arm (TC.arm_lanes)."""
    refs = {}

    def refs_for(ov):
        L = TC.arm_lanes(g, B, C, K, kv, ov)[0]
        if L not in refs:
            Rf_, base_ = FW.reference_set(g, B, C, K, kv, x, p, gname, lanes=L)
            refs[L] = (Rf_, base_, FW.Pool(g, B, C, K, kv, gname, seed, lanes=L))
        return refs[L]
    return refs_for, refs


def is_rms(cell):
    return S3.CELL_DIMS[cell][0] == "rmsnorm"


# ---------------------------------------------------------------- grid (design_T.md T2.2; t2b_rms_fwd part_grid's loop)
def grid_plan(cells_sel=None, groups_sel=None):
    keys = [k for k in registered_part_keys("T15", "grid") if _sel_ok(cells_sel, k[2]) and _sel_ok(groups_sel, k[3])]
    return group_keys(keys, lambda k: (k[2], k[3]))


def part_grid(ci0, cells_sel=None, groups_sel=None):
    M = API.metal()
    API.need(M, "BlockShape", "RunShape", "Tuning", "check", "block_forward")
    sf = seed_fn_of(ci0)
    recs, ok = [], True
    for (cell, gname), keys in grid_plan(cells_sel, groups_sel):
        g, (B, C, K) = cell_dict(cell)
        kv = False
        seed = pos_seed(ci0, keys[0])
        x, p, inf_ = TC.draw_input(g, B, C, K, gname, seed)
        x32, p32 = x32cpu(x), p32cpu(p)
        ih = S3.inputs_sha256(x32, p32)
        refs_for, refs = refs_for_of(g, B, C, K, kv, x, p, gname, seed)
        keep = FW.nan_keep(inf_, B, C, K, kv)
        for key in keys:
            arm = key[4]
            ov = arm_ov(cell, "T15", arm)
            rec = S3.record_base(key, sf)
            rec.update(inputs_sha256=ih, avail=S3.T15_AVAIL, fails_record=[], case=g["name"], B=B, C=C, K=K, kv_only=kv)
            try:
                Rf, base, pool = refs_for(ov)
                rec["blocked_lanes"] = Rf["_lanes"]
            except Exception as e:  # noqa: BLE001
                _err(rec, e)
                recs.append(finalize(rec))
                ok = False
                continue
            t15_judged(M, rec, g, B, C, K, kv, x, p, ov, Rf, base, pool, keep, x32, p32, infer=True,
                       gate=cell in S3.GATED_CELLS, a7=is_rms(cell), b7=True)
            recs.append(finalize(rec))
            ok &= bool(rec.get("ok")) or rec["info"] is not None
        del refs
        FW.free_mps()
    return {"ok": bool(ok), "records": recs, "n": len(recs)}


# ---------------------------------------------------------------- limits (the at-limit runs; t15f run_at_limit :318-351's judging)
def limits_plan(cells_sel=None, groups_sel=None):
    keys = [k for k in registered_part_keys("T15", "limits") if _sel_ok(cells_sel, k[2]) and _sel_ok(groups_sel, k[3])]
    return group_keys(keys, lambda k: (k[2], k[3]))


def part_limits(ci0, cells_sel=None, groups_sel=None):
    """run_at_limit's judging (reference_set, Pool, compare, run_metal_infer, bits_equal) on the lane's draw in gauss/w1
    (S3-21 OP-22 (a)) instead of its fixed generator, arms default and tiled (design_T.md T2.2)."""
    M = API.metal()
    sf = seed_fn_of(ci0)
    recs, ok = [], True
    for (cell, grp), keys in limits_plan(cells_sel, groups_sel):
        g, (B, C, K) = cell_dict(cell)
        seed = pos_seed(ci0, keys[0])
        x, p, inf_ = TC.draw_input(g, B, C, K, grp, seed)
        x32, p32 = x32cpu(x), p32cpu(p)
        ih = S3.inputs_sha256(x32, p32)
        Rf, base = FW.reference_set(g, B, C, K, False, x, p, grp)
        pool = FW.Pool(g, B, C, K, False, grp, seed)
        keep = FW.nan_keep(inf_, B, C, K, False)
        for key in keys:
            ov = arm_ov(cell, "T15", key[4])
            rec = S3.record_base(key, sf)
            rec.update(inputs_sha256=ih, avail=S3.T15_AVAIL, fails_record=[], case=g["name"], B=B, C=C, K=K)
            t15_judged(M, rec, g, B, C, K, False, x, p, ov, Rf, base, pool, keep, x32, p32, infer=True,
                       gate=cell in S3.GATED_CELLS, a7=False, b7=True)
            recs.append(finalize(rec))
            ok &= bool(rec.get("ok")) or rec["info"] is not None
        del Rf, base, pool
        FW.free_mps()
    return {"ok": bool(ok), "records": recs, "n": len(recs)}


# ---------------------------------------------------------------- limits_ill (t2b_rms_fwd part_limits_ill :423-459's form)
def limits_ill_plan(cells_sel=None, groups_sel=None):
    keys = [k for k in registered_part_keys("T15", "limits_ill") if _sel_ok(cells_sel, k[2]) and _sel_ok(groups_sel, k[3])]
    return group_keys(keys, lambda k: (k[2], k[3], k[5]))


def part_limits_ill(ci0, cells_sel=None, groups_sel=None):
    M = API.metal()
    sf = seed_fn_of(ci0)
    rows, ok = [], True
    for (cell, grp, k), keys in limits_ill_plan(cells_sel, groups_sel):
        g, (B, C, K) = cell_dict(cell)
        seed = pos_seed(ci0, keys[0])
        x, p, inf_ = TC.draw_input(g, B, C, K, grp, seed)
        x32, p32 = x32cpu(x), p32cpu(p)
        ih = S3.inputs_sha256(x32, p32)
        Rf, base = FW.reference_set(g, B, C, K, False, x, p, grp)
        pool = FW.Pool(g, B, C, K, False, grp, seed)
        keep = FW.nan_keep(inf_, B, C, K, False)
        for key in keys:
            ov = arm_ov(cell, "T15", key[4])
            rec = S3.record_base(key, sf)
            rec.update(inputs_sha256=ih, avail=S3.T15_AVAIL, fails_record=[], case=g["name"])
            t15_judged(M, rec, g, B, C, K, False, x, p, ov, Rf, base, pool, keep, x32, p32, infer=True,
                       gate=cell in S3.GATED_CELLS, a7=is_rms(cell), b7=True)
            rows.append(finalize(rec))
            ok &= bool(rec.get("ok")) or rec["info"] is not None
        print(f"limits_ill {cell} {grp} draw {k}: " + " ".join(f"{r['arm']}={r.get('ok')}" for r in rows[-len(keys):]),
              flush=True)
        del Rf, base, pool
        FW.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows), "draws": S3.LIMITS_ILL_DRAWS}


# ---------------------------------------------------------------- mutation (the RMS mutation part; F2 part_mutation :582-632)
# design_T.md T2.2: a copy of t2b_rms_fwd.py part_mutation (:582-632) with exactly two named changes, (1) the cells and
# positions (step 3's mutation cells rd4096 and rd4096b with F2's five MUT_GROUPS, each (cell, group) on the grid draw of its
# position through the drivers' block_seed on the lane's base: MUT_CASES and mutation_plan below, the slot rci being the cell's
# step-3 slot) and (2) the record form of T2.7 kind mutation; what it runs is unchanged (F2's variants, mutants_of,
# variant_ov, stop_on_fail for the mutants, its compare and pop_counts). The diff of part_mutation against F2 :582-632 and of
# the plan against F2 :543-579 are registered by 3a-I under runs/metal-tfm/step3/t/out/diffs, every hunk named.
MUT_CASES = ("rd4096_B2", "rd4096b_B2")   # (1): step 3's mutation cells, as F2 case names (rms_case, case_name); T2.2
MUT_GROUPS = ("gauss/w1", "const_rows", "scale_1e-3", "offset_1e4", "zero_rows")
MUT_FWD_ALWAYS = ("rms_sub_mean", "rms_d_minus_1", "rms_no_eps", "rms_eps_outside")
MUT_VARIANTS = (("fast", False), ("fast", True), ("tiled", False), ("tiled", True), ("tg", False), ("f1reg", False),
                ("split", False))                       # fast / tiled with nan_fill 0 / 1, the three forms with nan_fill 0


def mutants_of(g):
    """The case's 5 forward mutants (K3.3): the 4 unconditional ones + rms_bias_dropped (bias on) / rms_bias_added (bias off)."""
    return list(MUT_FWD_ALWAYS) + (["rms_bias_dropped"] if g.get("norm_bias") else ["rms_bias_added"])


def variant_ov(pth, nf):
    ov = dict(dict(TC.FORM_TUNINGS).get(pth, {}))
    if pth == "tiled":
        ov["path"] = "tiled"
    if nf:
        ov["debug.nan_fill"] = True
    return ov


def variant_name(pth, nf):
    return f"{pth}/nf{int(nf)}"


def mutation_plan(cases_sel=None, groups_sel=None):
    out = []
    for cn in MUT_CASES:
        _g, B, C, K, kv = rms_case(cn)
        g = cell_dict(_g["name"])[0]                    # (1): T1.1's cell dict (s3_label), the same values (T1.1)
        if cases_sel and g["s3_label"] not in cases_sel:
            continue
        rci = S3.GRID_CELLS.index(g["s3_label"])          # (1): the cell's step-3 slot (T1.3)
        for grp in MUT_GROUPS:
            if groups_sel and grp not in groups_sel:
                continue
            out.append((cn, g, B, C, K, kv, rci, grp, TC.RMS_GROUPS.index(grp), [None] + mutants_of(g)))
    return out


def part_mutation(ci0, cases_sel=None, groups_sel=None):
    """Controls (stop_on_fail False: pooled entries judged; ok iff no fail and every element written under nan_fill) and the
    case's mutants (stop_on_fail True, as pinned; caught = fails or unwritten) on every variant, on the grid's draws."""
    M = API.metal()
    rows, ok = [], True
    for cn, g, B, C, K, kv, rci, grp, gi, muts in mutation_plan(cases_sel, groups_sel):
        seed = block_seed(ci0, rci, gi)
        x, p, inf_ = TC.draw_input(g, B, C, K, grp, seed)
        Rf, base = FW.reference_set(g, B, C, K, kv, x, p, grp)
        pool = FW.Pool(g, B, C, K, kv, grp, seed)
        for pth, nf in MUT_VARIANTS:
            for mu in muts:
                ov = variant_ov(pth, nf)
                if mu is not None:
                    ov["debug.mutation"] = mu
                rec = dict(S3.record_base(S3.key_of("T15", "mutation_rms", g["s3_label"], grp, variant_name(pth, nf),
                                                    mu or "control"), seed_fn_of(ci0)),
                           case=g["name"], case_name=cn, rci=rci, path=pth, nan_fill=nf, variant=variant_name(pth, nf),
                           mutation=mu or "control", control=mu is None,
                           inputs_sha256=S3.inputs_sha256(x32cpu(x), p32cpu(p)), fails_record=[])        # (2)
                try:
                    y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, ov)
                    pc = set_plan_expect(rec, t, ov, *shape_run(M, g, B, C, K))                    # (2)
                    if not cok:
                        rec.update(error=f"check refused: {reason}")
                        if mu is None:
                            rec["ok"] = False
                        else:
                            rec["caught"] = rec["ok"] = False                                        # (2): T2.7
                    else:
                        y = y.detach().cpu()
                        saved = {k_: (v_.detach().cpu() if torch.is_tensor(v_) else v_) for k_, v_ in saved.items()}
                        fails, met_m = FW.compare(y, saved, Rf, base, kv, extra=pool.runner(M, ov), stop_on_fail=mu is not None)
                        pop_counts(rec, met_m)
                        rec["widen"] = TC.widen_scan(met_m)
                        rec["worst"] = FW.seeds_worst(met_m)
                        unwritten = unwritten_dict(dict(saved, y=y)) if nf else {}                    # (2): a dict
                        rec.update(entries=entries_of(met_m), fails_compare=list(fails), n_fails=len(fails),
                                   unwritten=unwritten)                                                # (2)
                        if mu is None:
                            rec["ok"] = (not fails and not unwritten and not rec["fails_record"] and not pc
                                         and not failing_entries(rec["entries"], "T15"))              # (2)
                        else:
                            rec["caught"] = bool(fails or unwritten)
                            rec["ok"] = rec["caught"]                                                   # (2): T2.7
                        del y, saved
                except API.ApiMissing:
                    raise
                except Exception as e:  # noqa: BLE001
                    _err(rec, e)
                    rec["caught"] = False if mu is not None else None
                rows.append(rec)
                if mu is None:
                    ok &= bool(rec.get("ok"))
                FW.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- mutation_blk (B6's plan; design_T.md T2.2, T3.1, T3.3)
def b6_lane_arm(suite, barm, group):
    """ts3_common.B6_ARM for (suite, B6's block arm, recipe), the recipe as b6_predict.py :183-184 decides it (T15 "-"; T16
    INTER in the ill-conditioned groups, else "()")."""
    if suite == "T15":
        rcp = "-"
    else:
        rcp = "INTER" if TC.ill_conditioned(group.split("+")[0] if group.endswith("+dyc") else group) else "()"
    return S3.B6_ARM[(suite, barm, rcp)]


def mutation_blk_plan(plan, suite, cells_sel=None, groups_sel=None):
    """[((cell, group, block arm, lane arm), [keys: control then the five mutants])] of B6's plan as run."""
    out = []
    for cell, grp, barm in plan:
        if not (_sel_ok(cells_sel, cell) and _sel_ok(groups_sel, grp)):
            continue
        la = b6_lane_arm(suite, barm, grp)
        out.append(((cell, grp, barm, la), [S3.key_of(suite, "mutation_blk", cell, grp, la, mu) for mu in B6_MUTANTS]))
    return out


def part_mutation_blk(ci0, cells_sel=None, groups_sel=None):
    """B6's T15 records: per (cell, group, block arm) the control (kind mutation_control: a ratio record, stop_on_fail False,
    the inference op judged) and the five block mutants (kind mutation, stop_on_fail True as t15_metal_fwd :1925; caught =
    fails or unwritten, :1929), on the lane's draw of the (cell, group) (t2b_rms_fwd part_mutation's references)."""
    M = API.metal()
    sf = seed_fn_of(ci0)
    rows, ok = [], True
    for (cell, grp, barm, la), keys in mutation_blk_plan(B6_PLAN, "T15", cells_sel, groups_sel):
        g, (B, C, K) = cell_dict(cell)
        kv = False
        seed = pos_seed(ci0, keys[0])
        x, p, inf_ = TC.draw_input(g, B, C, K, grp, seed)
        x32, p32 = x32cpu(x), p32cpu(p)
        ih = S3.inputs_sha256(x32, p32)
        Rf, base = FW.reference_set(g, B, C, K, kv, x, p, grp)
        pool = FW.Pool(g, B, C, K, kv, grp, seed)
        keep = FW.nan_keep(inf_, B, C, K, kv)
        nf = bool((S3.arm_props("T15", la) or (False,))[0])
        for key in keys:
            mu = key[5]
            ov = arm_ov(cell, "T15", la)
            if mu != "control":
                ov["debug.mutation"] = mu
            rec = S3.record_base(key, sf)
            rec.update(inputs_sha256=ih, fails_record=[], block_arm=barm, case=g["name"])
            if mu == "control":
                rec["avail"] = S3.T15_AVAIL
                t15_judged(M, rec, g, B, C, K, kv, x, p, ov, Rf, base, pool, keep, x32, p32, infer=True, gate=False,
                           a7=False, b7=False)
                ok &= bool(rec.get("ok"))
            else:
                try:
                    y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, kv, x, p, ov)
                    set_plan_expect(rec, t, ov, *shape_run(M, g, B, C, K))
                    if not cok:
                        rec.update(error=f"check refused: {reason}", caught=False, ok=False)
                    else:
                        y = y.detach().cpu()
                        saved = {k_: (v_.detach().cpu() if torch.is_tensor(v_) else v_) for k_, v_ in saved.items()}
                        fails, met_m = FW.compare(y, saved, Rf, base, kv, extra=pool.runner(M, ov), stop_on_fail=True)
                        if "_mu_exact" in met_m:
                            pop_counts(rec, met_m)
                        unwritten = unwritten_dict(dict(saved, y=y)) if nf else {}
                        rec.update(entries=entries_of(met_m), fails_compare=list(fails), unwritten=unwritten,
                                   widen=TC.widen_scan(met_m), worst=FW.seeds_worst(met_m), path=path,
                                   caught=bool(fails or unwritten))
                        rec["ok"] = rec["caught"]                    # design_T.md T2.7: the mutants' ok is the caught flag
                        del y, saved
                except API.ApiMissing:
                    raise
                except Exception as e:  # noqa: BLE001
                    _err(rec, e)
                    rec["caught"] = False
            rows.append(finalize(rec))
            FW.free_mps()
        del Rf, base, pool
        FW.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- the fixed rows (design_T.md T2.2, T2.7 kind fixed)
def _beq(a, b):
    """Bit-equal tensors (float32 by int32 view, NaN payloads included; other dtypes by torch.equal)."""
    a, b = a.detach().cpu().contiguous(), b.detach().cpu().contiguous()
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == torch.float32:
        return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))
    return bool(torch.equal(a, b))


def fixed_draw(g, B, C, K, seed):
    """t2b_rms_fwd part_determinism's / part_compile's draw (:651-655, :692-695): one generator at the position's seed, gen_x
    in "gauss", then gen_params at scale 1."""
    gen = torch.Generator().manual_seed(seed)
    shape = TC.shape_dict(g)
    x = TC.gen_x("gauss", B * (C + K), g["d"], gen)
    p = TC.gen_params(shape, 1.0, gen)
    return x, p


def part_determinism(ci0):
    """ts3_common.DET15 (slot 17 rows 0 to 19): three runs of the training op, the third after other GPU work (t2b_rms_fwd
    part_determinism :645-677; t15f :1851); fields bits_equal_runs (run 2 = run 1), bits_equal_after_other_work (run 3 =
    run 1), compared (y and every saved tensor)."""
    M = API.metal()
    sf = seed_fn_of(ci0)
    rows, ok = [], True
    busy_a = torch.randn(2048, 2048, device=MPS) if FW.mps_ok() else None      # unseeded busy work, as pinned (pin :1745)
    for i, (cell, arm) in enumerate(S3.DET15):
        key = S3.fixed_key("T15", "determinism", i)
        g, (B, C, K) = cell_dict(cell)
        rec = S3.record_base(key, sf)
        try:
            x, p = fixed_draw(g, B, C, K, pos_seed(ci0, key))
            rec["inputs_sha256"] = S3.inputs_sha256(x32cpu(x), p32cpu(p))
            ov = arm_ov(cell, "T15", arm)
            outs, names = [], None
            for r_ in range(3):
                if r_ == 2:
                    t0 = time.time()
                    while time.time() - t0 < 0.05:
                        busy_a = (busy_a @ busy_a).clamp_(-1, 1)
                    FW.sync()
                y, saved, t, (cok, reason, path) = FW.run_metal(M, g, B, C, K, False, x, p, ov)
                if r_ == 0:
                    pc = set_plan_expect(rec, t, ov, *shape_run(M, g, B, C, K))
                if not cok:
                    raise RuntimeError(f"check refused: {reason}")
                names = ["y"] + [k for k, v in sorted(saved.items()) if torch.is_tensor(v)]
                outs.append([y.detach().cpu()] + [v.detach().cpu() for k, v in sorted(saved.items()) if torch.is_tensor(v)])
            eq1 = len(outs[1]) == len(outs[0]) and all(_beq(a, b) for a, b in zip(outs[1], outs[0]))
            eq2 = len(outs[2]) == len(outs[0]) and all(_beq(a, b) for a, b in zip(outs[2], outs[0]))
            rec.update(bits_equal_runs=bool(eq1), bits_equal_after_other_work=bool(eq2), compared=names, path=path,
                       ok=bool(eq1 and eq2 and not pc))
        except Exception as e:  # noqa: BLE001
            _err(rec, e)
        rows.append(finalize(rec))
        ok &= bool(rec.get("ok"))
        FW.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


def part_compile(ci0):
    """ts3_common.COMP (slot 17 rows 20 to 29): the training op under torch.compile (fullgraph, static) equal to eager, bit for
    bit, twice (t2b_rms_fwd part_compile :684-716; t15f :1819), with the row's arm."""
    M = API.metal()
    sf = seed_fn_of(ci0)
    rows, ok = [], True
    for i, (cell, arm) in enumerate(S3.COMP):
        key = S3.fixed_key("T15", "compile", i)
        g, (B, C, K) = cell_dict(cell)
        kv = False
        rec = S3.record_base(key, sf)
        try:
            x0, p0 = fixed_draw(g, B, C, K, pos_seed(ci0, key))
            rec["inputs_sha256"] = S3.inputs_sha256(x32cpu(x0), p32cpu(p0))
            x = x0.float().to(MPS)
            p = FW.to(p0, torch.float32, MPS)
            s, r = API.block_shape(M, g), API.run_shape(M, B, C, K)
            ov = arm_ov(cell, "T15", arm)
            t = FW.make_tuning(M, s, r, ov)
            pc = set_plan_expect(rec, t, ov, s, r)
            keys = [k for k in R.PARAM_NAMES if p[k] is not None]

            def f(x, *ws):
                pp = dict(zip(keys, ws))
                pp.update({k: None for k in R.PARAM_NAMES if k not in pp})
                return API.block_forward(M, x, pp, s, r, t, kv_only=kv)[0]
            torch._dynamo.reset()
            ye = f(x, *[p[k] for k in keys])
            fc = torch.compile(f, fullgraph=True, dynamic=False)
            yc = fc(x, *[p[k] for k in keys])
            yc2 = fc(x, *[p[k] for k in keys])
            FW.sync()
            eq = _beq(ye, yc) and _beq(yc, yc2)
            rec.update(compiled_equals_eager=bool(eq), compared=["y"], ok=bool(eq and not pc))
        except Exception as e:  # noqa: BLE001
            _err(rec, e)
        rows.append(finalize(rec))
        ok &= bool(rec.get("ok"))
        FW.free_mps()
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


TGMEM_TEMPLATES = ("mm_rows", "bwd_mm")


def part_tgmem(ci0=None):
    """ts3_common.TGMEM (no draw): every generated mm_rows / bwd_mm instance of the row's plan (the thread-group F4
    nnx_ff2_res, a fast form t15f checks by its own rule, apart, as ts3_common.plan_facts leaves it apart): the compiled
    pipeline's static_thread_group_memory_length equals config._arrays_bytes of the instance's gen.KernelInfo.tg_arrays (each
    array rounded up to 16 bytes; t15f part_tgmem :1696-1703, impl_tg_bytes :1756-1765). compared = the kernel names."""
    M = API.metal()
    sf = seed_fn_of(ci0) if ci0 is not None else None
    rows, ok = [], True
    for i, (cell, arm) in enumerate(S3.TGMEM):
        key = S3.fixed_key("T15", "tgmem", i)
        g, (B, C, K) = cell_dict(cell)
        rec = S3.record_base(key, sf)
        if "seeds" not in rec:
            rec["seeds"] = []
        try:
            shape, run = shape_run(M, g, B, C, K)
            ov = arm_ov(cell, "T15", arm)
            t = FW.make_tuning(M, shape, run, ov)
            pc = set_plan_expect(rec, t, ov, shape, run)
            vok, why, info = CF.validate(shape, run, t)
            if not vok:
                raise RuntimeError(f"validate refused: {why}")
            gen = G.generate_ex(shape, t, run.n_max, c_pad=run.Cp, paths=info["path"])
            lib = torch.mps.compile_shader(gen.source)
            per, names = {}, []
            for k in sorted(gen.kernels.values(), key=lambda k_: k_.name):
                if k.template not in TGMEM_TEMPLATES or k.name == "nnx_ff2_res":
                    continue
                rep = getattr(getattr(lib, k.name), "static_thread_group_memory_length", None)
                want = CF._arrays_bytes(k.tg_arrays) if k.tg_arrays else 0
                per[k.name] = {"reported_bytes": rep, "impl_formula_bytes": want, "equal": rep == want}
                names.append(k.name)
            eq = bool(names) and all(v["equal"] for v in per.values())
            rec.update(tgmem_equal=eq, compared=names, kernels=per, ok=bool(eq and not pc))
        except Exception as e:  # noqa: BLE001
            _err(rec, e)
        rows.append(finalize(rec))
        ok &= bool(rec.get("ok"))
    return {"ok": bool(ok), "records": rows, "n": len(rows)}


# ---------------------------------------------------------------- the dry enumeration (design_T.md T10 round 2; no MPS, no draw)
def dry_record(M, key, ov, shape, run, tun=None):
    """A record of the dry enumeration: record_base (no seeds), the override dict it runs, plan_expect and path_check of its
    own Tuning (make_tuning of the override dict, as the run builds it) on its key's shape and run."""
    rec = S3.record_base(key, None)
    rec["dry"] = True
    try:
        t = tun if tun is not None else FW.make_tuning(M, shape, run, ov)
        set_plan_expect(rec, t, ov, shape, run)
    except Exception as e:  # noqa: BLE001
        _err(rec, e)
    return rec


def dry_specs_fwd(part, cells_sel=None, groups_sel=None):
    """[(key, cell, override dict)] of a part, in the run's order, by the same plan functions the parts use."""
    out = []
    if part in ("grid", "limits", "limits_ill"):
        plan = {"grid": grid_plan, "limits": limits_plan, "limits_ill": limits_ill_plan}[part](cells_sel, groups_sel)
        for _b, keys in plan:
            out += [(k, k[2], arm_ov(k[2], "T15", k[4])) for k in keys]
    elif part == "mutation":
        for cn, g, B, C, K, kv, rci, grp, gi, muts in mutation_plan(cells_sel, groups_sel):
            for pth, nf in MUT_VARIANTS:
                for mu in muts:
                    ov = variant_ov(pth, nf)
                    if mu is not None:
                        ov["debug.mutation"] = mu
                    out.append((S3.key_of("T15", "mutation_rms", g["s3_label"], grp, variant_name(pth, nf), mu or "control"),
                                g["s3_label"], ov))
    elif part == "mutation_blk":
        for (cell, grp, barm, la), keys in mutation_blk_plan(B6_PLAN, "T15", cells_sel, groups_sel):
            for key in keys:
                ov = arm_ov(cell, "T15", la)
                if key[5] != "control":
                    ov["debug.mutation"] = key[5]
                out.append((key, cell, ov))
    elif part in ("determinism", "compile", "tgmem"):
        for i, (cell, arm) in enumerate(S3.FIXED_LISTS[("T15", part)]):
            out.append((S3.fixed_key("T15", part, i), cell, arm_ov(cell, "T15", arm)))
    else:
        raise ValueError(f"unknown part {part}")
    return out


def dry_part(specs):
    M = API.metal()
    recs = []
    for key, cell, ov in specs:
        g, (B, C, K) = cell_dict(cell)
        shape, run = shape_run(M, g, B, C, K)
        recs.append(dry_record(M, key, ov, shape, run))
    return {"ok": all(not r.get("error") for r in recs), "records": recs, "n": len(recs), "dry": True}


# ---------------------------------------------------------------- main (step2b design_T.md T2.4 (j))
PARTS = ("grid", "limits", "limits_ill", "mutation", "mutation_blk", "determinism", "compile", "tgmem")


def census_base(rec_path, sha_path, block):
    """The block's first index from its census record, after the checks of b2_predict.dev_base (step3/d/scripts/R1/
    b2_predict.py :54-66; design_T.md T1.3) with the block's own table name and size 22; never printed or written."""
    want = open(sha_path).read().split()
    got = hashlib.sha256(open(rec_path, "rb").read()).hexdigest()
    if len(want) < 2 or want[0] != got or os.path.realpath(want[1]) != os.path.realpath(rec_path):
        raise SystemExit("REFUSED: the census record's sha256 or path differs from the registered sha file")
    r = json.load(open(rec_path))
    c = r.get("check", {})
    if not (r.get("ok_at_candidate") is True and c.get("table_name") == block and c.get("size") == BLOCK_SIZE
            and c.get("moved") is False and isinstance(c.get("block"), list)
            and c["block"][1] - c["block"][0] + 1 == BLOCK_SIZE):
        raise SystemExit(f"REFUSED: the census record does not show the block {block!r} ok at its candidate")
    return int(c["block"][0])


def add_common_args(ap, parts):
    ap.add_argument("--out", required=True, help="output directory (the test modules' roots are set under it)")
    ap.add_argument("--part", default=",".join(parts))
    ap.add_argument("--cells", default="", help="only these step-3 cell labels (draws do not depend on it)")
    ap.add_argument("--groups", default="", help="only these groups (draws do not depend on it)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ci0", type=int, default=None, help="the block's base (design_T.md T1.3; step 2b's form); no default")
    ap.add_argument("--census-record", default=None, help="the block's census record (the base read from it, T1.3)")
    ap.add_argument("--census-sha", default=None, help="the registered sha256 file of the census record")
    ap.add_argument("--block", default=None, choices=("pilot", "lane"), help="the census table row of the block")
    ap.add_argument("--dry", action="store_true", help="the dry enumeration (no MPS, no draw, no base)")


def check_args(ap, a, parts_all):
    """The drivers' argument refusals (argparse error, exit 2): an unknown part, cell or group; no base for a run, two base
    forms, or a base with --dry; an incomplete census form; --out inside the repository, or under runs/metal-tfm with a base.
    -> (parts, cells, groups, base or None)."""
    parts = [p_ for p_ in a.part.split(",") if p_]
    if not parts:
        ap.error("no part given")
    bad = [p_ for p_ in parts if p_ not in parts_all]
    if bad:
        ap.error(f"unknown part(s) {bad}; known: {list(parts_all)}")
    known_cells = set(S3.GRID_CELLS) | set(S3.LIMIT_CELLS)
    cs, gs = F2._sel(a.cells), F2._sel(a.groups)
    if cs and [c for c in cs if c not in known_cells]:
        ap.error(f"unknown cell(s) {[c for c in cs if c not in known_cells]}")
    if gs and [g_ for g_ in gs if g_ not in S3.RMS_GROUPS]:
        ap.error(f"unknown group(s) {[g_ for g_ in gs if g_ not in S3.RMS_GROUPS]}")
    census = [a.census_record, a.census_sha, a.block]
    if any(v is not None for v in census) and not all(v is not None for v in census):
        ap.error("--census-record, --census-sha and --block go together")
    has_ci0, has_census = a.ci0 is not None, all(v is not None for v in census)
    if a.dry and (has_ci0 or has_census):
        ap.error("--dry takes no base")
    if not a.dry and has_ci0 == has_census:
        ap.error("a run needs exactly one base: --ci0 N or --census-record / --census-sha / --block")
    out = os.path.realpath(a.out)
    if out == os.path.realpath(os.path.dirname(TC.ROOT)) or out.startswith(os.path.realpath(os.path.dirname(TC.ROOT)) + os.sep):
        ap.error("--out lies inside the repository (work-order rule 5)")
    rr = runs_root()
    if not a.dry and rr is None:
        ap.error("a run with a base needs WIZARD_ROOT: its records hold seeds and may not land under $WIZARD_ROOT/runs/metal-tfm "
                 "(work-order rule 7), which only WIZARD_ROOT names")
    if not a.dry and (out == os.path.realpath(rr) or out.startswith(os.path.realpath(rr) + os.sep)):
        ap.error("--out lies under runs/metal-tfm, but the records hold seeds (work-order rule 7)")
    base = None
    if has_ci0:
        base = a.ci0
    elif has_census:
        try:
            base = census_base(a.census_record, a.census_sha, a.block)
        except (SystemExit, OSError, ValueError, KeyError, TypeError, IndexError) as e:    # an argument refusal: exit 2
            ap.error(f"the census record is refused: {e}")
    return parts, cs, gs, base


def header(a, driver):
    """t2b_rms_fwd.header's fields, the base itself never written (only how it was given)."""
    args = {k: v for k, v in vars(a).items() if k != "ci0"}
    return {"driver": driver, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "base_given_by": "dry" if a.dry else ("ci0" if a.ci0 is not None else "census"), "args": args,
            "loadavg": os.getloadavg(), "parts": {}, **TC.judging_env()}


def run_parts(res, parts, fns, dry):
    """t2b_rms_fwd.run_parts with the dry enumeration: a Metal part needs MPS unless --dry."""
    metal = () if dry else tuple(parts)
    F2.run_parts(res, parts, fns, metal)


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap, PARTS)
    a = ap.parse_args()
    parts, cs, gs, N = check_args(ap, a, PARTS)
    out_dir = F2.set_roots(a.out)
    res = header(a, "ts3_fwd")
    if a.dry:
        fns = {p_: (lambda p_=p_: dry_part(dry_specs_fwd(p_, cs, gs))) for p_ in parts}
    else:
        fns = {"grid": lambda: part_grid(N, cs, gs), "limits": lambda: part_limits(N, cs, gs),
               "limits_ill": lambda: part_limits_ill(N, cs, gs), "mutation": lambda: part_mutation(N, cs, gs),
               "mutation_blk": lambda: part_mutation_blk(N, cs, gs), "determinism": lambda: part_determinism(N),
               "compile": lambda: part_compile(N), "tgmem": lambda: part_tgmem(N)}
    run_parts(res, parts, fns, a.dry)
    for pr in res["parts"].values():
        if isinstance(pr, dict) and isinstance(pr.get("records"), list):
            pr["records"] = [json_form(r) for r in pr["records"]]
    F2.write_output(res, out_dir, "ts3_fwd" + ("_dry" if a.dry else ""), parts, a.tag)
    return 0


if __name__ == "__main__":
    F2.entry(main)
