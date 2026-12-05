"""Step 3 (runs/metal-tfm/step3/decisions.md S3-3 B6 / B7, S3-30 to S3-36; design runs/metal-tfm/step3/d/design_T.md T1.1, T2.5,
T2b (7), T3.2, T8.3 stage 2, T10 round 2, T12): the CPU stage of the lane (3a-P, 3a-T) and the CPU gate of 3a-I. Class N (edit
list step3/main/edit_sites_3a_merged.json, site tests/ts3_cpu.py: its field "function" is this file's registered content).
Written by part 3a-I, label r2c, from the frozen prototypes of record (step3/d/scripts, ST to ST5; the freeze listing
step3/d/freeze_3aD.sha256). CPU only: SKIP_MPS=1 (every python process through runs/metal-tfm/gpulock.py). Nothing of the
pinned suites is edited and no pinned file gains an option or a parts entry (S2B-12 C3).

Parts (--part, comma list; default units,keys,trace,a6v):
  units          the units of ts3_common and ts3_verdict (T8.3 stage 2; T10 round 2):
                 cell_dicts   T1.1's S3_GRID / S3_LIMITS equal B2's cell dicts (step3/d/scripts/R1/b2_common.py cell_dict) of
                              the same label field by field, lim_H256 / lim_dh1024 / lim_C4096 (and their RMS twins) part E's
                              (step3/d/scripts/E/e_common.py cell_dict_e) and tests/t15_metal_fwd.py :275, :294-299, :303's
                              configurations, the structural values design_K.md K7's (:309-314), and t15_common's GRID,
                              RMS_GRID and cases() unchanged objects after the import of ts3_common (a fresh copy compared);
                 b7_tracked   ts3_common.b7_tracked equal to reference.mm_site bit for bit, its mask all true, b7_site of
                              mm_site's own output 0 mismatches (deterministic inputs, T4 (j));
                 reading      the reading units of T2b (7): step3/d/scripts/fix5/units_reading.py's units on made-up records
                              against ts3_verdict (88 closed units true; 91 open forms each caught; U46 on ts3_common's own
                              functions and literals), as copied below with the named changes listed there;
                 expect       the expectation units of T2.5: step3/d/scripts/fix3/units_expect.py's units against ts3_common
                              (9 true; 8 open forms caught), copied below with its named changes;
                 literals     the sha256 of the registered literals of ts3_common recomputed: today's paths 128822b5...,
                              the registered Tuning fields 2794d9d2..., the override table 5230d149...;
                 fields_of    ts3_common.fields_of (the only writer of plan_expect.fields) on the Tuning of every registered
                              key (validate_lane.py V11's Tuning: make_tuning over the key's registered override dict; T17
                              Tuning.default_for on the model's block shape) equal to the registered fields: 5,191 of 5,191;
                 overrides    the override comparison's own unit (decisions.md S3-35 (1), S3-36 (10); counted apart from the
                              reading units): records written by ts3_common's helpers read true; the open forms of T2.5 (a
                              */kernel RMS control run with wgrad.mode mm; a block mutant run without its debug.mutation; a
                              twin run without nan_fill; an fpfast record run without fp_contract fast) and the fail-closed
                              forms (no overrides_fn; a key without a registered dict; plan_expect without "overrides") false;
                 pe_changes   path_expect_ok's three named changes (design_T.md T10 round 2; S3-36 (10) (a)): a fields and an
                              overrides difference each recorded and the next record read; a key failure recorded, not raised;
                              a missing overrides_fn failing; all failing closed;
  keys           the expectation-table and key check, step3/d/scripts/fix5/keys_check.py's form (T8.3 stage 2; T2.5): every
                 record of every kind (the drivers' registered lists and B6's plan as run) mapped by today_key to exactly
                 one row of today's paths, none missing, none extra, the five no-op rows inside the registered set (5,191);
                 each record's own override dict without the block fields among the row's dry-run sources;
  trace          the trace check of T12, step3/d/scripts/fix5/trace_check.py's form on --keys (keys_f4.json; in the lane
                 expect_3.json in enum_keys' form): path_expect_ok bound by path_expect_binding to ts3_common's functions
                 and literals (its binding block), with the override comparison bound to ts3_verdict.OVERRIDES_FN;
  a6v            step 2b's cpu part a6v (tests/t2b_rms_cpu.py part_a6v), run unchanged (T8.4 a6_rms_validate_ok);
  b6predict      the lane's B6 predictor (design_T.md T3.2): a copy of step3/d/scripts/R1/b6_predict.py's per-draw code on
                 the lane's draws (B6's plan as run, ts3_fwd.B6_PLAN / ts3_bwd.B6_PLAN; each (suite, cell, group) drawn at
                 its records' position as the driver draws it), every row with "key" = ts3_verdict.b6_row_key(row),
                 "block_arm" and "inputs_sha256" (ts3_common.inputs_sha256); --out is the FILE (deterministic: two runs equal
                 byte for byte); needs the lane's base; NOT run in 3a-I (no draw), --dry lists the planned rows;
  a6predict_rms  step 2b's RMS predictor (t2b_rms_cpu.py part_a6predict, :995-1063, run unchanged) on the plan of
                 a6_plan_rms (a copy of t2b_rms_cpu.a6_plan :966-978 on ts3_fwd / ts3_bwd mutation_plan: rd4096 and rd4096b
                 at their step-3 slots; its must-catch rows carry the step-3 cell label); --out is the FILE (deterministic);
                 needs the lane's base; NOT run in 3a-I (no draw), --dry lists the planned items.
The copies (each block below names its prototype, its lines and every named change; 3a-I registers each block's diff against
its prototype under runs/metal-tfm/step3/i/r2c/verbatim): READING (units_reading.py :35-1213, its main() :1222-1236 as
reading_units_run), EXPECT (units_expect.py :21-138 and :172-173, its main() loop :147-165 as expect_units_run), KEYS
(keys_check.py :63-223 as keys_check_run), TRACE (trace_check.py :52-532 as trace_check_run), B6 (b6_predict.py :31-49
verbatim, its per-draw code :87-200 as b6predict_run). The adaptation of decisions.md S3-36 (10) ("A-1", made by 3a-I r2a in
its dated copies of units_reading.py and trace_check.py, carried here unchanged): every record that reaches path_expect_ok
carries plan_expect.overrides; every call of path_expect_ok and lane_criteria passes overrides_fn by keyword
(ts3_verdict.OVERRIDES_FN where the records carry registered keys; a stub returning the record's own dict where the keys are
made up); the three open forms that replace path_expect_ok take the parameter overrides_fn=None, unused.
Registered inputs (frozen evidence under Wizard/tmp/step3/d; each file's sha256 is checked against the registered value when
the default path is used, and recorded in the output when another file is given): --keys keys_f4.json (230eae8c...),
--paths-table today_paths_unedited_f3.json (e08ed9c6...), --tables t_tables_f1r2.json (e63135cd...), --b6-rows b6_rows.jsonl
(2e97cdcf...). Since 2026-12-04 these defaults and the prototypes' scripts are found through WIZARD_ROOT; without it, part
units, a predictor run with a base and a run that relies on a default input are refused (argparse, exit 2).
Seeds (design_T.md T1.3): b6predict and a6predict_rms take the block's base as --ci0 N (step 2b's form) or from the block's
census record (--census-record REC --census-sha SHA --block pilot|lane: ts3_fwd.census_base); never printed or written. The
other parts draw nothing (deterministic inputs only, T4 (j)) and take no base.
Output roots (work-order rule 5; decisions.md S2B-38): --out DIR (FILE for a predictor); t15_common.OUT and the t16_common fit
root are set under its directory (t2b_rms_fwd.set_roots) before any part runs; --out may not lie inside the repository, nor,
for a predictor run (its file holds seeds), under runs/metal-tfm; a predictor never overwrites an existing file.
Exit and error convention (step2b design_T.md T2.4 (j)): main() writes its output and returns 0 whatever the verdicts and prints
"wrote <path> ..."; an exception that escapes main() prints its traceback and exits 2 (t2b_rms_fwd.entry); an argument refusal
exits through argparse with 2; a part's exception is caught into {"ok": False, "error", "tb"} and printed.
Usage: ts3_cpu.py --out DIR [--part units,keys,trace,a6v] [--keys F] [--paths-table F] [--tables F] [--b6-rows F] [--tag T]
       ts3_cpu.py --part b6predict|a6predict_rms --out FILE (--ci0 N | --census-record REC --census-sha SHA --block NAME)
                  [--cells c1,c2] [--groups g1,g2]
       ts3_cpu.py --part b6predict|a6predict_rms --dry --out FILE"""

import argparse
import ast
import collections
import copy
import hashlib
import importlib.util
import json
import os
import struct
import sys
import time
import traceback
import types

sys.dont_write_bytecode = True     # the prototypes' modules imported read-only below (cell_dicts) write no bytecode
import torch  # noqa: E402

import t15_common as TC  # noqa: E402
import t15_api as API  # noqa: E402
import t16_common as GC  # noqa: E402
import t15_metal_fwd as FW  # noqa: E402
import t16_metal_bwd as BW  # noqa: E402
import t2b_rms_fwd as F2  # noqa: E402
import t2b_rms_bwd as B2b  # noqa: E402
import t2b_rms_cpu as C2b  # noqa: E402
import ts3_common as S3  # noqa: E402
import ts3_verdict as RD  # noqa: E402  (the reading code of record; the prototypes' name for it)
import ts3_fwd as F3  # noqa: E402
import ts3_bwd as B3  # noqa: E402

sys.path.insert(0, os.path.join(TC.ROOT, "python"))
import nnx_tfm as nt  # noqa: E402
import nnx_tfm.metal as MT  # noqa: E402
from nnx_tfm.metal import config as CF, gen as G  # noqa: E402

torch.set_num_threads(4)
R = TC.load_reference()
# The prototypes' module names (3a-I r2c, named change I-1 of every block below): expect_rules (ER), lane_arms (LA) and
# t_tables (TT) are copied VERBATIM into ts3_common (its sections (3), (4), (6); its named changes LA-1 and TT-1);
# ts3_reading (RD) is ts3_verdict (imported above).
ER = LA = TT = S3

PT = FW.PT                          # common/tests/lib/portable.py: the Wizard switch (WIZARD_ROOT only)
# The registered inputs and the prototypes' scripts are records of the Wizard project: paths relative to WIZARD_ROOT, resolved
# when used (wizard_path / PT.need), never at import; without WIZARD_ROOT main() refuses what needs them (check_args).
REG_KEYS = ("tmp/step3/d/fix4/val/keys_f4.json",
            "230eae8cfc67008a8a328a6eaab4b523be1b299db41fe073e294fdad577730df")
REG_PATHS_TABLE = ("tmp/step3/d/fix3/val/today_paths_unedited_f3.json",
                   "e08ed9c602db41c58b1fdebe877ec8e230e0746c524311894266fd19df5c8197")
REG_TABLES = ("tmp/step3/d/fix1/tables/t_tables_f1r2.json",
              "e63135cdf5cfc5e344dc4b7c38028bcf412750ba5b97382843e6b403fa1d8c63")
REG_B6_ROWS = ("tmp/step3/d/R1/b6run/b6_rows.jsonl",
               "2e97cdcf13e033c468e3c1e59d656821c82530cbe5b33f7b86e0c0aa9f6c144d")
R1_SCRIPTS = "runs/metal-tfm/step3/d/scripts/R1"          # b2_common.py (B2's cell dicts), read only
E_SCRIPTS = "runs/metal-tfm/step3/d/scripts/E"            # e_common.py (part E's E4 cell dicts), read only


def wizard_path(rel):
    """$WIZARD_ROOT/<rel> as an absolute path, or None when WIZARD_ROOT is not set."""
    w = PT.wizard_root()
    return os.path.join(w, rel) if w else None


PARTS = ("units", "keys", "trace", "a6v", "b6predict", "a6predict_rms")
DEFAULT_PARTS = ("units", "keys", "trace", "a6v")
PREDICTORS = ("b6predict", "a6predict_rms")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_record(path, reg):
    """(path, sha256, equal to the registered input) of an input file; the registered default must be equal."""
    sha = sha_file(path)
    reg_path = wizard_path(reg[0])
    same = reg_path is not None and os.path.realpath(path) == os.path.realpath(reg_path)
    if same and sha != reg[1]:
        raise RuntimeError(f"registered input {path} has sha256 {sha}, registered {reg[1]}")
    return {"path": os.path.realpath(path), "sha256": sha, "registered_default": same, "registered_sha256": sha == reg[1]}


def canon(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"))


# ================================================================ units of ts3_common (3a-I r2c; no prototype but where named)
K7_CELLS = {   # design_K.md K7 (:309-314): d, H, dh, h, ffn, (B, C, K); eps 1e-5 unless said (ld4096b 1e-3)
    "ld4096": (4096, 1, 64, 64, "relu", (2, 3, 1), 1e-5), "ld4096b": (4096, 1, 64, 64, "relu", (2, 3, 1), 1e-3),
    "lhid": (64, 4, 16, 3100, "qswiglu", (3, 5, 2), 1e-5), "lhead": (64, 97, 32, 64, "relu", (3, 5, 2), 1e-5),
    "bo1": (40, 3, 12, 90, "relu", (3, 5, 2), 1e-5), "bo2": (40, 3, 12, 90, "qswiglu", (3, 5, 2), 1e-5)}
K7_LIMITS = {  # design_K.md K7 (:315): the limit shapes (B 2, C 3, K 1)
    "lim_d4096": (4096, 1, 64, 64), "lim_h65536": (64, 1, 64, 65536), "lim_Hdh16384": (64, 16, 1024, 64)}
T15F_BASE = dict(d=64, H=1, dh=64, h=64, ffn="relu", attn_bias=True, ffn_bias=True, eps=1e-5)   # t15_metal_fwd.py :275
T15F_AT = {    # t15_metal_fwd.py :294-299 (the at-limit loop, run 2, 3, 1; H 256 with dh 64) and :303 (C 4096, run 1, 4096, 0)
    "lim_H256": (dict(T15F_BASE, H=256, dh=64), (2, 3, 1)), "lim_dh1024": (dict(T15F_BASE, dh=1024), (2, 3, 1)),
    "lim_C4096": (dict(T15F_BASE), (1, 4096, 0))}
CELL_KEYS_CMP = ("d", "H", "dh", "h", "ffn", "eps", "attn_bias", "ffn_bias", "norm", "norm_bias", "CK", "Bs", "kv_only",
                 "lanes", "name")


def _load_readonly(name, path, extra_path=None):
    """A prototype module of step3/d/scripts imported read only (no bytecode written; its folder put on sys.path only for its
    own imports and removed again)."""
    saved = list(sys.path)
    sys.path[:0] = [os.path.dirname(path)] + list(extra_path or [])
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved               # the module's own sys.path changes (e_common :38) are undone too


def _strip(g, drop):
    return {k: v for k, v in g.items() if k not in drop}


def unit_cell_dicts():
    """design_T.md T1.1's unit (T10 round 2): each S3_GRID / S3_LIMITS dict equals b2_common.cell_dict's of the same label
    field by field (lim_H256, lim_dh1024, lim_C4096 and their RMS twins: e_common.cell_dict_e's, and t15_metal_fwd :275,
    :294-299, :303's configurations); the structural values equal design_K.md K7's; t15_common's GRID, RMS_GRID and cases()
    are unchanged objects after ts3_common's import (compared with a fresh copy of t15_common)."""
    r1, e = PT.need(R1_SCRIPTS), PT.need(E_SCRIPTS)              # WizardError naming a missing folder
    B2C = _load_readonly("b2_common_ro", r1 + "/b2_common.py")
    EC = _load_readonly("e_common_ro", e + "/e_common.py", [r1])
    rows, prob = [], []
    cells = [(g, tuple(run)) for g, run, _k in S3.S3_GRID] + [(g, tuple(run)) for g, run in S3.S3_LIMITS]
    for g, run in cells:
        lab = g["s3_label"]
        mine = _strip(g, ("s3_label",))
        if lab in B2C.CELL_LABELS:
            ref, B, C, K = B2C.cell_dict(TC, lab)
            src = "b2_common.cell_dict"
        elif lab in EC.E4_LABELS:
            ref, B, C, K = EC.cell_dict_e(TC, lab)
            src = "e_common.cell_dict_e"
        else:
            rows.append({"cell": lab, "source": None, "equal": False})
            prob.append(f"{lab}: no reference cell dict")
            continue
        ref = _strip(ref, ("b2_label",))
        diff = sorted(k for k in set(mine) | set(ref) if mine.get(k, "<absent>") != ref.get(k, "<absent>"))
        eq = not diff and tuple(run) == (B, C, K)
        row = {"cell": lab, "source": src, "equal": eq, "fields_differing": diff, "run": list(run)}
        base = lab.split("@")[0]
        if base in T15F_AT:
            cfg, frun = T15F_AT[base]
            d15 = sorted(k for k in cfg if g.get(k) != cfg[k])
            row["t15f_equal"] = not d15 and tuple(run) == frun
            row["t15f_fields_differing"] = d15
            eq = eq and row["t15f_equal"]
        if base in K7_CELLS:
            d, H, dh, h, ffn, krun, eps = K7_CELLS[base]
            row["k7_equal"] = (g["d"], g["H"], g["dh"], g["h"], g["ffn"], tuple(run), g["eps"]) == (d, H, dh, h, ffn, krun, eps)
            eq = eq and row["k7_equal"]
        if base in K7_LIMITS:
            row["k7_equal"] = (g["d"], g["H"], g["dh"], g["h"], tuple(run)) == (*K7_LIMITS[base], (2, 3, 1))
            eq = eq and row["k7_equal"]
        row["ok"] = bool(eq)
        rows.append(row)
        if not eq:
            prob.append(f"{lab}: differs ({diff}, t15f {row.get('t15f_fields_differing')}, k7 {row.get('k7_equal')})")
    fresh = _load_readonly("t15_common_fresh", TC.__file__)
    objs = {"GRID": (TC.GRID, fresh.GRID), "RMS_GRID": (TC.RMS_GRID, fresh.RMS_GRID), "cases()": (TC.cases(), fresh.cases())}
    unchanged = {k: canon(json.loads(json.dumps(a, default=str))) == canon(json.loads(json.dumps(b, default=str)))
                 for k, (a, b) in objs.items()}
    if not all(unchanged.values()):
        prob.append(f"t15_common objects changed: {unchanged}")
    n_k7 = sum(1 for r in rows if "k7_equal" in r)
    n_e4 = sum(1 for r in rows if r.get("source") == "e_common.cell_dict_e")
    return {"ok": not prob and len(rows) == len(cells) == 23 and n_e4 == 5, "rows": rows, "n_cells": len(rows),
            "n_from_b2": sum(1 for r in rows if r.get("source") == "b2_common.cell_dict"), "n_from_e4": n_e4,
            "n_k7_checked": n_k7, "t15_common_unchanged": unchanged, "problems": prob}


def unit_b7_tracked():
    """b7_tracked equal to reference.mm_site bit for bit on deterministic inputs (several (K, b), with and without a start
    value), its mask all true; b7_site of mm_site's own output 0 mismatches (3a-I r2a's check_r2a.py (C), unchanged cases)."""
    cases, bad = [], []
    for (Rr, K, O_, b, with_start) in ((5, 40, 24, 0, True), (5, 40, 24, 8, True), (5, 40, 24, 16, False), (5, 40, 24, 64, True),
                                       (6, 90, 16, 16, True), (6, 90, 16, 8, False), (4, 180, 12, 64, True), (3, 3100, 8, 64, False),
                                       (3, 4096, 8, 64, True), (2, 6200, 8, 64, False)):
        a_ = S3.det_tensor((Rr, K), 1, -(((K - 1).bit_length()) // 2))
        wt = S3.det_tensor((K, O_), 3, -(((K - 1).bit_length()) // 2))
        st = S3.det_tensor((O_,), 5, -3) if with_start else None
        S, mask = S3.b7_tracked(a_, wt, st, b)
        ref_ = R.mm_site(a_, wt, st, b)
        entry, wrong = S3.b7_site(ref_, a_, wt, st, b, forms=tuple(f for f in S3.TEETH_FORMS if S3.teeth("qkv", K, b)[f]))
        eq = S3.bits_equal(S, ref_)
        cases.append({"R": Rr, "K": K, "O": O_, "b": b, "start": with_start, "bits_equal": eq, "mask_all": bool(mask.all()),
                      "b7_entry": entry, "wrong": wrong})
        if not eq or not bool(mask.all()) or entry[2] != 0:
            bad.append([Rr, K, b, with_start])
    return {"ok": not bad and len(cases) == 10, "cases": cases, "bad": bad}


def unit_literals():
    """The registered literals of ts3_common: their tables rebuilt and hashed again (ts3_common checks them at import)."""
    got = {"today_paths": S3._sha_canon(S3._rebuilt_today_paths()), "today_fields": S3._sha_canon(S3._rebuilt_today_fields()),
           "overrides": S3._sha_canon(S3._rebuilt_overrides())}
    reg = {"today_paths": "128822b5a268d36126ed7a5c6a27b28826669926a702911839f4c7e42118af9f",
           "today_fields": "2794d9d24df0778937843cceb5e8b089d8630bffae6eeb87ea42c82e6600184c",
           "overrides": "5230d149068b585b158cd9c3a440c31f1372422bda4a0c3bab0c1c43e5436deb"}
    n = {"today_paths": len(S3.TODAY_PATHS), "today_fields": len(S3.TODAY_FIELDS), "overrides": len(S3.OVERRIDE_KEYS),
         "field_forms": len(S3.TODAY_FIELD_FORMS), "override_forms": len(S3.OVERRIDE_FORMS)}
    ok = got == reg and n["today_paths"] == n["today_fields"] == 632 and n["overrides"] == 5191 and n["field_forms"] == 11 \
        and n["override_forms"] == 137 and (S3.TODAY_PATHS_SHA256, S3.TODAY_FIELDS_SHA256, S3.OVERRIDES_SHA256) == \
        (reg["today_paths"], reg["today_fields"], reg["overrides"])
    return {"ok": ok, "sha256": got, "registered": reg, "counts": n}


_LT = None
_SHAPES = {}


def shape_run_of_key(key):
    """validate_lane.py's shapes (V9 / V11): the cell's BlockShape and RunShape; T17 the model's block shape at T17_RUN;
    RefCheck lhid at RC_RUN (3a-I r2a's check_r2a.py shape_run)."""
    global _LT
    if _LT is None:
        _LT = {n: (fl, norm, run, kind) for n, fl, norm, run, kind in S3.lane_table()}
    suite, part, cell, group, arm, last = key
    fl, norm, (B, C_, K), kind = _LT[cell]
    if suite == "RC":
        B, C_, K = S3.RC_RUN
    if suite == "T17":
        B, C_, K = S3.T17_RUN
    run = CF.RunShape(B=B, C=C_, K=K, kv_only=False)
    sk = (cell, suite == "T17")
    if sk not in _SHAPES:
        if suite == "T17":
            if norm.startswith("rmsnorm"):
                g = TC._rc("lhid", fl["d"], fl["H"], fl["dh"], fl["h"], fl["ffn"], True, True, fl["eps"], False, [(C_, K)], [B])
                _SHAPES[sk] = CF.BlockShape.from_model(nt.TfmModel(TC.model_cfg(g, C_, layers=2), norm="rmsnorm",
                                                                   norm_bias=False))
            else:
                g = TC._c("lhid", fl["d"], fl["H"], fl["dh"], fl["h"], fl["ffn"], eps=fl["eps"], CK=[(C_, K)], Bs=[B])
                _SHAPES[sk] = CF.BlockShape.from_model(nt.TfmModel(TC.model_cfg(g, C_, layers=2)))
        else:
            _SHAPES[sk] = CF.BlockShape(**dict(fl, attn_bias=True, ffn_bias=True), **S3.NORMS[norm])
    return _SHAPES[sk], run


def tuning_of_key(key, ov):
    shape, run = shape_run_of_key(key)
    if key[0] == "T17":
        return MT.Tuning.default_for(shape, run), shape, run
    return FW.make_tuning(MT, shape, run, dict(ov)), shape, run


def registered_keys(keys_path):
    return [list(r["key"]) for r in json.load(open(keys_path))["rows"]]


def unit_fields_of(keys):
    """ts3_common.fields_of on the Tuning of every key (V11's form) equal, as canonical JSON, to the registered fields of its
    row (TODAY_FIELD_LOOKUP at today_key): 5,191 of 5,191 (design_T.md T10 round 2; S3-35, cV5-m4)."""
    n, bad, err = 0, [], []
    for k in keys:
        try:
            tun, _s, _r = tuning_of_key(k, S3.overrides_of_key(k))
            rec = {"suite": k[0], "cell": k[2], "arm": k[4]}
            reg = S3.TODAY_FIELD_LOOKUP.get(S3.today_key(rec, S3.CELL_NORMS, S3.CELL_RUNS))
            if reg is not None and canon(S3.fields_of(tun)) == canon(reg):
                n += 1
            else:
                bad.append(k)
        except Exception as ex:  # noqa: BLE001
            err.append([k, repr(ex)[:200]])
    return {"ok": n == len(keys) == RD.REGISTERED_COUNTS["keys"] and not err, "n_keys": len(keys), "n_equal": n,
            "n_differ": len(bad), "differ": bad[:10], "n_errors": len(err), "errors": err[:5]}


def write_record(k, ov):
    """A record as the drivers write it with ts3_common's helpers (record_base; plan_facts on the record's Tuning;
    plan_expect_of with the override dict run); the outcome fields left out (path_expect_ok reads key, path_check and
    plan_expect only). JSON round-tripped."""
    r = S3.record_base(k)
    tun, shape, run = tuning_of_key(k, ov)
    facts, why = S3.plan_facts(CF, G, shape, run, tun)
    if facts is None:
        raise RuntimeError(f"{k}: plan_facts {why}")
    r["plan_expect"], r["path_check"] = S3.plan_expect_of(r, tun, ov, facts)
    return json.loads(json.dumps(r))


def _override_selection(keys):
    by = collections.defaultdict(list)
    for k in keys:
        by[RD.registered_kind(k)].append(k)
    sel = []
    for kind in sorted(by):
        for k in (by[kind][0], by[kind][-1]):
            if k not in sel:
                sel.append(k)
    for k in keys:
        if (k[0] in ("T17", "RC") or RD.registered_kind(k) == "mutation_noop") and k not in sel:
            sel.append(k)
    return sel


def unit_overrides(keys):
    """The override comparison's own unit (decisions.md S3-35 (1), S3-36 (10); counted apart from the reading units; 3a-I r2a's
    check_r2a.py (B), the same records and forms). True: records written by ts3_common's helpers with their registered
    override dicts read true by path_expect_ok with the bound KEY_FN, EXPECT_FN, FIELDS_FN and OVERRIDES_FN. Open forms
    (design_T.md T2.5; each false, and each TRUE when the comparison is fed the record's own dict, so the gap is real): O1 a
    */kernel RMS control run with wgrad.mode mm; O2 a block mutant run without its debug.mutation; O3 a twin run without
    nan_fill; O4 an fpfast record run without fp_contract fast. Fail-closed forms: O5 no overrides_fn; O6 a key without a
    registered dict; O7 plan_expect without "overrides". Every key of the registered set has exactly one registered dict."""
    P = RD.path_expect_ok
    B = (RD.KEY_FN, RD.EXPECT_FN, RD.FIELDS_FN)
    one = sum(1 for k in keys if S3.overrides_of_key(k) is not None)
    every_key_one = one == len(keys) == len(S3.OVERRIDE_KEYS) and len({tuple(k) for k in keys}) == len(keys) and \
        {tuple(k) for k in keys} == set(S3.OVERRIDE_LOOKUP)
    sel = _override_selection(keys)
    k_o1 = ["T16", "mutation_rms", "rd4096b", "gauss/w1", "default/kernel", "control"]
    k_o2 = next(k for k in keys if k[1] == "mutation_blk" and k[5] == "blk_none")
    k_o3 = ["T16", "grid", "lhid", "gauss/w1", "default+nan_fill", 0]
    k_o4 = ["T16", "grid", "rd4096", "gauss/w1", "fpfast", 0]
    for k in (k_o1, k_o2, k_o3, k_o4):
        if k not in keys:
            raise RuntimeError(f"open-form key {k} is not registered")
        if k not in sel:
            sel.append(k)
    true_recs = [write_record(k, S3.overrides_of_key(k)) for k in sel]
    kinds = sorted({RD.registered_kind(r["key"]) for r in true_recs})
    t_ok, t_prob = P(true_recs, len(true_recs), *B, overrides_fn=RD.OVERRIDES_FN)

    def own(rec):
        return lambda key: copy.deepcopy(rec["plan_expect"]["overrides"])

    def open_form(k, mutate):
        ov = S3.overrides_of_key(k)
        mutate(ov)
        r = write_record(k, ov)
        closed = P([r], 1, *B, overrides_fn=RD.OVERRIDES_FN)
        gap = P([r], 1, *B, overrides_fn=own(r))
        return {"key": k, "overrides_run": r["plan_expect"]["overrides"], "registered": S3.overrides_of_key(k),
                "read_false": closed[0] is False, "problems": closed[1][:3], "true_without_the_comparison": gap[0] is True}
    forms = {"O1_kernel_control_run_with_mm": open_form(k_o1, lambda ov: ov.update({"wgrad.mode": "mm"})),
             "O2_mutant_without_debug_mutation": open_form(k_o2, lambda ov: ov.pop("debug.mutation")),
             "O3_twin_without_nan_fill": open_form(k_o3, lambda ov: ov.pop("debug.nan_fill")),
             "O4_fpfast_without_fp_contract_fast": open_form(k_o4, lambda ov: ov.pop("fp_contract"))}
    r1 = true_recs[0]
    r_noov = copy.deepcopy(r1)
    r_noov["plan_expect"].pop("overrides")
    closed_forms = {"O5_no_overrides_fn": P([r1], 1, *B)[0] is False,
                    "O6_key_without_registered_dict": P([r1], 1, *B, overrides_fn=lambda key: None)[0] is False,
                    "O7_plan_expect_without_overrides": P([r_noov], 1, *B, overrides_fn=RD.OVERRIDES_FN)[0] is False}
    ok = t_ok is True and len(kinds) == 11 and every_key_one and all(
        f["read_false"] and f["true_without_the_comparison"] for f in forms.values()) and all(closed_forms.values())
    return {"ok": ok, "n_keys": len(keys), "n_keys_with_one_registered_dict": one, "every_key_exactly_one": every_key_one,
            "n_true_records": len(true_recs), "kinds": kinds, "true_reads_true": t_ok is True, "true_problems": t_prob[:5],
            "open_forms": forms, "fail_closed_forms": closed_forms}, true_recs


def unit_pe_changes(true_recs):
    """path_expect_ok's three named changes (design_T.md T10 round 2; decisions.md S3-35, S3-36 (10) (a)), on records written
    by ts3_common's helpers: (V-2) a fields difference and an overrides difference are each recorded and the NEXT record is
    read (a later record's own defect is recorded too); (V-3) a key_fn that raises is recorded as a key failure, never
    raised; (V-1) a missing overrides_fn fails; every form fails closed while the unchanged records read true."""
    P = RD.path_expect_ok
    B = (RD.KEY_FN, RD.EXPECT_FN, RD.FIELDS_FN)
    OV = RD.OVERRIDES_FN
    a_, b_, c_ = (copy.deepcopy(true_recs[i]) for i in range(3))
    a_["plan_expect"]["fields"] = dict(a_["plan_expect"]["fields"], mm_block="x-not-registered")
    b_["plan_expect"]["overrides"] = dict(b_["plan_expect"]["overrides"], **{"x.not.registered": True})
    c_["path_check"] = ["a later record's own difference"]
    ok3, prob3 = P([a_, b_, c_], 3, *B, overrides_fn=OV)
    ka, kb, kc = (str(r["key"]) for r in (a_, b_, c_))
    rec_fields = any(p_.startswith(ka) and "Tuning fields differ" in p_ for p_ in prob3)
    rec_ovr = any(p_.startswith(kb) and "overrides differ" in p_ for p_ in prob3)
    rec_next = any(p_.startswith(kc) and "path_check" in p_ for p_ in prob3)

    def raising_key_fn(r):
        raise ValueError("a key failure")
    raised, prob_k, okk = None, [], None
    try:
        okk, prob_k = P([copy.deepcopy(true_recs[0])], 1, raising_key_fn, RD.EXPECT_FN, RD.FIELDS_FN, overrides_fn=OV)
    except Exception as ex:  # noqa: BLE001
        raised = repr(ex)[:200]
    key_recorded = raised is None and okk is False and any("key_fn failed" in p_ for p_ in prob_k)
    no_ov = P([copy.deepcopy(true_recs[0])], 1, *B)
    control = P([copy.deepcopy(r) for r in true_recs[:3]], 3, *B, overrides_fn=OV)
    out = {"V2_fields_difference_recorded": rec_fields, "V2_overrides_difference_recorded": rec_ovr,
           "V2_next_record_read": rec_next, "V2_reads_false": ok3 is False,
           "V3_key_failure_recorded_not_raised": key_recorded, "V3_raised": raised,
           "V1_missing_overrides_fn_fails": no_ov[0] is False and any("no overrides_fn" in p_ for p_ in no_ov[1]),
           "control_true": control[0] is True, "problems_seen": prob3[:6] + prob_k[:2]}
    out["ok"] = all(out[k] is True for k in ("V2_fields_difference_recorded", "V2_overrides_difference_recorded",
                                             "V2_next_record_read", "V2_reads_false", "V3_key_failure_recorded_not_raised",
                                             "V1_missing_overrides_fn_fails", "control_true"))
    return out


# ================================================================ READING: the reading units of T2b (7)
# step3/d/scripts/fix5/units_reading.py :35-1213 (the prototype of record), VERBATIM but these named changes:
#   I-1   its header and imports (:1-34) are this file's: RD is ts3_verdict, ER and LA are ts3_common (above);
#   A-1   decisions.md S3-36 (10) (a), (b), (c): 3a-I r2a's adaptation of its dated copy, carried unchanged (the lines tagged
#         "3a-I r2a A-1");
#   UR-1  :1000-1005: the imports of expect_rules and lane_arms and the table paths are gone (ER and LA above; the tables
#         are ts3_common's literals, UR-2); KEYS_F4 is the --keys file, set by part_units;
#   UR-2  registered_tables() :1012-1014: the lookups of today's paths and of the registered Tuning fields are ts3_common's
#         literals (TODAY_PATH_LOOKUP, TODAY_FIELD_LOOKUP), JSON round-tripped as the prototype's JSON reads give them;
#   UR-3  its main() (:1216-1241) is reading_units_run() below: :1222-1236 without the argument, the output guard and the
#         file write (the result is returned).
INF = float("inf")


def ent(ok=True, einf=0.1, boundinf=1.0, e2=0.1, bound2=1.0, reasons=None, e2e=None):
    m = {"ok": ok, "einf": einf, "boundinf": boundinf, "e2": e2, "bound2": bound2, "reasons": list(reasons or [])}
    m["e2e"] = e2e if e2e is not None else {"ok": True, "einf": 0.1, "boundinf": 1.0, "reasons": []}
    return m


def grads_entries():
    return {n: ent() for n in ("dx", "dln1_w", "dln1_b", "dw_qkv", "db_qkv", "dw_proj", "db_proj", "dln2_w", "dln2_b", "dw1",
                               "db1", "dw2", "db2", "du", "dxmid", "do", "dqkv")}


def grads_only():
    e = grads_entries()
    for n in RD.INTER:
        del e[n]
    return e


def t15_entry(ok=True, judged=None, report_only=None):
    """T15's form: a first-stage entry, or a later-stage entry with e2e {einf_ratio, n, judged?, report_only?}."""
    m = {"ok": ok, "einf": 0.1 if ok else 2.0, "boundinf": 1.0, "e2": 0.1, "bound2": 1.0, "reasons": [] if ok else ["r15"],
         "local": True}
    e = {"einf_ratio": 0.1, "e2_ratio": 0.1, "n": 600, "single_run": True}
    if judged is not None:
        e["judged"] = judged
    if report_only is not None:
        e["report_only"] = report_only
    m["e2e"] = e
    return m


def t15_entries():
    out = {"y": {"ok": True, "einf": 0.1, "boundinf": 1.0, "e2": 0.1, "bound2": 1.0, "reasons": []},
           "xt1": {"ok": True, "einf": 0.1, "boundinf": 1.0, "e2": 0.1, "bound2": 1.0, "reasons": []}}
    for n in ("qkv", "o", "xmid", "u", "hid"):
        out[n] = t15_entry(judged={"ok": True, "einf": 0.1, "boundinf": 1.0, "reasons": []})
    return out


PART_OF_KIND = {"grid": "grid", "limits": "limits", "limits_ill": "limits_ill", "mutation_control": "mutation_blk",
                "mutation": "mutation_blk", "model": "model"}       # fix4: the record's part (its key's second field)


def rec(cell="rd4096", group="outlier", avail=None, arm="default@f", draw=0, suite="T16", entries=None, fc=None, fr=None,
        ok=None, kind="grid", part=None, mutant=None, **kw):
    e = entries if entries is not None else (grads_entries() if suite == "T16" else t15_entries())
    fc = list(fc or [])
    fr = list(fr or [])
    if avail is None:
        avail = RD.T15_AVAIL if suite == "T15" else (list(RD.INTER) if arm.endswith("@f") else [])
    part = part or PART_OF_KIND[kind]                         # fix4: the key in the registered form (design_T.md T2.7)
    last = draw
    if kind in ("mutation", "mutation_control"):
        last = mutant or ("control" if kind == "mutation_control" else "blk_drop_one")
    r = {"suite": suite, "kind": kind, "part": part, "cell": cell, "group": group, "arm": arm, "draw": draw, "avail": avail,
         "entries": e, "fails_compare": fc, "fails_record": fr, "key": [suite, part, cell, group, arm, last], "path_check": []}
    if kind in ("mutation", "mutation_control"):
        r["mutant"] = last
    props = RD.arm_props(suite, arm) or (False, False, False)
    if suite == "T15":
        r["infer_bit_equal_train"] = True
        if cell in RD.GATED_CELLS:
            r["gate_bits"] = {"mismatches": 0, "elements": 64}
    if props[0]:
        r["unwritten"] = {}
    if props[1]:
        r["functional_vs_autograd_bits_differ"] = []
    if props[2]:
        r["gate_check"] = {"mismatches": 0, "n": 64, "u_bwd_equals_saved": True}
    r["info"] = RD.registered_info(r)                       # fix2: the registered value (a unit may override it)
    r.update(kw)
    items, failing, malformed, where = RD.entry_items(e, suite)
    r["ok"] = (not fc and not fr and not failing and not malformed) if ok is None else ok
    return r


def failing_dln2(reasons=("r_bound",), **kw):
    e = grads_entries()
    kw = dict({"einf": 2.0, "boundinf": 1.0}, **kw)
    e["dln2_w"] = ent(ok=False, reasons=list(reasons), **kw)
    return e


def units(R):
    u = {}
    u["U1_ok_record"] = R.classify(rec())[0] == "ok"
    u["U2_part_T_info"] = R.classify(rec(entries=failing_dln2(), fc=["dln2_w", "r_bound"]))[0] == "information:part_T"
    u["U2b_recipe_autograd_stop"] = R.classify(rec(arm="default", entries=failing_dln2(),
                                                   fc=["dln2_w", "r_bound"]))[0] == "STOP"
    u["U2c_other_cell_stop"] = R.classify(rec(cell="lhid", entries=failing_dln2(), fc=["dln2_w", "r_bound"]))[0] == "STOP"
    e = grads_only()
    e["dw1"] = ent(ok=False, einf=2.0, reasons=["rb"])
    u["U2d_status_stop_info"] = R.classify(rec(cell="rd4096b", arm="tiled", entries=e,
                                               fc=["dw1", "rb"]))[0] == "information:status_stop"
    u["U3_reason_multiset"] = R.classify(rec(entries=failing_dln2(("r1",)), fc=["dln2_w", "r1", "r1"]))[0] == "STOP"
    u["U4_nonfinite_bound_stop"] = R.classify(rec(entries=failing_dln2(boundinf=INF), fc=["dln2_w", "r_bound"]))[0] == "STOP"
    u["U4b_unjudged_stop"] = R.classify(rec(entries=failing_dln2(("unjudged:bound_nonfinite",)),
                                            fc=["dln2_w", "unjudged:bound_nonfinite"]))[0] == "STOP"
    e = grads_entries()
    e["dln2_w"] = ent(e2e={"ok": False, "einf": 2.0, "boundinf": 1.0, "reasons": ["re"]})
    u["U5_e2e_twin_judged"] = R.classify(rec(entries=e, fc=["e2e:dln2_w", "re"]))[0] == "STOP"
    regs = [["T16", "grid", "rd4096", "outlier", a, d] for a in ("default", "tiled") for d in range(2)]
    recs = [rec(arm=a, draw=d) for a in ("default", "tiled") for d in range(2)]
    u["U6_missing_record"] = R.completeness(recs[:-1], regs)[0] is False and R.completeness(recs, regs)[0] is True
    u["U7_duplicate_record"] = R.completeness(recs + [copy.deepcopy(recs[0])], regs)[0] is False
    u["U7b_extra_record"] = R.completeness(recs + [rec(arm="mm")], regs)[0] is False
    e1 = grads_only()
    e2 = grads_only()
    del e2["dw1"]
    u["U8_entry_one_arm_only"] = R.entry_sets_equal([rec(arm="default", entries=e1), rec(arm="tiled", entries=e2)])[0] is False
    e = grads_entries()
    e["dx"] = ent(ok=False, boundinf=INF, reasons=["unjudged:bound_nonfinite"])
    u["U9_unjudged_not_caught"] = R.caught(rec(entries=e, fc=["dx", "unjudged:bound_nonfinite"], kind="mutation")) is False
    e = grads_entries()
    e["dx"] = ent(ok=False, einf=INF, boundinf=1.0, reasons=["rb"])
    u["U9b_inf_error_caught"] = R.caught(rec(entries=e, fc=["dx", "rb"], kind="mutation")) is True
    u["U10_empty_not_all"] = R.all_nonvacuous([], 0) is False and R.all_nonvacuous([True], 2) is False \
        and R.all_nonvacuous([True, True], 2) is True
    pr = [{"key": ["T15", "m", "c", "g", "a"], "inputs_sha256": "aa"}]
    mr = [{"key": ["T15", "m", "c", "g", "a"], "inputs_sha256": "bb"}]
    u["U11_link_inputs"] = R.must_catch_linked(pr, mr)[0] is False and R.must_catch_linked(
        pr, [dict(mr[0], inputs_sha256="aa")])[0] is True and R.must_catch_linked(pr, mr + mr)[0] is False
    u["U12_acting_from_table"] = R.acting_from_table({("c", "a", "s"): False}, ("c", "a", "s")) is False and \
        R.acting_from_table({}, ("c", "a", "s")) is None
    u["U13_stated_ok_checked"] = R.classify(rec(entries=failing_dln2(), fc=["dln2_w", "r_bound"], ok=True))[0] == "STOP"
    u["U14_status_stop_record_level"] = R.classify(rec(cell="rd4096b", arm="default@f", fr=["unwritten elements"],
                                                       unwritten={"dx": 3}))[0] == "STOP"
    u["U15_empty_entries_stop"] = R.classify(rec(entries={}, fc=[], fr=[], ok=True))[0] == "STOP"
    u["U16_orphan_item"] = R.classify(rec(entries=failing_dln2(), fc=["dln2_w", "r_bound", "unjudged:local:ftz_local:x"]))[0] \
        == "STOP"
    # ---- new units (fix1)
    # U17 (cB-F6): T15 records: ok; a judged e2e failure is STOP with the reason that no information rule applies (the fail
    # items explained); a report-only would_fail is no failure
    e = t15_entries()
    e["u"] = t15_entry(judged={"ok": False, "einf": 2.0, "boundinf": 1.0, "reasons": ["r_e2e"]})
    c17, w17 = R.classify(rec(suite="T15", arm="default", cell="lhid", group="outlier", entries=e, fc=["e2e:u", "r_e2e"]))
    e2 = t15_entries()
    e2["u"] = t15_entry(judged={"ok": True, "einf": 0.1, "boundinf": 1.0, "reasons": []},
                        report_only={"ok": False, "einf": 3.0, "boundinf": 1.0, "reasons": [], "would_fail": True})
    u["U17_t15_judged_e2e"] = R.classify(rec(suite="T15", arm="default", cell="lhid"))[0] == "ok" and c17 == "STOP" and \
        "no information rule" in " ".join(w17) and R.classify(rec(suite="T15", arm="default", cell="lhid",
                                                                   entries=e2))[0] == "ok"
    # U18 (cB-F6): caught on a T15 record failing only through a judged e2e entry; not caught on a report-only would_fail
    u["U18_t15_caught"] = R.caught(rec(suite="T15", arm="default", kind="mutation", entries=e, fc=["e2e:u", "r_e2e"])) is True \
        and R.caught(rec(suite="T15", arm="default", kind="mutation", entries=e2)) is False
    # U19 (cB-F3; S3-30 (1)): the recipe: T15 'T15'; T16 [] '()' (dhid arms included); INTER; ('du',) unknown -> STOP
    u["U19_recipe"] = R.recipe_of(rec(suite="T15", arm="default")) == "T15" and \
        R.recipe_of(rec(arm="dhid", entries=grads_only())) == "()" and R.recipe_of(rec()) == "INTER" and \
        R.classify(rec(arm="dhid", avail=["du"], entries=grads_only()))[0] == "STOP" and \
        R.classify(rec(arm="dhid", entries=grads_only()))[0] == "ok"
    # U20 (cB-F3): entry sets: a T15 pair equal; a dhid / default pair under () equal; a mutation record (pooled entries with
    # ok None) outside the scope
    mut = rec(arm="default", kind="mutation", entries=dict(grads_only(), dx={"note": "pooled runs skipped (stop_on_fail)"}))
    u["U20_entry_set_scope"] = R.entry_sets_equal([rec(suite="T15", arm="default"), rec(suite="T15", arm="tiled")])[0] and \
        R.entry_sets_equal([rec(arm="default", entries=grads_only()), rec(arm="dhid", entries=grads_only()), mut,
                            rec(arm="default", kind="mutation", entries=grads_only())])[0]
    # U21 (cB-F4): the T16 twins: judged by unwritten alone
    tw = {"suite": "T16", "kind": "unwritten_only", "part": "grid", "cell": "lhid", "group": "gauss/w1",
          "arm": "default+nan_fill", "draw": 0, "key": ["T16", "grid", "lhid", "gauss/w1", "default+nan_fill", 0],
          "unwritten": {}, "path_check": [], "ok": True}
    u["U21_twins"] = R.check_unwritten_only(tw)[0] == "ok" and \
        R.check_unwritten_only(dict(tw, unwritten={"dx": 1}, ok=False))[0] == "STOP" and \
        R.check_unwritten_only({k: v for k, v in tw.items() if k != "unwritten"})[0] == "STOP"
    rf = {"suite": "T16", "kind": "run_finite", "part": "limits_run_finite", "cell": "lim_C4096", "group": "gauss/w1",
          "arm": "mm+nan_fill", "draw": 0, "key": ["T16", "limits_run_finite", "lim_C4096", "gauss/w1", "mm+nan_fill", 0],
          "nonfinite": {}, "dx_present": True, "path_check": [], "ok": True}
    u["U22_run_finite"] = R.check_run_finite(rf)[0] == "ok" and R.check_run_finite(dict(rf, nonfinite={"dw1": 2},
                                                                                          ok=False))[0] == "STOP" and \
        R.check_run_finite({k: v for k, v in rf.items() if k != "dx_present"})[0] == "STOP"
    # U23 (cB-F4 (3)): an absent registered record-level field fails closed; the gate checks of the dhid arms (S3-30 (1))
    r_nofun = rec()
    del r_nofun["functional_vs_autograd_bits_differ"]
    r_nogate = rec(arm="dhid", entries=grads_only())
    del r_nogate["gate_check"]
    u["U23_absent_field_stop"] = R.classify(r_nofun)[0] == "STOP" and R.classify(r_nogate)[0] == "STOP" and \
        R.classify(rec(arm="dhid", entries=grads_only(), gate_check={"mismatches": 1, "u_bwd_equals_saved": True}))[0] \
        == "STOP" and R.classify(rec(arm="dhid", entries=grads_only(), gate_check={"mismatches": 0,
                                                                                    "u_bwd_equals_saved": False}))[0] == "STOP" \
        and R.classify(rec(suite="T15", arm="b16", cell="bo2", group="gauss/w1", gate_bits={"mismatches": 2}))[0] == "STOP" \
        and R.classify(rec(arm="nonesuch", entries=grads_only()))[0] == "STOP"
    # U24 (cB-F5): a status-stop record failing a check that judges no ratio makes status_stop_nonratio_ok false
    good = rec(cell="rd4096b", arm="tiled", entries=grads_only())
    bad = rec(cell="rd4096b", arm="tiled", entries=grads_only(), path_check=["bwd_qkv expected tiled"])
    u["U24_status_stop_nonratio"] = R.status_stop_nonratio_ok([good], 1)[0] is True and \
        R.status_stop_nonratio_ok([good, bad], 2)[0] is False and R.status_stop_nonratio_ok([], 1)[0] is False
    # U25 (cB-F4): fixed rows by their registered fields
    fx = {"suite": "T16", "kind": "fixed", "part": "compile", "cell": "bo1", "group": "fixed", "arm": "b16", "draw": 8,
          "key": ["T16", "compile", "bo1", "fixed", "b16", 8],
          "fixed_kind": "compile", "compiled_equals_eager": True, "compared": ["y"], "path_check": [], "ok": True}
    u["U25_fixed_rows"] = R.check_fixed(fx)[0] == "ok" and R.check_fixed(dict(fx, compared=[]))[0] == "STOP" and \
        R.check_fixed(dict(fx, fixed_kind="other"))[0] == "STOP" and \
        R.check_fixed({k: v for k, v in fx.items() if k != "compiled_equals_eager"})[0] == "STOP"
    # U26: a B6 control under its mapped lane arm reads ok; a mutation_control record at a gated cell keeps its record level
    # fix4 (aud4-6): a T16 control on an @f arm in B2b part_mutation's form (no functional_vs_autograd_bits_differ) reads STOP
    ctl_f = rec(kind="mutation_control", arm=RD.B6_ARM[("T16", "auto", "INTER")], group="offset_1e4")
    ctl_b2b = {k: v for k, v in ctl_f.items() if k != "functional_vs_autograd_bits_differ"}
    u["U26_b6_control"] = R.classify(rec(kind="mutation_control", arm=RD.B6_ARM[("T16", "auto", "INTER")]))[0] == "ok" and \
        R.classify(rec(kind="mutation_control", arm=RD.B6_ARM[("T16", "b8", "()")], cell="bo1", group="gauss/w1",
                       entries=grads_only()))[0] == "ok" and R.classify(ctl_f)[0] == "ok" and R.classify(ctl_b2b)[0] == "STOP"
    # ---- new units (fix2; decisions.md S3-31)
    # U27 (S3-31 (1), cB2-M1 (b)): an information-table record failing a check other than B7, the path or the inference bits
    # reads information; one failing B7, the path or the inference bits reads STOP; the info field is the registered value
    e = grads_only()
    e["dw1"] = ent(ok=False, einf=2.0, reasons=["rb"])
    I = "information:info_table"
    c = R.classify
    u["U27_info_table"] = all((
        c(rec(cell="ld4096", group="scores_1e4", arm="default", entries=copy.deepcopy(e), fc=["dw1", "rb"]))[0] == I,
        c(rec(cell="ld4096", group="scores_1e4", arm="dhid", entries=grads_only(),
              gate_check={"mismatches": 3, "u_bwd_equals_saved": True}))[0] == I,
        c(rec(cell="ld4096", group="scores_1e4", arm="mm", entries=grads_only(), unwritten={"dx": 2}))[0] == I,
        c(rec(cell="ld4096", group="scores_1e4", arm="default@f", functional_vs_autograd_bits_differ=["do"]))[0] == I,
        c(rec(cell="rd4096", group="gauss/w1", arm="b0", entries=copy.deepcopy(e), fc=["dw1", "rb"]))[0] == I,
        c(rec(cell="ld4096", group="scores_1e4", arm="default", entries=grads_only(),
              b7={"qkv": [10, 10, 0, 64, 64]}))[0] == I,
        c(rec(cell="ld4096", group="scores_1e4", arm="default", entries=grads_only(),
              path_check=["bwd_qkv expected tiled"]))[0] == "STOP",
        c(rec(cell="ld4096", group="scores_1e4", arm="default", entries=grads_only(),
              b7={"qkv": [10, 10, 1, 64, 64]}))[0] == "STOP",
        c(rec(cell="ld4096", group="scores_1e4", arm="default@f",
              b7={"do": [10, 10, 0, 64, 64], "route": {"inputs_equal": False}}))[0] == "STOP",
        c(rec(cell="ld4096", group="scores_1e4", arm="fpfast", entries=grads_only(),
              b7={"qkv": [10, 10, 4, 64, 64]}))[0] == I,
        c(rec(suite="T15", cell="bo2", group="scores_1e4", arm="b16", infer_bit_equal_train=False))[0] == "STOP",
        c(rec(suite="T15", cell="bo2", group="scores_1e4", arm="b16", gate_bits={"mismatches": 5}))[0] == I,
        c(rec(cell="ld4096", group="outlier", arm="default", info="scores_1e4", entries=copy.deepcopy(e),
              fc=["dw1", "rb"]))[0] == "STOP",
        c(rec(cell="ld4096", group="scores_1e4", arm="default", entries=grads_only(), info=None))[0] == "STOP",
    ))
    # U27b (S3-31 (1)): entry sets are read over judged records only (a b0 record with another set is information)
    e_b0 = grads_only()
    del e_b0["dw1"]
    u["U27b_entry_sets_judged_only"] = R.entry_sets_equal(
        [rec(cell="rd4096", group="gauss/w1", arm="default", entries=grads_only()),
         rec(cell="rd4096", group="gauss/w1", arm="b0", entries=e_b0)])[0] is True
    # U28 (S3-31 (4), cB2-m1): T17 of kind model (avail [], the per-tensor rule dicts, its fails list); t17_ok by classify()
    def t17_rec(cell="lhid", bad=False, extra_fail=None, ok=None):
        rd = {nm: {"ok": True, "einf": 0.1, "boundinf": 1.0, "e2": 0.1, "bound2": 1.0, "n": 900, "reasons": []}
              for nm in ("out:cand", "out:ctx", "grad:blocks.0.w1", "grad:head.w")}
        fails = []
        if bad:
            rd["grad:blocks.0.w1"] = {"ok": False, "einf": 2.0, "boundinf": 1.0, "e2": 0.1, "bound2": 1.0, "n": 900,
                                      "reasons": ["r_bound"]}
            fails = ["grad:blocks.0.w1", "r_bound"]
        if extra_fail:
            fails.append(extra_fail)
        r = {"suite": "T17", "kind": "model", "cell": cell, "part": "model", "group": "model", "arm": "default", "draw": 0,
             "key": ["T17", "model", cell, "model", "default", 0], "avail": [], "entries": rd, "fails_compare": fails,
             "fails_record": [], "path_check": [], "info": None}
        r["ok"] = (not fails) if ok is None else ok
        return r
    t_ok = [t17_rec("lhid"), t17_rec("lhid@rms")]
    u["U28_t17"] = R.classify(t17_rec())[0] == "ok" and R.classify(t17_rec(bad=True))[0] == "STOP" and \
        R.classify(t17_rec(extra_fail="out:ctx: missing"))[0] == "STOP" and R.t17_ok(t_ok)[0] is True and \
        R.t17_ok(t_ok[:1])[0] is False and R.t17_ok([t_ok[0], t17_rec("lhid@rms", bad=True, ok=True)])[0] is False
    # U29 (S3-31 (4), cB2-m2): a T15 nan_fill twin and a B6 T15 control in F2's form (no inference bits; the twin at a gated
    # cell without gate_bits) read STOP; in step 3's form ok
    tw = rec(suite="T15", arm="default+nan_fill", cell="lhid", group="gauss/w1")
    tw_f2 = {k: v for k, v in tw.items() if k not in ("infer_bit_equal_train", "gate_bits")}
    tw_nogate = {k: v for k, v in tw.items() if k != "gate_bits"}
    ctl = rec(suite="T15", kind="mutation_control", arm="b16", cell="bo2", group="gauss/w1")
    ctl_f2 = {k: v for k, v in ctl.items() if k not in ("infer_bit_equal_train", "gate_bits")}
    u["U29_t15_twin_control_form"] = R.classify(tw)[0] == "ok" and R.classify(tw_f2)[0] == "STOP" and \
        R.classify(tw_nogate)[0] == "STOP" and R.classify(ctl)[0] == "ok" and R.classify(ctl_f2)[0] == "STOP"
    # U30 (fix3; S3-32 (3), cB3-m2): b7_infer over the T15 records of kinds grid, limits, limits_ill, mutation_control with the
    # registered count; the T15 mutants (kind mutation) and the T16 records are outside it
    g15 = rec(suite="T15", arm="default", cell="rd4096", group="gauss/w1")
    i15 = rec(suite="T15", arm="default", cell="rd4096", group="scores_1e4")
    l15 = rec(suite="T15", kind="limits_ill", arm="tiled", cell="lim_d4096", group="offset_1e4")
    c15 = rec(suite="T15", kind="mutation_control", arm="default", cell="rd4096", group="gauss/w1")
    m15 = {k: v for k, v in rec(suite="T15", kind="mutation", arm="default", cell="rd4096", group="gauss/w1").items()
           if k != "infer_bit_equal_train"}
    t16 = rec()
    good = [g15, i15, tw, l15, c15, m15, t16]
    u["U30_b7_infer_scope"] = R.b7_infer_ok(good, 5)[0] is True and \
        R.b7_infer_ok([g15, i15, tw, l15, m15, t16], 5)[0] is False and \
        R.b7_infer_ok([g15, i15, dict(tw, infer_bit_equal_train=False), l15, c15, m15], 5)[0] is False and \
        R.b7_infer_ok([g15, i15, {k: v for k, v in c15.items() if k != "infer_bit_equal_train"}, tw, l15], 5)[0] is False
    return u


# ---------------------------------------------------------------- the open forms (each one fail-open path)
def open_variants():
    V = {}

    def classify_set(rec_):
        r = copy.deepcopy(rec_)
        items, failing, mal, where = RD.entry_items(r["entries"], r["suite"])
        r["fails_compare"] = [x for x in r["fails_compare"] if x not in items] + list(items.elements())
        return RD.classify(r)
    V["reason_by_set"] = ({"classify": classify_set}, "U3_reason_multiset")

    def classify_no_finite(rec_):
        old = RD._entry_judged_finite
        try:
            RD._entry_judged_finite = lambda m: True
            return RD.classify(rec_)
        finally:
            RD._entry_judged_finite = old
    V["no_finite_check"] = ({"classify": classify_no_finite}, "U4_nonfinite_bound_stop")

    def classify_pattern(rec_):
        c, w = RD.classify(rec_)
        if c == "STOP":
            items, failing, mal, where = RD.entry_items(rec_["entries"], rec_["suite"])
            if failing and all("dln" in f for f in failing):
                return "information:part_T", ["pattern"]
        return c, w
    V["pattern_not_list"] = ({"classify": classify_pattern}, "U5_e2e_twin_judged")

    def completeness_present(records, registered):
        reg = {tuple(k) for k in registered}
        return all(tuple(r["key"]) in reg for r in records), []
    V["completeness_present_only"] = ({"completeness": completeness_present}, "U6_missing_record")

    def completeness_set(records, registered):
        seen = {tuple(r["key"]) for r in records}
        reg = {tuple(k) for k in registered}
        return seen == reg, []
    V["completeness_set"] = ({"completeness": completeness_set}, "U7_duplicate_record")

    def entry_sets_intersection(records):
        return True, []
    V["entry_intersection"] = ({"entry_sets_equal": entry_sets_intersection}, "U8_entry_one_arm_only")

    def caught_any(rec_):
        items, failing, mal, where = RD.entry_items(rec_.get("entries") or {}, rec_.get("suite"))
        return bool(failing) or bool(rec_.get("unwritten"))
    V["caught_unjudged"] = ({"caught": caught_any}, "U9_unjudged_not_caught")

    def all_plain(values, expected_n):
        return all(v is True for v in values)
    V["all_vacuous"] = ({"all_nonvacuous": all_plain}, "U10_empty_not_all")

    def linked_keys_only(pred_rows, metal_records):
        keys = {tuple(r["key"]) for r in metal_records}
        return all(tuple(p["key"]) in keys for p in pred_rows), []
    V["link_keys_only"] = ({"must_catch_linked": linked_keys_only}, "U11_link_inputs")

    def acting_row(table, key):
        return True
    V["acting_from_row"] = ({"acting_from_table": acting_row}, "U12_acting_from_table")

    def classify_trust_ok(rec_):
        if rec_.get("ok") is True:
            return "ok", []
        return RD.classify(rec_)
    V["trust_stated_ok"] = ({"classify": classify_trust_ok}, "U13_stated_ok_checked")

    def classify_stop_pair_all(rec_):
        if (rec_["suite"], rec_["cell"], rec_["group"]) in RD.STATUS_STOP_PAIRS:
            return "information:status_stop", []
        return RD.classify(rec_)
    V["status_stop_swallows"] = ({"classify": classify_stop_pair_all}, "U14_status_stop_record_level")

    # ---- new open forms (fix1)
    def _with(name, fn):
        def run(*args):
            old = getattr(RD, name)
            try:
                setattr(RD, name, fn)
                return run.target(*args)
            finally:
                setattr(RD, name, old)
        return run

    def judged_parts_flat(suite, nm, m):          # the T16 form only: T15's e2e.judged unread (the old entry_items)
        out = []
        if "ok" in m:
            out.append(("", m))
        e = m.get("e2e")
        if isinstance(e, dict) and "ok" in e:
            out.append(("e2e:", e))
        return out
    f1 = _with("judged_parts", judged_parts_flat)
    f1.target = RD.classify
    f2 = _with("judged_parts", judged_parts_flat)
    f2.target = RD.caught
    V["t15_e2e_flat_only"] = ({"classify": f1, "caught": f2}, "U17_t15_judged_e2e")
    V["t15_e2e_flat_only_caught"] = ({"classify": f1, "caught": f2}, "U18_t15_caught")

    def recipe_exact(rec_):                       # the old recipe_of: T15 None
        av = rec_.get("avail")
        if not isinstance(av, list):
            return None
        if sorted(av) == sorted(RD.INTER):
            return "INTER"
        if av == []:
            return "()"
        return None
    f3 = _with("recipe_of", recipe_exact)
    f3.target = RD.classify
    f3b = _with("recipe_of", recipe_exact)
    f3b.target = RD.entry_sets_equal
    V["recipe_avail_only"] = ({"recipe_of": recipe_exact, "classify": f3, "entry_sets_equal": f3b}, "U19_recipe")

    def entry_sets_all_kinds(records):            # applied to every record kind (mutation records included)
        old = RD.ENTRY_SET_KINDS
        try:
            RD.ENTRY_SET_KINDS = ("grid", "limits", "limits_ill", "mutation")
            ok_, p_ = RD.entry_sets_equal(records)
        finally:
            RD.ENTRY_SET_KINDS = old
        return ok_, p_
    V["entry_sets_all_kinds"] = ({"entry_sets_equal": entry_sets_all_kinds}, "U20_entry_set_scope")

    def twins_by_classify(rec_):                  # a twin read as a ratio record (empty entries): never ok
        return RD.classify(dict(rec_, kind="grid", avail=[], entries={}, fails_compare=[], fails_record=[]))
    V["twins_as_ratio"] = ({"check_unwritten_only": twins_by_classify}, "U21_twins")

    def run_finite_trust(rec_):                   # the stated ok trusted
        return ("ok", []) if rec_.get("ok") else ("STOP", [])
    V["run_finite_trust_ok"] = ({"check_run_finite": run_finite_trust}, "U22_run_finite")

    def record_level_skip_absent(rec_):           # an absent field skipped (the old RECORD_LEVEL loop)
        r = dict(rec_)
        props = RD.arm_props(r.get("suite"), r.get("arm"))
        if props is None:
            return []
        for k in ("functional_vs_autograd_bits_differ", "gate_check", "unwritten", "gate_bits", "path_check"):
            r.setdefault(k, [] if k in ("functional_vs_autograd_bits_differ", "path_check") else {"mismatches": 0,
                                                                                                    "u_bwd_equals_saved": True})
        return OLD_RECORD_LEVEL(r)
    f4 = _with("record_level", record_level_skip_absent)
    f4.target = RD.classify
    V["record_level_skip_absent"] = ({"classify": f4}, "U23_absent_field_stop")

    def nonratio_by_info_field(records, expected_n=None):   # b4 / b5 grid fields read only records whose info field is null
        return True, {}
    V["status_stop_by_info_field"] = ({"status_stop_nonratio_ok": nonratio_by_info_field}, "U24_status_stop_nonratio")

    def fixed_trust(rec_):
        return ("ok", []) if rec_.get("ok") else ("STOP", [])
    V["fixed_trust_ok"] = ({"check_fixed": fixed_trust}, "U25_fixed_rows")

    # ---- new open forms (fix2; S3-31)
    f5 = _with("classify_info", lambda rec_, info: RD._classify_ratio(rec_))      # fix1's reading: info records judged
    f5.target = RD.classify
    V["info_read_as_ratio"] = ({"classify": f5}, "U27_info_table")
    f6 = _with("classify_info", lambda rec_, info: ("information:info_table", []))  # info records read by nothing
    f6.target = RD.classify
    V["info_unread"] = ({"classify": f6}, "U27_info_table")
    f7 = _with("registered_info", lambda rec_: rec_.get("info"))                    # the record's own info field trusted
    f7.target = RD.classify
    V["info_field_trusted"] = ({"classify": f7}, "U27_info_table")
    f8 = _with("registered_info", lambda rec_: None)                                # entry sets over information records too
    f8.target = RD.entry_sets_equal
    V["entry_sets_over_info"] = ({"entry_sets_equal": f8}, "U27b_entry_sets_judged_only")

    def t17_trust(records):                                                         # the T17 rows' stated ok trusted
        sel = [r for r in records if r.get("suite") == "T17"]
        return len(sel) == 2 and all(r.get("ok") is True for r in sel), []
    V["t17_trust_ok"] = ({"t17_ok": t17_trust}, "U28_t17")

    def record_level_exempt(rec_):                     # twins and B6's controls exempt from the inference / gate fields
        r = dict(rec_)
        if r.get("kind") == "mutation_control" or str(r.get("arm", "")).endswith("+nan_fill"):
            r.setdefault("infer_bit_equal_train", True)
            r.setdefault("gate_bits", {"mismatches": 0})
        return OLD_RECORD_LEVEL(r)
    f9 = _with("record_level", record_level_exempt)
    f9.target = RD.classify
    V["twins_controls_exempt"] = ({"classify": f9}, "U29_t15_twin_control_form")

    def b7_infer_every_t15(records, expected_n=RD.B7_INFER_N):      # fix3: the T15 mutants read too (the old scope)
        sel = [r for r in records if r.get("suite") == "T15"]
        bad = [r for r in sel if r.get("infer_bit_equal_train") is not True]
        return not bad, bad
    V["b7_infer_every_t15"] = ({"b7_infer_ok": b7_infer_every_t15}, "U30_b7_infer_scope")

    def b7_infer_no_count(records, expected_n=RD.B7_INFER_N):       # fix3: the registered count not checked
        sel = [r for r in records if r.get("suite") == "T15" and r.get("kind") in RD.B7_INFER_KINDS]
        bad = [r for r in sel if r.get("infer_bit_equal_train") is not True]
        return not bad, bad
    V["b7_infer_no_count"] = ({"b7_infer_ok": b7_infer_no_count}, "U30_b7_infer_scope")
    return V


OLD_RECORD_LEVEL = RD.record_level


# =============================================================================================================================
# fix4 (decisions.md S3-33 (1) to (3); the audit aud4; design_T.md T12): units on made-up records for the functions R10 to
# R17 of ts3_reading.py, each called through the module RD so that an open form (a patch of an RD attribute for the run of
# the units) reaches it. Every made-up value is a plain number of the unit (no seed, no generator, no draw).
def kv(suite, part, cell, group, arm, last):
    return [suite, part, cell, group, arm, last]


def counts_patched(values):
    """Run with REGISTERED_COUNTS temporarily set to values (units only)."""
    class _P:
        def __enter__(self):
            self.old = dict(RD.REGISTERED_COUNTS)
            RD.REGISTERED_COUNTS.update(values)

        def __exit__(self, *e):
            RD.REGISTERED_COUNTS.clear()
            RD.REGISTERED_COUNTS.update(self.old)
            return False
    return _P()


def b7_good(key, wrong=3, counted=90):
    """A well-formed b7 field for a scope key: every expected site [100, counted, 0, b, n], wrong per site per form."""
    exp = RD.b7_expected_sites(key)
    barm = RD.block_arm(key[4])
    b7 = {}
    for s in exp:
        K = RD.SITE_KS[key[2]][s]
        b = RD.resolve(K, barm)
        b7[s] = [100, counted, 0, b, RD.nblocks(RD.pad8(K), b)]
    b7["wrong"] = {s: {f: wrong for f in RD.b7_forms(key[2], barm, s)} for s in exp}
    if RD.b7_needs_route(key):
        b7["route"] = {"inputs_equal": True}
    return b7


def fixed_row(suite, part, i):
    cell, arm = RD.FIXED_LISTS[(suite, part)][i]
    fk = RD.fixed_kind_of(suite, part)
    r = {"suite": suite, "kind": "fixed", "part": part, "cell": cell, "group": "fixed", "arm": arm, "draw": i,
         "key": kv(suite, part, cell, "fixed", arm, i), "fixed_kind": fk, "compared": ["y"], "path_check": [], "ok": True}
    for f in RD.FIXED_FIELDS[fk]:
        r[f] = True
    return r


def rms_rec(suite="T15", cell="rd4096", group="gauss/w1", variant="fast/nf0", mutant="control", ok=None, entries=None,
            **kw):
    e = entries if entries is not None else (t15_entries() if suite == "T15" else grads_only())
    r = {"suite": suite, "kind": "mutation", "part": "mutation_rms", "cell": cell, "group": group, "arm": variant,
         "mutant": mutant, "key": kv(suite, "mutation_rms", cell, group, variant, mutant), "entries": e, "fails_compare": [],
         "fails_record": [], "path_check": []}
    if (suite, variant) in RD.RMS_NAN_FILL:
        r["unwritten"] = {}
    if suite == "T15":
        r["mu_exact"] = {"runs": 8, "mu1": [5, 0, 0], "mu2": [5, 0, 0]}
        if group == "zero_rows":
            r["zero_rows_exact"] = {"runs": 8, "rows": 2, "mu1": [2, 0, 0], "rs1": [2, 0, 0], "xt1": [4, 0, 0]}
    r.update(kw)
    _i, failing, _m, _w = RD.entry_items(e, suite)
    r["ok"] = (not failing) if ok is None else ok
    return r


def noop_row(variant):
    return {"suite": "T16", "kind": "mutation_noop", "part": "mutation_rms", "cell": "rd4096b", "group": "gauss/w1",
            "arm": variant, "variant": variant, "mutation": RD.ONLOAD, "noop": True, "bit_identical": True,
            "key": kv("T16", "mutation_rms", "rd4096b", "gauss/w1", variant, RD.ONLOAD), "path_check": [], "ok": True}


def rc_row(name, ok=True):
    i = RD.RC_ROWS.index(name)
    r = {"suite": "RC", "kind": "refcheck", "part": "refcheck", "cell": "lhid", "group": "refcheck", "arm": name, "draw": i,
         "key": kv("RC", "refcheck", "lhid", "refcheck", name, i), "info": RD.registered_info({"suite": "RC", "arm": name}),
         "path_check": []}
    if name not in RD.RC_INFO_ROWS:
        r.update(ok_check=True, report={"ok": ok, "cases": [{}, {}]}, seeds=[7], inputs_sha256=["ab" * 32])
    return r


def stub_verdict(ok_check, rep):
    return {"ok": rep.get("ok") is True, "why": [] if rep.get("ok") is True else ["case failed"]}


def a7_rec(suite, arm, group="gauss/w1", cell="rd4096", kind="grid", counted=10):
    r = rec(suite=suite, arm=arm, cell=cell, group=group, kind=kind,
            entries=None if suite == "T15" else grads_only())
    if suite == "T16" and arm.endswith("+nan_fill"):
        r = {"suite": "T16", "kind": "unwritten_only", "part": "grid", "cell": cell, "group": group, "arm": arm, "draw": 0,
             "key": kv("T16", "grid", cell, group, arm, 0), "unwritten": {}, "path_check": [], "ok": True}
    a7 = {"contract": "fast" if arm in RD.FP_FAST_ARMS else "off", "rs1": [4, 4, 0.5], "rs2": [4, 4, 0.5]}
    if (suite == "T15" and arm in RD.T15_A7_ARMS) or (suite == "T16" and arm in RD.T16_A7_ARMS):
        a7.update(xt1=[40, counted, 0], xt2=[40, counted, 0])
    if suite == "T16" and arm in RD.T16_XT_BWD_ARMS:
        a7.update(xt1_bwd=[40, counted, 0], xt2_bwd=[40, counted, 0])
    r["a7"] = a7
    if suite == "T15":
        r["mu_exact"] = {"runs": 8, "mu1": [5, 0, 0], "mu2": [5, 0, 0]}
    return r


def a7_set():
    out = [a7_rec("T15", a) for a in RD.T15_A7_ARMS]
    out += [a7_rec("T16", a) for a in RD.T16_A7_ARMS + RD.T16_XT_BWD_ARMS]
    return out


def units_f4():
    u = {}
    c = RD.classify
    # U31 (aud4-5): the kind is the key's, never the record's own
    bad = grads_only()
    bad["dw1"] = ent(ok=False, einf=5.0, reasons=["r_bound"])
    g_fail = rec(cell="ld4096", group="gauss/w1", arm="default", entries=bad, fc=["dw1", "r_bound"])
    mis = dict(g_fail, kind="unwritten_only", unwritten={}, ok=True)
    d16 = fixed_row("T16", "determinism", 0)
    d16_lab = {k: v for k, v in dict(d16, fixed_kind="determinism").items() if k != "bits_equal_nan_fill"}
    u["U31_kind_from_key"] = c(g_fail)[0] == "STOP" and RD.check_unwritten_only(mis)[0] == "STOP" and \
        RD.check_fixed(d16)[0] == "ok" and RD.check_fixed(d16_lab)[0] == "STOP" and \
        c(dict(rec(cell="ld4096", group="gauss/w1", arm="default", entries=grads_only()), part="limits"))[0] == "STOP" and \
        c(dict(rec(cell="ld4096", group="gauss/w1", arm="default", entries=grads_only()), draw=1))[0] == "STOP"
    # U32_<name> (aud4-5): each aggregator's count against its registered value; one open form per name switches it off
    cases = count_cases()
    for name, (fn, n) in cases.items():
        with counts_patched({name: n}):
            ok_eq = fn() is True
        with counts_patched({name: n + 1}):
            ok_more = fn() is False
        u[f"U32_count_{name}"] = ok_eq and ok_more
    # U33 (aud4-5): the class counts by the registered classifier (the key), never the record's own info / kind
    r_info = rec(cell="ld4096", group="scores_1e4", arm="default", entries=grads_only(), info=None)
    u["U33_class_from_key"] = RD.class_counts_ok([r_info], {"info_table": 1})[0] is True and \
        RD.class_counts_ok([r_info], {"ratio": 1})[0] is False
    # U34 (aud4-4): layout from the key: a single draw, T17's three positions, RefCheck's 58 and 16, tgmem none
    g = rec(cell="rd4096", group="outlier", arm="default", entries=grads_only())
    g["positions"] = [[0, RD.RMS_GROUPS.index("outlier")]]
    t17 = {"suite": "T17", "kind": "model", "part": "model", "cell": "lhid@rms", "group": "model", "arm": "default", "draw": 0,
           "key": kv("T17", "model", "lhid@rms", "model", "default", 0)}
    t17["positions"] = RD.layout_of(t17["key"])
    rct = rc_row("tail")
    rct["positions"] = RD.layout_of(rct["key"])
    tgm = fixed_row("T15", "tgmem", 3)
    tgm["positions"] = []
    good = [g, t17, rct, tgm]
    keys = [r["key"] for r in good]
    npos = len({tuple(p) for k in keys for p in RD.layout_of(k)})
    with counts_patched({"layout": 4, "layout_positions": npos}):
        ok_good = RD.layout_ok(good, keys)[0] is True
        ok_g = RD.layout_ok([dict(g, positions=[[0, 0]]), t17, rct, tgm], keys)[0] is False
        ok_t17 = RD.layout_ok([g, dict(t17, positions=t17["positions"][:1]), rct, tgm], keys)[0] is False
        ok_rc = RD.layout_ok([g, t17, dict(rct, positions=[]), tgm], keys)[0] is False
        sfn = (lambda s, gi: ("seed-of", s, gi))
        seeded = [dict(r, seeds=[sfn(s, gi) for s, gi in RD.seed_positions(r["key"])]) for r in good]
        ok_seed = RD.layout_ok(seeded, keys, sfn)[0] is True and \
            RD.layout_ok([dict(seeded[0], seeds=[sfn(0, 0)])] + seeded[1:], keys, sfn)[0] is False
    u["U34_layout_from_key"] = ok_good and ok_g and ok_t17 and ok_rc and ok_seed and \
        RD.layout_of(kv("T15", "compile", "lhid", "fixed", "tiled", 4)) is None and \
        RD.layout_of(kv("T17", "model", "lhid", "model", "default", 0)) == [[17, 32], [17, 33], [17, 34]]
    # U35 (aud4-3): b7 on the scope by key: absent, a site absent, the route absent, a count unchecked
    kf = kv("T16", "grid", "lhid", "gauss/w1", "default@f", 0)
    rb = rec(cell="lhid", group="gauss/w1", arm="default@f", entries=grads_only())
    rb["b7"] = b7_good(kf)
    no_site = copy.deepcopy(rb)
    del no_site["b7"]["dx2"]
    no_route = copy.deepcopy(rb)
    del no_route["b7"]["route"]
    out_scope = rec(cell="lhid", group="gauss/w1", arm="kvar", entries=grads_only(), b7={"qkv": [1, 1, 0, 0, 1]})
    u["U35_b7_scope"] = RD.b7_expected_sites(kf) == ("ff2", "dx2") and \
        RD.b7_bits_ok([rb], 1)[0] is True and RD.b7_bits_ok([{k: v for k, v in rb.items() if k != "b7"}], 1)[0] is False and \
        RD.b7_bits_ok([no_site], 1)[0] is False and RD.b7_bits_ok([no_route], 1)[0] is False and \
        RD.b7_bits_ok([rb], 2)[0] is False and RD.b7_routes_ok([rb], 1)[0] is True and \
        RD.b7_routes_ok([no_route], 1)[0] is False and RD.b7_bits_ok([rb, out_scope], 1)[0] is False
    # U36 (aud4-2): teeth per site: dx2's forms all zero while ff2's are positive -> false; a form outside the row's list
    table = [("lhid", "auto", "dx2"), ("lhid", "auto", "ff2")]
    t_ok = copy.deepcopy(rb)
    t_dx2 = copy.deepcopy(rb)
    t_dx2["b7"]["wrong"]["dx2"] = {f: 0 for f in t_dx2["b7"]["wrong"]["dx2"]}
    t_extra = copy.deepcopy(t_dx2)
    t_extra["b7"]["wrong"]["dx2"]["start_last"] = 5               # start_last applies at forward sites only
    with counts_patched({"b7_teeth_items": 7}):
        u["U36_b7_teeth_per_site"] = RD.b7_teeth_ok([t_ok], table)[0] is True and \
            RD.b7_teeth_ok([t_dx2], table)[0] is False and RD.b7_teeth_ok([t_extra], table)[0] is False and \
            RD.b7_bits_ok([t_extra], 1)[0] is False
    # U37 (aud4-3): b7_positions per registered row (a row without counted positions is false)
    z = copy.deepcopy(rb)
    z["b7"]["dx2"][1] = 0
    with counts_patched({"b7_rows": 2}):
        u["U37_b7_positions"] = RD.b7_positions_ok([rb], table)[0] is True and RD.b7_positions_ok([z], table)[0] is False
    # U38 (aud4-1): A4 and A7 on step 3's form: by the key's arm (never "tuning"), registered info (never info is True), the
    # A7 cells only
    a4 = [rec(suite="T15", arm=a, cell="rd4096", group="gauss/w1", mu_exact={"runs": 8, "mu1": [5, 0, 0], "mu2": [5, 0, 0]})
          for a in RD.T15_A4_ARMS]
    a4_zero = [dict(r, mu_exact={"runs": 8, "mu1": [0, 0, 0], "mu2": [0, 0, 0]}) if r["arm"] == "default" else r for r in a4]
    a4_info = rec(suite="T15", arm="default", cell="rd4096", group="scores_1e4",
                  mu_exact={"runs": 8, "mu1": [5, 0, 0], "mu2": [5, 0, 0]})
    a7s = a7_set()
    lhr = rec(suite="T15", arm="default", cell="lhid@rms", group="gauss/w1")             # no a7: information there
    with counts_patched({"a4_mu_records": 9}):
        ok_a4 = RD.a4_mu_counted(a4)[0] is True
    old_off = set(RD.COUNT_CHECK_OFF)
    try:                                   # the information record must not stand in for the judged one (counts aside)
        RD.COUNT_CHECK_OFF = old_off | {"a4_mu_records"}
        ok_a4 = ok_a4 and RD.a4_mu_counted(a4_zero + [a4_info])[0] is False
    finally:
        RD.COUNT_CHECK_OFF = old_off
    with counts_patched({"a7_scope": len(a7s)}):
        f7 = RD.a7_fields(a7s + [lhr])
        bad7 = copy.deepcopy(a7s)
        bad7[0]["a7"]["xt1"][2] = 1
        nobwd = [r for r in a7s if r["arm"] != "kvar2"] + [dict(a7_rec("T16", "kvar2", counted=0))]
        ok_a7 = all(v[0] for v in f7.values()) and RD.a7_fields(bad7)["a7_bits"][0] is False and \
            RD.a7_fields(nobwd)["a7_positions"][0] is False
    with counts_patched({"a7_scope": len(a7s) - 1}):
        ok_miss = RD.a7_fields(a7s[1:] + [{k: v for k, v in a7s[0].items() if k != "a7"}])["a7_bits"][0] is False
    u["U38_a4_a7_step3_form"] = ok_a4 and ok_a7 and ok_miss
    # U39 (aud4-1, S3-33 (1)): A6 on step 3's form: caught by the entries (never the driver's flag); controls by a closed
    # reader (never the stated ok); the five no-op rows exactly
    ctl = rms_rec()
    ctl_bad = rms_rec(entries=dict(t15_entries(), y={"ok": False, "einf": 2.0, "boundinf": 1.0, "reasons": ["rb"]}), ok=True)
    e_unj = t15_entries()
    e_unj["y"] = {"ok": False, "einf": INF, "boundinf": INF, "reasons": ["unjudged:bound_nonfinite"]}
    mut_unj = rms_rec(mutant="rms_no_eps", entries=e_unj, fails_compare=["y", "unjudged:bound_nonfinite"], caught=True)
    e_c = t15_entries()
    e_c["y"] = {"ok": False, "einf": 50.0, "boundinf": 1.0, "reasons": ["rb"]}
    mc_rows = [["T15", "rms_no_eps", "rd4096", "gauss/w1"]]
    caught_all = [rms_rec(variant=v, mutant="rms_no_eps", entries=copy.deepcopy(e_c), fails_compare=["y", "rb"])
                  for v in RD.RMS_VARIANTS["T15"]]
    one_unj = [mut_unj if r["arm"] == "fast/nf0" else r for r in caught_all]
    noops = [noop_row(v) for v in RD.NOOP_VARIANTS]
    with counts_patched({"rms_controls": 1}):
        ok_ctl = RD.a6_rms_controls_ok([ctl])[0] is True and RD.a6_rms_controls_ok([ctl_bad])[0] is False
    u["U39_a6_step3_form"] = ok_ctl and RD.a6_rms_caught(caught_all, mc_rows)[0] is True and \
        RD.a6_rms_caught(one_unj, mc_rows)[0] is False and RD.a6_rms_caught(caught_all, [])[0] is False and \
        RD.a6_rms_noop_identical(noops)[0] is True and RD.a6_rms_noop_identical(noops[1:])[0] is False and \
        RD.a6_rms_noop_identical(noops + [copy.deepcopy(noops[0])])[0] is False and \
        RD.a6_rms_noop_identical([dict(noops[0], bit_identical=False)] + noops[1:])[0] is False
    # U40 (aud4-1): RefCheck by the row's name; the row verdict reads the report (ok_check never trusted)
    rcs = [rc_row(n) for n in RD.RC_ROWS]
    rc_bad = [rc_row(n, ok=(n != "t_tiled")) for n in RD.RC_ROWS]
    u["U40_refcheck_by_name"] = RD.refcheck_ok(rcs, stub_verdict)[0] is True and \
        RD.refcheck_ok(rc_bad, stub_verdict)[0] is False and RD.refcheck_ok(rcs[:-1], stub_verdict)[0] is False and \
        RD.refcheck_ok([dict(rcs[0], seeds=None)] + rcs[1:], stub_verdict)[0] is False
    # U41 (S3-33 (3); aud4-9): path_expect_ok on every kind, recomputed from plan_expect
    facts = {"blocked": [["ff2", 3100, 64, 49, 28]], "paths": {"ffn": "fast", "ff2": "tiled"}, "instances": {}}
    def key_fn(r):
        return [r["cell"], "layernorm", r["suite"], r["arm"], [3, 5, 2]]
    def expect_fn(cell, fields, key):
        return copy.deepcopy(facts) if key[3] != "nonesuch" else None
    def pe(r):
        r = copy.deepcopy(r)
        r["plan_expect"] = {"key": key_fn(r), "fields": {}, "overrides": {}, "facts": copy.deepcopy(facts), "expectation": copy.deepcopy(facts)}  # 3a-I r2a A-1 (a)
        r["path_check"] = []
        return r
    pm = pe(rec(kind="mutation", cell="lhid", group="gauss/w1", arm="default"))
    pr = pe(rc_row("t_tiled"))
    pm_bad = dict(copy.deepcopy(pm), path_check=["paths: expectation != plan"])
    pr_bad = dict(copy.deepcopy(pr), path_check=["paths: expectation != plan"])
    pm_abs = {k: v for k, v in pm.items() if k != "path_check"}
    pm_lie = copy.deepcopy(pm)
    pm_lie["plan_expect"]["facts"]["paths"]["ff2"] = "fast"          # facts differ; the driver wrote [] anyway
    pm_key = copy.deepcopy(pm)
    pm_key["plan_expect"]["key"][3] = "tiled"
    def fields_fn(key):                                    # fix5 (R19): the stub's registered fields ({}, as stored)
        return {} if key[3] != "nonesuch" else None
    _ovl = {tuple(x["key"]): x["plan_expect"]["overrides"] for x in (pm, pr)}   # 3a-I r2a A-1 (b): the stub
    def overrides_fn(key):                                 # returns the made-up record's own dict for its key
        v = _ovl.get(tuple(key))
        return copy.deepcopy(v) if v is not None else None
    O = overrides_fn
    P = RD.path_expect_ok
    u["U41_path_expect"] = P([pm, pr], 2, key_fn, expect_fn, fields_fn, overrides_fn=O)[0] is True and \
        P([pm_bad, pr], 2, key_fn, expect_fn, fields_fn, overrides_fn=O)[0] is False \
        and P([pm, pr_bad], 2, key_fn, expect_fn, fields_fn, overrides_fn=O)[0] is False and \
        P([pm_abs, pr], 2, key_fn, expect_fn, fields_fn, overrides_fn=O)[0] is False and \
        P([pm, pr], 3, key_fn, expect_fn, fields_fn, overrides_fn=O)[0] is False and P([pm_lie, pr], 2, key_fn, expect_fn, fields_fn, overrides_fn=O)[0] is False \
        and P([pm_key, pr], 2, key_fn, expect_fn, fields_fn, overrides_fn=O)[0] is False and P([pm, pr], 2, overrides_fn=O)[0] is False and \
        P([pm, pr], 2, key_fn, expect_fn, overrides_fn=O)[0] is False
    # U42 (S3-33 (2); aud4-8): b6predict rows in b6_predict.py's own form link only after the mapping, and on inputs_sha256
    row = {"suite": "T16", "cell": "bo1", "group": "offset_1e4", "arm": "b8", "mutant": "blk_none", "must_catch": True,
           "inputs_sha256": "cd" * 32}
    mapped = dict(row, block_arm="b8", key=RD.b6_row_key(row))
    metal = [{"key": kv("T16", "mutation_blk", "bo1", "offset_1e4", "b8@f", "blk_none"), "inputs_sha256": "cd" * 32}]
    wrong_key = dict(mapped, key=kv("T16", "mutation_blk", "bo1", "offset_1e4", "b8", "blk_none"))
    metal2 = metal + [{"key": wrong_key["key"], "inputs_sha256": "cd" * 32}]
    with counts_patched({"b6_pred_rows": 1}):
        u["U42_b6_key_mapping"] = RD.b6_row_key(row) == metal[0]["key"] and \
            RD.b6_linked_ok([row], metal)[0] is False and RD.b6_linked_ok([mapped], metal)[0] is True and \
            RD.b6_linked_ok([{k: v for k, v in mapped.items() if k != "inputs_sha256"}], metal)[0] is False and \
            RD.b6_linked_ok([wrong_key], metal2)[0] is False
    # U43 (aud4-7): unwritten registered as a dict {name: count}; a list is malformed
    m_list = rms_rec(variant="fast/nf1", mutant="rms_no_eps", unwritten=["qkv"])
    m_dict = rms_rec(variant="fast/nf1", mutant="rms_no_eps", unwritten={"qkv": 3})
    u["U43_unwritten_dict"] = bool(RD.mutation_form(m_list)) and not RD.mutation_form(m_dict) and RD.caught(m_dict) and \
        RD.a6_rms_caught([m_list], [["T15", "rms_no_eps", "rd4096", "gauss/w1"]])[0] is False
    # U44 (aud4-10): the shared draw: equal inputs_sha256 across the records of one (suite, position)
    s1 = rec(cell="ld4096", group="gauss/w1", arm="default", entries=grads_only(), inputs_sha256="aa" * 32)
    s2 = rec(cell="ld4096", group="gauss/w1", arm="tiled", entries=grads_only(), inputs_sha256="aa" * 32)
    s3 = dict(s2, inputs_sha256="bb" * 32)
    with counts_patched({"inputs_shared_records": 2}):
        u["U44_inputs_shared"] = RD.inputs_shared_ok([s1, s2])[0] is True and RD.inputs_shared_ok([s1, s3])[0] is False and \
            RD.inputs_shared_ok([s1, dict(s2, inputs_sha256=None)])[0] is False
    # U45 (aud4-10): the gate checks examined something (n / elements above 0)
    u["U45_gate_counts"] = c(rec(arm="dhid", entries=grads_only(), gate_check={"mismatches": 0, "n": 0,
                                                                            "u_bwd_equals_saved": True}))[0] == "STOP" and \
        c(rec(suite="T15", arm="b16", cell="bo2", group="gauss/w1", gate_bits={"mismatches": 0, "elements": 0}))[0] == "STOP"
    return u


def count_cases():
    """{registered count name: (fn() -> bool, the unit's number of input records)} for U32 (one per aggregator)."""
    def rr(**kw):
        return rec(entries=grads_only() if kw.get("suite", "T16") == "T16" else None, **kw)
    ratio15 = [rr(suite="T15", arm="default", cell="lhid", group="gauss/w1")]
    ratio16 = [rr(arm="default", cell="ld4096", group="gauss/w1")]
    ss = [rr(cell="rd4096b", arm="tiled")]
    l15 = [rr(suite="T15", kind="limits", cell="lim_d4096", group="gauss/w1", arm="default")]
    li15 = [rr(suite="T15", kind="limits_ill", cell="lim_d4096", group="offset_1e4", arm="tiled")]
    l16 = [rr(kind="limits", cell="lim_d4096", group="gauss/w1", arm="default")]
    tw = [{"suite": "T16", "kind": "unwritten_only", "part": "grid", "cell": "lhid", "group": "gauss/w1",
           "arm": "default+nan_fill", "draw": 0, "key": kv("T16", "grid", "lhid", "gauss/w1", "default+nan_fill", 0),
           "unwritten": {}, "path_check": [], "ok": True}]
    rf = [{"suite": "T16", "kind": "run_finite", "part": "limits_run_finite", "cell": "lim_C4096", "group": "gauss/w1",
           "arm": "mm+nan_fill", "draw": 0, "key": kv("T16", "limits_run_finite", "lim_C4096", "gauss/w1", "mm+nan_fill", 0),
           "nonfinite": {}, "dx_present": True, "path_check": [], "ok": True}]
    info = [rr(cell="ld4096", group="scores_1e4", arm="default")]
    rci = [rc_row(n) for n in RD.RC_INFO_ROWS]
    ctl = [rec(kind="mutation_control", arm="default@f")]
    kf = kv("T16", "grid", "lhid", "gauss/w1", "default@f", 0)
    rb = rec(cell="lhid", group="gauss/w1", arm="default@f", entries=grads_only())
    rb["b7"] = b7_good(kf)
    table = [("lhid", "auto", "dx2"), ("lhid", "auto", "ff2")]
    a7s = a7_set()
    a4 = [rec(suite="T15", arm=a, cell="rd4096", group="gauss/w1", mu_exact={"runs": 8, "mu1": [5, 0, 0], "mu2": [5, 0, 0]})
          for a in RD.T15_A4_ARMS]
    zr = []
    for a in RD.T15_ZR_ARMS:
        r = rec(suite="T15", arm=a, cell="rd4096", group="zero_rows", mu_exact={"runs": 8, "mu1": [5, 0, 0], "mu2": [5, 0, 0]})
        r["zero_rows_exact"] = {"runs": 8, "rows": 2, "mu1": [2, 0, 0], "rs1": [2, 0, 0], "xt1": [4, 0, 0]}
        zr.append(r)
    zrc = [rms_rec(variant=v, group="zero_rows") for v in RD.RMS_VARIANTS["T15"]]
    s1 = rec(cell="ld4096", group="gauss/w1", arm="default", entries=grads_only(), inputs_sha256="aa" * 32)
    g = rec(cell="rd4096", group="outlier", arm="default", entries=grads_only())
    g["positions"] = [[0, RD.RMS_GROUPS.index("outlier")]]
    facts = {"blocked": [], "paths": {}, "instances": {}}
    pe = rec(cell="lhid", group="gauss/w1", arm="default", entries=grads_only())
    pe["plan_expect"] = {"key": ["lhid", "x", "T16", "default", [3, 5, 2]], "fields": {}, "overrides": {}, "facts": facts, "expectation": facts}  # 3a-I r2a A-1 (a)
    row = {"suite": "T16", "cell": "bo1", "group": "offset_1e4", "arm": "b8", "block_arm": "b8", "mutant": "blk_none",
           "must_catch": True, "inputs_sha256": "cd" * 32}
    row["key"] = RD.b6_row_key(row)
    metal = [{"key": row["key"], "inputs_sha256": "cd" * 32}]
    rcs = [rc_row(n) for n in RD.RC_ROWS]
    i15 = [rec(suite="T15", arm="default", cell="rd4096", group="gauss/w1")]
    return {
        "b4_grid": (lambda: RD.b4_grid_ok(ratio15)[0], 1), "b5_grid": (lambda: RD.b5_grid_ok(ratio16)[0], 1),
        "status_stop": (lambda: RD.status_stop_nonratio_ok(ss)[0], 1), "b4_limits": (lambda: RD.b4_limits_ok(l15)[0], 1),
        "b4_limits_ill": (lambda: RD.b4_limits_ill_ok(li15)[0], 1), "b5_limits": (lambda: RD.b5_limits_ok(l16)[0], 1),
        "b5_twins": (lambda: RD.b5_twins_ok(tw)[0], 1), "b5_run_finite": (lambda: RD.b5_run_finite_ok(rf)[0], 1),
        "info_table": (lambda: RD.info_table_ok(info)[0], 1), "refcheck_info": (lambda: RD.refcheck_info_ok(rci)[0], 3),
        "b6_controls": (lambda: RD.b6_controls_ok(ctl)[0], 1),
        "determinism": (lambda: RD.fixed_ok([fixed_row("T15", "determinism", 0)], "determinism")[0], 1),
        "compile": (lambda: RD.fixed_ok([fixed_row("T16", "compile", 0)], "compile")[0], 1),
        "opcheck": (lambda: RD.fixed_ok([fixed_row("T16", "opcheck", 1)], "opcheck")[0], 1),
        "tgmem": (lambda: RD.fixed_ok([fixed_row("T15", "tgmem", 5)], "tgmem")[0], 1),
        "rms_controls": (lambda: RD.a6_rms_controls_ok([rms_rec()])[0], 1),
        "noop": (lambda: RD.a6_rms_noop_identical([noop_row(v) for v in RD.NOOP_VARIANTS])[0], 5),
        "path_expect": (lambda: RD.path_expect_ok([pe], None, lambda r: ["lhid", "x", "T16", "default", [3, 5, 2]],
                                                  lambda c_, f_, k_: facts, lambda k_: {},
                                                  overrides_fn=lambda k_: {} if list(k_) == pe["key"] else None)[0], 1),  # 3a-I r2a A-1 (b)
        "b7_scope": (lambda: RD.b7_bits_ok([rb])[0], 1), "b7_routes": (lambda: RD.b7_routes_ok([rb])[0], 1),
        "b7_rows": (lambda: RD.b7_positions_ok([rb], table)[0], 2), "b7_teeth_items": (lambda: RD.b7_teeth_ok([rb], table)[0], 7),
        "a7_scope": (lambda: all(v[0] for v in RD.a7_fields(a7s).values()), len(a7s)),
        "a4_mu_records": (lambda: RD.a4_mu_counted(a4)[0], 9), "a4_zr_records": (lambda: RD.a4_zero_rows_counted(zr)[0], 7),
        "rms_zero_rows_controls": (lambda: RD.a6_rms_zero_rows_counted(zrc)[0], 7),
        "inputs_shared_records": (lambda: RD.inputs_shared_ok([s1])[0], 1),
        "layout": (lambda: _layout_case(g), 1),
        "layout_positions": (lambda: _layout_positions_case(g), 1),
        "b6_pred_rows": (lambda: RD.b6_linked_ok([row], metal)[0], 1),
        "refcheck": (lambda: RD.refcheck_ok(rcs, stub_verdict)[0], 3),
        "b7_infer": (lambda: RD.b7_infer_ok(i15, RD.REGISTERED_COUNTS["b7_infer"])[0], 1),
        "class_counts": (lambda: RD.class_counts_ok([g], {"ratio": RD.REGISTERED_COUNTS.get("class_counts")})[0], 1),
        "entry_sets": (lambda: RD.entry_sets_equal(ratio16 + [rr(arm="tiled", cell="ld4096", group="gauss/w1")])[0], 2),
    }


def _layout_positions_case(g):
    with counts_patched({"layout": 1}):
        return RD.layout_ok([g], [g["key"]])[0]


def _layout_case(g):
    with counts_patched({"layout_positions": 1}):
        return RD.layout_ok([g], [g["key"]])[0]


def open_variants_f4():
    """fix4's open forms: {name: ({"__rd__": {RD attribute: replacement}}, target unit)}."""
    V = {}
    V["kind_trusted"] = ({"__rd__": {"kind_problem": lambda r: []}}, "U31_kind_from_key")
    for name in count_cases():
        V[f"count_unchecked_{name}"] = ({"__rd__": {"COUNT_CHECK_OFF": {name}}}, f"U32_count_{name}")
    V["class_from_info_field"] = ({"__rd__": {"count_class": None, "class_counts": lambda records: collections.Counter(
        "ratio" if r.get("info") is None else "info_table" for r in records)}}, "U33_class_from_key")

    def layout_trusts(records, registered_keys, seed_fn=None):
        return all(isinstance(r.get("positions"), list) for r in records), []
    V["layout_record_trusted"] = ({"__rd__": {"layout_ok": layout_trusts}}, "U34_layout_from_key")
    old_layout_ok = RD.layout_ok

    def layout_multi_not_compared(records, registered_keys, seed_fn=None):   # T17's and RefCheck's rows not compared
        rs = [dict(r, positions=RD.layout_of(r["key"])) if len(RD.layout_of(r["key"]) or []) > 1 else r for r in records]
        return old_layout_ok(rs, registered_keys, seed_fn)
    V["layout_multi_skipped"] = ({"__rd__": {"layout_ok": layout_multi_not_compared}}, "U34_layout_from_key")

    def b7_old(records, expected_n=None):
        return all(not RD.b7_failures(r) for r in records), []
    V["b7_bits_old_reading"] = ({"__rd__": {"b7_bits_ok": b7_old, "b7_routes_ok": lambda records, expected_n=None:
                                            (True, [])}}, "U35_b7_scope")

    def teeth_per_record(records, table, expected_items=None):
        prob = []
        for row in table:
            tot = sum(sum(sum(f.values()) for f in (r["b7"].get("wrong") or {}).values()) for r in records
                      if isinstance(r.get("b7"), dict) and row[2] in r["b7"])
            if tot <= 0:
                prob.append(row)
        return not prob, prob
    V["teeth_credited_per_record"] = ({"__rd__": {"b7_teeth_ok": teeth_per_record}}, "U36_b7_teeth_per_site")
    old_forms = RD.b7_forms
    V["teeth_any_form"] = ({"__rd__": {"b7_forms": lambda cell, barm, site: tuple(
        f for f in RD.TEETH_FORMS if f in old_forms(cell, barm, site) or site in ("dx2",))}}, "U36_b7_teeth_per_site")

    def positions_from_records(records, table, expected_rows=None):
        rows = [row for row in table if any(isinstance(r.get("b7"), dict) and row[2] in r["b7"] and r["b7"][row[2]][1] > 0
                                            for r in records)]
        return True, rows
    V["positions_rows_present_only"] = ({"__rd__": {"b7_positions_ok": positions_from_records}}, "U37_b7_positions")
    V["a4_by_tuning"] = ({"__rd__": {"_key": lambda r: [r.get("suite"), r.get("part"), r.get("cell"), r.get("group"),
                                                         r.get("tuning"), r.get("draw")] if isinstance(r, dict) else None}},
                         "U38_a4_a7_step3_form")
    V["a4_info_is_true"] = ({"__rd__": {"_judged": lambda k: True, "registered_info": lambda r: None}},
                            "U38_a4_a7_step3_form")
    V["a7_every_rms_cell"] = ({"__rd__": {"A_CELLS": ("rd4096", "rd4096b", "lhid@rms")}}, "U38_a4_a7_step3_form")
    V["a6_caught_flag_trusted"] = ({"__rd__": {"caught": lambda r: r.get("caught") is True or bool(
        [m for m in (r.get("entries") or {}).values() if isinstance(m, dict) and m.get("ok") is False])}},
        "U39_a6_step3_form")
    V["a6_control_ok_trusted"] = ({"__rd__": {"rms_control_check": lambda r: ("ok", []) if r.get("ok") else ("STOP", [])}},
                                  "U39_a6_step3_form")

    def noop_by_field(records, expected_n=None):
        rs = [r for r in records if r.get("noop") is True]
        return bool(rs) and all(r.get("bit_identical") is True for r in rs), []
    V["noop_by_field_uncounted"] = ({"__rd__": {"a6_rms_noop_identical": noop_by_field}}, "U39_a6_step3_form")
    V["refcheck_ok_check_trusted"] = ({"__rd__": {"refcheck_ok": lambda records, rv: (all(
        r.get("ok_check") is not False for r in records), [])}}, "U40_refcheck_by_name")

    def pe_ratio_kinds_only(records, expected_n=None, key_fn=None, expect_fn=None, fields_fn=None, overrides_fn=None):  # 3a-I r2a A-1 (c)
        return all(not r.get("path_check") for r in records if RD._rk(r) in RD.RATIO_KINDS), []
    V["path_expect_ratio_kinds_only"] = ({"__rd__": {"path_expect_ok": pe_ratio_kinds_only}}, "U41_path_expect")

    def pe_absent_pass(records, expected_n=None, key_fn=None, expect_fn=None, fields_fn=None, overrides_fn=None):  # 3a-I r2a A-1 (c)
        return all(not r.get("path_check") for r in records) and len(records) == (expected_n or 0), []
    V["path_expect_absent_pass"] = ({"__rd__": {"path_expect_ok": pe_absent_pass}}, "U41_path_expect")
    V["path_expect_count_unchecked"] = ({"__rd__": {"COUNT_CHECK_OFF": {"path_expect"}}}, "U41_path_expect")

    def pe_trusted(records, expected_n=None, key_fn=None, expect_fn=None, fields_fn=None, overrides_fn=None):  # 3a-I r2a A-1 (c)
        ok = all(isinstance(r.get("path_check"), list) and not r["path_check"] for r in records)
        return ok and len(records) == (expected_n or 0), []
    V["path_check_trusted"] = ({"__rd__": {"path_expect_ok": pe_trusted}}, "U41_path_expect")
    V["b6_key_trusted"] = ({"__rd__": {"b6_row_key": lambda row: row.get("key")}}, "U42_b6_key_mapping")
    old_mf = RD.mutation_form
    V["unwritten_type_unchecked"] = ({"__rd__": {"mutation_form": lambda r: [w for w in old_mf(r) if "unwritten" not in w]}},
                                     "U43_unwritten_dict")
    V["inputs_shared_trusted"] = ({"__rd__": {"inputs_shared_ok": lambda records, expected_n=None: (True, [])}},
                                  "U44_inputs_shared")

    def rl_no_counts(rec_):
        r = copy.deepcopy(rec_)
        for f, cnt in (("gate_check", "n"), ("gate_bits", "elements")):
            if isinstance(r.get(f), dict):
                r[f][cnt] = 1
        return OLD_RECORD_LEVEL(r)
    V["gate_counts_unchecked"] = ({"__rd__": {"record_level": rl_no_counts}}, "U45_gate_counts")
    return V


# ---------------------------------------------------------------- fix5 (decisions.md S3-34 (3), (4); design_T.md T2.5, T2.3)
# 3a-I r2c UR-1: ER and LA are ts3_common (bound at the top of this file); the tables are its literals (UR-2)
KEYS_F4 = None      # 3a-I r2c UR-1: the --keys file (enum_keys' form: keys_f4.json; the lane's expect_3.json), set by part_units
ORIG_BINDING = RD.path_expect_binding


def registered_tables():
    """ts3_common's literals as the prototype holds them: the lookups {(cell, norm, suite, arm, (B, C, K)): paths} and
    {...: fields}, and the cell maps CELL_NORMS, CELL_RUNS, CELL_DICTS (S3_GRID and S3_LIMITS)."""
    paths = {k: json.loads(json.dumps(v)) for k, v in ER.TODAY_PATH_LOOKUP.items()}    # 3a-I r2c UR-2: ts3_common's literals
    fields = {k: json.loads(json.dumps(v)) for k, v in ER.TODAY_FIELD_LOOKUP.items()}  # 3a-I r2c UR-2
    dicts = {name: {k: fl[k] for k in ("d", "H", "dh", "h", "ffn")} for name, fl, _n, _r, _k in LA.lane_table()}
    return paths, fields, LA.cell_norms(), LA.cell_runs(), dicts


def real_record(k, tabs, fields_override=None):
    """A record as a driver writes it, JSON round-tripped: its key fields; plan_expect with the key of ER.today_key (JSON
    form), the fields (the registered ones, or fields_override), the expectation ER.expectation writes from them on the
    registered row, facts equal to it (a plan that agrees with its own fields); path_check []. Built WITHOUT the binding."""
    paths, fields, norms, runs, dicts = tabs
    k = list(k)
    suite, part, cell, group, arm, last = k
    r = {"suite": suite, "part": part, "cell": cell, "group": group, "arm": arm, "kind": RD.registered_kind(k), "key": k}
    tk = ER.today_key(r, norms, runs)
    f = copy.deepcopy(fields[tk] if fields_override is None else fields_override)
    exp = ER.expectation(dicts[cell], f, paths[tk])
    r["plan_expect"] = {"key": [tk[0], tk[1], tk[2], tk[3], list(tk[4])], "fields": f, "facts": copy.deepcopy(exp),
                        "expectation": exp, "overrides": ER.overrides_of_key(k)}  # 3a-I r2a A-1 (a)
    r["path_check"] = []
    return json.loads(json.dumps(r))


def false_or_raises(fn):
    try:
        return fn() is False
    except Exception:  # noqa: BLE001  the open form of S3-34 (3): false or raising
        return True


def selected_keys():
    """At least one key per registered kind and per form of today_key (a lane arm, an RMS variant, T17's run, RefCheck's run):
    the first and the last key of every kind in keys_f4.json's order, the first block-mutation and the first T15 and T16 RMS
    mutation key, every T17 and RefCheck key and every no-op row."""
    keys = [list(r["key"]) for r in json.load(open(KEYS_F4))["rows"]]
    out, seen = [], set()

    def add(k):
        if tuple(k) not in seen:
            seen.add(tuple(k))
            out.append(k)
    by = collections.defaultdict(list)
    for k in keys:
        by[RD.registered_kind(k)].append(k)
    for kind in sorted(by):
        add(by[kind][0])
        add(by[kind][-1])
    for pred in (lambda k: k[1] == "mutation_blk", lambda k: k[0] == "T15" and k[1] == "mutation_rms",
                 lambda k: k[0] == "T16" and k[1] == "mutation_rms" and k[5] != "control"):
        add(next(k for k in keys if pred(k)))
    for k in keys:
        if k[0] in ("T17", "RC") or RD.registered_kind(k) == "mutation_noop":
            add(k)
    return out, sorted(by)


def b2b_form_mutant():
    """A T16 RMS mutant in B2b part_mutation's own record form (B2b :258-324, its records :292-315): no entries, fails_compare, fails_record,
    mutant, arm, kind, key; "fails" truncated; "caught" the driver's flag."""
    return {"case": "rd4096b", "case_name": "rd4096b", "rci": None, "seed": None, "group": "gauss/w1",
            "mutation": "rms_bwd_mean_g", "control": False, "path": "default", "wgrad": "mm", "variant": "default/mm",
            "info": False, "via": "autograd", "fails": ["dx", "r_bound"], "n_fails": 1, "unwritten": {}, "widen": None,
            "worst": None, "caught": True}


def f2_form_mutant():
    """A T15 RMS mutant in F2 part_mutation's own record form (F2 :582-632): unwritten a list, "fails", no entries."""
    return {"case": "rd4096", "case_name": "rd4096", "rci": None, "seed": None, "group": "gauss/w1", "path": "fast",
            "nan_fill": True, "variant": "fast/nf1", "mutation": "rms_no_eps", "control": False, "info": False,
            "mu_exact": {"runs": 8, "mu1": [5, 0, 0], "mu2": [5, 0, 0]}, "widen": None, "worst": None,
            "fails": ["y", "r_bound"], "n_fails": 1, "unwritten": ["y"], "caught": True}


def with_key_fields(r, suite, cell, variant, mutant):
    """The same record with only the key fields a careless copy would add (still B2b's / F2's form otherwise)."""
    k = [suite, "mutation_rms", cell, "gauss/w1", variant, mutant]
    return dict(r, suite=suite, kind="mutation", part="mutation_rms", cell=cell, arm=variant, mutant=mutant, key=k)


def units_f5():
    u = {}
    tabs = registered_tables()
    paths, fields, norms, runs, dicts = tabs
    binding = RD.path_expect_binding(ER.today_key, ER.expectation, norms, runs, dicts, paths, fields)
    key_fn, expect_fn, fields_fn = binding
    P = RD.path_expect_ok
    # U46 (S3-34 (3); cB5-M1): path_expect_ok with the REAL functions and the registered tables, on JSON-round-tripped
    # records of every kind and every form of today_key: true with the registered binding; false or raising with the literal
    # binding of fix4's T8.4 (today_key and expectation passed as they are), with the run left a tuple, and with expectation
    # called on path_expect_ok's arguments
    ks, kinds_all = selected_keys()
    recs = [real_record(k, tabs) for k in ks]
    kinds = {RD.registered_kind(r["key"]) for r in recs}
    forms = {"lane_arm": any(r["key"][0] in ("T15", "T16") and r["key"][1] != "mutation_rms" for r in recs),
             "rms_variant": any(r["key"][1] == "mutation_rms" for r in recs),
             "t17_run": any(r["key"][0] == "T17" for r in recs), "rc_run": any(r["key"][0] == "RC" for r in recs)}
    n = len(recs)
    OV = RD.OVERRIDES_FN                                   # 3a-I r2a A-1 (b): ts3_verdict's bound lookup
    ok_reg = P(recs, n, key_fn, expect_fn, fields_fn, overrides_fn=OV)[0] is True
    lit = false_or_raises(lambda: P(recs, n, ER.today_key, ER.expectation, fields_fn, overrides_fn=OV)[0])
    tup = false_or_raises(lambda: P(recs, n, lambda r: list(ER.today_key(r, norms, runs)), expect_fn, fields_fn, overrides_fn=OV)[0])
    raw = false_or_raises(lambda: P(recs, n, key_fn, ER.expectation, fields_fn, overrides_fn=OV)[0])
    u["U46_binding_real"] = ok_reg and lit and tup and raw and kinds == set(kinds_all) and len(kinds) == 11 and \
        all(forms.values())
    # U47 (S3-34 (4); cA5-m3, cB5-m4): the stored Tuning fields against the registered fields of the key's arm: a fixed
    # row on an override arm (T15 determinism at bo1 under b16) run with its block field dropped ("auto": b 0 at every site
    # there), and a T15 grid record of the min arm at rd4096 with the default tiles; each is consistent with its own
    # fields (facts = expectation), so only the comparison with the registered fields catches it
    k_det = ["T15", "determinism", "bo1", "fixed", "b16", RD.DET15.index(("bo1", "b16"))]
    k_min = ["T15", "grid", "rd4096", "gauss/w1", "min", 0]
    tk_det = ER.today_key({"suite": "T15", "cell": "bo1", "arm": "b16"}, norms, runs)
    tk_def = ER.today_key({"suite": "T15", "cell": "rd4096", "arm": "default"}, norms, runs)
    f_det_bad = dict(copy.deepcopy(fields[tk_det]), mm_block="auto")
    f_min_bad = dict(copy.deepcopy(fields[ER.today_key({"suite": "T15", "cell": "rd4096", "arm": "min"}, norms, runs)]),
                     mm_rows=copy.deepcopy(fields[tk_def]["mm_rows"]))
    good = [real_record(k_det, tabs), real_record(k_min, tabs)]
    bad_det = real_record(k_det, tabs, f_det_bad)
    bad_min = real_record(k_min, tabs, f_min_bad)
    gap_real = P([bad_det], 1, key_fn, expect_fn, lambda k: f_det_bad, overrides_fn=OV)[0] is True and \
        P([bad_min], 1, key_fn, expect_fn, lambda k: f_min_bad, overrides_fn=OV)[0] is True and \
        bad_det["plan_expect"]["expectation"]["blocked"] == [] and good[0]["plan_expect"]["expectation"]["blocked"] != []
    u["U47_fields_registered"] = P(good, 2, key_fn, expect_fn, fields_fn, overrides_fn=OV)[0] is True and \
        P([bad_det], 1, key_fn, expect_fn, fields_fn, overrides_fn=OV)[0] is False and P([bad_min], 1, key_fn, expect_fn, fields_fn, overrides_fn=OV)[0] is False \
        and P(good, 2, key_fn, expect_fn, lambda k: None, overrides_fn=OV)[0] is False and gap_real
    # U48 (S3-34 (4); cA5-m1, cB5-m6): a record in step 2b's own form (B2b part_mutation, F2 part_mutation), with or without
    # the key fields a copy would add, reads malformed: mutation_form not empty, not caught by a6_rms_caught, an RMS control
    # in B2b's form STOP by rms_control_check; the same mutant in step 3's form (T2.7) reads well formed and caught
    b2b = b2b_form_mutant()
    b2b_k = with_key_fields(b2b, "T16", "rd4096b", "default/mm", "rms_bwd_mean_g")
    f2 = f2_form_mutant()
    f2_k = with_key_fields(f2, "T15", "rd4096", "fast/nf1", "rms_no_eps")
    ctl_b2b = with_key_fields(dict(b2b, mutation="control", control=True, ok=True), "T16", "rd4096b", "default/mm", "control")
    ctl_b2b.pop("caught")
    e3 = grads_only()
    e3["dx"] = ent(ok=False, einf=50.0, reasons=["r_bound"])
    step3 = rms_rec(suite="T16", cell="rd4096b", variant="default/mm", mutant="rms_bwd_mean_g", entries=e3,
                    fails_compare=["dx", "r_bound"])
    mc16 = [["T16", "rms_bwd_mean_g", "rd4096b", "gauss/w1"]]
    with counts_patched({"rms_controls": 1}):
        ctl_stop = RD.a6_rms_controls_ok([ctl_b2b])[0] is False
    u["U48_step2b_form_malformed"] = all(bool(RD.mutation_form(r)) for r in (b2b, b2b_k, f2, f2_k)) and \
        RD.rms_control_check(ctl_b2b)[0] == "STOP" and ctl_stop and \
        RD.a6_rms_caught([dict(b2b_k, arm=v, variant=v, key=[*b2b_k["key"][:4], v, b2b_k["key"][5]])
                          for v in RD.RMS_VARIANTS["T16"]], mc16)[0] is False and \
        not RD.mutation_form(step3) and RD.caught(step3)
    return u


def open_variants_f5():
    """fix5's open forms: {name: ({"__rd__": {RD attribute: replacement}}, target unit)}."""
    V = {}

    def literal_binding(today_key, expectation, *rest):           # fix4's T8.4 text: today_key and expectation as they are
        _kf, _ef, ff = ORIG_BINDING(today_key, expectation, *rest)
        return today_key, expectation, ff
    V["binding_literal"] = ({"__rd__": {"path_expect_binding": literal_binding}}, "U46_binding_real")

    def tuple_run_binding(today_key, expectation, cell_norms, cell_runs, *rest):
        _kf, ef, ff = ORIG_BINDING(today_key, expectation, cell_norms, cell_runs, *rest)
        return (lambda r: list(today_key(r, cell_norms, cell_runs))), ef, ff
    V["binding_tuple_run"] = ({"__rd__": {"path_expect_binding": tuple_run_binding}}, "U46_binding_real")

    def raw_expectation_binding(today_key, expectation, *rest):
        kf, _ef, ff = ORIG_BINDING(today_key, expectation, *rest)
        return kf, expectation, ff
    V["binding_expectation_raw"] = ({"__rd__": {"path_expect_binding": raw_expectation_binding}}, "U46_binding_real")
    V["fields_unchecked"] = ({"__rd__": {"_canon": lambda v: "same"}}, "U47_fields_registered")
    V["mutation_form_trusted"] = ({"__rd__": {"mutation_form": lambda r: []}}, "U48_step2b_form_malformed")
    return V


def run_units(over):
    """fix4: the units under one open form (or none): RD attributes patched for the run, then restored."""
    over = dict(over or {})
    patches = over.pop("__rd__", {})
    old = {k: getattr(RD, k) for k in patches}
    try:
        for k, v in patches.items():
            if v is not None:
                setattr(RD, k, v)
        off = set(RD.COUNT_CHECK_OFF)
        RD.COUNT_CHECK_OFF = off | {"entry_sets"}     # the earlier units read entry sets on a few made-up records
        try:
            u = units(impl(over))
        finally:
            RD.COUNT_CHECK_OFF = off
        u.update(units_f4())
        u.update(units_f5())                          # fix5 (S3-34 (3), (4))
    finally:
        for k, v in old.items():
            setattr(RD, k, v)
    return u


def impl(over=None):
    names = ("classify", "completeness", "entry_sets_equal", "caught", "must_catch_linked", "acting_from_table",
             "all_nonvacuous", "recipe_of", "check_unwritten_only", "check_run_finite", "check_fixed",
             "status_stop_nonratio_ok", "t17_ok", "b7_infer_ok")
    ns = types.SimpleNamespace(**{k: getattr(RD, k) for k in names})
    for k, v in (over or {}).items():
        setattr(ns, k, v)
    return ns


def reading_units_run():
    """units_reading.py main() :1222-1236 (UR-3): the closed units and every open form; the result returned."""
    closed = run_units(None)                                        # fix4 / fix5: the earlier units, units_f4, units_f5
    teeth = {}
    forms = dict(open_variants())
    forms.update(open_variants_f4())
    forms.update(open_variants_f5())
    for name, (over, target) in forms.items():
        try:
            u = run_units(over)
            teeth[name] = {"target": target, "target_false_on_open": u.get(target) is False,
                           "false_units": sorted(k for k, v in u.items() if not v)}
        except Exception as ex:  # noqa: BLE001  an open form that raises is caught too (the unit cannot pass)
            teeth[name] = {"target": target, "target_false_on_open": True, "raised": repr(ex)[:200]}
    out = {"closed": closed, "closed_all_true": all(closed.values()), "n_units": len(closed), "teeth": teeth,
           "every_open_form_caught": all(t["target_false_on_open"] for t in teeth.values())}
    out["all_true"] = out["closed_all_true"] and out["every_open_form_caught"]
    return out


# ================================================================ EXPECT: the expectation units of T2.5
# step3/d/scripts/fix3/units_expect.py :21-138 and :172-173 (the prototype of record), VERBATIM but these named changes:
#   I-1   its header and imports (:1-20) are this file's: ER is ts3_common (above);
#   UE-1  its functions units and open_variants are named expect_units and expect_open_variants here (the reading units'
#         functions hold those names in this module);
#   UE-2  E6 reads the source text of ts3_common's section (4) (its copy of expect_rules.py :19-220, from its marker line to
#         the next section's) in place of expect_rules.py (_expect_rules_text below);
#   UE-3  its main() loop (:147-165) is expect_units_run() below, without the argument, the output guard and the file write.
def _expect_rules_text():
    """UE-2: the text of ts3_common's section (4) (expect_rules.py :19-220, VERBATIM there), from its marker to the next."""
    lines = open(S3.__file__).read().split("\n")
    i0 = next(i for i, ln in enumerate(lines) if ln.startswith("# ====") and "(4) T2.5's expectation" in ln)
    i1 = next(i for i, ln in enumerate(lines) if i > i0 and ln.startswith("# ===="))
    return "\n".join(lines[i0:i1]) + "\n"


FIELDS = {"mm_block": "auto", "mm_block_thr": 3072, "mm_block_auto": 64, "path": "auto", "path_by_kernel": {},
          "fuse_ff2": True, "mm_rows": (32, 64, 32, 4), "acc_max": 16, "bwd_mm": (32, 32, 4, 48)}
TODAY_D4096 = {"ln_mm": "tiled", "ffn": "tiled", "ff2": "tiled", "bwd_ffn": "tiled", "bwd_qkv": "tiled"}
TODAY_SMALL = {"ln_mm": "fast", "ffn": "fast", "ff2": "fast", "bwd_ffn": "fast", "bwd_qkv": "fast"}


def f32_exact(v):
    return struct.unpack("<f", struct.pack("<f", v))[0] == v


def expect_units(E):  # 3a-I r2c UE-1
    u = {}
    # design_K.md K6.3: a gated ff1 blocked by an override shrinks cols 64 -> 32 (RA 1, CA 4); relu keeps 64; bwd_mm keeps 32
    x = E.expectation(dict(d=40, H=3, dh=12, h=90, ffn="qswiglu"), dict(FIELDS, mm_block=16), TODAY_SMALL)
    u["E1_gated_ff1_shrinks"] = x["instances"]["ff1"]["NT"] == 32 and x["instances"]["ff1"]["CA"] == 4 and \
        x["instances"]["qkv"]["NT"] == 64 and x["instances"]["dhid"] == {"M": 32, "RA": 1, "CT": 4, "SG": 4, "BLK": 16}
    # S3-1 (3): "auto" blocks only K > K_thr (3072 stays the chain); design_K.md K7: lhid ff2 3100 / 64 -> n 49, last 32
    y = E.expectation(dict(d=64, H=4, dh=16, h=3100, ffn="qswiglu"), FIELDS, TODAY_SMALL)
    z = E.expectation(dict(d=64, H=1, dh=1024, h=64, ffn="relu"), FIELDS, TODAY_SMALL)
    u["E2_threshold_strict"] = ["ff2", 3100, 64, 49, 32] in y["blocked"] and z["blocked"] == [] and \
        E.rule_block(3072, "auto", 3072, 64) == 0 and E.rule_block(3073, "auto", 3072, 64) == 64
    # S3-1 (4): a fast ffn with a tiled (unfused) ff2 at lhid needs fuse_ff2 False; with fuse_ff2 True the blocked ff2 moves ffn
    w = E.expectation(dict(d=64, H=4, dh=16, h=3100, ffn="qswiglu"), dict(FIELDS, fuse_ff2=False), TODAY_SMALL)
    u["E3_path_rule"] = w["paths"]["ffn"] == "fast" and w["paths"]["ff2"] == "tiled" and y["paths"]["ffn"] == "tiled" and \
        y["paths"]["ff2"] == "tiled" and w["paths"]["bwd_ffn"] == "tiled" and w["paths"]["bwd_qkv"] == "fast"
    # ff2 follows a tiled ffn (config.paths since step 1): lhead's blocked proj moves ffn; ff2 is then tiled with the chain
    v = E.expectation(dict(d=64, H=97, dh=32, h=64, ffn="relu"), dict(FIELDS, fuse_ff2=False), TODAY_SMALL)
    u["E4_ff2_follows_ffn"] = v["paths"]["ffn"] == "tiled" and v["paths"]["ff2"] == "tiled" and \
        v["instances"]["ff2"]["BLK"] == 0 and ["proj", 3104, 64, 49, 32] in v["blocked"]
    # the d 4096 cells: qkv, ff1, dhid, do blocked at 4096 / 64, n 64; nothing shrinks (relu)
    t = E.expectation(dict(d=4096, H=1, dh=64, h=64, ffn="relu"), FIELDS, TODAY_D4096)
    u["E5_d4096"] = sorted(b[0] for b in t["blocked"]) == ["dhid", "do", "ff1", "qkv"] and \
        all(b[3] == 64 and b[4] == 64 for b in t["blocked"]) and t["instances"]["ff1"]["NT"] == 64
    # the deterministic inputs: fixed, exact in float32, in [-1, 1), spread, distinct tags differ; no generator in the module
    a1, a2 = E.det_list(4096, 1), E.det_list(4096, 1)
    b1 = E.det_list(4096, 2)
    src = _expect_rules_text()  # 3a-I r2c UE-2: ts3_common's section (4), its copy of expect_rules.py :19-220
    names = {n.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Name)} | \
        {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute)}
    imports = {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    u["E6_det_inputs"] = a1 == a2 and a1 != b1 and all(f32_exact(v) and -1.0 <= v < 1.0 for v in a1 + b1) and \
        len(set(a1)) > 4000 and min(a1) < -0.99 and max(a1) > 0.99 and not imports and \
        not (names & {"random", "Generator", "manual_seed", "randn", "rand", "seed"})
    # fix3 (S3-32 (1)): the record's row of today's paths, keyed (cell, norm, suite, arm or variant, run); absent -> fails
    D4096 = dict(d=4096, H=1, dh=64, h=64, ffn="relu")
    LHID = dict(d=64, H=4, dh=16, h=3100, ffn="qswiglu")
    plan_d = E.expectation(D4096, FIELDS, TODAY_D4096)
    plan_l = E.expectation(LHID, FIELDS, TODAY_SMALL)
    plan_lt = E.expectation(LHID, dict(FIELDS, path="tiled"), TODAY_SMALL)
    k15 = ("rd4096", "rmsnorm", "T15", "fast/nf0", (2, 3, 1))
    k16 = ("rd4096b", "rmsnorm+b", "T16", "recomp/kernel", (2, 3, 1))
    lane15 = ("rd4096", "rmsnorm", "T15", "default", (2, 3, 1))
    r15 = {"suite": "T15", "part": "mutation_rms", "kind": "mutation", "cell": "rd4096", "arm": "fast/nf0"}
    r16 = {"suite": "T16", "part": "mutation_rms", "kind": "mutation", "cell": "rd4096b", "arm": "recomp/kernel"}
    full = {k15: TODAY_D4096, k16: TODAY_D4096, lane15: TODAY_D4096}
    u["E7_rms_mutation_row"] = E.today_key(r15, NORMS_U, RUNS_U) == k15 and E.today_key(r16, NORMS_U, RUNS_U) == k16 and \
        E.path_check(r15, plan_d, FIELDS, D4096, full, NORMS_U, RUNS_U) == [] and \
        E.path_check(r16, plan_d, FIELDS, D4096, full, NORMS_U, RUNS_U) == [] and \
        E.path_check(r15, plan_d, FIELDS, D4096, {lane15: TODAY_D4096, k16: TODAY_D4096}, NORMS_U, RUNS_U) != [] and \
        E.path_check(r16, plan_d, FIELDS, D4096, {lane15: TODAY_D4096, k15: TODAY_D4096}, NORMS_U, RUNS_U) != []
    k17 = ("lhid@rms", "rmsnorm", "T17", "default", (3, 5, 2))
    lane16 = ("lhid@rms", "rmsnorm", "T16", "default", (3, 5, 2))
    r17 = {"suite": "T17", "part": "model", "kind": "model", "cell": "lhid@rms", "arm": "default"}
    u["E8_t17_row"] = E.today_key(r17, NORMS_U, RUNS_U) == k17 and \
        E.path_check(r17, plan_l, FIELDS, LHID, {k17: TODAY_SMALL, lane16: TODAY_SMALL}, NORMS_U, RUNS_U) == [] and \
        E.path_check(r17, plan_l, FIELDS, LHID, {lane16: TODAY_SMALL}, NORMS_U, RUNS_U) != []
    krc = ("lhid", "layernorm", "RC", "t_tiled", (512, 16, 1))
    lane_t = ("lhid", "layernorm", "T16", "tiled", (3, 5, 2))
    rrc = {"suite": "RC", "part": "refcheck", "kind": "refcheck", "cell": "lhid", "arm": "t_tiled"}
    u["E9_refcheck_row"] = E.today_key(rrc, NORMS_U, RUNS_U) == krc and \
        E.path_check(rrc, plan_lt, dict(FIELDS, path="tiled"), LHID, {krc: TODAY_SMALL, lane_t: TODAY_SMALL}, NORMS_U,
                     RUNS_U) == [] and \
        E.path_check(rrc, plan_lt, dict(FIELDS, path="tiled"), LHID, {lane_t: TODAY_SMALL}, NORMS_U, RUNS_U) != []
    return u


NORMS_U = {"rd4096": "rmsnorm", "rd4096b": "rmsnorm+b", "lhid": "layernorm", "lhid@rms": "rmsnorm"}   # lane_arms.cell_norms
RUNS_U = {"rd4096": (2, 3, 1), "rd4096b": (2, 3, 1), "lhid": (3, 5, 2), "lhid@rms": (3, 5, 2)}       # lane_arms.cell_runs


def expect_open_variants():  # 3a-I r2c UE-1
    V = {}

    def row_tiles_no_shrink(rows, cols, sg, g, acc_max, blocked):
        return ER.row_tiles(rows, cols, sg, g, acc_max, False)
    V["no_shrink"] = ("row_tiles", row_tiles_no_shrink, "E1_gated_ff1_shrinks")

    def rule_block_ge(K, mm_block, thr, b_auto):
        if mm_block == "auto":
            return b_auto if K >= thr else 0
        return int(mm_block)
    V["threshold_ge"] = ("rule_block", rule_block_ge, "E2_threshold_strict")

    def fast_sites_no_ff2(kernel, fused):
        return {"ln_mm": ("qkv",), "ffn": ("proj", "ff1"), "ff2": ("ff2",), "bwd_ffn": ("dhid", "dx2", "do"),
                "bwd_qkv": ("dx1",)}[kernel]
    V["fused_ff2_ignored"] = ("fast_form_sites", fast_sites_no_ff2, "E3_path_rule")

    def tiled_instances_no_follow(paths):
        p = dict(paths)
        return [s for s in ER.tiled_instances(p) if not (s == "ff2" and paths.get("ff2") != "tiled")]
    V["ff2_not_following"] = ("tiled_instances", tiled_instances_no_follow, "E4_ff2_follows_ffn")

    def det_value_float(i, tag, scale_pow2=0):
        return ((ER.det_word(i, tag) / 2.0 ** 31) - 1.0) * 2.0 ** scale_pow2 * 1.0000001
    V["det_not_exact"] = ("det_value", det_value_float, "E6_det_inputs")

    # fix3 (S3-32 (1)): an absent row read as pass, per record kind
    def absent_pass(pred):
        def pc(rec, plan, fields, cell, table, norms, runs):
            if pred(rec) and ER.today_key(rec, norms, runs) not in table:
                return []
            return ORIG_PATH_CHECK(rec, plan, fields, cell, table, norms, runs)
        return pc
    V["absent_pass_rms"] = ("path_check", absent_pass(lambda r: r.get("part") == "mutation_rms"), "E7_rms_mutation_row")
    V["absent_pass_t17"] = ("path_check", absent_pass(lambda r: r.get("suite") == "T17"), "E8_t17_row")
    V["absent_pass_rc"] = ("path_check", absent_pass(lambda r: r.get("suite") == "RC"), "E9_refcheck_row")
    return V


ORIG_DET_LIST = ER.det_list
ORIG_PATH_CHECK = ER.path_check


def expect_units_run():
    """units_expect.py main() :147-165 (UE-3): the closed units and every open form; the result returned."""
    closed = expect_units(ER)
    teeth = {}
    for name, (fn_name, fn, target) in expect_open_variants().items():
        old = getattr(ER, fn_name)
        try:
            setattr(ER, fn_name, fn)
            if fn_name == "det_value":
                ER.det_list = lambda n, tag, scale_pow2=0: [fn(i, tag, scale_pow2) for i in range(n)]
            uu = expect_units(ER)
        except Exception as ex:  # noqa: BLE001
            uu = {target: False, "_raised": repr(ex)[:200]}
        finally:
            setattr(ER, fn_name, old)
            if fn_name == "det_value":
                ER.det_list = types.FunctionType(ORIG_DET_LIST.__code__, ER.__dict__, "det_list")
        teeth[name] = {"target": target, "target_false_on_open": uu.get(target) is False}
    out = {"closed": closed, "closed_all_true": all(closed.values()), "teeth": teeth,
           "every_open_form_caught": all(t["target_false_on_open"] for t in teeth.values())}
    out["all_true"] = out["closed_all_true"] and out["every_open_form_caught"]
    return out


# ================================================================ KEYS: the expectation-table and key check (T8.3 stage 2)
# step3/d/scripts/fix5/keys_check.py :63-223 (the prototype of record), VERBATIM inside keys_check_run but these named changes:
#   I-1   its header, arguments, output guard and imports (:1-62) are this file's; its test modules are the repository's
#         (t15_common, t16_common, t16_metal_bwd, t2b_rms_fwd, t2b_rms_bwd: pinned, unchanged by step 3) in place of UNED's;
#   KC-1  :63 the table is the function's argument table_path (the prototype's --table);
#   KC-2  :138 B6's rows are the function's argument b6_rows_path (the prototype read Wizard/tmp/step3/d/R1/b6run/b6_rows.jsonl);
#   KC-3  :202-203 T2.6's dry enumeration is the function's argument tables_path (the prototype read t_tables_f1r2.json);
#   KC-4  :166 lane_arms' dict RC_ROWS is ts3_common's RC_ROW_OVERRIDES (ts3_common's named change LA-1);
#   KC-5  the result is returned (its print lines :225-230 are not copied).
def keys_check_run(table_path, b6_rows_path, tables_path):
    """keys_check.py :63-223 (the check of record, design_T.md T2.5): -> its result dict (with "pass")."""
    doc = json.load(open(table_path))  # 3a-I r2c KC-1
    if doc.get("mode") != "unedited":
        raise SystemExit("REFUSED: --table must be today_paths.py's table from the unedited tree")
    TABLE = collections.defaultdict(list)
    for i, r in enumerate(doc["rows"]):
        TABLE[(r["cell"], r["norm"], r["suite"], r["arm"], tuple(r["run"]))].append(i)
    SOURCES = [{json.dumps(s, sort_keys=True) for s in rs["stripped"]} for rs in doc["row_sources"]]
    NORMS, RUNS = LA.cell_norms(), LA.cell_runs()
    CELLT = {n: (fl, norm, run, kind) for n, fl, norm, run, kind in LA.lane_table()}

    # ---- fix1 t_tables.main()'s fixed-row lists, copied verbatim (t_tables.py :332-347)
    cl = TT.cells()
    det15 = [(c["label"], a_) for c in cl if c["kind"] == "auto" for a_ in ("default", "tiled")] + \
            [(c, a_) for c in ("bo1", "bo2") for a_ in ("b16", "b8")]
    det16 = [(c["label"], a_) for c in cl if c["kind"] == "auto" for a_ in ("default", "tiled", "mm", "kvar", "tiled_kvar2")] + \
            [(c, a_) for c in ("bo1", "bo2") for a_ in ("b16", "b16mm")]
    comp = [c["label"] for c in cl if c["kind"] == "auto"] + ["bo1", "bo2"]
    tg = [(c["label"], a_) for c in cl if c["kind"] == "auto" for a_ in ("default", "tiled")] + \
         [(c["label"], a_) for c in cl if c["kind"] == "ovr" for a_ in ("b8", "b16", "b64", "b16min")] + \
         [(lab, "default") for lab in ("lim_d4096", "lim_d4096@rms", "lim_H256", "lim_H256@rms", "lim_h65536", "lim_h65536@rms",
                                       "lim_Hdh16384", "lim_Hdh16384@rms")]
    OPCHECK = [("lhid", "default"), ("bo2", "b16")]                                  # design_T.md T2.3


    def arm_ov(cell, suite, arm):
        """The record's own override dict: the lane arm's (lane_arms.arms_of), tiled_kvar2 by B2b det_arms."""
        fl, norm, (B, C, K), kind = CELLT[cell]
        if suite == "T16" and arm == "tiled_kvar2":
            return dict(dict(B2b.det_arms())["tiled_kvar2"])
        g = dict(fl, name=cell, attn_bias=True, ffn_bias=True, lanes=[])
        return dict(LA.arms_of(TC, BW, cell, g, C, K, kind, suite)[arm])


    recs = []      # (record dict, own override dict(s))


    def add(suite, part, kind, cell, arm, ovs, group=None, extra=None):
        r = {"suite": suite, "part": part, "kind": kind, "cell": cell, "arm": arm, "group": group}
        if extra:
            r.update(extra)
        recs.append((r, [dict(o) for o in ovs]))


    for suite, part, cell, g, arm, k in TT.enumerate_records(cl):
        kind = {"limits_run_finite": "run_finite"}.get(part, part)
        if suite == "T16" and arm.endswith("+nan_fill") and part == "grid":
            kind = "unwritten_only"
        add(suite, part, kind, cell, arm, [arm_ov(cell, suite, arm)], g)
    F2_BY = {}
    for cn in F2.MUT_CASES:
        g_, B, C, K, kv = F2.rms_case(cn)
        F2_BY[g_["name"]] = g_
    for cell in LA.RMS_T15_CELLS:
        muts = list(F2.mutants_of(F2_BY[cell]))
        for (p, nf), vname in zip(F2.MUT_VARIANTS, LA.RMS_T15_VARIANTS):
            base = F2.variant_ov(p, nf)
            for grp in TT.RMS_MUT_T15_GROUPS:
                for mu in [None] + muts:
                    add("T15", "mutation_rms", "mutation", cell, vname, [dict(base, **({"debug.mutation": mu} if mu else {}))], grp,
                        {"mutant": mu or "control"})
    noop = []
    for cell in LA.RMS_T16_CELLS:
        for pn, pov in B2b.MUT_PATHS:
            for wm in B2b.WGRAD_MODES:
                vname = f"{pn}/{wm}"
                base = dict(pov, **{"wgrad.mode": wm, "debug.nan_fill": True})
                for grp in TT.RMS_MUT_T16_GROUPS:
                    for mu in (None,) + tuple(B2b.MUT_BWD) + (B2b.ONLOAD,):
                        if mu == B2b.ONLOAD and B2b.onload_applies(pn, wm) is not None:
                            continue
                        add("T16", "mutation_rms", "mutation", cell, vname, [dict(base, **({"debug.mutation": mu} if mu else {}))],
                            grp, {"mutant": mu or "control"})
                if B2b.onload_applies(pn, wm) is not None:
                    noop.append(({"suite": "T16", "part": "mutation_rms", "kind": "mutation", "cell": cell, "arm": vname,
                                  "mutant": B2b.ONLOAD, "noop": True}, [dict(base, **{"debug.mutation": B2b.ONLOAD})]))
    with open(b6_rows_path) as f:  # 3a-I r2c KC-2
        for line in f:
            x = json.loads(line)
            if x["suite"] == "T15":
                rcp = "-"
            else:
                rcp = "INTER" if TC.ill_conditioned(GC.split_group(x["group"])[0]) else "()"
            lane_arm = RD.B6_ARM[(x["suite"], x["arm"], rcp)]
            ov = arm_ov(x["cell"], x["suite"], lane_arm)
            if x["mutant"] != "control":
                ov["debug.mutation"] = x["mutant"]
            add(x["suite"], "mutation_blk", "mutation_control" if x["mutant"] == "control" else "mutation", x["cell"], lane_arm,
                [ov], x["group"], {"mutant": x["mutant"], "block_arm": x["arm"], "recipe": rcp})
    for cell, arm in det15:
        add("T15", "determinism", "fixed", cell, arm, [arm_ov(cell, "T15", arm)])
    for cell, arm in det16:
        o = arm_ov(cell, "T16", arm)
        add("T16", "determinism", "fixed", cell, arm, [o, dict(o, **BW.NF)])
    for suite in ("T15", "T16"):
        for cell in comp:
            arm = "b16" if cell in ("bo1", "bo2") else "default"
            add(suite, "compile", "fixed", cell, arm, [arm_ov(cell, suite, arm)])
    for cell, arm in OPCHECK:
        add("T16", "opcheck", "fixed", cell, arm, [arm_ov(cell, "T16", arm)])
    for cell, arm in tg:
        add("T15", "tgmem", "fixed", cell, arm, [arm_ov(cell, "T15", arm)])
    for cell in LA.T17_CELLS:
        add("T17", "model", "model", cell, "default", [{}])
    for rname, ov in LA.RC_ROW_OVERRIDES.items():  # 3a-I r2c KC-4 (ts3_common LA-1)
        add("RC", "refcheck", "refcheck", LA.RC_CELL, rname, [ov])


    def check(items):
        per_kind = collections.defaultdict(collections.Counter)
        used = collections.Counter()
        missing, extra, not_in_sources = [], [], []
        for r, ovs in items:
            key = ER.today_key(r, NORMS, RUNS)
            idx = TABLE.get(key, [])
            pk = f"{r['suite']}:{r['part']}"
            per_kind[pk]["records"] += 1
            if not idx:
                missing.append(list(key))
                per_kind[pk]["missing"] += 1
                continue
            if len(idx) > 1:
                extra.append(list(key))
                per_kind[pk]["extra"] += 1
                continue
            per_kind[pk]["found"] += 1
            used[idx[0]] += 1
            for o in ovs:
                if json.dumps(LA.strip_block(o), sort_keys=True) not in SOURCES[idx[0]]:
                    not_in_sources.append([list(key), LA.strip_block(o)])
                    per_kind[pk]["tuning_not_in_row_sources"] += 1
        return per_kind, used, missing, extra, not_in_sources


    recs += [(dict(r, kind="mutation_noop"), ovs) for r, ovs in noop]     # fix4 (S3-33 (1)): registered records now
    per_kind, used, missing, extra, nis = check(recs)
    pk_noop, used_noop, miss_noop, extra_noop, nis_noop = check(noop)
    unused = [i for i in range(len(doc["rows"])) if used[i] == 0 and used_noop[i] == 0]
    unused_rows = [doc["rows"][i] for i in unused]
    dup_keys = [list(k) for k, v in TABLE.items() if len(v) > 1]
    registered = {k: sum(v.values()) for k, v in json.load(open(
        tables_path))["dry_enumeration"].items()}  # 3a-I r2c KC-3
    registered["T16:mutation_rms"] += len(noop)                            # fix4: the five no-op rows (S3-33 (1))
    counts = {k: v["records"] for k, v in per_kind.items()}
    res = {"n_records": len(recs), "n_records_registered": sum(registered.values()),
           "counts_equal_registered": counts == registered, "counts": counts, "registered": registered,
           "n_found": sum(v["found"] for v in per_kind.values()), "n_missing": len(missing), "n_extra": len(extra),
           "n_tuning_not_in_row_sources": len(nis), "missing": missing[:20], "extra": extra[:20], "tuning_not_in_sources": nis[:20],
           "per_kind": {k: dict(v) for k, v in sorted(per_kind.items())},
           "noop_rows": {"n": len(noop), "found": sum(v["found"] for v in pk_noop.values()), "missing": miss_noop,
                         "extra": extra_noop, "tuning_not_in_row_sources": nis_noop},
           "n_table_rows": len(doc["rows"]), "n_duplicate_table_keys": len(dup_keys), "n_rows_used": len(doc["rows"]) - len(unused),
           "n_rows_unused": len(unused),
           "rows_unused_by_suite_kind": dict(collections.Counter(f"{r['suite']}:{doc['row_sources'][i]['kind']}"
                                                                  for i, r in zip(unused, unused_rows))),
           "rows_unused": [[r["cell"], r["suite"], r["arm"]] for r in unused_rows],
           "new_rows_used": {k: sum(1 for i, s in enumerate(doc["row_sources"]) if s["kind"] == k and (used[i] or used_noop[i]))
                             for k in ("R15", "R16", "D16", "T17", "RC")},
           "rows_with_one_path_over_sources": sum(1 for s in doc["row_sources"] if s["n_distinct_paths"] == 1)}
    res["pass"] = (res["n_missing"] == 0 and res["n_extra"] == 0 and res["n_tuning_not_in_row_sources"] == 0 and
                   res["n_found"] == res["n_records"] and res["counts_equal_registered"] and res["n_duplicate_table_keys"] == 0 and
                   not miss_noop and not extra_noop and not nis_noop)
    return res  # 3a-I r2c KC-5


# ================================================================ TRACE: the trace check of T12
# step3/d/scripts/fix5/trace_check.py :52-532 (the prototype of record), VERBATIM inside trace_check_run but these named
# changes:
#   I-1   its arguments, output guard and imports (:30-50, :173-174) are this file's (RD ts3_verdict, ER / LA / TT ts3_common);
#   A-1   decisions.md S3-36 (10) (a), (b): 3a-I r2a's adaptation of its dated copy, carried unchanged (lines tagged "3a-I r2a A-1");
#   TC-1  :53 the keys are the function's argument keys_path (the prototype's --keys);
#   TC-2  :55-56 T2.6's tables and B6's rows are the arguments tables_path and b6_rows_path;
#   TC-3  :175-178 the lookups of today's paths and of the registered Tuning fields are ts3_common's literals, JSON round-tripped
#         as the prototype's JSON reads give them;
#   TC-4  :82-85 t_tables' tuples S3_LIMITS and S3_GRID are ts3_common's T_S3_LIMITS and T_S3_GRID (its named change TT-1);
#   TC-5  the result is returned (its output and print lines :533-540 are not copied);
#   TC-6  (2026-12-04) the prototype's local W (the Wizard project's absolute path, never read) is dropped.
def trace_check_run(keys_path, tables_path, b6_rows_path):
    """trace_check.py :52-532 (the check of record, design_T.md T12): -> its result dict (with "pass")."""
    EN = json.load(open(keys_path))  # 3a-I r2c TC-1
    KEYS = [tuple(r["key"]) for r in EN["rows"]]
    TAB = json.load(open(tables_path))  # 3a-I r2c TC-2
    B6ROWS = [json.loads(x) for x in open(b6_rows_path)]  # 3a-I r2c TC-2
    res = {"what": "fix5 trace check (no draw)"}
    P = []

    # ---------------------------------------------------------------- (1) kinds, classes, registered tables
    kind_diff = [[list(k), r["driver_kind"], RD.registered_kind(list(k))] for k, r in zip(KEYS, EN["rows"])
                 if RD.registered_kind(list(k)) != r["driver_kind"]]
    cls_diff = [[list(k), r["cls"], RD.count_class(list(k))] for k, r in zip(KEYS, EN["rows"])
                if RD.count_class(list(k)) != r["cls"].split(":")[0]]
    cc = collections.Counter(RD.count_class(list(k)) for k in KEYS)
    t26 = collections.Counter()
    for v in TAB["dry_enumeration"].values():
        t26.update(v)
    t26 = {("refcheck_info" if k == "info_rows" else k): n for k, n in t26.items()}
    t26["mutation_noop"] = 5
    C = EN["constants"]
    tables_equal = {
        "det15": [list(x) for x in RD.DET15] == C["det15"], "det16": [list(x) for x in RD.DET16] == C["det16"],
        "comp": [c for c, _a in RD.COMP] == C["comp"], "tgmem": [list(x) for x in RD.TGMEM] == C["tgmem"],
        "opcheck": [list(x) for x in RD.OPCHECK] == C["opcheck"], "rc_rows": list(RD.RC_ROWS) == C["rc_rows"],
        "t17_cells": list(RD.T17_CELLS) == C["t17_cells"], "noop_variants": list(RD.NOOP_VARIANTS) == C["noop_variants"],
        "onload_variants": list(RD.ONLOAD_VARIANTS) == C["onload_variants"], "onload": RD.ONLOAD == C["onload"],
        "noop_pair_group": RD.NOOP_PAIR[1] == C["mut_groups_0"],
        "t15_nan_fill_variants": sorted(v for s, v in RD.RMS_NAN_FILL if s == "T15") == sorted(C["rms_t15_variants_nan_fill"]),
        "ill_groups": sorted(RD.ILL_GROUPS) == C["ill_conditioned_all_groups"],
        "rms_groups": list(RD.RMS_GROUPS) == C["rms_groups"],
        "cell_dims": all(RD.SITE_KS[c["label"]] == c["K"] for c in TT.cells()) and all(
            RD.SITE_KS[lab] == TT.site_K(d, H, dh, h, "relu") for lab, _n, d, H, dh, h, _r in TT.T_S3_LIMITS),  # 3a-I r2c TC-4
        "limit_cells": list(RD.LIMIT_CELLS) == [x[0] for x in TT.T_S3_LIMITS],  # 3a-I r2c TC-4
        "grid_cells": list(RD.GRID_CELLS) == [x[0] for x in TT.T_S3_GRID],  # 3a-I r2c TC-4
    }
    res["kinds"] = {"n_keys": len(KEYS), "n_distinct": len(set(KEYS)), "kind_differs": kind_diff[:10], "n_kind_differs": len(kind_diff),
                    "class_differs": cls_diff[:10], "n_class_differs": len(cls_diff), "class_counts": dict(cc),
                    "class_counts_equal_registered": dict(cc) == RD.CLASS_COUNTS, "t26_plus_noop": t26,
                    "class_counts_equal_t26_plus_noop": dict(cc) == t26, "tables_equal": tables_equal}
    if kind_diff or cls_diff or dict(cc) != RD.CLASS_COUNTS or dict(cc) != t26 or not all(tables_equal.values()) or \
            len(set(KEYS)) != len(KEYS) or len(KEYS) != RD.REGISTERED_COUNTS["keys"]:
        P.append("(1) kinds, classes or registered tables")

    # ---------------------------------------------------------------- (2) the layout against t_tables' (t_tables.py :548-569)
    cl = TT.cells()
    pos_t = []
    for c in cl:
        for g in c["groups_t16"]:
            pos_t.append((c["slot"], TT.RMS_GROUPS.index(g)))
    for ci, lab in enumerate(TT.T15_ATLIMIT):
        for j, g in enumerate(TT.LIM_SLOT_GROUPS):
            pos_t.append((16, 4 * ci + j))
    for k in range(TT.LIMITS_ILL_DRAWS):
        for ci, lab in enumerate(TT.LIMITS_ILL_CELLS):
            for j, g in enumerate(TT.LIMITS_ILL_GROUPS):
                pos_t.append((12 + k, 4 * ci + j))
    pos_t += [(17, gi) for gi in range(len(RD.DET15) + len(RD.COMP) + 2 + 6)] + \
        [(18, gi) for gi in range(len(RD.DET16) + len(RD.COMP))] + [(19, gi) for gi in range(17)] + \
        [(20, gi) for gi in range(41)] + [(21, gi) for gi in range(16)]
    pos_k = set()
    no_layout = []
    for k in KEYS:
        p = RD.layout_of(list(k))
        if p is None:
            no_layout.append(list(k))
        else:
            pos_k.update(tuple(x) for x in p)
    reserved_unused = sorted(set(pos_t) - pos_k)
    res["layout"] = {"t_tables_positions": len(pos_t), "t_tables_distinct": len(set(pos_t)), "keys_positions": len(pos_k),
                     "keys_subset_of_t_tables": pos_k <= set(pos_t), "reserved_unused": reserved_unused,
                     "n_reserved_unused": len(reserved_unused), "keys_without_layout": no_layout[:5],
                     "n_without_layout": len(no_layout), "registered": RD.REGISTERED_COUNTS["layout_positions"]}
    if not pos_k <= set(pos_t) or no_layout or len(pos_k) != RD.REGISTERED_COUNTS["layout_positions"] or \
            len(pos_t) != len(set(pos_t)):
        P.append("(2) layout")

    # ---------------------------------------------------------------- (3) B7's table against t_tables'
    tb = RD.b7_table(KEYS)
    tt = {(r["cell"], r["block_arm"], r["site"]): tuple(f for f in RD.TEETH_FORMS if r["teeth"][f]) for r in TAB["b7_table"]}
    forms_k = {row: RD.b7_forms(*row) for row in tb}
    res["b7_table"] = {"rows_keys": len(tb), "rows_t_tables": len(tt), "equal_rows": set(tb) == set(tt),
                       "equal_forms": all(forms_k[r] == tt.get(r) for r in tb),
                       "items_keys": sum(len(v) for v in forms_k.values()), "items_t_tables": sum(len(v) for v in tt.values()),
                       "scope_records": sum(1 for k in KEYS if RD.b7_expected_sites(list(k))),
                       "route_records": sum(1 for k in KEYS if RD.b7_needs_route(list(k))),
                       "scope_split": dict(collections.Counter(f"{k[0]}:{k[1]}" for k in KEYS if RD.b7_expected_sites(list(k)))),
                       "scope_multi_site": sum(1 for k in KEYS if len(RD.b7_expected_sites(list(k))) >= 2),
                       "rows_with_base_item": sum(1 for row in tb if any(
                           RD.b7_expected_sites(list(k)) and (k[2], RD.block_arm(k[4])) == row[:2] and row[2] in
                           RD.b7_expected_sites(list(k)) and (k[3] in RD.BASE_GROUPS if k[2] in RD.GRID_CELLS else k[3] == "gauss/w1")
                           for k in KEYS))}
    if not (res["b7_table"]["equal_rows"] and res["b7_table"]["equal_forms"] and len(tb) == RD.REGISTERED_COUNTS["b7_rows"]
            and res["b7_table"]["items_keys"] == RD.REGISTERED_COUNTS["b7_teeth_items"]
            and res["b7_table"]["rows_with_base_item"] == len(tb)):
        P.append("(3) B7 table")


    # ---------------------------------------------------------------- (4) the synthetic lane
    def hexof(*parts):
        return hashlib.sha256("|".join(str(x) for x in parts).encode()).hexdigest()


    def ent16():
        return {n: {"ok": True, "einf": 0.1, "boundinf": 1.0, "e2": 0.1, "bound2": 1.0, "reasons": [],
                    "e2e": {"ok": True, "einf": 0.1, "boundinf": 1.0, "reasons": []}}
                for n in ("dx", "dln1_w", "dln1_b", "dw_qkv", "db_qkv", "dw_proj", "db_proj", "dln2_w", "dln2_b", "dw1", "db1",
                          "dw2", "db2")}


    def ent15():
        out = {"y": {"ok": True, "einf": 0.1, "boundinf": 1.0, "e2": 0.1, "bound2": 1.0, "reasons": []}}
        for n in ("qkv", "o", "xmid", "u", "hid"):
            out[n] = {"ok": True, "einf": 0.1, "boundinf": 1.0, "e2": 0.1, "bound2": 1.0, "reasons": [],
                      "e2e": {"judged": {"ok": True, "einf": 0.1, "boundinf": 1.0, "reasons": []}}}
        return out


    # fix5 (S3-34 (3), (4)): the REGISTERED binding of path_expect_ok on the real functions (expect_rules = ts3_common's
    # today_key and expectation, verbatim), the registered table of today's paths and the registered Tuning fields; every
    # synthetic record carries the plan_expect a driver writes (the key of today_key in JSON form, the registered fields, the
    # expectation on the registered row, facts equal to it)
    # 3a-I r2c I-1: ER and LA are ts3_common (the top of this file)
    TPATHS = {k: json.loads(json.dumps(v)) for k, v in ER.TODAY_PATH_LOOKUP.items()}    # 3a-I r2c TC-3: ts3_common's literals
    TFIELDS = {k: json.loads(json.dumps(v)) for k, v in ER.TODAY_FIELD_LOOKUP.items()}  # 3a-I r2c TC-3
    CELL_NORMS, CELL_RUNS = LA.cell_norms(), LA.cell_runs()
    CELL_DICTS = {nm: {k: fl[k] for k in ("d", "H", "dh", "h", "ffn")} for nm, fl, _n, _r, _k in LA.lane_table()}
    key_fn, expect_fn, fields_fn = RD.path_expect_binding(ER.today_key, ER.expectation, CELL_NORMS, CELL_RUNS, CELL_DICTS,
                                                          TPATHS, TFIELDS)


    def plan_expect_of(r):
        tk = ER.today_key(r, CELL_NORMS, CELL_RUNS)
        f = copy.deepcopy(TFIELDS[tk])
        exp = ER.expectation(CELL_DICTS[r["cell"]], f, TPATHS[tk])
        return json.loads(json.dumps({"key": [tk[0], tk[1], tk[2], tk[3], list(tk[4])], "fields": f, "facts": copy.deepcopy(exp),
                                      "expectation": exp, "overrides": ER.overrides_of_key(r["key"])}))  # 3a-I r2a A-1 (a)


    def seed_fn(s, g):
        return ["seed-of", s, g]


    def make(k):
        k = list(k)
        suite, part, cell, group, arm, last = k
        rk = RD.registered_kind(k)
        r = {"suite": suite, "part": part, "cell": cell, "group": group, "arm": arm, "kind": rk, "key": k, "path_check": [],
             "info": RD.registered_info({"suite": suite, "group": group, "arm": arm})}
        r["plan_expect"] = plan_expect_of(r)
        pos = RD.layout_of(k)
        r["positions"] = pos
        r["seeds"] = [seed_fn(s, g) for s, g in RD.seed_positions(k)]
        if pos and len(pos) == 1 and suite in ("T15", "T16"):
            r["inputs_sha256"] = hexof(suite, *pos[0])
        if rk in ("mutation", "mutation_control"):
            r["mutant"] = last
        elif rk == "mutation_noop":
            r.update(mutation=last, variant=arm, noop=True, bit_identical=True, ok=True)
            return r
        else:
            r["draw"] = last
        if rk == "fixed":
            fk = RD.fixed_kind_of(suite, part)
            r.update(fixed_kind=fk, compared=["y"], ok=True, **{f: True for f in RD.FIXED_FIELDS[fk]})
            return r
        if rk == "refcheck":
            if arm not in RD.RC_INFO_ROWS:
                r.update(ok_check=True, report={"ok": True, "cases": [{}, {}]}, inputs_sha256=["ab" * 32])
            return r
        if rk == "unwritten_only":
            r.update(unwritten={}, ok=True)
        elif rk == "run_finite":
            r.update(nonfinite={}, dx_present=True, ok=True)
        else:
            e = ent15() if suite == "T15" else ent16()
            if suite == "T17":
                e = {n: {"ok": True, "einf": 0.1, "boundinf": 1.0, "e2": 0.1, "bound2": 1.0, "n": 9, "reasons": []}
                     for n in ("out:cand", "grad:head.w")}
            fc = []
            if rk == "mutation" and last != "control":
                nm = "y" if suite == "T15" else "dx"
                e[nm] = dict(e[nm], ok=False, einf=99.0, reasons=["rb"])
                fc = [nm, "rb"]
            r.update(entries=e, fails_compare=fc, fails_record=[])
            if rk in RD.RATIO_KINDS:
                props = (False, False, False) if rk == "model" else RD.arm_props(suite, arm)
                r["avail"] = RD.T15_AVAIL if suite == "T15" else (list(RD.INTER) if props[1] else [])
                if suite == "T15":
                    r["infer_bit_equal_train"] = True
                    if cell in RD.GATED_CELLS and rk in ("grid", "limits", "limits_ill"):
                        r["gate_bits"] = {"mismatches": 0, "elements": 64}
                if props[0]:
                    r["unwritten"] = {}
                if props[1]:
                    r["functional_vs_autograd_bits_differ"] = []
                if props[2]:
                    r["gate_check"] = {"mismatches": 0, "n": 64, "u_bwd_equals_saved": True}
            elif rk == "mutation":
                nf = RD._nan_fill_of(k)
                if nf:
                    r["unwritten"] = {}
            r["ok"] = not fc
        exp = RD.b7_expected_sites(k)
        if exp:
            barm = RD.block_arm(arm)
            b7 = {}
            for s in exp:
                K = RD.SITE_KS[cell][s]
                b = RD.resolve(K, barm)
                b7[s] = [100, 90, 0, b, RD.nblocks(RD.pad8(K), b)]
            b7["wrong"] = {s: {f: 3 for f in RD.b7_forms(cell, barm, s)} for s in exp}
            if RD.b7_needs_route(k):
                b7["route"] = {"inputs_equal": True}
            r["b7"] = b7
        if RD.a7_scope(k):
            a7 = {"contract": "fast" if arm in RD.FP_FAST_ARMS else "off", "rs1": [4, 4, 0.5], "rs2": [4, 4, 0.5]}
            if (suite == "T15" and arm in RD.T15_A7_ARMS) or (suite == "T16" and arm in RD.T16_A7_ARMS):
                a7.update(xt1=[40, 10, 0], xt2=[40, 10, 0])
            if suite == "T16" and arm in RD.T16_XT_BWD_ARMS:
                a7.update(xt1_bwd=[40, 10, 0], xt2_bwd=[40, 10, 0])
            r["a7"] = a7
        if suite == "T15" and RD.CELL_DIMS[cell][0] == "rmsnorm" and rk in ("grid", "limits", "limits_ill", "mutation_control",
                                                                              "mutation"):
            r["mu_exact"] = {"runs": 8, "mu1": [5, 0, 0], "mu2": [5, 0, 0]}
            if group == "zero_rows":
                r["zero_rows_exact"] = {"runs": 8, "rows": 2, "mu1": [2, 0, 0], "rs1": [2, 0, 0], "xt1": [4, 0, 0]}
        return r


    LANE = [make(k) for k in KEYS]
    by_key = {tuple(r["key"]): r for r in LANE}
    PRED = []
    for x in B6ROWS:
        p = dict(x, block_arm=x["arm"])
        p["key"] = RD.b6_row_key(p)
        p["inputs_sha256"] = by_key[tuple(p["key"])]["inputs_sha256"] if tuple(p["key"]) in by_key else None
        PRED.append(p)
    MC6 = []
    for k in KEYS:
        if k[1] == "mutation_rms" and k[3] == "gauss/w1" and k[5] not in ("control",) and RD.registered_kind(list(k)) == "mutation":
            MC6.append([k[0], k[5], k[2], k[3]])
    MC6 = [list(x) for x in sorted({tuple(x) for x in MC6})]


    def row_verdict(ok_check, rep):
        return {"ok": rep.get("ok") is True, "why": []}


    SEEN = collections.defaultdict(list)
    _orig_count = RD._count_ok


    def _logged(name, n, expected_n):
        SEEN[name].append(n)
        return _orig_count(name, n, expected_n)


    LANE = json.loads(json.dumps(LANE))          # fix5: the records as the verdict reads them (JSON)
    RD._count_ok = _logged
    crit = RD.lane_criteria(LANE, KEYS, PRED, MC6, row_verdict, key_fn, expect_fn, seed_fn, fields_fn,
                            overrides_fn=RD.OVERRIDES_FN)  # 3a-I r2a A-1 (b)
    RD._count_ok = _orig_count


    def _false_or_raises(fn):
        try:
            return fn() is False
        except Exception:  # noqa: BLE001
            return True


    # fix5 (S3-34 (3)): on the whole synthetic lane the registered binding reads true (above); the literal binding of fix4's
    # T8.4, the run left a tuple, and expectation on path_expect_ok's raw arguments each read false or raise
    res["binding"] = {
        "registered_true": crit["path_expect_ok"][0] is True,
        "literal_false_or_raises": _false_or_raises(lambda: RD.path_expect_ok(LANE, None, ER.today_key, ER.expectation,
                                                                              fields_fn, overrides_fn=RD.OVERRIDES_FN)[0]),
        "tuple_run_false_or_raises": _false_or_raises(lambda: RD.path_expect_ok(
            LANE, None, lambda r: list(ER.today_key(r, CELL_NORMS, CELL_RUNS)), expect_fn, fields_fn,
            overrides_fn=RD.OVERRIDES_FN)[0]),
        "raw_expectation_false_or_raises": _false_or_raises(lambda: RD.path_expect_ok(LANE, None, key_fn, ER.expectation,
                                                                                      fields_fn, overrides_fn=RD.OVERRIDES_FN)[0]),
        "n_distinct_fields_read": len({json.dumps(r["plan_expect"]["fields"], sort_keys=True) for r in LANE}),
        "n_rows_read": len({tuple(map(str, r["plan_expect"]["key"])) for r in LANE}),
        "n_blocked_records": sum(1 for r in LANE if r["plan_expect"]["expectation"].get("blocked"))}
    if not all(v is True for k, v in res["binding"].items() if k.endswith(("_true", "_raises"))):
        P.append("(4b) the binding of path_expect_ok")
    res["synthetic_lane"] = {"n_records": len(LANE), "n_pred_rows": len(PRED), "n_a6_must_catch_rows": len(MC6),
                             "fields": {f: v[0] for f, v in crit.items()},
                             "problems": {f: (v[1][:3] if isinstance(v[1], list) else v[1]) for f, v in crit.items() if not v[0]},
                             "counts_seen": {k: sorted(set(v)) for k, v in SEEN.items()}}
    if not all(v[0] for v in crit.values()):
        P.append("(4) synthetic lane: a field false")

    # ---------------------------------------------------------------- (5) the trace: per field its input kinds and count
    J = lambda k: RD._judged(list(k))                                   # noqa: E731
    RK = lambda k: RD.registered_kind(list(k))                          # noqa: E731
    SEL = {   # the trace's own selectors (design_T.md T12 column "records read"), over the dry enumeration
        "records_complete": (lambda k: True, "keys"),
        "layout_ok": (lambda k: True, "layout"),
        "inputs_shared_ok": (lambda k: k[0] in ("T15", "T16") and len(RD.layout_of(list(k)) or []) == 1, "inputs_shared_records"),
        "entry_sets_equal": (lambda k: RK(k) in ("grid", "limits", "limits_ill") and J(k), "entry_sets"),
        "b4_grid_ok": (lambda k: k[0] == "T15" and k[1] == "grid" and RK(k) == "grid" and J(k), "b4_grid"),
        "b5_grid_ok": (lambda k: k[0] == "T16" and k[1] == "grid" and RK(k) == "grid" and J(k), "b5_grid"),
        "status_stop_nonratio_ok": (lambda k: (k[0], k[2], k[3]) in RD.STATUS_STOP_PAIRS and RK(k) in RD.RATIO_KINDS,
                                    "status_stop"),
        "b4_limits_ok": (lambda k: k[0] == "T15" and k[1] == "limits" and J(k), "b4_limits"),
        "b4_limits_ill_ok": (lambda k: k[0] == "T15" and k[1] == "limits_ill" and J(k), "b4_limits_ill"),
        "b5_limits_ok": (lambda k: k[0] == "T16" and k[1] == "limits" and J(k), "b5_limits"),
        "b5_twins_ok": (lambda k: RK(k) == "unwritten_only", "b5_twins"),
        "b5_run_finite_ok": (lambda k: RK(k) == "run_finite", "b5_run_finite"),
        "a4_mu_counted": (lambda k: k[0] == "T15" and k[1] == "grid" and k[2] in RD.A_CELLS and RK(k) == "grid" and J(k),
                          "a4_mu_records"),
        "a4_zero_rows_counted": (lambda k: k[0] == "T15" and k[1] == "grid" and k[2] in RD.A_CELLS and k[3] == "zero_rows"
                                 and k[4] in RD.T15_ZR_ARMS, "a4_zr_records"),
        "a7_bits": (lambda k: RD.a7_scope(list(k)), "a7_scope"),
        "a7_positions": (lambda k: RD.a7_scope(list(k)), "a7_scope"),
        "a7_bound": (lambda k: RD.a7_scope(list(k)), "a7_scope"),
        "a6_rms_controls_ok": (lambda k: k[1] == "mutation_rms" and k[5] == "control", "rms_controls"),
        "a6_rms_zero_rows_counted": (lambda k: k[0] == "T15" and k[1] == "mutation_rms" and k[3] == "zero_rows"
                                     and k[5] == "control", "rms_zero_rows_controls"),
        "a6_rms_noop_identical": (lambda k: RK(k) == "mutation_noop", "noop"),
        "b6_controls_ok": (lambda k: RK(k) == "mutation_control", "b6_controls"),
        "b6_linked": (lambda k: k[1] == "mutation_blk", "b6_pred_rows"),
        "b7_bits": (lambda k: bool(RD.b7_expected_sites(list(k))), "b7_scope"),
        "b7_routes": (lambda k: RD.b7_needs_route(list(k)), "b7_routes"),
        "b7_infer": (lambda k: k[0] == "T15" and RK(k) in RD.B7_INFER_KINDS, "b7_infer"),
        "path_expect_ok": (lambda k: True, "path_expect"),
        "determinism_ok": (lambda k: RK(k) == "fixed" and k[1] == "determinism", "determinism"),
        "compile_ok": (lambda k: RK(k) == "fixed" and k[1] == "compile", "compile"),
        "opcheck_ok": (lambda k: RK(k) == "fixed" and k[1] == "opcheck", "opcheck"),
        "tgmem_ok": (lambda k: RK(k) == "fixed" and k[1] == "tgmem", "tgmem"),
        "t17_ok": (lambda k: RK(k) == "model", "t17"),
        "refcheck_ok": (lambda k: k[0] == "RC" and k[4] not in RD.RC_INFO_ROWS, "refcheck"),
        "info_separate:info_table": (lambda k: k[0] in ("T15", "T16") and RK(k) in RD.RATIO_KINDS and not J(k), "info_table"),
        "info_separate:refcheck_info": (lambda k: k[0] == "RC" and k[4] in RD.RC_INFO_ROWS, "refcheck_info"),
    }
    # TRACE: the registered trace (design_T.md T12): field -> (the registered kinds of its input records, its registered count)
    TRACE = {
        "records_complete": (["fixed", "grid", "limits", "limits_ill", "model", "mutation", "mutation_control", "mutation_noop",
                              "refcheck", "run_finite", "unwritten_only"], 5191),
        "layout_ok": (["fixed", "grid", "limits", "limits_ill", "model", "mutation", "mutation_control", "mutation_noop",
                       "refcheck", "run_finite", "unwritten_only"], 5191),
        "inputs_shared_ok": (["fixed", "grid", "limits", "limits_ill", "mutation", "mutation_control", "mutation_noop",
                              "run_finite", "unwritten_only"], 5143),
        "entry_sets_equal": (["grid", "limits", "limits_ill"], 2826),
        "b4_grid_ok": (["grid"], 796), "b5_grid_ok": (["grid"], 1748), "status_stop_nonratio_ok": (["grid"], 14),
        "b4_limits_ok": (["limits"], 22), "b4_limits_ill_ok": (["limits_ill"], 216), "b5_limits_ok": (["limits"], 44),
        "b5_twins_ok": (["unwritten_only"], 40), "b5_run_finite_ok": (["run_finite"], 3),
        "a4_mu_counted": (["grid"], 162), "a4_zero_rows_counted": (["grid"], 14),
        "a7_bits": (["grid", "limits_ill", "unwritten_only"], 554), "a7_positions": (["grid", "limits_ill", "unwritten_only"], 554),
        "a7_bound": (["grid", "limits_ill", "unwritten_only"], 554),
        "a6_rms_controls_ok": (["mutation"], 106), "a6_rms_zero_rows_counted": (["mutation"], 14),
        "a6_rms_noop_identical": (["mutation_noop"], 5), "b6_controls_ok": (["mutation_control"], 220),
        "b6_linked": (["mutation", "mutation_control"], 1320),
        "b7_bits": (["grid", "limits", "limits_ill", "unwritten_only"], 2490),
        "b7_routes": (["grid", "limits"], 258),
        "b7_infer": (["grid", "limits", "limits_ill", "mutation_control"], 1290),
        "path_expect_ok": (["fixed", "grid", "limits", "limits_ill", "model", "mutation", "mutation_control", "mutation_noop",
                            "refcheck", "run_finite", "unwritten_only"], 5191),
        "determinism_ok": (["fixed"], 64), "compile_ok": (["fixed"], 20), "opcheck_ok": (["fixed"], 2), "tgmem_ok": (["fixed"], 40),
        "t17_ok": (["model"], 2), "refcheck_ok": (["refcheck"], 3),
        "info_separate:info_table": (["grid", "limits", "limits_ill"], 329), "info_separate:refcheck_info": (["refcheck"], 3),
    }
    trace_rows = {}
    for f, (sel, cname) in SEL.items():
        ks = [k for k in KEYS if sel(k)]
        kinds = sorted({RK(k) for k in ks})
        tk, tn = TRACE[f]
        seen = SEEN.get(cname, [])
        if cname == "keys":                    # completeness compares with the registered key set itself (its size)
            seen = [len(set(KEYS))]
        elif cname == "t17":                   # t17_ok compares with the registered T17_KEYS
            seen = [sum(1 for r in LANE if r["suite"] == "T17" and tuple(r["key"]) in RD.T17_KEYS)]
        trace_rows[f] = {"kinds": kinds, "n": len(ks), "trace_kinds": tk, "trace_n": tn, "registered": RD.REGISTERED_COUNTS[cname],
                         "seen_by_reading_code": sorted(set(seen)),
                         "ok": kinds == sorted(tk) and len(ks) == tn == RD.REGISTERED_COUNTS[cname] and len(ks) in seen}
    res["trace"] = trace_rows
    res["trace_all_ok"] = all(v["ok"] for v in trace_rows.values())
    res["registered_counts_not_traced"] = sorted(set(RD.REGISTERED_COUNTS) - {c for _s, c in SEL.values()})
    fields_traced = {f.split(":")[0] for f in SEL}
    res["criteria_fields_without_a_trace_row"] = sorted(f for f in crit if f not in fields_traced and f not in (
        "b7_positions", "b7_teeth", "a6_rms_caught", "b6_must_catch_caught", "info_separate"))
    if not res["trace_all_ok"] or res["criteria_fields_without_a_trace_row"]:
        P.append("(5) trace")

    # ---------------------------------------------------------------- (6) teeth on the synthetic lane: each field can read false
    def flip(field, mutate):
        lane = copy.deepcopy(LANE)
        pred = copy.deepcopy(PRED)
        mc = copy.deepcopy(MC6)
        mutate(lane, pred, mc)
        c = RD.lane_criteria(lane, KEYS, pred, mc, row_verdict, key_fn, expect_fn, seed_fn, fields_fn,
                             overrides_fn=RD.OVERRIDES_FN)  # 3a-I r2a A-1 (b)
        return c[field][0] is False


    def first(lane, pred_):
        for i, r in enumerate(lane):
            if pred_(r):
                return i
        raise KeyError("no record")


    def m_set(pred_, **kw):
        def f(lane, pred, mc):
            lane[first(lane, pred_)].update(kw)
        return f


    def m_drop(pred_):
        def f(lane, pred, mc):
            del lane[first(lane, pred_)]
        return f


    isk = lambda kind: (lambda r: r.get("kind") == kind)                # noqa: E731
    TEETH = {
        "records_complete": m_drop(lambda r: True),
        "layout_ok": m_set(isk("model"), positions=[[17, 32]]),
        "inputs_shared_ok": m_set(lambda r: r["key"][1] == "mutation_blk", inputs_sha256="ee" * 32),
        "entry_sets_equal": lambda lane, pred, mc: lane[first(lane, lambda r: r["kind"] == "grid" and r["suite"] == "T16" and r[
            "info"] is None)]["entries"].pop("dw1"),
        "b4_grid_ok": m_set(lambda r: r["suite"] == "T15" and r["kind"] == "grid" and r["info"] is None, path_check=["x"]),
        "b5_grid_ok": m_set(lambda r: r["suite"] == "T16" and r["kind"] == "grid" and r["info"] is None, fails_record=["x"]),
        "status_stop_nonratio_ok": m_set(lambda r: r["cell"] == "rd4096b" and r["group"] == "outlier" and r["suite"] == "T16",
                                         path_check=["x"]),
        "b4_limits_ok": m_set(lambda r: r["kind"] == "limits" and r["suite"] == "T15", infer_bit_equal_train=False),
        "b4_limits_ill_ok": m_drop(lambda r: r["kind"] == "limits_ill" and r["info"] is None),
        "b5_limits_ok": m_set(lambda r: r["kind"] == "limits" and r["suite"] == "T16", ok=False),
        "b5_twins_ok": m_set(isk("unwritten_only"), unwritten={"dx": 1}, ok=False),
        "b5_run_finite_ok": m_set(isk("run_finite"), dx_present=False, ok=False),
        "a4_mu_counted": m_set(lambda r: r["suite"] == "T15" and r["kind"] == "grid" and r["cell"] == "rd4096", mu_exact=None),
        "a4_zero_rows_counted": m_drop(lambda r: r["suite"] == "T15" and r["kind"] == "grid" and r["group"] == "zero_rows"
                                       and r["cell"] == "rd4096"),
        "a7_bits": lambda lane, pred, mc: lane[first(lane, lambda r: "a7" in r and r["arm"] == "default")]["a7"].__setitem__(
            "xt1", [40, 10, 1]),
        "a7_positions": lambda lane, pred, mc: [r["a7"].__setitem__("xt1_bwd", [40, 0, 0]) for r in lane
                                                if "a7" in r and r["arm"] == "kvar2"],
        "a7_bound": lambda lane, pred, mc: lane[first(lane, lambda r: "a7" in r)]["a7"].__setitem__("rs1", [4, 4, 1.5]),
        "a6_rms_caught": lambda lane, pred, mc: lane[first(lane, lambda r: r["kind"] == "mutation" and r["part"] == "mutation_rms"
                                                           and r["group"] == "gauss/w1" and r["mutant"] != "control")].update(
            entries=ent15() if lane[0]["suite"] == "T15" else ent16(), fails_compare=[]),
        "a6_rms_controls_ok": m_set(lambda r: r["part"] == "mutation_rms" and r.get("mutant") == "control", fails_record=["x"]),
        "a6_rms_zero_rows_counted": m_drop(lambda r: r["part"] == "mutation_rms" and r.get("mutant") == "control"
                                           and r["group"] == "zero_rows" and r["suite"] == "T15"),
        "a6_rms_noop_identical": m_set(isk("mutation_noop"), bit_identical=False),
        "b6_must_catch_caught": lambda lane, pred, mc: lane[first(lane, lambda r: tuple(r["key"]) == tuple(next(
            p["key"] for p in pred if p.get("must_catch"))))].update(entries=ent16() if lane[0] else None, fails_compare=[]),
        "b6_controls_ok": m_set(isk("mutation_control"), fails_record=["x"]),
        "b6_linked": lambda lane, pred, mc: pred[0].update(inputs_sha256="00" * 32),
        "b7_bits": lambda lane, pred, mc: lane[first(lane, lambda r: "b7" in r)]["b7"].pop("wrong"),
        "b7_routes": lambda lane, pred, mc: lane[first(lane, lambda r: "b7" in r and "route" in r["b7"])]["b7"]["route"].update(
            inputs_equal=False),
        "b7_positions": lambda lane, pred, mc: [r["b7"][s].__setitem__(1, 0) for r in lane if "b7" in r and r["cell"] == "lhid"
                                                for s in ("dx2",) if s in r["b7"]],
        "b7_teeth": lambda lane, pred, mc: [r["b7"]["wrong"]["dx2"].__setitem__("pairwise", 0) for r in lane if "b7" in r
                                            and r["cell"] == "lhid" and "dx2" in r["b7"]["wrong"]],
        "b7_infer": m_set(lambda r: r["kind"] == "mutation_control" and r["suite"] == "T15", infer_bit_equal_train=False),
        "path_expect_ok": m_set(isk("mutation_noop"), path_check=["x"]),
        "determinism_ok": m_set(lambda r: r.get("fixed_kind") == "determinism_bwd", bits_equal_nan_fill=False),
        "compile_ok": m_drop(lambda r: r.get("fixed_kind") == "compile"),
        "opcheck_ok": m_set(lambda r: r.get("fixed_kind") == "opcheck", opcheck_passed=False),
        "tgmem_ok": m_set(lambda r: r.get("fixed_kind") == "tgmem", compared=[]),
        "t17_ok": m_set(isk("model"), fails_record=["x"]),
        "refcheck_ok": m_set(lambda r: r["kind"] == "refcheck" and r["arm"] == "tail", ok_check=False),
        "info_separate": m_set(lambda r: r.get("info") == "scores_1e4", info=None),
    }
    teeth = {}
    for f, mut in TEETH.items():
        try:
            teeth[f] = flip(f, mut)
        except Exception as ex:  # noqa: BLE001
            teeth[f] = f"raised {ex!r}"[:200]
    res["teeth"] = teeth
    res["teeth_all_false_on_flip"] = all(v is True for v in teeth.values())
    res["fields_without_teeth"] = sorted(set(crit) - set(TEETH))
    if not res["teeth_all_false_on_flip"] or res["fields_without_teeth"]:
        P.append("(6) teeth")
    res["problems"] = P
    res["pass"] = not P
    return res  # 3a-I r2c TC-5


# ================================================================ B6: the lane's B6 predictor (design_T.md T3.2)
# step3/d/scripts/R1/b6_predict.py :31-49 VERBATIM (MUST, MUT_GROUPS, MUTANTS, acts); its per-draw code (:87-200) in
# b6predict_run with these named changes (its diff against b6_predict.py registered by 3a-I, runs/metal-tfm/step3/i/r2c/verbatim):
#   B6-1  the plan: B6's plan as run (ts3_fwd.B6_PLAN, T15; ts3_bwd.B6_PLAN, T16: the (cell, group, block arm) rows of
#         b6_rows.jsonl's controls), grouped per (suite, cell, group) in plan order, in place of b2_common.plan's draw-0 items;
#         the block arms' overrides are b2_common's ARMS_AUTO / ARMS_OVR dicts (:31-33: auto {}, bN {"mm_block": N});
#   B6-2  the draw: each (suite, cell, group) at its records' position (ts3_common.layout_of of the control key of its lane
#         arm; ts3_fwd.pos_seed on the lane's base), drawn as the driver draws it (T15: t15_common.draw_input, ts3_fwd :668;
#         T16: t16_common.draw_case, ts3_bwd :617), in place of B2's dev-block positions and one draw_case for both suites;
#   B6-3  the cell dict: T1.1's (ts3_fwd.cell_dict), equal field by field to b2_common.cell_dict's (unit cell_dicts);
#   B6-4  every row gains "block_arm" (B6's block arm, its "arm" kept), "key" = ts3_verdict.b6_row_key(row) and
#         "inputs_sha256" = ts3_common.inputs_sha256 of the row's draw (T16 with dy), as the drivers write them;
#   B6-5  no smoke form, no seal check, no --mm-block-auto (b_auto 64 is the registered default; the lane's registration
#         seals its inputs); the output is one deterministic FILE (rows and summary; no time field), written by main().
MUST = 37.5
MUT_GROUPS = ("gauss/w1", "gauss/w1+dyc", "const_rows", "scale_1e-3", "offset_1e4", "zero_rows")   # step 2b's T15 + T16 sets
MUTANTS = ("blk_drop_one", "blk_start_each", "blk_overlap", "blk_none", "blk_drop_last")


def acts(R, shape, ov, mutant):
    """Does the mutant act at this (shape, arm)? From reference.mm_resolve (the generator's resolution) and mm_blocks."""
    res = R.mm_resolve(shape, ov.get("mm_block"), ov.get("mm_block_thr"), ov.get("mm_block_auto"))
    s = R.shape_of(shape)
    bias = {"qkv": s["attn_bias"], "proj": s["attn_bias"], "ff1": s["ffn_bias"], "ff2": s["ffn_bias"]}
    for site, (K, b) in res.items():
        if not b:
            continue
        n = len(R.mm_blocks(R.mm_pad8(K), b))
        if n < 2:
            continue
        if mutant != "blk_start_each" or (site in R.MM_FWD_SITES and bias.get(site)):
            return True
    return False


B6_ARM_OV = {"auto": {}, "b8": {"mm_block": 8}, "b16": {"mm_block": 16}, "b64": {"mm_block": 64}}   # b2_common.py :31-33 (B6-1)


def b6_items(cells_sel=None, groups_sel=None):
    """B6-1: [{suite, cell, group, arms [(block arm, override dict)], lane_arms, keys0 (the control keys), info}] per (suite,
    cell, group) of B6's plan as run, in plan order."""
    out, by = [], {}
    for suite, plan in (("T15", F3.B6_PLAN), ("T16", B3.B6_PLAN)):
        for (cell, grp, barm, la), keys in F3.mutation_blk_plan(plan, suite, cells_sel, groups_sel):
            k = (suite, cell, grp)
            if k not in by:
                by[k] = {"suite": suite, "cell": cell, "group": grp, "arms": [], "lane_arms": [], "keys0": [], "info": False}
                out.append(by[k])
            by[k]["arms"].append((barm, dict(B6_ARM_OV[barm])))
            by[k]["lane_arms"].append(la)
            by[k]["keys0"].append(list(keys[0]))
    return out


def b6_position(it):
    """B6-2: the one position of the item's draw (every arm's control key at the same position), or a problem."""
    pos = [S3.layout_of(list(k)) for k in it["keys0"]]
    if any(p_ is None or len(p_) != 1 for p_ in pos) or len({tuple(p_[0]) for p_ in pos}) != 1:
        raise RuntimeError(f"{it['suite']} {it['cell']} {it['group']}: the arms' control keys are not at one position: {pos}")
    return it["keys0"][0]


def b6predict_dry(cells_sel=None, groups_sel=None):
    """The planned rows of b6predict without a base and without a draw: per item and arm the mutants acts() keeps (B6's acting
    table) and every row's key (b6_row_key); the keys of the registered set they must equal (1,320 rows)."""
    rows, prob = [], []
    for it in b6_items(cells_sel, groups_sel):
        g, (B, C, K) = F3.cell_dict(it["cell"])
        shape = TC.shape_dict(g)
        try:
            b6_position(it)
        except RuntimeError as ex:
            prob.append(str(ex))
        for an, ov in it["arms"]:
            muts = [None] + [m for m in MUTANTS if acts(R, shape, ov, m)]
            for mu in muts:
                r = {"suite": it["suite"], "cell": it["cell"], "group": it["group"], "arm": an, "mutant": mu or "control",
                     "block_arm": an}
                r["key"] = RD.b6_row_key(r)
                rows.append(r)
    return {"ok": not prob and bool(rows), "rows": rows, "n_rows": len(rows), "problems": prob, "n_items": len(
        b6_items(cells_sel, groups_sel))}


def b6predict_run(ci0, cells_sel=None, groups_sel=None):
    """b6_predict.py :87-200 per draw with B6-1 to B6-5: -> {rows, must_catch, ...} (deterministic)."""
    BW.STRICT_ILL[:] = [True]
    GC.STRICT_LN[:] = [True]
    BW.WGRAD_SEL[:] = list(BW.WGRAD_MODES)
    items = b6_items(cells_sel, groups_sel)                                          # 3a-I r2c B6-1
    wgm = R._DF.REF_WGRAD_OF_ARM[R._DF.DEFAULTS["wgrad.mode"]]
    rows, problems = [], []
    for it in items:
        g, (B, C, K) = F3.cell_dict(it["cell"])                                      # 3a-I r2c B6-3
        kv = False
        grp = it["group"]
        shape = TC.shape_dict(g)
        suite = it["suite"]
        try:
            seed = F3.pos_seed(ci0, b6_position(it))                                 # 3a-I r2c B6-2
            if suite == "T15":
                x, p, info = TC.draw_input(g, B, C, K, grp, seed)                    # 3a-I r2c B6-2 (ts3_fwd :668)
                ih = S3.inputs_sha256(F3.x32cpu(x), F3.p32cpu(p))                    # 3a-I r2c B6-4
            else:
                x, p, info, dy = GC.draw_case(g, B, C, K, kv, grp, seed)             # 3a-I r2c B6-2 (ts3_bwd :617)
                ih = S3.inputs_sha256(F3.x32cpu(x), F3.p32cpu(p), dy.detach().float().cpu())   # 3a-I r2c B6-4
            ill = TC.ill_conditioned(GC.split_group(grp)[0])
            if suite == "T15":
                L = TC.arm_lanes(g, B, C, K, kv, {})[0]
                Rf, base_ = FW.reference_set(g, B, C, K, kv, x, p, grp, lanes=L)
                keep = FW.nan_keep(info, B, C, K, kv)
                pool = FW.Pool(g, B, C, K, kv, grp, seed, lanes=L)
            else:
                att = GC.attn_opts({}, g, B, C, K, kv, group=grp)
                Rf, base_ = GC.reference_set(g, B, C, K, kv, x, p, grp, dy, attn=att)
                keep = GC.nan_keep(info, B, C, K, kv)
                pool = GC.Pool(g, B, C, K, kv, grp, seed, attn=att)
            for an, ov in it["arms"]:
                ov = dict(ov)
                muts = [None] + [m for m in MUTANTS if acts(R, shape, ov, m)]
                if len(muts) == 1:
                    continue
                for mu in muts:
                    kw = dict(mm_block=ov.get("mm_block"), mm_block_auto=ov.get("mm_block_auto"), mm_mutation=mu)
                    if suite == "T15":
                        def cand(x_, p_, kw=kw, L=L):
                            fw = R.block_forward_mm(x_.float(), {k: (v.float() if v is not None else None) for k, v in p_.items()},
                                                    shape, B, C, K, kv, attn_lanes=L, **kw)
                            return fw["y"], {k: fw[k] for k in R.SAVED_NAMES if fw.get(k) is not None}
                        y, saved = cand(x, p)
                        fails, met = FW.compare(y, saved, Rf, base_, kv, keep, extra=lambda cand=cand: [
                            (*cand(x_, p_), Rf_, b_, k_) for x_, p_, i_, Rf_, b_, k_ in pool.inputs()])
                        met.pop("_mu_exact", None)
                        met.pop("_zero_rows_exact", None)
                        w_after = FW.seeds_worst(met)
                        met_bd, n_bd = C2b.before_drop(met, "T15")
                        w = FW.seeds_worst(met_bd)
                    else:
                        def cf(x_, p_, dy_, kw=kw, att=att):
                            x32 = x_.float()
                            q32 = {k: (v.float() if v is not None else None) for k, v in p_.items()}
                            fw = R.block_forward_mm(x32, q32, shape, B, C, K, kv, attn_lanes=att["fwd_lanes"], **kw)
                            gr = R.block_backward_mm(fw, x32, q32, shape, B, C, K, dy_.float(), kv,
                                                     attn_renorm=att["attn_renorm"], attn_dsum=att["attn_dsum"],
                                                     attn_lanes=att["attn_lanes"], wgrad_mode=wgm, **kw)
                            out = {k: v for k, v in fw.items() if k in R.SAVED_NAMES and v is not None}
                            out["y"] = fw["y"]
                            out.update({k: v for k, v in gr.items() if torch.is_tensor(v)})
                            out.pop("dhid", None)
                            if not ill:
                                for n in GC.INTER:
                                    out.pop(n, None)
                            return out
                        c = cf(x, p, dy)
                        fails, met = GC.compare(c, Rf, base_, grp, keep=keep, extra=pool.runner(cf),
                                                avail=GC.INTER if ill else ())
                        w_after = GC.worst_ratio(met)
                        met_bd, n_bd = C2b.before_drop(met, "T16")
                        w = GC.worst_ratio(met_bd)
                    r = {"suite": suite, "cell": it["cell"], "group": grp, "arm": an, "mutant": mu or "control",
                         "ratio": w[0], "entry": w[1], "ratio_after_drop": w_after[0], "n_before_drop": n_bd,
                         "fails": list(fails)[:8], "ok": not fails, "info": bool(it["info"])}
                    if mu is not None:
                        r["must_catch"] = bool(r["ratio"] >= MUST) and not r["info"]
                    r["block_arm"] = an                                                # 3a-I r2c B6-4
                    r["key"] = RD.b6_row_key(r)                                        # 3a-I r2c B6-4
                    r["inputs_sha256"] = ih                                            # 3a-I r2c B6-4
                    rows.append(json.loads(json.dumps(r, default=str)))
        except Exception as e:  # noqa: BLE001
            problems.append({"suite": suite, "cell": it["cell"], "group": grp, "error": repr(e)[:300],
                             "tb": traceback.format_exc()[-1500:]})
        print(f"b6 {suite} {it['cell']:16s} {grp:13s}", flush=True)
    mutants = sorted({r["mutant"] for r in rows if r["mutant"] != "control"})
    must = sorted([r["suite"], r["mutant"], r["cell"], r["group"], r["arm"]] for r in rows if r.get("must_catch"))
    per = {m: sum(1 for r in rows if r["mutant"] == m and r.get("must_catch")) for m in mutants}
    ctl = [r for r in rows if r["mutant"] == "control"]
    rows_canon = canon(rows)
    return {"script": "ts3_cpu.py b6predict", "n_rows": len(rows), "rows": rows, "must_catch": must,
            "must_catch_per_mutant": per,
            "every_mutant_has_must_catch": bool(mutants) and set(mutants) == set(MUTANTS) and all(v > 0 for v in per.values()),
            "controls_ok_cpu": all(r["ok"] for r in ctl), "must_catch_threshold": MUST, "problems": problems,
            "rows_sha256": hashlib.sha256(rows_canon.encode()).hexdigest(), "ok": not problems and bool(rows),
            "tree_hashes": C2b.tree_listing_sha()}


# ================================================================ a6predict_rms (design_T.md T3.2)
def a6_plan_rms(ci0, cells_sel=None, groups_sel=None):
    """A copy of t2b_rms_cpu.a6_plan (:966-978) with three named changes: A6-1 the step-3 drivers' RMS mutation plans
    (ts3_fwd.mutation_plan, ts3_bwd.mutation_plan: rd4096 and rd4096b at their step-3 slots, on the lane's block) in place of
    t2b_rms_fwd's / t2b_rms_bwd's; A6-2 "case" = the step-3 cell label (rd4096 or rd4096b, T1.1's s3_label), so that the must-catch rows
    [suite, mutant, cell, group] of part_a6predict carry it (T3.2's named change); A6-3 "info" = step 3's registered
    information (ts3_verdict.registered_info of the group; none for these groups), never t2b_rms_fwd.is_info_r (amendment R
    ends, design_T.md T2.2, T8.6). Seeds: t2b_rms_fwd.block_seed(ci0, the cell's step-3 slot, the group's index), the drivers'
    own (ts3_fwd :583, ts3_bwd :529). With ci0 None (--dry) the items carry no seed."""
    def seed(rci, gi):
        return None if ci0 is None else F2.block_seed(ci0, rci, gi)
    items = []
    for cn, g, B, C, K, kv, rci, grp, gi, muts in F3.mutation_plan(cells_sel, groups_sel):                  # A6-1
        items.append({"suite": "T15", "case": g["s3_label"], "g": g, "BCKkv": [B, C, K, kv], "group": grp,     # A6-2
                      "seed": seed(rci, gi), "mutants": [m for m in muts if m is not None],
                      "info": RD.registered_info({"suite": "T15", "group": grp}) is not None})                 # A6-3
    for cn, g, B, C, K, kv, rci, bg, gi in B3.mutation_plan(cells_sel, groups_sel):                            # A6-1
        items.append({"suite": "T16", "case": g["s3_label"], "g": g, "BCKkv": [B, C, K, kv], "group": bg,      # A6-2
                      "seed": seed(rci, gi), "mutants": list(B3.MUT_BWD) + [B3.ONLOAD],
                      "info": RD.registered_info({"suite": "T16", "group": bg}) is not None})                  # A6-3
    return items


def a6predict_dry(cells_sel=None, groups_sel=None):
    items = a6_plan_rms(None, cells_sel, groups_sel)
    return {"ok": bool(items), "items": [{k: v for k, v in it.items() if k not in ("g", "seed")} for it in items],
            "n_items": len(items), "n_rows": sum(1 + len(it["mutants"]) for it in items)}


# ================================================================ the parts
def part_units(keys_path):
    """T8.3 stage 2 "ts3_cpu --part units" (see the docstring): every unit's result; ok iff every unit is ok."""
    global KEYS_F4
    KEYS_F4 = keys_path                                    # UR-1: selected_keys() reads it (U46)
    keys = registered_keys(keys_path)
    out = {"cell_dicts": unit_cell_dicts(), "b7_tracked": unit_b7_tracked(), "literals": unit_literals()}
    rd = reading_units_run()
    out["reading"] = {"ok": rd["all_true"] is True and rd["n_units"] == 88 and len(rd["teeth"]) == 91, "n_units": rd["n_units"],
                      "n_closed_true": sum(1 for v in rd["closed"].values() if v is True), "n_open_forms": len(rd["teeth"]),
                      "n_open_forms_caught": sum(1 for t in rd["teeth"].values() if t["target_false_on_open"]),
                      "raised": sorted(k for k, t in rd["teeth"].items() if "raised" in t), "result": rd}
    ex = expect_units_run()
    out["expect"] = {"ok": ex["all_true"] is True and len(ex["closed"]) == 9 and len(ex["teeth"]) == 8, "result": ex}
    out["fields_of"] = unit_fields_of(keys)
    ov, true_recs = unit_overrides(keys)
    out["overrides"] = ov
    out["pe_changes"] = unit_pe_changes(true_recs)
    return {"ok": all(v["ok"] is True for v in out.values()), "units": out,
            "summary": {k: v["ok"] for k, v in out.items()}, "keys": keys_path}


def part_keys(table_path, b6_rows_path, tables_path):
    res = keys_check_run(table_path, b6_rows_path, tables_path)
    res["ok"] = res["pass"] is True and res["n_records"] == res["n_found"] == RD.REGISTERED_COUNTS["keys"] and \
        res["noop_rows"]["n"] == res["noop_rows"]["found"] == 5
    return res


def part_trace(keys_path, tables_path, b6_rows_path):
    res = trace_check_run(keys_path, tables_path, b6_rows_path)
    res["ok"] = res["pass"] is True and all(v is True for k, v in res["binding"].items() if k.endswith(("_true", "_raises")))
    return res


# ================================================================ main (step2b design_T.md T2.4 (j))
def check_args(ap, a):
    """The argument refusals (argparse error, exit 2). -> (parts, cells, groups, base or None)."""
    if os.environ.get("SKIP_MPS") != "1":
        ap.error("ts3_cpu.py runs on the CPU only: SKIP_MPS=1 (design_T.md T8.3 stage 2)")
    parts = [p_ for p_ in a.part.split(",") if p_]
    if not parts:
        ap.error("no part given")
    bad = [p_ for p_ in parts if p_ not in PARTS]
    if bad:
        ap.error(f"unknown part(s) {bad}; known: {list(PARTS)}")
    if len(set(parts)) != len(parts):
        ap.error("a part is named twice")
    pred = [p_ for p_ in parts if p_ in PREDICTORS]
    if pred and len(parts) != 1:
        ap.error(f"{pred[0]} runs alone (its --out is the predictor's FILE)")
    known_cells = set(S3.GRID_CELLS) | set(S3.LIMIT_CELLS)
    cs, gs = F2._sel(a.cells), F2._sel(a.groups)
    if (cs or gs) and not pred:
        ap.error("--cells / --groups select the predictors' items only")
    if cs and [c for c in cs if c not in known_cells]:
        ap.error(f"unknown cell(s) {[c for c in cs if c not in known_cells]}")
    if gs and [g_ for g_ in gs if g_ not in S3.RMS_GROUPS]:
        ap.error(f"unknown group(s) {[g_ for g_ in gs if g_ not in S3.RMS_GROUPS]}")
    census = [a.census_record, a.census_sha, a.block]
    if any(v is not None for v in census) and not all(v is not None for v in census):
        ap.error("--census-record, --census-sha and --block go together")
    has_ci0, has_census = a.ci0 is not None, all(v is not None for v in census)
    if a.dry and not pred:
        ap.error("--dry belongs to the predictors (b6predict, a6predict_rms)")
    if (has_ci0 or has_census) and (not pred or a.dry):
        ap.error("a base belongs to a predictor run only (the other parts and --dry draw nothing)")
    if pred and not a.dry and has_ci0 == has_census:
        ap.error("a predictor run needs exactly one base: --ci0 N or --census-record / --census-sha / --block")
    out = os.path.realpath(a.out)
    if out == os.path.realpath(os.path.dirname(TC.ROOT)) or out.startswith(os.path.realpath(os.path.dirname(TC.ROOT)) + os.sep):
        ap.error("--out lies inside the repository (work-order rule 5)")
    rr = F3.runs_root()
    if pred and not a.dry and rr is None:
        ap.error("a predictor run needs WIZARD_ROOT: its file holds seeds and may not land under $WIZARD_ROOT/runs/metal-tfm "
                 "(work-order rule 7), which only WIZARD_ROOT names")
    if pred and not a.dry and (out == os.path.realpath(rr) or out.startswith(os.path.realpath(rr) + os.sep)):
        ap.error("--out lies under runs/metal-tfm, but the predictor's file holds seeds (work-order rule 7)")
    if pred and os.path.exists(a.out):
        ap.error("--out exists: a predictor never overwrites its file")
    if "units" in parts and PT.wizard_root() is None:
        ap.error(f"part units reads the step-3 prototypes under $WIZARD_ROOT/{R1_SCRIPTS} and $WIZARD_ROOT/{E_SCRIPTS}: "
                 "WIZARD_ROOT not set")
    if not pred:                          # the registered inputs are the defaults (records of the Wizard project)
        for opt, reg in (("keys", REG_KEYS), ("paths_table", REG_PATHS_TABLE), ("tables", REG_TABLES), ("b6_rows", REG_B6_ROWS)):
            if getattr(a, opt) is None:
                p = wizard_path(reg[0])
                if p is None:
                    ap.error(f"--{opt.replace('_', '-')} not given and WIZARD_ROOT not set (its registered default is "
                             f"$WIZARD_ROOT/{reg[0]})")
                setattr(a, opt, p)
    missing = [] if pred else [x for x in (a.keys, a.paths_table, a.tables, a.b6_rows) if not os.path.isfile(x)]
    if missing:                           # named since 2026-12-04 (a registered default under $WIZARD_ROOT may be missing)
        ap.error(f"an input file (--keys, --paths-table, --tables, --b6-rows) does not exist: {missing}")
    base = None
    if has_ci0:
        base = a.ci0
    elif has_census:
        try:
            base = F3.census_base(a.census_record, a.census_sha, a.block)
        except (SystemExit, OSError, ValueError, KeyError, TypeError, IndexError) as e:    # an argument refusal: exit 2
            ap.error(f"the census record is refused: {e}")
    return parts, cs, gs, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory; a predictor's output FILE")
    ap.add_argument("--part", default=",".join(DEFAULT_PARTS))
    # the four inputs default to the registered files under $WIZARD_ROOT (check_args resolves them)
    ap.add_argument("--keys", default=None, help="the registered keys in enum_keys' form (keys_f4.json; expect_3.json)")
    ap.add_argument("--paths-table", default=None, help="today_paths.py's table of the unedited tree (row sources)")
    ap.add_argument("--tables", default=None, help="T2.6's dry enumeration and B7's table (t_tables_f1r2.json)")
    ap.add_argument("--b6-rows", default=None, help="B6's rows as run (b6_rows.jsonl)")
    ap.add_argument("--cells", default="", help="predictors: only these step-3 cell labels")
    ap.add_argument("--groups", default="", help="predictors: only these groups")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ci0", type=int, default=None, help="predictors: the block's base (design_T.md T1.3); no default")
    ap.add_argument("--census-record", default=None, help="predictors: the block's census record (the base read from it)")
    ap.add_argument("--census-sha", default=None, help="predictors: the registered sha256 file of the census record")
    ap.add_argument("--block", default=None, choices=("pilot", "lane"), help="predictors: the census table row of the block")
    ap.add_argument("--dry", action="store_true", help="predictors: the planned rows only (no base, no draw)")
    a = ap.parse_args()
    parts, cs, gs, N = check_args(ap, a)
    pred = parts[0] if parts[0] in PREDICTORS else None
    out_dir = F2.set_roots(os.path.dirname(os.path.abspath(a.out)) if pred else a.out)
    if pred:
        t1 = time.time()
        try:
            if a.dry:
                r = b6predict_dry(cs, gs) if pred == "b6predict" else a6predict_dry(cs, gs)
            elif pred == "b6predict":
                r = b6predict_run(N, cs, gs)
            else:
                r = C2b.part_a6predict(N, a6_plan_rms(N, cs, gs), C2b.tree_listing_sha())    # step 2b's predictor, unchanged
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            r = {"ok": False, "error": repr(e)[:800], "tb": traceback.format_exc()[-2000:]}
        r = dict(r, part=pred, dry=bool(a.dry))
        with open(a.out, "w") as f:       # T3.2: the predictor's result alone, deterministic (no time field)
            json.dump(r, f, indent=1, sort_keys=True, default=str)
        print(f"wrote {a.out} records={len(r.get('rows') or r.get('items') or [])} ({round(time.time() - t1, 1)} s)", flush=True)
        return 0
    res = {"driver": "ts3_cpu", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(a), "parts": {},
           "loadavg": os.getloadavg(), **TC.judging_env()}
    res["inputs"] = {"keys": input_record(a.keys, REG_KEYS), "paths_table": input_record(a.paths_table, REG_PATHS_TABLE),
                     "tables": input_record(a.tables, REG_TABLES), "b6_rows": input_record(a.b6_rows, REG_B6_ROWS)}
    fns = {"units": lambda: part_units(a.keys), "keys": lambda: part_keys(a.paths_table, a.b6_rows, a.tables),
           "trace": lambda: part_trace(a.keys, a.tables, a.b6_rows), "a6v": C2b.part_a6v}
    F2.run_parts(res, parts, fns, ())
    res["ok"] = all(isinstance(v, dict) and v.get("ok") is True for v in res["parts"].values())
    F2.write_output(res, out_dir, "ts3_cpu", parts, a.tag)
    return 0


if __name__ == "__main__":
    F2.entry(main)
