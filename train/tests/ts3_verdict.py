"""Step 3 (runs/metal-tfm/step3/decisions.md S3-30 to S3-36; design runs/metal-tfm/step3/d/design_T.md T2b, T2.5, T2.7, T4 (e), T8.4,
T10 round 2, T12): the verdict's reading code of step 3's lanes. Class N (edit list step3/main/edit_sites_3a_merged.json, site
tests/ts3_verdict.py). Written by part 3a-I, label r2a. Standard library and ts3_common only; no draw, no seed, no Metal.

The reading code of record is step3/d/scripts/fix5/ts3_reading.py (since fix5; its docstring, :1-70, names its changes R1 to
R19): its functions and tables, :71 to its end, stand below VERBATIM but for these named hunks of 3a-I (T10 round 2; decisions.md
S3-35 (1), S3-36 (10); each shown by the diff kept under runs/metal-tfm/step3/i/r2a/verbatim):
  V-1  (OP-T13 (b)) path_expect_ok gains a last keyword parameter overrides_fn=None and compares the record's stored
       plan_expect.overrides, as canonical JSON (_canon), with overrides_fn(the record's own key, its field "key", read as it
       stands: overrides_fn returns None for a malformed one); a missing overrides_fn, a key
       without a registered dict or a difference fails closed (V-1a, V-1b); lane_criteria gains the same last keyword parameter
       and passes it on (V-1c, V-1d);
  V-2  after a fields or an overrides difference path_expect_ok records it and goes on to the next record;
  V-3  path_expect_ok calls key_fn under a guard that records a key failure instead of raising.
All three still fail closed. After the copied code: THE BINDING, made once at import (design_T.md T2.5, T8.4; S3-34 (3)):
KEY_FN, EXPECT_FN, FIELDS_FN = path_expect_binding(ts3_common.today_key, ts3_common.expectation, ts3_common.CELL_NORMS,
ts3_common.CELL_RUNS, ts3_common.CELL_DICTS, ts3_common.TODAY_PATH_LOOKUP, ts3_common.TODAY_FIELD_LOOKUP) (path_expect_binding
verbatim), OVERRIDES_FN the lookup of ts3_common's override literals keyed by the record's own key (S3-36 (10) (a)); step 2b's
refcheck_row_verdict imported unchanged from tests/t2b_rms_verdict.py; criteria(...) = lane_criteria with them, the drivers'
block_seed on the lane's base passed in as seed_fn."""
import collections
import json
import math

# ---------------------------------------------------------------- the registered lists (S3-21 (c), (d)); never a pattern
STATUS_STOP_PAIRS = (("T16", "rd4096b", "outlier"),)
PART_T_ENTRIES = (("T16", "rd4096", "outlier", "INTER", "dln1_w"), ("T16", "rd4096", "outlier", "INTER", "dln2_w"),
                  ("T16", "ld4096", "outlier", "INTER", "dln1_w"), ("T16", "ld4096", "outlier", "INTER", "dln2_w"),
                  ("T16", "ld4096b", "outlier", "INTER", "dln1_w"), ("T16", "ld4096b", "outlier", "INTER", "dln2_w"))
INTER = ("du", "dxmid", "do", "dqkv")                          # tests/t16_common.py :59
T15_AVAIL = "-"                                                 # the fixed avail value of every T15 record (B2's rows' form)
HARNESS = ("error", "tb", "needs_impl", "needs-impl")
RATIO_KINDS = ("grid", "limits", "limits_ill", "model", "mutation_control")   # mutation_control: B6's controls (T3.3)
# B6's block arms -> the lane arm that runs the row (b6_predict.py :183-184: recipe () in the well-conditioned groups, INTER in
# the ill-conditioned ones): (suite, block arm, recipe) -> lane arm
B6_ARM = {("T15", "auto", "-"): "default", ("T15", "b8", "-"): "b8", ("T15", "b16", "-"): "b16", ("T15", "b64", "-"): "b64",
          ("T16", "auto", "()"): "default", ("T16", "auto", "INTER"): "default@f", ("T16", "b8", "()"): "b8",
          ("T16", "b8", "INTER"): "b8@f", ("T16", "b16", "()"): "b16", ("T16", "b16", "INTER"): "b16@f",
          ("T16", "b64", "()"): "b64", ("T16", "b64", "INTER"): "b64@f"}
ENTRY_SET_KINDS = ("grid", "limits", "limits_ill")
# R4: per lane arm (design_T.md T2.1, T2.3): (nan_fill, functional, dhid). Every arm of the registered arm list is here; an
# arm that is not is read as STOP.
ARM_PROPS = {
    "default": (False, False, False), "tg": (False, False, False), "f1reg": (False, False, False),
    "split": (False, False, False), "tiled": (False, False, False), "min": (False, False, False),
    "alt": (False, False, False), "b0": (False, False, False), "b8": (False, False, False), "b16": (False, False, False),
    "b64": (False, False, False), "b16min": (False, False, False),
    "default+nan_fill": (True, False, False), "tiled+nan_fill": (True, False, False), "b16+nan_fill": (True, False, False),
    "mm+nan_fill": (True, False, False),
    "T16:default": (False, False, False), "T16:tiled": (False, False, False), "T16:b0": (False, False, False),
    "T16:b8": (False, False, False), "T16:b16": (False, False, False), "T16:b64": (False, False, False),
    "T16:mm": (True, False, False), "T16:tiled_mm": (True, False, False), "T16:kvar": (True, False, False),
    "T16:kvar2": (True, False, False), "T16:tiled_kvar": (True, False, False), "T16:min": (True, False, False),
    "T16:alt": (True, False, False), "T16:fpfast": (True, False, False), "T16:b16mm": (True, False, False),
    "T16:b16min": (True, False, False),
    "T16:default@f": (True, True, False), "T16:tiled@f": (True, True, False), "T16:fpfast_recomp@f": (True, True, False),
    "T16:b16@f": (True, True, False), "T16:b8@f": (True, True, False), "T16:b64@f": (True, True, False),
    "T16:dhid": (True, False, True), "T16:b16dhid": (True, False, True), "T16:b8dhid": (True, False, True),
    "T16:b64dhid": (True, False, True),
}
GATED_CELLS = ("lhid", "lhid@rms", "bo2", "bo2@rms")             # qswiglu cells (design_T.md T1.2)
# R6: the registered information table (design_T.md T2.7 "info"; S3-3: scores_1e4, "b = 0 at one d 4096 cell")
INFO_GROUPS = ("scores_1e4",)
INFO_ARMS = ("b0",)
FP_FAST_ARMS = ("fpfast", "fpfast_recomp@f")                     # B7's bits there are information (design_T.md T4 (d))
T17_KEYS = (("T17", "model", "lhid", "model", "default", 0), ("T17", "model", "lhid@rms", "model", "default", 0))   # R7


def registered_info(rec):
    """R6: the information-table value of a record from the REGISTERED table, never from the record. fix4 (R14): the three
    RefCheck information rows read "refcheck_info" (design_T.md T2.3, T2.7)."""
    if rec.get("suite") == "RC":
        return "refcheck_info" if rec.get("arm") in RC_INFO_ROWS else None
    if rec.get("group") in INFO_GROUPS:
        return "scores_1e4"
    arm = str(rec.get("arm") or "")
    base = arm[:-len("+nan_fill")] if arm.endswith("+nan_fill") else arm
    if base in INFO_ARMS:
        return "b0"
    return None


def arm_props(suite, arm):
    """(nan_fill, functional, dhid) from the registered table; None if the arm is not registered."""
    if suite == "T16":
        v = ARM_PROPS.get("T16:" + arm)
        if v is None and arm.endswith("+nan_fill"):
            v = ARM_PROPS.get(arm)
        return v
    return ARM_PROPS.get(arm)


def recipe_of(rec):
    """R1: 'T15' for a T15 record whose avail is the fixed value; for T16 '()' iff avail is [] and 'INTER' iff the sorted avail
    equals the sorted INTER names; anything else None (read as STOP)."""
    av = rec.get("avail")
    if rec.get("suite") == "T15":
        return "T15" if av == T15_AVAIL else None
    if rec.get("suite") in ("T16", "T17"):
        if not isinstance(av, list):
            return None
        if av == []:
            return "()"
        if sorted(av) == sorted(INTER):
            return "INTER"
    return None


def _finite_pos(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def judged_parts(suite, nm, m):
    """R2: the judged parts of one metrics entry: [(tag, dict)]: the local entry (tag '') when it carries 'ok', and the judged
    end-to-end entry (tag 'e2e:'): T16's flat m['e2e'] when it carries 'ok'; T15's m['e2e']['judged'] (report_only ignored)."""
    out = []
    if "ok" in m:
        out.append(("", m))
    e = m.get("e2e")
    if isinstance(e, dict):
        if suite == "T15":
            j = e.get("judged")
            if isinstance(j, dict):
                out.append(("e2e:", j))
        elif "ok" in e:
            out.append(("e2e:", e))
    return out


def entry_items(entries, suite):
    """The fail items compare writes for the failing entries (local: the name, then its reasons; e2e: 'e2e:' + name, then its
    reasons; tests/t16_common.py :1050-1146, tests/t15_metal_fwd.py :1014-1016, :1098-1100, :1138-1140).
    -> (Counter of items, [failing entry tags], [malformed tags], {tag: entry dict})."""
    items, failing, malformed, where = collections.Counter(), [], [], {}
    for nm, m in entries.items():
        if not isinstance(m, dict):
            continue
        for tag, mm in judged_parts(suite, nm, m):
            where[tag + nm] = mm
            if mm["ok"] is False:
                failing.append(tag + nm)
                items[tag + nm] += 1
                for r in mm.get("reasons") or []:
                    items[str(r)] += 1
            elif mm["ok"] is not True:
                malformed.append(tag + nm)
    return items, failing, malformed, where


def _entry_judged_finite(m):
    """A failing entry is information-eligible only with a finite ratio and finite bounds and no unjudged reason."""
    if any(str(r).startswith("unjudged:") for r in (m.get("reasons") or [])):
        return False
    if not (_finite(m.get("einf")) and _finite_pos(m.get("boundinf"))):
        return False
    if "bound2" in m and m.get("bound2") is not None and not (_finite(m.get("e2")) and _finite_pos(m.get("bound2"))):
        return False
    return True


def record_level(rec):
    """R4: the registered record-level fields of a ratio record, each present with its registered type; -> [failures]."""
    why = []
    suite, arm, cell, kind = rec.get("suite"), rec.get("arm"), rec.get("cell"), rec.get("kind")
    props = arm_props(suite, arm) if kind != "model" else (False, False, False)
    if props is None:
        return [f"arm {arm!r} of {suite} is not registered"]
    nf, fn, dh = props
    need = [("path_check", list)]
    if suite == "T15":
        need.append(("infer_bit_equal_train", bool))
        if cell in GATED_CELLS and kind in ("grid", "limits", "limits_ill"):
            need.append(("gate_bits", dict))
    if nf:
        need.append(("unwritten", dict))
    if fn:
        need.append(("functional_vs_autograd_bits_differ", list))
    if dh:
        need.append(("gate_check", dict))
    for k, typ in need:
        v = rec.get(k, None)
        if k not in rec or v is None or isinstance(v, bool) != (typ is bool) or not isinstance(v, typ):
            why.append(f"record-level field {k} absent or not a {typ.__name__}: {v!r}")
            continue
        if typ is bool:
            if v is not True:
                why.append(f"record-level check {k}: {v!r}")
        elif k in ("gate_bits", "gate_check"):
            mis = v.get("mismatches")
            if not isinstance(mis, int) or isinstance(mis, bool) or mis != 0:
                why.append(f"record-level check {k}: mismatches {mis!r}")
            cnt = v.get("n" if k == "gate_check" else "elements")          # fix4 (aud4-10): the check examined something
            if not isinstance(cnt, int) or isinstance(cnt, bool) or cnt <= 0:
                why.append(f"record-level check {k}: count {cnt!r} not above 0 (vacuous)")
            if k == "gate_check" and cell not in GATED_CELLS and v.get("u_bwd_equals_saved") is not True:
                why.append(f"record-level check {k}: u_bwd_equals_saved {v.get('u_bwd_equals_saved')!r}")
        elif len(v) != 0:
            why.append(f"record-level check {k}: {v!r}")
    return why


def b7_failures(rec):
    """R6: B7's bits of one record (design_T.md T4 (e), (f)): every site's n_mismatch 0 and the route's identity check true.
    An fp_contract-fast arm's bits are information (T4 (d)); a record without "b7" is outside the B7 scope (whether a scope
    record carries it is the chunk check's, T8.3 stage 3, and b7_positions')."""
    if rec.get("arm") in FP_FAST_ARMS or "b7" not in rec:
        return []
    b7 = rec["b7"]
    if not isinstance(b7, dict):
        return [f"b7 malformed: {b7!r}"]
    why = []
    for s, v in b7.items():
        if s == "wrong":
            continue
        if s == "route":
            if not isinstance(v, dict) or v.get("inputs_equal") is not True:
                why.append(f"b7 route identity check: {v!r}")
            continue
        if not (isinstance(v, list) and len(v) == 5 and isinstance(v[2], int) and not isinstance(v[2], bool)):
            why.append(f"b7 {s} malformed: {v!r}")
        elif v[2] != 0:
            why.append(f"b7 {s}: {v[2]} mismatches")
    return why


def classify_info(rec, info):
    """R6 (S3-31 (1)): an information-table record. Criteria (S3-3 without a group condition): the path and tile expectation
    (path_check empty), the T15 inference bits (B7's route for the inference instances), B7's bits on an fp_contract-off arm.
    A failure there, or an absent field of these, is STOP. Everything else is reported by name: information."""
    why = []
    pc = rec.get("path_check")
    if not isinstance(pc, list):
        why.append(f"path_check absent or not a list: {pc!r}")
    elif pc:
        why.append(f"path_check {pc}")
    if rec.get("suite") == "T15" and rec.get("infer_bit_equal_train") is not True:
        why.append(f"infer_bit_equal_train {rec.get('infer_bit_equal_train')!r}")
    why += b7_failures(rec)
    if why:
        return "STOP", why
    rep = [f"info {info}"]
    ent = rec.get("entries")
    if isinstance(ent, dict):
        _items, failing, malformed, _where = entry_items(ent, rec.get("suite"))
        if failing or malformed:
            rep.append(f"information (ratios): failing {failing}, malformed {malformed}")
    else:
        rep.append("information (ratios): entries absent")
    rl = [w for w in record_level(rec) if "path_check" not in w and "infer_bit_equal_train" not in w]
    if rl:
        rep.append(f"information (record-level checks that judge no ratio): {rl}")
    for k in ("a7", "kv_only", "fails_record"):
        if rec.get(k):
            rep.append(f"information ({k}): {rec.get(k)!r}")
    return "information:info_table", rep


def classify(rec):
    """-> (class, why) for a ratio record (kinds grid, limits, limits_ill, model, mutation_control). class: 'ok',
    'information:status_stop', 'information:part_T', 'information:info_table', 'STOP', 'HARNESS'."""
    for k in HARNESS:
        if rec.get(k):
            return "HARNESS", [f"{k} present"]
    for k in ("suite", "kind", "cell", "group", "arm", "info", "ok"):
        if k not in rec:
            return "STOP", [f"field {k} missing"]
    kp = kind_problem(rec)                                          # fix4 R10: the kind of the key, never the record's
    if kp:
        return "STOP", kp
    if rec["kind"] not in RATIO_KINDS:
        return "STOP", [f"kind {rec['kind']!r} is not a ratio kind"]
    info = registered_info(rec)
    if rec["info"] != info:
        return "STOP", [f"info field {rec['info']!r} differs from the registered table ({info!r})"]
    if info is not None:
        return classify_info(rec, info)
    return _classify_ratio(rec)


def _classify_ratio(rec):
    """fix1's classify() body for a judged record (registered info None)."""
    for k in ("avail", "fails_compare", "fails_record", "entries"):
        if k not in rec:
            return "STOP", [f"field {k} missing"]
    fc, fr, ent = rec["fails_compare"], rec["fails_record"], rec["entries"]
    if not isinstance(fc, list) or not isinstance(fr, list) or not isinstance(ent, dict) or not ent:
        return "STOP", ["malformed fails or entries (empty entries never read as ok)"]
    rcp = recipe_of(rec)
    if rcp is None:
        return "STOP", [f"recipe unknown (suite {rec['suite']!r}, avail {rec['avail']!r})"]
    why = record_level(rec)
    items, failing, malformed, where = entry_items(ent, rec["suite"])
    if malformed:
        return "STOP", [f"entries with an ok that is neither true nor false: {malformed}"]
    if not where:
        return "STOP", ["no judged entry"]
    stated_ok = rec["ok"]
    computed_ok = not fc and not fr and not failing and not why
    if stated_ok is not computed_ok:
        return "STOP", [f"stated ok {stated_ok!r} differs from the record's own fields ({computed_ok})"] + why
    if computed_ok:
        return "ok", []
    if fr:
        why.append(f"driver-level fails {fr}")
    leftover = collections.Counter(fc) - items
    missing = items - collections.Counter(fc)
    if leftover or missing:
        why.append(f"fails not explained by the failing entries (multiset): extra {dict(leftover)}, missing {dict(missing)}")
    key3 = (rec["suite"], rec["cell"], rec["group"])
    if why:
        return "STOP", why
    if key3 in STATUS_STOP_PAIRS:
        bad = [f for f in failing if not _entry_judged_finite(where[f])]
        if bad:
            return "STOP", [f"status-stop record with a failing entry that is not a finite judged ratio: {bad}"]
        return "information:status_stop", [f"failing entries {failing}"]
    allowed = {e for s, c, g, r, e in PART_T_ENTRIES if (s, c, g) == key3 and r == rcp}
    if not allowed:
        return "STOP", [f"failing entries {failing} (no information rule applies to {key3} recipe {rcp})"]
    if not failing or any(f not in allowed for f in failing):
        return "STOP", [f"failing entries {failing} outside part T's entries {sorted(allowed)}"]
    bad = [f for f in failing if not _entry_judged_finite(where[f])]
    if bad:
        return "STOP", [f"part T entry not finite or unjudged (fail closed): {bad}"]
    return "information:part_T", [f"failing entries {failing}"]


def check_unwritten_only(rec):
    """R3: a T16 nan_fill twin (step 2b's form, t2b_rms_bwd.py :199-215): judged by unwritten elements alone (and its path
    check). -> ('ok' | 'STOP' | 'HARNESS', why)."""
    for k in HARNESS:
        if rec.get(k):
            return "HARNESS", [f"{k} present"]
    kp = kind_problem(rec)                                          # fix4 R10
    if kp or rec.get("kind") != "unwritten_only":
        return "STOP", kp or ["not an unwritten_only record"]
    u, pc, ok = rec.get("unwritten"), rec.get("path_check"), rec.get("ok")
    if not isinstance(u, dict) or not isinstance(pc, list) or not isinstance(ok, bool):
        return "STOP", [f"fields malformed or absent: unwritten {u!r}, path_check {pc!r}, ok {ok!r}"]
    computed = not u and not pc
    if ok is not computed:
        return "STOP", [f"stated ok {ok!r} differs from its fields"]
    return ("ok", []) if computed else ("STOP", [f"unwritten {u}, path_check {pc}"])


def check_run_finite(rec):
    """R3: T16 at lim_C4096 (t16_metal_bwd.py :583-603's form): every gradient finite and written; dx present."""
    for k in HARNESS:
        if rec.get(k):
            return "HARNESS", [f"{k} present"]
    kp = kind_problem(rec)                                          # fix4 R10
    if kp:
        return "STOP", kp
    nf, dx, pc, ok = rec.get("nonfinite"), rec.get("dx_present"), rec.get("path_check"), rec.get("ok")
    if rec.get("kind") != "run_finite" or not isinstance(nf, dict) or dx is not True and dx is not False \
            or not isinstance(pc, list) or not isinstance(ok, bool):
        return "STOP", [f"fields malformed or absent: nonfinite {nf!r}, dx_present {dx!r}, path_check {pc!r}, ok {ok!r}"]
    computed = not nf and dx is True and not pc
    if ok is not computed:
        return "STOP", [f"stated ok {ok!r} differs from its fields"]
    return ("ok", []) if computed else ("STOP", [f"nonfinite {nf}, dx_present {dx}, path_check {pc}"])


FIXED_FIELDS = {     # R3: the registered fields of the fixed-draw rows (design_T.md T2.7); each a bool that must be True
    "determinism": ("bits_equal_runs", "bits_equal_after_other_work"),
    "determinism_bwd": ("bits_equal_runs", "bits_equal_after_other_work", "bits_equal_nan_fill"),
    "compile": ("compiled_equals_eager",),
    "opcheck": ("opcheck_passed",),
    "tgmem": ("tgmem_equal",),
}


def check_fixed(rec):
    """R3: a fixed-draw row: its registered bool fields all True, its 'compared' list non-empty, its path check empty."""
    for k in HARNESS:
        if rec.get(k):
            return "HARNESS", [f"{k} present"]
    kp = kind_problem(rec)                                          # fix4 R10: kind and fixed_kind of the key
    if kp:
        return "STOP", kp
    fk = rec.get("fixed_kind")
    if fk not in FIXED_FIELDS:
        return "STOP", [f"fixed_kind {fk!r} not registered"]
    why = []
    for f in FIXED_FIELDS[fk]:
        if rec.get(f) is not True:
            why.append(f"{f}: {rec.get(f)!r}")
    if not isinstance(rec.get("compared"), list) or not rec["compared"]:
        why.append("compared list empty or absent")
    if not isinstance(rec.get("path_check"), list) or rec["path_check"]:
        why.append(f"path_check {rec.get('path_check')!r}")
    computed = not why
    if rec.get("ok") is not computed:
        return "STOP", [f"stated ok {rec.get('ok')!r} differs from its fields"] + why
    return ("ok", []) if computed else ("STOP", why)


# ---------------------------------------------------------------- lane-level reading (closing R-3 and K-2)
def completeness(records, registered):
    """Every registered key exactly once; no extra key; no duplicate. -> (ok, problems)."""
    seen = collections.Counter(tuple(r.get("key") or ()) for r in records)
    reg = collections.Counter(tuple(k) for k in registered)
    prob = []
    if not reg:
        prob.append("empty registered set")
    dup = [k for k, n in seen.items() if n > 1]
    miss = [k for k in reg if seen.get(k, 0) == 0]
    extra = [k for k in seen if k not in reg]
    regdup = [k for k, n in reg.items() if n > 1]
    for name, v in (("duplicate", dup), ("missing", miss), ("extra", extra), ("registered twice", regdup)):
        if v:
            prob.append(f"{name}: {sorted(v)[:5]} ({len(v)})")
    return not prob, prob


def entry_sets_equal(records):
    """R5: over the ratio records of the kinds grid, limits and limits_ill only (the parts T15 grid, T15 limits, T15
    limits_ill, T16 grid, T16 limits): the judged-entry name sets (local and judged e2e) of the records of one (suite, part,
    cell, group, recipe, draw) are equal across arms and non-empty, and every record's recipe is known. Information-table
    records (registered_info not None: scores_1e4, the b0 arm) are not read (R6; S3-31 (1)). -> (ok, problems)."""
    by = collections.defaultdict(list)
    n = 0
    for r in records:
        if _rk(r) not in ENTRY_SET_KINDS or registered_info(r) is not None:   # R6: judged records only; R10: the key's kind
            continue
        n += 1
        rc = recipe_of(r)
        sig = frozenset(t + nm for nm, m in (r.get("entries") or {}).items() if isinstance(m, dict)
                        for t, _mm in judged_parts(r.get("suite"), nm, m))
        by[(r.get("suite"), r.get("kind"), r.get("cell"), r.get("group"), rc, r.get("draw"))].append((r.get("arm"), sig))
    prob = [] if n else ["no grid or limit record"]
    if n and not _count_ok("entry_sets", n, REGISTERED_COUNTS["entry_sets"]):       # fix4 R11: its registered count
        prob.append(f"entry sets: {n} judged records, registered {REGISTERED_COUNTS['entry_sets']}")
    for k, lst in by.items():
        sigs = {s for _a, s in lst}
        if len(sigs) != 1 or not next(iter(sigs)) or k[4] is None:
            prob.append(f"{k}: entry sets differ, are empty or the recipe is unknown")
    return not prob, prob


def status_stop_nonratio_ok(records, expected_n=None):
    """R5 (cB-F5; S3-21 OP-5 (a)): every ratio record of a status-stop pair reads 'ok' or 'information:status_stop' by
    classify(); a STOP there (a failure of a check that judges no ratio, or a non-finite / unjudged entry) makes it false.
    False when no such record exists (the lane runs the pair: design_T.md T2b (3)). fix4 (R10, R11; aud4-5): selected by the
    key and its registered kind, and their number equal to the registered count (14)."""
    n_exp = REGISTERED_COUNTS["status_stop"] if expected_n is None else expected_n
    sel = [r for r in records if _key(r) is not None and (_key(r)[0], _key(r)[2], _key(r)[3]) in STATUS_STOP_PAIRS
           and _rk(r) in RATIO_KINDS]
    cls = [classify(r)[0] for r in sel]
    ok = bool(sel) and _count_ok("status_stop", len(sel), n_exp) and all(c in ("ok", "information:status_stop") for c in cls)
    return ok, collections.Counter(cls)


def t17_ok(records):
    """R7 (S3-31 (4), cB2-m1): exactly the registered T17 records (T17_KEYS), each of kind "model" and read "ok" by
    classify(); the record's own ok is never trusted. -> (ok, problems)."""
    sel = [r for r in records if r.get("suite") == "T17"]
    prob = []
    keys = collections.Counter(tuple(r.get("key") or ()) for r in sel)
    if keys != collections.Counter(T17_KEYS):
        prob.append(f"T17 keys {sorted(keys)} != registered {sorted(T17_KEYS)}")
    for r in sel:
        c, w = classify(r)
        if r.get("kind") != "model" or c != "ok":
            prob.append(f"{r.get('key')}: kind {r.get('kind')!r}, classify {c} {w}")
    return not prob, prob


# R9 (fix3; decisions.md S3-32 (3), critic B3's cB3-m2): b7_infer over every T15 record of the kinds grid, limits, limits_ill
# and mutation_control (the information-table records, the nan_fill twins and B6's T15 controls included), with its
# registered count (design_T.md T4 (e), T8.4): T15 grid 880 (796 ratio + 84 information), limits 22, limits_ill 288 (216 + 72),
# B6's T15 controls 100 (t_tables_f1r2.json dry enumeration; b6_rows.jsonl). The T15 mutants (kind mutation) are outside it.
B7_INFER_KINDS = ("grid", "limits", "limits_ill", "mutation_control")
B7_INFER_N = 1290


def b7_infer_ok(records, expected_n=B7_INFER_N):
    """R9: every T15 record of B7_INFER_KINDS carries infer_bit_equal_train True, and their number is the registered one.
    -> (ok, problems)."""
    sel = [r for r in records if _key(r) is not None and _key(r)[0] == "T15" and _rk(r) in B7_INFER_KINDS]   # fix4: the key
    prob = []
    if not _count_ok("b7_infer", len(sel), expected_n):
        prob.append(f"b7_infer: {len(sel)} records, registered {expected_n}")
    for r in sel:
        if r.get("infer_bit_equal_train") is not True:
            prob.append(f"{r.get('key')}: infer_bit_equal_train {r.get('infer_bit_equal_train')!r}")
    return not prob, prob


def caught(rec):
    """A mutant record is caught iff a JUDGED entry fails (finite positive bound; the candidate's error may be infinite) or a
    nan_fill check finds unwritten elements; an unjudged-only failure is no catch; T15's report-only e2e entries and entries
    whose ok is None (pooled runs skipped under stop_on_fail) are no failure (R2)."""
    ent = rec.get("entries") or {}
    for nm, m in ent.items():
        if not isinstance(m, dict):
            continue
        for _tag, mm in judged_parts(rec.get("suite"), nm, m):
            if mm.get("ok") is False and _finite_pos(mm.get("boundinf")) and not any(
                    str(r).startswith("unjudged:") for r in (mm.get("reasons") or [])):
                return True
    u = rec.get("unwritten")
    return isinstance(u, dict) and bool(u)


def must_catch_linked(pred_rows, metal_records):
    """Every must-catch row of the CPU predictor links to exactly one Metal mutation record of the same key, drawn on the same
    inputs (inputs_sha256 equal); every control likewise. -> (ok, problems)."""
    idx = collections.defaultdict(list)
    for r in metal_records:
        idx[tuple(r.get("key") or ())].append(r)
    prob = []
    for p in pred_rows:
        k = tuple(p.get("key") or ())
        lst = idx.get(k, [])
        if len(lst) != 1:
            prob.append(f"{k}: {len(lst)} Metal records")
            continue
        if not p.get("inputs_sha256") or lst[0].get("inputs_sha256") != p.get("inputs_sha256"):
            prob.append(f"{k}: inputs differ from the predictor's")
    if not pred_rows:
        prob.append("no predictor rows")
    return not prob, prob


def acting_from_table(table, key):
    """'acts' is read from the registered table (never from a row's own flag); an absent key is not readable: None."""
    v = table.get(tuple(key))
    return v if isinstance(v, bool) else None


def all_nonvacuous(values, expected_n):
    """all(...) over a collection whose size must equal its registered count, which is above 0."""
    return expected_n > 0 and len(values) == expected_n and all(v is True for v in values)


# =============================================================================================================================
# fix4 (decisions.md S3-33 (1) to (3); the audit aud4; design_T.md T12). Standard library only; no draw.
# ---------------------------------------------------------------- R10 the registered tables of the keys (design_T.md T1, T2)
CELL_DIMS = {   # cell: (norm, d, H, dh, h, ffn), S3_GRID in slot order then S3_LIMITS in T1.1 order (design_T.md T1.1, T1.2)
    "rd4096": ("rmsnorm", 4096, 1, 64, 64, "relu"), "rd4096b": ("rmsnorm", 4096, 1, 64, 64, "relu"),
    "ld4096": ("layernorm", 4096, 1, 64, 64, "relu"), "ld4096b": ("layernorm", 4096, 1, 64, 64, "relu"),
    "lhid": ("layernorm", 64, 4, 16, 3100, "qswiglu"), "lhid@rms": ("rmsnorm", 64, 4, 16, 3100, "qswiglu"),
    "lhead": ("layernorm", 64, 97, 32, 64, "relu"), "lhead@rms": ("rmsnorm", 64, 97, 32, 64, "relu"),
    "bo1": ("layernorm", 40, 3, 12, 90, "relu"), "bo1@rms": ("rmsnorm", 40, 3, 12, 90, "relu"),
    "bo2": ("layernorm", 40, 3, 12, 90, "qswiglu"), "bo2@rms": ("rmsnorm", 40, 3, 12, 90, "qswiglu"),
    "lim_d4096": ("layernorm", 4096, 1, 64, 64, "relu"), "lim_d4096@rms": ("rmsnorm", 4096, 1, 64, 64, "relu"),
    "lim_H256": ("layernorm", 64, 256, 64, 64, "relu"), "lim_H256@rms": ("rmsnorm", 64, 256, 64, 64, "relu"),
    "lim_dh1024": ("layernorm", 64, 1, 1024, 64, "relu"), "lim_dh1024@rms": ("rmsnorm", 64, 1, 1024, 64, "relu"),
    "lim_h65536": ("layernorm", 64, 1, 64, 65536, "relu"), "lim_h65536@rms": ("rmsnorm", 64, 1, 64, 65536, "relu"),
    "lim_Hdh16384": ("layernorm", 64, 16, 1024, 64, "relu"), "lim_Hdh16384@rms": ("rmsnorm", 64, 16, 1024, 64, "relu"),
    "lim_C4096": ("layernorm", 64, 1, 64, 64, "relu")}
GRID_CELLS = ("rd4096", "rd4096b", "ld4096", "ld4096b", "lhid", "lhid@rms", "lhead", "lhead@rms", "bo1", "bo1@rms", "bo2",
              "bo2@rms")                                                      # the slot of a grid cell is its index (T1.3)
LIMIT_CELLS = ("lim_d4096", "lim_d4096@rms", "lim_H256", "lim_H256@rms", "lim_dh1024", "lim_dh1024@rms", "lim_h65536",
               "lim_h65536@rms", "lim_Hdh16384", "lim_Hdh16384@rms", "lim_C4096")
LIMITS_ILL_CELLS = ("rd4096", "rd4096b", "lim_d4096", "lim_d4096@rms", "lim_h65536", "lim_h65536@rms", "lim_Hdh16384",
                    "lim_Hdh16384@rms", "lim_C4096")
RMS_GROUPS = ("gauss/w1", "wiz/w3", "gauss/w1+dyc", "const_rows", "scale_1e3", "scale_1e-3", "offset_1e2", "offset_1e3",
              "offset_1e4", "outlier", "nan", "zero_rows", "scores_1e4", "tiny_rows")      # tests/t15_common.py :2044-2045
LIM_SLOT_GROUPS = ("gauss/w1", "offset_1e4", "scores_1e4")
LIMITS_ILL_GROUPS = ("offset_1e2", "offset_1e4", "outlier", "scores_1e4")
BASE_GROUPS = ("gauss/w1", "wiz/w3", "gauss/w1+dyc")
ILL_GROUPS = ("offset_1e2", "offset_1e3", "offset_1e4", "outlier", "scores_1e4")   # t15c ill_conditioned (b6_predict.py :183)
FIXED_PARTS = ("determinism", "compile", "opcheck", "tgmem")
DET15 = (("rd4096", "default"), ("rd4096", "tiled"), ("rd4096b", "default"), ("rd4096b", "tiled"), ("ld4096", "default"),
         ("ld4096", "tiled"), ("ld4096b", "default"), ("ld4096b", "tiled"), ("lhid", "default"), ("lhid", "tiled"),
         ("lhid@rms", "default"), ("lhid@rms", "tiled"), ("lhead", "default"), ("lhead", "tiled"), ("lhead@rms", "default"),
         ("lhead@rms", "tiled"), ("bo1", "b16"), ("bo1", "b8"), ("bo2", "b16"), ("bo2", "b8"))
DET16 = tuple((c, a) for c in GRID_CELLS[:8] for a in ("default", "tiled", "mm", "kvar", "tiled_kvar2")) + \
    (("bo1", "b16"), ("bo1", "b16mm"), ("bo2", "b16"), ("bo2", "b16mm"))
COMP = tuple((c, "default") for c in GRID_CELLS[:8]) + (("bo1", "b16"), ("bo2", "b16"))   # T15 and T16 compile alike
OPCHECK = (("lhid", "default"), ("bo2", "b16"))
TGMEM = tuple((c, a) for c in GRID_CELLS[:8] for a in ("default", "tiled")) + \
    tuple((c, a) for c in GRID_CELLS[8:] for a in ("b8", "b16", "b64", "b16min")) + \
    tuple((c, "default") for c in ("lim_d4096", "lim_d4096@rms", "lim_H256", "lim_H256@rms", "lim_h65536", "lim_h65536@rms",
                                   "lim_Hdh16384", "lim_Hdh16384@rms"))
FIXED_LISTS = {("T15", "determinism"): DET15, ("T16", "determinism"): DET16, ("T15", "compile"): COMP,
               ("T16", "compile"): COMP, ("T16", "opcheck"): OPCHECK, ("T15", "tgmem"): TGMEM}
T17_CELLS = ("lhid", "lhid@rms")
RC_CELL = "lhid"
RC_ROWS = ("t_default", "t_tiled", "tail", "t_b0", "t_blk_drop_one", "t_blk_start_each")      # lane_arms.RC_ROWS order
RC_INFO_ROWS = ("t_b0", "t_blk_drop_one", "t_blk_start_each")
RC_CHECK_ROWS = ("t_default", "t_tiled")
RMS_VARIANTS = {"T15": ("fast/nf0", "fast/nf1", "tiled/nf0", "tiled/nf1", "tg/nf0", "f1reg/nf0", "split/nf0"),
                "T16": ("default/mm", "default/kernel", "tiled/mm", "tiled/kernel", "recomp/mm", "recomp/kernel")}
RMS_NAN_FILL = {("T15", "fast/nf1"), ("T15", "tiled/nf1")} | {("T16", v) for v in RMS_VARIANTS["T16"]}
RMS_CELLS_BY_SUITE = {"T15": ("rd4096", "rd4096b"), "T16": ("rd4096b",)}
ONLOAD = "rms_onload_no_gain"                                                  # tests/t2b_rms_bwd.py ONLOAD
NOOP_VARIANTS = ("default/mm", "default/kernel", "tiled/mm", "tiled/kernel", "recomp/mm")   # B2b onload_applies not None
ONLOAD_VARIANTS = ("recomp/kernel",)
NOOP_PAIR = ("rd4096b", "gauss/w1")             # S3-33 (1): (rd4096b, the first of step 2b's MUT_GROUPS), rebound
A_CELLS = ("rd4096", "rd4096b")                 # A4, A6, A7 criteria cells (S3-3 B4; T8.4)
T15_A4_ARMS = ("default", "tg", "f1reg", "split", "tiled", "min", "alt", "default+nan_fill", "tiled+nan_fill")
T15_ZR_ARMS = ("default", "tg", "f1reg", "split", "tiled", "min", "alt")
T15_A7_ARMS = T15_A4_ARMS
T16_A7_ARMS = ("default", "tiled", "mm", "tiled_mm", "default@f", "tiled@f", "dhid", "min", "alt", "default+nan_fill",
               "tiled+nan_fill")                # step 3's fp_contract-off save arms at rd4096 and rd4096b (T2.1)
T16_XT_BWD_ARMS = ("kvar2",)
# R11: the registered counts (design_T.md T2.6, T8.4, T12; each checked against the dry enumeration by trace_check.py)
REGISTERED_COUNTS = {
    "keys": 5191, "layout": 5191, "entry_sets": 2826, "b4_grid": 796, "b5_grid": 1748, "status_stop": 14, "b4_limits": 22, "b4_limits_ill": 216, "b5_limits": 44,
    "b5_twins": 40, "b5_run_finite": 3, "info_table": 329, "refcheck_info": 3, "b6_controls": 220, "b6_pred_rows": 1320,
    "determinism": 64, "compile": 20, "opcheck": 2, "tgmem": 40, "t17": 2, "refcheck": 3, "rms_controls": 106,
    "rms_zero_rows_controls": 14, "noop": 5, "path_expect": 5191, "b7_infer": 1290, "b7_scope": 2490, "b7_routes": 258,
    "b7_rows": 138, "b7_teeth_items": 370, "a7_scope": 554, "a4_mu_records": 162, "a4_zr_records": 14,
    "inputs_shared_records": 5143, "layout_positions": 479}     # 479 drawn of T1.3's 493 reserved positions (T12)
CLASS_COUNTS = {"ratio": 2812, "info_table": 329, "status_stop": 14, "unwritten_only": 40, "run_finite": 3, "mutation": 1854,
                "mutation_noop": 5, "fixed": 131, "refcheck_info": 3}
COUNT_CHECK_OFF = set()          # units only: an open form switches one field's count check off (units_reading.py)


def _count_ok(name, n, expected_n):
    """R11: a field's input count against its registered count (above 0)."""
    if name in COUNT_CHECK_OFF:
        return True
    return isinstance(expected_n, int) and expected_n > 0 and n == expected_n


def _key(rec):
    k = rec.get("key") if isinstance(rec, dict) else None
    return k if isinstance(k, list) and len(k) == 6 else None


def _t_record_class(suite, part, cell, group, arm):
    """t_tables.record_class (step3/d/scripts/fix1/t_tables.py :179-192), copied verbatim (INFO_GROUPS there: scores_1e4,
    tiny_rows)."""
    if part == "limits_run_finite":
        return "run_finite"
    if suite == "T16" and arm.endswith("+nan_fill"):
        return "unwritten_only"
    if group in ("scores_1e4", "tiny_rows"):
        return "info_table:scores_1e4"
    base = arm.split("+")[0] if arm.endswith("+nan_fill") else arm
    if base == "b0":
        return "info_table:b0"
    if (suite, cell, group) in STATUS_STOP_PAIRS:
        return "status_stop"
    return "ratio"


def registered_kind(key):
    """R10: the kind of a record from its KEY (design_T.md T2.7), never from the record; None for a key of no registered form."""
    if not (isinstance(key, (list, tuple)) and len(key) == 6):
        return None
    suite, part, cell, group, arm, last = key
    if suite == "T17":
        return "model" if part == "model" else None
    if suite == "RC":
        return "refcheck" if part == "refcheck" else None
    if suite not in ("T15", "T16") or not isinstance(arm, str):
        return None
    if part in ("grid", "limits", "limits_ill", "limits_run_finite"):
        c = _t_record_class(suite, part, cell, group, arm)
        if c == "run_finite":
            return "run_finite"
        if c == "unwritten_only":
            return "unwritten_only" if part == "grid" else None
        return part
    if part == "mutation_blk":
        return "mutation_control" if last == "control" else "mutation"
    if part == "mutation_rms":
        return "mutation_noop" if (suite == "T16" and last == ONLOAD and arm in NOOP_VARIANTS) else "mutation"
    if part in FIXED_PARTS:
        return "fixed"
    return None


def fixed_kind_of(suite, part):
    """R10: the registered fixed_kind of a fixed row (design_T.md T2.7)."""
    if part == "determinism":
        return "determinism" if suite == "T15" else "determinism_bwd"
    return part if part in ("compile", "opcheck", "tgmem") else None


def _rk(rec):
    k = _key(rec)
    return registered_kind(k) if k is not None else None


def kind_problem(rec):
    """R10 (aud4-5): the record's own fields against its key: suite, part, cell, group, arm equal the key's; the draw (grid,
    limit, model, fixed and RefCheck rows), the mutant (mutation kinds) or the mutation and variant (no-op rows) equal the
    key's last field; kind equal to registered_kind(key); fixed_kind equal to fixed_kind_of. -> [problems] ([] = consistent)."""
    k = _key(rec)
    if k is None:
        return [f"key absent or malformed: {rec.get('key')!r}"]
    why = []
    for i, f in enumerate(("suite", "part", "cell", "group", "arm")):
        if rec.get(f) != k[i]:
            why.append(f"{f} {rec.get(f)!r} differs from the key's {k[i]!r}")
    rk = registered_kind(k)
    if rk is None or rec.get("kind") != rk:
        why.append(f"kind {rec.get('kind')!r} differs from the key's registered kind {rk!r}")
    if rk in ("mutation", "mutation_control"):
        if rec.get("mutant") != k[5]:
            why.append(f"mutant {rec.get('mutant')!r} differs from the key's {k[5]!r}")
    elif rk == "mutation_noop":
        if rec.get("mutation") != k[5] or rec.get("variant") != k[4]:
            why.append("no-op row: mutation or variant differs from the key")
    elif rec.get("draw") != k[5]:
        why.append(f"draw {rec.get('draw')!r} differs from the key's {k[5]!r}")
    if rk == "fixed" and rec.get("fixed_kind") != fixed_kind_of(k[0], k[1]):
        why.append(f"fixed_kind {rec.get('fixed_kind')!r} differs from the registered {fixed_kind_of(k[0], k[1])!r}")
    return why


def count_class(key):
    """R11: the counting class of a key (design_T.md T2.6; the chunk check's counts per class), from the key alone."""
    rk = registered_kind(key)
    if rk is None:
        return None
    suite, part, cell, group, arm, last = key
    if part in ("grid", "limits", "limits_ill", "limits_run_finite"):
        return _t_record_class(suite, part, cell, group, arm).split(":")[0]
    if rk in ("mutation", "mutation_control"):
        return "mutation"
    if rk == "mutation_noop":
        return "mutation_noop"
    if rk == "refcheck":
        return "refcheck_info" if arm in RC_INFO_ROWS else "fixed"
    return "fixed"                     # fixed rows and T17's model records (counted in "fixed", read by classify)


def class_counts(records):
    """R11: the chunk check's counts per class by the registered classifier (never the record's kind or info field)."""
    return collections.Counter(count_class(_key(r)) if _key(r) is not None else None for r in records)


def class_counts_ok(records, expected=None):
    exp = CLASS_COUNTS if expected is None else expected
    got = class_counts(records)
    if "class_counts" in COUNT_CHECK_OFF:
        return True, {}
    return dict(got) == dict(exp), {"got": dict(got), "registered": dict(exp)}


# ---------------------------------------------------------------- R12 the block layout (design_T.md T1.3)
def layout_of(key):
    """R12: the positions [[slot, gi], ...] a key's record draws from (T1.3); [] for tgmem (no draw); None for a key outside
    the layout (read as a failure)."""
    if registered_kind(key) is None:
        return None
    suite, part, cell, group, arm, last = key
    try:
        if part in ("grid", "mutation_rms", "mutation_blk") and cell in GRID_CELLS:
            return [[GRID_CELLS.index(cell), RMS_GROUPS.index(group)]]
        if part in ("limits", "limits_run_finite", "mutation_blk") and cell in LIMIT_CELLS:
            return [[16, 4 * LIMIT_CELLS.index(cell) + LIM_SLOT_GROUPS.index(group)]]
        if part == "limits_ill" and isinstance(last, int) and 0 <= last < 4:
            return [[12 + last, 4 * LIMITS_ILL_CELLS.index(cell) + LIMITS_ILL_GROUPS.index(group)]]
        if part in FIXED_PARTS:
            lst = FIXED_LISTS.get((suite, part))
            if lst is None or not isinstance(last, int) or not 0 <= last < len(lst) or lst[last] != (cell, arm):
                return None
            if part == "tgmem":
                return []
            if suite == "T15":
                off = {"determinism": 0, "compile": len(DET15)}[part]
                return [[17, off + last]]
            if part == "opcheck":
                return [[17, len(DET15) + len(COMP) + last]]
            off = {"determinism": 0, "compile": len(DET16)}[part]
            return [[18, off + last]]
        if suite == "T17" and cell in T17_CELLS and last == 0:
            j = T17_CELLS.index(cell)
            base = len(DET15) + len(COMP) + len(OPCHECK)
            return [[17, base + 3 * j + k] for k in range(3)]
        if suite == "RC" and cell == RC_CELL and arm in RC_ROWS and last == RC_ROWS.index(arm):
            if arm == "tail":
                return [[21, i] for i in range(16)]
            return [[19, i] for i in range(17)] + [[20, i] for i in range(41)]
    except ValueError:
        return None
    return None


def seed_positions(key):
    """R12: the positions whose seeds a record states ("seeds"): every position of a single draw and of T17's three
    generators; RefCheck's first position only (TUNE_CHECK_SEED := (19, 0); TUNE_CHECK_LONG_SEED := (21, 0); the other
    positions are reached by RefCheck's own offsets, EREG 2 (e)); none for tgmem."""
    pos = layout_of(key)
    if pos is None:
        return None
    return pos[:1] if key[0] == "RC" else pos


def layout_ok(records, registered_keys, seed_fn=None):
    """R12 (aud4-4): every record's "positions" equal layout_of(its key) (the record's own value compared, never trusted),
    T17's and RefCheck's lists and tgmem's [] included; with seed_fn (the drivers' block_seed on the lane's base, bound by
    ts3_verdict) every record's "seeds" equal seed_fn at its seed positions; the registered positions are distinct per draw
    and lie inside the block, their number the registered one; the record count the registered one. -> (ok, problems)."""
    prob = []
    reg_pos = set()
    for k in registered_keys:
        p = layout_of(list(k))
        if p is None:
            prob.append(f"registered key without a layout: {list(k)}")
            continue
        reg_pos.update(tuple(x) for x in p)
    if not _count_ok("layout_positions", len(reg_pos), REGISTERED_COUNTS["layout_positions"]):
        prob.append(f"registered positions {len(reg_pos)}, registered {REGISTERED_COUNTS['layout_positions']}")
    if any(not (0 <= s < 22 and 0 <= g < 64) for s, g in reg_pos):
        prob.append("a registered position outside the block")
    n = 0
    for r in records:
        k = _key(r)
        exp = layout_of(k) if k is not None else None
        if exp is None:
            prob.append(f"{r.get('key')}: no layout")
            continue
        n += 1
        if r.get("positions") != exp:
            prob.append(f"{k}: positions {r.get('positions')!r} != layout {exp}")
        if seed_fn is not None:
            want = [seed_fn(s, g) for s, g in seed_positions(k)]
            if r.get("seeds") != want:
                prob.append(f"{k}: seeds differ from the layout's")
    if not _count_ok("layout", n, REGISTERED_COUNTS["layout"]):
        prob.append(f"layout: {n} records, registered {REGISTERED_COUNTS['layout']}")
    return not prob, prob


# ---------------------------------------------------------------- R13 B7 (design_T.md T4)
SITES = ("qkv", "proj", "ff1", "ff2", "dhid", "dx2", "do", "dx1")
FWD_SITES = ("qkv", "proj", "ff1", "ff2")
ARM_BLOCK = {"b8": 8, "b16": 16, "b64": 64, "b16min": 16, "b16@f": 16, "b16dhid": 16, "b16mm": 16, "b16+nan_fill": 16,
             "b8@f": 8, "b8dhid": 8, "b64@f": 64, "b64dhid": 64, "b0": 0}             # t_tables.py :93-94
RECOMPUTE_ARMS = ("kvar", "kvar2", "tiled_kvar", "fpfast_recomp@f")                       # t_tables.py :96
DHID_ARMS = ("dhid", "b16dhid", "b8dhid", "b64dhid")                                      # t_tables.py :97
B7_SCOPE_PARTS = ("grid", "limits", "limits_ill")
K_THR, B_AUTO, MMA = 3072, 64, 8
TEETH_FORMS = ("half_b", "double_b", "start_last", "pairwise")


def pad8(k):                                     # t_tables.py :104-105, verbatim
    return -(-k // MMA) * MMA


def gated(ffn):                                  # t_tables.py :108-109, verbatim
    return ffn in ("swiglu", "qswiglu", "geglu")


def site_K(d, H, dh, h, ffn):                    # t_tables.py :112-115, verbatim
    E = H * dh
    g = 2 if gated(ffn) else 1
    return {"qkv": d, "proj": E, "ff1": d, "ff2": h, "dhid": d, "dx2": g * h, "do": d, "dx1": 3 * E}


def block_arm(arm):                              # t_tables.py :118-126, verbatim
    base = arm.split("+")[0] if arm.endswith("+nan_fill") else arm
    if base in ARM_BLOCK:
        return "b%d" % ARM_BLOCK[base]
    if arm in ARM_BLOCK:
        return "b%d" % ARM_BLOCK[arm]
    return "auto"


def resolve(K, barm):                            # t_tables.py :129-132, verbatim
    if barm == "auto":
        return B_AUTO if K > K_THR else 0
    return int(barm[1:])


def nblocks(KP, b):                              # t_tables.py :135-136, verbatim
    return 1 if b == 0 or b >= KP else -(-KP // b)


def teeth(site, K, b):                           # t_tables.py :139-144, verbatim
    KP = pad8(K)
    n = nblocks(KP, b)
    return {"half_b": b % 16 == 0 and b // 2 >= MMA and b > 0, "double_b": b > 0 and 2 * b < KP,
            "start_last": b > 0 and site in FWD_SITES, "pairwise": b > 0 and n >= 4}


def exposed_sites(suite, arm):                   # t_tables.py :252-265, verbatim
    if arm in FP_FAST_ARMS or arm.startswith("b0"):
        return ()
    if suite == "T15":
        return FWD_SITES
    base = arm.split("+")[0] if arm.endswith("+nan_fill") else arm
    out = () if base in RECOMPUTE_ARMS else FWD_SITES
    if base.endswith("@f"):
        out = out + ("do", "dx2", "dx1")
    if base in DHID_ARMS:
        out = out + ("dhid",)
    return out


SITE_KS = {c: site_K(*v[1:]) for c, v in CELL_DIMS.items()}


def b7_expected_sites(key):
    """R13 (aud4-3): the B7 scope of a key (T4 (g)): run 0 of every grid, T15 at-limit, T15 limits_ill draw 0 and T16 limits
    record on an fp_contract-off arm holding a blocked site; the sites its arm exposes with b > 0. () outside the scope."""
    if registered_kind(key) is None:
        return ()
    suite, part, cell, group, arm, last = key
    if part not in B7_SCOPE_PARTS or (part == "limits_ill" and last != 0) or cell not in SITE_KS:
        return ()
    barm = block_arm(arm)
    return tuple(s for s in exposed_sites(suite, arm) if resolve(SITE_KS[cell][s], barm) > 0)


def b7_needs_route(key):
    return any(s in ("dx2", "dx1") for s in b7_expected_sites(key))


def b7_forms(cell, barm, site):
    """The wrong emulations that apply at a (cell, block arm, site) row (T4 (h))."""
    K = SITE_KS[cell][site]
    t = teeth(site, K, resolve(K, barm))
    return tuple(f for f in TEETH_FORMS if t[f])


def b7_table(registered_keys):
    """The registered B7 table from the registered keys: one row (cell, block arm, site) per exposed blocked site (T4 (g))."""
    rows = set()
    for k in registered_keys:
        for s in b7_expected_sites(list(k)):
            rows.add((k[2], block_arm(k[4]), s))
    return sorted(rows)


def b7_record_problems(rec):
    """R13: the "b7" field of one record against its key: exactly the expected sites, each [n_positions, n_counted,
    n_mismatch, b, n_blocks] of ints with n_mismatch 0, b and n_blocks as the rule gives, n_counted <= n_positions; "wrong"
    {site: {form: n}} with exactly the row's forms per site; "route" {"inputs_equal": true} where dx~2 or dx~1 is exposed and
    absent elsewhere; no "b7" outside the scope but on the fp_contract-fast arms (information there, T4 (d))."""
    k = _key(rec)
    if k is None:
        return ["key absent"]
    exp = b7_expected_sites(k)
    b7 = rec.get("b7")
    if not exp:
        return [] if (b7 is None or k[4] in FP_FAST_ARMS) else ["b7 present outside the B7 scope"]
    if not isinstance(b7, dict):
        return [f"b7 absent or malformed on a scope record: {b7!r}"]
    why = []
    sites = sorted(s for s in b7 if s not in ("wrong", "route"))
    if sites != sorted(exp):
        why.append(f"b7 sites {sites} != expected {sorted(exp)}")
    barm = block_arm(k[4])
    for s in exp:
        v = b7.get(s)
        K = SITE_KS[k[2]][s]
        b = resolve(K, barm)
        if not (isinstance(v, list) and len(v) == 5 and all(isinstance(x, int) and not isinstance(x, bool) for x in v)):
            why.append(f"b7 {s} malformed: {v!r}")
            continue
        if v[2] != 0:
            why.append(f"b7 {s}: {v[2]} mismatches")
        if v[3] != b or v[4] != nblocks(pad8(K), b) or not 0 <= v[1] <= v[0]:
            why.append(f"b7 {s}: b / n_blocks / counts {v} against the rule (b {b})")
    w = b7.get("wrong")
    if not isinstance(w, dict) or sorted(w) != sorted(exp):
        why.append(f"b7 wrong sites {sorted(w) if isinstance(w, dict) else w!r} != expected {sorted(exp)}")
    else:
        for s in exp:
            ws = w.get(s)
            forms = b7_forms(k[2], barm, s)
            if not isinstance(ws, dict) or sorted(ws) != sorted(forms) or not all(
                    isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in ws.values()):
                why.append(f"b7 wrong[{s}] {ws!r}: forms != {list(forms)}")
    if b7_needs_route(k):
        rt = b7.get("route")
        if not isinstance(rt, dict) or rt.get("inputs_equal") is not True:
            why.append(f"b7 route identity check: {rt!r}")
    elif "route" in b7:
        why.append("b7 route on a record without a wrapper site")
    return why


def b7_bits_ok(records, expected_n=None):
    """R13 (aud4-3): every record of the B7 scope (by key) carries "b7" in the registered form with 0 mismatches at every
    expected site (the information-table and status-stop records and the T16 twins included, T4 (e)); no "b7" outside the
    scope (fp_contract-fast arms apart); the scope's size the registered one (2,490)."""
    n_exp = REGISTERED_COUNTS["b7_scope"] if expected_n is None else expected_n
    prob, n = [], 0
    for r in records:
        k = _key(r)
        if k is None:
            continue
        if b7_expected_sites(k):
            n += 1
        p = b7_record_problems(r)
        if p:
            prob.append(f"{k}: {p}")
    if not _count_ok("b7_scope", n, n_exp):
        prob.append(f"b7 scope: {n} records, registered {n_exp}")
    return not prob, prob


def b7_routes_ok(records, expected_n=None):
    """R13: every scope record whose arm exposes dx~2 or dx~1 (the wrapper's route, the @f arms) carries route.inputs_equal
    true; their number the registered one."""
    n_exp = REGISTERED_COUNTS["b7_routes"] if expected_n is None else expected_n
    sel = [r for r in records if _key(r) is not None and b7_needs_route(_key(r))]
    prob = [f"{_key(r)}: route" for r in sel if not (isinstance(r.get("b7"), dict) and isinstance(r["b7"].get("route"), dict)
                                                       and r["b7"]["route"].get("inputs_equal") is True)]
    if not _count_ok("b7_routes", len(sel), n_exp):
        prob.append(f"b7 routes: {len(sel)} records, registered {n_exp}")
    return not prob, prob


def _b7_items(records, base_only):
    """{(cell, block arm, site): [(record key, b7 dict)]} over the scope records (by key) that carry the site."""
    out = collections.defaultdict(list)
    for r in records:
        k = _key(r)
        if k is None or not isinstance(r.get("b7"), dict):
            continue
        if base_only and not (k[3] in BASE_GROUPS if k[2] in GRID_CELLS else k[3] == "gauss/w1"):
            continue
        for s in b7_expected_sites(k):
            if s in r["b7"]:
                out[(k[2], block_arm(k[4]), s)].append((k, r["b7"]))
    return out


def b7_positions_ok(records, table, expected_rows=None):
    """R13 (T4 (e)): per row of the registered B7 table the masked positions (n_counted) summed over its items are above 0;
    the table's size the registered one (138)."""
    n_exp = REGISTERED_COUNTS["b7_rows"] if expected_rows is None else expected_rows
    items = _b7_items(records, False)
    prob = []
    for row in table:
        tot = sum(b7[row[2]][1] for _k, b7 in items.get(tuple(row), []) if isinstance(b7.get(row[2]), list))
        if tot <= 0:
            prob.append(f"{row}: no masked position")
    if not _count_ok("b7_rows", len(table), n_exp):
        prob.append(f"b7 table: {len(table)} rows, registered {n_exp}")
    return not prob, prob


def b7_teeth_ok(records, table, expected_items=None):
    """R13 (aud4-2; T4 (h)): per (row, form) of the registered table, the wrong form's mismatches against Metal's output AT
    THAT SITE (b7.wrong[site][form]) summed over the row's base-group items are above 0; the number of (row, form) items the
    registered one (370)."""
    n_exp = REGISTERED_COUNTS["b7_teeth_items"] if expected_items is None else expected_items
    items = _b7_items(records, True)
    prob, n = [], 0
    for row in table:
        for f in b7_forms(*row):
            n += 1
            tot = 0
            for _k, b7 in items.get(tuple(row), []):
                ws = (b7.get("wrong") or {}).get(row[2])
                if isinstance(ws, dict) and isinstance(ws.get(f), int):
                    tot += ws[f]
            if tot <= 0:
                prob.append(f"{row} {f}: the wrong emulation never differs")
    if not _count_ok("b7_teeth_items", n, n_exp):
        prob.append(f"b7 teeth: {n} items, registered {n_exp}")
    return not prob, prob


# ---------------------------------------------------------------- R14 step 2b's A4, A6, A7 and RefCheck on step 3's form
def _ints3(v):
    return isinstance(v, list) and len(v) == 3 and all(isinstance(x, int) and not isinstance(x, bool) for x in v)


def rms_count_problems(rec):
    """R14 (the chunk check (h) in step 3's form): every T15 record of the kinds grid, limits, limits_ill, mutation_control
    and mutation at an RMS cell (norm rmsnorm) carries "mu_exact" {"runs" >= 1, "mu1", "mu2": three ints}; in group zero_rows
    also "zero_rows_exact" {"runs" >= 1, "rows" int, "mu1", "rs1", "xt1": three ints} (step2b design_T.md T5.3 (h))."""
    k = _key(rec)
    if k is None or k[0] != "T15" or CELL_DIMS.get(k[2], ("",))[0] != "rmsnorm" or registered_kind(k) not in (
            "grid", "limits", "limits_ill", "mutation_control", "mutation"):
        return []
    why = []
    m = rec.get("mu_exact")
    if not (isinstance(m, dict) and isinstance(m.get("runs"), int) and m["runs"] >= 1 and _ints3(m.get("mu1"))
            and _ints3(m.get("mu2"))):
        why.append(f"mu_exact malformed or absent: {m!r}")
    if k[3] == "zero_rows":
        z = rec.get("zero_rows_exact")
        if not (isinstance(z, dict) and isinstance(z.get("runs"), int) and z["runs"] >= 1 and isinstance(z.get("rows"), int)
                and all(_ints3(z.get(t)) for t in ("mu1", "rs1", "xt1"))):
            why.append(f"zero_rows_exact malformed or absent: {z!r}")
    return why


def _sel_key(records, pred):
    return [r for r in records if _key(r) is not None and pred(_key(r))]


def a4_mu_counted(records):
    """R14 (step 2b's a4_mu_counted in step 3's form, aud4-1): for each of T15_A4_ARMS, over the judged (registered info
    None) T15 grid records of the arm at rd4096 and rd4096b, selected by the key (the arm, never "tuning"), the sums of
    mu_exact mu1[0] and mu2[0] are each above 0; every such record carries a well-formed mu_exact; their number registered."""
    sel = _sel_key(records, lambda k: k[0] == "T15" and k[1] == "grid" and k[2] in A_CELLS and registered_kind(k) == "grid"
                   and registered_info({"suite": k[0], "group": k[3], "arm": k[4]}) is None)
    prob = [f"{_key(r)}: {p}" for r in sel for p in rms_count_problems(r)]
    for arm in T15_A4_ARMS:
        rs = [r for r in sel if _key(r)[4] == arm]
        for t in ("mu1", "mu2"):
            if sum((r.get("mu_exact") or {}).get(t, [0])[0] for r in rs if _ints3((r.get("mu_exact") or {}).get(t))) <= 0:
                prob.append(f"{arm}: {t} never compared")
    if not _count_ok("a4_mu_records", len(sel), REGISTERED_COUNTS["a4_mu_records"]):
        prob.append(f"a4_mu: {len(sel)} records, registered {REGISTERED_COUNTS['a4_mu_records']}")
    return not prob, prob


def _zero_rows_counted(rs, tag):
    prob = []
    if sum((r.get("zero_rows_exact") or {}).get("rows", 0) for r in rs
           if isinstance((r.get("zero_rows_exact") or {}).get("rows"), int)) <= 0:
        prob.append(f"{tag}: no zero row")
    for t in ("mu1", "rs1", "xt1"):
        if sum((r.get("zero_rows_exact") or {}).get(t)[0] for r in rs if _ints3((r.get("zero_rows_exact") or {}).get(t))) <= 0:
            prob.append(f"{tag}: {t} never compared")
    return prob


def a4_zero_rows_counted(records):
    """R14: for each of the 7 T15 grid arms, over its judged T15 grid records of group zero_rows at rd4096 and rd4096b (by
    key), zero_rows_exact rows and mu1 / rs1 / xt1 positions compared each above 0; their number registered (14)."""
    sel = _sel_key(records, lambda k: k[0] == "T15" and k[1] == "grid" and k[2] in A_CELLS and k[3] == "zero_rows"
                   and k[4] in T15_ZR_ARMS)
    prob = [f"{_key(r)}: {p}" for r in sel for p in rms_count_problems(r)]
    for arm in T15_ZR_ARMS:
        prob += _zero_rows_counted([r for r in sel if _key(r)[4] == arm], arm)
    if not _count_ok("a4_zr_records", len(sel), REGISTERED_COUNTS["a4_zr_records"]):
        prob.append(f"a4_zero_rows: {len(sel)} records, registered {REGISTERED_COUNTS['a4_zr_records']}")
    return not prob, prob


def a7_scope(key):
    """R14: A7's records (criteria at rd4096 and rd4096b only, T2.7): T15 grid and limits_ill, T16 grid (the twins
    included), registered info None (status-stop records included: A7 judges no ratio, S3-21 OP-5 (a))."""
    rk = registered_kind(key)
    return key[2] in A_CELLS and ((key[0] == "T15" and key[1] in ("grid", "limits_ill")) or (key[0] == "T16" and key[1] == "grid")) \
        and rk in ("grid", "limits_ill", "unwritten_only") and \
        registered_info({"suite": key[0], "group": key[3], "arm": key[4]}) is None


def a7_fields(records):
    """R14 (step 2b's T4 (f) fields in step 3's form, aud4-1): over the A7 scope by key (a7_scope; its size registered):
    every record carries "a7" with "contract" "fast" iff its arm is an fp_contract-fast arm, "rs1" and "rs2" [rows,
    rows_in_domain, max ratio], and "xt1", "xt2" on the arms of T15_A7_ARMS / T16_A7_ARMS, "xt1_bwd", "xt2_bwd" on kvar2;
    a7_bits: n_mismatch 0 for every xt tensor present on every fp_contract-off record; a7_positions: per arm the sums of
    n_counted above 0 (xt1, xt2; kvar2 xt1_bwd, xt2_bwd); a7_bound: max ratio finite and <= 1 for rs1 and rs2 on every scope
    record. -> {"a7_bits", "a7_positions", "a7_bound"} each (ok, problems)."""
    sel = _sel_key(records, a7_scope)
    missing, bits, bound, pos = [], [], [], []
    for r in sel:
        k = _key(r)
        a7 = r.get("a7")
        if not isinstance(a7, dict):
            missing.append(f"{k}: a7 absent")
            continue
        fast = k[4] in FP_FAST_ARMS
        if a7.get("contract") != ("fast" if fast else "off"):
            missing.append(f"{k}: contract {a7.get('contract')!r}")
        need = ["rs1", "rs2"]
        if (k[0] == "T15" and k[4] in T15_A7_ARMS) or (k[0] == "T16" and k[4] in T16_A7_ARMS):
            need += ["xt1", "xt2"]
        if k[0] == "T16" and k[4] in T16_XT_BWD_ARMS:
            need += ["xt1_bwd", "xt2_bwd"]
        for t in need:
            if not _ints3(a7.get(t)) and not (t.startswith("rs") and isinstance(a7.get(t), list) and len(a7[t]) == 3):
                missing.append(f"{k}: a7 {t} absent or malformed")
        for t in ("xt1", "xt2", "xt1_bwd", "xt2_bwd"):
            if t in a7 and not fast and (not _ints3(a7[t]) or a7[t][2] != 0):
                bits.append(f"{k}: {t} {a7[t]!r}")
        for t in ("rs1", "rs2"):
            v = a7.get(t)
            mx = v[2] if isinstance(v, list) and len(v) == 3 else None
            if not (_finite(mx) and mx <= 1.0):
                bound.append(f"{k}: {t} max ratio {mx!r}")
    for suite, arms, tens in (("T15", T15_A7_ARMS, ("xt1", "xt2")), ("T16", T16_A7_ARMS, ("xt1", "xt2")),
                              ("T16", T16_XT_BWD_ARMS, ("xt1_bwd", "xt2_bwd"))):
        for arm in arms:
            rs = [r for r in sel if _key(r)[0] == suite and _key(r)[4] == arm and isinstance(r.get("a7"), dict)]
            for t in tens:
                if sum(r["a7"][t][1] for r in rs if _ints3(r["a7"].get(t))) <= 0:
                    pos.append(f"{suite} {arm}: {t} no position counted")
    cnt = [] if _count_ok("a7_scope", len(sel), REGISTERED_COUNTS["a7_scope"]) else \
        [f"a7 scope: {len(sel)} records, registered {REGISTERED_COUNTS['a7_scope']}"]
    return {"a7_bits": (not (bits or missing or cnt), bits + missing + cnt), "a7_positions": (not (pos or cnt), pos + cnt),
            "a7_bound": (not (bound or missing or cnt), bound + missing + cnt)}


def _nan_fill_of(key):
    """nan_fill of a mutation record's arm: B6's lane arm by ARM_PROPS; an RMS variant by RMS_NAN_FILL."""
    if key[1] == "mutation_rms":
        return (key[0], key[4]) in RMS_NAN_FILL
    p = arm_props(key[0], key[4])
    return None if p is None else p[0]


def mutation_form(rec):
    """R14 / R16 (aud4-7): the registered form of a mutant record (kind mutation): its key and kind (kind_problem); no harness
    field; "entries" dict; "fails_compare" and "fails_record" lists; "unwritten" a dict {name: count} on a nan_fill arm or
    variant ({} or absent elsewhere; a list is malformed). -> [problems]."""
    why = list(kind_problem(rec))
    for h in HARNESS:
        if rec.get(h):
            why.append(f"{h} present")
    if not isinstance(rec.get("entries"), dict):
        why.append("entries absent or not a dict")
    for f in ("fails_compare", "fails_record"):
        if not isinstance(rec.get(f), list):
            why.append(f"{f} absent or not a list")
    k = _key(rec)
    nf = _nan_fill_of(k) if k is not None else None
    u = rec.get("unwritten", None)
    if nf is None:
        why.append("arm or variant not registered")
    elif nf and not isinstance(u, dict):
        why.append(f"unwritten not a dict on a nan_fill arm: {u!r}")
    elif not nf and u not in (None, {}):
        why.append(f"unwritten on an arm without nan_fill: {u!r}")
    return why


def rms_control_check(rec):
    """R14 (aud4-1): one of step 2b's RMS controls (kind mutation, mutant "control") read by a CLOSED reader: its key and
    kind; every entry judged with ok True or False (pooled runs are not skipped for controls: stop_on_fail False); the
    record's own failure is computed from its entries, fails_compare, fails_record, unwritten (nan_fill variants) and
    path_check; the stated ok must agree; the T15 count fields present (rms_count_problems). -> ('ok' | 'STOP' | 'HARNESS',
    why). The stated ok is never trusted."""
    for k in HARNESS:
        if rec.get(k):
            return "HARNESS", [f"{k} present"]
    k = _key(rec)
    if k is None or k[1] != "mutation_rms" or k[5] != "control":
        return "STOP", ["not an RMS control key"]
    why = mutation_form(rec) + rms_count_problems(rec)
    if why:
        return "STOP", why
    pc = rec.get("path_check")
    if not isinstance(pc, list):
        return "STOP", [f"path_check absent: {pc!r}"]
    ent = rec["entries"]
    if not ent:
        return "STOP", ["empty entries never read as ok"]
    items, failing, malformed, where = entry_items(ent, k[0])
    if malformed or not where:
        return "STOP", [f"entries malformed {malformed} or none judged"]
    u = rec.get("unwritten") or {}
    computed = not failing and not rec["fails_compare"] and not rec["fails_record"] and not u and not pc
    if rec.get("ok") is not computed:
        return "STOP", [f"stated ok {rec.get('ok')!r} differs from its fields ({computed})"]
    return ("ok", []) if computed else ("STOP", [f"failing {failing}, fails {rec['fails_compare']}, unwritten {u}, path {pc}"])


def a6_rms_controls_ok(records, expected_n=None):
    """R14: every RMS control (by key) reads 'ok' by rms_control_check; their number registered (106: T15 70, T16 36)."""
    n_exp = REGISTERED_COUNTS["rms_controls"] if expected_n is None else expected_n
    sel = _sel_key(records, lambda k: k[1] == "mutation_rms" and k[5] == "control")
    prob = [f"{_key(r)}: {w}" for r in sel for c, w in [rms_control_check(r)] if c != "ok"]
    if not _count_ok("rms_controls", len(sel), n_exp):
        prob.append(f"RMS controls: {len(sel)}, registered {n_exp}")
    return not prob, prob


def a6_rms_zero_rows_counted(records):
    """R14 (step 2b's a6_zero_rows_counted, carried; aud4-1): for each of the 7 T15 RMS variants, over its control records
    of group zero_rows at rd4096 and rd4096b (by key), zero_rows_exact rows and mu1 / rs1 / xt1 positions each above 0;
    their number registered (14)."""
    sel = _sel_key(records, lambda k: k[0] == "T15" and k[1] == "mutation_rms" and k[3] == "zero_rows" and k[5] == "control")
    prob = [f"{_key(r)}: {p}" for r in sel for p in rms_count_problems(r)]
    for v in RMS_VARIANTS["T15"]:
        prob += _zero_rows_counted([r for r in sel if _key(r)[4] == v], v)
    if not _count_ok("rms_zero_rows_controls", len(sel), REGISTERED_COUNTS["rms_zero_rows_controls"]):
        prob.append(f"RMS zero-row controls: {len(sel)}, registered {REGISTERED_COUNTS['rms_zero_rows_controls']}")
    return not prob, prob


def a6_rms_caught(records, must_catch):
    """R14 (aud4-1): every must-catch row [suite, mutant, cell, group] of the lane's a6predict_rms (its cell field the step-3
    cell label) is caught on every variant that runs the mutant (T15: the 7; T16: ONLOAD_VARIANTS for ONLOAD, else the 6):
    exactly one Metal record of key [suite, "mutation_rms", cell, group, variant, mutant], of the registered form
    (mutation_form) and caught by caught() (a judged failing entry or unwritten elements; the driver's own caught flag is
    never read)."""
    idx = collections.defaultdict(list)
    for r in records:
        if _key(r) is not None:
            idx[tuple(_key(r))].append(r)
    prob, n = [], 0
    for row in must_catch or []:
        if not (isinstance(row, (list, tuple)) and len(row) == 4):
            prob.append(f"must-catch row malformed: {row!r}")
            continue
        suite, mutant, cell, group = row
        vs = RMS_VARIANTS.get(suite, ())
        if suite == "T16" and mutant == ONLOAD:
            vs = ONLOAD_VARIANTS
        for v in vs:
            n += 1
            hit = idx.get((suite, "mutation_rms", cell, group, v, mutant), [])
            if len(hit) != 1 or mutation_form(hit[0]) or not caught(hit[0]):
                prob.append(f"{[suite, mutant, cell, group, v]}: not caught ({len(hit)} records)")
    if n == 0:
        prob.append("no must-catch row")
    return not prob, prob


def a6_rms_noop_identical(records, expected_n=None):
    """R14 / S3-33 (1): exactly the five no-op rows (kind mutation_noop by key: (rd4096b, gauss/w1) x NOOP_VARIANTS x ONLOAD),
    each of its registered form (kind_problem), noop true and bit_identical true."""
    n_exp = REGISTERED_COUNTS["noop"] if expected_n is None else expected_n
    sel = _sel_key(records, lambda k: registered_kind(k) == "mutation_noop")
    want = {("T16", "mutation_rms", NOOP_PAIR[0], NOOP_PAIR[1], v, ONLOAD) for v in NOOP_VARIANTS}
    got = collections.Counter(tuple(_key(r)) for r in sel)
    prob = []
    if set(got) != want or any(c != 1 for c in got.values()):
        prob.append(f"no-op rows {sorted(got)} != registered {sorted(want)}")
    for r in sel:
        p = kind_problem(r)
        if p or r.get("noop") is not True or r.get("bit_identical") is not True:
            prob.append(f"{_key(r)}: {p} noop {r.get('noop')!r} bit_identical {r.get('bit_identical')!r}")
    if not _count_ok("noop", len(sel), n_exp):
        prob.append(f"no-op rows: {len(sel)}, registered {n_exp}")
    return not prob, prob


_HEX = set("0123456789abcdef")


def _hex64(v):
    return isinstance(v, str) and len(v) == 64 and set(v) <= _HEX


def refcheck_ok(records, row_verdict):
    """R14 (aud4-1): the RefCheck rows by key (arm = the row's name; never step 2b's "row"): rows t_default and t_tiled, each
    of kind refcheck (kind_problem), info null, "ok_check" a bool and "report" a dict judged by row_verdict(ok_check, report)
    (step 2b's refcheck_row_verdict, unchanged: without the scores_1e4 cases, with the case counts (12, 12, 2, 2)); row tail:
    ok_check true, the report's own ok true, not skipped, 2 cases; each judged row with "seeds" (a list of one int) and
    "inputs_sha256" (a non-empty list of 64-hex strings, one per case). The three information rows must be present with
    info "refcheck_info" (their outcome decides nothing). -> (ok, problems)."""
    idx = {}
    for r in records:
        k = _key(r)
        if k is not None and k[0] == "RC":
            if tuple(k) in idx:
                return False, [f"{k}: duplicate"]
            idx[tuple(k)] = r
    prob = []
    for i, name in enumerate(RC_ROWS):
        r = idx.get(("RC", "refcheck", RC_CELL, "refcheck", name, i))
        if r is None:
            prob.append(f"{name}: absent")
            continue
        kp = kind_problem(r)
        if kp:
            prob.append(f"{name}: {kp}")
            continue
        if r.get("info") != registered_info(r):
            prob.append(f"{name}: info {r.get('info')!r}")
        if name in RC_INFO_ROWS:
            continue
        rep = r.get("report")
        if not isinstance(rep, dict) or not isinstance(r.get("ok_check"), bool):
            prob.append(f"{name}: report or ok_check absent")
            continue
        if name in RC_CHECK_ROWS:
            v = row_verdict(r["ok_check"], rep)
            if not isinstance(v, dict) or v.get("ok") is not True:
                prob.append(f"{name}: row verdict {v.get('why') if isinstance(v, dict) else v!r}")
        else:
            if not (r["ok_check"] is True and rep.get("ok") is True and "skipped" not in rep and
                    len(rep.get("cases") or []) == 2):
                prob.append(f"{name}: check_tail_long not ok, skipped or not 2 cases")
        sd, ih = r.get("seeds"), r.get("inputs_sha256")
        if not (isinstance(sd, list) and len(sd) == 1):            # its value: layout_ok against the layout's seed
            prob.append(f"{name}: seeds {sd!r}")
        if not (isinstance(ih, list) and ih and all(_hex64(h) for h in ih)):
            prob.append(f"{name}: inputs_sha256 {ih!r}")
    n_judged = sum(1 for i, nm in enumerate(RC_ROWS) if nm not in RC_INFO_ROWS
                   and ("RC", "refcheck", RC_CELL, "refcheck", nm, i) in idx)
    if not _count_ok("refcheck", n_judged, REGISTERED_COUNTS["refcheck"]):
        prob.append(f"refcheck: {n_judged} judged rows, registered {REGISTERED_COUNTS['refcheck']}")
    return not prob, prob


# ---------------------------------------------------------------- R15 path_expect_ok (S3-33 (3); aud4-9)
def path_diffs(facts, expectation):
    """The comparison of expect_rules.path_check (:213-220), verbatim in effect: blocked (sorted), paths, instances."""
    if not isinstance(expectation, dict) or "refused" in expectation:
        return [f"expectation refused: {expectation.get('refused') if isinstance(expectation, dict) else expectation!r}"]
    if not isinstance(facts, dict):
        return [f"facts absent: {facts!r}"]
    out = []
    for k in ("blocked", "paths", "instances"):
        e, p = expectation.get(k), facts.get(k)
        if k == "blocked":
            e, p = sorted(e or []), sorted(p or [])
        if e != p:
            out.append(f"{k}: expectation {e} != plan {p}")
    return out


def _canon(v):
    """R19: canonical JSON of a value (tuples and lists alike, keys sorted); None when it cannot be serialised."""
    try:
        return json.dumps(v, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def path_expect_binding(today_key, expectation, cell_norms, cell_runs, cell_dicts, today_paths, registered_fields):
    """R18 (S3-34 (3); cB5-M1): the registered binding of path_expect_ok. today_key and expectation are ts3_common's
    (step3/d/scripts/fix5/expect_rules.py's, verbatim); cell_norms {cell: norm}, cell_runs {cell: (B, C, K)} and cell_dicts
    {cell: {d, H, dh, h, ffn}} are ts3_common's CELL_NORMS, CELL_RUNS and CELL_DICTS (S3_GRID and S3_LIMITS); today_paths is
    the lookup {(cell, norm, suite, arm, (B, C, K)): paths} rebuilt from TODAY_PATH_FORMS / TODAY_PATHS; registered_fields
    the lookup {(cell, norm, suite, arm, (B, C, K)): fields} rebuilt from TODAY_FIELD_FORMS / TODAY_FIELDS (R19).
    -> (key_fn, expect_fn, fields_fn), each reading a record or a key in its JSON form (the run a list)."""
    def key_fn(r):
        k = today_key(r, cell_norms, cell_runs)
        return [k[0], k[1], k[2], k[3], list(k[4])]

    def _row(key):
        return (key[0], key[1], key[2], key[3], tuple(key[4]))

    def expect_fn(label, fields, key):
        row = today_paths.get(_row(key))
        if not isinstance(row, dict) or label not in cell_dicts:
            return None
        return expectation(cell_dicts[label], fields, row)

    def fields_fn(key):
        return registered_fields.get(_row(key))
    return key_fn, expect_fn, fields_fn


def path_expect_ok(records, expected_n=None, key_fn=None, expect_fn=None, fields_fn=None, overrides_fn=None):
    """R15 (S3-33 (3); aud4-9) with R19 (S3-34 (4)): on every record of every kind (by key; the information-table records,
    T17's, the RefCheck rows and the no-op rows included) "path_check" is a list and empty, and it is RECOMPUTED from
    "plan_expect" {"key", "fields", "facts", "expectation"}: plan_expect.key equals key_fn(record) (R18: the JSON form of
    ts3_common.today_key with the cell maps); the stored fields equal fields_fn(key) as canonical JSON (R19: the registered
    Tuning fields of the key's arm or variant; None, a key without registered fields, is a failure); the expectation equals
    expect_fn(cell, fields, key) (R18: ts3_common's expectation on the row of today's paths; None where the key has no
    row, read as a failure); the stored path_check equals path_diffs(facts, expectation). The number of records the
    registered one (5,191). key_fn, expect_fn and fields_fn are bound by ts3_verdict through path_expect_binding (R18);
    without them nothing is recomputed and the field reads false."""
    n_exp = REGISTERED_COUNTS["path_expect"] if expected_n is None else expected_n
    prob, n = [], 0
    for r in records:
        k = _key(r)
        if k is None:
            prob.append(f"{r.get('key')!r}: key absent")
            continue
        n += 1
        pc, pe = r.get("path_check"), r.get("plan_expect")
        if not isinstance(pc, list):
            prob.append(f"{k}: path_check absent or not a list: {pc!r}")
            continue
        if pc:
            prob.append(f"{k}: path_check {pc}")
        if key_fn is None or expect_fn is None or fields_fn is None or not isinstance(pe, dict):
            prob.append(f"{k}: plan_expect absent or not recomputable")
            continue
        try:                                     # 3a-I change V-3: a key failure is recorded, never raised
            tk = list(key_fn(r))
        except Exception as ex:  # noqa: BLE001
            prob.append(f"{k}: key_fn failed: {ex!r}"[:300])
            continue
        if pe.get("key") != tk:
            prob.append(f"{k}: plan_expect key {pe.get('key')!r} != today_key {tk}")
        reg_ov = overrides_fn(r.get("key")) if overrides_fn is not None else None    # 3a-I change V-1b (OP-T13 (b))
        if reg_ov is None or _canon(pe.get("overrides")) is None or _canon(pe.get("overrides")) != _canon(reg_ov):
            prob.append(f"{k}: stored overrides differ from the registered override dict of the key, or none is "
                        f"registered, or no overrides_fn")
            continue                                                    # 3a-I change V-2
        reg = fields_fn(tk)
        if reg is None:
            prob.append(f"{k}: no registered Tuning fields for {tk}")
            continue
        if _canon(pe.get("fields")) is None or _canon(pe.get("fields")) != _canon(reg):
            prob.append(f"{k}: stored Tuning fields differ from the registered fields of {tk}")
            continue                                                    # 3a-I change V-2
        exp = expect_fn(r.get("cell"), pe.get("fields"), tk)
        if exp is None:
            prob.append(f"{k}: no registered row for {tk}")
            continue
        if exp != pe.get("expectation"):
            prob.append(f"{k}: stored expectation differs from the rules'")
        if path_diffs(pe.get("facts"), exp) != pc:
            prob.append(f"{k}: stored path_check differs from the recomputed one")
    if not _count_ok("path_expect", n, n_exp):
        prob.append(f"path_expect: {n} records, registered {n_exp}")
    return not prob, prob


# ---------------------------------------------------------------- R16 B6's predictor rows (S3-33 (2)); shared draws
def b6_row_key(row):
    """R16 (S3-33 (2)): the Metal record's key of a b6_predict row (its own form: suite, cell, group, block arm "arm",
    mutant): [suite, "mutation_blk", cell, group, lane arm of B6_ARM for (suite, block arm, recipe), mutant]; the recipe as
    b6_predict.py :183-184 decides it (T15 "-"; T16 INTER in the ill-conditioned groups, else "()"). None if unmapped."""
    try:
        suite, grp = row["suite"], row["group"]
        rcp = "-" if suite == "T15" else ("INTER" if grp.split("+")[0] in ILL_GROUPS else "()")
        lane = B6_ARM.get((suite, row["block_arm"] if "block_arm" in row else row["arm"], rcp))
        if lane is None:
            return None
        return [suite, "mutation_blk", row["cell"], grp, lane, row["mutant"]]
    except (KeyError, TypeError, AttributeError):
        return None


def b6_linked_ok(pred_rows, metal_records, expected_n=None):
    """R16 (S3-33 (2); aud4-8): every row of the lane's b6predict (must-catch, control and the others: the 1,320 rows of B6's
    plan) carries "key" equal to b6_row_key(row) (from its own "block_arm"; the key is never trusted) and "inputs_sha256";
    must_catch_linked then links every row to exactly one Metal record of that key on equal inputs."""
    n_exp = REGISTERED_COUNTS["b6_pred_rows"] if expected_n is None else expected_n
    prob = []
    for p in pred_rows:
        if p.get("key") != b6_row_key(p) or "block_arm" not in p:
            prob.append(f"{p.get('key')!r}: key differs from the mapping of its own fields")
    ok, pr = must_catch_linked(pred_rows, metal_records)
    prob += pr
    if not _count_ok("b6_pred_rows", len(pred_rows), n_exp):
        prob.append(f"b6predict: {len(pred_rows)} rows, registered {n_exp}")
    return not prob, prob


def b6_must_catch_caught(records, pred_rows):
    """R16: every must-catch row of the lane's b6predict links to exactly one Metal mutant record (by its key) of the
    registered form (mutation_form) that caught() reads caught; at least one must-catch row."""
    idx = collections.defaultdict(list)
    for r in records:
        if _key(r) is not None:
            idx[tuple(_key(r))].append(r)
    mc = [p for p in pred_rows if p.get("must_catch") is True]
    prob = [] if mc else ["no must-catch row"]
    for p in mc:
        hit = idx.get(tuple(p.get("key") or ()), [])
        if len(hit) != 1 or mutation_form(hit[0]) or not caught(hit[0]):
            prob.append(f"{p.get('key')!r}: not caught ({len(hit)} records)")
    return not prob, prob


def inputs_shared_ok(records, expected_n=None):
    """R16 (aud4-10): every record drawn at ONE position (layout_of: one [slot, gi]; T17, RefCheck and tgmem apart) carries
    inputs_sha256 (64 hex, ts3_common.inputs_sha256 over x, p in reference.PARAM_NAMES order, and dy for T16); the records
    of one suite at one position (the arms of a draw, its twins, its mutation and fixed rows) carry the same value; their
    number registered (5,143)."""
    n_exp = REGISTERED_COUNTS["inputs_shared_records"] if expected_n is None else expected_n
    by = collections.defaultdict(set)
    prob, n = [], 0
    for r in records:
        k = _key(r)
        pos = layout_of(k) if k is not None else None
        if pos is None or len(pos) != 1 or k[0] not in ("T15", "T16"):
            continue
        n += 1
        h = r.get("inputs_sha256")
        if not _hex64(h):
            prob.append(f"{k}: inputs_sha256 {h!r}")
            continue
        by[(k[0], pos[0][0], pos[0][1])].add(h)
    prob += [f"{p}: {len(v)} different inputs" for p, v in by.items() if len(v) != 1]
    if not _count_ok("inputs_shared_records", n, n_exp):
        prob.append(f"inputs_shared: {n} records, registered {n_exp}")
    return not prob, prob


# ---------------------------------------------------------------- R11 the aggregators of T8.4
def _agg(name, records, pred, reader, accept, expected_n=None):
    """One criterion field: the records whose KEY satisfies pred, read by reader, every class in accept, their number the
    registered count of name."""
    n_exp = REGISTERED_COUNTS[name] if expected_n is None else expected_n
    sel = _sel_key(records, pred)
    prob = [f"{_key(r)}: {c} {w}" for r in sel for c, w in [reader(r)] if c not in accept]
    if not _count_ok(name, len(sel), n_exp):
        prob.append(f"{name}: {len(sel)} records, registered {n_exp}")
    return not prob, prob


def _judged(k):
    return registered_info({"suite": k[0], "group": k[3], "arm": k[4]}) is None


_RATIO_ACCEPT = ("ok", "information:status_stop", "information:part_T")


def b4_grid_ok(records):
    return _agg("b4_grid", records, lambda k: k[0] == "T15" and k[1] == "grid" and registered_kind(k) == "grid"
                and _judged(k), classify, _RATIO_ACCEPT)


def b5_grid_ok(records):
    return _agg("b5_grid", records, lambda k: k[0] == "T16" and k[1] == "grid" and registered_kind(k) == "grid"
                and _judged(k), classify, _RATIO_ACCEPT)


def b4_limits_ok(records):
    return _agg("b4_limits", records, lambda k: k[0] == "T15" and k[1] == "limits" and _judged(k), classify, _RATIO_ACCEPT)


def b4_limits_ill_ok(records):
    return _agg("b4_limits_ill", records, lambda k: k[0] == "T15" and k[1] == "limits_ill" and _judged(k), classify,
                _RATIO_ACCEPT)


def b5_limits_ok(records):
    return _agg("b5_limits", records, lambda k: k[0] == "T16" and k[1] == "limits" and _judged(k), classify, _RATIO_ACCEPT)


def b5_twins_ok(records):
    return _agg("b5_twins", records, lambda k: registered_kind(k) == "unwritten_only", check_unwritten_only, ("ok",))


def b5_run_finite_ok(records):
    return _agg("b5_run_finite", records, lambda k: registered_kind(k) == "run_finite", check_run_finite, ("ok",))


def b6_controls_ok(records):
    return _agg("b6_controls", records, lambda k: registered_kind(k) == "mutation_control", classify, ("ok",))


def fixed_ok(records, part):
    return _agg(part, records, lambda k: registered_kind(k) == "fixed" and k[1] == part, check_fixed, ("ok",))


def info_table_ok(records):
    """Every information-table record (by key) reads "information:info_table" by classify(); their number registered (329)."""
    return _agg("info_table", records, lambda k: k[0] in ("T15", "T16") and registered_kind(k) in RATIO_KINDS
                and not _judged(k), classify, ("information:info_table",))


def refcheck_info_ok(records):
    """The three RefCheck information rows (by key) carry info "refcheck_info"; their number registered (3)."""
    return _agg("refcheck_info", records, lambda k: k[0] == "RC" and k[4] in RC_INFO_ROWS,
                lambda r: ("ok", []) if (not kind_problem(r) and r.get("info") == "refcheck_info")
                else ("STOP", [f"info {r.get('info')!r}"]), ("ok",))


def info_separate(records):
    """R11 (aud4-5): every information-table record (by key: registered_info scores_1e4 or b0; 329) reads
    "information:info_table" by classify(); every status-stop record (14) reads "ok" or "information:status_stop"; the three
    RefCheck information rows are present with info "refcheck_info"; the counts per class of the whole lane equal
    CLASS_COUNTS (class_counts, the registered classifier)."""
    ok1, p1 = info_table_ok(records)
    ok2, p2 = status_stop_nonratio_ok(records)
    ok3, p3 = refcheck_info_ok(records)
    ok4, p4 = class_counts_ok(records)
    return ok1 and ok2 and ok3 and ok4, {"info_table": p1, "status_stop": dict(p2), "refcheck_info": p3, "classes": p4}


# ---------------------------------------------------------------- R17 every criterion field of T8.4
def lane_criteria(records, registered_keys, b6_pred_rows, a6_must_catch, row_verdict, key_fn=None, expect_fn=None,
                  seed_fn=None, fields_fn=None, overrides_fn=None):
    """R17: the record-level criterion fields of T8.4 from the functions above (the lane-level fields a6_rms_set_fixed,
    a6_rms_every_mutant_must_catch, b6_set_fixed, b6_every_mutant_must_catch, a6_rms_validate_ok, reading_units_ok,
    judging_env_empty, hashes_start_eq_end, chunks_equal_expected and census_ok read their files as step 2b's do).
    -> {field: (ok, problems)}."""
    table = b7_table(registered_keys)
    c = {}
    c["records_complete"] = completeness(records, [list(k) for k in registered_keys])
    c["layout_ok"] = layout_ok(records, registered_keys, seed_fn)
    c["inputs_shared_ok"] = inputs_shared_ok(records)
    c["entry_sets_equal"] = entry_sets_equal(records)
    c["b4_grid_ok"], c["b5_grid_ok"] = b4_grid_ok(records), b5_grid_ok(records)
    c["status_stop_nonratio_ok"] = status_stop_nonratio_ok(records)
    c["b4_limits_ok"], c["b4_limits_ill_ok"] = b4_limits_ok(records), b4_limits_ill_ok(records)
    c["b5_limits_ok"] = b5_limits_ok(records)
    c["b5_twins_ok"], c["b5_run_finite_ok"] = b5_twins_ok(records), b5_run_finite_ok(records)
    c["a4_mu_counted"], c["a4_zero_rows_counted"] = a4_mu_counted(records), a4_zero_rows_counted(records)
    c.update(a7_fields(records))
    c["a6_rms_caught"] = a6_rms_caught(records, a6_must_catch)
    c["a6_rms_controls_ok"] = a6_rms_controls_ok(records)
    c["a6_rms_zero_rows_counted"] = a6_rms_zero_rows_counted(records)
    c["a6_rms_noop_identical"] = a6_rms_noop_identical(records)
    c["b6_must_catch_caught"] = b6_must_catch_caught(records, b6_pred_rows)
    c["b6_controls_ok"] = b6_controls_ok(records)
    c["b6_linked"] = b6_linked_ok(b6_pred_rows, records)
    c["b7_bits"], c["b7_routes"] = b7_bits_ok(records), b7_routes_ok(records)
    c["b7_positions"], c["b7_teeth"] = b7_positions_ok(records, table), b7_teeth_ok(records, table)
    c["b7_infer"] = b7_infer_ok(records)
    c["path_expect_ok"] = path_expect_ok(records, None, key_fn, expect_fn, fields_fn, overrides_fn=overrides_fn)
    for part in FIXED_PARTS:
        c[f"{part}_ok"] = fixed_ok(records, part)
    c["t17_ok"] = t17_ok(records)
    c["refcheck_ok"] = refcheck_ok(records, row_verdict)
    c["info_separate"] = info_separate(records)
    return c


# ================================================================ 3a-I: the binding, made once (design_T.md T2.5, T8.4; S3-34 (3), S3-35 (1))
import ts3_common as TS3C  # noqa: E402  (the expectation, the cell maps and the registered literals)
from t2b_rms_verdict import refcheck_row_verdict  # noqa: E402  (step 2b's, unchanged; standard library only)

KEY_FN, EXPECT_FN, FIELDS_FN = path_expect_binding(TS3C.today_key, TS3C.expectation, TS3C.CELL_NORMS, TS3C.CELL_RUNS,
                                                   TS3C.CELL_DICTS, TS3C.TODAY_PATH_LOOKUP, TS3C.TODAY_FIELD_LOOKUP)


def _overrides_lookup(table):
    """S3-36 (10) (a): the lookup of the registered override dict of a record's own key (a list or tuple of six); None for a
    key without a registered dict or a malformed key."""
    def overrides_fn(key):
        if not isinstance(key, (list, tuple)):
            return None
        try:
            return table.get(tuple(key))
        except TypeError:
            return None
    return overrides_fn


OVERRIDES_FN = _overrides_lookup(TS3C.OVERRIDE_LOOKUP)


def criteria(records, registered_keys, b6_pred_rows, a6_must_catch, seed_fn):
    """T8.4's record-level criterion fields: lane_criteria with the binding above, step 2b's refcheck_row_verdict and the
    drivers' block_seed on the lane's base as seed_fn. -> {field: (ok, problems)}."""
    return lane_criteria(records, registered_keys, b6_pred_rows, a6_must_catch, refcheck_row_verdict, KEY_FN, EXPECT_FN,
                         seed_fn, FIELDS_FN, overrides_fn=OVERRIDES_FN)


# ================================================================ 3a-I c1, W-1: the stage-4 writer (design_T.md T8.3 stage 4, T8.4, T8.7)
# decisions.md S3-37 (2), S3-39 (5), S3-40 (5), S3-41 (1), (2); its design runs/metal-tfm/step3/i/c1/writer_design.md. Appended
# after the binding; nothing above is changed, wrapped or shadowed: every module-level name bound below starts with "vw_" or
# "VW_" but the six standard-library imports and step 2b's entry names verdict and main. A field's value is criteria()'s ok
# for that field, literally; the lane-level fields read their files as step 2b's writer does (tests/t2b_rms_verdict.py
# :307-503). Tables decide nothing.
import argparse  # noqa: E402
import hashlib  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import t2b_rms_verdict as VW_S2B  # noqa: E402  (step 2b's writer, already loaded by line 1,689: its NEVER_RUN list)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "tests", "lib"))
import portable as VW_PT  # noqa: E402  (2026-12-04: the Wizard switch, WIZARD_ROOT only)

VW_USAGE = """Step 3's stage-4 writer (design_T.md T8.3 stage 4): reads the lane's outputs, writes verdict_3.json (every field of
T8.4 as a literal bool under "criteria", "criteria_all_true", per field its problems, the information tables, the
expected-false-failure table, the never-run pairs table, the B6, A6, B7, coverage and timing tables, the inputs). A false
field stops nothing here (T8.5 (B)); a failure of this script is a harness failure (T8.5 (A)).
Arguments (step 2b's six, tests/t2b_rms_verdict.py :470-478, and step 3's named additions):
  --in-dir DIR        the lane's outputs: every ts3_fwd*.json, ts3_bwd*.json, ts3_cpu*.json under DIR (recursive), the
                      predictor files named below left out
  --expect FILE       the registered keys in enum_keys' form (keys_f4.json's: {"rows": [{"key": [...], ...}], ...}; the form
                      ts3_cpu's key and trace parts read as --keys)
  --a6 FILE --a6-b FILE   the two a6predict_rms runs (equal byte for byte, before the first Metal chunk, T3.2)
  --lane-checks FILE  hashes_start_eq_end, chunks_equal_expected, census_ok, first_metal_chunk_start (epoch seconds)
  --out FILE          verdict_3.json (never inside the repository, never under runs/metal-tfm)
  --b6 FILE --b6-b FILE   the two b6predict runs (b6_set_fixed as a6's; their rows for b6_linked and b6_must_catch_caught)
  --cpu-units FILE    the ts3_cpu output holding part units (reading_units_ok)
  --cpu-a6v FILE      the ts3_cpu output holding part a6v (a6_rms_validate_ok)
  --b2-rates FILE --tables FILE   the frozen inputs of the tables (defaults: the registered files under $WIZARD_ROOT/tmp/step3,
                      sha256 checked; since 2026-12-04 the script refuses to run without WIZARD_ROOT)
The block base is read from the census record that every driver output's header names (ts3_fwd.census_base); it is never
taken from a command line, printed or written. Exit: 0 when the file is written, whatever the criteria; an argument refusal
2; an escaping exception prints its traceback and exits 2."""

VW_LANE_FIELDS = ("a6_rms_set_fixed", "a6_rms_every_mutant_must_catch", "a6_rms_validate_ok", "b6_set_fixed",
                  "b6_every_mutant_must_catch", "reading_units_ok", "judging_env_empty", "hashes_start_eq_end",
                  "chunks_equal_expected", "census_ok")
VW_FIELDS = ("records_complete", "layout_ok", "inputs_shared_ok", "entry_sets_equal", "b4_grid_ok", "b5_grid_ok",
             "status_stop_nonratio_ok", "b4_limits_ok", "b4_limits_ill_ok", "b5_limits_ok", "b5_twins_ok", "b5_run_finite_ok",
             "a4_mu_counted", "a4_zero_rows_counted", "a7_bits", "a7_positions", "a7_bound", "a6_rms_set_fixed",
             "a6_rms_every_mutant_must_catch", "a6_rms_caught", "a6_rms_controls_ok", "a6_rms_zero_rows_counted",
             "a6_rms_noop_identical", "a6_rms_validate_ok", "b6_set_fixed", "b6_every_mutant_must_catch",
             "b6_must_catch_caught", "b6_controls_ok", "b6_linked", "b7_bits", "b7_positions", "b7_routes", "b7_teeth",
             "b7_infer", "path_expect_ok", "determinism_ok", "compile_ok", "opcheck_ok", "tgmem_ok", "t17_ok", "refcheck_ok",
             "info_separate", "reading_units_ok", "judging_env_empty", "hashes_start_eq_end", "chunks_equal_expected",
             "census_ok")                                   # design_T.md T8.4, split by name: 47
VW_RECORD_FIELDS = tuple(f for f in VW_FIELDS if f not in VW_LANE_FIELDS)        # the 37 names criteria() returns
# 2026-12-04: the repository is the one that holds this file; the step records and the registered inputs are paths relative to
# WIZARD_ROOT (vw_wizard_path), resolved when used, never at import; main() refuses to run without WIZARD_ROOT
VW_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VW_RUNS_REL = "runs/metal-tfm"
VW_REG_B2_RATES = ("tmp/step3/d/R1/b2run/b2_verdict_64.json",
                   "771f84c2b74dfd087ea5122f6ae19c0d55eabcdfafafc7bbcb8d68ad68c10ad2")
VW_REG_TABLES = ("tmp/step3/d/fix1/tables/t_tables_f1r2.json",
                 "e63135cdf5cfc5e344dc4b7c38028bcf412750ba5b97382843e6b403fa1d8c63")
VW_REG_S2B_VERDICT_SHA = "d93fa1c5cf5bb41a053708a0fbfa04280d991096d8c5167ddd63f032652063d0"   # tests/t2b_rms_verdict.py, pinned
VW_UNITS = ("cell_dicts", "b7_tracked", "literals", "reading", "expect", "fields_of", "overrides", "pe_changes")  # ts3_cpu part_units
VW_READING_COUNTS = {"n_units": 88, "n_closed_true": 88, "n_open_forms": 91, "n_open_forms_caught": 91}         # T8.4
VW_EXPECT_COUNTS = (9, 8)                                                                                          # T8.4
VW_ONE_D = ("dln1_w", "dln1_b", "dln2_w", "dln2_b", "db_proj", "db1", "db2", "db_qkv")       # t_tables.py :47 (T2.8)
VW_MUST = 37.5
VW_T26_MINUTES = (85, 130)                                  # design_T.md T2.6's estimate of MPS minutes per run (information)
VW_MAX_PROBLEMS = 200


# ---------------------------------------------------------------- reading the files (never raises)
def vw_read_json(path):
    """-> (object or None, problem or None): an absent, unreadable or non-JSON file gives (None, why); never raises."""
    if not isinstance(path, str) or not path:
        return None, "no file given"
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        return None, f"unreadable: {e!r}"[:300]
    try:
        return json.loads(raw), None
    except (ValueError, UnicodeDecodeError, RecursionError) as e:
        return None, f"not JSON: {e!r}"[:300]


def vw_read_obj(path):
    o, why = vw_read_json(path)
    if why is None and not isinstance(o, dict):
        return None, f"not a JSON object ({type(o).__name__})"
    return o, why


def vw_wizard_path(rel):
    """$WIZARD_ROOT/<rel> as an absolute path, or None when WIZARD_ROOT is not set."""
    w = VW_PT.wizard_root()
    return os.path.join(w, rel) if w else None


def vw_sha(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except (OSError, TypeError):
        return None


def vw_load_outputs(in_dir, exclude):
    """step 2b's load_outputs (t2b_rms_verdict.py :87-96) for step 3's files: every ts3_fwd*.json, ts3_bwd*.json and
    ts3_cpu*.json under in_dir (recursive, sorted), the files of `exclude` (the predictor files, by real path) left out.
    -> ({"fwd", "bwd", "cpu": [(path, object or None, problem)]}, [left out]); a file that is not a readable JSON object is
    kept with None and its problem."""
    outs = {"fwd": [], "bwd": [], "cpu": []}
    left = []
    ex = {os.path.realpath(p) for p in exclude if isinstance(p, str) and p}
    if not isinstance(in_dir, str) or not os.path.isdir(in_dir):
        return outs, left
    for dp, dn, fn in os.walk(in_dir):
        dn.sort()
        for f in sorted(fn):
            for k in outs:
                if f.startswith(f"ts3_{k}") and f.endswith(".json"):
                    p = os.path.join(dp, f)
                    if os.path.realpath(p) in ex:
                        left.append(p)
                        continue
                    o, why = vw_read_obj(p)
                    outs[k].append((p, o, why))
    return outs, left


def vw_records(outs):
    """Every record of every part of the drivers' outputs (fwd, then bwd; files in walk order, parts in file order); a record
    that is not a JSON object is read as {} (no key: records_complete reads it as an extra record). -> (records, where,
    problems)."""
    rs, where, prob = [], [], []
    for k in ("fwd", "bwd"):
        for p, o, _why in outs[k]:
            parts = o.get("parts") if isinstance(o, dict) else None
            if not isinstance(parts, dict):
                prob.append(f"{p}: no parts")
                continue
            for part, pr in parts.items():
                lst = pr.get("records") if isinstance(pr, dict) else None
                if not isinstance(lst, list):
                    continue
                bad = sum(1 for r in lst if not isinstance(r, dict))
                if bad:
                    prob.append(f"{p} {part}: {bad} records not JSON objects, read as {{}}")
                rs += [r if isinstance(r, dict) else {} for r in lst]
                where.append([p, part, len(lst)])
    return rs, where, prob


def vw_registered_keys(expect_path):
    """The registered keys of --expect (enum_keys' form: rows with a six-field "key"); [] with the problem when the file is
    unreadable or a row is malformed (records_complete then reads false)."""
    o, why = vw_read_obj(expect_path)
    if why is not None:
        return [], [f"expect: {why}"]
    rows = o.get("rows")
    if not isinstance(rows, list) or not rows:
        return [], ["expect: no rows list"]
    keys = []
    for r in rows:
        k = r.get("key") if isinstance(r, dict) else None
        if not (isinstance(k, list) and len(k) == 6):
            return [], [f"expect: a row without a six-field key: {r!r}"[:300]]
        keys.append(tuple(k))
    return keys, []


def vw_no_base(slot, gi):
    """The seed function where the base cannot be read: it equals no seed, so criteria()'s own layout_ok reads false."""
    return "no base"


def vw_seed_fn(outs):
    """S3-40 (5), S3-41 (2): the block base through ts3_fwd.census_base from the census record that every DRIVER output's
    header names (ts3_fwd.header :994-999: base_given_by "census"; args census_record, census_sha, block), all the same;
    then ts3_fwd.seed_fn_of. Otherwise vw_no_base. -> (seed_fn, info); the base is never returned, printed or written."""
    prob, triples = [], set()
    drv = [(p, o) for k in ("fwd", "bwd") for p, o, _w in outs[k]]
    if not drv:
        prob.append("no driver output")
    for p, o in drv:
        if not isinstance(o, dict):
            prob.append(f"{p}: not a readable JSON object")
            continue
        if o.get("base_given_by") != "census":
            prob.append(f"{p}: base_given_by {o.get('base_given_by')!r}, not 'census'")
            continue
        a = o.get("args") if isinstance(o.get("args"), dict) else {}
        t = (a.get("census_record"), a.get("census_sha"), a.get("block"))
        if not all(isinstance(x, str) and x for x in t):
            prob.append(f"{p}: the header names no census record, sha file and block")
            continue
        triples.add((os.path.realpath(t[0]), os.path.realpath(t[1]), t[2]))
    if len(triples) > 1:
        prob.append(f"the driver outputs name {len(triples)} different census records")
    info = {"census": [list(t) for t in sorted(triples)], "read": False, "problems": prob}
    if prob or len(triples) != 1:
        return vw_no_base, info
    rec, sha, blk = next(iter(triples))
    try:
        import ts3_fwd as vw_f3                       # only here: the drivers' census_base and seed_fn_of (torch, CPU)
        fn = vw_f3.seed_fn_of(vw_f3.census_base(rec, sha, blk))
    except (SystemExit, Exception) as e:  # noqa: BLE001
        prob.append(f"census_base refused: {e!r}"[:300])
        return vw_no_base, info
    if not callable(fn):
        prob.append("no seed function")
        return vw_no_base, info
    info["read"] = True
    return fn, info


# ---------------------------------------------------------------- the lane-level fields
def vw_first(lane):
    v = lane.get("first_metal_chunk_start") if isinstance(lane, dict) else None
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def vw_set_fixed(pa, pb, first):
    """T3.2 as step 2b reads a6_set_fixed (t2b_rms_verdict.py :370-373): both files readable JSON objects, equal byte for
    byte, both mtimes before the lane's first Metal chunk. -> (ok, info)."""
    oa, wa = vw_read_obj(pa)
    ob, wb = vw_read_obj(pb)
    prob = [f"{n}: {w}" for n, w in (("first", wa), ("second", wb)) if w is not None]
    equal = before = False
    if oa is not None and ob is not None:
        try:
            with open(pa, "rb") as f1, open(pb, "rb") as f2:
                equal = f1.read() == f2.read()
            before = first is not None and max(os.path.getmtime(pa), os.path.getmtime(pb)) < first
        except OSError as e:
            prob.append(f"unreadable: {e!r}"[:300])
            equal = before = False
    if not equal:
        prob.append("the two runs are not equal byte for byte")
    if first is None:
        prob.append("first_metal_chunk_start absent or not a number")
    elif not before:
        prob.append("a run's mtime is not before the first Metal chunk")
    return bool(equal and before), {"equal_bytes": bool(equal), "before_first_metal_chunk": bool(before),
                                    "sha256": [vw_sha(pa), vw_sha(pb)], "problems": prob}


def vw_flag(path, name):
    o, why = vw_read_obj(path)
    if why is not None:
        return False, [why]
    return o.get(name) is True, ([] if o.get(name) is True else [f"{name} {o.get(name)!r}"])


def vw_cpu_part(path, part):
    """-> (the part's dict or None, problems) of a ts3_cpu output."""
    o, why = vw_read_obj(path)
    if why is not None:
        return None, [why]
    pr = o.get("parts").get(part) if isinstance(o.get("parts"), dict) else None
    return (pr, []) if isinstance(pr, dict) else (None, [f"no part {part}"])


def vw_reading_units_ok(u):
    """T8.4 reading_units_ok: ts3_cpu's units all true (part_units: ok and its summary of the eight units), the reading
    units 88 with 91 open forms caught, the expectation units 9 with 8 open forms caught."""
    if not isinstance(u, dict):
        return False, ["no units part"]
    prob = []
    if u.get("ok") is not True:
        prob.append(f"units ok {u.get('ok')!r}")
    s = u.get("summary")
    if not isinstance(s, dict) or sorted(s) != sorted(VW_UNITS) or not all(v is True for v in s.values()):
        prob.append(f"units summary {s!r}"[:300])
    uu = u.get("units") if isinstance(u.get("units"), dict) else {}
    rd = uu.get("reading") if isinstance(uu.get("reading"), dict) else {}
    if rd.get("ok") is not True or any(rd.get(k) != n or isinstance(rd.get(k), bool) for k, n in VW_READING_COUNTS.items()):
        prob.append(f"reading units {({k: rd.get(k) for k in ('ok',) + tuple(VW_READING_COUNTS)})}")
    ex = uu.get("expect") if isinstance(uu.get("expect"), dict) else {}
    res = ex.get("result") if isinstance(ex.get("result"), dict) else {}
    cl, te = res.get("closed"), res.get("teeth")
    if not (ex.get("ok") is True and res.get("closed_all_true") is True and res.get("every_open_form_caught") is True
            and isinstance(cl, (dict, list)) and isinstance(te, (dict, list)) and (len(cl), len(te)) == VW_EXPECT_COUNTS):
        prob.append("expectation units not 9 true with 8 open forms caught")
    return not prob, prob


def vw_judging_env(outs, extra):
    """step 2b's judging_env_empty (t2b_rms_verdict.py :445-446) over the drivers' and ts3_cpu's outputs (the walk's and the
    --cpu-units / --cpu-a6v files): at least one output; each a readable JSON object with judging_env {} and
    judging_env_checked a non-empty list."""
    envs = [(p, o) for k in outs for p, o, _w in outs[k]]
    seen = {os.path.realpath(p) for p, _o in envs}
    for p in extra:
        if isinstance(p, str) and p and os.path.realpath(p) not in seen:
            seen.add(os.path.realpath(p))
            envs.append((p, vw_read_obj(p)[0]))
    prob = [] if envs else ["no output"]
    for p, o in envs:
        e = o.get("judging_env") if isinstance(o, dict) else None
        chk = o.get("judging_env_checked") if isinstance(o, dict) else None
        if not (e == {} and isinstance(e, dict) and isinstance(chk, list) and chk):
            prob.append(f"{p}: judging_env {e!r}, judging_env_checked {'a non-empty list' if isinstance(chk, list) and chk else repr(chk)}")
    return not prob, prob


def vw_all_true(c):
    """criteria_all_true (step 2b's main :487): exactly T8.4's 47 names, each literally True."""
    return isinstance(c, dict) and set(c) == set(VW_FIELDS) and all(c[f] is True for f in VW_FIELDS)


def vw_cut(p):
    """A field's problems in JSON form, every list cut at VW_MAX_PROBLEMS items -> (problems, count): the count of a list its
    length, of a dict the summed lengths of its list values (info_separate's form), else 0."""
    if isinstance(p, (list, tuple)):
        return json.loads(json.dumps(list(p)[:VW_MAX_PROBLEMS], default=str)), len(p)
    if isinstance(p, dict):
        out = {str(k): (vw_cut(v)[0] if isinstance(v, (list, tuple, dict)) else v) for k, v in p.items()}
        return json.loads(json.dumps(out, default=str)), sum(len(v) for v in p.values() if isinstance(v, (list, tuple)))
    return json.loads(json.dumps(p, default=str)), 0


# ---------------------------------------------------------------- the tables (deciding nothing)
def vw_registered_input(path, reg):
    """(object or None, record) of a frozen input; the registered default must carry the registered sha256, else the
    object is None (the table reads an error; no criterion changes)."""
    sha = vw_sha(path)
    regp = vw_wizard_path(reg[0])
    same = isinstance(path, str) and regp is not None and os.path.realpath(path) == os.path.realpath(regp)
    rec = {"path": os.path.realpath(path) if isinstance(path, str) else path, "sha256": sha, "registered_default": same,
           "registered_sha256": sha == reg[1]}
    if sha is None or (same and sha != reg[1]):
        return None, rec
    o, why = vw_read_obj(path)
    if why is not None:
        rec["problem"] = why
    return o, rec


def vw_ratio(m):
    """The ratio of one judged part of an entry: e_inf / bound_inf and, where both are stated, e2 / bound2; the largest
    finite one, or None (information)."""
    if not isinstance(m, dict):
        return None
    out = []
    for e, b in (("einf", "boundinf"), ("e2", "bound2")):
        x, y = m.get(e), m.get(b)
        if _finite(x) and _finite_pos(y):
            out.append(x / y)
    return max(out) if out else None


def vw_entry_ratios(rec):
    ent = rec.get("entries")
    if not isinstance(ent, dict):
        return {}
    out = {}
    for nm, m in ent.items():
        if isinstance(m, dict):
            for tag, mm in judged_parts(rec.get("suite"), nm, m):
                out[tag + nm] = vw_ratio(mm)
    return out


def vw_worst(rec):
    v = [x for x in vw_entry_ratios(rec).values() if x is not None]
    return max(v) if v else None


def vw_recipe_key(k):
    """The recipe of a key as B2's rows name it (t_tables.py recipe :172-176): T15 '-'; T16 'INTER' on a functional arm of
    the registered ARM_PROPS, else '()'; None for an arm outside ARM_PROPS."""
    if k[0] == "T15":
        return "-"
    p = arm_props(k[0], k[4])
    return None if p is None else ("INTER" if p[1] else "()")


def vw_rates(b2):
    """B2's stored rows at 64 (b2_verdict_64.json per_b_auto."64".false_stop, as t_tables.py :479-482 reads them):
    {(suite, cell, group, recipe, block arm): (k, n)}."""
    rate = {}
    for row in ((b2.get("per_b_auto") or {}).get("64") or {}).get("false_stop") or []:
        s, c, g, rec, arm, k, n = row[:7]
        rate[(s, c, g, rec, arm)] = (k, n)
    return rate


def vw_index(records):
    idx = collections.defaultdict(list)
    for r in records:
        k = _key(r)
        if k is not None:
            idx[tuple(k)].append(r)
    return idx


def vw_class_of(idx, k):
    hit = idx.get(tuple(k), [])
    if len(hit) != 1:
        return f"absent or repeated ({len(hit)})"
    return classify(hit[0])[0]


def vw_t_information(records):
    cnt, rows = collections.Counter(), []
    for r in records:
        if _rk(r) not in RATIO_KINDS:
            continue
        c, why = classify(r)
        cnt[c] += 1
        if c.startswith("information:"):
            rows.append({"key": _key(r), "class": c, "why": vw_cut(why)[0], "worst_ratio": vw_worst(r)})
    return {"classes": dict(sorted(cnt.items())), "records": rows}


def vw_t_status_stop(records):
    rows = []
    for r in records:
        k = _key(r)
        if k is None or (k[0], k[2], k[3]) not in STATUS_STOP_PAIRS or _rk(r) not in RATIO_KINDS:
            continue
        c, why = classify(r)
        rows.append({"key": k, "class": c, "why": vw_cut(why)[0], "ratios": vw_entry_ratios(r)})
    return {"n": len(rows), "registered": REGISTERED_COUNTS["status_stop"], "records": rows}


def vw_t_part_t(records, registered_keys, rate):
    """T2b (9): part T's records (T16, the covered cells, group outlier, recipe INTER by the key's arm): per record its class,
    the two entries' ratios and B2's rate; the expected count beside the observed."""
    cells = sorted({(s, c, g) for s, c, g, _r, _e in PART_T_ENTRIES})
    idx = vw_index(records)
    rows, exp = [], 0.0
    for k in registered_keys:
        k = list(k)
        if (k[0], k[2], k[3]) not in cells or count_class(k) != "ratio" or vw_recipe_key(k) != "INTER":
            continue
        kn = rate.get((k[0], k[2], k[3], "INTER", block_arm(k[4])))
        p = kn[0] / kn[1] if kn and kn[1] else None
        exp += p or 0.0
        hit = idx.get(tuple(k), [])
        rr = vw_entry_ratios(hit[0]) if len(hit) == 1 else {}
        rows.append({"key": k, "class": vw_class_of(idx, k), "dln1_w": rr.get("dln1_w"), "dln2_w": rr.get("dln2_w"),
                     "b2_rate": list(kn) if kn else None})
    cls = collections.Counter(x["class"] for x in rows)
    return {"n": len(rows), "expected_failing": round(exp, 4), "observed": dict(sorted(cls.items())),
            "observed_failing": sum(v for c, v in cls.items() if c != "ok"), "records": rows}


def vw_t_expected(records, registered_keys, rate):
    """T2b (9): the expected false failures of the lane's ratio records (count_class "ratio" of the registered keys) from
    B2's rates by (suite, cell, group, recipe, block arm), with part T's entries judged and apart; the observed classes."""
    idx = vw_index(records)
    rows = collections.OrderedDict()
    tot = {"n_ratio_records": 0, "n_rated_by_b2": 0, "n_not_rated_by_b2": 0, "expected_with_part_T_entries_judged": 0.0,
           "expected_with_part_T_entries_apart": 0.0}
    obs = collections.Counter()
    for k in registered_keys:
        k = list(k)
        if count_class(k) != "ratio":
            continue
        rc = vw_recipe_key(k)
        g = (k[0], k[2], k[3], rc, block_arm(k[4]))
        row = rows.setdefault("|".join(str(x) for x in g), {"n": 0, "rate": None, "expected_judged": 0.0,
                                                            "expected_apart": 0.0, "observed": collections.Counter()})
        tot["n_ratio_records"] += 1
        row["n"] += 1
        kn = rate.get(g)
        c = vw_class_of(idx, k)
        row["observed"][c] += 1
        obs[c] += 1
        if kn is None or not kn[1]:
            tot["n_not_rated_by_b2"] += 1
            continue
        tot["n_rated_by_b2"] += 1
        p = kn[0] / kn[1]
        row["rate"] = list(kn)
        row["expected_judged"] += p
        tot["expected_with_part_T_entries_judged"] += p
        if not ((k[0], k[2], k[3], "INTER", "dln1_w") in PART_T_ENTRIES and rc == "INTER"):
            row["expected_apart"] += p
            tot["expected_with_part_T_entries_apart"] += p
    for v in rows.values():
        v["observed"] = dict(sorted(v["observed"].items()))
        v["expected_judged"], v["expected_apart"] = round(v["expected_judged"], 4), round(v["expected_apart"], 4)
    for t in ("expected_with_part_T_entries_judged", "expected_with_part_T_entries_apart"):
        tot[t] = round(tot[t], 4)
    tot["observed"] = dict(sorted(obs.items()))
    tot["observed_not_ok"] = sum(v for c, v in obs.items() if c != "ok")
    return {"totals": tot, "rows": {k: v for k, v in rows.items() if v["rate"] is None or v["rate"][0] or
                                    any(c != "ok" for c in v["observed"])},
            "n_rows": len(rows), "rows_listed": "rows with a rate above 0, without a rate, or with a class other than ok"}


def vw_t_never_run(records):
    """Step 2b's registered never-run (arm, group) pairs (tests/t2b_rms_verdict.py NEVER_RUN :44-53, T2.7, S2B-21 O-T12) on
    step 3's judged grid records by key: judged, failing (classify() not ok), worst ratio. Information."""
    src = getattr(VW_S2B, "__file__", None)
    if vw_sha(src) != VW_REG_S2B_VERDICT_SHA:
        return {"error": "tests/t2b_rms_verdict.py differs from its pinned sha256"}
    out = []
    for suite in sorted(VW_S2B.NEVER_RUN):
        for arm, grp in VW_S2B.NEVER_RUN[suite]:
            sel = _sel_key(records, lambda k, s=suite, a=arm, g=grp: k[0] == s and k[1] == "grid" and k[4] == a and k[3] == g
                           and registered_kind(k) == "grid" and _judged(k))
            ws = [w for w in (vw_worst(r) for r in sel) if w is not None]
            out.append({"suite": suite, "arm": arm, "group": grp, "judged": len(sel),
                        "failing": sum(1 for r in sel if classify(r)[0] != "ok"), "worst_ratio": max(ws) if ws else None})
    return {"source": "tests/t2b_rms_verdict.py NEVER_RUN", "pairs": out,
            "pairs_with_records": sum(1 for x in out if x["judged"])}


def vw_t_b6(records, pred_rows):
    """T8.7's B6 table: per predictor row its key, mutant, ratio, must_catch and the Metal record's outcome (a mutant: caught
    by caught() on the registered form; a control: its classify() class); per mutant and per ratio band the counts."""
    idx = vw_index(records)
    rows, per, band = [], {}, {}
    for p in pred_rows:
        k = p.get("key")
        hit = idx.get(tuple(k), []) if isinstance(k, list) else []
        mut = p.get("mutant")
        if mut == "control":
            out = classify(hit[0])[0] if len(hit) == 1 else f"absent or repeated ({len(hit)})"
        else:
            out = (len(hit) == 1 and not mutation_form(hit[0]) and caught(hit[0]))
        r = p.get("ratio")
        rows.append([k, mut, r, p.get("must_catch"), out])
        if mut == "control":
            continue
        d = per.setdefault(str(mut), {"rows": 0, "must_catch": 0, "must_catch_caught": 0, "caught": 0})
        d["rows"] += 1
        d["must_catch"] += p.get("must_catch") is True
        d["must_catch_caught"] += p.get("must_catch") is True and out is True
        d["caught"] += out is True
        bn = ">=37.5" if _finite(r) and r >= VW_MUST else ("[1,37.5)" if _finite(r) and r >= 1 else
                                                           ("<1" if _finite(r) else "not finite"))
        b = band.setdefault(bn, {"rows": 0, "caught": 0})
        b["rows"] += 1
        b["caught"] += out is True
    ctl = [x for x in rows if x[1] == "control"]
    return {"n_rows": len(rows), "per_mutant": dict(sorted(per.items())), "bands": dict(sorted(band.items())),
            "controls": {"n": len(ctl), "ok": sum(1 for x in ctl if x[4] == "ok")},
            "rows_form": ["key", "mutant", "ratio", "must_catch", "caught or control class"], "rows": rows}


def vw_t_a6(records, must):
    idx = vw_index(records)
    rows = []
    for row in must:
        if not (isinstance(row, (list, tuple)) and len(row) == 4):
            rows.append([row, None, False])
            continue
        suite, mutant, cell, group = row
        vs = ONLOAD_VARIANTS if (suite == "T16" and mutant == ONLOAD) else RMS_VARIANTS.get(suite, ())
        for v in vs:
            hit = idx.get((suite, "mutation_rms", cell, group, v, mutant), [])
            rows.append([[suite, mutant, cell, group], v, len(hit) == 1 and not mutation_form(hit[0]) and caught(hit[0])])
    return {"n": len(rows), "caught": sum(1 for x in rows if x[2] is True), "rows": rows}


def vw_t_b7(records, registered_keys):
    """T8.7: B7's counts per (cell, arm, site) over the records carrying "b7" (positions, counted, mismatches) and the teeth
    per (cell, block arm, site, form) of the registered table (wrong form's mismatches summed over the base-group items);
    the fp_contract-fast arms' bits apart (information, T4 (d))."""
    by, fast = {}, {}
    for r in records:
        k = _key(r)
        b7 = r.get("b7")
        if k is None or not isinstance(b7, dict):
            continue
        tgt = fast if k[4] in FP_FAST_ARMS else by
        for s, v in b7.items():
            if s in ("wrong", "route") or not (isinstance(v, list) and len(v) == 5):
                continue
            d = tgt.setdefault(f"{k[2]}|{k[4]}|{s}", {"records": 0, "positions": 0, "counted": 0, "mismatches": 0})
            d["records"] += 1
            for i, f in ((0, "positions"), (1, "counted"), (2, "mismatches")):
                d[f] += v[i] if isinstance(v[i], int) and not isinstance(v[i], bool) else 0
    items = _b7_items(records, True)
    teeth = {}
    for row in b7_table(registered_keys):
        for f in b7_forms(*row):
            tot = 0
            for _k, b7 in items.get(tuple(row), []):
                ws = (b7.get("wrong") or {}).get(row[2])
                if isinstance(ws, dict) and isinstance(ws.get(f), int) and not isinstance(ws.get(f), bool):
                    tot += ws[f]
            teeth[f"{row[0]}|{row[1]}|{row[2]}|{f}"] = tot
    return {"per_cell_arm_site": dict(sorted(by.items())), "teeth": dict(sorted(teeth.items())),
            "teeth_items": len(teeth), "teeth_zero": sorted(t for t, v in teeth.items() if v <= 0),
            "fp_contract_fast": dict(sorted(fast.items()))}


def vw_t_coverage(records, tables):
    cov = tables.get("coverage") if isinstance(tables, dict) else None
    if not isinstance(cov, dict):
        return {"error": "no coverage in the registered tables"}
    n = collections.Counter()
    for r in records:
        k = _key(r)
        if k is not None:
            n[f"{k[2]}/{k[4]}"] += 1
    out = {}
    for cat, lst in sorted(cov.items()):
        lst = lst if isinstance(lst, list) else []
        out[cat] = {"cells_arms": len(lst), "records": sum(n[x] for x in lst),
                    "cells_arms_without_record": sorted(x for x in lst if not n[x])}
    return out


def vw_t_one_d(records, tables):
    """T2.8: the 1-D partial sums' largest ratio of the T16 min and alt arms per auto cell beside B2's largest (t_tables'
    one_d_largest_per_cell_without_part_T). Information."""
    b2 = tables.get("one_d_largest_per_cell_without_part_T") if isinstance(tables, dict) else None
    out = {}
    for r in records:
        k = _key(r)
        if k is None or k[0] != "T16" or k[1] != "grid" or k[4] not in ("min", "alt") or not _judged(k):
            continue
        for e, v in vw_entry_ratios(r).items():
            base = e[4:] if e.startswith("e2e:") else e
            if base in VW_ONE_D and v is not None:
                d = out.setdefault(k[2], {"min": None, "alt": None, "b2_largest": (b2 or {}).get(k[2])})
                d[k[4]] = v if d[k[4]] is None or v > d[k[4]] else d[k[4]]
    return dict(sorted(out.items()))


def vw_t_a7_other(records):
    out = []
    for r in records:
        k = _key(r)
        if k is not None and isinstance(r.get("a7"), dict) and not a7_scope(k):
            out.append({"key": k, "a7": r["a7"]})
    return {"n": len(out), "records": out}


def vw_t_timings(outs):
    rows, tot = [], collections.Counter()
    for k in outs:
        for p, o, _w in outs[k]:
            if not isinstance(o, dict):
                continue
            parts = o.get("parts") if isinstance(o.get("parts"), dict) else {}
            ps = {}
            for pn, pr in parts.items():
                if isinstance(pr, dict):
                    s = pr.get("seconds")
                    ps[pn] = {"seconds": s, "records": len(pr.get("records")) if isinstance(pr.get("records"), list) else None}
                    tot[k] += s if _finite(s) else 0
            rows.append({"path": p, "driver": o.get("driver"), "started": o.get("started"), "finished": o.get("finished"),
                         "max_rss_GB_self": o.get("max_rss_GB_self"), "parts": ps})
    return {"outputs": rows, "seconds_by_driver": {k: round(v, 1) for k, v in sorted(tot.items())},
            "t26_estimate_minutes_per_run": list(VW_T26_MINUTES)}


def vw_refcheck_scores(records):
    """RefCheck's scores_1e4 cases under their own heading (step 2b's refcheck_scores_1e4 form, :354-357)."""
    out = []
    for i, nm in enumerate(RC_ROWS):
        if nm not in RC_CHECK_ROWS:
            continue
        hit = [r for r in records if _key(r) == ["RC", "refcheck", RC_CELL, "refcheck", nm, i]]
        if len(hit) != 1 or not isinstance(hit[0].get("report"), dict):
            continue
        v = refcheck_row_verdict(hit[0].get("ok_check"), hit[0]["report"])
        for which, cases in v["scores_1e4_cases"].items():
            for cs in cases:
                out.append({"row": nm, "call": which, "B": cs.get("B"), "kv_only": cs.get("kv_only"),
                            "fails": cs.get("fails"), "worst": cs.get("worst_einf_over_bound")})
    return out


def vw_table(fn, *args):
    """A table never stops the writer: an exception reads {"error"} (the criteria were computed before)."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{e!r}"[:300]}


# ---------------------------------------------------------------- verdict and main (step 2b's :307-503 form)
def verdict(in_dir, expect, a6, a6_b, lane_checks, b6, b6_b, cpu_units, cpu_a6v, b2_rates=None, tables=None):
    """-> the verdict dict (without criteria_all_true and written, which main adds). b2_rates / tables None: the registered
    files under $WIZARD_ROOT (none without WIZARD_ROOT: the tables that need them then read an error)."""
    b2_rates = vw_wizard_path(VW_REG_B2_RATES[0]) if b2_rates is None else b2_rates
    tables = vw_wizard_path(VW_REG_TABLES[0]) if tables is None else tables
    outs, left = vw_load_outputs(in_dir, (a6, a6_b, b6, b6_b))
    records, where, rprob = vw_records(outs)
    keys, kprob = vw_registered_keys(expect)
    seed_fn, base = vw_seed_fn(outs)
    a6a, a6w = vw_read_obj(a6)
    b6a, b6w = vw_read_obj(b6)
    pprob = [f"a6: {a6w}"] if a6w else []
    pprob += [f"b6: {b6w}"] if b6w else []
    must = a6a.get("must_catch") if isinstance(a6a, dict) else None
    if not isinstance(must, list):
        pprob.append("a6: must_catch not a list, read as []")
        must = []
    pred = b6a.get("rows") if isinstance(b6a, dict) else None
    if not isinstance(pred, list) or not all(isinstance(p, dict) for p in pred):
        pprob.append("b6: rows not a list of objects, read as []")
        pred = []
    crit = criteria(records, keys, pred, must, seed_fn)
    c, fields = {}, {}
    for f in VW_RECORD_FIELDS:
        v = crit.get(f) if isinstance(crit, dict) else None
        ok = isinstance(v, tuple) and len(v) == 2 and v[0] is True
        prob, n = vw_cut(v[1]) if isinstance(v, tuple) and len(v) == 2 else (["criteria() returned no such field"], 1)
        if f == "layout_ok" and base["problems"]:
            prob = (prob if isinstance(prob, list) else [prob]) + [f"base: {x}" for x in base["problems"]]
            n += len(base["problems"])
        if f == "records_complete" and (kprob or rprob):
            prob = (prob if isinstance(prob, list) else [prob]) + kprob + rprob
            n += len(kprob) + len(rprob)
        c[f] = ok
        fields[f] = {"ok": ok, "source": "criteria()", "n_problems": n, "problems": prob}
    lane, lw = vw_read_obj(lane_checks) if lane_checks else (None, "no file given")
    first = vw_first(lane)
    lv = {}
    ok6, a6info = vw_set_fixed(a6, a6_b, first)
    lv["a6_rms_set_fixed"] = (ok6, a6info["problems"])
    ok6, b6info = vw_set_fixed(b6, b6_b, first)
    lv["b6_set_fixed"] = (ok6, b6info["problems"])
    lv["a6_rms_every_mutant_must_catch"] = vw_flag(a6, "every_mutant_has_must_catch")
    lv["b6_every_mutant_must_catch"] = vw_flag(b6, "every_mutant_has_must_catch")
    u, up = vw_cpu_part(cpu_units, "units")
    ok, p = vw_reading_units_ok(u)
    lv["reading_units_ok"] = (ok, up + p)
    v6, vp = vw_cpu_part(cpu_a6v, "a6v")
    lv["a6_rms_validate_ok"] = ((v6 or {}).get("ok") is True, vp + ([] if (v6 or {}).get("ok") is True else
                                                                     [f"a6v ok {(v6 or {}).get('ok')!r}"]))
    lv["judging_env_empty"] = vw_judging_env(outs, (cpu_units, cpu_a6v))
    for k in ("hashes_start_eq_end", "chunks_equal_expected", "census_ok"):
        val = lane.get(k) if isinstance(lane, dict) else None
        lv[k] = (val is True, [] if val is True else [f"lane checks: {k} {val!r}" + (f" ({lw})" if lw else "")])
    for f in VW_LANE_FIELDS:
        ok, prob = lv[f]
        c[f] = ok is True
        pr, n = vw_cut(prob)
        fields[f] = {"ok": c[f], "source": "lane", "n_problems": n, "problems": pr}
    criteria_out = {f: c[f] for f in VW_FIELDS}
    b2, b2rec = vw_registered_input(b2_rates, VW_REG_B2_RATES)
    tb, tbrec = vw_registered_input(tables, VW_REG_TABLES)
    rate = vw_rates(b2) if isinstance(b2, dict) else None
    no = {"error": "registered input unreadable or its sha256 differs"}
    tabs = {"information": vw_table(vw_t_information, records),
            "status_stop_records": vw_table(vw_t_status_stop, records),
            "part_T_records": vw_table(vw_t_part_t, records, keys, rate) if rate is not None else no,
            "expected_false_failures": vw_table(vw_t_expected, records, keys, rate) if rate is not None else no,
            "never_run_pairs": vw_table(vw_t_never_run, records),
            "b6": vw_table(vw_t_b6, records, pred), "a6_rms": vw_table(vw_t_a6, records, must),
            "b7": vw_table(vw_t_b7, records, keys),
            "coverage": vw_table(vw_t_coverage, records, tb) if tb is not None else no,
            "one_d_partial_sums": vw_table(vw_t_one_d, records, tb) if tb is not None else no,
            "a7_other_cells": vw_table(vw_t_a7_other, records), "timings": vw_table(vw_t_timings, outs)}
    ck = sorted(crit) if isinstance(crit, dict) else []
    by_sp = collections.Counter(f"{k[0]}:{k[1]}" for k in (_key(r) for r in records) if k is not None)
    return {"criteria": criteria_out, "fields": fields,
            "criteria_keys": {"missing": sorted(set(VW_RECORD_FIELDS) - set(ck)), "extra": sorted(set(ck) - set(VW_RECORD_FIELDS))},
            "base": base, "a6": a6info, "b6": b6info,
            "counts": {"records": len(records), "registered_keys": len(keys),
                       "by_class": {str(k): v for k, v in sorted(class_counts(records).items(), key=lambda x: str(x[0]))},
                       "registered_by_class": dict(CLASS_COUNTS), "by_suite_part": dict(sorted(by_sp.items())),
                       "by_file_part": where},
            "tables": tabs, "refcheck_scores_1e4": vw_table(vw_refcheck_scores, records),
            "inputs": {"in_dir": in_dir, "outputs": {k: [p for p, _o, _w in outs[k]] for k in outs},
                       "unreadable_outputs": [[p, w] for k in outs for p, o, w in outs[k] if o is None],
                       "left_out_of_the_walk": left, "expect": expect, "expect_sha256": vw_sha(expect),
                       "a6": [a6, a6_b], "b6": [b6, b6_b], "cpu_units": cpu_units, "cpu_a6v": cpu_a6v,
                       "lane_checks": lane_checks, "lane_checks_problem": lw, "b2_rates": b2rec, "tables": tbrec,
                       "problems": kprob + rprob + pprob}}


def vw_under(path, root):
    p, r = os.path.realpath(path), os.path.realpath(root)
    return p == r or p.startswith(r + os.sep)


def main(argv=None):
    ap = argparse.ArgumentParser(description=VW_USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--expect", required=True)
    ap.add_argument("--a6", required=True)
    ap.add_argument("--a6-b", required=True)
    ap.add_argument("--lane-checks", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--b6", required=True)
    ap.add_argument("--b6-b", required=True)
    ap.add_argument("--cpu-units", required=True)
    ap.add_argument("--cpu-a6v", required=True)
    ap.add_argument("--b2-rates", default=None)       # default: $WIZARD_ROOT/ + VW_REG_B2_RATES[0]
    ap.add_argument("--tables", default=None)         # default: $WIZARD_ROOT/ + VW_REG_TABLES[0]
    a = ap.parse_args(argv)
    if VW_PT.wizard_root() is None:
        ap.error("ts3_verdict reads and guards the Wizard project's step-3 records ($WIZARD_ROOT/runs/metal-tfm, "
                 "$WIZARD_ROOT/tmp/step3): WIZARD_ROOT not set")
    a.b2_rates = vw_wizard_path(VW_REG_B2_RATES[0]) if a.b2_rates is None else a.b2_rates
    a.tables = vw_wizard_path(VW_REG_TABLES[0]) if a.tables is None else a.tables
    if vw_under(a.out, VW_REPO):
        ap.error("--out lies inside the repository (work-order rule 5)")
    if vw_under(a.out, vw_wizard_path(VW_RUNS_REL)):
        ap.error("--out lies under runs/metal-tfm (a problem may quote a record's seeds; work-order rule 7)")
    v = verdict(a.in_dir, a.expect, a.a6, a.a6_b, a.lane_checks, a.b6, a.b6_b, a.cpu_units, a.cpu_a6v, a.b2_rates, a.tables)
    v["criteria_all_true"] = vw_all_true(v["criteria"])
    v["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True, default=str)
    n = len(v["criteria"])
    print(f"wrote {a.out} records={n}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(2)
