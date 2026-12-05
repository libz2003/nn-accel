"""RTanh literals check: every copy of every constant (c, p0..p9, q0..q10) is the exact double of rtanh.json, and rtanh.json is the Remez
record rounded to double:
  - rtanh.json: value, repr, 16-hex-digit bits and hexfloat agree; p0 = q0 = 1; c = 19.0625; its p1..p9 / q1..q10 are the record's
    40-digit strings rounded to nearest (float()); source_sha256 is the record's sha256;
  - c/rtanh.h: every #define (decimal literal, hexfloat comment, bits comment) and the values the compiler made of them (c_consts.c);
    no other floating-point literal in the code than 0.0, 1.0, -1.0;
  - js/rtanh.js and js/rtanh.mjs: every const (decimal, comments) and the exported COEFFS at run time (node, CommonJS and ESM);
  - python/rtanh.py: the module's C, P, Q, *_REPR, *_HEX, and its check_consts() (it must pass, and must refuse a 1-ulp change);
  - tools/make_rtanh.py --check: rtanh.json, the literal blocks and rtanh.mjs are what the generator writes;
  - with RTANH_PROTO=<dir of the prototype tanhx.json>: rtanh.json equals its variant b1 (c, p, q) bit for bit;
  - mutation test (the check itself is checked): in a copy of the library under tests/build/litmut/, each of the 22 constants is moved
    by +1 ulp (and, for c, p9, q10, also -1 ulp) in ONE copy at a time (C #define, JS const, .mjs const, Python P_REPR / Q_REPR /
    C_REPR, rtanh.json consistently in all its fields); both this file's checks and make_rtanh.py --check must report every case.
Writes tests/out/literals.json. usage: check_literals.py [--no-mutants]"""
import copy, hashlib, json, math, os, re, shutil, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests", "lib"))
import portable as PT  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tools"))
import make_rtanh  # noqa: E402

NAMES = ["C"] + [f"P{k}" for k in range(10)] + [f"Q{k}" for k in range(11)]
bits = lambda v: struct.pack(">d", v).hex()


def want_from_json(J):
    return dict(zip(NAMES, [J["c"]] + list(J["p"]) + list(J["q"])))


def literal_problems(root, run_compiler=True):
    """(results, problems) for the library copy at root"""
    res, bad = {}, []

    def need(key, ok, msg=None):
        res[key] = bool(ok)
        if not ok:
            bad.append(msg or key)

    J = json.load(open(os.path.join(root, "rtanh.json"), encoding="utf-8"))
    W = want_from_json(J)
    # rtanh.json internally consistent
    ok = (len(J["p"]) == 10 and len(J["q"]) == 11 and J["p"][0] == 1.0 and J["q"][0] == 1.0 and J["c"] == 19.0625
          and J["c_repr"] == repr(J["c"]) and J["c_hex"] == bits(J["c"]) and J["c_hexfloat"] == J["c"].hex())
    for k in ("p", "q"):
        ok = ok and all(J[k + "_repr"][i] == repr(v) and float(J[k + "_repr"][i]) == v and J[k + "_hex"][i] == bits(v)
                        and J[k + "_hexfloat"][i] == v.hex() and float.fromhex(J[k + "_hexfloat"][i]) == v for i, v in enumerate(J[k]))
    need("json_internally_consistent", ok)
    # rtanh.json = the record rounded to nearest
    rp = os.path.join(root, J["provenance"]["source"])
    rb = open(rp, "rb").read()
    R = json.loads(rb.decode("utf-8"))
    need("json_eq_record_rounded", [1.0] + [float(s) for s in R["p"]] == J["p"] and [1.0] + [float(s) for s in R["q"]] == J["q"]
         and float(R["c"]) == J["c"])
    need("json_record_sha256", hashlib.sha256(rb).hexdigest() == J["provenance"]["source_sha256"])
    need("json_fit_E_eq_record", J["fit"]["remez_E_rel"] == R["E"] and J["fit"]["remez_emax_on_grid"] == R["emax"])
    # C header text
    h = open(os.path.join(root, "c", "rtanh.h"), encoding="utf-8").read()
    for nm in NAMES:
        m = re.findall(r"^#define RTANH_" + nm + r" ([-0-9.e+]+) +/\* (0x[0-9a-fp.+-]+) = bits ([0-9a-f]{16}) \*/$", h, re.M)
        v = W[nm]
        need(f"c_define_{nm}", len(m) == 1 and float(m[0][0]) == v and float.fromhex(m[0][1]) == v and m[0][2] == bits(v),
             f"c/rtanh.h RTANH_{nm}: {m} != {v!r}")
    code = re.sub(r"/\*.*?\*/", "", h, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    code = re.sub(r"#define RTANH_[A-Z0-9]+ [^\n]*\n", "", code)
    lits = set(re.findall(r"(?<![\w.])(\d+\.\d*(?:e[-+]?\d+)?f?|\d+e[-+]?\d+f?)(?![\w.])", code))
    res["c_other_literals_seen"] = sorted(lits)
    need("c_no_other_float_literals", lits <= {"1.0", "0.0"}, f"c/rtanh.h: other float literals {sorted(lits)}")
    if run_compiler:
        exe = os.path.join(root, "tests", "build", "c_consts")
        os.makedirs(os.path.dirname(exe), exist_ok=True)
        subprocess.run(["clang", "-std=c11", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-o", exe,
                        os.path.join(root, "tests", "c_consts.c")], check=True)
        got = dict(l.split() for l in subprocess.run([exe], capture_output=True, text=True, check=True).stdout.split("\n") if l)
        need("c_compiled_values", all(got.get("RTANH_" + nm) == bits(W[nm]) for nm in NAMES),
             f"c/rtanh.h compiled values differ: {[nm for nm in NAMES if got.get('RTANH_' + nm) != bits(W[nm])]}")
    # JS text (both files) and run-time exports
    for fn in ("rtanh.js", "rtanh.mjs"):
        j = open(os.path.join(root, "js", fn), encoding="utf-8").read()
        for nm in NAMES:
            m = re.findall(r"^  const " + nm + r" = ([-0-9.e+]+); +// (0x[0-9a-fp.+-]+) = bits ([0-9a-f]{16})$", j, re.M)
            v = W[nm]
            need(f"js_{fn}_{nm}", len(m) == 1 and float(m[0][0]) == v and float.fromhex(m[0][1]) == v and m[0][2] == bits(v),
                 f"js/{fn} {nm}: {m} != {v!r}")
    prog = ("const path = require('path'), url = require('url');"
            "const R = require(path.join(process.argv[1], 'js', 'rtanh.js'));"
            "import(url.pathToFileURL(path.join(process.argv[1], 'js', 'rtanh.mjs')).href).then((M) => {"
            "const f = (A) => [A.COEFFS.c].concat(A.COEFFS.p, A.COEFFS.q).map((v) => { const b = Buffer.alloc(8); b.writeDoubleBE(v); return b.toString('hex'); });"
            "console.log(JSON.stringify({cjs: f(R), esm: f(M.default), esm_named: f(M)})); });")
    out = json.loads(subprocess.run(["node", "-e", prog, root], capture_output=True, text=True, check=True).stdout)
    wb = [bits(W[nm]) for nm in NAMES]
    for k in ("cjs", "esm", "esm_named"):
        need(f"js_runtime_COEFFS_{k}", out[k] == wb, f"js runtime COEFFS ({k}) differ")
    # Python module (imported from this copy, fresh)
    r = subprocess.run([sys.executable, "-I", "-B", "-c",
                        "import json, struct, sys; sys.path.insert(0, sys.argv[1]); import rtanh as m;"
                        "b = lambda v: struct.pack('>d', v).hex();"
                        "print(json.dumps({'vals': [b(m.C)] + [b(v) for v in m.P] + [b(v) for v in m.Q],"
                        " 'repr': [m.C_REPR] + list(m.P_REPR) + list(m.Q_REPR), 'hex': [m.C_HEX] + list(m.P_HEX) + list(m.Q_HEX)}))",
                        os.path.join(root, "python")], capture_output=True, text=True)
    if r.returncode != 0:
        need("py_module_imports", False, "python/rtanh.py does not import: " + r.stderr.strip().splitlines()[-1])
    else:
        o = json.loads(r.stdout)
        need("py_module_imports", True)
        need("py_values", o["vals"] == wb, "python/rtanh.py values differ")
        need("py_repr_hex", o["repr"] == [repr(W[nm]) for nm in NAMES] and o["hex"] == [W[nm].hex() for nm in NAMES],
             "python/rtanh.py repr / hex strings differ")
    # the generator's own check
    gb = make_rtanh.check(root)
    res["make_rtanh_check_problems"] = gb
    need("make_rtanh_check", not gb, f"make_rtanh --check: {gb}")
    return res, bad


def main():
    res, bad = literal_problems(ROOT)
    J = json.load(open(os.path.join(ROOT, "rtanh.json"), encoding="utf-8"))
    # the Python constants check (what io / model call): passes; refuses changes
    sys.path.insert(0, os.path.join(ROOT, "python"))
    import rtanh
    rtanh.check_consts()
    refused = {}
    for what, kw in [("p9 +1ulp", {"p": list(rtanh.P[:9]) + [math.nextafter(rtanh.P[9], math.inf)]}),
                     ("q0 -1ulp", {"q": [math.nextafter(1.0, 0.0)] + list(rtanh.Q[1:])}),
                     ("c +1ulp", {"c": math.nextafter(rtanh.C, math.inf)}), ("p as float32", {"p": [float(struct.unpack('<f', struct.pack('<f', v))[0]) for v in rtanh.P]}),
                     ("p too short", {"p": list(rtanh.P[:9])})]:
        try:
            rtanh.check_consts(**kw)
            refused[what] = False
        except rtanh.RTanhConstantsError:
            refused[what] = True
    jbad = copy.deepcopy(J)
    jbad["q"][10] = math.nextafter(jbad["q"][10], math.inf)
    pth = os.path.join(HERE, "build", "rtanh_bad.json")
    os.makedirs(os.path.dirname(pth), exist_ok=True)
    json.dump(jbad, open(pth, "w"))
    try:
        rtanh.check_consts(json_path=pth)
        refused["rtanh.json q10 +1ulp"] = False
    except rtanh.RTanhConstantsError:
        refused["rtanh.json q10 +1ulp"] = True
    res["py_check_consts_passes"] = True
    res["py_check_consts_refuses"] = refused
    if not all(refused.values()):
        bad.append(f"check_consts did not refuse: {[k for k, v in refused.items() if not v]}")
    # the prototype the design stage verified (optional)
    proto = os.environ.get("RTANH_PROTO")
    if proto:
        T = json.load(open(os.path.join(proto, "tanhx.json"), encoding="utf-8"))
        b1 = [v for v in T["variants"] if v["id"] == "b1"][0]
        ok = (b1["c"] == J["c"] and [float.fromhex(h) for h in b1["p_hex"]] == J["p"] and [float.fromhex(h) for h in b1["q_hex"]] == J["q"]
              and b1["p"] == J["p"] and b1["q"] == J["q"])
        res["json_eq_prototype_b1"] = ok
        res["prototype_tanhx_json_sha256"] = hashlib.sha256(open(os.path.join(proto, "tanhx.json"), "rb").read()).hexdigest()
        if not ok:
            bad.append("rtanh.json differs from the prototype's b1")
    else:
        res["json_eq_prototype_b1"] = "not run (set RTANH_PROTO)"
    # mutation test
    if "--no-mutants" not in sys.argv:
        res["mutants"] = mutants(J)
        if not res["mutants"]["all_caught"]:
            bad.append("mutation test: some 1-ulp changes were not caught")
    res["problems"] = bad
    res["passed"] = not bad
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    PT.write_json(os.path.join(HERE, "out", "literals.json"), res)
    m = res.get("mutants", {})
    print("literals:", "ALL MATCH" if not bad else bad, {k: m[k] for k in ("n_cases", "caught_by_literal_check", "caught_by_make_rtanh_check")} if m else "")
    sys.exit(0 if not bad else 1)


def mutants(J):
    base = os.path.join(HERE, "build", "litmut")
    os.makedirs(base, exist_ok=True)
    W = want_from_json(J)
    cases = []
    for nm in NAMES:
        dirs = [math.inf] + ([-math.inf] if nm in ("C", "P9", "Q10") else [])
        for to in dirs:
            for where in ("c", "js", "mjs", "py", "json"):
                cases.append((nm, to, where))
    out = {"n_cases": len(cases), "cases": {}}
    nl = nm_ = 0
    for i, (nm, to, where) in enumerate(cases):
        d = os.path.join(base, f"case{i:03d}")
        lib = os.path.join(d, "common", "rtanh")
        # every file of the copy is written afresh below (a rerun overwrites the same files; tests/build is git-ignored scratch)
        for sub in ("c", "js", "python", "tools", "provenance", "tests"):
            os.makedirs(os.path.join(lib, sub), exist_ok=True)
        for rel in ("rtanh.json", "c/rtanh.h", "js/rtanh.js", "js/rtanh.mjs", "python/rtanh.py", "tools/make_rtanh.py", "tools/make_mjs.js",
                    "tests/c_consts.c", J["provenance"]["source"]):
            shutil.copyfile(os.path.join(ROOT, rel), os.path.join(lib, rel))
        os.makedirs(os.path.join(d, "common", "rsilu", "c"), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, "..", "rsilu", "c", "rsilu.h"), os.path.join(d, "common", "rsilu", "c", "rsilu.h"))
        v = W[nm]
        nv = math.nextafter(v, to)
        if where == "c":
            p = os.path.join(lib, "c", "rtanh.h"); t = open(p).read()
            t2 = re.sub(r"^(#define RTANH_" + nm + r" )(\S+)", lambda m: m.group(1) + repr(nv), t, flags=re.M)
        elif where in ("js", "mjs"):
            p = os.path.join(lib, "js", "rtanh." + where); t = open(p).read()
            t2 = re.sub(r"^(  const " + nm + r" = )([^;]+);", lambda m: m.group(1) + repr(nv) + ";", t, flags=re.M)
        elif where == "py":
            p = os.path.join(lib, "python", "rtanh.py"); t = open(p).read()
            if nm == "C":
                t2 = t.replace(f"C_REPR = {repr(v)!r}", f"C_REPR = {repr(nv)!r}")
            else:
                t2 = re.sub(r"(?m)^    " + re.escape(repr(repr(v))) + ",$", "    " + repr(repr(nv)) + ",", t, count=1) if nm[0] == "P" else None
                if nm[0] == "Q":
                    qs = t.index("Q_REPR = (")
                    t2 = t[:qs] + re.sub(r"(?m)^    " + re.escape(repr(repr(v))) + ",$", "    " + repr(repr(nv)) + ",", t[qs:], count=1)
        else:
            p = os.path.join(lib, "rtanh.json"); JJ = json.load(open(p))
            if nm == "C":
                JJ["c"], JJ["c_repr"], JJ["c_hex"], JJ["c_hexfloat"] = nv, repr(nv), bits(nv), nv.hex()
            else:
                k, j = nm[0].lower(), int(nm[1:])
                JJ[k][j], JJ[k + "_repr"][j], JJ[k + "_hex"][j], JJ[k + "_hexfloat"][j] = nv, repr(nv), bits(nv), nv.hex()
            t, t2 = None, json.dumps(JJ, indent=1, ensure_ascii=False) + "\n"
        if t is not None and t2 == t:
            raise SystemExit(f"mutation {nm} {where}: substitution did not apply")
        open(p, "w").write(t2)
        _, bad = literal_problems(lib, run_compiler=(where == "c"))
        lit_caught = any(not b.startswith("make_rtanh --check") for b in bad)
        gen_caught = bool(make_rtanh.check(lib))
        nl += lit_caught; nm_ += gen_caught
        out["cases"][f"{nm} {'+' if to > 0 else '-'}1ulp in {where}"] = {"literal_check": lit_caught, "make_rtanh_check": gen_caught}
    out["caught_by_literal_check"] = nl
    out["caught_by_make_rtanh_check"] = nm_
    out["all_caught"] = nl == len(cases) and nm_ == len(cases)
    return out


if __name__ == "__main__":
    main()
