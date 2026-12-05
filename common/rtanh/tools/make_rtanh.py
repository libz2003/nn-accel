"""Write ../rtanh.json (the RTanh constants and their record) from the Remez record ../provenance/remez_9_10_19.0625.json, then the
literal blocks of the constants in c/rtanh.h, js/rtanh.js and python/rtanh.py (the text between the "BEGIN GENERATED constants" and
"END GENERATED constants" lines), then js/rtanh.mjs (node tools/make_mjs.js).

  python3 -I -B tools/make_rtanh.py              write all of them
  python3 -I -B tools/make_rtanh.py --check      write nothing; exit 1 unless rtanh.json, every literal block and rtanh.mjs are
                                                 exactly what this script writes (a 1-ulp change of any constant in any copy
                                                 changes its text, so it fails; tests/check_literals.py shows that it does)
  python3 -I -B tools/make_rtanh.py --check --root DIR    the same for a copy of the library at DIR (tests use it)

The rounding: each coefficient of the record is a 40-digit decimal string (mpmath.nstr of the Remez solution); its double is
Python's float(string), the correctly rounded nearest double (the same as gmpy2.mpfr(string, 53), which the designer's gen.py
used). p0 = q0 = 1 and c = 19.0625 are exact. No other input: the definition is frozen (the user's choice "B1", 2026-11-26).
Needs only the Python standard library (and node for the .mjs)."""
import json, os, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join("provenance", "remez_9_10_19.0625.json")
BEGIN, END = "BEGIN GENERATED constants", "END GENERATED constants"


def bits(v):
    return struct.pack(">d", v).hex()


def make_json(root):
    rec_bytes = open(os.path.join(root, RECORD), "rb").read()
    import hashlib
    rec = json.loads(rec_bytes.decode("utf-8"))
    # (the record predates the script's "pin" key: no pin, as the fit command 9 10 19.0625 60 says)
    assert rec["n"] == 9 and rec["m"] == 10 and rec["c"] == "19.0625" and not rec.get("pin", False), \
        "Remez record: not the unpinned (9,10) fit on [0, 19.0625]"
    assert len(rec["p"]) == 9 and len(rec["q"]) == 10, "Remez record: needs p1..p9 and q1..q10"
    p = [1.0] + [float(v) for v in rec["p"]]
    q = [1.0] + [float(v) for v in rec["q"]]
    c = float(rec["c"])
    out = {
        "name": "RTanh",
        "act": "tanh (the MLP hidden-layer activation \"tanh\" of the nnx-tfm format is this function, not libm's tanh)",
        "definition": "RTanh(x) = x * P(x^2) / Q(x^2) for |x| <= c, +-1 (the sign of x) for |x| > c, clamped to [-1, 1]; "
                      "P(s) = p0 + p1 s + ... + p9 s^9, Q(s) = q0 + q1 s + ... + q10 s^10, p0 = q0 = 1; every operation one IEEE double "
                      "operation in the canonical order below (the double function is the definition, not the exact rational)",
        "c": c,
        "c_repr": repr(c),
        "c_hex": bits(c),
        "c_hexfloat": c.hex(),
        "p": p,
        "p_repr": [repr(v) for v in p],
        "p_hex": [bits(v) for v in p],
        "p_hexfloat": [v.hex() for v in p],
        "q": q,
        "q_repr": [repr(v) for v in q],
        "q_hex": [bits(v) for v in q],
        "q_hexfloat": [v.hex() for v in q],
        "canonical_op_order_double": [
            "a = |x|; if (a > c) return x < 0 ? -1 : 1        (NaN > c is false: NaN goes on and stays NaN; +-inf -> +-1)",
            "s = x*x",
            "P = p9*s; P = P + p8; P = P*s; P = P + p7; ...; P = P*s; P = P + p0      (Horner in s: every product rounded, then the add; never fma)",
            "Q = q10*s; Q = Q + q9; Q = Q*s; Q = Q + q8; ...; Q = Q*s; Q = Q + q0     (the same)",
            "y = x*P                                           (rounded before the divide)",
            "y = y / Q                                         (one IEEE division, not a multiply by 1/Q)",
            "y = y > 1 ? 1 : y; y = y < -1 ? -1 : y            (compare and select; NaN stays NaN)",
        ],
        "special_values": "RTanh(+-0) = +-0; NaN -> NaN; +-inf -> +-1; |x| > c -> +-1; |x| <= 2^-30 (subnormal x included) gives x "
                          "exactly (the computed P and Q are exactly 1: proof/ item 2); no flush to zero (needs FPCR.FZ = 0 / no DAZ)",
        "properties": "odd bit for bit (s = x*x and round-to-nearest are sign-symmetric); |RTanh(x)| <= 1 (the clamp); monotone for "
                      "|x| <= 2^-30, where RTanh(x) = x exactly (proof/ item 2); above that NOT monotone in double: a drop between "
                      "neighbouring doubles can occur only where the computed Q steps up (the argument: proof/README.md, item 6), the first "
                      "one at |x| = 2.6178217030016602e-08 (every step of the computed Q in [2^-30, 2^-14] enumerated, proof/ item 6), "
                      "measured up to 13 ulp along consecutive doubles (x = 17.0000000140) and up to 12 ulp on float32 inputs, proven "
                      "< 52.55 ulp (proof/ item 6); the float32 store z = (float)t is monotone on float32 inputs (proof/ item 5); the "
                      "numbers and their records: README.md (next to this file), tests/out/, proof/",
        "error_bounds": {
            "proven": {
                "E_approx": "8.369e-17: sup over 0 < |x| <= c of |x P(x^2)/Q(x^2) / tanh x - 1| for the exact rational with the double "
                            "coefficients (proof/p1_approx.py, item 1)",
                "E_round": "2.833e-15 = 25.512 u (u = 2^-53): |t^/t - 1| of the canonical double evaluation t^ against the exact rational t "
                           "for 2^-30 <= |x| <= c (proof/p2_round.py, item 2)",
                "tiny": "|x| <= 2^-30: t^ = x exactly, |x / tanh x - 1| <= 2.9e-19 (proof/p2_round.py, item 2)",
                "E_sat": "5.541e-17: |x| > c (+-inf included), the result +-1; the clamp never increases the error (proof/p3_sat.py, item 3)",
                "B_total": "2.917e-15 = 26.27 u (< 26.27 ulp of the exact value): |RTanh(x) - tanh x| <= B |tanh x| for every non-NaN "
                           "double x (proof/p4_total.py, item 4)",
                "B_total_hexfloat": "0x1.a4624e0fa1ba3p-49",
                "float32": "for all 2^32 float32 patterns x, (float)RTanh((double)x) is the correctly rounded float32 tanh(x) "
                           "(proof/p5_f32.py, item 5)",
                "max_drop_ulp": "52.55 (proof/p6_mono.py, item 6)",
                "model": "IEEE binary64, round to nearest even, no fused operations, no flush to zero, the canonical order",
            },
            "measured": {
                "max_rel_err": "9.813e-16 = 8.839 ulp at x = 15.686770439147949, mean 0.588 ulp: every float32 in [2^-29, 32) as a "
                               "double input (285,212,672), against MPFR (tests/out/accuracy_f32.json)",
                "max_drop_ulp_doubles": "13 at x = 17.000000014032818 (65 windows of 2^24 consecutive doubles, proof/ item 6)",
                "max_drop_ulp_float32_inputs": "12 at x = 15.68677 (proof/ item 6)",
            },
            "note": "remez_E_rel (3.44e-18, under fit) is the error of the fit before the coefficients were rounded to doubles, not an "
                    "error of this function",
        },
        "fit": {
            "form": "tanh(x) ~ x P(s) / Q(s), s = x^2, degrees (9, 10) in s, P(0) = Q(0) = 1, odd",
            "objective": "minimax RELATIVE error max |x P/Q - tanh x| / tanh x on x in [0, c], c = 19.0625, no pin at c",
            "method": "rational Remez in mpmath at 60 digits: Newton on the 20-point reference system, exchange with the alternating "
                      "extrema of a 2000/4000-point Chebyshev-like grid plus golden-section refinement, stop when max |e| <= |E| (1 + 1e-6)",
            "remez_E_rel": rec["E"],
            "remez_emax_on_grid": rec["emax"],
            "qmin_on_grid": rec["qmin_on_grid"],
            "note": "E is the levelled relative error of the exact rational with the 40-digit coefficients, i.e. the error of the fit "
                    "before the coefficients were rounded to doubles; it is not an error or a bound of this function. With the double "
                    "coefficients the approximation error is 8.369e-17 (proven, error_bounds above).",
        },
        "provenance": {
            "source": RECORD.replace(os.sep, "/"),
            "source_sha256": hashlib.sha256(rec_bytes).hexdigest(),
            "source_origin": "byte-for-byte copy of the designer's record (stage D2 of the tanh design, Wizard tmp/tanh/d2/out/scan/"
                             "f_9_10_19.0625.json, 2026-11-26)",
            "fit_command": "python3 -I -B tools/remez.py 9 10 19.0625 60",
            "rounding": "each 40-digit decimal coefficient of the record rounded once to the nearest double (Python float(), correctly "
                        "rounded); p0 = q0 = 1 and c exact",
            "prototype": "the same doubles as the prototype the design stage verified (variant b1 of tanhx.json, sha256 4eec94a2...; "
                         "tanhx.h b85e7f3f..., tanhx.js fa168248...); tests/run_proto_identity.sh compares the outputs bit for bit (C, JS, numpy, torch)",
            "date": "2026-11-26",
            "decision": "the user's choice 2026-11-26: \"B1 有理式 (Recommended)\"; the definition is frozen",
        },
        "sha256_convention": "the format (DESIGN.md §2.7) is to cite the sha256 of this file's bytes, as it cites rsilu's coeffs.json "
                             "(the integration stage adds it); so this file does not hold its own hash. source_sha256 above is the sha256 "
                             "of the record it was made from.",
    }
    return out, json.dumps(out, indent=1, ensure_ascii=False) + "\n"


def _pad(s, w):
    return s + " " * max(1, w - len(s))


def block_c(J):
    rows = [("RTANH_C", J["c"])] + [(f"RTANH_P{k}", v) for k, v in enumerate(J["p"])] + [(f"RTANH_Q{k}", v) for k, v in enumerate(J["q"])]
    L = [f"/* {BEGIN}: tools/make_rtanh.py from ../rtanh.json (do not edit; make_rtanh.py --check verifies) */"]
    for name, v in rows:
        L.append(_pad(f"#define {name} {v!r}", 46) + f"/* {v.hex()} = bits {bits(v)} */")
    L.append(f"/* {END} */")
    return "\n".join(L)


def block_js(J):
    rows = [("C", J["c"])] + [(f"P{k}", v) for k, v in enumerate(J["p"])] + [(f"Q{k}", v) for k, v in enumerate(J["q"])]
    L = [f"  // {BEGIN}: tools/make_rtanh.py from ../rtanh.json (do not edit; make_rtanh.py --check verifies)"]
    for name, v in rows:
        L.append(_pad(f"  const {name} = {v!r};", 38) + f"// {v.hex()} = bits {bits(v)}")
    L.append(f"  // {END}")
    return "\n".join(L)


def block_py(J):
    def tup(xs):
        return "(\n" + "".join(f"    {x!r},\n" for x in xs) + ")"
    L = [f"# {BEGIN}: tools/make_rtanh.py from ../rtanh.json (do not edit; make_rtanh.py --check verifies)",
         f"C_REPR = {J['c_repr']!r}",
         f"C_HEX = {J['c_hexfloat']!r}",
         f"P_REPR = {tup(J['p_repr'])}",
         f"P_HEX = {tup(J['p_hexfloat'])}",
         f"Q_REPR = {tup(J['q_repr'])}",
         f"Q_HEX = {tup(J['q_hexfloat'])}",
         f"# {END}"]
    return "\n".join(L)


COPIES = [(os.path.join("c", "rtanh.h"), block_c), (os.path.join("js", "rtanh.js"), block_js), (os.path.join("python", "rtanh.py"), block_py)]


def splice(text, block, where):
    """text with the lines from the BEGIN marker line to the END marker line replaced by block"""
    lines = text.split("\n")
    b = [i for i, l in enumerate(lines) if BEGIN in l]
    e = [i for i, l in enumerate(lines) if END in l]
    if len(b) != 1 or len(e) != 1 or e[0] < b[0]:
        raise SystemExit(f"{where}: needs exactly one '{BEGIN}' line and one '{END}' line after it")
    return "\n".join(lines[:b[0]] + block.split("\n") + lines[e[0] + 1:])


def check(root):
    """list of problems ([] = up to date); does not write"""
    bad = []
    J, jtext = make_json(root)
    jp = os.path.join(root, "rtanh.json")
    if not os.path.exists(jp) or open(jp, encoding="utf-8").read() != jtext:
        bad.append("rtanh.json differs from what make_rtanh.py writes from the Remez record")
    for rel, fn in COPIES:
        p = os.path.join(root, rel)
        t = open(p, encoding="utf-8").read()
        if splice(t, fn(J), rel) != t:
            bad.append(f"{rel}: the literal block differs from rtanh.json")
    r = subprocess.run(["node", os.path.join(root, "tools", "make_mjs.js"), "--check"], capture_output=True, text=True)
    if r.returncode != 0:
        bad.append("js/rtanh.mjs: " + (r.stdout + r.stderr).strip())
    return bad


def main():
    a = sys.argv[1:]
    root = os.path.dirname(HERE)
    if "--root" in a:
        i = a.index("--root"); root = os.path.abspath(a[i + 1]); del a[i:i + 2]
    if "--check" in a:
        bad = check(root)
        print("make_rtanh --check:", "up to date" if not bad else bad)
        sys.exit(1 if bad else 0)
    J, jtext = make_json(root)
    open(os.path.join(root, "rtanh.json"), "w", encoding="utf-8").write(jtext)
    for rel, fn in COPIES:
        p = os.path.join(root, rel)
        t = open(p, encoding="utf-8").read()
        open(p, "w", encoding="utf-8").write(splice(t, fn(J), rel))
        print("wrote the literal block of", rel)
    subprocess.run(["node", os.path.join(root, "tools", "make_mjs.js")], check=True)
    print(json.dumps({"c": J["c_hexfloat"], "p_hexfloat": J["p_hexfloat"], "q_hexfloat": J["q_hexfloat"]}, indent=1))


if __name__ == "__main__":
    main()
