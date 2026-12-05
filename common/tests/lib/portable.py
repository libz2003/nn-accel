"""Shared test helpers: the repository root, the Wizard switch (WIZARD_ROOT), skip records and scrub() for result files.
Stdlib only. The JS twin is portable.js: same rules, same reason strings, same scrub() output.

The Wizard switch: only the environment variable WIZARD_ROOT decides (set and not empty = on); never nnx_tfm.wizard's
WIZARD_ROOT attribute. On: the root must hold src/ai.js and every Wizard input a test names is required (missing = an
error, so the test fails). Off: the test or the part is skipped and says so (skip_test / part_skipped).

scrub(): result files hold no path of the machine that ran the tests. Every string (dict keys too) is rewritten:
  repository root -> a relative path ("." for the root itself)   Wizard root -> "$WIZARD_ROOT"
  temp folders (TMPDIR, TMP and TEMP seen at import, else /tmp; the macOS per-user folders) -> "<system-temp>"
  home folder -> "~"   torchinductor_<login> -> "torchinductor_<user>"
The roots are taken when this module is imported (import it before anything changes TMPDIR), in every spelling (as given,
realpath, with and without /private, /System/Volumes/Data). The longest root wins, and a root matches only at a path
boundary: a sibling folder whose name merely starts with the same text is left alone. scrub(scrub(x)) == scrub(x).

Import (the folder of this file on sys.path):  import portable as PT"""
import datetime
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # common/tests/lib -> repo
OUT = os.path.join(REPO, "common", "tests", "out")
SKIP_EXIT = 77                                    # run_all.sh: 77 = skipped (neither passed nor failed)
REASONS = {
    "wizard": "WIZARD_ROOT not set",
    "skipMps": "SKIP_MPS",
    "noMps": "no MPS device",
    "skipBench": "SKIP_BENCH",
    "skipCompile": "SKIP_COMPILE",
    "noRuntime": "not supported by this runtime",
}
T4_NETS = "common/tmp/t4/nets"                    # the nets T4 (t4_wizard.js) converts; Wizard data too


class WizardError(Exception):
    """WIZARD_ROOT is set but wrong, or a Wizard input it must hold is missing (a failure, never a skip)."""


# ------------------------------------------------------------------------------------------------ Wizard switch
def wizard_root():
    """The absolute Wizard root, or None when WIZARD_ROOT is unset or empty. Set without src/ai.js = WizardError naming the path."""
    v = os.environ.get("WIZARD_ROOT")
    if not v:
        return None
    if not os.path.isabs(v):
        raise WizardError(f"WIZARD_ROOT={v} must be an absolute path")
    r = os.path.abspath(v)
    f = os.path.join(r, "src", "ai.js")
    if not os.path.isfile(f):
        raise WizardError(f"WIZARD_ROOT={v} is not the Wizard project: {f} is missing")
    return r


def need(rel):
    """The absolute path of a required Wizard input (a file or a folder, relative to the Wizard root)."""
    if not isinstance(rel, str) or not rel or os.path.isabs(rel):
        raise WizardError(f"need({json.dumps(rel)}): give a path relative to WIZARD_ROOT")
    r = wizard_root()
    if r is None:
        raise WizardError(f"need({rel}) without WIZARD_ROOT: skip the test or the part first")
    a = os.path.normpath(os.path.join(r, rel))
    if os.path.relpath(a, r).split(os.sep)[0] == "..":
        raise WizardError(f"need({rel}): the path leaves WIZARD_ROOT")
    if not os.path.exists(a):
        raise WizardError(f"WIZARD_ROOT is set but the Wizard input $WIZARD_ROOT/{rel} is missing ({a})")
    return a


def t4_nets():
    """The folder of T4's converted nets, or None when the switch is off. On and missing = WizardError (run T4 first)."""
    if wizard_root() is None:
        return None
    a = os.path.join(REPO, T4_NETS)
    if not os.path.isdir(a):
        raise WizardError(f"WIZARD_ROOT is set but {T4_NETS} (made by T4, t4_wizard.js) is missing ({a}): run T4 first")
    return a


# ------------------------------------------------------------------------------------------------ skip records
def _check_skip(reason, needs):
    if reason not in REASONS.values():
        raise ValueError(f"unknown skip reason {json.dumps(reason)}: use one of portable.REASONS")
    if isinstance(needs, str) or not all(isinstance(s, str) for s in needs):
        raise ValueError("needs must be a list of strings")


def _stamp():
    """2026-12-03T20:09:34.123Z, the form of JS toISOString() (portable.js writes the same)."""
    t = datetime.datetime.now(datetime.timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def skip_record(name, reason, needs):
    """The record of a whole test that did not run."""
    _check_skip(reason, needs)
    return {"test": name, "skipped": True, "pass": None, "reason": reason, "needs": list(needs), "made": _stamp()}


def skip_test(name, reason, needs, out_file=None):
    """Whole test skipped: overwrite its result file (default common/tests/out/<name>.json) with the record, print one line,
    exit 77. Call it outside any bare `except:` (it raises SystemExit)."""
    rec = skip_record(name, reason, needs)
    write_json(out_file or os.path.join(OUT, name + ".json"), rec)
    print(f"SKIP {name}: {reason}", flush=True)
    sys.exit(SKIP_EXIT)


def part_skipped(reason, needs):
    """One part of a test skipped: put this record where the part's result would be; pass None = neither passed nor failed."""
    _check_skip(reason, needs)
    return {"skipped": reason, "needs": list(needs), "pass": None}


def is_part_skipped(x):
    return isinstance(x, dict) and isinstance(x.get("skipped"), str) and "pass" in x and x["pass"] is None


def skipped_parts(obj):
    """The keys of obj whose values are part-skip records, in key order (the test stores this list as "skippedParts")."""
    return [k for k, v in obj.items() if is_part_skipped(v)]


# ------------------------------------------------------------------------------------------------ scrub
# The regex parts below are written the same way in portable.js. A "name character" is an ASCII letter, digit, "_", "-"
# or any non-ASCII character; a "." counts when another name character or "." follows it.
_END = r"(?![A-Za-z0-9_\-]|[^\x00-\x7f]|\.(?:[A-Za-z0-9_.\-]|[^\x00-\x7f]))"   # the root's last name ends here
_LEFT = r"(?<![A-Za-z0-9_.~>\-]|[^\x00-\x7f])"        # nothing name-like (nor a token's "~" or ">") before it
_NEXT = r"(?=[A-Za-z0-9_.~@#%=,+\-]|[^\x00-\x7f])"    # a relative path starts here (after "<repo>/")
_SEG = r"[A-Za-z0-9_+\-]+"
_DARWIN = r"(?:\/private)?\/var\/folders\/" + _SEG + r"\/" + _SEG   # the macOS per-user folder (any user)


def _realpath_or_none(p):
    try:
        return os.path.realpath(p, strict=True)
    except (OSError, ValueError):
        return None


def _spellings(lst, realpath):
    """Every spelling of a list of absolute roots: as given, realpath, /private on or off, /System/Volumes/Data in front."""
    out = []

    def add(p):
        if p and p != "/" and p.startswith("/") and p not in out:
            out.append(p)
    for p0 in lst or []:
        if not p0:
            continue
        p = p0.rstrip("/")
        if not p:
            continue
        base = [p]
        r = realpath(p)
        if r:
            base.append(r.rstrip("/"))
        for b in base:
            forms = [b]
            for top in ("/var", "/tmp"):
                if b == top or b.startswith(top + "/"):
                    forms.append("/private" + b)
                if b == "/private" + top or b.startswith("/private" + top + "/"):
                    forms.append(b[8:])
            for f in forms:
                add(f)
                add("/System/Volumes/Data" + f)
    return out


def roots_at_start():
    """The roots of this process: {repo, wizard, temp, home, login}, each a list as given (spellings are added later)."""
    env = os.environ
    pw_dir = pw_name = ""
    try:
        import pwd
        e = pwd.getpwuid(os.getuid())
        pw_dir, pw_name = e.pw_dir, e.pw_name
    except Exception:
        pass

    def keep(a):
        return [x for x in a if isinstance(x, str) and x != ""]
    # tempfile.gettempdir() picks one of these; it is not called here, as it writes a probe file and fixes tempfile.tempdir
    temp = keep([env.get(k, "") for k in ("TMPDIR", "TMP", "TEMP")])
    return {
        "repo": [REPO],
        "wizard": [os.path.abspath(env["WIZARD_ROOT"])] if env.get("WIZARD_ROOT") else [],
        "temp": [os.path.abspath(x) for x in (temp or ["/tmp"])],
        "home": keep([os.path.expanduser("~"), pw_dir, env.get("HOME", "")]),
        "login": keep([pw_name, env.get("USER", ""), env.get("LOGNAME", "")]),
    }


def _sort_key(s):
    return (-len(s), s)


def make_scrubber(roots, realpath=_realpath_or_none):
    """A scrub function for the given roots; realpath(p) gives the real path or None (the self-test passes its own)."""
    sp = {k: _spellings(roots.get(k), realpath) for k in ("repo", "wizard", "temp", "home")}
    big = sp["repo"] + sp["wizard"] + sp["home"]
    sp["temp"] = [t for t in sp["temp"] if not any(x == t or x.startswith(t + "/") for x in big)]  # may not swallow them
    lit, seen = [], set()
    for k in ("repo", "wizard", "temp", "home"):
        for p in sp[k]:
            if p not in seen:
                seen.add(p)
                lit.append((p, k))
    lit.sort(key=lambda a: _sort_key(a[0]))
    token = {"wizard": "$WIZARD_ROOT", "temp": "<system-temp>", "home": "~"}
    alts = []                                     # (regex source, replacement), tried in this order
    for p, k in lit:
        if k == "repo":
            alts.append((re.escape(p) + r"\/" + _NEXT, ""))
            alts.append((re.escape(p) + _END, "."))
        else:
            alts.append((re.escape(p) + _END, token[k]))
    alts.append((_DARWIN + r"\/T" + _END, "<system-temp>"))
    alts.append((_DARWIN + _END, "<system-temp>/.."))
    for u in sorted({x for x in (roots.get("login") or []) if x}, key=_sort_key):
        alts.append(("torchinductor_" + re.escape(u) + _END, "torchinductor_<user>"))
    rx = re.compile(_LEFT + "(?:" + "|".join("(" + a[0] + ")" for a in alts) + ")")
    rep = [a[1] for a in alts]

    def s(x):
        return rx.sub(lambda m: rep[m.lastindex - 1], x)

    def walk(x):
        if isinstance(x, str):
            return s(x)
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, dict):
            o = {}
            for k, v in x.items():
                k2 = s(k)
                if k2 in o:
                    raise ValueError(f"scrub: two keys of one object become {json.dumps(k2)}")
                o[k2] = walk(v)
            return o
        return x

    def scrub_value(value, default=None):
        """The JSON form of value (what json.dumps writes, default as json.dumps takes it) with every string rewritten."""
        return walk(json.loads(json.dumps(value, default=default)))
    return scrub_value


ROOTS = roots_at_start()
scrub = make_scrubber(ROOTS)


def write_json(file, value, indent=1, newline=False, ensure_ascii=True, default=None):
    """Scrub value and write it as JSON with json.dumps's indent / ensure_ascii / default; newline = add a final "\\n"."""
    text = json.dumps(scrub(value, default=default), indent=indent, ensure_ascii=ensure_ascii) + ("\n" if newline else "")
    os.makedirs(os.path.dirname(os.path.abspath(file)), exist_ok=True)
    with open(file, "w", encoding="utf-8") as f:
        f.write(text)
    return text
