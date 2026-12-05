"""Reference files of older nnx-tfm versions: byte copies in common/tests/ref/<label>/<path in that version's tree>, each listed
with its sha256 in common/tests/ref/MANIFEST.tsv. Tests read them here instead of the git history. JS twin: ref-files.js
(same checks, same error texts). A missing file, a file not in the manifest or a changed byte raises RefError naming the file.

Import (the folder of this file on sys.path):  import ref_files as RF"""
import hashlib
import json
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # common/tests/lib -> repo
REF_REL = "common/tests/ref"
REF_DIR = os.path.join(REPO, "common", "tests", "ref")
_rows_cache = []


class RefError(Exception):
    pass


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def manifest(test="the reference files"):
    """The rows of MANIFEST.tsv as dicts by column name ("#" lines are comments; the first other line is the header)."""
    if _rows_cache:
        return _rows_cache[0]
    try:
        with open(os.path.join(REF_DIR, "MANIFEST.tsv"), encoding="utf-8", newline="") as f:
            text = f.read()
    except OSError:
        raise RefError(f"{test} needs {REF_REL}/MANIFEST.tsv: missing") from None
    lines = [ln[:-1] if ln.endswith("\r") else ln for ln in text.split("\n")]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    head = (lines[0] if lines else "").split("\t")
    for c in ("label", "path", "sha256"):
        if c not in head:
            raise RefError(f"{REF_REL}/MANIFEST.tsv: no column {c} in its header")
    rows, seen = [], set()
    for i, ln in enumerate(lines[1:]):
        v = ln.split("\t")
        if len(v) != len(head):
            raise RefError(f"{REF_REL}/MANIFEST.tsv: row {i + 1} has {len(v)} columns, the header {len(head)}")
        r = dict(zip(head, v))
        if (r["label"], r["path"]) in seen:
            raise RefError(f"{REF_REL}/MANIFEST.tsv: {r['label']}/{r['path']} is listed twice")
        seen.add((r["label"], r["path"]))
        rows.append(r)
    _rows_cache.append(rows)
    return rows


def _check_name(test, label, rel_path):
    def bad(s):
        return not isinstance(s, str) or not s or s.startswith("/") or "\\" in s or any(p in ("", ".", "..") for p in s.split("/"))
    if bad(label) or "/" in label or bad(rel_path):
        raise RefError(f"{test}: bad reference name {json.dumps(label)} / {json.dumps(rel_path)}")


def ref_bytes(test, label, rel_path, pinned_sha256=None):
    """The bytes of one reference file, checked against the manifest's sha256 (and the test's own pin, when given)."""
    _check_name(test, label, rel_path)
    name = f"{REF_REL}/{label}/{rel_path}"
    row = next((r for r in manifest(test) if r["label"] == label and r["path"] == rel_path), None)
    if row is None:
        raise RefError(f"{test} needs {name}: not listed in {REF_REL}/MANIFEST.tsv")
    if pinned_sha256 and pinned_sha256 != row["sha256"]:
        raise RefError(f"{test}: {REF_REL}/MANIFEST.tsv lists sha256 {row['sha256']} for {label}/{rel_path}, the test pins {pinned_sha256}")
    try:
        with open(os.path.join(REF_DIR, label, *rel_path.split("/")), "rb") as f:
            b = f.read()
    except (FileNotFoundError, NotADirectoryError):
        raise RefError(f"{test} needs {name} (sha256 {row['sha256']}): missing") from None
    h = sha256(b)
    if h != row["sha256"]:
        raise RefError(f"{test}: {name} has sha256 {h}, expected {row['sha256']}: the file was changed")
    if row.get("bytes") not in (None, "") and row["bytes"] != str(len(b)):
        raise RefError(f"{REF_REL}/MANIFEST.tsv: {label}/{rel_path} has {len(b)} bytes, the manifest says {row['bytes']}")
    return b


def ref_tree(test, label, target_dir):
    """Copy every file of one label into target_dir (emptied first, so no file of an earlier run can stand in for a missing one),
    each checked as ref_bytes does. target_dir must lie below a tmp folder of the repository (never the tmp folder itself) and
    must not be a symbolic link or a file. Returns {label, files, sha256}."""
    _check_name(test, label, "x")
    d = os.path.abspath(target_dir)
    rel = os.path.relpath(d, REPO)
    parts = rel.split(os.sep)
    if rel == "." or parts[0] == ".." or "tmp" not in parts[:-1] or not os.path.relpath(d, REF_DIR).startswith(".."):
        raise RefError(f"{test}: reference tree target {d} must lie below a tmp folder of the repository")
    if os.path.lexists(d) and (os.path.islink(d) or not os.path.isdir(d)):
        raise RefError(f"{test}: reference tree target {d} is a symbolic link or a file, not a folder")
    rows = [r for r in manifest(test) if r["label"] == label]
    if not rows:
        raise RefError(f"{test} needs {REF_REL}/{label}: no file of {label} is listed in {REF_REL}/MANIFEST.tsv")
    every = [(r, ref_bytes(test, label, r["path"])) for r in rows]   # every file checked before anything is written
    if os.path.lexists(d):
        shutil.rmtree(d)
    sums = {}
    for r, b in every:
        f = os.path.join(d, *r["path"].split("/"))
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "wb") as fh:
            fh.write(b)
        sums[r["path"]] = r["sha256"]
    return {"label": label, "files": len(rows), "sha256": sums}
