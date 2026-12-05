'use strict';
// Reference files of older nnx-tfm versions: byte copies in common/tests/ref/<label>/<path in that version's tree>, each listed
// with its sha256 in common/tests/ref/MANIFEST.tsv. Tests read them here instead of the git history. Python twin: ref_files.py.
// A missing file, a file not in the manifest or a changed byte is an error that names the file (the test fails).
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { REPO } = require('./portable.js');

const REF_REL = 'common/tests/ref';
const REF_DIR = path.join(REPO, 'common', 'tests', 'ref');
const sha256 = (b) => crypto.createHash('sha256').update(b).digest('hex');
let rowsCache = null;

// The rows of MANIFEST.tsv as objects by column name ("#" lines are comments; the first other line is the header).
function manifest(test = 'the reference files') {
  if (rowsCache) return rowsCache;
  let text;
  try { text = fs.readFileSync(path.join(REF_DIR, 'MANIFEST.tsv'), 'utf8'); } catch (e) { throw new Error(`${test} needs ${REF_REL}/MANIFEST.tsv: missing`); }
  const lines = text.split('\n').map((l) => l.replace(/\r$/, '')).filter((l) => l && !l.startsWith('#'));
  const head = (lines[0] || '').split('\t');
  for (const c of ['label', 'path', 'sha256']) if (!head.includes(c)) throw new Error(`${REF_REL}/MANIFEST.tsv: no column ${c} in its header`);
  const seen = new Set();
  const rows = lines.slice(1).map((l, i) => {
    const v = l.split('\t');
    if (v.length !== head.length) throw new Error(`${REF_REL}/MANIFEST.tsv: row ${i + 1} has ${v.length} columns, the header ${head.length}`);
    const r = Object.fromEntries(head.map((h, j) => [h, v[j]]));
    if (seen.has(r.label + '\t' + r.path)) throw new Error(`${REF_REL}/MANIFEST.tsv: ${r.label}/${r.path} is listed twice`);
    seen.add(r.label + '\t' + r.path);
    return r;
  });
  rowsCache = rows;
  return rows;
}

function checkName(test, label, relPath) {
  const bad = (s) => typeof s !== 'string' || !s || s.startsWith('/') || s.includes('\\') || s.split('/').some((p) => p === '' || p === '.' || p === '..');
  if (bad(label) || label.includes('/') || bad(relPath)) throw new Error(`${test}: bad reference name ${JSON.stringify(label)} / ${JSON.stringify(relPath)}`);
}

// The bytes of one reference file, checked against the manifest's sha256 (and the test's own pin, when given).
function refBytes(test, label, relPath, pinnedSha256) {
  checkName(test, label, relPath);
  const name = `${REF_REL}/${label}/${relPath}`;
  const row = manifest(test).find((r) => r.label === label && r.path === relPath);
  if (!row) throw new Error(`${test} needs ${name}: not listed in ${REF_REL}/MANIFEST.tsv`);
  if (pinnedSha256 && pinnedSha256 !== row.sha256) throw new Error(`${test}: ${REF_REL}/MANIFEST.tsv lists sha256 ${row.sha256} for ${label}/${relPath}, the test pins ${pinnedSha256}`);
  let b;
  try { b = fs.readFileSync(path.join(REF_DIR, label, relPath)); } catch (e) {
    if (e.code === 'ENOENT' || e.code === 'ENOTDIR') throw new Error(`${test} needs ${name} (sha256 ${row.sha256}): missing`);
    throw e;
  }
  const h = sha256(b);
  if (h !== row.sha256) throw new Error(`${test}: ${name} has sha256 ${h}, expected ${row.sha256}: the file was changed`);
  if (row.bytes !== undefined && row.bytes !== '' && row.bytes !== String(b.length)) throw new Error(`${REF_REL}/MANIFEST.tsv: ${label}/${relPath} has ${b.length} bytes, the manifest says ${row.bytes}`);
  return b;
}

// Copy every file of one label into targetDir (emptied first, so no file of an earlier run can stand in for a missing one),
// each checked as refBytes does. targetDir must lie below a tmp folder of the repository (never the tmp folder itself) and
// must not be a symbolic link or a file. Returns {label, files, sha256: {path: sha}}.
function refTree(test, label, targetDir) {
  checkName(test, label, 'x');
  const dir = path.resolve(targetDir);
  const rel = path.relative(REPO, dir);
  const parts = rel.split(path.sep);
  if (!rel || path.isAbsolute(rel) || parts[0] === '..' || !parts.slice(0, -1).includes('tmp') || !path.relative(REF_DIR, dir).startsWith('..')) {
    throw new Error(`${test}: reference tree target ${dir} must lie below a tmp folder of the repository`);
  }
  const st = fs.lstatSync(dir, { throwIfNoEntry: false });
  if (st && !st.isDirectory()) throw new Error(`${test}: reference tree target ${dir} is a symbolic link or a file, not a folder`);
  const rows = manifest(test).filter((r) => r.label === label);
  if (!rows.length) throw new Error(`${test} needs ${REF_REL}/${label}: no file of ${label} is listed in ${REF_REL}/MANIFEST.tsv`);
  const all = rows.map((r) => [r, refBytes(test, label, r.path)]);   // every file checked before anything is written
  fs.rmSync(dir, { recursive: true, force: true });
  const sums = {};
  for (const [r, b] of all) {
    const f = path.join(dir, r.path);
    fs.mkdirSync(path.dirname(f), { recursive: true });
    fs.writeFileSync(f, b);
    sums[r.path] = r.sha256;
  }
  return { label, files: rows.length, sha256: sums };
}

module.exports = { REF_DIR, REF_REL, manifest, refBytes, refTree, sha256 };
