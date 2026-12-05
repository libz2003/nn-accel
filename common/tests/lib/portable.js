'use strict';
// Shared test helpers: the repository root, the Wizard switch (WIZARD_ROOT), skip records and scrub() for result files.
// Plain Node, no dependencies. The Python twin is portable.py: same rules, same reason strings, same scrub() output.
//
// The Wizard switch: only the environment variable WIZARD_ROOT decides (set and not empty = on). On: the root must hold
// src/ai.js and every Wizard input a test names is required (missing = an error, so the test fails). Off: the test or the
// part is skipped and says so (skipTest / partSkipped).
//
// scrub(): result files hold no path of the machine that ran the tests. Every string (object keys too) is rewritten:
//   repository root -> a relative path ("." for the root itself)   Wizard root -> "$WIZARD_ROOT"
//   temp folders (TMPDIR, TMP and TEMP seen at start, else /tmp; the macOS per-user folders) -> "<system-temp>"
//   home folder -> "~"   torchinductor_<login> -> "torchinductor_<user>"
// The roots are taken when this file is loaded, in every spelling (as given, realpath, with and without /private,
// /System/Volumes/Data). The longest root wins, and a root matches only at a path boundary: a sibling folder whose name
// merely starts with the same text is left alone. scrub(scrub(x)) equals scrub(x).
const fs = require('fs');
const os = require('os');
const path = require('path');

const REPO = path.resolve(__dirname, '..', '..', '..');          // common/tests/lib -> repository root
const OUT = path.join(REPO, 'common', 'tests', 'out');
const SKIP_EXIT = 77;                                             // run_all.sh: 77 = skipped (neither passed nor failed)
const REASONS = Object.freeze({
  wizard: 'WIZARD_ROOT not set',
  skipMps: 'SKIP_MPS',
  noMps: 'no MPS device',
  skipBench: 'SKIP_BENCH',
  skipCompile: 'SKIP_COMPILE',
  noRuntime: 'not supported by this runtime',
});
const T4_NETS = 'common/tmp/t4/nets';                             // the nets T4 (t4_wizard.js) converts; Wizard data too

// ------------------------------------------------------------------------------------------------ Wizard switch
// The absolute Wizard root, or null when WIZARD_ROOT is unset or empty. Set without src/ai.js = an error naming the path.
function wizardRoot() {
  const v = process.env.WIZARD_ROOT;
  if (!v) return null;
  if (!path.isAbsolute(v)) throw new Error(`WIZARD_ROOT=${v} must be an absolute path`);
  const r = path.resolve(v);
  const f = path.join(r, 'src', 'ai.js');
  let ok = false;
  try { ok = fs.statSync(f).isFile(); } catch (e) { /* missing */ }
  if (!ok) throw new Error(`WIZARD_ROOT=${v} is not the Wizard project: ${f} is missing`);
  return r;
}

// The absolute path of a required Wizard input (a file or a folder, relative to the Wizard root).
function need(rel) {
  if (typeof rel !== 'string' || !rel || path.isAbsolute(rel)) throw new Error(`need(${JSON.stringify(rel)}): give a path relative to WIZARD_ROOT`);
  const r = wizardRoot();
  if (!r) throw new Error(`need(${rel}) without WIZARD_ROOT: skip the test or the part first`);
  const a = path.join(r, rel);
  if (path.relative(r, a).split(path.sep)[0] === '..') throw new Error(`need(${rel}): the path leaves WIZARD_ROOT`);
  if (!fs.existsSync(a)) throw new Error(`WIZARD_ROOT is set but the Wizard input $WIZARD_ROOT/${rel} is missing (${a})`);
  return a;
}

// The folder of T4's converted nets, or null when the switch is off. On and missing = an error (run T4 first).
function t4Nets() {
  if (!wizardRoot()) return null;
  const a = path.join(REPO, T4_NETS);
  let ok = false;
  try { ok = fs.statSync(a).isDirectory(); } catch (e) { /* missing */ }
  if (!ok) throw new Error(`WIZARD_ROOT is set but ${T4_NETS} (made by T4, t4_wizard.js) is missing (${a}): run T4 first`);
  return a;
}

// ------------------------------------------------------------------------------------------------ skip records
function checkSkip(reason, needs) {
  if (!Object.values(REASONS).includes(reason)) throw new Error(`unknown skip reason ${JSON.stringify(reason)}: use one of portable.REASONS`);
  if (!Array.isArray(needs) || !needs.every((s) => typeof s === 'string')) throw new Error('needs must be an array of strings');
}

function stamp() { return new Date().toISOString(); }               // 2026-12-03T20:09:34.123Z (portable.py writes the same form)

// The record of a whole test that did not run.
function skipRecord(name, reason, needs) {
  checkSkip(reason, needs);
  return { test: name, skipped: true, pass: null, reason, needs: needs.slice(), made: stamp() };
}

// Whole test skipped: overwrite its result file (default common/tests/out/<name>.json) with the record, print one line, exit 77.
function skipTest(name, reason, needs, outFile) {
  const rec = skipRecord(name, reason, needs);
  writeJson(outFile || path.join(OUT, name + '.json'), rec);
  fs.writeSync(1, `SKIP ${name}: ${reason}\n`);                    // synchronous: process.exit would drop a piped console.log
  process.exit(SKIP_EXIT);
}

// One part of a test skipped: put this record where the part's result would be; pass: null = neither passed nor failed.
function partSkipped(reason, needs) {
  checkSkip(reason, needs);
  return { skipped: reason, needs: needs.slice(), pass: null };
}

function isPartSkipped(x) {
  return !!x && typeof x === 'object' && !Array.isArray(x) && typeof x.skipped === 'string' && x.pass === null;
}

// The keys of obj whose values are part-skip records, in key order (the test stores this list as "skippedParts").
function skippedParts(obj) { return Object.keys(obj).filter((k) => isPartSkipped(obj[k])); }

// ------------------------------------------------------------------------------------------------ scrub
// The regex parts below are written the same way in portable.py. A "name character" is an ASCII letter, digit, "_", "-"
// or any non-ASCII character; a "." counts when another name character or "." follows it.
const END = '(?![A-Za-z0-9_\\-]|[^\\x00-\\x7f]|\\.(?:[A-Za-z0-9_.\\-]|[^\\x00-\\x7f]))';  // the root's last name ends here
const LEFT = '(?<![A-Za-z0-9_.~>\\-]|[^\\x00-\\x7f])';            // nothing name-like (nor a token's "~" or ">") before it
const NEXT = '(?=[A-Za-z0-9_.~@#%=,+\\-]|[^\\x00-\\x7f])';        // a relative path starts here (after "<repo>/")
const SEG = '[A-Za-z0-9_+\\-]+';
const DARWIN = '(?:\\/private)?\\/var\\/folders\\/' + SEG + '\\/' + SEG;   // the macOS per-user folder (any user)
const esc = (s) => s.replace(/[.*+?^${}()|[\]\\/-]/g, '\\$&');

function realpathOrNull(p) {
  try { return fs.realpathSync(p); } catch (e) { return null; }
}

function trimSlash(p) { return p.replace(/\/+$/, ''); }

// Every spelling of a list of absolute roots: as given, realpath, /private on or off, /System/Volumes/Data in front.
function spellings(list, realpath) {
  const out = [];
  const add = (p) => { if (p && p !== '/' && p.startsWith('/') && !out.includes(p)) out.push(p); };
  for (const p0 of list || []) {
    if (!p0) continue;
    const p = trimSlash(p0);
    if (!p) continue;
    const base = [p];
    const r = realpath(p);
    if (r) base.push(trimSlash(r));
    for (const b of base) {
      const forms = [b];
      for (const top of ['/var', '/tmp']) {
        if (b === top || b.startsWith(top + '/')) forms.push('/private' + b);
        if (b === '/private' + top || b.startsWith('/private' + top + '/')) forms.push(b.slice(8));
      }
      for (const f of forms) { add(f); add('/System/Volumes/Data' + f); }
    }
  }
  return out;
}

// The roots of this process: {repo, wizard, temp, home, login}, each a list as given (spellings are added later).
function rootsAtStart() {
  const env = process.env;
  let ui = {};
  try { ui = os.userInfo(); } catch (e) { /* no user entry */ }
  const keep = (a) => a.filter((x) => typeof x === 'string' && x !== '');
  // os.tmpdir() and Python's tempfile.gettempdir() both pick one of these (portable.py lists the same, without a probe write)
  const temp = keep(['TMPDIR', 'TMP', 'TEMP'].map((k) => env[k]));
  return {
    repo: [REPO],
    wizard: env.WIZARD_ROOT ? [path.resolve(env.WIZARD_ROOT)] : [],
    temp: (temp.length ? temp : ['/tmp']).map((x) => path.resolve(x)),
    home: keep([os.homedir(), ui.homedir, env.HOME]),
    login: keep([ui.username, env.USER, env.LOGNAME]),
  };
}

// A scrub function for the given roots; realpath(p) gives the real path or null (the self-test passes its own).
function makeScrubber(roots, realpath = realpathOrNull) {
  const sp = {};
  for (const k of ['repo', 'wizard', 'temp', 'home']) sp[k] = spellings(roots[k], realpath);
  const big = [...sp.repo, ...sp.wizard, ...sp.home];
  sp.temp = sp.temp.filter((t) => !big.some((x) => x === t || x.startsWith(t + '/')));   // a temp root may not swallow them
  const lit = [];
  const seen = new Set();
  for (const k of ['repo', 'wizard', 'temp', 'home']) for (const p of sp[k]) if (!seen.has(p)) { seen.add(p); lit.push([p, k]); }
  lit.sort((a, b) => b[0].length - a[0].length || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  const alts = [];                                                 // [regex source, replacement], tried in this order
  const TOKEN = { wizard: '$WIZARD_ROOT', temp: '<system-temp>', home: '~' };
  for (const [p, k] of lit) {
    if (k === 'repo') { alts.push([esc(p) + '\\/' + NEXT, '']); alts.push([esc(p) + END, '.']); } else alts.push([esc(p) + END, TOKEN[k]]);
  }
  alts.push([DARWIN + '\\/T' + END, '<system-temp>']);
  alts.push([DARWIN + END, '<system-temp>/..']);
  const logins = [...new Set((roots.login || []).filter((x) => x))].sort((a, b) => b.length - a.length || (a < b ? -1 : a > b ? 1 : 0));
  for (const u of logins) alts.push(['torchinductor_' + esc(u) + END, 'torchinductor_<user>']);
  const rx = new RegExp(LEFT + '(?:' + alts.map((a) => '(' + a[0] + ')').join('|') + ')', 'g');
  const rep = alts.map((a) => a[1]);
  const str = (s) => s.replace(rx, (...m) => { for (let i = 0; i < rep.length; i++) if (m[i + 1] !== undefined) return rep[i]; return m[0]; });
  const walk = (x) => {
    if (typeof x === 'string') return str(x);
    if (Array.isArray(x)) return x.map(walk);
    if (x && typeof x === 'object') {
      const o = {};
      for (const [k, v] of Object.entries(x)) {
        const k2 = str(k);
        if (Object.prototype.hasOwnProperty.call(o, k2)) throw new Error(`scrub: two keys of one object become ${JSON.stringify(k2)}`);
        o[k2] = walk(v);
      }
      return o;
    }
    return x;
  };
  // The JSON form of value (what JSON.stringify writes) with every string rewritten; undefined stays undefined.
  return function scrubValue(value) {
    const j = JSON.stringify(value);
    return j === undefined ? undefined : walk(JSON.parse(j));
  };
}

const ROOTS = rootsAtStart();
const scrub = makeScrubber(ROOTS);

// Scrub value and write it as JSON: indent as JSON.stringify takes it (default 1), newline = add a final "\n" (default no).
function writeJson(file, value, opts = {}) {
  const indent = opts.indent === undefined ? 1 : opts.indent;
  const text = JSON.stringify(scrub(value), null, indent) + (opts.newline ? '\n' : '');
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, text);
  return text;
}

module.exports = {
  REPO, OUT, SKIP_EXIT, REASONS, T4_NETS, ROOTS,
  wizardRoot, need, t4Nets,
  skipRecord, skipTest, partSkipped, isPartSkipped, skippedParts,
  scrub, writeJson, makeScrubber, rootsAtStart,
};
