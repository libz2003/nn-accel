'use strict';
// T23 (the guard of the public tree): no file of the repository names the machine or the person that ran the tests.
// Files: in a git work tree whose top is this repository, those of `git ls-files --cached --others --exclude-standard` (tracked, and
// untracked but not ignored; a tracked file that was deleted is counted as gone); otherwise (no git, or the repository lies inside
// another work tree) a walk of the tree that skips .git, every tmp, build and node_modules folder and what the tree's .gitignore files
// ignore (git's pattern rules; global ignore files are not read). Every UTF-8 file is read line by line (a symbolic link is checked
// by its target text). Other files are counted as binary and searched as raw bytes for the path patterns only (users, home,
// var-folders, login, torchinductor), a hit there reported as "file@byte <offset>". A file that
// cannot be read fails the test. A line fails on:
//   users          a folder below /Users (a name character after the slash; a placeholder such as <name> is fine)
//   home           a folder below /home
//   var-folders    the macOS per-user temp folders under /var (also /private/var)
//   login          the login of the user running this test as a whole path part ("/<login>/", "/<login>" at the end of a name);
//                  off when the login is also a file or folder name of the repository (it would flag the repository itself)
//   torchinductor  torchinductor_<login>
//   email          an e-mail address (not git@<host>, the user name of ssh remotes)
//   token          access tokens and keys (GitHub, Slack, AWS, Google, sk- keys, private key blocks, user:password@ in a URL)
//   home-relative  "~/" and a name character: only with REQUIRE_COMPLETE=1 (the release run) and only in UTF-8 result files
//                  (*/tests/out/); the result's "homeRelative" says whether it was checked
// The reference files of old versions (common/tests/ref) name runs/ folders of the author's project; that is allowed and not a
// pattern here. Writes common/tests/out/t23_portable.json: counts and "file:line" (or "file@byte <offset>") places with pattern names,
// never the matched text.
// Exit code 0 when nothing is found, else 1.
const fs = require('fs');
const os = require('os');
const path = require('path');
const cp = require('child_process');
const PT = require('./lib/portable.js');
const REPO = PT.REPO;

const esc = (s) => s.replace(/[.*+?^${}()|[\]\\/-]/g, '\\$&');
const END = '(?![A-Za-z0-9_\\-]|[^\\x00-\\x7f]|\\.(?:[A-Za-z0-9_.\\-]|[^\\x00-\\x7f]))';   // the name ends here (as in portable.js)
let login = '';
try { login = os.userInfo().username || ''; } catch (e) { /* no user entry */ }
if (!login) login = process.env.USER || process.env.LOGNAME || '';
const REQUIRE = !!process.env.REQUIRE_COMPLETE && process.env.REQUIRE_COMPLETE !== '0';
const RESULT_FILE = /(?:^|\/)tests\/out\//;
const HOME_REL = ['home-relative', /~\/[A-Za-z0-9_.-]/];
const RAW = new Set(['users', 'home', 'var-folders', 'login', 'torchinductor']);   // the patterns of the raw-byte search

// ------------------------------------------------------------------------------------------------ which files
// .gitignore rules of one file: { base, neg, dirOnly, rx } (base: the folder of the .gitignore, relative to the repository)
function globRx(g) {
  let r = '';
  for (let i = 0; i < g.length; i++) {
    const c = g[i];
    if (g.startsWith('**/', i)) { r += '(?:.*/)?'; i += 2; } else if (g.startsWith('/**', i) && i + 3 === g.length) { r += '/.*'; i += 2; } else if (c === '*') r += '[^/]*';
    else if (c === '?') r += '[^/]';
    else if (c === '[') {
      const j = g.indexOf(']', i + 2);
      if (j < 0) { r += '\\['; continue; }
      let cls = g.slice(i + 1, j);
      if (cls[0] === '!') cls = '^' + cls.slice(1);
      r += '[' + cls.replace(/\\/g, '\\\\') + ']';
      i = j;
    } else if (c === '\\' && i + 1 < g.length) { r += esc(g[++i]); } else r += esc(c);
  }
  return r;
}
function readRules(file, base) {
  let text;
  try { text = fs.readFileSync(file, 'utf8'); } catch (e) { return []; }
  const rules = [];
  for (let line of text.split('\n')) {
    line = line.replace(/\r$/, '').replace(/(?<!\\)\s+$/, '');
    if (!line || line.startsWith('#')) continue;
    const neg = line.startsWith('!');
    if (neg) line = line.slice(1);
    const dirOnly = line.endsWith('/');
    if (dirOnly) line = line.replace(/\/+$/, '');
    if (!line) continue;
    const anchored = line.includes('/');
    if (line.startsWith('/')) line = line.slice(1);
    rules.push({ base, neg, dirOnly, anchored, rx: new RegExp('^' + globRx(line) + '$') });
  }
  return rules;
}
function ignored(rules, rel, isDir) {
  let ign = false;
  for (const r of rules) {
    if (r.dirOnly && !isDir) continue;
    if (r.base && !rel.startsWith(r.base + '/')) continue;
    const sub = r.base ? rel.slice(r.base.length + 1) : rel;
    if (r.rx.test(r.anchored ? sub : sub.slice(sub.lastIndexOf('/') + 1))) ign = !r.neg;
  }
  return ign;
}
const SKIP_DIRS = new Set(['.git', 'tmp', 'build', 'node_modules']);
function walkFiles() {
  const files = [];
  const rec = (dirRel, rules) => {
    const abs = dirRel ? path.join(REPO, dirRel) : REPO;
    let names;
    try { names = fs.readdirSync(abs).sort(); } catch (e) { return; }
    const here = rules.concat(readRules(path.join(abs, '.gitignore'), dirRel));
    for (const nm of names) {
      const rel = dirRel ? dirRel + '/' + nm : nm;
      let st;
      try { st = fs.lstatSync(path.join(abs, nm)); } catch (e) { continue; }
      const isDir = st.isDirectory();
      if (isDir && SKIP_DIRS.has(nm)) continue;
      if (ignored(here, rel, isDir)) continue;
      if (isDir) rec(rel, here); else files.push(rel);
    }
  };
  rec('', []);
  return files;
}
function gitFiles() {
  const opt = { cwd: REPO, env: Object.assign({}, process.env, { GIT_OPTIONAL_LOCKS: '0' }), stdio: ['ignore', 'pipe', 'ignore'], maxBuffer: 1 << 28 };
  let top;
  try { top = cp.execFileSync('git', ['rev-parse', '--show-toplevel'], opt).toString('utf8').trim(); } catch (e) { return null; }
  let same = false;
  try { same = fs.realpathSync(top) === fs.realpathSync(REPO); } catch (e) { /* no */ }
  if (!same) return null;                                          // the repository lies inside another work tree: walk instead
  const out = cp.execFileSync('git', ['ls-files', '-z', '--cached', '--others', '--exclude-standard'], opt).toString('utf8');
  return [...new Set(out.split('\0').filter(Boolean))].sort();
}

// ------------------------------------------------------------------------------------------------ what fails a line
function patterns(loginOn) {
  const P = [
    ['users', /\/Users\/[A-Za-z0-9_]/],
    ['home', /\/home\/[A-Za-z0-9_]/],
    ['var-folders', new RegExp('/var' + '/folders/')],
  ];
  if (loginOn) {
    P.push(['login', new RegExp('/' + esc(login) + END)]);
    P.push(['torchinductor', new RegExp('torchinductor_' + esc(login) + END)]);
  }
  P.push(['email', /(?<![A-Za-z0-9._%+-])(?!git@)[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}/]);
  P.push(['token', new RegExp([
    'gh[pousr]_[A-Za-z0-9]{30,}', 'github_pat_[A-Za-z0-9_]{30,}', 'sk-[A-Za-z0-9_-]{30,}', 'xox[abprs]-[A-Za-z0-9-]{10,}',
    '(?:AKIA|ASIA)[0-9A-Z]{16}', 'AIza[0-9A-Za-z_-]{35}', 'BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY',
    '[A-Za-z][A-Za-z0-9+.-]*://[^/\\s:@"\'<>]+:[^/\\s@"\'<>]+@'].join('|'))]);
  return P;
}

function main() {
  const tracked = gitFiles();
  const mode = tracked ? 'git' : 'walk';
  const files = tracked || walkFiles();
  // the login as a path part, unless it is also a name in the repository itself (then it would only flag the repository)
  const names = new Set();
  for (const f of files) for (const part of f.split('/')) names.add(part);
  const loginOn = !!login && !names.has(login);
  const P = patterns(loginOn);
  const dec = new TextDecoder('utf-8', { fatal: true });
  const byPattern = Object.fromEntries(P.concat(REQUIRE ? [HOME_REL] : []).map(([n]) => [n, 0]));
  const places = [];
  let scanned = 0;
  let binary = 0;
  let unreadable = 0;
  let gone = 0;                                                    // listed by git but deleted in the work tree
  let hits = 0;
  // a file that is not UTF-8: one char per byte (latin1), so a match's index is its byte offset
  const rawScan = (f, buf, PF) => {
    const raw = buf.toString('latin1');
    const at = new Map();
    for (const [n, rx] of PF) if (RAW.has(n)) for (const m of raw.matchAll(new RegExp(rx.source, 'g'))) at.set(m.index, (at.get(m.index) || []).concat([n]));
    for (const [off, got] of [...at].sort((a, b) => a[0] - b[0])) { hits++; for (const n of got) byPattern[n]++; places.push(`${f}@byte ${off} ${got.join(',')}`); }
  };
  for (const f of files) {
    const abs = path.join(REPO, f);
    const PF = REQUIRE && RESULT_FILE.test(f) ? P.concat([HOME_REL]) : P;
    let text;
    try {
      const st = fs.lstatSync(abs);
      if (st.isSymbolicLink()) text = fs.readlinkSync(abs);
      else if (st.isFile()) {
        const buf = fs.readFileSync(abs);
        try { text = dec.decode(buf); } catch (e) { if (e instanceof TypeError) { binary++; rawScan(f, buf, PF); continue; } throw e; }
      } else continue;
    } catch (e) { if (e.code === 'ENOENT') gone++; else unreadable++; continue; }
    scanned++;
    const lines = text.split('\n');
    for (let i = 0; i < lines.length; i++) {
      const got = PF.filter(([, rx]) => rx.test(lines[i])).map(([n]) => n);
      if (!got.length) continue;
      hits++;
      for (const n of got) byPattern[n]++;
      places.push(`${f}:${i + 1} ${got.join(',')}`);
    }
  }
  const MAX = 500;
  const res = {
    test: 't23_portable', pass: hits === 0 && unreadable === 0, mode, files: scanned, binary, unreadable, gone,
    login: loginOn ? 'checked as a path part' : login ? 'not checked: it is also a name in the repository' : 'not checked: unknown',
    homeRelative: REQUIRE ? 'checked in UTF-8 result files (REQUIRE_COMPLETE=1)' : 'not checked (REQUIRE_COMPLETE not set)',
    hits, byPattern, places: places.slice(0, MAX), morePlaces: Math.max(0, places.length - MAX),
  };
  PT.writeJson(path.join(PT.OUT, 't23_portable.json'), res);
  for (const p of places.slice(0, MAX)) console.log('t23 found: ' + p);
  console.log(JSON.stringify({ t23_portable: res.pass ? 'pass' : 'FAIL', mode, files: scanned, binary, unreadable, gone, hits, byPattern }));
  process.exitCode = res.pass ? 0 : 1;
}

main();
