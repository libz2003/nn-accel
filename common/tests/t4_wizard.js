// T4 (DESIGN.md §8): the Wizard nets, converted to nnx-tfm, vs src/ai.js on real positions.
//   a. JS-new vs ai.js with Math.exp = crexp (wizard/ai-ref.js, patchMathExp): every output bit-identical; kv nets also K / V
//      and u; single and batch candidates. MLPs (no exp): vs ai.js netForward / condForward (listed rows only).
//   e. JS-new vs ai.js as is (Math.exp): only reported (rows that differ, max abs / rel difference, softmax difference, argmax changes).
// SwiGLU nets and the rational-gate nets RT02 / RT25 (ai.js cannot run them) are converted here and checked by t4f_swiglu.py and
// t4g_ratglu.py (and C = JS by t4b_c_wizard.js).
// The converter runs with --trust-js (the net list's .js files are the owner's own nets); a file it refuses anyway (summary.refused)
// fails the test, so no net drops out of the check unnoticed.
// Needs the Wizard project: without WIZARD_ROOT the whole test is skipped (skip record, exit 77; common/tests/lib/portable.js).
// Usage: node tests/t4_wizard.js [--workers 8] [--plays-per-n 600] [--only SUBSTR]   -> tests/out/t4_wizard.json
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const PT = require('./lib/portable.js');
const NNX = require('../../infer/js/tfm.js');
const { loadAI, withCrexp, wizardRoot } = require('../wizard/ai-ref.js');
const POS = require('../wizard/positions.js');
const { list, absentFolders, absentFiles } = require('../wizard/net-list.js');

const ROOT = path.resolve(__dirname, '..');
const TMP = path.join(ROOT, 'tmp', 't4');
const NETS = path.join(TMP, 'nets');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const PY = process.env.PY || 'python3';

const same = (a, b) => a.length === b.length && Buffer.compare(Buffer.from(a.buffer, a.byteOffset, a.byteLength), Buffer.from(b.buffer, b.byteOffset, b.byteLength)) === 0;

function softmax(y, o, r) {
  let m = -Infinity;
  for (let k = 0; k <= r; k++) if (y[o + k] > m) m = y[o + k];
  const p = new Float64Array(r + 1);
  let z = 0;
  for (let k = 0; k <= r; k++) { p[k] = Math.exp(y[o + k] - m); z += p[k]; }
  for (let k = 0; k <= r; k++) p[k] /= z;
  return p;
}

// ------------------------------------------------------------------ worker: one net
function checkNet(job, ai, P, playsPerN) {
  const r = { file: job.file, name: job.name, rows: 0, diff: 0, batchDiff: 0, kvRows: 0, kvDiff: 0, uRows: 0, uDiff: 0,
    plain: { rows: 0, diffRows: 0, maxAbs: 0, maxRel: 0, maxProb: 0, decisions: 0, argmaxChanged: 0 }, expCalls: 0 };
  const m = NNX.loadFile(job.nnx);
  const app = m.config.app.wizard;
  r.net = app.net; r.slot = app.slot; r.kv = !!app.kv; r.readout = app.readout; r.kind = m.kind;
  r.outputs = m.kind === 'mlp' ? m.nOut : app.kv ? m.nCand : m.nCtx;
  const T = ai.__t;
  const src = path.join(wizardRoot(), job.file);
  let spec = src.endsWith('.json') ? JSON.parse(fs.readFileSync(src, 'utf8')) : require(src);
  if (typeof spec === 'function') spec = spec();
  const D = app.slot === 'bid' ? 153 : app.slot === 'trump' ? 95 : [462, 473, 773];
  let net;
  try { net = app.loader === 'loadJ3' ? T.loadJ3(spec, job.file) : T.loadNet(spec, D, job.file); } catch (e) {
    r.refLoadError = PT.scrub(String(e.message)).slice(0, 200); // scrubbed before the cut (a cut inside a path would hide it)
    if (spec.type !== 'tfm') return r;
    net = T.tfmLoad(spec);
    r.refLoader = 'tfmLoad';
  }
  const stat = (yo, yp, rr) => { // plain ai.js (yp) vs ours (yo)
    const s = r.plain;
    s.rows++;
    if (same(yo, yp)) return;
    s.diffRows++;
    for (let i = 0; i < yo.length; i++) {
      const d = Math.abs(yo[i] - yp[i]);
      if (d > s.maxAbs) s.maxAbs = d;
      const rel = d / Math.max(Math.abs(yp[i]), 1e-30);
      if (d > 0 && rel > s.maxRel) s.maxRel = rel;
    }
    if (rr !== undefined) {
      const a = softmax(yo, 0, Math.min(rr, yo.length - 1)), b = softmax(yp, 0, Math.min(rr, yp.length - 1));
      for (let k = 0; k < a.length; k++) s.maxProb = Math.max(s.maxProb, Math.abs(a[k] - b[k]));
    }
  };
  const ev = (y, rr) => { const p = softmax(y, 0, Math.min(rr, y.length - 1)); let e = 0; for (let k = 0; k < p.length; k++) e += k * p[k]; return e; };
  const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
  const decisions = [];
  if (app.slot === 'play') {
    const per = new Map();
    for (const p of P.plays) { const c = per.get(p.n) || 0; if (c < playsPerN) { per.set(p.n, c + 1); decisions.push({ ctx: p.ctxF, xs: p.xs, h: p.h, rr: p.h }); } }
  } else if (app.slot === 'bid') {
    for (const b of P.bids) decisions.push({ ctx: b.xs[0], xs: b.xs, rr: b.r, bid: true });
  } else if (app.slot === 'trump') {
    for (const t of P.trumps) decisions.push({ ctx: t.xs[0], xs: t.xs });
  } else throw new Error('unknown slot for ' + job.file);
  const meanPool = m.kind === 'tfm' && !app.kv;
  const dec = meanPool ? decisions.filter((_, i) => i % 4 === 0) : decisions;
  r.decisions = dec.length;
  if (m.kind === 'mlp') {
    const cond = app.cond;
    for (const d of dec) {
      for (const x of d.xs) {
        const y1 = T.netForward(net, x), y2 = m.forward(x);
        r.rows++; if (!same(y1, y2)) r.diff++;
        if (cond && d.h !== undefined) {
          const Tn = 21, blocks = m.nOut / (Tn * Tn), rows = [];
          for (let g = 0; g < blocks; g++) for (let k = 0; k <= d.h; k++) for (let a = 0; a + k <= d.h; a++) rows.push((g * Tn + k) * Tn + a);
          const c1 = T.condForward(net, x, d.h), c2 = m.forward(x, null, rows);
          r.condRows = (r.condRows || 0) + 1;
          let bad = false;
          for (const i of rows) if (!Object.is(c1[i], c2[i])) bad = true;
          if (bad) r.condDiff = (r.condDiff || 0) + 1;
        }
      }
    }
    return r;
  }
  // transformer: candidate stream per app.candPack
  const pack = (x, F) => {
    const xk = new Float32Array(m.candDim);
    let o = 0;
    for (const p of app.candPack) {
      if (p.from === 'x') { xk.set(x.subarray(p.cols[0], p.cols[1]), o); o += p.cols[1] - p.cols[0]; } else { xk.set(F, o); o += p.n; }
    }
    return xk;
  };
  for (const d of dec) {
    if (!app.kv) {
      const ref = withCrexp(() => d.xs.map((x) => T.netForward(net, x)));
      r.expCalls += ref.expCalls;
      const plainY = d.xs.map((x) => T.netForward(net, x));
      const ours = d.xs.map((x) => Float32Array.from(m.context(x).out));
      for (let i = 0; i < ours.length; i++) { r.rows++; if (!same(ref.value[i], ours[i])) r.diff++; stat(ours[i], plainY[i], d.rr); }
      if (d.rr !== undefined && ours.length > 1) {
        const sc = (ys) => (d.bid ? ys.map((y, b) => softmax(y, 0, Math.min(d.rr, y.length - 1))[b] || 0) : ys.map((y) => ev(y, d.rr)));
        r.plain.decisions++;
        if (argmax(sc(ours)) !== argmax(sc(plainY))) r.plain.argmaxChanged++;
      }
      continue;
    }
    const Fs = net.fz ? d.xs.map((x) => T.tfmF(net, x)) : null;
    const ref = withCrexp(() => {
      const c = T.tfmKVContext(net, d.ctx);
      return { c, ys: d.xs.map((x, i) => (net.fz ? T.tfmKVCand(net, c, x, Fs[i]) : T.tfmKVCand(net, c, x))) };
    });
    r.expCalls += ref.expCalls;
    const pc = T.tfmKVContext(net, d.ctx);
    const plainY = d.xs.map((x, i) => (net.fz ? T.tfmKVCand(net, pc, x, Fs[i]) : T.tfmKVCand(net, pc, x)));
    const c2 = m.context(d.ctx);
    const c1 = ref.value.c;
    for (let l = 0; l < m.L; l++) {
      const q = c1.qkv[l], H3 = 3 * m.HD, HD = m.HD;
      let ok = true;
      for (let t = 0; t < m.C && ok; t++) {
        for (let i = 0; i < HD; i++) {
          if (!Object.is(q[t * H3 + HD + i], c2.K[l][t * HD + i]) || !Object.is(q[t * H3 + 2 * HD + i], c2.V[l][t * HD + i])) { ok = false; break; }
        }
      }
      r.kvRows++; if (!ok) r.kvDiff++;
    }
    if (c1.u) { r.uRows++; if (!same(c1.u, c2.u)) r.uDiff++; }
    const xks = d.xs.map((x, i) => pack(x, Fs ? Fs[i] : null));
    const X = new Float32Array(xks.length * m.candDim);
    xks.forEach((xk, i) => X.set(xk, i * m.candDim));
    const Y = m.candBatch(c2, X, xks.length);
    const ours = xks.map((xk) => m.cand(c2, xk));
    for (let i = 0; i < ours.length; i++) {
      r.rows++;
      if (!same(ref.value.ys[i], ours[i])) r.diff++;
      if (!same(ours[i], Y.subarray(i * m.nCand, (i + 1) * m.nCand))) r.batchDiff++;
      stat(ours[i], plainY[i], d.rr);
    }
    if (d.rr !== undefined && ours.length > 1) {
      const sc = (ys) => (d.bid ? ys.map((y, b) => softmax(y, 0, Math.min(d.rr, y.length - 1))[b] || 0) : ys.map((y) => ev(y, d.rr)));
      r.plain.decisions++;
      if (argmax(sc(ours)) !== argmax(sc(plainY))) r.plain.argmaxChanged++;
    }
  }
  return r;
}

function worker(w, W, jobsFile, playsPerN) {
  const jobs = JSON.parse(fs.readFileSync(jobsFile, 'utf8'));
  const P = POS.get({});
  const ai = loadAI().WizardAI(require(path.join(wizardRoot(), 'src/engine.js'))(), {});
  const out = [];
  for (let i = w; i < jobs.length; i += W) {
    const t0 = Date.now();
    let r;
    try { r = checkNet(jobs[i], ai, P, playsPerN); } catch (e) { r = { file: jobs[i].file, error: PT.scrub(String(e.stack || e)).slice(0, 400) }; }
    r.ms = Date.now() - t0;
    out.push(r);
    process.stderr.write(`[w${w}] ${jobs[i].file}: rows ${r.rows} diff ${r.diff} plain ${r.plain ? r.plain.diffRows : '-'} ${r.ms} ms${r.error ? ' ERROR' : ''}\n`);
  }
  fs.writeFileSync(path.join(TMP, `res-${w}.json`), JSON.stringify(out));
}

// ------------------------------------------------------------------ main
function main() {
  if (!PT.wizardRoot()) PT.skipTest('t4_wizard', PT.REASONS.wizard, ['$WIZARD_ROOT/src/ai.js', '$WIZARD_ROOT/src/engine.js', '$WIZARD_ROOT/src/playnet.js',
    '$WIZARD_ROOT/src/bidnet-rl.js', '$WIZARD_ROOT/<the net files of common/wizard/net-list.js>']);
  const W = Number(arg('--workers', 8));
  const playsPerN = Number(arg('--plays-per-n', 600));
  const only = arg('--only', '');
  const t0 = Date.now();
  fs.rmSync(TMP, { recursive: true, force: true });
  fs.mkdirSync(NETS, { recursive: true });
  const root = wizardRoot();
  const L = list(root).filter((x) => x.file.includes(only));
  // convert (Python, one process)
  const cv = cp.spawnSync(PY, ['-B', '-m', 'nnx_tfm.wizard', '--trust-js', '--out', NETS, '--report', path.join(TMP, 'convert.json'), '--at', 'none',
    ...L.map((x) => path.join(root, x.file))], { cwd: path.join(ROOT, '..', 'train', 'python'), env: Object.assign({}, process.env, { PYTHONDONTWRITEBYTECODE: '1' }), encoding: 'utf8' });
  if (cv.status !== 0 && cv.status !== 2) throw new Error('converter failed: ' + cv.stderr);
  const conv = JSON.parse(fs.readFileSync(path.join(TMP, 'convert.json'), 'utf8'));
  const jobs = [];
  const swiglu = [], ratglu = [];
  for (const c of conv) {
    if (!c.ok) continue;
    const nnx = c.out;
    const j = { file: c.file, name: c.name, nnx };
    if (c.net === 'tfm-exp-swiglu') swiglu.push(j); else if (c.net === 'tfm-exp-ratglu') ratglu.push(j); else jobs.push(j);
  }
  // jobs in the converter's order (the net list's order); worker w takes jobs w, w + W, w + 2W, ...
  const jobsFile = path.join(TMP, 'jobs.json');
  fs.writeFileSync(jobsFile, JSON.stringify(jobs));
  POS.get({}); // generate / cache positions once
  const procs = [];
  for (let w = 0; w < W; w++) procs.push(cp.spawn('nice', ['-n', '10', process.execPath, __filename, '--worker', String(w), '--of', String(W), '--jobs', jobsFile, '--plays-per-n', String(playsPerN)], { stdio: ['ignore', 'inherit', 'inherit'] }));
  let left = W;
  for (const p of procs) p.on('exit', () => { if (--left === 0) finish(); });
  function finish() {
    const res = [];
    for (let w = 0; w < W; w++) res.push(...JSON.parse(fs.readFileSync(path.join(TMP, `res-${w}.json`), 'utf8')));
    res.sort((a, b) => (a.file < b.file ? -1 : 1));
    const sum = (k) => res.reduce((a, r) => a + (r[k] || 0), 0);
    const P = POS.get({});
    const byType = {};
    for (const r of res) {
      if (r.error) continue;
      const k = `${r.slot}/${r.kind}${r.kv ? '/kv' : r.kind === 'tfm' ? '/mean' : ''}${r.readout === 'ctxmean' ? '/ctxmean' : ''}`;
      const q = (byType[k] = byType[k] || { nets: 0, rows: 0, diff: 0, plainRows: 0, plainDiffRows: 0, plainMaxAbs: 0, plainMaxRel: 0, plainMaxProb: 0, decisions: 0, argmaxChanged: 0 });
      q.nets++; q.rows += r.rows; q.diff += r.diff;
      if (r.plain) { q.plainRows += r.plain.rows; q.plainDiffRows += r.plain.diffRows; q.plainMaxAbs = Math.max(q.plainMaxAbs, r.plain.maxAbs); q.plainMaxRel = Math.max(q.plainMaxRel, r.plain.maxRel); q.plainMaxProb = Math.max(q.plainMaxProb, r.plain.maxProb); q.decisions += r.plain.decisions; q.argmaxChanged += r.plain.argmaxChanged; }
    }
    const unsupported = conv.filter((c) => !c.ok).map((c) => ({ file: c.file, reason: c.reason }));
    const must = ['N-C1F.js', 'N-A6.js', 'bid4-kv-L3.js', 'bid5-gap-c1.js', '3p/snapshots/v42/play.js', '3p/snapshots/v42/bid.js', 'optB-L3-h2', 'optB-L3-h4',
      'test-uni-mean-d48', 'src/playnet.js', 'cond', 'trump'];
    const covered = Object.fromEntries(must.map((s) => [s, res.some((r) => !r.error && r.rows > 0 && r.file.includes(s))]));
    const summary = {
      files: L.length, converted: conv.filter((c) => c.ok).length, unsupported: unsupported.length, checked: res.filter((r) => !r.error && r.rows > 0).length,
      refused: conv.filter((c) => c.refused).map((c) => c.file), swiglu: swiglu.map((s) => s.file), ratglu: ratglu.map((s) => s.file), errors: res.filter((r) => r.error).map((r) => ({ file: r.file, error: r.error })),
      refLoadErrors: res.filter((r) => r.refLoadError).map((r) => ({ file: r.file, err: r.refLoadError, usedTfmLoad: !!r.refLoader })),
      rows: sum('rows'), diff: sum('diff'), batchDiff: sum('batchDiff'), kvRows: sum('kvRows'), kvDiff: sum('kvDiff'), uRows: sum('uRows'), uDiff: sum('uDiff'),
      condRows: sum('condRows'), condDiff: sum('condDiff'),
      plain: { rows: res.reduce((a, r) => a + (r.plain ? r.plain.rows : 0), 0), diffRows: res.reduce((a, r) => a + (r.plain ? r.plain.diffRows : 0), 0),
        maxAbs: Math.max(0, ...res.map((r) => (r.plain ? r.plain.maxAbs : 0))), maxRel: Math.max(0, ...res.map((r) => (r.plain ? r.plain.maxRel : 0))),
        maxProb: Math.max(0, ...res.map((r) => (r.plain ? r.plain.maxProb : 0))), decisions: res.reduce((a, r) => a + (r.plain ? r.plain.decisions : 0), 0),
        argmaxChanged: res.reduce((a, r) => a + (r.plain ? r.plain.argmaxChanged : 0), 0), netsWithDiff: res.filter((r) => r.plain && r.plain.diffRows).map((r) => r.file) },
      byType, mustCover: covered, positions: P.meta, aiSha256: loadAI().sha256, seconds: Math.round((Date.now() - t0) / 1000),
      // the named net folders and files that do not exist (information; mustCover and files are the completeness checks)
      absentFolders: absentFolders(root), absentFiles: absentFiles(root),
    };
    summary.pass = summary.errors.length === 0 && summary.diff === 0 && summary.batchDiff === 0 && summary.kvDiff === 0 && summary.uDiff === 0 && summary.condDiff === 0 &&
      Object.values(covered).every(Boolean) && summary.rows > 0 && summary.refused.length === 0;
    PT.writeJson(path.join(__dirname, 'out', 't4_wizard.json'), { summary, unsupported, nets: res });
    console.log(JSON.stringify(Object.assign({}, summary, { byType: undefined, positions: undefined })));
    process.exitCode = summary.pass ? 0 : 1;
  }
}

if (args.includes('--worker')) worker(Number(arg('--worker')), Number(arg('--of')), arg('--jobs'), Number(arg('--plays-per-n', 600)));
else main();
