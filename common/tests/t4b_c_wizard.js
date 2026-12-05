// T4 b / d / f, C side (DESIGN.md §8): the Wizard nets converted to nnx-tfm (tmp/t4/nets, made by t4_wizard.js; converted here if
// missing), on the same real positions as T4 (wizard/positions.js):
//   b. C (infer/tests/build/neon, infer/tests/build/port) vs JS (infer/js/tfm.js): every output row, K / V, u, single and batch: 0 differences;
//      traces (infer/tests/build/trace vs infer/js/tfm.js with trace on) on the first decisions of every net: equal.
//   d. C (node addon infer/build/nnx_tfm.node) vs runs/native-fwd (its build/native_fwd.node, read-only, crexp version): kv nets
//      (context + candidate batch) and MLPs (netForward, condForward): 0 differences. Mean-pool nets: native-fwd has no path, skipped.
//   f. the SwiGLU nets (SG-bid, SG-play) and the rational-gate nets RT02 (qswiglu) and RT25 (rswiglu) (src/ai.js cannot run them):
//      C = JS with traces (inputs of t4f_swiglu.py / tests/lib/sg-inputs.js; RT02 / RT25 on SG-play's inputs, as t4g_ratglu.py).
// Temporary files: the inputs of all nets (~3.3 GB) are written first; JS / C outputs are compared and deleted task by task
// (res.tmp.peakMB), and tmp/t4b is removed when the test passes (review R9).
// Needs the Wizard project: without WIZARD_ROOT the whole test is skipped (skip record, exit 77; common/tests/lib/portable.js).
// With WIZARD_ROOT set, $WIZARD_ROOT/runs/native-fwd/build/native_fwd.node is required (part d): missing or not loading = FAIL.
// Usage: node tests/t4b_c_wizard.js [--workers 6] [--plays-per-n 600] [--trace-decisions 12] [--only SUBSTR] [--keep]  -> tests/out/t4b_c_wizard.json
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const PT = require('./lib/portable.js');
const NNX = require('../../infer/js/tfm.js');
const S = require('../../infer/tests/lib/seg.js');

const ROOT = path.resolve(__dirname, '..');
const TMP = path.join(ROOT, 'tmp', 't4b');
const NETS = path.join(ROOT, 'tmp', 't4', 'nets');
const args = process.argv.slice(2);
const arg = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const PY = process.env.PY || 'python3';
const KEEP = args.includes('--keep'); // keep the segment files and inputs (debugging)
const NF_REL = 'runs/native-fwd/build/native_fwd.node'; // native-fwd's addon (crexp version), relative to the Wizard root
const SG_REL = ['runs/v5-tfm-full/swiglu/nets/tfm-bid4-SG-bid.json', 'runs/v5-tfm-full/swiglu/nets/tfm-optB-SG-play.json',
  'runs/v5-tfm-full/ratglu02/nets/tfm-optB-RT02-play.json', 'runs/v5-tfm-full/ratglu/nets/tfm-optB-RT25-play.json'];
const same = (a, b) => a.length === b.length && S.diffCount(a, b) === 0;
const cat = (arrs) => { let n = 0; for (const a of arrs) n += a.length; const o = new Float32Array(n); let p = 0; for (const a of arrs) { o.set(a, p); p += a.length; } return o; };

// ------------------------------------------------------------------ worker: inputs + native-fwd comparison for a list of nets
function worker(w, W, jobsFile, playsPerN, traceDec) {
  const { loadAI, wizardRoot } = require('../wizard/ai-ref.js');
  const POS = require('../wizard/positions.js');
  const NN = require('../../infer/node');
  const P = POS.get({});
  const T = loadAI().WizardAI(require(path.join(wizardRoot(), 'src/engine.js'))(), {}).__t;
  let NF = null, nfErr = null;
  try { NF = require(PT.need(NF_REL)); if (NF.expSelftest() !== 0) { nfErr = 'native-fwd expSelftest failed'; NF = null; } } catch (e) { nfErr = PT.scrub(String(e.message)).slice(0, 200); }
  // stored error texts are scrubbed before they are cut: a cut inside a path would hide it from the scrub at the write
  const jobs = JSON.parse(fs.readFileSync(jobsFile, 'utf8'));
  const out = [];
  for (let ji = w; ji < jobs.length; ji += W) {
    const job = jobs[ji];
    const t0 = Date.now();
    const r = { file: job.file, nnx: job.nnx, items: [], nf: null };
    try {
      prepNet(job, T, P, playsPerN, traceDec, NF, NN, r, wizardRoot());
    } catch (e) { r.error = PT.scrub(String(e.stack || e)).slice(0, 500); }
    if (!NF) r.nfSkipped = nfErr;
    r.ms = Date.now() - t0;
    out.push(r);
    process.stderr.write(`[w${w}] ${job.file} ${r.ms} ms${r.error ? ' ERROR ' + r.error.slice(0, 120) : ''}${r.nf ? ' nf ' + JSON.stringify(r.nf) : ''}\n`);
  }
  fs.writeFileSync(path.join(TMP, `prep-${w}.json`), JSON.stringify(out));
}

function prepNet(job, T, P, playsPerN, traceDec, NF, NN, r, wroot) {
  const m = NNX.loadFile(job.nnx);
  const app = Object.assign({}, m.config.app.wizard);
  // the converter leaves slot null for SG-play / RT02 / RT25 (input x + F, 470 wide): a 126-output candidate head is a play net
  if (!app.slot && m.kind === 'tfm' && m.nCand === 126) app.slot = 'play';
  r.kind = m.kind; r.slot = app.slot; r.kv = !!app.kv; r.net = app.net;
  const noRef = app.net === 'tfm-exp-swiglu' || app.net === 'tfm-exp-ratglu'; // the A/B exports: no src/ai.js reference
  let net = null;
  if (!noRef) {
    const src = path.join(wroot, job.file);
    let spec = src.endsWith('.json') ? JSON.parse(fs.readFileSync(src, 'utf8')) : require(src);
    if (typeof spec === 'function') spec = spec();
    const D = app.slot === 'bid' ? 153 : app.slot === 'trump' ? 95 : [462, 473, 773];
    try { net = app.loader === 'loadJ3' ? T.loadJ3(spec, job.file) : T.loadNet(spec, D, job.file); } catch (e) { if (spec.type !== 'tfm') throw e; net = T.tfmLoad(spec); }
  }
  // decisions (as t4_wizard.js)
  const decisions = [];
  if (app.slot === 'play') {
    const per = new Map();
    for (const p of P.plays) { const c = per.get(p.n) || 0; if (c < playsPerN) { per.set(p.n, c + 1); decisions.push({ ctx: p.ctxF, xs: p.xs, h: p.h }); } }
  } else if (app.slot === 'bid') {
    for (const b of P.bids) decisions.push({ ctx: b.xs[0], xs: b.xs });
  } else if (app.slot === 'trump') {
    for (const t of P.trumps) decisions.push({ ctx: t.xs[0], xs: t.xs });
  } else throw new Error('unknown slot');
  const meanPool = m.kind === 'tfm' && !app.kv;
  const dec = meanPool ? decisions.filter((_, i) => i % 4 === 0) : decisions;
  const base = path.join(TMP, 'in', path.basename(job.nnx, '.json'));
  const addItem = (tag, X, it) => {
    fs.writeFileSync(`${base}.${tag}.f32`, Buffer.from(X.buffer, X.byteOffset, X.byteLength));
    r.items.push(Object.assign({ model: job.nnx, in: `${base}.${tag}.f32`, out: `${base}.${tag}` }, it));
  };
  if (m.kind === 'mlp') {
    const rowsOf = (h) => { const Tn = 21, blocks = m.nOut / (Tn * Tn), rows = []; for (let g = 0; g < blocks; g++) for (let k = 0; k <= h; k++) for (let a = 0; a + k <= h; a++) rows.push((g * Tn + k) * Tn + a); return rows; };
    const xs = [];
    for (const d of dec) for (const x of d.xs) xs.push({ x: x.subarray(0, m.nIn), h: d.h });
    addItem('all', cat(xs.map((q) => q.x)), { contexts: xs.length, trace: 0 });
    addItem('tr', cat(xs.slice(0, traceDec * 4).map((q) => q.x)), { contexts: Math.min(xs.length, traceDec * 4), trace: 1 });
    if (app.cond) {
      const byH = new Map();
      for (const q of xs) if (q.h !== undefined) { if (!byH.has(q.h)) byH.set(q.h, []); byH.get(q.h).push(q.x); }
      for (const [h, list] of byH) addItem('cond' + h, cat(list), { contexts: list.length, rows: rowsOf(h), trace: 0 });
    }
    if (NF && net && Array.isArray(net)) r.nf = nfMlp(NF, NN, job.nnx, net, xs, app.cond ? rowsOf : null);
    return;
  }
  if (meanPool) { // every candidate row is a context of its own (outputs.ctx)
    const xs = [];
    for (const d of dec) for (const x of d.xs) xs.push(x.subarray(0, m.ctxDim));
    addItem('all', cat(xs), { contexts: xs.length, k: xs.map(() => 0), trace: 0 });
    addItem('tr', cat(xs.slice(0, traceDec * 3)), { contexts: Math.min(xs.length, traceDec * 3), k: xs.slice(0, traceDec * 3).map(() => 0), trace: 1 });
    r.nfSkipMeanPool = true;
    return;
  }
  // kv: context = the first ctxDim values of d.ctx; candidates packed per app.candPack (x columns, then F of the fz projection)
  const fz = app.fz ? { n: app.fz.ids ? app.fz.ids.length : 8, idx: Int32Array.from(app.fz.deriveIndex || [0, 1, 2, 3, 4, 5, 6, 7]) } : null;
  const fzNet = net && net.fz ? net : fz ? { fz } : null; // src/ai.js tfmF(net, x) reads net.fz = { n, idx }
  const pack = (x, F) => {
    const xk = new Float32Array(m.candDim);
    let o = 0;
    for (const p of app.candPack) {
      if (p.from === 'x') { xk.set(x.subarray(p.cols[0], p.cols[1]), o); o += p.cols[1] - p.cols[0]; } else { xk.set(F, o); o += p.n; }
    }
    return xk;
  };
  const rows = [], ks = [], dl = [];
  for (const d of dec) {
    const Fs = app.candPack.some((p) => p.from !== 'x') ? d.xs.map((x) => T.tfmF(fzNet, x)) : null;
    const xks = d.xs.map((x, i) => pack(x, Fs ? Fs[i] : null));
    rows.push(d.ctx.subarray(0, m.ctxDim), ...xks);
    ks.push(xks.length);
    dl.push({ d, Fs, xks });
  }
  addItem('all', cat(rows), { contexts: dec.length, k: ks, single: 0, trace: 0 });
  const nt = Math.min(dec.length, traceDec);
  const trRows = [];
  for (let i = 0; i < nt; i++) trRows.push(dl[i].d.ctx.subarray(0, m.ctxDim), ...dl[i].xks);
  addItem('tr', cat(trRows), { contexts: nt, k: ks.slice(0, nt), single: 1, trace: 1 });
  if (NF && net && !noRef && net.kv) r.nf = nfKv(NF, NN, job.nnx, net, dl);
}

// native-fwd vs our addon: kv nets (context + candidate batch, as lib/native.js packs them)
function nfKv(NF, NN, nnx, net, dl) {
  const desc = {
    d: net.d, heads: net.heads, ff: net.ff, eps: net.eps, T: net.T, L: net.blocks.length, nout: net.nout, ctxmean: net.readout === 'ctxmean' ? 1 : 0, fzn: net.fz ? net.fz.n : 0,
    segs: net.seg.map((s) => (s.r ? { r: s.r, n: s.n, W: s.W, bias: s.bias } : { a: s.a, b: s.b, n: s.b - s.a, W: s.W, bias: s.bias })),
    type_: net.type_, blocks: net.blocks, lnfg: net.lnfg, lnfb: net.lnfb, outW: net.outW, outb: net.outb, fzW: net.fzW,
  };
  let h;
  try { h = NF.packTfm(desc); } catch (e) { return { skipped: 'packTfm: ' + PT.scrub(String(e.message)).slice(0, 100) }; }
  const cache = new Float64Array(NF.cacheSize(h));
  const ours = NN.loadFile(nnx);
  const candA = net.seg[net.T - 1].a, candB = net.seg[net.T - 1].b, n = candB - candA, fzn = net.fz ? net.fz.n : 0;
  const res = { rows: 0, diff: 0, decisions: dl.length };
  let c = null;
  for (const { d, Fs, xks } of dl) {
    NF.tfmCtx(h, d.ctx, cache);
    const K = d.xs.length;
    const X = new Float32Array(K * n), F = fzn ? new Float32Array(K * fzn) : null;
    d.xs.forEach((x, i) => { X.set(x.subarray(candA, candB), i * n); if (F) F.set(Fs[i].subarray(0, fzn), i * fzn); });
    const Y = new Float32Array(K * net.nout);
    NF.tfmCandBatch(h, cache, X, K, F, Y);
    c = ours.context(d.ctx, c);
    const Xo = cat(xks);
    const Yo = ours.candBatch(c, Xo, K);
    for (let i = 0; i < K; i++) { res.rows++; if (!same(Y.subarray(i * net.nout, (i + 1) * net.nout), Yo.subarray(i * net.nout, (i + 1) * net.nout))) res.diff++; }
  }
  return res;
}
function nfMlp(NF, NN, nnx, net, xs, rowsOf) {
  const h = NF.packMlp(net.map((l) => ({ nin: l.nin, nout: l.nout, W: l.W, b: l.b })));
  const ours = NN.loadFile(nnx);
  const nout = net[net.length - 1].nout;
  const res = { rows: 0, diff: 0, condRows: 0, condDiff: 0 };
  for (const q of xs) {
    const y = new Float32Array(nout);
    NF.mlpFwd(h, q.x, y);
    res.rows++;
    if (!same(y, ours.forward(q.x))) res.diff++;
    if (rowsOf && q.h !== undefined && nout % 441 === 0) {
      const yc = new Float32Array(nout);
      NF.mlpCond(h, q.x, q.h, yc);
      const rows = rowsOf(q.h);
      const yo = ours.forward(q.x, null, rows);
      res.condRows++;
      if (rows.some((i) => !Object.is(yc[i], yo[i]))) res.condDiff++;
    }
  }
  return res;
}

// ------------------------------------------------------------------ main
function runParallel(cmds, W) {
  return new Promise((ok) => {
    let next = 0, running = 0;
    const results = new Array(cmds.length);
    const start = () => {
      while (running < W && next < cmds.length) {
        const i = next++;
        running++;
        const p = cp.spawn('nice', ['-n', '10', ...cmds[i]], { stdio: ['ignore', 'ignore', 'pipe'] });
        let err = '';
        p.stderr.on('data', (d) => { err += d; });
        p.on('exit', (code) => { results[i] = { code, err: err.slice(-400) }; running--; if (next >= cmds.length && running === 0) ok(results); else start(); });
      }
    };
    if (!cmds.length) ok([]); else start();
  });
}

async function main() {
  if (!PT.wizardRoot()) PT.skipTest('t4b_c_wizard', PT.REASONS.wizard, ['$WIZARD_ROOT/src/ai.js', '$WIZARD_ROOT/src/engine.js', '$WIZARD_ROOT/' + NF_REL,
    ...SG_REL.map((f) => '$WIZARD_ROOT/' + f), '$WIZARD_ROOT/<the net files of common/wizard/net-list.js> (or ' + PT.T4_NETS + ', made by T4)']);
  PT.need(NF_REL); // part d is required with WIZARD_ROOT set: a missing addon fails here, naming the path
  const W = Number(arg('--workers', 6));
  const playsPerN = Number(arg('--plays-per-n', 600));
  const traceDec = Number(arg('--trace-decisions', 12));
  const only = arg('--only', '');
  const t0 = Date.now();
  fs.rmSync(TMP, { recursive: true, force: true });
  fs.mkdirSync(path.join(TMP, 'in'), { recursive: true });
  // converted nets (T4's); convert here if missing
  let conv;
  const convFile = path.join(ROOT, 'tmp', 't4', 'convert.json');
  if (fs.existsSync(convFile) && fs.existsSync(NETS)) conv = JSON.parse(fs.readFileSync(convFile, 'utf8'));
  else {
    const { list } = require('../wizard/net-list.js');
    const { wizardRoot } = require('../wizard/ai-ref.js');
    fs.mkdirSync(NETS, { recursive: true });
    const L = list(wizardRoot());
    const cv = cp.spawnSync(PY, ['-B', '-m', 'nnx_tfm.wizard', '--trust-js', '--out', NETS, '--report', convFile, '--at', 'none', ...L.map((x) => path.join(wizardRoot(), x.file))],
      { cwd: path.join(ROOT, '..', 'train', 'python'), env: Object.assign({}, process.env, { PYTHONDONTWRITEBYTECODE: '1' }), encoding: 'utf8' });
    if (cv.status !== 0 && cv.status !== 2) throw new Error('converter failed: ' + cv.stderr);
    conv = JSON.parse(fs.readFileSync(convFile, 'utf8'));
  }
  const jobs = conv.filter((c) => c.ok && c.file.includes(only)).map((c) => ({ file: c.file, nnx: c.out }));
  const refused = conv.filter((c) => c.refused && c.file.includes(only)).map((c) => c.file); // a refused net would drop out unnoticed: fails the test
  // jobs in the converter's order, as in T4; prep worker w takes jobs w, w + W, w + 2W, ...
  const jobsFile = path.join(TMP, 'jobs.json');
  fs.writeFileSync(jobsFile, JSON.stringify(jobs));
  require('../wizard/positions.js').get({});
  // build what we need (driver variants, addon)
  const b = cp.spawnSync('nice', ['-n', '10', 'bash', path.join(__dirname, '../../infer/tests/c/build.sh'), 'neon', 'port', 'trace'], { encoding: 'utf8' });
  if (b.status !== 0) throw new Error('build failed: ' + b.stderr);
  if (!fs.existsSync(path.join(ROOT, '..', 'infer', 'build', 'nnx_tfm.node'))) cp.execFileSync('bash', [path.join(ROOT, '../infer/node/build.sh')]);
  // 1. inputs + native-fwd (d)
  let t = Date.now();
  const pr = await runParallel(Array.from({ length: W }, (_, w) => [process.execPath, __filename, '--worker', String(w), '--of', String(W), '--jobs', jobsFile, '--plays-per-n', String(playsPerN), '--trace-decisions', String(traceDec)]), W);
  if (pr.some((x) => x.code !== 0)) throw new Error('prep failed: ' + JSON.stringify(pr));
  const prep = [];
  for (let w = 0; w < W; w++) prep.push(...JSON.parse(fs.readFileSync(path.join(TMP, `prep-${w}.json`), 'utf8')));
  const prepSeconds = (Date.now() - t) / 1000;
  // f. SwiGLU and rational-gate nets: the inputs of t4f (tests/lib/sg-inputs.js); RT02 / RT25 run on SG-play's inputs (copies:
  // every item deletes its input file)
  const sgDir = path.join(TMP, 'sg');
  fs.mkdirSync(sgDir, { recursive: true });
  const sgItems = [];
  let sgError = null;
  {
    const cv = cp.spawnSync(PY, ['-B', '-c', 'import sys; sys.path.insert(0, "python"); from nnx_tfm import wizard as W; '
      + 'r = W.convert_files(sys.argv[1:5], sys.argv[5], at="none", names=["sgbid", "sgplay", "rt02", "rt25"]); sys.exit(0 if all(x["ok"] for x in r) else 2)',
      ...SG_REL.map((f) => PT.need(f)), sgDir],
      { cwd: path.join(ROOT, '..', 'train'), encoding: 'utf8', env: Object.assign({}, process.env, { PYTHONDONTWRITEBYTECODE: '1' }) });
    if (cv.status !== 0) sgError = PT.scrub(String(cv.stderr || cv.error)).slice(-600);
    if (cv.status === 0) {
      cp.execFileSync(process.execPath, [path.join(__dirname, 'lib/sg-inputs.js'), sgDir, '300', '100']);
      const ks = JSON.parse(fs.readFileSync(path.join(sgDir, 'sg-inputs.json'), 'utf8'));
      for (const k of ['bid', 'play']) {
        sgItems.push({ model: path.join(sgDir, `sg${k}.json`), in: path.join(sgDir, `sg${k}.in.f32`), out: path.join(sgDir, `sg${k}.tr`), contexts: ks[k].k.length, k: ks[k].k, single: 1, trace: 1, sg: k });
      }
      for (const k of ['rt02', 'rt25']) {
        fs.copyFileSync(path.join(sgDir, 'sgplay.in.f32'), path.join(sgDir, `${k}.in.f32`));
        sgItems.push({ model: path.join(sgDir, `${k}.json`), in: path.join(sgDir, `${k}.in.f32`), out: path.join(sgDir, `${k}.tr`), contexts: ks.play.k.length, k: ks.play.k, single: 1, trace: 1, sg: k });
      }
    }
  }
  // 2 + 3. run JS / C over the items (b, f) and compare, in small tasks: each task runs JS, then the C builds over its items, is
  // compared, and its segment files and inputs are deleted at once (review R9: all outputs at once took 18 GB in tmp/t4b/in)
  const items = [];
  for (const r of prep) for (const it of r.items || []) items.push(Object.assign({}, it, { file: r.file }));
  items.push(...sgItems);
  const chunk = (list, n) => { const out = []; for (let i = 0; i < n; i++) out.push([]); list.forEach((x, i) => out[i % n].push(x)); return out.filter((c) => c.length); };
  t = Date.now();
  const sum = { items: items.length, values: 0, diff: 0, traces: 0, traceDiff: 0, structure: 0, errors: 0, modelIdDiff: 0, bad: [] };
  const perVariant = {}, sg = {};
  const tmpBytes = () => { let n = 0; const walk = (d) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const f = path.join(d, e.name); if (e.isDirectory()) walk(f); else n += fs.statSync(f).size; } }; walk(TMP); return n; };
  const inputBytes = items.reduce((a, it) => a + (fs.existsSync(it.in) ? fs.statSync(it.in).size : 0), 0);
  let runExit = 0, tmpPeak = 0;
  const compareItem = (it) => {
    const ja = it.out + '.js.seg';
    const jm = JSON.parse(fs.readFileSync(ja + '.json', 'utf8'));
    if (it.sg) {
      const c = S.compare(S.readSegs(ja), S.readSegs(it.out + '.trace.seg'));
      sg[it.sg] = { contexts: it.contexts, rows: it.k.reduce((a, b) => a + b, 0), values: c.values, diff: c.diff, traces: c.traces, traceDiff: c.traceDiff };
      return;
    }
    for (const v of it.trace ? ['trace'] : ['neon', 'port']) {
      const cb = `${it.out}.${v}.seg`;
      const cm = JSON.parse(fs.readFileSync(cb + '.json', 'utf8'));
      const q = (perVariant[v] = perVariant[v] || { items: 0, values: 0, diff: 0, traces: 0, traceDiff: 0 });
      q.items++;
      if (jm.error || cm.error) { sum.errors++; sum.bad.push({ out: it.out, js: jm.error, c: cm.error }); continue; }
      if (jm.modelId !== cm.modelId) sum.modelIdDiff++;
      const c = S.compare(S.readSegs(ja), S.readSegs(cb));
      for (const k of ['values', 'diff', 'traces', 'traceDiff', 'structure']) sum[k] += c[k];
      for (const k of ['values', 'diff', 'traces', 'traceDiff']) q[k] += c[k];
      if (c.diff || c.traceDiff || c.structure) sum.bad.push({ out: it.out, v, diff: c.diff, traceDiff: c.traceDiff, structure: c.structure, first: c.firstDiff });
    }
  };
  const spawnP = (argv) => new Promise((ok) => {
    const p = cp.spawn('nice', ['-n', '10', ...argv], { stdio: ['ignore', 'ignore', 'pipe'] });
    let err = '';
    p.stderr.on('data', (d) => { err += d; });
    p.on('exit', (code) => ok({ code, err: PT.scrub(err).slice(-400) })); // err is only stored (sum.bad)
  });
  const runTask = async (ti, list) => {
    const job = (who, its) => { const f = path.join(TMP, `job-${who}-${ti}.json`); fs.writeFileSync(f, JSON.stringify({ items: its.map((it) => Object.assign({}, it, { out: `${it.out}.${who}.seg` })) })); return f; };
    const steps = [[process.execPath, path.join(__dirname, '../../infer/tests/lib/run-js-seg.js'), job('js', list)]];
    for (const v of ['neon', 'port', 'trace']) {
      const its = list.filter((it) => (v === 'trace' ? it.trace : !it.trace));
      if (its.length) steps.push([path.join(ROOT, '../infer/tests/build', v, 'nnx_test'), 'run', job(v, its)]);
    }
    for (const c of steps) { const r = await spawnP(c); if (r.code !== 0) { runExit++; sum.bad.push({ task: ti, cmd: path.basename(c[0]), err: r.err }); } }
    tmpPeak = Math.max(tmpPeak, tmpBytes());
    for (const it of list) { try { compareItem(it); } catch (e) { sum.errors++; sum.bad.push({ out: it.out, error: PT.scrub(String(e.message)).slice(0, 200) }); } }
    if (!KEEP) for (const it of list) for (const who of ['js', 'neon', 'port', 'trace']) for (const f of [`${it.out}.${who}.seg`, `${it.out}.${who}.seg.json`]) fs.rmSync(f, { force: true });
    if (!KEEP) for (const it of list) fs.rmSync(it.in, { force: true }); // every item has an input file of its own
  };
  const tasks = chunk(items, W * 8);
  {
    let next = 0;
    await Promise.all(Array.from({ length: Math.min(W, tasks.length) }, async () => { while (next < tasks.length) { const ti = next++; await runTask(ti, tasks[ti]); } }));
  }
  const runSeconds = (Date.now() - t) / 1000;
  sum.bad = sum.bad.slice(0, 30);
  // d. native-fwd
  const nfr = prep.filter((r) => r.nf && !r.nf.skipped);
  const nf = {
    nets: nfr.length, kvNets: nfr.filter((r) => r.kv).length, mlpNets: nfr.filter((r) => r.kind === 'mlp').length,
    rows: nfr.reduce((a, r) => a + r.nf.rows, 0), diff: nfr.reduce((a, r) => a + r.nf.diff, 0), condRows: nfr.reduce((a, r) => a + (r.nf.condRows || 0), 0),
    condDiff: nfr.reduce((a, r) => a + (r.nf.condDiff || 0), 0), skipped: prep.filter((r) => r.nf && r.nf.skipped).map((r) => ({ file: r.file, why: r.nf.skipped })),
    meanPoolNotSupported: prep.filter((r) => r.nfSkipMeanPool).length, unavailable: (prep.find((r) => r.nfSkipped) || {}).nfSkipped || null,
    netsWithDiff: nfr.filter((r) => r.nf.diff || r.nf.condDiff).map((r) => r.file),
  };
  const res = {
    nets: prep.length, refused, prepErrors: prep.filter((r) => r.error).map((r) => ({ file: r.file, error: r.error })), runExit,
    b: Object.assign(sum, { perVariant }), f: sgError ? { error: sgError } : sg, d: nf, prepSeconds, runSeconds, seconds: Math.round((Date.now() - t0) / 1000),
    positions: require('../wizard/positions.js').get({}).meta.counts,
    tmp: { tasks: tasks.length, inputMB: Math.round(inputBytes / 1048576), peakMB: Math.round(tmpPeak / 1048576) },
  };
  res.pass = res.refused.length === 0 && res.prepErrors.length === 0 && res.runExit === 0 && sum.diff === 0 && sum.traceDiff === 0 && sum.structure === 0 && sum.errors === 0 && sum.modelIdDiff === 0 &&
    sum.traces > 0 && Object.keys(sg).length === 4 && Object.values(sg).every((x) => x.diff === 0 && x.traceDiff === 0 && x.traces > 0) &&
    nf.unavailable === null && nf.diff === 0 && nf.condDiff === 0 && nf.rows > 0; // part d is required (native-fwd must load)
  if (res.pass && !KEEP) fs.rmSync(TMP, { recursive: true, force: true }); // nothing in tmp/t4b is reused by other tests
  PT.writeJson(path.join(__dirname, 'out', 't4b_c_wizard.json'), res);
  console.log(JSON.stringify(Object.assign({}, res, { b: Object.assign({}, sum, { bad: sum.bad.length }), d: Object.assign({}, nf, { skipped: nf.skipped.length }) })));
  process.exitCode = res.pass ? 0 : 1;
}

if (args.includes('--worker')) worker(Number(arg('--worker')), Number(arg('--of')), arg('--jobs'), Number(arg('--plays-per-n', 600)), Number(arg('--trace-decisions', 12)));
else main().catch((e) => { console.error(e); process.exitCode = 1; });
