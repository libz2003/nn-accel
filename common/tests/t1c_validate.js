// T1, three sides (DESIGN.md §8 T1, review F5 / F9): C (infer/tests/build/neon/nnx_test t1), JS (infer/js/tfm.js) and Python
// (train/python/nnx_tfm) read every case of tests/cases/ and must agree with each other and with the expected result: accept / reject,
// error code; for valid cases the canonical config compared by value (numbers by bit pattern: NNX.valueDump of the C canonical
// JSON text, which C writes with numbers that round-trip) and the modelId. Error paths: reported (not required).
// F9: the C run is repeated under setlocale(LC_ALL, "de_DE.UTF-8") (decimal comma) and must give the same results.
// Also: infer/c/nnx_schema.h, infer/c/nnx_golden.h and infer/c/nnx_probe.h are up to date. Usage: PY=python3 node tests/t1c_validate.js -> tests/out/t1c_validate.json
'use strict';
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const NNX = require('../../infer/js/tfm.js');
const PT = require('./lib/portable.js');

const ROOT = path.resolve(__dirname, '..');
const CASES = path.join(__dirname, 'cases');
const PY = process.env.PY || 'python3';
const idx = JSON.parse(fs.readFileSync(path.join(CASES, 'index.json'), 'utf8'));
const drv = path.join(ROOT, '../infer/tests/build/neon/nnx_test');
if (!fs.existsSync(drv)) cp.execFileSync('bash', [path.join(__dirname, '../../infer/tests/c/build.sh'), 'neon']);

const runC = (loc) => {
  const out = cp.execFileSync(drv, ['t1', CASES].concat(loc ? [loc] : []), { encoding: 'utf8', maxBuffer: 1 << 30 });
  return new Map(JSON.parse(out).map((r) => [r.id, r]));
};
const C = runC(null), CL = runC('de_DE.UTF-8');
const localeProbe = { default: C.get('__locale').probe, de_DE: CL.get('__locale').probe };
const js = new Map();
for (const c of idx) {
  try {
    const m = NNX.loadFile(path.join(CASES, c.file));
    js.set(c.id, { result: 'ok', dump: NNX.valueDump(m.config), modelId: m.info.modelId });
  } catch (e) {
    js.set(c.id, e instanceof NNX.NnxError ? { result: e.code, path: e.path } : { result: 'IO', message: String(e.message).slice(0, 120) });
  }
}
const pyCode = `
import json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "python"))
from nnx_tfm import io as IO, spec as S
out = {}
for c in json.load(open(os.path.join(sys.argv[2], "index.json"), encoding="utf-8")):
    try:
        cfg, _, info = IO.read_model(os.path.join(sys.argv[2], c["file"]))
        out[c["id"]] = {"result": "ok", "dump": S.value_dump(cfg), "modelId": info["modelId"]}
    except S.NnxError as e:
        out[c["id"]] = {"result": e.code, "path": e.path}
    except OSError as e:
        out[c["id"]] = {"result": "IO"}
print(json.dumps(out))
`;
const pyr = cp.spawnSync(PY, ['-B', '-c', pyCode, path.join(ROOT, '..', 'train'), CASES], { encoding: 'utf8', maxBuffer: 1 << 30, env: Object.assign({}, process.env, { PYTHONDONTWRITEBYTECODE: '1' }) });
const py = pyr.status === 0 ? JSON.parse(pyr.stdout) : null;

const res = { cases: idx.length, mismatches: 0, pathsDifferCvsJs: 0, pathsDifferCvsPy: 0, valid: 0, dumpsEqual: 0, modelIdsEqual: 0, localeSame: 0, bad: [], byExpected: {} };
for (const c of idx) {
  const rc = C.get(c.id), rj = js.get(c.id), rp = py ? py[c.id] : null, rl = CL.get(c.id);
  res.byExpected[c.expect] = (res.byExpected[c.expect] || 0) + 1;
  let ok = rc && rc.result === c.expect && rj.result === c.expect && (!rp || rp.result === c.expect);
  if (ok && c.expect === 'ok') {
    res.valid++;
    const dumpC = NNX.valueDump(JSON.parse(rc.canon));
    const de = dumpC === rj.dump && (!rp || rp.dump === dumpC);
    const me = rc.modelId === rj.modelId && (!rp || rp.modelId === rc.modelId);
    if (de) res.dumpsEqual++;
    if (me) res.modelIdsEqual++;
    ok = de && me;
  }
  if (ok && c.expect !== 'ok') {
    if (rc.path !== rj.path) res.pathsDifferCvsJs++;
    if (rp && rc.path !== rp.path) res.pathsDifferCvsPy++;
  }
  if (rl && JSON.stringify(rl) === JSON.stringify(rc)) res.localeSame++;
  if (!ok) { res.mismatches++; res.bad.push({ id: c.id, what: c.what, expect: c.expect, c: rc && rc.result, js: rj.result, py: rp && rp.result, cPath: rc && rc.path, jsPath: rj.path }); }
}
res.bad = res.bad.slice(0, 40);
res.python = py ? 'ok' : { error: PT.scrub(pyr.stderr || '').slice(-400) };   // scrubbed before the cut (a cut inside a path would hide it)
res.cSchemaUpToDate = cp.spawnSync(process.execPath, [path.join(ROOT, '../infer/tools/embed-schema-c.js'), '--check']).status === 0;
res.cGoldenUpToDate = cp.spawnSync(process.execPath, [path.join(ROOT, '../infer/tools/embed-golden-c.js'), '--check']).status === 0;
res.cProbeUpToDate = cp.spawnSync(process.execPath, [path.join(ROOT, '../infer/tools/make-probe.js'), '--check']).status === 0;
res.localeProbe = localeProbe; // de_DE must print 1.5 as "1,5" (the locale really was active)
res.pass = res.mismatches === 0 && py !== null && res.localeSame === idx.length && localeProbe.default === '1.5' && localeProbe.de_DE === '1,5' && res.valid >= 40 && res.dumpsEqual === res.valid && res.modelIdsEqual === res.valid &&
  res.cSchemaUpToDate && res.cGoldenUpToDate && res.cProbeUpToDate;
fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
PT.writeJson(path.join(__dirname, 'out', 't1c_validate.json'), res);   // res.python.error (a Python traceback) can hold paths: scrubbed
console.log(JSON.stringify(Object.assign({}, res, { bad: res.bad.slice(0, 8) })));
process.exitCode = res.pass ? 0 : 1;
