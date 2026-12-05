// QSiLU, the other JS load paths: (1) js/qsilu.js as a plain browser script (no `module`) -> globalThis.QSiLU; (2) js/qsilu.mjs as
// an ES module (default and named exports), also from a "type": "module" package. All must equal the CommonJS export.
// Writes tests/out/q_js_global.json. Exit status: 0 only if passed, 1 otherwise.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), cp = require('child_process'), url = require('url');
const JS = path.join(__dirname, '..', 'js');
const src = fs.readFileSync(path.join(JS, 'qsilu.js'), 'utf8');
const ctx = vm.createContext({ Math, Float32Array, Float64Array });
vm.runInContext(src, ctx);
const G = ctx.QSiLU, M = require(path.join(JS, 'qsilu.js'));
function same(A) {
  if (typeof A !== 'object' || !A) return false;
  for (let i = -2000; i <= 2000; i++) {
    const x = i * 0.0137;
    if (!(Object.is(A.qsilu(x), M.qsilu(x)) && Object.is(A.qsiluF32(x), M.qsiluF32(x)) && Object.is(A.qsiluDeriv(x), M.qsiluDeriv(x)))) return false;
  }
  return Object.keys(A).sort().join() === Object.keys(M).sort().join();
}
(async () => {
  const E = await import(url.pathToFileURL(path.join(JS, 'qsilu.mjs')).href);
  const esmDefault = same(E.default), esmNamed = same(E) || (E.qsilu === E.default.qsilu && E.qswigluGate === E.default.qswigluGate);
  const upToDate = cp.spawnSync(process.execPath, [path.join(__dirname, '..', 'tools', 'make_mjs.js'), '--check']).status === 0;
  // a "type": "module" project that copies qsilu.mjs and imports it (tests/build/esm-project-q, overwritten on every run)
  const d = path.join(__dirname, 'build', 'esm-project-q');
  fs.mkdirSync(d, { recursive: true });
  fs.writeFileSync(path.join(d, 'package.json'), '{"type": "module"}\n');
  fs.copyFileSync(path.join(JS, 'qsilu.mjs'), path.join(d, 'qsilu.mjs'));
  fs.writeFileSync(path.join(d, 'main.js'), "import R from './qsilu.mjs';\nimport { qsilu } from './qsilu.mjs';\nconsole.log(String(R.qsilu(1.5) === qsilu(1.5) && Object.is(qsilu(-0), -0)));\n");
  const r = cp.spawnSync(process.execPath, [path.join(d, 'main.js')], { encoding: 'utf8' });
  const esmProject = r.status === 0 && r.stdout.trim() === 'true' && M.qsilu(1.5) === E.qsilu(1.5);
  const out = { global_script: same(G), esm_default: esmDefault, esm_named: esmNamed, mjs_up_to_date: upToDate, esm_type_module_project: esmProject,
    qsilu_minus0: Object.is(M.qsilu(-0), -0), deriv_at_0: M.qsiluDeriv(0) };
  out.passed = out.global_script && esmDefault && esmNamed && upToDate && esmProject && out.qsilu_minus0 && out.deriv_at_0 === 0.5;
  fs.writeFileSync(path.join(__dirname, 'out', 'q_js_global.json'), JSON.stringify(out, null, 1));
  console.log('q_js_global:', JSON.stringify(out));
  process.exitCode = out.passed ? 0 : 1;
})();
