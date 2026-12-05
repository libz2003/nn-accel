// The other JS load paths: (1) js/rsilu.js as a plain browser script (no `module`) -> globalThis.RSiLU; (2) js/rsilu.mjs as
// an ES module (default and named exports), also from a "type": "module" package. All must equal the CommonJS export.
// Writes tests/out/js_global.json. Exit status: 0 only if passed, 1 otherwise.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), cp = require('child_process'), url = require('url');
const JS = path.join(__dirname, '..', 'js');
const src = fs.readFileSync(path.join(JS, 'rsilu.js'), 'utf8');
const ctx = vm.createContext({ Math, Float32Array, Float64Array });
vm.runInContext(src, ctx);
const G = ctx.RSiLU, M = require(path.join(JS, 'rsilu.js'));
function same(A) {
  if (typeof A !== 'object' || !A) return false;
  for (let i = -2000; i <= 2000; i++) {
    const x = i * 0.0137;
    if (!(Object.is(A.rsilu(x), M.rsilu(x)) && Object.is(A.rsiluF32(x), M.rsiluF32(x)) && Object.is(A.rsiluDeriv(x), M.rsiluDeriv(x)))) return false;
  }
  return Object.keys(A).sort().join() === Object.keys(M).sort().join();
}
(async () => {
  const E = await import(url.pathToFileURL(path.join(JS, 'rsilu.mjs')).href);
  const esmDefault = same(E.default), esmNamed = same(E) || (E.rsilu === E.default.rsilu && E.rswigluGate === E.default.rswigluGate);
  const upToDate = cp.spawnSync(process.execPath, [path.join(__dirname, '..', 'tools', 'make_mjs.js'), '--check']).status === 0;
  // a "type": "module" project that copies rsilu.mjs and imports it
  const d = path.join(__dirname, 'build', 'esm-project');
  fs.mkdirSync(d, { recursive: true });
  fs.writeFileSync(path.join(d, 'package.json'), '{"type": "module"}\n');
  fs.copyFileSync(path.join(JS, 'rsilu.mjs'), path.join(d, 'rsilu.mjs'));
  fs.writeFileSync(path.join(d, 'main.js'), "import R from './rsilu.mjs';\nimport { rsilu } from './rsilu.mjs';\nconsole.log(String(R.rsilu(1.5) === rsilu(1.5) && Object.is(rsilu(-0), -0)));\n");
  const r = cp.spawnSync(process.execPath, [path.join(d, 'main.js')], { encoding: 'utf8' });
  const esmProject = r.status === 0 && r.stdout.trim() === 'true' && M.rsilu(1.5) === E.rsilu(1.5);
  fs.rmSync(d, { recursive: true, force: true });
  const out = { global_script: same(G), esm_default: esmDefault, esm_named: esmNamed, mjs_up_to_date: upToDate, esm_type_module_project: esmProject,
    rsilu_minus0: Object.is(M.rsilu(-0), -0), deriv_at_0: M.rsiluDeriv(0) };
  out.passed = out.global_script && esmDefault && esmNamed && upToDate && esmProject && out.rsilu_minus0 && out.deriv_at_0 === 0.5;
  fs.writeFileSync(path.join(__dirname, 'out', 'js_global.json'), JSON.stringify(out, null, 1));
  console.log('js_global:', JSON.stringify(out));
  process.exitCode = out.passed ? 0 : 1;
})();
