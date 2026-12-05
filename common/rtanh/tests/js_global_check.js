// RTanh, the other JS load paths: (1) js/rtanh.js as a plain browser script (no `module`) -> globalThis.RTanh; (2) js/rtanh.mjs as an
// ES module (default and named exports), also from a "type": "module" package; (3) rtanh.mjs up to date (tools/make_mjs.js --check).
// All must equal the CommonJS export (same keys; Object.is on 8,001 inputs and the specials). Writes tests/out/js_global.json.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), cp = require('child_process'), url = require('url');
const JS = path.join(__dirname, '..', 'js');
const src = fs.readFileSync(path.join(JS, 'rtanh.js'), 'utf8');
const ctx = vm.createContext({ Math, Float32Array, Float64Array });
vm.runInContext(src, ctx);
const G = ctx.RTanh, M = require(path.join(JS, 'rtanh.js'));
const SPEC = [0, -0, Infinity, -Infinity, NaN, 5e-324, -5e-324, 19.0625, -19.0625, 19.062500000000004, 1e300, -1e-300];
function same(A) {
  if (typeof A !== 'object' || !A) return false;
  for (let i = -4000; i <= 4000; i++) {
    const x = i * 0.00573;
    if (!Object.is(A.rtanh(x), M.rtanh(x))) return false;
  }
  for (const x of SPEC) if (!Object.is(A.rtanh(x), M.rtanh(x))) return false;
  const xs = Float64Array.from({ length: 37 }, (_, i) => (i - 18) * 1.1);
  const a = A.rtanhArray(xs), b = M.rtanhArray(xs), fa = A.rtanhStoreF32(xs), fb = M.rtanhStoreF32(xs);
  for (let i = 0; i < xs.length; i++) if (!Object.is(a[i], b[i]) || !Object.is(fa[i], fb[i])) return false;
  return Object.keys(A).sort().join() === Object.keys(M).sort().join();
}
(async () => {
  const E = await import(url.pathToFileURL(path.join(JS, 'rtanh.mjs')).href);
  const esmDefault = same(E.default);
  const esmNamed = same(E) || (E.rtanh === E.default.rtanh && E.rtanhStoreF32 === E.default.rtanhStoreF32 && E.COEFFS === E.default.COEFFS);
  const upToDate = cp.spawnSync(process.execPath, [path.join(__dirname, '..', 'tools', 'make_mjs.js'), '--check']).status === 0;
  // a "type": "module" project that copies rtanh.mjs and imports it (tests/build/esm-project, overwritten on every run)
  const d = path.join(__dirname, 'build', 'esm-project');
  fs.mkdirSync(d, { recursive: true });
  fs.writeFileSync(path.join(d, 'package.json'), '{"type": "module"}\n');
  fs.copyFileSync(path.join(JS, 'rtanh.mjs'), path.join(d, 'rtanh.mjs'));
  fs.writeFileSync(path.join(d, 'main.js'), "import R from './rtanh.mjs';\nimport { rtanh } from './rtanh.mjs';\n" +
    'console.log(String(R.rtanh(1.5) === rtanh(1.5) && Object.is(rtanh(-0), -0) && rtanh(Infinity) === 1));\n');
  const r = cp.spawnSync(process.execPath, [path.join(d, 'main.js')], { encoding: 'utf8' });
  const esmProject = r.status === 0 && r.stdout.trim() === 'true' && M.rtanh(1.5) === E.rtanh(1.5);
  const out = { global_script: same(G), esm_default: esmDefault, esm_named: esmNamed, mjs_up_to_date: upToDate, esm_type_module_project: esmProject,
    rtanh_minus0: Object.is(M.rtanh(-0), -0), rtanh_nan: Number.isNaN(M.rtanh(NaN)), rtanh_inf: M.rtanh(Infinity) === 1 && M.rtanh(-Infinity) === -1,
    rtanh_min_subnormal: M.rtanh(5e-324) === 5e-324 };
  out.passed = out.global_script && esmDefault && esmNamed && upToDate && esmProject && out.rtanh_minus0 && out.rtanh_nan && out.rtanh_inf &&
    out.rtanh_min_subnormal;
  fs.mkdirSync(path.join(__dirname, 'out'), { recursive: true });
  fs.writeFileSync(path.join(__dirname, 'out', 'js_global.json'), JSON.stringify(out, null, 1));
  console.log('js_global:', JSON.stringify(out));
  process.exitCode = out.passed ? 0 : 1;
})();
