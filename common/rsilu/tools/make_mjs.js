// Generates the ES modules js/rsilu.mjs and js/qsilu.mjs from js/rsilu.js and js/qsilu.js (CommonJS + browser global), so both
// forms carry the same code.
// usage: node tools/make_mjs.js          (writes js/rsilu.mjs and js/qsilu.mjs)
//        node tools/make_mjs.js --check  (exit 1 if either .mjs is not up to date)
'use strict';
const fs = require('fs'), path = require('path');
const dir = path.join(__dirname, '..', 'js');
const MODS = [
  { base: 'rsilu', global: 'RSiLU', first: 'rsilu, rsiluF32',
    names: ['rsilu', 'rsiluF32', 'rsiluDeriv', 'rsiluArray', 'rsiluStoreF32', 'rsiluF32Array', 'rswigluGate', 'rswigluGateF32',
      'COEFFS', 'MAX_ABS_ERR', 'MAX_ABS_DERIV_ERR'] },
  { base: 'qsilu', global: 'QSiLU', first: 'qsilu, qsiluF32',
    names: ['qsilu', 'qsiluF32', 'qsiluDeriv', 'qsiluArray', 'qsiluStoreF32', 'qsiluF32Array', 'qswigluGate', 'qswigluGateF32',
      'COEFFS', 'MAX_ABS_ERR', 'MAX_ABS_DERIV_ERR'] },
];

function generate(m) {
  const src = fs.readFileSync(path.join(dir, m.base + '.js'), 'utf8');
  const head = '(function (root) {\n';
  const tail = `  if (typeof module === 'object' && module && module.exports) module.exports = api;\n  else root.${m.global} = api;\n` +
    "})(typeof globalThis !== 'undefined' ? globalThis : this);\n";
  const i = src.indexOf(head), j = src.indexOf(tail);
  if (i < 0 || j < 0 || src.slice(j + tail.length).trim() !== '') throw new Error(`${m.base}.js layout changed; update tools/make_mjs.js`);
  const re = new RegExp(`^// ${m.base}\\.js — `);
  if (!re.test(src)) throw new Error(`${m.base}.js: first line must start with "// ${m.base}.js — "`);
  return `// GENERATED from ${m.base}.js by tools/make_mjs.js; do not edit. ES module: import R from './${m.base}.mjs' or\n` +
    `// import { ${m.first}, ... } from './${m.base}.mjs'. Same functions and results as ${m.base}.js.\n` +
    src.slice(0, i).replace(re, `// ${m.base}.js (as ESM) — `) +
    'const api = (function () {\n' + src.slice(i + head.length, j) + '  return api;\n})();\n' +
    'export default api;\n' + `export const { ${m.names.join(', ')} } = api;\n`;
}

const check = process.argv.includes('--check');
let ok = true;
for (const m of MODS) {
  const out = generate(m), dst = path.join(dir, m.base + '.mjs');
  if (check) {
    const same = fs.existsSync(dst) && fs.readFileSync(dst, 'utf8') === out;
    console.log(same ? `${m.base}.mjs up to date` : `${m.base}.mjs OUT OF DATE (run node tools/make_mjs.js)`);
    ok = ok && same;
  } else {
    fs.writeFileSync(dst, out);
    console.log('wrote', dst);
  }
}
if (check) process.exit(ok ? 0 : 1);
