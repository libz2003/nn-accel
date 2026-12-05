// Generates the ES module js/rtanh.mjs from js/rtanh.js (CommonJS + browser global), so both forms carry the same code
// (the same generator as common/rsilu/tools/make_mjs.js, for this library's one module).
// usage: node tools/make_mjs.js          (writes js/rtanh.mjs)
//        node tools/make_mjs.js --check  (exit 1 if rtanh.mjs is not up to date)
'use strict';
const fs = require('fs'), path = require('path');
const dir = path.join(__dirname, '..', 'js');
const MODS = [
  { base: 'rtanh', global: 'RTanh', first: 'rtanh, rtanhArray',
    names: ['rtanh', 'rtanhArray', 'rtanhStoreF32', 'COEFFS'] },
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
