// Embed common/spec/schema.json into js/tfm.js (between the GENERATED SCHEMA markers). `node tools/embed-schema.js --check` only checks.
'use strict';
const fs = require('fs');
const path = require('path');
const ROOT = path.resolve(__dirname, '..');
const JS = path.join(ROOT, 'js/tfm.js');
const schema = JSON.parse(fs.readFileSync(path.join(ROOT, '../common/spec/schema.json'), 'utf8'));
const src = fs.readFileSync(JS, 'utf8');
const A = '  // BEGIN GENERATED SCHEMA (tools/embed-schema.js from ../../common/spec/schema.json) -- do not edit by hand\n';
const B = '  // END GENERATED SCHEMA\n';
const a = src.indexOf(A), b = src.indexOf(B);
if (a < 0 || b < a || src.indexOf(A, a + 1) >= 0) throw new Error('markers not found exactly once');
const body = '  const SCHEMA = ' + JSON.stringify(schema) + ';\n';
const out = src.slice(0, a + A.length) + body + src.slice(b);
if (process.argv.includes('--check')) {
  const cur = src.slice(a + A.length, b);
  const m = /^  const SCHEMA = (.*);\n$/s.exec(cur);
  const same = m && JSON.stringify(JSON.parse(m[1])) === JSON.stringify(schema);
  console.log(JSON.stringify({ embeddedSchemaEqual: !!same }));
  process.exit(same ? 0 : 1);
}
if (out !== src) fs.writeFileSync(JS, out);
console.log('embedded schema (' + body.length + ' chars)');
