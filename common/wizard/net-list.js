// The Wizard net files the tests convert and check (DESIGN.md §8 T4). Read-only.
//   list(root) -> [{ file (relative to the Wizard root), group }]
// group: 'regress' = what runs/native-fwd/tests/regress-nets.js checks (rosters calib3 / calib4, tfm-gen prep specs, online specs,
// src/*net*.js, nets/, several transformer net dirs, J3 nets-js); 'extra' = run2 snapshots (latest per lane and the test page's),
// optB h2 / h4, the SwiGLU A/B nets, the rational-gate A/B nets RT02 (-> qswiglu) and RT25 (-> rswiglu) (RT13 has no tfm kind).
//   absentFolders(root) -> the folders named below that do not exist under root (relative, sorted); list() skips them
//   absentFiles(root)   -> the same for the files named one by one (the two rosters and the eight named nets)
'use strict';
const fs = require('fs');
const path = require('path');

// the folders whose .js net files are all listed
const JS_DIRS = ['nets', 'runs/tfm-gen/nets', 'runs/v5-fill3/nets', 'runs/v5-tfm-full/bid/nets', 'runs/v5-tfm-full/bid2/nets', 'runs/v5-tfm-full/kv/nets',
  'runs/v5-tfm-full/nextjs/nets', 'runs/v5-tfm-full/bid5gap/nets', 'runs/v5-tfm-full/bid5gap/js-dev/tests/nets', 'runs/v5-tfm-full/playgap/js-dev/tests/nets',
  'runs/v5-tfm-full/playgap/nets-js', 'runs/v5-tfm-full/j3/nets-js'];
const FOLDERS = ['runs/tfm-gen/prep', 'runs/tfm-online/dev/specs', 'src', ...JS_DIRS, 'runs/tfm-online/run2/lanes'];
const absentFolders = (root) => FOLDERS.filter((d) => !fs.existsSync(path.join(root, d))).sort();
const ROSTERS = ['runs/v5-calib4/inputs/roster-calib4.json', 'runs/v5-calib3/inputs/roster-calib3.json'];
const NAMED = ['runs/tfm-online/run1/snapshots/v19/play.js', 'runs/tfm-online/run1/snapshots/v19/bid.js',
  'runs/v5-tfm-full/optB/nets/tfm-optB-optB-L3-h2.json', 'runs/v5-tfm-full/optB/nets/tfm-optB-optB-L3-h4.json',
  'runs/v5-tfm-full/swiglu/nets/tfm-bid4-SG-bid.json', 'runs/v5-tfm-full/swiglu/nets/tfm-optB-SG-play.json',
  'runs/v5-tfm-full/ratglu02/nets/tfm-optB-RT02-play.json', 'runs/v5-tfm-full/ratglu/nets/tfm-optB-RT25-play.json'];
const absentFiles = (root) => [...ROSTERS, ...NAMED].filter((f) => !fs.existsSync(path.join(root, f))).sort();

function list(root) {
  const files = new Map();
  const add = (f, group) => { if (!files.has(f)) files.set(f, group); };
  const walk = (s) => { if (!s) return; for (const f of Object.values(s.nets || {})) add(f, 'regress'); if (s.bidBy) walk(s.bidBy); };
  const J = (f) => JSON.parse(fs.readFileSync(path.join(root, f), 'utf8'));
  for (const r of ROSTERS) {
    if (!fs.existsSync(path.join(root, r))) continue;
    for (const e of Object.values(J(r))) for (const s of Object.values(e)) walk(s);
  }
  const prep = path.join(root, 'runs/tfm-gen/prep');
  if (fs.existsSync(prep)) for (const d of fs.readdirSync(prep)) {
    const sd = path.join(prep, d, 'specs');
    if (fs.existsSync(sd)) for (const f of fs.readdirSync(sd)) walk(JSON.parse(fs.readFileSync(path.join(sd, f), 'utf8')));
  }
  const os = path.join(root, 'runs/tfm-online/dev/specs');
  if (fs.existsSync(os)) for (const d of fs.readdirSync(os)) for (const f of fs.readdirSync(path.join(os, d))) if (f.endsWith('.json')) walk(JSON.parse(fs.readFileSync(path.join(os, d, f), 'utf8')));
  const dirJs = (d, re) => (fs.existsSync(path.join(root, d)) ? fs.readdirSync(path.join(root, d)).filter((f) => f.endsWith('.js') && (!re || re.test(f))).sort().map((f) => d + '/' + f) : []);
  for (const f of dirJs('src', /net/)) add(f, 'regress');
  for (const d of JS_DIRS) for (const f of dirJs(d)) add(f, 'regress');
  // run2 / run1 snapshots: latest per lane + the ones the test page uses
  const lanes = path.join(root, 'runs/tfm-online/run2/lanes');
  const vnum = (s) => Number(String(s).replace(/^v/, ''));
  if (fs.existsSync(lanes)) for (const lane of fs.readdirSync(lanes).sort()) {
    const sd = path.join(lanes, lane, 'snapshots');
    if (!fs.existsSync(sd)) continue;
    const vs = fs.readdirSync(sd).filter((v) => /^v\d+$/.test(v) && fs.existsSync(path.join(sd, v, 'play.js'))).sort((a, b) => vnum(a) - vnum(b));
    const want = new Set(vs.slice(-1));
    for (const v of { '3p': ['v42'], '4p': ['v27'], '5p': ['v26'] }[lane] || []) if (vs.includes(v)) want.add(v);
    for (const v of want) for (const f of ['play.js', 'bid.js']) if (fs.existsSync(path.join(sd, v, f))) add(`runs/tfm-online/run2/lanes/${lane}/snapshots/${v}/${f}`, 'extra');
  }
  for (const f of NAMED) if (fs.existsSync(path.join(root, f))) add(f, 'extra');
  return [...files].map(([file, group]) => ({ file, group }));
}

module.exports = { list, absentFolders, absentFiles };

if (require.main === module) {
  const { wizardRoot } = require('./ai-ref.js');
  const L = list(wizardRoot());
  console.log(JSON.stringify({ n: L.length, regress: L.filter((x) => x.group === 'regress').length, extra: L.filter((x) => x.group === 'extra').map((x) => x.file) }, null, 1));
}
