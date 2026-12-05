// Generate c/nnx_schema.h (the field tables of common/spec/schema.json as static C data) for the C validator, so the C side walks the
// same tables in the same order as train/python/nnx_tfm/spec.py and js/tfm.js (DESIGN.md §2.1, §2.5).
// `node tools/embed-schema-c.js --check` only checks that c/nnx_schema.h is up to date (exit 1 if not).
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const ROOT = path.resolve(__dirname, '..');
const SRC = path.join(ROOT, '../common/spec/schema.json');
const OUT = path.join(ROOT, 'c/nnx_schema.h');
const raw = fs.readFileSync(SRC);
const S = JSON.parse(raw.toString('utf8'));

const CODES = { E_FORMAT: 'NNX_E_FORMAT', E_VERSION: 'NNX_E_VERSION', E_SCHEMA: 'NNX_E_SCHEMA', E_VALUE: 'NNX_E_VALUE', E_SHAPE: 'NNX_E_SHAPE',
  E_CHECKSUM: 'NNX_E_CHECKSUM', E_NONFINITE: 'NNX_E_NONFINITE', E_UNSUPPORTED: 'NNX_E_UNSUPPORTED' };
const TYPES = { int: 'NNX_ST_INT', number: 'NNX_ST_NUMBER', bool: 'NNX_ST_BOOL', string: 'NNX_ST_STRING', array: 'NNX_ST_ARRAY', intpair: 'NNX_ST_INTPAIR',
  object: 'NNX_ST_OBJECT', any: 'NNX_ST_ANY' };
const PATS = { name: 'NNX_PAT_NAME', sha256: 'NNX_PAT_SHA256', file: 'NNX_PAT_FILE', base64: 'NNX_PAT_BASE64' };
const COMPUTED = { 'd/heads': 'NNX_CD_HEADDIM', ffnHidden: 'NNX_CD_FFNHIDDEN' };
// the patterns the C code implements by hand (c/nnx_spec.c); a change in schema.json must be mirrored there
const KNOWN_PATTERNS = { name: '^[A-Za-z][A-Za-z0-9_]{0,63}$', sha256: '^[0-9a-f]{64}$', file: '^(?!.*\\.\\.)[A-Za-z0-9._+=@,~-]{1,255}$', base64: '^[A-Za-z0-9+/]*={0,2}$' };
for (const [k, v] of Object.entries(S.patterns)) if (KNOWN_PATTERNS[k] !== v) throw new Error(`pattern ${k} changed (${v}): update c/nnx_spec.c and this table`);
// 1.5.0: norm.bias, whose default depends on norm.kind (defaultByKind) and whose value false is refused for layernorm
// (unsupportedByKind): c/nnx_spec.c finish_tfm step 15 implements exactly this table; anything else is refused here
const NORMF = S.tfm.fields.find((f) => f.key === 'norm');
const NK = NORMF.fields.find((f) => f.key === 'kind'), NB = NORMF.fields.find((f) => f.key === 'bias');
if (JSON.stringify(NK.enum) !== '["layernorm","rmsnorm"]' || NK.unsupported)
  throw new Error('norm.kind changed: update c/nnx_spec.c (NNX_NORM_*)');
if (!NB || NB.type !== 'bool' || NB.default !== undefined ||
    JSON.stringify(Object.keys(NB.defaultByKind)) !== JSON.stringify(NK.enum) ||
    !Object.values(NB.defaultByKind).every((v) => typeof v === 'boolean') ||
    !Object.entries(NB.unsupportedByKind || {}).every(([k, v]) => NK.enum.includes(k) && JSON.stringify(v) === '[false]'))
  throw new Error('norm.bias changed: update c/nnx_spec.c step 15 and this generator');
{ // no other field anywhere carries defaultByKind / unsupportedByKind (the C side implements them for norm.bias only)
  const seen = [];
  const walk = (v) => {
    if (Array.isArray(v)) { v.forEach(walk); return; }
    if (!v || typeof v !== 'object') return;
    if (v.defaultByKind !== undefined || v.unsupportedByKind !== undefined) seen.push(v);
    for (const x of Object.values(v)) walk(x);
  };
  walk(S);
  if (seen.length !== 1 || seen[0] !== NB) throw new Error('defaultByKind / unsupportedByKind outside norm.bias: update c/nnx_spec.c and this generator');
}

// exact C literal of a double (hex float)
function dlit(v) {
  if (!Number.isFinite(v)) throw new Error('non-finite in schema');
  if (Number.isInteger(v) && Math.abs(v) < 2 ** 53) return v.toFixed(1);
  const dv = new DataView(new ArrayBuffer(8));
  dv.setFloat64(0, v);
  const hi = dv.getUint32(0), lo = dv.getUint32(4);
  const sign = hi >>> 31 ? '-' : '';
  const e = (hi >>> 20) & 0x7ff;
  const mant = ((BigInt(hi & 0xfffff) << 32n) | BigInt(lo)).toString(16).padStart(13, '0');
  if (e === 0) return `${sign}0x0.${mant}p-1022`;
  return `${sign}0x1.${mant}p${e - 1023}`;
}
const cstr = (s) => JSON.stringify(s); // the schema's strings are ASCII
function resolve(f) {
  if (!f.ref) return f;
  const base = S.defs[f.ref];
  const out = Object.assign({}, base);
  for (const k of Object.keys(f)) if (k !== 'ref') out[k] = f[k];
  out.type = base.type;
  return out;
}

const lines = [];
let uid = 0;
function emitType(t, hint) {
  const name = `nnx_s_${hint}_${uid++}`;
  let items = 'NULL', fields = 'NULL', nf = 0, reserved = 'NULL', nres = 0, senum = 'NULL', nsenum = 0, ienum = 'NULL', nienum = 0, unsup = 'NULL', nunsup = 0;
  if (t.type === 'array') items = '&' + emitType(resolve(t.items), hint + '_it');
  if (t.type === 'object' && !t.open) {
    const fl = [];
    for (const f of t.fields) {
      const rf = resolve(f);
      const tn = emitType(rf, f.key);
      let def = 'NNX_DEF_NONE', db = 0, ds = 'NULL', dn = '0.0';
      if (f.default !== undefined) {
        if (typeof f.default === 'boolean') { def = 'NNX_DEF_BOOL'; db = f.default ? 1 : 0; }
        else if (typeof f.default === 'string') { def = 'NNX_DEF_STR'; ds = cstr(f.default); }
        else if (typeof f.default === 'number') { def = 'NNX_DEF_NUM'; dn = dlit(f.default); }
        else if (f.default && typeof f.default === 'object' && !Array.isArray(f.default) && Object.keys(f.default).length === 0) def = 'NNX_DEF_OBJ';
        else throw new Error('unsupported default for ' + f.key);
      }
      const cd = f.computedDefault ? COMPUTED[f.computedDefault] : 'NNX_CD_NONE';
      if (!cd) throw new Error('unknown computedDefault ' + f.computedDefault);
      fl.push(`  {${cstr(f.key)}, ${f.required ? 1 : 0}, &${tn}, ${def}, ${db}, ${ds}, ${dn}, ${cd}}`);
    }
    fields = name + '_fields';
    nf = fl.length;
    lines.push(`static const nnx_sfield ${fields}[${nf}] = {\n${fl.join(',\n')}\n};`);
    if (t.reserved && t.reserved.length) {
      reserved = name + '_reserved';
      nres = t.reserved.length;
      lines.push(`static const char *const ${reserved}[${nres}] = {${t.reserved.map(cstr).join(', ')}};`);
    }
  }
  if (t.enum) {
    if (t.type === 'string') { senum = name + '_senum'; nsenum = t.enum.length; lines.push(`static const char *const ${senum}[${nsenum}] = {${t.enum.map(cstr).join(', ')}};`); }
    else if (t.type === 'int') { ienum = name + '_ienum'; nienum = t.enum.length; lines.push(`static const double ${ienum}[${nienum}] = {${t.enum.map(dlit).join(', ')}};`); }
    else throw new Error('enum on ' + t.type);
  }
  if (t.unsupported && t.unsupported.length) { unsup = name + '_unsup'; nunsup = t.unsupported.length; lines.push(`static const char *const ${unsup}[${nunsup}] = {${t.unsupported.map(cstr).join(', ')}};`); }
  const ty = TYPES[t.type];
  if (!ty) throw new Error('unknown type ' + t.type);
  const pat = t.pattern ? PATS[t.pattern] : 'NNX_PAT_NONE';
  if (!pat) throw new Error('unknown pattern ' + t.pattern);
  const other = t.otherwise ? CODES[t.otherwise] : 'NNX_E_VALUE';
  if (!other) throw new Error('unknown code ' + t.otherwise);
  const hasMin = t.min !== undefined, hasMax = t.max !== undefined, hasMinI = t.minItems !== undefined, hasMaxI = t.maxItems !== undefined;
  lines.push(`static const nnx_stype ${name} = {${ty}, ${pat}, ${hasMin ? 1 : 0}, ${hasMax ? 1 : 0}, ${hasMin ? dlit(t.min) : '0.0'}, ${hasMax ? dlit(t.max) : '0.0'}, ` +
    `${nsenum}, ${senum}, ${nienum}, ${ienum}, ${other}, ${nunsup}, ${unsup}, ${t.positive ? 1 : 0}, ` +
    `${hasMinI ? 1 : 0}, ${hasMaxI ? 1 : 0}, ${hasMinI ? dlit(t.minItems) : '0.0'}, ${hasMaxI ? dlit(t.maxItems) : '0.0'}, ${items}, ${nf}, ${fields}, ${nres}, ${reserved}, ${t.open ? 1 : 0}};`);
  return name;
}
const tfm = emitType(S.tfm, 'tfm');
const mlp = emitType(S.mlp, 'mlp');
const L = S.limits;
const sha = crypto.createHash('sha256').update(raw).digest('hex');
const text = `/* nnx_schema.h -- GENERATED by tools/embed-schema-c.js from common/spec/schema.json (sha256 ${sha}). Do not edit by hand.
 * The field tables of DESIGN.md §2.2 / §2.3 for the C validator (c/nnx_spec.c), walked in the same order as the Python and JS
 * validators. Types: c/nnx_internal.h. */
#ifndef NNX_SCHEMA_H
#define NNX_SCHEMA_H
#define NNX_SCHEMA_SHA256 ${cstr(sha)}
#define NNX_SCHEMA_FORMAT ${cstr(S.format)}
#define NNX_SCHEMA_VERSION ${S.version}
#define NNX_LIM_JSON_BYTES ${L.jsonBytes}ull
#define NNX_LIM_JSON_DEPTH ${L.jsonDepth}
#define NNX_LIM_PARAMS ${L.params}ull
#define NNX_LIM_CACHE_BYTES ${L.cacheBytes}ull
#define NNX_LIM_BASE64_BYTES ${L.base64Bytes}ull
#define NNX_LIM_HEADS_TIMES_HEADDIM ${L.headsTimesHeadDim}
#define NNX_NORM_BIAS_DEFAULT_LAYERNORM ${+NB.defaultByKind.layernorm}
#define NNX_NORM_BIAS_DEFAULT_RMSNORM ${+NB.defaultByKind.rmsnorm}
#define NNX_NORM_BIAS_OFF_REFUSED_LAYERNORM ${(NB.unsupportedByKind || {}).layernorm ? 1 : 0}
#define NNX_NORM_BIAS_OFF_REFUSED_RMSNORM ${(NB.unsupportedByKind || {}).rmsnorm ? 1 : 0}
${lines.join('\n')}
static const nnx_stype *const nnx_schema_tfm = &${tfm};
static const nnx_stype *const nnx_schema_mlp = &${mlp};
#endif /* NNX_SCHEMA_H */
`;
if (process.argv.includes('--check')) {
  const same = fs.existsSync(OUT) && fs.readFileSync(OUT, 'utf8') === text;
  console.log(JSON.stringify({ cSchemaUpToDate: same }));
  process.exit(same ? 0 : 1);
}
fs.writeFileSync(OUT, text);
console.log(JSON.stringify({ wrote: path.relative(ROOT, OUT), types: uid, bytes: text.length }));
