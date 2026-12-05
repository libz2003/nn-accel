# consts.py -- load the rtanh constants (P, Q coefficients and the threshold c) as EXACT values for the proofs.
#
# Default source: ../rtanh.json relative to this folder (the library's constant record). Any proof script takes
# --consts FILE to read another file, e.g. the prototype record tanhx.json (layout {"variants": [{"id": "b1", ...}]}).
# Every coefficient is read from its hex form when the record has one ("0x1.xxxp+e" hexfloat or 16 hex digits of the
# bits) and from the decimal form otherwise; when both are present they must be the same double, or loading fails.
# Checks: 10 P and 11 Q coefficients, all positive, P(0) = Q(0) = 1, c = 19.0625 (a double).
# The 22 doubles are printed as hexfloats with a sha256 over their 8-byte big-endian bit patterns (p0..p9, q0..q10, c),
# and compared with the frozen B1 definition (FROZEN_SHA256 below); the proofs' stated numbers belong to that definition.
import json, os, struct, hashlib
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, '..', 'rtanh.json')
# sha256 of the frozen B1 constants (the prototype tanhx.json "b1": p_hex, q_hex, c = 19.0625), computed by this file's
# const_sha256 from that record on 2026-11-26.
FROZEN_SHA256 = '38c664f43c5caede67c643f7a7000e81351221b7a32f2061a5f30494a1b36770'


def _to_double(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        t = v.strip()
        if t.lower().startswith(('0x', '-0x')) and 'p' in t.lower():
            return float.fromhex(t)
        h = t.lower()[2:] if t.lower().startswith('0x') else t.lower()
        if len(h) == 16 and all(ch in '0123456789abcdef' for ch in h):
            return struct.unpack('>d', bytes.fromhex(h))[0]
        return float(t)
    raise ValueError('not a number: %r' % (v,))


def _bits(d):
    return struct.pack('>d', d).hex()


def _pick(reps, name):
    """reps: list of (key, list) -> one list of doubles; every representation must agree bit for bit"""
    out = None
    for key, lst in reps:
        vals = [_to_double(v) for v in lst]
        if out is None:
            out = (key, vals)
        elif [_bits(a) for a in vals] != [_bits(a) for a in out[1]]:
            raise ValueError('%s: representations %s and %s differ' % (name, out[0], key))
    if out is None:
        raise ValueError('%s: no coefficient list found' % name)
    return out[1]


def _find_pq_dict(d):
    if isinstance(d, dict):
        if isinstance(d.get('p'), list) and isinstance(d.get('q'), list):
            return d
        for v in d.values():
            r = _find_pq_dict(v)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = _find_pq_dict(v)
            if r is not None:
                return r
    return None


def load(path=None, variant='b1'):
    path = os.path.abspath(path or DEFAULT)
    with open(path) as f:
        raw = json.load(f)
    if isinstance(raw, dict) and isinstance(raw.get('variants'), list):  # prototype record tanhx.json
        rec = [v for v in raw['variants'] if v.get('id') == variant][0]
    else:
        rec = _find_pq_dict(raw)
        if rec is None:
            raise ValueError('%s: no object with "p" and "q" lists (top-level keys: %s)' % (path, list(raw)))
    reps = lambda base: [(k, rec[k]) for k in (base + '_hexfloat', base + '_hex', base + '_bits', base)
                         if isinstance(rec.get(k), list)]
    p = _pick(reps('p'), 'p')
    q = _pick(reps('q'), 'q')
    cands = [(k, rec[k]) for k in ('c_hexfloat', 'c_hex', 'c_bits', 'c') if k in rec and not isinstance(rec[k], (list, dict))]
    if not cands and isinstance(raw, dict):
        cands = [(k, raw[k]) for k in ('c_hexfloat', 'c_hex', 'c_bits', 'c') if k in raw and not isinstance(raw[k], (list, dict))]
    cs = {_bits(_to_double(v)) for _, v in cands}
    if len(cs) != 1:
        raise ValueError('c: none or inconsistent representations: %r' % (cands,))
    c = _to_double(cands[0][1])
    assert len(p) == 10 and len(q) == 11, 'expected P of degree 9 and Q of degree 10 in s'
    assert p[0] == 1.0 and q[0] == 1.0, 'P(0) = Q(0) = 1 required'
    assert all(a > 0 for a in p + q), 'all coefficients must be positive (the proofs use it)'
    assert c == 19.0625, 'c = 19.0625 expected'
    return {'path': path, 'p': p, 'q': q, 'c': c,
            'P': [Fraction(a) for a in p], 'Q': [Fraction(a) for a in q], 'C': Fraction(c)}


def const_sha256(K):
    h = hashlib.sha256()
    for a in K['p'] + K['q'] + [K['c']]:
        h.update(struct.pack('>d', a))
    return h.hexdigest()


def describe(K):
    """lines for the record: the constants as hexfloats and their digest"""
    sha = const_sha256(K)
    lib = os.path.abspath(os.path.join(HERE, '..'))
    # the library's own record is named relative to the library folder (no machine path in an output that may be shipped)
    shown = os.path.relpath(K['path'], lib) if os.path.commonpath([K['path'], lib]) == lib else K['path']
    return {'consts_file': shown, 'p_hex': [a.hex() for a in K['p']], 'q_hex': [a.hex() for a in K['q']],
            'c_hex': K['c'].hex(), 'consts_sha256': sha, 'equals_frozen_b1': sha == FROZEN_SHA256}


def dec_up(fr, sig=4):
    """a decimal string with sig significant digits that is >= the positive rational fr (exact)"""
    fr = Fraction(fr)
    assert fr > 0
    e = 0
    while Fraction(10) ** e > fr:
        e -= 1
    while Fraction(10) ** (e + 1) <= fr:
        e += 1
    scale = Fraction(10) ** (e - sig + 1)
    m = -((-fr) // scale)          # ceil
    if m >= 10 ** sig:
        m //= 10; e += 1
        scale = Fraction(10) ** (e - sig + 1)
        m = -((-fr) // scale)
    ds = str(int(m))
    out = '%s.%se%d' % (ds[0], ds[1:], e) if sig > 1 else '%se%d' % (ds, e)
    assert Fraction(out) >= fr
    return out


def cli_path(argv):
    """--consts FILE from an argv list (returns (path or None, remaining argv))"""
    out, path, i = [], None, 0
    while i < len(argv):
        if argv[i] == '--consts':
            path = argv[i + 1]; i += 2
        else:
            out.append(argv[i]); i += 1
    return path, out


if __name__ == '__main__':
    import sys
    pth, _ = cli_path(sys.argv[1:])
    print(json.dumps(describe(load(pth)), indent=1))
