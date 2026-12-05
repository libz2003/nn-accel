// Real Wizard positions for the net tests (DESIGN.md §8 T4): 3..6-player self-play with fixed seed, as
// runs/native-fwd/tests/regress-nets.js does. Read-only: only the public functions of src/engine.js and src/ai.js
// (features: bidFeatures, trumpFeatures, analyze, dedupe, playContext, playFeatures; moves: decideTrump / decideBid / decidePlay
// of the MLP 'hard' AI with src/playnet.js + src/bidnet-rl.js).
//
//   const P = require('./positions.js').get({ seed, minPlay: 500, minBid: 500 })   (cached in tmp/positions/)
//   P.plays[i] = { n, h, ctxF: Float32Array(773), xs: [Float32Array(773) per candidate] }
//   P.bids[i]  = { n, r, xs: [Float32Array(153) per bid 0..r] }
//   P.trumps[i] = { n, xs: [Float32Array(95) for suit -1, 0, 1, 2, 3] }
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { wizardRoot } = require('./ai-ref.js');

const PLAY_D2 = 773, BID_D = 153, TRUMP_D = 95;
const TMP = path.resolve(__dirname, '../tmp/positions');

function sha(f) { return crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex'); }

function generate(opts) {
  const root = wizardRoot();
  const E = require(path.join(root, 'src/engine.js'))();
  const WizardAI = require(path.join(root, 'src/ai.js'));
  const feat = WizardAI(E, {});
  const AIp = WizardAI(E, { play: require(path.join(root, 'src/playnet.js'))(), bidRL: require(path.join(root, 'src/bidnet-rl.js'))() });
  const cfg = { timeMs: 0, minSamples: 50, maxSamples: 50, playNet: 1, strict: true };
  const rng = feat.mulberry32(opts.seed);
  const plays = [], bids = [], trumps = [];
  for (let n = 3; n <= 6; n++) {
    let np = 0, nb = 0, games = 0;
    while (np < opts.minPlay || nb < opts.minBid) {
      games++;
      const G = E.newGame({ n, restriction: true, firstDealer: Math.floor(rng() * n) });
      for (;;) {
        E.startRound(G, rng);
        if (G.phase === 'trump') E.chooseTrump(G, AIp.decideTrump(E.viewFor(G, G.turn), 'hard', { rng, cfg }).suit);
        while (G.phase === 'bid') {
          const v = E.viewFor(G, G.turn);
          if (nb < opts.minBid || rng() < 0.2) {
            const xs = [];
            for (let b = 0; b <= v.roundSize; b++) xs.push(Float32Array.from(feat.bidFeatures(v, b)));
            bids.push({ n, r: v.roundSize, xs });
            const ts = [];
            for (const s of [-1, 0, 1, 2, 3]) ts.push(Float32Array.from(feat.trumpFeatures(v, s)));
            trumps.push({ n, xs: ts });
            nb++;
          }
          E.placeBid(G, AIp.decideBid(v, 'hard', { rng, cfg }).bid);
        }
        while (G.phase === 'play' || G.phase === 'trickEnd') {
          if (G.phase === 'trickEnd') { E.collectTrick(G); continue; }
          const v = E.viewFor(G, G.turn);
          if (rng() < 0.5) {
            const A = feat.analyze(v);
            const legal = E.legalCards(v.hand, E.ledSuitOf(v.trick.cards));
            const cands = feat.dedupe(legal, v, A).reps;
            const ctx = feat.playContext(v, A);
            plays.push({ n, h: v.hand.length, ctxF: Float32Array.from(ctx.f), xs: cands.map((c) => Float32Array.from(feat.playFeatures(ctx, c))) });
            np++;
          }
          E.playCard(G, AIp.decidePlay(v, 'hard', { rng, cfg }).card);
        }
        if (G.phase === 'gameEnd') break;
      }
    }
    process.stderr.write(`[positions] ${n} players: ${games} games, ${np} play decisions, ${nb} bid decisions\n`);
  }
  return { plays, bids, trumps };
}

function save(P, base, meta) {
  const parts = [];
  const idx = { meta, plays: [], bids: [], trumps: [] };
  let off = 0;
  const put = (a) => { parts.push(Buffer.from(a.buffer, a.byteOffset, a.byteLength)); const o = off; off += a.length; return o; };
  for (const p of P.plays) idx.plays.push({ n: p.n, h: p.h, ctx: put(p.ctxF), xs: p.xs.map(put) });
  for (const b of P.bids) idx.bids.push({ n: b.n, r: b.r, xs: b.xs.map(put) });
  for (const t of P.trumps) idx.trumps.push({ n: t.n, xs: t.xs.map(put) });
  fs.mkdirSync(TMP, { recursive: true });
  // each file is written under a temporary name in the same folder and renamed into place, so a reader never sees a half-written
  // file; the .json comes last, so once it is there the .f32 is complete
  const write = (f, data) => { const t = `${f}.${process.pid}-${crypto.randomBytes(4).toString('hex')}.tmp`; fs.writeFileSync(t, data); fs.renameSync(t, f); };
  write(base + '.f32', Buffer.concat(parts));
  write(base + '.json', JSON.stringify(idx));
}

function loadSaved(base) {
  const idx = JSON.parse(fs.readFileSync(base + '.json', 'utf8'));
  const raw = fs.readFileSync(base + '.f32');
  const all = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const v = (o, n) => all.subarray(o, o + n);
  return {
    meta: idx.meta,
    plays: idx.plays.map((p) => ({ n: p.n, h: p.h, ctxF: v(p.ctx, PLAY_D2), xs: p.xs.map((o) => v(o, PLAY_D2)) })),
    bids: idx.bids.map((b) => ({ n: b.n, r: b.r, xs: b.xs.map((o) => v(o, BID_D)) })),
    trumps: idx.trumps.map((t) => ({ n: t.n, xs: t.xs.map((o) => v(o, TRUMP_D)) })),
  };
}

function get(opts) {
  opts = Object.assign({ seed: 20261103, minPlay: 500, minBid: 500 }, opts || {});
  const root = wizardRoot();
  const files = ['src/ai.js', 'src/engine.js', 'src/playnet.js', 'src/bidnet-rl.js'];
  const shas = Object.fromEntries(files.map((f) => [f, sha(path.join(root, f))]));
  const key = crypto.createHash('sha256').update(JSON.stringify({ opts, shas })).digest('hex').slice(0, 12);
  const base = path.join(TMP, `positions-${opts.seed}-${key}`);
  if (fs.existsSync(base + '.json') && fs.existsSync(base + '.f32')) return loadSaved(base);
  const P = generate(opts);
  const meta = { seed: opts.seed, minPlay: opts.minPlay, minBid: opts.minBid, sha256: shas,
    counts: { plays: P.plays.length, playRows: P.plays.reduce((a, p) => a + p.xs.length, 0), bids: P.bids.length, bidRows: P.bids.reduce((a, b) => a + b.xs.length, 0), trumps: P.trumps.length } };
  save(P, base, meta);
  return loadSaved(base);
}

module.exports = { get, PLAY_D2, BID_D, TRUMP_D };

if (require.main === module) {
  const t0 = Date.now();
  const P = get({});
  console.log(JSON.stringify(Object.assign({}, P.meta, { ms: Date.now() - t0 })));
}
