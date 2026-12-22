// The browser's checker, for the tests. In: {name: {record, match, chain, tournament}}. Out: {name: what it said}.
import { readFileSync } from 'node:fs';
import { SLOTS, ballotFrom, checkAgainstChain, checkChain, checkMatch, checkRecord, checkTournament, judgeSeed, tokens, wordCount } from '../web/js/verify.js';

const out = {};
if (process.argv[2] === 'alike') {              // the parts that must give exactly what Python's do
  const { cuts, answers, heads, speeches } = JSON.parse(readFileSync(0, 'utf8'));
  console.log(JSON.stringify({ slots: SLOTS, cuts: cuts.map(tokens), answers: answers.map(ballotFrom), seeds: await Promise.all(heads.map((x) => judgeSeed(x, 1))), words: speeches.map(wordCount) }));
  process.exit();
}
for (const [name, c] of Object.entries(JSON.parse(readFileSync(0, 'utf8')))) {
  try {
    if (c.chain) await checkChain(c.chain.blocks, c.chain.authority);
    const t = c.tournament && await checkTournament(c.tournament), d = c.record && await checkRecord(c.record), said = { ok: true };
    if (d) Object.assign(said, { decided: d.decided, winner: d.winner });
    if (t) Object.assign(said, { champion: t.champion, stage: t.stage });
    if (c.chain && d) said.public = checkAgainstChain(c.record, d, c.chain.blocks, c.chain.authority);
    if (c.chain && t) checkAgainstChain(c.tournament, null, c.chain.blocks, c.chain.authority);
    if (t && d) Object.assign(said, { agrees: await checkMatch(t, c.record, d), through: t.results[c.record.log]?.winner });
    if (d) said.record = { notes: d.notes, confirmed: d.confirmed };
    if (t) said.tournament = { notes: t.notes, confirmed: t.confirmed };
    out[name] = said;
  } catch (e) { out[name] = { ok: false, why: e.message }; }
}
console.log(JSON.stringify(out));
