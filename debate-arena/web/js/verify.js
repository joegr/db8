// Check the chain, or an exported debate record, on this device. The server is not asked whether it is right.
import { ZERO, canonical, digest, merkleCheck, merkleRoot, plainHash, verify } from './crypto.js';

const need = (ok, why) => { if (!ok) throw new Error(why); };
const block = async (b, authority) => need(await digest('block', b.header) === b.hash && await verify(authority, 'block', b.header, b.sig), `Block ${b.header.height} was altered.`);

// `pin`: the last head this browser saw. If the chain no longer contains it, history was rewritten since.
export async function checkChain(blocks, authority, pin, progress = () => {}) {
  let prev = ZERO;
  for (const [n, b] of blocks.entries()) {
    await block(b, authority);
    need(b.header.height === n && b.header.prev === prev, `Block ${n} doesn’t follow the one before it.`);
    need(b.header.count === b.txs.length && await merkleRoot(b.txs) === b.header.root, `Block ${n}’s contents were altered.`);
    prev = b.hash;
    if (n % 50 === 0) progress(n);
  }
  const first = blocks[0]?.txs[0];
  need(first?.type === 'genesis' && first.authority === authority, 'The chain doesn’t start with this arena’s key.');
  const signed = [];
  for (const b of blocks) for (const t of b.txs) if (t.type === 'result' && t.seen) {
    need(await seenOk(authority, t.human_key, t.seen), `${t.human} didn’t sign for the chain their result names.`);
    need(t.seen.height < b.header.height && blocks[t.seen.height].hash === t.seen.hash, `${t.human} saw another block ${t.seen.height}. The chain was rewritten.`);
    signed.push(t);
  }
  if (pin) {
    need(pin.authority === authority, 'The arena’s key has changed since you last checked.');
    need(blocks[pin.height]?.hash === pin.hash, `Block ${pin.height} isn’t the one you saw before. The chain was rewritten.`);
  }
  return { height: blocks.length - 1, hash: prev, authority, witnesses: new Set(signed.map((t) => t.human)).size, witnessed: signed.length ? Math.max(...signed.map((t) => t.seen.height)) : null };
}

const CARD = ['kind', 'topic', 'side', 'block', 'tag', 'cite', 'url', 'text', 'spans'];
// Why a tournament match is void: both are out of the bracket; the tournament stops there; or it had stopped already.
export const NOBODY = 'neither debater came', MISSED = 'the debaters were never there together', STOPPED = 'its tournament has stopped';
const isComputer = (who) => who.startsWith('computer:'), SIDES = ['pro', 'con'], other = (s) => (s === 'pro' ? 'con' : 'pro');

const whole = (v, lo, hi) => Number.isSafeInteger(v) && v >= lo && v <= hi;
const same = (a, b) => { try { return canonical(a) === canonical(b); } catch { return false; } };
const has = (o, ...keys) => Boolean(o) && typeof o === 'object' && same(Object.keys(o).sort(), keys.sort());

// Carry on from the last block this device checked (`pin`, or null) to the newest, from headers alone.
export async function followChain(headers, authority, pin) {
  let prev = pin ? pin.hash : ZERO, height = pin ? pin.height : -1;
  for (const b of headers) {
    need(b.header.height === height + 1 && b.header.prev === prev && await digest('block', b.header) === b.hash, `Block ${height + 1} doesn’t follow the one this device saw before it. The chain was rewritten.`);
    prev = b.hash; height++;
  }
  if (headers.length) await block(headers.at(-1), authority);
  return { height, hash: prev, authority };
}

// Someone's word that their device had checked the chain up to this block.
const seenOk = async (authority, key, s) => has(s, 'height', 'hash', 'sig') && whole(s.height, 0, 2 ** 53 - 1) && verify(key, 'seen', { arena: authority, height: s.height, hash: s.hash }, s.sig);
// A debater's signature under how their debate ended.
export const ending = (arena, debate, ended, winner) => ({ arena, debate, ended, winner });

// Which debaters' devices signed for this ending. One that signed for another is refused.
async function checkConfirms(authority, log, end, confirms, keys) {
  for (const [who, c] of Object.entries(confirms)) {
    need(Object.values(end.players).includes(who) && c.key === (keys[who] ?? c.key) && await verify(c.key, 'confirm', ending(authority, log, end.ended, end.winner), c.sig), `${who} didn’t confirm this result.`);
  }
  return Object.keys(confirms).sort();
}

// Someone's sealed sign-up: the chain has held this name and key since then, without showing them.
export async function checkAccount(handle, key, p, authority) {
  await sealedIn(p.proof, await digest('account', { handle, key, salt: p.salt }), authority, `${handle}’s key`, 'account');
}

async function sealedIn(p, event, authority, what, type = 'commit') {
  await block(p, authority);
  need(await merkleCheck({ type, digest: event }, p.path, p.header.root), `${what} isn’t on the chain.`);
}

// Every event is signed, follows the one before it, and is on the chain. Gives each author's key and the last event's digest.
// So had anyone in `confirms`, even if they signed no event.
async function checkEvents(r, confirms = {}) {
  const keys = {}, met = {}, notes = new Set(), sealed = {};
  let prev = ZERO, height = -1;
  for (const [n, e] of r.events.entries()) {
    const c = e.core, server = c.by === 'server' || isComputer(c.by);
    need(has(c, 'v', 'log', 'seq', 'prev', 'kind', 'by', 'body', ...('seen' in c ? ['seen'] : [])) && c.v === ('seen' in c ? 2 : 1) && c.log === r.log && c.seq === n && c.prev === prev, `Event ${n} doesn’t follow the one before it.`);
    const want = server ? r.authority : (keys[c.by] ??= e.key);
    need(e.key === want && await verify(e.key, 'event', c, e.sig), `Event ${n} isn’t signed by ${c.by}.`);
    prev = await digest('event', e);
    await sealedIn(r.proofs[n], prev, r.authority, `Event ${n}`);
    need(r.proofs[n].header.height > height, `Event ${n} is out of order on the chain.`);
    height = r.proofs[n].header.height;
    sealed[height] = r.proofs[n].hash;
    need(!('seen' in c) || (!server && await seenOk(r.authority, want, c.seen)), `${c.by} didn’t sign for the chain that event ${n} names.`);
    if (server) continue;
    met[c.by] ??= height;
    if (c.seen) need(c.seen.height < height && (sealed[c.seen.height] ?? c.seen.hash) === c.seen.hash, `${c.by} saw another block ${c.seen.height}. The chain was rewritten.`);
    else notes.add('unseen');
  }
  const theirs = { ...Object.fromEntries(Object.entries(confirms).map(([by, c]) => [by, c.key])), ...keys };
  for (const by of Object.keys(confirms)) met[by] ??= r.proofs[0].header.height;         // they were seated when it began
  for (const [by, first] of Object.entries(met)) {
    const p = r.people?.[by];
    if (!p) { notes.add(`unsealed:${by}`); continue; }
    await checkAccount(by, theirs[by], p, r.authority);
    need(p.proof.header.height < first, `${by} signed before they had joined.`);
  }
  return { keys, head: prev, notes: [...notes] };
}

// The formats' turns, block by block, as scythe_arena/rules.py has them: whose, what kind, and at most how many words.
const one = (side, words) => [[side, 'speech', words]];
const cross = (asker) => [0, 1, 2].flatMap(() => [[asker, 'question', 50], [other(asker), 'answer', 90]]);
const BLOCKS = {
  quick: [one('pro', 200), one('con', 200), one('pro', 200), one('con', 200)],
  ld: [one('pro', 400), cross('con'), one('con', 450), cross('pro'), one('pro', 250), one('con', 350), one('pro', 200)],
};
export const SLOTS = Object.fromEntries(Object.entries(BLOCKS).map(([f, blocks]) => [f, blocks.flatMap((b, block) => b.map(([side, kind, words]) => ({ side, kind, words, block })))]));

// Python's idea of white space, of a word and of a token, so that both checkers count and cut alike.
const WHITE = '\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000', W = '[\\p{L}\\p{N}_]';
const strip = (t) => t.replace(new RegExp(`^[${WHITE}]+|[${WHITE}]+$`, 'g'), '');
const spoken = (segments) => segments.map((s) => s.say ?? `“${s.words}”`).join('');
export const wordCount = (segments) => (spoken(segments).match(new RegExp(`[^${WHITE}]+`, 'g')) ?? []).length;
export const tokens = (text) => [...text.matchAll(new RegExp(`\\p{Nd}+(?:[.,:]\\p{Nd}+)*%?|${W}+(?:['’]${W}+)*|[^\\p{L}\\p{N}_${WHITE}]`, 'gu'))].map((m) => [m.index, m.index + m[0].length]);

function checkSegments(segments, cards) {
  need(Array.isArray(segments) && segments.length && segments.length <= 400, 'A speech is a list of segments.');
  for (const s of segments) {
    if (has(s, 'say') && typeof s.say === 'string' && s.say) continue;
    need(has(s, 'read', 'card', 'start', 'end', 'words') && [s.read, s.start, s.end].every(Number.isSafeInteger), 'A segment is the speaker’s words, or a card’s.');
    const c = cards[s.read];
    need(c?.digest === s.card && 0 <= s.start && s.start < s.end && s.end <= c.text.length && c.text.slice(s.start, s.end) === s.words, `Card ${s.read} doesn’t say what was read from it.`);
    const cuts = tokens(c.text);
    need(cuts.some(([a]) => a === s.start) && cuts.some(([, b]) => b === s.end), 'A read line starts and ends on whole words.');
  }
  need(strip(spoken(segments)), 'A speech says something.');
}

const TRIES = 8;
// The computer judge's random seed is the debate's to give. Its ballot is what its answer says.
export const judgeSeed = async (head, n) => parseInt((await plainHash(`arena/judge\n${head}\n${n}`)).slice(0, 8), 16) % 2 ** 31;
export function ballotFrom(answer) {
  try {
    const b = JSON.parse(answer), winner = strip(b.winner).toLowerCase(), reason = strip(Array.from(strip(b.reason)).slice(0, 3000).join(''));
    canonical(reason);
    const given = Object.fromEntries(SIDES.map((s) => [s, strip(String(b.points[s]))]));
    if (!SIDES.includes(winner) || !reason || !SIDES.every((s) => /^[0-9]{1,6}(\.[0-9]{1,6})?$/.test(given[s]))) return null;
    const points = Object.fromEntries(SIDES.map((s) => [s, Math.min(30, Math.max(25, Math.floor(Number(given[s]) + 0.5)))])), rival = other(winner);
    if (points[winner] <= points[rival]) {
      points[winner] = Math.min(30, points[rival] + 1);
      points[rival] = Math.min(points[rival], points[winner] - 1);
    }
    return { winner, points, reason };
  } catch { return null; }
}
async function checkRun(c) {
  const { run, ...b } = c.body, o = run?.options;
  need(has(run, 'form', 'model', 'digest', 'ollama', 'try', 'options', 'answer') && c.by === `computer:${run.model}` && whole(run.form, 1, 1e6) && whole(run.try, 0, TRIES - 1), 'The computer judge’s working is incomplete.');
  need(whole(o?.num_ctx, 1024, 2 ** 20) && same(o, { num_predict: 1000, temperature_x100: 20, num_ctx: o.num_ctx, seed: await judgeSeed(c.prev, run.try) }), 'The computer judge’s settings aren’t the ones the debate gives it.');
  need(same(ballotFrom(run.answer), { winner: b.winner, points: b.points, reason: b.reason }), 'The ballot isn’t what the computer judge answered.');
}

// Replay a debate, as rules.py does: who may do what, and when. `decided` is null when the record has no end: it was
// saved early, or its end was cut off.
async function replay(events) {
  const start = events[0].core.body, first = events[0].core.by;
  need(events[0].core.kind === 'create' && has(start, 'topic', 'motion', 'format', 'players', 'judge', 'tournament'), 'A debate starts by being created.');
  const players = { ...start.players }, slots = Object.hasOwn(SLOTS, start.format) ? SLOTS[start.format] : null, computer = (p) => p.startsWith('computer');
  need(slots && has(players, ...SIDES) && SIDES.every((s) => players[s] && typeof players[s] === 'string') && players.pro !== players.con, 'A debate has a format and two debaters.');
  need(first === 'server' || Object.values(players).includes(first), 'You create debates you are in.');
  need(start.judge === 'open' || computer(start.judge) || !Object.values(players).includes(start.judge), 'A debater can’t judge.');
  need(first === 'server' || (SIDES.every((s) => [first, 'open'].includes(players[s]) || computer(players[s])) && (start.judge === 'open' || computer(start.judge))), 'Others join by themselves.');
  let judge = start.judge, end = null, at = 0, ballot = null;
  const turns = [], TAKES = { open: ['join'], round: ['turn', 'join', 'forfeit', 'next', 'void'], judging: ['ballot', 'join', 'judge'], ended: [] };
  for (const [n, e] of events.entries()) {
    if (!n) continue;
    const { kind, by, body: b } = e.core, stage = end ? 'ended' : Object.values(players).includes('open') ? 'open' : at < slots.length ? 'round' : 'judging', due = slots[at];
    need(!end, `Event ${n} comes after the debate ended.`);
    need(TAKES[stage].includes(kind), `Event ${n} is out of turn.`);
    if (kind === 'join') {
      need(!computer(by) && by !== 'server' && !Object.values(players).includes(by) && by !== judge, `${by} couldn’t join then.`);
      const side = SIDES.find((s) => players[s] === 'open');
      if (b.as === 'debater') { need(side, 'Both seats are taken.'); players[side] = by; } else { need(b.as === 'judge' && judge === 'open', 'There is a judge already.'); judge = by; }
    } else if (kind === 'turn') {
      need(by === players[due.side] && b.slot === at, `Event ${n} is a speech out of turn.`);
      need(has(e.clock, 'prep', 'speech') && Object.values(e.clock).every((x) => whole(x, 0, 1e8)), 'A turn has its time.');
      need(Array.isArray(b.segments), 'A speech is a list of segments.');
      turns.push(e.core); at++;
    } else if (kind === 'next') {
      need(by === 'server' && has(b, 'block') && b.block === due.block && slots.filter((s) => s.block === due.block).length > 1, 'Only the clock ends an exchange.');
      while (slots[at]?.block === b.block) at++;
    } else if (kind === 'judge') {
      need(by === 'server' && computer(b.to) && !computer(judge), 'Only the arena replaces an absent judge.');
      judge = b.to;
    } else if (kind === 'void') {
      need(by === 'server' && typeof b.why === 'string', 'Only the arena stops a round.');
      need(![NOBODY, MISSED, STOPPED].includes(b.why) || (start.tournament && !turns.length), 'Only a tournament’s match that hasn’t begun ends that way.');
      end = { decided: 'void', winner: null, points: null, why: b.why };
    } else if (kind === 'forfeit') {
      need(SIDES.includes(b.side) && ['resigned', 'time', 'absent'].includes(b.why) && by === (b.why === 'resigned' ? players[b.side] : 'server') && (b.why !== 'time' || due.side === b.side), 'The round was given up by someone who couldn’t.');
      end = { decided: b.why, winner: other(b.side), points: null };
    } else {
      need(by === judge && SIDES.includes(b.winner) && has(b.points, ...SIDES) && SIDES.every((s) => whole(b.points[s], 25, 30)), 'The ballot isn’t a judge’s.');
      need(typeof b.reason === 'string' && strip(b.reason) && Array.from(b.reason).length <= 3000, 'A ballot gives its reason.');
      if ('run' in b) await checkRun(e.core);
      ballot = e.core;
      end = { decided: 'ballot', winner: b.winner, points: b.points };
    }
  }
  return { players, judge, turns, ballot, ...(end ?? { decided: null, winner: null, points: null }) };
}

export async function checkRecord(r) {
  need(r.format === 'scythe-arena-record/1' && r.events?.length && r.events.length === r.proofs?.length, 'That isn’t a debate record.');
  const { keys, head, notes } = await checkEvents(r, r.confirms), got = await replay(r.events);
  const cards = {}, start = r.events[0].core.body;
  for (const c of r.cards) {
    need(await digest('card', Object.fromEntries(CARD.map((k) => [k, c[k]]))) === c.digest, `Card ${c.id} was altered.`);
    cards[c.id] = c;
  }
  for (const t of got.turns) {
    checkSegments(t.body.segments, cards);
    const most = SLOTS[start.format][t.body.slot].words;
    need(wordCount(t.body.segments) <= most, `Speech ${t.body.slot + 1} is over ${most} words.`);
  }
  if (got.ballot && isComputer(got.judge) && !got.ballot.body.run) notes.push('norun');
  // A confirmation counts only if something shows whose key it is: an event they signed, or their sealed sign-up.
  const confirmed = (got.decided ? await checkConfirms(r.authority, r.log, { players: got.players, ended: head, winner: got.winner ? got.players[got.winner] : null }, r.confirms ?? {}, keys) : []).filter((who) => keys[who] || r.people?.[who]);
  const seen = Object.fromEntries(r.events.filter((e) => e.core.seen).map((e) => [e.core.by, e.core.seen]));
  return { ...got, motion: start.motion, topic: start.topic, format: start.format, asked: start.judge, tournament: start.tournament, keys, cards, head, seen, confirmed, confirmKeys: Object.fromEntries(Object.entries(r.confirms ?? {}).map(([k, c]) => [k, c.key])), notes: notes.sort(), authority: r.authority };
}

// ---- tournaments: the bracket worked out again from its seed, as scythe_arena/rules.py does

async function draw(entrants, seed) {
  const order = (await Promise.all(entrants.map(async (e) => [await plainHash(`arena/draw\n${seed}\n${e}`), e]))).sort(([a], [b]) => (a < b ? -1 : 1)).map(([, e]) => e);
  let size = 2;
  while (size < order.length) size *= 2;
  const byes = size - order.length, rounds = [];
  let pairs = order.slice(0, byes).map((e) => [e, null]);
  for (let i = byes; i < order.length; i += 2) pairs.push([order[i], order[i + 1]]);
  for (; size >= 2; size /= 2) {
    rounds.push(pairs.map(([a, b], i) => ({ id: `r${size}-m${i + 1}`, a, b, winner: !rounds.length && a && !b ? a : null })));
    pairs = Array.from({ length: pairs.length / 2 }, () => [null, null]);
  }
  rounds[0].forEach((_, i) => feed(rounds, 0, i));
  return rounds;
}
const decided = (m) => Boolean(m.winner || m.empty);
function feed(rounds, r, i) {
  if (!rounds[r + 1]) return;
  const m = rounds[r][i], beside = rounds[r][i ^ 1], up = rounds[r + 1][i >> 1];
  if (m.winner) up[i % 2 ? 'b' : 'a'] = m.winner;
  if (decided(m) && decided(beside) && (m.empty || beside.empty)) {         // nobody came out of one side, or of either
    if (up.a || up.b) Object.assign(up, { winner: up.a || up.b, walkover: true }); else up.empty = true;
    feed(rounds, r + 1, i >> 1);
  }
}
const matchDebate = async (tournament, match, again = 0) => (await plainHash(`arena/match\n${tournament}\n${match}${again ? `#${again}` : ''}`)).slice(0, 32);

export async function checkTournament(r) {
  need(r.format === 'scythe-arena-tournament/1' && r.events?.length && r.events.length === r.proofs?.length, 'That isn’t a tournament record.');
  const { keys, head, notes } = await checkEvents(r);
  const start = r.events[0].core.body, entrants = [], results = {}, confirmed = {};
  let stage = 'registration', rounds = [];
  need(r.events[0].core.kind === 'create' && has(start, 'name', 'topic', 'motion', 'format', 'size', 'judge') && whole(start.size, 2, 64) && Object.hasOwn(SLOTS, start.format) && ['computer', 'organizer'].includes(start.judge), 'A tournament starts by being created.');
  for (const [n, { core: { kind, by, body: b } }] of r.events.entries()) {
    if (n === 0) continue;
    if (kind === 'join') {
      need(stage === 'registration' && !entrants.includes(by) && entrants.length < start.size && (start.judge === 'computer' || by !== r.events[0].core.by), `${by} couldn’t enter then.`);
      entrants.push(by);
    } else if (kind === 'close') {
      need(stage === 'registration' && by === r.events[0].core.by && entrants.length > 1, 'Entries were closed by someone who couldn’t.');
      need(has(b) || same(b, { entrants: Object.fromEntries(entrants.map((e) => [e, keys[e]])) }), 'The organizer signed for other entrants than these.');
      if (has(b)) notes.push('unvouched');
      stage = 'closed';
    } else if (kind === 'draw') {
      const closed = r.proofs[n - 1];
      need(stage === 'closed' && by === 'server' && b.seed === closed.hash && b.height === closed.header.height, 'The draw’s seed isn’t the block that closed entries.');
      rounds = await draw(entrants, b.seed);
      stage = 'round';
    } else if (kind === 'rematch') {
      const m = stage === 'round' && rounds.find((x) => x.some((y) => !decided(y))).find((y) => y.id === b.match && !decided(y));
      need(m && by === r.events[0].core.by && same(b, { match: m.id, debate: await matchDebate(r.log, m.id, m.again) }), 'A rematch was ordered by someone who couldn’t, or for a match that wasn’t being played.');
      m.again = (m.again ?? 0) + 1;
    } else {
      need(['result', 'stop'].includes(kind) && by === 'server' && stage === 'round', `Event ${n} doesn’t belong there.`);
      const at = rounds.findIndex((x) => x.some((m) => !decided(m))), i = rounds[at].findIndex((m) => m.id === b.match && !decided(m)), m = rounds[at][i];
      need(m && (kind === 'stop' ? !('winner' in b || 'unplayed' in b) : [m.a, m.b].includes(b.winner) || (b.winner === null && b.unplayed === true)) && b.debate === await matchDebate(r.log, b.match, m.again), `The result of ${b.match} doesn’t fit the bracket.`);
      need(r.ends?.[b.match], `Nothing shows that ${b.match} ended.`);
      await sealedIn(r.ends[b.match], b.ended, r.authority, `The end of ${b.match}`);
      need(r.ends[b.match].header.height < r.proofs[n].header.height, `${b.match} ended after its result.`);
      confirmed[b.match] = await checkConfirms(r.authority, b.debate, { players: { pro: m.a, con: m.b }, ended: b.ended, winner: b.winner ?? null }, r.confirms?.[b.match] ?? {}, keys);
      results[b.debate] = { ...b, a: m.a, b: m.b, missed: kind === 'stop' };
      if (kind === 'stop') { stage = 'stopped'; continue; }
      m.winner = b.winner;
      if (!b.winner) m.empty = true;
      feed(rounds, at, i);
      if (decided(rounds.at(-1)[0])) stage = 'complete';
    }
  }
  notes.push(...rounds.flat().filter((m) => m.again).map((m) => `rematch:${m.id}`));
  return { ...start, notes: notes.sort(), confirmed, organizer: r.events[0].core.by, keys, entrants, rounds, results, stage, champion: stage === 'complete' ? rounds.at(-1)[0].winner : null, log: r.log, head, authority: r.authority };
}

// A tournament (from checkTournament) against one of its matches (its record, and what checkRecord gave for it).
// Everyone in a match signed the tournament's record too, so a key made up for them shows.
// False when either has no result yet, so there is nothing to compare.
export async function checkMatch(t, record, d) {
  need(t.authority === d.authority, 'The two are from different arenas.');
  const ours = await Promise.all(t.rounds.flat().flatMap((m) => Array.from({ length: (m.again ?? 0) + 1 }, (_, n) => matchDebate(t.log, m.id, n))));
  need(d.tournament === t.log && ours.includes(record.log), 'That debate isn’t one of this tournament’s matches.');
  for (const [by, key] of [...Object.entries(d.keys), ...Object.entries(d.confirmKeys)]) need(t.keys[by] === key, `${by} signed the match with another key than the tournament’s.`);
  const b = t.results[record.log];
  if (!b || !d.decided) return false;
  need(d.winner || [NOBODY, MISSED].includes(d.why), `${b.match} was stopped, so it decided nothing.`);
  need(d.players.pro === b.a && d.players.con === b.b, `The result of ${b.match} isn’t from that match.`);
  need(['topic', 'motion', 'format'].every((k) => d[k] === t[k]) && (t.judge === 'organizer' ? d.asked === t.organizer : isComputer(d.asked)), `${b.match} wasn’t debated on its tournament’s terms, or had another judge.`);
  need(b.ended === d.head && (b.winner ?? null) === (d.winner ? d.players[d.winner] : null) && Boolean(b.unplayed) === (d.why === NOBODY) && b.missed === (d.why === MISSED), `The result of ${b.match} isn’t what its match decided.`);
  return true;
}

// A record against the chain, each checked already: it is sealed on this chain, and the public result is what it says.
// `d` is what checkRecord gave, or null for a tournament. Gives the chain's result for the debate, if it has one.
export function checkAgainstChain(r, d, blocks, authority) {
  need(r.authority === authority, 'Another arena’s key signed the record.');
  for (const p of [...r.proofs, ...Object.values(r.ends ?? {}), ...Object.values(r.people ?? {}).map((x) => x.proof)]) {
    const n = p.header.height;
    need(blocks[n], 'This copy of the chain ends before the record does. Load the page again.');
    need(blocks[n].hash === p.hash, `Block ${n} isn’t the one the record was sealed in.`);
  }
  for (const { core: { by, seen } } of r.events) if (seen) need(blocks[seen.height]?.hash === seen.hash, `${by} saw another block ${seen.height}. The chain was rewritten.`);
  const found = blocks.flatMap((b) => b.txs.filter((t) => t.type === 'result' && t.debate === r.log).map((t) => [b.header.height, t]));
  if (!d || d.decided) {
    const people = d ? SIDES.filter((s) => !isComputer(d.players[s]) && d.players[s] !== 'open') : [];
    let want = [];
    if (d?.winner && people.length === 1) {
      const [side] = people, human = d.players[side], judge = isComputer(d.judge) ? 'computer' : 'person';
      want = [[r.proofs.at(-1).header.height, { type: 'result', debate: r.log, topic: d.topic, motion: d.motion, format: d.format, human, human_key: d.keys[human] ?? '', side,
        computer: d.players[other(side)].split(':').slice(1).join(':'), winner: d.winner, points: d.points, decided: d.decided, judge, rated: d.decided !== 'ballot' || judge === 'computer', record: d.head, at: r.events.at(-1).at, ...(d.seen[human] && { seen: d.seen[human] }) }]];
    }
    need(canonical(found) === canonical(want), 'The chain’s public result isn’t what this record says.');
  }
  return found[0]?.[1] ?? null;
}
export { canonical };
