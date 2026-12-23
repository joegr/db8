// Talking to the server, and who you are. Being signed in means this device holds your key; the session lives in memory.
import { lockedKey, newKey, sign, ZERO, randomId } from './crypto.js';
import { checkAccount, checkMatch, checkRecord, checkTournament, ending, followChain } from './verify.js';

let token = null, who = null;
export const me = () => who?.handle ?? null;

const store = (mode, fn) => new Promise((ok, no) => {
  const open = indexedDB.open('scythe-arena', 1);
  open.onupgradeneeded = () => open.result.createObjectStore('me');
  open.onerror = () => no(open.error);
  open.onsuccess = () => { const t = open.result.transaction('me', mode), q = fn(t.objectStore('me')); t.oncomplete = () => { open.result.close(); ok(q.result); }; t.onerror = () => no(t.error); };
});

async function raw(method, path, body, signal) {
  let r;
  try {
    r = await fetch('api' + path, { method, headers: { ...(token && { Authorization: `Bearer ${token}` }), ...(body && { 'Content-Type': 'application/json' }) }, body: body && JSON.stringify(body), signal });
  } catch { throw new Error('The arena can’t be reached. Is it running?'); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(typeof data.detail === 'string' ? data.detail : 'The arena couldn’t read that.'), { status: r.status, moved: data.moved });
  return data;
}
async function call(method, path, body, signal) {
  try { return await raw(method, path, body, signal); } catch (e) {
    if (e.status !== 401 || !who) throw e;
    await signIn(who);                      // the session ended, or the server restarted
    return raw(method, path, body, signal);
  }
}
export const get = (path, signal) => call('GET', path, undefined, signal);
export const post = (path, body = {}) => call('POST', path, body);

async function signIn(id) {
  token = null;
  const c = await raw('POST', '/challenge');
  token = (await raw('POST', '/sessions', { handle: id.handle, nonce: c.nonce, sig: await sign(id.key, 'login', { handle: id.handle, nonce: c.nonce, arena: c.arena }) })).token;
  who = id;
}
export async function resume() {
  const id = await store('readonly', (s) => s.get('id')).catch(() => null);
  if (id) try { await signIn(id); } catch (e) { if (e.status !== 401) throw e; }
}
export async function signUp(handle) {
  const { arena } = await raw('POST', '/challenge');
  const k = await newKey();
  const { sealed } = await raw('POST', '/accounts', { handle, key: k.pub, sig: await sign(k.key, 'register', { handle, arena }) });
  await checkAccount(handle, k.pub, sealed, arena);         // the chain holds this name with this key, from now on
  const id = { handle, key: k.key, pub: k.pub };
  await store('readwrite', (s) => s.put(id, 'id'));
  await signIn(id);
  return { format: 'scythe-arena-key/1', handle, key: k.jwk, sealed };
}
export async function recover(file) {
  const f = JSON.parse(file);
  if (f.format !== 'scythe-arena-key/1') throw new Error('That isn’t a recovery file.');
  const id = { handle: f.handle, key: await lockedKey(f.key), pub: f.key.x };
  await signIn(id);
  await store('readwrite', (s) => s.put(id, 'id'));
}
export async function forget() { await store('readwrite', (s) => s.delete('id')); token = who = null; }

// ---- the chain, as this device knows it. It remembers the newest block it has checked, and names it in all it signs, so
// a chain rewritten later contradicts what people signed.
const PIN = 'arena/chain-pin', SIGNED = 'arena/signed/', read = (k) => JSON.parse(localStorage.getItem(k) || 'null');
const headers = (start) => raw('GET', `/chain/headers?start=${start}`);
export const pinned = () => read(PIN);
export function pin(p) { localStorage.setItem(PIN, JSON.stringify({ height: p.height, hash: p.hash, authority: p.authority })); }
async function sight() {
  let at = pinned();
  for (;;) {
    const d = await headers(at ? at.height : 0);
    if (at && at.authority !== d.authority) throw new Error('Nothing was signed: the arena’s key isn’t the one this device knows. See the Chain page.');
    if (at && d.blocks[0]?.hash !== at.hash) throw new Error(`Nothing was signed: block ${at.height} isn’t the one this device saw before. The chain was rewritten. See the Chain page.`);
    const next = await followChain(at ? d.blocks.slice(1) : d.blocks, d.authority, at);
    const done = next.height >= d.head.height || next.height === at?.height;
    at = next;
    if (done) break;
  }
  if (!(pinned()?.height > at.height)) pin(at);
  return at;
}
async function seen() {
  const { height, hash, authority } = await sight();
  return { height, hash, sig: await sign(who.key, 'seen', { arena: authority, height, hash }) };
}

// Check a finished debate against what this device knows: the chain it follows, its own key, all it signed there, and
// the tournament's result. Then sign for how it ended, so that nobody can say it ended otherwise.
const settled = new Set();
export async function confirmResult(id) {
  if (settled.has(id)) return;
  const r = await get(`/debates/${id}/record`), got = await checkRecord(r), need = (ok, why) => { if (!ok) throw new Error(why); };
  if (!got.decided) return;
  need((got.keys[who.handle] ?? who.pub) === who.pub, 'Someone else’s key signed as you.');
  const sigs = new Set(r.events.map((e) => e.sig));
  need((read(SIGNED + id) ?? []).every((s) => sigs.has(s)), 'Something you signed is missing from it.');
  const at = await sight(), sealed = new Map(r.proofs.map((p) => [p.header.height, p.hash])), first = Math.min(...sealed.keys());
  need(at.authority === r.authority, 'Another arena’s key signed it.');
  for (let from = null; !from || from.height < at.height;) {          // every block from its first event to the newest this device knows
    const { blocks } = await headers(from ? from.height + 1 : first);
    need(blocks.length, 'The chain was rewritten.');
    from = await followChain(blocks, at.authority, from ?? { height: first - 1, hash: blocks[0].header.prev });
    for (const b of blocks) need((sealed.get(b.header.height) ?? b.hash) === b.hash && (b.header.height !== at.height || b.hash === at.hash), 'It isn’t sealed on the chain this device follows.');
  }
  const done = !got.tournament || await checkMatch(await checkTournament(await get(`/tournaments/${got.tournament}/record`)), r, got);
  const winner = got.winner ? got.players[got.winner] : null;
  await post(`/debates/${id}/confirm`, { ended: got.head, winner, sig: await sign(who.key, 'confirm', ending(r.authority, id, got.head, winner)) });
  if (done) { settled.add(id); localStorage.removeItem(SIGNED + id); }
}

// Every change to a record is an event signed here, on top of the record as you last saw it.
// `newest` fetches the record again. With it, an event that lost a race to someone else's is signed again on top of theirs:
// only for events that mean the same whoever got there first, such as entering a tournament.
export async function act(record, kind, body, code, newest) {
  const saw = await seen();
  for (let tries = 1; ; tries++) {
    const core = { v: 2, log: record.id, seq: record.seq, prev: record.head, kind, by: who.handle, body, seen: saw }, sig = await sign(who.key, 'event', core);
    try {
      const got = await post('/events', { core, sig, code });
      if (['turn', 'forfeit'].includes(kind)) localStorage.setItem(SIGNED + record.id, JSON.stringify([...(read(SIGNED + record.id) ?? []), sig]));
      return got;
    } catch (e) {
      if (!e.moved || !newest || tries >= 25) throw e;
      await new Promise((ok) => setTimeout(ok, 200 + Math.random() * 1300));      // not all at once again
      record = await newest();
    }
  }
}
export const create = (body) => act({ id: randomId(), seq: 0, head: ZERO }, 'create', body);
