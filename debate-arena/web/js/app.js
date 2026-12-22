import { forget, get, me, pin, pinned, post, recover, resume, signUp } from './api.js';
import { SIDE, button, card, h, link, marked, plural, resultRow, say, select, when } from './dom.js';
import { debate, joinWith, mine, newDebate, newTournament, tournament } from './room.js';
import { checkAgainstChain, checkChain, checkMatch, checkRecord, checkTournament, MISSED, NOBODY } from './verify.js';

const page = document.getElementById('page');
const go = (hash) => { location.hash = hash; };
const file = (label, accept, read) => { const i = h('input', { type: 'file', accept, hidden: true, onchange: async () => { try { if (i.files[0]) await read(await i.files[0].text()); } catch (e) { say(e instanceof SyntaxError ? 'That file can’t be read.' : e.message); } i.value = ''; } }); return h('span', {}, i, button(label, () => i.click())); };

async function home() {
  const d = await get('/home');
  const lost = d.rounds - d.human_wins;
  const best = [...d.people.map((p) => ({ ...p, kind: 'person' })), ...d.computers.map((p) => ({ ...p, kind: 'computer' }))].sort((a, b) => b.rating - a.rating);
  return h('div.stack', {},
    h('section.gap', {}, h('h1', {}, 'People against the computer, on the record'),
      h('div.score', { role: 'img', 'aria-label': `People ${d.human_wins}, computer ${lost}` }, h('div', {}, h('p', {}, 'People'), h('p.n', {}, d.human_wins)), h('p.soft', {}, d.rounds ? plural(d.rounds, 'round') : 'no rounds yet'), h('div', {}, h('p', {}, 'Computer'), h('p.n', {}, lost))),
      h('p.lede', {}, 'Argue a motion in writing, and back it with cards whose every quote is checked word for word. Speeches stay between the debaters and the judge. Only the result against the computer is shown here.'),
      h('div.row', {}, link('Debate the computer', '#/new', 'action'), link('Browse the evidence', '#/topics', 'link'))),
    d.rounds > 0 && h('div.two', {},
      h('section.gap', {}, h('h2', {}, 'Ratings'), h('div.scroll', {}, h('table', {}, h('thead', {}, h('tr', {}, h('th', {}, 'Debater'), h('th.num', {}, 'Won'), h('th.num', {}, 'Lost'), h('th.num', {}, 'Rating'))),
        h('tbody', {}, best.map((p) => h('tr', {}, h('td', {}, p.name, p.kind === 'computer' && h('span.soft', {}, ' computer')), h('td.num', {}, p.wins), h('td.num', {}, p.losses), h('td.num', {}, p.rating)))))),
      h('p.small.soft', {}, 'Elo, from 1200, worked out from the results on the chain.')),
      h('section.gap', {}, h('h2', {}, 'Latest results'), h('ul.rows', {}, d.results.map((r) => resultRow(r))))),
    h('p.soft', {}, `The library: ${plural(d.cards, 'card')} on ${plural(d.topics, 'motion')}, for both sides. The chain: `, link(`${plural(d.head.height + 1, 'block')}`, '#/chain'), '.'));
}

async function topics() {
  const all = await get('/topics');
  const list = h('ul.rows'), hits = h('div'), find = h('input.field', { type: 'search', placeholder: 'Find a motion, or words in a card', 'aria-label': 'Search the library' });
  let timer, asked = 0;
  const draw = () => {
    const q = find.value.trim().toLowerCase();
    list.replaceChildren(...all.filter((t) => t.motion.toLowerCase().includes(q)).map((t) => h('li', {}, h('p', {}, link(t.motion, `#/topics/${t.id}`)),
      h('p.small.soft', {}, `${t.pro} Pro cards, ${t.con} Con`, t.record && ` · ${plural(t.record.rounds, 'round')}, people won ${t.record.human}`))));
    clearTimeout(timer);
    hits.replaceChildren();
    if (q.length > 2) timer = setTimeout(async () => { const n = ++asked; try { const got = await get(`/search?q=${encodeURIComponent(q)}`); if (n === asked && got.length) hits.replaceChildren(h('h2', {}, 'Cards'), ...got.map((c) => card(c))); } catch (e) { say(e.message); } }, 300);
  };
  find.oninput = draw;
  draw();
  return h('div.narrow.stack', {}, h('div.gap', {}, h('h1', {}, 'The library'), h('p', {}, 'Evidence and arguments for both sides of every motion, open to every debater. Evidence is a source’s exact words; the heavy underline is the part to read aloud. An analytic is an argument with no source behind it.'),
    h('div.row', {}, link('Cut a card', '#/cut', 'link')), find), list, hits);
}

async function topic(id) {
  const t = await get(`/topics/${id}`);
  const col = (s) => { const cards = t.cards.filter((c) => c.side === s), ev = cards.filter((c) => c.kind === 'evidence').length; return h('section', {}, h('h2', {}, SIDE[s]), h('p.small.soft', {}, `${ev} evidence, ${cards.length - ev} analytic`), h('div', { style: 'margin-top:.8rem' }, cards.map((c) => card(c)))); };
  const r = t.record;
  return h('div.stack', {}, h('div.gap', {}, h('h1', {}, t.motion), h('p', {}, r ? `${plural(r.rounds, 'public round')}. People won ${r.human}, the computer ${r.rounds - r.human}. Pro won ${r.pro}, Con ${r.rounds - r.pro}.` : 'Nobody has finished a round against the computer on this yet.'),
    h('div.row', {}, link('Debate this', `#/new/${t.id}`, 'action'), link('Cut a card for it', `#/cut/${t.id}`, 'link'))),
  t.results.length > 0 && h('section.gap.narrow', {}, h('h2', {}, 'Results'), h('ul.rows', {}, t.results.map((x) => resultRow(x, false)))), h('div.two', {}, col('pro'), col('con')));
}

async function oneCard(n) {
  const c = await get(`/cards/${n}`);
  return h('div.narrow.gap', {}, h('p', {}, link(c.motion, `#/topics/${c.topic}`), `, ${SIDE[c.side]}`), card(c),
    c.url && h('p', {}, h('a', { href: c.url, rel: 'noopener noreferrer', target: '_blank' }, 'Open the source')),
    c.mine && c.status === 'private' && button('Offer it to the library', async () => { await post(`/cards/${n}/offer`); say('Offered. An organizer will look at it.'); render(); }),
    h('p.small.soft.code', {}, `Digest ${c.digest}`));
}

async function cut(topicId) {
  const all = await get('/topics');
  const raw = h('textarea.field', { rows: 10, placeholder: 'A tag\nAuthor, year, source\nThe text, word for word.\n\nThe next tag\n…' }), out = h('div.stack');
  const t = select('Motion', all.map((x) => [x.id, x.motion]), topicId);
  const form = (c) => {
    let spans = [];
    const tag = h('input.field', { value: c.tag, maxLength: 300 }), cite = h('input.field', { value: c.cite, maxLength: 500 }), url = h('input.field', { type: 'url', placeholder: 'https://', maxLength: 500 });
    const body = h('p.body', { style: 'white-space:pre-line' }), side = select('Side', [['pro', 'Pro'], ['con', 'Con']]);
    const draw = () => body.replaceChildren(...marked(c.text, spans));
    const offset = (node, at) => { const r = document.createRange(); r.selectNodeContents(body); r.setEnd(node, at); return r.toString().length; };
    const mark = (style) => { const b = button({ underline: 'Underline', highlight: 'Highlight', emphasis: 'Emphasis' }[style], () => {
      const s = getSelection();
      if (!s.rangeCount || s.isCollapsed || !body.contains(s.anchorNode) || !body.contains(s.focusNode)) return say('Select words in the card first.');
      const r = s.getRangeAt(0), a = offset(r.startContainer, r.startOffset), b2 = offset(r.endContainer, r.endOffset);
      if (b2 > a) spans.push({ style, start_char: a, end_char: b2 });
      s.removeAllRanges(); draw();
    }); b.onmousedown = (e) => e.preventDefault(); return b; };
    draw();
    const el = h('section.gap.card', {}, h('label', {}, 'Tag: what it proves', tag), h('label', {}, 'Cite', cite), h('label', {}, 'Link', url), side.el, body,
      h('div.row', {}, ['underline', 'highlight', 'emphasis'].map(mark), button('Clear marks', () => { spans = []; draw(); })),
      button('Save the card', async () => { const r = await post('/cards', { kind: 'evidence', topic: t.value, side: side.value, block: '', tag: tag.value, cite: cite.value, url: url.value, text: c.text, spans }); el.replaceChildren(h('p', {}, 'Saved, for you only. ', link(`Card #${r.id}`, `#/cards/${r.id}`))); }, 'action'));
    return el;
  };
  return h('div.narrow.gap', {}, h('h1', {}, 'Cut cards'), h('p', {}, 'Paste a page of evidence. Each card on it starts with its tag, with the cite on the next line. Cards you save are yours alone until you offer them to the library.'), t.el, h('label', {}, 'The page', raw),
    button('Find the cards', async () => { const got = await post('/segment', { text: raw.value }); out.replaceChildren(...got.map(form)); if (!got.length) say('There is no text there.'); }, 'action'), out);
}

// Records opened since the page loaded, so a match can be compared with its tournament.
const saidBy = (who, people) => (who.length === 2 ? 'Both debaters’ devices signed for this.' : who.length ? `${who[0]}’s device signed for this${people === 1 ? '' : '; the other debater’s did not'}.` : 'No debater’s device has signed for this.');
const remark = (n, who) => ({ unseen: 'Some of it was signed without naming the chain its author had seen, so it doesn’t help show a rewrite.', unsealed: `${who}’s key wasn’t sealed when they joined, so this can’t show it was theirs from the start.`,
  norun: 'The computer judge’s working isn’t in this record, so the ballot is only the arena’s word.', unvouched: 'The organizer didn’t sign for the entrants.', rematch: `${who} was debated again: the organizer ordered a rematch, because its record was damaged or the arena stopped it.` }[n]);
const remarks = (notes) => notes.length > 0 && h('ul.small', {}, notes.map((n) => h('li', {}, remark(...n.split(':')))));
const brackets = new Map(), matches = new Map();
async function checked(r, blocks, authority, sound) {
  const isBracket = r.format === 'scythe-arena-tournament/1';
  const got = isBracket ? await checkTournament(r) : await checkRecord(r);
  if (got.authority !== authority) return [h('p.error', {}, 'The record holds together, but another arena’s key signed it. Don’t rely on it.')];
  if (!sound) return [h('p.error', {}, 'The chain itself didn’t pass, so this record can’t be checked against it.')];
  const open = checkAgainstChain(r, isBracket ? null : got, blocks, authority);
  const pairs = isBracket ? [...matches.values()].filter((m) => m.got.tournament === r.log).map((m) => [got, m]) : brackets.has(got.tournament) ? [[brackets.get(got.tournament), { r, got }]] : [];
  let agreed = 0;
  for (const [t, m] of pairs) if (await checkMatch(t, m.r, m.got)) agreed++;
  if (isBracket) brackets.set(r.log, got); else if (got.tournament) matches.set(r.log, { r, got });
  const over = ['complete', 'stopped'].includes(got.stage);
  if (isBracket) return [h(over ? 'p.note' : 'p.error', {}, over ? 'Genuine. Every entry is signed, the draw follows from the block that closed entries, and every match ended before its result.' : 'This record stops before the end. It was saved while the tournament was running, or its end was cut off. What it does hold is genuine.'),
    remarks(got.notes), h('h3', {}, got.name), over && h('p', {}, h('strong', {}, got.champion ? `${got.champion} won.` : got.stage === 'stopped' ? 'It stopped without a champion, because two debaters both came to their match, but never together.' : 'It ended without a champion, because nobody came to play for it.')), h('ul', {}, Object.values(got.results).map((b) => h('li', {}, `${b.a} v ${b.b}: ${b.missed ? 'never there together, so the tournament stopped' : b.winner ? `${b.winner} went through` : 'neither came, so both are out'}. ${saidBy(got.confirmed[b.match], 2)}`))),
    h('p.small.soft', {}, agreed ? `${plural(agreed, 'match', 'matches')} you opened here ${agreed === 1 ? 'agrees' : 'agree'} with it.` : 'Who won each match is the arena’s word until you open that match’s own record too.')];
  const b = !got.decided && brackets.get(got.tournament)?.results[r.log];
  const ended = open && (open.winner === open.side ? open.human : 'the computer');
  return [got.decided ? h('p.note', {}, `Genuine. Every speech is signed by its author, sealed on this chain, and every quote is its card’s exact words.${open ? ' The public result agrees.' : ''}${agreed ? ' Its tournament’s result agrees.' : ''}`)
    : h('p.error', {}, `This record has no result, so it doesn’t show who won. It was saved before the debate ended, or its end was cut off.${open ? ` The chain says it did end, and ${ended} won.` : ''}${b ? ` Its tournament says it did end, and ${b.missed ? 'its debaters were never there together' : b.winner ? `${b.winner} went through` : 'neither debater came'}.` : ''} The speeches it does hold are genuine.`), got.decided && h('p.small', {}, saidBy(got.confirmed, Object.values(got.players).filter((p) => !p.startsWith('computer:')).length)), remarks(got.notes), h('h3', {}, got.motion),
  got.decided && got.decided !== 'ballot' && h('p', {}, h('strong', {}, got.winner ? `${got.players[got.winner]} won. ` : got.why === NOBODY ? 'Neither debater came, so nobody won and both are out.' : got.why === MISSED ? 'Both debaters came, but never together, so nobody won and the tournament stopped.' : 'It was stopped and counts for nobody. '), { time: 'The other side’s time ran out.', resigned: 'The other side resigned.', absent: 'The other side wasn’t there in time.' }[got.decided]),
  ...got.turns.map((t) => h('div', {}, h('strong', {}, t.by), h('p.speech', {}, t.body.segments.map((x) => ('say' in x ? x.say : [h('span.read', {}, `“${x.words}”`), ` [#${x.read}]`]))))),
  got.ballot && h('p', {}, h('strong', {}, `${SIDE[got.winner]} won, ${got.points.pro} to ${got.points.con} (Pro, Con). `), got.ballot.body.reason),
  got.ballot?.body.run && h('p.small.soft', {}, 'The computer judge’s own answer is in the record and gives this ballot, with the settings and seed the debate gave it. Whoever has the same model can ask it again: python -m scythe_arena.rejudge, then the record’s name.')].filter(Boolean);
}

async function chain(at) {
  const blocks = [];
  let d;
  do { d = await get(`/chain?start=${blocks.length}&count=500`); blocks.push(...d.blocks); } while (d.blocks.length === 500);
  const note = h('p', { role: 'status' }, h('span.waiting', {}, 'Checking every block on this device'));
  const sound = (async () => {
    try {
      const last = pinned(), head = await checkChain(blocks, d.authority, last);
      pin(head);
      note.textContent = `This device checked all ${plural(blocks.length, 'block')}: every link, seal and signature holds${last ? `, and block ${last.height}, the last you saw, is still there` : ''}.${head.witnessed == null ? '' : ` ${plural(head.witnesses, 'person’s device', 'people’s devices')} signed for it up to block ${head.witnessed}, so nothing before that can be rewritten without their keys.`}`;
      return true;
    } catch (e) { note.className = 'error'; note.textContent = `Don’t trust this chain. ${e.message}`;
      if (pinned()) note.append(h('br'), 'Until this is settled, this device won’t sign anything here. If you know why it changed, such as an arena you run being set up again, you can start over. ', button('Trust this chain from now on', async () => {
        if (!confirm('This forgets the chain this device knew. Do it only if you know why it changed. Go on?')) return;
        pin(await checkChain(blocks, d.authority, null)); render();
      }));
      return false; }
  })();
  const out = h('div.gap', { role: 'status' });
  const kind = (t) => ({ genesis: 'The arena began', commit: 'A sealed private event', account: 'Someone joined: their name and key, sealed', library: `${t.count} cards added to the library`, card: 'A card added to the library' }[t.type] ?? h('ul', {}, resultRow({ ...t, height: '' })));
  const show = (b) => h('div.block', { id: `b${b.header.height}` }, h('p', {}, h('strong', {}, `Block ${b.header.height}`), h('span.small.soft', {}, `  ${when(b.header.time)}`)), b.txs.map((t) => (t.type === 'result' ? kind(t) : h('p', {}, kind(t)))), h('p.code.soft', {}, b.hash));
  const recent = at != null && blocks[at] ? [blocks[at]] : blocks.slice(-40).reverse();
  return h('div.narrow.stack', {}, h('div.gap', {}, h('h1', {}, 'The chain'), h('p', {}, 'Every signed speech, ballot and result is sealed here, in a block that names the one before it. A private event leaves only a salted hash, which gives nothing away. This device remembers the last block it saw, so a rewritten history shows.'), note,
    h('div.row', {}, button('Save the chain', () => { const a = h('a', { href: URL.createObjectURL(new Blob([JSON.stringify({ authority: d.authority, blocks })])), download: 'chain.json' }); a.click(); })), h('p.small.code.soft', {}, `Arena key ${d.authority}`)),
  h('section.gap', {}, h('h2', {}, 'Check a record'), h('p', {}, 'Open a debate’s or a tournament’s saved record to check it on this device, and against this chain. It isn’t uploaded. Open a tournament’s record and then a match’s to check that the two agree.'),
    file('Open a record', '.json,application/json', async (text) => {
      out.replaceChildren('Checking…');
      try { out.replaceChildren(...await checked(JSON.parse(text), blocks, d.authority, await sound)); } catch (e) { out.replaceChildren(h('p.error', {}, `Not genuine. ${e.message}`)); }
    }), out),
  h('section', {}, h('h2', {}, at != null ? '' : 'Latest blocks'), recent.map(show), at != null && link('Latest blocks', '#/chain', 'link')));
}

async function account() {
  const d = await get('/me');
  return h('div.narrow.stack', {}, h('div.gap', {}, h('h1', {}, d.handle), h('p', {}, d.standing ? `Rated ${d.standing.rating}. Won ${d.standing.wins}, lost ${d.standing.losses} against the computer.` : 'No rounds against the computer yet.'),
    h('p.note', {}, 'Your key is on this device. To sign in elsewhere, use the recovery file you saved when you joined.')),
  d.results.length > 0 && h('section.gap', {}, h('h2', {}, 'Your public results'), h('ul.rows', {}, d.results.map((r) => resultRow(r)))),
  d.admin && await review(),
  button('Remove my key from this device', async () => { if (confirm('Without your recovery file you won’t be able to sign in again. Remove it?')) { await forget(); go('#/'); } }));
}
async function review() {
  const cards = await get('/review'), motion = h('input.field', { maxLength: 160, placeholder: 'We should…' });
  return h('section.gap', {}, h('h2', {}, 'Organize the library'), cards.length ? cards.map((c) => { const done = (approve) => async () => { await post(`/cards/${c.id}/review`, { approve }); say(approve ? 'Added to the library.' : 'Sent back.'); render(); }; return h('div', {}, h('p.small', {}, `${c.motion}, ${SIDE[c.side]}, from ${c.owner}`), card(c, button('Add to the library', done(true)), button('Send back', done(false)))); }) : h('p', {}, 'No cards are waiting.'),
    h('label', {}, 'Add a motion', motion), button('Add it', async () => { const r = await post('/topics', { motion: motion.value }); go(`#/topics/${r.id}`); }));
}

function join(then) {
  const name = h('input.field', { maxLength: 20, autocomplete: 'username', autocapitalize: 'none', spellcheck: false, pattern: '[a-z0-9][a-z0-9_\\-]{2,19}' });
  const box = h('div.narrow.gap', {}, h('h1', {}, 'Choose a name'), h('p', {}, 'No email and no password. This device makes a key, and your key signs what you say. Your name is shown publicly only on rounds against the computer.'),
    h('label', {}, 'Name', name), h('p.small.soft', {}, '3 to 20 small letters, digits, - or _'),
    h('div.row', {}, button('Join', async () => {
      if (!name.value || !name.checkValidity()) { say('A name is 3 to 20 small letters, digits, - or _.'); return name.focus(); }
      const key = await signUp(name.value);
      nav();
      const save = h('a.action', { href: URL.createObjectURL(new Blob([JSON.stringify(key, null, 1)], { type: 'application/json' })), download: `scythe-arena-${key.handle}.json` }, 'Save the recovery file');
      box.replaceChildren(h('h1', {}, `Welcome, ${key.handle}`), h('p', {}, 'Save your recovery file now. It is the only copy of your key outside this browser, and it won’t be offered again. Anyone who has it can sign as you.'), h('div.row', {}, save, button('Continue', () => (then === location.hash ? render() : go(then)))));
    }, 'action'), file('I have a recovery file', '.json,application/json', async (t) => { await recover(t); nav(); if (then === location.hash) render(); else go(then); })));
  return box;
}

const PUBLIC = [[/^$/, home], [/^topics$/, topics], [/^topics\/([a-z0-9-]+)$/, topic], [/^cards\/(\d+)$/, oneCard], [/^chain$/, () => chain()], [/^chain\/(\d+)$/, (n) => chain(Number(n))], [/^join$/, () => join('#/debates')]];
const MEMBER = [[/^new(?:\/([a-z0-9-]+))?$/, newDebate], [/^debates$/, mine], [/^debates\/([0-9a-f]{32})$/, debate], [/^tournaments\/new$/, newTournament], [/^tournaments\/([0-9a-f]{32})$/, tournament], [/^join\/(.+)$/, (c) => joinWith(decodeURIComponent(c))], [/^cut(?:\/([a-z0-9-]+))?$/, cut], [/^me$/, account]];

let turn = 0;
function nav() {
  const here = location.hash.slice(2).split('/')[0];
  const spoken = location.pathname.startsWith('/arena/') ? [h('a', { href: '/' }, 'Spoken rounds')] : [];
  document.getElementById('nav').replaceChildren(...spoken, ...[['topics', 'Library'], ['debates', 'Your debates'], ['chain', 'Chain'], me() ? ['me', me()] : ['join', 'Join']].map(([p, t]) => h(`a${here === p ? '.on' : ''}`, { href: `#/${p}`, 'aria-current': here === p ? 'page' : null }, t)));
}
async function render() {
  const n = ++turn, path = location.hash.replace(/^#\/?/, ''), alive = () => n === turn;
  nav();
  const find = (list) => { for (const [re, fn] of list) { const m = path.match(re); if (m) return () => fn(...(m.slice(1).length ? m.slice(1) : []), alive); } };
  const open = find(PUBLIC), closed = find(MEMBER);
  let el;
  try { el = open ? await open() : closed ? (me() ? await closed() : join(location.hash)) : h('p', {}, 'There is no such page. ', link('Go to the start', '#/')); }
  catch (e) { el = h('div.gap', {}, h('p.error', {}, e.message), button('Try again', render)); }
  if (!alive()) return;
  page.replaceChildren(el);
  document.title = `${el.querySelector?.('h1')?.textContent || 'Scythe Arena'} · Scythe Arena`;
  scrollTo(0, 0);
  page.focus({ preventScroll: true });
}
addEventListener('hashchange', render);
await resume().catch((e) => say(e.message));
render();
