// Debates and tournaments: everything only their members see.
import { act, confirmResult, create, get, me, post } from './api.js';
import { MISSED, NOBODY, STOPPED, checkTournament } from './verify.js';
import { SIDE, button, card, h, link, marked, modelName, person, plural, say, select, when } from './dom.js';

// "6:00", "0:05", or "0:05 over": as Scythe's timer writes it.
function clock(ms) {
  const over = ms < 0, n = over ? Math.floor(-ms / 1000) : Math.ceil(ms / 1000), text = `${Math.floor(n / 60)}:${String(n % 60).padStart(2, '0')}`;
  return over && n > 0 ? `${text} over` : text;
}
const hour = (ms) => new Date(ms).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
const took = (ms) => clock(Math.round(ms / 1000) * 1000);
const formatName = (f) => `${f.title}: ${f.turns} turns, up to ${Math.round((f.seconds + 2 * f.prep) / 60)} minutes`;
const go = (hash) => { location.hash = hash; };

async function save(kind, id) {
  const blob = new Blob([JSON.stringify(await get(`/${kind}s/${id}/record`))], { type: 'application/json' });
  const a = h('a', { href: URL.createObjectURL(blob), download: `${kind}-${id.slice(0, 8)}.json` });
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export async function newDebate(topicId) {
  const [setup, topics] = await Promise.all([get('/setup'), get('/topics')]);
  const topic = select('Motion', topics.map((t) => [t.id, t.motion]), topicId);
  const rival = select('Against', [...setup.computers.map((c) => [c.id, `${modelName(c.id)}: ${c.id.endsWith('cardbot') ? 'reads the library’s cards aloud, a first opponent' : 'a language model that writes its own speeches'}${c.ready ? '' : ' (not running now)'}`]), ['open', 'A person I invite']], setup.computers.find((c) => c.ready).id, () => explain());
  const side = select('Your side', [['pro', 'Pro, for the motion. You speak first'], ['con', 'Con, against it']], 'pro');
  const format = select('Format', setup.formats.map((f) => [f.id, formatName(f)]), 'quick');
  const judge = select('Judge', [[setup.judge, `${modelName(setup.judge)} (computer)`], ['open', 'A person I invite']], setup.judge, () => explain());
  const note = h('p.note');
  function explain() {
    note.textContent = rival.value === 'open' ? 'Private from start to finish. Only you, your opponent and the judge will ever see it, the result included.'
      : 'The speeches stay private. When it ends, the result is published with your name' + (judge.value === 'open' ? ', but a round you chose the judge for doesn’t move your rating.' : ' and moves your rating.');
    note.append(h('br'), 'The clock starts as soon as you’re both in the room, and one side’s time is always running. A gap before a speech comes off that side’s prep, the computer’s thinking included. A speech whose time runs out with nothing written loses the round.');
  }
  explain();
  return h('div.narrow.gap', {}, h('h1', {}, 'Start a debate'), topic.el, rival.el, side.el, format.el, judge.el, note,
    button('Start', async () => {
      const players = { pro: rival.value, con: rival.value, [side.value]: me() };
      const r = await create({ topic: topic.value, motion: topics.find((t) => t.id === topic.value).motion, format: format.value, players, judge: judge.value, tournament: null });
      go(`#/debates/${r.id}`);
    }, 'action'));
}

export async function newTournament() {
  const [setup, topics] = await Promise.all([get('/setup'), get('/topics')]);
  const name = h('input.field', { maxLength: 80, required: true });
  const topic = select('Motion', topics.map((t) => [t.id, t.motion]));
  const format = select('Format', setup.formats.map((f) => [f.id, formatName(f)]), 'quick');
  const size = select('Places', [4, 8, 16, 32, 64].map((n) => [n, n]), 8);
  const judge = select('Judge', [['computer', `${modelName(setup.judge)} (computer), so you can enter too`], ['organizer', 'I judge every match']]);
  return h('div.narrow.gap', {}, h('h1', {}, 'Start a tournament'), h('p', {}, 'Single elimination between people, seen only by those in it. When you close entries, the draw is seeded by the hash of the block that seals the close, so nobody can pick it.'),
    h('label', {}, 'Name', name), topic.el, format.el, size.el, judge.el,
    button('Open entries', async () => {
      if (!name.value.trim()) return name.focus();
      const r = await create({ name: name.value.trim(), topic: topic.value, motion: topics.find((t) => t.id === topic.value).motion, format: format.value, size: Number(size.value), judge: judge.value });
      go(`#/tournaments/${r.id}`);
    }, 'action'));
}

export async function joinWith(code) {
  const look = async () => { const x = await post('/invitations', { text: code }); return { ...x, id: x.log }; };
  const i = await look();
  const as = { debater: `debate ${SIDE[i.side]}`, judge: 'judge', entrant: 'enter' }[i.role];
  return h('div.narrow.gap', {}, h('h1', {}, i.name || i.motion), i.name && h('p', {}, i.motion),
    h('p', {}, `You are invited to ${as}${i.name ? ' this tournament' : ''}. Only its members see it. The clock starts when both debaters have the debate open.`),
    h('div.row', {}, button({ debater: `Join as ${SIDE[i.side]}`, judge: 'Join as judge', entrant: 'Enter' }[i.role], async () => {
      await act(i, 'join', i.role === 'entrant' ? {} : { as: i.role }, code, look);
      go(`#/${i.kind === 'tournament' ? 'tournaments' : 'debates'}/${i.log}`);
    }, 'action'), link('Not now', '#/debates', 'link')));
}

export async function mine() {
  const rows = await get('/debates');
  (async () => { for (const d of rows.filter((x) => x.unconfirmed).slice(0, 5)) await confirmResult(d.id); })().catch((e) => say(`Don’t rely on a result here. ${e.message}`));
  const code = h('input.field', { placeholder: 'XXXX-XXXX-XXXX', 'aria-label': 'Invitation code', autocomplete: 'off', spellcheck: false });
  const row = (d) => h('li', {}, h('p', {}, link(d.name || d.motion || 'A record that was altered', `#/${d.kind === 'tournament' ? 'tournaments' : 'debates'}/${d.id}`), d.yours && h('strong', {}, '  Your turn')),
    h('p.small.soft', {}, d.kind === 'tournament' ? `Tournament · ${d.champion ? `${d.champion} won` : d.stage === 'complete' ? 'ended without a champion' : d.stage === 'stopped' ? 'stopped without a champion' : d.stage}` : d.players ? `${person(d.players.pro)} v ${person(d.players.con)} · ${d.winner ? `${person(d.players[d.winner])} won` : { void: 'stopped, nobody won', open: 'waiting for an opponent', round: 'under way', judging: 'with the judge' }[d.stage]}` : 'Frozen'));
  const done = (d) => ['complete', 'void', 'stopped', 'invalid'].includes(d.stage);
  return h('div.narrow.stack', {}, h('div.gap', {}, h('h1', {}, 'Your debates'), h('div.row', {}, link('Start a debate', '#/new', 'action'), link('Start a tournament', '#/tournaments/new', 'link'))),
    h('form.gap', { onsubmit: (e) => { e.preventDefault(); if (code.value.trim()) go(`#/join/${encodeURIComponent(code.value.trim())}`); } }, h('label', {}, 'Have a code?', code), h('button.link', {}, 'Open the invitation')),
    rows.some((d) => !done(d)) && h('section.gap', {}, h('h2', {}, 'Under way'), h('ul.rows', {}, rows.filter((d) => !done(d)).map(row))),
    rows.some(done) && h('section.gap', {}, h('h2', {}, 'Finished'), h('ul.rows', {}, rows.filter(done).map(row))),
    !rows.length && h('p', {}, 'Nothing yet. Your first debate against the computer takes four short speeches.'));
}

const speech = (segments, jump) => h('p.speech', {}, segments.map((s) => ('say' in s ? s.say : [h('span.read', {}, `“${s.words}”`), h('sup', {}, h('a.small', { href: `#/cards/${s.read}`, onclick: jump && ((e) => jump(e, s)) }, `#${s.read}`))])));

function invitations(codes) {
  const role = { debater: 'your opponent', judge: 'the judge', entrant: 'everyone entering' };
  return Object.entries(codes).map(([r, c]) => h('div.note', {}, h('p', {}, `Send this code to ${role[r]}: `, h('strong.code', {}, c)), button('Copy the code', async () => { await navigator.clipboard.writeText(c); say('Copied.'); })));
}

// The speech box: write, quote cards, see what will be heard, sign.
function composer(d, refresh) {
  const key = `draft/${d.id}/${d.due.slot}`;
  const box = h('textarea.field', { rows: 12, value: sessionStorage.getItem(key) || '', 'aria-label': `Your ${d.due.name}`, placeholder: d.due.kind === 'question' ? 'Your question' : 'Write here. Quote a card from the evidence and its exact words count as evidence.' });
  const count = h('p.small', { 'aria-live': 'polite' }), bar = h('progress', { max: d.due.words, value: 0, 'aria-label': 'Words used' }), preview = h('div.preview.gap', { hidden: true });
  let checked = null, timer, asked = 0;
  const give = button('Sign and give it', async () => {
    const got = await check();
    if (!got || got.words > d.due.words) return;
    if (got.refused.length && !confirm(`${plural(got.refused.length, 'quote')} isn’t in any card and will be heard as your own words. Give the speech anyway?`)) return;
    await send(got.segments);
    say('Signed and sealed.');
  }, 'action');
  let begun = false, sent = false;
  async function send(segments) {
    sent = true;
    try { await act(d, 'turn', { slot: d.due.slot, segments }); } catch (e) { sent = false; throw e; }
    sessionStorage.removeItem(key);
    await refresh();
  }
  // The first word stops the prep clock and starts the speech.
  function begin() { if (!begun && box.value.trim()) { begun = true; post(`/debates/${d.id}/begin`).catch(() => { begun = false; }); } }
  async function check() {
    clearTimeout(timer);
    const n = ++asked, text = box.value;
    checked = text.trim() ? await post(`/debates/${d.id}/check`, { text }) : null;
    if (n !== asked) return null;
    const w = checked?.words || 0;
    count.replaceChildren(h(w > d.due.words ? 'span.over' : 'span', {}, `${w} of ${d.due.words} words`), checked ? ` · ${checked.read_share}% read from cards` : '');
    bar.value = Math.min(w, d.due.words);
    give.disabled = !checked || w > d.due.words;
    preview.hidden = !checked;
    if (checked) preview.replaceChildren(h('h3', {}, 'What will be heard'), speech(checked.segments),
      checked.refused.map((r) => h('p.error.small', {}, `No card says “${r.said}”. It will be heard as your own words.`)),
      checked.checks.filter((c) => c.how === 'repaired').map((c) => h('p.note.small', {}, `Your quote of card #${c.read} was a little off, so the card’s own words replace it.`)));
    return checked;
  }
  box.oninput = () => { begin(); sessionStorage.setItem(key, box.value); clearTimeout(timer); timer = setTimeout(() => check().catch((e) => say(e.message)), 500); };
  check().catch(() => {});
  begin();
  return {
    // Time: what is written is signed and given as it stands, cut to the word limit.
    async timeUp() {
      if (sent || !box.value.trim()) return;
      sent = true;
      try { await send((await post(`/debates/${d.id}/check`, { text: box.value, fit: true })).segments); say('Time. What you had written was signed and given.'); } catch (e) { sent = false; say(e.message); }
    },
    el: h('section.due.gap', {}, h('h2', {}, `Your turn: ${d.due.name}${d.due.kind === 'speech' ? '' : `, ${d.due.kind}`}`), h('p', {}, d.due.task), box, bar, count, preview,
      h('div.row', {}, give, h('span.small.soft.end', {}, d.due.kind === 'speech' ? 'At 0:00, what you’ve written is signed and given.' : 'The whole exchange shares one clock.'))),
    quote(c, words) {
      const add = `“${words}” [#${c.id}]`, a = box.selectionStart, before = box.value.slice(0, a), gap = before && !/\s$/.test(before) ? ' ' : '';
      box.setRangeText(gap + add + ' ', a, box.selectionEnd, 'end');
      box.focus(); box.oninput(); say(`Card #${c.id} quoted.`);
    },
  };
}

// The words of a card the reader has selected, or what it marks to be read, or all of it.
function chosen(c) {
  const sel = getSelection(), at = sel.rangeCount && sel.getRangeAt(0).commonAncestorContainer;
  const inside = at && (at.nodeType === 1 ? at : at.parentElement).closest(`[data-card="${c.id}"]`);
  if (inside && sel.toString().trim()) return sel.toString().trim().replace(/\s*\n\s*/g, ' ');
  const mark = c.spans.find((s) => s.style === 'highlight') || c.spans[0];
  return mark ? c.text.slice(mark.start_char, mark.end_char) : c.text;
}

async function evidence(d, quote) {
  const all = (await get(`/topics/${d.topic}`)).cards;
  const list = h('div'), find = h('input.field', { type: 'search', placeholder: 'Find in the evidence', 'aria-label': 'Find in the evidence' });
  let side = d.role === 'judge' ? 'pro' : d.role;
  const tabs = ['pro', 'con'].map((s) => h('button.link', { type: 'button', onclick: () => { side = s; draw(); } }, SIDE[s]));
  function draw() {
    tabs.forEach((t, i) => t.classList.toggle('on', ['pro', 'con'][i] === side));
    const words = find.value.toLowerCase().split(/\s+/).filter(Boolean);
    const got = all.filter((c) => c.side === side && words.every((w) => `${c.tag} ${c.text} ${c.cite}`.toLowerCase().includes(w)));
    list.replaceChildren(...(got.length ? got.map((c) => { const b = button('Quote it', () => quote(c, chosen(c))); b.onmousedown = (e) => e.preventDefault(); return card(c, b); }) : [h('p.soft', {}, 'No card matches.')]));
  }
  find.oninput = draw;
  draw();
  return h('aside.evidence.gap', { 'aria-label': 'Evidence' }, h('h2', {}, 'Evidence'), h('p.soft', {}, 'Select words in a card to quote just those. Otherwise its marked words are used.'), h('div.row', {}, tabs), find, list);
}

function ballotBox(d, refresh) {
  const reason = h('textarea.field', { rows: 7, maxLength: 3000 });
  const winner = select('Who debated better?', [['', 'Choose'], ['pro', `Pro: ${person(d.players.pro)}`], ['con', `Con: ${person(d.players.con)}`]], '');
  const pts = Object.fromEntries(['pro', 'con'].map((s) => [s, select(`${SIDE[s]}’s points`, [25, 26, 27, 28, 29, 30].map((n) => [n, n]), 27)]));
  return h('section.due.gap', {}, h('h2', {}, 'Your ballot'), h('p', {}, 'Judge the debating, not the side you agree with. Underlined quotes were checked and are the card’s exact words; everything else is the speaker’s own claim.'),
    winner.el, pts.pro.el, pts.con.el, h('label', {}, 'Your reason, for the debaters', reason),
    button('Sign the ballot', async () => {
      if (!winner.value || !reason.value.trim()) return say('Choose a winner and give your reason.');
      await act(d, 'ballot', { winner: winner.value, points: { pro: Number(pts.pro.value), con: Number(pts.con.value) }, reason: reason.value.trim() });
      await refresh();
    }, 'action'));
}

// The round's clock: each side's prep, and the speech between them. The server says when each thing started, and every
// page counts from there, so all of them show the same second.
function clocks(d) {
  const cell = (cls) => h(`div.${cls}`, {}, h('p.small'), h('p.t'));
  const el = { pro: cell('c'), speech: cell('c.mid'), con: cell('c') };
  let c = d.live.clock, offset = d.live.now - Date.now();
  const used = (what) => (what === 'speech' ? c.used : c.prep[what]) + (c.running?.what === what ? Math.max(0, Date.now() + offset - c.running.since) : 0);
  return {
    el: h('div.clock', { role: 'timer', 'aria-label': 'The round’s clock' }, el.pro, el.speech, el.con),
    set(live) { c = live.clock; offset = live.now - Date.now(); },
    speechLeft: () => (c && c.running?.what === 'speech' ? c.speech_ms - used('speech') : Infinity),
    draw(due) {
      for (const [k, x] of Object.entries(el)) {
        x.classList.toggle('on', c?.running?.what === k);
        x.firstChild.textContent = k === 'speech' ? (due ? `${SIDE[due.side]} ${due.name}` : 'Speech') : `${SIDE[k]} prep`;
        x.lastChild.textContent = !c ? (k === 'speech' ? '–' : clock(d.prep * 1000)) : clock(k === 'speech' ? c.speech_ms - used(k) : Math.max(0, c.prep_ms - used(k)));
      }
    },
  };
}

export async function debate(id, alive) {
  const page = h('div');
  let shown = '', box = null, time = null, d = null, writing = null, trouble = null;
  async function refresh() { take(await get(`/debates/${id}`)); }
  async function take(next) {
    if (d && next.seq < d.seq) return;                      // an older answer that arrived late
    d = next;
    if (d.stage === 'invalid') return page.replaceChildren(h('h1', {}, 'This record is frozen'), h('p.error', {}, `It no longer matches what was sealed: ${d.error}.`));
    const now = JSON.stringify([d.seq, d.stage, d.can_replace_judge, Boolean(d.live.clock), d.waited >= d.no_show]);
    if (now !== shown) { const first = !shown; shown = now; await draw(first); }
    time?.set(d.live);
    if (writing) { writing.hidden = !d.live.writing; writing.lastChild.textContent = d.live.writing || ''; }
    if (trouble) { trouble.hidden = !d.live.trouble; trouble.textContent = `The computer can’t answer yet: ${d.live.trouble}. It keeps trying. If it can’t before its time runs out, the round is void.`; }
  }
  async function draw(first) {
    const yours = d.due?.who === me(), judging = d.stage === 'judging' && d.judge === me(), playing = d.role === 'pro' || d.role === 'con';
    const started = d.stage === 'round' && d.live.clock;
    time = d.stage === 'round' ? clocks(d) : null;
    time?.draw(d.due);
    box = yours && started ? composer(d, refresh) : null;
    const status = d.stage === 'open' ? 'Waiting for an opponent to join. No time runs until they do.'
      : d.stage === 'round' && !started ? (playing ? `The clock starts when the other debater opens this page.${d.meet_by ? ` If you are here at ${hour(d.meet_by)} and they aren’t, you win the match. Keep this page open: if you leave, they can win it the same way, and if you both came and left, the whole tournament stops.` : ''}` : 'The clock starts when both debaters are here.')
        : d.stage === 'round' && !yours ? h('span.waiting', {}, `${person(d.due.who)} is up: ${d.due.name}${d.due.kind === 'speech' ? '' : `, ${d.due.kind}`}`)
          : d.stage === 'judging' && !judging ? (d.judge === 'open' ? 'Every speech is given. It waits for a judge to join.' : h('span.waiting', {}, `${person(d.judge)} is judging`)) : null;
    writing = h('article.turn', { hidden: true, 'aria-live': 'off' }, h('p.small.soft', {}, 'Being written now. Quotes are checked when it’s given.'), h('p.speech'));
    writing.classList.add(d.due?.side || 'pro');
    trouble = h('p.error', { hidden: true });
    const other = d.role === 'pro' ? 'con' : 'pro';
    const vouch = playing && ['complete', 'void'].includes(d.stage) ? h('p.small', { role: 'status' }, 'This device is checking the record.') : null;
    if (vouch) confirmResult(d.id).then(() => { vouch.textContent = 'This device checked the whole record, and signed that this is how it ended. Nobody can show another ending as yours.'; }, (e) => { vouch.className = 'error'; vouch.textContent = `This device didn’t sign for this result. ${e.message}`; });
    const result = d.stage === 'void' ? h('p.error', {}, d.why === NOBODY ? 'Neither debater came in time, so nobody won and both are out of the tournament.' : d.why === MISSED ? 'You both came, but never at the same time, and neither of you was here at the end. Nobody won, and the tournament stopped here.' : d.why === STOPPED ? 'The tournament stopped before this match began, so it won’t be played.' : `This round was stopped and counts for nobody: ${d.why}.`, vouch) : d.winner && h('section.gap', {}, h('h2', {}, `${person(d.players[d.winner])} won for ${SIDE[d.winner]}`),
      d.ballot ? [h('p', {}, `Pro ${d.ballot.points.pro}, Con ${d.ballot.points.con}. Judge: ${person(d.judge)}.`), h('p.speech', {}, d.ballot.reason)]
        : h('p', {}, { time: 'The other side’s time ran out.', resigned: 'The other side resigned.', absent: 'The other side wasn’t there in time.' }[d.decided]),
      vouch, h('p.soft', {}, d.public ? 'The result is public. The speeches and this reason are not.' : 'Nothing about this debate is public.'));
    const main = h('div.stack', {}, result, h('section', {}, d.turns.map((t) => h(`article.turn.${t.side}`, {},
      h('h3', {}, `${SIDE[t.side]} ${t.name}${t.kind === 'speech' ? '' : `, ${t.kind}`}`),
      h('p.small.soft', {}, `${person(t.by)} · ${t.clock.prep >= 500 ? `${took(t.clock.prep)} prep, ` : ''}${took(t.clock.speech)} speaking · ${plural(t.words, 'word')} · ${t.read_share}% read from cards`), speech(t.segments))), writing),
    status && h('p', { role: 'status' }, status), trouble,
    d.stage === 'round' && !started && d.waited >= d.no_show && !d.tournament && h('div.note.gap', {}, h('p', {}, 'You have waited ten minutes.'), button('Claim the round', async () => { await post(`/debates/${d.id}/claim`); await refresh(); })),
    box?.el, judging && ballotBox(d, refresh),
    d.can_replace_judge && h('div.note.gap', {}, h('p', {}, 'The judge hasn’t decided.'), button('Have the computer judge instead', async () => { await post(`/debates/${d.id}/computer-judge`); await refresh(); })));
    const tools = h('div.row', {}, d.turns.length > 0 && button('Save the record', async () => {
      await save('debate', d.id);
      say(`Saved. Anyone you give it to can read this debate, and check it.${['complete', 'void'].includes(d.stage) ? '' : ' It has no result yet: save it again at the end.'}`);
    }), playing && d.stage === 'round' && button('Resign', async () => { if (confirm(`Resign? ${person(d.players[other])} wins.`)) { await act(d, 'forfeit', { side: d.role, why: 'resigned' }); await refresh(); } }));
    const room = h('div.room', {}, main);
    page.replaceChildren(h('div.gap', {}, h('p.small.soft', {}, d.tournament ? link('In a tournament', `#/tournaments/${d.tournament}`) : 'Private debate'), h('h1', {}, d.motion),
      h('p', {}, `Pro: ${person(d.players.pro)}. Con: ${person(d.players.con)}. Judge: ${person(d.judge)}.`), invitations(d.codes), tools), time?.el || '', room);
    if (!first) page.querySelector('.due')?.scrollIntoView({ block: 'nearest' });
    // Debaters keep the evidence beside them for the whole round, so prep can go into it.
    if ((playing && d.stage === 'round') || judging) { side ??= await evidence(d, (c, w) => (box ? box.quote(c, w) : say('You can quote it when it’s your turn.'))); room.append(side); } else room.classList.add('solo');
  }
  let side = null;
  await refresh();
  const leaving = new AbortController();                  // ends the waiting request, so the arena knows at once that this page is gone
  (async () => { while (alive() && !['complete', 'void', 'invalid'].includes(d.stage)) { try { await take(await get(`/debates/${id}?after=${d.live.version}`, leaving.signal)); } catch { await new Promise((ok) => setTimeout(ok, 1500)); } } })();
  // Ask before the time is called: if the computer running the arena was asleep, the time it lost has been given back.
  let ending = null;
  async function finish() {
    await new Promise((ok) => setTimeout(ok, 500));
    await refresh().catch(() => {});
    if (box && time?.speechLeft() <= 0) await box.timeUp();
  }
  const beat = setInterval(() => { if (!alive()) { leaving.abort(); return clearInterval(beat); } time?.draw(d.due); if (box && !ending && time?.speechLeft() <= 0 && d.due.kind === 'speech') ending = finish().finally(() => { ending = null; }); }, 200);
  return page;
}

export async function tournament(id, alive) {
  const page = h('div.stack');
  let shown = '';
  const newest = () => get(`/tournaments/${id}`);
  // The organizer signs for each entrant and their key, as this device finds them in the record.
  async function close(t) {
    const { keys, entrants } = await checkTournament(await get(`/tournaments/${id}/record`));
    if (entrants.join() !== t.entrants.join()) { await refresh(); throw new Error('Someone else has just entered. Look at the list, and close entries again.'); }
    try { await act(t, 'close', { entrants: Object.fromEntries(entrants.map((e) => [e, keys[e]])) }); } catch (e) {
      if (!e.moved) throw e;
      await refresh(); throw new Error('Someone else has just entered. Look at the list, and close entries again.');
    }
  }
  // Your own matches: does the bracket say what this device knows of them?
  function compare(t) {
    for (const m of t.rounds.flatMap((r) => r.matches)) if (m.debate && [m.a, m.b].includes(me()) && (m.winner || m.empty || m.missed)) confirmResult(m.debate).catch((e) => { wrong.hidden = false; page.prepend(wrong); wrong.textContent = `Don’t rely on this bracket. Your match against ${m.a === me() ? m.b : m.a}: ${e.message}`; });
  }
  const wrong = h('p.error', { hidden: true, role: 'alert' });
  async function refresh() {
    const t = await get(`/tournaments/${id}`);
    const now = JSON.stringify(t);
    if (now === shown) return;
    shown = now;
    if (t.stage === 'invalid') return page.replaceChildren(h('h1', {}, 'This record is frozen'), h('p.error', {}, t.error));
    compare(t);
    page.replaceChildren(...(wrong.hidden ? [] : [wrong]), h('div.gap', {}, h('p.small.soft', {}, 'Private tournament'), h('h1', {}, t.name), h('p', {}, `${t.motion}. Run by ${t.organizer}; ${t.judge === 'computer' ? 'the computer judges' : `${t.organizer} judges`}.`),
      t.stage === 'stopped' && h('p', {}, h('strong', {}, `The tournament stopped here, without a champion. ${t.stopped.join(' and ')} both came to their match, but never at the same time, and neither was there at the end.`)),
      t.stage === 'complete' && h('p', {}, h('strong', {}, t.champion ? `${t.champion} won the tournament.` : 'The tournament ended without a champion, because nobody came to play for it.')), t.stage === 'registration' && invitations(t.codes),
      t.stage === 'registration' && h('div.row', {}, t.role === 'organizer' && t.judge === 'computer' && !t.entrants.includes(me()) && button('Enter it yourself', async () => { await act(t, 'join', {}, t.codes.entrant, newest); await refresh(); }),
        t.role === 'organizer' && t.entrants.length > 1 && button('Close entries and draw', async () => { if (confirm(`Close with ${t.entrants.length} entrants? Nobody can enter after this.`)) { await close(t); await refresh(); } }, 'action'))),
    t.rounds.length ? h('div.gap', {}, h('div.row', {}, button('Save the bracket’s record', async () => { await save('tournament', id); say('Saved. Open it on the Chain page to check the draw and the results.'); })), h('div.bracket', {}, t.rounds.map((r, n) => h('section', {}, h('h2', {}, r.label), r.matches.map((m, i) => h('div.match', {},
      ['a', 'b'].map((s) => h(`p${m.winner && m[s] === m.winner ? '.won' : ''}`, {}, m[s] || (!n ? 'bye' : t.rounds[n - 1].matches[2 * i + (s === 'b')].empty ? 'nobody' : t.stage === 'stopped' ? 'not decided' : 'to be decided'), m.a && m.b && h('span.small.soft', {}, s === 'a' ? '  Pro' : '  Con'))), m.missed ? h('p.small', {}, 'Never here together, so the tournament stopped') : ((m.empty && m.a) || m.walkover) && h('p.small.soft', {}, m.empty ? 'Neither came, so both are out' : `${m.winner} goes through without playing`), m.meet_by && h('p.small', {}, `Be there together by ${hour(m.meet_by)}, and keep it open.`), m.debate && link('Open the debate', `#/debates/${m.debate}`), m.again && h('p.small.soft', {}, m.again === 1 ? 'A rematch' : `Rematch ${m.again}`), m.frozen && h('div.note.gap', {}, h('p.small', {}, 'This match can’t be finished: its record was damaged, or the arena stopped it.'), button('Order a rematch', async () => { if (confirm(`${m.a} and ${m.b} debate again from the start. Everyone who checks this tournament will see that you ordered it. Go on?`)) { await act(t, 'rematch', { match: m.id, debate: m.frozen }, undefined, newest); await refresh(); } }))))))),
    h('p.small.soft', {}, 'Drawn from the hash of ', link(`block ${t.seed_height}`, `#/chain/${t.seed_height}`), '.'))
      : h('section.gap', {}, h('h2', {}, `${t.entrants.length} of ${t.size} entered`), h('ul', {}, t.entrants.map((e) => h('li', {}, e)))));
  }
  await refresh();
  (async () => { while (alive()) { await new Promise((r) => setTimeout(r, 5000)); if (alive() && !document.hidden) await refresh().catch(() => {}); } })();
  return page;
}
export { marked, when };
