/**
 * One round. Live, it follows the round's log as it happens: each turn appears sentence by sentence as the model
 * writes it, is heard sentence by sentence as the server voices it (the sentence being heard is underlined), and
 * then settles into the transcript with its checked quotes. When it's your turn, a panel opens at the foot of the
 * page: speak (Whisper writes it down as you go) or type, check the words, and send. Finished, the same page reads
 * the saved round, with its recording.
 */
import { api, headers } from '../lib/api.js'
import { clear, h, seconds } from '../lib/dom.js'
import { follow } from '../lib/events.js'
import { Mic } from '../lib/mic.js'
import { player } from '../lib/player.js'
import { Cards } from '../components/cards.js'
import { resumeButton } from '../components/resume.js'
import { footer, renderText } from '../components/turn.js'

const AUTO_SEND = 'debate.autosend'
const CUT_OFF = 'The server stopped in the middle of this round. The finished turns are kept; the turn under way starts again.'
const PAGE = (() => {                   // this tab's name, kept through a reload, so the server knows which page is muted
  const fresh = Math.random().toString(36).slice(2, 12)
  try {
    if (!sessionStorage.getItem('debate.page')) sessionStorage.setItem('debate.page', fresh)
    return sessionStorage.getItem('debate.page')
  } catch { return fresh }
})()
const authed = (url) => fetch(url, { headers: headers() })

export async function roundPage(root, id, signal) {
  clear(root).className = 'wide'
  const head = h('header.round-head')
  const status = h('p.status')
  const transcript = h('div.transcript')
  const results = h('section.stack')
  const aside = h('aside.cards')
  const turnBox = h('div.yourturn', { hidden: true }, h('div.inner'))
  root.append(head, h('div.round', {}, h('div', {}, transcript, results), aside), turnBox)
  const cards = new Cards(aside)
  const openCard = (n) => cards.show(+n)

  const data = await api('GET', `/debates/${id}`, undefined, { signal })
  const seats = { ...(data.seats || {}) }
  const drawHead = (extra = []) => {
    clear(head).append(
      h('h1', {}, data.motion),
      h('p.seats-line.muted', {}, [(data.format || '').toUpperCase(),
        ...Object.entries(seats).map(([s, m]) => `${s} ${m === 'human' ? 'you' : String(m).replace(/^ollama:/, '')}`)].join(' · ')),
      h('div.row', { style: 'margin-top:.6rem' }, ...extra), status)
  }

  // ------------------------------------------------------------------ the transcript, turn by turn
  const turns = []                      // {id, seat, kind, el, body, text, sentences, item}
  let section = null
  const sectionOf = (tid) => (tid.includes(':') ? tid.split(':')[0] : null)

  const newTurn = ({ id: tid, seat, kind, person }) => {
    const open = turns[turns.length - 1]
    if (open && open.id === tid && !open.item) return open      // a person's turn starts again when they answer (the graph resumes it)
    const sec = sectionOf(tid)
    if (sec && sec !== section) transcript.append(h('h2.section-head', {}, sec))
    section = sec
    const side = seat.startsWith('PRO') ? 'pro' : 'con'
    const label = kind === 'speech' ? [seat, h('span.muted', {}, ` · ${tid.slice(seat.length).trim()}`)]
      : kind === 'question' ? [`${seat} asks`] : [`${seat} answers`]
    const t = { id: tid, seat, kind, person, text: '', sentences: [], item: null }
    t.headEl = h('div.turn-head', {}, ...label, person ? h('span.muted', {}, ' (you)') : null)
    t.body = h('div.turn-body')
    t.foot = h('div.turn-foot')
    t.el = h(`article.turn.${side}${kind === 'speech' ? '' : '.short'}${person ? '' : '.writing'}`, {}, t.headEl, t.body, t.foot)
    transcript.append(t.el)
    turns.push(t)
    return t
  }

  const settle = (item) => {
    let t = [...turns].reverse().find((x) => x.seat === item.seat && !x.item)
    if (!t) t = newTurn({ id: item.kind === 'speech' ? `${item.seat} ${item.name}` : `${item.name}: ${item.seat} ${item.kind}`,
                          seat: item.seat, kind: item.kind, person: seats[item.seat] === 'human' })
    t.item = item
    t.el.classList.remove('writing')
    if (item.kind === 'question' && item.to) t.headEl.firstChild.textContent = `${item.seat} asks ${item.to}`
    const spoken = t.text === item.text ? t.sentences : []          // the words heard are the transcript's, so they line up
    clear(t.body).append(...renderText(item.text, { sentences: spoken, quotes: item.quotes || [], onCard: openCard }))
    t.foot.textContent = footer(item)
    cards.quoted(item.quotes)
  }

  const note = (item) => transcript.append(h('aside.note', {},
    h('strong', {}, `Note from ${item.seat} for the ${item.before}`), h('span.muted', {}, ' (only their partner sees it)'), h('br'), item.text))

  // ------------------------------------------------------------------ results
  const ballot = (b) => results.append(h('div.gap', {},
    h('p', {}, h('strong', {}, b.judge.replace(/^ollama:/, '')), b.winner ? ` votes ${b.winner.toUpperCase()}. ` : ': no verdict. ',
      b.reason || b.error || ''),
    (b.points || []).length ? h('p.small.muted', {}, 'Speaker points: ' + b.points.map((p) => `${p.speaker} ${p.points}`).join(', ')) : null))

  const finish = async (r) => {
    clear(results)
    const winner = r.winner ? `${r.winner.toUpperCase()} wins` : r.error ? `The round stopped: ${r.error}` : (r.ballots || []).length ? 'No verdict' : 'Practice round: no judge'
    results.append(h('h2', {}, 'Verdict'), h('p.verdict', {}, winner))
    for (const b of r.ballots || []) ballot(b)
    if (r.metrics?.all) results.append(h('div.gap', {}, h('h2', {}, 'Citations and speed'), metricsTable(r.metrics)))
    if (r.voice) results.append(h('div.gap', {}, h('h2', {}, 'Spoken'), h('p', {}, voiceSummary(r.voice))))
    const saved = await api('GET', `/debates/${id}`).catch(() => null)
    if (saved?.recording) results.append(await recording(saved))
  }

  // ------------------------------------------------------------------ a finished round
  if (!data.live) {
    drawHead()
    status.textContent = ''
    cards.set(data.card_texts || [])
    const shown = [...(data.transcript || []), ...(data.notes || [])].sort((a, b) => a.segment - b.segment)
    for (const e of shown) (e.kind === 'note' ? note(e) : settle(e))
    if (data.unfinished) {
      drawHead([resumeButton(id, () => roundPage(root, id, signal), (msg) => { status.textContent = msg || 'Resuming…' })])
      status.textContent = data.paused || CUT_OFF
      return
    }
    await finish(data)
    return
  }

  // ------------------------------------------------------------------ a live round
  const stopBtn = h('button.link', { onclick: async () => { stopBtn.disabled = true; await api('POST', `/debates/${id}/stop`).catch(() => {}) } }, 'Stop the round')
  const muteBtn = h('button.link', { onclick: () => { player.setMuted(!player.muted); tellSound(); muteBtn.textContent = player.muted ? 'Unmute' : 'Mute' } },
    player.muted ? 'Unmute' : 'Mute')
  const listenBtn = h('button.action', { hidden: true, onclick: async () => { await player.unlock(); listenBtn.hidden = true; tellSound(); catchUp() } }, 'Listen')
  drawHead([listenBtn, muteBtn, stopBtn])
  const joined = Date.now() / 1000
  // The latest turn's sentences, voiced before this page was allowed to play sound: Listen plays that turn from its
  // first sentence, even if the page was opened halfway through it. Once it has been answered, it's past.
  let missed = []
  const catchUp = () => {
    for (const e of missed) { toHear.add(e.n); player.add(e, authed) }
    missed = []
  }
  let told = null
  /** Tell the server whether this page plays sound: a voice that is paid for keeps quiet while no page does. */
  const tellSound = (again = false) => {
    const on = player.audible
    if (!speaks || (on === told && !again)) return
    told = on
    api('POST', `/debates/${id}/sound`, { page: PAGE, on }).catch(() => { told = null })
  }
  let speaks = false
  const toHear = new Set()              // sentences written that should be heard before a person speaks
  const heardAll = () => new Promise((resolve) => {
    const since = Date.now()
    const check = () => ((!player.unlocked || !toHear.size || Date.now() - since > 90_000) ? resolve() : setTimeout(check, 150))
    check()
  })
  let waitingFor = null
  // While a model reads its cards and the round so far, nothing can be heard yet: say so, and count the seconds.
  let preparing = null
  const prepare = (e) => {
    clearInterval(preparing?.timer)
    preparing = { id: e.id, since: preparing?.id === e.id ? preparing.since : Date.now(), who: `${e.seat} (${String(seats[e.seat] || 'the model').replace(/^ollama:/, '')})` }
    const what = turns.filter((x) => x.item).length ? (cardsNow ? 'its cards and the round so far' : 'the round so far') : (cardsNow ? 'its cards' : 'the motion')
    const tick = () => { status.textContent = `${preparing.who} is reading ${what}… ${Math.round((Date.now() - preparing.since) / 1000)} s` }
    tick()
    preparing.timer = setInterval(tick, 1000)
  }
  const prepared = (tid) => {
    if (!preparing || (tid && preparing.id !== tid)) return
    clearInterval(preparing.timer)
    preparing = null
  }
  let cardsNow = 0
  signal.addEventListener('abort', () => prepared())

  // The server hears at once when a turn begins to be heard (the next may then be written), and of the sentences
  // after it all together, with how long ago each began.
  const begun = []
  let turnHeard = null
  let tellTimer = null
  const tellPlayed = () => {
    clearTimeout(tellTimer)
    if (!begun.length) return
    const ago = (x) => [x.n, Math.min(600, (Date.now() - x.t) / 1000)]
    const rest = begun.splice(0, begun.length).map(ago)
    const [n, since] = rest.pop()
    api('POST', `/debates/${id}/played`, { n, ago: since, before: rest }).catch(() => {})
  }
  player.onstart = (item) => {
    begun.push({ n: item.n, t: Date.now() })
    clearTimeout(tellTimer)
    if (item.id !== turnHeard && !String(item.id).startsWith('announce ')) { turnHeard = item.id; tellPlayed() }
    else tellTimer = setTimeout(tellPlayed, begun.length > 100 ? 0 : 15_000)
    root.querySelectorAll('.speaking').forEach((x) => x.classList.remove('speaking'))
    root.querySelectorAll(`[data-n="${item.n}"]`).forEach((x) => x.classList.add('speaking'))
  }
  player.onend = (item) => {
    toHear.delete(item.n)
    root.querySelectorAll(`[data-n="${item.n}"]`).forEach((x) => x.classList.remove('speaking'))
  }
  signal.addEventListener('abort', () => { clearTimeout(tellTimer); player.onstart = player.onend = null; player.reset() })

  const handle = (e) => {
    switch (e.event) {
      case 'start':
        Object.assign(seats, e.seats)
        speaks = e.speak
        cards.set(e.cards || [])
        if (e.per_turn) { cards.note = `Each turn gets the ${e.per_turn} of ${e.pool} cards that best fit it; they appear here as it starts.`; cards.draw() }
        listenBtn.hidden = !speaks || player.unlocked
        drawHead([listenBtn, muteBtn, stopBtn])
        tellSound()
        break
      case 'resumed': {                 // the finished turns stand; whatever else was under way starts again
        prepared()
        if (turnUi) draft = { seat: waitingFor?.seat, text: turnUi.text() }
        closeTurn()
        toHear.clear()
        clear(transcript)
        clear(results)
        turns.length = 0
        section = null
        Object.assign(seats, e.seats)
        speaks = e.speak
        listenBtn.hidden = !speaks || player.unlocked
        drawHead([listenBtn, muteBtn, stopBtn])
        for (const x of e.items.filter((i) => i.segment !== undefined).sort((a, b) => a.segment - b.segment)) (x.kind === 'note' ? note(x) : settle(x))
        for (const b of e.items.filter((i) => i.judge)) ballot(b)
        tellSound(true)                 // the server that goes on with it doesn't know
        break
      }
      case 'paused':                    // nobody was here, a turn was left open, or a day's money is spent: it can go on later
        prepared()
        if (turnUi) draft = { seat: waitingFor?.seat, text: turnUi.text() }
        closeTurn()
        status.textContent = e.why
        break
      case 'silent':                    // muted before it was voiced: nobody waits to hear it
        toHear.delete(e.n)
        break
      case 'queued':                    // every seat on the server is taken: it starts when one frees up
        status.textContent = e.position > 1 ? `Waiting for a free seat: ${e.position - 1} ${e.position === 2 ? 'round is' : 'rounds are'} ahead of this one…`
          : 'Waiting for a free seat: this round is next…'
        break
      case 'status':
        if (/preparing/.test(e.text) && preparing) break        // the counting status says it better
        prepared()
        status.textContent = e.text
        break
      case 'turn':
        if (e.kind === 'note') { status.textContent = `${e.seat} is writing a note to their partner…`; break }
        newTurn(e)
        cardsNow = 0
        if (e.person) { prepared(); status.textContent = `Your turn, ${e.seat}.` } else prepare(e)
        break
      case 'cards':
        cards.add(e.cards, e.seat)
        cardsNow = e.cards.length
        if (preparing?.id === e.id) prepare(e)
        break
      case 'announce':
        if (e.n !== null && e.n !== undefined && e.at >= joined - 3) toHear.add(e.n)
        break
      case 'say': {
        const t = turns.findLast((x) => x.id === e.id)
        if (!t) break
        if (preparing?.id === e.id) { prepared(e.id); status.textContent = `${e.seat} is speaking…` }
        const start = t.text.length
        t.text += e.text
        if (e.n !== null && e.n !== undefined) {
          t.sentences.push({ n: e.n, start, end: t.text.length })
          if (e.at >= joined - 3) toHear.add(e.n)
        }
        t.body.append(h('span', { dataset: e.n !== null && e.n !== undefined ? { n: e.n } : {} }, e.text))
        break
      }
      case 'done':
        prepared(e.id)
        turns.findLast((x) => x.id === e.id)?.el.classList.remove('writing')
        break
      case 'audio':
        if (player.unlocked && e.at >= joined - 3) player.add(e, authed)     // live sound only: not a replay of the past
        else {
          toHear.delete(e.n)
          if (!player.unlocked) missed = [...missed.filter((x) => x.id === e.id), e]
        }
        break
      case 'item':
        if (e.kind === 'note') note(e.item)
        else if (e.kind === 'ballot') { if (!results.querySelector('h2')) results.append(h('h2', {}, 'Ballots')); ballot(e.item) }
        else settle(e.item)
        break
      case 'your_turn':
        waitingFor = e
        yourTurn(e)
        break
      case 'heard':
        turnUi?.heard(e.text)
        break
      case 'transcribed':
        turnUi?.transcribed(e.text, e.stats)
        break
      case 'answered':
        missed = []
        if (waitingFor?.seat === e.seat) closeTurn()
        break
      case 'result':
        missed = []
        prepared()
        closeTurn()
        stopBtn.hidden = true
        status.textContent = e.state === 'stopped' ? 'The round was stopped.' : 'The round is over.'
        finish(e)
        break
    }
  }

  // ------------------------------------------------------------------ your turn
  let turnUi = null
  let draft = null                      // words not sent when the server stopped: back in the box when the turn opens again
  const closeTurn = () => { turnUi?.close(); turnUi = null; turnBox.hidden = true; waitingFor = null }

  function yourTurn(e) {
    turnUi?.close()
    const inner = clear(turnBox.firstChild)
    turnBox.hidden = false
    const mic = new Mic()
    let uploads = Promise.resolve()
    let listening = false
    let spokeHere = false                 // only the page that heard you sends on its own: another page following the round never does
    let left = e.seconds || 0
    let timer = null
    const autoSend = h('input', { type: 'checkbox', checked: (() => { try { return localStorage.getItem(AUTO_SEND) !== '0' } catch { return true } })() })
    autoSend.onchange = () => { try { localStorage.setItem(AUTO_SEND, autoSend.checked ? '1' : '0') } catch { /* fine */ } }
    const words = h('textarea', { placeholder: e.listen ? 'What you say appears here; change it if Whisper misheard, then send.' : 'Type your turn.' })
    if (draft?.seat === e.seat) words.value = draft.text
    draft = null
    const heardLine = h('p.heard.muted')
    const problem = h('p.error.small', { hidden: true })
    const clock = h('div.clock', {}, e.seconds ? seconds(left) : '')
    const meter = h('div.meter', {}, h('div'))
    const micBtn = h('button.action', { type: 'button', hidden: !e.listen }, 'Start speaking')
    const hint = h('p.small.muted')
    const send = h('button.action', { type: 'button' }, 'Send')

    const say = (msg) => { problem.textContent = msg; problem.hidden = !msg }
    const tick = () => {
      left -= 1
      clock.textContent = seconds(Math.max(0, left))
      clock.classList.toggle('low', left <= 15)
      if (left <= 0 && listening) stopListening()
    }
    const startListening = async () => {
      say('')
      try {
        await mic.start(
          (pcm) => { uploads = uploads.then(() => api('POST', `/debates/${id}/mic`, pcm, { raw: true })).catch((err) => say(err.message)) },
          (level) => { meter.firstChild.style.width = `${Math.min(100, level * 600)}%` })
      } catch (err) {
        say(err.name === 'NotAllowedError' ? 'The browser wasn’t allowed to use the microphone. Allow it (the icon in the address bar), or type your turn.' : err.message)
        return
      }
      listening = true
      spokeHere = true
      micBtn.textContent = 'Done'
      hint.textContent = 'Listening. Your words appear as you pause.'
      if (e.seconds && !timer) timer = setInterval(tick, 1000)
    }
    async function stopListening() {
      if (!listening) return
      listening = false
      micBtn.disabled = true
      micBtn.textContent = 'Writing it down…'
      clearInterval(timer)
      timer = null
      await mic.stop()
      meter.firstChild.style.width = '0'
      await uploads
      if (mic.loudest < 0.002) say('The microphone sent only silence. Check that the browser and macOS let it use the microphone, or type your turn.')
      await api('POST', `/debates/${id}/mic/done`).catch((err) => say(err.message))
    }
    micBtn.onclick = () => (listening ? stopListening() : startListening())
    send.onclick = async () => {
      const text = words.value.trim()
      if (!text) { say(e.listen ? 'Nothing to send yet: speak, or type your turn.' : 'Type your turn first.'); return }
      send.disabled = true
      try { await api('POST', `/debates/${id}/answer`, { text, turn_id: e.turn_id }) } catch (err) {
        if (err.status === 409) { say('This turn was already answered (perhaps from another page following the round).'); return }
        say(err.message); send.disabled = false
      }
    }

    inner.append(
      h('div.gap', {}, h('div.turn-head', {}, `Your turn, ${e.seat}`), h('p', {}, e.ask),
        ...(e.notes || []).map((n) => h('p.note', {}, h('strong', {}, 'Your partner’s note: '), n)),
        heardLine, words, problem,
        h('div.row', {}, send, e.listen ? h('label.checks.small', {}, autoSend, 'Send as soon as it’s written down') : null)),
      h('div.gap', {}, clock, e.listen ? meter : null, micBtn, hint))

    turnUi = {
      heard: (text) => { heardLine.textContent = `${heardLine.textContent} ${text}`.trim() },
      transcribed: (text, stats) => {
        micBtn.disabled = false
        micBtn.textContent = 'Speak again'
        heardLine.textContent = ''
        if (text) words.value = `${words.value.trim()} ${text}`.trim()
        if (!text) {
          if (!problem.textContent) say(stats?.silent ? 'Nothing came from the microphone. Check its permission, or type your turn.' : 'Nothing was understood. Try again, closer to the microphone, or type.')
          return
        }
        hint.textContent = `Written down: ${stats?.audio_s ?? '?'} s of speech, ready ${stats?.ready_after_s ?? '?'} s after you stopped.`
        if (autoSend.checked && spokeHere) send.click()
      },
      text: () => words.value,
      close: () => { clearInterval(timer); if (listening) mic.stop() },
    }

    // Hear the other side out before speaking: the microphone waits for the last sentence.
    if (e.listen) {
      if (toHear.size && player.unlocked) {
        micBtn.disabled = true
        hint.textContent = 'Waiting for the last speaker to finish…'
        heardAll().then(() => { if (turnUi) { micBtn.disabled = false; hint.textContent = 'Press Start speaking when you’re ready.' } })
      } else hint.textContent = 'Press Start speaking when you’re ready.'
    } else words.focus()
  }

  // If the server stops, this page waits for it; once it's back, the round goes on here from the last event seen.
  let next = 0
  const onLost = () => { prepared(); status.textContent = 'The server isn’t answering. Trying again…' }
  while (['gone', 'paused'].includes(await follow(id, (e) => { if (e.seq >= 0) next = e.seq + 1; handle(e) }, { after: next, signal, onLost }))) {
    prepared()
    const now = await api('GET', `/debates/${id}`).catch(() => null)
    if (signal.aborted) return
    if (now?.live) continue
    if (!now?.unfinished) { status.textContent = 'This round is no longer running on the server. Reload to read it.'; return }
    await new Promise((resolve) => {
      drawHead([resumeButton(id, resolve, (msg) => { status.textContent = msg || 'Resuming…' })])
      status.textContent = now.paused || CUT_OFF
    })
    drawHead([listenBtn, muteBtn, stopBtn])
  }
}

// ------------------------------------------------------------------ results helpers

function metricsTable(m) {
  const rows = [['All', m.all], ...Object.entries(m.by_seat || {})]
  const f = (x) => (x === null || x === undefined ? '–' : x)
  return h('table', {},
    h('thead', {}, h('tr', {}, ...['Seat', 'Tokens', 'Quoted from cards', 'Quotes exact / normalized / repaired', 'No card holds', 'Cards', 'Numbers from no card', 'Seconds', 'Tokens/s', 'First token (s)']
      .map((x, k) => h(`th${k ? '.n' : ''}`, {}, x)))),
    h('tbody', {}, ...rows.map(([name, x]) => h('tr', {},
      h('td', {}, name), h('td.n', {}, f(x.tokens)), h('td.n', {}, `${f(x.cited_tokens)} (${Math.round((x.cited_share || 0) * 100)}%)`),
      h('td.n', {}, `${f(x.quotes_exact)} / ${f(x.quotes_normalized)} / ${f(x.quotes_repaired)}`), h('td.n', {}, f(x.quotes_rejected)),
      h('td.n', {}, f(x.cards_cited)), h('td.n', {}, f(x.unsourced_numbers)), h('td.n', {}, f(x.seconds)),
      h('td.n', {}, f(x.tokens_per_s)), h('td.n', {}, f(x.first_token_s))))))
}

function voiceSummary(v) {
  const longest = (v.longest_silences || [])[0]
  return `${v.audio_s} s of speech in ${v.sentences} sentences, voiced ${v.synth_x_realtime ?? '?'}× faster than it is spoken. ` +
    `The first sound came ${v.first_sound_s ?? '?'} s after the first turn began, and listeners waited ${v.silence_s} s in all for a model` +
    (longest ? ` (longest ${longest.seconds} s, before ${longest.before}).` : '.')
}

async function recording(saved) {
  const box = h('div.gap', {}, h('h2', {}, 'Recording'))
  try {
    const audio = h('audio', { controls: true, preload: 'metadata' })
    audio.src = URL.createObjectURL(await (await authed(saved.recording)).blob())
    const line = h('p.muted')
    if (saved.captions) {
      const track = h('track', { kind: 'captions', srclang: 'en', label: 'Transcript', default: true })
      track.src = URL.createObjectURL(new Blob([await (await authed(saved.captions)).text()], { type: 'text/vtt' }))
      audio.append(track)
      track.addEventListener('cuechange', () => {
        const cue = track.track.activeCues?.[0]
        line.textContent = cue ? cue.text.replace(/<v ([^>]+)>/, '$1: ') : ''
      })
      track.track.mode = 'hidden'
    }
    box.append(audio, line)
  } catch (e) {
    box.append(h('p.muted', {}, `The recording couldn’t be loaded: ${e.message}`))
  }
  return box
}
