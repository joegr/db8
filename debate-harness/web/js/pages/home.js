/** A new round: the motion, the format, who sits in each seat (a model, or you), the judges, the cards, the voices. */
import { api } from '../lib/api.js'
import { auth } from '../lib/auth.js'
import { clear, h } from '../lib/dom.js'
import { player } from '../lib/player.js'

const LAST = 'debate.last'
const remembered = () => { try { return JSON.parse(localStorage.getItem(LAST) || '{}') } catch { return {} } }

export async function homePage(root) {
  clear(root).className = 'page stack'
  const [models, formats, sets, debates] = await Promise.all([
    api('GET', '/models'), api('GET', '/formats'), api('GET', '/cards'), api('GET', '/debates')])
  const last = remembered()
  const errorBox = h('p.error', { hidden: true })

  if (debates.live) {
    root.append(h('p.error', {}, h('span.live-dot', {}), auth.config.accounts ? 'Your round is going on: ' : 'A round is going on: ',
      h('a', { href: `#/debates/${debates.live.id}` }, debates.live.motion), auth.config.accounts ? '.' : '. One round runs at a time.'))
  }
  for (const r of debates.live ? [] : debates.unfinished.slice(0, 1)) {
    root.append(h('p.error', {}, r.paused ? 'A round is paused: ' : 'The server stopped in the middle of a round: ', h('a', { href: `#/debates/${r.id}` }, r.motion), '. You can resume it.'))
  }
  if (models.error) root.append(h('p.error', {}, models.error, '. Start it, then reload.'))

  const choices = models.models
  const best = choices.find((m) => /qwen3/.test(m)) || choices.find((m) => !/^demo:/.test(m)) || choices[0]
  const seatChoice = (value) => h('select', {},
    h('option', { value: 'human', selected: value === 'human' }, 'You'),
    ...choices.map((m) => h('option', { value: m, selected: value === m }, m.replace(/^ollama:/, ''))))

  const motion = h('input', { type: 'text', value: last.motion || 'We should ban mass surveillance', required: true, maxlength: 300 })
  const format = h('select', {}, ...formats.map((f) => h('option', { value: f.name, selected: f.name === (last.format || 'ld') }, f.title)))
  const formatNote = h('small')
  const pro = h('div'), con = h('div')
  const firstBox = h('label.field', {}, h('span', {}, 'Who speaks first'),
    h('select', {}, h('option', { value: 'pro' }, 'PRO'), h('option', { value: 'con' }, 'CON')))
  const judgeChoices = models.judges || choices
  const judging = last.judges || [models.judge || best]      // one, unless you chose others: each judge reads the whole round
  const judges = h('div.checks', {}, ...judgeChoices.map((m, k) => h('label', {},
    h('input', { type: 'checkbox', value: m, checked: judging.includes(m) && k < 5 }), m.replace(/^ollama:/, ''))))
  const cardSet = h('select', {}, h('option', { value: '' }, 'None: arguments only'),
    ...sets.map((s) => h('option', { value: s.name, selected: s.name === (last.cards ?? sets[0]?.name) }, `${s.name} (${s.cards} cards)`)))
  const fresh = last.per_turn === undefined          // rounds before cards were given turn by turn kept 12 in all
  const cardLimit = h('input', { type: 'number', min: 1, max: 120, value: (!fresh && last.card_limit) || 40, style: 'width:5rem' })
  const perTurn = h('input', { type: 'number', min: 0, max: 12, value: fresh ? 4 : last.per_turn, style: 'width:4rem' })
  const preview = h('ol.small.muted')
  const speak = h('input', { type: 'checkbox', checked: last.speak ?? true })
  const listen = h('input', { type: 'checkbox', checked: last.listen ?? true })
  const speed = h('input', { type: 'range', min: 0.6, max: 1.8, step: 0.1, value: last.voice_speed || 1 })
  const speedOut = h('span.muted', {}, `${speed.value}×`)
  speed.oninput = () => { speedOut.textContent = `${speed.value}×` }

  const drawSeats = () => {
    const f = formats.find((x) => x.name === format.value)
    const n = f.team_size
    for (const [box, side, fallback] of [[pro, 'pro', best || 'human'], [con, 'con', 'human']]) {
      clear(box).append(h('h3', {}, side.toUpperCase(), side === 'pro' ? ' (for the motion)' : ' (against)'))
      for (let k = 0; k < n; k++) box.append(seatChoice((last[side] || [])[k] || fallback))
    }
    firstBox.hidden = !f.coin_toss
    const speeches = f.segments.filter((s) => s.kind === 'speech')
    formatNote.textContent = `${speeches.length} speeches, ${f.segments.length - speeches.length - f.segments.filter((s) => s.kind === 'huddle').length} cross-examinations; ` +
      `${f.team_size === 1 ? 'one speaker' : 'two speakers'} a side.`
  }
  format.onchange = drawSeats
  drawSeats()

  const showPreview = async () => {
    clear(preview)
    if (!cardSet.value) return
    try {
      const r = await api('GET', `/cards/${encodeURIComponent(cardSet.value)}?motion=${encodeURIComponent(motion.value)}&k=${cardLimit.value}`)
      preview.append(...r.cards.slice(0, 6).map((c) => h('li', {}, `#${c.id} ${c.title}`)))
      if (r.cards.length > 6) preview.append(h('li', {}, `…and ${r.cards.length - 6} more`))
    } catch (e) { preview.append(h('li', {}, e.message)) }
  }
  cardSet.onchange = showPreview
  cardLimit.onchange = showPreview
  motion.onchange = showPreview
  showPreview()

  const bodyNow = () => ({
    motion: motion.value.trim(), format: format.value,
    pro: [...pro.querySelectorAll('select')].map((s) => s.value),
    con: [...con.querySelectorAll('select')].map((s) => s.value),
    judges: [...judges.querySelectorAll('input:checked')].map((i) => i.value),
    first: firstBox.querySelector('select').value, cards: cardSet.value || null,
    card_limit: +cardLimit.value, per_turn: +perTurn.value, speak: speak.checked, listen: listen.checked, voice_speed: +speed.value,
  })
  // While you fill in the form, the model reads the first speech's prompt, so the round starts speaking sooner.
  let warmTimer = null
  const warmSoon = () => {
    clearTimeout(warmTimer)
    warmTimer = setTimeout(() => { if (motion.value.trim().length >= 3) api('POST', '/debates/warm', bodyNow()).catch(() => {}) }, 900)
  }

  const start = h('button.action', { type: 'submit' }, 'Start the round')
  const form = h('form.gap', {
    onsubmit: async (ev) => {
      ev.preventDefault()
      errorBox.hidden = true
      const body = bodyNow()
      try { localStorage.setItem(LAST, JSON.stringify(body)) } catch { /* fine */ }
      start.disabled = true
      try {
        if (body.speak) await player.unlock()        // this click is what lets the page play sound
        const r = await api('POST', '/debates', { ...body, sound: !player.muted })
        location.hash = `#/debates/${r.id}`
      } catch (e) {
        errorBox.textContent = e.status === 409 ? `${e.message}. Open it, or stop it first.` : e.message
        errorBox.hidden = false
        start.disabled = false
      }
    },
  },
  h('label.field', {}, h('span', {}, 'Motion'), motion),
  h('label.field', {}, h('span', {}, 'Format'), format, formatNote),
  h('div.seats', {}, pro, con),
  firstBox,
  h('div.field', {}, h('span', {}, 'Judges'), judgeChoices.length ? judges : h('p.muted', {}, 'No models to judge.'),
    h('small', {}, 'None checked: nobody wins, the round is only for practice.')),
  h('div.field', {}, h('span', {}, 'Evidence'),
    h('div.row', {}, cardSet, h('span', {}, 'the'), cardLimit, h('span', {}, 'cards most relevant to the motion')),
    h('div.row', {}, h('span', {}, 'Each turn gets the'), perTurn, h('span', {}, 'that best fit it')),
    h('small', {}, 'Fewer cards a turn: a shorter prompt, so the model starts speaking sooner. 0 gives every turn all of them.'),
    preview),
  h('div.field', {}, h('span', {}, 'Voices'),
    h('div.checks', {},
      h('label', {}, speak, 'Read the models’ turns aloud'),
      h('label', {}, listen, 'Speak my turns (else type them)')),
    h('div.row.small', {}, 'Voice speed', speed, speedOut)),
  sentTo(models.sent_to),
  errorBox,
  h('div.row', {}, start),
  auth.me ? h('p.small.muted', {}, `${auth.me.rounds_today} of your ${auth.me.rounds_per_day} rounds today.`) : null,
  debates.memory.ok ? null : h('p.small.muted', {}, `If the server stops, this round can’t be resumed: ${debates.memory.why}.`))

  root.append(h('section.gap', {}, h('h1', {}, 'New round'), form))
  form.addEventListener('change', warmSoon)
  motion.addEventListener('input', warmSoon)
  warmSoon()
}

/** Before anyone starts: who outside this server gets the round's words and voices (GET /api/models says). */
function sentTo(to) {
  if (!to) return null
  const parts = []
  const list = (xs) => xs.length > 1 ? `${xs.slice(0, -1).join(', ')} and ${xs.at(-1)}` : xs[0]
  if (to.text?.length) parts.push(`The round’s words, yours included, go to ${list(to.text)}, whose models write the other turns.`)
  if (to.voice) parts.push(`When you speak a turn, your voice goes to ${to.voice} to be written down.`)
  if (to.speech) parts.push(`The models’ turns are spoken by ${to.speech}.`)
  return parts.length ? h('p.small.muted', {}, parts.join(' ')) : null
}
