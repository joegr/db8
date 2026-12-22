/** Every round on this server, newest first: the one going on, then the saved ones. */
import { api } from '../lib/api.js'
import { ago, clear, h } from '../lib/dom.js'
import { resumeButton } from '../components/resume.js'

export async function roundsPage(root) {
  clear(root).className = 'page stack'
  const { live, rounds, unfinished } = await api('GET', '/debates')
  const list = h('ul.rounds')
  if (live) list.append(h('li', {}, h('span.live-dot', {}), h('a', { href: `#/debates/${live.id}` }, live.motion),
    h('div.small.muted', {}, `${live.format.toUpperCase()} · going on now · ${live.state}`)))
  const kept = new Set(unfinished.map((r) => r.id))
  for (const r of unfinished) {
    const problem = h('p.error.small', { hidden: true })
    const turns = rounds.find((x) => x.id === r.id)?.turns || 0
    list.append(h('li', {}, h('a', { href: `#/debates/${r.id}` }, r.motion),
      h('div.small.muted', {}, [ago(r.id), r.format.toUpperCase(), `PRO ${r.pro} v CON ${r.con}`, `${turns} turns`, r.paused ? 'paused' : 'cut off when the server stopped'].join(' · ')),
      r.paused ? h('div.small.muted', {}, r.paused) : null,
      h('div.row', {}, resumeButton(r.id, () => { location.hash = `#/debates/${r.id}` }, (msg) => { problem.textContent = msg; problem.hidden = !msg })), problem))
  }
  for (const r of rounds) {
    if ((live && r.id === live.id) || kept.has(r.id)) continue
    const result = r.winner ? `${r.winner.toUpperCase()} won` : r.error ? 'stopped by an error' : r.finished ? 'no verdict' : 'unfinished'
    list.append(h('li', {}, h('a', { href: `#/debates/${r.id}` }, r.motion || r.id),
      h('div.small.muted', {}, [ago(r.id), (r.format || '').toUpperCase(), `PRO ${r.pro} v CON ${r.con}`, `${r.turns} turns`, result,
        r.recording ? 'recorded' : null].filter(Boolean).join(' · '))))
  }
  root.append(h('section.gap', {}, h('h1', {}, 'Rounds'), rounds.length || unfinished.length || live ? list : h('p.muted', {}, 'No rounds yet.')))
}
