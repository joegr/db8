/** Every round on this server, newest first: the one going on, then the saved ones. */
import { api } from '../lib/api.js'
import { ago, clear, h } from '../lib/dom.js'

export async function roundsPage(root) {
  clear(root).className = 'page stack'
  const { live, rounds } = await api('GET', '/debates')
  const list = h('ul.rounds')
  if (live) list.append(h('li', {}, h('span.live-dot', {}), h('a', { href: `#/debates/${live.id}` }, live.motion),
    h('div.small.muted', {}, `${live.format.toUpperCase()} · going on now · ${live.state}`)))
  for (const r of rounds) {
    if (live && r.id === live.id) continue
    const result = r.winner ? `${r.winner.toUpperCase()} won` : r.error ? 'stopped by an error' : r.finished ? 'no verdict' : 'unfinished'
    list.append(h('li', {}, h('a', { href: `#/debates/${r.id}` }, r.motion || r.id),
      h('div.small.muted', {}, [ago(r.id), (r.format || '').toUpperCase(), `PRO ${r.pro} v CON ${r.con}`, `${r.turns} turns`, result,
        r.recording ? 'recorded' : null].filter(Boolean).join(' · '))))
  }
  root.append(h('section.gap', {}, h('h1', {}, 'Rounds'), rounds.length || live ? list : h('p.muted', {}, 'No rounds yet.')))
}
