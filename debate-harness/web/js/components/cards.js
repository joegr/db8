/**
 * The round's cards. Opening one shows its text with every span this round quoted from it underlined: the other
 * end of the one-to-one map from spoken words to card words.
 */
import { clear, h } from '../lib/dom.js'

export class Cards {
  constructor(el, onOpen) {
    this.el = el
    this.cards = new Map()
    this.used = new Map()            // card id -> [[start16, end16]]
    this.open = null
    this.onOpen = onOpen
    this.now = new Set()             // the cards given to the turn under way
    this.note = 'No cards this round: arguments only.'
  }

  /** A turn's own cards, as it starts: added to those shown, and marked as the ones in play. */
  add(cards, seat) {
    for (const c of cards) this.cards.set(c.id, c)
    this.now = new Set(cards.map((c) => c.id))
    this.seat = seat
    this.draw()
  }

  set(cards) {
    this.cards = new Map(cards.map((c) => [c.id, c]))
    this.draw()
  }

  /** Record a turn's quotes (positions in each card, in UTF-16). */
  quoted(quotes) {
    for (const q of quotes || []) {
      if (!this.used.has(q.card)) this.used.set(q.card, [])
      this.used.get(q.card).push([q.card_start, q.card_end])
    }
    this.draw()
  }

  show(id) {
    this.open = id
    this.draw()
    this.el.querySelector(`[data-card="${id}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }

  draw() {
    clear(this.el)
    this.el.append(h('h2', {}, `Cards (${this.cards.size})`))
    if (!this.cards.size) this.el.append(h('p.muted.small', {}, this.note))
    else if (this.now.size) this.el.append(h('p.muted.small', {}, `Marked: the cards ${this.seat} has now.`))
    const order = [...this.cards.values()].sort((a, b) => this.now.has(b.id) - this.now.has(a.id))
    for (const c of order) {
      const n = (this.used.get(c.id) || []).length
      const open = this.open === c.id
      this.el.append(h(`article.card${open ? '.open' : ''}${this.now.has(c.id) ? '.now' : ''}`, { dataset: { card: c.id } },
        h('div.card-tag', { onclick: () => { this.open = open ? null : c.id; this.draw() } },
          `#${c.id} `, c.title || 'Untitled', n ? h('span.muted', {}, ` · quoted ${n}×`) : null),
        h('div.card-cite', {}, c.cite || ''),
        open ? h('div.card-text', {}, ...marked(c.text, this.used.get(c.id) || [])) : null,
        open && c.url ? h('div.small', {}, h('a', { href: c.url, target: '_blank', rel: 'noopener noreferrer' }, 'Source')) : null))
    }
  }
}

function marked(text, spans) {
  const cuts = [...new Set([0, text.length, ...spans.flat()])].sort((a, b) => a - b)
  const out = []
  for (let k = 0; k + 1 < cuts.length; k++) {
    const [a, b] = [cuts[k], cuts[k + 1]]
    const used = spans.some(([x, y]) => x <= a && b <= y)
    out.push(used ? h('span.used', {}, text.slice(a, b)) : text.slice(a, b))
  }
  return out
}
