/**
 * A turn's text, drawn so two things can be seen in it at once:
 *  - its sentences, as spoken (each piece knows its sentence number, so the one being heard can be underlined), and
 *  - its quotes, the card's own words, one to one: each underlined quote opens its card at exactly those words.
 * Sentences are the "say" events, in order: together they are the turn's text, character for character, because the
 * server only ever speaks the transcript. Quote positions come from the server in UTF-16, as JavaScript counts.
 */
import { h } from '../lib/dom.js'

const CARD_REF = /\[#(\d+)\]/g

/** sentences: [{n, start, end}] in the text; quotes: [{start16, end16, card, marker, how}] */
export function renderText(text, { sentences = [], quotes = [], rejected = [], onCard }) {
  const cuts = new Set([0, text.length])
  for (const s of sentences) { cuts.add(s.start); cuts.add(s.end) }
  for (const q of quotes) { cuts.add(q.start16); cuts.add(q.end16) }
  const points = [...cuts].filter((x) => x >= 0 && x <= text.length).sort((a, b) => a - b)
  const out = []
  for (let k = 0; k + 1 < points.length; k++) {
    const a = points[k], b = points[k + 1]
    if (a === b) continue
    const s = sentences.find((x) => x.start <= a && b <= x.end)
    const q = quotes.find((x) => x.start16 <= a && b <= x.end16)
    const piece = text.slice(a, b)
    const attrs = s ? { dataset: { n: s.n } } : {}
    if (q) {
      out.push(h('span.q', { ...attrs, title: `Card #${q.card}: its exact words${q.how === 'repaired' ? ' (repaired)' : ''}`,
                             onclick: () => onCard?.(q.card) }, piece))
      if (b === q.end16 && q.marker) out.push(ref(q.card, onCard))        // “…” [#12]: the number was taken off with the quote
    } else {
      out.push(...withRefs(piece, attrs, onCard))
    }
  }
  return out
}

function ref(card, onCard) {
  return h('a.cardref', { href: `#card-${card}`, onclick: (e) => { e.preventDefault(); onCard?.(+card) } }, `#${card}`)
}

/** Plain text with any "[#12]" left in it made into links to the card. */
function withRefs(piece, attrs, onCard) {
  const out = []
  let last = 0
  for (const m of piece.matchAll(CARD_REF)) {
    if (m.index > last) out.push(h('span', attrs, piece.slice(last, m.index)))
    out.push(ref(m[1], onCard))
    last = m.index + m[0].length
  }
  if (last < piece.length) out.push(h('span', attrs, piece.slice(last)))
  return out
}

/** The line under a finished turn: length, time, and how much of it is the cards' words. */
export function footer(e) {
  const bits = [`${e.words} words`, `${e.seconds} s`]
  if (e.cut) bits.push('cut at the limit')
  const c = e.citation
  if (c) {
    bits.push(`${c.cited_tokens} of ${c.tokens} tokens quoted from cards`)
    if (c.quotes_rejected) bits.push(`${c.quotes_rejected} quote${c.quotes_rejected > 1 ? 's' : ''} no card holds`)
    if (c.unsourced_numbers) bits.push(`${c.unsourced_numbers} number${c.unsourced_numbers > 1 ? 's' : ''} from no card`)
  }
  const sp = e.speed
  if (sp?.output_tokens && sp.seconds) bits.push(`${(sp.output_tokens / sp.seconds).toFixed(1)} tokens/s`)
  if (sp?.first_token_s != null) bits.push(`first token ${sp.first_token_s} s`)
  return bits.join(' · ')
}
