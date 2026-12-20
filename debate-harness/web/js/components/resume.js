/** Going on with a round the server stopped in the middle of (it's kept in Redis). */
import { api } from '../lib/api.js'
import { h } from '../lib/dom.js'
import { player } from '../lib/player.js'

/** A Resume button: `then` runs once the round is going again, `say` gets what went wrong, in words. */
export function resumeButton(id, then, say) {
  const btn = h('button.action', { type: 'button', onclick: async () => {
    btn.disabled = true
    say('')
    try {
      await player.unlock()                 // this click is what lets the page play sound
      await api('POST', `/debates/${id}/resume`)
    } catch (e) {
      const live = e.status === 409 ? (await api('GET', '/debates').catch(() => null))?.live : null
      if (live?.id !== id) {                // else another page resumed it first: just follow it
        say(live ? `Another round is going on (${live.motion}). Stop it first.` : e.message)
        btn.disabled = false
        return
      }
    }
    then()
  } }, 'Resume')
  return btn
}
