/**
 * Follow a live round's log: the server sends it as server-sent events, numbered from 0. Read with fetch rather than
 * EventSource so the request can carry the API's headers. If the connection drops, it picks up again from the next
 * number, so nothing is missed or seen twice; onLost() is called while the server doesn't answer. Resolves when the
 * round ends ('ended'), pauses ('paused': the server closes the log there) or is gone ('gone').
 */
import { headers } from './api.js'

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

export async function follow(id, onEvent, { after = 0, signal, onLost } = {}) {
  let seq = after
  let tries = 0
  let paused = false                    // the last thing the log says is that the round paused
  while (!signal?.aborted) {
    try {
      const res = await fetch(`/api/debates/${id}/events?after=${seq}`, { headers: headers(), signal })
      if (res.status === 404) return 'gone'
      if (!res.ok) throw new Error(`${res.status}`)
      const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
      let buf = ''
      for (;;) {
        const { value, done } = await reader.read()
        if (done) break
        buf += value
        let cut
        while ((cut = buf.indexOf('\n\n')) >= 0) {
          const block = buf.slice(0, cut)
          buf = buf.slice(cut + 2)
          const data = block.split('\n').filter((l) => l.startsWith('data: ')).map((l) => l.slice(6)).join('\n')
          if (!data) continue
          const e = JSON.parse(data)
          if (e.seq >= 0) seq = e.seq + 1        // a "queued" notice (-1) is not part of the log
          tries = 0
          paused = e.event === 'paused'
          onEvent(e)
          if (e.event === 'result') return 'ended'
        }
      }
    } catch (err) {
      if (signal?.aborted) return 'aborted'
    }
    if (paused) return 'paused'
    if (tries >= 2) onLost?.()
    await sleep(Math.min(5000, 400 * 2 ** tries++))
  }
  return 'aborted'
}
