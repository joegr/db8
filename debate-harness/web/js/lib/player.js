/**
 * Plays a round's sentences, in order, back to back, as the server voices them: one AudioContext for the page,
 * scheduled ahead so there's no gap between sentences, and a short pause when the speaker changes. Browsers only
 * play sound after a click, so unlock() is called from one (Start, or Listen).
 */
const BETWEEN_TURNS = 0.6
const MUTED_KEY = 'debate.muted'

export class Player {
  constructor() {
    this.ctx = null
    this.fifo = []
    this.endAt = 0
    this.lastSeat = null
    this.pumping = false
    this.onstart = null           // (item) when a sentence starts to be heard
    this.muted = (() => { try { return localStorage.getItem(MUTED_KEY) === '1' } catch { return false } })()
  }

  /** Whether what is added now would be heard. */
  get audible() { return this.unlocked && !this.muted }

  get unlocked() { return !!this.ctx && this.ctx.state === 'running' }

  async unlock() {
    if (!this.ctx) {
      this.ctx = new AudioContext()
      this.gain = this.ctx.createGain()
      this.gain.gain.value = this.muted ? 0 : 1
      this.gain.connect(this.ctx.destination)
    }
    await this.ctx.resume()
  }

  setMuted(m) {
    this.muted = m
    try { localStorage.setItem(MUTED_KEY, m ? '1' : '0') } catch { /* fine */ }
    if (this.gain) this.gain.gain.value = m ? 0 : 1
  }

  /** Queue a sentence: { n, seat, url }. Fetching and decoding start now; playing waits its turn. */
  add(item, fetchAudio) {
    if (!this.ctx) return
    const decoded = fetchAudio(item.url).then((r) => r.arrayBuffer()).then((b) => this.ctx.decodeAudioData(b)).catch(() => null)
    this.fifo.push({ ...item, decoded })
    this.pump()
  }

  async pump() {
    if (this.pumping) return
    this.pumping = true
    try {
      while (this.fifo.length) {
        const item = this.fifo[0]
        const buffer = await item.decoded
        this.fifo.shift()
        if (!buffer) continue
        const now = this.ctx.currentTime
        let at = Math.max(now + 0.05, this.endAt)
        if (this.lastSeat !== null && item.seat !== this.lastSeat && this.endAt > now) at += BETWEEN_TURNS
        const src = this.ctx.createBufferSource()
        src.buffer = buffer
        src.connect(this.gain)
        src.start(at)
        this.endAt = at + buffer.duration
        this.lastSeat = item.seat
        setTimeout(() => this.onstart?.(item), Math.max(0, (at - this.ctx.currentTime) * 1000))
        setTimeout(() => this.onend?.(item), Math.max(0, (this.endAt - this.ctx.currentTime) * 1000))
      }
    } finally {
      this.pumping = false
    }
  }

  /** Whether anything is still to be heard. */
  get busy() { return !!this.ctx && (this.fifo.length > 0 || this.ctx.currentTime < this.endAt - 0.02) }

  /** Resolves once everything queued so far has been heard. */
  drained() {
    return new Promise((resolve) => {
      const check = () => (this.busy ? setTimeout(check, 120) : resolve())
      check()
    })
  }

  /** Stop everything now (leaving a round). */
  reset() {
    if (this.ctx) { this.ctx.close(); this.ctx = null }
    this.fifo = []
    this.endAt = 0
    this.lastSeat = null
  }
}

export const player = new Player()
