// Turns the microphone into 16 kHz 16-bit PCM in quarter-second pieces, with how loud each piece was.
class Pcm16k extends AudioWorkletProcessor {
  constructor() {
    super()
    this.step = sampleRate / 16000
    this.pos = 0
    this.last = 0
    this.out = new Int16Array(4000)
    this.n = 0
    this.sum = 0
    this.port.onmessage = (e) => { if (e.data === 'flush') this.flush() }
  }

  push(s) {
    s = Math.max(-1, Math.min(1, s))
    this.out[this.n++] = s * 32767
    this.sum += s * s
    if (this.n === this.out.length) this.flush()
  }

  flush() {
    if (!this.n) return
    const pcm = this.out.slice(0, this.n)
    this.port.postMessage({ pcm, level: Math.sqrt(this.sum / this.n) }, [pcm.buffer])
    this.n = 0
    this.sum = 0
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0]
    if (!ch) return true
    const at = (j) => (j < 0 ? this.last : ch[j])
    while (this.pos + 1 < ch.length) {               // linear interpolation from the device's rate to 16 kHz
      const i = Math.floor(this.pos)
      const f = this.pos - i
      this.push(at(i) * (1 - f) + at(i + 1) * f)
      this.pos += this.step
    }
    this.pos -= ch.length
    this.last = ch[ch.length - 1]
    return true
  }
}

registerProcessor('pcm16k', Pcm16k)
