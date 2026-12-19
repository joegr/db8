/**
 * The microphone, for a person's spoken turn: 16 kHz 16-bit PCM in quarter-second pieces (see mic-worklet.js),
 * with a level for the meter. The browser asks permission the first time.
 */
export class Mic {
  async start(onPiece, onLevel) {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('This browser can’t use a microphone here (it needs localhost or HTTPS).')
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    })
    try { this.ctx = new AudioContext({ sampleRate: 16000 }) } catch { this.ctx = new AudioContext() }
    await this.ctx.audioWorklet.addModule('/js/lib/mic-worklet.js')
    const source = this.ctx.createMediaStreamSource(this.stream)
    this.node = new AudioWorkletNode(this.ctx, 'pcm16k')
    this.loudest = 0
    this.node.port.onmessage = (e) => {
      this.loudest = Math.max(this.loudest, e.data.level)
      onLevel?.(e.data.level)
      onPiece(e.data.pcm)
    }
    source.connect(this.node)
  }

  async stop() {
    if (!this.node) return
    this.node.port.postMessage('flush')
    await new Promise((r) => setTimeout(r, 80))         // the last piece
    this.stream.getTracks().forEach((t) => t.stop())
    this.node.disconnect()
    await this.ctx.close()
    this.node = null
  }
}
