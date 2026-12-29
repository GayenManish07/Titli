/**
 * Gapless PCM playback AudioWorkletProcessor with end-of-turn drain signaling.
 *
 * Uses a 120-second ring buffer scaled to the AudioContext's actual sampleRate (24 kHz Bulbul),
 * drains trailing short chunks cleanly on `{ type: 'eof', turnId }`, notifies the
 * main thread via `{ type: 'drained', turnId }` once audible playback actually finishes,
 * and supports instant 0 ms flush on barge-in via `{ type: 'clear' }`.
 */
export const PCM_PLAYER_WORKLET_CODE = `
class HermesPcmPlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.capacity = Math.max(24000, Math.round(sampleRate * 120));
    this.prebuffer = Math.max(256, Math.round(sampleRate * 0.04));
    this.ring = new Float32Array(this.capacity);
    this.readPos = 0;
    this.writePos = 0;
    this.available = 0;
    this.playing = false;
    this.eof = false;
    this.eofTurnId = '';

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === 'clear') {
        this.readPos = 0;
        this.writePos = 0;
        this.available = 0;
        this.playing = false;
        this.eof = false;
        this.eofTurnId = '';
        return;
      }
      if (msg.type === 'eof') {
        this.eofTurnId = typeof msg.turnId === 'string' ? msg.turnId : '';
        if (this.available > 0) {
          this.eof = true;
          this.playing = true; // Force drain even if remaining tail < prebuffer
        } else {
          this.eof = false;
          this.playing = false;
          this.port.postMessage({ type: 'drained', turnId: this.eofTurnId });
        }
        return;
      }
      if (msg.type === 'pcm' && msg.buffer) {
        const sampleCount = Math.floor(msg.buffer.byteLength / 2);
        if (sampleCount <= 0) return;
        const i16 = new Int16Array(msg.buffer, 0, sampleCount);
        this.eof = false;
        for (let i = 0; i < i16.length; i++) {
          if (this.available >= this.capacity) {
            this.readPos = (this.readPos + 1) % this.capacity;
            this.available--;
          }
          this.ring[this.writePos] = i16[i] / 32768.0;
          this.writePos = (this.writePos + 1) % this.capacity;
          this.available++;
        }
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0]?.[0];
    if (!out) return true;

    if (!this.playing && this.available >= this.prebuffer) {
      this.playing = true;
    }

    if (!this.playing || this.available === 0) {
      out.fill(0);
      this.playing = false;
      if (this.eof) {
        const tid = this.eofTurnId;
        this.eof = false;
        this.eofTurnId = '';
        this.port.postMessage({ type: 'drained', turnId: tid });
      }
      return true;
    }

    const n = out.length;
    for (let i = 0; i < n; i++) {
      if (this.available > 0) {
        out[i] = this.ring[this.readPos];
        this.readPos = (this.readPos + 1) % this.capacity;
        this.available--;
      } else {
        out[i] = 0;
        this.playing = false;
      }
    }

    if (this.available === 0 && this.eof) {
      const tid = this.eofTurnId;
      this.eof = false;
      this.eofTurnId = '';
      this.playing = false;
      this.port.postMessage({ type: 'drained', turnId: tid });
    }
    return true;
  }
}
registerProcessor('hermes-pcm-player', HermesPcmPlayerProcessor);
`
