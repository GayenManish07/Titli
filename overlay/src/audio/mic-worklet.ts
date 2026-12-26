/**
 * AudioWorkletProcessor source string loaded via Blob URL (works identically in
 * Vite dev, packaged Electron file://, and plain browsers with zero worker path bugs).
 *
 * Captures mono microphone audio at native device rate, anti-aliased box-averages down
 * to exact 16 kHz mono int16 LE PCM, and posts 80 ms (1280-sample) frames + live RMS.
 * Keeps a silent output channel connected to a zero-gain sink so Chromium/Electron's
 * audio render thread never suspends or stalls capture in transparent/background windows.
 */
export const MIC_WORKLET_CODE = `
class HermesMicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.frameSamples = 1280; // 80 ms @ 16 kHz (matches wake-word & Saaras STT frames)
    this.ratio = sampleRate / this.targetRate;
    this.outBuf = new Int16Array(this.frameSamples);
    this.outIdx = 0;
    this.acc = 0;
    this.accWeight = 0;
    this.sumSq = 0;
  }

  process(inputs, outputs) {
    // Keep output strictly silent so sink connection never feeds back to speakers
    const out = outputs[0];
    if (out && out[0]) {
      out[0].fill(0);
    }

    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const ch = input[0];

    if (Math.abs(this.ratio - 1.0) < 0.001) {
      // Direct 16 kHz capture path
      for (let i = 0; i < ch.length; i++) {
        const clamped = Math.max(-1, Math.min(1, ch[i]));
        this.outBuf[this.outIdx++] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
        this.sumSq += clamped * clamped;
        if (this.outIdx >= this.frameSamples) {
          const rms = Math.sqrt(this.sumSq / this.frameSamples);
          const copy = this.outBuf.slice();
          this.port.postMessage({ pcm: copy.buffer, rms }, [copy.buffer]);
          this.outIdx = 0;
          this.sumSq = 0;
        }
      }
      return true;
    }

    // Anti-aliased fractional box-filter downsampler (e.g. 48000 / 44100 -> 16000 Hz)
    for (let i = 0; i < ch.length; i++) {
      let remaining = 1.0;
      const sample = ch[i];
      while (remaining > 0) {
        const need = this.ratio - this.accWeight;
        const take = remaining < need ? remaining : need;
        this.acc += sample * take;
        this.accWeight += take;
        remaining -= take;

        if (this.accWeight >= this.ratio - 1e-6) {
          const val = this.acc / this.ratio;
          const clamped = Math.max(-1, Math.min(1, val));
          this.outBuf[this.outIdx++] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
          this.sumSq += clamped * clamped;
          this.acc = 0;
          this.accWeight = 0;

          if (this.outIdx >= this.frameSamples) {
            const rms = Math.sqrt(this.sumSq / this.frameSamples);
            const copy = this.outBuf.slice();
            this.port.postMessage({ pcm: copy.buffer, rms }, [copy.buffer]);
            this.outIdx = 0;
            this.sumSq = 0;
          }
        }
      }
    }
    return true;
  }
}
registerProcessor('hermes-mic-processor', HermesMicProcessor);
`
