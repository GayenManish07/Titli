import { MIC_WORKLET_CODE } from './mic-worklet'
import { PCM_PLAYER_WORKLET_CODE } from './pcm-player-worklet'
import type { AudioSpectrum, OrbState } from '../visualizers/types'
import type { OrbMicItem, OrbVoiceItem } from '../env'

export interface ApprovalPrompt {
  run_id: string
  approval_id: string
  execution_generation?: number | null
  command: string
  description: string
  choices: string[]
}

export interface LatencyMetrics {
  stt_ms: number
  llm_ttft_ms: number
  tts_ttfa_ms: number
  total_ttfa_ms: number
}

export interface ReadyInfo {
  mode: string
  state: OrbState
  activeVoice: string
  voices: OrbVoiceItem[]
  sessionId: string
  wakeAvailable: boolean
  activeLanguage: string
  activeAgent: string
  agents: string[]
  sarvamConfigured: boolean
}

export interface DocParseResult {
  ok: boolean
  text: string
  language?: string
  pages?: number
  raw?: Record<string, unknown>
}

export interface CloneVoiceResult {
  ok: boolean
  voice_id: string
  profile_id: string
  display_name: string
  language: string
  reference_text?: string
  background_noise_removed?: boolean
  active_voice?: string
  voices?: OrbVoiceItem[]
}

export interface SyncClonesResult {
  ok: boolean
  synced: number
  total: number
  voices: OrbVoiceItem[]
}

export interface VoiceClientCallbacks {
  onConnected: (connected: boolean) => void
  onReady: (info: ReadyInfo) => void
  onState: (state: OrbState, extra?: { tool?: string; preview?: string }) => void
  onWake: (keyword: string) => void
  onDismiss: (reason: string) => void
  onTranscript: (
    role: 'user' | 'assistant',
    text: string,
    final: boolean,
    language?: string,
  ) => void
  onLanguageDetected?: (language: string) => void
  onLanguageChanged?: (language: string) => void
  onAgentChanged?: (agent: string) => void
  onApproval: (prompt: ApprovalPrompt | null) => void
  onMetrics: (metrics: LatencyMetrics) => void
  onVoiceChanged: (voiceId: string) => void
  onVoicesReloaded?: (info: { activeVoice: string; voices: OrbVoiceItem[] }) => void
  onModeChanged: (mode: string) => void
  onMicDevices?: (mics: OrbMicItem[], activeMicId: string) => void
  onHandsfreeCloneStart?: (info: { durationS: number; name: string; language: string }) => void
  onHandsfreeCloneProgress?: (info: {
    elapsedS: number
    remainingS: number
    durationS: number
    rms: number
    name: string
  }) => void
  onHandsfreeCloneComplete?: (info: { durationS: number; name: string }) => void
  onVoiceCloned?: (info: {
    profileId: string
    voiceId: string
    displayName: string
    handsfree: boolean
  }) => void
  onError: (message: string) => void
}

const MAX_PENDING_PCM_FRAMES = 512

function workletBlobUrl(source: string): string {
  return URL.createObjectURL(new Blob([source], { type: 'application/javascript' }))
}

function extractLangField(msg: Record<string, unknown>): string {
  const raw = msg.language ?? msg.language_code ?? msg.active_language ?? msg.detected_language
  return typeof raw === 'string' ? raw.trim() : ''
}

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i++) {
    view.setUint8(offset + i, text.charCodeAt(i))
  }
}

/** Encode raw mono 16-bit little-endian PCM buffers into a standard RIFF/WAVE Blob. */
export function encodePcm16ToWavBlob(frames: ArrayBuffer[], sampleRate = 16000): Blob {
  let dataBytes = 0
  for (const buf of frames) {
    dataBytes += buf.byteLength
  }
  const header = new ArrayBuffer(44)
  const view = new DataView(header)
  writeAscii(view, 0, 'RIFF')
  view.setUint32(4, 36 + dataBytes, true)
  writeAscii(view, 8, 'WAVE')
  writeAscii(view, 12, 'fmt ')
  view.setUint32(16, 16, true) // PCM format chunk size
  view.setUint16(20, 1, true) // PCM audio format
  view.setUint16(22, 1, true) // 1 channel (mono)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true) // byte rate
  view.setUint16(32, 2, true) // block align
  view.setUint16(34, 16, true) // bits per sample
  writeAscii(view, 36, 'data')
  view.setUint32(40, dataBytes, true)
  return new Blob([header, ...frames], { type: 'audio/wav' })
}

/**
 * Full-duplex audio + WebSocket client talking directly to Titli Voice Hub (/ws/voice).
 *
 * - Connects independently of browser AudioContext autoplay suspension (resumes on gesture)
 * - Passes optional VOICE_HUB_API_KEY via Sec-WebSocket-Protocol (never in query strings)
 * - Prefers physical Microphone Array over 3.5mm crosstalk jacks (`pickBestMicDevice`)
 * - Streams 16 kHz anti-aliased mono PCM via zero-gain pull AudioWorklet
 * - Plays 24 kHz Bulbul / Cloned Voice PCM gaplessly with `pendingPcm` queue & `audio_playback_done` drain ack
 * - Supports live Sarvam language detection/switching, agent switching, Sarvam Vision doc-parse,
 *   and in-browser 16 kHz WAV mic capture for Sarvam Instant Voice Cloning
 * - Cleans up cleanly under React 19 StrictMode double-mount
 */
export class VoiceClient {
  private ws: WebSocket | null = null
  private reconnectTimer: number | null = null
  private disposed = false

  private micCtx: AudioContext | null = null
  private micStream: MediaStream | null = null
  private micAnalyser: AnalyserNode | null = null
  private micNode: AudioWorkletNode | null = null
  private micLevel = 0
  private activeMicId = ''
  private activeMicLabel = ''
  private micInitSeq = 0
  private deviceChangeBound: () => void

  // In-browser 16 kHz WAV capture for Sarvam Instant Voice Cloning (mutes WS uplink while active)
  private cloneRec: {
    active: boolean
    targetBytes: number
    recordedBytes: number
    frames: ArrayBuffer[]
    onProgress?: (elapsedSec: number, rms: number) => void
    resolve: (blob: Blob) => void
    reject: (err: Error) => void
  } | null = null

  private playCtx: AudioContext | null = null
  private playerNode: AudioWorkletNode | null = null
  private playAnalyser: AnalyserNode | null = null
  private playSampleRate = 24000
  private playerReady = false
  private playerInitSeq = 0
  private pendingPcm: ArrayBuffer[] = []
  private pendingEofTurnId: string | null = null

  private fftBuf = new Uint8Array(128)
  private currentState: OrbState = 'sleeping'
  private wsUrl: string
  private httpBase: string
  private apiKey: string
  private cb: VoiceClientCallbacks
  private gestureUnlockBound: () => void

  constructor(wsUrl: string, cb: VoiceClientCallbacks, apiKey = '') {
    this.wsUrl = wsUrl
    this.httpBase = wsUrl.replace(/^ws/, 'http').replace(/\/ws\/voice.*$/, '')
    this.apiKey = apiKey.trim()
    this.cb = cb
    this.gestureUnlockBound = () => {
      if (this.micCtx?.state === 'suspended') {
        void this.micCtx.resume().catch(() => undefined)
      }
      if (this.playCtx?.state === 'suspended') {
        void this.playCtx.resume().catch(() => undefined)
      }
    }
    this.deviceChangeBound = () => {
      void this.refreshMicDevices()
    }
  }

  async start(): Promise<void> {
    if (this.disposed) return
    window.addEventListener('pointerdown', this.gestureUnlockBound, { passive: true })
    window.addEventListener('keydown', this.gestureUnlockBound, { passive: true })
    navigator.mediaDevices?.addEventListener?.('devicechange', this.deviceChangeBound)

    // Connect WS immediately so browser autoplay suspension never deadlocks UI startup
    this.connect()
    void this.initPlayer(24000).catch((err) => {
      if (!this.disposed) {
        this.cb.onError(
          `Audio output unavailable: ${err instanceof Error ? err.message : String(err)}`,
        )
      }
    })
    void this.initMic().catch((err) => {
      if (!this.disposed) {
        this.cb.onError(`Mic unavailable: ${err instanceof Error ? err.message : String(err)}`)
      }
    })
  }

  dispose(): void {
    this.disposed = true
    this.cancelCloneRecording()
    this.playerInitSeq++
    this.playerReady = false
    this.pendingPcm.length = 0
    this.pendingEofTurnId = null
    window.removeEventListener('pointerdown', this.gestureUnlockBound)
    window.removeEventListener('keydown', this.gestureUnlockBound)
    navigator.mediaDevices?.removeEventListener?.('devicechange', this.deviceChangeBound)

    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer)
      this.reconnectTimer = null
    }
    if (this.ws) {
      this.ws.onopen = null
      this.ws.onclose = null
      this.ws.onmessage = null
      this.ws.onerror = null
      this.ws.close()
      this.ws = null
    }
    this.micStream?.getTracks().forEach((t) => t.stop())
    this.micStream = null
    void this.micCtx?.close().catch(() => undefined)
    this.micCtx = null
    void this.playCtx?.close().catch(() => undefined)
    this.playCtx = null
    this.playerNode = null
  }

  private connect(): void {
    if (this.disposed) return
    const protocols = this.apiKey
      ? ['hermes-voice-v1', `hermes-token.${this.apiKey}`]
      : ['hermes-voice-v1']
    const ws = new WebSocket(this.wsUrl, protocols)
    ws.binaryType = 'arraybuffer'
    this.ws = ws

    ws.onopen = () => {
      if (this.disposed || this.ws !== ws) return
      this.cb.onConnected(true)
      if (this.activeMicLabel) {
        this.sendControl({ type: 'client_info', mic_label: this.activeMicLabel })
      }
    }

    ws.onclose = (ev) => {
      if (this.disposed || this.ws !== ws) return
      this.cb.onConnected(false)
      if (ev.code === 4401 || ev.code === 4403) {
        this.cb.onError(
          ev.code === 4401
            ? 'Voice Hub authentication failed (4401). Verify VOICE_HUB_API_KEY.'
            : 'Voice Hub rejected WebSocket origin (4403).',
        )
        return
      }
      this.reconnectTimer = window.setTimeout(() => this.connect(), 1500)
    }

    ws.onerror = () => {
      // onclose handles reconnect / auth feedback
    }

    ws.onmessage = (ev) => {
      if (this.disposed || this.ws !== ws) return
      if (ev.data instanceof ArrayBuffer) {
        this.pushPcmFrame(ev.data)
        return
      }
      if (typeof ev.data !== 'string') return
      try {
        const msg = JSON.parse(ev.data) as Record<string, unknown>
        this.handleControl(msg)
      } catch {
        // ignore malformed control frames
      }
    }
  }

  private handleControl(msg: Record<string, unknown>): void {
    const type = String(msg.type || '')
    switch (type) {
      case 'ready': {
        this.currentState = (msg.state as OrbState) || 'sleeping'
        const readySr = Number(msg.sample_rate || 24000)
        if (readySr > 0 && readySr !== this.playSampleRate) {
          void this.initPlayer(readySr)
        }
        const rawAgents = Array.isArray(msg.agents)
          ? msg.agents
              .map((a) => (typeof a === 'string' ? a : String((a as { id?: string })?.id || '')))
              .filter(Boolean)
          : ['sarvam_chat', 'hermes_runs']
        const activeAgent = String(msg.active_agent || msg.agent || 'sarvam_chat')
        const activeLanguage =
          String(msg.active_language || msg.language || 'unknown').trim() || 'unknown'
        const sarvamConfigured =
          msg.sarvam_configured === undefined ? true : Boolean(msg.sarvam_configured)

        this.cb.onReady({
          mode: String(msg.mode || 'wake_continuous'),
          state: this.currentState,
          activeVoice: String(msg.active_voice || 'sarvam_hinglish_default'),
          voices: (msg.voices as OrbVoiceItem[]) || [],
          sessionId: String(msg.session_id || ''),
          wakeAvailable: Boolean(msg.wake_available),
          activeLanguage,
          activeAgent,
          agents: rawAgents.length > 0 ? rawAgents : ['sarvam_chat', 'hermes_runs'],
          sarvamConfigured,
        })
        break
      }
      case 'state': {
        const st = (msg.state as OrbState) || 'listening'
        this.currentState = st
        if (st !== 'approval_needed') {
          this.cb.onApproval(null)
        }
        this.cb.onState(st, {
          tool: typeof msg.tool === 'string' ? msg.tool : undefined,
          preview: typeof msg.preview === 'string' ? msg.preview : undefined,
        })
        break
      }
      case 'wake_detected':
        this.playWakeChime()
        this.cb.onWake(String(msg.keyword || 'wake'))
        break
      case 'dismissed':
        this.clearAudio()
        this.cb.onApproval(null)
        this.cb.onDismiss(String(msg.reason || 'dismiss'))
        break
      case 'transcript': {
        const lang = extractLangField(msg)
        if (lang) {
          this.cb.onLanguageDetected?.(lang)
        }
        this.cb.onTranscript(
          msg.role === 'user' ? 'user' : 'assistant',
          String(msg.text || ''),
          Boolean(msg.final),
          lang || undefined,
        )
        break
      }
      case 'language_detected': {
        const lang = extractLangField(msg)
        if (lang) {
          this.cb.onLanguageDetected?.(lang)
        }
        break
      }
      case 'language_changed': {
        const lang = extractLangField(msg) || 'unknown'
        this.cb.onLanguageChanged?.(lang)
        break
      }
      case 'agent_changed': {
        const agent = String(msg.active_agent || msg.agent || '').trim()
        if (agent) {
          this.cb.onAgentChanged?.(agent)
        }
        break
      }
      case 'approval_request':
        this.cb.onApproval({
          run_id: String(msg.run_id || ''),
          approval_id: String(msg.approval_id || ''),
          execution_generation:
            typeof msg.execution_generation === 'number' ? msg.execution_generation : null,
          command: String(msg.command || ''),
          description: String(msg.description || 'Permission requested'),
          choices: Array.isArray(msg.choices) ? msg.choices.map(String) : ['once', 'session', 'deny'],
        })
        break
      case 'approval_resolved':
        if (msg.ok !== false) {
          this.cb.onApproval(null)
        } else {
          this.cb.onError('Agent rejected the approval response; try again.')
        }
        break
      case 'audio_start': {
        const sr = Number(msg.sample_rate || 24000)
        if (sr > 0 && sr !== this.playSampleRate) {
          void this.initPlayer(sr)
        } else if (this.playCtx?.state === 'suspended') {
          void this.playCtx.resume().catch(() => undefined)
        }
        const lang = extractLangField(msg)
        if (lang && lang !== 'unknown') {
          this.cb.onLanguageDetected?.(lang)
        }
        break
      }
      case 'audio_end': {
        const turnId = String(msg.turn_id || '')
        if (this.playerReady && this.playerNode) {
          this.playerNode.port.postMessage({ type: 'eof', turnId })
        } else if (this.pendingPcm.length > 0 || !this.playerReady) {
          this.pendingEofTurnId = turnId
        } else {
          this.sendControl({ type: 'audio_playback_done', turn_id: turnId })
        }
        break
      }
      case 'audio_clear':
        this.clearAudio()
        break
      case 'metrics':
        this.cb.onMetrics({
          stt_ms: Number(msg.stt_ms || 0),
          llm_ttft_ms: Number(msg.llm_ttft_ms || 0),
          tts_ttfa_ms: Number(msg.tts_ttfa_ms || 0),
          total_ttfa_ms: Number(msg.total_ttfa_ms || 0),
        })
        break
      case 'voice_changed':
        this.cb.onVoiceChanged(String(msg.active_voice || ''))
        break
      case 'voices_reloaded':
        this.cb.onVoicesReloaded?.({
          activeVoice: String(msg.active_voice || ''),
          voices: (msg.voices as OrbVoiceItem[]) || [],
        })
        break
      case 'mode_changed':
        this.cb.onModeChanged(String(msg.mode || ''))
        break
      case 'clone_recording_start':
        this.cb.onHandsfreeCloneStart?.({
          durationS: Number(msg.duration_s || 12),
          name: String(msg.name || 'My Voice'),
          language: extractLangField(msg) || 'hi-IN',
        })
        break
      case 'clone_recording_progress':
        this.cb.onHandsfreeCloneProgress?.({
          elapsedS: Number(msg.elapsed_s || 0),
          remainingS: Number(msg.remaining_s || 0),
          durationS: Number(msg.duration_s || 12),
          rms: Number(msg.rms || 0),
          name: String(msg.name || 'My Voice'),
        })
        break
      case 'clone_recording_complete':
        this.cb.onHandsfreeCloneComplete?.({
          durationS: Number(msg.duration_s || 0),
          name: String(msg.name || 'My Voice'),
        })
        break
      case 'voice_cloned':
        this.cb.onVoiceCloned?.({
          profileId: String(msg.profile_id || ''),
          voiceId: String(msg.voice_id || ''),
          displayName: String(msg.display_name || 'Cloned Voice'),
          handsfree: Boolean(msg.handsfree),
        })
        break
      case 'error':
        this.cb.onError(String(msg.message || 'Voice error'))
        break
    }
  }

  sendControl(payload: Record<string, unknown>): void {
    const t = String(payload.type || '')
    if (t === 'wake' || t === 'ptt_start' || t === 'set_mode' || t === 'text_input') {
      if (this.micCtx?.state === 'suspended') {
        void this.micCtx.resume().catch(() => undefined)
      }
      if (this.playCtx?.state === 'suspended') {
        void this.playCtx.resume().catch(() => undefined)
      }
    }
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload))
    }
  }

  setLanguage(language: string): void {
    this.sendControl({ type: 'set_language', language })
  }

  setAgent(agent: string): void {
    this.sendControl({ type: 'set_agent', agent })
  }

  /**
   * Capture clean 16 kHz mono WAV audio directly from the active Microphone Array worklet
   * for Sarvam Instant Voice Cloning while temporarily pausing WS mic uplink.
   */
  async startCloneRecording(
    durationSec = 12,
    onProgress?: (elapsedSec: number, rms: number) => void,
  ): Promise<Blob> {
    this.cancelCloneRecording()
    if (!this.micCtx || !this.micNode) {
      await this.initMic(this.activeMicId, Boolean(this.activeMicId))
    }
    if (this.micCtx?.state === 'suspended') {
      await this.micCtx.resume().catch(() => undefined)
    }
    if (!this.micNode) {
      throw new Error('Microphone is not available for recording.')
    }

    const clampedSec = Math.max(3, Math.min(20, durationSec))
    const targetBytes = Math.round(clampedSec * 16000 * 2)

    return new Promise<Blob>((resolve, reject) => {
      this.cloneRec = {
        active: true,
        targetBytes,
        recordedBytes: 0,
        frames: [],
        onProgress,
        resolve,
        reject,
      }
    })
  }

  /** Finish an active voice-clone recording early and return the encoded 16 kHz WAV Blob. */
  stopCloneRecording(): void {
    const rec = this.cloneRec
    if (!rec || !rec.active) return
    this.cloneRec = null
    rec.active = false
    if (rec.recordedBytes < 32000) {
      rec.reject(new Error('Recording too short — speak for at least 2–12 seconds.'))
      return
    }
    rec.resolve(encodePcm16ToWavBlob(rec.frames, 16000))
  }

  /** Abort an active voice-clone recording without returning a Blob. */
  cancelCloneRecording(): void {
    const rec = this.cloneRec
    if (!rec) return
    this.cloneRec = null
    rec.active = false
    rec.reject(new Error('Recording cancelled'))
  }

  private authHeaders(): Record<string, string> {
    const headers: Record<string, string> = {}
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`
    }
    return headers
  }

  private async parseJsonError(resp: Response, fallback: string): Promise<string> {
    const contentType = resp.headers.get('content-type') || ''
    if (contentType.includes('application/json')) {
      const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>
      return (
        (typeof body.detail === 'string' && body.detail) ||
        (typeof body.error === 'string' && body.error) ||
        (typeof body.message === 'string' && body.message) ||
        `${fallback} (HTTP ${resp.status})`
      )
    }
    const txt = (await resp.text().catch(() => '')).trim()
    return txt || `${fallback} (HTTP ${resp.status})`
  }

  /**
   * Upload a recorded or dropped audio sample to `POST /v1/sarvam/voices/clone`
   * to create and optionally activate a Sarvam Instant Cloned Voice.
   */
  async cloneVoice(params: {
    file: Blob
    filename: string
    name: string
    language: string
    removeBackgroundNoise?: boolean
    activate?: boolean
  }): Promise<CloneVoiceResult> {
    const form = new FormData()
    form.append('file', params.file, params.filename)
    form.append('name', params.name.trim())
    const targetLang =
      params.language && params.language !== 'unknown' ? params.language : 'hi-IN'
    form.append('language', targetLang)
    form.append('remove_background_noise', params.removeBackgroundNoise === false ? 'false' : 'true')
    form.append('activate', params.activate === false ? 'false' : 'true')

    const resp = await fetch(`${this.httpBase}/v1/sarvam/voices/clone`, {
      method: 'POST',
      headers: this.authHeaders(),
      body: form,
    })

    if (!resp.ok) {
      throw new Error(await this.parseJsonError(resp, 'Voice cloning failed'))
    }

    const body = (await resp.json()) as Record<string, unknown>
    return {
      ok: body.ok !== false,
      voice_id: String(body.voice_id || ''),
      profile_id: String(body.profile_id || body.active_voice || ''),
      display_name: String(body.display_name || params.name),
      language: String(body.language || targetLang),
      reference_text: typeof body.reference_text === 'string' ? body.reference_text : undefined,
      background_noise_removed: Boolean(body.background_noise_removed),
      active_voice: typeof body.active_voice === 'string' ? body.active_voice : undefined,
      voices: Array.isArray(body.voices) ? (body.voices as OrbVoiceItem[]) : undefined,
    }
  }

  /** Fetch & sync remote Sarvam saved cloned voices into local `voices/clone_*` profiles. */
  async syncClonedVoices(): Promise<SyncClonesResult> {
    const resp = await fetch(`${this.httpBase}/v1/sarvam/voices/sync`, {
      method: 'POST',
      headers: this.authHeaders(),
    })

    if (!resp.ok) {
      throw new Error(await this.parseJsonError(resp, 'Failed to sync Sarvam cloned voices'))
    }

    const body = (await resp.json()) as Record<string, unknown>
    return {
      ok: body.ok !== false,
      synced: Number(body.synced || 0),
      total: Number(body.total || 0),
      voices: Array.isArray(body.voices) ? (body.voices as OrbVoiceItem[]) : [],
    }
  }

  /**
   * Upload a dropped PDF/PNG/JPG to Voice Hub `POST /v1/sarvam/doc-parse` (Sarvam Vision)
   * and return the extracted markdown/text so the active voice agent can explain it out loud.
   */
  async parseDocument(
    file: Blob,
    filename: string,
    language?: string,
  ): Promise<DocParseResult> {
    const form = new FormData()
    form.append('file', file, filename)
    const targetLang = language && language !== 'unknown' ? language : 'en-IN'
    form.append('language', targetLang)
    form.append('output_format', 'md')

    const resp = await fetch(`${this.httpBase}/v1/sarvam/doc-parse`, {
      method: 'POST',
      headers: this.authHeaders(),
      body: form,
    })

    if (!resp.ok) {
      throw new Error(await this.parseJsonError(resp, 'Document parse failed'))
    }

    const body = (await resp.json().catch(() => ({}))) as Record<string, unknown>
    const text = String(
      body.markdown || body.text || body.content || body.extracted_text || '',
    ).trim()
    const pages = Array.isArray(body.pages)
      ? body.pages.length
      : typeof body.pages === 'number'
        ? body.pages
        : undefined
    return {
      ok: body.ok !== false && Boolean(text),
      text,
      language: typeof body.language === 'string' ? body.language : targetLang,
      pages,
      raw: body,
    }
  }

  getMicLevel(): number {
    return this.micLevel
  }

  async refreshMicDevices(): Promise<OrbMicItem[]> {
    if (!navigator.mediaDevices?.enumerateDevices) return []
    try {
      const all = await navigator.mediaDevices.enumerateDevices()
      const rawInputs = all.filter((d) => d.kind === 'audioinput')
      const physical = rawInputs.filter(
        (d) => d.deviceId !== 'default' && d.deviceId !== 'communications',
      )
      const list = physical.length > 0 ? physical : rawInputs
      const inputs: OrbMicItem[] = list.map((d, idx) => ({
        deviceId: d.deviceId,
        label: d.label || `Microphone ${idx + 1}`,
      }))
      if (!this.disposed) {
        this.cb.onMicDevices?.(inputs, this.activeMicId)
      }
      return inputs
    } catch {
      return []
    }
  }

  private pickBestMicDevice(inputs: OrbMicItem[]): OrbMicItem | null {
    if (inputs.length === 0) return null
    const savedId = (() => {
      try {
        return localStorage.getItem('hermes_voice_mic_id') || ''
      } catch {
        return ''
      }
    })()
    if (savedId) {
      const saved = inputs.find((d) => d.deviceId === savedId)
      if (saved) return saved
    }

    const isLoopback = (lbl: string) =>
      /stereo mix|what u hear|loopback|wave out|cable output|voicemeeter/i.test(lbl)
    const nonLoopback = inputs.filter((d) => !isLoopback(d.label))
    const pool = nonLoopback.length > 0 ? nonLoopback : inputs

    // On Realtek Windows laptops with 3.5mm TRS headphones plugged in, "Microphone (Realtek(R) Audio)"
    // is the 3.5mm combo jack (which bleeds headphone media audio via electrical crosstalk), whereas
    // "Microphone Array (Realtek(R) Audio)" is the actual built-in physical microphone array.
    const micArray = pool.find((d) => /microphone array/i.test(d.label))
    if (micArray) return micArray

    // Otherwise prefer external USB / dedicated headset mics over generic Realtek jack input
    const dedicated = pool.find((d) =>
      /usb|blue|yeti|rode|shure|hyperx|fifine|headset/i.test(d.label),
    )
    if (dedicated) return dedicated

    return pool[0]
  }

  async setMicDevice(deviceId: string): Promise<void> {
    this.activeMicId = deviceId
    try {
      localStorage.setItem('hermes_voice_mic_id', deviceId)
    } catch {
      // ignore storage failure
    }
    await this.initMic(deviceId, true)
  }

  async reloadVoices(): Promise<OrbVoiceItem[]> {
    // Prefer already-authenticated WebSocket control frame (zero CORS issues in Electron file://)
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.sendControl({ type: 'reload_voices' })
      return []
    }
    const resp = await fetch(`${this.httpBase}/v1/voices/reload`, {
      method: 'POST',
      headers: this.authHeaders(),
    })
    if (!resp.ok) {
      throw new Error(`Voice reload failed (HTTP ${resp.status})`)
    }
    const data = (await resp.json()) as { voices?: OrbVoiceItem[] }
    return data.voices || []
  }

  clearAudio(): void {
    this.pendingPcm.length = 0
    this.pendingEofTurnId = null
    this.playerNode?.port.postMessage({ type: 'clear' })
  }

  private pushPcmFrame(buf: ArrayBuffer): void {
    if (!this.playerReady || !this.playerNode) {
      if (this.pendingPcm.length >= MAX_PENDING_PCM_FRAMES) {
        this.pendingPcm.shift()
      }
      this.pendingPcm.push(buf)
      return
    }
    if (this.playCtx?.state === 'suspended') {
      void this.playCtx.resume().catch(() => undefined)
    }
    this.playerNode.port.postMessage({ type: 'pcm', buffer: buf }, [buf])
  }

  private async initMic(deviceId = '', explicit = false): Promise<void> {
    const seq = ++this.micInitSeq
    this.micStream?.getTracks().forEach((t) => t.stop())
    this.micStream = null
    this.micNode = null
    this.micAnalyser = null
    if (this.micCtx) {
      await this.micCtx.close().catch(() => undefined)
      this.micCtx = null
    }
    if (this.disposed || seq !== this.micInitSeq) return

    // Discover physical microphones first; if labels aren't unlocked yet, briefly request
    // permission then re-enumerate so we avoid opening a Realtek 3.5mm crosstalk jack.
    let targetId = deviceId
    if (!explicit) {
      let inputs = await this.refreshMicDevices()
      if (inputs.length === 0 || inputs.every((d) => !d.label || d.label.startsWith('Microphone '))) {
        const probe = await navigator.mediaDevices.getUserMedia({ audio: true, video: false })
        probe.getTracks().forEach((t) => t.stop())
        if (this.disposed || seq !== this.micInitSeq) return
        inputs = await this.refreshMicDevices()
      }
      const best = this.pickBestMicDevice(inputs)
      if (best) {
        targetId = best.deviceId
      }
    }

    const buildConstraints = (id: string): MediaTrackConstraints => {
      const c: MediaTrackConstraints = {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      }
      if (id) c.deviceId = { exact: id }
      return c
    }

    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: buildConstraints(targetId),
        video: false,
      })
    } catch {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: buildConstraints(''),
        video: false,
      })
    }
    if (this.disposed || seq !== this.micInitSeq) {
      stream.getTracks().forEach((t) => t.stop())
      return
    }
    this.micStream = stream
    const activeTrack = stream.getAudioTracks()[0]
    const trackDeviceId = activeTrack?.getSettings?.().deviceId || targetId || ''
    this.activeMicId = trackDeviceId
    this.activeMicLabel = activeTrack?.label || ''
    void this.refreshMicDevices()
    if (this.activeMicLabel) {
      this.sendControl({ type: 'client_info', mic_label: this.activeMicLabel })
    }

    let ctx: AudioContext
    try {
      ctx = new AudioContext({ sampleRate: 16000 })
    } catch {
      ctx = new AudioContext()
    }
    this.micCtx = ctx

    const blobUrl = workletBlobUrl(MIC_WORKLET_CODE)
    try {
      await ctx.audioWorklet.addModule(blobUrl)
    } finally {
      URL.revokeObjectURL(blobUrl)
    }
    if (this.disposed || seq !== this.micInitSeq) {
      stream.getTracks().forEach((t) => t.stop())
      await ctx.close().catch(() => undefined)
      return
    }

    const source = ctx.createMediaStreamSource(stream)
    const analyser = ctx.createAnalyser()
    analyser.fftSize = 256
    analyser.smoothingTimeConstant = 0.72
    this.micAnalyser = analyser

    // Use 1 output connected to a 0-gain sink -> ctx.destination so Chromium's
    // audio render thread pulls process() continuously even in transparent/hidden windows.
    const node = new AudioWorkletNode(ctx, 'hermes-mic-processor', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      channelCount: 1,
      channelCountMode: 'explicit',
    })
    this.micNode = node
    node.port.onmessage = (ev: MessageEvent<{ pcm: ArrayBuffer; rms: number }>) => {
      const scaledRms = Math.min(1, ev.data.rms * 6.0)
      this.micLevel = scaledRms

      // When recording a Voice Clone sample, capture PCM locally & pause WS uplink
      if (this.cloneRec?.active) {
        const rec = this.cloneRec
        rec.frames.push(ev.data.pcm)
        rec.recordedBytes += ev.data.pcm.byteLength
        const elapsedSec = rec.recordedBytes / (16000 * 2)
        rec.onProgress?.(elapsedSec, scaledRms)
        if (rec.recordedBytes >= rec.targetBytes) {
          this.cloneRec = null
          rec.active = false
          rec.resolve(encodePcm16ToWavBlob(rec.frames, 16000))
        }
        return
      }

      if (this.ws && this.ws.readyState === WebSocket.OPEN && this.ws.bufferedAmount < 65536) {
        this.ws.send(ev.data.pcm)
      }
    }

    const silentSink = ctx.createGain()
    silentSink.gain.value = 0

    source.connect(analyser)
    source.connect(node)
    node.connect(silentSink)
    silentSink.connect(ctx.destination)

    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => undefined)
    }
  }

  private async initPlayer(sampleRate: number): Promise<void> {
    const seq = ++this.playerInitSeq
    this.playerReady = false
    this.playerNode = null
    this.playSampleRate = sampleRate

    const prevCtx = this.playCtx
    this.playCtx = null
    if (prevCtx) {
      await prevCtx.close().catch(() => undefined)
    }
    if (this.disposed || seq !== this.playerInitSeq) return

    const ctx = new AudioContext({ sampleRate })
    const blobUrl = workletBlobUrl(PCM_PLAYER_WORKLET_CODE)
    try {
      await ctx.audioWorklet.addModule(blobUrl)
    } finally {
      URL.revokeObjectURL(blobUrl)
    }
    if (this.disposed || seq !== this.playerInitSeq) {
      await ctx.close().catch(() => undefined)
      return
    }

    const player = new AudioWorkletNode(ctx, 'hermes-pcm-player', {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    })
    player.port.onmessage = (ev: MessageEvent<{ type?: string; turnId?: string }>) => {
      if (ev.data?.type === 'drained') {
        this.sendControl({ type: 'audio_playback_done', turn_id: ev.data.turnId || '' })
      }
    }

    const analyser = ctx.createAnalyser()
    analyser.fftSize = 256
    analyser.smoothingTimeConstant = 0.68

    player.connect(analyser)
    analyser.connect(ctx.destination)

    this.playCtx = ctx
    this.playerNode = player
    this.playAnalyser = analyser
    this.playerReady = true

    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => undefined)
    }

    // Flush any PCM frames (and pending eof) buffered while recreating AudioContext
    if (this.pendingPcm.length > 0) {
      const queued = this.pendingPcm.splice(0, this.pendingPcm.length)
      for (const frame of queued) {
        player.port.postMessage({ type: 'pcm', buffer: frame }, [frame])
      }
    }
    if (this.pendingEofTurnId !== null) {
      const tid = this.pendingEofTurnId
      this.pendingEofTurnId = null
      player.port.postMessage({ type: 'eof', turnId: tid })
    }
  }

  /** Soft rising crystalline chime when woken by wake-word or hotkey. */
  playWakeChime(): void {
    const ctx = this.playCtx
    if (!ctx) return
    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => undefined)
    }
    const now = ctx.currentTime
    const freqs = [587.33, 880.0] // D5 -> A5 warm open fifth
    freqs.forEach((f, idx) => {
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.type = 'sine'
      osc.frequency.setValueAtTime(f, now + idx * 0.065)
      gain.gain.setValueAtTime(0.0001, now + idx * 0.065)
      gain.gain.exponentialRampToValueAtTime(0.08, now + idx * 0.065 + 0.025)
      gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.065 + 0.22)
      osc.connect(gain)
      gain.connect(ctx.destination)
      osc.start(now + idx * 0.065)
      osc.stop(now + idx * 0.065 + 0.24)
    })
  }

  /** Read 60fps bass/mid/treble spectrum from active playback (when speaking) or mic (when listening). */
  getSpectrum(): AudioSpectrum {
    const analyser = this.currentState === 'speaking' ? this.playAnalyser : this.micAnalyser
    if (!analyser) {
      return { bass: 0, mid: 0, treble: 0, level: this.micLevel }
    }
    analyser.getByteFrequencyData(this.fftBuf)
    const avgRange = (start: number, end: number) => {
      let sum = 0
      const count = Math.max(1, end - start)
      for (let i = start; i < end; i++) sum += this.fftBuf[i] || 0
      return sum / (count * 255)
    }

    const boost = this.currentState === 'speaking' ? 1.55 : 1.35
    const bass = Math.min(1, avgRange(1, 7) * boost)
    const mid = Math.min(1, avgRange(7, 24) * boost)
    const treble = Math.min(1, avgRange(24, 56) * boost * 1.15)
    const level = Math.min(1, bass * 0.45 + mid * 0.4 + treble * 0.15)
    return { bass, mid, treble, level }
  }
}
