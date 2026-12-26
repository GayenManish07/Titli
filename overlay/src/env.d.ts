/// <reference types="vite/client" />

export type VisualizerSkin = 'butterfly' | 'star' | 'orb'

export interface OrbVoiceItem {
  id: string
  display_name: string
  engine: string
  language?: string
}

export interface OrbMicItem {
  deviceId: string
  label: string
}

export interface PickedDocumentFile {
  name: string
  mimeType: string
  bytes: Uint8Array
}

export interface PickedAudioFile {
  name: string
  mimeType: string
  bytes: Uint8Array
}

export interface TraySyncState {
  visible: boolean
  mode: string
  activeLanguage: string
  detectedLanguage: string
  activeAgent: string
  agents: string[]
  activeVoice: string
  voices: OrbVoiceItem[]
  activeSkin: VisualizerSkin
  activeMicId: string
  mics: OrbMicItem[]
  showCaptions: boolean
  showMetrics: boolean
  sarvamConfigured: boolean
}

export interface OrbBridgeAPI {
  isElectron: boolean
  getConfig: () => Promise<{ wsUrl: string; apiKey: string; showOnStart: boolean; hotkey: string }>
  setInteractive: (interactive: boolean) => void
  showOverlay: () => void
  hideOverlay: () => void
  focusWindow: () => void
  dragBy: (dx: number, dy: number) => void
  syncTrayState: (state: TraySyncState) => void
  pickDocument: () => Promise<PickedDocumentFile | null>
  pickAudio: () => Promise<PickedAudioFile | null>
  getPathForFile: (file: File) => string
  onCommand: (handler: (cmd: { type: string; value?: unknown }) => void) => () => void
}

declare global {
  interface Window {
    orbBridge?: OrbBridgeAPI
  }
}
