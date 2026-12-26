import { contextBridge, ipcRenderer, webUtils } from 'electron'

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

const api: OrbBridgeAPI = {
  isElectron: true,
  getConfig: () => ipcRenderer.invoke('orb:get-config'),
  setInteractive: (interactive: boolean) => ipcRenderer.send('orb:interactive', interactive),
  showOverlay: () => ipcRenderer.send('orb:show'),
  hideOverlay: () => ipcRenderer.send('orb:hide'),
  focusWindow: () => ipcRenderer.send('orb:focus'),
  dragBy: (dx: number, dy: number) => ipcRenderer.send('orb:drag', { dx, dy }),
  syncTrayState: (state) => ipcRenderer.send('orb:tray-sync', state),
  pickDocument: () => ipcRenderer.invoke('orb:pick-document'),
  pickAudio: () => ipcRenderer.invoke('orb:pick-audio'),
  getPathForFile: (file: File) => {
    try {
      return webUtils.getPathForFile(file) || ''
    } catch {
      return ''
    }
  },
  onCommand: (handler) => {
    const listener = (_ev: Electron.IpcRendererEvent, cmd: { type: string; value?: unknown }) => {
      handler(cmd)
    }
    ipcRenderer.on('orb:command', listener)
    return () => ipcRenderer.removeListener('orb:command', listener)
  },
}

contextBridge.exposeInMainWorld('orbBridge', api)
