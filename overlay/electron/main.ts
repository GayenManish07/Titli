import fs from 'node:fs'
import path from 'node:path'
import {
  app,
  BrowserWindow,
  dialog,
  globalShortcut,
  ipcMain,
  Menu,
  nativeImage,
  screen,
  Tray,
  type MenuItemConstructorOptions,
} from 'electron'
import type {
  PickedAudioFile,
  PickedDocumentFile,
  TraySyncState,
  VisualizerSkin,
} from './preload'

const WINDOW_W = 380
const WINDOW_H = 480
const DEV_URL = process.env.HERMES_VOICE_DEV_URL || ''
const SHOW_ON_START = process.argv.includes('--show') || process.env.HERMES_VOICE_SHOW === '1'
const PREFERRED_HOTKEY = process.env.HERMES_VOICE_HOTKEY || 'Alt+Space'
let activeHotkey = PREFERRED_HOTKEY

const PLACEHOLDER_RE =
  /^(your[_-]|replace[_-]|changeme|placeholder|todo|example_|dummy_)|[_-]here$/i

const TRAY_LANGUAGES: Array<{ code: string; label: string }> = [
  { code: 'unknown', label: 'Auto-Detect (Code-Mix)' },
  { code: 'hi-IN', label: 'हिन्दी — Hindi (hi-IN)' },
  { code: 'en-IN', label: 'English — India (en-IN)' },
  { code: 'ta-IN', label: 'தமிழ் — Tamil (ta-IN)' },
  { code: 'bn-IN', label: 'বাংলা — Bengali (bn-IN)' },
  { code: 'mr-IN', label: 'मराठी — Marathi (mr-IN)' },
  { code: 'te-IN', label: 'తెలుగు — Telugu (te-IN)' },
  { code: 'kn-IN', label: 'ಕನ್ನಡ — Kannada (kn-IN)' },
  { code: 'ml-IN', label: 'മലയാളം — Malayalam (ml-IN)' },
  { code: 'gu-IN', label: 'ગુજરાતી — Gujarati (gu-IN)' },
  { code: 'pa-IN', label: 'ਪੰਜਾਬੀ — Punjabi (pa-IN)' },
  { code: 'od-IN', label: 'ଓଡ଼ିଆ — Odia (od-IN)' },
]

const AGENT_LABELS: Record<string, string> = {
  sarvam_chat: 'Sarvam 105B Direct (sarvam_chat)',
  hermes_runs: 'Hermes OS Agent (hermes_runs)',
}

const FALLBACK_VOICES: Array<{ id: string; display_name: string; engine: string }> = [
  {
    id: 'sarvam_hinglish_default',
    display_name: 'Titli Hinglish Auto (Default)',
    engine: 'sarvam_bulbul',
  },
  { id: 'sarvam_female', display_name: 'Titli Female — Ritu & Simran (11 Languages)', engine: 'sarvam_bulbul' },
  { id: 'sarvam_male', display_name: 'Titli Male — Shubh & Rohan (11 Languages)', engine: 'sarvam_bulbul' },
  { id: 'sarvam_hindi_warm', display_name: 'Sarvam Hindi Warm', engine: 'sarvam_bulbul' },
  { id: 'sarvam_tamil', display_name: 'Sarvam Tamil', engine: 'sarvam_bulbul' },
  { id: 'sarvam_bengali', display_name: 'Sarvam Bengali', engine: 'sarvam_bulbul' },
  { id: 'sarvam_marathi', display_name: 'Sarvam Marathi', engine: 'sarvam_bulbul' },
  { id: 'sarvam_telugu', display_name: 'Sarvam Telugu', engine: 'sarvam_bulbul' },
  { id: 'sarvam_english_in', display_name: 'Sarvam Indian English', engine: 'sarvam_bulbul' },
]

const SKIN_OPTIONS: Array<{ id: VisualizerSkin; label: string }> = [
  { id: 'butterfly', label: 'Titli Butterfly (Holographic Pink)' },
  { id: 'star', label: 'Star (Celestial Gemini)' },
  { id: 'orb', label: 'Orb (Fluid Plasma)' },
]

function sanitizeApiKey(raw: string): string {
  const trimmed = raw.trim().replace(/^['"]|['"]$/g, '')
  if (
    !trimmed ||
    PLACEHOLDER_RE.test(trimmed) ||
    (trimmed.startsWith('<') && trimmed.endsWith('>')) ||
    (trimmed.startsWith('${') && trimmed.endsWith('}'))
  ) {
    return ''
  }
  return trimmed
}

/**
 * Read VOICE_HUB_API_KEY from process env or project root .env (ignoring placeholders
 * like `your_voice_hub_api_key_here`) so standalone Electron launches authenticate cleanly.
 */
function resolveHubConfig(): { wsUrl: string; apiKey: string; showOnStart: boolean; hotkey: string } {
  const wsUrl = (
    process.env.HERMES_VOICE_WS_URL ||
    process.env.HERMES_SARVAM_WS_URL ||
    'ws://127.0.0.1:8085/ws/voice'
  ).trim()
  let apiKey = sanitizeApiKey(process.env.VOICE_HUB_API_KEY || '')
  if (!apiKey) {
    // dist-electron/main.cjs -> ../.. is repo root (.env)
    const envCandidates = [
      path.resolve(__dirname, '..', '..', '.env'),
      path.resolve(__dirname, '..', '.env'),
    ]
    for (const envPath of envCandidates) {
      try {
        if (!fs.existsSync(envPath)) continue
        for (const rawLine of fs.readFileSync(envPath, 'utf-8').split(/\r?\n/)) {
          const line = rawLine.trim()
          if (!line || line.startsWith('#') || !line.includes('=')) continue
          const eq = line.indexOf('=')
          const k = line.slice(0, eq).trim()
          if (k === 'VOICE_HUB_API_KEY') {
            apiKey = sanitizeApiKey(line.slice(eq + 1))
            break
          }
        }
        if (apiKey) break
      } catch {
        // ignore missing/unreadable .env
      }
    }
  }
  return { wsUrl, apiKey, showOnStart: SHOW_ON_START, hotkey: activeHotkey }
}

function guessMimeType(filePath: string): string {
  const ext = path.extname(filePath).toLowerCase()
  switch (ext) {
    case '.pdf':
      return 'application/pdf'
    case '.png':
      return 'image/png'
    case '.jpg':
    case '.jpeg':
      return 'image/jpeg'
    case '.webp':
      return 'image/webp'
    case '.wav':
      return 'audio/wav'
    case '.mp3':
      return 'audio/mpeg'
    case '.m4a':
      return 'audio/mp4'
    case '.ogg':
      return 'audio/ogg'
    case '.flac':
      return 'audio/flac'
    case '.webm':
      return 'audio/webm'
    default:
      return 'application/octet-stream'
  }
}

let win: BrowserWindow | null = null
let tray: Tray | null = null
let isVisible = SHOW_ON_START

let trayState: TraySyncState = {
  visible: SHOW_ON_START,
  mode: 'wake_continuous',
  activeLanguage: 'unknown',
  detectedLanguage: '',
  activeAgent: 'sarvam_chat',
  agents: ['sarvam_chat', 'hermes_runs'],
  activeVoice: 'sarvam_hinglish_default',
  voices: [],
  activeSkin: 'butterfly',
  activeMicId: '',
  mics: [],
  showCaptions: true,
  showMetrics: false,
  sarvamConfigured: true,
}

/** Generate a crisp 24x24 glowing pink Titli butterfly tray icon without external PNG files. */
function buildTrayIcon(): Electron.NativeImage {
  const size = 24
  const buf = Buffer.alloc(size * size * 4)
  const cx = (size - 1) / 2
  const cy = (size - 1) / 2
  const scale = size * 0.48

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const ux = Math.abs(x - cx) / scale
      const uy = (cy - y) / scale // +y up
      const fx = (ux - 0.42) * 0.89 - (uy - 0.24) * 0.45
      const fy = (ux - 0.42) * 0.45 + (uy - 0.24) * 0.89
      const dFore = Math.sqrt((fx / 0.46) ** 2 + (fy / 0.28) ** 2) - 1.0

      const hx = (ux - 0.3) * 0.91 + (uy + 0.26) * 0.41
      const hy = -(ux - 0.3) * 0.41 + (uy + 0.26) * 0.91
      const dHind = Math.sqrt((hx / 0.34) ** 2 + (hy / 0.25) ** 2) - 1.0

      const dBody =
        Math.sqrt((ux / 0.11) ** 2 + (Math.max(0, Math.abs(uy) - 0.25) / 0.2) ** 2) - 1.0
      const d = Math.min(dFore, dHind, dBody)
      const idx = (y * size + x) * 4
      if (d <= 0.35) {
        const body = Math.max(0, Math.min(1, (0.08 - d) / 0.22))
        const halo = Math.exp(-Math.max(d, 0) * 6.0) * 0.5
        const alpha = Math.max(0, Math.min(1, Math.max(body, halo)))
        const shimmer = Math.max(0, 1 - Math.sqrt(ux * ux + uy * uy) * 0.9)
        const R = Math.min(255, Math.round(248 + shimmer * 7))
        const G = Math.min(255, Math.round(92 + (uy + 0.8) * 58 + shimmer * 55))
        const B = Math.min(255, Math.round(182 + shimmer * 55))
        // BGRA order for nativeImage.createFromBitmap on Windows
        buf[idx + 0] = B
        buf[idx + 1] = G
        buf[idx + 2] = R
        buf[idx + 3] = Math.round(alpha * 255)
      }
    }
  }
  return nativeImage.createFromBitmap(buf, { width: size, height: size })
}

function sendCommand(type: string, value?: unknown): void {
  if (win && !win.isDestroyed()) {
    win.webContents.send('orb:command', { type, value })
  }
}

function showOverlay(): void {
  if (!win || win.isDestroyed()) return
  isVisible = true
  trayState.visible = true
  win.setOpacity(1)
  if (!win.isVisible()) {
    win.showInactive()
  }
  win.setAlwaysOnTop(true, 'screen-saver')
  rebuildTrayMenu()
}

function hideOverlay(): void {
  if (!win || win.isDestroyed()) return
  isVisible = false
  trayState.visible = false
  win.setIgnoreMouseEvents(true, { forward: true })
  // Hide visually via opacity=0 + click-through while keeping backgroundThrottling=false
  // so Chromium's WebRTC mic AudioWorklet keeps streaming wake-word PCM cleanly on Windows!
  win.setOpacity(0)
  rebuildTrayMenu()
}

function rebuildTrayMenu(): void {
  if (!tray) return

  const languageItems: MenuItemConstructorOptions[] = [
    {
      label: TRAY_LANGUAGES[0].label,
      type: 'radio',
      checked: !trayState.activeLanguage || trayState.activeLanguage === 'unknown',
      click: () => sendCommand('set_language', 'unknown'),
    },
    { type: 'separator' },
    ...TRAY_LANGUAGES.slice(1).map((lang) => ({
      label: lang.label,
      type: 'radio' as const,
      checked: trayState.activeLanguage === lang.code,
      click: () => sendCommand('set_language', lang.code),
    })),
  ]

  const agentIds = Array.from(
    new Set(['sarvam_chat', 'hermes_runs', ...(trayState.agents || [])]),
  )
  const agentItems: MenuItemConstructorOptions[] = agentIds.map((agentId) => ({
    label: AGENT_LABELS[agentId] || agentId,
    type: 'radio' as const,
    checked: trayState.activeAgent === agentId,
    click: () => sendCommand('set_agent', agentId),
  }))

  const effectiveVoices = trayState.voices.length > 0 ? trayState.voices : FALLBACK_VOICES
  const voiceItems: MenuItemConstructorOptions[] = effectiveVoices.map((v) => {
    const prefix = v.engine === 'sarvam_clone' ? '✨ ' : ''
    return {
      label: `${prefix}${v.display_name} (${v.engine})`,
      type: 'radio' as const,
      checked: v.id === trayState.activeVoice,
      click: () => sendCommand('set_voice', v.id),
    }
  })

  const skinItems: MenuItemConstructorOptions[] = SKIN_OPTIONS.map((skin) => ({
    label: skin.label,
    type: 'radio' as const,
    checked: trayState.activeSkin === skin.id,
    click: () => sendCommand('set_skin', skin.id),
  }))

  const micItems: MenuItemConstructorOptions[] =
    trayState.mics.length > 0
      ? trayState.mics.map((m) => ({
          label: m.label,
          type: 'radio' as const,
          checked: m.deviceId === trayState.activeMicId,
          click: () => sendCommand('set_mic', m.deviceId),
        }))
      : [{ label: 'Default Microphone', enabled: false }]

  const menu = Menu.buildFromTemplate([
    {
      label: isVisible ? `Dismiss Titli (${activeHotkey})` : `Wake Titli (${activeHotkey})`,
      click: () => sendCommand(isVisible ? 'dismiss' : 'wake'),
    },
    ...(!trayState.sarvamConfigured
      ? [
          {
            label: '⚠ Add SARVAM_API_KEY in .env',
            enabled: false,
          } as MenuItemConstructorOptions,
        ]
      : []),
    { type: 'separator' },
    {
      label: '✨ Clone a Voice (Mic / Audio)…',
      click: () => sendCommand('open_voice_clone'),
    },
    {
      label: 'Sync Sarvam Cloned Voices',
      click: () => sendCommand('sync_cloned_voices'),
    },
    {
      label: 'Explain Document (Sarvam Vision)…',
      click: () => sendCommand('pick_document'),
    },
    { type: 'separator' },
    {
      label: 'Language (Sarvam Saaras / Bulbul)',
      submenu: languageItems,
    },
    {
      label: 'Agent Engine',
      submenu: agentItems,
    },
    {
      label: 'Voice Profile',
      submenu: voiceItems,
    },
    {
      label: 'Visualizer Skin',
      submenu: skinItems,
    },
    {
      label: 'Turn Mode',
      submenu: [
        {
          label: 'Wake Word + Continuous',
          type: 'radio',
          checked: trayState.mode === 'wake_continuous',
          click: () => sendCommand('set_mode', 'wake_continuous'),
        },
        {
          label: 'Hands-Free Continuous (Always Active)',
          type: 'radio',
          checked: trayState.mode === 'continuous',
          click: () => sendCommand('set_mode', 'continuous'),
        },
        {
          label: 'Push-to-Talk (Hold Orb / Space)',
          type: 'radio',
          checked: trayState.mode === 'push_to_talk',
          click: () => sendCommand('set_mode', 'push_to_talk'),
        },
      ],
    },
    {
      label: 'Microphone',
      submenu: micItems,
    },
    { type: 'separator' },
    {
      label: 'Show Floating Captions',
      type: 'checkbox',
      checked: trayState.showCaptions,
      click: () => sendCommand('toggle_captions'),
    },
    {
      label: 'Show Latency Metrics',
      type: 'checkbox',
      checked: trayState.showMetrics,
      click: () => sendCommand('toggle_metrics'),
    },
    {
      label: 'New Session',
      click: () => sendCommand('new_session'),
    },
    {
      label: 'Reload Voices from Disk',
      click: () => sendCommand('reload_voices'),
    },
    { type: 'separator' },
    {
      label: 'Quit Titli',
      click: () => app.quit(),
    },
  ])
  tray.setContextMenu(menu)
}

function createOverlayWindow(): void {
  const display = screen.getPrimaryDisplay()
  const { width, height, x, y } = display.workArea
  // Pop up neatly in the bottom-right corner above the taskbar
  const startX = Math.round(x + width - WINDOW_W - 12)
  const startY = Math.round(y + height - WINDOW_H - 12)

  win = new BrowserWindow({
    width: WINDOW_W,
    height: WINDOW_H,
    x: startX,
    y: startY,
    title: 'Titli (तितली) — Sarvam AI Voice',
    frame: false,
    transparent: true,
    hasShadow: false,
    resizable: false,
    maximizable: false,
    minimizable: false,
    skipTaskbar: true,
    alwaysOnTop: true,
    focusable: true,
    backgroundColor: '#00000000',
    show: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false,
    },
  })

  win.setAlwaysOnTop(true, 'screen-saver')
  win.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true })
  win.setIgnoreMouseEvents(true, { forward: true })
  if (!SHOW_ON_START) {
    win.setOpacity(0)
  }

  // Prevent accidental file drops from navigating the overlay window away from React
  win.webContents.on('will-navigate', (ev, targetUrl) => {
    if (DEV_URL && targetUrl.startsWith(DEV_URL)) return
    ev.preventDefault()
  })

  // Grant microphone permission automatically for local voice capture
  win.webContents.session.setPermissionRequestHandler((_wc, permission, callback) => {
    callback(permission === 'media')
  })

  if (DEV_URL) {
    void win.loadURL(DEV_URL)
  } else {
    void win.loadFile(path.join(__dirname, '..', 'dist', 'index.html'))
  }
}

app.commandLine.appendSwitch('autoplay-policy', 'no-user-gesture-required')

const gotLock = app.requestSingleInstanceLock()
if (!gotLock) {
  app.quit()
}

app.whenReady().then(() => {
  createOverlayWindow()

  tray = new Tray(buildTrayIcon())
  tray.setToolTip('Titli (तितली) — Sarvam AI Voice')
  tray.on('click', () => sendCommand(isVisible ? 'dismiss' : 'wake'))

  const candidates = [PREFERRED_HOTKEY, 'CommandOrControl+Shift+Space', 'Alt+Shift+H']
  for (const hk of candidates) {
    if (globalShortcut.register(hk, () => sendCommand(isVisible ? 'dismiss' : 'wake'))) {
      activeHotkey = hk
      break
    }
  }
  rebuildTrayMenu()

  ipcMain.handle('orb:get-config', () => resolveHubConfig())

  ipcMain.handle('orb:pick-document', async (): Promise<PickedDocumentFile | null> => {
    const res = await dialog.showOpenDialog({
      title: 'Select Indian Document or Image for Sarvam Vision',
      properties: ['openFile'],
      filters: [{ name: 'Documents & Images', extensions: ['pdf', 'png', 'jpg', 'jpeg', 'webp'] }],
    })
    if (res.canceled || res.filePaths.length === 0) return null
    const filePath = res.filePaths[0]
    const stat = await fs.promises.stat(filePath)
    if (stat.size > 25 * 1024 * 1024) {
      throw new Error('Document exceeds 25 MB limit')
    }
    const buf = await fs.promises.readFile(filePath)
    return {
      name: path.basename(filePath),
      mimeType: guessMimeType(filePath),
      bytes: new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength),
    }
  })

  ipcMain.handle('orb:pick-audio', async (): Promise<PickedAudioFile | null> => {
    const res = await dialog.showOpenDialog({
      title: 'Select 10–15s Voice Reference Audio for Sarvam Instant Voice Cloning',
      properties: ['openFile'],
      filters: [
        { name: 'Audio Files', extensions: ['wav', 'mp3', 'm4a', 'ogg', 'flac', 'webm'] },
      ],
    })
    if (res.canceled || res.filePaths.length === 0) return null
    const filePath = res.filePaths[0]
    const stat = await fs.promises.stat(filePath)
    if (stat.size > 25 * 1024 * 1024) {
      throw new Error('Audio file exceeds 25 MB limit')
    }
    const buf = await fs.promises.readFile(filePath)
    return {
      name: path.basename(filePath),
      mimeType: guessMimeType(filePath),
      bytes: new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength),
    }
  })

  ipcMain.on('orb:interactive', (_ev, interactive: boolean) => {
    if (!win || win.isDestroyed() || !isVisible) return
    win.setIgnoreMouseEvents(!interactive, { forward: true })
  })

  ipcMain.on('orb:show', () => showOverlay())
  ipcMain.on('orb:hide', () => hideOverlay())
  ipcMain.on('orb:focus', () => {
    if (!win || win.isDestroyed()) return
    showOverlay()
    win.setIgnoreMouseEvents(false)
    win.focus()
  })

  ipcMain.on('orb:drag', (_ev, { dx, dy }: { dx: number; dy: number }) => {
    if (!win || win.isDestroyed()) return
    const [bx, by] = win.getPosition()
    win.setPosition(Math.round(bx + dx), Math.round(by + dy))
  })

  ipcMain.on('orb:tray-sync', (_ev, next: Partial<TraySyncState>) => {
    trayState = { ...trayState, ...next }
    rebuildTrayMenu()
  })
})

app.on('will-quit', () => {
  globalShortcut.unregisterAll()
})

app.on('window-all-closed', () => {
  app.quit()
})
