import { useCallback, useEffect, useRef, useState } from 'react'
import { SiriGeminiButterfly } from './visualizers/SiriGeminiButterfly'
import { SiriGeminiStar } from './visualizers/SiriGeminiStar'
import { SiriGeminiOrb } from './visualizers/SiriGeminiOrb'
import type { OrbState } from './visualizers/types'
import {
  VoiceClient,
  type ApprovalPrompt,
  type LatencyMetrics,
} from './audio/voice-client'
import type { OrbMicItem, OrbVoiceItem, VisualizerSkin } from './env'

const DEFAULT_WS_URL =
  import.meta.env.VITE_VOICE_HUB_WS_URL || 'ws://127.0.0.1:8085/ws/voice'
const DEFAULT_TOKEN = import.meta.env.VITE_VOICE_HUB_TOKEN || ''

const SKIN_STORAGE_KEY = 'titli_visualizer_skin'
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024
const ACCEPTED_DOC_RE = /\.(pdf|png|jpe?g|webp)$/i
const ACCEPTED_AUDIO_RE = /\.(wav|mp3|m4a|ogg|flac|webm)$/i
const CLONE_RECORD_DURATION_S = 12

const STATE_LABELS: Record<OrbState, string> = {
  sleeping: 'Sleeping',
  listening: 'Listening',
  transcribing: 'Understanding…',
  thinking: 'Thinking…',
  tool_running: 'Running tool',
  approval_needed: 'Approval needed',
  speaking: 'Speaking',
}

interface LanguageDisplay {
  code: string
  badge: string
  englishName: string
}

const LANGUAGE_META: Record<string, LanguageDisplay> = {
  unknown: { code: 'unknown', badge: 'Auto', englishName: 'Auto-Detect (Code-Mix)' },
  'hi-IN': { code: 'hi-IN', badge: 'हिन्दी (hi-IN)', englishName: 'Hindi' },
  'en-IN': { code: 'en-IN', badge: 'English (en-IN)', englishName: 'Indian English' },
  'ta-IN': { code: 'ta-IN', badge: 'தமிழ் (ta-IN)', englishName: 'Tamil' },
  'bn-IN': { code: 'bn-IN', badge: 'বাংলা (bn-IN)', englishName: 'Bengali' },
  'mr-IN': { code: 'mr-IN', badge: 'मराठी (mr-IN)', englishName: 'Marathi' },
  'te-IN': { code: 'te-IN', badge: 'తెలుగు (te-IN)', englishName: 'Telugu' },
  'kn-IN': { code: 'kn-IN', badge: 'ಕನ್ನಡ (kn-IN)', englishName: 'Kannada' },
  'ml-IN': { code: 'ml-IN', badge: 'മലയാളം (ml-IN)', englishName: 'Malayalam' },
  'gu-IN': { code: 'gu-IN', badge: 'ગુજરાતી (gu-IN)', englishName: 'Gujarati' },
  'pa-IN': { code: 'pa-IN', badge: 'ਪੰਜਾਬੀ (pa-IN)', englishName: 'Punjabi' },
  'od-IN': { code: 'od-IN', badge: 'ଓଡ଼ିଆ (od-IN)', englishName: 'Odia' },
  'as-IN': { code: 'as-IN', badge: 'অসমীয়া (as-IN)', englishName: 'Assamese' },
  'ur-IN': { code: 'ur-IN', badge: 'اردو (ur-IN)', englishName: 'Urdu' },
  'ne-IN': { code: 'ne-IN', badge: 'नेपाली (ne-IN)', englishName: 'Nepali' },
  'kok-IN': { code: 'kok-IN', badge: 'कोंकणी (kok-IN)', englishName: 'Konkani' },
  'ks-IN': { code: 'ks-IN', badge: 'کٲشُر (ks-IN)', englishName: 'Kashmiri' },
  'sd-IN': { code: 'sd-IN', badge: 'سنڌي (sd-IN)', englishName: 'Sindhi' },
  'sa-IN': { code: 'sa-IN', badge: 'संस्कृतम् (sa-IN)', englishName: 'Sanskrit' },
  'sat-IN': { code: 'sat-IN', badge: 'ᱥᱟᱱᱛᱟᱲᱤ (sat-IN)', englishName: 'Santali' },
  'mni-IN': { code: 'mni-IN', badge: 'মৈতৈলোন্ (mni-IN)', englishName: 'Manipuri' },
  'brx-IN': { code: 'brx-IN', badge: 'बड़ो (brx-IN)', englishName: 'Bodo' },
  'mai-IN': { code: 'mai-IN', badge: 'मैथिली (mai-IN)', englishName: 'Maithili' },
  'doi-IN': { code: 'doi-IN', badge: 'डोगरी (doi-IN)', englishName: 'Dogri' },
}

const QUICK_CYCLE_LANGS = [
  'unknown',
  'hi-IN',
  'en-IN',
  'ta-IN',
  'bn-IN',
  'mr-IN',
  'te-IN',
  'kn-IN',
  'ml-IN',
  'gu-IN',
  'pa-IN',
  'od-IN',
]

const CLONE_LANGUAGE_OPTIONS = [
  'hi-IN',
  'en-IN',
  'ta-IN',
  'bn-IN',
  'mr-IN',
  'te-IN',
  'kn-IN',
  'ml-IN',
  'gu-IN',
  'pa-IN',
  'od-IN',
  'unknown',
]

const SHORT_LANG_ALIASES: Record<string, string> = {
  auto: 'unknown',
  unknown: 'unknown',
  hi: 'hi-IN',
  en: 'en-IN',
  ta: 'ta-IN',
  bn: 'bn-IN',
  mr: 'mr-IN',
  te: 'te-IN',
  kn: 'kn-IN',
  ml: 'ml-IN',
  gu: 'gu-IN',
  pa: 'pa-IN',
  od: 'od-IN',
  or: 'od-IN',
  'or-in': 'od-IN',
  as: 'as-IN',
  ur: 'ur-IN',
  ne: 'ne-IN',
  sa: 'sa-IN',
}

function normalizeLangCode(raw: string): string {
  const trimmed = (raw || '').trim()
  if (!trimmed) return 'unknown'
  if (LANGUAGE_META[trimmed]) return trimmed
  const lower = trimmed.toLowerCase().replace(/_/g, '-')
  if (SHORT_LANG_ALIASES[lower]) return SHORT_LANG_ALIASES[lower]
  const match = Object.keys(LANGUAGE_META).find((k) => k.toLowerCase() === lower)
  return match || trimmed
}

function formatLanguageBadge(code: string): LanguageDisplay {
  const norm = normalizeLangCode(code)
  return LANGUAGE_META[norm] || { code: norm, badge: norm, englishName: norm }
}

function formatAgentChip(agentId: string): string {
  if (agentId === 'sarvam_chat') return 'Sarvam 105B'
  if (agentId === 'hermes_runs') return 'Hermes OS'
  return agentId
}

function suggestVoiceNameFromFilename(filename: string): string {
  const stem = filename.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim()
  if (!stem) return 'My Voice'
  return stem
    .split(/\s+/)
    .slice(0, 3)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ')
    .slice(0, 36)
}

function loadSavedSkin(): VisualizerSkin {
  try {
    const saved =
      localStorage.getItem(SKIN_STORAGE_KEY) || localStorage.getItem('hermes_sarvam_skin')
    if (saved === 'butterfly' || saved === 'star' || saved === 'orb') return saved
  } catch {
    // ignore storage errors
  }
  return 'butterfly'
}

export function App() {
  const isElectron = Boolean(window.orbBridge?.isElectron)

  const [connected, setConnected] = useState(false)
  const [state, setState] = useState<OrbState>(isElectron ? 'sleeping' : 'listening')
  const [visible, setVisible] = useState(!isElectron)
  const [mode, setMode] = useState('wake_continuous')
  const [activeLanguage, setActiveLanguage] = useState('unknown')
  const [detectedLanguage, setDetectedLanguage] = useState('')
  const [activeAgent, setActiveAgent] = useState('sarvam_chat')
  const [agents, setAgents] = useState<string[]>(['sarvam_chat', 'hermes_runs'])
  const [activeVoice, setActiveVoice] = useState('sarvam_hinglish_default')
  const [voices, setVoices] = useState<OrbVoiceItem[]>([])
  const [activeSkin, setActiveSkin] = useState<VisualizerSkin>(loadSavedSkin)
  const [activeMicId, setActiveMicId] = useState('')
  const [mics, setMics] = useState<OrbMicItem[]>([])
  const [micMeter, setMicMeter] = useState(0)
  const [toolLabel, setToolLabel] = useState<string | null>(null)
  const [caption, setCaption] = useState('')
  const [approval, setApproval] = useState<ApprovalPrompt | null>(null)
  const [metrics, setMetrics] = useState<LatencyMetrics | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [showCaptions, setShowCaptions] = useState(true)
  const [showMetrics, setShowMetrics] = useState(false)
  const [pttHeld, setPttHeld] = useState(false)
  const [sarvamConfigured, setSarvamConfigured] = useState(true)
  const [setupBannerDismissed, setSetupBannerDismissed] = useState(false)
  const [isDragOver, setIsDragOver] = useState(false)
  const [docParsingName, setDocParsingName] = useState<string | null>(null)

  // Inline One-Click Voice Cloning Card state
  const [cloneOpen, setCloneOpen] = useState(false)
  const [cloneName, setCloneName] = useState('')
  const [cloneLang, setCloneLang] = useState('hi-IN')
  const [cloneFile, setCloneFile] = useState<Blob | null>(null)
  const [cloneFileName, setCloneFileName] = useState('')
  const [cloneRecording, setCloneRecording] = useState(false)
  const [cloneElapsed, setCloneElapsed] = useState(0)
  const [cloneRms, setCloneRms] = useState(0)
  const [cloneSubmitting, setCloneSubmitting] = useState(false)
  const [cloneSpeakGreeting, setCloneSpeakGreeting] = useState(true)
  const [cloneNotice, setCloneNotice] = useState<string | null>(null)
  const [handsfreeClone, setHandsfreeClone] = useState<{
    active: boolean
    processing: boolean
    name: string
    elapsed: number
    remaining: number
    duration: number
    rms: number
  } | null>(null)

  const clientRef = useRef<VoiceClient | null>(null)
  const audioInputRef = useRef<HTMLInputElement | null>(null)
  const cloneNameInputRef = useRef<HTMLInputElement | null>(null)
  const activeLanguageRef = useRef(activeLanguage)
  const detectedLanguageRef = useRef(detectedLanguage)
  const sarvamConfiguredRef = useRef(sarvamConfigured)
  const stateRef = useRef<OrbState>(state)
  const dragDepthRef = useRef(0)
  const dragRef = useRef<{ active: boolean; lastX: number; lastY: number }>({
    active: false,
    lastX: 0,
    lastY: 0,
  })
  const hideTimerRef = useRef<number | null>(null)

  activeLanguageRef.current = activeLanguage
  detectedLanguageRef.current = detectedLanguage
  sarvamConfiguredRef.current = sarvamConfigured
  stateRef.current = state

  useEffect(() => {
    if (!isElectron) {
      document.body.classList.add('browser-preview')
    }
  }, [isElectron])

  const revealOrb = useCallback(() => {
    if (hideTimerRef.current !== null) {
      window.clearTimeout(hideTimerRef.current)
      hideTimerRef.current = null
    }
    window.orbBridge?.showOverlay()
    setVisible(true)
  }, [])

  const closeCloneCard = useCallback(() => {
    clientRef.current?.cancelCloneRecording()
    setCloneRecording(false)
    setCloneElapsed(0)
    setCloneRms(0)
    setCloneNotice(null)
    setCloneOpen(false)
  }, [])

  const concealOrb = useCallback(() => {
    closeCloneCard()
    setVisible(false)
    setCaption('')
    setToolLabel(null)
    setApproval(null)
    if (hideTimerRef.current !== null) {
      window.clearTimeout(hideTimerRef.current)
    }
    // Let CSS spring scale-down animation complete before setting opacity=0
    hideTimerRef.current = window.setTimeout(() => {
      window.orbBridge?.hideOverlay()
    }, 320)
  }, [closeCloneCard])

  const openCloneCard = useCallback(
    (preloaded?: { file: Blob; filename: string }) => {
      revealOrb()
      window.orbBridge?.focusWindow?.()
      setErrorMsg(null)
      setCloneNotice(null)
      const preferredLang =
        activeLanguageRef.current && activeLanguageRef.current !== 'unknown'
          ? activeLanguageRef.current
          : detectedLanguageRef.current && detectedLanguageRef.current !== 'unknown'
            ? detectedLanguageRef.current
            : 'hi-IN'
      setCloneLang(CLONE_LANGUAGE_OPTIONS.includes(preferredLang) ? preferredLang : 'hi-IN')
      if (preloaded) {
        setCloneFile(preloaded.file)
        setCloneFileName(preloaded.filename)
        setCloneName((prev) => prev.trim() || suggestVoiceNameFromFilename(preloaded.filename))
      }
      setCloneOpen(true)
      window.setTimeout(() => cloneNameInputRef.current?.focus(), 60)
    },
    [revealOrb],
  )

  const selectSkin = useCallback((skin: VisualizerSkin) => {
    setActiveSkin(skin)
    try {
      localStorage.setItem(SKIN_STORAGE_KEY, skin)
    } catch {
      // ignore storage errors
    }
  }, [])

  const handleSyncClonedVoices = useCallback(async () => {
    const client = clientRef.current
    if (!client) return
    revealOrb()
    if (!sarvamConfiguredRef.current) {
      setErrorMsg('Add SARVAM_API_KEY in .env to sync Sarvam cloned voices.')
      return
    }
    setErrorMsg(null)
    setCaption('Syncing Sarvam cloned voices…')
    try {
      const res = await client.syncClonedVoices()
      if (res.voices.length > 0) {
        setVoices(res.voices)
      }
      client.sendControl({ type: 'reload_voices' })
      setCaption(
        res.total > 0
          ? `✨ Synced ${res.synced} cloned voice(s) (${res.total} saved on Sarvam).`
          : 'No saved cloned voices on Sarvam yet — use Clone a Voice to create one!',
      )
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to sync Sarvam cloned voices')
    }
  }, [revealOrb])

  const handleDocumentExplain = useCallback(
    async (file: Blob, filename: string) => {
      const client = clientRef.current
      if (!client) return
      if (!ACCEPTED_DOC_RE.test(filename)) {
        setErrorMsg('Drop a PDF/Image (Sarvam Vision) or Audio file (Clone Voice).')
        revealOrb()
        return
      }
      if (file.size > MAX_UPLOAD_BYTES) {
        setErrorMsg('Document exceeds 25 MB limit.')
        revealOrb()
        return
      }
      if (!sarvamConfiguredRef.current) {
        setErrorMsg('Add SARVAM_API_KEY in .env to parse documents with Sarvam Vision.')
        revealOrb()
        return
      }

      revealOrb()
      setErrorMsg(null)
      setDocParsingName(filename)
      setCaption(`Parsing ${filename} with Sarvam Vision…`)

      const effectiveLang =
        activeLanguageRef.current !== 'unknown'
          ? activeLanguageRef.current
          : detectedLanguageRef.current || 'en-IN'
      const langMeta = formatLanguageBadge(effectiveLang)

      try {
        const result = await client.parseDocument(file, filename, effectiveLang)
        if (!result.text) {
          throw new Error('Sarvam Vision returned no readable text from this document.')
        }
        const excerpt = result.text.slice(0, 6000)
        if (stateRef.current === 'sleeping') {
          client.sendControl({ type: 'wake' })
        }
        setCaption(`Explaining ${filename} in ${langMeta.englishName}…`)
        const langDirective =
          effectiveLang && effectiveLang !== 'unknown'
            ? `Respond naturally out loud in ${langMeta.englishName} (${langMeta.code}).`
            : 'Respond naturally out loud in the document language or clear Hinglish.'
        client.sendControl({
          type: 'text_input',
          language: effectiveLang,
          text:
            `I just uploaded "${filename}" parsed by Sarvam Vision. ` +
            `Explain the key points concisely for voice playback in 3-5 spoken sentences. ${langDirective}\n\n` +
            `Extracted document content:\n${excerpt}`,
        })
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Sarvam Vision document parse failed')
      } finally {
        setDocParsingName(null)
      }
    },
    [revealOrb],
  )

  const handleToggleCloneRecord = useCallback(async () => {
    const client = clientRef.current
    if (!client) return
    if (cloneRecording) {
      client.stopCloneRecording()
      return
    }
    setCloneNotice(null)
    setCloneRecording(true)
    setCloneElapsed(0)
    setCloneRms(0)
    try {
      const wavBlob = await client.startCloneRecording(
        CLONE_RECORD_DURATION_S,
        (elapsedSec, rms) => {
          setCloneElapsed(elapsedSec)
          setCloneRms(rms)
        },
      )
      setCloneFile(wavBlob)
      setCloneFileName('mic_sample_16k.wav')
      setCloneName((prev) => prev.trim() || 'My Titli Voice')
      setCloneNotice(`Captured ${Math.min(CLONE_RECORD_DURATION_S, wavBlob.size / 32000).toFixed(1)}s mic sample`)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Recording failed'
      if (msg !== 'Recording cancelled') {
        setCloneNotice(msg)
      }
    } finally {
      setCloneRecording(false)
      setCloneRms(0)
    }
  }, [cloneRecording])

  const handlePickCloneAudio = useCallback(async () => {
    setCloneNotice(null)
    if (window.orbBridge?.pickAudio) {
      try {
        const picked = await window.orbBridge.pickAudio()
        if (!picked) return
        const copy = new Uint8Array(picked.bytes.byteLength)
        copy.set(picked.bytes)
        const blob = new Blob([copy.buffer], { type: picked.mimeType })
        setCloneFile(blob)
        setCloneFileName(picked.name)
        setCloneName((prev) => prev.trim() || suggestVoiceNameFromFilename(picked.name))
      } catch (err) {
        setCloneNotice(err instanceof Error ? err.message : 'Failed to open audio file')
      }
      return
    }
    audioInputRef.current?.click()
  }, [])

  const handleCloneSubmit = useCallback(async () => {
    const client = clientRef.current
    if (!client || cloneSubmitting || cloneRecording) return
    if (!sarvamConfiguredRef.current) {
      setCloneNotice('Add SARVAM_API_KEY in .env to enable Sarvam Instant Voice Cloning.')
      return
    }
    const cleanName = cloneName.trim()
    if (!cleanName) {
      setCloneNotice('Enter a name for your cloned voice.')
      cloneNameInputRef.current?.focus()
      return
    }
    if (!cloneFile) {
      setCloneNotice('Record 12s on mic or upload an audio clip first.')
      return
    }
    if (cloneFile.size > MAX_UPLOAD_BYTES) {
      setCloneNotice('Audio file exceeds 25 MB limit.')
      return
    }

    setCloneSubmitting(true)
    setCloneNotice('Uploading sample to Sarvam Instant Voice Cloning…')
    try {
      const res = await client.cloneVoice({
        file: cloneFile,
        filename: cloneFileName || 'voice_sample.wav',
        name: cleanName,
        language: cloneLang,
        removeBackgroundNoise: true,
        activate: true,
      })

      if (res.voices && res.voices.length > 0) {
        setVoices(res.voices)
      }
      const nextVoiceId = res.profile_id || res.active_voice || ''
      if (nextVoiceId) {
        setActiveVoice(nextVoiceId)
      }
      client.sendControl({ type: 'reload_voices' })
      if (nextVoiceId) {
        client.sendControl({ type: 'set_voice', voice: nextVoiceId })
      }

      const greetingLang = cloneLang !== 'unknown' ? cloneLang : 'hi-IN'
      const langMeta = formatLanguageBadge(greetingLang)
      setCloneOpen(false)
      setCloneFile(null)
      setCloneFileName('')
      setCloneNotice(null)
      setErrorMsg(null)
      setCaption(`✨ Cloned & activated "${res.display_name || cleanName}"!`)

      if (cloneSpeakGreeting) {
        if (stateRef.current === 'sleeping') {
          client.sendControl({ type: 'wake' })
        }
        client.sendControl({
          type: 'text_input',
          language: greetingLang,
          text:
            `Introduce yourself warmly in 1-2 short spoken sentences as Titli speaking in the newly cloned "${res.display_name || cleanName}" voice. ` +
            `Speak naturally in ${langMeta.englishName} (${langMeta.code}).`,
        })
      }
    } catch (err) {
      setCloneNotice(err instanceof Error ? err.message : 'Voice cloning failed')
    } finally {
      setCloneSubmitting(false)
    }
  }, [cloneFile, cloneFileName, cloneLang, cloneName, cloneRecording, cloneSpeakGreeting, cloneSubmitting])

  // Prevent Electron window from navigating away when a file is dropped anywhere
  useEffect(() => {
    const preventNav = (e: DragEvent) => {
      e.preventDefault()
    }
    window.addEventListener('dragover', preventNav)
    window.addEventListener('drop', preventNav)
    return () => {
      window.removeEventListener('dragover', preventNav)
      window.removeEventListener('drop', preventNav)
    }
  }, [])

  // Sync live metadata back to Electron's system tray menu
  useEffect(() => {
    window.orbBridge?.syncTrayState({
      visible,
      mode,
      activeLanguage,
      detectedLanguage,
      activeAgent,
      agents,
      activeVoice,
      voices,
      activeSkin,
      activeMicId,
      mics,
      showCaptions,
      showMetrics,
      sarvamConfigured,
    })
  }, [
    visible,
    mode,
    activeLanguage,
    detectedLanguage,
    activeAgent,
    agents,
    activeVoice,
    voices,
    activeSkin,
    activeMicId,
    mics,
    showCaptions,
    showMetrics,
    sarvamConfigured,
  ])

  // Gentle 15fps mic level readout for the listening HUD pill so user sees live mic pickup
  useEffect(() => {
    if (!visible || state !== 'listening') {
      setMicMeter(0)
      return
    }
    const id = window.setInterval(() => {
      const lvl = clientRef.current?.getMicLevel() || 0
      setMicMeter((prev) => prev * 0.45 + lvl * 0.55)
    }, 66)
    return () => window.clearInterval(id)
  }, [visible, state])

  // Connect full-duplex VoiceClient to Voice Hub (/ws/voice) with Electron/env auth handoff
  useEffect(() => {
    let cancelled = false
    let client: VoiceClient | null = null

    const boot = async () => {
      let wsUrl = DEFAULT_WS_URL
      let apiKey = DEFAULT_TOKEN
      let showOnStart = false
      if (window.orbBridge?.getConfig) {
        try {
          const cfg = await window.orbBridge.getConfig()
          if (cfg?.wsUrl) wsUrl = cfg.wsUrl
          if (cfg?.apiKey) apiKey = cfg.apiKey
          if (cfg?.showOnStart) showOnStart = true
        } catch {
          // fallback to defaults
        }
      }
      if (cancelled) return
      if (showOnStart) {
        revealOrb()
      }
      let autoWoke = false

      client = new VoiceClient(
        wsUrl,
        {
          onConnected: (ok) => {
            setConnected(ok)
            if (ok) setErrorMsg(null)
          },
          onReady: (info) => {
            setMode(info.mode)
            setState(info.state)
            setActiveVoice(info.activeVoice)
            setVoices(info.voices)
            setActiveLanguage(normalizeLangCode(info.activeLanguage))
            setActiveAgent(info.activeAgent)
            setAgents(info.agents)
            setSarvamConfigured(info.sarvamConfigured)
            if (info.sarvamConfigured) {
              setSetupBannerDismissed(false)
            }
            if (showOnStart && !autoWoke) {
              autoWoke = true
              revealOrb()
              if (info.state === 'sleeping') {
                client?.sendControl({ type: 'wake' })
              }
            } else if (info.state !== 'sleeping' || !isElectron) {
              revealOrb()
            }
          },
          onState: (nextState, extra) => {
            setState(nextState)
            if (nextState === 'tool_running') {
              const detail = extra?.preview
                ? `${extra.tool}: ${extra.preview}`
                : extra?.tool || 'Working…'
              setToolLabel(detail)
            } else {
              setToolLabel(null)
            }
            if (nextState !== 'sleeping') {
              revealOrb()
            }
          },
          onWake: () => {
            setErrorMsg(null)
            setCaption('')
            revealOrb()
          },
          onDismiss: () => {
            setHandsfreeClone(null)
            concealOrb()
          },
          onTranscript: (role, text, _final, lang) => {
            if (lang) {
              const norm = normalizeLangCode(lang)
              if (norm !== 'unknown') {
                setDetectedLanguage(norm)
              }
            }
            setCaption(role === 'user' ? `“${text}”` : text)
          },
          onLanguageDetected: (lang) => {
            const norm = normalizeLangCode(lang)
            if (norm !== 'unknown') {
              setDetectedLanguage(norm)
            }
          },
          onLanguageChanged: (lang) => {
            const norm = normalizeLangCode(lang)
            setActiveLanguage(norm)
            if (norm === 'unknown') {
              setDetectedLanguage('')
            } else {
              setDetectedLanguage(norm)
            }
          },
          onAgentChanged: (agent) => {
            setActiveAgent(agent)
          },
          onApproval: (prompt) => {
            setApproval(prompt)
            if (prompt) revealOrb()
          },
          onMetrics: (m) => setMetrics(m),
          onVoiceChanged: (vid) => setActiveVoice(vid),
          onVoicesReloaded: (info) => {
            if (info.activeVoice) setActiveVoice(info.activeVoice)
            setVoices(info.voices)
          },
          onModeChanged: (m) => {
            setMode(m)
            if (m !== 'wake_continuous') revealOrb()
          },
          onMicDevices: (list, curId) => {
            setMics(list)
            setActiveMicId(curId)
          },
          onHandsfreeCloneStart: (info) => {
            setErrorMsg(null)
            setHandsfreeClone({
              active: true,
              processing: false,
              name: info.name,
              elapsed: 0,
              remaining: info.durationS,
              duration: info.durationS,
              rms: 0,
            })
            revealOrb()
          },
          onHandsfreeCloneProgress: (info) => {
            setHandsfreeClone({
              active: true,
              processing: false,
              name: info.name,
              elapsed: info.elapsedS,
              remaining: info.remainingS,
              duration: info.durationS,
              rms: info.rms,
            })
          },
          onHandsfreeCloneComplete: (info) => {
            setHandsfreeClone((prev) =>
              prev
                ? { ...prev, active: true, processing: true, elapsed: prev.duration, remaining: 0 }
                : {
                    active: true,
                    processing: true,
                    name: info.name,
                    elapsed: info.durationS,
                    remaining: 0,
                    duration: info.durationS,
                    rms: 0,
                  },
            )
          },
          onVoiceCloned: (info) => {
            setHandsfreeClone(null)
            if (info.profileId) {
              setActiveVoice(info.profileId)
            }
            setCaption(`Cloned voice active: ${info.displayName}`)
          },
          onError: (msg) => {
            setHandsfreeClone(null)
            setErrorMsg(msg)
            revealOrb()
          },
        },
        apiKey,
      )

      clientRef.current = client
      void client.start()
    }

    void boot()
    return () => {
      cancelled = true
      client?.dispose()
      if (clientRef.current === client) {
        clientRef.current = null
      }
    }
  }, [isElectron, revealOrb, concealOrb])

  // Subscribe to Electron tray & global hotkey commands
  useEffect(() => {
    if (!window.orbBridge) return
    return window.orbBridge.onCommand((cmd) => {
      const client = clientRef.current
      if (!client) return
      switch (cmd.type) {
        case 'wake':
          revealOrb()
          client.sendControl({ type: 'wake' })
          break
        case 'dismiss':
          client.sendControl({ type: 'dismiss' })
          concealOrb()
          break
        case 'open_voice_clone':
          openCloneCard()
          break
        case 'sync_cloned_voices':
          void handleSyncClonedVoices()
          break
        case 'set_mode':
          if (typeof cmd.value === 'string') {
            client.sendControl({ type: 'set_mode', mode: cmd.value })
          }
          break
        case 'set_language':
          if (typeof cmd.value === 'string') {
            const norm = normalizeLangCode(cmd.value)
            setActiveLanguage(norm)
            if (norm === 'unknown') setDetectedLanguage('')
            client.setLanguage(norm)
          }
          break
        case 'set_agent':
          if (typeof cmd.value === 'string') {
            setActiveAgent(cmd.value)
            client.setAgent(cmd.value)
          }
          break
        case 'set_voice':
          if (typeof cmd.value === 'string') {
            client.sendControl({ type: 'set_voice', voice: cmd.value })
          }
          break
        case 'set_skin':
          if (cmd.value === 'butterfly' || cmd.value === 'star' || cmd.value === 'orb') {
            selectSkin(cmd.value)
          }
          break
        case 'set_mic':
          if (typeof cmd.value === 'string') {
            void client.setMicDevice(cmd.value).catch((err) => {
              setErrorMsg(err instanceof Error ? err.message : 'Failed to switch microphone')
            })
          }
          break
        case 'pick_document':
          if (window.orbBridge?.pickDocument) {
            revealOrb()
            void window.orbBridge
              .pickDocument()
              .then((picked) => {
                if (!picked) return
                const copy = new Uint8Array(picked.bytes.byteLength)
                copy.set(picked.bytes)
                const blob = new Blob([copy.buffer], { type: picked.mimeType })
                void handleDocumentExplain(blob, picked.name)
              })
              .catch((err) => {
                setErrorMsg(err instanceof Error ? err.message : 'Failed to open document')
              })
          }
          break
        case 'toggle_captions':
          setShowCaptions((v) => !v)
          break
        case 'toggle_metrics':
          setShowMetrics((v) => !v)
          break
        case 'new_session':
          setCaption('')
          client.sendControl({ type: 'new_session' })
          break
        case 'reload_voices':
          void client
            .reloadVoices()
            .then((v) => {
              if (v.length > 0) setVoices(v)
            })
            .catch((err) => {
              setErrorMsg(err instanceof Error ? err.message : 'Failed to reload voices')
            })
          break
      }
    })
  }, [
    revealOrb,
    concealOrb,
    selectSkin,
    handleDocumentExplain,
    openCloneCard,
    handleSyncClonedVoices,
  ])

  // Keyboard shortcuts when overlay has focus (Esc closes clone card or dismisses; Space = PTT)
  useEffect(() => {
    const isEditable = (target: EventTarget | null) =>
      target instanceof HTMLElement && Boolean(target.closest('input, textarea, select'))

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && visible) {
        if (cloneOpen) {
          closeCloneCard()
          return
        }
        clientRef.current?.sendControl({ type: 'dismiss' })
        concealOrb()
      } else if (
        e.code === 'Space' &&
        mode === 'push_to_talk' &&
        !e.repeat &&
        !cloneOpen &&
        !isEditable(e.target)
      ) {
        e.preventDefault()
        setPttHeld(true)
        clientRef.current?.sendControl({ type: 'ptt_start' })
      }
    }
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space' && mode === 'push_to_talk' && !cloneOpen && !isEditable(e.target)) {
        e.preventDefault()
        setPttHeld(false)
        clientRef.current?.sendControl({ type: 'ptt_end' })
      }
    }
    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
    }
  }, [visible, mode, cloneOpen, concealOrb, closeCloneCard])

  const getSpectrum = useCallback(() => {
    return (
      clientRef.current?.getSpectrum() || {
        bass: 0,
        mid: 0,
        treble: 0,
        level: 0,
      }
    )
  }, [])

  // Drag floating orb across screen
  const onPointerDown = (e: React.PointerEvent) => {
    if ((e.target as HTMLElement).closest('button, input, select, label')) return
    dragRef.current = { active: true, lastX: e.screenX, lastY: e.screenY }
    ;(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId)
  }

  const onPointerMove = (e: React.PointerEvent) => {
    if (!dragRef.current.active) return
    const dx = e.screenX - dragRef.current.lastX
    const dy = e.screenY - dragRef.current.lastY
    dragRef.current.lastX = e.screenX
    dragRef.current.lastY = e.screenY
    window.orbBridge?.dragBy(dx, dy)
  }

  const onPointerUp = (e: React.PointerEvent) => {
    dragRef.current.active = false
    try {
      ;(e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId)
    } catch {
      // ignore if not captured
    }
  }

  const setInteractive = (interactive: boolean) => {
    window.orbBridge?.setInteractive(interactive)
  }

  // Drag-and-drop PDF/PNG/JPG (Sarvam Vision) OR WAV/MP3/M4A/OGG/FLAC (Sarvam Voice Clone)
  const onFileDragEnter = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setInteractive(true)
    dragDepthRef.current += 1
    setIsDragOver(true)
  }

  const onFileDragOver = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    e.dataTransfer.dropEffect = 'copy'
  }

  const onFileDragLeave = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1)
    if (dragDepthRef.current === 0) {
      setIsDragOver(false)
    }
  }

  const onFileDrop = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    dragDepthRef.current = 0
    setIsDragOver(false)
    const file = e.dataTransfer.files?.[0]
    if (!file) return

    if (ACCEPTED_AUDIO_RE.test(file.name)) {
      if (file.size > MAX_UPLOAD_BYTES) {
        setErrorMsg('Audio file exceeds 25 MB limit.')
        revealOrb()
        return
      }
      openCloneCard({ file, filename: file.name })
      return
    }
    void handleDocumentExplain(file, file.name)
  }

  const handleApproval = (choice: string) => {
    if (!approval) return
    clientRef.current?.sendControl({
      type: 'approval',
      choice,
      run_id: approval.run_id,
      approval_id: approval.approval_id,
    })
    setApproval(null)
  }

  const cycleLanguage = () => {
    const idx = QUICK_CYCLE_LANGS.indexOf(activeLanguage)
    const next = QUICK_CYCLE_LANGS[(idx + 1) % QUICK_CYCLE_LANGS.length]
    setActiveLanguage(next)
    if (next === 'unknown') setDetectedLanguage('')
    clientRef.current?.setLanguage(next)
  }

  const toggleAgent = () => {
    const next = activeAgent === 'sarvam_chat' ? 'hermes_runs' : 'sarvam_chat'
    setActiveAgent(next)
    clientRef.current?.setAgent(next)
  }

  const displayLangCode =
    activeLanguage && activeLanguage !== 'unknown'
      ? activeLanguage
      : detectedLanguage || 'unknown'
  const displayLang = formatLanguageBadge(displayLangCode)
  const isAutoDetected =
    activeLanguage === 'unknown' && Boolean(detectedLanguage) && detectedLanguage !== 'unknown'

  const activeVoiceObj = voices.find((v) => v.id === activeVoice)
  const isClonedVoiceActive = activeVoiceObj?.engine === 'sarvam_clone'

  const showSetupBanner = connected && !sarvamConfigured && !setupBannerDismissed && !cloneOpen

  const showPill =
    cloneOpen ||
    Boolean(approval) ||
    Boolean(errorMsg) ||
    Boolean(toolLabel) ||
    Boolean(docParsingName) ||
    isDragOver ||
    showSetupBanner ||
    (showCaptions && Boolean(caption)) ||
    (showMetrics && Boolean(metrics)) ||
    state === 'listening' ||
    state === 'transcribing' ||
    state === 'thinking' ||
    !connected

  const vizSize = cloneOpen ? 144 : activeSkin === 'star' ? 228 : activeSkin === 'orb' ? 220 : 232

  return (
    <>
      <input
        ref={audioInputRef}
        type="file"
        accept=".wav,.mp3,.m4a,.ogg,.flac,.webm,audio/*"
        style={{ display: 'none' }}
        onChange={(e) => {
          const picked = e.target.files?.[0]
          e.target.value = ''
          if (!picked) return
          setCloneFile(picked)
          setCloneFileName(picked.name)
          setCloneName((prev) => prev.trim() || suggestVoiceNameFromFilename(picked.name))
          setCloneNotice(null)
        }}
      />

      {!isElectron && (
        <div className="browser-toolbar">
          <button
            className="orb-btn primary"
            onClick={() => {
              revealOrb()
              clientRef.current?.sendControl({ type: 'wake' })
            }}
          >
            Wake Titli
          </button>
          <button
            className="orb-btn"
            onClick={() => {
              clientRef.current?.sendControl({ type: 'dismiss' })
              concealOrb()
            }}
          >
            Dismiss
          </button>
          <button className="orb-btn" onClick={() => openCloneCard()}>
            ✨ Clone Voice
          </button>
          <button
            className="orb-btn"
            onClick={() => {
              const order: VisualizerSkin[] = ['butterfly', 'star', 'orb']
              const next = order[(order.indexOf(activeSkin) + 1) % order.length]
              selectSkin(next)
            }}
          >
            Skin: {activeSkin}
          </button>
          <button className="orb-btn" onClick={cycleLanguage}>
            {displayLang.badge}
          </button>
          <button className="orb-btn" onClick={toggleAgent}>
            {formatAgentChip(activeAgent)}
          </button>
          <button className="orb-btn" onClick={() => setShowMetrics((m) => !m)}>
            Metrics
          </button>
        </div>
      )}

      <div className={`orb-stage ${visible ? 'visible' : 'hidden'}`}>
        <div
          className={`orb-hitbox ${cloneOpen ? 'compact' : ''} ${pttHeld ? 'ptt-active' : ''} ${isDragOver ? 'drag-over' : ''}`}
          onMouseEnter={() => setInteractive(true)}
          onMouseLeave={() => {
            if (!dragRef.current.active && !isDragOver && !cloneOpen) setInteractive(false)
          }}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onDragEnter={onFileDragEnter}
          onDragOver={onFileDragOver}
          onDragLeave={onFileDragLeave}
          onDrop={onFileDrop}
        >
          {activeSkin === 'star' ? (
            <SiriGeminiStar state={state} getSpectrum={getSpectrum} size={vizSize} />
          ) : activeSkin === 'orb' ? (
            <SiriGeminiOrb state={state} getSpectrum={getSpectrum} size={vizSize} />
          ) : (
            <SiriGeminiButterfly state={state} getSpectrum={getSpectrum} size={vizSize} />
          )}

          {isDragOver && (
            <div className="drop-ring-hint">Drop PDF/Image (Vision) or Audio (Clone)</div>
          )}

          {!cloneOpen && (
            <div className="orb-hover-controls">
              {mode === 'push_to_talk' ? (
                <button
                  className="orb-btn primary"
                  onMouseDown={() => {
                    setPttHeld(true)
                    clientRef.current?.sendControl({ type: 'ptt_start' })
                  }}
                  onMouseUp={() => {
                    setPttHeld(false)
                    clientRef.current?.sendControl({ type: 'ptt_end' })
                  }}
                >
                  {pttHeld ? 'Release to Send' : 'Hold to Talk'}
                </button>
              ) : state === 'speaking' || state === 'thinking' || state === 'tool_running' ? (
                <button
                  className="orb-btn"
                  onClick={() => clientRef.current?.sendControl({ type: 'cancel' })}
                >
                  Interrupt
                </button>
              ) : (
                <button
                  className="orb-btn"
                  title="Clone a voice with Sarvam AI (12s mic or audio file)"
                  onClick={() => openCloneCard()}
                >
                  ✨ Clone
                </button>
              )}
              <button
                className="orb-btn danger"
                onClick={() => {
                  clientRef.current?.sendControl({ type: 'dismiss' })
                  concealOrb()
                }}
              >
                Hide
              </button>
            </div>
          )}
        </div>

        {showPill && (
          <div
            className={`hud-pill ${isDragOver ? 'drag-over' : ''} ${cloneOpen ? 'clone-mode' : ''}`}
            onMouseEnter={() => setInteractive(true)}
            onMouseLeave={() => {
              if (!isDragOver && !cloneOpen) setInteractive(false)
            }}
            onDragEnter={onFileDragEnter}
            onDragOver={onFileDragOver}
            onDragLeave={onFileDragLeave}
            onDrop={onFileDrop}
          >
            {cloneOpen ? (
              <div className="clone-card">
                <div className="clone-card-header">
                  <span className="clone-title">✨ Titli · Clone Voice</span>
                  <button
                    type="button"
                    className="setup-dismiss"
                    aria-label="Close voice clone card"
                    onClick={closeCloneCard}
                  >
                    ×
                  </button>
                </div>

                <div className="clone-row">
                  <input
                    ref={cloneNameInputRef}
                    type="text"
                    className="clone-input"
                    placeholder="Voice name (e.g. Meera)"
                    maxLength={40}
                    value={cloneName}
                    onChange={(e) => setCloneName(e.target.value)}
                    disabled={cloneSubmitting}
                  />
                  <select
                    className="clone-select"
                    value={cloneLang}
                    onChange={(e) => setCloneLang(e.target.value)}
                    disabled={cloneSubmitting}
                    aria-label="Voice clone language"
                  >
                    {CLONE_LANGUAGE_OPTIONS.map((code) => (
                      <option key={code} value={code}>
                        {formatLanguageBadge(code).badge}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="clone-row">
                  <button
                    type="button"
                    className={`orb-btn clone-btn-grow ${cloneRecording ? 'recording' : 'primary'}`}
                    onClick={() => void handleToggleCloneRecord()}
                    disabled={cloneSubmitting}
                  >
                    {cloneRecording
                      ? `⏹ Stop (${cloneElapsed.toFixed(1)}s / ${CLONE_RECORD_DURATION_S}s)`
                      : `🎙 Record ${CLONE_RECORD_DURATION_S}s`}
                  </button>
                  <button
                    type="button"
                    className="orb-btn"
                    onClick={() => void handlePickCloneAudio()}
                    disabled={cloneRecording || cloneSubmitting}
                  >
                    Upload Audio
                  </button>
                </div>

                {cloneRecording ? (
                  <div className="clone-rec-status">
                    <div className="clone-progress-track">
                      <div
                        className="clone-progress-fill"
                        style={{
                          width: `${Math.min(100, (cloneElapsed / CLONE_RECORD_DURATION_S) * 100)}%`,
                        }}
                      />
                    </div>
                    <span className="hud-mic-meter" title="Live recording level">
                      <span
                        className="hud-mic-fill"
                        style={{ width: `${Math.round(Math.min(1, cloneRms) * 100)}%` }}
                      />
                    </span>
                  </div>
                ) : cloneFile ? (
                  <div className="clone-file-chip">
                    <span className="clone-file-name">
                      🎵 {cloneFileName} ({Math.max(1, Math.round(cloneFile.size / 1024))} KB)
                    </span>
                    <button
                      type="button"
                      className="setup-dismiss"
                      aria-label="Clear selected audio"
                      onClick={() => {
                        setCloneFile(null)
                        setCloneFileName('')
                      }}
                    >
                      ×
                    </button>
                  </div>
                ) : (
                  <div className="clone-hint">
                    Speak 10–15s clearly on mic, upload, or drop WAV/MP3 here
                  </div>
                )}

                {cloneNotice && <div className="clone-notice">{cloneNotice}</div>}

                <div className="clone-footer">
                  <label className="clone-greet-toggle">
                    <input
                      type="checkbox"
                      checked={cloneSpeakGreeting}
                      onChange={(e) => setCloneSpeakGreeting(e.target.checked)}
                      disabled={cloneSubmitting}
                    />
                    <span>Greet aloud</span>
                  </label>
                  <div className="clone-actions">
                    <button
                      type="button"
                      className="orb-btn"
                      onClick={closeCloneCard}
                      disabled={cloneSubmitting}
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      className="orb-btn primary"
                      onClick={() => void handleCloneSubmit()}
                      disabled={cloneRecording || cloneSubmitting || !cloneFile || !cloneName.trim()}
                    >
                      {cloneSubmitting ? 'Cloning…' : 'Clone & Activate'}
                    </button>
                  </div>
                </div>
              </div>
            ) : approval ? (
              <div className="approval-card">
                <div className="hud-header">
                  <div className="hud-status">
                    <span className="hud-dot approval_needed" />
                    Titli Permission Request
                  </div>
                  <span className="hud-lang-badge">{displayLang.badge}</span>
                </div>
                <div className="approval-desc">{approval.description}</div>
                {approval.command && <div className="approval-cmd">{approval.command}</div>}
                <div className="approval-actions">
                  {approval.choices.map((choice) => {
                    const cls =
                      choice === 'once'
                        ? 'orb-btn primary'
                        : choice === 'deny'
                          ? 'orb-btn danger'
                          : 'orb-btn'
                    const label =
                      choice === 'once'
                        ? 'Once'
                        : choice === 'session'
                          ? 'Session'
                          : choice === 'always'
                            ? 'Always'
                            : choice === 'deny'
                              ? 'Deny'
                              : choice
                    return (
                      <button
                        key={choice}
                        type="button"
                        className={cls}
                        onClick={() => handleApproval(choice)}
                      >
                        {label}
                      </button>
                    )
                  })}
                </div>
              </div>
            ) : (
              <>
                <div className="hud-brand-row">
                  <span
                    className="hud-brand-badge"
                    title="Titli (तितली) — Powered by Sarvam AI"
                  >
                    तितली Titli
                    {isClonedVoiceActive && <span className="hud-clone-star"> ✨</span>}
                  </span>
                  <div className="hud-badges">
                    <button
                      type="button"
                      className={`hud-lang-badge ${isAutoDetected ? 'detected' : ''}`}
                      onClick={cycleLanguage}
                      title={
                        isAutoDetected
                          ? `Detected by Saaras: ${displayLang.englishName} (click to cycle)`
                          : `Active language: ${displayLang.englishName} (click to cycle)`
                      }
                    >
                      {displayLang.badge}
                    </button>
                    <button
                      type="button"
                      className="hud-agent-chip"
                      onClick={toggleAgent}
                      title="Switch agent engine (Sarvam 105B Direct / Hermes OS Agent)"
                    >
                      {formatAgentChip(activeAgent)}
                    </button>
                  </div>
                </div>

                <div className="hud-status-row">
                  <div className="hud-status">
                    <span className={`hud-dot ${docParsingName ? 'tool_running' : state}`} />
                    <span className="hud-status-text">
                      {!connected
                        ? 'Connecting to Titli Hub…'
                        : isDragOver
                          ? 'Drop PDF/Image or Audio'
                          : docParsingName
                            ? 'Sarvam Vision…'
                            : errorMsg
                              ? 'Notice'
                              : toolLabel || STATE_LABELS[state]}
                    </span>
                    {connected && !docParsingName && state === 'listening' && (
                      <span className="hud-mic-meter" title="Live microphone level">
                        <span
                          className="hud-mic-fill"
                          style={{ width: `${Math.round(Math.min(1, micMeter) * 100)}%` }}
                        />
                      </span>
                    )}
                  </div>
                </div>

                {handsfreeClone?.active && (
                  <div className="hf-clone-banner">
                    <div className="hf-clone-row">
                      <span className="hf-clone-label">
                        {handsfreeClone.processing
                          ? `Cloning "${handsfreeClone.name}" with Sarvam AI…`
                          : `Speak naturally (${handsfreeClone.remaining.toFixed(1)}s left)`}
                      </span>
                      {!handsfreeClone.processing && (
                        <button
                          type="button"
                          className="setup-dismiss"
                          title="Cancel voice cloning"
                          onClick={() => {
                            setHandsfreeClone(null)
                            clientRef.current?.sendControl({ type: 'cancel' })
                          }}
                        >
                          ×
                        </button>
                      )}
                    </div>
                    <div className="clone-rec-status">
                      <div className="clone-progress-track">
                        <div
                          className="clone-progress-fill"
                          style={{
                            width: `${Math.min(
                              100,
                              (handsfreeClone.elapsed / Math.max(0.1, handsfreeClone.duration)) * 100,
                            )}%`,
                          }}
                        />
                      </div>
                      {!handsfreeClone.processing && (
                        <span className="hud-mic-meter" title="Live recording level">
                          <span
                            className="hud-mic-fill"
                            style={{ width: `${Math.round(Math.min(1, handsfreeClone.rms) * 100)}%` }}
                          />
                        </span>
                      )}
                    </div>
                  </div>
                )}

                {errorMsg ? (
                  <div className="hud-caption">{errorMsg}</div>
                ) : (
                  showCaptions && caption && <div className="hud-caption">{caption}</div>
                )}

                {showMetrics && metrics && (
                  <div className="hud-metrics">
                    STT {metrics.stt_ms}ms · LLM {metrics.llm_ttft_ms}ms · TTS {metrics.tts_ttfa_ms}ms ·
                    TTFA {metrics.total_ttfa_ms}ms
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {showSetupBanner && (
          <div
            className="hud-setup-banner"
            onMouseEnter={() => setInteractive(true)}
            onMouseLeave={() => setInteractive(false)}
          >
            <span className="setup-dot" />
            <span>Add SARVAM_API_KEY in .env to enable live voice</span>
            <button
              type="button"
              className="setup-dismiss"
              aria-label="Dismiss setup hint"
              onClick={() => setSetupBannerDismissed(true)}
            >
              ×
            </button>
          </div>
        )}
      </div>
    </>
  )
}
