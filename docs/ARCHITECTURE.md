# Hermes Sarvam Voice — Technical Architecture Specification

*Zero-GPU Pan-Indian Full-Duplex Voice OS Agent built on Sarvam AI + Electron 35 WebGL2 + Hermes Agent*

---

## 1. Design Goals & Engineering Invariants

1. **Zero GPU / Zero PyTorch Runtime:** The entire voice stack (STT, TTS, LLM reasoning, multilingual intent classification, translation, and document OCR) runs over lightweight async HTTP/WebSocket APIs against **Sarvam AI**, eliminating CUDA/PyTorch/8 GB VRAM requirements and multi-conda environment juggling.
2. **Plug-and-Play Modularity:** Every subsystem (`tts`, `stt`, `wake`, `agent`) implements a strict Python ABC under `hermes_sarvam.interfaces.*` and is dynamically discovered by `ModuleRegistry` from `server/modules/<kind>/<engine>/module.py`. Voice profiles live declaratively in `voices/<id>/voice.yaml`.
3. **Automatic Pan-Indian Language Propagation:** Saaras v4 detects spoken Indian languages and code-mixed speech (`mode: "codemix"`, `language_code: "unknown"`). The detected BCP-47 tag flows automatically through the WebSocket session to the overlay badge, agent system context, and Bulbul v4 Flash speaker/language selector.
4. **Full-Duplex Real-Time Audio UX:** `16 kHz` mono int16 mic capture → server VAD / Barge-In → dual-stage Indic `ClauseChunker` → `24 kHz linear16` streaming PCM playback with worklet drain acknowledgement (`audio_playback_done`) to prevent self-echo loops.
5. **Loopback Security & Placeholder Hygiene:** Strict `127.0.0.1` binding, Bearer / `Sec-WebSocket-Protocol` authentication (`4401`), CSWSH `Origin` validation (`4403`), Electron `contextIsolation: true`, and zero secret leakage in logs, status endpoints, or committed files.

---

## 2. System Topology & Process Map

```mermaid
flowchart TD
    subgraph Client["Electron 35 + React 19 Overlay (Local Desktop)"]
        AudioIn["Mic Array -> 16 kHz Box-Filter AudioWorklet (80 ms / 2560 B)"]
        AudioOut["24 kHz PCM Player AudioWorklet + 60 fps FFT AnalyserNode"]
        Skin["Swappable WebGL2 Visualizer (Butterfly / Star / Orb)"]
        HudUI["HUD Pill (Detected Language Badge, Captions, Drop Zone, Approvals)"]
    end

    subgraph Hub["Voice Hub (FastAPI + Uvicorn, 127.0.0.1:8085, Python 3.11+)"]
        App["hermes_sarvam.app + Config + ModuleRegistry"]
        WS["WS /ws/voice (VoiceSessionOrchestrator)"]
        OpenAI["REST OpenAI Surface (/v1/audio/*, /v1/voices, /v1/engines, /v1/languages)"]
        SarvamAPI["REST Sarvam Surface (/v1/sarvam/status, /translate, /doc-parse)"]
        Pipeline["UtteranceVAD + BargeInDetector + SarvamPrismIntentGate + ClauseChunker"]
    end

    subgraph Cloud["Sarvam AI APIs (https://api.sarvam.ai | wss://api.sarvam.ai)"]
        Saaras["Saaras v4 STT (/speech-to-text & /speech-to-text/ws)"]
        Bulbul["Bulbul v4 Flash / v3 TTS (/text-to-speech/ws, /stream, REST)"]
        Chat["Sarvam 105B (/v2/chat/completions)"]
        Prism["Sarvam Prism (/v2/chat/completions)"]
        Translate["Mayura / Sarvam Translate (/translate)"]
        Vision["Sarvam Vision (/doc-ai/v1/job/parse)"]
    end

    subgraph Hermes["Optional Hermes Agent (:8642)"]
        HermesAPI["/v1/runs SSE + /stop + /approval"]
        HermesPlugin["hermes_sarvam_voice stdlib TTSProvider"]
    end

    AudioIn -->|"binary PCM"| WS
    WS --> Pipeline
    Pipeline --> Saaras
    Pipeline --> Prism
    WS --> Chat
    WS -.-> HermesAPI
    Chat --> Translate
    Chat --> Vision
    Pipeline --> Bulbul
    Bulbul -->|"24 kHz s16le"| WS --> AudioOut --> Skin
    WS --> HudUI
    HudUI -->|"file drop"| SarvamAPI --> Vision
    SarvamAPI --> Translate
    HermesPlugin -.->|"POST /v1/audio/speech"| OpenAI
```

### Runtime Matrix

| Component | Runtime | Bind / Port | Auth Mechanism |
| :--- | :--- | :--- | :--- |
| **Hermes Sarvam Voice Hub** | Python `3.11+` (single venv, zero PyTorch) | `127.0.0.1:8085` | HTTP `Authorization: Bearer` / WS `Sec-WebSocket-Protocol` (`VOICE_HUB_API_KEY`) |
| **Desktop Overlay** | Electron `35` + React `19` + Vite | Local IPC + WS client | Reads `VOICE_HUB_API_KEY` from process env or `../.env` |
| **Sarvam AI Cloud** | Managed HTTPS / WSS APIs | `api.sarvam.ai` | `api-subscription-key: <SARVAM_API_KEY>` (and Bearer on `/v2/chat/completions`) |
| **Hermes Agent** *(optional)* | Local `hermes gateway run` | `127.0.0.1:8642` | `Authorization: Bearer <HERMES_API_KEY>` |

---

## 3. Plug-and-Play Module Contracts

### 3.1 Dynamic Module Discovery (`server/hermes_sarvam/registry.py`)
- Scans `server/modules/<kind>/<engine_name>/module.py` for `kind in {"tts", "stt", "wake", "agent"}` (plus optional extra directories).
- Each module exposes `create_module()` (or a single concrete subclass of the matching ABC).
- Scans `voices/<voice_id>/voice.yaml` into `VoiceProfile` instances (skipping entries with `enabled: false`).
- Supports live hot-switching via `POST /v1/engines/select`, `POST /v1/voices/select`, `POST /v1/voices/reload`, and WS `set_voice` / `set_agent` / `reload_voices`.

### 3.2 Python Interface Contracts (`server/hermes_sarvam/interfaces/`)

| Interface | Module | Required Surface | Invariants |
| :--- | :--- | :--- | :--- |
| **`TTSModule`** | `interfaces/tts.py` | `name`, `sample_rate=24000`, `channels=1`, `sample_width=2`, `async load(config, voices)`, `async unload()`, `async reload_voices(voices)`, `is_ready()`, `list_voices()`, `async stream_pcm(text, voice, *, speed=None, cancel=None, language_code=None, style=None, **extra) -> AsyncIterator[bytes]`, `async synthesize_pcm(...)` | Yields even-byte `24 kHz` mono signed 16-bit LE PCM (`4096 B` frames). Checks `cancel: asyncio.Event` promptly for sub-100 ms barge-in abort. |
| **`STTModule`** | `interfaces/stt.py` | `name`, `async load(config)`, `async unload()`, `is_ready()`, `async transcribe_pcm(pcm_int16, sample_rate=16000, *, language=None, prompt=None) -> TranscriptionResult` | Returns `TranscriptionResult(text, language, duration_s, latency_ms, provider, mode)`. `language=None` or `"unknown"` enables 22-language auto-detection. |
| **`WakeWordModule`** | `interfaces/wake.py` | `name`, `sample_rate=16000`, `frame_samples=1280`, `async load(config)`, `process_pcm(pcm_int16) -> WakeDetection \| None`, `reset()` | Lightweight CPU-only processing during `sleeping`; default `none` module allows zero-model boot anywhere. |
| **`AgentBackend`** | `interfaces/agent.py` | `name`, `async load(config)`, `async unload()`, `is_ready()`, `async stream_turn(user_text, *, session_id=None, system_prefix="", language_code=None) -> AsyncIterator[AgentEvent]`, `async stop_run(run_id) -> bool`, `async respond_approval(run_id, choice, *, approval_id=None, execution_generation=None) -> bool` | Normalizes streaming output into `AgentEventType` (`RUN_STARTED`, `TEXT_DELTA`, `TOOL_STARTED`, `TOOL_COMPLETED`, `APPROVAL_REQUEST`, `APPROVAL_SETTLED`, `RUN_COMPLETED`, `ERROR`). |

### 3.3 Declarative Voice Profile Schema (`voices/<id>/voice.yaml`)

```yaml
id: sarvam_hinglish_default
display_name: "Sarvam Pan-India (Hinglish & 11 Languages)"
engine: sarvam_bulbul
language: hi-IN                  # Default BCP-47 fallback when STT returns unknown
description: "Adaptive Pan-Indian code-mixed voice auto-routing across all 11 Bulbul languages"
speed: 1.0

# Engine-specific parameters (stored in VoiceProfile.params)
model: "bulbul:v4-flash"         # bulbul:v4-flash | bulbul:v3
speaker: "shubh_enhi_ads"        # Compatible default speaker for model
default_language: "hi-IN"
pace: 1.0
loudness: 1.0
temperature: 0.6

speakers_by_language:            # Dynamic per-language model & speaker persona routing
  hi-IN: { model: "bulbul:v4-flash", speaker: "shubh_enhi_ads" }
  en-IN: { model: "bulbul:v4-flash", speaker: "simran_en_customer" }
  ta-IN: { model: "bulbul:v3", speaker: "kavya" }
  bn-IN: { model: "bulbul:v3", speaker: "rohan" }
  mr-IN: { model: "bulbul:v3", speaker: "aditya" }
  te-IN: { model: "bulbul:v3", speaker: "priya" }

styles:                          # Expressive tone overrides triggered by [style] tags
  warm: { pace: 0.96, loudness: 1.02, temperature: 0.65 }
  casual: { pace: 1.02, loudness: 1.0, temperature: 0.65 }
  playful: { pace: 1.06, loudness: 1.05, temperature: 0.78 }
  thoughtful: { pace: 0.92, loudness: 0.98, temperature: 0.45 }
  formal: { pace: 0.95, loudness: 1.0, temperature: 0.35 }
```

### 3.4 Visualizer Skin Contract (`overlay/src/visualizers/types.ts`)
All skins (`SiriGeminiButterfly`, `SiriGeminiStar`, `SiriGeminiOrb`) implement:
- `state: OrbState` (`sleeping | listening | transcribing | thinking | tool_running | approval_needed | speaking`)
- `getSpectrum: () => AudioSpectrum` (`bass`, `mid`, `treble`, `level` in `0..1`, polled inside `requestAnimationFrame` with zero React re-renders per frame)
- GLSL ES 3.00 compliance: never use descending `smoothstep(hi, lo, x)`; always write `1.0 - smoothstep(lo, hi, x)`.

---

## 4. Sarvam AI Wire Protocols (All 6 Products)

Every Sarvam module validates `SARVAM_API_KEY` before issuing network traffic. Empty keys or placeholder values (`your_*`, `*_here`) immediately raise a clear, actionable setup error without leaking credentials.

### 4.1 Saaras v4 — Speech-to-Text (`server/modules/stt/sarvam_saaras/module.py`)
- **Primary REST Endpoint:** `POST https://api.sarvam.ai/speech-to-text`
  - **Header:** `api-subscription-key: <SARVAM_API_KEY>`
  - **Multipart Body:**
    - `file`: in-memory 16 kHz mono 16-bit WAV encoded via stdlib `wave` (`audio.wav`, `audio/wav`)
    - `model`: `"saaras:v4"`
    - `language_code`: `"unknown"` (auto-detect across 22 Indian languages) or explicit BCP-47 override (e.g., `"hi-IN"`, `"ta-IN"`)
    - `mode`: `"codemix"` (configurable: `transcribe | translate | verbatim | translit | codemix`)
  - **Response Mapping:** Extracts `transcript` and `language_code` into `TranscriptionResult(text, language, duration_s, latency_ms, provider="sarvam_saaras", mode=mode)`.
- **Optional Streaming WS Endpoint:** `wss://api.sarvam.ai/speech-to-text/ws?model=saaras:v4&language-code=<lang>&mode=<mode>` for real-time partial transcription when `use_websocket: true`.

### 4.2 Bulbul v4 Flash / v3 — Streaming Text-to-Speech (`server/modules/tts/sarvam_bulbul/module.py`)
- **Primary WebSocket Streaming:**
  - **URL:** `wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v4-flash&send_completion_event=true`
  - **Header:** `Api-Subscription-Key: <SARVAM_API_KEY>`
  - **Wire Sequence:**
    1. Send config frame:
       ```json
       {
         "type": "config",
         "data": {
           "language_code": "hi-IN",
           "speaker": "shubh_enhi_ads",
           "output_audio_codec": "linear16",
           "speech_sample_rate": "24000",
           "pace": 1.0,
           "loudness": 1.0,
           "temperature": 0.6,
           "min_buffer_size": 50
         }
       }
       ```
    2. Send text frame: `{"type": "text", "data": {"text": "<clause>"}}`
    3. Send flush frame: `{"type": "flush"}`
    4. Receive frames:
       - `type == "audio"` → `base64.b64decode(data["audio"])` buffered and sliced into aligned **4,096-byte** (`2,048` samples, `~85.3 ms`) `24 kHz s16le` chunks.
       - `type == "event"` with `event_type == "final"` → terminate stream cleanly.
       - `cancel.is_set()` → abort receive loop and close WS immediately for barge-in.
- **Automatic Fallbacks:**
  1. **HTTP Streaming Fallback:** `POST https://api.sarvam.ai/text-to-speech/stream` with `output_audio_codec="linear16"`, `speech_sample_rate=24000`.
  2. **REST WAV Fallback:** `POST https://api.sarvam.ai/text-to-speech` returning base64 WAV decoded to raw `24 kHz` s16le PCM via stdlib `wave`.
- **Dynamic `(language_code, style)` Persona Routing:** Resolves speaker from `voice.params["speakers_by_language"]`, applies optional `voice.params["styles"][style]` prosody parameters, and enforces model/speaker compatibility between `bulbul:v4-flash` and `bulbul:v3`.

### 4.3 Sarvam 105B — Reasoning & Tool-Calling Agent (`server/modules/agent/sarvam_chat/module.py`)
- **Endpoint:** `POST https://api.sarvam.ai/v2/chat/completions`
- **Headers:** `api-subscription-key: <SARVAM_API_KEY>` and `Authorization: Bearer <SARVAM_API_KEY>`
- **Model:** `"sarvam-105b"` (or `"sarvam-105b-conversations"`), `stream: true` SSE.
- **Session Memory & Cancellation:** Keeps bounded per-`session_id` conversation history and tracks active `run_id` cancellation events for `stop_run(run_id)`.
- **Built-in Multi-Round Tool Loop (max 3 rounds):**
  - `translate_indian_text(text, target_language_code, source_language_code="auto", mode="modern-colloquial")` → Mayura / Sarvam Translate.
  - `parse_indian_document(file_path, language="en-IN", output_format="md")` → Sarvam Vision (with safe local file path validation).
  - `get_supported_languages()` → returns the 11 TTS / 22 STT language catalog.

### 4.4 Sarvam Prism — Multilingual Semantic Intent Gate (`server/hermes_sarvam/vad.py`)
- **Endpoint:** `POST https://api.sarvam.ai/v2/chat/completions` with `model: "sarvam-prism"`.
- **Role:** Invoked only when fast local regex matching (`matches_command_phrase`) does not immediately decide an approval (`approve` / `deny`) or dismissal (`dismiss`) utterance across Indian languages, Hinglish, Tanglish, or English.
- **Offline / Placeholder Resilience:** `SarvamPrismIntentGate.classify(transcript, pending_approval=...)` returns `"dismiss" | "approve" | "deny" | "none"` and degrades cleanly to `"none"` when offline or when `SARVAM_API_KEY` is still a placeholder.

### 4.5 Mayura / Sarvam Translate (`server/hermes_sarvam/routes_sarvam.py` & `sarvam_chat`)
- **Endpoint:** `POST https://api.sarvam.ai/translate`
- **Headers:** `api-subscription-key: <SARVAM_API_KEY>`
- **Payload:** `{ input, source_language_code, target_language_code, mode, model }` (`mayura:v1` / `sarvam-translate:v1`, default `mode: "modern-colloquial"`).
- Exposed locally at `POST /v1/sarvam/translate`.

### 4.6 Sarvam Vision — Document Intelligence (`server/hermes_sarvam/routes_sarvam.py` & `sarvam_chat`)
- **Job Lifecycle:**
  1. `POST https://api.sarvam.ai/doc-ai/v1/job/parse` (multipart upload of PDF/PNG/JPG + `language` + `output_format`) → returns `job_id`.
  2. Poll `GET https://api.sarvam.ai/doc-ai/v1/job/{job_id}/status` until terminal state (`completed` / `failed`).
  3. Fetch `GET https://api.sarvam.ai/doc-ai/v1/job/{job_id}/results` to obtain extracted Markdown/text.
- Exposed locally at `POST /v1/sarvam/doc-parse` (for Electron drag-and-drop and `demo_cli.py`) and via the WS `doc_parse` action.

---

## 5. Real-Time Audio, VAD, Chunker & Language Flow

### 5.1 Dual-Stage Indic `ClauseChunker` (`server/hermes_sarvam/chunker.py`)
- Incrementally strips streaming `<think>...</think>` reasoning blocks (even when tags split across SSE deltas), fenced code blocks, and markdown formatting.
- Splits on **Indic danda (`।`)** as well as `. ! ?` and opening clause breaks (`, ; : —`) so Bulbul begins streaming the first audio frame as early as possible (minimal TTFA) while keeping subsequent sentences prosodically natural.

### 5.2 VAD, Barge-In & Anti-Echo Drain (`server/hermes_sarvam/vad.py` & `routes_ws.py`)
- **`UtteranceVAD`:** Pre-roll ring buffer, RMS energy speech gating, minimum speech duration filter (discards transient clicks/pops), trailing silence end-of-utterance detection, and max utterance cap.
- **`BargeInDetector`:** Active during `speaking` after a short grace window with an elevated RMS threshold and sustained frame count. On trigger: sends `audio_clear`, sets TTS `cancel` event, calls `agent.stop_run(run_id)`, seeds the triggering audio into `UtteranceVAD`, and transitions to `listening`.
- **Anti-Echo Drain Ack:** On `audio_end`, the Electron `pcm-player-worklet` drains its ring buffer and sends `{ "type": "audio_playback_done", "turn_id": "..." }`. The server holds `speaking` until drain ack (or bounded timeout) so TTS output does not re-trigger `UtteranceVAD`.

---

## 6. Voice Hub HTTP & WebSocket API Reference

### 6.1 HTTP REST Surface (`http://127.0.0.1:8085`)
All routes except `GET /health` and `OPTIONS` enforce `Authorization: Bearer <VOICE_HUB_API_KEY>` when `VOICE_HUB_API_KEY` is configured.

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Server liveness, active voice/stt/wake/agent engines, `sarvam_configured` boolean |
| `POST /v1/audio/speech` | OpenAI-compatible TTS (`pcm`, `wav`, `mp3`, `opus`, `ogg`, `flac`, `aac`), optional `language_code`, `speed`, `style` |
| `POST /v1/audio/transcriptions` | OpenAI-compatible STT multipart upload (Saaras v4) |
| `GET /v1/voices` | List discovered voice profiles (`VoiceProfile.to_public_dict()`) |
| `POST /v1/voices/select` | Hot-switch active voice `{ "voice": "<id>" }` |
| `POST /v1/voices/reload` | Re-scan `voices/*/voice.yaml` from disk |
| `GET /v1/engines` | List registered engines & readiness across `tts`, `stt`, `wake`, `agent` |
| `POST /v1/engines/select` | Hot-switch active `{ "stt"?, "agent"?, "voice"?, "tts"? }` |
| `GET /v1/languages` | Full catalog of 11 Bulbul TTS + 22 Saaras STT Indian languages with native labels |
| `GET /v1/sarvam/status` | Redacted key status (`configured` vs `placeholder` vs `unset`) and Sarvam product readiness |
| `POST /v1/sarvam/translate` | Translate text via Mayura / Sarvam Translate |
| `POST /v1/sarvam/doc-parse` | Parse uploaded PDF/PNG/JPG via Sarvam Vision and return extracted Markdown/text |

### 6.2 Full-Duplex WebSocket Protocol (`ws://127.0.0.1:8085/ws/voice`)

```mermaid
stateDiagram-v2
    [*] --> listening : continuous (default) / push_to_talk
    [*] --> sleeping : wake_continuous
    sleeping --> listening : Wake word / Alt+Space / Tray click
    listening --> transcribing : UtteranceVAD silence / PTT release
    transcribing --> sleeping : Dismiss phrase (regex or Sarvam Prism)
    transcribing --> listening : Empty transcript
    transcribing --> thinking : Transcript + detected language_code
    thinking --> tool_running : tool.started (Translate / Vision / Hermes tool)
    tool_running --> thinking : tool.completed
    tool_running --> approval_needed : approval.request (hermes_runs)
    approval_needed --> thinking : Voice (regex / Sarvam Prism) or Approval pill click
    thinking --> speaking : First Bulbul 24 kHz PCM frame
    tool_running --> speaking : Interim spoken update
    speaking --> listening : audio_playback_done (or Barge-In -> audio_clear + stop_run)
    listening --> sleeping : Idle timeout / Dismiss / Esc
```

#### Binary Frames
- **Client → Server:** `16 kHz`, mono, signed 16-bit LE PCM (`2,560 B` / `80 ms`).
- **Server → Client:** `24 kHz`, mono, signed 16-bit LE PCM (`4,096 B` / `~85.3 ms`).

#### Client → Server JSON Messages
| `type` | Payload Fields | Action |
| :--- | :--- | :--- |
| `wake` / `dismiss` | — | Transition between `sleeping` and `listening` |
| `set_mode` | `mode` (`wake_continuous \| continuous \| push_to_talk`) | Update turn-taking mode |
| `ptt_start` / `ptt_end` | — | Push-to-Talk capture boundaries |
| `cancel` | — | Abort active TTS and agent run |
| `approval` | `choice` (`once\|session\|always\|deny`), `run_id?`, `approval_id?` | Resolve pending Hermes approval |
| `audio_playback_done` | `turn_id` | Release server from `speaking` after worklet drain |
| `set_language` | `language` (`unknown` or BCP-47 like `hi-IN`, `ta-IN`) | Override or reset auto-detected Indian language |
| `set_agent` | `agent` (`sarvam_chat \| hermes_runs`) | Hot-switch active agent backend for session |
| `set_voice` / `reload_voices` | `voice?` | Switch active Bulbul profile or reload YAML profiles |
| `new_session` | — | Reset conversation history with fresh session ID |
| `text_input` | `text`, `language_code?` | Bypass STT and run a text turn directly |
| `doc_parse` | `filename`, `content_base64`, `content_type?`, `language?`, `output_format?`, `explain?`, `prompt?` | Parse document with Sarvam Vision (`doc_parsed`) and optionally trigger spoken explanation |
| `client_info` | `mic_label` | Log selected client microphone |

#### Server → Client JSON Messages
`ready` (includes `sarvam_configured`, `hermes_configured`, `active_voice`, `active_agent`, `active_stt`, `active_language`, `detected_language`, `voices`, `agents`, `languages`), `state`, `wake_detected`, `dismissed`, `language_detected`, `transcript` (includes `language` & cumulative assistant text), `doc_parsed`, `approval_request`, `approval_resolved`, `audio_start`, `audio_end`, `audio_clear`, `metrics`, `voice_changed`, `voices_reloaded`, `language_changed`, `agent_changed`, `mode_changed`, `session_changed`, `error`.

---

## 7. Security & Placeholder-Key Hygiene

1. **Loopback Binding:** FastAPI binds exclusively to `127.0.0.1:8085`.
2. **Token Authentication (`VOICE_HUB_API_KEY`):**
   - HTTP uses constant-time `hmac.compare_digest` on `Authorization: Bearer <token>`.
   - WebSockets prefer `Sec-WebSocket-Protocol: hermes-voice-v1, hermes-token.<token>` (keeps tokens out of URL query logs), with `Authorization: Bearer` and `?token=` fallbacks; unauthorized clients receive close code **`4401`**.
   - `launch.ps1` auto-mints a 48-hex-character ephemeral token per launch when `VOICE_HUB_API_KEY` is unset or still a placeholder.
3. **Cross-Site WebSocket Hijacking (CSWSH) Guard:** `_ws_origin_allowed` rejects untrusted web origins with close code **`4403`**, permitting only native clients (no `Origin`), `app://`, `file://`, loopback origins, configured `cors_origins`, and `Origin: null` strictly when authenticated.
4. **Electron Isolation & Overlay Surface:** `380 × 480 px` frameless transparent window (`contextIsolation: true`, `nodeIntegration: false`, typed preload bridge), media permission scoped exclusively to `permission === 'media'`, `will-navigate` blocked on file drop, and built-in document picker (`orb:pick-document`, 25 MB cap) alongside HUD drag-and-drop.
5. **Secret & Placeholder Discipline:**
   - Committed templates (`.env.example`, `config.yaml`, `hermes_config.sarvam.example.yaml`, docs, scripts) use explicit placeholders only: `your_sarvam_api_key_here`, `your_hermes_api_key_here`, `your_voice_hub_api_key_here`.
   - Runtime status endpoints (`/v1/sarvam/status`, WS `ready`), launchers (`launch.ps1`), and preflight tools (`scripts/verify_sarvam_setup.py`) strictly report boolean/enum configuration status and **never** echo secret material.
