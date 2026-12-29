# Titli (तितली) — Technical Architecture Specification

*Zero-GPU Pan-Indian Full-Duplex Voice OS Agent built on all 7 Sarvam AI Products + Electron 35 WebGL2 + Hermes Agent*
*Repository: `https://github.com/GayenManish07/Titli.git`*

---

## 1. Design Goals & Engineering Invariants

1. **Zero GPU / Zero PyTorch Runtime:** The entire voice stack (STT, TTS, Instant Voice Cloning, LLM reasoning, System One multilingual intent decisions, translation, and document OCR) runs over lightweight async HTTP/WebSocket APIs against **Sarvam AI**, eliminating CUDA/PyTorch/VRAM requirements and multi-conda environment juggling.
2. **Plug-and-Play Modularity:** Every subsystem (`tts`, `stt`, `wake`, `agent`) implements a strict Python ABC under `hermes_sarvam.interfaces.*` and is dynamically discovered by `ModuleRegistry` from `server/modules/<kind>/<engine>/module.py`. Voice profiles live declaratively in `voices/<id>/voice.yaml`, and `ModuleRegistry.resolve_tts()` hot-switches transparently between `sarvam_bulbul` and `sarvam_clone` with zero server restart.
3. **Automatic Pan-Indian Language Propagation:** Saaras v4 detects spoken Indian languages and code-mixed speech (`mode: "codemix"`, `language_code: "unknown"`). The detected BCP-47 tag flows automatically through the WebSocket session to Titli's HUD badge, agent system context, and Bulbul v4 Flash / Sarvam Instant Voice Cloning synthesizer.
4. **Full-Duplex Real-Time Audio UX:** `16 kHz` mono int16 mic capture → server VAD / Barge-In → dual-stage Indic `ClauseChunker` → `24 kHz linear16` streaming PCM playback with worklet drain acknowledgement (`audio_playback_done`) to prevent self-echo loops.
5. **Loopback Security & Placeholder Hygiene:** Strict `127.0.0.1` binding, Bearer / `Sec-WebSocket-Protocol` authentication (`4401`), CSWSH `Origin` validation (`4403`), Electron `contextIsolation: true`, gitignored `.env` and `voices/clone_*/`, and zero secret leakage in logs, status endpoints, or committed files.

---

## 2. System Topology & Process Map

```mermaid
flowchart TD
    subgraph Client["Titli Electron 35 + React 19 Overlay (380x480 Local Desktop)"]
        AudioIn["Mic Array -> 16 kHz AudioWorklet (80 ms / 2560 B) + 12s Clone Recorder"]
        AudioOut["24 kHz PCM Player AudioWorklet + 60 fps FFT AnalyserNode"]
        Skin["Swappable WebGL2 Visualizer (Butterfly / Star / Orb)"]
        HudUI["HUD Pill (Language Badge, Captions, Smart Drop, Clone Card, Approvals)"]
    end

    subgraph Hub["Titli Voice Hub (FastAPI + Uvicorn, 127.0.0.1:8085, Python 3.11+)"]
        App["hermes_sarvam.app + Config + ModuleRegistry"]
        WS["WS /ws/voice (VoiceSessionOrchestrator)"]
        OpenAI["REST OpenAI Surface (/v1/audio/*, /v1/voices, /v1/engines, /v1/languages)"]
        SarvamAPI["REST Sarvam Surface (/v1/sarvam/status, /translate, /doc-parse, /voices/*)"]
        Pipeline["UtteranceVAD + BargeInDetector + SarvamPrismIntentGate + ClauseChunker"]
    end

    subgraph Cloud["Sarvam AI Cloud — All 7 Products (api.sarvam.ai)"]
        Saaras["1. Saaras v4 STT (/speech-to-text & /speech-to-text/ws)"]
        Bulbul["2. Bulbul v4 Flash / v3 TTS (/text-to-speech/ws, /stream, REST)"]
        Clone["3. Instant Voice Cloning (/voices/*, /voices/clone/ws, /stream, REST)"]
        Chat["4. Sarvam 105B Conversations (/v2/chat/completions)"]
        Prism["5. Sarvam Prism (/v2/systemone Zero-Token Decisions)"]
        Vision["6. Sarvam Vision (/doc-ai/v1/job/parse)"]
        Translate["7. Mayura / Sarvam Translate (/translate)"]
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
    Pipeline --> Clone
    Bulbul -->|"24 kHz s16le"| WS --> AudioOut --> Skin
    Clone -->|"24 kHz s16le"| WS
    WS --> HudUI
    HudUI -->|"PDF/image drop"| SarvamAPI --> Vision
    HudUI -->|"12s mic / audio drop"| SarvamAPI --> Clone
    SarvamAPI --> Translate
    HermesPlugin -.->|"POST /v1/audio/speech"| OpenAI
```

### Runtime Matrix

| Component | Runtime | Bind / Port | Auth Mechanism |
| :--- | :--- | :--- | :--- |
| **Titli Voice Hub** | Python `3.11+` (single venv, zero PyTorch) | `127.0.0.1:8085` | HTTP `Authorization: Bearer` / WS `Sec-WebSocket-Protocol` (`VOICE_HUB_API_KEY`) |
| **Titli Desktop Overlay** | Electron `35` + React `19` + Vite | Local IPC + WS client | Reads `VOICE_HUB_API_KEY` from process env or `../.env` |
| **Sarvam AI Cloud** | Managed HTTPS / WSS APIs | `api.sarvam.ai` | `api-subscription-key: <SARVAM_API_KEY>` (WS: `Api-Subscription-Key`; `/v2/*` also accepts Bearer) |
| **Hermes Agent** *(optional)* | Local `hermes gateway run` | `127.0.0.1:8642` | `Authorization: Bearer <HERMES_API_KEY>` |

---

## 3. Plug-and-Play Module Contracts

### 3.1 Dynamic Module Discovery (`server/hermes_sarvam/registry.py`)
- Scans `server/modules/<kind>/<engine_name>/module.py` for `kind in {"tts", "stt", "wake", "agent"}` (plus optional `HERMES_SARVAM_MODULES_DIR`).
- Built-in discovered engines:
  - **TTS:** `sarvam_bulbul` (active default), `sarvam_clone` (Instant Voice Cloning — loaded on demand / seamlessly resolved whenever a selected `VoiceProfile` declares `engine: sarvam_clone`).
  - **STT:** `sarvam_saaras`.
  - **Agent:** `sarvam_chat` (default), `hermes_runs`.
  - **Wake:** `none` (default zero-setup), `openwakeword` (optional CPU TFLite).
- Scans `voices/<voice_id>/voice.yaml` into `VoiceProfile` instances (skipping `enabled: false` templates like `titli_clone_template`).
- Supports live hot-switching via `POST /v1/engines/select`, `POST /v1/voices/select`, `POST /v1/voices/reload`, and WS `set_voice` / `set_agent` / `reload_voices`.

### 3.2 Python Interface Contracts (`server/hermes_sarvam/interfaces/`)

| Interface | Module | Required Surface | Invariants |
| :--- | :--- | :--- | :--- |
| **`TTSModule`** | `interfaces/tts.py` | `name`, `sample_rate=24000`, `channels=1`, `sample_width=2`, `async load(config, voices)`, `async unload()`, `async reload_voices(voices)`, `is_ready()`, `list_voices()`, `async stream_pcm(text, voice, *, speed=None, cancel=None, language_code=None, style=None, **extra) -> AsyncIterator[bytes]`, `async synthesize_pcm(...)` | Yields even-byte `24 kHz` mono signed 16-bit LE PCM (`4096 B` frames). Checks `cancel: asyncio.Event` promptly for sub-100 ms barge-in abort. |
| **`STTModule`** | `interfaces/stt.py` | `name`, `async load(config)`, `async unload()`, `is_ready()`, `async transcribe_pcm(pcm_int16, sample_rate=16000, *, language=None, prompt=None) -> TranscriptionResult` | Returns `TranscriptionResult(text, language, duration_s, latency_ms, provider, mode)`. `language=None` or `"unknown"` enables 22-language + `en-IN` auto-detection. |
| **`WakeWordModule`** | `interfaces/wake.py` | `name`, `sample_rate=16000`, `frame_samples=1280`, `async load(config)`, `process_pcm(pcm_int16) -> WakeDetection \| None`, `reset()` | Lightweight CPU-only processing during `sleeping`; default `none` module allows zero-model boot anywhere. |
| **`AgentBackend`** | `interfaces/agent.py` | `name`, `async load(config)`, `async unload()`, `is_ready()`, `async stream_turn(user_text, *, session_id=None, system_prefix="", language_code=None) -> AsyncIterator[AgentEvent]`, `async stop_run(run_id) -> bool`, `async respond_approval(run_id, choice, *, approval_id=None, execution_generation=None) -> bool` | Normalizes streaming output into `AgentEventType` (`RUN_STARTED`, `TEXT_DELTA`, `TOOL_STARTED`, `TOOL_COMPLETED`, `APPROVAL_REQUEST`, `APPROVAL_SETTLED`, `RUN_COMPLETED`, `ERROR`). |

### 3.3 Declarative Voice Profile Schemas (`voices/<id>/voice.yaml`)

**Bulbul Multilingual Persona (`voices/sarvam_hinglish_default/voice.yaml`):**
```yaml
id: sarvam_hinglish_default
display_name: "Sarvam Pan-India (Hinglish & 11 Languages)"
engine: sarvam_bulbul
language: hi-IN
description: "Adaptive Pan-Indian code-mixed voice auto-routing across all 11 Bulbul languages"
speed: 1.0
model: "bulbul:v4-flash"
speaker: "shubh_enhi_ads"
default_language: "hi-IN"
pace: 1.0
loudness: 1.0
temperature: 0.6

speakers_by_language:
  hi-IN: { model: "bulbul:v4-flash", speaker: "shubh_enhi_ads" }
  en-IN: { model: "bulbul:v4-flash", speaker: "simran_en_customer" }
  ta-IN: { model: "bulbul:v3", speaker: "kavya" }
  bn-IN: { model: "bulbul:v3", speaker: "rohan" }
  mr-IN: { model: "bulbul:v3", speaker: "aditya" }
  te-IN: { model: "bulbul:v3", speaker: "priya" }

styles:
  warm: { pace: 0.96, loudness: 1.02, temperature: 0.65 }
  casual: { pace: 1.02, loudness: 1.0, temperature: 0.65 }
  playful: { pace: 1.06, loudness: 1.05, temperature: 0.78 }
  thoughtful: { pace: 0.92, loudness: 0.98, temperature: 0.45 }
  formal: { pace: 0.95, loudness: 1.0, temperature: 0.35 }
```

**Sarvam Instant Cloned Voice (`voices/titli_clone_template/voice.yaml` & gitignored `voices/clone_<slug>/voice.yaml`):**
```yaml
id: titli_clone_template
display_name: "My Cloned Voice (Titli Instant Clone)"
engine: sarvam_clone
enabled: false                   # Generated user clones under voices/clone_*/ have enabled: true
language: hi-IN
description: "Cloned via Sarvam Instant Voice Cloning"
speed: 1.0
# Provide EITHER voice_id (saved Sarvam voice) OR ref_audio (local 10-15s WAV) — never both!
voice_id: "your_cloned_voice_id_here"
```

### 3.4 Visualizer Skin Contract (`overlay/src/visualizers/types.ts`)
All skins (`SiriGeminiButterfly`, `SiriGeminiStar`, `SiriGeminiOrb`) implement:
- `state: OrbState` (`sleeping | listening | transcribing | thinking | tool_running | approval_needed | speaking`)
- `getSpectrum: () => AudioSpectrum` (`bass`, `mid`, `treble`, `level` in `0..1`, polled inside `requestAnimationFrame` with zero React re-renders per frame)
- GLSL ES 3.00 compliance: never use descending `smoothstep(hi, lo, x)`; always write `1.0 - smoothstep(lo, hi, x)`.

---

## 4. Sarvam AI Wire Protocols (All 7 Products)

Every Sarvam module validates `SARVAM_API_KEY` before issuing network traffic. Empty keys or placeholder values (`your_*`, `*_here`) immediately raise a clear, actionable setup error without leaking credentials.

### 4.1 Saaras v4 — Speech-to-Text (`server/modules/stt/sarvam_saaras/module.py`)
- **Primary REST Endpoint:** `POST https://api.sarvam.ai/speech-to-text`
  - **Header:** `api-subscription-key: <SARVAM_API_KEY>`
  - **Multipart Body:** in-memory 16 kHz mono 16-bit WAV encoded via stdlib `wave`, `model="saaras:v4"`, `language_code="unknown"` (auto-detect across 22 scheduled Indian languages + `en-IN`), `mode="codemix"` (`transcribe | translate | verbatim | translit | codemix`).
  - **Response Mapping:** Extracts `transcript` and `language_code` into `TranscriptionResult`.
- **Optional Streaming WS Endpoint:** `wss://api.sarvam.ai/speech-to-text/ws?model=saaras:v4&language-code=<lang>&mode=<mode>` when `use_websocket: true`.

### 4.2 Bulbul v4 Flash / v3 — Streaming Text-to-Speech (`server/modules/tts/sarvam_bulbul/module.py`)
- **Primary Persistent Turn-Level WebSocket (`BulbulTurnStream`):** Reuses a single `wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v4-flash&send_completion_event=true` (`Api-Subscription-Key` header) across all clauses of a turn (`open_turn_stream()`), cutting per-clause latency to `~0.35–0.75 s` and eliminating inter-clause TLS/WS reconnect gaps:
  1. `{"type": "config", "data": {"language_code": "hi-IN", "speaker": "shubh_enhi_ads", "output_audio_codec": "linear16", "speech_sample_rate": "24000", "pace": 1.0, "loudness": 1.0, "temperature": 0.6, "min_buffer_size": 50}}`
  2. For each clause: `{"type": "text", "data": {"text": "<clause>"}}` → `{"type": "flush"}`
  3. Decodes base64 `type == "audio"` frames into even-aligned **4,096-byte** `24 kHz s16le` chunks; stops on `event_type == "final"` or immediately when `cancel.is_set()`.
- **Automatic Fallbacks & Resilience:** Fresh WS → `POST /text-to-speech/stream` (`linear16`, `24000`) → `POST /text-to-speech` (base64 WAV decoded via stdlib `wave`), triggered automatically on pre-audio WS failure or zero-audio close; mid-clause `ConnectionClosed` flushes buffered PCM cleanly without aborting subsequent clauses.
- **Dynamic `(language_code, style)` & Gender Persona Routing:** Resolves per-language `{model, speaker}` and prosody overrides (including 11-language gender-consistent `sarvam_female` and `sarvam_male` profiles) while enforcing `bulbul:v4-flash` vs `bulbul:v3` compatibility.

### 4.3 Sarvam Instant Voice Cloning (`server/modules/tts/sarvam_clone/module.py`)
- **Voice Management REST APIs** (`api-subscription-key: <SARVAM_API_KEY>`):
  - `GET https://api.sarvam.ai/voices?limit=50` → returns `{"status": "success", "data": {"voices": [...], "total": N}}`.
  - `POST https://api.sarvam.ai/voices/create` → multipart (`file` 10–15s audio, `name`, `language` BCP-47, `remove_background_noise`: `"true"|"false"`) → returns `voice_id`, `reference_text`, `background_noise_removed` (normalizes both top-level and `data` envelopes).
  - `DELETE https://api.sarvam.ai/voices/delete/{voice_id}` → `204 No Content`.
- **Primary WebSocket Synthesis:** `wss://api.sarvam.ai/voices/clone/ws?send_completion_event=true` (`Api-Subscription-Key` header)
  1. Initial config frame:
     ```json
     {
       "type": "config",
       "data": {
         "voice_id": "<saved_voice_id>",
         "output_audio_codec": "linear16",
         "speech_sample_rate": 24000,
         "language_code": "hi-IN"
       }
     }
     ```
     - **Critical Wire Invariant:** Send **EITHER** `voice_id` **OR** `ref_audio` (base64 clip) — **NEVER both**. Omit `language_code` when `"unknown"`.
  2. Send `{"type": "text", "data": {"text": "<clause>"}}` followed by `{"type": "flush"}`.
  3. Receive `{"type": "audio", "data": {"audio": "<base64 PCM>"}}` sliced into even **4,096-byte** `24 kHz s16le` frames until `event_type == "final"` or `cancel.is_set()`.
- **Automatic Fallbacks:**
  1. `POST https://api.sarvam.ai/voices/clone/stream` (`output_audio_codec: "linear16"`, `speech_sample_rate: 24000`)
  2. `POST https://api.sarvam.ai/voices/clone` (returns JSON `{"audio": "<base64 WAV>", "request_id": "..."}`, decoded to `24 kHz` PCM via stdlib `wave`).

### 4.4 Sarvam 105B Conversations — Reasoning & Tool-Calling Agent (`server/modules/agent/sarvam_chat/module.py`)
- **Endpoint:** `POST https://api.sarvam.ai/v2/chat/completions` (`api-subscription-key` + `Authorization: Bearer`)
- **Default Model:** `"sarvam-105b-conversations"` (`stream: true` SSE).
- **Session Memory & Cancellation:** Maintains bounded per-`session_id` history and tracks active `run_id` cancellation events for `stop_run(run_id)`.
- **Built-in Multi-Round Tool Loop (max 4 rounds):**
  - `web_search(query, category="general", max_results=6)` → zero-key live search (Bing RSS + Google News India RSS + Wikipedia API).
  - `get_weather(city)` → zero-key live weather via Open-Meteo geocoding & forecast API.
  - `find_local_files(query="", folder="all", extension="", limit=12)` → locates user files across workspace, Desktop/OneDrive, Downloads, Documents, and Pictures (blocking sensitive paths like `.env`, `.ssh`, private keys).
  - `read_local_file(file_path, language="en-IN", max_chars=12000)` → reads plain-text/code/docs directly and automatically delegates PDFs/images to Sarvam Vision.
  - `switch_voice(target)` → mid-turn conversational switching between `female`, `male`, and `cloned` voice profiles.
  - `translate_indian_text(text, target_language_code, source_language_code="auto", mode="modern-colloquial")` → Mayura / Sarvam Translate.
  - `parse_indian_document(file_path, language="en-IN", output_format="md")` → Sarvam Vision (with smart path resolution & sensitive-file blocking).
  - `get_supported_languages()` → returns the 11 TTS / 23 STT language catalog.

### 4.5 Sarvam Prism — System One Decision Gate (`server/hermes_sarvam/vad.py`)
- **Endpoint:** `POST https://api.sarvam.ai/v2/systemone` (`model: "sarvam-prism"`, zero generated output tokens).
- **Structured Payloads:**
  - When `pending_approval=True`: sends a `"choice"` question (`approve | deny | dismiss | none`) evaluated against `choice_threshold` (`0.50`).
  - When `pending_approval=False`: sends a `"noul"` probability question (`dismiss`) evaluated against `dismiss_threshold` (`0.65`).
- **Offline / Placeholder Resilience:** `SarvamPrismIntentGate.classify(transcript, pending_approval=...)` returns `"dismiss" | "approve" | "deny" | "none"` and degrades cleanly to `"none"` when offline or unconfigured.

### 4.6 Sarvam Vision — Document Intelligence (`server/hermes_sarvam/routes_sarvam.py` & `sarvam_chat`)
- **Job Lifecycle:**
  1. `POST https://api.sarvam.ai/doc-ai/v1/job/parse` (multipart PDF/PNG/JPG + `language` + `output_format`) → returns `job_id`.
  2. Poll `GET https://api.sarvam.ai/doc-ai/v1/job/{job_id}/status` until terminal state.
  3. Fetch `GET https://api.sarvam.ai/doc-ai/v1/job/{job_id}/results` to obtain extracted Markdown/text.
- Exposed locally at `POST /v1/sarvam/doc-parse` and via WS `doc_parse`.

### 4.7 Mayura / Sarvam Translate (`server/hermes_sarvam/routes_sarvam.py` & `sarvam_chat`)
- **Endpoint:** `POST https://api.sarvam.ai/translate` (`api-subscription-key` header)
- **Automatic Fallback:** Uses `mayura:v1` (`mode: "modern-colloquial"`) by default and automatically retries with `sarvam-translate:v1` on HTTP `400`/`422` (for expanded non-Mayura languages such as `ur-IN` or `as-IN`) when no explicit `model` override was supplied.
- Exposed locally at `POST /v1/sarvam/translate`.

---

## 5. Real-Time Audio, VAD, Chunker & Language Flow

### 5.1 Dual-Stage Indic `ClauseChunker` (`server/hermes_sarvam/chunker.py`)
- Incrementally strips streaming `<think>...</think>` blocks (even split across SSE deltas), fenced code blocks, and markdown formatting.
- Splits on **Indic danda (`।` / `॥`)**, `. ! ?`, and opening clause breaks (`, ; : —`) so Bulbul or Sarvam Instant Voice Cloning streams the first audio frame as early as possible while keeping subsequent sentences natural.

### 5.2 VAD, Barge-In & Anti-Echo Drain (`server/hermes_sarvam/vad.py` & `routes_ws.py`)
- **`UtteranceVAD`:** Pre-roll ring buffer, RMS energy speech gating, minimum speech duration filter, trailing silence endpointing, and max utterance cap.
- **`BargeInDetector`:** Active during `speaking` after a `420 ms` onset grace window with an adaptive P75 speaker-echo floor (`1.35×` margin, capped at `3600` RMS) so full-scale Bulbul playback over laptop speakers never self-interrupts while normal human speech still interrupts in `~240 ms`. On trigger: sends `audio_clear`, sets TTS `cancel` event, calls `agent.stop_run(run_id)`, drains buffered leading speech frames (`drain_trigger_frames()`) into `UtteranceVAD` so initial syllables aren't clipped, and transitions to `listening`.
- **Anti-Echo Drain Ack:** On `audio_end`, `pcm-player-worklet` drains its 120-second ring buffer (`40 ms` prebuffer) and sends `{ "type": "audio_playback_done", "turn_id": "..." }`. Server holds `speaking` until drain ack (or bounded fallback timeout) before resetting VAD.

---

## 6. Titli Voice Hub HTTP & WebSocket API Reference

### 6.1 HTTP REST Surface (`http://127.0.0.1:8085`)
All routes except `GET /health` and `OPTIONS` enforce `Authorization: Bearer <VOICE_HUB_API_KEY>` when configured.

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Server liveness, active voice/tts/stt/wake/agent engines, `sarvam_configured` boolean |
| `POST /v1/audio/speech` | OpenAI-compatible TTS (`pcm`, `wav`, `mp3`, `opus`, `ogg`, `flac`, `aac`) routing to Bulbul or `sarvam_clone` |
| `POST /v1/audio/transcriptions` | OpenAI-compatible STT multipart upload (Saaras v4) |
| `GET /v1/voices` | List discovered voice profiles (`VoiceProfile.to_public_dict()`) |
| `POST /v1/voices/select` | Hot-switch active voice `{ "voice": "<id>" }` (Bulbul or cloned) |
| `POST /v1/voices/reload` | Re-scan `voices/*/voice.yaml` from disk |
| `GET /v1/engines` | List registered engines & readiness across `tts`, `stt`, `wake`, `agent` |
| `POST /v1/engines/select` | Hot-switch active `{ "stt"?, "agent"?, "voice"?, "tts"? }` |
| `GET /v1/languages` | Full catalog of 11 Bulbul TTS + 23 Saaras STT (`en-IN` + 22 Indian languages) + `unknown` |
| `GET /v1/sarvam/status` | Redacted key status (`configured` vs `placeholder`), active engines, and all Sarvam models |
| `POST /v1/sarvam/translate` | Translate text via Mayura / Sarvam Translate (auto fallback on 400/422) |
| `POST /v1/sarvam/doc-parse` | Parse uploaded PDF/PNG/JPG via Sarvam Vision and return extracted Markdown/text |
| `GET /v1/sarvam/voices/clones` | List Sarvam saved cloned voices + local `sarvam_clone` voice profiles |
| `POST /v1/sarvam/voices/clone` | Multipart (`file`, `name`, `language`, `remove_background_noise`, `activate`) → creates clone, writes `voices/clone_<slug>/voice.yaml`, reloads & optionally activates |
| `POST /v1/sarvam/voices/sync` | Fetches `GET /voices` from Sarvam and syncs missing `voices/clone_<slug>/voice.yaml` profiles |
| `DELETE /v1/sarvam/voices/clones/{voice_id}` | Deletes remote Sarvam voice & local `voices/clone_*` profile, safely falling back `active_voice` if needed |

### 6.2 Full-Duplex WebSocket Protocol (`ws://127.0.0.1:8085/ws/voice`)

```mermaid
stateDiagram-v2
    [*] --> listening : continuous (default) / push_to_talk
    [*] --> sleeping : wake_continuous
    sleeping --> listening : Wake word / Alt+Space / Tray click
    listening --> transcribing : UtteranceVAD silence / PTT release
    transcribing --> sleeping : Dismiss phrase (regex or Sarvam Prism /v2/systemone)
    transcribing --> listening : Empty transcript
    transcribing --> thinking : Transcript + detected language_code
    thinking --> tool_running : tool.started (Translate / Vision / Hermes tool)
    tool_running --> thinking : tool.completed
    tool_running --> approval_needed : approval.request (hermes_runs)
    approval_needed --> thinking : Voice (regex / Sarvam Prism) or Approval pill click
    thinking --> speaking : First 24 kHz PCM frame (Bulbul or Sarvam Clone)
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
| `set_voice` / `reload_voices` | `voice?` | Switch active voice (hot-switching across Bulbul & `sarvam_clone`) or reload YAML profiles |
| `new_session` | — | Reset conversation history with fresh session ID |
| `text_input` | `text`, `language_code?` | Bypass STT and run a text turn directly |
| `doc_parse` | `filename`, `content_base64`, `content_type?`, `language?`, `output_format?`, `explain?`, `prompt?` | Parse document with Sarvam Vision (`doc_parsed`) and optionally trigger spoken explanation |
| `start_handsfree_clone` | `name?`, `language?`, `duration_s?` | Trigger hands-free voice cloning workflow (cue → 12s raw mic capture → Sarvam clone → cloned greeting) |
| `client_info` | `mic_label` | Log selected client microphone |

#### Server → Client JSON Messages
`ready` (includes `sarvam_configured`, `hermes_configured`, `active_voice`, `active_agent`, `active_stt`, `active_language`, `detected_language`, `voices`, `agents`, `languages`), `state`, `wake_detected`, `dismissed`, `language_detected`, `transcript` (includes `language` & cumulative assistant text), `doc_parsed`, `clone_recording_start`, `clone_recording_progress`, `clone_recording_complete`, `voice_cloned`, `approval_request`, `approval_resolved`, `audio_start`, `audio_end`, `audio_clear`, `metrics`, `voice_changed`, `voices_reloaded`, `language_changed`, `agent_changed`, `mode_changed`, `session_changed`, `error`.

---

## 7. Security & Placeholder-Key Hygiene

1. **Loopback Binding:** FastAPI binds exclusively to `127.0.0.1:8085`.
2. **Token Authentication (`VOICE_HUB_API_KEY`):**
   - HTTP uses constant-time `hmac.compare_digest` on `Authorization: Bearer <token>`.
   - WebSockets prefer `Sec-WebSocket-Protocol: hermes-voice-v1, hermes-token.<token>` (keeps tokens out of URL logs), with `Authorization: Bearer` and `?token=` fallbacks; unauthorized clients receive close code **`4401`**.
   - `launch.ps1` auto-mints a 48-hex-character ephemeral token per launch when `VOICE_HUB_API_KEY` is unset or still a placeholder.
3. **Cross-Site WebSocket Hijacking (CSWSH) Guard:** `_ws_origin_allowed` rejects untrusted web origins with close code **`4403`**, permitting only native clients (no `Origin`), `app://`, `file://`, loopback origins, configured `cors_origins`, and `Origin: null` strictly when authenticated.
4. **Electron Isolation & Smart Drop Surface:** `380 × 480 px` frameless transparent window (`contextIsolation: true`, `nodeIntegration: false`, typed preload bridge), media permission scoped exclusively to `permission === 'media'`, `will-navigate` blocked on file drop, document picker (`orb:pick-document`, 25 MB cap), audio picker (`orb:pick-audio`) + inline 12-second WAV Voice Clone Card, and smart drag-and-drop routing (PDF/images → Sarvam Vision, audio files → Instant Voice Cloning).
5. **Secret & Placeholder Discipline:**
   - Committed templates (`.env.example`, `config.yaml`, `voices/titli_clone_template/voice.yaml`, `hermes_config.sarvam.example.yaml`, docs, scripts) use explicit placeholders only: `your_sarvam_api_key_here`, `your_hermes_api_key_here`, `your_voice_hub_api_key_here`, `your_cloned_voice_id_here`.
   - `.env` and `voices/clone_*/` are gitignored so personal API keys and cloned voice IDs never enter version control.
   - Runtime status endpoints (`/v1/sarvam/status`, WS `ready`), launchers (`launch.ps1`), and preflight tools (`scripts/verify_sarvam_setup.py`) report strictly redacted status and **never** print secret material.
