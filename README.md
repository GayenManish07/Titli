# Hermes Sarvam Voice

**Zero-GPU, Pan-Indian Full-Duplex Desktop Voice OS Agent — powered by all 6 Sarvam AI products + Hermes Agent.**

> Talk naturally in **Hinglish, Tanglish, Benglish, or any of 22 Indian languages**, drop an Indian invoice or PDF onto a floating **60 fps WebGL2 Butterfly overlay**, interrupt mid-sentence with full-duplex barge-in, and approve real OS commands by voice — all with **0 GB VRAM**, **1 Python venv**, and **1 `SARVAM_API_KEY`**.

---

## Why Hermes Sarvam Voice?

| Dimension | Local GPU Voice Stack | **Hermes Sarvam Voice** |
| :--- | :--- | :--- |
| **GPU / VRAM Required** | 8 GB NVIDIA RTX GPU + CUDA + PyTorch | **0 GB VRAM** — runs on any laptop |
| **Python Environments** | Multiple isolated conda envs | **1 lightweight Python 3.11+ venv** |
| **Indian Language Coverage** | 1–3 languages, brittle Hindi/Hinglish STT | **22 STT languages** (Saaras v4 `codemix`) + **11 TTS languages** (Bulbul v4 Flash) |
| **Code-Mixing & Mid-Turn Switching** | Manual voice swap required | **Auto-detected per turn**, live HUD badge, automatic Bulbul speaker routing |
| **Document Understanding** | Not built-in | **Drag-and-drop Sarvam Vision** PDF/image OCR + spoken explanation in your language |
| **Multilingual Voice Approvals** | Rigid English regex | **Sarvam Prism** semantic intent gate + clickable approval card |
| **Agent Backend** | Requires external LLM gateway | **Standalone Sarvam 105B** out of the box, 1-click toggle to **Hermes OS Agent** |

---

## Architecture — All 6 Sarvam AI Products in One Full-Duplex Loop

```mermaid
flowchart LR
    subgraph Overlay["Electron 35 + React 19 + WebGL2 Floating Overlay"]
        Tray["Tray Switcher (11 Languages / Agent / Skins)"]
        Mic["Auto Mic Array -> 16 kHz AudioWorklet"]
        Drop["Drag & Drop PDF/Image HUD Pill"]
        Viz["60 fps WebGL2 Butterfly / Star / Orb + Language Badge"]
        Play["24 kHz PCM Player AudioWorklet + Drain Ack"]
    end

    subgraph Hub["Hermes Sarvam Voice Hub (FastAPI, 127.0.0.1:8085, Zero GPU)"]
        WS["WS /ws/voice (VoiceSessionOrchestrator)"]
        VAD["UtteranceVAD + BargeInDetector"]
        Chunk["Dual-Stage ClauseChunker (Indic Danda + Think Strip)"]
        REST["OpenAI & Sarvam REST (/v1/audio/*, /v1/sarvam/*)"]
    end

    subgraph Sarvam["Sarvam AI Platform (6 Products via Single SARVAM_API_KEY)"]
        Saaras["1. Saaras v4 STT (22 Languages, codemix)"]
        Bulbul["2. Bulbul v4 Flash TTS (24 kHz linear16 WS + 11 Languages)"]
        S105B["3. Sarvam 105B (/v2/chat/completions + Tool Loop)"]
        Prism["4. Sarvam Prism (Multilingual Intent Gate)"]
        Vision["5. Sarvam Vision (/doc-ai/v1/job/parse)"]
        Mayura["6. Mayura / Sarvam Translate (/translate)"]
    end

    subgraph Hermes["Optional Full OS Agent Mode"]
        HRuns["Hermes Agent (:8642 /v1/runs SSE + /approval)"]
        HPlug["hermes_sarvam_voice Plugin (stdlib urllib)"]
    end

    Mic -->|"binary 16 kHz s16le"| WS
    WS --> VAD --> Saaras
    Saaras -->|"transcript + language_code"| WS
    WS <-->|"ambiguous approval/dismiss"| Prism
    WS -->|"standalone mode (sarvam_chat)"| S105B
    WS -.->|"OS agent mode (hermes_runs)"| HRuns
    HRuns -.->|"OpenAI-compatible /v2"| S105B
    S105B -->|"tool call"| Mayura
    S105B -->|"tool call"| Vision
    Drop -->|"POST /v1/sarvam/doc-parse"| REST --> Vision
    REST --> Mayura
    S105B -->|"SSE token deltas"| Chunk --> Bulbul
    HRuns -.->|"SSE token deltas"| Chunk
    Bulbul -->|"binary 24 kHz linear16 PCM"| WS
    WS -->|"PCM + language_detected + HUD events"| Play
    Play -->|"60 fps FFT bass/mid/treble"| Viz
    Play -->|"audio_playback_done"| WS
    HPlug -.->|"POST /v1/audio/speech"| REST
```

---

## 2-Minute Quickstart (Zero GPU)

### Prerequisites
- **Python 3.11+** (no PyTorch, no CUDA, no GPU required)
- **Node.js 20+** (only needed for the Electron floating overlay; server & terminal CLI need Python only)
- A **Sarvam AI API key** from `dashboard.sarvam.ai`

### 1. Install the Lightweight Python Server
```powershell
cd d:\coding\voice_clone\hermes-sarvam-voice
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .\server
```

### 2. Configure `.env` (Single Key!)
```powershell
Copy-Item .env.example .env
```
Open `.env` and replace the placeholder with your key:
```ini
SARVAM_API_KEY=your_sarvam_api_key_here
VOICE_HUB_API_KEY=your_voice_hub_api_key_here
# Only needed if enabling full Hermes OS Agent mode:
HERMES_API_KEY=your_hermes_api_key_here
```

### 3. Run the Preflight Checker
```powershell
# Offline validation (Python, module discovery, voices/*.yaml, placeholder detection)
python scripts\verify_sarvam_setup.py

# Live connectivity test (Sarvam 105B + Bulbul TTS + Saaras v4 STT round-trip)
python scripts\verify_sarvam_setup.py --live
```

### 4. Launch!

#### Mode A — Standalone Sarvam 105B Voice Agent (Recommended — 1 Key Only)
```powershell
# Double-click start.bat, OR run from PowerShell:
.\launch.ps1 -Show
```
Or run headless server + interactive terminal demo client:
```powershell
# Terminal 1
.\launch.ps1 -ServerOnly

# Terminal 2
python scripts\demo_cli.py
```

#### Mode B — Full Hermes OS Agent Mode (`hermes_runs`)
1. Install the zero-dependency Hermes plugin:
   ```powershell
   hermes plugins install .\hermes-plugin\hermes_sarvam_voice
   ```
2. Merge the snippet from [`hermes-plugin/hermes_sarvam_voice/hermes_config.sarvam.example.yaml`](hermes-plugin/hermes_sarvam_voice/hermes_config.sarvam.example.yaml) into your Hermes `config.yaml` to route Hermes reasoning to `sarvam-105b` (`https://api.sarvam.ai/v2`) and TTS to `hermes_sarvam_voice`.
3. Set `HERMES_API_KEY` in `.env` to match Hermes's API server key.
4. Launch with `-AgentMode hermes_runs` (or switch live anytime from the Electron System Tray!):
```powershell
.\launch.ps1 -Show -AgentMode hermes_runs
```

> **First-time Electron build:** `launch.ps1` automatically runs `npm --prefix overlay install` and `npm --prefix overlay run build` if `overlay/node_modules` or `dist-electron/` is missing. Press **`Alt+Space`** (or click the pink butterfly tray icon) anytime to wake or dismiss.

---

## Pan-Indian Language & Voice Matrix

### 11 Bulbul TTS Output Languages (Full Voice + Code-Mix Support)

| BCP-47 | Language | Native Script | Code-Mix Ready | Declarative Voice Profile & Persona |
| :--- | :--- | :--- | :---: | :--- |
| `hi-IN` | Hindi / Hinglish | हिन्दी | Hinglish | `sarvam_hinglish_default` (Shubh), `sarvam_hindi_warm` (Ritu) |
| `en-IN` | Indian English | English (IN) | Pan-Indian | `sarvam_english_in` (Simran), `sarvam_hinglish_default` |
| `ta-IN` | Tamil | தமிழ் | Tanglish | `sarvam_tamil` (Kavya) |
| `bn-IN` | Bengali | বাংলা | Benglish | `sarvam_bengali` (Rohan) |
| `mr-IN` | Marathi | मराठी | Marathish | `sarvam_marathi` (Aditya) |
| `te-IN` | Telugu | తెలుగు | Tenglish | `sarvam_telugu` (Priya) |
| `kn-IN` | Kannada | ಕನ್ನಡ | Kanglish | Auto-routed via `sarvam_hinglish_default` (Ritu) |
| `ml-IN` | Malayalam | മലയാളം | Manglish | Auto-routed via `sarvam_hinglish_default` (Neha) |
| `gu-IN` | Gujarati | ગુજરાતી | Gujlish | Auto-routed via `sarvam_hinglish_default` (Shubh) |
| `pa-IN` | Punjabi | ਪੰਜਾਬੀ | Punglish | Auto-routed via `sarvam_hinglish_default` (Rahul) |
| `od-IN` | Odia | ଓଡ଼ିଆ | Odia-EN | Auto-routed via `sarvam_hinglish_default` (Pooja) |

### 22 Saaras v4 STT Input Languages (`language_code: "unknown"`, `mode: "codemix"`)
Saaras v4 automatically detects and transcribes all **11 languages above** plus **11 additional Indian languages**:
- Assamese (`as-IN`), Urdu (`ur-IN`), Nepali (`ne-IN`), Konkani (`kok-IN`), Kashmiri (`ks-IN`), Sindhi (`sd-IN`), Sanskrit (`sa-IN`), Santali (`sat-IN`), Manipuri (`mni-IN`), Bodo (`brx-IN`), Maithili (`mai-IN`), and Dogri (`doi-IN`).

> When you speak in any detected language, Saaras emits `language_code` → the overlay updates the live **Native Script Language Badge** → the agent is instructed to respond in that language → **Bulbul v4 Flash** dynamically selects the matching language & expressive persona from `voices/<id>/voice.yaml`.

---

## 2-Minute Live Hackathon Demo Script

Use this 5-beat flow to showcase all 6 Sarvam AI products in under 120 seconds:

1. **`0:00 – 0:25` — Code-Mixed Hinglish Voice Turn (Saaras v4 + Sarvam 105B + Bulbul v4 Flash)**
   - Press `Alt+Space` (or launch `start.bat`) so the translucent **WebGL2 Butterfly** glides into view.
   - Say: *"Hey, kal subah ka ek short workout plan bana do, ekdum energetic tone mein."*
   - **Point out to judges:** Zero GPU usage, live `हिन्दी (hi-IN)` badge detected by **Saaras v4 `codemix`**, low-latency first-clause streaming via **Bulbul v4 Flash** (`24 kHz linear16` WebSocket), and 60 fps FFT wingbeat flutter.

2. **`0:25 – 0:50` — Mid-Conversation Indian Language Switch (Automatic Propagation)**
   - Without touching any dropdown, immediately ask in Tamil, Bengali, or Marathi — e.g.: *"இப்போது இதை சுருக்கமாக தமிழில் சொல்லுங்கள்"* (*"Now summarize this briefly in Tamil"*).
   - **Point out to judges:** Saaras flips the badge to `தமிழ் (ta-IN)` automatically, Sarvam 105B switches to Tamil, and Bulbul routes to the Tamil persona automatically.

3. **`0:50 – 1:15` — Full-Duplex Barge-In**
   - While the butterfly is still speaking, interrupt mid-sentence: *"Wait, bas teen bullet points mein batao!"*
   - **Point out to judges:** `BargeInDetector` immediately sends `audio_clear`, aborts the Bulbul WebSocket stream and active LLM run, clears the AudioWorklet ring buffer, and answers the new request cleanly without echo loops (`audio_playback_done` drain ack).

4. **`1:15 – 1:40` — Drag-and-Drop Indian Document Explaining (Sarvam Vision + Mayura Translate)**
   - Drag any Indian bill, GST invoice, railway ticket, or regional-language PDF/PNG onto the floating HUD pill (or run `python scripts\demo_cli.py doc-parse --file sample.pdf`).
   - **Point out to judges:** **Sarvam Vision** (`/doc-ai/v1/job/parse`) extracts structured Markdown, **Sarvam 105B** summarizes key amounts/dates, and **Mayura / Sarvam Translate** can translate excerpts on demand while Bulbul explains it aloud.

5. **`1:40 – 2:00` — Voice-Gated OS Approval (Hermes Agent + Sarvam Prism)**
   - Switch System Tray → **Agent Engine → Hermes OS Agent (`hermes_runs`)** and ask it to inspect a local directory or run a command.
   - When the frosted-glass **Approval Pill** pops up (`Once` / `Session` / `Deny`), approve naturally by voice in Hindi or Hinglish: *"Haan, ek baar chala do"*.
   - **Point out to judges:** **Sarvam Prism** (`sarvam-prism`) semantically classifies the multilingual approval, resolves `POST /v1/runs/{id}/approval`, and Hermes speaks back the result!

---

## Interactive Terminal Demo CLI (`scripts/demo_cli.py`)

Test every Voice Hub endpoint straight from your terminal — great for quick demos or headless verification:

```powershell
# Interactive full-duplex text chat over ws://127.0.0.1:8085/ws/voice
python scripts\demo_cli.py

# Single-shot chat turn + save 24 kHz Bulbul audio to WAV
python scripts\demo_cli.py chat --text "Namaste! Apna parichay do." --save-audio reply.wav

# Translate text via Mayura / Sarvam Translate (/v1/sarvam/translate)
python scripts\demo_cli.py translate --to ta-IN --text "Good morning, your report is ready."

# Parse a PDF or image via Sarvam Vision (/v1/sarvam/doc-parse)
python scripts\demo_cli.py doc-parse --file invoice.pdf --lang hi-IN

# Synthesize speech directly to WAV (/v1/audio/speech)
python scripts\demo_cli.py speak --text "Swagat hai! Kaise madad karoon?" --out welcome.wav

# Check hub health & Sarvam key configuration status (redacted)
python scripts\demo_cli.py status
```

---

## Repository Layout

```text
hermes-sarvam-voice/
├── README.md                          # You are here
├── docs/ARCHITECTURE.md               # Deep technical spec & wire protocols
├── config.yaml                        # Central configuration (zero-GPU Sarvam defaults)
├── .env.example                       # Placeholder-only environment template
├── launch.ps1                         # All-in-one Windows PowerShell launcher
├── start.bat                          # Double-click launcher (calls launch.ps1 -Show)
├── scripts/
│   ├── verify_sarvam_setup.py         # Preflight + optional --live Sarvam connectivity check
│   └── demo_cli.py                    # Interactive WS & REST demo CLI
├── server/
│   ├── pyproject.toml                 # Lightweight deps (zero PyTorch/CUDA)
│   ├── hermes_sarvam/                 # Core FastAPI server, interfaces, VAD, chunker, WS/REST routes
│   ├── modules/
│   │   ├── stt/sarvam_saaras/         # Saaras v4 REST + WS STT
│   │   ├── tts/sarvam_bulbul/         # Bulbul v4 Flash / v3 streaming 24 kHz PCM TTS
│   │   ├── agent/sarvam_chat/         # Standalone Sarvam 105B + Translate/Vision tool loop
│   │   ├── agent/hermes_runs/         # Hermes Agent /v1/runs SSE + /approval bridge
│   │   └── wake/{none,openwakeword}/  # Zero-overhead default + optional CPU wake word
│   └── tests/                         # Offline-safe pytest suite (mocked Sarvam HTTP/WS)
├── voices/                            # Declarative YAML Indian voice & persona profiles
├── overlay/                           # Electron 35 + React 19 + WebGL2 Butterfly/Star/Orb HUD
└── hermes-plugin/hermes_sarvam_voice/ # Zero-dependency stdlib Hermes TTS & Sarvam plugin
```

---

## Security & API Key Hygiene

- **Loopback-only binding:** Voice Hub listens exclusively on `127.0.0.1:8085`.
- **Auth & CSWSH protection:** All HTTP APIs require `Authorization: Bearer <VOICE_HUB_API_KEY>` when set, WebSockets authenticate via `Sec-WebSocket-Protocol` (`4401` on failure) with strict `Origin` checks (`4403` on cross-site attempts), and `launch.ps1` auto-mints an ephemeral session token if `VOICE_HUB_API_KEY` is unset or placeholder.
- **Placeholder safety:** `.env` is gitignored, placeholder values (`your_sarvam_api_key_here`, `your_hermes_api_key_here`, `your_voice_hub_api_key_here`) are detected cleanly without ever logging real key values, and the overlay shows a non-blocking setup banner if `SARVAM_API_KEY` has not yet been configured.

For full wire protocols, Python ABC contracts, and WS state diagrams, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
