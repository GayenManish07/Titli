# Titli (तितली)

**Zero-GPU, Pan-Indian Full-Duplex Desktop Voice OS Agent — powered by all 7 Sarvam AI products + Hermes Agent.**

> Talk naturally in **Hinglish, Tanglish, Benglish, or any of 22 Indian languages**, clone any voice in **12 seconds** right from the floating **60 fps WebGL2 Butterfly overlay**, drop an Indian invoice or PDF to hear it explained aloud, interrupt mid-sentence with full-duplex barge-in, and approve real OS commands by voice — all with **0 GB VRAM**, **1 Python venv**, and **1 `SARVAM_API_KEY`**.

Repository: `https://github.com/GayenManish07/Titli.git`

---

## Why Titli (तितली)?

| Dimension | Local GPU Voice Stack | **Titli (तितली) — Sarvam AI Edition** |
| :--- | :--- | :--- |
| **GPU / VRAM Required** | 8 GB NVIDIA RTX GPU + CUDA + PyTorch | **0 GB VRAM** — runs on any laptop |
| **Python Environments** | Multiple isolated conda envs | **1 lightweight Python 3.11+ venv** |
| **Indian Language Coverage** | 1–3 languages, brittle Hindi/Hinglish STT | **22 Indian STT languages + EN-IN** (Saaras v4 `codemix`) + **11 TTS languages** (Bulbul v4 Flash) |
| **Instant Voice Cloning** | Heavy local DiT checkpoints & hours of tuning | **One-click 12s Sarvam Instant Voice Cloning** (record in HUD or drop audio → hot-switch live) |
| **Code-Mixing & Mid-Turn Switching** | Manual voice swap required | **Auto-detected per turn**, live native-script HUD badge, automatic Bulbul/Clone routing |
| **Document Understanding** | Not built-in | **Drag-and-drop Sarvam Vision** PDF/image OCR + spoken explanation in your language |
| **Multilingual Voice Approvals** | Rigid English regex | **Sarvam Prism (`/v2/systemone`)** zero-token probability decision gate + approval card |
| **Agent Backend** | Requires external LLM gateway | **Standalone Sarvam 105B Conversations** out of the box, 1-click toggle to **Hermes OS Agent** |

---

## Architecture — All 7 Sarvam AI Products in One Full-Duplex Loop

```mermaid
flowchart LR
    subgraph Overlay["Titli Floating Overlay (Electron 35 + React 19 + WebGL2)"]
        Tray["Tray Switcher (11 Languages / Agent / Voices / Clone / Skins)"]
        Mic["Auto Mic Array -> 16 kHz AudioWorklet + 12s Clone Recorder"]
        Drop["Smart Drop Pill (PDF/Image -> Vision | Audio -> Instant Clone)"]
        Viz["60 fps WebGL2 Butterfly / Star / Orb + Live Language Badge"]
        Play["24 kHz PCM Player AudioWorklet + Drain Ack"]
    end

    subgraph Hub["Titli Voice Hub (FastAPI, 127.0.0.1:8085, Zero GPU)"]
        WS["WS /ws/voice (VoiceSessionOrchestrator)"]
        VAD["UtteranceVAD + BargeInDetector"]
        Chunk["Dual-Stage ClauseChunker (Indic Danda + Think Strip)"]
        REST["OpenAI & Sarvam REST (/v1/audio/*, /v1/sarvam/*)"]
    end

    subgraph Sarvam["Sarvam AI Platform (All 7 Products via Single SARVAM_API_KEY)"]
        Saaras["1. Saaras v4 STT (22 Languages, codemix)"]
        Bulbul["2. Bulbul v4 Flash / v3 TTS (24 kHz linear16 WS)"]
        Clone["3. Instant Voice Cloning (/voices/create + /voices/clone/ws)"]
        S105B["4. Sarvam 105B Conversations (/v2/chat/completions + Tools)"]
        Prism["5. Sarvam Prism (/v2/systemone Zero-Token Decisions)"]
        Vision["6. Sarvam Vision (/doc-ai/v1/job/parse)"]
        Mayura["7. Mayura / Sarvam Translate (/translate)"]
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
    Drop -->|"PDF/PNG -> POST /v1/sarvam/doc-parse"| REST --> Vision
    Drop -->|"WAV/MP3 -> POST /v1/sarvam/voices/clone"| REST --> Clone
    REST --> Mayura
    S105B -->|"SSE token deltas"| Chunk
    HRuns -.->|"SSE token deltas"| Chunk
    Chunk -->|"default voices"| Bulbul
    Chunk -->|"cloned voices (sarvam_clone)"| Clone
    Bulbul -->|"binary 24 kHz linear16 PCM"| WS
    Clone -->|"binary 24 kHz linear16 PCM"| WS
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

### 1. Clone & Install the Lightweight Python Server
```powershell
git clone https://github.com/GayenManish07/Titli.git
cd Titli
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
# Offline validation (Python, module discovery incl. sarvam_clone, voices/*.yaml, placeholder detection)
python scripts\verify_sarvam_setup.py

# Live connectivity test (Sarvam 105B Conversations + Bulbul + Saaras v4 + Prism /v2/systemone + Instant Voice Cloning GET /voices)
python scripts\verify_sarvam_setup.py --live
```

### 4. Launch Titli!

#### Mode A — Standalone Sarvam 105B Conversations Mode (Recommended — 1 Key Only)
```powershell
# Double-click start.bat, OR run from PowerShell:
.\launch.ps1 -Show
```
Or run headless server + interactive terminal CLI:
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

> **First-time Electron build:** `launch.ps1` automatically runs `npm --prefix overlay install` and `npm --prefix overlay run build` if `overlay/node_modules` or `dist-electron/` is missing. Press **`Alt+Space`** (or click the pink butterfly tray icon) anytime to wake or dismiss Titli.

---

## One-Click Sarvam Instant Voice Cloning (12 Seconds, Zero GPU)

Titli integrates **Sarvam Instant Voice Cloning** directly into both the floating HUD and the CLI:
1. **In the Electron Overlay:**
   - Open Tray → **Clone a Voice (Mic / Audio)...**, OR drag-and-drop any `.wav`/`.mp3`/`.m4a`/`.ogg`/`.flac` clip straight onto the floating butterfly!
   - Record **12 seconds** live from your microphone (with real-time countdown & RMS bar) or pick an audio file, enter a name & language, and click **Clone & Activate**.
   - Titli calls `POST /v1/sarvam/voices/clone` → Sarvam removes background noise, extracts reference text, saves `voices/clone_<slug>/voice.yaml` (gitignored), and hot-switches Titli's voice to your new `✨` cloned voice with **zero server restart**!
   - Use Tray → **Sync Sarvam Cloned Voices** anytime to pull saved voices from your Sarvam account.
2. **In the Terminal CLI:**
   ```powershell
   python scripts\demo_cli.py clone-voice sample_12s.wav --name "My Voice" --lang hi-IN
   python scripts\demo_cli.py list-clones
   python scripts\demo_cli.py sync-clones
   python scripts\demo_cli.py speak --voice clone_my_voice --text "Namaste! Main aapki aawaz mein bol rahi hoon." --out cloned.wav
   python scripts\demo_cli.py delete-clone <voice_id>
   ```

---

## Pan-Indian Language & Voice Matrix

### 11 Bulbul TTS Output Languages (Plus Instant Cloned Voices!)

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
| *Custom* | **Your Cloned Voice** | **✨ Instant Clone** | **Multilingual** | `voices/clone_<slug>/voice.yaml` (`engine: sarvam_clone`, see `titli_clone_template`) |

### 22 Scheduled Indian Languages + EN-IN via Saaras v4 STT (`language_code: "unknown"`, `mode: "codemix"`)
Saaras v4 automatically detects and transcribes all **11 languages above** plus **12 additional Indian languages**:
- Assamese (`as-IN`), Urdu (`ur-IN`), Nepali (`ne-IN`), Konkani (`kok-IN`), Kashmiri (`ks-IN`), Sindhi (`sd-IN`), Sanskrit (`sa-IN`), Santali (`sat-IN`), Manipuri (`mni-IN`), Bodo (`brx-IN`), Maithili (`mai-IN`), and Dogri (`doi-IN`).

> When you speak in any detected language, Saaras emits `language_code` → Titli's HUD updates the live **Native Script Language Badge** → the agent replies in that language → **Bulbul v4 Flash** (or your active **Sarvam Instant Cloned Voice**) streams `24 kHz linear16` PCM back immediately.

---

## 2-Minute Live Hackathon Demo Script

Showcase all **7 Sarvam AI products** in under 120 seconds:

1. **`0:00 – 0:20` — Code-Mixed Hinglish Turn (Saaras v4 + Sarvam 105B Conversations + Bulbul v4 Flash)**
   - Double-click `start.bat` (or press `Alt+Space`) — Titli's translucent **WebGL2 Butterfly** glides into view.
   - Say: *"Hey Titli, kal subah ka ek short workout plan bana do, ekdum energetic tone mein."*
   - **Point out:** 0 GB VRAM, live `हिन्दी (hi-IN)` badge from **Saaras v4 `codemix`**, low-TTFA streaming via **Bulbul v4 Flash** (`24 kHz linear16` WS), 60 fps FFT wingbeat flutter.

2. **`0:20 – 0:45` — One-Click 12-Second Instant Voice Cloning (Sarvam Instant Voice Cloning)**
   - Drag-and-drop a 12-second voice clip onto Titli (or open Tray → **Clone a Voice** and click **Record 12s**).
   - Click **Clone & Activate** → Titli creates the cloned voice with background denoising, activates it live with zero restart, and greets you back in that exact cloned voice!

3. **`0:45 – 1:05` — Mid-Conversation Language Switch + Full-Duplex Barge-In**
   - Immediately speak in Tamil or Bengali: *"இப்போது இதை சுருக்கமாக தமிழில் சொல்லுங்கள்"* (*"Now summarize this briefly in Tamil"*).
   - While Titli is speaking, interrupt mid-sentence: *"Wait, bas teen bullet points mein batao!"*
   - **Point out:** Automatic language propagation + instant `BargeInDetector` → `audio_clear` → cancels WS TTS & active run cleanly with anti-echo `audio_playback_done`.

4. **`1:05 – 1:35` — Drag-and-Drop Indian Document Explaining (Sarvam Vision + Mayura Translate)**
   - Drop an Indian GST invoice, railway ticket, or regional-language PDF/PNG onto Titli's floating pill.
   - **Point out:** **Sarvam Vision** (`/doc-ai/v1/job/parse`) extracts structured Markdown, **Sarvam 105B Conversations** explains the key numbers aloud, and **Mayura / Sarvam Translate** translates excerpts on demand.

5. **`1:35 – 2:00` — Voice-Gated OS Approval (Hermes Agent + Sarvam Prism `/v2/systemone`)**
   - Switch Tray → **Agent Engine → Hermes OS Agent (`hermes_runs`)** and ask Titli to run a local command.
   - When the frosted **Approval Pill** appears (`Once` / `Session` / `Deny`), approve naturally in Hindi/Hinglish: *"Haan, ek baar chala do"*.
   - **Point out:** **Sarvam Prism** (`/v2/systemone`, zero generated output tokens) scores the multilingual approval intent in milliseconds, resolves `POST /v1/runs/{id}/approval`, and Hermes speaks back the result!

---

## Interactive Terminal CLI (`scripts/demo_cli.py`)

```powershell
# Interactive full-duplex chat over ws://127.0.0.1:8085/ws/voice
python scripts\demo_cli.py

# Single-shot chat turn + save 24 kHz PCM audio to WAV
python scripts\demo_cli.py chat --text "Namaste Titli! Apna parichay do." --save-audio reply.wav

# Instant Voice Cloning lifecycle
python scripts\demo_cli.py clone-voice sample_12s.wav --name "Speaker" --lang hi-IN
python scripts\demo_cli.py list-clones
python scripts\demo_cli.py sync-clones
python scripts\demo_cli.py delete-clone <voice_id>

# Translate text via Mayura / Sarvam Translate (/v1/sarvam/translate)
python scripts\demo_cli.py translate --to ta-IN --text "Good morning, your report is ready."

# Parse a PDF or image via Sarvam Vision (/v1/sarvam/doc-parse)
python scripts\demo_cli.py doc-parse --file invoice.pdf --lang hi-IN

# Synthesize speech directly to WAV (/v1/audio/speech — Bulbul or cloned voice)
python scripts\demo_cli.py speak --text "Swagat hai! Kaise madad karoon?" --out welcome.wav

# Check hub health & Sarvam configuration status (redacted)
python scripts\demo_cli.py status
```

---

## Repository Layout

```text
Titli/ (hermes-sarvam-voice/)
├── README.md                          # You are here
├── docs/ARCHITECTURE.md               # Deep technical spec & wire protocols for all 7 Sarvam products
├── config.yaml                        # Central configuration (zero-GPU Sarvam defaults)
├── .env.example                       # Placeholder-only environment template
├── launch.ps1                         # All-in-one Windows PowerShell launcher
├── start.bat                          # Double-click launcher (calls launch.ps1 -Show)
├── scripts/
│   ├── verify_sarvam_setup.py         # Preflight + 5-service --live Sarvam connectivity verifier
│   └── demo_cli.py                    # Interactive WS, Voice Cloning, Translate, Vision & TTS CLI
├── server/
│   ├── pyproject.toml                 # Lightweight deps (zero PyTorch/CUDA)
│   ├── hermes_sarvam/                 # Core FastAPI server, interfaces, VAD/Prism, chunker, WS/REST routes
│   ├── modules/
│   │   ├── stt/sarvam_saaras/         # Saaras v4 REST + WS STT
│   │   ├── tts/sarvam_bulbul/         # Bulbul v4 Flash / v3 streaming 24 kHz PCM TTS
│   │   ├── tts/sarvam_clone/          # Sarvam Instant Voice Cloning (WS + HTTP stream + REST)
│   │   ├── agent/sarvam_chat/         # Standalone Sarvam 105B Conversations + Translate/Vision tools
│   │   ├── agent/hermes_runs/         # Hermes Agent /v1/runs SSE + /approval bridge
│   │   └── wake/{none,openwakeword}/  # Zero-overhead default + optional CPU wake word
│   └── tests/                         # Offline-safe pytest suite (mocked Sarvam HTTP/WS)
├── voices/                            # 7 built-in Indian profiles + titli_clone_template (user clone_* gitignored)
├── overlay/                           # Electron 35 + React 19 + WebGL2 Titli HUD + 12s Clone Card
└── hermes-plugin/hermes_sarvam_voice/ # Zero-dependency stdlib Hermes TTS & Sarvam plugin
```

---

## Security & API Key Hygiene

- **Loopback-only binding:** Titli Voice Hub listens exclusively on `127.0.0.1:8085`.
- **Auth & CSWSH protection:** HTTP routes enforce `Authorization: Bearer <VOICE_HUB_API_KEY>` when configured; WebSockets authenticate via `Sec-WebSocket-Protocol` (`4401`) with strict `Origin` checks (`4403`); `launch.ps1` auto-mints an ephemeral session token if `VOICE_HUB_API_KEY` is unset or placeholder.
- **Placeholder & clone privacy:** `.env` and `voices/clone_*/` are gitignored; placeholder values (`your_sarvam_api_key_here`, `your_hermes_api_key_here`, `your_voice_hub_api_key_here`, `your_cloned_voice_id_here`) are detected cleanly without ever printing real key values; the overlay displays a non-blocking setup banner until `SARVAM_API_KEY` is configured.

For full wire protocols, Python ABC contracts, and WS state diagrams, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
