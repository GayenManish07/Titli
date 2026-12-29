<div align="center">

<img src="assets/titli-banner.png" alt="Titli (तितली) — Zero-GPU Pan-Indian Voice OS Agent powered by all 7 Sarvam AI products" width="100%" />

<br /><br />

[![Sarvam AI](https://img.shields.io/badge/Sarvam_AI-7_Products-ff38a3?style=for-the-badge)](https://www.sarvam.ai)
[![Zero GPU](https://img.shields.io/badge/VRAM-0_GB_(Zero--GPU)-7c3aed?style=for-the-badge)](#-why-titli)
[![Indian Languages](https://img.shields.io/badge/Languages-22_Indic_%2B_EN--IN-db2777?style=for-the-badge)](#-pan-indian-language--voice-matrix)
[![Voice Cloning](https://img.shields.io/badge/Voice_Cloning-12s_Instant-9333ea?style=for-the-badge)](#-one-click-12-second-instant-voice-cloning)
[![Tests](https://img.shields.io/badge/Tests-60%2F60_Passing-10b981?style=for-the-badge)](#-how-to-run-it)
[![License: MIT](https://img.shields.io/badge/License-MIT-3b82f6?style=for-the-badge)](LICENSE)

<br />

[**What It Does**](#-what-it-does) · [**Sarvam AI Products Used**](#-sarvam-ai-products-used) · [**How to Run It**](#-how-to-run-it) · [**12s Voice Cloning**](#-one-click-12-second-instant-voice-cloning) · [**Languages**](#-pan-indian-language--voice-matrix) · [**Demo Script**](#-2-minute-live-hackathon-demo-script) · [**Architecture**](#-architecture)

</div>

---

## ✨ What It Does

<table>
<tr>
<td width="215" align="center" valign="middle">
  <img src="assets/titli-butterfly.gif" alt="Titli Animated Holographic Butterfly Avatar" width="185" />
  <br />
  <sub><b>Live 60 fps WebGL2 Butterfly</b><br /><i>Reacts to bass, mid &amp; treble FFT</i></sub>
</td>
<td valign="middle">

**Titli (तितली)** is a **zero-GPU, full-duplex pan-Indian desktop voice OS agent** that lives as a glowing, click-through holographic butterfly in the corner of your screen.

- 🗣️ **Speak naturally in 22 Indian languages & code-mixed speech** — Hinglish, Tanglish, Benglish, Marathish, Tenglish, and Indian English with automatic language detection every turn.
- 🎙️ **Clone any voice in 12 seconds** — record live from your mic or drag-and-drop an audio clip onto the butterfly to hot-switch Titli into that voice with **0 GB VRAM**.
- ⚡ **True full-duplex barge-in & OS control** — interrupt mid-sentence, drop a PDF/bill to hear it explained aloud in your mother tongue, and approve real desktop commands by voice.
- 🪶 **Runs on any laptop** — 1 lightweight Python venv, 1 `SARVAM_API_KEY`, zero PyTorch/CUDA setup.

</td>
</tr>
</table>

---

## 🔥 Sarvam AI Products Used

Titli uses **7 Sarvam AI products** end-to-end through a single `SARVAM_API_KEY` — **all verified live** via `scripts/verify_sarvam_setup.py --live`:

| # | Sarvam AI Product | Model / Endpoint | Role Inside Titli | Live Verified |
| :-: | :--- | :--- | :--- | :---: |
| **1** | **Saaras v4 STT** | `saaras:v4` (`codemix`, `unknown`) | Auto-detects & transcribes **22 Indian languages + EN-IN** and emits live `language_code` | `~715 ms` |
| **2** | **Bulbul v4 Flash TTS** | `bulbul:v4-flash` (`wss://.../text-to-speech/ws`) | Streams native **`24 kHz linear16` PCM** across 11 languages with dynamic `(language, style)` personas | `24 kHz WS` |
| **3** | **Instant Voice Cloning** | `/voices/create` + `wss://.../voices/clone/ws` | Clones any voice from a **12s mic recording or audio drop** & streams 24 kHz PCM with barge-in | `~529 ms` |
| **4** | **Sarvam 105B Conversations** | `sarvam-105b-conversations` (`/v2/chat/completions`) | Zero-reasoning-lag conversational brain with SSE streaming & native function/tool calling | `~702 ms` |
| **5** | **Sarvam Prism** | `sarvam-prism` (`POST /v2/systemone`) | **Zero-output-token** probability decision gate for multilingual approvals (*"haan bhai chala de"*) & dismissals | `~519 ms` |
| **6** | **Sarvam Vision** | `sarvam-vision` (`/doc-ai/v1/job/parse`) | Drag-and-drop PDF/image OCR (bills, prescriptions, forms) → explained aloud in your language | Async Job |
| **7** | **Mayura / Sarvam Translate** | `mayura:v1` → `sarvam-translate:v1` | Colloquial/code-mixed translation with automatic 22-language fallback (`POST /v1/sarvam/translate`) | Auto-Fallback |

---

## ⚡ Why Titli?

| Dimension | Typical Local GPU Voice Stack | **Titli (तितली) — Sarvam AI Edition** |
| :--- | :--- | :--- |
| **Hardware Required** | 8 GB NVIDIA RTX GPU + CUDA + PyTorch | **0 GB VRAM** — runs on any laptop |
| **Python Setup** | Multiple conflicting conda environments | **1 lightweight Python 3.11+ venv** |
| **Indian STT & Code-Mixing** | 1–3 languages, Whisper mis-detects Hindi | **22 Indian languages + EN-IN** (`saaras:v4` `codemix`) |
| **Voice Cloning** | Heavy local DiT checkpoints & tuning | **12-second zero-GPU Instant Cloning** right in the HUD |
| **Language Switching** | Manual voice/model reload | **Auto-detected per turn** → live native-script badge & voice routing |
| **Multilingual Voice Approvals** | Brittle English regex lists | **Sarvam Prism (`/v2/systemone`)** calibrated intent probabilities |
| **Document Understanding** | External OCR pipeline | **Drag-and-drop Sarvam Vision** onto the butterfly |
| **Agent Architecture** | Requires external LLM router | **Standalone Sarvam 105B** out of the box + 1-click **Hermes OS Agent** |

---

## 🚀 How to Run It

> **Prerequisites:** Python **3.11+** (no GPU/PyTorch needed), Node.js **20+** (for the Electron butterfly overlay), and a **Sarvam AI API key** from [dashboard.sarvam.ai](https://dashboard.sarvam.ai).

### 1. Clone & Install
```powershell
git clone https://github.com/GayenManish07/Titli.git
cd Titli
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -e .\server             # macOS/Linux: pip install -e ./server
```

### 2. Add Your `SARVAM_API_KEY`
```powershell
Copy-Item .env.example .env         # macOS/Linux: cp .env.example .env
```
Edit `.env` (gitignored) and replace the placeholder:
```ini
SARVAM_API_KEY=your_sarvam_api_key_here
VOICE_HUB_API_KEY=your_voice_hub_api_key_here
# Optional — only needed for Hermes OS Agent mode:
HERMES_API_KEY=your_hermes_api_key_here
```

### 3. Verify Your Setup & Live Sarvam Connectivity
```powershell
# Offline module, voice & placeholder audit
python scripts\verify_sarvam_setup.py

# Live connectivity check (Sarvam 105B + Bulbul + Saaras v4 + Prism /v2/systemone + Voice Cloning)
python scripts\verify_sarvam_setup.py --live
```

### 4. Launch Titli
```powershell
# Windows (all-in-one: starts Voice Hub + installs/builds & launches Electron butterfly):
.\launch.ps1 -Show                  # or double-click start.bat
```
Or run manually on **any OS** (two terminals):
```bash
# Terminal 1 — Start the Zero-GPU Voice Hub on http://127.0.0.1:8085
PYTHONPATH=./server python -m hermes_sarvam.app --config config.yaml

# Terminal 2 — Launch the Electron butterfly overlay (or test via: python scripts/demo_cli.py)
npm --prefix overlay install && npm --prefix overlay start
```
Press **`Alt+Space`** (or click the pink butterfly tray icon) anytime to summon or dismiss Titli.

<details>
<summary><b>🤖 Optional: Enable Full Hermes OS Agent Mode (<code>hermes_runs</code>)</b></summary>

1. Install Titli's zero-dependency stdlib Hermes plugin:
   ```powershell
   hermes plugins install .\hermes-plugin\hermes_sarvam_voice
   ```
2. Merge [`hermes-plugin/hermes_sarvam_voice/hermes_config.sarvam.example.yaml`](hermes-plugin/hermes_sarvam_voice/hermes_config.sarvam.example.yaml) into your Hermes `config.yaml` to power Hermes reasoning with `sarvam-105b` (`https://api.sarvam.ai/v2`) and TTS with `hermes_sarvam_voice`.
3. Set `HERMES_API_KEY` in `.env` and launch (or hot-switch live anytime from the System Tray!):
   ```powershell
   .\launch.ps1 -Show -AgentMode hermes_runs
   ```

</details>

<details>
<summary><b>🧪 Run the Offline Test Suite (60/60 Passing, Zero API Credits)</b></summary>

```powershell
$env:PYTHONPATH = ".\server"
python -m pytest -v server\tests
```

</details>

---

## 🎙️ One-Click 12-Second Instant Voice Cloning

Clone any voice directly from the floating butterfly — **no GPU, no restart**:

1. **Record or Drop Audio:** Right-click the butterfly tray icon → **`✨ Clone a Voice (Mic / Audio)…`** to record a **12-second live sample** (countdown + RMS level bar), or simply **drag-and-drop a `.wav` / `.mp3` / `.m4a` / `.ogg` / `.flac`** onto Titli.
2. **Clone & Hot-Activate:** Titli calls `POST /v1/sarvam/voices/clone` → Sarvam denoises the clip, creates a reusable `voice_id`, writes a local gitignored `voices/clone_<slug>/voice.yaml`, and immediately greets you back in that cloned voice via `wss://api.sarvam.ai/voices/clone/ws`.
3. **Sync Across Sessions:** Use Tray → **`Sync Sarvam Cloned Voices`** anytime to pull previously cloned voices from your Sarvam workspace (`✨` badge in the Voice Profile menu).

```powershell
# Or clone & manage voices from the terminal CLI:
python scripts\demo_cli.py clone-voice sample_12s.wav --name "My Voice" --lang hi-IN
python scripts\demo_cli.py list-clones
python scripts\demo_cli.py speak --voice clone_my_voice --text "Namaste! Main aapki aawaz mein bol rahi hoon." --out cloned.wav
```

---

## 🇮🇳 Pan-Indian Language & Voice Matrix

| BCP-47 | Language | Native Script | Code-Mix | Default Titli Voice Profile |
| :---: | :--- | :--- | :---: | :--- |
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
| *Custom* | **Your Cloned Voice** | **✨ Instant Clone** | **12 Languages** | `voices/clone_<slug>/voice.yaml` (`engine: sarvam_clone`) |

> **+ 12 Additional STT Languages via Saaras v4 (`language_code: "unknown"`, `mode: "codemix"`):** Assamese (`as-IN`), Urdu (`ur-IN`), Nepali (`ne-IN`), Konkani (`kok-IN`), Kashmiri (`ks-IN`), Sindhi (`sd-IN`), Sanskrit (`sa-IN`), Santali (`sat-IN`), Manipuri (`mni-IN`), Bodo (`brx-IN`), Maithili (`mai-IN`), and Dogri (`doi-IN`).

---

## 🎬 2-Minute Live Hackathon Demo Script

1. **`0:00 – 0:20` · Code-Mixed Hinglish Turn** *(Saaras v4 + Sarvam 105B Conversations + Bulbul v4 Flash)*
   Press `Alt+Space` → say *"Hey Titli, kal subah ka ek short workout plan bana do, ekdum energetic tone mein."* Watch the `हिन्दी (hi-IN)` badge light up and the butterfly flutter at 60 fps as 24 kHz audio streams back.
2. **`0:20 – 0:45` · Live 12-Second Instant Voice Clone** *(Sarvam Instant Voice Cloning)*
   Record 12s right in the HUD (or drop a `.wav` onto the butterfly) → click **Clone & Activate** → Titli greets you in that exact cloned voice with zero restart.
3. **`0:45 – 1:05` · Mid-Conversation Language Switch + Full-Duplex Barge-In**
   Speak in Tamil (*"இப்போது இதை சுருக்கமாக தமிழில் சொல்லுங்கள்"*), then interrupt Titli mid-sentence (*"Wait, bas teen points mein batao!"*) to showcase instant `BargeInDetector` → `audio_clear` + run cancellation.
4. **`1:05 – 1:35` · Drag-and-Drop Indian Document Explaining** *(Sarvam Vision + Mayura Translate)*
   Drop an Indian GST bill, prescription, or regional PDF onto the butterfly → **Sarvam Vision** parses it and Titli explains the key numbers out loud in your spoken language.
5. **`1:35 – 2:00` · Voice-Gated OS Approval** *(Hermes Agent + Sarvam Prism `/v2/systemone`)*
   Switch Tray → **Hermes OS Agent** → trigger a desktop tool → approve naturally in Hinglish (*"Haan bhai, chala de"*). **Sarvam Prism** scores the intent with **0 output tokens** and resolves the command live.

---

## 🧭 Architecture

```mermaid
flowchart LR
    subgraph Overlay["Titli Overlay (Electron 35 + React 19 + WebGL2)"]
        Tray["Tray Switcher (11 Languages · Agent · Voices · Clone · Skins)"]
        Mic["Auto Mic Array -> 16 kHz AudioWorklet + 12s WAV Recorder"]
        Drop["Smart Drop Pill (PDF/Img -> Vision | Audio -> Instant Clone)"]
        Viz["60 fps WebGL2 Butterfly / Star / Orb + Native Language Badge"]
        Play["24 kHz PCM Player AudioWorklet + Drain Ack"]
    end

    subgraph Hub["Titli Voice Hub (FastAPI, 127.0.0.1:8085, Zero GPU)"]
        WS["WS /ws/voice (VoiceSessionOrchestrator)"]
        VAD["UtteranceVAD + BargeInDetector"]
        Chunk["Dual-Stage ClauseChunker (Indic Danda + Think Strip)"]
        REST["OpenAI & Sarvam REST (/v1/audio/*, /v1/sarvam/*)"]
    end

    subgraph Sarvam["Sarvam AI Platform (All 7 Products via 1 SARVAM_API_KEY)"]
        Saaras["1. Saaras v4 STT"]
        Bulbul["2. Bulbul v4 Flash TTS"]
        Clone["3. Instant Voice Cloning"]
        S105B["4. Sarvam 105B Conversations"]
        Prism["5. Sarvam Prism (/v2/systemone)"]
        Vision["6. Sarvam Vision"]
        Mayura["7. Mayura / Sarvam Translate"]
    end

    subgraph Hermes["Optional Full OS Agent Mode"]
        HRuns["Hermes Agent (:8642 /v1/runs SSE + /approval)"]
        HPlug["hermes_sarvam_voice Plugin (stdlib)"]
    end

    Mic -->|"16 kHz s16le"| WS
    WS --> VAD --> Saaras
    Saaras -->|"transcript + language_code"| WS
    WS <-->|"approval / dismiss"| Prism
    WS -->|"sarvam_chat"| S105B
    WS -.->|"hermes_runs"| HRuns
    HRuns -.->|"/v2"| S105B
    S105B -->|"tool"| Mayura
    S105B -->|"tool"| Vision
    Drop -->|"PDF/PNG"| REST --> Vision
    Drop -->|"WAV/MP3"| REST --> Clone
    REST --> Mayura
    S105B -->|"SSE tokens"| Chunk
    HRuns -.->|"SSE tokens"| Chunk
    Chunk -->|"built-in voices"| Bulbul
    Chunk -->|"cloned voices"| Clone
    Bulbul -->|"24 kHz linear16 PCM"| WS
    Clone -->|"24 kHz linear16 PCM"| WS
    WS -->|"PCM + HUD events"| Play
    Play -->|"60 fps FFT"| Viz
    Play -->|"audio_playback_done"| WS
    HPlug -.->|"/v1/audio/speech"| REST
```

<details>
<summary><b>💻 Interactive Terminal CLI Reference (<code>scripts/demo_cli.py</code>)</b></summary>

```powershell
# Interactive full-duplex REPL over ws://127.0.0.1:8085/ws/voice
python scripts\demo_cli.py

# Single-shot turn + save 24 kHz reply WAV
python scripts\demo_cli.py chat --text "Namaste Titli! Apna parichay do." --save-audio reply.wav

# Instant Voice Cloning CRUD
python scripts\demo_cli.py clone-voice sample_12s.wav --name "Speaker" --lang hi-IN
python scripts\demo_cli.py list-clones
python scripts\demo_cli.py sync-clones
python scripts\demo_cli.py delete-clone <voice_id>

# Mayura / Sarvam Translate
python scripts\demo_cli.py translate --to ta-IN --text "Good morning, your report is ready."

# Sarvam Vision document parsing
python scripts\demo_cli.py doc-parse --file invoice.pdf --lang hi-IN

# Direct TTS synthesis (/v1/audio/speech) & redacted hub status
python scripts\demo_cli.py speak --text "Swagat hai! Kaise madad karoon?" --out welcome.wav
python scripts\demo_cli.py status
```

</details>

<details>
<summary><b>📁 Repository Layout</b></summary>

```text
Titli/
├── README.md                          # You are here
├── assets/                            # Titli banner, rounded emblem & animated butterfly GIF
├── docs/ARCHITECTURE.md               # Deep technical spec & wire protocols for all 7 Sarvam products
├── config.yaml                        # Central configuration (zero-GPU Sarvam defaults)
├── .env.example                       # Placeholder-only environment template
├── launch.ps1                         # All-in-one Windows PowerShell launcher
├── start.bat                          # Double-click launcher (calls launch.ps1 -Show)
├── scripts/
│   ├── verify_sarvam_setup.py         # Preflight + 5-service --live Sarvam verifier
│   └── demo_cli.py                    # Interactive WS, Voice Cloning, Translate, Vision & TTS CLI
├── server/
│   ├── pyproject.toml                 # Lightweight deps (zero PyTorch/CUDA)
│   ├── hermes_sarvam/                 # Core FastAPI hub, ABC interfaces, VAD/Prism, chunker, WS/REST routes
│   ├── modules/
│   │   ├── stt/sarvam_saaras/         # Saaras v4 REST + WS STT
│   │   ├── tts/sarvam_bulbul/         # Bulbul v4 Flash / v3 streaming 24 kHz PCM TTS
│   │   ├── tts/sarvam_clone/          # Sarvam Instant Voice Cloning (WS + HTTP stream + REST)
│   │   ├── agent/sarvam_chat/         # Standalone Sarvam 105B Conversations + Translate/Vision tools
│   │   ├── agent/hermes_runs/         # Hermes Agent /v1/runs SSE + /approval bridge
│   │   └── wake/{none,openwakeword}/  # Zero-overhead default + optional CPU wake word
│   └── tests/                         # 60 offline pytest unit & integration tests
├── voices/                            # 7 built-in Indian profiles + titli_clone_template (clone_* gitignored)
├── overlay/                           # Electron 35 + React 19 + WebGL2 Titli HUD + 12s Clone Card
└── hermes-plugin/hermes_sarvam_voice/ # Zero-dependency stdlib Hermes TTS & Sarvam plugin
```

</details>

---

## 🔒 Security & Privacy

- **Loopback-only binding:** Voice Hub listens exclusively on `127.0.0.1:8085`.
- **Auth & CSWSH defense:** HTTP routes enforce `Authorization: Bearer <VOICE_HUB_API_KEY>`; WebSockets authenticate via `Sec-WebSocket-Protocol` (`4401`) with strict `Origin` checks (`4403`); `launch.ps1` auto-mints an ephemeral session key when unset.
- **Zero leaked secrets or personal audio:** `.env` and `voices/clone_*/` are gitignored and continuously guarded by [`test_security_and_placeholders.py`](server/tests/test_security_and_placeholders.py).

For complete wire protocols, Python ABC contracts, and WS state diagrams, read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

<div align="center">
  <img src="assets/titli-avatar.png" alt="Titli Emblem" width="52" />
  <br />
  <sub>Built with <b>Sarvam AI</b> · Licensed under <a href="LICENSE">MIT</a></sub>
</div>
