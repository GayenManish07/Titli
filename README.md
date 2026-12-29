<div align="center">

<img src="assets/titli-banner.png" alt="Titli (तितली) — an ode to that butterfly in our lives" width="100%" />

<br /><br />

[![Sarvam AI](https://img.shields.io/badge/Sarvam_AI-7_Products-ff38a3?style=for-the-badge)](https://www.sarvam.ai)
[![Indian Languages](https://img.shields.io/badge/Languages-22_Indic_%2B_EN--IN-db2777?style=for-the-badge)](#pan-indian-language--voice-matrix)
[![Voice Cloning](https://img.shields.io/badge/Voice_Cloning-12s_Instant-9333ea?style=for-the-badge)](#one-click--hands-free-12-second-instant-voice-cloning)
[![License: MIT](https://img.shields.io/badge/License-MIT-3b82f6?style=for-the-badge)](LICENSE)

<br />

[**What It Does**](#what-it-does) · [**Sarvam AI Products Used**](#sarvam-ai-products-used) · [**How to Run It**](#how-to-run-it) · [**12s Voice Cloning**](#one-click--hands-free-12-second-instant-voice-cloning) · [**Languages**](#pan-indian-language--voice-matrix) · [**Demo Script**](#2-minute-live-hackathon-demo-script) · [**Architecture**](#architecture)

</div>

---

## What It Does

<table>
<tr>
<td width="215" align="center" valign="middle">
  <img src="assets/titli-butterfly.gif" alt="Titli Animated Holographic Butterfly Avatar" width="185" />
  <br />
  <sub><b>Live 60 fps WebGL2 Butterfly</b><br /><i>Reacts to bass, mid &amp; treble FFT</i></sub>
</td>
<td valign="middle">

**Titli (तितली)** is a **zero-GPU, full-duplex pan-Indian desktop voice OS agent** that lives as a glowing, click-through holographic butterfly in the corner of your screen.

- **Speak naturally in 22 Indian languages & code-mixed speech** — Hinglish, Tanglish, Benglish, Marathish, Tenglish, and Indian English with automatic language detection every turn.
- **Clone your voice totally hands-free in 12 seconds** — just say *"Clone my voice"* (or *"Meri aawaz clone karo"*), speak naturally during the live HUD countdown, and hear Titli immediately reply in your own voice with no local GPU (or drag-and-drop any audio clip).
- **Switch voices, search the web & read local files by voice** — ask *"Switch to a female voice"*, *"Male voice mein bolo"*, check live India news/weather (zero extra API keys), or ask Titli to find and read files/PDFs from your Desktop, Downloads, Documents, or workspace.
- **True full-duplex barge-in & OS control** — interrupt mid-sentence with adaptive speaker-echo protection, drop a PDF/bill to hear it explained aloud in your mother tongue, and approve real desktop commands by voice.
- **Runs on any laptop** — 1 lightweight Python venv, 1 `SARVAM_API_KEY`, zero PyTorch/CUDA setup.

</td>
</tr>
</table>

---

## Sarvam AI Products Used

Titli uses **7 Sarvam AI products** end-to-end through a single `SARVAM_API_KEY` — **all verified live** via `scripts/verify_sarvam_setup.py --live`:

| # | Sarvam AI Product | Model / Endpoint | Role Inside Titli | Live Verified |
| :-: | :--- | :--- | :--- | :---: |
| **1** | **Saaras v4 STT** | `saaras:v4` (`codemix`, `unknown`) | Auto-detects & transcribes **22 Indian languages + EN-IN** and emits live `language_code` | `~715 ms` |
| **2** | **Bulbul v4 Flash TTS** | `bulbul:v4-flash` (`wss://.../text-to-speech/ws`) | Persistent turn-level WS streaming native **`24 kHz linear16` PCM** across 11 languages + male/female personas | `24 kHz WS` |
| **3** | **Instant Voice Cloning** | `/voices/create` + `wss://.../voices/clone/ws` | **Hands-free** (*"Clone my voice"*) or drag-and-drop 12s voice cloning -> streams 24 kHz PCM with barge-in | `~529 ms` |
| **4** | **Sarvam 105B Conversations** | `sarvam-105b-conversations` (`/v2/chat/completions`) | Zero-reasoning-lag conversational brain with SSE streaming & native function/tool calling | `~702 ms` |
| **5** | **Sarvam Prism** | `sarvam-prism` (`POST /v2/systemone`) | **Zero-output-token** probability decision gate for multilingual approvals (*"haan bhai chala de"*) & dismissals | `~519 ms` |
| **6** | **Sarvam Vision** | `sarvam-vision` (`/doc-ai/v1/job/parse`) | Drag-and-drop PDF/image OCR (bills, prescriptions, forms) -> explained aloud in your language | Async Job |
| **7** | **Mayura / Sarvam Translate** | `mayura:v1` -> `sarvam-translate:v1` | Colloquial/code-mixed translation with automatic 22-language fallback (`POST /v1/sarvam/translate`) | Auto-Fallback |

---

## Why Titli?

| Dimension | Typical Local GPU Voice Stack | **Titli (तितली) — Sarvam AI Edition** |
| :--- | :--- | :--- |
| **Hardware Required** | 8 GB NVIDIA RTX GPU + CUDA + PyTorch | **0 GB VRAM** — runs on any laptop |
| **Python Setup** | Multiple conflicting conda environments | **1 lightweight Python 3.11+ venv** |
| **Indian STT & Code-Mixing** | 1–3 languages, Whisper mis-detects Hindi | **22 Indian languages + EN-IN** (`saaras:v4` `codemix`) |
| **Voice Cloning** | Heavy local DiT checkpoints & tuning | **Hands-free 12-second Instant Cloning** (*"Clone my voice"*) or drag-and-drop |
| **Language Switching** | Manual voice/model reload | **Auto-detected per turn** -> live native-script badge & voice routing |
| **Multilingual Voice Approvals** | Brittle English regex lists | **Sarvam Prism (`/v2/systemone`)** calibrated intent probabilities |
| **Document Understanding** | External OCR pipeline | **Drag-and-drop Sarvam Vision** onto the butterfly |
| **Agent Architecture** | Requires external LLM router | **Standalone Sarvam 105B** out of the box + 1-click **Hermes OS Agent** |

---

## How to Run It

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
<summary><b>Optional: Enable Full Hermes OS Agent Mode (<code>hermes_runs</code>)</b></summary>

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
<summary><b>Run the Offline Test Suite (Zero API Credits)</b></summary>

```powershell
$env:PYTHONPATH = ".\server"
python -m pytest -v server\tests
```

</details>

---

## One-Click & Hands-Free 12-Second Instant Voice Cloning

Clone any voice directly from the floating butterfly — **no GPU, no restart, no clicking required**:

1. **Totally Hands-Free by Voice:** Just say any trigger phrase (configured in `config.yaml`):
   - `"Clone my voice"` / `"Hey Titli, clone my voice"` / `"Copy my voice"` / `"Speak in my voice"`
   - `"Clone my voice as Manish"` *(automatically names your cloned voice profile)*
   - `"Meri aawaz clone karo"` / `"मेरी आवाज़ क्लोन करो"` / `"मेरी आवाज़ में बोलो"`
   - Titli speaks a short cue, waits for playback to drain (preventing speaker echo), opens a live **12-second countdown & mic meter** in the floating HUD while bypassing VAD pauses, uploads the denoised WAV to Sarvam (`POST /voices/create`), hot-activates `sarvam_clone`, and **immediately greets you back in your newly cloned voice**.
2. **Or Record / Drop Audio Manually:** Right-click the butterfly tray icon -> **Clone a Voice (Mic / Audio)...** to record a 12-second sample, or **drag-and-drop a `.wav` / `.mp3` / `.m4a` / `.ogg` / `.flac`** onto Titli.
3. **Sync Across Sessions:** Use Tray -> **Sync Sarvam Cloned Voices** anytime to pull previously cloned voices from your Sarvam workspace into the Voice Profile menu.

```powershell
# Or clone & manage voices from the terminal CLI:
python scripts\demo_cli.py clone-voice sample_12s.wav --name "My Voice" --lang hi-IN
python scripts\demo_cli.py list-clones
python scripts\demo_cli.py speak --voice clone_my_voice --text "Namaste! Main aapki aawaz mein bol rahi hoon." --out cloned.wav
```

---

## Pan-Indian Language & Voice Matrix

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
| *Gender* | **Male / Female Switch** | **All 11 TTS Languages** | **Conversational** | `sarvam_female` (Ritu/Simran), `sarvam_male` (Shubh/Rohan) |
| *Custom* | **Your Cloned Voice** | **Instant Clone** | **12 Languages** | `voices/clone_<slug>/voice.yaml` (`engine: sarvam_clone`) |

> **+ 12 Additional STT Languages via Saaras v4 (`language_code: "unknown"`, `mode: "codemix"`):** Assamese (`as-IN`), Urdu (`ur-IN`), Nepali (`ne-IN`), Konkani (`kok-IN`), Kashmiri (`ks-IN`), Sindhi (`sd-IN`), Sanskrit (`sa-IN`), Santali (`sat-IN`), Manipuri (`mni-IN`), Bodo (`brx-IN`), Maithili (`mai-IN`), and Dogri (`doi-IN`).

---

## 2-Minute Live Hackathon Demo Script

1. **`0:00 – 0:20` · Code-Mixed Hinglish Turn** *(Saaras v4 + Sarvam 105B Conversations + Bulbul v4 Flash)*
   Press `Alt+Space` -> say *"Hey Titli, kal subah ka ek short workout plan bana do, ekdum energetic tone mein."* Watch the `हिन्दी (hi-IN)` badge light up and the butterfly flutter at 60 fps as 24 kHz audio streams back.
2. **`0:20 – 0:45` · Hands-Free 12-Second Instant Voice Clone** *(Sarvam Instant Voice Cloning)*
   Without touching the mouse, say *"Clone my voice as Manish"* (or *"Meri aawaz clone karo"*) -> wait for Titli's spoken cue -> speak naturally for 12 seconds as the HUD countdown runs -> Titli hot-activates your voice and greets you back in your own cloned voice with zero restart.
3. **`0:45 – 1:05` · Mid-Conversation Language Switch + Full-Duplex Barge-In**
   Speak in Tamil (*"இப்போது இதை சுருக்கமாக தமிழில் சொல்லுங்கள்"*), then interrupt Titli mid-sentence (*"Wait, bas teen points mein batao!"*) to showcase instant `BargeInDetector` -> `audio_clear` + run cancellation.
4. **`1:05 – 1:35` · Drag-and-Drop Indian Document Explaining** *(Sarvam Vision + Mayura Translate)*
   Drop an Indian GST bill, prescription, or regional PDF onto the butterfly -> **Sarvam Vision** parses it and Titli explains the key numbers out loud in your spoken language.
5. **`1:35 – 2:00` · Voice-Gated OS Approval** *(Hermes Agent + Sarvam Prism `/v2/systemone`)*
   Switch Tray -> **Hermes OS Agent** -> trigger a desktop tool -> approve naturally in Hinglish (*"Haan bhai, chala de"*). **Sarvam Prism** scores the intent with **0 output tokens** and resolves the command live.

---

## Architecture

Titli runs as two lightweight loopback processes — a **Zero-GPU FastAPI Voice Hub** (`127.0.0.1:8085`) and a **Transparent Electron 35 + WebGL2 Overlay** — communicating over a full-duplex WebSocket (`/ws/voice`):

| Stage | Component | What Happens |
| :--- | :--- | :--- |
| **1. Capture & Wake** | Electron AudioWorklet + `UtteranceVAD` / `BargeInDetector` | Auto-selects Microphone Array -> streams `16 kHz s16le` PCM frames; detects speech endpoints, adaptive echo-guarded barge-in (preserving leading syllables), and hands-free 12s voice-clone capture |
| **2. Understand & Gate** | **Saaras v4** + **Sarvam Prism (`/v2/systemone`)** | Transcribes 22 Indian languages (`codemix`) with auto `language_code` -> updates live native-script HUD badge; handles hands-free clone & male/female voice switches; Prism classifies multilingual approvals/dismissals with 0 output tokens |
| **3. Think & Act** | **Sarvam 105B Conversations** *(or **Hermes OS Agent**)* + **Sarvam Vision** + **Mayura** | Streams SSE tokens and executes native tools (live web search & weather, local file discovery/reading, Sarvam Vision OCR, Mayura translation, mid-turn voice switching, or voice-approved OS commands via Hermes) |
| **4. Speak & Animate** | `ClauseChunker` -> **Bulbul v4 Flash** *(or **Instant Voice Clone**)* -> WebGL2 Butterfly | Chunks clauses (including Indic `।`), streams `24 kHz linear16` PCM over a persistent turn-level WS (120s AudioWorklet ring buffer), drives 60 fps FFT wingbeat flutter, and sends anti-echo `audio_playback_done` |

> Full plug-and-play module contracts, wire schemas, and state machines live in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

<details>
<summary><b>Interactive Terminal CLI Reference (<code>scripts/demo_cli.py</code>)</b></summary>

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
<summary><b>Repository Layout</b></summary>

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
│   │   ├── agent/sarvam_chat/         # Standalone Sarvam 105B + Web Search, Weather, Files, Vision & Translate
│   │   ├── agent/hermes_runs/         # Hermes Agent /v1/runs SSE + /approval bridge
│   │   └── wake/{none,openwakeword}/  # Zero-overhead default + optional CPU wake word
│   └── tests/                         # Offline pytest unit & integration tests
├── voices/                            # 9 built-in Indian profiles (incl. female/male) + titli_clone_template
├── overlay/                           # Electron 35 + React 19 + WebGL2 Titli HUD + 12s Clone Card
└── hermes-plugin/hermes_sarvam_voice/ # Zero-dependency stdlib Hermes TTS & Sarvam plugin
```

</details>

---

## Security & Privacy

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
