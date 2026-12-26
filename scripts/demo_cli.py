#!/usr/bin/env python3
"""Interactive terminal client for Titli (तितली) — Sarvam AI Pan-Indian Voice Hub.

Supports:
  - Full-duplex text chat over ws://127.0.0.1:8085/ws/voice (interactive REPL or --text)
  - Instant Voice Cloning: clone-voice, list-clones, sync-clones, delete-clone
  - Translation via POST /v1/sarvam/translate (Mayura / Sarvam Translate)
  - Document parsing via POST /v1/sarvam/doc-parse (Sarvam Vision)
  - Speech synthesis to WAV via POST /v1/audio/speech (Bulbul v4 Flash / v3 or cloned voices)
  - Hub & Sarvam status inspection via GET /health and GET /v1/sarvam/status
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import httpx
import websockets

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = REPO_ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _is_placeholder(val: str | None) -> bool:
    if not val:
        return True
    s = val.strip().lower()
    if not s:
        return True
    return s.startswith("your_") or s.endswith("_here") or s in {"changeme", "placeholder"}


def _resolve_hub_token(cli_token: str | None) -> str:
    """Resolve VOICE_HUB_API_KEY from CLI flag, env, or .env (ignoring placeholders)."""
    if cli_token and not _is_placeholder(cli_token):
        return cli_token.strip()
    env_tok = os.environ.get("VOICE_HUB_API_KEY", "").strip()
    if env_tok and not _is_placeholder(env_tok):
        return env_tok
    dotenv_path = REPO_ROOT / ".env"
    if dotenv_path.is_file():
        for raw_line in dotenv_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "VOICE_HUB_API_KEY":
                candidate = v.strip().strip('"').strip("'")
                if not _is_placeholder(candidate):
                    return candidate
                break
    return ""


def _derive_ws_url(http_url: str, explicit_ws: str | None = None) -> str:
    if explicit_ws:
        return explicit_ws
    parsed = urlparse(http_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    netloc = parsed.netloc or "127.0.0.1:8085"
    return f"{scheme}://{netloc}/ws/voice"


def _auth_headers(token: str) -> dict[str, str]:
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _ws_subprotocols(token: str) -> list[str]:
    if not token:
        return ["hermes-voice-v1"]
    return ["hermes-voice-v1", f"hermes-token.{token}"]


def _guess_audio_mime(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".webm": "audio/webm",
    }.get(ext, "application/octet-stream")


def _write_pcm_wav(path: Path, pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


async def cmd_status(base_url: str, token: str) -> int:
    async with httpx.AsyncClient(base_url=base_url, headers=_auth_headers(token), timeout=10.0) as client:
        health = (await client.get("/health")).json()
        sarvam = (await client.get("/v1/sarvam/status")).json()
        voices = (await client.get("/v1/voices")).json()
        langs = (await client.get("/v1/languages")).json()

    print("=== Titli (तितली) Voice Hub Status ===")
    print(f"  Hub URL           : {base_url}")
    print(f"  Healthy           : {health.get('ok')}")
    print(f"  Active Voice      : {health.get('active_voice')}")
    print(f"  Active STT / TTS  : {health.get('active_stt')} / {health.get('active_tts', 'sarvam_bulbul')}")
    print(f"  Active Agent      : {health.get('active_agent')}")
    print(
        f"  Sarvam Configured : {sarvam.get('sarvam_configured', health.get('sarvam_configured'))} "
        f"({sarvam.get('key_status', 'unknown')})"
    )
    if sarvam.get("models"):
        print(f"  Sarvam Models     : {json.dumps(sarvam['models'])}")
    if sarvam.get("message"):
        print(f"  Status Note       : {sarvam['message']}")
    vlist = voices.get("voices") or []
    print(f"  Voices ({len(vlist)})       : {', '.join(v.get('id', '') for v in vlist)}")
    llist = langs.get("languages") if isinstance(langs, dict) else langs
    if isinstance(llist, list):
        print(
            f"  Languages Catalog : {len(llist)} entries "
            f"({langs.get('tts_count', 11)} TTS / {langs.get('stt_count', 23)} STT)"
        )
    return 0


async def cmd_clone_voice(
    base_url: str,
    token: str,
    audio_path: Path,
    name: str,
    language: str = "hi-IN",
    remove_background_noise: bool = True,
    activate: bool = True,
) -> int:
    if not audio_path.is_file():
        print(f"[ERROR] Audio file not found: {audio_path}")
        return 1
    mime = _guess_audio_mime(audio_path)
    async with httpx.AsyncClient(base_url=base_url, headers=_auth_headers(token), timeout=120.0) as client:
        with audio_path.open("rb") as fh:
            resp = await client.post(
                "/v1/sarvam/voices/clone",
                files={"file": (audio_path.name, fh, mime)},
                data={
                    "name": name,
                    "language": language,
                    "remove_background_noise": "true" if remove_background_noise else "false",
                    "activate": "true" if activate else "false",
                },
            )
        if resp.status_code >= 400:
            print(f"[ERROR {resp.status_code}] {resp.text}")
            return 1
        data = resp.json()

    print("=== Sarvam Instant Voice Cloning — Created ===")
    print(f"  Profile ID       : {data.get('profile_id')}")
    print(f"  Sarvam Voice ID  : {data.get('voice_id')}")
    print(f"  Display Name     : {data.get('display_name')}")
    print(f"  Language         : {data.get('language')}")
    print(f"  Denoised         : {data.get('background_noise_removed')}")
    print(f"  Active Voice     : {data.get('active_voice')}")
    if data.get("reference_text"):
        print(f"  Reference Text   : {data['reference_text']}")
    return 0


async def cmd_list_clones(base_url: str, token: str) -> int:
    async with httpx.AsyncClient(base_url=base_url, headers=_auth_headers(token), timeout=30.0) as client:
        resp = await client.get("/v1/sarvam/voices/clones")
        if resp.status_code >= 400:
            print(f"[ERROR {resp.status_code}] {resp.text}")
            return 1
        data = resp.json()

    remote = data.get("remote_voices") or data.get("voices") or []
    local = data.get("local_profiles") or data.get("local_clones") or []
    print("=== Sarvam Instant Voice Clones ===")
    print(f"  Remote Saved Voices ({len(remote)}):")
    for v in remote:
        if isinstance(v, dict):
            vid = v.get("voice_id") or v.get("id") or ""
            vname = v.get("name") or v.get("display_name") or vid
            vlang = v.get("language") or v.get("language_code") or "-"
            print(f"    - {vname} | voice_id={vid} | lang={vlang}")
        else:
            print(f"    - {v}")
    if local:
        print(f"  Local Cloned Profiles ({len(local)}):")
        for lp in local:
            if isinstance(lp, dict):
                print(
                    f"    - {lp.get('id')} | {lp.get('display_name')} | "
                    f"lang={lp.get('language')} | engine={lp.get('engine')}"
                )
    return 0


async def cmd_sync_clones(base_url: str, token: str) -> int:
    async with httpx.AsyncClient(base_url=base_url, headers=_auth_headers(token), timeout=30.0) as client:
        resp = await client.post("/v1/sarvam/voices/sync")
        if resp.status_code >= 400:
            print(f"[ERROR {resp.status_code}] {resp.text}")
            return 1
        data = resp.json()

    print(
        f"[OK] Synced Sarvam cloned voices: synced={data.get('synced', 0)} "
        f"total={data.get('total', 0)}"
    )
    return 0


async def cmd_delete_clone(base_url: str, token: str, voice_id: str) -> int:
    encoded = quote(voice_id, safe="")
    async with httpx.AsyncClient(base_url=base_url, headers=_auth_headers(token), timeout=30.0) as client:
        resp = await client.delete(f"/v1/sarvam/voices/clones/{encoded}")
        if resp.status_code >= 400:
            print(f"[ERROR {resp.status_code}] {resp.text}")
            return 1
        data = resp.json()

    print(
        f"[OK] Deleted cloned voice '{data.get('deleted_voice_id', voice_id)}'. "
        f"Active voice is now: {data.get('active_voice')}"
    )
    return 0


async def cmd_translate(
    base_url: str,
    token: str,
    text: str,
    target_language: str,
    source_language: str = "auto",
    mode: str = "modern-colloquial",
    model: str | None = None,
) -> int:
    payload: dict[str, Any] = {
        "text": text,
        "input": text,
        "source_language_code": source_language,
        "target_language_code": target_language,
        "mode": mode,
    }
    if model:
        payload["model"] = model
    async with httpx.AsyncClient(base_url=base_url, headers=_auth_headers(token), timeout=30.0) as client:
        resp = await client.post("/v1/sarvam/translate", json=payload)
        if resp.status_code >= 400:
            print(f"[ERROR {resp.status_code}] {resp.text}")
            return 1
        data = resp.json()
    translated = data.get("translated_text") or data.get("text") or json.dumps(data, ensure_ascii=False)
    src = data.get("source_language_code", source_language)
    print(f"[{src} -> {target_language}] {translated}")
    return 0


async def cmd_doc_parse(
    base_url: str,
    token: str,
    file_path: Path,
    language: str = "en-IN",
    output_format: str = "md",
) -> int:
    if not file_path.is_file():
        print(f"[ERROR] File not found: {file_path}")
        return 1
    mime = "application/pdf" if file_path.suffix.lower() == ".pdf" else "application/octet-stream"
    if file_path.suffix.lower() == ".png":
        mime = "image/png"
    elif file_path.suffix.lower() in {".jpg", ".jpeg"}:
        mime = "image/jpeg"

    async with httpx.AsyncClient(base_url=base_url, headers=_auth_headers(token), timeout=120.0) as client:
        with file_path.open("rb") as fh:
            resp = await client.post(
                "/v1/sarvam/doc-parse",
                files={"file": (file_path.name, fh, mime)},
                data={"language": language, "output_format": output_format},
            )
        if resp.status_code >= 400:
            print(f"[ERROR {resp.status_code}] {resp.text}")
            return 1
        data = resp.json()

    content = (
        data.get("markdown")
        or data.get("text")
        or data.get("content")
        or json.dumps(data, indent=2, ensure_ascii=False)
    )
    print(f"=== Sarvam Vision Output ({file_path.name}) ===")
    print(content)
    return 0


async def cmd_speak(
    base_url: str,
    token: str,
    text: str,
    out_path: Path,
    voice: str = "default",
    language: str | None = None,
    speed: float = 1.0,
    response_format: str = "wav",
) -> int:
    payload: dict[str, Any] = {
        "model": "bulbul:v4-flash",
        "input": text,
        "voice": voice,
        "response_format": response_format,
        "speed": speed,
    }
    if language:
        payload["language_code"] = language
    async with httpx.AsyncClient(base_url=base_url, headers=_auth_headers(token), timeout=60.0) as client:
        resp = await client.post("/v1/audio/speech", json=payload)
        if resp.status_code >= 400:
            print(f"[ERROR {resp.status_code}] {resp.text}")
            return 1
        audio_bytes = resp.content

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if response_format == "pcm":
        sample_rate = int(resp.headers.get("X-Audio-Sample-Rate", "24000"))
        _write_pcm_wav(out_path, audio_bytes, sample_rate=sample_rate)
    else:
        out_path.write_bytes(audio_bytes)
    print(f"[OK] Saved {len(audio_bytes):,} bytes to {out_path}")
    return 0


async def _run_single_ws_turn(
    ws: Any,
    user_text: str,
    save_audio: Path | None = None,
    language_code: str | None = None,
) -> None:
    payload: dict[str, Any] = {"type": "text_input", "text": user_text}
    if language_code:
        payload["language_code"] = language_code
    await ws.send(json.dumps(payload))

    pcm_chunks: list[bytes] = []
    sample_rate = 24000
    channels = 1
    printed_prefix = False
    last_assistant_text = ""
    turn_id = ""
    turn_started = False
    got_audio_start = False

    while True:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=90.0)
        except asyncio.TimeoutError:
            print("\n[timeout waiting for Titli Voice Hub response]")
            break

        if isinstance(raw, (bytes, bytearray)):
            pcm_chunks.append(bytes(raw))
            continue

        msg = json.loads(raw)
        mtype = msg.get("type", "")

        if mtype == "language_detected":
            lang = msg.get("language") or msg.get("language_code")
            native = msg.get("native_name") or ""
            label = f"{native} ({lang})" if native else str(lang)
            print(f"[language] {label}")
        elif mtype == "state":
            st = msg.get("state")
            if st in ("thinking", "speaking"):
                turn_started = True
            elif st == "tool_running":
                turn_started = True
                tool = msg.get("tool") or "tool"
                print(f"\n[tool] Running {tool}...")
            elif st in ("listening", "sleeping") and (turn_started or printed_prefix or got_audio_start):
                if printed_prefix:
                    print()
                break
        elif mtype == "transcript":
            role = msg.get("role")
            text = msg.get("text", "")
            final = bool(msg.get("final", False))
            if role == "assistant":
                turn_started = True
                if not printed_prefix:
                    print("Titli: ", end="", flush=True)
                    printed_prefix = True
                # routes_ws emits cumulative assistant text; print only the newly arrived suffix
                if text.startswith(last_assistant_text):
                    delta = text[len(last_assistant_text) :]
                    if delta:
                        print(delta, end="", flush=True)
                    last_assistant_text = text
                else:
                    print(f"\rTitli: {text}", end="", flush=True)
                    last_assistant_text = text
                if final:
                    print()
                    printed_prefix = False
        elif mtype == "audio_start":
            turn_started = True
            got_audio_start = True
            turn_id = str(msg.get("turn_id") or "")
            sample_rate = int(msg.get("sample_rate") or 24000)
            channels = int(msg.get("channels") or 1)
            pcm_chunks.clear()
        elif mtype == "audio_end":
            end_turn = str(msg.get("turn_id") or turn_id)
            await ws.send(json.dumps({"type": "audio_playback_done", "turn_id": end_turn}))
            if save_audio and pcm_chunks:
                pcm_all = b"".join(pcm_chunks)
                _write_pcm_wav(save_audio, pcm_all, sample_rate=sample_rate, channels=channels)
                dur = len(pcm_all) / (sample_rate * channels * 2)
                print(f"[audio] Saved {len(pcm_all):,} PCM bytes ({dur:.2f}s @ {sample_rate}Hz) -> {save_audio}")
        elif mtype == "approval_request":
            turn_started = True
            cmd = msg.get("command") or msg.get("description") or "(tool action)"
            print(f"\n[approval required] {cmd}")
            choice = await asyncio.to_thread(input, "Approve? [once/session/deny]: ")
            choice = choice.strip().lower() or "deny"
            if choice not in ("once", "session", "always", "deny"):
                choice = "deny"
            await ws.send(
                json.dumps(
                    {
                        "type": "approval",
                        "choice": choice,
                        "run_id": msg.get("run_id"),
                        "approval_id": msg.get("approval_id"),
                    }
                )
            )
        elif mtype == "metrics":
            print(
                f"[metrics] llm_ttft={msg.get('llm_ttft_ms')}ms "
                f"tts_ttfa={msg.get('tts_ttfa_ms')}ms "
                f"total_ttfa={msg.get('total_ttfa_ms')}ms"
            )
        elif mtype == "error":
            if printed_prefix:
                print()
                printed_prefix = False
            print(f"[server error] {msg.get('message') or msg.get('error') or msg}")
            break


async def cmd_chat(
    base_url: str,
    ws_url: str,
    token: str,
    single_text: str | None = None,
    language: str | None = None,
    voice: str | None = None,
    agent: str | None = None,
    save_audio: Path | None = None,
) -> int:
    subprotocols = _ws_subprotocols(token)
    try:
        ws_ctx = websockets.connect(ws_url, subprotocols=subprotocols, max_size=None)
    except TypeError:
        ws_ctx = websockets.connect(ws_url, max_size=None)

    async with ws_ctx as ws:
        # Read initial ready frame
        ready_raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
        ready = json.loads(ready_raw) if isinstance(ready_raw, str) else {}
        print(
            f"[Titli connected] {ws_url} | voice={ready.get('active_voice')} "
            f"| agent={ready.get('active_agent')} "
            f"| lang={ready.get('active_language', 'unknown')} "
            f"| sarvam_configured={ready.get('sarvam_configured')}"
        )
        if ready.get("sarvam_configured") is False:
            print("[notice] SARVAM_API_KEY is still a placeholder in .env — live LLM/TTS turns will report a setup error.")

        # Apply optional initial switches
        if language:
            await ws.send(json.dumps({"type": "set_language", "language": language}))
        if voice:
            await ws.send(json.dumps({"type": "set_voice", "voice": voice}))
        if agent:
            await ws.send(json.dumps({"type": "set_agent", "agent": agent}))
        # Ensure awake/listening
        await ws.send(json.dumps({"type": "wake"}))
        # Drain immediate acks briefly
        for _ in range(4):
            try:
                ack_raw = await asyncio.wait_for(ws.recv(), timeout=0.15)
                if isinstance(ack_raw, str):
                    ack = json.loads(ack_raw)
                    if ack.get("type") in ("language_changed", "voice_changed", "agent_changed"):
                        print(f"[config] {ack}")
            except asyncio.TimeoutError:
                break

        if single_text:
            await _run_single_ws_turn(ws, single_text, save_audio=save_audio, language_code=language)
            return 0

        print("Type a message for Titli (or /help for commands, /quit to exit).")
        turn_idx = 0
        while True:
            try:
                line = await asyncio.to_thread(input, "\nYou> ")
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            line = line.strip()
            if not line:
                continue
            if line in ("/quit", "/exit", "quit", "exit"):
                break
            if line == "/help":
                print(
                    "Commands:\n"
                    "  /lang <code|unknown>             Switch language (e.g. hi-IN, ta-IN, bn-IN, unknown)\n"
                    "  /voice <voice_id>                Switch Bulbul or cloned voice profile\n"
                    "  /agent <sarvam_chat|hermes_runs> Switch agent backend\n"
                    "  /clone <audio_path> <name> [lang] Clone a 10-15s voice via Sarvam Instant Voice Cloning\n"
                    "  /clones                          List saved Sarvam & local cloned voices\n"
                    "  /sync-clones                     Sync remote Sarvam cloned voices to local profiles\n"
                    "  /delete-clone <voice_id>         Delete a cloned voice from Sarvam & local profiles\n"
                    "  /translate <to> <text>           Call POST /v1/sarvam/translate\n"
                    "  /doc <file> [lang]               Call POST /v1/sarvam/doc-parse\n"
                    "  /speak <out.wav> <text>          Call POST /v1/audio/speech and save WAV\n"
                    "  /status                          Inspect Titli hub health & Sarvam status\n"
                    "  /new                             Start a fresh conversation session\n"
                    "  /quit                            Exit CLI"
                )
                continue
            if line.startswith("/lang "):
                code = line.split(None, 1)[1].strip()
                await ws.send(json.dumps({"type": "set_language", "language": code}))
                print(f"[sent] set_language -> {code}")
                continue
            if line.startswith("/voice "):
                vid = line.split(None, 1)[1].strip()
                await ws.send(json.dumps({"type": "set_voice", "voice": vid}))
                print(f"[sent] set_voice -> {vid}")
                continue
            if line.startswith("/agent "):
                ag = line.split(None, 1)[1].strip()
                await ws.send(json.dumps({"type": "set_agent", "agent": ag}))
                print(f"[sent] set_agent -> {ag}")
                continue
            if line == "/clones":
                await cmd_list_clones(base_url, token)
                continue
            if line == "/sync-clones":
                await cmd_sync_clones(base_url, token)
                await ws.send(json.dumps({"type": "reload_voices"}))
                continue
            if line.startswith("/clone "):
                parts = line.split(None, 3)
                if len(parts) < 3:
                    print("Usage: /clone <audio_path> <name> [language]")
                else:
                    lang_arg = parts[3].strip() if len(parts) >= 4 else "hi-IN"
                    await cmd_clone_voice(base_url, token, Path(parts[1]), name=parts[2], language=lang_arg)
                    await ws.send(json.dumps({"type": "reload_voices"}))
                continue
            if line.startswith("/delete-clone "):
                vid = line.split(None, 1)[1].strip()
                await cmd_delete_clone(base_url, token, vid)
                await ws.send(json.dumps({"type": "reload_voices"}))
                continue
            if line == "/new":
                await ws.send(json.dumps({"type": "new_session"}))
                print("[sent] new_session")
                continue
            if line == "/status":
                await cmd_status(base_url, token)
                continue
            if line.startswith("/translate "):
                parts = line.split(None, 2)
                if len(parts) < 3:
                    print("Usage: /translate <target_lang> <text>")
                else:
                    await cmd_translate(base_url, token, text=parts[2], target_language=parts[1])
                continue
            if line.startswith("/doc "):
                parts = line.split(None, 2)
                if len(parts) < 2:
                    print("Usage: /doc <file_path> [language]")
                else:
                    lang_arg = parts[2].strip() if len(parts) >= 3 else "en-IN"
                    await cmd_doc_parse(base_url, token, Path(parts[1]), language=lang_arg)
                continue
            if line.startswith("/speak "):
                parts = line.split(None, 2)
                if len(parts) < 3:
                    print("Usage: /speak <out.wav> <text>")
                else:
                    await cmd_speak(base_url, token, text=parts[2], out_path=Path(parts[1]))
                continue

            turn_idx += 1
            out_wav = None
            if save_audio:
                out_wav = save_audio.with_stem(f"{save_audio.stem}_{turn_idx}")
            await _run_single_ws_turn(ws, line, save_audio=out_wav)

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive & CLI test client for Titli (तितली) — Sarvam AI Voice Hub."
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("HERMES_SARVAM_URL", "http://127.0.0.1:8085"),
        help="Titli Voice Hub HTTP base URL (default: http://127.0.0.1:8085)",
    )
    parser.add_argument(
        "--ws-url",
        default=None,
        help="Override WebSocket URL (default: derived from --url as /ws/voice)",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="VOICE_HUB_API_KEY (default: reads env or .env, ignoring placeholders)",
    )

    sub = parser.add_subparsers(dest="command")

    p_chat = sub.add_parser("chat", help="Interactive or single-shot WS voice/text chat")
    p_chat.add_argument("--text", default=None, help="Send a single text turn and exit")
    p_chat.add_argument("--language", default=None, help="Set initial BCP-47 language (e.g. hi-IN, ta-IN, unknown)")
    p_chat.add_argument("--voice", default=None, help="Set active voice profile ID (Bulbul or cloned)")
    p_chat.add_argument("--agent", choices=["sarvam_chat", "hermes_runs"], default=None, help="Switch agent backend")
    p_chat.add_argument("--save-audio", type=Path, default=None, help="Save streamed 24kHz PCM to WAV")

    p_clone = sub.add_parser("clone-voice", help="Clone a voice from a 10-15s audio clip via Sarvam Instant Voice Cloning")
    p_clone.add_argument("audio_path", type=Path, help="Path to 10-15s audio clip (.wav, .mp3, .m4a, .ogg, .flac)")
    p_clone.add_argument("--name", required=True, help="Display name for the cloned voice")
    p_clone.add_argument("--lang", default="hi-IN", dest="language", help="Primary BCP-47 language (default: hi-IN)")
    p_clone.add_argument(
        "--no-denoise",
        action="store_true",
        help="Disable background noise removal during cloning",
    )
    p_clone.add_argument(
        "--no-activate",
        action="store_true",
        help="Create the cloned voice without switching active voice immediately",
    )

    sub.add_parser("list-clones", help="List saved Sarvam cloned voices & local cloned profiles")
    sub.add_parser("sync-clones", help="Sync saved Sarvam cloned voices into local voices/clone_* profiles")

    p_del = sub.add_parser("delete-clone", help="Delete a cloned voice from Sarvam & local profiles")
    p_del.add_argument("voice_id", help="Sarvam cloned voice_id to delete")

    p_tr = sub.add_parser("translate", help="Translate text via /v1/sarvam/translate (Mayura / Sarvam Translate)")
    p_tr.add_argument("--text", required=True, help="Input text to translate")
    p_tr.add_argument("--to", required=True, dest="target", help="Target BCP-47 language (e.g. hi-IN, ta-IN)")
    p_tr.add_argument("--from", default="auto", dest="source", help="Source language code (default: auto)")
    p_tr.add_argument("--mode", default="modern-colloquial", help="Translation style mode")
    p_tr.add_argument("--model", default=None, help="Optional explicit translate model (omit for auto fallback)")

    p_doc = sub.add_parser("doc-parse", help="Parse PDF/image via /v1/sarvam/doc-parse (Sarvam Vision)")
    p_doc.add_argument("--file", required=True, type=Path, help="Path to PDF, PNG, or JPG file")
    p_doc.add_argument("--lang", default="en-IN", help="Document language code (default: en-IN)")
    p_doc.add_argument("--format", default="md", dest="output_format", help="Output format (default: md)")

    p_spk = sub.add_parser("speak", help="Synthesize speech via /v1/audio/speech and save WAV")
    p_spk.add_argument("--text", required=True, help="Text to synthesize")
    p_spk.add_argument("--out", type=Path, default=Path("titli_speech.wav"), help="Output WAV path")
    p_spk.add_argument("--voice", default="default", help="Voice profile ID or alias (Bulbul or cloned)")
    p_spk.add_argument("--language", default=None, help="Optional BCP-47 language override")
    p_spk.add_argument("--speed", type=float, default=1.0, help="Speech pace multiplier")
    p_spk.add_argument("--format", default="wav", dest="response_format", choices=["wav", "pcm", "mp3", "opus"])

    sub.add_parser("status", help="Show Titli Voice Hub health, voices, languages, and Sarvam key status")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    base_url = args.url.rstrip("/")
    ws_url = _derive_ws_url(base_url, args.ws_url)
    token = _resolve_hub_token(args.token)

    try:
        if args.command == "status":
            return asyncio.run(cmd_status(base_url, token))
        if args.command == "clone-voice":
            return asyncio.run(
                cmd_clone_voice(
                    base_url,
                    token,
                    audio_path=args.audio_path,
                    name=args.name,
                    language=args.language,
                    remove_background_noise=not args.no_denoise,
                    activate=not args.no_activate,
                )
            )
        if args.command == "list-clones":
            return asyncio.run(cmd_list_clones(base_url, token))
        if args.command == "sync-clones":
            return asyncio.run(cmd_sync_clones(base_url, token))
        if args.command == "delete-clone":
            return asyncio.run(cmd_delete_clone(base_url, token, voice_id=args.voice_id))
        if args.command == "translate":
            return asyncio.run(
                cmd_translate(
                    base_url,
                    token,
                    text=args.text,
                    target_language=args.target,
                    source_language=args.source,
                    mode=args.mode,
                    model=args.model,
                )
            )
        if args.command == "doc-parse":
            return asyncio.run(
                cmd_doc_parse(
                    base_url,
                    token,
                    file_path=args.file,
                    language=args.lang,
                    output_format=args.output_format,
                )
            )
        if args.command == "speak":
            return asyncio.run(
                cmd_speak(
                    base_url,
                    token,
                    text=args.text,
                    out_path=args.out,
                    voice=args.voice,
                    language=args.language,
                    speed=args.speed,
                    response_format=args.response_format,
                )
            )
        # Default: interactive chat
        return asyncio.run(
            cmd_chat(
                base_url,
                ws_url,
                token,
                single_text=getattr(args, "text", None),
                language=getattr(args, "language", None),
                voice=getattr(args, "voice", None),
                agent=getattr(args, "agent", None),
                save_audio=getattr(args, "save_audio", None),
            )
        )
    except (httpx.ConnectError, OSError) as exc:
        print(f"[ERROR] Could not reach Titli Voice Hub at {base_url}: {exc}")
        print("        Start the server first with: .\\launch.ps1 -ServerOnly")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
