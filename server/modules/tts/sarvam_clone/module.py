"""Sarvam AI Instant Voice Cloning Text-to-Speech (TTS) module & voice management helpers.

Transport cascade (zero-GPU, pure Python):
1. Primary: WebSocket streaming (``wss://api.sarvam.ai/voices/clone/ws?send_completion_event=true``)
   sending ``config`` (mutually exclusive ``voice_id`` OR ``ref_audio``, ``linear16``,
   ``speech_sample_rate: 24000``, omitting ``language_code`` when ``"unknown"``)
   -> ``text`` -> ``flush``, decoding incoming base64 PCM into even 4096-byte frames
   with immediate ``cancel: asyncio.Event`` barge-in abort.
2. Fallback 1: HTTP Streaming (``POST https://api.sarvam.ai/voices/clone/stream``)
   with ``output_audio_codec="linear16"`` and ``speech_sample_rate=24000``.
3. Fallback 2: REST (``POST https://api.sarvam.ai/voices/clone``) returning JSON
   ``{"audio": "<base64 WAV>"}`` decoded in-memory via stdlib ``wave`` (+ NumPy resample).

Also exports reusable async CRUD helpers for ``routes_sarvam.py``:
- ``list_cloned_voices``   -> ``GET https://api.sarvam.ai/voices?limit=50``
- ``create_cloned_voice``  -> ``POST https://api.sarvam.ai/voices/create``
- ``delete_cloned_voice``  -> ``DELETE https://api.sarvam.ai/voices/delete/{voice_id}``
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import logging
import mimetypes
import os
import urllib.parse
import wave
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

import httpx
import numpy as np
import websockets

from hermes_sarvam.config import (
    SARVAM_TTS_LANGUAGE_CODES,
    is_placeholder_key,
    normalize_language_code,
)
from hermes_sarvam.interfaces.tts import TTSModule, VoiceProfile

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.sarvam.ai"
DEFAULT_WS_URL = "wss://api.sarvam.ai/voices/clone/ws"
FRAME_BYTES = 4096  # 2048 int16 samples @ 24 kHz (~85.3 ms), always even
ALLOWED_CLONE_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".aac", ".opus"}
)


def _resolve_api_key(config: dict[str, Any]) -> str:
    if "api_key" in config and config["api_key"] is not None:
        raw = str(config["api_key"]).strip()
        if not (raw.startswith("${") and raw.endswith("}")):
            return raw
    return str(os.environ.get("SARVAM_API_KEY") or "").strip()


def _ws_header_kwarg(connect_fn: Any) -> str:
    """Return ``additional_headers`` for websockets >= 14, else ``extra_headers``."""
    try:
        params = inspect.signature(connect_fn).parameters
        if "additional_headers" in params:
            return "additional_headers"
        if "extra_headers" in params:
            return "extra_headers"
    except (TypeError, ValueError):
        pass
    return "additional_headers"


def wav_bytes_to_pcm_int16(wav_bytes: bytes, target_sample_rate: int = 24000) -> bytes:
    """Decode WAV bytes via stdlib ``wave`` into mono int16 LE PCM at ``target_sample_rate``."""
    if not wav_bytes:
        return b""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if not frames:
        return b""

    if sampwidth == 2:
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    elif sampwidth == 1:
        samples = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) * 256.0
    elif sampwidth == 4:
        samples = (np.frombuffer(frames, dtype="<i4").astype(np.float32)) / 65536.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        usable = (len(samples) // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)

    if sr != target_sample_rate and len(samples) > 1:
        target_len = max(1, int(round(len(samples) * (target_sample_rate / float(sr)))))
        src_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        dst_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        samples = np.interp(dst_x, src_x, samples)

    clipped = np.clip(np.rint(samples), -32768.0, 32767.0).astype("<i2")
    return clipped.tobytes()


def _strip_wav_header_if_present(raw: bytes, target_sample_rate: int = 24000) -> bytes:
    """Strip RIFF/WAVE header if a stream or WS chunk wraps WAV bytes."""
    if len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            return wav_bytes_to_pcm_int16(raw, target_sample_rate=target_sample_rate)
        except Exception:
            data_idx = raw.find(b"data")
            if data_idx != -1 and data_idx + 8 <= len(raw):
                return raw[data_idx + 8 :]
    return raw


def _drain_even_frames(
    buf: bytearray,
    frame_bytes: int = FRAME_BYTES,
    *,
    flush: bool = False,
) -> Iterator[bytes]:
    """Slice ``buf`` into exact even-byte PCM frames of ``frame_bytes``."""
    step = frame_bytes - (frame_bytes % 2)
    while len(buf) >= step:
        yield bytes(buf[:step])
        del buf[:step]
    if flush and len(buf) >= 2:
        even_len = len(buf) - (len(buf) % 2)
        yield bytes(buf[:even_len])
        del buf[:even_len]


def _encode_ref_audio(ref_audio: str | bytes | Path) -> str:
    """Convert raw audio bytes, a local audio path, or a base64 string into base64."""
    if isinstance(ref_audio, (bytes, bytearray)):
        if not ref_audio:
            raise ValueError("ref_audio bytes must be non-empty")
        return base64.b64encode(bytes(ref_audio)).decode("ascii")

    if isinstance(ref_audio, Path):
        if not ref_audio.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {ref_audio}")
        return base64.b64encode(ref_audio.read_bytes()).decode("ascii")

    text = str(ref_audio).strip()
    if not text:
        raise ValueError("ref_audio must be non-empty")

    # Strip data URI prefix if passed (e.g. data:audio/wav;base64,...)
    if text.startswith("data:") and ";base64," in text:
        text = text.split(";base64,", 1)[1].strip()
        return text

    # Check if text looks like a local file path
    looks_like_path = (
        len(text) <= 512
        and ("\n" not in text)
        and (
            Path(text).suffix.lower() in ALLOWED_CLONE_AUDIO_EXTENSIONS
            or os.sep in text
            or "/" in text
        )
    )
    if looks_like_path:
        p = Path(text).expanduser()
        if p.is_file():
            return base64.b64encode(p.read_bytes()).decode("ascii")
        if p.suffix.lower() in ALLOWED_CLONE_AUDIO_EXTENSIONS:
            raise FileNotFoundError(f"Reference audio file not found: {p}")

    # Assume already base64-encoded audio
    return text


# ---------------------------------------------------------------------------
# Standalone Sarvam Instant Voice Cloning CRUD Helpers (shared with routes_sarvam)
# ---------------------------------------------------------------------------


async def list_cloned_voices(
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    limit: int = 50,
    timeout_s: float = 30.0,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Fetch saved cloned voices from ``GET https://api.sarvam.ai/voices``."""
    if is_placeholder_key(api_key):
        raise PermissionError(
            "SARVAM_API_KEY is not configured. Set SARVAM_API_KEY in .env to list cloned voices."
        )

    url = f"{base_url.rstrip('/')}/voices"
    headers = {"api-subscription-key": api_key}
    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await http_client.get(url, headers=headers, params={"limit": max(1, int(limit))})
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"Sarvam Voice Cloning auth failed (HTTP {resp.status_code}). Verify SARVAM_API_KEY."
            )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Sarvam list voices failed (HTTP {resp.status_code}): {(resp.text or '')[:300]}"
            )

        payload = resp.json()
        if isinstance(payload.get("data"), list):
            voices = payload["data"]
            total = int(payload.get("total", len(voices)))
        else:
            inner = payload.get("data") if isinstance(payload.get("data"), dict) else payload
            voices = inner.get("voices") if isinstance(inner.get("voices"), list) else []
            total = int(inner.get("total", len(voices)))
        return {
            "voices": voices,
            "total": total,
            "raw": payload,
        }
    finally:
        if owns_client:
            await http_client.aclose()


async def create_cloned_voice(
    *,
    raw_bytes: bytes,
    filename: str,
    name: str,
    language: str = "hi-IN",
    remove_background_noise: bool = True,
    content_type: str | None = None,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout_s: float = 60.0,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Create a saved cloned voice via ``POST https://api.sarvam.ai/voices/create``."""
    if is_placeholder_key(api_key):
        raise PermissionError(
            "SARVAM_API_KEY is not configured. Set SARVAM_API_KEY in .env to clone a voice."
        )
    if not raw_bytes:
        raise ValueError("Uploaded audio clip is empty")
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Voice name must be non-empty")

    safe_filename = (filename or "voice_sample.wav").strip() or "voice_sample.wav"
    ext = Path(safe_filename).suffix.lower()
    if ext and ext not in ALLOWED_CLONE_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio extension {ext!r}. Allowed: {sorted(ALLOWED_CLONE_AUDIO_EXTENSIONS)}"
        )

    norm_lang = normalize_language_code(language or "hi-IN")
    if norm_lang == "unknown" or norm_lang not in SARVAM_TTS_LANGUAGE_CODES:
        norm_lang = "hi-IN"

    if isinstance(remove_background_noise, str):
        remove_bg = remove_background_noise.strip().lower() not in ("false", "0", "no", "off", "")
    else:
        remove_bg = bool(remove_background_noise)

    mime = content_type or mimetypes.guess_type(safe_filename)[0] or "audio/wav"
    url = f"{base_url.rstrip('/')}/voices/create"
    headers = {"api-subscription-key": api_key}
    files = {"file": (safe_filename, raw_bytes, mime)}
    form_data = {
        "name": clean_name,
        "language": norm_lang,
        "remove_background_noise": "true" if remove_bg else "false",
    }

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await http_client.post(url, headers=headers, files=files, data=form_data)
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"Sarvam Voice Cloning auth failed (HTTP {resp.status_code}). Verify SARVAM_API_KEY."
            )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Sarvam create cloned voice failed (HTTP {resp.status_code}): {(resp.text or '')[:300]}"
            )

        payload = resp.json()
        # Handle both top-level and nested {"data": {...}} envelopes cleanly
        inner = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        voice_id = str(
            inner.get("voice_id")
            or payload.get("voice_id")
            or inner.get("id")
            or payload.get("id")
            or ""
        ).strip()
        if not voice_id:
            raise RuntimeError("Sarvam /voices/create response did not include a voice_id")

        ref_text = str(
            inner.get("reference_text") or payload.get("reference_text") or ""
        ).strip()
        bg_removed_raw = inner.get(
            "background_noise_removed",
            payload.get("background_noise_removed", remove_bg),
        )
        res_lang = normalize_language_code(
            str(inner.get("language") or payload.get("language") or norm_lang)
        )
        if res_lang == "unknown":
            res_lang = norm_lang

        return {
            "voice_id": voice_id,
            "name": str(inner.get("name") or payload.get("name") or clean_name).strip(),
            "language": res_lang,
            "reference_text": ref_text,
            "background_noise_removed": bool(bg_removed_raw),
            "raw": payload,
        }
    finally:
        if owns_client:
            await http_client.aclose()


async def delete_cloned_voice(
    voice_id: str,
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout_s: float = 30.0,
    client: httpx.AsyncClient | None = None,
) -> bool:
    """Delete a saved cloned voice via ``DELETE https://api.sarvam.ai/voices/delete/{voice_id}``."""
    if is_placeholder_key(api_key):
        raise PermissionError(
            "SARVAM_API_KEY is not configured. Set SARVAM_API_KEY in .env to delete cloned voices."
        )
    vid = (voice_id or "").strip()
    if not vid:
        raise ValueError("voice_id must be non-empty")

    safe_vid = urllib.parse.quote(vid, safe="")
    url = f"{base_url.rstrip('/')}/voices/delete/{safe_vid}"
    headers = {"api-subscription-key": api_key}
    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await http_client.delete(url, headers=headers)
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"Sarvam Voice Cloning auth failed (HTTP {resp.status_code}). Verify SARVAM_API_KEY."
            )
        if resp.status_code in (200, 202, 204):
            return True
        raise RuntimeError(
            f"Sarvam delete cloned voice failed (HTTP {resp.status_code}): {(resp.text or '')[:300]}"
        )
    finally:
        if owns_client:
            await http_client.aclose()


# ---------------------------------------------------------------------------
# Pluggable TTSModule for Sarvam Instant Voice Cloning
# ---------------------------------------------------------------------------


class SarvamCloneTTSModule(TTSModule):
    """Zero-GPU Sarvam AI Instant Voice Cloning streaming TTS engine."""

    name = "sarvam_clone"
    sample_rate = 24000
    channels = 1
    sample_width = 2

    def __init__(self) -> None:
        self._base_url: str = DEFAULT_BASE_URL
        self._ws_url: str = DEFAULT_WS_URL
        self._api_key: str = ""
        self._transport: str = "ws"  # "ws" | "http_stream" | "rest"
        self._fallback_http_stream: bool = True
        self._fallback_rest: bool = True
        self._timeout_s: float = 30.0
        self._frame_bytes: int = FRAME_BYTES
        self._voices: dict[str, VoiceProfile] = {}
        self._client: httpx.AsyncClient | None = None

    def is_ready(self) -> bool:
        return self._client is not None and not is_placeholder_key(self._api_key)

    def list_voices(self) -> list[VoiceProfile]:
        return list(self._voices.values())

    def _require_api_key(self) -> str:
        if is_placeholder_key(self._api_key):
            raise RuntimeError(
                "Sarvam API key is not configured (empty or placeholder). "
                "Set SARVAM_API_KEY in .env (obtain a key at https://dashboard.sarvam.ai) "
                "to enable Sarvam Instant Voice Cloning."
            )
        return self._api_key

    async def load(self, config: dict[str, Any], voices: dict[str, VoiceProfile]) -> None:
        await self.unload()
        self._base_url = str(config.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        self._ws_url = str(config.get("ws_url") or DEFAULT_WS_URL).strip()
        self._api_key = _resolve_api_key(config)

        if "transport" in config and config["transport"]:
            self._transport = str(config["transport"]).strip().lower()
        elif "use_websocket" in config and not bool(config["use_websocket"]):
            self._transport = "http_stream"
        else:
            self._transport = "ws"

        self._fallback_http_stream = bool(config.get("fallback_http_stream", True))
        self._fallback_rest = bool(config.get("fallback_rest", True))
        self._timeout_s = float(config.get("timeout_s", 30.0))
        fb = int(config.get("frame_bytes", FRAME_BYTES))
        self._frame_bytes = max(512, fb - (fb % 2))
        self._voices = dict(voices)

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(connect=10.0, read=self._timeout_s, write=30.0, pool=10.0),
        )

        if is_placeholder_key(self._api_key):
            logger.warning(
                "SarvamCloneTTSModule loaded without a real SARVAM_API_KEY (placeholder detected)."
            )
        else:
            logger.info(
                "SarvamCloneTTSModule ready (transport=%s, cloned_voices=%d)",
                self._transport,
                len(self._voices),
            )

    async def unload(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def reload_voices(self, voices: dict[str, VoiceProfile]) -> None:
        self._voices = dict(voices)

    # Bound convenience wrappers for voice CRUD
    async def list_remote_voices(self, *, limit: int = 50) -> dict[str, Any]:
        return await list_cloned_voices(
            api_key=self._api_key,
            base_url=self._base_url,
            limit=limit,
            timeout_s=self._timeout_s,
            client=self._client,
        )

    async def create_remote_voice(
        self,
        *,
        raw_bytes: bytes,
        filename: str,
        name: str,
        language: str = "hi-IN",
        remove_background_noise: bool = True,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        return await create_cloned_voice(
            raw_bytes=raw_bytes,
            filename=filename,
            name=name,
            language=language,
            remove_background_noise=remove_background_noise,
            content_type=content_type,
            api_key=self._api_key,
            base_url=self._base_url,
            timeout_s=max(60.0, self._timeout_s),
            client=self._client,
        )

    async def delete_remote_voice(self, voice_id: str) -> bool:
        return await delete_cloned_voice(
            voice_id,
            api_key=self._api_key,
            base_url=self._base_url,
            timeout_s=self._timeout_s,
            client=self._client,
        )

    def resolve_clone_params(
        self,
        voice: VoiceProfile,
        *,
        language_code: str | None = None,
        voice_id: str | None = None,
        ref_audio: str | bytes | Path | None = None,
    ) -> dict[str, Any]:
        """Resolve mutually exclusive ``voice_id`` OR ``ref_audio`` + optional ``language_code``.

        CRITICAL Sarvam wire guarantees:
        - Output contains EITHER ``voice_id`` OR ``ref_audio``, NEVER both.
        - ``language_code`` is omitted when ``"unknown"``, empty, or unsupported by Sarvam TTS.
        """
        params = voice.params or {}

        has_explicit_vid = bool(voice_id and str(voice_id).strip())
        has_explicit_ref = ref_audio is not None and (
            (isinstance(ref_audio, (bytes, bytearray)) and len(ref_audio) > 0)
            or (isinstance(ref_audio, Path))
            or (isinstance(ref_audio, str) and bool(ref_audio.strip()))
        )
        if has_explicit_vid and has_explicit_ref:
            raise ValueError(
                "Sarvam voice cloning accepts EITHER voice_id OR ref_audio, never both."
            )

        resolved: dict[str, Any] = {}

        if has_explicit_vid:
            vid = str(voice_id).strip()
            if is_placeholder_key(vid):
                raise ValueError("Cloned voice_id is still a placeholder value.")
            resolved["voice_id"] = vid
        elif has_explicit_ref:
            assert ref_audio is not None
            resolved["ref_audio"] = _encode_ref_audio(ref_audio)
        else:
            raw_vid = str(params.get("voice_id") or "").strip()
            ref_path = voice.resolve_path("ref_audio")
            ref_b64 = str(params.get("ref_audio_base64") or "").strip()

            valid_vid = bool(raw_vid and not is_placeholder_key(raw_vid))
            if valid_vid:
                resolved["voice_id"] = raw_vid
            elif ref_path:
                resolved["ref_audio"] = _encode_ref_audio(Path(ref_path))
            elif ref_b64:
                resolved["ref_audio"] = _encode_ref_audio(ref_b64)
            else:
                raise ValueError(
                    f"Voice profile {voice.id!r} for sarvam_clone requires either a valid "
                    "'voice_id' or a 'ref_audio' audio file path."
                )

        # Defensive invariant: strictly mutually exclusive
        assert ("voice_id" in resolved) ^ ("ref_audio" in resolved)

        # Resolve language_code; omit completely if "unknown" or unsupported
        if language_code is not None:
            norm = normalize_language_code(language_code)
            if norm != "unknown" and norm in SARVAM_TTS_LANGUAGE_CODES:
                resolved["language_code"] = norm
        else:
            raw_default = str(params.get("default_language") or voice.language or "unknown").strip()
            norm = normalize_language_code(raw_default)
            if norm != "unknown" and norm in SARVAM_TTS_LANGUAGE_CODES:
                resolved["language_code"] = norm

        return resolved

    async def stream_pcm(
        self,
        text: str,
        voice: VoiceProfile,
        *,
        speed: float | None = None,
        cancel: asyncio.Event | None = None,
        language_code: str | None = None,
        style: str | None = None,
        **extra: Any,
    ) -> AsyncIterator[bytes]:
        """Yield 24 kHz int16 LE mono PCM chunks (even 4096-byte frames) in the cloned voice."""
        if self._client is None:
            raise RuntimeError("sarvam_clone TTS module is not loaded")

        api_key = self._require_api_key()
        cleaned = (text or "").strip()
        if not cleaned or not any(ch.isalnum() for ch in cleaned) or (cancel is not None and cancel.is_set()):
            return

        # Resolve voice source (file I/O for ref_audio offloaded safely)
        resolved = await asyncio.to_thread(
            self.resolve_clone_params,
            voice,
            language_code=language_code,
            voice_id=extra.get("voice_id"),
            ref_audio=extra.get("ref_audio"),
        )
        transport = str(extra.get("transport") or self._transport or "ws").strip().lower()

        if transport == "rest":
            async for frame in self._stream_via_rest(
                cleaned, api_key=api_key, resolved=resolved, cancel=cancel
            ):
                yield frame
            return

        if transport == "http_stream":
            yielded_any = False
            try:
                async for frame in self._stream_via_http(
                    cleaned, api_key=api_key, resolved=resolved, cancel=cancel
                ):
                    yielded_any = True
                    yield frame
                return
            except Exception as exc:
                if yielded_any or (cancel is not None and cancel.is_set()) or not self._fallback_rest:
                    raise
                logger.warning(
                    "Sarvam Clone HTTP stream failed before first audio; trying REST fallback: %s",
                    exc,
                )
            async for frame in self._stream_via_rest(
                cleaned, api_key=api_key, resolved=resolved, cancel=cancel
            ):
                yield frame
            return

        # Primary cascade: WebSocket -> HTTP Stream -> REST
        yielded_any = False
        ws_error: Exception | None = None
        try:
            async for frame in self._stream_via_ws(
                cleaned, api_key=api_key, resolved=resolved, cancel=cancel
            ):
                yielded_any = True
                yield frame
            if yielded_any or (cancel is not None and cancel.is_set()):
                return
            ws_error = RuntimeError("Sarvam Clone WS closed without returning audio")
            logger.warning("Sarvam Clone WS returned no audio; checking fallbacks")
        except Exception as exc:
            if yielded_any or (cancel is not None and cancel.is_set()):
                raise
            ws_error = exc
            logger.warning(
                "Sarvam Clone WS failed before first audio; checking fallbacks: %s", exc
            )

        http_error: Exception | None = None
        if self._fallback_http_stream:
            try:
                async for frame in self._stream_via_http(
                    cleaned, api_key=api_key, resolved=resolved, cancel=cancel
                ):
                    yielded_any = True
                    yield frame
                if yielded_any or (cancel is not None and cancel.is_set()):
                    return
                http_error = RuntimeError("Sarvam Clone HTTP stream returned no audio")
                logger.warning("Sarvam Clone HTTP stream returned no audio; checking REST fallback")
            except Exception as exc:
                if yielded_any or (cancel is not None and cancel.is_set()):
                    raise
                http_error = exc
                logger.warning(
                    "Sarvam Clone HTTP stream failed before first audio; checking REST fallback: %s",
                    exc,
                )

        if self._fallback_rest:
            try:
                async for frame in self._stream_via_rest(
                    cleaned, api_key=api_key, resolved=resolved, cancel=cancel
                ):
                    yield frame
                return
            except Exception as rest_error:
                raise RuntimeError(
                    "Sarvam Clone TTS failed across all transports "
                    f"(ws={ws_error}; http_stream={http_error}; rest={rest_error})"
                ) from rest_error

        raise RuntimeError(
            f"Sarvam Clone TTS failed (ws={ws_error}; http_stream={http_error})"
        ) from (http_error or ws_error)

    async def _recv_with_cancel(self, ws: Any, cancel: asyncio.Event | None) -> Any:
        """Await ``ws.recv()`` while aborting immediately if ``cancel`` fires."""
        if cancel is None:
            return await asyncio.wait_for(ws.recv(), timeout=self._timeout_s)
        if cancel.is_set():
            return None

        recv_task = asyncio.create_task(ws.recv())
        cancel_task = asyncio.create_task(cancel.wait())
        try:
            done, pending = await asyncio.wait(
                {recv_task, cancel_task},
                timeout=self._timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
                try:
                    await p
                except (asyncio.CancelledError, Exception):
                    pass

            if not done:
                raise TimeoutError(f"Sarvam Clone WS timed out after {self._timeout_s}s")
            if cancel_task in done and cancel.is_set():
                return None
            return recv_task.result()
        finally:
            for t in (recv_task, cancel_task):
                if not t.done():
                    t.cancel()

    async def _stream_via_ws(
        self,
        text: str,
        *,
        api_key: str,
        resolved: dict[str, Any],
        cancel: asyncio.Event | None,
    ) -> AsyncIterator[bytes]:
        sep = "&" if "?" in self._ws_url else "?"
        ws_uri = f"{self._ws_url}{sep}send_completion_event=true"

        hdr_kwarg = _ws_header_kwarg(websockets.connect)
        connect_kwargs: dict[str, Any] = {
            hdr_kwarg: {"Api-Subscription-Key": api_key},
            "open_timeout": min(15.0, self._timeout_s),
            "max_size": 16 * 1024 * 1024,
        }

        config_data: dict[str, Any] = {
            "output_audio_codec": "linear16",
            "speech_sample_rate": self.sample_rate,
        }
        if "voice_id" in resolved:
            config_data["voice_id"] = resolved["voice_id"]
        else:
            config_data["ref_audio"] = resolved["ref_audio"]
        if "language_code" in resolved:
            config_data["language_code"] = resolved["language_code"]

        buf = bytearray()
        received_audio = False
        async with websockets.connect(ws_uri, **connect_kwargs) as ws:
            if cancel is not None and cancel.is_set():
                return

            await ws.send(json.dumps({"type": "config", "data": config_data}))
            await ws.send(json.dumps({"type": "text", "data": {"text": text}}))
            await ws.send(json.dumps({"type": "flush"}))

            while True:
                if cancel is not None and cancel.is_set():
                    return
                try:
                    raw_msg = await self._recv_with_cancel(ws, cancel)
                except websockets.exceptions.ConnectionClosedOK:
                    break
                except websockets.exceptions.ConnectionClosed as exc:
                    if received_audio:
                        logger.warning(
                            "Sarvam Clone WS closed after delivering audio (code=%s); flushing tail",
                            getattr(exc, "code", "?"),
                        )
                        break
                    raise
                if raw_msg is None:
                    return
                if isinstance(raw_msg, bytes):
                    raw_msg = raw_msg.decode("utf-8", errors="replace")

                try:
                    payload = json.loads(raw_msg)
                except ValueError:
                    continue
                if not isinstance(payload, dict):
                    continue

                msg_type = str(payload.get("type") or "").strip().lower()
                data = payload.get("data") if isinstance(payload.get("data"), dict) else {}

                if msg_type == "audio":
                    b64_audio = str(data.get("audio") or payload.get("audio") or "").strip()
                    if not b64_audio:
                        continue
                    pcm_bytes = base64.b64decode(b64_audio)
                    pcm_bytes = _strip_wav_header_if_present(
                        pcm_bytes, target_sample_rate=self.sample_rate
                    )
                    if not pcm_bytes:
                        continue
                    received_audio = True
                    buf.extend(pcm_bytes)
                    for frame in _drain_even_frames(buf, self._frame_bytes, flush=False):
                        if cancel is not None and cancel.is_set():
                            return
                        yield frame

                elif msg_type == "event":
                    ev_type = str(
                        data.get("event_type") or payload.get("event_type") or ""
                    ).strip().lower()
                    if ev_type == "final":
                        break

                elif msg_type == "error":
                    err_detail = str(
                        data.get("message") or data.get("error") or payload.get("error") or payload
                    )
                    raise RuntimeError(f"Sarvam Clone WS error: {err_detail}")

        if cancel is None or not cancel.is_set():
            for frame in _drain_even_frames(buf, self._frame_bytes, flush=True):
                if cancel is not None and cancel.is_set():
                    return
                yield frame

    async def _stream_via_http(
        self,
        text: str,
        *,
        api_key: str,
        resolved: dict[str, Any],
        cancel: asyncio.Event | None,
    ) -> AsyncIterator[bytes]:
        assert self._client is not None
        headers = {
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "text": text,
            "output_audio_codec": "linear16",
            "speech_sample_rate": self.sample_rate,
        }
        if "voice_id" in resolved:
            body["voice_id"] = resolved["voice_id"]
        else:
            body["ref_audio"] = resolved["ref_audio"]
        if "language_code" in resolved:
            body["language_code"] = resolved["language_code"]

        buf = bytearray()
        first_chunk = True
        async with self._client.stream(
            "POST", "/voices/clone/stream", headers=headers, json=body
        ) as resp:
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"Sarvam Clone HTTP stream auth failed (HTTP {resp.status_code}). "
                    "Verify SARVAM_API_KEY in .env."
                )
            if resp.status_code >= 400:
                err_body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                raise RuntimeError(
                    f"Sarvam Clone HTTP stream failed (HTTP {resp.status_code}): {err_body}"
                )

            async for raw in resp.aiter_bytes():
                if cancel is not None and cancel.is_set():
                    return
                if not raw:
                    continue
                if first_chunk:
                    first_chunk = False
                    raw = _strip_wav_header_if_present(raw, target_sample_rate=self.sample_rate)
                buf.extend(raw)
                for frame in _drain_even_frames(buf, self._frame_bytes, flush=False):
                    if cancel is not None and cancel.is_set():
                        return
                    yield frame

        if cancel is None or not cancel.is_set():
            for frame in _drain_even_frames(buf, self._frame_bytes, flush=True):
                if cancel is not None and cancel.is_set():
                    return
                yield frame

    async def _stream_via_rest(
        self,
        text: str,
        *,
        api_key: str,
        resolved: dict[str, Any],
        cancel: asyncio.Event | None,
    ) -> AsyncIterator[bytes]:
        assert self._client is not None
        if cancel is not None and cancel.is_set():
            return

        headers = {
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "text": text,
            "speech_sample_rate": self.sample_rate,
        }
        if "voice_id" in resolved:
            body["voice_id"] = resolved["voice_id"]
        else:
            body["ref_audio"] = resolved["ref_audio"]
        if "language_code" in resolved:
            body["language_code"] = resolved["language_code"]

        resp = await self._client.post("/voices/clone", headers=headers, json=body)
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"Sarvam Clone REST auth failed (HTTP {resp.status_code}). "
                "Verify SARVAM_API_KEY in .env."
            )
        if resp.status_code >= 400:
            detail = (resp.text or "").strip()[:300]
            raise RuntimeError(
                f"Sarvam Clone REST failed (HTTP {resp.status_code}): {detail}"
            )

        data = resp.json()
        inner = data.get("data") if isinstance(data.get("data"), dict) else data
        b64_audio = inner.get("audio") or data.get("audio")
        if not b64_audio and isinstance(inner.get("audios"), list) and inner["audios"]:
            b64_audio = inner["audios"][0]
        if not b64_audio or not isinstance(b64_audio, str):
            raise RuntimeError("Sarvam Clone REST response contained no audio payload")

        raw_audio = base64.b64decode(b64_audio)
        pcm = _strip_wav_header_if_present(raw_audio, target_sample_rate=self.sample_rate)

        buf = bytearray(pcm)
        for frame in _drain_even_frames(buf, self._frame_bytes, flush=True):
            if cancel is not None and cancel.is_set():
                return
            yield frame


def create_module() -> TTSModule:
    return SarvamCloneTTSModule()
