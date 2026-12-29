"""Sarvam AI Bulbul v4 Flash / v3 Text-to-Speech (TTS) module.

Transport cascade (zero-GPU, pure Python):
1. Primary: WebSocket streaming (``wss://api.sarvam.ai/text-to-speech/ws``)
   sending ``config`` (``linear16``, ``24000`` Hz) -> ``text`` -> ``flush`` and
   decoding incoming base64 audio frames into clean even-byte 4096-byte PCM chunks
   with immediate ``cancel: asyncio.Event`` barge-in abort.
2. Fallback 1: HTTP Streaming (``POST https://api.sarvam.ai/text-to-speech/stream``)
   with ``output_audio_codec="linear16"`` and ``speech_sample_rate=24000``.
3. Fallback 2: REST (``POST https://api.sarvam.ai/text-to-speech``) returning
   base64 WAV decoded in-memory via stdlib ``wave`` (with ``numpy`` resampling
   if the returned WAV rate differs from 24 kHz).

Includes dynamic ``(language_code, style)`` persona routing and automatic
``bulbul:v4-flash`` vs ``bulbul:v3`` model/speaker compatibility alignment.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import io
import json
import logging
import os
import urllib.parse
import wave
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
DEFAULT_WS_URL = "wss://api.sarvam.ai/text-to-speech/ws"
DEFAULT_MODEL = "bulbul:v4-flash"
DEFAULT_V4_SPEAKER = "shubh_enhi_ads"
DEFAULT_V3_SPEAKER = "shubh"
FRAME_BYTES = 4096  # 2048 int16 samples @ 24 kHz (~85.3 ms), always even

# Verified bulbul:v3 named speakers supported across all 11 Indian TTS languages
BULBUL_V3_SPEAKERS: frozenset[str] = frozenset(
    {
        "shubh",
        "ritu",
        "priya",
        "rohan",
        "kavya",
        "aditya",
        "amit",
        "dev",
        "neha",
        "rahul",
        "pooja",
        "simran",
        "ishita",
        "shreya",
        "ratan",
        "varun",
        "manan",
        "sumit",
        "kabir",
        "aayan",
        "ashutosh",
        "advait",
        "amelia",
        "sophia",
        "anand",
        "tanya",
        "tarun",
        "sunny",
        "mani",
        "gokul",
        "vijay",
        "shruti",
        "suhani",
        "mohit",
        "kavitha",
        "rehan",
        "soham",
        "rupali",
    }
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


def _clamp(val: float, lo: float, hi: float) -> float:
    return round(max(lo, min(hi, float(val))), 3)


def wav_bytes_to_pcm_int16(wav_bytes: bytes, target_sample_rate: int = 24000) -> bytes:
    """Decode WAV bytes using stdlib ``wave`` into mono int16 LE PCM at ``target_sample_rate``."""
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
    """If a stream/WS chunk is wrapped in RIFF/WAVE, extract raw 24 kHz int16 PCM."""
    if len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            return wav_bytes_to_pcm_int16(raw, target_sample_rate=target_sample_rate)
        except Exception:
            # Streaming WAV header with unknown data size (0xFFFFFFFF): locate 'data' chunk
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


class BulbulTTSModule(TTSModule):
    """Zero-GPU Sarvam AI Bulbul v4 Flash / v3 streaming TTS engine."""

    name = "sarvam_bulbul"
    sample_rate = 24000
    channels = 1
    sample_width = 2

    def __init__(self) -> None:
        self._base_url: str = DEFAULT_BASE_URL
        self._ws_url: str = DEFAULT_WS_URL
        self._api_key: str = ""
        self._model: str = DEFAULT_MODEL
        self._fallback_model: str = "bulbul:v3"
        self._default_language: str = "hi-IN"
        self._default_speaker: str = DEFAULT_V4_SPEAKER
        self._pace: float = 1.0
        self._loudness: float = 1.0
        self._temperature: float = 0.6
        self._min_buffer_size: int = 50
        self._transport: str = "ws"  # "ws" (auto fallback), "http_stream", or "rest"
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
                "to enable Bulbul text-to-speech."
            )
        return self._api_key

    @staticmethod
    def _default_speaker_for_model(model: str) -> str:
        if model.lower().startswith("bulbul:v4"):
            return DEFAULT_V4_SPEAKER
        return DEFAULT_V3_SPEAKER

    async def load(self, config: dict[str, Any], voices: dict[str, VoiceProfile]) -> None:
        await self.unload()
        self._base_url = str(config.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        self._ws_url = str(config.get("ws_url") or DEFAULT_WS_URL).strip()
        self._api_key = _resolve_api_key(config)
        self._model = str(config.get("model") or DEFAULT_MODEL).strip()
        self._fallback_model = str(config.get("fallback_model") or "bulbul:v3").strip()
        cfg_lang = normalize_language_code(str(config.get("language_code") or "hi-IN"))
        self._default_language = cfg_lang if cfg_lang in SARVAM_TTS_LANGUAGE_CODES else "hi-IN"
        self._default_speaker = str(
            config.get("speaker") or self._default_speaker_for_model(self._model)
        ).strip()
        self._pace = _clamp(float(config.get("pace", 1.0)), 0.5, 2.0)
        self._loudness = _clamp(float(config.get("loudness", 1.0)), 0.5, 2.0)
        self._temperature = _clamp(float(config.get("temperature", 0.6)), 0.01, 1.0)
        self._min_buffer_size = max(30, min(200, int(config.get("min_buffer_size", 50))))
        if "transport" in config and config["transport"]:
            self._transport = str(config["transport"]).strip().lower()
        elif "use_websocket" in config and not bool(config["use_websocket"]):
            self._transport = "http_stream"
        else:
            self._transport = "ws"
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
                "BulbulTTSModule loaded without a real SARVAM_API_KEY (placeholder detected)."
            )
        else:
            logger.info(
                "BulbulTTSModule ready (model=%s, transport=%s, voices=%d)",
                self._model,
                self._transport,
                len(self._voices),
            )

    async def unload(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def reload_voices(self, voices: dict[str, VoiceProfile]) -> None:
        self._voices = dict(voices)

    def resolve_speaker_and_params(
        self,
        voice: VoiceProfile,
        *,
        language_code: str | None = None,
        style: str | None = None,
        speed: float | None = None,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        """Resolve ``(model, language_code, speaker, pace, loudness, temperature)`` cleanly.

        Applies ``voice.params["speakers_by_language"]`` and ``voice.params["styles"]``
        while guaranteeing model/speaker compatibility between ``bulbul:v4-flash``
        personas (e.g. ``shubh_enhi_ads``, ``simran_en_customer``) and ``bulbul:v3``
        speakers (e.g. ``shubh``, ``ritu``, ``priya``, ``rohan``, ``kavya``, ``aditya``).
        """
        params = voice.params or {}
        model = str(model_override or params.get("model") or self._model or DEFAULT_MODEL).strip()
        model_pinned = bool(model_override)

        # 1. Resolve BCP-47 language code supported by Bulbul (11 languages)
        candidate_lang = normalize_language_code(language_code) if language_code else "unknown"
        if candidate_lang not in SARVAM_TTS_LANGUAGE_CODES:
            fallback_lang = normalize_language_code(
                str(params.get("default_language") or voice.language or self._default_language)
            )
            candidate_lang = (
                fallback_lang
                if fallback_lang in SARVAM_TTS_LANGUAGE_CODES
                else self._default_language
            )

        # 2. Base voice defaults
        speaker = str(params.get("speaker") or "").strip()
        pace = float(params.get("pace", voice.speed if voice.speed else self._pace))
        loudness = float(params.get("loudness", self._loudness))
        temperature = float(params.get("temperature", self._temperature))

        # 3. Dynamic language routing via params["speakers_by_language"]
        lang_map = params.get("speakers_by_language")
        if isinstance(lang_map, dict):
            lang_entry = lang_map.get(candidate_lang)
            if isinstance(lang_entry, str) and lang_entry.strip():
                speaker = lang_entry.strip()
            elif isinstance(lang_entry, dict):
                if lang_entry.get("speaker"):
                    speaker = str(lang_entry["speaker"]).strip()
                if not model_pinned and lang_entry.get("model"):
                    model = str(lang_entry["model"]).strip()
                if lang_entry.get("pace") is not None:
                    pace = float(lang_entry["pace"])
                if lang_entry.get("loudness") is not None:
                    loudness = float(lang_entry["loudness"])
                if lang_entry.get("temperature") is not None:
                    temperature = float(lang_entry["temperature"])

        # 4. Dynamic style routing via params["styles"]
        styles_map = params.get("styles")
        if style and isinstance(styles_map, dict):
            style_key = str(style).strip().lower()
            style_entry = None
            for k, v in styles_map.items():
                if str(k).strip().lower() == style_key:
                    style_entry = v
                    break
            if isinstance(style_entry, str) and style_entry.strip():
                speaker = style_entry.strip()
            elif isinstance(style_entry, dict):
                style_by_lang = style_entry.get("speakers_by_language")
                if isinstance(style_by_lang, dict) and candidate_lang in style_by_lang:
                    lang_sp = style_by_lang[candidate_lang]
                    if isinstance(lang_sp, str) and lang_sp.strip():
                        speaker = lang_sp.strip()
                    elif isinstance(lang_sp, dict) and lang_sp.get("speaker"):
                        speaker = str(lang_sp["speaker"]).strip()
                        if not model_pinned and lang_sp.get("model"):
                            model = str(lang_sp["model"]).strip()
                elif style_entry.get("speaker"):
                    speaker = str(style_entry["speaker"]).strip()

                if not model_pinned and style_entry.get("model"):
                    model = str(style_entry["model"]).strip()
                if style_entry.get("pace") is not None:
                    pace = float(style_entry["pace"])
                if style_entry.get("loudness") is not None:
                    loudness = float(style_entry["loudness"])
                if style_entry.get("temperature") is not None:
                    temperature = float(style_entry["temperature"])

        # Explicit speed override takes precedence over profile/style defaults
        if speed is not None:
            pace = float(speed)

        # 5. Model / speaker compatibility alignment (prevents API 400/422 mismatches)
        if not speaker:
            speaker = self._default_speaker_for_model(model)

        is_v4_persona = "_" in speaker
        is_v3_base = speaker.lower() in BULBUL_V3_SPEAKERS

        if model.lower().startswith("bulbul:v4"):
            if not is_v4_persona:
                if is_v3_base and not model_pinned:
                    # Voice explicitly mapped a classic bulbul:v3 speaker (e.g. kavya/rohan)
                    model = "bulbul:v3"
                    speaker = speaker.lower()
                else:
                    speaker = DEFAULT_V4_SPEAKER
        elif model.lower().startswith("bulbul:v3"):
            if is_v4_persona:
                if not model_pinned:
                    # Style or language map requested a bulbul:v4-flash persona
                    model = "bulbul:v4-flash"
                else:
                    base = speaker.split("_", 1)[0].lower()
                    speaker = base if base in BULBUL_V3_SPEAKERS else DEFAULT_V3_SPEAKER
            else:
                speaker = speaker.lower() if is_v3_base else DEFAULT_V3_SPEAKER

        return {
            "model": model,
            "language_code": candidate_lang,
            "speaker": speaker,
            "pace": _clamp(pace, 0.5, 2.0),
            "loudness": _clamp(loudness, 0.5, 2.0),
            "temperature": _clamp(temperature, 0.01, 1.0),
        }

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
        """Yield 24 kHz int16 LE mono PCM chunks (4096-byte even-aligned frames)."""
        if self._client is None:
            raise RuntimeError("sarvam_bulbul TTS module is not loaded")

        api_key = self._require_api_key()
        cleaned = (text or "").strip()
        if not cleaned or not any(ch.isalnum() for ch in cleaned) or (cancel is not None and cancel.is_set()):
            return

        resolved = self.resolve_speaker_and_params(
            voice,
            language_code=language_code,
            style=style,
            speed=speed,
            model_override=extra.get("model"),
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
                if yielded_any or (cancel is not None and cancel.is_set()):
                    return
                logger.warning("Bulbul HTTP stream returned no audio; falling back to REST")
            except Exception as exc:
                if yielded_any or (cancel is not None and cancel.is_set()):
                    raise
                logger.warning("Bulbul HTTP stream failed before first audio; falling back to REST: %s", exc)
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
            ws_error = RuntimeError("Bulbul WS closed without returning audio")
            logger.warning("Bulbul WS returned no audio; trying HTTP stream")
        except Exception as exc:
            if yielded_any or (cancel is not None and cancel.is_set()):
                raise
            ws_error = exc
            logger.warning("Bulbul WS streaming failed before first audio; trying HTTP stream: %s", exc)

        http_error: Exception | None = None
        try:
            async for frame in self._stream_via_http(
                cleaned, api_key=api_key, resolved=resolved, cancel=cancel
            ):
                yielded_any = True
                yield frame
            if yielded_any or (cancel is not None and cancel.is_set()):
                return
            http_error = RuntimeError("Bulbul HTTP stream returned no audio")
            logger.warning("Bulbul HTTP stream returned no audio; trying REST fallback")
        except Exception as exc:
            if yielded_any or (cancel is not None and cancel.is_set()):
                raise
            http_error = exc
            logger.warning("Bulbul HTTP stream failed before first audio; trying REST fallback: %s", exc)

        try:
            async for frame in self._stream_via_rest(
                cleaned, api_key=api_key, resolved=resolved, cancel=cancel
            ):
                yield frame
        except Exception as rest_error:
            raise RuntimeError(
                f"Bulbul TTS failed across all transports "
                f"(ws={ws_error}; http_stream={http_error}; rest={rest_error})"
            ) from rest_error

    def open_turn_stream(self) -> "BulbulTurnStream | None":
        """Open a persistent turn-level Bulbul WebSocket session reused across clauses.

        Returns ``None`` when configured for non-WS transport so callers fall back to
        standard ``stream_pcm()``.
        """
        if self._transport != "ws":
            return None
        return BulbulTurnStream(self)

    def _build_ws_connect_params(
        self, *, api_key: str, resolved: dict[str, Any]
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        query = urllib.parse.urlencode(
            {"model": resolved["model"], "send_completion_event": "true"}
        )
        sep = "&" if "?" in self._ws_url else "?"
        ws_uri = f"{self._ws_url}{sep}{query}"

        hdr_kwarg = _ws_header_kwarg(websockets.connect)
        connect_kwargs: dict[str, Any] = {
            hdr_kwarg: {"Api-Subscription-Key": api_key},
            "open_timeout": min(15.0, self._timeout_s),
            "max_size": 16 * 1024 * 1024,
        }
        config_msg = {
            "type": "config",
            "data": {
                "language_code": resolved["language_code"],
                "speaker": resolved["speaker"],
                "output_audio_codec": "linear16",
                "speech_sample_rate": "24000",
                "pace": resolved["pace"],
                "loudness": resolved["loudness"],
                "temperature": resolved["temperature"],
                "min_buffer_size": self._min_buffer_size,
            },
        }
        return ws_uri, connect_kwargs, config_msg

    async def _recv_clause_frames(
        self,
        ws: Any,
        cancel: asyncio.Event | None,
    ) -> AsyncIterator[bytes]:
        """Receive audio frames for one flushed clause from an open Bulbul WS."""
        buf = bytearray()
        received_audio = False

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
                        "Bulbul WS closed after delivering audio (code=%s); flushing tail",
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
                raise RuntimeError(f"Sarvam Bulbul WS error: {err_detail}")

        if cancel is None or not cancel.is_set():
            for frame in _drain_even_frames(buf, self._frame_bytes, flush=True):
                if cancel is not None and cancel.is_set():
                    return
                yield frame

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
                raise TimeoutError(f"Bulbul WS timed out after {self._timeout_s}s")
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
        ws_uri, connect_kwargs, config_msg = self._build_ws_connect_params(
            api_key=api_key, resolved=resolved
        )

        async with websockets.connect(ws_uri, **connect_kwargs) as ws:
            if cancel is not None and cancel.is_set():
                return

            await ws.send(json.dumps(config_msg))
            await ws.send(json.dumps({"type": "text", "data": {"text": text}}))
            await ws.send(json.dumps({"type": "flush"}))

            async for frame in self._recv_clause_frames(ws, cancel):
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
        body = {
            "text": text,
            "target_language_code": resolved["language_code"],
            "speaker": resolved["speaker"],
            "model": resolved["model"],
            "output_audio_codec": "linear16",
            "speech_sample_rate": 24000,
            "pace": resolved["pace"],
            "loudness": resolved["loudness"],
            "temperature": resolved["temperature"],
        }

        buf = bytearray()
        first_chunk = True
        async with self._client.stream(
            "POST", "/text-to-speech/stream", headers=headers, json=body
        ) as resp:
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"Sarvam Bulbul HTTP stream auth failed (HTTP {resp.status_code}). "
                    "Verify SARVAM_API_KEY in .env."
                )
            if resp.status_code >= 400:
                err_body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                raise RuntimeError(
                    f"Sarvam Bulbul HTTP stream failed (HTTP {resp.status_code}): {err_body}"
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
        body = {
            "inputs": [text],
            "target_language_code": resolved["language_code"],
            "speaker": resolved["speaker"],
            "model": resolved["model"],
            "speech_sample_rate": 24000,
            "pace": resolved["pace"],
            "loudness": resolved["loudness"],
            "enable_preprocessing": True,
        }

        resp = await self._client.post("/text-to-speech", headers=headers, json=body)
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"Sarvam Bulbul REST auth failed (HTTP {resp.status_code}). "
                "Verify SARVAM_API_KEY in .env."
            )
        if resp.status_code >= 400:
            detail = (resp.text or "").strip()[:300]
            raise RuntimeError(
                f"Sarvam Bulbul REST failed (HTTP {resp.status_code}): {detail}"
            )

        data = resp.json()
        audios = data.get("audios")
        if not isinstance(audios, list) or not audios:
            raise RuntimeError("Sarvam Bulbul REST response contained no audio payload")

        wav_bytes = base64.b64decode(str(audios[0]))
        pcm = wav_bytes_to_pcm_int16(wav_bytes, target_sample_rate=self.sample_rate)

        buf = bytearray(pcm)
        for frame in _drain_even_frames(buf, self._frame_bytes, flush=True):
            if cancel is not None and cancel.is_set():
                return
            yield frame


class BulbulTurnStream:
    """Persistent single-connection Bulbul WS session reused across all clauses of a turn.

    Avoids per-clause TLS/WebSocket reconnect overhead (~1.3-3.9s -> ~0.35-0.75s/clause)
    so multi-sentence responses stream smoothly without mid-reply silent gaps. Falls back
    automatically to ``BulbulTTSModule.stream_pcm()`` (fresh WS -> HTTP stream -> REST)
    if the persistent socket drops before audio arrives for any clause.
    """

    def __init__(self, module: BulbulTTSModule) -> None:
        self._module = module
        self._ws_cm: Any = None
        self._ws: Any = None
        self._config_key: tuple[Any, ...] | None = None

    async def aclose(self) -> None:
        cm = self._ws_cm
        self._ws_cm = None
        self._ws = None
        self._config_key = None
        if cm is not None:
            with contextlib.suppress(Exception):
                await cm.__aexit__(None, None, None)

    async def stream_clause(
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
        if self._module._client is None:
            raise RuntimeError("sarvam_bulbul TTS module is not loaded")

        api_key = self._module._require_api_key()
        cleaned = (text or "").strip()
        if not cleaned or not any(ch.isalnum() for ch in cleaned) or (cancel is not None and cancel.is_set()):
            return

        resolved = self._module.resolve_speaker_and_params(
            voice,
            language_code=language_code,
            style=style,
            speed=speed,
            model_override=extra.get("model"),
        )
        key = (
            resolved["model"],
            resolved["language_code"],
            resolved["speaker"],
            resolved["pace"],
            resolved["loudness"],
            resolved["temperature"],
        )

        yielded_any = False
        try:
            if self._ws is None or self._config_key != key:
                await self.aclose()
                ws_uri, connect_kwargs, config_msg = self._module._build_ws_connect_params(
                    api_key=api_key, resolved=resolved
                )
                cm = websockets.connect(ws_uri, **connect_kwargs)
                ws = await cm.__aenter__()
                self._ws_cm = cm
                self._ws = ws
                self._config_key = key
                if cancel is not None and cancel.is_set():
                    await self.aclose()
                    return
                await ws.send(json.dumps(config_msg))

            await self._ws.send(json.dumps({"type": "text", "data": {"text": cleaned}}))
            await self._ws.send(json.dumps({"type": "flush"}))

            async for frame in self._module._recv_clause_frames(self._ws, cancel):
                yielded_any = True
                yield frame

            if yielded_any or (cancel is not None and cancel.is_set()):
                return
            logger.warning("Persistent Bulbul WS returned no audio for clause; falling back to stream_pcm")
            await self.aclose()
        except Exception as exc:
            await self.aclose()
            if yielded_any or (cancel is not None and cancel.is_set()):
                logger.warning(
                    "Persistent Bulbul WS dropped mid-clause after delivering audio: %s", exc
                )
                return
            logger.warning(
                "Persistent Bulbul WS clause failed before first audio (%s); falling back to stream_pcm",
                exc,
            )

        async for frame in self._module.stream_pcm(
            cleaned,
            voice,
            speed=speed,
            cancel=cancel,
            language_code=language_code,
            style=style,
            **extra,
        ):
            yield frame


def create_module() -> TTSModule:
    return BulbulTTSModule()
