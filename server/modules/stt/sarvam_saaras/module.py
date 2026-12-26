"""Sarvam AI Saaras v4 Speech-to-Text (STT) module.

Supports:
- Primary REST transcription via ``POST https://api.sarvam.ai/speech-to-text``
  with in-memory 16 kHz mono WAV encoding via stdlib ``wave`` (zero ffmpeg/GPU).
- Auto-detection across 22 scheduled Indian languages + English (``language_code="unknown"``)
  and configurable output modes (``codemix``, ``transcribe``, ``translate``, ``verbatim``, ``translit``).
- Optional real-time WebSocket streaming helper via ``wss://api.sarvam.ai/speech-to-text/ws``
  when ``use_websocket: true`` or invoked directly via ``stream_transcribe_ws()``.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import logging
import os
import time
import urllib.parse
import wave
from typing import Any, AsyncIterator

import httpx
import websockets

from hermes_sarvam.config import is_placeholder_key, normalize_language_code
from hermes_sarvam.interfaces.stt import STTModule, TranscriptionResult

logger = logging.getLogger(__name__)

VALID_SAARAS_MODES: frozenset[str] = frozenset(
    {"transcribe", "translate", "verbatim", "translit", "codemix"}
)

DEFAULT_BASE_URL = "https://api.sarvam.ai"
DEFAULT_WS_URL = "wss://api.sarvam.ai/speech-to-text/ws"
DEFAULT_MODEL = "saaras:v4"


def pcm_to_wav_bytes(
    pcm_int16: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw int16 little-endian PCM bytes in an in-memory RIFF/WAVE header."""
    if sample_width == 2 and (len(pcm_int16) % 2) != 0:
        pcm_int16 = pcm_int16[:-1]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16)
    return buf.getvalue()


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


class SaarasSTTModule(STTModule):
    """Zero-GPU Sarvam AI Saaras v4 STT engine with 22-language auto-detect."""

    name = "sarvam_saaras"

    def __init__(self) -> None:
        self._base_url: str = DEFAULT_BASE_URL
        self._ws_url: str = DEFAULT_WS_URL
        self._api_key: str = ""
        self._model: str = DEFAULT_MODEL
        self._language: str = "unknown"
        self._mode: str = "codemix"
        self._use_websocket: bool = False
        self._timeout_s: float = 30.0
        self._high_vad_sensitivity: bool = False
        self._client: httpx.AsyncClient | None = None

    def is_ready(self) -> bool:
        return self._client is not None and not is_placeholder_key(self._api_key)

    def _require_api_key(self) -> str:
        if is_placeholder_key(self._api_key):
            raise RuntimeError(
                "Sarvam API key is not configured (empty or placeholder). "
                "Set SARVAM_API_KEY in .env (obtain a key at https://dashboard.sarvam.ai) "
                "to enable Saaras v4 speech-to-text."
            )
        return self._api_key

    async def load(self, config: dict[str, Any]) -> None:
        await self.unload()
        self._base_url = str(config.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        self._ws_url = str(config.get("ws_url") or DEFAULT_WS_URL).strip()
        self._api_key = _resolve_api_key(config)
        self._model = str(config.get("model") or DEFAULT_MODEL).strip()

        raw_lang = config.get("language_code") or config.get("language") or "unknown"
        self._language = normalize_language_code(str(raw_lang))

        raw_mode = str(config.get("mode") or "codemix").strip().lower()
        if raw_mode not in VALID_SAARAS_MODES:
            logger.warning("Unknown Saaras mode %r; defaulting to 'codemix'", raw_mode)
            raw_mode = "codemix"
        self._mode = raw_mode

        self._use_websocket = bool(config.get("use_websocket", False))
        self._timeout_s = float(config.get("timeout_s", 30.0))
        self._high_vad_sensitivity = bool(config.get("high_vad_sensitivity", False))

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(connect=10.0, read=self._timeout_s, write=30.0, pool=10.0),
        )

        if is_placeholder_key(self._api_key):
            logger.warning(
                "SaarasSTTModule loaded without a real SARVAM_API_KEY (placeholder detected)."
            )
        else:
            logger.info(
                "SaarasSTTModule ready (model=%s, lang=%s, mode=%s, ws=%s)",
                self._model,
                self._language,
                self._mode,
                self._use_websocket,
            )

    async def unload(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _effective_language(self, language: str | None) -> str:
        if language is None or not str(language).strip():
            return self._language or "unknown"
        return normalize_language_code(language)

    def _effective_mode(self, mode: str | None) -> str:
        if mode:
            cleaned = str(mode).strip().lower()
            if cleaned in VALID_SAARAS_MODES:
                return cleaned
        return self._mode

    async def transcribe_pcm(
        self,
        pcm_int16: bytes,
        sample_rate: int = 16000,
        *,
        language: str | None = None,
        prompt: str | None = None,
        mode: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe raw 16 kHz int16 mono PCM via Sarvam Saaras v4."""
        if self._client is None:
            raise RuntimeError("sarvam_saaras STT module is not loaded")

        api_key = self._require_api_key()
        lang_code = self._effective_language(language)
        eff_mode = self._effective_mode(mode)
        sr = max(8000, int(sample_rate))

        if not pcm_int16:
            return TranscriptionResult(
                text="",
                language=lang_code,
                duration_s=0.0,
                latency_ms=0.0,
                provider=self.name,
                mode=eff_mode,
            )

        if prompt:
            logger.debug("Saaras v4 REST ignores prompt hint (len=%d)", len(prompt))

        if self._use_websocket:
            try:
                return await self.transcribe_pcm_ws(
                    pcm_int16,
                    sample_rate=sr,
                    language=lang_code,
                    mode=eff_mode,
                )
            except Exception as exc:
                logger.warning("Saaras WS transcription failed, falling back to REST: %s", exc)

        return await self._transcribe_rest(
            pcm_int16,
            sample_rate=sr,
            api_key=api_key,
            language_code=lang_code,
            mode=eff_mode,
        )

    async def _transcribe_rest(
        self,
        pcm_int16: bytes,
        *,
        sample_rate: int,
        api_key: str,
        language_code: str,
        mode: str,
    ) -> TranscriptionResult:
        assert self._client is not None
        t0 = time.perf_counter()
        duration_s = len(pcm_int16) / float(sample_rate * 2)
        wav_bytes = pcm_to_wav_bytes(pcm_int16, sample_rate=sample_rate)

        headers = {"api-subscription-key": api_key}
        files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
        form_data = {
            "model": self._model,
            "language_code": language_code,
            "mode": mode,
        }

        resp = await self._client.post(
            "/speech-to-text",
            headers=headers,
            files=files,
            data=form_data,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code in (401, 403):
            raise RuntimeError(
                "Sarvam Saaras STT authentication failed (HTTP "
                f"{resp.status_code}). Verify SARVAM_API_KEY in .env."
            )
        if resp.status_code >= 400:
            detail = (resp.text or "").strip()[:300]
            raise RuntimeError(
                f"Sarvam Saaras STT request failed (HTTP {resp.status_code}): {detail}"
            )

        payload = resp.json()
        transcript = str(payload.get("transcript") or payload.get("text") or "").strip()
        detected_raw = payload.get("language_code") or payload.get("language") or language_code
        detected_lang = normalize_language_code(str(detected_raw)) if detected_raw else "unknown"

        return TranscriptionResult(
            text=transcript,
            language=detected_lang,
            duration_s=round(duration_s, 3),
            latency_ms=round(elapsed_ms, 1),
            provider=self.name,
            mode=mode,
        )

    def _build_ws_uri(self, *, sample_rate: int, language_code: str, mode: str) -> str:
        params = {
            "model": self._model,
            "language-code": language_code,
            "mode": mode,
            "sample_rate": str(sample_rate),
            "input_audio_codec": "wav",
        }
        if self._high_vad_sensitivity:
            params["high_vad_sensitivity"] = "true"
        sep = "&" if "?" in self._ws_url else "?"
        return f"{self._ws_url}{sep}{urllib.parse.urlencode(params)}"

    async def stream_transcribe_ws(
        self,
        pcm_chunks: AsyncIterator[bytes],
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        mode: str | None = None,
        cancel: asyncio.Event | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream PCM audio chunks to ``wss://api.sarvam.ai/speech-to-text/ws`` for live captions.

        Yields dicts with keys ``text``, ``language_code``, ``is_final``, and ``raw``.
        """
        api_key = self._require_api_key()
        lang_code = self._effective_language(language)
        eff_mode = self._effective_mode(mode)
        sr = max(8000, int(sample_rate))
        ws_uri = self._build_ws_uri(sample_rate=sr, language_code=lang_code, mode=eff_mode)

        headers = {"Api-Subscription-Key": api_key}
        hdr_kwarg = _ws_header_kwarg(websockets.connect)
        connect_kwargs: dict[str, Any] = {
            hdr_kwarg: headers,
            "open_timeout": min(15.0, self._timeout_s),
        }

        async with websockets.connect(ws_uri, **connect_kwargs) as ws:
            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
            send_error: list[BaseException] = []

            async def _sender() -> None:
                try:
                    async for chunk in pcm_chunks:
                        if cancel is not None and cancel.is_set():
                            break
                        if not chunk:
                            continue
                        wav_chunk = pcm_to_wav_bytes(chunk, sample_rate=sr)
                        msg = {
                            "audio": {
                                "data": base64.b64encode(wav_chunk).decode("ascii"),
                                "sample_rate": str(sr),
                                "encoding": "audio/wav",
                            }
                        }
                        await ws.send(json.dumps(msg))
                    if cancel is None or not cancel.is_set():
                        await ws.send(json.dumps({"type": "flush"}))
                except Exception as exc:
                    send_error.append(exc)

            async def _receiver() -> None:
                try:
                    async for raw_msg in ws:
                        if cancel is not None and cancel.is_set():
                            break
                        if isinstance(raw_msg, bytes):
                            raw_msg = raw_msg.decode("utf-8", errors="replace")
                        try:
                            data = json.loads(raw_msg)
                        except ValueError:
                            continue
                        if not isinstance(data, dict):
                            continue
                        ev_type = str(data.get("type") or "").strip().lower()
                        inner = data.get("data") if isinstance(data.get("data"), dict) else data
                        transcript = str(
                            inner.get("transcript") or inner.get("text") or ""
                        ).strip()
                        det_lang = str(
                            inner.get("language_code") or inner.get("language") or lang_code
                        ).strip()
                        is_final = ev_type in ("data", "final", "transcript") and bool(
                            inner.get("is_final", ev_type != "partial")
                        )
                        if transcript:
                            await queue.put(
                                {
                                    "text": transcript,
                                    "language_code": normalize_language_code(det_lang),
                                    "is_final": is_final,
                                    "raw": data,
                                }
                            )
                        if ev_type == "error":
                            err_msg = str(inner.get("error") or inner.get("message") or data)
                            raise RuntimeError(f"Saaras WS error: {err_msg}")
                        if ev_type == "event" and str(inner.get("event_type") or "") == "final":
                            break
                finally:
                    await queue.put(None)

            send_task = asyncio.create_task(_sender())
            recv_task = asyncio.create_task(_receiver())
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        break
                    item = await queue.get()
                    if item is None:
                        break
                    yield item
                await send_task
                if send_error:
                    raise send_error[0]
            finally:
                for task in (send_task, recv_task):
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except (asyncio.CancelledError, Exception):
                            pass

    async def transcribe_pcm_ws(
        self,
        pcm_int16: bytes,
        sample_rate: int = 16000,
        *,
        language: str | None = None,
        mode: str | None = None,
        chunk_bytes: int = 32000,
    ) -> TranscriptionResult:
        """Transcribe a complete PCM buffer over Saaras WebSocket streaming."""
        t0 = time.perf_counter()
        sr = max(8000, int(sample_rate))
        duration_s = len(pcm_int16) / float(sr * 2)
        lang_code = self._effective_language(language)
        eff_mode = self._effective_mode(mode)

        async def _chunk_iter() -> AsyncIterator[bytes]:
            step = max(2, chunk_bytes - (chunk_bytes % 2))
            for idx in range(0, len(pcm_int16), step):
                yield pcm_int16[idx : idx + step]

        finals: list[str] = []
        last_partial = ""
        detected_lang = lang_code

        async for ev in self.stream_transcribe_ws(
            _chunk_iter(), sample_rate=sr, language=lang_code, mode=eff_mode
        ):
            txt = str(ev.get("text") or "").strip()
            if ev.get("language_code"):
                detected_lang = str(ev["language_code"])
            if ev.get("is_final") and txt:
                finals.append(txt)
            elif txt:
                last_partial = txt

        text = " ".join(finals).strip() or last_partial
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TranscriptionResult(
            text=text,
            language=detected_lang,
            duration_s=round(duration_s, 3),
            latency_ms=round(elapsed_ms, 1),
            provider=self.name,
            mode=eff_mode,
        )


def create_module() -> STTModule:
    return SaarasSTTModule()
