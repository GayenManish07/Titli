"""OpenAI-compatible audio endpoints (/v1/audio/speech, /v1/audio/transcriptions)
plus modular voice, engine, language, and health management routes.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from .audio_utils import decode_audio_to_pcm16k, encode_pcm_for_http
from .config import SARVAM_LANGUAGES, normalize_language_code
from .registry import ModuleRegistry

logger = logging.getLogger(__name__)
router = APIRouter()


class SpeechRequest(BaseModel):
    model: str = "bulbul:v4-flash"
    input: str = Field(..., min_length=1)
    voice: str = "default"
    response_format: str = "wav"
    speed: float | None = Field(default=None, ge=0.25, le=4.0)
    language_code: str | None = None
    style: str | None = None


class SelectVoiceRequest(BaseModel):
    voice: str


class SelectEngineRequest(BaseModel):
    tts: str | None = None
    stt: str | None = None
    wake: str | None = None
    agent: str | None = None
    voice: str | None = None


def _reg(request: Request) -> ModuleRegistry:
    return request.app.state.registry


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    reg = _reg(request)
    cfg = request.app.state.config
    tts_status = {name: mod.is_ready() for name, mod in reg.tts_engines.items()}
    stt_status = {name: mod.is_ready() for name, mod in reg.stt_engines.items()}
    wake_status = {name: mod.is_ready() for name, mod in reg.wake_engines.items()}
    agent_status = {name: mod.is_ready() for name, mod in reg.agent_backends.items()}
    return {
        "ok": True,
        "sarvam_configured": cfg.sarvam_configured,
        "hermes_configured": cfg.hermes_configured,
        "active_voice": reg.active_voice_id,
        "active_tts": reg.active_tts_name,
        "active_stt": reg.active_stt_name,
        "active_wake": reg.active_wake_name,
        "active_agent": reg.active_agent_name,
        "engines": {
            "tts": tts_status,
            "stt": stt_status,
            "wake": wake_status,
            "agent": agent_status,
        },
        "voices": [v.to_public_dict() for v in reg.voices.values()],
    }


@router.get("/v1/languages")
async def list_languages(request: Request) -> dict[str, Any]:
    """Return Sarvam AI supported Indian languages (11 Bulbul TTS + 22 Saaras STT)."""
    cfg = request.app.state.config
    tts_langs = [lang for lang in SARVAM_LANGUAGES if lang.get("tts")]
    stt_langs = [lang for lang in SARVAM_LANGUAGES if lang.get("stt") and lang["code"] != "unknown"]
    return {
        "default_stt_language": str(cfg.stt.get("language") or "unknown"),
        "default_stt_mode": str(cfg.stt.get("mode") or "codemix"),
        "tts_count": len(tts_langs),
        "stt_count": len(stt_langs),
        "languages": SARVAM_LANGUAGES,
        "tts_languages": tts_langs,
        "stt_languages": stt_langs,
    }


@router.get("/v1/voices")
async def list_voices(request: Request) -> dict[str, Any]:
    reg = _reg(request)
    return {
        "active": reg.active_voice_id,
        "voices": [v.to_public_dict() for v in reg.voices.values()],
    }


@router.post("/v1/voices/select")
async def select_voice(payload: SelectVoiceRequest, request: Request) -> dict[str, Any]:
    reg = _reg(request)
    try:
        voice = reg.set_active_voice(payload.voice)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "active": voice.id, "voice": voice.to_public_dict()}


@router.post("/v1/voices/reload")
async def reload_voices(request: Request) -> dict[str, Any]:
    reg = _reg(request)
    voices = await reg.reload_voices()
    return {
        "ok": True,
        "active": reg.active_voice_id,
        "voices": [v.to_public_dict() for v in voices.values()],
    }


@router.get("/v1/engines")
async def list_engines(request: Request) -> dict[str, Any]:
    reg = _reg(request)
    return {
        "tts": {
            "active": reg.active_tts_name,
            "engines": [
                {"name": k, "ready": m.is_ready(), "sample_rate": m.sample_rate}
                for k, m in reg.tts_engines.items()
            ],
        },
        "stt": {
            "active": reg.active_stt_name,
            "engines": [{"name": k, "ready": m.is_ready()} for k, m in reg.stt_engines.items()],
        },
        "wake": {
            "active": reg.active_wake_name,
            "engines": [{"name": k, "ready": m.is_ready()} for k, m in reg.wake_engines.items()],
        },
        "agent": {
            "active": reg.active_agent_name,
            "engines": [{"name": k, "ready": m.is_ready()} for k, m in reg.agent_backends.items()],
        },
    }


@router.post("/v1/engines/select")
async def select_engines(payload: SelectEngineRequest, request: Request) -> dict[str, Any]:
    reg = _reg(request)
    try:
        if payload.voice:
            reg.set_active_voice(payload.voice)
        if payload.tts:
            await reg.switch_tts(payload.tts)
        if payload.stt:
            await reg.switch_stt(payload.stt)
        if payload.wake:
            await reg.switch_wake(payload.wake)
        if payload.agent:
            await reg.switch_agent(payload.agent)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "ok": True,
        "active_voice": reg.active_voice_id,
        "active_tts": reg.active_tts_name,
        "active_stt": reg.active_stt_name,
        "active_wake": reg.active_wake_name,
        "active_agent": reg.active_agent_name,
    }


@router.post("/v1/audio/speech")
async def create_speech(payload: SpeechRequest, request: Request) -> Response:
    """OpenAI-compatible TTS endpoint backed by Sarvam Bulbul (or any registered TTSModule).

    When ``response_format == "pcm"``, streams raw 24 kHz int16 LE mono PCM chunks directly
    with ``X-Audio-Sample-Rate`` header for minimal Time-To-First-Audio.
    """
    reg = _reg(request)
    text = payload.input.strip()
    if not text:
        raise HTTPException(status_code=400, detail="input text must be non-empty")

    try:
        engine, voice = reg.resolve_tts(payload.voice)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    fmt = (payload.response_format or "wav").lower().strip()
    lang_code = normalize_language_code(payload.language_code) if payload.language_code else None
    if lang_code == "unknown":
        lang_code = None

    if fmt == "pcm":
        cancel = asyncio.Event()

        async def _pcm_stream():
            t0 = time.perf_counter()
            first = True
            try:
                async for chunk in engine.stream_pcm(
                    text,
                    voice,
                    speed=payload.speed,
                    cancel=cancel,
                    language_code=lang_code,
                    style=payload.style,
                ):
                    if await request.is_disconnected():
                        cancel.set()
                        break
                    if first:
                        first = False
                        logger.debug(
                            "TTS stream TTFA=%.0f ms (engine=%s, voice=%s, lang=%s, chars=%d)",
                            (time.perf_counter() - t0) * 1000.0,
                            engine.name,
                            voice.id,
                            lang_code or voice.language,
                            len(text),
                        )
                    yield chunk
            finally:
                cancel.set()

        headers = {
            "X-Audio-Sample-Rate": str(engine.sample_rate),
            "X-Voice-Id": voice.id,
            "X-Voice-Engine": engine.name,
            "Cache-Control": "no-store",
        }
        return StreamingResponse(
            _pcm_stream(),
            media_type=f"audio/pcm; rate={engine.sample_rate}",
            headers=headers,
        )

    try:
        pcm = await engine.synthesize_pcm(
            text,
            voice,
            speed=payload.speed,
            language_code=lang_code,
            style=payload.style,
        )
        data, content_type = await asyncio.to_thread(encode_pcm_for_http, pcm, engine.sample_rate, fmt)
    except Exception as exc:
        logger.exception("TTS synthesis failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Speech synthesis failed: {exc}") from exc

    return Response(
        content=data,
        media_type=content_type,
        headers={
            "X-Audio-Sample-Rate": str(engine.sample_rate),
            "X-Voice-Id": voice.id,
            "X-Voice-Engine": engine.name,
        },
    )


@router.post("/v1/audio/transcriptions")
async def create_transcription(
    request: Request,
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
) -> dict[str, Any]:
    """OpenAI-compatible STT upload endpoint backed by the active STTModule (Sarvam Saaras)."""
    reg = _reg(request)
    try:
        stt = reg.get_stt()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload")

    try:
        pcm_16k = await asyncio.to_thread(decode_audio_to_pcm16k, raw, file.filename or "clip.wav")
        lang_arg = normalize_language_code(language) if language else None
        res = await stt.transcribe_pcm(pcm_16k, 16000, language=lang_arg, prompt=prompt)
    except Exception as exc:
        logger.exception("STT transcription failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc

    return {
        "text": res.text,
        "language": res.language,
        "duration": res.duration_s,
        "latency_ms": round(res.latency_ms, 1),
        "provider": res.provider or stt.name,
        "mode": res.mode,
    }
