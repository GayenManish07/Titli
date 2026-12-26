"""Unit tests for Sarvam AI Saaras v4 STT module (offline mocked HTTP & WS)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import wave
from typing import Any

import httpx
import pytest

from conftest import (
    TEST_SARVAM_KEY,
    FakeWebSocket,
    FakeWSConnector,
    make_mock_httpx_client,
    make_sine_pcm_int16,
)
from modules.stt.sarvam_saaras.module import SaarasSTTModule, pcm_to_wav_bytes


def test_pcm_to_wav_bytes_encodes_valid_16khz_mono_riff() -> None:
    pcm = make_sine_pcm_int16(0.2, sample_rate=16000)
    wav_data = pcm_to_wav_bytes(pcm, sample_rate=16000)

    assert wav_data[:4] == b"RIFF"
    assert wav_data[8:12] == b"WAVE"
    with wave.open(io.BytesIO(wav_data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.readframes(wf.getnframes()) == pcm


def test_pcm_to_wav_bytes_trims_odd_trailing_byte() -> None:
    pcm = make_sine_pcm_int16(0.05, sample_rate=16000)
    wav_data = pcm_to_wav_bytes(pcm + b"\x7f", sample_rate=16000)
    with wave.open(io.BytesIO(wav_data), "rb") as wf:
        assert wf.readframes(wf.getnframes()) == pcm


def test_saaras_rest_payload_and_language_extraction() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["api_key"] = request.headers.get("api-subscription-key")
        captured["content_type"] = request.headers.get("content-type", "")
        captured["body"] = request.read()
        return httpx.Response(
            200,
            json={
                "transcript": "Kal morning 9 baje meeting schedule kar do.",
                "language_code": "hi-IN",
            },
        )

    async def _run() -> None:
        mod = SaarasSTTModule()
        await mod.load(
            {
                "api_key": TEST_SARVAM_KEY,
                "model": "saaras:v4",
                "language_code": "unknown",
                "mode": "codemix",
            }
        )
        assert mod.is_ready() is True
        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(handler)

        pcm = make_sine_pcm_int16(0.3, sample_rate=16000)
        res = await mod.transcribe_pcm(pcm, sample_rate=16000)

        assert res.text == "Kal morning 9 baje meeting schedule kar do."
        assert res.language == "hi-IN"
        assert res.provider == "sarvam_saaras"
        assert res.mode == "codemix"
        assert res.duration_s == pytest.approx(0.3, abs=0.01)
        assert res.latency_ms >= 0.0

        assert captured["method"] == "POST"
        assert captured["path"] == "/speech-to-text"
        assert captured["api_key"] == TEST_SARVAM_KEY
        assert "multipart/form-data" in captured["content_type"]

        raw_body: bytes = captured["body"]
        assert b'name="model"' in raw_body and b"saaras:v4" in raw_body
        assert b'name="mode"' in raw_body and b"codemix" in raw_body
        assert b'name="language_code"' in raw_body and b"unknown" in raw_body
        assert b'filename="audio.wav"' in raw_body
        assert b"RIFF" in raw_body and b"WAVE" in raw_body
        await mod.unload()

    asyncio.run(_run())


def test_saaras_language_normalization_and_empty_pcm() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"transcript": "Vanakkam da", "language_code": "ta"})

    async def _run() -> None:
        mod = SaarasSTTModule()
        await mod.load({"api_key": TEST_SARVAM_KEY, "mode": "invalid_mode"})
        # Invalid mode falls back cleanly to codemix
        assert mod._mode == "codemix"
        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(handler)

        empty_res = await mod.transcribe_pcm(b"", sample_rate=16000)
        assert empty_res.text == ""
        assert empty_res.language == "unknown"
        assert empty_res.duration_s == 0.0

        pcm = make_sine_pcm_int16(0.1, sample_rate=16000)
        res = await mod.transcribe_pcm(pcm, sample_rate=16000, language="tamil", mode="translit")
        assert res.text == "Vanakkam da"
        assert res.language == "ta-IN"
        assert res.mode == "translit"
        await mod.unload()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "bad_key",
    ["", "   ", "your_sarvam_api_key_here", "<SARVAM_KEY>", "${SARVAM_API_KEY}"],
)
def test_saaras_placeholder_key_detection(bad_key: str) -> None:
    async def _run() -> None:
        mod = SaarasSTTModule()
        await mod.load({"api_key": bad_key})
        assert mod.is_ready() is False
        pcm = make_sine_pcm_int16(0.1, sample_rate=16000)
        with pytest.raises(RuntimeError, match="SARVAM_API_KEY"):
            await mod.transcribe_pcm(pcm, sample_rate=16000)
        await mod.unload()

    asyncio.run(_run())


def test_saaras_http_auth_and_server_errors() -> None:
    def handler_401(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "Unauthorized"})

    def handler_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Upstream failure")

    async def _run() -> None:
        mod = SaarasSTTModule()
        await mod.load({"api_key": TEST_SARVAM_KEY})
        pcm = make_sine_pcm_int16(0.1, sample_rate=16000)

        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(handler_401)
        with pytest.raises(RuntimeError, match="authentication failed"):
            await mod.transcribe_pcm(pcm)

        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(handler_500)
        with pytest.raises(RuntimeError, match="HTTP 500"):
            await mod.transcribe_pcm(pcm)

        await mod.unload()

    asyncio.run(_run())


def test_saaras_ws_streaming_and_rest_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ws = FakeWebSocket(
        incoming=[
            json.dumps(
                {
                    "type": "partial",
                    "data": {"transcript": "Aaj mausam", "language_code": "hi-IN"},
                }
            ),
            json.dumps(
                {
                    "type": "data",
                    "data": {
                        "transcript": "Aaj mausam kaisa hai?",
                        "language_code": "hi-IN",
                        "is_final": True,
                    },
                }
            ),
            json.dumps({"type": "event", "data": {"event_type": "final"}}),
        ]
    )
    connector = FakeWSConnector([fake_ws])
    monkeypatch.setattr("modules.stt.sarvam_saaras.module.websockets.connect", connector)

    async def _run() -> None:
        mod = SaarasSTTModule()
        await mod.load({"api_key": TEST_SARVAM_KEY, "use_websocket": True})
        pcm = make_sine_pcm_int16(0.2, sample_rate=16000)
        res = await mod.transcribe_pcm(pcm, sample_rate=16000)

        assert res.text == "Aaj mausam kaisa hai?"
        assert res.language == "hi-IN"
        assert len(connector.calls) == 1
        assert "model=saaras%3Av4" in connector.calls[0]["uri"]
        assert any("audio" in msg for msg in fake_ws.sent_json)
        assert any(msg.get("type") == "flush" for msg in fake_ws.sent_json)
        # Validate encoded audio frame is valid base64 WAV
        audio_msg = next(msg for msg in fake_ws.sent_json if "audio" in msg)
        decoded_wav = base64.b64decode(audio_msg["audio"]["data"])
        assert decoded_wav[:4] == b"RIFF"

        # Now force WS failure and verify automatic fallback to REST
        bad_connector = FakeWSConnector([RuntimeError("WS offline")])
        monkeypatch.setattr("modules.stt.sarvam_saaras.module.websockets.connect", bad_connector)
        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(
            lambda _req: httpx.Response(
                200, json={"transcript": "Fallback works", "language_code": "en-IN"}
            )
        )
        res_fb = await mod.transcribe_pcm(pcm, sample_rate=16000)
        assert res_fb.text == "Fallback works"
        assert res_fb.language == "en-IN"
        await mod.unload()

    asyncio.run(_run())
