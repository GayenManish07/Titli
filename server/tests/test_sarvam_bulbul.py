"""Unit tests for Sarvam AI Bulbul v4 Flash / v3 TTS module (offline mocked WS & HTTP)."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx
import pytest

from conftest import (
    TEST_SARVAM_KEY,
    FakeWebSocket,
    FakeWSConnector,
    make_mock_httpx_client,
    make_sine_pcm_int16,
    make_wav_bytes,
)
from hermes_sarvam.config import SARVAM_TTS_LANGUAGE_CODES
from hermes_sarvam.interfaces.tts import VoiceProfile
from modules.tts.sarvam_bulbul.module import (
    BULBUL_V3_SPEAKERS,
    FRAME_BYTES,
    BulbulTTSModule,
    wav_bytes_to_pcm_int16,
)


def _sample_voice() -> VoiceProfile:
    return VoiceProfile(
        id="test_hinglish",
        display_name="Test Hinglish",
        engine="sarvam_bulbul",
        language="hi-IN",
        params={
            "model": "bulbul:v4-flash",
            "speaker": "shubh_enhi_ads",
            "speakers_by_language": {
                "hi-IN": {"model": "bulbul:v4-flash", "speaker": "shubh_enhi_ads"},
                "en-IN": {"model": "bulbul:v4-flash", "speaker": "simran_en_customer"},
                "ta-IN": {"model": "bulbul:v3", "speaker": "kavya"},
                "bn-IN": {"model": "bulbul:v3", "speaker": "rohan"},
            },
            "styles": {
                "warm": {
                    "pace": 0.96,
                    "speakers_by_language": {
                        "hi-IN": {"model": "bulbul:v3", "speaker": "ritu"},
                        "en-IN": {"model": "bulbul:v4-flash", "speaker": "simran_en_customer"},
                    },
                },
                "playful": {"pace": 1.08, "temperature": 0.78},
            },
        },
    )


def test_bulbul_ws_protocol_and_4096_byte_framing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build 10,000 bytes of raw 24 kHz int16 PCM split across 2 unaligned WS audio frames
    pcm_total = make_sine_pcm_int16(10000 / 48000.0, sample_rate=24000)[:10000]
    assert len(pcm_total) == 10000
    part1, part2 = pcm_total[:5000], pcm_total[5000:]

    fake_ws = FakeWebSocket(
        incoming=[
            json.dumps({"type": "audio", "data": {"audio": base64.b64encode(part1).decode("ascii")}}),
            json.dumps({"type": "audio", "data": {"audio": base64.b64encode(part2).decode("ascii")}}),
            json.dumps({"type": "event", "data": {"event_type": "final"}}),
        ]
    )
    connector = FakeWSConnector([fake_ws])
    monkeypatch.setattr("modules.tts.sarvam_bulbul.module.websockets.connect", connector)

    async def _run() -> None:
        voice = _sample_voice()
        mod = BulbulTTSModule()
        await mod.load({"api_key": TEST_SARVAM_KEY, "min_buffer_size": 50}, {voice.id: voice})
        assert mod.is_ready() is True

        chunks: list[bytes] = []
        async for frame in mod.stream_pcm("Namaste India!", voice, language_code="hi-IN"):
            chunks.append(frame)

        # Verify URI query and auth header
        assert len(connector.calls) == 1
        uri = connector.calls[0]["uri"]
        assert "model=bulbul%3Av4-flash" in uri
        assert "send_completion_event=true" in uri
        kwargs = connector.calls[0]["kwargs"]
        hdrs = kwargs.get("additional_headers") or kwargs.get("extra_headers") or {}
        assert hdrs.get("Api-Subscription-Key") == TEST_SARVAM_KEY

        # Verify exact WS JSON protocol: config -> text -> flush
        assert len(fake_ws.sent_json) == 3
        cfg_msg, text_msg, flush_msg = fake_ws.sent_json
        assert cfg_msg["type"] == "config"
        assert cfg_msg["data"]["output_audio_codec"] == "linear16"
        assert cfg_msg["data"]["speech_sample_rate"] == "24000"
        assert cfg_msg["data"]["language_code"] == "hi-IN"
        assert cfg_msg["data"]["speaker"] == "shubh_enhi_ads"
        assert cfg_msg["data"]["min_buffer_size"] == 50

        assert text_msg == {"type": "text", "data": {"text": "Namaste India!"}}
        assert flush_msg == {"type": "flush"}

        # Verify clean 4096-byte even framing + remainder flush
        assert [len(c) for c in chunks] == [FRAME_BYTES, FRAME_BYTES, 10000 - 2 * FRAME_BYTES]
        assert all((len(c) % 2) == 0 for c in chunks)
        assert b"".join(chunks) == pcm_total
        await mod.unload()

    asyncio.run(_run())


def test_bulbul_ws_barge_in_cancel_stops_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    frame_a = b"\x01\x02" * (FRAME_BYTES // 2)
    frame_b = b"\x03\x04" * (FRAME_BYTES // 2)
    frame_c = b"\x05\x06" * (FRAME_BYTES // 2)

    fake_ws = FakeWebSocket(
        incoming=[
            json.dumps({"type": "audio", "data": {"audio": base64.b64encode(frame_a).decode("ascii")}}),
            json.dumps({"type": "audio", "data": {"audio": base64.b64encode(frame_b).decode("ascii")}}),
            json.dumps({"type": "audio", "data": {"audio": base64.b64encode(frame_c).decode("ascii")}}),
            json.dumps({"type": "event", "data": {"event_type": "final"}}),
        ],
        recv_delay_s=0.01,
    )
    connector = FakeWSConnector([fake_ws])
    monkeypatch.setattr("modules.tts.sarvam_bulbul.module.websockets.connect", connector)

    async def _run() -> None:
        voice = _sample_voice()
        mod = BulbulTTSModule()
        await mod.load({"api_key": TEST_SARVAM_KEY}, {voice.id: voice})

        # 1. Pre-cancelled event yields zero frames without opening WS
        pre_cancel = asyncio.Event()
        pre_cancel.set()
        pre_frames = [f async for f in mod.stream_pcm("Hello", voice, cancel=pre_cancel)]
        assert pre_frames == []
        assert len(connector.calls) == 0

        # 2. Mid-stream cancel after first 4096-byte frame stops immediately
        cancel = asyncio.Event()
        got: list[bytes] = []
        async for chunk in mod.stream_pcm("Long sentence here", voice, cancel=cancel):
            got.append(chunk)
            cancel.set()

        assert got == [frame_a]
        await mod.unload()

    asyncio.run(_run())


def test_bulbul_http_stream_and_rest_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force WS to fail before first audio
    monkeypatch.setattr(
        "modules.tts.sarvam_bulbul.module.websockets.connect",
        FakeWSConnector([RuntimeError("WS blocked"), RuntimeError("WS blocked again")]),
    )

    pcm_24k = make_sine_pcm_int16(0.2, sample_rate=24000)
    http_calls: list[dict[str, Any]] = []

    def stream_ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        http_calls.append({"path": request.url.path, "headers": dict(request.headers), "body": body})
        if request.url.path == "/text-to-speech/stream":
            return httpx.Response(200, content=pcm_24k)
        return httpx.Response(404)

    def rest_fallback_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        http_calls.append({"path": request.url.path, "headers": dict(request.headers), "body": body})
        if request.url.path == "/text-to-speech/stream":
            return httpx.Response(503, text="Stream unavailable")
        if request.url.path == "/text-to-speech":
            # Return a 16 kHz WAV to also verify automatic resampling to 24 kHz
            pcm_16k = make_sine_pcm_int16(0.1, sample_rate=16000)
            wav_16k = make_wav_bytes(pcm_16k, sample_rate=16000)
            return httpx.Response(200, json={"audios": [base64.b64encode(wav_16k).decode("ascii")]})
        return httpx.Response(404)

    async def _run() -> None:
        voice = _sample_voice()
        mod = BulbulTTSModule()
        await mod.load({"api_key": TEST_SARVAM_KEY}, {voice.id: voice})

        # Fallback 1: WS fails -> HTTP stream succeeds
        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(stream_ok_handler)
        out_stream = await mod.synthesize_pcm("Fallback test", voice, language_code="en-IN")
        assert out_stream == pcm_24k
        assert http_calls[-1]["path"] == "/text-to-speech/stream"
        assert http_calls[-1]["body"]["output_audio_codec"] == "linear16"
        assert http_calls[-1]["body"]["speech_sample_rate"] == 24000
        assert http_calls[-1]["body"]["speaker"] == "simran_en_customer"

        # Fallback 2: WS + HTTP stream both fail -> REST base64 WAV succeeds & resamples to 24 kHz
        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(rest_fallback_handler)
        out_rest = await mod.synthesize_pcm("REST fallback test", voice, language_code="ta-IN")
        assert len(out_rest) == 4800  # 0.1s * 24000 Hz * 2 bytes/sample
        assert len(out_rest) % 2 == 0
        assert http_calls[-1]["path"] == "/text-to-speech"
        assert http_calls[-1]["body"]["inputs"] == ["REST fallback test"]
        assert http_calls[-1]["body"]["model"] == "bulbul:v3"
        assert http_calls[-1]["body"]["speaker"] == "kavya"
        await mod.unload()

    asyncio.run(_run())


def test_bulbul_dynamic_language_and_style_routing_matrix(
    discovered_voices: dict[str, VoiceProfile],
) -> None:
    """Every (language, style) combo on sarvam_hinglish_default resolves to a compatible (model, speaker)."""
    assert "sarvam_hinglish_default" in discovered_voices
    voice = discovered_voices["sarvam_hinglish_default"]

    mod = BulbulTTSModule()
    styles = [None, "warm", "casual", "playful", "thoughtful", "formal"]

    for lang in sorted(SARVAM_TTS_LANGUAGE_CODES):
        for style in styles:
            resolved = mod.resolve_speaker_and_params(voice, language_code=lang, style=style)
            assert resolved["language_code"] == lang
            assert 0.5 <= resolved["pace"] <= 2.0
            assert 0.5 <= resolved["loudness"] <= 2.0
            assert 0.01 <= resolved["temperature"] <= 1.0
            if resolved["model"].startswith("bulbul:v4"):
                assert "_" in resolved["speaker"], f"v4-flash requires persona speaker, got {resolved}"
            else:
                assert resolved["speaker"] in BULBUL_V3_SPEAKERS, f"Invalid v3 speaker: {resolved}"

    # Verify specific routing expectations
    hi_default = mod.resolve_speaker_and_params(voice, language_code="hi-IN")
    assert hi_default["model"] == "bulbul:v4-flash"
    assert hi_default["speaker"] == "shubh_enhi_ads"

    hi_warm = mod.resolve_speaker_and_params(voice, language_code="hi-IN", style="warm")
    assert hi_warm["model"] == "bulbul:v3"
    assert hi_warm["speaker"] == "ritu"

    ta_default = mod.resolve_speaker_and_params(voice, language_code="ta-IN")
    assert ta_default["model"] == "bulbul:v3"
    assert ta_default["speaker"] == "kavya"

    # Pinned model_override="bulbul:v3" strips v4 persona suffix cleanly
    pinned_v3 = mod.resolve_speaker_and_params(
        voice, language_code="hi-IN", model_override="bulbul:v3"
    )
    assert pinned_v3["model"] == "bulbul:v3"
    assert pinned_v3["speaker"] == "shubh"


@pytest.mark.parametrize(
    "bad_key",
    ["", "your_sarvam_api_key_here", "placeholder_key", "<API_KEY>"],
)
def test_bulbul_placeholder_key_detection(bad_key: str) -> None:
    async def _run() -> None:
        voice = _sample_voice()
        mod = BulbulTTSModule()
        await mod.load({"api_key": bad_key}, {voice.id: voice})
        assert mod.is_ready() is False
        with pytest.raises(RuntimeError, match="SARVAM_API_KEY"):
            await mod.synthesize_pcm("Hello", voice)
        await mod.unload()

    asyncio.run(_run())


def test_wav_bytes_to_pcm_int16_downmixes_stereo_and_resamples() -> None:
    mono_16k = make_sine_pcm_int16(0.1, sample_rate=16000)
    # Interleave left/right identical stereo samples
    stereo = b"".join(mono_16k[i : i + 2] * 2 for i in range(0, len(mono_16k), 2))
    wav = make_wav_bytes(stereo, sample_rate=16000, channels=2)
    pcm_24k = wav_bytes_to_pcm_int16(wav, target_sample_rate=24000)
    assert len(pcm_24k) == 4800
    assert len(pcm_24k) % 2 == 0


def test_bulbul_persistent_turn_stream_reuses_single_ws_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pcm1 = make_sine_pcm_int16(0.1, sample_rate=24000)
    pcm2 = make_sine_pcm_int16(0.12, sample_rate=24000)
    pcm3 = make_sine_pcm_int16(0.1, sample_rate=24000)

    # First persistent WS serves clauses 1 & 2, then errors on clause 3 so fallback kicks in
    ws_persistent = FakeWebSocket(
        incoming=[
            json.dumps({"type": "audio", "data": {"audio": base64.b64encode(pcm1).decode("ascii")}}),
            json.dumps({"type": "event", "data": {"event_type": "final"}}),
            json.dumps({"type": "audio", "data": {"audio": base64.b64encode(pcm2).decode("ascii")}}),
            json.dumps({"type": "event", "data": {"event_type": "final"}}),
            RuntimeError("Simulated mid-turn socket drop"),
        ]
    )
    # Fallback fresh WS fails too -> HTTP stream serves clause 3 cleanly
    connector = FakeWSConnector([ws_persistent, RuntimeError("Fresh WS unavailable")])
    monkeypatch.setattr("modules.tts.sarvam_bulbul.module.websockets.connect", connector)

    def http_fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/text-to-speech/stream":
            return httpx.Response(200, content=pcm3)
        return httpx.Response(404)

    async def _run() -> None:
        voice = _sample_voice()
        mod = BulbulTTSModule()
        await mod.load({"api_key": TEST_SARVAM_KEY}, {voice.id: voice})
        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(http_fallback_handler)

        stream = mod.open_turn_stream()
        assert stream is not None
        try:
            out1 = b"".join([f async for f in stream.stream_clause("First sentence.", voice, language_code="hi-IN")])
            out2 = b"".join([f async for f in stream.stream_clause("Second sentence.", voice, language_code="hi-IN")])
            # Only 1 WS connection opened and only 1 config frame sent across both clauses!
            assert len(connector.calls) == 1
            assert [m["type"] for m in ws_persistent.sent_json] == [
                "config",
                "text",
                "flush",
                "text",
                "flush",
            ]
            assert out1 == pcm1
            assert out2 == pcm2

            # Clause 3 drops persistent WS & fresh WS -> recovers automatically via HTTP stream
            out3 = b"".join([f async for f in stream.stream_clause("Third sentence.", voice, language_code="hi-IN")])
            assert out3 == pcm3
        finally:
            await stream.aclose()
        await mod.unload()

    asyncio.run(_run())


def test_bulbul_zero_audio_ws_falls_back_and_skips_punctuation_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pcm_ok = make_sine_pcm_int16(0.1, sample_rate=24000)
    # WS returns immediate 'final' with zero audio frames
    empty_ws = FakeWebSocket(incoming=[json.dumps({"type": "event", "data": {"event_type": "final"}})])
    connector = FakeWSConnector([empty_ws])
    monkeypatch.setattr("modules.tts.sarvam_bulbul.module.websockets.connect", connector)

    def http_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/text-to-speech/stream":
            return httpx.Response(200, content=pcm_ok)
        return httpx.Response(404)

    async def _run() -> None:
        voice = _sample_voice()
        mod = BulbulTTSModule()
        await mod.load({"api_key": TEST_SARVAM_KEY}, {voice.id: voice})
        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(http_handler)

        # Punctuation/emoji-only text returns empty immediately without touching WS or HTTP
        empty_out = await mod.synthesize_pcm("... ✨ —", voice, language_code="hi-IN")
        assert empty_out == b""
        assert len(connector.calls) == 0

        # Real text where WS returns 0 audio falls back cleanly to HTTP stream
        recovered = await mod.synthesize_pcm("Namaste!", voice, language_code="hi-IN")
        assert recovered == pcm_ok
        assert len(connector.calls) == 1
        await mod.unload()

    asyncio.run(_run())
