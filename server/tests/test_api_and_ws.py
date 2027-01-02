"""Integration tests for FastAPI REST endpoints, Bearer/WS auth, CSWSH, and full /ws/voice lifecycle."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import wave
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from conftest import (
    TEST_HUB_KEY,
    TEST_SARVAM_KEY,
    make_mock_httpx_client,
    make_silence_pcm_int16,
    make_sine_pcm_int16,
    make_wav_bytes,
)
from hermes_sarvam.app import create_app
from hermes_sarvam.interfaces.agent import AgentBackend, AgentEvent, AgentEventType
from hermes_sarvam.interfaces.stt import STTModule, TranscriptionResult
from hermes_sarvam.interfaces.tts import TTSModule, VoiceProfile
from hermes_sarvam.registry import ModuleRegistry


class _MockSTT(STTModule):
    name = "sarvam_saaras"

    def __init__(self, text: str = "Kal meeting schedule kar do", language: str = "hi-IN") -> None:
        self.reply_text = text
        self.reply_language = language
        self.calls: list[dict[str, Any]] = []

    async def load(self, config: dict[str, Any]) -> None:
        return None

    def is_ready(self) -> bool:
        return True

    async def transcribe_pcm(
        self,
        pcm_int16: bytes,
        sample_rate: int = 16000,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> TranscriptionResult:
        self.calls.append(
            {"bytes": len(pcm_int16), "sample_rate": sample_rate, "language": language, "prompt": prompt}
        )
        return TranscriptionResult(
            text=self.reply_text,
            language=self.reply_language,
            duration_s=round(len(pcm_int16) / float(sample_rate * 2), 3),
            latency_ms=42.5,
            provider=self.name,
            mode="codemix",
        )


class _MockTTS(TTSModule):
    name = "sarvam_bulbul"
    sample_rate = 24000
    channels = 1
    sample_width = 2

    def __init__(self, *, frame_count: int = 3, delay_s: float = 0.0) -> None:
        self.frame_count = frame_count
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []
        self.last_cancel: asyncio.Event | None = None
        self.was_cancelled = False

    async def load(self, config: dict[str, Any], voices: dict[str, VoiceProfile]) -> None:
        return None

    def is_ready(self) -> bool:
        return True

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
        self.calls.append(
            {
                "text": text,
                "voice": voice.id,
                "speed": speed,
                "language_code": language_code,
                "style": style,
            }
        )
        self.last_cancel = cancel
        frame = make_sine_pcm_int16(4096 / 48000.0, sample_rate=24000)[:4096]
        for _ in range(self.frame_count):
            if cancel is not None and cancel.is_set():
                self.was_cancelled = True
                return
            yield frame
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)


class _MockAgent(AgentBackend):
    name = "sarvam_chat"

    def __init__(
        self,
        deltas: list[str] | None = None,
        *,
        delay_s: float = 0.0,
    ) -> None:
        self.deltas = deltas or [
            "[warm] Bilkul, kal subah 9 baje ",
            "meeting schedule kar diya hai।",
        ]
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []
        self.stopped_runs: list[str] = []
        self.approvals: list[dict[str, Any]] = []

    async def load(self, config: dict[str, Any]) -> None:
        return None

    def is_ready(self) -> bool:
        return True

    async def stream_turn(
        self,
        user_text: str,
        *,
        session_id: str | None = None,
        system_prefix: str = "",
        language_code: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        self.calls.append(
            {
                "user_text": user_text,
                "session_id": session_id,
                "system_prefix": system_prefix,
                "language_code": language_code,
            }
        )
        run_id = "mock-run-1"
        yield AgentEvent(type=AgentEventType.RUN_STARTED, run_id=run_id)
        for chunk in self.deltas:
            if run_id in self.stopped_runs:
                break
            yield AgentEvent(type=AgentEventType.TEXT_DELTA, run_id=run_id, text=chunk)
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
        yield AgentEvent(type=AgentEventType.RUN_COMPLETED, run_id=run_id, text="".join(self.deltas))

    async def stop_run(self, run_id: str) -> bool:
        self.stopped_runs.append(run_id)
        return True

    async def respond_approval(
        self,
        run_id: str,
        choice: str,
        *,
        approval_id: str | None = None,
        execution_generation: int | None = None,
    ) -> bool:
        self.approvals.append(
            {
                "run_id": run_id,
                "choice": choice,
                "approval_id": approval_id,
                "execution_generation": execution_generation,
            }
        )
        return True


def _build_mocked_app(
    make_test_hub_config,
    *,
    stt: _MockSTT | None = None,
    tts: _MockTTS | None = None,
    agent: _MockAgent | None = None,
    hub_api_key: str = "",
    sarvam_api_key: str = TEST_SARVAM_KEY,
    default_mode: str = "continuous",
):
    cfg = make_test_hub_config(
        sarvam_api_key=sarvam_api_key,
        hub_api_key=hub_api_key,
        default_mode=default_mode,
        doc_parse_poll_interval_s=0.0,
    )
    reg = ModuleRegistry(cfg)
    mock_stt = stt or _MockSTT()
    mock_tts = tts or _MockTTS()
    mock_agent = agent or _MockAgent()
    reg.stt_engines["sarvam_saaras"] = mock_stt
    reg.tts_engines["sarvam_bulbul"] = mock_tts
    reg.agent_backends["sarvam_chat"] = mock_agent
    reg.agent_backends["hermes_runs"] = _MockAgent(deltas=["Hermes reply"])
    reg.agent_backends["hermes_runs"].name = "hermes_runs"
    app = create_app(cfg, registry=reg, skip_startup_load=True)
    return app, mock_stt, mock_tts, mock_agent


def test_core_rest_discovery_health_voices_engines_languages(make_test_hub_config) -> None:
    cfg = make_test_hub_config(sarvam_api_key="your_sarvam_api_key_here")
    app = create_app(cfg)

    with TestClient(app) as client:
        # /health
        h = client.get("/health")
        assert h.status_code == 200
        hdata = h.json()
        assert hdata["ok"] is True
        assert hdata["sarvam_configured"] is False
        assert hdata["active_tts"] == "sarvam_bulbul"
        assert hdata["active_stt"] == "sarvam_saaras"
        assert hdata["active_agent"] == "sarvam_chat"
        assert hdata["active_voice"] == "sarvam_hinglish_default"

        # /v1/voices + select + reload
        v = client.get("/v1/voices")
        assert v.status_code == 200
        vids = {item["id"] for item in v.json()["voices"]}
        assert "sarvam_hinglish_default" in vids
        assert "sarvam_tamil" in vids
        assert len(vids) >= 7

        sel = client.post("/v1/voices/select", json={"voice": "sarvam_tamil"})
        assert sel.status_code == 200
        assert sel.json()["active"] == "sarvam_tamil"

        bad_sel = client.post("/v1/voices/select", json={"voice": "nonexistent_voice"})
        assert bad_sel.status_code == 404

        rel = client.post("/v1/voices/reload")
        assert rel.status_code == 200
        assert rel.json()["ok"] is True

        # /v1/engines + select
        eng = client.get("/v1/engines")
        assert eng.status_code == 200
        edata = eng.json()
        assert edata["tts"]["active"] == "sarvam_bulbul"
        assert edata["stt"]["active"] == "sarvam_saaras"
        assert {e["name"] for e in edata["agent"]["engines"]} >= {"sarvam_chat", "hermes_runs"}

        sw = client.post("/v1/engines/select", json={"agent": "hermes_runs"})
        assert sw.status_code == 200
        assert sw.json()["active_agent"] == "hermes_runs"

        # /v1/languages
        langs = client.get("/v1/languages")
        assert langs.status_code == 200
        ldata = langs.json()
        assert ldata["tts_count"] == 11
        assert ldata["stt_count"] >= 22
        assert any(item["code"] == "hi-IN" and item["tts"] is True for item in ldata["languages"])
        assert any(item["code"] == "unknown" for item in ldata["languages"])

        # /v1/sarvam/status reports placeholder cleanly and never exposes secrets
        st = client.get("/v1/sarvam/status")
        assert st.status_code == 200
        sdata = st.json()
        assert sdata["sarvam_configured"] is False
        assert sdata["key_status"] == "placeholder"
        assert "your_sarvam_api_key_here" not in st.text

        # Placeholder key blocks translate & doc-parse with 503
        tr_503 = client.post(
            "/v1/sarvam/translate",
            json={"text": "Hello", "target_language_code": "hi-IN"},
        )
        assert tr_503.status_code == 503

        doc_503 = client.post(
            "/v1/sarvam/doc-parse",
            files={"file": ("scan.pdf", b"%PDF-1.4 mock", "application/pdf")},
            data={"language": "hi-IN", "output_format": "md"},
        )
        assert doc_503.status_code == 503


def test_sarvam_status_translate_doc_parse_speech_and_transcriptions(make_test_hub_config) -> None:
    app, mock_stt, mock_tts, _ = _build_mocked_app(make_test_hub_config, sarvam_api_key=TEST_SARVAM_KEY)

    translate_models_tried: list[str] = []

    def sarvam_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/translate":
            body = json.loads(request.read().decode("utf-8"))
            translate_models_tried.append(body["model"])
            # Simulate Mayura rejecting Urdu (422) so fallback to sarvam-translate:v1 is verified
            if body["target_language_code"] == "ur-IN" and body["model"] == "mayura:v1":
                return httpx.Response(422, json={"error": "Language unsupported by mayura:v1"})
            return httpx.Response(
                200,
                json={
                    "translated_text": f"[{body['model']}] translated:{body['input']}",
                    "source_language_code": "en-IN",
                    "request_id": "req-tr-1",
                },
            )
        if path == "/doc-ai/v1/job/parse":
            return httpx.Response(200, json={"job_id": "vjob-7", "status": "pending"})
        if path == "/doc-ai/v1/job/vjob-7/status":
            return httpx.Response(200, json={"job_id": "vjob-7", "status": "completed"})
        if path == "/doc-ai/v1/job/vjob-7/results":
            return httpx.Response(
                200,
                json={"pages": [{"markdown": "# Electricity Bill\nAmount Due: Rs. 1,240"}]},
            )
        return httpx.Response(404)

    mock_http = make_mock_httpx_client(sarvam_handler)
    app.state.sarvam_http_client = mock_http

    with TestClient(app) as client:
        # /v1/sarvam/status with configured key — must NEVER echo the key itself!
        st = client.get("/v1/sarvam/status")
        assert st.status_code == 200
        assert st.json()["sarvam_configured"] is True
        assert st.json()["key_status"] == "configured"
        assert TEST_SARVAM_KEY not in st.text

        # /v1/sarvam/translate happy path (mayura:v1)
        tr = client.post(
            "/v1/sarvam/translate",
            json={"text": "Good evening", "target_language_code": "hi-IN"},
        )
        assert tr.status_code == 200
        assert tr.json()["model"] == "mayura:v1"
        assert "translated:Good evening" in tr.json()["translated_text"]

        # /v1/sarvam/translate automatic fallback to sarvam-translate:v1 on 422 when model omitted
        tr_fb = client.post(
            "/v1/sarvam/translate",
            json={"text": "Welcome", "target_language_code": "ur-IN"},
        )
        assert tr_fb.status_code == 200
        assert tr_fb.json()["model"] == "sarvam-translate:v1"
        assert translate_models_tried[-2:] == ["mayura:v1", "sarvam-translate:v1"]

        # /v1/sarvam/doc-parse happy path + bad extension rejection
        doc_ok = client.post(
            "/v1/sarvam/doc-parse",
            files={"file": ("bill.pdf", b"%PDF-1.4\nbody", "application/pdf")},
            data={"language": "en-IN", "output_format": "md"},
        )
        assert doc_ok.status_code == 200
        assert doc_ok.json()["ok"] is True
        assert "Rs. 1,240" in doc_ok.json()["content"]

        doc_bad = client.post(
            "/v1/sarvam/doc-parse",
            files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        )
        assert doc_bad.status_code == 400

        # /v1/audio/speech (WAV + streaming PCM)
        sp_wav = client.post(
            "/v1/audio/speech",
            json={
                "input": "Namaste Bharat!",
                "voice": "sarvam_hinglish_default",
                "response_format": "wav",
                "language_code": "hi-IN",
                "style": "warm",
            },
        )
        assert sp_wav.status_code == 200
        assert sp_wav.headers["content-type"].startswith("audio/wav")
        assert sp_wav.headers["x-audio-sample-rate"] == "24000"
        with wave.open(io.BytesIO(sp_wav.content), "rb") as wf:
            assert wf.getframerate() == 24000
            assert wf.getnchannels() == 1
        assert mock_tts.calls[-1]["language_code"] == "hi-IN"
        assert mock_tts.calls[-1]["style"] == "warm"

        sp_pcm = client.post(
            "/v1/audio/speech",
            json={"input": "Streaming PCM test", "voice": "default", "response_format": "pcm"},
        )
        assert sp_pcm.status_code == 200
        assert sp_pcm.headers["x-audio-sample-rate"] == "24000"
        assert len(sp_pcm.content) == 3 * 4096

        # /v1/audio/transcriptions
        wav_upload = make_wav_bytes(make_sine_pcm_int16(0.2, sample_rate=16000), sample_rate=16000)
        tr_stt = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("utterance.wav", wav_upload, "audio/wav")},
            data={"language": "unknown"},
        )
        assert tr_stt.status_code == 200
        assert tr_stt.json()["text"] == mock_stt.reply_text
        assert tr_stt.json()["language"] == "hi-IN"
        assert tr_stt.json()["provider"] == "sarvam_saaras"

    asyncio.run(mock_http.aclose())


def test_auth_bearer_ws_4401_and_cswsh_4403(make_test_hub_config) -> None:
    app, _, _, _ = _build_mocked_app(make_test_hub_config, hub_api_key=TEST_HUB_KEY)

    with TestClient(app) as client:
        # /health stays accessible without auth
        assert client.get("/health").status_code == 200

        # Protected REST routes enforce Bearer token
        assert client.get("/v1/voices").status_code == 401
        assert client.get("/v1/voices", headers={"Authorization": "Bearer wrong-key"}).status_code == 401
        assert client.get("/v1/voices", headers={"Authorization": f"Bearer {TEST_HUB_KEY}"}).status_code == 200

        # WS rejects missing or invalid token with 4401
        with pytest.raises(WebSocketDisconnect) as exc_missing:
            with client.websocket_connect("/ws/voice"):
                pass
        assert exc_missing.value.code == 4401

        with pytest.raises(WebSocketDisconnect) as exc_wrong:
            with client.websocket_connect(
                "/ws/voice",
                subprotocols=["hermes-voice-v1", "hermes-token.wrong-token"],
            ):
                pass
        assert exc_wrong.value.code == 4401

        # WS rejects cross-site Origin even with valid token (CSWSH 4403)
        with pytest.raises(WebSocketDisconnect) as exc_origin:
            with client.websocket_connect(
                "/ws/voice",
                headers={
                    "Authorization": f"Bearer {TEST_HUB_KEY}",
                    "Origin": "https://evil-attacker.example",
                },
            ):
                pass
        assert exc_origin.value.code == 4403

        # WS succeeds with Sec-WebSocket-Protocol token and allowed loopback Origin
        with client.websocket_connect(
            "/ws/voice",
            headers={"Origin": "http://127.0.0.1:5175"},
            subprotocols=["hermes-voice-v1", f"hermes-token.{TEST_HUB_KEY}"],
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["sarvam_configured"] is True


def test_ws_voice_full_turn_lifecycle_language_style_and_playback_done(make_test_hub_config) -> None:
    mock_stt = _MockSTT(text="Vanakkam, inniku weather epdi irukku?", language="ta-IN")
    mock_tts = _MockTTS(frame_count=2)
    mock_agent = _MockAgent(
        deltas=["[warm] Vanakkam! Inniku Chennai la ", "nalla kaathu veesudhu."]
    )
    app, _, _, _ = _build_mocked_app(
        make_test_hub_config,
        stt=mock_stt,
        tts=mock_tts,
        agent=mock_agent,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["active_voice"] == "sarvam_hinglish_default"
            assert ready["active_agent"] == "sarvam_chat"
            assert ready["active_language"] == "unknown"

            # Test set_language + reset to auto-detect ("unknown")
            ws.send_json({"type": "set_language", "language": "bn-IN"})
            lang_changed = ws.receive_json()
            lang_det = ws.receive_json()
            assert lang_changed["type"] == "language_changed"
            assert lang_changed["language"] == "bn-IN"
            assert lang_det["type"] == "language_detected"
            assert lang_det["source"] == "override"

            ws.send_json({"type": "set_language", "language": "unknown"})
            assert ws.receive_json()["language"] == "unknown"
            assert ws.receive_json()["type"] == "language_detected"

            # Test set_agent switch & back to sarvam_chat
            ws.send_json({"type": "set_agent", "agent": "hermes_runs"})
            assert ws.receive_json() == {"type": "agent_changed", "active_agent": "hermes_runs"}
            ws.send_json({"type": "set_agent", "agent": "sarvam_chat"})
            assert ws.receive_json() == {"type": "agent_changed", "active_agent": "sarvam_chat"}

            # Stream voiced 16 kHz PCM + silence to trigger VAD -> Saaras -> SarvamChat -> Bulbul
            voiced = make_sine_pcm_int16(0.16, sample_rate=16000, amplitude=6000)
            silence = make_silence_pcm_int16(0.24, sample_rate=16000)
            ws.send_bytes(voiced)
            ws.send_bytes(silence)

            json_events: list[dict[str, Any]] = []
            pcm_frames: list[bytes] = []
            turn_id = ""
            playback_acked = False

            for _ in range(40):
                msg = ws.receive()
                if msg.get("bytes"):
                    pcm_frames.append(msg["bytes"])
                    continue
                ev = json.loads(msg["text"])
                json_events.append(ev)
                if ev.get("type") == "audio_end":
                    turn_id = ev["turn_id"]
                    ws.send_json({"type": "audio_playback_done", "turn_id": turn_id})
                    playback_acked = True
                elif playback_acked and ev.get("type") == "state" and ev.get("state") == "listening":
                    break

            assert playback_acked is True
            assert len(pcm_frames) >= 2
            assert all(len(f) == 4096 for f in pcm_frames)

            # Verify language_detected & user transcript came from Saaras ("ta-IN")
            user_tr = next(
                e for e in json_events if e.get("type") == "transcript" and e.get("role") == "user"
            )
            assert user_tr["language"] == "ta-IN"
            lang_ev = next(
                e
                for e in json_events
                if e.get("type") == "language_detected" and e.get("source") == "saaras"
            )
            assert lang_ev["language"] == "ta-IN"

            # Verify agent received detected language_code="ta-IN"
            assert mock_agent.calls[-1]["language_code"] == "ta-IN"

            # Verify [warm] leading style tag was stripped from assistant captions AND routed to Bulbul
            final_asst = next(
                e
                for e in reversed(json_events)
                if e.get("type") == "transcript" and e.get("role") == "assistant" and e.get("final")
            )
            assert not final_asst["text"].startswith("[warm]")
            assert final_asst["text"].startswith("Vanakkam!")

            assert len(mock_tts.calls) >= 1
            assert mock_tts.calls[0]["language_code"] == "ta-IN"
            assert mock_tts.calls[0]["style"] == "warm"
            assert not mock_tts.calls[0]["text"].startswith("[warm]")

            audio_start = next(e for e in json_events if e.get("type") == "audio_start")
            assert audio_start["sample_rate"] == 24000
            assert audio_start["language"] == "ta-IN"
            assert audio_start["style"] == "warm"


def test_ws_voice_barge_in_emits_audio_clear_and_stops_run(make_test_hub_config) -> None:
    # Slow TTS & slow agent so the session stays in 'speaking' while loud mic frames arrive
    mock_tts = _MockTTS(frame_count=20, delay_s=0.05)
    mock_agent = _MockAgent(
        deltas=["Pehla lamba vakya jo bolna shuru karega. ", "Doosra vakya bhi aayega. "],
        delay_s=0.04,
    )
    app, _, _, _ = _build_mocked_app(make_test_hub_config, tts=mock_tts, agent=mock_agent)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "text_input", "text": "Batao details", "language": "hi-IN"})

            # Wait until server enters 'speaking' and starts streaming PCM
            entered_speaking = False
            for _ in range(25):
                msg = ws.receive()
                if msg.get("text"):
                    ev = json.loads(msg["text"])
                    if ev.get("type") == "state" and ev.get("state") == "speaking":
                        entered_speaking = True
                        break
            assert entered_speaking is True

            # Send 600 ms of loud speech (> 350 ms grace + 80 ms min_ms) to trigger barge-in
            loud_chunk = make_sine_pcm_int16(0.1, sample_rate=16000, amplitude=10000)
            for _ in range(6):
                ws.send_bytes(loud_chunk)

            seen_clear = False
            seen_barge_listening = False
            for _ in range(40):
                msg = ws.receive()
                if msg.get("bytes"):
                    continue
                ev = json.loads(msg["text"])
                if ev.get("type") == "audio_clear":
                    seen_clear = True
                if ev.get("type") == "state" and ev.get("state") == "listening" and ev.get("barge_in"):
                    seen_barge_listening = True
                    break

            assert seen_clear is True
            assert seen_barge_listening is True
            assert mock_tts.last_cancel is not None and mock_tts.last_cancel.is_set()
            assert "mock-run-1" in mock_agent.stopped_runs


def test_ws_voice_doc_parse_helper(make_test_hub_config) -> None:
    app, _, _, mock_agent = _build_mocked_app(make_test_hub_config, sarvam_api_key=TEST_SARVAM_KEY)

    def vision_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/doc-ai/v1/job/parse":
            return httpx.Response(200, json={"job_id": "ws-doc-1", "status": "completed"})
        if request.url.path == "/doc-ai/v1/job/ws-doc-1/results":
            return httpx.Response(200, json={"markdown": "Receipt: Rs. 250 paid."})
        return httpx.Response(404)

    mock_http = make_mock_httpx_client(vision_handler)
    app.state.sarvam_http_client = mock_http

    with TestClient(app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json(
                {
                    "type": "doc_parse",
                    "filename": "receipt.pdf",
                    "content_base64": base64.b64encode(b"%PDF-1.4\nreceipt").decode("ascii"),
                    "language": "hi-IN",
                    "explain": False,
                }
            )
            events: list[dict[str, Any]] = []
            for _ in range(10):
                ev = ws.receive_json()
                events.append(ev)
                if ev.get("type") == "state" and ev.get("state") == "listening":
                    break

            doc_ev = next(e for e in events if e.get("type") == "doc_parsed")
            assert doc_ev["filename"] == "receipt.pdf"
            assert "Rs. 250 paid" in doc_ev["content"]
            assert mock_agent.calls == []

    asyncio.run(mock_http.aclose())


def test_ws_voice_continues_speaking_after_single_clause_tts_error(make_test_hub_config) -> None:
    """A single transient clause TTS error must NOT drop the remaining spoken sentences."""

    class _FlakySecondClauseTTS(_MockTTS):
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
            self.calls.append({"text": text, "voice": voice.id})
            if len(self.calls) == 2:
                raise RuntimeError("Transient clause 2 socket hiccup")
            frame = make_sine_pcm_int16(4096 / 48000.0, sample_rate=24000)[:4096]
            yield frame

    flaky_tts = _FlakySecondClauseTTS()
    agent = _MockAgent(
        deltas=[
            "First sentence comes through loud and clear. ",
            "Second sentence hits a brief glitch in transit. ",
            "Third sentence still plays completely without stopping midway!",
        ]
    )
    app, _, _, _ = _build_mocked_app(make_test_hub_config, tts=flaky_tts, agent=agent)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "text_input", "text": "Tell me three facts", "language": "en-IN"})

            pcm_frames: list[bytes] = []
            playback_acked = False
            for _ in range(50):
                msg = ws.receive()
                if msg.get("bytes"):
                    pcm_frames.append(msg["bytes"])
                    continue
                ev = json.loads(msg["text"])
                if ev.get("type") == "audio_end":
                    ws.send_json({"type": "audio_playback_done", "turn_id": ev["turn_id"]})
                    playback_acked = True
                elif playback_acked and ev.get("type") == "state" and ev.get("state") == "listening":
                    break

            assert playback_acked is True
            # All 3 clauses attempted; clauses 1 and 3 delivered audio (2 frames)
            assert len(flaky_tts.calls) == 3
            assert len(pcm_frames) == 2


def test_sarvam_doc_parse_extracts_nested_documents_blocks_in_reading_order(make_test_hub_config) -> None:
    """Verify Sarvam Vision live `documents[*].pages[*].blocks[*]` envelope & relative URLs."""
    app, _, _, _ = _build_mocked_app(make_test_hub_config, sarvam_api_key=TEST_SARVAM_KEY)

    def nested_vision_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/doc-ai/v1/job/parse":
            return httpx.Response(
                201,
                json={
                    "job_id": "vjob-nested",
                    "status": "pending",
                    "status_url": "/doc-ai/v1/job/vjob-nested/status",
                },
            )
        if request.url.path == "/doc-ai/v1/job/vjob-nested/status":
            return httpx.Response(
                200,
                json={
                    "job_id": "vjob-nested",
                    "status": "completed",
                    "results_url": "/doc-ai/v1/job/vjob-nested/results",
                },
            )
        if request.url.path == "/doc-ai/v1/job/vjob-nested/results":
            return httpx.Response(
                200,
                json={
                    "job_id": "vjob-nested",
                    "status": "completed",
                    "documents": [
                        {
                            "filename": "gst.png",
                            "page_count": 1,
                            "pages": [
                                {
                                    "page_num": 1,
                                    "blocks": [
                                        {"reading_order": 2, "text": "Grand Total: Rs. 17,700"},
                                        {"reading_order": 0, "text": "TAX INVOICE"},
                                        {"reading_order": 1, "text": "GSTIN: 29ABCDE1234F1Z5"},
                                    ],
                                }
                            ],
                        }
                    ],
                },
            )
        return httpx.Response(404)

    mock_http = make_mock_httpx_client(nested_vision_handler)
    app.state.sarvam_http_client = mock_http

    with TestClient(app) as client:
        resp = client.post(
            "/v1/sarvam/doc-parse",
            files={"file": ("gst.png", b"\x89PNG\r\n\x1a\nmock", "image/png")},
            data={"language": "en-IN", "output_format": "md"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["content"] == "TAX INVOICE\nGSTIN: 29ABCDE1234F1Z5\nGrand Total: Rs. 17,700"
        assert len(body["pages"]) == 1

    asyncio.run(mock_http.aclose())
