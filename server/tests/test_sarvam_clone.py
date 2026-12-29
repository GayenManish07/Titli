"""Comprehensive offline tests for Sarvam Instant Voice Cloning (module, REST CRUD/sync, and WS hot-switching)."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from conftest import (
    REPO_ROOT,
    TEST_HUB_KEY,
    TEST_SARVAM_KEY,
    FakeWebSocket,
    FakeWSConnector,
    make_mock_httpx_client,
    make_sine_pcm_int16,
    make_wav_bytes,
)
from hermes_sarvam.app import create_app
from hermes_sarvam.config import HubConfig, discover_voices, is_placeholder_key
from hermes_sarvam.interfaces.agent import AgentBackend, AgentEvent, AgentEventType
from hermes_sarvam.interfaces.stt import STTModule, TranscriptionResult
from hermes_sarvam.interfaces.tts import TTSModule, VoiceProfile
from hermes_sarvam.registry import ModuleRegistry
from modules.tts.sarvam_clone.module import (
    FRAME_BYTES,
    SarvamCloneTTSModule,
    create_cloned_voice,
    delete_cloned_voice,
    list_cloned_voices,
)


def _voice_with_id(voice_id: str = "sv_cloned_abc123", language: str = "hi-IN") -> VoiceProfile:
    return VoiceProfile(
        id="clone_test_voice",
        display_name="My Cloned Voice",
        engine="sarvam_clone",
        language=language,
        params={"voice_id": voice_id},
    )


def _voice_with_ref_audio(tmp_path: Path, language: str = "unknown") -> tuple[VoiceProfile, bytes]:
    wav_bytes = make_wav_bytes(make_sine_pcm_int16(0.15, sample_rate=16000), sample_rate=16000)
    ref_file = tmp_path / "reference_12s.wav"
    ref_file.write_bytes(wav_bytes)
    profile = VoiceProfile(
        id="clone_ref_voice",
        display_name="Zero-Shot Cloned Voice",
        engine="sarvam_clone",
        language=language,
        params={"ref_audio": "./reference_12s.wav"},
        root_dir=tmp_path,
    )
    return profile, wav_bytes


# ---------------------------------------------------------------------------
# 1. SarvamCloneTTSModule unit tests (mutual exclusion, WS/HTTP/REST, cancel)
# ---------------------------------------------------------------------------


def test_clone_resolve_params_mutual_exclusion_and_unknown_lang_omission(tmp_path: Path) -> None:
    mod = SarvamCloneTTSModule()

    # Case A: voice_id only -> never includes ref_audio
    v_id = _voice_with_id("sv_voice_001", language="hi-IN")
    res_a = mod.resolve_clone_params(v_id, language_code="ta-IN")
    assert res_a == {"voice_id": "sv_voice_001", "language_code": "ta-IN"}
    assert "ref_audio" not in res_a

    # Case B: language_code="unknown" MUST be omitted completely
    res_unknown = mod.resolve_clone_params(v_id, language_code="unknown")
    assert res_unknown == {"voice_id": "sv_voice_001"}
    assert "language_code" not in res_unknown

    # Case C: ref_audio path only -> base64 encoded, never includes voice_id, omits unknown language
    v_ref, wav_bytes = _voice_with_ref_audio(tmp_path, language="unknown")
    res_b = mod.resolve_clone_params(v_ref)
    assert "ref_audio" in res_b
    assert "voice_id" not in res_b
    assert "language_code" not in res_b
    assert base64.b64decode(res_b["ref_audio"]) == wav_bytes

    # Case D: passing BOTH voice_id and ref_audio explicitly raises ValueError
    with pytest.raises(ValueError, match="never both"):
        mod.resolve_clone_params(v_id, voice_id="sv_1", ref_audio=wav_bytes)

    # Case E: placeholder voice_id with no ref_audio raises ValueError
    v_placeholder = VoiceProfile(
        id="template_clone",
        display_name="Template",
        engine="sarvam_clone",
        language="hi-IN",
        params={"voice_id": "your_cloned_voice_id_here"},
    )
    with pytest.raises(ValueError, match="requires either"):
        mod.resolve_clone_params(v_placeholder)


def test_clone_ws_protocol_voice_id_and_ref_audio_4096_framing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pcm_total = make_sine_pcm_int16(9600 / 48000.0, sample_rate=24000)[:9600]
    assert len(pcm_total) == 9600
    part1, part2 = pcm_total[:5100], pcm_total[5100:]

    ws_1 = FakeWebSocket(
        incoming=[
            json.dumps({"type": "audio", "data": {"audio": base64.b64encode(part1).decode("ascii")}}),
            json.dumps({"type": "audio", "data": {"audio": base64.b64encode(part2).decode("ascii")}}),
            json.dumps({"type": "event", "data": {"event_type": "final"}}),
        ]
    )
    ws_2 = FakeWebSocket(
        incoming=[
            json.dumps({"type": "audio", "data": {"audio": base64.b64encode(pcm_total).decode("ascii")}}),
            json.dumps({"type": "event", "data": {"event_type": "final"}}),
        ]
    )
    connector = FakeWSConnector([ws_1, ws_2])
    monkeypatch.setattr("modules.tts.sarvam_clone.module.websockets.connect", connector)

    async def _run() -> None:
        v_id = _voice_with_id("sv_clone_99", language="hi-IN")
        v_ref, wav_bytes = _voice_with_ref_audio(tmp_path, language="unknown")
        mod = SarvamCloneTTSModule()
        await mod.load({"api_key": TEST_SARVAM_KEY}, {v_id.id: v_id, v_ref.id: v_ref})
        assert mod.is_ready() is True

        # 1. Saved voice_id over WS
        frames_1 = [f async for f in mod.stream_pcm("Namaste Titli!", v_id, language_code="hi-IN")]
        assert len(connector.calls) == 1
        assert "send_completion_event=true" in connector.calls[0]["uri"]
        hdrs = connector.calls[0]["kwargs"].get("additional_headers") or connector.calls[0]["kwargs"].get("extra_headers") or {}
        assert hdrs.get("Api-Subscription-Key") == TEST_SARVAM_KEY

        cfg_1, txt_1, flush_1 = ws_1.sent_json
        assert cfg_1["type"] == "config"
        assert cfg_1["data"] == {
            "output_audio_codec": "linear16",
            "speech_sample_rate": 24000,
            "voice_id": "sv_clone_99",
            "language_code": "hi-IN",
        }
        assert "ref_audio" not in cfg_1["data"]
        assert txt_1 == {"type": "text", "data": {"text": "Namaste Titli!"}}
        assert flush_1 == {"type": "flush"}

        assert [len(f) for f in frames_1] == [FRAME_BYTES, FRAME_BYTES, 9600 - 2 * FRAME_BYTES]
        assert all((len(f) % 2) == 0 for f in frames_1)
        assert b"".join(frames_1) == pcm_total

        # 2. Zero-shot ref_audio with language_code="unknown" omitted
        frames_2 = [f async for f in mod.stream_pcm("Zero shot hello", v_ref, language_code="unknown")]
        cfg_2 = ws_2.sent_json[0]["data"]
        assert "ref_audio" in cfg_2 and "voice_id" not in cfg_2
        assert "language_code" not in cfg_2
        assert base64.b64decode(cfg_2["ref_audio"]) == wav_bytes
        assert b"".join(frames_2) == pcm_total
        await mod.unload()

    asyncio.run(_run())


def test_clone_ws_barge_in_cancel_aborts_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    frame_a = b"\x11\x22" * (FRAME_BYTES // 2)
    frame_b = b"\x33\x44" * (FRAME_BYTES // 2)
    frame_c = b"\x55\x66" * (FRAME_BYTES // 2)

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
    monkeypatch.setattr("modules.tts.sarvam_clone.module.websockets.connect", connector)

    async def _run() -> None:
        voice = _voice_with_id("sv_cancel_test")
        mod = SarvamCloneTTSModule()
        await mod.load({"api_key": TEST_SARVAM_KEY}, {voice.id: voice})

        # Pre-set cancel never opens WS
        pre = asyncio.Event()
        pre.set()
        assert [f async for f in mod.stream_pcm("Skip", voice, cancel=pre)] == []
        assert len(connector.calls) == 0

        # Mid-stream cancel stops after first frame
        cancel = asyncio.Event()
        got: list[bytes] = []
        async for frame in mod.stream_pcm("Barge-in test", voice, cancel=cancel):
            got.append(frame)
            cancel.set()

        assert got == [frame_a]
        await mod.unload()

    asyncio.run(_run())


def test_clone_http_stream_and_rest_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "modules.tts.sarvam_clone.module.websockets.connect",
        FakeWSConnector([RuntimeError("WS unavailable"), RuntimeError("WS unavailable 2")]),
    )
    pcm_24k = make_sine_pcm_int16(0.2, sample_rate=24000)
    seen: list[dict[str, Any]] = []

    def stream_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        seen.append({"path": request.url.path, "body": body})
        if request.url.path == "/voices/clone/stream":
            return httpx.Response(200, content=pcm_24k)
        return httpx.Response(404)

    def rest_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        seen.append({"path": request.url.path, "body": body})
        if request.url.path == "/voices/clone/stream":
            return httpx.Response(503, text="Stream down")
        if request.url.path == "/voices/clone":
            # 16 kHz WAV verifies automatic resample -> 24 kHz int16 PCM
            wav_16k = make_wav_bytes(make_sine_pcm_int16(0.1, sample_rate=16000), sample_rate=16000)
            return httpx.Response(
                200,
                json={"audio": base64.b64encode(wav_16k).decode("ascii"), "request_id": "req-clone-1"},
            )
        return httpx.Response(404)

    async def _run() -> None:
        voice = _voice_with_id("sv_fb_1")
        mod = SarvamCloneTTSModule()
        await mod.load({"api_key": TEST_SARVAM_KEY}, {voice.id: voice})

        # Fallback 1: HTTP stream
        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(stream_handler)
        out_stream = await mod.synthesize_pcm("HTTP stream test", voice, language_code="en-IN")
        assert out_stream == pcm_24k
        assert seen[-1]["path"] == "/voices/clone/stream"
        assert seen[-1]["body"]["output_audio_codec"] == "linear16"
        assert seen[-1]["body"]["speech_sample_rate"] == 24000
        assert seen[-1]["body"]["voice_id"] == "sv_fb_1"
        assert "ref_audio" not in seen[-1]["body"]

        # Fallback 2: REST base64 WAV
        await mod._client.aclose()  # type: ignore[union-attr]
        mod._client = make_mock_httpx_client(rest_handler)
        out_rest = await mod.synthesize_pcm("REST fallback test", voice, language_code="unknown")
        assert len(out_rest) == 4800  # 0.1s * 24000 * 2 bytes
        assert seen[-1]["path"] == "/voices/clone"
        assert seen[-1]["body"]["voice_id"] == "sv_fb_1"
        assert "language_code" not in seen[-1]["body"]
        assert "ref_audio" not in seen[-1]["body"]
        await mod.unload()

    asyncio.run(_run())


def test_clone_placeholder_key_and_module_crud_helpers() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append({"method": request.method, "path": request.url.path, "query": str(request.url.query)})
        if request.method == "GET" and request.url.path == "/voices":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "voices": [{"voice_id": "v_1", "name": "Asha", "language": "hi-IN"}],
                        "total": 1,
                    },
                },
            )
        if request.method == "POST" and request.url.path == "/voices/create":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "voice_id": "v_created_2",
                        "name": "Asha",
                        "language": "hi-IN",
                        "reference_text": "Namaste dosto",
                        "background_noise_removed": True,
                    },
                },
            )
        if request.method == "DELETE" and request.url.path == "/voices/delete/v_created_2":
            return httpx.Response(204)
        return httpx.Response(404)

    async def _run() -> None:
        voice = _voice_with_id("sv_x")
        mod = SarvamCloneTTSModule()
        await mod.load({"api_key": "your_sarvam_api_key_here"}, {voice.id: voice})
        assert mod.is_ready() is False
        with pytest.raises(RuntimeError, match="SARVAM_API_KEY"):
            await mod.synthesize_pcm("Hi", voice)
        with pytest.raises(PermissionError, match="SARVAM_API_KEY"):
            await list_cloned_voices(api_key="your_sarvam_api_key_here")
        await mod.unload()

        client = make_mock_httpx_client(handler)
        listed = await list_cloned_voices(api_key=TEST_SARVAM_KEY, client=client)
        assert listed["total"] == 1
        assert listed["voices"][0]["voice_id"] == "v_1"

        wav_bytes = make_wav_bytes(make_sine_pcm_int16(0.2, sample_rate=16000), sample_rate=16000)
        created = await create_cloned_voice(
            raw_bytes=wav_bytes,
            filename="asha.wav",
            name="Asha",
            language="hi-IN",
            remove_background_noise=True,
            api_key=TEST_SARVAM_KEY,
            client=client,
        )
        assert created["voice_id"] == "v_created_2"
        assert created["reference_text"] == "Namaste dosto"
        assert created["background_noise_removed"] is True

        deleted = await delete_cloned_voice("v_created_2", api_key=TEST_SARVAM_KEY, client=client)
        assert deleted is True
        await client.aclose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. FastAPI /v1/sarvam/voices/{clones,clone,sync} & DELETE endpoints
# ---------------------------------------------------------------------------


def _make_isolated_voices_dir(tmp_path: Path) -> Path:
    """Copy one built-in voice into tmp_path so clone/sync/delete tests never touch repo voices/."""
    vdir = tmp_path / "voices"
    vdir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT / "voices" / "sarvam_hinglish_default", vdir / "sarvam_hinglish_default")
    return vdir


def _make_isolated_cfg(
    make_test_hub_config,
    voices_dir: Path,
    *,
    sarvam_api_key: str = TEST_SARVAM_KEY,
    hub_api_key: str = "",
) -> HubConfig:
    cfg = make_test_hub_config(sarvam_api_key=sarvam_api_key, hub_api_key=hub_api_key)
    cfg.voices_dir = voices_dir
    cfg.voices = discover_voices(voices_dir)
    cfg.raw["voices_dir"] = str(voices_dir)
    cfg.raw["tts"]["engines"]["sarvam_clone"] = {
        "api_key": sarvam_api_key,
        "base_url": "https://api.sarvam.ai",
        "ws_url": "wss://api.sarvam.ai/voices/clone/ws",
        "sample_rate": 24000,
        "transport": "ws",
    }
    return cfg


def test_clone_rest_endpoints_lifecycle_auth_and_placeholder_guard(
    make_test_hub_config,
    tmp_path: Path,
) -> None:
    voices_dir = _make_isolated_voices_dir(tmp_path)

    # A. Placeholder key -> 503 on all 4 cloning endpoints
    cfg_placeholder = _make_isolated_cfg(
        make_test_hub_config, voices_dir, sarvam_api_key="your_sarvam_api_key_here"
    )
    app_ph = create_app(cfg_placeholder)
    wav_clip = make_wav_bytes(make_sine_pcm_int16(0.2, sample_rate=16000), sample_rate=16000)

    with TestClient(app_ph) as client:
        assert client.get("/v1/sarvam/voices/clones").status_code == 503
        assert (
            client.post(
                "/v1/sarvam/voices/clone",
                files={"file": ("clip.wav", wav_clip, "audio/wav")},
                data={"name": "Demo"},
            ).status_code
            == 503
        )
        assert client.post("/v1/sarvam/voices/sync").status_code == 503
        assert client.delete("/v1/sarvam/voices/clones/sv_1").status_code == 503

    # B. Authenticated full lifecycle: clone -> list -> sync -> delete + fallback to default_voice
    remote_store: dict[str, dict[str, Any]] = {
        "sv_remote_existing": {
            "voice_id": "sv_remote_existing",
            "name": "Priya Sync",
            "language": "ta-IN",
            "reference_text": "Vanakkam nanba",
        }
    }

    def sarvam_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/voices":
            vals = list(remote_store.values())
            return httpx.Response(
                200,
                json={"status": "success", "data": {"voices": vals, "total": len(vals)}},
            )
        if request.method == "POST" and request.url.path == "/voices/create":
            rec = {
                "voice_id": "sv_new_titli",
                "name": "Manish Voice",
                "language": "hi-IN",
                "reference_text": "Namaste, main Titli hoon.",
                "background_noise_removed": True,
            }
            remote_store["sv_new_titli"] = rec
            return httpx.Response(200, json={"status": "success", "data": rec})
        if request.method == "DELETE" and request.url.path.startswith("/voices/delete/"):
            vid = request.url.path.rsplit("/", 1)[-1]
            remote_store.pop(vid, None)
            return httpx.Response(204)
        return httpx.Response(404)

    cfg_live = _make_isolated_cfg(
        make_test_hub_config, voices_dir, sarvam_api_key=TEST_SARVAM_KEY, hub_api_key=TEST_HUB_KEY
    )
    app_live = create_app(cfg_live)
    mock_http = make_mock_httpx_client(sarvam_handler)
    app_live.state.sarvam_http_client = mock_http
    auth_hdr = {"Authorization": f"Bearer {TEST_HUB_KEY}"}

    with TestClient(app_live) as client:
        # Bearer auth enforced
        assert client.get("/v1/sarvam/voices/clones").status_code == 401

        # 1. POST /v1/sarvam/voices/clone creates local clone_manish_voice/voice.yaml and activates it
        r_clone = client.post(
            "/v1/sarvam/voices/clone",
            headers=auth_hdr,
            files={"file": ("manish.wav", wav_clip, "audio/wav")},
            data={
                "name": "Manish Voice",
                "language": "hi-IN",
                "remove_background_noise": "true",
                "activate": "true",
            },
        )
        assert r_clone.status_code == 200
        cdata = r_clone.json()
        assert cdata["ok"] is True
        assert cdata["voice_id"] == "sv_new_titli"
        assert cdata["profile_id"] == "clone_manish_voice"
        assert cdata["active_voice"] == "clone_manish_voice"
        assert cdata["reference_text"] == "Namaste, main Titli hoon."
        assert cdata["background_noise_removed"] is True
        manifest_file = voices_dir / "clone_manish_voice" / "voice.yaml"
        assert manifest_file.is_file()
        manifest_data = yaml.safe_load(manifest_file.read_text(encoding="utf-8"))
        assert manifest_data["engine"] == "sarvam_clone"
        assert manifest_data["params"]["voice_id"] == "sv_new_titli"

        # Invalid audio extension returns 400
        r_bad = client.post(
            "/v1/sarvam/voices/clone",
            headers=auth_hdr,
            files={"file": ("bad.txt", b"not audio", "text/plain")},
            data={"name": "Bad"},
        )
        assert r_bad.status_code == 400

        # 2. GET /v1/sarvam/voices/clones lists remote + local profiles
        r_list = client.get("/v1/sarvam/voices/clones", headers=auth_hdr)
        assert r_list.status_code == 200
        ldata = r_list.json()
        assert ldata["ok"] is True
        assert ldata["total"] == 2
        assert any(p["id"] == "clone_manish_voice" for p in ldata["local_profiles"])

        # 3. POST /v1/sarvam/voices/sync creates missing local clone_priya_sync without touching built-in
        r_sync = client.post("/v1/sarvam/voices/sync", headers=auth_hdr)
        assert r_sync.status_code == 200
        sdata = r_sync.json()
        assert sdata["ok"] is True
        assert sdata["synced"] == 2
        assert (voices_dir / "clone_priya_sync" / "voice.yaml").is_file()
        assert (voices_dir / "sarvam_hinglish_default" / "voice.yaml").is_file()

        # 4. DELETE active cloned voice deletes local dir & falls back active_voice to default_voice
        r_del = client.delete("/v1/sarvam/voices/clones/sv_new_titli", headers=auth_hdr)
        assert r_del.status_code == 200
        ddata = r_del.json()
        assert ddata["ok"] is True
        assert ddata["deleted_voice_id"] == "sv_new_titli"
        assert ddata["active_voice"] == "sarvam_hinglish_default"
        assert not (voices_dir / "clone_manish_voice").exists()
        # Built-in voice remains untouched
        assert (voices_dir / "sarvam_hinglish_default" / "voice.yaml").is_file()

    asyncio.run(mock_http.aclose())


# ---------------------------------------------------------------------------
# 3. /ws/voice hot-switching between Bulbul and Cloned voices + reload broadcast
# ---------------------------------------------------------------------------


class _StubSTT(STTModule):
    name = "sarvam_saaras"

    async def load(self, config: dict[str, Any]) -> None:
        return None

    async def transcribe_pcm(
        self, pcm_int16: bytes, sample_rate: int = 16000, *, language: str | None = None, prompt: str | None = None
    ) -> TranscriptionResult:
        return TranscriptionResult(text="Hello", language="hi-IN", provider=self.name)


class _StubTTS(TTSModule):
    sample_rate = 24000
    channels = 1
    sample_width = 2

    def __init__(self, engine_name: str, marker_byte: bytes) -> None:
        self.name = engine_name
        self.marker_byte = marker_byte
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append({"text": text, "voice": voice.id, "engine": voice.engine})
        yield self.marker_byte * 2048


class _StubAgent(AgentBackend):
    name = "sarvam_chat"

    async def load(self, config: dict[str, Any]) -> None:
        return None

    async def stream_turn(
        self,
        user_text: str,
        *,
        session_id: str | None = None,
        system_prefix: str = "",
        language_code: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        yield AgentEvent(type=AgentEventType.RUN_STARTED, run_id="r-hot")
        yield AgentEvent(type=AgentEventType.TEXT_DELTA, run_id="r-hot", text="Namaste from Titli!")
        yield AgentEvent(type=AgentEventType.RUN_COMPLETED, run_id="r-hot", text="Namaste from Titli!")


def test_ws_voice_hot_switch_between_bulbul_and_clone_and_reload_broadcast(
    make_test_hub_config,
    tmp_path: Path,
) -> None:
    voices_dir = _make_isolated_voices_dir(tmp_path)
    clone_dir = voices_dir / "clone_my_voice"
    clone_dir.mkdir(parents=True, exist_ok=True)
    (clone_dir / "voice.yaml").write_text(
        yaml.safe_dump(
            {
                "id": "clone_my_voice",
                "display_name": "My Cloned Voice",
                "engine": "sarvam_clone",
                "enabled": True,
                "language": "hi-IN",
                "params": {"voice_id": "sv_live_clone_1"},
            }
        ),
        encoding="utf-8",
    )

    cfg = _make_isolated_cfg(make_test_hub_config, voices_dir)
    reg = ModuleRegistry(cfg)
    mock_bulbul = _StubTTS("sarvam_bulbul", b"\x01\x00")
    mock_clone = _StubTTS("sarvam_clone", b"\x02\x00")
    reg.tts_engines["sarvam_bulbul"] = mock_bulbul
    reg.tts_engines["sarvam_clone"] = mock_clone
    reg.stt_engines["sarvam_saaras"] = _StubSTT()
    reg.agent_backends["sarvam_chat"] = _StubAgent()

    app = create_app(cfg, registry=reg, skip_startup_load=True)

    def _run_text_turn(ws, prompt: str) -> tuple[dict[str, Any], bytes]:
        ws.send_json({"type": "text_input", "text": prompt, "language": "hi-IN"})
        audio_start: dict[str, Any] = {}
        pcm_parts: list[bytes] = []
        acked = False
        for _ in range(30):
            msg = ws.receive()
            if msg.get("bytes"):
                pcm_parts.append(msg["bytes"])
                continue
            ev = json.loads(msg["text"])
            if ev.get("type") == "audio_start":
                audio_start = ev
            elif ev.get("type") == "audio_end":
                ws.send_json({"type": "audio_playback_done", "turn_id": ev["turn_id"]})
                acked = True
            elif acked and ev.get("type") == "state" and ev.get("state") == "listening":
                break
        assert acked is True
        return audio_start, b"".join(pcm_parts)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/voice") as ws1, client.websocket_connect("/ws/voice") as ws2:
            assert ws1.receive_json()["type"] == "ready"
            assert ws2.receive_json()["type"] == "ready"

            # Turn 1: Built-in Bulbul voice
            start1, pcm1 = _run_text_turn(ws1, "Speak with Bulbul")
            assert start1["voice"] == "sarvam_hinglish_default"
            assert start1["engine"] == "sarvam_bulbul"
            assert pcm1.startswith(b"\x01\x00")
            assert len(mock_bulbul.calls) == 1
            assert len(mock_clone.calls) == 0

            # Hot-switch to cloned voice via WS set_voice (zero restart!)
            ws1.send_json({"type": "set_voice", "voice": "clone_my_voice"})
            vc = ws1.receive_json()
            assert vc["type"] == "voice_changed"
            assert vc["active_voice"] == "clone_my_voice"
            assert vc["engine"] == "sarvam_clone"

            # Turn 2: Cloned voice speaks immediately on the same WS session
            start2, pcm2 = _run_text_turn(ws1, "Speak with my cloned voice")
            assert start2["voice"] == "clone_my_voice"
            assert start2["engine"] == "sarvam_clone"
            assert pcm2.startswith(b"\x02\x00")
            assert len(mock_clone.calls) == 1

            # Switch back to Bulbul cleanly
            ws1.send_json({"type": "set_voice", "voice": "sarvam_hinglish_default"})
            vc_back = ws1.receive_json()
            assert vc_back["active_voice"] == "sarvam_hinglish_default"
            assert vc_back["engine"] == "sarvam_bulbul"

            # reload_voices broadcasts voices_reloaded to BOTH connected WS sessions
            ws1.send_json({"type": "reload_voices"})
            reloaded_1 = ws1.receive_json()
            reloaded_2 = ws2.receive_json()
            assert reloaded_1["type"] == "voices_reloaded"
            assert reloaded_2["type"] == "voices_reloaded"
            assert any(v["id"] == "clone_my_voice" for v in reloaded_2["voices"])


# ---------------------------------------------------------------------------
# 4. Template manifest & registry auto-discovery check
# ---------------------------------------------------------------------------


def test_titli_clone_template_and_registry_discovery(default_hub_config: HubConfig) -> None:
    tpl = REPO_ROOT / "voices" / "titli_clone_template" / "voice.yaml"
    assert tpl.is_file()
    data = yaml.safe_load(tpl.read_text(encoding="utf-8"))
    assert data["enabled"] is False
    assert data["engine"] == "sarvam_clone"
    assert is_placeholder_key(data["voice_id"]) is True

    # Disabled template is skipped during active discovery
    voices = discover_voices(REPO_ROOT / "voices")
    assert "titli_clone_template" not in voices

    # ModuleRegistry discovers sarvam_clone alongside sarvam_bulbul
    reg = ModuleRegistry(default_hub_config)
    reg.discover_all()
    assert "sarvam_bulbul" in reg.tts_engines
    assert "sarvam_clone" in reg.tts_engines


# ---------------------------------------------------------------------------
# 5. Hands-free keyword-triggered voice cloning ("clone my voice")
# ---------------------------------------------------------------------------


def test_extract_clone_voice_command_phrases_and_names() -> None:
    from hermes_sarvam.routes_ws import extract_clone_voice_command

    assert extract_clone_voice_command("Clone my voice") == (True, None)
    assert extract_clone_voice_command("Hey Titli, clone my voice!") == (True, None)
    assert extract_clone_voice_command("Clone my voice as Manish") == (True, "Manish")
    assert extract_clone_voice_command("Please copy my voice named Priya Sharma") == (True, "Priya Sharma")
    assert extract_clone_voice_command("Meri aawaz clone karo") == (True, None)
    assert extract_clone_voice_command("मेरी आवाज़ क्लोन करो") == (True, None)

    # Normal conversation must NOT trigger hands-free cloning
    assert extract_clone_voice_command("Tell me a story about voice cloning technology") == (False, None)
    assert extract_clone_voice_command("What is the weather in Bengaluru today?") == (False, None)


def test_ws_handsfree_voice_clone_end_to_end(
    make_test_hub_config,
    tmp_path: Path,
) -> None:
    voices_dir = _make_isolated_voices_dir(tmp_path)
    cfg = _make_isolated_cfg(make_test_hub_config, voices_dir)
    cfg.turn["clone_voice_duration_s"] = 0.4
    cfg.turn["clone_settle_s"] = 0.0

    reg = ModuleRegistry(cfg)
    mock_bulbul = _StubTTS("sarvam_bulbul", b"\x01\x00")
    mock_clone = _StubTTS("sarvam_clone", b"\x02\x00")
    reg.tts_engines["sarvam_bulbul"] = mock_bulbul
    reg.tts_engines["sarvam_clone"] = mock_clone
    reg.stt_engines["sarvam_saaras"] = _StubSTT()
    reg.agent_backends["sarvam_chat"] = _StubAgent()

    create_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/voices/create":
            create_calls.append({"path": request.url.path, "len": len(request.read())})
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "voice_id": "sv_handsfree_001",
                        "name": "Manish",
                        "language": "hi-IN",
                        "reference_text": "Namaste, main hoon Manish.",
                        "background_noise_removed": True,
                    },
                },
            )
        return httpx.Response(404, text="not found")

    mock_http = make_mock_httpx_client(handler)
    app = create_app(cfg, registry=reg, skip_startup_load=True)
    app.state.sarvam_http_client = mock_http

    sine_frame = make_sine_pcm_int16(duration_s=0.1, sample_rate=16000, amplitude=4500)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["active_voice"] == "sarvam_hinglish_default"

            # Trigger hands-free cloning via phrase with custom name
            ws.send_json({"type": "text_input", "text": "Clone my voice as Manish", "language": "hi-IN"})

            cue_audio_start: dict[str, Any] = {}
            rec_started: dict[str, Any] = {}
            for _ in range(40):
                msg = ws.receive()
                if msg.get("text"):
                    ev = json.loads(msg["text"])
                    if ev["type"] == "audio_start" and not cue_audio_start:
                        cue_audio_start = ev
                    elif ev["type"] == "audio_end":
                        ws.send_json({"type": "audio_playback_done", "turn_id": ev["turn_id"]})
                    elif ev["type"] == "clone_recording_start":
                        rec_started = ev
                        break

            assert cue_audio_start["engine"] == "sarvam_bulbul"
            assert rec_started["type"] == "clone_recording_start"
            assert rec_started["name"] == "Manish"

            # Stream 0.5s of spoken 16 kHz PCM frames (>= 0.4s target)
            for _ in range(5):
                ws.send_bytes(sine_frame)

            saw_progress = False
            saw_complete = False
            cloned_ev: dict[str, Any] = {}
            greet_start: dict[str, Any] = {}
            greet_pcm = bytearray()

            for _ in range(60):
                msg = ws.receive()
                if msg.get("bytes"):
                    greet_pcm.extend(msg["bytes"])
                    continue
                if msg.get("text"):
                    ev = json.loads(msg["text"])
                    t = ev["type"]
                    if t == "clone_recording_progress":
                        saw_progress = True
                    elif t == "clone_recording_complete":
                        saw_complete = True
                    elif t == "voice_cloned":
                        cloned_ev = ev
                    elif t == "audio_start":
                        greet_start = ev
                    elif t == "audio_end":
                        ws.send_json({"type": "audio_playback_done", "turn_id": ev["turn_id"]})
                        break

            assert saw_progress is True
            assert saw_complete is True
            assert len(create_calls) == 1
            assert cloned_ev["ok"] is True
            assert cloned_ev["handsfree"] is True
            assert cloned_ev["voice_id"] == "sv_handsfree_001"
            assert cloned_ev["profile_id"] == "clone_manish"
            assert greet_start["engine"] == "sarvam_clone"
            assert greet_start["voice"] == "clone_manish"
            assert bytes(greet_pcm).startswith(b"\x02\x00")
            assert (voices_dir / "clone_manish" / "voice.yaml").is_file()

    asyncio.run(mock_http.aclose())


# ---------------------------------------------------------------------------
# 6. Conversational male / female / cloned voice switching
# ---------------------------------------------------------------------------


def test_extract_voice_switch_command_multilingual_and_compound() -> None:
    from hermes_sarvam.routes_ws import extract_voice_switch_command

    assert extract_voice_switch_command("Switch to a female voice") == ("female", "")
    assert extract_voice_switch_command("Change to male voice please") == ("male", "")
    assert extract_voice_switch_command("Ladki ki aawaz mein bolo") == ("female", "")
    assert extract_voice_switch_command("Ladke ki aawaz mein bolo") == ("male", "")
    assert extract_voice_switch_command("लड़की की आवाज़ में बोलो") == ("female", "")
    assert extract_voice_switch_command("लड़के की आवाज़ में बोलो") == ("male", "")
    assert extract_voice_switch_command("Switch back to my cloned voice") == ("cloned", "")

    # Compound mid-conversation request preserves the follow-up question
    target, rem = extract_voice_switch_command("Switch to a female voice and tell me a joke in Hindi")
    assert target == "female"
    assert rem == "tell me a joke in Hindi"

    # Normal conversation must NOT trigger voice switching
    assert extract_voice_switch_command("What is the population of Mumbai?") == (None, "")


def test_ws_conversational_male_female_voice_switching(
    make_test_hub_config,
    tmp_path: Path,
) -> None:
    voices_dir = _make_isolated_voices_dir(tmp_path)
    for prof_id in ("sarvam_female", "sarvam_male"):
        src = REPO_ROOT / "voices" / prof_id / "voice.yaml"
        dst_dir = voices_dir / prof_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_dir.joinpath("voice.yaml").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    cfg = _make_isolated_cfg(make_test_hub_config, voices_dir)
    reg = ModuleRegistry(cfg)
    mock_bulbul = _StubTTS("sarvam_bulbul", b"\x01\x00")
    reg.tts_engines["sarvam_bulbul"] = mock_bulbul
    reg.stt_engines["sarvam_saaras"] = _StubSTT()

    class _ToolSwitchAgent(AgentBackend):
        name = "sarvam_chat"

        async def load(self, config: dict[str, Any]) -> None:
            return None

        async def stream_turn(
            self,
            user_text: str,
            *,
            session_id: str | None = None,
            system_prefix: str = "",
            language_code: str | None = None,
        ) -> AsyncIterator[AgentEvent]:
            yield AgentEvent(type=AgentEventType.RUN_STARTED, run_id="r-sw")
            if "tool-male" in user_text:
                yield AgentEvent(type=AgentEventType.TOOL_STARTED, run_id="r-sw", tool="switch_voice", preview="male")
                yield AgentEvent(type=AgentEventType.TOOL_COMPLETED, run_id="r-sw", tool="switch_voice")
            yield AgentEvent(type=AgentEventType.TEXT_DELTA, run_id="r-sw", text=f"Answer for: {user_text}")
            yield AgentEvent(type=AgentEventType.RUN_COMPLETED, run_id="r-sw", text=f"Answer for: {user_text}")

    reg.agent_backends["sarvam_chat"] = _ToolSwitchAgent()
    app = create_app(cfg, registry=reg, skip_startup_load=True)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/voice") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["active_voice"] == "sarvam_hinglish_default"

            # 1. Standalone direct switch -> female confirmation spoken in sarvam_female
            ws.send_json({"type": "text_input", "text": "Switch to a female voice", "language": "en-IN"})
            saw_vc = None
            saw_audio_start = None
            for _ in range(25):
                msg = ws.receive()
                if msg.get("text"):
                    ev = json.loads(msg["text"])
                    if ev["type"] == "voice_changed":
                        saw_vc = ev
                    elif ev["type"] == "audio_start":
                        saw_audio_start = ev
                    elif ev["type"] == "audio_end":
                        ws.send_json({"type": "audio_playback_done", "turn_id": ev["turn_id"]})
                        break
            assert saw_vc is not None and saw_vc["active_voice"] == "sarvam_female"
            assert saw_audio_start is not None and saw_audio_start["voice"] == "sarvam_female"

            # 2. Compound switch -> switches to male AND passes remainder to agent in sarvam_male
            ws.send_json(
                {"type": "text_input", "text": "Switch to male voice and tell me a joke", "language": "en-IN"}
            )
            saw_vc2 = None
            saw_start2 = None
            for _ in range(30):
                msg = ws.receive()
                if msg.get("text"):
                    ev = json.loads(msg["text"])
                    if ev["type"] == "voice_changed":
                        saw_vc2 = ev
                    elif ev["type"] == "audio_start":
                        saw_start2 = ev
                    elif ev["type"] == "audio_end":
                        ws.send_json({"type": "audio_playback_done", "turn_id": ev["turn_id"]})
                        break
            assert saw_vc2 is not None and saw_vc2["active_voice"] == "sarvam_male"
            assert saw_start2 is not None and saw_start2["voice"] == "sarvam_male"
            assert "tell me a joke" in mock_bulbul.calls[-1]["text"]

            # 3. Mid-turn LLM switch_voice tool switches active voice BEFORE first TTS clause
            ws.send_json({"type": "set_voice", "voice": "sarvam_female"})
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "voice_changed":
                    break
            ws.send_json({"type": "text_input", "text": "please trigger tool-male now", "language": "en-IN"})
            saw_start3 = None
            for _ in range(30):
                msg = ws.receive()
                if msg.get("text"):
                    ev = json.loads(msg["text"])
                    if ev["type"] == "audio_start":
                        saw_start3 = ev
                    elif ev["type"] == "audio_end":
                        ws.send_json({"type": "audio_playback_done", "turn_id": ev["turn_id"]})
                        break
            assert saw_start3 is not None and saw_start3["voice"] == "sarvam_male"
