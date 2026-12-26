"""Shared pytest fixtures and offline mock transports for Hermes Sarvam Voice tests.

All tests run 100% offline with zero network calls and zero real API keys.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import struct
import sys
import wave
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest

TESTS_DIR = Path(__file__).resolve().parent
SERVER_DIR = TESTS_DIR.parent
REPO_ROOT = SERVER_DIR.parent

if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from hermes_sarvam.config import HubConfig, discover_voices, load_hub_config  # noqa: E402
from hermes_sarvam.interfaces.tts import VoiceProfile  # noqa: E402

TEST_SARVAM_KEY = "test-sarvam-key-offline"
TEST_HERMES_KEY = "test-hermes-key-offline"
TEST_HUB_KEY = "test-voice-hub-token-offline"


@pytest.fixture(autouse=True)
def _isolate_api_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent local shell env vars from leaking into offline unit tests."""
    for var in (
        "SARVAM_API_KEY",
        "HERMES_API_KEY",
        "VOICE_HUB_API_KEY",
        "HERMES_VOICE_HUB_URL",
        "HERMES_SARVAM_CONFIG",
        "HERMES_VOICE_CONFIG",
    ):
        monkeypatch.delenv(var, raising=False)


def make_sine_pcm_int16(
    duration_s: float = 0.25,
    *,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
    amplitude: int = 8000,
) -> bytes:
    """Generate deterministic mono int16 LE sine-wave PCM bytes."""
    n = max(1, int(round(duration_s * sample_rate)))
    samples = [
        int(max(-32768, min(32767, round(amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)))))
        for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


def make_silence_pcm_int16(duration_s: float = 0.25, *, sample_rate: int = 16000) -> bytes:
    """Generate deterministic mono int16 LE silence PCM bytes."""
    n = max(1, int(round(duration_s * sample_rate)))
    return b"\x00\x00" * n


def make_wav_bytes(
    pcm_int16: bytes,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw PCM bytes in a valid RIFF/WAVE container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16)
    return buf.getvalue()


class FakeWebSocket:
    """Offline async WebSocket stub supporting both `recv()` and `async for` iteration."""

    def __init__(
        self,
        incoming: list[str | bytes | BaseException],
        *,
        on_send: Callable[[str | bytes, "FakeWebSocket"], None] | None = None,
        recv_delay_s: float = 0.0,
    ) -> None:
        self.sent: list[str | bytes] = []
        self.sent_json: list[dict[str, Any]] = []
        self.closed = False
        self._incoming: asyncio.Queue[str | bytes | BaseException | None] = asyncio.Queue()
        self._on_send = on_send
        self._recv_delay_s = recv_delay_s
        for item in incoming:
            self._incoming.put_nowait(item)
        self._incoming.put_nowait(None)

    async def __aenter__(self) -> "FakeWebSocket":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.closed = True

    async def send(self, payload: str | bytes) -> None:
        self.sent.append(payload)
        if isinstance(payload, str):
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    self.sent_json.append(parsed)
            except ValueError:
                pass
        if self._on_send is not None:
            self._on_send(payload, self)

    async def recv(self) -> str | bytes:
        if self._recv_delay_s > 0:
            await asyncio.sleep(self._recv_delay_s)
        item = await self._incoming.get()
        if item is None:
            import websockets.exceptions
            from websockets.frames import Close

            raise websockets.exceptions.ConnectionClosedOK(Close(1000, "normal"), None)
        if isinstance(item, BaseException):
            raise item
        return item

    def __aiter__(self) -> "FakeWebSocket":
        return self

    async def __anext__(self) -> str | bytes:
        if self._recv_delay_s > 0:
            await asyncio.sleep(self._recv_delay_s)
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        return item


class FakeWSConnector:
    """Captures `websockets.connect(uri, **kwargs)` calls and returns a queued FakeWebSocket."""

    def __init__(self, sockets: list[FakeWebSocket | BaseException]) -> None:
        self._sockets = list(sockets)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, uri: str, **kwargs: Any) -> FakeWebSocket:
        self.calls.append({"uri": uri, "kwargs": kwargs})
        if not self._sockets:
            raise RuntimeError("FakeWSConnector exhausted")
        nxt = self._sockets.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


def make_mock_httpx_client(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    base_url: str = "https://api.sarvam.ai",
) -> httpx.AsyncClient:
    """Build an offline httpx.AsyncClient backed by httpx.MockTransport."""
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(base_url=base_url, transport=transport)


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def server_dir() -> Path:
    return SERVER_DIR


@pytest.fixture
def discovered_voices() -> dict[str, VoiceProfile]:
    return discover_voices(REPO_ROOT / "voices")


@pytest.fixture
def default_hub_config() -> HubConfig:
    return load_hub_config(REPO_ROOT / "config.yaml")


@pytest.fixture
def make_test_hub_config():
    """Factory returning an isolated HubConfig with customizable API keys & settings."""

    def _factory(
        *,
        sarvam_api_key: str = TEST_SARVAM_KEY,
        hub_api_key: str = "",
        hermes_api_key: str = "your_hermes_api_key_here",
        default_mode: str = "continuous",
        prism_enabled: bool = False,
        doc_parse_poll_interval_s: float = 0.0,
    ) -> HubConfig:
        voices_dir = REPO_ROOT / "voices"
        voices = discover_voices(voices_dir)
        raw: dict[str, Any] = {
            "server": {
                "host": "127.0.0.1",
                "port": 8085,
                "api_key": hub_api_key,
                "cors_origins": [
                    "http://127.0.0.1:5175",
                    "http://localhost:5175",
                    "app://.",
                ],
            },
            "sarvam": {
                "api_key": sarvam_api_key,
                "base_url": "https://api.sarvam.ai",
                "translate_model": "mayura:v1",
                "translate_fallback_model": "sarvam-translate:v1",
                "prism_model": "sarvam-prism",
                "prism_enabled": prism_enabled,
                "doc_parse_poll_interval_s": doc_parse_poll_interval_s,
                "doc_parse_timeout_s": 5.0,
            },
            "voices_dir": str(voices_dir),
            "default_voice": "sarvam_hinglish_default",
            "tts": {
                "active_engine": "sarvam_bulbul",
                "sample_rate": 24000,
                "chunker": {
                    "first_clause_min_chars": 12,
                    "first_clause_max_chars": 80,
                    "sentence_min_chars": 20,
                    "sentence_max_chars": 160,
                },
                "engines": {
                    "sarvam_bulbul": {
                        "api_key": sarvam_api_key,
                        "model": "bulbul:v4-flash",
                        "speaker": "shubh_enhi_ads",
                        "language_code": "hi-IN",
                    }
                },
            },
            "stt": {
                "active_engine": "sarvam_saaras",
                "language": "unknown",
                "mode": "codemix",
                "engines": {
                    "sarvam_saaras": {
                        "api_key": sarvam_api_key,
                        "model": "saaras:v4",
                        "language_code": "unknown",
                        "mode": "codemix",
                    }
                },
            },
            "wake": {
                "active_engine": "none",
                "engines": {"none": {}},
            },
            "agent": {
                "active_engine": "sarvam_chat",
                "spoken_style_prefix": "Respond concisely for voice playback.",
                "engines": {
                    "sarvam_chat": {
                        "api_key": sarvam_api_key,
                        "model": "sarvam-105b",
                        "session_id": "test-session",
                    },
                    "hermes_runs": {
                        "base_url": "http://127.0.0.1:8642",
                        "api_key": hermes_api_key,
                        "model": "hermes-agent",
                        "session_id": "test-session",
                    },
                },
            },
            "turn": {
                "default_mode": default_mode,
                "vad_rms_threshold": 300.0,
                "vad_min_speech_ms": 100.0,
                "vad_silence_ms": 180.0,
                "max_utterance_s": 10.0,
                "barge_in_enabled": True,
                "barge_in_rms_threshold": 1200.0,
                "barge_in_min_ms": 80.0,
                "idle_dismiss_s": 60.0,
                "dismiss_phrases": ["sleep", "dismiss", "bye", "सो जाओ", "बंद हो जाओ"],
                "approval_yes_phrases": ["approve", "yes", "हाँ", "ठीक है"],
                "approval_no_phrases": ["deny", "no", "नहीं", "मत करो"],
            },
        }
        return HubConfig(
            root_dir=REPO_ROOT,
            config_path=REPO_ROOT / "config.yaml",
            raw=raw,
            voices_dir=voices_dir,
            default_voice="sarvam_hinglish_default",
            voices=voices,
        )

    return _factory
