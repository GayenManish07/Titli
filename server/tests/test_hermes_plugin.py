"""Tests for the zero-dependency Hermes Agent plugin (hermes-plugin/hermes_sarvam_voice)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from conftest import REPO_ROOT, TEST_HUB_KEY
from hermes_sarvam.config import is_placeholder_key

PLUGIN_DIR = REPO_ROOT / "hermes-plugin" / "hermes_sarvam_voice"


def _load_plugin_module():
    mod_name = "hermes_sarvam_voice_plugin_under_test"
    spec = importlib.util.spec_from_file_location(mod_name, str(PLUGIN_DIR / "__init__.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakePluginContext:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._config = config or {}
        self.registered: list[Any] = []

    def get_config(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)

    def register_tts_provider(self, provider: Any) -> None:
        self.registered.append(provider)


class _FakeHTTPResponse:
    def __init__(self, payload: bytes, headers: dict[str, str] | None = None) -> None:
        self._stream = io.BytesIO(payload)
        self.headers = headers or {}

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def test_plugin_yaml_is_valid() -> None:
    manifest_path = PLUGIN_DIR / "plugin.yaml"
    assert manifest_path.is_file()
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert data["name"] == "hermes_sarvam_voice"
    assert data["version"]
    assert "SARVAM_API_KEY" in data.get("optional_env", [])
    assert "VOICE_HUB_API_KEY" in data.get("optional_env", [])
    schema = data["config_schema"]
    assert schema["base_url"]["default"] == "http://127.0.0.1:8085"
    assert schema["voice"]["default"] == "sarvam_hinglish_default"
    assert schema["sample_rate"]["default"] == 24000


def test_example_hermes_config_uses_clean_placeholders() -> None:
    cfg_path = PLUGIN_DIR / "hermes_config.sarvam.example.yaml"
    assert cfg_path.is_file()
    raw_text = cfg_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    assert isinstance(data, dict)

    assert data["model"]["base_url"] == "https://api.sarvam.ai/v2"
    assert data["model"]["default"] == "sarvam-105b"
    assert "your_sarvam_api_key_here" in data["model"]["api_key"]
    assert "your_hermes_api_key_here" in data["api_server"]["api_key"]
    assert "hermes_sarvam_voice" in data["plugins"]["enabled"]
    assert data["tts"]["provider"] == "hermes_sarvam_voice"
    assert data["tts"]["voice"] == "sarvam_hinglish_default"
    plugin_cfg = data["plugins"]["config"]["hermes_sarvam_voice"]
    assert "your_voice_hub_api_key_here" in plugin_cfg["api_key"]

    # Confirm extracted default strings are recognized as placeholders
    for val in (
        "your_sarvam_api_key_here",
        "your_hermes_api_key_here",
        "your_voice_hub_api_key_here",
    ):
        assert is_placeholder_key(val) is True


def test_plugin_tts_provider_stdlib_synthesize_stream_and_helpers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plugin = _load_plugin_module()
    ctx = _FakePluginContext(
        {
            "base_url": "http://127.0.0.1:8085",
            "voice": "sarvam_hinglish_default",
            "language_code": "hi-IN",
        }
    )
    plugin.register(ctx)
    assert len(ctx.registered) == 1
    provider = ctx.registered[0]

    assert provider.name == "hermes_sarvam_voice"
    assert provider.streams_pcm is True
    assert provider.stream_sample_rate == 24000
    assert provider.voice_compatible is True
    assert provider.is_available() is True
    assert provider.default_voice() == "sarvam_hinglish_default"
    assert provider.get_setup_schema()["badge"] == "SARVAM AI"

    seen_requests: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=None):
        hdrs = {k.lower(): v for k, v in req.header_items()}
        seen_requests.append(
            {
                "url": req.full_url,
                "method": req.get_method(),
                "headers": hdrs,
                "data": req.data,
            }
        )
        if req.full_url.endswith("/v1/voices"):
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "voices": [
                            {
                                "id": "sarvam_hinglish_default",
                                "display_name": "Sarvam Pan-India",
                                "language": "hi-IN",
                            }
                        ]
                    }
                ).encode("utf-8")
            )
        if req.full_url.endswith("/health"):
            return _FakeHTTPResponse(b'{"ok": true}')
        if req.full_url.endswith("/v1/audio/speech"):
            return _FakeHTTPResponse(
                b"\x01\x02" * 3000,
                headers={"X-Audio-Sample-Rate": "24000"},
            )
        if req.full_url.endswith("/v1/sarvam/translate"):
            return _FakeHTTPResponse(
                json.dumps({"ok": True, "translated_text": "नमस्ते"}).encode("utf-8")
            )
        if req.full_url.endswith("/v1/sarvam/doc-parse"):
            return _FakeHTTPResponse(
                json.dumps({"ok": True, "content": "# Parsed Doc"}).encode("utf-8")
            )
        if req.full_url.endswith("/v1/languages"):
            return _FakeHTTPResponse(
                json.dumps({"tts_count": 11, "stt_count": 23}).encode("utf-8")
            )
        raise AssertionError(f"Unexpected URL {req.full_url}")

    monkeypatch.setattr(plugin.urllib.request, "urlopen", fake_urlopen)

    # Placeholder VOICE_HUB_API_KEY must NOT be sent as Authorization header
    monkeypatch.setenv("VOICE_HUB_API_KEY", "your_voice_hub_api_key_here")
    voices = provider.list_voices()
    assert voices == [
        {"id": "sarvam_hinglish_default", "display": "Sarvam Pan-India", "language": "hi-IN"}
    ]
    assert "authorization" not in seen_requests[-1]["headers"]

    # Non-placeholder VOICE_HUB_API_KEY IS sent as Bearer token
    monkeypatch.setenv("VOICE_HUB_API_KEY", TEST_HUB_KEY)
    provider.warm()
    assert seen_requests[-1]["headers"].get("authorization") == f"Bearer {TEST_HUB_KEY}"

    # synthesize() writes output file and forwards language_code + style
    out_wav = tmp_path / "reply.wav"
    written = provider.synthesize(
        "Namaste!",
        str(out_wav),
        format="wav",
        language_code="ta-IN",
        style="warm",
    )
    assert Path(written).read_bytes() == b"\x01\x02" * 3000
    synth_body = json.loads(seen_requests[-1]["data"].decode("utf-8"))
    assert synth_body["voice"] == "sarvam_hinglish_default"
    assert synth_body["language_code"] == "ta-IN"
    assert synth_body["style"] == "warm"
    assert synth_body["response_format"] == "wav"

    # stream() yields 4096-byte chunks cleanly
    streamed = list(provider.stream("Streaming test", format="pcm"))
    assert len(streamed) == 2
    assert len(streamed[0]) == 4096
    assert b"".join(streamed) == b"\x01\x02" * 3000

    # Helper functions: translate, doc-parse, supported languages
    tr = plugin.translate_indian_text("Hello", "hi-IN", api_key=TEST_HUB_KEY)
    assert tr["translated_text"] == "नमस्ते"

    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\nhello")
    parsed = plugin.parse_indian_document(str(pdf_file), language="hi-IN", api_key=TEST_HUB_KEY)
    assert parsed["content"] == "# Parsed Doc"
    assert b"multipart/form-data" in seen_requests[-1]["headers"]["content-type"].encode("utf-8")

    # Unsupported extension rejected before any network call
    bad_file = tmp_path / "secret.txt"
    bad_file.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported document type"):
        plugin.parse_indian_document(str(bad_file))

    langs = plugin.get_supported_languages(api_key=TEST_HUB_KEY)
    assert langs["tts_count"] == 11
