"""Titli (तितली) — Hermes Agent TTSProvider plugin bridging directly to Titli Voice Hub.

Install into Hermes Agent:
    Copy this folder to ``~/.hermes/plugins/hermes_sarvam_voice`` (or run
    ``hermes plugins install d:\\coding\\voice_clone\\hermes-sarvam-voice\\hermes-plugin\\hermes_sarvam_voice``),
    enable ``hermes_sarvam_voice`` under ``plugins.enabled``, and set:

        tts:
          provider: hermes_sarvam_voice
          voice: sarvam_hinglish_default   # or any Titli Sarvam Instant Cloned voice profile

Uses ONLY the Python standard library (``urllib.request``, ``json``, ``mimetypes``)
so it runs cleanly inside any Hermes Python venv with zero third-party dependencies
and full thread-safety for Hermes's concurrent prefetch speaker pipeline.

Also exposes zero-dependency helper functions for Sarvam Mayura translation
(``translate_indian_text``) and Sarvam Vision document parsing
(``parse_indian_document``) routed through the local Titli Voice Hub.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional

try:
    from agent.tts_provider import DEFAULT_OUTPUT_FORMAT, TTSProvider, resolve_output_format
except ImportError:  # Standalone fallback when imported outside Hermes Agent's venv
    DEFAULT_OUTPUT_FORMAT = "mp3"

    def resolve_output_format(fmt: Optional[str]) -> str:
        cleaned = (fmt or DEFAULT_OUTPUT_FORMAT).strip().lower()
        return cleaned if cleaned in ("mp3", "opus", "wav", "pcm", "flac") else DEFAULT_OUTPUT_FORMAT

    class TTSProvider:  # type: ignore[no-redef]
        """Minimal compatible base class matching ``agent.tts_provider.TTSProvider``."""

        streams_pcm: bool = False
        stream_sample_rate: Optional[int] = None

        def default_voice(self) -> Optional[str]:
            return None


logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "http://127.0.0.1:8085"
_DEFAULT_VOICE = "sarvam_hinglish_default"
_PLACEHOLDER_PREFIXES = ("your_", "your-", "replace_", "changeme", "placeholder")
_ALLOWED_DOC_EXTENSIONS = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
)


def _is_placeholder(value: str | None) -> bool:
    s = (value or "").strip()
    if not s:
        return True
    low = s.lower()
    if any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES):
        return True
    if low.endswith("_here") or low.endswith("-here"):
        return True
    if (s.startswith("<") and s.endswith(">")) or (s.startswith("${") and s.endswith("}")):
        return True
    return False


def _read_secret(key: str) -> str:
    """Profile-scoped secret lookup following Hermes's TTSProvider contract."""
    try:
        from agent.secret_scope import get_secret

        val = (get_secret(key) or "").strip()
        if val:
            return val
    except Exception:
        pass
    return (os.environ.get(key) or "").strip()


def _hub_headers(
    api_key: str | None = None, *, content_type: str | None = None
) -> dict[str, str]:
    hdrs: dict[str, str] = {}
    if content_type:
        hdrs["Content-Type"] = content_type
    token = (api_key if api_key is not None else _read_secret("VOICE_HUB_API_KEY")).strip()
    if token and not _is_placeholder(token):
        hdrs["Authorization"] = f"Bearer {token}"
    return hdrs


def _resolve_hub_url(base_url: str | None = None) -> str:
    if base_url and base_url.strip():
        return base_url.strip().rstrip("/")
    from_env = _read_secret("HERMES_VOICE_HUB_URL")
    if from_env and not _is_placeholder(from_env):
        return from_env.rstrip("/")
    return _DEFAULT_BASE_URL


class HermesSarvamVoiceTTSProvider(TTSProvider):
    """Streaming 24 kHz PCM + multi-format TTSProvider backed by Hermes Sarvam Voice Hub."""

    streams_pcm: bool = True
    stream_sample_rate: Optional[int] = 24000

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx

    @property
    def name(self) -> str:
        return "hermes_sarvam_voice"

    @property
    def display_name(self) -> str:
        return "Titli (तितली) — Sarvam AI Pan-Indian TTS & Voice Cloning"

    @property
    def voice_compatible(self) -> bool:
        # Enables Telegram/Discord/WhatsApp gateway Opus voice bubble conversion
        return True

    def _base_url(self) -> str:
        from_secret = _read_secret("HERMES_VOICE_HUB_URL")
        if from_secret and not _is_placeholder(from_secret):
            return from_secret.rstrip("/")
        try:
            configured = self._ctx.get_config("base_url", _DEFAULT_BASE_URL)
            if isinstance(configured, str) and configured.strip():
                return configured.strip().rstrip("/")
        except Exception:
            pass
        return _DEFAULT_BASE_URL

    def _api_key(self) -> str:
        key = _read_secret("VOICE_HUB_API_KEY")
        return "" if _is_placeholder(key) else key

    def _configured_voice(self) -> str:
        try:
            v = self._ctx.get_config("voice", _DEFAULT_VOICE)
            if isinstance(v, str) and v.strip():
                return v.strip()
        except Exception:
            pass
        return _DEFAULT_VOICE

    def _configured_language(self) -> str:
        try:
            lang = self._ctx.get_config("language_code", "")
            if isinstance(lang, str) and lang.strip():
                return lang.strip()
        except Exception:
            pass
        return ""

    def _headers(self, *, content_type: str | None = None) -> dict[str, str]:
        return _hub_headers(self._api_key(), content_type=content_type)

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "SARVAM AI",
            "tag": "Titli Pan-Indian TTS",
            "env_vars": [
                {
                    "key": "HERMES_VOICE_HUB_URL",
                    "prompt": "Titli (तितली) Voice Hub URL (default http://127.0.0.1:8085)",
                    "url": "",
                },
                {
                    "key": "VOICE_HUB_API_KEY",
                    "prompt": "Optional Voice Hub API key (leave empty if local unauthenticated)",
                    "url": "",
                },
            ],
        }

    def is_available(self) -> bool:
        # Fast & passive per Hermes TTSProvider contract (never block on network)
        return bool(self._base_url())

    def list_voices(self) -> list[dict[str, Any]]:
        url = f"{self._base_url()}/v1/voices"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return []
        voices: list[dict[str, Any]] = []
        for item in data.get("voices") or []:
            if isinstance(item, dict) and item.get("id"):
                voices.append(
                    {
                        "id": str(item["id"]),
                        "display": str(item.get("display_name") or item["id"]),
                        "language": str(item.get("language") or "hi-IN"),
                    }
                )
        return voices

    def default_voice(self) -> Optional[str]:
        configured = self._configured_voice()
        if configured:
            return configured
        return super().default_voice() or _DEFAULT_VOICE

    def warm(self) -> None:
        url = f"{self._base_url()}/health"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                resp.read()
        except Exception as exc:
            logger.debug("Hermes Sarvam Voice Hub warm check skipped: %s", exc)

    def _build_speech_payload(
        self,
        text: str,
        *,
        voice: Optional[str],
        model: Optional[str],
        speed: Optional[float],
        response_format: str,
        language_code: Optional[str] = None,
        style: Optional[str] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model or "bulbul:v4-flash",
            "voice": voice or self.default_voice() or _DEFAULT_VOICE,
            "input": text,
            "response_format": response_format,
        }
        if speed is not None:
            payload["speed"] = max(0.5, min(2.0, float(speed)))
        eff_lang = (language_code or self._configured_language()).strip()
        if eff_lang:
            payload["language_code"] = eff_lang
        if style and style.strip():
            payload["style"] = style.strip()
        return payload

    def synthesize(
        self,
        text: str,
        output_path: str,
        *,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        speed: Optional[float] = None,
        format: str = DEFAULT_OUTPUT_FORMAT,
        language_code: Optional[str] = None,
        style: Optional[str] = None,
        **extra: Any,
    ) -> str:
        fmt = resolve_output_format(format)
        payload = self._build_speech_payload(
            text,
            voice=voice,
            model=model,
            speed=speed,
            response_format=fmt,
            language_code=language_code or extra.get("language_code"),
            style=style or extra.get("style"),
        )
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url()}/v1/audio/speech",
            data=body,
            headers=self._headers(content_type="application/json"),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90.0) as resp:
            audio_bytes = resp.read()

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(audio_bytes)
        return str(out)

    def stream(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        format: str = "pcm",
        speed: Optional[float] = None,
        language_code: Optional[str] = None,
        style: Optional[str] = None,
        **extra: Any,
    ) -> Iterator[bytes]:
        req_fmt = (format or "pcm").lower().strip()
        payload = self._build_speech_payload(
            text,
            voice=voice,
            model=model,
            speed=speed,
            response_format=req_fmt,
            language_code=language_code or extra.get("language_code"),
            style=style or extra.get("style"),
        )
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url()}/v1/audio/speech",
            data=body,
            headers=self._headers(content_type="application/json"),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90.0) as resp:
            sr_hdr = resp.headers.get("X-Audio-Sample-Rate")
            if sr_hdr and sr_hdr.strip().isdigit():
                self.stream_sample_rate = int(sr_hdr.strip())
            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                yield chunk


# ---------------------------------------------------------------------------
# Zero-dependency Sarvam Helper Functions (Mayura Translate & Sarvam Vision)
# ---------------------------------------------------------------------------


def translate_indian_text(
    text: str,
    target_language_code: str,
    *,
    source_language_code: str = "auto",
    mode: str = "modern-colloquial",
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Translate text across Indian languages via Voice Hub ``POST /v1/sarvam/translate``."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("text must be non-empty")

    hub = _resolve_hub_url(base_url)
    payload = {
        "text": cleaned,
        "target_language_code": target_language_code,
        "source_language_code": source_language_code,
        "mode": mode,
    }
    req = urllib.request.Request(
        f"{hub}/v1/sarvam/translate",
        data=json.dumps(payload).encode("utf-8"),
        headers=_hub_headers(api_key, content_type="application/json"),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _encode_multipart(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    content_type: str,
) -> tuple[bytes, str]:
    """Build a pure-stdlib ``multipart/form-data`` request payload."""
    boundary = f"----HermesSarvamBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for key, val in fields.items():
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
                f"{val}\r\n"
            ).encode("utf-8")
        )
    safe_name = filename.replace('"', "")
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{file_field}"; filename="{safe_name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def parse_indian_document(
    file_path: str,
    *,
    language: str = "en-IN",
    output_format: str = "md",
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 90.0,
) -> dict[str, Any]:
    """Parse a local PDF or image scan via Voice Hub ``POST /v1/sarvam/doc-parse`` (Sarvam Vision)."""
    doc = Path(file_path).expanduser().resolve()
    if not doc.is_file():
        raise FileNotFoundError(f"Document not found: {doc}")
    if doc.suffix.lower() not in _ALLOWED_DOC_EXTENSIONS:
        raise ValueError(
            f"Unsupported document type {doc.suffix!r}; allowed: {sorted(_ALLOWED_DOC_EXTENSIONS)}"
        )

    mime = mimetypes.guess_type(doc.name)[0] or "application/octet-stream"
    body, content_type = _encode_multipart(
        fields={"language": language, "output_format": output_format},
        file_field="file",
        filename=doc.name,
        file_bytes=doc.read_bytes(),
        content_type=mime,
    )
    hub = _resolve_hub_url(base_url)
    req = urllib.request.Request(
        f"{hub}/v1/sarvam/doc-parse",
        data=body,
        headers=_hub_headers(api_key, content_type=content_type),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_supported_languages(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Fetch Sarvam's supported Indian languages from Voice Hub ``GET /v1/languages``."""
    hub = _resolve_hub_url(base_url)
    req = urllib.request.Request(
        f"{hub}/v1/languages",
        headers=_hub_headers(api_key),
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def register(ctx: Any) -> None:
    """Hermes Agent plugin entry point for Titli (तितली)."""
    provider = HermesSarvamVoiceTTSProvider(ctx)
    ctx.register_tts_provider(provider)
    logger.info("Registered Titli (तितली) Sarvam AI TTSProvider (%s)", provider.name)
