"""Plug-and-play Text-to-Speech (TTS) module contract."""

from __future__ import annotations

import abc
import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator


@dataclass
class VoiceProfile:
    """Declarative voice profile loaded from ``voices/<id>/voice.yaml``."""

    id: str
    display_name: str
    engine: str
    language: str = "hi-IN"
    description: str = ""
    speed: float = 1.0
    # Engine-specific parameters (e.g., model, speaker, speakers_by_language, styles, pace, loudness, temperature)
    params: dict[str, Any] = field(default_factory=dict)
    root_dir: Path | None = None

    def resolve_path(self, key: str) -> str | None:
        """Resolve a relative path parameter against this voice's folder."""
        raw = self.params.get(key)
        if not raw or not isinstance(raw, str):
            return None
        p = Path(raw)
        if not p.is_absolute() and self.root_dir is not None:
            p = (self.root_dir / p).resolve()
        return str(p)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "engine": self.engine,
            "language": self.language,
            "description": self.description,
            "speed": self.speed,
        }


class TTSModule(abc.ABC):
    """Abstract base class for drop-in TTS engines.

    Contributors add a new engine by creating ``server/modules/tts/<name>/module.py``
    exporting ``create_module() -> TTSModule`` (or a single ``TTSModule`` subclass).
    """

    name: str = ""
    sample_rate: int = 24000
    channels: int = 1
    sample_width: int = 2  # int16 LE PCM

    @abc.abstractmethod
    async def load(self, config: dict[str, Any], voices: dict[str, VoiceProfile]) -> None:
        """Initialize client/config and prepare voices owned by this engine."""

    async def unload(self) -> None:
        """Release resources or close persistent network sessions."""

    async def reload_voices(self, voices: dict[str, VoiceProfile]) -> None:
        """Refresh voice profiles when ``voices/`` changes (default: no-op)."""

    def is_ready(self) -> bool:
        """True once ``load()`` has succeeded and the engine can synthesize."""
        return True

    def list_voices(self) -> list[VoiceProfile]:
        """Return voices currently served by this engine."""
        return []

    @abc.abstractmethod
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
        """Yield raw int16 little-endian mono PCM chunks at ``self.sample_rate``.

        Implementations MUST respect ``cancel`` (stopping promptly on barge-in)
        and handle optional BCP-47 ``language_code`` and ``style`` persona routing.
        """
        if False:  # pragma: no cover — keeps async generator typing accurate
            yield b""

    async def synthesize_pcm(
        self,
        text: str,
        voice: VoiceProfile,
        *,
        speed: float | None = None,
        cancel: asyncio.Event | None = None,
        language_code: str | None = None,
        style: str | None = None,
        **extra: Any,
    ) -> bytes:
        """Collect all streamed PCM chunks into a single contiguous byte buffer."""
        parts: list[bytes] = []
        async for chunk in self.stream_pcm(
            text,
            voice,
            speed=speed,
            cancel=cancel,
            language_code=language_code,
            style=style,
            **extra,
        ):
            parts.append(chunk)
        return b"".join(parts)
