"""Plug-and-play Speech-to-Text (STT) module contract."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any


@dataclass
class TranscriptionResult:
    """Normalized output of an STT module."""

    text: str
    language: str = "unknown"
    duration_s: float = 0.0
    latency_ms: float = 0.0
    provider: str = ""
    mode: str = "codemix"


class STTModule(abc.ABC):
    """Abstract base class for drop-in STT engines.

    Contributors add an engine at ``server/modules/stt/<name>/module.py``
    exporting ``create_module() -> STTModule``.
    """

    name: str = ""

    @abc.abstractmethod
    async def load(self, config: dict[str, Any]) -> None:
        """Initialize client and validate STT configuration."""

    async def unload(self) -> None:
        """Release STT resources or close HTTP/WS connections."""

    def is_ready(self) -> bool:
        return True

    @abc.abstractmethod
    async def transcribe_pcm(
        self,
        pcm_int16: bytes,
        sample_rate: int = 16000,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe raw int16 little-endian mono PCM into text."""
