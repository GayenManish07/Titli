"""Plug-and-play Wake-Word detection module contract."""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class WakeDetection:
    """Returned when a wake phrase triggers."""

    keyword: str
    score: float = 1.0
    timestamp: float = field(default_factory=time.time)


class WakeWordModule(abc.ABC):
    """Abstract base class for CPU-friendly wake-word detectors.

    Consumes streaming 16 kHz mono int16 PCM frames while the floating overlay is
    hidden in the tray, returning a :class:`WakeDetection` when woken.
    """

    name: str = ""
    sample_rate: int = 16000
    frame_samples: int = 1280  # 80 ms @ 16 kHz (standard openWakeWord window)

    @abc.abstractmethod
    async def load(self, config: dict[str, Any]) -> None:
        """Load local wake-word model weights or initialize detector."""

    async def unload(self) -> None:
        """Release detector resources."""

    def is_ready(self) -> bool:
        return True

    @abc.abstractmethod
    def process_pcm(self, pcm_int16: bytes) -> WakeDetection | None:
        """Feed arbitrary-sized 16 kHz mono int16 PCM bytes; return detection if fired."""

    def reset(self) -> None:
        """Clear internal rolling audio buffers after a wake event or mode switch."""
