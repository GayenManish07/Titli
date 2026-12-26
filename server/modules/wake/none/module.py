"""Zero-overhead CPU-free no-op wake-word module (default when no local TFLite model is installed)."""

from __future__ import annotations

from typing import Any

from hermes_sarvam.interfaces.wake import WakeDetection, WakeWordModule


class NoneWakeWordModule(WakeWordModule):
    """No-op wake detector allowing Voice Hub to boot cleanly on any machine."""

    name = "none"
    sample_rate = 16000
    frame_samples = 1280

    def __init__(self) -> None:
        self._loaded = False

    async def load(self, config: dict[str, Any]) -> None:
        self._loaded = True

    async def unload(self) -> None:
        self._loaded = False

    def is_ready(self) -> bool:
        return self._loaded

    def process_pcm(self, pcm_int16: bytes) -> WakeDetection | None:
        return None

    def reset(self) -> None:
        return None


def create_module() -> WakeWordModule:
    return NoneWakeWordModule()
