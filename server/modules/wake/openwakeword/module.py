"""Optional CPU-only pyopen-wakeword detector with graceful fallback when absent."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from hermes_sarvam.interfaces.wake import WakeDetection, WakeWordModule

logger = logging.getLogger(__name__)


class OpenWakeWordModule(WakeWordModule):
    name = "openwakeword"
    sample_rate = 16000
    frame_samples = 1280  # 80 ms @ 16 kHz = 2560 bytes

    def __init__(self) -> None:
        self._features: Any = None
        self._model: Any = None
        self._keyword: str = "hey_hermes"
        self._threshold: float = 0.45
        self._confirm_needed: int = 2
        self._confirm_streak: int = 0
        self._cooldown_s: float = 1.5
        self._last_fire_ts: float = 0.0
        self._pcm_buf = bytearray()
        self._ready = False

    def is_ready(self) -> bool:
        return self._ready and self._model is not None and self._features is not None

    async def load(self, config: dict[str, Any]) -> None:
        self._ready = False
        try:
            from pyopen_wakeword import OpenWakeWord, OpenWakeWordFeatures
        except ImportError:
            logger.info(
                "Optional dependency 'pyopen-wakeword' is not installed; openwakeword disabled."
            )
            return

        raw_path = str(config.get("model_path") or "").strip()
        if not raw_path:
            logger.info("No openwakeword model_path configured; openwakeword disabled.")
            return

        root_dir = Path(str(config.get("_root_dir") or ".")).resolve()
        model_path = Path(raw_path)
        if not model_path.is_absolute():
            model_path = (root_dir / model_path).resolve()
        if not model_path.is_file():
            logger.warning(
                "Wake-word TFLite model not found at %s; openwakeword reporting unready.",
                model_path,
            )
            return

        self._threshold = float(config.get("threshold", 0.45))
        self._confirm_needed = max(1, int(config.get("confirmation_frames", 2)))
        self._cooldown_s = float(config.get("cooldown_s", 1.5))
        self._features = OpenWakeWordFeatures.from_builtin()
        self._model = OpenWakeWord.from_model(str(model_path))
        self._keyword = getattr(self._model, "id", None) or model_path.stem
        self._ready = True
        logger.info(
            "OpenWakeWord ready (model=%s, threshold=%.2f, confirm=%d)",
            model_path.name,
            self._threshold,
            self._confirm_needed,
        )

    async def unload(self) -> None:
        self._ready = False
        self._model = None
        self._features = None
        self._pcm_buf.clear()

    def reset(self) -> None:
        self._pcm_buf.clear()
        self._confirm_streak = 0
        if self._features is not None and hasattr(self._features, "reset"):
            try:
                self._features.reset()
            except Exception:
                pass
        if self._model is not None and hasattr(self._model, "reset"):
            try:
                self._model.reset()
            except Exception:
                pass

    def process_pcm(self, pcm_int16: bytes) -> WakeDetection | None:
        if not self.is_ready() or not pcm_int16:
            return None

        self._pcm_buf.extend(pcm_int16)
        frame_bytes = self.frame_samples * 2
        detected: WakeDetection | None = None

        while len(self._pcm_buf) >= frame_bytes:
            frame = bytes(self._pcm_buf[:frame_bytes])
            del self._pcm_buf[:frame_bytes]

            over = False
            best_score = 0.0
            for emb in self._features.process_streaming(frame):
                for score in self._model.process_streaming(emb):
                    s = float(score)
                    if s > best_score:
                        best_score = s
                    if s >= self._threshold:
                        over = True

            if over:
                self._confirm_streak += 1
                now = time.monotonic()
                if (
                    self._confirm_streak >= self._confirm_needed
                    and (now - self._last_fire_ts) >= self._cooldown_s
                ):
                    self._last_fire_ts = now
                    self._confirm_streak = 0
                    detected = WakeDetection(
                        keyword=self._keyword,
                        score=best_score,
                        timestamp=time.time(),
                    )
            else:
                self._confirm_streak = 0

        return detected


def create_module() -> WakeWordModule:
    return OpenWakeWordModule()
