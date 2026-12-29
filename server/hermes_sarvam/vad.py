"""Low-latency server-side VAD, barge-in detector, local command matchers, and Sarvam Prism intent gate."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import deque
from typing import Any

import httpx

from .audio_utils import rms_int16
from .config import is_placeholder_key

logger = logging.getLogger(__name__)

_SPACE_RE = re.compile(r"\s+")
_VALID_INTENTS = frozenset({"dismiss", "approve", "deny", "none"})


def normalize_spoken_command(text: str) -> str:
    """Normalize spoken text across Latin and Indic scripts while preserving combining vowel marks."""
    chars: list[str] = []
    for ch in (text or "").lower():
        if ch == "'":
            chars.append(ch)
            continue
        cat = unicodedata.category(ch)
        # Keep Letters (L*), Combining Marks / Indic matras (M*), Numbers (N*), and whitespace (Z*)
        if cat[0] in ("L", "M", "N"):
            chars.append(ch)
        elif cat[0] == "Z" or ch.isspace():
            chars.append(" ")
        else:
            chars.append(" ")
    return _SPACE_RE.sub(" ", "".join(chars)).strip()


def matches_command_phrase(transcript: str, phrases: list[str]) -> bool:
    """True when ``transcript`` is a clean short match for one of ``phrases``."""
    norm = normalize_spoken_command(transcript)
    if not norm:
        return False
    # Ignore long conversational sentences that happen to contain a dismiss word
    if len(norm.split()) > 6:
        return False
    for raw in phrases:
        p = normalize_spoken_command(raw)
        if not p:
            continue
        if norm == p or norm.startswith(p + " ") or norm.endswith(" " + p):
            return True
    return False


class SarvamPrismIntentGate:
    """Optional multilingual intent classifier powered by Sarvam Prism (``sarvam-prism``).

    Invoked only when local regex matching did not trigger AND a real (non-placeholder)
    ``SARVAM_API_KEY`` is configured. Classifies short Indian-language or code-mixed
    utterances into ``"dismiss"``, ``"approve"``, ``"deny"``, or ``"none"`` via Sarvam's
    System One Decisions API (``POST /v2/systemone``, zero generated output tokens).
    Degrades cleanly to ``"none"`` when offline or unconfigured.
    """

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://api.sarvam.ai",
        model: str = "sarvam-prism",
        enabled: bool = True,
        timeout_s: float = 4.0,
        dismiss_threshold: float = 0.65,
        choice_threshold: float = 0.50,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or "https://api.sarvam.ai").rstrip("/")
        self.model = model or "sarvam-prism"
        self.enabled = enabled
        self.timeout_s = timeout_s
        self.dismiss_threshold = float(dismiss_threshold)
        self.choice_threshold = float(choice_threshold)
        self._external_client = client
        self._owned_client: httpx.AsyncClient | None = None

    @property
    def is_available(self) -> bool:
        return self.enabled and not is_placeholder_key(self.api_key)

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=self.timeout_s)
        return self._owned_client

    async def close(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    async def classify(
        self,
        transcript: str,
        *,
        pending_approval: bool = False,
    ) -> str:
        """Classify a multilingual transcript into ``dismiss``, ``approve``, ``deny``, or ``none``."""
        text = (transcript or "").strip()
        if not text or not self.is_available:
            return "none"
        # Long utterances are normal conversation, never terse control commands
        if len(text.split()) > 16:
            return "none"

        url = f"{self.base_url}/v2/systemone"
        headers = {
            "api-subscription-key": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if pending_approval:
            payload: dict[str, Any] = {
                "model": self.model,
                "state": text,
                "questions": {
                    "intent": {
                        "type": "choice",
                        "instructions": (
                            "Classify the user's spoken voice reply (any Indian language, "
                            "Hinglish, Tanglish, or English) to a pending tool-approval prompt."
                        ),
                        "criteria": {
                            "approve": "The user approves, confirms, or tells the assistant to go ahead.",
                            "deny": "The user denies, rejects, cancels, or blocks the tool action.",
                            "dismiss": "The user tells the assistant to sleep, hide, or end the session.",
                            "none": "Normal conversation or an unrelated question.",
                        },
                    }
                },
            }
        else:
            payload = {
                "model": self.model,
                "state": text,
                "questions": {
                    "dismiss": {
                        "type": "noul",
                        "instructions": (
                            "Is the user asking the voice assistant to sleep, hide, stop listening, "
                            "close itself, or end the session (in any Indian language, Hinglish, or English)?"
                        ),
                    }
                },
            }

        try:
            client = self._get_client()
            resp = await client.post(url, headers=headers, json=payload, timeout=self.timeout_s)
            if resp.status_code != 200:
                logger.debug("Sarvam Prism returned HTTP %s; falling back to 'none'", resp.status_code)
                return "none"
            data = resp.json()

            # Primary: Sarvam System One (/v2/systemone) structured probability response
            answers = data.get("answers")
            if isinstance(answers, dict):
                if pending_approval:
                    ans = answers.get("intent") or {}
                    choice = str(ans.get("choice") or "").strip().lower()
                    probs = ans.get("probabilities") or {}
                    prob = float(probs.get(choice, ans.get("confidence", 0.0))) if choice else 0.0
                    if choice in _VALID_INTENTS and prob >= self.choice_threshold:
                        return choice
                    return "none"
                ans = answers.get("dismiss") or {}
                score = float(ans.get("noul", 0.0))
                return "dismiss" if score >= self.dismiss_threshold else "none"

            # Fallback: OpenAI-style chat response (if a chat model is configured)
            choices = data.get("choices") or []
            if not choices:
                return "none"
            raw_content = str((choices[0].get("message") or {}).get("content") or "").strip()
            intent = self._parse_intent(raw_content)
            if not pending_approval and intent in ("approve", "deny"):
                return "none"
            return intent
        except Exception as exc:
            logger.debug("Sarvam Prism intent gate fallback ('none'): %s", exc)
            return "none"

    @staticmethod
    def _parse_intent(raw: str) -> str:
        cleaned = (raw or "").strip()
        if not cleaned:
            return "none"
        # Support JSON responses such as {"intent": "dismiss"}
        if cleaned.startswith("{"):
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    val = str(parsed.get("intent") or parsed.get("label") or "").strip().lower()
                    if val in _VALID_INTENTS:
                        return val
            except ValueError:
                pass
        first_token = normalize_spoken_command(cleaned).split()
        if first_token and first_token[0] in _VALID_INTENTS:
            return first_token[0]
        lower = cleaned.lower()
        for label in ("dismiss", "approve", "deny"):
            if re.search(rf"\b{label}\b", lower):
                return label
        return "none"


class UtteranceVAD:
    """Streaming 16 kHz int16 VAD with pre-roll ring buffer and silence endpointing."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        rms_threshold: float = 450.0,
        min_speech_ms: float = 280.0,
        silence_ms: float = 950.0,
        max_utterance_s: float = 30.0,
        preroll_ms: float = 320.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.rms_threshold = rms_threshold
        self.min_speech_ms = min_speech_ms
        self.silence_ms = silence_ms
        self.max_utterance_s = max_utterance_s
        self.preroll_bytes = int(sample_rate * 2 * (preroll_ms / 1000.0))

        self._preroll: deque[bytes] = deque()
        self._preroll_len = 0
        self._buf = bytearray()
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_ms = 0.0
        self._confirmed = False

    def reset(self) -> None:
        self._preroll.clear()
        self._preroll_len = 0
        self._buf.clear()
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_ms = 0.0
        self._confirmed = False

    def feed(self, pcm_int16: bytes) -> tuple[bytes | None, float]:
        """Consume a 16 kHz mono int16 PCM chunk.

        Returns ``(completed_utterance_pcm_or_None, chunk_rms)``.
        """
        if not pcm_int16:
            return None, 0.0

        rms = rms_int16(pcm_int16)
        chunk_ms = (len(pcm_int16) / float(self.sample_rate * 2)) * 1000.0
        is_voiced = rms >= self.rms_threshold

        if not self._in_speech:
            if is_voiced:
                self._in_speech = True
                self._confirmed = False
                self._speech_ms = chunk_ms
                self._silence_ms = 0.0
                self._total_ms = chunk_ms
                self._buf.clear()
                for pre in self._preroll:
                    self._buf.extend(pre)
                self._buf.extend(pcm_int16)
                self._preroll.clear()
                self._preroll_len = 0
                if self._speech_ms >= self.min_speech_ms:
                    self._confirmed = True
            else:
                self._preroll.append(pcm_int16)
                self._preroll_len += len(pcm_int16)
                while self._preroll and self._preroll_len > self.preroll_bytes:
                    popped = self._preroll.popleft()
                    self._preroll_len -= len(popped)
            return None, rms

        self._buf.extend(pcm_int16)
        self._total_ms += chunk_ms
        if is_voiced:
            self._speech_ms += chunk_ms
            self._silence_ms = 0.0
            if self._speech_ms >= self.min_speech_ms:
                self._confirmed = True
        else:
            self._silence_ms += chunk_ms

        if self._total_ms >= self.max_utterance_s * 1000.0:
            return self.force_finalize(), rms

        if self._silence_ms >= self.silence_ms:
            if self._confirmed:
                data = bytes(self._buf)
                self.reset()
                return data, rms
            self.reset()

        return None, rms

    def force_finalize(self) -> bytes | None:
        """Flush buffered audio immediately (used for push-to-talk release or max cap)."""
        if not self._buf:
            self.reset()
            return None
        data = bytes(self._buf)
        self.reset()
        return data


class BargeInDetector:
    """Sustained-energy detector gated above speaker echo floor for mid-speech interruption."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        rms_threshold: float = 1400.0,
        min_ms: float = 220.0,
        grace_ms: float = 350.0,
        adaptive_echo_guard: bool = False,
        echo_margin: float = 1.35,
        max_threshold: float = 3600.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.rms_threshold = rms_threshold
        self.min_ms = min_ms
        self.grace_ms = grace_ms
        self.adaptive_echo_guard = adaptive_echo_guard
        self.echo_margin = max(1.0, float(echo_margin))
        self.max_threshold = max(float(rms_threshold), float(max_threshold))
        self._elapsed_ms = 0.0
        self._voiced_ms = 0.0
        self._echo_samples: list[float] = []
        self._echo_baseline_rms = 0.0
        self._recent_frames: deque[bytes] = deque(maxlen=5)
        self.last_rms = 0.0

    @property
    def effective_threshold(self) -> float:
        """Current barge-in RMS threshold after applying capped P75 speaker echo margin."""
        if not self.adaptive_echo_guard or self._echo_baseline_rms <= 0.0:
            return self.rms_threshold
        adapted = self._echo_baseline_rms * self.echo_margin
        return min(self.max_threshold, max(self.rms_threshold, adapted))

    def drain_trigger_frames(self) -> list[bytes]:
        """Return buffered leading speech frames captured while confirming barge-in."""
        frames = list(self._recent_frames)
        self._recent_frames.clear()
        return frames

    def reset(self) -> None:
        self._elapsed_ms = 0.0
        self._voiced_ms = 0.0
        self._echo_samples.clear()
        self._echo_baseline_rms = 0.0
        self._recent_frames.clear()
        self.last_rms = 0.0

    def _update_echo_baseline(self, rms: float) -> None:
        self._echo_samples.append(rms)
        ordered = sorted(self._echo_samples)
        # 75th-percentile ignores isolated plosive spikes while tracking steady speaker bleed
        idx = int((len(ordered) - 1) * 0.75)
        self._echo_baseline_rms = ordered[idx]

    def feed(self, pcm_int16: bytes) -> bool:
        if not pcm_int16:
            return False
        chunk_ms = (len(pcm_int16) / float(self.sample_rate * 2)) * 1000.0
        rms = rms_int16(pcm_int16)
        self.last_rms = rms
        if self._elapsed_ms < self.grace_ms:
            self._elapsed_ms += chunk_ms
            # Sample speaker bleed after initial output latency (~100 ms) so echo floor is accurate
            if self.adaptive_echo_guard and self._elapsed_ms >= 100.0:
                self._update_echo_baseline(rms)
            return False
        self._elapsed_ms += chunk_ms
        if rms >= self.effective_threshold:
            self._recent_frames.append(pcm_int16)
            self._voiced_ms += chunk_ms
            if self._voiced_ms >= self.min_ms:
                self._voiced_ms = 0.0
                return True
        else:
            if self.adaptive_echo_guard:
                # Isolated 1-frame echo spikes reset immediately (preventing slow ratcheting),
                # while multi-frame human speech tolerates a brief inter-syllable dip.
                decay = 1.0 if self._voiced_ms < 150.0 else 0.7
            else:
                decay = 0.5
            self._voiced_ms = max(0.0, self._voiced_ms - chunk_ms * decay)
            if self._voiced_ms == 0.0:
                self._recent_frames.clear()
        return False
