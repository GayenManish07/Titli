"""Full-duplex WebSocket voice session orchestrator (/ws/voice).

Handles:
- Wake-word detection (sleeping -> listening) when a CPU wake module is active
- All 3 turn-taking modes: wake_continuous, continuous, push_to_talk
- Server-side VAD + Sarvam Saaras v4 multilingual STT (22 Indian languages + code-mix)
- Auto-detected Indian ``language_code`` propagation:
  Saaras STT -> WS ``transcript`` + ``language_detected`` -> Agent ``language_code`` -> Bulbul TTS
- Local voice dismiss/approval matching + Sarvam Prism multilingual intent gate fallback
- Sarvam 105B / Hermes /v1/runs streaming -> ClauseChunker -> Bulbul v4 Flash 24 kHz PCM
- Leading ``[style]`` tag stripping + persona style routing
- Mid-sentence barge-in (``audio_clear``, TTS cancel, ``agent.stop_run``)
- Anti-echo ``audio_playback_done`` worklet drain acknowledgment
- Runtime ``set_language``, ``set_agent``, ``set_voice``, and ``doc_parse`` WS commands
- Bearer / ``Sec-WebSocket-Protocol`` auth (4401) + CSWSH Origin protection (4403)
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import re
import time
import uuid
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .audio_utils import rms_int16
from .chunker import ClauseChunker
from .config import SARVAM_LANGUAGES, get_language_info, normalize_language_code
from .interfaces.agent import AgentEventType
from .registry import ModuleRegistry
from .routes_sarvam import parse_document_with_sarvam
from .vad import BargeInDetector, SarvamPrismIntentGate, UtteranceVAD, matches_command_phrase

logger = logging.getLogger(__name__)
router = APIRouter()

_ACTIVE_SESSIONS: set["VoiceSessionOrchestrator"] = set()

_LEADING_STYLE_TAG_RE = re.compile(r"^\s*\[([a-zA-Z0-9_-]{2,24})\]\s*")
_DEFAULT_STYLE_TAGS = frozenset(
    {"playful", "casual", "thoughtful", "formal", "warm", "cheerful", "calm", "excited", "friendly"}
)


async def broadcast_voices_reloaded(registry: ModuleRegistry) -> None:
    """Broadcast updated voice roster to all connected WebSocket sessions sharing ``registry``."""
    payload = {
        "type": "voices_reloaded",
        "active_voice": registry.active_voice_id,
        "voices": [v.to_public_dict() for v in registry.voices.values()],
    }
    sessions = [s for s in list(_ACTIVE_SESSIONS) if s.registry is registry and not s._closed]
    if not sessions:
        return
    await asyncio.gather(*(s.send_json(payload) for s in sessions), return_exceptions=True)


class VoiceSessionOrchestrator:
    """Owns one connected floating-overlay WebSocket session."""

    def __init__(self, ws: WebSocket, registry: ModuleRegistry) -> None:
        self.ws = ws
        self.registry = registry
        self.cfg = registry.config
        turn_cfg = self.cfg.turn

        self.mode: str = str(turn_cfg.get("default_mode") or "continuous")
        self.state: str = "sleeping" if self.mode == "wake_continuous" else "listening"
        self.session_id: str = str(
            (self.cfg.agent.get("engines") or {}).get(self.registry.active_agent_name, {}).get("session_id")
            or f"hermes-sarvam-{uuid.uuid4().hex[:8]}"
        )

        # Multilingual state: None override = auto-detect via Saaras
        cfg_stt_lang = normalize_language_code(str(self.cfg.stt.get("language") or "unknown"))
        self.language_override: str | None = None if cfg_stt_lang == "unknown" else cfg_stt_lang
        default_voice_lang = "hi-IN"
        if active_v := self.registry.voices.get(self.registry.active_voice_id):
            vl = normalize_language_code(active_v.language)
            if vl != "unknown":
                default_voice_lang = vl
        self.detected_language: str = self.language_override or default_voice_lang

        self.vad = UtteranceVAD(
            rms_threshold=float(turn_cfg.get("vad_rms_threshold", 250.0)),
            min_speech_ms=float(turn_cfg.get("vad_min_speech_ms", 240.0)),
            silence_ms=float(turn_cfg.get("vad_silence_ms", 850.0)),
            max_utterance_s=float(turn_cfg.get("max_utterance_s", 30.0)),
        )
        self.barge_in_enabled: bool = bool(turn_cfg.get("barge_in_enabled", True))
        self.barge_in = BargeInDetector(
            rms_threshold=float(turn_cfg.get("barge_in_rms_threshold", 1400.0)),
            min_ms=float(turn_cfg.get("barge_in_min_ms", 220.0)),
        )
        self.idle_dismiss_s: float = float(turn_cfg.get("idle_dismiss_s", 20.0))
        self.dismiss_phrases: list[str] = list(
            turn_cfg.get("dismiss_phrases") or ["sleep", "dismiss", "goodbye", "bye"]
        )
        self.approval_yes_phrases: list[str] = list(
            turn_cfg.get("approval_yes_phrases") or ["approve", "allow", "yes", "go ahead"]
        )
        self.approval_no_phrases: list[str] = list(
            turn_cfg.get("approval_no_phrases") or ["deny", "reject", "no", "cancel"]
        )

        injected_client = getattr(ws.app.state, "sarvam_http_client", None)
        self.prism_gate = SarvamPrismIntentGate(
            api_key=self.cfg.sarvam_api_key,
            base_url=self.cfg.sarvam_base_url,
            model=str(self.cfg.sarvam.get("prism_model") or "sarvam-prism"),
            enabled=bool(self.cfg.sarvam.get("prism_enabled", True)),
            client=injected_client,
        )

        self._ptt_active = False
        self._ptt_buf = bytearray()
        self._active_turn_task: asyncio.Task[None] | None = None
        self._active_cancel = asyncio.Event()
        self._active_run_id: str = ""
        self._pending_approval: dict[str, Any] | None = None
        self._playback_done_event = asyncio.Event()
        self._playback_turn_id: str = ""
        self._last_activity_ts = time.monotonic()
        self._ws_send_lock = asyncio.Lock()
        self._closed = False
        self._audio_frames_rx = 0
        self._audio_peak_rms = 0.0
        self._last_audio_log_ts = 0.0

    def _effective_language(self, explicit: str | None = None) -> str:
        if explicit:
            norm = normalize_language_code(explicit)
            if norm != "unknown":
                return norm
        if self.language_override and self.language_override != "unknown":
            return self.language_override
        if self.detected_language and self.detected_language != "unknown":
            return self.detected_language
        return "hi-IN"

    async def send_json(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        async with self._ws_send_lock:
            if not self._closed:
                with contextlib.suppress(Exception):
                    await self.ws.send_json(payload)

    async def send_bytes(self, data: bytes) -> None:
        if self._closed or not data:
            return
        async with self._ws_send_lock:
            if not self._closed:
                with contextlib.suppress(Exception):
                    await self.ws.send_bytes(data)

    async def set_state(self, state: str, **extra: Any) -> None:
        self.state = state
        await self.send_json({"type": "state", "state": state, **extra})

    async def run(self) -> None:
        _ACTIVE_SESSIONS.add(self)
        active_voice_id = self.registry.active_voice_id
        try:
            _, active_voice = self.registry.resolve_tts()
            active_voice_id = active_voice.id
        except RuntimeError:
            pass

        await self.send_json(
            {
                "type": "ready",
                "mode": self.mode,
                "state": self.state,
                "session_id": self.session_id,
                "active_voice": active_voice_id,
                "active_agent": self.registry.active_agent_name,
                "active_stt": self.registry.active_stt_name,
                "active_language": self.language_override or "unknown",
                "detected_language": self.detected_language,
                "sarvam_configured": self.cfg.sarvam_configured,
                "hermes_configured": self.cfg.hermes_configured,
                "voices": [v.to_public_dict() for v in self.registry.voices.values()],
                "agents": sorted(self.registry.agent_backends.keys()),
                "languages": SARVAM_LANGUAGES,
                "sample_rate": int(self.cfg.tts.get("sample_rate", 24000)),
                "wake_available": self.registry.get_wake() is not None,
            }
        )

        idle_task = asyncio.create_task(self._idle_watchdog())
        try:
            while True:
                msg = await self.ws.receive()
                msg_type = msg.get("type")
                if msg_type == "websocket.disconnect":
                    break
                if raw_bytes := msg.get("bytes"):
                    await self._handle_audio_frame(raw_bytes)
                elif raw_text := msg.get("text"):
                    await self._handle_control_message(raw_text)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("WS /ws/voice loop closed: %s", exc)
        finally:
            self._closed = True
            _ACTIVE_SESSIONS.discard(self)
            idle_task.cancel()
            await self._cancel_active_turn(notify_audio_clear=False)
            await self.prism_gate.close()

    async def _idle_watchdog(self) -> None:
        """Auto-dismiss the floating overlay back to sleeping after inactivity."""
        while not self._closed:
            await asyncio.sleep(1.0)
            if (
                self.mode == "wake_continuous"
                and self.idle_dismiss_s > 0
                and self.state == "listening"
                and self._pending_approval is None
                and not self._ptt_active
                and not self.vad._confirmed
                and (time.monotonic() - self._last_activity_ts) >= self.idle_dismiss_s
            ):
                logger.info("Idle timeout (%.0fs) reached — auto-hiding overlay", self.idle_dismiss_s)
                await self._dismiss("idle_timeout")

    # ------------------------------------------------------------------
    # Control events from Electron overlay / CLI clients
    # ------------------------------------------------------------------

    async def _handle_control_message(self, raw_text: str) -> None:
        try:
            data = json.loads(raw_text)
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        ctype = str(data.get("type") or "").strip()

        if ctype == "wake":
            await self._wake(keyword="manual", score=1.0)
        elif ctype == "dismiss":
            await self._dismiss("manual")
        elif ctype == "set_mode":
            mode = str(data.get("mode") or "").strip()
            if mode in ("wake_continuous", "continuous", "push_to_talk"):
                self.mode = mode
                self.vad.reset()
                self._ptt_active = False
                self._ptt_buf.clear()
                if mode == "wake_continuous" and self.state == "listening":
                    await self.set_state("sleeping")
                elif mode != "wake_continuous" and self.state == "sleeping":
                    await self.set_state("listening")
                await self.send_json({"type": "mode_changed", "mode": self.mode})
        elif ctype == "ptt_start":
            await self._cancel_active_turn(notify_audio_clear=True)
            self._ptt_active = True
            self._ptt_buf.clear()
            self._last_activity_ts = time.monotonic()
            await self.set_state("listening", ptt=True)
        elif ctype == "ptt_end":
            self._ptt_active = False
            pcm = bytes(self._ptt_buf)
            self._ptt_buf.clear()
            if len(pcm) >= 3200:  # >= 100 ms @ 16 kHz
                await self._process_utterance(pcm)
            else:
                await self.set_state("sleeping" if self.mode == "wake_continuous" else "listening")
        elif ctype == "cancel":
            await self._cancel_active_turn(notify_audio_clear=True)
            self._last_activity_ts = time.monotonic()
            await self.set_state("listening")
        elif ctype == "approval":
            choice = str(data.get("choice") or "deny").strip().lower()
            req_run = str(data.get("run_id") or "").strip() or None
            req_aid = str(data.get("approval_id") or "").strip() or None
            await self._resolve_pending_approval(choice, run_id=req_run, approval_id=req_aid)
        elif ctype == "audio_playback_done":
            done_turn = str(data.get("turn_id") or "").strip()
            if not done_turn or done_turn == self._playback_turn_id:
                self._playback_done_event.set()
        elif ctype == "reload_voices":
            await self.registry.reload_voices()
            await broadcast_voices_reloaded(self.registry)
        elif ctype == "set_voice":
            vid = str(data.get("voice") or "").strip()
            try:
                if vid and vid not in self.registry.voices:
                    await self.registry.reload_voices()
                voice = self.registry.set_active_voice(vid)
                if voice.engine in self.registry.tts_engines:
                    with contextlib.suppress(Exception):
                        await self.registry.ensure_tts_loaded(voice.engine)
                await self.send_json(
                    {
                        "type": "voice_changed",
                        "active_voice": voice.id,
                        "engine": voice.engine,
                        "voice": voice.to_public_dict(),
                    }
                )
            except KeyError as exc:
                await self.send_json({"type": "error", "message": str(exc)})
        elif ctype == "set_language":
            raw_lang = str(data.get("language") or data.get("language_code") or "unknown").strip()
            norm = normalize_language_code(raw_lang)
            if norm == "unknown":
                self.language_override = None
            else:
                self.language_override = norm
                self.detected_language = norm
            info = get_language_info(norm)
            await self.send_json(
                {
                    "type": "language_changed",
                    "language": norm,
                    "name": info["name"],
                    "native_name": info["native_name"],
                }
            )
            await self.send_json(
                {
                    "type": "language_detected",
                    "language": norm,
                    "name": info["name"],
                    "native_name": info["native_name"],
                    "source": "override",
                }
            )
        elif ctype == "set_agent":
            agent_name = str(data.get("agent") or "").strip()
            try:
                await self.registry.switch_agent(agent_name)
                await self.send_json(
                    {"type": "agent_changed", "active_agent": self.registry.active_agent_name}
                )
            except KeyError as exc:
                await self.send_json({"type": "error", "message": str(exc)})
        elif ctype == "doc_parse":
            await self._handle_doc_parse(data)
        elif ctype == "new_session":
            await self._cancel_active_turn(notify_audio_clear=True)
            self.session_id = f"hermes-sarvam-{uuid.uuid4().hex[:8]}"
            await self.send_json({"type": "session_changed", "session_id": self.session_id})
        elif ctype == "client_info":
            mic_label = str(data.get("mic_label") or "").strip()
            if mic_label:
                logger.info("Client active microphone: %s", mic_label)
        elif ctype == "text_input":
            text = str(data.get("text") or "").strip()
            explicit_lang = data.get("language") or data.get("language_code")
            if explicit_lang:
                norm_l = normalize_language_code(str(explicit_lang))
                if norm_l != "unknown":
                    self.detected_language = norm_l
            if text:
                self._last_activity_ts = time.monotonic()
                await self._start_turn(text, language_code=self._effective_language())

    async def _handle_doc_parse(self, data: dict[str, Any]) -> None:
        """Parse a base64-encoded document via Sarvam Vision and optionally explain it aloud."""
        filename = str(data.get("filename") or "document.pdf").strip()
        b64_payload = str(data.get("content_base64") or "").strip()
        if not b64_payload:
            await self.send_json({"type": "error", "message": "doc_parse requires non-empty content_base64"})
            return
        try:
            raw_bytes = base64.b64decode(b64_payload, validate=False)
        except Exception as exc:
            await self.send_json({"type": "error", "message": f"Invalid base64 document payload: {exc}"})
            return

        doc_lang = self._effective_language(data.get("language") or data.get("language_code"))
        output_format = str(data.get("output_format") or "md").strip().lower()
        explain = bool(data.get("explain", True))
        custom_prompt = str(data.get("prompt") or "").strip()

        await self.set_state("tool_running", tool="sarvam_vision", preview=f"Parsing {filename}...")
        injected_client = getattr(self.ws.app.state, "sarvam_http_client", None)
        try:
            parsed = await parse_document_with_sarvam(
                raw_bytes=raw_bytes,
                filename=filename,
                content_type=str(data.get("content_type") or "application/octet-stream"),
                language=doc_lang,
                output_format=output_format,
                api_key=self.cfg.sarvam_api_key,
                base_url=self.cfg.sarvam_base_url,
                poll_interval_s=float(self.cfg.sarvam.get("doc_parse_poll_interval_s", 1.5)),
                timeout_s=float(self.cfg.sarvam.get("doc_parse_timeout_s", 120.0)),
                client=injected_client,
            )
        except Exception as exc:
            logger.warning("WS doc_parse failed: %s", exc)
            await self.send_json({"type": "error", "message": f"Document parse failed: {exc}"})
            await self.set_state("listening")
            return

        content = str(parsed.get("content") or "").strip()
        await self.send_json(
            {
                "type": "doc_parsed",
                "filename": filename,
                "language": parsed.get("language", doc_lang),
                "output_format": parsed.get("output_format", output_format),
                "status": parsed.get("status", "completed"),
                "content": content,
            }
        )

        if explain and content:
            clipped = content[:6000]
            prompt = (
                custom_prompt
                or (
                    f"The user dropped a document named '{filename}'. "
                    "Briefly summarize and explain its key points in spoken language."
                )
            )
            turn_text = f"{prompt}\n\nDocument content:\n{clipped}"
            self._last_activity_ts = time.monotonic()
            await self._start_turn(turn_text, language_code=doc_lang)
        else:
            await self.set_state("listening")

    async def _wake(self, *, keyword: str, score: float) -> None:
        self._last_activity_ts = time.monotonic()
        self.vad.reset()
        if wake := self.registry.get_wake():
            wake.reset()
        await self.send_json({"type": "wake_detected", "keyword": keyword, "score": round(score, 3)})
        await self.set_state("listening")

    async def _dismiss(self, reason: str) -> None:
        await self._cancel_active_turn(notify_audio_clear=True)
        self.vad.reset()
        self._ptt_active = False
        self._ptt_buf.clear()
        if wake := self.registry.get_wake():
            wake.reset()
        await self.send_json({"type": "dismissed", "reason": reason})
        await self.set_state("sleeping")

    # ------------------------------------------------------------------
    # Streaming 16 kHz mic PCM input
    # ------------------------------------------------------------------

    async def _handle_audio_frame(self, pcm_int16: bytes) -> None:
        self._audio_frames_rx += 1
        frame_rms = rms_int16(pcm_int16)
        if frame_rms > self._audio_peak_rms:
            self._audio_peak_rms = frame_rms
        now = time.monotonic()
        if self._audio_frames_rx == 1:
            logger.info(
                "First mic PCM frame received (%d bytes, rms=%.1f, state=%s, mode=%s)",
                len(pcm_int16),
                frame_rms,
                self.state,
                self.mode,
            )
            self._last_audio_log_ts = now
        elif (now - self._last_audio_log_ts) >= 10.0:
            logger.debug(
                "Mic stream alive: frames=%d peak_rms=%.1f state=%s mode=%s",
                self._audio_frames_rx,
                self._audio_peak_rms,
                self.state,
                self.mode,
            )
            self._audio_peak_rms = 0.0
            self._last_audio_log_ts = now

        # 1. Push-to-talk capture overrides VAD
        if self._ptt_active:
            self._ptt_buf.extend(pcm_int16)
            return

        # 2. Sleeping -> wake-word detection on CPU
        if self.state == "sleeping":
            if self.mode == "wake_continuous":
                wake = self.registry.get_wake()
                if wake is not None:
                    hit = wake.process_pcm(pcm_int16)
                    if hit is not None:
                        logger.info("Wake word detected: %s (score=%.3f)", hit.keyword, hit.score)
                        await self._wake(keyword=hit.keyword, score=hit.score)
            return

        # 3. Speaking -> barge-in monitor
        if self.state == "speaking":
            if self.barge_in_enabled and self.barge_in.feed(pcm_int16):
                logger.info("Barge-in triggered by user speech")
                await self._cancel_active_turn(notify_audio_clear=True)
                self._last_activity_ts = time.monotonic()
                self.vad.reset()
                self.vad.feed(pcm_int16)
                await self.set_state("listening", barge_in=True)
            return

        # 4. Listening (or awaiting voice approval) -> VAD endpointing
        if self.state in ("listening", "approval_needed") and self.mode != "push_to_talk":
            utterance, _rms = self.vad.feed(pcm_int16)
            if utterance is not None:
                await self._process_utterance(utterance)

    # ------------------------------------------------------------------
    # STT -> Language Propagation -> Dismiss/Approval/Prism -> Agent -> TTS
    # ------------------------------------------------------------------

    async def _process_utterance(self, pcm_16k: bytes) -> None:
        prev_state = self.state
        if prev_state != "approval_needed":
            await self.set_state("transcribing")

        try:
            utt_dur_s = len(pcm_16k) / float(16000 * 2)
            utt_rms = rms_int16(pcm_16k)
            stt = self.registry.get_stt()
            stt_lang = self.language_override or str(self.cfg.stt.get("language") or "unknown").strip() or "unknown"
            res = await stt.transcribe_pcm(pcm_16k, 16000, language=stt_lang)
            logger.info(
                "STT utterance %.2fs (rms=%.0f, lang=%s->%s, %.0fms): %r",
                utt_dur_s,
                utt_rms,
                stt_lang,
                res.language,
                res.latency_ms,
                res.text,
            )
        except Exception as exc:
            logger.exception("STT failed: %s", exc)
            await self.send_json({"type": "error", "message": f"STT error: {exc}"})
            await self.set_state("listening")
            return

        transcript = res.text.strip()
        if not transcript:
            await self.set_state(prev_state if prev_state == "approval_needed" else "listening")
            return

        self._last_activity_ts = time.monotonic()

        # Propagate auto-detected Indian language from Saaras STT
        detected = normalize_language_code(res.language)
        if detected != "unknown":
            self.detected_language = detected
        effective_lang = self._effective_language()
        lang_info = get_language_info(effective_lang)

        await self.send_json(
            {
                "type": "transcript",
                "role": "user",
                "text": transcript,
                "language": effective_lang,
                "final": True,
                "stt_ms": round(res.latency_ms, 1),
            }
        )
        await self.send_json(
            {
                "type": "language_detected",
                "language": effective_lang,
                "name": lang_info["name"],
                "native_name": lang_info["native_name"],
                "source": "override" if self.language_override else "saaras",
            }
        )

        # 1. Fast local regex checks for approval / dismiss
        if self._pending_approval is not None:
            if matches_command_phrase(transcript, self.approval_yes_phrases):
                await self._resolve_pending_approval("once")
                return
            if matches_command_phrase(transcript, self.approval_no_phrases):
                await self._resolve_pending_approval("deny")
                return

        if matches_command_phrase(transcript, self.dismiss_phrases):
            await self._dismiss("voice_command")
            return

        # 2. Multilingual Sarvam Prism intent gate fallback when local regex didn't match
        if self.prism_gate.is_available:
            prism_intent = await self.prism_gate.classify(
                transcript,
                pending_approval=(self._pending_approval is not None),
            )
            if self._pending_approval is not None and prism_intent == "approve":
                await self._resolve_pending_approval("once")
                return
            if self._pending_approval is not None and prism_intent == "deny":
                await self._resolve_pending_approval("deny")
                return
            if prism_intent == "dismiss":
                await self._dismiss("voice_command_prism")
                return

        await self._start_turn(transcript, stt_ms=res.latency_ms, language_code=effective_lang)

    async def _resolve_pending_approval(
        self,
        choice: str,
        *,
        run_id: str | None = None,
        approval_id: str | None = None,
    ) -> None:
        pending = self._pending_approval
        if pending is None:
            return
        pending_run = pending.get("run_id") or self._active_run_id
        pending_aid = pending.get("approval_id") or None
        if run_id and pending_run and run_id != pending_run:
            return
        if approval_id and pending_aid and approval_id != pending_aid:
            return

        exec_gen = pending.get("execution_generation")
        agent = self.registry.get_agent()
        kwargs: dict[str, Any] = {"approval_id": pending_aid}
        if exec_gen is not None:
            kwargs["execution_generation"] = exec_gen
        ok = await agent.respond_approval(pending_run, choice, **kwargs)
        if ok:
            self._pending_approval = None
        await self.send_json(
            {"type": "approval_resolved", "run_id": pending_run, "choice": choice, "ok": ok}
        )
        if ok and self._active_turn_task is not None and not self._active_turn_task.done():
            await self.set_state("thinking")

    async def _cancel_active_turn(self, *, notify_audio_clear: bool) -> None:
        self._active_cancel.set()
        self._playback_done_event.set()
        self._pending_approval = None
        run_id = self._active_run_id
        self._active_run_id = ""

        if notify_audio_clear:
            await self.send_json({"type": "audio_clear"})

        if run_id:
            with contextlib.suppress(Exception):
                agent = self.registry.get_agent()
                await agent.stop_run(run_id)

        task = self._active_turn_task
        self._active_turn_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _start_turn(
        self,
        user_text: str,
        *,
        stt_ms: float = 0.0,
        language_code: str | None = None,
    ) -> None:
        await self._cancel_active_turn(notify_audio_clear=True)
        self._active_cancel = asyncio.Event()
        lang = self._effective_language(language_code)
        self._active_turn_task = asyncio.create_task(
            self._run_turn(user_text, stt_ms=stt_ms, language_code=lang)
        )

    async def _run_turn(
        self,
        user_text: str,
        *,
        stt_ms: float = 0.0,
        language_code: str = "hi-IN",
    ) -> None:
        cancel = self._active_cancel
        turn_id = uuid.uuid4().hex[:8]
        t_turn_start = time.perf_counter()
        llm_ttft_ms: float | None = None
        tts_ttfa_ms: float | None = None
        t_first_clause: float | None = None

        await self.set_state("thinking")

        chunker_cfg = self.cfg.tts.get("chunker") or {}
        chunker = ClauseChunker(
            first_clause_min_chars=int(chunker_cfg.get("first_clause_min_chars", 24)),
            first_clause_max_chars=int(chunker_cfg.get("first_clause_max_chars", 110)),
            sentence_min_chars=int(chunker_cfg.get("sentence_min_chars", 40)),
            sentence_max_chars=int(chunker_cfg.get("sentence_max_chars", 220)),
        )

        tts_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=32)
        audio_started = False
        pcm_bytes_sent = 0
        audio_sample_rate = int(self.cfg.tts.get("sample_rate", 24000))
        spoken_reply: list[str] = []
        turn_style: str | None = None

        async def _tts_consumer() -> None:
            nonlocal audio_started, tts_ttfa_ms, pcm_bytes_sent, audio_sample_rate, turn_style
            try:
                engine, voice = self.registry.resolve_tts()
                if not engine.is_ready() and voice.engine in self.registry.tts_engines:
                    with contextlib.suppress(Exception):
                        engine = await self.registry.ensure_tts_loaded(voice.engine)
            except Exception as exc:
                logger.exception("TTS resolution failed: %s", exc)
                await self.send_json({"type": "error", "message": f"TTS unavailable: {exc}"})
                return

            known_styles = set(_DEFAULT_STYLE_TAGS)
            if isinstance(voice.params.get("styles"), dict):
                known_styles.update(str(k).strip().lower() for k in voice.params["styles"].keys())

            audio_sample_rate = engine.sample_rate
            while not cancel.is_set():
                clause = await tts_queue.get()
                if clause is None:
                    break
                if cancel.is_set():
                    break
                m = _LEADING_STYLE_TAG_RE.match(clause)
                if m and m.group(1).strip().lower() in known_styles:
                    turn_style = m.group(1).strip().lower()
                    clause = clause[m.end() :].strip()
                    if not clause:
                        continue
                t_synth_start = time.perf_counter()
                try:
                    async for pcm in engine.stream_pcm(
                        clause,
                        voice,
                        cancel=cancel,
                        language_code=language_code,
                        style=turn_style,
                    ):
                        if cancel.is_set():
                            break
                        if not audio_started:
                            audio_started = True
                            audio_sample_rate = engine.sample_rate
                            tts_ttfa_ms = (time.perf_counter() - (t_first_clause or t_synth_start)) * 1000.0
                            total_ttfa_ms = stt_ms + (time.perf_counter() - t_turn_start) * 1000.0
                            self.barge_in.reset()
                            await self.set_state("speaking")
                            await self.send_json(
                                {
                                    "type": "audio_start",
                                    "turn_id": turn_id,
                                    "sample_rate": engine.sample_rate,
                                    "channels": engine.channels,
                                    "voice": voice.id,
                                    "engine": engine.name,
                                    "language": language_code,
                                    "style": turn_style,
                                }
                            )
                            await self.send_json(
                                {
                                    "type": "metrics",
                                    "turn_id": turn_id,
                                    "stt_ms": round(stt_ms, 1),
                                    "llm_ttft_ms": round(llm_ttft_ms or 0.0, 1),
                                    "tts_ttfa_ms": round(tts_ttfa_ms, 1),
                                    "total_ttfa_ms": round(total_ttfa_ms, 1),
                                }
                            )
                        pcm_bytes_sent += len(pcm)
                        await self.send_bytes(pcm)
                except Exception as exc:
                    logger.exception("TTS streaming chunk failed: %s", exc)
                    await self.send_json({"type": "error", "message": f"TTS error: {exc}"})
                    break

            if audio_started and not cancel.is_set():
                self._playback_turn_id = turn_id
                self._playback_done_event.clear()
                await self.send_json({"type": "audio_end", "turn_id": turn_id})

        tts_task = asyncio.create_task(_tts_consumer())

        async def _enqueue_tts(item: str | None) -> bool:
            if cancel.is_set() or tts_task.done():
                return False
            put_task = asyncio.create_task(tts_queue.put(item))
            done, _ = await asyncio.wait(
                {put_task, tts_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if put_task in done:
                return True
            put_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await put_task
            return False

        agent = self.registry.get_agent()
        spoken_prefix = str(self.cfg.agent.get("spoken_style_prefix") or "").strip()

        try:
            async for ev in agent.stream_turn(
                user_text,
                session_id=self.session_id,
                system_prefix=spoken_prefix,
                language_code=language_code,
            ):
                if cancel.is_set():
                    break

                if ev.type == AgentEventType.RUN_STARTED:
                    self._active_run_id = ev.run_id
                elif ev.type == AgentEventType.TOOL_STARTED:
                    await self.set_state("tool_running", tool=ev.tool, preview=ev.preview)
                elif ev.type == AgentEventType.TOOL_COMPLETED:
                    if not audio_started:
                        await self.set_state("thinking")
                elif ev.type == AgentEventType.APPROVAL_REQUEST:
                    self._pending_approval = {
                        "run_id": ev.run_id or self._active_run_id,
                        "approval_id": ev.approval_id,
                        "execution_generation": ev.execution_generation,
                    }
                    await self.set_state("approval_needed", tool="approval")
                    await self.send_json(
                        {
                            "type": "approval_request",
                            "run_id": ev.run_id or self._active_run_id,
                            "approval_id": ev.approval_id,
                            "execution_generation": ev.execution_generation,
                            "command": ev.command,
                            "description": ev.description,
                            "choices": ev.choices,
                        }
                    )
                elif ev.type == AgentEventType.APPROVAL_SETTLED:
                    self._pending_approval = None
                    await self.send_json(
                        {
                            "type": "approval_resolved",
                            "run_id": ev.run_id or self._active_run_id,
                            "choice": ev.text,
                            "ok": True,
                        }
                    )
                    if not audio_started:
                        await self.set_state("thinking")
                elif ev.type == AgentEventType.TEXT_DELTA and ev.text:
                    if llm_ttft_ms is None:
                        llm_ttft_ms = (time.perf_counter() - t_turn_start) * 1000.0
                    spoken_reply.append(ev.text)
                    display_text = _LEADING_STYLE_TAG_RE.sub("", "".join(spoken_reply), count=1)
                    await self.send_json(
                        {
                            "type": "transcript",
                            "role": "assistant",
                            "text": display_text,
                            "language": language_code,
                            "final": False,
                            "turn_id": turn_id,
                        }
                    )
                    for clause in chunker.feed(ev.text):
                        if t_first_clause is None:
                            t_first_clause = time.perf_counter()
                        await _enqueue_tts(clause)
                elif ev.type == AgentEventType.ERROR:
                    await self.send_json({"type": "error", "message": ev.text})
                    break
                elif ev.type == AgentEventType.RUN_COMPLETED:
                    break

            if not cancel.is_set():
                for tail in chunker.flush():
                    if t_first_clause is None:
                        t_first_clause = time.perf_counter()
                    await _enqueue_tts(tail)
                if spoken_reply:
                    final_display = _LEADING_STYLE_TAG_RE.sub("", "".join(spoken_reply), count=1).strip()
                    await self.send_json(
                        {
                            "type": "transcript",
                            "role": "assistant",
                            "text": final_display,
                            "language": language_code,
                            "final": True,
                            "turn_id": turn_id,
                        }
                    )
        except asyncio.CancelledError:
            cancel.set()
            raise
        except Exception as exc:
            logger.exception("Agent turn failed: %s", exc)
            await self.send_json({"type": "error", "message": f"Agent error: {exc}"})
        finally:
            if cancel.is_set() or tts_task.done():
                if not tts_task.done():
                    tts_task.cancel()
            else:
                await _enqueue_tts(None)
            try:
                await tts_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.exception("TTS consumer crashed: %s", exc)
                await self.send_json({"type": "error", "message": f"TTS error: {exc}"})

            # Hold 'speaking' state until the client's AudioWorklet finishes draining buffered PCM
            # (or barge-in/cancel fires, or bounded fallback timeout elapses) to prevent self-echo loops.
            if audio_started and not cancel.is_set() and not self._closed:
                audio_dur_s = pcm_bytes_sent / float(max(1, audio_sample_rate * 2))
                wait_timeout_s = min(65.0, max(2.0, audio_dur_s + 2.0))
                done_wait = asyncio.create_task(self._playback_done_event.wait())
                cancel_wait = asyncio.create_task(cancel.wait())
                try:
                    await asyncio.wait(
                        {done_wait, cancel_wait},
                        timeout=wait_timeout_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for t in (done_wait, cancel_wait):
                        if not t.done():
                            t.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await t

            self._active_run_id = ""
            self._pending_approval = None
            self._last_activity_ts = time.monotonic()
            if not cancel.is_set() and not self._closed:
                self.vad.reset()
                await self.set_state("listening")


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _extract_ws_token_and_subprotocol(ws: WebSocket) -> tuple[str, str | None]:
    """Extract auth token from Authorization header, Sec-WebSocket-Protocol, or ?token=."""
    selected_subproto: str | None = None
    proto_token = ""
    raw_proto = ws.headers.get("sec-websocket-protocol") or ""
    for part in (p.strip() for p in raw_proto.split(",") if p.strip()):
        if part == "hermes-voice-v1":
            selected_subproto = part
        elif part.startswith("hermes-token."):
            proto_token = part[len("hermes-token.") :]

    auth = ws.headers.get("authorization") or ""
    header_token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    query_token = (ws.query_params.get("token") or "").strip()
    token = header_token or proto_token or query_token
    return token, selected_subproto


def _ws_origin_allowed(origin: str | None, cors_origins: list[str], *, authenticated: bool) -> bool:
    """Prevent Cross-Site WebSocket Hijacking (CSWSH) from arbitrary web origins."""
    if not origin:
        return True
    cleaned = origin.strip()
    lower = cleaned.lower()
    if lower in ("null", "file://"):
        return authenticated or lower == "file://"
    if cleaned in cors_origins and cleaned != "*":
        return True
    parsed = urlparse(cleaned)
    if parsed.scheme == "app":
        return True
    if parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in _LOOPBACK_HOSTS:
        return True
    return False


@router.websocket("/ws/voice")
async def voice_websocket(ws: WebSocket) -> None:
    cfg = ws.app.state.config
    expected_key = cfg.effective_hub_api_key
    token, subprotocol = _extract_ws_token_and_subprotocol(ws)
    authenticated = False
    if expected_key:
        if not token or not hmac.compare_digest(token, expected_key):
            await ws.close(code=4401)
            return
        authenticated = True

    origin = ws.headers.get("origin")
    cors_origins = list(cfg.server.get("cors_origins") or [])
    if not _ws_origin_allowed(origin, cors_origins, authenticated=authenticated):
        logger.warning("Rejected WebSocket connection from disallowed Origin: %r", origin)
        await ws.close(code=4403)
        return

    await ws.accept(subprotocol=subprotocol)
    orchestrator = VoiceSessionOrchestrator(ws, ws.app.state.registry)
    await orchestrator.run()
