"""Native Hermes Agent /v1/runs SSE backend with Indian language context propagation.

Connects to Hermes Agent's APIServerAdapter (default ``http://127.0.0.1:8642``),
preserving sessions, tool progress streaming, voice/UI tool approvals
(including ``execution_generation`` session-authority validation), and ``/stop``
barge-in cancellation. Injects detected BCP-47 ``language_code`` instructions into
``instructions`` so Hermes Agent (running ``sarvam-105b`` via
``https://api.sarvam.ai/v2``) replies naturally in the user's spoken language.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, AsyncIterator

import httpx

from hermes_sarvam.config import get_language_info, is_placeholder_key, normalize_language_code
from hermes_sarvam.interfaces.agent import AgentBackend, AgentEvent, AgentEventType

logger = logging.getLogger(__name__)


def _resolve_hermes_key(config: dict[str, Any]) -> str:
    if "api_key" in config and config["api_key"] is not None:
        raw = str(config["api_key"]).strip()
        if not (raw.startswith("${") and raw.endswith("}")):
            return raw
    return str(os.environ.get("HERMES_API_KEY") or "").strip()


class HermesRunsAgentBackend(AgentBackend):
    """Connects directly to Hermes APIServerAdapter (default http://127.0.0.1:8642)."""

    name = "hermes_runs"

    def __init__(self) -> None:
        self._base_url: str = "http://127.0.0.1:8642"
        self._api_key: str = ""
        self._model: str = "hermes-agent"
        self._default_session_id: str = "hermes-sarvam-default"
        self._client: httpx.AsyncClient | None = None

    def is_ready(self) -> bool:
        return self._client is not None

    async def load(self, config: dict[str, Any]) -> None:
        await self.unload()
        self._base_url = str(config.get("base_url") or "http://127.0.0.1:8642").rstrip("/")
        self._api_key = _resolve_hermes_key(config)
        self._model = str(config.get("model") or "hermes-agent").strip()
        self._default_session_id = str(config.get("session_id") or "hermes-sarvam-default").strip()
        timeout_s = float(config.get("timeout_s", 180.0))
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(connect=5.0, read=timeout_s, write=15.0, pool=10.0),
        )

    async def unload(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _headers(self, session_id: str | None = None) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key and not is_placeholder_key(self._api_key):
            hdrs["Authorization"] = f"Bearer {self._api_key}"
        sid = session_id or self._default_session_id
        if sid:
            hdrs["X-Hermes-Session-Id"] = sid
        return hdrs

    @staticmethod
    def _compose_instructions(system_prefix: str, language_code: str | None) -> str:
        parts: list[str] = []
        if system_prefix and system_prefix.strip():
            parts.append(system_prefix.strip())
        norm_lang = normalize_language_code(language_code) if language_code else "unknown"
        if norm_lang and norm_lang != "unknown":
            info = get_language_info(norm_lang)
            parts.append(
                f"Detected user spoken language: {info['name']} ({info['code']}). "
                "Reply naturally and concisely in that spoken language (matching Hinglish or "
                "regional code-mixing if the user used it) for clear voice playback."
            )
        return "\n\n".join(parts)

    async def stream_turn(
        self,
        user_text: str,
        *,
        session_id: str | None = None,
        system_prefix: str = "",
        language_code: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        if self._client is None:
            raise RuntimeError("hermes_runs backend is not loaded")

        sid = session_id or self._default_session_id
        payload: dict[str, Any] = {
            "input": user_text,
            "model": self._model,
            "session_id": sid,
        }
        instructions = self._compose_instructions(system_prefix, language_code)
        if instructions:
            payload["instructions"] = instructions

        try:
            create_resp = await self._client.post(
                "/v1/runs", json=payload, headers=self._headers(sid)
            )
            if create_resp.status_code in (401, 403):
                yield AgentEvent(
                    type=AgentEventType.ERROR,
                    text=(
                        f"Hermes API authentication failed (HTTP {create_resp.status_code}). "
                        "Set HERMES_API_KEY in .env to match your Hermes API server."
                    ),
                )
                return
            create_resp.raise_for_status()
            created = create_resp.json()
        except Exception as exc:
            yield AgentEvent(type=AgentEventType.ERROR, text=f"Hermes API error: {exc}")
            return

        run_id = str(created.get("run_id") or created.get("id") or "").strip()
        if not run_id:
            yield AgentEvent(type=AgentEventType.ERROR, text="Hermes /v1/runs returned no run_id")
            return

        yield AgentEvent(type=AgentEventType.RUN_STARTED, run_id=run_id)

        streamed_any_text = False
        sse_headers = self._headers(sid)
        sse_headers["Accept"] = "text/event-stream"

        try:
            async with self._client.stream(
                "GET", f"/v1/runs/{run_id}/events", headers=sse_headers
            ) as resp:
                resp.raise_for_status()
                event_name = ""
                data_lines: list[str] = []

                async for line in resp.aiter_lines():
                    if line == "":
                        if data_lines:
                            raw_str = "\n".join(data_lines)
                            data_lines.clear()
                            ev = self._parse_sse(run_id, event_name, raw_str)
                            event_name = ""
                            if ev is None:
                                continue
                            if ev.type == AgentEventType.TEXT_DELTA and ev.text:
                                streamed_any_text = True
                            elif (
                                ev.type == AgentEventType.RUN_COMPLETED
                                and not streamed_any_text
                                and ev.text
                            ):
                                yield AgentEvent(
                                    type=AgentEventType.TEXT_DELTA,
                                    run_id=run_id,
                                    text=ev.text,
                                )
                            yield ev
                            if ev.type in (AgentEventType.RUN_COMPLETED, AgentEventType.ERROR):
                                return
                        else:
                            event_name = ""
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
        except Exception as exc:
            yield AgentEvent(
                type=AgentEventType.ERROR,
                run_id=run_id,
                text=f"Hermes SSE stream error: {exc}",
            )
            return

        yield AgentEvent(type=AgentEventType.RUN_COMPLETED, run_id=run_id)

    @staticmethod
    def _parse_sse(run_id: str, sse_event: str, raw_data: str) -> AgentEvent | None:
        if raw_data.strip() == "[DONE]":
            return AgentEvent(type=AgentEventType.RUN_COMPLETED, run_id=run_id)
        try:
            data = json.loads(raw_data)
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None

        ev_type = str(data.get("event") or data.get("type") or sse_event or "").strip()

        if ev_type == "message.delta":
            delta = str(data.get("delta") or data.get("text") or "")
            return AgentEvent(
                type=AgentEventType.TEXT_DELTA, run_id=run_id, text=delta, raw=data
            )

        if ev_type == "message.interim":
            if data.get("already_streamed"):
                return None
            text = str(data.get("text") or "")
            return AgentEvent(
                type=AgentEventType.TEXT_DELTA, run_id=run_id, text=text + " ", raw=data
            )

        if ev_type == "tool.started":
            return AgentEvent(
                type=AgentEventType.TOOL_STARTED,
                run_id=run_id,
                tool=str(data.get("tool") or "tool"),
                preview=str(data.get("preview") or ""),
                raw=data,
            )

        if ev_type == "tool.completed":
            return AgentEvent(
                type=AgentEventType.TOOL_COMPLETED,
                run_id=run_id,
                tool=str(data.get("tool") or "tool"),
                duration_s=float(data.get("duration") or 0.0),
                is_error=bool(data.get("error", False)),
                raw=data,
            )

        if ev_type == "approval.request":
            raw_gen = data.get("execution_generation")
            try:
                exec_gen = int(raw_gen) if raw_gen is not None else None
            except (TypeError, ValueError):
                exec_gen = None
            return AgentEvent(
                type=AgentEventType.APPROVAL_REQUEST,
                run_id=run_id,
                approval_id=str(
                    data.get("request_id")
                    or data.get("prompt_id")
                    or data.get("approval_id")
                    or ""
                ),
                execution_generation=exec_gen,
                command=str(data.get("command") or ""),
                description=str(
                    data.get("description") or data.get("reason") or "Permission requested"
                ),
                choices=[str(c) for c in (data.get("choices") or ["once", "session", "deny"])],
                raw=data,
            )

        if ev_type in ("approval.settled", "approval.responded"):
            return AgentEvent(
                type=AgentEventType.APPROVAL_SETTLED,
                run_id=run_id,
                approval_id=str(
                    data.get("request_id")
                    or data.get("prompt_id")
                    or data.get("approval_id")
                    or ""
                ),
                text=str(data.get("choice") or ""),
                raw=data,
            )

        if ev_type == "run.completed":
            return AgentEvent(
                type=AgentEventType.RUN_COMPLETED,
                run_id=run_id,
                text=str(data.get("output") or ""),
                raw=data,
            )

        if ev_type in ("run.failed", "run.interrupted"):
            return AgentEvent(
                type=AgentEventType.ERROR,
                run_id=run_id,
                text=str(data.get("error") or f"Hermes run {ev_type}"),
                raw=data,
            )

        if ev_type == "run.cancelled":
            return AgentEvent(type=AgentEventType.RUN_COMPLETED, run_id=run_id, raw=data)

        return None

    async def stop_run(self, run_id: str) -> bool:
        if self._client is None or not run_id:
            return False
        try:
            r = await self._client.post(
                f"/v1/runs/{run_id}/stop", json={}, headers=self._headers()
            )
            return 200 <= r.status_code < 300
        except Exception as exc:
            logger.debug("Failed to stop Hermes run %s: %s", run_id, exc)
            return False

    async def respond_approval(
        self,
        run_id: str,
        choice: str,
        *,
        approval_id: str | None = None,
        execution_generation: int | None = None,
    ) -> bool:
        if self._client is None or not run_id:
            return False
        # Hermes session-authority validates exact key-set:
        # {'request_id', 'execution_generation', 'choice'}.
        if execution_generation is not None:
            body: dict[str, Any] = {
                "request_id": approval_id or "",
                "execution_generation": int(execution_generation),
                "choice": choice,
            }
        else:
            body = {"choice": choice}
            if approval_id:
                body["request_id"] = approval_id
        try:
            r = await self._client.post(
                f"/v1/runs/{run_id}/approval", json=body, headers=self._headers()
            )
            return 200 <= r.status_code < 300
        except Exception as exc:
            logger.warning("Failed to respond to approval for run %s: %s", run_id, exc)
            return False


def create_module() -> AgentBackend:
    return HermesRunsAgentBackend()
