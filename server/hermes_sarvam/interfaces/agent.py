"""Plug-and-play Agent Backend contract (Sarvam 105B Direct + Hermes /v1/runs)."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator


class AgentEventType(str, Enum):
    RUN_STARTED = "run_started"
    TEXT_DELTA = "text_delta"
    TOOL_STARTED = "tool_started"
    TOOL_COMPLETED = "tool_completed"
    APPROVAL_REQUEST = "approval_request"
    APPROVAL_SETTLED = "approval_settled"
    RUN_COMPLETED = "run_completed"
    ERROR = "error"


@dataclass
class AgentEvent:
    """Normalized streaming event emitted by an :class:`AgentBackend`."""

    type: AgentEventType
    run_id: str = ""
    text: str = ""
    tool: str = ""
    preview: str = ""
    duration_s: float = 0.0
    is_error: bool = False
    approval_id: str = ""
    execution_generation: int | None = None
    command: str = ""
    description: str = ""
    choices: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


class AgentBackend(abc.ABC):
    """Abstract base class for streaming agent backends."""

    name: str = ""

    @abc.abstractmethod
    async def load(self, config: dict[str, Any]) -> None:
        """Configure HTTP client and base URL / auth headers."""

    async def unload(self) -> None:
        """Close underlying HTTP connections."""

    def is_ready(self) -> bool:
        return True

    @abc.abstractmethod
    async def stream_turn(
        self,
        user_text: str,
        *,
        session_id: str | None = None,
        system_prefix: str = "",
        language_code: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Submit a user turn and stream normalized :class:`AgentEvent` updates."""
        if False:  # pragma: no cover
            yield AgentEvent(type=AgentEventType.RUN_COMPLETED)

    async def stop_run(self, run_id: str) -> bool:
        """Cancel an in-flight run (used on voice barge-in)."""
        return False

    async def respond_approval(
        self,
        run_id: str,
        choice: str,
        *,
        approval_id: str | None = None,
        execution_generation: int | None = None,
    ) -> bool:
        """Answer a pending ``approval.request`` (once | session | always | deny)."""
        return False
