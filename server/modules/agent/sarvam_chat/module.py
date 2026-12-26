"""Sarvam 105B Direct Streaming Agent Backend with built-in Sarvam AI tool calling.

Connects directly to ``POST https://api.sarvam.ai/v2/chat/completions``
(``model: "sarvam-105b"`` or ``"sarvam-105b-conversations"``) with SSE streaming,
in-memory per-session conversation history, ``stop_run()`` barge-in cancellation,
and a bounded (max 3 rounds) function-calling loop exposing:

1. ``translate_indian_text`` -> ``POST https://api.sarvam.ai/translate`` (Mayura / Sarvam Translate)
2. ``parse_indian_document`` -> Sarvam Vision ``POST /doc-ai/v1/job/parse`` + ``/status`` + ``/results``
3. ``get_supported_languages`` -> 11 Bulbul TTS / 22 Saaras STT Indian languages + BCP-47 codes
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from hermes_sarvam.config import (
    SARVAM_LANGUAGES,
    SARVAM_TTS_LANGUAGE_CODES,
    get_language_info,
    is_placeholder_key,
    normalize_language_code,
)
from hermes_sarvam.interfaces.agent import AgentBackend, AgentEvent, AgentEventType

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.sarvam.ai"
DEFAULT_CHAT_ENDPOINT = "/v2/chat/completions"
DEFAULT_MODEL = "sarvam-105b"
DEFAULT_SYSTEM_PROMPT = (
    "You are Hermes Sarvam Voice, a warm, crisp Pan-Indian voice assistant powered by Sarvam AI. "
    "Keep replies concise and natural for spoken playback (1-3 short sentences unless asked for detail). "
    "Never use markdown tables, raw URLs, or verbose code blocks when speaking aloud. "
    "You may optionally start a reply with one subtle tone tag such as [warm], [playful], [casual], "
    "[thoughtful], or [formal] when appropriate."
)

MAYURA_LANGUAGES: frozenset[str] = SARVAM_TTS_LANGUAGE_CODES
ALLOWED_DOC_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
)
FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {".env", ".env.local", "secrets.txt", "credentials.json", "id_rsa"}
)
MAX_DOC_BYTES = 25 * 1024 * 1024  # 25 MB

SARVAM_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "translate_indian_text",
            "description": (
                "Translate text between English and Indian languages using Sarvam Mayura "
                "(11 languages, colloquial/code-mixed) or Sarvam Translate (22 languages)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to translate.",
                    },
                    "target_language_code": {
                        "type": "string",
                        "description": "Target BCP-47 language code (e.g. hi-IN, ta-IN, bn-IN, mr-IN, te-IN, en-IN).",
                    },
                    "source_language_code": {
                        "type": "string",
                        "description": "Source BCP-47 language code or 'auto' for automatic detection.",
                        "default": "auto",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["formal", "classic-colloquial", "modern-colloquial", "code-mixed"],
                        "description": "Translation style/register.",
                        "default": "modern-colloquial",
                    },
                },
                "required": ["text", "target_language_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "parse_indian_document",
            "description": (
                "Parse a user-provided local Indian document (PDF or image scan) using Sarvam Vision "
                "Document AI and return extracted Markdown/text content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to a local PDF or image file (.pdf, .png, .jpg, .jpeg, .webp).",
                    },
                    "language": {
                        "type": "string",
                        "description": "Primary document BCP-47 language code (e.g. en-IN, hi-IN, ta-IN).",
                        "default": "en-IN",
                    },
                    "output_format": {
                        "type": "string",
                        "enum": ["md", "html", "json"],
                        "description": "Desired parsed output format.",
                        "default": "md",
                    },
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_supported_languages",
            "description": (
                "Return the catalog of 11 Sarvam Bulbul TTS languages and 22 Sarvam Saaras STT "
                "Indian languages with their BCP-47 codes and native script names."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]


def _resolve_api_key(config: dict[str, Any]) -> str:
    if "api_key" in config and config["api_key"] is not None:
        raw = str(config["api_key"]).strip()
        if not (raw.startswith("${") and raw.endswith("}")):
            return raw
    return str(os.environ.get("SARVAM_API_KEY") or "").strip()


def _extract_doc_results_text(payload: Any, max_chars: int = 12000) -> str:
    """Normalize Sarvam Vision ``/results`` JSON into readable Markdown/text."""
    if isinstance(payload, str):
        return payload[:max_chars]
    if not isinstance(payload, dict):
        return json.dumps(payload, ensure_ascii=False)[:max_chars]

    for key in ("markdown", "content", "text", "md"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:max_chars]

    chunks: list[str] = []
    pages = payload.get("pages")
    if isinstance(pages, list):
        for idx, page in enumerate(pages, start=1):
            if isinstance(page, str) and page.strip():
                chunks.append(page.strip())
                continue
            if not isinstance(page, dict):
                continue
            page_text = page.get("markdown") or page.get("text") or page.get("content")
            if isinstance(page_text, str) and page_text.strip():
                chunks.append(f"## Page {idx}\n{page_text.strip()}")
                continue
            blocks = page.get("blocks")
            if isinstance(blocks, list):
                block_texts = [
                    str(b.get("text") or b.get("content") or "").strip()
                    for b in blocks
                    if isinstance(b, dict)
                ]
                joined = "\n".join(t for t in block_texts if t)
                if joined:
                    chunks.append(f"## Page {idx}\n{joined}")
    elif isinstance(payload.get("blocks"), list):
        for b in payload["blocks"]:
            if isinstance(b, dict):
                t = str(b.get("text") or b.get("content") or "").strip()
                if t:
                    chunks.append(t)

    if chunks:
        return "\n\n".join(chunks)[:max_chars]
    return json.dumps(payload, ensure_ascii=False)[:max_chars]


class SarvamChatAgentBackend(AgentBackend):
    """Direct Sarvam 105B streaming agent with built-in Indian language & document tools."""

    name = "sarvam_chat"

    def __init__(self) -> None:
        self._base_url: str = DEFAULT_BASE_URL
        self._chat_endpoint: str = DEFAULT_CHAT_ENDPOINT
        self._api_key: str = ""
        self._model: str = DEFAULT_MODEL
        self._temperature: float = 0.4
        self._max_tokens: int = 1024
        self._max_history_turns: int = 20
        self._max_tool_rounds: int = 3
        self._enable_tools: bool = True
        self._system_prompt: str = DEFAULT_SYSTEM_PROMPT
        self._default_session_id: str = "sarvam-voice-default"
        self._timeout_s: float = 120.0
        self._doc_poll_interval_s: float = 1.5
        self._doc_poll_timeout_s: float = 60.0
        self._allowed_doc_dirs: list[Path] = []

        self._client: httpx.AsyncClient | None = None
        self._sessions: dict[str, list[dict[str, Any]]] = {}
        self._active_runs: dict[str, asyncio.Event] = {}

    def is_ready(self) -> bool:
        return self._client is not None and not is_placeholder_key(self._api_key)

    def _require_api_key(self) -> str:
        if is_placeholder_key(self._api_key):
            raise RuntimeError(
                "Sarvam API key is not configured (empty or placeholder). "
                "Set SARVAM_API_KEY in .env (obtain a key at https://dashboard.sarvam.ai) "
                "to enable Sarvam 105B chat and tools."
            )
        return self._api_key

    async def load(self, config: dict[str, Any]) -> None:
        await self.unload()
        self._base_url = str(config.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        self._chat_endpoint = str(config.get("chat_endpoint") or DEFAULT_CHAT_ENDPOINT).strip()
        if not self._chat_endpoint.startswith("/"):
            self._chat_endpoint = "/" + self._chat_endpoint
        self._api_key = _resolve_api_key(config)
        self._model = str(config.get("model") or DEFAULT_MODEL).strip()
        self._temperature = float(config.get("temperature", 0.4))
        self._max_tokens = int(config.get("max_tokens", 1024))
        self._max_history_turns = max(1, int(config.get("max_history_turns", 20)))
        self._max_tool_rounds = max(0, min(5, int(config.get("max_tool_rounds", 3))))
        self._enable_tools = bool(config.get("enable_tools", True))
        self._system_prompt = str(config.get("system_prompt") or DEFAULT_SYSTEM_PROMPT).strip()
        self._default_session_id = str(config.get("session_id") or "sarvam-voice-default").strip()
        self._timeout_s = float(config.get("timeout_s", 120.0))
        self._doc_poll_interval_s = max(0.05, float(config.get("doc_parse_poll_interval_s", 1.5)))
        self._doc_poll_timeout_s = max(1.0, float(config.get("doc_parse_timeout_s", 60.0)))

        raw_dirs = config.get("allowed_doc_dirs") or []
        self._allowed_doc_dirs = [Path(d).resolve() for d in raw_dirs if str(d).strip()]

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(connect=10.0, read=self._timeout_s, write=30.0, pool=10.0),
        )

        if is_placeholder_key(self._api_key):
            logger.warning(
                "SarvamChatAgentBackend loaded without a real SARVAM_API_KEY (placeholder detected)."
            )
        else:
            logger.info(
                "SarvamChatAgentBackend ready (model=%s, tools=%s)",
                self._model,
                self._enable_tools,
            )

    async def unload(self) -> None:
        for ev in self._active_runs.values():
            ev.set()
        self._active_runs.clear()
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def clear_session(self, session_id: str | None = None) -> None:
        sid = session_id or self._default_session_id
        self._sessions.pop(sid, None)

    def get_history(self, session_id: str | None = None) -> list[dict[str, Any]]:
        sid = session_id or self._default_session_id
        return list(self._sessions.get(sid, []))

    def _chat_headers(self, api_key: str) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "api-subscription-key": api_key,
            "Authorization": f"Bearer {api_key}",
        }

    def _build_system_message(self, system_prefix: str, language_code: str | None) -> str:
        parts = [self._system_prompt]
        if system_prefix and system_prefix.strip():
            parts.append(system_prefix.strip())
        norm_lang = normalize_language_code(language_code) if language_code else "unknown"
        if norm_lang and norm_lang != "unknown":
            info = get_language_info(norm_lang)
            parts.append(
                f"Active user language: {info['name']} ({info['code']}). "
                "Respond naturally in the user's spoken language and code-mixed style if used."
            )
        return "\n\n".join(p for p in parts if p)

    def _validate_doc_path(self, file_path: str) -> Path:
        """Validate a user-provided local document path before uploading to Sarvam Vision."""
        raw = (file_path or "").strip()
        if not raw:
            raise ValueError("file_path must be a non-empty local file path")
        if "\x00" in raw:
            raise ValueError("Invalid NUL character in file_path")

        resolved = Path(raw).expanduser().resolve()
        low_name = resolved.name.lower()
        if (
            low_name in FORBIDDEN_FILENAMES
            or low_name.endswith("keys.txt")
            or resolved.suffix.lower() in (".env", ".key", ".pem", ".p12", ".pfx")
        ):
            raise ValueError(f"Access to sensitive file {resolved.name!r} is not permitted")
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Document file not found: {resolved}")
        if resolved.suffix.lower() not in ALLOWED_DOC_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_DOC_EXTENSIONS))
            raise ValueError(
                f"Unsupported document extension {resolved.suffix!r}; allowed: {allowed}"
            )
        if self._allowed_doc_dirs:
            inside_allowed = False
            for base in self._allowed_doc_dirs:
                try:
                    resolved.relative_to(base)
                    inside_allowed = True
                    break
                except ValueError:
                    continue
            if not inside_allowed:
                raise ValueError("file_path is outside allowed document directories")
        size = resolved.stat().st_size
        if size <= 0:
            raise ValueError("Document file is empty")
        if size > MAX_DOC_BYTES:
            raise ValueError(
                f"Document exceeds maximum allowed size of {MAX_DOC_BYTES // (1024 * 1024)} MB"
            )
        return resolved

    # ------------------------------------------------------------------
    # Built-in Sarvam Tools
    # ------------------------------------------------------------------

    async def tool_translate_indian_text(
        self,
        text: str,
        target_language_code: str,
        source_language_code: str = "auto",
        mode: str = "modern-colloquial",
    ) -> dict[str, Any]:
        """Call ``POST https://api.sarvam.ai/translate`` (Mayura / Sarvam Translate)."""
        if self._client is None:
            raise RuntimeError("sarvam_chat backend is not loaded")
        api_key = self._require_api_key()
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("text must be non-empty")

        tgt = normalize_language_code(target_language_code)
        src_raw = (source_language_code or "auto").strip()
        src = "auto" if src_raw.lower() in ("auto", "unknown", "") else normalize_language_code(src_raw)

        use_mayura = (tgt in MAYURA_LANGUAGES) and (src == "auto" or src in MAYURA_LANGUAGES)
        model = "mayura:v1" if use_mayura else "sarvam-translate:v1"

        payload: dict[str, Any] = {
            "input": cleaned,
            "source_language_code": src,
            "target_language_code": tgt,
            "model": model,
        }
        if model == "mayura:v1":
            valid_modes = {"formal", "classic-colloquial", "modern-colloquial", "code-mixed"}
            eff_mode = mode if mode in valid_modes else "modern-colloquial"
            payload["mode"] = eff_mode
        else:
            payload["mode"] = "formal"

        resp = await self._client.post(
            "/translate",
            headers={
                "api-subscription-key": api_key,
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"Sarvam Translate authentication failed (HTTP {resp.status_code})."
            )
        if resp.status_code >= 400:
            detail = (resp.text or "").strip()[:300]
            raise RuntimeError(f"Sarvam Translate failed (HTTP {resp.status_code}): {detail}")

        data = resp.json()
        return {
            "translated_text": str(data.get("translated_text") or "").strip(),
            "source_language_code": str(data.get("source_language_code") or src),
            "target_language_code": tgt,
            "model": model,
            "mode": payload["mode"],
        }

    async def tool_parse_indian_document(
        self,
        file_path: str,
        language: str = "en-IN",
        output_format: str = "md",
    ) -> dict[str, Any]:
        """Parse a validated local document via Sarvam Vision Document AI."""
        if self._client is None:
            raise RuntimeError("sarvam_chat backend is not loaded")
        api_key = self._require_api_key()
        doc_path = self._validate_doc_path(file_path)

        norm_lang = normalize_language_code(language)
        if norm_lang == "unknown":
            norm_lang = "en-IN"
        fmt = output_format if output_format in ("md", "html", "json") else "md"
        mime_type = mimetypes.guess_type(doc_path.name)[0] or "application/octet-stream"
        headers = {"api-subscription-key": api_key}

        file_bytes = await asyncio.to_thread(doc_path.read_bytes)
        submit_resp = await self._client.post(
            "/doc-ai/v1/job/parse",
            headers=headers,
            files={"file": (doc_path.name, file_bytes, mime_type)},
            data={"language": norm_lang, "output_format": fmt},
        )
        if submit_resp.status_code in (401, 403):
            raise RuntimeError(
                f"Sarvam Vision authentication failed (HTTP {submit_resp.status_code})."
            )
        if submit_resp.status_code >= 400:
            detail = (submit_resp.text or "").strip()[:300]
            raise RuntimeError(
                f"Sarvam Vision submit failed (HTTP {submit_resp.status_code}): {detail}"
            )

        submit_data = submit_resp.json()
        job_id = str(submit_data.get("job_id") or submit_data.get("id") or "").strip()
        if not job_id:
            raise RuntimeError("Sarvam Vision /doc-ai/v1/job/parse returned no job_id")

        status = str(submit_data.get("status") or "pending").strip().lower()
        deadline = time.monotonic() + self._doc_poll_timeout_s
        while status not in ("completed", "partially_completed", "failed", "rejected"):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Sarvam Vision job {job_id} timed out while status={status!r}"
                )
            await asyncio.sleep(self._doc_poll_interval_s)
            poll_resp = await self._client.get(
                f"/doc-ai/v1/job/{job_id}/status",
                headers=headers,
            )
            if poll_resp.status_code >= 400:
                detail = (poll_resp.text or "").strip()[:300]
                raise RuntimeError(
                    f"Sarvam Vision status poll failed (HTTP {poll_resp.status_code}): {detail}"
                )
            poll_data = poll_resp.json()
            status = str(poll_data.get("status") or status).strip().lower()

        if status in ("failed", "rejected"):
            raise RuntimeError(f"Sarvam Vision document job {job_id} ended with status={status}")

        res_resp = await self._client.get(
            f"/doc-ai/v1/job/{job_id}/results",
            headers=headers,
        )
        if res_resp.status_code >= 400:
            detail = (res_resp.text or "").strip()[:300]
            raise RuntimeError(
                f"Sarvam Vision results fetch failed (HTTP {res_resp.status_code}): {detail}"
            )

        res_data = res_resp.json()
        extracted = _extract_doc_results_text(res_data)
        return {
            "job_id": job_id,
            "status": status,
            "file": doc_path.name,
            "language": norm_lang,
            "output_format": fmt,
            "content": extracted,
        }

    @staticmethod
    def tool_get_supported_languages() -> dict[str, Any]:
        """Return the structured Sarvam 11 TTS / 22 STT supported Indian languages."""
        tts_langs = [
            {
                "code": item["code"],
                "name": item["name"],
                "native_name": item["native_name"],
            }
            for item in SARVAM_LANGUAGES
            if item.get("tts")
        ]
        stt_langs = [
            {
                "code": item["code"],
                "name": item["name"],
                "native_name": item["native_name"],
            }
            for item in SARVAM_LANGUAGES
            if item.get("stt") and item["code"] != "unknown"
        ]
        return {
            "tts_count": len(tts_langs),
            "stt_count": len(stt_langs),
            "auto_detect_code": "unknown",
            "tts_languages": tts_langs,
            "stt_languages": stt_langs,
            "stt_modes": ["codemix", "transcribe", "translate", "verbatim", "translit"],
            "translation_models": {
                "mayura:v1": "11 Indian languages + English (colloquial & code-mixed)",
                "sarvam-translate:v1": "22 scheduled Indian languages + English (formal)",
            },
        }

    async def _execute_tool(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Dispatch a built-in Sarvam tool call and return ``(json_result, is_error)``."""
        try:
            if name == "translate_indian_text":
                res = await self.tool_translate_indian_text(
                    text=str(arguments.get("text") or ""),
                    target_language_code=str(arguments.get("target_language_code") or "hi-IN"),
                    source_language_code=str(arguments.get("source_language_code") or "auto"),
                    mode=str(arguments.get("mode") or "modern-colloquial"),
                )
            elif name == "parse_indian_document":
                res = await self.tool_parse_indian_document(
                    file_path=str(arguments.get("file_path") or ""),
                    language=str(arguments.get("language") or "en-IN"),
                    output_format=str(arguments.get("output_format") or "md"),
                )
            elif name == "get_supported_languages":
                res = self.tool_get_supported_languages()
            else:
                return json.dumps({"error": f"Unknown tool: {name}"}), True
            return json.dumps(res, ensure_ascii=False), False
        except Exception as exc:
            logger.warning("Sarvam tool %s failed: %s", name, exc)
            return json.dumps({"error": str(exc)}, ensure_ascii=False), True

    # ------------------------------------------------------------------
    # Streaming chat + tool-calling loop
    # ------------------------------------------------------------------

    async def stream_turn(
        self,
        user_text: str,
        *,
        session_id: str | None = None,
        system_prefix: str = "",
        language_code: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        if self._client is None:
            raise RuntimeError("sarvam_chat backend is not loaded")

        run_id = f"sarvam-{uuid.uuid4().hex[:10]}"
        cancel_ev = asyncio.Event()
        self._active_runs[run_id] = cancel_ev

        try:
            api_key = self._require_api_key()
        except RuntimeError as exc:
            self._active_runs.pop(run_id, None)
            yield AgentEvent(type=AgentEventType.ERROR, run_id=run_id, text=str(exc))
            return

        yield AgentEvent(type=AgentEventType.RUN_STARTED, run_id=run_id)

        sid = session_id or self._default_session_id
        history = list(self._sessions.get(sid, []))
        system_msg = self._build_system_message(system_prefix, language_code)

        messages: list[dict[str, Any]] = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.extend(history)
        messages.append({"role": "user", "content": user_text})

        all_assistant_text: list[str] = []

        try:
            for round_idx in range(self._max_tool_rounds + 1):
                if cancel_ev.is_set():
                    break

                payload: dict[str, Any] = {
                    "model": self._model,
                    "messages": messages,
                    "stream": True,
                    "temperature": self._temperature,
                    "max_tokens": self._max_tokens,
                }
                if self._enable_tools and round_idx < self._max_tool_rounds:
                    payload["tools"] = SARVAM_TOOL_DEFINITIONS
                    payload["tool_choice"] = "auto"

                round_text_parts: list[str] = []
                tool_calls_by_idx: dict[int, dict[str, Any]] = {}

                async with self._client.stream(
                    "POST",
                    self._chat_endpoint,
                    headers=self._chat_headers(api_key),
                    json=payload,
                ) as resp:
                    if resp.status_code in (401, 403):
                        yield AgentEvent(
                            type=AgentEventType.ERROR,
                            run_id=run_id,
                            text=(
                                f"Sarvam 105B authentication failed (HTTP {resp.status_code}). "
                                "Verify SARVAM_API_KEY in .env."
                            ),
                        )
                        return
                    if resp.status_code >= 400:
                        detail = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                        yield AgentEvent(
                            type=AgentEventType.ERROR,
                            run_id=run_id,
                            text=f"Sarvam 105B API error (HTTP {resp.status_code}): {detail}",
                        )
                        return

                    ctype = (resp.headers.get("content-type") or "").lower()
                    if "application/json" in ctype and "text/event-stream" not in ctype:
                        raw_body = await resp.aread()
                        data = json.loads(raw_body.decode("utf-8"))
                        choice = (data.get("choices") or [{}])[0]
                        msg_obj = choice.get("message") or {}
                        content = msg_obj.get("content") or ""
                        if content:
                            round_text_parts.append(content)
                            all_assistant_text.append(content)
                            yield AgentEvent(
                                type=AgentEventType.TEXT_DELTA,
                                run_id=run_id,
                                text=content,
                                raw=data,
                            )
                        for i, tc in enumerate(msg_obj.get("tool_calls") or []):
                            fn = tc.get("function") or {}
                            tool_calls_by_idx[i] = {
                                "id": str(tc.get("id") or f"call_{i}_{uuid.uuid4().hex[:6]}"),
                                "type": "function",
                                "function": {
                                    "name": str(fn.get("name") or ""),
                                    "arguments": (
                                        fn.get("arguments")
                                        if isinstance(fn.get("arguments"), str)
                                        else json.dumps(fn.get("arguments") or {})
                                    ),
                                },
                            }
                    else:
                        async for line in resp.aiter_lines():
                            if cancel_ev.is_set():
                                break
                            if not line or line.startswith(":"):
                                continue
                            if not line.startswith("data:"):
                                continue
                            raw_data = line[5:].strip()
                            if not raw_data:
                                continue
                            if raw_data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(raw_data)
                            except ValueError:
                                continue
                            if not isinstance(chunk, dict):
                                continue
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}

                            content = delta.get("content")
                            if content:
                                text_piece = str(content)
                                round_text_parts.append(text_piece)
                                all_assistant_text.append(text_piece)
                                yield AgentEvent(
                                    type=AgentEventType.TEXT_DELTA,
                                    run_id=run_id,
                                    text=text_piece,
                                    raw=chunk,
                                )

                            for tc in delta.get("tool_calls") or []:
                                idx = int(tc.get("index", 0))
                                entry = tool_calls_by_idx.setdefault(
                                    idx,
                                    {
                                        "id": f"call_{idx}_{uuid.uuid4().hex[:6]}",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if tc.get("id"):
                                    entry["id"] = str(tc["id"])
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    entry["function"]["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    entry["function"]["arguments"] += str(fn["arguments"])

                if cancel_ev.is_set():
                    break

                if not tool_calls_by_idx:
                    break

                ordered_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(round_text_parts) or None,
                    "tool_calls": ordered_calls,
                }
                messages.append(assistant_msg)

                for call in ordered_calls:
                    if cancel_ev.is_set():
                        break
                    fn_name = str(call["function"].get("name") or "").strip()
                    raw_args = str(call["function"].get("arguments") or "{}")
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                        if not isinstance(parsed_args, dict):
                            parsed_args = {}
                    except ValueError:
                        parsed_args = {}

                    preview = raw_args[:140]
                    yield AgentEvent(
                        type=AgentEventType.TOOL_STARTED,
                        run_id=run_id,
                        tool=fn_name,
                        preview=preview,
                    )

                    t0 = time.perf_counter()
                    result_json, is_err = await self._execute_tool(fn_name, parsed_args)
                    dur_s = round(time.perf_counter() - t0, 3)

                    yield AgentEvent(
                        type=AgentEventType.TOOL_COMPLETED,
                        run_id=run_id,
                        tool=fn_name,
                        duration_s=dur_s,
                        is_error=is_err,
                        text=result_json[:240],
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": fn_name,
                            "content": result_json,
                        }
                    )

            final_text = "".join(all_assistant_text).strip()
            if not cancel_ev.is_set() and final_text:
                updated = self._sessions.setdefault(sid, [])
                updated.append({"role": "user", "content": user_text})
                updated.append({"role": "assistant", "content": final_text})
                max_msgs = self._max_history_turns * 2
                if len(updated) > max_msgs:
                    del updated[:-max_msgs]

            yield AgentEvent(type=AgentEventType.RUN_COMPLETED, run_id=run_id, text=final_text)

        except Exception as exc:
            logger.exception("Sarvam 105B stream_turn error: %s", exc)
            yield AgentEvent(
                type=AgentEventType.ERROR,
                run_id=run_id,
                text=f"Sarvam 105B stream error: {exc}",
            )
        finally:
            self._active_runs.pop(run_id, None)

    async def stop_run(self, run_id: str) -> bool:
        ev = self._active_runs.get(run_id)
        if ev is None:
            return False
        ev.set()
        return True


# Alias for clean direct imports
SarvamChatAgent = SarvamChatAgentBackend


def create_module() -> AgentBackend:
    return SarvamChatAgentBackend()
