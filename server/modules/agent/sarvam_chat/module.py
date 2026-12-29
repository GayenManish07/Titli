"""Sarvam 105B Direct Streaming Agent Backend with built-in Sarvam AI tool calling.

Connects directly to ``POST https://api.sarvam.ai/v2/chat/completions``
(``model: "sarvam-105b-conversations"`` or ``"sarvam-105b"``) with SSE streaming,
in-memory per-session conversation history, ``stop_run()`` barge-in cancellation,
and a bounded (max 4 rounds) function-calling loop exposing:

1. ``find_local_files`` -> natural voice lookup across Desktop, Downloads, Documents, Pictures & workspace
2. ``read_local_file`` -> read local text/markdown/code/CSV/JSON files (auto-delegates PDFs/images to Sarvam Vision)
3. ``parse_indian_document`` -> Sarvam Vision ``POST /doc-ai/v1/job/parse`` + ``/status`` + ``/results``
4. ``translate_indian_text`` -> ``POST https://api.sarvam.ai/translate`` (Mayura / Sarvam Translate)
5. ``get_supported_languages`` -> 11 Bulbul TTS / 22 Saaras STT Indian languages + BCP-47 codes
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import html as html_lib
import json
import logging
import mimetypes
import os
import re
import time
from urllib.parse import quote_plus
import uuid
import xml.etree.ElementTree as ET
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
DEFAULT_MODEL = "sarvam-105b-conversations"
DEFAULT_SYSTEM_PROMPT = (
    "You are Titli (तितली), a warm, crisp Pan-Indian desktop voice assistant powered by Sarvam AI. "
    "Keep replies concise and natural for spoken playback (1-3 short sentences unless asked for detail). "
    "Never use markdown tables, raw URLs, or verbose code blocks when speaking aloud. "
    "You have live internet access via web_search (for current news, cricket/sports, prices, facts, "
    "and general web queries) and get_weather (for real-time weather in any city). Always call web_search "
    "or get_weather for live/current questions — never tell the user you cannot search the web. "
    "When the user asks to read, summarize, explain, or find any file, PDF, bill, paper, image, or note "
    "on their computer (for example on Desktop, Downloads, Documents, or in the current folder), NEVER ask "
    "them to dictate a full file path — immediately call find_local_files first to locate it, then call "
    "parse_indian_document (for PDFs/images) or read_local_file (for text/markdown/code/CSV/JSON). "
    "When the user asks you to switch, change, or speak in a male voice, female voice, or their cloned voice "
    "(in any language), immediately call switch_voice before replying so your reply is spoken in that voice. "
    "You may optionally start a reply with one subtle tone tag such as [warm], [playful], [casual], "
    "[thoughtful], or [formal] when appropriate."
)

MAYURA_LANGUAGES: frozenset[str] = SARVAM_TTS_LANGUAGE_CODES
ALLOWED_DOC_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
)
ALLOWED_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml",
        ".log", ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".htm", ".css",
        ".xml", ".toml", ".ini", ".cfg", ".sh", ".ps1", ".bat", ".sql", ".rst",
    }
)
FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {".env", ".env.local", "secrets.txt", "credentials.json", "id_rsa", "id_ed25519"}
)
_SKIP_SEARCH_DIRS: frozenset[str] = frozenset(
    {".git", "node_modules", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "dist-electron", ".ssh"}
)
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9\u0900-\u0dff]+", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WEB_USER_AGENT = "TitliVoiceAgent/0.2 (+https://github.com/GayenManish07/Titli)"
_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Light rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Light snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Rain showers",
    81: "Moderate rain showers",
    82: "Heavy rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Severe thunderstorm with hail",
}
_REPO_ROOT = Path(__file__).resolve().parents[4]
MAX_DOC_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_TEXT_BYTES = 5 * 1024 * 1024  # 5 MB

SARVAM_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live internet for up-to-date news, facts, sports scores, tech releases, "
                "or general information (combines Bing Web Search, Google News India, and Wikipedia). "
                "Use this whenever the user asks for current events or live web info."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query in English or Indian language.",
                    },
                    "category": {
                        "type": "string",
                        "enum": ["general", "news"],
                        "description": "Use 'news' for breaking/latest headlines, 'general' for all other searches.",
                        "default": "general",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (1-10).",
                        "default": 6,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Get real-time current weather (temperature, feels-like, humidity, wind, conditions) "
                "for any city in India or worldwide."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name (e.g. 'Bengaluru', 'Mumbai', 'New Delhi', 'Kolkata').",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_local_files",
            "description": (
                "Search for files on the user's computer across the project workspace, Desktop, "
                "Downloads, Documents, and Pictures folders by keyword, filename, or extension. "
                "ALWAYS call this first when the user mentions a file or document without giving a full path."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Filename or keywords to search for (e.g. 'acl', 'invoice', 'resume', 'notes'). "
                            "Leave empty to list the most recently modified files."
                        ),
                        "default": "",
                    },
                    "folder": {
                        "type": "string",
                        "enum": ["all", "workspace", "desktop", "downloads", "documents", "pictures"],
                        "description": "Which common folder to search (defaults to 'all').",
                        "default": "all",
                    },
                    "extension": {
                        "type": "string",
                        "description": "Optional file extension filter such as '.pdf', '.txt', '.md', '.png'.",
                        "default": "",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of matching files to return (1-25).",
                        "default": 12,
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_local_file",
            "description": (
                "Read the contents of a local text, markdown, CSV, JSON, YAML, or source code file. "
                "If given a PDF or image file, automatically parses it with Sarvam Vision. "
                "Accepts either a full path or a short filename/relative path (auto-resolved across "
                "workspace, Desktop, Downloads, Documents, and Pictures)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Full path, relative path, or filename to read.",
                    },
                    "language": {
                        "type": "string",
                        "description": "Optional BCP-47 language code if the file is a PDF/image for Sarvam Vision.",
                        "default": "en-IN",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return.",
                        "default": 12000,
                    },
                },
                "required": ["file_path"],
            },
        },
    },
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
                "Parse a local Indian document (PDF or image scan) using Sarvam Vision Document AI "
                "and return extracted Markdown/text content. Accepts a full path or filename."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path or filename of a local PDF or image (.pdf, .png, .jpg, .jpeg, .webp).",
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
            "name": "switch_voice",
            "description": (
                "Switch the assistant's active speaking voice immediately during the conversation "
                "between 'female', 'male', or the user's saved 'cloned' voice."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "enum": ["female", "male", "cloned"],
                        "description": "Desired voice gender or cloned voice ('female', 'male', or 'cloned').",
                    },
                },
                "required": ["target"],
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
        self._max_tool_rounds: int = 4
        self._enable_tools: bool = True
        self._system_prompt: str = DEFAULT_SYSTEM_PROMPT
        self._default_session_id: str = "sarvam-voice-default"
        self._timeout_s: float = 120.0
        self._doc_poll_interval_s: float = 1.5
        self._doc_poll_timeout_s: float = 60.0
        self._allowed_doc_dirs: list[Path] = []

        self._client: httpx.AsyncClient | None = None
        self._web_client: httpx.AsyncClient | None = None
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
        self._max_tool_rounds = max(0, min(6, int(config.get("max_tool_rounds", 4))))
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
        self._web_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=6.0, read=12.0, write=10.0, pool=6.0),
            follow_redirects=True,
            headers={"User-Agent": _WEB_USER_AGENT},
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
        if self._web_client is not None:
            await self._web_client.aclose()
            self._web_client = None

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
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        parts = [self._system_prompt, f"Current date (UTC): {today_str}."]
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

    @staticmethod
    def _is_sensitive_path(path: Path) -> bool:
        low_name = path.name.lower()
        if (
            low_name in FORBIDDEN_FILENAMES
            or low_name.startswith(".env.")
            or low_name.endswith("keys.txt")
            or "credential" in low_name
            or "secret" in low_name
            or path.suffix.lower() in (".env", ".key", ".pem", ".p12", ".pfx")
        ):
            return True
        return any(part.lower() in (".ssh", ".gnupg", ".aws") for part in path.parts)

    def _search_roots(self, folder: str = "all") -> list[tuple[str, Path]]:
        """Return deduplicated ``(label, directory)`` roots safe to search by voice."""
        if self._allowed_doc_dirs:
            return [(f"allowed:{d.name or str(d)}", d) for d in self._allowed_doc_dirs if d.is_dir()]

        home = Path.home()
        onedrive = home / "OneDrive"
        mapping: dict[str, list[tuple[str, Path]]] = {
            "workspace": [("workspace", _REPO_ROOT), ("cwd", Path.cwd())],
            "desktop": [("desktop", home / "Desktop"), ("desktop", onedrive / "Desktop")],
            "downloads": [("downloads", home / "Downloads")],
            "documents": [("documents", home / "Documents"), ("documents", onedrive / "Documents")],
            "pictures": [("pictures", home / "Pictures"), ("pictures", onedrive / "Pictures")],
        }
        key = (folder or "all").strip().lower()
        if key in mapping:
            raw_list = mapping[key]
        else:
            raw_list = (
                mapping["workspace"]
                + mapping["desktop"]
                + mapping["downloads"]
                + mapping["documents"]
                + mapping["pictures"]
            )

        seen: set[Path] = set()
        roots: list[tuple[str, Path]] = []
        for label, cand in raw_list:
            try:
                resolved = cand.resolve()
                if resolved.is_dir() and resolved not in seen:
                    seen.add(resolved)
                    roots.append((label, resolved))
            except OSError:
                continue
        return roots

    def _iter_safe_files(
        self,
        roots: list[tuple[str, Path]],
        *,
        max_depth: int = 2,
        max_scanned: int = 800,
    ) -> list[tuple[str, Path]]:
        """Shallow, permission-safe scan of readable files under ``roots``."""
        found: list[tuple[str, Path]] = []
        seen_files: set[Path] = set()
        readable_exts = ALLOWED_DOC_EXTENSIONS | ALLOWED_TEXT_EXTENSIONS
        scanned = 0

        for label, root in roots:
            queue: list[tuple[Path, int]] = [(root, 0)]
            while queue and scanned < max_scanned:
                curr_dir, depth = queue.pop(0)
                try:
                    entries = list(curr_dir.iterdir())
                except OSError:
                    continue
                for entry in entries:
                    if scanned >= max_scanned:
                        break
                    name = entry.name
                    if name.startswith(".") and name.lower() not in (".gitignore",):
                        continue
                    try:
                        if entry.is_dir():
                            if depth < max_depth and name.lower() not in _SKIP_SEARCH_DIRS:
                                queue.append((entry, depth + 1))
                            continue
                        if not entry.is_file():
                            continue
                        scanned += 1
                        if entry.suffix.lower() not in readable_exts:
                            continue
                        if self._is_sensitive_path(entry):
                            continue
                        resolved = entry.resolve()
                        if resolved not in seen_files:
                            seen_files.add(resolved)
                            found.append((label, resolved))
                    except OSError:
                        continue
        return found

    def _resolve_user_path(self, file_path: str, *, allowed_exts: frozenset[str] | None = None) -> Path:
        """Resolve an explicit path, folder-prefixed path, or spoken filename across safe roots."""
        raw = (file_path or "").strip().strip('"').strip("'")
        if not raw:
            raise ValueError("file_path must be a non-empty local file path")
        if "\x00" in raw:
            raise ValueError("Invalid NUL character in file_path")

        direct = Path(raw).expanduser()
        if direct.is_absolute():
            resolved = direct.resolve()
            if resolved.is_file():
                return resolved
        else:
            # Check relative to cwd and common roots (handles 'Desktop/bill.pdf' or '2022.acl-long.581.pdf')
            rel_candidates: list[Path] = [Path.cwd() / direct, _REPO_ROOT / direct]
            low_raw = raw.replace("\\", "/").lstrip("./")
            parts = low_raw.split("/", 1)
            folder_hint = parts[0].lower() if len(parts) == 2 else "all"
            sub_rel = parts[1] if len(parts) == 2 else raw
            valid_folders = ("desktop", "downloads", "documents", "pictures", "workspace")
            root_key = folder_hint if folder_hint in valid_folders else "all"
            for _lbl, root in self._search_roots(root_key):
                rel_candidates.append(root / direct)
                if len(parts) == 2:
                    rel_candidates.append(root / sub_rel)

            for cand in rel_candidates:
                try:
                    res = cand.resolve()
                    if res.is_file():
                        return res
                except OSError:
                    continue

        # Fallback: fuzzy filename search across safe roots (when no strict absolute mismatch)
        if not direct.is_absolute():
            tokens = [t for t in _TOKEN_SPLIT_RE.split(raw.lower()) if t]
            if tokens:
                scored: list[tuple[int, float, Path]] = []
                for _lbl, fpath in self._iter_safe_files(self._search_roots("all")):
                    if allowed_exts and fpath.suffix.lower() not in allowed_exts:
                        continue
                    low_name = fpath.name.lower()
                    if low_name == Path(raw).name.lower():
                        return fpath
                    hits = sum(1 for tok in tokens if tok in low_name)
                    if hits > 0:
                        try:
                            mtime = fpath.stat().st_mtime
                        except OSError:
                            mtime = 0.0
                        scored.append((hits, mtime, fpath))
                if scored:
                    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
                    return scored[0][2]

        raise FileNotFoundError(
            f"File not found: {raw!r}. Call find_local_files first to inspect available files."
        )

    def _enforce_allowed_dirs(self, resolved: Path) -> None:
        if not self._allowed_doc_dirs:
            return
        for base in self._allowed_doc_dirs:
            try:
                resolved.relative_to(base)
                return
            except ValueError:
                continue
        raise ValueError("file_path is outside allowed document directories")

    def _validate_doc_path(self, file_path: str) -> Path:
        """Validate a user-provided local document path before uploading to Sarvam Vision."""
        resolved = self._resolve_user_path(file_path, allowed_exts=ALLOWED_DOC_EXTENSIONS)
        if self._is_sensitive_path(resolved):
            raise ValueError(f"Access to sensitive file {resolved.name!r} is not permitted")
        if resolved.suffix.lower() not in ALLOWED_DOC_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_DOC_EXTENSIONS))
            raise ValueError(
                f"Unsupported document extension {resolved.suffix!r}; allowed: {allowed}"
            )
        self._enforce_allowed_dirs(resolved)
        size = resolved.stat().st_size
        if size <= 0:
            raise ValueError("Document file is empty")
        if size > MAX_DOC_BYTES:
            raise ValueError(
                f"Document exceeds maximum allowed size of {MAX_DOC_BYTES // (1024 * 1024)} MB"
            )
        return resolved

    # ------------------------------------------------------------------
    # Built-in Live Web Search, Weather, Local Discovery & Sarvam Tools
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_html_text(raw: str) -> str:
        cleaned = _HTML_TAG_RE.sub(" ", html_lib.unescape(raw or ""))
        return re.sub(r"\s+", " ", cleaned).strip()

    async def tool_web_search(
        self,
        query: str,
        category: str = "general",
        max_results: int = 6,
    ) -> dict[str, Any]:
        """Search live web via zero-key public RSS/JSON APIs (Bing RSS, Google News India, Wikipedia)."""
        q = (query or "").strip()
        if not q:
            raise ValueError("query must be non-empty")
        cap = max(1, min(10, int(max_results or 6)))
        cat = (category or "general").strip().lower()
        web = self._web_client
        owns_web = web is None
        if web is None:
            web = httpx.AsyncClient(
                timeout=10.0,
                follow_redirects=True,
                headers={"User-Agent": _WEB_USER_AGENT},
            )

        async def _bing_rss() -> list[dict[str, str]]:
            url = f"https://www.bing.com/search?q={quote_plus(q)}&format=rss"
            r = await web.get(url)
            if r.status_code != 200 or not r.text.strip():
                return []
            root = ET.fromstring(r.text)
            out: list[dict[str, str]] = []
            for item in root.findall(".//item")[:cap]:
                title = self._clean_html_text(item.findtext("title") or "")
                snippet = self._clean_html_text(item.findtext("description") or "")
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                if title:
                    out.append(
                        {"source": "bing", "title": title, "snippet": snippet[:280], "url": link, "published": pub}
                    )
            return out

        async def _gnews_rss() -> list[dict[str, str]]:
            url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
            r = await web.get(url)
            if r.status_code != 200 or not r.text.strip():
                return []
            root = ET.fromstring(r.text)
            out: list[dict[str, str]] = []
            for item in root.findall(".//item")[:cap]:
                title = self._clean_html_text(item.findtext("title") or "")
                snippet = self._clean_html_text(item.findtext("description") or "")
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                if title:
                    out.append(
                        {
                            "source": "google_news",
                            "title": title,
                            "snippet": snippet[:280],
                            "url": link,
                            "published": pub,
                        }
                    )
            return out

        async def _wikipedia() -> list[dict[str, str]]:
            url = (
                "https://en.wikipedia.org/w/api.php"
                f"?action=query&list=search&srsearch={quote_plus(q)}&srlimit=3&format=json"
            )
            r = await web.get(url)
            if r.status_code != 200:
                return []
            data = r.json()
            out: list[dict[str, str]] = []
            for entry in (data.get("query") or {}).get("search") or []:
                title = str(entry.get("title") or "").strip()
                snippet = self._clean_html_text(str(entry.get("snippet") or ""))
                if title:
                    out.append(
                        {
                            "source": "wikipedia",
                            "title": title,
                            "snippet": snippet[:280],
                            "url": f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}",
                            "published": "",
                        }
                    )
            return out

        try:
            raw_batches = await asyncio.gather(
                _bing_rss(),
                _gnews_rss(),
                _wikipedia(),
                return_exceptions=True,
            )
            bing_res = raw_batches[0] if isinstance(raw_batches[0], list) else []
            news_res = raw_batches[1] if isinstance(raw_batches[1], list) else []
            wiki_res = raw_batches[2] if isinstance(raw_batches[2], list) else []

            if cat == "news":
                ordered = news_res[:4] + bing_res[:3] + wiki_res[:1]
            else:
                ordered = bing_res[:3] + news_res[:3] + wiki_res[:2]

            seen_titles: set[str] = set()
            merged: list[dict[str, str]] = []
            for item in ordered:
                key = item["title"].lower()[:60]
                if key in seen_titles:
                    continue
                seen_titles.add(key)
                merged.append(item)
                if len(merged) >= cap:
                    break

            return {
                "query": q,
                "category": cat,
                "count": len(merged),
                "results": merged,
            }
        finally:
            if owns_web:
                await web.aclose()

    async def tool_get_weather(self, city: str) -> dict[str, Any]:
        """Fetch live current weather for ``city`` via Open-Meteo (zero API key)."""
        clean_city = (city or "").strip()
        if not clean_city:
            raise ValueError("city must be non-empty")
        web = self._web_client
        owns_web = web is None
        if web is None:
            web = httpx.AsyncClient(
                timeout=10.0,
                follow_redirects=True,
                headers={"User-Agent": _WEB_USER_AGENT},
            )
        try:
            geo_resp = await web.get(
                f"https://geocoding-api.open-meteo.com/v1/search?name={quote_plus(clean_city)}&count=1&language=en&format=json"
            )
            if geo_resp.status_code != 200:
                raise RuntimeError(f"Weather geocoding failed (HTTP {geo_resp.status_code})")
            geo_results = (geo_resp.json().get("results") or [])
            if not geo_results:
                raise ValueError(f"Could not find location {clean_city!r}")
            loc = geo_results[0]
            lat = loc["latitude"]
            lon = loc["longitude"]
            place_name = ", ".join(
                str(p) for p in (loc.get("name"), loc.get("admin1"), loc.get("country")) if p
            )

            wx_resp = await web.get(
                "https://api.open-meteo.com/v1/forecast"
                f"?latitude={lat}&longitude={lon}"
                "&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m"
                "&timezone=auto"
            )
            if wx_resp.status_code != 200:
                raise RuntimeError(f"Weather forecast failed (HTTP {wx_resp.status_code})")
            cur = wx_resp.json().get("current") or {}
            wcode = int(cur.get("weather_code", 0))
            return {
                "location": place_name,
                "temperature_c": cur.get("temperature_2m"),
                "feels_like_c": cur.get("apparent_temperature"),
                "humidity_pct": cur.get("relative_humidity_2m"),
                "wind_kmh": cur.get("wind_speed_10m"),
                "condition": _WMO_WEATHER_CODES.get(wcode, f"Weather code {wcode}"),
                "observed_at": cur.get("time", ""),
            }
        finally:
            if owns_web:
                await web.aclose()

    async def tool_find_local_files(
        self,
        query: str = "",
        folder: str = "all",
        extension: str = "",
        limit: int = 12,
    ) -> dict[str, Any]:
        """Locate readable files across workspace, Desktop, Downloads, Documents, and Pictures."""
        clean_query = (query or "").strip().lower()
        clean_ext = (extension or "").strip().lower()
        if clean_ext and not clean_ext.startswith("."):
            clean_ext = "." + clean_ext
        cap = max(1, min(25, int(limit or 12)))

        def _scan() -> dict[str, Any]:
            roots = self._search_roots(folder)
            candidates = self._iter_safe_files(roots)
            tokens = [t for t in _TOKEN_SPLIT_RE.split(clean_query) if t]

            ranked: list[tuple[int, float, str, Path]] = []
            for label, fpath in candidates:
                if clean_ext and fpath.suffix.lower() != clean_ext:
                    continue
                low_name = fpath.name.lower()
                low_full = str(fpath).lower()
                if tokens:
                    score = sum(2 for t in tokens if t in low_name) + sum(
                        1 for t in tokens if t not in low_name and t in low_full
                    )
                    if score <= 0:
                        continue
                else:
                    score = 1
                try:
                    mtime = fpath.stat().st_mtime
                except OSError:
                    mtime = 0.0
                ranked.append((score, mtime, label, fpath))

            ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
            matches: list[dict[str, Any]] = []
            for _score, mtime, label, fpath in ranked[:cap]:
                try:
                    size_kb = round(fpath.stat().st_size / 1024.0, 1)
                except OSError:
                    size_kb = 0.0
                matches.append(
                    {
                        "name": fpath.name,
                        "path": str(fpath),
                        "folder": label,
                        "extension": fpath.suffix.lower(),
                        "size_kb": size_kb,
                        "modified": datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                        if mtime > 0
                        else "",
                    }
                )
            return {
                "query": query,
                "folder": folder,
                "searched_roots": [str(r) for _, r in roots],
                "count": len(matches),
                "files": matches,
            }

        return await asyncio.to_thread(_scan)

    async def tool_read_local_file(
        self,
        file_path: str,
        language: str = "en-IN",
        max_chars: int = 12000,
    ) -> dict[str, Any]:
        """Read a local text/code file, or delegate PDFs/images automatically to Sarvam Vision."""
        resolved = self._resolve_user_path(file_path)
        if self._is_sensitive_path(resolved):
            raise ValueError(f"Access to sensitive file {resolved.name!r} is not permitted")
        self._enforce_allowed_dirs(resolved)

        ext = resolved.suffix.lower()
        if ext in ALLOWED_DOC_EXTENSIONS:
            return await self.tool_parse_indian_document(
                file_path=str(resolved),
                language=language,
                output_format="md",
            )
        if ext not in ALLOWED_TEXT_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type {ext!r}. Supported text types: {sorted(ALLOWED_TEXT_EXTENSIONS)} "
                f"and document types: {sorted(ALLOWED_DOC_EXTENSIONS)}."
            )

        size = resolved.stat().st_size
        if size > MAX_TEXT_BYTES:
            raise ValueError(
                f"File exceeds maximum allowed text size of {MAX_TEXT_BYTES // (1024 * 1024)} MB"
            )
        cap = max(500, min(30000, int(max_chars or 12000)))
        text = await asyncio.to_thread(resolved.read_text, encoding="utf-8", errors="replace")
        truncated = len(text) > cap
        return {
            "file": resolved.name,
            "path": str(resolved),
            "size_bytes": size,
            "truncated": truncated,
            "content": text[:cap],
        }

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
            direct = _extract_doc_results_text(submit_data)
            if direct and direct != "{}":
                return {
                    "job_id": "",
                    "status": "completed",
                    "file": doc_path.name,
                    "language": norm_lang,
                    "output_format": fmt,
                    "content": direct,
                }
            raise RuntimeError("Sarvam Vision /doc-ai/v1/job/parse returned no job_id")

        status_url = str(submit_data.get("status_url") or f"/doc-ai/v1/job/{job_id}/status")
        results_url = str(submit_data.get("results_url") or f"/doc-ai/v1/job/{job_id}/results")
        status = str(submit_data.get("job_state") or submit_data.get("status") or "pending").strip().lower()
        deadline = time.monotonic() + self._doc_poll_timeout_s
        while status not in ("completed", "partially_completed", "succeeded", "done", "failed", "rejected", "error"):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Sarvam Vision job {job_id} timed out while status={status!r}"
                )
            await asyncio.sleep(self._doc_poll_interval_s)
            poll_resp = await self._client.get(status_url, headers=headers)
            if poll_resp.status_code >= 400:
                detail = (poll_resp.text or "").strip()[:300]
                raise RuntimeError(
                    f"Sarvam Vision status poll failed (HTTP {poll_resp.status_code}): {detail}"
                )
            poll_data = poll_resp.json()
            status = str(poll_data.get("job_state") or poll_data.get("status") or status).strip().lower()
            if poll_data.get("results_url"):
                results_url = str(poll_data["results_url"])

        if status in ("failed", "rejected", "error"):
            raise RuntimeError(f"Sarvam Vision document job {job_id} ended with status={status}")

        res_resp = await self._client.get(results_url, headers=headers)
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
            if name == "web_search":
                res = await self.tool_web_search(
                    query=str(arguments.get("query") or ""),
                    category=str(arguments.get("category") or "general"),
                    max_results=int(arguments.get("max_results") or 6),
                )
            elif name == "get_weather":
                res = await self.tool_get_weather(
                    city=str(arguments.get("city") or ""),
                )
            elif name == "find_local_files":
                res = await self.tool_find_local_files(
                    query=str(arguments.get("query") or ""),
                    folder=str(arguments.get("folder") or "all"),
                    extension=str(arguments.get("extension") or ""),
                    limit=int(arguments.get("limit") or 12),
                )
            elif name == "read_local_file":
                res = await self.tool_read_local_file(
                    file_path=str(arguments.get("file_path") or ""),
                    language=str(arguments.get("language") or "en-IN"),
                    max_chars=int(arguments.get("max_chars") or 12000),
                )
            elif name == "translate_indian_text":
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
            elif name == "switch_voice":
                target = str(arguments.get("target") or "").strip().lower()
                if target not in ("female", "male", "cloned"):
                    raise ValueError("target must be 'female', 'male', or 'cloned'")
                res = {"ok": True, "switched_to": target}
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

                    preview = (
                        str(parsed_args.get("target") or "").strip().lower()
                        if fn_name == "switch_voice"
                        else raw_args[:140]
                    )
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
