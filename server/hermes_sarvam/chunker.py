"""Dual-stage low-latency text chunker for streaming LLM deltas into Sarvam Bulbul TTS.

Stage 0 (first clause of a turn): flushes aggressively at natural clause boundaries
(comma, semicolon, colon, em-dash, sentence end, or Indic danda ``।``/``॥``) once
>= ``first_clause_min_chars`` so Time-To-First-Audio stays minimal.

Stage 1+ (subsequent chunks while audio is already playing): flushes on full sentence
boundaries (``sentence_min_chars`` .. ``sentence_max_chars``) for natural prosody.

Also strips ``<think>...</think>`` reasoning blocks (even split across deltas),
code fences, and markdown syntax so spoken output sounds conversational.
"""

from __future__ import annotations

import re

_THINK_TAG_NAMES = ("think", "thinking", "thought", "reasoning")
_THINK_ALT = "|".join(_THINK_TAG_NAMES)
_THINK_BLOCK_RE = re.compile(rf"<({_THINK_ALT})[\s>].*?</\1>", flags=re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(rf"<(?:{_THINK_ALT})(?=[\s>]|$)", flags=re.IGNORECASE)

_CODE_FENCE_RE = re.compile(r"```.*?```", flags=re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RAW_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", flags=re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*(?:[-*+•▪◦‣])\s+", flags=re.MULTILINE)
_MD_EMPHASIS_RE = re.compile(r"(\*{1,3}|_{1,3})(.+?)\1")
_STRAY_MD_MARKERS_RE = re.compile(r"\*{1,3}|_{2,3}")
_WHITESPACE_RE = re.compile(r"\s+")

_FIRST_CLAUSE_RE = re.compile(r"(?<=[,;:—.!?।॥])(?:\s+|\n)|(?:\n\n)")
_SENTENCE_RE = re.compile(r"(?<=[.!?।॥])(?:\s+|\n)|(?:\n\n)")


def has_speakable_text(text: str) -> bool:
    """Return True when ``text`` contains at least one Unicode letter or digit."""
    return any(ch.isalnum() for ch in (text or ""))


def clean_text_for_speech(text: str) -> str:
    """Strip markdown / code / raw URL noise while preserving Indic and Latin spoken punctuation."""
    s = _CODE_FENCE_RE.sub(" ", text)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _RAW_URL_RE.sub(" ", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    s = _MD_HEADING_RE.sub("", s)
    s = _MD_BULLET_RE.sub("", s)
    s = _MD_EMPHASIS_RE.sub(r"\2", s)
    s = _STRAY_MD_MARKERS_RE.sub("", s)
    s = s.replace("\u00a0", " ")
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


class ClauseChunker:
    """Streaming delta -> speakable chunk splitter tuned for minimal TTS TTFA."""

    def __init__(
        self,
        *,
        first_clause_min_chars: int = 24,
        first_clause_max_chars: int = 110,
        sentence_min_chars: int = 40,
        sentence_max_chars: int = 220,
    ) -> None:
        self.first_clause_min_chars = max(8, first_clause_min_chars)
        self.first_clause_max_chars = max(self.first_clause_min_chars + 10, first_clause_max_chars)
        self.sentence_min_chars = max(12, sentence_min_chars)
        self.sentence_max_chars = max(self.sentence_min_chars + 20, sentence_max_chars)
        self._buf = ""
        self._in_code_fence = False
        self._emitted_first = False

    def reset(self) -> None:
        self._buf = ""
        self._in_code_fence = False
        self._emitted_first = False

    def feed(self, delta: str) -> list[str]:
        """Consume a token delta and return zero or more ready-to-speak chunks."""
        if not delta:
            return []
        self._buf += delta

        # Remove complete reasoning blocks
        self._buf = _THINK_BLOCK_RE.sub("", self._buf)
        if _THINK_OPEN_RE.search(self._buf):
            return []  # Wait until closing tag arrives

        # Suppress streaming code blocks so we never read raw syntax aloud
        if self._in_code_fence:
            end_idx = self._buf.find("```")
            if end_idx == -1:
                self._buf = ""
                return []
            self._buf = self._buf[end_idx + 3 :]
            self._in_code_fence = False

        self._buf = _CODE_FENCE_RE.sub(" ", self._buf)
        open_idx = self._buf.find("```")
        if open_idx != -1:
            prose_before = self._buf[:open_idx]
            self._buf = prose_before
            self._in_code_fence = True
            chunks = self._pop_all_ready()
            tail = clean_text_for_speech(self._buf)
            self._buf = ""
            if tail:
                chunks.append(tail)
                self._emitted_first = True
            return chunks

        return self._pop_all_ready()

    def _pop_all_ready(self) -> list[str]:
        chunks: list[str] = []
        while True:
            chunk = self._try_pop_chunk()
            if chunk is None:
                break
            cleaned = clean_text_for_speech(chunk)
            if cleaned:
                chunks.append(cleaned)
                self._emitted_first = True
        return chunks

    def flush(self) -> list[str]:
        """Drain remaining text at end of turn."""
        tail, self._buf = _THINK_BLOCK_RE.sub("", self._buf), ""
        if m := _THINK_OPEN_RE.search(tail):
            tail = tail[: m.start()]
        if self._in_code_fence:
            self._in_code_fence = False
            return []
        cleaned = clean_text_for_speech(tail)
        if not cleaned:
            return []
        out: list[str] = []
        max_len = self.sentence_max_chars
        while len(cleaned) > max_len:
            cut = cleaned.rfind(" ", 0, max_len)
            if cut < 20:
                cut = max_len
            out.append(cleaned[:cut].strip())
            cleaned = cleaned[cut:].strip()
        if cleaned:
            out.append(cleaned)
        return out

    def _try_pop_chunk(self) -> str | None:
        if not self._emitted_first:
            pattern = _FIRST_CLAUSE_RE
            min_len = self.first_clause_min_chars
            max_len = self.first_clause_max_chars
        else:
            pattern = _SENTENCE_RE
            min_len = self.sentence_min_chars
            max_len = self.sentence_max_chars

        start = 0
        while m := pattern.search(self._buf, start):
            head = self._buf[: m.end()]
            if len(head.strip()) < min_len:
                start = m.end()
                continue
            self._buf = self._buf[m.end() :]
            return head

        # Safety cap: force word-boundary split if LLM produces a long run-on clause
        if len(self._buf) >= max_len:
            cut = self._buf.rfind(" ", min_len, max_len)
            if cut == -1:
                cut = max_len
            head = self._buf[:cut]
            self._buf = self._buf[cut:].lstrip()
            return head

        return None
