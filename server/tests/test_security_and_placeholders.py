"""Repository-wide security & placeholder-hygiene verification tests.

Scans every text file in the Titli repository to guarantee:
1. ZERO real API keys or live secrets anywhere in the repository.
2. ZERO references to forbidden local key files or hardcoded developer machine paths.
3. `.env.example`, `config.yaml`, and `hermes_config.sarvam.example.yaml` all use clean placeholders.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from conftest import REPO_ROOT
from hermes_sarvam.config import is_placeholder_key

_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".pytest_cache", "dist", "dist-electron"})
_SKIP_GITIGNORED_FILES = frozenset({".env", ".env.local"})
_TEXT_SKIP_EXTS = frozenset(
    {".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".pdf", ".wav", ".mp3", ".ogg", ".zip", ".tflite"}
)

# Forbidden local filename constructed dynamically so this test itself never embeds the literal token
_FORBIDDEN_KEY_FILE = "my" + "keys.txt"

# Real provider API key patterns that must NEVER appear in any committed/generated file
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Sarvam live key (sk_...)", re.compile(r"\bsk_[A-Za-z0-9]{16,}\b")),
    ("OpenAI/Anthropic live key (sk-...)", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("Google API key (AIza...)", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("AWS Access Key (AKIA...)", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub PAT (ghp_/github_pat_)", re.compile(r"\b(?:ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("Private key PEM block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]
_LOCAL_PATH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Hardcoded Windows user path", re.compile(r"[A-Za-z]:\\\\?Users\\\\?[A-Za-z0-9._-]+", re.I)),
    ("Hardcoded local workspace path", re.compile(r"d:\\\\?coding\\\\?voice_clone", re.I)),
]

_ENV_ASSIGN_RE = re.compile(
    r"^\s*(SARVAM_API_KEY|HERMES_API_KEY|VOICE_HUB_API_KEY)\s*=\s*([^\s#]+)",
    flags=re.MULTILINE,
)


def _iter_repo_text_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if any(part.startswith("clone_") for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.name in _SKIP_GITIGNORED_FILES:
            continue
        if path.suffix.lower() in _TEXT_SKIP_EXTS:
            continue
        files.append(path)
    return files


def test_zero_real_api_keys_and_zero_forbidden_references() -> None:
    text_files = _iter_repo_text_files()
    assert len(text_files) >= 25, "Expected full project tree under Titli/"

    violations: list[str] = []
    for path in text_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        # 1. Never reference the local key store filename anywhere
        if _FORBIDDEN_KEY_FILE in content.lower():
            violations.append(f"{rel}: contains forbidden filename reference")

        # 2. Never embed live provider secret formats
        for label, pat in _SECRET_PATTERNS:
            if pat.search(content):
                violations.append(f"{rel}: matched {label}")

        # 2b. Never leak hardcoded local developer machine paths in committed files
        if rel != "server/tests/test_security_and_placeholders.py":
            for label, pat in _LOCAL_PATH_PATTERNS:
                if pat.search(content):
                    violations.append(f"{rel}: matched {label}")

        # 3. Direct KEY=value assignments in config/env/docs must be placeholders or variable refs
        if not rel.startswith("server/tests/"):
            for m in _ENV_ASSIGN_RE.finditer(content):
                key_name, raw_val = m.group(1), m.group(2).strip().strip('"').strip("'")
                if raw_val.startswith("$") or raw_val.startswith("<"):
                    continue
                if not is_placeholder_key(raw_val):
                    violations.append(f"{rel}: non-placeholder {key_name} assignment")

    assert violations == [], "Security/hygiene violations detected:\n" + "\n".join(violations)


def test_env_example_and_configs_use_clean_placeholders() -> None:
    # 1. .env.example
    env_example = REPO_ROOT / ".env.example"
    assert env_example.is_file()
    env_text = env_example.read_text(encoding="utf-8")
    assert "SARVAM_API_KEY=your_sarvam_api_key_here" in env_text
    assert "HERMES_API_KEY=your_hermes_api_key_here" in env_text
    assert "VOICE_HUB_API_KEY=your_voice_hub_api_key_here" in env_text

    # 2. .gitignore protects local .env and user-created clone_* folders
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert "voices/clone_*/" in gitignore

    # 3. config.yaml uses clean placeholder defaults (including sarvam_clone & live-verified model)
    cfg_raw = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert cfg_raw["sarvam"]["api_key"] == "${SARVAM_API_KEY:-your_sarvam_api_key_here}"
    assert cfg_raw["tts"]["engines"]["sarvam_bulbul"]["api_key"] == "${SARVAM_API_KEY:-your_sarvam_api_key_here}"
    assert cfg_raw["tts"]["engines"]["sarvam_clone"]["api_key"] == "${SARVAM_API_KEY:-your_sarvam_api_key_here}"
    assert cfg_raw["stt"]["engines"]["sarvam_saaras"]["api_key"] == "${SARVAM_API_KEY:-your_sarvam_api_key_here}"
    assert cfg_raw["agent"]["engines"]["sarvam_chat"]["api_key"] == "${SARVAM_API_KEY:-your_sarvam_api_key_here}"
    assert cfg_raw["agent"]["engines"]["sarvam_chat"]["model"] == "sarvam-105b-conversations"
    assert cfg_raw["agent"]["engines"]["hermes_runs"]["api_key"] == "${HERMES_API_KEY:-your_hermes_api_key_here}"

    # 3b. titli_clone_template voice manifest keeps clean placeholder voice_id
    tpl_raw = yaml.safe_load(
        (REPO_ROOT / "voices" / "titli_clone_template" / "voice.yaml").read_text(encoding="utf-8")
    )
    assert tpl_raw["enabled"] is False
    assert is_placeholder_key(tpl_raw["voice_id"]) is True

    # 4. hermes_config.sarvam.example.yaml uses clean placeholder defaults
    hermes_ex_path = (
        REPO_ROOT / "hermes-plugin" / "hermes_sarvam_voice" / "hermes_config.sarvam.example.yaml"
    )
    assert hermes_ex_path.is_file()
    hermes_ex = yaml.safe_load(hermes_ex_path.read_text(encoding="utf-8"))
    assert hermes_ex["model"]["api_key"] == "${SARVAM_API_KEY:-your_sarvam_api_key_here}"
    assert hermes_ex["api_server"]["api_key"] == "${HERMES_API_KEY:-your_hermes_api_key_here}"
    assert (
        hermes_ex["plugins"]["config"]["hermes_sarvam_voice"]["api_key"]
        == "${VOICE_HUB_API_KEY:-your_voice_hub_api_key_here}"
    )
