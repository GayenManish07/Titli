"""Configuration loader with env-var expansion, placeholder detection, and voice discovery."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from .interfaces.tts import VoiceProfile

logger = logging.getLogger(__name__)

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")

_PLACEHOLDER_PREFIXES = (
    "your_",
    "your-",
    "replace_",
    "replace-",
    "changeme",
    "placeholder",
    "todo",
    "example_",
    "dummy_",
)

# 11 Sarvam Bulbul TTS languages + 11 additional Sarvam Saaras STT Indian languages (22 total)
SARVAM_LANGUAGES: list[dict[str, Any]] = [
    {"code": "unknown", "name": "Auto-Detect (Code-Mix)", "native_name": "Auto", "stt": True, "tts": False, "translate": True},
    {"code": "hi-IN", "name": "Hindi", "native_name": "हिन्दी", "stt": True, "tts": True, "translate": True},
    {"code": "en-IN", "name": "English (India)", "native_name": "English", "stt": True, "tts": True, "translate": True},
    {"code": "bn-IN", "name": "Bengali", "native_name": "বাংলা", "stt": True, "tts": True, "translate": True},
    {"code": "ta-IN", "name": "Tamil", "native_name": "தமிழ்", "stt": True, "tts": True, "translate": True},
    {"code": "te-IN", "name": "Telugu", "native_name": "తెలుగు", "stt": True, "tts": True, "translate": True},
    {"code": "mr-IN", "name": "Marathi", "native_name": "मराठी", "stt": True, "tts": True, "translate": True},
    {"code": "gu-IN", "name": "Gujarati", "native_name": "ગુજરાતી", "stt": True, "tts": True, "translate": True},
    {"code": "kn-IN", "name": "Kannada", "native_name": "ಕನ್ನಡ", "stt": True, "tts": True, "translate": True},
    {"code": "ml-IN", "name": "Malayalam", "native_name": "മലയാളം", "stt": True, "tts": True, "translate": True},
    {"code": "pa-IN", "name": "Punjabi", "native_name": "ਪੰਜਾਬੀ", "stt": True, "tts": True, "translate": True},
    {"code": "od-IN", "name": "Odia", "native_name": "ଓଡ଼ିଆ", "stt": True, "tts": True, "translate": True},
    # Additional Saaras v4 STT Indian languages (22 scheduled/supported Indian languages)
    {"code": "as-IN", "name": "Assamese", "native_name": "অসমীয়া", "stt": True, "tts": False, "translate": True},
    {"code": "ur-IN", "name": "Urdu", "native_name": "اردو", "stt": True, "tts": False, "translate": True},
    {"code": "ne-IN", "name": "Nepali", "native_name": "नेपाली", "stt": True, "tts": False, "translate": True},
    {"code": "kok-IN", "name": "Konkani", "native_name": "कोंकणी", "stt": True, "tts": False, "translate": True},
    {"code": "ks-IN", "name": "Kashmiri", "native_name": "کٲشُر", "stt": True, "tts": False, "translate": True},
    {"code": "sd-IN", "name": "Sindhi", "native_name": "سنڌي", "stt": True, "tts": False, "translate": True},
    {"code": "sa-IN", "name": "Sanskrit", "native_name": "संस्कृतम्", "stt": True, "tts": False, "translate": True},
    {"code": "sat-IN", "name": "Santali", "native_name": "ᱥᱟᱱᱛᱟᱲᱤ", "stt": True, "tts": False, "translate": True},
    {"code": "mni-IN", "name": "Manipuri", "native_name": "মৈতৈলোন্", "stt": True, "tts": False, "translate": True},
    {"code": "brx-IN", "name": "Bodo", "native_name": "बड़ो", "stt": True, "tts": False, "translate": True},
    {"code": "mai-IN", "name": "Maithili", "native_name": "मैथिली", "stt": True, "tts": False, "translate": True},
    {"code": "doi-IN", "name": "Dogri", "native_name": "डोगरी", "stt": True, "tts": False, "translate": True},
]

SARVAM_LANGUAGE_BY_CODE: dict[str, dict[str, Any]] = {
    item["code"]: item for item in SARVAM_LANGUAGES
}

SARVAM_TTS_LANGUAGE_CODES: frozenset[str] = frozenset(
    item["code"] for item in SARVAM_LANGUAGES if item.get("tts")
)

_SHORT_LANG_ALIASES: dict[str, str] = {
    "auto": "unknown",
    "unknown": "unknown",
    "hi": "hi-IN",
    "hindi": "hi-IN",
    "hinglish": "hi-IN",
    "en": "en-IN",
    "english": "en-IN",
    "en-us": "en-IN",
    "en-gb": "en-IN",
    "bn": "bn-IN",
    "bengali": "bn-IN",
    "ta": "ta-IN",
    "tamil": "ta-IN",
    "te": "te-IN",
    "telugu": "te-IN",
    "mr": "mr-IN",
    "marathi": "mr-IN",
    "gu": "gu-IN",
    "gujarati": "gu-IN",
    "kn": "kn-IN",
    "kannada": "kn-IN",
    "ml": "ml-IN",
    "malayalam": "ml-IN",
    "pa": "pa-IN",
    "punjabi": "pa-IN",
    "od": "od-IN",
    "or": "od-IN",
    "or-in": "od-IN",
    "odia": "od-IN",
    "as": "as-IN",
    "ur": "ur-IN",
    "ne": "ne-IN",
    "kok": "kok-IN",
    "ks": "ks-IN",
    "sd": "sd-IN",
    "sa": "sa-IN",
    "sat": "sat-IN",
    "mni": "mni-IN",
    "brx": "brx-IN",
    "mai": "mai-IN",
    "doi": "doi-IN",
}


def normalize_language_code(lang: str | None) -> str:
    """Normalize short or variant Indian language tags to Sarvam BCP-47 codes."""
    raw = (lang or "").strip()
    if not raw:
        return "unknown"
    if raw in SARVAM_LANGUAGE_BY_CODE:
        return raw
    lower = raw.lower().replace("_", "-")
    if lower in _SHORT_LANG_ALIASES:
        return _SHORT_LANG_ALIASES[lower]
    # Case-insensitive exact BCP-47 match
    for code in SARVAM_LANGUAGE_BY_CODE:
        if code.lower() == lower:
            return code
    return raw


def get_language_info(code: str | None) -> dict[str, Any]:
    """Return metadata dictionary for a Sarvam language code."""
    norm = normalize_language_code(code)
    if norm in SARVAM_LANGUAGE_BY_CODE:
        return dict(SARVAM_LANGUAGE_BY_CODE[norm])
    return {
        "code": norm,
        "name": norm,
        "native_name": norm,
        "stt": True,
        "tts": norm in SARVAM_TTS_LANGUAGE_CODES,
        "translate": True,
    }


def is_placeholder_key(value: str | None) -> bool:
    """True when an API key is empty or still set to an example placeholder."""
    if value is None:
        return True
    s = str(value).strip()
    if not s:
        return True
    lower = s.lower()
    if any(lower.startswith(pref) for pref in _PLACEHOLDER_PREFIXES):
        return True
    if lower.endswith("_here") or lower.endswith("-here"):
        return True
    if (s.startswith("<") and s.endswith(">")) or (s.startswith("${") and s.endswith("}")):
        return True
    return False


def is_sarvam_key_configured(key: str | None = None) -> bool:
    """Return True iff ``key`` (or ``SARVAM_API_KEY`` env var) is a real non-placeholder key."""
    candidate = key if key is not None else os.environ.get("SARVAM_API_KEY", "")
    return not is_placeholder_key(candidate)


def _expand_env(value: Any) -> Any:
    """Recursively expand ``${VAR}`` and ``${VAR:-default}`` inside YAML data."""
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            var, default = match.group(1), match.group(2)
            env_val = os.environ.get(var)
            if env_val is not None and env_val != "":
                return env_val
            return default if default is not None else ""

        return _ENV_PATTERN.sub(_repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


@dataclass
class HubConfig:
    """Loaded runtime configuration for Hermes Sarvam Voice Hub."""

    root_dir: Path
    config_path: Path
    raw: dict[str, Any]
    voices_dir: Path
    default_voice: str
    voices: dict[str, VoiceProfile] = field(default_factory=dict)

    @property
    def server(self) -> dict[str, Any]:
        return self.raw.get("server") or {}

    @property
    def sarvam(self) -> dict[str, Any]:
        return self.raw.get("sarvam") or {}

    @property
    def tts(self) -> dict[str, Any]:
        return self.raw.get("tts") or {}

    @property
    def stt(self) -> dict[str, Any]:
        return self.raw.get("stt") or {}

    @property
    def wake(self) -> dict[str, Any]:
        return self.raw.get("wake") or {}

    @property
    def agent(self) -> dict[str, Any]:
        return self.raw.get("agent") or {}

    @property
    def turn(self) -> dict[str, Any]:
        return self.raw.get("turn") or {}

    @property
    def sarvam_api_key(self) -> str:
        """Resolved Sarvam API key (from ``sarvam.api_key`` or ``SARVAM_API_KEY``)."""
        raw_key = str(self.sarvam.get("api_key") or "").strip()
        if raw_key:
            return raw_key
        return str(os.environ.get("SARVAM_API_KEY") or "").strip()

    @property
    def sarvam_base_url(self) -> str:
        return str(self.sarvam.get("base_url") or "https://api.sarvam.ai").rstrip("/")

    @property
    def sarvam_configured(self) -> bool:
        """True when a real (non-placeholder) ``SARVAM_API_KEY`` is configured."""
        return not is_placeholder_key(self.sarvam_api_key)

    @property
    def hermes_api_key(self) -> str:
        engines = self.agent.get("engines") or {}
        hermes_cfg = engines.get("hermes_runs") or {}
        raw_key = str(hermes_cfg.get("api_key") or "").strip()
        if raw_key:
            return raw_key
        return str(os.environ.get("HERMES_API_KEY") or "").strip()

    @property
    def hermes_configured(self) -> bool:
        return not is_placeholder_key(self.hermes_api_key)

    @property
    def effective_hub_api_key(self) -> str:
        """Configured Voice Hub auth key, returning ``""`` if unset or still a placeholder."""
        raw_key = str(self.server.get("api_key") or "").strip()
        if is_placeholder_key(raw_key):
            return ""
        return raw_key

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.root_dir / p).resolve()


def discover_voices(voices_dir: Path) -> dict[str, VoiceProfile]:
    """Scan ``voices/<id>/voice.yaml`` for drop-in voice profiles."""
    profiles: dict[str, VoiceProfile] = {}
    if not voices_dir.is_dir():
        logger.warning("Voices directory does not exist: %s", voices_dir)
        return profiles

    for entry in sorted(voices_dir.iterdir()):
        if not entry.is_dir():
            continue
        manifest = entry / "voice.yaml"
        if not manifest.is_file():
            manifest = entry / "voice.yml"
        if not manifest.is_file():
            continue
        try:
            data = _expand_env(yaml.safe_load(manifest.read_text(encoding="utf-8")) or {})
            if not isinstance(data, dict):
                continue
            if data.get("enabled", True) is False:
                logger.info("Skipping disabled voice profile: %s", entry.name)
                continue
            voice_id = str(data.get("id") or entry.name).strip()
            engine = str(data.get("engine") or "sarvam_bulbul").strip()
            params = dict(data.get("params") or {})
            reserved = {"id", "display_name", "engine", "language", "description", "speed", "enabled", "params"}
            for k, v in data.items():
                if k not in reserved and k not in params:
                    params[k] = v
            profiles[voice_id] = VoiceProfile(
                id=voice_id,
                display_name=str(data.get("display_name") or voice_id),
                engine=engine,
                language=str(data.get("language") or "hi-IN"),
                description=str(data.get("description") or ""),
                speed=float(data.get("speed", 1.0)),
                params=params,
                root_dir=entry.resolve(),
            )
            logger.info("Discovered voice profile %r (engine=%s, lang=%s)", voice_id, engine, profiles[voice_id].language)
        except Exception as exc:
            logger.warning("Failed to load voice manifest %s: %s", manifest, exc)
    return profiles


def load_hub_config(config_path: str | Path | None = None) -> HubConfig:
    """Load ``config.yaml`` + ``.env`` and discover voice profiles."""
    if config_path is None:
        env_cfg = os.environ.get("HERMES_SARVAM_CONFIG") or os.environ.get("HERMES_VOICE_CONFIG")
        if env_cfg:
            cfg_file = Path(env_cfg).resolve()
        else:
            # Default: <repo_root>/config.yaml (server/hermes_sarvam/config.py -> ../../..)
            cfg_file = Path(__file__).resolve().parents[2] / "config.yaml"
    else:
        cfg_file = Path(config_path).resolve()

    root_dir = cfg_file.parent
    dotenv_file = root_dir / ".env"
    if dotenv_file.is_file():
        load_dotenv(dotenv_file, override=False)

    raw_data: dict[str, Any] = {}
    if cfg_file.is_file():
        loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_data = _expand_env(loaded)

    voices_rel = str(raw_data.get("voices_dir") or "./voices")
    voices_dir = Path(voices_rel)
    if not voices_dir.is_absolute():
        voices_dir = (root_dir / voices_dir).resolve()

    voices = discover_voices(voices_dir)
    default_voice = str(raw_data.get("default_voice") or "")
    if not default_voice and voices:
        default_voice = next(iter(voices))

    cfg = HubConfig(
        root_dir=root_dir,
        config_path=cfg_file,
        raw=raw_data,
        voices_dir=voices_dir,
        default_voice=default_voice,
        voices=voices,
    )
    if not cfg.sarvam_configured:
        logger.warning(
            "SARVAM_API_KEY is not configured (placeholder or empty). "
            "Set SARVAM_API_KEY in .env to enable live Sarvam AI voice & LLM calls."
        )
    return cfg
