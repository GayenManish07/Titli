"""Auto-discovery module registry for TTS, STT, Wake-Word, and Agent backends.

Drop any new adapter folder into ``server/modules/<kind>/<engine_name>/module.py``
(or set ``HERMES_SARVAM_MODULES_DIR`` to an external modules directory) exporting
``create_module()`` and it is automatically discovered and selectable via config.yaml.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
import os
import sys
from pathlib import Path
from typing import Any, TypeVar

from .config import HubConfig, discover_voices
from .interfaces import AgentBackend, STTModule, TTSModule, VoiceProfile, WakeWordModule

logger = logging.getLogger(__name__)

T = TypeVar("T")

_KIND_TO_ABC: dict[str, type[Any]] = {
    "tts": TTSModule,
    "stt": STTModule,
    "wake": WakeWordModule,
    "agent": AgentBackend,
}

_OPENAI_VOICE_ALIASES = frozenset({"default", "alloy", "marin", "nova", "shimmer", "echo", "fable", "onyx"})


def _load_module_instance(module_file: Path, kind: str, engine_name: str, base_cls: type[T]) -> T:
    """Dynamically import ``module.py`` and construct its module instance."""
    mod_key = f"hermes_sarvam_ext_{kind}_{engine_name}"
    spec = importlib.util.spec_from_file_location(mod_key, str(module_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec from {module_file}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_key] = mod
    spec.loader.exec_module(mod)

    factory = getattr(mod, "create_module", None)
    if callable(factory):
        instance = factory()
        if not isinstance(instance, base_cls):
            raise TypeError(f"{module_file}: create_module() returned {type(instance)}, expected {base_cls}")
        if not getattr(instance, "name", ""):
            instance.name = engine_name
        return instance

    subclasses = [
        obj
        for _, obj in inspect.getmembers(mod, inspect.isclass)
        if issubclass(obj, base_cls) and obj is not base_cls and not inspect.isabstract(obj)
    ]
    if len(subclasses) == 1:
        instance = subclasses[0]()
        if not getattr(instance, "name", ""):
            instance.name = engine_name
        return instance

    raise ImportError(
        f"{module_file} must define create_module() or a single concrete {base_cls.__name__} subclass"
    )


class ModuleRegistry:
    """Central runtime registry managing pluggable engines and active selections."""

    def __init__(self, config: HubConfig) -> None:
        self.config = config

        self.tts_engines: dict[str, TTSModule] = {}
        self.stt_engines: dict[str, STTModule] = {}
        self.wake_engines: dict[str, WakeWordModule] = {}
        self.agent_backends: dict[str, AgentBackend] = {}

        self.voices: dict[str, VoiceProfile] = dict(config.voices)
        self.active_voice_id: str = config.default_voice
        self.active_tts_name: str = str(config.tts.get("active_engine") or "sarvam_bulbul")
        self.active_stt_name: str = str(config.stt.get("active_engine") or "sarvam_saaras")
        self.active_wake_name: str = str(config.wake.get("active_engine") or "none")
        self.active_agent_name: str = str(config.agent.get("active_engine") or "sarvam_chat")

    def _module_search_roots(self) -> list[Path]:
        roots = [Path(__file__).resolve().parents[1] / "modules"]
        for env_var in ("HERMES_SARVAM_MODULES_DIR", "HERMES_VOICE_MODULES_DIR"):
            extra = os.environ.get(env_var, "").strip()
            if extra:
                for item in extra.split(os.pathsep):
                    p = Path(item).resolve()
                    if p.is_dir() and p not in roots:
                        roots.append(p)
        return roots

    def discover_all(self) -> None:
        """Scan built-in and user module directories for all four adapter kinds."""
        stores: dict[str, dict[str, Any]] = {
            "tts": self.tts_engines,
            "stt": self.stt_engines,
            "wake": self.wake_engines,
            "agent": self.agent_backends,
        }
        for root in self._module_search_roots():
            for kind, base_cls in _KIND_TO_ABC.items():
                kind_dir = root / kind
                if not kind_dir.is_dir():
                    continue
                for child in sorted(kind_dir.iterdir()):
                    if not child.is_dir() or child.name.startswith("_"):
                        continue
                    mod_file = child / "module.py"
                    if not mod_file.is_file():
                        continue
                    try:
                        inst = _load_module_instance(mod_file, kind, child.name, base_cls)
                        stores[kind][inst.name] = inst
                        logger.info("Registered %s module: %s (%s)", kind, inst.name, mod_file)
                    except Exception as exc:
                        logger.warning("Failed to discover %s module %s: %s", kind, child.name, exc)

    def _build_engine_config(self, section: dict[str, Any], engine_name: str) -> dict[str, Any]:
        engines_map = section.get("engines") or {}
        cfg = dict(engines_map.get(engine_name) or {})
        if engine_name.startswith("sarvam"):
            cfg.setdefault("api_key", self.config.sarvam_api_key)
            cfg.setdefault("base_url", self.config.sarvam_base_url)
        cfg["_root_dir"] = str(self.config.root_dir)
        return cfg

    async def startup(self) -> None:
        """Discover and initialize active engines and voice profiles."""
        self.discover_all()

        # 1. Load TTS engines referenced by active config, configured engines map, or discovered voices
        needed_tts = {self.active_tts_name}
        needed_tts.update((self.config.tts.get("engines") or {}).keys())
        needed_tts.update(v.engine for v in self.voices.values())
        for eng_name in sorted(needed_tts):
            eng = self.tts_engines.get(eng_name)
            if eng is None:
                logger.warning("TTS engine %r referenced by config/voices was not found", eng_name)
                continue
            owned_voices = {vid: v for vid, v in self.voices.items() if v.engine == eng_name}
            try:
                eng_cfg = self._build_engine_config(self.config.tts, eng_name)
                eng_cfg["_default_voice"] = self.active_voice_id
                await eng.load(eng_cfg, owned_voices)
            except Exception as exc:
                logger.exception("TTS engine %r failed to load: %s", eng_name, exc)

        # 2. Load active STT engine
        if stt := self.stt_engines.get(self.active_stt_name):
            try:
                stt_cfg = self._build_engine_config(self.config.stt, self.active_stt_name)
                if "language_code" not in stt_cfg and self.config.stt.get("language"):
                    stt_cfg["language_code"] = self.config.stt.get("language")
                if "mode" not in stt_cfg and self.config.stt.get("mode"):
                    stt_cfg["mode"] = self.config.stt.get("mode")
                await stt.load(stt_cfg)
            except Exception as exc:
                logger.exception("STT engine %r failed to load: %s", self.active_stt_name, exc)

        # 3. Load active Wake-Word engine (gracefully degrades if absent/unready)
        if self.active_wake_name:
            if wake := self.wake_engines.get(self.active_wake_name):
                try:
                    wake_cfg = self._build_engine_config(self.config.wake, self.active_wake_name)
                    await wake.load(wake_cfg)
                except Exception as exc:
                    logger.warning(
                        "Wake engine %r unavailable (degrading gracefully): %s",
                        self.active_wake_name,
                        exc,
                    )

        # 4. Load active Agent backend
        if agent := self.agent_backends.get(self.active_agent_name):
            try:
                agent_cfg = self._build_engine_config(self.config.agent, self.active_agent_name)
                await agent.load(agent_cfg)
            except Exception as exc:
                logger.exception("Agent backend %r failed to load: %s", self.active_agent_name, exc)

    async def shutdown(self) -> None:
        for group in (self.tts_engines, self.stt_engines, self.wake_engines, self.agent_backends):
            for mod in group.values():
                try:
                    await mod.unload()
                except Exception as exc:
                    logger.debug("Unload error for %s: %s", getattr(mod, "name", mod), exc)

    async def ensure_tts_loaded(self, engine_name: str) -> TTSModule:
        """Ensure a registered TTS engine is loaded and synced with its owned voices."""
        eng = self.tts_engines.get(engine_name)
        if eng is None:
            raise KeyError(f"Unknown TTS engine {engine_name!r}; available: {sorted(self.tts_engines)}")
        owned = {vid: v for vid, v in self.voices.items() if v.engine == engine_name}
        if not eng.is_ready():
            cfg = self._build_engine_config(self.config.tts, engine_name)
            cfg["_default_voice"] = self.active_voice_id
            await eng.load(cfg, owned)
        else:
            await eng.reload_voices(owned)
        return eng

    async def reload_voices(self) -> dict[str, VoiceProfile]:
        """Hot-rescan ``voices/`` and notify (or lazily load) TTS engines."""
        self.voices = discover_voices(self.config.voices_dir)
        referenced_engines = {v.engine for v in self.voices.values()}
        for eng_name, eng in self.tts_engines.items():
            owned = {vid: v for vid, v in self.voices.items() if v.engine == eng_name}
            try:
                if eng_name in referenced_engines and not eng.is_ready():
                    cfg = self._build_engine_config(self.config.tts, eng_name)
                    cfg["_default_voice"] = self.active_voice_id
                    await eng.load(cfg, owned)
                else:
                    await eng.reload_voices(owned)
            except Exception as exc:
                logger.warning("Engine %r voice reload failed: %s", eng_name, exc)
        if self.active_voice_id not in self.voices and self.voices:
            fallback_id = self.config.default_voice
            self.active_voice_id = fallback_id if fallback_id in self.voices else next(iter(self.voices))
        if active_v := self.voices.get(self.active_voice_id):
            if active_v.engine in self.tts_engines:
                self.active_tts_name = active_v.engine
        return self.voices

    def resolve_tts(self, voice_id: str | None = None) -> tuple[TTSModule, VoiceProfile]:
        """Resolve a voice ID (or default) to its ``(TTSModule, VoiceProfile)`` pair."""
        vid = (voice_id or "").strip() or self.active_voice_id
        if vid not in self.voices and vid in _OPENAI_VOICE_ALIASES:
            vid = self.active_voice_id

        voice = self.voices.get(vid)
        if voice is None:
            if not self.voices:
                eng = self.tts_engines.get(self.active_tts_name)
                if eng is not None:
                    fallback = VoiceProfile(
                        id=self.active_voice_id or "default",
                        display_name="Default Voice",
                        engine=self.active_tts_name,
                        language="hi-IN",
                    )
                    return eng, fallback
                raise RuntimeError("No voice profiles configured under voices/")
            voice = self.voices.get(self.active_voice_id) or next(iter(self.voices.values()))

        engine = self.tts_engines.get(voice.engine)
        if engine is None:
            raise RuntimeError(f"TTS engine {voice.engine!r} required by voice {voice.id!r} is not registered")
        return engine, voice

    def get_stt(self) -> STTModule:
        stt = self.stt_engines.get(self.active_stt_name)
        if stt is None:
            raise RuntimeError(f"Active STT engine {self.active_stt_name!r} is not registered")
        return stt

    def get_wake(self) -> WakeWordModule | None:
        if not self.active_wake_name or self.active_wake_name == "none":
            return None
        wake = self.wake_engines.get(self.active_wake_name)
        return wake if (wake is not None and wake.is_ready()) else None

    def get_agent(self) -> AgentBackend:
        agent = self.agent_backends.get(self.active_agent_name)
        if agent is None:
            raise RuntimeError(f"Active agent backend {self.active_agent_name!r} is not registered")
        return agent

    def set_active_voice(self, voice_id: str) -> VoiceProfile:
        if voice_id not in self.voices:
            raise KeyError(f"Unknown voice {voice_id!r}; available: {sorted(self.voices)}")
        voice = self.voices[voice_id]
        self.active_voice_id = voice_id
        if voice.engine in self.tts_engines:
            self.active_tts_name = voice.engine
        return voice

    async def switch_tts(self, engine_name: str) -> None:
        if engine_name not in self.tts_engines:
            raise KeyError(f"Unknown TTS engine {engine_name!r}; available: {sorted(self.tts_engines)}")
        eng = self.tts_engines[engine_name]
        if not eng.is_ready():
            owned = {vid: v for vid, v in self.voices.items() if v.engine == engine_name}
            cfg = self._build_engine_config(self.config.tts, engine_name)
            cfg["_default_voice"] = self.active_voice_id
            await eng.load(cfg, owned)
        self.active_tts_name = engine_name

    async def switch_stt(self, engine_name: str) -> None:
        if engine_name not in self.stt_engines:
            raise KeyError(f"Unknown STT engine {engine_name!r}; available: {sorted(self.stt_engines)}")
        stt = self.stt_engines[engine_name]
        if not stt.is_ready():
            cfg = self._build_engine_config(self.config.stt, engine_name)
            await stt.load(cfg)
        self.active_stt_name = engine_name

    async def switch_wake(self, engine_name: str) -> None:
        if engine_name not in self.wake_engines:
            raise KeyError(f"Unknown wake engine {engine_name!r}; available: {sorted(self.wake_engines)}")
        wake = self.wake_engines[engine_name]
        if not wake.is_ready():
            cfg = self._build_engine_config(self.config.wake, engine_name)
            await wake.load(cfg)
        self.active_wake_name = engine_name

    async def switch_agent(self, engine_name: str) -> None:
        if engine_name not in self.agent_backends:
            raise KeyError(f"Unknown agent backend {engine_name!r}; available: {sorted(self.agent_backends)}")
        agent = self.agent_backends[engine_name]
        if not agent.is_ready():
            cfg = self._build_engine_config(self.config.agent, engine_name)
            await agent.load(cfg)
        self.active_agent_name = engine_name
