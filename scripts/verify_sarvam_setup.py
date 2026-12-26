#!/usr/bin/env python3
"""Preflight setup checker for Hermes Sarvam Voice.

Validates:
  1. Python runtime version (>= 3.11) and lightweight zero-GPU dependencies
  2. config.yaml loading and .env placeholder-key detection (never prints real keys)
  3. hermes_sarvam dynamic module discovery (tts / stt / wake / agent)
  4. voices/*/voice.yaml manifest parsing and default_voice presence
  5. Optional --live mode testing Sarvam 105B, Bulbul TTS, and Saaras v4 STT
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = REPO_ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("websockets", "websockets"),
    ("httpx", "httpx"),
    ("pydantic", "pydantic"),
    ("yaml", "pyyaml"),
    ("numpy", "numpy"),
    ("dotenv", "python-dotenv"),
]

OPTIONAL_PACKAGES: list[tuple[str, str]] = [
    ("multipart", "python-multipart"),
    ("pytest", "pytest"),
]


def _read_dotenv_raw(path: Path) -> dict[str, str]:
    """Read key/value pairs from a .env file without exposing secret contents."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def _classify_key(
    env_name: str,
    dotenv_map: dict[str, str],
    is_placeholder_fn: Any,
) -> str:
    """Return strictly redacted status ('configured', 'placeholder', or 'unset')."""
    val = os.environ.get(env_name)
    if val is None or val == "":
        val = dotenv_map.get(env_name, "")
    if not val or not val.strip():
        return "unset"
    if is_placeholder_fn(val):
        return "placeholder"
    return "configured"


def _discover_modules_summary(cfg: Any) -> tuple[dict[str, list[str]], list[str]]:
    """Use hermes_sarvam.registry.ModuleRegistry.discover_all() + verify module files."""
    discovered: dict[str, list[str]] = {"tts": [], "stt": [], "wake": [], "agent": []}
    errors: list[str] = []

    try:
        registry_mod = importlib.import_module("hermes_sarvam.registry")
        registry_cls = getattr(registry_mod, "ModuleRegistry", None)
        if registry_cls is not None:
            reg = registry_cls(cfg)
            reg.discover_all()
            attr_map = {
                "tts": "tts_engines",
                "stt": "stt_engines",
                "wake": "wake_engines",
                "agent": "agent_backends",
            }
            for kind, attr in attr_map.items():
                store = getattr(reg, attr, None)
                if isinstance(store, dict):
                    discovered[kind] = sorted(str(k) for k in store.keys())
    except Exception as exc:
        errors.append(f"ModuleRegistry discovery failed: {exc}")

    # Cross-check server/modules/<kind>/*/module.py files on disk
    modules_root = SERVER_DIR / "modules"
    for kind in ("tts", "stt", "wake", "agent"):
        kind_dir = modules_root / kind
        if not kind_dir.is_dir():
            continue
        disk_names = sorted(
            d.name
            for d in kind_dir.iterdir()
            if d.is_dir() and not d.name.startswith("_") and (d / "module.py").is_file()
        )
        for eng_name in disk_names:
            if eng_name not in discovered[kind]:
                errors.append(f"Module on disk 'modules.{kind}.{eng_name}' was not registered by ModuleRegistry")

    return discovered, errors


def _validate_voices(cfg: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse every voices/*/voice.yaml directly and compare against cfg.voices."""
    import yaml

    issues: list[str] = []
    voice_rows: list[dict[str, Any]] = []
    voices_dir: Path = cfg.voices_dir

    if not voices_dir.is_dir():
        issues.append(f"Voices directory not found: {voices_dir}")
        return voice_rows, issues

    for entry in sorted(voices_dir.iterdir()):
        if not entry.is_dir():
            continue
        manifest = entry / "voice.yaml"
        if not manifest.is_file():
            manifest = entry / "voice.yml"
        if not manifest.is_file():
            continue
        try:
            parsed = yaml.safe_load(manifest.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                issues.append(f"{manifest.relative_to(REPO_ROOT)}: YAML root must be a mapping")
                continue
            enabled = parsed.get("enabled", True) is not False
            vid = str(parsed.get("id") or entry.name).strip()
            engine = str(parsed.get("engine") or "").strip()
            lang = str(parsed.get("language") or "").strip()
            if not engine:
                issues.append(f"{manifest.relative_to(REPO_ROOT)}: missing 'engine'")
            if not lang:
                issues.append(f"{manifest.relative_to(REPO_ROOT)}: missing 'language'")
            voice_rows.append(
                {
                    "id": vid,
                    "engine": engine,
                    "language": lang,
                    "display_name": str(parsed.get("display_name") or vid),
                    "enabled": enabled,
                }
            )
        except Exception as exc:
            issues.append(f"{manifest.relative_to(REPO_ROOT)}: YAML parse error: {exc}")

    if not cfg.voices:
        issues.append("No enabled voice profiles discovered in voices/")
    elif cfg.default_voice and cfg.default_voice not in cfg.voices:
        issues.append(
            f"Configured default_voice '{cfg.default_voice}' not found in discovered voices: "
            f"{sorted(cfg.voices.keys())}"
        )

    return voice_rows, issues


def _resample_24k_to_16k_int16(pcm_24k: bytes) -> bytes:
    """Lightweight linear resampler (24 kHz -> 16 kHz mono int16) using numpy only."""
    import numpy as np

    samples = np.frombuffer(pcm_24k, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return b""
    out_len = max(1, int(round(samples.size * 16000 / 24000)))
    src_idx = np.linspace(0.0, float(samples.size - 1), num=out_len, dtype=np.float32)
    resampled = np.interp(src_idx, np.arange(samples.size, dtype=np.float32), samples)
    return np.clip(np.round(resampled), -32768, 32767).astype(np.int16).tobytes()


async def _run_live_checks(cfg: Any) -> tuple[bool, list[dict[str, Any]]]:
    """Test real Sarvam 105B, Bulbul TTS, and Saaras v4 STT connectivity."""
    import httpx

    results: list[dict[str, Any]] = []
    all_ok = True
    api_key = cfg.sarvam_api_key
    base_url = cfg.sarvam_base_url

    # 1. Sarvam 105B Conversations (/v2/chat/completions)
    t0 = time.perf_counter()
    chat_model = str(
        ((cfg.agent.get("engines") or {}).get("sarvam_chat") or {}).get("model")
        or "sarvam-105b-conversations"
    )
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(
                f"{base_url}/v2/chat/completions",
                headers={
                    "api-subscription-key": api_key,
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": chat_model,
                    "messages": [
                        {"role": "user", "content": "Reply with one word: Namaste"}
                    ],
                    "max_tokens": 128,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            msg = (data.get("choices") or [{}])[0].get("message") or {}
            reply = str(msg.get("content") or "").strip()
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            results.append(
                {
                    "service": f"Sarvam LLM ({chat_model})",
                    "ok": bool(reply),
                    "latency_ms": ms,
                    "detail": f"reply={reply[:60]!r}",
                }
            )
            if not reply:
                all_ok = False
    except Exception as exc:
        all_ok = False
        results.append(
            {
                "service": f"Sarvam LLM ({chat_model})",
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "detail": str(exc),
            }
        )

    # 1b. Sarvam Prism Decisions (/v2/systemone)
    t0 = time.perf_counter()
    try:
        from hermes_sarvam.vad import SarvamPrismIntentGate

        gate = SarvamPrismIntentGate(api_key=api_key, base_url=base_url)
        try:
            intent = await gate.classify("haan bhai chala de", pending_approval=True)
        finally:
            await gate.close()
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        ok = intent == "approve"
        results.append(
            {
                "service": "Sarvam Prism (/v2/systemone)",
                "ok": ok,
                "latency_ms": ms,
                "detail": f"'haan bhai chala de' -> {intent!r}",
            }
        )
        if not ok:
            all_ok = False
    except Exception as exc:
        all_ok = False
        results.append(
            {
                "service": "Sarvam Prism (/v2/systemone)",
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "detail": str(exc),
            }
        )

    # 2. Bulbul TTS (24 kHz linear16 PCM synthesis)
    synth_pcm = b""
    t0 = time.perf_counter()
    try:
        bulbul_mod = importlib.import_module("modules.tts.sarvam_bulbul.module")
        tts = bulbul_mod.create_module()
        tts_cfg = dict((cfg.tts.get("engines") or {}).get("sarvam_bulbul") or {})
        tts_cfg.setdefault("api_key", api_key)
        tts_cfg.setdefault("base_url", base_url)
        await tts.load(tts_cfg, cfg.voices)
        try:
            voice = cfg.voices.get(cfg.default_voice) or next(iter(cfg.voices.values()))
            synth_pcm = await tts.synthesize_pcm(
                "Namaste, Hermes Sarvam Voice ready hai.",
                voice,
                language_code="hi-IN",
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            dur_s = len(synth_pcm) / (24000 * 2) if synth_pcm else 0.0
            ok = len(synth_pcm) > 0 and (len(synth_pcm) % 2 == 0)
            results.append(
                {
                    "service": "Bulbul TTS (sarvam_bulbul)",
                    "ok": ok,
                    "latency_ms": ms,
                    "detail": f"{len(synth_pcm)} bytes ({dur_s:.2f}s @ 24kHz)",
                }
            )
            if not ok:
                all_ok = False
        finally:
            await tts.unload()
    except Exception as exc:
        all_ok = False
        results.append(
            {
                "service": "Bulbul TTS (sarvam_bulbul)",
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "detail": str(exc),
            }
        )

    # 3. Saaras v4 STT (round-trip transcription of synthesized audio)
    t0 = time.perf_counter()
    try:
        saaras_mod = importlib.import_module("modules.stt.sarvam_saaras.module")
        stt = saaras_mod.create_module()
        stt_cfg = dict((cfg.stt.get("engines") or {}).get("sarvam_saaras") or {})
        stt_cfg.setdefault("api_key", api_key)
        stt_cfg.setdefault("base_url", base_url)
        await stt.load(stt_cfg)
        try:
            if synth_pcm:
                pcm_16k = _resample_24k_to_16k_int16(synth_pcm)
            else:
                # 0.5 s silence fallback just to verify endpoint auth/reachability
                pcm_16k = bytes(16000 * 2 // 2)
            tr = await stt.transcribe_pcm(pcm_16k, sample_rate=16000, language="unknown")
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            ok = bool(tr.text.strip()) if synth_pcm else True
            results.append(
                {
                    "service": "Saaras v4 STT (sarvam_saaras)",
                    "ok": ok,
                    "latency_ms": ms,
                    "detail": f"lang={tr.language} text={tr.text[:60]!r}",
                }
            )
            if not ok:
                all_ok = False
        finally:
            await stt.unload()
    except Exception as exc:
        all_ok = False
        results.append(
            {
                "service": "Saaras v4 STT (sarvam_saaras)",
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "detail": str(exc),
            }
        )

    return all_ok, results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preflight verifier for Hermes Sarvam Voice (Zero-GPU Sarvam AI stack)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config.yaml",
        help="Path to config.yaml (default: <repo>/config.yaml)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also run live connectivity tests against Sarvam 105B, Bulbul TTS, and Saaras v4 STT.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON report.",
    )
    args = parser.parse_args(argv)

    # Keep stdout clean (especially for --json mode)
    import logging

    logging.getLogger("hermes_sarvam").setLevel(logging.ERROR)

    fatal_errors: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "zero_gpu": True,
        "packages": {},
        "env_status": {},
        "modules": {},
        "voices": [],
        "live": [],
    }

    # 1. Python version check
    if sys.version_info < (3, 11):
        fatal_errors.append(
            f"Python 3.11+ required, found {report['python_version']}"
        )

    # 2. Package checks
    for import_name, dist_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(import_name)
            report["packages"][dist_name] = "ok"
        except Exception:
            report["packages"][dist_name] = "missing"
            fatal_errors.append(
                f"Missing required Python package '{dist_name}'. Install with: pip install -e ./server"
            )

    for import_name, dist_name in OPTIONAL_PACKAGES:
        try:
            importlib.import_module(import_name)
            report["packages"][dist_name] = "ok"
        except Exception:
            report["packages"][dist_name] = "optional_missing"

    # 3. Load hermes_sarvam config + redacted key status
    cfg = None
    is_placeholder_fn = None
    try:
        cfg_mod = importlib.import_module("hermes_sarvam.config")
        load_hub_config = cfg_mod.load_hub_config
        is_placeholder_fn = cfg_mod.is_placeholder_key

        if not args.config.is_file():
            warnings.append(f"Config file not found at {args.config}; using defaults.")
        cfg = load_hub_config(args.config)
    except Exception as exc:
        fatal_errors.append(f"Failed to import/load hermes_sarvam.config: {exc}")

    dotenv_path = REPO_ROOT / ".env"
    dotenv_example_path = REPO_ROOT / ".env.example"
    dotenv_raw = _read_dotenv_raw(dotenv_path)

    if is_placeholder_fn is None:
        is_placeholder_fn = lambda v: (not v) or str(v).strip().lower().startswith("your_")

    sarvam_status = _classify_key("SARVAM_API_KEY", dotenv_raw, is_placeholder_fn)
    hermes_status = _classify_key("HERMES_API_KEY", dotenv_raw, is_placeholder_fn)
    hub_key_status = _classify_key("VOICE_HUB_API_KEY", dotenv_raw, is_placeholder_fn)

    report["env_status"] = {
        "dotenv_exists": dotenv_path.is_file(),
        "dotenv_example_exists": dotenv_example_path.is_file(),
        "SARVAM_API_KEY": sarvam_status,
        "HERMES_API_KEY": hermes_status,
        "VOICE_HUB_API_KEY": hub_key_status,
    }

    if sarvam_status != "configured":
        warnings.append(
            "SARVAM_API_KEY is currently a placeholder/unset. "
            "Copy .env.example -> .env and set SARVAM_API_KEY to enable live Sarvam AI calls."
        )

    # 4. Module discovery & voices validation
    if cfg is not None:
        discovered, mod_errors = _discover_modules_summary(cfg)
        report["modules"] = discovered
        fatal_errors.extend(mod_errors)

        # Confirm expected active engines exist
        active_checks = [
            ("tts", (cfg.tts.get("active_engine") or "sarvam_bulbul")),
            ("stt", (cfg.stt.get("active_engine") or "sarvam_saaras")),
            ("wake", (cfg.wake.get("active_engine") or "none")),
            ("agent", (cfg.agent.get("active_engine") or "sarvam_chat")),
        ]
        report["active_engines"] = dict(active_checks)
        for kind, active_name in active_checks:
            if active_name not in discovered.get(kind, []):
                fatal_errors.append(
                    f"Configured active {kind} engine '{active_name}' not found in {discovered.get(kind, [])}"
                )

        voice_rows, voice_issues = _validate_voices(cfg)
        report["voices"] = voice_rows
        report["default_voice"] = cfg.default_voice
        fatal_errors.extend(voice_issues)

    # 5. Optional --live Sarvam connectivity check
    live_exit_code = 0
    if args.live:
        if cfg is None or not cfg.sarvam_configured:
            msg = (
                "Cannot run --live check: SARVAM_API_KEY is still a placeholder or unset. "
                "Add your key from dashboard.sarvam.ai to .env and re-run with --live."
            )
            if args.json:
                report["live_error"] = msg
            else:
                print(f"[ERROR] {msg}")
            live_exit_code = 2
        else:
            live_ok, live_results = asyncio.run(_run_live_checks(cfg))
            report["live"] = live_results
            if not live_ok:
                live_exit_code = 1

    # Output
    if args.json:
        report["ok"] = (len(fatal_errors) == 0) and (live_exit_code == 0)
        report["warnings"] = warnings
        report["errors"] = fatal_errors
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("=" * 68)
        print("  Hermes Sarvam Voice — Preflight Verification (Zero-GPU)")
        print("=" * 68)
        print(f"  Python      : {report['python_version']}  [{'OK' if sys.version_info >= (3, 11) else 'FAIL'}]")
        print(f"  Config      : {args.config}  [{'OK' if args.config.is_file() else 'MISSING'}]")
        print(f"  .env file   : {'present' if dotenv_path.is_file() else 'not created yet (.env.example ready)'}")
        print()
        print("  API Key Status (redacted — secrets are never printed):")
        for kname in ("SARVAM_API_KEY", "VOICE_HUB_API_KEY", "HERMES_API_KEY"):
            st = report["env_status"][kname]
            tag = "CONFIGURED (redacted)" if st == "configured" else f"PLACEHOLDER/UNSET ({st})"
            print(f"    - {kname:<18}: {tag}")

        print()
        print("  Discovered Plug-and-Play Modules:")
        active_map = report.get("active_engines") or {}
        for kind in ("stt", "tts", "agent", "wake"):
            mods = report["modules"].get(kind, [])
            active = active_map.get(kind, "-")
            print(f"    - {kind.upper():<5} (active={active}): {', '.join(mods) if mods else '(none)'}")

        print()
        print(f"  Discovered Voice Profiles ({len(report['voices'])} manifests, default={report.get('default_voice', '-')}):")
        for v in report["voices"]:
            mark = "*" if v["id"] == report.get("default_voice") else " "
            state = "" if v["enabled"] else " [disabled]"
            print(f"   {mark} {v['id']:<26} | {v['language']:<8} | {v['engine']:<14} | {v['display_name']}{state}")

        if report["live"]:
            print()
            print("  Live Sarvam AI Connectivity Checks:")
            for item in report["live"]:
                badge = "PASS" if item["ok"] else "FAIL"
                print(f"    [{badge}] {item['service']} ({item['latency_ms']} ms) — {item['detail']}")

        if warnings:
            print()
            for w in warnings:
                print(f"  [NOTICE] {w}")

        if fatal_errors:
            print()
            for err in fatal_errors:
                print(f"  [FAIL]   {err}")
            print("=" * 68)
            return 1

        print()
        if live_exit_code == 0:
            print("  [PASS] Preflight checks succeeded! Ready to launch with .\\launch.ps1 -Show")
        print("=" * 68)

    if fatal_errors:
        return 1
    return live_exit_code


if __name__ == "__main__":
    raise SystemExit(main())
