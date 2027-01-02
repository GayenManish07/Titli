"""Sarvam AI utility endpoints: Translation (Mayura / Sarvam-Translate),
Document Intelligence (Sarvam Vision /doc-ai/v1/job/parse),
Instant Voice Cloning (/voices, /voices/create, /voices/delete), and Key Status.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from .config import HubConfig, is_placeholder_key, normalize_language_code
from .registry import ModuleRegistry

logger = logging.getLogger(__name__)
router = APIRouter()

_ALLOWED_DOC_EXTENSIONS = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".webp", ".zip"})
_ALLOWED_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".aac", ".opus"})
_TERMINAL_OK_STATES = frozenset({"completed", "succeeded", "done", "partially_completed", "success"})
_TERMINAL_ERR_STATES = frozenset({"failed", "error", "cancelled", "canceled"})
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9]+")


class TranslateRequest(BaseModel):
    input: str | None = None
    text: str | None = None
    source_language_code: str = "auto"
    target_language_code: str = "hi-IN"
    mode: str = "modern-colloquial"
    model: str | None = None
    speaker_gender: str | None = None
    enable_preprocessing: bool = True


def _block_sort_key(item: tuple[int, dict[str, Any]]) -> tuple[int, float, int]:
    idx, block = item
    order = block.get("reading_order")
    if isinstance(order, (int, float)):
        return (0, float(order), idx)
    return (1, 0.0, idx)


def _extract_page_text(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""
    for key in ("markdown", "content", "text", "extracted_text", "md"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    blocks = item.get("blocks")
    if isinstance(blocks, list):
        dict_blocks = [(i, b) for i, b in enumerate(blocks) if isinstance(b, dict)]
        dict_blocks.sort(key=_block_sort_key)
        parts = [
            str(b.get("text") or b.get("content") or b.get("markdown") or "").strip()
            for _, b in dict_blocks
        ]
        return "\n".join(p for p in parts if p)
    return ""


def _extract_parsed_content(data: dict[str, Any]) -> tuple[str, list[Any]]:
    """Normalize text/markdown and page list from Sarvam Vision results payloads.

    Handles top-level ``content``/``markdown``/``pages``, nested ``results.*``,
    and live Sarvam Vision ``documents[*].pages[*].blocks[*]`` envelopes.
    """
    pages = data.get("pages") if isinstance(data.get("pages"), list) else []
    for key in ("content", "markdown", "text", "extracted_text", "md"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), pages

    results = data.get("results")
    if isinstance(results, dict):
        for key in ("content", "markdown", "text", "md"):
            val = results.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip(), pages
        if isinstance(results.get("pages"), list):
            pages = results["pages"]
    elif isinstance(results, list) and not pages:
        pages = results

    chunks: list[str] = []
    for item in pages:
        txt = _extract_page_text(item)
        if txt:
            chunks.append(txt)
    if chunks:
        return "\n\n".join(chunks).strip(), pages

    # Live Sarvam Vision `/doc-ai/v1/job/{id}/results` returns `documents[*].pages[*].blocks[*]`
    docs = data.get("documents")
    if isinstance(docs, list):
        collected_pages: list[Any] = []
        doc_chunks: list[str] = []
        for doc in docs:
            if not isinstance(doc, dict):
                continue
            d_pages = doc.get("pages") if isinstance(doc.get("pages"), list) else []
            collected_pages.extend(d_pages)
            page_texts = [t for p in d_pages if (t := _extract_page_text(p))]
            if page_texts:
                doc_chunks.extend(page_texts)
            else:
                for key in ("markdown", "content", "text", "extracted_text", "md"):
                    val = doc.get(key)
                    if isinstance(val, str) and val.strip():
                        doc_chunks.append(val.strip())
                        break
        if doc_chunks or collected_pages:
            return "\n\n".join(doc_chunks).strip(), collected_pages

    return "", pages


def _resolve_sarvam_url(base: str, raw_url: Any, default_path: str) -> str:
    candidate = str(raw_url or "").strip()
    if not candidate:
        return f"{base.rstrip('/')}/{default_path.lstrip('/')}"
    return urllib.parse.urljoin(f"{base.rstrip('/')}/", candidate)


async def translate_with_sarvam(
    *,
    text: str,
    source_language_code: str = "auto",
    target_language_code: str = "hi-IN",
    mode: str = "modern-colloquial",
    model: str | None = None,
    default_model: str = "mayura:v1",
    fallback_model: str | None = "sarvam-translate:v1",
    speaker_gender: str | None = None,
    enable_preprocessing: bool = True,
    api_key: str,
    base_url: str = "https://api.sarvam.ai",
    timeout_s: float = 30.0,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Call Sarvam AI ``POST /translate`` (Mayura v1 / Sarvam-Translate v1)."""
    if is_placeholder_key(api_key):
        raise PermissionError(
            "SARVAM_API_KEY is not configured. Set SARVAM_API_KEY in .env to use Sarvam Translate."
        )

    src = source_language_code.strip() if source_language_code else "auto"
    if src.lower() in ("unknown", "auto", ""):
        src = "auto"
    else:
        src = normalize_language_code(src)

    tgt = normalize_language_code(target_language_code or "hi-IN")
    explicit_model = (model or "").strip() or None
    chosen_model = explicit_model or (default_model or "mayura:v1").strip()
    url = f"{base_url.rstrip('/')}/translate"
    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }

    def _build_payload(mdl: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "input": text,
            "source_language_code": src,
            "target_language_code": tgt,
            "model": mdl,
            "enable_preprocessing": enable_preprocessing,
        }
        if mdl == "mayura:v1" and mode:
            body["mode"] = mode
        if speaker_gender:
            body["speaker_gender"] = speaker_gender
        return body

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await http_client.post(url, headers=headers, json=_build_payload(chosen_model))
        if (
            resp.status_code in (400, 422)
            and fallback_model
            and chosen_model != fallback_model
            and explicit_model is None
        ):
            logger.info("Retrying Sarvam translate with fallback model %s", fallback_model)
            chosen_model = fallback_model
            resp = await http_client.post(url, headers=headers, json=_build_payload(chosen_model))

        if resp.status_code >= 400:
            detail = resp.text[:300]
            raise RuntimeError(f"Sarvam Translate returned HTTP {resp.status_code}: {detail}")

        data = resp.json()
        return {
            "ok": True,
            "translated_text": str(data.get("translated_text") or ""),
            "source_language_code": str(data.get("source_language_code") or src),
            "target_language_code": tgt,
            "model": chosen_model,
            "request_id": str(data.get("request_id") or ""),
        }
    finally:
        if owns_client:
            await http_client.aclose()


async def parse_document_with_sarvam(
    *,
    raw_bytes: bytes,
    filename: str,
    content_type: str = "application/octet-stream",
    language: str = "en-IN",
    output_format: str = "md",
    api_key: str,
    base_url: str = "https://api.sarvam.ai",
    poll_interval_s: float = 1.5,
    timeout_s: float = 120.0,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Run Sarvam Vision Document Intelligence: submit ``/doc-ai/v1/job/parse`` -> poll -> fetch results."""
    if is_placeholder_key(api_key):
        raise PermissionError(
            "SARVAM_API_KEY is not configured. Set SARVAM_API_KEY in .env to use Sarvam Vision doc-parse."
        )
    if not raw_bytes:
        raise ValueError("Uploaded document is empty")

    ext = Path(filename or "document.pdf").suffix.lower()
    if ext and ext not in _ALLOWED_DOC_EXTENSIONS:
        raise ValueError(
            f"Unsupported document extension {ext!r}. Allowed: {sorted(_ALLOWED_DOC_EXTENSIONS)}"
        )

    lang = normalize_language_code(language or "en-IN")
    if lang == "unknown":
        lang = "en-IN"
    fmt = (output_format or "md").strip().lower()
    if fmt not in ("md", "html", "json", "txt"):
        fmt = "md"

    base = base_url.rstrip("/")
    headers = {"api-subscription-key": api_key}
    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=min(60.0, timeout_s))

    try:
        # Step 1: Submit parse job
        submit_url = f"{base}/doc-ai/v1/job/parse"
        files = {"file": (filename or "document.pdf", raw_bytes, content_type)}
        form_data = {"language": lang, "output_format": fmt}
        submit_resp = await http_client.post(submit_url, headers=headers, files=files, data=form_data)
        if submit_resp.status_code >= 400:
            raise RuntimeError(
                f"Sarvam Vision submit returned HTTP {submit_resp.status_code}: {submit_resp.text[:300]}"
            )
        submit_json = submit_resp.json()

        # Support synchronous direct-content responses cleanly
        direct_content, direct_pages = _extract_parsed_content(submit_json)
        job_id = str(submit_json.get("job_id") or submit_json.get("id") or "").strip()
        if direct_content and not job_id:
            return {
                "ok": True,
                "job_id": "",
                "filename": filename,
                "language": lang,
                "output_format": fmt,
                "status": "completed",
                "content": direct_content,
                "pages": direct_pages,
            }
        if not job_id:
            raise RuntimeError("Sarvam Vision response did not include a job_id")

        # Step 2: Poll job status until terminal state or timeout
        status_url = _resolve_sarvam_url(base, submit_json.get("status_url"), f"/doc-ai/v1/job/{job_id}/status")
        results_url = _resolve_sarvam_url(base, submit_json.get("results_url"), f"/doc-ai/v1/job/{job_id}/results")
        deadline = time.monotonic() + max(1.0, timeout_s)
        job_state = str(submit_json.get("job_state") or submit_json.get("status") or "pending").lower()

        while job_state not in _TERMINAL_OK_STATES:
            if job_state in _TERMINAL_ERR_STATES:
                raise RuntimeError(f"Sarvam Vision job {job_id} ended in state {job_state!r}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for Sarvam Vision job {job_id} after {timeout_s:.0f}s")
            if poll_interval_s > 0:
                await asyncio.sleep(poll_interval_s)
            status_resp = await http_client.get(status_url, headers=headers)
            if status_resp.status_code >= 400:
                raise RuntimeError(
                    f"Sarvam Vision status returned HTTP {status_resp.status_code}: {status_resp.text[:300]}"
                )
            st_json = status_resp.json()
            job_state = str(st_json.get("job_state") or st_json.get("status") or "").strip().lower()
            if st_json.get("results_url"):
                results_url = _resolve_sarvam_url(base, st_json["results_url"], f"/doc-ai/v1/job/{job_id}/results")
            if job_state in _TERMINAL_ERR_STATES:
                err_msg = st_json.get("error") or st_json.get("message") or job_state
                raise RuntimeError(f"Sarvam Vision job {job_id} failed: {err_msg}")

        # Step 3: Fetch final parsed results
        res_resp = await http_client.get(results_url, headers=headers)
        if res_resp.status_code >= 400:
            raise RuntimeError(
                f"Sarvam Vision results returned HTTP {res_resp.status_code}: {res_resp.text[:300]}"
            )
        res_json = res_resp.json()
        content, pages = _extract_parsed_content(res_json)
        return {
            "ok": True,
            "job_id": job_id,
            "filename": filename,
            "language": lang,
            "output_format": fmt,
            "status": job_state or "completed",
            "content": content,
            "pages": pages,
        }
    finally:
        if owns_client:
            await http_client.aclose()


@router.get("/v1/sarvam/status")
async def sarvam_status(request: Request) -> dict[str, Any]:
    """Report Sarvam AI key configuration status without ever exposing any secret."""
    cfg: HubConfig = request.app.state.config
    reg = request.app.state.registry
    sarvam_ok = cfg.sarvam_configured
    stt_cfg = (cfg.stt.get("engines") or {}).get("sarvam_saaras") or {}
    tts_cfg = (cfg.tts.get("engines") or {}).get("sarvam_bulbul") or {}
    chat_cfg = (cfg.agent.get("engines") or {}).get("sarvam_chat") or {}

    return {
        "ok": True,
        "sarvam_configured": sarvam_ok,
        "key_status": "configured" if sarvam_ok else "placeholder",
        "hermes_configured": cfg.hermes_configured,
        "voice_hub_auth_enabled": bool(cfg.effective_hub_api_key),
        "base_url": cfg.sarvam_base_url,
        "active_engines": {
            "tts": reg.active_tts_name,
            "stt": reg.active_stt_name,
            "agent": reg.active_agent_name,
            "wake": reg.active_wake_name,
        },
        "models": {
            "stt": str(stt_cfg.get("model") or "saaras:v4"),
            "tts": str(tts_cfg.get("model") or "bulbul:v4-flash"),
            "voice_clone": "sarvam-voice-clone",
            "chat": str(chat_cfg.get("model") or "sarvam-105b-conversations"),
            "prism": str(cfg.sarvam.get("prism_model") or "sarvam-prism"),
            "translate": str(cfg.sarvam.get("translate_model") or "mayura:v1"),
            "vision": "sarvam-vision",
        },
        "message": (
            "Sarvam AI API key configured."
            if sarvam_ok
            else "SARVAM_API_KEY is unset or placeholder. Set SARVAM_API_KEY in .env to enable live voice."
        ),
    }


@router.post("/v1/sarvam/translate")
async def sarvam_translate(payload: TranslateRequest, request: Request) -> dict[str, Any]:
    """Translate text across Indian languages using Sarvam Mayura / Sarvam-Translate."""
    cfg: HubConfig = request.app.state.config
    text = (payload.input if payload.input is not None else payload.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="input (or text) must be non-empty")

    injected_client = getattr(request.app.state, "sarvam_http_client", None)
    try:
        return await translate_with_sarvam(
            text=text,
            source_language_code=payload.source_language_code,
            target_language_code=payload.target_language_code,
            mode=payload.mode,
            model=payload.model,
            default_model=str(cfg.sarvam.get("translate_model") or "mayura:v1"),
            fallback_model=str(cfg.sarvam.get("translate_fallback_model") or "sarvam-translate:v1"),
            speaker_gender=payload.speaker_gender,
            enable_preprocessing=payload.enable_preprocessing,
            api_key=cfg.sarvam_api_key,
            base_url=cfg.sarvam_base_url,
            client=injected_client,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Sarvam translate failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Translation failed: {exc}") from exc


@router.post("/v1/sarvam/doc-parse")
async def sarvam_doc_parse(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form(default="en-IN"),
    output_format: str = Form(default="md"),
) -> dict[str, Any]:
    """Parse an Indian-language PDF or image using Sarvam Vision Document Intelligence."""
    cfg: HubConfig = request.app.state.config
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded document is empty")

    injected_client = getattr(request.app.state, "sarvam_http_client", None)
    try:
        return await parse_document_with_sarvam(
            raw_bytes=raw_bytes,
            filename=file.filename or "document.pdf",
            content_type=file.content_type or "application/octet-stream",
            language=language,
            output_format=output_format,
            api_key=cfg.sarvam_api_key,
            base_url=cfg.sarvam_base_url,
            poll_interval_s=float(cfg.sarvam.get("doc_parse_poll_interval_s", 1.5)),
            timeout_s=float(cfg.sarvam.get("doc_parse_timeout_s", 120.0)),
            client=injected_client,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Sarvam Vision doc-parse failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Document parse failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Sarvam Instant Voice Cloning helpers & endpoints
# ---------------------------------------------------------------------------


def _parse_bool_flag(raw: Any, *, default: bool = True) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "on", "y"):
        return True
    if s in ("0", "false", "no", "off", "n"):
        return False
    return default


def _unwrap_sarvam_data(payload: Any) -> Any:
    """Unwrap Sarvam ``{"status": "success", "data": ...}`` envelopes cleanly."""
    if isinstance(payload, dict) and isinstance(payload.get("data"), (dict, list)):
        return payload["data"]
    return payload


def _slugify_clone_name(name: str, voice_id: str) -> str:
    raw_slug = _SLUG_INVALID_RE.sub("_", (name or "").lower()).strip("_")[:32]
    vid_slug = _SLUG_INVALID_RE.sub("", (voice_id or "").lower())[:12]
    if raw_slug:
        return raw_slug
    if vid_slug:
        return vid_slug
    return "voice"


def _resolve_clone_profile_id(
    voices_dir: Path,
    *,
    name: str,
    voice_id: str,
    existing_by_voice_id: dict[str, str],
) -> str:
    if voice_id in existing_by_voice_id:
        return existing_by_voice_id[voice_id]

    base_slug = _slugify_clone_name(name, voice_id)
    candidate = f"clone_{base_slug}"
    cand_dir = voices_dir / candidate
    if not cand_dir.exists():
        return candidate

    # Check if existing dir already belongs to this voice_id
    manifest = cand_dir / "voice.yaml"
    if manifest.is_file():
        try:
            loaded = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
            params = loaded.get("params") if isinstance(loaded, dict) else {}
            existing_vid = (params or {}).get("voice_id") or (loaded.get("voice_id") if isinstance(loaded, dict) else "")
            if str(existing_vid or "").strip() == voice_id:
                return candidate
        except Exception:
            pass

    suffix = _SLUG_INVALID_RE.sub("", (voice_id or "").lower())[:8] or str(int(time.time()))[-6:]
    return f"clone_{base_slug}_{suffix}"


def _write_clone_voice_manifest(
    voices_dir: Path,
    *,
    profile_id: str,
    display_name: str,
    voice_id: str,
    language: str,
    reference_text: str = "",
    background_noise_removed: bool | None = None,
) -> Path:
    """Write ``voices/clone_<slug>/voice.yaml`` safely inside ``voices_dir``."""
    root = voices_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not profile_id.startswith("clone_"):
        raise ValueError(f"Refusing to write non-clone voice profile id: {profile_id!r}")
    target_dir = (root / profile_id).resolve()
    if target_dir.parent != root:
        raise ValueError(f"Unsafe clone profile directory path: {profile_id!r}")
    target_dir.mkdir(parents=True, exist_ok=True)

    ref_snippet = (reference_text or "").strip()
    if ref_snippet:
        desc = f"Sarvam Instant Cloned Voice ({language}). Reference: {ref_snippet[:180]}"
    else:
        desc = f"Sarvam Instant Cloned Voice ({language})."

    params: dict[str, Any] = {
        "voice_id": voice_id,
        "source": "sarvam_clone_api",
    }
    if ref_snippet:
        params["reference_text"] = ref_snippet
    if background_noise_removed is not None:
        params["background_noise_removed"] = bool(background_noise_removed)

    manifest_data: dict[str, Any] = {
        "id": profile_id,
        "display_name": display_name.strip() or profile_id,
        "engine": "sarvam_clone",
        "enabled": True,
        "language": language,
        "description": desc,
        "speed": 1.0,
        "params": params,
    }
    manifest_path = target_dir / "voice.yaml"
    manifest_path.write_text(
        yaml.safe_dump(manifest_data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return manifest_path


def _index_local_clone_profiles(voices_dir: Path) -> dict[str, str]:
    """Return ``{sarvam_voice_id: profile_id}`` for all local ``voices/clone_*`` directories."""
    mapping: dict[str, str] = {}
    if not voices_dir.is_dir():
        return mapping
    for entry in sorted(voices_dir.iterdir()):
        if not entry.is_dir() or not entry.name.startswith("clone_"):
            continue
        manifest = entry / "voice.yaml"
        if not manifest.is_file():
            continue
        try:
            loaded = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
            if not isinstance(loaded, dict):
                continue
            params = loaded.get("params") if isinstance(loaded.get("params"), dict) else {}
            vid = str(params.get("voice_id") or loaded.get("voice_id") or "").strip()
            pid = str(loaded.get("id") or entry.name).strip()
            if vid:
                mapping[vid] = pid
        except Exception:
            continue
    return mapping


async def list_sarvam_cloned_voices(
    *,
    api_key: str,
    base_url: str = "https://api.sarvam.ai",
    limit: int = 50,
    timeout_s: float = 30.0,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Fetch saved cloned voices from ``GET https://api.sarvam.ai/voices?limit=50``."""
    if is_placeholder_key(api_key):
        raise PermissionError(
            "SARVAM_API_KEY is not configured. Set SARVAM_API_KEY in .env to list Sarvam cloned voices."
        )

    url = f"{base_url.rstrip('/')}/voices"
    headers = {"api-subscription-key": api_key}
    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await http_client.get(url, headers=headers, params={"limit": limit})
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Sarvam voices list returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
        payload = resp.json()
        unwrapped = _unwrap_sarvam_data(payload)
        if isinstance(unwrapped, list):
            voices = unwrapped
            total = len(voices)
        elif isinstance(unwrapped, dict):
            raw_voices = unwrapped.get("voices")
            voices = raw_voices if isinstance(raw_voices, list) else []
            total = int(unwrapped.get("total", len(voices)))
        else:
            voices = []
            total = 0
        return {"voices": voices, "total": total}
    finally:
        if owns_client:
            await http_client.aclose()


async def create_sarvam_cloned_voice(
    *,
    raw_bytes: bytes,
    filename: str,
    name: str,
    language: str = "hi-IN",
    remove_background_noise: bool = True,
    content_type: str = "audio/wav",
    api_key: str,
    base_url: str = "https://api.sarvam.ai",
    timeout_s: float = 60.0,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Create a Sarvam saved cloned voice via ``POST https://api.sarvam.ai/voices/create``."""
    if is_placeholder_key(api_key):
        raise PermissionError(
            "SARVAM_API_KEY is not configured. Set SARVAM_API_KEY in .env to clone a voice."
        )
    if not raw_bytes:
        raise ValueError("Uploaded audio sample is empty")
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Voice name must be non-empty")

    ext = Path(filename or "sample.wav").suffix.lower()
    if ext and ext not in _ALLOWED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio extension {ext!r}. Allowed: {sorted(_ALLOWED_AUDIO_EXTENSIONS)}"
        )

    lang = normalize_language_code(language or "hi-IN")
    if lang == "unknown":
        lang = "hi-IN"

    url = f"{base_url.rstrip('/')}/voices/create"
    headers = {"api-subscription-key": api_key}
    files = {"file": (filename or "sample.wav", raw_bytes, content_type or "audio/wav")}
    form_data = {
        "name": clean_name,
        "language": lang,
        "remove_background_noise": "true" if remove_background_noise else "false",
    }

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await http_client.post(url, headers=headers, files=files, data=form_data)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Sarvam voice clone create returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
        payload = resp.json()
        unwrapped = _unwrap_sarvam_data(payload)
        if not isinstance(unwrapped, dict):
            raise RuntimeError("Unexpected Sarvam /voices/create response format")

        voice_id = str(unwrapped.get("voice_id") or unwrapped.get("id") or "").strip()
        if not voice_id:
            raise RuntimeError("Sarvam /voices/create response did not include voice_id")

        return {
            "voice_id": voice_id,
            "name": str(unwrapped.get("name") or clean_name).strip(),
            "language": normalize_language_code(str(unwrapped.get("language") or lang)),
            "reference_text": str(unwrapped.get("reference_text") or "").strip(),
            "background_noise_removed": bool(
                unwrapped.get("background_noise_removed", remove_background_noise)
            ),
        }
    finally:
        if owns_client:
            await http_client.aclose()


async def delete_sarvam_cloned_voice(
    *,
    voice_id: str,
    api_key: str,
    base_url: str = "https://api.sarvam.ai",
    timeout_s: float = 30.0,
    client: httpx.AsyncClient | None = None,
) -> None:
    """Delete a saved Sarvam cloned voice via ``DELETE https://api.sarvam.ai/voices/delete/{voice_id}``."""
    if is_placeholder_key(api_key):
        raise PermissionError(
            "SARVAM_API_KEY is not configured. Set SARVAM_API_KEY in .env to delete a Sarvam cloned voice."
        )
    vid = (voice_id or "").strip()
    if not vid:
        raise ValueError("voice_id must be non-empty")

    url = f"{base_url.rstrip('/')}/voices/delete/{vid}"
    headers = {"api-subscription-key": api_key}
    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await http_client.delete(url, headers=headers)
        if resp.status_code >= 400 and resp.status_code != 404:
            raise RuntimeError(
                f"Sarvam voice delete returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
    finally:
        if owns_client:
            await http_client.aclose()


@router.get("/v1/sarvam/voices/clones")
async def list_cloned_voices_route(request: Request, limit: int = 50) -> dict[str, Any]:
    """List Sarvam saved cloned voices alongside local ``sarvam_clone`` voice profiles."""
    cfg: HubConfig = request.app.state.config
    reg: ModuleRegistry = request.app.state.registry
    injected_client = getattr(request.app.state, "sarvam_http_client", None)

    try:
        remote = await list_sarvam_cloned_voices(
            api_key=cfg.sarvam_api_key,
            base_url=cfg.sarvam_base_url,
            limit=max(1, min(200, int(limit))),
            client=injected_client,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Listing Sarvam cloned voices failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to list cloned voices: {exc}") from exc

    local_profiles = [
        {
            **v.to_public_dict(),
            "voice_id": str(v.params.get("voice_id") or ""),
            "reference_text": str(v.params.get("reference_text") or ""),
        }
        for v in reg.voices.values()
        if v.engine == "sarvam_clone"
    ]
    return {
        "ok": True,
        "voices": remote["voices"],
        "remote_voices": remote["voices"],
        "local_profiles": local_profiles,
        "total": remote["total"],
        "active_voice": reg.active_voice_id,
    }


@router.post("/v1/sarvam/voices/clone")
async def clone_voice_route(
    request: Request,
    file: UploadFile = File(...),
    name: str = Form(...),
    language: str = Form(default="hi-IN"),
    remove_background_noise: str = Form(default="true"),
    activate: str = Form(default="true"),
) -> dict[str, Any]:
    """Upload a 10-15s audio clip to Sarvam Instant Voice Cloning, save a local voice profile, and optionally activate it."""
    cfg: HubConfig = request.app.state.config
    reg: ModuleRegistry = request.app.state.registry
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio sample is empty")

    rm_noise = _parse_bool_flag(remove_background_noise, default=True)
    should_activate = _parse_bool_flag(activate, default=True)
    injected_client = getattr(request.app.state, "sarvam_http_client", None)

    try:
        created = await create_sarvam_cloned_voice(
            raw_bytes=raw_bytes,
            filename=file.filename or "sample.wav",
            name=name,
            language=language,
            remove_background_noise=rm_noise,
            content_type=file.content_type or "audio/wav",
            api_key=cfg.sarvam_api_key,
            base_url=cfg.sarvam_base_url,
            client=injected_client,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Sarvam voice clone creation failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Voice cloning failed: {exc}") from exc

    existing_map = _index_local_clone_profiles(cfg.voices_dir)
    profile_id = _resolve_clone_profile_id(
        cfg.voices_dir,
        name=created["name"],
        voice_id=created["voice_id"],
        existing_by_voice_id=existing_map,
    )
    _write_clone_voice_manifest(
        cfg.voices_dir,
        profile_id=profile_id,
        display_name=created["name"],
        voice_id=created["voice_id"],
        language=created["language"],
        reference_text=created["reference_text"],
        background_noise_removed=created["background_noise_removed"],
    )

    voices = await reg.reload_voices()
    if should_activate and profile_id in voices:
        reg.set_active_voice(profile_id)
        if "sarvam_clone" in reg.tts_engines:
            try:
                await reg.ensure_tts_loaded("sarvam_clone")
            except Exception as exc:
                logger.warning("Unable to eagerly load sarvam_clone after clone: %s", exc)

    return {
        "ok": True,
        "voice_id": created["voice_id"],
        "profile_id": profile_id,
        "display_name": created["name"],
        "language": created["language"],
        "reference_text": created["reference_text"],
        "background_noise_removed": created["background_noise_removed"],
        "active_voice": reg.active_voice_id,
        "voices": [v.to_public_dict() for v in voices.values()],
    }


@router.post("/v1/sarvam/voices/sync")
async def sync_cloned_voices_route(request: Request, limit: int = 50) -> dict[str, Any]:
    """Fetch remote Sarvam cloned voices and ensure local ``voices/clone_<slug>/voice.yaml`` profiles exist."""
    cfg: HubConfig = request.app.state.config
    reg: ModuleRegistry = request.app.state.registry
    injected_client = getattr(request.app.state, "sarvam_http_client", None)

    try:
        remote = await list_sarvam_cloned_voices(
            api_key=cfg.sarvam_api_key,
            base_url=cfg.sarvam_base_url,
            limit=max(1, min(200, int(limit))),
            client=injected_client,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Sarvam voice sync failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Voice sync failed: {exc}") from exc

    existing_map = _index_local_clone_profiles(cfg.voices_dir)
    synced_profiles: list[str] = []
    for item in remote["voices"]:
        if not isinstance(item, dict):
            continue
        vid = str(item.get("voice_id") or item.get("id") or "").strip()
        if not vid:
            continue
        display = str(item.get("name") or item.get("display_name") or vid).strip()
        raw_lang = str(item.get("language") or item.get("language_code") or "hi-IN").strip()
        lang = normalize_language_code(raw_lang)
        if lang == "unknown":
            lang = "hi-IN"
        ref_text = str(item.get("reference_text") or "").strip()
        bg_removed = item.get("background_noise_removed")

        profile_id = _resolve_clone_profile_id(
            cfg.voices_dir,
            name=display,
            voice_id=vid,
            existing_by_voice_id=existing_map,
        )
        existing_map[vid] = profile_id
        _write_clone_voice_manifest(
            cfg.voices_dir,
            profile_id=profile_id,
            display_name=display,
            voice_id=vid,
            language=lang,
            reference_text=ref_text,
            background_noise_removed=bool(bg_removed) if bg_removed is not None else None,
        )
        synced_profiles.append(profile_id)

    voices = await reg.reload_voices()
    return {
        "ok": True,
        "synced": len(synced_profiles),
        "synced_profiles": synced_profiles,
        "total": remote["total"],
        "active_voice": reg.active_voice_id,
        "voices": [v.to_public_dict() for v in voices.values()],
    }


@router.delete("/v1/sarvam/voices/clones/{voice_id}")
async def delete_cloned_voice_route(voice_id: str, request: Request) -> dict[str, Any]:
    """Delete a Sarvam cloned voice remotely and remove matching local ``voices/clone_*`` directory."""
    cfg: HubConfig = request.app.state.config
    reg: ModuleRegistry = request.app.state.registry
    vid = (voice_id or "").strip()
    if not vid:
        raise HTTPException(status_code=400, detail="voice_id must be non-empty")

    injected_client = getattr(request.app.state, "sarvam_http_client", None)
    try:
        await delete_sarvam_cloned_voice(
            voice_id=vid,
            api_key=cfg.sarvam_api_key,
            base_url=cfg.sarvam_base_url,
            client=injected_client,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Sarvam voice delete failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Voice delete failed: {exc}") from exc

    root = cfg.voices_dir.resolve()
    deleted_profiles: list[str] = []
    if root.is_dir():
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("clone_"):
                continue
            resolved_entry = entry.resolve()
            if resolved_entry.parent != root:
                continue
            manifest = resolved_entry / "voice.yaml"
            if not manifest.is_file():
                continue
            try:
                loaded = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
                if not isinstance(loaded, dict):
                    continue
                params = loaded.get("params") if isinstance(loaded.get("params"), dict) else {}
                local_vid = str(params.get("voice_id") or loaded.get("voice_id") or "").strip()
                if local_vid == vid:
                    pid = str(loaded.get("id") or entry.name).strip()
                    shutil.rmtree(resolved_entry)
                    deleted_profiles.append(pid)
            except Exception as exc:
                logger.warning("Failed to inspect/delete clone dir %s: %s", resolved_entry, exc)

    voices = await reg.reload_voices()
    if reg.active_voice_id in deleted_profiles or reg.active_voice_id not in voices:
        if cfg.default_voice in voices:
            reg.set_active_voice(cfg.default_voice)
        elif voices:
            reg.set_active_voice(next(iter(voices)))

    return {
        "ok": True,
        "deleted_voice_id": vid,
        "deleted_profiles": deleted_profiles,
        "active_voice": reg.active_voice_id,
        "voices": [v.to_public_dict() for v in voices.values()],
    }
