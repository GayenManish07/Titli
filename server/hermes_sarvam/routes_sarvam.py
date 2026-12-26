"""Sarvam AI utility endpoints: Translation (Mayura / Sarvam-Translate),
Document Intelligence (Sarvam Vision /doc-ai/v1/job/parse), and Key Status.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from .config import HubConfig, is_placeholder_key, normalize_language_code

logger = logging.getLogger(__name__)
router = APIRouter()

_ALLOWED_DOC_EXTENSIONS = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".webp", ".zip"})
_TERMINAL_OK_STATES = frozenset({"completed", "succeeded", "done", "partially_completed", "success"})
_TERMINAL_ERR_STATES = frozenset({"failed", "error", "cancelled", "canceled"})


class TranslateRequest(BaseModel):
    input: str | None = None
    text: str | None = None
    source_language_code: str = "auto"
    target_language_code: str = "hi-IN"
    mode: str = "modern-colloquial"
    model: str | None = None
    speaker_gender: str | None = None
    enable_preprocessing: bool = True


def _extract_parsed_content(data: dict[str, Any]) -> tuple[str, list[Any]]:
    """Normalize text/markdown and page list from Sarvam Vision results payloads."""
    pages = data.get("pages") if isinstance(data.get("pages"), list) else []
    for key in ("content", "markdown", "text", "extracted_text"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), pages

    results = data.get("results")
    if isinstance(results, dict):
        for key in ("content", "markdown", "text"):
            val = results.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip(), pages
        if isinstance(results.get("pages"), list):
            pages = results["pages"]
    elif isinstance(results, list) and not pages:
        pages = results

    chunks: list[str] = []
    for item in pages:
        if isinstance(item, str) and item.strip():
            chunks.append(item.strip())
        elif isinstance(item, dict):
            for key in ("markdown", "content", "text"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    chunks.append(val.strip())
                    break
    return "\n\n".join(chunks).strip(), pages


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
        status_url = str(submit_json.get("status_url") or f"{base}/doc-ai/v1/job/{job_id}/status")
        results_url = str(submit_json.get("results_url") or f"{base}/doc-ai/v1/job/{job_id}/results")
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
                results_url = str(st_json["results_url"])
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
            "chat": str(chat_cfg.get("model") or "sarvam-105b"),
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
