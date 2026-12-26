"""FastAPI application factory and Uvicorn entrypoint for Titli (तितली) — Sarvam AI Pan-Indian Voice Hub."""

from __future__ import annotations

import argparse
import hmac
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import HubConfig, load_hub_config
from .registry import ModuleRegistry
from .routes_openai import router as openai_router
from .routes_sarvam import router as sarvam_router
from .routes_ws import router as ws_router

logger = logging.getLogger("hermes_sarvam")


def create_app(
    config: HubConfig | None = None,
    *,
    registry: ModuleRegistry | None = None,
    skip_startup_load: bool = False,
) -> FastAPI:
    """Create and wire the Titli (तितली) — Sarvam AI Pan-Indian Voice Hub FastAPI application."""
    cfg = config or load_hub_config()
    reg = registry or ModuleRegistry(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.config = cfg
        app.state.registry = reg
        if not skip_startup_load:
            await reg.startup()
        try:
            yield
        finally:
            if not skip_startup_load:
                await reg.shutdown()

    app = FastAPI(
        title="Titli (तितली) — Sarvam AI Pan-Indian Voice Hub",
        version="0.1.0",
        description="Titli (तितली): Zero-GPU Sarvam AI Pan-Indian multilingual Voice Hub & desktop agent orchestrator.",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.registry = reg

    # Optional Bearer API key guard (registered BEFORE CORSMiddleware so CORS stays outermost
    # and attaches Access-Control-Allow-Origin headers to 401 responses as well).
    expected_key = cfg.effective_hub_api_key
    if expected_key:

        @app.middleware("http")
        async def _auth_middleware(request: Request, call_next):
            if request.url.path == "/health" or request.method == "OPTIONS":
                return await call_next(request)
            auth = request.headers.get("authorization") or ""
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if not token or not hmac.compare_digest(token, expected_key):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
            return await call_next(request)

    origins = list(cfg.server.get("cors_origins") or ["http://127.0.0.1:5175", "http://localhost:5175"])
    allow_creds = "*" not in origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_creds,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Audio-Sample-Rate", "X-Voice-Id", "X-Voice-Engine"],
    )

    app.include_router(openai_router)
    app.include_router(sarvam_router)
    app.include_router(ws_router)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Titli (तितली) — Sarvam AI Pan-Indian Voice Hub server.")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--host", default=None, help="Bind host override")
    parser.add_argument("--port", type=int, default=None, help="Bind port override")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    cfg = load_hub_config(Path(args.config) if args.config else None)
    host = args.host or str(cfg.server.get("host") or "127.0.0.1")
    port = args.port or int(cfg.server.get("port") or 8085)

    import uvicorn

    app = create_app(cfg)
    uvicorn.run(app, host=host, port=port, log_level=args.log_level)


if __name__ == "__main__":
    main()
