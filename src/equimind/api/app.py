"""FastAPI application factory with structured logging, CORS, security headers, and error mapping."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from equimind import __version__
from equimind.api.deps import build_container
from equimind.api.routes import router
from equimind.config import Settings, get_settings
from equimind.exceptions import EquiMindError
from equimind.logging import configure_logging

logger = structlog.get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI instance for EquiMind."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, json_logs=cfg.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = build_container(cfg)
        app.state.container = container
        logger.info(
            "equimind_started",
            version=__version__,
            env=cfg.env,
            classifier_loaded=container.input_agent.is_ready,
            llm_provider=cfg.llm_provider,
            llm_configured=container.llm_configured,
        )
        try:
            yield
        finally:
            container.db.dispose()
            logger.info("equimind_stopped")

    app = FastAPI(
        title="EquiMind API",
        description=(
            "Production hybrid multi-agent API for interpretable, stress-aware conversational "
            "support (Input Agent -> Judge Agent -> Output Agent)."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid4())
        start = time.perf_counter()
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id, path=request.url.path)

        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        logger.info(
            "http_request",
            method=request.method,
            status_code=response.status_code,
            duration_ms=round(duration_ms, 2),
        )
        return response

    @app.exception_handler(EquiMindError)
    async def handle_domain_error(_request: Request, exc: EquiMindError) -> JSONResponse:
        logger.warning(
            "domain_error", code=exc.code, status_code=exc.status_code, detail=exc.message
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    app.include_router(router)
    return app
