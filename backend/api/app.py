# backend/api/app.py
"""FastAPI application for the Guarded AI Agent platform (policy admin + chat + documents)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Imported first: loads the project-root .env before anything reads the environment.
from backend.core.config import get_settings

from backend.api import dependencies
from backend.api.auth import log_auth_mode, require_principal
from backend.api.dependencies import get_mcp_manager, get_policy_store, get_tool_registry
from backend.api.exceptions import register_exception_handlers
from backend.api.routers.approvals import router as approvals_router
from backend.api.routers.budgets import router as budgets_router
from backend.api.routers.chat import router as chat_router
from backend.api.routers.documents import router as documents_router
from backend.api.routers.logs import router as logs_router
from backend.api.routers.rules import router as rules_router
from backend.api.routers.tools import router as tools_router
from backend.api.schemas import HealthResponse

from backend.observability.tracing import configure_tracing, shutdown_tracing
logger = logging.getLogger(__name__)

APP_VERSION = "0.2.0"


def _configure_logging() -> None:
    """Give the application's own loggers a handler (uvicorn only sets up its own).

    HTTP client libraries log full request URLs at INFO; document upload URLs
    carry the tenant and file name as query parameters, so those loggers are
    held at WARNING.
    """
    import os

    level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    backend_logger = logging.getLogger("backend")
    if not backend_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s"))
        backend_logger.addHandler(handler)
    backend_logger.setLevel(level)
    for noisy in ("httpx", "httpcore", "mcp", "pymongo"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


_configure_logging()

_DEFAULT_CORS_ORIGINS = [
    "https://lively-pebble-0a440c100.7.azurestaticapps.net",
    "https://guarded-ai-agent-mcp.vercel.app",
    "https://guarded-ai-agent-mcp.onrender.com",
    "http://localhost:4173",
    "http://localhost:4174",
    "http://localhost:5173",
    "http://localhost:8000",
    "http://127.0.0.1:4173",
    "http://127.0.0.1:4174",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:8000",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manages startup and shutdown of long-lived backend resources.

    Startup: verify persistence, connect every MCP provider (local-crud,
    optional Context7, DocRAG), discover tools, seed default policies.  A
    failure of the database or of a *required* provider aborts startup with a
    clear error instead of serving a half-working application.

    Shutdown: disconnect MCP providers, close the LLM, HTTP and DB clients.
    """
    logger.info("Guarded AI Agent backend starting up (version %s).", APP_VERSION)
    log_auth_mode()
    configure_tracing()   # no-op unless OTEL_TRACING_ENABLED=true
    try:
        await dependencies.startup()
    except Exception as exc:
        logger.error("Startup failed: %s", str(exc).splitlines()[0][:300] or type(exc).__name__)
        await dependencies.shutdown()
        raise
    yield
    logger.info("Guarded AI Agent backend shutting down.")
    try:
        await dependencies.shutdown()
    finally:
        shutdown_tracing()   # flush buffered spans even if shutdown failed


def create_app() -> FastAPI:
    """Builds and returns the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="Guarded AI Agent API",
        version=APP_VERSION,
        description=(
            "API for the guarded agent: chat, document upload and retrieval, "
            "policy rules, approvals, budgets, and audit logs."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[*_DEFAULT_CORS_ORIGINS, *settings.cors_extra_origins],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    # ------------------------------------------------------------------
    # Built-in endpoints (unauthenticated: liveness / readiness only)
    # ------------------------------------------------------------------

    @app.get("/", tags=["Meta"])
    async def root() -> dict[str, str]:
        return {
            "name": "Guarded AI Agent API",
            "docs": "/docs",
            "health": "/health",
        }

    async def _health(store) -> HealthResponse:
        manager = get_mcp_manager() if get_mcp_manager.cache_info().currsize else None
        registry = get_tool_registry() if get_tool_registry.cache_info().currsize else None
        # Live check: providers with a liveness probe (DocRAG) are actually
        # probed, so a dead provider is reported even if its session lingers.
        providers = await manager.health() if manager is not None else {}
        degraded = any(not ok for ok in providers.values())
        return HealthResponse(
            status="degraded" if degraded else "ok",
            rules=len(await store.list_rules()),
            pending_approvals=len(await store.list_pending_approvals()),
            version=APP_VERSION,
            storage_backend="mongo",
            storage_ready=True,
            mcp_providers=providers,
            tools=registry.count if registry is not None else 0,
            auth_required=not settings.auth_disabled,
        )

    @app.get("/api/health", response_model=HealthResponse, tags=["Meta"])
    async def health(store=Depends(get_policy_store)) -> HealthResponse:
        return await _health(store)

    @app.get("/health", response_model=HealthResponse, tags=["Meta"])
    async def legacy_health(store=Depends(get_policy_store)) -> HealthResponse:
        return await _health(store)

    # ------------------------------------------------------------------
    # Routers — every one requires an authenticated principal
    # ------------------------------------------------------------------

    protected = [Depends(require_principal)]
    for router in (
        rules_router,
        approvals_router,
        budgets_router,
        logs_router,
        chat_router,
        tools_router,
        documents_router,
    ):
        app.include_router(router, prefix="/api", dependencies=protected)

    return app


app = create_app()
