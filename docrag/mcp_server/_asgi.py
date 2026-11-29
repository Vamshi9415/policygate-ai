"""ASGI app factory used by uvicorn (``mcp_server._asgi:create_app``)."""

from __future__ import annotations


def create_app():
    """Return the ASGI app: MCPRouter (auth, health, document API) around FastMCP.

    Models are pre-loaded here so the first tool call is not slowed by model
    initialisation and so ``GET /health`` reports ``models_loaded: true`` as
    soon as the server accepts connections.  (FastMCP's own lifespan runs per
    MCP session, not at process start.)
    """
    from mcp_server.server import mcp
    from mcp_server.core.config import (
        FAISS_INDEX_PATH, STORAGE_PATH, TEMP_FILES_PATH, security_config,
    )
    from mcp_server.core.models import _ensure_models_loaded
    from mcp_server.core.logging import get_logger

    logger = get_logger("server")
    logger.info(
        "server.startup",
        extra={"detail": f"storage={STORAGE_PATH} indexes={FAISS_INDEX_PATH} cache={TEMP_FILES_PATH}"},
    )
    if not security_config.auth_token:
        logger.warning(
            "server.auth_disabled - DOCRAG_MCP_TOKEN is not set; the MCP endpoint and "
            "document API accept unauthenticated requests (loopback use only)"
        )
    logger.info("server.models.loading - pre-loading embedding & reranker models")
    _ensure_models_loaded()
    logger.info("server.models.ready - all models loaded and ready")

    from mcp_server.middleware.http import MCPRouter
    return MCPRouter(mcp.streamable_http_app())
