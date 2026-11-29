"""FastMCP server instance, lifespan management, and tool / resource registration.

This module is the single source of the ``mcp`` object that every tool
and resource module imports.  The heavy tool/resource registration happens
via the bottom-of-file imports that are executed once when the package is
first loaded.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from mcp_server.core.config import security_config, server_config
from mcp_server.core.logging import setup_logging, get_logger

# ── Logging bootstrap ─────────────────────────────────────────────
setup_logging()
logger = get_logger("server")


# ── Lifespan (startup / shutdown) ─────────────────────────────────

@asynccontextmanager
async def _lifespan(server: FastMCP):
    """MCP session startup and teardown.

    NOTE: With streamable-http transport, this runs **per session** (not
    once per process).  We must NOT clear caches or close the shared
    httpx client here — those are process-level resources shared across
    all sessions.  The TTL already handles cache expiry.
    """
    logger.info("session.start — MCP session opened")

    # ── Eagerly load embedding + reranker models (idempotent) ─────
    import asyncio
    loop = asyncio.get_running_loop()
    from mcp_server.core.models import _ensure_models_loaded
    await loop.run_in_executor(None, _ensure_models_loaded)

    yield
    # Session closed — nothing to clean up.
    # Document and retriever caches are kept alive across sessions so the
    # next query on the same document is instant.
    logger.info("session.end — MCP session closed (caches preserved)")


def _transport_security() -> TransportSecuritySettings:
    """DNS-rebinding protection for the MCP endpoint.

    Loopback Host headers are always accepted; additional names (a container
    service name, a reverse-proxy hostname) are added via DOCRAG_ALLOWED_HOSTS.
    """
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*", "127.0.0.1", "localhost", "[::1]"]
    origins = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]
    for name in security_config.allowed_hosts:
        hosts.extend([name, f"{name}:*"] if ":" not in name else [name])
        origins.extend([f"http://{name}", f"https://{name}", f"http://{name}:*", f"https://{name}:*"])
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=origins,
    )


# ── FastMCP instance (default host/port; overridden by create_server) ──

mcp = FastMCP(
    "RAG Document Server",
    instructions=(
        "Deterministic document-processing tools (no LLM inside). Supports PDF, "
        "DOCX, PPTX, XLSX, CSV, TXT, HTML, and images (OCR). Documents are "
        "addressed by the document ID (doc_…) returned at upload. Use "
        "'list_documents' to find a document ID, 'retrieve_chunks' to answer a "
        "question about a document, 'process_document' to read a whole "
        "document, 'query_spreadsheet' for precise XLSX/CSV lookups, and the "
        "'extract_*' tools for format-specific extraction."
    ),
    host=server_config.host,
    port=server_config.port,
    lifespan=_lifespan,
    transport_security=_transport_security(),
)


def create_server(host: str = "127.0.0.1", port: int = 8001) -> FastMCP:
    """Return the singleton ``mcp`` instance with overridden host/port.

    FastMCP stores host/port on ``mcp.settings``.  We mutate them here
    so the CLI ``--host`` / ``--port`` flags take effect.
    """
    mcp.settings.host = host
    mcp.settings.port = port
    return mcp


# ── Register tools and resources via side-effect imports ──────────
# Each module uses ``@mcp.tool()`` / ``@mcp.resource()`` decorators.

import mcp_server.tools.query      # noqa: F401, E402
import mcp_server.tools.extract    # noqa: F401, E402
import mcp_server.tools.utility    # noqa: F401, E402
import mcp_server.resources        # noqa: F401, E402
