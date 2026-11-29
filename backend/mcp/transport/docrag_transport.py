"""Dedicated Streamable HTTP transport for the DocRAG MCP service.

DocRAG runs as its own process (``python -m mcp_server`` inside ``docrag/``)
and is reached exclusively over MCP — the backend never imports DocRAG's
Python modules.

Differences from the generic HTTP transport:

- URL and bearer token come from configuration (``DOCRAG_MCP_URL``,
  ``DOCRAG_MCP_TOKEN``); the token is sent as ``Authorization: Bearer …`` and
  is never logged.
- A longer tool timeout, because the first query on a document builds its
  vector index.
- Connection retries with a delay, because DocRAG loads embedding models at
  startup and may not be accepting connections the instant the backend boots.
- ``required`` defaults to the ``DOCRAG_REQUIRED`` setting: when true, a
  failure to connect aborts backend startup instead of silently running
  without document tools.
"""

from __future__ import annotations

import httpx

from backend.core.config import Settings

from .streamble_http_transport import StreamableHTTPTransport

DOCRAG_SERVER_NAME = "docrag"


class DocRAGTransport(StreamableHTTPTransport):

    def __init__(
        self,
        url: str,
        token: str = "",
        *,
        required: bool = True,
        connect_timeout: float = 30.0,
        tool_timeout: float = 600.0,
        connect_retries: int = 5,
        retry_delay: float = 3.0,
        extra_headers: dict[str, str] | None = None,
    ):
        headers = dict(extra_headers or {})
        if token:
            headers["Authorization"] = f"Bearer {token}"
        super().__init__(
            DOCRAG_SERVER_NAME,
            url,
            headers,
            required=required,
            connect_timeout=connect_timeout,
            tool_timeout=tool_timeout,
        )
        self.connect_retries = max(0, connect_retries)
        self.retry_delay = max(0.0, retry_delay)
        self.authenticated = bool(token)
        # DocRAG's unauthenticated liveness endpoint (same origin as /mcp).
        self.health_url = url.rsplit("/mcp", 1)[0].rstrip("/") + "/health"
        self.probe_timeout = 3.0

    async def is_alive(self) -> bool:
        """True when DocRAG's /health answers 200 within ``probe_timeout``."""
        try:
            async with httpx.AsyncClient(timeout=self.probe_timeout, trust_env=False) as client:
                return (await client.get(self.health_url)).status_code == 200
        except Exception:  # noqa: BLE001 - any failure means "not reachable"
            return False

    @classmethod
    def from_settings(cls, settings: Settings) -> "DocRAGTransport":
        return cls(
            settings.docrag_mcp_url,
            settings.docrag_mcp_token,
            required=settings.docrag_required,
            connect_timeout=settings.mcp_connect_timeout,
            tool_timeout=settings.docrag_tool_timeout,
            connect_retries=settings.docrag_connect_retries,
            retry_delay=settings.docrag_connect_retry_delay,
        )
