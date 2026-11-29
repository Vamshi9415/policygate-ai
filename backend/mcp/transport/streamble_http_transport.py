"""Streamable HTTP MCP transport.

Uses the MCP Python SDK **v1** client API (``streamablehttp_client``), which is
why ``backend/requirements.txt`` pins ``mcp>=1.26.0,<2.0.0``.
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from urllib.parse import urlsplit

from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from .base import MCPTransport


class StreamableHTTPTransport(MCPTransport):

    def __init__(
        self,
        name: str,
        url: str,
        headers: dict | None = None,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.url = url
        self.headers = dict(headers or {})

    def describe(self) -> str:
        # Host only: URLs may carry tokens in the query, headers carry secrets.
        parts = urlsplit(self.url)
        return f"streamable-http {parts.scheme}://{parts.netloc}{parts.path}"

    async def _open(self, stack: AsyncExitStack) -> ClientSession:
        read_stream, write_stream, _ = await stack.enter_async_context(
            streamablehttp_client(
                self.url,
                headers=self.headers,
                timeout=self.connect_timeout,
                sse_read_timeout=max(self.tool_timeout or 300.0, 300.0),
            )
        )
        return await stack.enter_async_context(ClientSession(read_stream, write_stream))
