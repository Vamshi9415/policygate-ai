from __future__ import annotations

from contextlib import AsyncExitStack

from mcp.client.session import ClientSession
from mcp.client.stdio import get_default_environment, stdio_client, StdioServerParameters

from .base import MCPTransport


class StdioTransport(MCPTransport):
    """MCP over a child process's stdin/stdout."""

    def __init__(self, name, command, args, env: dict[str, str] | None = None, **kwargs):
        super().__init__(name, **kwargs)
        self.command = command
        self.args = args
        # Extra environment for the child.  The MCP SDK passes only a minimal
        # safe environment (PATH, HOME, ...) to stdio servers by default, so
        # anything a server needs (e.g. MongoDB settings) must be listed here.
        self.env = env or {}

    def describe(self) -> str:
        return "stdio subprocess"

    async def _open(self, stack: AsyncExitStack) -> ClientSession:
        env = {**get_default_environment(), **self.env} if self.env else None
        params = StdioServerParameters(command=self.command, args=self.args, env=env)
        read, write = await stack.enter_async_context(stdio_client(params))
        return await stack.enter_async_context(ClientSession(read, write))
