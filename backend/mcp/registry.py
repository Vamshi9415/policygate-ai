"""ToolRegistry — discovers tools from every connected MCP server and routes calls.

Naming
------
Tools used to be stored as ``tools[tool.name] = tool`` and discovery raised
``ValueError`` on the first duplicate, so two providers exposing the same tool
name took the whole application down at startup.  Every tool now has:

* a **qualified name** ``<server>.<tool>`` that is always unique, and
* an **exposed name** — the single canonical name given to the LLM and to the
  policy engine.

The exposed name is the bare tool name for *legacy* providers (so existing
policy rules such as ``delete_record`` keep matching), and the qualified name
for *namespaced* providers (DocRAG: ``docrag.retrieve_chunks``).  If two
legacy providers ever collide on a bare name, both fall back to their
qualified names instead of crashing.  Lookups accept the exposed name, the
qualified name, or an unambiguous bare name, but always resolve to the same
canonical tool — so a policy rule cannot be side-stepped by calling a tool
through an alias.

Trusted context
---------------
Some server parameters must come from the authenticated request, not from the
model (``tenant_id`` on every DocRAG document tool).  Those parameters are
removed from the schema shown to the LLM and bound by ``bind_context()`` from
the request context; anything the model supplies under those names is
discarded.

Routing
-------
A tool records its server *name*, and the live session is looked up at call
time, so a provider that reconnected is used transparently.  A call that fails
because the connection dropped triggers one reconnect + retry.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Any

import anyio
import httpx
from mcp.shared.exceptions import McpError

from .manager import MCPManager
from .models import RegisteredTool

logger = logging.getLogger(__name__)

# Parameter names that are always server-controlled.
TRUSTED_CONTEXT_PARAMS = frozenset({"tenant_id"})

# Providers whose tools are always exposed under their qualified name.
DEFAULT_NAMESPACED_SERVERS = frozenset({"docrag", "memory", "insights"})

_CONNECTION_ERRORS: tuple[type[BaseException], ...] = (
    anyio.ClosedResourceError,
    anyio.BrokenResourceError,
    anyio.EndOfStream,
    httpx.TransportError,
    ConnectionError,
)


# While a tool call is in flight, providers that have a liveness probe are
# probed this often; after this many consecutive failed probes the call is
# abandoned.  Without this, a call to a provider that died waits for its full
# read timeout (minutes), because the MCP SDK does not fail pending requests
# when the underlying HTTP POST fails.
WATCHDOG_INTERVAL_SECONDS = 5.0
WATCHDOG_MAX_MISSES = 2


class ToolUnavailableError(RuntimeError):
    """The tool exists but its MCP provider is not currently reachable."""


class _ProviderDown(Exception):
    """Internal: the provider stopped answering its liveness probe mid-call."""


def _is_stale_session(exc: BaseException) -> bool:
    """The server no longer knows our session (it restarted): reconnect + retry."""
    return isinstance(exc, McpError) and "session terminated" in str(exc).lower()


class ToolRegistry:
    def __init__(
        self,
        manager: MCPManager,
        namespaced_servers: frozenset[str] | set[str] | None = None,
        default_timeout: float | None = 120.0,
    ):
        self.manager = manager
        self.namespaced_servers = frozenset(
            DEFAULT_NAMESPACED_SERVERS if namespaced_servers is None else namespaced_servers
        )
        self.default_timeout = default_timeout
        self._tools: dict[str, RegisteredTool] = {}       # exposed name -> tool
        self._aliases: dict[str, str] = {}                # alias -> exposed name
        self.failed_discovery: dict[str, str] = {}

    # ---------------------------
    # Discovery
    # ---------------------------

    @staticmethod
    def _split_schema(schema: dict[str, Any] | None) -> tuple[dict[str, Any], frozenset[str]]:
        """Return ``(llm_schema, trusted_params)`` for a server input schema."""
        schema = dict(schema or {"type": "object", "properties": {}})
        props = schema.get("properties")
        if not isinstance(props, dict):
            return schema, frozenset()

        trusted = frozenset(name for name in props if name in TRUSTED_CONTEXT_PARAMS)
        if not trusted:
            return schema, trusted

        schema["properties"] = {k: v for k, v in props.items() if k not in trusted}
        if isinstance(schema.get("required"), list):
            schema["required"] = [r for r in schema["required"] if r not in trusted]
        return schema, trusted

    async def discover(self) -> None:
        logger.info("Starting MCP tool discovery.")
        self.failed_discovery = {}

        discovered: list[tuple[str, Any]] = []
        for server_name, session in self.manager.sessions().items():
            try:
                response = await session.list_tools()
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Failed to discover tools from server '%s': %s",
                    server_name, type(exc).__name__,
                )
                self.failed_discovery[server_name] = f"{type(exc).__name__}"
                continue
            logger.info("Server '%s' exposes %d tool(s).", server_name, len(response.tools))
            discovered.extend((server_name, tool) for tool in response.tools)

        # Bare names claimed by more than one legacy (un-namespaced) provider.
        bare_counts: dict[str, int] = {}
        for server_name, tool in discovered:
            if server_name not in self.namespaced_servers:
                bare_counts[tool.name] = bare_counts.get(tool.name, 0) + 1

        tools: dict[str, RegisteredTool] = {}
        bare_owners: dict[str, list[str]] = {}

        for server_name, tool in discovered:
            qualified = f"{server_name}.{tool.name}"
            namespaced = server_name in self.namespaced_servers or bare_counts.get(tool.name, 0) > 1
            exposed = qualified if namespaced else tool.name

            if exposed in tools:
                # Same server listing a tool twice, or a pathological clash
                # with another server's qualified name.  Keep the first.
                logger.error("Ignoring duplicate tool '%s' from server '%s'.", exposed, server_name)
                continue
            if bare_counts.get(tool.name, 0) > 1:
                logger.warning(
                    "Tool name '%s' is exposed by multiple servers; using qualified name '%s'.",
                    tool.name, qualified,
                )

            llm_schema, trusted = self._split_schema(tool.inputSchema)
            description = tool.description or ""
            if namespaced:
                description = f"[{server_name}] {description}".strip()

            tools[exposed] = RegisteredTool(
                name=exposed,
                description=description,
                input_schema=llm_schema,
                server_name=server_name,
                remote_name=tool.name,
                qualified_name=qualified,
                trusted_params=trusted,
                read_only=self._infer_read_only(tool),
            )
            bare_owners.setdefault(tool.name, []).append(exposed)

        aliases: dict[str, str] = {}
        for exposed, tool in tools.items():
            aliases.setdefault(tool.qualified_name, exposed)
        for bare, owners in bare_owners.items():
            if len(owners) == 1 and bare not in tools:
                aliases.setdefault(bare, owners[0])

        self._tools = tools
        self._aliases = aliases

        logger.info("Discovered %d total tool(s).", len(self._tools))
        if self.failed_discovery:
            logger.warning("Tool discovery failures: %s", self.failed_discovery)
        if not self._tools:
            logger.warning("Tool discovery completed, but no tools were registered.")

    # ---------------------------
    # Queries
    # ---------------------------

    def list(self) -> list[RegisteredTool]:
        return list(self._tools.values())

    def resolve(self, tool_name: str) -> RegisteredTool:
        """Return the canonical tool for an exposed name or alias."""
        tool = self._tools.get(tool_name)
        if tool is None:
            exposed = self._aliases.get(tool_name)
            tool = self._tools.get(exposed) if exposed else None
        if tool is None:
            raise KeyError(f"{tool_name} not found")
        return tool

    # Name prefixes that conventionally mean "no side effects".  Only used when
    # the server does not say (MCP ``annotations.readOnlyHint``); when unsure
    # the answer is False, the safe direction: a write that is wrongly treated
    # as read-only could run concurrently with other writes.
    _READ_ONLY_PREFIXES = ("get_", "list_", "read_", "retrieve_", "search_", "find_",
                           "query_", "describe_", "extract_", "fetch_", "resolve-", "get-")

    @classmethod
    def _infer_read_only(cls, tool) -> bool:
        annotations = getattr(tool, "annotations", None)
        hint = getattr(annotations, "readOnlyHint", None) if annotations is not None else None
        if isinstance(hint, bool):
            return hint
        return str(getattr(tool, "name", "")).lower().startswith(cls._READ_ONLY_PREFIXES)

    def aliases(self) -> dict[str, str]:
        """Alias (e.g. qualified ``server.tool``) -> canonical exposed name."""
        return dict(self._aliases)

    def exists(self, tool_name: str) -> bool:
        try:
            self.resolve(tool_name)
            return True
        except KeyError:
            return False

    def get(self, tool_name: str) -> RegisteredTool:
        return self.resolve(tool_name)

    # ---------------------------
    # Trusted context
    # ---------------------------

    def bind_context(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None,
        context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Return *arguments* with server-controlled parameters set from *context*.

        Values the model supplied for trusted parameters are dropped; if the
        context has no value for one, the parameter is omitted and the
        server's own default applies.
        """
        tool = self.resolve(tool_name)
        bound = dict(arguments or {})
        for param in tool.trusted_params:
            bound.pop(param, None)
            value = (context or {}).get(param)
            if value is not None:
                bound[param] = value
        return bound

    # ---------------------------
    # Execution
    # ---------------------------

    def _timeout_for(self, server_name: str) -> float | None:
        transport = self.manager.transports.get(server_name)
        return getattr(transport, "tool_timeout", None) or self.default_timeout

    async def _session_for(self, tool: RegisteredTool, *, allow_reconnect: bool):
        transport = self.manager.transports.get(tool.server_name)
        if transport is None:
            raise ToolUnavailableError(f"MCP provider '{tool.server_name}' is not registered")

        # Pre-flight: never send a request to a server that is not answering.
        if await transport.is_alive() is False:
            self.manager.failed_transports[tool.server_name] = "not reachable"
            raise ToolUnavailableError(
                f"MCP provider '{tool.server_name}' is currently unavailable"
            )

        if transport.connected:
            return transport.session
        if allow_reconnect and await self.manager.reconnect(tool.server_name):
            return self.manager.transports[tool.server_name].session
        raise ToolUnavailableError(
            f"MCP provider '{tool.server_name}' is currently unavailable"
        )

    async def execute(self, tool_name: str, arguments: dict[str, Any]):
        tool = self.resolve(tool_name)
        timeout = self._timeout_for(tool.server_name)
        read_timeout = timedelta(seconds=timeout) if timeout else None

        logger.info("Executing tool=%s server=%s", tool.name, tool.server_name)

        for attempt in (1, 2):
            session = await self._session_for(tool, allow_reconnect=True)
            try:
                return await self._call_with_watchdog(tool, session, arguments, read_timeout)
            except Exception as exc:  # noqa: BLE001 - classified just below
                if not (
                    isinstance(exc, _CONNECTION_ERRORS + (_ProviderDown,))
                    or _is_stale_session(exc)
                ):
                    raise
                logger.warning(
                    "Connection to MCP provider '%s' failed during %s (%s).",
                    tool.server_name, tool.name, type(exc).__name__,
                )
                if isinstance(exc, _ProviderDown):
                    # The server is not answering at all: fail now rather than
                    # spending the connect timeout on a reconnect attempt.
                    self.manager.failed_transports[tool.server_name] = "not reachable"
                    raise ToolUnavailableError(
                        f"MCP provider '{tool.server_name}' stopped responding"
                    ) from exc
                if attempt == 2 or not await self.manager.reconnect(tool.server_name):
                    raise ToolUnavailableError(
                        f"MCP provider '{tool.server_name}' is currently unavailable"
                    ) from exc

        raise ToolUnavailableError(f"MCP provider '{tool.server_name}' is currently unavailable")

    async def _call_with_watchdog(self, tool: RegisteredTool, session, arguments, read_timeout):
        """Run the tool call, abandoning it if the provider stops answering."""
        transport = self.manager.transports[tool.server_name]
        call = asyncio.ensure_future(
            session.call_tool(tool.remote_name, arguments, read_timeout_seconds=read_timeout)
        )
        misses = 0
        try:
            while True:
                done, _ = await asyncio.wait({call}, timeout=WATCHDOG_INTERVAL_SECONDS)
                if done:
                    return call.result()
                alive = await transport.is_alive()
                if alive is None:            # no probe for this provider: just wait
                    return await call
                misses = 0 if alive else misses + 1
                if misses >= WATCHDOG_MAX_MISSES:
                    raise _ProviderDown(tool.server_name)
        finally:
            if not call.done():
                call.cancel()
                try:
                    await call
                except BaseException:  # noqa: BLE001 - cancelled / already failing
                    pass

    # ---------------------------
    # Refresh
    # ---------------------------

    async def refresh(self) -> None:
        logger.info("Refreshing tool registry.")
        await self.discover()

    # ---------------------------
    # Statistics
    # ---------------------------

    @property
    def count(self) -> int:
        return len(self._tools)

    def grouped(self) -> dict[str, list[RegisteredTool]]:
        grouped: dict[str, list[RegisteredTool]] = {}
        for tool in self._tools.values():
            grouped.setdefault(tool.server_name, []).append(tool)
        return grouped
