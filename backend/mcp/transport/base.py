"""Base class for MCP client transports.

Lifecycle model
---------------
Each transport owns one background **owner task** that enters the MCP client
context managers, initialises the session, then parks until told to stop, and
finally exits those context managers *in the same task that entered them*.

That last point is the reason for this design.  The MCP SDK's clients are
built on anyio task groups and cancel scopes, which must be exited by the task
that entered them.  The previous implementation entered everything into one
shared ``AsyncExitStack`` during application startup; that works for a single
connect/disconnect pair, but makes it impossible to reconnect one provider
later from a request handler (a different task) without corrupting the cancel
scopes, and a half-failed connect left dangling contexts on the shared stack.

With an owner task per transport, ``connect()`` / ``disconnect()`` /
``reconnect()`` can be called safely from any task, and one provider failing
never affects another.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from contextlib import AsyncExitStack

from mcp.client.session import ClientSession

logger = logging.getLogger(__name__)


class MCPTransport(ABC):
    """Base interface for all MCP transports."""

    def __init__(
        self,
        name: str,
        *,
        required: bool = False,
        connect_timeout: float = 30.0,
        tool_timeout: float | None = None,
    ):
        self.name = name
        self.required = required
        self.connect_timeout = connect_timeout
        self.tool_timeout = tool_timeout
        self.session: ClientSession | None = None

        self._task: asyncio.Task | None = None
        self._stop: asyncio.Event | None = None
        self._lock: asyncio.Lock | None = None

    # ------------------------------------------------------------------
    # Subclass hook
    # ------------------------------------------------------------------

    @abstractmethod
    async def _open(self, stack: AsyncExitStack) -> ClientSession:
        """Enter the transport's contexts on *stack* and return an un-initialised
        ``ClientSession`` (also entered on *stack*)."""

    def describe(self) -> str:
        """Safe-to-log description (never includes credentials)."""
        return self.__class__.__name__

    async def is_alive(self) -> bool | None:
        """Out-of-band liveness probe of the remote server.

        ``None`` means "this transport has no probe" (callers then rely on the
        session state alone).  Transports for network providers override this:
        an MCP session object can outlive the server it was connected to, and
        a request sent on such a session waits for its full read timeout.
        """
        return None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self.session is not None and self._task is not None and not self._task.done()

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def _run(self, ready: asyncio.Future, stop: asyncio.Event) -> None:
        try:
            async with AsyncExitStack() as stack:
                session = await self._open(stack)
                await session.initialize()
                self.session = session
                if not ready.done():
                    ready.set_result(None)
                await stop.wait()
        except asyncio.CancelledError:
            if not ready.done():
                ready.cancel()
            raise
        except BaseException as exc:  # noqa: BLE001 - reported via `ready`
            if not ready.done():
                ready.set_exception(exc)
            else:
                logger.warning(
                    "MCP transport '%s' terminated: %s", self.name, type(exc).__name__
                )
        finally:
            self.session = None

    async def connect(self, stack: AsyncExitStack | None = None) -> ClientSession:
        """Open the session.  ``stack`` is accepted for backwards compatibility
        and ignored — each transport manages its own contexts."""
        async with self._get_lock():
            if self.connected:
                return self.session  # type: ignore[return-value]
            await self._stop_owner()

            loop = asyncio.get_running_loop()
            ready: asyncio.Future = loop.create_future()
            self._stop = asyncio.Event()
            self._task = asyncio.create_task(
                self._run(ready, self._stop), name=f"mcp-transport-{self.name}"
            )
            try:
                await asyncio.wait_for(asyncio.shield(ready), timeout=self.connect_timeout)
            except asyncio.TimeoutError:
                await self._stop_owner(cancel=True)
                raise TimeoutError(
                    f"timed out after {self.connect_timeout:.0f}s connecting to '{self.name}'"
                ) from None
            except BaseException:
                await self._stop_owner(cancel=True)
                raise
            return self.session  # type: ignore[return-value]

    async def disconnect(self) -> None:
        async with self._get_lock():
            await self._stop_owner()

    async def reconnect(self) -> ClientSession:
        await self.disconnect()
        return await self.connect()

    async def _stop_owner(self, cancel: bool = False) -> None:
        task, stop = self._task, self._stop
        self._task, self._stop = None, None
        self.session = None
        if task is None:
            return
        if stop is not None:
            stop.set()
        if cancel and not task.done():
            task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=10)
        except asyncio.TimeoutError:
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001
                pass
        except BaseException:  # noqa: BLE001 - owner already logged/reported
            pass

    # ------------------------------------------------------------------
    # Convenience pass-throughs (kept from the original interface)
    # ------------------------------------------------------------------

    async def list_tools(self):
        return await self.session.list_tools()

    async def call_tool(self, tool_name: str, args: dict):
        return await self.session.call_tool(tool_name, args)
