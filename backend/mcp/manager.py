"""MCPManager — owns the set of MCP client transports and their lifecycle."""

from __future__ import annotations

import asyncio
import logging

from .transport.base import MCPTransport

logger = logging.getLogger(__name__)

try:  # Python >= 3.11
    _ExceptionGroup = BaseExceptionGroup  # type: ignore[name-defined]
except NameError:  # Python 3.10: anyio ships the backport
    from exceptiongroup import BaseExceptionGroup as _ExceptionGroup


class MCPConnectionError(RuntimeError):
    """Raised at startup when a *required* MCP provider cannot be reached."""


def _describe_error(exc: BaseException) -> str:
    """Short, secret-free description of a connection failure.

    anyio wraps failures from the MCP client's task group in an
    ExceptionGroup; unwrap to the first real cause so the message is useful.
    """
    seen = 0
    while isinstance(exc, _ExceptionGroup) and exc.exceptions and seen < 5:
        exc = exc.exceptions[0]
        seen += 1
    text = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


class MCPManager:
    def __init__(self):
        self.transports: dict[str, MCPTransport] = {}
        self.failed_transports: dict[str, str] = {}

    def register(self, transport: MCPTransport) -> None:
        """Register a transport.  Each name may be registered exactly once.

        Previously a second registration silently replaced the first (the
        registry is a dict keyed by name), which hid a duplicate-registration
        bug.  It is now an error.
        """
        if transport.name in self.transports:
            raise ValueError(f"MCP transport '{transport.name}' is already registered")
        self.transports[transport.name] = transport
        logger.debug("Registered MCP transport: %s (%s)", transport.name, transport.describe())

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    async def _connect_one(self, transport: MCPTransport) -> None:
        retries = int(getattr(transport, "connect_retries", 0))
        delay = float(getattr(transport, "retry_delay", 0.0))
        last: BaseException | None = None

        for attempt in range(retries + 1):
            try:
                await transport.connect()
                self.failed_transports.pop(transport.name, None)
                logger.info("Connected MCP transport: %s (%s)", transport.name, transport.describe())
                return
            except Exception as exc:  # noqa: BLE001
                last = exc
                if attempt < retries:
                    logger.warning(
                        "MCP transport '%s' not reachable (attempt %d/%d): %s - retrying in %.0fs",
                        transport.name, attempt + 1, retries + 1, _describe_error(exc), delay,
                    )
                    await asyncio.sleep(delay)

        assert last is not None
        self.failed_transports[transport.name] = _describe_error(last)
        raise last

    async def connect_all(self) -> None:
        logger.info("Connecting %d MCP transport(s).", len(self.transports))
        self.failed_transports = {}

        for name, transport in self.transports.items():
            try:
                await self._connect_one(transport)
            except Exception as exc:  # noqa: BLE001
                # Deliberately not logger.exception: tracebacks from HTTP
                # clients can include request headers.
                logger.error("Failed to connect MCP transport '%s': %s", name, _describe_error(exc))

        connected = self.sessions()
        logger.info(
            "MCP connection sequence finished. connected=%d failed=%d",
            len(connected), len(self.failed_transports),
        )

        required_failed = {
            name: reason
            for name, reason in self.failed_transports.items()
            if self.transports[name].required
        }
        if required_failed:
            await self.disconnect_all()
            details = "; ".join(f"{n} ({r})" for n, r in required_failed.items())
            raise MCPConnectionError(
                f"Required MCP provider(s) unavailable: {details}. "
                f"Start the provider, or mark it optional (e.g. DOCRAG_REQUIRED=false)."
            )

        if not connected:
            raise MCPConnectionError("No MCP transports connected successfully.")

    async def reconnect(self, name: str) -> bool:
        """Re-establish one provider's session.  Returns True on success."""
        transport = self.transports.get(name)
        if transport is None:
            return False
        try:
            await transport.reconnect()
            self.failed_transports.pop(name, None)
            logger.info("Reconnected MCP transport: %s", name)
            return True
        except Exception as exc:  # noqa: BLE001
            self.failed_transports[name] = _describe_error(exc)
            logger.warning("Reconnect of MCP transport '%s' failed: %s", name, _describe_error(exc))
            return False

    async def disconnect_all(self) -> None:
        logger.info("Disconnecting all MCP transports.")
        for name, transport in self.transports.items():
            try:
                await transport.disconnect()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error disconnecting '%s': %s", name, type(exc).__name__)
        logger.info("All MCP transport sessions closed.")

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def sessions(self) -> dict[str, object]:
        return {
            name: transport.session
            for name, transport in self.transports.items()
            if transport.connected
        }

    def get_transport(self, name: str) -> MCPTransport:
        return self.transports[name]

    async def health(self) -> dict[str, bool]:
        """Live per-provider health: connected *and* (where a probe exists) reachable.

        A session can look connected after its server has died, so providers
        with a liveness probe are actually probed.
        """
        result: dict[str, bool] = {}
        for name, transport in self.transports.items():
            ok = transport.connected
            if ok:
                alive = await transport.is_alive()
                ok = alive is not False
            result[name] = ok
        return result

    def status(self) -> dict[str, dict[str, object]]:
        """Per-provider connection status (safe to return from an API)."""
        return {
            name: {
                "connected": transport.connected,
                "required": transport.required,
                "transport": transport.describe(),
                "error": self.failed_transports.get(name),
            }
            for name, transport in self.transports.items()
        }
