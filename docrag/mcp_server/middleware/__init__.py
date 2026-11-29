"""Middleware — the ``guarded`` decorator.

Apply it **inside** ``@mcp.tool()`` to wrap every tool invocation with:

1. Unique request-id assignment (``ContextVar``)
2. Rate-limit check (per tenant + global)
3. ``asyncio`` timeout enforcement
4. Structured start / success / error logging (content-free)
5. Exception → error-dict conversion (tools never raise to the client)

Authentication is NOT done here.  It is enforced once, at the transport
layer, by ``mcp_server.middleware.http.MCPRouter`` (bearer token on every
``/mcp`` and ``/api`` request).  An earlier version of this decorator looked
for an ``api_key`` keyword argument that no tool actually declared, so every
caller was silently rate-limited as "anonymous" and nothing was ever
authenticated.  Rate-limit buckets are now keyed by the ``tenant_id`` argument,
which is supplied by the already-authenticated calling application.

Usage::

    @mcp.tool()
    @guarded(timeout=300)
    async def my_tool(document_id: str, tenant_id: str = "default") -> dict:
        ...
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import time
import uuid
from typing import Any

from mcp_server.core.config import security_config
from mcp_server.core.errors import MCPServerError
from mcp_server.core.logging import get_logger, request_id_var
from mcp_server.middleware.guards import check_rate_limit

logger = get_logger("middleware")

# Argument values that may carry document text, user questions, or code are
# never written to logs — only their size is.
_CONTENT_ARGS = frozenset({"text", "query", "pandas_code"})


def _summarise_args(fn, args: tuple, kwargs: dict) -> dict[str, str]:
    summary: dict[str, str] = {}
    try:
        names = list(inspect.signature(fn).parameters.keys())
        bound = {names[i] if i < len(names) else f"arg{i}": a for i, a in enumerate(args)}
        bound.update(kwargs)
        for key, value in bound.items():
            if key in _CONTENT_ARGS and isinstance(value, str):
                summary[key] = f"<{len(value)} chars>"
            else:
                summary[key] = repr(value)[:120]
    except Exception:
        summary = {"args": "<unavailable>"}
    return summary


def guarded(*, timeout: int | None = None):
    """Return a decorator that applies the full middleware chain.

    Parameters
    ----------
    timeout:
        Maximum seconds to wait for the tool handler.  Defaults to
        ``SecurityConfig.request_timeout`` (env ``MCP_REQUEST_TIMEOUT``,
        default 300 s).
    """
    _timeout = timeout if timeout is not None else security_config.request_timeout

    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs) -> dict[str, Any]:
            rid = uuid.uuid4().hex[:12]
            token = request_id_var.set(rid)
            tool_name = fn.__name__
            start = time.monotonic()
            args_summary = _summarise_args(fn, args, kwargs)

            try:
                # ── guards ────────────────────────────────────────
                client_id = str(kwargs.get("tenant_id") or "")
                check_rate_limit(tool_name, client_id=client_id)

                logger.info(
                    "tool.start",
                    extra={"tool": tool_name, "tool_args": args_summary},
                )

                # ── execute with timeout ──────────────────────────
                result = await asyncio.wait_for(
                    fn(*args, **kwargs), timeout=_timeout
                )

                elapsed = time.monotonic() - start
                logger.info(
                    "tool.success",
                    extra={
                        "tool": tool_name,
                        "elapsed": f"{elapsed:.2f}s",
                        # Keys only: values can contain document content.
                        "result_keys": list(result.keys()) if isinstance(result, dict) else None,
                    },
                )
                return result

            except asyncio.TimeoutError:
                elapsed = time.monotonic() - start
                logger.error(
                    "tool.timeout",
                    extra={
                        "tool": tool_name,
                        "elapsed": f"{elapsed:.2f}s",
                        "tool_args": args_summary,
                        "error_detail": f"Timed out after {_timeout}s",
                    },
                )
                return {
                    "error": f"Operation timed out after {_timeout}s",
                    "code": "TIMEOUT",
                }

            except MCPServerError as exc:
                logger.warning(
                    "tool.known_error",
                    extra={
                        "tool": tool_name,
                        "code": exc.code,
                        "tool_args": args_summary,
                        "error_detail": exc.message,
                    },
                )
                return {"error": exc.message, "code": exc.code}

            except Exception as exc:
                logger.exception(
                    "tool.unhandled_error",
                    extra={
                        "tool": tool_name,
                        "tool_args": args_summary,
                        "error_detail": type(exc).__name__,
                    },
                )
                return {
                    "error": f"Internal error ({type(exc).__name__}) while running {tool_name}",
                    "code": "INTERNAL_ERROR",
                }

            finally:
                request_id_var.reset(token)

        # Preserve original signature so FastMCP reads correct parameters
        wrapper.__signature__ = inspect.signature(fn)
        return wrapper

    return decorator
