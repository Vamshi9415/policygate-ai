"""CLI entry point — ``python -m mcp_server``.

Run from the ``docrag/`` directory (or with ``docrag`` on PYTHONPATH)::

    python -m mcp_server --transport streamable-http --host 127.0.0.1 --port 8001
"""

from __future__ import annotations

import argparse
import ipaddress
import os
import sys


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main() -> None:
    # Imported for its side effect of loading the project .env before the
    # argument defaults below are computed.
    from mcp_server.core.config import BASE_DIR, security_config, server_config

    parser = argparse.ArgumentParser(
        prog="mcp_server",
        description="RAG Document MCP Server — production tools for AI agents",
    )
    parser.add_argument(
        "--transport",
        choices=["streamable-http", "stdio"],
        default="streamable-http",
        help="Transport: streamable-http (MCP over HTTP) or stdio (default: streamable-http)",
    )
    parser.add_argument(
        "--host",
        default=server_config.host,
        help=f"Bind address (default: {server_config.host}, env DOCRAG_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=server_config.port,
        help=f"Bind port (default: {server_config.port}, env DOCRAG_PORT)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Auto-reload server when code changes (dev mode)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of uvicorn worker processes (default: 1)",
    )
    args = parser.parse_args()

    if args.transport == "stdio":
        from mcp_server.server import create_server
        mcp = create_server(host=args.host, port=args.port)
        mcp.run(transport="stdio")
        return

    # Refuse to expose an unauthenticated server beyond loopback.
    if not security_config.auth_token and not _is_loopback(args.host):
        print(
            f"ERROR: refusing to bind DocRAG to non-loopback address '{args.host}' "
            f"without authentication. Set DOCRAG_MCP_TOKEN, or bind to 127.0.0.1.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    import uvicorn

    auth = "bearer token required" if security_config.auth_token else "DISABLED (loopback only)"
    mode = " [DEV MODE - auto-reload]" if args.reload else ""
    print(f"\n  RAG Document Server - MCP (streamable-http){mode}")
    print(f"  Listening on  http://{args.host}:{args.port}")
    print(f"  MCP endpoint: http://{args.host}:{args.port}/mcp")
    print(f"  Health:       http://{args.host}:{args.port}/health")
    print(f"  Auth:         {auth}")
    if args.workers > 1 and not args.reload:
        print(f"  Workers:      {args.workers}")
    print(flush=True)

    common = dict(factory=True, host=args.host, port=args.port, log_level="warning")
    if args.reload:
        # NOTE: --reload and --workers>1 are mutually exclusive in uvicorn
        uvicorn.run(
            "mcp_server._asgi:create_app",
            reload=True,
            reload_dirs=[os.path.join(BASE_DIR, "mcp_server")],
            reload_excludes=["__pycache__", "*.pyc"],
            **common,
        )
    else:
        uvicorn.run("mcp_server._asgi:create_app", workers=args.workers, **common)


if __name__ == "__main__":
    main()
