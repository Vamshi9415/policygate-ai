"""HTTP surface of the DocRAG service.

``MCPRouter`` is a small ASGI router wrapped around FastMCP's streamable-http
app.  Deployment stack (outer → inner)::

    MCPRouter
        ├─ GET    /health                      liveness / readiness (open)
        ├─ GET    /info                        capabilities (open)
        ├─ POST   /api/upload                  store a document   ┐
        ├─ GET    /api/documents               list documents     │ bearer token
        ├─ DELETE /api/documents/{document_id} delete a document  │ required when
        └─ *      /mcp …                       FastMCP (MCP)      ┘ configured

Authentication
--------------
When ``DOCRAG_MCP_TOKEN`` is set, every request to ``/mcp`` and ``/api/*``
must carry ``Authorization: Bearer <token>``; the comparison is constant-time.
``/health`` and ``/info`` stay open so orchestration can probe readiness.
With no token configured the service is unauthenticated and must only be
bound to loopback — ``python -m mcp_server`` refuses to start on a
non-loopback address without a token.

Why upload is plain HTTP and not an MCP tool
--------------------------------------------
File bytes do not belong in JSON-RPC tool arguments (and must never be
something a model can be prompted into sending).  The trusted backend streams
the file here, gets back a document ID, and from then on every operation on
the document — ingestion, retrieval, extraction — is a real MCP tool call
that names the document by ID.  Deletion is likewise an HTTP-only operation
so it is not exposed to the model as a tool.
"""

from __future__ import annotations

import hmac
import json
from urllib.parse import parse_qs

from mcp_server.core.config import security_config
from mcp_server.core.errors import DocumentNotFoundError, MCPServerError, ValidationError
from mcp_server.core.logging import get_logger

logger = get_logger("http")

_PROTECTED_PREFIXES = ("/mcp", "/api")


def _json(status: int, payload: dict, extra_headers: list[tuple[bytes, bytes]] | None = None):
    body = json.dumps(payload).encode()
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
        (b"cache-control", b"no-store"),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    return status, headers, body


async def _send(send, response) -> None:
    status, headers, body = response
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


def _header(scope, name: bytes) -> str:
    for key, value in scope.get("headers", []):
        if key == name:
            return value.decode("latin-1")
    return ""


def is_authorized(scope) -> bool:
    """True when no token is configured, or the request carries the right one."""
    expected = security_config.auth_token
    if not expected:
        return True
    header = _header(scope, b"authorization")
    scheme, _, supplied = header.partition(" ")
    if scheme.lower() != "bearer" or not supplied:
        return False
    return hmac.compare_digest(supplied.strip().encode(), expected.encode())


class _BodyTooLarge(Exception):
    pass


async def _read_body(receive, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise ValidationError("Client disconnected during upload")
        chunk = message.get("body", b"")
        total += len(chunk)
        if total > limit:
            raise _BodyTooLarge()
        if chunk:
            chunks.append(chunk)
        if not message.get("more_body", False):
            return b"".join(chunks)


class MCPRouter:
    """ASGI router: auth + health/info + document API, then FastMCP."""

    def __init__(self, mcp_app) -> None:
        self.mcp_app = mcp_app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.mcp_app(scope, receive, send)   # lifespan etc.
            return

        path = scope.get("path", "") or "/"
        method = scope.get("method", "").upper()

        if path == "/health" and method == "GET":
            await _send(send, self._health())
            return
        if path == "/info" and method == "GET":
            await _send(send, self._info())
            return

        if path.startswith(_PROTECTED_PREFIXES) and not is_authorized(scope):
            logger.warning("auth.rejected", extra={"detail": f"{method} {path}"})
            await _send(send, _json(
                401,
                {"error": "Missing or invalid bearer token", "code": "UNAUTHORIZED"},
                [(b"www-authenticate", b'Bearer realm="docrag"')],
            ))
            return

        if path.startswith("/api/"):
            await _send(send, await self._api(scope, receive, path, method))
            return

        await self.mcp_app(scope, receive, send)

    # ------------------------------------------------------------------
    # Document API
    # ------------------------------------------------------------------

    async def _api(self, scope, receive, path: str, method: str):
        from mcp_server.services import documents as doc_store

        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))

        def q(name: str, default: str = "") -> str:
            values = query.get(name)
            return values[0] if values else default

        try:
            tenant = doc_store.validate_tenant(q("tenant_id", doc_store.DEFAULT_TENANT))

            if path == "/api/upload" and method == "POST":
                filename = q("filename")
                if not filename:
                    raise ValidationError("The 'filename' query parameter is required")

                limit = security_config.max_upload_bytes
                declared = _header(scope, b"content-length")
                if declared.isdigit() and int(declared) > limit:
                    raise _BodyTooLarge()
                data = await _read_body(receive, limit)

                import asyncio

                loop = asyncio.get_running_loop()
                meta, duplicate = await loop.run_in_executor(
                    None, doc_store.store_document, tenant, filename, data
                )
                return _json(200 if duplicate else 201, {**meta.public(), "duplicate": duplicate})

            if path == "/api/documents" and method == "GET":
                docs = doc_store.list_documents(tenant)
                return _json(200, {"documents": [d.public() for d in docs], "count": len(docs)})

            if path.startswith("/api/documents/"):
                document_id = path[len("/api/documents/"):]
                if method == "GET":
                    return _json(200, doc_store.get_document(tenant, document_id).public())
                if method == "DELETE":
                    doc_store.delete_document(tenant, document_id)
                    return _json(200, {"document_id": document_id, "deleted": True})

            return _json(404, {"error": "Not found", "code": "NOT_FOUND"})

        except _BodyTooLarge:
            limit_mb = security_config.max_upload_bytes // (1024 * 1024)
            return _json(413, {
                "error": f"File exceeds the {limit_mb} MB upload limit",
                "code": "PAYLOAD_TOO_LARGE",
            })
        except DocumentNotFoundError as exc:
            return _json(404, {"error": exc.message, "code": exc.code})
        except ValidationError as exc:
            return _json(400, {"error": exc.message, "code": exc.code})
        except MCPServerError as exc:
            return _json(500, {"error": exc.message, "code": exc.code})
        except Exception as exc:  # never leak internals
            logger.exception("api.unhandled_error", extra={"error_detail": type(exc).__name__})
            return _json(500, {"error": "Internal server error", "code": "INTERNAL_ERROR"})

    # ------------------------------------------------------------------
    # Probes
    # ------------------------------------------------------------------

    @staticmethod
    def _health():
        """GET /health — liveness/readiness probe."""
        from mcp_server.core.models import models_loaded

        return _json(200, {
            "status": "healthy",
            "transport": "streamable-http",
            "mcp_endpoint": "/mcp",
            "models_loaded": models_loaded(),
            "auth_required": bool(security_config.auth_token),
        })

    @staticmethod
    def _info():
        """GET /info — server capabilities."""
        from mcp_server.core.config import (
            RERANK_AVAILABLE, OCR_AVAILABLE, LANG_DETECT_AVAILABLE,
            DEVICE, server_config,
        )

        return _json(200, {
            "server": server_config.name,
            "version": server_config.version,
            "transport": "streamable-http",
            "mcp_endpoint": "/mcp",
            "upload_endpoint": "/api/upload",
            "auth_required": bool(security_config.auth_token),
            "features": {
                "adaptive_chunking": True,
                "vector_retrieval": True,
                "reranking": RERANK_AVAILABLE,
                "ocr": OCR_AVAILABLE,
                "language_detection": LANG_DETECT_AVAILABLE,
                "url_fetch": security_config.allow_url_fetch,
            },
            "limits": {
                "max_upload_mb": security_config.max_upload_bytes // (1024 * 1024),
            },
            "supported_formats": [
                "pdf", "docx", "pptx", "xlsx", "csv",
                "txt", "html", "png", "jpeg",
            ],
            "device": DEVICE,
        })
