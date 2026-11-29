"""Document ingestion workflow.

    user upload
        │  POST /api/documents  (multipart, authenticated)
        ▼
    DocumentService.ingest_upload
        │  1. validate name / type / size / non-empty
        │  2. POST bytes to DocRAG  /api/upload   (HTTP, bearer token)
        │        └─ DocRAG stores the file and returns a stable document ID
        │  3. register metadata (status=processing)
        │  4. PolicyEngine.evaluate("docrag.ingest_document")
        │  5. MCP tools/call  docrag.ingest_document   (via ToolRegistry)
        │        └─ extract → chunk → embed → FAISS index
        │  6. update metadata (status=ready | failed)
        ▼
    document ID returned to the caller

The file bytes travel over plain HTTP because they do not belong in JSON-RPC
tool arguments; every *operation* on the stored document is a real MCP tool
call routed through the same ToolRegistry and PolicyEngine the agent uses.
The backend never imports DocRAG code.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import replace
from typing import Any

import httpx

from backend.core.config import Settings
from backend.documents.store import (
    STATUS_FAILED,
    STATUS_PROCESSING,
    STATUS_READY,
    DocumentRecord,
    DocumentStore,
)
from backend.mcp.registry import ToolRegistry

logger = logging.getLogger(__name__)

INGEST_TOOL = "docrag.ingest_document"
DOCRAG_SERVER = "docrag"

# Mirrors DocRAG's accepted upload types (DocRAG re-validates, including content sniffing).
ALLOWED_EXTENSIONS = frozenset(
    {"pdf", "docx", "pptx", "xlsx", "csv", "txt", "html", "htm", "png", "jpg", "jpeg"}
)


class DocumentError(Exception):
    """A document operation failed in a way the caller should be told about."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def clean_filename(filename: str | None) -> str:
    name = os.path.basename((filename or "").replace("\\", "/")).strip()
    name = re.sub(r"[\x00-\x1f<>:\"/\\|?*]", "_", name)
    return name[:200]


def parse_tool_result(result: Any) -> tuple[dict[str, Any], bool]:
    """MCP CallToolResult → (payload dict, is_error)."""
    is_error = bool(getattr(result, "isError", False))
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict) and structured:
        payload = structured.get("result") if set(structured) == {"result"} else structured
        if isinstance(payload, dict):
            return payload, is_error or "error" in payload
    for part in getattr(result, "content", None) or []:
        text = getattr(part, "text", None)
        if not text:
            continue
        try:
            payload = json.loads(text)
        except ValueError:
            return {"error": text[:500]}, True
        if isinstance(payload, dict):
            return payload, is_error or "error" in payload
    return {"error": "The document service returned no result"}, True


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        store: DocumentStore,
        registry: ToolRegistry,
        policy: Any,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.settings = settings
        self.store = store
        self.registry = registry
        self.policy = policy
        self._client = http_client

    # ------------------------------------------------------------------
    # DocRAG HTTP (storage plane)
    # ------------------------------------------------------------------

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            headers = {}
            if self.settings.docrag_mcp_token:
                headers["Authorization"] = f"Bearer {self.settings.docrag_mcp_token}"
            self._client = httpx.AsyncClient(
                base_url=self.settings.docrag_base_url,
                headers=headers,
                timeout=httpx.Timeout(120.0, connect=10.0),
                trust_env=False,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def _docrag(self, method: str, path: str, **kwargs) -> httpx.Response:
        if not self.settings.docrag_enabled:
            raise DocumentError("Document processing is disabled on this server.", 503)
        try:
            return await self._http().request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise DocumentError("The document service timed out. Please try again.", 504) from exc
        except httpx.HTTPError as exc:
            logger.error("DocRAG request failed: %s", type(exc).__name__)
            raise DocumentError(
                "The document service is unavailable. Please try again shortly.", 503
            ) from exc

    @staticmethod
    def _error_from(response: httpx.Response, fallback: str) -> str:
        try:
            return str(response.json().get("error") or fallback)
        except ValueError:
            return fallback

    # ------------------------------------------------------------------
    # Upload + ingest
    # ------------------------------------------------------------------

    def validate_upload(self, filename: str | None, size: int) -> str:
        name = clean_filename(filename)
        if not name:
            raise DocumentError("A file name is required.")
        ext = os.path.splitext(name)[1].lstrip(".").lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise DocumentError(
                f"Unsupported file type '.{ext or '?'}'. Supported types: "
                + ", ".join(sorted(ALLOWED_EXTENSIONS)),
                415,
            )
        if size == 0:
            raise DocumentError("The uploaded file is empty.")
        if size > self.settings.max_upload_bytes:
            limit = self.settings.max_upload_bytes // (1024 * 1024)
            raise DocumentError(f"File exceeds the {limit} MB upload limit.", 413)
        return name

    async def ingest_upload(
        self, owner: str, filename: str | None, data: bytes
    ) -> tuple[DocumentRecord, bool]:
        """Store + index an upload.  Returns ``(record, duplicate)``."""
        name = self.validate_upload(filename, len(data))

        response = await self._docrag(
            "POST",
            "/api/upload",
            params={"tenant_id": owner, "filename": name},
            content=data,
            headers={"Content-Type": "application/octet-stream"},
        )
        if response.status_code == 401:
            logger.error("DocRAG rejected the backend's credentials (check DOCRAG_MCP_TOKEN).")
            raise DocumentError("The document service rejected the request.", 502)
        if response.status_code == 413:
            raise DocumentError(self._error_from(response, "File is too large."), 413)
        if response.status_code == 400:
            raise DocumentError(self._error_from(response, "The file was rejected."), 400)
        if response.status_code not in (200, 201):
            raise DocumentError("The document service could not store the file.", 502)

        meta = response.json()
        document_id = meta["document_id"]
        duplicate = bool(meta.get("duplicate"))

        # Already uploaded and indexed by this tenant: nothing to redo.
        if duplicate:
            try:
                existing = self.store.get(owner, document_id)
                if existing.status == STATUS_READY:
                    return existing, True
            except KeyError:
                pass

        record = self.store.upsert(
            DocumentRecord(
                document_id=document_id,
                owner=owner,
                filename=meta.get("filename", name),
                doc_type=meta.get("doc_type", "unknown"),
                size_bytes=int(meta.get("size_bytes", len(data))),
                sha256=meta.get("sha256", ""),
                status=STATUS_PROCESSING,
            )
        )
        return await self._run_ingest(record), duplicate

    async def reingest(self, owner: str, document_id: str) -> DocumentRecord:
        record = self.store.get(owner, document_id)
        return await self._run_ingest(replace(record, status=STATUS_PROCESSING, error=None))

    async def _run_ingest(self, record: DocumentRecord) -> DocumentRecord:
        """Policy-gated MCP call to DocRAG's ingestion tool."""
        context = {"tenant_id": record.owner}

        def fail(message: str) -> DocumentRecord:
            return self.store.upsert(replace(record, status=STATUS_FAILED, error=message[:500]))

        try:
            arguments = self.registry.bind_context(
                INGEST_TOOL, {"document_id": record.document_id}, context
            )
        except KeyError:
            return fail("Document processing tools are not available right now.")

        decision = await self.policy.evaluate(
            conversation_id=f"document-ingest:{record.owner}",
            tool_name=INGEST_TOOL,
            arguments=arguments,
        )
        if not decision.allowed:
            return fail(f"Ingestion was blocked by policy: {decision.reason or 'not permitted'}")
        if decision.arguments is not None:
            arguments = self.registry.bind_context(INGEST_TOOL, decision.arguments, context)

        try:
            result = await self.registry.execute(INGEST_TOOL, arguments)
        except Exception as exc:  # noqa: BLE001
            logger.error("Ingestion call failed: %s", type(exc).__name__)
            return fail("The document service could not process the file. Please try again.")

        payload, is_error = parse_tool_result(result)
        if is_error or payload.get("status") != "ready":
            return fail(str(payload.get("error") or "The document could not be processed."))

        return self.store.upsert(
            replace(
                record,
                status=STATUS_READY,
                error=None,
                chunk_count=int(payload.get("chunk_count", 0)),
                content_length=int(payload.get("content_length", 0)),
                detected_language=payload.get("detected_language"),
            )
        )

    # ------------------------------------------------------------------
    # Read / delete
    # ------------------------------------------------------------------

    def list(self, owner: str) -> list[DocumentRecord]:
        return self.store.list(owner)

    def get(self, owner: str, document_id: str) -> DocumentRecord:
        return self.store.get(owner, document_id)

    async def delete(self, owner: str, document_id: str) -> None:
        self.store.get(owner, document_id)  # KeyError -> 404 if not this tenant's
        response = await self._docrag(
            "DELETE", f"/api/documents/{document_id}", params={"tenant_id": owner}
        )
        if response.status_code not in (200, 404):
            raise DocumentError("The document service could not delete the file.", 502)
        self.store.delete(owner, document_id)

    def describe_attachments(self, owner: str, document_ids: list[str]) -> str:
        """Text appended to a chat message so the model knows which documents
        are attached.  Raises KeyError if any ID is not this tenant's."""
        lines = []
        for document_id in dict.fromkeys(document_ids):
            record = self.store.get(owner, document_id)
            if record.status != STATUS_READY:
                raise DocumentError(
                    f"Document '{record.filename}' is not ready ({record.status}).", 409
                )
            lines.append(
                f"- {record.filename} (document_id: {record.document_id}, type: {record.doc_type})"
            )
        return "[Attached documents]\n" + "\n".join(lines) if lines else ""
