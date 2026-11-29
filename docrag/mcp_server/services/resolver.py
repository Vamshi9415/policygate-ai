"""Resolve a document reference to bytes + type, and share the processing pipeline.

Every tool accepts a ``document_id`` argument.  It is normally the ``doc_…``
identifier returned by an upload, resolved from tenant-scoped storage.  When
remote fetching has been explicitly enabled on the server, an http(s) URL is
also accepted and fetched through the SSRF-guarded downloader.

The helpers below also centralise the extract → chunk → embed → index pipeline
so ``ingest_document`` and ``retrieve_chunks`` build exactly the same index.
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from mcp_server.core.concurrency import coalesced_build, run_in_gpu_pool
from mcp_server.core.config import security_config
from mcp_server.core.errors import ForbiddenError, ValidationError
from mcp_server.core.logging import get_logger
from mcp_server.core.models import get_embeddings_accurate, get_embeddings_fast
from mcp_server.core.schemas import ProcessedDocument
from mcp_server.services import documents as doc_store
from mcp_server.services.cache import (
    get_cached_document,
    get_retriever_with_disk_fallback,
    put_cached_document,
    put_retriever_with_disk,
)
from mcp_server.services.chunking import AdaptiveChunkingStrategy
from mcp_server.services.retrieval import EnhancedRetriever

logger = get_logger("resolver")


@dataclass(frozen=True)
class ResolvedDocument:
    key: str            # cache / index key (filesystem-safe, server generated)
    doc_type: str       # pdf | docx | pptx | xlsx | csv | txt | html | image | unknown
    source: str         # human-readable label (filename or URL without query)
    tenant_id: str
    is_stored: bool     # True for uploaded documents, False for remote URLs
    document_id: str | None = None


async def resolve(document_id: str, tenant_id: str | None) -> tuple[ResolvedDocument, bytes]:
    """Return ``(reference, raw bytes)`` for *document_id* in *tenant_id*'s scope."""
    tenant = doc_store.validate_tenant(tenant_id)

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValidationError("document_id must be a non-empty string")
    ref = document_id.strip()

    if doc_store.is_document_id(ref):
        meta, data = doc_store.read_document_bytes(tenant, ref)
        return (
            ResolvedDocument(
                key=meta.document_id,
                doc_type=meta.doc_type,
                source=meta.filename,
                tenant_id=tenant,
                is_stored=True,
                document_id=meta.document_id,
            ),
            data,
        )

    if ref.lower().startswith(("http://", "https://")):
        if not security_config.allow_url_fetch:
            raise ForbiddenError(
                "Fetching documents from URLs is disabled on this server. Upload the "
                "document and pass the document ID (doc_…) returned by the upload."
            )
        from mcp_server.processors import detect_document_type
        from mcp_server.services.downloader import download

        data = await download(ref)
        digest = hashlib.sha256(f"{tenant}\0{ref}".encode()).hexdigest()[:24]
        return (
            ResolvedDocument(
                key=f"url_{digest}",
                doc_type=detect_document_type(ref),
                source=ref.split("?", 1)[0][:200],
                tenant_id=tenant,
                is_stored=False,
            ),
            data,
        )

    raise ValidationError(
        "Invalid document reference. Pass the document ID (doc_…) returned when "
        "the document was uploaded."
    )


async def load_processed(ref: ResolvedDocument, data: bytes) -> ProcessedDocument:
    """Extract text/tables for a resolved document (cached per document key)."""
    cached = get_cached_document(ref.key)
    if cached is not None:
        return cached

    from mcp_server.processors import TargetedDocumentProcessor

    processed = await TargetedDocumentProcessor.process_document(
        data, ref.doc_type, ref.source, str(uuid.uuid4())
    )
    put_cached_document(ref.key, processed)
    return processed


# Documents with at most this many chunks are embedded with the fast model;
# larger ones with the accurate model.
FAST_EMBEDDER_MAX_CHUNKS = 100


async def get_or_build_retriever(
    ref: ResolvedDocument, processed: ProcessedDocument
) -> tuple[EnhancedRetriever | None, int, str]:
    """Return ``(retriever, chunk_count, source)``; source ∈ memory|disk|built|empty."""
    retriever, source = get_retriever_with_disk_fallback(ref.key)
    if retriever is not None:
        return retriever, len(retriever.chunks), source or "memory"

    async def _build():
        # Re-check: another coroutine may have finished building while we waited.
        existing, src = get_retriever_with_disk_fallback(ref.key)
        if existing is not None:
            return existing, len(existing.chunks), src or "memory"

        # Tokenizer-based chunking is CPU-bound (seconds for large documents):
        # run it off the event loop so other MCP sessions are not stalled.
        chunks = await asyncio.get_running_loop().run_in_executor(
            None, AdaptiveChunkingStrategy.create_chunks, processed.content, ref.doc_type
        )
        if not chunks:
            return None, 0, "empty"

        # Threshold doubled from 50 when chunks became token-sized (about half
        # the old size), so the same document sizes pick the same embedder.
        model_name = "fast" if len(chunks) <= FAST_EMBEDDER_MAX_CHUNKS else "accurate"
        embeddings = get_embeddings_fast() if model_name == "fast" else get_embeddings_accurate()

        logger.info(
            "rag.index.build",
            extra={"detail": f"key={ref.key} chunks={len(chunks)} model={model_name}"},
        )
        built = await run_in_gpu_pool(EnhancedRetriever, embeddings, chunks, model_name)
        put_retriever_with_disk(ref.key, built)
        return built, len(chunks), "built"

    return await coalesced_build(ref.key, _build)


async def ingest(ref: ResolvedDocument, data: bytes) -> dict:
    """Run the full pipeline for a stored document and record the outcome."""
    try:
        processed = await load_processed(ref, data)
        if not processed.content.strip():
            if ref.is_stored and ref.document_id:
                doc_store.update_document(
                    ref.tenant_id, ref.document_id,
                    status="failed", error="No text could be extracted from the document",
                )
            return {
                "document_id": ref.document_id,
                "status": "failed",
                "error": "No text could be extracted from the document",
                "code": "EMPTY_DOCUMENT",
                "chunk_count": 0,
            }

        retriever, chunk_count, source = await get_or_build_retriever(ref, processed)
        if retriever is None:
            raise ValidationError("The document produced no indexable chunks")

        result = {
            "document_id": ref.document_id,
            "status": "ready",
            "filename": ref.source,
            "document_type": ref.doc_type,
            "content_length": len(processed.content),
            "chunk_count": chunk_count,
            "embedding_model": retriever.embedding_model_name,
            "detected_language": processed.detected_language,
            "index_source": source,
            "already_indexed": source != "built",
        }
        if ref.is_stored and ref.document_id:
            doc_store.update_document(
                ref.tenant_id, ref.document_id,
                status="ready",
                error=None,
                chunk_count=chunk_count,
                content_length=len(processed.content),
                detected_language=processed.detected_language,
                embedding_model=retriever.embedding_model_name,
                indexed_at=datetime.now(timezone.utc).isoformat(),
            )
        return result
    except Exception as exc:
        if ref.is_stored and ref.document_id:
            try:
                doc_store.update_document(
                    ref.tenant_id, ref.document_id, status="failed", error=str(exc)[:500]
                )
            except Exception:
                pass
        raise
