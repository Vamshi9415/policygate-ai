# backend/api/schemas_documents.py
"""Pydantic schemas for the document API."""

from __future__ import annotations

from datetime import datetime

from backend.api.schemas import APIModel
from backend.documents.store import DocumentRecord


class DocumentResponse(APIModel):
    """Metadata for one uploaded document (never its contents)."""

    document_id: str
    filename: str
    doc_type: str
    size_bytes: int
    status: str
    chunk_count: int
    content_length: int
    detected_language: str | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class UploadResponse(DocumentResponse):
    duplicate: bool = False
    message: str = ""


def to_document_response(record: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(
        document_id=record.document_id,
        filename=record.filename,
        doc_type=record.doc_type,
        size_bytes=record.size_bytes,
        status=record.status,
        chunk_count=record.chunk_count,
        content_length=record.content_length,
        detected_language=record.detected_language,
        error=record.error,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )
