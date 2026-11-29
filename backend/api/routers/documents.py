# backend/api/routers/documents.py
"""Document upload and management routes.

    POST   /api/documents                 upload + ingest a document
    GET    /api/documents                 list the caller's documents
    GET    /api/documents/{document_id}   one document's metadata
    POST   /api/documents/{document_id}/reingest
    DELETE /api/documents/{document_id}

Every route is tenant-scoped through the authenticated principal: a document
ID that belongs to another tenant is indistinguishable from one that does not
exist (404).
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status

from backend.api.auth import Principal, require_principal
from backend.api.dependencies import get_document_service
from backend.api.schemas_documents import DocumentResponse, UploadResponse, to_document_response
from backend.core.config import get_settings
from backend.documents.service import DocumentError, DocumentService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])

_CHUNK = 1024 * 1024


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    """Read the upload, aborting as soon as it exceeds *limit* bytes."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds the {limit // (1024 * 1024)} MB upload limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _http_error(exc: DocumentError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=exc.message)


@router.post("", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    response: Response,
    file: UploadFile = File(...),
    principal: Principal = Depends(require_principal),
    service: DocumentService = Depends(get_document_service),
) -> UploadResponse:
    """Uploads a document, runs the ingestion pipeline, and returns its ID."""
    try:
        # Cheap checks (name / extension) before reading the body.
        service.validate_upload(file.filename, size=1)
        data = await _read_limited(file, get_settings().max_upload_bytes)
        record, duplicate = await service.ingest_upload(principal.tenant_id, file.filename, data)
    except DocumentError as exc:
        raise _http_error(exc) from exc
    finally:
        await file.close()

    logger.info(
        "Document upload | tenant=%s | id=%s | status=%s | duplicate=%s",
        principal.tenant_id, record.document_id, record.status, duplicate,
    )
    if duplicate:
        response.status_code = status.HTTP_200_OK
    return UploadResponse(
        **to_document_response(record).model_dump(),
        duplicate=duplicate,
        message=(
            "This document was already uploaded; the existing copy is ready to use."
            if duplicate and record.status == "ready"
            else "Document ingested and ready for questions."
            if record.status == "ready"
            else f"Document stored but processing failed: {record.error}"
        ),
    )


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    principal: Principal = Depends(require_principal),
    service: DocumentService = Depends(get_document_service),
) -> list[DocumentResponse]:
    return [to_document_response(r) for r in service.list(principal.tenant_id)]


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    principal: Principal = Depends(require_principal),
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    return to_document_response(service.get(principal.tenant_id, document_id))


@router.post("/{document_id}/reingest", response_model=DocumentResponse)
async def reingest_document(
    document_id: str,
    principal: Principal = Depends(require_principal),
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    try:
        return to_document_response(await service.reingest(principal.tenant_id, document_id))
    except DocumentError as exc:
        raise _http_error(exc) from exc


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    principal: Principal = Depends(require_principal),
    service: DocumentService = Depends(get_document_service),
) -> Response:
    try:
        await service.delete(principal.tenant_id, document_id)
    except DocumentError as exc:
        raise _http_error(exc) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
