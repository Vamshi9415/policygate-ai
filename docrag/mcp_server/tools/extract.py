"""Extraction tools — per-format text / table / OCR extraction.

Each tool reads one uploaded document (by document ID) and returns extracted
content without running the full RAG pipeline.  ``tenant_id`` is supplied by
the trusted calling application, never by the model.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any

from mcp_server.server import mcp
from mcp_server.middleware import guarded

from mcp_server.core.config import OCR_AVAILABLE
from mcp_server.services.resolver import resolve


def _sanitize(text: str) -> str:
    """Remove null bytes and control characters that break JSON serialization."""
    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text


def _wrong_type(tool: str, expected: str, actual: str) -> dict[str, Any]:
    return {
        "error": f"{tool} only supports {expected} files, but this document is '{actual}'.",
        "code": "VALIDATION_ERROR",
    }


# ───────────────────────────────────────────────────────────────────
# Extract text from PDF
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=120)
async def extract_pdf_text(document_id: str, tenant_id: str = "default") -> dict[str, Any]:
    """
    Extract the text content of an uploaded PDF with layout preservation.

    Args:
        document_id: The document ID (doc_…) of an uploaded PDF file.

    Returns:
        Dict with 'text' (up to 50 000 chars) and 'char_count'.
    """
    from mcp_server.processors.pdf import EnhancedPDFProcessor

    ref, doc = await resolve(document_id, tenant_id)
    if ref.doc_type != "pdf":
        return _wrong_type("extract_pdf_text", "PDF", ref.doc_type)
    loop = asyncio.get_running_loop()
    text = await loop.run_in_executor(
        None, EnhancedPDFProcessor.extract_pdf_content, doc
    )
    text = _sanitize(text)
    return {"document_id": ref.document_id, "text": text[:50_000], "char_count": len(text)}


# ───────────────────────────────────────────────────────────────────
# Extract text from DOCX
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=120)
async def extract_docx_text(document_id: str, tenant_id: str = "default") -> dict[str, Any]:
    """
    Extract text (with headings and tables) from an uploaded DOCX file.

    Args:
        document_id: The document ID (doc_…) of an uploaded DOCX file.

    Returns:
        Dict with 'text' and 'char_count'.
    """
    from mcp_server.processors.docx import extract_docx_text as _extract

    ref, doc = await resolve(document_id, tenant_id)
    if ref.doc_type != "docx":
        return _wrong_type("extract_docx_text", "DOCX", ref.doc_type)
    loop = asyncio.get_running_loop()
    text = await loop.run_in_executor(None, _extract, doc)
    text = _sanitize(text)
    return {"document_id": ref.document_id, "text": text[:50_000], "char_count": len(text)}


# ───────────────────────────────────────────────────────────────────
# Extract text from PPTX
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=120)
async def extract_pptx_text(document_id: str, tenant_id: str = "default") -> dict[str, Any]:
    """
    Extract slide text, tables, and speaker notes from an uploaded PPTX file.

    Args:
        document_id: The document ID (doc_…) of an uploaded PPTX file.

    Returns:
        Dict with 'text' and 'char_count'.
    """
    from mcp_server.processors.pptx import EnhancedPPTXTextExtractor

    ref, doc = await resolve(document_id, tenant_id)
    if ref.doc_type != "pptx":
        return _wrong_type("extract_pptx_text", "PPTX", ref.doc_type)
    loop = asyncio.get_running_loop()
    text = await loop.run_in_executor(
        None, EnhancedPPTXTextExtractor.extract_text_from_pptx, doc
    )
    text = _sanitize(text)
    return {"document_id": ref.document_id, "text": text[:50_000], "char_count": len(text)}


# ───────────────────────────────────────────────────────────────────
# Extract tables from XLSX
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=120)
async def extract_xlsx_tables(document_id: str, tenant_id: str = "default") -> dict[str, Any]:
    """
    Extract all tables across all sheets of an uploaded XLSX file.

    Returns structured content with column headers, row counts, data types,
    and cross-sheet relationships.  Call this before 'query_spreadsheet' to
    learn the column names.

    Args:
        document_id: The document ID (doc_…) of an uploaded XLSX file.

    Returns:
        Dict with 'tables' list and 'table_count'.
    """
    from mcp_server.processors.xlsx import EnhancedXLSXTableExtractor

    ref, doc = await resolve(document_id, tenant_id)
    if ref.doc_type != "xlsx":
        return _wrong_type("extract_xlsx_tables", "XLSX", ref.doc_type)
    loop = asyncio.get_running_loop()
    tables = await loop.run_in_executor(
        None, EnhancedXLSXTableExtractor.extract_tables_from_xlsx, doc
    )
    return {
        "document_id": ref.document_id,
        "tables": [
            {
                "content": _sanitize(t.content[:5000]),
                "table_type": t.table_type,
                "location": t.location,
                "metadata": t.metadata,
            }
            for t in tables
        ],
        "table_count": len(tables),
    }


# ───────────────────────────────────────────────────────────────────
# Extract tables from CSV
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=120)
async def extract_csv_tables(document_id: str, tenant_id: str = "default") -> dict[str, Any]:
    """
    Extract the tabular content of an uploaded CSV file.  Call this before
    'query_spreadsheet' to learn the column names.

    Args:
        document_id: The document ID (doc_…) of an uploaded CSV file.

    Returns:
        Dict with 'tables' list and 'table_count'.
    """
    from mcp_server.processors.xlsx import EnhancedXLSXTableExtractor

    ref, doc = await resolve(document_id, tenant_id)
    if ref.doc_type != "csv":
        return _wrong_type("extract_csv_tables", "CSV", ref.doc_type)
    loop = asyncio.get_running_loop()
    tables = await loop.run_in_executor(
        None, EnhancedXLSXTableExtractor.extract_tables_from_csv, doc
    )
    return {
        "document_id": ref.document_id,
        "tables": [
            {
                "content": _sanitize(t.content[:5000]),
                "table_type": t.table_type,
                "location": t.location,
                "metadata": t.metadata,
            }
            for t in tables
        ],
        "table_count": len(tables),
    }


# ───────────────────────────────────────────────────────────────────
# OCR an image
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=120)
async def extract_image_text(document_id: str, tenant_id: str = "default") -> dict[str, Any]:
    """
    Extract text from an uploaded PNG or JPEG image via OCR (Tesseract).

    Args:
        document_id: The document ID (doc_…) of an uploaded PNG or JPEG image.

    Returns:
        Dict with 'ocr_results' (list of text blocks with confidence).
    """
    if not OCR_AVAILABLE:
        return {
            "error": "OCR is unavailable on this server (the Tesseract binary and/or "
                     "pytesseract is not installed).",
            "code": "OCR_UNAVAILABLE",
        }

    from mcp_server.processors.image import ImageOCRProcessor

    ref, doc = await resolve(document_id, tenant_id)
    if ref.doc_type != "image":
        return _wrong_type("extract_image_text", "PNG/JPEG image", ref.doc_type)

    images = await ImageOCRProcessor.process_image_file(doc, ref.source, str(uuid.uuid4()))

    return {
        "document_id": ref.document_id,
        "ocr_results": [
            {
                "text": img.ocr_text,
                "confidence": img.confidence,
                "metadata": {k: v for k, v in img.metadata.items() if k != "source"},
            }
            for img in images
        ],
    }
