"""Utility tools — language detection, system health, and cache management.

These are pure deterministic tools — no LLM involved.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from mcp_server.server import mcp
from mcp_server.middleware import guarded
from mcp_server.middleware.guards import validate_text

from mcp_server.core.models import models_loaded
from mcp_server.core.config import (
    RERANK_AVAILABLE,
    OCR_AVAILABLE,
    LANG_DETECT_AVAILABLE,
    DEVICE,
    model_config,
    server_config,
    security_config,
)
from mcp_server.services.language import detect_language_robust, get_language_name
from mcp_server.services.cache import clear_all as clear_cache, cache_stats


# ───────────────────────────────────────────────────────────────────
# Tool 10 — Detect language
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=30)
async def detect_language(text: str) -> dict[str, str]:
    """
    Detect the language of a piece of text using multi-round sampling.

    Args:
        text: The text to analyse (at least 10 characters recommended).

    Returns:
        Dict with 'language_code' (ISO 639-1) and 'language_name'.
    """
    validate_text(text, "text")

    code = detect_language_robust(text)
    return {
        "language_code": code,
        "language_name": get_language_name(code),
    }


# ───────────────────────────────────────────────────────────────────
# Tool 11 — System health / capabilities
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=30)
async def get_system_health() -> dict[str, Any]:
    """
    Return the health status, loaded models, supported formats, and
    capabilities of the RAG system.

    Returns:
        Comprehensive health report dict.
    """
    return {
        "status": "healthy",
        "version": server_config.version,
        "mode": "deterministic-tools (no LLM)",
        "features": {
            "adaptive_chunking": True,
            "vector_retrieval": True,
            "reranking": RERANK_AVAILABLE,
            "ocr": OCR_AVAILABLE,
            "language_detection": LANG_DETECT_AVAILABLE,
        },
        "security": {
            "rate_limit_rpm": security_config.rate_limit_rpm,
            "request_timeout_s": security_config.request_timeout,
        },
        "models_loaded": models_loaded(),
        "models": {
            "embedding_fast": model_config.embedding_fast,
            "embedding_accurate": model_config.embedding_accurate,
            "reranker": model_config.reranker if RERANK_AVAILABLE else "not available",
            "llm": "NONE - this is a pure tool server",
        },
        "supported_formats": {
            "documents": ["pdf", "docx", "pptx", "txt", "html"],
            "tables": ["xlsx", "csv"],
            "images": ["png", "jpeg", "jpg"],
        },
        "device": DEVICE,
        "cache": _public_cache_stats(),
        "timestamp": datetime.now().isoformat(),
    }


# ───────────────────────────────────────────────────────────────────
# Tool 12 — Cache management
# ───────────────────────────────────────────────────────────────────

@mcp.tool()
@guarded(timeout=30)
async def manage_cache(action: str = "stats") -> dict[str, Any]:
    """
    Inspect or clear the server-side processing cache.

    The server caches processed documents and vector indexes so repeated
    queries on the same document are fast.  'clear' is an administrative
    operation: it drops the caches and persisted vector indexes for ALL
    documents (uploaded originals are kept and are re-indexed on next use).

    Args:
        action: One of 'stats' (default) or 'clear'.

    Returns:
        Dict with cache statistics or confirmation of cleared entries.
    """
    if action not in ("stats", "clear"):
        return {"error": "action must be 'stats' or 'clear'", "code": "VALIDATION_ERROR"}
    if action == "clear":
        result = clear_cache()
        return {"action": "clear", **result}
    return {"action": "stats", **_public_cache_stats()}


def _public_cache_stats() -> dict[str, Any]:
    """Cache statistics without server filesystem paths."""
    stats = cache_stats()
    disk = dict(stats.get("faiss_disk", {}))
    disk.pop("path", None)
    stats["faiss_disk"] = disk
    return stats
