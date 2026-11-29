"""Centralised configuration, feature flags, and path constants.

All tuneable knobs live here so the rest of the package can import a single
frozen dataclass instance instead of scattering ``os.getenv`` calls.

Paths are resolved from this file's location (never from the current working
directory), so the server behaves identically no matter where it is launched
from.  Every data directory can be relocated with an environment variable.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# <project root>/docrag/mcp_server/core/config.py
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # .../docrag
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# One unified .env at the project root; an optional docrag/.env may add
# service-specific values.  Real environment variables always win.
load_dotenv(os.path.join(PROJECT_ROOT, ".env"), override=False)
load_dotenv(os.path.join(BASE_DIR, ".env"), override=False)


def _data_dir(env_name: str, default_name: str) -> str:
    raw = os.getenv(env_name, "").strip()
    path = raw if raw else os.path.join(BASE_DIR, default_name)
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    path = os.path.abspath(path)
    os.makedirs(path, exist_ok=True)
    return path


STORAGE_PATH = _data_dir("DOCRAG_STORAGE_DIR", "storage")       # uploaded originals + metadata
FAISS_INDEX_PATH = _data_dir("DOCRAG_INDEX_DIR", "indexes")     # persisted vector indexes
TEMP_FILES_PATH = _data_dir("DOCRAG_CACHE_DIR", "cache")        # scratch files (OCR, uploads in flight)
REQUEST_LOGS_PATH = _data_dir("DOCRAG_LOG_DIR", "logs")         # structured server logs

# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------
try:
    import torch

    if torch.cuda.is_available():
        DEVICE = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"
except ImportError:
    DEVICE = "cpu"

_device_override = os.getenv("DOCRAG_DEVICE", "").strip().lower()
if _device_override in {"cpu", "cuda", "mps"}:
    DEVICE = _device_override

# ---------------------------------------------------------------------------
# Feature flags (graceful degradation when optional deps are missing)
# ---------------------------------------------------------------------------
RERANK_AVAILABLE = True
try:
    from sentence_transformers import CrossEncoder  # noqa: F401
except ImportError:
    RERANK_AVAILABLE = False
if os.getenv("DOCRAG_DISABLE_RERANK", "").strip().lower() in {"1", "true", "yes"}:
    RERANK_AVAILABLE = False

# OCR needs both the python wrapper AND the tesseract binary.  Reporting OCR as
# available when only the wrapper is installed makes image tools fail silently.
OCR_AVAILABLE = True
try:
    import pytesseract  # noqa: F401

    _tesseract_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if _tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd
    if not (
        (_tesseract_cmd and os.path.isfile(_tesseract_cmd))
        or shutil.which("tesseract")
    ):
        OCR_AVAILABLE = False
except ImportError:
    OCR_AVAILABLE = False

LANG_DETECT_AVAILABLE = True
try:
    from langdetect import detect  # noqa: F401
except ImportError:
    LANG_DETECT_AVAILABLE = False


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_list(name: str) -> tuple[str, ...]:
    return tuple(p.strip().lower() for p in os.getenv(name, "").split(",") if p.strip())


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ServerConfig:
    """Server identity and network settings."""
    name: str = "RAG Document Server"
    version: str = "2.1.0"
    host: str = os.getenv("DOCRAG_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port: int = _env_int("DOCRAG_PORT", 8001)
    transport: str = "streamable-http"


@dataclass(frozen=True)
class ModelConfig:
    """Hugging Face model identifiers (embeddings + reranker only — no LLM)."""
    embedding_fast: str = os.getenv("DOCRAG_EMBEDDING_FAST", "sentence-transformers/all-MiniLM-L6-v2")
    embedding_accurate: str = os.getenv("DOCRAG_EMBEDDING_ACCURATE", "BAAI/bge-small-en-v1.5")
    reranker: str = os.getenv("DOCRAG_RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2")


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunk-size ceiling, in embedder tokens.

    all-MiniLM-L6-v2 reads at most 256 word-pieces (bge-small reads 512), and
    two of those are [CLS]/[SEP].  240 leaves headroom so no chunk is ever
    truncated by the smaller of the two embedders.  Raise it only together
    with a longer-context embedding model.  See docs/FIXES_NOTES.md (Fix 2).
    """
    max_tokens: int = max(32, _env_int("DOCRAG_CHUNK_MAX_TOKENS", 240))


@dataclass(frozen=True)
class CacheConfig:
    """TTL cache sizing."""
    default_ttl: int = 1800  # 30 minutes
    max_download_entries: int = 50
    max_document_entries: int = 50
    max_retriever_entries: int = 20
    max_download_bytes: int = 500 * 1024 * 1024  # 500 MB


@dataclass(frozen=True)
class SecurityConfig:
    """Authentication, rate-limiting, and input-size guards."""
    rate_limit_rpm: int = _env_int("MCP_RATE_LIMIT_RPM", 60)
    max_url_length: int = 2048
    max_text_length: int = 100_000
    request_timeout: int = _env_int("MCP_REQUEST_TIMEOUT", 300)

    # Shared bearer token required on /mcp and /api/* when set.
    auth_token: str = os.getenv("DOCRAG_MCP_TOKEN", "").strip()

    # Uploads (controlled ingestion path).
    max_upload_bytes: int = _env_int("DOCRAG_MAX_UPLOAD_MB", 25) * 1024 * 1024

    # Remote URL fetching is OFF unless explicitly enabled.  Uploaded documents
    # referenced by ID are the supported path; URL fetching lets a model make
    # outbound requests, which is an exfiltration / SSRF surface.
    allow_url_fetch: bool = _env_bool("DOCRAG_ALLOW_URL_FETCH", False)
    url_allowed_hosts: tuple[str, ...] = _env_list("DOCRAG_URL_ALLOWED_HOSTS")
    max_fetch_bytes: int = _env_int("DOCRAG_MAX_FETCH_MB", 25) * 1024 * 1024
    max_redirects: int = 3

    # Extra Host header values accepted by the MCP endpoint (DNS-rebinding
    # protection).  Loopback names are always allowed.
    allowed_hosts: tuple[str, ...] = _env_list("DOCRAG_ALLOWED_HOSTS")


# ---------------------------------------------------------------------------
# Singleton instances (import these, not the classes)
# ---------------------------------------------------------------------------
server_config = ServerConfig()
model_config = ModelConfig()
cache_config = CacheConfig()
chunking_config = ChunkingConfig()
security_config = SecurityConfig()
