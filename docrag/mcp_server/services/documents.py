"""Document storage — the controlled ingestion path.

Uploaded files are stored under ``STORAGE_PATH/<tenant>/<document_id>/`` with a
JSON metadata sidecar.  A document is addressed everywhere else in the server
by its **document ID**, never by a client-supplied path or URL.

ID scheme
---------
``doc_`` + first 24 hex chars of ``sha256(tenant_id + NUL + sha256(content))``.
The ID is therefore stable (re-uploading identical bytes yields the same ID,
which is how duplicates are detected) and tenant-scoped (two tenants uploading
the same file get different IDs and separate copies).

Tenant isolation
----------------
Every read goes through ``_doc_dir(tenant_id, document_id)``; both components
are validated against strict regexes before touching the filesystem, and the
resolved path is checked to still be inside ``STORAGE_PATH``.  A document ID
that exists for tenant A is simply "not found" for tenant B.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from mcp_server.core.config import STORAGE_PATH, TEMP_FILES_PATH, security_config
from mcp_server.core.errors import DocumentNotFoundError, ValidationError
from mcp_server.core.logging import get_logger

logger = get_logger("documents")

DOC_ID_RE = re.compile(r"^doc_[0-9a-f]{24}$")
TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
DEFAULT_TENANT = "default"

# extension -> internal doc_type understood by the processors
UPLOAD_EXTENSIONS: dict[str, str] = {
    "pdf": "pdf",
    "docx": "docx",
    "pptx": "pptx",
    "xlsx": "xlsx",
    "csv": "csv",
    "txt": "txt",
    "html": "html",
    "htm": "html",
    "png": "image",
    "jpg": "image",
    "jpeg": "image",
}

_ZIP_MAGIC = b"PK\x03\x04"
_write_lock = threading.Lock()


@dataclass
class DocumentMeta:
    document_id: str
    tenant_id: str
    filename: str
    extension: str
    doc_type: str
    size_bytes: int
    sha256: str
    created_at: str
    status: str = "uploaded"          # uploaded | ready | failed
    chunk_count: int = 0
    content_length: int = 0
    detected_language: str | None = None
    embedding_model: str | None = None
    indexed_at: str | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        """Metadata safe to return to callers (no filesystem paths)."""
        data = asdict(self)
        data.pop("extra", None)
        return data


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_tenant(tenant_id: str | None) -> str:
    tenant = (tenant_id or DEFAULT_TENANT).strip()
    if not TENANT_RE.match(tenant):
        raise ValidationError("Invalid tenant identifier")
    return tenant


def is_document_id(value: str) -> bool:
    return isinstance(value, str) and bool(DOC_ID_RE.match(value))


def validate_document_id(document_id: str) -> str:
    if not is_document_id(document_id):
        raise ValidationError(
            "Invalid document ID. Expected the 'doc_…' identifier returned when "
            "the document was uploaded."
        )
    return document_id


def sanitize_filename(filename: str) -> str:
    name = os.path.basename((filename or "").replace("\\", "/")).strip()
    name = re.sub(r"[\x00-\x1f<>:\"/\\|?*]", "_", name)
    return name[:200] or "document"


def extension_of(filename: str) -> str:
    return os.path.splitext(filename)[1].lstrip(".").lower()


def make_document_id(tenant_id: str, content_sha256: str) -> str:
    digest = hashlib.sha256(f"{tenant_id}\0{content_sha256}".encode()).hexdigest()
    return f"doc_{digest[:24]}"


def _sniff(extension: str, data: bytes) -> None:
    """Reject content that plainly does not match its extension."""
    head = data[:2048]
    if extension == "pdf":
        if b"%PDF-" not in head[:1024]:
            raise ValidationError("File content is not a valid PDF")
    elif extension in {"docx", "pptx", "xlsx"}:
        if not head.startswith(_ZIP_MAGIC):
            raise ValidationError(f"File content is not a valid .{extension} (Office Open XML) file")
    elif extension == "png":
        if not head.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValidationError("File content is not a valid PNG image")
    elif extension in {"jpg", "jpeg"}:
        if not head.startswith(b"\xff\xd8\xff"):
            raise ValidationError("File content is not a valid JPEG image")
    else:  # csv / txt / html — must look like text
        if b"\x00" in head:
            raise ValidationError(f"File content is not valid text for a .{extension} file")


def _tenant_dir(tenant_id: str) -> str:
    return os.path.join(STORAGE_PATH, validate_tenant(tenant_id))


def _doc_dir(tenant_id: str, document_id: str) -> str:
    path = os.path.realpath(os.path.join(_tenant_dir(tenant_id), validate_document_id(document_id)))
    root = os.path.realpath(STORAGE_PATH)
    if os.path.commonpath([path, root]) != root:
        raise ValidationError("Invalid document location")
    return path


def _meta_path(doc_dir: str) -> str:
    return os.path.join(doc_dir, "meta.json")


def _write_meta(doc_dir: str, meta: DocumentMeta) -> None:
    tmp = _meta_path(doc_dir) + f".{uuid.uuid4().hex}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(asdict(meta), fh, ensure_ascii=False, indent=2)
    os.replace(tmp, _meta_path(doc_dir))


def _read_meta(doc_dir: str) -> DocumentMeta | None:
    try:
        with open(_meta_path(doc_dir), "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return None
    known = {f for f in DocumentMeta.__dataclass_fields__}
    return DocumentMeta(**{k: v for k, v in raw.items() if k in known})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def store_document(tenant_id: str, filename: str, data: bytes) -> tuple[DocumentMeta, bool]:
    """Validate and persist an upload.  Returns ``(meta, duplicate)``."""
    tenant = validate_tenant(tenant_id)
    name = sanitize_filename(filename)
    ext = extension_of(name)

    if ext not in UPLOAD_EXTENSIONS:
        supported = ", ".join(sorted(UPLOAD_EXTENSIONS))
        raise ValidationError(
            f"Unsupported file type '.{ext or '?'}'. Supported types: {supported}"
        )
    if not data:
        raise ValidationError("The uploaded file is empty")
    if len(data) > security_config.max_upload_bytes:
        limit_mb = security_config.max_upload_bytes // (1024 * 1024)
        raise ValidationError(f"File exceeds the {limit_mb} MB upload limit")
    _sniff(ext, data)

    sha = hashlib.sha256(data).hexdigest()
    document_id = make_document_id(tenant, sha)
    doc_dir = _doc_dir(tenant, document_id)

    with _write_lock:
        existing = _read_meta(doc_dir)
        if existing is not None and os.path.isfile(os.path.join(doc_dir, f"original.{existing.extension}")):
            logger.info("document.duplicate", extra={"detail": f"tenant={tenant} id={document_id}"})
            return existing, True

        os.makedirs(doc_dir, exist_ok=True)
        tmp = os.path.join(TEMP_FILES_PATH, f"upload_{uuid.uuid4().hex}.part")
        with open(tmp, "wb") as fh:
            fh.write(data)
        shutil.move(tmp, os.path.join(doc_dir, f"original.{ext}"))

        meta = DocumentMeta(
            document_id=document_id,
            tenant_id=tenant,
            filename=name,
            extension=ext,
            doc_type=UPLOAD_EXTENSIONS[ext],
            size_bytes=len(data),
            sha256=sha,
            created_at=_now(),
        )
        _write_meta(doc_dir, meta)

    logger.info(
        "document.stored",
        extra={"detail": f"tenant={tenant} id={document_id} type={meta.doc_type}", "bytes": len(data)},
    )
    return meta, False


def get_document(tenant_id: str, document_id: str) -> DocumentMeta:
    doc_dir = _doc_dir(tenant_id, document_id)
    meta = _read_meta(doc_dir)
    if meta is None:
        raise DocumentNotFoundError(document_id)
    return meta


def read_document_bytes(tenant_id: str, document_id: str) -> tuple[DocumentMeta, bytes]:
    meta = get_document(tenant_id, document_id)
    path = os.path.join(_doc_dir(tenant_id, document_id), f"original.{meta.extension}")
    try:
        with open(path, "rb") as fh:
            return meta, fh.read()
    except OSError as exc:
        raise DocumentNotFoundError(document_id) from exc


def update_document(tenant_id: str, document_id: str, **changes: Any) -> DocumentMeta:
    doc_dir = _doc_dir(tenant_id, document_id)
    with _write_lock:
        meta = _read_meta(doc_dir)
        if meta is None:
            raise DocumentNotFoundError(document_id)
        for key, value in changes.items():
            if hasattr(meta, key):
                setattr(meta, key, value)
        _write_meta(doc_dir, meta)
    return meta


def list_documents(tenant_id: str) -> list[DocumentMeta]:
    tenant_dir = _tenant_dir(tenant_id)
    if not os.path.isdir(tenant_dir):
        return []
    docs: list[DocumentMeta] = []
    for entry in sorted(os.listdir(tenant_dir)):
        if not is_document_id(entry):
            continue
        meta = _read_meta(os.path.join(tenant_dir, entry))
        if meta is not None:
            docs.append(meta)
    docs.sort(key=lambda m: m.created_at)
    return docs


def delete_document(tenant_id: str, document_id: str) -> None:
    """Remove the stored original, its metadata, its index, and cache entries."""
    doc_dir = _doc_dir(tenant_id, document_id)
    if _read_meta(doc_dir) is None:
        raise DocumentNotFoundError(document_id)
    with _write_lock:
        shutil.rmtree(doc_dir, ignore_errors=True)

    from mcp_server.services.cache import evict_document

    evict_document(document_id)
    logger.info("document.deleted", extra={"detail": f"tenant={tenant_id} id={document_id}"})
