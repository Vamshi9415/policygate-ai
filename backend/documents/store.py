"""Document metadata registry.

Holds **metadata only** — who owns a document, its name, type, size, hash and
ingestion status.  The document's bytes, extracted text, chunks and vectors
live in the DocRAG service and never enter this database.

Every query is keyed by ``(owner, document_id)``; there is no method that
looks a document up by ID alone, so tenant isolation cannot be forgotten at a
call site.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from pymongo import ASCENDING
from pymongo.collection import Collection

from backend.policy.mongo_connection import MongoSettings, create_mongo_client

STATUS_PROCESSING = "processing"
STATUS_READY = "ready"
STATUS_FAILED = "failed"


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


@dataclass
class DocumentRecord:
    document_id: str
    owner: str
    filename: str
    doc_type: str
    size_bytes: int
    sha256: str
    status: str = STATUS_PROCESSING
    chunk_count: int = 0
    content_length: int = 0
    detected_language: str | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=_utcnow)
    updated_at: datetime = field(default_factory=_utcnow)


@runtime_checkable
class DocumentStore(Protocol):
    def upsert(self, record: DocumentRecord) -> DocumentRecord: ...
    def get(self, owner: str, document_id: str) -> DocumentRecord: ...
    def list(self, owner: str) -> list[DocumentRecord]: ...
    def delete(self, owner: str, document_id: str) -> None: ...
    def close(self) -> None: ...


def _missing(document_id: str) -> KeyError:
    return KeyError(f"Document '{document_id}' not found")


class InMemoryDocumentStore(DocumentStore):
    def __init__(self) -> None:
        self._docs: dict[tuple[str, str], DocumentRecord] = {}

    def upsert(self, record: DocumentRecord) -> DocumentRecord:
        key = (record.owner, record.document_id)
        existing = self._docs.get(key)
        stored = replace(
            deepcopy(record),
            created_at=existing.created_at if existing else record.created_at,
            updated_at=_utcnow(),
        )
        self._docs[key] = stored
        return deepcopy(stored)

    def get(self, owner: str, document_id: str) -> DocumentRecord:
        record = self._docs.get((owner, document_id))
        if record is None:
            raise _missing(document_id)
        return deepcopy(record)

    def list(self, owner: str) -> list[DocumentRecord]:
        docs = [deepcopy(r) for (o, _), r in self._docs.items() if o == owner]
        return sorted(docs, key=lambda r: r.created_at)

    def delete(self, owner: str, document_id: str) -> None:
        if (owner, document_id) not in self._docs:
            raise _missing(document_id)
        del self._docs[(owner, document_id)]

    def close(self) -> None:
        return None


def _to_doc(record: DocumentRecord) -> dict[str, Any]:
    return {
        "document_id": record.document_id,
        "owner": record.owner,
        "filename": record.filename,
        "doc_type": record.doc_type,
        "size_bytes": record.size_bytes,
        "sha256": record.sha256,
        "status": record.status,
        "chunk_count": record.chunk_count,
        "content_length": record.content_length,
        "detected_language": record.detected_language,
        "error": record.error,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


def _from_doc(doc: dict[str, Any]) -> DocumentRecord:
    return DocumentRecord(
        document_id=doc["document_id"],
        owner=doc["owner"],
        filename=doc.get("filename", ""),
        doc_type=doc.get("doc_type", "unknown"),
        size_bytes=int(doc.get("size_bytes", 0)),
        sha256=doc.get("sha256", ""),
        status=doc.get("status", STATUS_PROCESSING),
        chunk_count=int(doc.get("chunk_count", 0)),
        content_length=int(doc.get("content_length", 0)),
        detected_language=doc.get("detected_language"),
        error=doc.get("error"),
        created_at=doc.get("created_at", _utcnow()),
        updated_at=doc.get("updated_at", _utcnow()),
    )


class MongoDocumentStore(DocumentStore):
    def __init__(self) -> None:
        settings = MongoSettings.from_env()
        self._client = create_mongo_client()
        self._collection: Collection = self._client[settings.db_name]["documents"]
        self._collection.create_index(
            [("owner", ASCENDING), ("document_id", ASCENDING)], unique=True
        )

    def upsert(self, record: DocumentRecord) -> DocumentRecord:
        doc = _to_doc(replace(record, updated_at=_utcnow()))
        created_at = doc.pop("created_at")
        self._collection.update_one(
            {"owner": record.owner, "document_id": record.document_id},
            {"$set": doc, "$setOnInsert": {"created_at": created_at}},
            upsert=True,
        )
        return self.get(record.owner, record.document_id)

    def get(self, owner: str, document_id: str) -> DocumentRecord:
        doc = self._collection.find_one(
            {"owner": owner, "document_id": document_id}, {"_id": 0}
        )
        if doc is None:
            raise _missing(document_id)
        return _from_doc(doc)

    def list(self, owner: str) -> list[DocumentRecord]:
        docs = self._collection.find({"owner": owner}, {"_id": 0}).sort("created_at", ASCENDING)
        return [_from_doc(doc) for doc in docs]

    def delete(self, owner: str, document_id: str) -> None:
        result = self._collection.delete_one({"owner": owner, "document_id": document_id})
        if result.deleted_count == 0:
            raise _missing(document_id)

    def close(self) -> None:
        self._client.close()
