# backend/mcp/memory_server.py
"""
Long-term memory as an MCP server ("governed memory").

The agent can remember facts about a user across conversations: "my team
uses the Munich office", "always answer in Telugu".  The memory is exposed
as ordinary MCP *tools* rather than wired into the prompt behind the scenes.
That means every read and write of memory goes through the same machinery
as any other tool:

    PolicyEngine  rules can block, rewrite, or require approval for
                  remember/forget (e.g. a MAX_LENGTH constraint on facts)
    Audit log     every memory write is a logged, reviewable decision
    Tenancy       ``tenant_id`` is a server-controlled parameter: the backend
                  fills it from the authenticated caller, so one tenant can
                  never read or write another's memories

Recall is keyword relevance (BM25) over the tenant's facts, which is enough
for a few hundred short facts and needs no extra model.  Memory text comes
back to the model as a tool result, so the tool loop wraps it as untrusted
data like any other tool output.  That matters: a stored "fact" could be an
injection attempt that persists across sessions ("memory poisoning", OWASP
Agentic ASI06).

``tenant_id`` defaults to "" (invalid), so a call that somehow arrives
without the backend's binding fails closed instead of landing in the
default tenant.

Storage: MongoDB collection ``agent_memories`` when the MONGO_* environment is
present, else an in-memory store (development).  Run as a stdio subprocess by
the backend; see backend/api/dependencies.py.  See docs/FIXES_NOTES.md (Batch D).
"""
from __future__ import annotations

import os
import re
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

# Run as a script (stdio subprocess), the project root is not on sys.path.
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from backend.core.text_ranking import bm25_scores, tokens as _tokens  # noqa: E402

MAX_FACT_CHARS = 500
MAX_FACTS_PER_TENANT = 500
_TENANT_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

class MemoryStore(Protocol):
    def add(self, tenant_id: str, fact: str) -> dict[str, Any]: ...
    def all(self, tenant_id: str) -> list[dict[str, Any]]: ...
    def delete(self, tenant_id: str, memory_id: str) -> bool: ...


class InMemoryMemoryStore:
    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(self, tenant_id: str, fact: str) -> dict[str, Any]:
        row = {"id": uuid.uuid4().hex[:12], "tenant_id": tenant_id, "fact": fact,
               "created_at": _now()}
        with self._lock:
            self._rows.append(row)
        return dict(row)

    def all(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._rows if r["tenant_id"] == tenant_id]

    def delete(self, tenant_id: str, memory_id: str) -> bool:
        with self._lock:
            before = len(self._rows)
            self._rows = [r for r in self._rows
                          if not (r["tenant_id"] == tenant_id and r["id"] == memory_id)]
            return len(self._rows) < before


class MongoMemoryStore:
    def __init__(self) -> None:
        from backend.policy.mongo_connection import MongoSettings, create_mongo_client
        settings = MongoSettings.from_env()
        self._collection = create_mongo_client()[settings.db_name]["agent_memories"]
        self._collection.create_index([("tenant_id", 1), ("created_at", 1)])

    def add(self, tenant_id: str, fact: str) -> dict[str, Any]:
        row = {"id": uuid.uuid4().hex[:12], "tenant_id": tenant_id, "fact": fact,
               "created_at": _now()}
        self._collection.insert_one(dict(row))
        return row

    def all(self, tenant_id: str) -> list[dict[str, Any]]:
        return list(self._collection.find({"tenant_id": tenant_id}, {"_id": 0})
                    .sort("created_at", 1).limit(MAX_FACTS_PER_TENANT))

    def delete(self, tenant_id: str, memory_id: str) -> bool:
        return self._collection.delete_one({"tenant_id": tenant_id, "id": memory_id}).deleted_count == 1


def _default_store() -> MemoryStore:
    if all(os.getenv(v) for v in ("MONGO_USER", "MONGO_PASS", "MONGO_HOST_URI", "MONGO_DB_NAME")):
        try:
            return MongoMemoryStore()
        except Exception as exc:   # fall back rather than kill the server
            print(f"memory server: MongoDB unavailable ({type(exc).__name__}); using in-memory store",
                  file=sys.stderr)
    return InMemoryMemoryStore()


# ---------------------------------------------------------------------------
# Logic (pure functions over a store: unit-testable without MCP)
# ---------------------------------------------------------------------------

def _tenant(tenant_id: str) -> str:
    if not isinstance(tenant_id, str) or not _TENANT_RE.match(tenant_id):
        raise ValueError("invalid tenant_id")
    return tenant_id


def remember_fact(store: MemoryStore, tenant_id: str, fact: str) -> dict[str, Any]:
    tenant = _tenant(tenant_id)
    fact = " ".join(str(fact or "").split())
    if not fact:
        return {"error": "fact must not be empty"}
    if len(fact) > MAX_FACT_CHARS:
        return {"error": f"fact is too long ({len(fact)} > {MAX_FACT_CHARS} characters); "
                         "store one short, self-contained fact"}
    existing = store.all(tenant)
    for row in existing:
        if row["fact"].lower() == fact.lower():
            return {"status": "already_known", "memory_id": row["id"], "fact": row["fact"]}
    if len(existing) >= MAX_FACTS_PER_TENANT:
        return {"error": "memory is full; forget something first"}
    row = store.add(tenant, fact)
    return {"status": "remembered", "memory_id": row["id"], "fact": row["fact"]}


def recall_facts(store: MemoryStore, tenant_id: str, query: str, top_k: int = 5) -> dict[str, Any]:
    tenant = _tenant(tenant_id)
    top_k = max(1, min(int(top_k), 20))
    rows = store.all(tenant)
    if not rows:
        return {"memories": [], "count": 0}
    query_tokens = _tokens(query or "")
    if query_tokens:
        scores = bm25_scores([_tokens(r["fact"]) for r in rows], query_tokens)
        ranked = [r for sc, r in sorted(zip(scores, rows), key=lambda p: p[0], reverse=True) if sc > 0]
    else:
        ranked = list(reversed(rows))          # no query: most recent first
    return {
        "memories": [{"memory_id": r["id"], "fact": r["fact"],
                      "created_at": str(r.get("created_at", ""))} for r in ranked[:top_k]],
        "count": len(rows),
    }


def forget_fact(store: MemoryStore, tenant_id: str, memory_id: str) -> dict[str, Any]:
    tenant = _tenant(tenant_id)
    if store.delete(tenant, str(memory_id)):
        return {"status": "forgotten", "memory_id": memory_id}
    return {"error": "no such memory", "memory_id": memory_id}


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

mcp = FastMCP("memory")
_store: MemoryStore | None = None


def _get_store() -> MemoryStore:
    global _store
    if _store is None:
        _store = _default_store()
    return _store


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False))
def remember(fact: str, tenant_id: str = "") -> dict[str, Any]:
    """Save ONE short, durable fact about the user or their preferences so it
    can be used in future conversations (e.g. "Prefers answers in bullet
    points", "Works on the APAC sales team").  Only store things the user
    stated or clearly wants remembered; never store secrets or passwords."""
    return remember_fact(_get_store(), tenant_id, fact)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def recall(query: str = "", top_k: int = 5, tenant_id: str = "") -> dict[str, Any]:
    """Look up remembered facts about the user relevant to a topic.  Call it
    when personal context or past preferences could change your answer.
    An empty query returns the most recent memories."""
    return recall_facts(_get_store(), tenant_id, query, top_k)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))
def forget(memory_id: str, tenant_id: str = "") -> dict[str, Any]:
    """Delete one remembered fact by its memory_id (from recall).  Use when
    the user asks you to forget something or a fact is no longer true."""
    return forget_fact(_get_store(), tenant_id, memory_id)


if __name__ == "__main__":
    mcp.run()   # stdio; see the sys.path note at the top
