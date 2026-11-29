"""Long-term memory and audit insights MCP servers (Batch D, docs/FIXES_NOTES.md)."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend.mcp.insights_server import summarize
from backend.mcp.memory_server import (
    MAX_FACT_CHARS,
    InMemoryMemoryStore,
    forget_fact,
    recall_facts,
    remember_fact,
)

ROOT = Path(__file__).resolve().parents[1]


# --- memory ----------------------------------------------------------------------

def test_remember_recall_forget_round_trip():
    store = InMemoryMemoryStore()
    a = remember_fact(store, "acme", "Prefers answers as bullet points")
    remember_fact(store, "acme", "Works on the APAC sales team in Singapore")
    assert a["status"] == "remembered"
    hits = recall_facts(store, "acme", "which sales team region?")["memories"]
    assert hits[0]["fact"].startswith("Works on the APAC")
    assert forget_fact(store, "acme", a["memory_id"])["status"] == "forgotten"
    assert recall_facts(store, "acme", "")["count"] == 1


def test_memories_are_isolated_per_tenant():
    store = InMemoryMemoryStore()
    fact = remember_fact(store, "acme", "Secret project codename Falcon")
    assert recall_facts(store, "globex", "Falcon")["memories"] == []
    assert "error" in forget_fact(store, "globex", fact["memory_id"]), "cannot delete another tenant's memory"
    assert recall_facts(store, "acme", "Falcon")["count"] == 1


def test_memory_validation():
    store = InMemoryMemoryStore()
    assert "error" in remember_fact(store, "acme", "")
    assert "too long" in remember_fact(store, "acme", "x" * (MAX_FACT_CHARS + 1))["error"]
    remember_fact(store, "acme", "Likes tea")
    assert remember_fact(store, "acme", "likes   TEA")["status"] == "already_known"
    try:
        remember_fact(store, "../etc", "x")
        raise AssertionError("bad tenant accepted")
    except ValueError:
        pass


# --- insights ----------------------------------------------------------------------

class FakeAudit:
    def __init__(self, owners, rows):
        self.owners, self.rows = owners, rows

    def conversation_ids(self, tenant_id):
        return [c for c, owner in self.owners.items() if owner == tenant_id]

    def logs(self, conversation_ids, since, limit):
        return [r for r in self.rows if r["conversation_id"] in conversation_ids and r["timestamp"] >= since]


NOW = datetime(2026, 11, 21, 12, tzinfo=timezone.utc)


def _row(cid, tool, outcome, hours_ago):
    return {"conversation_id": cid, "tool_name": tool, "outcome": outcome,
            "timestamp": NOW - timedelta(hours=hours_ago)}


AUDIT = FakeAudit(
    {"c1": "acme", "c2": "acme", "c3": "globex"},
    [_row("c1", "delete_record", "blocked", 1), _row("c1", "docrag.retrieve_chunks", "allowed", 2),
     _row("c2", "delete_record", "blocked", 30), _row("c2", "__budget_check__", "allowed", 1),
     _row("c3", "delete_record", "blocked", 1)],
)


def test_audit_summary_is_scoped_filtered_and_grouped():
    out = summarize(AUDIT, "acme", since_hours=24, group_by="tool", outcome="blocked", now=NOW)
    assert out["total"] == 1 and out["groups"] == [{"key": "delete_record", "count": 1}], \
        "globex's row and the 30-hour-old row are excluded"
    week = summarize(AUDIT, "acme", since_hours=168, group_by="outcome", now=NOW)
    assert {g["key"]: g["count"] for g in week["groups"]} == {"blocked": 2, "allowed": 1}, \
        "internal budget-check rows are not counted as tool calls"


def test_audit_summary_rejects_invalid_requests():
    assert "error" in summarize(AUDIT, "acme", group_by="arguments", now=NOW)
    assert "error" in summarize(AUDIT, "acme", outcome="drop table", now=NOW)
    assert "error" in summarize(AUDIT, "acme'; --", now=NOW)
    clamped = summarize(AUDIT, "acme", since_hours=10 ** 9, now=NOW)
    assert clamped["window_hours"] == 24 * 90


# --- real stdio round trip through the backend's transport + registry -------------

async def test_memory_server_over_stdio_with_tenant_binding(tmp_path, monkeypatch):
    from backend.mcp.manager import MCPManager
    from backend.mcp.registry import ToolRegistry
    from backend.mcp.transport.stdio_transport import StdioTransport

    transport = StdioTransport("memory", sys.executable, [str(ROOT / "backend/mcp/memory_server.py")],
                               env={"PYTHONPATH": str(ROOT)}, tool_timeout=15,
                               connect_timeout=90)   # no MONGO_*: in-memory; slow start under load
    manager = MCPManager()
    manager.register(transport)
    await manager.connect_all()
    try:
        registry = ToolRegistry(manager)
        await registry.discover()
        names = {t.name for t in registry.list()}
        assert {"memory.remember", "memory.recall", "memory.forget"} <= names
        recall = registry.resolve("memory.recall")
        assert recall.read_only and not registry.resolve("memory.forget").read_only
        assert "tenant_id" not in recall.input_schema.get("properties", {}), "hidden from the model"

        args = registry.bind_context("memory.remember", {"fact": "Uses dark mode", "tenant_id": "evil"},
                                     {"tenant_id": "acme"})
        assert args["tenant_id"] == "acme", "the model cannot choose the tenant"
        await registry.execute("memory.remember", args)
        result = await registry.execute("memory.recall", registry.bind_context(
            "memory.recall", {"query": "dark mode"}, {"tenant_id": "acme"}))
        assert "Uses dark mode" in result.content[0].text
    finally:
        await manager.disconnect_all()


def test_truncation_is_reported_even_when_filters_hide_rows(monkeypatch):
    from backend.mcp import insights_server
    monkeypatch.setattr(insights_server, "MAX_ROWS_SCANNED", 3)
    out = summarize(AUDIT, "acme", since_hours=168, outcome="rejected", now=NOW)
    assert out["total"] == 0 and out["truncated"] is True


def test_non_ascii_facts_are_searchable():
    store = InMemoryMemoryStore()
    remember_fact(store, "acme", "ఇష్టమైన భాష తెలుగు")
    remember_fact(store, "acme", "Prefers short answers")
    assert recall_facts(store, "acme", "తెలుగు")["memories"][0]["fact"].endswith("తెలుగు")


def test_missing_tenant_fails_closed():
    import pytest
    from backend.mcp.memory_server import recall
    with pytest.raises(ValueError):
        recall("anything")                      # no tenant bound
