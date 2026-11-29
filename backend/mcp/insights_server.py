# backend/mcp/insights_server.py
"""
"Ask your audit log": natural-language analytics over the agent's own
policy decisions, as an MCP server.

Users can ask "which tools were blocked this week?" or "how many approvals
did I need yesterday?".  The design choice that matters is how the question
becomes a database query.  Letting the model write raw MongoDB queries (or
SQL) is the classic text-to-query trap: injection, unbounded scans, reading
other tenants' data.  Instead the model fills in a small, **validated,
structured** request (time window, optional tool/outcome filters, a group-by
from a fixed list).  The server builds the query itself, always scoped to the
caller's own conversations.  The LLM handles language; code handles data
access.

Tenancy: ``tenant_id`` is a server-controlled parameter (bound by the
backend from the authenticated caller).  Only audit rows for conversations
that tenant owns are counted.  No raw arguments or reason text are returned,
only names, outcomes and counts.

Run as a stdio subprocess by the backend; see backend/api/dependencies.py.
See docs/FIXES_NOTES.md (Batch D).
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

GROUP_BY = ("tool", "outcome", "day", "conversation")
OUTCOMES = ("allowed", "blocked", "rewritten", "approved", "rejected",
            "approval_timed_out", "budget_exceeded")
MAX_WINDOW_HOURS = 24 * 90
MAX_ROWS_SCANNED = 20_000
_TENANT_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class AuditSource(Protocol):
    def conversation_ids(self, tenant_id: str) -> list[str]: ...
    def logs(self, conversation_ids: list[str], since: datetime, limit: int) -> Iterable[dict]: ...


class MongoAuditSource:
    def __init__(self) -> None:
        from backend.policy.mongo_connection import MongoSettings, create_mongo_client
        settings = MongoSettings.from_env()
        db = create_mongo_client()[settings.db_name]
        self._conversations = db["chat_conversations"]
        self._logs = db["policy_logs"]

    def conversation_ids(self, tenant_id: str) -> list[str]:
        query = {"owner": tenant_id} if tenant_id != "default" else \
            {"$or": [{"owner": "default"}, {"owner": None}, {"owner": {"$exists": False}}]}
        return [d["conversation_id"] for d in self._conversations.find(query, {"conversation_id": 1, "_id": 0})]

    def logs(self, conversation_ids: list[str], since: datetime, limit: int) -> Iterable[dict]:
        return self._logs.find(
            {"conversation_id": {"$in": conversation_ids}, "timestamp": {"$gte": since}},
            {"_id": 0, "conversation_id": 1, "tool_name": 1, "outcome": 1, "timestamp": 1},
        ).limit(limit)


def summarize(
    source: AuditSource,
    tenant_id: str,
    since_hours: float = 24,
    group_by: str = "tool",
    tool_name: str | None = None,
    outcome: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Validated, tenant-scoped aggregation of policy decisions."""
    if not isinstance(tenant_id, str) or not _TENANT_RE.match(tenant_id):
        return {"error": "invalid tenant_id"}
    if group_by not in GROUP_BY:
        return {"error": f"group_by must be one of {list(GROUP_BY)}"}
    if outcome is not None and outcome not in OUTCOMES:
        return {"error": f"outcome must be one of {list(OUTCOMES)}"}
    try:
        hours = float(since_hours)
    except (TypeError, ValueError):
        return {"error": "since_hours must be a number"}
    hours = max(1.0, min(hours, MAX_WINDOW_HOURS))
    now = now or datetime.now(tz=timezone.utc)
    since = now - timedelta(hours=hours)

    conversations = source.conversation_ids(tenant_id)
    if not conversations:
        return {"since": since.isoformat(), "total": 0, "groups": [], "conversations": 0}

    counts: Counter[str] = Counter()
    total = scanned = 0
    for row in source.logs(conversations, since, MAX_ROWS_SCANNED):
        scanned += 1
        name = row.get("tool_name", "")
        if name.startswith("__"):                # internal rows, e.g. budget checks
            if outcome != "budget_exceeded" or row.get("outcome") != "budget_exceeded":
                continue
        if tool_name and name != tool_name:
            continue
        if outcome and row.get("outcome") != outcome:
            continue
        total += 1
        if group_by == "tool":
            key = name
        elif group_by == "outcome":
            key = row.get("outcome", "unknown")
        elif group_by == "day":
            stamp = row.get("timestamp")
            key = stamp.date().isoformat() if isinstance(stamp, datetime) else "unknown"
        else:
            key = row.get("conversation_id", "unknown")
        counts[key] += 1

    return {
        "since": since.isoformat(),
        "window_hours": hours,
        "filters": {"tool_name": tool_name, "outcome": outcome},
        "total": total,
        "group_by": group_by,
        "groups": [{"key": k, "count": c} for k, c in counts.most_common(50)],
        "conversations": len(conversations),
        # The scan limit applies to rows read, before filtering.
        "truncated": scanned >= MAX_ROWS_SCANNED,
    }


mcp = FastMCP("insights")
_source: AuditSource | None = None


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def audit_summary(
    since_hours: float = 24,
    group_by: str = "tool",
    tool_name: str | None = None,
    outcome: str | None = None,
    tenant_id: str = "",
) -> dict[str, Any]:
    """Answer questions about this user's own agent activity from the policy
    audit log: which tools were called, blocked, approved or rejected, and
    when.  Translate the user's question into these parameters:

    since_hours: how far back to look (1 to 2160; e.g. 24 = last day, 168 = last week)
    group_by:    "tool" | "outcome" | "day" | "conversation"
    tool_name:   optional exact tool name to filter on
    outcome:     optional: allowed | blocked | rewritten | approved | rejected |
                 approval_timed_out | budget_exceeded

    Returns counts per group (no arguments or message text)."""
    global _source
    if _source is None:
        _source = MongoAuditSource()
    return summarize(_source, tenant_id, since_hours, group_by, tool_name, outcome)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    mcp.run()
