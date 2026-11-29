# backend/api/tests/test_chat.py
"""Tests for the /api/chat router.

These tests use a mock ToolLoop so they never make real Gemini or MCP calls.
The AgentManager is injected fresh per test via dependency_overrides so there
is no shared state between tests.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.agent.agent_manager import AgentManager
from backend.agent.tool_loop import ToolLoop, StopReason, ToolLoopResult
from backend.api.app import create_app
from backend.api.auth import Principal, require_principal
from backend.api.dependencies import get_agent_manager
from backend.llm.base import Message


def _make_tool_loop(reply: str = "Hello from the agent.") -> ToolLoop:
    """Returns a ToolLoop whose run() always returns a fixed reply.

    Uses MagicMock so no LLM or MCP calls are made.
    """
    async def run(messages, conversation_id, context=None, on_event=None):
        return ToolLoopResult(
            messages=[*messages, Message.assistant(text=reply)],
            final_text=reply,
            tool_turns_used=0,
            stop_reason=StopReason.COMPLETED,
        )

    loop = MagicMock(spec=ToolLoop)
    loop.run = AsyncMock(side_effect=run)
    return loop

@pytest.fixture()
def agent_manager() -> AgentManager:
    return AgentManager(tool_loop=_make_tool_loop())


@pytest.fixture()
def client(agent_manager: AgentManager) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_agent_manager] = lambda: agent_manager
    app.dependency_overrides[require_principal] = lambda: Principal(tenant_id="default")
    # Disable lifespan so the test client doesn't try to connect MCP.
    return TestClient(app, raise_server_exceptions=True)


# ---------------------------------------------------------------------------
# POST /api/chat
# ---------------------------------------------------------------------------

def test_chat_new_conversation(client: TestClient) -> None:
    response = client.post("/api/chat", json={"message": "Hello"})
    assert response.status_code == 200
    body = response.json()
    assert "conversation_id" in body
    assert body["reply"] == "Hello from the agent."


def test_chat_returns_stable_conversation_id(client: TestClient) -> None:
    """Second message with the same id should reuse the same conversation."""
    first = client.post("/api/chat", json={"message": "First message"})
    cid = first.json()["conversation_id"]

    second = client.post("/api/chat", json={"conversation_id": cid, "message": "Second message"})
    assert second.status_code == 200
    assert second.json()["conversation_id"] == cid


def test_chat_unknown_conversation_id_returns_404(client: TestClient) -> None:
    response = client.post(
        "/api/chat",
        json={"conversation_id": "does-not-exist", "message": "Hello"},
    )
    assert response.status_code == 404


def test_chat_empty_message_rejected(client: TestClient) -> None:
    response = client.post("/api/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_missing_message_rejected(client: TestClient) -> None:
    response = client.post("/api/chat", json={})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /api/chat/conversations
# ---------------------------------------------------------------------------

def test_list_conversations_empty(client: TestClient) -> None:
    response = client.get("/api/chat/conversations")
    assert response.status_code == 200
    assert response.json() == []


def test_list_conversations_after_chat(client: TestClient) -> None:
    client.post("/api/chat", json={"message": "Hi"})
    response = client.get("/api/chat/conversations")
    assert response.status_code == 200
    assert len(response.json()) == 1
    entry = response.json()[0]
    assert "conversation_id" in entry
    assert "created_at" in entry
    assert "message_count" in entry


def test_list_conversations_counts_messages(client: TestClient) -> None:
    first = client.post("/api/chat", json={"message": "Turn 1"})
    cid = first.json()["conversation_id"]
    client.post("/api/chat", json={"conversation_id": cid, "message": "Turn 2"})

    convs = client.get("/api/chat/conversations").json()
    match = next(c for c in convs if c["conversation_id"] == cid)
    assert match["message_count"] == 2


def test_get_conversation_messages(client: TestClient) -> None:
    first = client.post("/api/chat", json={"message": "Hello there"})
    cid = first.json()["conversation_id"]
    client.post("/api/chat", json={"conversation_id": cid, "message": "How are you?"})

    response = client.get(f"/api/chat/{cid}/messages")
    assert response.status_code == 200
    body = response.json()
    assert body["conversation_id"] == cid
    assert body["message_count"] == 2
    assert [item["role"] for item in body["messages"]] == ["user", "assistant", "user", "assistant"]


# ---------------------------------------------------------------------------
# POST /api/chat/{conversation_id}/reset
# ---------------------------------------------------------------------------

def test_reset_conversation(client: TestClient) -> None:
    first = client.post("/api/chat", json={"message": "Turn 1"})
    cid = first.json()["conversation_id"]

    reset = client.post(f"/api/chat/{cid}/reset")
    assert reset.status_code == 200
    assert reset.json()["message_count"] == 0
    assert reset.json()["conversation_id"] == cid


def test_reset_unknown_conversation_returns_404(client: TestClient) -> None:
    response = client.post("/api/chat/does-not-exist/reset")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# DELETE /api/chat/{conversation_id}
# ---------------------------------------------------------------------------

def test_delete_conversation(client: TestClient) -> None:
    first = client.post("/api/chat", json={"message": "Hi"})
    cid = first.json()["conversation_id"]

    delete = client.delete(f"/api/chat/{cid}")
    assert delete.status_code == 204

    # Conversation should be gone — follow-up message returns 404.
    follow = client.post("/api/chat", json={"conversation_id": cid, "message": "Still here?"})
    assert follow.status_code == 404


def test_delete_unknown_conversation_returns_404(client: TestClient) -> None:
    response = client.delete("/api/chat/does-not-exist")
    assert response.status_code == 404



# ---------------------------------------------------------------------------
# POST /api/chat/stream (Batch C)
# ---------------------------------------------------------------------------

def _parse_sse(text: str) -> list[tuple[str, dict]]:
    import json
    events = []
    for frame in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines() if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_chat_stream_sends_conversation_then_reply(client: TestClient) -> None:
    with client.stream("POST", "/api/chat/stream", json={"message": "Hello"}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())
    events = _parse_sse(body)
    assert events[0][0] == "conversation"
    cid = events[0][1]["conversation_id"]
    assert events[-1] == ("reply", {"conversation_id": cid, "reply": "Hello from the agent."})
    # the streamed turn is saved like a normal one
    transcript = client.get(f"/api/chat/{cid}/messages").json()
    assert transcript["pending_message"] is None
    assert [m["role"] for m in transcript["messages"]] == ["user", "assistant"]



def test_chat_stream_on_busy_conversation_is_409(client: TestClient, agent_manager) -> None:
    from backend.api.dependencies import get_conversation_runner
    cid = client.post("/api/chat", json={"message": "Hello"}).json()["conversation_id"]
    runner = get_conversation_runner(agent_manager)
    runner._in_flight.add(cid)          # simulate a turn already running
    try:
        response = client.post("/api/chat/stream", json={"message": "again", "conversation_id": cid})
        assert response.status_code == 409
    finally:
        runner._in_flight.discard(cid)
