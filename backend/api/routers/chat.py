# backend/api/routers/chat.py
"""Chat API routes — the thin FastAPI surface over the existing Agent.

Execution flow for POST /api/chat
----------------------------------
  FastAPI                       (auth → Principal, validates ChatRequest)
      ↓
  AgentManager.get_or_create(conversation_id, owner=tenant)
      ↓
  agent.chat(message, context={tenant_id})
      ↓
  ToolLoop.run(messages, conversation_id, context)
      ↓
  PolicyEngine.evaluate / check_budget        ← every tool call, incl. DocRAG
      ↓
  ToolRegistry.execute
      ↓
  MCPManager → MCP servers (local-crud, context7, docrag)
      ↓
  ChatResponse

FastAPI never touches the LLM, MCP, or PolicyEngine directly.  All
business logic lives in the layers below.

Conversations are scoped to the authenticated tenant: another tenant's
conversation id is a 404.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.responses import StreamingResponse

from backend.agent.agent_manager import AgentManager
from backend.api.auth import Principal, require_principal
from backend.agent.conversation_runner import ConversationBusy, ConversationRunner
from backend.api.dependencies import get_agent_manager, get_conversation_runner, get_document_service
from backend.api.schemas_chat import (
    ChatRequest,
    ChatResponse,
    ChatMessage,
    ConversationSummary,
    ConversationTranscript,
)
from backend.documents.service import DocumentError, DocumentService
from backend.llm.base import LLMError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])


# ---------------------------------------------------------------------------
# Shared request preparation
# ---------------------------------------------------------------------------

_LLM_FAILED_DETAIL = (
    "The language model request failed. Check the Gemini API key "
    "configuration and quota, then try again."
)
_BUSY_DETAIL = "A reply is still being generated for this conversation."


def _prepare_turn(payload: ChatRequest, principal: Principal, runner: ConversationRunner):
    """Attach document notes to the message and open the conversation.
    Raises HTTPException for bad attachments or missing LLM configuration."""
    message = payload.message
    if payload.document_ids:
        # Resolved lazily so chat without attachments needs no document service.
        documents: DocumentService = get_document_service()
        try:
            note = documents.describe_attachments(principal.tenant_id, payload.document_ids)
        except DocumentError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        if note:
            message = f"{message}\n\n{note}"

    try:
        agent = runner.open(payload.conversation_id, owner=principal.tenant_id)
    except ValueError as exc:
        if "No Gemini API keys found" in str(exc):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        raise
    return message, agent


def _sse(event: str, data: dict) -> str:
    """One server-sent event frame."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


# ---------------------------------------------------------------------------
# POST /api/chat
# ---------------------------------------------------------------------------

@router.post("", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    principal: Principal = Depends(require_principal),
    runner: ConversationRunner = Depends(get_conversation_runner),
) -> ChatResponse:
    """Sends a message to the agent and returns its reply.

    If ``conversation_id`` is null, a new conversation is created and its id
    is included in the response.  ``document_ids`` attaches previously
    uploaded documents to this message so the agent knows which document IDs
    to use; each must belong to the caller.
    """
    message, agent = _prepare_turn(payload, principal, runner)
    cid = agent.conversation_id

    logger.info(
        "Chat request | conversation=%s | tenant=%s | message_length=%d | attachments=%d",
        cid, principal.tenant_id, len(payload.message), len(payload.document_ids),
    )

    t0 = time.perf_counter()
    try:
        # Durable turn (pending message saved first), one turn at a time.
        reply = await runner.run_turn(agent, message, context=principal.context())
    except ConversationBusy as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=_BUSY_DETAIL,
        ) from exc
    except LLMError as exc:
        # Provider failure (bad/expired key, quota, outage).  The detail is
        # generic on purpose: provider error text can echo request content.
        logger.error("LLM call failed | conversation=%s | %s", cid, type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=_LLM_FAILED_DETAIL,
        ) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000

    logger.info(
        "Chat reply   | conversation=%s | reply_length=%d | duration_ms=%.1f",
        cid, len(reply), elapsed_ms,
    )

    return ChatResponse(conversation_id=cid, reply=reply)


# ---------------------------------------------------------------------------
# POST /api/chat/stream
# ---------------------------------------------------------------------------

@router.post("/stream")
async def chat_stream(
    payload: ChatRequest,
    principal: Principal = Depends(require_principal),
    runner: ConversationRunner = Depends(get_conversation_runner),
) -> StreamingResponse:
    """Same as POST /api/chat, but streams progress as server-sent events.

    Events, in order:

    - ``conversation``: ``{"conversation_id"}``, sent first, so a new chat
      learns its id at once.
    - ``progress``: tool-loop steps, e.g. ``{"type": "tool_call", "tool": ...}``,
      ``{"type": "policy", "allowed": ..., "outcome": ...}``.  These never
      include tool arguments or tool output.
    - ``reply``: ``{"conversation_id", "reply"}``, the final answer.
    - ``error``: ``{"status", "detail"}``, if the turn failed.

    If the client disconnects, the turn is *not* cancelled: it finishes and is
    saved, exactly like the non-streaming endpoint, so nothing is lost.
    (POST + fetch streaming is used rather than EventSource, which can only
    send GET requests.)
    """
    message, agent = _prepare_turn(payload, principal, runner)
    cid = agent.conversation_id
    if runner.is_running(cid):
        # Refuse with a real 409 before the stream starts (not a 200 + error event).
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_BUSY_DETAIL)
    queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()

    async def on_event(event: dict) -> None:
        await queue.put(("progress", event))

    async def work() -> None:
        try:
            reply = await runner.run_turn(agent, message, context=principal.context(),
                                          on_event=on_event)
            await queue.put(("reply", {"conversation_id": cid, "reply": reply}))
        except ConversationBusy:
            await queue.put(("error", {"status": 409, "detail": _BUSY_DETAIL}))
        except LLMError as exc:
            logger.error("LLM call failed | conversation=%s | %s", cid, type(exc).__name__)
            await queue.put(("error", {"status": 502, "detail": _LLM_FAILED_DETAIL}))
        except Exception:
            logger.exception("Streaming chat turn failed | conversation=%s", cid)
            await queue.put(("error", {"status": 500, "detail": "Internal error."}))
        finally:
            await queue.put(None)

    # Kept alive independently of the response: see "client disconnects" above.
    task = asyncio.create_task(work(), name=f"chat-stream-{cid}")
    _STREAM_TASKS.add(task)
    task.add_done_callback(_STREAM_TASKS.discard)

    async def frames():
        yield _sse("conversation", {"conversation_id": cid})
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=_HEARTBEAT_SECONDS)
            except asyncio.TimeoutError:
                # Nothing to report (e.g. waiting minutes for an approval).
                # An SSE comment keeps proxies' idle timeouts from cutting the
                # connection; clients ignore it.
                yield ": ping\n\n"
                continue
            if item is None:
                return
            yield _sse(*item)

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Strong references to in-flight streaming turns (a task with no reference
# can be garbage-collected mid-run).
_STREAM_TASKS: set[asyncio.Task] = set()
_HEARTBEAT_SECONDS = 15.0


async def shutdown_streams() -> None:
    """Cancel streaming turns still running at application shutdown."""
    for task in list(_STREAM_TASKS):
        task.cancel()
    if _STREAM_TASKS:
        await asyncio.gather(*_STREAM_TASKS, return_exceptions=True)


# ---------------------------------------------------------------------------
# GET /api/chat/{conversation_id}/messages
# ---------------------------------------------------------------------------

@router.get("/{conversation_id}/messages", response_model=ConversationTranscript)
async def get_messages(
    conversation_id: str,
    principal: Principal = Depends(require_principal),
    manager: AgentManager = Depends(get_agent_manager),
) -> ConversationTranscript:
    transcript = manager.get_transcript(conversation_id, owner=principal.tenant_id)
    messages = [
        ChatMessage(role=message.role, content=message.content or "")
        for message in transcript.messages
        if message.role in {"user", "assistant"} and (message.content or "").strip()
    ]
    return ConversationTranscript(
        conversation_id=conversation_id,
        created_at=transcript.created_at,
        message_count=transcript.message_count,
        messages=messages,
        pending_message=transcript.pending_message,
    )


# ---------------------------------------------------------------------------
# GET /api/chat/conversations
# ---------------------------------------------------------------------------

@router.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(
    principal: Principal = Depends(require_principal),
    manager: AgentManager = Depends(get_agent_manager),
) -> list[ConversationSummary]:
    """Returns metadata for the caller's conversations, oldest first."""
    metas = manager.list_conversations(owner=principal.tenant_id)
    return [
        ConversationSummary(
            conversation_id=meta.conversation_id,
            created_at=meta.created_at,
            message_count=meta.message_count,
        )
        for meta in metas
    ]


# ---------------------------------------------------------------------------
# POST /api/chat/{conversation_id}/reset
# ---------------------------------------------------------------------------

@router.post("/{conversation_id}/reset", response_model=ConversationSummary)
async def reset_conversation(
    conversation_id: str,
    principal: Principal = Depends(require_principal),
    manager: AgentManager = Depends(get_agent_manager),
) -> ConversationSummary:
    """Clears the history for one conversation back to the system prompt."""
    manager.reset(conversation_id, owner=principal.tenant_id)
    transcript = manager.get_transcript(conversation_id, owner=principal.tenant_id)
    logger.info("Reset conversation %s via API", conversation_id)
    return ConversationSummary(
        conversation_id=transcript.conversation_id,
        created_at=transcript.created_at,
        message_count=transcript.message_count,
    )


# ---------------------------------------------------------------------------
# DELETE /api/chat/{conversation_id}
# ---------------------------------------------------------------------------

@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: str,
    principal: Principal = Depends(require_principal),
    manager: AgentManager = Depends(get_agent_manager),
) -> Response:
    """Deletes a conversation and its Agent."""
    manager.delete(conversation_id, owner=principal.tenant_id)
    logger.info("Deleted conversation %s via API", conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
