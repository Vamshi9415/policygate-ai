# backend/agent/conversation_runner.py
"""
ConversationRunner: runs chat turns *durably*, one at a time per conversation.

Used by both chat endpoints (plain and streaming), so the rules live in one
place:

1. **One turn at a time per conversation.**  Agent is not safe for
   overlapping turns (see Agent's docstring), so a second turn on a busy
   conversation is refused with ConversationBusy (HTTP 409) instead of
   corrupting history.

2. **Durable turns.**  Before the agent runs, the user's message is saved as
   the transcript's ``pending_message``; saving the finished turn clears it.
   A turn can run for minutes while a tool call waits for human approval.
   If the server restarts in that window, the message is not lost:

3. **Resume after approval.**  When an admin approves a request whose
   conversation has a pending message and no turn in flight (its original
   request died with the old process), the runner re-runs that turn in the
   background.  The model repeats the tool call, the policy engine finds the
   now-APPROVED approval for the same call and lets it through, and the
   answer is saved, ready when the user returns.  This is the
   "interrupt / resume" pattern of durable agent frameworks (LangGraph,
   Temporal), built here from pieces the platform already had.

A turn that fails normally (provider error, bug) clears its pending message:
the user saw the error and can resend.  Only a turn that never finished
(cancellation, crash, shutdown) stays pending.

Store calls are sync PyMongo, so they run in a worker thread
(``asyncio.to_thread``) to keep the event loop free.

**Single worker.**  The "turn in flight" set is per process.  Run the backend
with one worker (it already must: AgentManager caches conversations in
memory).  Approvals are single use (see policy/models.ApprovalRequest), so
even a duplicated resume cannot execute an approved write twice; it would
ask for a new approval instead.
See docs/FIXES_NOTES.md (Batch C).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

from .agent import Agent
from .agent_manager import AgentManager

logger = logging.getLogger(__name__)

EventSink = Callable[[dict[str, Any]], Awaitable[None]]


class ConversationBusy(Exception):
    """A turn is already running for this conversation."""


class ConversationRunner:

    def __init__(self, manager: AgentManager):
        self._manager = manager
        self._in_flight: set[str] = set()
        self._background: set[asyncio.Task] = set()   # strong refs to resume tasks

    @property
    def manager(self) -> AgentManager:
        return self._manager

    def is_running(self, conversation_id: str) -> bool:
        return conversation_id in self._in_flight

    def open(self, conversation_id: str | None, owner: str) -> Agent:
        """Get (or create) the conversation's Agent without starting a turn."""
        return self._manager.get_or_create(conversation_id, owner=owner)

    async def run_turn(
        self,
        agent: Agent,
        message: str,
        context: dict[str, Any] | None = None,
        on_event: EventSink | None = None,
    ) -> str:
        """Run one user turn on *agent*, durably.  Returns the reply text."""
        cid = agent.conversation_id
        if cid in self._in_flight:
            raise ConversationBusy(cid)
        self._in_flight.add(cid)   # no await since the check: atomic under asyncio
        try:
            await asyncio.to_thread(self._manager.mark_pending, cid, message)
            try:
                reply = await agent.chat(message, context=context, on_event=on_event)
            except Exception:
                # A normal failure: the caller reports it and the user can resend,
                # so the turn must not be auto-resumed later.
                await asyncio.to_thread(self._manager.save, cid)
                raise
            await asyncio.to_thread(self._manager.save, cid)   # also clears pending
            return reply
        finally:
            self._in_flight.discard(cid)

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------

    async def resume_pending(self, conversation_id: str) -> str | None:
        """Re-run an interrupted turn.  Returns the reply, or None when there
        is nothing to resume (no pending message, or a turn is running)."""
        if conversation_id in self._in_flight:
            return None
        message = await asyncio.to_thread(self._manager.pending_message, conversation_id)
        if not message:
            return None
        owner = await asyncio.to_thread(self._manager.owner_of, conversation_id)
        agent = await asyncio.to_thread(self._manager.get, conversation_id, owner)
        logger.info("Resuming interrupted turn for conversation %s.", conversation_id)
        # The tenant context is rebuilt from the stored owner, the same value
        # Principal.context() supplies for a live request.
        return await self.run_turn(agent, message, context={"tenant_id": owner})

    def resume_in_background(self, conversation_id: str) -> None:
        """Fire-and-forget resume (used right after an approval is granted)."""
        if not conversation_id or conversation_id in self._in_flight:
            return

        async def _resume() -> None:
            try:
                reply = await self.resume_pending(conversation_id)
                if reply is not None:
                    logger.info("Resumed turn for %s completed.", conversation_id)
            except ConversationBusy:
                pass
            except KeyError:
                pass    # conversation deleted, or approval not tied to a chat
            except Exception:
                logger.warning("Resuming conversation %s failed.", conversation_id, exc_info=True)

        task = asyncio.create_task(_resume(), name=f"resume-{conversation_id}")
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def shutdown(self) -> None:
        for task in list(self._background):
            task.cancel()
        if self._background:
            await asyncio.gather(*self._background, return_exceptions=True)
