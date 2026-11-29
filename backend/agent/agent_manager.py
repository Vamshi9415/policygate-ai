# backend/agent/agent_manager.py
"""AgentManager — lifecycle owner for active Agent instances and chat persistence.

The in-memory Agent cache remains the fast path for currently active
conversations, but the source of truth for conversation history is the chat
store injected here. That lets the API reload old conversations after a page
refresh or process restart instead of dropping back to an empty window.

Ownership
---------
Every conversation records the tenant that created it.  All public methods
take an optional ``owner``; when supplied, a conversation belonging to a
different tenant behaves exactly as if it did not exist (``KeyError`` → HTTP
404), so conversation IDs cannot be used to read or continue another tenant's
chat.  Conversations stored before ownership existed have no owner and are
treated as belonging to the ``default`` tenant.  ``owner=None`` skips the
check and is intended for trusted, non-HTTP callers (the CLI, tests).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Iterator

from backend.agent.agent import Agent
from backend.agent.chat_store import (
    DEFAULT_OWNER,
    ChatStore,
    ConversationTranscript,
    InMemoryChatStore,
)
from backend.agent.tool_loop import ToolLoop
from backend.llm.base import Message

logger = logging.getLogger(__name__)


def _not_found(conversation_id: str) -> KeyError:
    return KeyError(f"Conversation '{conversation_id}' not found")


class AgentManager:
    """Creates, retrieves, and destroys Agent instances.

    One AgentManager lives for the lifetime of the FastAPI process (it is a
    singleton via the dependency provider).  It wraps a single shared ToolLoop
    so every conversation reuses the same LLM client, ToolRegistry, and
    PolicyEngine, while each conversation gets its own Agent (and thus its own
    isolated message history).
    """

    def __init__(
        self,
        tool_loop: ToolLoop | Callable[[], ToolLoop],
        chat_store: ChatStore | None = None,
    ) -> None:
        self._tool_loop = tool_loop
        self._chat_store = chat_store or InMemoryChatStore()
        # Keyed by conversation_id — insertion-ordered in Python 3.7+.
        self._agents: dict[str, Agent] = {}
        self._owners: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Ownership helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _norm(owner: str | None) -> str:
        return owner or DEFAULT_OWNER

    def _check_owner(self, conversation_id: str, stored: str | None, owner: str | None) -> None:
        if owner is not None and self._norm(stored) != owner:
            raise _not_found(conversation_id)

    def owner_of(self, conversation_id: str) -> str:
        if conversation_id in self._owners:
            return self._owners[conversation_id]
        return self._norm(self._chat_store.get_conversation(conversation_id).owner)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def create(self, conversation_id: str | None = None, owner: str | None = None) -> Agent:
        """Creates a new Agent and registers it in the active-conversation table.

        If ``conversation_id`` is supplied and already exists, the existing
        Agent is returned unchanged (subject to the ownership check).
        """
        if conversation_id and conversation_id in self._agents:
            self._check_owner(conversation_id, self._owners.get(conversation_id), owner)
            return self._agents[conversation_id]

        transcript = None
        if conversation_id is not None:
            try:
                transcript = self._chat_store.get_conversation(conversation_id)
            except KeyError:
                transcript = None
        if transcript is not None:
            self._check_owner(transcript.conversation_id, transcript.owner, owner)

        agent = Agent(
            tool_loop=self._resolve_tool_loop(),
            conversation_id=conversation_id,
            messages=list(transcript.messages) if transcript is not None else None,
        )
        cid = agent.conversation_id   # read back in case Agent generated it

        self._agents[cid] = agent
        self._owners[cid] = self._norm(transcript.owner if transcript is not None else owner)

        logger.info("Created new conversation %s (total active: %d)", cid, len(self._agents))
        return agent

    def get(self, conversation_id: str, owner: str | None = None) -> Agent:
        """Returns the Agent for an existing conversation.

        Raises:
            KeyError: If no conversation with that id exists *for this owner*.
                The global exception handler converts this to HTTP 404.
        """
        agent = self._agents.get(conversation_id)
        if agent is not None:
            self._check_owner(conversation_id, self._owners.get(conversation_id), owner)
            return agent

        try:
            transcript = self._chat_store.get_conversation(conversation_id)
        except KeyError:
            raise _not_found(conversation_id) from None
        self._check_owner(conversation_id, transcript.owner, owner)

        agent = Agent(
            tool_loop=self._resolve_tool_loop(),
            conversation_id=conversation_id,
            messages=list(transcript.messages),
        )
        self._agents[conversation_id] = agent
        self._owners[conversation_id] = self._norm(transcript.owner)
        return agent

    def get_or_create(self, conversation_id: str | None, owner: str | None = None) -> Agent:
        """Returns an existing Agent or creates a new one.

        - ``conversation_id`` is None → create fresh conversation.
        - ``conversation_id`` is known (and owned) → return that conversation.
        - otherwise → raise KeyError (404).
        """
        if conversation_id is None:
            return self.create(owner=owner)
        return self.get(conversation_id, owner=owner)

    def reset(self, conversation_id: str, owner: str | None = None) -> Agent:
        """Clears a conversation's history back to the system prompt."""
        agent = self.get(conversation_id, owner=owner)
        agent.reset()
        self._save_agent(agent)
        logger.info("Reset conversation %s", conversation_id)
        return agent

    def delete(self, conversation_id: str, owner: str | None = None) -> None:
        """Removes a conversation and its Agent."""
        self.get(conversation_id, owner=owner)   # raises KeyError if missing / not owned
        del self._agents[conversation_id]
        self._owners.pop(conversation_id, None)
        self._chat_store.delete_conversation(conversation_id)
        logger.info("Deleted conversation %s (total active: %d)", conversation_id, len(self._agents))

    def list_conversations(self, owner: str | None = None) -> list[ConversationTranscript]:
        """Returns persisted conversation metadata, oldest first."""
        transcripts = self._chat_store.list_conversations()
        if owner is None:
            return transcripts
        return [t for t in transcripts if self._norm(t.owner) == owner]

    def save(self, conversation_id: str, owner: str | None = None) -> None:
        """Persists the latest in-memory transcript for one conversation."""
        agent = self.get(conversation_id, owner=owner)
        self._save_agent(agent)

    def get_messages(self, conversation_id: str, owner: str | None = None) -> tuple["Message", ...]:
        return self.get(conversation_id, owner=owner).messages

    def get_transcript(self, conversation_id: str, owner: str | None = None) -> ConversationTranscript:
        agent = self._agents.get(conversation_id)
        if agent is not None:
            self._check_owner(conversation_id, self._owners.get(conversation_id), owner)
            try:
                existing = self._chat_store.get_conversation(conversation_id)
                created_at, pending = existing.created_at, existing.pending_message
            except KeyError:
                created_at = ConversationTranscript(conversation_id=conversation_id).created_at
                pending = None
            return ConversationTranscript(
                conversation_id=conversation_id,
                created_at=created_at,
                messages=list(agent.messages),
                owner=self._owners.get(conversation_id),
                pending_message=pending,
            )
        try:
            transcript = self._chat_store.get_conversation(conversation_id)
        except KeyError:
            raise _not_found(conversation_id) from None
        self._check_owner(conversation_id, transcript.owner, owner)
        return transcript

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _resolve_tool_loop(self) -> ToolLoop:
        if hasattr(self._tool_loop, "run"):
            return self._tool_loop
        return self._tool_loop()

    def mark_pending(self, conversation_id: str, message: str) -> None:
        """Durably record that a turn with *message* has started (see
        ConversationRunner).  The next save() clears it."""
        agent = self.get(conversation_id)
        self._save_agent(agent, pending_message=message)

    def pending_message(self, conversation_id: str) -> str | None:
        """The interrupted turn's user message, if any (read from the store)."""
        try:
            return self._chat_store.get_conversation(conversation_id).pending_message
        except KeyError:
            return None

    def _save_agent(self, agent: Agent, pending_message: str | None = None) -> None:
        try:
            existing = self._chat_store.get_conversation(agent.conversation_id)
            created_at = existing.created_at
        except KeyError:
            created_at = ConversationTranscript(conversation_id=agent.conversation_id).created_at

        self._chat_store.save_conversation(
            ConversationTranscript(
                conversation_id=agent.conversation_id,
                created_at=created_at,
                messages=list(agent.messages),
                owner=self._owners.get(agent.conversation_id),
                pending_message=pending_message,
            )
        )

    def __len__(self) -> int:
        return len(self._agents)

    def __iter__(self) -> Iterator[str]:
        return iter(self._agents)
