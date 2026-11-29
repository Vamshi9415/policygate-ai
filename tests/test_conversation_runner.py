"""Durable turns and resume-after-approval (Batch C, docs/FIXES_NOTES.md)."""
from __future__ import annotations

import asyncio

import pytest

from backend.agent.agent_manager import AgentManager
from backend.agent.chat_store import InMemoryChatStore
from backend.agent.conversation_runner import ConversationBusy, ConversationRunner
from backend.agent.tool_loop import StopReason, ToolLoopResult
from backend.llm.base import Message


class FakeLoop:
    """Stand-in ToolLoop: replies after an optional gate, records contexts."""

    def __init__(self):
        self.gate: asyncio.Event | None = None
        self.fail = False
        self.contexts = []

    async def run(self, messages, conversation_id, context=None, on_event=None):
        self.contexts.append(context)
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            raise RuntimeError("provider down")
        user = messages[-1].content
        return ToolLoopResult(messages=list(messages) + [Message.assistant(text=f"re: {user}")],
                              final_text=f"re: {user}", tool_turns_used=0,
                              stop_reason=StopReason.COMPLETED)


def setup():
    loop, store = FakeLoop(), InMemoryChatStore()
    manager = AgentManager(tool_loop=loop, chat_store=store)
    return ConversationRunner(manager), manager, store, loop


async def test_pending_message_is_saved_during_the_turn_and_cleared_after():
    runner, manager, store, loop = setup()
    loop.gate = asyncio.Event()
    agent = runner.open(None, owner="acme")
    task = asyncio.create_task(runner.run_turn(agent, "hello", context={"tenant_id": "acme"}))
    await asyncio.sleep(0.05)
    assert store.get_conversation(agent.conversation_id).pending_message == "hello"
    loop.gate.set()
    assert await task == "re: hello"
    assert store.get_conversation(agent.conversation_id).pending_message is None


async def test_second_turn_on_a_busy_conversation_is_refused():
    runner, manager, store, loop = setup()
    loop.gate = asyncio.Event()
    agent = runner.open(None, owner="acme")
    first = asyncio.create_task(runner.run_turn(agent, "one"))
    await asyncio.sleep(0.05)
    with pytest.raises(ConversationBusy):
        await runner.run_turn(agent, "two")
    loop.gate.set()
    await first


async def test_a_failed_turn_is_not_left_pending():
    runner, manager, store, loop = setup()
    loop.fail = True
    agent = runner.open(None, owner="acme")
    with pytest.raises(RuntimeError):
        await runner.run_turn(agent, "boom")
    assert store.get_conversation(agent.conversation_id).pending_message is None


async def test_interrupted_turn_is_resumed_with_the_owners_tenant():
    runner, manager, store, loop = setup()
    loop.gate = asyncio.Event()
    agent = runner.open(None, owner="acme")
    cid = agent.conversation_id
    task = asyncio.create_task(runner.run_turn(agent, "approve me"))
    await asyncio.sleep(0.05)
    task.cancel()                          # the server "restarted" mid-turn
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.get_conversation(cid).pending_message == "approve me"

    # A fresh process: new manager + runner over the same store.
    loop2 = FakeLoop()
    runner2 = ConversationRunner(AgentManager(tool_loop=loop2, chat_store=store))
    reply = await runner2.resume_pending(cid)
    assert reply == "re: approve me"
    assert loop2.contexts == [{"tenant_id": "acme"}]
    assert store.get_conversation(cid).pending_message is None
    assert await runner2.resume_pending(cid) is None, "nothing left to resume"


async def test_resume_in_background_ignores_unknown_conversations():
    runner, manager, store, loop = setup()
    runner.resume_in_background("no-such-conversation")
    await asyncio.sleep(0.05)
    await runner.shutdown()
