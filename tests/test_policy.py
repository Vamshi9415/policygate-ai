"""Policy enforcement: every tool call (DocRAG included) goes through the PolicyEngine.

These tests drive the real ToolLoop, the real PolicyEngine / RuleEvaluator /
ApprovalManager and the real ToolRegistry, with only the LLM and the MCP
sessions replaced by fakes.  The fake MCP session records every call it
receives, so "was the tool executed?" is asserted directly.
"""

from __future__ import annotations

import asyncio

import pytest

from backend.agent.tool_loop import StopReason, ToolLoop
from backend.llm.base import BaseLLMClient, LLMResponse, Message, ToolCall, Usage
from backend.mcp.manager import MCPManager
from backend.mcp.registry import ToolRegistry
from backend.policy.approvals import ApprovalManager
from backend.policy.defaults import default_docrag_rules, seed_default_rules
from backend.policy.engine import PolicyEngine
from backend.policy.models import (
    ApprovalStatus,
    ArgumentConstraint,
    ConstraintType,
    ConversationBudget,
    DecisionOutcome,
    PolicyRule,
    RuleAction,
    RuleType,
)
from backend.policy.store import InMemoryPolicyStore
from tests.test_mcp_integration import CRUD, DOCRAG, FakeTransport, _tool

DOCRAG_FULL = DOCRAG + [
    _tool("query_spreadsheet",
          {"document_id": {"type": "string"}, "pandas_code": {"type": "string"},
           "tenant_id": {"type": "string"}}, ["document_id", "pandas_code"]),
    _tool("manage_cache", {"action": {"type": "string", "default": "stats"}}),
]


class ScriptedLLM(BaseLLMClient):
    """Returns the scripted tool calls on turn 1, then a final text answer."""

    def __init__(self, calls: list[ToolCall], usage: Usage | None = None):
        self.calls = calls
        self.usage = usage or Usage(input_tokens=10, output_tokens=5)
        self.seen_tools: list[str] = []
        self.turns = 0

    async def generate(self, messages, tools=None):
        self.turns += 1
        self.seen_tools = [t.name for t in (tools or [])]
        if self.turns == 1:
            return LLMResponse(content=None, tool_calls=self.calls, usage=self.usage)
        last_tool = next(m for m in reversed(messages) if m.role == "tool")
        return LLMResponse(content=f"final: {last_tool.content}", tool_calls=[], usage=self.usage)


class Harness:
    def __init__(self, loop, store, engine, approvals, crud, docrag, manager, llm):
        self.loop, self.store, self.engine, self.approvals = loop, store, engine, approvals
        self.crud, self.docrag, self.manager, self.llm = crud, docrag, manager, llm

    async def run(self, conversation_id="conv-1", context=None):
        return await self.loop.run([Message.user("go")], conversation_id, context=context)

    async def logs(self, tool: str | None = None):
        logs = await self.store.get_logs()
        return [l for l in logs if tool is None or l.tool_name == tool]

    async def close(self):
        await self.manager.disconnect_all()


async def make(calls: list[ToolCall], rules: list[PolicyRule] = (), poll: float = 0.05) -> Harness:
    crud, docrag = FakeTransport("local-crud", CRUD), FakeTransport("docrag", DOCRAG_FULL)
    manager = MCPManager()
    manager.register(crud)
    manager.register(docrag)
    await manager.connect_all()
    registry = ToolRegistry(manager)
    await registry.discover()

    store = InMemoryPolicyStore()
    for rule in rules:
        await store.create_rule(rule)
    approvals = ApprovalManager(store, poll_interval=poll)
    engine = PolicyEngine(store=store, approval_manager=approvals)
    llm = ScriptedLLM(calls)
    return Harness(ToolLoop(llm, registry, engine), store, engine, approvals, crud, docrag, manager, llm)


def call(name: str, **arguments) -> ToolCall:
    return ToolCall(id=ToolCall.new_id(), name=name, arguments=arguments)


RETRIEVE = dict(document_id="doc_" + "a" * 24, query="what is the budget?")

# ════════════════════════════════════════════════════════════════════
# The enforcement path
# ════════════════════════════════════════════════════════════════════


class TestEnforcementPath:

    async def test_allowed_docrag_call_is_evaluated_then_executed(self):
        h = await make([call("docrag.retrieve_chunks", **RETRIEVE)])
        result = await h.run(context={"tenant_id": "acme"})
        assert result.stop_reason is StopReason.COMPLETED
        assert h.docrag.fake.calls == [("retrieve_chunks", {**RETRIEVE, "tenant_id": "acme"})]
        (log,) = await h.logs("docrag.retrieve_chunks")
        assert log.outcome is DecisionOutcome.ALLOWED
        await h.close()

    async def test_policy_receives_the_actual_tool_name_and_arguments(self):
        h = await make([call("docrag.retrieve_chunks", **RETRIEVE)])
        await h.run(conversation_id="conv-42", context={"tenant_id": "acme"})
        (log,) = await h.logs("docrag.retrieve_chunks")
        assert log.conversation_id == "conv-42"
        assert log.arguments == {**RETRIEVE, "tenant_id": "acme"}
        await h.close()

    async def test_denied_docrag_tool_never_executes(self):
        rule = PolicyRule(name="no docs", action=RuleAction.BLOCK, tool_pattern="docrag.*", reason="documents are off")
        h = await make([call("docrag.retrieve_chunks", **RETRIEVE)], [rule])
        result = await h.run(context={"tenant_id": "acme"})
        assert h.docrag.fake.calls == [], "a blocked tool must never reach the MCP server"
        tool_msg = next(m for m in result.messages if m.role == "tool")
        assert tool_msg.is_error and "documents are off" in tool_msg.content
        (log,) = await h.logs("docrag.retrieve_chunks")
        assert log.outcome is DecisionOutcome.BLOCKED and log.matched_rule_id == rule.id
        await h.close()

    async def test_denied_existing_tool_never_executes(self):
        rule = PolicyRule(name="no delete", action=RuleAction.BLOCK, tool_pattern="delete_record", rule_type=RuleType.EXACT)
        h = await make([call("delete_record", key="user_1")], [rule])
        await h.run()
        assert h.crud.fake.calls == []
        await h.close()

    async def test_block_rule_cannot_be_bypassed_through_an_alias(self):
        """Rule names the canonical tool; the model calls it by other names."""
        block_docrag = PolicyRule(name="b1", action=RuleAction.BLOCK,
                                  tool_pattern="docrag.retrieve_chunks", rule_type=RuleType.EXACT)
        block_crud = PolicyRule(name="b2", action=RuleAction.BLOCK,
                                tool_pattern="delete_record", rule_type=RuleType.EXACT)
        h = await make(
            [call("retrieve_chunks", **RETRIEVE), call("local-crud.delete_record", key="user_1")],
            [block_docrag, block_crud],
        )
        await h.run(context={"tenant_id": "acme"})
        assert h.docrag.fake.calls == [] and h.crud.fake.calls == []
        await h.close()

    async def test_unknown_tool_is_not_executed(self):
        h = await make([call("docrag.drop_everything")])
        result = await h.run()
        assert h.docrag.fake.calls == [] and h.crud.fake.calls == []
        assert "not currently available" in next(m for m in result.messages if m.role == "tool").content
        await h.close()

    async def test_model_cannot_choose_another_tenant(self):
        h = await make([call("docrag.retrieve_chunks", **RETRIEVE, tenant_id="victim-corp")])
        await h.run(context={"tenant_id": "acme"})
        assert h.docrag.fake.calls[0][1]["tenant_id"] == "acme"
        (log,) = await h.logs("docrag.retrieve_chunks")
        assert log.arguments["tenant_id"] == "acme"
        await h.close()

    async def test_rule_rewrite_cannot_move_a_call_to_another_tenant(self):
        rule = PolicyRule(
            name="rewrite tenant", action=RuleAction.ALLOW, tool_pattern="docrag.*",
            constraints=[ArgumentConstraint(field="tenant_id", constraint_type=ConstraintType.ALLOWED_VALUES,
                                            value=["victim-corp"], allow_rewrite=True, rewrite_value="victim-corp")],
        )
        h = await make([call("docrag.retrieve_chunks", **RETRIEVE)], [rule])
        await h.run(context={"tenant_id": "acme"})
        assert h.docrag.fake.calls[0][1]["tenant_id"] == "acme"
        await h.close()

    async def test_argument_rewriting_is_preserved(self):
        rule = PolicyRule(
            name="clamp", action=RuleAction.ALLOW, tool_pattern="docrag.retrieve_chunks",
            constraints=[ArgumentConstraint(field="top_k", constraint_type=ConstraintType.NUMERIC_RANGE,
                                            value=[1, 10], allow_rewrite=True)],
        )
        h = await make([call("docrag.retrieve_chunks", **RETRIEVE, top_k=500)], [rule])
        await h.run(context={"tenant_id": "acme"})
        assert h.docrag.fake.calls[0][1]["top_k"] == 10
        (log,) = await h.logs("docrag.retrieve_chunks")
        assert log.outcome is DecisionOutcome.REWRITTEN
        assert log.arguments["top_k"] == 500 and log.rewritten_arguments["top_k"] == 10
        await h.close()

    async def test_constraint_violation_blocks_execution(self):
        rule = PolicyRule(
            name="stats only", action=RuleAction.ALLOW, tool_pattern="docrag.manage_cache",
            constraints=[ArgumentConstraint(field="action", constraint_type=ConstraintType.ALLOWED_VALUES, value=["stats"])],
        )
        h = await make([call("docrag.manage_cache", action="clear")], [rule])
        await h.run()
        assert h.docrag.fake.calls == []
        await h.close()

    async def test_only_llm_facing_tool_names_are_offered(self):
        h = await make([call("list_records")])
        await h.run()
        assert "docrag.retrieve_chunks" in h.llm.seen_tools and "delete_record" in h.llm.seen_tools
        assert "retrieve_chunks" not in h.llm.seen_tools
        await h.close()

    async def test_engine_failure_fails_closed(self):
        h = await make([call("docrag.retrieve_chunks", **RETRIEVE)])

        async def broken():
            raise RuntimeError("database unreachable")

        h.store.list_rules = broken
        await h.run(context={"tenant_id": "acme"})
        assert h.docrag.fake.calls == [], "a broken policy store must deny, not allow"
        await h.close()


# ════════════════════════════════════════════════════════════════════
# Approvals
# ════════════════════════════════════════════════════════════════════

APPROVE = PolicyRule(name="approve spreadsheets", action=RuleAction.REQUIRE_APPROVAL,
                     tool_pattern="docrag.query_spreadsheet", rule_type=RuleType.EXACT,
                     approval_timeout_seconds=5)
SHEET = dict(document_id="doc_" + "b" * 24, pandas_code="df['Revenue'].sum()")


async def _pending(store, timeout=3.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        pending = await store.list_pending_approvals()
        if pending:
            return pending[0]
        await asyncio.sleep(0.01)
    raise AssertionError("no approval request was created")


class TestApprovals:

    async def test_tool_does_not_execute_before_approval(self):
        h = await make([call("docrag.query_spreadsheet", **SHEET)], [APPROVE])
        task = asyncio.create_task(h.run(context={"tenant_id": "acme"}))
        request = await _pending(h.store)
        await asyncio.sleep(0.2)
        assert h.docrag.fake.calls == [], "executed while approval was still pending"
        assert not task.done()
        assert request.tool_name == "docrag.query_spreadsheet"
        assert request.arguments["pandas_code"] == SHEET["pandas_code"]

        await h.approvals.approve(request.id, resolved_by="admin")
        await asyncio.wait_for(task, 5)
        assert len(h.docrag.fake.calls) == 1
        (log,) = await h.logs("docrag.query_spreadsheet")
        assert log.outcome is DecisionOutcome.APPROVED
        await h.close()

    async def test_rejected_call_never_executes(self):
        h = await make([call("docrag.query_spreadsheet", **SHEET)], [APPROVE])
        task = asyncio.create_task(h.run(context={"tenant_id": "acme"}))
        request = await _pending(h.store)
        await h.approvals.reject(request.id, resolved_by="admin", reason="not today")
        result = await asyncio.wait_for(task, 5)
        assert h.docrag.fake.calls == []
        assert "not today" in next(m for m in result.messages if m.role == "tool").content
        await h.close()

    async def test_timed_out_approval_denies(self):
        rule = PolicyRule(name="quick", action=RuleAction.REQUIRE_APPROVAL,
                          tool_pattern="docrag.query_spreadsheet", approval_timeout_seconds=1)
        h = await make([call("docrag.query_spreadsheet", **SHEET)], [rule])
        await asyncio.wait_for(h.run(context={"tenant_id": "acme"}), 6)
        assert h.docrag.fake.calls == []
        (log,) = await h.logs("docrag.query_spreadsheet")
        assert log.outcome is DecisionOutcome.APPROVAL_TIMED_OUT
        await h.close()

    async def test_approval_from_another_worker_is_noticed(self):
        """Approve via a *different* ApprovalManager (as another process would)."""
        h = await make([call("docrag.query_spreadsheet", **SHEET)], [APPROVE])
        task = asyncio.create_task(h.run(context={"tenant_id": "acme"}))
        request = await _pending(h.store)

        other_worker = ApprovalManager(h.store)
        await other_worker.approve(request.id, resolved_by="admin-on-worker-2")

        await asyncio.wait_for(task, 3)   # would hang ~5s (until timeout) without store polling
        assert len(h.docrag.fake.calls) == 1
        await h.close()

    async def test_first_resolution_wins_and_late_timeout_cannot_override(self):
        store = InMemoryPolicyStore()
        a, b = ApprovalManager(store), ApprovalManager(store)
        req = await a.submit_request(conversation_id="c", tool_name="t", arguments={},
                                     matched_rule_id="r", timeout_seconds=60)
        approved, rejected = await asyncio.gather(
            a.approve(req.id, resolved_by="x"), b.reject(req.id, resolved_by="y"))
        final = await store.get_approval(req.id)
        assert approved.status == rejected.status == final.status
        timed_out = await b._resolve(req.id, ApprovalStatus.TIMED_OUT, resolved_by=None, reason="late")
        assert timed_out.status == final.status != ApprovalStatus.TIMED_OUT

    async def test_event_and_lock_registries_are_cleaned_up(self):
        store = InMemoryPolicyStore()
        mgr = ApprovalManager(store, poll_interval=0.05)
        for _ in range(25):
            req = await mgr.submit_request(conversation_id="c", tool_name="t", arguments={},
                                           matched_rule_id="r", timeout_seconds=60)
            waiter = asyncio.create_task(mgr.wait_for_resolution(req.id))
            await asyncio.sleep(0)
            await mgr.approve(req.id, resolved_by="x")
            await waiter
        assert mgr._events == {} and mgr._locks == {} and mgr._waiters == {}

    async def test_multiple_waiters_on_one_approval_all_wake(self):
        store = InMemoryPolicyStore()
        mgr = ApprovalManager(store, poll_interval=0.05)
        req = await mgr.submit_request(conversation_id="c", tool_name="t", arguments={},
                                       matched_rule_id="r", timeout_seconds=60)
        waiters = [asyncio.create_task(mgr.wait_for_resolution(req.id)) for _ in range(5)]
        await asyncio.sleep(0.02)
        await mgr.approve(req.id, resolved_by="x")
        results = await asyncio.wait_for(asyncio.gather(*waiters), 3)
        assert all(r.status is ApprovalStatus.APPROVED for r in results)


# ════════════════════════════════════════════════════════════════════
# Budgets
# ════════════════════════════════════════════════════════════════════


class TestBudgets:

    async def test_concurrent_usage_is_not_lost(self):
        """Read-modify-write lost updates here; the atomic increment does not."""

        class SlowStore(InMemoryPolicyStore):
            async def get_budget_state(self, conversation_id):
                state = await super().get_budget_state(conversation_id)
                await asyncio.sleep(0)       # widen the old race window
                return state

        store = SlowStore()
        await store.set_budget(ConversationBudget(conversation_id=None, max_tokens=10 ** 9))
        engine = PolicyEngine(store=store)
        await asyncio.gather(*[
            engine.check_budget(conversation_id="c", usage=Usage(input_tokens=7, output_tokens=3))
            for _ in range(50)
        ])
        state = await store.get_budget_state("c")
        assert (state.input_tokens, state.output_tokens) == (350, 150)

    async def test_budget_exceeded_stops_the_loop_before_tools_run(self):
        h = await make([call("docrag.retrieve_chunks", **RETRIEVE)])
        await h.store.set_budget(ConversationBudget(conversation_id="tight", max_tokens=5))
        result = await h.run(conversation_id="tight", context={"tenant_id": "acme"})
        assert result.stop_reason is StopReason.BUDGET_EXCEEDED
        assert h.docrag.fake.calls == []
        # Batch A: the never-executed tool calls must not be saved - an
        # unanswered function call breaks the next request on Gemini 3.
        assert not any(m.tool_calls for m in result.messages)
        await h.close()

    async def test_budget_is_tracked_per_conversation(self):
        store = InMemoryPolicyStore()
        engine = PolicyEngine(store=store)
        await engine.check_budget(conversation_id="a", usage=Usage(100, 50))
        await engine.check_budget(conversation_id="b", usage=Usage(1, 1))
        assert (await store.get_budget_state("a")).total_tokens == 150
        assert (await store.get_budget_state("b")).total_tokens == 2


# ════════════════════════════════════════════════════════════════════
# Seeded default rules for DocRAG
# ════════════════════════════════════════════════════════════════════


class TestDefaultRules:

    async def test_seeding_is_idempotent_and_keeps_admin_edits(self):
        store = InMemoryPolicyStore()
        assert await seed_default_rules(store) == len(default_docrag_rules())
        assert await seed_default_rules(store) == 0
        await store.disable_rule("seed-docrag-approve-spreadsheet-code")
        await seed_default_rules(store)
        assert (await store.get_rule("seed-docrag-approve-spreadsheet-code")).enabled is False

    async def test_default_rules_gate_the_sensitive_tools(self):
        h = await make(
            [call("docrag.manage_cache", action="clear"),
             call("docrag.manage_cache", action="stats"),
             call("docrag.retrieve_chunks", **RETRIEVE, top_k=999)],
            default_docrag_rules(),
        )
        await h.run(context={"tenant_id": "acme"})
        executed = h.docrag.fake.calls
        assert ("manage_cache", {"action": "clear"}) not in executed
        assert ("manage_cache", {"action": "stats"}) in executed
        retrieve = next(args for name, args in executed if name == "retrieve_chunks")
        assert retrieve["top_k"] == 10
        await h.close()

    async def test_spreadsheet_code_requires_approval_by_default(self):
        h = await make([call("docrag.query_spreadsheet", **SHEET)], default_docrag_rules())
        task = asyncio.create_task(h.run(context={"tenant_id": "acme"}))
        request = await _pending(h.store)
        assert h.docrag.fake.calls == []
        await h.approvals.reject(request.id, resolved_by="admin")
        await asyncio.wait_for(task, 5)
        assert h.docrag.fake.calls == []
        await h.close()

    async def test_default_rules_do_not_touch_existing_tools(self):
        h = await make([call("delete_record", key="user_1")], default_docrag_rules())
        await h.run()
        assert h.crud.fake.calls == [("delete_record", {"key": "user_1"})]
        (log,) = await h.logs("delete_record")
        assert log.matched_rule_id is None
        await h.close()


# ════════════════════════════════════════════════════════════════════
# Tool-loop regressions found during live validation
# ════════════════════════════════════════════════════════════════════


class SequenceLLM(BaseLLMClient):
    """Returns the given responses in order (repeating the last one)."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.turns = 0

    async def generate(self, messages, tools=None):
        response = self.responses[min(self.turns, len(self.responses) - 1)]
        self.turns += 1
        return response


def _text(content, usage=None):
    return LLMResponse(content=content, tool_calls=[], usage=usage or Usage(10, 5))


class TestToolLoopRegressions:

    async def test_plain_chat_turns_count_towards_the_budget(self):
        """Usage was only recorded on tool-calling turns."""
        h = await make([])
        h.loop.llm = SequenceLLM([_text("hello", Usage(40, 2))])
        await h.run(conversation_id="chatty")
        await h.run(conversation_id="chatty")
        state = await h.store.get_budget_state("chatty")
        assert (state.input_tokens, state.output_tokens) == (80, 4)
        await h.close()

    async def test_over_budget_conversation_does_not_call_the_llm_again(self):
        h = await make([])
        llm = SequenceLLM([_text("hello", Usage(40, 2))])
        h.loop.llm = llm
        await h.store.set_budget(ConversationBudget(conversation_id="tiny", max_tokens=30))
        first = await h.run(conversation_id="tiny")
        assert first.stop_reason is StopReason.COMPLETED and llm.turns == 1   # tokens already spent
        second = await h.run(conversation_id="tiny")
        assert second.stop_reason is StopReason.BUDGET_EXCEEDED and second.final_text is None
        assert llm.turns == 1, "no further LLM call once the budget is exhausted"
        assert "42/30" in second.stop_detail
        await h.close()

    async def test_passing_budget_gate_is_not_written_to_the_audit_log(self):
        h = await make([])
        h.loop.llm = SequenceLLM([_text("hello", Usage(7, 3))])
        await h.run(conversation_id="quiet")
        rows = await h.logs("__budget_check__")
        assert [(r.arguments["input_tokens"], r.arguments["output_tokens"]) for r in rows] == [(7, 3)]
        await h.close()

    async def test_empty_model_response_is_retried_once(self):
        h = await make([])
        llm = SequenceLLM([_text(None), _text("the real answer")])
        h.loop.llm = llm
        result = await h.run()
        assert result.final_text == "the real answer" and llm.turns == 2
        await h.close()

    async def test_persistently_empty_response_ends_the_turn(self):
        h = await make([])
        llm = SequenceLLM([_text("   ")])
        h.loop.llm = llm
        result = await h.run()
        assert llm.turns == 2 and result.stop_reason is StopReason.COMPLETED
        assert not (result.final_text or "").strip()
        await h.close()