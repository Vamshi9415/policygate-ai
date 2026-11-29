"""Batch E (docs/FIXES_NOTES.md): token-budgeted context, running summaries,
cache-stable prefixes, tool selection, research sub-agent, memory recall."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from backend.agent.context_window import ContextBuilder, estimate_tokens
from backend.agent.research import ResearchTool
from backend.agent.summarizer import ConversationSummarizer, InMemorySummaryStore
from backend.agent.tool_loop import ToolLoop
from backend.agent.tool_selection import ToolSelector
from backend.llm.base import BaseLLMClient, LLMResponse, Message, ToolCall, ToolSpec, Usage
from backend.mcp.manager import MCPManager
from backend.mcp.registry import ToolRegistry
from backend.policy.approvals import ApprovalManager
from backend.policy.engine import PolicyEngine
from backend.policy.models import PolicyRule, RuleAction, RuleType
from backend.policy.store import InMemoryPolicyStore
from tests.test_mcp_integration import FakeTransport, _tool


def conversation(turns: int, tool_chars: int = 400, user_chars: int = 0) -> list[Message]:
    history = [Message.system("sys")]
    for i in range(turns):
        history += [
            Message.user(f"question {i}" + " q" * (user_chars // 2)),
            Message.assistant(tool_calls=[ToolCall(f"c{i}", "t", {"i": i})]),
            Message.tool_result(f"c{i}", "t", f"result {i} " + "x" * tool_chars),
            Message.assistant(text=f"answer {i}"),
        ]
    return history


def contents(view):
    return [m.content for m in view]


# --- token budget levels -------------------------------------------------------

def test_estimate_tokens_counts_non_latin_scripts_densely():
    assert estimate_tokens("a" * 400) == 100
    assert estimate_tokens("తెలుగు" * 10) > estimate_tokens("telugu" * 10)


def test_level0_sends_everything_verbatim_when_it_fits():
    history = conversation(8) + [Message.user("now")]
    builder = ContextBuilder(token_budget=100_000, block_turns=3)
    plan = builder.plan(history)
    assert plan.level == 0 and plan.dropped_turns == 0
    view = builder.view(history, plan=plan)
    assert any(c and c.startswith("result 0 ") for c in contents(view)), "no stubbing below budget"


def test_level1_stubs_only_settled_turns_block_aligned():
    history = conversation(8) + [Message.user("now")]
    builder = ContextBuilder(token_budget=900, block_turns=3)
    plan = builder.plan(history)
    assert plan.level == 1 and plan.settled_turns == 6       # 8 earlier turns -> boundary at 6
    view = builder.view(history, plan=plan)
    texts = [c for c in contents(view) if c and ("result" in c.lower())]
    assert sum("omitted" in t for t in texts) == 6, "turns 0-5 stubbed"
    assert any(t.startswith("result 7 ") for t in texts), "recent turns verbatim"


def test_level2_drops_blocks_and_inserts_the_summary():
    history = conversation(12, tool_chars=2000, user_chars=400) + [Message.user("now")]
    builder = ContextBuilder(token_budget=900, block_turns=3)
    plan = builder.plan(history)
    assert plan.level == 2 and plan.dropped_turns % 3 == 0 and plan.dropped_turns > 0
    view = builder.view(history, summary="User asked about X.", plan=plan)
    assert "<conversation_summary>" in view[1].content and "User asked about X." in view[1].content
    assert not any(c and c.startswith("question 0") for c in contents(view))
    # pairing: every tool result in the view still follows its call
    for i, m in enumerate(view):
        if m.role == "tool":
            assert view[i - 1].role == "assistant" and view[i - 1].tool_calls


def test_prefix_is_stable_across_turns_within_a_block():
    """Prompt-cache friendliness: adding turns inside a block must not change
    the earlier part of the view."""
    builder = ContextBuilder(token_budget=900, block_turns=3)
    base = conversation(7)                       # 7 earlier turns -> boundary at 6
    view_a = builder.view(base + [Message.user("q7")])
    view_b = builder.view(base + [Message.user("q7"), Message.assistant(text="a7"),
                                  Message.user("q8")])
    prefix = len(view_a) - 1                     # everything before the newest user message
    assert contents(view_a)[:prefix] == contents(view_b)[:prefix]


def test_turn_notes_go_after_the_stable_part():
    history = conversation(2) + [Message.user("now")]
    view = ContextBuilder().view(history, turn_notes=("<recalled_memories>m</recalled_memories>",))
    assert view[-2].content.startswith("<recalled_memories>") and view[-1].content == "now"


# --- running summary ---------------------------------------------------------------

class SummaryLLM(BaseLLMClient):
    def __init__(self):
        self.prompts = []

    async def generate(self, messages, tools=None):
        self.prompts.append(messages[-1].content)
        return LLMResponse(content=f"summary #{len(self.prompts)}", tool_calls=[], usage=Usage(50, 20))


def test_summary_is_incremental_reused_and_metered():
    llm, store, metered = SummaryLLM(), InMemorySummaryStore(), []
    summarizer = ConversationSummarizer(llm, store)
    turns = ContextBuilder._split(conversation(6))[1]

    async def meter(usage):
        metered.append(usage.total_tokens)

    async def scenario():
        first = await summarizer.summary_for("c", turns[:3], meter=meter)
        again = await summarizer.summary_for("c", turns[:3], meter=meter)     # reuse
        more = await summarizer.summary_for("c", turns[:6], meter=meter)      # extend
        return first, again, more

    first, again, more = asyncio.run(scenario())
    assert first == again == "summary #1" and more == "summary #2"
    assert len(llm.prompts) == 2 and metered == [70, 70]
    assert "Previous summary:\nsummary #1" in llm.prompts[1]
    assert "question 3" in llm.prompts[1] and "question 0" not in llm.prompts[1], "only new turns"
    assert store.get_summary("c") == ("summary #2", 6)


# --- tool selection ---------------------------------------------------------------------

def _spec(name, description=""):
    return ToolSpec(name=name, description=description, parameters={"type": "object", "properties": {}})


def test_tool_selection_keeps_all_tools_when_few():
    specs = [_spec(f"t{i}") for i in range(5)]
    assert ToolSelector(max_tools=10).select(specs, "anything") == specs


def test_tool_selection_keeps_pinned_and_relevant_in_registry_order():
    specs = [_spec(f"filler.tool{i}", "unrelated helper") for i in range(10)] + [
        _spec("crm.delete_customer", "Delete a customer record"),
        _spec("weather.forecast", "Weather forecast for a city"),
        _spec("memory.recall", "Recall remembered facts"),
    ]
    chosen = ToolSelector(max_tools=3, pinned=("memory.recall",)).select(specs, "what is the weather forecast in Pune")
    names = [s.name for s in chosen]
    assert "memory.recall" in names and "weather.forecast" in names and len(names) <= 3
    assert names == [s.name for s in specs if s.name in names], "registry order preserved"


# --- loop integration: research sub-agent + memory prefetch ------------------------

class ScriptLLM(BaseLLMClient):
    """Per-call scripted responses; records the tool names offered."""

    def __init__(self, script):
        self.script, self.offered, self.seen = list(script), [], []

    async def generate(self, messages, tools=None):
        self.offered.append([t.name for t in (tools or [])])
        self.seen.append(list(messages))
        step = self.script.pop(0) if self.script else {"text": "done"}
        return LLMResponse(content=step.get("text"), tool_calls=step.get("calls", []), usage=Usage(10, 5))


async def build(script, tools, rules=(), memory=None):
    transport = FakeTransport("local-crud", tools)
    manager = MCPManager()
    manager.register(transport)
    if memory is not None:
        manager.register(memory)
    await manager.connect_all()
    registry = ToolRegistry(manager, namespaced_servers=frozenset({"memory"}))
    await registry.discover()
    store = InMemoryPolicyStore()
    for rule in rules:
        await store.create_rule(rule)
    engine = PolicyEngine(store=store, approval_manager=ApprovalManager(store, poll_interval=0.05))
    llm = ScriptLLM(script)
    return llm, registry, engine, transport, manager, store


TOOLS = [_tool("read_record", {"key": {"type": "string"}}, ["key"]),
         _tool("delete_record", {"key": {"type": "string"}}, ["key"])]


async def test_research_subagent_is_read_only_and_returns_only_its_report():
    script = [
        {"calls": [ToolCall("r1", "agent.research", {"task": "look up k"})]},   # main loop
        {"calls": [ToolCall("s1", "delete_record", {"key": "k"}),              # sub-agent tries a write
                   ToolCall("s2", "read_record", {"key": "k"})]},
        {"text": "REPORT: k is fine [file.pdf, p. 1]"},                            # sub-agent report
        {"text": "Final answer using the report."},                                # main loop
    ]
    llm, registry, engine, transport, manager, store = await build(script, TOOLS)

    def sub():
        return ToolLoop(llm, registry, engine, max_tool_turns=3, tool_filter=lambda t: t.read_only)

    loop = ToolLoop(llm, registry, engine, local_tools=(ResearchTool(sub),))
    result = await loop.run([Message.user("research k please")], "conv-r")
    await manager.disconnect_all()

    assert [name for name, _ in transport.fake.calls] == ["read_record"], "the write never ran"
    assert "delete_record" not in llm.offered[1], "write tools are not offered to the sub-agent"
    assert "agent.research" not in llm.offered[1], "no nested sub-agents"
    research_result = [m for m in result.messages if m.role == "tool"][0]
    assert "REPORT: k is fine" in research_result.content
    assert "read_record ok" not in research_result.content, "raw sub-agent results stay out"
    assert result.final_text == "Final answer using the report."
    logged = {log.tool_name for log in await store.get_logs()}
    assert {"agent.research", "read_record"} <= logged, "both levels are policy-gated and audited"


async def test_research_tool_can_be_blocked_by_policy():
    rule = PolicyRule(name="no research", action=RuleAction.BLOCK, tool_pattern="agent.research",
                      rule_type=RuleType.EXACT)
    script = [{"calls": [ToolCall("r1", "agent.research", {"task": "x"})]}, {"text": "ok"}]
    llm, registry, engine, transport, manager, _ = await build(script, TOOLS, rules=[rule])
    loop = ToolLoop(llm, registry, engine,
                    local_tools=(ResearchTool(lambda: (_ for _ in ()).throw(AssertionError("ran"))),))
    result = await loop.run([Message.user("go")], "conv-b")
    await manager.disconnect_all()
    assert "blocked" in [m for m in result.messages if m.role == "tool"][0].content


class MemorySession:
    def __init__(self, memories):
        self.memories, self.calls = memories, []

    async def initialize(self):
        return None

    async def list_tools(self):
        return SimpleNamespace(tools=[_tool("recall", {"query": {"type": "string"}, "top_k": {"type": "integer"},
                                                      "tenant_id": {"type": "string"}})])

    async def call_tool(self, name, arguments, read_timeout_seconds=None):
        self.calls.append(arguments)
        body = json.dumps({"memories": self.memories, "count": len(self.memories)})
        return SimpleNamespace(isError=False, content=[SimpleNamespace(text=body)])


def memory_transport(memories):
    t = FakeTransport("memory", [])
    t.fake = MemorySession(memories)
    return t


async def test_relevant_memories_are_recalled_into_the_view_not_the_history():
    memory = memory_transport([{"memory_id": "m1", "fact": "Prefers bullet points"}])
    llm, registry, engine, transport, manager, store = await build([{"text": "hi"}], TOOLS, memory=memory)
    loop = ToolLoop(llm, registry, engine, memory_tool="memory.recall")
    result = await loop.run([Message.user("summarise my report")], "conv-m", context={"tenant_id": "acme"})
    await manager.disconnect_all()
    seen = llm.seen[0]
    assert "<recalled_memories>" in seen[-2].content and "Prefers bullet points" in seen[-2].content
    assert seen[-1].content == "summarise my report"
    assert memory.fake.calls[0]["tenant_id"] == "acme", "tenant bound like any tool call"
    assert not any("recalled_memories" in (m.content or "") for m in result.messages), "not persisted"
    assert "memory.recall" in {log.tool_name for log in await store.get_logs()}, "audited"


async def test_no_memories_means_no_note():
    memory = memory_transport([])
    llm, registry, engine, transport, manager, _ = await build([{"text": "hi"}], TOOLS, memory=memory)
    loop = ToolLoop(llm, registry, engine, memory_tool="memory.recall")
    await loop.run([Message.user("hello")], "conv-e", context={"tenant_id": "acme"})
    await manager.disconnect_all()
    assert not any("recalled_memories" in (m.content or "") for m in llm.seen[0])


def test_prefix_only_changes_at_block_boundaries_over_a_long_chat():
    builder = ContextBuilder(token_budget=900, block_turns=3)
    history = [Message.system("sys")]
    previous = None
    breaks = []
    for t in range(20):
        history = history + [Message.user(f"q{t}")]
        view = contents(builder.view(history))
        if previous is not None and view[:len(previous)] != previous:
            breaks.append(t)
        previous = view                       # whole view of this turn = next turn's prefix
        history = history + [Message.assistant(tool_calls=[ToolCall(f"c{t}", "t", {})]),
                             Message.tool_result(f"c{t}", "t", "r" * 600),
                             Message.assistant(text=f"a{t}")]
    assert breaks, "compression must kick in at some point"
    assert all(t % 3 == 0 for t in breaks), f"prefix changed off a block boundary: {breaks}"
