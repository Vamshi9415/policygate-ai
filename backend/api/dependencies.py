# backend/api/dependencies.py
"""Dependency providers for the FastAPI backend.

This module is the only place in the API layer that owns long-lived
dependency instances.  Routers obtain everything through FastAPI's dependency
injection so the API surface stays thin and the underlying components remain
easily swappable.

Dependency graph
----------------
get_policy_store()
    └─ get_approval_manager()
           └─ get_policy_engine()
                      └─ get_tool_loop()          ← get_llm_client(), get_tool_registry()
                                └─ get_agent_manager()

get_tool_registry() ← get_mcp_manager()
                          ├─ local-crud   (stdio subprocess, existing demo tools)
                          ├─ context7     (streamable HTTP, optional)
                          └─ docrag       (streamable HTTP, document tools)

get_document_service() ← document store + registry + policy engine
"""

from __future__ import annotations

import logging
import os
import sys
import weakref

from fastapi import Depends
from functools import lru_cache
from pathlib import Path

from backend.agent.agent_manager import AgentManager
from backend.agent.chat_store import MongoChatStore
from backend.agent.conversation_runner import ConversationRunner
from backend.agent.context_window import DEFAULT_BLOCK_TURNS, DEFAULT_TOKEN_BUDGET, ContextBuilder
from backend.agent.research import ResearchTool, allows as research_allows
from backend.agent.summarizer import ConversationSummarizer
from backend.agent.tool_loop import ToolLoop
from backend.agent.tool_output import UNTRUSTED_OUTPUT_INSTRUCTIONS
from backend.agent.tool_selection import DEFAULT_MAX_TOOLS, ToolSelector
from backend.core.config import get_settings
from backend.documents.service import DocumentService
from backend.documents.store import DocumentStore, MongoDocumentStore
from backend.llm.gemini import GeminiClient
from backend.mcp.manager import MCPManager
from backend.mcp.registry import ToolRegistry
from backend.mcp.transport.docrag_transport import DocRAGTransport
from backend.mcp.transport.stdio_transport import StdioTransport
from backend.mcp.transport.streamble_http_transport import StreamableHTTPTransport
from backend.policy.approval_sweeper import ApprovalSweeper
from backend.policy.coverage import rule_coverage
from backend.policy.approvals import ApprovalManager
from backend.policy.defaults import seed_default_rules
from backend.policy.engine import PolicyEngine
from backend.policy.mongo_store import MongoPolicyStore
from backend.policy.store import PolicyStore

logger = logging.getLogger(__name__)

# Path to the local MCP server script, resolved from this file (not the CWD).
_MCP_SERVER_PATH = Path(__file__).resolve().parent.parent / "mcp" / "server.py"
_MEMORY_SERVER_PATH = _MCP_SERVER_PATH.with_name("memory_server.py")
_INSIGHTS_SERVER_PATH = _MCP_SERVER_PATH.with_name("insights_server.py")
# Environment forwarded to stdio servers that use MongoDB (the MCP SDK hands
# child processes only a minimal environment).
_MONGO_ENV_VARS = ("MONGO_USER", "MONGO_PASS", "MONGO_HOST_URI", "MONGO_DB_NAME",
                   "MONGO_APP_NAME", "MONGO_TYPE")


# ---------------------------------------------------------------------------
# Policy layer
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_mongo_policy_store() -> MongoPolicyStore:
    """Returns the shared MongoDB-backed policy store instance."""
    return MongoPolicyStore()


@lru_cache(maxsize=1)
def get_mongo_chat_store() -> MongoChatStore:
    """Returns the shared MongoDB-backed chat store instance."""
    return MongoChatStore()


@lru_cache(maxsize=1)
def get_mongo_document_store() -> MongoDocumentStore:
    """Returns the shared MongoDB-backed document metadata store."""
    return MongoDocumentStore()


def get_policy_store() -> PolicyStore:
    """Returns the shared policy store instance for the API process."""
    return get_mongo_policy_store()


def get_document_store() -> DocumentStore:
    return get_mongo_document_store()


@lru_cache(maxsize=1)
def get_approval_manager() -> ApprovalManager:
    """Returns the shared approval manager bound to the shared store."""
    return ApprovalManager(
        get_policy_store(), poll_interval=get_settings().approval_poll_interval
    )


@lru_cache(maxsize=1)
def get_approval_sweeper() -> ApprovalSweeper:
    """Background sweeper that times out approvals orphaned by a restart."""
    return ApprovalSweeper(
        get_approval_manager(), interval_seconds=get_settings().approval_sweep_interval
    )


@lru_cache(maxsize=1)
def get_policy_engine() -> PolicyEngine:
    """Returns the shared policy engine bound to the shared store."""
    return PolicyEngine(
        store=get_policy_store(),
        approval_manager=get_approval_manager(),
    )


# ---------------------------------------------------------------------------
# MCP + LLM layer — singletons initialised in startup()
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_llm_client() -> GeminiClient:
    """Returns the shared Gemini LLM client (network session created lazily)."""
    return GeminiClient()


@lru_cache(maxsize=1)
def get_mcp_manager() -> MCPManager:
    """Returns the shared MCPManager with every provider registered exactly once.

    Transports are only *registered* here; connections are established in
    startup() via connect_all().
    """
    settings = get_settings()
    manager = MCPManager()

    # 1. local-crud — stdio subprocess.  Skipped on Vercel, where spawning a
    #    long-lived subprocess hangs the serverless function.  (This used to be
    #    registered twice: once unconditionally and once inside the Vercel
    #    check, which made the check meaningless.)
    if settings.running_on_vercel:
        logger.warning("Running on Vercel: local-crud stdio transport is not registered.")
    else:
        manager.register(
            StdioTransport(
                name="local-crud",
                command=sys.executable,
                args=[str(_MCP_SERVER_PATH)],
                connect_timeout=settings.mcp_connect_timeout,
                tool_timeout=settings.mcp_tool_timeout,
            )
        )

    # 1b. memory + insights — stdio servers backed by MongoDB (Batch D):
    #     long-term memory, and analytics over the caller's own audit log.
    #     Every call to them is policy-gated and audited like any tool.
    if not settings.running_on_vercel:
        mongo_env = {k: os.environ[k] for k in _MONGO_ENV_VARS if os.environ.get(k)}
        for name, path in (("memory", _MEMORY_SERVER_PATH), ("insights", _INSIGHTS_SERVER_PATH)):
            manager.register(
                StdioTransport(
                    name=name,
                    command=sys.executable,
                    args=[str(path)],
                    env=mongo_env,
                    connect_timeout=settings.mcp_connect_timeout,
                    tool_timeout=settings.mcp_tool_timeout,
                )
            )

    # 2. context7 — optional remote documentation provider.
    if settings.context7_api_key:
        manager.register(
            StreamableHTTPTransport(
                name="context7",
                url="https://mcp.context7.com/mcp",
                headers={"CONTEXT7_API_KEY": settings.context7_api_key},
                connect_timeout=settings.mcp_connect_timeout,
                tool_timeout=settings.mcp_tool_timeout,
            )
        )
    else:
        logger.info("CONTEXT7_API_KEY not set - context7 provider not registered.")

    # 3. docrag — document processing and retrieval, over Streamable HTTP.
    if settings.docrag_enabled:
        transport = DocRAGTransport.from_settings(settings)
        manager.register(transport)
        logger.info(
            "Registered DocRAG MCP provider (%s, auth=%s, required=%s).",
            transport.describe(),
            "bearer" if transport.authenticated else "none",
            transport.required,
        )
    else:
        logger.warning("DOCRAG_ENABLED=false - document tools are not registered.")

    return manager


@lru_cache(maxsize=1)
def get_tool_registry() -> ToolRegistry:
    """Returns the shared ToolRegistry bound to the shared MCPManager."""
    return ToolRegistry(get_mcp_manager(), default_timeout=get_settings().mcp_tool_timeout)


@lru_cache(maxsize=1)
def get_tool_loop() -> ToolLoop:
    """Returns the shared ToolLoop wiring LLM + registry + policy together,
    with the context-engineering pieces (Batch E, docs/FIXES_NOTES.md):
    token-budgeted context view, running summaries persisted with the
    conversation, tool selection, automatic memory recall, and the read-only
    research sub-agent."""
    llm, registry, policy = get_llm_client(), get_tool_registry(), get_policy_engine()
    context_builder = ContextBuilder(
        token_budget=_env_int("CONTEXT_TOKEN_BUDGET", DEFAULT_TOKEN_BUDGET),
        block_turns=max(1, _env_int("CONTEXT_BLOCK_TURNS", DEFAULT_BLOCK_TURNS)),
        system_notes=(UNTRUSTED_OUTPUT_INSTRUCTIONS,),
    )

    def research_loop() -> ToolLoop:
        # Fresh context, read-only tools, no local tools (no nested
        # sub-agents), same policy engine and therefore same budget + audit.
        return ToolLoop(llm=llm, registry=registry, policy=policy, max_tool_turns=6,
                        context_builder=context_builder, tool_filter=research_allows)

    return ToolLoop(
        llm=llm,
        registry=registry,
        policy=policy,
        context_builder=context_builder,
        summarizer=ConversationSummarizer(llm, get_mongo_chat_store()),
        tool_selector=ToolSelector(max_tools=_env_int("MAX_TOOLS_OFFERED", DEFAULT_MAX_TOOLS)),
        local_tools=(ResearchTool(research_loop),),
        memory_tool="memory.recall",
    )


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Agent + document layers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_agent_manager() -> AgentManager:
    """Returns the shared AgentManager singleton."""
    return AgentManager(tool_loop=get_tool_loop, chat_store=get_mongo_chat_store())


# One runner per AgentManager: the runner's "turn in flight" bookkeeping must
# be shared by every request on the same manager.  Keyed by the manager the
# route actually received, so a test (or any caller) that overrides
# get_agent_manager automatically gets a runner around *its* manager.
_runners: "weakref.WeakKeyDictionary[AgentManager, ConversationRunner]" = weakref.WeakKeyDictionary()


def get_conversation_runner(
    manager: AgentManager = Depends(get_agent_manager),
) -> ConversationRunner:
    """Runs chat turns durably, one at a time per conversation."""
    runner = _runners.get(manager)
    if runner is None:
        runner = _runners[manager] = ConversationRunner(manager)
    return runner


@lru_cache(maxsize=1)
def get_document_service() -> DocumentService:
    """Returns the shared document ingestion service."""
    return DocumentService(
        settings=get_settings(),
        store=get_document_store(),
        registry=get_tool_registry(),
        policy=get_policy_engine(),
    )


# ---------------------------------------------------------------------------
# Lifespan helpers — called by app.py's lifespan
# ---------------------------------------------------------------------------

async def startup() -> None:
    """Brings up persistence, MCP providers, and the tool registry.

    Fails fast (raising, which aborts application startup) if the database is
    unreachable or a *required* MCP provider cannot be connected.
    """
    settings = get_settings()

    # Database first: a bad Mongo configuration should fail before we spend
    # time connecting to MCP providers.
    store = get_policy_store()
    get_mongo_chat_store()
    get_mongo_document_store()

    manager = get_mcp_manager()
    await manager.connect_all()

    registry = get_tool_registry()
    await registry.discover()

    if settings.seed_default_policies:
        created = await seed_default_rules(store)
        if created:
            logger.info("Seeded %d default policy rule(s).", created)

    # A rule that matches no tool silently has no effect (default-allow):
    # say so loudly at startup.  See backend/policy/coverage.py.
    tool_names, aliases = [t.name for t in registry.list()], registry.aliases()
    for rule in await store.list_rules():
        coverage = rule_coverage(rule, tool_names, aliases)
        if coverage.warning:
            logger.warning("Policy rule '%s' (%s): %s", rule.name, rule.id, coverage.warning)

    # Approvals left PENDING by a previous process (its waiting requests died
    # with it) are timed out now, then periodically.
    await get_approval_sweeper().start()

    logger.info(
        "MCP startup complete - %d tools discovered across %d server(s): %s",
        registry.count,
        len(manager.sessions()),
        {server: len(tools) for server, tools in registry.grouped().items()},
    )


async def shutdown() -> None:
    """Disconnects MCP transports and closes clients."""
    for runner in list(_runners.values()):
        await runner.shutdown()
    from backend.api.routers.chat import shutdown_streams   # avoid an import cycle
    await shutdown_streams()
    if get_approval_sweeper.cache_info().currsize:
        await get_approval_sweeper().stop()
    if get_mcp_manager.cache_info().currsize:
        await get_mcp_manager().disconnect_all()
    if get_document_service.cache_info().currsize:
        await get_document_service().close()
    if get_llm_client.cache_info().currsize:
        await get_llm_client().close()
    for provider in (get_mongo_policy_store, get_mongo_chat_store, get_mongo_document_store):
        if provider.cache_info().currsize:
            provider().close()
    logger.info("MCP, LLM and database clients shut down cleanly.")
