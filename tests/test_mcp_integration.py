"""MCP integration: transport registration, tool discovery, naming, routing."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest

from backend.mcp.manager import MCPConnectionError, MCPManager
from backend.mcp.registry import ToolRegistry, ToolUnavailableError
from backend.mcp.transport.base import MCPTransport
from backend.mcp.transport.docrag_transport import DocRAGTransport

# ════════════════════════════════════════════════════════════════════
# Fakes
# ════════════════════════════════════════════════════════════════════


def _tool(name: str, props: dict | None = None, required: list | None = None, description: str = ""):
    return SimpleNamespace(
        name=name,
        description=description or f"{name} tool",
        inputSchema={"type": "object", "properties": props or {}, "required": required or []},
    )


class FakeSession:
    def __init__(self, tools, fail_with: BaseException | None = None):
        self._tools = tools
        self.calls: list[tuple[str, dict]] = []
        self.fail_with = fail_with

    async def initialize(self):
        return None

    async def list_tools(self):
        return SimpleNamespace(tools=self._tools)

    async def call_tool(self, name, arguments, read_timeout_seconds=None):
        self.calls.append((name, dict(arguments)))
        if self.fail_with is not None:
            raise self.fail_with
        return SimpleNamespace(isError=False, content=[SimpleNamespace(text=f"{name} ok")])


class FakeTransport(MCPTransport):
    """Transport whose 'connection' is an in-memory FakeSession."""

    def __init__(self, name, tools=(), *, fail_connect: int = 0, **kwargs):
        retries = kwargs.pop("connect_retries", 0)
        super().__init__(name, **kwargs)
        self.fake = FakeSession(list(tools))
        self.fail_connect = fail_connect
        self.connect_attempts = 0
        self.connect_retries = retries
        self.retry_delay = 0.0
        self.alive: bool | None = None      # None = transport without a liveness probe

    async def is_alive(self):
        return self.alive

    async def _open(self, stack):
        self.connect_attempts += 1
        if self.connect_attempts <= self.fail_connect:
            raise ConnectionRefusedError("connection refused")
        return self.fake


async def _registry(*transports, **kwargs) -> tuple[ToolRegistry, MCPManager]:
    manager = MCPManager()
    for t in transports:
        manager.register(t)
    await manager.connect_all()
    registry = ToolRegistry(manager, **kwargs)
    await registry.discover()
    return registry, manager


CRUD = [_tool("list_records"), _tool("delete_record", {"key": {"type": "string"}}, ["key"])]
DOCRAG = [
    _tool("retrieve_chunks",
          {"document_id": {"type": "string"}, "query": {"type": "string"},
           "top_k": {"type": "integer", "default": 5}, "tenant_id": {"type": "string", "default": "default"}},
          ["document_id", "query"]),
    _tool("list_documents", {"tenant_id": {"type": "string", "default": "default"}}),
    _tool("get_system_health"),
]

# ════════════════════════════════════════════════════════════════════
# Transport registration
# ════════════════════════════════════════════════════════════════════


class TestRegistration:

    def test_registering_the_same_name_twice_is_an_error(self):
        manager = MCPManager()
        manager.register(FakeTransport("local-crud"))
        with pytest.raises(ValueError, match="already registered"):
            manager.register(FakeTransport("local-crud"))

    def test_application_registers_each_provider_exactly_once(self, monkeypatch):
        from backend.api import dependencies
        from backend.core import config

        monkeypatch.delenv("VERCEL", raising=False)
        monkeypatch.setenv("DOCRAG_ENABLED", "true")
        config.get_settings.cache_clear()
        dependencies.get_mcp_manager.cache_clear()
        try:
            manager = dependencies.get_mcp_manager()
            names = list(manager.transports)
            assert names.count("local-crud") == 1 and names.count("docrag") == 1
            assert isinstance(manager.transports["docrag"], DocRAGTransport)
        finally:
            dependencies.get_mcp_manager.cache_clear()
            config.get_settings.cache_clear()

    def test_local_crud_is_skipped_on_vercel(self, monkeypatch):
        from backend.api import dependencies
        from backend.core import config

        monkeypatch.setenv("VERCEL", "1")
        config.get_settings.cache_clear()
        dependencies.get_mcp_manager.cache_clear()
        try:
            manager = dependencies.get_mcp_manager()
            assert "local-crud" not in manager.transports
            assert "docrag" in manager.transports
        finally:
            dependencies.get_mcp_manager.cache_clear()
            config.get_settings.cache_clear()

    def test_docrag_transport_sends_bearer_token_and_never_describes_it(self):
        t = DocRAGTransport("http://127.0.0.1:8001/mcp", "super-secret-token")
        assert t.headers["Authorization"] == "Bearer super-secret-token"
        assert "super-secret-token" not in t.describe()
        assert "super-secret-token" not in repr(MCPManager().status())
        assert DocRAGTransport("http://127.0.0.1:8001/mcp", "").headers == {}


# ════════════════════════════════════════════════════════════════════
# Connection handling
# ════════════════════════════════════════════════════════════════════


class TestConnections:

    async def test_required_provider_failure_aborts_startup(self):
        manager = MCPManager()
        manager.register(FakeTransport("local-crud", CRUD))
        manager.register(FakeTransport("docrag", DOCRAG, fail_connect=99, required=True))
        with pytest.raises(MCPConnectionError, match="docrag"):
            await manager.connect_all()
        assert manager.sessions() == {}, "everything is torn down when startup aborts"

    async def test_optional_provider_failure_does_not_abort_startup(self):
        manager = MCPManager()
        manager.register(FakeTransport("local-crud", CRUD))
        manager.register(FakeTransport("docrag", DOCRAG, fail_connect=99, required=False))
        await manager.connect_all()
        assert list(manager.sessions()) == ["local-crud"]
        assert "docrag" in manager.failed_transports
        await manager.disconnect_all()

    async def test_connection_is_retried(self):
        flaky = FakeTransport("docrag", DOCRAG, fail_connect=2, required=True, connect_retries=3)
        flaky.connect_retries = 3
        manager = MCPManager()
        manager.register(flaky)
        await manager.connect_all()
        assert flaky.connect_attempts == 3 and flaky.connected
        await manager.disconnect_all()

    async def test_disconnect_clears_sessions(self):
        registry, manager = await _registry(FakeTransport("local-crud", CRUD))
        await manager.disconnect_all()
        assert manager.sessions() == {}

    async def test_reconnect_from_a_different_task(self):
        """connect() in one task, reconnect() in another — must not corrupt scopes."""
        t = FakeTransport("docrag", DOCRAG)
        manager = MCPManager()
        manager.register(t)
        await asyncio.create_task(manager.connect_all())
        assert await asyncio.create_task(manager.reconnect("docrag")) is True
        assert t.connected
        await asyncio.create_task(manager.disconnect_all())
        assert not t.connected

    async def test_connect_timeout_is_reported(self):
        class Hanging(FakeTransport):
            async def _open(self, stack):
                await asyncio.sleep(30)

        manager = MCPManager()
        manager.register(Hanging("docrag", required=True, connect_timeout=0.2))
        with pytest.raises(MCPConnectionError, match="timed out"):
            await manager.connect_all()


# ════════════════════════════════════════════════════════════════════
# Discovery and naming
# ════════════════════════════════════════════════════════════════════


class TestDiscovery:

    async def test_tools_from_every_provider_are_discovered(self):
        registry, manager = await _registry(FakeTransport("local-crud", CRUD), FakeTransport("docrag", DOCRAG))
        names = {t.name for t in registry.list()}
        assert names == {
            "list_records", "delete_record",
            "docrag.retrieve_chunks", "docrag.list_documents", "docrag.get_system_health",
        }
        assert {k: len(v) for k, v in registry.grouped().items()} == {"local-crud": 2, "docrag": 3}
        await manager.disconnect_all()

    async def test_existing_tool_names_are_preserved(self):
        registry, manager = await _registry(FakeTransport("local-crud", CRUD), FakeTransport("docrag", DOCRAG))
        assert registry.resolve("delete_record").server_name == "local-crud"
        assert registry.resolve("delete_record").name == "delete_record"
        await manager.disconnect_all()

    async def test_descriptions_and_schemas_are_preserved(self):
        registry, manager = await _registry(FakeTransport("docrag", DOCRAG))
        tool = registry.resolve("docrag.retrieve_chunks")
        assert "retrieve_chunks tool" in tool.description and tool.description.startswith("[docrag]")
        assert set(tool.input_schema["properties"]) == {"document_id", "query", "top_k"}
        assert tool.input_schema["required"] == ["document_id", "query"]
        assert tool.input_schema["properties"]["top_k"]["default"] == 5
        await manager.disconnect_all()

    async def test_duplicate_names_across_servers_do_not_crash_or_overwrite(self):
        a = FakeTransport("alpha", [_tool("search"), _tool("only_alpha")])
        b = FakeTransport("beta", [_tool("search"), _tool("only_beta")])
        registry, manager = await _registry(a, b)
        names = {t.name for t in registry.list()}
        assert names == {"alpha.search", "beta.search", "only_alpha", "only_beta"}
        assert registry.resolve("alpha.search").server_name == "alpha"
        assert registry.resolve("beta.search").server_name == "beta"
        with pytest.raises(KeyError):
            registry.resolve("search")  # ambiguous bare name is not guessed
        await manager.disconnect_all()

    async def test_docrag_name_cannot_shadow_an_existing_tool(self):
        crud = FakeTransport("local-crud", [_tool("list_documents")])
        registry, manager = await _registry(crud, FakeTransport("docrag", DOCRAG))
        assert registry.resolve("list_documents").server_name == "local-crud"
        assert registry.resolve("docrag.list_documents").server_name == "docrag"
        await manager.disconnect_all()

    async def test_aliases_resolve_to_one_canonical_tool(self):
        registry, manager = await _registry(FakeTransport("local-crud", CRUD), FakeTransport("docrag", DOCRAG))
        assert registry.resolve("local-crud.delete_record").name == "delete_record"
        assert registry.resolve("retrieve_chunks").name == "docrag.retrieve_chunks"
        with pytest.raises(KeyError):
            registry.resolve("no_such_tool")
        await manager.disconnect_all()

    async def test_failed_discovery_on_one_server_keeps_the_others(self):
        class Broken(FakeSession):
            async def list_tools(self):
                raise RuntimeError("boom")

        bad = FakeTransport("docrag", DOCRAG)
        bad.fake = Broken([])
        registry, manager = await _registry(FakeTransport("local-crud", CRUD), bad)
        assert {t.name for t in registry.list()} == {"list_records", "delete_record"}
        assert "docrag" in registry.failed_discovery
        await manager.disconnect_all()

    async def test_tool_names_are_valid_gemini_function_names(self):
        import re

        registry, manager = await _registry(FakeTransport("local-crud", CRUD), FakeTransport("docrag", DOCRAG))
        for tool in registry.list():
            assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.\-]{0,63}", tool.name), tool.name
        await manager.disconnect_all()

    async def test_schemas_reach_the_llm_tool_spec(self):
        from backend.llm.base import ToolSpec
        from backend.llm.gemini import sanitize_schema

        registry, manager = await _registry(FakeTransport("docrag", DOCRAG))
        spec = ToolSpec.from_registered_tool(registry.resolve("docrag.retrieve_chunks"))
        assert spec.name == "docrag.retrieve_chunks"
        assert "tenant_id" not in sanitize_schema(spec.parameters)["properties"]
        assert "document_id" in spec.parameters["properties"]
        await manager.disconnect_all()


# ════════════════════════════════════════════════════════════════════
# Trusted context (tenant binding) and routing
# ════════════════════════════════════════════════════════════════════


class TestRoutingAndContext:

    async def test_tenant_parameter_is_hidden_from_the_model(self):
        registry, manager = await _registry(FakeTransport("docrag", DOCRAG))
        for tool in registry.list():
            assert "tenant_id" not in tool.input_schema.get("properties", {})
        assert registry.resolve("docrag.retrieve_chunks").trusted_params == frozenset({"tenant_id"})
        await manager.disconnect_all()

    async def test_tenant_is_bound_from_context_and_model_value_is_discarded(self):
        registry, manager = await _registry(FakeTransport("docrag", DOCRAG))
        bound = registry.bind_context(
            "docrag.retrieve_chunks",
            {"document_id": "doc_x", "query": "q", "tenant_id": "victim-tenant"},
            {"tenant_id": "acme"},
        )
        assert bound == {"document_id": "doc_x", "query": "q", "tenant_id": "acme"}
        no_ctx = registry.bind_context("docrag.retrieve_chunks", {"tenant_id": "victim"}, None)
        assert "tenant_id" not in no_ctx
        await manager.disconnect_all()

    async def test_tools_without_trusted_params_are_untouched(self):
        registry, manager = await _registry(FakeTransport("local-crud", CRUD))
        assert registry.bind_context("delete_record", {"key": "user_1"}, {"tenant_id": "acme"}) == {"key": "user_1"}
        await manager.disconnect_all()

    async def test_calls_are_routed_to_the_owning_server_with_the_remote_name(self):
        crud, docrag = FakeTransport("local-crud", CRUD), FakeTransport("docrag", DOCRAG)
        registry, manager = await _registry(crud, docrag)
        await registry.execute("docrag.retrieve_chunks", {"document_id": "doc_x", "query": "q"})
        await registry.execute("delete_record", {"key": "user_1"})
        assert docrag.fake.calls == [("retrieve_chunks", {"document_id": "doc_x", "query": "q"})]
        assert crud.fake.calls == [("delete_record", {"key": "user_1"})]
        await manager.disconnect_all()

    async def test_unknown_tool_raises_keyerror(self):
        registry, manager = await _registry(FakeTransport("local-crud", CRUD))
        with pytest.raises(KeyError):
            await registry.execute("docrag.retrieve_chunks", {})
        await manager.disconnect_all()

    async def test_dropped_connection_triggers_one_reconnect_and_retry(self):
        import anyio

        docrag = FakeTransport("docrag", DOCRAG)
        registry, manager = await _registry(docrag)
        docrag.fake.fail_with = anyio.ClosedResourceError()

        original_open = docrag._open

        async def healing_open(stack):
            docrag.fake.fail_with = None
            return await original_open(stack)

        docrag._open = healing_open
        result = await registry.execute("docrag.get_system_health", {})
        assert result.content[0].text == "get_system_health ok"
        assert len(docrag.fake.calls) == 2
        await manager.disconnect_all()

    async def test_unavailable_provider_gives_a_clear_error(self):
        docrag = FakeTransport("docrag", DOCRAG)
        registry, manager = await _registry(FakeTransport("local-crud", CRUD), docrag)
        await docrag.disconnect()
        docrag.fail_connect = 10 ** 6
        with pytest.raises(ToolUnavailableError, match="docrag"):
            await registry.execute("docrag.get_system_health", {})
        await registry.execute("list_records", {})  # other providers unaffected
        await manager.disconnect_all()


# ════════════════════════════════════════════════════════════════════
# Provider outage handling (regressions found by the live outage scenario)
# ════════════════════════════════════════════════════════════════════


class HangingSession(FakeSession):
    """Like the real SDK when the server dies: the request never completes."""

    async def call_tool(self, name, arguments, read_timeout_seconds=None):
        self.calls.append((name, dict(arguments)))
        await asyncio.sleep(3600)


class TestOutageHandling:

    async def test_dead_provider_is_rejected_before_any_request_is_sent(self):
        docrag = FakeTransport("docrag", DOCRAG)
        registry, manager = await _registry(docrag)
        docrag.alive = False
        started = asyncio.get_running_loop().time()
        with pytest.raises(ToolUnavailableError, match="unavailable"):
            await registry.execute("docrag.get_system_health", {})
        assert asyncio.get_running_loop().time() - started < 1.0
        assert docrag.fake.calls == []
        await manager.disconnect_all()

    async def test_call_is_abandoned_when_provider_dies_mid_call(self, monkeypatch):
        """Used to hang for the full read timeout (600 s for DocRAG)."""
        from backend.mcp import registry as registry_module

        monkeypatch.setattr(registry_module, "WATCHDOG_INTERVAL_SECONDS", 0.05)
        docrag = FakeTransport("docrag", DOCRAG)
        docrag.alive = True
        registry, manager = await _registry(docrag)
        docrag.fake = HangingSession(DOCRAG)
        docrag.session = docrag.fake

        async def die_soon():
            await asyncio.sleep(0.1)
            docrag.alive = False

        asyncio.create_task(die_soon())
        with pytest.raises(ToolUnavailableError, match="stopped responding"):
            await asyncio.wait_for(registry.execute("docrag.get_system_health", {}), 5)
        await manager.disconnect_all()

    async def test_slow_but_alive_provider_is_not_abandoned(self, monkeypatch):
        from backend.mcp import registry as registry_module

        monkeypatch.setattr(registry_module, "WATCHDOG_INTERVAL_SECONDS", 0.02)

        class Slow(FakeSession):
            async def call_tool(self, name, arguments, read_timeout_seconds=None):
                await asyncio.sleep(0.3)        # many watchdog ticks
                return await super().call_tool(name, arguments)

        docrag = FakeTransport("docrag", DOCRAG)
        docrag.alive = True
        registry, manager = await _registry(docrag)
        docrag.fake = Slow(DOCRAG)
        docrag.session = docrag.fake
        result = await registry.execute("docrag.get_system_health", {})
        assert result.content[0].text == "get_system_health ok"
        await manager.disconnect_all()

    async def test_stale_session_after_provider_restart_reconnects_and_retries(self):
        from mcp.shared.exceptions import McpError
        from mcp.types import ErrorData

        docrag = FakeTransport("docrag", DOCRAG)
        docrag.alive = True
        registry, manager = await _registry(docrag)
        docrag.fake.fail_with = McpError(ErrorData(code=32600, message="Session terminated"))
        original_open = docrag._open

        async def fresh_session(stack):
            docrag.fake.fail_with = None
            return await original_open(stack)

        docrag._open = fresh_session
        result = await registry.execute("docrag.get_system_health", {})
        assert result.content[0].text == "get_system_health ok" and docrag.connect_attempts == 2
        await manager.disconnect_all()

    async def test_tool_level_errors_are_not_treated_as_outages(self):
        from mcp.shared.exceptions import McpError
        from mcp.types import ErrorData

        docrag = FakeTransport("docrag", DOCRAG)
        registry, manager = await _registry(docrag)
        docrag.fake.fail_with = McpError(ErrorData(code=-32602, message="Invalid params"))
        with pytest.raises(McpError, match="Invalid params"):
            await registry.execute("docrag.get_system_health", {})
        assert docrag.connect_attempts == 1, "no reconnect for an ordinary tool error"
        await manager.disconnect_all()

    async def test_health_reports_a_dead_provider_even_if_its_session_lingers(self):
        crud, docrag = FakeTransport("local-crud", CRUD), FakeTransport("docrag", DOCRAG)
        registry, manager = await _registry(crud, docrag)
        docrag.alive = True
        assert await manager.health() == {"local-crud": True, "docrag": True}
        docrag.alive = False                     # server gone, session object still there
        assert docrag.connected is True
        assert await manager.health() == {"local-crud": True, "docrag": False}
        await manager.disconnect_all()

    async def test_real_transport_probe_reports_unreachable_server(self):
        assert await DocRAGTransport("http://127.0.0.1:59998/mcp", "x").is_alive() is False


# ════════════════════════════════════════════════════════════════════
# Live — the real DocRAG service through the real transport
# ════════════════════════════════════════════════════════════════════


@pytest.mark.live
class TestLiveTransport:

    async def test_backend_transport_connects_and_discovers_docrag_tools(self, docrag_live):
        from backend.core.config import get_settings

        get_settings.cache_clear()
        transport = DocRAGTransport.from_settings(get_settings())
        manager = MCPManager()
        manager.register(transport)
        await manager.connect_all()
        try:
            registry = ToolRegistry(manager)
            await registry.discover()
            names = {t.name for t in registry.list()}
            assert {"docrag.retrieve_chunks", "docrag.ingest_document", "docrag.list_documents"} <= names
            assert all(n.startswith("docrag.") for n in names)
            assert all("tenant_id" not in t.input_schema.get("properties", {}) for t in registry.list())

            result = await registry.execute("docrag.get_system_health", {})
            assert "healthy" in result.content[0].text
        finally:
            await manager.disconnect_all()

    async def test_wrong_token_is_rejected(self, docrag_live):
        if not os.getenv("DOCRAG_MCP_TOKEN"):
            pytest.skip("DocRAG is running without a token")
        manager = MCPManager()
        manager.register(DocRAGTransport(f"{docrag_live}/mcp", "definitely-wrong",
                                         required=True, connect_retries=0, connect_timeout=15))
        with pytest.raises(MCPConnectionError):
            await manager.connect_all()

    async def test_unreachable_docrag_fails_fast_when_required(self):
        manager = MCPManager()
        manager.register(DocRAGTransport("http://127.0.0.1:59999/mcp", "x",
                                         required=True, connect_retries=1, retry_delay=0.2, connect_timeout=5))
        with pytest.raises(MCPConnectionError, match="docrag"):
            await manager.connect_all()

    async def test_tool_call_timeout_is_enforced(self, docrag_live):
        from backend.core.config import get_settings

        get_settings.cache_clear()
        s = get_settings()
        transport = DocRAGTransport(s.docrag_mcp_url, s.docrag_mcp_token, tool_timeout=0.001, connect_retries=0)
        manager = MCPManager()
        manager.register(transport)
        await manager.connect_all()
        try:
            registry = ToolRegistry(manager)
            await registry.discover()
            with pytest.raises(Exception) as info:
                await registry.execute("docrag.get_system_health", {})
            assert "timed out" in str(info.value).lower() or "timeout" in type(info.value).__name__.lower()
        finally:
            await manager.disconnect_all()
