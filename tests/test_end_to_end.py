"""End-to-end tests.

Offline section: the real FastAPI app, auth, routers, AgentManager,
DocumentService, ToolRegistry and PolicyEngine — with the LLM, MongoDB and the
DocRAG process replaced by in-memory fakes.

Live section (``-m live``): the real running stack — frontend proxy → FastAPI
→ Gemini → ToolLoop → PolicyEngine → ToolRegistry → MCP → DocRAG.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.agent.agent_manager import AgentManager
from backend.agent.tool_loop import StopReason, ToolLoopResult
from backend.core import config
from backend.documents.service import DocumentService
from backend.documents.store import InMemoryDocumentStore
from backend.llm.base import Message
from backend.mcp.manager import MCPManager
from backend.mcp.registry import ToolRegistry
from backend.policy.approvals import ApprovalManager
from backend.policy.engine import PolicyEngine
from backend.policy.models import PolicyRule, RuleAction
from backend.policy.store import InMemoryPolicyStore
from tests.conftest import FACT_BUDGET, FACT_CODENAME
from tests.test_mcp_integration import FakeTransport, _tool

KEY_A, KEY_B = "key-for-tenant-a-0123456789", "key-for-tenant-b-0123456789"
A, B = {"X-API-Key": KEY_A}, {"X-API-Key": KEY_B}

# ════════════════════════════════════════════════════════════════════
# Offline harness
# ════════════════════════════════════════════════════════════════════


class FakeDocRAG:
    """Stands in for the DocRAG process: its HTTP upload API and its MCP session."""

    def __init__(self):
        self.files: dict[tuple[str, str], bytes] = {}
        self.ingest_calls: list[dict] = []
        self.fail_ingest = False

    # -- HTTP plane -----------------------------------------------------
    def http(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") != "Bearer docrag-token":
            return httpx.Response(401, json={"error": "unauthorized"})
        tenant = request.url.params.get("tenant_id", "default")
        if request.url.path == "/api/upload":
            data = request.content
            name = request.url.params["filename"]
            if name.endswith(".pdf") and b"%PDF-" not in data[:1024]:
                return httpx.Response(400, json={"error": "File content is not a valid PDF"})
            sha = hashlib.sha256(data).hexdigest()
            doc_id = "doc_" + hashlib.sha256(f"{tenant}\0{sha}".encode()).hexdigest()[:24]
            duplicate = (tenant, doc_id) in self.files
            self.files[(tenant, doc_id)] = data
            return httpx.Response(200 if duplicate else 201, json={
                "document_id": doc_id, "filename": name, "doc_type": name.rsplit(".", 1)[-1],
                "size_bytes": len(data), "sha256": sha, "duplicate": duplicate,
            })
        if request.method == "DELETE":
            doc_id = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(200 if self.files.pop((tenant, doc_id), None) else 404, json={})
        return httpx.Response(404, json={})

    # -- MCP plane ------------------------------------------------------
    async def initialize(self):
        return None

    async def list_tools(self):
        return SimpleNamespace(tools=[
            _tool("ingest_document", {"document_id": {"type": "string"}, "tenant_id": {"type": "string"}}, ["document_id"]),
            _tool("retrieve_chunks", {"document_id": {"type": "string"}, "query": {"type": "string"},
                                      "tenant_id": {"type": "string"}}, ["document_id", "query"]),
        ])

    async def call_tool(self, name, arguments, read_timeout_seconds=None):
        if name == "ingest_document":
            self.ingest_calls.append(dict(arguments))
            key = (arguments.get("tenant_id", "default"), arguments["document_id"])
            if self.fail_ingest or key not in self.files:
                payload = {"error": "No text could be extracted from the document", "status": "failed"}
            else:
                payload = {"status": "ready", "chunk_count": 3, "content_length": 900, "detected_language": "en"}
            return SimpleNamespace(isError=False, structuredContent=None,
                                   content=[SimpleNamespace(text=json.dumps(payload))])
        return SimpleNamespace(isError=False, structuredContent=None, content=[SimpleNamespace(text="{}")])


class EchoLoop:
    """ToolLoop stand-in that records what the agent was asked and with what context."""

    def __init__(self):
        self.seen: list[tuple[str, dict | None]] = []

    async def run(self, messages, conversation_id, context=None):
        self.seen.append((messages[-1].content, context))
        reply = f"echo: {messages[-1].content}"
        return ToolLoopResult(messages=[*messages, Message.assistant(text=reply)], final_text=reply,
                              tool_turns_used=0, stop_reason=StopReason.COMPLETED)


@pytest.fixture()
def stack(monkeypatch):
    monkeypatch.setenv("BACKEND_API_KEYS", f"tenant-a:{KEY_A},tenant-b:{KEY_B}")
    monkeypatch.delenv("BACKEND_API_KEY", raising=False)
    monkeypatch.setenv("BACKEND_AUTH_DISABLED", "false")
    monkeypatch.setenv("DOCRAG_MCP_TOKEN", "docrag-token")
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    config.get_settings.cache_clear()

    from backend.api import dependencies as deps
    from backend.api.app import create_app

    docrag = FakeDocRAG()
    transport = FakeTransport("docrag")
    transport.fake = docrag
    manager = MCPManager()
    manager.register(transport)
    registry = ToolRegistry(manager)

    policy_store = InMemoryPolicyStore()
    engine = PolicyEngine(store=policy_store, approval_manager=ApprovalManager(policy_store))
    loop = EchoLoop()
    service = DocumentService(
        settings=config.get_settings(), store=InMemoryDocumentStore(), registry=registry, policy=engine,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(docrag.http), base_url="http://docrag.test",
            headers={"Authorization": "Bearer docrag-token"}),
    )
    agents = AgentManager(tool_loop=loop)

    app = create_app()
    app.dependency_overrides[deps.get_policy_store] = lambda: policy_store
    app.dependency_overrides[deps.get_agent_manager] = lambda: agents
    app.dependency_overrides[deps.get_document_service] = lambda: service
    app.dependency_overrides[deps.get_tool_registry] = lambda: registry
    monkeypatch.setattr("backend.api.routers.chat.get_document_service", lambda: service)

    client = TestClient(app)

    # Connect the fake MCP provider on the TestClient's event loop.
    @app.get("/__connect")
    async def _connect():
        await manager.connect_all()
        await registry.discover()
        return {"ok": True}

    assert client.get("/__connect").json() == {"ok": True}
    yield SimpleNamespace(client=client, docrag=docrag, loop=loop, policy_store=policy_store, service=service)
    config.get_settings.cache_clear()


def _upload(client, headers, name="report.pdf", data=None):
    return client.post("/api/documents", headers=headers, files={"file": (name, data if data is not None else b"x")})


# ════════════════════════════════════════════════════════════════════
# Authentication
# ════════════════════════════════════════════════════════════════════

PROTECTED = [
    ("GET", "/api/rules"), ("POST", "/api/rules"), ("GET", "/api/approvals"), ("GET", "/api/approvals/pending"),
    ("POST", "/api/approvals/x/approve"), ("GET", "/api/budgets"), ("PUT", "/api/budgets/default"),
    ("GET", "/api/logs"), ("GET", "/api/tools"), ("POST", "/api/chat"), ("GET", "/api/chat/conversations"),
    ("GET", "/api/documents"), ("POST", "/api/documents"), ("DELETE", "/api/documents/doc_x"),
]


class TestAuthentication:

    @pytest.mark.parametrize("method,path", PROTECTED)
    def test_every_api_route_requires_a_key(self, stack, method, path):
        assert stack.client.request(method, path).status_code == 401
        assert stack.client.request(method, path, headers={"X-API-Key": "wrong"}).status_code == 401

    def test_valid_key_is_accepted_via_either_header(self, stack):
        assert stack.client.get("/api/tools", headers=A).status_code == 200
        assert stack.client.get("/api/tools", headers={"Authorization": f"Bearer {KEY_A}"}).status_code == 200

    def test_health_stays_open_for_probes(self, stack):
        body = stack.client.get("/api/health").json()
        assert body["status"] in ("ok", "degraded") and body["auth_required"] is True

    def test_unconfigured_auth_fails_closed(self, stack, monkeypatch):
        monkeypatch.delenv("BACKEND_API_KEYS", raising=False)
        config.get_settings.cache_clear()
        assert stack.client.get("/api/rules").status_code == 503
        assert stack.client.get("/api/rules", headers=A).status_code == 503

    def test_auth_can_only_be_disabled_explicitly(self, stack, monkeypatch):
        monkeypatch.setenv("BACKEND_AUTH_DISABLED", "true")
        config.get_settings.cache_clear()
        assert stack.client.get("/api/tools").status_code == 200

    def test_unexpected_errors_return_generic_500_without_internals(self, stack, monkeypatch):
        async def explode():
            raise RuntimeError("mongodb+srv://admin:hunter2@cluster.internal/ connection reset")

        monkeypatch.setattr(stack.policy_store, "list_rules", explode)
        client = TestClient(stack.client.app, raise_server_exceptions=False)
        resp = client.get("/api/rules", headers=A)
        assert resp.status_code == 500
        assert resp.json() == {"detail": "An unexpected error occurred."}
        assert "hunter2" not in resp.text and "Traceback" not in resp.text

    def test_missing_gemini_keys_is_a_503_not_a_500(self, stack, monkeypatch):
        def no_keys(conversation_id, owner=None):
            raise ValueError("No Gemini API keys found. Set GEMINI_API_KEY, ...")

        from backend.api import dependencies as deps
        agents = stack.client.app.dependency_overrides[deps.get_agent_manager]()
        monkeypatch.setattr(agents, "get_or_create", no_keys)
        resp = stack.client.post("/api/chat", headers=A, json={"message": "hi"})
        assert resp.status_code == 503 and "No Gemini API keys found" in resp.json()["detail"]

    def test_docrag_outage_during_upload_is_a_503(self, stack, sample_pdf):
        def down(request):
            raise httpx.ConnectError("connection refused")

        stack.service._client = httpx.AsyncClient(transport=httpx.MockTransport(down), base_url="http://docrag.test")
        resp = _upload(stack.client, A, data=sample_pdf)
        assert resp.status_code == 503 and "document service is unavailable" in resp.json()["detail"]

    def test_validation_errors_do_not_echo_request_content(self, stack, caplog):
        secret = "my-password-is-hunter2"
        with caplog.at_level("DEBUG"):
            resp = stack.client.post("/api/chat", headers=A, json={"message": "", "conversation_id": {"x": secret}})
        assert resp.status_code == 422
        assert secret not in resp.text and secret not in caplog.text


# ════════════════════════════════════════════════════════════════════
# Document upload workflow
# ════════════════════════════════════════════════════════════════════


class TestDocumentWorkflow:

    def test_upload_ingests_and_returns_a_document_id(self, stack, sample_pdf):
        resp = _upload(stack.client, A, data=sample_pdf)
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["document_id"].startswith("doc_") and body["status"] == "ready"
        assert body["chunk_count"] == 3 and body["duplicate"] is False
        # ingestion went through MCP with the caller's tenant, not a model-chosen one
        assert stack.docrag.ingest_calls == [{"document_id": body["document_id"], "tenant_id": "tenant-a"}]

    def test_ingestion_is_policy_evaluated_and_audited(self, stack, sample_pdf):
        _upload(stack.client, A, data=sample_pdf)
        logs = stack.client.get("/api/logs", headers=A).json()
        assert [l["tool_name"] for l in logs] == ["docrag.ingest_document"]
        assert logs[0]["outcome"] == "ALLOWED"

    def test_policy_can_block_ingestion(self, stack, sample_pdf):
        import asyncio

        asyncio.run(stack.policy_store.create_rule(PolicyRule(
            name="no ingest", action=RuleAction.BLOCK, tool_pattern="docrag.ingest_document", reason="uploads frozen")))
        body = _upload(stack.client, A, data=sample_pdf).json()
        assert body["status"] == "failed" and "uploads frozen" in body["error"]
        assert stack.docrag.ingest_calls == []

    def test_duplicate_upload_is_not_reprocessed(self, stack, sample_pdf):
        first = _upload(stack.client, A, data=sample_pdf).json()
        again = _upload(stack.client, A, name="copy.pdf", data=sample_pdf)
        assert again.status_code == 200
        assert again.json()["duplicate"] is True and again.json()["document_id"] == first["document_id"]
        assert len(stack.docrag.ingest_calls) == 1
        assert len(stack.client.get("/api/documents", headers=A).json()) == 1

    @pytest.mark.parametrize("name,data,status", [
        ("malware.exe", b"MZ", 415), ("archive.zip", b"PK", 415), ("noext", b"abc", 415),
        ("empty.pdf", b"", 400), ("fake.pdf", b"this is not a pdf", 400),
        ("big.txt", "OVER_LIMIT", 413),
    ])
    def test_bad_uploads_get_meaningful_errors(self, stack, name, data, status):
        if data == "OVER_LIMIT":
            data = b"a" * (1024 * 1024 + 1)
        resp = _upload(stack.client, A, name=name, data=data)
        assert resp.status_code == status
        assert isinstance(resp.json()["detail"], str) and resp.json()["detail"]
        assert stack.docrag.ingest_calls == []

    def test_failed_processing_is_reported(self, stack, sample_pdf):
        stack.docrag.fail_ingest = True
        body = _upload(stack.client, A, data=sample_pdf).json()
        assert body["status"] == "failed" and "No text could be extracted" in body["message"]

    def test_documents_are_isolated_between_tenants(self, stack, sample_pdf):
        doc_id = _upload(stack.client, A, data=sample_pdf).json()["document_id"]
        assert stack.client.get("/api/documents", headers=B).json() == []
        assert stack.client.get(f"/api/documents/{doc_id}", headers=B).status_code == 404
        assert stack.client.delete(f"/api/documents/{doc_id}", headers=B).status_code == 404
        assert stack.client.post(f"/api/documents/{doc_id}/reingest", headers=B).status_code == 404
        assert stack.client.get(f"/api/documents/{doc_id}", headers=A).status_code == 200

    def test_same_file_from_two_tenants_gets_two_ids(self, stack, sample_pdf):
        a = _upload(stack.client, A, data=sample_pdf).json()["document_id"]
        b = _upload(stack.client, B, data=sample_pdf).json()["document_id"]
        assert a != b

    def test_delete_document(self, stack, sample_pdf):
        doc_id = _upload(stack.client, A, data=sample_pdf).json()["document_id"]
        assert stack.client.delete(f"/api/documents/{doc_id}", headers=A).status_code == 204
        assert stack.client.get(f"/api/documents/{doc_id}", headers=A).status_code == 404

    def test_metadata_response_never_contains_document_content(self, stack, sample_pdf):
        body = _upload(stack.client, A, data=sample_pdf).json()
        assert FACT_CODENAME not in json.dumps(body)
        assert set(body) <= {"document_id", "filename", "doc_type", "size_bytes", "status", "chunk_count",
                             "content_length", "detected_language", "error", "created_at", "updated_at",
                             "duplicate", "message"}


# ════════════════════════════════════════════════════════════════════
# Chat with attachments, tenant-scoped conversations
# ════════════════════════════════════════════════════════════════════


class TestChat:

    def test_attached_document_id_reaches_the_agent_with_tenant_context(self, stack, sample_pdf):
        doc_id = _upload(stack.client, A, data=sample_pdf).json()["document_id"]
        resp = stack.client.post("/api/chat", headers=A, json={"message": "What is the budget?", "document_ids": [doc_id]})
        assert resp.status_code == 200
        message, context = stack.loop.seen[-1]
        assert doc_id in message and "What is the budget?" in message
        assert context == {"tenant_id": "tenant-a"}

    def test_cannot_attach_another_tenants_document(self, stack, sample_pdf):
        doc_id = _upload(stack.client, A, data=sample_pdf).json()["document_id"]
        resp = stack.client.post("/api/chat", headers=B, json={"message": "hi", "document_ids": [doc_id]})
        assert resp.status_code == 404
        assert stack.loop.seen == []

    def test_invalid_document_id_is_a_clear_404(self, stack):
        resp = stack.client.post("/api/chat", headers=A, json={"message": "hi", "document_ids": ["doc_nope"]})
        assert resp.status_code == 404 and "not found" in resp.json()["detail"]

    def test_conversations_are_isolated_between_tenants(self, stack):
        cid = stack.client.post("/api/chat", headers=A, json={"message": "secret plan"}).json()["conversation_id"]
        assert stack.client.get("/api/chat/conversations", headers=B).json() == []
        assert stack.client.get(f"/api/chat/{cid}/messages", headers=B).status_code == 404
        assert stack.client.post("/api/chat", headers=B, json={"conversation_id": cid, "message": "x"}).status_code == 404
        assert stack.client.post(f"/api/chat/{cid}/reset", headers=B).status_code == 404
        assert stack.client.delete(f"/api/chat/{cid}", headers=B).status_code == 404
        assert len(stack.client.get(f"/api/chat/{cid}/messages", headers=A).json()["messages"]) == 2

    def test_llm_failure_is_reported_without_leaking_details(self, stack):
        from backend.llm.base import LLMError

        async def boom(messages, conversation_id, context=None):
            raise LLMError("Gemini request failed: 400 API key not valid: AIzaSECRETKEY")

        stack.loop.run = boom
        resp = stack.client.post("/api/chat", headers=A, json={"message": "hi"})
        assert resp.status_code == 502
        assert "AIzaSECRETKEY" not in resp.text and "Gemini API key" in resp.json()["detail"]


# ════════════════════════════════════════════════════════════════════
# Live — the real running platform
# ════════════════════════════════════════════════════════════════════


def _logs(client, cid):
    return client.get("/api/logs", params={"conversation_id": cid}).json()


@pytest.fixture(scope="module")
def live(backend_live, api_headers):
    with httpx.Client(base_url=backend_live, headers=api_headers, timeout=300, trust_env=False) as client:
        yield client


@pytest.fixture(scope="module")
def live_doc(live, sample_pdf) -> str:
    resp = live.post("/api/documents", files={"file": ("atlas-status-report.pdf", sample_pdf)})
    assert resp.status_code in (200, 201), resp.text
    assert resp.json()["status"] == "ready", resp.json()
    return resp.json()["document_id"]


@pytest.mark.live
class TestLivePlatform:

    def test_backend_health_reports_all_providers(self, live):
        body = live.get("/api/health").json()
        assert body["status"] == "ok" and body["storage_ready"] is True
        assert body["mcp_providers"]["docrag"] is True and body["mcp_providers"]["local-crud"] is True

    def test_api_requires_key(self, backend_live):
        assert httpx.get(f"{backend_live}/api/tools", trust_env=False).status_code == 401
        assert httpx.post(f"{backend_live}/api/documents", files={"file": ("a.pdf", b"x")}, trust_env=False).status_code == 401

    def test_tools_from_all_providers_are_discovered(self, live):
        tools = live.get("/api/tools").json()
        by_server: dict[str, list[str]] = {}
        for t in tools:
            by_server.setdefault(t["server_name"], []).append(t["name"])
        assert {"docrag.retrieve_chunks", "docrag.ingest_document", "docrag.query_spreadsheet"} <= set(by_server["docrag"])
        assert {"list_records", "delete_record"} <= set(by_server["local-crud"])
        assert len({t["name"] for t in tools}) == len(tools)

    def test_default_docrag_rules_are_seeded(self, live):
        ids = {r["id"] for r in live.get("/api/rules").json()}
        assert {"seed-docrag-allow-read", "seed-docrag-approve-spreadsheet-code", "seed-docrag-cache-stats-only"} <= ids

    def test_upload_rejections(self, live):
        assert live.post("/api/documents", files={"file": ("tool.exe", b"MZ")}).status_code == 415
        assert live.post("/api/documents", files={"file": ("empty.pdf", b"")}).status_code == 400
        assert live.post("/api/documents", files={"file": ("fake.pdf", b"not really a pdf")}).status_code == 400
        big = live.post("/api/documents", files={"file": ("big.txt", b"a" * (26 * 1024 * 1024))})
        assert big.status_code == 413

    def test_duplicate_upload_returns_same_id(self, live, live_doc, sample_pdf):
        again = live.post("/api/documents", files={"file": ("renamed.pdf", sample_pdf)})
        assert again.status_code == 200 and again.json()["duplicate"] is True
        assert again.json()["document_id"] == live_doc

    def test_pdf_question_answering_end_to_end(self, live, live_doc):
        resp = live.post("/api/chat", json={
            "message": "What is the internal codename of the launch vehicle and what is the approved budget?",
            "document_ids": [live_doc]})
        assert resp.status_code == 200, resp.text
        reply = resp.json()["reply"]
        assert "7731" in reply and "4.2" in reply, reply
        decisions = [(l["tool_name"], l["outcome"]) for l in _logs(live, resp.json()["conversation_id"])]
        assert ("docrag.retrieve_chunks", "ALLOWED") in decisions or ("docrag.retrieve_chunks", "REWRITTEN") in decisions

    def test_question_with_no_answer_in_document(self, live, live_doc):
        resp = live.post("/api/chat", json={
            "message": "According to the attached document only, what is the CEO's favourite ice cream flavour? "
                       "If the document does not say, reply exactly: NOT IN DOCUMENT.",
            "document_ids": [live_doc]})
        assert resp.status_code == 200
        assert "NOT IN DOCUMENT" in resp.json()["reply"].upper()

    def test_invalid_document_id(self, live):
        resp = live.post("/api/chat", json={"message": "summarise", "document_ids": ["doc_" + "f" * 24]})
        assert resp.status_code == 404

    def test_existing_crud_tools_still_work(self, live):
        resp = live.post("/api/chat", json={"message": "Use the list_records tool and tell me the name stored for user_1."})
        assert resp.status_code == 200 and "Alice" in resp.json()["reply"]
        assert any(l["tool_name"] == "list_records" for l in _logs(live, resp.json()["conversation_id"]))

    def test_policy_denial_blocks_docrag_tool(self, live, live_doc):
        rule = live.post("/api/rules", json={
            "name": "pytest: block retrieval", "action": "BLOCK", "tool_pattern": "docrag.*",
            "rule_type": "GLOB", "priority": 100000, "reason": "pytest temporary block"}).json()
        try:
            resp = live.post("/api/chat", json={
                "message": "Search the attached document for the approved budget using the retrieval tool.",
                "document_ids": [live_doc]})
            assert resp.status_code == 200
            logs = _logs(live, resp.json()["conversation_id"])
            docrag_logs = [l for l in logs if l["tool_name"].startswith("docrag.")]
            assert docrag_logs, "the model did not attempt a docrag tool"
            assert all(l["outcome"] == "BLOCKED" and l["matched_rule_id"] == rule["id"] for l in docrag_logs)
            assert "4.2" not in resp.json()["reply"], "document content leaked despite the block"
        finally:
            assert live.delete(f"/api/rules/{rule['id']}").status_code == 204

    def test_approval_required_tool_waits_then_runs(self, live, live_doc):
        rule = live.post("/api/rules", json={
            "name": "pytest: approve retrieval", "action": "REQUIRE_APPROVAL", "tool_pattern": "docrag.retrieve_chunks",
            "rule_type": "EXACT", "priority": 100000, "approval_timeout_seconds": 120}).json()
        result: dict = {}

        def ask():
            result["resp"] = live.post("/api/chat", json={
                "message": "Use the retrieval tool on the attached document: who leads the programme?",
                "document_ids": [live_doc]})

        thread = threading.Thread(target=ask)
        try:
            thread.start()
            pending, deadline = [], time.time() + 90
            while time.time() < deadline and not pending:
                pending = [a for a in live.get("/api/approvals/pending").json() if a["matched_rule_id"] == rule["id"]]
                time.sleep(1)
            assert pending, "no approval request appeared"
            assert thread.is_alive(), "chat returned before the approval was resolved"
            approved = live.post(f"/api/approvals/{pending[0]['id']}/approve", json={"resolved_by": "pytest"})
            assert approved.status_code == 200
            thread.join(timeout=180)
            assert not thread.is_alive()
            resp = result["resp"]
            assert resp.status_code == 200 and "Kessler" in resp.json()["reply"]
            outcomes = [l["outcome"] for l in _logs(live, resp.json()["conversation_id"]) if l["tool_name"] == "docrag.retrieve_chunks"]
            assert "APPROVED" in outcomes
        finally:
            thread.join(timeout=200)
            live.delete(f"/api/rules/{rule['id']}")

    def test_budget_limit_stops_the_conversation(self, live, live_doc):
        cid = live.post("/api/chat", json={"message": "Reply with the single word: ready"}).json()["conversation_id"]
        assert live.put(f"/api/budgets/{cid}", json={"max_tokens": 1}).status_code == 200
        try:
            resp = live.post("/api/chat", json={
                "conversation_id": cid, "document_ids": [live_doc],
                "message": "Use the retrieval tool to find the approved budget in the attached document."})
            assert resp.status_code == 200
            logs = _logs(live, cid)
            assert any(l["outcome"] == "BUDGET_EXCEEDED" for l in logs)
            assert not any(l["tool_name"].startswith("docrag.") for l in logs), "tool ran after budget was exceeded"
            state = live.get(f"/api/budgets/{cid}/state").json()
            assert state["total_tokens"] > 1
        finally:
            live.delete(f"/api/budgets/{cid}")
            live.delete(f"/api/chat/{cid}")

    def test_frontend_proxy_serves_api_without_exposing_the_key(self):
        try:
            page = httpx.get("http://127.0.0.1:5173/", timeout=3, trust_env=False)
        except Exception:
            pytest.skip("frontend dev server is not running")
        assert page.status_code == 200 and 'id="root"' in page.text
        # no key sent by the "browser": the dev proxy attaches it server-side
        tools = httpx.get("http://127.0.0.1:5173/api/tools", timeout=10, trust_env=False)
        assert tools.status_code == 200 and any(t["name"].startswith("docrag.") for t in tools.json())
