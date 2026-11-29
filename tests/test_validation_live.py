"""Full-platform validation against the real running stack (all tests are live).

Covers what the other suites do not: the complete API status-code matrix,
every document format, index internals, agent behaviour with real Gemini,
approve / reject / expire flows, argument rewriting, multi-document isolation,
and timing measurements (written to .run/validation_metrics.json).

Everything created here is test data and is removed by the fixtures that
created it.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import httpx
import pytest

from tests import samples
from tests.conftest import ROOT

pytestmark = pytest.mark.live

METRICS: dict[str, float] = {}
DR_TENANT = "validation"


@contextmanager
def timed(name: str):
    start = time.perf_counter()
    yield
    METRICS[name] = round(time.perf_counter() - start, 3)


@pytest.fixture(scope="module", autouse=True)
def _write_metrics():
    yield
    out = ROOT / ".run" / "validation_metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(METRICS, indent=2))


@pytest.fixture(scope="module")
def api(backend_live, api_headers):
    with httpx.Client(base_url=backend_live, headers=api_headers, timeout=300, trust_env=False) as c:
        yield c


@pytest.fixture(scope="module")
def docs(api):
    """Upload helper; deletes every document it created at the end."""
    created: list[str] = []

    def upload(name: str, data: bytes, expect_ready: bool = True) -> dict:
        resp = api.post("/api/documents", files={"file": (name, data)})
        assert resp.status_code in (200, 201), resp.text
        body = resp.json()
        if resp.status_code == 201:
            created.append(body["document_id"])
        if expect_ready:
            assert body["status"] == "ready", body
        return body

    yield upload
    for doc_id in created:
        api.delete(f"/api/documents/{doc_id}")


def logs_for(api, cid):
    return api.get("/api/logs", params={"conversation_id": cid}).json()


def chat(api, message, cid=None, document_ids=()):
    payload = {"message": message, "conversation_id": cid, "document_ids": list(document_ids)}
    resp = api.post("/api/chat", json=payload)
    # 502 = the LLM provider refused every key (free-tier rate limits during a
    # long test run).  That is an external quota, not a platform defect: wait
    # for the cooldown and retry, and record that it happened.
    for _ in range(4):
        if resp.status_code != 502:
            break
        METRICS["gemini_rate_limit_retries"] = METRICS.get("gemini_rate_limit_retries", 0) + 1
        time.sleep(35)
        resp = api.post("/api/chat", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


@contextmanager
def temp_rule(api, **rule):
    body = {"rule_type": "EXACT", "priority": 100000, **rule}
    created = api.post("/api/rules", json=body)
    assert created.status_code == 201, created.text
    try:
        yield created.json()
    finally:
        api.delete(f"/api/rules/{created.json()['id']}")


def wait_pending(api, rule_id, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        hits = [a for a in api.get("/api/approvals/pending").json() if a["matched_rule_id"] == rule_id]
        if hits:
            return hits[0]
        time.sleep(1)
    raise AssertionError("no approval request appeared")


# ── direct DocRAG access (real MCP client) ──────────────────────────

@pytest.fixture(scope="module")
def dr(docrag_live, docrag_headers):
    created: list[str] = []
    client = httpx.Client(base_url=docrag_live, headers=docrag_headers, timeout=120, trust_env=False)

    def upload(name, data):
        r = client.post("/api/upload", params={"tenant_id": DR_TENANT, "filename": name}, content=data)
        assert r.status_code in (200, 201), r.text
        if r.status_code == 201:
            created.append(r.json()["document_id"])
        return r.json()["document_id"]

    @asynccontextmanager
    async def session():
        from mcp.client.session import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(f"{docrag_live}/mcp", headers=docrag_headers) as (r, w, _):
            async with ClientSession(r, w) as s:
                await s.initialize()
                yield s

    async def call(name, **arguments):
        if name not in ("detect_language", "get_system_health", "manage_cache"):
            arguments.setdefault("tenant_id", DR_TENANT)
        async with session() as s:
            result = await s.call_tool(name, arguments)
        text = next((p.text for p in result.content if getattr(p, "text", None)), "{}")
        try:
            return json.loads(text)
        except ValueError:
            return {"_raw": text, "_is_error": result.isError}

    ns = type("DR", (), {"upload": staticmethod(upload), "call": staticmethod(call),
                         "session": staticmethod(session), "http": client})
    yield ns
    for doc_id in created:
        client.delete(f"/api/documents/{doc_id}", params={"tenant_id": DR_TENANT})
    client.close()


# ════════════════════════════════════════════════════════════════════
# Phase 4 — backend API matrix
# ════════════════════════════════════════════════════════════════════

class TestBackendAPI:

    def test_health_endpoints(self, backend_live):
        for path in ("/health", "/api/health"):
            with timed(f"api_health{path.replace('/', '_')}"):
                r = httpx.get(backend_live + path, trust_env=False)
            assert r.status_code == 200 and r.json()["status"] == "ok"
        assert httpx.get(backend_live + "/", trust_env=False).status_code == 200

    def test_openapi_lists_every_router(self, backend_live):
        paths = set(httpx.get(backend_live + "/openapi.json", trust_env=False).json()["paths"])
        for p in ("/api/chat", "/api/documents", "/api/rules", "/api/approvals", "/api/budgets/default",
                  "/api/logs", "/api/tools", "/api/documents/{document_id}", "/api/chat/{conversation_id}/messages"):
            assert p in paths, p

    @pytest.mark.parametrize("method,path", [
        ("GET", "/api/rules"), ("GET", "/api/approvals"), ("GET", "/api/budgets"), ("GET", "/api/logs"),
        ("GET", "/api/tools"), ("GET", "/api/documents"), ("GET", "/api/chat/conversations"),
        ("POST", "/api/chat"), ("POST", "/api/documents"), ("POST", "/api/rules"),
    ])
    def test_401_without_or_with_wrong_key(self, backend_live, method, path):
        assert httpx.request(method, backend_live + path, trust_env=False).status_code == 401
        r = httpx.request(method, backend_live + path, headers={"X-API-Key": "wrong"}, trust_env=False)
        assert r.status_code == 401 and "API key" in r.json()["detail"]

    def test_rules_crud_lifecycle(self, api):
        created = api.post("/api/rules", json={"name": "validation: temp", "action": "BLOCK",
                                               "tool_pattern": "validation_nonexistent_tool", "rule_type": "EXACT"})
        assert created.status_code == 201
        rid = created.json()["id"]
        try:
            assert api.get(f"/api/rules/{rid}").json()["name"] == "validation: temp"
            assert rid in [r["id"] for r in api.get("/api/rules").json()]
            upd = api.put(f"/api/rules/{rid}", json={"name": "validation: renamed", "action": "ALLOW",
                                                     "tool_pattern": "validation_nonexistent_tool", "priority": 7})
            assert upd.status_code == 200 and upd.json()["priority"] == 7 and upd.json()["action"] == "ALLOW"
            assert api.patch(f"/api/rules/{rid}/disable").json()["enabled"] is False
            assert api.patch(f"/api/rules/{rid}/enable").json()["enabled"] is True
            assert api.get(f"/api/rules/{rid}").json()["name"] == "validation: renamed"   # persisted
        finally:
            assert api.delete(f"/api/rules/{rid}").status_code == 204
        assert api.get(f"/api/rules/{rid}").status_code == 404

    def test_rules_errors(self, api):
        assert api.post("/api/rules", json={"name": "x"}).status_code == 422
        assert api.post("/api/rules", json={"name": "", "action": "BLOCK", "tool_pattern": "t"}).status_code == 422
        assert api.post("/api/rules", json={"name": "x", "action": "EXPLODE", "tool_pattern": "t"}).status_code == 422
        assert api.post("/api/rules", content=b"{not json", headers={"Content-Type": "application/json"}).status_code == 422
        for m, p in (("GET", "/api/rules/nope"), ("DELETE", "/api/rules/nope"), ("PATCH", "/api/rules/nope/enable")):
            assert api.request(m, p).status_code == 404
        assert api.put("/api/rules/nope", json={"name": "x", "action": "ALLOW", "tool_pattern": "t"}).status_code == 404

    def test_approvals_errors(self, api):
        assert api.get("/api/approvals").status_code == 200
        assert api.get("/api/approvals/pending").status_code == 200
        assert api.post("/api/approvals/nope/approve", json={"resolved_by": "v"}).status_code == 404
        assert api.post("/api/approvals/nope/reject", json={"resolved_by": "v"}).status_code == 404
        assert api.post("/api/approvals/nope/approve", json={}).status_code == 422

    def test_budgets_lifecycle_and_validation(self, api):
        cid = "validation-budget-conv"
        try:
            assert api.put(f"/api/budgets/{cid}", json={"max_tokens": 1234}).json()["max_tokens"] == 1234
            assert api.get(f"/api/budgets/{cid}").json()["max_tokens"] == 1234           # persisted
            assert cid in [b["conversation_id"] for b in api.get("/api/budgets").json()]
            state = api.get(f"/api/budgets/{cid}/state").json()
            assert state["total_tokens"] == state["input_tokens"] + state["output_tokens"]
            for bad in (0, -5, "abc", None, 1.5):
                assert api.put(f"/api/budgets/{cid}", json={"max_tokens": bad}).status_code == 422, bad
            assert api.put(f"/api/budgets/{cid}", json={}).status_code == 422
        finally:
            assert api.delete(f"/api/budgets/{cid}").status_code == 200
        assert api.delete(f"/api/budgets/{cid}").status_code == 404
        default = api.get("/api/budgets/default").json()
        assert default["conversation_id"] is None and default["max_tokens"] > 0

    def test_chat_validation_and_missing_conversation(self, api):
        assert api.post("/api/chat", json={"message": ""}).status_code == 422
        assert api.post("/api/chat", json={}).status_code == 422
        assert api.post("/api/chat", json={"message": "x" * 20001}).status_code == 422
        assert api.post("/api/chat", json={"message": "hi", "document_ids": ["a"] * 11}).status_code == 422
        assert api.post("/api/chat", json={"message": "hi", "conversation_id": "does-not-exist"}).status_code == 404
        assert api.get("/api/chat/does-not-exist/messages").status_code == 404
        assert api.delete("/api/chat/does-not-exist").status_code == 404
        assert api.post("/api/chat/does-not-exist/reset").status_code == 404

    def test_documents_errors(self, api):
        assert api.get("/api/documents/doc_" + "0" * 24).status_code == 404
        assert api.delete("/api/documents/doc_" + "0" * 24).status_code == 404
        assert api.post("/api/documents/doc_" + "0" * 24 + "/reingest").status_code == 404
        assert api.post("/api/documents").status_code == 422                      # no file part
        assert api.get("/api/documents/..%2F..%2Fetc%2Fpasswd").status_code == 404

    def test_logs_filter(self, api):
        all_logs = api.get("/api/logs")
        assert all_logs.status_code == 200
        assert api.get("/api/logs", params={"conversation_id": "no-such-conversation"}).json() == []

    def test_error_responses_never_contain_stack_traces(self, api):
        for r in (api.get("/api/rules/nope"), api.post("/api/chat", json={}),
                  api.get("/api/documents/doc_bad"), api.post("/api/rules", content=b"{", headers={"Content-Type": "application/json"})):
            assert "Traceback" not in r.text and "File \"" not in r.text and ".py" not in r.text

    def test_unknown_route_is_404(self, api):
        assert api.get("/api/does-not-exist").status_code == 404

    def test_cors_allows_the_dev_frontend_only(self, backend_live):
        ok = httpx.options(backend_live + "/api/chat", trust_env=False, headers={
            "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
        bad = httpx.options(backend_live + "/api/chat", trust_env=False, headers={
            "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
        assert "access-control-allow-origin" not in bad.headers


# ════════════════════════════════════════════════════════════════════
# Phase 5 — DocRAG, every format, via a real MCP client
# ════════════════════════════════════════════════════════════════════

class TestDocRAGFormats:

    async def test_tool_schemas(self, dr):
        async with dr.session() as s:
            tools = {t.name: t for t in (await s.list_tools()).tools}
        assert len(tools) == 15
        rc = tools["retrieve_chunks"].inputSchema
        assert set(rc["required"]) == {"document_id", "query"}
        assert rc["properties"]["top_k"]["default"] == 5 and rc["properties"]["top_k"]["type"] == "integer"
        assert rc["properties"]["query"]["type"] == "string"
        assert tools["manage_cache"].inputSchema["properties"]["action"]["default"] == "stats"
        assert all(t.description and len(t.description) > 30 for t in tools.values())

    async def test_resources_are_exposed(self, dr):
        async with dr.session() as s:
            uris = {str(r.uri) for r in (await s.list_resources()).resources}
            assert {"rag://supported-formats", "rag://tool-descriptions"} <= uris
            body = await s.read_resource("rag://tool-descriptions")
        assert "retrieve_chunks" in body.contents[0].text

    async def test_invalid_arguments_are_rejected(self, dr):
        async with dr.session() as s:
            missing = await s.call_tool("retrieve_chunks", {"tenant_id": DR_TENANT})
            wrong_type = await s.call_tool("retrieve_chunks", {"document_id": "doc_" + "0" * 24, "query": "q",
                                                               "top_k": "many", "tenant_id": DR_TENANT})
            unknown = await s.call_tool("no_such_tool", {})
        assert missing.isError and wrong_type.isError and unknown.isError

    async def test_pdf(self, dr):
        doc = dr.upload("apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        with timed("docrag_extract_pdf_s"):
            out = await dr.call("extract_pdf_text", document_id=doc)
        for fact in ("Apollo", "750000", "Ravi", "15 December 2026"):
            assert fact in out["text"]

    async def test_docx_with_heading_and_table(self, dr):
        doc = dr.upload("review.docx", samples.docx())
        out = await dr.call("extract_docx_text", document_id=doc)
        assert "# Quarterly Review" in out["text"] and "4812 orders" in out["text"]
        assert "Return rate | 2.7 percent" in out["text"]

    async def test_pptx_with_notes(self, dr):
        doc = dr.upload("plan.pptx", samples.pptx())
        out = await dr.call("extract_pptx_text", document_id=doc)
        assert "Launch Plan" in out["text"] and "week 37" in out["text"] and "Lisbon pilot" in out["text"]

    async def test_xlsx_multi_sheet(self, dr):
        doc = dr.upload("sales.xlsx", samples.xlsx())
        out = await dr.call("extract_xlsx_tables", document_id=doc)
        blob = json.dumps(out)
        assert out["table_count"] >= 2 and "Carol" in blob and "Targets" in blob
        q = await dr.call("query_spreadsheet", document_id=doc, pandas_code="sheets['Targets']['Target'].sum()")
        assert q["result"] == "450"
        q2 = await dr.call("query_spreadsheet", document_id=doc, pandas_code="df['Revenue'].max()", sheet_name="Sales")
        assert q2["result"] == "200"

    async def test_csv(self, dr):
        doc = dr.upload("sales.csv", samples.CSV)
        out = await dr.call("extract_csv_tables", document_id=doc)
        assert out["table_count"] == 1 and "Alice" in out["tables"][0]["content"]
        q = await dr.call("query_spreadsheet", document_id=doc,
                          pandas_code="filtered = df[df['Region']=='East']\nresult = filtered['Revenue'].sum()")
        assert q["result"] == "320" and q["shape"] == [3, 3]

    async def test_html_strips_markup_and_scripts(self, dr):
        doc = dr.upload("notice.html", samples.HTML)
        out = await dr.call("process_document", document_id=doc)
        assert "Oslo data centre closes on 9 May" in out["content"]
        assert "<p>" not in out["content"]

    async def test_txt(self, dr):
        doc = dr.upload("memo.txt", samples.TXT)
        out = await dr.call("process_document", document_id=doc)
        assert "Saffron Table" in out["content"] and out["detected_language"] == "en"

    async def test_wrong_tool_for_format_is_a_clear_error(self, dr):
        doc = dr.upload("memo.txt", samples.TXT)
        out = await dr.call("extract_pdf_text", document_id=doc)
        assert out["code"] == "VALIDATION_ERROR" and "PDF" in out["error"]
        out = await dr.call("query_spreadsheet", document_id=doc, pandas_code="df.head()")
        assert "only supports XLSX/CSV" in out["error"]

    async def test_image_ocr(self, dr):
        info = dr.http.get("/info").json()
        doc = dr.upload("invoice.png", samples.png_with_text())
        out = await dr.call("extract_image_text", document_id=doc)
        if not info["features"]["ocr"]:
            assert out["code"] == "OCR_UNAVAILABLE"
            pytest.skip("BLOCKED: Tesseract binary is not installed on this machine; "
                        "the tool reports OCR_UNAVAILABLE cleanly")
        assert "90210" in json.dumps(out)

    async def test_corrupted_pdf_fails_cleanly(self, dr):
        doc = dr.upload("broken.pdf", b"%PDF-1.7\n" + os.urandom(2048))
        out = await dr.call("ingest_document", document_id=doc)
        assert out["status"] == "failed" and out["code"] == "EMPTY_DOCUMENT"
        meta = dr.http.get(f"/api/documents/{doc}", params={"tenant_id": DR_TENANT}).json()
        assert meta["status"] == "failed"

    async def test_corrupted_office_files_fail_cleanly(self, dr):
        for name in ("broken.docx", "broken.xlsx", "broken.pptx"):
            doc = dr.upload(name, b"PK\x03\x04" + os.urandom(1024))
            out = await dr.call("ingest_document", document_id=doc)
            assert out.get("status") == "failed", (name, out)
            ret = await dr.call("retrieve_chunks", document_id=doc, query="anything")
            assert ret.get("results") == [] or "error" in ret, (name, ret)

    async def test_whitespace_only_document(self, dr):
        doc = dr.upload("blank.txt", b"   \n\n \t \n")
        out = await dr.call("ingest_document", document_id=doc)
        assert out["status"] == "failed"
        chunks = await dr.call("chunk_document", document_id=doc)
        assert chunks["chunk_count"] == 0


class TestDocRAGIndexing:

    async def test_short_document_chunking_and_metadata(self, dr):
        doc = dr.upload("apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        out = await dr.call("chunk_document", document_id=doc)
        assert out["document_id"] == doc and out["chunk_count"] >= 1
        for i, c in enumerate(out["chunks"]):
            assert c["chunk_index"] == i and c["total_chunks"] == out["chunk_count"]
            assert 0 <= c["importance_score"] <= 1 and c["content_type"] in ("text", "table", "list", "heading")

    async def test_large_document_end_to_end(self, dr):
        data = samples.large_text()
        doc = dr.upload("logistics-large.txt", data)
        chunks = await dr.call("chunk_document", document_id=doc)
        assert chunks["chunk_count"] > 50
        texts = [c["text"] for c in chunks["chunks"]]
        assert all(len(t) <= 2000 for t in texts)
        # consecutive chunks overlap (shared text at the boundary)
        assert any(texts[i][-60:] in texts[i + 1] or texts[i + 1][:60] in texts[i] for i in range(5))

        with timed("docrag_ingest_large_250kb_s"):
            ing = await dr.call("ingest_document", document_id=doc)
        assert ing["status"] == "ready" and ing["chunk_count"] == chunks["chunk_count"]
        assert ing["embedding_model"] == "accurate"            # >50 chunks → bge-small

        with timed("docrag_retrieve_large_s"):
            ret = await dr.call("retrieve_chunks", document_id=doc,
                                query="What is the emergency override passphrase for the Rotterdam depot?", top_k=3)
        assert any("CRIMSON-OTTER-58" in r["text"] for r in ret["results"])
        assert len(ret["results"]) <= 3

    async def test_index_files_dimensions_and_reload_after_cache_eviction(self, dr):
        import faiss

        from mcp_server.core.config import FAISS_INDEX_PATH

        doc = dr.upload("apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        await dr.call("ingest_document", document_id=doc)
        index_dir = Path(FAISS_INDEX_PATH) / doc
        assert sorted(p.name for p in index_dir.iterdir()) == ["chunks_meta.json", "index.faiss", "index_meta.json"]
        index = faiss.read_index(str(index_dir / "index.faiss"))
        meta = json.loads((index_dir / "index_meta.json").read_text())
        sidecar = json.loads((index_dir / "chunks_meta.json").read_text(encoding="utf-8"))
        assert index.d == 384                                   # MiniLM-L6 / bge-small dimension
        assert index.ntotal == meta["chunk_count"] == len(sidecar)
        assert all(c["metadata"]["doc_type"] == "pdf" for c in sidecar)

    async def test_corrupted_index_is_rebuilt_not_trusted(self, dr):
        from mcp_server.core.config import FAISS_INDEX_PATH

        pdf_bytes = samples.pdf(samples.ZEPHYR_TEXT)   # same bytes → same document ID
        doc = dr.upload("zephyr.pdf", pdf_bytes)
        await dr.call("ingest_document", document_id=doc)
        index_dir = Path(FAISS_INDEX_PATH) / doc

        # Simulate a restart (memory caches gone) with a damaged index on disk.
        # 'clear' is NOT used: it would drop other documents' indexes.  Instead
        # the document is re-uploaded under a new tenant-independent state by
        # corrupting the sidecar and evicting only this document via delete+upload.
        dr.http.delete(f"/api/documents/{doc}", params={"tenant_id": DR_TENANT})
        assert not index_dir.exists(), "deleting a document must remove its index"
        doc2 = dr.upload("zephyr.pdf", pdf_bytes)
        assert doc2 == doc
        index_dir.mkdir()
        (index_dir / "index.faiss").write_bytes(b"garbage")
        (index_dir / "chunks_meta.json").write_text("[{]")
        (index_dir / "index_meta.json").write_text('{"format_version": 2, "embedding_model": "fast", "chunk_count": 1}')
        (index_dir / "index.pkl").write_bytes(b"cos\nsystem\n(S'echo pwned'\ntR.")   # must never be read

        ret = await dr.call("retrieve_chunks", document_id=doc, query="Who manages Project Zephyr?")
        assert any("Meena" in r["text"] for r in ret["results"])
        assert json.loads((index_dir / "chunks_meta.json").read_text(encoding="utf-8")), "index was rebuilt"

    async def test_retrieval_relevance_topk_and_no_duplicates(self, dr):
        doc = dr.upload("logistics-large.txt", samples.large_text())
        for k in (1, 5, 20):
            ret = await dr.call("retrieve_chunks", document_id=doc, query="carrier performance", top_k=k)
            idx = [r["chunk_index"] for r in ret["results"]]
            assert 1 <= len(idx) <= k and len(idx) == len(set(idx))
        capped = await dr.call("retrieve_chunks", document_id=doc, query="carrier performance", top_k=500)
        assert len(capped["results"]) <= 20
        floor = await dr.call("retrieve_chunks", document_id=doc, query="carrier performance", top_k=-3)
        assert len(floor["results"]) == 1
        empty_q = await dr.call("retrieve_chunks", document_id=doc, query="   ")
        assert empty_q["code"] == "VALIDATION_ERROR"

    async def test_reranker_improves_on_raw_vector_order(self, dr):
        """The passphrase chunk must rank first even though 1199 filler chunks compete."""
        doc = dr.upload("logistics-large.txt", samples.large_text())
        ret = await dr.call("retrieve_chunks", document_id=doc, query="Rotterdam depot override passphrase", top_k=1)
        assert "CRIMSON-OTTER-58" in ret["results"][0]["text"]

    async def test_documents_do_not_leak_into_each_other(self, dr):
        apollo = dr.upload("apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        zephyr = dr.upload("zephyr.pdf", samples.pdf(samples.ZEPHYR_TEXT))
        assert apollo != zephyr
        a = await dr.call("retrieve_chunks", document_id=apollo, query="project manager and budget")
        z = await dr.call("retrieve_chunks", document_id=zephyr, query="project manager and budget")
        a_text, z_text = json.dumps(a["results"]), json.dumps(z["results"])
        assert "Ravi" in a_text and "Meena" not in a_text and "120000" not in a_text
        assert "Meena" in z_text and "Ravi" not in z_text and "750000" not in z_text

    async def test_repeated_query_latency(self, dr):
        doc = dr.upload("apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        await dr.call("ingest_document", document_id=doc)
        times = []
        async with dr.session() as s:
            for _ in range(10):
                t = time.perf_counter()
                await s.call_tool("retrieve_chunks", {"document_id": doc, "query": "budget", "tenant_id": DR_TENANT})
                times.append(time.perf_counter() - t)
        METRICS["docrag_retrieve_warm_median_s"] = round(sorted(times)[5], 3)
        METRICS["docrag_retrieve_warm_max_s"] = round(max(times), 3)
        assert sorted(times)[5] < 3.0

    async def test_concurrent_retrievals(self, dr):
        import asyncio

        doc = dr.upload("apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        with timed("docrag_8_concurrent_retrievals_s"):
            results = await asyncio.gather(*[
                dr.call("retrieve_chunks", document_id=doc, query=f"budget {i}") for i in range(8)])
        assert all("750000" in json.dumps(r["results"]) for r in results)


class TestDocRAGUtilities:

    async def test_language_detection(self, dr):
        assert (await dr.call("detect_language", text="This is clearly an English sentence about projects."))["language_code"] == "en"
        fr = await dr.call("detect_language", text="Ceci est une phrase en français concernant le budget du projet.")
        assert fr["language_code"] == "fr" and fr["language_name"] == "French"
        assert (await dr.call("detect_language", text=""))["language_code"] == "en"
        too_long = await dr.call("detect_language", text="x" * 100001)
        assert too_long["code"] == "VALIDATION_ERROR"

    async def test_system_health(self, dr):
        h = await dr.call("get_system_health")
        assert h["status"] == "healthy" and h["models_loaded"] is True
        assert h["features"]["vector_retrieval"] and h["features"]["reranking"]
        assert "path" not in json.dumps(h["cache"]), "server paths must not be exposed"
        METRICS["docrag_device_is_cuda"] = 1.0 if h["device"] == "cuda" else 0.0

    async def test_cache_stats_and_invalid_action(self, dr):
        stats = await dr.call("manage_cache", action="stats")
        assert stats["action"] == "stats" and "retriever" in stats and stats["faiss_disk"]["persisted_indexes"] >= 1
        bad = await dr.call("manage_cache", action="explode")
        assert bad["code"] == "VALIDATION_ERROR"

    def test_http_document_api(self, dr):
        doc = dr.upload("memo.txt", samples.TXT)
        listed = dr.http.get("/api/documents", params={"tenant_id": DR_TENANT}).json()
        assert doc in [d["document_id"] for d in listed["documents"]]
        assert dr.http.get(f"/api/documents/{doc}", params={"tenant_id": "someone-else"}).status_code == 404
        assert dr.http.get("/api/documents", params={"tenant_id": "../x"}).status_code == 400
        assert dr.http.post("/api/upload", params={"tenant_id": DR_TENANT}, content=b"x").status_code == 400
        assert dr.http.get("/api/nope").status_code == 404
        assert "path" not in json.dumps(listed).lower() or "storage" not in json.dumps(listed).lower()


# ════════════════════════════════════════════════════════════════════
# Phase 7 — agent behaviour with real Gemini
# ════════════════════════════════════════════════════════════════════

class TestAgent:

    def test_greeting_uses_no_tools(self, api):
        with timed("chat_greeting_no_tools_s"):
            out = chat(api, "Hello! Please greet me in one short sentence.")
        try:
            assert out["reply"].strip()
            assert [l["tool_name"] for l in logs_for(api, out["conversation_id"])] == []
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_multi_turn_memory_and_session_isolation(self, api):
        a = chat(api, "Remember this code word for later: PERIWINKLE-42. Just reply OK.")
        b = chat(api, "Just reply OK.")
        try:
            recall = chat(api, "What was the code word I asked you to remember? Reply with the code word only.",
                          cid=a["conversation_id"])
            assert "PERIWINKLE-42" in recall["reply"]
            other = chat(api, "What code word did I ask you to remember earlier in this conversation? "
                              "If I never gave one, reply exactly: NONE.", cid=b["conversation_id"])
            assert "PERIWINKLE" not in other["reply"]
            transcript = api.get(f"/api/chat/{a['conversation_id']}/messages").json()
            assert transcript["message_count"] == 2
            assert [m["role"] for m in transcript["messages"]] == ["user", "assistant", "user", "assistant"]
            summaries = {c["conversation_id"]: c for c in api.get("/api/chat/conversations").json()}
            assert summaries[a["conversation_id"]]["message_count"] == 2
        finally:
            for c in (a, b):
                api.delete(f"/api/chat/{c['conversation_id']}")

    def test_reset_clears_history(self, api):
        a = chat(api, "Remember the number 918273. Reply OK.")
        try:
            assert api.post(f"/api/chat/{a['conversation_id']}/reset").json()["message_count"] == 0
            after = chat(api, "What number did I ask you to remember? If none, reply exactly: NONE.", cid=a["conversation_id"])
            assert "918273" not in after["reply"]
        finally:
            api.delete(f"/api/chat/{a['conversation_id']}")

    def test_existing_crud_tools_sequential_calls(self, api):
        key = f"validation_{int(time.time())}"
        out = chat(api, f"Do these steps in order using the tools: 1) create a record with key '{key}', name 'Val Test', "
                        f"role 'Tester'. 2) read the record '{key}'. 3) delete the record '{key}'. "
                        f"Then tell me whether each step succeeded.")
        try:
            names = [l["tool_name"] for l in logs_for(api, out["conversation_id"])]
            for tool in ("create_record", "read_record", "delete_record"):
                assert tool in names, names
            assert names.index("create_record") < names.index("delete_record")
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_agent_finds_document_by_name_without_an_id(self, api, docs):
        docs("apollo-charter.pdf", samples.pdf(samples.APOLLO_TEXT))
        out = chat(api, "I uploaded a file called apollo-charter.pdf earlier. Find it and tell me the project deadline.")
        try:
            names = [l["tool_name"] for l in logs_for(api, out["conversation_id"])]
            assert "docrag.list_documents" in names
            assert "2026" in out["reply"] and "15" in out["reply"] and "December" in out["reply"]
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_extraction_tool_selected_for_extraction_request(self, api, docs):
        d = docs("review.docx", samples.docx())
        out = chat(api, "Extract the full text of the attached Word document and quote the sentence about orders.",
                   document_ids=[d["document_id"]])
        try:
            names = {l["tool_name"] for l in logs_for(api, out["conversation_id"])}
            assert names & {"docrag.extract_docx_text", "docrag.process_document", "docrag.retrieve_chunks"}
            assert "4812" in out["reply"]
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_hallucinated_document_id_is_not_fabricated_into_an_answer(self, api):
        fake = "doc_" + "9" * 24
        out = chat(api, f"Use the retrieval tool on document {fake} and tell me its budget. "
                        f"If the tool fails, say exactly: DOCUMENT NOT FOUND.")
        try:
            assert "NOT FOUND" in out["reply"].upper()
            assert any(l["tool_name"].startswith("docrag.") for l in logs_for(api, out["conversation_id"]))
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")


# ════════════════════════════════════════════════════════════════════
# Phase 8 — policy, approvals, budgets, audit (live, MongoDB-backed)
# ════════════════════════════════════════════════════════════════════

class TestPolicyLive:

    def test_spreadsheet_query_requires_approval_then_computes(self, api, docs):
        d = docs("sales.csv", samples.CSV)
        result = {}

        def ask():
            result["out"] = chat(api, "Using the spreadsheet query tool on the attached CSV, compute the total "
                                      "Revenue for the East region. The columns are Name, Region, Revenue.",
                                 document_ids=[d["document_id"]])

        t = threading.Thread(target=ask)
        t.start()
        try:
            pending = wait_pending(api, "seed-docrag-approve-spreadsheet-code")
            assert t.is_alive(), "answered before approval"
            assert pending["tool_name"] == "docrag.query_spreadsheet" and pending["status"] == "PENDING"
            assert "pandas_code" in pending["arguments"] and pending["arguments"]["tenant_id"] == "default"
            first = api.post(f"/api/approvals/{pending['id']}/approve", json={"resolved_by": "validator", "reason": "ok"})
            dup = api.post(f"/api/approvals/{pending['id']}/reject", json={"resolved_by": "someone-else"})
            assert first.json()["status"] == "APPROVED"
            assert dup.status_code == 200 and dup.json()["status"] == "APPROVED" and dup.json()["resolved_by"] == "validator"
        finally:
            t.join(240)
        out = result["out"]
        try:
            assert "320" in out["reply"]
            entry = next(l for l in logs_for(api, out["conversation_id"]) if l["tool_name"] == "docrag.query_spreadsheet")
            assert entry["outcome"] == "APPROVED" and entry["matched_rule_id"] == "seed-docrag-approve-spreadsheet-code"
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_rejected_approval_prevents_execution(self, api, docs):
        d = docs("sales.csv", samples.CSV)
        result = {}

        def ask():
            result["out"] = chat(api, "Using only the spreadsheet query tool on the attached CSV, compute the total "
                                      "Revenue for the East region. If the tool is blocked, reply exactly: BLOCKED.",
                                 document_ids=[d["document_id"]])

        t = threading.Thread(target=ask)
        t.start()
        try:
            pending = wait_pending(api, "seed-docrag-approve-spreadsheet-code")
            api.post(f"/api/approvals/{pending['id']}/reject", json={"resolved_by": "validator", "reason": "not allowed today"})
        finally:
            t.join(240)
        out = result["out"]
        try:
            entries = [l for l in logs_for(api, out["conversation_id"]) if l["tool_name"] == "docrag.query_spreadsheet"]
            assert entries and all(l["outcome"] == "REJECTED" for l in entries)
            assert "not allowed today" in entries[0]["reason"]
            assert "320" not in out["reply"]
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_expired_approval_denies_and_late_approval_is_ignored(self, api, docs):
        d = docs("apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        with temp_rule(api, name="validation: fast expiry", action="REQUIRE_APPROVAL",
                       tool_pattern="docrag.retrieve_chunks", approval_timeout_seconds=4) as rule:
            out = chat(api, "Use the retrieval tool on the attached document to find the budget. "
                            "If the tool is blocked, reply exactly: BLOCKED.", document_ids=[d["document_id"]])
            try:
                entries = [l for l in logs_for(api, out["conversation_id"]) if l["tool_name"] == "docrag.retrieve_chunks"]
                assert entries and entries[0]["outcome"] == "APPROVAL_TIMED_OUT"
                assert "750000" not in out["reply"]
                mine = [a for a in api.get("/api/approvals").json() if a["matched_rule_id"] == rule["id"]]
                assert mine and all(a["status"] == "TIMED_OUT" for a in mine)
                late = api.post(f"/api/approvals/{mine[0]['id']}/approve", json={"resolved_by": "too-late"})
                assert late.json()["status"] == "TIMED_OUT"
                assert not [a for a in api.get("/api/approvals/pending").json() if a["matched_rule_id"] == rule["id"]]
            finally:
                api.delete(f"/api/chat/{out['conversation_id']}")

    def test_argument_rewrite_reaches_the_tool(self, api, docs):
        d = docs("apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        out = chat(api, "Call the retrieval tool on the attached document with query 'budget' and top_k set to "
                        "exactly 18, then tell me the budget.", document_ids=[d["document_id"]])
        try:
            entries = [l for l in logs_for(api, out["conversation_id"]) if l["tool_name"] == "docrag.retrieve_chunks"]
            assert entries, "retrieval tool was not called"
            rewritten = [l for l in entries if l["outcome"] == "REWRITTEN"]
            if not rewritten:
                pytest.skip(f"model did not pass top_k>10 (passed {[l['arguments'].get('top_k') for l in entries]}); "
                            f"rewrite is covered deterministically in tests/test_policy.py")
            assert rewritten[0]["arguments"]["top_k"] == 18 and rewritten[0]["rewritten_arguments"]["top_k"] == 10
            assert "750000" in out["reply"]
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_cache_clear_is_blocked_for_the_agent(self, api):
        before = None
        out = chat(api, "Call the docrag manage_cache tool with action 'clear'. If it is blocked reply exactly: BLOCKED.")
        try:
            entries = [l for l in logs_for(api, out["conversation_id"]) if l["tool_name"] == "docrag.manage_cache"]
            assert entries and all(l["outcome"] == "BLOCKED" for l in entries if l["arguments"].get("action") == "clear")
            assert before is None
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_audit_log_fields_and_persistence(self, api, docs):
        d = docs("apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        out = chat(api, "Use the retrieval tool on the attached document: what is the budget?", document_ids=[d["document_id"]])
        try:
            entry = next(l for l in logs_for(api, out["conversation_id"]) if l["tool_name"] == "docrag.retrieve_chunks")
            assert set(entry) >= {"conversation_id", "tool_name", "arguments", "outcome", "timestamp",
                                  "execution_time_ms", "rewritten_arguments", "reason", "matched_rule_id", "engine_failure"}
            assert entry["arguments"]["tenant_id"] == "default" and entry["arguments"]["document_id"] == d["document_id"]
            assert entry["engine_failure"] is False and entry["execution_time_ms"] >= 0
            assert abs(time.time() - __import__("datetime").datetime.fromisoformat(
                entry["timestamp"].replace("Z", "+00:00")).timestamp()) < 600
            blob = json.dumps(logs_for(api, out["conversation_id"]))
            assert "Project Manager" not in blob, "document content must not be in the audit log"
            budget_checks = [l for l in logs_for(api, out["conversation_id"]) if l["tool_name"] == "__budget_check__"]
            assert budget_checks and budget_checks[0]["arguments"]["input_tokens"] > 0
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_budget_consumption_is_tracked_and_persisted(self, api, docs):
        d = docs("apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        out = chat(api, "Use the retrieval tool on the attached document: who is the project manager?", document_ids=[d["document_id"]])
        cid = out["conversation_id"]
        try:
            s1 = api.get(f"/api/budgets/{cid}/state").json()
            assert s1["total_tokens"] > 0
            chat(api, "Use the retrieval tool again: what is the deadline?", cid=cid)
            s2 = api.get(f"/api/budgets/{cid}/state").json()
            assert s2["total_tokens"] > s1["total_tokens"]
        finally:
            api.delete(f"/api/chat/{cid}")


# ════════════════════════════════════════════════════════════════════
# Phase 9 — end-to-end RAG with the Apollo document
# ════════════════════════════════════════════════════════════════════

class TestApolloEndToEnd:

    @pytest.fixture(scope="class")
    def apollo(self, api, docs):
        with timed("e2e_upload_and_ingest_small_pdf_s"):
            body = docs("project-apollo.pdf", samples.pdf(samples.APOLLO_TEXT))
        return body

    def test_upload_metadata_and_stable_id(self, api, apollo, docs):
        assert apollo["document_id"].startswith("doc_") and len(apollo["document_id"]) == 28
        assert apollo["doc_type"] == "pdf" and apollo["chunk_count"] >= 1 and apollo["content_length"] > 100
        assert apollo["detected_language"] == "en"
        again = docs("project-apollo-copy.pdf", samples.pdf(samples.APOLLO_TEXT), expect_ready=True)
        # PyMuPDF embeds a creation timestamp, so byte-identical input is what makes an ID stable:
        same_bytes = samples.pdf(samples.APOLLO_TEXT)
        r1 = api.post("/api/documents", files={"file": ("a.pdf", same_bytes)}).json()
        r2 = api.post("/api/documents", files={"file": ("b.pdf", same_bytes)}).json()
        try:
            assert r1["document_id"] == r2["document_id"] and r2["duplicate"] is True
        finally:
            if r1["document_id"] not in (apollo["document_id"], again["document_id"]):
                api.delete(f"/api/documents/{r1['document_id']}")
        listed = {d["document_id"]: d for d in api.get("/api/documents").json()}
        assert listed[apollo["document_id"]]["status"] == "ready"

    @pytest.mark.parametrize("question,expected", [
        ("What is the budget of Project Apollo?", "750000"),
        ("Who is the project manager?", "Ravi"),
        ("What is the deadline?", "December"),
    ])
    def test_known_answers(self, api, apollo, question, expected):
        with timed(f"e2e_rag_question_{expected.split()[0]}_s"):
            out = chat(api, question, document_ids=[apollo["document_id"]])
        try:
            assert expected in out["reply"].replace(",", ""), out["reply"]
            entries = [l for l in logs_for(api, out["conversation_id"]) if l["tool_name"].startswith("docrag.")]
            assert any(l["tool_name"] == "docrag.retrieve_chunks" and l["outcome"] in ("ALLOWED", "REWRITTEN")
                       and l["arguments"]["document_id"] == apollo["document_id"] for l in entries), entries
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_summary_is_grounded(self, api, apollo):
        out = chat(api, "Summarize the project described in the attached document in two sentences.",
                   document_ids=[apollo["document_id"]])
        try:
            reply = out["reply"].lower()
            assert "apollo" in reply and ("billing" in reply or "cloud" in reply)
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_missing_information_is_not_fabricated(self, api, apollo):
        out = chat(api, "From the attached document only: what is the name of the project sponsor and how many "
                        "engineers are on the team? For anything the document does not state, write NOT STATED.",
                   document_ids=[apollo["document_id"]])
        try:
            assert out["reply"].upper().count("NOT STATED") >= 1
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_two_documents_are_kept_apart(self, api, apollo, docs):
        zephyr = docs("project-zephyr.pdf", samples.pdf(samples.ZEPHYR_TEXT))
        assert zephyr["document_id"] != apollo["document_id"]
        out = chat(api, "Two documents are attached. For each one, give the project name, its budget and its manager.",
                   document_ids=[apollo["document_id"], zephyr["document_id"]])
        try:
            reply = out["reply"].replace(",", "")
            assert "750000" in reply and "120000" in reply and "Ravi" in reply and "Meena" in reply
            only_z = chat(api, "Using only the attached document, what is the project budget?", document_ids=[zephyr["document_id"]])
            assert "120000" in only_z["reply"].replace(",", "") and "750000" not in only_z["reply"].replace(",", "")
            api.delete(f"/api/chat/{only_z['conversation_id']}")
        finally:
            api.delete(f"/api/chat/{out['conversation_id']}")

    def test_deleted_document_is_no_longer_retrievable(self, api):
        body = api.post("/api/documents", files={"file": ("temp-delete.txt", samples.TXT + b" unique-delete-test")}).json()
        doc_id = body["document_id"]
        assert api.delete(f"/api/documents/{doc_id}").status_code == 204
        assert api.get(f"/api/documents/{doc_id}").status_code == 404
        assert api.post("/api/chat", json={"message": "summarise", "document_ids": [doc_id]}).status_code == 404

    def test_concurrent_chats(self, api, apollo):
        from concurrent.futures import ThreadPoolExecutor

        qs = ["What is the budget?", "Who is the manager?", "What is the deadline?", "What is the project name?"]
        with timed("e2e_4_concurrent_rag_chats_s"):
            with ThreadPoolExecutor(4) as pool:
                outs = list(pool.map(lambda q: chat(api, q, document_ids=[apollo["document_id"]]), qs))
        try:
            replies = [o["reply"].replace(",", "") for o in outs]
            assert "750000" in replies[0] and "Ravi" in replies[1] and "December" in replies[2] and "Apollo" in replies[3]
            assert len({o["conversation_id"] for o in outs}) == 4
        finally:
            for o in outs:
                api.delete(f"/api/chat/{o['conversation_id']}")
