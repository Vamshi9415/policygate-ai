# Integrated AI Platform

One project that combines two previously separate systems:

- **Guarded AI Agent** — the primary application: FastAPI backend, Gemini LLM,
  agent + tool loop, policy engine (rules, approvals, budgets, audit log),
  MongoDB persistence, and the React/TypeScript admin + chat UI.
- **DocRAG** — a document-processing MCP server (PDF/DOCX/PPTX/XLSX/CSV/TXT/HTML
  extraction, OCR, adaptive chunking, embeddings, FAISS search, cross-encoder
  reranking, sandboxed spreadsheet queries).

DocRAG is **not** a second chatbot. It runs as its own process and is consumed
by the Guarded AI Agent purely as an MCP tool provider over Streamable HTTP.
The agent decides when to use document tools, and every call goes through the
policy engine.

## Architecture

```text
 Browser (React/TS, Vite)
      │  /api/*            (dev proxy attaches the API key server-side)
      ▼
 FastAPI backend  :8000 ── auth (API key → tenant)
      │
      ├─ AgentManager → Agent → ToolLoop ⇄ Gemini
      │                           │
      │                     PolicyEngine      rules · approvals · budgets · audit log (MongoDB)
      │                           │ allow
      │                     ToolRegistry      canonical names, tenant binding, routing
      │                           │
      │            ┌──────────────┼────────────────┐
      │        local-crud      context7          docrag
      │        (stdio)         (HTTP, optional)  (Streamable HTTP + bearer token)
      │                                            │
      └─ POST /api/documents ── file bytes ──▶ DocRAG  :8001
                                               /api/upload   store file → document ID
                                               /mcp          ingest · retrieve · extract · …
                                               storage/ indexes/ cache/ logs/
```

The backend never imports DocRAG's Python code (`tests/test_migration.py`
enforces this). File bytes go to DocRAG over a small authenticated HTTP upload
endpoint; every operation on a stored document — ingestion included — is an MCP
tool call that passes through `PolicyEngine` and `ToolRegistry`.

## Layout

```text
backend/     FastAPI app, agent, llm, mcp (manager/registry/transports), policy, documents, core
docrag/      mcp_server/ (the MCP service) + tests/ ; runtime data in storage/ indexes/ cache/ logs/
frontend/    React + TypeScript UI (Vite)
tests/       integration tests (migration, DocRAG, MCP, policy, end-to-end, live infrastructure)
scripts/     start_docrag.ps1 · start_backend.ps1 · start_all.ps1 · stop_all.ps1 · smoke_e2e.py · build_env.py
docs/        original READMEs of both source projects (reference)
deploy/      legacy deployment files from the Guarded Agent repo (not used locally)
```

## Setup

Requirements: Python 3.10+, Node 20+, a MongoDB Atlas cluster, a Gemini API key.

```powershell
cd D:\0_placements\Integrated-AI-Platform

# 1. Configuration
Copy-Item .env.example .env        # then edit .env

# 2. Python dependencies — single environment …
python -m pip install -r requirements.txt
#    … or one virtualenv per service (the scripts pick these up automatically)
python -m venv backend\.venv ; backend\.venv\Scripts\pip install -r backend\requirements.txt
python -m venv docrag\.venv  ; docrag\.venv\Scripts\pip  install -r docrag\requirements.txt

# 3. Frontend dependencies
cd frontend ; npm ci ; cd ..
```

`BACKEND_API_KEY` and `DOCRAG_MCP_TOKEN` are secrets you generate yourself:
`python -c "import secrets; print(secrets.token_urlsafe(32))"`.

OCR needs the Tesseract binary (on `PATH`, or set `TESSERACT_CMD`). Without it
everything else works and `docrag.extract_image_text` reports OCR as unavailable.

## Running

Everything (validates config, starts DocRAG, waits for it, starts the backend,
optionally the frontend, prints URLs; Ctrl+C stops all):

```powershell
.\scripts\start_all.ps1 -Frontend
.\scripts\start_all.ps1 -Frontend -Detach     # leave running; stop with .\scripts\stop_all.ps1
```

Each service on its own:

```powershell
.\scripts\start_docrag.ps1                    # DocRAG MCP   http://127.0.0.1:8001/mcp
.\scripts\start_backend.ps1                   # Backend API  http://127.0.0.1:8000
cd frontend ; npm run dev                     # Frontend     http://127.0.0.1:5173
```

Equivalent raw commands:

```powershell
cd docrag ; python -m mcp_server --transport streamable-http --host 127.0.0.1 --port 8001
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000      # from the project root
cd frontend ; npm run dev
```

The first DocRAG start downloads three small Hugging Face models (~250 MB).

Open <http://127.0.0.1:5173>, go to **Chat**, click the paperclip to upload a
document, wait for the "ingested successfully" confirmation, and ask about it.
Quick check without the UI: `python scripts\smoke_e2e.py [file]`.

## Configuration

All services read the single `.env` in the project root (located from file
paths, never the working directory). See `.env.example` for every variable.

| Variable | Used by | Purpose |
|---|---|---|
| `GEMINI_API_KEY` / `GEMINI_API_KEYS` | backend | Gemini credentials; rate-limited or unusable keys are skipped with a cooldown |
| `GEMINI_MODEL` / `GEMINI_TIMEOUT_SECONDS` | backend | model name (default `gemini-3.6-flash`; optional `GEMINI_THINKING_LEVEL`) and per-call timeout (90 s) |
| `MONGO_USER` `MONGO_PASS` `MONGO_HOST_URI` `MONGO_DB_NAME` `MONGO_APP_NAME` | backend | MongoDB Atlas |
| `BACKEND_API_KEY` / `BACKEND_API_KEYS` | backend, Vite proxy | API authentication; `tenant:key` pairs for multi-tenancy |
| `BACKEND_AUTH_DISABLED` | backend | `true` disables auth (local development only) |
| `DOCRAG_MCP_URL` | backend | DocRAG endpoint (default `http://127.0.0.1:8001/mcp`) |
| `DOCRAG_MCP_TOKEN` | backend + DocRAG | shared bearer token for `/mcp` and `/api/*` |
| `DOCRAG_REQUIRED` | backend | `true`: refuse to start if DocRAG is unreachable |
| `DOCRAG_HOST` `DOCRAG_PORT` | DocRAG | bind address |
| `DOCRAG_ALLOW_URL_FETCH` | DocRAG | allow fetching documents from URLs (off by default) |
| `MAX_UPLOAD_MB` / `DOCRAG_MAX_UPLOAD_MB` | backend / DocRAG | upload size limit (25) |
| `CONTEXT7_API_KEY` | backend | optional Context7 MCP provider |

## Tools and policy

Tools are discovered dynamically from every connected MCP server at startup.
Existing tools keep their names (`delete_record`, …); DocRAG tools are exposed
under server-qualified names (`docrag.retrieve_chunks`, `docrag.ingest_document`,
`docrag.query_spreadsheet`, …), so names from different servers can never
collide and policy rules can target `docrag.*`. If two un-namespaced servers
ever expose the same name, both fall back to qualified names.

Flow for every tool call: `Gemini → ToolLoop → PolicyEngine → (deny | approval | allow) → ToolRegistry → MCP server`.
The rule evaluator's baseline is still *default allow* when no rule matches,
so three rules are seeded for DocRAG at startup (editable in the Rules page):

| Rule | Effect |
|---|---|
| `docrag.*` allow (priority 10) | read tools allowed; `top_k` clamped to 1–10 |
| `docrag.query_spreadsheet` require approval (100) | runs LLM-written pandas code — a human approves each call |
| `docrag.manage_cache` allow only `action=stats` (100) | clearing all indexes is blocked for the agent |

Disable a seeded rule rather than deleting it (deleted seeds are re-created on
restart), or set `SEED_DEFAULT_POLICIES=false`.

## Documents

`POST /api/documents` (multipart) validates type/size, stores the file in
DocRAG, runs `docrag.ingest_document` (extract → chunk → embed → FAISS index)
and returns a **document ID** (`doc_` + 24 hex). The ID is derived from the
tenant and the file's SHA-256, so re-uploading the same file returns the same
ID without re-processing, and two tenants never share an ID. Document metadata
lives in MongoDB (`documents` collection); bytes, text and vectors stay in
`docrag/storage` and `docrag/indexes`. Supported: pdf, docx, pptx, xlsx, csv,
txt, html, png, jpg.

## Security notes

- **API auth**: every `/api` route except `/api/health` requires an API key
  (`X-API-Key` or `Authorization: Bearer`). No key configured ⇒ routes return
  503 (fail closed). Each key maps to a tenant.
- **Tenancy**: conversations and documents are scoped to the caller's tenant;
  another tenant's ID is a 404. DocRAG tools take a `tenant_id` parameter that
  is hidden from the LLM and injected by the backend from the authenticated
  request — a value supplied by the model, or by a policy rewrite, is discarded.
  Policy rules, approvals, budgets ceilings and the audit log remain
  platform-wide admin data (as in the original), not per-tenant.
- **DocRAG auth**: bearer token on `/mcp` and `/api/*`; refuses to bind to a
  non-loopback address without a token; DNS-rebinding protection on `/mcp`.
- **SSRF**: URL fetching is disabled by default — documents are addressed by
  ID. If enabled, URLs are restricted to http(s), resolved addresses must be
  public (loopback/private/link-local/metadata blocked, IPv4-mapped IPv6
  included), redirects are re-validated per hop, and size/time are capped.
- **FAISS trust boundary**: indexes are stored as a raw FAISS file plus JSON
  sidecars. Nothing is pickled or unpickled; `allow_dangerous_deserialization`
  is gone. Index directories are addressed only by server-generated keys that
  must resolve inside `docrag/indexes`.
- **Logging**: request bodies, tool arguments carrying content (queries, code,
  text) and tool results are not logged; HTTP client URL logging is suppressed.
- **Spreadsheet sandbox**: an AST allow/deny filter over restricted builtins
  (file/network I/O on `pd`/`np`, imports, dunder/private attributes blocked).
  It is defence in depth, not a security boundary — which is why the tool
  requires approval by default. Run DocRAG with least privilege.

## Tests

```powershell
python -m pytest tests                      # everything; live tests auto-skip if services are down
python -m pytest tests -m "not live"        # offline only (no network, DB, or services)
python -m pytest backend/api/tests backend/policy/test    # original backend suites
cd docrag ; python -m pytest tests          # original DocRAG unit suites
python scripts\ui_check.py                  # real-browser UI check (needs: pip install playwright; uses system Chrome/Edge)
```

`tests/test_validation_live.py` is the full-platform validation (API matrix,
every document format, agent behaviour, approvals, Apollo end-to-end). It makes
many real Gemini calls; on free-tier keys it can exhaust the daily quota.
See `VALIDATION_REPORT.md` for the latest results.

## Tracing and evals

- **Tracing**: OpenTelemetry spans for each turn, LLM call, policy decision and
  tool call, with token usage (`backend/observability/tracing.py`). Off by
  default; set `OTEL_TRACING_ENABLED=true` to turn it on.
- **Retrieval evals**: `python evals/retrieval_eval.py` reports hit@1, recall@k
  and MRR on a small golden set.
- **Agent evals**: `python evals/agent_eval.py` checks tool choice, policy
  compliance, tenant binding and answers against the real model (uses API calls).

## Known limitations

- Approval waits and the agent cache are per-process. Approvals are now safe
  across workers (store polling + atomic transitions), but run the backend
  with a single worker: conversation history is cached in process memory.
- A document uploaded while DocRAG's index for it is cold is indexed on first
  use; very large documents make the first upload slow (synchronous ingestion).
- OCR requires a local Tesseract install.
- `deploy/legacy` is kept for reference; the Vercel/Azure configs predate
  DocRAG and would need a hosted DocRAG service (`DOCRAG_MCP_URL`, token).

## Extension points (not implemented)

- **More MCP providers**: register a transport in
  `backend/api/dependencies.py:get_mcp_manager`; add its name to
  `DEFAULT_NAMESPACED_SERVERS` in `backend/mcp/registry.py` to namespace it.
- **Other LLMs / routing**: implement `BaseLLMClient` (`backend/llm/base.py`).
- **Multi-agent / graphs**: `Agent` depends only on `ToolLoop.run`.
