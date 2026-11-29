# New AI Pipelines for the Integrated AI Platform (state as of November 2026)

Codebase sources are cited as local file paths under `D:\0_placements\Integrated-AI-Platform\`. Web sources are cited as links. Ranked recommendations, effort estimates and integration designs are the researcher's inferences. They are grounded in the code review and the cited findings, but no source states them.

## Q1. What the project already does well, and what is missing

### Takeaway
The platform is a well-built, security-minded tool-calling agent: policy-gated MCP calls, approvals, budgets, an audit log, tenancy, SSRF and pickle hardening, and about 478 tests. It has no evaluation, no observability or tracing, no streaming, no memory or history management, no caching, and no citations. The RAG is single-document, vector-only retrieval. Separately, the default model `gemini-2.5-flash` is deprecated and will be auto-routed to a different model on 1 December 2026, so that needs fixing first.

### Cited Findings

**Implemented (verified in code)**

*Architecture and agent*
- The architecture is: React/Vite UI, then a FastAPI backend (API key mapped to a tenant), then AgentManager, Agent, ToolLoop and Gemini, then PolicyEngine, ToolRegistry, and three MCP servers: local-crud (stdio), context7 (HTTP, optional) and DocRAG (Streamable HTTP with a bearer token) — `README.md`
- The backend never imports DocRAG code, and a test enforces this. Even ingestion runs as an MCP tool call through PolicyEngine — `README.md`; `tests/test_migration.py`
- ToolLoop runs up to `MAX_TOOL_TURNS_DEFAULT = 8` turns.
  - It runs a budget gate before the first LLM call, meters every LLM call, and retries once on an empty model response.
  - It runs the tool calls of one turn concurrently with `asyncio.gather(..., return_exceptions=True)`.
  - Stop reasons are `completed`, `budget_exceeded` and `max_turns_reached`.
  - Source: `backend/agent/tool_loop.py`
- Policy is checked against the canonical tool name, so aliases cannot dodge a rule. The tenant parameters are re-bound after any policy rewrite of the arguments — `backend/agent/tool_loop.py` (`_execute_one`)

*Policy, LLM client and persistence*
- The rule engine is composed of RuleMatcher, PriorityResolver and ConstraintEvaluator. Constraint types are path_prefix, regex, max_length, allowed_values and numeric_range — `backend/policy/rules.py`
- The baseline is default-allow, with seeded DocRAG rules:
  - `docrag.*` is allowed, with `top_k` clamped to 1–10.
  - `query_spreadsheet` requires approval.
  - `manage_cache` is limited to `stats`.
  - Source: `README.md`; `backend/policy/defaults.py`
- The Gemini client uses the `google-genai` SDK. It has round-robin key rotation with a cooldown on 429 or 404 errors, sanitizes tool schemas, and uses a 90 s timeout. The default model is `gemini-2.5-flash` — `backend/llm/gemini.py`; `.env.example`
- MongoDB stores conversations, documents, rules, approvals, budgets and the audit log — `backend/agent/chat_store.py`; `backend/policy/mongo_store.py`; `backend/documents/store.py`

*DocRAG*
- DocRAG tools:
  - extract_pdf, docx, pptx, xlsx, csv and image (OCR) text
  - ingest_document, list_documents, process_document, chunk_document
  - retrieve_chunks
  - query_spreadsheet (pandas code checked by an AST allow/deny list)
  - detect_language, get_system_health, manage_cache
  - Source: `docrag/mcp_server/tools/*.py`
- Retrieval is FAISS vector search with cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and an importance-based diversity filter. The embedding models are MiniLM-L6 (fast) and bge-small-en-v1.5 (accurate) — `docrag/mcp_server/services/retrieval.py`; `.env.example`
- Chunking is adaptive by document type, for example PDF 1500/300 and PPTX 800/150, with importance scoring — `docrag/mcp_server/services/chunking.py`
- The local-crud MCP server is a toy record store with five functions (list, read, create, update, delete records) — `backend/mcp/server.py`

*Measured performance*
- Warm retrieval median is 0.105 s.
- A large 250 KB ingest takes 1.585 s.
- A chat greeting with no tools takes 2.357 s.
- The test run recorded 84 Gemini rate-limit retries.
- Source: `.run/validation_metrics.json`

**Gaps (verified by absence in code)**

*Already listed as unimplemented in the README*
- The README's "Extension points (not implemented)" section names:
  - Evaluation (RAGAS, DeepEval, LLM-as-judge)
  - Observability, with suggested hooks at `PolicyEngine._log_safely` and `ToolRegistry.execute`
  - Other LLMs and routing through `BaseLLMClient`
  - Multi-agent setups and graphs
  - Source: `README.md`

*No observability, streaming or memory*
- There is no tracing code. A grep for `opentelemetry`, `langfuse` and `prometheus` in `backend/` and `docrag/mcp_server/` returns nothing.
- There is no streaming:
  - `ChatResponse` carries only `conversation_id` and `reply`, with no citations, tool trace or usage — `backend/api/schemas_chat.py`
  - The frontend chat client has no stream or EventSource handling — `frontend/src/api/chat.ts`
- There is no history window, summarisation or long-term memory. The full message list is passed to `llm.generate` on every turn — `backend/agent/agent.py`; `backend/agent/tool_loop.py`
- Conversation history is cached in process memory, so the backend must run with a single worker — `README.md` "Known limitations"
- Ingestion is synchronous, so large uploads are slow on first use. There is no background job queue — `README.md` "Known limitations"

*Retrieval and citation gaps*
- `retrieve_chunks` is scoped to one `document_id` and returns `text`, `chunk_index`, `importance_score` and `content_type`. It returns no page number, so the UI cannot show page-level citations. There is no hybrid BM25 + vector search and no cross-document search — `docrag/mcp_server/tools/query.py`; `docrag/mcp_server/services/retrieval.py`

*Model deprecation*
- Google lists `gemini-2.5-flash` as deprecated: no longer selectable in AI Studio, and limited to existing API users. It "will automatically route to" `gemini-3.5-flash-lite` effective 1 December 2026. Current stable text models include `gemini-3.8-flash`, `gemini-3.6-flash` and `gemini-3.5-flash-lite`. There is also a Gemini 4 family (`gemini-4-carbon` and others) — [Gemini models page](https://aistudio.google.com/docs/models)

### Inferences
- **Top priority:** change `GEMINI_MODEL` to a current stable model (for example `gemini-3.8-flash`) and re-run `tests/test_validation_live.py` before 1 December 2026. The silent re-route to a Flash-Lite model could change tool-calling quality.
- **Strengths for interviews:** the strongest story is "guardrails as architecture". A Protocol-based policy port, human-in-the-loop approvals, budget metering on every LLM call, tenant-injected hidden parameters, and an MCP trust boundary are uncommon in student projects.
- **Biggest credibility gap:** there is no evidence of answer quality (no eval numbers) and no runtime visibility (no traces). Interviewers usually ask "how do you know it works?" and "how would you debug a bad answer?"

### Gaps
- I did not read every frontend page or the policy store in full, so minor existing features (for example per-rule analytics) may have been missed.
- I did not verify whether the newer Gemini models keep identical function-calling behaviour with the current `sanitize_schema` logic.

## Q2. Which pipelines to add: evaluation, ranking, integration, libraries, effort, talking points

### Takeaway
1. Build the evaluation pipeline first, then observability. These are the most-demanded skills and directly fix the project's biggest gap.
2. Next add RAG upgrades with citations, streaming and memory: hybrid search, cross-document search, page-level citations, SSE streaming and conversation memory.
3. Then add one or two new capability pipelines that reuse the PolicyEngine story: NL-to-MongoDB query through the official MongoDB MCP server, a web or deep-research agent, and multimodal document understanding with Gemini vision.
4. Treat GraphRAG, voice, A2A, semantic caching and a model router as stretch goals. Fine-tuning, recommendation and email/calendar automation are low value for this project.

### Cited Findings

**Evaluation and CI**
- DeepEval is pytest-native and fits CI workflows. RAGAS focuses on RAG-specific metrics (faithfulness, retrieval quality, grounding). Many teams use DeepEval as the harness and add RAGAS scores as custom metrics — [aadhar-build RAGAS vs DeepEval](https://aadhar-build.github.io/llm-evals-comparison/comparisons/ragas-vs-deepeval.html); [qaskills DeepEval vs RAGAS 2026](https://qaskills.sh/blog/deepeval-vs-ragas-llm-evaluation-2026)
- Every RAGAS metric calls an LLM. 1,000 samples with 4 metrics means 4,000+ calls, so CI eval sets need to be small. A 2026 tutorial pins Ragas 0.4.3 because the APIs change — [premai RAG evaluation 2026](https://blog.premai.io/rag-evaluation-metrics-frameworks-testing-2026); [tech-insider eval pipeline 2026](https://tech-insider.org/how-to-build-llm-evaluation-pipeline-2026/)
- There is a community example of a "CI/CD-integrated RAG evaluation pipeline — quality gate" using Ragas with an LLM judge — [PyPI rag-eval-gate](https://pypi.org/project/rag-eval-gate/0.1.0/)

**Observability**
- The OpenTelemetry GenAI semantic conventions, including agent and framework spans, are still in "Development" status — [OpenTelemetry GenAI agent spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/index.md)
- The GenAI conventions moved to a dedicated repository in semconv v1.42.0 (June 2026) — [dev.to azena-ai](https://dev.to/azena-ai/opentelemetrys-genai-semantic-conventions-are-not-stable-yet-heres-what-actually-shipped-in-2026-3mke) (secondary source)
- Arize Phoenix 15.10.0+ converts incoming `gen_ai.*` OTel attributes to OpenInference at ingest, so OTel-native traces show message I/O, tool calls and token counts — [Phoenix release note 05-15-2026](https://www.arize.com/docs/phoenix/release-notes/05-2026/05-15-2026-otel-semconv-conversion.md)
- Langfuse accepts OTLP over HTTP at `/api/public/otel` — [dev.to OTel GenAI](https://dev.to/gabrielanhaia/opentelemetry-genai-semantic-conventions-your-llm-traces-should-look-like-this-in-2026-3ff6) (secondary source)

**NL-to-MongoDB**
- MongoDB ships an official MCP server with database tools (queries, aggregation pipelines, insert, update and delete). It comes in a self-managed local version and an Atlas-managed version, and some tools differ between the two — [MongoDB MCP Server docs](https://www.mongodb.com/docs/mcp-server/overview/); [MongoDB MCP tools](https://www.mongodb.com/docs/mcp-server/tools/)

**Web search and MCP ecosystem**
- Brave has an official MCP server, which replaces the older community Brave Search server — [best-of-mcp-servers](https://github.com/tolkonepiu/best-of-mcp-servers); [flobo3/servers](https://github.com/flobo3/servers)
- The MCP Registry has about 53,075 records as of 1 November 2026. These are registry identities, not distinct products — [API Tracker MCP stats 2026-11-01](https://apitracker.io/mcp-statistics/2026-11-01)

**Gemini capabilities (current lineup)**
- `gemini-embedding-2` is multimodal: text, image, video, audio and PDF.
- `gemini-3.8-live` is the default model for low-latency voice agents.
- `gemini-3.5-transcribe` handles speech-to-text, and `gemini-3.8-flash-tts` handles text-to-speech.
- Source: [Gemini models page](https://aistudio.google.com/docs/models)
- Gemini 3.8 Live supports asynchronous function calling and built-in audio streaming. Context caching is listed as not supported for it — [Gemini 3.8 Live](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live)

**GraphRAG**
- In a systematic comparison, standard RAG did better on single-hop and detail questions and GraphRAG did better on multi-hop reasoning. The authors found them complementary, with no consistent winner — [Han et al., RAG vs GraphRAG](https://arxiv.org/html/2502.11371v2)
- GraphRAG-Bench (ICLR 2026) reports +4.5% reasoning depth on HotpotQA multi-hop questions, with about 2.3× higher latency attributed to earlier work — [GraphRAG-Bench](https://arxiv.org/html/2506.05690v3)
- A Lund University thesis (June 2026) found that LightRAG leads on relational multi-hop queries while chunk-based pipelines dominate factoid retrieval — [Lundberg thesis](https://lup.lub.lu.se/student-papers/record/9239602/file/9239606.pdf)

**A2A**
- A2A had more than 150 supporting organisations at its one-year mark (April 2026) and a v1.0 stable spec. It is framed as complementary to MCP: MCP connects tools, A2A connects agents — [Linux Foundation press release](https://linuxfoundation.org/press/a2a-protocol-surpasses-150-organizations-lands-in-major-cloud-platforms-and-sees-enterprise-production-use-in-first-year); [Google Open Source Blog](https://opensource.googleblog.com/2026/04/a-year-of-open-collaboration-celebrating-the-anniversary-of-a2a.html)
- A2A was reported to be moving to the Agentic AI Foundation in August 2026 — [Axios](https://axios.com/2026/08/17/a2a-agentic-ai-foundation-open-ai-standards). Governance reports conflict.

**Semantic caching**
- Redis claims up to 90% cost savings and up to 15× faster responses on cache hits. It notes that real savings depend on the hit rate, and LangCache is in preview — [Redis LangCache docs](https://redis.io/docs/latest/develop/ai/langcache)
- I found no independent production hit-rate data. Threshold tuning trades wrong answers against fewer hits — [Redis: what is semantic caching](https://redis.io/blog/what-is-semantic-caching/)

### Inferences — ranked recommendations

Effort assumes one student working part-time: S is 2–4 days, M is 1–2 weeks, L is 3+ weeks.

**Tier 1: build these first (highest value for the project and for interviews)**

1. **Evaluation pipeline (RAG + agent evals in CI). Effort M.**
   - *What it does:*
     - A versioned golden set of about 30–60 questions over the sample documents in `tests/samples.py`, plus policy scenarios such as "must request approval", "must refuse cache clear" and "must not invent doc IDs".
     - Metrics:
       - Faithfulness, answer relevancy, context precision and context recall (RAGAS).
       - Tool-call correctness, meaning the right tool and arguments (DeepEval or custom asserts).
       - Policy-compliance rate and latency/token cost per answer.
   - *Integration:*
     - A new `evals/` package that drives `POST /api/chat`, reusing the `smoke_e2e.py` and `test_end_to_end.py` path.
     - It reads retrieved chunks and tool calls from the audit log or the transcript.
     - Use Gemini (or a cheaper Flash-Lite) as the judge.
     - A pytest marker `eval` and a GitHub Actions job that gates on threshold drops, with results stored in MongoDB `eval_runs` and a frontend "Evals" page.
   - *Libraries:* DeepEval, Ragas (pinned version), pytest.
   - *Talking points:*
     - Judge bias and calibration against hand labels.
     - Keeping eval cost bounded, given the 84 rate-limit retries already observed.
     - Regression gating, and offline vs online eval.
   - *Bonus:* this is the prerequisite for measuring every later upgrade.

2. **Observability and tracing pipeline. Effort S–M.**
   - *What it does:* one trace per chat turn. Spans cover each LLM call (model, tokens, latency), each policy decision (rule id, effect, wait time for approvals) and each MCP tool call (server, duration, error). It also adds metrics dashboards.
   - *Integration:*
     - OpenTelemetry SDK in the backend, with spans at `ToolLoop.run`, `GeminiLLM.generate`, `PolicyEngine._log_safely` and `ToolRegistry.execute` (the hooks the README names).
     - Propagate trace context to DocRAG over HTTP headers.
     - Export OTLP to a local Arize Phoenix (pip-installable, runs on Windows) or self-hosted Langfuse (Docker).
     - Link `trace_id` into the existing Mongo audit-log entries and the Logs page.
   - *Libraries:* opentelemetry-sdk, OpenInference or OpenLLMetry instrumentation, Phoenix or Langfuse.
   - *Talking points:* the GenAI semantic conventions (and that they are still in Development), cost attribution per tenant, and debugging a hallucination from its trace.

3. **RAG quality upgrade: hybrid + cross-document retrieval with citations. Effort M.**
   - *What it does:*
     - BM25 + FAISS fusion (reciprocal rank fusion) before the existing cross-encoder.
     - A `docrag.search_documents` tool across all of a tenant's documents.
     - Page and slide numbers in chunk metadata.
     - Structured citations returned in `ChatResponse` and rendered in the UI.
     - Optionally, query rewriting or HyDE through Gemini.
   - *Integration:* inside DocRAG (`services/retrieval.py`, `processors/pdf.py` to keep page numbers), with the new tools picked up automatically by the existing `docrag.*` policy rule.
   - *Libraries:* `rank_bm25` or `bm25s`. Optionally `gemini-embedding-2` as a third embedding option, compared through the Tier 1 #1 eval harness.
   - *Talking points:* measured before/after context recall from your own evals, why hybrid beats pure dense on IDs and numbers, and the reranker latency budget.

4. **Streaming and conversation-memory pipeline. Effort M.**
   - *What it does:*
     - Server-Sent Events from `/api/chat/stream` that emit tokens, tool-call start/finish and approval-pending events, so the UI shows live agent steps.
     - A token-aware history window with rolling summarisation of older turns.
     - Optional long-term user memory: facts extracted by Gemini, stored in MongoDB, and retrieved by embedding.
   - *Integration:*
     - Streaming via the google-genai streaming API and FastAPI `StreamingResponse`.
     - Memory as a `MemoryStore` behind a Protocol, like `ChatStore`, or as its own MCP server (`memory.*`) so policy can govern memory writes.
     - It also removes the "single worker / in-process history" limitation if history is always reloaded from Mongo.
   - *Talking points:* the context-window economics behind the budget engine, privacy and deletion of memories, and UX latency (time to first token).

**Tier 2: one or two new capability pipelines (pick based on interest)**

5. **NL-to-MongoDB analytics agent ("ask your audit log"). Effort S–M.**
   - *What it does:* admins ask "which tools were denied most this week?" or "token spend by tenant". The agent writes find/aggregate pipelines against read-only collections.
   - *Integration:*
     - Register the official MongoDB MCP server (local, read-only mode, read-only Atlas user) as a new transport in `get_mcp_manager`, namespaced `mongodb.*`.
     - Seed policy rules that allow only `find`, `aggregate`, `count` and schema tools, deny write tools, and enforce an allowed_values constraint on collection names.
   - *Talking points:*
     - This is a showcase for the PolicyEngine: guarding an LLM that writes queries.
     - It contrasts with text-to-SQL.
     - Evals can use execution accuracy on a small gold set.

6. **Web search / deep-research agent. Effort M.**
   - *What it does:* plan, search, read, then synthesise a cited report, with a report-generation step that saves Markdown/PDF into DocRAG so it becomes searchable.
   - *Integration:*
     - The official Brave Search MCP server (or Tavily) as a new transport.
     - DocRAG's existing hardened downloader (`DOCRAG_ALLOW_URL_FETCH`, SSRF guards) for page fetching.
     - A planner/sub-agent loop on top of `ToolLoop.run` (the README's multi-agent extension point), with policy rules for per-conversation search budgets and domain allowlists.
   - *Talking points:* the agentic loop design (planner/executor), source grounding, prompt injection from web pages (tool-output trust boundary), and cost controls.

7. **Multimodal document understanding (charts, tables, scanned pages). Effort S–M.**
   - *What it does:* sends page images to Gemini vision when Tesseract OCR confidence is low or a page holds figures or tables. It extracts structured tables or descriptions into chunks, and optionally indexes images with `gemini-embedding-2`.
   - *Integration:*
     - A new DocRAG processor step or tool, `docrag.describe_page`. DocRAG would need its own Gemini key, or the backend calls vision and passes the text back.
     - Policy rule: require approval or set a budget for vision calls.
   - *Talking points:* OCR vs VLM trade-offs and cost, plus a table-extraction eval set.

8. **Background / scheduled agents and async ingestion. Effort S–M.**
   - *What it does:* moves ingestion to a background job (fixing the synchronous-ingestion limitation) and lets users schedule recurring agent tasks, such as a daily digest of new documents or a nightly eval run.
   - *Integration:* a Mongo-backed job collection with an asyncio worker or APScheduler in the backend. Every scheduled run goes through the same ToolLoop, PolicyEngine and budgets, with approvals queued for a human.
   - *Talking points:* idempotency (the existing SHA-256 doc IDs help), retries and how human-in-the-loop works when no user is online.

**Tier 3: stretch goals (impressive, but lower ROI or higher risk)**

9. **Model router + semantic cache. Effort M.**
   - *What it does:*
     - Routes easy turns (greetings, no tools) to Flash-Lite and hard turns to Flash or Pro.
     - Uses a second `BaseLLMClient` (for example a local Ollama model) as a fallback when keys are rate-limited.
     - Adds an exact + semantic cache for repeated document Q&A, keyed by tenant + document hash + normalised query.
   - *Integration:* a `RouterLLM(BaseLLMClient)` wrapper, plus a cache in Mongo or local Redis (Redis needs Docker or Memurai on Windows).
   - *Talking points:* the cost and latency curve, cache poisoning and staleness, and tenant isolation in the cache.
   - *Caveat:* vendor savings claims are unverified, so measure them with the eval harness.

10. **GraphRAG / knowledge-graph mode. Effort L.**
    - *What it does:* builds an entity-relation graph across a tenant's documents with LightRAG (Gemini as extractor) for multi-hop, cross-document questions.
    - *Integration:* a separate DocRAG mode or a new MCP server.
    - *Caveat:* the evidence says it helps multi-hop but loses on factoid lookups and adds latency. Only worthwhile with evals to show where it wins.

11. **Voice agent (ASR/TTS or Gemini Live). Effort M–L.** A demo with impact: Gemini 3.8 Live supports async function calling, so tools could stay policy-gated. However, real-time audio over WebSockets and approval waits in a live session are tricky. Choose this only if aiming at conversational-AI roles.

12. **A2A endpoint. Effort S–M.** Expose the guarded agent as an A2A server (an Agent Card) so other agents can delegate document Q&A to it, with policy and budgets still enforced. It shows protocol fluency, but adds little user value on its own.

**Deprioritise for this project**
- Fine-tuning or distillation: few postings require it (see Q3) and it is GPU-heavy.
- Recommendation systems.
- Email/calendar automation: OAuth complexity and limited fit, though it could later be an approval-gated MCP demo.
- Standalone NER/classification: better folded into the evals or the multimodal extraction pipeline.
- Synthetic data generation: fold it into #1 as auto-generated eval questions (the Ragas testset generator) rather than a separate pipeline.

**Suggested order**
1. Bump the model (#0).
2. Then #1, #2, #3 and #4.
3. Then pick one of #5, #6 or #7.

This gives a coherent story: "a secure, observable, evaluated agent platform with measurable RAG improvements."

### Gaps
- I did not verify the exact tool names or read-only flags of the MongoDB MCP server against its current docs, or its Windows install steps.
- I did not verify that Phoenix and Langfuse versions run natively on Windows without Docker. Phoenix is a pip package (likely fine), and Langfuse self-hosting normally uses Docker.
- I did not verify the current Gemini free-tier quotas. They matter for how big the eval set can be, given the 84 rate-limit retries already logged.
- Brave or Tavily API pricing and free tiers for 2026 were not checked.
- The effort estimates are judgement, not sourced.

## Q3. What 2026 AI-engineer hiring emphasises

### Takeaway
2026 postings centre on production LLM systems: RAG, agents and evaluation, built in Python and backend stacks (FastAPI, Docker, CI/CD, cloud). Fine-tuning and classical ML are minority asks. That lines up with ranking evals, observability and RAG quality above exotic pipelines.

### Cited Findings
- **Grigorev & Kuka (March 2026), 1,000+ "AI Engineer" postings** across Berlin, Amsterdam, London, LA and NYC — [AI Shipping Blog / Alexey Grigorev](https://aishippingblog.com/p/what-1000-job-descriptions-reveal)
  - About 70% of roles are AI-first (LLM/GenAI), 95.6% are production-focused, and nearly 50% are backend-heavy.
  - RAG 35.9%, prompt engineering 29.1%, LLM integration 25.4%, agents 14.4%, fine-tuning 8.5%.
  - Python 82.5%, TypeScript 23.4%, React 14.8%, FastAPI 10.7%.
  - Docker 31.0%, CI/CD 29.3%, GCP 23.0%.
  - LangChain 18.8%, LangGraph 8.0%, vector DBs 10.8%.
  - Caveats: LLM-classified, unclear denominators, and no figures for MCP or evals.
- **May 2026 analysis of 3,449 postings:** Python (71%) and LLMs (66%) are the only table-stakes skills — [dev.to posting analysis](https://dev.to/gnana_6392e836fd500a957dc/ai-engineer-skills-companies-want-in-2026-3449-posting-analysis-5f9l)
- **Smaller samples rate agents and evals much higher:** one 390-posting analysis found 56% mention AI evaluation, 50% agents and 26% RAG. A 31-posting breakdown found agents 71% and evals 61%. The samples are small and keyword methods differ — [KDnuggets](https://kdnuggets.com/the-ai-skills-that-actually-show-up-in-job-postings-right-now); [levelup.gitconnected HN analysis](https://levelup.gitconnected.com/the-10-ai-skills-employers-actually-asked-for-in-32-924-hacker-news-job-posts-and-prompt-239a8272445d)
- **ML Engineer postings (June 2026, n=3,849):** LLMs 30.0%, AI agents 24.2%, RAG 15.4% — [dev.to ML engineer 2026](https://dev.to/gnana_6392e836fd500a957dc/ai-is-rewriting-the-machine-learning-engineer-job-in-2026-50pi)
- **Interview loops and role shape:** AI system-design rounds cover RAG, agents and evals. The typical "AI engineer" is an AI product engineer who builds prompts, RAG, agent loops, evals and guardrails — [Scaler 2026 checklist](https://www.scaler.com/topics/ai-engineer-skills-2026-checklist-hiring-teams-want/); [tonyx1998 modern AI engineer guide](https://tonyx1998.github.io/modern-ai-engineer-guide/docs/decisions/hiring-constraint)

**Sources conflict on how often evals and agents are mentioned:** 4.5% "model evaluation" in the 1,000-posting sample vs 56–61% in the smaller samples. This probably reflects keyword definitions ("model evaluation" vs "LLM evals").

### Inferences
- **The project already covers the most frequent asks:** Python, LLM integration, RAG, agents, FastAPI, React/TS and guardrails.
- **The most cost-effective additions for hiring signal:**
  - An evals pipeline in CI (evals plus CI/CD).
  - Tracing (production operations).
  - Containerisation: a `docker-compose` for backend, DocRAG and Phoenix. It is cheap and matches Docker at 31% of postings, though it is not a pipeline.
- **Measured numbers are the key interview asset:** quoting real figures ("hybrid retrieval raised context recall from X to Y on a 50-question golden set; p95 latency Z") matters more than adding many pipelines.
- **MCP and A2A:** MCP fluency is a differentiator even though the large posting study does not count it. A2A is a nice-to-have.

### Gaps
- I found no rigorous, methodology-transparent 2026 survey that counts MCP, observability or evals as named skills. The numbers come from blogs with small or LLM-classified samples.
- I found no India-specific placement or campus-hiring data, although the user is preparing for placements. Most samples are US/EU.
- Reference architectures from Google Cloud, AWS and Azure were not fetched within the tool budget, so cloud-vendor alignment is not cited.
