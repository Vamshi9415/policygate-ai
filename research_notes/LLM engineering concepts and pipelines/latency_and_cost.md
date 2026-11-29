# Latency and Cost Optimization for LLM Applications (state as of November 2026)

Research date: 2026-11-21. Provider pricing pages were fetched on that date. Prices change often (Gemini has price rises scheduled for 2026-12-01 and 2027-01-01), so re-check before quoting numbers in an interview or using them in code. Some model names below (Gemini 3.8 Flash, GPT-6.x "Sol/Terra/Luna/Astra", Claude Opus 5.5 and others) are what the live pricing pages listed on that date.

## 1. Latency metrics, and where latency comes from in agent loops

### Takeaway
LLM latency splits into **prefill** (processing the prompt, which sets TTFT) and **decode** (generating tokens one at a time, which sets TPOT/ITL). End-to-end latency is roughly TTFT + TPOT x output_tokens, summed over every LLM round trip, plus tool and retrieval time. In an agent loop the number of **sequential LLM turns** usually dominates. Report p50/p95/p99 and goodput (requests that meet the SLO), not averages.

### Cited Findings
- Inference has two phases. Prefill processes the input prompt and produces the first output token. Decode then generates the remaining tokens one at a time, reusing the KV cache. — [Etalon, arXiv 2407.07000](https://arxiv.org/pdf/2407.07000)
- **TTFT** runs from the request's arrival to its first generated token and includes **queueing time plus prefill time**. — [FairBatching, arXiv 2510.14392](https://arxiv.org/pdf/2510.14392)
- **TPOT** is total decode time divided by the number of decode tokens, so it is a request-level average. **ITL/TBT** is the gap between consecutive tokens, a per-token distribution. Papers use different conventions, so check how a benchmark defines them. — [IETF draft LLM benchmarking terminology (Aug 2026)](https://datatracker.ietf.org/doc/html/draft-gaikwad-llm-benchmarking-terminology-01); [Etalon](https://arxiv.org/pdf/2407.07000)
- **Goodput** is the number of requests per second that complete within their SLOs (TTFT, E2E). Goodput is at most throughput, because errors, timeouts and SLO violations are excluded. — [IETF draft](https://datatracker.ietf.org/doc/html/draft-gaikwad-llm-benchmarking-terminology-01)
- Where you start the clock matters. TTFT measured at a gateway includes network, auth, admission control and queue wait. Engine-level TTFT excludes all of these. — [IETF draft](https://datatracker.ietf.org/doc/html/draft-gaikwad-llm-benchmarking-terminology-01)
- Benchmarks commonly report every latency metric at P50, P90 and P99. — [InferenceBench, arXiv 2607.20468](https://arxiv.org/pdf/2607.20468) (search snippet)
- On reasoning or "thinking" models, the thinking tokens are generated in decode and billed as output. `max_output_tokens` includes them. If the limit is hit mid-reasoning, the response is "incomplete" and the thinking tokens are still billed. — [Gemini thinking docs](https://aistudio.google.com/docs/thinking)
- Project code: `backend/agent/tool_loop.py` already runs the tool calls of a single turn concurrently with `asyncio.gather(...)`, with a default cap of `MAX_TOOL_TURNS_DEFAULT = 8` turns. `backend/llm/gemini.py` calls the non-streaming `client.aio.models.generate_content` with an `asyncio.wait_for` timeout. No streaming path was found in the backend. — local code inspection

### Inferences
- Agent-loop latency model, useful for interviews: `E2E ≈ Σ_turns [queue + TTFT(prompt_len_t) + TPOT x out_tokens_t] + Σ_turns max(tool_latency within turn)`. The prompt grows every turn because history and tool results are appended, so later turns have longer prefill. That is exactly the cost prompt caching removes.
- Main sources of latency in this project:
  1. The count of sequential Gemini turns (up to 8).
  2. Thinking tokens. Gemini 2.5 Flash thinks by default.
  3. DocRAG retrieval: embedding the query, FAISS search, then cross-encoder rerank of up to 20 candidates (`retrieval.py` fetches `min(top_k*3, 20)` and reranks them). On CPU, the cross-encoder pass is usually the slowest retrieval step.
  4. OCR during ingestion.
  5. The MCP transport hop.
- Without streaming, the UI's perceived latency equals full E2E. Streaming the final answer's tokens makes perceived latency about equal to the final turn's TTFT.

### Gaps
- No measured TTFT/TPOT figures for current Gemini models were collected. Artificial Analysis publishes these, but it was not fetched in this pass.
- No project-specific latency breakdown exists. The code has no instrumentation for it (see section 5).

## 2. Provider-level levers: caching, batch, flex/priority, prices, thinking controls

### Takeaway
All three major providers now offer: (a) a prompt/prefix cache that reads at about **0.025x-0.1x** of the input price, (b) a **50% Batch** discount, (c) a cheaper **Flex** tier and a costlier **Priority/Fast** tier at about 1.8-2x, and (d) a reasoning-effort knob. The cheapest big win for a Gemini agent loop is to keep the prompt prefix stable so implicit caching hits, and to set the thinking level explicitly.

### Cited Findings

**Gemini API (paid tier, USD per 1M tokens, fetched 2026-11-21)** — [Gemini API pricing](https://aistudio.google.com/docs/pricing). Only the first ~100k of ~118k characters were read, so the embeddings pricing section was not read.

| Model | Standard in / out | Cache read (+storage/hr per 1M) | Batch & Flex in / out | Priority in / out |
|---|---|---|---|---|
| Gemini 3.8 Flash | $0.75 / $3.75 (rising to $1.50 / $7.50 from 2027-01-01) | $0.075 + $0.50/hr | $0.375 / $1.875 | $1.35 / $6.75 |
| Gemini 3.5 Flash-Lite | $0.30 / $2.50 | $0.03 + $1.00/hr | $0.15 / $1.25 | $0.54 / $4.50 |
| Gemini 3.1 Flash-Lite | $0.25 / $1.50 | $0.025 + $1.00/hr | $0.125 / $0.75 | $0.45 / $2.70 |
| Gemini 3.1 Pro Preview (≤200k prompt / >200k) | $2 / $12 and $4 / $18 | $0.20 / $0.40 + $4.50/hr | $1 / $6 and $2 / $9 | $3.60 / $21.60 |
| Gemini 2.5 Flash (**deprecated**) | $0.30 / $2.50 | $0.03 + $1.00/hr | $0.15 / $1.25 | $0.54 / $4.50 |
| Gemini 2.5 Flash-Lite | $0.10 / $0.40 | $0.01 + $1.00/hr | $0.05 / $0.20 | $0.18 / $0.72 |

- **Important for this project:** on **2026-12-01**, requests to `gemini-2.5-flash` will be routed to Gemini 3.5 Flash-Lite and billed at that model's rates. Requests to `gemini-2.5-pro` will be routed to Gemini 3.8 Flash. — [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- Gemini Batch API: 50% cost reduction. Priority is priced about 1.8x Standard. — [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- Gemini **implicit caching** is on by default for Gemini 2.5 and newer, needs no configuration, and passes savings through automatically on a hit. It comes with no guarantee of savings. Minimum prompt sizes:
  - 4,096 tokens for Gemini 3.x Flash, 3.1 Pro Preview and Gemini 4.
  - 2,048 tokens for Gemini 2.5 Flash/Pro.
  - The May 2025 launch blog's 1,024 (Flash) and 2,048 (Pro) are **outdated**.

  To maximize hits, put large common content at the beginning of the prompt and send requests with similar prefixes within a short window. Hits are reported in `usage.total_cached_tokens` (Interactions API naming). — [Gemini caching docs](https://aistudio.google.com/docs/caching); [2025 launch blog (older)](https://developers.googleblog.com/en/gemini-2-5-models-now-support-implicit-caching/)
- Gemini 4 agent loops: the previous request is cached in full only if the new request adds at least 2,050 tokens. — [Gemini caching docs](https://aistudio.google.com/docs/caching)
- Gemini **explicit caching** means creating cache objects yourself. It is not supported on Gemini 4 or in the Interactions API, has a per-hour storage fee, and guarantees the discount. Vertex AI docs give the explicit-cache discount as 90% on Gemini 2.5+ and 75% on 2.0. The pricing table's cache-read rates (for example $0.075 vs $0.75 for 3.8 Flash) also imply 90%. — [Vertex context cache overview](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-overview); [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- Gemini **thinking controls**: `thinking_level` (minimal/low/medium/high, plus xhigh on some Gemini 4 models).
  - Defaults: 3.8 Flash = medium, 3.5 Flash-Lite = minimal, 3.1 Pro = high, 2.5 Flash = on.
  - `minimal` ("near-off") is not supported on 3.8 Flash or Gemini 4.
  - Thinking tokens are billed in full as output, even though only summaries are returned. They are reported as `total_thought_tokens`.
  - The docs warn that xhigh can cause "overthinking" on simple prompts.

  — [Gemini thinking docs](https://aistudio.google.com/docs/thinking). The older `thinking_budget` integer parameter is not mentioned on the current page.

**OpenAI API (USD per 1M tokens, Standard tier, short context ≤272K, fetched 2026-11-21)** — [OpenAI API pricing](https://developers.openai.com/api/docs/pricing)
- gpt-6.2-sol: $2.00 in / $0.10 cached / $10.00 out
- gpt-6.1-terra: $1.00 / $0.05 / $5.00
- gpt-6-luna: $0.10 / $0.01 / $0.50
- gpt-6.2-astra: $8.00 / $0.40 / $40.00
- gpt-5.4-mini: $0.75 / $0.075 / $4.50
- gpt-5-nano: $0.05 / $0.005 / $0.40
- Cached input is 0.05x-0.1x of base input.
- Batch and Flex are both about 50% of Standard. Flex is not listed for GPT-6.2.
- "Fast" (the renamed priority tier) is about 2x Standard.
- Long context (>272K) costs more.

**Anthropic Claude API (USD per 1M tokens, fetched 2026-11-21)** — [Claude pricing docs](https://platform.claude.com/docs/en/about-claude/pricing)
- Opus 5.5: $4 in / $20 out. Cache hit $0.20 (0.05x).
- Sonnet 5.5: $2 / $10. Cache hit $0.10 (0.05x).
- Haiku 5.5: $0.10 / $0.50 for prompts ≤100k tokens, $0.50 / $2.50 above that.
- Fable 5.2: $8 / $40. Cache hit at 0.025x.
- Cache writes cost 1.25x base input (5-minute TTL) or 2x (1-hour TTL). Reads are 0.1x on most models. The 5-minute cache pays off after 1 read, the 1-hour cache after 2.
- Caching can be automatic (one top-level `cache_control`) or use explicit breakpoints.
- Batch is 50% off input and output and stacks with caching.
- "Fast mode" gives up to 2.5x output tokens/sec at premium prices (for example Opus 5.5 at $8 / $40) and is not available with Batch.
- `inference_geo: "us"` costs 1.1x.
- Claude 4.7+ uses a new tokenizer that produces about 30% more tokens for the same text, so per-token prices are not directly comparable across tokenizers.
- Tool definitions add a tool-use system prompt of about 286-675 tokens on every request.

### Inferences
- On every provider, a cache hit cuts the **input** cost of the reused prefix by 90-97.5% and also cuts prefill latency (TTFT). Agent loops resend the same system prompt, tool schemas and history every turn, which makes them ideal for caching. With 8 turns and a 6k-token stable prefix, roughly 7 of the 8 prefills become cache reads.
- Output tokens cost 4-8x more than input tokens on every model listed. That makes output-length control and thinking-level control the next biggest lever after caching.
- Batch/Flex fits offline jobs, not the interactive chat path. In this project that means DocRAG ingestion summaries, evaluation runs and nightly re-indexing.
- Comparing per-token prices across vendors misleads when tokenizers differ (Anthropic's +30%). Compare cost per task.

### Gaps
- The exact Gemini API (as opposed to Vertex) explicit-cache discount percentage and default TTL were not stated on the fetched page. The 90% figure is inferred from the price table and Vertex docs. Historically the default TTL was 1 hour, but that comes from older knowledge and is unverified.
- Gemini embedding model pricing was not captured (truncated page).
- OpenAI's automatic-caching minimum prefix (historically 1,024 tokens) was not re-verified for 2026.

## 3. Application-level levers

### Takeaway
In rough order of return on effort for a Gemini agent app:
1. Make the prefix cache-friendly.
2. Control thinking and output length.
3. Route easy requests to a cheaper model (a cascade).
4. Stream output.
5. Cache deterministic sub-results (embeddings, rerank scores, tool results).
6. Use semantic caching only with conservative thresholds and context-aware keys.
7. Use prompt compression for long RAG contexts.

Published savings figures are mostly "up to" numbers measured on benchmarks.

### Cited Findings
- **RouteLLM** (LMSYS, Jul 2024; *older but canonical*): learned routers between GPT-4 Turbo and Mixtral 8x7B, targeting 95% of GPT-4 quality, cut cost by **over 85% on MT-Bench, 45% on MMLU and 35% on GSM8K** compared with using GPT-4 alone. With augmented training, the matrix-factorization router sent only **14%** of MT-Bench calls to GPT-4. — [LMSYS RouteLLM blog](https://www.lmsys.org/blog/2024-07-01-routellm)
- **FrugalGPT** (Stanford, 2023; *older*): an LLM cascade (try cheap models first, escalate when confidence is low) matched the best individual LLM (GPT-4) with **up to 98%** cost reduction. That is a best case. — [arXiv 2305.05176](https://arxiv.org/abs/2305.05176), via [Portkey summary](https://portkey.ai/blog/implementing-frugalgpt-smarter-llm-usage-for-lower-costs/)
- **LLMLingua** (Microsoft, 2023; *older*): coarse-to-fine prompt compression gives "up to **20x** compression with little performance loss". The abstract gives no latency figure. — [arXiv 2310.05736](https://arxiv.org/abs/2310.05736)
- **Semantic caching evidence (mixed):**
  - A Redis-based GPT Semantic Cache paper reports **61.6-68.8%** hit rates with over 97% positive hits. — [arXiv 2411.05276](https://arxiv.org/html/2411.05276v2)
  - The MeanCache authors found GPTCache produced **54 false hits vs 3** for MeanCache, attributed to ignoring conversational context. — [arXiv 2403.02694](https://arxiv.org/pdf/2403.02694)
  - vCache argues that one global similarity threshold either misses hits or serves wrong answers. Its per-embedding thresholds with an error bound give up to 6x lower error rates. — [arXiv 2502.03771](https://arxiv.org/html/2502.03771v5)
  - Redis's vendor blog warns of very high false-positive rates in poorly configured systems and recommends exact-match caching in front of semantic matching. — [Redis blog](https://redis.io/blog/how-to-cache-semantic-search/)
  - A practitioner (opinion) piece puts realistic production hit rates at 20-45%. — [DEV Community](https://dev.to/gauravdagde/llm-semantic-caching-the-95-hit-rate-myth-and-what-production-data-actually-shows-8ga)
- Provider tool overhead: each request carries a tool-use system prompt (Claude: 286-675 tokens) plus every tool schema. Large tool catalogs inflate every turn. — [Claude pricing docs](https://platform.claude.com/docs/en/about-claude/pricing)
- Project code (local inspection):
  - The tool calls within one turn already run in parallel (`asyncio.gather` in `tool_loop.py`).
  - DocRAG has a three-layer TTL+LRU cache (download → document → retriever) in `docrag/mcp_server/services/cache.py`.
  - Retrieval reranks up to 20 FAISS candidates with a cross-encoder (`retrieval.py`).
  - `gemini.py` sets no thinking config, no `max_output_tokens` and no explicit cache.
  - The Usage object records only `prompt_token_count` and `candidates_token_count`. It does not record cached tokens or thought tokens.
  - No `asyncio.to_thread` or `run_in_executor` call was found, so the synchronous `reranker.predict(...)` may block the event loop if it is called from async code. Verify the call path.

### Inferences
Concrete improvement ideas for the Integrated AI Platform:
1. **Fix the model default before 2026-12-01.** `DEFAULT_MODEL = "gemini-2.5-flash"` will be silently rerouted to 3.5 Flash-Lite. Pin the intended model explicitly through `GEMINI_MODEL`, and add a router with Flash-Lite as the default and Flash/Pro for escalation (sketch below).
2. **Make the prefix cache-friendly.** Put the system instruction and tool declarations first, in a stable order, followed by append-only history. Never put timestamps or request IDs in the system prompt. Fold per-request context into the latest user turn. The stable prefix must exceed 4,096 tokens on Gemini 3.x for implicit caching to apply.
3. **Set `thinking_level` per route.** Use minimal or low for tool-selection turns and higher only for the final synthesis. Also set `max_output_tokens`, remembering that it includes thinking.
4. **Account accurately.** Extend `Usage` with `cached_tokens` and `thought_tokens`, then convert to dollars with a price table. Thinking tokens are billed as output, and on Gemini 2.5 they are reported separately from `candidates_token_count`. If the current code ignores them, budget checks undercount spend. In the generateContent SDK the field is `thoughts_token_count` (field name from prior knowledge, so verify it in the SDK).
5. **Stream the final answer.** Use `generate_content_stream` and SSE from FastAPI. This cuts perceived latency to roughly TTFT. Keep tool-calling turns non-streamed if that is simpler.
6. **Cache sub-results.**
   - Memoize query embeddings with an LRU keyed on (model, normalized query).
   - Cache rerank scores keyed on (query hash, chunk id).
   - Batch the cross-encoder `predict` and run it in `asyncio.to_thread`.
   - Reduce rerank candidates from 20 to about 10, or use a smaller or ONNX/INT8 cross-encoder.
7. **Semantic cache (optional).** Use it only for single-turn, tenant-scoped FAQ-style queries. Key it on (tenant, doc-set version, query embedding), put an exact-match cache in front, use a high threshold, and never apply it to tool-side-effect turns.
8. **Compress RAG context.** Send fewer, reranked chunks. Optionally use LLMLingua-2 for long documents. Cap tool-result sizes before appending them to history.
9. **Speculative/parallel execution.** Start DocRAG retrieval in parallel with the first LLM turn when the query clearly targets documents. Trade-off: the retrieval is wasted work if it turns out to be unneeded.

Sketch of the router, as the escalation logic for idea 1:
```python
model = "gemini-3.5-flash-lite"                          # cheap default
if needs_multi_step(query) or retry_after_low_confidence:
    model = "gemini-3.8-flash"                           # escalate
```

### Gaps
- No primary 2026 study on Redis LangCache specifically was found.
- No independent 2026 data on routing savings with current-generation models. The RouteLLM and FrugalGPT numbers are from the GPT-4-era (2023-24) and should be flagged as older.

## 4. Serving-level levers for self-hosting

### Takeaway
For self-hosted open models, the stack is: continuous batching plus PagedAttention (vLLM/SGLang), prefix caching, FP8 or INT4 weight quantization, and speculative decoding (EAGLE-3) for low-batch latency. Engine rankings depend on the workload. Treat vendor and blog benchmarks with caution and benchmark on your own traffic.

### Cited Findings
- Blog benchmarks (2026, not independent) report SGLang at about 16,200 tok/s on an H100 with Llama 3.1 8B, about 29% ahead of vLLM. This applies to 8B-class models on a single GPU. — [DEV Community 2026 comparison](https://dev.to/jaipalsingh/vllm-vs-sglang-vs-lmdeploy-fastest-llm-inference-engine-in-2026-5h04); [markaicode](https://markaicode.com/benchmarks/sglang-llama-31-a100-80gb-throughput-benchmark/)
- With Llama 3.3 70B at FP8 on H100, TensorRT-LLM led vLLM by 8% (1 request) up to 13% (50 concurrent requests), with SGLang in between. Spheron sells GPU compute, so it has a commercial interest. TensorRT-LLM is NVIDIA-only and reportedly harder to set up. — [Spheron blog](https://www.spheron.network/blog/llm-inference-optimization-2026/)
- **EAGLE-3** speculative decoding in SGLang (H100, Llama 3.1 8B): **+38% throughput even at batch 64**, whereas the original EAGLE reduced throughput at batch 24. Speculative decoding gains shrink as batch size grows. — [EAGLE-3, arXiv 2503.01840](https://arxiv.org/pdf/2503.01840)
- A 2026 study (vLLM 0.23, Qwen3-14B/32B) found speculative decoding speedup stayed above 1.0x through batch 64. — [arXiv 2611.10845](https://arxiv.org/pdf/2611.10845) (search snippet)
- FP8 KV-cache in vLLM: **1.49x throughput** on A100, at the cost of up to 2.4% accuracy on HumanEval-Python. — [arXiv 2407.09111](https://arxiv.org/pdf/2407.09111)
- **W8A8-FP8** weight+activation quantization is "essentially lossless" on Llama-3.1. INT4 weight-only is on par with W8A8-INT. A simple GPTQ variant beat AWQ on real-world tasks. — ["Give Me BF16 or Give Me Death?", arXiv 2411.02355](https://arxiv.org/html/2411.02355v3)
- W4A16 INT4 is about **1.35-2.12x faster than BF16 at batch 1 but gives no gain at batch 256**. At large batch, INT4 mostly saves memory. — [arXiv 2611.04380](https://arxiv.org/pdf/2611.04380) (search snippet)

### Inferences
- Interview framing:
  - Decode is memory-bandwidth-bound, so weight quantization and speculative decoding help most at low batch (latency).
  - Continuous batching and PagedAttention, which fixes KV-cache fragmentation with paged blocks, raise throughput (cost per token).
  - Prefill is compute-bound, so prefix/KV caching helps most there.
  - Distillation (training a small student on a large model's outputs) is the offline version of routing.
- For this project, self-hosting the main agent LLM is unlikely to beat Gemini Flash-Lite prices at low volume. The DocRAG cross-encoder and embedder, however, are already self-hosted, and FP16/INT8 ONNX export plus batching apply directly there.

### Gaps
- The original PagedAttention/vLLM paper's throughput claim (Kwon et al., SOSP 2023; often quoted as 2-4x over prior systems) was not verified in this pass.
- No AWQ-specific speedup number from a primary source was found.
- Engine versions as of July 2026 (SGLang 0.5.14, vLLM 0.24.0) come from a blog and were not verified against release pages.

## 5. Cost tracking, budgets and observability

### Takeaway
Treat cost as a first-class metric. Record input, cached, output and thinking tokens per call, convert them to dollars with a versioned price table, and roll the totals up per conversation, user and tenant. Gateways (LiteLLM) enforce budgets and routing. Tracing tools (Langfuse, Helicone) show where the tokens go.

### Cited Findings
- **LiteLLM proxy**: budgets can be set globally, per team, per team user, per internal user and per virtual key. A key can be scoped to a user, a team (a service account) or both. Per-key, user and team budgets are open source. Tag and per-model key budgets need Enterprise. — [LiteLLM multi-tenant docs](https://docs.litellm.ai/docs/proxy/multi_tenant_architecture); [dev.classmethod budget guide](https://dev.classmethod.jp/articles/litellm-budget/); [Compsmag review 2026](https://www.compsmag.com/reviews/litellm-review.md)
- A common pattern: LiteLLM handles routing and cost enforcement, while Langfuse handles traces and evaluation. — [ALM Toolbox blog](https://almtoolbox.com/blog/litellm-ai-gateway-cost-tracking-guardrails-budgets)
- Helicone is positioned as stronger on observability and LiteLLM as stronger on provider abstraction. Helicone integrates by changing the base URL and adding a `Helicone-Auth` header. — [TrueFoundry comparison](https://www.truefoundry.com/de/blog/helicone-vs-litellm)
- Response usage objects report cache and server-tool use separately, for example Claude's `cache_read_input_tokens`, `cache_creation_input_tokens` and `server_tool_use.web_search_requests`, so cost must be computed per category. — [Claude pricing docs](https://platform.claude.com/docs/en/about-claude/pricing)
- Project code:
  - `PolicyEngine.check_budget()` (`backend/policy/engine.py`) atomically increments per-conversation `input_tokens` and `output_tokens` in MongoDB (`increment_budget_state`). It compares `total_tokens` against `ConversationBudget.max_tokens` (default `DEFAULT_MAX_TOKENS_PER_CONVERSATION = 20_000`) and returns `BUDGET_EXCEEDED`.
  - The check runs before the loop and after each LLM call (`tool_loop.py`). Spend is persisted unconditionally, because the tokens were already spent.
  - — local code inspection

### Inferences
Gaps in the current PolicyEngine, which also make good interview talking points:
1. **Budgets are in tokens, not dollars.** A cached input token is worth about 10% of an uncached one, and an output token is worth 5-8x an input token, so a flat token ceiling misprices spend. Add `cost_usd` computed from a price table keyed by model and tier.
2. **The budget is enforced after the fact.** The check happens after the call returns, so one large call can overshoot. Add a pre-call estimate: prompt tokens from `count_tokens`, plus `max_output_tokens`, checked against the remaining budget. Cap `max_output_tokens` to whatever remains.
3. **Budgets are per conversation only.** Add per-user, per-tenant and daily/monthly windows. A user can otherwise open many conversations to get around the ceiling.
4. **Thinking and cached tokens are not tracked** (see section 3).
5. **There are no latency metrics.** Emit OpenTelemetry spans per LLM call, tool call, retrieval and rerank, with TTFT, duration and token attributes. Export them to Langfuse, or use LiteLLM as a gateway in front of Gemini to get budgets and fallbacks for free. The trade-off is one extra network hop and one more component to run.

### Gaps
- Primary Langfuse and Helicone docs on 2026 cost-tracking and caching features were not fetched. Helicone's caching feature status in 2026 is unverified.
- No quantitative data was found on gateway overhead latency.
