# LLM Tool Interfaces and Protocols: MCP, Function Calling, Structured Outputs, Streaming (as of Nov 2026)

Scope note: Researched 2026-11-21. Provider docs were fetched live. Model names below (for example `gpt-6.2-astra`, `gemini-3.6-flash`, `claude-opus-5-5`) are what the docs showed at fetch time. Older material (2024-2025) is marked **[older]**.

Project baseline, from skimming `backend/agent/tool_loop.py`, `backend/mcp/registry.py`, `backend/mcp/transport/*`, and `backend/llm/gemini.py`:
- `DEFAULT_MODEL = "gemini-2.5-flash"`. This is an older generation than the Gemini 3/4 models now in Google's docs.
- The MCP client is the **Python SDK v1** (`streamablehttp_client`, `ClientSession`). That is a pre-2026-07-28, session-based client.
- `ToolLoop` has `MAX_TOOL_TURNS_DEFAULT = 8`. It checks the budget before the first call and then on every turn. It runs parallel tool calls with `asyncio.gather(return_exceptions=True)` and returns errors to the model as `is_error=True` tool results. It retries once on an empty model turn.
- `ToolRegistry` does several things:
  - It strips "trusted" (server-controlled) params such as `tenant_id` out of the LLM-visible schema and fills them in with `bind_context()`.
  - It prefixes descriptions with `[server_name]`.
  - It has a per-server timeout (default 120 s) and a watchdog.
  - It does one reconnect and retry when a session goes stale.
- `documents/service.py` already reads `structuredContent` from MCP results.
- No grep hits for `StreamingResponse` or LLM token streaming. The chat path is request/response only.

---

## MCP: architecture, primitives, transports, auth, spec versions through 2026, ecosystem, security

### Takeaway
MCP is a JSON-RPC protocol through which a host application (via one client per server) gets tools, resources, and prompts from servers. The current stable revision is **2026-07-28**. It is a large redesign:
- The protocol core is now **stateless**: no `initialize` handshake and no `Mcp-Session-Id`.
- Server-initiated requests are replaced by **Multi Round-Trip Requests (MRTR)**.
- Roots, Sampling, Logging, and the legacy HTTP+SSE transport are deprecated.
- OAuth is hardened (RFC 9207 `iss` validation, and Client ID Metadata Documents replace DCR).

Security research shows tool poisoning works against most models and clients, so the host has to act as the trust boundary.

### Cited Findings

**Spec versions and changes**
- **2025-11-25 [older but recent]** added the following:
  - URL-mode elicitation (SEP-1036).
  - Experimental **tasks**: durable requests with polling and deferred results.
  - Decoupled request payload schemas (SEP-1319).
  - SDK tiering (SEP-1730).
  - Updated security best practices.
  - OpenID Connect Discovery support for authorization-server discovery.

  Source: [MCP 2025-11-25 changelog](https://modelcontextprotocol.io/specification/2025-11-25/changelog)
- **2026-07-28 is the current stable spec.** The release candidate was locked May 21, 2026, and the final spec shipped July 28, 2026. The blog lists the headline changes as a stateless core, MRTR, header-based routing, cacheable list results, auth hardening, a formal extensions framework, and updated Tier 1 SDKs. — [MCP blog: The 2026-07-28 Specification](https://blog.modelcontextprotocol.io/posts/2026-07-28/); [Wikipedia/AAIF summaries](https://aaif.io/blog/mcp-2026-07-28-whats-changing-and-how-to-migrate)
- **Protocol-level sessions are removed**, along with the `Mcp-Session-Id` header (SEP-2567). List endpoints no longer vary per connection. Servers that need state across calls mint explicit handles and receive them back as ordinary tool arguments. — [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- **The `initialize`/`notifications/initialized` handshake is removed** (SEP-2575).
  - Every request carries `io.modelcontextprotocol/protocolVersion` and `clientCapabilities` in `_meta`.
  - Clients SHOULD send `clientInfo` on every request, and servers SHOULD return `serverInfo` in each result.
  - A version mismatch returns `UnsupportedProtocolVersionError`.
  - Servers MUST implement the new **`server/discover`** RPC.

  Source: [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- **`subscriptions/listen` replaces the HTTP GET endpoint and `resources/subscribe`.** It is one long-lived POST-response stream, and clients opt in per notification type (`toolsListChanged`, etc.). The changelog also records these removals and changes:
  - `ping`, `logging/setLevel`, and `notifications/roots/list_changed` are removed.
  - Log level is now set per request in `_meta`.
  - SSE resumability (`Last-Event-ID`) is removed. If a stream breaks, the client MUST re-issue the request with a new ID.

  Source: [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- **MRTR (SEP-2322).** Instead of making server-to-client requests (`elicitation/create`, `sampling/createMessage`, `roots/list`), a server returns `resultType: "input_required"` with `inputRequests`. The client retries the original request with `inputResponses`. Every result now carries a required `resultType` (`"complete"` or `"input_required"`). — [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog); [blog](https://blog.modelcontextprotocol.io/posts/2026-07-28/)
- **Tasks moved to an extension.** They now live in `io.modelcontextprotocol/tasks` and use polling via `tasks/get` and the new `tasks/update`. Blocking `tasks/result` and `tasks/list` were removed (SEP-2663). — [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- **Header routing and caching.**
  - Streamable HTTP POSTs MUST include `Mcp-Method` and `Mcp-Name` headers, so gateways and WAFs can route without parsing the body (SEP-2243).
  - List and read results carry `ttlMs` and `cacheScope` (SEP-2549).
  - Servers SHOULD return tools in a deterministic order to improve LLM prompt-cache hit rates.
  - OpenTelemetry `traceparent` can travel in `_meta` (SEP-414).

  Source: [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- **Schemas.** `inputSchema` and `outputSchema` now accept any JSON Schema 2020-12 keywords, and `structuredContent` may be any JSON value (SEP-2106). The resource-not-found error code changed from -32002 to -32602. — [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- **Deprecations (SEP-2577 / SEP-2596).** Each comes with a minimum 12-month deprecation window.
  - **Roots, Sampling, and Logging** are deprecated. Suggested replacements:
    - Roots: pass paths in tool params or config.
    - Sampling: call the LLM provider API directly.
    - Logging: write to stderr or use OpenTelemetry.
  - **The HTTP+SSE transport** (deprecated since 2025-03-26) is now formally Deprecated.
  - **OAuth Dynamic Client Registration** is deprecated in favor of **Client ID Metadata Documents (CIMD)**.

  Source: [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
- **Auth hardening.**
  - Clients MUST validate a present `iss` against the recorded issuer before redeeming a code (RFC 9207, SEP-2468). This defends against mix-up attacks.
  - Clients set `application_type` during DCR (SEP-837).
  - Credentials are bound to the issuing authorization server and must not be reused across servers (SEP-2352).

  Source: [2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog); [Security Best Practices](https://modelcontextprotocol.io/specification/2026-07-28/basic/security_best_practices)
- **SDKs.** The Tier 1 SDKs (TypeScript, Python, Go, C#) speak 2026-07-28 as of release, and Rust support is in beta. The blog notes the migration cost is highest for code that depended on session IDs. — [MCP blog](https://blog.modelcontextprotocol.io/posts/2026-07-28/)
- **Ecosystem.** Google's developer blog covers the stateless update for scaling agent infrastructure. — [Google Developers Blog](https://developers.googleblog.com/scaling-ai-agent-infrastructure-with-the-mcp-stateless-updates/)
- **Provider support.**
  - Gemini's Interactions API can attach remote MCP servers through an `mcp_server` tool (`name`, `url`, optional `headers`, `allowed_tools`). It supports only Streamable HTTP, not SSE. — [Gemini function calling docs](https://aistudio.google.com/docs/function-calling)
  - OpenAI's built-in tools include remote MCP access. — [OpenAI function calling guide](https://developers.openai.com/api/docs/guides/function-calling)
  - Anthropic offers an MCP connector with `mcp_toolset` entries. — [Claude tool search docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)

**Security**
- **Tool poisoning.** This is indirect prompt injection through tool metadata (descriptions, parameters).
  - Invariant Labs disclosed it on April 6, 2025.
  - OWASP lists it as MCP03:2025 in the MCP Top 10.
  - Variants include description poisoning, **rug pulls** (definitions changed after approval), and **tool shadowing** (one server's description manipulates how another server's tool is used).

  Sources: [OWASP MCP Tool Poisoning](https://owasp.org/www-community/attacks/MCP%5FTool%5FPoisoning); [CSA research note, Jul 2026](https://labs.cloudsecurityalliance.org/wp-content/uploads/2026/07/CSA%5Fresearch%5Fnote%5Fmcp%5Ftool%5Fpoisoning%5Fai%5Fagent%5Fexfiltration%5F20260702-csa-styled.pdf); [arXiv 2603.22489](https://arxiv.org/html/2603.22489v1)
- **The MCPTox benchmark** used 45 real MCP servers and 353 tools. It found widespread vulnerability: o1-mini had a 72.8% attack success rate, and more capable models were often *more* susceptible. — [arXiv 2508.14925](https://arxiv.org/pdf/2508.14925v1) (figures are from the search summary and should be checked against the paper)
- **Cross-framework audits.** One study audited 12 agent frameworks and found no intentional tool-poisoning defense in any of them. — [Dynatrace research](https://www.dynatrace.com/research/publications/mcp-tool-poisoning-in-agentic-ai-frameworks-a-cross-framework-measurement-study/) A 2026 paper tested 7 clients (Claude Desktop, Claude Code, Cursor, Cline, Continue, Gemini CLI, Langflow) and identified weak static validation. — [arXiv 2603.21642](https://arxiv.org/html/2603.21642)
- **Confused deputy.** An MCP proxy is vulnerable when it uses a static client ID toward a third-party authorization server, allows dynamic registration, and the third party sets a consent cookie. An attacker can then obtain auth codes without the user's consent. The spec's required mitigations:
  - Per-client consent stored server-side before forwarding.
  - Exact-match `redirect_uri` checks.
  - A single-use `state` with a short TTL, set only after consent.
  - `__Host-` cookies.
  - Anti-framing headers.

  Source: [MCP Security Best Practices](https://modelcontextprotocol.io/specification/2026-07-28/basic/security_best_practices)
- **Token passthrough is forbidden.** "MCP servers MUST NOT accept any tokens that were not explicitly issued for the MCP server", which means validating the audience. — [MCP Security Best Practices](https://modelcontextprotocol.io/specification/2026-07-28/basic/security_best_practices)
- **Other spec-listed threats:**
  - SSRF through OAuth metadata URLs (block private ranges and 169.254.169.254, require HTTPS, use egress proxies).
  - **State-handle hijacking**, which is new with the stateless design. Servers MUST NOT treat possession of a handle as authentication, and SHOULD bind handles to the user as `<user_id>:<handle>`.
  - Local server compromise (show the exact command, sandbox the process).
  - `javascript:` authorization URLs.
  - Scope minimization (no `*` scopes; use step-up `WWW-Authenticate scope=` challenges).

  Source: [MCP Security Best Practices](https://modelcontextprotocol.io/specification/2026-07-28/basic/security_best_practices)

### Inferences
- **Interview framing.** MCP standardizes "N models x M tools" into "N clients + M servers". The roles are:
  - The host (your FastAPI app) owns the LLM, user consent, and policy.
  - The client is one connection per server (your transports).
  - The server exposes tools (model-controlled), resources (application-controlled data), and prompts (user-controlled templates).

  Sampling and elicitation used to be server-to-client "reverse" features, and roots told servers which directories they could touch. As of 2026-07-28, elicitation-style input goes through MRTR, and sampling and roots are deprecated.
- **Project gap: the SDK is pre-stateless.** The project's MCP client uses SDK v1 with session-based Streamable HTTP, and `registry.py` has stale-session reconnect logic. Moving to a 2026-07-28 SDK would remove the need for session recovery. Any server that keyed state on sessions (for example DocRAG) should return explicit handles bound to `tenant_id`, which fits your existing `bind_context` trusted-param mechanism well.
- **Project idea: ask humans through MRTR.** The policy engine's approval flow could use MRTR `input_required` rather than an out-of-band polling store, so a server-side "confirm destructive action" step becomes protocol-native.
- **Project idea: defend against poisoning and rug pulls.** During `discover()`:
  - Hash each tool's name, description, and schema, store the hash in MongoDB, and alert or require re-approval when it changes (rug-pull detection).
  - Scan descriptions for instruction-like text ("ignore", "before using", references to other tools).
  - Keep the `[server]` prefix, and namespace tool names to reduce shadowing.
- **Project idea: authenticate DocRAG properly.** A static bearer token on DocRAG is acceptable for a single-tenant demo. The spec path is OAuth 2.1 with audience-bound tokens. Never forward the user's upstream token to DocRAG (token passthrough).
- **Project idea: cache tool lists.** Honor `ttlMs` from tool lists, and sort tools deterministically, to keep Gemini/LLM prompt caching effective. Your `_tool_spec_cache` keyed on the tool-name set is already a version of this.

### Gaps
- No exact current server or client adoption counts were fetched (registry size, downloads). Treat any number for these as unverified.
- The OAuth 2.1 base flow details (PKCE, Protected Resource Metadata RFC 9728) were only mentioned in the security page. The full authorization spec page was not fetched.
- MCPTox numbers come from a search-result summary, not the PDF itself.

---

## Function/tool calling: Gemini vs OpenAI vs Anthropic, parallel calls, tool choice, schema design, errors and retries, tool count limits, tool search

### Takeaway
All three providers use the same loop: you declare JSON-Schema tools, the model emits structured call(s), your code executes them and returns results keyed by call ID, and the model continues. They differ in naming, strict-schema guarantees, and dynamic tool loading. Every vendor now says accuracy drops past about **10-50 tools**. OpenAI and Anthropic ship **tool search / `defer_loading`**, and Google recommends tool retrieval past roughly 20-30 tools.

### Cited Findings

**OpenAI** ([function calling guide](https://developers.openai.com/api/docs/guides/function-calling))
- **Call format.** In the Responses API, the model returns `function_call` items, and you return `function_call_output` items keyed by `call_id`. The docs state "GPT-6 Astra and GPT-6.1 Sol require the Responses API for tool calling."
- **Strict mode.** `strict: true` guarantees schema adherence, and OpenAI recommends always enabling it. It requires `additionalProperties: false` and every property listed in `required`; optional fields use a `null` union. The Responses API normalizes schemas to strict where it can, while Chat Completions defaults to non-strict.
- **`tool_choice`.** Options are `auto` (default), `required`, `none`, a specific function, or `allowed_tools`. `allowed_tools` restricts the callable subset without changing the tools list, which preserves the prompt cache.
- **`parallel_tool_calls`.** Supported on GPT-5 and later. Setting it to `false` allows at most one call.
- **Other features:**
  - Namespaces (`type: "namespace"`) group tools by system.
  - Custom tools take free text constrained by a Lark or regex grammar (LLGuidance).
  - `tool_search` with `defer_loading: true` requires gpt-5.4 or later.
  - Guidance: "Aim for fewer than 20 functions available at the start of a turn."
  - Reasoning items must be passed back alongside tool outputs.

**Gemini** ([function calling docs](https://aistudio.google.com/docs/function-calling))
- **Modes.** `auto` (default), `any` (always call a function), `none`, and `validated` (schema adherence). `allowed_tools` restricts which functions can be called. **[older API]** The `generateContent` API exposes these as `function_calling_config` modes `AUTO/ANY/NONE/VALIDATED` plus `allowed_function_names`.
- **Call patterns.** Supports parallel calls and compositional (chained) calls.
- **Thought signatures.** The SDKs handle them automatically for Gemini 3 thinking models. Hand-rolled history must preserve them.
- **Tool count.** Consider tool retrieval past roughly 20-30 tools, and keep the active set to 10-20 at most.
- **Schema support.** Only an OpenAPI subset is supported. In `any` mode, large or deeply nested schemas can return `400 INVALID_ARGUMENT`. The fixes Google suggests are to flatten objects, cut unions and optional fields, and shorten property names.
- **Multimodal function responses.** Gemini 3 and later accept image, audio, video, and document parts in function responses.
- **Stateless mode.** With `store=false`, you must resend the full history and the `tools` array on every request.

**Anthropic** ([tool search docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool); [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs))
- **Call format.** `tool_use` blocks and `stop_reason: "tool_use"` signal a call, and you reply with `tool_result` blocks. `strict: true` guarantees tool names and inputs match the schema.
- **Tool count and context cost.** Claude's tool-selection accuracy "degrades once you exceed 30–50 available tools." A typical five-server setup (GitHub, Slack, Sentry, Grafana, Splunk) uses about 55k tokens of definitions, and tool search usually cuts that by more than 85%, loading 3-5 tools.
- **Tool search mechanics:**
  - It is a server-side tool with regex and BM25 variants (`tool_search_tool_*_20251119`).
  - Up to 10,000 deferred tools per request, with 5 results per search by default.
  - Keep the 3-5 most-used tools non-deferred.
  - You can build a custom embedding-based search by returning `tool_reference` blocks.
  - Anthropic recommends tool search when you have 10 or more tools, more than 10k tokens of definitions, or 200+ tools aggregated from MCP servers.

**Benchmarks**
- **BFCL V4.** The leaderboard was last updated 2025-12-16 (`bfcl-eval==2025.12.17`). Overall accuracy is an unweighted average of sub-categories. The V4 blog weights the components as Agentic (web search, memory, format sensitivity) 40%, Multi-Turn 30%, Live 10%, Non-Live 10%, and Hallucination 10%. — [BFCL leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html); [BFCL V4 blog](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html)
- **BFCL multi-turn split.** It has about 200 human-curated trajectories of 3-10 turns, in base, long-context, missing-function, and missing-parameter subsets. — [arXiv 2602.03025](https://arxiv.org/pdf/2602.03025)

### Inferences
- **Interview framing.** "The model never executes anything. It emits a structured intent, and your code is the executor, so your code is the security boundary." Parallel calls means one assistant turn contains N calls, and you must return N results with matching IDs, in one message or in order depending on the provider. Tool-choice modes map to "may / must / must not / must use this specific one".
- **Schema design best practices** (combined from the vendor docs above):
  - Use verb_noun names with a service prefix (`docrag_search`).
  - Descriptions should state when to use the tool, when not to, and what it returns.
  - Use enums for closed sets.
  - Use flat objects.
  - Don't make the model supply values the server already knows. Your trusted-param stripping is exactly this best practice, and worth highlighting in interviews.
  - Combine tools that are always called in sequence.
  - Return concise, model-readable results.
- **Error handling.** Return errors as tool results (`is_error`) so the model can self-correct, rather than raising. The project already does this. Additional ideas:
  - Classify errors as retryable (timeout, 5xx, stale session, where you retry in code with backoff) or model-fixable (validation errors, where the message should say which argument is wrong and what is valid).
  - Add idempotency keys for write tools (local-crud) so a retry after a timeout doesn't double-write.
  - Detect repeated identical calls, which signal a loop, and stop early instead of burning all 8 turns.
- **Project idea: tool selection.** With three servers, tool count could pass 20-30. Add a pre-filter that embeds tool descriptions and picks the top-k per user turn, which is a client-side "tool search". Also use Gemini `allowed_tools` / `function_calling_config` to narrow the callable tools per policy (for example, a read-only mode) without changing the tool list.
- **Project upgrade path.** Moving from gemini-2.5-flash to Gemini 3.x requires careful thought-signature passthrough in `Message.assistant(raw=...)`. Keeping `raw` there, as the project already does, is the right design.

### Gaps
- Current BFCL leaderboard rankings and scores were not retrievable from search.
- The fetched pages did not give an independent, quantitative "accuracy vs number of tools" curve beyond the vendor thresholds above.
- Gemini automatic function calling (Python SDK) and its MCP-session-as-tool support were not covered in the fetched sections.

---

## Structured outputs: JSON mode vs schema-constrained decoding, provider implementations, libraries, reliability, quality tradeoffs

### Takeaway
There are three levels:
1. **Prompting.** The model may still produce invalid JSON.
2. **JSON mode.** The output is valid JSON but not guaranteed to match your schema.
3. **Constrained decoding.** A grammar compiled from the JSON Schema masks invalid tokens at each step, so the output is guaranteed to parse and match the schema.

All three major providers now offer constrained decoding (OpenAI strict / Structured Outputs, Gemini `responseSchema` / `validated`, Anthropic `output_config.format` + `strict` tools), each supporting a schema *subset*. Whether constraints hurt reasoning is still debated. The robust pattern is to let the model reason first, then constrain the final answer.

### Cited Findings
- **Anthropic** (Structured Outputs is stable):
  - **Two features:** JSON outputs (`output_config.format: {type: "json_schema", schema}`) and strict tool use (`strict: true`). The Python helper `messages.parse()` takes a Pydantic model and returns `parsed_output`.
  - **Supported schema features:** `enum`, `const`, `anyOf`, `allOf` (limited), `$ref`/`$defs`, common string formats, and `additionalProperties: false` (required).
  - **Unsupported:** recursive schemas, `oneOf`, `not`, numeric and length constraints, `minItems` other than 0 or 1, and regex backreferences or lookaround. These return a 400. SDK helpers move unsupported constraints into descriptions and validate locally.
  - **Latency and caching:** The first request with a new schema pays grammar-compilation latency. Compiled grammars are cached for 24 hours. Changing the format invalidates the prompt cache, and a format system prompt adds input tokens.

  Source: [Claude structured outputs docs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
- **OpenAI strict mode** requires every property to be in `required`, with `null` unions for optional fields, and `additionalProperties: false`. Custom tools support Lark or regex grammars via LLGuidance, with limited features (no lookarounds, lazy modifiers, and so on). — [OpenAI function calling guide](https://developers.openai.com/api/docs/guides/function-calling)
- **Gemini** supports only an OpenAPI schema subset, rejects large or deeply nested schemas in constrained modes (400), and offers a `validated` mode for schema adherence. — [Gemini function calling docs](https://aistudio.google.com/docs/function-calling)
- **JSONSchemaBench** (EPFL + Microsoft, ICML 2025 workshop) **[older]**:
  - It covers about 10K real-world schemas.
  - Frameworks evaluated: Guidance (llguidance), Outlines, llama.cpp, XGrammar, OpenAI, and Gemini.
  - Constrained decoding can *speed up* generation by about 50% versus unconstrained decoding.
  - The best framework supports about twice as many schemas as the worst, and the authors report Guidance performs best overall.

  Source: [arXiv 2501.10868](https://arxiv.org/html/2501.10868v3)
- vLLM integrates structured decoding via Outlines and XGrammar. — [arXiv 2510.03847](https://arxiv.org/pdf/2510.03847)
- **The quality debate:**
  - **"Let Me Speak Freely?"** (Tam et al., EMNLP 2024 Industry) **[older]** found format restrictions significantly reduce reasoning, with stricter formats hurting more, but they *improve* classification accuracy. Answering in natural language first and then converting to the format recovers performance. — [arXiv 2408.02442](https://arxiv.org/abs/2408.02442)
  - **dottxt's rebuttal, "Say What You Mean"**, argued that the prompts differed between conditions and that the paper conflated JSON mode with structured generation. On re-run, structured output did not hurt. — [dottxt blog](https://blog.dottxt.ai/say-what-you-mean.html)
  - **An independent replication** found structured output as good or better on LLaMA3-8B, but not for GPT-4o-mini. — [Dylan Castillo](https://dylancastillo.co/posts/say-what-you-mean-sometimes.html)
  - **A causal analysis** found no causal effect in 43 of 48 GPT-4o scenarios. — [arXiv 2509.21791](https://arxiv.org/pdf/2509.21791v1)
  - **A 2026 study** found that JSON, XML, LaTeX, and Markdown requirements substantially degrade reasoning on open-weight models, and that free reasoning before the structured output recovers most of the loss. — [arXiv 2604.03616](https://arxiv.org/pdf/2604.03616)
  - **"Thinking Before Constraining"** proposes a unified decode-then-constrain approach. — [arXiv 2601.07525](https://arxiv.org/html/2601.07525v1)

### Inferences
- **Interview framing: how constrained decoding works.** The JSON Schema is compiled to a grammar (CFG or finite-state machine). At each decoding step, a token mask zeroes the logits of tokens that would violate the grammar. This guarantees syntax and schema validity, but not semantic correctness: values can still be wrong or hallucinated.
- **Pitfalls:**
  - Field order matters. Put `reasoning` before `answer` fields.
  - Compile latency on new schemas.
  - Unsupported keywords silently move to descriptions in SDK helpers.
  - Refusals or `max_tokens` truncation can still produce incomplete output.
  - Validate semantically with Pydantic anyway.
- **Libraries** (from background knowledge; not fetched this session, so verify before quoting versions):
  - Instructor wraps provider SDKs with Pydantic models, validation, and re-ask retries.
  - Pydantic AI is an agent framework with typed outputs and tools.
  - Outlines, XGrammar, and llguidance are decoding-time engines for self-hosted models.
- **Project ideas:**
  - Use Gemini `responseSchema` (or `validated` mode) for internal LLM calls that feed code, such as policy classification, approval summaries, and DocRAG query rewriting. Keep the user-facing chat free-form.
  - Turn on `VALIDATED` / strict function calling so `tool_loop` receives schema-valid arguments, while keeping the policy engine's argument sanitization as defense in depth.
  - Have MCP servers declare `outputSchema` and return `structuredContent`. `documents/service.py` already reads it; the agent could render it in the UI as typed cards.

### Gaps
- No fetched source gave current head-to-head reliability numbers for provider-native structured outputs in 2026.
- Instructor and Pydantic AI docs were not fetched this session.
- Gemini's `responseSchema` page (structured output, as distinct from function calling) was not fetched directly.

---

## Streaming: SSE vs WebSockets, token streaming, streaming tool calls, partial JSON, FastAPI patterns, TTFT, cancellation, backpressure

### Takeaway
All three providers stream over **SSE** with typed events. Tool-call arguments arrive as **partial JSON deltas** that you must accumulate by index or ID before parsing and executing. For the project, the right shape is a FastAPI SSE endpoint that relays both model token deltas *and* agent-loop events (tool started, approval pending, tool result) to React. Disconnect detection should cancel the loop.

### Cited Findings
- **Anthropic:**
  - Streaming uses SSE. The event flow is `message_start`, then per-block `content_block_start` / `content_block_delta` / `content_block_stop`, then `message_delta`, then `message_stop`.
  - Delta types are `text_delta`, `input_json_delta` (`partial_json`), `thinking_delta`, and `signature_delta`.
  - `ping` events may appear anywhere. Mid-stream `error` events can occur, for example `overloaded_error` (the equivalent of HTTP 529).
  - `usage` in `message_delta` is cumulative.
  - By default the API buffers each tool-input key/value until it is complete, then emits it in chunks. Per-tool `eager_input_streaming` enables fine-grained streaming.
  - SDK accumulators (`get_final_message()`) assemble the final message.
  - Recovery: resume from partial text, but tool_use and thinking blocks cannot be partially recovered.

  Source: [Claude streaming docs](https://platform.claude.com/docs/en/build-with-claude/streaming)
- **OpenAI:** A streamed function call starts with `response.output_item.added` (name, `call_id`, empty arguments). Then `response.function_call_arguments.delta` chunks arrive, followed by `.done` with the full argument string. Accumulate by `output_index`. — [OpenAI function calling guide](https://developers.openai.com/api/docs/guides/function-calling)
- **Gemini:** Streamed tool calls arrive as `step.delta` events with partial arguments, which must be aggregated before execution. — [Gemini function calling docs](https://aistudio.google.com/docs/function-calling)
- **MCP:** Streamable HTTP no longer supports SSE resumability (`Last-Event-ID`) as of 2026-07-28, so a broken stream means re-issuing the request. Progress notifications flow on the response stream of the request they relate to. — [MCP 2026-07-28 changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)

### Inferences
These come from general engineering knowledge. No fetched source in this session benchmarks them, so treat them as standard practice rather than cited fact.

- **SSE vs WebSockets:**
  - SSE is one-way (server to client) over plain HTTP. It works through proxies and load balancers, has built-in browser `EventSource` reconnect, and is text-only. Native `EventSource` is GET-only with no custom headers, so for POST plus auth use `fetch()` with a `ReadableStream` reader or a library such as `@microsoft/fetch-event-source`.
  - WebSockets are bidirectional, which is useful when the client needs to push mid-stream (cancel, approval clicks, voice). They need sticky connections and their own auth handling.
  - For LLM chat, SSE plus a separate POST for cancel or approve is the common, simpler choice.
- **FastAPI pattern:**
  - `StreamingResponse(gen(), media_type="text/event-stream")`, with an async generator yielding `event: <type>\ndata: <json>\n\n`.
  - Send keep-alive comments (`: ping\n\n`) every 15-20 s.
  - Set headers `Cache-Control: no-cache` and `X-Accel-Buffering: no` (for nginx).
  - In the generator, check `await request.is_disconnected()`, or catch `asyncio.CancelledError`, to cancel the upstream LLM stream and the pending tool tasks.
  - `sse-starlette`'s `EventSourceResponse` handles much of this.
- **Backpressure.** An async generator yields only when the client consumes, so a slow client naturally slows the upstream read loop. Don't buffer the whole model stream into an unbounded queue. If you fan out (one producer, many consumers), use a bounded `asyncio.Queue(maxsize=N)` and drop or coalesce token deltas, never control events.
- **UX.** Time to first token (TTFT) dominates perceived latency, so stream text and show tool activity states ("Searching docs…", "Waiting for approval"). Persist the final assembled message to MongoDB at stream end, or on cancel with a `cancelled` flag, so history stays consistent.
- **Partial JSON.** Never `json.loads` a delta. Concatenate until the block or arguments are done, then parse and validate. To render progress (for example, show a tool's `query` as it streams), use a tolerant partial parser such as `partial-json-parser`, or OpenAI and Anthropic SDK helpers, but only execute on the complete parse.
- **Project ideas:**
  1. Add `llm.generate_stream()` to `BaseLLMClient` using Gemini's streaming API. Accumulate function-call parts per call, and preserve thought signatures from the raw parts.
  2. Turn `ToolLoop.run` into an async generator of typed events: `token`, `tool_call_started`, `policy_decision`, `approval_required`, `tool_result`, `budget_update`, `done`, `error`. Keep the existing non-streaming `run()` as a wrapper that drains the generator, so tests stay valid.
  3. Add a `/chat/stream` SSE endpoint, plus `POST /chat/{id}/cancel` that sets an `asyncio.Event` checked between turns and passed to `asyncio.gather` tasks.
  4. Stream approval-pending events so the UI shows the approval prompt live, instead of the request hanging until the policy timeout. This is a big UX win for the policy engine.
  5. Metering: since `usage` arrives at stream end (and is cumulative with Anthropic), call `check_budget` after each streamed turn completes, not per delta.

### Gaps
- FastAPI's current docs on SSE/StreamingResponse, and any built-in SSE helper added in 2026, were not fetched.
- No measured TTFT or backpressure benchmarks were gathered.
- Gemini's exact streaming event schema for the `generateContent` (older) API versus the Interactions API was not fully verified.
