# AI Agents and Agentic Workflows (state as of November 2026)

Source note: items marked **[training knowledge, not re-fetched]** are well-established papers whose arXiv IDs are given but whose contents were not re-checked in this session. Everything else was retrieved on 2026-11-21. Leaderboard numbers change weekly, so treat them as snapshots.

## 1. Definitions: agent vs workflow, the agent loop, ReAct, plan-and-execute, reflection, Reflexion, tree search

### Takeaway
Anthropic's distinction is still the standard one in interviews. A **workflow** sends LLMs and tools through code paths you define in advance. An **agent** lets the LLM decide its own steps and tool use, in a loop driven by feedback from the environment. All the other patterns (ReAct, plan-and-execute, reflection, tree search) are ways to structure or improve that loop.

### Cited Findings
- Workflows are "systems where LLMs and tools are orchestrated through predefined code paths." Agents are systems where LLMs "dynamically direct their own processes and tool usage, maintaining control over how they accomplish tasks." Both are called "agentic systems." — [Anthropic, Building effective agents (Dec 19, 2024; older but still canonical)](https://www.anthropic.com/engineering/building-effective-agents)
- The basic building block is the **augmented LLM**, meaning an LLM with retrieval, tools and memory, given a well-documented interface. — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- Agents are "typically just LLMs using tools based on environmental feedback in a loop." They check "ground truth" from the environment at each step and pause for human feedback at checkpoints or blockers. Use them for open-ended problems where the number of steps can't be predicted, and only where you trust the model's decisions. Autonomy brings "higher costs, and the potential for compounding errors," so test in sandboxes with guardrails. — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- Three core principles: keep the design simple, make planning steps visible, and design the agent-computer interface (ACI) carefully. "Poka-yoke your tools" means changing tool arguments so mistakes are harder to make. Example: in Anthropic's SWE-bench work, requiring absolute file paths eliminated a whole class of errors. — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- **Context engineering** is "the set of strategies for curating and maintaining the optimal set of tokens during LLM inference," aiming for the smallest set of high-signal tokens. The techniques are compaction (summarize the conversation near the context limit and continue from the summary) and sub-agents with clean context windows. — [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents). Only the introduction was verified; the compaction and sub-agent details come from secondary summaries ([agentic-ai docs](https://agentic-ai.readthedocs.io/en/latest/ContextEngineering/anthropic/)).
- **ReAct** (Yao et al., 2022) interleaves Thought → Action → Observation steps so that reasoning guides tool calls and tool results ground the reasoning. Today's native function-calling loops are its descendants. — [arXiv 2210.03629](https://arxiv.org/abs/2210.03629) [training knowledge, not re-fetched]
- **Plan-and-execute** comes in two forms. Plan-and-Solve prompting writes a plan first and then carries it out ([arXiv 2305.04091](https://arxiv.org/abs/2305.04091)). ReWOO separates planning from tool observations to save tokens ([arXiv 2305.18323](https://arxiv.org/abs/2305.18323)). [training knowledge, not re-fetched]
- **Self-critique / reflection:** Self-Refine has the same model generate, critique and refine its own output iteratively ([arXiv 2303.17651](https://arxiv.org/abs/2303.17651)). **Reflexion** (Shinn et al., 2023) has the agent write verbal reflections on failed attempts into an episodic memory that it uses on the next trial, so it learns without updating weights ([arXiv 2303.11366](https://arxiv.org/abs/2303.11366)). [training knowledge, not re-fetched]
- **Tree search:** Tree of Thoughts explores branches of reasoning with self-evaluation and backtracking ([arXiv 2305.10601](https://arxiv.org/abs/2305.10601)). LATS combines Monte Carlo tree search with ReAct, reflection and value functions ([arXiv 2310.04406](https://arxiv.org/abs/2310.04406)). [training knowledge, not re-fetched]

### Inferences
- Interview framing: "A workflow is a DAG I wrote. An agent is a while-loop where the model picks the next edge. Pick the least autonomy that solves the task."
- This project's `ToolLoop` is a ReAct-style agent loop built on native function calling: ask the model → policy-gated tool calls → results fed back → repeat until a text answer or `max_tool_turns=8`. It is an **agent** in Anthropic's sense. The `PolicyEngine` and budget checks are the "guardrails + checkpoints" Anthropic recommends.
- Reflection and tree search multiply LLM calls. They pay off mainly when a cheap, reliable verifier exists (tests, schema validation, a rubric-based judge). Without a good verifier, self-critique tends to rubber-stamp, which matches MAST's verification failures in section 3.

### Gaps
- Primary-source benchmark numbers for ReAct, Reflexion, ToT and LATS were not re-verified this session, so they are left out on purpose.
- No 2026 survey was found that gives a newer canonical taxonomy of agent architectures.

## 2. Workflow patterns: prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer

### Takeaway
There are five canonical patterns, and each trades autonomy for a specific gain. Chaining trades latency for accuracy. Routing buys separation of concerns and lets cheap and expensive models split the load. Parallelization buys speed or confidence. Orchestrator-workers handles subtasks that can't be predicted in advance. Evaluator-optimizer does iterative refinement against clear criteria. Use them before reaching for a fully autonomous agent.

### Cited Findings
- **Prompt chaining:** sequential LLM calls, each processing the previous output, with optional programmatic "gates" between steps. Use it when the task decomposes cleanly into fixed subtasks. "The main goal is to trade off latency for higher accuracy." — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- **Routing:** classify the input, then send it to a specialized prompt, tool set or model. Example: easy questions go to a small model and hard ones to a capable model. — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- **Parallelization** has two variants. *Sectioning* runs independent subtasks concurrently, e.g. a separate guardrail model screening input while the main model answers. *Voting* runs the same task several times, e.g. multiple vulnerability-review prompts. Use it for speed or for confidence from multiple perspectives. — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- **Orchestrator-workers:** a central LLM breaks down the task at runtime, delegates to workers and synthesizes the results. Use it when subtasks can't be predicted in advance, e.g. multi-file code changes. — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- **Evaluator-optimizer:** a generator and an evaluator loop on feedback. Use it with clear evaluation criteria where iteration adds measurable value. — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- On frameworks: they make setup easy but "create extra layers of abstraction that can obscure the underlying prompts and responses." Anthropic's advice is to start with the raw LLM APIs and, if you do use a framework, understand the code underneath. — [Anthropic](https://www.anthropic.com/engineering/building-effective-agents)
- Google ADK 2.0 (May 2026) formalizes the same split. It has a graph-based Workflow Runtime for deterministic flows alongside LLM-driven agents. — [Speakeasy framework comparison, Nov 9, 2026](https://www.speakeasy.com/blog/ai-agent-framework-comparison)

### Inferences
- Where each pattern could go in this project:
  - **Routing:** classify the user intent (CRUD vs docs/RAG vs library docs via context7) and expose only that MCP server's tools to Gemini. This shrinks the tool list, cuts tokens and lowers wrong-tool errors.
  - **Parallelization (sectioning):** run an input-guardrail/PII check alongside the main call.
  - **Evaluator-optimizer:** apply it to DocRAG answers by checking that each answer is grounded in the retrieved chunks.
  - **Prompt chaining with gates:** use it for structured operations like "extract fields → validate with Pydantic → write via local-crud."
- Interview heuristic: "If I can draw the flowchart, it's a workflow. If the flowchart depends on what the tools return, it's an agent."

### Gaps
- No quantitative cross-pattern comparison (accuracy or cost per pattern) was found. The guidance is qualitative.

## 3. Multi-agent systems: supervisor/hierarchical, swarm/handoffs, A2A, when it helps vs hurts

### Takeaway
Multi-agent systems help on broad, parallelizable, read-heavy tasks such as research, but they cost about 15× the tokens of a chat. They tend to fail from design and coordination problems rather than weak models. As of 2026, practitioners agree on a common pattern. Keep **writes single-threaded**. Use subagents for read-only retrieval or for clean-context review. Avoid parallel-writer swarms.

### Cited Findings
- **Anthropic Research system (Jun 13, 2025):** an orchestrator-worker setup (Claude Opus 4 lead, Sonnet 4 subagents) beat single-agent Opus 4 by **90.2%** on an internal research eval. — [Anthropic, multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
- Token cost: agents use about **4×** the tokens of chat, and multi-agent systems about **15×**. On BrowseComp, three factors explained **95%** of performance variance: token usage, number of tool calls and model choice. Token usage alone explained **80%**. — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
- Multi-agent is a poor fit for domains where all agents must share the same context, for tasks with many inter-agent dependencies, for tasks with few parallelizable steps ("most coding tasks"), and for low-value tasks. — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
- Production lessons from the same post:
  - Errors compound, so the team resumes from the point of failure using checkpoints and retries rather than restarting.
  - "Rainbow deployments" shift traffic gradually so in-flight agents aren't broken by updates.
  - Production tracing is essential.
  - A synchronous lead waiting on subagents creates bottlenecks.
  - Evals used a single LLM-as-judge prompt that scored 0.0–1.0 plus pass/fail on factual accuracy, citation accuracy, completeness, source quality and tool efficiency. The team started with about 20 queries.
  — [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
- **"Why Do Multi-Agent LLM Systems Fail?" (Cemri et al., UC Berkeley; NeurIPS 2025).** The MAST taxonomy has 14 failure modes in 3 categories, built from 1,642 annotated traces across 7 frameworks. Inter-annotator agreement was κ=0.88, and the LLM annotator reached κ=0.77. Failure rates ranged from **41% to 86.7%** across seven open-source MAS. — [arXiv 2503.13657v3](https://arxiv.org/html/2503.13657v3); [NeurIPS poster](https://neurips.cc/virtual/2025/poster/121528)
  - **System design, about 44% (summed by me):** step repetition 15.7%, unaware of termination conditions 12.4%, disobeys task spec 11.8%, loss of history 2.8%, disobeys role spec 1.5%.
  - **Inter-agent misalignment, about 32%:** reasoning-action mismatch 13.2%, task derailment 7.4%, fails to ask for clarification 6.8%, conversation reset 2.2%, ignores other agents' input 1.9%, information withholding 0.85%.
  - **Task verification, about 24%:** incorrect verification 9.1%, no or incomplete verification 8.2%, premature termination 6.2%.
  - Interventions: better role specs gave +9.4% on ChatDev, and adding a high-level objective-verification step gave **+15.6%**. Gains were inconsistent, and the authors argue that structural redesign is needed. — [arXiv 2503.13657v3](https://arxiv.org/html/2503.13657v3)
- **Cognition, "Don't Build Multi-Agents" (Jun 12, 2025):** share full context and full agent traces, because "actions carry implicit decisions." In the Flappy Bird example, subagents working from partial context make conflicting choices. — [Cognition](https://cognition.ai/blog/dont-build-multi-agents)
- **Cognition, "Multi-Agents: What's Actually Working" (Apr 22, 2026):** "multi-agent systems work best today when writes stay single-threaded."
  - What works:
    - Read-only subagents for search and code search.
    - Clean-context reviewers. Devin Review catches an average of 2 bugs per Devin PR, and about 58% of those are severe.
    - "Smart Friend" escalation to a stronger model.
    - Manager/child map-reduce, which needed heavy context engineering.
  - What doesn't work yet:
    - Parallel-writer swarms.
    - Weak primary models that can't tell when to escalate.
    - Over-prescriptive managers.
    - Unstructured agent networks, which the post calls "mostly a distraction."
  — [Cognition](https://cognition.com/blog/multi-agents-working)
- LangChain (Harrison Chase) reconciles the two views: read-heavy tasks parallelize well, while write-heavy, context-shared tasks don't. — [LangChain blog](https://blog.langchain.com/how-and-when-to-build-multi-agent-systems)
- **Topologies in frameworks:**
  - Supervisor/hierarchical: LangGraph supervisor; Mastra LLM-routed supervisor agents.
  - Handoffs/swarm: OpenAI Agents SDK has handoffs as a first-class primitive.
  - Microsoft Agent Framework provides sequential, concurrent, handoff and group workflows.
  - CrewAI uses role-based crews, but its hierarchical delegation is described as "unreliable."
  — [Speakeasy, Nov 2026](https://www.speakeasy.com/blog/ai-agent-framework-comparison)
- **A2A (Agent2Agent) protocol:**
  - Google contributed it to the Linux Foundation in June 2025. — [Google Developers Blog](https://developers.googleblog.com/en/google-cloud-donates-a2a-to-linux-foundation/)
  - **v1.0**, the first stable spec, shipped in March 2026. It added multi-protocol bindings, version negotiation, multi-tenancy and **signed Agent Cards**. An Agent Card is a published description of an agent's capabilities and endpoint, used for discovery and delegation.
  - A2A joined the Agentic AI Foundation (AAIF, under the Linux Foundation) on Aug 17, 2026. — [AAIF blog](https://aaif.io/blog/a2a-joins-aaif?hsLang=en)
  - It had 150+ supporting organizations at its one-year mark (Apr 9, 2026). — [Linux Foundation](https://linuxfoundation.org/press/a2a-protocol-surpasses-150-organizations-lands-in-major-cloud-platforms-and-sees-enterprise-production-use-in-first-year)
  - Framework support: Microsoft Agent Framework supports A2A, and PydanticAI supports it via `fasta2a`. — [Speakeasy](https://www.speakeasy.com/blog/ai-agent-framework-comparison)

### Inferences
- Interview soundbite: "MCP connects an agent to tools and data. A2A connects agents to other agents as opaque peers. MCP is vertical, A2A is horizontal."
- For this platform, a single agent is the right default. The tasks (CRUD, doc Q&A, library docs) share context and involve writes. Two additions are justified:
  - A **read-only DocRAG research subagent** that returns a condensed summary.
  - A **clean-context reviewer/verifier** before destructive local-crud writes.
- MAST's two biggest modes, step repetition and unaware of termination, also apply to single agents. They argue for loop-detection and explicit stop criteria in `ToolLoop` (see section 6).

### Gaps
- No per-system breakdown of the 41–86.7% failure rates was available in the fetched text.
- No independent replication of Anthropic's 90.2% figure was found.
- The A2A Agent Card field-level schema was not retrieved.

## 4. Framework landscape (Nov 2026)

### Takeaway
The market has converged on a common feature set: tool calling, MCP support, human-in-the-loop, tracing and some form of durability. Frameworks now differ mainly in **control model**, **language and ecosystem**, and **durability story**:

| Framework | Best fit |
|---|---|
| LangGraph | Explicit stateful graphs with checkpointing |
| Pydantic AI | Typed Python with many durable-engine integrations |
| OpenAI Agents SDK | Minimal API, handoffs, tracing |
| Google ADK | Gemini and multi-language, with a deterministic workflow runtime |
| Microsoft Agent Framework | .NET/Azure; successor to AutoGen and Semantic Kernel |
| Claude Agent SDK | The Claude Code loop, packaged |
| CrewAI | Fast role-based multi-agent prototypes |

### Cited Findings
All points in this section come from [Speakeasy, "Choosing an agent framework in 2026" (Nov 9, 2026)](https://www.speakeasy.com/blog/ai-agent-framework-comparison) unless another source is named.
- **LangGraph:**
  - Versions: LangChain/LangGraph 1.0 shipped Oct 2025; current release is v1.2.21.
  - Model: `StateGraph` with typed state, nodes, conditional edges and cycles, plus a Functional API (`@entrypoint`/`@task`).
  - Pros: checkpointers (Postgres, Redis), `interrupt()` + `Command(resume=...)` for human-in-the-loop, time-travel debugging, LangSmith tracing.
  - Cons: steep learning curve, verbose code, deep stack traces, and no durable checkpoints on serverless without an external database.
- **OpenAI Agents SDK:**
  - Version: v0.24.0, still below 1.0; TypeScript port available.
  - Model: `Agent` + `Runner`, with handoffs as a first-class primitive.
  - Pros: tracing on by default, minimal code, sandbox agents (since Apr 2026), sessions, human-in-the-loop, and durability via Temporal, Dapr, Restate or DBOS.
  - Cons: hosted tools are OpenAI-only, no graph orchestration, no native checkpointing, and dashboard tracing is unavailable under ZDR.
- **Google ADK:**
  - Versions: 2.0 shipped May 2026; Python v2.14.1. Languages: Python, TypeScript, Java, Go, Kotlin.
  - Model: LLM agents plus a graph Workflow Runtime.
  - Pros: Dev UI, eval tools, YAML config, tool confirmation for human-in-the-loop, Cloud Trace, MCP support.
  - Cons: large API surface; managed services assume Google Cloud. This is the closest match to this project's Gemini stack.
- **Claude Agent SDK** (formerly Claude Code SDK; Python v0.2.181):
  - Model: the Claude Code loop exposed through `query()` and `ClaudeSDKClient`.
  - Pros: built-in file, shell and web tools, permissions and hooks, `canUseTool` approval callback, auto-compaction, spend and turn caps, session persistence via `SessionStore`, and Managed Agents (beta).
  - Cons: Claude-only, no graph primitive, and each session runs a CLI subprocess.
- **CrewAI:**
  - Model: role/goal/backstory agents, tasks and event-driven Flows; 60k+ GitHub stars; MCP via `mcps`.
  - Pros: fastest path to a multi-agent prototype.
  - Cons: black-box abstractions, unreliable hierarchical delegation, no built-in token budget.
- **Pydantic AI:**
  - Versions: v2.0 stable June 2026; current v2.68.0.
  - Pros: typed outputs, dependency injection, per-run usage limits, nine durable engines (incl. Temporal, DBOS, Restate), OpenTelemetry/Logfire throughout, A2A via `fasta2a`.
  - Cons: smaller ecosystem; no handoff or role primitives.
- **Microsoft Agent Framework:**
  - Versions: 1.0 GA April 2026; Python 1.26.0. Successor to AutoGen and Semantic Kernel.
  - Model: graph workflows (sequential, concurrent, handoff, group).
  - Pros: Durable Extension (checkpoint and recovery), human-in-the-loop, time-travel, OpenTelemetry, MCP + A2A.
  - Cons: no TypeScript; Azure-leaning quickstarts.
  - The article says AutoGen is archived.
- **Others:**
  - Mastra (TypeScript, 1.0 Jan 2026): note the June 2026 npm supply-chain incident affecting `@mastra/*`.
  - Strands Agents (AWS; repo now `harness-sdk`).
- The search snippet reports that all seven major frameworks are MIT or Apache 2.0 licensed. The fetched Speakeasy text instead notes Mastra's split Apache/Enterprise licensing. — [Speakeasy](https://www.speakeasy.com/blog/ai-agent-framework-comparison)

### Inferences
- **AutoGen/AG2:** the community fork AG2 continues separately from Microsoft's archived AutoGen. This was not verified this session.
- **LlamaIndex agents:** these exist as Workflows/AgentWorkflow, but no Nov 2026 status was retrieved.
- Interview answer to "why did you build your own loop?" The project's hand-rolled loop of about 370 lines has explicit policy ports, which matches Anthropic's advice to start with raw APIs. The honest tradeoffs are:
  - You give up built-in checkpointing/resume, tracing and evals.
  - Your own code is the full source of truth, with no hidden prompts.
  - The `PolicyEngine` Protocol keeps the design framework-agnostic.
- If adopting a framework is ever justified, the lowest-friction options for Gemini + FastAPI are Google ADK (native Gemini, tool confirmation) or Pydantic AI (typed, durable engines, OpenTelemetry). LangGraph fits if the team wants graph-level `interrupt()` with persistent checkpoints.

### Gaps
- No version or status data from this session for AG2 or LlamaIndex agents.
- Framework claims come largely from one comparison article; versions should be checked against PyPI before quoting.

## 5. Production concerns: durability, HITL, retries/idempotency, observability, benchmarks, reliability

### Takeaway
Production agents need three things a plain loop lacks:
- **Durable state** so a run can pause for approval and resume after a crash.
- **Idempotent side effects**, because durability does not provide them.
- **Standardized tracing**, via the OpenTelemetry GenAI conventions, which are still marked "Development."

On benchmarks, SWE-bench Verified is close to saturated, at roughly 95–97% for top models in late 2026. Single-run accuracy also overstates reliability: success across k repeated trials (pass^k) drops sharply.

### Cited Findings
**Durable execution and human-in-the-loop**
- Temporal runs LLM and tool calls as Activities whose results are recorded in workflow history. A run can resume after a crash or after multi-day waits for human approval, which arrives through Signals. — [Temporal docs, Durable AI](https://docs.temporal.io/ai); [Temporal multi-agent blog](https://temporal.io/blog/durable-flexible-multi-agent-systems)
- Temporal's LangGraph plugin (Jul 2026) runs LangGraph nodes as Activities. — [Temporal blog](https://temporal.io/blog/temporal-langgraph-plugin-durable-execution); [Temporal + Pydantic AI](https://temporal.io/blog/build-durable-ai-agents-pydantic-ai-and-temporal); [DBOS](https://dbos.dev/blog/durable-execution-crashproof-ai-agents); [Inngest durable agents](https://www.inngest.com/docs/learn/durable-agents)
- Several sources agree that durable execution doesn't make side effects idempotent; that remains your job. LangGraph's `interrupt` waits indefinitely, so approvals need timeouts. — [HackerNoon comparison](https://hackernoon.com/durable-execution-for-ai-agents-langgraph-dbos-inngest-and-temporal-compared); [DEV, control-flow patterns 2026](https://dev.to/kunal_d6a8fea2309e1571ee7/ai-agent-control-flow-patterns-2026-retries-hitl-checkpoints-4lfg). These are vendor and blog sources; only search snippets were read.
- Human-in-the-loop primitives across frameworks:
  - LangGraph: `interrupt()`/`Command(resume)`
  - Claude Agent SDK: `canUseTool`
  - Google ADK: tool confirmation
  - OpenAI Agents SDK and Microsoft Agent Framework: built-in human-in-the-loop
  — [Speakeasy](https://www.speakeasy.com/blog/ai-agent-framework-comparison)

**Observability**
- The OpenTelemetry GenAI agent-span conventions define `create_agent`, `invoke_agent {gen_ai.agent.name}` and `execute_tool {tool_name}` spans. Their status is **Development**, and existing instrumentations "SHOULD NOT change" the convention version they emit by default until the conventions are stable. — [OpenTelemetry spec, GenAI agent spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/); [Honeycomb agent docs](https://docs.honeycomb.io/send-data/use-cases/agents.md)
- Datadog ingests OpenTelemetry GenAI semconv 1.37+. The opt-in setting `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` emits the latest conventions. — [Datadog](https://docs.datadoghq.com/llm_observability/instrument/otel_instrumentation.md)
- Tools: LangSmith is LangGraph's native tracer. Pydantic AI uses Logfire/OpenTelemetry, and Microsoft Agent Framework has built-in OpenTelemetry. — [Speakeasy](https://www.speakeasy.com/blog/ai-agent-framework-comparison). Langfuse and Arize Phoenix are OpenTelemetry-compatible open-source LLM tracing tools. — [Langfuse framework comparison](https://langfuse.com/blog/2025-03-19-ai-agent-comparison); [Arize](https://arize.com/ai-agents/agent-frameworks/). Their 2026 feature details were not fetched.

**Benchmarks and reliability**
- **SWE-bench Verified (late 2026)** sources conflict:
  - llm-stats/llmboard (Nov 18, 2026): Claude Fable 5 about 95%, Claude Mythos Preview 93.9%, Fireworks Ember-1 92.2%; top open model Beam 1.0 at 81.6%.
  - Vals.ai (Sep 1, 2026): Claude Opus 5 + mini-SWE-agent 97.0%, DeepSeek V4 Pro 96.4%.
  - The harnesses differ, so the figures aren't directly comparable. For reference, Opus 4.5 scored 80.9% in early 2026.
  — [llm-stats](https://llm-stats.com/benchmarks/swe-bench-verified); [llmboard](https://www.llmboard.ai/benchmarks/swe-bench-verified-581); [Vals.ai](https://www.vals.ai/benchmarks/swebench); [DEV, Mar 2026](https://dev.to/rahulxsingh/swe-bench-scores-and-leaderboard-explained-2026-54of)
- Benchmark validity concerns: SWE-ABS reports that adversarially strengthening the tests exposes inflated success rates ([arXiv 2603.00520](https://arxiv.org/pdf/2603.00520)), and UTBoost finds insufficient tests on SWE-bench ([arXiv 2506.09289](https://arxiv.org/pdf/2506.09289)). The 2026 paper "What does an LLM-agent leaderboard rank actually compare?" questions rankings that mix harness and model ([arXiv 2609.07785](https://arxiv.org/pdf/2609.07785)). Only search snippets were read for these.
- **τ-bench (Yao et al., 2024):** a tool-agent-user benchmark for retail and airline domains. It defines **pass^k** as the probability that all k i.i.d. trials succeed. GPT-4o function-calling on retail fell from **61.2% (k=1) to under 25% (k=8)**, and airline scored about 35%. This is older data, but the metric is the key interview concept. — [arXiv 2406.12045](https://arxiv.org/pdf/2406.12045)
- A 2026 follow-up on τ²-bench: for LOGIGEN-32B on retail, pass^k fell from 81.6% at k=1 to 56.1% at k=4, a "capability-consistency gap." — [arXiv 2603.00540](https://arxiv.org/pdf/2603.00540). Princeton HAL tracks consistency on τ-bench. — [HAL reliability](https://hal.cs.princeton.edu/reliability/benchmark/taubench_airline/dimension/consistency/)
- **METR time horizons:**
  - The 50% time horizon is the human-expert task length at which an agent succeeds half the time.
  - The original trend (Mar 2025) doubled about every 7 months. Under TH1.1 (Jan 2026, 228 tasks), the post-2023 doubling time is **131 days** and about **89 days for 2024 onward**.
  - Data points: Claude Opus 4.5 at about 320 min (CI 170–729); GPT-5 at about 2h17m.
  - The page was last updated Sep 8, 2026 and is no longer actively updated. The latest models added were Claude Mythos Preview, GPT-5.4 and Gemini 3.1 Pro (Apr–May 2026). Measurements above 16h are unreliable.
  — [METR TH1.1](https://metr.org/blog/2026-01-29-time-horizon-1-1/); [METR time horizons](https://metr.org/time-horizons/)
- **GAIA** (general-assistant questions needing tools and browsing; [arXiv 2311.12983](https://arxiv.org/abs/2311.12983)) and **WebArena** (realistic self-hosted websites; [arXiv 2307.13854](https://arxiv.org/abs/2307.13854); original best GPT-4 agent about 14% vs humans about 78%) are the standard general and web-agent benchmarks. [training knowledge, not re-fetched; 2026 leaderboard values not retrieved]

### Inferences
- Interview point: "pass@k measures whether the model *can* do it; pass^k measures whether it *will*, every time. Production cares about pass^k." The math: an agent with 90% per-step reliability succeeds on a 10-step task about 0.9^10 ≈ 35% of the time if errors are independent. That is why checkpoints, verification and short loops matter.
- SWE-bench Verified is near saturation and contaminated by harness differences, so it no longer separates frontier models well. Cite it with the harness named, and point to newer or harder benchmarks and pass^k-style consistency metrics.

### Gaps
- Current (Nov 2026) GAIA, WebArena and τ²-bench leaderboard figures were not retrieved.
- No independent industry-wide "agent production success rate" statistic was found.
- OpenTelemetry span status and error-recording rules were not retrieved.

## 6. Connection to the Integrated AI Platform: concrete improvement ideas

### Takeaway
The architecture is already sound by 2026 standards. It has a ReAct-style loop, policy-gated tool calls, an argument-rewriting policy, tenant-context binding outside the model's view, per-turn budgets, approvals that time out to a denial, and errors fed back as tool results. The biggest gaps relative to production practice are **non-durable approval waits**, **no idempotency for side-effectful tools**, **no standardized tracing or evals**, and **no loop/repetition detection**.

### Cited Findings
- Code observations from `backend/agent/tool_loop.py`:
  - `ToolLoop.run()` loops up to `MAX_TOOL_TURNS_DEFAULT = 8`. It checks the budget before the first call and after every LLM call, and retries once on an empty model response.
  - It runs all tool calls of a turn concurrently via `asyncio.gather(..., return_exceptions=True)`.
  - Each call is resolved to a canonical tool name before policy, so aliases can't bypass rules.
  - `PolicyEngine.evaluate()` owns the entire human-approval wait and only returns allowed or denied.
  - When `MAX_TOOL_TURNS` is hit, the loop returns `final_text=None`.
  — local file `D:\0_placements\Integrated-AI-Platform\backend\agent\tool_loop.py`
- `backend/policy/approvals.py`: `ApprovalManager.wait_for_resolution` waits on an in-process `asyncio.Event` with a poll interval (default 2s) until an `expires_at` timeout. — local file `D:\0_placements\Integrated-AI-Platform\backend\policy\approvals.py`
- Industry patterns these map to:
  - Durable interrupt/resume for approvals: [Temporal](https://docs.temporal.io/ai); LangGraph `interrupt()` per [Speakeasy](https://www.speakeasy.com/blog/ai-agent-framework-comparison)
  - Resume from failure point with checkpoints: [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)
  - Step repetition and termination failures: [MAST](https://arxiv.org/html/2503.13657v3)
  - pass^k evaluation: [τ-bench](https://arxiv.org/pdf/2406.12045)
  - OpenTelemetry agent spans: [OpenTelemetry](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/)

### Inferences
These are improvement ideas, ordered roughly by value per effort:

1. **Durable human-in-the-loop (interrupt/resume).** Today the approval wait holds an asyncio task, and usually the HTTP request, open in process. A restart or a second worker loses it.
   - Persist loop state to MongoDB at the approval point: messages, pending `ToolCall`, turn index.
   - Return `stop_reason=PENDING_APPROVAL` to the UI.
   - Resume the loop when the admin approves or rejects. This is the LangGraph `interrupt()` / Temporal Signal pattern.
   - It also scales horizontally, since there's no in-process Event, and suits slow human approvers.
2. **Idempotency keys for mutating MCP tools.** Derive a key from `conversation_id + tool_call.id` (plus argument hash), store the result in Mongo, and return the cached result on retry or resume. Without this, durable resume or client retries can repeat writes in local-crud.
3. **Classify tools by side effect.**
   - Mark tools read-only or mutating, e.g. from the MCP tool annotation `readOnlyHint`/`destructiveHint` [training knowledge, not re-fetched], or from registry config.
   - Run read-only calls concurrently. Serialize mutating calls, or require at most one per turn, following Cognition's "writes stay single-threaded" ([Cognition](https://cognition.com/blog/multi-agents-working)).
   - Today `asyncio.gather` can fire several writes, and several approval requests, at once.
4. **Loop and repetition detection.** MAST's top failure mode is step repetition (15.7%), and "unaware of termination" is 12.4%.
   - Detect identical `(tool, args)` calls repeated N times in a conversation and inject a corrective message or stop.
   - On hitting `MAX_TOOL_TURNS`, make one final tool-less LLM call so the model summarizes progress, instead of returning `final_text=None`.
5. **OpenTelemetry GenAI tracing.**
   - Wrap `Agent.chat` as `invoke_agent`, each `llm.generate` as a `chat {model}` span (tokens from `Usage`), and each `_execute_one` as `execute_tool {name}`, with policy decision and approval latency as attributes.
   - Export to Langfuse or Arize Phoenix (both self-hostable).
   - The MongoDB audit log stays the compliance record; traces are for debugging.
6. **Evals harness with pass^k.**
   - Build 20–50 scripted tasks across CRUD, DocRAG and context7, the same size Anthropic started with ([Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)).
   - Run each k=4–8 times against Gemini and report pass^1 vs pass^k.
   - Grade with deterministic checks (DB state after CRUD) plus an LLM-as-judge rubric for DocRAG answers (grounding, citation accuracy).
   - Run it in CI to catch prompt or tool-description regressions.
7. **Routing to shrink the tool surface.** Use a cheap intent classifier (e.g. Gemini Flash) to offer only the relevant MCP server's tools per turn. This is the routing pattern, and it reduces tokens and wrong-tool calls. `_current_tool_specs()` already caches the specs, so filtering by intent is a small change.
8. **Poka-yoke the tool descriptions.** Audit the MCP tool schemas: unambiguous names, enums instead of free strings, required absolute IDs, examples in descriptions ([Anthropic](https://www.anthropic.com/engineering/building-effective-agents)). The existing argument-rewrite policy, e.g. forcing paths under `/sandbox/`, is already a poka-yoke at the policy layer and a good interview talking point.
9. **Context management.** For long chats, add compaction: summarize older turns when tokens near a threshold, and truncate or summarize large tool results before feeding them back ([Anthropic context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)). Budget exhaustion currently just stops the conversation.
10. **Optional multi-agent additions, kept narrow.**
    - (a) A read-only DocRAG research subagent with a clean context that returns a condensed answer.
    - (b) A clean-context verifier before high-risk writes, the evaluator-optimizer pattern MAST says gives the largest measured gain (+15.6% from a verification step).
    - Avoid a general multi-agent "crew": it costs about 15× the tokens, and the tasks share context.
11. **Interview framing for the project.** "It's an agent, not a workflow: Gemini picks tools in a ReAct-style loop. The safety comes from deterministic code around the loop: a policy engine with canonical tool resolution, argument rewriting, tenant binding the model can't see, approvals that fail closed on timeout, and per-conversation budgets checked on every LLM call. Next steps are durable interrupt/resume, idempotent writes, OpenTelemetry tracing and pass^k evals."

### Gaps
- I skimmed only `tool_loop.py` and the signatures in `agent.py`, `agent_manager.py`, `policy/engine.py` and `approvals.py`. I did not check whether approvals already persist enough state in Mongo to resume after a restart, or whether `chat_store.py` checkpoints mid-loop. Verify both before implementing ideas 1 and 2.
- Whether Gemini's function-calling API exposes per-call IDs that are stable across retries, which idea 2 depends on, was not checked.
