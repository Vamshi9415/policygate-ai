# Context and Memory in LLM Systems (state as of November 2026)

Scope: tokenization, context windows, context engineering, memory systems, with connections to the Integrated AI Platform (FastAPI + Gemini agent/tool loop + policy engine + MongoDB chat store + DocRAG MCP).

How to read this file:
- Each "Cited Findings" bullet comes from a page fetched or searched during this session (2026-11-21).
- "Inferences" are my reasoning. Where an inference relies on textbook background knowledge rather than a source fetched this session (for example RoPE or KV-cache formulas), it is marked **[background]**. That material is pre-mid-2026 general knowledge, and the report writer should treat it as such.
- Project observations come from reading code at `D:\0_placements\Integrated-AI-Platform\backend\agent\*.py` and `backend\llm\gemini.py`, cited as file:line.

### Project baseline (what the code does today)
- `Agent.chat()` builds `pending_history = self._messages + [Message.user(user_input)]` and sends the whole history to the tool loop on every turn (`backend/agent/agent.py:187-196`). There is no truncation, windowing, or summarization step anywhere in `agent/` or `llm/`.
- `ToolLoop.run()` appends every assistant turn and every tool result to `messages` in full (`backend/agent/tool_loop.py:164-243`). Tool output passes through `_stringify_result` with no size cap. Only exception messages are cut to 300 chars (`tool_loop.py:~318`).
- The tool loop is capped at `MAX_TOOL_TURNS_DEFAULT = 8` (`tool_loop.py:27`). The policy engine enforces a per-conversation token budget from per-call `usage` (`backend/policy/engine.py:294+`, `check_budget`).
- Usage is read from Gemini `usage_metadata.prompt_token_count` and `candidates_token_count` (`backend/llm/gemini.py:443-444`). `cached_content_token_count` is not read.
- System messages are concatenated into Gemini's `system_instruction` (`gemini.py:360-372`). Tools are sent on every call, with automatic function calling disabled (`gemini.py:251-255`).
- The default model is `gemini-2.5-flash` (`gemini.py:19`, `.env.example:10-13`). **This model is deprecated (see Q2).**
- MongoDB (`agent/chat_store.py`) stores the full transcript, and `AgentManager` rehydrates an Agent from it (`agent_manager.py:107,138`). The transcript is the only memory, and there is no cross-conversation (long-term) memory.

---

## Q1. Tokenization: BPE, WordPiece, SentencePiece/Unigram, tiktoken; why counts differ; effects on cost, arithmetic, and spelling; token counting APIs

### Takeaway
Tokenizers turn text into subword IDs. The algorithm (BPE, WordPiece, or Unigram), the vocabulary, and the training corpus decide how many tokens a given text costs. Cost, context capacity, and some failure modes all scale with that count. Text in Indic scripts often costs several times more than English, and token counts can change between versions of the same vendor's model.

### Cited Findings
**Algorithms**
- Subword tokenization sits between word-level and character-level. Common words stay whole, and rare words break into pieces (e.g. `annoyingly` → `annoying` + `ly`). This avoids the huge vocabularies of word-level tokenization and the very long sequences of character-level tokenization. — [Hugging Face, Tokenization algorithms](https://huggingface.co/docs/transformers/tokenizer_summary)
- **BPE** starts from single characters and repeatedly merges the most frequent adjacent pair until it reaches a target vocabulary size. Final vocab = base characters + number of merges. Original GPT used 40,478 (478 base + 40,000 merges). Llama, Gemma, and Qwen2 use BPE. — [HF](https://huggingface.co/docs/transformers/tokenizer_summary)
- **Byte-level BPE** uses the 256 byte values as its base vocabulary, so any string can be encoded without `<unk>`. GPT-2's vocab is 50,257 (256 bytes + 50,000 merges + end-of-text). — [HF](https://huggingface.co/docs/transformers/tokenizer_summary)
- **WordPiece** (BERT, DistilBERT, Electra) also merges bottom-up, but scores each pair by `freq(ab) / (freq(a)·freq(b))`, which is a likelihood or informativeness criterion rather than raw frequency. — [HF](https://huggingface.co/docs/transformers/tokenizer_summary)
- **Unigram** (T5, BigBird, Pegasus) works in the opposite direction. It starts from a large candidate set and prunes the 10-20% of tokens whose removal hurts likelihood least, while keeping the base characters. It is probabilistic: it can segment a word several ways, picks the most probable segmentation, and can sample alternatives during training. — [HF](https://huggingface.co/docs/transformers/tokenizer_summary)
- **SentencePiece** is a library that runs BPE or Unigram on the raw character or byte stream. It does not assume whitespace-separated words, which matters for Chinese and Japanese. It encodes the space as `▁`. — [HF](https://huggingface.co/docs/transformers/tokenizer_summary)

**Why counts differ across models and versions**
- Anthropic's current docs say 1M tokens is about 555k words or 2.5M Unicode characters on the current tokenizer, introduced with Claude Opus 4.7. Models before it fit about 750k words in 1M tokens, so the same text costs roughly 35% more tokens on the newer tokenizer. — [Claude models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Rule of thumb from the same page: 200k tokens is about 150k words. — [Claude models overview](https://platform.claude.com/docs/en/about-claude/models/overview)

**Indian languages ("token tax")**
- Fertility means tokens per word, where 1.0 is ideal. Multilingual tokenizers built mainly for English can reach a fertility of about 10.5 on Indic languages. The worst reported case is the Llama-4 tokenizer on Oriya. — [IndicSuperTokenizer, arXiv 2511.03237](https://arxiv.org/html/2511.03237v1)
- A 100-word Hindi paragraph took 345 tokens with a Hindi-specific tokenizer and 785 with GPT-2's tokenizer, about 2.3x more. — [HindiLLM, arXiv 2412.20357](https://arxiv.org/pdf/2412.20357)
- In a text-to-SQL benchmark, Telugu and Tamil questions needed several times more tokens than English, while Hinglish (romanized) needed only about 1.35x. Fertility alone did not explain Llama's Hindi accuracy gap, which points to pretraining exposure as a separate factor. — [IndicDBBench, arXiv 2604.13686](https://arxiv.org/pdf/2604.13686)
- Fertility across low-resource languages ranged from 4.1 (Pashto) to 19.9 (Tibetan) in IndicGenBench, so far fewer in-context examples fit for high-fertility languages. — [IndicGenBench, arXiv 2404.16816](https://arxiv.org/pdf/2404.16816)
- Indic-specific tokenizers such as BharatGen's PARAM-1 report lower fertility than Llama and Qwen for Hindi, Bengali, Tamil, and Gujarati. — [PARAM-1, arXiv 2507.13390](https://arxiv.org/pdf/2507.13390)

**Token counting in practice**
- The Claude Models API returns `max_input_tokens` and `max_tokens` per model, so limits can be read programmatically. — [Claude models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Gemini responses report `cachedContentTokenCount` in usage metadata for implicit and explicit caching. — [Vertex AI context cache overview](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-overview)

### Inferences
- **[background]** tiktoken is OpenAI's fast BPE library. `cl100k_base` (~100k vocab) served GPT-3.5/4, and `o200k_base` (~200k vocab) served GPT-4o and later. A larger vocabulary generally lowers token counts for non-English text. Gemini exposes `models.countTokens` (`client.models.count_tokens` in the google-genai SDK), and Anthropic exposes `/v1/messages/count_tokens`. I did not re-verify these endpoints this session, so confirm them against current docs before quoting.
- **[background]** Arithmetic: BPE splits numbers inconsistently. For example, "1234" may be one token while "12345" becomes "123" + "45", so digit alignment differs across operands and carrying gets harder. Several model families now split digits individually or in groups of three, right-to-left, to fix this. Spelling and character counting ("how many r's in strawberry") are hard because the model sees subword IDs, not letters. The fix is a tool (code execution) or explicit character-level spelling.
- For interviews, the central point is that cost = tokens × price, and tokens depend on language, script, tokenizer version, and formatting. JSON, whitespace, and code all inflate counts. Budget estimates should come from the provider's own counter, not a chars/4 heuristic, especially for Indic text.
- **Project idea:** the policy engine's token budget relies only on post-hoc `usage` (`gemini.py:443`). Add a pre-flight count (`count_tokens`) before each call. This lets it (a) refuse or compact before going over budget instead of after the tokens are spent, and (b) report per-language cost in the UI. Also record `cached_content_token_count` so budget accounting can tell cheap cached tokens from full-price ones.
- **Project idea:** if the platform targets Indian users, add an eval that measures tokens per query for Hindi, Telugu, and Tamil compared with English on the chosen Gemini model, then set budgets per language.

### Gaps
- I did not fetch current Gemini 3.x or OpenAI tokenizer fertility numbers for Indic languages. I found no source this session giving Gemini-specific Indic token ratios.
- I did not verify the tiktoken encoding names or current OpenAI GPT-5.x tokenizer details this session.

---

## Q2. Context windows: current sizes, how long context works, lost in the middle, context rot, NIAH vs RULER, effective vs advertised, KV cache

### Takeaway
By late 2026, roughly 1M-token windows are standard at the frontier: Claude 5.x, Gemini 3.5+/4, and reportedly GPT-5.5/5.6. Llama 4 Scout advertises 10M. Benchmarks keep showing that the effective context, the length at which a model stays reliable, is much shorter than the advertised one. Accuracy also falls with length and with position (the middle is weakest), even on simple tasks.

### Cited Findings
**Current sizes (Nov 2026)**
- **Claude:** Fable 5.2, Opus 5.5, Sonnet 5.5, and Haiku 5.5 all have a 1M-token context and 128K max output. Batch API output can reach 300k with a beta header. Opus 4.5, Sonnet 4.5, and Haiku 4.5 remain at 200K. Pricing: Opus 5.5 is $4/$20 per MTok, Sonnet 5.5 is $2/$10, and Haiku 5.5 starts at $0.10/$0.50. Cache reads cost 10% of base input in general (5% on Opus 5.5 and Sonnet 5.5, 2.5% on Fable). — [Claude models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- **Gemini:** Gemini 4 lists a 1M-token window and "64K / 1M tokens" max output. Gemini 3.5 Flash-Lite lists 1,048,576 input and 65,536 output tokens. Current stable models include `gemini-3.8-flash`, `gemini-3.6-flash`, and `gemini-3.5-flash-lite`. — [Google AI Studio models](https://aistudio.google.com/docs/models); [Gemini 3.5 Flash-Lite](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite)
- **`gemini-2.5-flash` (this project's default) is deprecated.** It can no longer be selected in AI Studio, and API access is limited to existing users. From December 1, 2026, requests to it are automatically routed to `gemini-3.5-flash-lite`. `gemini-2.5-pro` is also deprecated. — [Google AI Studio models](https://aistudio.google.com/docs/models)
- **GPT-5 family (secondary sources, not verified against OpenAI docs):** the original GPT-5 had 400K total (272K input + 128K output). GPT-5.5 and GPT-5.6 are reported at about 1M–1.05M with 128K output. — [elvex comparison](https://elvex.ai/blog/context-length-comparison-ai-models-2026); [upsolve](https://upsolve.ai/blog/context-window)
- **Llama 4 Scout:** 10M tokens advertised, the largest among major models, though the real window depends on the host. Sources conflict on whether Gemini 3 Pro also reaches 10M. Most say 1M. — [elvex](https://elvex.ai/blog/context-length-comparison-ai-models-2026); [Gate.AI](https://gate.ai/blog/longest-context-window-llms-in-2026-how-many-tokens-can-gpt-claude-gemini-and-llama-handle)

**Position and length effects**
- **Lost in the Middle** (Liu et al., TACL 2023 / arXiv July 2023): on multi-document QA and key-value retrieval, accuracy is highest when the relevant information is at the beginning or end of the context. It drops significantly when that information is in the middle, even for explicitly long-context models. — [arXiv 2307.03172](https://arxiv.org/abs/2307.03172) *(older, 2023-era models; the pattern is still widely cited)*
- **Context Rot** (Chroma, July 2025): 18 models were tested (Claude Opus 4 and Sonnet 4, GPT-4.1, Gemini 2.5 Pro, Qwen3). All became less reliable as input length grew, even on simple tasks. A single distractor already hurt performance, and four hurt it more. Accuracy fell faster when the needle and question were less similar. All models did *better* on shuffled haystacks than on coherent ones. On LongMemEval, focused prompts (~300 tokens) beat full prompts (~113k tokens) for every model. — [Chroma Context Rot](https://www.trychroma.com/research/context-rot)
- Anthropic describes context rot as a gradient rather than a cliff. Because each of n tokens attends to every other, there are n² pairwise relationships, so context acts as a finite "attention budget". — [Anthropic, Effective context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (Sep 2025)

**Benchmarks: NIAH vs RULER**
- **RULER** (NVIDIA, COLM 2024) extends needle-in-a-haystack with multi-needle and multi-key retrieval, multi-hop tracing, and aggregation, across 13 tasks and 17 models. Models were near-perfect on vanilla NIAH but dropped sharply with length. Only half of the models claiming 32K or more held satisfactory performance at 32K. — [arXiv 2404.06654](https://arxiv.org/abs/2404.06654) *(2024 models; frontier numbers have since improved, but the advertised-vs-effective gap is the lasting lesson)*
- LongMemEval is used both as a long-context test and as a memory benchmark (see Q4). — [Chroma](https://www.trychroma.com/research/context-rot); [Zep paper](https://arxiv.org/html/2501.13956v1)

### Inferences
- **[background] How long context is achieved:**
  - *RoPE* (rotary position embeddings) encodes position by rotating query and key vectors, so attention depends on relative distance. Context is extended by rescaling the rotation frequencies: Position Interpolation, NTK-aware scaling, YaRN, and LongRoPE, followed by brief fine-tuning on long sequences.
  - *Attention variants* reduce cost. FlashAttention computes exact attention in a memory-efficient way. Sliding-window or local attention mixed with global layers (Gemma, Mistral, Llama 4's interleaved "iRoPE"/NoPE layers) cuts work for most layers. GQA/MQA (grouped or multi-query attention) shares K/V heads to shrink the KV cache. MLA (DeepSeek's latent attention) compresses K/V into a latent vector. Ring attention and context parallelism shard long sequences across GPUs.
  - *KV cache* stores the keys and values of past tokens so decoding does not recompute them. Its size is about 2 (K and V) × layers × kv_heads × head_dim × seq_len × bytes per element. It grows linearly with context, so memory, not compute, often limits long-context serving. It is also why prefill (reading the prompt) dominates cost for agents and why prompt caching (reusing a stored KV prefix) is so cheap.
- **Interview framing:** advertised window ≠ effective window. Quote RULER (half the models failed at 32K despite claiming more) and Chroma (focused 300 tokens beat full 113k). The practical rule is to treat the window as a budget to minimize, not a bucket to fill.
- **Project, urgent:** `DEFAULT_MODEL = "gemini-2.5-flash"` (`backend/llm/gemini.py:19`) will silently switch to `gemini-3.5-flash-lite` on Dec 1, 2026. Pin an explicit current model (for example `gemini-3.6-flash` or `gemini-3.5-flash-lite`), update `.env.example`, and re-run the agent scenario tests (`backend/agent/test/test_agent_scenarios.py`). Tool-calling behaviour and token counts may change.
- **Project:** because the full history is resent every turn (`agent.py:187`), prompt tokens grow roughly quadratically over a conversation: turn k resends turns 1..k. Long DocRAG sessions will hit the policy budget early and fall into the context-rot zone well before the 1M limit.

### Gaps
- I did not fetch official OpenAI model docs. GPT-5.x figures come from secondary blogs and should be verified.
- I found no 2026 RULER, NoLiMa, or MRCR leaderboard numbers for current frontier models (Claude 5.x, Gemini 3.x/4, GPT-5.5) this session, so current effective-context figures are unknown here.
- I did not verify Llama 4 architecture details (iRoPE) against a primary source this session.

---

## Q3. Context engineering: definition, techniques, key writings

### Takeaway
Context engineering is the discipline of choosing, at every agent step, the smallest set of high-signal tokens to put in the window. That set includes instructions, tools, retrieved data, history, and memory. Prompt engineering covers only the wording of instructions. The standard toolbox is write, select, compress, and isolate, together with keeping the prompt cache-friendly.

### Cited Findings
**Definitions**
- Anthropic (Sep 29, 2025): prompt engineering means writing and organizing instructions. Context engineering means curating everything that occupies the window at inference and repeating that choice at every step. The goal is "the smallest possible set of high-signal tokens." — [Anthropic engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- Karpathy (quoted by LangChain): context engineering is the "delicate art and science of filling the context window with just the right information for the next step". The LLM is the CPU and the context window is the RAM, so context engineering plays the role of the OS. — [LangChain, Context engineering for agents](https://www.langchain.com/blog/context-engineering-for-agents) (Jul 2, 2025)

**Techniques: LangChain's four strategies** — [LangChain](https://www.langchain.com/blog/context-engineering-for-agents)
- **Write:** keep context outside the window, in scratchpads or state fields and in long-term memories.
- **Select:** pull in only what is relevant: memories, tool descriptions retrieved by RAG (papers report about 3x better tool-selection accuracy), and code search combining grep, knowledge graphs, and reranking.
- **Compress:** summarize (Claude Code auto-compacts at 95% of the window) or trim (heuristically drop old messages).
- **Isolate:** give sub-agents separate windows, keep token-heavy objects in sandboxes, and hide state fields from the LLM. Anthropic reported that multi-agent systems use up to 15x more tokens than chat.
- **Failure modes (Drew Breunig, via LangChain):** *poisoning* (a hallucination persists in context), *distraction* (an oversized context drowns out what the model learned in training), *confusion* (superfluous context skews the answer), and *clash* (contradictory context).

**Techniques: Anthropic** — [Anthropic engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- **Compaction:** summarize near the limit and restart from the summary. Keep decisions, open bugs, and implementation details, and drop redundant tool output. Tune for recall first, then for precision.
- **Tool-result clearing:** the lightest form of compaction. It removes old raw tool outputs that are deep in the history.
- **Structured note-taking:** the agent writes persistent notes (NOTES.md, a to-do list) outside the window. In the Pokémon example these notes tracked progress over 1,234 steps.
- **Sub-agents:** each explores in a clean window and returns a condensed summary of about 1,000-2,000 tokens to the lead agent.
- **Just-in-time retrieval:** hold lightweight references (paths, queries, links) and load content through tools only when needed. The hybrid pattern loads key files such as CLAUDE.md up front and fetches the rest on demand.

**Techniques: Manus (Jul 18, 2025)** — [Manus blog](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- The KV-cache hit rate is "the single most important metric for a production-stage AI agent". The input:output ratio is about 100:1. On Claude Sonnet (2025 pricing), cached input cost $0.30/MTok versus $3/MTok uncached, 10x cheaper. To keep the cache warm: a stable prefix (no second-precision timestamps at the top), append-only context, and deterministic serialization (stable JSON key order).
- **Mask, don't remove tools:** changing the tool list mid-task breaks the cache and confuses the model when earlier steps reference missing tools. Instead, constrain actions through logit masking, with tool-name prefixes (`browser_`, `shell_`) to make that easy.
- **File system as context:** use files as unlimited external memory and keep compression *reversible*. Drop a page's body but keep its URL, or drop a document but keep its path.
- **Recitation:** tasks average about 50 tool calls, so a rewritten `todo.md` keeps the goal at the end of the context, countering lost-in-the-middle.
- **Keep errors in:** failed actions and stack traces in context help the model avoid repeating mistakes.
- **Avoid few-shot ruts:** add controlled variation so the model does not copy its own repetitive action pattern.

**Caching economics (current)**
- Claude cache reads cost 10% of base input (5% on Opus 5.5 and Sonnet 5.5). — [Claude models overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- Gemini implicit caching is on by default for Gemini 2.5 and newer and gives a 90% discount on cached tokens. Gemini 3.5/3.6/3.7 Flash have a 4,096-token minimum for implicit caching. — [Vertex AI context cache](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-overview); [Google Developers blog](https://developers.googleblog.com/en/gemini-2-5-models-now-support-implicit-caching/)
- One developer forum report says implicit-cache discounts stopped being billed on `gemini-3.1-flash-lite` from about June 30, 2026, while usage metadata still showed cached tokens. This is unconfirmed and comes from a single user. — [Google AI forum](https://discuss.ai.google.dev/t/gemini-3-1-flash-lite-implicit-cache-stopped-applying-cost-savings-june-30-2026/173779)

### Inferences
- **Ordering rule of thumb** (synthesized from the cache and position findings above): stable content goes first (system prompt, tool definitions, long-lived docs), which maximizes prefix-cache hits and uses the strong "beginning" position. Volatile content goes last (current task, recitation of the plan, the latest tool result), which uses the strong "end" position. Keep the middle lean.
- **Project improvements, in priority order:**
  1. **Tool-result trimming and clearing.** Cap stringified tool output in `ToolLoop._execute_one` (`tool_loop.py:~325`), for example at N tokens, keeping the head, the tail, and a pointer. Once a turn finishes, replace DocRAG chunks older than the last K tool turns with a stub such as `"[cleared: docrag.search(q='...') → 5 chunks, ids=...]"`. This is reversible compression in the Manus sense, because the model can call the tool again.
  2. **Compaction.** When the pre-flight token count goes past a threshold (for example 60-70% of the policy budget, or a fixed number like 50k tokens to stay below the context-rot zone), summarize older turns into a single `system`/`user` summary message. Persist both the raw transcript and the summary in Mongo, with the raw copy kept for audit (the policy audit log needs full fidelity) and the compacted view sent to the LLM. Keep the "view sent to the model" separate from the "record of truth". The codebase already separates history ownership (`Agent`) from loop execution (`ToolLoop`), so a `ContextBuilder` between them fits naturally.
  3. **Cache-friendliness.** Keep `system_instruction` and the tool list byte-identical across turns. Never inject per-request timestamps or user context into the system prompt (pass `context` to tools via `bind_context`, as is already done in `tool_loop.py:274`, which is good). Sort tool declarations deterministically in `_build_tool`. Prompts must exceed the 4,096-token minimum to get implicit caching on Gemini 3.x Flash. Log `cached_content_token_count` and show the hit rate in the budgets UI.
  4. **Policy-driven tool masking.** Rather than removing tools the policy engine blocks, which changes the tool list and breaks the cache, keep the full list and return a policy-denied tool result. This is what the engine effectively does today, and it is worth stating as a deliberate design choice in interviews.
  5. **Isolation.** For heavy document research, run a DocRAG "research sub-agent" with its own `ToolLoop` and message list. It returns a 1-2k-token summary with citations to the main conversation, so raw chunks never enter the main history.
  6. **Just-in-time retrieval.** Have DocRAG return chunk IDs and titles first, with a `docrag.read(chunk_id)` tool for full text, so that the model decides what to load.
  7. **Recitation.** For multi-step tasks, keep a plan or todo state that is re-appended near the end of the context each turn.
- **Pitfalls:** summarization drift and loss of details (keep IDs, numbers, and decisions verbatim). Compaction that drops policy-relevant facts (for example an approval already granted). Clearing tool results the model still needs. Breaking the cache with dynamic system prompts. Context poisoning from a hallucinated summary, so summaries should never overwrite the audit record.

### Gaps
- I did not fetch OpenAI's or Google's own context-engineering guidance, or later 2026 writings (for example any Anthropic follow-ups on context editing or the memory tool). The 2025 posts above are still the canonical references, but newer guidance may exist.
- No quantitative study compared compaction strategies (summary vs. trimming vs. clearing) on agent success rates in the sources fetched.

---

## Q4. Memory systems: short vs long term; episodic/semantic/procedural; buffers, vector, and KG memory; Mem0, Letta/MemGPT, Zep, LangGraph; provider memory; write/retrieve/forget; privacy

### Takeaway
"Memory" is context engineering across time. Short-term memory is the current thread's history, managed by trimming and summarization. Long-term memory is information extracted and stored outside the model (vectors, documents, knowledge graphs) and selectively retrieved into future contexts. The systems differ mainly in how memories are *written* (extraction and consolidation), *structured* (flat facts vs. temporal graph vs. self-edited blocks), and *forgotten*.

### Cited Findings
- **MemGPT** (Packer et al., UC Berkeley, Oct 2023): "virtual context management" modeled on an OS memory hierarchy. It pages data between fast (in-context) and slow (external) tiers and uses interrupts to manage control flow. It was evaluated on documents larger than the window and on multi-session chat. — [arXiv 2310.08560](https://arxiv.org/abs/2310.08560) *(2023 paper)*
- **Letta** (MemGPT's successor platform): agents carry labeled **memory blocks** (for example `human` and `persona`) in context, plus archival and shared memory. The Letta V1 SDK is being deprecated in favor of the Letta Agent SDK, which adds **MemFS**, a git-tracked memory filesystem that supports agent "dreaming" (offline consolidation). — [Letta docs](https://docs.letta.com/concepts/memgpt)
- **Mem0** (Apr 2025 paper): dynamically extracts, consolidates, and retrieves salient facts from conversations, with a graph-memory variant for relationships. On LOCOMO it reports a 26% relative improvement in LLM-as-judge score over OpenAI's memory, 91% lower p95 latency, and more than 90% token savings compared with full-context. The graph variant adds about 2% overall. These are vendor-reported. — [arXiv 2504.19413](https://arxiv.org/abs/2504.19413)
- **Zep / Graphiti** (Jan 2025): memory built on a *temporally aware* knowledge graph. It scored 94.8% on DMR against MemGPT's 93.4%. On LongMemEval it reports up to 18.5% higher accuracy and about 90% lower latency than full-context baselines (blog table: about 71.2% vs 60.2% with GPT-4o). These are vendor-reported, without independent replication found. — [Zep paper arXiv 2501.13956](https://arxiv.org/html/2501.13956v1); [Zep blog](https://blog.getzep.com/state-of-the-art-agent-memory/)
- **LangGraph:** short-term memory is thread-scoped *checkpointing* of agent state across steps. Long-term memory persists across sessions as small files or profiles, or as larger collections retrieved by embedding. LangMem provides memory-management abstractions. — [LangChain](https://www.langchain.com/blog/context-engineering-for-agents)
- **Agentic note-taking as memory:** Anthropic frames structured note-taking (persistent NOTES.md and to-do files) as "agentic memory". — [Anthropic engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- **Why memory beats full context:** on LongMemEval, a focused ~300-token context beat a ~113k-token full history for every model tested. — [Chroma](https://www.trychroma.com/research/context-rot)

### Inferences
- **[background] Taxonomy (CoALA-style, widely used in interviews):**
  - *Working/short-term* is the current context window and thread state.
  - *Episodic* covers past events and interactions ("last week the user asked about invoice X").
  - *Semantic* covers distilled facts and preferences ("user prefers Hindi; works in finance").
  - *Procedural* covers how to do things: system prompts, skills, learned rules, few-shot examples. Agents can update it by editing their own instructions.
- **[background] Patterns:**
  - *Conversation buffer* keeps the full history, as this project does today.
  - *Window buffer* keeps the last k turns.
  - *Summary buffer* keeps a running summary plus the last k turns verbatim.
  - *Vector memory* embeds facts or episodes and retrieves the top-k by similarity, sometimes weighted by recency and importance, as in Generative Agents' recency × importance × relevance score.
  - *KG memory* stores entities and relations with validity intervals, which handles updates like "moved from Pune to Hyderabad" better than flat vectors. That is Zep's temporal angle.
- **[background] Write path:** extract candidate memories with an LLM after each turn, or asynchronously and in batches, which keeps latency off the hot path. Compare each candidate with existing memories, then ADD, UPDATE, DELETE, or ignore (the Mem0-style operation set; I could not verify the exact op names from the abstract this session). Store provenance (conversation_id, timestamp, source message).
- **[background] Retrieve path:** run a hybrid of semantic, keyword, and graph search, filtered by user or tenant. Inject a small, labelled "Known about user" block near the start, or retrieve just in time through a `memory.search` tool.
- **[background] Forget path:** TTLs and decay, contradiction-driven invalidation (mark old facts as superseded instead of deleting them, if an audit trail is needed), user-initiated deletion ("forget that"), and consolidation and dedup jobs.
- **[background] Provider memory features:** ChatGPT has saved memories plus chat-history reference. Claude apps have memory, and the API offers a client-side memory tool and context editing. Gemini apps have saved info and personal context. I did not verify their current 2026 status this session.
- **Privacy and safety pitfalls:**
  - PII and sensitive attributes get stored without consent.
  - Cross-user leakage can happen if memory is not strictly scoped by owner or tenant.
  - Prompt injection can be *persisted* into memory, where it poisons every future session.
  - Users need deletion rights, which is a GDPR and India DPDP Act 2023 consideration, and memories copied into vector indexes and backups complicate deletion.
  - Stale or incorrect memories get asserted with confidence.
  - Users find opaque memory "creepy", so show users what is stored.
- **Project mapping and ideas:**
  - *Short-term:* today the Mongo transcript doubles as the memory, sent in full. Add a summary-buffer view (a running summary in the transcript document plus the last k turns). `chat_store.py` already round-trips messages, so add `summary` and `summary_upto_index` fields.
  - *Long-term:* add a `memories` Mongo collection keyed by `owner` (the code already scopes conversations by owner in `agent_manager.get(..., owner=owner)`), with an embedding index (MongoDB Atlas Vector Search, or reuse the DocRAG vector store). Expose `memory.search` and `memory.save` as MCP tools so that **memory writes pass through the policy engine**. Rules can then block saving PII, require approval for sensitive memories, and every write is logged in the audit log. This is a strong interview story: governed memory.
  - *Forgetting:* add a UI page listing stored memories with delete, TTL fields, and cascade deletion when a conversation is deleted.
  - *Procedural:* store admin-approved "playbooks" (tool-usage rules) that are injected into the stable system prompt, which also keeps it cache-friendly.
  - *Evaluation:* build a small LOCOMO/LongMemEval-style test set (multi-session facts, updates, temporal questions) in `backend/agent/test/` to compare full history, summary buffer, and retrieved memory on accuracy and tokens.

### Gaps
- I could not fetch Mem0's full paper text, so the exact update-operation names and graph mechanics are unverified here. Its benchmark numbers are vendor-reported, and competing vendors (Zep, Letta) have publicly disputed memory-benchmark methodology. I did not fetch those disputes this session.
- I did not verify the current status (Nov 2026) of ChatGPT, Claude, or Gemini consumer memory features or the Claude API memory tool.
- I found no independent 2026 head-to-head benchmark of Mem0, Zep, Letta, and LangMem.
- LangGraph/LangMem API specifics (store namespaces, background memory managers) were not fetched.
