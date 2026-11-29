# Retrieval Stack for LLM Applications (state as of November 2026)

Scope: RAG architectures, embeddings, vector databases, chunking, reranking, and fine-tuning vs RAG. Each section covers what the concept is, how it works, current tools and numbers, common pitfalls, and how it applies to the user's DocRAG MCP server.

Source-quality note: the primary papers (arXiv/ACL) and vendor docs are reliable. Most "2026 leaderboard" and "vector DB comparison" pages are third-party or vendor blogs and disagree with each other on numbers; this is flagged inline. Foundational papers from 2020–2024 are marked [older, still canonical].

**What DocRAG currently does (from reading the code, Nov 2026):**
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` ("fast") and `BAAI/bge-small-en-v1.5` ("accurate"), both with `normalize_embeddings=True`. Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`. — `D:\0_placements\Integrated-AI-Platform\docrag\mcp_server\core\config.py` (lines 134–138), `core\models.py`
- Chunking: LangChain `RecursiveCharacterTextSplitter` with per-type sizes measured in characters (`length_function=len`): pdf/docx/html 1500/300 overlap, pptx 800/150, xlsx/csv 1200/200. Sizes are scaled 1.5x for documents over 100k chars and halved (minimum 400) for documents under 5k. Each chunk gets an importance score and a content-type label. — `docrag\mcp_server\services\chunking.py`
- Retrieval: FAISS dense-only `similarity_search(query, k=min(top_k*3, 20))`, then an optional cross-encoder rerank down to top_k, then a "diversity filter". Indexes are saved per document key as `index.faiss` plus JSON metadata. — `docrag\mcp_server\services\retrieval.py`
- There is no BM25/lexical retrieval, no query rewriting, and no retrieval evaluation harness. The test file `docrag\tests\test_retrieval.py` covers unit behaviour, not recall metrics.

---

## 1. RAG: naive vs advanced vs modular; hybrid search, query rewriting, HyDE, multi-query, GraphRAG, agentic RAG, contextual retrieval; evaluation

### Takeaway
In 2026, a production RAG baseline is no longer "embed, top-k, stuff the prompt". The standard stack is:
- hybrid retrieval (BM25 + dense, fused with RRF);
- chunk contextualization;
- a wide candidate pool (around 100–150) reranked down to about 10–20;
- an eval harness that measures recall@k, MRR and nDCG.

Agentic and graph variants sit on top of this stack for multi-hop or global questions. Anthropic's measurements show these pieces stack: 35% → 49% → 67% fewer retrieval failures.

### Cited Findings
**Definitions and taxonomy**
- RAG was introduced as combining a parametric seq2seq model with a non-parametric dense index (Wikipedia via DPR), and it improved open-domain QA. [older, canonical] — [Lewis et al. 2020](https://arxiv.org/abs/2005.11401)
- The standard taxonomy is **Naive RAG** (index → retrieve → generate), **Advanced RAG** (adds pre-retrieval steps such as query rewriting/expansion and post-retrieval steps such as reranking and context compression) and **Modular RAG** (swappable modules such as search, memory, routing, predict and fusion, plus iterative, recursive or adaptive flows). [older, canonical] — [Gao et al., RAG survey 2023](https://arxiv.org/abs/2312.10997)

**Query-side techniques**
- **HyDE**: an LLM writes a hypothetical answer document, and that document is embedded instead of the query. It improves zero-shot dense retrieval without relevance labels. Pitfall: it adds one LLM call of latency and can hallucinate domain terms. [older] — [Gao et al. 2022, HyDE](https://arxiv.org/abs/2212.10496)

**Hybrid search and fusion**
- **Reciprocal Rank Fusion (RRF)**: score(d) = Σ 1/(k + rank_i(d)) with k=60. It fuses ranked lists without score normalization and is the default fusion method in most hybrid engines. [older, canonical] — [Cormack et al., SIGIR 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- MongoDB Atlas has native hybrid search in GA. `$rankFusion` (RRF) requires clusters on 8.0+. For `$scoreFusion`, one page says 8.2+ and another says 8.3, so the sources conflict. `$rerank` is in public preview on 8.3. Constraints: all sub-pipelines must run on the same collection, and pagination is not supported. — [MongoDB GA announcement](https://www.mongodb.com/products/updates/now-ga-hybrid-search-with-rankfusion-and-scorefusion/); [MongoDB hybrid search docs](https://www.mongodb.com/docs/vector-search/hybrid-search/hybrid-search-overview/)

**Contextual Retrieval (Anthropic)**
- How it works: an LLM (Claude 3 Haiku) prepends 50–100 tokens of document-level context to each chunk before the chunk is both embedded and BM25-indexed. — [Anthropic, Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- Results (top-20 retrieval failure rate, baseline 5.7%):

  | Setup | Failure rate | Reduction |
  |---|---|---|
  | Contextual embeddings | 3.7% | −35% |
  | + contextual BM25 | 2.9% | −49% |
  | + reranking (Cohere) | 1.9% | −67% |

  — [Anthropic](https://www.anthropic.com/news/contextual-retrieval)
- Other parameters from the same post:
  - Reranking started from the top 150 candidates and kept the top 20.
  - Of top-k values 5, 10 and 20, passing 20 chunks performed best.
  - One-time cost was $1.02 per million document tokens with prompt caching.
  - Gemini Text-004 and Voyage were the best embedding models tested.
  - Knowledge bases under about 200k tokens (about 500 pages) can skip RAG and go straight into the prompt with caching.

  — [Anthropic](https://www.anthropic.com/news/contextual-retrieval)

**GraphRAG and agentic RAG**
- **GraphRAG (Microsoft)**: an LLM extracts an entity/relation graph, the graph is split into communities (Leiden), and the LLM writes community summaries. "Global" questions are answered map-reduce style over those summaries. It beat naive RAG on comprehensiveness and diversity for global sensemaking questions over corpora of about 1M tokens. Indexing cost is high because the corpus needs many LLM calls. [2024] — [Edge et al. 2024](https://arxiv.org/abs/2404.16130)
- **Agentic / self-reflective RAG**: Self-RAG trains the model to emit reflection tokens that decide when to retrieve and to critique passages. CRAG adds a retrieval evaluator that triggers corrective actions, such as web search, when retrieved documents are judged poor. [older] — [Self-RAG](https://arxiv.org/abs/2310.11511); [CRAG](https://arxiv.org/abs/2401.15884)

**Pitfalls and evaluation**
- **"Lost in the middle"**: LLM accuracy drops when the relevant passage sits mid-context instead of at the start or end. Order chunks so the best ones come first, and don't over-stuff the context. [older] — [Liu et al. 2023](https://arxiv.org/abs/2307.03172)
- **Retrieval benchmarks**: BEIR is the standard zero-shot IR benchmark (18 datasets, nDCG@10). It showed that BM25 is a strong out-of-domain baseline that many dense models failed to beat at the time. This is the main motivation for hybrid search. [older] — [Thakur et al., BEIR](https://arxiv.org/abs/2104.08663)
- **Metrics in use**: recent chunking work reports nDCG@5 as the primary metric, with Hit@5 and MRR alongside it, and uses an LLM judge for graded relevance (0–2). — [Shaukat et al. 2026](https://arxiv.org/html/2603.06976)

### Inferences
- Metric definitions for interviews (standard IR):
  - recall@k = share of the relevant items that appear in the top k.
  - Hit@k = whether at least one relevant item is in the top k.
  - MRR = mean of 1/rank of the first relevant item.
  - nDCG@k = DCG / ideal DCG, where DCG = Σ rel_i / log2(i+1). It handles graded relevance and position.
  - Use recall@k to tune the first stage (did the candidate pool contain the answer?). Use nDCG or MRR to tune the reranker (is the answer near the top?).
  - End-to-end quality (faithfulness, answer relevance) is a separate layer. Tools such as RAGAS and TruLens cover it, but I did not verify their 2026 versions.
- Multi-query (the LLM writes N paraphrases, the system retrieves for each and fuses with RRF) and query decomposition are standard advanced-RAG pre-retrieval steps. LangChain's MultiQueryRetriever and LlamaIndex's SubQuestionQueryEngine implement them, but I did not fetch their docs this session.
- **DocRAG improvements (highest ROI first):**
  1. Add BM25 next to FAISS and fuse with RRF (k=60). Use `rank_bm25` or a tantivy/Whoosh index stored beside each `index.faiss`. This matters most for IDs, codes, column names and numbers in XLSX/CSV and technical PDFs, where MiniLM is weak.
  2. Widen the candidate pool. Today it is `min(top_k*3, 20)`; Anthropic retrieved 150 and reranked to 20. Something like 50–100 candidates → rerank → 8–20 fits DocRAG's latency budget.
  3. Contextual chunk headers. Start with free deterministic ones: file name, section heading, sheet name, slide title, page number. Optionally add LLM-generated ones, using Gemini (the agent's LLM) with context caching.
  4. Let the Gemini agent loop act as the "agentic RAG" controller. It can rewrite or decompose the query, call DocRAG search several times, and judge sufficiency before answering. The policy engine's budgets can cap the number of retrieval iterations.
  5. Build an eval harness. Create 50–200 (question, gold chunk/page) pairs per test corpus, synthetically generated by Gemini and then hand-checked. Report recall@20, MRR@10 and nDCG@10 per pipeline variant, store runs in MongoDB, and show them in the React UI.
  6. Global "summarize the whole corpus" questions are where GraphRAG-style community summaries help. For a placement-scale project, a cheaper option is per-document summaries indexed as extra "chunks".

### Gaps
- I found no independent 2026 benchmark comparing HyDE, multi-query and decomposition head-to-head on modern embedders. Their gains are dataset-specific.
- I did not verify current RAGAS/TruLens/DeepEval versions or metric definitions for 2026.

---

## 2. Embeddings: how they work, top models, dimensions, Matryoshka, multilingual, cost

### Takeaway
- **Mechanism**: a transformer encoder (or, increasingly, a decoder LLM backbone) maps text to a fixed vector via pooling, trained contrastively so that similar texts score high on cosine similarity.
- **Open-weight leaders (late 2026)**: LLM-based models of 7–27B parameters, such as Qwen3-Embedding-8B, QZhou and Microsoft Harrier-OSS (~74–76 on MTEB v2).
- **APIs**: Gemini, OpenAI, Cohere and Voyage, at $0.02–$0.20 per 1M tokens.
- **Choosing**: MTEB averages are a weak proxy for your own domain, so benchmark on your data.

### Cited Findings
**How embeddings work**
- Sentence-BERT established the bi-encoder recipe: a siamese transformer, mean pooling, and cosine similarity. Each text is encoded independently, so document vectors can be precomputed (unlike cross-encoders). [older, canonical] — [Reimers & Gurevych 2019](https://arxiv.org/abs/1908.10084)
- MTEB benchmarks embeddings across task types: retrieval, classification, clustering, STS, reranking and others. The original paper found that no single model dominates all tasks. [older, canonical] — [Muennighoff et al. 2022](https://arxiv.org/abs/2210.07316)
- **Matryoshka Representation Learning (MRL)**: trains the model so that prefixes of the vector (e.g., the first 64, 128 or 256 dims) are themselves good embeddings. You can truncate to save storage and compute with small quality loss. The paper reports up to 14x smaller embeddings at the same ImageNet accuracy. [older, canonical] — [Kusupati et al. 2022](https://arxiv.org/abs/2205.13147)
- Gemini Embedding is initialized from Gemini and trained with a contrastive objective plus MRL. The paper reports state of the art on MMTEB (multilingual) at publication time (March 2025). — [Lee et al. 2025, Gemini Embedding](https://arxiv.org/abs/2503.07891)

**Current leaderboard (third-party summaries; numbers conflict)**
- Late 2026 open-weight leaders:
  - English MTEB v2: QZhou-Embedding (75.97) and Qwen3-Embedding-8B (75.23), both Apache-2.0, reportedly checked 14 Oct 2026.
  - Multilingual MTEB v2: Microsoft harrier-oss-v1-27b leads at 74.27 (MIT, 27B params, 32K context).
  - Also ranked high: KaLM-Embedding-Gemma3-12B and llama-embed-nemotron-8b.

  Caution: these come from third-party aggregators, and the live HF MTEB leaderboard is authoritative. — [presenc.ai](https://presenc.ai/research/best-open-weight-embedding-models-2026); [prompt20 leaderboard](https://data.prompt20.com/leaderboard/embedding); [QZhou tech report](https://arxiv.org/pdf/2508.21632)
- Spec and price table from one aggregator (dated Aug 2026, "as of June 2026"; MTEB version not stated):

  | Model | Score | Dims | Context | Price per 1M tokens |
  |---|---|---|---|---|
  | OpenAI text-embedding-3-large | 66.45 | 3072 (MRL-truncatable) | 8191 | $0.13 |
  | OpenAI text-embedding-3-small | 63.45 | 1536 | 8191 | $0.02 |
  | Gemini Embedding 001 | 68.32 | 3072 | 2048 | $0.15 |
  | Cohere Embed v4 | 66.72 | 1536 | 128K | $0.10 |
  | Voyage-large-2 | 66.98 | 1536 | 16K | $0.20 |
  | BGE-M3 (open) | 62.45 | 1024 | 8192 | free |
  | E5-Mistral-7B (open) | 65.23 | 4096 | 32K | free |
  | Nomic-Embed-v2 (open) | 64.45 | 768 | 8192 | free |
  | Jina-Embeddings-v3 (open) | 65.52 | 1024 | 8192 | free |
  | Qwen3-Embedding-8B (open) | 67.89 | 4096 | 32K | free |

  The article estimates about $200/month of GPU to self-host Qwen3-Embedding at its assumed scale. — [ailog leaderboard](https://app.ailog.fr/en/blog/news/embedding-models-leaderboard-2026)
  - Conflict: this table's Qwen3-8B score (67.89) differs from the ~75 v2 English figures above. This is likely a different benchmark version or a multilingual average. Gemini's 68.32 matches the MMTEB multilingual mean reported in the Gemini Embedding paper. Treat cross-source score comparisons as invalid.
- Other aggregators list NV-Embed-v2 (~72.3) or Gemini Embedding 001 as #1, which reflects older or different MTEB versions. — [futureagi](https://futureagi.com/blog/best-embedding-models-2025/); [ailog 2025 guide](https://app.ailog.fr/en/blog/guides/choosing-embedding-models)

**DocRAG's current models**
- all-MiniLM-L6-v2 produces 384-dim vectors and truncates input longer than 256 word pieces. — [HF model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- bge-small-en-v1.5 produces 384 dims with a 512-token max sequence length. — [HF model card](https://huggingface.co/BAAI/bge-small-en-v1.5)

### Inferences
- **Bug-level issue in DocRAG (high confidence)**: PDF/DOCX chunks are 1500 characters, about 300–400 tokens, and up to about 2250 characters for large documents. Because of the 256-token cap, all-MiniLM-L6-v2 silently embeds only the first ~60–70% of many chunks, and the tail never influences retrieval. Two fixes:
  - Switch the token-aware splitter to the embedder's tokenizer (`RecursiveCharacterTextSplitter.from_huggingface_tokenizer`), with a chunk limit at or below the model's maximum.
  - Upgrade the embedder.
- **Upgrade options for DocRAG (CPU-friendly first)**:
  - bge-base/large-en-v1.5 (768/1024 dims, 512 tokens).
  - BGE-M3: multilingual, 8192 tokens. It can emit dense, sparse and multi-vector outputs, so it also gives a lexical signal.
  - Nomic-embed v1.5/v2 or Jina v3, which have MRL plus long context.
  - Qwen3-Embedding-0.6B, if a GPU is available.
  - API route: Gemini embeddings fit the existing Gemini stack. Use MRL truncation to 768 dims to keep FAISS small.
- **Always respect query/document prefixes** (e5: "query: "/"passage: "; BGE: query instruction; Nomic: "search_query: "/"search_document: "). Forgetting them is a common silent quality loss.
- **Store the model name and dimension with the index** (DocRAG already writes `index_meta.json`). Re-embed on model change, and never mix vectors from different models.
- **Multilingual**: DocRAG has a `services/language.py`. Non-English documents need a multilingual embedder (BGE-M3, multilingual-e5, Gemini, Jina v3), because MiniLM-L6/bge-small-en are English-only.

### Gaps
- I could not fetch current official price pages for OpenAI, Gemini, Cohere and Voyage (the aipromptshub page failed DNS). The prices above come from one aggregator and should be verified.
- I couldn't confirm current Voyage (3.5/4) and Jina v4 specs, or whether Cohere Embed v4 and Gemini Embedding 001 support MRL truncation (the table says "not stated", though the Gemini paper says MRL is used in training).

---

## 3. Vector databases: FAISS, pgvector, Qdrant, Weaviate, Milvus, Pinecone, Chroma, MongoDB Atlas; index types; filtering; tradeoffs

### Takeaway
- **Algorithms**: HNSW is the default ANN index almost everywhere. IVF and PQ/quantization trade recall for memory and scale.
- **Engine choice**: at moderate scale, choose on operations (filtering, hybrid search, multi-tenancy, managed vs self-hosted, the existing database) rather than headline QPS.
- **Benchmarks**: most are vendor-run and mutually contradictory. One neutral-ish test found retrieval quality across engines within ~0.014 nDCG.

### Cited Findings
**Index types**
- **HNSW**: a multi-layer proximity graph searched greedily from sparse top layers down to dense lower layers, giving logarithmic-ish search complexity. The key parameters are M (graph degree), efConstruction and efSearch (the recall/latency knob). [older, canonical] — [Malkov & Yashunin 2016](https://arxiv.org/abs/1603.09320)
- **Product Quantization (PQ)**: splits each vector into m sub-vectors and quantizes each with a k-means codebook. Vectors are stored as m bytes, and asymmetric distance computation is fast. IVF+PQ (inverted-file coarse quantizer + PQ) is the classic billion-scale FAISS combination. [older, canonical] — [Jégou et al. 2011, PQ](https://inria.hal.science/inria-00514462/document); [FAISS paper](https://arxiv.org/abs/2401.08281)

**Benchmarks (all with caveats)**
- **MariaDB 10-database benchmark** at ~94% recall: MariaDB and RediSearch ~850–1000 QPS; pgvector ~250; OpenSearch, Qdrant and Milvus ~90–150. MariaDB ran it, so treat the ranking with caution. — [MariaDB](https://mariadb.org/big-vector-search-benchmark-10-databases-comparison/)
- **TigerData**: pgvectorscale reached 471.57 QPS vs Qdrant's 41.47 QPS at 99% recall on Cohere Wikipedia 50M (768-dim), on AWS r6id.4xlarge. The vendor sells pgvector-based products. — via [aimultiple](https://aimultiple.com/open-source-vector-databases)
- **aimultiple, MedRAG-50k, 7 engines**: nDCG@10 ranged only from 0.803 (pgvector) to 0.817 (LanceDB) at Recall@10 = 0.95. Engine choice barely changes retrieval quality. — [aimultiple](https://aimultiple.com/open-source-vector-databases)
- Actian argues that most vector DB benchmarks are vendor-optimized and ignore concurrency, filtering and continuous ingestion. VectorDBBench is the commonly cited neutral tool. — [Actian](https://www.actian.com/blog/databases/how-to-evaluate-vector-databases-in-2026)
- Several dev.to posts claim implausible figures, for example Qdrant at 142k QPS, with no methodology. Excluded as unreliable. — [example](https://dev.to/kencho/vector-database-performance-compared-pgvector-vs-pinecone-vs-qdrant-vs-weaviate-2b4h)

**MongoDB Atlas Vector Search**
- Native hybrid search is GA: `$rankFusion`/`$scoreFusion`, plus a `$rerank` stage in preview. — [MongoDB](https://www.mongodb.com/products/updates/now-ga-hybrid-search-with-rankfusion-and-scorefusion/)
- MongoDB's marketing references MongoDB 8.3 "sub-100ms retrieval" and a MongoDB 9.0 / "Atlas Infinite" launch. These are banner claims I did not verify. — [MongoDB blog](https://mongodb.com/company/blog/technical/harness-power-atlas-search-vector-search-with-rankfusion)

### Inferences
- **Interview-level summary of each engine**:
  - **FAISS**: a library, not a database. No server, no filtering beyond ID selectors, no durability or transactions. Fastest for in-process work and GPU support. Flat (exact), IVF, HNSW and PQ indexes.
  - **pgvector**: a Postgres extension. Gives SQL joins, ACID and metadata filtering in WHERE clauses. HNSW and IVFFlat indexes. Pairs well with Postgres full-text search for hybrid.
  - **Qdrant**: Rust. Strong payload filtering integrated into HNSW traversal, quantization (scalar/binary/PQ), and sparse vectors for hybrid search.
  - **Weaviate**: built-in BM25+vector hybrid search and modules.
  - **Milvus**: distributed and billion-scale, with many index types including GPU and DiskANN.
  - **Pinecone**: fully managed and serverless. No operations work, but lock-in and per-usage cost.
  - **Chroma**: a developer-friendly embedded database for prototypes.
  - **MongoDB Atlas Vector Search**: vectors live next to the operational documents, with native RRF hybrid search.
- **Metadata-filtering pitfall**: post-filtering ANN results can return fewer than k hits, or none. Pre-filtering in a naive HNSW breaks graph connectivity. Engines with filter-aware traversal (Qdrant, Weaviate, Atlas pre-filter fields) handle this correctly. Index filter fields explicitly.
- **DocRAG and FAISS**:
  - LangChain's `FAISS.from_documents` builds an exact flat index by default. That is ideal for per-document indexes of up to ~100k chunks: brute force on 384-dim vectors takes milliseconds, so ANN tuning is unnecessary.
  - Because vectors are normalized, L2 ranking equals cosine ranking. Use `IndexFlatIP` or `distance_strategy=MAX_INNER_PRODUCT` so that scores are interpretable as cosine similarity.
  - Move to HNSW (`IndexHNSWFlat`, M=32, efSearch 64–128) only if a cross-document global index grows past ~10^5–10^6 vectors.
- **Platform-level option**: the main platform already uses MongoDB. Persisting chunks and vectors in Atlas Vector Search would give multi-document, multi-user search with tenant/user metadata filters. That fits the policy engine's access control (filter by `owner_id` or ACL in the same query), adds native `$rankFusion` hybrid search, and avoids syncing on-disk FAISS files. FAISS can remain the zero-dependency local default.

### Gaps
- No trustworthy independent 2026 QPS/latency numbers were found for Pinecone, Weaviate or Chroma.
- I did not fetch current pricing for Pinecone or Atlas, or the HNSW/quantization defaults of each engine's 2026 version.

---

## 4. Chunking: fixed, recursive, semantic, structure-aware, late chunking, parent-child, overlap; sizes and evidence

### Takeaway
- Structure- and content-aware chunking (paragraph grouping, headings, layout) reliably beats naive fixed-character splitting.
- Embedding-based "semantic chunking" is usually not worth its cost.
- Moderate chunks of about 200–512 tokens with 0–25% overlap are the evidence-backed default, but the best strategy is corpus-dependent.

### Cited Findings
**The 2026 systematic study** — [Shaukat et al., arXiv 2603.06976, Mar 2026](https://arxiv.org/html/2603.06976)
- Setup: 36 strategies × 6 domains × 5 embedders, 1,080 configurations, Qdrant top-5, LLM-judged nDCG@5.
- Results:
  - Paragraph Group Chunking was best at nDCG@5 0.459 (Hit@5 ~59%).
  - Dynamic token-size chunking scored 0.441 and LLM boundary detection 0.415.
  - Fixed character chunking was worst at 0.244 (Precision@1 2–3%).
- Topic-based semantic chunking took over 133 s of chunking time vs ~6 s for paragraph grouping.
- No strategy wins everywhere, and better embedders help but don't remove the effect of chunking.
- Limitations: an LLM judge and single runs.

**Semantic chunking and chunk-size evidence**
- Semantic chunking's gains over fixed-size were inconsistent and usually too small to justify the extra compute. [Oct 2024] — [Qu et al., "Is Semantic Chunking Worth the Computational Cost?"](https://arxiv.org/abs/2410.13070)
- A Chroma evaluation found recursive character splitting at ~200 tokens with no overlap gave recall 88.1 at n=5. Managed-platform defaults: Bedrock ~300 tokens / 20% overlap, Azure AI Search 512 / 25%, Vertex AI 1024 / 256. — [Splunk summary of benchmarks](https://www.splunk.com/en_us/blog/artificial-intelligence/chunking-techniques.html)
- A 2026 adaptive-chunking paper argues that a single fixed strategy for all documents is inadequate. — [arXiv 2603.25333](https://arxiv.org/pdf/2603.25333)
- Unverified secondary claim: a 2026 "Vecta/FloTorch" benchmark reportedly found recursive 512-token splitting best and semantic chunking last. I could not trace the original. — [dev.to](https://dev.to/horatius/rag-chunking-strategy-that-beats-smarter-alternatives-2ab9)

**Late chunking and contextual chunking**
- **Late chunking (Jina AI)**: a long-context embedder encodes the entire document's tokens first, and the token embeddings are then mean-pooled per chunk span. Each chunk vector therefore carries document context (for example, resolving "it" or "the city"). No extra training is required. [Sep 2024, revised Jul 2025] — [Günther et al.](https://arxiv.org/abs/2409.04701)
- Late chunking (LCTS) ranked in the top 3 in several domains in the 2026 study. — [Shaukat et al.](https://arxiv.org/html/2603.06976)
- **Contextual Retrieval** is the LLM-based alternative to late chunking (a 50–100 token prefix per chunk; see section 1). — [Anthropic](https://www.anthropic.com/news/contextual-retrieval)

### Inferences
- **Interview definitions**:
  - **Fixed-size**: N tokens or chars with overlap. Simple, but cuts sentences.
  - **Recursive**: tries separators in order (\n\n → \n → ". " → " ") until each piece fits. This is the LangChain default, and DocRAG uses it.
  - **Semantic**: splits where cosine similarity between adjacent sentence embeddings drops.
  - **Structure/layout-aware**: splits on headings, sections, tables, slides and sheets, using a parser such as Unstructured, Docling or LlamaParse.
  - **Parent-child / small-to-big**: embed small child chunks (~100–300 tokens) for precise matching, but return the larger parent section (~1–2k tokens) to the LLM. LlamaIndex has an AutoMergingRetriever and LangChain a ParentDocumentRetriever (not re-verified this session).
  - **Overlap**: guards against an answer straddling a boundary. Recent evidence suggests its benefit is small and it inflates the index, so 0–15% is usually enough.
- **DocRAG-specific improvements**:
  1. **Measure chunk length in tokens, not chars.** Cap each chunk at or below the embedder's maximum (256 tokens for MiniLM, 512 for bge-small) and lower the 300-char overlap. This is the same truncation bug noted in section 2.
  2. **Use structure-aware boundaries.** The processors already know page numbers, slide breaks (`\n---\n`) and sheet markers (`\n===`). Make each slide, sheet section or heading-section a hard boundary first, then split recursively inside it. Prepend a breadcrumb such as "file › page 4 › section 'Results'" to the embedded text; this is cheap contextual retrieval.
  3. **Spreadsheets and tables**: don't embed raw grid text. Embed a schema and summary chunk per sheet (column names, types, sample rows), and route numeric questions to the existing sandboxed spreadsheet query tool instead of vector search.
  4. **Small-to-big**: store parent IDs in chunk metadata. Retrieve on ~200-token children and expand to the parent section before returning results to the Gemini agent.
  5. **Late chunking option**: with a long-context embedder (Jina v3, BGE-M3 at 8192 tokens), late chunking gives contextual embeddings without LLM cost. It is a good "accurate" mode.
  6. **Audit the "adaptive" heuristic** (×1.5 size above 100k chars) with the eval harness. Larger chunks for larger documents are not supported by the cited evidence, and with MiniLM they make truncation worse.

### Gaps
- No controlled, peer-reviewed sweep of chunk size × overlap on modern long-context embedders was found.
- Parent-child retrieval gains were not quantified in any source fetched.

---

## 5. Reranking: cross-encoders vs bi-encoders, ColBERT, LLM rerankers, vendor models, latency

### Takeaway
- **Pattern**: retrieve a wide pool of candidates cheaply (bi-encoder plus BM25), then rerank roughly 50–150 of them with a cross-encoder.
- **Gain**: on a Nov 2026 benchmark, reranking lifted Hit@1 from 62.7% to as much as 83%.
- **Cost**: GPU latency was about 90 ms to over 1 s per query, depending on model size.
- **Defaults**: managed APIs (Cohere Rerank, Voyage rerank) and open models (BGE-reranker-v2-m3, Jina v3, gte-modernbert, Nemotron) are all reasonable choices.

### Cited Findings
**Architectures**
- **ColBERT (late interaction)**: query and document tokens are encoded independently, and relevance is Σ over query tokens of the max similarity to any document token (MaxSim). Document token vectors can be precomputed, so quality approaches a cross-encoder at near bi-encoder cost. The catch is large storage, which ColBERTv2 cuts with residual compression. [older, canonical] — [Khattab & Zaharia 2020](https://arxiv.org/abs/2004.12832); [ColBERTv2](https://arxiv.org/abs/2112.01488)
- **LLM listwise reranking (RankGPT)**: GPT-4 reranking via permutation generation with sliding windows was competitive with or better than supervised rerankers on TREC DL and BEIR. It is expensive and slow, which makes it a "teacher" or high-stakes option. [2023] — [Sun et al.](https://arxiv.org/abs/2304.09542)

**Nov 2026 benchmark** — [aimultiple rerankers](https://aimultiple.com/rerankers)
- Setup: H100; multilingual-e5-base retrieves the top 100; rerank; evaluate top 10; ~145k Amazon reviews; 300 queries; zero-shot.

  | Reranker | Params | Hit@1 | Rerank latency | P95 latency |
  |---|---|---|---|---|
  | No reranker (baseline) | – | 62.67% | – | – |
  | nemotron_rerank_1b | 1.2B | 83.00% | 223 ms | 351 ms |
  | gte_modernbert_base | 149M | 83.00% | 424 ms | 974 ms |
  | jina_reranker_v3 | 560M | 81.33% | 167 ms | 310 ms |
  | qwen3_reranker_4b | 4B | 77.67% | 1079 ms | – |
  | bge_reranker_v2_m3 | 568M | 77.33% | 527 ms | – |
  | bge_reranker_base | 278M | 74.33% | 176 ms | – |
  | qwen3_reranker_0.6b | 0.6B | 73.67% | 445 ms | – |
  | mxbai_rerank_xsmall | 70M | 64.67% | 87 ms | – |

- Caveats: the article's text quotes 188/243 ms for Jina and Nemotron, which differs from its table. It used a single retriever and a single domain, so bigger models were not always better (qwen3-4b scored below the 149M gte-modernbert).

**Vendor rerankers (not independently verified)**
- **Versions**: 2026 guides recommend Cohere Rerank 4 or Voyage rerank-2.5 as managed APIs and BGE-reranker-v2-m3 for self-hosting. Another source refers to "Cohere Rerank 5" and "Voyage rerank-3", so the current version numbers are unconfirmed. — [Mixpeek, July 2026](https://www.mixpeek.com/curated-lists/best-rerankers); [futureagi](https://futureagi.com/blog/best-rerankers-for-rag-2026/)
- **Licensing**: Jina reranker v3.5 weights are reportedly CC-BY-NC, so commercial use needs the API. — [futureagi](https://futureagi.com/blog/best-rerankers-for-rag-2026/)
- **Academic comparison**: the Databricks/Voyage-era study benchmarked Cohere rerank-english-v3.0, voyage-rerank-1 and -lite-1, Jina v2 multilingual and BGE-reranker-v2-m3. It found that reranking too many documents can degrade quality ("drowning in documents"). [2024] — [arXiv 2411.11767](https://pdf.arxiv.org/pdf/2411.11767)
- **In context**: in the Contextual Retrieval study, reranking (Cohere, top 150 → 20) added the step from 49% to 67% fewer failures. — [Anthropic](https://www.anthropic.com/news/contextual-retrieval)

### Inferences
- **Interview contrast**:
  - A **bi-encoder** computes sim(E(q), E(d)) with documents pre-indexed. That is O(1) model calls per query plus ANN search, and it suits recall over millions of documents.
  - A **cross-encoder** scores f([q; d]) jointly with full attention between query and document tokens. It is more accurate but needs O(N) forward passes per query, so it is only used on a shortlist.
  - **ColBERT** sits between the two.
  - An **LLM reranker** is the most flexible: it can follow instructions such as "prefer recent docs" and reason. It is also the slowest.
- **DocRAG improvements**:
  - `ms-marco-MiniLM-L-6-v2` (2021-era, 22M params, English, 512-token max) is a fast but dated baseline. Candidates to swap in: `BAAI/bge-reranker-v2-m3` (multilingual, long input), `Alibaba-NLP/gte-reranker-modernbert-base`, or `mixedbread-ai/mxbai-rerank-base`. An API (Cohere or Voyage) could sit behind a config flag, with the policy engine's budget tracking its cost.
  - Feed the reranker 30–100 candidates instead of ≤20. Batch the `predict` calls, cache scores by (query hash, chunk ID), and record rerank latency in the audit log.
  - **Logic bug**: `_diversity_filter` only acts when `len(docs) > top_k`, but `_rerank` already truncates to `top_k`, so the filter is effectively a no-op. If the filter ever did run, it would re-sort by heuristic `importance_score` and override the reranker's order. Decide whether diversity should be MMR over embeddings applied before truncation, or removed.
  - Use a score threshold (sigmoid of cross-encoder logits) to return fewer than k chunks when nothing is relevant. This reduces hallucination and lets the agent say "not found" or rewrite the query.

### Gaps
- No independent 2026 benchmark covers API rerankers (Cohere, Voyage) on latency and quality together with open models. CPU latency figures for small rerankers, which matter for DocRAG on a laptop, were not found.

---

## 6. Fine-tuning vs RAG: when to use which, LoRA/QLoRA, cost, knowledge vs behavior, combining

### Takeaway
- **RAG** is for knowledge: facts, freshness, citations, access control.
- **Fine-tuning** is for behavior: format, style, tool-use reliability, domain jargon, latency/cost distillation.
- **Evidence**: RAG beats unsupervised fine-tuning at injecting new facts, and LoRA "learns less and forgets less" than full fine-tuning.
- **Combining**: train the model to use retrieved context (RAFT), or fine-tune the embedder/reranker instead of the LLM.

### Cited Findings
**Evidence on knowledge injection**
- Across knowledge-intensive tasks, RAG consistently outperformed unsupervised fine-tuning, both for knowledge seen during pretraining and for entirely new knowledge. LLMs struggle to learn new facts via unsupervised fine-tuning, though exposing them to many paraphrases of the same fact helps. [EMNLP 2024] — [Ovadia et al.](https://arxiv.org/abs/2312.05934)
- **LoRA Learns Less and Forgets Less**:
  - On code and math (both instruction fine-tuning on ~100K pairs and continued pretraining on 20B tokens), LoRA substantially underperforms full fine-tuning.
  - LoRA better preserves out-of-domain ability than weight decay or dropout do, and keeps generations more diverse.
  - Full fine-tuning learns weight perturbations of 10–100x higher rank than typical LoRA configurations.

  [TMLR 2024] — [Biderman et al.](https://arxiv.org/abs/2405.09673)

**Techniques**
- **LoRA**: freeze W and learn ΔW = BA with rank r ≪ d. Reported numbers: about 10,000x fewer trainable parameters and 3x less GPU memory than full fine-tuning of GPT-3 175B, with no added inference latency because the adapters merge into W. [older, canonical] — [Hu et al. 2021](https://arxiv.org/abs/2106.09685)
- **QLoRA**: LoRA over a frozen 4-bit NF4-quantized base, with double quantization and paged optimizers. It fine-tunes a 65B model on a single 48GB GPU while matching 16-bit fine-tuning; Guanaco reached 99.3% of ChatGPT on Vicuna. [older, canonical] — [Dettmers et al. 2023](https://arxiv.org/abs/2305.14314)
- **RAFT**: fine-tunes on question + retrieved documents, including distractors, with chain-of-thought answers that cite the "oracle" document. It improves domain RAG over both plain RAG and plain fine-tuning. [2024] — [Zhang et al.](https://arxiv.org/abs/2403.10131)

### Inferences
- **Interview decision rule**:
  - **Choose RAG** when knowledge changes often, must be cited or auditable, is per-user or permissioned, or is large.
  - **Choose fine-tuning** when the problem is how the model answers rather than what it knows: output schema, tone, tool-call accuracy, classification, or distilling a big model into a small, cheap one.
  - **Use both** when you need domain behavior plus fresh facts: RAFT-style training, or fine-tuning the retriever.
  - **Long context with prompt caching** is now a third option for small, static corpora (Anthropic's ~200k-token threshold).
- **Cost framing**:
  - RAG costs indexing (embedding at ~$0.02–0.15 per 1M tokens via API, or free self-hosted) plus per-query retrieval and extra prompt tokens.
  - Fine-tuning costs data curation (usually the real bottleneck), GPU-hours, an eval suite, and re-training whenever the base model or data changes.
  - LoRA/QLoRA makes 7–8B fine-tunes feasible on one consumer or cloud GPU.
- **DocRAG and platform**:
  - Don't fine-tune Gemini for document knowledge. DocRAG is the right mechanism, since the policy engine needs per-request auditability of sources, which fine-tuning can't provide.
  - The highest-ROI fine-tuning targets are the retriever components:
    - Fine-tune the embedder (bge-small/base) with sentence-transformers' `MultipleNegativesRankingLoss` on synthetic (query, chunk) pairs that Gemini generates from the user's documents.
    - Fine-tune the cross-encoder on hard negatives mined from FAISS results.
    - Both are small models that train on CPU or a single modest GPU in minutes to hours. Measure the gains with the recall@k/nDCG harness from section 1.
  - For the agent loop, fine-tuning or prompt-optimizing for tool-selection accuracy (behavior) is the legitimate fine-tuning case. Use audit-log traces in MongoDB as training data, filtered by policy approvals.

### Gaps
- No 2026 primary source was found quantifying fine-tuning vs RAG cost at current API fine-tuning prices (OpenAI or Gemini tuning pricing was not fetched).
- No 2025–2026 follow-up to Ovadia et al. was located.
