"""Enhanced retriever — FAISS vector search with cross-encoder reranking.

Builds a FAISS index from chunked documents and, when the cross-encoder model
is available, reranks the top-K results for higher precision.  A
diversity filter then picks the final results in relevance order while
capping how many come from any one content type.

Persistence and trust boundary
------------------------------
Indexes are persisted under ``FAISS_INDEX_PATH/<key>/`` as three files:

    index.faiss       raw FAISS index, written/read with ``faiss.write_index``
                      / ``faiss.read_index`` (a binary vector format, not pickle)
    chunks_meta.json  chunk text + metadata, in index order
    index_meta.json   embedding model name, chunk count, format version

**No pickle is read or written.**  The previous implementation used
LangChain's ``FAISS.save_local`` / ``load_local(...,
allow_dangerous_deserialization=True)``, which unpickles ``index.pkl`` and
would execute arbitrary code if that file were ever replaced.  The docstore is
now rebuilt from the JSON sidecar instead, so loading an index cannot execute
code even if the index directory were tampered with.

Additionally, index directories are only ever addressed by a server-generated
key that must match ``^[A-Za-z0-9_]{1,80}$`` and must resolve inside
``FAISS_INDEX_PATH`` — a caller can never point the loader at an arbitrary
path.  Legacy directories containing an ``index.pkl`` are ignored (treated as
a cache miss and rebuilt), never unpickled.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS

from mcp_server.core.config import RERANK_AVAILABLE, FAISS_INDEX_PATH
from mcp_server.core.models import get_reranker, get_embeddings_fast, get_embeddings_accurate
from mcp_server.core.logging import get_logger

logger = get_logger("retrieval")

# v3: chunks are token-sized (Fix 2 in docs/FIXES_NOTES.md).  v2 indexes hold
# character-sized chunks whose tails the embedder never saw, so they are
# treated as stale and rebuilt on first use.
# v5: chunks carry page and page_end metadata for citations (Batch D).
INDEX_FORMAT_VERSION = 5

# How many vector-search hits are reranked.  Wider pools give the cross-encoder
# more chances to rescue a relevant chunk the embedder ranked low; the cap
# bounds reranker latency (one cross-encoder pass per candidate, on CPU).
CANDIDATE_POOL_MULTIPLIER = 4
CANDIDATE_POOL_MIN = 20
CANDIDATE_POOL_MAX = 50

# No single content type (text / table / list / heading) may take more than
# this share of the final results while other types are available.
MAX_SHARE_PER_CONTENT_TYPE = 0.6


# Reciprocal-rank-fusion constant (60 is the value from the original RRF paper
# and the common default; it damps the influence of top ranks).
RRF_K = 60

# \w alone misses combining marks and would split Telugu/Hindi words into
# single consonants, so Indic blocks and combining diacritics are added.
_TOKEN_RE = re.compile(r"[\w\u0300-\u036F\u0900-\u0DFF]+(?:[.,]\d+)*")


def tokenize(text: str) -> List[str]:
    """Lowercase word/number tokens for BM25 (keeps 4.2, 1,200 as one token).
    Unicode-aware, so Telugu or accented text is searchable too."""
    return _TOKEN_RE.findall(text.lower())


def _with_metadata(doc: Document, **extra) -> Document:
    """A copy of *doc* with extra metadata (the original is left untouched)."""
    return Document(page_content=doc.page_content, metadata={**doc.metadata, **extra})


def candidate_pool_size(top_k: int) -> int:
    """Number of candidates to fetch before reranking for a given *top_k*."""
    return max(top_k, min(CANDIDATE_POOL_MAX, max(CANDIDATE_POOL_MIN, top_k * CANDIDATE_POOL_MULTIPLIER)))
_INDEX_KEY_RE = re.compile(r"^[A-Za-z0-9_]{1,80}$")


def is_valid_index_key(key: str) -> bool:
    return isinstance(key, str) and bool(_INDEX_KEY_RE.match(key))


def _index_dir(key: str) -> str:
    """Resolve the directory for *key*, refusing anything outside the index root."""
    if not is_valid_index_key(key):
        raise ValueError("invalid index key")
    root = os.path.realpath(FAISS_INDEX_PATH)
    path = os.path.realpath(os.path.join(root, key))
    if os.path.commonpath([path, root]) != root:
        raise ValueError("index path escapes the index root")
    return path


class EnhancedRetriever:
    """Build a FAISS index and retrieve the best chunks for a query."""

    def __init__(self, embeddings, chunks: List[Document], embedding_model_name: str = "fast"):
        self.vectorstore = FAISS.from_documents(chunks, embeddings)
        self.chunks = chunks
        self._embeddings = embeddings
        self.embedding_model_name = embedding_model_name

    # ------------------------------------------------------------------
    # Disk persistence (pickle-free)
    # ------------------------------------------------------------------

    def _chunks_in_index_order(self) -> List[Document]:
        mapping = self.vectorstore.index_to_docstore_id
        ordered: List[Document] = []
        for i in range(len(mapping)):
            doc = self.vectorstore.docstore.search(mapping[i])
            if not isinstance(doc, Document):
                raise ValueError("vector index and docstore are out of sync")
            ordered.append(doc)
        return ordered

    def save_to_disk(self, url_hash: str) -> None:
        """Persist the FAISS index + chunk metadata to disk."""
        import faiss

        try:
            index_dir = _index_dir(url_hash)
            os.makedirs(index_dir, exist_ok=True)

            ordered = self._chunks_in_index_order()
            faiss.write_index(self.vectorstore.index, os.path.join(index_dir, "index.faiss"))

            with open(os.path.join(index_dir, "chunks_meta.json"), "w", encoding="utf-8") as f:
                json.dump(
                    [{"page_content": c.page_content, "metadata": c.metadata} for c in ordered],
                    f,
                    ensure_ascii=False,
                )

            # Written last: its presence marks the index as complete.
            with open(os.path.join(index_dir, "index_meta.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "format_version": INDEX_FORMAT_VERSION,
                        "embedding_model": self.embedding_model_name,
                        "chunk_count": len(ordered),
                    },
                    f,
                )

            logger.info(
                "faiss.saved_to_disk",
                extra={"detail": f"key={url_hash} chunks={len(ordered)} "
                                 f"model={self.embedding_model_name}"},
            )
        except Exception as exc:
            logger.warning(
                "faiss.save_failed",
                extra={"detail": f"key={url_hash}", "error_detail": str(exc)},
            )

    @staticmethod
    def get_disk_embedding_model(url_hash: str) -> str:
        """Read which embedding model was used for a saved FAISS index.

        Returns ``'fast'`` or ``'accurate'`` (``'fast'`` when unknown).
        """
        try:
            meta_path = os.path.join(_index_dir(url_hash), "index_meta.json")
            with open(meta_path, "r", encoding="utf-8") as f:
                value = json.load(f).get("embedding_model", "fast")
            return value if value in {"fast", "accurate"} else "fast"
        except Exception:
            return "fast"

    @classmethod
    def load_from_disk(
        cls, url_hash: str, embeddings=None
    ) -> Optional["EnhancedRetriever"]:
        """Load a previously persisted FAISS index from disk.

        If *embeddings* is ``None``, the correct model is auto-selected from
        the saved ``index_meta.json`` sidecar, preventing a vector-space
        mismatch between build time and query time.

        Returns ``None`` if no complete index exists for *url_hash* or loading
        fails for any reason (the caller then rebuilds).
        """
        import faiss

        try:
            index_dir = _index_dir(url_hash)
        except ValueError:
            return None

        index_file = os.path.join(index_dir, "index.faiss")
        chunks_file = os.path.join(index_dir, "chunks_meta.json")
        meta_file = os.path.join(index_dir, "index_meta.json")

        if not (os.path.isfile(index_file) and os.path.isfile(chunks_file) and os.path.isfile(meta_file)):
            return None

        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                index_meta = json.load(f)
            if index_meta.get("format_version") != INDEX_FORMAT_VERSION:
                # Older layout (pickle-era v1, or v2 with character-sized
                # chunks) - never deserialised; rebuild instead.
                return None

            saved_model = cls.get_disk_embedding_model(url_hash)
            if embeddings is None:
                embeddings = (
                    get_embeddings_accurate() if saved_model == "accurate"
                    else get_embeddings_fast()
                )

            with open(chunks_file, "r", encoding="utf-8") as f:
                raw_chunks = json.load(f)
            chunks = [
                Document(page_content=str(m["page_content"]), metadata=dict(m.get("metadata") or {}))
                for m in raw_chunks
            ]

            index = faiss.read_index(index_file)
            if index.ntotal != len(chunks):
                raise ValueError(
                    f"index holds {index.ntotal} vectors but sidecar has {len(chunks)} chunks"
                )

            ids = {i: str(i) for i in range(len(chunks))}
            vectorstore = FAISS(
                embedding_function=embeddings,
                index=index,
                docstore=InMemoryDocstore({str(i): doc for i, doc in enumerate(chunks)}),
                index_to_docstore_id=ids,
            )

            obj = cls.__new__(cls)
            obj.vectorstore = vectorstore
            obj.chunks = chunks
            obj._embeddings = embeddings
            obj.embedding_model_name = saved_model
            logger.info(
                "faiss.loaded_from_disk",
                extra={"detail": f"key={url_hash} chunks={len(chunks)} model={saved_model}"},
            )
            return obj
        except Exception as exc:
            logger.warning(
                "faiss.load_failed",
                extra={"detail": f"key={url_hash}", "error_detail": str(exc)},
            )
            return None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_reranking: bool = True,
        use_hybrid: bool = True,
    ) -> List[Document]:
        """Retrieve the best *top_k* chunks for *query*.

        Pipeline: wide candidate search (vector, plus BM25 keyword search fused
        with reciprocal rank fusion when *use_hybrid*) -> rerank the whole
        pool -> diversity selection of *top_k*, in relevance order.

        Why hybrid: embeddings capture meaning but blur exact tokens - product
        codes, IDs, rare names, numbers.  BM25 matches those exactly.  Fusing
        both pools gives the reranker better candidates (Batch D,
        docs/FIXES_NOTES.md).

        Previously the reranker truncated to *top_k* first, so the diversity
        filter (which only acts on more than *top_k* candidates) never ran;
        and had it run, it re-sorted by a keyword heuristic and threw away the
        reranker's order.  See docs/FIXES_NOTES.md (Fix 3).
        """
        pool_size = candidate_pool_size(top_k)
        candidates = self.vectorstore.similarity_search(query, k=pool_size)
        if use_hybrid:
            candidates = self._fuse(candidates, self._bm25_search(query, pool_size), pool_size)

        if use_reranking and RERANK_AVAILABLE and candidates:
            candidates = self._rerank(query, candidates)

        return self._diversity_filter(candidates, top_k)

    # ------------------------------------------------------------------
    # Hybrid search: BM25 + reciprocal rank fusion
    # ------------------------------------------------------------------

    def _bm25_search(self, query: str, k: int) -> List[Document]:
        """Top-*k* chunks by BM25 keyword relevance (zero-score chunks dropped).
        The BM25 index is built lazily from the chunk texts and cached."""
        index = getattr(self, "_bm25", None)
        if index is None:
            from rank_bm25 import BM25Okapi
            corpus = [tokenize(c.page_content) for c in self.chunks]
            if not any(corpus):
                return []
            index = self._bm25 = BM25Okapi(corpus)
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = index.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in ranked[:k] if scores[i] > 0]

    @staticmethod
    def _fuse(vector: List[Document], keyword: List[Document], k: int) -> List[Document]:
        """Reciprocal rank fusion: score(d) = sum over lists of 1 / (RRF_K + rank).

        RRF needs no score normalisation (BM25 and cosine scores are on
        different scales) - only ranks - which is why it is the standard
        way to merge retrievers.  Chunks are identified by chunk_index.
        """
        scores: dict = {}
        docs: dict = {}
        for ranked in (vector, keyword):
            for rank, doc in enumerate(ranked, start=1):
                key = doc.metadata.get("chunk_index", id(doc))
                docs.setdefault(key, doc)
                scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
        order = sorted(scores, key=lambda key: scores[key], reverse=True)
        return [docs[key] for key in order[:k]]

    # ------------------------------------------------------------------
    # Reranking
    # ------------------------------------------------------------------

    def _rerank(self, query: str, docs: List[Document]) -> List[Document]:
        """Return *all* of *docs*, most relevant first (no truncation).

        Selecting the final *top_k* is the diversity filter's job, so the
        reranker only orders.  On failure the vector-search order is kept.
        """
        try:
            reranker = get_reranker()
            if reranker is None:
                return docs
            pairs = [[query, d.page_content] for d in docs]
            scores = reranker.predict(pairs)
            ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
            # Copies: the Documents are shared, cached index objects, and a
            # score written onto them would leak into other queries' results.
            return [_with_metadata(d, rerank_score=round(float(s), 4)) for d, s in ranked]
        except Exception as exc:
            logger.warning("reranking.failed", extra={"error_detail": str(exc)})
            return docs

    # ------------------------------------------------------------------
    # Diversity filter
    # ------------------------------------------------------------------

    @staticmethod
    def _diversity_filter(docs: List[Document], top_k: int) -> List[Document]:
        """Pick *top_k* of the relevance-ordered *docs*, capping any one
        content type so results are not, say, five near-identical tables.

        Relevance order is preserved: documents are taken best-first, and one
        is only skipped while its content type already holds its share.
        Skipped documents back-fill any remaining slots (still best-first), so
        the result is always ``min(top_k, len(docs))`` long.
        """
        if top_k <= 0:
            return []
        if len(docs) <= top_k:
            return list(docs)

        per_type_cap = max(1, math.ceil(top_k * MAX_SHARE_PER_CONTENT_TYPE))
        selected: List[Document] = []
        deferred: List[Document] = []
        per_type: dict[str, int] = {}

        for doc in docs:
            ctype = doc.metadata.get("content_type", "text")
            if per_type.get(ctype, 0) < per_type_cap:
                selected.append(doc)
                per_type[ctype] = per_type.get(ctype, 0) + 1
                if len(selected) == top_k:
                    return selected
            else:
                deferred.append(doc)

        # Not enough variety to fill every slot: back-fill best-first, then
        # restore overall relevance order.
        rank = {id(d): i for i, d in enumerate(docs)}
        selected.extend(deferred[: top_k - len(selected)])
        return sorted(selected, key=lambda d: rank[id(d)])
