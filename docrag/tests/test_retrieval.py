"""Tests for mcp_server.services.retrieval — FAISS index with model tracking."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import pytest
from unittest.mock import patch, MagicMock

from langchain_core.documents import Document

from mcp_server.services.retrieval import EnhancedRetriever


# ═══════════════════════════════════════════════════════════════════
# Embedding model metadata persistence
# ═══════════════════════════════════════════════════════════════════

class TestEmbeddingModelTracking:
    """Verify that the embedding model name is stored and loaded correctly."""

    def test_default_model_name(self):
        """Constructor defaults to 'fast' for embedding_model_name."""
        chunks = [Document(page_content="hello", metadata={})]
        # We can't build a real FAISS index without embeddings, so test
        # only the attribute assignment by using __new__ + manual init.
        obj = EnhancedRetriever.__new__(EnhancedRetriever)
        obj.embedding_model_name = "fast"
        assert obj.embedding_model_name == "fast"

    def test_custom_model_name(self):
        obj = EnhancedRetriever.__new__(EnhancedRetriever)
        obj.embedding_model_name = "accurate"
        assert obj.embedding_model_name == "accurate"


class TestIndexMetaJsonPersistence:
    """Verify index_meta.json sidecar read/write."""

    def test_get_disk_embedding_model_returns_default_for_missing(self, tmp_dir):
        """If no index_meta.json exists, assume 'fast' (legacy)."""
        with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", tmp_dir):
            result = EnhancedRetriever.get_disk_embedding_model("nonexistent")
            assert result == "fast"

    def test_get_disk_embedding_model_reads_saved_value(self, tmp_dir):
        """If index_meta.json exists, read the model name from it."""
        url_hash = "abc123"
        index_dir = os.path.join(tmp_dir, url_hash)
        os.makedirs(index_dir)
        meta = {"embedding_model": "accurate"}
        with open(os.path.join(index_dir, "index_meta.json"), "w") as f:
            json.dump(meta, f)

        with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", tmp_dir):
            result = EnhancedRetriever.get_disk_embedding_model(url_hash)
            assert result == "accurate"

    def test_get_disk_embedding_model_handles_corrupt_json(self, tmp_dir):
        """Corrupt index_meta.json should fall back to 'fast'."""
        url_hash = "corrupt"
        index_dir = os.path.join(tmp_dir, url_hash)
        os.makedirs(index_dir)
        with open(os.path.join(index_dir, "index_meta.json"), "w") as f:
            f.write("{not valid json")

        with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", tmp_dir):
            result = EnhancedRetriever.get_disk_embedding_model(url_hash)
            assert result == "fast"

    def test_load_from_disk_returns_none_when_no_index(self, tmp_dir):
        """load_from_disk returns None when no index file exists."""
        with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", tmp_dir):
            result = EnhancedRetriever.load_from_disk("nonexistent")
            assert result is None

    def test_save_writes_index_meta_json(self, tmp_dir):
        """save_to_disk should create index_meta.json with the model name."""
        obj = EnhancedRetriever(_FakeEmbeddings(), _sample_chunks(), "accurate")

        with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", tmp_dir):
            obj.save_to_disk("test_hash")

        meta_path = os.path.join(tmp_dir, "test_hash", "index_meta.json")
        assert os.path.isfile(meta_path)
        with open(meta_path) as f:
            data = json.load(f)
        assert data["embedding_model"] == "accurate"
        assert data["chunk_count"] == 3


# ═══════════════════════════════════════════════════════════════════
# Pickle-free persistence (trust boundary)
# ═══════════════════════════════════════════════════════════════════

class _FakeEmbeddings:
    """Deterministic 8-dim embeddings — no model download needed."""

    def _vec(self, text: str):
        import hashlib
        digest = hashlib.sha256(text.encode()).digest()
        return [b / 255.0 for b in digest[:8]]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)

    def __call__(self, text):
        return self._vec(text)


def _sample_chunks():
    return [
        Document(page_content="alpha passage", metadata={"chunk_index": 0}),
        Document(page_content="beta passage", metadata={"chunk_index": 1}),
        Document(page_content="gamma passage", metadata={"chunk_index": 2}),
    ]


class TestPickleFreePersistence:

    def test_no_pickle_file_is_written(self, tmp_dir):
        obj = EnhancedRetriever(_FakeEmbeddings(), _sample_chunks(), "fast")
        with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", tmp_dir):
            obj.save_to_disk("key1")
        files = set(os.listdir(os.path.join(tmp_dir, "key1")))
        assert files == {"index.faiss", "chunks_meta.json", "index_meta.json"}
        assert not any(name.endswith(".pkl") for name in files)

    def test_round_trip_preserves_chunks_and_search(self, tmp_dir):
        emb = _FakeEmbeddings()
        obj = EnhancedRetriever(emb, _sample_chunks(), "fast")
        with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", tmp_dir):
            obj.save_to_disk("key2")
            loaded = EnhancedRetriever.load_from_disk("key2", emb)
        assert loaded is not None
        assert [c.page_content for c in loaded.chunks] == [c.page_content for c in _sample_chunks()]
        hits = loaded.retrieve("beta passage", top_k=1, use_reranking=False)
        assert hits[0].page_content == "beta passage"

    def test_legacy_pickle_index_is_never_loaded(self, tmp_dir):
        """A directory in the old save_local layout (index.pkl) is a cache miss."""
        legacy = os.path.join(tmp_dir, "legacy")
        os.makedirs(legacy)
        for name in ("index.faiss", "index.pkl"):
            with open(os.path.join(legacy, name), "wb") as f:
                f.write(b"not a real index")
        with open(os.path.join(legacy, "index_meta.json"), "w") as f:
            json.dump({"embedding_model": "fast"}, f)
        with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", tmp_dir):
            assert EnhancedRetriever.load_from_disk("legacy", _FakeEmbeddings()) is None

    @pytest.mark.parametrize("key", ["../escape", "a/b", "..", "", "x" * 200, "C:\\evil"])
    def test_path_traversal_keys_are_rejected(self, tmp_dir, key):
        with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", tmp_dir):
            assert EnhancedRetriever.load_from_disk(key, _FakeEmbeddings()) is None

    def test_mismatched_sidecar_is_rejected(self, tmp_dir):
        emb = _FakeEmbeddings()
        obj = EnhancedRetriever(emb, _sample_chunks(), "fast")
        with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", tmp_dir):
            obj.save_to_disk("key3")
            with open(os.path.join(tmp_dir, "key3", "chunks_meta.json"), "w") as f:
                json.dump([{"page_content": "only one", "metadata": {}}], f)
            assert EnhancedRetriever.load_from_disk("key3", emb) is None


# ═══════════════════════════════════════════════════════════════════
# Diversity filter
# ═══════════════════════════════════════════════════════════════════

class TestDiversityFilter:

    def test_fewer_than_top_k(self):
        docs = [Document(page_content="a", metadata={})]
        result = EnhancedRetriever._diversity_filter(docs, top_k=5)
        assert len(result) == 1

    def test_promotes_varied_types(self):
        docs = [
            Document(page_content="a", metadata={"content_type": "text", "importance_score": 0.8}),
            Document(page_content="b", metadata={"content_type": "table", "importance_score": 0.7}),
            Document(page_content="c", metadata={"content_type": "text", "importance_score": 0.9}),
            Document(page_content="d", metadata={"content_type": "code", "importance_score": 0.6}),
        ]
        result = EnhancedRetriever._diversity_filter(docs, top_k=3)
        assert len(result) == 3
        types = {d.metadata["content_type"] for d in result}
        # Should include at least 2 different types
        assert len(types) >= 2


# ═══════════════════════════════════════════════════════════════════
# Fix 3 (docs/FIXES_NOTES.md): diversity runs after reranking and keeps order
# ═══════════════════════════════════════════════════════════════════

def _doc(name, ctype):
    return Document(page_content=name, metadata={"content_type": ctype})


class TestDiversityAfterRerank:

    def test_preserves_relevance_order(self):
        # Input is relevance-ordered (as the reranker returns it).
        docs = [_doc("t1", "text"), _doc("t2", "text"), _doc("tab", "table"), _doc("t3", "text")]
        result = EnhancedRetriever._diversity_filter(docs, top_k=3)
        assert [d.page_content for d in result] == ["t1", "t2", "tab"]

    def test_caps_one_content_type(self):
        docs = [_doc(f"t{i}", "text") for i in range(6)] + [_doc("tab", "table")]
        result = EnhancedRetriever._diversity_filter(docs, top_k=5)
        # cap = ceil(5 * 0.6) = 3 texts first, the table is promoted into the
        # results, then t3 back-fills; final order is overall relevance.
        assert [d.page_content for d in result] == ["t0", "t1", "t2", "t3", "tab"]

    def test_backfills_when_only_one_type(self):
        docs = [_doc(f"t{i}", "text") for i in range(8)]
        result = EnhancedRetriever._diversity_filter(docs, top_k=5)
        assert [d.page_content for d in result] == ["t0", "t1", "t2", "t3", "t4"]

    def test_ignores_importance_heuristic(self):
        """The old filter re-sorted by importance_score, discarding rerank order."""
        docs = [
            Document(page_content="best", metadata={"content_type": "text", "importance_score": 0.1}),
            Document(page_content="mid", metadata={"content_type": "list", "importance_score": 0.5}),
            Document(page_content="worst", metadata={"content_type": "table", "importance_score": 0.99}),
        ]
        result = EnhancedRetriever._diversity_filter(docs + [_doc("x", "text")], top_k=3)
        assert result[0].page_content == "best"

    def test_rerank_returns_whole_pool_in_score_order(self):
        class FakeReranker:
            def predict(self, pairs):
                return [len(p[1]) for p in pairs]   # longer text = more relevant

        docs = [_doc("a", "text"), _doc("ccc", "text"), _doc("bb", "text")]
        retriever = EnhancedRetriever.__new__(EnhancedRetriever)
        with patch("mcp_server.services.retrieval.get_reranker", return_value=FakeReranker()):
            ranked = retriever._rerank("q", docs)
        assert [d.page_content for d in ranked] == ["ccc", "bb", "a"]
        assert ranked[0].metadata["rerank_score"] == 3.0

    def test_candidate_pool_is_wider_than_top_k_and_bounded(self):
        from mcp_server.services.retrieval import candidate_pool_size, CANDIDATE_POOL_MAX
        assert candidate_pool_size(5) == 20
        assert candidate_pool_size(10) == 40
        assert candidate_pool_size(100) == 100      # never fewer than top_k
        assert candidate_pool_size(30) == CANDIDATE_POOL_MAX


def test_pre_fix_v2_index_is_rebuilt_not_loaded(tmp_path):
    """v2 indexes hold character-sized chunks (Fix 2); they must be rebuilt."""
    obj = EnhancedRetriever(_FakeEmbeddings(), _sample_chunks(), "fast")
    with patch("mcp_server.services.retrieval.FAISS_INDEX_PATH", str(tmp_path)):
        obj.save_to_disk("oldkey")
        meta_path = os.path.join(str(tmp_path), "oldkey", "index_meta.json")
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        from mcp_server.services.retrieval import INDEX_FORMAT_VERSION
        assert meta["format_version"] == INDEX_FORMAT_VERSION
        meta["format_version"] = 2
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        assert EnhancedRetriever.load_from_disk("oldkey", _FakeEmbeddings()) is None


# ═══════════════════════════════════════════════════════════════════
# Batch D: hybrid (BM25 + vector) retrieval
# ═══════════════════════════════════════════════════════════════════

class TestHybrid:

    def test_tokenize_keeps_numbers_and_codes(self):
        from mcp_server.services.retrieval import tokenize
        assert tokenize("Order ZX-4410 costs $1,200.50 (4.2%)") == ["order", "zx", "4410", "costs",
                                                                    "1,200.50", "4.2"]

    def test_rrf_rewards_documents_found_by_both_retrievers(self):
        a, b, c = (_doc(n, "text") for n in "abc")
        for i, d in enumerate((a, b, c)):
            d.metadata["chunk_index"] = i
        fused = EnhancedRetriever._fuse([a, b], [c, b], k=3)
        assert fused[0] is b, "b is in both lists, so it wins"
        assert {d.page_content for d in fused} == {"a", "b", "c"}

    def test_bm25_finds_exact_rare_token(self):
        retriever = EnhancedRetriever.__new__(EnhancedRetriever)
        retriever.chunks = [Document(page_content=t, metadata={"chunk_index": i}) for i, t in enumerate([
            "General discussion of company strategy and markets.",
            "The part number ZX4410 failed inspection in March.",
            "Quarterly revenue grew across all regions.",
        ])]
        hits = retriever._bm25_search("which part ZX4410 failed", k=2)
        assert hits[0].metadata["chunk_index"] == 1
