"""Tests for mcp_server.services.chunking — adaptive chunking strategy."""

from __future__ import annotations

import pytest

from mcp_server.services.chunking import AdaptiveChunkingStrategy
from mcp_server.services.token_counter import heuristic_token_count


# ═══════════════════════════════════════════════════════════════════
# Adaptive parameter selection
# ═══════════════════════════════════════════════════════════════════

class TestGetAdaptiveParams:

    @pytest.mark.parametrize("doc_type", ["pdf", "docx", "pptx", "xlsx", "csv", "html"])
    def test_known_types_return_three_tuple(self, doc_type):
        chunk_size, overlap, seps = AdaptiveChunkingStrategy.get_adaptive_params(
            "x" * 10_000, doc_type
        )
        assert isinstance(chunk_size, int) and chunk_size > 0
        assert isinstance(overlap, int) and overlap > 0
        assert isinstance(seps, list) and len(seps) > 0

    def test_unknown_type_uses_defaults(self):
        cs, ov, seps = AdaptiveChunkingStrategy.get_adaptive_params(
            "x" * 10_000, "unknown", max_tokens=240
        )
        assert cs == 180   # 0.75 of the 240-token ceiling
        assert ov == 36

    def test_large_document_scales_up(self):
        normal_cs, normal_ov, _ = AdaptiveChunkingStrategy.get_adaptive_params(
            "x" * 10_000, "pdf"
        )
        large_cs, large_ov, _ = AdaptiveChunkingStrategy.get_adaptive_params(
            "x" * 200_000, "pdf"
        )
        assert large_cs > normal_cs
        assert large_ov > normal_ov

    def test_small_document_scales_down(self):
        normal_cs, normal_ov, _ = AdaptiveChunkingStrategy.get_adaptive_params(
            "x" * 10_000, "pdf"
        )
        small_cs, small_ov, _ = AdaptiveChunkingStrategy.get_adaptive_params(
            "x" * 2_000, "pdf"
        )
        assert small_cs < normal_cs
        assert small_ov < normal_ov

    def test_minimum_chunk_size(self):
        """Even tiny documents should not produce zero-size chunks."""
        cs, ov, _ = AdaptiveChunkingStrategy.get_adaptive_params("hi", "pdf")
        assert cs >= 64 and ov < cs

    @pytest.mark.parametrize("doc_type", ["pdf", "docx", "pptx", "xlsx", "csv", "html", "unknown"])
    @pytest.mark.parametrize("length", [100, 10_000, 500_000])
    def test_size_never_exceeds_token_ceiling(self, doc_type, length):
        """Fix 2: no chunk may be longer than the embedder can read."""
        cs, ov, _ = AdaptiveChunkingStrategy.get_adaptive_params("x" * length, doc_type, max_tokens=240)
        assert cs <= 240 and 0 < ov < cs


# ═══════════════════════════════════════════════════════════════════
# Chunk creation
# ═══════════════════════════════════════════════════════════════════

class TestCreateChunks:

    def test_returns_documents(self, sample_text):
        chunks = AdaptiveChunkingStrategy.create_chunks(sample_text, "pdf")
        assert len(chunks) > 0
        for c in chunks:
            assert hasattr(c, "page_content")
            assert hasattr(c, "metadata")

    def test_metadata_fields(self, sample_text):
        chunks = AdaptiveChunkingStrategy.create_chunks(sample_text, "pdf")
        first = chunks[0]
        assert "chunk_index" in first.metadata
        assert "total_chunks" in first.metadata
        assert "importance_score" in first.metadata
        assert "content_type" in first.metadata
        assert "doc_type" in first.metadata

    def test_chunk_index_sequential(self, sample_text):
        chunks = AdaptiveChunkingStrategy.create_chunks(sample_text, "pdf")
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_total_chunks_consistent(self, sample_text):
        chunks = AdaptiveChunkingStrategy.create_chunks(sample_text, "pdf")
        for c in chunks:
            assert c.metadata["total_chunks"] == len(chunks)

    def test_empty_content(self):
        chunks = AdaptiveChunkingStrategy.create_chunks("", "pdf")
        # Depending on splitter behaviour, may return 0 or 1 tiny chunks
        assert isinstance(chunks, list)

    def test_doc_type_propagated(self, sample_text):
        for dt in ("pdf", "pptx", "xlsx"):
            chunks = AdaptiveChunkingStrategy.create_chunks(sample_text, dt)
            if chunks:
                assert chunks[0].metadata["doc_type"] == dt


# ═══════════════════════════════════════════════════════════════════
# Importance scoring
# ═══════════════════════════════════════════════════════════════════

class TestImportanceScore:

    def test_heading_boosts_score(self):
        plain = AdaptiveChunkingStrategy._importance_score(
            "This is just a simple paragraph about nothing in particular."
        )
        heading = AdaptiveChunkingStrategy._importance_score(
            "# Important Heading\n\nThis section is about critical results."
        )
        assert heading > plain

    def test_numbers_boost_score(self):
        plain = AdaptiveChunkingStrategy._importance_score(
            "This is a paragraph without any numbers at all."
        )
        numeric = AdaptiveChunkingStrategy._importance_score(
            "Revenue grew by 12.5% to $4.2 billion in Q3."
        )
        assert numeric > plain

    def test_keywords_boost_score(self):
        plain = AdaptiveChunkingStrategy._importance_score(
            "The weather is nice today and the sky is blue."
        )
        keyword = AdaptiveChunkingStrategy._importance_score(
            "The key finding is that the conclusion supports the recommendation."
        )
        assert keyword > plain

    def test_short_text_penalty(self):
        short = AdaptiveChunkingStrategy._importance_score("Hi.")
        long_text = AdaptiveChunkingStrategy._importance_score(
            "This is a reasonably long paragraph that discusses important findings."
        )
        assert short < long_text

    def test_score_bounded(self):
        """Score should always be in [0.0, 1.0]."""
        extremes = [
            "",
            "x",
            "# KEY RESULT\n$100 billion, 99.9%, critical summary conclusion",
            "x " * 10_000,
        ]
        for text in extremes:
            score = AdaptiveChunkingStrategy._importance_score(text)
            assert 0.0 <= score <= 1.0


# ═══════════════════════════════════════════════════════════════════
# Content type detection
# ═══════════════════════════════════════════════════════════════════

class TestDetectContentType:

    def test_table(self):
        assert AdaptiveChunkingStrategy._detect_content_type(
            "| Col1 | Col2 |\n|------|------|\n| a | b |"
        ) == "table"

    def test_list(self):
        assert AdaptiveChunkingStrategy._detect_content_type(
            "- Item one\n- Item two\n- Item three"
        ) == "list"

    def test_heading(self):
        assert AdaptiveChunkingStrategy._detect_content_type(
            "## Section Title\nSome content here"
        ) == "heading"

    def test_plain_text(self):
        assert AdaptiveChunkingStrategy._detect_content_type(
            "Just a normal paragraph of text."
        ) == "text"


# ═══════════════════════════════════════════════════════════════════
# Fix 2 (docs/FIXES_NOTES.md): chunks fit the embedder's input limit
# ═══════════════════════════════════════════════════════════════════

class TestTokenAwareChunks:

    def test_every_chunk_fits_the_token_ceiling(self):
        long_text = ("Revenue grew 12.5% to $4.2B in the APAC region. " * 400
                     + "averyveryverylongwordwithoutanyspaces" * 50)
        chunks = AdaptiveChunkingStrategy.create_chunks(
            long_text, "pdf", token_counter=heuristic_token_count, max_tokens=120
        )
        assert len(chunks) > 1
        for c in chunks:
            assert heuristic_token_count(c.page_content) <= 120
            assert c.metadata["token_count"] == heuristic_token_count(c.page_content)

    def test_injected_counter_is_used(self):
        calls = []

        def counter(text):
            calls.append(text)
            return len(text.split())

        AdaptiveChunkingStrategy.create_chunks("word " * 500, "pdf", token_counter=counter)
        assert calls, "the injected token counter must measure chunk length"

    def test_heuristic_overestimates_real_tokens(self):
        """The fallback must err towards shorter chunks, never truncation."""
        tokenizer = pytest.importorskip("transformers").AutoTokenizer
        try:
            tok = tokenizer.from_pretrained(
                "sentence-transformers/all-MiniLM-L6-v2", local_files_only=True
            )
        except Exception:
            pytest.skip("embedder tokenizer not cached locally")
        text = "The quarterly revenue grew 12.5% to $4.2M, driven by enterprise subscriptions. " * 20
        assert heuristic_token_count(text) >= len(tok.encode(text, add_special_tokens=False))


def test_chunks_record_the_page_they_start_on():
    # Unique sentences: the splitter locates chunks by text search, so
    # verbatim-repeated passages could map to the wrong offset.
    pages = "\n".join(
        f"--- Page {n} ---\n" + " ".join(f"Sentence {i} about page {n}." for i in range(60))
        for n in (1, 2, 3)
    )
    chunks = AdaptiveChunkingStrategy.create_chunks(pages, "pdf", token_counter=heuristic_token_count,
                                                    max_tokens=120)
    found = [c.metadata["page"] for c in chunks]
    assert found[0] == 1 and found[-1] == 3 and found == sorted(found)
    for c in chunks:
        assert f"page {c.metadata['page']}" in c.page_content.lower() or "--- page" in c.page_content.lower()


def test_formats_without_page_markers_have_no_page():
    chunks = AdaptiveChunkingStrategy.create_chunks("plain text " * 50, "docx",
                                                    token_counter=heuristic_token_count)
    assert all(c.metadata["page"] is None for c in chunks)
