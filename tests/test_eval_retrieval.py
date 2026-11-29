"""Regression gate for DocRAG retrieval quality (Batch B, docs/FIXES_NOTES.md).

Runs a slice of ``evals/retrieval_eval.py`` against the golden set with the
real embedding + reranker models (offline, but ~20 s).  If a change to
chunking or retrieval makes these numbers drop, this test fails.

Thresholds are set just under the measured values (2026-11-21) so normal
noise passes but a real regression does not.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("sentence_transformers")
pytest.importorskip("faiss")

from evals import retrieval_eval as ev  # noqa: E402


@pytest.fixture(scope="module")
def golden():
    return json.loads(ev.GOLDEN.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def models_ready():
    try:
        from mcp_server.core.models import get_embeddings_fast
        get_embeddings_fast()
    except Exception as exc:  # model not downloaded, offline machine
        pytest.skip(f"embedding model unavailable: {exc}")


def test_full_pipeline_finds_every_answer(golden, models_ready):
    result = ev.evaluate("tokens+rerank", ev.token_chunks, rerank=True, hybrid=False,
                         k=3, golden=golden, combined=True)
    assert result.recall_at_k >= 0.95, result.misses
    assert result.hit_at_1 >= 0.9, result.misses


def test_token_chunks_beat_legacy_char_chunks_without_reranker(golden, models_ready):
    """Fix 2 measured: on a long document, vector search alone ranks better
    with token-sized chunks (the embedder sees the whole chunk)."""
    legacy = ev.evaluate("legacy", ev.legacy_char_chunks, rerank=False, hybrid=False,
                         k=3, golden=golden, combined=True)
    tokens = ev.evaluate("tokens", ev.token_chunks, rerank=False, hybrid=False,
                         k=3, golden=golden, combined=True)
    assert tokens.mrr_at_k >= legacy.mrr_at_k
    assert tokens.hit_at_1 >= legacy.hit_at_1


def test_hybrid_search_beats_vector_only_first_stage(golden, models_ready):
    """Batch D measured: BM25 + vector fusion ranks better than vector alone
    (before reranking) on a long document."""
    vector = ev.evaluate("tokens", ev.token_chunks, rerank=False, hybrid=False,
                         k=3, golden=golden, combined=True)
    hybrid = ev.evaluate("tokens+hybrid", ev.token_chunks, rerank=False, hybrid=True,
                         k=3, golden=golden, combined=True)
    assert hybrid.mrr_at_k >= vector.mrr_at_k
    assert hybrid.recall_at_k >= vector.recall_at_k
