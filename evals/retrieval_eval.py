"""Retrieval evaluation for DocRAG: does the right passage come back?

Runs the golden set in ``evals/data/retrieval_golden.json`` through several
retrieval configurations and reports standard IR metrics:

    hit@1      share of questions whose answer is in the top result
    recall@k   share of questions whose answer is anywhere in the top k
    MRR@k      mean reciprocal rank of the first result containing the answer

"Contains the answer" means the retrieved chunk's text contains the golden
answer substring.  The text is checked, not the embedding - so a chunk that
holds the answer but ranks low because the embedder never *saw* that part of
it (the truncation bug, Fix 2) counts as a miss at that rank.

Configurations (all use the real embedding and reranker models):

    legacy_chars          the pre-Fix-2 chunker (character-sized chunks)
    legacy_chars+rerank   ... with cross-encoder reranking
    tokens                token-sized chunks (Fix 2)
    tokens+rerank         ... with reranking and the Fix-3 diversity filter
    tokens+hybrid+rerank  BM25 + vector fusion, then reranking (if available)

Usage (from the repo root):

    python evals/retrieval_eval.py            # prints a table, writes JSON
    python evals/retrieval_eval.py --k 3

Results are written to ``evals/results/retrieval_<timestamp>.json`` so runs can
be compared over time.  ``tests/test_eval_retrieval.py`` turns the headline
numbers into a regression gate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "docrag"))

from langchain_core.documents import Document  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

GOLDEN = ROOT / "evals" / "data" / "retrieval_golden.json"
RESULTS_DIR = ROOT / "evals" / "results"


@dataclass
class ConfigResult:
    name: str
    questions: int
    hit_at_1: float
    recall_at_k: float
    mrr_at_k: float
    avg_chunks_per_doc: float
    avg_query_ms: float
    misses: list[str]


def legacy_char_chunks(text: str, doc_type: str) -> list[Document]:
    """Frozen copy of the pre-Fix-2 chunk sizing (characters), as a baseline."""
    sizes = {"pdf": (1500, 300), "pptx": (800, 150), "xlsx": (1200, 200),
             "csv": (1200, 200), "docx": (1500, 300), "html": (1500, 300)}
    size, overlap = sizes.get(doc_type, (1200, 250))
    if len(text) > 100_000:
        size, overlap = int(size * 1.5), int(overlap * 1.3)
    elif len(text) < 5_000:
        size, overlap = max(400, size // 2), max(50, overlap // 2)
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                              separators=["\n\n", "\n", ". ", " "])
    docs = splitter.create_documents([text])
    for i, d in enumerate(docs):
        d.metadata.update({"chunk_index": i, "content_type": "text"})
    return docs


def token_chunks(text: str, doc_type: str) -> list[Document]:
    from mcp_server.services.chunking import AdaptiveChunkingStrategy
    return AdaptiveChunkingStrategy.create_chunks(text, doc_type)


def _first_hit_rank(results: list[Document], answer: str) -> int | None:
    needle = answer.lower()
    for rank, doc in enumerate(results, start=1):
        if needle in doc.page_content.lower():
            return rank
    return None


def _corpus(golden: dict, combined: bool) -> list[dict]:
    """Per-document corpus, or all documents joined into one long document.

    The combined setting matters: the old chunker *halved* chunk size for
    documents under 5,000 characters, so short documents never hit the
    embedder's 256-token limit.  Real PDFs are usually longer - and one long
    document also means more distractor passages per question.
    """
    if not combined:
        return golden["documents"]
    text = "\n\n".join(d["text"] for d in golden["documents"])
    return [{"id": "combined", "doc_type": "pdf", "text": text}]


def evaluate(name: str, chunker: Callable[[str, str], list[Document]], *,
             rerank: bool, hybrid: bool, k: int, golden: dict,
             combined: bool = False) -> ConfigResult:
    from mcp_server.core.models import get_embeddings_fast
    from mcp_server.services.retrieval import EnhancedRetriever

    embeddings = get_embeddings_fast()
    retrievers, chunk_counts = {}, []
    for doc in _corpus(golden, combined):
        chunks = chunker(doc["text"], doc["doc_type"])
        chunk_counts.append(len(chunks))
        retrievers[doc["id"]] = EnhancedRetriever(embeddings, chunks, "fast")

    supports_hybrid = hybrid_available()
    hits1 = hitsk = 0
    rr_total = 0.0
    misses: list[str] = []
    elapsed = 0.0
    for q in golden["questions"]:
        retriever = retrievers["combined" if combined else q["doc"]]
        started = time.perf_counter()
        kwargs = {"use_reranking": rerank}
        if supports_hybrid:
            # Always explicit: retrieve() defaults to hybrid, and a "vector
            # only" row must really be vector only.
            kwargs["use_hybrid"] = hybrid
        results = retriever.retrieve(q["question"], top_k=k, **kwargs)
        elapsed += time.perf_counter() - started
        rank = _first_hit_rank(results, q["answer"])
        if rank == 1:
            hits1 += 1
        if rank is not None:
            hitsk += 1
            rr_total += 1.0 / rank
        else:
            misses.append(q["question"])

    n = len(golden["questions"])
    return ConfigResult(
        name=name, questions=n,
        hit_at_1=round(hits1 / n, 3), recall_at_k=round(hitsk / n, 3),
        mrr_at_k=round(rr_total / n, 3),
        avg_chunks_per_doc=round(sum(chunk_counts) / len(chunk_counts), 1),
        avg_query_ms=round(1000 * elapsed / n, 1), misses=misses,
    )


def hybrid_available() -> bool:
    import inspect
    from mcp_server.services.retrieval import EnhancedRetriever
    return "use_hybrid" in inspect.signature(EnhancedRetriever.retrieve).parameters


def run(k: int = 5, write: bool = True) -> list[ConfigResult]:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    configs = [
        ("legacy_chars", legacy_char_chunks, False, False),
        ("legacy_chars+rerank", legacy_char_chunks, True, False),
        ("tokens", token_chunks, False, False),
        ("tokens+rerank", token_chunks, True, False),
    ]
    if hybrid_available():
        configs.append(("tokens+hybrid", token_chunks, False, True))
        configs.append(("tokens+hybrid+rerank", token_chunks, True, True))
    results = [evaluate(f"{name}{suffix}", fn, rerank=rr, hybrid=hy, k=k, golden=golden,
                        combined=combined)
               for combined, suffix in ((False, ""), (True, " [1 long doc]"))
               for name, fn, rr, hy in configs]
    if write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = RESULTS_DIR / f"retrieval_{stamp}.json"
        out.write_text(json.dumps({"k": k, "results": [asdict(r) for r in results]}, indent=2),
                       encoding="utf-8")
        print(f"wrote {out.relative_to(ROOT)}")
    return results


def _print_table(results: list[ConfigResult], k: int) -> None:
    print(f"\n{'config':<38}{'hit@1':>8}{f'recall@{k}':>11}{f'MRR@{k}':>9}{'chunks/doc':>12}{'ms/query':>10}")
    for r in results:
        print(f"{r.name:<38}{r.hit_at_1:>8.3f}{r.recall_at_k:>11.3f}{r.mrr_at_k:>9.3f}"
              f"{r.avg_chunks_per_doc:>12.1f}{r.avg_query_ms:>10.1f}")
    for r in results:
        if r.misses:
            print(f"\n{r.name} missed: " + "; ".join(r.misses))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    _print_table(run(k=args.k, write=not args.no_write), args.k)
