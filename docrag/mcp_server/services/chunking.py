"""Adaptive chunking strategy for RAG retrieval.

Chunk sizes, overlaps, and separators are tuned dynamically based on the
document type (PDF, PPTX, XLSX, ...) and its overall length.  Each chunk
is scored for *importance* so the retriever can prefer chunks with
headings, numbers, or key terms.

Units: chunk sizes are measured in **embedder tokens**, not characters.
They used to be characters (e.g. 1,500 for PDFs, ~400 tokens), which is far
more than the 256 tokens all-MiniLM-L6-v2 can read - the end of most chunks
was silently cut off before embedding.  Every size is now derived from
``chunking_config.max_tokens`` and can never exceed it.
See docs/FIXES_NOTES.md (Fix 2).
"""

from __future__ import annotations

import bisect
import re
from typing import List, Optional, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from mcp_server.core.config import chunking_config
from mcp_server.services.token_counter import TokenCounter, get_default_token_counter

# Per document type: (size as a fraction of the token ceiling, overlap as a
# fraction of the chunk size, separators from coarsest to finest).  Ratios
# rather than absolute numbers keep every size valid if the ceiling changes.
# The final "" separator lets the splitter break inside a very long word, so
# no chunk can exceed the ceiling.
_PROSE = ["\n\n", "\n", ". ", " ", ""]
_SLIDES = ["\n---\n", "\n\n", "\n", ". ", " ", ""]
_TABLES = ["\n===", "\n---", "\n\n", "\n", " ", ""]

_TYPE_PROFILES: dict[str, Tuple[float, float, List[str]]] = {
    "pdf": (0.83, 0.20, _PROSE),
    "docx": (0.83, 0.20, _PROSE),
    "html": (0.83, 0.20, _PROSE),
    "pptx": (0.67, 0.18, _SLIDES),
    "xlsx": (0.83, 0.15, _TABLES),
    "csv": (0.83, 0.15, _TABLES),
}
_DEFAULT_PROFILE: Tuple[float, float, List[str]] = (0.75, 0.20, _PROSE)

# Length thresholds (in characters of the whole document) for scaling.
_LARGE_DOC_CHARS = 100_000
_SMALL_DOC_CHARS = 5_000
_MIN_CHUNK_TOKENS = 64
_MIN_OVERLAP_TOKENS = 10


# PDF extraction writes "--- Page N ---" before each page's text.
_PAGE_MARKER = re.compile(r"^--- Page (\d+) ---$", re.MULTILINE)


def _page_starts(content: str) -> List[Tuple[int, int]]:
    """(character offset, page number) of every page marker, in order."""
    return [(m.start(), int(m.group(1))) for m in _PAGE_MARKER.finditer(content)]


def _page_at(page_starts: List[Tuple[int, int]], offset: int) -> Optional[int]:
    """Page containing character *offset* (the last marker at or before it)."""
    if not page_starts:
        return None
    index = bisect.bisect_right([start for start, _ in page_starts], offset) - 1
    return page_starts[index][1] if index >= 0 else page_starts[0][1]


class AdaptiveChunkingStrategy:
    """Create context-aware chunks with importance scoring."""

    @staticmethod
    def get_adaptive_params(
        content: str, doc_type: str, max_tokens: Optional[int] = None
    ) -> Tuple[int, int, List[str]]:
        """Return ``(chunk_size, overlap, separators)``; sizes are in tokens.

        Large documents get bigger chunks (fewer vectors), small documents get
        smaller ones (finer-grained hits) - but never above *max_tokens*.
        """
        ceiling = max_tokens or chunking_config.max_tokens
        size_ratio, overlap_ratio, separators = _TYPE_PROFILES.get(doc_type, _DEFAULT_PROFILE)

        chunk_size = int(ceiling * size_ratio)
        length = len(content)
        if length > _LARGE_DOC_CHARS:
            chunk_size = ceiling
        elif length < _SMALL_DOC_CHARS:
            chunk_size = max(_MIN_CHUNK_TOKENS, chunk_size // 2)

        chunk_size = min(chunk_size, ceiling)
        overlap = max(_MIN_OVERLAP_TOKENS, int(chunk_size * overlap_ratio))
        return chunk_size, overlap, list(separators)

    @staticmethod
    def create_chunks(
        content: str,
        doc_type: str,
        token_counter: Optional[TokenCounter] = None,
        max_tokens: Optional[int] = None,
    ) -> List[Document]:
        """Split *content* into scored ``Document`` chunks.

        *token_counter* measures chunk length; it defaults to the "fast"
        embedder's tokenizer.  Injecting one keeps this class independent of
        any particular model (and lets tests run without loading one).
        """
        count = token_counter or get_default_token_counter()
        chunk_size, overlap, separators = (
            AdaptiveChunkingStrategy.get_adaptive_params(content, doc_type, max_tokens)
        )
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=separators,
            length_function=count,
            add_start_index=True,      # lets us map each chunk to its page
        )
        raw = splitter.create_documents([content])
        page_starts = _page_starts(content)

        scored: List[Document] = []
        last_offset, last_page = 0, None
        for idx, doc in enumerate(raw):
            # LangChain's start_index search assumes chunk_overlap is in
            # characters; ours is in tokens, so it often starts searching past
            # the chunk and reports -1 (about half of all chunks).  So search
            # forward from the previous chunk's start ourselves; failing that,
            # the chunk is on the same page as its predecessor.
            offset = doc.metadata.get("start_index", -1)
            if offset is None or offset < 0:
                probe = doc.page_content.strip()[:80]
                offset = content.find(probe, last_offset) if probe else -1
            if offset >= 0:
                last_offset = offset
                page = _page_at(page_starts, offset)
                page_end = _page_at(page_starts, offset + max(0, len(doc.page_content) - 1))
            else:
                page = page_end = last_page
            last_page = page
            score = AdaptiveChunkingStrategy._importance_score(doc.page_content)
            doc.metadata.update(
                {
                    "chunk_index": idx,
                    "total_chunks": len(raw),
                    "importance_score": score,
                    "content_type": AdaptiveChunkingStrategy._detect_content_type(
                        doc.page_content
                    ),
                    "doc_type": doc_type,
                    "token_count": count(doc.page_content),
                    # 1-based page the chunk starts on, for citations; None
                    # for formats without page markers (DOCX, CSV, HTML...).
                    "page": page,
                    # Last page the chunk reaches (a chunk can span pages).
                    "page_end": page_end,
                }
            )
            scored.append(doc)

        return scored

    # ------------------------------------------------------------------
    # Internal scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _importance_score(text: str) -> float:
        score = 0.5
        heading_re = re.compile(r"^#{1,3}\s|^[A-Z][A-Z\s]{3,}$", re.MULTILINE)
        if heading_re.search(text):
            score += 0.2
        if re.search(r"\d+\.?\d*%|\$\d+|€\d+", text):
            score += 0.15
        keywords = [
            "important",
            "key",
            "critical",
            "summary",
            "conclusion",
            "result",
            "finding",
            "recommendation",
        ]
        if any(kw in text.lower() for kw in keywords):
            score += 0.1
        if len(text) < 50:
            score -= 0.2
        return round(min(1.0, max(0.0, score)), 2)

    @staticmethod
    def _detect_content_type(text: str) -> str:
        if re.search(r"[|].*[|]", text) or "\t" in text:
            return "table"
        if re.search(r"^\s*[-•*]\s", text, re.MULTILINE):
            return "list"
        if re.search(r"^#{1,6}\s", text, re.MULTILINE):
            return "heading"
        return "text"
