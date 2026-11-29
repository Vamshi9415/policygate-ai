"""Token counting for chunk sizing.

Why this module exists
----------------------
Embedding models read a fixed number of *tokens*, not characters.
``all-MiniLM-L6-v2`` (DocRAG's "fast" embedder) truncates everything after
256 word-pieces.  Chunks used to be sized in characters (1,500 chars is about
400 tokens of English), so the tail of most chunks was never embedded and
could never be found by vector search.  See docs/FIXES_NOTES.md (Fix 2).

Chunks are therefore measured with the embedder's own tokenizer.  If that
tokenizer cannot be loaded (offline machine without a cached model, missing
``transformers``), a conservative character heuristic is used instead.  For
ordinary prose it *over*-estimates tokens, so a fallback chunk errs on the
side of being too short rather than being truncated.

Single responsibility: this module only answers "how many tokens is this
text?".  It knows nothing about splitting, documents or retrieval.
"""

from __future__ import annotations

import math
import threading
from typing import Callable, Optional

from mcp_server.core.config import model_config
from mcp_server.core.logging import get_logger

logger = get_logger("token_counter")

TokenCounter = Callable[[str], int]
"""Anything that maps text to a token count.  Injected into the chunker so
tests (and alternative embedders) can supply their own."""

# English word-piece text measures about 3.8 chars/token (measured on DocRAG
# sample text).  Dividing by 2.5 over-estimates the count for typical prose,
# which is the safe direction for staying under an embedder's input limit.
# Not a guarantee: digit-, symbol- or CJK-heavy text can tokenize denser.
_HEURISTIC_CHARS_PER_TOKEN = 2.5

_lock = threading.Lock()
_default_counter: Optional[TokenCounter] = None


def heuristic_token_count(text: str) -> int:
    """Pessimistic token estimate used when no tokenizer is available."""
    return math.ceil(len(text) / _HEURISTIC_CHARS_PER_TOKEN) if text else 0


def _load_tokenizer(model_name: str):
    from transformers import AutoTokenizer  # heavy import, kept lazy

    try:
        # The embedding model is normally already downloaded, so try the local
        # cache first: it loads in milliseconds and needs no network.
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name)


def build_tokenizer_counter(model_name: str) -> TokenCounter:
    """Return a counter backed by *model_name*'s tokenizer.

    Special tokens ([CLS]/[SEP]) are not counted here; callers leave
    headroom for them in their token limit.
    """
    tokenizer = _load_tokenizer(model_name)

    def count(text: str) -> int:
        if not text:
            return 0
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count


def get_default_token_counter() -> TokenCounter:
    """Process-wide counter for the "fast" embedder, built once, thread-safe.

    Falls back to :func:`heuristic_token_count` (and logs why) if the
    tokenizer cannot be loaded.
    """
    global _default_counter
    if _default_counter is not None:
        return _default_counter
    with _lock:
        if _default_counter is None:
            try:
                _default_counter = build_tokenizer_counter(model_config.embedding_fast)
                logger.info(
                    "token_counter.ready",
                    extra={"detail": f"tokenizer={model_config.embedding_fast}"},
                )
            except Exception as exc:
                logger.warning(
                    "token_counter.fallback_heuristic",
                    extra={"error_detail": str(exc)},
                )
                _default_counter = heuristic_token_count
    return _default_counter
