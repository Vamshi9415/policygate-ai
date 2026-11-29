# backend/core/text_ranking.py
"""
Tiny keyword relevance ranking (BM25), shared by the memory server and tool
selection.  Pure Python on purpose: the corpora are small (hundreds of short
items), and avoiding numpy keeps stdio MCP servers fast to start; importing
numpy stalled one on Windows.
"""
from __future__ import annotations

import math
import re

# Python's \w does not match combining marks (Unicode categories Mn/Mc), so
# on its own it splits Telugu or Hindi words into single consonants
# ("తెలుగు" -> "త", "ల", "గ").  Indic blocks (U+0900-U+0DFF) and combining
# diacritics (U+0300-U+036F) are therefore added explicitly.
_TOKEN_RE = re.compile(r"[\w\u0300-\u036F\u0900-\u0DFF]+")


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def bm25_scores(docs: list[list[str]], query: list[str], k1: float = 1.2, b: float = 0.75) -> list[float]:
    """Okapi BM25 with Lucene's IDF, log(1 + (N - n + 0.5) / (n + 0.5)).

    Lucene's IDF is always positive; the classic formula is 0 for a term in
    half of the documents, so with two documents nothing would ever match.
    """
    n_docs = len(docs)
    if not n_docs:
        return []
    avg_len = sum(len(d) for d in docs) / n_docs or 1.0
    df: dict[str, int] = {}
    for doc in docs:
        for term in set(doc):
            df[term] = df.get(term, 0) + 1
    scores = []
    for doc in docs:
        tf: dict[str, int] = {}
        for term in doc:
            tf[term] = tf.get(term, 0) + 1
        score = 0.0
        for term in set(query):
            if term not in tf:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            score += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * len(doc) / avg_len))
        scores.append(score)
    return scores
