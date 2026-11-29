# backend/agent/tool_selection.py
"""
Tool selection: offer the model only the tools relevant to this turn.

Every tool definition (name, description, JSON schema) is sent on every LLM
call.  With many tools this costs tokens, and providers report that tool
choice gets *less accurate* beyond about 20-30 tools.  The model gets
confused between similar ones.

``ToolSelector`` keeps the full list while it is small (the default), and
above ``max_tools`` keeps:

1. **pinned** tools that must always be available (e.g. document listing
   and search, memory recall), and
2. the best keyword matches (BM25) between the user's message and each
   tool's name + description.

Selection is computed once per user turn, not per step, and keeps the
registry's order, so the prefix is stable *within* a turn.  **Trade-off:**
tool definitions come before the history, so once selection is active (more
than ``max_tools`` tools) the selected list usually differs between turns,
and the provider's prompt cache misses from the tools onward.  Selection
deliberately trades cache hits for tool-choice accuracy, which is why it is
off until the tool count is large.
See docs/FIXES_NOTES.md (Batch E).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..core.text_ranking import bm25_scores, tokens
from ..llm.base import ToolSpec

DEFAULT_MAX_TOOLS = 30
DEFAULT_PINNED = (
    "docrag.list_documents",
    "docrag.search_documents",
    "docrag.retrieve_chunks",
    "memory.recall",
    "agent.research",
)


@dataclass(frozen=True)
class ToolSelector:
    max_tools: int = DEFAULT_MAX_TOOLS
    pinned: tuple[str, ...] = DEFAULT_PINNED

    def select(self, specs: list[ToolSpec], query: str) -> list[ToolSpec]:
        if len(specs) <= self.max_tools:
            return specs
        keep = {s.name for s in specs if s.name in self.pinned}
        budget = max(0, self.max_tools - len(keep))
        candidates = [s for s in specs if s.name not in keep]
        if budget and candidates:
            docs = [tokens(f"{s.name.replace('.', ' ').replace('_', ' ')} {s.description}")
                    for s in candidates]
            scores = bm25_scores(docs, tokens(query))
            ranked = sorted(zip(scores, range(len(candidates))), key=lambda p: (-p[0], p[1]))
            keep |= {candidates[i].name for score, i in ranked[:budget] if score > 0}
        return [s for s in specs if s.name in keep]     # registry order: stable prefix
