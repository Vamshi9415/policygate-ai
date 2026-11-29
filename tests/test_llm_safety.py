"""Gemini safety settings (Batch C, docs/FIXES_NOTES.md)."""
from __future__ import annotations

from types import SimpleNamespace

from backend.llm import gemini
from backend.llm.gemini import GeminiLLM


def test_safety_filters_are_on_by_default(monkeypatch):
    monkeypatch.delenv("GEMINI_SAFETY_THRESHOLD", raising=False)
    llm = GeminiLLM(keys=["k"])
    assert llm.safety_threshold == "BLOCK_ONLY_HIGH"
    settings = gemini._safety_settings(llm.safety_threshold)
    assert len(settings) == len(gemini.SAFETY_CATEGORIES)


def test_safety_can_be_turned_off_or_tightened(monkeypatch):
    monkeypatch.setenv("GEMINI_SAFETY_THRESHOLD", "off")
    assert gemini._safety_settings(GeminiLLM(keys=["k"]).safety_threshold) is None
    monkeypatch.setenv("GEMINI_SAFETY_THRESHOLD", "block_medium_and_above")
    assert GeminiLLM(keys=["k"]).safety_threshold == "BLOCK_MEDIUM_AND_ABOVE"
    monkeypatch.setenv("GEMINI_SAFETY_THRESHOLD", "nonsense")
    assert GeminiLLM(keys=["k"]).safety_threshold == gemini.DEFAULT_SAFETY_THRESHOLD


def test_blocked_prompt_becomes_a_clear_refusal():
    llm = GeminiLLM(keys=["k"])
    response = SimpleNamespace(candidates=[], usage_metadata=None,
                               prompt_feedback=SimpleNamespace(block_reason=SimpleNamespace(name="SAFETY")))
    parsed = llm._parse_response(response)
    assert parsed.content == gemini.SAFETY_BLOCKED_REPLY and not parsed.tool_calls


def test_blocked_answer_becomes_a_clear_refusal():
    llm = GeminiLLM(keys=["k"])
    candidate = SimpleNamespace(content=None, finish_reason=SimpleNamespace(name="PROHIBITED_CONTENT"))
    parsed = llm._parse_response(SimpleNamespace(candidates=[candidate], usage_metadata=None,
                                                 prompt_feedback=None))
    assert parsed.content == gemini.SAFETY_BLOCKED_REPLY


def test_normal_answer_is_untouched():
    llm = GeminiLLM(keys=["k"])
    part = SimpleNamespace(text="hello", function_call=None)
    candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]),
                                finish_reason=SimpleNamespace(name="STOP"))
    parsed = llm._parse_response(SimpleNamespace(candidates=[candidate], usage_metadata=None,
                                                 prompt_feedback=None))
    assert parsed.content == "hello"
