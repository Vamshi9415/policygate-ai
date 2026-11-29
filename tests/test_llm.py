"""Gemini client: key rotation and failure handling (offline, fake API clients)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from backend.llm import gemini
from backend.llm.base import LLMError, Message
from backend.llm.gemini import GeminiLLM, RoundRobinKeyManager


def _api_error(code: int, message: str = "boom") -> genai_errors.APIError:
    return genai_errors.APIError(code, {"error": {"code": code, "message": message, "status": "X"}})


def _ok_response(text: str = "pong"):
    part = SimpleNamespace(text=text, function_call=None)
    candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason="STOP")
    return SimpleNamespace(candidates=[candidate],
                           usage_metadata=SimpleNamespace(prompt_token_count=3, candidates_token_count=1))


def make_llm(behaviour: dict[str, object], monkeypatch) -> tuple[GeminiLLM, list[str]]:
    """behaviour: key -> exception to raise, or None for success."""
    used: list[str] = []

    class FakeClient:
        def __init__(self, api_key):
            key = api_key

            async def generate_content(**kwargs):
                used.append(key)
                outcome = behaviour[key]
                if callable(outcome):
                    outcome = outcome()
                if isinstance(outcome, Exception):
                    raise outcome
                return _ok_response()

            async def aclose():
                return None

            self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content), aclose=aclose)

    monkeypatch.setattr(gemini.genai, "Client", FakeClient)
    return GeminiLLM(keys=list(behaviour)), used


MSG = [Message.user("hi")]


async def test_rate_limited_key_rotates_to_the_next(monkeypatch):
    llm, used = make_llm({"k1": _api_error(429), "k2": None}, monkeypatch)
    assert (await llm.generate(MSG)).content == "pong"
    assert used == ["k1", "k2"]


@pytest.mark.parametrize("code,message", [(401, "API key not valid"), (403, "denied"),
                                          (404, "model is no longer available to new users"),
                                          (400, "API key expired. Please renew the API key.")])
async def test_unusable_key_is_skipped_instead_of_poisoning_the_client(monkeypatch, code, message):
    """Regression: a non-429 key failure used to leave the client stuck on the bad key."""
    llm, used = make_llm({"bad": _api_error(code, message), "good": None}, monkeypatch)
    assert (await llm.generate(MSG)).content == "pong"
    used.clear()
    for _ in range(3):
        assert (await llm.generate(MSG)).content == "pong"
    assert used == ["good", "good", "good"], "the bad key must not be retried while it is cooling down"


async def test_working_key_stays_current_after_dead_keys(monkeypatch):
    """The live scenario: good keys rate-limit, then a run of dead keys follows."""
    state = {"limited": True}
    llm, used = make_llm({
        "good": lambda: _api_error(429) if state["limited"] else None,
        "dead1": _api_error(404), "dead2": _api_error(404), "dead3": _api_error(401),
    }, monkeypatch)
    with pytest.raises(LLMError, match="No usable Gemini API key"):
        await llm.generate(MSG)
    assert sorted(used) == ["dead1", "dead2", "dead3", "good"], "each key tried exactly once"

    used.clear()                                  # still limited: only the rate-limited key is re-tried
    with pytest.raises(LLMError):
        await llm.generate(MSG)
    assert used == ["good"], "permanently unusable keys must not be re-tried on every request"

    state["limited"] = False                      # rate limit clears
    monkeypatch.setattr(gemini, "RATE_LIMIT_COOLDOWN_SECONDS", 0.0)
    llm._cooldown_until["good"] = 0.0
    used.clear()
    assert (await llm.generate(MSG)).content == "pong"
    assert used == ["good"], "recovered without touching the dead keys"


async def test_all_keys_cooling_down_are_still_attempted(monkeypatch):
    llm, used = make_llm({"k1": _api_error(429), "k2": _api_error(429)}, monkeypatch)
    with pytest.raises(LLMError):
        await llm.generate(MSG)
    used.clear()
    with pytest.raises(LLMError):
        await llm.generate(MSG)
    assert sorted(used) == ["k1", "k2"], "requests are not refused outright when every key is cooling"


@pytest.mark.parametrize("code", [400, 422])
async def test_request_level_errors_are_not_retried_on_other_keys(monkeypatch, code):
    llm, used = make_llm({"k1": _api_error(code, "invalid argument: bad schema"), "k2": None}, monkeypatch)
    with pytest.raises(LLMError, match="Gemini request failed"):
        await llm.generate(MSG)
    assert used == ["k1"]


async def test_error_summary_does_not_contain_keys(monkeypatch):
    llm, _ = make_llm({"SECRETKEY-AAAA": _api_error(401), "SECRETKEY-BBBB": _api_error(404)}, monkeypatch)
    with pytest.raises(LLMError) as info:
        await llm.generate(MSG)
    assert "SECRETKEY" not in str(info.value)
    assert "1 unusable (HTTP 401)" in str(info.value) and "1 unusable (HTTP 404)" in str(info.value)


def test_model_is_configurable(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "some-other-model")
    assert GeminiLLM(keys=["k"]).model == "some-other-model"
    monkeypatch.delenv("GEMINI_MODEL")
    assert GeminiLLM(keys=["k"]).model == gemini.DEFAULT_MODEL
    assert GeminiLLM(keys=["k"], model="explicit").model == "explicit"


def test_key_manager_dedupes_explicit_keys():
    m = RoundRobinKeyManager([" a", "b", "a", "", "c "])
    assert m.keys == ["a", "b", "c"]


async def test_hung_provider_call_times_out(monkeypatch):
    import asyncio

    async def never():
        await asyncio.sleep(60)

    llm, used = make_llm({"k1": None}, monkeypatch)
    llm.request_timeout = 0.2

    class Hung:
        def __init__(self, api_key):
            async def generate_content(**kwargs):
                await never()
            self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

    llm._clients["k1"] = Hung("k1")
    with pytest.raises(LLMError, match="timed out"):
        await asyncio.wait_for(llm.generate(MSG), 5)

# --- Fix 1 / Fix 4 (docs/FIXES_NOTES.md) ------------------------------------

def test_default_model_is_not_the_deprecated_one():
    # gemini-2.5-flash is auto-routed to gemini-3.5-flash-lite from 2026-12-01.
    assert gemini.DEFAULT_MODEL != "gemini-2.5-flash"


def test_usage_counts_thinking_tokens_as_output():
    meta = SimpleNamespace(
        prompt_token_count=1000,          # includes the cached 600
        cached_content_token_count=600,
        tool_use_prompt_token_count=50,
        candidates_token_count=200,
        thoughts_token_count=300,         # billed as output, not in candidates
    )
    usage = gemini.usage_from_metadata(meta)
    assert usage.input_tokens == 1050
    assert usage.output_tokens == 500
    assert usage.cached_input_tokens == 600
    assert usage.reasoning_tokens == 300
    assert usage.total_tokens == 1550


def test_usage_tolerates_missing_metadata():
    assert gemini.usage_from_metadata(None).total_tokens == 0
    partial = gemini.usage_from_metadata(SimpleNamespace(prompt_token_count=5, candidates_token_count=None))
    assert (partial.input_tokens, partial.output_tokens) == (5, 0)


def test_usage_addition_keeps_breakdowns():
    from backend.llm.base import Usage
    total = Usage(10, 5, 4, 2) + Usage(1, 1, 1, 1)
    assert (total.input_tokens, total.output_tokens, total.cached_input_tokens, total.reasoning_tokens) == (11, 6, 5, 3)


def test_thinking_level_is_optional_and_validated(monkeypatch):
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    assert GeminiLLM(keys=["k"]).thinking_level is None
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "LOW")
    assert GeminiLLM(keys=["k"]).thinking_level == "low"
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "turbo")
    assert GeminiLLM(keys=["k"]).thinking_level is None


def test_reloaded_tool_calls_get_placeholder_thought_signature():
    """Gemini 3 rejects current-turn function calls without a signature."""
    from backend.llm.base import ToolCall
    llm = GeminiLLM(keys=["k"])
    history = [
        Message.user("weather?"),
        Message.assistant(tool_calls=[ToolCall("c1", "get_weather", {"city": "X"})]),  # no raw
        Message.tool_result("c1", "get_weather", "sunny"),
    ]
    contents, _ = llm._build_contents(history)
    call_part = contents[1].parts[0]
    assert call_part.thought_signature == gemini.MISSING_THOUGHT_SIGNATURE
    assert contents[2].role == "user"   # Gemini 3 rejects role "tool"


# --- Round-robin across the key pool -----------------------------------------

async def test_calls_rotate_across_all_healthy_keys(monkeypatch):
    """Each call starts on the next key - not "stick to the one that works"."""
    llm, used = make_llm({"k1": None, "k2": None, "k3": None}, monkeypatch)
    for _ in range(6):
        assert (await llm.generate(MSG)).content == "pong"
    assert used == ["k1", "k2", "k3", "k1", "k2", "k3"]


async def test_round_robin_stays_even_while_a_key_is_cooling(monkeypatch):
    """A cooling key's turns must not all land on its neighbour."""
    llm, used = make_llm({"k1": None, "bad": _api_error(401, "API key not valid"), "k3": None}, monkeypatch)
    await llm.generate(MSG)
    await llm.generate(MSG)            # hits "bad", fails over to k3, "bad" now cooling
    assert used == ["k1", "bad", "k3"]
    used.clear()
    for _ in range(6):
        await llm.generate(MSG)
    assert "bad" not in used
    assert used.count("k1") == used.count("k3") == 3


async def test_concurrent_calls_start_on_different_keys(monkeypatch):
    import asyncio
    llm, used = make_llm({"k1": None, "k2": None, "k3": None}, monkeypatch)
    await asyncio.gather(*(llm.generate(MSG) for _ in range(3)))
    assert sorted(used) == ["k1", "k2", "k3"]


def test_key_manager_turns_advance():
    m = RoundRobinKeyManager(["a", "b", "c"])
    assert [m.next_turn() for _ in range(4)] == [0, 1, 2, 3]



# --- Batch A: transient 5xx retry + fallback models ---------------------------

@pytest.fixture
def no_backoff(monkeypatch):
    monkeypatch.setattr(gemini, "TRANSIENT_BACKOFF_BASE_SECONDS", 0.0)


async def test_overloaded_model_is_retried_on_another_key(monkeypatch, no_backoff):
    llm, used = make_llm({"k1": _api_error(503, "high demand"), "k2": None}, monkeypatch)
    response = await llm.generate(MSG)
    assert response.content == "pong" and used == ["k1", "k2"]
    assert "k1" not in llm._cooldown_until, "a 5xx is not the key's fault - no cooldown"


async def test_persistent_overload_falls_back_to_next_model(monkeypatch, no_backoff):
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "backup-model")
    calls = []

    class FakeClient:
        def __init__(self, api_key):
            async def generate_content(model, **kwargs):
                calls.append(model)
                if model != "backup-model":
                    raise _api_error(503, "high demand")
                return _ok_response()

            async def aclose():
                return None

            self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content),
                                       aclose=aclose)

    monkeypatch.setattr(gemini.genai, "Client", FakeClient)
    llm = GeminiLLM(keys=["k1", "k2", "k3", "k4"], model="primary")
    response = await llm.generate(MSG)
    assert response.content == "pong" and response.model == "backup-model"
    assert calls == ["primary"] * llm.transient_attempts + ["backup-model"]


async def test_overload_everywhere_raises_a_clear_error(monkeypatch, no_backoff):
    llm, _ = make_llm({"k1": _api_error(503), "k2": _api_error(504), "k3": _api_error(500)}, monkeypatch)
    with pytest.raises(LLMError, match="temporarily overloaded"):
        await llm.generate(MSG)


async def test_overload_with_fewer_keys_than_attempts(monkeypatch, no_backoff):
    llm, used = make_llm({"only": _api_error(503)}, monkeypatch)
    with pytest.raises(LLMError, match="temporarily overloaded"):
        await llm.generate(MSG)
    assert used == ["only"]


async def test_mixed_rate_limit_and_overload_still_counts_as_overload(monkeypatch, no_backoff):
    """Validator finding: one 429 in the pool must not mask a model overload."""
    llm, _ = make_llm({"k1": _api_error(429), "k2": _api_error(503)}, monkeypatch)
    with pytest.raises(LLMError, match="temporarily overloaded"):
        await llm.generate(MSG)


async def test_no_backoff_sleep_after_the_last_key(monkeypatch):
    import asyncio
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    llm, _ = make_llm({"only": _api_error(503)}, monkeypatch)
    with pytest.raises(LLMError):
        await llm.generate(MSG)
    assert sleeps == [], "nothing left to try - sleeping would only add latency"


def test_fallback_model_never_receives_another_models_raw_turn():
    from backend.llm.base import ToolCall
    llm = GeminiLLM(keys=["k"], model="primary")
    raw_turn = object()   # stands in for model A's native Content
    call = ToolCall("c1", "t", {})
    history = [Message.user("q"), Message.assistant(tool_calls=[call], raw=raw_turn, model="primary")]
    same, _ = llm._build_contents(history, "primary")
    other, _ = llm._build_contents(history, "fallback")
    assert same[1] is raw_turn
    assert other[1] is not raw_turn
    assert other[1].parts[0].thought_signature == gemini.MISSING_THOUGHT_SIGNATURE
