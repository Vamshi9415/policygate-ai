# backend/llm/gemini.py
from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .base import BaseLLMClient, LLMError, LLMResponse, Message, ToolCall, ToolSpec, Usage

logger = logging.getLogger(__name__)

# Pinned explicitly.  gemini-2.5-flash (the previous default) is deprecated:
# from 2026-12-01 Google silently serves those requests with
# gemini-3.5-flash-lite instead, which changes tool-calling quality and cost
# without any code change here.  Override with the GEMINI_MODEL env var.
# gemini-3.6-flash rather than the newest 3.8: on 2026-11-21 every pooled key
# got 503 "high demand" / 504 from 3.7 and 3.8, while 3.6 answered on all of
# them.  Re-check and bump when capacity settles.  See docs/FIXES_NOTES.md (Fix 1).
DEFAULT_MODEL = "gemini-3.6-flash"

# Optional GEMINI_THINKING_LEVEL.  Gemini 3 models "think" before answering;
# those hidden tokens are billed as output and add latency (measured: a
# one-word reply took ~95 thinking tokens and 17 s at the default level, 7.5 s
# at "minimal").  Unset = provider default.
THINKING_LEVELS = {"minimal", "low", "medium", "high"}

# GEMINI_SAFETY_THRESHOLD: Gemini's adjustable content filters are OFF by
# default on 2.5+/3.x models, so without this the platform had no
# provider-side content filter at all.  Default BLOCK_ONLY_HIGH blocks only
# clearly harmful content (a business-document assistant must still be able
# to discuss, say, security incidents).  OFF restores the provider default.
SAFETY_THRESHOLDS = {"BLOCK_LOW_AND_ABOVE", "BLOCK_MEDIUM_AND_ABOVE", "BLOCK_ONLY_HIGH",
                     "BLOCK_NONE", "OFF"}
DEFAULT_SAFETY_THRESHOLD = "BLOCK_ONLY_HIGH"
SAFETY_CATEGORIES = ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                     "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")
# Finish / block reasons that mean "the provider refused", not "no answer".
_SAFETY_STOPS = {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "JAILBREAK",
                 "MODEL_ARMOR", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT"}
SAFETY_BLOCKED_REPLY = (
    "I can't help with that request: it was blocked by the content safety filter."
)


def _safety_settings(threshold: str) -> list[types.SafetySetting] | None:
    if threshold == "OFF":
        return None
    return [types.SafetySetting(category=category, threshold=threshold)
            for category in SAFETY_CATEGORIES]


def _enum_name(value: Any) -> str:
    name = getattr(value, "name", None) or str(value or "")
    return name.rsplit(".", 1)[-1].upper()


# Placeholder Google documents for function calls whose real thought signature
# is unavailable (history not produced by this exact model session).
MISSING_THOUGHT_SIGNATURE = b"skip_thought_signature_validator"

# How long a key is skipped after it fails, by failure kind (seconds).
# Rate limits clear quickly; an invalid / unauthorised key, or one whose
# project cannot use the configured model, will not fix itself soon.
RATE_LIMIT_COOLDOWN_SECONDS = 30.0
UNUSABLE_KEY_COOLDOWN_SECONDS = 3600.0

# Upper bound for one provider call.  Without it a stalled connection would
# hold the chat request (and its conversation) open indefinitely.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 90.0


def _error_status(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return status if isinstance(status, int) else None


def _is_rate_limit(exc: Exception) -> bool:
    return _error_status(exc) == 429 or "ResourceExhausted" in type(exc).__name__


# Provider-side failures ("model is experiencing high demand", gateway
# timeouts).  Not the request's fault and not the key's fault: worth a short
# retry, then a fallback model.
TRANSIENT_STATUS_CODES = frozenset({500, 502, 503, 504})
DEFAULT_TRANSIENT_ATTEMPTS = 3          # per model, each on a different key
TRANSIENT_BACKOFF_BASE_SECONDS = 1.0    # 1 s, 2 s, 4 s ... capped below
TRANSIENT_BACKOFF_MAX_SECONDS = 8.0


def _is_transient(exc: Exception) -> bool:
    return _error_status(exc) in TRANSIENT_STATUS_CODES


def _transient_backoff(failures_so_far: int) -> float:
    return min(TRANSIENT_BACKOFF_MAX_SECONDS,
               TRANSIENT_BACKOFF_BASE_SECONDS * 2 ** (failures_so_far - 1))


class _ModelOverloaded(Exception):
    """Internal: this model kept returning 5xx; try the next fallback model."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def _is_key_specific(exc: Exception) -> bool:
    """True when the failure is about *this key* rather than the request.

    401/403: key invalid or not authorised.  404: the key's project cannot
    use the configured model (e.g. the model is closed to newer projects).
    400 only when the API says the key itself is invalid.  None of these can
    succeed on retry with the same key, but another key in the pool may work.
    """
    status = _error_status(exc)
    if status in (401, 403, 404):
        return True
    return status == 400 and "API key" in str(exc)

def _count(meta: Any, field_name: str) -> int:
    value = getattr(meta, field_name, None)
    return value if isinstance(value, int) and value > 0 else 0


def usage_from_metadata(meta: Any) -> Usage:
    """Translate Gemini ``usage_metadata`` into a billing-accurate ``Usage``.

    Gemini reports usage in several separate counters:

      prompt_token_count          input tokens, *including* cached ones
      cached_content_token_count  the cached subset of the prompt (billed at
                                  a discount, but still input)
      tool_use_prompt_token_count input added by server-side tool use
      candidates_token_count      visible output text / function calls
      thoughts_token_count        hidden "thinking" tokens - billed as
                                  OUTPUT, but NOT included in candidates

    Reading only prompt + candidates (as this client used to) silently drops
    every thinking token, so on thinking models the budget engine undercounted
    spend.  See docs/FIXES_NOTES.md (Fix 4).
    """
    if meta is None:
        return Usage()
    return Usage(
        input_tokens=_count(meta, "prompt_token_count") + _count(meta, "tool_use_prompt_token_count"),
        output_tokens=_count(meta, "candidates_token_count") + _count(meta, "thoughts_token_count"),
        cached_input_tokens=_count(meta, "cached_content_token_count"),
        reasoning_tokens=_count(meta, "thoughts_token_count"),
    )


# Keys Gemini's schema validator rejects - strip them before sending.
UNSUPPORTED_SCHEMA_KEYS = {"$schema", "additionalProperties", "title"}


def sanitize_schema(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema
    cleaned = {k: v for k, v in schema.items() if k not in UNSUPPORTED_SCHEMA_KEYS}
    if isinstance(cleaned.get("properties"), dict):
        cleaned["properties"] = {
            name: sanitize_schema(prop)
            for name, prop in cleaned["properties"].items()
        }
    if "items" in cleaned:
        cleaned["items"] = sanitize_schema(cleaned["items"])
    return cleaned


# -------------------------------------------------------------------------
# Round-robin API key manager
# -------------------------------------------------------------------------

class RoundRobinKeyManager:
    """
    Owns the pool of Gemini API keys and hands out round-robin turns.

    Construction:
        manager = RoundRobinKeyManager()           # reads env vars automatically
        manager = RoundRobinKeyManager(["k1","k2"]) # explicit list

    Environment variable resolution (in priority order):
        1. GEMINI_API_KEY_1, GEMINI_API_KEY_2, ... GEMINI_API_KEY_N
        2. GEMINI_API_KEYS  (comma-separated: "k1,k2,k3")
        3. GEMINI_API_KEY   (single key fallback)

    Usage:
        manager.keys         # the pool, configured order, duplicates removed
        manager.next_turn()  # 0, 1, 2, ... - one per LLM call

    The manager only counts turns.  *Which* key a turn maps to is decided by
    the client, which knows which keys are cooling down (GeminiLLM._keys_to_try):
    turn N picks the (N mod ready)-th *available* key, so load stays even even
    while some keys are rate-limited or dead.
    """

    def __init__(self, keys: list[str] | None = None) -> None:
        resolved = self._dedupe(keys) if keys else self._resolve_from_env()

        if not resolved:
            raise ValueError(
                "No Gemini API keys found. Set GEMINI_API_KEY, "
                "GEMINI_API_KEYS (comma-separated), or "
                "GEMINI_API_KEY_1 / GEMINI_API_KEY_2 / ... in your environment."
            )

        self._keys: list[str] = resolved
        self._turn = 0

        logger.info(
            "RoundRobinKeyManager initialised with %d key(s): [%s]",
            len(self._keys),
            ", ".join(f"...{k[-4:]}" for k in self._keys),  # log only last 4 chars
        )

    @staticmethod
    def _dedupe(keys: list[str]) -> list[str]:
        """Strip, drop blanks and duplicates, keep order.  A key listed twice
        would otherwise get two turns per cycle."""
        seen: set[str] = set()
        out: list[str] = []
        for key in keys:
            key = key.strip()
            if key and key not in seen:
                seen.add(key)
                out.append(key)
        return out

    # ------------------------------------------------------------------
    # Key resolution helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_from_env() -> list[str]:
        """
        Tries three env-var conventions in order:
          1. GEMINI_API_KEY_1 … GEMINI_API_KEY_N   (numbered, stops at first gap)
          2. GEMINI_API_KEYS                        (comma-separated single var)
          3. GEMINI_API_KEY                         (plain single key)
        Returns a deduplicated list preserving order.
        """
        seen: set[str] = set()
        keys: list[str] = []

        def _add(k: str) -> None:
            k = k.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)

        # 1. Numbered vars
        idx = 1
        while True:
            val = os.getenv(f"GEMINI_API_KEY_{idx}")
            if not val:
                break
            _add(val)
            idx += 1

        # 2. Comma-separated var
        multi = os.getenv("GEMINI_API_KEYS", "")
        for part in multi.split(","):
            _add(part)

        # 3. Plain single var
        single = os.getenv("GEMINI_API_KEY", "")
        _add(single)

        return keys

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def count(self) -> int:
        return len(self._keys)

    @property
    def keys(self) -> list[str]:
        """The pool, in configured order (a copy - callers cannot mutate it)."""
        return list(self._keys)

    def next_turn(self) -> int:
        """Return this call's turn number and advance.  It never awaits, so
        under asyncio concurrent calls always get distinct turns."""
        turn = self._turn
        self._turn += 1
        return turn


# -------------------------------------------------------------------------
# Gemini LLM client with round-robin key rotation
# -------------------------------------------------------------------------

class GeminiLLM(BaseLLMClient):
    """
    Gemini client that spreads calls across multiple API keys, round-robin.

    On each call to generate():
      - Starts on the next key in the pool (call 1 -> key 1, call 2 -> key 2,
        ...), so every key's free-tier quota is used evenly.
      - On 429 (rate limit) or a key-specific failure (401/403/404, invalid
        key): puts that key in cooldown and fails over to the next one.
        Each key is tried at most once per call, so total quota exhaustion
        raises LLMError cleanly rather than looping forever.
      - Keys in cooldown are skipped by later calls until it expires.
      - On a request-level error (bad schema, safety block, 5xx): raises
        LLMError immediately - another key would not help.
    """

    def __init__(
        self,
        keys: list[str] | None = None,
        model: str | None = None,
        system_instr: str | None = None,
    ) -> None:
        self._key_manager = RoundRobinKeyManager(keys)
        self.model = model or os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
        try:
            self.request_timeout = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "") or DEFAULT_REQUEST_TIMEOUT_SECONDS)
        except ValueError:
            self.request_timeout = DEFAULT_REQUEST_TIMEOUT_SECONDS
        # key -> monotonic time before which the key is skipped
        self._cooldown_until: dict[str, float] = {}
        # keys cooling down because they are unusable (not merely rate-limited)
        self._unusable: set[str] = set()
        self.system_instruction = system_instr
        level = os.getenv("GEMINI_THINKING_LEVEL", "").strip().lower()
        if level and level not in THINKING_LEVELS:
            logger.warning("Ignoring unknown GEMINI_THINKING_LEVEL=%r (use one of %s).",
                           level, sorted(THINKING_LEVELS))
            level = ""
        self.thinking_level: str | None = level or None
        threshold = os.getenv("GEMINI_SAFETY_THRESHOLD", "").strip().upper() or DEFAULT_SAFETY_THRESHOLD
        if threshold not in SAFETY_THRESHOLDS:
            logger.warning("Ignoring unknown GEMINI_SAFETY_THRESHOLD=%r (use one of %s).",
                           threshold, sorted(SAFETY_THRESHOLDS))
            threshold = DEFAULT_SAFETY_THRESHOLD
        self.safety_threshold = threshold
        # GEMINI_FALLBACK_MODELS: comma-separated models tried, in order, only
        # when the primary is overloaded (5xx).  Keep them in the same family
        # as the primary (e.g. other gemini-3.x flash models): a conversation
        # replays provider turns, and another family may reject them.
        self.fallback_models: list[str] = [
            m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()
        ]
        try:
            attempts = int(os.getenv("GEMINI_TRANSIENT_ATTEMPTS", "") or DEFAULT_TRANSIENT_ATTEMPTS)
        except ValueError:
            attempts = DEFAULT_TRANSIENT_ATTEMPTS
        self.transient_attempts = max(1, attempts)
        # One genai.Client per key, built lazily and cached.
        self._clients: dict[str, genai.Client] = {}

    def _client_for(self, key: str) -> genai.Client:
        """Return (or create and cache) a genai.Client for the given key."""
        if key not in self._clients:
            self._clients[key] = genai.Client(api_key=key)
        return self._clients[key]

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        _, system_instruction = self._build_contents(messages, self.model)

        config_kwargs: dict[str, Any] = {}
        if system_instruction or self.system_instruction:
            config_kwargs["system_instruction"] = system_instruction or self.system_instruction

        if self.thinking_level:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)

        safety = _safety_settings(self.safety_threshold)
        if safety:
            config_kwargs["safety_settings"] = safety

        if tools:
            config_kwargs["tools"] = [self._build_tool(tools)]
            config_kwargs["automatic_function_calling"] = (
                types.AutomaticFunctionCallingConfig(disable=True)
            )

        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        # Primary model first, then any configured fallbacks - but a fallback
        # is used only when the model itself is overloaded (5xx), never for a
        # bad request, a rate limit or a dead key.
        last_overload: _ModelOverloaded | None = None
        for index, model in enumerate(self._models_to_try()):
            try:
                contents, _ = self._build_contents(messages, model)
                response = await self._generate_with_key_pool(model, contents, config)
            except _ModelOverloaded as exc:
                last_overload = exc
                logger.warning("Gemini model %s is overloaded (%s).", model, exc.detail)
                continue
            if index:
                logger.warning("Request served by fallback model %s (primary %s overloaded).",
                               model, self.model)
            parsed = self._parse_response(response)
            parsed.model = model
            return parsed

        assert last_overload is not None
        tried = ", ".join(self._models_to_try())
        raise LLMError(
            f"Gemini is temporarily overloaded (tried {tried}); please try again shortly. "
            f"Last error: {last_overload.detail}"
        ) from last_overload.__cause__

    def _models_to_try(self) -> list[str]:
        return [self.model] + [m for m in self.fallback_models if m != self.model]

    async def _generate_with_key_pool(
        self, model: str, contents: list[types.Content], config: Any
    ) -> Any:
        """One model, across the key pool.  Returns the raw provider response.

        Raises:
            _ModelOverloaded: the model returned 5xx on ``transient_attempts``
                keys in a row (with a short backoff between) - the caller may
                try a fallback model.
            LLMError: a request-level error (bad schema, safety block, ...),
                a timeout, or no usable key left.

        A client-side timeout (``request_timeout``) is *not* retried: it already
        cost the full timeout once, and retrying would multiply worst-case
        latency.  A server-side 504 is retried like any other 5xx.

        Key handling (unchanged): each key is tried at most once; a 429 cools
        the key for RATE_LIMIT_COOLDOWN_SECONDS, a key-specific failure
        (401/403/404/invalid key) for UNUSABLE_KEY_COOLDOWN_SECONDS.  A 5xx is
        *not* the key's fault, so it does not cool the key down.
        """
        last_error: Exception | None = None
        failures: dict[str, int] = {}
        transient_failures = 0

        keys = self._keys_to_try(self._key_manager.next_turn())
        for position, key in enumerate(keys):
            client = self._client_for(key)
            try:
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=model,
                        contents=contents,
                        config=config,
                    ),
                    timeout=self.request_timeout,
                )
                # Deliberately no "stick to the key that works": the next call
                # still moves on to the next key (round-robin), see next_turn().
                self._cooldown_until.pop(key, None)
                self._unusable.discard(key)
                return response

            except asyncio.TimeoutError as exc:
                raise LLMError(
                    f"Gemini request timed out after {self.request_timeout:.0f}s (model={model})"
                ) from exc

            except genai_errors.APIError as exc:
                if _is_transient(exc):
                    # "This model is currently experiencing high demand" and
                    # friends: retry a couple of times (another key may land on
                    # healthier capacity), then let the caller fall back.
                    transient_failures += 1
                    last_error = exc
                    if transient_failures >= self.transient_attempts:
                        raise _ModelOverloaded(f"HTTP {_error_status(exc)}") from exc
                    if position + 1 < len(keys):        # no dead time after the last key
                        await asyncio.sleep(_transient_backoff(transient_failures))
                    continue

                rate_limited = _is_rate_limit(exc)
                if not rate_limited and not _is_key_specific(exc):
                    # A problem with the request itself (bad schema, safety
                    # block): another key would not help.
                    raise LLMError(f"Gemini request failed: {exc}") from exc

                cooldown = RATE_LIMIT_COOLDOWN_SECONDS if rate_limited else UNUSABLE_KEY_COOLDOWN_SECONDS
                self._cooldown_until[key] = time.monotonic() + cooldown
                if rate_limited:
                    self._unusable.discard(key)
                else:
                    self._unusable.add(key)
                label = "rate-limited" if rate_limited else f"unusable (HTTP {_error_status(exc)})"
                failures[label] = failures.get(label, 0) + 1
                logger.warning(
                    "Gemini key ...%s is %s - skipping it for %.0fs.", key[-4:], label, cooldown
                )
                last_error = exc

        if transient_failures:
            # Ran out of keys and at least one said "overloaded": that is a
            # model problem (quotas and capacity are per model), so let the
            # caller try a fallback model rather than report a key problem.
            raise _ModelOverloaded(f"HTTP {_error_status(last_error)}") from last_error
        summary = ", ".join(f"{count} {label}" for label, count in failures.items()) or "no keys"
        raise LLMError(
            f"No usable Gemini API key ({summary}; model={model}). Last error: {last_error}"
        ) from last_error

    def _keys_to_try(self, turn: int) -> list[str]:
        """Keys to attempt for one call, each at most once.

        1. Available keys (not cooling down), rotated so this call starts on
           the (turn mod available)-th one.  Rotating over *available* keys -
           not over the whole pool - keeps load even: if it skipped from a
           cooling key to its neighbour, that neighbour would take double turns.
        2. Then rate-limited keys still cooling, soonest-to-recover first
           (their limit may already have cleared).
        Keys known to be unusable are left out until their cooldown expires -
        unless nothing else exists, in which case everything is tried so a
        call is never refused without an attempt.
        """
        keys = self._key_manager.keys
        now = time.monotonic()
        ready = [k for k in keys if self._cooldown_until.get(k, 0.0) <= now]
        for key in ready:
            self._unusable.discard(key)          # cooldown expired: give it another chance
        if ready:
            start = turn % len(ready)
            ready = ready[start:] + ready[:start]
        cooling = sorted(
            (k for k in keys if self._cooldown_until.get(k, 0.0) > now and k not in self._unusable),
            key=lambda k: self._cooldown_until[k],
        )
        if ready or cooling:
            return ready + cooling
        start = turn % len(keys)
        return keys[start:] + keys[:start]

    async def close(self) -> None:
        for client in self._clients.values():
            await client.aio.aclose()
        self._clients.clear()

    # ------------------------------------------------------------------
    # Gemini-specific helpers
    # ------------------------------------------------------------------

    def _build_tool(self, tools: list[ToolSpec]) -> types.Tool:
        declarations = [
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters=sanitize_schema(tool.parameters),  # type: ignore[arg-type]
            )
            for tool in tools
        ]
        return types.Tool(function_declarations=declarations)

    def _build_contents(
        self, messages: list[Message], target_model: str | None = None
    ) -> tuple[list[types.Content], str | None]:
        contents: list[types.Content] = []
        system_instruction: str | None = None

        for message in messages:
            if message.role == "system":
                system_instruction = (
                    f"{system_instruction}\n{message.content}".strip()
                    if system_instruction
                    else message.content
                )
                continue

            if message.role == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=message.content or "")])
                )
                continue

            if message.role == "assistant":
                # Replay the native turn only for the model that produced it:
                # its thought signatures are model-specific, so a fallback
                # model gets the rebuilt turn (placeholder signature) instead.
                if message.raw is not None and (
                    message.model is None or target_model is None or message.model == target_model
                ):
                    contents.append(message.raw)
                    continue
                parts = []
                if message.content:
                    parts.append(types.Part.from_text(text=message.content))
                for call in message.tool_calls:
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                id=call.id, name=call.name, args=call.arguments
                            ),
                            # No native turn to replay (e.g. history reloaded
                            # from Mongo, which stores no provider internals).
                            # Gemini 3 rejects a current-turn function call
                            # without a thought signature; this is Google's
                            # documented placeholder for such history.
                            thought_signature=MISSING_THOUGHT_SIGNATURE,
                        )
                    )
                contents.append(types.Content(role="model", parts=parts))
                continue

            if message.role == "tool":
                response_payload = (
                    {"error": message.content} if message.is_error else {"result": message.content}
                )
                # Function results go back under role "user".  Gemini 2.5
                # tolerated role "tool"; Gemini 3 rejects it with 400
                # "Role 'tool' is not supported".  See docs/FIXES_NOTES.md (Fix 1).
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id=message.tool_call_id,
                                    name=message.name,
                                    response=response_payload,
                                )
                            )
                        ],
                    )
                )
                continue

        return contents, system_instruction

    def _parse_response(self, response: Any) -> LLMResponse:
        candidate = response.candidates[0] if response.candidates else None
        content = candidate.content if candidate else None

        # A safety block comes back as "no text": either the prompt itself was
        # blocked (no candidates, prompt_feedback.block_reason), or the answer
        # was (finish_reason SAFETY / PROHIBITED_CONTENT / ...).  Turn it into
        # a clear refusal instead of an empty turn the loop would retry.
        feedback = getattr(response, "prompt_feedback", None)
        prompt_block = _enum_name(getattr(feedback, "block_reason", None)) if feedback else ""
        finish = _enum_name(getattr(candidate, "finish_reason", None)) if candidate else ""
        if prompt_block in _SAFETY_STOPS or (finish in _SAFETY_STOPS and not (content and content.parts)):
            logger.warning("Gemini safety block (prompt=%s, finish=%s).", prompt_block or "-", finish or "-")
            return LLMResponse(
                content=SAFETY_BLOCKED_REPLY,
                tool_calls=[],
                usage=usage_from_metadata(getattr(response, "usage_metadata", None)),
                finish_reason=prompt_block or finish,
                raw=None,
            )

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        if content and content.parts:
            for part in content.parts:
                if getattr(part, "text", None):
                    text_parts.append(part.text)
                if getattr(part, "function_call", None):
                    fc = part.function_call
                    tool_calls.append(
                        ToolCall(
                            id=fc.id or ToolCall.new_id(),
                            name=fc.name,
                            arguments=dict(fc.args or {}),
                        )
                    )

        return LLMResponse(
            content="".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            usage=usage_from_metadata(getattr(response, "usage_metadata", None)),
            finish_reason=str(getattr(candidate, "finish_reason", None)) if candidate else None,
            raw=content,
        )


# Public alias - all other modules import GeminiClient, not GeminiLLM
GeminiClient = GeminiLLM

