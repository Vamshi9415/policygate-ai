from __future__ import annotations

from abc import ABC, abstractmethod

from dataclasses import dataclass, field
from typing import Any, Literal

import uuid
Role = Literal["system","user","assistant","tool"]

class LLMError(Exception):
    """ just an error class for when llm provider call fails"""

@dataclass
class ToolCall :
    id :str
    name : str
    arguments : dict[str,Any]

    @property
    def args(self) -> dict[str, Any]:
        return self.arguments

    @staticmethod
    def new_id() ->str :
        return uuid.uuid4().hex[:12]


@dataclass
class Message:
    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    is_error: bool = False
    raw: Any = None
    # Model that produced ``raw`` (provider turns carry model-specific
    # data such as Gemini thought signatures; see gemini._build_contents).
    model: str | None = None

    @classmethod
    def user(cls, text: str) -> "Message":
        return cls(role="user", content=text)

    @classmethod
    def system(cls, text: str) -> "Message":
        return cls(role="system", content=text)

    @classmethod
    def assistant(
        cls,
        text: str | None = None,
        tool_calls: list[ToolCall] | None = None,
        raw: Any = None,
        model: str | None = None,
    ) -> "Message":
        return cls(role="assistant", content=text, tool_calls=tool_calls or [], raw=raw,
                   model=model)

    @classmethod
    def tool_result(
        cls,
        tool_call_id: str,
        name: str,
        content: str,
        is_error: bool = False,
    ) -> "Message":
        return cls(
            role="tool",
            tool_call_id=tool_call_id,
            name=name,
            content=content,
            is_error=is_error,
        )


@dataclass
class ToolSpec:
    """Provider-agnostic description of a tool, built straight from an
    MCP RegisteredTool. This is the seam between mcp/registry.py and
    whatever LLM client is in use."""
    name: str
    description: str
    parameters: dict[str, Any]

    @classmethod
    def from_registered_tool(cls, tool: Any) -> "ToolSpec":
        return cls(
            name=tool.name,
            description=tool.description or "",
            parameters=tool.input_schema or {"type": "object", "properties": {}},
        )


@dataclass
class Usage:
    """Token usage of one (or a sum of) LLM calls, provider-agnostic.

    ``input_tokens`` / ``output_tokens`` are the *billable* totals and are
    what budgets are enforced on:

      - input_tokens includes cached input (cached tokens are discounted,
        not free).
      - output_tokens includes hidden reasoning/"thinking" tokens, which
        providers bill as output.

    ``cached_input_tokens`` and ``reasoning_tokens`` are informational
    breakdowns - subsets of the two totals above, never added on top.
    """
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )

@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall]
    usage: Usage
    finish_reason: str | None = None
    raw: Any = None  # stash the provider's native turn for replay next call
    model: str | None = None  # model that served this response (may be a fallback)

    @property
    def wants_tool_call(self) -> bool:
        return bool(self.tool_calls)


class BaseLLMClient(ABC):

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        """
        Send the full conversation so far (+ available tools) and get back
        ONE response: text, or one/more tool calls to run next. The caller
        (tool_loop.py) owns the loop - this never loops or executes a tool
        itself, and never decides whether a call is *allowed*. That's the
        policy engine's job, one layer up.
        """
        raise NotImplementedError

    async def close(self) -> None:
        return None
