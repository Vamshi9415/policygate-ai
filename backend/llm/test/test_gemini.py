# backend/llm/test/test_gemini.py
"""
Manual smoke test for GeminiClient - not a pytest suite, makes real API
calls against whatever key(s) GEMINI_API_KEY / GEMINI_API_KEYS /
GEMINI_API_KEY_1... resolve to.

Checks, in order:
  1. Key manager actually finds at least one key.
  2. A plain text turn with no tools - the model just answers.
  3. A turn with one tool offered - the model should emit a ToolCall
     instead of (or alongside) text, which we then feed a fake result
     for and confirm it can produce a final answer from it.

Run from the project root:
    python backend/llm/test/test_gemini.py
"""
import asyncio
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

load_dotenv()

from backend.llm.base import Message, ToolSpec
from backend.llm.gemini import GeminiClient


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


async def main() -> None:
    llm = GeminiClient()

    section(f"Key manager: {llm._key_manager.count} key(s) loaded")

    try:
        section("1. Plain text generation, no tools")
        messages = [
            Message.system("You are a terse assistant. Answer in one short sentence."),
            Message.user("What is the capital of France?"),
        ]
        response = await llm.generate(messages)
        print("content:", response.content)
        print("wants_tool_call:", response.wants_tool_call)
        print("usage:", response.usage)
        assert response.content, "expected non-empty text reply"
        assert not response.wants_tool_call, "did not expect a tool call here"

        section("2. Tool-calling turn - model should request get_weather")
        weather_tool = ToolSpec(
            name="get_weather",
            description="Get the current weather for a city.",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
        )
        messages = [
            Message.system("Use the get_weather tool whenever the user asks about weather."),
            Message.user("What's the weather like in Tokyo right now?"),
        ]
        response = await llm.generate(messages, tools=[weather_tool])
        print("content:", response.content)
        print("tool_calls:", response.tool_calls)
        print("usage:", response.usage)
        assert response.wants_tool_call, "expected the model to call get_weather"
        call = response.tool_calls[0]
        assert call.name == "get_weather"
        print(f"   -> model wants to call {call.name}({call.arguments})")

        section("3. Feed a fake tool result back, confirm a final answer")
        messages.append(Message.assistant(text=response.content, tool_calls=response.tool_calls, raw=response.raw))
        messages.append(
            Message.tool_result(
                tool_call_id=call.id,
                name=call.name,
                content='{"city": "Tokyo", "condition": "sunny", "temp_c": 27}',
            )
        )
        followup = await llm.generate(messages, tools=[weather_tool])
        print("final content:", followup.content)
        assert followup.content, "expected the model to summarize the tool result"

        section("ALL CHECKS PASSED")

    finally:
        await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
