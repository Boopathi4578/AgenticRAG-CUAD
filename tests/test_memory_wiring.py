import asyncio
import os

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from src.agent import get_agent, run_agent_with_details
from src.planner import get_planner, run_planned_agent

HISTORY = [
    {"role": "user", "content": "Tell me about the Lime Energy distributor agreement"},
    {"role": "assistant", "content": "It is a 1999 distributor agreement."},
]

needs_db = pytest.mark.skipif(
    not os.getenv("POSTGRES_SERVER_DSN"), reason="needs Postgres (POSTGRES_SERVER_DSN)"
)


def _texts(messages) -> list[str]:
    return [
        p.content
        for m in messages
        for p in m.parts
        if isinstance(p, (UserPromptPart, TextPart)) and isinstance(p.content, str)
    ]


@needs_db
def test_agent_sees_history_and_keeps_instructions():
    seen = {}

    def model(messages, info):
        seen["messages"] = messages
        return ModelResponse(parts=[TextPart("Illinois.")])

    with get_agent().override(model=FunctionModel(model)):
        asyncio.run(run_agent_with_details("And its governing law?", history=HISTORY))

    assert _texts(seen["messages"])[:3] == [
        HISTORY[0]["content"],
        HISTORY[1]["content"],
        "And its governing law?",
    ]
    assert "research assistant" in (seen["messages"][-1].instructions or "")


def test_planner_sees_history():
    seen = {}

    def model(messages, info):
        seen["messages"] = messages
        tool = next(t for t in info.output_tools if "NeedsClarification" in t.name)
        clarification = {
            "question": "Which clause?",
            "options": ["Governing law", "Termination"],
            "reason": "test",
        }
        return ModelResponse(parts=[ToolCallPart(tool.name, clarification)])

    with get_planner().override(model=FunctionModel(model)):
        result = asyncio.run(
            run_planned_agent("What about that clause?", history=HISTORY)
        )

    assert result["clarification"] is not None
    assert _texts(seen["messages"])[:2] == [
        HISTORY[0]["content"],
        HISTORY[1]["content"],
    ]
