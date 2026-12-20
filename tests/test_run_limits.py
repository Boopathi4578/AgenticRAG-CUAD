import asyncio

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from src.run_limits import run_with_step_cap


def _agent(model_fn) -> Agent:
    agent = Agent(FunctionModel(model_fn), output_type=str)

    @agent.tool_plain
    def look_again() -> str:
        return "still nothing"

    return agent


def _never_finishes(messages, info):
    return ModelResponse(parts=[ToolCallPart("look_again", {})])


def _answers_at_once(messages, info):
    return ModelResponse(parts=[TextPart("done")])


def _run(agent, request_limit=3):
    return asyncio.run(
        run_with_step_cap(
            agent,
            "question",
            deps=None,
            message_history=None,
            request_limit=request_limit,
            fallback="stopped",
        )
    )


def test_cap_returns_fallback():
    run = _run(_agent(_never_finishes))
    assert run.capped is True
    assert run.output == "stopped"
    tool_calls = [
        p
        for m in run.messages
        for p in getattr(m, "parts", [])
        if isinstance(p, ToolCallPart)
    ]
    assert len(tool_calls) >= 2


def test_normal_run_not_capped():
    run = _run(_agent(_answers_at_once))
    assert run.capped is False
    assert run.output == "done"
    assert run.usage is not None
