"""Running an agent with a cap on model requests, ending gracefully when it is hit."""

from dataclasses import dataclass
from typing import Any

from pydantic_ai import Agent, UsageLimits, capture_run_messages
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage
from pydantic_ai.usage import RunUsage


@dataclass
class CappedRun:
    """What an agent run produced: its output (or the fallback), messages and usage."""

    output: Any
    messages: list[ModelMessage]
    usage: RunUsage | None
    capped: bool


async def run_with_step_cap(
    agent: Agent,
    prompt: str,
    *,
    deps: Any,
    message_history: list[ModelMessage] | None,
    request_limit: int,
    fallback: Any,
) -> CappedRun:
    """Runs the agent; if it needs more than `request_limit` model requests, stops.

    A capped run returns `fallback` as its output, with the messages exchanged so far
    (so the tool calls it made can still be shown) and no usage figures.
    """
    with capture_run_messages() as messages:
        try:
            result = await agent.run(
                prompt,
                deps=deps,
                message_history=message_history,
                usage_limits=UsageLimits(request_limit=request_limit),
            )
        except UsageLimitExceeded:
            return CappedRun(
                output=fallback, messages=list(messages), usage=None, capped=True
            )
    return CappedRun(
        output=result.output,
        messages=result.all_messages(),
        usage=result.usage,
        capped=False,
    )
